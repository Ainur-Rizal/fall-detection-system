"""
Program Utama Deteksi Jatuh Real-Time 
(MediaPipe PoseLandmarker + Model URFD + Threaded Stream + HUD + Notifier)
=============================================================================
1. Otak Deteksi :
    - MediaPipe Tasks API (PoseLandmarker, 33 landmark, kompatibel MediaPipe terbaru)
    - Resampling window 30 Hz + 33 fitur geometri (window_features) + Z-score scaler
    - Model terlatih dataset nyata URFD (models/fall_model.keras & models/fall_scaler.npz)
    - State machine FallAlarm 4 tahap (NORMAL -> SUSPECTED -> COUNTDOWN -> ALARM)
    dengan pengecekan ketidakbergerakan (motion_level) & tombol batal [O].
    
2. Arsitektur Aplikasi (dari fall-detection-system):
    - ThreadedCameraStream (zero-lag untuk Webcam, IP Webcam HP Android, & CCTV RTSP)
    - Visualisasi HUD semi-transparan & Motion Trail (lintasan kuning-merah)
    - Penyimpanan snapshot otomatis ke logs/captures/
    - Notifikasi darurat async (foto Telegram via .env / environment variable).
"""

import argparse
import datetime
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.fall_detector import (
    FPS,
    POSE_CONNECTIONS,
    FallAlarm,
    ensure_pose_model,
    load_keras_compat,
    motion_level,
    resample_window,
    window_features,
)
from src.notifier import (
    TELEGRAM_ENABLED,
    get_config,
    send_emergency_notification_async,
    validate_telegram_config,
)
from src.sound_alarm import SoundAlarm

# Konfigurasi Path Default
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CAPTURES_DIR = os.path.join(PROJECT_ROOT, "logs", "captures")
DEFAULT_MODEL_PATH = os.path.join(MODELS_DIR, "fall_model.keras")
DEFAULT_SCALER_PATH = os.path.join(MODELS_DIR, "fall_scaler.npz")

# Parameter dari .env
CAMERA_SOURCE_RAW = get_config("CAMERA_SOURCE", "0")
DEFAULT_ROTATE = int(get_config("CAMERA_ROTATE", "0"))
DEFAULT_THR = float(get_config("URFD_FALL_THRESHOLD", "0.5"))
DEFAULT_CONFIRM_SEC = float(get_config("CONFIRM_STILL_SECONDS", "1.0"))
DEFAULT_COUNTDOWN_SEC = float(get_config("COUNTDOWN_SECONDS", "3.0"))
DEFAULT_MOTION_THR = float(get_config("MOTION_THRESHOLD", "0.45"))
DEFAULT_COOLDOWN_SEC = float(get_config("ALERT_COOLDOWN_SECONDS", "120"))
DEFAULT_POSE_VARIANT = get_config("POSE_MODEL_VARIANT", "full")
SOUND_ALARM_ENABLED = get_config("SOUND_ALARM_ENABLED", "True").lower() in ("true", "1", "yes", "on")
SOUND_ALARM_DEVICE = get_config("SOUND_ALARM_DEVICE", "auto")

ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_frame(frame, degrees: int):
    """Memutar frame searah jarum jam (0, 90, 180, 270 derajat) untuk menyesuaikan posisi kamera."""
    code = ROTATE_CODES.get(degrees % 360)
    return cv2.rotate(frame, code) if code is not None else frame

STATE_HUD_META = {
    "NORMAL": ((40, 160, 40), "STATUS: AMAN (NORMAL)"),
    "SUSPECTED": ((0, 190, 240), "TERDETEKSI JATUH! CEK GERAKAN..."),
    "COUNTDOWN": ((0, 140, 255), "TIDAK BERGERAK! HITUNG MUNDUR"),
    "ALARM": ((30, 30, 220), "STATUS: DARURAT! LANSIA TERGELETAK"),
}


def is_live_stream_source(source: str) -> bool:
    """Mengenali apakah sumber adalah kamera/live stream (webcam index, HTTP IP Webcam, RTSP)."""
    s = str(source).strip()
    if s.isdigit():
        return True
    lowered = s.lower()
    return lowered.startswith(("http://", "https://", "rtsp://", "rtsps://"))


class ThreadedCameraStream:
    """
    Pembaca stream kamera multi-threaded (non-blocking) untuk mencegah
    penumpukan buffer/lag pada IP Webcam HP Android maupun CCTV RTSP.
    """

    def __init__(self, src):
        self.src = int(src) if str(src).strip().isdigit() else str(src).strip()
        self.cap = cv2.VideoCapture(self.src)
        self.lock = threading.Lock()
        self.latest_frame = None
        self.is_running = False
        self.src_fps = FPS

        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps_val = self.cap.get(cv2.CAP_PROP_FPS)
            if fps_val and fps_val > 1:
                self.src_fps = fps_val
            ret, frame = self.cap.read()
            if ret:
                self.latest_frame = frame

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def start(self):
        if self.is_running or not self.cap.isOpened():
            return self
        self.is_running = True
        self.thread = threading.Thread(target=self._update_loop, daemon=True, name="CameraStreamThread")
        self.thread.start()
        return self

    def _update_loop(self):
        while self.is_running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.latest_frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def stop(self):
        self.is_running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()


def draw_motion_trail(frame, trail_deque, base_color_bgr, head_color_bgr=(0, 0, 255), label=None):
    """Menggambar lintasan gerak dinamis (gradien kuning ke merah) pada pinggul dan tangan."""
    points = [pt for pt in trail_deque if pt is not None]
    n_pts = len(points)
    if n_pts < 2:
        return

    for i in range(1, n_pts):
        ratio = i / float(n_pts)
        b = int(base_color_bgr[0] * (1.0 - ratio) + head_color_bgr[0] * ratio)
        g = int(base_color_bgr[1] * (1.0 - ratio) + head_color_bgr[1] * ratio)
        r = int(base_color_bgr[2] * (1.0 - ratio) + head_color_bgr[2] * ratio)
        thickness = max(1, int(1 + 4 * ratio))
        pt1 = (int(points[i - 1][0]), int(points[i - 1][1]))
        pt2 = (int(points[i][0]), int(points[i][1]))
        cv2.line(frame, pt1, pt2, (b, g, r), thickness, cv2.LINE_AA)

    head_pt = (int(points[-1][0]), int(points[-1][1]))
    cv2.circle(frame, head_pt, 5, head_color_bgr, -1, cv2.LINE_AA)
    cv2.circle(frame, head_pt, 8, (255, 255, 255), 1, cv2.LINE_AA)
    if label:
        cv2.putText(
            frame, label, (head_pt[0] + 10, head_pt[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, head_color_bgr, 1, cv2.LINE_AA,
        )


def draw_skeleton_and_extract_trails(frame, landmarks, w: int, h: int):
    """Mengubah 33 landmark MediaPipe ke piksel, menggambar skeleton, dan mengembalikan titik trail."""
    kp = np.array(
        [[p.x * w, p.y * h, (p.visibility if p.visibility is not None else 1.0)] for p in landmarks],
        dtype=np.float32,
    )
    for a, b in POSE_CONNECTIONS:
        if kp[a, 2] > 0.2 and kp[b, 2] > 0.2:
            cv2.line(frame, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), (255, 255, 0), 2, cv2.LINE_AA)
    for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if kp[idx, 2] > 0.2:
            color = (0, 0, 255) if idx in (23, 24) else (0, 255, 180)
            cv2.circle(frame, (int(kp[idx, 0]), int(kp[idx, 1])), 4, color, -1, cv2.LINE_AA)

    hip_pt = ((kp[23, 0] + kp[24, 0]) * 0.5, (kp[23, 1] + kp[24, 1]) * 0.5)
    l_wrist = (kp[15, 0], kp[15, 1]) if kp[15, 2] > 0.3 else None
    r_wrist = (kp[16, 0], kp[16, 1]) if kp[16, 2] > 0.3 else None
    return kp, hip_pt, l_wrist, r_wrist


def draw_hud(frame, state: str, fall_prob: float, motion: float, countdown_left, cooldown_left: float, fps: float, pose_ok: bool, rotate_deg: int = 0):
    """Menggambar panel HUD semi-transparan di bagian atas dan banner status di bawah layar."""
    h, w = frame.shape[:2]
    hud_color, status_text = STATE_HUD_META[state]
    if state == "COUNTDOWN" and countdown_left is not None:
        status_text = f"DIAM! ALARM DALAM {countdown_left:.1f}s"

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 88), (20, 20, 20), -1)
    cv2.rectangle(overlay, (0, 84), (w, 88), hud_color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Status badge
    cv2.rectangle(frame, (15, 12), (min(380, w - 15), 45), hud_color, -1)
    cv2.putText(frame, status_text, (22, 34), cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    # Progress bar probabilitas
    prob_pct = min(100, max(0, int(fall_prob * 100)))
    bar_w = min(170, max(80, w - 420))
    fill_w = int((prob_pct / 100.0) * bar_w)
    cv2.putText(
        frame, f"Probabilitas: {prob_pct}% | Gerak: {motion:.2f}",
        (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 225, 225), 1, cv2.LINE_AA,
    )
    if w >= 520:
        bx = 275
        cv2.rectangle(frame, (bx, 56), (bx + bar_w, 70), (60, 60, 60), -1)
        cv2.rectangle(frame, (bx, 56), (bx + fill_w, 70), hud_color, -1)

    # Info kanan (FPS & tombol)
    right_x = max(15, w - 415)
    if w >= 720:
        info = f"FPS: {fps:.0f} | Rot: {rotate_deg} deg | URFD"
        if cooldown_left > 0:
            info += f" | Cooldown: {int(cooldown_left)}s"
        cv2.putText(frame, info, (right_x, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(
            frame, "[O] Aman | [M] Mute | [V] Putar | [S] Snap | [R] Reset | [Q] Keluar",
            (right_x, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 165, 165), 1, cv2.LINE_AA,
        )

    # Kotak peringatan bawah
    if state == "COUNTDOWN" and countdown_left is not None:
        box_w, box_h = min(430, w - 20), 62
        tx, ty = (w - box_w) // 2, h - 88
        cv2.rectangle(frame, (tx, ty), (tx + box_w, ty + box_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (tx, ty), (tx + box_w, ty + box_h), (0, 140, 255), 2)
        cv2.putText(
            frame, f"Alarm dalam {countdown_left:.1f}s - Tekan [O] jika aman",
            (tx + 16, ty + 39), cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 200, 255), 2, cv2.LINE_AA,
        )
    elif state == "ALARM":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
        by = h - 54
        cv2.rectangle(frame, (0, by), (w, h - 6), (0, 0, 200), -1)
        cv2.putText(
            frame, "ALARM DARURAT AKTIF! Tekan [O] atau [R] untuk reset",
            (max(12, w // 2 - 260), by + 32), cv2.FONT_HERSHEY_DUPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA,
        )
    elif not pose_ok:
        cv2.putText(
            frame, "Pose tidak terdeteksi - pastikan seluruh tubuh masuk kamera",
            (15, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA,
        )


def run_realtime_detection(args):
    """Menjalankan loop pemantauan deteksi jatuh real-time terpadu."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    os.makedirs(CAPTURES_DIR, exist_ok=True)

    if not os.path.exists(args.model):
        raise SystemExit(f"[ERROR] File model tidak ditemukan: {args.model}")
    if not os.path.exists(args.scaler):
        raise SystemExit(f"[ERROR] File scaler tidak ditemukan: {args.scaler}")

    rotate_deg = args.rotate % 360
    print("=" * 72)
    print("SISTEM DETEKSI JATUH LANSIA TERPADU (REAL-TIME)")
    print("Engine : MediaPipe PoseLandmarker + Model URFD + Threaded Stream + HUD")
    print("=" * 72)
    print(f"Sumber Kamera     : {args.source} (Rotasi: {rotate_deg} deg)")
    print(f"Model Deteksi     : {args.model}")
    print(f"Threshold Jatuh   : {args.thr} | Motion Thr: {args.motion_thr}")
    print(f"Konfirmasi Diam   : {args.confirm}s | Countdown: {args.countdown}s | Cooldown: {args.cooldown}s")
    sound_on = SOUND_ALARM_ENABLED and not args.no_sound
    tg_on = TELEGRAM_ENABLED and not args.no_notify
    print(f"Notifikasi        : {'NONAKTIF (--no-notify)' if args.no_notify else f'Telegram={tg_on}'}")
    print(f"Alarm Suara Laptop: {'AKTIF' if sound_on else 'NONAKTIF'}")
    if tg_on:
        tg_ok, tg_msg = validate_telegram_config()
        if not tg_ok:
            print(f"[PERINGATAN] {tg_msg}")
    print("=" * 72)

    print("[INFO] Memuat model & scaler URFD...")
    model = load_keras_compat(args.model)
    scaler = np.load(args.scaler)
    mu, sd = scaler["mu"], scaler["sd"]

    pose_task_path = ensure_pose_model(args.pose_model, MODELS_DIR)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_task_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    live_mode = is_live_stream_source(args.source)
    stream = None
    cap = None

    if live_mode:
        print(f"[INFO] Menghubungkan ke live stream: {args.source}...")
        stream = ThreadedCameraStream(args.source).start()
        time.sleep(0.8)
        if not stream.is_opened():
            stream.stop()
            raise SystemExit(
                f"[ERROR] Tidak bisa membuka kamera/stream: {args.source}\n"
                "Pastikan IP Webcam Android aktif ('Start server') dan 1 jaringan Wi-Fi dengan laptop."
            )
        src_fps = stream.src_fps
    else:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            raise SystemExit(f"[ERROR] Tidak bisa membuka file video: {args.source}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS

    alarm = FallAlarm(
        thr=args.thr,
        confirm_sec=args.confirm,
        countdown_sec=args.countdown,
        motion_thr=args.motion_thr,
        cooldown_sec=args.cooldown,
    )
    sound_alarm = SoundAlarm(enabled=sound_on, device=args.sound_device)
    if sound_on:
        print(f"[INFO] Target Audio Alarm ({args.sound_device}): {sound_alarm.describe_targets()}")

    buf = deque()
    hip_trail = deque(maxlen=25)
    l_hand_trail = deque(maxlen=25)
    r_hand_trail = deque(maxlen=25)

    prob, motion_val, motion_ema = 0.0, 0.0, None
    last_inf, last_ts, frame_i = -1.0, -1, 0
    t0 = time.time()
    fps_t, fps_n, fps_show = time.time(), 0, 0.0

    window_name = "Deteksi Jatuh Lansia (Terpadu)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1080, 640)

    print("[SUKSES] Sistem aktif! Tombol: [O] Aman | [M] Mute | [V] Putar | [S] Snap | [R] Reset | [Q] Keluar\n")

    try:
        with mp_vision.PoseLandmarker.create_from_options(opts) as landmarker:
            while True:
                if live_mode:
                    ok, frame = stream.read()
                    if not ok or frame is None:
                        time.sleep(0.01)
                        continue
                    t = time.time() - t0
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = frame_i / src_fps
                    frame_i += 1

                if rotate_deg:
                    frame = rotate_frame(frame, rotate_deg)

                h, w = frame.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ts_ms = max(int(t * 1000), last_ts + 1)
                last_ts = ts_ms

                res = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms
                )

                pose_ok = bool(res.pose_landmarks)
                if pose_ok:
                    kp, hip_pt, l_wrist, r_wrist = draw_skeleton_and_extract_trails(
                        frame, res.pose_landmarks[0], w, h
                    )
                    buf.append((t, kp))
                    hip_trail.append(hip_pt)
                    if l_wrist is not None:
                        l_hand_trail.append(l_wrist)
                    if r_wrist is not None:
                        r_hand_trail.append(r_wrist)

                while buf and (t - buf[0][0] > 2.0):
                    buf.popleft()
                if buf and (t - buf[-1][0] > 1.5):
                    buf.clear()

                draw_motion_trail(frame, hip_trail, (0, 255, 255), (0, 0, 255), label="Hip")
                draw_motion_trail(frame, l_hand_trail, (0, 230, 255), (0, 69, 255), label="L-Hand")
                draw_motion_trail(frame, r_hand_trail, (0, 230, 255), (0, 69, 255), label="R-Hand")

                # Inferensi ~10x per detik
                triggered_alarm = False
                if buf and (t - last_inf >= 0.1):
                    win = resample_window(buf, buf[-1][0])
                    if win is not None:
                        feat = window_features(win)
                        x_norm = ((feat - mu) / sd)[None]
                        prob = float(model(x_norm, training=False).numpy()[0, 0])
                        raw_motion = motion_level(feat)
                        motion_ema = raw_motion if motion_ema is None else (0.4 * raw_motion + 0.6 * motion_ema)
                        motion_val = motion_ema
                        _, triggered_alarm = alarm.step(buf[-1][0], prob, motion_val)
                        last_inf = t

                # Pastikan hitung mundur tetap berjalan menuju ALARM meski pose sempat hilang saat tergeletak
                if not triggered_alarm and alarm.state == "COUNTDOWN" and (t - last_inf >= 0.1):
                    _, triggered_alarm = alarm.step(t, prob, 0.0)
                    last_inf = t

                sound_alarm.update(alarm.state, alarm.countdown_left(t))

                fps_n += 1
                now = time.time()
                if now - fps_t >= 1.0:
                    fps_show = fps_n / (now - fps_t)
                    fps_n, fps_t = 0, now

                draw_hud(
                    frame,
                    alarm.state,
                    prob,
                    motion_val,
                    alarm.countdown_left(t),
                    alarm.cooldown_left(t),
                    fps_show,
                    pose_ok,
                    rotate_deg=rotate_deg,
                )

                # Ambil snapshot & kirim notifikasi async tepat saat alarm aktif
                if triggered_alarm:
                    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    capture_path = os.path.join(CAPTURES_DIR, f"fall_emergency_{ts_str}.jpg")
                    saved_ok = cv2.imwrite(capture_path, frame)
                    if saved_ok:
                        print(f"[CAPTURE] Foto bukti tersimpan di: {capture_path}")
                    else:
                        print(f"[CAPTURE] [PERINGATAN] Gagal menyimpan foto ke: {capture_path}")

                    if not args.no_notify:
                        now_str = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S WIB")
                        caption = (
                            "🚨 *PERINGATAN DARURAT: LANSIA JATUH TERDETEKSI!*\n\n"
                            f"📅 *Waktu:* {now_str}\n"
                            f"⚠️ *Keyakinan Model:* {prob:.1%}\n"
                            f"📍 *Kamera:* `{args.source}`\n\n"
                            "⚡ *Mohon segera periksa kondisi lansia!*"
                        )
                        send_emergency_notification_async(
                            image_path=capture_path if saved_ok else None,
                            custom_caption=caption,
                        )

                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[INFO] Pemantauan dihentikan pengguna.")
                    break
                elif key == ord("o"):
                    alarm.cancel(t)
                    sound_alarm.update(alarm.state, alarm.countdown_left(t))
                elif key == ord("m"):
                    is_on = sound_alarm.toggle_mute()
                    print(f"[INFO] Suara alarm laptop {'AKTIF' if is_on else 'MUTE (dibisukan)'}.")
                elif key == ord("v"):
                    rotate_deg = (rotate_deg + 90) % 360
                    buf.clear()
                    hip_trail.clear()
                    l_hand_trail.clear()
                    r_hand_trail.clear()
                    motion_ema = None
                    print(f"[INFO] Rotasi kamera diubah ke {rotate_deg} derajat.")
                elif key == ord("r"):
                    alarm.reset()
                    sound_alarm.stop()
                    buf.clear()
                    hip_trail.clear()
                    l_hand_trail.clear()
                    r_hand_trail.clear()
                    prob, motion_val, motion_ema = 0.0, 0.0, None
                    print("[INFO] Status & riwayat di-reset manual.")
                elif key == ord("s"):
                    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = os.path.join(CAPTURES_DIR, f"manual_snap_{ts_str}.jpg")
                    cv2.imwrite(snap_path, frame)
                    print(f"[INFO] Snapshot manual tersimpan di: {snap_path}")

    except KeyboardInterrupt:
        print("[INFO] Interupsi keyboard terdeteksi.")
    finally:
        sound_alarm.stop()
        if stream is not None:
            stream.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Resource kamera & OpenCV dilepas.")


def parse_args():
    parser = argparse.ArgumentParser(description="Deteksi Jatuh Real-Time Terpadu (URFD + MediaPipe + HUD)")
    parser.add_argument("--source", default=CAMERA_SOURCE_RAW, help="Indeks webcam (0,1), URL IP Webcam/RTSP, atau file video")
    parser.add_argument("--rotate", type=int, default=DEFAULT_ROTATE, choices=[0, 90, 180, 270], help="Rotasi frame searah jarum jam (0, 90, 180, 270)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path model .keras (default: models/fall_model.keras)")
    parser.add_argument("--scaler", default=DEFAULT_SCALER_PATH, help="Path scaler .npz (default: models/fall_scaler.npz)")
    parser.add_argument("--pose-model", default=DEFAULT_POSE_VARIANT, choices=["lite", "full", "heavy"])
    parser.add_argument("--thr", type=float, default=DEFAULT_THR, help="Ambang probabilitas jatuh")
    parser.add_argument("--motion-thr", type=float, default=DEFAULT_MOTION_THR, help="Ambang level gerak diam")
    parser.add_argument("--confirm", type=float, default=DEFAULT_CONFIRM_SEC, help="Detik tidak bergerak sebelum countdown")
    parser.add_argument("--countdown", type=float, default=DEFAULT_COUNTDOWN_SEC, help="Detik hitung mundur sebelum alarm")
    parser.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN_SEC, help="Jeda cooldown notifikasi (detik)")
    parser.add_argument("--no-notify", action="store_true", help="Matikan notifikasi darurat Telegram")
    parser.add_argument("--no-sound", action="store_true", help="Matikan suara alarm di speaker laptop")
    parser.add_argument("--sound-device", default=SOUND_ALARM_DEVICE, help="Target output suara alarm (auto | default | nama perangkat | indeks)")
    return parser.parse_args()


if __name__ == "__main__":
    run_realtime_detection(parse_args())

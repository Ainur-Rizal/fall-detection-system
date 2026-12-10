"""
Modul Ekstraksi Fitur Geometri, Loader Model, & State Machine Alarm Deteksi Jatuh
===================================================================================
Menggabungkan pipeline inferensi URFD dari Kode baru (MediaPipe PoseLandmarker
33 landmark -> 33 fitur geometri -> Z-score scaler -> 1D-CNN/LSTM/GRU) dengan
mekanisme cooldown & auto-recovery dari fall-detection-system.
"""

import json
import os
import tempfile
import urllib.request
import zipfile

import numpy as np

# Konstanta harus identik dengan konfigurasi training di notebook URFD
FPS = 30
WINDOW_SIZE = 30
SELECTED_LANDMARKS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
NUM_FEATURES = 26 + 2 + 1 + 3 + 1  # 33 fitur

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
    (0, 11), (0, 12),
]


def window_features(win: np.ndarray) -> np.ndarray:
    """
    Mengubah window keypoint (W, 33, 3) menjadi matriks fitur (W, 33):
    - 0..25 : 13 keypoint utama relatif pusat pinggul, dinormalisasi panjang torso
    - 26..27: perpindahan pusat pinggul relatif ke frame pertama window
    - 28    : sudut batang tubuh terhadap sumbu vertikal (0..1)
    - 29    : rasio lebar/tinggi bounding box
    - 30..31: lebar & tinggi bounding box ternormalisasi torso
    - 32    : kecepatan vertikal pinggul
    """
    hip = win[:, [23, 24], :2].mean(1)
    sh = win[:, [11, 12], :2].mean(1)
    scale = np.median(np.linalg.norm(sh - hip, axis=1)) + 1e-6

    rel = ((win[:, SELECTED_LANDMARKS, :2] - hip[:, None, :]) / scale).reshape(len(win), -1)
    hd = (hip - hip[0]) / scale
    dx = sh[:, 0] - hip[:, 0]
    dyu = hip[:, 1] - sh[:, 1]
    ang = np.arctan2(np.abs(dx), dyu) / np.pi

    xy = win[:, :, :2]
    bw = xy[:, :, 0].max(1) - xy[:, :, 0].min(1)
    bh = xy[:, :, 1].max(1) - xy[:, :, 1].min(1)
    ratio = np.clip(bw / (bh + 1e-6), 0, 5)
    vy = np.diff(hd[:, 1], prepend=hd[0, 1])

    return np.column_stack([rel, hd, ang, ratio, bw / scale, bh / scale, vy]).astype(np.float32)


def motion_level(feat: np.ndarray) -> float:
    """Menghitung tingkat gerakan pinggul (satuan: panjang torso per detik) dari 10 frame terakhir."""
    hd = feat[-10:, 26:28]
    return float(np.abs(np.diff(hd, axis=0)).sum(1).mean() * FPS)


def resample_window(buf, t_now: float):
    """Mengambil keypoint 1 detik terakhir dan me-resample ke grid 30 Hz agar konsisten dengan data latih."""
    if not buf:
        return None
    ts = np.array([b[0] for b in buf], dtype=np.float64)
    kps = np.stack([b[1] for b in buf]).reshape(len(buf), -1)  # (n, 99)
    grid = t_now - (WINDOW_SIZE - 1 - np.arange(WINDOW_SIZE)) / FPS
    if grid[0] < ts[0]:
        return None
    out = np.empty((WINDOW_SIZE, kps.shape[1]), dtype=np.float32)
    for c in range(kps.shape[1]):
        out[:, c] = np.interp(grid, ts, kps[:, c])
    return out.reshape(WINDOW_SIZE, 33, 3)


def _strip_key_recursive(obj, target_key: str):
    """Menghapus key tertentu (misal quantization_config dari Keras versi lebih baru) secara rekursif."""
    if isinstance(obj, dict):
        return {k: _strip_key_recursive(v, target_key) for k, v in obj.items() if k != target_key}
    if isinstance(obj, list):
        return [_strip_key_recursive(item, target_key) for item in obj]
    return obj


def load_keras_compat(model_path: str):
    """
    Memuat model .keras dengan kompatibilitas lintas versi Keras
    (menangani field quantization_config dari Keras >= 3.13 pada Keras <= 3.12).
    """
    import tensorflow as tf

    try:
        return tf.keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError) as exc:
        if "quantization_config" not in str(exc):
            raise

    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with zipfile.ZipFile(model_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "config.json":
                    cfg = json.loads(zin.read("config.json"))
                    clean_cfg = _strip_key_recursive(cfg, "quantization_config")
                    zout.writestr(item, json.dumps(clean_cfg).encode("utf-8"))
                else:
                    zout.writestr(item, zin.read(item.filename))
        return tf.keras.models.load_model(tmp_path, compile=False)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def ensure_pose_model(variant: str, models_dir: str) -> str:
    """Memastikan file model MediaPipe PoseLandmarker (.task) tersedia di direktori models/."""
    os.makedirs(models_dir, exist_ok=True)
    filename = f"pose_landmarker_{variant}.task"
    path = os.path.join(models_dir, filename)
    if not os.path.exists(path):
        url = (
            f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            f"pose_landmarker_{variant}/float16/latest/{filename}"
        )
        print(f"[INFO] Mengunduh model MediaPipe PoseLandmarker ({variant})...")
        urllib.request.urlretrieve(url, path)
        print(f"[SUKSES] Model tersimpan di: {path}")
    return path


class FallAlarm:
    """
    State machine verifikasi jatuh 4 tahap dengan proteksi anti false-alarm & cooldown:
    NORMAL -> SUSPECTED (terindikasi jatuh) -> COUNTDOWN (diam di lantai) -> ALARM (darurat).
    """

    def __init__(
        self,
        thr: float = 0.5,
        min_consec: int = 2,
        confirm_sec: float = 1.0,
        countdown_sec: float = 3.0,
        motion_thr: float = 0.45,
        still_grace_sec: float = 0.45,
        timeout_sec: float = 8.0,
        cooldown_sec: float = 120.0,
        recovery_sec: float = 15.0,
    ):
        self.thr = thr
        self.min_consec = min_consec
        self.confirm_sec = confirm_sec
        self.countdown_sec = countdown_sec
        self.motion_thr = motion_thr
        self.still_grace_sec = still_grace_sec
        self.timeout_sec = timeout_sec
        self.cooldown_sec = cooldown_sec
        self.recovery_sec = recovery_sec
        self.last_alarm_time = -1e9
        self.reset()

    def reset(self):
        """Mereset state alarm kembali ke NORMAL (riwayat cooldown tetap dijaga)."""
        self.state = "NORMAL"
        self.consec = 0
        self.t_fall = None
        self.still_since = None
        self.active_since = None
        self.t_cd = None
        self.t_alarm = None
        self.events = []

    def log(self, t: float, msg: str):
        self.events.append((round(t, 2), msg))
        print(f"[{t:7.2f}s] {msg}")

    def cooldown_left(self, t: float) -> float:
        return max(0.0, self.cooldown_sec - (t - self.last_alarm_time))

    def countdown_left(self, t: float):
        if self.state == "COUNTDOWN" and self.t_cd is not None:
            return max(0.0, self.countdown_sec - (t - self.t_cd))
        return None

    def step(self, t: float, prob: float, motion: float):
        """
        Memperbarui state berdasarkan probabilitas jatuh & level gerakan saat ini.

        Returns:
            tuple(str, bool): (state_saat_ini, True jika baru saja memicu notifikasi ALARM)
        """
        triggered_notification = False

        if self.state == "NORMAL":
            self.consec = self.consec + 1 if prob >= self.thr else 0
            if self.consec >= self.min_consec:
                self.state = "SUSPECTED"
                self.t_fall = t
                self.still_since = None
                self.active_since = None
                self.log(t, f"Indikasi jatuh terdeteksi (p={prob:.2f}), memverifikasi gerakan...")

        elif self.state == "SUSPECTED":
            # Toleransi jitter sesaat: tidak langsung me-reset still_since akibat 1-2 frame bergetar
            if motion <= self.motion_thr:
                self.active_since = None
                if self.still_since is None:
                    self.still_since = t
                if t - self.still_since >= self.confirm_sec:
                    self.state = "COUNTDOWN"
                    self.t_cd = t
                    self.log(t, "Subjek tidak bergerak -> hitung mundur dimulai (tekan O jika baik-baik saja)")
            else:
                if self.active_since is None:
                    self.active_since = t
                if t - self.active_since >= self.still_grace_sec:
                    self.still_since = None
                if (
                    self.t_fall is not None
                    and (t - self.t_fall > self.timeout_sec)
                    and (motion > self.motion_thr * 1.2 or prob < self.thr)
                ):
                    self.state = "NORMAL"
                    self.consec = 0
                    self.log(t, "Subjek bergerak aktif kembali, alarm dibatalkan otomatis")

        elif self.state == "COUNTDOWN":
            # Jika subjek bangun & bergerak aktif lagi sebelum alarm berbunyi, batalkan otomatis
            if motion > self.motion_thr * 1.5 and prob < 0.35:
                self.state = "NORMAL"
                self.consec = 0
                self.log(t, "Subjek bangkit saat hitung mundur -> kembali ke NORMAL")
            elif self.t_cd is not None and (t - self.t_cd >= self.countdown_sec):
                self.state = "ALARM"
                self.t_alarm = t
                if self.cooldown_left(t) <= 0.0:
                    self.last_alarm_time = t
                    triggered_notification = True
                    self.log(t, "ALARM DARURAT: menyimpan snapshot & mengirim notifikasi!")
                else:
                    self.log(t, f"ALARM DARURAT (dalam masa cooldown {int(self.cooldown_left(t))}s)")

        elif self.state == "ALARM":
            if (
                self.t_alarm is not None
                and (t - self.t_alarm > self.recovery_sec)
                and motion > self.motion_thr
                and prob < 0.35
            ):
                self.state = "NORMAL"
                self.consec = 0
                self.log(t, "Subjek pulih & bergerak kembali -> Status: NORMAL")

        return self.state, triggered_notification

    def cancel(self, t: float) -> bool:
        """Membatalkan status SUSPECTED/COUNTDOWN/ALARM saat pengguna menekan tombol 'O'."""
        if self.state in ("SUSPECTED", "COUNTDOWN", "ALARM"):
            self.state = "NORMAL"
            self.consec = 0
            self.t_fall = self.still_since = self.active_since = self.t_cd = self.t_alarm = None
            self.log(t, "Dibatalkan manual: pengguna menekan tombol 'saya baik-baik saja' [O]")
            return True
        return False

"""
Modul Notifikasi Darurat Otomatis (Telegram Bot)
================================================
Modul ini bertugas mengirimkan peringatan darurat ke Telegram saat lansia
terdeteksi jatuh dan tidak bergerak melewati waktu hitung mundur.

Fitur:
1. Telegram Bot API:
   - Mengirimkan foto bukti kejadian (snapshot OpenCV) beserta metadata waktu,
     lokasi kamera, dan tingkat keyakinan model.
   - Mendukung konfigurasi lewat file .env maupun environment terminal
     ($env:TELEGRAM_TOKEN / TELEGRAM_BOT_TOKEN & $env:TELEGRAM_CHAT_ID).
   - Mendukung pengiriman ke satu atau beberapa Chat ID (dipisahkan koma).
2. Asynchronous & Multi-threading:
    - Dijalankan di thread terpisah (daemon) sehingga stream kamera real-time
    tidak mengalami lagging / freeze saat HTTP request berlangsung.
"""

import argparse
import datetime
import os
import threading

import requests

# Lokasi file .env di root proyek fall-detection-system
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")

_TRUE_VALUES = ("true", "1", "yes", "on")


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1].strip()
    return val


def load_env_variables(env_path=ENV_FILE):
    """Membaca konfigurasi .env secara mandiri tanpa dependensi luar."""
    config = {}
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    config[key.strip()] = _strip_quotes(val)
    return config


_ENV_CONFIG = load_env_variables()


def get_config(key, default=None):
    """Mengambil nilai konfigurasi non-kosong dari OS environment atau file .env."""
    env_val = os.getenv(key)
    if env_val is not None and _strip_quotes(env_val) != "":
        return _strip_quotes(env_val)
    file_val = _ENV_CONFIG.get(key)
    if file_val is not None and file_val != "":
        return file_val
    return default


def get_first_config(keys, default=None):
    """Mengambil nilai non-kosong pertama dari daftar kandidat key (OS env diprioritaskan)."""
    for key in keys:
        env_val = os.getenv(key)
        if env_val is not None and _strip_quotes(env_val) != "":
            return _strip_quotes(env_val)
    for key in keys:
        file_val = _ENV_CONFIG.get(key)
        if file_val is not None and file_val != "":
            return file_val
    return default


def _parse_bool(val, default=False):
    if val is None:
        return default
    return str(val).strip().lower() in _TRUE_VALUES


def _is_placeholder(val: str) -> bool:
    if not val:
        return True
    lowered = val.strip().lower()
    return any(marker in lowered for marker in ("your_", "dummy", "xxxx", "example"))


def _mask_secret(val: str, keep: int = 4) -> str:
    if not val:
        return "(kosong)"
    if len(val) <= keep * 2:
        return "*" * len(val)
    return f"{val[:keep]}...{val[-keep:]}"


def _parse_chat_ids(raw: str):
    if not raw:
        return []
    return [c.strip() for c in str(raw).split(",") if c.strip()]


# Parameter Konfigurasi Global (dapat di-refresh via reload_config())
TELEGRAM_ENABLED = False
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""


def reload_config(env_path=ENV_FILE):
    """Memuat ulang konfigurasi Telegram dari OS environment dan file .env."""
    global _ENV_CONFIG
    global TELEGRAM_ENABLED, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

    _ENV_CONFIG = load_env_variables(env_path)

    TELEGRAM_BOT_TOKEN = get_first_config(["TELEGRAM_BOT_TOKEN", "TELEGRAM_TOKEN"], "")
    TELEGRAM_CHAT_ID = get_config("TELEGRAM_CHAT_ID", "")

    tg_enabled_env = os.getenv("TELEGRAM_ENABLED")
    if tg_enabled_env is not None and tg_enabled_env.strip() != "":
        TELEGRAM_ENABLED = _parse_bool(tg_enabled_env)
    elif (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN")) and os.getenv("TELEGRAM_CHAT_ID"):
        # Jika user menyetel token & chat_id langsung di terminal (mis. $env:TELEGRAM_TOKEN), aktifkan otomatis
        TELEGRAM_ENABLED = True
    else:
        TELEGRAM_ENABLED = _parse_bool(_ENV_CONFIG.get("TELEGRAM_ENABLED"), default=False)


reload_config()


def validate_telegram_config():
    """Memvalidasi konfigurasi Telegram dan mengembalikan (is_valid, pesan_error)."""
    if not TELEGRAM_ENABLED:
        return False, "Fitur Telegram dinonaktifkan (TELEGRAM_ENABLED=False)."
    if _is_placeholder(TELEGRAM_BOT_TOKEN) or ":" not in TELEGRAM_BOT_TOKEN:
        return False, "TELEGRAM_BOT_TOKEN / TELEGRAM_TOKEN belum diisi dengan token bot yang valid!"
    chat_ids = _parse_chat_ids(TELEGRAM_CHAT_ID)
    if not chat_ids or all(_is_placeholder(cid) for cid in chat_ids):
        return False, "TELEGRAM_CHAT_ID belum dikonfigurasi!"
    return True, ""


def _post_telegram_request(url, *, data=None, json_payload=None, image_path=None):
    if image_path:
        with open(image_path, "rb") as photo_file:
            return requests.post(url, data=data, files={"photo": photo_file}, timeout=15)
    return requests.post(url, json=json_payload, timeout=15)


def _send_to_single_chat(chat_id: str, image_path, caption: str) -> bool:
    has_image = bool(image_path and os.path.exists(image_path))
    if has_image:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        payload = {
            "chat_id": chat_id,
            "caption": caption,
            "parse_mode": "Markdown",
        }
        resp = _post_telegram_request(url, data=payload, image_path=image_path)
        if resp.status_code == 400 and "parse" in resp.text.lower():
            plain_payload = {k: v for k, v in payload.items() if k != "parse_mode"}
            resp = _post_telegram_request(url, data=plain_payload, image_path=image_path)
    else:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": caption,
            "parse_mode": "Markdown",
        }
        resp = _post_telegram_request(url, json_payload=payload)
        if resp.status_code == 400 and "parse" in resp.text.lower():
            plain_payload = {k: v for k, v in payload.items() if k != "parse_mode"}
            resp = _post_telegram_request(url, json_payload=plain_payload)

    if resp.status_code == 200:
        try:
            body = resp.json()
            if not body.get("ok", True):
                print(f"[NOTIFIER - TELEGRAM] [GAGAL] ({chat_id}) Respon Telegram: {body}")
                return False
        except ValueError:
            pass
        print(f"[NOTIFIER - TELEGRAM] [SUKSES] Notifikasi darurat terkirim ke Chat ID {chat_id}.")
        return True

    print(f"[NOTIFIER - TELEGRAM] [GAGAL] ({chat_id}) Respon Telegram: {resp.status_code} - {resp.text}")
    return False


def send_telegram_alert(image_path=None, caption=None):
    """
    Mengirimkan foto bukti dan pesan peringatan ke Telegram Bot.
    Otomatis fallback tanpa parse_mode jika caption mengandung karakter Markdown bermasalah.
    """
    ok, err_msg = validate_telegram_config()
    if not ok:
        print(f"[NOTIFIER - TELEGRAM] {err_msg}")
        return False

    if caption is None:
        timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB")
        caption = (
            "🚨 *PERINGATAN DARURAT: LANSIA JATUH TERDETEKSI!*\n\n"
            f"📅 *Waktu:* {timestamp_str}\n"
            "⚠️ *Status:* Lansia tergeletak / tidak ada respons\n"
            "📍 *Lokasi:* Kamera Pemantau Utama\n\n"
            "⚡ *Tindakan Cepat Dibutuhkan:* Harap segera periksa kondisi lansia!"
        )

    chat_ids = [cid for cid in _parse_chat_ids(TELEGRAM_CHAT_ID) if not _is_placeholder(cid)]
    any_success = False
    for chat_id in chat_ids:
        try:
            if _send_to_single_chat(chat_id, image_path, caption):
                any_success = True
        except Exception as e:
            print(f"[NOTIFIER - TELEGRAM] [ERROR] Gagal menghubungi server Telegram ({chat_id}): {e}")
    return any_success


def _async_worker(image_path, custom_caption):
    """Pekerja background thread untuk mengirim notifikasi Telegram."""
    print("\n" + "!" * 60)
    print("[NOTIFIER ASYNC WORKER] MEMULAI PENGIRIMAN PERINGATAN DARURAT...")
    print("!" * 60)

    if TELEGRAM_ENABLED:
        try:
            send_telegram_alert(image_path=image_path, caption=custom_caption)
        except Exception as exc:
            print(f"[NOTIFIER - TELEGRAM] [ERROR] {exc}")
    else:
        print("[NOTIFIER - TELEGRAM] Fitur Telegram dinonaktifkan (TELEGRAM_ENABLED=False).")

    print("[NOTIFIER ASYNC WORKER] Selesai memproses peringatan darurat.\n")


def send_emergency_notification_async(
    image_path=None,
    custom_caption=None,
):
    """
    Fungsi eksternal non-blocking yang dipanggil oleh main_realtime.py.
    Menjalankan proses pengiriman notifikasi Telegram pada background thread (daemon)
    agar video stream OpenCV tetap zero-freeze.
    """
    thread = threading.Thread(
        target=_async_worker,
        args=(image_path, custom_caption),
        daemon=True,
        name="EmergencyNotifierThread",
    )
    thread.start()
    return thread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uji Coba Modul Notifier (Telegram Bot)")
    parser.add_argument("--image", default=None, help="Path foto uji coba untuk dikirim ke Telegram")
    parser.add_argument("--no-telegram", action="store_true", help="Lewati uji coba pengiriman Telegram")
    args = parser.parse_args()

    print("=" * 60)
    print("UJI COBA MODUL NOTIFIER (TELEGRAM BOT)")
    print("=" * 60)
    print(f"TELEGRAM_ENABLED    : {TELEGRAM_ENABLED}")
    print(f"TELEGRAM_TOKEN      : {_mask_secret(TELEGRAM_BOT_TOKEN)}")
    print(f"TELEGRAM_CHAT_ID    : {TELEGRAM_CHAT_ID or '(kosong)'}")
    tg_ok, tg_msg = validate_telegram_config()
    print(f"STATUS TELEGRAM     : {'SIAP' if tg_ok else tg_msg}")
    print("=" * 60)

    test_caption = (
        "🧪 *TEST NOTIFIKASI SISTEM DETEKSI JATUH*\n"
        f"📅 Waktu Uji Coba: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S WIB')}\n"
        "Ini adalah pesan uji coba modul notifier.py."
    )

    if not args.no_telegram:
        print("[INFO] Menjalankan uji coba asynchronous notifier...")
        t = send_emergency_notification_async(
            image_path=args.image,
            custom_caption=test_caption,
        )
        t.join(timeout=25)
    print("[INFO] Uji coba modul notifier selesai.")

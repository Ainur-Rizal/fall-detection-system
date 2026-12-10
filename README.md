# Sistem Deteksi Jatuh pada Lansia Berbasis Pose Estimation & Deep Learning dengan Notifikasi Darurat Otomatis

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-PoseLandmarker-blueviolet.svg)](https://developers.google.com/mediapipe)
[![License](https://img.shields.io/badge/Status-Integrated%20%26%20Ready-success.svg)]()

Repositori ini berisi sistem deteksi jatuh pada lansia secara *real-time* yang menggabungkan:
1. **Otak Deteksi URFD (`Kode baru`):**
   - **MediaPipe Tasks API (`PoseLandmarker`):** Ekstraksi 33 landmark tubuh (kompatibel penuh dengan MediaPipe versi terbaru).
   - **Rekayasa 33 Fitur Geometri + Resampling 30 Hz:** Posisi relatif pinggul, sudut batang tubuh, rasio bounding box, dan kecepatan vertikal pinggul, distandardisasi menggunakan `models/fall_scaler.npz`.
   - **Model Terlatih Dataset Nyata URFD (`models/fall_model.keras`):** Model klasifikasi sekuensial terlatih dari dataset **UR Fall Detection (URFD)**.
   - **State Machine `FallAlarm`:** Pengecekan ketidakbergerakan (`motion_level`) dan tombol pembatalan **`O`** (*"Saya baik-baik saja"*).
2. **Arsitektur Aplikasi Modular (`fall-detection-system`):**
   - **`ThreadedCameraStream`:** Pembacaan stream non-blocking (anti-lag) untuk Webcam Laptop, IP Webcam HP Android, maupun CCTV RTSP.
   - **Visualisasi HUD & Motion Trail:** Panel status transparan, progress bar probabilitas, serta lintasan gerak kuning-merah untuk pinggul dan kedua tangan.
   - **Notifikasi Darurat Asynchronous:** Menyimpan foto snapshot ke `logs/captures/` dan mengirim foto + waktu kejadian ke **Telegram Bot** secara paralel tanpa membuat jendela video *freeze*, dilengkapi **cooldown** anti-spam.

---

##  Arsitektur Sistem Terpadu

```
   [ Kamera HP (IP Webcam/DroidCam) / CCTV RTSP / Webcam Laptop / Video ]
                                     │
                                     ▼
        [ ThreadedCameraStream (Zero-Lag untuk Live Stream) ]
                                     │
                                     ▼
          [ MediaPipe PoseLandmarker (33 Landmark Tubuh) ]
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
    [ Resampling 30 Hz & 33 Fitur ]           [ Visualisasi Skeleton &
      + Z-Score Scaler (URFD)                    Motion Trail Kuning-Merah ]
                 │                                       │
                 ▼                                       │
    [ Model URFD: fall_model.keras ]                     │
                 │                                       │
                 └───────────────────┬───────────────────┘
                                     ▼
               [ State Machine FallAlarm & HUD ]
                 ├── NORMAL (Hijau)
                 ├── SUSPECTED (Kuning): cek motion_level <= 0.25 (1s)
                 ├── COUNTDOWN (Oranye): hitung mundur 3s (tekan [O] jika aman)
                 └── ALARM / DARURAT (Merah)
                       ├──> Simpan Snapshot ke logs/captures/
                       ├──> Kirim Foto & Info ke Telegram (Async)
                       └──> Aktifkan Cooldown 120 Detik (Anti-Spam)
```

---

##  Struktur Direktori Proyek

```
fall-detection-system/
├── notebooks/
│   └── Fall_Detection_Lansia_URFD.ipynb  # Notebook training & evaluasi URFD (Google Colab)
├── models/
│   ├── fall_model.keras           # Model terlatih URFD siap pakai (kompatibel Keras 3.12+)
│   ├── fall_scaler.npz            # Parameter standardisasi Z-score (mu, sd)
│   └── pose_landmarker_full.task  # Model MediaPipe PoseLandmarker
├── logs/
│   └── captures/                  # Foto snapshot otomatis & manual saat monitoring
├── src/
│   ├── __init__.py
│   ├── fall_detector.py           # Ekstraksi 33 fitur, resampling 30Hz, loader model, & FallAlarm
│   ├── main_realtime.py           # Program utama terpadu (Kamera, MediaPipe, HUD, Notifier)
│   ├── notifier.py                # Notifikasi Telegram Bot (Async)
│   └── sound_alarm.py             # Alarm suara speaker laptop non-blocking (Windows)
├── .env.example                   # Template; salin menjadi .env untuk konfigurasi lokal
├── requirements.txt
└── README.md
```

---

##  Instalasi Dependensi

```bash
pip install -r requirements.txt
```

---

## Membuat Bot Telegram untuk Notifikasi

Gunakan bot Telegram milik Anda sendiri agar notifikasi dikirim ke chat yang Anda tentukan:

1. Di Telegram, buka **[@BotFather](https://t.me/BotFather)**, kirim `/newbot`, lalu ikuti instruksi untuk menentukan nama dan username bot (username harus diakhiri `bot`).
2. Salin token yang diberikan BotFather. Token ini adalah rahasia—jangan kirim ke orang lain atau unggah ke GitHub.
3. Buka chat dengan bot yang baru dibuat melalui tautan `https://t.me/USERNAME_BOT`, lalu tekan **Start** atau kirim `/start`. Bot perlu menerima pesan pertama dari Anda sebelum dapat mengirim notifikasi ke chat pribadi.
4. Dapatkan ID chat Telegram Anda, misalnya dengan meminta ID ke **[@userinfobot](https://t.me/userinfobot)**. Untuk tujuan grup, tambahkan bot ke grup dan gunakan ID grup. Jangan pernah memberikan token BotFather ke bot pencari ID.
5. Buat file konfigurasi lokal dari template:

   ```powershell
   Copy-Item .env.example .env
   ```

   Di macOS/Linux, gunakan `cp .env.example .env`. Buka `.env`, lalu isi pengaturan berikut:

   ```env
   TELEGRAM_ENABLED=True
   TELEGRAM_BOT_TOKEN=TOKEN_DARI_BOTFATHER
   TELEGRAM_CHAT_ID=ID_CHAT_ANDA
   ```

   Beberapa chat ID dapat dipisahkan dengan koma, misalnya `123456789,987654321`.
   File `.env` sudah dikecualikan oleh `.gitignore`; jangan mengubahnya menjadi file yang dilacak Git.
6. Uji pengiriman pesan sebelum menjalankan kamera:

   ```bash
   python src/notifier.py
   ```

   Jika konfigurasi valid, bot akan mengirim pesan uji ke chat yang ditentukan. Notifikasi darurat aplikasi akan dikirim saat kondisi alarm terkonfirmasi.

Jika token tidak sengaja terungkap, cabut/ganti token melalui BotFather (`/revoke`) dan perbarui nilai `TELEGRAM_BOT_TOKEN` di `.env`.

---

## 🖥 Menjalankan Pemantauan Real-Time

Pastikan Anda berada di folder `fall-detection-system/`:

### 1. Menggunakan Webcam Laptop / DroidCam:
```bash
python src/main_realtime.py --source 0
```
*(Ganti `0` dengan `1` jika kamera HP via DroidCam/Iriun berada di indeks 1).*

### 2. Menggunakan Kamera HP Android (IP Webcam):
1. Buka aplikasi **IP Webcam** di HP Android, pastikan 1 jaringan Wi-Fi / hotspot dengan laptop, lalu tekan **Start server**.
2. Jalankan perintah berikut sesuai alamat IP yang tampil di HP:
```bash
python src/main_realtime.py --source http://192.168.1.15:8080/video
```

### 3. Menggunakan File Video atau Tanpa Mengirim Notifikasi:
```bash
python src/main_realtime.py --source video_uji.mp4 --no-notify
```

### Navigasi Tombol Jendela OpenCV:
- **`O`:** *"Saya baik-baik saja"* — membatalkan status `SUSPECTED`, `COUNTDOWN`, atau `ALARM` (sekaligus menghentikan bunyi alarm) secara manual.
- **`M`:** *Mute / Unmute* — membisukan atau mengaktifkan kembali suara alarm di speaker laptop.
- **`V`:** Putar tampilan kamera 90° searah jarum jam.
- **`S`:** Simpan gambar *snapshot* secara manual ke folder `logs/captures/`.
- **`R`:** Reset status alarm kembali ke `NORMAL` dan mengosongkan riwayat jejak gerakan.
- **`Q` atau `ESC`:** Keluar dari aplikasi dan melepaskan stream kamera dengan aman.

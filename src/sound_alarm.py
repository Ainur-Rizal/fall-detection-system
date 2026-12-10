"""
Modul Alarm Suara Lokal untuk Speaker Laptop / Audio Output (Windows)
=====================================================================
Menggunakan Windows Multimedia API (winmm.dll) secara asynchronous sehingga:
1. Tidak terkena limitasi winsound ('Cannot play asynchronously from memory').
2. Mendukung output via perangkat default Windows (WAVE_MAPPER, termasuk FxSound
   yang diarahkan ke H24G30Q / Speaker / Headphones) sekaligus perangkat fisik.
3. Tidak membuat stream kamera OpenCV macet/freeze (zero-freeze).
"""

import argparse
import ctypes
import math
import threading
import time
from ctypes import wintypes

import numpy as np

SAMPLE_RATE = 44100
WAVE_MAPPER = 0xFFFFFFFF
CALLBACK_NULL = 0
WHDR_BEGINLOOP = 0x00000004
WHDR_ENDLOOP = 0x00000008
DRVM_MAPPER_PREFERRED_GET = 0x2015
_VIRTUAL_MARKERS = ("fxsound", "vb-audio", "voicemeeter", "virtual")

try:
    _winmm = ctypes.windll.winmm
except AttributeError:  # Non-Windows
    _winmm = None


class _WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * 32),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("dwSupport", wintypes.DWORD),
    ]


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


if _winmm is not None:
    _winmm.waveOutGetNumDevs.argtypes = []
    _winmm.waveOutGetNumDevs.restype = wintypes.UINT
    _winmm.waveOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(_WAVEOUTCAPSW), wintypes.UINT]
    _winmm.waveOutGetDevCapsW.restype = wintypes.UINT
    _winmm.waveOutMessage.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p]
    _winmm.waveOutMessage.restype = wintypes.UINT
    _winmm.waveOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.POINTER(_WAVEFORMATEX),
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    _winmm.waveOutOpen.restype = wintypes.UINT
    _winmm.waveOutPrepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
    _winmm.waveOutPrepareHeader.restype = wintypes.UINT
    _winmm.waveOutWrite.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
    _winmm.waveOutWrite.restype = wintypes.UINT
    _winmm.waveOutReset.argtypes = [wintypes.HANDLE]
    _winmm.waveOutReset.restype = wintypes.UINT
    _winmm.waveOutUnprepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
    _winmm.waveOutUnprepareHeader.restype = wintypes.UINT
    _winmm.waveOutClose.argtypes = [wintypes.HANDLE]
    _winmm.waveOutClose.restype = wintypes.UINT


def _stereo_tone_pcm(freq_hz: float, duration_sec: float, sample_rate: int = SAMPLE_RATE, volume: float = 0.92) -> bytes:
    """Membuat buffer PCM 16-bit stereo 44.1kHz (kompatibel di semua driver Windows & HDMI)."""
    n_samples = max(1, int(sample_rate * duration_sec))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    wave_f = np.sin(2.0 * np.pi * freq_hz * t)

    fade_len = min(n_samples // 4, int(sample_rate * 0.01))
    if fade_len > 0:
        fade = np.linspace(0.0, 1.0, fade_len)
        wave_f[:fade_len] *= fade
        wave_f[-fade_len:] *= fade[::-1]

    mono = np.clip(wave_f * volume * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack([mono, mono]).ravel()
    return stereo.tobytes()


def _stereo_silence_pcm(duration_sec: float, sample_rate: int = SAMPLE_RATE) -> bytes:
    n_samples = max(1, int(sample_rate * duration_sec))
    return np.zeros(n_samples * 2, dtype=np.int16).tobytes()


def build_siren_pcm_bytes() -> bytes:
    """Membangun buffer PCM sirene dua nada (1380 Hz & 980 Hz) untuk mode ALARM."""
    hi = _stereo_tone_pcm(1380.0, 0.28, volume=0.95)
    lo = _stereo_tone_pcm(980.0, 0.28, volume=0.95)
    gap = _stereo_silence_pcm(0.06)
    return hi + gap + lo + gap


def build_countdown_beep_pcm_bytes() -> bytes:
    """Membangun buffer PCM bip pendek (820 Hz) untuk hitung mundur COUNTDOWN."""
    return _stereo_tone_pcm(820.0, 0.18, volume=0.80)


def get_preferred_device_id():
    """Mengembalikan ID perangkat output default Windows saat ini, atau None jika gagal."""
    if _winmm is None:
        return None
    dev_id = wintypes.DWORD()
    flags = wintypes.DWORD()
    rc = _winmm.waveOutMessage(
        wintypes.HANDLE(WAVE_MAPPER),
        DRVM_MAPPER_PREFERRED_GET,
        ctypes.byref(dev_id),
        ctypes.byref(flags),
    )
    if rc == 0 and dev_id.value != WAVE_MAPPER:
        return int(dev_id.value)
    return None


def list_audio_devices():
    """Mengembalikan daftar tuple (device_id, device_name) perangkat output Windows."""
    if _winmm is None:
        return []
    devices = []
    count = _winmm.waveOutGetNumDevs()
    for idx in range(count):
        caps = _WAVEOUTCAPSW()
        if _winmm.waveOutGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            devices.append((idx, caps.szPname.strip()))
    return devices


def _dedupe_preserve_order(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def resolve_target_device_ids(device_pref: str = "auto"):
    """
    Menentukan ID perangkat output audio target:
    - 'auto': perangkat default Windows (WAVE_MAPPER, termasuk FxSound bila aktif)
      ditambah seluruh perangkat fisik agar bunyi alarm pasti terdengar di monitor/speaker/headphone.
    - 'all': perangkat default Windows + seluruh perangkat output terdeteksi.
    - 'default': hanya perangkat default Windows (WAVE_MAPPER).
    - Angka (mis. '2'): indeks perangkat tertentu.
    - Teks atau daftar dipisah koma (mis. 'FxSound,H24G30Q'): perangkat yang namanya cocok.
    """
    pref = (device_pref or "auto").strip()
    lowered = pref.lower()
    if lowered == "default":
        return [WAVE_MAPPER]

    devices = list_audio_devices()
    if not devices:
        return [WAVE_MAPPER]

    preferred_id = get_preferred_device_id()

    if lowered == "auto":
        physical = [
            idx for idx, name in devices
            if idx != preferred_id and not any(marker in name.lower() for marker in _VIRTUAL_MARKERS)
        ]
        return _dedupe_preserve_order([WAVE_MAPPER] + physical)

    if lowered == "all":
        others = [idx for idx, _ in devices if idx != preferred_id]
        return _dedupe_preserve_order([WAVE_MAPPER] + others)

    valid_ids = {d[0] for d in devices}
    resolved = []
    for token in (t.strip() for t in pref.split(",") if t.strip()):
        tok_low = token.lower()
        if tok_low == "default":
            resolved.append(WAVE_MAPPER)
        elif token.isdigit():
            idx = int(token)
            if idx in valid_ids:
                resolved.append(idx)
        else:
            resolved.extend(idx for idx, name in devices if tok_low in name.lower())

    deduped = _dedupe_preserve_order(resolved)
    return deduped if deduped else [WAVE_MAPPER]


class SoundAlarm:
    """Pengontrol suara alarm non-blocking berbasis state FallAlarm."""

    def __init__(self, enabled: bool = True, device: str = "auto"):
        self.enabled = bool(enabled)
        self.device_pref = (device or "auto").strip()
        self._lock = threading.Lock()
        self._playing_siren = False
        self._last_cd_tick = None
        self._active_streams = []
        self._siren_pcm = build_siren_pcm_bytes()
        self._tick_pcm = build_countdown_beep_pcm_bytes()
        self.target_device_ids = resolve_target_device_ids(self.device_pref)

    def describe_targets(self) -> str:
        dev_map = dict(list_audio_devices())
        preferred_id = get_preferred_device_id()
        names = []
        for did in self.target_device_ids:
            if did == WAVE_MAPPER:
                if preferred_id is not None and preferred_id in dev_map:
                    names.append(f"Default Windows -> [{preferred_id}] {dev_map[preferred_id]}")
                else:
                    names.append("Default Windows (WAVE_MAPPER)")
            else:
                names.append(f"[{did}] {dev_map.get(did, 'Unknown')}")
        return ", ".join(names)

    def _close_streams(self):
        if _winmm is None:
            self._active_streams.clear()
            self._playing_siren = False
            return

        for handle, hdr, _buf in self._active_streams:
            try:
                _winmm.waveOutReset(handle)
                _winmm.waveOutUnprepareHeader(handle, ctypes.byref(hdr), ctypes.sizeof(hdr))
                _winmm.waveOutClose(handle)
            except Exception:
                pass
        self._active_streams.clear()
        self._playing_siren = False

    def _play_pcm(self, pcm_bytes: bytes, loop: bool) -> bool:
        if _winmm is None:
            return False

        self._close_streams()
        fmt = _WAVEFORMATEX(
            wFormatTag=1,
            nChannels=2,
            nSamplesPerSec=SAMPLE_RATE,
            nAvgBytesPerSec=SAMPLE_RATE * 4,
            nBlockAlign=4,
            wBitsPerSample=16,
            cbSize=0,
        )

        opened_any = False
        for dev_id in self.target_device_ids:
            handle = wintypes.HANDLE()
            if _winmm.waveOutOpen(ctypes.byref(handle), dev_id, ctypes.byref(fmt), 0, 0, CALLBACK_NULL) != 0:
                continue

            buf = ctypes.create_string_buffer(pcm_bytes)
            hdr = _WAVEHDR()
            hdr.lpData = ctypes.cast(buf, ctypes.c_char_p)
            hdr.dwBufferLength = len(pcm_bytes)
            if loop:
                hdr.dwFlags = WHDR_BEGINLOOP | WHDR_ENDLOOP
                hdr.dwLoops = 0xFFFFFFFF

            if _winmm.waveOutPrepareHeader(handle, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                _winmm.waveOutClose(handle)
                continue

            if _winmm.waveOutWrite(handle, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                _winmm.waveOutUnprepareHeader(handle, ctypes.byref(hdr), ctypes.sizeof(hdr))
                _winmm.waveOutClose(handle)
                continue

            self._active_streams.append((handle, hdr, buf))
            opened_any = True

        return opened_any

    def update(self, state: str, countdown_left=None):
        """Menyesuaikan bunyi alarm dengan state deteksi jatuh saat ini."""
        with self._lock:
            if not self.enabled:
                if self._active_streams:
                    self._close_streams()
                self._last_cd_tick = None
                return

            if state == "ALARM":
                self._last_cd_tick = None
                if not self._playing_siren:
                    if not self._play_pcm(self._siren_pcm, loop=True):
                        threading.Thread(target=lambda: print("\a", end="", flush=True), daemon=True).start()
                    self._playing_siren = True
            elif state == "COUNTDOWN":
                if self._playing_siren:
                    self._close_streams()
                if countdown_left is not None:
                    tick_sec = max(0, int(math.ceil(countdown_left)))
                    if tick_sec != self._last_cd_tick and tick_sec > 0:
                        self._last_cd_tick = tick_sec
                        self._play_pcm(self._tick_pcm, loop=False)
            else:
                self._last_cd_tick = None
                if self._active_streams:
                    self._close_streams()

    def stop(self):
        """Menghentikan seluruh bunyi alarm segera."""
        with self._lock:
            self._last_cd_tick = None
            self._close_streams()

    def toggle_mute(self) -> bool:
        """Mengaktifkan/menonaktifkan suara alarm (mengembalikan status aktif terbaru)."""
        with self._lock:
            self.enabled = not self.enabled
            if not self.enabled:
                self._last_cd_tick = None
                self._close_streams()
            return self.enabled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Uji Coba Alarm Suara Speaker Windows")
    parser.add_argument("--device", default="auto", help="auto | default | nama perangkat | indeks")
    parser.add_argument("--list-devices", action="store_true", help="Tampilkan daftar perangkat audio Windows")
    args = parser.parse_args()

    print("=" * 60)
    print("UJI COBA ALARM SUARA (WINDOWS MULTIMEDIA / WINMM)")
    print("=" * 60)
    print("Perangkat Audio Terdeteksi:")
    for did, dname in list_audio_devices():
        print(f"  [{did}] {dname}")

    if args.list_devices:
        raise SystemExit(0)

    alarm = SoundAlarm(enabled=True, device=args.device)
    print(f"Target Output ({args.device}): {alarm.describe_targets()}")
    print("=" * 60)
    try:
        print("[INFO] Menguji bip countdown (2 detik)...")
        alarm.update("COUNTDOWN", countdown_left=2.0)
        time.sleep(1.0)
        alarm.update("COUNTDOWN", countdown_left=1.0)
        time.sleep(1.0)

        print("[INFO] Menguji sirene ALARM DARURAT (3 detik)...")
        alarm.update("ALARM")
        time.sleep(3.0)
    finally:
        alarm.stop()
        print("[SUKSES] Uji coba alarm suara selesai dan dihentikan.")

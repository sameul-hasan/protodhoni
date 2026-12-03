"""Audio I/O, windowing, waveform augmentation, and device selection utilities."""
from __future__ import annotations

import io
import unicodedata
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 16000
WIN_S = 1.5
WIN = int(SR * WIN_S)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).strip()


def to_float_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        y = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        y = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        y = (x.astype(np.float32) - 128.0) / 128.0
    else:
        y = x.astype(np.float32)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 1.0:
        y = y / peak
    return y


def load_wav(src: str | Path | io.BytesIO, target_sr: int = SR) -> np.ndarray:
    sr, data = wavfile.read(src)
    x = to_float_mono(data)
    if sr != target_sr and len(x) > 0:
        g = int(np.gcd(sr, target_sr))
        x = resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    return x


def trim_silence(x: np.ndarray, sr: int = SR, min_s: float = 0.25) -> np.ndarray:
    min_samples = int(min_s * sr)
    if len(x) <= min_samples:
        return x
    hop = 160
    win = 400
    if len(x) < win:
        return x
    n_frames = (len(x) - win) // hop + 1
    rms = np.array(
        [np.sqrt(np.mean(x[i * hop : i * hop + win] ** 2) + 1e-12) for i in range(n_frames)],
        dtype=np.float32,
    )
    thresh = max(float(rms.max()) * 10 ** (-45 / 20), 1e-4)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return x
    pad = int(0.05 * sr)
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(x), int(active[-1]) * hop + win + pad)
    trimmed = x[start:end]
    if len(trimmed) < min_samples:
        center = (start + end) // 2
        s = max(0, center - min_samples // 2)
        e = min(len(x), s + min_samples)
        s = max(0, e - min_samples)
        return x[s:e]
    return trimmed


def fit_window(x: np.ndarray, win: int = WIN, rng: np.random.Generator | None = None) -> np.ndarray:
    """Fit variable-length clip into a fixed `win`-sample window."""
    if len(x) == win:
        return x.astype(np.float32, copy=False)
    if len(x) > win:
        if rng is not None:
            start = int(rng.integers(0, len(x) - win + 1))
        else:
            start = (len(x) - win) // 2
        return x[start : start + win].astype(np.float32, copy=False)
    out = np.zeros(win, dtype=np.float32)
    if rng is not None:
        offset = int(rng.integers(0, win - len(x) + 1))
    else:
        offset = (win - len(x)) // 2
    out[offset : offset + len(x)] = x
    return out


def augment_waveform(
    x: np.ndarray,
    rng: np.random.Generator,
    min_snr_db: float = 12.0,
    max_snr_db: float = 32.0,
) -> np.ndarray:
    """Apply lightweight waveform augmentations (speed, gain, additive noise, time mask)."""
    y = x.astype(np.float32, copy=True)
    # 1. Speed perturbation (0.93x - 1.07x)
    if rng.random() < 0.6 and len(y) > 800:
        rate = float(rng.uniform(0.93, 1.07))
        new_len = max(400, int(round(len(y) / rate)))
        xp = np.linspace(0.0, 1.0, len(y), dtype=np.float32)
        xq = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        y = np.interp(xq, xp, y).astype(np.float32)

    # 2. Fit to fixed window with random placement
    y = fit_window(y, WIN, rng=rng)

    # 3. Gain jitter
    y = y * float(rng.uniform(0.6, 1.4))

    # 4. Additive white/pink-like noise
    if rng.random() < 0.7:
        sig_rms = float(np.sqrt(np.mean(y**2) + 1e-9))
        snr_db = float(rng.uniform(min_snr_db, max_snr_db))
        noise_rms = max(sig_rms / (10.0 ** (snr_db / 20.0)), 1e-4)
        y = y + rng.normal(0.0, noise_rms, size=len(y)).astype(np.float32)

    # 5. Short time mask (simulating SpecAugment time masking in waveform domain)
    if rng.random() < 0.4:
        mask_len = int(rng.integers(320, 1920))
        start = int(rng.integers(0, max(1, len(y) - mask_len)))
        y[start : start + mask_len] = 0.0

    return np.clip(y, -1.0, 1.0).astype(np.float32)


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

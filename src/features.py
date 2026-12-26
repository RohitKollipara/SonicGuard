"""Audio loading and feature extraction."""
import hashlib
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

from .config import SR, N_FFT, HOP, N_MELS, CONTEXT, DATA_DIR

CACHE_DIR = DATA_DIR / "cache"   # delete this folder if you change load_audio or any feature setting


def load_audio(path, sr: int = SR) -> np.ndarray:
    """Load a wav as mono float32. Multi-channel files (MIMII has 8 mics) use channel 0."""
    y, file_sr = sf.read(str(path), always_2d=True, dtype="float32")
    y = y[:, 0]
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def log_mel(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Log-mel spectrogram, shape (n_mels, T), in dB."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0
    )
    return librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)


def stack_frames(mel: np.ndarray, context: int = CONTEXT) -> np.ndarray:
    """Stack `context` consecutive frames -> (n_vectors, context * n_mels)."""
    n_mels, t = mel.shape
    n = t - context + 1
    if n <= 0:
        raise ValueError(f"Clip too short: {t} frames, need at least {context}")
    vecs = np.zeros((n, context * n_mels), dtype=np.float32)
    for c in range(context):
        vecs[:, c * n_mels:(c + 1) * n_mels] = mel[:, c:c + n].T
    return vecs


def clip_vectors(path, sr: int = SR) -> np.ndarray:
    """wav path -> stacked mel vectors, cached with file size/mtime + DSP config."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}|{sr}|{N_FFT}|{HOP}|{N_MELS}|{CONTEXT}"
    f = CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".npy")
    if f.exists():
        return np.load(f)
    v = stack_frames(log_mel(load_audio(p, sr=sr), sr=sr))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(f, v)
    return v


def mfcc_stats(y: np.ndarray, sr: int = SR, n_mfcc: int = 20) -> np.ndarray:
    """Clip-level MFCC mean + std (used by the baseline model)."""
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=N_FFT, hop_length=HOP)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)]).astype(np.float32)
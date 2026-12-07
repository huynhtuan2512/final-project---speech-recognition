"""MFCC, energy, and time derivatives with a content-addressed raw feature cache."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft, rfftfreq
from scipy.signal import savgol_filter

from . import audio, preprocessing
from .io import atomic_write, digest
from .preprocessing import frame_sizes, frames, preprocess


@lru_cache(maxsize=16)
def mel_filters(sample_rate, fft_size, count):
    nyquist = sample_rate / 2
    mel = np.linspace(0, 2595 * np.log10(1 + nyquist / 700), count + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    freqs = rfftfreq(fft_size, 1 / sample_rate)
    up = (freqs - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    down = (hz[2:, None] - freqs) / (hz[2:] - hz[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(up, down))
    if np.any(filters.sum(axis=1) == 0):
        raise ValueError("Mel filters need a larger FFT or fewer bands")
    return filters


def spectral_features(audio, config):
    cfg = config["features"]
    pre = config["preprocessing"]
    frame, hop = frame_sizes(audio.sample_rate, pre)
    if cfg["n_fft"] < frame or cfg["window"] != "hamming":
        raise ValueError("Expected Hamming window and FFT at least one frame long")
    emphasized = audio.speech.copy()
    emphasized[1:] -= pre["pre_emphasis"] * audio.speech[:-1]
    windows = frames(emphasized, frame, hop)
    power = np.abs(rfft(windows * np.hamming(frame), n=cfg["n_fft"], axis=1)) ** 2 / cfg["n_fft"]
    log_mel = np.log(np.maximum(power @ mel_filters(
        audio.sample_rate, cfg["n_fft"], cfg["n_mels"]
    ).T, 1e-12))
    return power, dct(log_mel, type=2, axis=1, norm="ortho")


def valid_features(value):
    return (value.ndim == 2 and value.shape[0] >= 3 and value.shape[1] == 39
            and value.dtype == np.float64 and np.isfinite(value).all())


def extract_features(audio, config):
    cfg = config["features"]
    if cfg["dimensions"] != 39:
        raise ValueError("BT4 requires exactly 39 feature dimensions")
    _, mfcc = spectral_features(audio, config)
    if cfg["mode"] == "mfcc12_log_energy":
        frame, hop = frame_sizes(audio.sample_rate, config["preprocessing"])
        energy = np.log(np.maximum(np.mean(frames(audio.speech, frame, hop) ** 2, axis=1), 1e-12))
        static = np.column_stack((mfcc[:, 1:13], energy))
    elif cfg["mode"] == "mfcc_c0":
        static = mfcc[:, :13]
    else:
        raise ValueError(f"Unknown MFCC mode: {cfg['mode']}")
    width = min(cfg["delta_width"], len(static))
    width -= (width + 1) % 2
    if width < 3:
        raise ValueError("Need at least three frames for delta and acceleration")
    delta = savgol_filter(static, width, 1, deriv=1, axis=0)
    acceleration = savgol_filter(static, width, 2, deriv=2, axis=0)
    value = np.column_stack((static, delta, acceleration))
    if not valid_features(value):
        raise ValueError("Invalid MFCC array")
    return value


@lru_cache(maxsize=1)
def feature_version():
    return [digest(Path(__file__)), digest(Path(preprocessing.__file__)),
            digest(Path(audio.__file__))]


def cached_features(path, config, cache_dir, *, source_hash=None):
    setup = {key: config[key] for key in ("sample_rate", "preprocessing", "features")}
    key = json.dumps([source_hash or digest(path), feature_version(), setup], sort_keys=True)
    target = Path(cache_dir) / (hashlib.sha256(key.encode()).hexdigest() + ".npy")
    try:
        value = np.load(target, allow_pickle=False)
        if valid_features(value):
            return value
    except (ValueError, OSError, EOFError):
        pass
    value = extract_features(preprocess(path, config), config)
    atomic_write(target, lambda stream: np.save(stream, value, allow_pickle=False), binary=True)
    return value

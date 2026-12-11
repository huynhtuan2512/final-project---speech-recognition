"""Short-time energy and ZCR segmentation for isolated words."""
from dataclasses import dataclass
from math import gcd

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import resample_poly

from .audio import open_wave


@dataclass
class Segmentation:
    original: np.ndarray
    speech: np.ndarray
    sample_rate: int
    start: int
    stop: int
    centers: np.ndarray
    energy_db: np.ndarray
    zcr: np.ndarray
    threshold_db: float


def frame_sizes(sample_rate, cfg):
    frame = round(sample_rate * cfg["frame_ms"] / 1000)
    hop = round(sample_rate * cfg["hop_ms"] / 1000)
    if not 1 <= hop <= frame:
        raise ValueError("Expected 1 <= hop <= frame size")
    return frame, hop


def frames(signal, frame, hop):
    return sliding_window_view(signal, frame)[::hop]


def segment(signal, sample_rate, cfg):
    frame, hop = frame_sizes(sample_rate, cfg)
    if len(signal) < frame + 2 * hop or not np.isfinite(signal).all():
        raise ValueError("Audio is too short or nonfinite")
    signal = signal - np.mean(signal)
    windows = frames(signal, frame, hop)
    eps = 1e-12
    energy = 10 * np.log10(np.maximum(np.mean(windows**2, axis=1), eps))
    signs = np.signbit(windows)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    edge = min(12, max(1, len(energy) // 6))
    ends = np.r_[energy[:edge], energy[-edge:]]
    noise = float(np.percentile(ends, 25))
    peak = float(np.max(energy))
    margin = cfg["noise_margin_db"]
    if peak < -65 or peak - noise < 3:
        raise ValueError("No speech region above background")
    threshold = min(noise + margin, peak - 3)
    threshold = max(threshold, peak - 38)
    strong = energy >= threshold
    adjacent = np.r_[strong[1:], False] | np.r_[False, strong[:-1]]
    anchors = np.flatnonzero(strong & adjacent)
    if len(anchors) < 2:
        raise ValueError("No sustained speech region")
    first, last = int(anchors[0]), int(anchors[-1])
    noise_zcr = float(np.median(np.r_[zcr[:edge], zcr[-edge:]]))
    weak = (energy >= max(noise + 3, threshold - 10)) & (zcr >= max(0.04, noise_zcr))
    max_extension = max(1, round(0.08 * sample_rate / hop))
    for _ in range(max_extension):
        if first > 0 and weak[first - 1]:
            first -= 1
        if last + 1 < len(weak) and weak[last + 1]:
            last += 1
    pad = round(sample_rate * cfg["padding_ms"] / 1000)
    start = max(0, first * hop - pad)
    stop = min(len(signal), last * hop + frame + pad)
    if stop - start < frame + 2 * hop:
        raise ValueError("Speech region is too short")
    centers = (np.arange(len(windows)) * hop + frame / 2) / sample_rate
    return Segmentation(signal, signal[start:stop], sample_rate, start, stop,
                        centers, energy, zcr, threshold)


def preprocess(path, config):
    with open_wave(path) as stream:
        source_rate = stream.samplerate
        audio = stream.read(dtype="float64", always_2d=True)
        if len(audio) != stream.frames:
            raise ValueError("Truncated audio frames")
    if not np.isfinite(audio).all():
        raise ValueError("Nonfinite audio")
    signal = audio.mean(axis=1)
    rate = config["sample_rate"]
    if source_rate != rate and len(signal):
        divisor = gcd(source_rate, rate)
        signal = resample_poly(signal, rate // divisor, source_rate // divisor)
    return segment(signal, rate, config["preprocessing"])

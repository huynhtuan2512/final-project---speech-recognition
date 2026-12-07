"""Full-spectrum FFT feature extraction."""

import numpy as np

from src.common.preprocessing import frame_signal


def extract_fft_frames(
    samples: np.ndarray,
    frame_length: int,
    frame_shift: int,
    n_fft: int,
    normalization: str = "none",
) -> np.ndarray:
    """Apply a Hamming window and return the full magnitude FFT per frame."""
    if n_fft < frame_length:
        raise ValueError("NFFT must be at least as large as the frame length")
    frames = frame_signal(samples, frame_length, frame_shift)
    windowed_frames = frames * np.hamming(frame_length)[np.newaxis, :]
    magnitudes = np.abs(np.fft.fft(windowed_frames, n=n_fft, axis=1))
    if normalization == "none":
        return magnitudes
    if normalization != "l1":
        raise ValueError(f"Unsupported FFT spectrum normalization: {normalization!r}")

    frame_sums = np.sum(magnitudes, axis=1, keepdims=True)
    return np.divide(
        magnitudes,
        frame_sums,
        out=np.zeros_like(magnitudes),
        where=frame_sums > 0,
    )


def mean_fft_feature(
    samples: np.ndarray,
    frame_length: int,
    frame_shift: int,
    n_fft: int,
    normalization: str = "none",
) -> np.ndarray:
    """Average frame-level magnitude spectra into one NFFT-dimensional vector."""
    fft_frames = extract_fft_frames(
        samples,
        frame_length,
        frame_shift,
        n_fft,
        normalization,
    )
    return np.mean(fft_frames, axis=0)
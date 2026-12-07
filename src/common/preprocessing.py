"""Signal framing and stable-region helpers."""

import numpy as np


def frame_signal(
    samples: np.ndarray,
    frame_length: int,
    frame_shift: int,
) -> np.ndarray:
    """Return complete, non-padded, left-aligned frames."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional mono signal")
    if frame_length <= 0 or frame_shift <= 0:
        raise ValueError("Frame length and frame shift must be positive")
    if samples.size < frame_length:
        raise ValueError(
            f"Signal has {samples.size} samples, shorter than frame length {frame_length}"
        )

    starts = range(0, samples.size - frame_length + 1, frame_shift)
    return np.stack([samples[start : start + frame_length] for start in starts])


def center_third(samples: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return the middle third of a one-dimensional signal and its local bounds."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional mono signal")
    if samples.size < 3:
        raise ValueError("Signal is too short to divide into three parts")

    start = samples.size // 3
    end = (2 * samples.size) // 3
    middle = samples[start:end]
    if middle.size == 0:
        raise ValueError("Middle third is empty")
    return middle, start, end
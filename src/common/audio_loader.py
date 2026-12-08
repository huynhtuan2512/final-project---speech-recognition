"""Audio loading and validation helpers."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class AudioSignal:
    samples: np.ndarray
    sample_rate: int
    original_channels: int


def load_audio(path: Path, expected_sample_rate: int) -> AudioSignal:
    """Load a WAV file as mono float32 without resampling."""
    path = Path(path)
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Unable to read audio file {path}: {error}") from error

    if samples.size == 0 or samples.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"{path} has sampling rate {sample_rate} Hz; "
            f"expected {expected_sample_rate} Hz"
        )
    if not np.isfinite(samples).all():
        raise ValueError(f"Audio file contains non-finite samples: {path}")

    channels = samples.shape[1]
    if channels > 1:
        logging.info("Converting %s from %d channels to mono", path, channels)
        samples = samples.mean(axis=1)
    else:
        samples = samples[:, 0]

    return AudioSignal(samples=samples, sample_rate=sample_rate, original_channels=channels)
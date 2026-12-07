"""Configurable energy-based vowel boundary detection."""

from dataclasses import dataclass

import numpy as np

from src.common.preprocessing import frame_signal


@dataclass(frozen=True)
class SpeechSegment:
    start_sample: int
    end_sample: int
    peak_frame_rms: float
    threshold_rms: float
    peak_frame_ste: float | None = None
    threshold_ste: float | None = None


def short_time_energy(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frame-center times and linear STE for complete non-overlapping frames."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional mono signal")
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("Sample rate and frame duration must be positive")
    if not np.isfinite(samples).all():
        raise ValueError("Signal contains non-finite samples")

    frame_length = round(sample_rate * frame_ms / 1000)
    if frame_length <= 0:
        raise ValueError("Frame duration is shorter than one sample")
    frames = frame_signal(samples, frame_length, frame_length)
    energies = np.sum(np.square(frames.astype(np.float64)), axis=1)
    frame_centers = (
        np.arange(energies.size, dtype=np.float64) * frame_length + frame_length / 2
    ) / sample_rate
    return frame_centers, energies


def detect_vowel_segment(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float,
    threshold_db: float,
) -> SpeechSegment:
    """Find the longest contiguous run above a relative RMS threshold."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional mono signal")
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("Sample rate and segmentation frame duration must be positive")
    if threshold_db >= 0:
        raise ValueError("Relative energy threshold must be less than 0 dB")

    frame_length = max(1, round(sample_rate * frame_ms / 1000))
    frames = frame_signal(samples, frame_length, frame_length)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 0:
        raise ValueError("Cannot detect a vowel in a silent signal")

    threshold_rms = peak_rms * (10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(frame_rms >= threshold_rms)
    if active.size == 0:
        raise ValueError("No active speech frames found")

    active_runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    longest_run = max(active_runs, key=lambda run: run.size)
    start_sample = int(longest_run[0] * frame_length)
    end_sample = min(int((longest_run[-1] + 1) * frame_length), samples.size)
    if end_sample <= start_sample:
        raise ValueError("Detected vowel segment is empty")

    return SpeechSegment(
        start_sample=start_sample,
        end_sample=end_sample,
        peak_frame_rms=peak_rms,
        threshold_rms=float(threshold_rms),
    )


def detect_vowel_segment_ste(
    samples: np.ndarray,
    sample_rate: int,
    threshold_ste: float,
    frame_ms: float = 25.0,
    minimum_silence_ms: float = 300.0,
) -> SpeechSegment:
    """Detect the longest STE speech region, bridging only short internal silences."""
    if threshold_ste < 0 or not np.isfinite(threshold_ste):
        raise ValueError("STE threshold must be finite and non-negative")
    if minimum_silence_ms < 0 or not np.isfinite(minimum_silence_ms):
        raise ValueError("Minimum silence duration must be finite and non-negative")

    _, ste = short_time_energy(samples, sample_rate, frame_ms)
    frame_length = round(sample_rate * frame_ms / 1000)
    minimum_silence_frames = int(np.ceil(minimum_silence_ms / frame_ms))
    speech = ste >= threshold_ste
    silence_frames = np.flatnonzero(~speech)
    silence_runs = np.split(
        silence_frames,
        np.flatnonzero(np.diff(silence_frames) > 1) + 1,
    )
    for run in silence_runs:
        if (
            run.size
            and run[0] > 0
            and run[-1] < speech.size - 1
            and run.size < minimum_silence_frames
        ):
            speech[run] = True

    active = np.flatnonzero(speech)
    if active.size == 0:
        raise ValueError("No speech frames found above the STE threshold")
    active_runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
    longest_run = max(active_runs, key=lambda run: run.size)
    start_sample = int(longest_run[0] * frame_length)
    end_sample = min(int((longest_run[-1] + 1) * frame_length), np.asarray(samples).size)
    peak_ste = float(np.max(ste[longest_run[0] : longest_run[-1] + 1]))
    peak_rms = float(np.sqrt(peak_ste / frame_length))
    threshold_rms = float(np.sqrt(threshold_ste / frame_length))

    return SpeechSegment(
        start_sample=start_sample,
        end_sample=end_sample,
        peak_frame_rms=peak_rms,
        threshold_rms=threshold_rms,
        peak_frame_ste=peak_ste,
        threshold_ste=float(threshold_ste),
    )
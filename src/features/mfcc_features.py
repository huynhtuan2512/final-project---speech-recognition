"""MFCC extraction for fixed, non-padded frames in Bài 2."""

import numpy as np


N_MFCC = 13
N_MELS = 40


def extract_mfcc_frames(
    samples: np.ndarray,
    sample_rate: int,
    frame_length: int,
    frame_shift: int,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """Return one 13-dimensional librosa MFCC vector per complete frame."""
    samples = np.asarray(samples)
    if samples.ndim != 1:
        raise ValueError("Expected a one-dimensional mono signal")
    if not np.isfinite(samples).all():
        raise ValueError("Signal contains non-finite samples")
    if sample_rate <= 0 or frame_length <= 0 or frame_shift <= 0:
        raise ValueError("Sample rate, frame length, and frame shift must be positive")
    if n_mfcc <= 0:
        raise ValueError("The number of MFCC coefficients must be positive")
    if samples.size < frame_length:
        raise ValueError(
            f"Signal has {samples.size} samples, shorter than frame length "
            f"{frame_length}"
        )

    expected_frames = 1 + (samples.size - frame_length) // frame_shift
    try:
        import librosa

        coefficients = librosa.feature.mfcc(
            y=samples.astype(np.float32, copy=False),
            sr=sample_rate,
            n_mfcc=n_mfcc,
            dct_type=2,
            norm="ortho",
            lifter=0,
            n_fft=frame_length,
            hop_length=frame_shift,
            win_length=frame_length,
            window="hamming",
            center=False,
            n_mels=N_MELS,
        )
    except ImportError as error:
        raise RuntimeError(
            "Unable to load librosa.feature.mfcc or one of its runtime "
            "dependencies. Check the active Python environment."
        ) from error

    if coefficients.shape != (n_mfcc, expected_frames):
        raise RuntimeError(
            "Unexpected librosa MFCC shape: "
            f"{coefficients.shape}, expected {(n_mfcc, expected_frames)}"
        )
    frames = np.asarray(coefficients.T, dtype=np.float64)
    if not np.isfinite(frames).all():
        raise ValueError("MFCC extraction produced non-finite values")
    return frames


def mean_mfcc_feature(
    samples: np.ndarray,
    sample_rate: int,
    frame_length: int,
    frame_shift: int,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """Average frame-level MFCC vectors into one feature vector."""
    frames = extract_mfcc_frames(
        samples,
        sample_rate,
        frame_length,
        frame_shift,
        n_mfcc,
    )
    return np.mean(frames, axis=0)

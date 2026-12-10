"""MFCC with first/second-order dynamic features for Bài 3.

The 13 static coefficients come from the same Bài 2 extractor
(`extract_mfcc_frames`), so N_MFCC=13 in Bài 3 is exactly the Bài 2 feature.
N_MFCC=26 appends delta coefficients and N_MFCC=39 appends delta and
delta-delta coefficients.
"""

import numpy as np

from src.features.mfcc_features import N_MFCC, extract_mfcc_frames


N_MFCC_VALUES = (13, 26, 39)
DELTA_WIDTH = 5  # regression window of +/-2 frames (HTK default DELTAWINDOW=2)


def add_dynamic_features(static: np.ndarray, n_features: int) -> np.ndarray:
    """Append delta (26) or delta + delta-delta (39) to (n_frames, 13) MFCCs."""
    static = np.asarray(static, dtype=np.float64)
    if static.ndim != 2 or static.shape[1] != N_MFCC or static.shape[0] == 0:
        raise ValueError(f"Static MFCC matrix must have shape (n_frames, {N_MFCC})")
    if n_features not in N_MFCC_VALUES:
        raise ValueError(f"n_features must be one of {N_MFCC_VALUES}")
    if n_features == N_MFCC:
        return static.copy()

    import librosa

    # mode="nearest" repeats edge frames, so very short stable regions work too.
    delta = librosa.feature.delta(
        static.T, width=DELTA_WIDTH, order=1, axis=-1, mode="nearest"
    ).T
    blocks = [static, delta]
    if n_features == 39:
        delta2 = librosa.feature.delta(
            static.T, width=DELTA_WIDTH, order=2, axis=-1, mode="nearest"
        ).T
        blocks.append(delta2)
    features = np.hstack(blocks)
    if not np.isfinite(features).all():
        raise ValueError("Dynamic MFCC features contain non-finite values")
    return features


def extract_mfcc_sequence(
    samples: np.ndarray,
    sample_rate: int,
    frame_length: int,
    frame_shift: int,
    n_features: int,
) -> np.ndarray:
    """Return the (n_frames, n_features) observation sequence for one file."""
    static = extract_mfcc_frames(
        samples, sample_rate, frame_length, frame_shift, N_MFCC
    )
    return add_dynamic_features(static, n_features)

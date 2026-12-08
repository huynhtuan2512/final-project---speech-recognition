"""Per-vowel K-means centroids and nearest-centroid classification."""

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans


N_MFCC = 13
KMEANS_RANDOM_STATE = 42
KMEANS_N_INIT = 10


def fit_vowel_kmeans(
    frames_by_vowel: Mapping[str, np.ndarray],
    labels: Sequence[str],
    n_clusters: int,
    random_state: int = KMEANS_RANDOM_STATE,
) -> dict[str, np.ndarray]:
    """Fit an independent K-means model to each vowel's MFCC frames."""
    if n_clusters <= 0:
        raise ValueError("K must be a positive integer")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Vowel labels must be non-empty and unique")

    centers_by_vowel = {}
    for label in labels:
        if label not in frames_by_vowel:
            raise ValueError(f"Missing MFCC frames for vowel {label!r}")
        frames = np.asarray(frames_by_vowel[label], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != N_MFCC:
            raise ValueError(
                f"MFCC frames for {label!r} must have shape (n, {N_MFCC})"
            )
        if not np.isfinite(frames).all():
            raise ValueError(f"MFCC frames for {label!r} contain non-finite values")
        if frames.shape[0] < n_clusters:
            raise ValueError(
                f"Vowel {label!r} has {frames.shape[0]} frames, fewer than K="
                f"{n_clusters}"
            )

        estimator = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=KMEANS_N_INIT,
            algorithm="lloyd",
        )
        centers = estimator.fit(frames).cluster_centers_
        if centers.shape != (n_clusters, N_MFCC):
            raise RuntimeError(
                f"K-means for {label!r} returned centers with shape "
                f"{centers.shape}; expected {(n_clusters, N_MFCC)}"
            )
        centers_by_vowel[label] = np.asarray(centers, dtype=np.float64)
    return centers_by_vowel


def predict_nearest_centroid(
    feature: np.ndarray,
    centers_by_vowel: Mapping[str, np.ndarray],
    labels: Sequence[str],
) -> tuple[str, float, int, dict[str, float]]:
    """Predict by minimum Euclidean distance to the 5 × K vowel centroids."""
    feature = np.asarray(feature, dtype=np.float64)
    if feature.shape != (N_MFCC,):
        raise ValueError(f"Input MFCC vector must have shape ({N_MFCC},)")
    if not labels:
        raise ValueError("At least one vowel label is required")

    nearest_distances = {}
    nearest_indices = {}
    for label in labels:
        if label not in centers_by_vowel:
            raise ValueError(f"Missing K-means centers for vowel {label!r}")
        centers = np.asarray(centers_by_vowel[label], dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != N_MFCC or centers.shape[0] == 0:
            raise ValueError(
                f"K-means centers for {label!r} must have shape (K, {N_MFCC})"
            )
        if not np.isfinite(centers).all():
            raise ValueError(f"K-means centers for {label!r} contain non-finite values")
        distances = np.linalg.norm(centers - feature[np.newaxis, :], axis=1)
        nearest_index = int(np.argmin(distances))
        nearest_distances[label] = float(distances[nearest_index])
        nearest_indices[label] = nearest_index

    predicted_label = min(labels, key=lambda label: nearest_distances[label])
    return (
        predicted_label,
        nearest_distances[predicted_label],
        nearest_indices[predicted_label],
        nearest_distances,
    )

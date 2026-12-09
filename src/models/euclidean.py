"""Template construction and Euclidean-distance classification."""

from collections.abc import Mapping, Sequence

import numpy as np


def build_templates(
    speaker_features: Mapping[str, Sequence[np.ndarray]],
    labels: Sequence[str],
) -> dict[str, np.ndarray]:
    """Average speaker-level vectors to create one template per label."""
    templates: dict[str, np.ndarray] = {}
    for label in labels:
        vectors = [np.asarray(vector, dtype=np.float64) for vector in speaker_features[label]]
        if not vectors:
            raise ValueError(f"No training vectors were provided for label {label!r}")
        if any(vector.ndim != 1 for vector in vectors):
            raise ValueError(f"Training features for {label!r} must be one-dimensional")
        if len({vector.shape for vector in vectors}) != 1:
            raise ValueError(f"Training vectors for {label!r} have different dimensions")
        templates[label] = np.mean(np.stack(vectors), axis=0)
    return templates


def euclidean_distances(
    feature: np.ndarray,
    templates: Mapping[str, np.ndarray],
    labels: Sequence[str],
) -> dict[str, float]:
    """Compute Euclidean distance from one feature vector to each template."""
    feature = np.asarray(feature, dtype=np.float64)
    if feature.ndim != 1:
        raise ValueError("Input feature must be one-dimensional")
    distances = {}
    for label in labels:
        template = np.asarray(templates[label], dtype=np.float64)
        if template.shape != feature.shape:
            raise ValueError(
                f"Feature dimension {feature.size} does not match "
                f"template {label!r} dimension {template.size}"
            )
        distances[label] = float(np.linalg.norm(feature - template))
    return distances


def predict_label(
    feature: np.ndarray,
    templates: Mapping[str, np.ndarray],
    labels: Sequence[str],
) -> tuple[str, dict[str, float]]:
    """Choose the closest template, preserving label order for exact ties."""
    if not labels:
        raise ValueError("At least one label is required")
    distances = euclidean_distances(feature, templates, labels)
    prediction = min(labels, key=lambda label: distances[label])
    return prediction, distances
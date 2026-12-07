"""CSV output and classification metrics for Bài 1."""

import csv
from pathlib import Path
from typing import Any

import numpy as np


PREDICTION_COLUMNS = (
    "speaker_id",
    "filename",
    "true_label",
    "predicted_label",
    "distance_a",
    "distance_e",
    "distance_i",
    "distance_o",
    "distance_u",
    "is_correct",
    "result",
    "n_fft",
    "n_frames",
    "segment_start_s",
    "segment_end_s",
    "segment_duration_s",
    "segmentation_method",
    "threshold_ste",
    "threshold_db",
    "spectrum_normalization",
)


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def accuracy(predictions: list[dict[str, Any]]) -> tuple[int, int, float]:
    total = len(predictions)
    correct = sum(bool(row["is_correct"]) for row in predictions)
    return correct, total, (100.0 * correct / total if total else 0.0)


def confusion_matrix(
    predictions: list[dict[str, Any]],
    labels: tuple[str, ...],
) -> np.ndarray:
    label_indices = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in predictions:
        true_label = row["true_label"]
        predicted_label = row["predicted_label"]
        if true_label not in label_indices or predicted_label not in label_indices:
            raise ValueError(
                f"Unexpected confusion-matrix label: {true_label!r}, {predicted_label!r}"
            )
        matrix[label_indices[true_label], label_indices[predicted_label]] += 1
    return matrix


def per_class_metrics(
    matrix: np.ndarray,
    labels: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Return one-vs-rest precision, recall, F1, and support per label."""
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError("Confusion matrix dimensions do not match label count")

    metrics = []
    for index, label in enumerate(labels):
        true_positive = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        metrics.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "support": support,
            }
        )
    return metrics


def write_confusion_matrix(path: Path, matrix: np.ndarray, labels: tuple[str, ...]) -> None:
    rows = [
        {"true_label": label, **{column: int(matrix[row, index]) for index, column in enumerate(labels)}}
        for row, label in enumerate(labels)
    ]
    write_csv(path, ("true_label", *labels), rows)
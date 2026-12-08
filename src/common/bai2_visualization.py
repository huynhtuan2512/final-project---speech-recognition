"""Visualization helpers for the MFCC and K-means experiment."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


def plot_mfcc_means(
    means_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    coefficients = np.arange(13)
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(labels):
        mean = np.asarray(means_by_vowel[label], dtype=np.float64)
        if mean.shape != (13,):
            raise ValueError(f"Mean MFCC for {label!r} must have 13 coefficients")
        axis.plot(
            coefficients,
            mean,
            marker="o",
            linewidth=1.2,
            color=colors(index),
            label=f"/{label}/",
        )
    axis.set(
        title="Mean MFCC coefficients by vowel (training speakers)",
        xlabel="MFCC coefficient index",
        ylabel="Mean coefficient value",
        xticks=coefficients,
    )
    axis.grid(True, alpha=0.25)
    axis.legend(title="Vowel")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_mfcc_2d_by_vowel(
    frames_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    path: Path,
) -> None:
    """Plot training stable-region MFCC frames using coefficients 2 and 3."""
    dimensions = (1, 2)
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(labels):
        if label not in frames_by_vowel:
            raise ValueError(f"Missing MFCC frames for vowel {label!r}")
        frames = np.asarray(frames_by_vowel[label], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 13 or frames.shape[0] == 0:
            raise ValueError(
                f"MFCC frames for {label!r} must have non-empty shape (n, 13)"
            )
        if not np.isfinite(frames).all():
            raise ValueError(f"MFCC frames for {label!r} contain non-finite values")
        axis.scatter(
            frames[:, dimensions[0]],
            frames[:, dimensions[1]],
            s=18,
            alpha=0.55,
            color=colors(index),
            label=f"/{label}/ (n={frames.shape[0]})",
        )
    axis.set(
        title="Training stable-region MFCC frames (coefficients 2 and 3)",
        xlabel="MFCC coefficient 2",
        ylabel="MFCC coefficient 3",
    )
    axis.grid(True, alpha=0.25)
    axis.legend(title="Vowel / frame count")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_kmeans_accuracy(
    summary_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    k_values = [int(row["k"]) for row in summary_rows]
    accuracies = [float(row["accuracy_percent"]) for row in summary_rows]
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = axis.bar([str(k) for k in k_values], accuracies, color="#376996")
    for bar, accuracy in zip(bars, accuracies):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{accuracy:.2f}%",
            ha="center",
            va="bottom",
        )
    axis.set(
        title="MFCC + K-means test accuracy",
        xlabel="K clusters per vowel",
        ylabel="Accuracy (%)",
        ylim=(0, 100),
    )
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_kmeans_confusion_matrix(
    matrix: np.ndarray,
    labels: tuple[str, ...],
    n_clusters: int,
    path: Path,
) -> None:
    correct_ties, error_row_ties = _confusion_matrix_highlight_indices(matrix)
    figure, axis = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of files")
    axis.set(
        title=f"Confusion matrix (K={n_clusters})",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )

    for index in correct_ties:
        axis.add_patch(
            plt.Rectangle(
                (index - 0.5, index - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#2a9d8f",
                linewidth=2.5,
            )
        )

    if error_row_ties:
        for row in error_row_ties:
            axis.add_patch(
                plt.Rectangle(
                    (-0.5, row - 0.5),
                    len(labels),
                    1,
                    fill=False,
                    edgecolor="#f4a261",
                    linewidth=2.5,
                )
            )
    else:
        axis.text(
            0.5,
            -0.18,
            "No misclassifications",
            transform=axis.transAxes,
            ha="center",
            va="top",
            color="#2a7f62",
            fontweight="bold",
        )

    legend_handles = []
    if correct_ties:
        correct_labels = ", ".join(
            f"/{labels[index]}/ ({int(matrix[index, index])} correct)"
            for index in correct_ties
        )
        legend_handles.append(
            Patch(
                edgecolor="#2a9d8f",
                facecolor="none",
                linewidth=2.5,
                label=f"Most correctly recognized: {correct_labels}",
            )
        )
    if error_row_ties:
        row_errors = matrix.sum(axis=1) - np.diag(matrix)
        error_labels = ", ".join(
            f"/{labels[index]}/ ({int(row_errors[index])} errors)"
            for index in error_row_ties
        )
        legend_handles.append(
            Patch(
                edgecolor="#f4a261",
                facecolor="none",
                linewidth=2.5,
                label=f"Most misclassified: {error_labels}",
            )
        )
    if legend_handles:
        axis.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0, -0.12))

    text_threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > text_threshold else "black",
            )
    axis.set_xticks(np.arange(len(labels)) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(labels)) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _confusion_matrix_highlight_indices(
    matrix: np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square")
    if matrix.size == 0:
        return (), ()

    diagonal = np.diag(matrix)
    correct_ties = (
        tuple(int(index) for index in np.flatnonzero(diagonal == diagonal.max()))
        if diagonal.max() > 0
        else ()
    )
    row_errors = matrix.sum(axis=1) - diagonal
    most_errors = int(row_errors.max())
    error_row_ties = (
        tuple(
            int(index)
            for index in np.flatnonzero(row_errors == most_errors)
        )
        if most_errors > 0
        else ()
    )
    return correct_ties, error_row_ties

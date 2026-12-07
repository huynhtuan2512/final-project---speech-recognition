"""Visualization helpers for the MFCC and K-means experiment."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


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

    diagonal = np.diag(matrix)
    if diagonal.size and diagonal.max() > 0:
        for index in np.flatnonzero(diagonal == diagonal.max()):
            axis.add_patch(
                plt.Rectangle(
                    (index - 0.5, index - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#e76f51",
                    linewidth=2.5,
                )
            )

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    if off_diagonal.max() > 0:
        for row, column in np.argwhere(off_diagonal == off_diagonal.max()):
            axis.add_patch(
                plt.Rectangle(
                    (column - 0.5, row - 0.5),
                    1,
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

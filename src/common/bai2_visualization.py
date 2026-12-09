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


def plot_kmeans_clusters_2d(
    frames_by_vowel: dict[str, np.ndarray],
    centers_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    n_clusters: int,
    path: Path,
) -> None:
    """Project full-dimensional K-means assignments and centers onto MFCC 2/3."""
    dimensions = (1, 2)
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
        constrained_layout=True,
        squeeze=False,
    )
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(labels):
        if label not in frames_by_vowel or label not in centers_by_vowel:
            raise ValueError(f"Missing K-means data for vowel {label!r}")
        frames = np.asarray(frames_by_vowel[label], dtype=np.float64)
        centers = np.asarray(centers_by_vowel[label], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 13 or frames.shape[0] == 0:
            raise ValueError(
                f"MFCC frames for {label!r} must have non-empty shape (n, 13)"
            )
        if centers.shape != (n_clusters, 13):
            raise ValueError(
                f"K-means centers for {label!r} must have shape "
                f"({n_clusters}, 13)"
            )
        if not np.isfinite(frames).all() or not np.isfinite(centers).all():
            raise ValueError(f"K-means data for {label!r} contains non-finite values")

        cluster_ids = np.argmin(
            np.linalg.norm(frames[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2),
            axis=1,
        )
        axis = axes.flat[index]
        for cluster_id in range(n_clusters):
            cluster_frames = frames[cluster_ids == cluster_id]
            if cluster_frames.size:
                axis.scatter(
                    cluster_frames[:, dimensions[0]],
                    cluster_frames[:, dimensions[1]],
                    s=14,
                    alpha=0.5,
                    color=colors(cluster_id),
                    label=f"Cluster {cluster_id + 1}",
                )
        axis.scatter(
            centers[:, dimensions[0]],
            centers[:, dimensions[1]],
            marker="X",
            s=110,
            color="black",
            edgecolor="white",
            linewidth=0.7,
            label="Centroid",
            zorder=3,
        )
        axis.set_title(f"/{label}/")
        axis.set_xlabel("MFCC coefficient 2")
        axis.set_ylabel("MFCC coefficient 3")
        axis.grid(True, alpha=0.2)

    for axis in axes.flat[len(labels):]:
        axis.set_visible(False)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncol=n_clusters + 1)
    figure.suptitle(
        f"K-means clusters fitted in 13D, shown on MFCC coefficients 2 and 3 (K={n_clusters})"
    )
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_vowel_accuracy(
    matrix: np.ndarray,
    labels: tuple[str, ...],
    path: Path,
) -> None:
    """Plot per-vowel recall as accuracy over each true-label row."""
    matrix = np.asarray(matrix)
    if matrix.shape != (len(labels), len(labels)):
        raise ValueError("Confusion matrix dimensions do not match label count")
    support = matrix.sum(axis=1)
    correct = np.diag(matrix)
    accuracy = np.divide(
        correct * 100.0,
        support,
        out=np.zeros(len(labels), dtype=np.float64),
        where=support > 0,
    )
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = axis.bar(labels, accuracy, color="#548c74")
    for bar, count, total in zip(bars, correct, support):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(count)}/{int(total)} ({bar.get_height():.1f}%)",
            ha="center",
            va="bottom",
        )
    axis.set(
        title="Per-vowel recognition accuracy",
        xlabel="True vowel",
        ylabel="Accuracy (%)",
        ylim=(0, 110),
    )
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_mfcc_distributions(
    frames_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    path: Path,
) -> None:
    """Compare training-frame distributions for MFCC coefficients 2 and 3."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, coefficient_index in zip(axes, (1, 2)):
        distributions = []
        for label in labels:
            if label not in frames_by_vowel:
                raise ValueError(f"Missing MFCC frames for vowel {label!r}")
            frames = np.asarray(frames_by_vowel[label], dtype=np.float64)
            if frames.ndim != 2 or frames.shape[1] != 13 or frames.shape[0] == 0:
                raise ValueError(
                    f"MFCC frames for {label!r} must have non-empty shape (n, 13)"
                )
            if not np.isfinite(frames).all():
                raise ValueError(f"MFCC frames for {label!r} contain non-finite values")
            distributions.append(frames[:, coefficient_index])
        axis.boxplot(distributions)
        axis.set_xticks(np.arange(1, len(labels) + 1), labels)
        axis.set(
            title=f"MFCC coefficient {coefficient_index + 1}",
            xlabel="Vowel",
            ylabel="Coefficient value",
        )
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Training MFCC distributions by vowel")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_mfcc_heatmaps(
    frames_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    path: Path,
) -> None:
    """Show frame-by-frame MFCC coefficients for representative training files."""
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
        constrained_layout=True,
        squeeze=False,
    )
    for index, label in enumerate(labels):
        if label not in frames_by_vowel:
            raise ValueError(f"Missing representative MFCC frames for vowel {label!r}")
        frames = np.asarray(frames_by_vowel[label], dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 13 or frames.shape[0] == 0:
            raise ValueError(
                f"Representative MFCC frames for {label!r} must have shape (n, 13)"
            )
        if not np.isfinite(frames).all():
            raise ValueError(f"Representative MFCC frames for {label!r} are non-finite")
        axis = axes.flat[index]
        image = axis.imshow(
            frames.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
        )
        axis.set(
            title=f"/{label}/",
            xlabel="Frame index",
            ylabel="MFCC coefficient",
            yticks=np.arange(13),
            yticklabels=np.arange(1, 14),
        )
        figure.colorbar(image, ax=axis, label="MFCC value", fraction=0.046, pad=0.04)
    for axis in axes.flat[len(labels):]:
        axis.set_visible(False)
    figure.suptitle("MFCC time-frequency maps: one training file per vowel")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_segmentation_examples(
    records_by_vowel: dict[str, Any],
    labels: tuple[str, ...],
    path: Path,
) -> None:
    """Show waveform, detected vowel interval, and stable middle third."""
    figure, axes = plt.subplots(
        len(labels),
        1,
        figsize=(11, 9),
        constrained_layout=True,
        squeeze=False,
        sharex=True,
    )
    for index, label in enumerate(labels):
        if label not in records_by_vowel:
            raise ValueError(f"Missing segmentation example for vowel {label!r}")
        record = records_by_vowel[label]
        samples = np.asarray(record.samples, dtype=np.float64)
        if samples.ndim != 1 or samples.size == 0 or record.sample_rate <= 0:
            raise ValueError(f"Invalid waveform for vowel {label!r}")
        time = np.arange(samples.size) / record.sample_rate
        axis = axes[index, 0]
        axis.plot(time, samples, linewidth=0.55, color="#34495e")
        axis.axvspan(
            record.segment.start_sample / record.sample_rate,
            record.segment.end_sample / record.sample_rate,
            color="#4c9f70",
            alpha=0.2,
            label="Detected vowel",
        )
        axis.axvspan(
            record.stable_start_sample / record.sample_rate,
            record.stable_end_sample / record.sample_rate,
            color="#f4a261",
            alpha=0.35,
            label="Stable middle third",
        )
        axis.set_ylabel("Amplitude")
        axis.set_title(f"/{label}/ — training speaker {record.speaker_id}")
        axis.grid(True, alpha=0.2)
    axes[-1, 0].set_xlabel("Time (seconds)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncol=2)
    figure.suptitle("Bài 2 segmentation examples (training files)")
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
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=False)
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
        figure.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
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
    figure.tight_layout(rect=(0, 0.16, 1, 1))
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

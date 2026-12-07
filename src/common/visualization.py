"""Plots used to inspect Bài 1 signals, templates, and metrics."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import spectrogram
from sklearn.decomposition import PCA
from src.common.segmentation import short_time_energy


def plot_waveform(
    samples: np.ndarray,
    sample_rate: int,
    path: Path,
    title: str,
    vowel_bounds: tuple[int, int] | None = None,
    stable_bounds: tuple[int, int] | None = None,
) -> None:
    times = np.arange(samples.size) / sample_rate
    figure, axis = plt.subplots(figsize=(11, 3.8), constrained_layout=True)
    axis.plot(times, samples, linewidth=0.55, color="#263b59")
    if vowel_bounds is not None:
        start, end = vowel_bounds
        axis.axvspan(start / sample_rate, end / sample_rate, color="#f4a261", alpha=0.3, label="Detected vowel")
    if stable_bounds is not None:
        start, end = stable_bounds
        axis.axvspan(start / sample_rate, end / sample_rate, color="#2a9d8f", alpha=0.35, label="Middle third")
    axis.set(title=title, xlabel="Time (s)", ylabel="Amplitude")
    axis.grid(True, alpha=0.25)
    if vowel_bounds is not None or stable_bounds is not None:
        axis.legend(loc="upper right")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_spectrogram(
    samples: np.ndarray,
    sample_rate: int,
    path: Path,
    title: str,
    frame_length: int,
    frame_shift: int,
) -> None:
    frequencies, times, power = spectrogram(
        samples,
        fs=sample_rate,
        window="hamming",
        nperseg=frame_length,
        noverlap=frame_length - frame_shift,
        mode="magnitude",
    )
    magnitude_db = 20.0 * np.log10(np.maximum(power, np.finfo(float).tiny))
    figure, axis = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    image = axis.pcolormesh(times, frequencies, magnitude_db, shading="auto", cmap="magma")
    axis.set(title=title, xlabel="Time (s)", ylabel="Frequency (Hz)")
    figure.colorbar(image, ax=axis, label="Magnitude (dB)")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_segmentation_diagnostics(
    samples: np.ndarray,
    sample_rate: int,
    path: Path,
    title: str,
    vowel_bounds: tuple[int, int],
    stable_bounds: tuple[int, int],
    energy_frame_length: int,
    threshold_db: float,
) -> None:
    """Plot waveform and short-time RMS with the detected interval overlaid."""
    frame_count = samples.size // energy_frame_length
    if frame_count == 0:
        raise ValueError("Signal is too short for the requested energy frame")
    frames = samples[: frame_count * energy_frame_length].reshape(
        frame_count,
        energy_frame_length,
    )
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    energy_times = (
        np.arange(frame_count) * energy_frame_length + energy_frame_length / 2
    ) / sample_rate
    relative_threshold = float(np.max(rms)) * 10.0 ** (threshold_db / 20.0)
    sample_times = np.arange(samples.size) / sample_rate

    figure, (wave_axis, energy_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 6),
        sharex=True,
        constrained_layout=True,
    )
    wave_axis.plot(sample_times, samples, linewidth=0.55, color="#263b59")
    energy_axis.plot(energy_times, rms, linewidth=1.0, color="#2a7f62")
    energy_axis.axhline(
        relative_threshold,
        color="#e76f51",
        linestyle="--",
        label=f"RMS threshold ({threshold_db:g} dB)",
    )
    for axis in (wave_axis, energy_axis):
        axis.axvspan(
            vowel_bounds[0] / sample_rate,
            vowel_bounds[1] / sample_rate,
            color="#f4a261",
            alpha=0.22,
            label="Detected vowel",
        )
        axis.axvspan(
            stable_bounds[0] / sample_rate,
            stable_bounds[1] / sample_rate,
            color="#2a9d8f",
            alpha=0.3,
            label="Middle third",
        )
        axis.grid(True, alpha=0.25)
    wave_axis.set_ylabel("Amplitude")
    energy_axis.set(
        title="Short-time RMS energy",
        xlabel="Time (s)",
        ylabel="RMS",
    )
    wave_axis.legend(loc="upper right")
    energy_axis.legend(loc="upper right")
    figure.suptitle(title)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_ste_segmentation_diagnostics(
    samples: np.ndarray,
    sample_rate: int,
    path: Path,
    title: str,
    vowel_bounds: tuple[int, int],
    stable_bounds: tuple[int, int],
    threshold_ste: float,
    frame_length_ms: float = 25.0,
) -> None:
    frame_times, ste = short_time_energy(samples, sample_rate, frame_length_ms)
    sample_times = np.arange(samples.size) / sample_rate
    figure, (wave_axis, energy_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 6),
        sharex=True,
        constrained_layout=True,
    )
    wave_axis.plot(sample_times, samples, linewidth=0.55, color="#263b59")
    energy_axis.plot(frame_times, ste, linewidth=1.0, color="#2a7f62")
    energy_axis.axhline(
        threshold_ste,
        color="#e76f51",
        linestyle="--",
        label=f"STE threshold T={threshold_ste:.6g}",
    )
    energy_axis.fill_between(
        frame_times,
        ste,
        threshold_ste,
        where=ste < threshold_ste,
        color="#8395a7",
        alpha=0.25,
        interpolate=True,
        label="Frames below T (short gaps may be bridged)",
    )
    for axis in (wave_axis, energy_axis):
        axis.axvspan(
            vowel_bounds[0] / sample_rate,
            vowel_bounds[1] / sample_rate,
            color="#f4a261",
            alpha=0.22,
            label="Detected speech region",
        )
        axis.axvspan(
            stable_bounds[0] / sample_rate,
            stable_bounds[1] / sample_rate,
            color="#2a9d8f",
            alpha=0.3,
            label="Middle third used for FFT",
        )
        axis.grid(True, alpha=0.25)
    wave_axis.set_ylabel("Amplitude")
    energy_axis.set(
        title="Linear short-time energy (25 ms, 400 samples, no overlap)",
        xlabel="Time (s)",
        ylabel="STE (sum of squared samples)",
    )
    wave_axis.legend(loc="upper right")
    energy_axis.legend(loc="upper right")
    figure.suptitle(title)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_fft_templates(
    templates: dict[str, np.ndarray],
    labels: tuple[str, ...],
    n_fft: int,
    sample_rate: int,
    path: Path,
) -> None:
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    for label in labels:
        axis.plot(frequencies, templates[label][: frequencies.size], label=f"/{label}/", linewidth=1.1)
    axis.set(
        title=f"Average FFT templates (NFFT={n_fft})",
        xlabel="Frequency (Hz)",
        ylabel="Magnitude",
    )
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=5)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_pca_features(
    speaker_features: dict[str, dict[str, np.ndarray]],
    labels: tuple[str, ...],
    n_fft: int,
    path: Path,
) -> None:
    speakers = sorted(speaker_features)
    feature_rows = []
    feature_labels = []
    for speaker in speakers:
        for label in labels:
            feature_rows.append(speaker_features[speaker][label])
            feature_labels.append(label)
    matrix = np.stack(feature_rows)
    pca = PCA(n_components=2, svd_solver="full")
    coordinates = pca.fit_transform(matrix)
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(labels):
        indices = [row for row, item_label in enumerate(feature_labels) if item_label == label]
        axis.scatter(
            coordinates[indices, 0],
            coordinates[indices, 1],
            label=f"/{label}/",
            color=colors(index),
            alpha=0.8,
            edgecolors="white",
            linewidths=0.4,
        )
    explained = pca.explained_variance_ratio_
    axis.set(
        title=f"Training FFT vectors projected by PCA (NFFT={n_fft})",
        xlabel=f"PC1 ({explained[0] * 100:.1f}% variance)",
        ylabel=f"PC2 ({explained[1] * 100:.1f}% variance)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend(title="Vowel")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_accuracy_comparison(
    summary_rows: list[dict[str, Any]],
    path: Path,
) -> None:
    n_fft_values = [int(row["n_fft"]) for row in summary_rows]
    accuracies = [float(row["accuracy_percent"]) for row in summary_rows]
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = axis.bar(
        [str(n_fft) for n_fft in n_fft_values],
        accuracies,
        color="#376996",
    )
    for bar, accuracy_percent in zip(bars, accuracies):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{accuracy_percent:.2f}%",
            ha="center",
            va="bottom",
        )
    axis.set(
        title="Test accuracy by NFFT",
        xlabel="NFFT",
        ylabel="Accuracy (%)",
        ylim=(0, 100),
    )
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def _confusion_matrix_highlights(
    matrix: np.ndarray,
) -> tuple[tuple[int, ...], int, tuple[int, ...], int]:
    diagonal = np.diag(matrix)
    row_errors = matrix.sum(axis=1) - diagonal
    maximum_correct = int(diagonal.max())
    maximum_errors = int(row_errors.max())
    correct_indices = tuple(
        int(index) for index in np.flatnonzero(diagonal == maximum_correct)
    )
    error_rows = tuple(
        int(index) for index in np.flatnonzero(row_errors == maximum_errors)
    )
    return correct_indices, maximum_correct, error_rows, maximum_errors


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: tuple[str, ...],
    n_fft: int,
    path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=False)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of files")
    axis.set(
        title=f"Confusion matrix (NFFT={n_fft})",
        xlabel="Predicted label",
        ylabel="True label",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    correct_indices, maximum_correct, error_rows, maximum_errors = (
        _confusion_matrix_highlights(matrix)
    )
    for row in error_rows:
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
    for index in correct_indices:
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

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    axis.set_xticks(np.arange(len(labels)) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(labels)) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    axis.tick_params(which="minor", bottom=False, left=False)
    correct_vowels = ", ".join(f"/{labels[index]}/" for index in correct_indices)
    error_vowels = ", ".join(f"/{labels[index]}/" for index in error_rows)
    figure.legend(
        handles=(
            Patch(
                facecolor="white",
                edgecolor="#2a9d8f",
                linewidth=2.5,
                label=f"Most correctly recognized: {correct_vowels} ({maximum_correct})",
            ),
            Patch(
                facecolor="white",
                edgecolor="#f4a261",
                linewidth=2.5,
                label=(
                    "Most errors by true vowel (row total): "
                    f"{error_vowels} ({maximum_errors})"
                ),
            ),
        ),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=1,
        fontsize="small",
        frameon=False,
    )
    figure.subplots_adjust(bottom=0.23, top=0.92, left=0.15, right=0.97)
    figure.savefig(path, dpi=200)
    plt.close(figure)
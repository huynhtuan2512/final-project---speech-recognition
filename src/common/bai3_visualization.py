"""Figures for the MFCC + GMM-HMM experiment (Bài 3)."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.common.bai2_visualization import _confusion_matrix_highlight_indices


def plot_cv_accuracy_heatmaps(
    rows: list[dict[str, Any]],
    n_mfcc_values: tuple[int, ...],
    n_states_values: tuple[int, ...],
    n_mix_values: tuple[int, ...],
    best: dict[str, Any],
    path: Path,
) -> None:
    """One heatmap per N_MFCC: rows = nStates, columns = nMixes, cell = mean CV accuracy."""
    lookup = {
        (row["n_mfcc"], row["n_states"], row["n_mix"]): row["cv_accuracy_mean"]
        for row in rows
    }
    values = np.array(list(lookup.values()), dtype=float)
    vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    figure, axes = plt.subplots(
        1, len(n_mfcc_values), figsize=(4.6 * len(n_mfcc_values), 4.2),
        constrained_layout=True,
    )
    image = None
    for axis, n_mfcc in zip(np.atleast_1d(axes), n_mfcc_values):
        grid = np.array(
            [[lookup[(n_mfcc, s, m)] for m in n_mix_values] for s in n_states_values]
        )
        image = axis.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax)
        for r, n_states in enumerate(n_states_values):
            for c, n_mix in enumerate(n_mix_values):
                is_best = (n_mfcc, n_states, n_mix) == (
                    best["n_mfcc"], best["n_states"], best["n_mix"]
                )
                axis.text(
                    c, r, f"{grid[r, c]:.2f}",
                    ha="center", va="center",
                    color="white" if grid[r, c] > (vmin + vmax) / 2 else "black",
                    fontweight="bold" if is_best else "normal",
                )
                if is_best:
                    axis.add_patch(plt.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False,
                        edgecolor="#e76f51", linewidth=3,
                    ))
        axis.set(
            title=f"N_MFCC = {n_mfcc}",
            xlabel="nMixes", ylabel="nStates",
            xticks=range(len(n_mix_values)), xticklabels=n_mix_values,
            yticks=range(len(n_states_values)), yticklabels=n_states_values,
        )
    figure.colorbar(image, ax=axes, label="Độ chính xác CV trung bình (%)")
    figure.suptitle(
        "Lựa chọn mô hình: độ chính xác k-fold CV (theo người nói) trên tập huấn luyện"
    )
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_hmm_confusion_matrix(
    matrix: np.ndarray,
    labels: tuple[str, ...],
    title: str,
    path: Path,
) -> None:
    """Confusion matrix with the same highlight rules as Bài 2."""
    correct_ties, error_row_ties = _confusion_matrix_highlight_indices(matrix)
    figure, axis = plt.subplots(figsize=(6.5, 5.8), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Số file")
    axis.set(
        title=title,
        xlabel="Nhãn dự đoán", ylabel="Nhãn đúng",
        xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
        xticklabels=[f"/{label}/" for label in labels],
        yticklabels=[f"/{label}/" for label in labels],
    )
    for index in correct_ties:
        axis.add_patch(plt.Rectangle(
            (index - 0.5, index - 0.5), 1, 1, fill=False,
            edgecolor="#2a9d8f", linewidth=2.5,
        ))
    for row in error_row_ties:
        axis.add_patch(plt.Rectangle(
            (-0.5, row - 0.5), len(labels), 1, fill=False,
            edgecolor="#f4a261", linewidth=2.5,
        ))
    handles = []
    if correct_ties:
        text = ", ".join(
            f"/{labels[i]}/ ({int(matrix[i, i])} đúng)" for i in correct_ties
        )
        handles.append(Patch(edgecolor="#2a9d8f", facecolor="none", linewidth=2.5,
                             label=f"Nhận dạng đúng nhiều nhất: {text}"))
    if error_row_ties:
        row_errors = matrix.sum(axis=1) - np.diag(matrix)
        text = ", ".join(
            f"/{labels[i]}/ ({int(row_errors[i])} sai)" for i in error_row_ties
        )
        handles.append(Patch(edgecolor="#f4a261", facecolor="none", linewidth=2.5,
                             label=f"Bị nhận dạng sai nhiều nhất: {text}"))
    else:
        handles.append(Patch(facecolor="none", edgecolor="none",
                             label="Không có file nhận dạng sai"))
    axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.12))
    threshold = matrix.max() / 2 if matrix.size else 0
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            axis.text(c, r, str(int(matrix[r, c])), ha="center", va="center",
                      color="white" if matrix[r, c] > threshold else "black")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_em_convergence(
    histories: dict[str, list[float]],
    labels: tuple[str, ...],
    title: str,
    path: Path,
) -> None:
    """Training log-likelihood after each Baum-Welch (EM) iteration, one panel per vowel."""
    figure, axes = plt.subplots(
        1, len(labels), figsize=(3.6 * len(labels), 3.6), constrained_layout=True
    )
    colors = plt.get_cmap("tab10")
    for index, (axis, label) in enumerate(zip(np.atleast_1d(axes), labels)):
        history = histories[label]
        iterations = np.arange(1, len(history) + 1)
        axis.plot(iterations, history, marker="o", markersize=3,
                  color=colors(index))
        axis.set(title=f"HMM /{label}/ – {len(history)} vòng",
                 xlabel="Vòng lặp EM")
        axis.grid(True, alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("log P(O | λ) trên tập huấn luyện")
    figure.suptitle(title)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_viterbi_samples(
    samples: list[dict[str, Any]],
    n_states: int,
    path: Path,
) -> None:
    """Waveform + MFCC with the Viterbi state path of the recognised vowel's HMM."""
    state_colors = plt.get_cmap("Set2")
    figure, axes = plt.subplots(
        len(samples), 2, figsize=(14, 2.8 * len(samples)),
        gridspec_kw={"width_ratios": [1.15, 1]}, constrained_layout=True,
    )
    axes = np.atleast_2d(axes)
    for row, sample in enumerate(samples):
        wave_axis, mfcc_axis = axes[row]
        sr = sample["sample_rate"]
        signal = sample["signal"]
        time = np.arange(signal.size) / sr
        wave_axis.plot(time, signal, color="#555555", linewidth=0.5)
        shift = sample["frame_shift"] / sr
        start = sample["observation_start_s"]
        for frame, state in enumerate(sample["states"]):
            wave_axis.axvspan(start + frame * shift, start + frame * shift + shift,
                              color=state_colors(state), alpha=0.45, linewidth=0)
        status = "Đúng" if sample["true_label"] == sample["predicted_label"] else "Sai"
        wave_axis.set(
            title=(f"{sample['speaker_id']}/{sample['filename']} – nhãn /{sample['true_label']}/"
                   f" → dự đoán /{sample['predicted_label']}/ ({status})"),
            xlabel="Thời gian (s)", xlim=(0, time[-1] if time.size else 1),
        )
        mfcc = sample["static_mfcc"].T
        mfcc_axis.imshow(mfcc, aspect="auto", origin="lower", cmap="viridis",
                         extent=(-0.5, mfcc.shape[1] - 0.5, -0.5, mfcc.shape[0] - 0.5))
        mfcc_axis.set(xlabel="Khung", ylabel="Hệ số MFCC (tĩnh)")
        state_axis = mfcc_axis.twinx()
        state_axis.step(np.arange(len(sample["states"])), sample["states"],
                        where="mid", color="#e63946", linewidth=2.2)
        state_axis.set(ylim=(-0.5, n_states - 0.5), yticks=range(n_states),
                       ylabel="Trạng thái Viterbi")
        scores = sample["scores"]
        mfcc_axis.set_title(
            "log P(O|λ): " + "  ".join(f"/{k}/ {v:.0f}" for k, v in scores.items()),
            fontsize=8.5,
        )
    handles = [Patch(color=state_colors(s), alpha=0.6, label=f"Trạng thái {s}")
               for s in range(n_states)]
    figure.legend(handles=handles, loc="lower center", ncol=n_states,
                  bbox_to_anchor=(0.5, -0.02))
    figure.suptitle("Chuỗi trạng thái tối ưu (Viterbi) của HMM nguyên âm được nhận dạng – "
                    "5 mẫu ngẫu nhiên trong tập kiểm thử")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_method_comparison(rows: list[dict[str, Any]], path: Path) -> None:
    """Test accuracy of the Bài 2 models and the selected Bài 3 HMM."""
    names = [row["method"] for row in rows]
    accuracies = [float(row["accuracy_percent"]) for row in rows]
    colors = ["#9aa5b1" if row["exercise"] == "BT2" else "#2a9d8f" for row in rows]
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    bars = axis.bar(range(len(rows)), accuracies, color=colors)
    for bar, value in zip(bars, accuracies):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.2f}%",
                  ha="center", va="bottom", fontsize=9)
    axis.set(
        title="So sánh độ chính xác trên tập kiểm thử: BT2 (MFCC + K-means) và BT3 (MFCC + HMM)",
        ylabel="Độ chính xác (%)", ylim=(min(accuracies) - 15, 101),
        xticks=range(len(rows)),
    )
    axis.set_xticklabels(names, rotation=15, ha="right")
    axis.legend(handles=[Patch(color="#9aa5b1", label="BT2"),
                         Patch(color="#2a9d8f", label="BT3")], loc="lower right")
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=200)
    plt.close(figure)

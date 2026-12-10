"""Bài 3 – step-by-step figures (B0 … B7) for the report and the slides.

Run after ``python -m src.bai3``:

    python -m src.bai3_steps            # all steps
    python -m src.bai3_steps --steps 0 3 6

Figures go to ``reports/figures/bai3/`` and small tables to
``reports/tables/bai3/``. Every figure is rebuilt with the exact functions of
the BT1 → BT2 → BT3 pipeline and with the model selected by the latest BT3 run.

B0 dữ liệu · B1 phân đoạn (STE, BT1) · B2 MFCC + Δ + ΔΔ (BT2 → BT3) ·
B3 huấn luyện HMM (EM, GMM, ma trận chuyển) · B4 chọn mô hình (k-fold CV) ·
B5 kiểm thử · B6 Viterbi · B7 so sánh BT1 / BT2 / BT3.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Circle, Patch  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.bai3 import CV_FOLDS, VITERBI_SAMPLE_COUNT, VITERBI_SEED  # noqa: E402
from src.common.bai3_context import (  # noqa: E402
    LABELS, STATE_CMAP, VOWEL_COLORS, Bai3Context, fisher_best_pair, gender,
    load_context, read_csv, write_csv,
)
from src.common.bai3_visualization import plot_hmm_confusion_matrix  # noqa: E402
from src.common.evaluation import confusion_matrix  # noqa: E402
from src.common.segmentation import short_time_energy  # noqa: E402
from src.features.mfcc_dynamic import add_dynamic_features  # noqa: E402
from src.features.mfcc_features import N_MELS, extract_mfcc_frames  # noqa: E402
from src.models.gmm_hmm import (  # noqa: E402
    train_vowel_hmm_traced, uniform_state_segments, viterbi_path,
)

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "figure.titlesize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
})
VL = [f"/{v}/" for v in LABELS]
DEMO_SPEAKER = "01MDA"  # first training speaker, used for the single-file demos


class Out:
    def __init__(self, root: Path):
        self.fig = root / "reports" / "figures" / "bai3"
        self.tab = root / "reports" / "tables" / "bai3"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.tab.mkdir(parents=True, exist_ok=True)
        self.saved: list[str] = []

    def save(self, figure, name: str, dpi: int = 150) -> None:
        figure.savefig(self.fig / name, dpi=dpi, bbox_inches="tight")
        plt.close(figure)
        self.saved.append(name)
        logging.info("  %s", name)


def _record(records, speaker, vowel):
    return next(r for r in records if r.speaker_id == speaker and r.true_label == vowel)


def _state_mean(model) -> np.ndarray:
    """(n_states, dim) mixture-weighted mean of each state."""
    return np.einsum("sm,smd->sd", model.weights_, model.means_)


def _state_var(model) -> np.ndarray:
    """(n_states, dim) variance of the state mixture (diagonal)."""
    means = model.means_
    covars = model.covars_
    if covars.ndim == 4:
        covars = np.diagonal(covars, axis1=2, axis2=3)
    mean = _state_mean(model)
    second = np.einsum("sm,smd->sd", model.weights_, covars + means ** 2)
    return second - mean ** 2


def _ellipse(axis, mean, var, color, n_std=2.0, **kwargs):
    axis.add_patch(Ellipse(mean, 2 * n_std * np.sqrt(var[0]), 2 * n_std * np.sqrt(var[1]),
                           facecolor="none", edgecolor=color, **kwargs))


# ---------------------------------------------------------------- B0 data
def step0(ctx: Bai3Context, out: Out) -> None:
    rows = []
    for split, records in (("Huấn luyện", ctx.train_records), ("Kiểm thử", ctx.test_records)):
        for r in records:
            rows.append({"split": split, "speaker": r.speaker_id, "gender": gender(r.speaker_id),
                         "vowel": r.true_label, "duration": r.samples.size / r.sample_rate,
                         "vowel_duration": (r.segment.end_sample - r.segment.start_sample) / r.sample_rate})
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ax = fig.add_subplot(grid[0, 0])
    splits = ("Huấn luyện", "Kiểm thử")
    for k, g in enumerate(("Nam", "Nữ")):
        counts = [len({r["speaker"] for r in rows if r["split"] == s and r["gender"] == g}) for s in splits]
        bottom = [0, 0] if k == 0 else [len({r["speaker"] for r in rows if r["split"] == s and r["gender"] == "Nam"}) for s in splits]
        bars = ax.bar(splits, counts, bottom=bottom, color=["#457b9d", "#e76f51"][k], label=g)
        for b, c, bt in zip(bars, counts, bottom):
            ax.text(b.get_x() + b.get_width() / 2, bt + c / 2, str(c), ha="center", va="center", color="white", fontweight="bold")
    ax.set(title="(a) Số người nói theo tập và giới tính", ylabel="Số người nói")
    ax.legend()
    ax = fig.add_subplot(grid[0, 1])
    for s, c in zip(splits, ("#2a9d8f", "#e9c46a")):
        ax.hist([r["duration"] for r in rows if r["split"] == s], bins=20, alpha=0.7, color=c, label=s)
    ax.set(title="(b) Độ dài file WAV", xlabel="Thời lượng (s)", ylabel="Số file")
    ax.legend()
    ax = fig.add_subplot(grid[0, 2])
    data = [[r["vowel_duration"] * 1000 for r in rows if r["vowel"] == v] for v in LABELS]
    bp = ax.boxplot(data, patch_artist=True, tick_labels=VL)
    for patch, v in zip(bp["boxes"], LABELS):
        patch.set_facecolor(VOWEL_COLORS[v])
        patch.set_alpha(0.6)
    ax.set(title="(c) Độ dài vùng nguyên âm tách được (BT1 STE)", ylabel="ms")
    ax = fig.add_subplot(grid[1, :2])
    speakers = sorted({r["speaker"] for r in rows}, key=lambda s: (s not in {x.speaker_id for x in ctx.train_records}, s))
    mat = np.array([[next(r["duration"] for r in rows if r["speaker"] == s and r["vowel"] == v) for s in speakers] for v in LABELS])
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu")
    n_train = len({x.speaker_id for x in ctx.train_records})
    ax.axvline(n_train - 0.5, color="red", linewidth=2)
    ax.set_xlabel(f"← {n_train} người nói tập huấn luyện | {len(speakers) - n_train} người nói tập kiểm thử →  (vạch đỏ = ranh giới)")
    ax.set(yticks=range(5), yticklabels=VL, xticks=range(len(speakers)))
    ax.set_xticklabels(speakers, rotation=90, fontsize=7)
    ax.set_title("(d) Mỗi người nói có đủ 5 file a/e/i/o/u – màu = thời lượng file (s)")
    fig.colorbar(im, ax=ax, fraction=0.025)
    ax = fig.add_subplot(grid[1, 2])
    ax.axis("off")
    overlap = {r.speaker_id for r in ctx.train_records} & {r.speaker_id for r in ctx.test_records}
    sr = {r.sample_rate for r in ctx.train_records + ctx.test_records}
    lines = [
        ("Mục", "Đề bài", "Dữ liệu thực tế"),
        ("Tập huấn luyện", "21 người/105 file", f"{n_train} người/{len(ctx.train_records)} file"),
        ("Tập kiểm thử", "21 người/105 file", f"{len(speakers) - n_train} người/{len(ctx.test_records)} file"),
        ("Tần số lấy mẫu", "16 kHz", f"{', '.join(str(s) for s in sr)} Hz"),
        ("Nhãn", "theo tên file", "a/e/i/o/u.wav"),
        ("Trùng người nói", "không", "không" if not overlap else str(sorted(overlap))),
    ]
    table = ax.table(cellText=lines[1:], colLabels=lines[0], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e9ecef")
            cell.set_text_props(fontweight="bold")
    ax.set_title("(e) Kiểm tra dữ liệu so với đề", pad=4)
    ax.text(0, 0.05, "Chương trình dùng nguyên vẹn dữ liệu được phát\n(28 người train / 14 người test).",
            transform=ax.transAxes, fontsize=8.5, style="italic")
    fig.suptitle("Bước 0 – Tổng quan dữ liệu nguyên âm (NguyenAmHuanLuyen-16k / NguyenAmKiemThu-16k)")
    fig.tight_layout()
    out.save(fig, "B0_1_tong_quan_du_lieu.png")


# ---------------------------------------------------------------- B1 segmentation
def _ste_steps(ctx, record):
    cfg = ctx.config
    centers, ste = short_time_energy(record.samples, record.sample_rate, cfg.segmentation_frame_ms)
    thr = cfg.segmentation_threshold_ste
    raw = ste >= thr
    bridged = raw.copy()
    min_frames = int(np.ceil(cfg.minimum_silence_ms / cfg.segmentation_frame_ms))
    silence = np.flatnonzero(~raw)
    for run in np.split(silence, np.flatnonzero(np.diff(silence) > 1) + 1):
        if run.size and run[0] > 0 and run[-1] < raw.size - 1 and run.size < min_frames:
            bridged[run] = True
    return centers, ste, thr, raw, bridged


def step1(ctx: Bai3Context, out: Out) -> None:
    rec = _record(ctx.train_records, DEMO_SPEAKER, "a")
    sr = rec.sample_rate
    t = np.arange(rec.samples.size) / sr
    centers, ste, thr, raw, bridged = _ste_steps(ctx, rec)
    s0, s1 = rec.segment.start_sample / sr, rec.segment.end_sample / sr
    m0, m1 = rec.stable_start_sample / sr, rec.stable_end_sample / sr
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(t, rec.samples, color="#555", linewidth=0.6)
    axes[0].set(title="(1) Tín hiệu gốc x[n] (16 kHz)", ylabel="Biên độ")
    axes[1].semilogy(centers, ste + 1e-12, "o-", color="#264653", markersize=3, label="STE mỗi khung 25 ms")
    axes[1].axhline(thr, color="#e76f51", linestyle="--", label=f"Ngưỡng STE = {thr:.4f} (chọn ở BT1 trên tập train)")
    axes[1].set(title="(2) Năng lượng ngắn hạn STE = Σ x²[n] trên khung 25 ms không chồng lấp", ylabel="STE (log)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[2].step(centers, raw + 0.04, where="mid", color="#a8dadc", linewidth=2, label="STE ≥ ngưỡng")
    axes[2].step(centers, bridged * 1.0, where="mid", color="#1d3557", linewidth=1.5,
                 label=f"Sau khi lấp khoảng lặng < {ctx.config.minimum_silence_ms:.0f} ms, giữ đoạn dài nhất")
    axes[2].set(title="(3) Mặt nạ tiếng nói / khoảng lặng", yticks=[0, 1], yticklabels=["lặng", "nói"])
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[3].plot(t, rec.samples, color="#999", linewidth=0.6)
    axes[3].axvspan(s0, s1, color="#2a9d8f", alpha=0.25, label=f"Toàn vùng nguyên âm {s0:.2f}–{s1:.2f} s → quan sát của HMM (BT3)")
    axes[3].axvspan(m0, m1, color="#e9c46a", alpha=0.55, label="1/3 giữa (vùng ổn định) → BT1/BT2 lấy trung bình")
    axes[3].set(title="(4) Kết quả phân đoạn", xlabel="Thời gian (s)", ylabel="Biên độ")
    axes[3].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(f"Bước 1 – Phân đoạn nguyên âm / khoảng lặng bằng STE (tái dùng BT1): {rec.speaker_id}/{rec.path.name}")
    fig.tight_layout()
    out.save(fig, "B1_1_cac_buoc_phan_doan_STE.png")

    fig, axes = plt.subplots(2, 5, figsize=(17, 5.5), gridspec_kw={"height_ratios": [1.3, 1]})
    for k, v in enumerate(LABELS):
        r = _record(ctx.train_records, DEMO_SPEAKER, v)
        tt = np.arange(r.samples.size) / r.sample_rate
        c, e, th, _, br = _ste_steps(ctx, r)
        axes[0, k].plot(tt, r.samples, color="#777", linewidth=0.5)
        axes[0, k].axvspan(r.segment.start_sample / r.sample_rate, r.segment.end_sample / r.sample_rate, color=VOWEL_COLORS[v], alpha=0.25)
        axes[0, k].axvspan(r.stable_start_sample / r.sample_rate, r.stable_end_sample / r.sample_rate, color=VOWEL_COLORS[v], alpha=0.45)
        axes[0, k].set_title(f"/{v}/ – vùng nguyên âm {(r.segment.end_sample - r.segment.start_sample) / r.sample_rate * 1000:.0f} ms")
        axes[1, k].semilogy(c, e + 1e-12, color="#264653")
        axes[1, k].axhline(th, color="#e76f51", linestyle="--")
        axes[1, k].fill_between(c, 1e-6, e.max() * 2, where=br, color=VOWEL_COLORS[v], alpha=0.15, step="mid")
        axes[1, k].set(xlabel="Thời gian (s)")
    axes[0, 0].set_ylabel("Biên độ")
    axes[1, 0].set_ylabel("STE (log)")
    fig.legend(handles=[Patch(color="#999", alpha=0.3, label="Toàn vùng nguyên âm (BT3)"),
                        Patch(color="#999", alpha=0.7, label="1/3 giữa (BT2)"),
                        plt.Line2D([], [], color="#e76f51", linestyle="--", label="Ngưỡng STE")],
               loc="lower center", ncol=3)
    fig.suptitle(f"Bước 1 – Phân đoạn 5 nguyên âm của người nói {DEMO_SPEAKER}")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.save(fig, "B1_2_phan_doan_5_nguyen_am.png")

    # STE histogram over all training frames: silence / speech modes and the threshold.
    log_ste = np.concatenate([np.log10(short_time_energy(r.samples, r.sample_rate, ctx.config.segmentation_frame_ms)[1] + 1e-10)
                              for r in ctx.train_records])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].hist(log_ste, bins=80, color="#457b9d")
    axes[0].axvline(np.log10(ctx.config.segmentation_threshold_ste), color="#e76f51", linewidth=2, linestyle="--",
                    label=f"Ngưỡng BT1 = {ctx.config.segmentation_threshold_ste:.4f}")
    axes[0].set(title="(a) Phân bố log10(STE) của mọi khung 25 ms (140 file train)\nhai mode: khoảng lặng (trái) và nguyên âm (phải)",
                xlabel="log10(STE)", ylabel="Số khung")
    axes[0].legend()
    # Panel (b): Otsu criterion on the same log10(STE) histogram, exactly as BT1 computes it.
    counts, edges = np.histogram(log_ste, bins=256)
    prob = counts / counts.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    denom = w0 * (1 - w0)
    sigma_b = np.zeros_like(denom)
    ok = denom > 0
    sigma_b[ok] = (mu[-1] * w0[ok] - mu[ok]) ** 2 / denom[ok]
    axes[1].plot(edges[1:], sigma_b, color="#2a9d8f")
    axes[1].axvline(np.log10(ctx.config.segmentation_threshold_ste), color="#e76f51", linestyle="--",
                    label="Ngưỡng BT1 (Otsu)")
    axes[1].set(title="(b) BT1: tiêu chí Otsu – phương sai giữa hai lớp (lặng / nói)\ntheo vị trí ngưỡng → BT2, BT3 dùng lại ngưỡng này",
                xlabel="log10(ngưỡng STE)", ylabel="Phương sai giữa lớp σ²_B")
    axes[1].legend()
    fig.suptitle("Bước 1 – Ngưỡng STE được chọn ở BT1 chỉ dựa trên tập huấn luyện (không dùng tập test)")
    fig.tight_layout()
    out.save(fig, "B1_3_nguong_STE_tu_BT1.png")

    whole = {s: [len(x) for x in ctx.sequences(s, 13, "vowel")] for s in ("train", "test")}
    mid = {s: [len(x) for x in ctx.sequences(s, 13, "stable")] for s in ("train", "test")}
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bins = np.arange(0, max(max(whole["train"]), max(whole["test"])) + 5, 3)
    ax.hist(mid["train"] + mid["test"], bins=bins, alpha=0.75, color="#e9c46a", label=f"1/3 giữa (BT2): trung bình {np.mean(mid['train'] + mid['test']):.1f} khung")
    ax.hist(whole["train"] + whole["test"], bins=bins, alpha=0.6, color="#2a9d8f", label=f"Toàn vùng (BT3): trung bình {np.mean(whole['train'] + whole['test']):.1f} khung")
    ax.axvline(5, color="#e63946", linestyle="--")
    ax.text(-1, ax.get_ylim()[1] * 0.97, "nStates tối đa = 5 →\n(mỗi trạng thái cần ≥ 1 khung)", color="#e63946", fontsize=8.5,
            ha="right", va="top")
    ax.set_xlim(-14, None)
    ax.set(title="Số khung MFCC (khung 25 ms, bước 10 ms) của mỗi file – 210 file",
           xlabel="Số khung quan sát T", ylabel="Số file")
    ax.legend()
    fig.suptitle("Bước 1 – Vì sao BT3 dùng toàn vùng nguyên âm: 1/3 giữa chỉ còn rất ít khung cho 3–5 trạng thái × 1–3 Gauss")
    fig.tight_layout()
    out.save(fig, "B1_4_so_khung_toan_vung_vs_1_3_giua.png")


# ---------------------------------------------------------------- B2 MFCC
def step2(ctx: Bai3Context, out: Out) -> tuple[int, int]:
    import librosa

    cfg = ctx.config
    rec = _record(ctx.train_records, DEMO_SPEAKER, "a")
    sr = rec.sample_rate
    a, b = rec.segment.start_sample, rec.segment.end_sample
    x = rec.samples[a:b]
    stft = np.abs(librosa.stft(x.astype(np.float32), n_fft=cfg.frame_length, hop_length=cfg.frame_shift,
                               win_length=cfg.frame_length, window="hamming", center=False)) ** 2
    mel_fb = librosa.filters.mel(sr=sr, n_fft=cfg.frame_length, n_mels=N_MELS)
    mel = mel_fb @ stft
    static = extract_mfcc_frames(x, sr, cfg.frame_length, cfg.frame_shift, 13)
    full = add_dynamic_features(static, 39)
    n = static.shape[0]
    freqs = np.linspace(0, sr / 2, stft.shape[0])
    fig = plt.figure(figsize=(14, 15))
    grid = fig.add_gridspec(6, 2, width_ratios=[3, 1.1], hspace=0.55, top=0.95, bottom=0.04)
    ax = fig.add_subplot(grid[0, :])
    tt = np.arange(x.size) / sr * 1000
    ax.plot(tt, x, color="#555", linewidth=0.5)
    for k in range(0, n, 5):
        ax.axvspan(k * cfg.frame_shift / sr * 1000, (k * cfg.frame_shift + cfg.frame_length) / sr * 1000,
                   color="#2a9d8f", alpha=0.12)
    ax.set(title=f"(1) Vùng nguyên âm (BT1) được chia khung Hamming {cfg.frame_length_ms:.0f} ms, bước {cfg.frame_shift_ms:.0f} ms → T = {n} khung (tô 1/5 số khung)",
           xlabel="ms", xlim=(0, tt[-1]))
    ax = fig.add_subplot(grid[1, 0])
    ax.imshow(10 * np.log10(stft + 1e-10), aspect="auto", origin="lower", cmap="magma",
              extent=(-0.5, n - 0.5, 0, sr / 2000))
    ax.set(title=f"(2) Phổ công suất |FFT|² từng khung (N_FFT = {cfg.frame_length})", ylabel="kHz")
    ax = fig.add_subplot(grid[1, 1])
    for f in mel_fb[::2]:
        ax.plot(freqs / 1000, f, linewidth=0.8)
    ax.set(title=f"Bộ lọc tam giác Mel ({N_MELS} bộ, vẽ 1/2)", xlabel="kHz")
    ax = fig.add_subplot(grid[2, 0])
    ax.imshow(10 * np.log10(mel + 1e-10), aspect="auto", origin="lower", cmap="magma", extent=(-0.5, n - 0.5, -0.5, N_MELS - 0.5))
    ax.set(title=f"(3) log năng lượng qua {N_MELS} bộ lọc Mel", ylabel="Bộ lọc Mel")
    ax = fig.add_subplot(grid[2, 1])
    ax.plot(freqs, 2595 * np.log10(1 + freqs / 700), color="#e76f51")
    ax.set(title="Thang Mel: m = 2595·log10(1 + f/700)", xlabel="Hz", ylabel="mel")
    titles = ["(4) MFCC tĩnh c0…c12 = DCT(log Mel) – 13 chiều (= đặc trưng của BT2; c0 = năng lượng, ngoài thang màu)",
              "(5) Δ MFCC (hồi quy ±2 khung) – thêm vào → N_MFCC = 26",
              "(6) ΔΔ MFCC – thêm vào → N_MFCC = 39"]
    for k in range(3):
        ax = fig.add_subplot(grid[3 + k, 0])
        block = full[:, 13 * k: 13 * (k + 1)].T
        lim = np.percentile(np.abs(block[1:]), 98)  # c0 (energy) would dominate the colour scale
        im = ax.imshow(block, aspect="auto", origin="lower", cmap="coolwarm", vmin=-lim, vmax=lim,
                       extent=(-0.5, n - 0.5, -0.5, 12.5))
        ax.set(title=titles[k], ylabel="hệ số")
        if k == 2:
            ax.set_xlabel("Khung t")
        fig.colorbar(im, ax=ax, fraction=0.02)
        ax2 = fig.add_subplot(grid[3 + k, 1])
        ax2.plot(block[1], color="#1d3557", label="hệ số 1")
        ax2.plot(block[2], color="#e76f51", label="hệ số 2")
        ax2.set(title="Đường đi theo thời gian", xlabel="Khung t")
        ax2.legend(fontsize=7.5)
    fig.suptitle(f"Bước 2 – Trích đặc trưng MFCC (librosa, giống BT2) + đặc trưng động Δ, ΔΔ: {rec.speaker_id}/{rec.path.name}", y=0.985)
    out.save(fig, "B2_1_quy_trinh_MFCC_delta.png")

    frames13 = {v: np.vstack(seqs)[:, :13] for v, seqs in ctx.by_vowel("train", 13).items()}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    for v in LABELS:
        m, s = frames13[v].mean(0), frames13[v].std(0)
        axes[0].plot(range(13), m, "o-", color=VOWEL_COLORS[v], label=f"/{v}/", linewidth=2)
        axes[0].fill_between(range(13), m - s, m + s, color=VOWEL_COLORS[v], alpha=0.08)
    axes[0].set(title="(a) 05 vector MFCC trung bình (13 chiều) của 05 nguyên âm – 28 người nói train (dải mờ: ±1 độ lệch chuẩn)",
                xlabel="Chỉ số hệ số MFCC", ylabel="Giá trị", xticks=range(13))
    axes[0].legend(ncol=5)
    axes[0].grid(alpha=0.3)
    for v in LABELS:
        m = frames13[v].mean(0)
        axes[1].plot(range(1, 13), m[1:], "o-", color=VOWEL_COLORS[v], label=f"/{v}/")
    axes[1].set(title="(b) Phóng to c1…c12 (bỏ c0 = năng lượng)", xlabel="Chỉ số hệ số", xticks=range(1, 13))
    axes[1].grid(alpha=0.3)
    fig.suptitle("Bước 2 – Đường bao phổ của 5 nguyên âm khác nhau rõ ở c1–c4 (BT2 dùng 1 hoặc K vector này; BT3 học cả chuỗi)")
    fig.tight_layout()
    out.save(fig, "B2_2_vector_MFCC_trung_binh_5_nguyen_am.png")

    i, j = fisher_best_pair(frames13, range(1, 13))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for v in LABELS:
        f = frames13[v]
        axes[0].scatter(f[:, i], f[:, j], s=3, alpha=0.15, color=VOWEL_COLORS[v])
        means = np.array([s[:, :13].mean(0) for s in ctx.by_vowel("train", 13)[v]])
        axes[1].scatter(means[:, i], means[:, j], s=28, color=VOWEL_COLORS[v], edgecolor="k", linewidth=0.4, label=f"/{v}/")
        _ellipse(axes[1], means[:, [i, j]].mean(0), means[:, [i, j]].var(0), VOWEL_COLORS[v], linewidth=2)
        axes[0].scatter(*f[:, [i, j]].mean(0), s=140, marker="X", color=VOWEL_COLORS[v], edgecolor="k", label=f"/{v}/")
    axes[0].set(title=f"(a) Mỗi điểm = 1 khung MFCC (toàn vùng, train)\nX = tâm nguyên âm", xlabel=f"c{i}", ylabel=f"c{j}")
    axes[0].legend()
    axes[1].set(title="(b) Mỗi điểm = trung bình 1 file (cách biểu diễn của BT2)\nelip 2σ", xlabel=f"c{i}", ylabel=f"c{j}")
    axes[1].legend()
    for v in LABELS:
        f = frames13[v]
        axes[2].scatter(f[:, 1], f[:, 2], s=3, alpha=0.15, color=VOWEL_COLORS[v])
        axes[2].scatter(*f[:, [1, 2]].mean(0), s=140, marker="X", color=VOWEL_COLORS[v], edgecolor="k")
    axes[2].set(title="(c) Cặp cố định (c1, c2) để so sánh", xlabel="c1", ylabel="c2")
    fig.suptitle(f"Bước 2 – 5 nguyên âm trên không gian 2D; (c{i}, c{j}) là cặp hệ số phân biệt nhất theo tỉ số Fisher")
    fig.tight_layout()
    out.save(fig, "B2_3_khong_gian_MFCC_2D.png")

    # Time trajectories → motivation for several HMM states.
    bins = 20
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for k, (dim, name) in enumerate(((0, "c0 (năng lượng)"), (i, f"c{i}"), (j, f"c{j}"))):
        for v in LABELS:
            curves = []
            for s in ctx.by_vowel("train", 13)[v]:
                pos = np.linspace(0, 1, len(s))
                curves.append(np.interp(np.linspace(0, 1, bins), pos, s[:, dim]))
            curves = np.array(curves)
            x = np.linspace(0, 1, bins)
            axes[k].plot(x, curves.mean(0), color=VOWEL_COLORS[v], linewidth=2, label=f"/{v}/")
            axes[k].fill_between(x, curves.mean(0) - curves.std(0) / 2, curves.mean(0) + curves.std(0) / 2,
                                 color=VOWEL_COLORS[v], alpha=0.1)
        for b in range(1, ctx.n_states):
            axes[k].axvline(b / ctx.n_states, color="#999", linestyle=":")
        axes[k].axvspan(1 / 3, 2 / 3, color="#e9c46a", alpha=0.15)
        axes[k].set(title=name, xlabel="Thời gian chuẩn hoá trong vùng nguyên âm (0 → 1)")
    axes[0].legend(ncol=5, fontsize=8)
    axes[0].set_ylabel("Giá trị trung bình (28 người)")
    fig.suptitle(f"Bước 2 – Đặc trưng thay đổi theo thời gian (đầu–giữa–cuối nguyên âm): nền vàng = 1/3 giữa của BT2; "
                 f"đường chấm = {ctx.n_states} đoạn chia đều ứng với {ctx.n_states} trạng thái HMM")
    fig.tight_layout()
    out.save(fig, "B2_4_quy_dao_MFCC_theo_thoi_gian.png")
    return i, j


# ---------------------------------------------------------------- B3 HMM training
def _draw_topology(axis, transmat, color, title):
    n = transmat.shape[0]
    axis.set_xlim(-0.8, n - 0.2)
    axis.set_ylim(-0.8, 0.85)
    axis.set_aspect("equal")
    axis.axis("off")
    for s in range(n):
        axis.add_patch(Circle((s, 0), 0.28, facecolor=color, alpha=0.85, edgecolor="k"))
        axis.text(s, 0, f"S{s}", ha="center", va="center", color="white", fontweight="bold")
        axis.add_patch(FancyArrowPatch((s - 0.12, 0.27), (s + 0.12, 0.27), connectionstyle="arc3,rad=-2.2",
                                       arrowstyle="-|>", mutation_scale=10, color="#333"))
        axis.text(s, 0.68, f"{transmat[s, s]:.2f}", ha="center", fontsize=8)
        if s < n - 1:
            axis.add_patch(FancyArrowPatch((s + 0.29, 0), (s + 0.71, 0), arrowstyle="-|>", mutation_scale=12, color="#333"))
            axis.text(s + 0.5, -0.22, f"{transmat[s, s + 1]:.2f}", ha="center", fontsize=8)
        if s < n - 1:
            dur = f"≈{1 / max(1e-6, 1 - transmat[s, s]) * 10:.0f} ms"
        else:
            dur = "hấp thụ (đến hết)"
        axis.text(s, -0.6, dur, ha="center", fontsize=7.5, color="#555")
    axis.set_title(title)


def step3(ctx: Bai3Context, out: Out, pair: tuple[int, int]) -> None:
    n_states, n_mix, n_mfcc = ctx.n_states, ctx.n_mix, ctx.n_mfcc
    by_vowel = ctx.by_vowel("train")
    cmap = plt.get_cmap(STATE_CMAP)

    fig, axes = plt.subplots(5, 1, figsize=(10, 11))
    for ax, v in zip(axes, LABELS):
        _draw_topology(ax, ctx.models[v].transmat_, VOWEL_COLORS[v],
                       f"HMM /{v}/: π = [1, 0, …]; số trên cung = xác suất chuyển a_ij sau huấn luyện; dưới = thời lượng kỳ vọng 1/(1−a_ii)×10 ms")
    fig.suptitle(f"Bước 3 – Mô hình: 1 HMM trái→phải cho mỗi nguyên âm, {n_states} trạng thái, mỗi trạng thái là GMM {n_mix} Gauss (hiệp phương sai đường chéo)")
    fig.tight_layout()
    out.save(fig, "B3_1_cau_truc_HMM_trai_phai.png")

    fig, axes = plt.subplots(5, 2, figsize=(15, 12), sharey="row")
    share = {"uniform": np.zeros((5, n_states)), "viterbi": np.zeros((5, n_states))}
    for k, v in enumerate(LABELS):
        for s in by_vowel[v]:
            share["uniform"][k] += np.bincount(uniform_state_segments(len(s), n_states), minlength=n_states) / len(s)
            share["viterbi"][k] += np.bincount(viterbi_path(ctx.models[v], s)[1], minlength=n_states) / len(s)
        seq = by_vowel[v][0]
        for col, (states, name) in enumerate(((uniform_state_segments(len(seq), n_states), "Khởi tạo: chia đều T khung cho các trạng thái"),
                                              (viterbi_path(ctx.models[v], seq)[1], "Sau huấn luyện: căn chỉnh Viterbi"))):
            ax = axes[k, col]
            for d, ls in ((pair[0], "-"), (pair[1], "--")):
                ax.plot(seq[:, d], color="#333", linestyle=ls, linewidth=1, label=f"c{d}")
            for t, st in enumerate(states):
                ax.axvspan(t - 0.5, t + 0.5, color=cmap(st), alpha=0.5, linewidth=0)
            ax.set_title(f"/{v}/ – {name}", fontsize=9.5)
        axes[k, 0].set_ylabel("MFCC")
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Khung t")
    axes[-1, 1].set_xlabel("Khung t")
    fig.legend(handles=[Patch(color=cmap(s), alpha=0.6, label=f"Trạng thái {s}") for s in range(n_states)], loc="lower center", ncol=n_states)
    fig.suptitle(f"Bước 3 – Gán khung cho trạng thái: chia đều (dùng để khởi tạo mean/variance) → Viterbi sau EM (file đầu tiên của mỗi nguyên âm)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out.save(fig, "B3_2_khoi_tao_va_can_chinh_trang_thai.png")

    traces = {}
    for v in LABELS:
        _, traces[v] = train_vowel_hmm_traced(by_vowel[v], n_states, n_mix)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for v in LABELS:
        T = sum(len(s) for s in by_vowel[v])
        ll = np.array([t["log_likelihood"] for t in traces[v]])
        it = np.arange(len(ll))
        axes[0].plot(it, ll, "o-", markersize=3, color=VOWEL_COLORS[v], label=f"/{v}/ ({len(ll) - 1} vòng)")
        axes[1].plot(it, ll / T, "o-", markersize=3, color=VOWEL_COLORS[v])
        gain = np.diff(ll)
        axes[2].semilogy(it[1:], np.maximum(gain, 1e-6), "o-", markersize=3, color=VOWEL_COLORS[v])
        for k, value in enumerate(ll):
            rows.append({"vowel": v, "iteration": k, "log_likelihood": value, "log_likelihood_per_frame": value / T})
    axes[2].axhline(1e-3, color="k", linestyle="--", label="tol = 1e-3 (điều kiện dừng)")
    axes[0].set(title="(a) log P(O|λ) trên toàn bộ chuỗi train của nguyên âm", xlabel="Vòng lặp EM (0 = khởi tạo)")
    axes[1].set(title="(b) Chuẩn hoá theo số khung (so sánh được giữa 5 nguyên âm)", xlabel="Vòng lặp EM")
    axes[2].set(title="(c) Mức tăng log-likelihood mỗi vòng (thang log)", xlabel="Vòng lặp EM")
    axes[0].legend()
    axes[2].legend()
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle(f"Bước 3 – Hội tụ của thuật toán EM (Baum–Welch) khi huấn luyện lại mô hình tối ưu trên toàn bộ tập train "
                 f"(N_MFCC={n_mfcc}, {n_states} trạng thái, {n_mix} Gauss): log-likelihood tăng đơn điệu rồi bão hoà")
    fig.tight_layout()
    out.save(fig, "B3_3_hoi_tu_loglik_EM.png")
    write_csv(out.tab / "em_loglik_history_traced.csv", rows)

    i, j = pair
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.5), gridspec_kw={"height_ratios": [1.35, 1]})
    for k, v in enumerate(LABELS):
        ax = axes[0, k]
        frames = np.vstack(by_vowel[v])
        ax.scatter(frames[:, i], frames[:, j], s=2, color="#bbb", alpha=0.4)
        tr = traces[v]
        means = np.array([np.einsum("sm,smd->sd", t["weights"], t["means"]) for t in tr])  # iter, state, dim
        for s in range(n_states):
            ax.plot(means[:, s, i], means[:, s, j], "-", color=cmap(s), linewidth=1.5)
            ax.scatter(means[0, s, i], means[0, s, j], marker="o", facecolor="white", edgecolor=cmap(s), s=50, zorder=3)
            ax.scatter(means[-1, s, i], means[-1, s, j], marker="*", color=cmap(s), edgecolor="k", s=180, zorder=4)
        var = _state_var(ctx.models[v])
        mean = _state_mean(ctx.models[v])
        for s in range(n_states):
            _ellipse(ax, mean[s, [i, j]], var[s, [i, j]], cmap(s), linewidth=1.5)
        ax.set(title=f"/{v}/", xlabel=f"c{i}", ylabel=f"c{j}" if k == 0 else None)
        dist = np.linalg.norm(means - means[-1][None], axis=2)
        for s in range(n_states):
            axes[1, k].plot(dist[:, s], "o-", markersize=2.5, color=cmap(s), label=f"S{s}")
        axes[1, k].set(xlabel="Vòng lặp EM", ylabel="‖μ_s(k) − μ_s(cuối)‖" if k == 0 else None, yscale="symlog")
        axes[1, k].grid(alpha=0.3)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle(f"Bước 3 – Quá trình hội tụ của các trạng thái GMM trên mặt phẳng (c{i}, c{j}). Trên: ○ = tâm khởi tạo (chia đều), "
                 f"đường = đường đi qua từng vòng EM, ★ = tâm hội tụ, elip 2σ của GMM cuối. Dưới: khoảng cách (toàn {n_mfcc} chiều) tới tâm hội tụ")
    fig.tight_layout()
    out.save(fig, "B3_4_hoi_tu_trang_thai_GMM_2D.png")

    fig, axes = plt.subplots(2, 5, figsize=(19, 7.5), gridspec_kw={"height_ratios": [1.2, 1]})
    for k, v in enumerate(LABELS):
        A = ctx.models[v].transmat_
        axes[0, k].imshow(A, cmap="Blues", vmin=0, vmax=1)
        for r in range(n_states):
            for c in range(n_states):
                if A[r, c] > 0.005:
                    axes[0, k].text(c, r, f"{A[r, c]:.2f}", ha="center", va="center", color="white" if A[r, c] > 0.5 else "black", fontsize=8.5)
        axes[0, k].set(title=f"Ma trận A – /{v}/", xticks=range(n_states), yticks=range(n_states), xlabel="đến j", ylabel="từ i" if k == 0 else None)
        dur = 1 / np.maximum(1e-6, 1 - np.diag(A)) * ctx.frame_shift_s * 1000
        dur[-1] = np.nan  # absorbing last state: duration = rest of the vowel
        viterbi_ms = np.zeros(n_states)
        for s in by_vowel[v]:
            viterbi_ms += np.bincount(viterbi_path(ctx.models[v], s)[1], minlength=n_states)
        viterbi_ms = viterbi_ms / len(by_vowel[v]) * ctx.frame_shift_s * 1000
        axes[1, k].bar(np.arange(n_states) - 0.2, np.nan_to_num(dur), 0.4, color=VOWEL_COLORS[v], alpha=0.5, label="1/(1−a_ii)")
        axes[1, k].bar(np.arange(n_states) + 0.2, viterbi_ms, 0.4, color=VOWEL_COLORS[v], label="Viterbi (TB train)")
        axes[1, k].set(xticks=range(n_states), xlabel="Trạng thái", ylabel="ms" if k == 0 else None)
        axes[1, k].legend(fontsize=7.5)
    fig.suptitle("Bước 3 – Ma trận chuyển trạng thái sau EM (chỉ a_ii, a_i,i+1 ≠ 0) và thời lượng mỗi trạng thái "
                 "(trạng thái cuối hấp thụ nên không có 1/(1−a_ii))")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.save(fig, "B3_5_ma_tran_chuyen_va_thoi_luong.png")

    fig, axes = plt.subplots(1, 5, figsize=(19, 4.2), sharey=True)
    lim = max(np.abs(_state_mean(ctx.models[v])[:, 1:13]).max() for v in LABELS)
    for k, v in enumerate(LABELS):
        mean = _state_mean(ctx.models[v])[:, :13]
        im = axes[k].imshow(mean[:, 1:].T, aspect="auto", origin="lower", cmap="coolwarm", vmin=-lim, vmax=lim,
                            extent=(-0.5, n_states - 0.5, 0.5, 12.5))
        axes[k].set(title=f"/{v}/", xlabel="Trạng thái", xticks=range(n_states))
    axes[0].set_ylabel("Hệ số MFCC tĩnh c1…c12")
    fig.colorbar(im, ax=axes, fraction=0.015)
    fig.suptitle("Bước 3 – Vector trung bình của từng trạng thái (MFCC tĩnh): mỗi trạng thái học một pha của nguyên âm")
    out.save(fig, "B3_6_trung_binh_trang_thai_MFCC.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    for v in LABELS:
        frames = np.vstack(by_vowel[v])
        ax.scatter(frames[:, i], frames[:, j], s=2, color=VOWEL_COLORS[v], alpha=0.08)
        mean, var = _state_mean(ctx.models[v]), _state_var(ctx.models[v])
        for s in range(n_states):
            _ellipse(ax, mean[s, [i, j]], var[s, [i, j]], VOWEL_COLORS[v], n_std=1.0, linewidth=1.4)
            ax.add_patch(Ellipse(mean[s, [i, j]], 2 * np.sqrt(var[s, i]), 2 * np.sqrt(var[s, j]),
                                 facecolor=VOWEL_COLORS[v], alpha=0.06, edgecolor="none"))
            ax.text(mean[s, i], mean[s, j], str(s), ha="center", va="center", fontsize=8, fontweight="bold", color=VOWEL_COLORS[v])
        ax.plot(mean[:, i], mean[:, j], "-", color=VOWEL_COLORS[v], linewidth=1, alpha=0.8)
    ax.legend(handles=[Patch(color=VOWEL_COLORS[v], label=f"/{v}/") for v in LABELS])
    ax.set(xlabel=f"c{i}", ylabel=f"c{j}",
           title=f"Bước 3 – Phân phối Gauss (đường chéo, elip 1σ) của {n_states} trạng thái × 5 HMM trên (c{i}, c{j});\n"
                 "số = chỉ số trạng thái, đường nối = thứ tự trái→phải")
    out.save(fig, "B3_7_elip_Gauss_cac_trang_thai_5_nguyen_am.png")


# ---------------------------------------------------------------- B4 model selection
def step4(ctx: Bai3Context, out: Out) -> None:
    rows = ctx.cv_rows
    best = ctx.best
    n_mfcc_values = sorted({r["n_mfcc"] for r in rows})
    s_values = sorted({r["n_states"] for r in rows})
    m_values = sorted({r["n_mix"] for r in rows})
    look = {(r["n_mfcc"], r["n_states"], r["n_mix"]): r for r in rows}
    vals = [r["cv_accuracy_mean"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, n in zip(axes, n_mfcc_values):
        grid = np.array([[look[(n, s, m)]["cv_accuracy_mean"] for m in m_values] for s in s_values])
        im = ax.imshow(grid, cmap="Blues", vmin=min(vals) - 2, vmax=max(vals))
        for r, s in enumerate(s_values):
            for c, m in enumerate(m_values):
                row = look[(n, s, m)]
                is_best = (n, s, m) == (best["n_mfcc"], best["n_states"], best["n_mix"])
                ax.text(c, r, f"{row['cv_accuracy_mean']:.2f}\n±{row['cv_accuracy_std']:.2f}", ha="center", va="center",
                        fontweight="bold" if is_best else "normal", fontsize=9,
                        color="white" if row["cv_accuracy_mean"] > (min(vals) + max(vals)) / 2 else "black")
                if is_best:
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#e63946", linewidth=3))
        ax.set(title=f"N_MFCC = {n}" + (" (13 tĩnh)" if n == 13 else " (+Δ)" if n == 26 else " (+Δ+ΔΔ)"),
               xticks=range(len(m_values)), xticklabels=m_values, yticks=range(len(s_values)), yticklabels=s_values,
               xlabel="nMixes", ylabel="nStates")
    fig.colorbar(im, ax=axes, fraction=0.02, label="Độ chính xác CV (%)")
    fig.suptitle(f"Bước 4 – Bảng chọn mô hình: {CV_FOLDS}-fold CV chia theo người nói trên 140 file train, 27 bộ {{N_MFCC, nStates, nMixes}}. "
                 f"Khung đỏ: chọn N_MFCC={best['n_mfcc']}, nStates={best['n_states']}, nMixes={best['n_mix']}")
    out.save(fig, "B4_1_bang_CV_27_cau_hinh.png")

    labels = ctx.labels("train")
    groups = ctx.groups("train")
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(labels, labels, groups))
    speakers = sorted(set(groups))
    mat = np.zeros((CV_FOLDS, len(speakers)))
    for f, (_, valid) in enumerate(folds):
        for idx in valid:
            mat[f, speakers.index(groups[idx])] = 1
    fig, ax = plt.subplots(figsize=(15, 3.2))
    ax.imshow(mat, cmap="Pastel1_r", aspect="auto")
    for f in range(CV_FOLDS):
        for k, s in enumerate(speakers):
            ax.text(k, f, "KĐ" if mat[f, k] else "HL", ha="center", va="center", fontsize=7)
    ax.set(yticks=range(CV_FOLDS), yticklabels=[f"Fold {f + 1}" for f in range(CV_FOLDS)], xticks=range(len(speakers)))
    ax.set_xticklabels([f"{s}" for s in speakers], rotation=90, fontsize=8)
    ax.set_title("Bước 4 – Chia 4 fold theo NGƯỜI NÓI (GroupKFold): mỗi fold giữ 7 người (35 file) để kiểm định (KĐ), "
                 "21 người còn lại để huấn luyện (HL) → không người nói nào vừa train vừa kiểm định")
    out.save(fig, "B4_2_chia_fold_theo_nguoi_noi.png")

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), gridspec_kw={"width_ratios": [2, 1, 1, 1]})
    order = sorted(rows, key=lambda r: -r["cv_accuracy_mean"])
    names = [f"{r['n_mfcc']}/{r['n_states']}/{r['n_mix']}" for r in order]
    for f in range(CV_FOLDS):
        axes[0].scatter(range(len(order)), [r[f"fold{f + 1}_accuracy"] for r in order], s=14, alpha=0.6, label=f"fold {f + 1}")
    axes[0].errorbar(range(len(order)), [r["cv_accuracy_mean"] for r in order], yerr=[r["cv_accuracy_std"] for r in order],
                     fmt="D-", color="k", markersize=4, linewidth=1, label="trung bình ± std")
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(names, rotation=90, fontsize=7.5)
    axes[0].set(title="(a) 27 cấu hình xếp theo CV (N_MFCC/nStates/nMixes)", ylabel="Độ chính xác (%)")
    axes[0].legend(fontsize=7.5, ncol=3)
    for ax, key, title in ((axes[1], "n_mfcc", "(b) theo N_MFCC"), (axes[2], "n_states", "(c) theo nStates"), (axes[3], "n_mix", "(d) theo nMixes")):
        values = sorted({r[key] for r in rows})
        data = [[r["cv_accuracy_mean"] for r in rows if r[key] == x] for x in values]
        ax.boxplot(data, tick_labels=values)
        for k, d in enumerate(data):
            ax.scatter(np.full(len(d), k + 1) + np.random.default_rng(k).uniform(-0.12, 0.12, len(d)), d, s=12, alpha=0.6)
        ax.set(title=title + " (gộp các tham số khác)", xlabel=key)
    fig.suptitle("Bước 4 – Phân tích kết quả cross-validation: độ chính xác từng fold và ảnh hưởng của từng siêu tham số")
    fig.tight_layout()
    out.save(fig, "B4_3_CV_tung_fold_va_anh_huong_sieu_tham_so.png")

    ref = {(int(r["n_mfcc"]), int(r["n_states"]), int(r["n_mix"])): float(r["test_accuracy_percent"])
           for r in read_csv(ctx.bai3_run / "metrics" / "test_accuracy_all_configs_reference.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for n, mk in zip(n_mfcc_values, ("o", "s", "^")):
        sub = [r for r in rows if r["n_mfcc"] == n]
        axes[0].scatter([r["free_params_per_hmm"] for r in sub], [r["cv_accuracy_mean"] for r in sub], marker=mk, s=50, label=f"N_MFCC={n}")
        axes[1].scatter([r["cv_accuracy_mean"] for r in sub], [ref[(n, r["n_states"], r["n_mix"])] for r in sub], marker=mk, s=50, label=f"N_MFCC={n}")
    axes[0].scatter(best["free_params_per_hmm"], best["cv_accuracy_mean"], s=250, facecolor="none", edgecolor="#e63946", linewidth=2.5, label="được chọn")
    axes[0].set(xscale="log", title="(a) Độ chính xác CV theo số tham số tự do mỗi HMM\n(nhiều tham số hơn không chắc tốt hơn vì dữ liệu ít)",
                xlabel="Số tham số (log)", ylabel="CV (%)")
    axes[0].legend()
    axes[1].scatter(best["cv_accuracy_mean"], ref[(best["n_mfcc"], best["n_states"], best["n_mix"])], s=250, facecolor="none", edgecolor="#e63946", linewidth=2.5)
    lo = min(vals + list(ref.values())) - 1
    axes[1].plot([lo, 100], [lo, 100], "k:", linewidth=1)
    axes[1].set(title="(b) CV (dùng để chọn) và độ chính xác test (chỉ tham khảo, KHÔNG dùng để chọn)",
                xlabel="CV trên tập train (%)", ylabel="Test (%)")
    axes[1].legend()
    fig.suptitle("Bước 4 – Độ phức tạp mô hình và mức khớp giữa CV và tập kiểm thử")
    fig.tight_layout()
    out.save(fig, "B4_4_so_tham_so_va_CV_vs_test.png")


# ---------------------------------------------------------------- B5 test
def _test_scores(ctx):
    rows = []
    seqs = ctx.sequences("test")
    for r, s, p in zip(ctx.test_records, seqs, ctx.predictions):
        assert (r.speaker_id, r.path.name) == (p["speaker_id"], p["filename"])
        ll = np.array([float(p[f"loglik_{v}"]) for v in LABELS]) / len(s)
        rows.append({"record": r, "seq": s, "pred": p["predicted_label"], "true": r.true_label, "ll_frame": ll})
    return rows


def step5(ctx: Bai3Context, out: Out) -> None:
    preds = [{**p, "is_correct": p["is_correct"] in ("True", "true", "1")} for p in ctx.predictions]
    matrix = confusion_matrix(preds, LABELS)
    acc = 100 * np.trace(matrix) / matrix.sum()
    plot_hmm_confusion_matrix(matrix, LABELS,
                              f"Bước 5 – Ma trận nhầm lẫn của mô hình tối ưu trên tập kiểm thử\nN_MFCC={ctx.n_mfcc}, {ctx.n_states} trạng thái, "
                              f"{ctx.n_mix} Gauss – độ chính xác {acc:.2f}% ({int(np.trace(matrix))}/{int(matrix.sum())})",
                              out.fig / "B5_1_ma_tran_nham_lan.png")
    out.saved.append("B5_1_ma_tran_nham_lan.png")

    rows = _test_scores(ctx)
    speakers = sorted({r["record"].speaker_id for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    grid = np.zeros((len(speakers), 5))
    for r in rows:
        y, x = speakers.index(r["record"].speaker_id), LABELS.index(r["true"])
        grid[y, x] = 1 if r["pred"] == r["true"] else 0
        axes[0].text(x, y, f"/{r['pred']}/", ha="center", va="center", fontsize=9, fontweight="bold" if r["pred"] != r["true"] else "normal")
    axes[0].imshow(grid, cmap="RdYlGn", vmin=-0.3, vmax=1.3, aspect="auto")
    axes[0].set(xticks=range(5), xticklabels=[f"file {v}.wav" for v in LABELS], yticks=range(len(speakers)),
                yticklabels=[f"{s} ({gender(s)})" for s in speakers], title="(a) Nhãn dự đoán của từng file test (xanh = Đúng, đỏ = Sai)")
    prf = read_csv(ctx.bai3_run / "metrics" / "per_class_metrics_best.csv")
    x = np.arange(5)
    for k, (key, name) in enumerate((("precision", "Precision"), ("recall", "Recall (= độ chính xác từng nguyên âm)"), ("f1_score", "F1"))):
        vals = [float(r[key]) * (100 if float(r[key]) <= 1 else 1) for r in prf]
        bars = axes[1].bar(x + (k - 1) * 0.27, vals, 0.27, label=name)
        for b, val in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.0f}", ha="center", fontsize=7)
    axes[1].set(xticks=x, xticklabels=VL, ylim=(70, 104), ylabel="%", title="(b) Chỉ số theo từng nguyên âm")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Bước 5 – Kết quả nhận dạng từng file trên tập kiểm thử (14 người nói × 5 nguyên âm)")
    fig.tight_layout()
    out.save(fig, "B5_2_ket_qua_tung_file_va_tung_nguyen_am.png")

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.4]})
    ll = np.array([r["ll_frame"] for r in rows])
    rel = ll - ll.max(axis=1, keepdims=True)
    order = sorted(range(len(rows)), key=lambda k: (LABELS.index(rows[k]["true"]), rows[k]["record"].speaker_id))
    im = axes[0].imshow(np.maximum(rel[order], -10), aspect="auto", cmap="viridis")
    for pos, k in enumerate(order):
        if rows[k]["pred"] != rows[k]["true"]:
            axes[0].add_patch(plt.Rectangle((LABELS.index(rows[k]["pred"]) - 0.5, pos - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
    for b in range(1, 5):
        axes[0].axhline(b * 14 - 0.5, color="white", linewidth=1.5)
    axes[0].set(xticks=range(5), xticklabels=[f"HMM /{v}/" for v in LABELS], yticks=[7 + 14 * k for k in range(5)],
                yticklabels=[f"file /{v}/" for v in LABELS],
                title="(a) log P(O|λ_v)/T − max: 0 = mô hình thắng (vàng)\nkhung đỏ = file nhận dạng sai")
    fig.colorbar(im, ax=axes[0], fraction=0.04)
    margins = []
    for r in rows:
        k = LABELS.index(r["true"])
        others = np.delete(r["ll_frame"], k)
        margins.append(r["ll_frame"][k] - others.max())
    idx = np.argsort(margins)
    colors = ["#111111" if margins[k] < 0 else VOWEL_COLORS[rows[k]["true"]] for k in idx]
    axes[1].bar(range(len(idx)), np.array(margins)[idx], color=colors)
    axes[1].axhline(0, color="k", linewidth=0.8)
    for pos, k in enumerate(idx[:6]):
        r = rows[k]
        axes[1].text(pos, margins[k] - 0.15 if margins[k] < 0 else margins[k] + 0.1,
                     f"{r['record'].speaker_id}/{r['true']}→{r['pred']}", rotation=90, fontsize=7.5,
                     va="top" if margins[k] < 0 else "bottom", ha="center")
    axes[1].set(title="(b) Biên quyết định mỗi file = [log P(O|λ_đúng) − max log P(O|λ_khác)] / T\n< 0 (đen) = nhận dạng sai; gần 0 = dễ nhầm",
                xlabel="70 file test (sắp xếp theo biên)", ylabel="Chênh log-likelihood / khung")
    axes[1].legend(handles=[Patch(color=VOWEL_COLORS[v], label=f"/{v}/") for v in LABELS] + [Patch(color="#111111", label="Sai")], ncol=6, fontsize=8)
    axes[1].set_ylim(min(margins) - 3.5, max(margins) + 1)
    fig.suptitle("Bước 5 – Quyết định nhận dạng = argmax_v log P(O | λ_v) (thuật toán Forward) trên 5 HMM")
    fig.tight_layout()
    out.save(fig, "B5_3_log_likelihood_va_bien_quyet_dinh.png")

    wrong = [r for r in rows if r["pred"] != r["true"]]
    if wrong:
        fig, axes = plt.subplots(1, len(wrong), figsize=(5.5 * len(wrong), 4.2), squeeze=False)
        for ax, r in zip(axes[0], wrong):
            ax.bar(VL, r["ll_frame"], color=[VOWEL_COLORS[v] for v in LABELS])
            ax.set_ylim(r["ll_frame"].min() - 3, r["ll_frame"].max() + 1.5)
            for k, v in enumerate(LABELS):
                ax.text(k, r["ll_frame"][k] + 0.2, f"{r['ll_frame'][k]:.2f}", ha="center", fontsize=8)
            ax.set_title(f"{r['record'].speaker_id}/{r['record'].path.name} ({gender(r['record'].speaker_id)}): "
                         f"đúng /{r['true']}/ → đoán /{r['pred']}/")
            ax.set_ylabel("log P(O|λ) / T")
        fig.suptitle("Bước 5 – Phân tích các file nhận dạng sai: log-likelihood chuẩn hoá theo số khung của 5 HMM")
        fig.tight_layout()
        out.save(fig, "B5_4_phan_tich_file_sai.png")


# ---------------------------------------------------------------- B6 Viterbi
def _viterbi_trellis(model, seq):
    framelogprob = model._compute_log_likelihood(seq)
    with np.errstate(divide="ignore"):
        log_a = np.log(model.transmat_)
        log_pi = np.log(model.startprob_)
    T, N = framelogprob.shape
    delta = np.full((T, N), -np.inf)
    psi = np.zeros((T, N), dtype=int)
    delta[0] = log_pi + framelogprob[0]
    for t in range(1, T):
        cand = delta[t - 1][:, None] + log_a
        psi[t] = cand.argmax(0)
        delta[t] = cand.max(0) + framelogprob[t]
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return delta, path


def step6(ctx: Bai3Context, out: Out) -> None:
    rows = _test_scores(ctx)
    rng = np.random.default_rng(VITERBI_SEED)
    chosen = sorted(rng.choice(len(rows), VITERBI_SAMPLE_COUNT, replace=False))
    cmap = plt.get_cmap(STATE_CMAP)
    n_states = ctx.n_states
    fig, axes = plt.subplots(len(chosen), 3, figsize=(19, 3.3 * len(chosen)), gridspec_kw={"width_ratios": [1.3, 1.2, 0.6]})
    table = []
    for row_ax, k in zip(axes, chosen):
        r = rows[k]
        rec, seq = r["record"], r["seq"]
        log_prob, states = viterbi_path(ctx.models[r["pred"]], seq)
        sr = rec.sample_rate
        start, end = ctx.observation_bounds(rec)
        t = np.arange(rec.samples.size) / sr
        row_ax[0].plot(t, rec.samples, color="#555", linewidth=0.5)
        shift = ctx.frame_shift_s
        for f, s in enumerate(states):
            row_ax[0].axvspan(start / sr + f * shift, start / sr + (f + 1) * shift, color=cmap(s), alpha=0.55, linewidth=0)
        row_ax[0].set_xlim(max(0, start / sr - 0.15), end / sr + 0.15)
        ok = "Đúng" if r["pred"] == r["true"] else "Sai"
        row_ax[0].set_title(f"{rec.speaker_id}/{rec.path.name}: nhãn /{r['true']}/ → dự đoán /{r['pred']}/ ({ok}) – tín hiệu tô màu theo trạng thái")
        row_ax[0].set_ylabel("Biên độ")
        mf = seq[:, 1:13].T
        row_ax[1].imshow(mf, aspect="auto", origin="lower", cmap="coolwarm", extent=(-0.5, len(seq) - 0.5, 0.5, 12.5))
        tw = row_ax[1].twinx()
        tw.step(range(len(states)), states, where="mid", color="k", linewidth=2.2)
        tw.set(ylim=(-0.5, n_states - 0.5), yticks=range(n_states), ylabel="Trạng thái q*_t")
        for b in np.flatnonzero(np.diff(states)) + 0.5:
            row_ax[1].axvline(b, color="k", linestyle=":", linewidth=1)
        row_ax[1].set(ylabel="c1…c12", title=f"Chuỗi Q* của HMM /{r['pred']}/ – log P(O,Q*|λ) = {log_prob:.1f}")
        ll = r["ll_frame"]
        row_ax[2].barh(VL, ll - ll.min() + 0.2, color=[VOWEL_COLORS[v] if v == r["pred"] else "#ccc" for v in LABELS])
        row_ax[2].invert_yaxis()
        row_ax[2].set(title="log P(O|λ_v)/T (dời gốc)", xticks=[])
        table.append({"speaker_id": rec.speaker_id, "filename": rec.path.name, "true_label": r["true"],
                      "predicted_label": r["pred"], "viterbi_log_prob": log_prob,
                      "state_sequence": " ".join(map(str, states)),
                      "frames_per_state": " ".join(str(int(c)) for c in np.bincount(states, minlength=n_states))})
    axes[-1, 0].set_xlabel("Thời gian (s)")
    axes[-1, 1].set_xlabel("Khung t")
    fig.legend(handles=[Patch(color=cmap(s), alpha=0.6, label=f"Trạng thái {s}") for s in range(n_states)], loc="lower center", ncol=n_states)
    fig.suptitle(f"Bước 6 – Chuỗi trạng thái tối ưu Q* (Viterbi) trên {len(chosen)} mẫu test ngẫu nhiên (seed {VITERBI_SEED}, giống src.bai3)\n"
                 "Q* luôn đi trái→phải; hmmlearn không ép kết thúc ở trạng thái cuối nên một số file dừng sớm hơn (VD trạng thái 2)", y=1.01)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    out.save(fig, "B6_1_viterbi_5_mau_ngau_nhien.png")
    write_csv(out.tab / "viterbi_5_mau.csv", table)

    r = rows[chosen[0]]
    model = ctx.models[r["pred"]]
    delta, path = _viterbi_trellis(model, r["seq"])
    _, lib_path = viterbi_path(model, r["seq"])
    assert np.array_equal(path, lib_path), "manual Viterbi differs from hmmlearn"
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [1.3, 1]}, sharex=True)
    shown = np.where(np.isfinite(delta), delta, np.nan)
    norm = shown - np.nanmax(shown, axis=1, keepdims=True)
    im = axes[0].imshow(np.maximum(norm.T, -60), aspect="auto", origin="lower", cmap="magma")
    axes[0].plot(range(len(path)), path, "o-", color="cyan", markersize=3.5, linewidth=1.5, label="đường truy vết ngược Q*")
    axes[0].set(ylabel="Trạng thái i", yticks=range(n_states),
                title="(a) Lưới Viterbi δ_t(i) = max xác suất (log) của đường tốt nhất kết thúc ở trạng thái i tại khung t (chuẩn hoá theo cột; -inf để trắng)")
    axes[0].legend(loc="upper left")
    fig.colorbar(im, ax=axes, fraction=0.02, label="δ_t(i) − max_j δ_t(j)")
    flp = model._compute_log_likelihood(r["seq"])
    for s in range(n_states):
        axes[1].plot(flp[:, s], color=cmap(s), linewidth=1.6, label=f"log b_{s}(o_t)")
    axes[1].set(xlabel="Khung t", ylabel="log b_i(o_t)",
                title="(b) Log-likelihood GMM của từng trạng thái cho mỗi khung: trạng thái của Q* thường là trạng thái có b_i(o_t) cao, nhưng bị ràng buộc trái→phải")
    axes[1].legend(ncol=n_states, fontsize=8)
    fig.suptitle(f"Bước 6 – Viterbi chi tiết cho {r['record'].speaker_id}/{r['record'].path.name} với HMM /{r['pred']}/ "
                 f"(cài lại thuật toán bằng numpy, trùng khớp hmmlearn)")
    out.save(fig, "B6_2_luoi_viterbi_chi_tiet.png")


# ---------------------------------------------------------------- B7 BT1 / BT2 / BT3
def step7(ctx: Bai3Context, out: Out) -> None:
    bt1 = read_csv(ctx.bai1_run / "metrics" / "accuracy_summary.csv")
    # BT1 on main has no validation-selected N_FFT; use the N_FFT its confusion matrix reports.
    with (ctx.bai1_run / "metrics" / "run_metadata.json").open(encoding="utf-8") as fh:
        bt1_nfft = str(json.load(fh).get("best_test_nfft_for_confusion_matrix", bt1[0]["n_fft"]))
    bt1_sel = next((r for r in bt1 if r["n_fft"] == bt1_nfft), bt1[0])
    bt2_basic = read_csv(ctx.bai2_run / "metrics" / "basic_model_accuracy.csv")[0]
    bt2_k = read_csv(ctx.bai2_run / "metrics" / "accuracy_by_k.csv")
    best_k = max(bt2_k, key=lambda r: (float(r["accuracy_percent"]), -int(r["k"])))["k"]
    preds = {
        f"BT1 FFT N_FFT={bt1_sel['n_fft']}": read_csv(next((ctx.bai1_run / "predictions").glob(f"*{bt1_sel['n_fft']}*.csv"))),
        "BT2 MFCC 1 vector": read_csv(ctx.bai2_run / "predictions" / "basic_mean_prototype.csv"),
        f"BT2 MFCC K-means K={best_k}": read_csv(ctx.bai2_run / "predictions" / f"predictions_k{best_k}.csv"),
        f"BT3 HMM {ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix}": ctx.predictions,
    }
    summary = [{"phuong_phap": f"BT1 FFT N_FFT={r['n_fft']}", "accuracy_percent": float(r["accuracy_percent"])} for r in bt1]
    summary.append({"phuong_phap": "BT2 MFCC 1 vector", "accuracy_percent": float(bt2_basic["accuracy_percent"])})
    summary += [{"phuong_phap": f"BT2 MFCC K-means K={r['k']}", "accuracy_percent": float(r["accuracy_percent"])} for r in bt2_k]
    acc3 = 100 * np.mean([p["is_correct"] in ("True", "true", "1") for p in ctx.predictions])
    summary.append({"phuong_phap": f"BT3 HMM {ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix}", "accuracy_percent": acc3})
    write_csv(out.tab / "so_sanh_BT1_BT2_BT3.csv", summary)

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    colors = ["#adb5bd" if s["phuong_phap"].startswith("BT1") else "#8ecae6" if s["phuong_phap"].startswith("BT2") else "#2a9d8f" for s in summary]
    bars = axes[0].bar(range(len(summary)), [s["accuracy_percent"] for s in summary], color=colors)
    for b, s in zip(bars, summary):
        axes[0].text(b.get_x() + b.get_width() / 2, s["accuracy_percent"] + 0.4, f"{s['accuracy_percent']:.2f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(range(len(summary)))
    axes[0].set_xticklabels([s["phuong_phap"] for s in summary], rotation=25, ha="right", fontsize=8.5)
    axes[0].set(ylim=(70, 101), ylabel="Độ chính xác trên 70 file test (%)", title="(a) Độ chính xác tổng hợp")
    axes[0].legend(handles=[Patch(color="#adb5bd", label="BT1: FFT + 1 vector + Euclid"), Patch(color="#8ecae6", label="BT2: MFCC + (K-means) + Euclid"),
                            Patch(color="#2a9d8f", label="BT3: MFCC(+Δ) + GMM-HMM")], loc="lower left", fontsize=8)
    per_vowel = {}
    for name, p in preds.items():
        per_vowel[name] = [100 * np.mean([q["is_correct"] in ("True", "true", "1") for q in p if q["true_label"] == v]) for v in LABELS]
    x = np.arange(5)
    for k, (name, vals) in enumerate(per_vowel.items()):
        axes[1].bar(x + (k - 1.5) * 0.2, vals, 0.2, label=name, color=["#adb5bd", "#bde0fe", "#8ecae6", "#2a9d8f"][k])
    axes[1].set(xticks=x, xticklabels=VL, ylim=(40, 105), ylabel="%", title="(b) Độ chính xác từng nguyên âm (14 file/nguyên âm)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Bước 7 – So sánh BT1 → BT2 → BT3 trên cùng tập kiểm thử (cùng phân đoạn STE của BT1)")
    fig.tight_layout()
    out.save(fig, "B7_1_so_sanh_BT1_BT2_BT3.png")

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    for ax, (name, p) in zip(axes, preds.items()):
        m = confusion_matrix([{**q, "is_correct": q["is_correct"] in ("True", "true", "1")} for q in p], LABELS)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=14)
        for r in range(5):
            for c in range(5):
                if m[r, c]:
                    ax.text(c, r, int(m[r, c]), ha="center", va="center", color="white" if m[r, c] > 7 else ("#c1121f" if r != c else "k"), fontweight="bold" if r != c else "normal")
        ax.set(xticks=range(5), yticks=range(5), xticklabels=VL, yticklabels=VL, xlabel="Dự đoán",
               title=f"{name}\n{100 * np.trace(m) / m.sum():.2f}%")
    axes[0].set_ylabel("Nhãn đúng")
    fig.suptitle("Bước 7 – Ma trận nhầm lẫn của BT1, BT2 và BT3 trên cùng 70 file test (số màu đỏ = nhận dạng sai)")
    fig.tight_layout()
    out.save(fig, "B7_2_ma_tran_nham_lan_BT1_BT2_BT3.png")

    key = lambda q: (q["speaker_id"], q["filename"])  # noqa: E731
    p2 = {key(q): q for q in preds[f"BT2 MFCC K-means K={best_k}"]}
    speakers = sorted({q["speaker_id"] for q in ctx.predictions})
    grid = np.zeros((len(speakers), 5))
    names = {0: "cả hai đúng", 1: "BT3 sửa được lỗi BT2", 2: "BT3 sai thêm", 3: "cả hai sai"}
    counts = {k: 0 for k in names}
    fig, ax = plt.subplots(figsize=(8, 8))
    for q in ctx.predictions:
        ok3 = q["is_correct"] in ("True", "true", "1")
        old = p2[key(q)]
        ok2 = old["is_correct"] in ("True", "true", "1")
        code = 0 if ok2 and ok3 else 1 if ok3 else 2 if ok2 else 3
        counts[code] += 1
        y, x = speakers.index(q["speaker_id"]), LABELS.index(q["true_label"])
        grid[y, x] = code
        if code:
            ax.text(x, y, f"BT2:/{old['predicted_label']}/\nBT3:/{q['predicted_label']}/", ha="center", va="center", fontsize=7.5)
    from matplotlib.colors import ListedColormap
    ax.imshow(grid, cmap=ListedColormap(["#d8f3dc", "#52b788", "#e63946", "#6c757d"]), vmin=0, vmax=3, aspect="auto")
    ax.set(xticks=range(5), xticklabels=[f"{v}.wav" for v in LABELS], yticks=range(len(speakers)), yticklabels=speakers)
    ax.legend(handles=[Patch(color=c, label=f"{names[k]} ({counts[k]})") for k, c in enumerate(["#d8f3dc", "#52b788", "#e63946", "#6c757d"])],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)
    ax.set_title(f"Bước 7 – Thay đổi kết quả từng file: BT2 (K-means K={best_k}) → BT3 (HMM)")
    out.save(fig, "B7_3_thay_doi_tung_file_BT2_sang_BT3.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bài 3 – hình trực quan cho từng bước")
    parser.add_argument("--steps", nargs="*", type=int, default=list(range(8)))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    root = Path(__file__).resolve().parents[1]
    ctx = load_context(root)
    logging.info("Dùng BT3 run %s: N_MFCC=%d, nStates=%d, nMixes=%d", ctx.bai3_run.name, ctx.n_mfcc, ctx.n_states, ctx.n_mix)
    out = Out(root)
    pair = None
    for step in args.steps:
        logging.info("Bước %d", step)
        if step == 0:
            step0(ctx, out)
        elif step == 1:
            step1(ctx, out)
        elif step == 2:
            pair = step2(ctx, out)
        elif step == 3:
            if pair is None:
                frames13 = {v: np.vstack(s)[:, :13] for v, s in ctx.by_vowel("train", 13).items()}
                pair = fisher_best_pair(frames13, range(1, 13))
            step3(ctx, out, pair)
        elif step == 4:
            step4(ctx, out)
        elif step == 5:
            step5(ctx, out)
        elif step == 6:
            step6(ctx, out)
        elif step == 7:
            step7(ctx, out)
    logging.info("Đã lưu %d hình vào %s", len(out.saved), out.fig)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

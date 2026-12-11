"""Plots generated from recorded waveforms, features, and model artifacts."""
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .features import spectral_features


def figure(size):
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def save(fig, path):
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=300)


def plot_features(audio, features, config, path, title):
    fig = figure((11, 12))
    wave, energy, zcr, spectrum, mfcc = fig.subplots(5, 1)
    rate = audio.sample_rate
    t = np.arange(len(audio.original)) / rate
    start, stop = audio.start / rate, audio.stop / rate
    wave.plot(t, audio.original, lw=.65, color="#617286", label="Trước phân đoạn")
    wave.plot(t[audio.start:audio.stop], audio.speech, lw=.75, color="#006b70", label="Giữ lại")
    wave.legend(loc="upper right")
    wave.set_ylabel("Biên độ")
    energy.plot(audio.centers, audio.energy_db, color="#006b70")
    energy.axhline(audio.threshold_db, color="#ad511c", ls="--", label="Ngưỡng")
    energy.legend(loc="upper right")
    energy.set_ylabel("Năng lượng (dB)")
    zcr.plot(audio.centers, audio.zcr, color="#455a9c")
    zcr.set_ylabel("ZCR")
    for axis in (wave, energy, zcr):
        axis.axvspan(start, stop, facecolor="#006b70", alpha=.09)
        axis.set_xlim(0, len(t) / rate)
        axis.set_xlabel("Giây từ đầu bản ghi")
    power, _ = spectral_features(audio, config)
    span = len(features) * config["preprocessing"]["hop_ms"] / 1000
    spectrum.imshow(10 * np.log10(np.maximum(power.T, 1e-12)), origin="lower",
                    extent=(0, span, 0, rate / 2), aspect="auto", cmap="magma")
    spectrum.set(xlabel="Giây từ vùng giữ lại", ylabel="Tần số (Hz)")
    image = mfcc.imshow(features.T, origin="lower", extent=(0, span, -.5, 38.5),
                        aspect="auto", cmap="RdBu_r")
    for level in (12.5, 25.5):
        mfcc.axhline(level, color="black", lw=.7)
    mfcc.set_yticks([6, 19, 32], ["Tĩnh", "Delta", "Delta²"])
    mfcc.set_xlabel("Giây từ vùng giữ lại")
    fig.colorbar(image, ax=mfcc, label="Giá trị đặc trưng")
    fig.suptitle(title)
    save(fig, path)


def plot_confusion(matrix, ids, labels, caption, path):
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    fig = figure((15, 14))
    axis = fig.subplots()
    image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
    texts = [f"{key[2:]} {labels[key]}" for key in ids]
    axis.set_xticks(np.arange(len(ids)), texts, rotation=90, fontsize=6.5)
    axis.set_yticks(np.arange(len(ids)), texts, fontsize=6.5)
    axis.set(xlabel="Nhãn dự đoán", ylabel="Nhãn đúng",
             title=f"Ma trận nhầm lẫn · {caption} · {matrix.sum()} mẫu có nhãn")
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    maximum, diagonal_max = off.max(), np.diag(matrix).max()
    for i, j in np.argwhere(matrix):
        value = matrix[i, j]
        axis.text(j, i, str(value), ha="center", va="center", fontsize=5.5,
                  color="white" if value > matrix.max() * .55 else "#152e45")
        color = None
        if i == j and value == diagonal_max:
            color = "#2ca47a"
        if i != j and value == maximum:
            color = "#df792b"
        if color:
            axis.add_patch(Rectangle((j - .49, i - .49), .98, .98, fill=False,
                                     edgecolor=color, linewidth=1.2))
    bar = fig.colorbar(image, ax=axis, label="Số mẫu", shrink=.8)
    bar.locator = MaxNLocator(nbins=7, integer=True)
    bar.update_ticks()
    annotations = []
    if diagonal_max:
        annotations.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="#2ca47a",
                                     label="Ô đúng nhiều nhất"))
    if maximum:
        annotations.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="#df792b",
                                     label="Ô nhầm nhiều nhất"))
    if annotations:
        fig.legend(handles=annotations, loc="outside upper center", ncols=2, frameon=False)
    save(fig, path)


def plot_viterbi(audio, time, states, score, n_states, title, path):
    fig = figure((9, 4.8))
    wave, axis = fig.subplots(2, 1, sharex=True)
    t = np.arange(len(audio.original)) / audio.sample_rate
    wave.plot(t, audio.original, color="#92a6b1", lw=.65)
    wave.plot(t[audio.start:audio.stop], audio.speech, color="#006b70", lw=.85)
    wave.set_ylabel("Biên độ")
    axis.step(time, states, where="mid", color="#455a9c")
    axis.set(xlabel="Giây từ đầu bản ghi", ylabel="Trạng thái HMM",
             yticks=np.arange(n_states), xlim=(0, len(t) / audio.sample_rate),
             title=f"Điểm Viterbi {score:.2f}")
    fig.suptitle(title)
    save(fig, path)

"""Bài 3 – extra experiments (E1 … E7) with figures.

Run after ``python -m src.bai3`` (≈ 15 phút với 4 nhân CPU):

    python -m src.bai3_experiments                 # all
    python -m src.bai3_experiments --only E1 E6

Every choice is made with the same speaker-grouped 4-fold CV on the training
set as ``src.bai3``; test numbers are shown for reference only.

E1 vùng quan sát: toàn vùng nguyên âm vs 1/3 giữa (như BT2)
E2 hiệp phương sai đường chéo vs đầy đủ
E3 cấu trúc HMM trái→phải vs ergodic (nối đầy đủ)
E4 độ ổn định của việc chọn mô hình khi chia fold khác nhau
E5 đường học: độ chính xác theo số người nói huấn luyện
E6 khả năng chống nhiễu trắng (SNR) – BT2 K-means vs BT3 HMM
E7 ảnh hưởng của số vòng lặp EM
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from src.bai1 import _prepare_record  # noqa: E402
from src.bai3 import CV_FOLDS, N_MIX_VALUES, N_STATES_VALUES  # noqa: E402
from src.common.bai3_context import (  # noqa: E402
    LABELS, VOWEL_COLORS, Bai3Context, load_context, write_csv,
)
from src.features.mfcc_dynamic import N_MFCC_VALUES, extract_mfcc_sequence  # noqa: E402
from src.features.mfcc_features import extract_mfcc_frames  # noqa: E402
from src.models.gmm_hmm import (  # noqa: E402
    free_parameter_count, init_vowel_hmm, predict_max_likelihood, train_vowel_hmms,
)
from src.models.kmeans_model import predict_nearest_centroid  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
CONFIGS = list(itertools.product(N_MFCC_VALUES, N_STATES_VALUES, N_MIX_VALUES))


# ------------------------------------------------------------------ helpers
def _group(seqs, labels, idx):
    return {v: [seqs[i] for i in idx if labels[i] == v] for v in LABELS}


def _accuracy(models, seqs, labels, idx) -> float:
    hits = [predict_max_likelihood(seqs[i], models, LABELS)[0] == labels[i] for i in idx]
    return 100.0 * float(np.mean(hits))


def cv_folds(seqs, labels, folds, n_states, n_mix, **kw) -> list[float]:
    if min(len(s) for s in seqs) < n_states:
        return [float("nan")] * len(folds)  # some sequence is shorter than the number of states
    out = []
    for tr, va in folds:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models = train_vowel_hmms(_group(seqs, labels, tr), LABELS, n_states, n_mix, **kw)
        out.append(_accuracy(models, seqs, labels, va))
    return out


def test_acc(train_seqs, train_labels, test_seqs, test_labels, n_states, n_mix, **kw) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = train_vowel_hmms(_group(train_seqs, train_labels, range(len(train_labels))), LABELS, n_states, n_mix, **kw)
    return _accuracy(models, test_seqs, test_labels, range(len(test_labels)))


def full_param_count(n_states, n_mix, dim) -> int:
    return n_states * n_mix * (dim + dim * (dim + 1) // 2) + n_states * (n_mix - 1) + n_states - 1


def shuffled_group_folds(groups, n_folds, seed):
    speakers = sorted(set(groups))
    rng = np.random.default_rng(seed)
    order = rng.permutation(speakers)
    fold_of = {s: k % n_folds for k, s in enumerate(order)}
    idx = np.arange(len(groups))
    return [(idx[[fold_of[g] != f for g in groups]], idx[[fold_of[g] == f for g in groups]]) for f in range(n_folds)]


class Exp:
    def __init__(self, ctx: Bai3Context, jobs: int):
        self.ctx = ctx
        self.jobs = jobs
        root = ctx.project_root
        self.fig = root / "reports" / "figures" / "bai3"
        self.tab = root / "reports" / "tables" / "bai3" / "thi_nghiem"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.tab.mkdir(parents=True, exist_ok=True)
        self.labels = ctx.labels("train")
        self.groups = ctx.groups("train")
        self.test_labels = ctx.labels("test")
        self.folds = list(GroupKFold(n_splits=CV_FOLDS).split(self.labels, self.labels, self.groups))
        self.summary: list[dict[str, Any]] = []

    def par(self, tasks):
        return Parallel(n_jobs=self.jobs)(tasks)

    def save(self, fig, name):
        fig.savefig(self.fig / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info("  %s", name)

    # -------------------------------------------------------------- E1
    def e1_region(self):
        ctx = self.ctx
        rows = []
        for region in ("vowel", "stable"):
            seqs = {n: ctx.sequences("train", n, region) for n in N_MFCC_VALUES}
            res = self.par(delayed(cv_folds)(seqs[n], self.labels, self.folds, s, m) for n, s, m in CONFIGS)
            for (n, s, m), f in zip(CONFIGS, res):
                rows.append({"region": region, "n_mfcc": n, "n_states": s, "n_mix": m,
                             "cv_mean": float(np.mean(f)), "cv_std": float(np.std(f))})
        for region in ("vowel", "stable"):
            best = max((r for r in rows if r["region"] == region and np.isfinite(r["cv_mean"])), key=lambda r: r["cv_mean"])
            best["test_reference"] = test_acc(ctx.sequences("train", best["n_mfcc"], region), self.labels,
                                              ctx.sequences("test", best["n_mfcc"], region), self.test_labels,
                                              best["n_states"], best["n_mix"])
        write_csv(self.tab / "E1_vung_quan_sat.csv", rows)
        names = {"vowel": "Toàn vùng nguyên âm (BT3)", "stable": "1/3 giữa (như BT2)"}
        fig, axes = plt.subplots(1, 2, figsize=(17, 5), gridspec_kw={"width_ratios": [2.2, 1]})
        x = np.arange(len(CONFIGS))
        for k, (region, color) in enumerate((("vowel", "#2a9d8f"), ("stable", "#e9c46a"))):
            vals = [next(r["cv_mean"] for r in rows if r["region"] == region and (r["n_mfcc"], r["n_states"], r["n_mix"]) == c) for c in CONFIGS]
            axes[0].bar(x + (k - 0.5) * 0.4, np.nan_to_num(vals), 0.4, color=color, label=names[region])
            for xi, v in zip(x, vals):
                if not np.isfinite(v):
                    axes[0].text(xi + (k - 0.5) * 0.4, 51, "×", ha="center", color="#c1121f", fontsize=11, fontweight="bold")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"{n}/{s}/{m}" for n, s, m in CONFIGS], rotation=90, fontsize=8)
        min_stable = min(len(q) for q in ctx.sequences("train", 13, "stable"))
        axes[0].set(ylim=(50, 100), ylabel="CV (%)",
                    title=f"(a) CV cho 27 cấu hình N_MFCC/nStates/nMixes (× = không huấn luyện được: file ngắn nhất ở 1/3 giữa chỉ có {min_stable} khung < nStates)")
        axes[0].legend()
        bests = [max((r for r in rows if r["region"] == g and np.isfinite(r["cv_mean"])), key=lambda r: r["cv_mean"]) for g in ("vowel", "stable")]
        xb = np.arange(2)
        axes[1].bar(xb - 0.2, [b["cv_mean"] for b in bests], 0.4, color="#264653", label="CV tốt nhất")
        axes[1].bar(xb + 0.2, [b["test_reference"] for b in bests], 0.4, color="#a8dadc", label="Test (tham khảo)")
        for k, b in enumerate(bests):
            axes[1].text(k - 0.2, b["cv_mean"] + 0.5, f"{b['cv_mean']:.1f}", ha="center")
            axes[1].text(k + 0.2, b["test_reference"] + 0.5, f"{b['test_reference']:.1f}", ha="center")
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels([f"{names[g]}\n({b['n_mfcc']}/{b['n_states']}/{b['n_mix']})" for g, b in zip(("vowel", "stable"), bests)])
        axes[1].set(ylim=(50, 102), title="(b) Cấu hình tốt nhất mỗi cách")
        axes[1].legend(loc="lower right")
        fig.suptitle("E1 – Quan sát của HMM: toàn vùng nguyên âm (~32 khung) hay 1/3 giữa (~9 khung, như BT2)?")
        fig.tight_layout()
        self.save(fig, "E1_toan_vung_vs_1_3_giua.png")
        self.summary.append({"thi_nghiem": "E1 vùng quan sát", "ket_qua": "; ".join(
            f"{names[g]}: CV {b['cv_mean']:.2f}% ({b['n_mfcc']}/{b['n_states']}/{b['n_mix']}), test {b['test_reference']:.2f}%"
            for g, b in zip(("vowel", "stable"), bests))})

    # -------------------------------------------------------------- E2 + E3
    def e2_covariance(self):
        ctx = self.ctx
        grid = [(n, s, m, cov) for n in (13, 26) for s in N_STATES_VALUES for m in (1, 2) for cov in ("diag", "full")]
        res = self.par(delayed(cv_folds)(ctx.sequences("train", n), self.labels, self.folds, s, m, covariance_type=cov)
                       for n, s, m, cov in grid)
        rows = []
        for (n, s, m, cov), f in zip(grid, res):
            params = free_parameter_count(s, m, n) if cov == "diag" else full_param_count(s, m, n)
            rows.append({"n_mfcc": n, "n_states": s, "n_mix": m, "covariance": cov, "params": params,
                         "cv_mean": float(np.mean(f)), "cv_std": float(np.std(f))})
        write_csv(self.tab / "E2_diag_vs_full.csv", rows)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        keys = [(n, s, m) for n in (13, 26) for s in N_STATES_VALUES for m in (1, 2)]
        x = np.arange(len(keys))
        for k, (cov, c) in enumerate((("diag", "#2a9d8f"), ("full", "#e76f51"))):
            vals = [next(r["cv_mean"] for r in rows if (r["n_mfcc"], r["n_states"], r["n_mix"], r["covariance"]) == (*key, cov)) for key in keys]
            axes[0].bar(x + (k - 0.5) * 0.4, vals, 0.4, color=c, label="đường chéo (diag)" if cov == "diag" else "đầy đủ (full)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"{n}/{s}/{m}" for n, s, m in keys], rotation=60)
        axes[0].set(ylim=(50, 100), ylabel="CV (%)", title="(a) CV theo cấu hình N_MFCC/nStates/nMixes")
        axes[0].legend()
        for cov, c in (("diag", "#2a9d8f"), ("full", "#e76f51")):
            sub = [r for r in rows if r["covariance"] == cov]
            axes[1].scatter([r["params"] for r in sub], [r["cv_mean"] for r in sub], color=c, s=45, label=cov)
        axes[1].axvline(140 / 5 * 32, color="#555", linestyle=":")
        axes[1].text(140 / 5 * 32 * 1.05, 55, "≈ số khung train\nmỗi nguyên âm (~900)", fontsize=8.5)
        axes[1].set(xscale="log", xlabel="Số tham số tự do mỗi HMM (log)", ylabel="CV (%)", ylim=(50, 100),
                    title="(b) Full không tốt hơn rõ rệt nhưng cần gấp ~4–8 lần tham số\n(gần bằng hoặc vượt số khung train của mỗi nguyên âm)")
        axes[1].legend()
        fig.suptitle("E2 – GMM hiệp phương sai đường chéo (giả định các chiều MFCC độc lập) vs đầy đủ")
        fig.tight_layout()
        self.save(fig, "E2_hiep_phuong_sai_diag_vs_full.png")
        best = {cov: max((r for r in rows if r["covariance"] == cov), key=lambda r: r["cv_mean"]) for cov in ("diag", "full")}
        self.summary.append({"thi_nghiem": "E2 diag vs full", "ket_qua": "; ".join(
            f"{cov}: CV tốt nhất {b['cv_mean']:.2f}% ({b['n_mfcc']}/{b['n_states']}/{b['n_mix']}, {b['params']} tham số)" for cov, b in best.items())})

    def e3_topology(self):
        ctx = self.ctx
        grid = [(s, m, top) for s in N_STATES_VALUES for m in (1, 2) for top in ("left-right", "ergodic")]
        n = ctx.n_mfcc
        res = self.par(delayed(cv_folds)(ctx.sequences("train", n), self.labels, self.folds, s, m, topology=top) for s, m, top in grid)
        rows = [{"n_mfcc": n, "n_states": s, "n_mix": m, "topology": top, "cv_mean": float(np.mean(f)), "cv_std": float(np.std(f))}
                for (s, m, top), f in zip(grid, res)]
        write_csv(self.tab / "E3_trai_phai_vs_ergodic.csv", rows)
        from src.models.gmm_hmm import train_vowel_hmm
        seqs = ctx.by_vowel("train")["a"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            erg = train_vowel_hmm(seqs, ctx.n_states, ctx.n_mix, topology="ergodic")
        fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.4, 1, 1]})
        keys = [(s, m) for s in N_STATES_VALUES for m in (1, 2)]
        x = np.arange(len(keys))
        for k, (top, c) in enumerate((("left-right", "#2a9d8f"), ("ergodic", "#8d99ae"))):
            vals = [next(r["cv_mean"] for r in rows if (r["n_states"], r["n_mix"], r["topology"]) == (*key, top)) for key in keys]
            errs = [next(r["cv_std"] for r in rows if (r["n_states"], r["n_mix"], r["topology"]) == (*key, top)) for key in keys]
            axes[0].bar(x + (k - 0.5) * 0.4, vals, 0.4, yerr=errs, capsize=3, color=c, label="trái→phải (Bakis)" if top == "left-right" else "ergodic")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f"{s} trạng thái\n{m} Gauss" for s, m in keys])
        axes[0].set(ylim=(70, 100), ylabel="CV (%)", title=f"(a) CV, N_MFCC = {n}")
        axes[0].legend()
        for ax, A, title in ((axes[1], ctx.models["a"].transmat_, "(b) A của HMM /a/ trái→phải"),
                             (axes[2], erg.transmat_, "(c) A của HMM /a/ ergodic (học tự do)")):
            ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
            for r in range(A.shape[0]):
                for c2 in range(A.shape[1]):
                    ax.text(c2, r, f"{A[r, c2]:.2f}", ha="center", va="center", fontsize=8, color="white" if A[r, c2] > 0.5 else "black")
            ax.set(title=title, xlabel="đến j", ylabel="từ i")
        fig.suptitle("E3 – Cấu trúc HMM: trái→phải (thứ tự thời gian đầu→giữa→cuối) vs ergodic (mọi trạng thái nối với nhau)")
        fig.tight_layout()
        self.save(fig, "E3_cau_truc_trai_phai_vs_ergodic.png")
        best = {t: max((r for r in rows if r["topology"] == t), key=lambda r: r["cv_mean"]) for t in ("left-right", "ergodic")}
        self.summary.append({"thi_nghiem": "E3 topology", "ket_qua": "; ".join(
            f"{t}: CV tốt nhất {b['cv_mean']:.2f}% ({b['n_states']} trạng thái, {b['n_mix']} Gauss)" for t, b in best.items())})

    # -------------------------------------------------------------- E4
    def e4_stability(self, seeds=(1, 2, 3)):
        ctx = self.ctx
        seqs = {n: ctx.sequences("train", n) for n in N_MFCC_VALUES}
        partitions = {"GroupKFold (dùng trong src.bai3)": self.folds}
        for seed in seeds:
            partitions[f"chia ngẫu nhiên seed {seed}"] = shuffled_group_folds(self.groups, CV_FOLDS, seed)
        rows = []
        for name, folds in partitions.items():
            if name.startswith("GroupKFold"):
                for r in ctx.cv_rows:
                    rows.append({"partition": name, "n_mfcc": r["n_mfcc"], "n_states": r["n_states"], "n_mix": r["n_mix"], "cv_mean": r["cv_accuracy_mean"]})
                continue
            res = self.par(delayed(cv_folds)(seqs[n], self.labels, folds, s, m) for n, s, m in CONFIGS)
            for (n, s, m), f in zip(CONFIGS, res):
                rows.append({"partition": name, "n_mfcc": n, "n_states": s, "n_mix": m, "cv_mean": float(np.mean(f))})
        write_csv(self.tab / "E4_on_dinh_chon_mo_hinh.csv", rows)
        mat = np.array([[next(r["cv_mean"] for r in rows if r["partition"] == p and (r["n_mfcc"], r["n_states"], r["n_mix"]) == c) for c in CONFIGS] for p in partitions])
        mean = mat.mean(0)
        order = np.argsort(-mean)
        chosen = CONFIGS.index((ctx.n_mfcc, ctx.n_states, ctx.n_mix))
        fig, axes = plt.subplots(2, 1, figsize=(16, 8.5), gridspec_kw={"height_ratios": [1.2, 1]})
        im = axes[0].imshow(mat[:, order], aspect="auto", cmap="Blues")
        for p in range(mat.shape[0]):
            win = int(np.argmax(mat[p]))
            for k, c in enumerate(order):
                axes[0].text(k, p, f"{mat[p, c]:.1f}", ha="center", va="center", fontsize=7,
                             fontweight="bold" if c == win else "normal", color="white" if mat[p, c] > mean.max() - 2 else "black")
            axes[0].add_patch(plt.Rectangle((list(order).index(win) - 0.5, p - 0.5), 1, 1, fill=False, edgecolor="#e63946", linewidth=2))
        axes[0].set(yticks=range(len(partitions)), yticklabels=list(partitions), xticks=range(len(CONFIGS)))
        axes[0].set_xticklabels([f"{CONFIGS[c][0]}/{CONFIGS[c][1]}/{CONFIGS[c][2]}" for c in order], rotation=90, fontsize=8)
        axes[0].set_title("(a) CV của 27 cấu hình với 4 cách chia người nói vào 4 fold (khung đỏ = cấu hình thắng ở mỗi cách chia)")
        fig.colorbar(im, ax=axes[0], fraction=0.02)
        ranks = np.array([np.argsort(np.argsort(-row)) + 1 for row in mat])
        mean_rank = ranks.mean(0)
        top = np.argsort(mean_rank)[:10]
        axes[1].bar(range(len(top)), mean_rank[top], color=["#e63946" if c == chosen else "#8ecae6" for c in top])
        axes[1].errorbar(range(len(top)), mean_rank[top], yerr=ranks[:, top].std(0), fmt="none", color="k", capsize=3)
        axes[1].set_xticks(range(len(top)))
        axes[1].set_xticklabels([f"{CONFIGS[c][0]}/{CONFIGS[c][1]}/{CONFIGS[c][2]}\nCV TB {mean[c]:.1f}%" for c in top], fontsize=8.5)
        axes[1].set(ylabel="Thứ hạng trung bình (1 = tốt nhất)", title="(b) 10 cấu hình có thứ hạng trung bình tốt nhất (đỏ = cấu hình được chọn ở src.bai3)")
        fig.suptitle("E4 – Độ ổn định của việc chọn mô hình: với 28 người nói, chênh lệch giữa các cấu hình tốt nhỏ hơn độ dao động do cách chia fold")
        fig.tight_layout()
        self.save(fig, "E4_on_dinh_chon_mo_hinh_CV.png")
        winners = [CONFIGS[int(np.argmax(row))] for row in mat]
        self.summary.append({"thi_nghiem": "E4 ổn định CV", "ket_qua":
                             f"cấu hình thắng ở từng cách chia: {', '.join('/'.join(map(str, w)) for w in winners)}; "
                             f"{ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix} có hạng TB {mean_rank[chosen]:.1f}, CV TB {mean[chosen]:.2f}%; "
                             f"cấu hình có CV TB cao nhất: {'/'.join(map(str, CONFIGS[int(np.argmax(mean))]))} ({mean.max():.2f}%)"})

    # -------------------------------------------------------------- E5
    def e5_learning_curve(self, sizes=(3, 6, 9, 12, 15, 18, 21), repeats=4):
        ctx = self.ctx
        seqs = ctx.sequences("train")
        tasks, keys = [], []
        for size in sizes:
            for rep in range(repeats if size < 21 else 1):
                rng = np.random.default_rng(100 * size + rep)
                folds = []
                for tr, va in self.folds:
                    spk = sorted({self.groups[i] for i in tr})
                    keep = set(rng.choice(spk, size, replace=False))
                    folds.append((np.array([i for i in tr if self.groups[i] in keep]), va))
                tasks.append(delayed(cv_folds)(seqs, self.labels, folds, ctx.n_states, ctx.n_mix))
                keys.append((size, rep))
        res = self.par(tasks)
        rows = [{"train_speakers": s, "repeat": r, "cv_mean": float(np.mean(f))} for (s, r), f in zip(keys, res)]
        write_csv(self.tab / "E5_duong_hoc.csv", rows)
        fig, ax = plt.subplots(figsize=(10, 5))
        means = [np.mean([r["cv_mean"] for r in rows if r["train_speakers"] == s]) for s in sizes]
        stds = [np.std([r["cv_mean"] for r in rows if r["train_speakers"] == s]) for s in sizes]
        for r in rows:
            ax.scatter(r["train_speakers"], r["cv_mean"], color="#8ecae6", s=20)
        ax.errorbar(sizes, means, yerr=stds, fmt="o-", color="#264653", capsize=4, linewidth=2, label="trung bình ± std")
        ax.set(xlabel="Số người nói dùng để huấn luyện mỗi fold (≤ 21)", ylabel="Độ chính xác trên 7 người kiểm định (%)",
               title=f"E5 – Đường học của HMM {ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix}: thêm người nói huấn luyện → độ chính xác tăng")
        ax.grid(alpha=0.3)
        ax.legend()
        self.save(fig, "E5_duong_hoc_so_nguoi_noi.png")
        self.summary.append({"thi_nghiem": "E5 đường học", "ket_qua": ", ".join(f"{s} người: {m:.1f}%" for s, m in zip(sizes, means))})

    # -------------------------------------------------------------- E6
    def e6_noise(self, snrs=(None, 30, 20, 15, 10, 5), seeds=(0, 1, 2)):
        ctx = self.ctx
        cfg = ctx.config
        centers = np.load(ctx.bai2_run / "models" / "kmeans_k4.npz")
        centers_by_vowel = {str(v): centers["centers"][k] for k, v in enumerate(centers["labels"])}
        from src.bai1 import DatasetFile
        from src.common.audio_loader import AudioSignal

        def run(snr, seed):
            rng = np.random.default_rng(seed)
            hits3 = hits2 = total = 0
            seg_change = []
            for rec in ctx.test_records:
                x = rec.samples.astype(np.float64)
                if snr is not None:
                    clean = x[rec.segment.start_sample:rec.segment.end_sample]
                    p = np.mean(clean ** 2)
                    x = x + rng.standard_normal(x.size) * np.sqrt(p / 10 ** (snr / 10))
                audio = AudioSignal(samples=x.astype(np.float32), sample_rate=rec.sample_rate, original_channels=1)
                try:
                    r = _prepare_record(DatasetFile(rec.speaker_id, rec.path, rec.true_label), "test", cfg, audio)
                except ValueError:
                    total += 1
                    continue
                seg_change.append((r.segment.end_sample - r.segment.start_sample) / (rec.segment.end_sample - rec.segment.start_sample))
                seq = extract_mfcc_sequence(r.samples[r.segment.start_sample:r.segment.end_sample], r.sample_rate,
                                            cfg.frame_length, cfg.frame_shift, ctx.n_mfcc)
                hits3 += predict_max_likelihood(seq, ctx.models, LABELS)[0] == rec.true_label
                feat = extract_mfcc_frames(r.stable_samples, r.sample_rate, cfg.frame_length, cfg.frame_shift, 13).mean(0)
                hits2 += predict_nearest_centroid(feat, centers_by_vowel, LABELS)[0] == rec.true_label
                total += 1
            return {"snr_db": "sạch" if snr is None else snr, "seed": seed, "bt3_hmm": 100 * hits3 / total,
                    "bt2_kmeans_k4": 100 * hits2 / total, "segment_length_ratio": float(np.mean(seg_change))}

        rows = self.par(delayed(run)(snr, seed) for snr in snrs for seed in (seeds if snr is not None else (0,)))
        write_csv(self.tab / "E6_nhieu_trang.csv", rows)
        labels = ["sạch" if s is None else f"{s} dB" for s in snrs]
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
        for key, name, c in (("bt3_hmm", f"BT3 HMM {ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix}", "#2a9d8f"), ("bt2_kmeans_k4", "BT2 K-means K=4", "#8ecae6")):
            m = [np.mean([r[key] for r in rows if r["snr_db"] == (s if s is not None else "sạch")]) for s in snrs]
            sd = [np.std([r[key] for r in rows if r["snr_db"] == (s if s is not None else "sạch")]) for s in snrs]
            axes[0].errorbar(range(len(snrs)), m, yerr=sd, fmt="o-", capsize=4, color=c, linewidth=2, label=name)
        axes[0].set_xticks(range(len(snrs)))
        axes[0].set_xticklabels(labels)
        axes[0].set(xlabel="SNR của nhiễu trắng thêm vào file test", ylabel="Độ chính xác (%)", ylim=(0, 102),
                    title="(a) Độ chính xác khi tập test bị nhiễu (mô hình vẫn huấn luyện trên dữ liệu sạch)")
        axes[0].axhline(20, color="#999", linestyle=":")
        axes[0].text(len(snrs) - 1, 22, "đoán ngẫu nhiên 20%", ha="right", fontsize=8)
        axes[0].legend()
        ratio = [np.mean([r["segment_length_ratio"] for r in rows if r["snr_db"] == (s if s is not None else "sạch")]) for s in snrs]
        axes[1].bar(labels, ratio, color="#e9c46a")
        axes[1].axhline(1, color="k", linewidth=0.8)
        axes[1].set(ylabel="Độ dài vùng nguyên âm / độ dài khi sạch",
                    title="(b) Ngưỡng STE tuyệt đối của BT1: nhiễu làm vùng 'nguyên âm' kéo dài sang khoảng lặng")
        fig.suptitle("E6 – Khả năng chống nhiễu (thử nghiệm thêm, ngoài yêu cầu đề): HMM vs K-means khi thêm nhiễu trắng Gauss")
        fig.tight_layout()
        self.save(fig, "E6_chong_nhieu_SNR.png")
        self.summary.append({"thi_nghiem": "E6 nhiễu trắng", "ket_qua": "; ".join(
            f"{lab}: BT3 {np.mean([r['bt3_hmm'] for r in rows if r['snr_db'] == (s if s is not None else 'sạch')]):.1f}% / "
            f"BT2 {np.mean([r['bt2_kmeans_k4'] for r in rows if r['snr_db'] == (s if s is not None else 'sạch')]):.1f}%"
            for s, lab in zip(snrs, labels))})

    # -------------------------------------------------------------- E7
    def e7_em_iterations(self, iters=(0, 1, 2, 3, 5, 10, 20, 100)):
        ctx = self.ctx
        seqs = ctx.sequences("train")
        test_seqs = ctx.sequences("test")

        def models_for(idx, n_iter):
            grouped = _group(seqs, self.labels, idx)
            out = {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for v in LABELS:
                    m = init_vowel_hmm(grouped[v], ctx.n_states, ctx.n_mix, n_iter=max(1, n_iter), tol=-np.inf)
                    if n_iter > 0:
                        m.fit(np.vstack(grouped[v]), [len(s) for s in grouped[v]])
                    out[v] = m
            return out

        def run(n_iter):
            cv = [_accuracy(models_for(tr, n_iter), seqs, self.labels, va) for tr, va in self.folds]
            full = models_for(range(len(seqs)), n_iter)
            return {"em_iterations": n_iter, "cv_mean": float(np.mean(cv)),
                    "test_reference": _accuracy(full, test_seqs, self.test_labels, range(len(test_seqs)))}

        rows = self.par(delayed(run)(n) for n in iters)
        write_csv(self.tab / "E7_so_vong_EM.csv", rows)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        x = range(len(iters))
        ax.plot(x, [r["cv_mean"] for r in rows], "o-", color="#264653", linewidth=2, label="CV trên tập train")
        ax.plot(x, [r["test_reference"] for r in rows], "s--", color="#2a9d8f", label="Test (tham khảo)")
        for k, r in enumerate(rows):
            ax.text(k, r["cv_mean"] - 0.45, f"{r['cv_mean']:.1f}", ha="center", va="top", fontsize=8.5)
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(i) for i in iters])
        ax.set(xlabel="Số vòng lặp EM (0 = chỉ khởi tạo chia đều, chưa huấn luyện)", ylabel="Độ chính xác (%)",
               title=f"E7 – Ảnh hưởng của số vòng Baum–Welch (HMM {ctx.n_mfcc}/{ctx.n_states}/{ctx.n_mix})")
        ax.grid(alpha=0.3)
        ax.legend()
        self.save(fig, "E7_so_vong_lap_EM.png")
        self.summary.append({"thi_nghiem": "E7 số vòng EM", "ket_qua": ", ".join(f"{r['em_iterations']} vòng: CV {r['cv_mean']:.1f}%" for r in rows)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Bài 3 – thí nghiệm phụ E1–E7")
    parser.add_argument("--only", nargs="*", default=["E1", "E2", "E3", "E4", "E5", "E6", "E7"])
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    ctx = load_context(Path(__file__).resolve().parents[1])
    exp = Exp(ctx, args.jobs)
    steps = {"E1": exp.e1_region, "E2": exp.e2_covariance, "E3": exp.e3_topology, "E4": exp.e4_stability,
             "E5": exp.e5_learning_curve, "E6": exp.e6_noise, "E7": exp.e7_em_iterations}
    for key in args.only:
        logging.info("%s", key)
        steps[key]()
    write_csv(exp.tab / f"tom_tat_{'_'.join(args.only)}.csv", exp.summary)
    for row in exp.summary:
        logging.info("%s: %s", row["thi_nghiem"], row["ket_qua"])


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()

"""Analysis of a frozen GMM-HMM bank using its own training frames."""
from pathlib import Path

from matplotlib.patches import Ellipse
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .dataset import CLASSES, load_manifest
from .io import write_csv, write_json
from .persistence import load_bundle, read_json
from .robust_features import robust_cache
from .visualization import figure, save


def plot_em(histories, labels, model_id, path):
    fig = figure((16, 13))
    axes = fig.subplots(9, 6).ravel()
    for index, (key, history) in enumerate(histories.items()):
        axis = axes[index]
        values = history["history"]
        iteration = np.arange(1, len(values) + 1)
        axis.plot(iteration, values, color="#006b70", lw=1)
        axis.scatter([iteration[-1]], [values[-1]], s=8,
                     color="#994716" if history["stop"] != "tolerance" else "#006b70")
        axis.set_title(f"{key[2:]} {labels[key]}", fontsize=8)
        axis.tick_params(labelsize=6)
        axis.grid(alpha=.22)
    for axis in axes[len(histories):]:
        axis.set_visible(False)
    fig.suptitle(f"Log-likelihood theo vòng EM · {model_id} · train")
    fig.supxlabel("Vòng lặp")
    fig.supylabel("Log-likelihood")
    save(fig, path)


def plot_words(projected, records, labels, variance, model_id, path):
    fig = figure((12, 7))
    axis = fig.subplots()
    groups = np.array([sample.class_id for sample in records])
    colors = ["#006b70", "#944f16", "#4354a0", "#8c3477", "#284568", "#338260"]
    selected = ("VC001", "VC015", "VC026", "VC034", "VC042", "VC052")
    background = ~np.isin(groups, selected)
    axis.scatter(*projected[background].T, s=12, color="#9babb6", alpha=.27, label="46 lớp khác")
    for key, color in zip(selected, colors):
        points = projected[groups == key]
        axis.scatter(*points.T, label=f"{key} · {labels[key]}", s=29,
                     color=color, alpha=.87, edgecolors="white", linewidth=.35)
    axis.set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})",
             title=f"PCA trên đặc trưng trung bình mỗi bản ghi · {model_id} · train")
    axis.grid(alpha=.17)
    axis.legend(ncols=2, loc="best", fontsize=8)
    save(fig, path)


def project_covariance(components, variance):
    return (components * variance) @ components.T


def plot_states(model, key, label, model_id, pca, word_data, history, path):
    fig = figure((11, 7))
    axis = fig.add_subplot(2, 2, (1, 3))
    transition = fig.add_subplot(2, 2, 2)
    bar = fig.add_subplot(2, 2, 4)
    points = pca.transform(word_data)
    axis.scatter(*points[::2].T, s=6, color="#8d9eab", alpha=.22)
    colors = ["#007970", "#ae5c27", "#455abb", "#96376b", "#567623", "#674c99", "#814e4a"]
    for state, (means, variances) in enumerate(zip(model.means_, model.covars_)):
        color = colors[state % len(colors)]
        for mixture, (location, variance) in enumerate(zip(pca.transform(means), variances)):
            covariance = project_covariance(pca.components_, variance)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            major = eigenvectors[:, 1]
            angle = np.degrees(np.arctan2(major[1], major[0]))
            width, height = 4 * np.sqrt(np.maximum(eigenvalues[::-1], 0))
            axis.add_patch(Ellipse(location, width, height, angle=angle, color=color,
                                   linewidth=1.15, fill=False, alpha=.78))
            axis.scatter(*location, s=22 * model.weights_[state, mixture] + 9, color=color,
                         label=f"State {state}" if mixture == 0 else None)
    axis.autoscale_view()
    axis.set(title="GMM chiếu trên PCA của khung train",
             xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
             ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    axis.grid(alpha=.17)
    axis.legend(fontsize=8, ncols=2, loc="best")
    states = np.arange(model.n_components)
    transition.imshow(model.transmat_, cmap="Blues", vmin=0, vmax=1)
    transition.set(title="Xác suất chuyển trạng thái", xlabel="Đến", ylabel="Từ",
                   xticks=states, yticks=states)
    for i, j in np.argwhere(model.transmat_):
        val = model.transmat_[i, j]
        transition.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if val > .55 else "#183954")
    bar.bar(states, history["state_frames"], color=[colors[state % len(colors)] for state in states])
    bar.set(title="Số khung kỳ vọng theo posterior EM", xlabel="State", ylabel="Khung",
            xticks=states)
    fig.suptitle(f"{key} · {label} · {model_id} · ellipse 2σ")
    save(fig, path)


def analyze(bundle, root, output, cache):
    models, scaler, labels, config, meta = load_bundle(bundle)
    if meta["purpose"] != "final":
        raise ValueError("Model analysis expects the frozen final bundle")
    records = load_manifest(root, labels)
    if (len(records) != meta["train_count"] or any(r.status != "ok" for r in records)
            or sorted(r.sha256 for r in records) != meta["train_sha256"]):
        raise ValueError("PCA requires the same WAV files used by this bundle")
    output.mkdir(parents=True, exist_ok=False)
    scaled = [scaler.transform(robust_cache(Path(root) / sample.relative_path, config, cache,
                                           sample.sha256)) for sample in records]
    frames = np.vstack(scaled)
    word_means = np.vstack([data.mean(axis=0) for data in scaled])
    with threadpool_limits(1):
        frame_pca = PCA(n_components=2, svd_solver="full").fit(frames)
        word_pca = PCA(n_components=2, svd_solver="full").fit(word_means)
        points = word_pca.transform(word_means)
    histories = read_json(Path(bundle) / "em.json")
    plot_em(histories, labels, meta["model_id"], output / "em_convergence.png")
    plot_words(points, records, labels, word_pca.explained_variance_ratio_, meta["model_id"],
               output / "pca_words.png")
    write_csv(output / "pca_words.csv", ("sample_id", "speaker_id", "class_id", "label", "pc1", "pc2"),
              (dict(sample_id=r.sample_id, speaker_id=r.speaker_id, class_id=r.class_id,
                    label=r.label, pc1=x, pc2=y) for r, (x, y) in zip(records, points)))
    groups = {key: [] for key in CLASSES}
    for sample, sequence in zip(records, scaled):
        groups[sample.class_id].append(sequence)
    state_rows = []
    for key, model in models.items():
        history = histories[key]
        plot_states(model, key, labels[key], meta["model_id"], frame_pca,
                    np.vstack(groups[key]), history, output / "states" / f"{key}.png")
        for state in range(model.n_components):
            for index, weight in enumerate(model.weights_[state]):
                ellipse = project_covariance(frame_pca.components_, model.covars_[state, index])
                center = frame_pca.transform(model.means_[state, index, None])[0]
                state_rows.append(dict(
                    class_id=key, label=labels[key], state=state, mixture=index,
                    weight=weight, occupancy_frames=history["state_frames"][state],
                    pc1=center[0], pc2=center[1], projected_var_pc1=ellipse[0, 0],
                    projected_cov_pc1_pc2=ellipse[0, 1], projected_var_pc2=ellipse[1, 1],
                ))
    write_csv(output / "state_mixtures.csv", state_rows[0], state_rows)
    result = {
        "model_id": meta["model_id"], "classes": len(models), "train_utterances": len(records),
        "train_frames": len(frames), "split": "train", "state_images": len(models),
        "pca_word_explained_variance": word_pca.explained_variance_ratio_.tolist(),
        "pca_frame_explained_variance": frame_pca.explained_variance_ratio_.tolist(),
    }
    write_json(output / "analysis.json", result)
    return result

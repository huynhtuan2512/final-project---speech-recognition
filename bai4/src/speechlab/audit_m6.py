"""Generate reproducible audit evidence without updating the M0–M5 artifacts."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .dataset import CLASSES, audit, load_labels
from .evaluation import count_matrix, recognize
from .features import extract_features
from .io import read_config, read_csv, write_csv, write_json, digest
from .model import decode
from .paths import MODEL_DIR
from .persistence import load_bundle, read_json
from .visualization import figure, plot_confusion, plot_features, plot_viterbi, save


def main():
    cfg = read_config("configs/bt4.yaml")
    out = Path("results/bt4-audit")
    out.mkdir(exist_ok=False)
    records, _ = audit(cfg["data_root"], load_labels(cfg["labels"]), out)
    run = Path("results/bt4-rehearsal-final")
    grid = Path("results/bt4-validation")
    held = {r["sample_id"]: r for r in read_csv(run / "predictions.csv")}
    scores = defaultdict(list)
    for row in read_csv(run / "scores.csv"):
        scores[row["sample_id"]].append((row["class_id"], float(row["log_likelihood"])))
    models, scaler, labels, frozen, meta = load_bundle(MODEL_DIR / "bt4-rehearsal")
    final, _, _, _, final_meta = load_bundle(MODEL_DIR / "bt4-final")
    history = read_json(MODEL_DIR / "bt4-final/em.json")
    assert len(final) == 52 and set(final_meta["train_sha256"]) == {r.sha256 for r in records}
    validation = [r for r in records if r.speaker_id in "ABCD"]
    assert not ({r.sha256 for r in validation} & set(meta["train_sha256"]))
    assert set(meta["train_speakers"]).isdisjoint("ABCD")
    assert {r.sha256 for r in records if r.speaker_id not in "ABCD"} == set(meta["train_sha256"])
    rows, errors, timings = [], [], []
    for sample in validation:
        key = sample.relative_path.removeprefix("train/")
        wav = cfg["data_root"] / sample.relative_path
        start = perf_counter()
        audio, features, ranked = recognize(wav, models, scaler, frozen)
        timings.append(perf_counter() - start)
        assert ranked == scores[key] and len(ranked) == 52
        predicted = ranked[0][0]
        assert held[key]["pred_id"] == predicted
        score, states = decode(features, models[predicted])
        rows.append((sample.speaker_id, sample.class_id, int(predicted == sample.class_id)))
        if predicted == sample.class_id:
            continue
        row = dict(sample_id=key, true_id=sample.class_id, true_label=sample.label,
                   pred_id=predicted, pred_label=labels[predicted],
                   margin=ranked[0][1]-ranked[1][1],
                   true_log_likelihood=dict(ranked)[sample.class_id],
                   speech_start_s=audio.start/audio.sample_rate,
                   speech_stop_s=audio.stop/audio.sample_rate)
        for index, (class_id, value) in enumerate(ranked[:5], 1):
            row.update({f"top{index}_id": class_id, f"top{index}_label": labels[class_id],
                        f"top{index}_log_likelihood": value})
        errors.append(row)
        name = wav.stem
        raw = extract_features(audio, frozen)
        plot_features(audio, raw, frozen, out / "errors" / f"{name}-features.png",
                      f"{name} · {sample.label} → {labels[predicted]} · validation")
        time = audio.start / audio.sample_rate + (.0125 + np.arange(len(states)) * .01)
        plot_viterbi(audio, time, states, score, models[predicted].n_components,
                     f"{name} · {sample.label} → {labels[predicted]} · validation",
                     out / "errors" / f"{name}-viterbi.png")
    assert len(errors) == 11
    write_csv(out / "errors.csv", errors[0], errors)
    for index, field in enumerate(("speaker_id", "class_id")):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[index]].append(row[-1])
        write_csv(out / f"accuracy-{field}.csv", (field, "label", "correct", "total", "accuracy_pct"),
                  ({field: key, "label": labels.get(key, key), "correct": sum(values),
                    "total": len(values), "accuracy_pct": 100 * np.mean(values)}
                   for key, values in sorted(grouped.items())))
    pairs = Counter((e["true_label"], e["pred_label"]) for e in errors)
    data = [dict(true_label=a, pred_label=b, count=count)
            for (a,b), count in sorted(pairs.items(), key=lambda item: (-item[1], item[0]))]
    write_csv(out / "confusions.csv", data[0], data)
    chart = figure((9,5))
    ax = chart.subplots()
    ax.barh([f"{a} → {b}" for a,b in pairs], list(pairs.values()), color="#006b70")
    ax.set(xlabel="Số bản ghi", title="Cặp nhầm lẫn · baseline validation A–D", xticks=[0,1])
    save(chart, out / "confusions.png")
    grid_rows = read_csv(grid / "experiments.csv")
    write_csv(out / "baseline-grid.csv", grid_rows[0], grid_rows)
    heatmap(grid_rows, out / "baseline-grid.png", "Validation A–D", "accuracy")
    write_json(out / "verification.json", {
        "validation_count": len(validation), "errors": len(errors),
        "inference_seconds": sum(timings), "median_ms": 1000 * float(np.median(timings)),
        "p95_ms": 1000 * float(np.percentile(timings, 95)),
        "final_em_stop": dict(Counter(h["stop"] for h in history.values())),
        "final_manifest_sha256": digest(MODEL_DIR / "bt4-final/manifest.json"),
        "rehearsal_manifest_sha256": digest(MODEL_DIR / "bt4-rehearsal/manifest.json"),
    })


def heatmap(rows, path, title, metric):
    value = np.full((5,3), np.nan)
    for row in rows:
        if row[metric]:
            value[int(row["n_states"])-3, int(row["n_mixes"])-1] = float(row[metric])
    fig = figure((7,6))
    ax = fig.subplots()
    minimum = min(80, float(np.nanmin(value))) if np.isfinite(value).any() else 0
    img = ax.imshow(value, cmap="YlGnBu", vmin=minimum, vmax=100)
    for (i,j), accuracy in np.ndenumerate(value):
        ax.text(j,i,f"{accuracy:.2f}" if np.isfinite(accuracy) else "—",
                ha="center", va="center",
                color="white" if accuracy > (minimum + 100)/2 else "#173747")
    ax.set(xticks=range(3), xticklabels=range(1,4), yticks=range(5), yticklabels=range(3,8),
           xlabel="Mixtures mỗi state", ylabel="Số state", title=title)
    fig.colorbar(img, ax=ax, label="Accuracy (%)")
    save(fig, path)


def cross_validation_report():
    run = Path("results/bt4-m6-cv")
    out = Path("results/bt4-audit")
    rows = read_csv(run / "experiments.csv")
    ranking = read_csv(run / "summary.csv")
    winner = read_json(run / "selection.json")
    oof = read_csv(run / "predictions.csv")
    assert len(rows) == 75 and len(ranking) == 15
    assert len(oof) == len({row["sample_id"] for row in oof}) == 1040
    for file, values in (("cv-folds.csv", rows), ("cv-summary.csv", ranking), ("cv-oof.csv", oof)):
        write_csv(out / file, values[0], values)
    matrix = count_matrix([{**row, "status": "ok"} for row in oof])
    assert matrix.sum() == 1040
    labels = load_labels(read_config("configs/bt4.yaml")["labels"])
    plot_confusion(matrix, CLASSES, labels, f"{winner['config_id']} · validation out-of-fold",
                   out / "cv-confusion.png")
    write_csv(out / "cv-confusion.csv", ("true_id", *CLASSES),
              (dict(true_id=key, **dict(zip(CLASSES, row)))
               for key, row in zip(CLASSES, matrix.tolist())))
    speakers = defaultdict(list)
    for row in oof:
        speakers[row["speaker_id"]].append(int(row["correct"]))
    write_csv(out / "cv-speakers.csv", ("speaker_id", "correct", "total", "accuracy_pct"),
              (dict(speaker_id=key, correct=sum(values), total=len(values),
                    accuracy_pct=100*np.mean(values)) for key, values in sorted(speakers.items())))
    heatmap(ranking, out / "cv-grid.png", "Cross-validation 5-fold theo người nói", "mean_accuracy")
    exceptions = []
    for path in sorted((run / "folds").glob("*.json")):
        fold = read_json(path)
        for key, h in fold["em"].items():
            if h.get("stop") != "tolerance" or h.get("failed_attempts"):
                exceptions.append(dict(task=path.stem, class_id=key, stop=h.get("stop", "failed"),
                                       attempts=h.get("failed_attempts", [])))
    write_json(out / "cv-verification.json", {
        "winner": winner, "correct": sum(int(row["correct"]) for row in oof),
        "total": len(oof), "fit_task_seconds_sum": sum(float(row["seconds"]) for row in rows),
        "failed_folds": [row for row in rows if row["status"] != "ok"],
        "em_exceptions": exceptions,
    })


if __name__ == "__main__":
    if sys.argv[1:] == ["--cv"]:
        cross_validation_report()
    else:
        main()

"""Offline evaluation using only frozen features, scaler, and model parameters."""
from dataclasses import asdict
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from .dataset import CLASSES, Sample, load_manifest
from .io import write_csv, write_json
from .model import decode, ranked_scores
from .persistence import load_bundle
from .robust_features import transform_recording
from .visualization import plot_confusion, plot_viterbi

PREDICTION_FIELDS = (
    "sample_id", "path", "speaker_id", "true_id", "pred_id", "true_label", "pred_label",
    "correct", "n_frames", "score", "score_per_frame", "status", "error",
)
SCORE_FIELDS = ("sample_id", "class_id", "log_likelihood")


def recognize(path, models, scaler, config):
    audio, features = transform_recording(path, config)
    sequence = scaler.transform(features)
    return audio, sequence, ranked_scores(sequence, models)


def predict_file(path, bundle, top):
    models, scaler, labels, config, meta = load_bundle(bundle)
    _, sequence, ranked = recognize(path, models, scaler, config)
    return {
        "model_id": meta["model_id"], "n_frames": len(sequence),
        "prediction": labels[ranked[0][0]],
        "scores": [{"class_id": key, "label": labels[key], "log_likelihood": score}
                   for key, score in ranked[:top]],
    }


def count_matrix(predictions):
    order = {class_id: index for index, class_id in enumerate(CLASSES)}
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for row in predictions:
        if row["status"] == "ok" and row["true_id"]:
            matrix[order[row["true_id"]], order[row["pred_id"]]] += 1
    return matrix


def matrix_summary(matrix, labels):
    diagonal = np.diag(matrix)
    wrong = matrix.copy()
    np.fill_diagonal(wrong, 0)
    maximum = int(diagonal.max())
    correct = [{"class_id": CLASSES[i], "label": labels[CLASSES[i]], "count": maximum}
               for i in np.flatnonzero(diagonal == maximum)] if maximum else []
    confused = sorted(((int(wrong[i, j]), i, j) for i, j in np.argwhere(wrong)),
                      key=lambda x: (-x[0], x[1], x[2]))
    return {"most_correct": correct, "top_confusions": [
        {"true_id": CLASSES[i], "true_label": labels[CLASSES[i]], "pred_id": CLASSES[j],
         "pred_label": labels[CLASSES[j]], "count": count} for count, i, j in confused[:10]
    ]}


def viterbi_examples(root, output, valid, models, scaler, labels, config, traces, caption):
    seed = config["visualization"]["random_seed"]
    count = min(config["visualization"]["viterbi_samples"], len(valid))
    selected = random.Random(seed).sample(valid, count)
    events = []
    for row in selected:
        trace = dict(sample_id=row["sample_id"], status="ok", error="")
        try:
            audio, sequence, _ = recognize(root / row["path"], models, scaler, config)
            predicted = row["pred_id"]
            score, path = decode(sequence, models[predicted])
            pre = config["preprocessing"]
            frame_time = (np.arange(len(path)) * pre["hop_ms"] + pre["frame_ms"] / 2) / 1000
            frame_time += audio.start / audio.sample_rate
            fields = ("sample_id", "frame", "time_sec", "state", "true_id", "pred_id", "path_score")
            filename = f"sample-{len(events) + 1:02d}"
            write_csv(output / "viterbi" / f"{filename}.csv", fields,
                      (dict(sample_id=row["sample_id"], frame=i, time_sec=t, state=int(s),
                            true_id=row["true_id"], pred_id=predicted, path_score=score)
                       for i, (t, s) in enumerate(zip(frame_time, path))))
            true = row["true_label"] or "Không có nhãn"
            title = f"{Path(row['path']).name} · {true} → {labels[predicted]} · {caption}"
            plot_viterbi(audio, frame_time, path, score, models[predicted].n_components, title,
                         output / "figures" / f"viterbi-{filename}.png")
            trace.update(n_frames=len(path), path_score=score, csv=f"viterbi/{filename}.csv")
        except (ValueError, RuntimeError, OSError) as exc:
            trace.update(status="error", error=str(exc))
        events.append(trace)
    traces.update(seed=seed, requested=config["visualization"]["viterbi_samples"], selected=events,
                  valid_samples=len(valid))


def evaluate(bundle, root, output, *, split, explicit=None, unlabelled=False):
    started = perf_counter()
    models, scaler, labels, config, meta = load_bundle(bundle)
    root = Path(root).resolve()
    if split == "official" and meta["purpose"] != "final":
        raise ValueError("Official evaluation requires a frozen final bundle")
    if split == "validation" and meta["purpose"] != "validation_rehearsal":
        raise ValueError("Validation evaluation requires a held-out rehearsal bundle")
    if unlabelled and explicit:
        raise ValueError("Choose explicit labels or unlabelled evaluation")
    output.mkdir(parents=True, exist_ok=False)
    records = load_manifest(root, labels, split=split, explicit=explicit, unlabelled=unlabelled)
    write_csv(output / "manifest.csv", Sample.__dataclass_fields__, map(asdict, records))
    if not records:
        raise ValueError(f"No WAV files in {root}")
    train_hashes = set(meta["train_sha256"])
    train_speakers = set(meta["train_speakers"])
    shared_codes = sorted({s.speaker_id for s in records} & train_speakers)
    predictions, scores = [], []
    inference_times = []
    for sample in records:
        row = dict(
            sample_id=sample.sample_id, path=sample.relative_path, speaker_id=sample.speaker_id,
            true_id=sample.class_id, true_label=sample.label,
            pred_id="", pred_label="", n_frames=0, score=None, score_per_frame=None,
            correct=None, status=sample.status, error=sample.error,
        )
        if sample.sha256 in train_hashes:
            row.update(status="error", error="Recording hash already used for training")
        elif split == "validation" and sample.speaker_id not in meta["validation_speakers"]:
            row.update(status="error", error="Speaker is outside the rehearsal holdout")
        if row["status"] == "ok":
            inference_start = perf_counter()
            try:
                _, sequence, ranked = recognize(root / sample.relative_path, models, scaler, config)
                pred, log_likelihood = ranked[0]
                row.update(pred_id=pred, pred_label=labels[pred], n_frames=len(sequence),
                           score=log_likelihood, score_per_frame=log_likelihood / len(sequence),
                           correct=None if unlabelled else int(pred == sample.class_id))
                scores.extend(dict(sample_id=sample.sample_id, class_id=key, log_likelihood=score)
                              for key, score in ranked)
            except (ValueError, RuntimeError, OSError) as exc:
                row.update(status="error", error=str(exc))
            finally:
                inference_times.append(perf_counter() - inference_start)
        predictions.append(row)
    write_csv(output / "predictions.csv", PREDICTION_FIELDS, predictions)
    write_csv(output / "scores.csv", SCORE_FIELDS, scores)
    valid = [row for row in predictions if row["status"] == "ok"]
    count = len(records)
    failures = count - len(valid)
    matrix = count_matrix(predictions)
    scored = int(matrix.sum())
    correct = int(np.trace(matrix)) if not unlabelled else None
    if not unlabelled and scored != len(valid):
        raise ValueError("Confusion matrix and labelled predictions disagree")
    if len(scores) != len(valid) * len(CLASSES):
        raise ValueError("Expected 52 scores for each successful prediction")
    caption = f"{split} · {meta['model_id']}"
    if not unlabelled:
        write_csv(output / "matrix_counts.csv", ("true_id", *CLASSES),
                  ({"true_id": key, **dict(zip(CLASSES, rows))}
                   for key, rows in zip(CLASSES, matrix.tolist())))
        plot_confusion(matrix, CLASSES, labels, caption, output / "confusion_matrix.png")
        write_json(output / "matrix_summary.json", matrix_summary(matrix, labels))
    traces = {}
    viterbi_examples(root, output, valid, models, scaler, labels, config, traces, caption)
    write_json(output / "viterbi.json", traces)
    metrics = {
        "dataset": root.name, "split": split, "model_id": meta["model_id"],
        "total": count, "predicted": len(valid), "scored": scored, "correct": correct,
        "accuracy": 100 * correct / count if not unlabelled and not failures else None,
        "failed": failures, "viterbi_examples": sum(t["status"] == "ok" for t in traces["selected"]),
        "inference_seconds": sum(inference_times),
        "inference_median_ms": 1000 * float(np.median(inference_times)) if inference_times else None,
        "elapsed_seconds": perf_counter() - started,
        "viterbi_failed": sum(t["status"] != "ok" for t in traces["selected"]),
        "shared_speaker_codes": shared_codes,
        "warnings": (["Speaker codes overlap training; verify identities independently."]
                     if shared_codes else []),
    }
    write_json(output / "metrics.json", metrics)
    if failures or metrics["viterbi_failed"]:
        raise ValueError(f"Evaluation reported failures. See {output / 'metrics.json'}")
    return metrics

"""Speaker-disjoint model selection and frozen retraining."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import product
import hashlib
import json
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

from .dataset import CLASSES, SPEAKERS, Sample, audit, load_labels
from .io import digest, write_csv, write_json
from .model import ranked_scores
from .persistence import clean_config, read_json, save_bundle
from .training import load_sequences, train_bank


def split_by_speaker(records, held_speakers):
    held = set(held_speakers)
    expected = set(SPEAKERS)
    if len(held) != 4 or not held <= expected:
        raise ValueError("Expected four distinct validation speakers from A–T")
    train = [sample for sample in records if sample.speaker_id not in held]
    val = [sample for sample in records if sample.speaker_id in held]
    if len(train) != 832 or len(val) != 208:
        raise ValueError("Expected 832 train and 208 validation recordings")
    if {s.speaker_id for s in train} & {s.speaker_id for s in val}:
        raise ValueError("A speaker appears in both partitions")
    if {s.sha256 for s in train} & {s.sha256 for s in val}:
        raise ValueError("A WAV hash appears in both partitions")
    return train, val


def corpus_hash(records):
    items = [(s.relative_path, s.sha256, s.speaker_id, s.class_id, s.label) for s in records]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()


def snapshot(config, records):
    code_root = Path(__file__).parent
    modules = ("audio", "dataset", "preprocessing", "features", "model", "training", "experiments")
    return {
        "config": clean_config(config), "dataset_sha256": corpus_hash(records),
        "code_sha256": {name: digest(code_root / f"{name}.py") for name in modules},
    }


def run_fold(args):
    config, cache, states, mixtures, fold, train, val = args
    start = perf_counter()
    row = {
        "config_id": f"S{states}M{mixtures}", "fold": fold, "n_mfcc": 39,
        "n_states": states, "n_mixes": mixtures, "feature_mode": config["features"]["mode"],
        "seed": config["seed"], "n_train": len(train), "n_val": len(val), "correct": 0,
        "accuracy": None, "models_ok": 0, "warning_models": 0, "max_iter_models": 0,
        "status": "failed", "seconds": 0, "error": "",
    }
    histories = {}
    predictions = []
    try:
        raw = load_sequences(train + val, config["data_root"], config, cache)
        models, scaler, histories = train_bank(train, raw, config, states, mixtures)
        row["models_ok"] = len(models)
        row["warning_models"] = sum(bool(h.get("warnings")) for h in histories.values())
        row["max_iter_models"] = sum(h.get("stop") == "max_iter" for h in histories.values())
        if tuple(models) != CLASSES:
            failures = [class_id for class_id in CLASSES if class_id not in models]
            raise ValueError(f"Word models failed: {', '.join(failures)}")
        for sample in val:
            sequence = scaler.transform(raw[sample.sample_id])
            top, score = ranked_scores(sequence, models)[0]
            predictions.append({
                "fold": fold, "sample_id": sample.sample_id, "path": sample.relative_path,
                "speaker_id": sample.speaker_id, "true_id": sample.class_id, "pred_id": top,
                "true_label": sample.label, "correct": int(top == sample.class_id),
                "n_frames": len(sequence), "score": score, "score_per_frame": score / len(sequence),
            })
        row["correct"] = sum(p["correct"] for p in predictions)
        row["accuracy"] = 100 * row["correct"] / len(val)
        row["status"] = "ok"
    except (ValueError, RuntimeError, OSError) as exc:
        row["error"] = str(exc)
    row["seconds"] = perf_counter() - start
    return {"metrics": row, "em": histories, "predictions": predictions}


def parameter_count(states, mixtures):
    return states * (mixtures * 78 + mixtures - 1) + states - 1


def summarize(rows, expected_folds):
    groups = {}
    for row in rows:
        groups.setdefault(row["config_id"], []).append(row)
    summary = []
    for key, group in groups.items():
        ok = [row for row in group if row["status"] == "ok"]
        accuracies = [row["accuracy"] for row in ok]
        states, mixtures = group[0]["n_states"], group[0]["n_mixes"]
        complete = len(ok) == expected_folds
        summary.append({
            "config_id": key, "n_states": states, "n_mixes": mixtures,
            "valid_folds": len(ok), "expected_folds": expected_folds,
            "mean_accuracy": mean(accuracies) if complete else None,
            "std_accuracy": pstdev(accuracies) if complete else None,
            "pooled_accuracy": (100 * sum(row["correct"] for row in ok)
                                / sum(row["n_val"] for row in ok)) if complete else None,
            "parameters": parameter_count(states, mixtures), "rank": None,
        })
    summary.sort(key=lambda row: (
        row["mean_accuracy"] is None, -(row["mean_accuracy"] or 0),
        row["std_accuracy"] or 0, row["parameters"], row["n_states"], row["n_mixes"],
    ))
    for index, row in enumerate(summary, 1):
        if row["mean_accuracy"] is not None:
            row["rank"] = index
    return summary


def fresh_tasks(tasks, workers):
    if workers == 1:
        for key, args in tasks.items():
            yield key, run_fold(args)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(run_fold, args): key for key, args in tasks.items()}
        for future in as_completed(pending):
            yield pending[future], future.result()


def search(config, output, cache, protocol, *, resume=False, workers=None):
    output.mkdir(parents=True, exist_ok=resume)
    (output / "folds").mkdir(exist_ok=True)
    if resume and not (output / "protocol.json").is_file():
        raise ValueError(f"No saved protocol in {output}")
    labels = load_labels(config["labels"])
    audit_dir = output if not resume else output / "resume-audit"
    records, _ = audit(config["data_root"], labels, audit_dir, sample_rate=config["sample_rate"])
    folds = config["cv"]["folds"]
    if protocol == "holdout":
        folds = folds[:1]
    elif sorted(s for fold in folds for s in fold) != list(SPEAKERS):
        raise ValueError("Cross-validation must hold out each speaker exactly once")
    info = {**snapshot(config, records), "protocol": protocol, "folds": folds}
    protocol_path = output / "protocol.json"
    if resume:
        if read_json(protocol_path) != info:
            raise ValueError("Resume requires the same corpus, code, configuration, and protocol")
    else:
        write_json(protocol_path, info)
    assignments = [split_by_speaker(records, fold) for fold in folds]
    if not resume:
        write_csv(output / "splits.csv", ("fold", "sample_id", "speaker_id", "split"),
                  ({"fold": fold, "sample_id": sample.sample_id, "speaker_id": sample.speaker_id,
                    "split": split}
                   for fold, (train, val) in enumerate(assignments, 1)
                   for split, group in (("train", train), ("validation", val))
                   for sample in group))
    raw = load_sequences(records, config["data_root"], config, cache)
    del raw
    complete, tasks = {}, {}
    for states, mixtures in product(config["hmm"]["states"], config["hmm"]["mixtures"]):
        for fold, (train, val) in enumerate(assignments, 1):
            key = f"S{states}M{mixtures}-F{fold}"
            path = output / "folds" / f"{key}.json"
            if path.exists():
                complete[key] = read_json(path)
            else:
                tasks[key] = (config, cache, states, mixtures, fold, train, val)
    count = workers if workers is not None else config["cv"]["workers"]
    if count < 1:
        raise ValueError("Workers must be positive")
    for key, result in fresh_tasks(tasks, count):
        complete[key] = result
        write_json(output / "folds" / f"{key}.json", result)
        metrics = result["metrics"]
        print(f"{key}: {metrics['status']} | validation={metrics['accuracy']} "
              f"| {metrics['seconds']:.1f} s", flush=True)
    rows = [{**complete[key]["metrics"], "run_id": output.name} for key in sorted(complete)]
    write_csv(output / "experiments.csv", rows[0], rows)
    summary = summarize(rows, len(folds))
    write_csv(output / "summary.csv", summary[0], summary)
    winner = summary[0]
    if winner["rank"] is None:
        raise ValueError("No configuration passed all validation folds")
    write_json(output / "selection.json", winner)
    predictions = sorted(
        (row for result in complete.values()
         if result["metrics"]["config_id"] == winner["config_id"]
         for row in result["predictions"]),
        key=lambda row: (row["fold"], row["sample_id"]),
    )
    for row in predictions:
        row["pred_label"] = labels[row["pred_id"]]
    write_csv(output / "predictions.csv", predictions[0], predictions)
    return winner


def retrain(config, search_path, output, cache, *, rehearsal=False):
    from .io import read_csv

    if output.exists():
        raise FileExistsError(output)
    protocol = read_json(search_path / "protocol.json")
    selection = read_json(search_path / "selection.json")
    labels = load_labels(config["labels"])
    records = [Sample(**{**row, "sr": int(row["sr"]), "channels": int(row["channels"]),
                         "duration_sec": float(row["duration_sec"]),
                         "clipping_samples": int(row["clipping_samples"])})
               for row in read_csv(search_path / "manifest.csv")]
    root = config["data_root"]
    for sample in records:
        if digest(root / sample.relative_path) != sample.sha256:
            raise ValueError(f"Training WAV changed since validation: {sample.relative_path}")
    if any(protocol[key] != val for key, val in snapshot(config, records).items()):
        raise ValueError("Retrain requires the validated configuration, corpus and code")
    validation_speakers = protocol["folds"][0]
    if rehearsal:
        records, _ = split_by_speaker(records, validation_speakers)
    raw = load_sequences(records, root, config, cache)
    states, mixtures = selection["n_states"], selection["n_mixes"]
    models, scaler, histories = train_bank(records, raw, config, states, mixtures)
    if tuple(models) != CLASSES:
        failure_path = search_path / f"{output.name}-retrain-failure.json"
        if not failure_path.exists():
            write_json(failure_path, histories)
        raise ValueError(f"Retrain produced {len(models)}/52 models. See {failure_path}")
    metadata = {
        "states": states, "mixtures": mixtures, "validation_run": search_path.name,
        "purpose": "validation_rehearsal" if rehearsal else "final",
        "train_count": len(records), "train_speakers": sorted({s.speaker_id for s in records}),
        "train_sha256": sorted(s.sha256 for s in records),
        "train_manifest_sha256": corpus_hash(records),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation_speakers": validation_speakers if rehearsal else [],
    }
    save_bundle(output, models, scaler, histories, labels, config, metadata)
    return {key: metadata[key] for key in ("states", "mixtures", "train_count", "purpose")}

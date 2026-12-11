"""Speaker-wise M6.1 ablation, checkpointed search and optional retraining."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter

from .dataset import CLASSES, audit, load_labels
from .experiments import corpus_hash, snapshot, split_by_speaker, summarize
from .io import digest, read_config, write_csv, write_json
from .model import ranked_scores
from .paths import FEATURE_CACHE_DIR, MODEL_DIR
from .persistence import load_bundle, read_json, save_bundle
from .robust_features import pipeline_version, robust_cache
from .training import train_bank

OUTPUT = Path("results/bt4-optimization")
BASELINE = Path("results/bt4-m6-cv")
VARIANTS = {
    "E1": {"normalization": "cmn"},
    "E2": {"normalization": "cmvn"},
    "E3": {"adaptive": True},
    "E4": {"c0": True},
}


def configured(config, options):
    cfg = deepcopy(config)
    cfg["robustness"] = {k: v for k, v in options.items() if k != "c0"}
    if options.get("c0"):
        cfg["features"]["mode"] = "mfcc_c0"
    return cfg


def sequences(records, cfg):
    root = cfg["data_root"]
    return {r.sample_id: robust_cache(root / r.relative_path, cfg, FEATURE_CACHE_DIR, r.sha256)
            for r in records}


def run_task(args):
    cfg, train, held, ident, fold, states, mixtures = args
    start = perf_counter()
    metrics = dict(config_id=ident, fold=fold, n_states=states, n_mixes=mixtures,
                   n_train=len(train), n_val=len(held), correct=0, accuracy=None,
                   status="failed", models_ok=0, max_iter_models=0, seconds=0,
                   inference_ms=None, error="")
    histories = {}
    predictions = []
    try:
        raw = sequences(train + held, cfg)
        models, scaler, histories = train_bank(train, raw, cfg, states, mixtures)
        metrics["models_ok"] = len(models)
        metrics["max_iter_models"] = sum(h.get("stop") == "max_iter" for h in histories.values())
        if tuple(models) != CLASSES:
            raise ValueError(f"Only {len(models)} valid word models")
        elapsed = 0
        for record in held:
            begin = perf_counter()
            features = scaler.transform(raw[record.sample_id])
            predicted, score = ranked_scores(features, models)[0]
            elapsed += perf_counter() - begin
            predictions.append(dict(sample_id=record.sample_id, speaker_id=record.speaker_id,
                                    true_id=record.class_id, pred_id=predicted,
                                    correct=int(predicted == record.class_id), score=score))
        metrics["correct"] = sum(p["correct"] for p in predictions)
        metrics["accuracy"] = 100 * metrics["correct"] / len(held)
        metrics["inference_ms"] = 1000 * elapsed / len(held)
        metrics["status"] = "ok"
    except (ValueError, RuntimeError, OSError) as exc:
        metrics["error"] = str(exc)
    metrics["seconds"] = perf_counter() - start
    return {"metrics": metrics, "predictions": predictions, "em": histories}


def screen_or_search(folder, settings, cfg, splits, workers):
    folder.mkdir(parents=True, exist_ok=True)
    tasks, results = {}, {}
    for ident, options, states, mixtures in settings:
        tuned = configured(cfg, options)
        for fold, (train, held) in enumerate(splits, 1):
            key = f"{ident}-F{fold}"
            path = folder / f"{key}.json"
            if path.is_file():
                results[key] = read_json(path)
            else:
                tasks[key] = (tuned, train, held, ident, fold, states, mixtures)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(run_task, value): key for key, value in tasks.items()}
            for future in as_completed(pending):
                key = pending[future]
                results[key] = future.result()
                write_json(folder / f"{key}.json", results[key])
                print(key, results[key]["metrics"]["accuracy"], flush=True)
    return [results[k] for k in sorted(results)]


def baseline_rows(splits):
    rows = []
    for i, (_, held) in enumerate(splits, 1):
        item = read_json(BASELINE / "folds" / f"S6M1-F{i}.json")
        if {row["sample_id"] for row in item["predictions"]} != {r.sample_id for r in held}:
            raise ValueError("Baseline fold does not match")
        item["metrics"] = {**item["metrics"], "config_id": "E0"}
        rows.append(item)
    return rows


def emit(name, rows, folds):
    metrics = [row["metrics"] for row in rows]
    fields = list(dict.fromkeys(k for row in metrics for k in row))
    write_csv(OUTPUT / f"{name}-folds.csv", fields, metrics)
    ranked = summarize(metrics, folds)
    write_csv(OUTPUT / f"{name}_results.csv", ranked[0], ranked)
    return ranked


def combination(ranked):
    baseline = next(r["mean_accuracy"] for r in ranked if r["config_id"] == "E0")
    options = {}
    chosen = []
    for row in ranked:
        key = row["config_id"]
        if key not in VARIANTS or (row["mean_accuracy"] or 0) <= baseline:
            continue
        setting = VARIANTS[key]
        if any(k in options for k in setting):
            continue
        options.update(setting)
        chosen.append(key)
    return options, chosen


def save_new_bundle(name, cfg, records, winner, purpose, held=()):
    path = MODEL_DIR / name
    selection_path = OUTPUT / "selection.json"
    states, mixtures = winner["n_states"], winner["n_mixes"]
    if path.exists():
        _, _, _, _, meta = load_bundle(path)
        if meta.get("selection_sha256") != digest(selection_path):
            raise ValueError(f"Existing bundle {path} has different provenance")
        return
    models, scaler, history = train_bank(records, sequences(records, cfg), cfg, states, mixtures)
    write_json(OUTPUT / f"{name}-em.json", history)
    save_bundle(path, models, scaler, history, load_labels(cfg["labels"]), cfg, dict(
        states=states, mixtures=mixtures, purpose=purpose,
        train_count=len(records), train_speakers=sorted({r.speaker_id for r in records}),
        train_sha256=sorted(r.sha256 for r in records), train_manifest_sha256=corpus_hash(records),
        validation_speakers=list(held), validation_run=OUTPUT.name,
        selection_sha256=digest(selection_path), robustness_sha256=pipeline_version(),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    cfg = read_config("configs/bt4.yaml")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records, _ = audit(cfg["data_root"], load_labels(cfg["labels"]), OUTPUT)
    folds = cfg["cv"]["folds"]
    splits = [split_by_speaker(records, group) for group in folds]
    current = snapshot(cfg, records)
    if any(read_json(BASELINE / "protocol.json").get(k) != v for k, v in current.items()):
        raise ValueError("Corpus, baseline code or config differs")
    protocol = {**current, "pipeline_sha256": pipeline_version(), "runner_sha256": digest(__file__),
                "folds": folds, "variants": VARIANTS, "baseline": BASELINE.name}
    protocol_path = OUTPUT / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Optimization checkpoint protocol differs")
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    base = baseline_rows(splits)
    rows = base + screen_or_search(OUTPUT / "screen", [(k, v, 6, 1) for k,v in VARIANTS.items()],
                                   cfg, splits, args.workers)
    ranked = emit("ablation", rows, len(folds))
    options, chosen = combination(ranked)
    if len(chosen) > 1:
        rows += screen_or_search(OUTPUT / "screen", [("E6", options, 6, 1)], cfg, splits, args.workers)
        ranked = emit("ablation", rows, len(folds))
    write_json(OUTPUT / "ablation-notes.json", {"E5": "Temporal initialization already active in every arm",
               "E6_components": chosen, "E6_run": len(chosen) > 1})
    if args.screen_only:
        return
    winner = ranked[0]
    arm = winner["config_id"]
    choice = options if arm == "E6" else VARIANTS.get(arm, {})
    if arm == "E0":
        grid = [read_json(p) for p in sorted((BASELINE / "folds").glob("*.json"))]
    else:
        grid = [row for row in rows if row["metrics"]["config_id"] == arm]
        for row in grid:
            row["metrics"]["config_id"] = "S6M1"
        search = [(f"S{s}M{m}", choice, s, m)
                  for s,m in product(cfg["hmm"]["states"], cfg["hmm"]["mixtures"]) if (s,m)!=(6,1)]
        grid += screen_or_search(OUTPUT / "grid", search, cfg, splits, args.workers)
    selection = emit("grid", grid, len(folds))[0]
    improved = selection["mean_accuracy"] > next(r["mean_accuracy"] for r in ranked if r["config_id"] == "E0")
    write_json(OUTPUT / "selection.json", {"arm": arm, "settings": choice, "winner": selection,
                                          "promote": improved})
    final_rows = [r for r in grid if r["metrics"]["config_id"] == selection["config_id"]]
    if improved:
        tuned = configured(cfg, choice)
        save_new_bundle("bt4-optimized", tuned, records, selection, "final")
        save_new_bundle("bt4-optimized-rehearsal", tuned, splits[0][0], selection,
                        "validation_rehearsal", folds[0])
    from .optimization_report import compare
    compare(OUTPUT, base, final_rows, ranked, load_labels(cfg["labels"]))


if __name__ == "__main__":
    main()

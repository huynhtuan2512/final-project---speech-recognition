"""Real-data smoke training with explicit speaker separation."""
from time import perf_counter

import numpy as np

from .dataset import CLASSES, audit, load_labels
from .io import write_json
from .model import decode, ranked_scores
from .persistence import load_bundle, save_bundle
from .training import load_sequences, train_bank


def smoke(config, output, cache, *, bundle=None, subset=False):
    bundle = output / "bundle" if bundle is None else bundle
    if bundle.exists():
        raise FileExistsError(bundle)
    start = perf_counter()
    labels = load_labels(config["labels"])
    root = config["data_root"]
    records, _ = audit(root, labels, output, sample_rate=config["sample_rate"])
    classes = CLASSES[:2] if subset else CLASSES
    records = [sample for sample in records if sample.class_id in classes]
    holdout = set(config["cv"]["folds"][0])
    train = [sample for sample in records if sample.speaker_id not in holdout]
    test = [sample for sample in records if sample.speaker_id in holdout]
    features = load_sequences(records, root, config, cache)
    models, scaler, histories = train_bank(train, features, config, 3, 1)
    fit_seconds = perf_counter() - start
    write_json(output / "training.json", histories)
    if tuple(models) != classes:
        raise ValueError(f"Smoke trained {len(models)}/{len(classes)} models")
    save_bundle(bundle, models, scaler, histories, labels, config,
                {"states": 3, "mixtures": 1, "purpose": "smoke"})
    reloaded, frozen_scaler, *_ = load_bundle(bundle, require_full=not subset)
    correct = 0
    for sample in test:
        original = scaler.transform(features[sample.sample_id])
        frozen = frozen_scaler.transform(features[sample.sample_id])
        np.testing.assert_array_equal(original, frozen)
        ranked = ranked_scores(original, models)
        if ranked != ranked_scores(frozen, reloaded):
            raise ValueError("Smoke prediction changed after reload")
        predicted = ranked[0][0]
        decode(frozen, reloaded[predicted])
        correct += predicted == sample.class_id
    report = {"models": len(models), "train": len(train), "validation": len(test),
              "correct": correct, "fit_seconds_including_audit": fit_seconds,
              "total_seconds": perf_counter() - start}
    write_json(output / "smoke.json", report)
    return report

"""Train word models on one speaker partition with a train-only scaler."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from .features import cached_features
from .model import fit_model


def load_sequences(records, root, config, cache_dir):
    root = Path(root)
    return {
        sample.sample_id: cached_features(root / sample.relative_path, config, cache_dir,
                                          source_hash=sample.sha256)
        for sample in records
    }


def train_bank(records, raw, config, states, mixtures):
    if not records or any(sample.status != "ok" for sample in records):
        raise ValueError("Training requires an audited partition")
    scaler = StandardScaler().fit(np.vstack([raw[sample.sample_id] for sample in records]))
    groups = defaultdict(list)
    for sample in records:
        groups[sample.class_id].append(scaler.transform(raw[sample.sample_id]))
    models, histories = {}, {}
    for class_id, group in sorted(groups.items()):
        attempts = []
        for seed in [config["seed"], *config["cv"].get("retry_seeds", [])]:
            try:
                models[class_id], history = fit_model(group, config["hmm"], states, mixtures, seed)
                histories[class_id] = {**history, "failed_attempts": attempts}
                break
            except ValueError as exc:
                attempts.append({"seed": seed, "error": str(exc)})
        if class_id not in models:
            histories[class_id] = {"failed_attempts": attempts}
    return models, scaler, histories

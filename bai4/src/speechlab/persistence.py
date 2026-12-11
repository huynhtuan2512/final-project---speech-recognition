"""Frozen bundles use numeric NumPy arrays and JSON metadata."""
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from sklearn.preprocessing import StandardScaler

from .dataset import CLASSES, load_labels
from .features import feature_version
from .io import atomic_write, write_csv, write_json
from .model import FEATURE_DIM, new_model, validate_model

PARAMETERS = ("startprob_", "transmat_", "weights_", "means_", "covars_")
VERSION_PACKAGES = ("hmmlearn", "numpy", "scipy", "scikit-learn", "soundfile")


def clean_config(config):
    return {key: value for key, value in config.items()
            if key not in {"data_root", "local_data_root", "labels"}}


def write_arrays(path, **arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays), binary=True)


def save_bundle(path, models, scaler, histories, labels, config, metadata):
    path = Path(path)
    ids = tuple(sorted(models))
    if not ids or ids != tuple(sorted(histories)) or not set(ids) <= labels.keys():
        raise ValueError("Inconsistent bundle classes or histories")
    path.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        (stage / "models").mkdir()
        for class_id in ids:
            model = models[class_id]
            validate_model(model)
            write_arrays(stage / "models" / f"{class_id}.npz",
                         **{parameter: getattr(model, parameter) for parameter in PARAMETERS})
        write_arrays(stage / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
        write_csv(stage / "labels.csv", ("class_id", "label"),
                  ({"class_id": key, "label": text} for key, text in labels.items()))
        write_json(stage / "config.json", clean_config(config))
        write_json(stage / "manifest.json", {
            **metadata, "class_ids": ids, "format": 1, "model_id": path.name,
            "feature_version": feature_version(),
        })
        write_json(stage / "versions.json", {name: version(name) for name in VERSION_PACKAGES})
        write_json(stage / "em.json", histories)
        write_csv(stage / "em_history.csv", ("class_id", "iteration", "log_likelihood"),
                  ({"class_id": key, "iteration": i, "log_likelihood": score}
                   for key, history in histories.items()
                   for i, score in enumerate(history["history"], 1)))
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_bundle(path, *, require_full=True):
    path = Path(path)
    meta = read_json(path / "manifest.json")
    if meta["format"] != 1 or meta["feature_version"] != feature_version():
        raise ValueError("Bundle format or feature implementation differs")
    ids = tuple(meta["class_ids"])
    if ids != tuple(sorted(set(ids))) or not set(ids) <= set(CLASSES):
        raise ValueError("Invalid bundle classes")
    if require_full and ids != CLASSES:
        raise ValueError("Expected 52 word models")
    config = read_json(path / "config.json")
    if config.get("robustness"):
        from .robust_features import pipeline_version

        if meta.get("robustness_sha256") != pipeline_version():
            raise ValueError("Bundle robustness pipeline differs")
    labels = load_labels(path / "labels.csv")
    scaler = StandardScaler()
    with np.load(path / "scaler.npz", allow_pickle=False) as archive:
        scaler.mean_, scaler.scale_ = archive["mean"], archive["scale"]
    if any(value.shape != (FEATURE_DIM,) or not np.isfinite(value).all()
           for value in (scaler.mean_, scaler.scale_)) or (scaler.scale_ <= 0).any():
        raise ValueError("Invalid scaler")
    scaler.n_features_in_ = FEATURE_DIM
    models = {}
    for class_id in ids:
        with np.load(path / "models" / f"{class_id}.npz", allow_pickle=False) as archive:
            model = new_model(meta["states"], meta["mixtures"], config["hmm"], config["seed"])
            for parameter in PARAMETERS:
                setattr(model, parameter, archive[parameter])
            validate_model(model)
            models[class_id] = model
    return models, scaler, labels, config, meta

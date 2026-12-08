"""Shared data for the Bài 3 step-by-step figures and the extra experiments.

Everything is rebuilt with the same functions as ``src.bai3`` (BT1 STE
segmentation with the threshold from the latest BT1 run, BT2 MFCC extractor,
BT3 dynamic features), so the figures show exactly what the pipeline used.
The selected configuration is read from the latest ``results/bai3/run_*``.
"""

from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.bai1 import LABELS, PipelineConfig, discover_dataset_files, find_dataset_split
from src.bai2 import _load_bai1_settings, _prepare_training_records
from src.bai3 import _observation_bounds, _prepare_test_records, _sequence
from src.features.mfcc_dynamic import N_MFCC_VALUES

VOWEL_COLORS = {
    "a": "#e63946",
    "e": "#f4a261",
    "i": "#2a9d8f",
    "o": "#457b9d",
    "u": "#8d5fd3",
}
STATE_CMAP = "Set2"


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def latest_run(project_root: Path, exercise: str, marker: str) -> Path:
    base = project_root / "results" / exercise
    runs = sorted(
        (p.parents[1] for p in base.glob(f"**/run_*/{marker}")),
        key=lambda p: p.name,
    )
    if not runs:
        raise FileNotFoundError(
            f"No {exercise} run with {marker} under {base}; run `python -m src.{exercise}` first"
        )
    return runs[-1]


@dataclass
class Bai3Context:
    project_root: Path
    config: PipelineConfig
    bai1_run: Path
    bai2_run: Path
    bai3_run: Path
    best: dict[str, Any]
    region: str
    models: dict[str, Any]
    train_records: list[Any]
    test_records: list[Any]
    cv_rows: list[dict[str, Any]]
    predictions: list[dict[str, Any]]
    _seq_cache: dict[tuple[str, int, str], list[np.ndarray]] = field(default_factory=dict)

    @property
    def n_mfcc(self) -> int:
        return int(self.best["n_mfcc"])

    @property
    def n_states(self) -> int:
        return int(self.best["n_states"])

    @property
    def n_mix(self) -> int:
        return int(self.best["n_mix"])

    @property
    def frame_shift_s(self) -> float:
        return self.config.frame_shift / self.config.expected_sample_rate

    def sequences(self, split: str, n_mfcc: int | None = None,
                  region: str | None = None) -> list[np.ndarray]:
        n_mfcc = n_mfcc or self.n_mfcc
        region = region or self.region
        key = (split, n_mfcc, region)
        if key not in self._seq_cache:
            records = self.train_records if split == "train" else self.test_records
            self._seq_cache[key] = [
                _sequence(r, self.config, n_mfcc, region) for r in records
            ]
        return self._seq_cache[key]

    def labels(self, split: str) -> list[str]:
        records = self.train_records if split == "train" else self.test_records
        return [r.true_label for r in records]

    def groups(self, split: str) -> list[str]:
        records = self.train_records if split == "train" else self.test_records
        return [r.speaker_id for r in records]

    def by_vowel(self, split: str, n_mfcc: int | None = None,
                 region: str | None = None) -> dict[str, list[np.ndarray]]:
        seqs = self.sequences(split, n_mfcc, region)
        labels = self.labels(split)
        return {v: [s for s, l in zip(seqs, labels) if l == v] for v in LABELS}

    def observation_bounds(self, record: Any, region: str | None = None) -> tuple[int, int]:
        return _observation_bounds(record, region or self.region)


def load_context(project_root: Path) -> Bai3Context:
    config, train_speakers, bai1_name, _ = _load_bai1_settings(project_root)
    bai1_run = project_root / "results" / "bai1" / "validated" / bai1_name
    bai2_run = latest_run(project_root, "bai2", "metrics/accuracy_by_k.csv")
    bai3_run = latest_run(project_root, "bai3", "metrics/run_metadata.json")
    with (bai3_run / "models" / "hmm_best.pkl").open("rb") as file:
        saved = pickle.load(file)
    dataset_root = project_root / "datasets" / "vowels"
    train_files = discover_dataset_files(find_dataset_split(dataset_root, "train"))
    test_files = discover_dataset_files(find_dataset_split(dataset_root, "test"))
    train_records = _prepare_training_records(train_files, train_speakers, config)
    test_records, errors = _prepare_test_records(test_files, config)
    if errors:
        raise ValueError(f"Test segmentation errors: {errors}")
    cv_rows = []
    for row in read_csv(bai3_run / "metrics" / "cv_accuracy_by_config.csv"):
        cv_rows.append({k: (float(v) if "." in v else int(v)) for k, v in row.items()})
    predictions = read_csv(bai3_run / "predictions" / "predictions_best.csv")
    return Bai3Context(
        project_root=project_root,
        config=config,
        bai1_run=bai1_run,
        bai2_run=bai2_run,
        bai3_run=bai3_run,
        best=saved["config"],
        region=saved.get("region", "vowel"),
        models=saved["models"],
        train_records=train_records,
        test_records=test_records,
        cv_rows=cv_rows,
        predictions=predictions,
    )


def gender(speaker_id: str) -> str:
    """Speaker folders are named <2 digits><M|F><initials>."""
    return "Nữ" if len(speaker_id) > 2 and speaker_id[2].upper() == "F" else "Nam"


def fisher_best_pair(frames_by_vowel: dict[str, np.ndarray], dims: range) -> tuple[int, int]:
    """Pair of MFCC dimensions that separates the 5 vowels best (sum of Fisher ratios)."""
    means = {v: f.mean(axis=0) for v, f in frames_by_vowel.items()}
    variances = {v: f.var(axis=0) for v, f in frames_by_vowel.items()}
    grand = np.mean([means[v] for v in LABELS], axis=0)
    between = np.mean([(means[v] - grand) ** 2 for v in LABELS], axis=0)
    within = np.mean([variances[v] for v in LABELS], axis=0)
    ratio = between / within
    best, best_score = (1, 2), -np.inf
    for i in dims:
        for j in dims:
            if j <= i:
                continue
            score = ratio[i] + ratio[j]
            if score > best_score:
                best, best_score = (i, j), score
    return best


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=float)
        file.write("\n")


__all__ = [
    "Bai3Context", "LABELS", "N_MFCC_VALUES", "STATE_CMAP", "VOWEL_COLORS",
    "fisher_best_pair", "gender", "latest_run", "load_context", "read_csv",
    "save_json", "write_csv",
]

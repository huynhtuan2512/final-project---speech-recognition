"""Audit BT4 recordings without rewriting source audio."""
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import re

import numpy as np

from .audio import open_wave
from .io import digest, read_csv, write_csv, write_json

CLASSES = tuple(f"VC{i:03d}" for i in range(1, 53))
SPEAKERS = tuple("ABCDEFGHIJKLMNOPQRST")
STEM = re.compile(r"([a-zA-Z]+)([0-9]{2})")


@dataclass
class Sample:
    sample_id: str
    relative_path: str
    speaker_id: str = ""
    class_id: str = ""
    label: str = ""
    split: str = ""
    sr: int = 0
    channels: int = 0
    subtype: str = ""
    duration_sec: float = 0
    sha256: str = ""
    clipping_samples: int = 0
    status: str = "ok"
    error: str = ""


def parse_name(stem):
    match = STEM.fullmatch(stem)
    if not match:
        raise ValueError(f"Invalid filename stem: {stem}")
    speaker, number = match.groups()
    class_id = f"VC{int(number):03d}"
    if class_id not in CLASSES:
        raise ValueError(f"Invalid class in filename: {stem}")
    return speaker.upper(), class_id


def load_labels(path):
    rows = read_csv(path)
    if tuple(row["class_id"] for row in rows) != CLASSES:
        raise ValueError("Expected labels VC001–VC052 in order")
    labels = {row["class_id"]: row["label"].strip() for row in rows}
    if not all(labels.values()):
        raise ValueError("Empty label")
    return labels


def check_docx(path, labels):
    from docx import Document

    found = {}
    for table in Document(path).tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            for index, value in enumerate(cells):
                if re.fullmatch(r"VC[0-9]{3}", value):
                    if index + 1 == len(cells) or value in found:
                        raise ValueError(f"Invalid DOCX label entry: {value}")
                    found[value] = cells[index + 1]
    if found != labels:
        raise ValueError("CSV labels differ from TextLabels.docx")


def load_manifest(root, labels, *, split="train", explicit=None, unlabelled=False):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory missing: {root}")
    files = {
        path.relative_to(root).as_posix(): path for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() == ".wav"
    }
    annotations = {}
    if explicit is not None:
        for row in read_csv(explicit):
            rel = Path(row["relative_path"]).as_posix()
            if rel in annotations or rel not in files:
                raise ValueError(f"Duplicate or missing manifest WAV: {rel}")
            annotations[rel] = row
        if set(files) != set(annotations):
            raise ValueError("Explicit manifest must cover every WAV")
    samples = []
    pairs = set()
    hashes = set()
    for rel, path in files.items():
        sample = Sample(rel, rel, split=split)
        errors = []
        try:
            if explicit is not None:
                row = annotations[rel]
                sample.speaker_id = row["speaker_id"].strip().upper()
                sample.class_id = row["class_id"].strip()
                if not sample.speaker_id or sample.class_id not in labels:
                    raise ValueError("Invalid explicit speaker or class")
            elif not unlabelled:
                sample.speaker_id, sample.class_id = parse_name(path.stem)
                if path.parent != root and re.fullmatch("[A-Za-z]", path.parent.name):
                    if path.parent.name.upper() != sample.speaker_id:
                        raise ValueError("Speaker folder and filename disagree")
            if sample.class_id:
                sample.label = labels[sample.class_id]
                pair = (sample.speaker_id, sample.class_id)
                if split == "train" and pair in pairs:
                    raise ValueError("Duplicate speaker/class")
                pairs.add(pair)
        except (ValueError, KeyError) as exc:
            errors.append(str(exc))
        try:
            with open_wave(path) as audio:
                sample.sr, sample.channels = audio.samplerate, audio.channels
                sample.subtype = audio.subtype
                data = audio.read(dtype="float64", always_2d=True)
                if not len(data) or len(data) != audio.frames or not np.isfinite(data).all():
                    raise ValueError("Empty, truncated or nonfinite WAV")
                if sample.subtype == "PCM_16":
                    sample.clipping_samples = int(np.count_nonzero(
                        (data == -1) | (data >= 32767 / 32768)
                    ))
                else:
                    sample.clipping_samples = int(np.count_nonzero(np.abs(data) >= 1))
            sample.duration_sec = len(data) / sample.sr
            sample.sha256 = digest(path)
            if split == "train" and sample.sha256 in hashes:
                raise ValueError("Duplicate WAV content")
            hashes.add(sample.sha256)
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append(str(exc))
        if errors:
            sample.status = "error"
            sample.error = " | ".join(errors)
        samples.append(sample)
    return samples


def audit(root, labels, output, *, sample_rate=16000):
    samples = load_manifest(root, labels)
    speaker_counts = Counter(s.speaker_id for s in samples)
    class_counts = Counter(s.class_id for s in samples)
    errors = []
    try:
        check_docx(Path(root) / "TextLabels.docx", labels)
    except (ValueError, OSError) as exc:
        errors.append(str(exc))
    if len(samples) != 1040 or speaker_counts != dict.fromkeys(SPEAKERS, 52):
        errors.append("Expected 20 speakers A–T with 52 samples each")
    if class_counts != dict.fromkeys(CLASSES, 20):
        errors.append("Expected 52 classes with 20 samples each")
    for sample in samples:
        if sample.status == "ok" and (sample.sr, sample.channels, sample.subtype) != (
            sample_rate, 1, "PCM_16"
        ):
            sample.status, sample.error = "error", "Unexpected training audio format"
    durations = [s.duration_sec for s in samples if s.duration_sec]
    report = {
        "samples": len(samples), "speakers": dict(speaker_counts),
        "classes": dict(class_counts),
        "format_counts": dict(Counter(f"{s.sr}/{s.channels}/{s.subtype}" for s in samples)),
        "duration_sec": [min(durations), max(durations)] if durations else [],
        "clipped_files": sum(s.clipping_samples > 0 for s in samples),
        "failed": sum(s.status != "ok" for s in samples), "errors": errors,
    }
    write_csv(output / "manifest.csv", Sample.__dataclass_fields__, map(asdict, samples))
    write_json(output / "audit.json", report)
    if errors or report["failed"]:
        raise ValueError(f"Dataset audit failed. See {output}")
    return samples, report

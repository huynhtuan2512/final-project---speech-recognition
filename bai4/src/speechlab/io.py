"""Configuration and reproducible artifact I/O."""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import sleep

import yaml


def read_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("data_root", "labels"):
        config[key] = (path.parent.parent / config[key]).resolve()
    if not config["data_root"].is_dir() and config.get("local_data_root"):
        config["data_root"] = (path.parent.parent / config["local_data_root"]).resolve()
    return config


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, writer, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=path.parent, delete=False, **options
    ) as stream:
        temp = Path(stream.name)
        try:
            with stream:
                writer(stream)
            for attempt in range(6):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError as exc:
                    if getattr(exc, "winerror", None) not in (5, 32) or attempt == 5:
                        raise
                    sleep(.01 * 2**attempt)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: json.dump(
        value, stream, indent=2, ensure_ascii=False, allow_nan=False
    ))


def write_csv(path, fields, rows):
    def write(stream):
        output = csv.DictWriter(stream, fieldnames=fields)
        output.writeheader()
        output.writerows(rows)

    atomic_write(path, write)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

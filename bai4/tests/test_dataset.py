from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speechlab.dataset import load_labels, load_manifest, parse_name


def test_standard_names():
    assert parse_name("A01") == ("A", "VC001")
    assert parse_name("t52") == ("T", "VC052")
    for bad in ("A00", "A53", "A001", "1A", "foo"):
        with pytest.raises(ValueError):
            parse_name(bad)


def test_duplicate_and_corrupt_audio(tmp_path):
    labels = load_labels(Path("configs/labels.csv"))
    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
        sf.write(tmp_path / folder / "A01.wav", np.zeros(400), 16000)
    (tmp_path / "A02.wav").write_bytes(b"invalid WAV")
    records = load_manifest(tmp_path, labels)
    assert sum(row.status == "ok" for row in records) == 1
    assert any("Duplicate speaker/class" in row.error for row in records)
    assert any(row.relative_path == "A02.wav" and row.error for row in records)

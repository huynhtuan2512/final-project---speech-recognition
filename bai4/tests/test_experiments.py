import pytest

from speechlab.dataset import CLASSES, SPEAKERS, Sample
from speechlab.experiments import split_by_speaker, summarize


def test_speaker_split_and_hash_overlap():
    records = [Sample(f"{s}-{c}", f"{s}-{c}", s, c, sha256=f"{s}-{c}")
               for s in SPEAKERS for c in CLASSES]
    for start in range(0, 20, 4):
        train, val = split_by_speaker(records, SPEAKERS[start:start + 4])
        assert (len(train), len(val)) == (832, 208)
        assert not {item.speaker_id for item in train} & {item.speaker_id for item in val}
    records[-1].sha256 = records[0].sha256
    with pytest.raises(ValueError, match="hash"):
        split_by_speaker(records, SPEAKERS[:4])


def test_selection_rejects_failed_configs_and_breaks_ties_by_size():
    rows = [
        dict(config_id="S3M1", n_states=3, n_mixes=1, status="ok", accuracy=80,
             correct=80, n_val=100),
        dict(config_id="S4M1", n_states=4, n_mixes=1, status="ok", accuracy=80,
             correct=80, n_val=100),
        dict(config_id="S5M1", n_states=5, n_mixes=1, status="failed", accuracy=None),
    ]
    summary = summarize(rows, 1)
    assert [s["rank"] for s in summary] == [1, 2, None]
    assert summary[0]["config_id"] == "S3M1"

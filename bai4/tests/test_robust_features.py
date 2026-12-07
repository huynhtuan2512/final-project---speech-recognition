from pathlib import Path

import numpy as np
import pytest

from speechlab.features import extract_features
from speechlab.io import digest, read_config
from speechlab.optimize import configured
from speechlab.preprocessing import preprocess
from speechlab.robust_features import robust_cache, transform_recording


@pytest.mark.parametrize("normalization", ["cmn", "cmvn"])
def test_utterance_normalization_and_distinct_cache(tmp_path, normalization):
    config = read_config("configs/bt4.yaml")
    wav = config["data_root"] / "train" / "A" / "A01.wav"
    tuned = configured(config, {"normalization": normalization})
    base = robust_cache(wav, config, tmp_path, digest(wav))
    value = robust_cache(wav, tuned, tmp_path, digest(wav))
    np.testing.assert_array_equal(base, extract_features(preprocess(wav, config), config))
    assert base.shape == value.shape
    np.testing.assert_allclose(value.mean(axis=0), 0, atol=1e-11)
    assert not np.array_equal(base, value)
    np.testing.assert_array_equal(value, robust_cache(wav, tuned, tmp_path, digest(wav)))


def test_adaptive_feature_dimensions():
    config = read_config("configs/bt4.yaml")
    wav = config["data_root"] / "train" / "I" / "I01.wav"
    audio, features = transform_recording(wav, configured(config, {"adaptive": True, "c0": True}))
    assert 0 <= audio.start < audio.stop <= len(audio.original)
    assert features.shape[1] == 39
    assert np.isfinite(features).all()

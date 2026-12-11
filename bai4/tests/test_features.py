from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speechlab.features import cached_features, extract_features
from speechlab.io import read_config
from speechlab.preprocessing import preprocess, segment

CONFIG = read_config(Path("configs/bt4.yaml"))


def test_segment_retains_weak_unvoiced_onset_and_internal_gap(tmp_path):
    rng = np.random.default_rng(8)
    audio = np.zeros(16000)
    audio[3200:4480] = .012 * rng.choice([-1, 1], 1280)
    pitch = .075 * np.sin(2 * np.pi * 180 * np.arange(4800) / 16000)
    audio[4480:9280] = pitch
    audio[6800:7040] = 0
    path = tmp_path / "tiếng nói.wav"
    sf.write(path, audio, 16000)
    result = preprocess(path, CONFIG)
    assert 0 < result.start <= 3200
    assert 9280 <= result.stop < len(audio)
    assert np.std(result.speech[6800 - result.start:7040 - result.start]) < 1e-6
    features = extract_features(result, CONFIG)
    assert features.shape[1] == 39
    assert np.isfinite(features).all()
    np.testing.assert_array_equal(features, cached_features(path, CONFIG, tmp_path / "cache"))
    np.testing.assert_array_equal(features, cached_features(path, CONFIG, tmp_path / "cache"))


def test_short_silence_and_corrupt(tmp_path):
    cfg = CONFIG["preprocessing"]
    for audio in (np.zeros(16000), np.ones(128), np.full(3000, np.nan)):
        with pytest.raises(ValueError):
            segment(audio, 16000, cfg)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"invalid WAV")
    with pytest.raises(ValueError, match="Invalid WAV"):
        preprocess(bad, CONFIG)
    truncated = tmp_path / "truncated.wav"
    sf.write(truncated, np.zeros(1000), 16000)
    truncated.write_bytes(truncated.read_bytes()[:-8])
    with pytest.raises(ValueError, match="Truncated WAV"):
        preprocess(truncated, CONFIG)


def test_short_sequence_delta_alignment():
    from speechlab.preprocessing import Segmentation

    rng = np.random.default_rng(42)
    wave = rng.normal(0, .02, 720)
    result = Segmentation(wave, wave, 16000, 0, len(wave), *[np.array([])] * 3, 0)
    features = extract_features(result, CONFIG)
    assert features.shape == (3, 39)
    assert np.isfinite(features).all()

"""Optional M6.1 feature pipeline, isolated from existing bundle fingerprints."""
from dataclasses import replace
from functools import lru_cache
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from .features import cached_features, extract_features, feature_version, valid_features
from .io import atomic_write, digest
from .preprocessing import frame_sizes, preprocess


@lru_cache(maxsize=1)
def pipeline_version():
    return digest(Path(__file__))


def adaptive_region(audio, config):
    frame, hop = frame_sizes(audio.sample_rate, config["preprocessing"])
    energy = median_filter(audio.energy_db, size=3, mode="nearest")
    edge = min(12, max(1, len(energy) // 6))
    noise = float(np.percentile(np.r_[energy[:edge], energy[-edge:]], 25))
    peak = float(energy.max())
    high = min(peak - 4, max(noise + 13, peak - 25))
    strong = np.flatnonzero(energy >= high)
    components = np.split(strong, np.flatnonzero(np.diff(strong) > 14) + 1)
    dominant = int(np.argmax(energy))
    selected = next(g for g in components if g[0] <= dominant <= g[-1])
    lo, hi = int(selected[0]), int(selected[-1])
    low = max(noise + 4, high - 10)
    weak = (energy >= low) | ((energy >= low - 3) & (audio.zcr >= .12))
    for _ in range(8):
        if lo > 0 and weak[lo - 1]:
            lo -= 1
        if hi + 1 < len(weak) and weak[hi + 1]:
            hi += 1
    pad = round(.05 * audio.sample_rate)
    start = max(0, lo * hop - pad)
    stop = min(len(audio.original), hi * hop + frame + pad)
    return replace(audio, speech=audio.original[start:stop], start=start, stop=stop,
                   threshold_db=high)


def transform_recording(path, config):
    audio = preprocess(path, config)
    settings = config.get("robustness", {})
    if settings.get("adaptive"):
        audio = adaptive_region(audio, config)
    features = extract_features(audio, config)
    normalization = settings.get("normalization")
    if normalization:
        features = features - features.mean(axis=0)
        if normalization == "cmvn":
            features /= np.maximum(features.std(axis=0), .05)
        elif normalization != "cmn":
            raise ValueError(f"Unknown utterance normalization: {normalization}")
    if not valid_features(features):
        raise ValueError("Invalid robust features")
    return audio, features


def robust_cache(path, config, cache, source_hash):
    if not config.get("robustness"):
        return cached_features(path, config, cache, source_hash=source_hash)
    setup = {key: config[key] for key in
             ("sample_rate", "preprocessing", "features", "robustness")}
    key = sha256(json.dumps([source_hash, feature_version(), pipeline_version(), setup],
                            sort_keys=True).encode()).hexdigest()
    target = Path(cache) / "optimization" / f"{key}.npy"
    try:
        features = np.load(target, allow_pickle=False)
        if valid_features(features):
            return features
    except (OSError, ValueError, EOFError):
        pass
    _, features = transform_recording(path, config)
    atomic_write(target, lambda stream: np.save(stream, features, allow_pickle=False), binary=True)
    return features

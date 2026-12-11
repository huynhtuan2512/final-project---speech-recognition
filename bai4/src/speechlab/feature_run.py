"""Verify feature extraction on the complete BT4 training corpus."""
import numpy as np

from .dataset import audit, load_labels
from .features import cached_features
from .io import write_csv, write_json
from .preprocessing import preprocess
from .visualization import plot_features


def verify_features(config, output, cache):
    root = config["data_root"]
    samples, _ = audit(root, load_labels(config["labels"]), output,
                       sample_rate=config["sample_rate"])
    rows = []
    examples = {"A01", "E17", "I26", "M34", "T52"}
    for sample in samples:
        path = root / sample.relative_path
        row = {"sample_id": sample.sample_id, "frames": 0, "status": "ok", "error": ""}
        try:
            value = cached_features(path, config, cache, source_hash=sample.sha256)
            row["frames"] = len(value)
            if path.stem in examples:
                plot_features(preprocess(path, config), value, config,
                              output / "figures" / f"{path.stem}.png",
                              f"{path.stem} · {sample.label} · train")
        except (ValueError, OSError, RuntimeError) as exc:
            row.update(status="error", error=str(exc))
        rows.append(row)
    write_csv(output / "features.csv", rows[0], rows)
    frame_counts = np.array([row["frames"] for row in rows if row["status"] == "ok"])
    report = {
        "total": len(rows), "passed": len(frame_counts), "failed": len(rows) - len(frame_counts),
        "dimensions": 39,
        "frames_min": int(frame_counts.min()) if len(frame_counts) else None,
        "frames_max": int(frame_counts.max()) if len(frame_counts) else None,
        "frames_total": int(frame_counts.sum()),
    }
    write_json(output / "feature_summary.json", report)
    if report["failed"]:
        raise ValueError(f"Feature verification failed. See {output / 'features.csv'}")
    return report

"""Offline run management for the studio and exam CLI."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4

from ..evaluation import evaluate
from ..io import write_json
from ..report import export_report
from .compatibility import check

BUNDLES = {
    ("Baseline", "validation"): "bt4-rehearsal",
    ("Optimized", "validation"): "bt4-optimized-rehearsal",
    ("Baseline", "official"): "bt4-final",
    ("Optimized", "official"): "bt4-optimized",
}


def launch(bundle, dataset, runs, profile, *, split, explicit=None, unlabelled=False):
    status = check(bundle, profile)
    if split == "official" and status["status"] != "Compatible":
        raise ValueError(f'{status["status"]}: ' + ", ".join(status["issues"]))
    if not str(dataset).strip():
        raise ValueError("Cần cung cấp thư mục WAV")
    root = Path(dataset).resolve()
    if not root.is_dir():
        raise ValueError(f"Thư mục WAV không hợp lệ: {root}")
    run_id = f'{split}-{uuid4().hex[:12]}'
    output = Path(runs) / run_id
    start = time.perf_counter()
    record = dict(run_id=run_id, dataset_id=root.name, split=split, bundle_id=Path(bundle).name,
                  started_at=datetime.now(timezone.utc).isoformat(), compatibility=status,
                  status="running", warnings=status["issues"].copy(), result=None)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a unique parent so failures before evaluation are reportable too.
    output.mkdir()
    evidence = output / "evaluation"
    write_json(output / "run.json", record)
    try:
        record["result"] = evaluate(bundle, root, evidence, split=split, explicit=explicit,
                                    unlabelled=unlabelled)
        record["status"] = "completed"
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        record["status"] = "failed"
        record["warnings"].append(str(exc))
        metrics = evidence / "metrics.json"
        if metrics.is_file():
            record["result"] = json.loads(metrics.read_text(encoding="utf-8"))
    if record["result"]:
        record["warnings"].extend(record["result"]["warnings"])
    record["elapsed_seconds"] = time.perf_counter() - start
    # Include run metadata in the offline ZIP alongside evaluator artifacts.
    if evidence.is_dir():
        write_json(evidence / "run.json", record)
    write_json(output / "run.json", record)
    return output, record


def archive_run(evidence, target):
    return export_report(evidence, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--family", choices=("Baseline", "Optimized"), default="Optimized")
    parser.add_argument("--split", choices=("validation", "official"), default="official")
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument("--manifest", type=Path)
    labels.add_argument("--unlabelled", action="store_true")
    args = parser.parse_args()
    if args.dataset is None and args.manifest is None:
        parser.error("Provide a WAV directory or a manifest beside the WAV files")
    dataset = args.dataset if args.dataset is not None else args.manifest.parent
    try:
        path, run = launch(args.root/"artifacts/models"/BUNDLES[(args.family, args.split)],
                           dataset, args.root/"results/bt4-m7/runs",
                           args.root/"configs/bt4-compatibility.json", split=args.split,
                           explicit=args.manifest, unlabelled=args.unlabelled)
        if run["result"]:
            archive_run(path/"evaluation", path/"report.zip")
        print(json.dumps(run, ensure_ascii=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
    return 0 if run["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline BT4 commands."""
import argparse
import json
from pathlib import Path

from .dataset import audit, load_labels
from .io import read_config
from .paths import FEATURE_CACHE_DIR, MODEL_DIR


def run_id(value):
    if not value or any(not (char.isascii() and (char.isalnum() or char in "-_"))
                        for char in value):
        raise argparse.ArgumentTypeError("Use ASCII letters, digits, hyphens or underscores")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("--config", default="configs/bt4.yaml")
    audit_parser.add_argument("--output", type=Path, default=Path("results/audit"))
    features = commands.add_parser("features")
    features.add_argument("--config", default="configs/bt4.yaml")
    features.add_argument("--output", type=Path, default=Path("results/features"))
    features.add_argument("--cache", type=Path, default=FEATURE_CACHE_DIR)
    smoke_parser = commands.add_parser("smoke")
    smoke_parser.add_argument("--config", default="configs/bt4.yaml")
    smoke_parser.add_argument("--output", type=Path, default=Path("results/smoke"))
    smoke_parser.add_argument("--cache", type=Path, default=FEATURE_CACHE_DIR)
    smoke_parser.add_argument("--subset", action="store_true")
    search_parser = commands.add_parser("search")
    search_parser.add_argument("--config", default="configs/bt4.yaml")
    search_parser.add_argument("--run-id", type=run_id, required=True)
    search_parser.add_argument("--protocol", choices=("cv", "holdout"), default="cv")
    search_parser.add_argument("--workers", type=int)
    search_parser.add_argument("--cache", type=Path, default=FEATURE_CACHE_DIR)
    search_parser.add_argument("--resume", action="store_true")
    retrain_parser = commands.add_parser("retrain")
    retrain_parser.add_argument("--config", default="configs/bt4.yaml")
    retrain_parser.add_argument("--search-run", type=run_id, required=True)
    retrain_parser.add_argument("--model-id", type=run_id, required=True)
    retrain_parser.add_argument("--cache", type=Path, default=FEATURE_CACHE_DIR)
    retrain_parser.add_argument("--rehearsal", action="store_true")
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--wav", type=Path, required=True)
    prediction.add_argument("--top", type=int, choices=range(1, 53), default=52,
                            metavar="1..52")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--test-dir", type=Path, required=True)
    evaluation.add_argument("--run-id", type=run_id, required=True)
    evaluation.add_argument("--split", choices=("official", "validation"), default="official")
    annotations = evaluation.add_mutually_exclusive_group()
    annotations.add_argument("--manifest", type=Path)
    annotations.add_argument("--unlabelled", action="store_true")
    analysis = commands.add_parser("analyze")
    analysis.add_argument("--config", default="configs/bt4.yaml")
    analysis.add_argument("--model", type=Path, required=True)
    analysis.add_argument("--run-id", type=run_id, required=True)
    analysis.add_argument("--cache", type=Path, default=FEATURE_CACHE_DIR)
    export = commands.add_parser("export")
    export.add_argument("--run-id", type=run_id, required=True)
    export.add_argument("--search-run", type=run_id)
    export.add_argument("--analysis-run", type=run_id)
    export.add_argument("--features-run", type=run_id)
    export.add_argument("--archive", type=Path)
    args = parser.parse_args()
    try:
        if hasattr(args, "config"):
            cfg = read_config(args.config)
        if hasattr(args, "output"):
            args.output.mkdir(parents=True, exist_ok=False)
        if args.command == "audit":
            _, report = audit(cfg["data_root"], load_labels(cfg["labels"]), args.output,
                              sample_rate=cfg["sample_rate"])
        elif args.command == "features":
            from .feature_run import verify_features

            report = verify_features(cfg, args.output, args.cache)
        elif args.command == "smoke":
            from .smoke import smoke

            bundle = MODEL_DIR / "smoke" / args.output.name / "bundle"
            report = smoke(cfg, args.output, args.cache, bundle=bundle, subset=args.subset)
        elif args.command == "search":
            from .experiments import search

            report = search(cfg, Path("results") / args.run_id, args.cache, args.protocol,
                            resume=args.resume, workers=args.workers)
        elif args.command == "retrain":
            from .experiments import retrain

            report = retrain(cfg, Path("results") / args.search_run, MODEL_DIR / args.model_id,
                             args.cache, rehearsal=args.rehearsal)
        elif args.command == "predict":
            from .evaluation import predict_file

            report = predict_file(args.wav, args.model, args.top)
        elif args.command == "evaluate":
            from .evaluation import evaluate

            report = evaluate(args.model, args.test_dir, Path("results") / args.run_id,
                              split=args.split, explicit=args.manifest, unlabelled=args.unlabelled)
        elif args.command == "analyze":
            from .analysis import analyze

            report = analyze(args.model, cfg["data_root"], Path("results") / args.run_id, args.cache)
        else:
            from .report import export_report

            results = Path("results")
            archive = args.archive or results / f"{args.run_id}.zip"
            inputs = {kind: results / value if value else None for kind, value in
                      (("search", args.search_run), ("analysis", args.analysis_run),
                       ("features", args.features_run))}
            report = export_report(results / args.run_id, archive, **inputs)
        print(json.dumps(report, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

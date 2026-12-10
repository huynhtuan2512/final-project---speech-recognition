"""Bài 3: speaker-independent vowel recognition with MFCC and GMM-HMM.

Bài 3 extends Bài 2 and keeps its pipeline: the same dataset split, the same
STE segmentation (threshold from the latest Bài 1 run, as Bài 2 does), the same
librosa MFCC settings and the same report files. The only change is the model:
the per-vowel K-means of Bài 2 is replaced by one left-to-right GMM-HMM
(diagonal covariance) per vowel.

Steps
1. Segment each WAV into vowel/silence (Bài 1/2 STE segmentation).
2. Extract the MFCC observation sequence of the vowel: 13 static coefficients
   (Bài 2 extractor), + delta (26), + delta-delta (39).
3. Model selection on the training set only: speaker-grouped k-fold CV over
   N_MFCC x nStates x nMixes.
4. Re-train the selected configuration on all training speakers, record the
   EM log-likelihood per iteration, then recognise each test file by
   argmax_v log P(O | lambda_v); show Viterbi state paths for 5 test files.
5. Compare the test accuracy with the latest Bài 2 run.
"""

import argparse
import csv
import itertools
import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from src.bai1 import (
    LABELS,
    DatasetFile,
    PipelineConfig,
    _prepare_record,
    discover_dataset_files,
    find_dataset_split,
)
from src.bai2 import (
    EXPECTED_TEST_FILES,
    EXPECTED_TEST_SPEAKERS,
    EXPECTED_TRAIN_FILES,
    EXPECTED_TRAIN_SPEAKERS,
    _load_bai1_settings,
    _prepare_training_records,
    _publish_latest_result,
)
from src.common.bai3_visualization import (
    plot_cv_accuracy_heatmaps,
    plot_em_convergence,
    plot_hmm_confusion_matrix,
    plot_method_comparison,
    plot_viterbi_samples,
)
from src.common.evaluation import (
    confusion_matrix,
    per_class_metrics,
    write_confusion_matrix,
    write_csv,
)
from src.features.mfcc_dynamic import DELTA_WIDTH, N_MFCC_VALUES, extract_mfcc_sequence
from src.features.mfcc_features import N_MELS
from src.models.gmm_hmm import (
    HMM_MIN_COVAR,
    HMM_N_ITER,
    HMM_RANDOM_STATE,
    HMM_TOL,
    em_history,
    free_parameter_count,
    predict_max_likelihood,
    train_vowel_hmms,
    viterbi_path,
)


N_STATES_VALUES = (3, 4, 5)
N_MIX_VALUES = (1, 2, 3)
CV_FOLDS = 4  # 28 training speakers -> 7 speakers per validation fold
VITERBI_SAMPLE_COUNT = 5
VITERBI_SEED = 42
OBSERVATION_REGIONS = ("vowel", "stable")
DEFAULT_REGION = "vowel"

PREDICTION_COLUMNS = (
    "speaker_id",
    "filename",
    "true_label",
    "predicted_label",
    "loglik_a",
    "loglik_e",
    "loglik_i",
    "loglik_o",
    "loglik_u",
    "is_correct",
    "result",
    "n_mfcc",
    "n_states",
    "n_mix",
    "n_frames",
    "segment_start_s",
    "segment_end_s",
    "segment_duration_s",
)
CV_COLUMNS = (
    "n_mfcc",
    "n_states",
    "n_mix",
    "free_params_per_hmm",
    *(f"fold{fold + 1}_accuracy" for fold in range(CV_FOLDS)),
    "cv_accuracy_mean",
    "cv_accuracy_std",
    "cv_correct",
    "cv_total",
)


def _observation_bounds(record: Any, region: str) -> tuple[int, int]:
    """Sample range used as the HMM observation sequence."""
    if region == "vowel":
        return record.segment.start_sample, record.segment.end_sample
    if region == "stable":
        return record.stable_start_sample, record.stable_end_sample
    raise ValueError(f"Unknown observation region {region!r}")


def _sequence(record: Any, config: PipelineConfig, n_mfcc: int, region: str) -> np.ndarray:
    start, end = _observation_bounds(record, region)
    return extract_mfcc_sequence(
        record.samples[start:end],
        record.sample_rate,
        config.frame_length,
        config.frame_shift,
        n_mfcc,
    )


def _group_by_vowel(
    sequences: list[np.ndarray], labels: list[str], indices
) -> dict[str, list[np.ndarray]]:
    return {
        label: [sequences[i] for i in indices if labels[i] == label]
        for label in LABELS
    }


def _cv_one_config(
    sequences: list[np.ndarray],
    labels: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_mfcc: int,
    n_states: int,
    n_mix: int,
) -> dict[str, Any]:
    fold_accuracies = []
    correct = 0
    total = 0
    for train_idx, valid_idx in folds:
        models = train_vowel_hmms(
            _group_by_vowel(sequences, labels, train_idx), LABELS, n_states, n_mix
        )
        hits = [
            predict_max_likelihood(sequences[i], models, LABELS)[0] == labels[i]
            for i in valid_idx
        ]
        fold_accuracies.append(100.0 * np.mean(hits))
        correct += int(np.sum(hits))
        total += len(hits)
    row = {
        "n_mfcc": n_mfcc,
        "n_states": n_states,
        "n_mix": n_mix,
        "free_params_per_hmm": free_parameter_count(n_states, n_mix, n_mfcc),
        **{f"fold{f + 1}_accuracy": acc for f, acc in enumerate(fold_accuracies)},
        "cv_accuracy_mean": float(np.mean(fold_accuracies)),
        "cv_accuracy_std": float(np.std(fold_accuracies)),
        "cv_correct": correct,
        "cv_total": total,
    }
    return row


def _test_one_config(
    train_sequences: list[np.ndarray],
    train_labels: list[str],
    test_sequences: list[np.ndarray],
    test_labels: list[str],
    n_mfcc: int,
    n_states: int,
    n_mix: int,
) -> dict[str, Any]:
    """Reference only: test accuracy of every configuration (not used for selection)."""
    models = train_vowel_hmms(
        _group_by_vowel(train_sequences, train_labels, range(len(train_labels))),
        LABELS, n_states, n_mix,
    )
    correct = sum(
        predict_max_likelihood(seq, models, LABELS)[0] == label
        for seq, label in zip(test_sequences, test_labels)
    )
    return {
        "n_mfcc": n_mfcc,
        "n_states": n_states,
        "n_mix": n_mix,
        "test_correct": int(correct),
        "test_total": len(test_labels),
        "test_accuracy_percent": 100.0 * correct / len(test_labels),
    }


def select_best_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Highest mean CV accuracy; ties -> fewer parameters, then lower std."""
    return min(
        rows,
        key=lambda row: (
            -round(row["cv_accuracy_mean"], 6),
            row["free_params_per_hmm"],
            row["cv_accuracy_std"],
        ),
    )


def _prepare_test_records(
    test_files: list[DatasetFile], config: PipelineConfig
) -> tuple[list[Any], list[dict[str, str]]]:
    records, errors = [], []
    for dataset_file in test_files:
        try:
            records.append(_prepare_record(dataset_file, "test", config))
        except (OSError, ValueError) as error:
            errors.append({
                "speaker_id": dataset_file.speaker_id,
                "filename": dataset_file.path.name,
                "stage": "segmentation",
                "error": str(error),
            })
    return records, errors


def _latest_bai2_run(project_root: Path) -> Path | None:
    """Bài 2 publishes its newest run as ``results/bai2/latest`` (repo convention)."""
    latest = project_root / "results" / "bai2" / "latest"
    return latest if (latest / "metrics" / "accuracy_by_k.csv").is_file() else None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _bai2_comparison(
    project_root: Path,
    bai3_predictions: list[dict[str, Any]],
    best: dict[str, Any],
    bai3_accuracy: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    run = _latest_bai2_run(project_root)
    rows: list[dict[str, Any]] = []
    per_file: list[dict[str, Any]] = []
    if run is None:
        logging.warning("No Bài 2 run found; run `python -m src.bai2` for the comparison")
    else:
        basic = _read_csv(run / "metrics" / "basic_model_accuracy.csv")[0]
        rows.append({
            "exercise": "BT2",
            "method": "BT2: MFCC-13 + 1 vector/nguyên âm",
            "accuracy_percent": float(basic["accuracy_percent"]),
            "correct": int(basic["correct"]),
            "total_files": int(basic["total_files"]),
        })
        by_k = _read_csv(run / "metrics" / "accuracy_by_k.csv")
        for row in by_k:
            rows.append({
                "exercise": "BT2",
                "method": f"BT2: MFCC-13 + K-means K={row['k']}",
                "accuracy_percent": float(row["accuracy_percent"]),
                "correct": int(row["correct"]),
                "total_files": int(row["total_files"]),
            })
        best_k = max(by_k, key=lambda r: (float(r["accuracy_percent"]), -int(r["k"])))["k"]
        bai2_predictions = {
            (r["speaker_id"], r["filename"]): r
            for r in _read_csv(run / "predictions" / f"predictions_k{best_k}.csv")
        }
        for row in bai3_predictions:
            old = bai2_predictions.get((row["speaker_id"], row["filename"]))
            if old is None:
                continue
            bai2_ok = old["is_correct"] in ("True", "true", "1")
            bai3_ok = bool(row["is_correct"])
            per_file.append({
                "speaker_id": row["speaker_id"],
                "filename": row["filename"],
                "true_label": row["true_label"],
                f"bai2_k{best_k}_predicted": old["predicted_label"],
                "bai3_hmm_predicted": row["predicted_label"],
                "bai2_result": "Đúng" if bai2_ok else "Sai",
                "bai3_result": "Đúng" if bai3_ok else "Sai",
                "change": (
                    "BT3 sửa được" if bai3_ok and not bai2_ok
                    else "BT3 sai thêm" if bai2_ok and not bai3_ok
                    else "giống nhau"
                ),
            })
    rows.append({
        "exercise": "BT3",
        "method": (f"BT3: HMM N_MFCC={best['n_mfcc']}, "
                   f"{best['n_states']} states, {best['n_mix']} mix"),
        "accuracy_percent": bai3_accuracy,
        "correct": sum(bool(r["is_correct"]) for r in bai3_predictions),
        "total_files": len(bai3_predictions),
    })
    return rows, per_file, run.name if run else None


def _new_result_root(project_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root = project_root / "results" / "bai3" / f"run_{timestamp}_{uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=False)
    return root


def run_pipeline(project_root: Path, region: str = DEFAULT_REGION, jobs: int = -1) -> dict[str, Any]:
    pipeline_config, metadata_train_speakers, bai1_run, bai1_metadata = (
        _load_bai1_settings(project_root)
    )
    dataset_root = project_root / "datasets" / "vowels"
    train_root = find_dataset_split(dataset_root, "train")
    train_files = discover_dataset_files(train_root)
    train_speakers = {f.speaker_id for f in train_files}
    if len(train_speakers) != EXPECTED_TRAIN_SPEAKERS or len(train_files) != EXPECTED_TRAIN_FILES:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SPEAKERS} training speakers and "
            f"{EXPECTED_TRAIN_FILES} WAVs; found {len(train_speakers)} and {len(train_files)}"
        )
    train_records = _prepare_training_records(
        train_files, metadata_train_speakers, pipeline_config
    )
    train_labels = [r.true_label for r in train_records]
    groups = [r.speaker_id for r in train_records]
    train_sequences = {
        n: [_sequence(r, pipeline_config, n, region) for r in train_records]
        for n in N_MFCC_VALUES
    }
    min_frames = min(seq.shape[0] for seq in train_sequences[13])
    if min_frames < max(N_STATES_VALUES):
        raise ValueError(
            f"Shortest training sequence has {min_frames} frames, fewer than "
            f"{max(N_STATES_VALUES)} states; use --region vowel"
        )

    # ---- 3. Model selection: speaker-grouped k-fold CV on the training set only.
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(train_labels, train_labels, groups))
    configs = list(itertools.product(N_MFCC_VALUES, N_STATES_VALUES, N_MIX_VALUES))
    logging.info("Cross-validating %d configurations with %d speaker folds", len(configs), CV_FOLDS)
    cv_rows = Parallel(n_jobs=jobs)(
        delayed(_cv_one_config)(train_sequences[n], train_labels, folds, n, s, m)
        for n, s, m in configs
    )
    best = select_best_config(cv_rows)
    logging.info(
        "Selected N_MFCC=%d, nStates=%d, nMixes=%d (CV %.2f%% ± %.2f)",
        best["n_mfcc"], best["n_states"], best["n_mix"],
        best["cv_accuracy_mean"], best["cv_accuracy_std"],
    )

    # ---- 4. Re-train the selected model on all 28 training speakers.
    n_mfcc, n_states, n_mix = best["n_mfcc"], best["n_states"], best["n_mix"]
    final_models = train_vowel_hmms(
        _group_by_vowel(train_sequences[n_mfcc], train_labels, range(len(train_labels))),
        LABELS, n_states, n_mix,
    )

    result_root = _new_result_root(project_root)
    dirs = {name: result_root / name for name in ("models", "predictions", "metrics", "figures")}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    write_csv(dirs["metrics"] / "cv_accuracy_by_config.csv", CV_COLUMNS, cv_rows)
    plot_cv_accuracy_heatmaps(
        cv_rows, N_MFCC_VALUES, N_STATES_VALUES, N_MIX_VALUES, best,
        dirs["figures"] / "cv_accuracy_heatmap.png",
    )
    with (dirs["models"] / "hmm_best.pkl").open("wb") as file:
        pickle.dump({"labels": LABELS, "config": best, "region": region,
                     "models": final_models}, file)
    histories = {label: em_history(final_models[label]) for label in LABELS}
    write_csv(
        dirs["metrics"] / "em_loglik_history.csv",
        ("vowel", "iteration", "log_likelihood"),
        [{"vowel": label, "iteration": i + 1, "log_likelihood": value}
         for label in LABELS for i, value in enumerate(histories[label])],
    )
    plot_em_convergence(
        histories, LABELS,
        f"Hội tụ log-likelihood của EM (Baum-Welch) – N_MFCC={n_mfcc}, "
        f"{n_states} trạng thái, {n_mix} Gauss/trạng thái",
        dirs["figures"] / "em_loglik_convergence.png",
    )

    # ---- Test set is read only after the model is fixed.
    test_root = find_dataset_split(dataset_root, "test")
    test_files = discover_dataset_files(test_root)
    test_speakers = {f.speaker_id for f in test_files}
    if len(test_speakers) != EXPECTED_TEST_SPEAKERS or len(test_files) != EXPECTED_TEST_FILES:
        raise ValueError(
            f"Expected {EXPECTED_TEST_SPEAKERS} test speakers and {EXPECTED_TEST_FILES} "
            f"WAVs; found {len(test_speakers)} and {len(test_files)}"
        )
    overlap = train_speakers & test_speakers
    if overlap:
        raise ValueError(f"Train/test speaker leakage detected: {sorted(overlap)}")
    test_records, test_errors = _prepare_test_records(test_files, pipeline_config)
    write_csv(dirs["metrics"] / "test_errors.csv",
              ("speaker_id", "filename", "stage", "error"), test_errors)

    predictions = []
    test_sequences = {}
    for record in test_records:
        sequence = _sequence(record, pipeline_config, n_mfcc, region)
        test_sequences[(record.speaker_id, record.path.name)] = sequence
        predicted, scores = predict_max_likelihood(sequence, final_models, LABELS)
        is_correct = predicted == record.true_label
        predictions.append({
            "speaker_id": record.speaker_id,
            "filename": record.path.name,
            "true_label": record.true_label,
            "predicted_label": predicted,
            **{f"loglik_{label}": scores[label] for label in LABELS},
            "is_correct": is_correct,
            "result": "Đúng" if is_correct else "Sai",
            "n_mfcc": n_mfcc,
            "n_states": n_states,
            "n_mix": n_mix,
            "n_frames": int(sequence.shape[0]),
            "segment_start_s": record.segment.start_sample / record.sample_rate,
            "segment_end_s": record.segment.end_sample / record.sample_rate,
            "segment_duration_s": (record.segment.end_sample - record.segment.start_sample)
            / record.sample_rate,
        })
    write_csv(dirs["predictions"] / "predictions_best.csv", PREDICTION_COLUMNS, predictions)
    write_csv(dirs["metrics"] / "misclassified_best.csv", PREDICTION_COLUMNS,
              [row for row in predictions if not row["is_correct"]])

    correct = sum(bool(row["is_correct"]) for row in predictions)
    accuracy = 100.0 * correct / len(test_files)
    test_summary = {
        "n_mfcc": n_mfcc, "n_states": n_states, "n_mix": n_mix,
        "correct": correct, "total_files": len(test_files),
        "evaluated_files": len(predictions), "error_count": len(test_errors),
        "accuracy_percent": accuracy,
    }
    write_csv(dirs["metrics"] / "test_accuracy_best.csv", tuple(test_summary), [test_summary])
    matrix = confusion_matrix(predictions, LABELS)
    write_confusion_matrix(dirs["metrics"] / "confusion_matrix_best.csv", matrix, LABELS)
    write_csv(dirs["metrics"] / "per_class_metrics_best.csv",
              ("label", "precision", "recall", "f1_score", "support"),
              per_class_metrics(matrix, LABELS))
    plot_hmm_confusion_matrix(
        matrix, LABELS,
        f"Ma trận nhầm lẫn – HMM N_MFCC={n_mfcc}, {n_states} trạng thái, "
        f"{n_mix} Gauss\nĐộ chính xác {accuracy:.2f}% ({correct}/{len(test_files)})",
        dirs["figures"] / "confusion_matrix_best.png",
    )

    # Reference table: test accuracy of all 27 configurations (not used to select).
    test_labels = [r.true_label for r in test_records]
    test_all = Parallel(n_jobs=jobs)(
        delayed(_test_one_config)(
            train_sequences[n], train_labels,
            [_sequence(r, pipeline_config, n, region) for r in test_records],
            test_labels, n, s, m,
        )
        for n, s, m in configs
    )
    write_csv(dirs["metrics"] / "test_accuracy_all_configs_reference.csv",
              tuple(test_all[0]), test_all)

    # Viterbi state paths of 5 random test files.
    rng = np.random.default_rng(VITERBI_SEED)
    chosen = sorted(rng.choice(len(test_records), VITERBI_SAMPLE_COUNT, replace=False))
    viterbi_samples, viterbi_rows = [], []
    for index in chosen:
        record = test_records[index]
        row = predictions[index]
        sequence = test_sequences[(record.speaker_id, record.path.name)]
        log_prob, states = viterbi_path(final_models[row["predicted_label"]], sequence)
        start, _ = _observation_bounds(record, region)
        viterbi_samples.append({
            "speaker_id": record.speaker_id, "filename": record.path.name,
            "true_label": record.true_label, "predicted_label": row["predicted_label"],
            "signal": record.samples, "sample_rate": record.sample_rate,
            "observation_start_s": start / record.sample_rate,
            "frame_shift": pipeline_config.frame_shift,
            "frame_length": pipeline_config.frame_length,
            "static_mfcc": sequence[:, :13], "states": states,
            "scores": {label: row[f"loglik_{label}"] for label in LABELS},
        })
        viterbi_rows.append({
            "speaker_id": record.speaker_id, "filename": record.path.name,
            "true_label": record.true_label, "predicted_label": row["predicted_label"],
            "viterbi_log_prob": log_prob,
            "state_sequence": " ".join(str(int(s)) for s in states),
        })
    write_csv(dirs["predictions"] / "viterbi_5_test_samples.csv",
              tuple(viterbi_rows[0]), viterbi_rows)
    plot_viterbi_samples(viterbi_samples, n_states, dirs["figures"] / "viterbi_5_test_samples.png")

    # ---- 5. Bài 2 vs Bài 3.
    comparison, per_file, bai2_run = _bai2_comparison(project_root, predictions, best, accuracy)
    write_csv(dirs["metrics"] / "comparison_bai2_vs_bai3.csv",
              ("exercise", "method", "correct", "total_files", "accuracy_percent"), comparison)
    if per_file:
        write_csv(dirs["metrics"] / "comparison_per_file_bai2_vs_bai3.csv",
                  tuple(per_file[0]), per_file)
    plot_method_comparison(comparison, dirs["figures"] / "comparison_bai2_vs_bai3.png")

    metadata = {
        "dataset": {
            "train_directory": train_root.name,
            "train_speakers": len(train_speakers),
            "train_wav_files": len(train_files),
            "test_directory": test_root.name,
            "test_speakers": len(test_speakers),
            "test_wav_files": len(test_files),
            "sample_rate_hz": pipeline_config.expected_sample_rate,
        },
        "source_bai1_run": bai1_run,
        "compared_bai2_run": bai2_run,
        "segmentation": {
            "source": "latest completed Bài 1 validation metadata (same as Bài 2)",
            "method": bai1_metadata["segmentation"]["method"],
            "threshold_ste": pipeline_config.segmentation_threshold_ste,
            "test_used_for_threshold_selection": False,
        },
        "observation_region": {
            "region": region,
            "description": (
                "whole detected vowel segment" if region == "vowel"
                else "middle third of the detected vowel segment (as in Bài 2)"
            ),
            "min_train_frames": int(min_frames),
        },
        "mfcc": {
            "library": "librosa", "static_coefficients": 13, "n_mels": N_MELS,
            "frame_length_ms": pipeline_config.frame_length_ms,
            "frame_shift_ms": pipeline_config.frame_shift_ms,
            "window": "Hamming", "center": False,
            "dynamic_features": {"26": "13 + delta", "39": "13 + delta + delta-delta"},
            "delta_width_frames": DELTA_WIDTH,
        },
        "hmm": {
            "library": "hmmlearn GMMHMM",
            "topology": "left-to-right (Bakis), a_ii = a_i,i+1 = 0.5 at start",
            "covariance_type": "diag",
            "initialisation": "uniform segmentation of each sequence into states",
            "n_iter_max": HMM_N_ITER, "tol": HMM_TOL, "min_covar": HMM_MIN_COVAR,
            "random_state": HMM_RANDOM_STATE,
            "decision": "argmax over vowels of log P(O | lambda) (Forward)",
        },
        "model_selection": {
            "grid": {"n_mfcc": list(N_MFCC_VALUES), "n_states": list(N_STATES_VALUES),
                     "n_mix": list(N_MIX_VALUES)},
            "method": f"GroupKFold by speaker, {CV_FOLDS} folds, training set only",
            "tie_break": "fewer free parameters, then lower CV std",
            "selected": best,
            "retrained_on": "all training speakers",
            "test_used_for_selection": False,
        },
        "evaluation": test_summary,
        "comparison_bai2_vs_bai3": comparison,
    }
    with (dirs["metrics"] / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False, default=float)
        file.write("\n")

    for row in comparison:
        logging.info("%s: %.2f%% (%d/%d)", row["method"], row["accuracy_percent"],
                     row["correct"], row["total_files"])
    result_root = _publish_latest_result(result_root)
    logging.info("Bài 3 results written to %s", result_root)
    return {"result_root": result_root, "best": best, "test": test_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bài 3: MFCC + GMM-HMM vowel recognition")
    parser.add_argument(
        "--region", choices=OBSERVATION_REGIONS, default=DEFAULT_REGION,
        help="vowel: whole detected vowel (default); stable: middle third as in Bài 2",
    )
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers (-1 = all CPUs)")
    args = parser.parse_args()
    # One BLAS thread per worker keeps the parallel grid search fast.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_pipeline(Path(__file__).resolve().parents[1], args.region, args.jobs)


if __name__ == "__main__":
    main()

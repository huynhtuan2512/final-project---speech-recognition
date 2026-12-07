"""Speaker-independent vowel recognition with librosa MFCC and K-means."""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from src.bai1 import (
    LABELS,
    SEGMENTATION_METHOD,
    DatasetFile,
    PipelineConfig,
    _prepare_record,
    discover_dataset_files,
    find_dataset_split,
)
from src.common.bai2_visualization import (
    plot_kmeans_accuracy,
    plot_kmeans_confusion_matrix,
    plot_mfcc_means,
)
from src.common.evaluation import (
    confusion_matrix,
    per_class_metrics,
    write_confusion_matrix,
    write_csv,
)
from src.features.mfcc_features import N_MFCC, extract_mfcc_frames
from src.models.kmeans_model import (
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    fit_vowel_kmeans,
    predict_nearest_centroid,
)


K_VALUES = (2, 3, 4, 5)
EXPECTED_TRAIN_SPEAKERS = 28
EXPECTED_TRAIN_FILES = 140
EXPECTED_PROTOTYPE_SPEAKERS = 21
EXPECTED_TEST_SPEAKERS = 14
EXPECTED_TEST_FILES = 70

PREDICTION_COLUMNS = (
    "speaker_id",
    "filename",
    "true_label",
    "predicted_label",
    "minimum_distance",
    "nearest_cluster_index",
    "distance_a",
    "distance_e",
    "distance_i",
    "distance_o",
    "distance_u",
    "is_correct",
    "result",
    "k",
    "n_mfcc",
    "n_frames",
    "segment_start_s",
    "segment_end_s",
    "segment_duration_s",
)


@dataclass(frozen=True)
class Bai2Config:
    project_root: Path


def _load_bai1_settings(
    project_root: Path,
) -> tuple[PipelineConfig, tuple[str, ...], str, dict[str, Any]]:
    """Reuse the latest completed Bài 1 STE setup and its fixed 21 speakers."""
    validated_root = project_root / "results" / "bai1" / "validated"
    metadata_paths = sorted(
        validated_root.glob("run_*/metrics/run_metadata.json"),
        key=lambda path: path.parents[1].name,
        reverse=True,
    )
    for metadata_path in metadata_paths:
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        segmentation = metadata.get("segmentation", {})
        validation = metadata.get("validation", {})
        if (
            segmentation.get("method") != SEGMENTATION_METHOD
            or validation.get("test_used_for_parameter_selection") is not False
        ):
            continue

        dataset = metadata["dataset"]
        features = metadata["features"]
        prototype_speakers = tuple(features["prototype_speakers"])
        if len(set(prototype_speakers)) != EXPECTED_PROTOTYPE_SPEAKERS:
            raise ValueError(
                f"Bài 1 metadata must identify exactly "
                f"{EXPECTED_PROTOTYPE_SPEAKERS} prototype speakers"
            )
        if dataset["sample_rate_hz"] != 16_000:
            raise ValueError("Bài 2 requires the Bài 1 setup to use 16 kHz audio")
        if features["prototype_speaker_count"] != EXPECTED_PROTOTYPE_SPEAKERS:
            raise ValueError("Bài 1 prototype speaker count does not match Bài 2")

        pipeline_config = PipelineConfig(
            project_root=project_root,
            expected_sample_rate=int(dataset["sample_rate_hz"]),
            frame_length_ms=float(features["fft_frame_length_ms"]),
            frame_shift_ms=float(features["fft_frame_shift_ms"]),
            segmentation_frame_ms=float(segmentation["frame_ms"]),
            segmentation_threshold_ste=float(
                validation["selected_threshold_ste"]
            ),
            minimum_silence_ms=float(segmentation["minimum_silence_ms"]),
            segmentation_method="ste",
        )
        return (
            pipeline_config,
            prototype_speakers,
            metadata_path.parents[1].name,
            metadata,
        )

    raise FileNotFoundError(
        "No completed Bài 1 STE run with a persisted 21-speaker split was found "
        f"under {validated_root}. Run Bài 1 first."
    )


def _new_result_root(project_root: Path) -> Path:
    result_parent = project_root / "results" / "bai2"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_root = result_parent / f"run_{timestamp}_{uuid4().hex[:8]}"
    result_root.mkdir(parents=True, exist_ok=False)
    return result_root


def _prepare_training_records(
    train_files: list[DatasetFile],
    prototype_speakers: tuple[str, ...],
    config: PipelineConfig,
) -> list[Any]:
    selected_files = [
        record for record in train_files if record.speaker_id in prototype_speakers
    ]
    expected_count = EXPECTED_PROTOTYPE_SPEAKERS * len(LABELS)
    if len(selected_files) != expected_count:
        raise ValueError(
            f"Expected {expected_count} prototype WAVs, found {len(selected_files)}"
        )

    records = []
    errors = []
    for dataset_file in selected_files:
        try:
            records.append(_prepare_record(dataset_file, "train", config))
        except (OSError, ValueError) as error:
            errors.append(
                f"{dataset_file.speaker_id}/{dataset_file.path.name}: {error}"
            )
    if errors:
        raise ValueError(
            "Failed to prepare prototype training audio: " + "; ".join(errors)
        )
    if {record.speaker_id for record in records} != set(prototype_speakers):
        raise RuntimeError("Prepared training records do not contain all 21 speakers")
    return records


def _extract_training_frames(
    records: list[Any],
    config: PipelineConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    frame_lists: dict[str, list[np.ndarray]] = {label: [] for label in LABELS}
    for record in records:
        try:
            frames = extract_mfcc_frames(
                record.stable_samples,
                record.sample_rate,
                config.frame_length,
                config.frame_shift,
                N_MFCC,
            )
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"MFCC extraction failed for training file "
                f"{record.speaker_id}/{record.path.name}: {error}"
            ) from error
        frame_lists[record.true_label].append(frames)

    frames_by_vowel = {}
    means_by_vowel = {}
    counts_by_vowel = {}
    for label in LABELS:
        if not frame_lists[label]:
            raise ValueError(f"No training MFCC frames found for vowel {label!r}")
        frames = np.concatenate(frame_lists[label], axis=0)
        if frames.ndim != 2 or frames.shape[1] != N_MFCC:
            raise RuntimeError(
                f"Training MFCC matrix for {label!r} must have 13 columns"
            )
        frames_by_vowel[label] = frames
        means_by_vowel[label] = np.mean(frames, axis=0)
        counts_by_vowel[label] = int(frames.shape[0])
    return frames_by_vowel, means_by_vowel, counts_by_vowel


def _save_centers(
    path: Path,
    centers_by_vowel: dict[str, np.ndarray],
    labels: tuple[str, ...],
    n_clusters: int,
    random_state: int,
) -> None:
    centers = np.stack([centers_by_vowel[label] for label in labels])
    expected_shape = (len(labels), n_clusters, N_MFCC)
    if centers.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected K-means model shape {centers.shape}; expected {expected_shape}"
        )
    np.savez_compressed(
        path,
        labels=np.asarray(labels),
        centers=centers,
        k=np.int64(n_clusters),
        n_mfcc=np.int64(N_MFCC),
        random_state=np.int64(random_state),
        n_init=np.int64(KMEANS_N_INIT),
    )


def _prepare_test_data(
    test_files: list[DatasetFile],
    config: PipelineConfig,
) -> tuple[list[tuple[Any, np.ndarray]], list[dict[str, str]]]:
    prepared = []
    errors = []
    for dataset_file in test_files:
        try:
            record = _prepare_record(dataset_file, "test", config)
            frames = extract_mfcc_frames(
                record.stable_samples,
                record.sample_rate,
                config.frame_length,
                config.frame_shift,
                N_MFCC,
            )
            prepared.append((record, frames))
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(
                {
                    "speaker_id": dataset_file.speaker_id,
                    "filename": dataset_file.path.name,
                    "stage": "segmentation_or_mfcc",
                    "error": str(error),
                }
            )
    return prepared, errors


def _prediction_row(
    record: Any,
    frames: np.ndarray,
    centers_by_vowel: dict[str, np.ndarray],
    n_clusters: int,
) -> dict[str, Any]:
    feature = np.mean(frames, axis=0)
    predicted_label, minimum_distance, cluster_index, distances = (
        predict_nearest_centroid(feature, centers_by_vowel, LABELS)
    )
    is_correct = predicted_label == record.true_label
    return {
        "speaker_id": record.speaker_id,
        "filename": record.path.name,
        "true_label": record.true_label,
        "predicted_label": predicted_label,
        "minimum_distance": minimum_distance,
        "nearest_cluster_index": cluster_index,
        **{f"distance_{label}": distances[label] for label in LABELS},
        "is_correct": is_correct,
        "result": "Đúng" if is_correct else "Sai",
        "k": n_clusters,
        "n_mfcc": N_MFCC,
        "n_frames": int(frames.shape[0]),
        "segment_start_s": record.segment.start_sample / record.sample_rate,
        "segment_end_s": record.segment.end_sample / record.sample_rate,
        "segment_duration_s": (
            record.segment.end_sample - record.segment.start_sample
        )
        / record.sample_rate,
    }


def run_pipeline(config: Bai2Config) -> dict[int, list[dict[str, Any]]]:
    pipeline_config, prototype_speakers, bai1_run, bai1_metadata = (
        _load_bai1_settings(config.project_root)
    )
    dataset_root = config.project_root / "datasets" / "vowels"
    train_root = find_dataset_split(dataset_root, "train")
    train_files = discover_dataset_files(train_root)
    train_speakers = {record.speaker_id for record in train_files}
    if (
        len(train_speakers) != EXPECTED_TRAIN_SPEAKERS
        or len(train_files) != EXPECTED_TRAIN_FILES
    ):
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SPEAKERS} training speakers and "
            f"{EXPECTED_TRAIN_FILES} WAVs; found {len(train_speakers)} and "
            f"{len(train_files)}"
        )
    if not set(prototype_speakers).issubset(train_speakers):
        raise ValueError("Bài 1 prototype speakers are missing from the train split")

    training_records = _prepare_training_records(
        train_files,
        prototype_speakers,
        pipeline_config,
    )
    frames_by_vowel, means_by_vowel, frame_counts = _extract_training_frames(
        training_records,
        pipeline_config,
    )

    centers_by_k: dict[int, dict[str, np.ndarray]] = {}
    for n_clusters in K_VALUES:
        centers_by_k[n_clusters] = fit_vowel_kmeans(
            frames_by_vowel,
            LABELS,
            n_clusters,
            KMEANS_RANDOM_STATE,
        )

    result_root = _new_result_root(config.project_root)
    model_dir = result_root / "models"
    prediction_dir = result_root / "predictions"
    metrics_dir = result_root / "metrics"
    figure_dir = result_root / "figures"
    for directory in (model_dir, prediction_dir, metrics_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for n_clusters, centers_by_vowel in centers_by_k.items():
        _save_centers(
            model_dir / f"kmeans_k{n_clusters}.npz",
            centers_by_vowel,
            LABELS,
            n_clusters,
            KMEANS_RANDOM_STATE,
        )
    plot_mfcc_means(
        means_by_vowel,
        LABELS,
        figure_dir / "mfcc_mean_by_vowel.png",
    )

    # K-means is fully trained before test files are discovered or loaded.
    test_root = find_dataset_split(dataset_root, "test")
    test_files = discover_dataset_files(test_root)
    test_speakers = {record.speaker_id for record in test_files}
    if (
        len(test_speakers) != EXPECTED_TEST_SPEAKERS
        or len(test_files) != EXPECTED_TEST_FILES
    ):
        raise ValueError(
            f"Expected {EXPECTED_TEST_SPEAKERS} test speakers and "
            f"{EXPECTED_TEST_FILES} WAVs; found {len(test_speakers)} and "
            f"{len(test_files)}"
        )
    overlap = set(prototype_speakers) & test_speakers
    if overlap:
        raise ValueError(f"Prototype/test speaker leakage detected: {sorted(overlap)}")

    test_records, test_errors = _prepare_test_data(test_files, pipeline_config)
    write_csv(
        metrics_dir / "test_errors.csv",
        ("speaker_id", "filename", "stage", "error"),
        test_errors,
    )

    predictions_by_k: dict[int, list[dict[str, Any]]] = {}
    summary_rows = []
    for n_clusters, centers_by_vowel in centers_by_k.items():
        predictions = [
            _prediction_row(record, frames, centers_by_vowel, n_clusters)
            for record, frames in test_records
        ]
        predictions_by_k[n_clusters] = predictions
        write_csv(
            prediction_dir / f"predictions_k{n_clusters}.csv",
            PREDICTION_COLUMNS,
            predictions,
        )
        correct = sum(bool(row["is_correct"]) for row in predictions)
        total_files = len(test_files)
        summary_rows.append(
            {
                "k": n_clusters,
                "correct": correct,
                "total_files": total_files,
                "evaluated_files": len(predictions),
                "error_count": len(test_errors),
                "accuracy_percent": 100.0 * correct / total_files,
            }
        )
        write_csv(
            metrics_dir / f"misclassified_k{n_clusters}.csv",
            PREDICTION_COLUMNS,
            [row for row in predictions if not row["is_correct"]],
        )

    write_csv(
        metrics_dir / "accuracy_by_k.csv",
        (
            "k",
            "correct",
            "total_files",
            "evaluated_files",
            "error_count",
            "accuracy_percent",
        ),
        summary_rows,
    )
    best_k = min(
        summary_rows,
        key=lambda row: (-row["accuracy_percent"], row["k"]),
    )["k"]
    best_predictions = predictions_by_k[best_k]
    best_confusion = confusion_matrix(best_predictions, LABELS)
    write_confusion_matrix(
        metrics_dir / "confusion_matrix_best.csv",
        best_confusion,
        LABELS,
    )
    write_csv(
        metrics_dir / "per_class_metrics_best.csv",
        ("label", "precision", "recall", "f1_score", "support"),
        per_class_metrics(best_confusion, LABELS),
    )
    plot_kmeans_confusion_matrix(
        best_confusion,
        LABELS,
        best_k,
        figure_dir / "confusion_matrix_best.png",
    )
    plot_kmeans_accuracy(summary_rows, figure_dir / "accuracy_by_k.png")

    segmentation = bai1_metadata["segmentation"]
    metadata = {
        "dataset": {
            "train_directory": train_root.name,
            "train_speakers_total": len(train_speakers),
            "train_wav_files_total": len(train_files),
            "prototype_speaker_count": len(prototype_speakers),
            "prototype_speakers": sorted(prototype_speakers),
            "test_directory": test_root.name,
            "test_speakers": len(test_speakers),
            "test_wav_files": len(test_files),
            "sample_rate_hz": pipeline_config.expected_sample_rate,
        },
        "source_bai1_run": bai1_run,
        "segmentation": {
            "source": "latest completed Bài 1 validation metadata",
            "method": segmentation["method"],
            "threshold_ste": pipeline_config.segmentation_threshold_ste,
            "frame_ms": pipeline_config.segmentation_frame_ms,
            "minimum_silence_ms": pipeline_config.minimum_silence_ms,
            "stable_region": "middle third of detected vowel interval",
        },
        "mfcc": {
            "library": "librosa",
            "n_mfcc": N_MFCC,
            "n_mels": 40,
            "frame_length_ms": pipeline_config.frame_length_ms,
            "frame_length_samples": pipeline_config.frame_length,
            "frame_shift_ms": pipeline_config.frame_shift_ms,
            "frame_shift_samples": pipeline_config.frame_shift,
            "window": "Hamming",
            "center": False,
            "training_frame_counts_by_vowel": frame_counts,
            "test_vector": "mean of the 13 MFCC values over stable-region frames",
        },
        "kmeans": {
            "k_values": list(K_VALUES),
            "fit_scope": "independent model for each vowel using train frames only",
            "random_state": KMEANS_RANDOM_STATE,
            "n_init": KMEANS_N_INIT,
            "algorithm": "lloyd",
            "distance": "Euclidean",
            "test_used_for_fitting": False,
        },
        "evaluation": {
            "best_k_for_confusion_matrix": best_k,
            "confusion_matrix_uses_valid_predictions_only": True,
            "summary": summary_rows,
        },
    }
    with (metrics_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    for row in summary_rows:
        logging.info(
            "K=%d: %d/%d correct (%.2f%%); evaluated=%d, errors=%d",
            row["k"],
            row["correct"],
            row["total_files"],
            row["accuracy_percent"],
            row["evaluated_files"],
            row["error_count"],
        )
    logging.info("Best K for confusion-matrix reporting: %d", best_k)
    logging.info("Bài 2 results written to %s", result_root)
    return predictions_by_k


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    project_root = Path(__file__).resolve().parents[1]
    run_pipeline(Bai2Config(project_root=project_root))


if __name__ == "__main__":
    main()

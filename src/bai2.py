"""Speaker-independent vowel recognition with librosa MFCC and K-means."""

import json
import logging
import shutil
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
    plot_kmeans_clusters_2d,
    plot_kmeans_confusion_matrix,
    plot_mfcc_2d_by_vowel,
    plot_mfcc_distributions,
    plot_mfcc_heatmaps,
    plot_mfcc_means,
    plot_segmentation_examples,
    plot_vowel_accuracy,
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

BASIC_PREDICTION_COLUMNS = (
    "speaker_id",
    "filename",
    "true_label",
    "predicted_label",
    "minimum_distance",
    "distance_a",
    "distance_e",
    "distance_i",
    "distance_o",
    "distance_u",
    "is_correct",
    "result",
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
    """Reuse the latest Bài 1 train-derived STE settings and all template speakers."""
    metadata_path = (
        project_root
        / "results"
        / "bai1"
        / "latest"
        / "metrics"
        / "run_metadata.json"
    )
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Bài 1 latest metadata was not found at "
            f"{metadata_path}. Run Bài 1 first."
        )

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    dataset = metadata["dataset"]
    features = metadata["features"]
    parameters = metadata["parameters"]
    segmentation = metadata["segmentation"]
    if (
        dataset.get("train_speakers") != EXPECTED_TRAIN_SPEAKERS
        or dataset.get("train_wav_files") != EXPECTED_TRAIN_FILES
    ):
        raise ValueError(
            "Bài 1 metadata must describe all 28 training speakers and 140 WAVs"
        )
    if dataset.get("sample_rate_hz") != 16_000:
        raise ValueError("Bài 2 requires the Bài 1 setup to use 16 kHz audio")
    if segmentation.get("method") != SEGMENTATION_METHOD:
        raise ValueError(
            "Bài 1 metadata uses an unsupported segmentation method: "
            f"{segmentation.get('method')!r}"
        )

    training_speakers = tuple(features.get("template_speakers", ()))
    if (
        len(training_speakers) != EXPECTED_TRAIN_SPEAKERS
        or len(set(training_speakers)) != EXPECTED_TRAIN_SPEAKERS
        or features.get("template_speaker_count") != EXPECTED_TRAIN_SPEAKERS
        or parameters.get("training_speakers_used_for_templates")
        != EXPECTED_TRAIN_SPEAKERS
        or parameters.get("held_out_training_speakers") != 0
    ):
        raise ValueError(
            "Bài 1 metadata must confirm that all 28 training speakers "
            "were used for the final templates"
        )

    if "segmentation_threshold_ste" not in parameters:
        raise ValueError("Bài 1 metadata is missing its train-derived STE threshold")
    threshold_method = parameters.get("segmentation_threshold_method")
    if not isinstance(threshold_method, str) or not threshold_method.strip():
        raise ValueError(
            "Bài 1 metadata is missing its STE threshold calculation method"
        )
    selected_threshold_ste = float(parameters["segmentation_threshold_ste"])
    if not np.isfinite(selected_threshold_ste) or selected_threshold_ste < 0:
        raise ValueError("Bài 1 metadata contains an invalid STE threshold")

    pipeline_config = PipelineConfig(
        project_root=project_root,
        expected_sample_rate=int(dataset["sample_rate_hz"]),
        frame_length_ms=float(features["fft_frame_length_ms"]),
        frame_shift_ms=float(features["fft_frame_shift_ms"]),
        segmentation_frame_ms=float(segmentation["frame_ms"]),
        segmentation_threshold_ste=selected_threshold_ste,
        minimum_silence_ms=float(segmentation["minimum_silence_ms"]),
        segmentation_method="ste",
    )
    return pipeline_config, tuple(sorted(training_speakers)), "latest", metadata


def _new_result_root(project_root: Path) -> Path:
    result_parent = project_root / "results" / "bai2"
    result_parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_root = result_parent / f"run_{timestamp}_{uuid4().hex[:8]}"
    result_root.mkdir(parents=True, exist_ok=False)
    return result_root


def _publish_latest_result(result_root: Path) -> Path:
    result_parent = result_root.parent
    latest_root = result_parent / "latest"
    if latest_root.is_symlink() or (
        latest_root.exists() and not latest_root.is_dir()
    ):
        raise ValueError(f"Bài 2 latest result path is not a directory: {latest_root}")

    backup_root = result_parent / f".latest_backup_{uuid4().hex[:8]}"
    if latest_root.exists():
        latest_root.rename(backup_root)
    try:
        result_root.rename(latest_root)
    except OSError:
        if backup_root.exists():
            backup_root.rename(latest_root)
        raise

    if backup_root.exists():
        shutil.rmtree(backup_root)
    return latest_root


def _prepare_training_records(
    train_files: list[DatasetFile],
    expected_training_speakers: tuple[str, ...],
    config: PipelineConfig,
) -> list[Any]:
    training_speakers = {record.speaker_id for record in train_files}
    if training_speakers != set(expected_training_speakers):
        raise ValueError("Current training speakers do not match Bài 1 metadata")
    if len(train_files) != EXPECTED_TRAIN_FILES:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_FILES} training WAVs, found {len(train_files)}"
        )

    records = []
    errors = []
    for dataset_file in train_files:
        try:
            records.append(_prepare_record(dataset_file, "train", config))
        except (OSError, ValueError) as error:
            errors.append(
                f"{dataset_file.speaker_id}/{dataset_file.path.name}: {error}"
            )
    if errors:
        raise ValueError(
            "Failed to prepare training audio: " + "; ".join(errors)
        )
    if (
        len(records) != EXPECTED_TRAIN_FILES
        or {record.speaker_id for record in records} != training_speakers
    ):
        raise RuntimeError("Prepared records do not contain all training WAVs")
    return records


def _extract_training_frames(
    records: list[Any],
    config: PipelineConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    frame_lists: dict[str, list[np.ndarray]] = {label: [] for label in LABELS}
    speaker_means: dict[str, dict[str, np.ndarray]] = {
        label: {} for label in LABELS
    }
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
        if record.speaker_id in speaker_means[record.true_label]:
            raise ValueError(
                f"Duplicate training feature for {record.speaker_id}/"
                f"{record.true_label}"
            )
        speaker_means[record.true_label][record.speaker_id] = np.mean(
            frames,
            axis=0,
        )

    frames_by_vowel = {}
    means_by_vowel = {}
    counts_by_vowel = {}
    expected_speakers = {record.speaker_id for record in records}
    if len(expected_speakers) != EXPECTED_TRAIN_SPEAKERS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SPEAKERS} training speakers, "
            f"found {len(expected_speakers)}"
        )
    for label in LABELS:
        if not frame_lists[label]:
            raise ValueError(f"No training MFCC frames found for vowel {label!r}")
        if set(speaker_means[label]) != expected_speakers:
            raise ValueError(
                f"Training MFCC means for {label!r} do not cover all speakers"
            )
        frames = np.concatenate(frame_lists[label], axis=0)
        if frames.ndim != 2 or frames.shape[1] != N_MFCC:
            raise RuntimeError(
                f"Training MFCC matrix for {label!r} must have 13 columns"
            )
        frames_by_vowel[label] = frames
        means_by_vowel[label] = np.mean(
            np.stack(
                [speaker_means[label][speaker] for speaker in sorted(expected_speakers)]
            ),
            axis=0,
        )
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


def _basic_prediction_row(
    record: Any,
    frames: np.ndarray,
    means_by_vowel: dict[str, np.ndarray],
) -> dict[str, Any]:
    feature = np.mean(frames, axis=0)
    centers_by_vowel = {
        label: means_by_vowel[label][np.newaxis, :]
        for label in LABELS
    }
    predicted_label, minimum_distance, _, distances = predict_nearest_centroid(
        feature,
        centers_by_vowel,
        LABELS,
    )
    is_correct = predicted_label == record.true_label
    return {
        "speaker_id": record.speaker_id,
        "filename": record.path.name,
        "true_label": record.true_label,
        "predicted_label": predicted_label,
        "minimum_distance": minimum_distance,
        **{f"distance_{label}": distances[label] for label in LABELS},
        "is_correct": is_correct,
        "result": "Đúng" if is_correct else "Sai",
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
    pipeline_config, metadata_train_speakers, bai1_run, bai1_metadata = (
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
    if train_speakers != set(metadata_train_speakers):
        raise ValueError("Current training speakers do not match Bài 1 metadata")

    training_records = _prepare_training_records(
        train_files,
        metadata_train_speakers,
        pipeline_config,
    )
    representative_records = {}
    for record in training_records:
        representative_records.setdefault(record.true_label, record)
    frames_by_vowel, means_by_vowel, frame_counts = _extract_training_frames(
        training_records,
        pipeline_config,
    )
    representative_frames = {
        label: extract_mfcc_frames(
            record.stable_samples,
            record.sample_rate,
            pipeline_config.frame_length,
            pipeline_config.frame_shift,
            N_MFCC,
        )
        for label, record in representative_records.items()
    }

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
    plot_mfcc_2d_by_vowel(
        frames_by_vowel,
        LABELS,
        figure_dir / "mfcc_2d_training_scatter.png",
    )
    plot_mfcc_distributions(
        frames_by_vowel,
        LABELS,
        figure_dir / "mfcc_coefficient_distributions.png",
    )
    plot_mfcc_heatmaps(
        representative_frames,
        LABELS,
        figure_dir / "mfcc_heatmaps_representative_files.png",
    )
    plot_segmentation_examples(
        representative_records,
        LABELS,
        figure_dir / "segmentation_examples.png",
    )
    for n_clusters, centers_by_vowel in centers_by_k.items():
        plot_kmeans_clusters_2d(
            frames_by_vowel,
            centers_by_vowel,
            LABELS,
            n_clusters,
            figure_dir / f"kmeans_clusters_2d_k{n_clusters}.png",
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
    overlap = train_speakers & test_speakers
    if overlap:
        raise ValueError(f"Train/test speaker leakage detected: {sorted(overlap)}")

    test_records, test_errors = _prepare_test_data(test_files, pipeline_config)
    write_csv(
        metrics_dir / "test_errors.csv",
        ("speaker_id", "filename", "stage", "error"),
        test_errors,
    )

    basic_predictions = [
        _basic_prediction_row(record, frames, means_by_vowel)
        for record, frames in test_records
    ]
    write_csv(
        prediction_dir / "basic_mean_prototype.csv",
        BASIC_PREDICTION_COLUMNS,
        basic_predictions,
    )
    basic_correct = sum(bool(row["is_correct"]) for row in basic_predictions)
    basic_accuracy = {
        "model": "mean MFCC per speaker, then mean of 28 speaker vectors",
        "correct": basic_correct,
        "total_files": len(test_files),
        "evaluated_files": len(basic_predictions),
        "error_count": len(test_errors),
        "accuracy_percent": 100.0 * basic_correct / len(test_files),
    }
    write_csv(
        metrics_dir / "basic_model_accuracy.csv",
        (
            "model",
            "correct",
            "total_files",
            "evaluated_files",
            "error_count",
            "accuracy_percent",
        ),
        [basic_accuracy],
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
    plot_vowel_accuracy(
        best_confusion,
        LABELS,
        figure_dir / "per_vowel_accuracy_best.png",
    )
    plot_kmeans_accuracy(summary_rows, figure_dir / "accuracy_by_k.png")

    segmentation = bai1_metadata["segmentation"]
    bai1_parameters = bai1_metadata["parameters"]
    metadata = {
        "dataset": {
            "train_directory": train_root.name,
            "train_speakers_total": len(train_speakers),
            "train_wav_files_total": len(train_files),
            "training_speakers": sorted(train_speakers),
            "test_directory": test_root.name,
            "test_speakers": len(test_speakers),
            "test_wav_files": len(test_files),
            "sample_rate_hz": pipeline_config.expected_sample_rate,
        },
        "source_bai1_run": bai1_run,
        "segmentation": {
            "source": "results/bai1/latest/metrics/run_metadata.json",
            "method": segmentation["method"],
            "threshold_ste": pipeline_config.segmentation_threshold_ste,
            "threshold_selection_method": bai1_parameters[
                "segmentation_threshold_method"
            ],
            "threshold_calibration_data": "all training WAVs",
            "test_used_for_threshold_selection": False,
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
            "basic_template_averaging": (
                "mean frames per speaker and vowel, then mean of 28 speakers"
            ),
            "test_vector": "mean of the 13 MFCC values over stable-region frames",
        },
        "visualizations": {
            "mfcc_2d_scatter": {
                "file": "figures/mfcc_2d_training_scatter.png",
                "data": "training stable-region MFCC frames only",
                "coefficients_1_based": [2, 3],
            },
            "additional_figures": [
                "figures/mfcc_coefficient_distributions.png",
                "figures/mfcc_heatmaps_representative_files.png",
                "figures/segmentation_examples.png",
                *[
                    f"figures/kmeans_clusters_2d_k{k}.png"
                    for k in K_VALUES
                ],
                "figures/per_vowel_accuracy_best.png",
            ],
        },
        "kmeans": {
            "k_values": list(K_VALUES),
            "fit_scope": "independent model for each vowel using train frames only",
            "random_state": KMEANS_RANDOM_STATE,
            "n_init": KMEANS_N_INIT,
            "algorithm": "lloyd",
            "distance": "Euclidean",
            "training_speaker_count": len(train_speakers),
            "test_used_for_fitting": False,
        },
        "evaluation": {
            "basic_model": basic_accuracy,
            "best_k_for_confusion_matrix": best_k,
            "confusion_matrix_uses_valid_predictions_only": True,
            "summary": summary_rows,
        },
    }
    with (metrics_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    result_root = _publish_latest_result(result_root)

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
    logging.info(
        "Basic mean-prototype model: %d/%d correct (%.2f%%); evaluated=%d, errors=%d",
        basic_accuracy["correct"],
        basic_accuracy["total_files"],
        basic_accuracy["accuracy_percent"],
        basic_accuracy["evaluated_files"],
        basic_accuracy["error_count"],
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

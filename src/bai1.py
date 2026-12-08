"""Run the speaker-independent vowel recognition experiment using FFT templates."""

import csv
import json
import logging
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from src.common.audio_loader import AudioSignal, load_audio
from src.common.evaluation import (
    PREDICTION_COLUMNS,
    accuracy,
    confusion_matrix,
    per_class_metrics,
    write_confusion_matrix,
    write_csv,
)
from src.common.preprocessing import center_third
from src.common.segmentation import (
    SpeechSegment,
    detect_vowel_segment,
    detect_vowel_segment_ste,
    short_time_energy,
)
from src.common.visualization import (
    plot_accuracy_comparison,
    plot_confusion_matrix,
    plot_euclidean_distances,
    plot_fft_bin_scatter,
    plot_fft_templates,
    plot_per_class_accuracy,
    plot_pca_features,
    plot_ste_segmentation_diagnostics,
    plot_template_variability,
    plot_training_ste_histogram,
    plot_spectrogram,
)
from src.features.fft_features import mean_fft_feature
from src.models.euclidean import build_templates, predict_label


LABELS = ("a", "e", "i", "o", "u")
N_FFT_VALUES = (512, 1024, 2048)
BASELINE_SEGMENTATION_THRESHOLD_DB = -25.0
VALIDATION_FOLDS = 5
VALIDATION_SEED = 42
SEGMENTATION_METHOD = "linear-ste-longest-run-minimum-silence-300ms"
SEGMENTATION_STATUS = "otsu-threshold-from-training-ste"


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    expected_sample_rate: int = 16_000
    frame_length_ms: float = 25.0
    frame_shift_ms: float = 10.0
    segmentation_frame_ms: float = 25.0
    segmentation_threshold_db: float = BASELINE_SEGMENTATION_THRESHOLD_DB
    segmentation_threshold_ste: float = 0.001
    minimum_silence_ms: float = 300.0
    segmentation_method: str = "ste"
    spectrum_normalization: str = "none"

    @property
    def frame_length(self) -> int:
        return round(self.expected_sample_rate * self.frame_length_ms / 1000)

    @property
    def frame_shift(self) -> int:
        return round(self.expected_sample_rate * self.frame_shift_ms / 1000)


@dataclass(frozen=True)
class DatasetFile:
    speaker_id: str
    path: Path
    true_label: str


@dataclass(frozen=True)
class PreparedRecord:
    split: str
    speaker_id: str
    path: Path
    true_label: str
    samples: np.ndarray
    sample_rate: int
    original_channels: int
    segment: SpeechSegment
    stable_start_sample: int
    stable_end_sample: int
    stable_samples: np.ndarray
    frame_count: int


def _directory_has_wavs(path: Path) -> bool:
    return path.is_dir() and any(path.glob("*/*.wav"))


def find_dataset_split(dataset_root: Path, split: str) -> Path:
    """Find a populated conventional or renamed train/test split directory."""
    candidates = {
        "train": ("NguyenAmHuanLuyen-16k", "NguyenAmHuanLuyen", "train", "training"),
        "test": ("NguyenAmKiemThu-16k", "NguyenAmKiemThu", "test", "testing"),
    }
    if split not in candidates:
        raise ValueError(f"Unknown dataset split: {split!r}")

    for name in candidates[split]:
        path = dataset_root / name
        if _directory_has_wavs(path):
            return path
    expected_names = ", ".join(candidates[split])
    raise FileNotFoundError(
        f"No populated {split} split found under {dataset_root}. "
        f"Expected one of: {expected_names}"
    )


def discover_dataset_files(split_root: Path) -> list[DatasetFile]:
    """Validate each speaker folder and return one WAV path per required vowel."""
    speaker_dirs = sorted(path for path in split_root.iterdir() if path.is_dir())
    if not speaker_dirs:
        raise ValueError(f"No speaker directories found in {split_root}")

    records: list[DatasetFile] = []
    for speaker_dir in speaker_dirs:
        wav_files = [
            path
            for path in speaker_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        ]
        if not wav_files:
            raise ValueError(f"Speaker folder contains no WAV files: {speaker_dir}")

        by_label: dict[str, Path] = {}
        unexpected = []
        for path in wav_files:
            label = path.stem.lower()
            if label not in LABELS:
                unexpected.append(path.name)
            elif label in by_label:
                raise ValueError(f"Duplicate vowel WAV for {speaker_dir.name}: {label}")
            else:
                by_label[label] = path

        missing = [label for label in LABELS if label not in by_label]
        if missing or unexpected:
            raise ValueError(
                f"Invalid WAV set for speaker {speaker_dir.name} in {split_root}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        records.extend(
            DatasetFile(speaker_dir.name, by_label[label], label) for label in LABELS
        )

    return records


def _prepare_record(
    dataset_file: DatasetFile,
    split_name: str,
    config: PipelineConfig,
    audio: AudioSignal | None = None,
) -> PreparedRecord:
    if audio is None:
        audio = load_audio(dataset_file.path, config.expected_sample_rate)
    if config.segmentation_method == "ste":
        segment = detect_vowel_segment_ste(
            audio.samples,
            audio.sample_rate,
            config.segmentation_threshold_ste,
            config.segmentation_frame_ms,
            config.minimum_silence_ms,
        )
    elif config.segmentation_method == "relative_rms":
        segment = detect_vowel_segment(
            audio.samples,
            audio.sample_rate,
            config.segmentation_frame_ms,
            config.segmentation_threshold_db,
        )
    else:
        raise ValueError(f"Unknown segmentation method: {config.segmentation_method!r}")
    segment_samples = audio.samples[segment.start_sample : segment.end_sample]
    middle, local_start, local_end = center_third(segment_samples)
    if middle.size < config.frame_length:
        raise ValueError(
            f"Stable middle third has {middle.size} samples, shorter than "
            f"the {config.frame_length}-sample FFT frame"
        )
    frame_count = 1 + (middle.size - config.frame_length) // config.frame_shift
    return PreparedRecord(
        split=split_name,
        speaker_id=dataset_file.speaker_id,
        path=dataset_file.path,
        true_label=dataset_file.true_label,
        samples=audio.samples,
        sample_rate=audio.sample_rate,
        original_channels=audio.original_channels,
        segment=segment,
        stable_start_sample=segment.start_sample + local_start,
        stable_end_sample=segment.start_sample + local_end,
        stable_samples=middle,
        frame_count=frame_count,
    )


def _prepare_records_with_errors(
    files: list[DatasetFile],
    split_name: str,
    config: PipelineConfig,
    audio_cache: dict[Path, AudioSignal] | None = None,
) -> tuple[list[PreparedRecord], list[dict[str, str]]]:
    """Prepare every file and retain explicit errors rather than dropping records."""
    records = []
    errors = []
    for dataset_file in files:
        try:
            audio = None
            if audio_cache is not None:
                audio = audio_cache.get(dataset_file.path)
                if audio is None:
                    audio = load_audio(
                        dataset_file.path,
                        config.expected_sample_rate,
                    )
                    audio_cache[dataset_file.path] = audio
            records.append(
                _prepare_record(dataset_file, split_name, config, audio)
            )
        except (OSError, ValueError) as error:
            errors.append(
                {
                    "split": split_name,
                    "speaker_id": dataset_file.speaker_id,
                    "filename": dataset_file.path.name,
                    "threshold_db": config.segmentation_threshold_db,
                    "error": str(error),
                }
            )
    return records, errors


def prepare_records(
    files: list[DatasetFile],
    split_name: str,
    config: PipelineConfig,
) -> list[PreparedRecord]:
    """Prepare every WAV or fail explicitly with the affected paths."""
    records, errors = _prepare_records_with_errors(files, split_name, config)
    if errors:
        details = "; ".join(
            f"{row['speaker_id']}/{row['filename']}: {row['error']}" for row in errors
        )
        raise ValueError(f"Failed to prepare {len(errors)} {split_name} WAV file(s): {details}")
    return records


def _segment_rows(
    records: list[PreparedRecord],
    n_fft: int,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        rows.append(
            {
                "n_fft": n_fft,
                "split": record.split,
                "speaker_id": record.speaker_id,
                "filename": record.path.name,
                "vowel_start_s": record.segment.start_sample / record.sample_rate,
                "vowel_end_s": record.segment.end_sample / record.sample_rate,
                "vowel_duration_s": (
                    record.segment.end_sample - record.segment.start_sample
                )
                / record.sample_rate,
                "stable_start_s": record.stable_start_sample / record.sample_rate,
                "stable_end_s": record.stable_end_sample / record.sample_rate,
                "frame_count": record.frame_count,
                "segmentation_method": config.segmentation_method,
                "segmentation_threshold_ste": record.segment.threshold_ste,
                "minimum_silence_ms": config.minimum_silence_ms,
                "relative_threshold_db": 20.0
                * np.log10(
                    record.segment.threshold_rms / record.segment.peak_frame_rms
                ),
                "threshold_rms": record.segment.threshold_rms,
            }
        )
    return rows


def _extract_speaker_features(
    records: list[PreparedRecord],
    n_fft: int,
    config: PipelineConfig,
) -> dict[str, dict[str, np.ndarray]]:
    speaker_features: dict[str, dict[str, np.ndarray]] = {}
    for record in records:
        features = mean_fft_feature(
            record.stable_samples,
            config.frame_length,
            config.frame_shift,
            n_fft,
            config.spectrum_normalization,
        )
        labels_for_speaker = speaker_features.setdefault(record.speaker_id, {})
        if record.true_label in labels_for_speaker:
            raise ValueError(
                f"Duplicate {record.true_label!r} training feature for "
                f"speaker {record.speaker_id}"
            )
        labels_for_speaker[record.true_label] = features
    return speaker_features


def _templates_from_speaker_features(
    speaker_features: dict[str, dict[str, np.ndarray]],
    speakers: list[str],
) -> dict[str, np.ndarray]:
    if not speakers:
        raise ValueError("No training speakers were selected for template creation")
    for speaker in speakers:
        missing = [label for label in LABELS if label not in speaker_features[speaker]]
        if missing:
            raise ValueError(f"Training speaker {speaker} is missing labels: {missing}")

    per_label = {
        label: [speaker_features[speaker][label] for speaker in sorted(speakers)]
        for label in LABELS
    }
    return build_templates(per_label, LABELS)


def _predict_records(
    records: list[PreparedRecord],
    templates: dict[str, np.ndarray],
    n_fft: int,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        feature = mean_fft_feature(
            record.stable_samples,
            config.frame_length,
            config.frame_shift,
            n_fft,
            config.spectrum_normalization,
        )
        prediction, distances = predict_label(feature, templates, LABELS)
        rows.append(
            {
                "speaker_id": record.speaker_id,
                "filename": record.path.name,
                "true_label": record.true_label,
                "predicted_label": prediction,
                **{f"distance_{label}": distances[label] for label in LABELS},
                "is_correct": prediction == record.true_label,
                "result": "Đúng" if prediction == record.true_label else "Sai",
                "n_fft": n_fft,
                "n_frames": record.frame_count,
                "segment_start_s": record.segment.start_sample / record.sample_rate,
                "segment_end_s": record.segment.end_sample / record.sample_rate,
                "segment_duration_s": (
                    record.segment.end_sample - record.segment.start_sample
                )
                / record.sample_rate,
                "segmentation_method": config.segmentation_method,
                "threshold_ste": (
                    record.segment.threshold_ste
                    if record.segment.threshold_ste is not None
                    else ""
                ),
                "threshold_db": 20.0
                * np.log10(
                    record.segment.threshold_rms / record.segment.peak_frame_rms
                ),
                "spectrum_normalization": config.spectrum_normalization,
            }
        )
    return rows


def _speaker_folds(
    speakers: list[str],
    n_splits: int,
    seed: int,
) -> list[set[str]]:
    if n_splits < 2 or n_splits > len(speakers):
        raise ValueError("Validation fold count must be between 2 and speaker count")
    if len(set(speakers)) != len(speakers):
        raise ValueError("Speaker IDs must be unique when constructing folds")

    speaker_array = np.asarray(sorted(speakers), dtype=object)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [
        set(speaker_array[validation_indices].tolist())
        for _, validation_indices in splitter.split(
            speaker_array,
            groups=speaker_array,
        )
    ]
    if set.union(*folds) != set(speakers):
        raise RuntimeError("Speaker folds do not cover the full training speaker set")
    if sum(len(fold) for fold in folds) != len(speakers):
        raise RuntimeError("A speaker appears in more than one validation fold")
    if any(not fold for fold in folds):
        raise RuntimeError("A validation fold contains no speakers")
    return folds


def _otsu_ste_threshold(ste_values: np.ndarray, bins: int = 256) -> float:
    """Estimate an STE boundary by Otsu thresholding its log-domain histogram."""
    ste_values = np.asarray(ste_values, dtype=np.float64)
    if ste_values.ndim != 1 or ste_values.size == 0:
        raise ValueError("Training STE values must be a non-empty one-dimensional array")
    if not np.isfinite(ste_values).all() or np.any(ste_values < 0):
        raise ValueError("Training STE values must be finite and non-negative")
    positive_values = ste_values[ste_values > 0]
    if positive_values.size == 0:
        raise ValueError("Cannot estimate an STE threshold without positive energy")
    maximum = float(np.max(positive_values))
    minimum_positive = float(np.min(positive_values))
    if maximum <= minimum_positive and not np.any(ste_values == 0):
        raise ValueError("Cannot estimate an STE threshold from a constant distribution")

    floor = minimum_positive / 10.0
    log_ste_values = np.log10(np.maximum(ste_values, floor))
    log_minimum = float(np.min(log_ste_values))
    log_maximum = float(np.max(log_ste_values))
    if log_maximum <= log_minimum:
        raise ValueError("Cannot estimate an STE threshold from a constant distribution")
    counts, bin_edges = np.histogram(
        log_ste_values,
        bins=bins,
        range=(log_minimum, log_maximum),
    )
    probabilities = counts.astype(np.float64) / log_ste_values.size
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    cumulative_probability = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * bin_centers)
    total_mean = cumulative_mean[-1]
    denominator = cumulative_probability * (1.0 - cumulative_probability)
    between_class_variance = np.zeros_like(denominator)
    valid = denominator > 0
    between_class_variance[valid] = (
        (total_mean * cumulative_probability[valid] - cumulative_mean[valid]) ** 2
        / denominator[valid]
    )
    threshold_index = int(np.argmax(between_class_variance))
    threshold = float(10.0 ** bin_edges[threshold_index + 1])
    if not np.isfinite(threshold) or threshold <= 0 or threshold >= maximum:
        raise ValueError("Training STE histogram did not yield a usable threshold")
    return threshold


def _training_ste_threshold(
    train_files: list[DatasetFile],
    config: PipelineConfig,
    audio_cache: dict[Path, AudioSignal],
) -> tuple[float, np.ndarray]:
    """Estimate one global STE threshold using every training WAV, never test data."""
    energy_vectors = []
    for dataset_file in train_files:
        audio = audio_cache.get(dataset_file.path)
        if audio is None:
            audio = load_audio(dataset_file.path, config.expected_sample_rate)
            audio_cache[dataset_file.path] = audio
        _, ste_values = short_time_energy(
            audio.samples,
            audio.sample_rate,
            config.segmentation_frame_ms,
        )
        energy_vectors.append(ste_values)
    if not energy_vectors:
        raise ValueError("No training STE frames are available")
    all_training_ste = np.concatenate(energy_vectors)
    return _otsu_ste_threshold(all_training_ste), all_training_ste


def _write_model(
    path: Path,
    templates: dict[str, np.ndarray],
    n_fft: int,
    config: PipelineConfig,
) -> None:
    np.savez_compressed(
        path,
        templates=np.stack([templates[label] for label in LABELS]),
        labels=np.asarray(LABELS),
        n_fft=np.int64(n_fft),
        sample_rate=np.int64(config.expected_sample_rate),
        frame_length_samples=np.int64(config.frame_length),
        frame_shift_samples=np.int64(config.frame_shift),
        frame_length_ms=np.float64(config.frame_length_ms),
        frame_shift_ms=np.float64(config.frame_shift_ms),
        spectrum_normalization=np.asarray(config.spectrum_normalization),
        segmentation_method=np.asarray(config.segmentation_method),
        segmentation_status=np.asarray(SEGMENTATION_STATUS),
        segmentation_frame_ms=np.float64(config.segmentation_frame_ms),
        segmentation_threshold_db=np.float64(config.segmentation_threshold_db),
        segmentation_threshold_ste=np.float64(config.segmentation_threshold_ste),
        minimum_silence_ms=np.float64(config.minimum_silence_ms),
        stable_region_start_fraction=np.float64(1.0 / 3.0),
        stable_region_end_fraction=np.float64(2.0 / 3.0),
    )


def _save_diagnostic_figures(
    train_records: list[PreparedRecord],
    test_records: list[PreparedRecord],
    figure_dir: Path,
    config: PipelineConfig,
    threshold_ste: float,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    train_durations = [
        record.segment.end_sample - record.segment.start_sample
        for record in train_records
    ]
    median_train_duration = float(np.median(train_durations))
    examples = [
        (
            "train_longest",
            max(
                train_records,
                key=lambda record: record.segment.end_sample
                - record.segment.start_sample,
            ),
        ),
        (
            "train_nearest_median",
            min(
                train_records,
                key=lambda record: abs(
                    (record.segment.end_sample - record.segment.start_sample)
                    - median_train_duration
                ),
            ),
        ),
        (
            "test_longest",
            max(
                test_records,
                key=lambda record: record.segment.end_sample
                - record.segment.start_sample,
            ),
        ),
    ]
    for kind, example in examples:
        stem = f"{kind}_{example.speaker_id}_{example.true_label}"
        vowel_bounds = (example.segment.start_sample, example.segment.end_sample)
        stable_bounds = (example.stable_start_sample, example.stable_end_sample)
        title = f"{example.split}: {example.speaker_id}/{example.path.name}"
        plot_ste_segmentation_diagnostics(
            example.samples,
            example.sample_rate,
            figure_dir / f"segmentation_{stem}.png",
            title,
            vowel_bounds,
            stable_bounds,
            threshold_ste,
            config.segmentation_frame_ms,
        )
        plot_spectrogram(
            example.samples,
            example.sample_rate,
            figure_dir / f"spectrogram_{stem}.png",
            title,
            config.frame_length,
            config.frame_shift,
            vowel_bounds,
            stable_bounds,
        )


def _baseline_comparison_rows(
    summary_rows: list[dict[str, Any]],
    baseline_summary_path: Path,
) -> list[dict[str, Any]]:
    if not baseline_summary_path.is_file():
        logging.warning("Baseline accuracy file not found: %s", baseline_summary_path)
        return []
    with baseline_summary_path.open(encoding="utf-8-sig", newline="") as file:
        baseline_rows = list(csv.DictReader(file))
    baseline_by_nfft = {
        int(row["n_fft"]): float(row["accuracy_percent"]) for row in baseline_rows
    }
    return [
        {
            "n_fft": row["n_fft"],
            "baseline_accuracy_percent": baseline_by_nfft.get(row["n_fft"], ""),
            "accuracy_percent": row["accuracy_percent"],
            "delta_percentage_points": (
                row["accuracy_percent"] - baseline_by_nfft[row["n_fft"]]
                if row["n_fft"] in baseline_by_nfft
                else ""
            ),
            "threshold_ste": row["threshold_ste"],
            "spectrum_normalization": row["spectrum_normalization"],
        }
        for row in summary_rows
    ]


def _prepare_latest_bai1_result_root(project_root: Path) -> Path:
    latest_root = project_root / "results" / "bai1" / "latest"
    if latest_root.is_symlink() or (latest_root.exists() and not latest_root.is_dir()):
        raise ValueError(f"Bài 1 latest result path is not a directory: {latest_root}")
    if latest_root.exists():
        shutil.rmtree(latest_root)
    latest_root.mkdir(parents=True, exist_ok=False)
    return latest_root


def run_pipeline(config: PipelineConfig) -> dict[int, list[dict[str, Any]]]:
    dataset_root = config.project_root / "datasets" / "vowels"
    train_root = find_dataset_split(dataset_root, "train")
    train_files = discover_dataset_files(train_root)
    train_speakers = {record.speaker_id for record in train_files}
    if len(train_speakers) != 28 or len(train_files) != 140:
        raise ValueError(
            "Expected the unchanged training split to contain 28 speakers and 140 WAVs; "
            f"found {len(train_speakers)} speakers and {len(train_files)} WAVs"
        )
    audio_cache: dict[Path, AudioSignal] = {}
    threshold_ste, training_ste_values = _training_ste_threshold(
        train_files,
        config,
        audio_cache,
    )
    result_root = _prepare_latest_bai1_result_root(config.project_root)
    model_dir = result_root / "models"
    prediction_dir = result_root / "predictions"
    metrics_dir = result_root / "metrics"
    figure_dir = result_root / "figures"
    for directory in (model_dir, prediction_dir, metrics_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)

    final_config = replace(
        config,
        segmentation_method="ste",
        segmentation_threshold_ste=threshold_ste,
        spectrum_normalization="none",
    )
    logging.info(
        "Using all %d training speakers, unnormalized FFT, and training-derived Otsu STE T=%.8g",
        len(train_speakers),
        threshold_ste,
    )
    plot_training_ste_histogram(
        training_ste_values,
        threshold_ste,
        figure_dir / "training_ste_threshold.png",
    )

    test_root = find_dataset_split(dataset_root, "test")
    test_files = discover_dataset_files(test_root)
    test_speakers = {record.speaker_id for record in test_files}
    if len(test_speakers) != 14 or len(test_files) != 70:
        raise ValueError(
            "Expected the unchanged test split to contain 14 speakers and 70 WAVs; "
            f"found {len(test_speakers)} speakers and {len(test_files)} WAVs"
        )
    overlapping_speakers = train_speakers & test_speakers
    if overlapping_speakers:
        raise ValueError(
            f"Train/test speaker IDs overlap: {sorted(overlapping_speakers)}"
        )
    logging.info(
        "Final evaluation: train=%d speakers/%d WAVs; test=%d speakers/%d WAVs",
        len(train_speakers),
        len(train_files),
        len(test_speakers),
        len(test_files),
    )

    train_records, train_errors = _prepare_records_with_errors(
        train_files,
        "train",
        final_config,
        audio_cache,
    )
    test_records, test_errors = _prepare_records_with_errors(
        test_files,
        "test",
        final_config,
    )
    segmentation_errors = train_errors + test_errors
    if segmentation_errors:
        write_csv(
            metrics_dir / "final_segmentation_errors.csv",
            (
                "split",
                "speaker_id",
                "filename",
                "threshold_db",
                "threshold_ste",
                "error",
            ),
            segmentation_errors,
        )
        raise ValueError(
            f"Configured STE threshold failed to segment "
            f"{len(segmentation_errors)} WAV file(s); see "
            f"{metrics_dir / 'final_segmentation_errors.csv'}"
        )
    if len(train_records) != len(train_files) or len(test_records) != len(test_files):
        raise RuntimeError("Final preparation did not retain every WAV file")

    if (
        len(train_records) != len(train_speakers) * len(LABELS)
        or {record.speaker_id for record in train_records} != train_speakers
    ):
        raise RuntimeError("Final templates must use all 28 training speakers")

    predictions_by_nfft: dict[int, list[dict[str, Any]]] = {}
    summary_rows = []
    segmentation_rows = []
    train_records_by_nfft = {}
    test_records_by_nfft = {}
    speaker_features_by_nfft = {}
    for n_fft in N_FFT_VALUES:
        train_records_by_nfft[n_fft] = train_records
        test_records_by_nfft[n_fft] = test_records
        segmentation_rows.extend(
            _segment_rows(train_records + test_records, n_fft, final_config)
        )
        speaker_features = _extract_speaker_features(
            train_records,
            n_fft,
            final_config,
        )
        speaker_features_by_nfft[n_fft] = speaker_features
        templates = _templates_from_speaker_features(
            speaker_features,
            sorted(train_speakers),
        )
        _write_model(model_dir / f"fft_{n_fft}.npz", templates, n_fft, final_config)
        predictions = _predict_records(
            test_records,
            templates,
            n_fft,
            final_config,
        )
        predictions_by_nfft[n_fft] = predictions
        write_csv(
            prediction_dir / f"predictions_{n_fft}.csv",
            PREDICTION_COLUMNS,
            predictions,
        )
        correct, total, accuracy_percent = accuracy(predictions)
        summary_rows.append(
            {
                "n_fft": n_fft,
                "threshold_ste": threshold_ste,
                "spectrum_normalization": final_config.spectrum_normalization,
                "correct": correct,
                "total": total,
                "accuracy_percent": accuracy_percent,
            }
        )
        plot_fft_templates(
            templates,
            LABELS,
            n_fft,
            config.expected_sample_rate,
            figure_dir / f"fft_templates_{n_fft}.png",
        )
        plot_pca_features(
            speaker_features,
            LABELS,
            n_fft,
            figure_dir / f"pca_features_{n_fft}.png",
        )
        plot_fft_bin_scatter(
            speaker_features,
            templates,
            LABELS,
            n_fft,
            config.expected_sample_rate,
            figure_dir / f"fft_bins_2d_{n_fft}.png",
        )
        plot_template_variability(
            speaker_features,
            templates,
            LABELS,
            n_fft,
            config.expected_sample_rate,
            figure_dir / f"template_variability_{n_fft}.png",
        )

    if len(summary_rows) != len(N_FFT_VALUES):
        raise RuntimeError("Final test evaluation did not complete every NFFT")

    segment_fields = (
        "n_fft",
        "split",
        "speaker_id",
        "filename",
        "vowel_start_s",
        "vowel_end_s",
        "vowel_duration_s",
        "stable_start_s",
        "stable_end_s",
        "frame_count",
        "segmentation_method",
        "segmentation_threshold_ste",
        "minimum_silence_ms",
        "relative_threshold_db",
        "threshold_rms",
    )
    write_csv(metrics_dir / "segmentations.csv", segment_fields, segmentation_rows)
    write_csv(
        metrics_dir / "accuracy_summary.csv",
        (
            "n_fft",
            "spectrum_normalization",
            "threshold_ste",
            "correct",
            "total",
            "accuracy_percent",
        ),
        summary_rows,
    )

    best_test_nfft = min(
        summary_rows,
        key=lambda row: (-row["accuracy_percent"], row["n_fft"]),
    )["n_fft"]
    best_predictions = predictions_by_nfft[best_test_nfft]
    best_confusion = confusion_matrix(best_predictions, LABELS)
    write_confusion_matrix(
        metrics_dir / "confusion_matrix_best.csv",
        best_confusion,
        LABELS,
    )
    plot_confusion_matrix(
        best_confusion,
        LABELS,
        best_test_nfft,
        figure_dir / "confusion_matrix_best.png",
    )
    plot_accuracy_comparison(
        summary_rows,
        figure_dir / "accuracy_by_nfft.png",
    )
    plot_per_class_accuracy(
        best_predictions,
        LABELS,
        best_test_nfft,
        figure_dir / "per_vowel_accuracy_best.png",
    )
    correct_examples = [row for row in best_predictions if row["is_correct"]]
    incorrect_examples = [row for row in best_predictions if not row["is_correct"]]
    if not correct_examples:
        raise RuntimeError("Cannot create the correct-example distance plot")
    if not incorrect_examples:
        logging.warning(
            "No incorrect test predictions at NFFT=%d; distance figure will show "
            "only a correct example",
            best_test_nfft,
        )
    plot_euclidean_distances(
        correct_examples[0],
        incorrect_examples[0] if incorrect_examples else None,
        LABELS,
        best_test_nfft,
        figure_dir / "euclidean_distances_examples.png",
    )
    for n_fft, predictions in predictions_by_nfft.items():
        per_class = per_class_metrics(confusion_matrix(predictions, LABELS), LABELS)
        write_csv(
            metrics_dir / f"per_class_metrics_{n_fft}.csv",
            ("label", "precision", "recall", "f1_score", "support"),
            per_class,
        )
        misclassified = [row for row in predictions if not row["is_correct"]]
        write_csv(
            metrics_dir / f"misclassified_{n_fft}.csv",
            PREDICTION_COLUMNS,
            misclassified,
        )
    _save_diagnostic_figures(
        train_records_by_nfft[best_test_nfft],
        test_records_by_nfft[best_test_nfft],
        figure_dir,
        final_config,
        threshold_ste,
    )
    baseline_comparison = _baseline_comparison_rows(
        summary_rows,
        config.project_root / "results" / "bai1" / "metrics" / "accuracy_summary.csv",
    )
    if baseline_comparison:
        write_csv(
            metrics_dir / "baseline_comparison.csv",
            (
                "n_fft",
                "baseline_accuracy_percent",
                "accuracy_percent",
                "delta_percentage_points",
                "threshold_ste",
                "spectrum_normalization",
            ),
            baseline_comparison,
        )

    metadata = {
        "dataset": {
            "train_directory": train_root.name,
            "train_speakers": len(train_speakers),
            "train_wav_files": len(train_files),
            "test_directory": test_root.name,
            "test_speakers": len(test_speakers),
            "test_wav_files": len(test_files),
            "sample_rate_hz": config.expected_sample_rate,
        },
        "features": {
            "n_fft_values": list(N_FFT_VALUES),
            "fft_frame_length_ms": config.frame_length_ms,
            "fft_frame_length_samples": config.frame_length,
            "fft_frame_shift_ms": config.frame_shift_ms,
            "fft_frame_shift_samples": config.frame_shift,
            "window": "symmetric Hamming",
            "spectrum": (
                "full-length FFT magnitude (NFFT bins), not normalized"
            ),
            "spectrum_normalization": "none",
            "stable_region": "middle third of detected vowel interval",
            "template_averaging": "frames per speaker, then speaker vectors",
            "distance": "Euclidean",
            "template_speaker_count": len(train_speakers),
            "template_speakers": sorted(train_speakers),
        },
        "parameters": {
            "training_speakers_used_for_templates": len(train_speakers),
            "held_out_training_speakers": 0,
            "spectrum_normalization": "none",
            "segmentation_threshold_ste": threshold_ste,
            "segmentation_threshold_method": (
                "Otsu on log10 STE frames from all training WAVs"
            ),
            "n_fft_values_evaluated": list(N_FFT_VALUES),
        },
        "segmentation": {
            "method": SEGMENTATION_METHOD,
            "status": SEGMENTATION_STATUS,
            "frame_ms": config.segmentation_frame_ms,
            "minimum_silence_ms": config.minimum_silence_ms,
            "silence_gaps_shorter_than_minimum_are_bridged": True,
            "speech_frame_rule": "STE >= threshold",
            "course_reference_file": "Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf",
        },
        "best_test_nfft_for_confusion_matrix": best_test_nfft,
        "accuracy_summary": summary_rows,
    }
    with (metrics_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    for row in summary_rows:
        logging.info(
            "NFFT=%d: %d/%d correct (%.2f%%)",
            row["n_fft"],
            row["correct"],
            row["total"],
            row["accuracy_percent"],
        )
    logging.info("Confusion matrix uses highest-accuracy test NFFT=%d", best_test_nfft)
    logging.info("Results written to %s", result_root)
    return predictions_by_nfft


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    project_root = Path(__file__).resolve().parents[1]
    config = PipelineConfig(project_root=project_root)
    run_pipeline(config)


if __name__ == "__main__":
    main()
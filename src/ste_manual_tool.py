"""Interactively label train-only STE regions for manual threshold review."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
from uuid import uuid4

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import SpanSelector

from src.bai1 import (
    VALIDATION_FOLDS,
    VALIDATION_SEED,
    DatasetFile,
    _speaker_folds,
    discover_dataset_files,
    find_dataset_split,
)
from src.common.audio_loader import load_audio
from src.common.segmentation import short_time_energy


SAMPLE_RATE = 16_000
FRAME_LENGTH_MS = 25
MANUAL_CLASSES = ("silence", "speech")
CLASS_COLORS = {"silence": "#2878b5", "speech": "#e76f51"}
HISTOGRAM_BINS = 30


@dataclass(frozen=True)
class SteSample:
    key: str
    fold: int
    speaker_id: str
    vowel: str
    relative_path: str
    path: Path
    samples: np.ndarray
    frame_times_s: np.ndarray
    ste: np.ndarray


@dataclass(frozen=True)
class ManualSegment:
    sample_key: str
    label: str
    start_frame: int
    end_frame: int


def compute_short_time_energy(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_length_ms: int = FRAME_LENGTH_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unnormalized linear STE on complete, non-overlapping frames."""
    return short_time_energy(samples, sample_rate, frame_length_ms)


def frame_slice_for_interval(
    frame_times_s: np.ndarray,
    start_s: float,
    end_s: float,
) -> tuple[int, int]:
    """Return the half-open frame-index range whose centers are within an interval."""
    if not np.isfinite(start_s) or not np.isfinite(end_s) or end_s <= start_s:
        raise ValueError("Annotation interval must have finite, increasing bounds")
    start_frame = int(np.searchsorted(frame_times_s, start_s, side="left"))
    end_frame = int(np.searchsorted(frame_times_s, end_s, side="right"))
    return start_frame, end_frame


def training_files_by_fold(
    train_files: list[DatasetFile],
    validation_folds: list[set[str]],
) -> list[tuple[set[str], list[DatasetFile]]]:
    """Pair each GroupKFold validation group with its complementary train WAVs."""
    speakers = {record.speaker_id for record in train_files}
    if not speakers:
        raise ValueError("No training speakers were found")
    if set.union(*validation_folds) != speakers:
        raise ValueError("Validation folds must cover exactly the training speakers")

    result = []
    for validation_speakers in validation_folds:
        if not validation_speakers <= speakers:
            raise ValueError("Validation fold contains a non-training speaker")
        fold_train_speakers = speakers - validation_speakers
        fold_files = sorted(
            (record for record in train_files if record.speaker_id in fold_train_speakers),
            key=lambda record: (record.speaker_id, record.true_label),
        )
        if {record.speaker_id for record in fold_files} != fold_train_speakers:
            raise ValueError("A GroupKFold training subset is missing speaker WAVs")
        result.append((validation_speakers, fold_files))
    return result


def _new_output_directory(project_root: Path, requested: Path | None) -> Path:
    if requested is not None:
        output_dir = requested.resolve()
        output_dir.mkdir(parents=True, exist_ok=False)
        return output_dir

    validated_root = project_root / "results" / "bai1" / "validated"
    validated_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = validated_root / f"ste_manual_review_{timestamp}_{uuid4().hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _select_files_for_fold(
    fold_number: int,
    validation_speakers: set[str],
    candidates: list[DatasetFile],
) -> list[DatasetFile]:
    speakers = sorted({record.speaker_id for record in candidates})
    by_key = {(record.speaker_id, record.true_label): record for record in candidates}
    print(f"\nFold {fold_number}: validation speakers excluded from file choices")
    print(f"  {', '.join(sorted(validation_speakers))}")
    print(f"Train speakers available:")
    print(f"  {', '.join(speakers)}")
    print(
        "Choose representative WAVs as speaker/vowel pairs separated by commas "
        "(example: 01MDA/a, 08MLD/e, 30FTN/u)."
    )
    while True:
        answer = input("Selected train WAVs (q to cancel): ").strip()
        if answer.lower() == "q":
            raise KeyboardInterrupt("Selection cancelled")
        entries = [part.strip() for part in answer.split(",") if part.strip()]
        selections: list[DatasetFile] = []
        seen: set[tuple[str, str]] = set()
        invalid: list[str] = []
        for entry in entries:
            pieces = entry.replace("\\", "/").split("/")
            if len(pieces) != 2:
                invalid.append(entry)
                continue
            key = (pieces[0], Path(pieces[1]).stem.lower())
            if key in seen or key not in by_key:
                invalid.append(entry)
                continue
            seen.add(key)
            selections.append(by_key[key])
        if selections and not invalid:
            return selections
        if not entries:
            print("Select at least one WAV for this fold.")
        else:
            print(
                "Invalid or duplicate selection(s): "
                f"{', '.join(invalid) if invalid else 'none'}"
            )
            print("Use only a listed train speaker and vowel a/e/i/o/u.")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _values_for_segments(
    samples_by_key: dict[str, SteSample],
    segments: list[ManualSegment],
) -> tuple[
    dict[int, dict[str, list[np.ndarray]]],
    dict[tuple[int, str, str], list[np.ndarray]],
    list[dict[str, object]],
]:
    fold_values: dict[int, dict[str, list[np.ndarray]]] = {}
    file_values: dict[tuple[int, str, str], list[np.ndarray]] = {}
    segment_rows = []
    for segment in segments:
        sample = samples_by_key[segment.sample_key]
        selected_ste = sample.ste[segment.start_frame : segment.end_frame]
        if selected_ste.size == 0:
            continue
        fold_values.setdefault(
            sample.fold,
            {label: [] for label in MANUAL_CLASSES},
        )[segment.label].append(selected_ste)
        file_values.setdefault(
            (sample.fold, sample.key, segment.label),
            [],
        ).append(selected_ste)
        segment_rows.append(
            {
                "fold": sample.fold,
                "sample_key": sample.key,
                "speaker_id": sample.speaker_id,
                "vowel": sample.vowel,
                "wav_path": sample.relative_path,
                "label": segment.label,
                "start_frame": segment.start_frame,
                "end_frame_exclusive": segment.end_frame,
                "start_time_s": segment.start_frame * FRAME_LENGTH_MS / 1000,
                "end_time_s": segment.end_frame * FRAME_LENGTH_MS / 1000,
                "frame_count": int(selected_ste.size),
                "ste_min": float(np.min(selected_ste)),
                "ste_max": float(np.max(selected_ste)),
                "ste_mean": float(np.mean(selected_ste)),
                "ste_median": float(np.median(selected_ste)),
            }
        )
    return fold_values, file_values, segment_rows


def _distribution_summary(values: np.ndarray) -> dict[str, object]:
    if values.size == 0:
        return {
            "frame_count": 0,
            "ste_min": "",
            "ste_max": "",
            "ste_mean": "",
            "ste_median": "",
            "ste_std": "",
            "ste_p05": "",
            "ste_p95": "",
        }
    return {
        "frame_count": int(values.size),
        "ste_min": float(np.min(values)),
        "ste_max": float(np.max(values)),
        "ste_mean": float(np.mean(values)),
        "ste_median": float(np.median(values)),
        "ste_std": float(np.std(values)),
        "ste_p05": float(np.quantile(values, 0.05)),
        "ste_p95": float(np.quantile(values, 0.95)),
    }


def _candidate_threshold_range(
    silence: np.ndarray,
    speech: np.ndarray,
) -> tuple[object, object, str]:
    if silence.size == 0 or speech.size == 0:
        return "", "", "need_both_manual_classes"
    silence_max = float(np.max(silence))
    speech_min = float(np.min(speech))
    if silence_max < speech_min:
        return silence_max, speech_min, "observed_samples_separated"
    return "", "", "observed_samples_overlap_no_separating_interval"


def _write_review_outputs(
    output_dir: Path,
    samples: list[SteSample],
    segments: list[ManualSegment],
) -> list[dict[str, object]]:
    samples_by_key = {sample.key: sample for sample in samples}
    fold_values, file_values, segment_rows = _values_for_segments(
        samples_by_key,
        segments,
    )
    _write_csv(
        output_dir / "manual_segments.csv",
        [
            "fold",
            "sample_key",
            "speaker_id",
            "vowel",
            "wav_path",
            "label",
            "start_frame",
            "end_frame_exclusive",
            "start_time_s",
            "end_time_s",
            "frame_count",
            "ste_min",
            "ste_max",
            "ste_mean",
            "ste_median",
        ],
        segment_rows,
    )

    summary_rows: list[dict[str, object]] = []
    for (fold, sample_key, label), arrays in sorted(file_values.items()):
        sample = samples_by_key[sample_key]
        values = np.concatenate(arrays)
        summary_rows.append(
            {
                "scope": "file",
                "fold": fold,
                "sample_key": sample_key,
                "speaker_id": sample.speaker_id,
                "vowel": sample.vowel,
                "wav_path": sample.relative_path,
                "label": label,
                **_distribution_summary(values),
            }
        )
    for fold in sorted({sample.fold for sample in samples}):
        labels = fold_values.get(fold, {label: [] for label in MANUAL_CLASSES})
        for label in MANUAL_CLASSES:
            arrays = labels[label]
            values = np.concatenate(arrays) if arrays else np.array([], dtype=float)
            summary_rows.append(
                {
                    "scope": "fold",
                    "fold": fold,
                    "sample_key": "",
                    "speaker_id": "",
                    "vowel": "",
                    "wav_path": "",
                    "label": label,
                    **_distribution_summary(values),
                }
            )
    _write_csv(
        output_dir / "ste_group_summary.csv",
        [
            "scope",
            "fold",
            "sample_key",
            "speaker_id",
            "vowel",
            "wav_path",
            "label",
            "frame_count",
            "ste_min",
            "ste_max",
            "ste_mean",
            "ste_median",
            "ste_std",
            "ste_p05",
            "ste_p95",
        ],
        summary_rows,
    )

    threshold_rows = []
    distribution_rows = []
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for fold in sorted({sample.fold for sample in samples}):
        labels = fold_values.get(fold, {label: [] for label in MANUAL_CLASSES})
        values_by_label = {
            label: np.concatenate(labels[label])
            if labels[label]
            else np.array([], dtype=float)
            for label in MANUAL_CLASSES
        }
        silence = values_by_label["silence"]
        speech = values_by_label["speech"]
        candidate_low, candidate_high, status = _candidate_threshold_range(
            silence,
            speech,
        )
        threshold_rows.append(
            {
                "fold": fold,
                "silence_frame_count": int(silence.size),
                "speech_frame_count": int(speech.size),
                "silence_max": float(np.max(silence)) if silence.size else "",
                "speech_min": float(np.min(speech)) if speech.size else "",
                "candidate_T_low_inclusive": candidate_low,
                "candidate_T_high_exclusive": candidate_high,
                "candidate_range_status": status,
                "interpretation": (
                    "Manual-sample range only: max(silence) <= T < min(speech); "
                    "not an approved or final threshold"
                    if status == "observed_samples_separated"
                    else "No separated T interval established from current manual labels"
                ),
            }
        )

        pooled = np.concatenate(
            [values for values in values_by_label.values() if values.size]
        ) if any(values.size for values in values_by_label.values()) else np.array([])
        if pooled.size:
            lower = float(np.min(pooled))
            upper = float(np.max(pooled))
            if lower == upper:
                upper = float(np.nextafter(upper, np.inf))
            bin_edges = np.linspace(lower, upper, HISTOGRAM_BINS + 1)
            for label, values in values_by_label.items():
                counts, _ = np.histogram(values, bins=bin_edges)
                for bin_index, count in enumerate(counts):
                    distribution_rows.append(
                        {
                            "fold": fold,
                            "label": label,
                            "bin_start_ste": float(bin_edges[bin_index]),
                            "bin_end_ste": float(bin_edges[bin_index + 1]),
                            "frame_count": int(count),
                        }
                    )

            figure, axis = plt.subplots(figsize=(10, 5))
            for label, values in values_by_label.items():
                if values.size:
                    axis.hist(
                        values,
                        bins=bin_edges,
                        histtype="step",
                        linewidth=1.8,
                        color=CLASS_COLORS[label],
                        label=f"{label} (n={values.size})",
                    )
            axis.set_title(f"Manually labelled STE distributions — fold {fold}")
            axis.set_xlabel("STE = sum of squared waveform samples (linear)")
            axis.set_ylabel("Frame count")
            axis.legend()
            axis.grid(axis="y", alpha=0.25)
            figure.tight_layout()
            figure.savefig(figure_dir / f"ste_groups_fold_{fold}.png", dpi=160)
            plt.close(figure)
        else:
            figure, axis = plt.subplots(figsize=(10, 5))
            axis.text(0.5, 0.5, "No marked frames yet", ha="center", va="center")
            axis.set_axis_off()
            figure.savefig(figure_dir / f"ste_groups_fold_{fold}.png", dpi=160)
            plt.close(figure)

    _write_csv(
        output_dir / "threshold_review.csv",
        [
            "fold",
            "silence_frame_count",
            "speech_frame_count",
            "silence_max",
            "speech_min",
            "candidate_T_low_inclusive",
            "candidate_T_high_exclusive",
            "candidate_range_status",
            "interpretation",
        ],
        threshold_rows,
    )
    _write_csv(
        output_dir / "ste_distribution.csv",
        ["fold", "label", "bin_start_ste", "bin_end_ste", "frame_count"],
        distribution_rows,
    )
    return threshold_rows


def _draw_manual_segments(axis, sample: SteSample, segments: list[ManualSegment]):
    patches = []
    for segment in segments:
        if segment.sample_key != sample.key:
            continue
        start_s = segment.start_frame * FRAME_LENGTH_MS / 1000
        end_s = segment.end_frame * FRAME_LENGTH_MS / 1000
        for plot_axis in (axis[0], axis[1]):
            patches.append(
                plot_axis.axvspan(
                    start_s,
                    end_s,
                    color=CLASS_COLORS[segment.label],
                    alpha=0.2,
                    label=segment.label,
                )
            )
    for plot_axis in axis:
        handles, labels = plot_axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        if unique:
            plot_axis.legend(unique.values(), unique.keys(), loc="upper right")
    return patches


def _annotate_sample(
    sample: SteSample,
    segments: list[ManualSegment],
    output_dir: Path,
    on_update: Callable[[], None],
) -> None:
    mode: dict[str, str | None] = {"label": None}
    figure, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    waveform_times = np.arange(sample.samples.size) / SAMPLE_RATE
    axes[0].plot(waveform_times, sample.samples, color="#555555", linewidth=0.6)
    axes[0].set_ylabel("Waveform amplitude")
    axes[0].set_title(
        f"Fold {sample.fold} | {sample.relative_path} | "
        f"frame 25 ms, linear STE"
    )
    axes[1].plot(
        sample.frame_times_s,
        sample.ste,
        color="#376996",
        linewidth=0.9,
    )
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("STE (sum of squared samples)")
    axes[1].grid(alpha=0.25)
    status_text = figure.text(
        0.01,
        0.01,
        "Keys: s=mark Silence, p=mark Speech, u=undo, Enter=finish file. "
        "Select a time span by dragging on the STE plot.",
        fontsize=9,
    )
    annotation_patches = _draw_manual_segments(axes, sample, segments)

    def redraw_annotations() -> None:
        for patch in annotation_patches:
            patch.remove()
        annotation_patches.clear()
        annotation_patches.extend(_draw_manual_segments(axes, sample, segments))

    def persist_plot() -> None:
        figure.canvas.draw()
        figure_dir = output_dir / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            figure_dir / f"fold_{sample.fold}_{sample.speaker_id}_{sample.vowel}.png",
            dpi=160,
        )
        on_update()

    def select_span(start_s: float, end_s: float) -> None:
        label = mode["label"]
        if label is None:
            status_text.set_text(
                "Choose s (Silence) or p (Speech) before selecting a span."
            )
            figure.canvas.draw_idle()
            return
        left, right = sorted((start_s, end_s))
        left = max(0.0, left)
        right = min(float(sample.frame_times_s[-1] + FRAME_LENGTH_MS / 2000), right)
        try:
            start_frame, end_frame = frame_slice_for_interval(
                sample.frame_times_s,
                left,
                right,
            )
        except ValueError:
            start_frame, end_frame = 0, 0
        if end_frame <= start_frame:
            status_text.set_text("Selection contains no complete 25 ms frame center.")
            figure.canvas.draw_idle()
            return
        if any(
            segment.sample_key == sample.key
            and max(start_frame, segment.start_frame)
            < min(end_frame, segment.end_frame)
            for segment in segments
        ):
            status_text.set_text(
                "Selection overlaps an already labelled frame; undo or choose another span."
            )
            figure.canvas.draw_idle()
            return
        segments.append(
            ManualSegment(sample.key, label, start_frame, end_frame)
        )
        redraw_annotations()
        status_text.set_text(
            f"Added {label}: frames [{start_frame}, {end_frame}). "
            "Choose s/p for the next span, u to undo, Enter to finish."
        )
        persist_plot()
        figure.canvas.draw_idle()

    selector = SpanSelector(
        axes[1],
        select_span,
        "horizontal",
        useblit=False,
        props={"alpha": 0.18, "facecolor": "#f4a261"},
        button=1,
        interactive=False,
    )

    def on_key(event) -> None:
        if event.key == "s":
            mode["label"] = "silence"
            status_text.set_text("Next drag marks Silence.")
        elif event.key == "p":
            mode["label"] = "speech"
            status_text.set_text("Next drag marks Speech.")
        elif event.key == "u":
            matching = [
                index
                for index, segment in enumerate(segments)
                if segment.sample_key == sample.key
            ]
            if matching:
                segments.pop(matching[-1])
                redraw_annotations()
                status_text.set_text("Removed the most recent mark for this WAV.")
                persist_plot()
            else:
                status_text.set_text("There are no marks to undo for this WAV.")
        elif event.key in ("enter", "return", "escape"):
            plt.close(figure)
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("key_press_event", on_key)
    _ = selector
    plt.show(block=True)
    persist_plot()


def _write_manifest(
    output_dir: Path,
    train_root: Path,
    fold_records: list[tuple[set[str], list[DatasetFile]]],
    selected_records: list[tuple[int, DatasetFile]],
    project_root: Path,
) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_split": str(train_root.relative_to(project_root))
        if train_root.is_relative_to(project_root)
        else str(train_root),
        "sample_rate_hz": SAMPLE_RATE,
        "frame_length_ms": FRAME_LENGTH_MS,
        "frame_shift_ms": FRAME_LENGTH_MS,
        "energy": "linear_sum_of_squared_samples",
        "padding": "no_padding; incomplete trailing samples are discarded",
        "group_kfold_splits": VALIDATION_FOLDS,
        "group_kfold_seed": VALIDATION_SEED,
        "threshold_selected": False,
        "validation_and_test_audio_read": False,
        "folds": [
            {
                "fold": index,
                "validation_speakers_excluded": sorted(validation_speakers),
                "train_speakers_used_for_selection": sorted(
                    {record.speaker_id for record in records}
                ),
            }
            for index, (validation_speakers, records) in enumerate(
                fold_records,
                start=1,
            )
        ],
        "selected_wavs": [
            {
                "fold": fold,
                "speaker_id": record.speaker_id,
                "vowel": record.true_label,
                "path": str(record.path.relative_to(train_root)),
            }
            for fold, record in selected_records
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_interactive(
    project_root: Path,
    dataset_root: Path,
    requested_output_dir: Path | None = None,
) -> Path:
    train_root = find_dataset_split(dataset_root, "train")
    train_files = discover_dataset_files(train_root)
    speaker_ids = sorted({record.speaker_id for record in train_files})
    validation_folds = _speaker_folds(
        speaker_ids,
        VALIDATION_FOLDS,
        VALIDATION_SEED,
    )
    fold_records = training_files_by_fold(train_files, validation_folds)
    output_dir = _new_output_directory(project_root, requested_output_dir)

    selected_records: list[tuple[int, DatasetFile]] = []
    for fold, (validation_speakers, candidates) in enumerate(fold_records, start=1):
        selected_records.extend(
            (fold, record)
            for record in _select_files_for_fold(
                fold,
                validation_speakers,
                candidates,
            )
        )

    _write_manifest(
        output_dir,
        train_root,
        fold_records,
        selected_records,
        project_root,
    )
    samples: list[SteSample] = []
    segments: list[ManualSegment] = []
    selected_by_fold: dict[int, list[DatasetFile]] = {}
    for fold, record in selected_records:
        selected_by_fold.setdefault(fold, []).append(record)

    def persist_review() -> None:
        _write_review_outputs(output_dir, samples, segments)

    for fold in sorted(selected_by_fold):
        for record in selected_by_fold[fold]:
            audio = load_audio(record.path, SAMPLE_RATE)
            frame_times_s, ste = compute_short_time_energy(
                audio.samples,
                audio.sample_rate,
                FRAME_LENGTH_MS,
            )
            relative_path = record.path.relative_to(train_root).as_posix()
            sample = SteSample(
                key=f"fold_{fold}_{record.speaker_id}_{record.true_label}",
                fold=fold,
                speaker_id=record.speaker_id,
                vowel=record.true_label,
                relative_path=relative_path,
                path=record.path,
                samples=audio.samples,
                frame_times_s=frame_times_s,
                ste=ste,
            )
            samples.append(sample)
            persist_review()
            _annotate_sample(sample, segments, output_dir, persist_review)
        persist_review()

    threshold_rows = persist_review()
    print(f"\nManual STE review saved to: {output_dir}")
    for row in threshold_rows:
        print(
            f"Fold {row['fold']}: {row['candidate_range_status']}; "
            f"candidate T range="
            f"[{row['candidate_T_low_inclusive']}, {row['candidate_T_high_exclusive']})"
        )
    return output_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Manually label Silence/Speech spans on train-only 25 ms STE plots "
            "for each GroupKFold fold."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root used for the default output path (default: current directory).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.cwd() / "datasets" / "vowels",
        help="Root containing the vowel train split; test split is never opened.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional new, non-existing output directory; otherwise a unique validated run is created.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    backend = matplotlib.get_backend().lower()
    if backend in {"agg", "pdf", "svg", "ps", "template", "cairo"}:
        raise RuntimeError(
            "An interactive Matplotlib backend is required. On Windows PowerShell, "
            "try: $env:MPLBACKEND='TkAgg'; python -m src.ste_manual_tool"
        )
    try:
        run_interactive(args.project_root.resolve(), args.dataset_root.resolve(), args.output_dir)
    except KeyboardInterrupt:
        print("\nManual review cancelled. Completed annotations remain in the run folder.")


if __name__ == "__main__":
    main()

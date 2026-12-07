import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.bai1 import DatasetFile
from src.ste_manual_tool import (
    ManualSegment,
    SteSample,
    _candidate_threshold_range,
    _annotate_sample,
    _write_review_outputs,
    compute_short_time_energy,
    frame_slice_for_interval,
    training_files_by_fold,
)


class ManualSteToolTests(unittest.TestCase):
    def test_ste_uses_linear_sum_of_squares_and_non_overlapping_frames(self):
        samples = np.full(800, 2.0, dtype=np.float32)

        frame_times, ste = compute_short_time_energy(samples)

        np.testing.assert_allclose(frame_times, [0.0125, 0.0375])
        np.testing.assert_allclose(ste, [1600.0, 1600.0])

    def test_selected_time_range_maps_to_frame_centers(self):
        frame_times = np.array([0.0125, 0.0375, 0.0625, 0.0875])

        self.assertEqual(frame_slice_for_interval(frame_times, 0.03, 0.065), (1, 3))

    def test_fold_choices_exclude_validation_speakers(self):
        files = [
            DatasetFile(speaker, Path(f"{speaker}/a.wav"), "a")
            for speaker in ("s1", "s2", "s3", "s4")
        ]

        fold_files = training_files_by_fold(files, [{"s1", "s2"}, {"s3", "s4"}])

        self.assertEqual(
            [{record.speaker_id for record in records} for _, records in fold_files],
            [{"s3", "s4"}, {"s1", "s2"}],
        )

    def test_candidate_range_requires_non_overlapping_labeled_values(self):
        lower, upper, status = _candidate_threshold_range(
            np.array([0.2, 0.8]),
            np.array([1.0, 1.5]),
        )
        self.assertEqual((lower, upper, status), (0.8, 1.0, "observed_samples_separated"))

        lower, upper, status = _candidate_threshold_range(
            np.array([0.2, 1.0]),
            np.array([0.8, 1.5]),
        )
        self.assertEqual(
            (lower, upper, status),
            ("", "", "observed_samples_overlap_no_separating_interval"),
        )

    def test_manual_marks_write_group_statistics_and_threshold_review(self):
        sample = SteSample(
            key="fold_1_s1_a",
            fold=1,
            speaker_id="s1",
            vowel="a",
            relative_path="s1/a.wav",
            path=Path("train/s1/a.wav"),
            samples=np.ones(1600, dtype=np.float32),
            frame_times_s=np.array([0.0125, 0.0375, 0.0625, 0.0875]),
            ste=np.array([0.1, 0.2, 1.0, 1.2]),
        )
        marks = [
            ManualSegment(sample.key, "silence", 0, 2),
            ManualSegment(sample.key, "speech", 2, 4),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            rows = _write_review_outputs(output_dir, [sample], marks)

            self.assertEqual(rows[0]["candidate_range_status"], "observed_samples_separated")
            self.assertEqual(rows[0]["candidate_T_low_inclusive"], 0.2)
            self.assertEqual(rows[0]["candidate_T_high_exclusive"], 1.0)
            with (output_dir / "ste_group_summary.csv").open(
                newline="",
                encoding="utf-8-sig",
            ) as file:
                summaries = list(csv.DictReader(file))
            self.assertEqual(
                {(row["scope"], row["label"]) for row in summaries},
                {("file", "silence"), ("file", "speech"), ("fold", "silence"), ("fold", "speech")},
            )
            self.assertTrue((output_dir / "ste_distribution.csv").is_file())
            self.assertTrue(
                (output_dir / "figures" / "ste_groups_fold_1.png").is_file()
            )

    def test_plot_session_can_render_and_save_without_gui_interaction(self):
        sample = SteSample(
            key="fold_1_s1_a",
            fold=1,
            speaker_id="s1",
            vowel="a",
            relative_path="s1/a.wav",
            path=Path("train/s1/a.wav"),
            samples=np.ones(400, dtype=np.float32),
            frame_times_s=np.array([0.0125]),
            ste=np.array([400.0]),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            with patch("src.ste_manual_tool.plt.show") as show:
                _annotate_sample(sample, [], output_dir, lambda: None)

            show.assert_called_once_with(block=True)
            self.assertTrue(
                (output_dir / "figures" / "fold_1_s1_a.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()

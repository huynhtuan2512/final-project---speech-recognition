import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import GroupKFold

from src.common.audio_loader import AudioSignal
from src.common.preprocessing import center_third
from src.common.segmentation import (
    detect_vowel_segment,
    detect_vowel_segment_ste,
    short_time_energy,
)
from src.common.visualization import _confusion_matrix_highlights
from src.features.fft_features import extract_fft_frames
from src.common.evaluation import per_class_metrics
from src.bai1 import (
    DatasetFile,
    PipelineConfig,
    _new_validation_result_root,
    _prepare_record,
    _speaker_folds,
    _speaker_train_validation_split,
    _validation_rows,
)
from src.models.euclidean import build_templates, predict_label


class Bai1ComponentTests(unittest.TestCase):
    def test_segmentation_and_center_third_use_detected_interval(self):
        samples = np.zeros(5000, dtype=np.float32)
        samples[1000:4000] = 0.8

        segment = detect_vowel_segment(samples, 1000, 100, -20)
        vowel = samples[segment.start_sample : segment.end_sample]
        middle, local_start, local_end = center_third(vowel)

        self.assertEqual((segment.start_sample, segment.end_sample), (1000, 4000))
        self.assertEqual((local_start, local_end), (1000, 2000))
        self.assertEqual(middle.size, 1000)

    def test_segmentation_does_not_join_activity_across_silence(self):
        samples = np.zeros(10_000, dtype=np.float32)
        samples[1000:3000] = 0.8
        samples[6000:6100] = 0.9

        segment = detect_vowel_segment(samples, 1000, 100, -20)
        vowel = samples[segment.start_sample : segment.end_sample]
        middle, local_start, local_end = center_third(vowel)

        self.assertEqual((segment.start_sample, segment.end_sample), (1000, 3000))
        self.assertTrue(np.all(vowel > 0))
        self.assertTrue(np.all(middle > 0))
        self.assertGreaterEqual(local_start, 0)
        self.assertLessEqual(local_end, vowel.size)

    def test_ste_segmentation_bridges_silence_shorter_than_300ms(self):
        samples = np.zeros(1000, dtype=np.float32)
        samples[100:300] = 1.0
        samples[500:700] = 1.0

        segment = detect_vowel_segment_ste(
            samples,
            sample_rate=1000,
            threshold_ste=50.0,
            frame_ms=100,
            minimum_silence_ms=300,
        )

        self.assertEqual((segment.start_sample, segment.end_sample), (100, 700))

    def test_ste_segmentation_keeps_a_300ms_silence_separator(self):
        samples = np.zeros(1000, dtype=np.float32)
        samples[100:300] = 1.0
        samples[600:800] = 1.0

        segment = detect_vowel_segment_ste(
            samples,
            sample_rate=1000,
            threshold_ste=50.0,
            frame_ms=100,
            minimum_silence_ms=300,
        )

        self.assertEqual((segment.start_sample, segment.end_sample), (100, 300))

    def test_bai1_ste_pipeline_uses_exact_middle_third(self):
        samples = np.zeros(1000, dtype=np.float32)
        samples[200:900] = 1.0
        config = PipelineConfig(
            project_root=Path("."),
            expected_sample_rate=1000,
            frame_length_ms=20,
            frame_shift_ms=10,
            segmentation_frame_ms=100,
            segmentation_threshold_ste=50,
            minimum_silence_ms=300,
        )

        record = _prepare_record(
            DatasetFile("speaker", Path("speaker/a.wav"), "a"),
            "train",
            config,
            AudioSignal(samples, sample_rate=1000, original_channels=1),
        )

        self.assertEqual(
            (record.segment.start_sample, record.segment.end_sample),
            (200, 900),
        )
        self.assertEqual(
            (record.stable_start_sample, record.stable_end_sample),
            (433, 666),
        )
        np.testing.assert_array_equal(record.stable_samples, samples[433:666])
        self.assertEqual(record.frame_count, 22)

    def test_short_time_energy_is_linear_sum_of_squares(self):
        frame_times, energy = short_time_energy(
            np.array([3.0, 4.0, 0.0, 2.0]),
            sample_rate=8,
            frame_ms=250,
        )

        np.testing.assert_allclose(frame_times, [0.125, 0.375])
        np.testing.assert_allclose(energy, [25.0, 4.0])

    def test_fft_returns_full_nfft_magnitude_vectors(self):
        samples = np.ones(800, dtype=np.float32)
        for n_fft in (512, 1024, 2048):
            spectra = extract_fft_frames(samples, 400, 400, n_fft)
            normalized_spectra = extract_fft_frames(
                samples,
                400,
                400,
                n_fft,
                normalization="l1",
            )

            self.assertEqual(spectra.shape, (2, n_fft))
            self.assertTrue(np.all(spectra >= 0))
            np.testing.assert_allclose(normalized_spectra.sum(axis=1), [1.0, 1.0])

    def test_templates_average_speaker_vectors_then_classify(self):
        templates = build_templates(
            {
                "a": [np.array([1.0, 0.0]), np.array([3.0, 0.0])],
                "e": [np.array([0.0, 2.0]), np.array([0.0, 4.0])],
            },
            ("a", "e"),
        )

        prediction, distances = predict_label(
            np.array([2.5, 0.0]),
            templates,
            ("a", "e"),
        )

        np.testing.assert_allclose(templates["a"], [2.0, 0.0])
        self.assertEqual(prediction, "a")
        self.assertLess(distances["a"], distances["e"])

    def test_speaker_folds_are_disjoint_and_cover_all_speakers(self):
        speakers = [f"speaker-{index:02d}" for index in range(28)]
        folds = _speaker_folds(speakers, 5, 42)
        expected = [
            set(np.asarray(speakers, dtype=object)[validation_indices].tolist())
            for _, validation_indices in GroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=42,
            ).split(speakers, groups=speakers)
        ]

        self.assertEqual(len(folds), 5)
        self.assertEqual(folds, expected)
        self.assertEqual(set.union(*folds), set(speakers))
        self.assertEqual(sum(map(len, folds)), len(speakers))
        for index, fold in enumerate(folds):
            self.assertTrue(
                all(fold.isdisjoint(other) for other in folds[index + 1 :])
            )

    def test_prototype_and_validation_split_is_reproducible_21_7(self):
        speakers = [f"speaker-{index:02d}" for index in range(28)]

        prototype_speakers, validation_speakers = _speaker_train_validation_split(
            speakers
        )
        repeated_prototypes, repeated_validation = _speaker_train_validation_split(
            speakers
        )

        self.assertEqual(len(prototype_speakers), 21)
        self.assertEqual(len(validation_speakers), 7)
        self.assertFalse(prototype_speakers & validation_speakers)
        self.assertEqual(prototype_speakers | validation_speakers, set(speakers))
        self.assertEqual(prototype_speakers, repeated_prototypes)
        self.assertEqual(validation_speakers, repeated_validation)

    def test_validation_results_use_new_run_directories(self):
        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            validated_root = project_root / "results" / "bai1" / "validated"
            validated_root.mkdir(parents=True)
            baseline_result = validated_root / "existing_summary.csv"
            baseline_result.write_text("keep", encoding="utf-8")

            first = _new_validation_result_root(project_root)
            second = _new_validation_result_root(project_root)

            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())
            self.assertEqual(baseline_result.read_text(encoding="utf-8"), "keep")

    def test_validation_selects_ste_threshold_using_seven_heldout_train_speakers(self):
        speakers = [f"speaker-{index:02d}" for index in range(28)]
        prototype_speakers, validation_speakers = _speaker_train_validation_split(
            speakers
        )
        train_files = [
            DatasetFile(speaker, Path(f"{speaker}/{label}.wav"), label)
            for speaker in speakers
            for label in ("a", "e", "i", "o", "u")
        ]
        prepared_records = [
            SimpleNamespace(speaker_id=record.speaker_id)
            for record in train_files
        ]
        correct_by_configuration = {
            ("none", 0.1): 20,
            ("none", 0.2): 21,
            ("l1", 0.1): 30,
            ("l1", 0.2): 30,
        }

        def fake_predict_records(records, templates, n_fft, config):
            correct_count = correct_by_configuration[
                (config.spectrum_normalization, config.segmentation_threshold_ste)
            ]
            return [
                {"is_correct": index < correct_count}
                for index in range(len(records))
            ]

        with TemporaryDirectory() as temporary_directory:
            with (
                patch(
                    "src.bai1._prepare_records_with_errors",
                    return_value=(prepared_records, []),
                ),
                patch("src.bai1._extract_speaker_features", return_value={}),
                patch("src.bai1._templates_from_speaker_features", return_value={}),
                patch("src.bai1._predict_records", side_effect=fake_predict_records),
            ):
                normalization, thresholds, selected_n_fft, selection = _validation_rows(
                    train_files,
                    PipelineConfig(project_root=Path(temporary_directory)),
                    ((0.5, 0.1), (0.75, 0.2)),
                    (512,),
                    Path(temporary_directory),
                    prototype_speakers,
                    validation_speakers,
                    {},
                )

        self.assertEqual(normalization, "l1")
        self.assertEqual(thresholds, {512: 0.2})
        self.assertEqual(selected_n_fft, 512)
        self.assertEqual(selection[0]["total"], 35)
        self.assertAlmostEqual(selection[0]["accuracy_percent"], 100 * 30 / 35)

    def test_per_class_metrics_follow_confusion_matrix(self):
        metrics = per_class_metrics(
            np.array([[8, 2], [1, 9]], dtype=np.int64),
            ("a", "e"),
        )

        self.assertEqual(metrics[0]["support"], 10)
        self.assertAlmostEqual(metrics[0]["precision"], 8 / 9)
        self.assertAlmostEqual(metrics[0]["recall"], 0.8)
        self.assertAlmostEqual(metrics[0]["f1_score"], 2 * (8 / 9) * 0.8 / ((8 / 9) + 0.8))

    def test_confusion_highlights_tied_diagonal_and_row_error_maxima(self):
        matrix = np.array(
            [
                [8, 2, 2, 0, 0],
                [3, 8, 0, 1, 0],
                [0, 3, 7, 0, 0],
                [0, 0, 0, 6, 0],
                [0, 0, 0, 0, 5],
            ],
            dtype=np.int64,
        )

        correct_indices, correct_count, error_rows, error_count = (
            _confusion_matrix_highlights(matrix)
        )

        self.assertEqual(correct_indices, (0, 1))
        self.assertEqual(correct_count, 8)
        self.assertEqual(error_rows, (0, 1))
        self.assertEqual(error_count, 4)

    def test_confusion_highlights_all_vowels_when_maxima_are_tied(self):
        matrix = np.eye(5, dtype=np.int64)

        correct_indices, correct_count, error_rows, error_count = (
            _confusion_matrix_highlights(matrix)
        )

        self.assertEqual(correct_indices, (0, 1, 2, 3, 4))
        self.assertEqual(correct_count, 1)
        self.assertEqual(error_rows, (0, 1, 2, 3, 4))
        self.assertEqual(error_count, 0)


if __name__ == "__main__":
    unittest.main()

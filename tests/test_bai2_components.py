import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.bai1 import LABELS, SEGMENTATION_METHOD, PipelineConfig
from src.bai2 import (
    _basic_prediction_row,
    _extract_training_frames,
    _load_bai1_settings,
    _publish_latest_result,
)
from src.common.bai2_visualization import (
    _confusion_matrix_highlight_indices,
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
from src.features.mfcc_features import extract_mfcc_frames, mean_mfcc_feature
from src.models.kmeans_model import (
    fit_vowel_kmeans,
    predict_nearest_centroid,
)


class Bai2ComponentTests(unittest.TestCase):
    def test_librosa_mfcc_frames_use_13_coefficients_and_shared_frame_settings(self):
        samples = np.zeros(1040, dtype=np.float32)
        expected = np.arange(13 * 5, dtype=np.float64).reshape(13, 5)
        mfcc = Mock(return_value=expected)
        fake_librosa = SimpleNamespace(
            feature=SimpleNamespace(mfcc=mfcc),
        )

        with patch.dict(sys.modules, {"librosa": fake_librosa}):
            frames = extract_mfcc_frames(
                samples,
                sample_rate=16_000,
                frame_length=400,
                frame_shift=160,
            )

        self.assertEqual(frames.shape, (5, 13))
        np.testing.assert_array_equal(frames[0], expected[:, 0])
        mfcc.assert_called_once()
        self.assertEqual(mfcc.call_args.kwargs["n_mfcc"], 13)
        self.assertEqual(mfcc.call_args.kwargs["n_fft"], 400)
        self.assertEqual(mfcc.call_args.kwargs["hop_length"], 160)
        self.assertEqual(mfcc.call_args.kwargs["window"], "hamming")
        self.assertFalse(mfcc.call_args.kwargs["center"])

    def test_mean_mfcc_is_the_mean_over_frame_vectors(self):
        coefficients = np.arange(13 * 3, dtype=np.float64).reshape(13, 3)
        fake_librosa = SimpleNamespace(
            feature=SimpleNamespace(mfcc=Mock(return_value=coefficients)),
        )
        with patch.dict(sys.modules, {"librosa": fake_librosa}):
            feature = mean_mfcc_feature(
                np.zeros(720, dtype=np.float32),
                sample_rate=16_000,
                frame_length=400,
                frame_shift=160,
            )

        np.testing.assert_array_equal(feature, coefficients.mean(axis=1))

    def test_mfcc_rejects_signal_shorter_than_a_frame(self):
        with self.assertRaisesRegex(ValueError, "shorter than frame length"):
            extract_mfcc_frames(
                np.zeros(399, dtype=np.float32),
                sample_rate=16_000,
                frame_length=400,
                frame_shift=160,
            )

    def test_kmeans_fits_exactly_k_13d_centers_per_vowel(self):
        frames_by_vowel = {
            label: np.concatenate(
                (
                    np.full((8, 13), index * 10.0),
                    np.full((8, 13), index * 10.0 + 2.0),
                ),
                axis=0,
            )
            for index, label in enumerate(LABELS)
        }

        centers = fit_vowel_kmeans(
            frames_by_vowel,
            LABELS,
            n_clusters=2,
            random_state=42,
        )

        self.assertEqual(set(centers), set(LABELS))
        for label in LABELS:
            self.assertEqual(centers[label].shape, (2, 13))
        self.assertFalse(np.array_equal(centers["a"], centers["e"]))

    def test_kmeans_rejects_fewer_frames_than_clusters(self):
        with self.assertRaisesRegex(ValueError, "fewer than K=2"):
            fit_vowel_kmeans(
                {"a": np.zeros((1, 13))},
                ("a",),
                n_clusters=2,
            )

    def test_prediction_uses_minimum_euclidean_distance_to_all_centers(self):
        centers = {
            label: np.full((2, 13), index * 10.0)
            for index, label in enumerate(LABELS)
        }
        feature = np.full(13, 20.25)

        label, distance, center_index, distances = predict_nearest_centroid(
            feature,
            centers,
            LABELS,
        )

        self.assertEqual(label, "i")
        self.assertEqual(center_index, 0)
        self.assertAlmostEqual(distance, np.sqrt(13) * 0.25)
        self.assertEqual(distance, distances[label])

    def test_training_templates_average_speakers_equally_after_frame_means(self):
        records = [
            SimpleNamespace(
                speaker_id=f"speaker-{speaker_index:02d}",
                true_label=label,
                stable_samples=np.asarray([speaker_index, label_index]),
                sample_rate=16_000,
                path=Path(f"speaker-{speaker_index:02d}") / f"{label}.wav",
            )
            for speaker_index in range(28)
            for label_index, label in enumerate(LABELS)
        ]

        def fake_extract_mfcc_frames(samples, *_args):
            speaker_index = int(samples[0])
            frame_count = 1 if speaker_index == 0 else 2
            return np.full((frame_count, 13), speaker_index, dtype=np.float64)

        with patch(
            "src.bai2.extract_mfcc_frames",
            side_effect=fake_extract_mfcc_frames,
        ):
            frames_by_vowel, means_by_vowel, frame_counts = _extract_training_frames(
                records,
                PipelineConfig(project_root=Path(".")),
            )

        for label in LABELS:
            self.assertEqual(frames_by_vowel[label].shape, (55, 13))
            self.assertEqual(frame_counts[label], 55)
            np.testing.assert_array_equal(
                means_by_vowel[label],
                np.full(13, 13.5),
            )
            self.assertNotAlmostEqual(
                float(frames_by_vowel[label].mean()),
                float(means_by_vowel[label][0]),
            )

    def test_basic_model_predicts_from_mean_of_28_speaker_templates(self):
        record = SimpleNamespace(
            speaker_id="test-speaker",
            true_label="a",
            path=Path("a.wav"),
            sample_rate=16_000,
            segment=SimpleNamespace(start_sample=400, end_sample=800),
        )
        means = {
            label: np.full(13, index * 10.0)
            for index, label in enumerate(LABELS)
        }

        row = _basic_prediction_row(record, np.zeros((4, 13)), means)

        self.assertEqual(row["predicted_label"], "a")
        self.assertTrue(row["is_correct"])
        self.assertEqual(row["n_frames"], 4)

    def test_confusion_highlights_tied_best_and_worst_rows(self):
        matrix = np.diag([4, 4, 2, 2, 1])
        matrix[1, 2] = 1
        matrix[1, 3] = 1
        matrix[2, 0] = 1
        matrix[2, 4] = 1
        matrix[3, 4] = 1

        correct_ties, error_row_ties = _confusion_matrix_highlight_indices(matrix)

        self.assertEqual(correct_ties, (0, 1))
        self.assertEqual(error_row_ties, (1, 2))

    def test_bai2_loads_latest_bai1_train_derived_settings(self):
        template_speakers = [f"speaker-{index:02d}" for index in range(28)]
        metadata = {
            "dataset": {
                "sample_rate_hz": 16_000,
                "train_speakers": 28,
                "train_wav_files": 140,
            },
            "features": {
                "fft_frame_length_ms": 25.0,
                "fft_frame_shift_ms": 10.0,
                "template_speaker_count": 28,
                "template_speakers": template_speakers,
            },
            "parameters": {
                "segmentation_threshold_ste": 0.0265102073,
                "segmentation_threshold_method": (
                    "Otsu on log10 STE frames from all training WAVs"
                ),
                "training_speakers_used_for_templates": 28,
                "held_out_training_speakers": 0,
            },
            "segmentation": {
                "method": SEGMENTATION_METHOD,
                "frame_ms": 25.0,
                "minimum_silence_ms": 300.0,
            },
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            metrics_dir = (
                project_root
                / "results"
                / "bai1"
                / "latest"
                / "metrics"
            )
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "run_metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

            config, speakers, source_run, _ = _load_bai1_settings(project_root)

        self.assertEqual(speakers, tuple(f"speaker-{index:02d}" for index in range(28)))
        self.assertEqual(source_run, "latest")
        self.assertEqual(config.expected_sample_rate, 16_000)
        self.assertEqual(config.segmentation_threshold_ste, 0.0265102073)
        self.assertEqual(config.frame_length, 400)
        self.assertEqual(config.frame_shift, 160)

    def test_bai2_publishes_latest_without_deleting_historical_runs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            result_parent = Path(temporary_directory) / "results" / "bai2"
            latest_root = result_parent / "latest"
            latest_root.mkdir(parents=True)
            (latest_root / "old.txt").write_text("old", encoding="utf-8")

            stale_run = result_parent / "run_stale"
            stale_run.mkdir()
            result_root = result_parent / "run_complete"
            result_root.mkdir()
            (result_root / "new.txt").write_text("new", encoding="utf-8")

            published_root = _publish_latest_result(result_root)

            self.assertEqual(published_root, latest_root)
            self.assertEqual(
                (latest_root / "new.txt").read_text(encoding="utf-8"),
                "new",
            )
            self.assertFalse((latest_root / "old.txt").exists())
            self.assertTrue(stale_run.exists())

    def test_bai2_visualizations_are_written(self):
        means = {label: np.full(13, index, dtype=np.float64) for index, label in enumerate(LABELS)}
        frames = {
            label: np.full((4, 13), index, dtype=np.float64)
            for index, label in enumerate(LABELS)
        }
        centers = {
            label: np.full((2, 13), index + cluster, dtype=np.float64)
            for index, label in enumerate(LABELS)
            for cluster in range(2)
        }
        representative_records = {
            label: SimpleNamespace(
                samples=np.zeros(800, dtype=np.float32),
                sample_rate=16_000,
                segment=SimpleNamespace(start_sample=100, end_sample=700),
                stable_start_sample=300,
                stable_end_sample=500,
                speaker_id=f"speaker-{index}",
            )
            for index, label in enumerate(LABELS)
        }
        summary = [
            {"k": 2, "accuracy_percent": 70.0},
            {"k": 3, "accuracy_percent": 75.0},
        ]
        matrix = np.eye(5, dtype=np.int64)
        matrix[0, 1] = 2

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            plot_mfcc_means(means, LABELS, output_dir / "mfcc.png")
            plot_mfcc_2d_by_vowel(
                frames,
                LABELS,
                output_dir / "mfcc_2d.png",
            )
            plot_kmeans_clusters_2d(
                frames,
                centers,
                LABELS,
                2,
                output_dir / "clusters_2d.png",
            )
            plot_mfcc_distributions(
                frames,
                LABELS,
                output_dir / "distributions.png",
            )
            plot_mfcc_heatmaps(
                frames,
                LABELS,
                output_dir / "heatmaps.png",
            )
            plot_segmentation_examples(
                representative_records,
                LABELS,
                output_dir / "segmentation.png",
            )
            plot_vowel_accuracy(
                matrix,
                LABELS,
                output_dir / "vowel_accuracy.png",
            )
            plot_kmeans_accuracy(summary, output_dir / "accuracy.png")
            plot_kmeans_confusion_matrix(
                matrix,
                LABELS,
                3,
                output_dir / "confusion.png",
            )

            self.assertTrue((output_dir / "mfcc.png").is_file())
            self.assertTrue((output_dir / "mfcc_2d.png").is_file())
            self.assertTrue((output_dir / "clusters_2d.png").is_file())
            self.assertTrue((output_dir / "distributions.png").is_file())
            self.assertTrue((output_dir / "heatmaps.png").is_file())
            self.assertTrue((output_dir / "segmentation.png").is_file())
            self.assertTrue((output_dir / "vowel_accuracy.png").is_file())
            self.assertTrue((output_dir / "accuracy.png").is_file())
            self.assertTrue((output_dir / "confusion.png").is_file())

    def test_confusion_legend_names_vowels_and_counts_for_highlights(self):
        matrix = np.diag([5, 4, 3, 2, 1])
        matrix[1, 0] = 2
        matrix[2, 1] = 2
        figure = Mock()
        axis = Mock()

        with patch(
            "src.common.bai2_visualization.plt.subplots",
            return_value=(figure, axis),
        ):
            plot_kmeans_confusion_matrix(
                matrix,
                LABELS,
                2,
                Path("confusion.png"),
            )

        handles = figure.legend.call_args.kwargs["handles"]
        legend_labels = [handle.get_label() for handle in handles]
        self.assertEqual(
            legend_labels,
            [
                "Most correctly recognized: /a/ (5 correct)",
                "Most misclassified: /e/ (2 errors), /i/ (2 errors)",
            ],
        )


if __name__ == "__main__":
    unittest.main()

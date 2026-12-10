import unittest

import numpy as np

from src.bai3 import select_best_config
from src.features.mfcc_dynamic import add_dynamic_features
from src.models.gmm_hmm import (
    free_parameter_count,
    left_to_right_init,
    predict_max_likelihood,
    train_vowel_hmm,
    train_vowel_hmm_traced,
    train_vowel_hmms,
    uniform_state_segments,
    viterbi_path,
)


def _toy_sequences(offset, count=6, frames=12, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0.0, 1.0, frames)[:, None]
    return [offset + ramp + 0.05 * rng.standard_normal((frames, dim)) for _ in range(count)]


class Bai3ComponentTests(unittest.TestCase):
    def test_dynamic_features_dimensions_and_static_part(self):
        static = np.random.default_rng(1).standard_normal((7, 13))
        for n_features in (13, 26, 39):
            features = add_dynamic_features(static, n_features)
            self.assertEqual(features.shape, (7, n_features))
            np.testing.assert_allclose(features[:, :13], static)
        with self.assertRaises(ValueError):
            add_dynamic_features(static, 20)

    def test_left_to_right_initialisation(self):
        startprob, transmat = left_to_right_init(4)
        np.testing.assert_allclose(startprob, [1, 0, 0, 0])
        np.testing.assert_allclose(transmat.sum(axis=1), np.ones(4))
        self.assertTrue(np.all(np.tril(transmat, -1) == 0))
        self.assertEqual(transmat[-1, -1], 1.0)
        np.testing.assert_array_equal(uniform_state_segments(7, 3), [0, 0, 0, 1, 1, 2, 2])

    def test_hmm_training_recognition_and_viterbi(self):
        labels = ("a", "e")
        sequences = {"a": _toy_sequences(0.0, seed=1), "e": _toy_sequences(3.0, seed=2)}
        models = train_vowel_hmms(sequences, labels, n_states=3, n_mix=1)
        history = models["a"].monitor_.history
        self.assertGreaterEqual(len(history), 1)
        self.assertTrue(all(b >= a - 1e-6 for a, b in zip(history, list(history)[1:])))
        predicted, scores = predict_max_likelihood(_toy_sequences(3.0, 1, seed=9)[0], models, labels)
        self.assertEqual(predicted, "e")
        self.assertGreater(scores["e"], scores["a"])
        _, states = viterbi_path(models["a"], sequences["a"][0])
        self.assertTrue(np.all(np.diff(states) >= 0))  # left-to-right path

    def test_model_selection_prefers_accuracy_then_fewer_parameters(self):
        rows = [
            {"n_mfcc": 39, "n_states": 5, "n_mix": 3, "cv_accuracy_mean": 93.0,
             "cv_accuracy_std": 1.0, "free_params_per_hmm": free_parameter_count(5, 3, 39)},
            {"n_mfcc": 13, "n_states": 3, "n_mix": 1, "cv_accuracy_mean": 93.0,
             "cv_accuracy_std": 2.0, "free_params_per_hmm": free_parameter_count(3, 1, 13)},
            {"n_mfcc": 26, "n_states": 4, "n_mix": 2, "cv_accuracy_mean": 90.0,
             "cv_accuracy_std": 0.0, "free_params_per_hmm": free_parameter_count(4, 2, 26)},
        ]
        best = select_best_config(rows)
        self.assertEqual((best["n_mfcc"], best["n_states"], best["n_mix"]), (13, 3, 1))


    def test_traced_training_matches_normal_training(self):
        sequences = _toy_sequences(0.0, seed=3)
        model = train_vowel_hmm(sequences, 3, 2, n_iter=8, tol=-np.inf)
        traced, trace = train_vowel_hmm_traced(sequences, 3, 2, n_iter=8, tol=-np.inf)
        self.assertEqual(len(trace), 9)  # initial snapshot + 8 EM iterations
        np.testing.assert_allclose(traced.means_, model.means_)
        np.testing.assert_allclose([t["log_likelihood"] for t in trace[:-1]],
                                   list(model.monitor_.history), rtol=1e-9)

    def test_experiment_options_full_covariance_and_ergodic(self):
        sequences = _toy_sequences(0.0, seed=4)
        full = train_vowel_hmm(sequences, 3, 1, covariance_type="full")
        self.assertEqual(full.covars_.shape, (3, 1, 4, 4))
        ergodic = train_vowel_hmm(sequences, 3, 1, topology="ergodic")
        np.testing.assert_allclose(ergodic.transmat_.sum(axis=1), np.ones(3))
        with self.assertRaises(ValueError):
            train_vowel_hmm(sequences, 3, 1, topology="circle")


if __name__ == "__main__":
    unittest.main()

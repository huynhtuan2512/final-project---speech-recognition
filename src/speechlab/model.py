"""Per-word diagonal GMM-HMM training, scoring, and decoding."""
import logging
from time import perf_counter
import warnings

from hmmlearn.base import BaseHMM, ConvergenceMonitor
from hmmlearn.hmm import GMMHMM
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

FEATURE_DIM = 39
VARIANCE_FLOOR = 0.01


class EMMonitor(ConvergenceMonitor):
    @property
    def converged(self):
        if self.iter >= self.n_iter:
            return True
        return len(self.history) >= 2 and 0 <= self.history[-1] - self.history[-2] < self.tol


class WordHMM(GMMHMM):
    """Fit with a diagonal variance floor and preserve empty mixture parameters."""

    def _mixture_terms(self, data):
        centered = data[:, None, None, :] - self.means_
        np.square(centered, out=centered)
        log_variance = np.log(self.covars_).sum(axis=-1)
        quadratic = np.einsum("tsmd,smd->tsm", centered, 1 / self.covars_)
        terms = np.log(self.weights_) - .5 * (
            FEATURE_DIM * np.log(2 * np.pi) + log_variance + quadratic
        )
        return terms, centered

    def _compute_log_likelihood(self, data):
        terms, _ = self._mixture_terms(data)
        return np.logaddexp.reduce(terms, axis=2)

    def _accumulate_sufficient_statistics(self, stats, data, lattice, posteriors,
                                          forward, backward):
        BaseHMM._accumulate_sufficient_statistics(self, stats, data, lattice, posteriors,
                                                  forward, backward)
        terms, centered2 = self._mixture_terms(data)
        joint = posteriors[..., None] * np.exp(terms - lattice[..., None])
        stats["post_mix_sum"] += joint.sum(axis=0)
        stats["m_n"] += np.einsum("tsm,td->smd", joint, data)
        stats["c_n"] += np.einsum("tsm,tsmd->smd", joint, centered2)

    def _do_mstep(self, stats):
        BaseHMM._do_mstep(self, stats)
        mass = stats["post_mix_sum"]
        self.effective_state_frames_ = mass.sum(axis=1)
        weights = np.maximum(mass, 1e-12)
        self.weights_ = weights / weights.sum(axis=1, keepdims=True)
        active = mass[..., None] > 1e-10
        means = np.divide(stats["m_n"], mass[..., None], out=self.means_.copy(), where=active)
        variance = np.divide(stats["c_n"], mass[..., None], out=np.zeros_like(self.covars_),
                             where=active) - (means - self.means_) ** 2
        self.covars_ = np.where(active, np.maximum(variance, VARIANCE_FLOOR), self.covars_)
        self.means_ = means


class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def topology(states):
    start = np.zeros(states)
    start[0] = 1
    transitions = np.eye(states) * .5 + np.eye(states, k=1) * .5
    transitions[-1, -1] = 1
    return start, transitions


def new_model(states, mixtures, config, seed):
    model = WordHMM(n_components=states, n_mix=mixtures, covariance_type="diag",
                    implementation="log", n_iter=config["n_iter"], tol=config["tol"],
                    transmat_prior=1.0, init_params="", params="tmcw",
                    random_state=seed)
    model.startprob_, model.transmat_ = topology(states)
    model.n_features = FEATURE_DIM
    model.monitor_ = EMMonitor(config["tol"], config["n_iter"], False)
    return model


def initialize_emissions(model, sequences, seed):
    states, mixtures = model.n_components, model.n_mix
    groups = [np.array_split(seq, states) for seq in sequences]
    model.weights_ = np.empty((states, mixtures))
    model.means_ = np.empty((states, mixtures, FEATURE_DIM))
    model.covars_ = np.empty_like(model.means_)
    for state in range(states):
        data = np.concatenate([parts[state] for parts in groups])
        assignments = np.zeros(len(data), dtype=int)
        if mixtures > 1:
            assignments = KMeans(n_clusters=mixtures, n_init=3,
                                 random_state=seed).fit_predict(data)
        for mixture in range(mixtures):
            members = data[assignments == mixture]
            if not len(members):
                raise ValueError(f"Empty initial mixture {mixture} of state {state}")
            model.weights_[state, mixture] = len(members) / len(data)
            model.means_[state, mixture] = members.mean(axis=0)
            model.covars_[state, mixture] = np.maximum(members.var(axis=0), VARIANCE_FLOOR)


def validate_model(model):
    states, mixtures = model.n_components, model.n_mix
    expected_start, transition_mask = topology(states)
    if model.covariance_type != "diag":
        raise ValueError("Expected diagonal covariance")
    for value, shape in (
        (model.startprob_, (states,)), (model.transmat_, (states, states)),
        (model.weights_, (states, mixtures)),
        (model.means_, (states, mixtures, FEATURE_DIM)),
        (model.covars_, (states, mixtures, FEATURE_DIM)),
    ):
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Model array has invalid shape or nonfinite values")
    if not np.array_equal(model.startprob_, expected_start):
        raise ValueError("Invalid starting state")
    transitions = model.transmat_
    if ((transitions < 0).any() or np.any(transitions[transition_mask == 0] != 0)
            or not np.allclose(transitions.sum(axis=1), 1)
            or np.any(transitions[np.arange(states - 1), np.arange(1, states)] <= 0)):
        raise ValueError("Invalid left-to-right transition probabilities")
    if (model.covars_ < VARIANCE_FLOOR).any() or (model.weights_ <= 0).any():
        raise ValueError("Invalid covariance or mixture weight")
    if not np.allclose(model.weights_.sum(axis=1), 1):
        raise ValueError("Mixture probabilities do not sum to one")


def fit_model(sequences, config, states, mixtures, seed):
    start_time = perf_counter()
    model = new_model(states, mixtures, config, seed)
    if not sequences or any(
        seq.ndim != 2 or seq.shape[1] != FEATURE_DIM or len(seq) < states
        or not np.isfinite(seq).all() for seq in sequences
    ):
        raise ValueError("Expected finite feature sequences with at least one frame per state")
    data, lengths = np.vstack(sequences), [len(seq) for seq in sequences]
    handler = LogCapture()
    logger = logging.getLogger("hmmlearn")
    logger.addHandler(handler)
    try:
        with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            initialize_emissions(model, sequences, seed)
            model.fit(data, lengths)
            validate_model(model)
            history = list(model.monitor_.history)
            final_score = float(model.score(data, lengths))
            if not history or not np.isfinite(history).all() or not np.isfinite(final_score):
                raise ValueError("Nonfinite training likelihood")
    except Exception as exc:
        messages = handler.messages + [str(item.message) for item in caught]
        detail = f" | {' | '.join(messages)}" if messages else ""
        raise ValueError(f"{exc}{detail}") from exc
    finally:
        logger.removeHandler(handler)
    delta = final_score - history[-1]
    stop = ("max_iter" if len(history) >= model.n_iter
            else "tolerance" if 0 <= history[-1] - history[-2] < model.tol else "other")
    return model, {
        "seed": seed, "history": history, "final_score": final_score, "final_delta": delta,
        "iterations": len(history), "stop": stop,
        "warnings": handler.messages + [str(item.message) for item in caught],
        "seconds": perf_counter() - start_time,
        "state_frames": model.effective_state_frames_.tolist(),
    }


def ranked_scores(sequence, models):
    scores = [(class_id, float(model.score(sequence))) for class_id, model in models.items()]
    if not np.isfinite([score for _, score in scores]).all():
        raise ValueError("Nonfinite model likelihood")
    return sorted(scores, key=lambda item: (-item[1], item[0]))


def decode(sequence, model):
    score, path = model.decode(sequence, algorithm="viterbi")
    if (not np.isfinite(score) or path.shape != (len(sequence),) or path[0] != 0
            or np.any((path < 0) | (path >= model.n_components))
            or np.any(model.transmat_[path[:-1], path[1:]] <= 0)):
        raise ValueError("Invalid Viterbi path")
    return float(score), path

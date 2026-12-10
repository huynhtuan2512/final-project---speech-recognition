"""Left-to-right GMM-HMM (diagonal covariance), one model per vowel.

Bài 3 replaces the per-vowel K-means of Bài 2 with one GMM-HMM per vowel:
training = Baum-Welch (EM), recognition = argmax_v log P(O | lambda_v)
(Forward algorithm), optimal state path = Viterbi.
"""

from collections.abc import Mapping, Sequence
import warnings

import numpy as np
from hmmlearn import hmm


HMM_N_ITER = 100
HMM_TOL = 1e-3
HMM_MIN_COVAR = 1e-3
HMM_RANDOM_STATE = 42


def left_to_right_init(n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """pi = [1, 0, ...]; a_ii = a_i,i+1 = 0.5; last state is absorbing (Bakis)."""
    if n_states <= 0:
        raise ValueError("n_states must be positive")
    startprob = np.zeros(n_states)
    startprob[0] = 1.0
    transmat = np.zeros((n_states, n_states))
    for state in range(n_states - 1):
        transmat[state, state] = 0.5
        transmat[state, state + 1] = 0.5
    transmat[-1, -1] = 1.0
    return startprob, transmat


def uniform_state_segments(n_frames: int, n_states: int) -> np.ndarray:
    """State index per frame when a sequence is split into equal parts."""
    chunks = np.array_split(np.arange(n_frames), n_states)
    return np.concatenate(
        [np.full(len(chunk), state, dtype=int) for state, chunk in enumerate(chunks)]
    )


TOPOLOGIES = ("left-right", "ergodic")
COVARIANCE_TYPES = ("diag", "full")


def ergodic_init(n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """Fully connected HMM (used only in the topology experiment)."""
    startprob = np.full(n_states, 1.0 / n_states)
    transmat = np.full((n_states, n_states), 1.0 / n_states)
    return startprob, transmat


def init_vowel_hmm(
    sequences: Sequence[np.ndarray],
    n_states: int,
    n_mix: int,
    random_state: int = HMM_RANDOM_STATE,
    n_iter: int = HMM_N_ITER,
    tol: float = HMM_TOL,
    covariance_type: str = "diag",
    topology: str = "left-right",
) -> hmm.GMMHMM:
    """Build a GMM-HMM and set its initial parameters (before any EM iteration).

    Emission parameters are initialised by uniform segmentation (Rabiner 1989):
    every sequence is split into n_states equal parts and part s gives the
    initial mean/variance of state s, which keeps the left-to-right order.
    """
    if not sequences:
        raise ValueError("At least one training sequence is required")
    if covariance_type not in COVARIANCE_TYPES:
        raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}")
    sequences = [np.asarray(seq, dtype=np.float64) for seq in sequences]
    dim = sequences[0].shape[1]
    if any(seq.ndim != 2 or seq.shape[1] != dim for seq in sequences):
        raise ValueError("All sequences must have shape (n_frames, n_features)")
    if any(seq.shape[0] < n_states for seq in sequences):
        raise ValueError("Every sequence needs at least n_states frames")

    rng = np.random.default_rng(random_state)
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        min_covar=HMM_MIN_COVAR,
        init_params="",
        params="tmcw" if topology == "left-right" else "stmcw",
        random_state=random_state,
    )
    if topology == "left-right":
        model.startprob_, model.transmat_ = left_to_right_init(n_states)
    else:
        model.startprob_, model.transmat_ = ergodic_init(n_states)

    state_frames = [
        np.vstack([np.array_split(seq, n_states)[state] for seq in sequences])
        for state in range(n_states)
    ]
    means = []
    covars = []
    for frames in state_frames:
        mean = frames.mean(axis=0)
        std = frames.std(axis=0)
        # Small random offsets separate the mixtures of one state.
        means.append(mean + 0.1 * std * rng.standard_normal((n_mix, dim)))
        variance = frames.var(axis=0) + HMM_MIN_COVAR
        if covariance_type == "diag":
            covars.append(np.tile(variance, (n_mix, 1)))
        else:
            covars.append(np.tile(np.diag(variance), (n_mix, 1, 1)))
    model.means_ = np.stack(means)
    model.covars_ = np.stack(covars)
    model.weights_ = np.full((n_states, n_mix), 1.0 / n_mix)
    return model


def train_vowel_hmm(
    sequences: Sequence[np.ndarray],
    n_states: int,
    n_mix: int,
    random_state: int = HMM_RANDOM_STATE,
    n_iter: int = HMM_N_ITER,
    tol: float = HMM_TOL,
    covariance_type: str = "diag",
    topology: str = "left-right",
) -> hmm.GMMHMM:
    """Train one GMM-HMM on all MFCC sequences of one vowel with Baum-Welch.

    Initialisation: see ``init_vowel_hmm``. Zero transitions stay zero during
    EM. The log-likelihood after every EM iteration is kept in
    ``model.monitor_.history``.
    """
    model = init_vowel_hmm(sequences, n_states, n_mix, random_state, n_iter, tol,
                           covariance_type, topology)
    sequences = [np.asarray(seq, dtype=np.float64) for seq in sequences]
    observations = np.vstack(sequences)
    lengths = [seq.shape[0] for seq in sequences]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(observations, lengths=lengths)
    return model


def train_vowel_hmm_traced(
    sequences: Sequence[np.ndarray],
    n_states: int,
    n_mix: int,
    random_state: int = HMM_RANDOM_STATE,
    n_iter: int = HMM_N_ITER,
    tol: float = HMM_TOL,
) -> tuple[hmm.GMMHMM, list[dict[str, np.ndarray | float]]]:
    """Same training as ``train_vowel_hmm`` but one EM iteration at a time.

    Returns the model and a snapshot of the parameters before EM (iteration 0)
    and after every iteration: log-likelihood, state means, covariances,
    mixture weights and transition matrix. Used only to visualise how the GMM
    states converge.
    """
    sequences = [np.asarray(seq, dtype=np.float64) for seq in sequences]
    observations = np.vstack(sequences)
    lengths = [seq.shape[0] for seq in sequences]
    model = init_vowel_hmm(sequences, n_states, n_mix, random_state, 1, tol)

    def snapshot() -> dict[str, np.ndarray | float]:
        return {
            "log_likelihood": float(model.score(observations, lengths)),
            "means": model.means_.copy(),
            "covars": model.covars_.copy(),
            "weights": model.weights_.copy(),
            "transmat": model.transmat_.copy(),
        }

    trace = [snapshot()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_iter):
            model.fit(observations, lengths=lengths)
            trace.append(snapshot())
            if abs(trace[-1]["log_likelihood"] - trace[-2]["log_likelihood"]) < tol:
                break
    return model, trace


def train_vowel_hmms(
    sequences_by_vowel: Mapping[str, Sequence[np.ndarray]],
    labels: Sequence[str],
    n_states: int,
    n_mix: int,
    random_state: int = HMM_RANDOM_STATE,
    covariance_type: str = "diag",
    topology: str = "left-right",
) -> dict[str, hmm.GMMHMM]:
    """Train an independent GMM-HMM for each vowel (like K-means per vowel in Bài 2)."""
    models = {}
    for label in labels:
        if label not in sequences_by_vowel or not sequences_by_vowel[label]:
            raise ValueError(f"Missing training sequences for vowel {label!r}")
        models[label] = train_vowel_hmm(
            sequences_by_vowel[label], n_states, n_mix, random_state,
            covariance_type=covariance_type, topology=topology,
        )
    return models


def predict_max_likelihood(
    sequence: np.ndarray,
    models: Mapping[str, hmm.GMMHMM],
    labels: Sequence[str],
) -> tuple[str, dict[str, float]]:
    """Return argmax_v log P(O | lambda_v) and all five log-likelihoods."""
    sequence = np.asarray(sequence, dtype=np.float64)
    scores = {label: float(models[label].score(sequence)) for label in labels}
    predicted = max(labels, key=lambda label: scores[label])
    return predicted, scores


def viterbi_path(model: hmm.GMMHMM, sequence: np.ndarray) -> tuple[float, np.ndarray]:
    """Optimal state sequence and its log-probability (Viterbi)."""
    log_prob, states = model.decode(
        np.asarray(sequence, dtype=np.float64), algorithm="viterbi"
    )
    return float(log_prob), np.asarray(states, dtype=int)


def em_history(model: hmm.GMMHMM) -> list[float]:
    """Total training log-likelihood after each EM iteration."""
    return [float(value) for value in model.monitor_.history]


def free_parameter_count(n_states: int, n_mix: int, dim: int) -> int:
    """Free parameters of one left-to-right, diagonal-covariance GMM-HMM."""
    emissions = n_states * n_mix * 2 * dim + n_states * (n_mix - 1)
    transitions = n_states - 1
    return emissions + transitions

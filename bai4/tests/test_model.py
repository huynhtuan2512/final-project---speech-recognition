from copy import deepcopy

from hmmlearn.hmm import GMMHMM
import numpy as np
import pytest

from speechlab.io import read_config
from speechlab.model import decode, fit_model, ranked_scores, validate_model


@pytest.mark.parametrize("mixtures", [1, 2, 3])
def test_gmm_topology_em_and_viterbi(mixtures):
    cfg = deepcopy(read_config("configs/bt4.yaml")["hmm"])
    cfg["n_iter"] = 10
    rng = np.random.default_rng(14)
    data = [rng.normal(size=(27 + index, 39)) for index in range(6)]
    model, history = fit_model(data, cfg, 3, mixtures, 42)
    validate_model(model)
    assert model.weights_.shape == (3, mixtures)
    assert history["iterations"] == len(history["history"])
    assert min(np.diff(history["history"]), default=0) >= -1e-6
    assert sum(history["state_frames"]) == pytest.approx(sum(map(len, data)))
    np.testing.assert_allclose(model._compute_log_likelihood(data[0]),
                               GMMHMM._compute_log_likelihood(model, data[0]), atol=1e-11)
    score, states = decode(data[0], model)
    assert states.shape == (27,)
    assert score <= model.score(data[0])
    assert ranked_scores(data[0], {"VC002": model, "VC001": model})[0][0] == "VC001"

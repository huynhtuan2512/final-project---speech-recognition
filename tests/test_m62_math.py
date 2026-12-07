"""Independent numerical oracles for M6.2. Synthetic fixtures are test-only."""
from itertools import product

import numpy as np
import pytest
import soundfile as sf
from scipy.special import logsumexp
from scipy.stats import norm

from speechlab.features import spectral_features, mel_filters
from speechlab.io import read_config
from speechlab.model import decode, new_model
from speechlab.preprocessing import preprocess
from speechlab.robust_features import transform_recording

ATOL = 1e-9
RTOL = 1e-10


def compare(actual, reference):
    a, b = np.broadcast_arrays(actual, reference)
    diff = np.abs(a - b)
    return {
        "implementation_first": float(a.flat[0]), "reference_first": float(b.flat[0]),
        "max_abs": float(diff.max()),
        "max_rel_nonzero": float((diff[b != 0] / np.abs(b[b != 0])).max(initial=0)),
        "atol": ATOL, "rtol": RTOL,
        "status": "PASS" if np.allclose(a, b, atol=ATOL, rtol=RTOL) else "FAIL",
    }


def hmm_checks():
    rng = np.random.default_rng(42)
    model = new_model(2, 2, {"n_iter": 100, "tol": .01}, 42)
    model.weights_ = np.array([[.25, .75], [.6, .4]])
    model.means_ = rng.normal(0, .1, (2, 2, 39))
    model.covars_ = rng.uniform(.7, 1.3, (2, 2, 39))
    x = rng.normal(0, .15, (5, 39))
    terms, _ = model._mixture_terms(x)
    gaussian = norm.logpdf(x[:, None, None, :], model.means_,
                           np.sqrt(model.covars_)).sum(-1)
    mixture = gaussian + np.log(model.weights_)
    emission = logsumexp(mixture, axis=2)
    conditional = np.exp(mixture - emission[..., None])
    # Enumerate all legal paths on this tiny fixture. No HMM library in oracle.
    paths = [p for p in product(range(2), repeat=len(x))
             if p[0] == 0 and all(a <= b for a, b in zip(p, p[1:]))]
    joint = np.array([sum(emission[t, s] for t, s in enumerate(p)) +
                      sum(np.log(model.transmat_[a, b]) for a, b in zip(p, p[1:]))
                      for p in paths])
    total = logsumexp(joint)
    posterior = np.zeros((len(x), 2))
    transition_mass = np.zeros((2, 2))
    for path, mass in zip(paths, np.exp(joint - total)):
        posterior[np.arange(len(x)), path] += mass
        for a, b in zip(path, path[1:]):
            transition_mass[a, b] += mass
    joint_mix = posterior[..., None] * conditional
    mass = joint_mix.sum(0)
    expected_mean = (joint_mix[..., None] * x[:, None, None, :]).sum(0) / mass[..., None]
    raw_var = (joint_mix[..., None] *
               (x[:, None, None, :] - expected_mean)**2).sum(0) / mass[..., None]
    expected_cov = np.maximum(raw_var, .01)
    assert (raw_var < .01).any() and (raw_var > .01).any()
    score, path = decode(x, model)
    result = {
        "gaussian_diag": compare(terms - np.log(model.weights_), gaussian),
        "weighted_gaussian": compare(terms, mixture),
        "gmm": compare(model._compute_log_likelihood(x), emission),
        "mixture_posterior": compare(np.exp(terms - model._compute_log_likelihood(x)[..., None]),
                                     conditional),
        "forward": compare(model.score(x), total),
        "viterbi_score": compare(score, joint.max()),
        "viterbi_path": compare(path, paths[int(joint.argmax())]),
    }
    result["viterbi_path"].update(implementation=path.tolist(),
                                  reference=list(paths[int(joint.argmax())]))
    stats = model._initialize_sufficient_statistics()
    lattice, _, post, fwd, bwd = model._fit_log(x)
    model._accumulate_sufficient_statistics(stats, x, lattice, post, fwd, bwd)
    result["state_posterior"] = compare(post, posterior)
    result["e_step_mixture_mass"] = compare(stats["post_mix_sum"], mass)
    result["e_step_first_moment"] = compare(stats["m_n"], np.einsum("tsm,td->smd", joint_mix, x))
    result["e_step_centered_second_moment"] = compare(
        stats["c_n"], (joint_mix[..., None] *
                       (x[:, None, None, :] - model.means_)**2).sum(0))
    model._do_mstep(stats)
    result["m_step_means"] = compare(model.means_, expected_mean)
    result["m_step_variance_and_floor"] = compare(model.covars_, expected_cov)
    result["m_step_weights"] = compare(model.weights_, mass / mass.sum(1, keepdims=True))
    result["m_step_transitions"] = compare(model.transmat_,
                                          transition_mass / transition_mass.sum(1, keepdims=True))
    return result


def dsp_checks(path):
    cfg = read_config("configs/bt4.yaml")
    cfg["robustness"] = {"adaptive": True}
    base = preprocess(path, cfg)
    audio, features = transform_recording(path, cfg)
    n, hop, nfft, bands = 400, 160, 512, 26
    windows = np.array([base.original[i:i+n] for i in range(0, len(base.original)-n+1, hop)])
    ste = 10*np.log10(np.maximum((windows**2).sum(1)/n, 1e-12))
    zcr = ((windows[:, :-1] < 0) != (windows[:, 1:] < 0)).sum(1)/(n-1)
    smoothed = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(ste, 1, mode="edge"), 3), axis=1)
    edge = min(12, max(1, len(ste)//6))
    noise = np.quantile(np.concatenate((smoothed[:edge], smoothed[-edge:])), .25)
    peak = np.argmax(smoothed)
    high = min(smoothed[peak]-4, max(noise+13, smoothed[peak]-25))
    anchors = np.flatnonzero(smoothed >= high)
    center = np.flatnonzero(anchors == peak)[0]
    a = b = center
    while a and anchors[a] - anchors[a-1] <= 14:
        a -= 1
    while b+1 < len(anchors) and anchors[b+1] - anchors[b] <= 14:
        b += 1
    lo, hi = anchors[a], anchors[b]
    low = max(noise+4, high-10)

    def weak(i):
        return smoothed[i] >= low or (smoothed[i] >= low-3 and zcr[i] >= .12)

    for i in range(lo-1, max(-1, lo-9), -1):
        if not weak(i):
            break
        lo = i
    for i in range(hi+1, min(len(ste), hi+9)):
        if not weak(i):
            break
        hi = i
    expected_bounds = [max(0, lo*hop-800), min(len(base.original), hi*hop+n+800)]
    x = audio.speech
    raw = np.array([x[i:i+n] for i in range(0, len(x)-n+1, hop)])
    pre = np.r_[x[0], x[1:]-.97*x[:-1]]
    framed = np.array([pre[i:i+n] for i in range(0, len(x)-n+1, hop)])
    window = .54-.46*np.cos(2*np.pi*np.arange(n)/(n-1))
    basis = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(nfft//2+1))/nfft)
    power = np.abs((framed*window) @ basis)**2/nfft
    hz = 700*((1+8000/700)**(np.arange(bands+2)/(bands+1))-1)
    frequencies = np.arange(nfft//2+1)*16000/nfft
    filters = np.array([np.interp(frequencies, hz[i:i+3], [0,1,0], left=0, right=0)
                        for i in range(bands)])
    cosine = np.sqrt(2/bands)*np.cos(np.pi*np.outer(np.arange(bands)+.5, np.arange(bands))/bands)
    cosine[:, 0] /= np.sqrt(2)
    cepstrum = np.log(np.maximum(power @ filters.T, 1e-12)) @ cosine
    static = np.column_stack((cepstrum[:, 1:13], np.log(np.maximum((raw**2).mean(1), 1e-12))))
    width = min(9, len(static))
    width -= (width+1) % 2
    derivatives = []
    for order in (1, 2):
        values = []
        for t in range(len(static)):
            start = min(max(0, t-width//2), len(static)-width)
            offsets = np.arange(start, start+width)-t
            design = np.column_stack([offsets**i for i in range(order+1)])
            values.append(np.linalg.lstsq(design, static[start:start+width], rcond=None)[0][order]*order)
        derivatives.append(values)
    actual_power, actual_cep = spectral_features(audio, cfg)
    assert features.shape == (len(raw), 39) and np.isfinite(features).all()
    return {"ste_db": compare(base.energy_db, ste), "zcr": compare(base.zcr, zcr),
            "e3_high_db": compare(audio.threshold_db, high),
            "e3_bounds_samples": compare([audio.start, audio.stop], expected_bounds),
            "hamming_fft_power": compare(actual_power, power),
            "mel_filters": compare(mel_filters(16000,nfft,bands), filters),
            "dct": compare(actual_cep, cepstrum),
            "static_c1_c12_energy": compare(features[:, :13], static),
            "delta": compare(features[:, 13:26], derivatives[0]),
            "delta2": compare(features[:, 26:], derivatives[1])}


def test_m62_hmm():
    result = hmm_checks()
    assert all(x["status"] == "PASS" for x in result.values()), result


def test_m62_dsp():
    result = dsp_checks("data/Dataset_NhanDangTuRoiRac/train/A/A01.wav")
    assert all(x["status"] == "PASS" for x in result.values()), result


@pytest.mark.parametrize("case", ["normal", "short", "quiet", "noise", "silence", "invalid", "nonfinite"])
def test_m62_wave_cases(tmp_path, monkeypatch, case):
    import speechlab.robust_features as robust
    cfg = read_config("configs/bt4.yaml")
    cfg["robustness"] = {"adaptive": True}
    path = tmp_path / "fixture.wav"
    x = np.zeros(16000)
    x[4000:10000] = .2*np.sin(2*np.pi*240*np.arange(6000)/16000)
    if case == "noise":
        x += np.random.default_rng(42).normal(0, .008, len(x))
    elif case == "short":
        x = x[:600]
    elif case == "quiet":
        x *= 1e-4
    elif case == "silence":
        x[:] = 0
    elif case == "nonfinite":
        x[500:502] = [np.nan, np.inf]
    if case == "invalid":
        path.write_bytes(b"missing WAV header")
    else:
        sf.write(path, x, 16000, subtype="FLOAT")
    calls = []
    for symbol in ("preprocess", "adaptive_region"):
        original = getattr(robust, symbol)

        def spy(*args, symbol=symbol, original=original, **kwargs):
            calls.append(symbol)
            return original(*args, **kwargs)

        monkeypatch.setattr(robust, symbol, spy)
    if case in ("normal", "noise"):
        audio, features = transform_recording(path, cfg)
        assert calls == ["preprocess", "adaptive_region"]
        assert 0 <= audio.start <= 4000 < 10000 <= audio.stop <= len(x)
        assert features.shape[1] == 39 and np.isfinite(features).all()
    else:
        with pytest.raises(ValueError):
            transform_recording(path, cfg)
        assert calls == ["preprocess"]

"""Read-only M6.2 audit of frozen inputs. Writes only to the supplied new run."""
import csv
from collections import Counter
from dataclasses import fields
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from speechlab.dataset import CLASSES, Sample
from speechlab.evaluation import predict_file, recognize
from speechlab.experiments import snapshot
from speechlab.io import read_config
from speechlab.model import decode, new_model, ranked_scores
from speechlab.persistence import load_bundle, save_bundle
from test_m62_math import compare, dsp_checks, hmm_checks

OUT = Path(sys.argv[1])
OUTPUT = Path("results/bt4-optimization")
BUNDLES = Path("artifacts/models")
DATA = Path("data/Dataset_NhanDangTuRoiRac")
WAV = DATA / "train/A/A01.wav"
NAMES = ["bt4-final", "bt4-rehearsal", "bt4-optimized", "bt4-optimized-rehearsal"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path):
    return {p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def command(name, *args):
    result = subprocess.run([sys.executable, "-B", "-m", *args], capture_output=True,
                            encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    (OUT / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check_returncode()
    return result.stdout


def verify_oof():
    manifest = rows(OUTPUT / "manifest.csv")
    by_id = {r["sample_id"]: r for r in manifest}
    assert len(by_id) == len(manifest) == 1040
    assert all(digest(DATA / r["relative_path"]) == r["sha256"] for r in manifest)
    records = [Sample(**{f.name: r[f.name] for f in fields(Sample)}) for r in manifest]
    protocol = read(OUTPUT / "protocol.json")
    baseline = Path("results/bt4-m6-cv")
    assert all(protocol[k] == v == read(baseline/"protocol.json")[k]
               for k, v in snapshot(read_config("configs/bt4.yaml"), records).items())
    assert protocol["folds"] == read(baseline/"protocol.json")["folds"]
    for field, filename in (("pipeline_sha256", "robust_features.py"), ("runner_sha256", "optimize.py")):
        assert protocol[field] == digest(Path("src/speechlab") / filename)
    report = {}
    for name, folder, config, oof in (
        ("baseline", baseline/"folds", "S6M1", "baseline-oof.csv"),
        ("optimized", OUTPUT/"grid", "S5M2", "selected-oof.csv"),
    ):
        seen, correct_counts, speakers = set(), [], Counter()
        exported = {r["sample_id"]: r for r in rows(OUTPUT/oof)}
        assert len(exported) == 1040
        for fold, held in enumerate(protocol["folds"], 1):
            test = {i for i, r in by_id.items() if r["speaker_id"] in held}
            train = set(by_id)-test
            assert len(test) == 208 and len(train) == 832
            assert not ({by_id[i]["sha256"] for i in test} & {by_id[i]["sha256"] for i in train})
            assert not ({by_id[i]["speaker_id"] for i in test} & {by_id[i]["speaker_id"] for i in train})
            checkpoint = read(folder/f"{config}-F{fold}.json")
            preds = checkpoint["predictions"]
            assert checkpoint["metrics"]["status"] == "ok" and checkpoint["metrics"]["models_ok"] == 52
            assert len(preds) == 208 and {r["sample_id"] for r in preds} == test
            assert not (seen & test)
            seen |= test
            count = 0
            for r in preds:
                i = r["sample_id"]
                assert r["true_id"] == by_id[i]["class_id"] and r["speaker_id"] == by_id[i]["speaker_id"]
                assert r["pred_id"] in CLASSES and np.isfinite(r["score"])
                assert exported[i]["pred_id"] == r["pred_id"] and int(exported[i]["fold"]) == fold
                assert float(exported[i]["score"]) == r["score"]
                ok = int(r["true_id"] == r["pred_id"])
                assert r["correct"] == ok == int(exported[i]["correct"])
                count += ok
                speakers[r["speaker_id"]] += ok
            assert count == checkpoint["metrics"]["correct"]
            correct_counts.append(count)
        assert seen == set(by_id)
        report[name] = dict(fold_correct=correct_counts, correct=sum(correct_counts), total=len(seen),
                            accuracy=100*sum(correct_counts)/len(seen),
                            fold_std_pp=statistics.pstdev(100*x/208 for x in correct_counts),
                            correct_by_speaker=dict(speakers))
    return report


def bundle_models():
    models, scaler, labels, cfg, meta = load_bundle(BUNDLES/"bt4-optimized")
    assert tuple(models) == CLASSES and (meta["states"], meta["mixtures"]) == (5, 2)
    assert cfg["robustness"] == {"adaptive": True}
    for path in (BUNDLES/"bt4-optimized", BUNDLES/"bt4-optimized-rehearsal"):
        assert read(path/"manifest.json")["selection_sha256"] == digest(OUTPUT/"selection.json")
    hist = read(BUNDLES/"bt4-optimized/em.json")
    _, seq, _ = recognize(WAV, models, scaler, cfg)
    output = []
    for cid, m in models.items():
        assert m.startprob_.shape == (5,) and np.array_equal(m.startprob_, [1,0,0,0,0])
        assert m.means_.shape == m.covars_.shape == (5,2,39) and m.covariance_type == "diag"
        assert m.weights_.shape == (5,2) and np.all(m.weights_ > 0)
        np.testing.assert_allclose(m.weights_.sum(1), 1)
        assert np.isfinite(m.means_).all() and np.isfinite(m.covars_).all() and m.covars_.min() >= .01
        a = m.transmat_
        assert a.shape == (5,5) and np.isfinite(a).all() and (a >= 0).all()
        assert np.all(a[(np.eye(5)+np.eye(5,k=1)) == 0] == 0)
        assert np.all(a[np.arange(4), np.arange(1,5)] > 0)
        np.testing.assert_allclose(a.sum(1), 1)
        score = m.score(seq)
        vs, path = decode(seq, m)
        assert np.isfinite(score) and vs <= score + 1e-9
        h = hist[cid]
        steps = np.diff(h["history"])
        assert np.isfinite(h["history"]).all() and np.isfinite(h["final_score"])
        assert h["iterations"] == len(h["history"])
        expected = "max_iter" if h["iterations"] == cfg["hmm"]["n_iter"] else "tolerance"
        assert h["stop"] == expected
        if expected == "tolerance":
            assert 0 <= steps[-1] < cfg["hmm"]["tol"]
        output.append(dict(class_id=cid, label=labels[cid], iterations=h["iterations"], stop=h["stop"],
                           minimum_variance=float(m.covars_.min()), last_logged_delta=float(steps[-1]),
                           minimum_logged_delta=float(steps.min()), final_rescore_delta=h["final_delta"],
                           warning_count=len(h["warnings"]), forward=score, viterbi=vs,
                           viterbi_path_length=len(path)))
    with (OUT/"model-parameters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    clone = OUT/"bundle-roundtrip"
    save_bundle(clone, models, scaler, hist, labels, cfg, meta)
    reloaded = load_bundle(clone)
    np.testing.assert_array_equal(scaler.transform(seq), reloaded[1].transform(seq))
    assert ranked_scores(seq, models) == ranked_scores(seq, reloaded[0])
    # Check each guard independently by modifying only the audit copy.
    manifest = clone/"manifest.json"
    original = manifest.read_text(encoding="utf-8")
    guards = {}
    for key in ("feature_version", "robustness_sha256"):
        try:
            manifest.write_text(json.dumps({**json.loads(original), key: "audit-invalid"}),
                                encoding="utf-8")
            load_bundle(clone)
        except ValueError as exc:
            guards[key] = str(exc)
        else:
            raise AssertionError(f"Expected rejection for {key}")
        finally:
            manifest.write_text(original, encoding="utf-8")
    # Version drift and a compatible changed scoring implementation are accepted.
    (clone/"versions.json").write_text('{"hmmlearn":"0.0.audit"}', encoding="utf-8")
    load_bundle(clone)

    def altered(*args, **kwargs):
        model = new_model(*args, **kwargs)
        original_score = model.score
        model.score = lambda *a, **kw: original_score(*a, **kw) + 1.0
        return model

    with patch("speechlab.persistence.new_model", altered):
        simulated = load_bundle(clone)
        assert abs(simulated[0]["VC001"].score(seq)-models["VC001"].score(seq)-1) < 1e-9
    shutil.rmtree(clone)
    return {"models": len(output), "fixture": str(WAV), "stop": dict(Counter(x["stop"] for x in output)),
            "max_iter": [r for r in output if r["stop"] == "max_iter"], "roundtrip_exact": True,
            "rejected": guards, "accepts_changed_version_metadata": True,
            "accepts_simulated_model_logic_change": True}


def main():
    before = {n: tree(BUNDLES/n) for n in NAMES}
    historical = read(Path("results/bt4-post-refactor/bundle-sha256.json"))
    matched = {n: prior == before[n] for n, prior in historical.items() if n in before}
    assert matched and all(matched.values())
    write("numerical.json", {"GMM_HMM": hmm_checks(), "DSP": dsp_checks(WAV)})
    write("oof-audit.json", verify_oof())
    write("model-audit.json", bundle_models())
    command("pip-check", "pip", "check")
    regressions = {}
    for name, historical_run, single in (
        ("bt4-final", "bt4-m61-rehearsal-baseline", "baseline"),
        ("bt4-optimized", "bt4-m61-rehearsal", "optimized"),
    ):
        wav = WAV if single == "baseline" else DATA/"train/I/I01.wav"
        value = json.loads(command(single+"-predict", "speechlab.cli", "predict",
                                   "--model", str(BUNDLES/name), "--wav", str(wav)))
        assert len(value["scores"]) == 52 and value == read(OUTPUT/(single+"-CLI.json"))
        assert predict_file(wav, BUNDLES/name, 52) == value
        copied = OUT/"ZZ52.wav"
        shutil.copyfile(wav, copied)
        try:
            assert predict_file(copied, BUNDLES/name, 52) == value
        finally:
            copied.unlink()
        run = OUT/(single+"-rehearsal")
        # CLI output root is fixed; use runner directly to keep results in the audit folder.
        from speechlab.evaluation import evaluate
        rehearsal = "bt4-rehearsal" if single == "baseline" else name+"-rehearsal"
        evaluate(BUNDLES/rehearsal, Path("data/validation-A-D"), run, split="validation")
        old = Path("results")/historical_run
        files = ["predictions.csv", "scores.csv", "matrix_counts.csv", "viterbi.json"]
        files.extend(f"viterbi/sample-{i:02}.csv" for i in range(1,6))
        same = {f: digest(run/f) == digest(old/f) for f in files}
        regressions[single] = dict(wav=str(wav), cli_exact=True, rename_exact=True, artifact_exact=same,
                                   correct=read(run/"metrics.json")["correct"])
        assert all(same.values()), (single, same)
    write("regression.json", regressions)
    after = {n: tree(BUNDLES/n) for n in NAMES}
    assert before == after
    write("bundle-sha256.json", {"unchanged_during_audit": True, "historical_matches": matched,
                                "file_counts": {n: len(m) for n,m in after.items()}, "sha256": after})
    write("environment.json", {"python": sys.version, **{k: version(k) for k in
          ("numpy", "scipy", "hmmlearn", "scikit-learn", "soundfile")}})
    print("M6.2 audit complete")


if __name__ == "__main__":
    main()

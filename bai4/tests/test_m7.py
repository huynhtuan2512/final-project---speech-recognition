"""Integration checks for the reviewed compatibility profile and studio routes."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import pytest

from speechlab.ui import compatibility
from speechlab.ui.runs import archive_run, launch

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT/"configs/bt4-compatibility.json"
BUNDLE = ROOT/"artifacts/models/bt4-optimized"
WAV = ROOT/"data/Dataset_NhanDangTuRoiRac/train/A/A01.wav"


def test_m7_compatibility_and_bundle_drift(tmp_path):
    copy = shutil.copytree(BUNDLE, tmp_path/"bundle")
    assert compatibility.check(copy, PROFILE)["status"] == "Compatible"
    assert compatibility.check(copy, tmp_path/"absent.json")["status"] == "Warning"
    (copy/"versions.json").write_text('{"hmmlearn": "0.0"}', encoding="utf-8")
    assert compatibility.check(copy, PROFILE)["status"] == "Incompatible"
    with pytest.raises(ValueError, match="Incompatible"):
        launch(copy, WAV.parent, tmp_path/"runs", PROFILE, split="official")
    assert not (tmp_path/"runs").exists()


def test_m7_source_and_version_drift(tmp_path, monkeypatch):
    for name in compatibility.CORE:
        shutil.copyfile(compatibility.SOURCE/f"{name}.py", tmp_path/f"{name}.py")
    assert compatibility.check(BUNDLE, PROFILE, source=tmp_path)["status"] == "Compatible"
    with (tmp_path/"model.py").open("ab") as stream:
        stream.write(b"\n# test-only change\n")
    assert compatibility.check(BUNDLE, PROFILE, source=tmp_path)["status"] == "Incompatible"
    env = compatibility.environment()
    monkeypatch.setattr(compatibility, "environment", lambda: {**env, "hmmlearn": "0.0"})
    assert compatibility.check(BUNDLE, PROFILE)["status"] == "Incompatible"


def test_m7_train_hash_is_blocked_and_exported(tmp_path):
    wavs = tmp_path/"wavs"
    wavs.mkdir()
    shutil.copyfile(WAV, wavs/"X01.wav")
    output, record = launch(BUNDLE, wavs, tmp_path/"runs", PROFILE, split="official")
    assert record["status"] == "failed"
    assert record["result"]["accuracy"] is None and record["result"]["predicted"] == 0
    assert "already used for training" in (output/"evaluation/predictions.csv").read_text()
    target = tmp_path/"run.zip"
    archive_run(output/"evaluation", target)
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read("evaluation/run.json"))["status"] == "failed"


def test_m7_all_pages_and_mode_switch():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from speechlab.ui.studio import PAGES

    app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=45).run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (page, app.exception)
        assert not app.error, (page, app.error)
        if page == "Evaluation":
            assert app.text_input(key="folder-validation").value == "data/validation-A-D"
        if page == "Exam Mode":
            assert app.text_input(key="folder-official").value == ""
            assert any("Compatible" in caption.value for caption in app.caption)
    app.sidebar.selectbox[0].set_value("Baseline")
    app.sidebar.radio[0].set_value("Model Inspector").run()
    assert not app.error and any("bt4-final" in item.value for item in app.markdown)

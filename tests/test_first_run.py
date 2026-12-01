"""First-run experience without data or weights: clear messages instead of tracebacks, an honest
`mritrust doctor`, and an app that labels precomputed reports apart from live inference."""
import json
import sys

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import mritrust.api.main as api
from mritrust import cli, doctor
from mritrust.config import MissingInput, REPO_ROOT, reports_dir
from mritrust.models.architectures import build_model
from mritrust.config import default_run
from mritrust.models.predict import DEFAULT_RUN, CheckpointMissing, default_checkpoint

STATIC = REPO_ROOT / "src" / "mritrust" / "api" / "static"


@pytest.fixture
def no_data(monkeypatch, tmp_path):
    monkeypatch.setenv("MRITRUST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MRITRUST_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("MRITRUST_CHECKPOINT", raising=False)
    return tmp_path


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["mritrust", *args])
    cli.main()


# --------------------------------------------------------------------- doctor
def test_doctor_default_run_matches_predictor(monkeypatch):
    monkeypatch.delenv("MRITRUST_CHECKPOINT", raising=False)
    assert DEFAULT_RUN == default_run()
    assert doctor.check_local()["checkpoint"]["path"] == str(default_checkpoint())


def test_doctor_on_a_fresh_clone(no_data, capsys):
    r = doctor.run()
    assert r["ok"] and r["committed"]["split_checksums"]["ok"]
    assert r["committed"]["results_report"]["ok"] and r["committed"]["audit_report"]["ok"]
    assert not r["local"]["prepared_images"]["ok"] and not r["local"]["checkpoint"]["ok"]
    assert r["capabilities"]["integrity_checks"] and not r["capabilities"]["live_inference"]
    assert not r["capabilities"]["retrain_and_regenerate_reports"]
    doctor.main(["--json"])
    assert json.loads(capsys.readouterr().out)["capabilities"]["live_inference"] is False
    doctor.main([])
    out = capsys.readouterr().out
    assert "mritrust download" in out and "not a medical device" in out


def test_doctor_fails_when_committed_splits_are_damaged(no_data, monkeypatch):
    import mritrust.verify as verify

    monkeypatch.setattr(verify, "check_split_checksums", lambda: {"ok": False, "mismatched": ["F-P_seed0.csv"]})
    assert doctor.run()["ok"] is False
    with pytest.raises(SystemExit):
        doctor.main([])


def test_doctor_reports_pins(no_data):
    rows = {p["package"]: p for g in doctor.check_packages().values() for p in g["packages"]}
    assert rows["torch"]["pinned"] and rows["numpy"]["installed"]


# --------------------------------------------------------------------- missing data
def test_cache_build_without_data_explains_and_writes_nothing(no_data):
    from mritrust.data.cache import build_cache

    with pytest.raises(MissingInput, match="mritrust download"):
        build_cache()
    assert not (no_data / "data").exists()


def test_image_cache_missing_is_explained(no_data):
    from mritrust.data.cache import ImageCache

    with pytest.raises(MissingInput, match="mritrust cache"):
        ImageCache()


def test_cli_prints_missing_input_without_traceback(no_data, monkeypatch):
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, "cache")
    assert str(e.value).startswith("mritrust cache: ") and "mritrust prepare" in str(e.value)


def test_checkpoint_missing_is_a_missing_input():
    assert issubclass(CheckpointMissing, MissingInput) and issubclass(CheckpointMissing, FileNotFoundError)


def test_serve_without_app_extras_explains(monkeypatch):
    from importlib import util

    real = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda n, *a: None if n == "fastapi" else real(n, *a))
    with pytest.raises(SystemExit, match=r"requirements.txt"):
        _cli(monkeypatch, "serve")


def test_version(monkeypatch, capsys):
    _cli(monkeypatch, "--version")
    assert capsys.readouterr().out.startswith("mritrust ")


# --------------------------------------------------------------------- app: precomputed vs live
def test_health_lists_precomputed_reports_without_a_checkpoint(no_data):
    with TestClient(api.app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is False
        pr = h["precomputed_reports"]
        assert pr["results"]["available"] and pr["audit"]["available"]
        stored = json.loads((reports_dir() / "results" / "summary.json").read_text())
        assert pr["results"]["generated_at"] == stored["generated_at"]
        # the precomputed views keep working with no checkpoint, and serve the stored files unchanged
        assert c.get("/api/results").json() == stored
        assert c.get("/api/audit").status_code == 200
        assert c.get("/api/model").status_code == 503


def test_model_card_labels_fx_as_stress_test(monkeypatch, tmp_path):
    run = tmp_path / "F-P__smallcnn__s0"
    run.mkdir()
    torch.save({"model": build_model("smallcnn", 3, pretrained=False).state_dict(), "model_name": "smallcnn",
                "classes": ["glioma", "meningioma", "pituitary"], "protocol": "F-P", "seed": 0, "epoch": 0,
                "val_macro_f1": 0.0, "input_size": 224}, run / "best.pt")
    (run / "metrics.json").write_text(json.dumps({"external_F-X": {"accuracy": 0.5, "macro_f1": 0.5, "n": 394}}))
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(run / "best.pt"))
    with TestClient(api.app) as c:
        card = c.get("/api/model").json()
    assert "not an independent external" in card["external_metrics_note"]


def test_ui_labels_provenance_and_never_calls_fx_external():
    js = "\n".join((STATIC / f).read_text() for f in ("views.js", "app.js", "pages.js"))
    assert '"Live inference"' in js and '"Precomputed"' in js
    assert js.count('prov("pre"') >= 6 and js.count('prov("live"') == 1
    assert "External evaluation" not in js and "different dataset the model never saw" not in js
    assert 'id="mode"' in (STATIC / "index.html").read_text()


def test_ui_has_no_mock_prediction_path():
    js = (STATIC / "app.js").read_text()
    # predictions are only ever rendered from the /api/predict response
    assert js.count("renderResult(") == 2 and 'const url = "/api/predict"' in js and "fetchJSON(url, { method: \"POST\"" in js
    assert not np.any([w in js.lower() for w in ("mock", "fake_pred", "demo_prediction")])


def test_sanity_run_without_checkpoints_is_explained(no_data, monkeypatch):
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, "sanity", "run")
    assert "No F-P seed-0 checkpoints" in str(e.value)

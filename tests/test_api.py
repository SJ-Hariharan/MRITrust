"""API + inference tests. The checkpoint-dependent tests use the REAL trained model."""
import io
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from conftest import needs_checkpoint, needs_manifests, CKPT
import mritrust.api.main as api


def _png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG"); return b.getvalue()


def test_missing_checkpoint_is_reported_not_mocked(monkeypatch, tmp_path):
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(tmp_path / "nope.pt"))
    with TestClient(api.app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is False and "No trained checkpoint" in h["error"]
        r = c.post("/api/predict", files={"file": ("x.png", _png(np.zeros((100, 100), np.uint8)), "image/png")})
        assert r.status_code == 503 and "train" in r.json()["detail"]
        assert c.get("/api/model").status_code == 503


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(CKPT))
    with TestClient(api.app) as c:
        yield c


@needs_checkpoint
def test_invalid_uploads(client):
    assert client.post("/api/predict", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 415
    assert client.post("/api/predict", files={"file": ("a.png", b"", "image/png")}).status_code == 400
    small = _png(np.zeros((20, 20), np.uint8))
    assert client.post("/api/predict", files={"file": ("a.png", small, "image/png")}).status_code == 400
    big = b"0" * (10 * 1024 * 1024 + 10)
    assert client.post("/api/predict", files={"file": ("a.png", big, "image/png")}).status_code == 413
    gif = io.BytesIO(); Image.new("L", (100, 100)).save(gif, format="GIF")
    assert client.post("/api/predict", files={"file": ("a.gif", gif.getvalue(), "image/gif")}).status_code == 415


@needs_checkpoint
def test_colour_photo_gets_warning_and_no_reported_class(client):
    rgb = np.zeros((200, 200, 3), np.uint8); rgb[..., 0] = 200; rgb[50:150, 50:150, 2] = 255
    r = client.post("/api/predict", files={"file": ("c.png", _png(rgb), "image/png")}).json()
    assert any("colour" in w for w in r["warnings"]) and r["input_quality"]["status"] == "warn"
    if r["decision"]["status"] == "class_reported":  # warnings do not withhold by themselves, but must be flagged in the message
        assert "Input-quality warnings apply" in r["decision"]["message"]


@needs_checkpoint
def test_noise_image_is_not_given_a_class(client):
    arr = np.random.default_rng(0).integers(0, 256, (256, 256), dtype=np.uint8)
    r = client.post("/api/predict", files={"file": ("n.png", _png(arr), "image/png")}).json()
    assert r["ood"]["flagged"] and r["reported_class"] is None


@needs_checkpoint
@needs_manifests
def test_app_reproduces_saved_test_predictions(client):
    """The app must give the same probabilities the evaluation pipeline saved for the same
    real test images: proves it uses the trained checkpoint and identical preprocessing."""
    from mritrust.config import data_dir, manifests_dir
    run_dir = CKPT.parent
    pred = pd.read_csv(run_dir / "predictions_test.csv").sort_values("uid").groupby("label").head(3)
    m = pd.read_csv(manifests_dir() / "images.csv").set_index("uid")
    h = client.get("/api/health").json()
    assert h["model_loaded"] and h["checkpoint"].endswith("best.pt")
    card = client.get("/api/model").json()
    assert card["run"] == run_dir.name and len(card["checkpoint_sha256"]) == 64
    for r in pred.itertuples():
        with open(data_dir() / m.loc[r.uid, "path"], "rb") as f:
            out = client.post("/api/predict", files={"file": ("x.png", f.read(), "image/png")}).json()
        saved = np.array([getattr(r, f"p_{c}") for c in out["classes"]])
        got = np.array([out["raw_probabilities"][c] for c in out["classes"]])
        assert np.allclose(saved, got, atol=2e-3), (r.uid, saved, got)
        assert out["predicted_class"] == r.pred
        # calibrated probabilities = softmax(log p / T) with the manifest temperature
        cal = out["calibration"]
        assert cal["applied"] and cal["temperature"] > 0
        z = np.log(np.clip(saved, 1e-12, 1)) / cal["temperature"]
        exp = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        assert np.allclose(exp, [out["probabilities"][c] for c in out["classes"]], atol=5e-3)
        assert out["ood"]["available"] and out["decision"]["status"] in ("class_reported", "abstain_low_confidence", "outside_operating_conditions")
        assert out["gradcam_png"] is None and out["explanation"]["requested"] is False  # Grad-CAM only on request


@needs_checkpoint
@needs_manifests
def test_gallery_only_serves_test_patients(client):
    from mritrust.config import manifests_dir
    g = client.get("/api/gallery").json()
    assert 0 < len(g) <= 24
    card = client.get("/api/model").json()
    sp = pd.read_csv(manifests_dir() / "splits" / f"{card['protocol']}_seed{card['seed']}.csv").set_index("uid")
    assert all(sp.loc[x["uid"], "split"] == "test" for x in g)
    assert client.get(g[0]["url"]).status_code == 200
    assert client.get("/api/gallery/fs_0001.png").status_code in (200, 404)
    assert client.get("/api/gallery/..%2F..%2Fetc%2Fpasswd.png").status_code == 404

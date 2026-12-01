"""Release-safety tests that need no downloaded data (run in CI).

Covers: committed split integrity and the overwrite guard, test leakage, corrupted /
malicious / missing checkpoints, upload input handling, that uploads are never written
to disk or logs, the local-only bind of `mritrust serve`, and importer safety.
"""
import io
import logging
import pickle
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import mritrust.api.main as api
from mritrust.config import manifests_dir
from mritrust.data.split import CHECKSUMS, main as split_main, verify_split_file
from mritrust.evaluation.metrics import aggregate_by_cluster, class_wise, class_wise_with_ci
from mritrust.models.architectures import build_model
from mritrust.runs_import import ImportError_, import_runs

SPLITS = manifests_dir() / "splits"


def _png(arr, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format=fmt)
    return b.getvalue()


# --------------------------------------------------------------------- splits
def test_committed_splits_match_checksums():
    from mritrust.verify import check_split_checksums

    r = check_split_checksums()
    assert r["ok"], r
    assert r["files"] == 16


def test_split_command_refuses_to_overwrite(tmp_path):
    (tmp_path / "F-P_seed0.csv").write_text("uid,label,split\n")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        split_main(["--out", str(tmp_path)])
    assert (tmp_path / "F-P_seed0.csv").read_text() == "uid,label,split\n"


def test_tampered_split_is_rejected(tmp_path):
    shutil.copy(SPLITS / CHECKSUMS, tmp_path / CHECKSUMS)
    sp = pd.read_csv(SPLITS / "F-P_seed0.csv")
    sp.loc[sp.index[0], "split"] = "test" if sp.split.iloc[0] != "test" else "train"
    sp.to_csv(tmp_path / "F-P_seed0.csv", index=False)
    with pytest.raises(RuntimeError, match="does not match"):
        verify_split_file(tmp_path / "F-P_seed0.csv")
    assert verify_split_file(SPLITS / "F-P_seed0.csv")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fp_test_patients_never_seen_in_training(seed):
    """Patient IDs straight from the manifest (not the audit): F-P partitions are patient-disjoint."""
    m = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "patient_id"], dtype={"patient_id": str})
    d = pd.read_csv(SPLITS / f"F-P_seed{seed}.csv").merge(m, on="uid")
    parts = {s: set(g.patient_id) for s, g in d.groupby("split")}
    assert not parts["test"] & parts["train"] and not parts["test"] & parts["val"] and not parts["train"] & parts["val"]
    assert d.uid.is_unique and len(d) == 3064


def test_each_image_in_exactly_one_partition():
    for f in SPLITS.glob("*_seed*.csv"):
        d = pd.read_csv(f)
        assert d.uid.is_unique, f.name
        assert set(d.split) <= {"train", "val", "test"}, f.name


# --------------------------------------------------------------------- metrics
def test_class_wise_and_patient_aggregation():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.9 + 0.1 / 3
    cw = class_wise(y, p, ["a", "b", "c"])
    assert cw["a"]["sensitivity"] == 0.5 and cw["a"]["specificity"] == 0.75
    assert cw["b"]["tp"] == 2 and cw["b"]["fp"] == 1
    ids, yl, pl = aggregate_by_cluster(y, p, np.array(["p1", "p1", "p2", "p2", "p3", "p3"]))
    assert list(yl) == [0, 1, 2] and np.allclose(pl.sum(1), 1)
    with pytest.raises(ValueError):
        aggregate_by_cluster(y, p, np.array(["p1"] * 6))
    ci = class_wise_with_ci(y, p, np.arange(6), ["a", "b", "c"], n_boot=200)
    assert "sensitivity" in ci["b"]["ci95"]


# --------------------------------------------------------------------- checkpoints and the API
@pytest.fixture
def tiny_ckpt(tmp_path):
    """A real (randomly initialised) SmallCNN checkpoint in the training format: exercises the app without data."""
    m = build_model("smallcnn", 3, pretrained=False)
    p = tmp_path / "run" / "best.pt"
    p.parent.mkdir()
    torch.save({"model": m.state_dict(), "model_name": "smallcnn", "classes": ["glioma", "meningioma", "pituitary"],
                "protocol": "F-P", "seed": 0, "epoch": 0, "val_macro_f1": 0.0, "input_size": 224}, p)
    return p


@pytest.fixture
def client(monkeypatch, tiny_ckpt):
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(tiny_ckpt))
    with TestClient(api.app) as c:
        yield c


def test_corrupted_checkpoint_is_reported(monkeypatch, tmp_path):
    bad = tmp_path / "best.pt"
    bad.write_bytes(b"\x00not a checkpoint" * 100)
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(bad))
    with TestClient(api.app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is False and h["error"].startswith("Failed to load checkpoint")
        assert c.post("/api/predict", files={"file": ("x.png", _png(np.zeros((100, 100), np.uint8)), "image/png")}).status_code == 503


class _Evil:
    def __reduce__(self):
        import os
        return (os.system, ("touch PWNED_BY_PICKLE",))


def test_malicious_checkpoint_is_not_executed(monkeypatch, tmp_path):
    p = tmp_path / "best.pt"
    with open(p, "wb") as f:
        pickle.dump({"model": _Evil()}, f)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(p))
    with TestClient(api.app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
    assert not (tmp_path / "PWNED_BY_PICKLE").exists()


def test_truncated_checkpoint_is_reported(monkeypatch, tiny_ckpt):
    data = tiny_ckpt.read_bytes()
    tiny_ckpt.write_bytes(data[: len(data) // 2])
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(tiny_ckpt))
    with TestClient(api.app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False


def test_prediction_with_synthetic_checkpoint(client):
    rng = np.random.default_rng(0)
    r = client.post("/api/predict", files={"file": ("x.png", _png(rng.integers(0, 255, (256, 256), dtype=np.uint8)), "image/png")})
    assert r.status_code == 200
    out = r.json()
    assert set(out["probabilities"]) == {"glioma", "meningioma", "pituitary"}
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-5
    assert "Not a medical device" in out["disclaimer"] and "no 'no tumour' class" in out["disclaimer"]


def test_input_validation(client):
    post = lambda data, name="a.png": client.post("/api/predict", files={"file": (name, data, "application/octet-stream")})
    assert post(b"").status_code == 400
    assert post(b"not an image").status_code == 415
    assert post(_png(np.zeros((20, 20), np.uint8))).status_code == 400
    assert post(_png(np.zeros((100, 5000), np.uint8))).status_code == 400
    assert post(b"0" * (10 * 1024 * 1024 + 10)).status_code == 413
    gif = io.BytesIO()
    Image.new("L", (100, 100)).save(gif, format="GIF")
    assert post(gif.getvalue(), "a.gif").status_code == 415
    good = _png(np.full((128, 128), 100, np.uint8))
    assert post(good[: len(good) // 2]).status_code == 415  # truncated file
    rgba = np.zeros((128, 128, 4), np.uint8)
    rgba[..., 3] = 255
    assert post(_png(rgba)).status_code == 422  # decodes, but blank: rejected as empty input
    rgba[32:96, 32:96, :3] = 120
    assert post(_png(rgba)).status_code == 200


def test_huge_declared_dimensions_rejected_before_decoding(client):
    """Small files whose headers claim huge images are refused without decoding the pixels."""
    from unittest import mock

    for side, expected in ((6000, 400), (20000, 415)):  # 6000 px: size gate; 20000 px: Pillow's decompression-bomb guard
        b = io.BytesIO()
        Image.new("L", (side, side)).save(b, format="PNG", optimize=True)
        assert len(b.getvalue()) < 10 * 1024 * 1024
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("decoded")) if side == 6000 else mock.MagicMock():
            r = client.post("/api/predict", files={"file": ("big.png", b.getvalue(), "image/png")})
        assert r.status_code == expected, (side, r.status_code)


def test_uploads_are_not_stored_or_logged(client, tmp_path, monkeypatch, caplog):
    import os
    import tempfile

    monkeypatch.chdir(tmp_path)
    marker = "UPLOAD_MARKER_7f3a"
    before = {p for d in (tmp_path, tempfile.gettempdir()) for p in os.listdir(d)}
    caplog.set_level(logging.DEBUG)
    arr = np.random.default_rng(1).integers(0, 255, (200, 200), dtype=np.uint8)
    r = client.post("/api/predict", files={"file": (f"{marker}.png", _png(arr), "image/png")})
    assert r.status_code == 200
    after = {p for d in (tmp_path, tempfile.gettempdir()) for p in os.listdir(d)}
    assert not {p for p in after - before if marker in p or p.endswith(".png")}
    assert marker not in caplog.text and marker not in r.text


def test_serve_binds_localhost_only(monkeypatch):
    import sys

    import uvicorn

    from mritrust import cli

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: seen.update(host=host, port=port))
    monkeypatch.setattr(sys, "argv", ["mritrust", "serve", "8123"])
    cli.main()
    assert seen == {"host": "127.0.0.1", "port": 8123}


# --------------------------------------------------------------------- importer
def _zip(tmp_path, members):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        for name, data in members.items():
            f.writestr(name, data)
    return z


@pytest.mark.parametrize("name", ["runs/F-P__resnet18_ft__s0/last.pt", "reports/results/summary.json",
                                  "mritrust_runs/F-P__resnet18_ft__s0/metrics.json", "runs/F-P__resnet18_ft__s0/evil.py"])
def test_importer_refuses_unexpected_files(tmp_path, name):
    z = _zip(tmp_path, {"runs/F-P__resnet18_ft__s0/metrics.json": "{}", name: b"x"})
    with pytest.raises(ImportError_):
        import_runs(z, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_notebook_export_is_accepted_by_importer(tmp_path):
    """The archive the Colab/Kaggle notebook writes must pass `mritrust import-runs` (and skip last.pt)."""
    import json
    import re

    from mritrust.config import REPO_ROOT
    from mritrust.runs_import import ALLOWED_FILES

    nb = json.loads((REPO_ROOT / "notebooks" / "train_colab.ipynb").read_text())
    code = "".join(nb["cells"][-1]["source"])
    pat = re.search(r"ALLOWED = re.compile\(r'(.+?)'\)", code).group(1)
    assert pat == ALLOWED_FILES.pattern
    src = tmp_path / "drive_runs" / "F-P__resnet18_ft__s0"
    src.mkdir(parents=True)
    for f in ("metrics.json", "config.json", "history.csv", "predictions_test.csv", "best.pt", "last.pt"):
        (src / f).write_text(f)
    z = tmp_path / "export.zip"
    with zipfile.ZipFile(z, "w") as zz:  # same logic as the notebook cell
        for f in sorted(p.name for p in src.iterdir()):
            if re.match(pat, f):
                zz.write(src / f, f"runs/{src.name}/{f}")
    plan = import_runs(z, tmp_path / "runs")
    assert len(plan.new_files) == 5 and not (tmp_path / "runs" / src.name / "last.pt").exists()


def test_committed_manifests_hold_only_pseudonymous_patient_ids():
    """Raw Figshare PIDs (some shaped like hospital record numbers) are never committed."""
    from mritrust.data.hashing import pseudonymise_pid

    m = pd.read_csv(manifests_dir() / "images.csv", usecols=["dataset", "patient_id"], dtype=str)
    a = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["linked_pid"], dtype=str)
    ids = pd.concat([m.patient_id.dropna(), a.linked_pid.dropna()])
    assert ids.str.fullmatch(r"P[0-9a-f]{10}").all()
    assert m[m.dataset == "figshare"].patient_id.nunique() == 233
    assert pseudonymise_pid("100360") == pseudonymise_pid("100360") != pseudonymise_pid("100361")

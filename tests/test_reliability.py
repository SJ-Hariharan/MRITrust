"""Calibration, abstention, OOD scores, model selection, error analysis, Grad-CAM check helpers,
preprocessing consistency, the model manifest and the reliability-aware API. No dataset needed
except where marked."""
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from scipy.special import softmax

import mritrust.api.main as api
from conftest import CKPT, needs_checkpoint
from mritrust.config import REPO_ROOT, manifests_dir, reports_dir
from mritrust.evaluation.metrics import expected_calibration_error
from mritrust.models.architectures import build_model
from mritrust.models.data import CachedImages, eval_transform, gray_resized
from mritrust.models.predict import Prediction, Reliability, decide, inspect_input, preprocess
from mritrust.reliability import calibration as cal
from mritrust.reliability.errors import analyse
from mritrust.reliability.ood import MahalanobisModel, detection_metrics, id_threshold, logit_scores
from mritrust.reliability.selection import select
from mritrust.reliability.xai_checks import border_mask, energy_share, shift

CLASSES = ["glioma", "meningioma", "pituitary"]


def _png(arr, fmt="PNG"):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format=fmt)
    return b.getvalue()


# --------------------------------------------------------------------- calibration
def test_temperature_scaling_recovers_known_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (20000, 3))
    y = np.array([rng.choice(3, p=p) for p in softmax(z / 2.0, axis=1)])  # true temperature 2
    t = cal.fit_temperature(z, y)
    assert abs(t - 2.0) < 0.1
    assert cal.nll(z, y, t) < cal.nll(z, y, 1.0)


def test_temperature_scaling_never_changes_the_predicted_class():
    z = np.random.default_rng(1).normal(0, 4, (500, 3))
    for t in (0.3, 1.0, 1.5, 7.0):
        assert (cal.calibrated_probs(z, t).argmax(1) == z.argmax(1)).all()


def test_ece_zero_for_perfectly_calibrated_bins():
    # 10 inputs at confidence 0.8 of which exactly 8 are correct
    p = np.tile([0.8, 0.1, 0.1], (10, 1))
    y = np.array([0] * 8 + [1, 2])
    ece, table = expected_calibration_error(p, y)
    assert ece < 1e-9 and table[0]["n"] == 10
    ece_bad, _ = expected_calibration_error(p, np.ones(10, int))  # all wrong at 0.8 confidence
    assert abs(ece_bad - 0.8) < 1e-9


def test_risk_coverage_and_threshold_rule():
    conf = np.array([0.99, 0.98, 0.97, 0.9, 0.8, 0.7, 0.6, 0.55, 0.52, 0.51])
    ok = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0], bool)
    rc = cal.risk_coverage(conf, ok)
    assert np.all(np.diff(rc["coverage"]) > 0) and rc["risk"][6] == 0 and abs(rc["risk"][-1] - 0.3) < 1e-12
    thr = cal.choose_threshold(conf, ok, target_risk=0.0, min_coverage=0.5)
    assert thr["threshold"] == 0.6 and thr["val_coverage"] == 0.7 and thr["val_selective_risk"] == 0.0
    # unreachable target: falls back to the min-coverage point, never below the 0.5 floor
    thr2 = cal.choose_threshold(conf, ~ok, target_risk=0.0, min_coverage=0.9)
    assert thr2["threshold"] >= 0.5 and "not reachable" in thr2["rule"]
    # ties: two inputs at 0.9, one wrong; accepting at 0.9 takes both, so 0.9 cannot meet a zero-risk target
    tie = cal.choose_threshold(np.array([0.99, 0.9, 0.9, 0.6]), np.array([1, 1, 0, 1], bool), target_risk=0.0, min_coverage=0.25)
    assert tie["threshold"] == 0.99 and tie["val_selective_risk"] == 0.0
    s = cal.selective_metrics(conf, ok, 0.6)
    assert s["coverage"] == 0.7 and s["selective_accuracy"] == 1.0 and s["accuracy_on_abstained"] == 0.0


# --------------------------------------------------------------------- OOD
def test_mahalanobis_separates_far_points_and_scores_are_oriented():
    rng = np.random.default_rng(0)
    means = np.array([[0, 0, 0, 0], [5, 0, 0, 0], [0, 5, 0, 0]], float)
    y = rng.integers(0, 3, 3000)
    x = means[y] + rng.normal(0, 1, (3000, 4))
    m = MahalanobisModel.fit(x, y, 3)
    near = means[rng.integers(0, 3, 500)] + rng.normal(0, 1, (500, 4))
    far = rng.normal(0, 1, (500, 4)) + np.array([0, 0, 12, 12])
    d = detection_metrics(m.score(near), m.score(far))
    assert d["auroc"] > 0.99 and d["fpr_id_at_95tpr_ood"] < 0.02
    thr = id_threshold(m.score(near), 0.95)
    assert abs((m.score(near) >= thr).mean() - 0.05) < 0.01
    s = logit_scores(np.array([[10.0, 0, 0], [0.0, 0, 0]]))
    assert s["msp"][1] > s["msp"][0] and s["entropy"][1] > s["entropy"][0] and abs(s["entropy"][1] - 1) < 1e-9


def test_mahalanobis_stats_roundtrip():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(300, 5)), rng.integers(0, 3, 300)
    m = MahalanobisModel.fit(x, y, 3)
    m2 = MahalanobisModel(**m.to_npz())
    assert np.allclose(m.score(x[:10]), m2.score(x[:10]), rtol=1e-4)


# --------------------------------------------------------------------- selection
def _row(model, seed, f1, ece=0.02, kept=None):
    return {"run": f"F-P__{model}__s{seed}", "model": model, "seed": seed, "val_macro_f1": f1, "val_balanced_accuracy": f1,
            "val_ece": ece, "val_brier": 0.1, "val_min_class_recall": f1 - 0.05,
            "checkpoint_retained": seed == 0 if kept is None else kept, "best_epoch": 3}


def test_selection_uses_mean_validation_f1_then_ece():
    rows = [_row("resnet18_ft", s, f) for s, f in enumerate((0.97, 0.89, 0.93))] + \
           [_row("efficientnet_b0_ft", s, f) for s, f in enumerate((0.96, 0.95, 0.93))]
    sel = select(rows)
    assert sel["selected_model"] == "efficientnet_b0_ft" and sel["selected_run"] == "F-P__efficientnet_b0_ft__s0"
    tied = [_row("resnet18_ft", s, 0.95, ece=0.05) for s in range(3)] + [_row("smallcnn", s, 0.945, ece=0.01) for s in range(3)]
    assert select(tied)["selected_model"] == "smallcnn"  # within the tie margin: lower ECE wins
    assert all("test" not in k for r in rows for k in r)  # selection inputs carry no test metric


def test_selection_refuses_architecture_without_checkpoint():
    rows = [_row("resnet18_ft", s, 0.99, kept=False) for s in range(3)]
    with pytest.raises(ValueError, match="no retained checkpoint"):
        select(rows)


# --------------------------------------------------------------------- error analysis
def test_error_analysis_counts_fn_fp_and_patient_concentration():
    pred = pd.DataFrame({"uid": list("abcdef"), "label": ["glioma", "glioma", "meningioma", "meningioma", "pituitary", "pituitary"],
                         "pred": ["glioma", "glioma", "glioma", "glioma", "pituitary", "meningioma"],
                         "confidence": [0.99, 0.98, 0.95, 0.6, 0.97, 0.7],
                         **{f"p_{c}": [0.33] * 6 for c in CLASSES}})
    images = pd.DataFrame({"uid": list("abcdef"), "patient_id": ["p1", "p1", "p2", "p2", "p3", "p4"],
                           "mask_area_frac": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06], "mean": [30, 40, 50, 60, 70, 80],
                           "width": [512] * 6})
    r = analyse(pred, images, CLASSES)
    assert r["n_errors"] == 3 and r["per_class"]["meningioma"]["false_negatives"] == 2
    assert r["per_class"]["glioma"]["false_positives"] == 2 and r["per_class"]["glioma"]["fp_true_labels"] == {"meningioma": 2}
    assert r["patients"]["patients_with_any_error"] == 2 and r["patients"]["max_errors_one_patient"] == 2
    assert r["confusion"]["matrix"] == [[2, 0, 0], [2, 0, 0], [0, 1, 1]]


# --------------------------------------------------------------------- Grad-CAM check helpers
def test_xai_helpers():
    b = border_mask(100, 0.1)
    assert abs(b.mean() - (1 - 0.8 ** 2)) < 1e-9
    cam = np.zeros((100, 100)); cam[0, 0] = 1
    assert energy_share(cam, b) == 1.0 and np.isnan(energy_share(np.zeros((4, 4)), np.ones((4, 4), bool)))
    a = np.arange(16).reshape(4, 4)
    assert (shift(shift(a, 1, 1), -1, -1)[:3, :3] == a[:3, :3]).all()


# --------------------------------------------------------------------- preprocessing consistency
@pytest.mark.parametrize("fmt,mode", [("PNG", "L"), ("JPEG", "RGB"), ("PNG", "RGBA")])
def test_inference_preprocessing_matches_training_cache_path(tmp_path, fmt, mode):
    """The app's preprocessing must equal the training path: cache build (load_gray_resized) +
    CachedImages with the eval transform."""
    from mritrust.data.cache import load_gray_resized

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (300, 280, 3), dtype=np.uint8)
    img = Image.fromarray(arr).convert(mode)
    p = tmp_path / f"x.{fmt.lower()}"
    img.save(p, format=fmt)
    cached = load_gray_resized(p, 256)

    class FakeCache:
        def image(self, uid):
            return cached

    train_side = CachedImages(["u"], [0], FakeCache(), eval_transform(224))[0][0]
    with Image.open(p) as im:
        x, g256, shown = preprocess(im, 256, 224)
        assert (g256 == cached).all() and (g256 == gray_resized(im, 256)).all()
    assert torch.equal(x[0], train_side)
    assert x.shape == (1, 3, 224, 224) and shown.shape == (224, 224)


def test_16_bit_input_is_scaled_not_clipped():
    from mritrust.models.predict import to_8bit
    ramp = np.tile(np.linspace(0, 4000, 256), (256, 1)).astype(np.uint16)
    img = Image.fromarray(ramp)
    assert img.mode.startswith("I")
    g = np.asarray(to_8bit(img))
    assert g.min() == 0 and g.max() == 255 and abs(np.median(g) - 127.5) < 2  # PIL's convert('L') would clip ~94 % to 255
    _, g256, _ = preprocess(img, 256, 224)
    assert (g256 == 255).mean() < 0.05


def test_input_checks_flag_colour_and_missing_background():
    rgb = np.zeros((200, 200, 3), np.uint8); rgb[..., 0] = 200
    img = Image.fromarray(rgb)
    checks = {c["check"]: c["status"] for c in inspect_input(img, gray_resized(img, 256))}
    assert checks["grayscale"] == "warn" and checks["background"] == "warn"
    g = np.zeros((256, 256), np.uint8); g[40:216, 40:216] = np.random.default_rng(0).integers(30, 200, (176, 176))
    img = Image.fromarray(g)
    checks = {c["check"]: c["status"] for c in inspect_input(img, gray_resized(img, 256))}
    assert checks["grayscale"] == "ok" and checks["background"] == "ok" and checks["contrast"] == "ok"


def _pred(probs, ood=None, thr=10.0, tau=0.9, calibrated=True, available=True):
    p = np.array(probs)
    rel = {"available": available, "code": "applied" if available else "stats_mismatch", "reason": "checksum differs."}
    return Prediction(CLASSES, np.log(p), np.zeros(4), p, p, np.zeros((4, 4), np.uint8), [], {}, calibrated, ood,
                      thr if ood is not None else None, tau, rel)


def test_decision_rules():
    assert decide(_pred([0.95, 0.03, 0.02], ood=1.0))["status"] == "class_reported"
    d = decide(_pred([0.95, 0.03, 0.02], ood=50.0))
    assert d["status"] == "outside_operating_conditions" and d["reported_class"] is None
    d = decide(_pred([0.6, 0.3, 0.1], ood=1.0))
    assert d["status"] == "abstain_low_confidence" and d["reported_class"] is None
    # a loaded model without its reliability bundle never reports a class, however confident
    d = decide(_pred([0.99, 0.005, 0.005], calibrated=False, tau=None, available=False))
    assert d["status"] == "reliability_unavailable" and d["reported_class"] is None and d["reason_code"] == "stats_mismatch"
    assert "checksum differs" in d["message"]
    # defensive: missing threshold or OOD score also withholds, even if the state claims availability
    assert decide(_pred([0.99, 0.005, 0.005], ood=None))["status"] == "reliability_unavailable"


# --------------------------------------------------------------------- manifest + reliability-aware API
@pytest.fixture
def synthetic_model(tmp_path, monkeypatch):
    """A random SmallCNN checkpoint with a matching manifest and reliability statistics."""
    torch.manual_seed(0)
    m = build_model("smallcnn", 3, pretrained=False)
    run = tmp_path / "runs" / "F-P__smallcnn__s0"
    run.mkdir(parents=True)
    ck = run / "best.pt"
    torch.save({"model": m.state_dict(), "model_name": "smallcnn", "classes": CLASSES, "protocol": "F-P", "seed": 0,
                "epoch": 0, "val_macro_f1": 0.0, "input_size": 224}, ck)
    stats = run / "reliability_stats.npz"
    np.savez(stats, means=np.zeros((3, 256), np.float32), precision=np.eye(256, dtype=np.float32))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    man = {"run": run.name, "model_name": "test-model", "model_version": "0.0.1", "checkpoint": {"sha256": sha(ck)},
           "calibration": {"temperature": 2.0}, "abstention": {"threshold": 0.4},
           "ood": {"threshold": 1e9, "stats_file": f"runs/{run.name}/reliability_stats.npz", "stats_sha256": sha(stats)}}
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(man))
    monkeypatch.setenv("MRITRUST_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MRITRUST_MANIFEST", str(mp))
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(ck))
    return {"ckpt": ck, "manifest": mp, "man": man, "stats": stats}


def test_manifest_applies_only_to_its_checkpoint(synthetic_model):
    rel, st = Reliability.load(synthetic_model["man"], "0" * 64)
    assert rel is None and st["code"] == "checkpoint_mismatch" and "SHA-256 differs" in st["reason"]
    rel, st = Reliability.load(synthetic_model["man"], synthetic_model["man"]["checkpoint"]["sha256"])
    assert st["code"] == "applied" and st["available"] and rel.temperature == 2.0 and rel.tau == 0.4
    bad = dict(synthetic_model["man"], ood={"threshold": 1.0})  # malformed: no stats_file
    rel, st = Reliability.load(bad, bad["checkpoint"]["sha256"])
    assert rel is None and st["code"] == "malformed_manifest"
    synthetic_model["stats"].write_bytes(b"tampered")
    rel, st = Reliability.load(synthetic_model["man"], synthetic_model["man"]["checkpoint"]["sha256"])
    assert rel is None and st["code"] == "stats_mismatch" and "checksum" in st["reason"]


def _with_stats(sm, **arrays):
    """Rewrite the statistics file and re-pin its checksum in a copy of the manifest."""
    np.savez(sm["stats"], **arrays)
    return {**sm["man"], "ood": {**sm["man"]["ood"], "stats_sha256": hashlib.sha256(sm["stats"].read_bytes()).hexdigest()}}


@pytest.mark.parametrize("change,code", [
    (lambda m: {**m, "calibration": {"temperature": 0.0}}, "invalid_parameters"),
    (lambda m: {**m, "calibration": {"temperature": float("nan")}}, "invalid_parameters"),
    (lambda m: {**m, "calibration": {"temperature": "hot"}}, "invalid_parameters"),
    (lambda m: {**m, "abstention": {"threshold": 1.5}}, "invalid_parameters"),
    (lambda m: {**m, "abstention": {"threshold": -0.1}}, "invalid_parameters"),
    (lambda m: {**m, "ood": {**m["ood"], "threshold": float("inf")}}, "invalid_parameters"),
    (lambda m: {**m, "ood": {**m["ood"], "threshold": -5.0}}, "invalid_parameters"),
    (lambda m: {**m, "classes": ["a", "b", "c"]}, "invalid_parameters"),
    (lambda m: {k: v for k, v in m.items() if k != "calibration"}, "malformed_manifest"),
    (lambda m: {**m, "ood": {**m["ood"], "stats_file": "runs/x/nothing_here.npz"}}, "missing_stats"),
    (lambda m: None, "missing_manifest"),
    (lambda m: ["not", "an", "object"], "malformed_manifest"),
])
def test_reliability_bundle_validation(synthetic_model, change, code):
    man = change(synthetic_model["man"])
    rel, st = Reliability.load(man, synthetic_model["man"]["checkpoint"]["sha256"], synthetic_model["ckpt"], CLASSES, 256)
    assert rel is None and st["available"] is False and st["code"] == code, st


@pytest.mark.parametrize("arrays", [
    {"means": np.full((3, 256), np.nan), "precision": np.eye(256)},                 # NaN means
    {"means": np.zeros((2, 256)), "precision": np.eye(256)},                        # wrong number of classes
    {"means": np.zeros((3, 128)), "precision": np.eye(128)},                        # wrong embedding size
    {"means": np.zeros((3, 256)), "precision": np.eye(255)},                        # precision shape
    {"means": np.zeros((3, 256)), "precision": np.triu(np.ones((256, 256)))},       # not symmetric
    {"means": np.zeros((3, 256)), "precision": -np.eye(256)},                       # non-positive diagonal
    {"means": np.zeros((3, 256))},                                                  # missing precision
    {"means": np.zeros((3, 256)), "precision": np.eye(256), "temperature": 3.0},     # disagrees with manifest T=2
])
def test_reliability_statistics_validation(synthetic_model, arrays):
    man = _with_stats(synthetic_model, **arrays)
    rel, st = Reliability.load(man, man["checkpoint"]["sha256"], synthetic_model["ckpt"], CLASSES, 256)
    assert rel is None and st["code"] == "invalid_parameters", st
    ok = _with_stats(synthetic_model, means=np.zeros((3, 256)), precision=np.eye(256), temperature=2.0, tau=0.4, ood_threshold=1e9)
    rel, st = Reliability.load(ok, ok["checkpoint"]["sha256"], synthetic_model["ckpt"], CLASSES, 256)
    assert st["code"] == "applied", st


def test_api_reliability_response_schema(synthetic_model):
    arr = np.zeros((256, 256), np.uint8)
    arr[40:216, 40:216] = np.random.default_rng(0).integers(20, 220, (176, 176))
    with TestClient(api.app) as c:
        assert c.get("/api/health").json()["reliability"] == "applied"
        r = c.post("/api/predict", files={"file": ("x.png", _png(arr), "image/png")})
        assert r.status_code == 200
        out = r.json()
        for k in ("decision", "probabilities", "raw_probabilities", "calibration", "uncertainty", "ood", "input_quality",
                  "explanation", "preprocessing", "model", "disclaimer"):
            assert k in out, k
        assert out["calibration"]["applied"] and out["calibration"]["temperature"] == 2.0
        raw = np.array([out["raw_probabilities"][c] for c in CLASSES])
        z = np.log(raw) / 2.0
        assert np.allclose(softmax(z), [out["probabilities"][c] for c in CLASSES], atol=1e-6)
        assert out["ood"]["available"] and out["ood"]["flagged"] is False  # threshold 1e9
        assert out["reliability"] == {"available": True, "code": "applied", "reason": out["reliability"]["reason"]}
        # ordinary prediction: no Grad-CAM
        assert out["explanation"]["requested"] is False and out["gradcam_png"] is None and out["heatmap_png"] is None
        assert out["image_png"].startswith("data:image/png;base64,")
        assert out["model"]["model_version"] == "0.0.1"
        r1 = c.post("/api/predict?explain=true", files={"file": ("x.png", _png(arr), "image/png")}).json()
        assert r1["explanation"]["requested"] and r1["explanation"]["target_class"] == out["predicted_class"]
        assert r1["explanation"]["target_class_source"] == "highest_score" and r1["gradcam_png"].startswith("data:image/png")
        assert r1["probabilities"] == out["probabilities"] and r1["decision"] == out["decision"]
        r2 = c.post("/api/predict?target_class=pituitary", files={"file": ("x.png", _png(arr), "image/png")}).json()
        assert r2["explanation"]["target_class"] == "pituitary" and r2["probabilities"] == out["probabilities"]
        assert r2["explanation"]["target_class_source"] == "requested" and r2["heatmap_png"].startswith("data:image/png")
        assert c.post("/api/predict?target_class=notumor", files={"file": ("x.png", _png(arr), "image/png")}).status_code == 422


def _reliability_breakers(sm):
    """Each yields a loaded model whose reliability bundle is unavailable for a different reason."""
    def missing_manifest():
        return str(sm["manifest"].parent / "missing.json")
    def wrong_hash():
        m = {**sm["man"], "checkpoint": {"sha256": "0" * 64}}
        p = sm["manifest"].parent / "wrong_hash.json"; p.write_text(json.dumps(m)); return str(p)
    def stats_tampered():
        sm["stats"].write_bytes(b"tampered"); return str(sm["manifest"])
    def stats_missing():
        sm["stats"].unlink(); return str(sm["manifest"])
    def invalid_number():
        m = {**sm["man"], "calibration": {"temperature": -1.0}}
        p = sm["manifest"].parent / "neg_t.json"; p.write_text(json.dumps(m)); return str(p)
    def malformed_json():
        p = sm["manifest"].parent / "broken.json"; p.write_text("{not json"); return str(p)
    def nan_stats():
        m = _with_stats(sm, means=np.full((3, 256), np.nan), precision=np.eye(256))
        p = sm["manifest"].parent / "nan.json"; p.write_text(json.dumps(m)); return str(p)
    return {"missing_manifest": (missing_manifest, "missing_manifest"), "wrong_hash": (wrong_hash, "checkpoint_mismatch"),
            "stats_tampered": (stats_tampered, "stats_mismatch"), "stats_missing": (stats_missing, "missing_stats"),
            "invalid_number": (invalid_number, "invalid_parameters"), "malformed_json": (malformed_json, "malformed_manifest"),
            "nan_stats": (nan_stats, "invalid_parameters")}


@pytest.mark.parametrize("case", ["missing_manifest", "wrong_hash", "stats_tampered", "stats_missing", "invalid_number",
                                  "malformed_json", "nan_stats"])
def test_api_withholds_class_when_reliability_unavailable(synthetic_model, monkeypatch, case):
    make, code = _reliability_breakers(synthetic_model)[case]
    monkeypatch.setenv("MRITRUST_MANIFEST", make())
    arr = np.zeros((256, 256), np.uint8)
    arr[40:216, 40:216] = np.random.default_rng(0).integers(20, 220, (176, 176))
    with TestClient(api.app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is True and h["reliability_state"]["available"] is False and h["reliability_state"]["code"] == code
        assert "reliability_unavailable" in h["decision_statuses"]
        assert c.get("/api/model").json()["reliability_state"]["code"] == code
        r = c.post("/api/predict", files={"file": ("x.png", _png(arr), "image/png")})
        assert r.status_code == 200
        out = r.json()
        assert out["decision"]["status"] == "reliability_unavailable" and out["reported_class"] is None
        assert out["decision"]["reason_code"] == code and out["reliability"]["available"] is False
        assert out["calibration"]["applied"] is False and out["ood"]["available"] is False
        assert out["uncertainty"]["abstention_threshold"] is None and out["uncertainty"]["below_threshold"] is None
        assert out["probabilities"] == out["raw_probabilities"]
        assert out["predicted_class"] in CLASSES  # scores still shown for transparency
        # explanations remain available on request, and still report no class
        ex = c.post("/api/predict?explain=true", files={"file": ("x.png", _png(arr), "image/png")}).json()
        assert ex["decision"]["status"] == "reliability_unavailable" and ex["gradcam_png"].startswith("data:image/png")


def test_model_unavailable_is_distinct_from_reliability_unavailable(synthetic_model, monkeypatch, tmp_path):
    monkeypatch.setenv("MRITRUST_CHECKPOINT", str(tmp_path / "absent.pt"))
    with TestClient(api.app) as c:
        h = c.get("/api/health").json()
        assert h["model_loaded"] is False and h["reliability_state"] is None
        r = c.post("/api/predict", files={"file": ("x.png", _png(np.full((100, 100), 7, np.uint8) + np.eye(100, dtype=np.uint8)), "image/png")})
        assert r.status_code == 503


def test_report_and_figure_endpoints_are_whitelisted():
    with TestClient(api.app) as c:
        assert c.get("/api/reports/../../etc/passwd").status_code == 404
        assert c.get("/api/reports/unknown").status_code == 404
        assert c.get("/api/figures/unknown.png").status_code == 404
        for name, (folder, fname, _) in api.REPORTS.items():
            exists = (reports_dir() / folder / fname).exists()
            assert c.get(f"/api/reports/{name}").status_code == (200 if exists else 404)
        assert c.get("/api/methodology").json()["config"]["image"]["input_size"] == 224


# --------------------------------------------------------------------- committed artefacts are consistent
MANIFEST = REPO_ROOT / "artifacts" / "model_manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="no committed manifest")
def test_committed_manifest_is_consistent_with_reports_and_splits():
    m = json.loads(MANIFEST.read_text())
    for k in ("model_name", "model_version", "architecture", "dataset", "split", "preprocessing", "training", "checkpoint",
              "calibration", "abstention", "ood", "evaluation_reports", "known_limitations"):
        assert k in m, k
    assert len(m["checkpoint"]["sha256"]) == 64 and m["checkpoint"]["distributed"] is False
    sums = dict(line.split()[::-1] for line in (manifests_dir() / "splits" / "SHA256SUMS").read_text().splitlines() if line.strip())
    assert sums[m["split"]["file"].split("/")[-1]] == m["split"]["sha256"]
    sel = json.loads((reports_dir() / "selection" / "model_selection.json").read_text())
    assert sel["selected_run"] == m["run"]
    rel = json.loads((reports_dir() / "reliability" / "reliability.json").read_text())
    assert rel["temperature"] == m["calibration"]["temperature"] and rel["run"] == m["run"]
    assert 0.5 <= m["abstention"]["threshold"] < 1 and m["calibration"]["temperature"] > 0
    for r in m["evaluation_reports"]:
        assert (REPO_ROOT / r).exists(), r


@pytest.mark.skipif(not (reports_dir() / "dataset" / "dataset_report.json").exists(), reason="no dataset report")
def test_dataset_report_shows_no_fp_leakage():
    rep = json.loads((reports_dir() / "dataset" / "dataset_report.json").read_text())
    fp = [s for s in rep["splits"] if s["protocol"] == "F-P"]
    assert len(fp) == 3
    for s in fp:
        assert s["patients_crossing_splits"] == 0 and s["near_duplicate_groups_crossing_splits"] == 0


@needs_checkpoint
def test_checkpoint_matches_manifest():
    from mritrust.models.predict import sha256_file
    m = json.loads(MANIFEST.read_text())
    assert CKPT.parent.name == m["run"] and sha256_file(CKPT) == m["checkpoint"]["sha256"]


# --------------------------------------------------------------------- devices
@needs_checkpoint
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available (e.g. Linux CI or inside a sandbox)")
def test_mps_matches_cpu():
    from mritrust.models.predict import Predictor
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (256, 256), dtype=np.uint8))
    a = Predictor(CKPT, "cpu").predict(img, explain=True)
    b = Predictor(CKPT, "mps").predict(img, explain=True)
    assert np.allclose(a.raw_probs, b.raw_probs, atol=1e-3) and a.top_class == b.top_class
    assert np.corrcoef(a.explanation.cam.ravel(), b.explanation.cam.ravel())[0, 1] > 0.99


@needs_checkpoint
def test_inference_is_deterministic_on_cpu():
    from mritrust.models.predict import Predictor
    p = Predictor(CKPT, "cpu")
    img = Image.fromarray(np.random.default_rng(3).integers(0, 255, (256, 256), dtype=np.uint8))
    a, b = p.predict(img, explain=True), p.predict(img, explain=True)
    assert np.array_equal(a.raw_probs, b.raw_probs) and np.array_equal(a.explanation.cam, b.explanation.cam)

"""FastAPI backend: real inference from a trained checkpoint + read-only access to committed reports.

Run:  mritrust serve            (binds 127.0.0.1:8000)
Env:  MRITRUST_CHECKPOINT  path to a best.pt (default: the run named in artifacts/model_manifest.json)
      MRITRUST_MANIFEST    alternative model manifest
      MRITRUST_DEVICE      cpu (default) | mps | cuda

Layers (each in its own module): ingestion + validation (``_decode_upload``, here) ->
preprocessing (``models.predict.preprocess``) -> inference (``Predictor.predict``: one forward pass, no
backpropagation) -> calibration / abstention / OOD (``models.predict.Reliability`` + ``decide``) ->
Grad-CAM only when requested (``explain=true`` or ``target_class``) -> response formatting (``_format``,
here). The model is loaded once at start-up, never per request. Inference runs in the threadpool; the
predictor keeps no per-request state, so concurrent requests are isolated.

Why FastAPI + static files rather than a JS framework: the UI is a handful of read-mostly views
over JSON endpoints; a build toolchain would add maintenance without adding capability. The API
is the contract (docs/API_CONTRACT.md).
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from mritrust.config import data_dir, load_config, load_manifest, manifests_dir, reports_dir
from mritrust.data.split import PROTOCOLS
from mritrust.models.predict import DECISION_STATUSES, CheckpointMissing, Prediction, Predictor

log = logging.getLogger("mritrust.api")

MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE, MAX_SIDE = 64, 4096
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF"}
DISCLAIMER = ("Educational research prototype. Not a medical device and not a diagnosis. It cannot tell you whether "
              "anyone has or does not have a brain tumour. The model only knows three tumour classes (glioma, "
              "meningioma, pituitary) and has no 'no tumour' class, so it names a tumour type for every input, "
              "including normal scans and non-MRI images. A class is withheld when the input looks out of distribution, the "
              "calibrated confidence is low or the reliability checks are unavailable, but some out-of-scope inputs still "
              "pass these checks. Consult a qualified clinician for any medical question.")
LIMITATIONS = [
    "Trained on one public dataset: 3,064 T1-weighted contrast-enhanced slices from 233 patients at two hospitals in China (2005–2010).",
    "No 'no tumour' class: every input is assigned one of three tumour types. A withheld or low score never rules anything out.",
    "Classifies single 2-D slices chosen by the dataset authors to contain tumour; it does not detect or localise tumours in a full scan.",
    "Cross-source performance (other scanners/preprocessing) is substantially lower than in-distribution test performance — see Evaluation.",
    "Calibration and the out-of-distribution check were fitted on ~35 validation patients from the same source; on other sources they are unvalidated, and some tumour-free slices still pass both checks (measured share: Dashboard, Out-of-distribution).",
    "Grad-CAM shows image regions that influenced the score; it is not a tumour outline and not evidence that the model recognises tumours.",
]
EXPLANATION_NOTE = ("Grad-CAM: regions of the last convolutional feature map (7x7, upsampled) that increased the score of the "
                    "class shown. A visual attribution, not a segmentation or tumour boundary.")

_state: dict = {"predictor": None, "error": None}


def _load_predictor() -> None:
    try:
        _state["predictor"] = Predictor(device=os.environ.get("MRITRUST_DEVICE", "cpu"))
        _state["error"] = None
        p = _state["predictor"]
        log.info("model loaded: %s (%s), reliability: %s", p.run_dir.name, p.sha256[:12], p.reliability_status)
    except CheckpointMissing as e:
        _state["predictor"], _state["error"] = None, str(e)
    except Exception as e:  # corrupt checkpoint etc. — report, never substitute a mock model
        _state["predictor"], _state["error"] = None, f"Failed to load checkpoint: {type(e).__name__}: {e}"


@asynccontextmanager
async def _lifespan(_app):
    _load_predictor()
    yield


# Privacy: uploads are read into memory, decoded, and discarded when the request ends. Nothing
# is written to disk, cached, or logged (the request log records only size, format, outcome and
# latency). The app is meant to be bound to 127.0.0.1 (`mritrust serve`); it is not a hosted service.
app = FastAPI(title="MRITrust", version="0.2.0", lifespan=_lifespan,
              description="Leakage-aware brain MRI tumour-type classification — educational research prototype, not a medical device")


def _predictor() -> Predictor:
    if _state["predictor"] is None:
        raise HTTPException(503, _state["error"] or "Model not loaded")
    return _state["predictor"]


def _read_json(p: Path, what: str):
    if not p.exists():
        raise HTTPException(404, f"{what} not generated yet ({p.name} missing).")
    return json.loads(p.read_text())


FX_NOTE = ("F-X is a source-shift stress test on 394 non-Figshare Kaggle tumour images whose labels are unverified. "
           "It is not an independent external or clinical test.")
PRECOMPUTED = {"results": ("results", "summary.json"), "audit": ("audit", "audit_summary.json")}
# committed report files the dashboard may read (whitelist: never a user-supplied path)
REPORTS = {
    "selection": ("selection", "model_selection.json", "mritrust select"),
    "reliability": ("reliability", "reliability.json", "mritrust reliability"),
    "errors": ("errors", "error_analysis.json", "mritrust errors"),
    "patients": ("patients", "patient_analysis.json", "mritrust patient-eval"),
    "explainability": ("explainability", "xai_checks_summary.json", "mritrust xai-checks"),
    "dataset": ("dataset", "dataset_report.json", "mritrust dataset-report"),
    "training": ("training", "training_curves.json", "mritrust curves"),
    "sanity": ("sanity", "sanity_summary.json", "mritrust sanity run"),
}
FIGURES = {
    "misclassified": ("errors", "misclassified_examples.png"),
    "preprocessing": ("dataset", "preprocessing_examples.png"),
    "samples": ("dataset", "figshare_samples.png"),
    "class_distribution": ("dataset", "class_distribution.png"),
    "gradcam_examples": ("gradcam", "examples_F-P__efficientnet_b0_ft__s0.png"),
    "sanity_cascade": ("sanity", "cascading_randomisation.png"),
}


def _precomputed_status() -> dict:
    """Which committed report files exist. They are read as stored; nothing is recomputed."""
    out = {}
    for key, (folder, name) in PRECOMPUTED.items():
        p = reports_dir() / folder / name
        gen = None
        if p.exists() and key == "results":
            try:
                gen = json.loads(p.read_text()).get("generated_at")
            except (OSError, ValueError):
                gen = None
        out[key] = {"available": p.exists(), "file": f"reports/{folder}/{name}", "generated_at": gen}
    for key, (folder, name, _cmd) in REPORTS.items():
        out[key] = {"available": (reports_dir() / folder / name).exists(), "file": f"reports/{folder}/{name}"}
    return out


@app.get("/api/health")
def health():
    p = _state["predictor"]
    return {"status": "ok", "model_loaded": p is not None, "device": str(p.device) if p else None,
            "checkpoint": str(p.checkpoint) if p else None, "error": _state["error"],
            "reliability": p.reliability_status if p else None,
            "reliability_state": p.reliability_state if p else None,
            "decision_statuses": list(DECISION_STATUSES),
            "precomputed_reports": _precomputed_status()}


def _manifest_summary(m: dict | None) -> dict | None:
    if not m:
        return None
    keys = ("model_name", "model_version", "created_at", "architecture", "run", "protocol", "seed", "dataset", "split",
            "preprocessing", "checkpoint", "calibration", "abstention", "ood", "evaluation_reports", "known_limitations",
            "selection_report")
    return {k: m.get(k) for k in keys}


@app.get("/api/model")
def model_card():
    p = _predictor()
    m = p.metrics or {}
    t = m.get("test", {})
    x = m.get("external_F-X")
    proto = p.meta.get("protocol")
    man = p.reliability.manifest if p.reliability else None
    return {
        "run": p.run_dir.name, "model_name": p.model_name, "protocol": proto, "protocol_description": PROTOCOLS.get(proto),
        "classes": p.classes, "seed": p.meta.get("seed"), "best_epoch": p.meta.get("epoch"),
        "val_macro_f1": p.meta.get("val_macro_f1"), "checkpoint_sha256": p.sha256, "input_size": p.input_size,
        "train_n": m.get("train_n"), "val_n": m.get("val_n"), "test_n": m.get("test_n"),
        "test_metrics": {k: t.get(k) for k in ("accuracy", "macro_f1", "roc_auc_ovr_macro", "ece", "brier", "n", "ci95")} if t else None,
        "external_metrics": {k: x.get(k) for k in ("accuracy", "macro_f1", "roc_auc_ovr_macro", "n", "ci95")} if x else None,
        "external_metrics_note": FX_NOTE if x else None,
        "dataset": "Figshare brain tumor dataset (Cheng et al. 2015/2016), CC BY 4.0: 3,064 T1-CE slices from 233 patients",
        "reliability_status": p.reliability_status,
        "reliability_state": p.reliability_state,
        "manifest": _manifest_summary(man),
        "limitations": LIMITATIONS,
    }


@app.get("/api/manifest")
def manifest():
    """The committed model manifest, independent of whether a checkpoint is loaded."""
    m = load_manifest()
    if not m:
        raise HTTPException(404, "No model manifest yet. Run `mritrust select` and `mritrust reliability`.")
    return m


@app.get("/api/methodology")
def methodology():
    """Configuration actually used, for the Methodology page (no prose is invented here)."""
    cfg = load_config()
    sums = manifests_dir() / "splits" / "splits_summary.json"
    return {"config": {k: cfg[k] for k in ("audit", "split", "image", "train")}, "protocols": PROTOCOLS,
            "manifest": _manifest_summary(load_manifest()),
            "splits_summary": json.loads(sums.read_text()) if sums.exists() else None}


def _missed_share_text() -> str:
    """Share of tumour-free Kaggle slices still shown a class, read from the committed reliability report."""
    try:
        d = json.loads((reports_dir() / "reliability" / "reliability.json").read_text())
        v = d["deployed_decisions"]["kaggle_no_tumour"]["would_show_a_class"]
        return f" (in evaluation, {v:.0%} of tumour-free Kaggle slices still received a class)"
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _data_url(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode()


async def _decode_upload(file: UploadFile) -> tuple[Image.Image, int]:
    """Ingestion + validation. Raises HTTPException with a user-facing message; never stores bytes."""
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File larger than 10 MB.")
    if not raw:
        raise HTTPException(400, "Empty file.")
    try:
        img = Image.open(io.BytesIO(raw))  # reads the header only
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(415, "Could not decode the file as an image. Upload a PNG, JPEG, BMP or TIFF.")
    if img.format not in ALLOWED_FORMATS:
        raise HTTPException(415, f"Unsupported image format {img.format}. Use PNG, JPEG, BMP or TIFF.")
    # check the declared size BEFORE decoding pixels, so a small file cannot expand into a huge bitmap
    if min(img.size) < MIN_SIDE or max(img.size) > MAX_SIDE:
        raise HTTPException(400, f"Image dimensions {img.size[0]}x{img.size[1]} outside the accepted range ({MIN_SIDE}–{MAX_SIDE} px).")
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)
    try:
        img.load()
    except (OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(415, "Could not decode the file as an image. Upload a PNG, JPEG, BMP or TIFF.")
    import numpy as np
    from mritrust.models.predict import to_8bit
    if np.asarray(to_8bit(img).convert("L")).std() < 1.0:
        raise HTTPException(422, "The image is blank (a single uniform intensity). Nothing to analyse.")
    return img, len(raw)


def _format(p: Predictor, pred: Prediction) -> dict:
    pngs = p.render(pred)
    rel = p.reliability
    man = rel.manifest if rel else None
    ex = pred.explanation
    return {
        # outcome
        "decision": pred.decision,
        "predicted_class": pred.top_class,          # highest-scoring class (always present; see decision)
        "reported_class": pred.decision["reported_class"],
        "probabilities": {c: float(v) for c, v in zip(pred.classes, pred.probs)},
        "raw_probabilities": {c: float(v) for c, v in zip(pred.classes, pred.raw_probs)},
        "confidence": pred.confidence,
        "entropy_normalized": pred.entropy_normalized,
        "classes": pred.classes,
        "reliability": pred.reliability,
        "calibration": {"applied": pred.calibrated, "method": "temperature scaling" if pred.calibrated else None,
                        "temperature": rel.temperature if rel else None, "status": p.reliability_status,
                        "note": ("Probabilities are temperature-scaled on the validation split; on the held-out test split this "
                                 "reduced ECE but did not remove miscalibration (see Dashboard).") if pred.calibrated else
                                ("Raw softmax scores, shown for transparency only: no validated calibration applies, so no "
                                 "class is reported.")},
        "uncertainty": {"abstention_threshold": pred.tau, "threshold_validated": pred.tau is not None,
                        "below_threshold": pred.below_threshold},
        "ood": {"available": pred.ood_score is not None, "method": "mahalanobis" if pred.ood_score is not None else None,
                "score": pred.ood_score, "threshold": pred.ood_threshold, "flagged": pred.ood_flagged,
                "note": ("Distance of the image's internal features from the training slices. Validated only on the sets in "
                         f"reports/reliability/: it misses some inputs{_missed_share_text()} and "
                         "cannot prove an image is or is not an MRI.") if pred.ood_score is not None else
                        "Not available: the reliability checks are unavailable for this checkpoint."},
        "input_quality": {"status": "warn" if pred.warnings else "ok", "checks": pred.checks},
        "warnings": pred.warnings,
        "explanation": {"method": "Grad-CAM", "requested": ex is not None,
                        "target_class": ex.target_class if ex else None,
                        "target_class_source": (None if ex is None else "requested" if ex.requested_class else "highest_score"),
                        "target_layer": p.target_layer_name, "note": EXPLANATION_NOTE if ex else
                        "Not computed. Request it with explain=true (top class) or target_class=<class>."},
        "image_png": _data_url(pngs["image"]),
        "gradcam_png": _data_url(pngs["gradcam"]) if ex else None,
        "heatmap_png": _data_url(pngs["heatmap"]) if ex else None,
        "input": pred.input_info,
        "preprocessing": {"steps": ["decode (first frame)", "grayscale", f"resize {p.cache_size}x{p.cache_size} bilinear",
                                    f"resize {p.input_size}x{p.input_size} bilinear", "replicate to 3 channels",
                                    "ImageNet mean/std normalisation"], "augmentation": None},
        "model": {"run": p.run_dir.name, "architecture": p.model_name, "checkpoint_sha256": p.sha256,
                  "model_name": man.get("model_name") if man else None, "model_version": man.get("model_version") if man else None},
        "disclaimer": DISCLAIMER,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...),
                  explain: bool = Query(False, description="Also compute Grad-CAM (for the highest-scoring class unless target_class is given)"),
                  target_class: str | None = Query(None, description="Compute Grad-CAM for this class (implies explain=true)")):
    p = _predictor()
    t0 = time.perf_counter()
    if target_class is not None and target_class not in p.classes:
        raise HTTPException(422, f"target_class must be one of {p.classes}.")
    img, nbytes = await _decode_upload(file)
    try:
        pred = await run_in_threadpool(p.predict, img, explain, target_class)
        out = await run_in_threadpool(_format, p, pred)
    except Exception as e:  # never leak a traceback or image data to the client
        log.exception("inference failed")
        raise HTTPException(500, f"Inference failed ({type(e).__name__}). The image was not stored.")
    # request log: metadata only — never pixels, filenames or derived images
    log.info("predict bytes=%d fmt=%s size=%dx%d decision=%s explain=%s ms=%.0f", nbytes, img.format, img.width, img.height,
             pred.decision["status"], pred.explanation is not None, (time.perf_counter() - t0) * 1000)
    return out


@app.get("/api/results")
def results():
    return JSONResponse(_read_json(reports_dir() / "results" / "summary.json", "Evaluation results"))


@app.get("/api/audit")
def audit():
    return JSONResponse(_read_json(reports_dir() / "audit" / "audit_summary.json", "Audit report"))


@app.get("/api/reports/{name}")
def report(name: str):
    if name not in REPORTS:
        raise HTTPException(404, f"Unknown report. Available: {', '.join(REPORTS)}.")
    folder, fname, cmd = REPORTS[name]
    p = reports_dir() / folder / fname
    if not p.exists():
        raise HTTPException(404, f"Report '{name}' not generated yet. Run: {cmd}")
    return JSONResponse(json.loads(p.read_text()))


@app.get("/api/figures/{name}.png")
def figure(name: str):
    if name not in FIGURES:
        raise HTTPException(404, "Unknown figure.")
    p = reports_dir() / FIGURES[name][0] / FIGURES[name][1]
    if not p.exists():
        raise HTTPException(404, "Figure not generated yet.")
    return FileResponse(p, media_type="image/png")


def _gallery_frame() -> pd.DataFrame:
    p = _predictor()
    proto, seed = p.meta.get("protocol"), p.meta.get("seed")
    sp = manifests_dir() / "splits" / f"{proto}_seed{seed}.csv"
    if not proto or not proto.startswith("F") or not sp.exists():
        return pd.DataFrame(columns=["uid", "label", "patient_id", "path"])
    split = pd.read_csv(sp)
    m = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "path", "patient_id"], dtype={"patient_id": str})
    te = split[split.split == "test"].merge(m, on="uid")
    # a deterministic, class-balanced sample, at most one slice per patient
    te = te.drop_duplicates("patient_id").sort_values("uid")
    return te.sample(frac=1.0, random_state=0).groupby("label").head(8).sort_values(["label", "uid"])


@app.get("/api/gallery")
def gallery():
    g = _gallery_frame()
    return [{"uid": r.uid, "label": r.label, "url": f"/api/gallery/{r.uid}.png"} for r in g.itertuples()]


@app.get("/api/gallery/{uid}.png")
def gallery_image(uid: str):
    g = _gallery_frame()
    row = g[g.uid == uid]
    if row.empty:  # only serve whitelisted gallery images, never arbitrary paths
        raise HTTPException(404, "Not a gallery image.")
    path = data_dir() / row.path.iloc[0]
    if not path.exists():
        raise HTTPException(404, "Image file missing — run the data preparation step.")
    return FileResponse(path, media_type="image/png")


@app.middleware("http")
async def _no_stale_ui(request, call_next):
    # static UI files are tiny; always revalidate so an updated UI is never served from cache
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


_static = Path(__file__).parent / "static"
if _static.exists():
    app.mount("/", StaticFiles(directory=_static, html=True), name="static")

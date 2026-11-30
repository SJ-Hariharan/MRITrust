"""FastAPI backend: real inference from a trained checkpoint + read-only access to reports.

Run:  uvicorn mritrust.api.main:app --port 8000
Env:  MRITRUST_CHECKPOINT  path to a best.pt (default runs/F-P__resnet18_ft__s0/best.pt)
      MRITRUST_DEVICE      cpu (default) | mps | cuda

Why FastAPI + static files rather than React: the UI is four read-mostly views over
a handful of JSON endpoints; a build toolchain would add maintenance without adding
capability. The API is the contract (docs/API_CONTRACT.md) so a richer frontend
can be swapped in later.
"""
from __future__ import annotations

import base64
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from mritrust.config import data_dir, manifests_dir, reports_dir
from mritrust.data.split import PROTOCOLS
from mritrust.models.predict import CheckpointMissing, Predictor

MAX_BYTES = 10 * 1024 * 1024
MIN_SIDE, MAX_SIDE = 64, 4096
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF"}
DISCLAIMER = ("Educational research prototype. Not a medical device and not a diagnosis. It cannot tell you whether "
              "anyone has or does not have a brain tumour. The model only knows three tumour classes (glioma, "
              "meningioma, pituitary) and has no 'no tumour' class, so it names a tumour type for every input, "
              "including normal scans and non-MRI images. Consult a qualified clinician for any medical question.")
LIMITATIONS = [
    "Trained on one public dataset: 3,064 T1-weighted contrast-enhanced slices from 233 patients at two hospitals in China (2005–2010).",
    "No 'no tumour' class: every input is assigned one of three tumour types.",
    "Classifies single 2-D slices chosen by the dataset authors to contain tumour; it does not detect or localise tumours in a full scan.",
    "Cross-source performance (other scanners/preprocessing) is substantially lower than in-distribution test performance — see Evaluation.",
    "Probabilities are model scores and can be over- or under-confident; see the reliability diagram.",
    "Grad-CAM shows image regions that influenced the score; it is not evidence that the model recognises tumours.",
]

_state: dict = {"predictor": None, "error": None}


def _load_predictor() -> None:
    try:
        _state["predictor"] = Predictor(device=os.environ.get("MRITRUST_DEVICE", "cpu"))
        _state["error"] = None
    except CheckpointMissing as e:
        _state["predictor"], _state["error"] = None, str(e)
    except Exception as e:  # corrupt checkpoint etc. — report, never substitute a mock model
        _state["predictor"], _state["error"] = None, f"Failed to load checkpoint: {type(e).__name__}: {e}"


@asynccontextmanager
async def _lifespan(_app):
    _load_predictor()
    yield


# Privacy: uploads are read into memory, decoded, and discarded when the request ends. Nothing
# is written to disk, cached, or logged (uvicorn's access log records only method, path and
# status). The app is meant to be bound to 127.0.0.1 (`mritrust serve`); it is not a hosted service.
app = FastAPI(title="MRITrust", version="0.1.0", lifespan=_lifespan,
              description="Leakage-aware brain MRI classification — educational research prototype, not a medical device")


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
    return out


@app.get("/api/health")
def health():
    p = _state["predictor"]
    return {"status": "ok", "model_loaded": p is not None, "device": str(p.device) if p else None,
            "checkpoint": str(p.checkpoint) if p else None, "error": _state["error"],
            "precomputed_reports": _precomputed_status()}


@app.get("/api/model")
def model_card():
    p = _predictor()
    m = p.metrics or {}
    t = m.get("test", {})
    x = m.get("external_F-X")
    proto = p.meta.get("protocol")
    return {
        "run": p.run_dir.name, "model_name": p.model_name, "protocol": proto, "protocol_description": PROTOCOLS.get(proto),
        "classes": p.classes, "seed": p.meta.get("seed"), "best_epoch": p.meta.get("epoch"),
        "val_macro_f1": p.meta.get("val_macro_f1"), "checkpoint_sha256": p.sha256, "input_size": p.input_size,
        "train_n": m.get("train_n"), "val_n": m.get("val_n"), "test_n": m.get("test_n"),
        "test_metrics": {k: t.get(k) for k in ("accuracy", "macro_f1", "roc_auc_ovr_macro", "ece", "brier", "n", "ci95")} if t else None,
        "external_metrics": {k: x.get(k) for k in ("accuracy", "macro_f1", "roc_auc_ovr_macro", "n", "ci95")} if x else None,
        "external_metrics_note": FX_NOTE if x else None,
        "dataset": "Figshare brain tumor dataset (Cheng et al. 2015/2016), CC BY 4.0: 3,064 T1-CE slices from 233 patients",
        "limitations": LIMITATIONS,
    }


def _data_url(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode()


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    p = _predictor()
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
    pred = p.predict(img)
    pngs = p.render(pred)
    return {
        "predicted_class": pred.predicted,
        "probabilities": {c: float(v) for c, v in zip(pred.classes, pred.probs)},
        "confidence": float(pred.probs.max()),
        "entropy_normalized": pred.entropy_normalized,
        "classes": pred.classes,
        "image_png": _data_url(pngs["image"]),
        "gradcam_png": _data_url(pngs["gradcam"]),
        "heatmap_png": _data_url(pngs["heatmap"]),
        "input": pred.input_info,
        "warnings": pred.warnings,
        "model": {"run": p.run_dir.name, "checkpoint_sha256": p.sha256},
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/results")
def results():
    return JSONResponse(_read_json(reports_dir() / "results" / "summary.json", "Evaluation results"))


@app.get("/api/audit")
def audit():
    return JSONResponse(_read_json(reports_dir() / "audit" / "audit_summary.json", "Audit report"))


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
    return [{"uid": r.uid, "label": r.label, "patient": r.patient_id, "url": f"/api/gallery/{r.uid}.png"} for r in g.itertuples()]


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

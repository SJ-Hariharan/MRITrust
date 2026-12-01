# MRITrust HTTP API contract (v2)

Backend: FastAPI (`src/mritrust/api/main.py`). Frontend: static files in `src/mritrust/api/static/`
served at `/`. All JSON. No endpoint returns invented numbers: every value comes from the loaded
checkpoint, the committed model manifest (`artifacts/model_manifest.json`), a run's `metrics.json`
or a generated report file. Missing artefacts are reported as missing (404/503 with a `detail`
message naming the command that creates them). Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

Start: `mritrust serve` (binds 127.0.0.1:8000 only). Environment: `MRITRUST_CHECKPOINT` (a `best.pt`;
default: the run named in the manifest), `MRITRUST_MANIFEST`, `MRITRUST_DEVICE` (`cpu` default, `mps`, `cuda`).

## Processing layers

| layer | code | what it does |
|---|---|---|
| ingestion + validation | `api.main._decode_upload` | size ≤ 10 MB, PNG/JPEG/BMP/TIFF, 64–4096 px checked from the header before decoding, decode, reject blank images |
| preprocessing | `models.predict.preprocess` | grayscale → 256 px bilinear → 224 px → 3 channels → ImageNet normalisation (identical to training; tested) |
| input-quality checks | `models.predict.inspect_input` | colour content, aspect ratio, resolution, contrast, background share (heuristics; warnings only) |
| inference + explanation | `Predictor.predict` | one forward/backward pass: logits, penultimate embedding, Grad-CAM for the reported or requested class |
| calibration / uncertainty / OOD | `models.predict.Reliability`, `decide` | temperature scaling, abstention threshold, Mahalanobis OOD score; applied only if the checkpoint SHA-256 matches the manifest |
| response formatting | `api.main._format` | the schema below |

The model is loaded once at start-up. Uploads are processed in memory and discarded; they are never
written to disk. The request log records byte size, format, dimensions, outcome and latency only —
never pixels, file names or derived images.

## GET /api/health
```json
{"status": "ok", "model_loaded": true, "device": "cpu",
 "checkpoint": ".../runs/F-P__efficientnet_b0_ft__s0/best.pt", "error": null,
 "reliability": "applied",
 "precomputed_reports": {"results": {"available": true, "file": "reports/results/summary.json", "generated_at": "…"},
                         "audit": {...}, "selection": {...}, "reliability": {...}, "errors": {...},
                         "explainability": {...}, "dataset": {...}, "training": {...}, "sanity": {...}}}
```
`reliability` is `"applied"` or a sentence explaining why calibration/abstention/OOD do not apply
(no manifest, checkpoint hash differs, statistics file missing or altered). Without a checkpoint:
`model_loaded: false` and `error` explains how to obtain one; the precomputed views keep working.

## POST /api/predict  (multipart/form-data, field `file`; optional query `target_class`)
Errors: 400 (empty, dimensions out of range), 413 (> 10 MB), 415 (not a decodable PNG/JPEG/BMP/TIFF),
422 (blank image, or `target_class` not one of the classes), 500 (inference failed; no traceback, nothing
stored), 503 (no model loaded).
```json
{"decision": {"status": "class_reported | abstain_low_confidence | outside_operating_conditions",
              "reported_class": "meningioma | null", "message": "…"},
 "predicted_class": "meningioma",               // highest-scoring class, always present (see decision)
 "reported_class": "meningioma",                // null unless decision.status == class_reported
 "probabilities": {"glioma": 0.01, "meningioma": 0.98, "pituitary": 0.01},     // calibrated if applied
 "raw_probabilities": {"glioma": 0.00, "meningioma": 0.99, "pituitary": 0.00}, // softmax at T = 1
 "confidence": 0.98, "entropy_normalized": 0.08, "classes": ["glioma", "meningioma", "pituitary"],
 "calibration": {"applied": true, "method": "temperature scaling", "temperature": 1.4996, "status": "applied", "note": "…"},
 "uncertainty": {"abstention_threshold": 0.889, "threshold_validated": true, "below_threshold": false},
 "ood": {"available": true, "method": "mahalanobis", "score": 2217.6, "threshold": 3390.3, "flagged": false, "note": "…"},
 "input_quality": {"status": "ok | warn", "checks": [{"check": "grayscale", "status": "ok", "message": "…"}]},
 "warnings": ["…"],                             // messages of the checks with status warn
 "explanation": {"method": "Grad-CAM", "target_class": "meningioma", "target_layer": "features[-1]", "note": "…"},
 "image_png": "data:image/png;base64,…",       // 224x224 grayscale as the model saw it
 "gradcam_png": "data:image/png;base64,…",     // overlay for explanation.target_class
 "heatmap_png": "data:image/png;base64,…",     // RGBA heatmap only
 "input": {"width": 512, "height": 512, "mode": "L", "format": "PNG"},
 "preprocessing": {"steps": ["…"], "augmentation": null},
 "model": {"run": "F-P__efficientnet_b0_ft__s0", "architecture": "efficientnet_b0_ft", "checkpoint_sha256": "…",
           "model_name": "mritrust-efficientnet_b0_ft-F-P-s0", "model_version": "1.0.0"},
 "disclaimer": "Educational research prototype. Not a medical device and not a diagnosis. …"}
```
Decision order: OOD flag → `outside_operating_conditions`; else calibrated confidence < threshold →
`abstain_low_confidence`; else `class_reported`. If the manifest does not apply, probabilities are raw,
`ood.available` is false and the fallback threshold (0.6) is marked `threshold_validated: false`.
The model has **no "no tumour" class**; the UI says so next to every result.

Example:
```bash
curl -s -F "file=@slice.png" "http://127.0.0.1:8000/api/predict?target_class=glioma" | python -m json.tool
```

## GET /api/model
Model card of the loaded checkpoint (503 if none): run, architecture, protocol, classes, seed, best
epoch, validation macro-F1, checkpoint SHA-256, train/val/test sizes, test metrics with patient
cluster-bootstrap CIs, F-X stress-test metrics with `external_metrics_note` (not an external test),
`reliability_status`, `manifest` (summary) and `limitations`.

## GET /api/manifest
`artifacts/model_manifest.json` as committed (404 if absent). Works without a checkpoint.

## GET /api/methodology
`{"config": {audit, split, image, train}, "protocols": {...}, "manifest": {...}, "splits_summary": {...}}` —
the configuration actually used, for the Methodology page.

## GET /api/results, GET /api/audit
`reports/results/summary.json` and `reports/audit/audit_summary.json` as stored (404 if absent). Any key
may be absent; the UI renders the sections that exist.

## GET /api/reports/{name}
Whitelisted committed reports: `selection`, `reliability`, `errors`, `explainability`, `dataset`,
`training`, `sanity` (files under `reports/`). Unknown names → 404; never a user-supplied path.

## GET /api/figures/{name}.png
Whitelisted committed figures: `misclassified`, `preprocessing`, `samples`, `class_distribution`,
`gradcam_examples`, `sanity_cascade`. All images in them are Figshare slices (CC BY 4.0).

## GET /api/gallery, GET /api/gallery/{uid}.png
Up to 24 Figshare slices (CC BY 4.0) from the **test patients** of the loaded model's split, one per
patient: `[{"uid": "fs_0123", "label": "glioma", "url": "/api/gallery/fs_0123.png"}]`. Only listed
uids are served.

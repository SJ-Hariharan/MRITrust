# MRITrust HTTP API contract (v3)

v3 (2026-12-05): Grad-CAM only on request (`explain=true` or `target_class`); a fourth outcome,
`reliability_unavailable`; `reliability_state` in health, model card and predictions; `patients` report.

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
| inference | `Predictor.predict` | one forward pass under `torch.inference_mode` (no backpropagation): logits and the penultimate embedding the Mahalanobis detector uses, from `ModelStages` (no hooks) |
| calibration / uncertainty / OOD | `models.predict.Reliability`, `decide` | temperature scaling, abstention threshold, Mahalanobis OOD score; applied only if the checkpoint SHA-256 matches the manifest, the statistics file matches its SHA-256 and every parameter is valid; otherwise no class is reported |
| explanation (on request) | `Predictor._gradcam` | Grad-CAM at the last convolutional stage via `torch.autograd.grad` on request-local tensors; top class or `target_class` |
| response formatting | `api.main._format` | the schema below |

The model is loaded once at start-up. Inference and response formatting run in FastAPI's threadpool; the
predictor holds no per-request state (no hooks, no attributes written after start-up), so concurrent
requests cannot exchange logits, embeddings or heatmaps (`tests/test_models.py::test_concurrent_requests_do_not_mix_state`). Uploads are processed in memory and discarded; they are never
written to disk. The request log records byte size, format, dimensions, outcome and latency only —
never pixels, file names or derived images.

## GET /api/health
```json
{"status": "ok", "model_loaded": true, "device": "cpu",
 "checkpoint": ".../runs/F-P__efficientnet_b0_ft__s0/best.pt", "error": null,
 "reliability": "applied",
 "reliability_state": {"available": true, "code": "applied", "reason": "Calibration, abstention and OOD check applied."},
 "decision_statuses": ["class_reported", "abstain_low_confidence", "outside_operating_conditions", "reliability_unavailable"],
 "precomputed_reports": {"results": {"available": true, "file": "reports/results/summary.json", "generated_at": "…"},
                         "audit": {...}, "selection": {...}, "reliability": {...}, "errors": {...},
                         "explainability": {...}, "patients": {...}, "dataset": {...}, "training": {...}, "sanity": {...}}}
```
`reliability_state.code` is `applied` or one of the reasons below; `reliability` is the same as one
sentence (kept for v2 clients). Without a checkpoint: `model_loaded: false`, `reliability_state: null` and
`error` explains how to obtain one; the precomputed views keep working.

| `reliability_state.code` | meaning |
|---|---|
| `applied` | manifest, checkpoint SHA-256, statistics SHA-256 and all parameters valid |
| `missing_manifest` | no manifest file |
| `malformed_manifest` | manifest unreadable, not an object, or a required key missing |
| `checkpoint_mismatch` | the loaded checkpoint's SHA-256 differs from the manifest |
| `missing_stats` | the statistics file named in the manifest is absent |
| `stats_mismatch` | the statistics file's SHA-256 differs from the manifest |
| `invalid_parameters` | non-finite or out-of-range temperature (> 0), abstention threshold (0, 1] or OOD threshold (> 0); class list differs from the checkpoint; class means / precision of the wrong shape, non-finite, asymmetric or with a non-positive diagonal; scalars in the statistics file disagree with the manifest |

Four states are kept apart: **model unavailable** (503, no prediction at all), **reliability
unavailable** (the model ran; no class is reported), **outside operating conditions** (OOD flag) and
**low confidence**.

## POST /api/predict  (multipart/form-data, field `file`)
Query parameters: `explain` (bool, default `false`): also compute Grad-CAM for the highest-scoring
class; `target_class` (one of the classes): compute Grad-CAM for that class (implies `explain`). The
default request runs one forward pass and no Grad-CAM. Requesting an explanation never changes the
decision, probabilities or OOD score: the explanation pass must reproduce the prediction's logits
(within 1e-4) or the request fails with 500.
Errors: 400 (empty, dimensions out of range), 413 (> 10 MB), 415 (not a decodable PNG/JPEG/BMP/TIFF),
422 (blank image, or `target_class` not one of the classes), 500 (inference failed; no traceback, nothing
stored), 503 (no model loaded).
```json
{"decision": {"status": "class_reported | abstain_low_confidence | outside_operating_conditions | reliability_unavailable",
              "reported_class": "meningioma | null", "message": "…",
              "reason_code": "…"},                // only for reliability_unavailable (a reliability_state.code)
 "predicted_class": "meningioma",               // highest-scoring class, always present (see decision)
 "reported_class": "meningioma",                // null unless decision.status == class_reported
 "probabilities": {"glioma": 0.01, "meningioma": 0.98, "pituitary": 0.01},     // calibrated if applied
 "raw_probabilities": {"glioma": 0.00, "meningioma": 0.99, "pituitary": 0.00}, // softmax at T = 1
 "confidence": 0.98, "entropy_normalized": 0.08, "classes": ["glioma", "meningioma", "pituitary"],
 "reliability": {"available": true, "code": "applied", "reason": "…"},   // as in /api/health
 "calibration": {"applied": true, "method": "temperature scaling", "temperature": 1.4996, "status": "applied", "note": "…"},
 "uncertainty": {"abstention_threshold": 0.889, "threshold_validated": true, "below_threshold": false},  // null/false/null when reliability is unavailable
 "ood": {"available": true, "method": "mahalanobis", "score": 2217.6, "threshold": 3390.3, "flagged": false, "note": "…"},
 "input_quality": {"status": "ok | warn", "checks": [{"check": "grayscale", "status": "ok", "message": "…"}]},
 "warnings": ["…"],                             // messages of the checks with status warn
 "explanation": {"method": "Grad-CAM", "requested": false, "target_class": null, "target_class_source": null,
                 "target_layer": "features[-1]", "note": "Not computed. Request it with explain=true …"},
     // with explain=true: requested true, target_class = predicted_class, target_class_source "highest_score"
     // with target_class=X: requested true, target_class X, target_class_source "requested"
 "image_png": "data:image/png;base64,…",       // 224x224 grayscale as the model saw it
 "gradcam_png": null,                           // overlay for explanation.target_class when requested
 "heatmap_png": null,                           // RGBA heatmap only, when requested
 "input": {"width": 512, "height": 512, "mode": "L", "format": "PNG"},
 "preprocessing": {"steps": ["…"], "augmentation": null},
 "model": {"run": "F-P__efficientnet_b0_ft__s0", "architecture": "efficientnet_b0_ft", "checkpoint_sha256": "…",
           "model_name": "mritrust-efficientnet_b0_ft-F-P-s0", "model_version": "1.0.0"},
 "disclaimer": "Educational research prototype. Not a medical device and not a diagnosis. …"}
```
Decision order: reliability bundle unavailable → `reliability_unavailable`; else OOD flag →
`outside_operating_conditions`; else calibrated confidence < threshold → `abstain_low_confidence`; else
`class_reported`. With reliability unavailable, `probabilities` equal `raw_probabilities` and are shown
for transparency only, `ood.available` is false and `uncertainty.abstention_threshold` is null; there is
no fallback threshold. `predicted_class` (the highest score) is present in every outcome; only
`reported_class` is a result.

The model has **no "no tumour" class**. `class_reported` is still returned for some out-of-scope inputs:
with the deployed thresholds, 19.9 % of tumour-free Kaggle slices and 47.5 % of the F-X source-shift
slices received a class (`reports/patients/PATIENT_ANALYSIS.md`). The UI says next to every result that a
withheld class rules nothing out.

Example:
```bash
curl -s -F "file=@slice.png" "http://127.0.0.1:8000/api/predict" | python -m json.tool                  # prediction only
curl -s -F "file=@slice.png" "http://127.0.0.1:8000/api/predict?explain=true" | python -m json.tool      # + Grad-CAM, top class
curl -s -F "file=@slice.png" "http://127.0.0.1:8000/api/predict?target_class=glioma" | python -m json.tool  # + Grad-CAM for glioma
```

## GET /api/model
Model card of the loaded checkpoint (503 if none): run, architecture, protocol, classes, seed, best
epoch, validation macro-F1, checkpoint SHA-256, train/val/test sizes, test metrics with patient
cluster-bootstrap CIs, F-X stress-test metrics with `external_metrics_note` (not an external test),
`reliability_status`, `reliability_state`, `manifest` (summary) and `limitations`.

## GET /api/manifest
`artifacts/model_manifest.json` as committed (404 if absent). Works without a checkpoint.

## GET /api/methodology
`{"config": {audit, split, image, train}, "protocols": {...}, "manifest": {...}, "splits_summary": {...}}` —
the configuration actually used, for the Methodology page.

## GET /api/results, GET /api/audit
`reports/results/summary.json` and `reports/audit/audit_summary.json` as stored (404 if absent). Any key
may be absent; the UI renders the sections that exist.

## GET /api/reports/{name}
Whitelisted committed reports: `selection`, `reliability`, `errors`, `patients`, `explainability`, `dataset`,
`training`, `sanity` (files under `reports/`). Unknown names → 404; never a user-supplied path.

## GET /api/figures/{name}.png
Whitelisted committed figures: `misclassified`, `preprocessing`, `samples`, `class_distribution`,
`gradcam_examples`, `sanity_cascade`. All images in them are Figshare slices (CC BY 4.0).

## GET /api/gallery, GET /api/gallery/{uid}.png
Up to 24 Figshare slices (CC BY 4.0) from the **test patients** of the loaded model's split, one per
patient: `[{"uid": "fs_0123", "label": "glioma", "url": "/api/gallery/fs_0123.png"}]`. Only listed
uids are served.

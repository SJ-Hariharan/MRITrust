# MRITrust HTTP API contract (v1)

Backend: FastAPI (`src/mritrust/api/main.py`). Frontend: static files in
`src/mritrust/api/static/` served at `/`. All JSON. No endpoint ever returns
invented numbers: every value comes from a checkpoint, a run's `metrics.json`,
or a generated report file. Missing artefacts are reported as missing.

## GET /api/health
```json
{"status": "ok", "model_loaded": true, "device": "cpu",
 "checkpoint": "runs/F-P__resnet18_ft__s0/best.pt", "error": null,
 "precomputed_reports": {
   "results": {"available": true, "file": "reports/results/summary.json", "generated_at": "…"},
   "audit":   {"available": true, "file": "reports/audit/audit_summary.json", "generated_at": null}}}
```
If no checkpoint exists: `model_loaded: false` and `error` holds a human-readable
explanation including the command to train one. The UI must show it, and must say that the
precomputed reports remain browsable. `precomputed_reports` lists the committed report files that
`/api/results` and `/api/audit` serve as stored; the UI labels those views as precomputed, never
as live inference.

## GET /api/model
Model card for the loaded checkpoint (503 with `{"detail": "..."}` if none is loaded):
```json
{"run": "F-P__resnet18_ft__s0", "model_name": "resnet18_ft", "protocol": "F-P",
 "protocol_description": "Figshare patient-grouped split", "classes": ["glioma","meningioma","pituitary"],
 "seed": 0, "best_epoch": 7, "val_macro_f1": 0.93, "checkpoint_sha256": "…", "input_size": 224,
 "train_n": 1958, "val_n": 492, "test_n": 614,
 "test_metrics": {"accuracy": 0.9, "macro_f1": 0.9, "roc_auc_ovr_macro": 0.98, "ece": 0.03,
                  "ci95": {"accuracy": [0.87, 0.93], "macro_f1": [..], "n_clusters": 47}},
 "external_metrics": {"accuracy": .., "macro_f1": .., "n": 394} ,
 "external_metrics_note": "F-X is a source-shift stress test … not an independent external or clinical test.",
 "dataset": "Figshare brain tumor dataset (Cheng et al.), CC BY 4.0, 3,064 T1-CE slices / 233 patients",
 "limitations": ["…", "…"]}
```

## POST /api/predict  (multipart/form-data, field `file`)
Accepts PNG/JPEG/BMP/TIFF ≤ 10 MB, dimensions 64–4096 px (checked from the header, before the
pixels are decoded). Errors → HTTP 400/413/415/503 with `{"detail": "message"}` (503 = no model
loaded, or the checkpoint is missing, corrupt or not a plain weights file).
The upload is processed in memory and discarded; it is never written to disk or logged.
The server is meant to run on 127.0.0.1 only (`mritrust serve`).
```json
{"predicted_class": "meningioma",
 "probabilities": {"glioma": 0.03, "meningioma": 0.95, "pituitary": 0.02},
 "confidence": 0.95, "entropy_normalized": 0.12,
 "classes": ["glioma","meningioma","pituitary"],
 "image_png": "data:image/png;base64,…",        // the grayscale image as the model saw it (224x224)
 "gradcam_png": "data:image/png;base64,…",      // Grad-CAM overlay for predicted class, same size
 "heatmap_png": "data:image/png;base64,…",      // heatmap only (RGBA, transparent background)
 "input": {"width": 512, "height": 512, "mode": "L", "format": "PNG"},
 "warnings": ["Image is RGB with colour content: this model was trained on grayscale MRI…"],
 "model": {"run": "F-P__resnet18_ft__s0", "checkpoint_sha256": "…"},
 "disclaimer": "Educational research prototype. Not a diagnostic device…"}
```
The model has NO "no tumour" class: it always outputs one of three tumour types.
The UI must say so next to the result.

## GET /api/results
Contents of `reports/results/summary.json` (404 if not generated yet):
```json
{"generated_at": "…",
 "protocols": {"F-P": "Figshare patient-grouped split", "...": "..."},
 "aggregate": [{"protocol": "F-P", "model": "resnet18_ft", "n_seeds": 3,
                "accuracy_mean": .9, "accuracy_sd": .01, "macro_f1_mean": .9, "macro_f1_sd": .01,
                "auc_mean": .98, "ece_mean": .03, "test_n": 614}],
 "runs": [{"run": "F-P__resnet18_ft__s0", "protocol": "F-P", "model": "resnet18_ft", "seed": 0,
           "test": {"accuracy": .., "macro_f1": .., "roc_auc_ovr_macro": .., "ece": .., "brier": .., "n": 614,
                    "ci95": {"accuracy": [lo, hi], "macro_f1": [lo, hi]}},
           "external_F-X": {"accuracy": .., "macro_f1": .., "n": 394} }],
 "confusion": {"F-P__resnet18_ft__s0": {"classes": [..], "matrix": [[..],[..],[..]]}},
 "reliability": {"F-P__resnet18_ft__s0": [{"lo": 0.9, "hi": 0.93, "n": 40, "accuracy": .9, "confidence": .92}]},
 "roc": {"F-P__resnet18_ft__s0": {"glioma": {"fpr": [..], "tpr": [..]}}},
 "kaggle_leak_breakdown": [{"run": "K-A__resnet18_ft__s0", "subset": "duplicate of a training image", "n": 1138, "accuracy": .99}],
 "shortcuts": [{"study": "kaggle", "protocol": "K-A", "features": "metadata only", "accuracy": .7, "macro_f1": .6, "test_n": 1600}],
 "gradcam_mask": [{"run": "F-P__resnet18_ft__s0", "subset": "correct", "n": 500, "energy_in_mask_mean": .4,
                   "mask_area_mean": .02, "pointing_game": .6}]}
```
Any key may be absent; the UI must render the sections that exist and say which are missing.

## GET /api/audit
Contents of `reports/audit/audit_summary.json` (see the audit module).

## GET /api/gallery
Up to 24 genuine Figshare slices (CC BY 4.0) from the **test patients** of the loaded
model's split (images that model never trained on):
```json
[{"uid": "fs_0123", "label": "glioma", "patient": "112233", "url": "/api/gallery/fs_0123.png"}]
```
## GET /api/gallery/{uid}.png — the image file.

# Architecture

MRITrust is one Python package (`src/mritrust/`) with a single CLI (`mritrust <command>`), a FastAPI
backend and a build-free static frontend. Each pipeline stage reads committed manifests or the outputs
of the previous stage and writes a regenerable report; nothing depends on notebook state.

```
 data/raw  ──download──▶  data/interim ──prepare──▶ data/manifests/images.csv ──audit──▶ audit_images.csv, reports/audit/
                                                          │                                   │
                                                          └──────────── split (pinned, SHA256SUMS) ◀┘
                                                                              │
 data/cache/images_256.npy ◀──cache──  images                                 ▼
            │                                                   data/manifests/splits/*.csv
            └───────────────────────── train (3 seeds × 4 models × protocols) ──▶ runs/<run>/{best.pt, metrics.json,
                                                                                    history.csv, predictions_*.csv}
                                                                              │
      report ──▶ reports/results/        gradcam / sanity ──▶ reports/gradcam, reports/sanity
      select ──▶ reports/selection/  (validation only)
      reliability ──▶ reports/reliability/, artifacts/model_manifest.json, runs/<run>/reliability_stats.npz
      errors ──▶ reports/errors/      xai-checks ──▶ reports/explainability/
      dataset-report ──▶ reports/dataset_audit.md, reports/dataset/      curves ──▶ reports/training/
                                                                              │
                         serve: FastAPI  ◀── manifest + checkpoint + reports ─┘ ──▶ static UI (views.js, pages.js, app.js)
```

## Modules

| Package | Responsibility |
|---|---|
| `data/` | download (checksummed), prepare (`.mat` → PNG + masks + manifest), hashing (SHA-256, pixel MD5, pHash × 8 transforms), audit (duplicates, provenance, leakage), split (protocols, grouped stratification, checksum pinning), cache (256 px memmap), dataset_report |
| `models/` | architectures (SmallCNN, ResNet-18 frozen/fine-tuned, EfficientNet-B0), data (canonical `gray_resized` + transforms), train (seeded, resumable, early stopping on val macro-F1, single test evaluation), predict (inference pipeline used by the app) |
| `evaluation/` | metrics (incl. cluster bootstrap, class-wise, patient aggregation), shortcut baselines, Grad-CAM and mask agreement, sanity checks, report aggregation, training curves |
| `reliability/` | calibration (temperature scaling, ECE/NLL/Brier, risk–coverage, abstention rule), OOD scores (MSP, entropy, energy, Mahalanobis), validation-only model selection, the reliability pipeline + manifest, error analysis, extra Grad-CAM checks |
| `external/` | BDNeuro-MRI audit under a pre-registered protocol |
| `api/` | FastAPI app and static UI |
| `verify.py`, `doctor.py`, `runs_import.py` | integrity checks, environment report, safe import of runs trained elsewhere |

## Inference request path

1. `_decode_upload` — size/format/dimension limits from the header, decode, blank-image rejection.
2. `preprocess` — the same function chain that built the training cache (`gray_resized`) plus the eval transform. `tests/test_reliability.py::test_inference_preprocessing_matches_training_cache_path` asserts tensor equality.
3. `Predictor.predict` — one forward pass under `torch.inference_mode`, no backpropagation. `ModelStages` (in `models/architectures.py`) splits the network into trunk → embedding → linear head without hooks; it reproduces `model(x)` bit for bit and its embedding is the one the Mahalanobis statistics were fitted on (`tests/test_models.py`). Runs in the API threadpool; nothing per-request is stored on the predictor.
4. `Reliability` — loaded once from the manifest; applies only if the checkpoint's SHA-256 matches, the statistics file's SHA-256 matches, and every parameter is finite and in range with the right shapes. Otherwise `reliability_state` names the reason (`docs/API_CONTRACT.md`).
5. `decide` — reliability unavailable → no class; OOD flag → no class; calibrated confidence < τ → no class; else report the class.
6. Grad-CAM, only with `explain=true` or `target_class`: gradients of the chosen logit w.r.t. the target-layer activations via `torch.autograd.grad` on request-local tensors (no parameter `.grad`, no hooks). Equal to the hook-based `evaluation.explainability.GradCAM` used by the offline analyses (tested).
7. `_format` — JSON with decision, reliability state, calibrated and raw probabilities, uncertainty, OOD, input checks, explanation, preprocessing and model identity.

`scripts/check_inference_parity.py` runs this path on all 614 F-P test slices and compares it with the
saved evaluation outputs (see `docs/MODEL_CARD.md`, "Inference-path parity").

## Model and experiment management

- **Run directory** `runs/<protocol>__<model>__s<seed>/`: `best.pt` (weights + class map + input size), `config.json`, `metrics.json` (val/test/F-X metrics, environment, split SHA-256), `history.csv`, per-split predictions. Git-ignored; seed-0 checkpoints are kept, other seeds keep metrics only.
- **Model manifest** `artifacts/model_manifest.json` (committed): model name/version, architecture, dataset version, split file + SHA-256, preprocessing, training configuration and environment, checkpoint SHA-256, temperature, abstention rule and τ, OOD method/threshold/statistics SHA-256, evaluation reports, known limitations.
- **Reports** are regenerated by commands, never edited by hand; tests check that the manifest, selection and reliability reports agree.
- No experiment-tracking service: run directories + committed JSON reports are enough at this scale and keep the project free of external infrastructure.

## Compute

Training streams from a memory-mapped 256 px cache, so 8 GB RAM is enough. Devices: CPU everywhere,
Apple MPS (`--device mps`; note that MPS is invisible inside the Claude Code sandbox), CUDA via the
Colab/Kaggle notebook (`notebooks/train_colab.ipynb`) and `mritrust import-runs`. Inference and all
reliability/explainability steps run on CPU; `tests/test_reliability.py::test_mps_matches_cpu` checks
MPS against CPU where available. Mixed precision is not used: the models are small, and the
fp32 results are the ones every committed number refers to.

## Frontend

Plain HTML/CSS/JS served by FastAPI (no build step). `views.js` holds pure renderers (data → HTML/SVG)
and `fetchJSON`; it is unit-tested with Node's built-in runner (`tests/frontend/`). `pages.js` holds the
Overview, Dashboard and Methodology tabs; `app.js` holds tabs, upload/analysis, Evaluation, Dataset
audit and Model card. All numbers come from API responses; a test rejects hardcoded metric literals.

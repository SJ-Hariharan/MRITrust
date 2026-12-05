# Changelog

Notable changes to MRITrust. Every version is an **educational research prototype**: none is a medical
device, none has been clinically evaluated, and none includes a test on an independent external cohort.
Versions follow the package version in `pyproject.toml`. No version has been tagged or released yet.

## [Unreleased]

### 2026-12-05: prediction path, reliability-unavailable state, patient-level analysis

Model weights, splits, thresholds and every previously reported number are unchanged.

#### Changed
- Ordinary prediction is one forward pass under `torch.inference_mode`: logits and the penultimate embedding
  come from `ModelStages` (hook-free split of each architecture, bit-identical to `model(x)`). Grad-CAM runs only
  when requested (`POST /api/predict?explain=true` or `?target_class=`); its implementation uses
  `torch.autograd.grad` on request-local tensors and matches the offline `GradCAM` (tested). Inference runs in
  the API threadpool; concurrent requests are isolated (tested).
- A loaded model whose reliability bundle is unavailable (manifest missing or malformed, checkpoint or
  statistics checksum mismatch, non-finite or out-of-range temperature/threshold, malformed statistics,
  class list mismatch) now returns `decision.status = reliability_unavailable` with no reported class and a
  `reason_code`. The former fallback (raw scores with a fixed 0.6 threshold) is removed.
- API contract v3 (`docs/API_CONTRACT.md`): `reliability_state` in health, model card and predictions;
  `explanation.requested` and `target_class_source`; `gradcam_png`/`heatmap_png` are null unless requested.
- UI: the fourth outcome, a reliability-unavailable notice, and a *Compute Grad-CAM* button; Dashboard section
  "Patients and deployed policy".

#### Added
- `mritrust patient-eval` (`reports/patients/`): meningioma→glioma errors by patient, deployed-policy coverage,
  accuracy when shown and rejection counts by rule and class (F-P test, F-X, Kaggle no-tumour), patient-clustered
  bootstrap intervals and patient-level accuracy, from saved predictions with hash-identified inputs and verified
  row alignment. Initial implementation by Codex (OpenAI CLI) in an isolated worktree, reviewed and amended.
- `scripts/check_inference_parity.py`: app prediction path vs saved scores on all 614 F-P test slices.
- `docs/INDEPENDENT_EVALUATION_PROTOCOL.md`: frozen system and acceptance criteria; independent evaluation pending.
- Tests: reliability bundle validation (missing, hash, malformed, numeric), the unavailable state through the
  API, Grad-CAM on request, no backpropagation in ordinary prediction, `ModelStages` equivalence, concurrency,
  patient-eval alignment and aggregation, UI renderers for the new outcome.

### 2026-12-01: reliability layer, model selection, dashboard

Trained weights, committed splits and every previously reported number are unchanged. New analyses
run the existing checkpoints; new numbers are in new report files.

#### Added
- `mritrust select`: final-model selection on validation metrics only (mean macro-F1 over seeds, tie-break
  on calibration, size), with parameter counts and CPU latency (`reports/selection/`). It selects
  EfficientNet-B0; the selection rule was written after the test results were public, which the report states.
- `mritrust reliability`: temperature scaling fitted on validation, an abstention threshold chosen on
  validation, OOD scores (MSP, entropy, energy, Mahalanobis) evaluated on tumour-free Kaggle slices,
  other-source tumour slices and synthetic corruptions, and the model manifest
  `artifacts/model_manifest.json` (`reports/reliability/`).
- `mritrust errors` (false negatives/positives per class, patient concentration, confidence of errors,
  error rate by tumour size and intensity, misclassified examples), `mritrust xai-checks` (class contrast,
  perturbation stability, border and background focus of Grad-CAM), `mritrust dataset-report`
  (`reports/dataset_audit.md`: composition, decode check, quality, duplicates, split leakage checks,
  preprocessing examples) and `mritrust curves` (training histories for the dashboard).
- App: the served model comes from the manifest and is hash-checked; each result is *class reported*,
  *withheld (low confidence)* or *outside operating conditions*, with calibrated and raw probabilities,
  input-quality checks, the OOD score, model version and Grad-CAM for any selected class. New Overview
  (landing), Dashboard (dataset, model comparison, training curves, test performance, calibration,
  abstention, OOD, errors, explainability, limitations) and Methodology tabs, all drawn from committed
  reports. Blank uploads are rejected (422).
- API: `GET /api/manifest`, `/api/methodology`, `/api/reports/{name}`, `/api/figures/{name}.png`;
  `POST /api/predict?target_class=`; new response fields (see `docs/API_CONTRACT.md`, now v2).
- Shared canonical preprocessing function for the training cache and inference, with an equality test.
- Tests for calibration, abstention, OOD scores, selection, error analysis, preprocessing consistency,
  manifest/hash handling, the reliability-aware API and device consistency; Node unit tests for the UI
  renderers (`tests/frontend/`); ruff lint and the Node tests in CI.
- Docs: `docs/ARCHITECTURE.md`, `docs/research_references.md`, `FINAL_ENGINEERING_REPORT.md`; model card,
  API contract, demo guide and README updated.

#### Changed
- The app serves `F-P__efficientnet_b0_ft__s0` instead of `F-P__resnet18_ft__s0`.
- The gallery endpoint no longer returns the (hashed) patient identifier.

### Earlier unreleased changes

Engineering, usability and repository hygiene only. **Models, configs, committed splits, the test
protocol and every reported number are unchanged.**

### Added
- `mritrust doctor [--json]`: reports, without network or data access, which committed artefacts,
  packages (checked against the `requirements.txt` pins) and local datasets, caches and checkpoints are
  present, and what can be done with them.
- `mritrust --version`.
- App: a status line shows whether live inference is on, and every results view says where it comes
  from. "Precomputed" marks the committed report files and "Live inference" marks a model output for
  an uploaded image. Without a checkpoint, the Analyze tab now points to the precomputed views, and the
  Model card tab shows the stored metrics of the default run, labelled as such.
- App, Evaluation tab: the integrity checks recorded with the results, patient-level F-P results with
  patient-bootstrap CIs, and the BDNeuro-MRI audit with the reason it was withdrawn as an external test.
  All of these were already in `reports/results/summary.json`.
- `GET /api/health` gains `precomputed_reports`. `GET /api/model` gains `external_metrics_note`.
- Community and release files: `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  issue and pull-request templates, `docs/RELEASE_CHECKLIST.md`, `docs/DEMO.md`,
  `PORTFOLIO_READINESS.md`.
- CI: a `mritrust doctor` smoke step. A CodeQL workflow (Python, JavaScript, Actions) and a
  Dependabot configuration (Actions updates; pip version bumps disabled because the pins define the
  results environment).

### Changed
- The app's Model card no longer labels F-X metrics "External evaluation … a different dataset the
  model never saw". It now names F-X as a source-shift stress test with unverified labels, as the docs
  already did.
- Missing datasets, image cache or checkpoint now produce a one-line instruction instead of a
  traceback (`mritrust cache`, `train`, `gradcam`, `shortcuts`, `sanity`). `mritrust cache` checks for
  the prepared images before allocating its output, so a failed run leaves no partial cache.
- `mritrust serve` explains how to install the app dependencies if they are missing.
- GitHub Actions are pinned to full commit SHAs (checkout v7.0.1, setup-python v7.1.0), and checkout
  no longer persists credentials.
- `docs/API_CONTRACT.md`: `/api/model` returns 503 (not 404) when no checkpoint is loaded, which is
  what the code always did.

## [0.1.0] - 2026-11-27, public research snapshot

Published as a single snapshot commit on `main` (`6e0d532`). It was not tagged or released.

- Leakage audit of Kaggle Brain Tumor MRI v2 pooled with Figshare. Six protocols with checksum-pinned,
  patient-grouped splits. A 33-run CNN matrix. Slice- and patient-level metrics with cluster-bootstrap
  CIs, shortcut baselines, Grad-CAM mask comparison and randomisation sanity checks.
- BDNeuro-MRI v9 audited under a pre-registered protocol and withdrawn as an external test: 87.7 % of
  its images duplicate Kaggle v2 or Figshare images.
- Local-only web app, plus CI on Ubuntu and macOS with Python 3.12 and no data download.

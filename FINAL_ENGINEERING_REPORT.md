# MRITrust — final engineering report (2026-12-01)

> **Update 2026-12-05.** Two behaviours described below as of 2026-12-01 have changed: (1) a loaded model
> whose reliability bundle is missing, mismatched or invalid no longer falls back to raw scores with a
> fixed 0.6 threshold; it reports no class (`reliability_unavailable`); (2) ordinary prediction no longer
> runs Grad-CAM: it is one forward pass, and Grad-CAM runs only on request. The patient-level analysis of
> the deployed decisions is in `reports/patients/`, and the protocol for an independent cohort in
> `docs/INDEPENDENT_EVALUATION_PROTOCOL.md`. See CHANGELOG (2026-12-05) for details and verification.

MRITrust is an **educational research prototype**, not a medical device. It classifies the tumour
*type* (glioma, meningioma, pituitary) of curated 2-D T1-weighted contrast-enhanced slices. It has no
"no tumour" class, has not been tested on an independent external cohort and has not been clinically
validated. Every number below is read from a committed, regenerable report file; the file is named next
to it.

## 1. What existed before this round

The repository (public snapshot on `main`, PR #1 merged 2026-11-30) already had a complete, tested
leakage-aware evaluation pipeline. Inventory after inspection and re-running `mritrust doctor`,
`mritrust verify` and the test suite (109 tests, all passing):

| Component | Existing implementation | Status found | Problem | Action this round |
|---|---|---|---|---|
| Dataset acquisition | Figshare (MD5-checked) + Kaggle v2 via kagglehub | implemented, verified | – | kept |
| Fingerprints, duplicate/near-duplicate audit, provenance linkage | `data/hashing.py`, `data/audit.py`, `reports/audit/` | implemented, verified (criterion validated on known pairs) | data-quality statistics (sizes, modes, blank images, decode failures) scattered, no single report | added `mritrust dataset-report` → `reports/dataset_audit.md` |
| Group-aware splits | 6 protocols × 3 seeds, SHA-256 pinned, overwrite guard | implemented, verified (`mritrust verify`) | – | kept; crossing checks added to the dataset report |
| Training | `models/train.py`: seeds, config, AdamW + cosine, early stopping on val macro-F1, resume, class weights, provenance | implemented, verified (33 runs: 7 MPS, 26 T4) | no mixed precision (not needed at this size) | kept; curves exported for the dashboard |
| Models | SmallCNN, ResNet-18 frozen/fine-tuned, EfficientNet-B0 | implemented | app model fixed to ResNet-18 without a documented comparison across architectures | added validation-only selection |
| Metrics | slice + patient level, class-wise, cluster-bootstrap CIs, ECE/Brier/reliability tables | implemented, tested | – | kept |
| Shortcut baselines | metadata / intensity / thumbnail classifiers | implemented, run | – | kept |
| Grad-CAM | own implementation (tested vs hand computation), mask comparison, Adebayo sanity checks | implemented, run | no class-contrast, stability or border/background checks | added `mritrust xai-checks` |
| Calibration | ECE reported | partially implemented | no post-hoc calibration, softmax shown as "confidence" | added temperature scaling (validation) |
| Uncertainty / abstention | a fixed "< 60 %" warning | partially implemented | threshold not validated | added a validation-chosen abstention rule |
| OOD detection | none (input heuristics only) | missing | model names a tumour type for any input | added and evaluated MSP, entropy, energy, Mahalanobis; Mahalanobis deployed |
| External evaluation | BDNeuro-MRI audited under a pre-registered protocol and withdrawn (87.7 % duplicates); F-X source-shift stress test | implemented, documented | no valid external cohort exists | unchanged; status restated |
| Model manifest / versioning | checkpoint SHA-256 shown in the app | partially implemented | no machine-readable manifest; app loaded a hardcoded run | added `artifacts/model_manifest.json`, hash-checked at load |
| Backend | FastAPI: health, model card, predict, results, audit, gallery; safe loading; no storage | implemented, tested | monolithic predict path; no calibration/OOD/decision; no target-class Grad-CAM | layered inference path, new endpoints |
| Frontend | static UI: Analyze, Evaluation, Dataset audit, Model card | implemented, tested | no landing page, dashboard (curves, selection, calibration, OOD, errors) or methodology page | added Overview, Dashboard, Methodology; new result view |
| Tests / CI | 109 pytest tests; CI on Ubuntu + macOS without data | implemented | no lint, no frontend tests | added ruff, Node UI tests, reliability tests |

An independent read-only review of the new code (run as a subagent) found 10 issues, all fixed before commit:
an abstention claim that mixed calibrated and uncalibrated scales, UI/API sentences that hardcoded measured
shares, a manifest loader that could fail hard instead of degrading, 16-bit uploads clipped instead of scaled,
tie handling in the threshold rule, float32 storage of OOD statistics, dashboard sections that a malformed
report could break, and stale model-card labels.

Nothing was broken in the sense of failing; the gaps were missing trust features and a model choice
that had never been compared across architectures.

## 2. Dataset, leakage and split (unchanged science, consolidated report)

Source: Figshare brain tumor dataset (Cheng et al. 2015/2016, v8, CC BY 4.0): 3,064 slices, 233 patients,
1,426 glioma / 708 meningioma / 930 pituitary, expert masks, real patient IDs. The ~7,200-image 4-class
Kaggle v2 dataset of the original brief was audited and is **not suitable as a benchmark**: 1,420 of its
1,600 official test images (88.8 %) share a duplicate group or a patient with training; file metadata alone
separates tumour from no-tumour; its no-tumour images (Br35H) carry no open licence. It is used only to
measure leakage and as a source-shift stress test. Decode check: 10,264 files, 0 failures; no blank images.
Primary split F-P: patient-grouped, class-stratified, 3 seeds; 0 patients and 0 near-duplicate groups cross
partitions in any F-P split. Details: [reports/dataset_audit.md](reports/dataset_audit.md),
[docs/DATASET_DECISION.md](docs/DATASET_DECISION.md).

## 3. Model selection and the deployed model

`mritrust select` ([MODEL_SELECTION.md](reports/selection/MODEL_SELECTION.md)) ranks the four F-P
architectures by mean validation macro-F1 over 3 seeds: EfficientNet-B0 0.951 ± 0.025, ResNet-18 (fine-tuned)
0.933 ± 0.040, SmallCNN 0.883 ± 0.080, ResNet-18 frozen 0.827 ± 0.007. Deployed: `F-P__efficientnet_b0_ft__s0`
(4.0 M parameters; the only retained EfficientNet checkpoint, also the best seed on validation).
Training configuration: ImageNet initialisation, AdamW lr 3e-4, weight decay 1e-4, cosine schedule, batch 32,
≤ 20 epochs, early stopping on val macro-F1 (patience 5), inverse-frequency class weights, mild augmentation;
trained on a Kaggle T4 (CUDA); checkpoint epoch 12.

**Integrity caveat.** The selection code reads no test metric, but the rule was written after all test
results had been published, and it selects the architecture with the best mean test score as well. The
earlier app model (ResNet-18), fixed before any test result existed, remains documented. The deployed
model's test numbers are internal estimates that informed a deployment choice, not a pristine held-out result.

## 4. Measured results of the deployed model (held-out F-P seed-0 test split)

From `reports/results/` (generated 2026-11-27, unchanged): 614 slices / 46 patients; slice accuracy 0.951
[95 % patient-bootstrap CI 0.900, 0.984], macro-F1 0.945 [0.885, 0.981], balanced accuracy 0.933,
ROC-AUC (OvR macro) 0.992; patient-level accuracy 0.935 (46 patients, mean slice probability).
Per class: glioma sensitivity 0.997, specificity 0.924; meningioma sensitivity 0.830 [0.648, 0.948];
pituitary sensitivity 0.973. Across 3 seeds (EfficientNet-B0): accuracy 0.943 ± 0.008, macro-F1 0.938 ± 0.006.
Source-shift stress test F-X (394 non-Figshare Kaggle tumour images, unverified labels): macro-F1 0.574 ± 0.020
over seeds — performance does not transfer to other sources.

Error analysis ([ERROR_ANALYSIS.md](reports/errors/ERROR_ANALYSIS.md)): 30 errors; 22 are meningioma
predicted as glioma (the main false-negative mode); 11 of 46 patients have an error and 3 patients hold 63 %
of them; 3 patients are misclassified at patient level. The deployed abstention rule withholds 15 of the 30
errors (and 24 correct slices); the other 15 are shown with calibrated confidence ≥ τ.

## 5. Calibration, abstention and OOD

From [RELIABILITY.md](reports/reliability/RELIABILITY.md) (all thresholds fitted on validation; deployed
OOD detector fixed before any OOD set was scored):

- Temperature T = 1.50. Test ECE 0.035 → 0.027, NLL 0.206 → 0.158, Brier 0.078 → 0.075 (15-bin top-label ECE).
- Abstention τ = 0.889 on calibrated confidence (validation: selective risk ≤ 1 %, coverage 0.949). Test:
  coverage 0.936, accuracy on answered 0.974 (vs 0.951), accuracy on withheld 0.615. Meningioma coverage
  0.887, selective accuracy 0.888.
- OOD (Mahalanobis, 95th-percentile validation threshold): flags 5.0 % of in-distribution test slices,
  68.1 % of 1,800 tumour-free Kaggle slices (AUROC 0.946), 37.3 % of other-source tumour slices (AUROC 0.806),
  91–100 % of inverted / noisy / pure-noise images. MSP would flag only 22.5 % of heavily noised slices
  (the model is confidently wrong on them); Mahalanobis flags all.
- After both checks, **19.9 % of tumour-free slices are still shown a tumour type**, and 47.5 % of
  other-source tumour slices get a class (whose accuracy is low). The app therefore never presents an output
  as a diagnosis and says that a withheld result rules nothing out.

## 6. Explainability

From [EXPLAINABILITY.md](reports/explainability/EXPLAINABILITY.md) (492 validation images, never test):

- **Model-dependent:** cascading weight randomisation of EfficientNet-B0 destroys the maps (Adebayo sanity
  check passes; `reports/sanity/`). The label-randomisation check exists for ResNet-18 only.
- **Class-specific:** mean Spearman correlation between the maps for the three classes on the same image is
  -0.31 (negative: different classes point at different regions).
- **Stability:** brightness ×1.1 and a 4-px shift barely change the maps (Spearman 0.998 and
  0.958; predictions flip in 0.4% and 0.8% of images). **Mild Gaussian noise
  (σ = 2 % of the intensity range) flips 10.8% of predictions** (map Spearman 0.84): the model is brittle to noise
  it never saw in training. This is a robustness limitation, not only an explanation issue.
- **On anatomy:** 4.9% of map energy lies in the 10 % border band (35% of the image) and
  6.8% on background outside the head (43% of the image); no image has most of its
  map on either. No border or background shortcut is visible.
- **Mask overlap (test):** 9.9 % of map energy inside expert tumour masks covering 1.7 % of the image (centre
  prior 3.8 %); pointing game 0.45 vs 0.25 for the centre prior; pituitary tumours are poorly localised (0.155).
- Grad-CAM remains a coarse 7×7 attribution, not a tumour outline and not evidence of radiologist-like reasoning.

## 7. Backend and frontend

- Backend (FastAPI, `docs/API_CONTRACT.md` v2): ingestion/validation → canonical preprocessing (shared
  with the training cache; equality tested) → one forward/backward pass (logits, embedding, Grad-CAM) →
  calibration/abstention/OOD from the manifest (applied only if checkpoint and statistics SHA-256 match) →
  decision → response. Model loaded once; uploads processed in memory, never stored; the request log holds
  only size, format, dimensions, outcome and latency. Endpoints: health, model, manifest, methodology,
  predict (with `target_class`), results, audit, reports/{name}, figures/{name}, gallery.
- Frontend (no build step): Overview (landing with measured headline numbers), Analyze (drag-and-drop,
  file checks, sample test slices, outcome, calibrated vs raw scores, reliability panel separating
  confidence / calibration / input checks / OOD / explanation, Grad-CAM overlay with opacity and class
  selector, preprocessing details), Dashboard (dataset, model comparison, training curves, test
  performance with CIs, calibration, risk–coverage, OOD, errors, explainability, limitations), Evaluation
  (all protocols and leakage), Dataset audit, Methodology (configuration actually used), Model card.
  Verified in the browser at desktop and 375 px widths (no horizontal overflow).

## 8. Tests and CI

Results on 2026-12-02 (macOS arm64, Python 3.12, CPU):

| Suite | Result |
|---|---|
| `python -m pytest` with local data and checkpoints | 142 passed, 1 skipped (MPS parity: MPS is invisible inside the sandbox) |
| MPS parity + determinism tests run outside the sandbox | 2 passed (CPU vs MPS probabilities within 1e-3, Grad-CAM correlation > 0.99) |
| `pytest` as CI runs it (empty data and runs directories) | 135 passed, 8 skipped (tests needing the local data or checkpoint) |
| `node --test tests/frontend/*.test.cjs` | 11 passed |
| `ruff check src tests scripts` | clean |
| `mritrust verify` | ok (split checksums, patient-disjoint partitions, 33 runs match committed splits) |

New tests cover: temperature recovery on synthetic logits, argmax invariance, ECE on known bins, risk–coverage
and the threshold rule (incl. ties), Mahalanobis separation and orientation of all OOD scores, selection
(mean, tie-break, missing checkpoint, no test keys), error-analysis counting, training-cache vs inference
preprocessing equality (PNG/JPEG/RGBA), 16-bit scaling, input checks, decision rules, manifest hash
matching / tampering / malformed manifests, the reliability-aware API schema and target-class Grad-CAM,
whitelisted report/figure endpoints, consistency of the committed manifest with the reports and split
checksums, zero F-P leakage in the dataset report, checkpoint ↔ manifest hash, CPU determinism and MPS
parity; and in the UI, decision wording, escaping, charts, error handling and the absence of hardcoded
metrics. Browser checks (desktop and 375 px): upload → result, class switch for Grad-CAM, all dashboard
sections rendered from report files, no console errors except the expected 404 while a report was missing.
The CI workflow change itself has not run on GitHub yet (nothing pushed).

## 9. Exact commands

```bash
# setup (Python 3.12)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
mritrust doctor && mritrust verify

# data (≈1.05 GB) and audit
mritrust download && mritrust prepare && mritrust audit && mritrust dataset-report
mritrust cache

# training (CPU works; add --device mps on Apple silicon outside a sandbox, or use the Colab notebook + import-runs for CUDA)
mritrust train --protocol F-P --model efficientnet_b0_ft --seed 0
./scripts/run_experiments.sh            # full 33-run matrix

# evaluation, selection, reliability, explainability
mritrust report && mritrust select && mritrust reliability
mritrust errors && mritrust xai-checks && mritrust gradcam && mritrust sanity run && mritrust curves

# tests
python -m pytest && node --test tests/frontend/*.test.cjs && ruff check src tests scripts

# app
mritrust serve                          # http://127.0.0.1:8000
```

## 10. Status by category

**Implemented and tested:** dataset audit and consolidated report; leakage-resistant pinned splits;
training pipeline; 33 runs; slice/patient metrics with CIs; validation-only selection; temperature scaling;
abstention; four OOD scores with per-set evaluation; model manifest with hash checks; Grad-CAM with
randomisation, class-contrast, perturbation and border/background checks; error analysis; layered
backend; frontend with dashboard and methodology; Python, API and UI tests; CI with lint.

**Implemented but not fully validated:** calibration and OOD thresholds outside the Figshare source (fitted
on ~35 validation patients); input-quality heuristics (warnings only, not validated as detectors); MPS
inference parity (passes when run outside the sandbox; skipped inside it and on Linux CI); the label-
randomisation sanity check exists for ResNet-18 only.

**Blocked by data:** independent external cohort with compatible 3-class labels and patient IDs (none
found; BDNeuro-MRI withdrawn); tumour-negative slices from the same source (needed for any detection claim);
subgroup metadata; label review.

**Deferred:** retraining from scratch on this machine (existing checkpoints were reused; nothing was
retrained this round); EfficientNet label-randomisation sanity check (requires one more training run on a
GPU); multi-seed checkpoints for ensembling or seed-variance of calibration; enforced code formatting (lint
covers correctness rules only, to avoid reformatting reviewed research code).

**Not established and not claimed:** clinical validity, diagnostic use, patient benefit, generalisation to
other hospitals or scanners.

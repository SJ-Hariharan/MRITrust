# Methodology

This document explains *how* every number in the reports is produced and *why*
each choice was made. Results are in [`reports/results/RESULTS.md`](../reports/results/RESULTS.md)
and summarised in [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Research question

> Does a brain-MRI tumour classifier generalise to unseen patients, or does its reported
> performance depend on duplicate images, patient overlap, dataset provenance and
> acquisition shortcuts?

These leakage problems were already documented by the PMC leakage-aware benchmark
(PMC13761405) and an independent GitHub audit (leon2378/brain-tumor-detection).
**This project does not claim to discover them.** Its contribution is an independent,
reproducible re-measurement, a patient-grouped experiment on data with real patient IDs,
and a working platform that keeps evaluation honest by construction.

## 2. Data

| Dataset | Role | Images | Patients | Labels |
|---|---|---|---|---|
| Figshare (Cheng et al. 2015/2016), CC BY 4.0 | primary experiment | 3,064 T1-CE slices | 233 (real IDs) | glioma 1,426 / meningioma 708 / pituitary 930, plus expert tumour masks |
| Kaggle Brain Tumor MRI v2 (masoudnickparvar), CC BY 4.0 | leakage reproduction | 7,200 | none in the dataset; recovered for ~67% via linkage | glioma / meningioma / notumor / pituitary (1,800 each) |

Acquisition: `mritrust download` reads the Figshare file list and MD5s from the public API and
verifies every archive; Kaggle v2 is fetched with `kagglehub` (no credentials needed for this
public dataset) with the version pinned in `configs/default.yaml`. `data/manifests/sources.json`
records what was fetched.

Preparation (`mritrust prepare`): Figshare `.mat` files (MATLAB v7.3/HDF5) are read directly out
of the zip archives; images are min–max scaled to 8 bit exactly as in the dataset README and saved
as PNG with their masks. Every image of both datasets gets a row in `data/manifests/images.csv`
with SHA-256 of the file, MD5 of the decoded grayscale pixels, size, colour mode, intensity statistics,
and (Figshare) the patient ID and the authors' `cvind.mat` fold.

## 3. Integrity and leakage audit (`mritrust audit`)

Fingerprints per image: 64-bit DCT pHash for each of the 8 rotations/flips, and a 64×64 thumbnail.

Duplicate criteria (all reported, because the count depends on the method):

| name | definition |
|---|---|
| `exact` | identical decoded grayscale pixels |
| `primary` | pHash Hamming ≤ 8 **and** NCC(64×64) ≥ 0.95, best of 8 dihedral transforms |
| `ncc_only` | NCC ≥ 0.95 (dihedral) |
| `phash_only` | pHash Hamming ≤ 8 (dihedral) |
| `strict_identity` | `primary` without rotations/flips |

`primary` matches the family of criteria used in the PMC study, so results are comparable. All pairs
over the pooled 10,264 images are scored exactly (no approximate nearest neighbours): NCC as a
matrix product of zero-mean unit-norm thumbnails, with only the query block transformed.

**Validating the criterion** (`scripts/validate_audit.py`, `reports/audit/criterion_validation.json`):
(1) among Kaggle images linked to Figshare, zero `primary` edges join two different patients;
(2) a finer check — NCC of high-pass-filtered 128×128 images — gives ≈0.03 for random pairs,
≈0.74 for adjacent slices of the same patient and ≈0.96 (median) for the Kaggle no-tumour pairs
the criterion flags, i.e. those are the same slice with altered windowing/contrast, not merely
similar anatomy. (An initial visual impression that some flagged no-tumour pairs were different
scans was checked at full resolution and found to be wrong; this is recorded because it is exactly
the kind of judgement that must be verified, not assumed.)

**Provenance linkage**: each Kaggle image is matched to its best Figshare slice (NCC ≥ 0.95 under
8 transforms) and inherits that slice's patient ID. Kaggle labels are compared with Figshare labels.
A match is an *image* link (this Kaggle file is a copy, or near-copy, of that Figshare slice); it does
not recover anyone's identity, and an unmatched image may still come from a Figshare patient.

**Groups**: `dup_group` = connected components of exact + `primary` edges; `leak_group` =
`dup_group` further merged by (recovered) patient ID. Kaggle images with no Figshare match have no
recoverable patient: they are de-duplicated but **not** patient-grouped.

## 4. Evaluation protocols (`mritrust split`)

| code | data | split rule | purpose |
|---|---|---|---|
| K-A | Kaggle v2 | official Training/Testing; val = random 1/5 of Training | reproduce the conventional number |
| K-B | Kaggle v2 | regrouped; duplicate groups never cross partitions | remove duplicate leakage |
| K-C | Kaggle v2 | regrouped by `leak_group` (duplicates + inherited patient IDs) | remove duplicate + *partial* patient leakage (only ≈67 % of images have an inherited ID) |
| F-R | Figshare | random image-level split | leaky baseline on clean data |
| F-P | Figshare | patient-grouped | **the defensible protocol** |
| F-X | non-Figshare Kaggle tumour images | test only, one image per duplicate group; model trained on F-P | source-shift stress test (not independent clinical testing) |

Group-aware splits use scikit-learn `StratifiedGroupKFold`: fold 0 of a 5-fold split is the test set
(≈20 %), fold 0 of a 5-fold split of the rest is validation (≈16 %). Seeds 0, 1, 2 give three different
splits *and* three different initialisations. `tests/test_splits.py` asserts that no duplicate group
or inherited patient ID crosses partitions in the saved K-B/K-C/F-P split files, and
`tests/test_release_safety.py` checks F-P patient disjointness directly from the manifest's patient IDs.

**The committed split files are the experiment.** `StratifiedGroupKFold` output depends on the
scikit-learn/NumPy versions, so `mritrust split` refuses to overwrite existing files,
`data/manifests/splits/SHA256SUMS` pins them, `mritrust train` refuses a split whose checksum differs
(and records the checksum in `metrics.json`), and `mritrust verify` checks that every run evaluated
exactly the committed partitions.

**F-X caveats**: different source and preprocessing (smaller, cropped images), labels from the Kaggle
compilation that we could not verify independently, and a skewed class mix (303 meningioma / 64
glioma / 27 pituitary). It is a cross-source stress test, not a clinical external validation.

## 5. Shortcut baselines (`mritrust shortcuts`)

Fixed, untuned classifiers that never see anatomy in any meaningful sense:
`metadata` (width, height, aspect, squareness, colour mode, colour content, file size) and
`intensity` (global grayscale statistics, border-frame statistics) with gradient boosting; `thumb8`
(the image shrunk to 8×8) with logistic regression. Trained on each protocol's training split,
evaluated on its test split. Also: tumour-vs-no-tumour from metadata on K-A.

## 6. Models and training (`mritrust train`)

| model | what it tests |
|---|---|
| `smallcnn` (≈1.2 M params, from scratch) | how far a small CNN gets without ImageNet features |
| `resnet18_frozen` | linear probe on ImageNet features; backbone frozen **and kept in eval mode** so BatchNorm running statistics are never updated (`FrozenBackbone.train` override, unit-tested) |
| `resnet18_ft` | standard fine-tuning baseline (model used by the app) |
| `efficientnet_b0_ft` | a second, more parameter-efficient ImageNet architecture |

No transformers, ensembles or exotic layers: the research question is about evaluation, and simple
baselines make protocol effects easier to attribute.

Input: grayscale → 256 px cache → 224 px, replicated to 3 channels, ImageNet normalisation.
Augmentation (train only): random resized crop (scale 0.8–1), horizontal flip, ±10° rotation,
±5 % translation, mild brightness/contrast jitter. AdamW (lr 3e-4 fine-tuning, 1e-3 heads / from
scratch, weight decay 1e-4), cosine schedule, batch 32, ≤20 epochs, early stopping on **validation
macro-F1** (patience 5), inverse-frequency class weights computed on the training split.
`last.pt` (model, optimiser, scheduler, all RNG states) is saved every epoch for resumable Colab
sessions.

**Leakage controls in training**: preprocessing has no fitted statistics (ImageNet constants), so
nothing is estimated on validation/test data; augmentation is applied only to training images;
hyper-parameters were fixed before any test evaluation and not tuned afterwards; the test split is
evaluated once, with the validation-selected checkpoint.

## 7. Metrics

Accuracy, macro precision/recall/F1, per-class precision/recall/F1, confusion matrix, one-vs-rest
ROC-AUC and average precision, ROC and PR curves, expected calibration error (15 equal-width bins,
top-label), Brier score, reliability tables. **95 % confidence intervals use a cluster bootstrap**
(1,000 resamples of whole patients for Figshare, of whole leak groups for Kaggle) because slices of
one patient are not independent; `tests/test_metrics.py` shows the image-level bootstrap is
markedly too narrow in that situation. Error breakdowns: by class, by source (Figshare-derived vs
not), and — for Kaggle models — by whether a test image duplicates, or shares a patient with, a
training image.

**Unit of analysis.** Slices of one patient are correlated, so slice-level numbers overstate the
information in a test set. For Figshare protocols, `mritrust report` also scores each test **patient**
once, by the mean of its slice probabilities (every Figshare patient has one tumour type; the rule was
fixed before computing it and no alternative was tried), with a patient bootstrap CI. Class-wise
one-vs-rest sensitivity, specificity, PPV, NPV, ROC-AUC and average precision (PR-AUC) are reported for
seed-0 runs with cluster-bootstrap CIs. Subgroup analysis beyond tumour class and image source is not
possible: the data carry no demographic or acquisition metadata.

## 8. Explainability (`mritrust gradcam`)

Grad-CAM on the last convolutional stage, for the predicted class, computed after model selection
on F-P test patients. Agreement with expert masks: share of heatmap energy inside the mask,
enrichment over mask area (1 = uniform heatmap), pointing game (peak within the mask dilated by
8 px), IoU of the ≥0.5 region. A centre-Gaussian heatmap is scored the same way as a baseline,
since tumours in this dataset are often near the image centre. See LIMITATIONS.md for what these
numbers can and cannot show.

What each number means, exactly:

| metric | definition | reads as | does **not** show |
|---|---|---|---|
| energy in mask | Σ(cam·mask) / Σ(cam) | share of the normalised heatmap mass on expert-outlined tumour pixels | that the model "looks at" or understands the tumour |
| enrichment | energy in mask / mask area | 1 = no more mass on the tumour than a flat map; masks cover ~2 % of the image, so small energies can still be enriched | correctness of the prediction |
| pointing game | 1 if the heatmap maximum lies in the mask dilated by 8 px | how often the single hottest pixel is on/near the tumour | anything about the rest of the map |
| IoU@0.5 | IoU of {cam ≥ 0.5} with the mask | overlap of the hot region with the tumour; penalises Grad-CAM's coarse 7×7 blobs heavily | segmentation ability |

**Sanity checks** (`mritrust sanity`, Adebayo et al. 2018), on F-P seed-0 *validation* images so the
test set is not reused: (1) *cascading* parameter randomisation — re-initialise stages from the
classifier head towards the input, one more each step — and *independent* randomisation of one stage
at a time, comparing each map with the trained model's (Spearman rank correlation, SSIM) for the class
the trained model predicted; (2) *label randomisation* — a ResNet-18 fine-tuned on the F-P seed-0
training images with permuted labels until it fits them (≥ 95 % training accuracy, no augmentation) —
comparing its maps and mask agreement with the real model's. Maps that survive randomisation unchanged
would be explaining the architecture or the image, not the trained model. Grad-CAM was never used to
choose a model.

## 9. BD-X: candidate independent-source data (BDNeuro-MRI v9)

Protocol fixed and committed before download ([EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md)): sha256-pinned
archive, images read in memory, independence audit with the `primary` criterion against all Figshare
and Kaggle images, exclusion of matching images, evaluation of the four F-P seed-0 checkpoints once,
clusters = within-release duplicate groups. The audit found the release largely duplicates Kaggle v2 /
Figshare, so BD-X was withdrawn as an external test and the residual analysis is descriptive only.

## 10. Deployed policy and patient-level analysis (`mritrust patient-eval`)

Reads only saved outputs of the deployed run (`predictions_test.csv`, `predictions_F-X.csv`,
`reliability_scores.npz`), the manifest, the checksum-verified F-P seed-0 split and
`data/manifests/images.csv` (uid → pseudonymous patient id); every input is recorded with its SHA-256.
`reliability_scores.npz` has no uids, so saved probabilities are re-ordered to its row order by uid and the
calibrated confidence reconstructed from them (softmax(log p / T)) must match the stored score to 1e-3
(observed 3.3e-6); the decision shares must equal those in `reports/reliability/reliability.json` exactly.
Reported: meningioma→glioma error concentration by patient (counts only, no identifiers); coverage,
accuracy when shown and rejection counts under confidence-only, OOD-only and combined rules, overall and
per class, for F-P test, F-X and Kaggle no-tumour; patient-clustered bootstrap intervals on F-P test only
(2,000 resamples, seed 0); patient-level accuracy with the pre-registered mean-probability rule. Nothing is
refitted. The protocol for a future independent cohort is in
[INDEPENDENT_EVALUATION_PROTOCOL.md](INDEPENDENT_EVALUATION_PROTOCOL.md).

## 11. Reproducibility

Pinned dependency versions (`requirements.txt`), configuration in `configs/default.yaml`,
committed manifests (hashes, labels, groups, split files), seeds recorded per run, per-run
`config.json`, `history.csv`, `metrics.json` and prediction CSVs; `mritrust report` regenerates
every table and figure from those files. The app's predictions are tested to reproduce the
evaluation pipeline's saved probabilities on real test images (`tests/test_api.py`), and
`scripts/check_inference_parity.py` compares the app's prediction path with the saved scores and
decisions on all 614 F-P test slices. New runs also
record Python/PyTorch/NumPy/scikit-learn versions, platform, git commit and the split file's sha256.
GitHub Actions runs `mritrust verify` and the test suite on Ubuntu and macOS (Python 3.12, pinned
CPU PyTorch) without downloading any data.

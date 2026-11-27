# BD-X: independent-source stress test on BDNeuro-MRI (pre-specified protocol)

Status: **protocol fixed 2026-11-27, before the data were downloaded or any model was run on it.**
This file was committed before evaluation; the git history shows the order. Results are reported
separately in [EXPERIMENTS.md](EXPERIMENTS.md#bd-x) and `reports/external/bdneuro/`, never pooled
with Figshare or Kaggle numbers.

## What this test is, and what it is not

BD-X asks one narrow question: *how does a tumour-type classifier trained on the Figshare
patient-grouped split (F-P) behave on curated brain-MRI images from a different hospital,
country and preprocessing pipeline?*

It is **not** a patient-level external test and **not** a clinical validation:

- The release has **no patient identifiers and no patient count** ("no original filenames or patient
  identifiers retained"). Several images may come from one patient. Confidence intervals can only be
  clustered on duplicate groups found by our own audit, so they are probably too narrow.
- The **reference standard is not documented** (no statement of histopathology, radiologist reading,
  number or qualification of annotators). Labels are taken as released.
- Scanner, field strength, acquisition period, slice selection and preprocessing are **not stated**.
- It shares the slice-level, tumour-preselected design of the training data, so it says nothing
  about detecting tumours or reading full examinations.

## Dataset facts (verified 2026-11-27 from the Mendeley Data record and its public API)

| field | value |
|---|---|
| Record | BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification |
| Version / DOI | version 9, published 2026-10-12, [10.17632/zwr4ntf94j.9](https://doi.org/10.17632/zwr4ntf94j.9) |
| Licence | CC BY 4.0 (dataset licence field of the record) |
| Contributors | Hira M.I.K. et al., National Institute of Textile Engineering and Research (Bangladesh) |
| Stated source | "Epic & CSCR Hospital, Bangladesh"; T1-weighted contrast-enhanced |
| Classes (release) | glioma 2,191, meningioma 1,478, pituitary 1,485, no tumour 787 (5,941 images; 70/15/15 image-level split) |
| File | `Brain_Tumor_MRI_Dataset_Final.zip`, 112,284,346 bytes, sha256 `0d8fdb6a88b2c65019c11abfd20e0693ffb7b2296955598202303840b9be0c24` |
| Disk needed | ~0.11 GB zip + ~0.4 GB cache; images are read from the zip, not extracted |
| Paper | Hira et al. (2026), SSRN 7370011 (not peer-reviewed at the time of checking) |

Redistribution: CC BY 4.0 permits it, but this repository **does not redistribute the images**; it
commits only hashes, labels and derived statistics, plus attribution.

## Pre-specified analysis

1. **Integrity**: verify the zip's sha256 against the value above; read members in memory; refuse
   absolute paths, `..`, and non-image members; record every image's SHA-256, decoded-pixel MD5, size
   and mode.
2. **Independence audit** with the project's `primary` near-duplicate criterion (pHash Hamming ≤ 8 and
   NCC(64×64) ≥ 0.95, best of 8 rotations/flips) against all 3,064 Figshare slices and all 7,200 Kaggle v2
   images, and within BDNeuro-MRI. Report the counts. **Any BDNeuro image that near-duplicates a
   Figshare or Kaggle image is excluded** from BD-X (it would not be independent of the training source).
   Within-release duplicate groups define the clusters for the bootstrap.
3. **Test set**: all remaining glioma, meningioma and pituitary images from all three release
   partitions (the models never trained on any of them). No-tumour images are not part of the
   classification test (the models have no such class).
4. **Models**: the four F-P seed-0 checkpoints (`smallcnn`, `resnet18_frozen`, `resnet18_ft`,
   `efficientnet_b0_ft`) exactly as trained; no fine-tuning, recalibration, threshold change or
   preprocessing change. `F-P__resnet18_ft__s0` (the app model, chosen before any test result existed)
   is the **primary** model; the other three are secondary.
5. **Metrics**: accuracy, macro-F1, per-class sensitivity and specificity, one-vs-rest ROC-AUC and
   average precision (PR-AUC), ECE, Brier, confusion matrix, 95 % percentile bootstrap CIs (1,000
   resamples of within-BDNeuro duplicate groups). Reported per release partition as a consistency
   check, and overall.
6. **No-tumour images** (descriptive only): distribution of predicted tumour type and of the top-class
   score. This documents a known failure mode (the model names a tumour for every input); it is not a
   detection result.
7. **One evaluation.** The command writes its outputs once and refuses to overwrite them. No model is
   chosen, tuned or retrained on the basis of BD-X.

## Audit outcome and protocol deviation (recorded 2026-11-27, after step 2, before step 3)

The pre-specified independence audit (`mritrust bdx audit`, `reports/external/bdneuro/audit_summary.json`)
found that BDNeuro-MRI v9 is **not independent of the training source**:

- **5,208 of 5,941 images (87.7 %)** are exact or near-duplicates (project `primary` criterion) of images
  in Kaggle Brain Tumor MRI v2 or the Figshare dataset; **3,322 are pixel-identical** to Kaggle v2 images.
  4,216 match a Figshare slice directly or through Kaggle.
- The matches are corroborated by labels: 5,204 of the 5,208 matched images carry the same class as the
  matched reference image (the 4 exceptions are labelled pituitary but match Figshare meningioma slices).
- Of the 733 unmatched images, 200 have a thumbnail NCC ≥ 0.90 with some Figshare slice, so many of them
  may be other slices of Figshare patients; their origin cannot be established.
- Within the release, 3,738 images fall in 1,430 near-duplicate groups; 796 groups span the release's
  train/val/test partitions, so the release's own split is not leakage-free at our criterion.
- The archive's README leaves the licence and source attribution as unfilled placeholders
  ("License: [FILL IN — e.g. CC BY-NC 4.0]"); the Mendeley record's licence field says CC BY 4.0.

These are image-matching results. They do not establish *how* the release was assembled, and the
dataset authors may have an explanation; they have not been contacted by this project.

**Deviation.** The premise of BD-X — data from a distinct hospital — does not hold, so BD-X is
**withdrawn as an independent-source or external test**. Steps 3–6 are still run exactly as
pre-specified on the 733 unmatched images, once, and reported only as a *descriptive analysis of
images of unverified provenance*. No claim of external or cross-site performance is made from it.

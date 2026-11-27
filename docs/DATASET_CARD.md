# Dataset card: data as used by MRITrust

This card describes the data this project uses. **The repository does not redistribute any raw image.**
It commits derived artefacts only: manifests with hashes, labels and audit flags, split files, reports and
a small number of figures (see [Derived artefacts](#derived-artefacts-committed-to-this-repository)).

Companion documents: [MODEL_CARD.md](MODEL_CARD.md), [DATASET_DECISION.md](DATASET_DECISION.md),
[EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md), [LIMITATIONS.md](LIMITATIONS.md),
[LIMITATION_REGISTER.md](LIMITATION_REGISTER.md).

## Overview

| Dataset | Role in this project | Images redistributed here |
|---|---|---|
| Figshare brain tumour dataset (Cheng et al.) | Primary: protocol F-P (patient-grouped). Leaky comparison: F-R | No |
| Kaggle Brain Tumor MRI Dataset v2 | Leakage reproduction (K-A, K-B, K-C; four-class). Source-shift stress test F-X (394 non-Figshare tumour images) | No |
| BDNeuro-MRI v9 | Audited. Withdrawn as an external test. Residual images described only | No |

---

## 1. Figshare brain tumour dataset (Cheng et al.)

- **Source:** figshare article 1512427, <https://figshare.com/articles/dataset/brain_tumor_dataset/1512427>.
  DOI 10.6084/m9.figshare.1512427.v8. Associated papers: Cheng et al., PLoS ONE 2015 and 2016.
- **Version:** v8 (from the DOI).
- **Licence:** CC BY 4.0 (figshare API). Attribution is given in this card and in the README.
- **Redistribution in this repository:** no images. Committed figures show Figshare slices (see below).
- **Access:** public, no login. Four zip parts, `cvind.mat` and the README, about 879 MB in total. Each archive's
  MD5 was verified against the figshare API.
- **Size and classes:** 3,064 T1-weighted contrast-enhanced 2-D slices from 233 patients.
  Glioma 1,426, meningioma 708, pituitary 930 slices. Expert tumour masks are included (`tumorMask`, `tumorBorder`).
  Slices are 512 × 512 pixels, except 15 slices at 256 × 256.
- **Patient identifiers:** real (`cjdata.PID`). Each patient has exactly one label. The authors' `cvind.mat` folds
  are patient-wise: 0 of 233 patients span more than one fold (checked by this project).
- **Acquisition:** two hospitals in China (Nanfang Hospital and General Hospital, Tianjin Medical University),
  scanned 2005 to 2010. T1-weighted contrast-enhanced only. Two-dimensional slices, selected to contain tumour.
  No age, sex, scanner or protocol metadata.
- **Reference standard:** not documented in the sources this project used. Labels are used as released. They have
  not been checked against an independent review.
- **Known issues:**
  - 0 exact duplicate images. 116 near-duplicate groups (341 images), none spanning two patients.
  - Random image-level splits place slices of the same patient in both training and test. In F-R (seed 0), 189
    patient IDs appear in both partitions. This is why F-R is labelled leaky.
  - Labels are unverified. Figshare is the only candidate in the dataset review with three-class slices and patient IDs.
- **How it is used:**
  - F-P, the primary protocol (seed 0: 1,958 training, 492 validation, 614 test slices; seeds 0 to 2).
  - F-R, the leaky comparison (613 test slices).
  - Reference set for linking Kaggle images to Figshare slices, and for the Figshare-derived subsets of Kaggle.
  - Expert masks for the Grad-CAM comparison on F-P test slices.

---

## 2. Kaggle Brain Tumor MRI Dataset v2

- **Source:** Masoud Nickparvar, Kaggle dataset `masoudnickparvar/brain-tumor-mri-dataset`,
  <https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset>. Dataset DOI 10.34740/KAGGLE/DSV/2645886,
  as given in the associated paper. The Kaggle version is pinned in `configs/default.yaml`.
- **Licence:** CC BY 4.0, as listed on Kaggle (API, last updated 2026-02-13). The project's view is that this label
  cannot grant rights that the owners of the component datasets did not give. See the components table below.
- **Redistribution in this repository:** no images. No non-Figshare Kaggle image appears in any committed figure.
- **Access:** anonymous download through `kagglehub`. About 165 MB zip.
- **Size and classes:** 7,200 JPG images, 1,800 per class (glioma, meningioma, notumor, pituitary). The official
  folders have 1,400 per class for training and 400 per class for testing.
- **Patient identifiers:** none in the Kaggle metadata. Each image was linked to its most similar Figshare slice
  (NCC at least 0.95, best of eight transforms). A linked image inherits that slice's patient ID.
  - 4,839 of 7,200 images (67 %) are linked. 609 links are ambiguous (more than one candidate above threshold);
    the best match is used.
  - 2,361 images are unlinked. All 1,800 notumor images are unlinked. Unlinked test images: glioma 76,
    meningioma 210, notumor 400.
  - A link establishes an image copy or near-copy. It does not establish a person's identity.
- **Acquisition:** not stated in the metadata. Image-format differences are shortcuts. Of the notumor images,
  98.9 % are not 512 × 512, compared with 4.2 % to 13.9 % of tumour images. Metadata alone (size, aspect ratio,
  colour mode, file size) separates tumour from no-tumour at 0.933 accuracy on the official test split (three-seed mean;
  majority class 0.75).
- **Reference standard:** not stated in the metadata. Masks are not stated.
- **Known issues:**
  - Duplicates in the official test folder. Under the project's primary criterion, 1,138 of 1,600 test images
    (71.1 %) share a duplicate group with a training image. 114 (7.1 %) are exact duplicates of a training image.
    Including patient overlap, 1,420 of 1,600 (88.75 %) share a group or a patient with training.
    The cited paper reports 1,269 of 1,600 with a similar criterion. The difference has not been reconciled.
  - Patient overlap in the official split: 209 patient IDs appear in both training and test (K-A, seed 0).
  - Label conflicts: 13 Kaggle images labelled pituitary are copies of Figshare meningioma slices. Under the
    primary criterion, 8 duplicate groups contain conflicting labels.
  - Labels of non-Figshare images cannot be verified.
  - The Kaggle description says overlap between training and test was eliminated. The project's audit contradicts this.
  - Calibration of the criterion: among 2,399 primary-criterion edges between linked Kaggle images, 0 join two
    different recovered patients. The NCC ranges for true copies and adjacent slices of the same patient overlap,
    so some counted duplicates may be adjacent slices rather than copies.
- **How it is used:**
  - **K-A:** official folders, four-class task, leaky reproduction.
  - **K-B:** regrouped so that duplicate groups do not cross partitions. Balanced test set, 360 per class, 1,440 images.
  - **K-C:** regrouped by duplicate group and inherited patient ID. **Only partially patient-grouped**, because
    2,361 images have no patient ID.
  - **F-X:** the 394 non-Figshare tumour images (64 glioma, 303 meningioma, 27 pituitary), one per duplicate group.
    Test only, using the F-P models. This is a **source-shift stress test**, not an external validation.
  - Shortcut baselines and the linkage audit.

### 2a. Components of Kaggle v2

Licences as listed on Kaggle, checked by this project on 2026-11-27 through the Kaggle API.

| Component | Identifier | Licence as listed | Role in Kaggle v2 | Project notes |
|---|---|---|---|---|
| Figshare (Cheng et al.) | Section 1 | CC BY 4.0 | Tumour images | Same as section 1 |
| SARTAJ | `sartajbhuvaji/brain-tumor-classification-mri`, v3 | "MIT" | Tumour images | Not verified. The cited paper reports 76 test gliomas that are pixel copies of SARTAJ glioma images. This project's audit finds 76 unlinked test gliomas and 0 unlinked training gliomas, matching that count. The Kaggle description says the SARTAJ glioma images were replaced with Figshare gliomas; this is unchecked |
| Br35H | `ahmedhamada0/brain-tumor-detection`, v12 | "Data files © Original Authors". No open licence is stated | Notumor images, per the Kaggle description. Some tumour images | Not verified. No non-Figshare Kaggle image is redistributed or rendered |

---

## 3. BDNeuro-MRI v9

- **Source:** Hira M.I.K. et al., Mendeley Data, DOI 10.17632/zwr4ntf94j.9, <https://doi.org/10.17632/zwr4ntf94j.9>.
  Version 9, published 2026-10-12 according to the record. Associated paper: Hira et al. (2026), SSRN 7370011,
  not peer-reviewed when checked. The record states the source as "Epic & CSCR Hospital, Bangladesh". This project has not verified it.
- **Licence:** CC BY 4.0 according to the Mendeley record. The archive's own README leaves the licence as a placeholder
  ("[FILL IN]").
- **Archive:** `Brain_Tumor_MRI_Dataset_Final.zip`, 112,284,346 bytes, SHA-256
  `0d8fdb6a88b2c65019c11abfd20e0693ffb7b2296955598202303840b9be0c24`.
- **Redistribution in this repository:** no images. CC BY 4.0 would permit it, but the project chose not to redistribute.
  Only hashes, labels and audit flags are committed.
- **Size and classes:** 5,941 images. Glioma 2,191, meningioma 1,478, pituitary 1,485, no tumour 787. The release
  uses a 70/15/15 image-level split.
- **Patient identifiers:** none. The record states that "no original filenames or patient identifiers" are retained.
- **Acquisition:** scanner, field strength, acquisition period, slice selection and preprocessing are not stated.
- **Reference standard:** not documented.
- **Known issues (audit, primary criterion, pre-specified protocol):**
  - 5,208 of 5,941 images (87.7 %) are exact or near-duplicates of Kaggle v2 or Figshare images. 3,322 are
    pixel-identical to Kaggle v2 images. 4,216 match a Figshare slice directly or through Kaggle.
  - Labels agree for 5,204 of the 5,208 matched images. The four exceptions are labelled pituitary but match Figshare meningioma slices.
  - Of the 733 unmatched images, 200 have a thumbnail NCC of at least 0.90 with some Figshare slice. Their origin
    cannot be established.
  - Within the release, 3,738 images fall into 1,430 duplicate groups. 796 of these groups span the release's own
    train, validation and test partitions. 6 groups have conflicting labels.
- **How it is used:**
  - Audit, as pre-specified.
  - The 632 unmatched tumour images were evaluated once with the four F-P seed-0 models. They form 616
    duplicate-group clusters. This is **descriptive only**; BD-X was withdrawn as an external test
    ([EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md)).
  - The 101 unmatched no-tumour images are described (predicted class and top score) as a known failure mode.

---

## Derived artefacts committed to this repository

- **`data/manifests/images.csv`:** one row per image of Figshare and Kaggle v2 (10,264 images). Columns include the
  unique ID, dataset, source split, label, file paths, dimensions, colour mode, intensity statistics, SHA-256 of
  the file, MD5 of the decoded grayscale pixels, mask area, and for Figshare the patient ID and `cvind` fold.
  Paths refer to local files that are not committed.
- **`data/manifests/audit_images.csv`:** per-image audit results. Provenance; the Figshare link (linked UID, linked
  patient ID, label, NCC, Hamming distance, number of candidates); and the duplicate and leak group IDs under
  each criterion (exact, primary, NCC-only, pHash-only, strict identity).
- **`data/manifests/audit_edges.csv.gz`:** the audit's edge list, compressed.
- **`data/manifests/splits/`:** 16 split files (K-A, K-B and K-C for seeds 0 to 2; F-R and F-P for seeds 0 to 2; F-X for
  seed 0), `SHA256SUMS` pinning all of them, and `splits_summary.json` with the class counts and cross-partition overlaps.
- **`data/manifests/external/bdneuro_v9_images.csv`:** per-image SHA-256, pixel MD5, labels, audit flags and the matched
  reference image and label. No images.
- **`reports/audit/`:** `AUDIT_REPORT.md`, `audit_summary.json`, `criterion_validation.json` and
  `near_duplicate_examples.png` (Figshare slices and Kaggle files that are copies of them).
- **`reports/shortcuts/`:** shortcut baseline summaries and per-run results.
- **`reports/gradcam/`:** per-image and summary Grad-CAM mask statistics, and example figures for the four F-P seed-0 models.
  The figures show Figshare slices.
- **`reports/external/bdneuro/`:** `audit_summary.json`, `bdx_results.json`, `bdx_predictions.csv.gz` (per-image predictions),
  and `posthoc_similarity_breakdown.json`.
- **`reports/results/`:** `RESULTS.md`, `summary.json`, `confusion_resnet18_ft_seed0.png` and `protocol_comparison.png`.
  These are plots of metrics.

Figures: the README states that committed figures show only Figshare slices and Kaggle files that are copies of
them. [DATASET_DECISION.md](DATASET_DECISION.md) section 6 states that no Br35H-derived non-Figshare image is rendered.

## Not committed

- **Raw images and archives:** `data/raw/` (Figshare archives, Kaggle download, BDNeuro-MRI zip).
- **Intermediate and cached data:** `data/interim/` (PNG conversions, masks, fingerprints) and `data/cache/`
  (256 px memory-mapped arrays). Both are git-ignored.
- **Model checkpoints:** `*.pt` files, about 45 MB each.
- **Run archive:** `runs/` (per-run configuration, training history, metrics and prediction files). Git-ignored. Per-run
  metrics are summarised into `reports/`.

## Gaps

- **No tumour-negative full examinations.** The Figshare data have no no-tumour class. The Kaggle notumour images are
  unlinked to patients and are 2-D slices, not full examinations. The candidates checked (UCSF-PDGM, BraTS 2023
  pre-operative meningioma, IXI, REMBRANDT and the TCIA pituitary search) do not together give tumour-positive and
  tumour-negative examinations under one reference standard ([DATASET_DECISION.md](DATASET_DECISION.md) section 8).
  BRISC 2025 was not used, because it has no patient IDs and its source datasets are not named.
- **No external patient-level cohort.** F-X uses unverified non-Figshare Kaggle images with no patient IDs.
  BD-X is withdrawn because of duplication. Neither is an independent patient-level test.
- **No demographics, scanner or acquisition metadata** for any dataset used in patient-level analysis. Subgroup
  analysis is not possible.
- **No documented reference standard** for Figshare, Kaggle v2 or BDNeuro-MRI, and no independent label review.
- **Kaggle patient grouping is partial.** 2,361 images have no patient ID, and K-C is only partially patient-grouped.
- **Unresolved label conflicts:** 13 Kaggle pituitary images that copy Figshare meningioma slices. The cited paper
  reports 28 candidate label errors that have not been compared with this project's list.

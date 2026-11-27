# Dataset decision: MRITrust

Status as of 2026-11-25; updated 2026-11-27 (BDNeuro-MRI audit, full-examination candidates, component licences). This document records which brain-MRI datasets MRITrust uses, and why. Facts come from `docs/RESEARCH_NOTES.md`, `reports/audit/`, `data/manifests/splits/splits_summary.json`, and the protocol definitions in `src/mritrust/data/split.py`. Where a claim comes from the literature rather than our own run, it is marked as such.

## 1. Decision

- **Primary experiment.** The Figshare brain tumour dataset by Cheng et al. (article 1512427), 3 classes (meningioma, glioma, pituitary), evaluated with patient-grouped splits (protocol F-P). The image-level random split (F-R) is kept only as a leaky comparison. Figshare is the only candidate we found that has 3-class 2D slices with patient IDs and masks.
- **Leakage audit and reproduction.** Kaggle Brain Tumor MRI Dataset v2 (`masoudnickparvar/brain-tumor-mri-dataset`), 4 classes. We use the official split (K-A) and two regrouped, duplicate-aware splits (K-B, K-C). This reproduces the leakage reported by the cited paper and measures it on our own pipeline. K-C is only partially patient-grouped (section 7).
- **Cross-source test.** The 394 non-Figshare Kaggle tumour images (F-X), one per duplicate group. This is caveated: its source and label accuracy are not independently verified.
- **Not used: BRISC 2025.** Reasons: (a) it has no patient IDs, so patient-level splitting is impossible; (b) the source datasets it was compiled from are not named in the pages we read, so independence from Figshare and Kaggle is unknown; (c) the third-party claim that 40% of its test images have a copy in train is not reproduced by us. It is a candidate for future work, to be re-examined once its sources are documented.
- **Novelty.** The leakage findings in this project were established by the cited paper (PMC13761405) and the public repository leon2378/brain-tumor-detection. Our contribution is an independent reproduction on our own pipeline, and a working platform (MRITrust) that builds the audits and splits reproducibly. We do not claim the leakage itself as new.

## 2. Candidate comparison

| Dataset | Size | Classes | Patient IDs | Masks | Licence | Programmatic download | Suitability |
|---|---|---|---|---|---|---|---|
| Figshare, Cheng et al. (article 1512427) | 3,064 T1-CE slices, 233 patients | meningioma 708, glioma 1,426, pituitary 930 (3 classes) | Yes (`cjdata.PID`) | Yes (`tumorMask`, `tumorBorder`) | CC BY 4.0 (API) | Yes, public, no login; 4 zip parts + `cvind.mat` + README, about 879 MB in total, MD5s verified | **Primary.** Only candidate with 3-class slices and patient IDs |
| Kaggle v2, masoudnickparvar | 7,200 JPGs (1,400/class train, 400/class test) | glioma, meningioma, pituitary, notumor (4 classes) | None in metadata. Our audit links 4,839 of 7,200 images (67%) to Figshare patients; the other 2,361 have none | Not stated in the metadata we read | CC BY 4.0 (API, last updated 2026-02-13) | Yes, via kagglehub, anonymous; about 165 MB zip | **Audit and reproduction** (4-class). Composite of Figshare, SARTAJ and Br35H |
| BRISC 2025 (arXiv:2506.14318) | 6,000 T1 contrast-enhanced slices (5,000 train, 1,000 test) | glioma, meningioma, pituitary, no tumor (4 classes) | None | Yes, pixel-wise | CC BY 4.0 | Yes, no login: Zenodo (about 260 MB), Figshare, Kaggle | **Not used.** No patient IDs; source datasets unnamed; duplicate claim unverified |
| BDNeuro-MRI v9 (Mendeley zwr4ntf94j, DOI 10.17632/zwr4ntf94j.9) | 5,941 images | glioma 2,191, meningioma 1,478, pituitary 1,485, no tumor 787 (4 classes) | None ("no ... patient identifiers retained") | None | CC BY 4.0 (record); the archive README leaves the licence as "[FILL IN]" | Yes: Mendeley public API, 112 MB zip, sha256 pinned | **Rejected as external data (2026-11-27).** Our audit: 5,208 images (87.7 %) duplicate Kaggle v2/Figshare images, 3,322 pixel-identical ([EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md)) |

## 3. What we verified, what we took from the literature, what is uncertain

### 3a. Verified by us (this project)

- All 6 Figshare file MD5s match the values in the public Figshare API. The Figshare files need no login.
- The `cvind.mat` 5-fold indices are patient-wise: 0 of 233 patients span more than one fold. (The README does not state this; we checked it.)
- Every Figshare patient has exactly one label.
- 15 Figshare slices are 256x256; the rest are 512x512.
- Figshare has 0 exact duplicate images, 116 near-duplicate groups (341 images), and 0 near-duplicate groups that span two patients.
- Kaggle v2 was downloaded anonymously via kagglehub: 7,200 JPGs, 1,400 per class in train and 400 per class in test.
- The audit covers 10,264 pooled images (Kaggle v2 plus Figshare) under five duplicate criteria, the Kaggle-to-Figshare provenance linkage, patient overlap across partitions, label mismatches, and acquisition metadata by class.
- Criterion calibration (`criterion_validation.json`): of 2,399 primary-criterion edges between linked Kaggle images, 0 join two different recovered patients.
- A visual check first suggested that some no-tumor "near-duplicates" were different scans. At full resolution they were the same slice with altered windowing or contrast. The NCC calibration supports this reading.
- All six protocols were generated by `split.py` with seeds 0, 1, 2 (F-X uses seed 0 only). Counts and cross-partition overlaps are in `splits_summary.json`.
- Licence and download facts for Kaggle v2, Figshare and BRISC 2025 were read from the APIs (see the RESEARCH_NOTES tags).

### 3b. Taken from the literature (cited paper and repository)

From the paper (PMC13761405), read in its first 100k characters:

- Under its revised audit, 1,269 of 1,600 official Kaggle test images (79%) share a duplicate group with train.
- Its Figshare mapping links 4,846 Kaggle tumour images to 3,038 Figshare slices covering all 233 patients. 915 of 917 Figshare-derived test images share a patient with train, and 209 of 233 patients appear in both partitions.
- Patient-grouped 5-fold CV lowers accuracy by 3.3 to 7.8 pp for frozen-feature heads and by 3.3 to 3.6 pp for fine-tuned models.
- Image size, aspect ratio and colour mode alone separate tumour from no-tumour at 91.8% (majority baseline 75%).
- 76 test gliomas (19% of test gliomas) are pixel copies of SARTAJ glioma images that match no Figshare slice.
- Cross-source accuracy is 36 to 39%, near chance. The paper reports 28 candidate label errors that were not radiologist-reviewed.
- Its revised audit precision was checked on 130 sampled pairs, with a lower bound of 97.2%.

From the repository leon2378/brain-tumor-detection (`docs/DATASET.md`, run 2026-09-22):

- 808 of 1,600 Kaggle test images have an exact or near copy in train (50.5%). The repo's criterion differs from the paper's (Hamming radius 10 versus 8, 32x32 Pearson versus 64x64 NCC, no dihedral invariance), so the number is not directly comparable.
- It removes 801 train slices that duplicate a test slice. It concedes that BRISC same-patient slices can still straddle train and test, because BRISC has no patient IDs.

From the Kaggle v2 description (read via the API):

- No-tumor images come from Br35H. Tumour images come from Figshare, SARTAJ and Br35H.
- SARTAJ glioma images were described as inconsistent and replaced with Figshare gliomas.
- The description states "removed duplicate images" and "eliminated overlap between training and testing". Our audit contradicts the second statement (section 4).

### 3c. Uncertain (not verified by us, or conflicting)

- **F-X source and label accuracy.** Not independently verified. The set is defined by non-linkage, so some residual Figshare copies could remain near the threshold.
- **The SARTAJ mislabel claim** comes from the Kaggle description and was not checked. It sits in tension with the paper's finding of 76 test gliomas that are SARTAJ copies. Our audit found 76 unlinked test gliomas and 0 unlinked train gliomas, which matches the paper's count.
- **BRISC 2025.** Source datasets unnamed, so overlap with Figshare or Kaggle is unknown. The README calls the test set balanced, but the repo's per-class test counts are 300, 306, 254 and 140. The Zenodo and Figshare copies of the same-size zip have different MD5s (reason not checked). The Mendeley copy has inconsistent metadata. The 40% leakage figure is a third-party claim.
- **BDNeuro-MRI.** Label reliability unreviewed. Programmatic download not verified. The version date listed (v9, 12 Oct 2026) looks unusual and was not checked. A benchmarking paper reportedly used it as an external test, but that claim is from a search snippet only.
- **Kaggle v2 component licences** (checked 2026-11-27 via the Kaggle API): Figshare CC BY 4.0; SARTAJ (`sartajbhuvaji/brain-tumor-classification-mri`, v3) "MIT"; Br35H (`ahmedhamada0/brain-tumor-detection`, v12) "Data files © Original Authors", i.e. no open licence is stated. The Kaggle v2 compilation is labelled CC BY 4.0, but that label cannot grant rights the Br35H authors did not give. This project therefore renders **no non-Figshare Kaggle image** in any committed figure.
- **Paper's repository licence.** None is stated in the excerpt we read. The paper promises a Zenodo archive. The Methods beyond the read excerpt were not read.
- **Method-dependent counts.** Our primary-criterion count (1,138 of 1,600) differs from the paper's (1,269 of 1,600), and our Figshare-derived test count is 914 against the paper's 917. We have not reconciled these differences.
- **Kaggle masks.** Not stated in the metadata we read.

## 4. Audit findings

All numbers below are from `reports/audit/audit_summary.json` unless stated otherwise.

### 4.1 Official Kaggle split: test images sharing a duplicate group with train (1,600 test images)

| Criterion | Test images with a train match | Fraction | glioma | meningioma | notumor | pituitary | Groups with conflicting labels |
|---|---|---|---|---|---|---|---|
| exact (MD5 of decoded pixels) | 114 | 7.1% | 5 | 100 | 9 | 0 | 0 |
| primary (pHash Hamming <= 8 AND NCC >= 0.95, dihedral) | 1,138 | 71.1% | 132 | 285 | 400 | 321 | 8 |
| ncc_only | 1,145 | 71.6% | 132 | 285 | 400 | 328 | 10 |
| phash_only | 1,495 | 93.4% | 324 | 381 | 400 | 390 | 8 |
| strict_identity (identity transform only) | 575 | 35.9% | 30 | 115 | 373 | 57 | 2 |

Per-class counts are out of 400. Only the primary criterion was calibrated (section 4.6), so the other rows should be read as sensitivity checks, not validated measures.

Combining duplicate group OR shared patient, 1,420 of 1,600 test images (88.75%) share a group or a patient with train. Per class: glioma 326, meningioma 296, notumor 400, pituitary 398 (each out of 400).

### 4.2 Provenance linkage (Kaggle to Figshare)

- 4,839 Kaggle images link to a Figshare slice (3,038 distinct slices, all 233 patients). 2,361 are unlinked. Every link also passes the pHash check.
- 609 links are ambiguous (more than one Figshare candidate above threshold).
- By split and class, the linked images are: train glioma 1,400, meningioma 1,181, pituitary 1,344; test glioma 324, meningioma 190, pituitary 400.
- No no-tumor image links to Figshare. All 1,800 no-tumor images are unlinked, so no-tumor images can never be grouped by patient.
- Unlinked test images are: glioma 76, meningioma 210, notumor 400. Unlinked train images are: glioma 0, meningioma 219, pituitary 56, notumor 1,400.

### 4.3 Patient overlap in the official split

- 914 Figshare-derived test images, of which 912 share a patient with train.
- Patients: 232 in train, 210 in test, 209 in both.

### 4.4 Label mismatches

- 13 Kaggle images labelled pituitary link to Figshare slices labelled meningioma. Either the Kaggle label or the link is wrong. This is not resolved.
- Under the primary criterion, 8 duplicate groups contain conflicting labels. Under the exact criterion there are 0.
- The paper reports 28 candidate label errors that were not radiologist-reviewed. We have not compared the two lists.

### 4.5 Figshare internal duplicates

- 0 exact duplicate images.
- 116 near-duplicate groups (341 images), none of which span two patients. A patient-grouped split therefore keeps each near-duplicate group on one side.

### 4.6 Criterion calibration (`criterion_validation.json`)

- 2,399 primary-criterion edges between linked Kaggle images. 0 join two different recovered patients.
- High-pass NCC (128 px) distributions:
  - Known Kaggle-to-Figshare copies (n = 300): median 0.999, 5th percentile 0.715, minimum 0.497.
  - Adjacent same-patient Figshare slices (n = 200): median 0.737, 95th percentile 0.834, maximum 0.862.
  - Random Figshare pairs (n = 200): median 0.031, maximum 0.312.
- The copy and same-patient distributions overlap between about 0.50 and 0.86. A single NCC cut therefore cannot cleanly separate "same scan" from "adjacent slice of the same patient". Some counted duplicates may be adjacent slices rather than copies (section 7).

### 4.7 Acquisition metadata by class (fraction of images)

| Feature | glioma | meningioma | notumor | pituitary |
|---|---|---|---|---|
| 512 x 512 | 0.958 | 0.861 | 0.011 | 0.956 |
| Square | 0.964 | 0.882 | 0.322 | 0.981 |
| RGB file | 0.223 | 0.606 | 0.984 | 0.483 |

Derived from the 512x512 row: 98.9% of no-tumor images are not 512x512, against 4.2% to 13.9% of tumour images. The paper reports 99% versus 0 to 29%. The tumour range differs, and we have not reconciled it. Our metadata shows the shortcut is present. Our shortcut analysis (`reports/shortcuts/`) trains a gradient-boosting classifier on file metadata only and separates tumour from no-tumour at 93.3% accuracy on the official test split (mean of 3 seeds; majority-class baseline 75%), consistent with the paper's 91.8%.

## 5. Protocols

Split sizes are from `splits_summary.json`, seed 0. "Overlap" is the number of duplicate groups (dup) or recovered patient IDs (pid) present in both partitions of the pair named. Seeds 1 and 2 differ by a few images in F-R and F-P, and K-A's test set is fixed by the official folder.

| Protocol | Description | Train | Val | Test | dup train-test | dup train-val | dup val-test | pid train-test | pid train-val | pid val-test |
|---|---|---|---|---|---|---|---|---|---|---|
| K-A | Kaggle official split (leaky). Test = official Testing folder. Val = random 1/5 of Training | 4,480 | 1,120 | 1,600 | 619 | 497 | 216 | 209 | 204 | 186 |
| K-B | Kaggle regrouped, duplicate-aware (balanced: 360 per class in test) | 4,608 | 1,152 | 1,440 | 0 | 0 | 0 | 192 | 174 | 153 |
| K-C | Kaggle regrouped, duplicate + recovered-patient aware (partial patient coverage) | 4,608 | 1,152 | 1,440 | 0 | 0 | 0 | 0 | 0 | 0 |
| F-R | Figshare random image-level split (leaky) | 1,960 | 491 | 613 | 44 | 39 | 14 | 189 | 184 | 171 |
| F-P | Figshare patient-grouped split (primary) | 1,958 | 492 | 614 | 0 | 0 | 0 | 0 | 0 | 0 |
| F-X | Cross-source: non-Figshare Kaggle tumour images, one per duplicate group, model trained on F-P | n/a | n/a | 394 | n/a | n/a | n/a | n/a | n/a | n/a |

Notes on the table:

- K-C's zero patient overlap holds only for recovered patients. The 2,361 unlinked images cannot be patient-grouped, and no-tumor images are all unlinked (section 4.2).
- F-X class counts: glioma 64, meningioma 303, pituitary 27. It contains no no-tumor images.
- F-P uses our own `StratifiedGroupKFold` splits, not the `cvind.mat` folds (which we checked separately, section 3a).
- F-R's patient overlap (189 patient IDs in both train and test) is the Figshare leakage the primary experiment avoids.

## 6. Licensing and redistribution

- **Figshare (Cheng et al.):** CC BY 4.0 (API). Citation: Cheng, Jun (2017). "brain tumor dataset." figshare. DOI 10.6084/m9.figshare.1512427.v8.
- **Kaggle v2:** CC BY 4.0 (API, last updated 2026-02-13). Dataset DOI 10.34740/KAGGLE/DSV/2645886 as given in the paper. Attribution is required under CC BY 4.0. Component licences: Figshare CC BY 4.0, SARTAJ MIT, Br35H "© Original Authors" (section 3c). Committed figures show only Figshare slices and Kaggle files that are copies of them.
- **BDNeuro-MRI v9:** CC BY 4.0 per the Mendeley record. Not redistributed; only hashes, labels and audit flags are committed (`data/manifests/external/bdneuro_v9_images.csv`).
- **Model checkpoints are not committed** (`best.pt`, ~45 MB each). They are derived from CC BY 4.0 data and ImageNet-pretrained torchvision weights; they can be reproduced with the commands in the README.
- **Figures:** `reports/gradcam/` and `reports/audit/near_duplicate_examples.png` show Figshare slices (CC BY 4.0, attribution in the README). An earlier version of the audit figure, in the first commit's history, also showed Kaggle no-tumour (Br35H-derived) images; it was replaced on 2026-11-27.
- **Raw images are not committed to git.** The paper's repository also redistributes no images.
- **Manifests are committed:** hashes, labels, derived patient IDs, linkage tables, audit tables and split CSVs. These are derived data and do not contain the images.
- The paper's repository licence was not stated in the excerpt read. Do not reuse its code until the licence is confirmed.

## 7. Limitations of this decision

- **Figshare scope.** Three classes only, no no-tumor class, so the primary experiment cannot measure specificity. 233 patients from one pair of hospitals (Nanfang Hospital and General Hospital, Tianjin Medical University), scanned 2005 to 2010. T1 contrast-enhanced only. 2D slices only.
- **Figshare labels.** We verified that each patient has one label. We did not verify label accuracy against an independent review.
- **F-X is weak.** It is tumour-only (no no-tumor class), small (394 images), unbalanced (27 pituitary), and its source and labels are not verified. It cannot support strong external claims.
- **K-C is partial.** Only about 67% of Kaggle images have a recoverable patient. No no-tumor image has one. K-C's zero patient overlap is therefore narrower than its name suggests.
- **Threshold dependence.** The duplicate counts depend on thresholds and transforms. Our 1,138 differs from the paper's 1,269, and we have not reconciled the difference.
- **Calibration limit.** The NCC distributions for copies and same-patient adjacent slices overlap (section 4.6). Some counted duplicates may be adjacent slices of the same patient. This inflates duplicate counts but does not create cross-patient leakage. Our calibration found no cross-patient edges.
- **Preprocessing.** Figshare slices are 512x512 except 15 at 256x256. Image size, aspect ratio and colour mode alone are shortcuts (section 4.7). Standardisation is needed before training. The paper reports that standardisation does not remove the signal (a thumbnail still gives 69.7%), so the resizing choice should be checked explicitly.
- **Unverified composition.** Kaggle v2 is a composite of sources whose licences and labels we have not checked. The SARTAJ mislabel claim is unchecked.
- **No external independent source.** BRISC is excluded (no patient IDs, unnamed sources). BDNeuro-MRI was audited and is mostly copies of Kaggle v2/Figshare images. The only cross-source evidence is F-X, a source-shift stress test.

## 8. Tumour-negative, full-examination data (searched 2026-11-27)

Goal: a lawful, patient-level dataset of full examinations containing tumour-negative cases *and*
glioma/meningioma/pituitary cases with a common reference standard, ideally multi-site, to support a
separate tumour-detection task. Facts below are from the official pages.

| Candidate | What it is | Why it does not support the task |
|---|---|---|
| UCSF-PDGM v5 (TCIA, DOI 10.7937/tcia.bdgf-8v37, CC BY 4.0, 142 GB) | 495 patients, histopathologically proven diffuse glioma, one centre (2015–2021), 3D multi-sequence incl. post-contrast T1, skull-stripped NIfTI | Glioma only, single centre, no tumour-negative cases. Usable for a separate glioma-focused or segmentation-robustness study, **not** as an external test of the 3-class task |
| BraTS 2023 pre-operative meningioma (Data Descriptor DOI 10.1038/s41597-024-03350-9; data via Synapse) | 1,141 public multi-sequence exams, six US sites | Meningioma only; cases without visible tumour excluded; Synapse access terms apply |
| IXI (brain-development.org, CC BY-SA 3.0) | ~600 healthy subjects, three London hospitals; T1, T2, PD, MRA, DWI | Healthy only; post-contrast T1 not stated |
| REMBRANDT (TCIA, DOI 10.7937/K9/TCIA.2015.588OZUZB) | 130 glioma patients | Glioma only; images under NIH controlled access |
| TCIA pituitary collections | none found on the TCIA collection browser | — |

Pooling single-class collections (e.g. IXI healthy + BraTS-MEN + UCSF-PDGM) would make the label
predictable from the site, scanner and preprocessing, the very shortcut this project measures, so it was
not done. **Tumour detection on full examinations therefore remains unresolved**; it requires a governed,
multi-site clinical dataset (or an institutional collaboration with ethics approval) in which tumour-
positive and tumour-negative examinations come from the same sites and share a documented reference standard.
- **Reuse of the findings.** The leakage findings are the paper's and the repository's. Our reproduction is on one pipeline and one set of thresholds.

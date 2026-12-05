# Limitations

Read this before quoting any number from the project. Each limitation, its evidence, what was fixed
and what still needs new data or approval is tracked in [LIMITATION_REGISTER.md](LIMITATION_REGISTER.md).

## Scope in one paragraph
Every result here is for **tumour-type classification (glioma / meningioma / pituitary) of curated,
tumour-containing 2-D slices** from one public dataset (Figshare, 233 patients, two hospitals in China).
Nothing here measures tumour detection, whole-scan reading, diagnosis, triage or clinical usefulness,
and no result comes from an independent external cohort.

## Data
- **One primary dataset.** All patient-grouped results come from the Figshare collection: 233 patients,
  two hospitals in China, scans from 2005–2010, T1-weighted contrast-enhanced only. Results say
  nothing about other sequences, scanners, populations or years.
- **Curated 2-D slices, not scans.** The dataset authors selected slices that contain tumour. The task
  ("which of three tumour types is in this slice?") is far easier than clinical reading, and a
  model trained on it cannot detect whether a tumour is present.
- **No "no tumour" class in the primary model.** The app will always name a tumour type. On the 101
  unmatched no-tumour images of BDNeuro-MRI, every F-P model named a tumour type for all 101 of them.
- **Tumour detection is unresolved.** No open dataset was found with patient-level full examinations
  that contain tumour-negative *and* glioma/meningioma/pituitary cases from the same sites under one
  reference standard (candidates checked: UCSF-PDGM, BraTS-MEN, IXI, REMBRANDT, BDNeuro-MRI; see
  DATASET_DECISION.md §6). Pooling single-class datasets would make the label predictable from the
  source, so it was not done. Synthesising healthy cases or relabelling the Kaggle no-tumour images
  (no patient provenance) was ruled out.
- **Small test sets.** A patient-grouped test split holds 46–48 patients; confidence intervals are
  wide, and differences of 1–2 points between models are generally not significant. Slice-level
  numbers count correlated slices; the patient-level table in RESULTS.md scores each patient once.
- **The test sets have been used.** All 33 runs and the Grad-CAM analysis were evaluated on the F-P
  test patients. No hyper-parameter, threshold or model choice was made from them (configuration and
  training code are unchanged since the first commit; the app model was fixed then), but any *future*
  model chosen after reading these results needs a new, untouched patient-level test set, which this
  dataset cannot provide.
- **Kaggle patient grouping is partial.** A patient ID is *inherited* only by Kaggle images that match
  a Figshare slice (≈67 %). A match establishes an image link to that slice, not the identity of a
  person. The Br35H/SARTAJ-derived images (including all no-tumour images) are de-duplicated but may still
  share patients across partitions in K-B/K-C. K-C is therefore only **partially** patient-grouped.
- **Duplicate counts are method-dependent.** We report five criteria; none is "the" true count.
  Our `primary` criterion finds fewer test-set matches (1,138/1,600) than the PMC study reports
  (1,269/1,600) with a similar criterion; we did not reconcile the difference.
- **Linkage can be ambiguous.** 609 Kaggle images had more than one Figshare slice above the NCC
  threshold (typically adjacent slices of the same patient); the best match is used. Some links are to
  an adjacent slice rather than an exact copy — the patient is still correct, which is what matters
  for grouping.
- **Label noise.** 13 Kaggle images labelled pituitary are copies of Figshare meningioma slices.
  The Kaggle labels of non-Figshare images could not be verified at all.

## BDNeuro-MRI (BD-X) is not independent data
- The one open candidate from a different hospital (BDNeuro-MRI v9, Bangladesh) was audited under a
  protocol fixed before download: 5,208 of its 5,941 images (87.7 %) duplicate Kaggle v2 or Figshare
  images, 3,322 pixel-identically. It was therefore withdrawn as an external test. Model results on its
  733 unmatched images are descriptive only (unverified origin, no patient IDs, undocumented reference
  standard) and are not evidence of cross-site performance. See [EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md).

## Reproducibility across environments
- Verified on Google Colab (CPU runtime, 2026-11-25): download, prepare and audit reproduce the local
  results exactly (same duplicate counts, 4,839 linked images, 209 shared patients) and the test suite
  passes (31 passed, 4 skipped for want of a checkpoint).
- **Group-aware splits are not bit-reproducible across library versions.** Regenerating them on Colab
  gave different (still leakage-free) K-B/K-C/F-P partitions, e.g. F-P test 552 vs 614 images locally,
  while the image-level K-A/F-R splits were identical. `StratifiedGroupKFold` shuffling depends on the
  scikit-learn/NumPy versions. Always use the committed `data/manifests/splits/*.csv`; do not re-run
  `mritrust split` when reproducing reported numbers. This is now enforced: `mritrust split` refuses to
  overwrite existing split files, `data/manifests/splits/SHA256SUMS` pins their contents, training
  refuses a split whose checksum differs, and `mritrust verify` confirms that all 33 runs evaluated
  exactly the committed partitions.

## Cross-source test (F-X)
- F-X is a **source-shift stress test**, not independent clinical testing: the images come from the
  same public compilation (different original sources), have different preprocessing, unverified labels,
  no patient IDs, and a skewed class mix (303 meningioma / 64 glioma / 27 pituitary). Its CIs are over
  duplicate/leak groups, not patients.

## Models and training
- Fixed hyper-parameters and ≤20 epochs; no hyper-parameter search. 7 runs were trained on an Apple
  MPS GPU and 26 on a Kaggle T4 with the same code, configuration and split files (`metrics.json`
  records the device). Better absolute numbers are certainly achievable; the protocol comparison is the point.
- Three seeds per configuration; seed-to-seed spread mixes split variation and initialisation variation.
- No subgroup analysis: the data carry no age, sex, scanner or protocol metadata.
- MPS and CPU arithmetic differ slightly; the app (CPU) reproduces the saved MPS predictions to within
  0.002 probability (tested).

## Grad-CAM
- Grad-CAM at ResNet-18's last stage has 7×7 resolution; heatmaps are upsampled blobs.
- High overlap with the tumour mask does **not** show that the model understands tumours: tumour
  context (oedema, mass effect, location such as the sella for pituitary tumours) is also
  discriminative, and location alone is partly class-specific in this dataset.
- Low overlap does not prove the model is wrong either; Grad-CAM is one of many attribution methods
  and they often disagree.
- The centre-prior baseline is included because tumours are often central; compare against it.
- Sanity checks (Adebayo et al. 2018) are in `reports/sanity/`: they test whether the maps depend on
  the trained weights and on the training labels. Passing them shows the maps are model-dependent; it
  does not show they are faithful or clinically meaningful.
- Grad-CAM numbers were computed on test patients after model selection and were never used to choose a model.
- Heatmaps in the app are computed only on request, for the highest-scoring class unless another class is
  chosen; they are shown even when no class is reported.

## Application
- Educational research prototype. Not a medical device, not validated, not for diagnosis or triage.
- Local use only: `mritrust serve` binds to 127.0.0.1. Uploads are processed in memory and not stored
  or logged. A hosted service would need its own privacy, security, usability, clinical and regulatory review.
- Input checks (colour content, aspect ratio, contrast, size) are simple heuristics and never withhold a
  class by themselves.
- The OOD check and abstention threshold were fitted on ~35 validation patients from the training source.
  With both applied, a class is still shown for 19.9 % of tumour-free Kaggle slices and 47.5 % of F-X
  source-shift slices ([PATIENT_ANALYSIS.md](../reports/patients/PATIENT_ANALYSIS.md)); a reported class on an
  out-of-scope input looks exactly like one on an in-scope input.
- Temperature-scaled probabilities reduced but did not remove miscalibration on the test split. When the
  reliability bundle does not match the loaded checkpoint, the app shows raw scores and reports no class.
- The model-selection rule was implemented after candidate test results were public; the thresholds are
  frozen as of manifest 1.0.0 and no independent evaluation exists yet
  ([INDEPENDENT_EVALUATION_PROTOCOL.md](INDEPENDENT_EVALUATION_PROTOCOL.md)).

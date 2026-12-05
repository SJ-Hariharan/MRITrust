# Independent evaluation: frozen model and acceptance protocol

Status (2026-12-05): **pending.** No credible independent cohort is available to this project. This
document fixes, before any such data are seen, what will be evaluated, which data qualify, how the
evaluation runs and how its result is read. Changing anything below after data access starts makes the
evaluation non-independent; any change must be committed, dated and justified before the data are opened.

## 1. Why it is pending

| candidate | status | reason |
|---|---|---|
| F-P test split | internal | 46 held-out patients from the training source (Figshare, two hospitals in China, 2005–2010) |
| F-X (394 non-Figshare Kaggle tumour slices) | source-shift stress test only | defined by non-linkage to Figshare; labels and provenance unverified; no patient ids |
| Kaggle v2 "notumor" (1,800) | out-of-scope behaviour only | the model has no class for these; Br35H/SARTAJ origin, licence "© Original Authors" |
| BDNeuro-MRI v9 | withdrawn | 87.7 % of images duplicate Kaggle v2 or Figshare images under the pre-registered audit ([EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md)) |
| BRISC 2025 | excluded | no patient ids; source datasets not named ([DATASET_DECISION.md](DATASET_DECISION.md)) |

No other dataset in `data/raw/` or the committed manifests has verifiable provenance, patient grouping,
reviewed labels, permitted access and an overlap audit. Volumetric glioma or meningioma collections
would need slice selection and cover at most two of the three classes; they have not been checked here.

## 2. The frozen system

Everything is read from `artifacts/model_manifest.json` (manifest_version 1, model 1.0.0) and the code at
the commit that adds this file. Nothing is retrained, recalibrated or re-thresholded.

| item | frozen value |
|---|---|
| run / architecture | `F-P__efficientnet_b0_ft__s0`, EfficientNet-B0 fine-tuned, 3 classes (glioma, meningioma, pituitary) |
| checkpoint SHA-256 | `e8939423eb8117aea4362e3f66b13075cb5ab5469fbd8ffe523b057d604f1369` |
| preprocessing | `mritrust.models.predict.preprocess`: first frame → 8-bit (min-max for 16-bit) → grayscale → 256 px bilinear → 224 px → 3 channels → ImageNet normalisation; no augmentation |
| training split | `data/manifests/splits/F-P_seed0.csv`, SHA-256 `dbfa3bfa8e860797505d68492bc8d43457cdc430b641d7c00a6e29c5bca737c3` |
| temperature T | 1.499596494400413 (validation NLL) |
| abstention threshold τ | 0.8892666697502136 on the calibrated top-class probability |
| OOD detector / threshold | Mahalanobis, train-split class means, Ledoit-Wolf shared precision; 3390.335020467116 (95th percentile of validation) |
| OOD statistics SHA-256 | `9eb4ad9a973b215cbac0b0a4c95a0943ab2de95e6e9eec5c88581cf02ffcb084` |
| decision rule | `models.predict.decide`: reliability unavailable → withhold; OOD ≥ threshold → withhold; confidence < τ → withhold; else report the top class |

The evaluation script must refuse to run unless `GET /api/health` (or `Predictor.reliability_state`)
reports `applied` for these hashes.

Known bias carried into any result: the model-selection rule (mean validation macro-F1) was written
after the candidate models' test results were public ([MODEL_SELECTION.md](../reports/selection/MODEL_SELECTION.md)).
An independent cohort is the first evaluation that this choice cannot have influenced.

## 3. Eligibility of a dataset (all required)

1. **Provenance.** Named institution(s) or a published collection with a citable record; acquisition
   period and scanners described; not derived from Figshare 1512427, Kaggle v2, Br35H, SARTAJ or BDNeuro.
2. **Permitted access.** A licence or data-use agreement that allows this evaluation and publication of
   aggregate results. Images and per-patient data stay local; only aggregates are committed.
3. **Patient grouping.** A patient (or study) identifier for every slice, so that metrics and intervals
   can be computed per patient.
4. **Labels.** Tumour type per patient from histopathology or documented expert review; the label source
   is recorded. Only glioma, meningioma and pituitary tumours are in scope for the class metrics.
5. **Task match.** 2-D T1-weighted contrast-enhanced slices containing the tumour, selected by a
   documented rule fixed before looking at model outputs (e.g. the slice of largest tumour area). Other
   inputs may be added only as a separately reported out-of-scope set.
6. **Overlap audit passed.** Before any prediction is made, every image is fingerprinted with the
   project's criterion (pHash Hamming distance ≤ 8 **and** NCC on 64 px ≥ 0.95 over 8 dihedral
   transforms; `mritrust.data.hashing`) against Figshare, Kaggle v2 (all splits) and BDNeuro v9. A dataset
   with more than 1 % of images matching is rejected; matching images are excluded and counted otherwise.
7. **Size.** At least 20 patients per class and 100 patients in total, so that a patient-clustered 95 %
   interval on accuracy is roughly ±0.06 wide or narrower.

## 4. Procedure

1. Commit a dated amendment naming the dataset, version, licence, label source and slice-selection
   rule, with the eligibility evidence for items 1–7, before downloading.
2. Download and pin by SHA-256; run the overlap audit; commit the audit summary (aggregates only).
3. Run the frozen system once on CPU via the app's prediction path (`Predictor.predict`, no Grad-CAM),
   writing per-slice raw probabilities, calibrated confidence, OOD score and decision to a local,
   git-ignored file. The run refuses to overwrite an existing result file.
4. Compute the metrics in §5 with `mritrust patient-eval`'s functions (`policy_table`, `bootstrap`,
   `concentration`), extended to read the new file; commit the generated aggregate report.
5. Report every pre-specified number, including the ones that fail. No threshold, temperature, class
   mapping or slice rule is changed after step 3; any further analysis is labelled exploratory.

## 5. Metrics (all reported)

- Coverage (share of slices given a class) and accuracy on reported slices under the confidence-only,
  OOD-only and combined rules; rejection counts by reason; overall and per true class.
- Full-coverage slice accuracy, macro-F1, per-class sensitivity and specificity.
- Patient-level accuracy with the pre-registered aggregation rule (mean slice probability; no abstention).
- Patient-clustered bootstrap 95 % percentile intervals (2,000 resamples, seed 0) for the above.
- Error concentration: patients affected by each confusion, slices per affected patient.
- For any out-of-scope set: share of inputs still given a class.

## 6. How the result is read

These criteria are research benchmarks chosen relative to the internal F-P results (combined-rule
accuracy 0.973, patient 95 % CI 0.936–0.996; coverage 0.899); they are **not** clinical acceptance
criteria, and passing them does not make the model fit for any clinical use.

| outcome | criterion (combined rule, patient-clustered 95 % CI) |
|---|---|
| **Supports transfer of the internal in-scope result** | lower bound of accuracy on reported slices ≥ 0.85, coverage ≥ 0.70, and every class's sensitivity on reported slices ≥ 0.80 (point estimate) |
| **Partial transfer** | accuracy lower bound ≥ 0.70 but one of the above missed; the failing class or coverage is named |
| **Does not transfer** | accuracy lower bound < 0.70, or any class's sensitivity < 0.50 |

Whatever the outcome, the README, model card and limitation register are updated with the numbers and
the dataset's own limitations next to them.

# Model card: MRITrust brain-MRI tumour-type classifiers

**Research prototype for education and evaluation methodology. Not a medical device. Not a diagnostic,
detection or triage tool.** The models assign a tumour type to curated tumour slices. They cannot tell
anyone whether they have a brain tumour.

Read [LIMITATIONS.md](LIMITATIONS.md) before quoting any number from this project.

Related documents: [DATASET_CARD.md](DATASET_CARD.md), [LIMITATIONS.md](LIMITATIONS.md),
[LIMITATION_REGISTER.md](LIMITATION_REGISTER.md), [METHODOLOGY.md](METHODOLOGY.md),
[DATASET_DECISION.md](DATASET_DECISION.md), [EXTERNAL_BDNEURO.md](EXTERNAL_BDNEURO.md),
[RESULTS.md](../reports/results/RESULTS.md).

## Model details

**Task.** Three-class classification of single 2-D T1-weighted contrast-enhanced brain-MRI slices as
glioma, meningioma or pituitary tumour. The dataset authors selected the slices because they contain a
tumour. The models have no "no tumour" class, so every input receives one of the three tumour types.

**Architectures.** Four models were trained under each protocol ([METHODOLOGY.md](METHODOLOGY.md) section 6):

| Name in results | Description |
|---|---|
| `smallcnn` | Small CNN (about 1.2 M parameters) trained from scratch |
| `resnet18_frozen` | ImageNet-pretrained ResNet-18 used as a linear probe: backbone frozen and kept in eval mode, so BatchNorm statistics are not updated |
| `resnet18_ft` | ImageNet-pretrained ResNet-18, fine-tuned |
| `efficientnet_b0_ft` | ImageNet-pretrained EfficientNet-B0, fine-tuned |

**Model served by the app (since 2026-12-01).** `F-P__efficientnet_b0_ft__s0`: `efficientnet_b0_ft`,
protocol F-P, seed 0, described by the machine-readable manifest
[`artifacts/model_manifest.json`](../artifacts/model_manifest.json) (checkpoint SHA-256, split SHA-256,
preprocessing, training configuration, calibration and OOD parameters). It was chosen by `mritrust select`
on validation data only: highest mean validation macro-F1 over three seeds
([MODEL_SELECTION.md](../reports/selection/MODEL_SELECTION.md)). **Caveat:** the selection rule was written
after every candidate's test results had been published, and it picks the architecture that also has the
best mean test score, so the switch cannot be shown to be blind to the test set. Until then the app served
`F-P__resnet18_ft__s0`, which was fixed in the first commit before any test result existed; its numbers
remain in the results tables. The app runs on CPU, and its raw probabilities match the saved evaluation
predictions (tested).

**Reliability layer (app only; the model weights are unchanged).** Temperature scaling (one scalar fitted
on the validation split), an abstention threshold on the calibrated top-class probability chosen on
validation, and a Mahalanobis out-of-distribution check on the penultimate embedding with a threshold at
the 95th percentile of validation scores. Measured behaviour on the test split and on tumour-free,
other-source and corrupted inputs: [RELIABILITY.md](../reports/reliability/RELIABILITY.md). In short,
these reduce but do not remove confident errors, and a fraction of tumour-free slices still passes both
checks and is labelled with a tumour type. The layer applies only when the checkpoint, the statistics file
and every parameter match and validate; otherwise the app reports no class at all
(`reliability_unavailable`; see "Deployed decision policy").

**Input preprocessing.** Grayscale image, stored as a 256 px cache, resized to 224 px, replicated to three
channels, and normalised with ImageNet constants. No statistics are fitted on the data. The app applies
simple input checks (colour content, aspect ratio, contrast, size, background share). These are
heuristics and only produce warnings; the separate OOD check is described above.

**Training data and protocol.** Figshare slices only, using the patient-grouped split F-P. For seed 0 the
split has 1,958 training, 492 validation and 614 test slices (286 glioma, 141 meningioma, 187 pituitary in
the test set). Augmentation is applied to training images only: random resized crop (scale 0.8 to 1),
horizontal flip, rotation of up to ±10°, translation of up to ±5 %, and mild brightness and contrast jitter.

**Hyper-parameters.** Fixed before test evaluation and not tuned afterwards ([METHODOLOGY.md](METHODOLOGY.md) section 6):

- AdamW, learning rate 3e-4 for fine-tuning and 1e-3 for heads and from-scratch models; weight decay 1e-4.
- Cosine learning-rate schedule; batch size 32; at most 20 epochs.
- Early stopping on validation macro-F1, patience 5.
- Inverse-frequency class weights computed on the training split.
- The checkpoint is selected on validation data. The test split is evaluated once.
- Three seeds (0, 1, 2) per configuration. Each seed gives a different split and a different initialisation.

Compute: 33 runs in total, 7 on an Apple MPS GPU and 26 on a Kaggle T4 GPU, with the same code and split
files. `metrics.json` records the device for each run.

**Checkpoint.** Not distributed. `best.pt` is about 45 MB and is excluded from git by `*.pt` in
`.gitignore`. See [Reproducibility steps](#reproducibility-steps) to regenerate it.

## Intended use

- Education, and research on evaluation methodology: leakage-aware splits, patient-level scoring,
  uncertainty estimates, shortcut baselines and explanation diagnostics.
- Running the local app to see how a tumour-type classifier responds to curated tumour slices, with the
  limits shown alongside the output.

## Prohibited and out-of-scope use

- Diagnosis, screening, triage, prioritisation, or detecting whether a tumour is present, for any person or population.
- Any patient-care decision, any clinical use, or use as a second reader.
- Any hosted or public service. The app binds to 127.0.0.1. A hosted service would need separate privacy,
  security, usability, clinical and regulatory review ([LIMITATIONS.md](LIMITATIONS.md)).
- Images that are not MRI.
- Other MRI sequences, other scanners, other sites, other populations or other years. No result here covers them.
- Reading whole scans or full examinations. The models see single 2-D slices.
- Choosing a future model on the basis of these test sets. The F-P test patients have been used for all
  33 runs and the Grad-CAM analysis ([LIMITATION_REGISTER.md](LIMITATION_REGISTER.md), row 8).

## Data scope

- **Training and primary test data:** Figshare (Cheng et al.). 3,064 T1-weighted contrast-enhanced slices
  from 233 patients at two hospitals in China, scanned 2005 to 2010. Glioma 1,426, meningioma 708,
  pituitary 930 slices. Details in [DATASET_CARD.md](DATASET_CARD.md).
- **Kaggle Brain Tumor MRI v2:** used for the leakage analysis (K-protocols, which are four-class tasks and
  are not part of the three-class results below) and for the source-shift stress test F-X.
- **BDNeuro-MRI v9:** audited. Withdrawn as an external test because most of its images duplicate
  Kaggle v2 or Figshare images. Its residual results are descriptive only.
- No age, sex, scanner or protocol metadata exists for these data. See [Subgroup gaps](#subgroup-gaps).

## Performance with uncertainty

Every performance number in this section uses these definitions:

- **Task:** 3-class tumour-type classification (glioma, meningioma, pituitary) of curated 2-D tumour slices.
- **Protocol:** F-P (patient-grouped Figshare split), unless a row says otherwise.
- **Test cohort:** F-P test split, 614 slices from 46 to 48 patients per seed.
- **Unit of analysis:** slice, or patient (mean of the patient's slice probabilities), as labelled.
- **Aggregation:** mean ± SD over three seeds, or seed 0 with 95 % cluster-bootstrap CIs (clusters = patients),
  as labelled.

### F-P, slice level, mean ± SD over 3 seeds (unit: slice)

| Model | Accuracy | Macro-F1 | ROC-AUC (mean) | ECE (mean) |
|---|---|---|---|---|
| `smallcnn` | 0.841 ± 0.074 | 0.841 ± 0.068 | 0.973 | 0.058 |
| `resnet18_frozen` | 0.851 ± 0.033 | 0.839 ± 0.027 | 0.957 | 0.070 |
| `resnet18_ft` (app model until 2026-12-01) | 0.927 ± 0.031 | 0.921 ± 0.031 | 0.989 | 0.031 |
| `efficientnet_b0_ft` (app model since 2026-12-01) | 0.943 ± 0.008 | 0.938 ± 0.006 | 0.992 | 0.039 |

ROC-AUC and ECE are means over three seeds. The source table reports no SD for them.

### F-P, patient level, mean ± SD over 3 seeds (unit: patient)

Each test patient is scored once, by the mean of its slice probabilities. The results table reports 47
patients (46 to 48 per seed).

| Model | Accuracy | Macro-F1 |
|---|---|---|
| `smallcnn` | 0.871 ± 0.059 | 0.877 ± 0.057 |
| `resnet18_frozen` | 0.900 ± 0.024 | 0.904 ± 0.022 |
| `resnet18_ft` (app model until 2026-12-01) | 0.943 ± 0.026 | 0.943 ± 0.025 |
| `efficientnet_b0_ft` (app model since 2026-12-01) | 0.943 ± 0.013 | 0.945 ± 0.010 |

### F-P, seed 0, `efficientnet_b0_ft` (app model since 2026-12-01), 95 % cluster-bootstrap CIs

From `reports/results/RESULTS.md`.

| Unit | Clusters | Accuracy [95 % CI] | Macro-F1 [95 % CI] |
|---|---|---|---|
| Slice (614 slices) | 46 patients | 0.951 [0.900, 0.984] | 0.945 [0.885, 0.981] |
| Patient | 46 patients | 0.935 [0.848, 1.000] | 0.940 [0.865, 1.000] |

### F-P, seed 0, `resnet18_ft` (app model until 2026-12-01), 95 % cluster-bootstrap CIs

| Unit | Clusters | Accuracy [95 % CI] | Macro-F1 [95 % CI] |
|---|---|---|---|
| Slice (614 slices) | 46 patients | 0.953 [0.906, 0.986] | 0.946 [0.883, 0.983] |
| Patient | 46 patients | 0.913 [0.826, 0.978] | 0.913 [0.816, 0.981] |

Seed 0 is not representative of the three-seed mean. Its slice accuracy (0.953) is above the three-seed
mean (0.927), and its patient accuracy (0.913) is below the three-seed mean (0.943).

### F-X source-shift stress test (not external validation), mean ± SD over 3 seeds (unit: image)

Test set: 394 non-Figshare Kaggle tumour images (64 glioma, 303 meningioma, 27 pituitary). Labels are
unverified, there are no patient IDs, and the class mix is skewed. The F-P models were trained on
Figshare and tested on these images without any change. This is a **source-shift stress test**, not
an external validation.

| Model | Accuracy | Macro-F1 | ROC-AUC (mean) | ECE (mean) |
|---|---|---|---|---|
| `smallcnn` | 0.683 ± 0.102 | 0.495 ± 0.084 | 0.748 | 0.206 |
| `resnet18_frozen` | 0.520 ± 0.022 | 0.453 ± 0.010 | 0.811 | 0.176 |
| `resnet18_ft` | 0.719 ± 0.042 | 0.557 ± 0.020 | 0.839 | 0.189 |
| `efficientnet_b0_ft` | 0.758 ± 0.005 | 0.574 ± 0.020 | 0.856 | 0.167 |

Seed 0, `resnet18_ft`, 95 % CIs over the 394 images (each image is its own cluster): accuracy 0.718
[0.675, 0.764], macro-F1 0.545 [0.483, 0.607], ECE 0.208.

### Context: leaky protocol (not a valid estimate of generalisation)

F-R is a random image-level split of Figshare. It is the same three-class task, with 613 test slices.
Its `resnet18_ft` slice accuracy is 0.983 ± 0.006 over 3 seeds. The same patients appear in training and test
under F-R, so the figure is inflated by patient overlap. The F-R patient-level numbers are leaky too.

### BD-X: BDNeuro-MRI, descriptive only (withdrawn as an external test)

Seed-0 F-P models, evaluated once on the 632 BDNeuro-MRI tumour images that were not excluded as duplicates.
The unit is image. The images form 616 duplicate-group clusters, have no patient IDs, and have unverified origin.
The release duplicates Kaggle v2 or Figshare for 5,208 of its 5,941 images, so these numbers are not evidence
of performance at another site.

| Model | Accuracy [95 % CI] | Macro-F1 [95 % CI] |
|---|---|---|
| `resnet18_ft` | 0.938 [0.918, 0.956] | 0.925 [0.900, 0.947] |

The other three seed-0 F-P models are reported in [RESULTS.md](../reports/results/RESULTS.md).

## Calibration

Expected calibration error (ECE) uses 15 equal-width bins on the top-label probability
([METHODOLOGY.md](METHODOLOGY.md) section 7).

| Model | ECE, F-P slice level (mean over 3 seeds) | ECE, F-X (mean over 3 seeds) |
|---|---|---|
| `smallcnn` | 0.058 | 0.206 |
| `resnet18_frozen` | 0.070 | 0.176 |
| `resnet18_ft` | 0.031 | 0.189 |
| `efficientnet_b0_ft` | 0.039 | 0.167 |

The output probabilities are **uncalibrated model scores**. They can be over-confident or under-confident.
They are not estimates of the chance that a patient has a tumour or of any clinical risk.

## Deployed decision policy

The app returns exactly one of four outcomes ([API_CONTRACT.md](API_CONTRACT.md)):

| outcome | when | class shown? |
|---|---|---|
| `class_reported` | reliability checks applied, OOD score < 3390.3, calibrated confidence ≥ 0.889 | yes: the highest-scoring of the three tumour types |
| `abstain_low_confidence` | calibrated confidence < 0.889 | no |
| `outside_operating_conditions` | Mahalanobis score ≥ 3390.3 | no |
| `reliability_unavailable` | manifest missing or malformed, checkpoint or statistics checksum mismatch, invalid parameters | no (raw scores shown for transparency) |

A model that cannot be loaded is not an outcome: the API answers 503 and the precomputed views still work.

Measured with the frozen thresholds, reconstructed from the saved scores by `mritrust patient-eval`
([PATIENT_ANALYSIS.md](../reports/patients/PATIENT_ANALYSIS.md); inputs identified by SHA-256). Each set keeps its caveat:

| set (caveat) | n | class shown: confidence only / OOD only / combined | accuracy when shown (combined) |
|---|---|---|---|
| F-P test (internal; 46 patients; same source as training) | 614 | 93.6 % / 95.0 % / **89.9 %** (patient 95 % CI 86.0–93.5 %) | 0.973 (0.936–0.996) |
| — glioma / meningioma / pituitary | 286 / 141 / 187 | combined 95.5 % / 78.7 % / 89.8 % | 1.000 / 0.874 / 0.994 |
| F-X source shift (unverified labels; not independent) | 394 | 70.8 % / 62.7 % / 47.5 % | 0.925 against unverified labels |
| Kaggle no-tumour (out of scope: no class exists) | 1,800 | 39.6 % / 31.9 % / **19.9 %** | not applicable: every shown class is wrong |

On the F-P test split the combined rule withholds 62 slices (31 low confidence only, 23 OOD only, 8 both) and
15 of the 30 errors. Of the 22 meningioma slices called glioma (7 of 16 test meningioma patients; 10, 4, 3, 2,
1, 1, 1 slices per patient), 9 are withheld and 13, from 3 patients, are still reported as glioma.

**Inference-path parity.** `scripts/check_inference_parity.py` runs the app's ordinary prediction path (one
forward pass, no Grad-CAM) on all 614 F-P test slices decoded from PNG and compares it with the saved
evaluation outputs. On 2026-12-05 (CPU): max |Δ raw probability| 2.4e-6, max |Δ calibrated confidence|
3.8e-6, max relative Δ OOD score 4.6e-6; 614/614 decisions identical (552 reported, 31 low confidence, 31
OOD). Tolerances (2e-3, 2e-3, 1e-3 relative) allow for float32 evaluation with different batch sizes and
kernels; any decision flip must lie within tolerance of a threshold or the check fails.

## Failure modes

1. **A tumour type is named for every input.** The models have no "no tumour" class. On the 101 BDNeuro-MRI
   no-tumour images that were not excluded as duplicates, all four F-P seed-0 models named a tumour type for
   101 of 101 images. The median top score on those images was 0.98 for `resnet18_ft`, 0.94 for
   `efficientnet_b0_ft`, 0.92 for `smallcnn` and 0.72 for `resnet18_frozen`.

2. **Confusions between tumour classes.** For seed-0 `resnet18_ft` on F-P, slice level, with 95 % CIs:

   | Class | n | Sensitivity [95 % CI] | Specificity [95 % CI] |
   |---|---|---|---|
   | glioma | 286 | 0.997 [0.987, 1.000] | 0.933 [0.854, 0.988] |
   | meningioma | 141 | 0.851 [0.659, 0.971] | 0.989 [0.975, 1.000] |
   | pituitary | 187 | 0.963 [0.911, 1.000] | 0.995 [0.987, 1.000] |

   Meningioma has the lowest sensitivity, and glioma has the lowest specificity of the three classes. At patient level, meningioma
   sensitivity for the same run is 0.75 [0.53, 0.94]. The confusion matrix for this run is in
   [confusion_resnet18_ft_seed0.png](../reports/results/confusion_resnet18_ft_seed0.png). Its cell counts are
   not repeated here. The other models have different class patterns; see the class-wise table in
   [RESULTS.md](../reports/results/RESULTS.md).

3. **Source shift.** On F-X the three-seed mean accuracy ranges from 0.520 to 0.758 across the four models.
   For seed-0 `resnet18_ft`, glioma sensitivity is 0.344 [0.233, 0.463] on the 64 F-X glioma images. The
   F-X labels are unverified.

4. **Shortcut susceptibility.** Simple shortcut baselines reach these three-seed mean accuracies on F-P
   (chance accuracy 0.465 as reported): intensity statistics 0.792, 8×8 thumbnail 0.763, file metadata 0.598.
   On the Kaggle official test split, file metadata alone separates tumour from no-tumour at 0.933 accuracy
   (three-seed mean; majority class 0.75). The project has not separately tested whether the CNNs use these signals.

5. **Non-MRI and unlike inputs.** The models give confident outputs for images unlike their training data,
   including non-MRI images. The input checks in the app do not prevent this.

6. **Small test sets.** The F-P test set has 46 to 48 patients per seed. Confidence intervals are wide, and
   differences of 1 to 2 points between models are generally not significant ([LIMITATIONS.md](LIMITATIONS.md)).

7. **Labels are not independently verified.** Figshare labels are used as released. The Kaggle labels of
   non-Figshare images cannot be verified.

## Subgroup gaps

- The data contain no age, sex, scanner, protocol or other acquisition metadata.
- Subgroup analysis is limited to tumour class (all models) and image source (Kaggle-trained models only).
- No fairness or demographic claim can be made. Performance by class is reported, but it is not a subgroup
  analysis of people.

## Explanations

- **In the app**, Grad-CAM is computed only on request (`explain=true` for the highest-scoring class or
  `target_class` for a chosen class); an ordinary prediction runs no backward pass. The request-time
  implementation is checked against the hook-based one used by the offline analyses.
- **Method.** Grad-CAM on the last convolutional stage, for the predicted class. ResNet-18 gives a 7×7
  map, so heatmaps are coarse blobs. Agreement with expert tumour masks is measured as energy in mask,
  enrichment, pointing game and IoU at 0.5. A centre-Gaussian prior is scored the same way as a baseline
  ([METHODOLOGY.md](METHODOLOGY.md) section 8).
- **Use.** Grad-CAM is a **model-behaviour diagnostic compared with a centre-prior baseline**. It is not
  evidence of clinical reasoning. It was not used to choose a model.
- **Seed-0 F-P results** (test slices, n = 614 for each model):

  | Model | Energy in mask | Centre-prior energy | Pointing game | Centre-prior pointing game |
  |---|---|---|---|---|
  | `resnet18_ft` | 0.045 | 0.038 | 0.301 | 0.252 |
  | `efficientnet_b0_ft` | 0.099 | 0.038 | 0.451 | 0.252 |

  Expert tumour masks cover a mean of 0.017 (about 1.7 %) of the image. For pituitary slices, `resnet18_ft`
  has a pointing game of 0.182, against 0.310 for the centre prior. For meningioma slices it has 0.340,
  against 0.149 for the centre prior.
- **Limits.** Overlap with the tumour mask does not show that the model understands tumours, because tumour
  context and location also discriminate between classes. Low overlap does not show that the model is wrong.
  See [LIMITATIONS.md](LIMITATIONS.md).
- **Randomisation sanity checks:** see [RESULTS.md](../reports/results/RESULTS.md) (section 'Grad-CAM sanity checks').

## Data lineage

1. Figshare archives downloaded and checked against the Figshare API MD5 values.
2. `.mat` files converted to PNG images and tumour masks.
3. Manifest of every image with SHA-256 and pixel MD5 fingerprints, labels and patient IDs.
4. Committed split files (F-P, F-R, K-A, K-B, K-C, F-X), pinned by `SHA256SUMS`.
5. 256 px grayscale cache for training. Training, validation and test evaluation.
6. Kaggle Brain Tumor MRI v2 is linked to Figshare by image similarity for the leakage audit. BDNeuro-MRI
   is audited against both sources. Full details are in [DATASET_CARD.md](DATASET_CARD.md).

## Reproducibility steps

Commands from the [README](../README.md). Run them in this order on a machine with about 3.5 GB of free disk space.

```bash
mritrust download         # about 1.05 GB: Figshare (MD5-verified) and Kaggle v2
mritrust prepare          # .mat to PNG and masks; data/manifests/images.csv; fingerprints
mritrust audit            # reports/audit/
mritrust cache            # 256 px grayscale memmap
mritrust train --protocol F-P --model efficientnet_b0_ft --seed 0   # the app's model
mritrust verify && mritrust report                             # reports/results/
mritrust reliability --run F-P__efficientnet_b0_ft__s0         # calibration, abstention, OOD, model manifest
python -m pytest
```

- **Do not run `mritrust split`.** The committed split files define the experiments, and the command refuses
  to overwrite them. Group-aware splits are not bit-reproducible across library versions
  ([LIMITATIONS.md](LIMITATIONS.md)).
- The app needs the checkpoint named in `artifacts/model_manifest.json` (`runs/F-P__efficientnet_b0_ft__s0/best.pt`),
  or a path in the `MRITRUST_CHECKPOINT` environment variable. A retrained checkpoint has a different SHA-256 from the
  one in the committed manifest (GPU training is not bit-reproducible), so the app reports that the manifest does
  not apply until `mritrust reliability` has been run for it. Start it with `mritrust serve`, which binds to http://127.0.0.1:8000.
- Training takes about 15 minutes on an Apple-silicon GPU and a few minutes on a Kaggle T4
  ([README](../README.md)). A Colab or Kaggle notebook is at [train_colab.ipynb](../notebooks/train_colab.ipynb).

## Licence and citation

- **Code:** MIT licence ([LICENSE](../LICENSE)).
- **Checkpoints:** not distributed with this repository.
- **ImageNet-pretrained weights:** downloaded from torchvision at run time, not redistributed.
- **Data:** licences and attribution are in [DATASET_CARD.md](DATASET_CARD.md).
- **Figshare dataset citation:** Cheng, Jun (2017). "brain tumor dataset." figshare. DOI 10.6084/m9.figshare.1512427.v8.

## Contact and maintenance

Research prototype; no maintenance or support guarantee.

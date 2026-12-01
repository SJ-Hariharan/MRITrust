# Explainability report (Grad-CAM)

Grad-CAM (Selvaraju et al. 2017) is a visual attribution method: it shows which regions of the last convolutional feature map increased the score of a chosen class. It is **not** a segmentation, not a tumour boundary and not evidence that the model reasons like a radiologist. The app always computes the map for the class it reports (or the class the user selects), from the same forward pass as the prediction.

Deployed model: `F-P__efficientnet_b0_ft__s0`. Images: F-P seed-0 validation split (not the test split) (492).

## 1. Is the map model-dependent? (Adebayo et al. 2018 sanity checks)

Cascading re-initialisation of `F-P__efficientnet_b0_ft__s0` from the output layer downwards (validation images): rank correlation between the trained map and the randomised-model map, per stage:

| randomised | Spearman mean | SSIM mean | energy in mask | pointing game |
|---|---|---|---|---|
| up to classifier | 0.120 | 0.344 | 0.045 | 0.175 |
| up to features.8 | 0.091 | 0.301 | 0.022 | 0.071 |
| up to features.7 | 0.011 | 0.315 | 0.021 | 0.069 |
| up to features.6 | 0.281 | 0.324 | 0.027 | 0.118 |
| up to features.5 | 0.094 | 0.314 | 0.020 | 0.053 |
| up to features.4 | 0.107 | 0.298 | 0.020 | 0.047 |
| up to features.3 | 0.080 | 0.306 | 0.022 | 0.079 |
| up to features.2 | 0.122 | 0.348 | 0.019 | 0.063 |
| up to features.1 | 0.210 | 0.313 | 0.010 | 0.033 |
| up to features.0 | -0.160 | 0.322 | 0.005 | 0.010 |

Low correlations after randomisation mean the maps depend on the learned weights (the check passes).

Label randomisation was run for ResNet-18 only (a second EfficientNet on shuffled labels was not trained): pointing game real 0.3272 vs random-label model 0.0833 on 492 validation images.

## 2. Is the map class-specific?

Mean pairwise Spearman correlation between the maps for the three classes on the same image: **-0.306** (median -0.311); by correctness: {'False': -0.3339, 'True': -0.3056}. Values near 1 would mean the map is the same whatever class is asked about.

## 3. Is the map stable under small, label-preserving changes?

| perturbation | Spearman with original map (mean / median) | prediction flip rate |
|---|---|---|
| noise | 0.842 / 0.901 | 0.108 |
| brightness | 0.998 / 0.999 | 0.004 |
| translate | 0.958 / 0.967 | 0.008 |

## 4. Does the map sit on anatomy?

- Border band (outer 10 %, 35% of the image): mean energy share 0.049; images with > 50 % of the energy in the border: 0 of 492.
- Background outside the head (mean 43% of the image): mean energy share 0.068; images with > 50 % of the energy on background: 0 of 492.

## 5. Overlap with expert tumour masks (test split)

| subset | n | mask area | energy in mask | centre-prior energy | pointing game | centre-prior pointing |
|---|---|---|---|---|---|---|
| all | 614 | 0.017 | 0.099 | 0.038 | 0.451 | 0.252 |
| correct | 584 | 0.018 | 0.101 | 0.039 | 0.457 | 0.257 |
| misclassified | 30 | 0.012 | 0.064 | 0.024 | 0.333 | 0.167 |
| class=glioma | 286 | 0.023 | 0.130 | 0.049 | 0.503 | 0.266 |
| class=meningioma | 141 | 0.019 | 0.130 | 0.038 | 0.738 | 0.149 |
| class=pituitary | 187 | 0.008 | 0.028 | 0.021 | 0.155 | 0.310 |

Energy in mask above the centre prior means the maps concentrate on the annotated tumour more than a 'look at the middle' heuristic would; it does not make the map a segmentation.

## Interpretation limits

- Grad-CAM at the last EfficientNet stage is a 7x7 map upsampled to 224x224: it cannot outline anything small.
- Context around a tumour (oedema, mass effect, location such as the sella) can be equally discriminative; a map on the tumour does not prove the tumour itself drove the decision, and a map beside it does not prove a shortcut.
- The checks above use validation images from the same source; behaviour on other scanners is untested.


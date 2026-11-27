# Results (generated)

Generated 2026-11-27T13:28:39+0530 from 33 completed runs in `runs/`. Do not edit by hand: re-run `mritrust report`. All numbers are for 2-D tumour-type classification of curated tumour-containing slices; none is a diagnostic, detection or clinical performance figure.

## Test performance by protocol and model

| protocol | model | n_seeds | test_n | accuracy_mean | accuracy_sd | macro_f1_mean | macro_f1_sd | auc_mean | ece_mean |
|---|---|---|---|---|---|---|---|---|---|
| K-A | resnet18_ft | 3 | 1600 | 0.954 | 0.004 | 0.953 | 0.004 | 0.990 | 0.032 |
| K-B | resnet18_ft | 3 | 1440 | 0.969 | 0.020 | 0.969 | 0.020 | 0.996 | 0.014 |
| K-C | resnet18_ft | 3 | 1440 | 0.916 | 0.021 | 0.916 | 0.021 | 0.989 | 0.047 |
| F-R | smallcnn | 3 | 613 | 0.949 | 0.010 | 0.943 | 0.010 | 0.995 | 0.023 |
| F-R | resnet18_frozen | 3 | 613 | 0.859 | 0.003 | 0.844 | 0.002 | 0.958 | 0.060 |
| F-R | resnet18_ft | 3 | 613 | 0.983 | 0.006 | 0.981 | 0.005 | 0.998 | 0.012 |
| F-R | efficientnet_b0_ft | 3 | 613 | 0.969 | 0.018 | 0.966 | 0.018 | 0.999 | 0.013 |
| F-P | smallcnn | 3 | 614 | 0.841 | 0.074 | 0.841 | 0.068 | 0.973 | 0.058 |
| F-P | resnet18_frozen | 3 | 614 | 0.851 | 0.033 | 0.839 | 0.027 | 0.957 | 0.070 |
| F-P | resnet18_ft | 3 | 614 | 0.927 | 0.031 | 0.921 | 0.031 | 0.989 | 0.031 |
| F-P | efficientnet_b0_ft | 3 | 614 | 0.943 | 0.008 | 0.938 | 0.006 | 0.992 | 0.039 |
| F-X | smallcnn | 3 | 394 | 0.683 | 0.102 | 0.495 | 0.084 | 0.748 | 0.206 |
| F-X | resnet18_frozen | 3 | 394 | 0.520 | 0.022 | 0.453 | 0.010 | 0.811 | 0.176 |
| F-X | resnet18_ft | 3 | 394 | 0.719 | 0.042 | 0.557 | 0.020 | 0.839 | 0.189 |
| F-X | efficientnet_b0_ft | 3 | 394 | 0.758 | 0.005 | 0.574 | 0.020 | 0.856 | 0.167 |

## Seed-0 runs with 95% cluster-bootstrap CIs (clusters = patients for Figshare, leak groups for Kaggle)

| run | accuracy [95% CI] | macro-F1 [95% CI] | clusters |
|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | 0.951 [0.900, 0.984] | 0.945 [0.885, 0.981] | 46 |
| F-P__resnet18_frozen__s0 | 0.878 [0.822, 0.924] | 0.860 [0.802, 0.907] | 46 |
| F-P__resnet18_ft__s0 | 0.953 [0.906, 0.986] | 0.946 [0.883, 0.983] | 46 |
| F-P__smallcnn__s0 | 0.757 [0.665, 0.839] | 0.763 [0.663, 0.841] | 46 |
| F-R__efficientnet_b0_ft__s0 | 0.984 [0.973, 0.992] | 0.981 [0.968, 0.991] | 195 |
| F-R__resnet18_frozen__s0 | 0.861 [0.827, 0.894] | 0.846 [0.810, 0.879] | 195 |
| F-R__resnet18_ft__s0 | 0.989 [0.980, 0.997] | 0.986 [0.976, 0.996] | 195 |
| F-R__smallcnn__s0 | 0.956 [0.936, 0.974] | 0.950 [0.927, 0.969] | 195 |
| K-A__resnet18_ft__s0 | 0.958 [0.944, 0.969] | 0.957 [0.943, 0.967] | 535 |
| K-B__resnet18_ft__s0 | 0.982 [0.969, 0.992] | 0.982 [0.966, 0.992] | 332 |
| K-C__resnet18_ft__s0 | 0.933 [0.890, 0.964] | 0.933 [0.888, 0.965] | 188 |

## Kaggle-trained models: accuracy on test subsets by link to the training split

| protocol | model | subset | seeds | n | accuracy |
|---|---|---|---|---|---|
| K-A | resnet18_ft | duplicate/near-duplicate of a training image | 3 | 1016 | 0.997 |
| K-A | resnet18_ft | no detected link to training data | 3 | 199 | 0.688 |
| K-A | resnet18_ft | same patient as a training image (not a duplicate) | 3 | 386 | 0.977 |
| K-A | resnet18_ft | source: figshare_derived | 3 | 914 | 0.990 |
| K-A | resnet18_ft | source: non_figshare | 3 | 686 | 0.907 |
| K-B | resnet18_ft | no detected link to training data | 3 | 479 | 0.948 |
| K-B | resnet18_ft | same patient as a training image (not a duplicate) | 3 | 961 | 0.979 |
| K-B | resnet18_ft | source: figshare_derived | 3 | 968 | 0.979 |
| K-B | resnet18_ft | source: non_figshare | 3 | 472 | 0.948 |
| K-C | resnet18_ft | no detected link to training data | 3 | 1440 | 0.916 |
| K-C | resnet18_ft | source: figshare_derived | 3 | 969 | 0.918 |
| K-C | resnet18_ft | source: non_figshare | 3 | 471 | 0.912 |

## Shortcut baselines (no CNN)

| protocol | features | n_seeds | test_n | accuracy_mean | macro_f1_mean | chance_accuracy |
|---|---|---|---|---|---|---|
| F-P | intensity | 3 | 614 | 0.792 | 0.768 | 0.465 |
| F-P | metadata | 3 | 614 | 0.598 | 0.543 | 0.465 |
| F-P | thumb8 | 3 | 614 | 0.763 | 0.738 | 0.465 |
| F-R | intensity | 3 | 613 | 0.852 | 0.834 | 0.465 |
| F-R | metadata | 3 | 613 | 0.600 | 0.550 | 0.465 |
| F-R | thumb8 | 3 | 613 | 0.815 | 0.789 | 0.465 |
| F-X (trained F-P) | intensity | 3 | 394 | 0.266 | 0.235 | 0.769 |
| F-X (trained F-P) | metadata | 3 | 394 | 0.101 | 0.105 | 0.769 |
| F-X (trained F-P) | thumb8 | 3 | 394 | 0.273 | 0.229 | 0.769 |
| K-A | intensity | 3 | 1600 | 0.846 | 0.841 | 0.250 |
| K-A | metadata | 3 | 1600 | 0.658 | 0.648 | 0.250 |
| K-A | thumb8 | 3 | 1600 | 0.670 | 0.662 | 0.250 |
| K-A binary tumour-vs-none | metadata | 3 | 1600 | 0.933 | 0.917 | 0.750 |
| K-B | intensity | 3 | 1440 | 0.771 | 0.772 | 0.250 |
| K-B | metadata | 3 | 1440 | 0.681 | 0.679 | 0.250 |
| K-B | thumb8 | 3 | 1440 | 0.712 | 0.707 | 0.250 |
| K-C | intensity | 3 | 1440 | 0.726 | 0.727 | 0.250 |
| K-C | metadata | 3 | 1440 | 0.655 | 0.655 | 0.250 |
| K-C | thumb8 | 3 | 1440 | 0.679 | 0.673 | 0.250 |

## Grad-CAM vs expert tumour masks (Figshare patient-grouped test set)

| run | subset | n | mask_area_mean | energy_in_mask_mean | enrichment_median | pointing_game | iou_at_0.5_mean | centre_prior_energy_in_mask | centre_prior_pointing_game |
|---|---|---|---|---|---|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | all | 614 | 0.017 | 0.099 | 5.070 | 0.451 | 0.162 | 0.038 | 0.252 |
| F-P__efficientnet_b0_ft__s0 | correct | 584 | 0.018 | 0.101 | 5.120 | 0.457 | 0.165 | 0.039 | 0.257 |
| F-P__efficientnet_b0_ft__s0 | misclassified | 30 | 0.012 | 0.064 | 3.880 | 0.333 | 0.103 | 0.024 | 0.167 |
| F-P__efficientnet_b0_ft__s0 | class=glioma | 286 | 0.023 | 0.130 | 5.770 | 0.503 | 0.198 | 0.049 | 0.266 |
| F-P__efficientnet_b0_ft__s0 | class=meningioma | 141 | 0.019 | 0.130 | 7.050 | 0.738 | 0.236 | 0.038 | 0.149 |
| F-P__efficientnet_b0_ft__s0 | class=pituitary | 187 | 0.008 | 0.028 | 2.970 | 0.155 | 0.050 | 0.021 | 0.310 |
| F-P__resnet18_frozen__s0 | all | 614 | 0.017 | 0.034 | 2.150 | 0.231 | 0.053 | 0.038 | 0.252 |
| F-P__resnet18_frozen__s0 | correct | 539 | 0.018 | 0.036 | 2.190 | 0.241 | 0.057 | 0.038 | 0.264 |
| F-P__resnet18_frozen__s0 | misclassified | 75 | 0.017 | 0.021 | 1.610 | 0.160 | 0.026 | 0.035 | 0.173 |
| F-P__resnet18_frozen__s0 | class=glioma | 286 | 0.023 | 0.045 | 2.040 | 0.269 | 0.075 | 0.049 | 0.266 |
| F-P__resnet18_frozen__s0 | class=meningioma | 141 | 0.019 | 0.027 | 1.510 | 0.106 | 0.036 | 0.038 | 0.149 |
| F-P__resnet18_frozen__s0 | class=pituitary | 187 | 0.008 | 0.022 | 2.730 | 0.267 | 0.032 | 0.021 | 0.310 |
| F-P__resnet18_ft__s0 | all | 614 | 0.017 | 0.045 | 2.610 | 0.301 | 0.075 | 0.038 | 0.252 |
| F-P__resnet18_ft__s0 | correct | 585 | 0.018 | 0.046 | 2.620 | 0.309 | 0.077 | 0.038 | 0.256 |
| F-P__resnet18_ft__s0 | misclassified | 29 | 0.013 | 0.025 | 2.040 | 0.138 | 0.041 | 0.025 | 0.172 |
| F-P__resnet18_ft__s0 | class=glioma | 286 | 0.023 | 0.055 | 2.520 | 0.360 | 0.093 | 0.049 | 0.266 |
| F-P__resnet18_ft__s0 | class=meningioma | 141 | 0.019 | 0.054 | 2.950 | 0.340 | 0.095 | 0.038 | 0.149 |
| F-P__resnet18_ft__s0 | class=pituitary | 187 | 0.008 | 0.022 | 2.590 | 0.182 | 0.033 | 0.021 | 0.310 |
| F-P__smallcnn__s0 | all | 614 | 0.017 | 0.017 | 0.970 | 0.049 | 0.019 | 0.038 | 0.252 |
| F-P__smallcnn__s0 | correct | 465 | 0.017 | 0.017 | 1.110 | 0.054 | 0.020 | 0.037 | 0.254 |
| F-P__smallcnn__s0 | misclassified | 149 | 0.019 | 0.017 | 0.460 | 0.034 | 0.016 | 0.042 | 0.248 |
| F-P__smallcnn__s0 | class=glioma | 286 | 0.023 | 0.016 | 0.450 | 0.035 | 0.014 | 0.049 | 0.266 |
| F-P__smallcnn__s0 | class=meningioma | 141 | 0.019 | 0.022 | 1.120 | 0.028 | 0.023 | 0.038 | 0.149 |
| F-P__smallcnn__s0 | class=pituitary | 187 | 0.008 | 0.016 | 1.810 | 0.086 | 0.023 | 0.021 | 0.310 |

## Patient-level results (Figshare test sets; unit = patient)

Each test patient is scored once, by the mean of its slice probabilities (rule fixed a priori). Every Figshare patient has a single tumour type. Under F-R the same patients also appear in training, so F-R patient-level numbers remain leaky.

| protocol | model | n_seeds | patients | accuracy_mean | accuracy_sd | macro_f1_mean | macro_f1_sd |
|---|---|---|---|---|---|---|---|
| F-R | smallcnn | 3 | 195 | 0.959 | 0.005 | 0.959 | 0.004 |
| F-R | resnet18_frozen | 3 | 195 | 0.882 | 0.005 | 0.883 | 0.006 |
| F-R | resnet18_ft | 3 | 195 | 0.988 | 0.012 | 0.988 | 0.012 |
| F-R | efficientnet_b0_ft | 3 | 195 | 0.980 | 0.015 | 0.979 | 0.016 |
| F-P | smallcnn | 3 | 47 | 0.871 | 0.059 | 0.877 | 0.057 |
| F-P | resnet18_frozen | 3 | 47 | 0.900 | 0.024 | 0.904 | 0.022 |
| F-P | resnet18_ft | 3 | 47 | 0.943 | 0.026 | 0.943 | 0.025 |
| F-P | efficientnet_b0_ft | 3 | 47 | 0.943 | 0.013 | 0.945 | 0.010 |

Seed-0 runs with 95 % patient-bootstrap CIs:

| run | patients | accuracy [95% CI] | macro-F1 [95% CI] | sensitivity glioma / meningioma / pituitary | specificity glioma / meningioma / pituitary |
|---|---|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | 46 | 0.935 [0.848, 1.000] | 0.940 [0.865, 1.000] | 1.00 [1.00, 1.00] / 0.81 [0.60, 1.00] / 1.00 [1.00, 1.00] | 0.89 [0.77, 1.00] / 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] |
| F-P__resnet18_frozen__s0 | 46 | 0.913 [0.826, 0.978] | 0.913 [0.817, 0.980] | 1.00 [1.00, 1.00] / 0.75 [0.50, 0.94] / 1.00 [1.00, 1.00] | 0.89 [0.76, 1.00] / 1.00 [1.00, 1.00] / 0.97 [0.91, 1.00] |
| F-P__resnet18_ft__s0 | 46 | 0.913 [0.826, 0.978] | 0.913 [0.822, 0.981] | 1.00 [1.00, 1.00] / 0.75 [0.53, 0.95] / 1.00 [1.00, 1.00] | 0.89 [0.77, 1.00] / 1.00 [1.00, 1.00] / 0.97 [0.91, 1.00] |
| F-P__smallcnn__s0 | 46 | 0.804 [0.696, 0.913] | 0.813 [0.691, 0.914] | 0.67 [0.45, 0.88] / 1.00 [1.00, 1.00] / 0.75 [0.50, 1.00] | 1.00 [1.00, 1.00] / 0.70 [0.53, 0.86] / 1.00 [1.00, 1.00] |
| F-R__efficientnet_b0_ft__s0 | 195 | 0.995 [0.979, 1.000] | 0.995 [0.981, 1.000] | 0.99 [0.95, 1.00] / 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 0.99 [0.97, 1.00] / 1.00 [1.00, 1.00] |
| F-R__resnet18_frozen__s0 | 195 | 0.882 [0.836, 0.923] | 0.882 [0.835, 0.922] | 0.86 [0.78, 0.93] / 0.82 [0.72, 0.91] / 0.97 [0.91, 1.00] | 0.93 [0.88, 0.97] / 0.92 [0.87, 0.96] / 0.97 [0.94, 0.99] |
| F-R__resnet18_ft__s0 | 195 | 0.995 [0.985, 1.000] | 0.994 [0.981, 1.000] | 1.00 [1.00, 1.00] / 0.98 [0.94, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] / 0.99 [0.98, 1.00] |
| F-R__smallcnn__s0 | 195 | 0.964 [0.938, 0.990] | 0.963 [0.932, 0.988] | 0.95 [0.90, 0.99] / 0.96 [0.91, 1.00] / 0.98 [0.94, 1.00] | 1.00 [1.00, 1.00] / 0.96 [0.93, 0.99] / 0.99 [0.96, 1.00] |

## Class-wise slice-level metrics, seed-0 runs (95 % cluster-bootstrap CIs)

Clusters: patients (F-P, F-R), leak groups (K-A/K-B/K-C, F-X). One-vs-rest; AP = average precision (PR-AUC).

| run | cohort | class | n | sensitivity | specificity | PPV | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | F-P | glioma | 286 | 0.997 [0.987, 1.000] | 0.924 [0.844, 0.976] | 0.919 [0.809, 0.977] | 0.993 [0.982, 0.999] | 0.992 [0.972, 0.999] |
| F-P__efficientnet_b0_ft__s0 | F-P | meningioma | 141 | 0.830 [0.648, 0.948] | 0.996 [0.986, 1.000] | 0.983 [0.930, 1.000] | 0.984 [0.957, 0.999] | 0.967 [0.896, 0.997] |
| F-P__efficientnet_b0_ft__s0 | F-P | pituitary | 187 | 0.973 [0.921, 1.000] | 0.993 [0.984, 1.000] | 0.984 [0.956, 1.000] | 0.998 [0.995, 1.000] | 0.997 [0.990, 1.000] |
| F-P__efficientnet_b0_ft__s0 | F-X | glioma | 64 | 0.375 [0.267, 0.492] | 0.958 [0.935, 0.979] | 0.632 [0.484, 0.784] | 0.811 [0.746, 0.869] | 0.526 [0.411, 0.655] |
| F-P__efficientnet_b0_ft__s0 | F-X | meningioma | 303 | 0.832 [0.787, 0.874] | 0.813 [0.731, 0.894] | 0.937 [0.905, 0.965] | 0.905 [0.868, 0.936] | 0.968 [0.952, 0.981] |
| F-P__efficientnet_b0_ft__s0 | F-X | pituitary | 27 | 0.926 [0.821, 1.000] | 0.831 [0.791, 0.869] | 0.287 [0.192, 0.393] | 0.961 [0.935, 0.984] | 0.746 [0.593, 0.871] |
| F-P__resnet18_frozen__s0 | F-P | glioma | 286 | 0.941 [0.896, 0.984] | 0.896 [0.817, 0.957] | 0.888 [0.763, 0.959] | 0.982 [0.963, 0.995] | 0.980 [0.950, 0.994] |
| F-P__resnet18_frozen__s0 | F-P | meningioma | 141 | 0.738 [0.591, 0.867] | 0.928 [0.892, 0.962] | 0.754 [0.553, 0.893] | 0.936 [0.890, 0.969] | 0.828 [0.671, 0.925] |
| F-P__resnet18_frozen__s0 | F-P | pituitary | 187 | 0.888 [0.809, 0.957] | 0.984 [0.969, 0.994] | 0.960 [0.902, 0.988] | 0.991 [0.980, 0.997] | 0.980 [0.950, 0.994] |
| F-P__resnet18_frozen__s0 | F-X | glioma | 64 | 0.531 [0.400, 0.660] | 0.721 [0.669, 0.769] | 0.270 [0.192, 0.350] | 0.696 [0.623, 0.767] | 0.351 [0.246, 0.477] |
| F-P__resnet18_frozen__s0 | F-X | meningioma | 303 | 0.449 [0.391, 0.502] | 0.824 [0.743, 0.899] | 0.895 [0.844, 0.940] | 0.784 [0.728, 0.839] | 0.907 [0.870, 0.942] |
| F-P__resnet18_frozen__s0 | F-X | pituitary | 27 | 1.000 [1.000, 1.000] | 0.757 [0.711, 0.803] | 0.233 [0.160, 0.308] | 0.966 [0.939, 0.989] | 0.782 [0.631, 0.907] |
| F-P__resnet18_ft__s0 | F-P | glioma | 286 | 0.997 [0.987, 1.000] | 0.933 [0.853, 0.986] | 0.928 [0.822, 0.986] | 0.994 [0.984, 1.000] | 0.992 [0.975, 1.000] |
| F-P__resnet18_ft__s0 | F-P | meningioma | 141 | 0.851 [0.661, 0.973] | 0.989 [0.975, 1.000] | 0.960 [0.878, 1.000] | 0.977 [0.943, 0.998] | 0.956 [0.865, 0.995] |
| F-P__resnet18_ft__s0 | F-P | pituitary | 187 | 0.963 [0.913, 1.000] | 0.995 [0.988, 1.000] | 0.989 [0.964, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.995, 1.000] |
| F-P__resnet18_ft__s0 | F-X | glioma | 64 | 0.344 [0.233, 0.463] | 0.918 [0.890, 0.946] | 0.449 [0.318, 0.592] | 0.770 [0.697, 0.839] | 0.418 [0.314, 0.556] |
| F-P__resnet18_ft__s0 | F-X | meningioma | 303 | 0.789 [0.741, 0.836] | 0.747 [0.655, 0.846] | 0.912 [0.878, 0.948] | 0.868 [0.830, 0.906] | 0.956 [0.936, 0.972] |
| F-P__resnet18_ft__s0 | F-X | pituitary | 27 | 0.815 [0.667, 0.957] | 0.834 [0.795, 0.874] | 0.265 [0.174, 0.363] | 0.930 [0.888, 0.968] | 0.661 [0.491, 0.810] |
| F-P__smallcnn__s0 | F-P | glioma | 286 | 0.647 [0.525, 0.757] | 0.988 [0.964, 1.000] | 0.979 [0.929, 1.000] | 0.954 [0.903, 0.983] | 0.956 [0.892, 0.985] |
| F-P__smallcnn__s0 | F-P | meningioma | 141 | 0.993 [0.979, 1.000] | 0.698 [0.604, 0.796] | 0.495 [0.308, 0.673] | 0.937 [0.891, 0.969] | 0.777 [0.580, 0.914] |
| F-P__smallcnn__s0 | F-P | pituitary | 187 | 0.749 [0.574, 0.896] | 0.995 [0.989, 1.000] | 0.986 [0.952, 1.000] | 0.983 [0.961, 0.998] | 0.969 [0.910, 0.994] |
| F-P__smallcnn__s0 | F-X | glioma | 64 | 0.125 [0.047, 0.208] | 0.982 [0.966, 0.994] | 0.571 [0.286, 0.824] | 0.428 [0.347, 0.510] | 0.237 [0.152, 0.336] |
| F-P__smallcnn__s0 | F-X | meningioma | 303 | 0.627 [0.570, 0.684] | 0.824 [0.740, 0.900] | 0.922 [0.881, 0.957] | 0.782 [0.724, 0.828] | 0.924 [0.894, 0.948] |
| F-P__smallcnn__s0 | F-X | pituitary | 27 | 0.926 [0.821, 1.000] | 0.594 [0.540, 0.647] | 0.144 [0.094, 0.198] | 0.887 [0.829, 0.940] | 0.346 [0.211, 0.543] |
| F-R__efficientnet_b0_ft__s0 | F-R | glioma | 285 | 0.993 [0.981, 1.000] | 0.988 [0.974, 0.997] | 0.986 [0.970, 0.997] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] |
| F-R__efficientnet_b0_ft__s0 | F-R | meningioma | 142 | 0.951 [0.912, 0.982] | 0.994 [0.985, 1.000] | 0.978 [0.951, 1.000] | 0.999 [0.999, 1.000] | 0.998 [0.994, 1.000] |
| F-R__efficientnet_b0_ft__s0 | F-R | pituitary | 186 | 0.995 [0.982, 1.000] | 0.993 [0.983, 1.000] | 0.984 [0.959, 1.000] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] |
| F-R__resnet18_frozen__s0 | F-R | glioma | 285 | 0.881 [0.829, 0.922] | 0.930 [0.895, 0.958] | 0.916 [0.868, 0.952] | 0.970 [0.954, 0.982] | 0.969 [0.949, 0.983] |
| F-R__resnet18_frozen__s0 | F-R | meningioma | 142 | 0.761 [0.679, 0.828] | 0.907 [0.876, 0.937] | 0.711 [0.603, 0.806] | 0.927 [0.899, 0.952] | 0.767 [0.660, 0.856] |
| F-R__resnet18_frozen__s0 | F-R | pituitary | 186 | 0.909 [0.863, 0.950] | 0.958 [0.931, 0.979] | 0.904 [0.836, 0.955] | 0.985 [0.975, 0.993] | 0.957 [0.917, 0.986] |
| F-R__resnet18_ft__s0 | F-R | glioma | 285 | 0.993 [0.981, 1.000] | 0.997 [0.989, 1.000] | 0.996 [0.987, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| F-R__resnet18_ft__s0 | F-R | meningioma | 142 | 0.972 [0.939, 0.994] | 0.994 [0.986, 1.000] | 0.979 [0.949, 1.000] | 0.994 [0.981, 1.000] | 0.993 [0.979, 1.000] |
| F-R__resnet18_ft__s0 | F-R | pituitary | 186 | 0.995 [0.982, 1.000] | 0.993 [0.983, 1.000] | 0.984 [0.959, 1.000] | 0.998 [0.994, 1.000] | 0.993 [0.975, 1.000] |
| F-R__smallcnn__s0 | F-R | glioma | 285 | 0.965 [0.939, 0.985] | 0.982 [0.964, 0.997] | 0.979 [0.956, 0.996] | 0.998 [0.997, 1.000] | 0.998 [0.996, 1.000] |
| F-R__smallcnn__s0 | F-R | meningioma | 142 | 0.923 [0.875, 0.966] | 0.966 [0.947, 0.982] | 0.891 [0.816, 0.944] | 0.989 [0.979, 0.996] | 0.975 [0.951, 0.989] |
| F-R__smallcnn__s0 | F-R | pituitary | 186 | 0.968 [0.937, 0.994] | 0.988 [0.975, 0.998] | 0.973 [0.939, 0.995] | 0.997 [0.994, 1.000] | 0.992 [0.980, 0.999] |
| K-A__resnet18_ft__s0 | K-A | glioma | 400 | 0.840 [0.786, 0.882] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.966 [0.949, 0.979] | 0.954 [0.928, 0.972] |
| K-A__resnet18_ft__s0 | K-A | meningioma | 400 | 0.995 [0.987, 1.000] | 0.963 [0.948, 0.975] | 0.900 [0.867, 0.931] | 0.995 [0.991, 0.997] | 0.980 [0.965, 0.992] |
| K-A__resnet18_ft__s0 | K-A | notumor | 400 | 1.000 [1.000, 1.000] | 0.981 [0.970, 0.989] | 0.946 [0.909, 0.970] | 0.999 [0.998, 1.000] | 0.997 [0.991, 1.000] |
| K-A__resnet18_ft__s0 | K-A | pituitary | 400 | 0.995 [0.986, 1.000] | 0.999 [0.997, 1.000] | 0.997 [0.992, 1.000] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] |
| K-B__resnet18_ft__s0 | K-B | glioma | 360 | 0.981 [0.958, 0.997] | 0.995 [0.989, 1.000] | 0.986 [0.968, 1.000] | 0.998 [0.995, 1.000] | 0.996 [0.989, 1.000] |
| K-B__resnet18_ft__s0 | K-B | meningioma | 360 | 0.983 [0.964, 0.997] | 0.995 [0.989, 1.000] | 0.986 [0.966, 1.000] | 0.999 [0.998, 1.000] | 0.998 [0.993, 1.000] |
| K-B__resnet18_ft__s0 | K-B | notumor | 360 | 0.981 [0.941, 1.000] | 0.991 [0.978, 0.998] | 0.972 [0.916, 0.996] | 0.999 [0.997, 1.000] | 0.996 [0.985, 1.000] |
| K-B__resnet18_ft__s0 | K-B | pituitary | 360 | 0.983 [0.945, 1.000] | 0.994 [0.986, 1.000] | 0.983 [0.955, 1.000] | 1.000 [0.998, 1.000] | 0.999 [0.995, 1.000] |
| K-C__resnet18_ft__s0 | K-C | glioma | 360 | 0.906 [0.836, 0.956] | 0.992 [0.983, 0.999] | 0.973 [0.930, 0.995] | 0.994 [0.987, 0.998] | 0.986 [0.963, 0.996] |
| K-C__resnet18_ft__s0 | K-C | meningioma | 360 | 0.989 [0.969, 1.000] | 0.927 [0.871, 0.967] | 0.818 [0.667, 0.921] | 0.993 [0.984, 0.997] | 0.979 [0.947, 0.994] |
| K-C__resnet18_ft__s0 | K-C | notumor | 360 | 0.992 [0.976, 1.000] | 0.992 [0.978, 1.000] | 0.975 [0.921, 1.000] | 0.994 [0.984, 1.000] | 0.985 [0.940, 1.000] |
| K-C__resnet18_ft__s0 | K-C | pituitary | 360 | 0.844 [0.676, 0.949] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.992 [0.977, 1.000] | 0.985 [0.945, 1.000] |

## F-X source-shift stress test, seed-0 F-P models (95 % CIs over leak groups)

Not an independent clinical test: non-Figshare images from the same Kaggle compilation, unverified labels, skewed classes. Patient IDs do not exist for these images.

| run | n | clusters | accuracy [95% CI] | macro-F1 [95% CI] | ECE |
|---|---|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | 394 | 394 | 0.764 [0.721, 0.807] | 0.597 [0.534, 0.658] | 0.172 |
| F-P__resnet18_frozen__s0 | 394 | 394 | 0.500 [0.452, 0.548] | 0.444 [0.392, 0.499] | 0.196 |
| F-P__resnet18_ft__s0 | 394 | 394 | 0.718 [0.675, 0.764] | 0.545 [0.483, 0.607] | 0.208 |
| F-P__smallcnn__s0 | 394 | 394 | 0.566 [0.513, 0.614] | 0.400 [0.347, 0.451] | 0.298 |

## BD-X: BDNeuro-MRI v9 — audit and descriptive analysis (NOT an external test)

Audit: 5208 of 5941 images duplicate Figshare or Kaggle v2 images (3322 pixel-identical). BD-X was therefore withdrawn as an independent-source test (docs/EXTERNAL_BDNEURO.md). The pre-specified evaluation was run once on the 632 remaining tumour images (616 duplicate-group clusters; no patient IDs; origin unverified — see the audit).

| run | n | accuracy [95% CI] | macro-F1 [95% CI] | no-tumour images named as a tumour | median top score on no-tumour images |
|---|---|---|---|---|---|
| F-P__resnet18_ft__s0 | 632 | 0.938 [0.918, 0.956] | 0.925 [0.900, 0.947] | 101/101 | 0.98 |
| F-P__smallcnn__s0 | 632 | 0.676 [0.638, 0.711] | 0.659 [0.619, 0.696] | 101/101 | 0.92 |
| F-P__resnet18_frozen__s0 | 632 | 0.829 [0.799, 0.858] | 0.799 [0.763, 0.831] | 101/101 | 0.72 |
| F-P__efficientnet_b0_ft__s0 | 632 | 0.948 [0.928, 0.967] | 0.939 [0.916, 0.961] | 101/101 | 0.94 |

## Grad-CAM sanity checks (Adebayo et al. 2018) on F-P seed-0 validation images

Similarity of each randomised model's Grad-CAM to the trained model's (target = trained model's predicted class). Values near 1 would mean the map does not depend on those weights.

| run | randomisation | stage | images | Spearman median | SSIM median | energy in mask | pointing game |
|---|---|---|---|---|---|---|---|
| F-P__efficientnet_b0_ft__s0 | trained | none | 492 | 1.0 | 1.0 | 0.099 | 0.4654 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to classifier | 492 | 0.0979 | 0.2783 | 0.0453 | 0.1748 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.8 | 492 | 0.0742 | 0.2878 | 0.0222 | 0.0711 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.7 | 492 | 0.0399 | 0.3128 | 0.0213 | 0.0691 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.6 | 492 | 0.3605 | 0.3165 | 0.027 | 0.1179 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.5 | 492 | 0.1039 | 0.3093 | 0.0197 | 0.0528 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.4 | 492 | 0.1064 | 0.2945 | 0.0204 | 0.0467 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.3 | 492 | 0.095 | 0.3047 | 0.022 | 0.0793 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.2 | 492 | 0.1185 | 0.3455 | 0.0191 | 0.063 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.1 | 492 | 0.1568 | 0.2879 | 0.01 | 0.0325 |
| F-P__efficientnet_b0_ft__s0 | cascading | up to features.0 | 492 | -0.1298 | 0.3122 | 0.0054 | 0.0102 |
| F-P__efficientnet_b0_ft__s0 | independent | classifier | 492 | 0.0979 | 0.2783 | 0.0453 | 0.1748 |
| F-P__efficientnet_b0_ft__s0 | independent | features.8 | 492 | 0.0444 | 0.3144 | 0.0285 | 0.1057 |
| F-P__efficientnet_b0_ft__s0 | independent | features.7 | 492 | 0.0379 | 0.2695 | 0.0155 | 0.0711 |
| F-P__efficientnet_b0_ft__s0 | independent | features.6 | 492 | -0.5479 | 0.1705 | 0.0156 | 0.0163 |
| F-P__efficientnet_b0_ft__s0 | independent | features.5 | 492 | -0.304 | 0.3294 | 0.0062 | 0.0813 |
| F-P__efficientnet_b0_ft__s0 | independent | features.4 | 492 | -0.112 | 0.2565 | 0.0092 | 0.061 |
| F-P__efficientnet_b0_ft__s0 | independent | features.3 | 492 | -0.4031 | 0.1838 | 0.011 | 0.0386 |
| F-P__efficientnet_b0_ft__s0 | independent | features.2 | 492 | -0.3051 | 0.2375 | 0.0112 | 0.0366 |
| F-P__efficientnet_b0_ft__s0 | independent | features.1 | 492 | -0.078 | 0.2359 | 0.0116 | 0.0183 |
| F-P__efficientnet_b0_ft__s0 | independent | features.0 | 492 | -0.0906 | 0.1767 | 0.0119 | 0.0427 |
| F-P__resnet18_frozen__s0 | trained | none | 492 | 1.0 | 1.0 | 0.0325 | 0.2053 |
| F-P__resnet18_frozen__s0 | cascading | up to fc | 492 | 0.0808 | 0.2241 | 0.025 | 0.0671 |
| F-P__resnet18_frozen__s0 | cascading | up to layer4 | 492 | -0.1035 | 0.3079 | 0.0127 | 0.0183 |
| F-P__resnet18_frozen__s0 | cascading | up to layer3 | 492 | -0.0724 | 0.2654 | 0.0155 | 0.0264 |
| F-P__resnet18_frozen__s0 | cascading | up to layer2 | 492 | -0.0023 | 0.1174 | 0.0083 | 0.0305 |
| F-P__resnet18_frozen__s0 | cascading | up to layer1 | 492 | -0.3575 | 0.1309 | 0.0037 | 0.0102 |
| F-P__resnet18_frozen__s0 | cascading | up to stem | 492 | -0.4278 | 0.1046 | 0.0045 | 0.0061 |
| F-P__resnet18_frozen__s0 | independent | fc | 492 | 0.0808 | 0.2241 | 0.025 | 0.0671 |
| F-P__resnet18_frozen__s0 | independent | layer4 | 492 | 0.213 | 0.2417 | 0.015 | 0.0325 |
| F-P__resnet18_frozen__s0 | independent | layer3 | 492 | 0.1183 | 0.1998 | 0.0071 | 0.0102 |
| F-P__resnet18_frozen__s0 | independent | layer2 | 492 | 0.1255 | 0.1334 | 0.0087 | 0.0224 |
| F-P__resnet18_frozen__s0 | independent | layer1 | 492 | -0.2451 | 0.3745 | 0.0139 | 0.0224 |
| F-P__resnet18_frozen__s0 | independent | stem | 492 | -0.1461 | 0.151 | 0.0185 | 0.061 |
| F-P__resnet18_ft__s0 | trained | none | 492 | 1.0 | 1.0 | 0.0472 | 0.3272 |
| F-P__resnet18_ft__s0 | cascading | up to fc | 492 | -0.0388 | 0.2228 | 0.0154 | 0.0427 |
| F-P__resnet18_ft__s0 | cascading | up to layer4 | 492 | -0.2139 | 0.2701 | 0.0094 | 0.0142 |
| F-P__resnet18_ft__s0 | cascading | up to layer3 | 492 | 0.0713 | 0.2657 | 0.0187 | 0.0528 |
| F-P__resnet18_ft__s0 | cascading | up to layer2 | 492 | -0.0261 | 0.0696 | 0.0078 | 0.0163 |
| F-P__resnet18_ft__s0 | cascading | up to layer1 | 492 | -0.1319 | 0.0806 | 0.0065 | 0.0142 |
| F-P__resnet18_ft__s0 | cascading | up to stem | 492 | -0.3499 | 0.0653 | 0.0026 | 0.0 |
| F-P__resnet18_ft__s0 | independent | fc | 492 | -0.0388 | 0.2228 | 0.0154 | 0.0427 |
| F-P__resnet18_ft__s0 | independent | layer4 | 492 | 0.1176 | 0.3561 | 0.0146 | 0.0488 |
| F-P__resnet18_ft__s0 | independent | layer3 | 492 | 0.4392 | 0.2857 | 0.0179 | 0.0549 |
| F-P__resnet18_ft__s0 | independent | layer2 | 492 | -0.3035 | 0.14 | 0.0061 | 0.0305 |
| F-P__resnet18_ft__s0 | independent | layer1 | 492 | 0.0454 | 0.3334 | 0.0142 | 0.0224 |
| F-P__resnet18_ft__s0 | independent | stem | 492 | 0.0901 | 0.332 | 0.0158 | 0.0264 |
| F-P__smallcnn__s0 | trained | none | 492 | 1.0 | 1.0 | 0.0191 | 0.0752 |
| F-P__smallcnn__s0 | cascading | up to classifier | 492 | 0.6716 | 0.6246 | 0.0295 | 0.1138 |
| F-P__smallcnn__s0 | cascading | up to features.4 | 492 | -0.0742 | 0.2606 | 0.0152 | 0.0467 |
| F-P__smallcnn__s0 | cascading | up to features.3 | 492 | -0.0902 | 0.1626 | 0.0065 | 0.0041 |
| F-P__smallcnn__s0 | cascading | up to features.2 | 492 | -0.2712 | 0.1671 | 0.0093 | 0.0061 |
| F-P__smallcnn__s0 | cascading | up to features.1 | 492 | -0.162 | 0.163 | 0.0073 | 0.0061 |
| F-P__smallcnn__s0 | cascading | up to features.0 | 492 | 0.1124 | 0.163 | 0.0063 | 0.0 |
| F-P__smallcnn__s0 | independent | classifier | 492 | 0.6716 | 0.6246 | 0.0295 | 0.1138 |
| F-P__smallcnn__s0 | independent | features.4 | 492 | -0.1658 | 0.3 | 0.0126 | 0.0081 |
| F-P__smallcnn__s0 | independent | features.3 | 492 | 0.1569 | 0.0802 | 0.0022 | 0.0 |
| F-P__smallcnn__s0 | independent | features.2 | 492 | 0.3981 | 0.5544 | 0.0166 | 0.0 |
| F-P__smallcnn__s0 | independent | features.1 | 492 | -0.1957 | 0.126 | 0.0079 | 0.0061 |
| F-P__smallcnn__s0 | independent | features.0 | 492 | -0.4697 | 0.0802 | 0.002 | 0.0 |

Label randomisation: ResNet-18 fine-tuned on permuted F-P seed-0 training labels for 10 epochs (train accuracy on its random labels 0.977; validation accuracy on true labels 0.346). On 492 validation images, Spearman between its maps and the real model's: median 0.429 (own predicted class), 0.1152 (same class as the real model).

| model | energy in mask | enrichment (median) | pointing game | IoU@0.5 |
|---|---|---|---|---|
| real | 0.0472 | 2.56 | 0.3272 | 0.0783 |
| random_labels | 0.0315 | 1.9 | 0.0833 | 0.0384 |
| centre_prior | 0.0391 | 2.3 | 0.2907 | 0.062 |

## Integrity verification (`mritrust verify`)

- split files match SHA256SUMS: True (16 files)
- patient/duplicate groups never cross partitions in F-P, K-B, K-C: True
- every run evaluated exactly the committed val/test partitions: True (33 runs)

## Figures

![protocol_comparison.png](protocol_comparison.png)
![confusion_resnet18_ft_seed0.png](confusion_resnet18_ft_seed0.png)
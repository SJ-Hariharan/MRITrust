# Research references and the engineering decisions they support

Primary papers and official documentation behind MRITrust's design. Each entry says **what was
taken from it and where in the code it shows up**. Dataset-specific sources (Figshare, Kaggle v2,
BRISC, BDNeuro-MRI, TCIA collections) and the earlier leakage audits are documented with access
dates and verification status in [RESEARCH_NOTES.md](RESEARCH_NOTES.md); they are not repeated here.
Nothing on this page is a result of this project.

## Data leakage, grouping and shortcut learning

| Source | Decision it supports |
|---|---|
| Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 2023 (arXiv:2207.07048) | Treat duplicates, patient overlap and preprocessing fitted on test data as leakage; checklist used for the split design (`data/split.py`) and the fixed, fit-free preprocessing. |
| Roberts M, et al. Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. *Nature Machine Intelligence* 3, 2021 | Composite "Frankenstein" datasets and source confounding: motivated the Kaggle v2 provenance linkage and the source-shift (F-X) stress test. |
| Zech JR, et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLoS Medicine* 15(11), 2018 | Models learn hospital/source signatures: shortcut baselines on metadata, intensity and 8×8 thumbnails (`evaluation/shortcut_analysis.py`). |
| Geirhos R, et al. Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2, 2020 (arXiv:2004.07780) | Test for shortcuts explicitly instead of trusting accuracy; border/background attribution checks (`reliability/xai_checks.py`). |
| DeGrave AJ, Janizek JD, Lee S-I. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence* 3, 2021 | Use attribution to look for off-anatomy evidence, and validate across sources rather than within one. |
| Bussola N, et al. AI slipping on tiles: data leakage in digital pathology. ICPR Workshops 2021 (arXiv:1909.06539) | Group-level (patient) splitting even when images look distinct; the F-R vs F-P comparison reproduces this effect on MRI. |
| Earlier audits of the Kaggle dataset (PMC13761405; leon2378/brain-tumor-detection) — see RESEARCH_NOTES §1–2 | Near-duplicate criterion (pHash ≤ 8 and NCC ≥ 0.95 over 8 dihedral transforms) and the Kaggle→Figshare patient linkage (`data/audit.py`). |

## Calibration and selective prediction

| Source | Decision it supports |
|---|---|
| Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. ICML 2017 (arXiv:1706.04599) | Temperature scaling with one scalar fitted on validation NLL; it never changes the predicted class (`reliability/calibration.py`, tested). |
| Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. AAAI 2015 | Expected Calibration Error with equal-width bins (15 bins, top-label) — `evaluation/metrics.expected_calibration_error`. |
| Nixon J, et al. Measuring calibration in deep learning. CVPR Workshops 2019 (arXiv:1904.01685); Kumar A, Liang P, Ma T. Verified uncertainty calibration. NeurIPS 2019 (arXiv:1909.10155) | Binned ECE is biased with few samples per bin: NLL and Brier score are reported alongside ECE, and ECE is never the only calibration evidence. |
| Brier GW. Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78, 1950 | Brier score as a proper scoring rule. |
| Geifman Y, El-Yaniv R. Selective classification for deep neural networks. NeurIPS 2017 (arXiv:1705.08500) | Abstain below a confidence threshold chosen on validation for a target selective risk; report risk–coverage curves and AURC (`choose_threshold`, `risk_coverage`). |
| Ovadia Y, et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. NeurIPS 2019 (arXiv:1906.02530) | Calibration fitted in-distribution degrades under shift: the app states that thresholds are validated only on the same source, and calibration is reported on held-out test, not only on validation. |

## Out-of-distribution detection

| Source | Decision it supports |
|---|---|
| Hendrycks D, Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR 2017 (arXiv:1610.02136) | Maximum softmax probability as the baseline OOD score (`reliability/ood.logit_scores`). |
| Lee K, Lee K, Lee H, Shin J. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS 2018 (arXiv:1807.03888) | Deployed detector: class-conditional Gaussians with a tied covariance on the penultimate embedding (Mahalanobis distance), without input pre-processing or layer ensembles (`MahalanobisModel`). |
| Ledoit O, Wolf M. A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Analysis* 88, 2004 | Shrinkage covariance: 1,280-dimensional EfficientNet features from ~2,000 training slices would give a singular sample covariance. |
| Liu W, Wang X, Owens J, Li Y. Energy-based out-of-distribution detection. NeurIPS 2020 (arXiv:2010.03759) | Energy score, evaluated for comparison. |
| Yang J, Zhou K, Li Y, Liu Z. Generalized out-of-distribution detection: a survey. *IJCV* 2024 (arXiv:2110.11334) | Separate semantic shift (no-tumour slices, a class the model lacks) from covariate shift (other sources, corruptions); report each OOD set separately and fix the threshold on in-distribution validation data only. |

## Explainability

| Source | Decision it supports |
|---|---|
| Selvaraju RR, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV 2017 (arXiv:1610.02391) | Grad-CAM at the last convolutional stage; the map is computed for the reported or user-chosen class from the same forward pass (`evaluation/explainability.GradCAM`, checked against a hand computation). |
| Adebayo J, et al. Sanity checks for saliency maps. NeurIPS 2018 (arXiv:1810.03292) | Cascading/independent parameter randomisation and label randomisation (`evaluation/sanity_checks.py`). |
| Zhang J, et al. Top-down neural attention by excitation backprop. *IJCV* 126, 2018 | Pointing-game metric with a tolerance for comparing maps with expert masks (`mask_agreement`). |
| Saporta A, et al. Benchmarking saliency methods for chest X-ray interpretation. *Nature Machine Intelligence* 4, 2022 | Saliency maps localise pathology worse than radiologists: Grad-CAM is presented as an attribution, never as a tumour outline, and compared with a centre-prior baseline. |
| Kindermans P-J, et al. The (un)reliability of saliency methods. 2019 (arXiv:1711.00867); Ghorbani A, Abid A, Zou J. Interpretation of neural networks is fragile. AAAI 2019 | Perturbation-stability check of the maps (`xai_checks.py`). |

## Reporting and evaluation

| Source | Decision it supports |
|---|---|
| CLAIM 2024 (Tejani et al., *Radiology: AI* 2024) and TRIPOD+AI (Collins et al., *BMJ* 2024) — details in RESEARCH_NOTES §7 | Report data partitioning, clustering, per-class performance, CIs, calibration and limitations; items that cannot be met are listed in the limitation register. |
| Field CA, Welsh AH. Bootstrapping clustered data. *JRSS B* 69, 2007 | Confidence intervals resample patients (clusters), not slices (`cluster_bootstrap`). |
| Mitchell M, et al. Model cards for model reporting. FAT* 2019; Gebru T, et al. Datasheets for datasets. *CACM* 64(12), 2021 | `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md` and the machine-readable `artifacts/model_manifest.json`. |
| Cheng J, et al. *PLoS ONE* 10(10), 2015 and 11(6), 2016 | Primary dataset, label codes and patient IDs. |
| Tan M, Le Q. EfficientNet. ICML 2019; He K, et al. Deep residual learning. CVPR 2016 | Candidate architectures, ImageNet initialisation from torchvision. |

## Tools: used, and deliberately not used

| Tool | Status | Reason |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch), [TorchVision](https://github.com/pytorch/vision) | used | models, ImageNet weights, `transforms.v2`; CPU/MPS/CUDA. |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | used | metrics, grouped stratified splitting, Ledoit-Wolf covariance. |
| [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) | not used | Grad-CAM is ~40 lines and tested against a hand computation; the package pulls in OpenCV for the inference app. |
| [Captum](https://github.com/pytorch/captum) | not used | only Grad-CAM is needed; adding a second attribution library would not answer an open question here. |
| [TorchMetrics](https://github.com/Lightning-AI/torchmetrics) | not used | evaluation runs on saved NumPy predictions; scikit-learn covers it and its numbers are tested. |
| [MONAI](https://github.com/Project-MONAI/MONAI) | not used | inputs are 2-D 8-bit slices with no spatial metadata; MONAI's 3-D/NIfTI transforms are not needed. A volumetric extension would adopt it. |
| [NiBabel](https://github.com/nipy/nibabel) | not used | no NIfTI/DICOM volumes in the datasets used. |
| [MRIQC](https://github.com/nipreps/mriqc) | not used | MRIQC computes image-quality metrics for BIDS 3-D/4-D acquisitions; it cannot run on curated 2-D PNG slices. The app's input checks are lightweight heuristics and are labelled as such. |
| [TCIA](https://www.cancerimagingarchive.net/) | searched | candidate external cohorts (UCSF-PDGM, BraTS-MEN, REMBRANDT) are single-tumour-type or 3-D multi-sequence, so they cannot test a 3-class 2-D slice classifier without a new labelling protocol (RESEARCH_NOTES §8, DATASET_DECISION). |

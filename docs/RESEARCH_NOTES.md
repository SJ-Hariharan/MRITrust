# Research report: brain-MRI datasets and leakage audits (checked 2026-11-25)

Legend: [V] verified at the cited URL. [M] method-dependent. [U] UNVERIFIED.
Note: WebFetch returns a model summary of each page, not raw text. Items marked [V-API] were read directly from the raw API response via curl.

## 1. Paper (PMC13761405) https://pmc.ncbi.nlm.nih.gov/articles/PMC13761405/
- [V] Dataset: Kaggle Brain Tumor MRI Dataset **Version 2** (released 13 Feb 2026, downloaded 28 Sep 2026), DOI 10.34740/KAGGLE/DSV/2645886. It has 7,200 JPEGs: 5,600 train (1,400 per class) and 1,600 test (400 per class).
- [V] Exact duplicates: MD5 of the decoded 8-bit grayscale pixel array.
- [V] Near-duplicates, original audit: 64-bit pHash with Hamming distance <= 8, confirmed by NCC >= 0.95 on 64x64 thumbnails.
- [V] Revised audit: same thresholds, applied after each of the 8 rotations/reflections. Sensitivity was swept over Hamming 4-14 and NCC 0.90-0.98. Precision was checked on 130 sampled pairs, with a lower bound of 97.2%.
- [V] Original audit: 385 exact pairs and 6,162 near pairs, of which 2,347 crossed the train/test boundary. Revised audit: 24,623 pairs, of which 9,699 crossed partitions.
- [V] 1,269 of 1,600 test images (79%) share a duplicate group with train. That is 1,168 of 1,497 non-augmented test images and 101 of 103 augmented ones. Only 329 test images are clean.
- [V] Mapping to Figshare patients:
  - Each Kaggle image was compared with all 3,064 Figshare slices (min-max scaled to 8 bits) by NCC on 64x64 thumbnails, under 8 rotations/reflections.
  - It was assigned to the best match if NCC >= 0.95 and inherited that slice's PID, tumor type and mask.
  - 4,846 tumor images are copies of 3,038 of the 3,064 slices, covering all 233 patients.
  - 209 of 233 patients appear in both partitions.
  - 915 of 917 Figshare-derived test images share a patient with train.
  - Only 87 test images are "strict-clean" (74 glioma, 11 meningioma, 2 pituitary).
- [V] Patient-grouped 5-fold CV (their Protocol 3) lowers accuracy by 3.3-7.8 pp for frozen-feature heads (VQC loses the most, 6.0-7.8 pp) and 3.3-3.6 pp for fine-tuned models. Fine-tuned models reach 93.6-94.7% under Protocol 3. On unlinked images the change is about -1.7 to +1.2 pp with CIs that include zero.
- [V] Shortcuts: image size, aspect ratio and colour mode alone separate tumor from no-tumor at 91.8% (majority baseline 75%). An 8x8 thumbnail gives 78.9% four-class accuracy. 99% of no-tumor images are not 512x512, versus 0-29% of tumor images. Standardisation did not remove the signal (a thumbnail still gives 69.7%). Cross-source accuracy is 36-39%, near chance.
- [V] 76 "out-of-source" test gliomas (19% of test gliomas) match no Figshare slice. They are pixel copies of SARTAJ glioma images, and the train glioma class contains none from that source.
- [V] Limitations: patient IDs exist only for the 4,846 Figshare-derived images; circuits are classically simulated; 28 candidate label errors were not radiologist-reviewed; the skull was not removed; the study uses one 2D dataset.
- [V] Code/data: the repo linhduongtuan/brain-tumor-qml has audit code, leakage-aware splits, per-image annotations and a checksum manifest of the 7,200 images. No images are redistributed. A Zenodo archive is promised. No licence was stated in the excerpt [U].
- [U] The first 100k characters were read via the first fetch and the remainder via a second fetch. The Methods detail beyond what is listed above was not read.

## 2. Repo leon2378/brain-tumor-detection https://github.com/leon2378/brain-tumor-detection (docs/DATASET.md)
- [V] Exact duplicates: MD5 of decoded pixels. Note that the README page itself mentions SHA-256, but that is for file-integrity checks.
- [V] Near-duplicates: 64-bit DCT pHash, Hamming radius <= 10. A pair is confirmed only if the Pearson correlation of 32x32 grayscale thumbnails is >= 0.95.
- [V] Results (run 2026-09-22):

| Item | Kaggle | BRISC 2025 raw |
|---|---|---|
| Test images with exact or near copy in train | 808/1600 (50.5%) | 402/1000 (40.2%) |
| Test images with a pixel-identical copy in train | 114 | 101 |
| Per-class leakage | notumor 374/400, pituitary 196/400, meningioma 151/400, glioma 87/400 | pituitary 210/300, meningioma 136/306, glioma 56/254, notumor 0/140 |

- [V] `btd data prepare` removes 801 train slices that duplicate a test slice. BRISC has no patient IDs, so the repo concedes that same-patient slices can still straddle train and test. The validation split is grouped by near-duplicate cluster.
- Differences from the paper [M]:
  - The repo uses a Hamming radius of 10 versus the paper's 8.
  - The repo uses 32x32 Pearson correlation versus the paper's 64x64 NCC.
  - The repo has no rotation/flip invariance, while the paper's revised audit tests all 8 dihedral transforms.
  - The repo counts exact-or-near copies only (808 versus 1,269, a lower number). The paper's "duplicate group" is a transitive group.
  - The repo does no patient mapping.
  - The repo reports BRISC (40.2%), while the paper does not.
- [U] The 40% BRISC figure is a third-party claim. It was not reproduced, and BRISC's authors claim de-duplication.

## 3. Kaggle masoudnickparvar/brain-tumor-mri-dataset
Source: https://www.kaggle.com/api/v1/datasets/view/masoudnickparvar/brain-tumor-mri-dataset [V-API]
- Version 2; lastUpdated 2026-02-13; CC BY 4.0.
- Training: 1400 per class. Testing: 400 per class. Classes: glioma, meningioma, pituitary, notumor. Total 7,200.
- Sources: Figshare (Cheng), SARTAJ (Kaggle, sartajbhuvaji), Br35H (Kaggle, ahmedhamada0). No-tumor images come from Br35H. SARTAJ glioma images were judged inconsistent, removed, and replaced with Figshare gliomas. V2 notes: "removed duplicate images", "eliminated overlap between training and testing".
- No patient IDs are given [V, absent from metadata/description].
- Download: **works without credentials**. GET https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset returned HTTP 302 to a signed storage.googleapis.com URL, and a ranged GET returned the zip (PK header, first entry Testing/glioma/...). Content-Range total is **164,670,110 bytes** (~165 MB). The API's totalBytes is 167,848,957 (different figure, likely uncompressed). (Cheap test only; the full zip was not downloaded.)
- Known problems: audit findings in sections 1-2 contradict the "no overlap" claim. SARTAJ glioma mislabel claim comes from the Kaggle description, not independently checked [U].

## 4. BRISC 2025
- Publication: arXiv:2506.14318 (v1 17 Jun 2025, v5 28 Jan 2026), https://arxiv.org/abs/2506.14318v5. Published in Scientific Data 13, 361 (2026), DOI 10.1038/s41597-026-06753-y [V via arXiv page]. Authors Fateh, Rezvani, et al.
- [V] 6,000 T1-weighted contrast-enhanced slices, 5,000 train / 1,000 test, 4 classes (glioma, meningioma, pituitary, no tumor), axial/coronal/sagittal planes, pixel-wise masks, CC BY 4.0 (https://www.kaggle.com/api/v1/datasets/view/briscdataset/brisc2025 [V-API]; https://data.mendeley.com/datasets/c7dj4pwhcv).
- [V] Construction: "collated from multiple public datasets that lacked segmentation labels" and annotated by radiologists; duplicates audited out. The specific source datasets are NOT named in the pages read [U]. Whether it overlaps with Figshare/SARTAJ/Br35H is therefore UNVERIFIED. The repo audit's class counts (train/test per class) fit 5,000/1,000 only partially (test classes 300/306/254/140 per repo, which is not "balanced" as the README claims) [U: discrepancy].
- [V] Patient IDs: none (file names are brisc2025_<split>_<index>_<tumor>_<view>_t1; the repo also says none).
- Downloads, all CC BY 4.0 and **no login needed** [V]:
  - Zenodo: https://zenodo.org/records/17524350 ; API https://zenodo.org/api/records/17524350 ; brisc2025.zip = 260,175,408 bytes (md5 800d8c2699c1538b2cf9c3e787a49852), plus manifest.csv/json and README.
  - Figshare: https://doi.org/10.6084/m9.figshare.30533120 ; API https://api.figshare.com/v2/articles/30533120 ; brisc2025.zip file id 59298329 (https://ndownloader.figshare.com/files/59298329), md5 99d434e3e374454cb4058b8eb25064c0 (different md5 from Zenodo's, same size; reason not checked [U]).
  - Kaggle: https://www.kaggle.com/api/v1/datasets/download/briscdataset/brisc2025 -> 302 -> ranged GET OK, total 262,284,213 bytes (~262 MB). No credentials needed.
- Mendeley copy (DOI 10.17632/c7dj4pwhcv.3) has inconsistent metadata (a "chest and abdominal" line); do not treat it as authoritative.

## 5. Figshare Cheng dataset (article 1512427)
Raw API response at https://api.figshare.com/v2/articles/1512427 [V-API], README via https://ndownloader.figshare.com/files/51340418 [V].
- Title "brain tumor dataset", author Jun Cheng, license **CC BY 4.0**, DOI 10.6084/m9.figshare.1512427.v8 (version 8, modified 2024-12-21). Citation: "Cheng, Jun (2017). brain tumor dataset. figshare."
- README: 3,064 T1-CE slices, **233 patients**, meningioma 708, glioma 1,426, pituitary 930 (confirmed). Labels: 1 = meningioma, 2 = glioma, 3 = pituitary. Fields: cjdata.label, cjdata.PID, cjdata.image, cjdata.tumorBorder, cjdata.tumorMask. cvind.mat holds the 5-fold CV indices (README says "5-fold cross-validation indices"; patient-wise property is NOT stated in the README [U], so check it yourself).
- Hospitals: Nanfang Hospital, Guangzhou and General Hospital, Tianjin Medical University, 2005.9-2010.10; 512x512, 0.49 mm in-plane, 6 mm thickness, 1 mm gap.
- Citations: Cheng et al., PLoS ONE 10(10) 2015; Cheng et al., PLoS ONE 11(6) 2016.

| File | Size (bytes) | id | URL | md5 |
|---|---|---|---|---|
| brainTumorDataPublic_1-766.zip | 214,401,279 | 3381290 | https://ndownloader.figshare.com/files/3381290 | 74b949ad33f042e6e103523091cd1428 |
| brainTumorDataPublic_767-1532.zip | 217,848,429 | 3381296 | https://ndownloader.figshare.com/files/3381296 | 7e8a875500d2c8a346f270538e29890e |
| brainTumorDataPublic_1533-2298.zip | 215,563,856 | 3381293 | https://ndownloader.figshare.com/files/3381293 | 8227bf6080cb71f15a88be8d25c79ae7 |
| brainTumorDataPublic_2299-3064.zip | 231,679,762 | 3381302 | https://ndownloader.figshare.com/files/3381302 | b378a80d6174e5317d59eb28430c6652 |
| cvind.mat | 5,736 | 7005344 | https://ndownloader.figshare.com/files/7005344 | 5ea82eb3212c9fcb84290ccf0beb486d |
| README 2024.txt | 3,303 | 51340418 | https://ndownloader.figshare.com/files/51340418 | 4188f7c30957e9673c3611613071bd6e |

Total about 879 MB. The ndownloader URL 302-redirects to a signed Cloudflare R2 URL. No login needed.

## 6. Independent external test set candidates
- Honest conclusion: **no clearly suitable candidate found for 3-class (glioma/meningioma/pituitary) 2D slices with patient IDs**.
- BDNeuro-MRI (https://data.mendeley.com/datasets/zwr4ntf94j): 5,941 T1-CE images, Epic & CSCR Hospital, Bangladesh; glioma 2,191, meningioma 1,478, pituitary 1,485, no tumor 787; CC BY 4.0; Mendeley "Download All". It is genuinely a different hospital source (a plus for external validation), but **no patient IDs**; filenames anonymised; split is a stratified 70/15/15 image-level split. So a patient-level split is not possible, though using the whole set as an external test is legitimate (patient overlap within it matters less when it is never trained on). Label reliability is unreviewed [U]. Programmatic download not verified [U]. Version dates look odd (v9, 12 Oct 2026). A benchmarking paper (https://arxiv.org/pdf/2611.11793) reportedly used it as external validation after near-duplicate screening against the Kaggle composite; the page was too large to fetch, so that claim is a search snippet only [U].
- Pituitary MRI dataset (PMC11735639, 136 patients, 3D T1-CE with segmentations): details UNVERIFIED (page blocked by a browser check). Single-class only, so cannot support 3-class evaluation.
- Other Bangladeshi Mendeley sets (PMRAM, Daffodil 6,056 images): augmented or generic-class; not suitable.
- Other composite Kaggle/IEEE DataPort sets re-use Figshare/SARTAJ/Br35H, so they are not independent.
- BRISC: source composition unnamed (section 4), so independence from Figshare is UNVERIFIED; no patient IDs.

## 7. Reporting guidance and sanity-check method (checked 2026-11-27)
These are published sources; nothing in this section is a result of this project.
- [V] **CLAIM 2024 Update.** Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr, for the CLAIM 2024 Update Panel. *Radiology: Artificial Intelligence* 2024;6(4):e240300. DOI [10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300) (read at [PMC11304031](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)). Relevant items: 14–18 reference standard and annotation; 19–20 partitioning, disjoint "at the patient level or higher"; 21 sample size; 28–29 and 38 metrics with uncertainty; 31 explainability methods and how they were validated; 32–33 internal and external testing (prefers "external testing" over "external validation"); 39 failure analysis; 43 availability of code, model and data.
- [V] **TRIPOD+AI.** Collins GS, Moons KGM, Dhiman P, et al. *BMJ* 2024;385:e078378. DOI 10.1136/bmj-2023-078378 ([PMC11019967](https://pmc.ncbi.nlm.nih.gov/articles/11019967/)). Relevant items: 10 study size; 12a partitioning; 12d–e clustering and performance measures incl. calibration; 14 fairness; 16 differences between development and evaluation data; 18e–f data and code availability; 23a–b performance with CIs, key subgroups, heterogeneity across clusters.
- [V] **Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B.** Sanity Checks for Saliency Maps. NeurIPS 2018 ([paper](https://proceedings.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf); arXiv:1810.03292). Model-parameter randomisation (cascading from the top layer down, and independent per layer) and data randomisation (train on permuted labels to >95 % training accuracy). Similarity: Spearman rank correlation (with/without absolute value), SSIM, HOG. Finding: "Gradients & GradCAM pass the sanity checks", while Guided BackProp and Guided GradCAM fail. Visual inspection alone "can be misleading".

## 8. Datasets checked 2026-11-27
- [V-API] **BDNeuro-MRI** v9 ([record](https://data.mendeley.com/datasets/zwr4ntf94j/9), DOI 10.17632/zwr4ntf94j.9, published 2026-10-12, CC BY 4.0 per record). Stated source "Epic & CSCR Hospital, Bangladesh"; no patient identifiers; reference standard, scanner and period not stated; archive README licence and attribution fields unfilled. File `Brain_Tumor_MRI_Dataset_Final.zip`, 112,284,346 bytes, sha256 0d8fdb6a…0c24. Our audit (a result of this project): 87.7 % of images duplicate Kaggle v2/Figshare images — see EXTERNAL_BDNEURO.md.
- [V] **UCSF-PDGM** v5, [TCIA](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/), DOI 10.7937/tcia.bdgf-8v37, CC BY 4.0 under the TCIA Data Usage Policy, 495 patients, diffuse glioma only, single centre 2015–2021, 142 GB.
- [V] **IXI**, [brain-development.org](https://brain-development.org/ixi-dataset/), CC BY-SA 3.0, ~600 healthy subjects, three London hospitals.
- [V] **BraTS-MEN** data descriptor, [PMC11096318](https://pmc.ncbi.nlm.nih.gov/articles/PMC11096318/), 1,141 public exams, six sites, meningioma only. Some details (site list, access steps) came from a model-extracted summary of the page and are less certain.
- [V] **REMBRANDT**, [TCIA](https://www.cancerimagingarchive.net/collection/rembrandt/), 130 glioma patients, images under NIH controlled access.
- [V-API] Kaggle component licences: SARTAJ `sartajbhuvaji/brain-tumor-classification-mri` "MIT"; Br35H `ahmedhamada0/brain-tumor-detection` "Data files © Original Authors"; Kaggle v2 "CC BY 4.0".

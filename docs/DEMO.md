# Five-minute demo guide (no data, no model weights)

This walks through MRITrust as a reviewer would see it on a fresh clone: no dataset download, no GPU
and no trained checkpoint. Everything shown is either a **precomputed** report committed to the
repository or a check you run yourself. Nothing is a live model output until you train or import a
checkpoint (step 4).

MRITrust is an educational research prototype, not a medical device.

## 1. Install and check what you have (about 2 minutes)

```bash
git clone https://github.com/SJ-Hariharan/MRITrust.git mritrust && cd mritrust
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
mritrust doctor
```

`doctor` lists the committed artefacts (split checksums, precomputed reports), compares installed
packages with the pins, and reports that the datasets, image cache and checkpoint are missing, with the
command that produces each.

## 2. Verify the integrity claims yourself

```bash
mritrust verify
MRITRUST_DATA_DIR=/tmp/no-data MRITRUST_RUNS_DIR=/tmp/no-runs python -m pytest -rs
```

`verify` recomputes the SHA-256 of every committed split file and checks that patient-grouped test
partitions share no patient or duplicate group with training. The test suite runs as CI runs it. Tests
that need the downloaded data or the trained model skip themselves and say why.

## 3. Explore the precomputed results in the app

```bash
mritrust serve            # http://127.0.0.1:8000, bound to localhost only
```

![Evaluation tab without a checkpoint: precomputed results, integrity checks and protocol comparison](images/app-evaluation-precomputed.jpg)

*Screenshot of the real app with no checkpoint loaded. It contains no images.*

- The status line under the tabs reads **"Live inference off (no checkpoint)"**.
- **Evaluation** (labelled *Precomputed*): the integrity checks recorded with the results, then the
  protocol comparison. Leaky Kaggle and random splits score higher than the patient-grouped F-P split.
  After that come patient-level F-P results with patient-bootstrap CIs, per-run confusion matrices,
  reliability diagrams and ROC curves, the Kaggle leakage breakdown, shortcut baselines, the Grad-CAM
  mask comparison, and why BDNeuro-MRI was withdrawn as an external test.
- **Dataset audit** (labelled *Precomputed*): duplicate counts under several criteria, patient overlap
  in the official Kaggle split, Kaggle-to-Figshare provenance, and file-property shortcuts by class.
- **Overview**, **Dashboard** and **Methodology** (labelled *Precomputed*): the landing page with measured
  headline numbers, then dataset statistics, model comparison and selection, training curves, test
  performance, calibration, abstention, out-of-distribution behaviour, error analysis and explainability
  checks, all drawn from committed report files; and the configuration actually used.
- **Model card**: without a checkpoint, the stored metrics of the selected run, labelled as
  precomputed. The written card is [MODEL_CARD.md](MODEL_CARD.md).
- **Analyze** explains that live inference is off and why. The app never substitutes a fake model.

Every test in these views is internal: held-out patients or images from the same public datasets.

## 4. Optional: live inference

Live inference needs the datasets (about 1.05 GB) and a trained checkpoint. Checkpoints are not
distributed. Follow "Reproduce everything" in the [README](../README.md), or train on a free GPU with
[the notebook](../notebooks/train_colab.ipynb) and `mritrust import-runs`. With a checkpoint at
`runs/F-P__efficientnet_b0_ft__s0/best.pt` (the run named in `artifacts/model_manifest.json`), the Analyze
tab accepts an upload and shows the outcome (class reported, withheld for low confidence, or flagged as
outside the operating conditions), calibrated and raw scores, input checks, the OOD score and Grad-CAM
for any class, labelled **Live inference** with the checkpoint's SHA-256. A checkpoint you retrain yourself
needs `mritrust reliability` before calibration and the OOD check apply to it. The model has no "no tumour" class:
it names one of three tumour types for any input, including normal scans and non-MRI images.

# Changelog

Notable changes to MRITrust. Every version is an **educational research prototype**: none is a medical
device, none has been clinically evaluated, and none includes a test on an independent external cohort.
Versions follow the package version in `pyproject.toml`. No version has been tagged or released yet.

## [Unreleased]

Engineering, usability and repository hygiene only. **Models, configs, committed splits, the test
protocol and every reported number are unchanged.**

### Added
- `mritrust doctor [--json]`: reports, without network or data access, which committed artefacts,
  packages (checked against the `requirements.txt` pins) and local datasets, caches and checkpoints are
  present, and what can be done with them.
- `mritrust --version`.
- App: a status line shows whether live inference is on, and every results view says where it comes
  from. "Precomputed" marks the committed report files and "Live inference" marks a model output for
  an uploaded image. Without a checkpoint, the Analyze tab now points to the precomputed views, and the
  Model card tab shows the stored metrics of the default run, labelled as such.
- App, Evaluation tab: the integrity checks recorded with the results, patient-level F-P results with
  patient-bootstrap CIs, and the BDNeuro-MRI audit with the reason it was withdrawn as an external test.
  All of these were already in `reports/results/summary.json`.
- `GET /api/health` gains `precomputed_reports`. `GET /api/model` gains `external_metrics_note`.
- Community and release files: `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  issue and pull-request templates, `docs/RELEASE_CHECKLIST.md`, `docs/DEMO.md`,
  `PORTFOLIO_READINESS.md`.
- CI: a `mritrust doctor` smoke step. A CodeQL workflow (Python, JavaScript, Actions) and a
  Dependabot configuration (Actions updates; pip version bumps disabled because the pins define the
  results environment).

### Changed
- The app's Model card no longer labels F-X metrics "External evaluation … a different dataset the
  model never saw". It now names F-X as a source-shift stress test with unverified labels, as the docs
  already did.
- Missing datasets, image cache or checkpoint now produce a one-line instruction instead of a
  traceback (`mritrust cache`, `train`, `gradcam`, `shortcuts`, `sanity`). `mritrust cache` checks for
  the prepared images before allocating its output, so a failed run leaves no partial cache.
- `mritrust serve` explains how to install the app dependencies if they are missing.
- GitHub Actions are pinned to full commit SHAs (checkout v7.0.1, setup-python v7.1.0), and checkout
  no longer persists credentials.
- `docs/API_CONTRACT.md`: `/api/model` returns 503 (not 404) when no checkpoint is loaded, which is
  what the code always did.

## [0.1.0] - 2026-11-27, public research snapshot

Published as a single snapshot commit on `main` (`6e0d532`). It was not tagged or released.

- Leakage audit of Kaggle Brain Tumor MRI v2 pooled with Figshare. Six protocols with checksum-pinned,
  patient-grouped splits. A 33-run CNN matrix. Slice- and patient-level metrics with cluster-bootstrap
  CIs, shortcut baselines, Grad-CAM mask comparison and randomisation sanity checks.
- BDNeuro-MRI v9 audited under a pre-registered protocol and withdrawn as an external test: 87.7 % of
  its images duplicate Kaggle v2 or Figshare images.
- Local-only web app, plus CI on Ubuntu and macOS with Python 3.12 and no data download.

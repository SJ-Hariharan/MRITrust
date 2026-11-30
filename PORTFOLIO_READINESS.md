# Portfolio readiness: evidence-linked self-assessment

This rates MRITrust as **public research software and a portfolio project**: its engineering,
reproducibility, usability and repository hygiene. It does **not** rate clinical readiness. MRITrust is
not a medical device, and nothing in this repository can make it one. Scores are the maintainer's
assessment against the evidence cited. They are not an external review or a certification.

Assessed 2026-11-30, on branch `portfolio-readiness` (based on `main` at `6e0d532`).
Live GitHub state was checked read-only through the public API on the same day. Where a claim depends on
GitHub settings that could not be seen, it says so.

Scale per area: 0 absent · 1 minimal · 2 partial · 3 solid with notable gaps · 4 strong · 5 nothing
material left that the repository alone could fix.

| Area | Score | Main evidence |
|---|---|---|
| Reproducibility and evidence quality | 4 / 5 | checksum-pinned splits, `mritrust verify`, a 33-run matrix, cluster-bootstrap CIs |
| Packaging and first-run experience | 4 / 5 | exact pins, `mritrust doctor`, one-line messages for missing inputs |
| Test and CI reliability | 4 / 5 | 109 tests; CI green on `main`; new workflows not yet observed on GitHub |
| Demo usability | 3 / 5 | precomputed views work on a fresh clone; live inference needs local training |
| Data governance and safety communication | 4 / 5 | limitation register, pseudonymised IDs, localhost-only app, labelled views |
| GitHub community and release hygiene | 3 / 5 | community files added on this branch; no release, tag, topics or DOI yet |
| **Total** | **22 / 30** | |

## 1. Reproducibility and evidence quality: 4 / 5

**Done**
- Split files are pinned by `data/manifests/splits/SHA256SUMS`, and `mritrust split` refuses to overwrite
  them (`tests/test_release_safety.py::test_split_command_refuses_to_overwrite`).
- `src/mritrust/verify.py` checks the split checksums, patient-disjoint partitions, and that every run
  evaluated exactly the committed partitions. The stored result, embedded in
  `reports/results/summary.json` → `verification`, reports 33 runs and no problems.
- Metrics are at slice and patient level, with patient-cluster bootstrap CIs
  (`src/mritrust/evaluation/metrics.py`, `reports/results/RESULTS.md`). Leaky and grouped protocols are
  reported side by side (README results table).
- Exact package versions are in `requirements.txt`. Configs have been unchanged since the first commit
  (`configs/default.yaml`, PROGRESS.md decisions log).
- Reporting guidance is used as a checklist, not claimed as compliance: CLAIM 2024 and TRIPOD+AI items
  that cannot be met are listed in `docs/LIMITATION_REGISTER.md`.

**Partial**
- The BD-X protocol was committed before download and evaluation (PROGRESS.md decisions log). The public
  `main` is a single snapshot commit, though, so the commit order that would show this is **not visible
  in the public history**. Only the documents (`docs/EXTERNAL_BDNEURO.md`) are.
- A full rerun needs about 1.05 GB of downloads and hours of GPU time. Checkpoints are not distributed,
  so a reviewer cannot recompute the test predictions without retraining. Retrained weights may differ
  slightly across hardware and library versions.

**Blockers outside this repository**: see "What this repository cannot fix" below.

## 2. Packaging and first-run experience: 4 / 5

**Done**
- `pyproject.toml` defines the `mritrust` CLI and optional extras. `requirements.txt` pins the versions
  that produced the results. The README quick start is copy-pasteable.
- `mritrust doctor` (`src/mritrust/doctor.py`) states what a checkout can do and which command produces
  each missing artefact. It runs in CI as "First-run report" in `.github/workflows/ci.yml`, and is tested
  in `tests/test_first_run.py`.
- A missing dataset, cache or checkpoint gives a one-line instruction instead of a traceback, and
  `mritrust cache` checks its inputs before writing (`tests/test_first_run.py`). `mritrust serve` explains
  missing app dependencies.

**Partial**
- Only Python 3.12 is tested (CI matrix). `requires-python = ">=3.11"` is wider than the tested range,
  and the README and CONTRIBUTING say so.
- The package is not on PyPI. The PyTorch install is large, and Linux needs the CPU wheel index step.
- There is no hash-locked environment file. Pins are exact but not hash-verified.

## 3. Test and CI reliability: 4 / 5

**Done**
- 109 tests on this branch. As CI runs them (empty data and runs directories): 105 pass and 4 skip, each
  with a reason. With the maintainer's local data and runs: all 109 pass. Both were run locally on 2026-11-30.
- The tests cover the safety properties that matter: corrupt, truncated and malicious checkpoints;
  decompression bombs; uploads never stored or logged; localhost-only binding; importer path safety;
  pseudonymised IDs; documentation links and framing (`tests/test_release_safety.py`,
  `tests/test_docs.py`).
- Live GitHub check: workflow run #1 of `tests` on `main` (`6e0d532`) succeeded on `ubuntu-latest` and
  `macos-latest` with Python 3.12 (Actions API, 2026-11-27 run).
- Actions are pinned to full commit SHAs, verified against upstream tags. Permissions are `contents: read`,
  and checkout does not persist credentials.

**Partial**
- The new `codeql` workflow and the changed `tests` workflow have **not yet run on GitHub**. Their status
  is unknown until they run on the pushed branch.
- The 4 checks that need the real checkpoint (that the app reproduces the saved test predictions, and
  gallery whitelisting) run only where the data exists. CI cannot run them.
- There is no linter, type checker or coverage measurement.

## 4. Demo usability: 3 / 5

**Done**
- On a fresh clone, `mritrust serve` shows the Evaluation, Dataset audit and Model card tabs from the
  committed reports, each labelled **Precomputed**. A status line says whether live inference is on.
  Live outputs are labelled **Live inference** with the checkpoint's SHA-256 (`src/mritrust/api/static/app.js`).
- `docs/DEMO.md` is a five-minute tour without data or weights, with a screenshot of the real app that
  shows no images.
- The app never substitutes a mock model. That is tested (`tests/test_api.py`, `tests/test_first_run.py`).

**Partial / by design**
- Live inference cannot be shown without the datasets and local training (or a notebook run), because
  checkpoints and images are not redistributed.
- There is no hosted demo. This is deliberate: an internet-facing upload service would need separate
  privacy, security, clinical and regulatory review (README, SECURITY.md).

## 5. Data governance and safety communication: 4 / 5

**Done**
- The scope is stated at the top of the README, in the app header, in the disclaimer of every prediction,
  and in `docs/MODEL_CARD.md`: three tumour types, no "no tumour" class, curated 2-D slices, not a medical
  device, no independent external cohort.
- F-X is described as a source-shift stress test everywhere. On this branch the app no longer calls it
  "External evaluation" (CHANGELOG).
- BDNeuro-MRI v9 is reported as withdrawn after the audit, with the duplicate counts
  (`docs/EXTERNAL_BDNEURO.md`, `reports/external/bdneuro/`).
- No dataset images except attributed Figshare figures, and no checkpoints, in git. Patient IDs are
  pseudonymised (`tests/test_release_safety.py::test_committed_manifests_hold_only_pseudonymous_patient_ids`).
  Dataset licences are listed in the README, including that Br35H has no open licence.
- The app binds to 127.0.0.1, and uploads are processed in memory only. Both are tested.

**Partial**
- The reference standard is the dataset labels. They have not been reviewed by experts for this project
  (`docs/LIMITATION_REGISTER.md`). This is documented, but it cannot be fixed here.

## 6. GitHub community and release hygiene: 3 / 5

**Observed live (public API, 2026-11-30)**: default branch `main`; description set; topics empty;
community profile health 42 % (README and MIT licence only); no releases and no tags; one workflow run,
which succeeded. Repository security settings (`security_and_analysis`) are not visible without owner
authentication, so whether secret scanning, Dependabot alerts or private vulnerability reporting are on
is **unknown**.

**Done on this branch** (not live until merged into `main`): `CONTRIBUTING.md`, `SECURITY.md`,
`CODE_OF_CONDUCT.md`, issue templates (bug, methods concern), a PR template, `CITATION.cff`,
`CHANGELOG.md`, `.github/dependabot.yml`, `.github/workflows/codeql.yml`, and `docs/RELEASE_CHECKLIST.md`
(including Zenodo steps).

**Open (owner actions; see `docs/RELEASE_CHECKLIST.md` §5)**
- Merge this branch. Add repository topics. Turn on private vulnerability reporting, which the route in
  SECURITY.md depends on. Turn on Dependabot alerts and security updates, and secret scanning. Protect
  `main`.
- Make the first tagged release, and optionally a Zenodo DOI, after human review.

## What this repository cannot fix

These need new data, permissions, collaborators or regulated work. No code or documentation change here
can complete them:

- **External patient-level testing**: a cohort from other sites and scanners, with patient IDs, that has
  been verified as independent of the training sources. The one candidate (BDNeuro-MRI v9) failed the
  independence audit.
- **Tumour-negative full examinations**: whole studies, including scans without a tumour, so that
  detection, rather than tumour-type classification of preselected slices, could even be posed.
- **Expert label review**: a reference standard confirmed by qualified readers (and histopathology where
  appropriate) for the test cases.
- **Subgroup analysis**: age, sex, scanner, field strength and sequence metadata, which the public
  datasets do not provide at patient level.
- **Clinical evaluation**: prospective or reader studies, ethics approval, data-protection review and
  regulatory work. These are out of scope for an educational prototype.

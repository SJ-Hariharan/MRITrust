# MRITrust — progress log

Resume point for future sessions. Keep this file short and current.

## Status (2026-11-27): public research release

| Phase | State |
|---|---|
| 1 Research & dataset decision | done; guidance (CLAIM 2024, TRIPOD+AI, Adebayo 2018) and dataset checks in docs/RESEARCH_NOTES.md §7–8 |
| 2 Data pipeline | done; split files checksum-pinned (`SHA256SUMS`), `mritrust split` refuses to overwrite |
| 3 Models, training, evaluation | 33-run matrix complete (7 MPS, 26 Kaggle T4); all verified against committed splits (`mritrust verify`) |
| 4 Metrics | slice + patient level, class-wise sens/spec/PPV/NPV/AUC/AP with cluster CIs (reports/results/) |
| 5 Grad-CAM | mask comparison (4 F-P seed-0 models) + parameter/label randomisation sanity checks (reports/sanity/) |
| 6 External data | BDNeuro-MRI v9 audited under a pre-registered protocol: 87.7 % duplicates of Kaggle/Figshare → withdrawn as external test; residual analysed descriptively (reports/external/bdneuro/) |
| 7 App | local only (127.0.0.1), uploads in memory, safe checkpoint loading |
| 8 Docs | README, EXPERIMENTS, METHODOLOGY, LIMITATIONS, LIMITATION_REGISTER, DATASET_DECISION, MODEL_CARD, DATASET_CARD |
| 9 CI | GitHub Actions: verify + pytest on Ubuntu/macOS, Python 3.12, no data download |
| 10 Portfolio hygiene (2026-11-30, branch `portfolio-readiness`) | `mritrust doctor`; clear missing-data errors; app labels Precomputed vs Live inference; community/release files; CodeQL + Dependabot; SHA-pinned actions; PORTFOLIO_READINESS.md. No change to models, splits or results |
| 11 Reliability layer (2026-12-01, branch `mritrust-trust-layer`) | validation-only selection → EfficientNet-B0 s0; temperature scaling, abstention, Mahalanobis OOD; `artifacts/model_manifest.json` (hash-checked by the app); error analysis; Grad-CAM class-contrast/perturbation/border checks; dataset_audit.md; Overview/Dashboard/Methodology UI; Node UI tests + ruff in CI. See FINAL_ENGINEERING_REPORT.md |
| 12 Release completion (2026-12-05, branch `mritrust-trust-layer`) | prediction path without Grad-CAM; `reliability_unavailable` outcome; Grad-CAM on request; `mritrust patient-eval` (reports/patients/); parity script; independent-evaluation protocol (pending: no credible data) |

## Still open (needs new data, permission or collaborators)
See docs/LIMITATION_REGISTER.md: external patient-level test cohort; tumour-negative full examinations
(tumour detection unresolved); subgroup metadata; label review; any clinical validation.

## How to resume

```bash
cd mritrust && source .venv/bin/activate
mritrust doctor && mritrust verify && python -m pytest && node --test tests/frontend/*.test.cjs
```
After retraining or importing the deployed run: `mritrust select && mritrust reliability && mritrust errors && mritrust patient-eval && mritrust xai-checks`
App path vs saved outputs: `python scripts/check_inference_parity.py` (needs checkpoint + prepared PNGs).
(the manifest stores the checkpoint SHA-256; a new checkpoint needs a new manifest).
(`mritrust report` regenerates reports/results/ from runs/; run it only when runs changed.)

To merge runs trained elsewhere: `mritrust import-runs ARCHIVE.zip [--dry-run]` (never overwrites).

## Environment gotchas (this Mac)
- Metal/MPS is invisible inside the Claude Code sandbox: torch silently falls back to CPU. Training must run unsandboxed. `metrics.json` records the device used.
- scikit-learn/joblib cannot count physical cores in the sandbox: `shortcut_analysis.py` caps `LOKY_MAX_CPU_COUNT`/`OMP_NUM_THREADS`.
- `~/.cache` is not writable in the sandbox: torchvision weights go to `data/cache/torch`; kagglehub to `data/raw/kagglehub`.
- `git commit` needs the sandbox disabled (hooks dir copy). GitHub HTTPS needs it too (TLS verification fails in the sandbox).
- The Mendeley public API is intermittently 502/503; `mritrust bdx download` retries and pins the zip by sha256.

## Decisions log
- 2026-12-01: app model = EfficientNet-B0 F-P s0, chosen by mean val macro-F1 (rule written after test results were public; disclosed). Calibration/abstention/OOD thresholds fitted on validation only; deployed OOD detector (Mahalanobis) fixed before scoring OOD sets. `reliability` runs on CPU (~15 min sandboxed).
- pip is not in the venv by default and PyPI TLS fails in the sandbox: install tools with `UV_CACHE_DIR=$TMPDIR/uv uv pip install --python .venv/bin/python <pkg>`.
- Primary experiment = Figshare 3-class, patient-grouped (real PIDs). Kaggle v2 4-class used to reproduce leakage; K-C is only partly patient-grouped.
- Near-duplicate criterion = pHash<=8 AND NCC64>=0.95 over 8 dihedral transforms.
- Model selection only on validation macro-F1; test evaluated once per run; configs unchanged since the first commit.
- 26 runs trained on Kaggle (T4) were imported via `mritrust import-runs`. Archive kept at imports/mritrust_colab_runs.zip (git-ignored, sha256 453e4684b6d255e09a84fe91a08479f40ae36dd29f23e91d11c3255cca2f8bb0).
- F-P__efficientnet_b0_ft__s0 partial local run preserved at runs/_local_partial_backup/.
- Patient-level aggregation = mean slice probability (fixed before computing; no alternative tried).
- Grad-CAM sanity checks use F-P seed-0 *validation* images, never the test set.
- BD-X protocol committed before download (8c2cf76); audit + deviation committed before evaluation (2696396).
- Committed figures show only Figshare-licensed images; Br35H (Kaggle no-tumour) licence is "© Original Authors".

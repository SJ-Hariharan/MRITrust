# Contributing to MRITrust

Thanks for your interest. MRITrust is a solo educational research prototype, maintained on a
best-effort basis. Issues and pull requests are welcome. Read the scope rules below before you start:
some changes cannot be accepted, however well they are made.

## Setup (Python 3.12)

CI tests Python 3.12 on Ubuntu and macOS with the exact pins in `requirements.txt`.
`pyproject.toml` allows Python 3.11 or newer, but only 3.12 is tested.

```bash
git clone https://github.com/SJ-Hariharan/MRITrust.git mritrust && cd mritrust
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
```

On Linux without a GPU, install CPU PyTorch first:
`pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`.

## Checks that need no data, checkpoint or network

```bash
mritrust doctor                 # what this checkout can do; which data or packages are missing
mritrust verify                 # committed split checksums + patient-disjoint partitions
MRITRUST_DATA_DIR=/tmp/no-data MRITRUST_RUNS_DIR=/tmp/no-runs python -m pytest -rs
```

With those two variables set, the suite runs as CI runs it. Tests that need the downloaded datasets
or the trained seed-0 checkpoint skip themselves and say why. If you have the data and runs locally,
also run `python -m pytest` without the variables.

## Scope rules

These keep the published results honest. Pull requests that break them will not be merged:

- **No change to the experiment.** Do not change model selection, architectures, thresholds,
  `configs/default.yaml`, the committed split files (`data/manifests/splits/`, pinned by `SHA256SUMS`),
  the test protocol or the reported numbers to improve a metric. A methodological fix is welcome as an
  issue first. It would need new, clearly separated runs and a documented deviation. It never rewrites
  existing results.
- **No data, weights or third-party images in git.** Do not commit raw or derived images of any dataset,
  checkpoints (`*.pt`, `*.pth`), caches or run archives. The manifests hold hashes, labels,
  pseudonymous IDs and audit flags only. Committed figures may show only Figshare slices (CC BY 4.0),
  with attribution. Br35H-derived images (licence "© Original Authors") must never be committed.
- **No clinical framing.** MRITrust is not a medical device and does not diagnose, screen, triage or
  detect tumours. Do not describe F-X or the BDNeuro-MRI analysis as independent or clinical testing.
  `tests/test_docs.py` checks part of this framing automatically.
- **Local-only app.** `mritrust serve` binds to 127.0.0.1. Do not add deployment configuration or
  anything that stores, logs or transmits uploads.
- **No weakened tests.** Do not remove, loosen or skip existing tests to get a passing run.

## Proposing a change

1. Open an issue that describes the problem or the question about the methods. For a concern about the
   results, cite the file and line (for example `reports/results/RESULTS.md`).
2. Keep pull requests focused. Add or update tests for code changes, and update the docs that describe
   the behaviour you changed (`docs/API_CONTRACT.md` for the API).
3. Run the no-data checks above, and `git diff --check` for whitespace.
4. Describe what you verified, and how, in the pull request.

Security problems: follow [SECURITY.md](SECURITY.md), not a public issue.
Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

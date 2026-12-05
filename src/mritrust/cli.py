"""`mritrust <command>` — one entry point for the whole pipeline.

Typical order:
  mritrust download     # Figshare (MD5-verified) + Kaggle v2 via kagglehub
  mritrust prepare      # .mat -> PNG + masks, unified manifest, fingerprints
  mritrust audit        # duplicates, provenance linkage, leakage report
  mritrust split        # protocol split files (refuses to overwrite the committed ones)
  mritrust cache        # 256 px grayscale memmap for training
  mritrust shortcuts    # non-CNN shortcut baselines
  mritrust train --protocol F-P --model efficientnet_b0_ft --seed 0
  mritrust import-runs ARCHIVE.zip [--dry-run]   # merge runs trained elsewhere (never overwrites)
  mritrust gradcam      # Grad-CAM vs expert masks (after training)
  mritrust sanity train-random-labels | run   # Grad-CAM sanity checks (Adebayo et al. 2018)
  mritrust bdx download|prepare|audit|evaluate  # BD-X independent-source stress test (docs/EXTERNAL_BDNEURO.md)
  mritrust select       # final-model selection on VALIDATION metrics (reports/selection/)
  mritrust reliability  # temperature scaling, abstention, OOD evaluation, artifacts/model_manifest.json
  mritrust errors       # error analysis of the selected model on its test split (reports/errors/)
  mritrust patient-eval # patient-clustered evaluation of deployed decisions (reports/patients/)
  mritrust xai-checks   # Grad-CAM perturbation / class-contrast / border checks (reports/explainability/)
  mritrust dataset-report   # reports/dataset_audit.md + figures (data quality, composition, splits)
  mritrust curves       # reports/training/training_curves.json (from runs/*/history.csv)
  mritrust verify       # integrity: split checksums, runs match committed splits
  mritrust report       # aggregate everything into reports/results/
  mritrust serve        # web app on http://127.0.0.1:8000
  mritrust doctor [--json]   # what this checkout can do; which data/packages are missing

No data needed for: doctor, verify, serve (precomputed reports; live inference needs a checkpoint).
"""
from __future__ import annotations

import sys
from importlib import metadata, util

from mritrust.config import MissingInput

APP_MODULES = ("fastapi", "uvicorn", "multipart")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    if sys.argv[1] == "--version":
        print(f"mritrust {metadata.version('mritrust')}")
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    try:
        _dispatch(cmd, rest)
    except MissingInput as e:  # absent data/cache/checkpoint: say what to run, no traceback
        sys.exit(f"mritrust {cmd}: {e}")


def _dispatch(cmd: str, rest: list[str]) -> None:
    if cmd == "download":
        from mritrust.data.download import main as f
        f()
    elif cmd == "prepare":
        from mritrust.data.prepare import main as f
        f()
    elif cmd == "audit":
        from mritrust.data.audit import main as f
        f()
    elif cmd == "split":
        from mritrust.data.split import main as f
        f(rest)
    elif cmd == "cache":
        from mritrust.data.cache import build_cache as f
        f()
    elif cmd == "shortcuts":
        from mritrust.evaluation.shortcut_analysis import main as f
        f()
    elif cmd == "train":
        from mritrust.models.train import main as f
        f(rest)
    elif cmd == "gradcam":
        from mritrust.evaluation.gradcam_eval import main as f
        f(rest)
    elif cmd == "import-runs":
        from mritrust.runs_import import main as f
        f(rest)
    elif cmd == "sanity":
        from mritrust.evaluation.sanity_checks import main as f
        f(rest)
    elif cmd == "bdx":
        from mritrust.external.bdneuro import main as f
        f(rest)
    elif cmd == "select":
        from mritrust.reliability.selection import main as f
        f(rest)
    elif cmd == "reliability":
        from mritrust.reliability.pipeline import main as f
        f(rest)
    elif cmd == "errors":
        from mritrust.reliability.errors import main as f
        f(rest)
    elif cmd == "patient-eval":
        from mritrust.reliability.patient_eval import main as f
        f(rest)
    elif cmd == "xai-checks":
        from mritrust.reliability.xai_checks import main as f
        f(rest)
    elif cmd == "dataset-report":
        from mritrust.data.dataset_report import main as f
        f(rest)
    elif cmd == "curves":
        from mritrust.evaluation.curves import main as f
        f(rest)
    elif cmd == "verify":
        from mritrust.verify import main as f
        f(rest)
    elif cmd == "report":
        from mritrust.evaluation.reports import build as f
        f()
    elif cmd == "doctor":
        from mritrust.doctor import main as f
        f(rest)
    elif cmd == "serve":
        missing = [m for m in APP_MODULES if util.find_spec(m) is None]
        if missing:
            sys.exit(f"mritrust serve: the web app needs {', '.join(missing)}. Install the pinned set with "
                     "`pip install -r requirements.txt`, or `pip install -e '.[app]'`.")
        import uvicorn
        port = int(rest[0]) if rest else 8000
        uvicorn.run("mritrust.api.main:app", host="127.0.0.1", port=port)
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()

"""`mritrust <command>` — one entry point for the whole pipeline.

Typical order:
  mritrust download     # Figshare (MD5-verified) + Kaggle v2 via kagglehub
  mritrust prepare      # .mat -> PNG + masks, unified manifest, fingerprints
  mritrust audit        # duplicates, provenance linkage, leakage report
  mritrust split        # protocol split files (refuses to overwrite the committed ones)
  mritrust cache        # 256 px grayscale memmap for training
  mritrust shortcuts    # non-CNN shortcut baselines
  mritrust train --protocol F-P --model resnet18_ft --seed 0
  mritrust import-runs ARCHIVE.zip [--dry-run]   # merge runs trained elsewhere (never overwrites)
  mritrust gradcam      # Grad-CAM vs expert masks (after training)
  mritrust sanity train-random-labels | run   # Grad-CAM sanity checks (Adebayo et al. 2018)
  mritrust bdx download|prepare|audit|evaluate  # BD-X independent-source stress test (docs/EXTERNAL_BDNEURO.md)
  mritrust verify       # integrity: split checksums, runs match committed splits
  mritrust report       # aggregate everything into reports/results/
  mritrust serve        # web app on http://127.0.0.1:8000
"""
from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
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
    elif cmd == "verify":
        from mritrust.verify import main as f
        f(rest)
    elif cmd == "report":
        from mritrust.evaluation.reports import build as f
        f()
    elif cmd == "serve":
        import uvicorn
        port = int(rest[0]) if rest else 8000
        uvicorn.run("mritrust.api.main:app", host="127.0.0.1", port=port)
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()

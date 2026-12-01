import os
import pytest
from mritrust.config import cache_dir, default_run, manifests_dir, runs_dir

os.environ.setdefault("PYTHONWARNINGS", "ignore")

needs_manifests = pytest.mark.skipif(not (manifests_dir() / "audit_images.csv").exists(), reason="run prepare+audit first")
needs_cache = pytest.mark.skipif(not (cache_dir() / "index.json").exists(), reason="run the image cache build first")
CKPT = runs_dir() / default_run() / "best.pt"  # the run named in artifacts/model_manifest.json
needs_checkpoint = pytest.mark.skipif(not (CKPT.exists() and (CKPT.parent / "metrics.json").exists()),
                                      reason=f"no local checkpoint for the manifest run {default_run()} (not distributed)")

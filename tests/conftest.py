import os
import pytest
from mritrust.config import manifests_dir, runs_dir, cache_dir

os.environ.setdefault("PYTHONWARNINGS", "ignore")

needs_manifests = pytest.mark.skipif(not (manifests_dir() / "audit_images.csv").exists(), reason="run prepare+audit first")
needs_cache = pytest.mark.skipif(not (cache_dir() / "index.json").exists(), reason="run the image cache build first")
CKPT = runs_dir() / "F-P__resnet18_ft__s0" / "best.pt"
needs_checkpoint = pytest.mark.skipif(not (CKPT.exists() and (CKPT.parent / "metrics.json").exists()), reason="no completed F-P resnet18_ft seed-0 run")

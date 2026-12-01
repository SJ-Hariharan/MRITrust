"""Configuration and path helpers.

Everything that touches the filesystem resolves paths through here so that the
data directory can be relocated (e.g. to an external drive or a Colab mount)
with a single environment variable: ``MRITRUST_DATA_DIR``.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class MissingInput(FileNotFoundError):
    """A required local artefact (dataset, cache or checkpoint) is absent.

    The message says which step produces it. ``mritrust`` prints it without a traceback.
    """


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def data_dir() -> Path:
    env = os.environ.get("MRITRUST_DATA_DIR")
    return Path(env) if env else _resolve(load_config()["paths"]["data_dir"])


def raw_dir() -> Path:
    return data_dir() / "raw"


def interim_dir() -> Path:
    return data_dir() / "interim"


def cache_dir() -> Path:
    return data_dir() / "cache"


def manifests_dir() -> Path:
    return _resolve(load_config()["paths"]["manifests_dir"])


def runs_dir() -> Path:
    env = os.environ.get("MRITRUST_RUNS_DIR")
    return Path(env) if env else _resolve(load_config()["paths"]["runs_dir"])


def reports_dir() -> Path:
    return _resolve(load_config()["paths"]["reports_dir"])


# Class vocabularies. Figshare label codes: 1=meningioma, 2=glioma, 3=pituitary.
FIGSHARE_CLASSES = ["glioma", "meningioma", "pituitary"]
FIGSHARE_LABEL_CODE = {1: "meningioma", 2: "glioma", 3: "pituitary"}
KAGGLE_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


# ---- model manifest (torch-free, used by the app and `mritrust doctor`) ----
FALLBACK_RUN = "F-P__efficientnet_b0_ft__s0"


def manifest_path() -> Path:
    env = os.environ.get("MRITRUST_MANIFEST")
    return Path(env) if env else REPO_ROOT / "artifacts" / "model_manifest.json"


def load_manifest() -> dict | None:
    """The committed model manifest (written by `mritrust reliability`), or None if absent/unreadable."""
    import json

    p = manifest_path()
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def default_run() -> str:
    m = load_manifest()
    return m["run"] if m and m.get("run") else FALLBACK_RUN

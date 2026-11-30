"""`mritrust doctor` — what this checkout can do right now, and what is missing.

Reads only local files and installed package metadata: it downloads nothing, loads no model and
never touches the network. It reports three tiers:

1. committed artefacts (split files and their checksums, precomputed reports) — always present in a
   clean clone; a failure here means the checkout is damaged;
2. Python packages, compared with the exact pins in ``requirements.txt``;
3. local, git-ignored artefacts (datasets, image cache, checkpoint) that only exist after the user
   downloads data and trains, and that gate live inference and retraining.

Exit status is non-zero only for tier 1 failures or missing core packages; absent datasets and
checkpoints are normal for a fresh clone and are reported as such.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from importlib import metadata, util
from pathlib import Path

from mritrust.config import REPO_ROOT, cache_dir, data_dir, manifests_dir, reports_dir, runs_dir

DEFAULT_RUN = "F-P__resnet18_ft__s0"  # same as mritrust.models.predict.DEFAULT_RUN (kept torch-free; tested)
TESTED_PYTHON = (3, 12)  # the only version CI runs (.github/workflows/ci.yml)

# distribution name -> import name, grouped as in pyproject.toml
PACKAGES = {
    "core": {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "pandas": "pandas",
             "scikit-learn": "sklearn", "scipy": "scipy", "pillow": "PIL", "h5py": "h5py", "pyyaml": "yaml",
             "matplotlib": "matplotlib"},
    "app": {"fastapi": "fastapi", "uvicorn": "uvicorn", "python-multipart": "multipart"},
    "data": {"kagglehub": "kagglehub"},
    "dev": {"pytest": "pytest", "httpx": "httpx"},
}
EXTRA_HINT = {"app": "the local web app (`mritrust serve`)", "data": "`mritrust download` (Kaggle v2)",
              "dev": "the test suite"}


def _pins() -> dict[str, str]:
    req = REPO_ROOT / "requirements.txt"
    pins = {}
    if req.exists():
        for line in req.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "==" in line:
                name, ver = line.split("==", 1)
                pins[name.strip().lower()] = ver.strip()
    return pins


def check_packages() -> dict:
    pins, out = _pins(), {}
    for group, pkgs in PACKAGES.items():
        rows = []
        for dist, mod in pkgs.items():
            try:
                ver = metadata.version(dist)
            except metadata.PackageNotFoundError:
                ver = None
            installed = ver is not None and util.find_spec(mod) is not None
            rows.append({"package": dist, "installed": ver if installed else None, "pinned": pins.get(dist),
                         "matches_pin": bool(installed and pins.get(dist) and ver == pins[dist])})
        out[group] = {"ok": all(r["installed"] for r in rows), "packages": rows}
    return out


def check_committed() -> dict:
    out = {}
    try:
        from mritrust.verify import check_split_checksums
        out["split_checksums"] = check_split_checksums()
    except ImportError as e:  # pandas missing: report, do not crash
        out["split_checksums"] = {"ok": False, "error": f"cannot check ({e})"}
    for key, rel in (("results_report", "results/summary.json"), ("audit_report", "audit/audit_summary.json")):
        p = reports_dir() / rel
        out[key] = {"ok": p.exists(), "path": str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)}
    return out


def check_local() -> dict:
    first = None
    images = manifests_dir() / "images.csv"
    if images.exists():
        with open(images) as f:
            header = f.readline().rstrip("\n").split(",")
            row = f.readline().rstrip("\n").split(",")
        if "path" in header and len(row) == len(header):
            first = row[header.index("path")]
    env = os.environ.get("MRITRUST_CHECKPOINT")
    ckpt = Path(env) if env else runs_dir() / DEFAULT_RUN / "best.pt"
    return {
        "data_dir": str(data_dir()),
        "prepared_images": {"ok": bool(first) and (data_dir() / first).exists(),
                            "how": "mritrust download && mritrust prepare  (~1.05 GB download)"},
        "image_cache": {"ok": (cache_dir() / "index.json").exists(), "how": "mritrust cache  (after prepare)"},
        "checkpoint": {"ok": ckpt.exists(), "path": str(ckpt),
                       "how": "mritrust train --protocol F-P --model resnet18_ft --seed 0  (after cache), "
                              "or import a notebook run with `mritrust import-runs`, or set MRITRUST_CHECKPOINT"},
    }


def run() -> dict:
    py = sys.version_info[:2]
    r = {"python": {"version": platform.python_version(), "tested_in_ci": py == TESTED_PYTHON,
                    "note": f"CI tests Python {TESTED_PYTHON[0]}.{TESTED_PYTHON[1]} only; pyproject allows >=3.11"},
         "platform": platform.platform(), "committed": check_committed(), "packages": check_packages()}
    r["local"] = check_local()
    loc, pk, com = r["local"], r["packages"], r["committed"]
    has = lambda k: loc[k]["ok"]
    r["capabilities"] = {
        "integrity_checks": com["split_checksums"]["ok"] and pk["core"]["ok"],
        "browse_precomputed_reports": com["results_report"]["ok"] and com["audit_report"]["ok"] and pk["app"]["ok"],
        "live_inference": has("checkpoint") and pk["core"]["ok"] and pk["app"]["ok"],
        "retrain_and_regenerate_reports": has("image_cache") and pk["core"]["ok"],
    }
    r["ok"] = r["capabilities"]["integrity_checks"]
    return r


def _fmt(r: dict) -> str:
    mark = lambda ok: "ok  " if ok else "--  "
    L = [f"MRITrust doctor  (Python {r['python']['version']}, {r['platform']})"]
    if not r["python"]["tested_in_ci"]:
        L.append(f"  note: {r['python']['note']}")
    L.append("\nCommitted artefacts (present in every clean clone)")
    sc = r["committed"]["split_checksums"]
    L.append(f"  {mark(sc['ok'])}split files match SHA256SUMS" + (f" ({sc.get('files')} files)" if sc.get("files") else f": {sc}"))
    for k in ("results_report", "audit_report"):
        L.append(f"  {mark(r['committed'][k]['ok'])}{r['committed'][k]['path']}  (precomputed)")
    L.append("\nPython packages (installed vs requirements.txt pin)")
    for g, v in r["packages"].items():
        bad = [p for p in v["packages"] if not p["installed"]]
        drift = [p for p in v["packages"] if p["installed"] and p["pinned"] and not p["matches_pin"]]
        line = f"  {mark(v['ok'])}{g}"
        if bad:
            line += f": missing {', '.join(p['package'] for p in bad)}"
            line += f"  -> needed for {EXTRA_HINT[g]}; `pip install -r requirements.txt`" if g in EXTRA_HINT else "  -> `pip install -r requirements.txt`"
        if drift:
            line += "; differs from pin: " + ", ".join(f"{p['package']} {p['installed']} (pin {p['pinned']})" for p in drift)
        L.append(line)
    L.append(f"\nLocal artefacts (git-ignored; under {r['local'].get('data_dir', '?')})")
    for k, label in (("prepared_images", "prepared datasets"), ("image_cache", "image cache"), ("checkpoint", "trained checkpoint")):
        v = r["local"][k]
        L.append(f"  {mark(v['ok'])}{label}" + ("" if v["ok"] else f"  -> {v['how']}"))
    L.append("\nWhat you can do now")
    names = {"integrity_checks": "integrity checks: `mritrust verify`, `python -m pytest`",
             "browse_precomputed_reports": "browse precomputed reports: `mritrust serve` (Evaluation, Dataset audit tabs)",
             "live_inference": "live inference in the app (Analyze tab)",
             "retrain_and_regenerate_reports": "retrain models and regenerate reports"}
    for k, ok in r["capabilities"].items():
        L.append(f"  {mark(ok)}{names[k]}")
    L.append("\nResearch prototype only: not a medical device; no output is a diagnosis.")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    argv = argv or []
    r = run()
    print(json.dumps(r, indent=2) if "--json" in argv else _fmt(r))
    if not r["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])

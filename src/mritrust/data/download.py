"""Reproducible dataset acquisition.

* Figshare (Cheng et al.): file list + MD5s come from the public Figshare API;
  downloads are resumable (HTTP Range) and verified against the API MD5.
* Kaggle Brain Tumor MRI v2: fetched with ``kagglehub`` (public datasets do not
  need credentials). The cache is pinned inside ``data/raw/kagglehub`` and the
  dataset version is pinned in the config.

A ``data/manifests/sources.json`` record is written with what was fetched, when,
and the checksums, so a later run can prove it used the same bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

from mritrust.config import load_config, manifests_dir, raw_dir

UA = {"User-Agent": "mritrust-dataset-fetch/0.1"}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _fetch(url: str, dest: Path, expected_size: int | None, retries: int = 4) -> None:
    """Resumable download: continues from a partial ``.part`` file."""
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if expected_size is not None and have == expected_size:
            break
        req = urllib.request.Request(url, headers=dict(UA))
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored Range: restart
                    f.truncate(0)
                shutil.copyfileobj(r, f, length=1 << 20)
            break
        except OSError as e:  # network hiccup -> retry/resume
            print(f"  retry {attempt + 1}/{retries} for {dest.name}: {e}")
            time.sleep(2 * (attempt + 1))
    part.replace(dest)


def download_figshare(force: bool = False) -> dict:
    cfg = load_config()["sources"]["figshare"]
    out = raw_dir() / "figshare"
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(cfg["api"], headers=UA), timeout=60) as r:
        meta = json.load(r)
    files = []
    for f in meta["files"]:
        dest = out / f["name"]
        expected = f.get("computed_md5") or f.get("supplied_md5")
        if force or not dest.exists() or _md5(dest) != expected:
            print(f"downloading {f['name']} ({f['size'] / 1e6:.1f} MB)")
            _fetch(f["download_url"], dest, f["size"])
        got = _md5(dest)
        if got != expected:
            raise RuntimeError(f"MD5 mismatch for {dest}: {got} != {expected}")
        files.append({"name": f["name"], "id": f["id"], "size": f["size"], "md5": got})
        print(f"  ok {f['name']} md5={got}")
    return {
        "article_id": meta["id"],
        "title": meta["title"],
        "version": meta.get("version"),
        "license": meta.get("license", {}).get("name"),
        "doi": meta.get("doi"),
        "files": files,
    }


def download_kaggle() -> dict:
    cfg = load_config()["sources"]["kaggle"]
    cache = raw_dir() / "kagglehub"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache)
    import kagglehub  # imported late so the env var takes effect

    path = Path(kagglehub.dataset_download(f"{cfg['handle']}/versions/{cfg['version']}"))
    # Some hosts (e.g. Google Colab) serve Kaggle datasets from a mounted /kaggle/input
    # instead of the cache dir. Link it to the location the pipeline expects.
    expected = cache / "datasets" / cfg["handle"] / "versions" / str(cfg["version"])
    if path.resolve() != expected.resolve():
        expected.parent.mkdir(parents=True, exist_ok=True)
        if expected.is_symlink() or not expected.exists():
            expected.unlink(missing_ok=True)
            expected.symlink_to(path, target_is_directory=True)
    n = sum(1 for _ in expected.rglob("*.jpg"))
    return {"handle": cfg["handle"], "version": cfg["version"], "source_path": str(path),
            "path": str(expected.relative_to(raw_dir())), "n_jpg": n}


def main() -> None:
    record = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "figshare": download_figshare(), "kaggle": download_kaggle()}
    manifests_dir().mkdir(parents=True, exist_ok=True)
    (manifests_dir() / "sources.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

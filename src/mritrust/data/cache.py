"""Pre-resized grayscale image cache (uint8 memmap).

Decoding 512x512 PNG/JPEG files every epoch is the bottleneck on a laptop. We
decode each image once, convert to grayscale, resize to ``cache_size`` (256),
and store all images in one ``np.memmap`` (~670 MB for 10k images). Training
reads it lazily, so nothing close to the full dataset sits in RAM.

Resizing is a plain (non-aspect-preserving) resize, the convention used by most
work on these datasets; images in Kaggle v2 that are not square get mildly
distorted. Converting to grayscale removes the colour-mode shortcut (some files
are stored as RGB), but NOT size/aspect/border shortcuts — those are measured
explicitly in the shortcut analysis.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from mritrust.config import MissingInput, cache_dir, data_dir, load_config, manifests_dir


def load_gray_resized(path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L")
        return np.asarray(g.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def build_cache() -> None:
    size = load_config()["image"]["cache_size"]
    m = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "path", "mask_path"])
    missing = [p for p in m.path if not (data_dir() / p).exists()]
    if missing:  # check before allocating the memmap, so a failed run leaves no partial cache behind
        raise MissingInput(
            f"{len(missing)} of {len(m)} prepared images are missing under {data_dir()} (first: {missing[0]}). "
            "Run `mritrust download` and `mritrust prepare` first (about 1 GB of data), "
            "or set MRITRUST_DATA_DIR to an existing data directory.")
    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / f"images_{size}.npy", mode="w+", dtype=np.uint8, shape=(len(m), size, size))
    with ThreadPoolExecutor(4) as ex:
        for i, img in enumerate(ex.map(lambda p: load_gray_resized(data_dir() / p, size), m.path, chunksize=64)):
            arr[i] = img
    arr.flush()
    fs = m[m.mask_path.notna() & (m.mask_path != "")]
    masks = np.lib.format.open_memmap(out / f"masks_{size}.npy", mode="w+", dtype=np.uint8, shape=(len(fs), size, size))
    for i, p in enumerate(fs.mask_path):
        with Image.open(data_dir() / p) as im:
            masks[i] = (np.asarray(im.resize((size, size), Image.Resampling.NEAREST)) > 0).astype(np.uint8)
    masks.flush()
    (out / "index.json").write_text(json.dumps({"size": size, "uids": m.uid.tolist(), "mask_uids": fs.uid.tolist()}))
    print(f"cached {len(m)} images and {len(fs)} masks at {size}px -> {out}")


class ImageCache:
    """Read-only access by uid."""

    def __init__(self):
        index = cache_dir() / "index.json"
        if not index.exists():
            raise MissingInput(
                f"No image cache at {cache_dir()}. Build it with `mritrust download`, `mritrust prepare` and "
                "`mritrust cache` (or set MRITRUST_DATA_DIR to a directory that has one).")
        idx = json.loads(index.read_text())
        self.size = idx["size"]
        self.images = np.load(cache_dir() / f"images_{self.size}.npy", mmap_mode="r")
        self.masks = np.load(cache_dir() / f"masks_{self.size}.npy", mmap_mode="r")
        self.row = {u: i for i, u in enumerate(idx["uids"])}
        self.mask_row = {u: i for i, u in enumerate(idx["mask_uids"])}

    def image(self, uid: str) -> np.ndarray:
        return self.images[self.row[uid]]

    def mask(self, uid: str) -> np.ndarray | None:
        r = self.mask_row.get(uid)
        return None if r is None else self.masks[r]


if __name__ == "__main__":
    build_cache()

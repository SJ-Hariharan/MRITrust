"""Build the unified image manifest + fingerprints.

Outputs
-------
data/interim/figshare/images/<idx>.png   8-bit slice (min-max scaled, as in the dataset README)
data/interim/figshare/masks/<idx>.png    binary tumour mask (0/255)
data/manifests/images.csv                one row per image, both datasets (committed)
data/interim/fingerprints.npz            pHash x8 transforms, 64x64 NCC thumbnails

The .mat files (MATLAB v7.3 = HDF5) are read straight out of the zip archives
so the ~880 MB of archives never need to be extracted to disk.
"""
from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from mritrust.config import (
    FIGSHARE_LABEL_CODE,
    data_dir,
    interim_dir,
    load_config,
    manifests_dir,
    raw_dir,
)
from mritrust.data import hashing

KAGGLE_SUBDIR = Path("kagglehub/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2")


def _read_mat(buf: bytes) -> dict:
    with h5py.File(io.BytesIO(buf), "r") as f:
        c = f["cjdata"]
        # h5py returns MATLAB arrays transposed (column-major) -> .T
        image = np.array(c["image"]).T
        mask = np.array(c["tumorMask"]).T
        pid = "".join(chr(int(x)) for x in np.array(c["PID"]).ravel())
        label = int(np.array(c["label"]).ravel()[0])
    return {"image": image, "mask": mask, "pid": pid, "label": label}


def _minmax_u8(img: np.ndarray) -> np.ndarray:
    im = img.astype(np.float64)
    lo, hi = im.min(), im.max()
    if hi <= lo:
        return np.zeros(im.shape, np.uint8)
    return np.round(255.0 * (im - lo) / (hi - lo)).astype(np.uint8)


def prepare_figshare() -> pd.DataFrame:
    src = raw_dir() / "figshare"
    out_img = interim_dir() / "figshare" / "images"
    out_msk = interim_dir() / "figshare" / "masks"
    out_img.mkdir(parents=True, exist_ok=True)
    out_msk.mkdir(parents=True, exist_ok=True)

    with h5py.File(src / "cvind.mat", "r") as f:
        cvind = np.array(f["cvind"]).ravel().astype(int)

    rows = []
    for zpath in sorted(src.glob("brainTumorDataPublic_*.zip")):
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if not name.endswith(".mat"):
                    continue
                idx = int(Path(name).stem)
                d = _read_mat(z.read(name))
                img8 = _minmax_u8(d["image"])
                msk = (d["mask"] > 0).astype(np.uint8) * 255
                ip, mp = out_img / f"{idx}.png", out_msk / f"{idx}.png"
                Image.fromarray(img8).save(ip)
                Image.fromarray(msk).save(mp)
                rows.append(
                    {
                        "uid": f"fs_{idx:04d}",
                        "dataset": "figshare",
                        "source_split": "none",
                        "label": FIGSHARE_LABEL_CODE[d["label"]],
                        "path": str(ip.relative_to(data_dir())),
                        "mask_path": str(mp.relative_to(data_dir())),
                        "width": img8.shape[1],
                        "height": img8.shape[0],
                        "orig_mode": f"int16->{'L'}",
                        "raw_dtype": str(d["image"].dtype),
                        "patient_id": hashing.pseudonymise_pid(d["pid"]),  # never store the raw PID
                        "figshare_index": idx,
                        "cvind_fold": int(cvind[idx - 1]),
                        "mask_area_frac": float((msk > 0).mean()),
                        "archive": zpath.name,
                    }
                )
    df = pd.DataFrame(rows).sort_values("figshare_index").reset_index(drop=True)
    print(f"figshare: {len(df)} slices, {df.patient_id.nunique()} patients")
    return df


def prepare_kaggle() -> pd.DataFrame:
    root = raw_dir() / KAGGLE_SUBDIR
    rows = []
    for split in ("Training", "Testing"):
        for cls_dir in sorted((root / split).iterdir()):
            if not cls_dir.is_dir():
                continue
            for p in sorted(cls_dir.glob("*.jpg")):
                rows.append(
                    {
                        "uid": f"kg_{split[:2].lower()}_{cls_dir.name}_{p.stem}",
                        "dataset": "kaggle",
                        "source_split": "train" if split == "Training" else "test",
                        "label": cls_dir.name,
                        "path": str(p.relative_to(data_dir())),
                        "mask_path": "",
                    }
                )
    df = pd.DataFrame(rows)
    print(f"kaggle: {len(df)} images")
    return df


def _fingerprint(path: Path, thumb: int):
    with Image.open(path) as im:
        mode, (w, h) = im.mode, im.size
        gray = hashing.to_gray_u8(im)
        # colourfulness: is an "RGB" file actually gray? (a known shortcut source)
        if mode in ("RGB", "RGBA", "P", "CMYK"):
            rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
            chroma = float(np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean())
        else:
            chroma = 0.0
    return {
        "mode": mode,
        "w": w,
        "h": h,
        "file_sha256": hashing.file_sha256(path),
        "pixel_md5": hashing.pixel_md5(gray),
        "chroma": chroma,
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "frac_black": float((gray < 10).mean()),
        "phash8": hashing.phash_dihedral(gray),
        "thumb": hashing.thumbnail(gray, thumb).astype(np.float16),
    }


def main() -> None:
    cfg = load_config()
    fs, kg = prepare_figshare(), prepare_kaggle()
    df = pd.concat([fs, kg], ignore_index=True)

    thumb = cfg["audit"]["thumb_size"]
    paths = [data_dir() / p for p in df.path]
    with ThreadPoolExecutor(max_workers=4) as ex:
        fps = list(ex.map(lambda p: _fingerprint(p, thumb), paths, chunksize=32))

    df["file_mode"] = [f["mode"] for f in fps]
    df["width"] = [f["w"] for f in fps]
    df["height"] = [f["h"] for f in fps]
    for k in ("file_sha256", "pixel_md5", "chroma", "mean", "std", "frac_black"):
        df[k] = [f[k] for f in fps]
    df["orig_mode"] = df["orig_mode"].fillna(df["file_mode"])

    manifests_dir().mkdir(parents=True, exist_ok=True)
    cols = [
        "uid", "dataset", "source_split", "label", "path", "mask_path", "width", "height",
        "orig_mode", "file_mode", "chroma", "mean", "std", "frac_black", "file_sha256",
        "pixel_md5", "patient_id", "figshare_index", "cvind_fold", "mask_area_frac", "archive",
    ]
    df[cols].to_csv(manifests_dir() / "images.csv", index=False)
    np.savez_compressed(
        interim_dir() / "fingerprints.npz",
        uid=df.uid.to_numpy(),
        phash8=np.stack([f["phash8"] for f in fps]),
        thumb=np.stack([f["thumb"] for f in fps]),
    )
    print(f"wrote {manifests_dir() / 'images.csv'} ({len(df)} rows) and fingerprints")


if __name__ == "__main__":
    main()

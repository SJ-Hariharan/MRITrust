"""Evaluation protocols -> train/val/test split files.

Two studies, each with a deliberately *leaky* conventional protocol and one or
more leakage-aware protocols. Every split is written as a CSV (uid, split) under
``data/manifests/splits/`` so experiments are reproducible and auditable.

Study K  — Kaggle Brain Tumor MRI v2, 4 classes (glioma/meningioma/notumor/pituitary)
  K-A  official   : test = official Testing folder; val = random 1/5 of Training (image-level)
  K-B  dedup      : all 7,200 images regrouped; duplicate groups (exact + near) never cross splits
  K-C  dedup+pid  : as K-B, additionally merged by recovered Figshare patient ID.
                    Only ~67% of images have a recoverable patient; the rest
                    (Br35H/SARTAJ-derived) are de-duplicated but NOT patient-grouped.

Study F  — Figshare (Cheng et al.), 3 classes, every slice has a patient ID
  F-R  random     : image-level stratified split (slices of one patient can land in train and test)
  F-P  patient    : patient-grouped stratified split (the defensible protocol)
  F-X  external   : model trained on F-P; tested on Kaggle tumour images that are NOT
                    Figshare-derived (one image per duplicate group). Different
                    source + preprocessing; labels not independently verified.

Group-aware stratification uses scikit-learn's StratifiedGroupKFold: fold 0 of a
5-fold split is the test set (~20%), and fold 0 of a 5-fold split of the
remainder is the validation set (~16%).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from mritrust.config import manifests_dir

PROTOCOLS = {
    "K-A": "Kaggle v2 official split (conventional, leaky)",
    "K-B": "Kaggle v2 regrouped, duplicate-aware",
    "K-C": "Kaggle v2 regrouped, duplicate + recovered-patient aware (partial patient coverage)",
    "F-R": "Figshare random image-level split (leaky)",
    "F-P": "Figshare patient-grouped split",
    "F-X": "Cross-source test: non-Figshare Kaggle tumour images (model trained on F-P)",
}


def _fold0(y: np.ndarray, groups: np.ndarray | None, seed: int) -> np.ndarray:
    """Boolean mask of fold 0 of a stratified (group) 5-fold split."""
    if groups is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        _, idx = next(cv.split(np.zeros(len(y)), y))
    else:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        _, idx = next(cv.split(np.zeros(len(y)), y, groups))
    mask = np.zeros(len(y), bool)
    mask[idx] = True
    return mask


def three_way(df: pd.DataFrame, group_col: str | None, seed: int) -> pd.Series:
    y = df.label.to_numpy()
    g = df[group_col].to_numpy() if group_col else None
    test = _fold0(y, g, seed)
    rest = np.flatnonzero(~test)
    val_rest = _fold0(y[rest], g[rest] if g is not None else None, seed + 1000)
    split = np.array(["train"] * len(df), dtype=object)
    split[test] = "test"
    split[rest[val_rest]] = "val"
    return pd.Series(split, index=df.index)


def load_audited() -> pd.DataFrame:
    m = pd.read_csv(manifests_dir() / "images.csv", dtype={"patient_id": str})
    a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str})
    return m.merge(a[["uid", "provenance", "linked_pid", "linked_fs_uid", "dup_group", "leak_group"]], on="uid")


def make_split(protocol: str, seed: int, df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_audited() if df is None else df
    if protocol.startswith("K"):
        d = df[df.dataset == "kaggle"].copy()
        if protocol == "K-A":
            d["split"] = "train"
            d.loc[d.source_split == "test", "split"] = "test"
            tr = d[d.source_split == "train"]
            val = _fold0(tr.label.to_numpy(), None, seed)
            d.loc[tr.index[val], "split"] = "val"
        elif protocol == "K-B":
            d["split"] = three_way(d, "dup_group", seed)
        elif protocol == "K-C":
            d["split"] = three_way(d, "leak_group", seed)
        else:
            raise ValueError(protocol)
    elif protocol in ("F-R", "F-P"):
        d = df[df.dataset == "figshare"].copy()
        d["split"] = three_way(d, None if protocol == "F-R" else "patient_id", seed)
    elif protocol == "F-X":
        d = df[(df.dataset == "kaggle") & (df.provenance == "non_figshare") & (df.label != "notumor")].copy()
        d = d.sort_values("uid").drop_duplicates("dup_group")  # one image per duplicate group
        d["split"] = "test"
    else:
        raise ValueError(protocol)
    return d[["uid", "label", "split"]].reset_index(drop=True)


def leakage_check(df: pd.DataFrame, split: pd.DataFrame) -> dict:
    """Cross-partition overlap of duplicate groups and (recovered) patients."""
    s = split.merge(df[["uid", "dup_group", "leak_group", "linked_pid"]], on="uid")
    res = {}
    for key in ("dup_group", "linked_pid"):
        sets = {k: set(v.dropna()) for k, v in s.groupby("split")[key]}
        res[key] = {f"{a}&{b}": len(sets.get(a, set()) & sets.get(b, set())) for a, b in [("train", "test"), ("train", "val"), ("val", "test")]}
    return res


CHECKSUMS = "SHA256SUMS"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checksums(folder: Path) -> Path:
    """sha256 of every split CSV (``sha256sum -c`` compatible)."""
    lines = [f"{_sha256(f)}  {f.name}" for f in sorted(folder.glob("*_seed*.csv"))]
    out = folder / CHECKSUMS
    out.write_text("\n".join(lines) + "\n")
    return out


def verify_split_file(path: Path) -> str:
    """Return the file's sha256; raise if it differs from the committed SHA256SUMS entry."""
    path = Path(path)
    digest = _sha256(path)
    sums = path.parent / CHECKSUMS
    if sums.exists():
        known = {}
        for line in sums.read_text().splitlines():
            if line.strip():
                h, name = line.split(None, 1)
                known[name.strip()] = h
        if path.name in known and known[path.name] != digest:
            raise RuntimeError(f"{path} does not match {sums} (sha256 {digest[:12]}... != {known[path.name][:12]}...). "
                               "Restore the committed split file (git checkout -- data/manifests/splits) before training or evaluating.")
    return digest


def main(argv=None, seeds: tuple[int, ...] = (0, 1, 2)) -> None:
    ap = argparse.ArgumentParser(description="Generate protocol split files")
    ap.add_argument("--out", help="write to this directory instead of data/manifests/splits")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting existing split files (NOT needed to reproduce reported results)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else manifests_dir() / "splits"
    existing = sorted(out.glob("*_seed*.csv")) if out.exists() else []
    if existing and not a.force:
        raise SystemExit(
            f"refusing to overwrite {len(existing)} existing split file(s) in {out}.\n"
            "The committed splits define the reported experiments, and StratifiedGroupKFold output differs across "
            "scikit-learn/NumPy versions, so regenerating them can silently change the partitions.\n"
            "To compare, regenerate elsewhere: mritrust split --out /tmp/splits_check   (or pass --force deliberately).")
    df = load_audited()
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for proto in PROTOCOLS:
        for seed in (seeds if proto != "F-X" else (0,)):
            sp = make_split(proto, seed, df)
            sp.to_csv(out / f"{proto}_seed{seed}.csv", index=False)
            counts = sp.groupby(["split", "label"]).size().unstack(fill_value=0)
            summary[f"{proto}_seed{seed}"] = {
                "description": PROTOCOLS[proto],
                "counts": counts.to_dict(orient="index"),
                "cross_partition_overlap": leakage_check(df, sp),
            }
    (out / "splits_summary.json").write_text(json.dumps(summary, indent=2))
    write_checksums(out)
    for k, v in summary.items():
        n = {s: sum(c.values()) for s, c in v["counts"].items()}
        print(f"{k:12s} {n}  overlap={v['cross_partition_overlap']}")


if __name__ == "__main__":
    main()

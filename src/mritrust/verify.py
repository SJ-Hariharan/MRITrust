"""`mritrust verify` — integrity checks that the reported numbers rest on the committed inputs.

1. Every committed split file matches ``data/manifests/splits/SHA256SUMS``.
2. Every completed run in ``runs/`` evaluated exactly the committed val/test partitions of its
   protocol/seed and trained on the committed number of training images.
3. No test image of a patient-grouped protocol shares a patient (or duplicate group) with its
   training or validation partition.

Exit status is non-zero if any check fails. ``mritrust report`` embeds the result.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from mritrust.config import manifests_dir, runs_dir
from mritrust.data.split import CHECKSUMS, _sha256


def check_split_checksums() -> dict:
    folder = manifests_dir() / "splits"
    sums = folder / CHECKSUMS
    if not sums.exists():
        return {"ok": False, "error": f"{sums} missing"}
    bad, n = [], 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        n += 1
        p = folder / name.strip()
        if not p.exists() or _sha256(p) != h:
            bad.append(name.strip())
    listed = {line.split(None, 1)[1].strip() for line in sums.read_text().splitlines() if line.strip()}
    unlisted = sorted(p.name for p in folder.glob("*_seed*.csv") if p.name not in listed)
    return {"ok": not bad and not unlisted, "files": n, "mismatched": bad, "unlisted": unlisted}


def check_runs() -> dict:
    out = {"ok": True, "runs": 0, "problems": []}
    for mp in sorted(runs_dir().glob("*/metrics.json")):
        m = json.loads(mp.read_text())
        if m.get("smoke_test"):
            continue
        out["runs"] += 1
        d = mp.parent
        sp = pd.read_csv(manifests_dir() / "splits" / f"{m['protocol']}_seed{m['seed']}.csv")
        for part in ("val", "test"):
            f = d / f"predictions_{part}.csv"
            if not f.exists():
                out["problems"].append(f"{d.name}: {f.name} missing")
                continue
            if set(pd.read_csv(f, usecols=["uid"]).uid) != set(sp[sp.split == part].uid):
                out["problems"].append(f"{d.name}: {part} predictions differ from the committed split")
        if m.get("train_n") != int((sp.split == "train").sum()):
            out["problems"].append(f"{d.name}: train_n {m.get('train_n')} != committed split")
        if m.get("split_sha256") and m["split_sha256"] != _sha256(manifests_dir() / "splits" / f"{m['protocol']}_seed{m['seed']}.csv"):
            out["problems"].append(f"{d.name}: recorded split sha256 differs")
    out["ok"] = not out["problems"]
    return out


def check_patient_disjoint() -> dict:
    a = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["uid", "dup_group", "linked_pid"], dtype={"linked_pid": str})
    res = {"ok": True, "checked": [], "violations": []}
    for f in sorted((manifests_dir() / "splits").glob("*_seed*.csv")):
        proto = f.name.split("_seed")[0]
        if proto not in ("F-P", "K-B", "K-C"):
            continue
        d = pd.read_csv(f).merge(a, on="uid")
        keys = ["dup_group"] + (["linked_pid"] if proto in ("F-P", "K-C") else [])
        for k in keys:
            n = int((d.dropna(subset=[k]).groupby(k).split.nunique() > 1).sum())
            res["checked"].append(f"{f.name}:{k}")
            if n:
                res["violations"].append(f"{f.name}: {n} {k} values cross partitions")
    res["ok"] = not res["violations"]
    return res


def run_all() -> dict:
    r = {"split_checksums": check_split_checksums(), "patient_disjoint_splits": check_patient_disjoint()}
    r["runs_match_committed_splits"] = check_runs() if runs_dir().exists() else {"ok": True, "runs": 0, "note": "no runs/ directory"}
    r["ok"] = all(v["ok"] for v in r.values() if isinstance(v, dict))
    return r


def main(argv=None) -> None:
    r = run_all()
    print(json.dumps(r, indent=2))
    if not r["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

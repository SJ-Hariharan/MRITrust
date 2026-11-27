"""Dataset integrity & leakage audit.

What it does
------------
1. Exact duplicates: identical decoded pixels (``pixel_md5``).
2. Near-duplicates over the pooled image set (Kaggle v2 + Figshare), under several
   explicitly named criteria (the result is *method-dependent*, so we report all):
     * ``primary``   pHash Hamming <= 8 AND NCC(64x64) >= 0.95, best of 8 dihedral transforms
     * ``ncc_only``  NCC(64x64) >= 0.95 (dihedral)
     * ``phash_only``pHash Hamming <= 8 (dihedral)
     * ``strict_identity`` pHash <= 8 AND NCC >= 0.95, identity transform only
3. Provenance linkage: each Kaggle image is matched to its best Figshare slice
   (NCC >= 0.95 under 8 transforms); a match inherits that slice's patient ID.
   Kaggle labels are compared with the linked Figshare label (label-noise check).
4. Union-find groups:
     * ``dup_group``  connected components of exact + primary near-duplicate edges
     * ``leak_group`` dup_group further merged by patient ID (Figshare PID, or the
       PID inherited through linkage). Images with no recoverable patient keep
       only their duplicate group — they are NOT patient-independent.
5. Leakage statistics of the official Kaggle Training/Testing split.

Outputs: data/manifests/audit_images.csv, data/manifests/audit_edges.csv.gz,
reports/audit/audit_summary.json, reports/audit/AUDIT_REPORT.md
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mritrust.config import interim_dir, load_config, manifests_dir, reports_dir
from mritrust.data.hashing import dihedral, hamming


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, x: int) -> int:
        p = self.p
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:  # path compression
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def _ncc_vectors(thumbs: np.ndarray, k: int = 0) -> np.ndarray:
    """Zero-mean unit-norm flattened thumbnails after dihedral transform ``k``."""
    t = thumbs.astype(np.float32)
    tk = np.stack([dihedral(x)[k] for x in t]).reshape(len(t), -1) if k else t.reshape(len(t), -1).copy()
    tk -= tk.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(tk, axis=1, keepdims=True)
    return np.where(norm > 1e-6, tk / np.maximum(norm, 1e-6), 0.0).astype(np.float32)


@dataclass
class PairScores:
    i: np.ndarray
    j: np.ndarray
    ncc_max: np.ndarray       # best over 8 transforms
    ncc_id: np.ndarray        # identity transform
    ham_min: np.ndarray       # best over 8 transforms
    ham_id: np.ndarray


def candidate_pairs(phash8: np.ndarray, thumbs: np.ndarray, ncc_floor: float = 0.90,
                    ham_ceiling: int = 10, chunk: int = 512) -> PairScores:
    """All unordered pairs (i<j) whose best NCC >= ncc_floor OR best Hamming <= ham_ceiling.

    The thresholds here are deliberately looser than any criterion so the edge
    list supports sensitivity analysis without recomputation.
    """
    # NCC(a, t(b)) is evaluated as NCC(t'(a), b): only the query chunk is transformed,
    # so memory stays at one copy of the pool. The dihedral group is closed, so the
    # max over all 8 transforms is the same either way.
    n = len(thumbs)
    v_id = _ncc_vectors(thumbs)
    h_id = phash8[:, 0]
    out = {k: [] for k in ("i", "j", "ncc_max", "ncc_id", "ham_min", "ham_id")}
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        s_id = v_id[s:e] @ v_id.T
        s_max = s_id.copy()
        for k in range(1, 8):
            np.maximum(s_max, _ncc_vectors(thumbs[s:e], k) @ v_id.T, out=s_max)
        hd_id = hamming(h_id[s:e, None], h_id[None, :])
        hd_min = hd_id.copy()
        for k in range(1, 8):
            np.minimum(hd_min, hamming(phash8[s:e, k, None], h_id[None, :]), out=hd_min)
        rows = np.arange(s, e)[:, None]
        cols = np.arange(n)[None, :]
        keep = ((s_max >= ncc_floor) | (hd_min <= ham_ceiling)) & (cols > rows)
        ii, jj = np.nonzero(keep)
        out["i"].append(ii + s)
        out["j"].append(jj)
        out["ncc_max"].append(s_max[ii, jj])
        out["ncc_id"].append(s_id[ii, jj])
        out["ham_min"].append(hd_min[ii, jj])
        out["ham_id"].append(hd_id[ii, jj])
    cat = {k: np.concatenate(v) for k, v in out.items()}
    return PairScores(**cat)


CRITERIA = {
    "primary": lambda p, c: (p.ham_min <= c["phash_hamming_max"]) & (p.ncc_max >= c["ncc_min"]),
    "ncc_only": lambda p, c: p.ncc_max >= c["ncc_min"],
    "phash_only": lambda p, c: p.ham_min <= c["phash_hamming_max"],
    "strict_identity": lambda p, c: (p.ham_id <= c["phash_hamming_max"]) & (p.ncc_id >= c["ncc_min"]),
}


def _groups(n: int, edges_i: np.ndarray, edges_j: np.ndarray, extra_keys: list[np.ndarray] = ()) -> np.ndarray:
    uf = UnionFind(n)
    for a, b in zip(edges_i, edges_j):
        uf.union(int(a), int(b))
    for key in extra_keys:  # merge items sharing a non-empty key (pixel hash / patient id)
        first: dict = {}
        for idx, k in enumerate(key):
            if k is None or (isinstance(k, float) and np.isnan(k)) or k == "":
                continue
            if k in first:
                uf.union(first[k], idx)
            else:
                first[k] = idx
    return uf.labels()


def kaggle_split_leakage(df: pd.DataFrame, group_col: str) -> dict:
    """How many Kaggle *test* images share a group with any Kaggle *train* image."""
    kg = df[df.dataset == "kaggle"]
    train_groups = set(kg.loc[kg.source_split == "train", group_col])
    te = kg[kg.source_split == "test"]
    hit = te[group_col].isin(train_groups)
    return {
        "test_images": int(len(te)),
        "test_images_sharing_group_with_train": int(hit.sum()),
        "fraction": round(float(hit.mean()), 4),
        "per_class": {c: f"{int(hit[te.label == c].sum())}/{int((te.label == c).sum())}" for c in sorted(te.label.unique())},
    }


def run_audit() -> dict:
    cfg = load_config()["audit"]
    df = pd.read_csv(manifests_dir() / "images.csv", dtype={"patient_id": str})
    fp = np.load(interim_dir() / "fingerprints.npz", allow_pickle=True)
    assert list(fp["uid"]) == list(df.uid), "fingerprints out of sync with manifest; re-run prepare"
    phash8, thumbs = fp["phash8"], fp["thumb"]
    n = len(df)
    is_kg = (df.dataset == "kaggle").to_numpy()
    is_fs = ~is_kg

    print(f"scoring pairs over {n} images ...")
    p = candidate_pairs(phash8, thumbs)
    edges = pd.DataFrame({"i": p.i, "j": p.j, "ncc_max": p.ncc_max.round(4), "ncc_id": p.ncc_id.round(4),
                          "ham_min": p.ham_min, "ham_id": p.ham_id})
    edges["uid_i"] = df.uid.to_numpy()[p.i]
    edges["uid_j"] = df.uid.to_numpy()[p.j]
    edges["exact"] = df.pixel_md5.to_numpy()[p.i] == df.pixel_md5.to_numpy()[p.j]
    for name, fn in CRITERIA.items():
        edges[name] = fn(p, cfg)

    summary: dict = {"n_images": n, "criteria": {
        "primary": f"pHash(64-bit DCT) Hamming <= {cfg['phash_hamming_max']} AND NCC({cfg['thumb_size']}x{cfg['thumb_size']}) >= {cfg['ncc_min']}, best of 8 dihedral transforms",
        "ncc_only": f"NCC >= {cfg['ncc_min']} (dihedral)",
        "phash_only": f"pHash Hamming <= {cfg['phash_hamming_max']} (dihedral)",
        "strict_identity": "primary, identity transform only",
        "exact": "identical decoded grayscale pixels (MD5)",
    }}

    # ---- provenance linkage Kaggle -> Figshare ------------------------------------
    kf = edges[(is_kg[edges.i] != is_kg[edges.j])].copy()
    kf["kg"] = np.where(is_kg[kf.i], kf.i, kf.j)
    kf["fs"] = np.where(is_kg[kf.i], kf.j, kf.i)
    kf = kf[kf.ncc_max >= cfg["ncc_min"]].sort_values("ncc_max", ascending=False)
    best = kf.drop_duplicates("kg")
    link_fs = np.full(n, -1)
    link_ncc = np.full(n, np.nan)
    link_ham = np.full(n, -1)
    link_fs[best.kg.to_numpy()] = best.fs.to_numpy()
    link_ncc[best.kg.to_numpy()] = best.ncc_max.to_numpy()
    link_ham[best.kg.to_numpy()] = best.ham_min.to_numpy()
    n_cand = kf.groupby("kg").size()
    df["linked_fs_uid"] = np.where(link_fs >= 0, df.uid.to_numpy()[np.maximum(link_fs, 0)], "")
    df["link_ncc"] = link_ncc
    df["link_ham"] = np.where(link_fs >= 0, link_ham, np.nan)
    df["link_n_candidates"] = 0
    df.loc[n_cand.index, "link_n_candidates"] = n_cand.to_numpy()
    df["linked_pid"] = np.where(link_fs >= 0, df.patient_id.to_numpy()[np.maximum(link_fs, 0)], None)
    df["linked_label"] = np.where(link_fs >= 0, df.label.to_numpy()[np.maximum(link_fs, 0)], None)
    df.loc[is_fs, "linked_pid"] = df.loc[is_fs, "patient_id"]
    df["provenance"] = np.where(is_fs, "figshare", np.where(link_fs >= 0, "figshare_derived", "non_figshare"))

    kgd = df[is_kg]
    linked = kgd[kgd.provenance == "figshare_derived"]
    mism = linked[linked.label != linked.linked_label]
    summary["linkage"] = {
        "criterion": f"best NCC >= {cfg['ncc_min']} over 8 transforms to any Figshare slice",
        "kaggle_images_linked": int(len(linked)),
        "kaggle_images_unlinked": int((kgd.provenance == "non_figshare").sum()),
        "linked_by_split_class": linked.groupby(["source_split", "label"]).size().unstack(fill_value=0).to_dict(),
        "unlinked_by_split_class": kgd[kgd.provenance == "non_figshare"].groupby(["source_split", "label"]).size().unstack(fill_value=0).to_dict(),
        "distinct_figshare_slices_matched": int(linked.linked_fs_uid.nunique()),
        "distinct_patients_matched": int(linked.linked_pid.nunique()),
        "linked_with_pHash_agreement(<=8)": int((linked.link_ham <= cfg["phash_hamming_max"]).sum()),
        "label_mismatch_kaggle_vs_figshare": int(len(mism)),
        "label_mismatch_pairs": mism.groupby(["label", "linked_label"]).size().rename("n").reset_index().to_dict("records"),
        "ambiguous_links(>1 figshare candidate)": int((kgd.link_n_candidates > 1).sum()),
    }

    # ---- duplicate statistics per criterion --------------------------------------
    exact_key = [df.pixel_md5.to_numpy()]
    crit_stats = {}
    for name in ["exact", *CRITERIA]:
        if name == "exact":
            g = _groups(n, np.array([], int), np.array([], int), exact_key)
        else:
            e = edges[edges[name]]
            g = _groups(n, e.i.to_numpy(), e.j.to_numpy(), exact_key)
        col = f"grp_{name}"
        df[col] = g
        sizes = pd.Series(g).value_counts()
        kg_g = g[is_kg]
        kg_sizes = pd.Series(kg_g).value_counts()
        crit_stats[name] = {
            "kaggle_groups": int(len(kg_sizes)),
            "kaggle_groups_size_gt1": int((kg_sizes > 1).sum()),
            "kaggle_images_in_multi_groups": int(kg_sizes[kg_sizes > 1].sum()),
            "pooled_groups_size_gt1": int((sizes > 1).sum()),
            "kaggle_official_split_leakage": kaggle_split_leakage(df, col),
        }
        # within-Kaggle near-duplicates with conflicting labels
        kk = df[is_kg].groupby(col).label.nunique()
        crit_stats[name]["kaggle_groups_with_conflicting_labels"] = int((kk > 1).sum())
    summary["duplicates"] = crit_stats

    # ---- final groups -----------------------------------------------------------
    prim = edges[edges["primary"]]
    df["dup_group"] = df["grp_primary"]
    pid_key = df.linked_pid.where(df.linked_pid.notna(), "").to_numpy()
    df["leak_group"] = _groups(n, prim.i.to_numpy(), prim.j.to_numpy(), [df.pixel_md5.to_numpy(), pid_key])

    # patient overlap in official split
    kg = df[is_kg]
    tr_p = set(kg.loc[(kg.source_split == "train") & kg.linked_pid.notna(), "linked_pid"])
    te_p = set(kg.loc[(kg.source_split == "test") & kg.linked_pid.notna(), "linked_pid"])
    te_lnk = kg[(kg.source_split == "test") & kg.linked_pid.notna()]
    summary["kaggle_official_split_patient_overlap"] = {
        "figshare_derived_test_images": int(len(te_lnk)),
        "of_which_share_patient_with_train": int(te_lnk.linked_pid.isin(tr_p).sum()),
        "patients_in_train": len(tr_p),
        "patients_in_test": len(te_p),
        "patients_in_both": len(tr_p & te_p),
    }
    summary["kaggle_official_split_leakage_dup_or_patient"] = kaggle_split_leakage(df, "leak_group")

    # within-Figshare duplicates (e.g. same slice stored twice)
    fsd = df[is_fs]
    fs_multi = fsd.groupby("dup_group").filter(lambda x: len(x) > 1)
    summary["figshare_internal"] = {
        "exact_duplicate_images": int(fsd.pixel_md5.duplicated(keep=False).sum()),
        "near_duplicate_groups(primary)": int(fs_multi.dup_group.nunique()),
        "images_in_those_groups": int(len(fs_multi)),
        "groups_spanning_patients": int(fs_multi.groupby("dup_group").patient_id.nunique().gt(1).sum()),
    }

    # ---- shortcut-relevant metadata ---------------------------------------------
    kgm = df[is_kg].assign(is512=lambda x: (x.width == 512) & (x.height == 512), square=lambda x: x.width == x.height,
                           rgb_file=lambda x: x.file_mode.isin(["RGB", "RGBA", "P"]))
    summary["kaggle_metadata_by_class"] = kgm.groupby("label")[["is512", "square", "rgb_file"]].mean().round(3).to_dict()

    # ---- write ------------------------------------------------------------------
    out_cols = ["uid", "dataset", "source_split", "label", "provenance", "linked_fs_uid", "linked_pid", "linked_label",
                "link_ncc", "link_ham", "link_n_candidates", "dup_group", "leak_group"] + [f"grp_{c}" for c in ["exact", *CRITERIA]]
    df[out_cols].to_csv(manifests_dir() / "audit_images.csv", index=False)
    edges.drop(columns=["i", "j"]).to_csv(manifests_dir() / "audit_edges.csv.gz", index=False)
    out = reports_dir() / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "AUDIT_REPORT.md").write_text(render_markdown(summary))
    return summary


def render_markdown(s: dict) -> str:
    L = ["# Dataset audit report (generated)", "",
         f"Pooled images audited: **{s['n_images']}** (Kaggle v2 + Figshare). Generated by `mritrust audit`; do not edit by hand.", "",
         "## Duplicate criteria", ""]
    for k, v in s["criteria"].items():
        L.append(f"- `{k}`: {v}")
    L += ["", "## Official Kaggle split: test images sharing a duplicate group with training", "",
          "| criterion | test images with a train match | fraction | per class | Kaggle groups >1 | label-conflicting groups |",
          "|---|---|---|---|---|---|"]
    for k, v in s["duplicates"].items():
        lk = v["kaggle_official_split_leakage"]
        pc = ", ".join(f"{c}: {x}" for c, x in lk["per_class"].items())
        L.append(f"| {k} | {lk['test_images_sharing_group_with_train']}/{lk['test_images']} | {lk['fraction']:.1%} | {pc} | "
                 f"{v['kaggle_groups_size_gt1']} | {v['kaggle_groups_with_conflicting_labels']} |")
    po = s["kaggle_official_split_patient_overlap"]
    lk = s["linkage"]
    L += ["", "## Provenance linkage (Kaggle → Figshare)", "",
          f"- Criterion: {lk['criterion']}",
          f"- Kaggle images linked to a Figshare slice: **{lk['kaggle_images_linked']}** "
          f"({lk['distinct_figshare_slices_matched']} distinct slices, {lk['distinct_patients_matched']} patients); unlinked: {lk['kaggle_images_unlinked']}",
          f"- Links where pHash also agrees (≤8): {lk['linked_with_pHash_agreement(<=8)']}",
          f"- Kaggle label ≠ linked Figshare label: **{lk['label_mismatch_kaggle_vs_figshare']}** {lk['label_mismatch_pairs']}",
          f"- Ambiguous links (>1 candidate slice above threshold): {lk['ambiguous_links(>1 figshare candidate)']}",
          "", "## Patient overlap in the official Kaggle split", "",
          f"- Figshare-derived test images: {po['figshare_derived_test_images']}; sharing a patient with training: **{po['of_which_share_patient_with_train']}**",
          f"- Patients in train / test / both: {po['patients_in_train']} / {po['patients_in_test']} / **{po['patients_in_both']}**",
          "", "Combined (duplicate group OR patient):", "",
          f"- {s['kaggle_official_split_leakage_dup_or_patient']}",
          "", "## Figshare internal duplicates", "", f"- {s['figshare_internal']}",
          "", "## Kaggle acquisition metadata by class (fraction of images)", "", f"```\n{json.dumps(s['kaggle_metadata_by_class'], indent=1)}\n```", ""]
    return "\n".join(L)


def main() -> None:
    s = run_audit()
    print(render_markdown(s))


if __name__ == "__main__":
    main()

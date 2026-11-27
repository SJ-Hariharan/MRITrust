import numpy as np
import pandas as pd
from mritrust.data import audit, hashing
from mritrust.data.audit import UnionFind, _groups
from conftest import needs_manifests
from test_hashing import _img


def test_union_find_components():
    uf = UnionFind(6)
    uf.union(0, 1); uf.union(1, 2); uf.union(4, 5)
    lab = uf.labels()
    assert lab[0] == lab[1] == lab[2] and lab[4] == lab[5] and len(set(lab)) == 3


def test_groups_merge_on_keys_ignoring_empty():
    g = _groups(4, np.array([], int), np.array([], int), [np.array(["p1", "", "p1", None], dtype=object)])
    assert g[0] == g[2] and g[1] != g[0] and g[3] != g[0] and g[1] != g[3]


def test_candidate_pairs_detects_rotated_and_reencoded_copies():
    imgs = [_img(s) for s in range(5)]
    imgs.append(np.rot90(imgs[0]).copy())          # 5 = rotated copy of 0
    imgs.append(np.clip(imgs[1] * 1.1, 0, 255).astype(np.uint8))  # 6 = intensity-scaled copy of 1
    ph = np.stack([hashing.phash_dihedral(i) for i in imgs])
    th = np.stack([hashing.thumbnail(i, 64) for i in imgs])
    p = audit.candidate_pairs(ph, th)
    crit = audit.CRITERIA["primary"](p, {"phash_hamming_max": 8, "ncc_min": 0.95})
    found = {(int(i), int(j)) for i, j, c in zip(p.i, p.j, crit) if c}
    assert (0, 5) in found and (1, 6) in found
    assert not any(i in (2, 3, 4) or j in (2, 3, 4) for i, j in found)
    ident = audit.CRITERIA["strict_identity"](p, {"phash_hamming_max": 8, "ncc_min": 0.95})
    assert (0, 5) not in {(int(i), int(j)) for i, j, c in zip(p.i, p.j, ident) if c}  # rotation needs dihedral


@needs_manifests
def test_audit_outputs_consistent():
    from mritrust.config import manifests_dir
    a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str})
    m = pd.read_csv(manifests_dir() / "images.csv", dtype={"patient_id": str})
    assert len(a) == len(m) == 10264
    fs = m[m.dataset == "figshare"]
    assert len(fs) == 3064 and fs.patient_id.nunique() == 233
    assert fs.label.value_counts().to_dict() == {"glioma": 1426, "pituitary": 930, "meningioma": 708}
    # every Figshare patient has exactly one label and one cvind fold (cvind.mat is patient-wise)
    assert fs.groupby("patient_id").label.nunique().max() == 1
    assert fs.groupby("patient_id").cvind_fold.nunique().max() == 1
    # leak groups never contain two different Figshare patients
    fsa = a[a.dataset == "figshare"]
    assert fsa.groupby("leak_group").linked_pid.nunique().max() == 1

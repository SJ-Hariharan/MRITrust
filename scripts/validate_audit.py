"""Validate the near-duplicate criterion (specificity / what the matches really are).

Writes reports/audit/criterion_validation.json. Evidence used:
* specificity: primary-criterion edges between Kaggle images linked to *different* Figshare
  patients (should be ~0 if the criterion does not fire on merely similar-looking anatomy);
* a fine-detail check: NCC of high-pass (image minus Gaussian blur, sigma=2) 128x128 thumbnails,
  best of 8 transforms, on samples of known copies, same-patient adjacent slices, random pairs,
  and Kaggle no-tumor pairs flagged by the primary criterion.
"""
import json
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from mritrust.config import data_dir, manifests_dir, reports_dir
from mritrust.data.hashing import dihedral

m = pd.read_csv(manifests_dir() / "images.csv").set_index("uid")
a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str}).set_index("uid")
e = pd.read_csv(manifests_dir() / "audit_edges.csv.gz")
_cache = {}

def hp(u, S=128):
    if u not in _cache:
        g = np.asarray(Image.open(data_dir() / m.loc[u, "path"]).convert("L").resize((S, S), Image.Resampling.BOX), np.float32)
        _cache[u] = g - ndimage.gaussian_filter(g, 2.0)
    return _cache[u]

def vn(x):
    v = x.ravel() - x.mean(); return v / (np.linalg.norm(v) + 1e-6)

def hpncc(u, w):
    A = vn(hp(u)); return max(float(A @ vn(t)) for t in dihedral(hp(w)))

def q(s):
    return {"n": int(len(s)), **{f"q{int(p*100)}": round(float(np.quantile(s, p)), 3) for p in (0, .05, .25, .5, .75, .95, 1)}}

kg_e = e[e.uid_i.str.startswith("kg") & e.uid_j.str.startswith("kg") & e.primary]
pi, pj = a.linked_pid.reindex(kg_e.uid_i).to_numpy(), a.linked_pid.reindex(kg_e.uid_j).to_numpy()
both = pd.notna(pi) & pd.notna(pj)
out = {"primary_edges_between_linked_kaggle_images": int(both.sum()),
       "of_which_join_different_patients": int((both & (pi != pj)).sum())}
fs_ids = a.index[a.dataset == "figshare"]
rng = np.random.default_rng(0)
samples = {
    "kaggle_to_figshare_links (known copies)": e[e.uid_i.str.startswith("fs") ^ e.uid_j.str.startswith("fs")].query("ncc_max>=0.95").sample(300, random_state=0),
    "figshare_same_patient_primary_edges (adjacent slices)": e[e.uid_i.str.startswith("fs") & e.uid_j.str.startswith("fs") & e.primary].sample(200, random_state=0),
    "random_figshare_pairs (negatives)": pd.DataFrame({"uid_i": rng.choice(fs_ids, 200), "uid_j": rng.choice(fs_ids, 200)}),
    "kaggle_notumor_primary_edges": kg_e[kg_e.uid_i.str.contains("notumor") & kg_e.uid_j.str.contains("notumor")].sample(300, random_state=0),
}
out["highpass_ncc_128"] = {k: q(np.array([hpncc(x.uid_i, x.uid_j) for x in d.itertuples()])) for k, d in samples.items()}
p = reports_dir() / "audit" / "criterion_validation.json"
p.write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))

"""Contact sheet of near-duplicate pairs close to the decision threshold (for human verification).

Licensing: only Figshare slices (CC BY 4.0) and Kaggle files that are copies of Figshare slices are
shown. Kaggle images from other sources (Br35H, listed on Kaggle as "Data files (c) Original Authors";
SARTAJ) are never rendered, because their redistribution terms are not clearly open.
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from mritrust.config import data_dir, manifests_dir, reports_dir

rng = np.random.default_rng(0)
m = pd.read_csv(manifests_dir() / "images.csv").set_index("uid")
e = pd.read_csv(manifests_dir() / "audit_edges.csv.gz")
prov = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["uid", "provenance"]).set_index("uid").provenance
showable = set(prov.index[prov.isin(["figshare", "figshare_derived"])])
e = e[e.uid_i.isin(showable) & e.uid_j.isin(showable)]
kg = m.index[m.dataset == "kaggle"]
cross = e[e.uid_i.isin(kg) & e.uid_j.isin(kg) & (m.loc[e.uid_i, "source_split"].to_numpy() != m.loc[e.uid_j, "source_split"].to_numpy())]
sets = {
    "primary, NCC 0.95-0.96 (threshold)": cross[cross.primary & (cross.ncc_max < 0.96)],
    "primary, not exact": cross[cross.primary & ~cross.exact & (cross.ncc_max >= 0.96)],
    "rejected: pHash<=8 but NCC<0.95": cross[cross.phash_only & ~cross.ncc_only],
    "Kaggle->Figshare link": e[e.uid_i.str.startswith("fs") ^ e.uid_j.str.startswith("fs")].query("ncc_max>=0.95 and ncc_max<0.97"),
}
rows = sum(min(4, len(v)) for v in sets.values())
fig, axes = plt.subplots(rows, 2, figsize=(5, 2.5 * rows))
r = 0
for title, df in sets.items():
    for _, x in df.sample(min(4, len(df)), random_state=0).iterrows():
        for c, u in enumerate([x.uid_i, x.uid_j]):
            ax = axes[r, c]
            ax.imshow(Image.open(data_dir() / m.loc[u, "path"]).convert("L"), cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{u}\n{m.loc[u,'label']}", fontsize=6)
        axes[r, 0].set_ylabel(f"{title}\nNCC={x.ncc_max:.3f} ham={x.ham_min}", fontsize=6)
        r += 1
fig.tight_layout()
out = reports_dir() / "audit" / "near_duplicate_examples.png"
fig.savefig(out, dpi=110)
print(out, {k: len(v) for k, v in sets.items()})

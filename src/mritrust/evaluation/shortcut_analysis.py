"""Shortcut baselines: can labels be predicted WITHOUT looking at anatomy?

Three feature sets, each fed to a fixed, untuned classifier (no hyper-parameter
search, so the test split is never used for selection):

* ``metadata``     file width, height, aspect ratio, squareness, file mode (L/RGB/…),
                   colour content, file size on disk  -> gradient boosting
* ``intensity``    global grayscale statistics (mean, std, percentiles, fraction of
                   near-black pixels, border-frame mean/std) -> gradient boosting
* ``thumb8``       the image shrunk to 8x8 pixels (64 numbers)  -> logistic regression

If any of these performs far above chance, the dataset contains acquisition /
preprocessing signals a CNN can exploit instead of (or as well as) anatomy.
"""
from __future__ import annotations

import json
import os

# joblib cannot query physical cores inside some sandboxes and HistGradientBoosting
# oversubscribes threads when a GPU training job is running; cap both.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mritrust.config import FIGSHARE_CLASSES, KAGGLE_CLASSES, data_dir, manifests_dir, reports_dir
from mritrust.data.cache import ImageCache


def build_features() -> pd.DataFrame:
    m = pd.read_csv(manifests_dir() / "images.csv")
    cache = ImageCache()
    feats = []
    for r in m.itertuples():
        g = cache.image(r.uid).astype(np.float32)
        b = np.concatenate([g[:13].ravel(), g[-13:].ravel(), g[:, :13].ravel(), g[:, -13:].ravel()])  # 5% frame
        thumb = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((8, 8), Image.Resampling.BOX), np.float32).ravel()
        q = np.percentile(g, [5, 25, 50, 75, 95])
        feats.append({
            "uid": r.uid,
            "m_width": r.width, "m_height": r.height, "m_aspect": r.width / r.height, "m_square": float(r.width == r.height),
            "m_mode_L": float(r.file_mode == "L"), "m_mode_RGB": float(r.file_mode in ("RGB", "RGBA", "P")),
            "m_chroma": r.chroma, "m_filesize": os.path.getsize(data_dir() / r.path),
            "i_mean": g.mean(), "i_std": g.std(), "i_frac_black": (g < 10).mean(),
            **{f"i_p{p}": v for p, v in zip((5, 25, 50, 75, 95), q)},
            "i_border_mean": b.mean(), "i_border_std": b.std(),
            **{f"t_{k}": v for k, v in enumerate(thumb)},
        })
    return pd.DataFrame(feats)


FEATURE_SETS = {"metadata": "m_", "intensity": "i_", "thumb8": "t_"}


def _clf(kind: str):
    if kind == "thumb8":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    return HistGradientBoostingClassifier(max_iter=200, random_state=0)


def evaluate(feats: pd.DataFrame, split: pd.DataFrame, classes: list[str], test_split: pd.DataFrame | None = None) -> list[dict]:
    d = split.merge(feats, on="uid")
    tr = d[d.split == "train"]
    te = d[d.split == "test"] if test_split is None else test_split.merge(feats, on="uid")
    out = []
    for name, prefix in FEATURE_SETS.items():
        cols = [c for c in feats.columns if c.startswith(prefix)]
        # for Figshare all files share one format, so metadata carries (almost) no information:
        clf = _clf(name).fit(tr[cols].to_numpy(), tr.label.to_numpy())
        pred = clf.predict(te[cols].to_numpy())
        out.append({"features": name, "accuracy": float(accuracy_score(te.label, pred)),
                    "macro_f1": float(f1_score(te.label, pred, labels=classes, average="macro", zero_division=0)),
                    "chance_accuracy": float(te.label.value_counts(normalize=True).max()), "test_n": int(len(te))})
    return out


def main(seeds=(0, 1, 2)) -> None:
    feats = build_features()
    sp_dir = manifests_dir() / "splits"
    rows = []
    for proto in ("K-A", "K-B", "K-C", "F-R", "F-P"):
        classes = KAGGLE_CLASSES if proto.startswith("K") else FIGSHARE_CLASSES
        for s in seeds:
            split = pd.read_csv(sp_dir / f"{proto}_seed{s}.csv")
            for r in evaluate(feats, split, classes):
                rows.append({"study": "kaggle" if proto[0] == "K" else "figshare", "protocol": proto, "seed": s, **r})
            if proto == "F-P":
                fx = pd.read_csv(sp_dir / "F-X_seed0.csv")
                for r in evaluate(feats, split, classes, fx):
                    rows.append({"study": "figshare", "protocol": "F-X (trained F-P)", "seed": s, **r})
            if proto == "K-A":  # binary tumour vs no-tumour from metadata alone
                sb = split.assign(label=np.where(split.label == "notumor", "notumor", "tumor"))
                r = evaluate(feats, sb, ["notumor", "tumor"])[0]
                rows.append({"study": "kaggle", "protocol": "K-A binary tumour-vs-none", "seed": s, **r})
    df = pd.DataFrame(rows)
    out = reports_dir() / "shortcuts"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "shortcut_runs.csv", index=False)
    agg = df.groupby(["study", "protocol", "features"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"), macro_f1_mean=("macro_f1", "mean"),
        chance_accuracy=("chance_accuracy", "mean"), test_n=("test_n", "mean"), n_seeds=("seed", "nunique")).reset_index()
    agg.to_csv(out / "shortcut_summary.csv", index=False)
    (out / "shortcut_summary.json").write_text(json.dumps(agg.round(4).to_dict("records"), indent=2))
    print(agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""`mritrust dataset-report`: one consolidated, regenerable dataset audit report.

Writes reports/dataset_audit.md and reports/dataset/ (JSON + figures) from committed manifests
(data/manifests/images.csv, audit_images.csv, splits/) and reports/audit/audit_summary.json.
With the prepared images present it additionally re-decodes every file (corrupt-file check) and
draws example and preprocessing figures (Figshare images only, CC BY 4.0).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from mritrust.config import data_dir, load_config, manifests_dir, reports_dir

BLANK_STD = 5.0          # grayscale std below this (0-255 scale) = effectively blank
DARK_FRAC = 0.95         # more than 95 % near-black pixels


def quality(m: pd.DataFrame) -> dict:
    out = {}
    for ds, g in m.groupby("dataset"):
        out[ds] = {
            "n": int(len(g)),
            "dimensions_top": {f"{w}x{h}": int(n) for (w, h), n in g.groupby(["width", "height"]).size().sort_values(ascending=False).head(6).items()},
            "n_distinct_dimensions": int(g.groupby(["width", "height"]).ngroups),
            "square_fraction": float((g.width == g.height).mean()),
            "stored_mode": g.file_mode.value_counts().to_dict(),
            "colour_content_fraction(chroma>1)": float((g.chroma > 1).mean()),
            "blank_images(std<5)": int((g["std"] < BLANK_STD).sum()),
            "mostly_black_images(>95%)": int((g.frac_black > DARK_FRAC).sum()),
            "mean_intensity_by_class": g.groupby("label")["mean"].mean().round(2).to_dict(),
            "std_intensity_by_class": g.groupby("label")["std"].mean().round(2).to_dict(),
            "black_fraction_by_class": g.groupby("label").frac_black.mean().round(3).to_dict(),
        }
    return out


def decode_check(m: pd.DataFrame) -> dict:
    """Re-open every prepared image; report failures (needs local data)."""
    from PIL import Image
    bad, checked = [], 0
    for p in m.path:
        f = data_dir() / p
        if not f.exists():
            continue
        try:
            with Image.open(f) as im:
                im.load()
            checked += 1
        except Exception as e:  # noqa: BLE001 - any decode failure is a finding
            bad.append({"path": p, "error": type(e).__name__})
    return {"checked": checked, "failed": len(bad), "failures": bad[:20]}


def split_checks(audit: pd.DataFrame, m: pd.DataFrame) -> list[dict]:
    rows = []
    a = audit.set_index("uid")
    pid = m.set_index("uid").patient_id
    for f in sorted((manifests_dir() / "splits").glob("*_seed*.csv")):
        s = pd.read_csv(f)
        proto = f.stem.split("_seed")[0]
        r = {"file": f.name, "protocol": proto, "n": int(len(s)),
             "per_split": s.split.value_counts().to_dict(),
             "per_split_class": {k: v for k, v in s.groupby("split").label.value_counts().unstack(fill_value=0).to_dict("index").items()}}
        parts = s[s.split.isin(["train", "val", "test"])]
        def crossing(key):
            g = parts.assign(k=key.reindex(parts.uid).to_numpy()).dropna(subset=["k"])
            g = g[g.k.astype(str) != ""]
            return int((g.groupby("k").split.nunique() > 1).sum())
        r["patients_crossing_splits"] = crossing(pid.where(m.set_index("uid").dataset == "figshare"))
        r["linked_patients_crossing_splits"] = crossing(a.linked_pid)
        r["near_duplicate_groups_crossing_splits"] = crossing(a.grp_primary.where(a.grp_primary.astype(str) != "0"))
        r["leak_groups_crossing_splits"] = crossing(a.leak_group)
        rows.append(r)
    return rows


def figures(m: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from mritrust.models.data import train_transform, to_tensor_3ch

    made = []
    # class distribution (counts only, no images)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, (ds, g) in zip(ax, m.groupby("dataset")):
        c = g.groupby(["label", "source_split"]).size().unstack(fill_value=0)
        c.plot.bar(stacked=True, ax=a, color=["#0f5e66", "#7aa6ab", "#c7d9db"][: c.shape[1]], width=0.7)
        a.set_title(f"{ds} (n={len(g)})", fontsize=9)
        a.set_xlabel("")
        a.tick_params(labelsize=8)
        a.legend(fontsize=7, title="source split", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=110)
    plt.close(fig)
    made.append("class_distribution.png")
    fs = m[m.dataset == "figshare"]
    if not all((data_dir() / p).exists() for p in fs.path.head(3)):
        return made
    # Figshare samples per class (CC BY 4.0)
    rng = np.random.default_rng(0)
    classes = sorted(fs.label.unique())
    fig, ax = plt.subplots(len(classes), 5, figsize=(9, 5.6))
    for i, c in enumerate(classes):
        g = fs[fs.label == c].drop_duplicates("patient_id")
        for j, p in enumerate(g.path.to_numpy()[rng.choice(len(g), 5, replace=False)]):
            with Image.open(data_dir() / p) as im:
                ax[i, j].imshow(np.asarray(im.convert("L")), cmap="gray")
            ax[i, j].axis("off")
        ax[i, 0].set_title(c, fontsize=9, loc="left")
    fig.suptitle("Figshare brain tumor dataset (Cheng et al.), CC BY 4.0: random slices, one per patient", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figshare_samples.png", dpi=100)
    plt.close(fig)
    made.append("figshare_samples.png")
    # preprocessing before / after
    cfg = load_config()["image"]
    p = fs.path.iloc[0]
    with Image.open(data_dir() / p) as im:
        orig = np.asarray(im.convert("L"))
    g256 = np.asarray(Image.fromarray(orig).resize((cfg["cache_size"],) * 2, Image.Resampling.BILINEAR))
    g224 = np.asarray(Image.fromarray(g256).resize((cfg["input_size"],) * 2, Image.Resampling.BILINEAR))
    import torch
    torch.manual_seed(0)
    tf = train_transform(cfg["input_size"])
    from mritrust.models.data import IMAGENET_MEAN, IMAGENET_STD
    aug = []
    for _ in range(3):
        t = tf(to_tensor_3ch(g256))[0].numpy() * IMAGENET_STD[0] + IMAGENET_MEAN[0]
        aug.append(np.clip(t, 0, 1))
    fig, ax = plt.subplots(1, 6, figsize=(13, 2.6))
    for a, img, t in zip(ax, [orig, g256, g224, *aug],
                         [f"original {orig.shape[1]}x{orig.shape[0]}", f"cache {cfg['cache_size']} px", f"model input {cfg['input_size']} px",
                          "train augmentation 1", "train augmentation 2", "train augmentation 3"]):
        a.imshow(img, cmap="gray", vmin=0, vmax=255 if img.dtype == np.uint8 else 1)
        a.set_title(t, fontsize=8)
        a.axis("off")
    fig.suptitle("Preprocessing: grayscale -> 256 px bilinear -> 224 px -> ImageNet normalisation (augmentation in training only). "
                 "Figshare, CC BY 4.0", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "preprocessing_examples.png", dpi=100)
    plt.close(fig)
    made.append("preprocessing_examples.png")
    return made


def build(decode: bool = True) -> dict:
    m = pd.read_csv(manifests_dir() / "images.csv", dtype={"patient_id": str})
    audit = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str})
    summ = json.loads((reports_dir() / "audit" / "audit_summary.json").read_text())
    out = reports_dir() / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    comp = {ds: {"n": int(len(g)), "by_label": g.label.value_counts().sort_index().to_dict(),
                 "by_source_split_label": {f"{k[0]}/{k[1]}": int(v) for k, v in g.groupby(["source_split", "label"]).size().items()},
                 "patients": int(g.patient_id.nunique()) if ds == "figshare" else None}
            for ds, g in m.groupby("dataset")}
    rep = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "composition": comp,
           "quality": quality(m), "decode_check": decode_check(m) if decode else None,
           "provenance": audit.provenance.value_counts().to_dict(), "splits": split_checks(audit, m)}
    rep["figures"] = figures(m, out)
    (out / "dataset_report.json").write_text(json.dumps(rep, indent=2, default=str))
    write_markdown(rep, summ, reports_dir() / "dataset_audit.md")
    print(f"[dataset-report] -> {reports_dir() / 'dataset_audit.md'}")
    return rep


def _fmt(d: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in d.items())


def write_markdown(r: dict, a: dict, path: Path) -> None:
    c, q = r["composition"], r["quality"]
    k, f = c.get("kaggle", {}), c.get("figshare", {})
    dc = r["decode_check"]
    L = ["# Dataset audit (generated by `mritrust dataset-report`; do not edit by hand)", "",
         f"Generated {r['generated_at']} from `data/manifests/` and `reports/audit/audit_summary.json`. Detailed duplicate and "
         "linkage tables: [reports/audit/AUDIT_REPORT.md](audit/AUDIT_REPORT.md). Methods: [docs/METHODOLOGY.md](../docs/METHODOLOGY.md).", "",
         "## 1. Sources and licences", "",
         "| dataset | role | source | licence | images |", "|---|---|---|---|---|",
         f"| Figshare brain tumor dataset (Cheng et al. 2015/2016), article 1512427 v8 | **primary** (train/val/test, patient-grouped) | "
         f"figshare.com, MD5-verified download | CC BY 4.0 | {f.get('n')} slices, {f.get('patients')} patients |",
         f"| Brain Tumor MRI Dataset v2 (Nickparvar, Kaggle) | the ~7,200-image 4-class dataset of the original project brief; used "
         f"to **measure leakage** and as a source-shift stress test (F-X) | kaggle.com via kagglehub | listed CC BY 4.0; compiles "
         f"Figshare (CC BY 4.0), SARTAJ (listing: MIT) and Br35H (\"© Original Authors\") | {k.get('n')} images |", "",
         "## 2. Composition", "",
         f"- Figshare: {_fmt(f.get('by_label', {}))}. Every patient has a single tumour type. Expert tumour masks for every slice.",
         f"- Kaggle v2: {_fmt(k.get('by_source_split_label', {}))}. No patient identifiers are distributed.",
         f"- Provenance (Kaggle images linked to a Figshare slice by NCC >= 0.95 over 8 transforms): {_fmt(r['provenance'])}.", "",
         "![Class distribution](dataset/class_distribution.png)", "",
         "## 3. Image integrity and quality", "",
         "Decode check (every prepared file re-opened): " + (f"{dc['checked']} decoded, **{dc['failed']} failed**." if dc else "not run (data absent)."), "",
         "| | Figshare | Kaggle v2 |", "|---|---|---|"]
    for key, label in (("n_distinct_dimensions", "distinct image sizes"), ("dimensions_top", "most common sizes"),
                       ("square_fraction", "square images"), ("stored_mode", "stored colour mode"),
                       ("colour_content_fraction(chroma>1)", "images with colour content"),
                       ("blank_images(std<5)", f"blank images (std < {BLANK_STD})"), ("mostly_black_images(>95%)", "> 95 % black pixels"),
                       ("mean_intensity_by_class", "mean intensity by class"), ("black_fraction_by_class", "black-pixel fraction by class")):
        def v(ds):
            x = q.get(ds, {}).get(key)
            return _fmt(x) if isinstance(x, dict) else (f"{x:.3f}" if isinstance(x, float) else str(x))
        L.append(f"| {label} | {v('figshare')} | {v('kaggle')} |")
    L += ["", "Findings: Figshare is nearly homogeneous (single-channel int16 converted to 8-bit; " +
          _fmt(q.get("figshare", {}).get("dimensions_top", {})) + "), so file format carries no class information within it. Kaggle v2 mixes sizes and colour modes, and these differ by class (e.g. almost all \"notumor\" "
          "files are non-512 and RGB); file metadata alone separates tumour from no-tumour (see reports/results/RESULTS.md, "
          "shortcut baselines). Preprocessing converts everything to grayscale and resizes to a fixed size, which removes the "
          "colour-mode and size cues but not border, cropping or intensity-histogram differences.", "",
          "## 4. Duplicates and near-duplicates", "",
          f"Pooled images audited: {a['n_images']}. Criteria: " + "; ".join(f"`{k2}` = {v2}" for k2, v2 in a["criteria"].items()) + ".", "",
          f"- Figshare internal: {_fmt(a['figshare_internal'])}. Near-duplicate groups never span patients, so patient grouping "
          "also contains them.",
          "- Kaggle v2 official split, test images sharing a duplicate group with a training image: " +
          "; ".join(f"{k2} {v2['kaggle_official_split_leakage']['test_images_sharing_group_with_train']}/"
                    f"{v2['kaggle_official_split_leakage']['test_images']}" for k2, v2 in a["duplicates"].items()) + ".",
          f"- Kaggle v2 official split, patient overlap (via Figshare linkage): {_fmt(a['kaggle_official_split_patient_overlap'])}.",
          f"- Duplicate group OR shared patient: {a['kaggle_official_split_leakage_dup_or_patient']['test_images_sharing_group_with_train']} "
          f"of {a['kaggle_official_split_leakage_dup_or_patient']['test_images']} official test images "
          f"({a['kaggle_official_split_leakage_dup_or_patient']['fraction']:.1%}).",
          f"- Kaggle labels that disagree with the linked Figshare label: {a['linkage']['label_mismatch_kaggle_vs_figshare']}.", "",
          "Conclusion: the Kaggle v2 official train/test split is not a valid held-out evaluation; random image-level splits of "
          "either dataset leak patients. The detection threshold was validated on known pairs (reports/audit/criterion_validation.json).", "",
          "## 5. Split methodology and verification", "",
          "Primary protocol **F-P**: Figshare split by real patient ID into train/val/test (65/15/20 % of slices, stratified by "
          "class at patient level), three seeds. Validation is used for early stopping and model selection, test only once per run. "
          "Preprocessing has no fitted statistics (fixed ImageNet normalisation); augmentation is applied only to training batches. "
          "Split files are pinned by SHA-256 (`data/manifests/splits/SHA256SUMS`) and checked by `mritrust verify` and before every "
          "training run. Other protocols exist to measure leakage (see docs/METHODOLOGY.md).", "",
          "| split file | n | train / val / test | patients crossing | linked patients crossing | near-dup groups crossing | leak groups crossing |",
          "|---|---|---|---|---|---|---|"]
    for s in r["splits"]:
        ps = s["per_split"]
        L.append(f"| {s['file']} | {s['n']} | {ps.get('train', 0)} / {ps.get('val', 0)} / {ps.get('test', 0)} | {s['patients_crossing_splits']} | "
                 f"{s['linked_patients_crossing_splits']} | {s['near_duplicate_groups_crossing_splits']} | {s['leak_groups_crossing_splits']} |")
    L += ["", "Non-zero crossings are expected for the deliberately leaky or partial protocols: K-A (official split), F-R "
          "(random image split) and K-B (duplicate-grouped only). F-P and K-C must show zeros; for K-C this can only be "
          "checked for the Kaggle images whose patient was recovered through Figshare linkage.", "",
          "## 6. Preprocessing", "",
          "![Preprocessing](dataset/preprocessing_examples.png)" if "preprocessing_examples.png" in r["figures"] else "", "",
          "![Samples](dataset/figshare_samples.png)" if "figshare_samples.png" in r["figures"] else "", "",
          "## 7. Known limitations and suitability", "",
          "- Suitable for: a leakage-aware **tumour-type** classification experiment on curated tumour-containing slices with "
          "patient-independent evaluation (F-P).",
          "- Not suitable for: tumour detection (no tumour-negative slices from the same source), whole-scan reading, other "
          "sequences, or generalisation claims (one source, two hospitals, 2005-2010).",
          "- Patient-independent evaluation is guaranteed only for Figshare (real patient IDs). Kaggle v2 has no IDs; its "
          "non-Figshare part cannot be grouped by patient, so K-C and F-X are only partly patient-controlled.",
          "- No demographic, scanner or acquisition metadata: subgroup analysis is impossible.",
          f"- Labels are as published; {a['linkage']['label_mismatch_kaggle_vs_figshare']} Kaggle labels contradict the linked "
          "Figshare label, and Figshare labels were not re-reviewed.",
          _bdx_line(), ""]
    path.write_text("\n".join(L).rstrip("\n") + "\n")


def _bdx_line() -> str:
    p = reports_dir() / "external" / "bdneuro" / "audit_summary.json"
    if not p.exists():
        return "- No external cohort has been audited in this checkout."
    b = json.loads(p.read_text())
    return (f"- An independent external cohort was searched for; the one candidate (BDNeuro-MRI v9, {b['n_images']} images) had "
            f"{b['excluded_not_independent']} images ({b['excluded_not_independent'] / b['n_images']:.1%}) duplicating Kaggle v2 or "
            "Figshare and was withdrawn as an external test (docs/EXTERNAL_BDNEURO.md).")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-decode", action="store_true", help="skip re-decoding every image")
    a = ap.parse_args(argv)
    build(decode=not a.no_decode)


if __name__ == "__main__":
    main()

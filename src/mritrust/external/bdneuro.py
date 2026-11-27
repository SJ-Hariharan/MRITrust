"""BD-X: independent-source stress test on BDNeuro-MRI v9 (protocol: docs/EXTERNAL_BDNEURO.md).

  mritrust bdx download   # Mendeley Data v9 zip (~112 MB), sha256-verified
  mritrust bdx prepare    # manifest + fingerprints + 256 px cache, read straight from the zip
  mritrust bdx audit      # near-duplicates within BDNeuro and against Figshare + Kaggle
  mritrust bdx evaluate   # the four F-P seed-0 checkpoints, ONCE (refuses to overwrite results)

Nothing here trains, tunes or selects a model. Results go to reports/external/bdneuro/ and are
never pooled with the Figshare/Kaggle numbers.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

from mritrust.config import FIGSHARE_CLASSES, cache_dir, interim_dir, load_config, manifests_dir, raw_dir, reports_dir, runs_dir
from mritrust.data import hashing

VERSION = 9
DATASET_ID = "zwr4ntf94j"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}?version={VERSION}"
FILES_API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}/files?folder_id=root&version={VERSION}"
ZIP_NAME = "Brain_Tumor_MRI_Dataset_Final.zip"
ZIP_SHA256 = "0d8fdb6a88b2c65019c11abfd20e0693ffb7b2296955598202303840b9be0c24"
ZIP_SIZE = 112_284_346
LICENCE = "CC BY 4.0"
CITATION = ("Hira MIK, Hossain MS, Bithee MMA, Sara US, Hasan MM, Towsif AA, Ahmed MK. BDNeuro-MRI: A Bangladeshi "
            "Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification. Mendeley Data, V9, 2026. "
            "doi:10.17632/zwr4ntf94j.9")
CLASS_MAP = {"glioma": "glioma", "meningioma": "meningioma", "pituitary": "pituitary",
             "no_tumor": "notumor", "notumor": "notumor", "no tumor": "notumor", "no_tumour": "notumor"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
MODELS = ["F-P__resnet18_ft__s0", "F-P__smallcnn__s0", "F-P__resnet18_frozen__s0", "F-P__efficientnet_b0_ft__s0"]
PRIMARY = "F-P__resnet18_ft__s0"


def _raw() -> Path:
    return raw_dir() / "bdneuro"


def _manifest() -> Path:
    return manifests_dir() / "external" / "bdneuro_v9_images.csv"


def _out() -> Path:
    return reports_dir() / "external" / "bdneuro"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- download
def _get_json(url: str, tries: int = 5):
    import urllib.error
    import urllib.request

    from mritrust.data.download import UA

    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=dict(UA)), timeout=60) as r:
                return json.load(r)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:  # Mendeley API is intermittently 502/503
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}/{tries - 1} for {url}: {e}")
            time.sleep(5 * (k + 1))


def download() -> None:
    from mritrust.data.download import _fetch

    out = _raw()
    out.mkdir(parents=True, exist_ok=True)
    try:
        meta = _get_json(API, tries=3)
        lic = (meta.get("data_licence") or {}).get("short_name")
        if meta.get("version") != VERSION or lic != LICENCE:
            sys.exit(f"record changed (version {meta.get('version')}, licence {lic}); re-verify before use")
    except OSError as e:  # the metadata endpoint is flaky; the pinned sha256 below still fixes the exact bytes
        print(f"warning: could not re-read the record metadata ({e}); using the licence verified on 2026-11-27 "
              f"(docs/EXTERNAL_BDNEURO.md)")
        meta, lic = {"doi": f"10.17632/{DATASET_ID}.{VERSION}"}, LICENCE + " (verified 2026-11-27, not re-checked)"
    files = _get_json(FILES_API)
    f = next((x for x in files if x.get("filename") == ZIP_NAME), None)
    if f is None or f["content_details"].get("sha256_hash") != ZIP_SHA256:
        sys.exit(f"{ZIP_NAME} missing from the v{VERSION} file list or its checksum changed; re-verify before use")
    url = f["content_details"]["download_url"]
    dest = out / ZIP_NAME
    if not dest.exists() or _sha256(dest) != ZIP_SHA256:
        print(f"downloading {ZIP_NAME} ({ZIP_SIZE / 1e6:.0f} MB) from Mendeley Data v{VERSION}")
        _fetch(url, dest, ZIP_SIZE)
    got = _sha256(dest)
    if got != ZIP_SHA256:
        dest.unlink()
        sys.exit(f"sha256 mismatch ({got}); file removed")
    rec = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "record": f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}",
           "doi": meta.get("doi", {}).get("id") if isinstance(meta.get("doi"), dict) else meta.get("doi"),
           "version": VERSION, "licence": lic, "file": ZIP_NAME, "size": dest.stat().st_size, "sha256": got}
    (out / "source.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


# --------------------------------------------------------------------------- prepare
def safe_members(z: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, str, str]]:
    """(member, release_split, label) for image members; refuses unsafe paths."""
    out = []
    for info in z.infolist():
        name = info.filename
        if info.is_dir():
            continue
        p = PurePosixPath(name)
        if name.startswith("/") or "\\" in name or ".." in p.parts or (len(name) > 1 and name[1] == ":"):
            raise ValueError(f"unsafe path in archive: {name!r}")
        if p.suffix.lower() not in IMAGE_EXT or len(p.parts) != 3:
            continue  # data images live at <split>/<class>/<file>; top-level PNGs are documentation figures
        parts = [x.lower() for x in p.parts]
        split = next((s for s in ("train", "val", "test") if s in parts), None)
        label = next((CLASS_MAP[x] for x in parts if x in CLASS_MAP), None)
        if split is None or label is None:
            raise ValueError(f"cannot parse split/class from {name!r}")
        out.append((info, split, label))
    return out


def prepare() -> None:
    from mritrust.data.cache import load_gray_resized  # noqa: F401  (same resize as the training cache)

    cfg = load_config()
    thumb, size = cfg["audit"]["thumb_size"], cfg["image"]["cache_size"]
    zp = _raw() / ZIP_NAME
    if _sha256(zp) != ZIP_SHA256:
        sys.exit("zip checksum mismatch; run `mritrust bdx download`")
    rows, ph, th, cache = [], [], [], []
    Image.MAX_IMAGE_PIXELS = 50_000_000
    with zipfile.ZipFile(zp) as z:
        for k, (info, split, label) in enumerate(sorted(safe_members(z), key=lambda t: t[0].filename)):
            raw = z.read(info)
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                mode, (w, h) = im.mode, im.size
                gray = hashing.to_gray_u8(im)
                chroma = 0.0
                if mode in ("RGB", "RGBA", "P", "CMYK"):
                    rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
                    chroma = float(np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean())
                g = im.convert("L")
                cache.append(np.asarray(g.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8))
            rows.append({"uid": f"bd_{k:05d}", "dataset": "bdneuro_v9", "release_split": split, "label": label,
                         "member": info.filename, "width": w, "height": h, "file_mode": mode, "chroma": chroma,
                         "mean": float(gray.mean()), "std": float(gray.std()), "frac_black": float((gray < 10).mean()),
                         "file_sha256": hashlib.sha256(raw).hexdigest(), "pixel_md5": hashing.pixel_md5(gray)})
            ph.append(hashing.phash_dihedral(gray))
            th.append(hashing.thumbnail(gray, thumb).astype(np.float16))
    df = pd.DataFrame(rows)
    _manifest().parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_manifest(), index=False)
    (interim_dir()).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(interim_dir() / "bdneuro_fingerprints.npz", uid=df.uid.to_numpy(), phash8=np.stack(ph), thumb=np.stack(th))
    cache_dir().mkdir(parents=True, exist_ok=True)
    np.save(cache_dir() / f"bdneuro_images_{size}.npy", np.stack(cache))
    print(df.groupby(["release_split", "label"]).size().unstack(fill_value=0))
    print(f"{len(df)} images -> {_manifest()}")


# --------------------------------------------------------------------------- audit
def audit() -> None:
    from mritrust.data.audit import CRITERIA, _groups, candidate_pairs

    c = load_config()["audit"]
    bd = pd.read_csv(_manifest())
    fb = np.load(interim_dir() / "bdneuro_fingerprints.npz", allow_pickle=False)
    fr = np.load(interim_dir() / "fingerprints.npz", allow_pickle=True)
    ref = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "dataset", "pixel_md5"]).set_index("uid").loc[fr["uid"]]
    prov = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["uid", "provenance"]).set_index("uid").provenance
    n_ref = len(ref)
    ph = np.concatenate([fr["phash8"], fb["phash8"]])
    th = np.concatenate([fr["thumb"], fb["thumb"]])
    pairs = candidate_pairs(ph, th)
    prim = CRITERIA["primary"](pairs, c)
    i, j = pairs.i[prim], pairs.j[prim]
    md5 = np.concatenate([ref.pixel_md5.to_numpy(), bd.pixel_md5.to_numpy()])
    is_bd = np.arange(len(md5)) >= n_ref
    # exact (pixel) matches are added through the md5 key
    cross = (is_bd[i] != is_bd[j])
    within = is_bd[i] & is_bd[j]
    link_fs, link_kg = np.zeros(len(bd), bool), np.zeros(len(bd), bool)
    ref_ds = ref.dataset.to_numpy()
    for a, b in zip(i[cross], j[cross]):
        r, q = (a, b - n_ref) if b >= n_ref else (b, a - n_ref)
        (link_fs if ref_ds[r] == "figshare" else link_kg)[q] = True
    ref_md5 = set(ref.pixel_md5)
    exact_ref = bd.pixel_md5.isin(ref_md5).to_numpy()
    # within-BD duplicate groups (exact + primary)
    wi, wj = i[within] - n_ref, j[within] - n_ref
    grp = _groups(len(bd), wi, wj, [bd.pixel_md5.to_numpy()])
    bd["bd_dup_group"] = grp
    bd["links_figshare"] = link_fs
    bd["links_kaggle"] = link_kg
    bd["exact_copy_of_reference"] = exact_ref
    bd["excluded_not_independent"] = link_fs | link_kg | exact_ref
    # duplicate groups spanning the release partitions
    span = bd.groupby("bd_dup_group").release_split.nunique()
    # Kaggle images matched: which provenance (Figshare-derived vs not)?
    kg_prov = {}
    for a, b in zip(i[cross], j[cross]):
        r = a if a < n_ref else b
        if ref_ds[r] == "kaggle":
            p = prov.get(ref.index[r], "unknown")
            kg_prov[p] = kg_prov.get(p, 0) + 1
    summ = {
        "criterion": "primary: pHash Hamming <= {} and NCC64 >= {} (best of 8 dihedral transforms), plus exact pixel MD5".format(c["phash_hamming_max"], c["ncc_min"]),
        "n_images": int(len(bd)), "by_class": bd.label.value_counts().to_dict(),
        "by_release_split": bd.groupby(["release_split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "images_near_duplicating_figshare": int(link_fs.sum()), "images_near_duplicating_kaggle": int(link_kg.sum()),
        "images_exact_copy_of_figshare_or_kaggle": int(exact_ref.sum()),
        "kaggle_match_edges_by_kaggle_provenance": kg_prov,
        "excluded_not_independent": int(bd.excluded_not_independent.sum()),
        "excluded_by_class": bd[bd.excluded_not_independent].label.value_counts().to_dict(),
        "within_bdneuro_exact_duplicate_images": int(bd.pixel_md5.duplicated(keep=False).sum()),
        "within_bdneuro_primary_edges": int(len(wi)),
        "within_bdneuro_dup_groups_size_gt1": int((bd.bd_dup_group.value_counts() > 1).sum()),
        "images_in_dup_groups_size_gt1": int(bd.bd_dup_group.map(bd.bd_dup_group.value_counts()).gt(1).sum()),
        "dup_groups_spanning_release_partitions": int((span > 1).sum()),
        "dup_groups_with_conflicting_labels": int((bd.groupby("bd_dup_group").label.nunique() > 1).sum()),
        "acquisition_metadata_by_class": bd.groupby("label").agg(
            width_median=("width", "median"), height_median=("height", "median"),
            frac_rgb_file=("file_mode", lambda s: float((s != "L").mean())), chroma_mean=("chroma", "mean"),
            intensity_mean=("mean", "mean"), frac_black_mean=("frac_black", "mean")).round(4).to_dict(orient="index"),
    }
    # label agreement with the matched reference image (best NCC match per BDNeuro image)
    lab_ref = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "label", "patient_id"], dtype={"patient_id": str}).set_index("uid").loc[ref.index]
    best = {}
    for a, b, v in zip(i[cross], j[cross], pairs.ncc_max[prim][cross]):
        r, q = (a, b - n_ref) if b >= n_ref else (b, a - n_ref)
        if q not in best or v > best[q][1]:
            best[q] = (r, v)
    bd["matched_ref_uid"] = [ref.index[best[q][0]] if q in best else "" for q in range(len(bd))]
    bd["matched_ref_label"] = [lab_ref.label.iloc[best[q][0]] if q in best else "" for q in range(len(bd))]
    m = bd.matched_ref_uid != ""
    agree = bd[m].label == bd[m].matched_ref_label
    summ["label_agreement_with_matched_reference"] = {
        "n_matched": int(m.sum()), "agree": int(agree.sum()),
        "disagreements_by_bd_label_vs_ref_label": bd[m & (bd.label != bd.matched_ref_label)].groupby(["label", "matched_ref_label"]).size().rename("n").reset_index().to_dict(orient="records")}
    # residual (unmatched) images: how close is their nearest Figshare slice? (thumbnail NCC, best of 8 transforms)
    from mritrust.data.audit import _ncc_vectors
    fs_idx = np.flatnonzero(ref_ds == "figshare")
    v_fs = _ncc_vectors(fr["thumb"][fs_idx])
    res = np.flatnonzero(~bd.excluded_not_independent.to_numpy())
    best_ncc = np.full(len(res), -1.0)
    for k in range(8):
        np.maximum(best_ncc, (_ncc_vectors(fb["thumb"][res], k) @ v_fs.T).max(1), out=best_ncc)
    # reference: nearest *other-patient* vs nearest same-patient Figshare slice is not available here, so give
    # the distribution and how many exceed thresholds used in the audit calibration
    summ["residual_images_max_ncc_to_any_figshare_slice"] = {
        "n": int(len(res)), "quantiles": {q: round(float(np.quantile(best_ncc, q)), 4) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "n_ge_0.90": int((best_ncc >= 0.90).sum()), "n_ge_0.85": int((best_ncc >= 0.85).sum())}
    bd.to_csv(_manifest(), index=False)
    _out().mkdir(parents=True, exist_ok=True)
    (_out() / "audit_summary.json").write_text(json.dumps(summ, indent=2, default=int))
    print(json.dumps(summ, indent=2, default=int))


# --------------------------------------------------------------------------- evaluate
def _cluster_ci(y, probs, clusters, classes, n_boot=1000, seed=0):
    from mritrust.evaluation.metrics import class_wise_with_ci, cluster_bootstrap

    return cluster_bootstrap(y, probs, clusters, n_boot=n_boot, seed=seed), class_wise_with_ci(y, probs, clusters, classes, n_boot=n_boot, seed=seed)


def evaluate(force: bool = False) -> None:
    import torch

    from mritrust.evaluation.metrics import point_metrics
    from mritrust.models.architectures import build_model
    from mritrust.models.data import eval_transform, to_tensor_3ch

    out = _out()
    res_path = out / "bdx_results.json"
    if res_path.exists() and not force:
        sys.exit(f"{res_path} exists: BD-X is evaluated once (protocol step 7). Not overwriting.")
    bd = pd.read_csv(_manifest())
    if "excluded_not_independent" not in bd:
        sys.exit("run `mritrust bdx audit` first")
    size = load_config()["image"]["cache_size"]
    imgs = np.load(cache_dir() / f"bdneuro_images_{size}.npy", mmap_mode="r")
    row = {u: k for k, u in enumerate(bd.uid)}
    test = bd[(bd.label != "notumor") & ~bd.excluded_not_independent].copy()
    neg = bd[(bd.label == "notumor") & ~bd.excluded_not_independent].copy()
    classes = FIGSHARE_CLASSES
    results = {"protocol": "docs/EXTERNAL_BDNEURO.md", "dataset": CITATION, "licence": LICENCE,
               "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "primary_model": PRIMARY,
               "test_n": int(len(test)), "test_by_class": test.label.value_counts().to_dict(),
               "n_clusters": int(test.bd_dup_group.nunique()), "notumor_n": int(len(neg)),
               "excluded_not_independent": int(bd.excluded_not_independent.sum()),
               "cluster_unit": "within-BDNeuro duplicate group (no patient IDs exist; CIs likely too narrow)",
               "models": {}}
    preds_all = []
    for run in MODELS:
        ck_path = runs_dir() / run / "best.pt"
        if not ck_path.exists():
            results["models"][run] = "checkpoint missing"
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        model = build_model(ck["model_name"], len(ck["classes"]), pretrained=False)
        model.load_state_dict(ck["model"])
        model.eval()
        assert ck["classes"] == classes
        tf = eval_transform(ck.get("input_size", 224))

        @torch.inference_mode()
        def probs_for(uids):
            out_, batch = [], []
            for u in uids:
                batch.append(tf(to_tensor_3ch(imgs[row[u]])))
                if len(batch) == 64:
                    out_.append(torch.softmax(model(torch.stack(batch)), 1).numpy())
                    batch = []
            if batch:
                out_.append(torch.softmax(model(torch.stack(batch)), 1).numpy())
            return np.concatenate(out_)

        p = probs_for(test.uid)
        y = test.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
        m = point_metrics(y, p, classes)
        m.pop("reliability", None)
        m["ci95"], m["class_wise"] = _cluster_ci(y, p, test.bd_dup_group.to_numpy(), classes)
        m["by_release_split"] = {s: {"n": int((test.release_split == s).sum()),
                                     "accuracy": float((p.argmax(1) == y)[(test.release_split == s).to_numpy()].mean())}
                                 for s in ("train", "val", "test")}
        pn = probs_for(neg.uid) if len(neg) else np.zeros((0, 3))
        m["notumor_images"] = {"n": int(len(neg)),
                               "predicted_class_counts": {c: int((pn.argmax(1) == i).sum()) for i, c in enumerate(classes)},
                               "top_score_median": float(np.median(pn.max(1))) if len(pn) else None,
                               "frac_top_score_ge_0.9": float((pn.max(1) >= 0.9).mean()) if len(pn) else None}
        results["models"][run] = m
        d = test[["uid", "label", "release_split", "bd_dup_group"]].copy()
        for k, c in enumerate(classes):
            d[f"p_{c}"] = p[:, k]
        d["pred"] = [classes[k] for k in p.argmax(1)]
        d["run"] = run
        preds_all.append(d)
        print(f"{run}: n={len(test)} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} CI={m['ci95'].get('macro_f1')}")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(preds_all).to_csv(out / "bdx_predictions.csv.gz", index=False)
    res_path.write_text(json.dumps(results, indent=1))


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "download":
        download()
    elif cmd == "prepare":
        prepare()
    elif cmd == "audit":
        audit()
    elif cmd == "evaluate":
        evaluate(force="--force" in argv)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

"""`mritrust reliability`: calibration, abstention and OOD evaluation of the selected model,
and the model manifest that the app loads.

Pre-declared choices (fixed in code before the step was first run; none is tuned on the test
split or on any OOD set):

* Temperature T: fitted on the validation split of the selected run (NLL).
* Abstention threshold tau on the calibrated top-class probability: ``choose_threshold`` on
  validation (selective risk <= 1 %, coverage >= 80 %, floor 0.5).
* Deployed OOD detector: Mahalanobis distance of the penultimate embedding (training-split class
  means, shared Ledoit-Wolf covariance). Threshold: 95th percentile of validation scores, i.e.
  about 5 % of in-distribution inputs are expected to be flagged. MSP, entropy and energy are
  evaluated for comparison only.
* In-distribution reference for detection metrics: the held-out F-P test split.
* OOD sets, each answering a different question:
    - ``kaggle_no_tumour``: Kaggle v2 "notumor" slices (Br35H/SARTAJ origin). The model has no
      "no tumour" class; this is the most consequential failure mode for misuse.
    - ``fx_source_shift``: non-Figshare Kaggle tumour slices (same label space, other sources).
      Not truly OOD semantically; flagging them is desirable but they are tumour-type images.
    - synthetic corruptions of the F-P test images: intensity inversion, heavy Gaussian noise
      (sigma = 0.25 on a [0, 1] scale), and pure uniform noise images.
  Images are used for local evaluation only; only aggregate numbers are committed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from mritrust.config import REPO_ROOT, MissingInput, load_config, manifests_dir, reports_dir, runs_dir
from mritrust.data.cache import ImageCache
from mritrust.data.split import verify_split_file
from mritrust.models.architectures import build_model
from mritrust.models.data import IMAGENET_MEAN, IMAGENET_STD, eval_transform, frame_for, to_tensor_3ch
from mritrust.reliability.calibration import (
    calibrated_probs,
    calibration_summary,
    choose_threshold,
    risk_coverage,
    selective_metrics,
)
from mritrust.reliability.ood import FeatureExtractor, MahalanobisModel, detection_metrics, id_threshold, logit_scores

MANIFEST_PATH = REPO_ROOT / "artifacts" / "model_manifest.json"
STATS_NAME = "reliability_stats.npz"
MANIFEST_VERSION = 1


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class ArrayImages(Dataset):
    """uint8 grayscale arrays -> normalised 3-channel tensors (the canonical eval preprocessing)."""

    def __init__(self, arrays, size: int):
        self.arrays, self.tf = arrays, eval_transform(size)

    def __len__(self):
        return len(self.arrays)

    def __getitem__(self, i):
        return self.tf(to_tensor_3ch(self.arrays[i]))


@torch.inference_mode()
def logits_and_features(model, model_name: str, arrays, size: int, device: torch.device, batch: int = 64):
    fx = FeatureExtractor(model, model_name)
    model.eval()
    L, F = [], []
    try:
        for x in DataLoader(ArrayImages(arrays, size), batch_size=batch, shuffle=False):
            L.append(model(x.to(device)).float().cpu().numpy())
            F.append(fx.feats.float().cpu().numpy())
    finally:
        fx.remove()
    return np.concatenate(L), np.concatenate(F)


def synthetic_sets(arrays: list[np.ndarray], seed: int = 0) -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    inv = [255 - a for a in arrays]
    noisy = [np.clip(a.astype(np.float32) + rng.normal(0, 0.25 * 255, a.shape), 0, 255).astype(np.uint8) for a in arrays]
    pure = [rng.integers(0, 256, a.shape, dtype=np.uint8) for a in arrays]
    return {"synthetic_inverted": inv, "synthetic_heavy_noise": noisy, "synthetic_uniform_noise": pure}


def _thin(d: dict, k: int = 200) -> dict:
    n = len(d["coverage"])
    idx = np.unique(np.linspace(0, n - 1, min(k, n)).astype(int))
    return {"coverage": np.round(d["coverage"][idx], 4).tolist(), "risk": np.round(d["risk"][idx], 4).tolist(),
            "threshold": np.round(d["threshold"][idx], 4).tolist(), "aurc": d["aurc"]}


def _hist(values: np.ndarray, edges: np.ndarray) -> list[int]:
    return np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)[0].astype(int).tolist()


def run(run_name: str | None = None, device: str = "cpu") -> dict:
    sel_path = reports_dir() / "selection" / "model_selection.json"
    if run_name is None:
        if not sel_path.exists():
            raise MissingInput("No model selection found. Run `mritrust select` first (reads runs/*/metrics.json).")
        run_name = json.loads(sel_path.read_text())["selected_run"]
    run_dir = runs_dir() / run_name
    ckpt = run_dir / "best.pt"
    if not ckpt.exists():
        raise MissingInput(f"No checkpoint at {ckpt}. Train the run or import it (see README).")
    cfg = load_config()
    size, cache_size = cfg["image"]["input_size"], cfg["image"]["cache_size"]
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    classes, model_name, protocol, seed = ck["classes"], ck["model_name"], ck["protocol"], ck["seed"]
    dev = torch.device(device)
    model = build_model(model_name, len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    split_path = manifests_dir() / "splits" / f"{protocol}_seed{seed}.csv"
    split_sha = verify_split_file(split_path)
    split = pd.read_csv(split_path)
    cache = ImageCache()
    fr = {s: frame_for(split, classes, s) for s in ("train", "val", "test")}

    def arrays(uids):
        return [np.asarray(cache.image(u)) for u in uids]

    print(f"[reliability] {run_name}: computing logits/embeddings on {device}")
    out = {}
    for s, f in fr.items():
        out[s] = logits_and_features(model, model_name, arrays(f.uid), size, dev)
        print(f"  {s}: {len(f)}")
    fx = frame_for(pd.read_csv(manifests_dir() / "splits" / "F-X_seed0.csv"), classes, "test")
    images = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "dataset", "label"])
    nt = images[(images.dataset == "kaggle") & (images.label == "notumor")]
    test_arrays = arrays(fr["test"].uid)
    ood_arrays = {"kaggle_no_tumour": arrays(nt.uid), "fx_source_shift": arrays(fx.uid), **synthetic_sets(test_arrays, seed=0)}
    ood = {}
    for k, a in ood_arrays.items():
        ood[k] = logits_and_features(model, model_name, a, size, dev)
        print(f"  {k}: {len(a)}")

    y = {s: f.y.to_numpy().astype(int) for s, f in fr.items()}
    # ---- calibration (fit on val) ----
    from mritrust.reliability.calibration import fit_temperature
    T = fit_temperature(out["val"][0], y["val"])
    cal = {s: calibration_summary(out[s][0], y[s], T) for s in ("val", "test")}
    # ---- abstention (tau on val, calibrated) ----
    pv = calibrated_probs(out["val"][0], T)
    pt = calibrated_probs(out["test"][0], T)
    cv, ct = pv.max(1), pt.max(1)
    okv, okt = pv.argmax(1) == y["val"], pt.argmax(1) == y["test"]
    thr = choose_threshold(cv, okv)
    tau = thr["threshold"]
    sel_test = selective_metrics(ct, okt, tau)
    per_class_abst = {c: selective_metrics(ct[y["test"] == i], okt[y["test"] == i], tau) for i, c in enumerate(classes)}
    rc = {"val": _thin(risk_coverage(cv, okv)), "test": _thin(risk_coverage(ct, okt))}
    # ---- OOD ----
    maha = MahalanobisModel.fit(out["train"][1], y["train"], len(classes))
    def all_scores(logits, feats):
        s = logit_scores(logits, T)
        s["mahalanobis"] = maha.score(feats)
        return s
    sv, st = all_scores(*out["val"]), all_scores(*out["test"])
    so = {k: all_scores(*v) for k, v in ood.items()}
    thresholds = {k: id_threshold(sv[k], 0.95) for k in sv}
    detection = {k: {name: detection_metrics(st[name], so[k][name], thresholds[name]) for name in sv} for k in so}
    # how the deployed rules act on each set (abstain OR ood flag)
    def decision_mix(logits, feats):
        p = calibrated_probs(logits, T)
        flag = maha.score(feats) >= thresholds["mahalanobis"]
        low = p.max(1) < tau
        counts = pd.Series(p.argmax(1)).map(dict(enumerate(classes))).value_counts().to_dict()
        return {"n": int(len(p)), "ood_flagged": float(flag.mean()), "abstained_low_confidence": float(low.mean()),
                "would_show_a_class": float((~flag & ~low).mean()), "predicted_class_counts": {k: int(v) for k, v in counts.items()},
                "mean_calibrated_confidence": float(p.max(1).mean())}
    mix = {"test (in-distribution)": decision_mix(*out["test"]), **{k: decision_mix(*v) for k, v in ood.items()}}
    # Histograms for the dashboard. Mahalanobis distances span orders of magnitude (noise images are
    # ~10^4x farther than test slices), so they are binned on log10; the range covers the realistic
    # sets (1st-99.5th percentile of test, no-tumour and source-shift scores) and the rest is clipped
    # into the end bins.
    real = np.r_[st["mahalanobis"], so["kaggle_no_tumour"]["mahalanobis"], so["fx_source_shift"]["mahalanobis"]]
    lo, hi = np.log10(np.quantile(real, [0.01, 0.995]))
    hists = {}
    for name, (lo_, hi_, tf) in {"mahalanobis_log10": (lo, hi, np.log10), "msp": (0.0, 1.0 - 1.0 / len(classes), lambda v: v)}.items():
        e = np.linspace(lo_, hi_, 31)
        src = "mahalanobis" if name.startswith("mahalanobis") else name
        hists[name] = {"edges": np.round(e, 4).tolist(), "test (in-distribution)": _hist(tf(st[src]), e),
                       **{k: _hist(tf(so[k][src]), e) for k in so},
                       "threshold": float(tf(np.array(thresholds[src]))), "clipped_to_range": True}
    np.savez(run_dir / "reliability_scores.npz", **{f"val__{k}": v for k, v in sv.items()},
             **{f"test__{k}": v for k, v in st.items()}, **{f"{s}__{k}": v for s, d in so.items() for k, v in d.items()})

    # ---- save stats next to the checkpoint (git-ignored), manifest + reports (committed) ----
    stats_path = run_dir / STATS_NAME
    np.savez(stats_path, **maha.to_npz(), temperature=np.float64(T), tau=np.float64(tau),
             ood_threshold=np.float64(thresholds["mahalanobis"]))
    run_cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    metrics = json.loads((run_dir / "metrics.json").read_text())
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "model_name": f"mritrust-{model_name}-{protocol}-s{seed}",
        "model_version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "architecture": model_name, "classes": classes, "protocol": protocol, "seed": seed, "run": run_name,
        "selection_report": "reports/selection/MODEL_SELECTION.md",
        "dataset": {"name": "Figshare brain tumor dataset (Cheng et al. 2015/2016)", "version": "figshare article 1512427 v8",
                    "doi": "10.6084/m9.figshare.1512427.v8", "licence": "CC BY 4.0",
                    "images_manifest": "data/manifests/images.csv"},
        "split": {"file": f"data/manifests/splits/{split_path.name}", "sha256": split_sha, "unit": "patient",
                  "n": {s: int(len(f)) for s, f in fr.items()}},
        "preprocessing": {"decode": "PIL; first frame of multi-frame files", "grayscale": "PIL convert('L')",
                          "resize_1": f"{cache_size}x{cache_size} bilinear (non-aspect-preserving)",
                          "resize_2": f"{size}x{size} bilinear, antialias", "channels": "grayscale replicated to 3",
                          "normalise": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}, "augmentation_at_inference": None,
                          "code": "mritrust.models.predict.preprocess (shared with training cache + eval transform)"},
        "training": {**run_cfg, "best_epoch": metrics.get("best_epoch"), "epochs_run": metrics.get("epochs_run"),
                     "device": metrics.get("device"), "environment": metrics.get("environment")},
        "checkpoint": {"path": f"runs/{run_name}/best.pt", "sha256": sha256_file(ckpt), "distributed": False},
        "calibration": {"method": "temperature scaling", "temperature": T, "fitted_on": "validation split",
                        "val_ece_before": cal["val"]["uncalibrated"]["ece"], "val_ece_after": cal["val"]["temperature_scaled"]["ece"]},
        "abstention": {**thr, "applies_to": "calibrated top-class probability"},
        "ood": {"method": "mahalanobis (penultimate embedding, train-split class means, Ledoit-Wolf shared covariance)",
                "threshold": thresholds["mahalanobis"], "threshold_rule": "95th percentile of validation scores",
                "stats_file": f"runs/{run_name}/{STATS_NAME}", "stats_sha256": sha256_file(stats_path)},
        "evaluation_reports": ["reports/results/RESULTS.md", "reports/reliability/RELIABILITY.md",
                               "reports/errors/ERROR_ANALYSIS.md", "reports/explainability/EXPLAINABILITY.md"],
        "known_limitations": [
            "Three tumour-type classes only; no 'no tumour' class.",
            "Trained and tested on one public dataset (two hospitals in China, 2005-2010); no independent external cohort.",
            "Single curated 2-D T1-weighted contrast-enhanced slices; not a whole-scan reader.",
            "Calibration and OOD thresholds were fitted on ~35 validation patients and may not transfer to other sources.",
            "Not clinically validated; not a medical device.",
        ],
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

    report = {"run": run_name, "generated_at": manifest["created_at"], "classes": classes, "temperature": T,
              "calibration": cal, "abstention": {"rule": thr, "test": sel_test, "test_per_class": per_class_abst},
              "risk_coverage": rc, "ood_thresholds": thresholds, "ood_detection": detection, "deployed_decisions": mix,
              "ood_histograms": hists, "ood_sets": {k: len(v) for k, v in ood_arrays.items()},
              "notes": __doc__.split("Pre-declared choices")[1].strip()}
    rd = reports_dir() / "reliability"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "reliability.json").write_text(json.dumps(report, indent=2))
    write_markdown(report, rd)
    print(f"[reliability] T={T:.3f} tau={tau:.3f} ood_thr={thresholds['mahalanobis']:.1f} -> {rd}, {MANIFEST_PATH}")
    return report


def write_markdown(r: dict, rd: Path) -> None:
    c = r["calibration"]
    L = ["# Calibration, abstention and out-of-distribution behaviour (generated by `mritrust reliability`)", "",
         f"Model: `{r['run']}`. Generated {r['generated_at']}. Research prototype; none of these numbers is a clinical performance figure.", "",
         "## Calibration (temperature scaling fitted on validation)", "",
         f"Fitted temperature T = **{r['temperature']:.3f}** (T > 1 softens over-confident scores; T < 1 sharpens). "
         "ECE: top-label, 15 equal-width bins.", "",
         "| split | scores | NLL | Brier | ECE | mean confidence | accuracy |", "|---|---|---|---|---|---|---|"]
    for s in ("val", "test"):
        for k in ("uncalibrated", "temperature_scaled"):
            m = c[s][k]
            L.append(f"| {s} | {k.replace('_', ' ')} | {m['nll']:.3f} | {m['brier']:.3f} | {m['ece']:.3f} | {m['mean_confidence']:.3f} | {m['accuracy']:.3f} |")
    a = r["abstention"]
    L += ["", "The validation row after scaling is in-sample for T; the test row is the honest estimate.", "",
          "## Abstention (selective prediction)", "",
          f"Rule (validation only): {a['rule']['rule']}; threshold tau = **{a['rule']['threshold']:.3f}** on the calibrated "
          f"top-class probability (validation coverage {a['rule']['val_coverage']:.3f}, selective risk {a['rule']['val_selective_risk']:.3f}).", "",
          f"Test: coverage **{a['test']['coverage']:.3f}** ({a['test']['n_abstained']} of {a['test']['n']} slices withheld), "
          f"accuracy on accepted slices {a['test']['selective_accuracy']:.3f} vs {a['test']['full_coverage_accuracy']:.3f} at full coverage; "
          f"accuracy on withheld slices {a['test']['accuracy_on_abstained']:.3f}. "
          f"AURC test {r['risk_coverage']['test']['aurc']:.4f}.", "",
          "| class (test) | n | coverage | selective accuracy |", "|---|---|---|---|"]
    for k, v in a["test_per_class"].items():
        L.append(f"| {k} | {v['n']} | {v['coverage']:.3f} | {v['selective_accuracy']:.3f} |")
    L += ["", "## Out-of-distribution detection", "",
          "In-distribution reference: F-P test split. Thresholds: 95th percentile of validation scores (fixed before "
          "looking at any OOD set). AUROC: OOD = positive class. FPR@95: share of in-distribution test slices flagged "
          "when 95 % of the OOD set is flagged. Flagged: share flagged by the deployed validation threshold.", "",
          "| OOD set | n | score | AUROC | FPR@95 | flagged ID | flagged OOD |", "|---|---|---|---|---|---|---|"]
    for k, d in r["ood_detection"].items():
        for name, m in d.items():
            dep = " (deployed)" if name == "mahalanobis" else ""
            L.append(f"| {k} | {m['n_ood']} | {name}{dep} | {m['auroc']:.3f} | {m['fpr_id_at_95tpr_ood']:.3f} | {m['flagged_id']:.3f} | {m['flagged_ood']:.3f} |")
    L += ["", "## What the deployed rules do on each set", "",
          "A class name is shown only if the input is not OOD-flagged and the calibrated confidence is at least tau.", "",
          "| set | n | OOD-flagged | abstained (low confidence) | class shown | predicted-class counts |", "|---|---|---|---|---|---|"]
    for k, m in r["deployed_decisions"].items():
        L.append(f"| {k} | {m['n']} | {m['ood_flagged']:.3f} | {m['abstained_low_confidence']:.3f} | {m['would_show_a_class']:.3f} | {m['predicted_class_counts']} |")
    L += ["", "## Pre-declared choices", "", r["notes"], ""]
    (rd / "RELIABILITY.md").write_text("\n".join(L).rstrip("\n") + "\n")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Calibration, abstention, OOD evaluation and model manifest")
    ap.add_argument("--run", help="run name (default: the run chosen by `mritrust select`)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    run(a.run, a.device)


if __name__ == "__main__":
    main()

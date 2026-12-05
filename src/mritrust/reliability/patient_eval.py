"""Patient-clustered evaluation of the deployed decisions (``mritrust patient-eval``).

Inputs (all identified by path + SHA-256 in the output): the model manifest (T, tau, OOD threshold), the
committed F-P seed-0 split (checksum-verified), ``data/manifests/images.csv`` (uid -> pseudonymous
patient id), and the deployed run's saved outputs ``predictions_test.csv``, ``predictions_F-X.csv`` and
``reliability_scores.npz``. The checkpoint is not read and nothing is refitted.

Row alignment: ``reliability_scores.npz`` stores no uids; its rows follow ``frame_for`` order. Saved
probabilities are re-ordered to that order by uid, and the calibrated confidence reconstructed from them
(softmax(log p / T) = softmax(z / T)) must agree with the stored score to 1e-3 (float32 storage).

Outputs are aggregates only (counts, fractions, intervals); no patient identifier is written.
Initial implementation contributed by Codex (OpenAI) under review; see CHANGELOG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from mritrust.config import MissingInput, REPO_ROOT, manifests_dir, reports_dir, runs_dir, manifest_path
from mritrust.data.split import verify_split_file
from mritrust.models.data import frame_for


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrated_confidence(pred: pd.DataFrame, classes: list[str], temperature: float) -> np.ndarray:
    p = pred[[f"p_{c}" for c in classes]].to_numpy(dtype=np.float64)
    return softmax(np.log(np.clip(p, 1e-12, 1.0)) / temperature, axis=1).max(axis=1)


def concentration(frame: pd.DataFrame, mask: np.ndarray) -> dict:
    counts = frame.loc[mask].groupby("patient_id", sort=False).size().sort_values(ascending=False)
    total = frame.groupby("patient_id", sort=False).size()
    fractions = sorted((float(n / total.loc[pid]) for pid, n in counts.items()), reverse=True)
    hist = counts.value_counts().sort_index()
    return {"affected_patients": int(len(counts)), "slice_counts_desc": counts.astype(int).tolist(),
            "slice_count_histogram": {str(int(k)): int(v) for k, v in hist.items()},
            "fractions_desc": fractions}


def policy_table(labels: np.ndarray, pred: np.ndarray, conf: np.ndarray, maha: np.ndarray,
                 classes: list[str], tau: float, ood_threshold: float, *, unverified: bool = False) -> dict:
    low, ood = conf < tau, maha >= ood_threshold
    rules = {"confidence_only": ~low, "ood_only": ~ood, "combined": ~(low | ood)}
    def one(mask: np.ndarray, base: np.ndarray | None = None) -> dict:
        base = np.ones(len(mask), dtype=bool) if base is None else base
        selected = mask[base]
        n = int(selected.sum())
        return {"n": int(base.sum()), "shown": n, "coverage": float(selected.mean()) if len(selected) else 0.0,
                "accepted_accuracy": (float((pred[base][selected] == labels[base][selected]).mean()) if n else None)}
    out = {k: one(v) for k, v in rules.items()}
    def rejections(base: np.ndarray) -> dict:
        lo, oo = low[base], ood[base]
        return {"low_confidence_not_ood": int((lo & ~oo).sum()), "ood_not_low_confidence": int((oo & ~lo).sum()),
                "both": int((lo & oo).sum()), "combined": int((lo | oo).sum())}
    out["rejections"] = rejections(np.ones(len(labels), dtype=bool))
    out["per_class"] = {c: {**{k: one(v, labels == c) for k, v in rules.items()}, "rejections": rejections(labels == c)}
                        for c in classes}
    out["accuracy_label_status"] = "against unverified labels" if unverified else "verified split labels"
    return out


def bootstrap(frame: pd.DataFrame, classes: list[str], tau: float, threshold: float,
              repetitions: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    patients = frame.patient_id.unique()
    groups = [frame.index[frame.patient_id == p].to_numpy() for p in patients]
    conf = frame.cal_conf.to_numpy(); maha = frame.mahalanobis.to_numpy()
    correct = (frame.pred == frame.label).to_numpy()
    stats = {k: [] for k in ("confidence_only_coverage", "confidence_only_accepted_accuracy", "ood_only_coverage",
                              "ood_only_accepted_accuracy", "combined_coverage", "combined_accepted_accuracy",
                              "full_coverage_accuracy")}
    for _ in range(repetitions):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        low, ood = conf[idx] < tau, maha[idx] >= threshold
        masks = {"confidence_only": ~low, "ood_only": ~ood, "combined": ~(low | ood)}
        for rule, mask in masks.items():
            stats[f"{rule}_coverage"].append(float(mask.mean()))
            stats[f"{rule}_accepted_accuracy"].append(float(correct[idx][mask].mean()) if mask.any() else float("nan"))
        stats["full_coverage_accuracy"].append(float(correct[idx].mean()))
    return {k: {"lower": float(np.nanpercentile(v, 2.5)), "upper": float(np.nanpercentile(v, 97.5))}
            for k, v in stats.items()}


def validate_msp(conf: np.ndarray, msp: np.ndarray, tau: float, name: str) -> tuple[float, int]:
    if len(conf) != len(msp):
        raise ValueError(f"{name}: prediction and MSP lengths differ")
    diff = float(np.max(np.abs(conf - (1.0 - msp)))) if len(conf) else 0.0
    if diff > 1e-3:
        raise ValueError(f"{name}: reconstructed calibrated confidence differs from stored MSP by {diff:.6g} (>1e-3); tolerance covers float32 probability storage")
    changed = int(np.count_nonzero((conf < tau) != ((1.0 - msp) < tau)))
    return diff, changed


def _align(pred: pd.DataFrame, expected: pd.DataFrame, classes: list[str], name: str) -> pd.DataFrame:
    if pred.uid.duplicated().any():
        raise ValueError(f"{name}: duplicate prediction uids")
    if set(pred.uid) != set(expected.uid):
        raise ValueError(f"{name}: prediction uid set differs from expected split")
    indexed = pred.set_index("uid").loc[expected.uid].reset_index()
    if not np.array_equal(indexed.label.to_numpy(), expected.label.to_numpy()):
        raise ValueError(f"{name}: labels differ from expected split after uid alignment")
    p = indexed[[f"p_{c}" for c in classes]].to_numpy()
    argmax = np.asarray(classes)[p.argmax(axis=1)]
    if not np.array_equal(argmax, indexed.pred.to_numpy()):
        raise ValueError(f"{name}: raw probability argmax differs from pred column")
    return indexed


def _input(path: Path) -> dict:
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = path.as_posix()
    if not path.exists():
        raise MissingInput(f"Required patient-eval input missing: {path}")
    return {"path": rel, "sha256": sha256_file(path)}


def evaluate(run_name: str | None = None, repetitions: int = 2000, seed: int = 0, command: str | None = None) -> dict:
    mp = manifest_path()
    if not mp.exists(): raise MissingInput(f"Model manifest missing: {mp}")
    manifest = json.loads(mp.read_text())
    run_name = run_name or manifest["run"]
    if run_name != manifest["run"]: raise ValueError(f"--run {run_name} differs from deployed manifest run {manifest['run']}")
    classes = manifest["classes"]; T = float(manifest["calibration"]["temperature"])
    tau = float(manifest["abstention"]["threshold"]); threshold = float(manifest["ood"]["threshold"])
    split_path = REPO_ROOT / manifest["split"]["file"]
    split_sha = verify_split_file(split_path)
    if split_sha != manifest["split"]["sha256"]: raise ValueError("split checksum differs from deployed manifest")
    split = pd.read_csv(split_path, dtype={"uid": str})
    test_split = frame_for(split, classes, "test")
    fx_path = manifests_dir() / "splits" / "F-X_seed0.csv"
    fx_split = frame_for(pd.read_csv(fx_path, dtype={"uid": str}), classes, "test")
    images_path = manifests_dir() / "images.csv"
    images = pd.read_csv(images_path, usecols=["uid", "patient_id", "dataset", "label"], dtype={"uid": str, "patient_id": str})
    if images.uid.duplicated().any(): raise ValueError("images manifest contains duplicate uids")
    run_dir = runs_dir() / run_name
    pt_path, fxp_path, score_path = (run_dir / x for x in ("predictions_test.csv", "predictions_F-X.csv", "reliability_scores.npz"))
    pt = _align(pd.read_csv(pt_path, dtype={"uid": str}), test_split, classes, "F-P test")
    fxp = _align(pd.read_csv(fxp_path, dtype={"uid": str}), fx_split, classes, "F-X")
    pt = pt.merge(images[["uid", "patient_id"]], on="uid", how="left", validate="one_to_one")
    if pt.patient_id.isna().any(): raise ValueError("test uid missing patient_id")
    nt = images[(images.dataset == "kaggle") & (images.label == "notumor")].copy()
    with np.load(score_path) as z:
        test_msp, test_maha = z["test__msp"], z["test__mahalanobis"]
        fx_msp, fx_maha = z["fx_source_shift__msp"], z["fx_source_shift__mahalanobis"]
        nt_msp, nt_maha = z["kaggle_no_tumour__msp"], z["kaggle_no_tumour__mahalanobis"]
    test_conf = calibrated_confidence(pt, classes, T); fx_conf = calibrated_confidence(fxp, classes, T)
    test_diff, test_changes = validate_msp(test_conf, test_msp, tau, "F-P test")
    fx_diff, fx_changes = validate_msp(fx_conf, fx_msp, tau, "F-X")
    if len(pt) != len(test_maha) or len(fxp) != len(fx_maha) or len(nt) != len(nt_maha): raise ValueError("prediction/scores row count mismatch")
    pt["cal_conf"], pt["mahalanobis"] = test_conf, test_maha
    labels = pt.label.to_numpy(); pred = pt.pred.to_numpy()
    mg = (labels == "meningioma") & (pred == "glioma"); errors = labels != pred
    men = pt[labels == "meningioma"]
    if (pt.groupby("patient_id").label.nunique() != 1).any():
        raise ValueError("a test patient has slices with different labels; patient-level aggregation is undefined")
    pl = pt.groupby("patient_id", sort=False).agg(label=("label", "first"), **{f"p_{c}": (f"p_{c}", "mean") for c in classes})
    pl_pred = np.asarray(classes)[pl[[f"p_{c}" for c in classes]].to_numpy().argmax(axis=1)]
    per_class_cm = {c: {p: int(((pl.label == c) & (pl_pred == p)).sum()) for p in classes} for c in classes}
    err_report_path = reports_dir() / "errors" / "error_analysis.json"
    old_errors = json.loads(err_report_path.read_text())["patients"]["patient_level_errors"]
    patient_errors = int((pl_pred != pl.label.to_numpy()).sum())
    if patient_errors != old_errors: raise ValueError("patient-level error count differs from recorded error analysis")
    test_tbl = policy_table(labels, pred, 1 - test_msp, test_maha, classes, tau, threshold)
    fx_tbl = policy_table(fxp.label.to_numpy(), fxp.pred.to_numpy(), 1 - fx_msp, fx_maha, classes, tau, threshold, unverified=True)
    nt_low, nt_ood = nt_msp > (1 - tau), nt_maha >= threshold
    nt_shown = ~(nt_low | nt_ood)
    nt_tbl = {k: float(v.mean()) for k, v in {"confidence_only": ~nt_low, "ood_only": ~nt_ood, "combined": nt_shown}.items()}
    # Recorded shares are a direct integrity check on the decisions made from the npz arrays.
    rel_path = reports_dir() / "reliability" / "reliability.json"
    rel = json.loads(rel_path.read_text())["deployed_decisions"]
    checks = {}
    def shares(conf_ok: np.ndarray, ood_flag: np.ndarray) -> dict:
        return {"would_show_a_class": float((conf_ok & ~ood_flag).mean()), "ood_flagged": float(ood_flag.mean()),
                "abstained_low_confidence": float((~conf_ok).mean())}
    computed = {"test (in-distribution)": shares((1 - test_msp) >= tau, test_maha >= threshold),
                "kaggle_no_tumour": shares(~nt_low, nt_ood),
                "fx_source_shift": shares((1 - fx_msp) >= tau, fx_maha >= threshold)}
    for key, vals in computed.items():
        checks[key] = {}
        for field, actual in vals.items():
            recorded = float(rel[key][field]); delta = abs(actual - recorded)
            checks[key][field] = {"computed": actual, "recorded": recorded, "matches": delta <= 1e-9}
            if delta > 1e-9: raise ValueError(f"{key}/{field}: deployed decision share differs from reliability report by {delta}")
    files = [("artifacts/model_manifest.json", mp), (manifest["split"]["file"], split_path),
             ("data/manifests/images.csv", images_path), (f"runs/{run_name}/predictions_test.csv", pt_path),
             (f"runs/{run_name}/predictions_F-X.csv", fxp_path), (f"runs/{run_name}/reliability_scores.npz", score_path),
             ("data/manifests/splits/F-X_seed0.csv", fx_path), ("reports/errors/error_analysis.json", err_report_path),
             ("reports/reliability/reliability.json", rel_path)]
    res = {"run": run_name, "classes": classes, "n": int(len(pt)), "test_patients": int(pt.patient_id.nunique()),
           "provenance": {"inputs": {logical: {"path": logical, "sha256": _input(p)["sha256"]} for logical, p in files},
               "manifest": {"path": mp.relative_to(REPO_ROOT).as_posix(), "temperature": T, "tau": tau,
                           "ood_threshold": threshold, "checkpoint_sha256": manifest["checkpoint"]["sha256"],
                           "split_sha256": split_sha},
               "msp_reconstruction": {"test_max_abs_difference": test_diff, "fx_max_abs_difference": fx_diff,
                    "tolerance": 1e-3, "tolerance_reason": "float32 storage of raw probabilities",
                    "test_changed_decisions_at_tau": test_changes, "fx_changed_decisions_at_tau": fx_changes,
                    "decisions_use_npz_values": bool(test_changes or fx_changes)},
               "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "command": command or f"mritrust patient-eval --bootstrap {repetitions} --seed {seed}",
               "git_head_at_generation": _git_head(),
               "model_selection_note": ("The selection rule (mean validation macro-F1) was implemented after candidate "
                                        "test results were already public; T, tau and the OOD threshold were fitted on "
                                        "validation only and are read here, not refitted.")},
           "errors": {"meningioma_to_glioma_slices": int(mg.sum()),
                "meningioma_patients": int(men.patient_id.nunique()), "total_test_patients": int(pt.patient_id.nunique()),
                "test_meningioma_patients": int(men.patient_id.nunique()),
                "affected_patient_concentration": concentration(pt, mg), "all_errors": int(errors.sum()),
                "all_error_concentration": concentration(pt, errors),
                "meningioma_to_glioma_under_combined_rule": {
                    "withheld": int((mg & ((1 - test_msp) < tau) | mg & (test_maha >= threshold)).sum()),
                    "still_reported_as_glioma": int((mg & ((1 - test_msp) >= tau) & (test_maha < threshold)).sum()),
                    "affected_patients_with_a_reported_error": int(pt.loc[mg & ((1 - test_msp) >= tau) & (test_maha < threshold), "patient_id"].nunique())},
                "all_errors_still_reported_under_combined_rule": int((errors & ((1 - test_msp) >= tau) & (test_maha < threshold)).sum())},
           "policy": {"test": test_tbl, "fx_source_shift": fx_tbl,
                "kaggle_no_tumour": {"n": int(len(nt)), "coverage": nt_tbl,
                  "predicted_class_counts_among_shown": {}},
                "matches_recorded": checks},
           "bootstrap": {"patients_resampled": True, "patients": int(pt.patient_id.nunique()), "repetitions": repetitions,
                "seed": seed, "confidence_intervals_95_percentile": bootstrap(pt, classes, tau, threshold, repetitions, seed),
                "other_sets": "F-X and no-tumour were not bootstrapped by patient because patient ids are unavailable."},
           "patient_level": {"rule": "mean slice probability, fixed before computing; no alternative tried",
                "descriptive_no_abstention": True, "n_patients": int(len(pl)), "accuracy": float((pl_pred == pl.label).mean()),
                "confusion_counts": per_class_cm, "errors": patient_errors}}
    # Per-row predicted classes for no-tumour were not persisted, so shown-only counts cannot be reconstructed.
    res["policy"]["kaggle_no_tumour"]["predicted_class_counts_all"] = rel["kaggle_no_tumour"]["predicted_class_counts"]
    res["policy"]["kaggle_no_tumour"]["predicted_class_counts_among_shown"] = None
    res["policy"]["kaggle_no_tumour"]["predicted_class_counts_limitation"] = "Per-slice predictions were not persisted; checkpoint evaluation is outside this analysis."
    res["policy"]["kaggle_no_tumour"]["shown_class_counts_available"] = False
    return res


def _git_head() -> str | None:
    try: return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError): return None


def write_markdown(r: dict, path: Path) -> None:
    e, pol = r["errors"], r["policy"]
    fmt = lambda x: "—" if x is None else f"{x:.3f}"
    lines = ["# Patient-clustered evaluation", "", f"Run `{r['run']}`; {r['n']} F-P test slices from {r['test_patients']} patients.", "",
      "## Meningioma to glioma errors", "", f"{e['meningioma_to_glioma_slices']} slices from {e['affected_patient_concentration']['affected_patients']} patients; denominators: {e['test_meningioma_patients']} meningioma patients and {e['total_test_patients']} total test patients.", "",
      f"Affected-patient slice counts (descending): {e['affected_patient_concentration']['slice_counts_desc']}", "",
      f"Affected-patient fractions of meningioma slices misclassified: {[round(x, 4) for x in e['affected_patient_concentration']['fractions_desc']]}", "",
      f"Under the deployed combined rule {e['meningioma_to_glioma_under_combined_rule']['withheld']} of these slices are withheld and "
      f"{e['meningioma_to_glioma_under_combined_rule']['still_reported_as_glioma']} are still reported as glioma "
      f"(from {e['meningioma_to_glioma_under_combined_rule']['affected_patients_with_a_reported_error']} patients). "
      f"Of all {e['all_errors']} slice errors, {e['all_errors_still_reported_under_combined_rule']} are still reported.", "",
      f"All {e['all_errors']} slice errors involve {e['all_error_concentration']['affected_patients']} patients; counts: {e['all_error_concentration']['slice_counts_desc']}.", "",
      "## Deployed policy", "", "Coverage and accepted accuracy (F-X accuracy uses unverified labels).", "",
      "| Set / group | n | Confidence coverage / accuracy | OOD coverage / accuracy | Combined coverage / accuracy |", "|---|---:|---:|---:|---:|"]
    for name, tbl in (("F-P test overall", pol["test"]), ("F-X overall", pol["fx_source_shift"])):
        for group, v in [(name, tbl)] + [(f"{name}: {c}", x) for c, x in tbl["per_class"].items()]:
            lines.append(f"| {group} | {v['confidence_only']['n']} | {v['confidence_only']['coverage']:.3f} / {fmt(v['confidence_only']['accepted_accuracy'])} | {v['ood_only']['coverage']:.3f} / {fmt(v['ood_only']['accepted_accuracy'])} | {v['combined']['coverage']:.3f} / {fmt(v['combined']['accepted_accuracy'])} |")
    nt = pol["kaggle_no_tumour"]
    lines += [f"| Kaggle no-tumour ({nt['n']}) | — | {nt['coverage']['confidence_only']:.3f} / — | {nt['coverage']['ood_only']:.3f} / — | {nt['coverage']['combined']:.3f} / — |", "",
      f"Kaggle no-tumour predicted-class totals (all inputs; shown-only counts unavailable): {nt['predicted_class_counts_all']}. Per-slice predictions were not persisted.", "",
      "Rejections on the F-P test split under the combined rule, by reason (true class):", "",
      "| group | low confidence only | OOD only | both | total withheld |", "|---|---:|---:|---:|---:|",
      *[f"| {g} | {v['low_confidence_not_ood']} | {v['ood_not_low_confidence']} | {v['both']} | {v['combined']} |"
        for g, v in [("all", pol["test"]["rejections"])] + [(c, x["rejections"]) for c, x in pol["test"]["per_class"].items()]], "",
      "## Patient-clustered bootstrap", "", "95% percentile intervals; patients resampled as clusters. F-X and no-tumour are not bootstrapped by patient because patient ids are unavailable.", "",
      "| Metric | point estimate | 95% CI |", "|---|---:|---:|"]
    t = pol["test"]
    point = {f"{k}_{m}": t[k]["coverage" if m == "coverage" else "accepted_accuracy"]
             for k in ("confidence_only", "ood_only", "combined") for m in ("coverage", "accepted_accuracy")}
    point["full_coverage_accuracy"] = 1 - e["all_errors"] / r["n"]
    for k, ci in r["bootstrap"]["confidence_intervals_95_percentile"].items():
        lines.append(f"| {k.replace('_', ' ')} | {point[k]:.3f} | {ci['lower']:.3f}–{ci['upper']:.3f} |")
    lines += ["", "## Patient-level classification", "", f"Descriptive, no abstention: mean slice probability; {r['patient_level']['n_patients']} patients, accuracy {r['patient_level']['accuracy']:.3f}; confusion counts are in the JSON.", "",
      "## Provenance", "", f"Generated by `{r['provenance']['command']}` at {r['provenance']['generated_at']}. Temperature {r['provenance']['manifest']['temperature']:.6f}; tau {r['provenance']['manifest']['tau']:.6f}; OOD threshold {r['provenance']['manifest']['ood_threshold']:.6f}. Checkpoint SHA256: `{r['provenance']['manifest']['checkpoint_sha256']}`.", "",
      f"Maximum absolute calibrated-confidence reconstruction differences: test {r['provenance']['msp_reconstruction']['test_max_abs_difference']:.3g}, F-X {r['provenance']['msp_reconstruction']['fx_max_abs_difference']:.3g}; tolerance 1e-3 for float32 probability storage. Changed decisions at tau: test {r['provenance']['msp_reconstruction']['test_changed_decisions_at_tau']}, F-X {r['provenance']['msp_reconstruction']['fx_changed_decisions_at_tau']}; decisions use npz values if any change occurs.", "",
      "Input paths and SHA256 hashes are recorded in `patient_analysis.json`.", "",
      "## Limitations", "", "F-P test: 46 patients, same source as training, internal evaluation. The model-selection rule (validation macro-F1) was implemented after candidate test results were already public; thresholds were fitted on validation only and are frozen here (nothing is refitted).", "",
      "F-X: source-shift stress test; labels are unverified and this is not independent evidence.", "",
      "Kaggle no-tumour: out-of-scope inputs; the model has no no-tumour class. These images are of Br35H/SARTAJ origin.", "",
      "BDNeuro v9 was withdrawn as independent evidence after the overlap audit.", ""]
    path.write_text("\n".join(lines).rstrip("\n") + "\n")


def run(run_name: str | None = None, repetitions: int = 2000, seed: int = 0) -> dict:
    cmd = "mritrust patient-eval" + (f" --run {run_name}" if run_name else "") + f" --bootstrap {repetitions} --seed {seed}"
    result = evaluate(run_name, repetitions, seed, cmd)
    out = reports_dir() / "patients"; out.mkdir(parents=True, exist_ok=True)
    (out / "patient_analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_markdown(result, out / "PATIENT_ANALYSIS.md")
    print(f"[patient-eval] wrote aggregate analysis to {out}")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--run"); ap.add_argument("--bootstrap", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv); run(a.run, a.bootstrap, a.seed)

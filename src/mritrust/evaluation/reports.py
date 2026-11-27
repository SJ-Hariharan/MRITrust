"""Aggregate saved run outputs into reports/results/ (summary.json, RESULTS.md, figures).

Only reads files produced by training (runs/*/metrics.json, predictions_*.csv),
the audit and the shortcut analysis. Nothing is computed from scratch here except
re-groupings of saved predictions (e.g. accuracy on leak subsets).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from mritrust.config import manifests_dir, reports_dir, runs_dir
from mritrust.data.split import PROTOCOLS
from mritrust.evaluation.metrics import aggregate_by_cluster, class_wise_with_ci, cluster_bootstrap, f1_score

MODEL_ORDER = ["smallcnn", "resnet18_frozen", "resnet18_ft", "efficientnet_b0_ft"]
PROTO_ORDER = ["K-A", "K-B", "K-C", "F-R", "F-P", "F-X"]


def load_runs() -> list[dict]:
    runs = []
    for p in sorted(runs_dir().glob("*/metrics.json")):
        m = json.loads(p.read_text())
        if m.get("smoke_test"):
            continue
        m["run"] = p.parent.name
        runs.append(m)
    return runs


def _slim(t: dict) -> dict:
    keys = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "roc_auc_ovr_macro", "ece", "brier", "n")
    out = {k: t.get(k) for k in keys}
    out["ci95"] = {k: v for k, v in t.get("ci95", {}).items() if k in ("accuracy", "macro_f1", "roc_auc_ovr_macro", "n_clusters")}
    out["per_class_f1"] = {c: v["f1"] for c, v in t.get("per_class", {}).items()}
    out["per_class_recall"] = {c: v["recall"] for c, v in t.get("per_class", {}).items()}
    return out


def leak_breakdown(runs: list[dict]) -> list[dict]:
    """Accuracy of Kaggle-trained models on test subsets defined by their link to the training split."""
    a = pd.read_csv(manifests_dir() / "audit_images.csv", dtype={"linked_pid": str}).set_index("uid")
    rows = []
    for r in runs:
        if not r["protocol"].startswith("K"):
            continue
        sp = pd.read_csv(manifests_dir() / "splits" / f"{r['protocol']}_seed{r['seed']}.csv").set_index("uid")
        pr = pd.read_csv(runs_dir() / r["run"] / "predictions_test.csv").set_index("uid")
        tr = sp.index[sp.split == "train"]
        tr_groups, tr_pids = set(a.loc[tr, "dup_group"]), set(a.loc[tr, "linked_pid"].dropna())
        te = a.loc[pr.index]
        dup = te.dup_group.isin(tr_groups)
        pid = te.linked_pid.isin(tr_pids) & ~dup
        subsets = {"duplicate/near-duplicate of a training image": dup,
                   "same patient as a training image (not a duplicate)": pid,
                   "no detected link to training data": ~dup & ~pid}
        correct = (pr.pred == pr.label)
        for name, mask in subsets.items():
            mask = mask.to_numpy()
            if mask.sum():
                rows.append({"run": r["run"], "protocol": r["protocol"], "seed": r["seed"], "model": r["model"], "subset": name,
                             "n": int(mask.sum()), "accuracy": float(correct.to_numpy()[mask].mean())})
        for prov in ("figshare_derived", "non_figshare"):
            mask = (te.provenance == prov).to_numpy()
            if mask.sum():
                rows.append({"run": r["run"], "protocol": r["protocol"], "seed": r["seed"], "model": r["model"],
                             "subset": f"source: {prov}", "n": int(mask.sum()), "accuracy": float(correct.to_numpy()[mask].mean())})
    return rows


def _probs(pred: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    classes = [c[2:] for c in pred.columns if c.startswith("p_")]
    return classes, pred[[f"p_{c}" for c in classes]].to_numpy()


def _clusters(uids: pd.Series, cohort: str) -> np.ndarray:
    a = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["uid", "linked_pid", "leak_group"], dtype={"linked_pid": str}).set_index("uid")
    if cohort in ("F-P", "F-R"):
        return a.loc[uids, "linked_pid"].to_numpy()
    return a.loc[uids, "leak_group"].astype(str).to_numpy()


def patient_level(runs: list[dict]) -> list[dict]:
    """Figshare test sets re-scored per PATIENT (mean slice probability), with patient bootstrap CIs.

    Every Figshare patient has exactly one tumour type, so the patient is a valid unit of analysis.
    Aggregation rule (mean probability) fixed a priori; no alternative rule was tried.
    """
    pid = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "patient_id"], dtype={"patient_id": str}).set_index("uid").patient_id
    rows = []
    for r in runs:
        if r["protocol"] not in ("F-P", "F-R"):
            continue
        pred = pd.read_csv(runs_dir() / r["run"] / "predictions_test.csv")
        classes, probs = _probs(pred)
        y = pred.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
        ids, yl, pl = aggregate_by_cluster(y, probs, pid.loc[pred.uid].to_numpy())
        unit = np.arange(len(ids))
        ci = cluster_bootstrap(yl, pl, unit)
        cw = class_wise_with_ci(yl, pl, unit, classes) if r["seed"] == 0 else None
        rows.append({"run": r["run"], "protocol": r["protocol"], "model": r["model"], "seed": r["seed"],
                     "patients": int(len(ids)), "slices": int(len(pred)),
                     "accuracy": float((pl.argmax(1) == yl).mean()),
                     "macro_f1": float(f1_score(yl, pl.argmax(1), labels=list(range(len(classes))), average="macro", zero_division=0)),
                     "ci95": ci, "class_wise": cw})
    return rows


def class_wise_seed0(runs: list[dict]) -> list[dict]:
    """Slice-level one-vs-rest sensitivity/specificity/PPV/NPV/AUC/AP with cluster-bootstrap CIs, seed-0 runs."""
    rows = []
    for r in runs:
        if r["seed"] != 0:
            continue
        for cohort, f in ((r["protocol"], "predictions_test.csv"), ("F-X", "predictions_F-X.csv")):
            fp = runs_dir() / r["run"] / f
            if not fp.exists() or (cohort == "F-X" and r["protocol"] != "F-P"):
                continue
            pred = pd.read_csv(fp)
            classes, probs = _probs(pred)
            y = pred.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
            rows.append({"run": r["run"], "cohort": cohort, "n": int(len(y)),
                         "class_wise": class_wise_with_ci(y, probs, _clusters(pred.uid, cohort), classes)})
    return rows


def _ci(v, ci, fmt="{:.3f}") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = fmt.format(v)
    return f"{s} [{fmt.format(ci[0])}, {fmt.format(ci[1])}]" if ci else s


def _load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def aggregate(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        for key, proto in (("test", r["protocol"]), ("external_F-X", "F-X")):
            t = r.get(key)
            if t:
                rows.append({"protocol": proto, "model": r["model"], "seed": r["seed"], "accuracy": t["accuracy"],
                             "macro_f1": t["macro_f1"], "auc": t.get("roc_auc_ovr_macro"), "ece": t["ece"], "brier": t["brier"], "n": t["n"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby(["protocol", "model"])
    agg = g.agg(n_seeds=("seed", "nunique"), accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), auc_mean=("auc", "mean"),
                ece_mean=("ece", "mean"), brier_mean=("brier", "mean"), test_n=("n", "mean")).reset_index()
    agg["_p"] = agg.protocol.map({p: i for i, p in enumerate(PROTO_ORDER)})
    agg["_m"] = agg.model.map({m: i for i, m in enumerate(MODEL_ORDER)})
    return agg.sort_values(["_p", "_m"]).drop(columns=["_p", "_m"]).reset_index(drop=True)


def _figures(agg: pd.DataFrame, runs: list[dict], out) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    if not agg.empty:
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(agg) + 1.2))
        labels = [f"{p}  {m}" for p, m in zip(agg.protocol, agg.model)]
        y = np.arange(len(agg))[::-1]
        ax.barh(y, agg.macro_f1_mean, xerr=agg.macro_f1_sd.fillna(0), color="#0f5e66", alpha=0.85, capsize=3)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("test macro-F1 (mean ± sd over seeds)")
        for yi, v, n in zip(y, agg.macro_f1_mean, agg.n_seeds):
            ax.text(min(v + 0.01, 0.93), yi, f"{v:.3f} (n={n})", va="center", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "protocol_comparison.png", dpi=130)
        plt.close(fig)
        files.append("protocol_comparison.png")
    sel = [r for r in runs if r["seed"] == 0 and r["model"] == "resnet18_ft"]
    if sel:
        fig, axes = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.4))
        axes = np.atleast_1d(axes)
        for ax, r in zip(axes, sel):
            cm = np.array(r["test"]["confusion_matrix"])
            classes = list(r["test"]["per_class"].keys())
            ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(len(cm)):
                for j in range(len(cm)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm[i].sum() * 0.5 else "black")
            ax.set_xticks(range(len(classes)), [c[:5] for c in classes], fontsize=7)
            ax.set_yticks(range(len(classes)), [c[:5] for c in classes], fontsize=7)
            ax.set_title(f"{r['protocol']} acc={r['test']['accuracy']:.3f}", fontsize=8)
        fig.supxlabel("predicted", fontsize=8)
        fig.supylabel("true", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "confusion_resnet18_ft_seed0.png", dpi=130)
        plt.close(fig)
        files.append("confusion_resnet18_ft_seed0.png")
    return files


def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            if isinstance(v, float):
                cells.append("—" if np.isnan(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _md_extra(summary: dict, runs: list[dict]) -> list[str]:
    md = []
    pl = summary.get("patient_level") or []
    if pl:
        d = pd.DataFrame(pl)
        d = d.assign(_p=d.protocol.map({p: i for i, p in enumerate(PROTO_ORDER)}),
                     _m=d.model.map({m: i for i, m in enumerate(MODEL_ORDER)})).sort_values(["_p", "_m", "seed"])
        g = d.groupby(["protocol", "model"], sort=False).agg(n_seeds=("seed", "nunique"), patients=("patients", "mean"),
                                                             accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
                                                             macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).reset_index()
        md += ["## Patient-level results (Figshare test sets; unit = patient)", "",
               "Each test patient is scored once, by the mean of its slice probabilities (rule fixed a priori). "
               "Every Figshare patient has a single tumour type. Under F-R the same patients also appear in training, "
               "so F-R patient-level numbers remain leaky.", "",
               _md_table(g, ["protocol", "model", "n_seeds", "patients", "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd"],
                         {"patients": "{:.0f}"}), "",
               "Seed-0 runs with 95 % patient-bootstrap CIs:", "",
               "| run | patients | accuracy [95% CI] | macro-F1 [95% CI] | sensitivity glioma / meningioma / pituitary | specificity glioma / meningioma / pituitary |",
               "|---|---|---|---|---|---|"]
        for r in pl:
            if r["seed"] != 0:
                continue
            cw = r["class_wise"]
            sens = " / ".join(_ci(cw[c]["sensitivity"], cw[c]["ci95"].get("sensitivity"), "{:.2f}") for c in cw)
            spec = " / ".join(_ci(cw[c]["specificity"], cw[c]["ci95"].get("specificity"), "{:.2f}") for c in cw)
            md.append(f"| {r['run']} | {r['patients']} | {_ci(r['accuracy'], r['ci95'].get('accuracy'))} | "
                      f"{_ci(r['macro_f1'], r['ci95'].get('macro_f1'))} | {sens} | {spec} |")
        md.append("")
    cw = summary.get("class_wise_seed0") or []
    if cw:
        md += ["## Class-wise slice-level metrics, seed-0 runs (95 % cluster-bootstrap CIs)", "",
               "Clusters: patients (F-P, F-R), leak groups (K-A/K-B/K-C, F-X). One-vs-rest; AP = average precision (PR-AUC).", "",
               "| run | cohort | class | n | sensitivity | specificity | PPV | ROC-AUC | AP |", "|---|---|---|---|---|---|---|---|---|"]
        for r in cw:
            for c, v in r["class_wise"].items():
                ci = v.get("ci95", {})
                md.append(f"| {r['run']} | {r['cohort']} | {c} | {v['support']} | {_ci(v['sensitivity'], ci.get('sensitivity'))} | "
                          f"{_ci(v['specificity'], ci.get('specificity'))} | {_ci(v['ppv'], ci.get('ppv'))} | "
                          f"{_ci(v.get('roc_auc'), ci.get('roc_auc'))} | {_ci(v.get('average_precision'), ci.get('average_precision'))} |")
        md.append("")
    fx = [r for r in runs if r.get("external_F-X") and r["seed"] == 0]
    if fx:
        md += ["## F-X source-shift stress test, seed-0 F-P models (95 % CIs over leak groups)", "",
               "Not an independent clinical test: non-Figshare images from the same Kaggle compilation, unverified labels, "
               "skewed classes. Patient IDs do not exist for these images.", "",
               "| run | n | clusters | accuracy [95% CI] | macro-F1 [95% CI] | ECE |", "|---|---|---|---|---|---|"]
        for r in fx:
            t = r["external_F-X"]
            md.append(f"| {r['run']} | {t['n']} | {t['ci95'].get('n_clusters')} | {_ci(t['accuracy'], t['ci95'].get('accuracy'))} | "
                      f"{_ci(t['macro_f1'], t['ci95'].get('macro_f1'))} | {t['ece']:.3f} |")
        md.append("")
    b = summary.get("bdx_descriptive")
    if b:
        a, res = b["audit"], b["results"]
        md += ["## BD-X: BDNeuro-MRI v9 — audit and descriptive analysis (NOT an external test)", "",
               f"Audit: {a['excluded_not_independent']} of {a['n_images']} images duplicate Figshare or Kaggle v2 images "
               f"({a['images_exact_copy_of_figshare_or_kaggle']} pixel-identical). BD-X was therefore withdrawn as an "
               f"independent-source test (docs/EXTERNAL_BDNEURO.md). The pre-specified evaluation was run once on the "
               f"{res['test_n']} remaining tumour images ({res['n_clusters']} duplicate-group clusters; no patient IDs; "
               "origin unverified — see the audit).", "",
               "| run | n | accuracy [95% CI] | macro-F1 [95% CI] | no-tumour images named as a tumour | median top score on no-tumour images |",
               "|---|---|---|---|---|---|"]
        for run, m in res["models"].items():
            if not isinstance(m, dict):
                continue
            nt = m["notumor_images"]
            md.append(f"| {run} | {m['n']} | {_ci(m['accuracy'], m['ci95'].get('accuracy'))} | {_ci(m['macro_f1'], m['ci95'].get('macro_f1'))} | "
                      f"{sum(nt['predicted_class_counts'].values())}/{nt['n']} | {nt['top_score_median']:.2f} |")
        md.append("")
    s = summary.get("gradcam_sanity")
    if s:
        md += ["## Grad-CAM sanity checks (Adebayo et al. 2018) on F-P seed-0 validation images", "",
               "Similarity of each randomised model's Grad-CAM to the trained model's (target = trained model's predicted "
               "class). Values near 1 would mean the map does not depend on those weights.", "",
               "| run | randomisation | stage | images | Spearman median | SSIM median | energy in mask | pointing game |",
               "|---|---|---|---|---|---|---|---|"]
        for r in s["parameter_randomisation"]:
            md.append(f"| {r['run']} | {r['kind']} | {r['stage']} | {r['n_images']} | {r['spearman']['median']} | {r['ssim']['median']} | "
                      f"{r['energy_in_mask_mean']} | {r['pointing_game']} |")
        md.append("")
        dr = s.get("data_randomisation")
        if isinstance(dr, dict):
            rl = dr["random_label_model"]
            md += [f"Label randomisation: ResNet-18 fine-tuned on permuted F-P seed-0 training labels for {rl['epochs']} epochs "
                   f"(train accuracy on its random labels {rl['final']['train_acc_random_labels']:.3f}; validation accuracy on true labels "
                   f"{rl['final']['val_acc_true_labels']:.3f}). On {dr['n_images']} validation images, Spearman between its maps and the real model's: "
                   f"median {dr['spearman_real_vs_random_own_class']['median']} (own predicted class), "
                   f"{dr['spearman_real_vs_random_same_class']['median']} (same class as the real model).", "",
                   "| model | energy in mask | enrichment (median) | pointing game | IoU@0.5 |", "|---|---|---|---|---|"]
            for tag, v in dr["mask_agreement"].items():
                md.append(f"| {tag} | {v['energy_in_mask_mean']} | {v['enrichment_median']} | {v['pointing_game']} | {v['iou_at_0.5_mean']} |")
            md.append("")
    v = summary.get("verification")
    if v:
        md += ["## Integrity verification (`mritrust verify`)", "",
               f"- split files match SHA256SUMS: {v['split_checksums']['ok']} ({v['split_checksums'].get('files')} files)",
               f"- patient/duplicate groups never cross partitions in F-P, K-B, K-C: {v['patient_disjoint_splits']['ok']}",
               f"- every run evaluated exactly the committed val/test partitions: {v['runs_match_committed_splits']['ok']} "
               f"({v['runs_match_committed_splits'].get('runs')} runs)", ""]
    return md


def build() -> dict:
    runs = load_runs()
    out = reports_dir() / "results"
    out.mkdir(parents=True, exist_ok=True)
    agg = aggregate(runs)
    leaks = leak_breakdown(runs)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_runs": len(runs),
        "protocols": PROTOCOLS,
        "aggregate": json.loads(agg.to_json(orient="records")) if not agg.empty else [],
        "runs": [{"run": r["run"], "protocol": r["protocol"], "model": r["model"], "seed": r["seed"], "device": r.get("device"),
                  "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "train_n": r["train_n"], "val_n": r["val_n"],
                  "val": _slim(r["val"]), "test": _slim(r["test"]),
                  **({"external_F-X": _slim(r["external_F-X"])} if r.get("external_F-X") else {})} for r in runs],
        "confusion": {}, "reliability": {}, "roc": {},
        "kaggle_leak_breakdown": leaks,
    }
    for r in runs:
        if r["seed"] != 0:
            continue
        for key, t in (("", r["test"]), ("@F-X", r.get("external_F-X"))):
            if not t:
                continue
            k = r["run"] + key
            summary["confusion"][k] = {"classes": list(t["per_class"].keys()), "matrix": t["confusion_matrix"]}
            summary["reliability"][k] = t["reliability"]
            summary["roc"][k] = {c: {"fpr": v["fpr"], "tpr": v["tpr"]} for c, v in t.get("curves", {}).items()}
    from mritrust.verify import run_all

    summary["verification"] = run_all()
    pl = patient_level(runs)
    summary["patient_level"] = pl
    cw = class_wise_seed0(runs)
    summary["class_wise_seed0"] = cw
    bdx = _load_json(reports_dir() / "external" / "bdneuro" / "bdx_results.json")
    bda = _load_json(reports_dir() / "external" / "bdneuro" / "audit_summary.json")
    if bdx:
        summary["bdx_descriptive"] = {"audit": bda, "results": bdx}
    san = _load_json(reports_dir() / "sanity" / "sanity_summary.json")
    if san:
        summary["gradcam_sanity"] = san
    sc = reports_dir() / "shortcuts" / "shortcut_summary.json"
    if sc.exists():
        summary["shortcuts"] = json.loads(sc.read_text())
    gc = reports_dir() / "gradcam" / "gradcam_mask_summary.json"
    if gc.exists():
        summary["gradcam_mask"] = json.loads(gc.read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    figs = _figures(agg, runs, out)

    md = ["# Results (generated)", "", f"Generated {summary['generated_at']} from {len(runs)} completed runs in `runs/`. "
          "Do not edit by hand: re-run `mritrust report`. "
          "All numbers are for 2-D tumour-type classification of curated tumour-containing slices; none is a "
          "diagnostic, detection or clinical performance figure.", ""]
    if not agg.empty:
        md += ["## Test performance by protocol and model", "",
               _md_table(agg, ["protocol", "model", "n_seeds", "test_n", "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd", "auc_mean", "ece_mean"],
                         {"test_n": "{:.0f}"}), ""]
    ci_rows = [{"run": r["run"], "acc": r["test"]["accuracy"], "acc_ci": r["test"]["ci95"].get("accuracy"),
                "f1": r["test"]["macro_f1"], "f1_ci": r["test"]["ci95"].get("macro_f1"), "clusters": r["test"]["ci95"].get("n_clusters")}
               for r in runs if r["seed"] == 0]
    if ci_rows:
        md += ["## Seed-0 runs with 95% cluster-bootstrap CIs (clusters = patients for Figshare, leak groups for Kaggle)", "",
               "| run | accuracy [95% CI] | macro-F1 [95% CI] | clusters |", "|---|---|---|---|"]
        for c in ci_rows:
            md.append(f"| {c['run']} | {c['acc']:.3f} [{c['acc_ci'][0]:.3f}, {c['acc_ci'][1]:.3f}] | {c['f1']:.3f} [{c['f1_ci'][0]:.3f}, {c['f1_ci'][1]:.3f}] | {c['clusters']} |")
        md.append("")
    if leaks:
        ld = pd.DataFrame(leaks).groupby(["protocol", "model", "subset"]).agg(n=("n", "mean"), accuracy=("accuracy", "mean"), seeds=("seed", "nunique")).reset_index()
        md += ["## Kaggle-trained models: accuracy on test subsets by link to the training split", "", _md_table(ld, ["protocol", "model", "subset", "seeds", "n", "accuracy"], {"n": "{:.0f}"}), ""]
    if "shortcuts" in summary:
        sd = pd.DataFrame(summary["shortcuts"])
        md += ["## Shortcut baselines (no CNN)", "", _md_table(sd, ["protocol", "features", "n_seeds", "test_n", "accuracy_mean", "macro_f1_mean", "chance_accuracy"], {"test_n": "{:.0f}", "n_seeds": "{:.0f}"}), ""]
    if "gradcam_mask" in summary:
        gd = pd.DataFrame(summary["gradcam_mask"])
        md += ["## Grad-CAM vs expert tumour masks (Figshare patient-grouped test set)", "", _md_table(gd, list(gd.columns)), ""]
    md += _md_extra(summary, runs)
    md += ["## Figures", ""] + [f"![{f}]({f})" for f in figs]
    (out / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))
    return summary


if __name__ == "__main__":
    build()

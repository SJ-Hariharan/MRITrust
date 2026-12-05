"""Error analysis of the deployed model on its held-out test split (`mritrust errors`).

Reads the test predictions written once by ``train.py`` (``predictions_test.csv``; the test split
was evaluated exactly once with the validation-selected checkpoint) and recomputes Grad-CAM only for
the example figure. Nothing here is used for selection or tuning.

Questions:
* Which classes are confused with which (false negatives and false positives per class, separately)?
* Are errors spread over many patients or concentrated in a few (a patient-level effect)?
* How confident is the model when it is wrong (does confidence separate errors)?
* Do errors depend on simple image properties (tumour size from the expert mask, brightness,
  original resolution)? Strong dependence on non-anatomical properties would hint at shortcuts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mritrust.config import MissingInput, manifests_dir, reports_dir, runs_dir


def analyse(pred: pd.DataFrame, images: pd.DataFrame, classes: list[str], temperature: float | None = None,
            tau: float | None = None) -> dict:
    d = pred.merge(images, on="uid", how="left", suffixes=("", "_m"))
    d["correct"] = d.pred == d.label
    out = {"n": int(len(d)), "n_errors": int((~d.correct).sum()), "accuracy": float(d.correct.mean())}
    cm = pd.crosstab(d.label, d.pred).reindex(index=classes, columns=classes, fill_value=0)
    out["confusion"] = {"classes": classes, "matrix": cm.to_numpy().tolist()}
    out["per_class"] = {}
    for c in classes:
        fn = d[(d.label == c) & (d.pred != c)]
        fp = d[(d.pred == c) & (d.label != c)]
        out["per_class"][c] = {"support": int((d.label == c).sum()),
                               "false_negatives": int(len(fn)), "fn_predicted_as": fn.pred.value_counts().to_dict(),
                               "false_positives": int(len(fp)), "fp_true_labels": fp.label.value_counts().to_dict()}
    err = d[~d.correct]
    per_pat = err.groupby("patient_id").size().sort_values(ascending=False)
    pats_total = d.patient_id.nunique()
    out["patients"] = {"test_patients": int(pats_total), "patients_with_any_error": int(len(per_pat)),
                       "errors_in_top3_patients": int(per_pat.head(3).sum()),
                       "share_of_errors_in_top3_patients": float(per_pat.head(3).sum() / max(len(err), 1)),
                       "max_errors_one_patient": int(per_pat.max()) if len(per_pat) else 0}
    pl = d.groupby("patient_id").agg(label=("label", "first"), **{f"p_{c}": (f"p_{c}", "mean") for c in classes})
    pl["pred"] = [classes[i] for i in pl[[f"p_{c}" for c in classes]].to_numpy().argmax(1)]
    out["patients"]["patient_level_errors"] = int((pl.pred != pl.label).sum())
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    out["confidence"] = {"correct": dict(zip(map(str, q), np.quantile(d.confidence[d.correct], q).round(4).tolist())),
                         "wrong": dict(zip(map(str, q), np.quantile(err.confidence, q).round(4).tolist())) if len(err) else {},
                         "wrong_with_confidence_ge_0.9": int((err.confidence >= 0.9).sum())}
    edges = np.linspace(0, 1, 21)
    out["confidence_hist"] = {"edges": edges.round(2).tolist(),
                              "correct": np.histogram(d.confidence[d.correct], edges)[0].tolist(),
                              "wrong": np.histogram(err.confidence, edges)[0].tolist()}
    if temperature:
        from scipy.special import softmax
        logp = np.log(np.clip(d[[f"p_{c}" for c in classes]].to_numpy(), 1e-12, 1))
        cal = softmax(logp / temperature, axis=1).max(1)
        out["confidence_hist"]["calibrated_correct"] = np.histogram(cal[d.correct.to_numpy()], edges)[0].tolist()
        out["confidence_hist"]["calibrated_wrong"] = np.histogram(cal[~d.correct.to_numpy()], edges)[0].tolist()
        if tau is not None:
            wrong = ~d.correct.to_numpy()
            out["abstention"] = {"temperature": temperature, "tau": tau,
                                 "errors_withheld": int((wrong & (cal < tau)).sum()),
                                 "errors_passing_abstention": int((wrong & (cal >= tau)).sum()),
                                 "correct_withheld": int((~wrong & (cal < tau)).sum())}
    strata = {}
    for col, name in (("mask_area_frac", "tumour area (expert mask, share of image)"), ("mean", "mean intensity"),
                      ("width", "original width (px)")):
        if col not in d or d[col].nunique() < 2:
            continue
        try:
            bins = pd.qcut(d[col], 3, duplicates="drop")
        except ValueError:
            continue
        g = d.groupby(bins, observed=True).correct.agg(["size", "mean"])
        strata[name] = [{"bin": str(k), "n": int(r["size"]), "error_rate": round(1 - float(r["mean"]), 4)} for k, r in g.iterrows()]
    out["error_rate_by_stratum"] = strata
    return out


def example_figure(run: str, err: pd.DataFrame, out: Path, n: int = 8) -> str | None:
    """Misclassified test slices with Grad-CAM for the predicted class (Figshare images, CC BY 4.0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image

    from mritrust.data.cache import ImageCache
    from mritrust.evaluation.explainability import GradCAM, overlay_rgb
    from mritrust.models.architectures import build_model, gradcam_target_layer
    from mritrust.models.data import eval_transform, to_tensor_3ch

    ckp = runs_dir() / run / "best.pt"
    if not ckp.exists() or err.empty:
        return None
    ck = torch.load(ckp, map_location="cpu", weights_only=True)
    model = build_model(ck["model_name"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()
    cam_fn = GradCAM(model, gradcam_target_layer(model, ck["model_name"]))
    cache, size = ImageCache(), ck.get("input_size", 224)
    pick = err.sort_values("confidence", ascending=False).head(n)
    fig, axes = plt.subplots(2, len(pick), figsize=(2.1 * len(pick), 4.6))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for j, r in enumerate(pick.itertuples()):
        g = np.asarray(cache.image(r.uid))
        x = eval_transform(size)(to_tensor_3ch(g)).unsqueeze(0)
        cam, _ = cam_fn(x, class_idx=ck["classes"].index(r.pred))
        g224 = np.asarray(Image.fromarray(g).resize((size, size), Image.Resampling.BILINEAR))
        axes[0, j].imshow(g224, cmap="gray")
        axes[0, j].set_title(f"true {r.label}\npred {r.pred} ({r.confidence:.2f})", fontsize=7)
        axes[1, j].imshow(overlay_rgb(g224, cam))
        for a in axes[:, j]:
            a.axis("off")
    cam_fn.remove()
    fig.suptitle("Most confident test errors: slice (top) and Grad-CAM for the predicted class (bottom). "
                 "Figshare brain tumor dataset, CC BY 4.0", fontsize=8)
    fig.tight_layout()
    p = out / "misclassified_examples.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def run(run_name: str | None = None) -> dict:
    if run_name is None:
        sp = reports_dir() / "selection" / "model_selection.json"
        if not sp.exists():
            raise MissingInput("Run `mritrust select` first.")
        run_name = json.loads(sp.read_text())["selected_run"]
    rd = runs_dir() / run_name
    pp = rd / "predictions_test.csv"
    if not pp.exists():
        raise MissingInput(f"No test predictions at {pp}.")
    metrics = json.loads((rd / "metrics.json").read_text())
    classes = list(metrics["test"]["per_class"].keys())
    pred = pd.read_csv(pp)
    images = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "patient_id", "mask_area_frac", "mean", "width"],
                         dtype={"patient_id": str})
    rel = reports_dir() / "reliability" / "reliability.json"
    relj = json.loads(rel.read_text()) if rel.exists() else {}
    T = relj.get("temperature")
    tau = relj.get("abstention", {}).get("rule", {}).get("threshold")
    res = {"run": run_name, "split": metrics.get("split_file", f"{metrics['protocol']}_seed{metrics['seed']}.csv"),
           **analyse(pred, images, classes, T, tau)}
    out = reports_dir() / "errors"
    out.mkdir(parents=True, exist_ok=True)
    d = pred.merge(images, on="uid")
    try:
        res["figure"] = example_figure(run_name, d[d.pred != d.label], out)
    except MissingInput:
        res["figure"] = None
    (out / "error_analysis.json").write_text(json.dumps(res, indent=2))
    write_markdown(res, out)
    print(f"[errors] {res['n_errors']} errors of {res['n']} -> {out}")
    return res


def write_markdown(r: dict, out: Path) -> None:
    L = ["# Error analysis (generated by `mritrust errors`)", "",
         f"Model `{r['run']}`, held-out test split `{r['split']}` ({r['n']} slices, {r['patients']['test_patients']} patients). "
         f"Slice accuracy {r['accuracy']:.3f}; {r['n_errors']} errors.", "",
         "## Confusions (rows = true class, columns = predicted)", "",
         "| true \\ pred | " + " | ".join(r["confusion"]["classes"]) + " |", "|---" * (len(r["confusion"]["classes"]) + 1) + "|"]
    for c, row in zip(r["confusion"]["classes"], r["confusion"]["matrix"]):
        L.append(f"| {c} | " + " | ".join(map(str, row)) + " |")
    L += ["", "## False negatives and false positives per class", "",
          "| class | support | false negatives (missed) | predicted as | false positives | true labels of FPs |", "|---|---|---|---|---|---|"]
    for c, v in r["per_class"].items():
        L.append(f"| {c} | {v['support']} | {v['false_negatives']} | {v['fn_predicted_as']} | {v['false_positives']} | {v['fp_true_labels']} |")
    p = r["patients"]
    L += ["", "## Are errors concentrated in a few patients?", "",
          f"{p['patients_with_any_error']} of {p['test_patients']} test patients have at least one misclassified slice; the three "
          f"patients with the most errors account for {p['errors_in_top3_patients']} errors "
          f"({p['share_of_errors_in_top3_patients']:.0%}); the maximum for one patient is {p['max_errors_one_patient']}. "
          f"At patient level (mean slice probability) {p['patient_level_errors']} patients are misclassified. "
          "Concentration means slice-level error counts overstate the number of independent failures.", "",
          "## Confidence of correct versus wrong predictions (uncalibrated softmax)", "",
          f"Quantiles, correct: {r['confidence']['correct']}", "", f"Quantiles, wrong: {r['confidence']['wrong']}", "",
          f"Wrong predictions with uncalibrated confidence >= 0.9: {r['confidence']['wrong_with_confidence_ge_0.9']}.", "",
          *([f"With the deployed abstention rule (temperature {r['abstention']['temperature']:.3f}, threshold {r['abstention']['tau']:.3f} on "
             f"calibrated confidence), {r['abstention']['errors_withheld']} errors are withheld and "
             f"**{r['abstention']['errors_passing_abstention']} errors would still be shown as a class**; "
             f"{r['abstention']['correct_withheld']} correct predictions are withheld. A higher threshold would catch more errors at "
             "the cost of coverage (see the risk-coverage curve in reports/reliability/).", ""] if r.get("abstention") else []),
          "## Error rate by image property (test-set tertiles)", ""]
    for name, rows in r["error_rate_by_stratum"].items():
        L.append(f"- {name}: " + "; ".join(f"{x['bin']} n={x['n']} error {x['error_rate']:.3f}" for x in rows))
    L += ["", "Differences across tertiles are descriptive: with ~30 errors, none of these comparisons is powered for a test.", ""]
    if r.get("figure"):
        L += [f"![Most confident errors]({r['figure']})", ""]
    (out / "ERROR_ANALYSIS.md").write_text("\n".join(L).rstrip("\n") + "\n")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    run(a.run)


if __name__ == "__main__":
    main()

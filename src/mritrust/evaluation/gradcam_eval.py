"""Grad-CAM over the Figshare patient-grouped TEST set, compared with expert masks.

Run only after model selection is finished (models were selected on validation
macro-F1; nothing here feeds back into training or selection).

Baselines that make the numbers interpretable:
* ``uniform``      a flat heatmap: energy_in_mask = mask area (enrichment = 1).
* ``centre prior`` an isotropic Gaussian at the image centre (sigma = 1/4 width):
                   tumours are often central, so a model that merely "looks at the
                   middle" would score this well without localising anything.

Outputs reports/gradcam/: per-image CSV, summary JSON, example figures.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from mritrust.config import manifests_dir, reports_dir, runs_dir
from mritrust.data.cache import ImageCache
from mritrust.evaluation.explainability import GradCAM, mask_agreement, overlay_rgb
from mritrust.models.architectures import build_model, gradcam_target_layer
from mritrust.models.data import eval_transform, to_tensor_3ch


def centre_prior(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c, s = (size - 1) / 2, size / 4
    g = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * s * s))
    return g / g.max()


def run_one(run: str, cache: ImageCache, device: str = "cpu") -> pd.DataFrame:
    ck = torch.load(runs_dir() / run / "best.pt", map_location="cpu", weights_only=True)
    classes, name, size = ck["classes"], ck["model_name"], ck.get("input_size", 224)
    model = build_model(name, len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    cam_fn = GradCAM(model, gradcam_target_layer(model, name))
    split = pd.read_csv(manifests_dir() / "splits" / f"{ck['protocol']}_seed{ck['seed']}.csv")
    te = split[split.split == "test"]
    tf = eval_transform(size)
    prior = centre_prior(size)
    rows = []
    for r in te.itertuples():
        g = cache.image(r.uid)
        mask = np.asarray(Image.fromarray(cache.mask(r.uid) * 255).resize((size, size), Image.Resampling.NEAREST)) > 0
        cam, probs = cam_fn(tf(to_tensor_3ch(g)).unsqueeze(0).to(device))
        pred = int(probs.argmax())
        row = {"run": run, "uid": r.uid, "label": r.label, "pred": classes[pred], "confidence": float(probs.max()),
               "correct": classes[pred] == r.label}
        row.update(mask_agreement(cam, mask))
        row.update({f"centre_{k}": v for k, v in mask_agreement(prior, mask).items() if k != "mask_area"})
        rows.append(row)
    cam_fn.remove()
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> list[dict]:
    out = []
    for run, d in df.groupby("run"):
        for subset, s in [("all", d), ("correct", d[d.correct]), ("misclassified", d[~d.correct])] + [(f"class={c}", d[d.label == c]) for c in sorted(d.label.unique())]:
            if len(s) == 0:
                continue
            out.append({"run": run, "subset": subset, "n": int(len(s)),
                        "mask_area_mean": round(float(s.mask_area.mean()), 4),
                        "energy_in_mask_mean": round(float(s.energy_in_mask.mean()), 4),
                        "enrichment_median": round(float(s.enrichment.median()), 2),
                        "pointing_game": round(float(s.pointing_game.mean()), 4),
                        "iou_at_0.5_mean": round(float(s["iou_at_0.5"].mean()), 4),
                        "centre_prior_energy_in_mask": round(float(s.centre_energy_in_mask.mean()), 4),
                        "centre_prior_pointing_game": round(float(s.centre_pointing_game.mean()), 4)})
    return out


def example_figure(run: str, df: pd.DataFrame, cache: ImageCache, device: str = "cpu") -> str:
    """Correct (per class), misclassified, high-confidence errors and low-confidence predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage

    d = df[df.run == run]
    picks = []
    for c in sorted(d.label.unique()):
        picks += [("correct", x) for x in d[d.correct & (d.label == c)].sort_values("uid").head(2).itertuples()]
    picks += [("high-confidence error", x) for x in d[~d.correct].sort_values("confidence", ascending=False).head(3).itertuples()]
    picks += [("misclassified", x) for x in d[~d.correct].sort_values("confidence").head(2).itertuples()]
    picks += [("low-confidence", x) for x in d.sort_values("confidence").head(3).itertuples()]
    ck = torch.load(runs_dir() / run / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(ck["model_name"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    cam_fn = GradCAM(model.to(device), gradcam_target_layer(model, ck["model_name"]))
    size, tf = ck.get("input_size", 224), eval_transform(ck.get("input_size", 224))
    cols = 4
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (kind, x) in zip(axes.ravel(), picks):
        g = cache.image(x.uid)
        cam, _ = cam_fn(tf(to_tensor_3ch(g)).unsqueeze(0).to(device))
        g224 = np.asarray(Image.fromarray(np.array(g)).resize((size, size), Image.Resampling.BILINEAR))
        mask = np.asarray(Image.fromarray(cache.mask(x.uid) * 255).resize((size, size), Image.Resampling.NEAREST)) > 0
        ax.imshow(overlay_rgb(g224, cam))
        edge = mask ^ ndimage.binary_erosion(mask, iterations=2)
        yy, xx = np.nonzero(edge)
        ax.scatter(xx, yy, s=0.15, c="white")
        ax.set_title(f"{kind}\ntrue={x.label} pred={x.pred} p={x.confidence:.2f}\nE_in={x.energy_in_mask:.2f} area={x.mask_area:.3f}", fontsize=7)
    cam_fn.remove()
    fig.suptitle(f"Grad-CAM ({run}); white outline = expert tumour mask; test patients only", fontsize=9)
    fig.tight_layout()
    out = reports_dir() / "gradcam" / f"examples_{run}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out.name


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run names (default: every F-P seed-0 run with a checkpoint)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    runs = a.runs or sorted(p.parent.name for p in runs_dir().glob("F-P__*__s0/best.pt"))
    cache = ImageCache()
    out = reports_dir() / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([run_one(r, cache, a.device) for r in runs], ignore_index=True)
    df.to_csv(out / "gradcam_per_image.csv", index=False)
    summ = summarise(df)
    (out / "gradcam_mask_summary.json").write_text(json.dumps(summ, indent=2))
    for r in runs:
        example_figure(r, df, cache, a.device)
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()

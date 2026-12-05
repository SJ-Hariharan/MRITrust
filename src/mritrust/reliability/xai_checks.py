"""Additional Grad-CAM checks for the deployed model (`mritrust xai-checks`).

Run on the F-P seed-0 VALIDATION images (never the test split), complementing the
parameter/label randomisation tests in ``evaluation/sanity_checks.py`` and the mask
comparison in ``evaluation/gradcam_eval.py``:

1. Class contrast. Grad-CAM for each of the three target classes on the same image.
   If the maps for different classes are nearly identical (high rank correlation),
   the explanation is not class-discriminative and says little about *why* a class won.
2. Perturbation stability. Small, label-preserving changes: additive Gaussian noise
   (sigma = 2 % of the intensity range), brightness x1.10, and a 4-pixel translation
   (the map is shifted back before comparison). Reported: rank correlation with the
   original map and the share of predictions that flip. Unstable maps under
   imperceptible changes should not be read closely.
3. Off-anatomy focus. Share of heatmap energy (a) in a 10 % border band of the image
   and (b) on background pixels (outside the head: intensity <= 10/255 after
   smoothing). Compared with the share of the image those regions occupy. Systematic
   focus there would suggest a border/background shortcut.

None of these shows that the model reasons like a radiologist; they test whether the
map is model-dependent, class-specific, stable and on anatomy.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from mritrust.config import MissingInput, manifests_dir, reports_dir, runs_dir
from mritrust.data.cache import ImageCache
from mritrust.evaluation.explainability import GradCAM
from mritrust.evaluation.sanity_checks import spearman
from mritrust.models.architectures import build_model, gradcam_target_layer
from mritrust.models.data import eval_transform, to_tensor_3ch


def background_mask(gray_u8: np.ndarray, thr: int = 10) -> np.ndarray:
    sm = ndimage.uniform_filter(gray_u8.astype(np.float32), 5)
    fg = ndimage.binary_fill_holes(sm > thr)
    return ~fg


def border_mask(size: int, frac: float = 0.10) -> np.ndarray:
    b = int(round(size * frac))
    m = np.zeros((size, size), bool)
    m[:b], m[-b:], m[:, :b], m[:, -b:] = True, True, True, True
    return m


def energy_share(cam: np.ndarray, region: np.ndarray) -> float:
    t = cam.sum()
    return float((cam * region).sum() / t) if t > 0 else float("nan")


def shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def run(run_name: str | None = None, n_max: int | None = None, device: str = "cpu") -> dict:
    if run_name is None:
        sp = reports_dir() / "selection" / "model_selection.json"
        if not sp.exists():
            raise MissingInput("Run `mritrust select` first.")
        run_name = json.loads(sp.read_text())["selected_run"]
    ckp = runs_dir() / run_name / "best.pt"
    if not ckp.exists():
        raise MissingInput(f"No checkpoint at {ckp}.")
    ck = torch.load(ckp, map_location="cpu", weights_only=True)
    classes, name, size = ck["classes"], ck["model_name"], ck.get("input_size", 224)
    model = build_model(name, len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    cam_fn = GradCAM(model, gradcam_target_layer(model, name))
    split = pd.read_csv(manifests_dir() / "splits" / f"{ck['protocol']}_seed{ck['seed']}.csv")
    va = split[split.split == "val"].sort_values("uid")
    if n_max and len(va) > n_max:
        va = va.sample(n_max, random_state=0).sort_values("uid")
    cache = ImageCache()
    tf = eval_transform(size)
    rng = np.random.default_rng(0)
    bmask = border_mask(size)
    from PIL import Image

    rows = []
    for r in va.itertuples():
        g256 = np.asarray(cache.image(r.uid))
        g = np.asarray(Image.fromarray(g256).resize((size, size), Image.Resampling.BILINEAR))
        bg = background_mask(g)
        x = tf(to_tensor_3ch(g256)).unsqueeze(0).to(device)
        cams = []
        for k in range(len(classes)):
            c, p = cam_fn(x, class_idx=k)
            cams.append(c)
        pred = int(p.argmax())
        c0 = cams[pred]
        pairs = [spearman(cams[i], cams[j]) for i in range(len(classes)) for j in range(i + 1, len(classes))]
        row = {"uid": r.uid, "label": r.label, "pred": classes[pred], "correct": classes[pred] == r.label,
               "class_contrast_spearman_mean": float(np.nanmean(pairs)) if not np.all(np.isnan(pairs)) else np.nan,
               "border_energy": energy_share(c0, bmask), "border_area": float(bmask.mean()),
               "background_energy": energy_share(c0, bg), "background_area": float(bg.mean())}
        g01 = g256.astype(np.float32) / 255
        variants = {
            "noise": np.clip(g01 + rng.normal(0, 0.02, g01.shape), 0, 1),
            "brightness": np.clip(g01 * 1.10, 0, 1),
        }
        for vname, v in variants.items():
            xv = tf(torch.from_numpy(v).float().unsqueeze(0).expand(3, -1, -1).contiguous()).unsqueeze(0).to(device)
            cv, pv = cam_fn(xv, class_idx=pred)
            row[f"{vname}_spearman"] = spearman(c0, cv)
            row[f"{vname}_flip"] = int(int(pv.argmax()) != pred)
        # translation: shift the 256 px input by 4 px (≈3.5 px at 224), shift the map back
        st = shift(g256, 4, 4)
        xs = tf(to_tensor_3ch(st)).unsqueeze(0).to(device)
        cs, ps = cam_fn(xs, class_idx=pred)
        d = round(4 * size / g256.shape[0])
        inner = np.zeros_like(c0, bool)
        inner[8:-8, 8:-8] = True
        row["translate_spearman"] = spearman(c0[inner], shift(cs, -d, -d)[inner])
        row["translate_flip"] = int(int(ps.argmax()) != pred)
        rows.append(row)
    cam_fn.remove()
    df = pd.DataFrame(rows)
    out = reports_dir() / "explainability"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "xai_checks_per_image.csv", index=False)

    def s(col):
        v = df[col].dropna()
        return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(v.median()), 4)}

    summary = {
        "run": run_name, "images": f"{ck['protocol']} seed-{ck['seed']} validation split (not the test split)", "n_images": int(len(df)),
        "class_contrast_spearman": s("class_contrast_spearman_mean"),
        "class_contrast_by_correct": {str(k): round(float(v), 4) for k, v in df.groupby("correct").class_contrast_spearman_mean.mean().items()},
        "perturbation": {v: {"spearman": s(f"{v}_spearman"), "prediction_flip_rate": round(float(df[f"{v}_flip"].mean()), 4)}
                         for v in ("noise", "brightness", "translate")},
        "border": {"energy": s("border_energy"), "area": round(float(df.border_area.mean()), 4),
                   "images_with_majority_energy_in_border": int((df.border_energy > 0.5).sum())},
        "background": {"energy": s("background_energy"), "area": s("background_area"),
                       "images_with_majority_energy_on_background": int((df.background_energy > 0.5).sum())},
    }
    (out / "xai_checks_summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown(summary, out)
    print(json.dumps(summary, indent=1))
    return summary


def write_markdown(s: dict, out: Path) -> None:
    sanity = reports_dir() / "sanity" / "sanity_summary.json"
    gc = reports_dir() / "gradcam" / "gradcam_mask_summary.json"
    L = ["# Explainability report (Grad-CAM)", "",
         "Grad-CAM (Selvaraju et al. 2017) is a visual attribution method: it shows which regions of the last convolutional "
         "feature map increased the score of a chosen class. It is **not** a segmentation, not a tumour boundary and not "
         "evidence that the model reasons like a radiologist. The app always computes the map for the class it reports "
         "(or the class the user selects), from the same forward pass as the prediction.", "",
         f"Deployed model: `{s['run']}`. Images: {s['images']} ({s['n_images']}).", "",
         "## 1. Is the map model-dependent? (Adebayo et al. 2018 sanity checks)", "", *_sanity_lines(sanity, s["run"]), "",
         "## 2. Is the map class-specific?", "",
         f"Mean pairwise Spearman correlation between the maps for the three classes on the same image: "
         f"**{s['class_contrast_spearman']['mean']:.3f}** (median {s['class_contrast_spearman']['median']:.3f}); by correctness: "
         f"{s['class_contrast_by_correct']}. Values near 1 would mean the map is the same whatever class is asked about.", "",
         "## 3. Is the map stable under small, label-preserving changes?", "",
         "| perturbation | Spearman with original map (mean / median) | prediction flip rate |", "|---|---|---|"]
    for k, v in s["perturbation"].items():
        L.append(f"| {k} | {v['spearman']['mean']:.3f} / {v['spearman']['median']:.3f} | {v['prediction_flip_rate']:.3f} |")
    b, g = s["border"], s["background"]
    L += ["", "## 4. Does the map sit on anatomy?", "",
          f"- Border band (outer 10 %, {b['area']:.0%} of the image): mean energy share {b['energy']['mean']:.3f}; "
          f"images with > 50 % of the energy in the border: {b['images_with_majority_energy_in_border']} of {s['n_images']}.",
          f"- Background outside the head (mean {g['area']['mean']:.0%} of the image): mean energy share {g['energy']['mean']:.3f}; "
          f"images with > 50 % of the energy on background: {g['images_with_majority_energy_on_background']} of {s['n_images']}.", "",
          "## 5. Overlap with expert tumour masks (test split)", "", *_mask_lines(gc, s["run"]), "",
          "## Interpretation limits", "",
          "- Grad-CAM at the last EfficientNet stage is a 7x7 map upsampled to 224x224: it cannot outline anything small.",
          "- Context around a tumour (oedema, mass effect, location such as the sella) can be equally discriminative; "
          "a map on the tumour does not prove the tumour itself drove the decision, and a map beside it does not prove a shortcut.",
          "- The checks above use validation images from the same source; behaviour on other scanners is untested.", ""]
    (out / "EXPLAINABILITY.md").write_text("\n".join(L).rstrip("\n") + "\n")


def _sanity_lines(p: Path, run: str) -> list[str]:
    if not p.exists():
        return ["Sanity checks have not been run in this checkout (`mritrust sanity run`)."]
    d = json.loads(p.read_text())
    casc = [r for r in d.get("parameter_randomisation", []) if r["run"] == run and r["kind"] == "cascading"]
    L = []
    if casc:
        L.append(f"Cascading re-initialisation of `{run}` from the output layer downwards (validation images): rank "
                 "correlation between the trained map and the randomised-model map, per stage:")
        L.append("")
        L.append("| randomised | Spearman mean | SSIM mean | energy in mask | pointing game |")
        L.append("|---|---|---|---|---|")
        for r in casc:
            L.append(f"| {r['stage']} | {r['spearman']['mean']:.3f} | {r['ssim']['mean']:.3f} | {r['energy_in_mask_mean']:.3f} | {r['pointing_game']:.3f} |")
        L.append("")
        L.append("Low correlations after randomisation mean the maps depend on the learned weights (the check passes).")
    else:
        L.append(f"No parameter-randomisation results for `{run}` in {p.name}.")
    dr = d.get("data_randomisation")
    if dr:
        ma = dr.get("mask_agreement", {})
        L.append("")
        L.append(f"Label randomisation was run for ResNet-18 only (a second EfficientNet on shuffled labels was not trained): "
                 f"pointing game real {ma.get('real', {}).get('pointing_game')} vs random-label model "
                 f"{ma.get('random_labels', {}).get('pointing_game')} on {dr.get('n_images')} validation images.")
    return L


def _mask_lines(p: Path, run: str) -> list[str]:
    if not p.exists():
        return ["Mask comparison has not been run in this checkout (`mritrust gradcam`)."]
    rows = [r for r in json.loads(p.read_text()) if r["run"] == run]
    if not rows:
        return [f"No mask comparison for `{run}`."]
    L = ["| subset | n | mask area | energy in mask | centre-prior energy | pointing game | centre-prior pointing |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['subset']} | {r['n']} | {r['mask_area_mean']:.3f} | {r['energy_in_mask_mean']:.3f} | "
                 f"{r['centre_prior_energy_in_mask']:.3f} | {r['pointing_game']:.3f} | {r['centre_prior_pointing_game']:.3f} |")
    L += ["", "Energy in mask above the centre prior means the maps concentrate on the annotated tumour more than a "
          "'look at the middle' heuristic would; it does not make the map a segmentation."]
    return L


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    run(a.run, a.max_images, a.device)


if __name__ == "__main__":
    main()

"""Sanity checks for Grad-CAM (Adebayo et al., NeurIPS 2018, "Sanity Checks for Saliency Maps").

Two tests, run on the Figshare patient-grouped VALIDATION images of seed 0 (never the
test set, so nothing here touches the held-out evaluation data):

1. Model parameter randomisation.
   * cascading: re-initialise stages from the classifier head downwards, one more
     stage each step, and recompute Grad-CAM for the class the trained model predicted;
   * independent: re-initialise one stage at a time, all others trained.
   If Grad-CAM maps barely change when the weights they are supposed to explain are
   destroyed, the maps are not explaining the trained model.

2. Data (label) randomisation.
   A ResNet-18 is fine-tuned on the F-P seed-0 TRAINING images with randomly permuted
   labels until it memorises them (training accuracy >= 95 %, no augmentation), then
   its Grad-CAM maps on validation images are compared with those of the real model.
   If a model that learned nothing generalisable still produces maps that overlap
   the tumour masks as well as the real model's, mask overlap is not evidence of
   tumour-related features.

Similarity: Spearman rank correlation between maps (maps are non-negative, so the
"absolute value" variant of the paper is the same thing), SSIM (Gaussian window,
sigma 1.5, on maps in [0, 1]), and the same mask-agreement metrics used in
gradcam_eval.py. Outputs: reports/sanity/.

These checks test whether the explanation depends on the model; they cannot show
that an explanation is clinically meaningful.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage, stats
from torch import nn
from torch.utils.data import DataLoader

from mritrust.config import MissingInput, manifests_dir, reports_dir, runs_dir
from mritrust.evaluation.explainability import GradCAM, mask_agreement
from mritrust.evaluation.gradcam_eval import centre_prior
from mritrust.models.architectures import build_model, gradcam_target_layer

RANDOM_LABEL_RUN = "_sanity/F-P__resnet18_ft__s0__random_labels"
PRIMARY_RUN = "F-P__resnet18_ft__s0"


# --------------------------------------------------------------------------- stages
def stages(model: nn.Module, name: str) -> list[tuple[str, nn.Module]]:
    """Randomisation stages ordered from the output (logits) towards the input."""
    if name in ("resnet18_ft", "resnet18_frozen"):
        net = model.net if name == "resnet18_frozen" else model
        return [("fc", net.fc), ("layer4", net.layer4), ("layer3", net.layer3), ("layer2", net.layer2),
                ("layer1", net.layer1), ("stem", nn.ModuleList([net.conv1, net.bn1]))]
    if name == "efficientnet_b0_ft":
        out = [("classifier", model.classifier)]
        out += [(f"features.{i}", model.features[i]) for i in range(len(model.features) - 1, -1, -1)]
        return out
    if name == "smallcnn":
        out = [("classifier", model.classifier)]
        out += [(f"features.{i}", model.features[i]) for i in range(len(model.features) - 1, -1, -1)]
        return out
    raise ValueError(name)


def reinit_(module: nn.Module, seed: int) -> None:
    """Re-initialise every parameterised submodule with PyTorch's default initialiser."""
    with torch.random.fork_rng(devices=[]):  # do not disturb the caller's RNG stream
        torch.manual_seed(seed)
        for m in module.modules():
            if hasattr(m, "reset_parameters"):  # Conv/Linear: default init; BatchNorm: weight 1, bias 0, stats reset
                m.reset_parameters()


# --------------------------------------------------------------------------- similarity
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5, data_range: float = 1.0) -> float:
    """Single-scale SSIM (Wang et al. 2004) with a Gaussian window."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = ndimage.gaussian_filter(a, sigma), ndimage.gaussian_filter(b, sigma)
    saa = ndimage.gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = ndimage.gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = ndimage.gaussian_filter(a * b, sigma) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(s.mean())


# --------------------------------------------------------------------------- data
def _val_items(n_max: int | None, seed: int = 0):
    from mritrust.data.cache import ImageCache

    split = pd.read_csv(manifests_dir() / "splits" / "F-P_seed0.csv")
    va = split[split.split == "val"].sort_values("uid")
    if n_max and len(va) > n_max:
        va = va.sample(n_max, random_state=seed).sort_values("uid")
    return va.reset_index(drop=True), ImageCache()


def _load(run: str, device: str):
    ck = torch.load(runs_dir() / run / ("best.pt" if not run.startswith("_sanity") else "model.pt"),
                    map_location="cpu", weights_only=True)
    m = build_model(ck["model_name"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def _inputs(cache, uids, size):
    from PIL import Image

    from mritrust.models.data import eval_transform, to_tensor_3ch

    tf = eval_transform(size)
    for u in uids:
        x = tf(to_tensor_3ch(cache.image(u))).unsqueeze(0)
        mask = np.asarray(Image.fromarray(cache.mask(u) * 255).resize((size, size), Image.Resampling.NEAREST)) > 0
        yield u, x, mask


# --------------------------------------------------------------------------- test 1
def parameter_randomisation(run: str, n_max: int | None, device: str = "cpu") -> pd.DataFrame:
    model, ck = _load(run, device)
    name, size = ck["model_name"], ck.get("input_size", 224)
    va, cache = _val_items(n_max)
    names = [s for s, _ in stages(model, name)]
    variants: list[tuple[str, str, nn.Module]] = []
    for k in range(1, len(names) + 1):  # cascading: stages[0..k-1] randomised
        m = copy.deepcopy(model)
        for j, (sname, mod) in enumerate(stages(m, name)[:k]):
            reinit_(mod, seed=1000 + j)
        variants.append(("cascading", f"up to {names[k - 1]}", m.eval()))
    for j, sname in enumerate(names):  # independent: only stage j randomised
        m = copy.deepcopy(model)
        reinit_(stages(m, name)[j][1], seed=1000 + j)
        variants.append(("independent", sname, m.eval()))
    base_cam = GradCAM(model, gradcam_target_layer(model, name))
    cams = [(kind, st, GradCAM(m, gradcam_target_layer(m, name))) for kind, st, m in variants]
    rows = []
    for u, x, mask in _inputs(cache, va.uid, size):
        x = x.to(device)
        c0, p0 = base_cam(x)
        cls = int(p0.argmax())
        rows.append({"run": run, "uid": u, "kind": "trained", "stage": "none", "spearman": 1.0, "ssim": 1.0,
                     **mask_agreement(c0, mask)})
        for kind, st, cf in cams:
            c, _ = cf(x, class_idx=cls)
            rows.append({"run": run, "uid": u, "kind": kind, "stage": st, "spearman": spearman(c0, c), "ssim": ssim(c0, c),
                         **mask_agreement(c, mask)})
    for _, _, cf in cams:
        cf.remove()
    base_cam.remove()
    df = pd.DataFrame(rows)
    df["stage_order"] = df.stage.map({s: i for i, s in enumerate(["none"] + [v[1] for v in variants if v[0] == "cascading"] + names)})
    return df


# --------------------------------------------------------------------------- test 2
def train_random_labels(device: str | None = None, max_epochs: int = 40, target_acc: float = 0.95, seed: int = 0) -> Path:
    """Fine-tune ResNet-18 on F-P seed-0 training images with permuted labels until memorised."""
    from mritrust.config import FIGSHARE_CLASSES, load_config
    from mritrust.data.cache import ImageCache
    from mritrust.models.data import CachedImages, eval_transform, frame_for
    from mritrust.models.train import pick_device, predict_probs, seed_everything

    out = runs_dir() / RANDOM_LABEL_RUN
    if (out / "metrics.json").exists():
        print(f"[skip] {out} already complete")
        return out
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    size, tc = cfg["image"]["input_size"], cfg["train"]
    dev = pick_device(device)
    gen = seed_everything(seed)
    split = pd.read_csv(manifests_dir() / "splits" / "F-P_seed0.csv")
    tr = frame_for(split, FIGSHARE_CLASSES, "train")
    va = frame_for(split, FIGSHARE_CLASSES, "val")
    rng = np.random.default_rng(seed)
    y_rand = rng.permutation(tr.y.to_numpy().astype(int))  # same class proportions, labels decoupled from images
    cache = ImageCache()
    model = build_model("resnet18_ft", len(FIGSHARE_CLASSES)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=0.0)
    crit = nn.CrossEntropyLoss()
    ds = CachedImages(tr.uid, y_rand, cache, eval_transform(size))  # no augmentation: memorisation is the point
    loader = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, generator=gen)
    hist = []
    for ep in range(max_epochs):
        t0 = time.time()
        model.train()
        for x, y, _ in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt.step()
        tr_acc = float((predict_probs(model, ds, dev).argmax(1) == y_rand).mean())
        vds = CachedImages(va.uid, va.y.astype(int), cache, eval_transform(size))
        va_acc = float((predict_probs(model, vds, dev).argmax(1) == va.y.to_numpy().astype(int)).mean())
        hist.append({"epoch": ep, "train_acc_random_labels": tr_acc, "val_acc_true_labels": va_acc, "seconds": round(time.time() - t0, 1)})
        print(f"random-label ep{ep:02d} train_acc(random)={tr_acc:.3f} val_acc(true)={va_acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if tr_acc >= target_acc:
            break
    torch.save({"model": model.state_dict(), "model_name": "resnet18_ft", "classes": FIGSHARE_CLASSES, "protocol": "F-P",
                "seed": seed, "epoch": ep, "input_size": size}, out / "model.pt")
    meta = {"description": "ResNet-18 fine-tuned on F-P seed-0 training images with permuted labels (Adebayo et al. data randomisation test)",
            "device": str(dev), "torch": torch.__version__, "python": platform.python_version(), "max_epochs": max_epochs,
            "target_train_acc": target_acc, "reached": hist[-1]["train_acc_random_labels"] >= target_acc,
            "lr": tc["lr"], "augmentation": "none", "history": hist, "train_n": len(tr), "val_n": len(va)}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    return out


def data_randomisation(n_max: int | None, device: str = "cpu") -> pd.DataFrame:
    real, ck = _load(PRIMARY_RUN, device)
    rand, _ = _load(RANDOM_LABEL_RUN, device)
    size = ck.get("input_size", 224)
    va, cache = _val_items(n_max)
    cr = GradCAM(real, gradcam_target_layer(real, "resnet18_ft"))
    cn = GradCAM(rand, gradcam_target_layer(rand, "resnet18_ft"))
    prior = centre_prior(size)
    rows = []
    for u, x, mask in _inputs(cache, va.uid, size):
        x = x.to(device)
        c_real, p_real = cr(x)
        c_rand_own, p_rand = cn(x)                       # random-label model, its own predicted class
        c_rand_same, _ = cn(x, class_idx=int(p_real.argmax()))  # same target class as the real model
        r = {"uid": u, "real_pred": int(p_real.argmax()), "rand_pred": int(p_rand.argmax()),
             "spearman_own": spearman(c_real, c_rand_own), "ssim_own": ssim(c_real, c_rand_own),
             "spearman_same_class": spearman(c_real, c_rand_same), "ssim_same_class": ssim(c_real, c_rand_same)}
        for tag, c in (("real", c_real), ("random_labels", c_rand_own), ("centre_prior", prior)):
            r.update({f"{tag}_{k}": v for k, v in mask_agreement(c, mask).items()})
        rows.append(r)
    cr.remove()
    cn.remove()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- reporting
def _summ(s: pd.Series) -> dict:
    s = s.dropna()
    return {"n": int(len(s)), "mean": round(float(s.mean()), 4) if len(s) else None,
            "median": round(float(s.median()), 4) if len(s) else None}


def summarise_param(df: pd.DataFrame) -> list[dict]:
    out = []
    for (run, kind, stage), d in df.groupby(["run", "kind", "stage"], sort=False):
        out.append({"run": run, "kind": kind, "stage": stage, "n_images": int(len(d)),
                    "spearman": _summ(d.spearman), "ssim": _summ(d.ssim),
                    "undefined_spearman": int(d.spearman.isna().sum()),
                    "energy_in_mask_mean": round(float(d.energy_in_mask.mean()), 4),
                    "pointing_game": round(float(d.pointing_game.mean()), 4)})
    return out


def _figure(param: pd.DataFrame, out: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = list(dict.fromkeys(param.run))
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.4), squeeze=False)
    for ax, run in zip(axes[0], runs):
        d = param[(param.run == run) & (param.kind.isin(["trained", "cascading"]))]
        g = d.groupby("stage", sort=False)[["spearman", "ssim"]].median()
        x = np.arange(len(g))
        ax.plot(x, g.spearman, "o-", label="Spearman")
        ax.plot(x, g.ssim, "s--", label="SSIM")
        ax.set_xticks(x, ["trained"] + [s.replace("up to ", "") for s in g.index[1:]], rotation=60, fontsize=6)
        ax.set_ylim(-0.2, 1.05)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(run.replace("F-P__", "").replace("__s0", ""), fontsize=8)
    axes[0][0].set_ylabel("similarity to trained-model Grad-CAM\n(median over val images)", fontsize=7)
    axes[0][0].legend(fontsize=6)
    fig.suptitle("Cascading parameter randomisation (classifier head -> input)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "cascading_randomisation.png", dpi=120)
    plt.close(fig)
    return "cascading_randomisation.png"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grad-CAM sanity checks (parameter and label randomisation)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-random-labels")
    t.add_argument("--device")
    t.add_argument("--max-epochs", type=int, default=40)
    r = sub.add_parser("run")
    r.add_argument("--runs", nargs="*", help="default: every F-P seed-0 run with a checkpoint")
    r.add_argument("--max-images", type=int, default=None, help="subsample of the 492 validation images per model")
    r.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.cmd == "train-random-labels":
        train_random_labels(a.device, a.max_epochs)
        return
    out = reports_dir() / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    runs = a.runs or sorted(p.parent.name for p in runs_dir().glob("F-P__*__s0/best.pt"))
    if not runs:
        raise MissingInput(f"No F-P seed-0 checkpoints under {runs_dir()}. Train them first "
                           "(`mritrust train --protocol F-P --model <model> --seed 0`) or pass --runs.")
    param = pd.concat([parameter_randomisation(rn, a.max_images, a.device) for rn in runs], ignore_index=True)
    param.drop(columns=["stage_order"]).to_csv(out / "parameter_randomisation_per_image.csv.gz", index=False)
    summary = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "images": "F-P seed-0 validation split (not the test split)",
               "torch": torch.__version__, "device": a.device, "parameter_randomisation": summarise_param(param), "figures": [_figure(param, out)]}
    if (runs_dir() / RANDOM_LABEL_RUN / "model.pt").exists():
        dr = data_randomisation(a.max_images, a.device)
        dr.to_csv(out / "data_randomisation_per_image.csv", index=False)
        tm = json.loads((runs_dir() / RANDOM_LABEL_RUN / "metrics.json").read_text())
        summary["data_randomisation"] = {
            "random_label_model": {k: tm[k] for k in ("device", "reached", "target_train_acc", "train_n", "val_n")}
            | {"epochs": len(tm["history"]), "final": tm["history"][-1]},
            "n_images": int(len(dr)),
            "spearman_real_vs_random_own_class": _summ(dr.spearman_own), "ssim_real_vs_random_own_class": _summ(dr.ssim_own),
            "spearman_real_vs_random_same_class": _summ(dr.spearman_same_class), "ssim_real_vs_random_same_class": _summ(dr.ssim_same_class),
            "mask_agreement": {tag: {"energy_in_mask_mean": round(float(dr[f"{tag}_energy_in_mask"].mean()), 4),
                                     "enrichment_median": round(float(dr[f"{tag}_enrichment"].median()), 2),
                                     "pointing_game": round(float(dr[f"{tag}_pointing_game"].mean()), 4),
                                     "iou_at_0.5_mean": round(float(dr[f"{tag}_iou_at_0.5"].mean()), 4)}
                               for tag in ("real", "random_labels", "centre_prior")},
        }
    else:
        summary["data_randomisation"] = "not run: train the random-label model first (mritrust sanity train-random-labels)"
    (out / "sanity_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:4000])


if __name__ == "__main__":
    main()

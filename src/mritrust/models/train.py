"""Training + evaluation of one (protocol, model, seed) run.

Design notes (the "why"):
* Model selection uses ONLY the validation split (early stopping on val macro-F1).
  The test split is evaluated exactly once, after training, with the selected checkpoint.
* ``last.pt`` (model + optimiser + scheduler + RNG state) is written every epoch so
  an interrupted Colab session can resume; it is deleted when the run completes.
* Class weights are inverse class frequency *computed on the training split only*.
* The seed controls both the split file and the initialisation/augmentation RNG.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from mritrust.config import FIGSHARE_CLASSES, KAGGLE_CLASSES, load_config, manifests_dir, runs_dir
from mritrust.data.cache import ImageCache
from mritrust.data.split import verify_split_file
from mritrust.evaluation.metrics import cluster_bootstrap, curves, point_metrics
from mritrust.models.architectures import build_model
from mritrust.models.data import CachedImages, eval_transform, frame_for, train_transform


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def environment() -> dict:
    """Software/hardware provenance recorded with every new run."""
    import platform
    import subprocess

    import sklearn
    import torchvision

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                                cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__, "git_commit": commit}


def classes_for(protocol: str) -> list[str]:
    return KAGGLE_CLASSES if protocol.startswith("K") else FIGSHARE_CLASSES


@torch.inference_mode()
def predict_probs(model: nn.Module, ds, device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in DataLoader(ds, batch_size=batch_size, shuffle=False):
        out.append(torch.softmax(model(x.to(device)), 1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def cluster_ids(uids: pd.Series, protocol: str) -> np.ndarray:
    """Cluster unit for bootstrap CIs: patient for Figshare, leak group for Kaggle."""
    a = pd.read_csv(manifests_dir() / "audit_images.csv", usecols=["uid", "linked_pid", "leak_group"], dtype={"linked_pid": str}).set_index("uid")
    if protocol.startswith("F") and protocol != "F-X":
        return a.loc[uids, "linked_pid"].to_numpy()
    return a.loc[uids, "leak_group"].astype(str).to_numpy()


def evaluate_split(model, frame: pd.DataFrame, classes, cache, device, protocol: str, input_size: int) -> tuple[dict, pd.DataFrame]:
    ds = CachedImages(frame.uid, frame.y.astype(int), cache, eval_transform(input_size))
    probs = predict_probs(model, ds, device)
    y = frame.y.to_numpy().astype(int)
    m = point_metrics(y, probs, classes)
    m["ci95"] = cluster_bootstrap(y, probs, cluster_ids(frame.uid, protocol))
    m["curves"] = curves(y, probs, classes)
    pred = frame[["uid", "label"]].copy()
    for i, c in enumerate(classes):
        pred[f"p_{c}"] = probs[:, i]
    pred["pred"] = [classes[k] for k in probs.argmax(1)]
    pred["confidence"] = probs.max(1)
    return m, pred


def train_run(protocol: str, model_name: str, seed: int, epochs: int | None = None, device: str | None = None,
              keep_checkpoint: bool | None = None, max_train: int | None = None) -> Path:
    cfg = load_config()
    tc, size = cfg["train"], cfg["image"]["input_size"]
    epochs = epochs or tc["epochs"]
    run_dir = runs_dir() / f"{protocol}__{model_name}__s{seed}"
    if (run_dir / "metrics.json").exists():
        print(f"[skip] {run_dir.name} already complete")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    gen = seed_everything(seed)
    classes = classes_for(protocol)
    split_path = manifests_dir() / "splits" / f"{protocol}_seed{seed}.csv"
    split_sha256 = verify_split_file(split_path)  # refuses a split that differs from the committed checksums
    split = pd.read_csv(split_path)
    tr, va, te = (frame_for(split, classes, s) for s in ("train", "val", "test"))
    if max_train:  # smoke tests only
        tr = tr.sample(min(max_train, len(tr)), random_state=seed)
        va = va.sample(min(max_train // 2, len(va)), random_state=seed)
        te = te.sample(min(max_train // 2, len(te)), random_state=seed)
    cache = ImageCache()

    model = build_model(model_name, len(classes)).to(dev)
    counts = np.bincount(tr.y.astype(int), minlength=len(classes)).astype(float)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1)) if tc["class_weighting"] == "inverse_frequency" else np.ones(len(classes))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=dev), label_smoothing=tc["label_smoothing"])
    params = [p for p in model.parameters() if p.requires_grad]
    lr = tc["head_lr"] if model_name in ("resnet18_frozen", "smallcnn") else tc["lr"]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_ds = CachedImages(tr.uid, tr.y.astype(int), cache, train_transform(size))
    val_ds = CachedImages(va.uid, va.y.astype(int), cache, eval_transform(size))
    loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, generator=gen, num_workers=tc["num_workers"], drop_last=False)

    start, best_f1, best_epoch, history, bad = 0, -1.0, -1, [], 0
    last = run_dir / "last.pt"
    if last.exists():  # resume
        # last.pt holds NumPy/Python RNG state, which needs full unpickling. It is only ever written by
        # this function on this machine; `mritrust import-runs` refuses to import last.pt files.
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best_f1, best_epoch, history, bad = ck["epoch"] + 1, ck["best_f1"], ck["best_epoch"], ck["history"], ck["bad"]
        torch.set_rng_state(ck["torch_rng"])
        gen.set_state(ck["gen_rng"])
        np.random.set_state(ck["np_rng"])
        random.setstate(ck["py_rng"])
        print(f"[resume] {run_dir.name} from epoch {start}")

    from sklearn.metrics import f1_score

    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        vp = predict_probs(model, val_ds, dev)
        vy = va.y.to_numpy().astype(int)
        vf1 = f1_score(vy, vp.argmax(1), average="macro")
        vacc = float((vp.argmax(1) == vy).mean())
        vloss = float(-np.log(np.clip(vp[np.arange(len(vy)), vy], 1e-7, 1)).mean())
        history.append({"epoch": epoch, "train_loss": tot / n, "val_loss": vloss, "val_acc": vacc, "val_macro_f1": vf1,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)})
        print(f"{run_dir.name} ep{epoch:02d} loss={tot / n:.4f} val_loss={vloss:.4f} val_acc={vacc:.4f} val_f1={vf1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vf1 > best_f1:
            best_f1, best_epoch, bad = vf1, epoch, 0
            torch.save({"model": model.state_dict(), "model_name": model_name, "classes": classes, "protocol": protocol,
                        "seed": seed, "epoch": epoch, "val_macro_f1": vf1, "input_size": size}, run_dir / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "best_f1": best_f1, "best_epoch": best_epoch, "history": history, "bad": bad,
                    "torch_rng": torch.get_rng_state(), "gen_rng": gen.get_state(), "np_rng": np.random.get_state(),
                    "py_rng": random.getstate()}, last)
        if bad >= tc["patience"]:
            print(f"early stop at epoch {epoch} (best {best_epoch})")
            break

    # ---- final evaluation with the val-selected checkpoint ----
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    results = {"protocol": protocol, "model": model_name, "seed": seed, "device": str(dev), "best_epoch": best_epoch,
               "epochs_run": len(history), "train_n": len(tr), "val_n": len(va), "test_n": len(te),
               "class_weights": dict(zip(classes, map(float, weights))), "smoke_test": bool(max_train),
               "split_file": split_path.name, "split_sha256": split_sha256, "environment": environment()}
    results["val"], vpred = evaluate_split(model, va, classes, cache, dev, protocol, size)
    results["test"], tpred = evaluate_split(model, te, classes, cache, dev, protocol, size)
    vpred.to_csv(run_dir / "predictions_val.csv", index=False)
    tpred.to_csv(run_dir / "predictions_test.csv", index=False)
    if protocol == "F-P":  # cross-source evaluation, never used for selection
        fx = frame_for(pd.read_csv(manifests_dir() / "splits" / "F-X_seed0.csv"), classes, "test")
        results["external_F-X"], xpred = evaluate_split(model, fx, classes, cache, dev, "F-X", size)
        xpred.to_csv(run_dir / "predictions_F-X.csv", index=False)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps({"train": tc, "image": cfg["image"], "epochs": epochs, "lr": lr}, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    last.unlink(missing_ok=True)
    if keep_checkpoint is None:
        keep_checkpoint = seed == 0
    if not keep_checkpoint:
        (run_dir / "best.pt").unlink(missing_ok=True)
    t = results["test"]
    print(f"[done] {run_dir.name}: test acc={t['accuracy']:.4f} macroF1={t['macro_f1']:.4f}")
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one or more MRITrust runs")
    ap.add_argument("--protocol", nargs="+", required=True)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--seed", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--max-train", type=int, help="subsample for smoke tests")
    ap.add_argument("--keep-checkpoint", action="store_true", default=None)
    a = ap.parse_args(argv)
    for p in a.protocol:
        for m in a.model:
            for s in a.seed:
                train_run(p, m, s, a.epochs, a.device, a.keep_checkpoint, a.max_train)


if __name__ == "__main__":
    main()

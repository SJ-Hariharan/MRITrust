"""Collect per-epoch training histories (runs/*/history.csv) into one committed JSON file
(`mritrust curves` -> reports/training/training_curves.json) so the dashboard can draw real
training and validation curves without access to the git-ignored run directories."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from mritrust.config import reports_dir, runs_dir


def collect() -> dict:
    runs = {}
    for d in sorted(runs_dir().glob("*__*__s*")):
        h, m = d / "history.csv", d / "metrics.json"
        if not (h.exists() and m.exists()):
            continue
        meta = json.loads(m.read_text())
        if meta.get("smoke_test"):
            continue
        df = pd.read_csv(h)
        runs[d.name] = {"protocol": meta["protocol"], "model": meta["model"], "seed": meta["seed"],
                        "device": meta.get("device"), "best_epoch": meta.get("best_epoch"),
                        "history": {c: [round(float(v), 5) for v in df[c]] for c in
                                    ("epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1", "lr") if c in df}}
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "runs/*/history.csv written by mritrust.models.train (one row per epoch)",
            "note": "val_loss is the unweighted cross-entropy on the validation split; train_loss is the class-weighted "
                    "training loss with augmentation, so the two are not on the same scale.",
            "runs": runs}


def main(argv=None):
    out = reports_dir() / "training"
    out.mkdir(parents=True, exist_ok=True)
    data = collect()
    (out / "training_curves.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"[curves] {len(data['runs'])} runs -> {out / 'training_curves.json'}")


if __name__ == "__main__":
    main()

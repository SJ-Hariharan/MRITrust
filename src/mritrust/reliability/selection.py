"""Final-model selection for the app, using VALIDATION data only.

Pre-declared rule (written before this step was run; it reads no test metric):

1. Candidates: every architecture trained under the primary protocol F-P (patient-grouped), 3 seeds each.
2. Primary criterion: mean validation macro-F1 over the seeds.
3. Architectures whose mean is within ``TIE_MARGIN`` of the best are treated as tied; among tied ones
   prefer the lower mean validation ECE, then the smaller parameter count.
4. Reported alongside (not used to rank unless tied): SD of val macro-F1 across seeds (stability),
   balanced accuracy (= macro recall), the worst per-class recall, parameter count and CPU latency.
5. The deployed checkpoint is the selected architecture's seed with the highest validation macro-F1
   among seeds whose checkpoint was retained (``train.py`` keeps seed 0 only, a policy fixed before
   any result was seen).

Caveat recorded in the output: validation macro-F1 is also the early-stopping criterion, so it is
optimistically biased for every candidate alike; validation sets have 492 slices from ~35 patients.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from mritrust.config import FIGSHARE_CLASSES, reports_dir, runs_dir
from mritrust.models.architectures import MODEL_NAMES, build_model

PROTOCOL = "F-P"
TIE_MARGIN = 0.01


def cpu_latency_ms(model_name: str, n: int = 15, size: int = 224) -> float:
    torch.manual_seed(0)
    m = build_model(model_name, len(FIGSHARE_CLASSES), pretrained=False).eval()
    x = torch.randn(1, 3, size, size)
    with torch.inference_mode():
        for _ in range(3):
            m(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def n_params(model_name: str) -> int:
    return int(sum(p.numel() for p in build_model(model_name, len(FIGSHARE_CLASSES), pretrained=False).parameters()))


def collect(runs: Path | None = None) -> list[dict]:
    runs = runs or runs_dir()
    rows = []
    for d in sorted(runs.glob(f"{PROTOCOL}__*__s*")):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        if m.get("smoke_test"):
            continue
        v = m["val"]
        rows.append({"run": d.name, "model": m["model"], "seed": m["seed"], "val_macro_f1": v["macro_f1"],
                     "val_balanced_accuracy": v["macro_recall"], "val_ece": v["ece"], "val_brier": v["brier"],
                     "val_min_class_recall": min(c["recall"] for c in v["per_class"].values()),
                     "checkpoint_retained": (d / "best.pt").exists(), "best_epoch": m["best_epoch"]})
    return rows


def select(rows: list[dict], latency: dict[str, float] | None = None, params: dict[str, int] | None = None) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    table = []
    for name in [n for n in MODEL_NAMES if n in by]:
        rs = by[name]
        f1 = np.array([r["val_macro_f1"] for r in rs])
        table.append({"model": name, "n_seeds": len(rs), "val_macro_f1_mean": float(f1.mean()),
                      "val_macro_f1_sd": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
                      "val_balanced_accuracy_mean": float(np.mean([r["val_balanced_accuracy"] for r in rs])),
                      "val_min_class_recall_mean": float(np.mean([r["val_min_class_recall"] for r in rs])),
                      "val_ece_mean": float(np.mean([r["val_ece"] for r in rs])),
                      "params": (params or {}).get(name), "cpu_latency_ms": (latency or {}).get(name)})
    if not table:
        raise ValueError("no completed F-P runs to select from")
    best = max(t["val_macro_f1_mean"] for t in table)
    tied = [t for t in table if t["val_macro_f1_mean"] >= best - TIE_MARGIN]
    tied.sort(key=lambda t: (t["val_ece_mean"], t["params"] or 0))
    chosen = tied[0]["model"]
    cands = [r for r in by[chosen] if r["checkpoint_retained"]]
    if not cands:
        raise ValueError(f"selected architecture {chosen} has no retained checkpoint")
    run = max(cands, key=lambda r: r["val_macro_f1"])
    return {"protocol": PROTOCOL, "rule": __doc__.split("Pre-declared rule")[1].split("):", 1)[1].split("Caveat")[0].strip(),
            "tie_margin": TIE_MARGIN, "table": table, "tied": [t["model"] for t in tied], "selected_model": chosen,
            "selected_run": run["run"], "selected_run_val_macro_f1": run["val_macro_f1"], "runs": rows,
            "caveat": ("Validation macro-F1 is also the early-stopping criterion, so it is optimistically biased for every "
                       "candidate alike. Validation sets are small (492 slices, ~35 patients per seed). This code reads no "
                       "test metric, but the rule was written (2026-12-01) after the test results of all candidates had been "
                       "published in v0.1, and it selects the architecture that also has the best mean test score. The "
                       "decision to replace the original app model (ResNet-18, fixed before any test result) can therefore "
                       "not be shown to be blind to the test set: treat the deployed model's test numbers as internal "
                       "estimates that informed a deployment choice, not as a pristine held-out result.")}


def write_report(sel: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_selection.json").write_text(json.dumps(sel, indent=2))
    lines = ["# Model selection (generated by `mritrust select`)", "",
             "Selection uses validation data only; no test metric is read. Rule:", "", sel["rule"], "",
             "| model | seeds | val macro-F1 mean ± SD | val balanced acc. | worst-class recall | val ECE | params | CPU latency (ms, batch 1) |",
             "|---|---|---|---|---|---|---|---|"]
    for t in sel["table"]:
        lat = f"{t['cpu_latency_ms']:.1f}" if t["cpu_latency_ms"] else "n/a"
        prm = f"{t['params'] / 1e6:.2f} M" if t["params"] else "n/a"
        lines.append(f"| {t['model']} | {t['n_seeds']} | {t['val_macro_f1_mean']:.3f} ± {t['val_macro_f1_sd']:.3f} | "
                     f"{t['val_balanced_accuracy_mean']:.3f} | {t['val_min_class_recall_mean']:.3f} | {t['val_ece_mean']:.3f} | {prm} | {lat} |")
    lines += ["", f"Within {sel['tie_margin']} of the best mean: {', '.join(sel['tied'])}.",
              f"**Selected architecture: {sel['selected_model']}**; deployed checkpoint: `{sel['selected_run']}` "
              f"(val macro-F1 {sel['selected_run_val_macro_f1']:.3f}).", "", f"Caveat: {sel['caveat']}", "",
              "Latency is measured on the machine that ran `mritrust select` (CPU, PyTorch eager, median of 15 runs) "
              "and is indicative only."]
    (out / "MODEL_SELECTION.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> dict:
    rows = collect()
    names = sorted({r["model"] for r in rows})
    sel = select(rows, {n: cpu_latency_ms(n) for n in names}, {n: n_params(n) for n in names})
    write_report(sel, reports_dir() / "selection")
    print(f"selected {sel['selected_model']} -> {sel['selected_run']}")
    return sel


if __name__ == "__main__":
    main()

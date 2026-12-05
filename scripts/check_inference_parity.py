"""Parity check: the app's single-image prediction path versus the saved evaluation outputs.

Runs ``Predictor.predict`` (ordinary path: one forward pass, no Grad-CAM) on every slice of the
deployed run's F-P test split, decoded from the PNG files exactly as an upload would be, and compares:

* raw softmax probabilities with ``runs/<run>/predictions_test.csv`` (written once by ``train.py``),
* calibrated confidence and Mahalanobis OOD score with ``runs/<run>/reliability_scores.npz``
  (written by ``mritrust reliability`` from the training image cache, batch size 64),
* the deployed decision (combined confidence + OOD rule) recomputed from those saved scores.

Needs the local, checksum-matched checkpoint and reliability statistics plus the prepared Figshare PNGs
(not distributed). CPU only. Usage:

    python scripts/check_inference_parity.py [--limit N] [--json OUT]

Tolerances (float32 network evaluated with different batch sizes and kernels; the saved probabilities
are float32): raw probabilities 2e-3 absolute (the same bound as tests/test_api.py), calibrated
confidence 2e-3 absolute, OOD score 1e-3 relative. Decisions must agree exactly unless a saved score lies
within the tolerance of its threshold; such borderline slices are listed, never silently accepted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from mritrust.config import data_dir, load_manifest, manifests_dir, runs_dir
from mritrust.models.data import frame_for
from mritrust.models.predict import Predictor

TOL_P, TOL_CONF, TOL_OOD_REL = 2e-3, 2e-3, 1e-3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=None, help="only the first N test slices (default: all)")
    ap.add_argument("--json", help="write the summary here")
    a = ap.parse_args(argv)
    man = load_manifest()
    run, classes = man["run"], man["classes"]
    tau, thr = man["abstention"]["threshold"], man["ood"]["threshold"]
    p = Predictor(device="cpu")
    if not p.reliability_state["available"]:
        sys.exit(f"reliability unavailable: {p.reliability_state['reason']}")
    te = frame_for(pd.read_csv(manifests_dir() / "splits" / f"{man['protocol']}_seed{man['seed']}.csv"), classes, "test").reset_index(drop=True)
    z = np.load(runs_dir() / run / "reliability_scores.npz")
    te["conf_saved"], te["ood_saved"] = 1.0 - z["test__msp"].astype(np.float64), z["test__mahalanobis"]
    saved = pd.read_csv(runs_dir() / run / "predictions_test.csv").set_index("uid")
    paths = pd.read_csv(manifests_dir() / "images.csv", usecols=["uid", "path"]).set_index("uid").path
    if a.limit:
        te = te.head(a.limit)
    rows, t0 = [], time.perf_counter()
    for r in te.itertuples():
        with Image.open(data_dir() / paths[r.uid]) as im:
            im.load()
            pr = p.predict(im)
        assert pr.explanation is None
        sp = saved.loc[r.uid, [f"p_{c}" for c in classes]].to_numpy(float)
        dec_saved = ("outside_operating_conditions" if r.ood_saved >= thr else
                     "abstain_low_confidence" if r.conf_saved < tau else "class_reported")
        rows.append({"uid": r.uid, "dp": float(np.abs(pr.raw_probs - sp).max()), "dconf": abs(pr.confidence - r.conf_saved),
                     "dood_rel": abs(pr.ood_score - r.ood_saved) / abs(r.ood_saved), "dec_app": pr.decision["status"],
                     "dec_saved": dec_saved, "top_app": pr.top_class, "top_saved": saved.loc[r.uid, "pred"],
                     "border": bool(abs(r.conf_saved - tau) <= TOL_CONF or abs(r.ood_saved - thr) / thr <= TOL_OOD_REL)})
    d = pd.DataFrame(rows)
    mism = d[(d.dec_app != d.dec_saved) | (d.top_app != d.top_saved)]
    out = {"run": run, "n": int(len(d)), "seconds": round(time.perf_counter() - t0, 1),
           "max_abs_raw_prob_diff": float(d.dp.max()), "max_abs_conf_diff": float(d.dconf.max()),
           "max_rel_ood_diff": float(d.dood_rel.max()), "tolerances": {"raw_prob": TOL_P, "conf": TOL_CONF, "ood_rel": TOL_OOD_REL},
           "decision_counts_app": d.dec_app.value_counts().to_dict(), "decision_counts_saved": d.dec_saved.value_counts().to_dict(),
           "n_borderline": int(d.border.sum()), "mismatches": int(len(mism)),
           "unexplained_mismatches": int((~mism.border).sum()) if len(mism) else 0}
    ok = (out["max_abs_raw_prob_diff"] <= TOL_P and out["max_abs_conf_diff"] <= TOL_CONF
          and out["max_rel_ood_diff"] <= TOL_OOD_REL and out["unexplained_mismatches"] == 0)
    out["pass"] = bool(ok)
    print(json.dumps(out, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

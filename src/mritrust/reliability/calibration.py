"""Post-hoc calibration and selective prediction (abstention).

Temperature scaling (Guo et al., ICML 2017): divide the logits by one scalar T > 0,
fitted by minimising negative log-likelihood on the *validation* split. It changes
confidence but never the predicted class, so accuracy and macro-F1 are unchanged.

ECE is computed by ``mritrust.evaluation.metrics.expected_calibration_error``
(top-label, 15 equal-width bins on (0, 1]), the same estimator used everywhere else
in this repository. Equal-width ECE is biased with few samples per bin, so we also
report NLL and Brier score, which need no binning.

Selective prediction (Geifman & El-Yaniv, NeurIPS 2017): the app withholds a class
name when the calibrated top-class probability is below a threshold tau. tau is
chosen on validation data only, before the test split is looked at, by a fixed
rule (``choose_threshold``).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from mritrust.evaluation.metrics import brier, expected_calibration_error


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    lp = log_softmax(logits / temperature, axis=1)
    return float(-lp[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """Scalar T minimising validation NLL (bounded 1-D search on log T; NLL is convex in 1/T)."""
    if len(y) == 0:
        raise ValueError("cannot fit a temperature on an empty set")
    res = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=tuple(np.log(bounds)), method="bounded",
                          options={"xatol": 1e-5})
    return float(np.exp(res.x))


def calibrated_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / temperature, axis=1)


def calibration_summary(logits: np.ndarray, y: np.ndarray, temperature: float) -> dict:
    """Calibration metrics before (T=1) and after temperature scaling."""
    out = {}
    for name, t in (("uncalibrated", 1.0), ("temperature_scaled", temperature)):
        p = calibrated_probs(logits, t)
        ece, rel = expected_calibration_error(p, y)
        out[name] = {"temperature": t, "nll": nll(logits, y, t), "brier": brier(p, y), "ece": ece,
                     "accuracy": float((p.argmax(1) == y).mean()), "mean_confidence": float(p.max(1).mean()),
                     "reliability": rel}
    return out


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> dict:
    """Risk-coverage curve when abstaining on the least confident inputs first.

    Returns arrays sorted by decreasing confidence: coverage, selective risk (error rate among
    accepted inputs) and the threshold at each point, plus AURC (area under the curve).
    """
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(float)
    n = len(c)
    k = np.arange(1, n + 1)
    risk = np.cumsum(1 - ok) / k
    return {"coverage": (k / n), "risk": risk, "threshold": c, "aurc": float(risk.mean()) if n else float("nan")}


def choose_threshold(conf: np.ndarray, correct: np.ndarray, target_risk: float = 0.01, min_coverage: float = 0.80,
                     floor: float = 0.5) -> dict:
    """Pre-declared rule for the abstention threshold (validation data only).

    tau = the lowest confidence threshold whose accepted set has selective risk <= ``target_risk``,
    provided coverage stays >= ``min_coverage``; otherwise the threshold at ``min_coverage``.
    tau is never below ``floor`` (a top-class probability under 0.5 is never presented as a call).
    """
    # evaluate every distinct threshold on the set it actually accepts (conf >= t), so tied confidences
    # are accepted or withheld together and the realised risk is the one reported
    ts = np.unique(conf)[::-1]
    cov = np.array([(conf >= t).mean() for t in ts])
    risk = np.array([1 - correct[conf >= t].mean() for t in ts])
    ok = (risk <= target_risk) & (cov >= min_coverage)
    if ok.any():
        i = int(np.flatnonzero(ok)[-1])  # lowest qualifying threshold = largest coverage
        rule = f"lowest threshold with validation selective risk <= {target_risk}"
    else:
        i = min(int(np.searchsorted(cov, min_coverage)), len(ts) - 1)
        rule = f"target risk {target_risk} not reachable at coverage >= {min_coverage}; threshold at that coverage"
    tau = max(float(ts[i]), floor)
    return {"threshold": tau, "rule": rule, "target_risk": target_risk, "min_coverage": min_coverage, "floor": floor,
            "val_coverage": float((conf >= tau).mean()),
            "val_selective_risk": float(1 - correct[conf >= tau].mean()) if (conf >= tau).any() else float("nan")}


def selective_metrics(conf: np.ndarray, correct: np.ndarray, tau: float) -> dict:
    acc = conf >= tau
    return {"threshold": tau, "n": int(len(conf)), "coverage": float(acc.mean()), "n_abstained": int((~acc).sum()),
            "selective_accuracy": float(correct[acc].mean()) if acc.any() else float("nan"),
            "accuracy_on_abstained": float(correct[~acc].mean()) if (~acc).any() else float("nan"),
            "full_coverage_accuracy": float(correct.mean())}

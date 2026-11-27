"""Classification metrics, calibration and cluster-bootstrap confidence intervals.

Why a *cluster* bootstrap: slices from the same patient (or copies in the same
duplicate group) are strongly correlated. Resampling individual images treats
them as independent and produces confidence intervals that are too narrow.
We resample whole clusters (patients / duplicate groups) instead.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict]]:
    """Top-label ECE with equal-width confidence bins; also returns the reliability table."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            ece += m.mean() * abs(acc - c)
            table.append({"lo": round(lo, 3), "hi": round(hi, 3), "n": int(m.sum()), "accuracy": float(acc), "confidence": float(c)})
    return float(ece), table


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def point_metrics(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "brier": brier(probs, y),
    }
    out["ece"], out["reliability"] = expected_calibration_error(probs, y)
    present = np.unique(y)
    if len(present) == len(classes):
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
        out["per_class_auc"] = {c: float(roc_auc_score(y == i, probs[:, i])) for i, c in enumerate(classes)}
        out["per_class_ap"] = {c: float(average_precision_score(y == i, probs[:, i])) for i, c in enumerate(classes)}
    return out


def curves(y: np.ndarray, probs: np.ndarray, classes: list[str], max_points: int = 200) -> dict:
    """One-vs-rest ROC and PR curves, thinned to at most ``max_points`` points."""
    res = {}
    for i, c in enumerate(classes):
        if (y == i).sum() == 0 or (y != i).sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y == i, probs[:, i])
        pr, rc, _ = precision_recall_curve(y == i, probs[:, i])
        k1 = np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int)
        k2 = np.linspace(0, len(pr) - 1, min(max_points, len(pr))).astype(int)
        res[c] = {"fpr": fpr[k1].round(4).tolist(), "tpr": tpr[k1].round(4).tolist(),
                  "precision": pr[k2].round(4).tolist(), "recall": rc[k2].round(4).tolist()}
    return res


def cluster_bootstrap(y: np.ndarray, probs: np.ndarray, clusters: np.ndarray, n_boot: int = 1000,
                      seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CIs for accuracy, macro-F1 and macro AUC, resampling clusters with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    pred = probs.argmax(1)
    k = probs.shape[1]
    stats = {"accuracy": [], "macro_f1": [], "roc_auc_ovr_macro": []}
    for _ in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        yy, pp = y[idx], pred[idx]
        stats["accuracy"].append((yy == pp).mean())
        stats["macro_f1"].append(f1_score(yy, pp, labels=list(range(k)), average="macro", zero_division=0))
        if len(np.unique(yy)) == k:
            stats["roc_auc_ovr_macro"].append(roc_auc_score(yy, probs[idx], multi_class="ovr", average="macro"))
    out = {"n_clusters": int(len(uniq)), "n_boot": n_boot}
    for name, v in stats.items():
        if v:
            out[name] = [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]
    return out


def class_wise(y: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    """One-vs-rest sensitivity, specificity, PPV, NPV, ROC-AUC and average precision (PR-AUC) per class."""
    pred = probs.argmax(1)
    out = {}
    for i, c in enumerate(classes):
        pos, hit = y == i, pred == i
        tp, fn = int((pos & hit).sum()), int((pos & ~hit).sum())
        fp, tn = int((~pos & hit).sum()), int((~pos & ~hit).sum())
        r = {"support": int(pos.sum()), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
             "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
             "specificity": tn / (tn + fp) if tn + fp else float("nan"),
             "ppv": tp / (tp + fp) if tp + fp else float("nan"),
             "npv": tn / (tn + fn) if tn + fn else float("nan")}
        if 0 < pos.sum() < len(y):
            r["roc_auc"] = float(roc_auc_score(pos, probs[:, i]))
            r["average_precision"] = float(average_precision_score(pos, probs[:, i]))
        out[c] = r
    return out


def class_wise_with_ci(y: np.ndarray, probs: np.ndarray, clusters: np.ndarray, classes: list[str],
                       n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """``class_wise`` point estimates with cluster-bootstrap percentile CIs."""
    point = class_wise(y, probs, classes)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    keys = ("sensitivity", "specificity", "ppv", "npv", "roc_auc", "average_precision")
    boot = {c: {k: [] for k in keys} for c in classes}
    for _ in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        cw = class_wise(y[idx], probs[idx], classes)
        for c in classes:
            for k in keys:
                v = cw[c].get(k)
                if v is not None and not np.isnan(v):
                    boot[c][k].append(v)
    for c in classes:
        point[c]["ci95"] = {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]
                            for k, v in boot[c].items() if len(v) >= n_boot // 2}
    return point


def aggregate_by_cluster(y: np.ndarray, probs: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patient-level (or exam-level) scores: mean slice probability per cluster.

    Requires one label per cluster (true for Figshare: every patient has exactly one tumour type).
    Returns (cluster ids, labels, mean probabilities).
    """
    uniq, inv = np.unique(clusters, return_inverse=True)
    lab = np.full(len(uniq), -1)
    agg = np.zeros((len(uniq), probs.shape[1]))
    for k in range(len(uniq)):
        m = inv == k
        ys = np.unique(y[m])
        if len(ys) != 1:
            raise ValueError(f"cluster {uniq[k]!r} has {len(ys)} labels; patient-level aggregation needs one")
        lab[k] = ys[0]
        agg[k] = probs[m].mean(0)
    return uniq, lab, agg

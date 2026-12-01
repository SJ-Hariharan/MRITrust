"""Lightweight out-of-distribution (OOD) scores for a trained classifier.

All scores are oriented so that HIGHER means MORE LIKELY OUT-OF-DISTRIBUTION.

* ``msp``      1 - maximum softmax probability (Hendrycks & Gimpel, ICLR 2017).
* ``entropy``  normalised predictive entropy of the softmax.
* ``energy``   -logsumexp(logits) (Liu et al., NeurIPS 2020).
* ``mahalanobis``  minimum class-conditional Mahalanobis distance of the penultimate-layer
               embedding, with a shared (tied) covariance estimated on the TRAINING split
               (Lee et al., NeurIPS 2018, without input pre-processing or layer ensembles).

These are detectors of *difference from the training distribution*, not of "is this an MRI"
or "is there a tumour". Their performance is measured, per OOD set, in reports/reliability/.
A threshold is fixed on the validation split (in-distribution) at a chosen true-positive rate
for in-distribution inputs; it is never tuned on the OOD sets.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from torch import nn

SCORES = ("msp", "entropy", "energy", "mahalanobis")


class FeatureExtractor:
    """Captures the input of the final linear layer (the penultimate embedding) with a forward hook."""

    def __init__(self, model: nn.Module, model_name: str):
        self.model = model
        self.feats: torch.Tensor | None = None
        self._h = final_linear(model, model_name).register_forward_hook(self._hook)

    def _hook(self, _m, inp, _out):
        self.feats = inp[0].detach()

    def remove(self):
        self._h.remove()


def final_linear(model: nn.Module, model_name: str) -> nn.Module:
    if model_name == "smallcnn":
        return model.classifier[-1]
    if model_name == "resnet18_frozen":
        return model.head
    if model_name == "resnet18_ft":
        return model.fc
    if model_name == "efficientnet_b0_ft":
        return model.classifier[-1]
    raise ValueError(model_name)


class MahalanobisModel:
    """Class means + a shared shrinkage (Ledoit-Wolf) precision matrix fitted on training features."""

    def __init__(self, means: np.ndarray, precision: np.ndarray):
        self.means = np.asarray(means, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)

    @classmethod
    def fit(cls, feats: np.ndarray, y: np.ndarray, n_classes: int) -> MahalanobisModel:
        feats = np.asarray(feats, dtype=np.float64)
        means = np.stack([feats[y == k].mean(0) for k in range(n_classes)])
        centred = feats - means[y]
        lw = LedoitWolf(assume_centered=True).fit(centred)
        return cls(means, lw.precision_)

    def score(self, feats: np.ndarray) -> np.ndarray:
        """Minimum squared Mahalanobis distance to any class mean (higher = farther from training data)."""
        feats = np.asarray(feats, dtype=np.float64)
        d = np.empty((len(feats), len(self.means)))
        for k, mu in enumerate(self.means):
            z = feats - mu
            d[:, k] = np.einsum("ij,jk,ik->i", z, self.precision, z)
        return d.min(1)

    def to_npz(self) -> dict:
        return {"means": self.means, "precision": self.precision}  # float64: the OOD threshold is computed at this precision


def logit_scores(logits: np.ndarray, temperature: float = 1.0) -> dict[str, np.ndarray]:
    p = softmax(logits / temperature, axis=1)
    pc = np.clip(p, 1e-12, 1)
    return {"msp": 1.0 - p.max(1),
            "entropy": -(pc * np.log(pc)).sum(1) / np.log(p.shape[1]),
            "energy": -logsumexp(logits, axis=1)}


def detection_metrics(id_scores: np.ndarray, ood_scores: np.ndarray, threshold: float | None = None) -> dict:
    """AUROC (OOD as positive class), FPR of in-distribution inputs at 95 % OOD TPR, and, if a
    threshold is given, the share of each set flagged by it."""
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[id_scores, ood_scores]
    out = {"n_id": int(len(id_scores)), "n_ood": int(len(ood_scores)), "auroc": float(roc_auc_score(y, s))}
    t95 = np.quantile(ood_scores, 0.05)  # flag 95 % of OOD inputs
    out["fpr_id_at_95tpr_ood"] = float((id_scores >= t95).mean())
    if threshold is not None:
        out["flagged_id"] = float((id_scores >= threshold).mean())
        out["flagged_ood"] = float((ood_scores >= threshold).mean())
    return out


def id_threshold(val_scores: np.ndarray, id_tpr: float = 0.95) -> float:
    """Threshold that keeps ``id_tpr`` of in-distribution validation inputs unflagged."""
    return float(np.quantile(val_scores, id_tpr))

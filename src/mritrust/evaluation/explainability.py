"""Grad-CAM and its comparison with expert tumour masks.

Grad-CAM (Selvaraju et al., 2017): for class c, take the target conv layer's
activations A_k and the gradient of the class score y_c w.r.t. them; weight each
channel by its spatially averaged gradient, sum, ReLU, upsample, normalise to [0, 1].

Implemented directly (≈40 lines) rather than via ``pytorch-grad-cam`` to avoid
pulling OpenCV into the inference app; ``tests/test_models.py`` checks it
against a hand computation.

Mask agreement metrics (Figshare masks are manual tumour delineations):
* ``energy_in_mask``  Σ(cam·mask) / Σ(cam) — share of heatmap "energy" inside the tumour.
* ``enrichment``      energy_in_mask / mask_area — 1.0 means no better than a uniform heatmap.
* ``pointing_game``   1 if the heatmap's maximum falls inside the mask (dilated by
                      ``tolerance`` px, following Zhang et al. 2018), else 0.
* ``iou_at_0.5``      IoU between {cam ≥ 0.5} and the mask.
Limitations (also in docs/LIMITATIONS.md): Grad-CAM is coarse (7×7 for ResNet-18),
depends on the chosen layer, and high overlap does not show the model "understands"
tumours — context around a tumour can be equally discriminative, and a model can
look at the right place for the wrong reason.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self._h = target_layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """x: 1x3xHxW. Returns (cam HxW in [0,1], softmax probs)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)  # ensures a graph even when the backbone is frozen
        with torch.enable_grad():
            logits = self.model(x)
            self.logits = logits.detach()[0].float().cpu()
            c = int(logits.argmax(1)) if class_idx is None else class_idx
            self.model.zero_grad(set_to_none=True)
            logits[0, c].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().float().cpu().numpy()
        m = cam.max()
        cam = cam / m if m > 0 else cam
        return cam, torch.softmax(logits.detach(), 1)[0].float().cpu()


def mask_agreement(cam: np.ndarray, mask: np.ndarray, tolerance: int = 8) -> dict:
    """cam, mask: same HxW. mask is binary."""
    mask = mask.astype(bool)
    area = mask.mean()
    if area == 0:
        return {"energy_in_mask": np.nan, "enrichment": np.nan, "pointing_game": np.nan, "iou_at_0.5": np.nan, "mask_area": 0.0}
    tot = cam.sum()
    energy = float((cam * mask).sum() / tot) if tot > 0 else 0.0
    dil = ndimage.binary_dilation(mask, iterations=tolerance) if tolerance else mask
    peak = np.unravel_index(np.argmax(cam), cam.shape)
    hot = cam >= 0.5
    inter, union = (hot & mask).sum(), (hot | mask).sum()
    return {"energy_in_mask": energy, "enrichment": energy / float(area), "pointing_game": float(dil[peak]),
            "iou_at_0.5": float(inter / union) if union else 0.0, "mask_area": float(area)}


def overlay_rgb(gray_u8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import matplotlib

    cmap = matplotlib.colormaps["turbo"]
    heat = (cmap(cam)[..., :3] * 255).astype(np.float32)
    base = np.repeat(gray_u8[..., None], 3, axis=2).astype(np.float32)
    a = alpha * cam[..., None]  # opacity proportional to activation: weak regions stay unobscured
    return np.clip(base * (1 - a) + heat * a, 0, 255).astype(np.uint8)


def heatmap_rgba(cam: np.ndarray) -> np.ndarray:
    import matplotlib

    rgba = (matplotlib.colormaps["turbo"](cam) * 255).astype(np.uint8)
    rgba[..., 3] = (np.clip(cam, 0, 1) * 255).astype(np.uint8)
    return rgba

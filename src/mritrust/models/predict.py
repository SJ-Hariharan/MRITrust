"""Single-image inference from a trained checkpoint (used by the API and CLI).

The preprocessing here is byte-for-byte the same path used to build the training
cache (grayscale -> bilinear resize to 256 -> resize to 224 -> ImageNet normalise),
so the app sees images the way the model was trained on them.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mritrust.config import MissingInput, load_config, runs_dir
from mritrust.evaluation.explainability import GradCAM, heatmap_rgba, overlay_rgb
from mritrust.models.architectures import build_model, gradcam_target_layer
from mritrust.models.data import eval_transform, to_tensor_3ch

DEFAULT_RUN = "F-P__resnet18_ft__s0"


def default_checkpoint() -> Path:
    env = os.environ.get("MRITRUST_CHECKPOINT")
    return Path(env) if env else runs_dir() / DEFAULT_RUN / "best.pt"


class CheckpointMissing(MissingInput):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


@dataclass
class Prediction:
    classes: list[str]
    probs: np.ndarray
    cam: np.ndarray
    model_input_u8: np.ndarray  # 224x224 grayscale as fed to the network (before normalisation)
    warnings: list[str]
    input_info: dict

    @property
    def predicted(self) -> str:
        return self.classes[int(self.probs.argmax())]

    @property
    def entropy_normalized(self) -> float:
        p = np.clip(self.probs, 1e-12, 1)
        return float(-(p * np.log(p)).sum() / np.log(len(p)))


class Predictor:
    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        self.checkpoint = Path(checkpoint) if checkpoint else default_checkpoint()
        if not self.checkpoint.exists():
            raise CheckpointMissing(
                f"No trained checkpoint at {self.checkpoint}. Checkpoints are not distributed with this repository. "
                f"Train one locally (needs the datasets: `mritrust download`, `mritrust prepare`, `mritrust cache`, then "
                f"`mritrust train --protocol F-P --model resnet18_ft --seed 0`), use the Colab/Kaggle notebook in notebooks/ "
                f"and `mritrust import-runs`, or set MRITRUST_CHECKPOINT to an existing best.pt. "
                f"The precomputed reports (Evaluation and Dataset audit) work without a checkpoint."
            )
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        self.meta = {k: v for k, v in ck.items() if k != "model"}
        self.classes: list[str] = ck["classes"]
        self.model_name: str = ck["model_name"]
        self.input_size: int = ck.get("input_size", 224)
        self.device = torch.device(device)
        self.model = build_model(self.model_name, len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.cam = GradCAM(self.model, gradcam_target_layer(self.model, self.model_name))
        self.sha256 = sha256_file(self.checkpoint)
        self.cache_size = load_config()["image"]["cache_size"]
        self.run_dir = self.checkpoint.parent
        mp = self.run_dir / "metrics.json"
        self.metrics = json.loads(mp.read_text()) if mp.exists() else None

    # ---- preprocessing -----------------------------------------------------------
    def _prepare(self, img: Image.Image) -> tuple[torch.Tensor, np.ndarray, list[str], dict]:
        info = {"width": img.width, "height": img.height, "mode": img.mode, "format": img.format}
        warnings: list[str] = []
        if img.mode in ("RGB", "RGBA", "P", "CMYK"):
            rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            if np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() > 3:
                warnings.append("The image contains colour. MRI slices are grayscale; this may be a photo, a screenshot "
                                "or a colour-mapped image, which the model was never trained on.")
        ar = img.width / img.height
        if not 0.75 <= ar <= 1.33:
            warnings.append(f"Unusual aspect ratio ({img.width}x{img.height}); the image will be stretched to a square.")
        gray = np.asarray(img.convert("L").resize((self.cache_size, self.cache_size), Image.Resampling.BILINEAR), dtype=np.uint8)
        if gray.std() < 10:
            warnings.append("Very low contrast image; predictions on such inputs are unreliable.")
        if min(img.width, img.height) < 128:
            warnings.append("Low-resolution image (<128 px); the training images were 256–512 px.")
        x = eval_transform(self.input_size)(to_tensor_3ch(gray)).unsqueeze(0)
        shown = np.asarray(Image.fromarray(gray).resize((self.input_size, self.input_size), Image.Resampling.BILINEAR))
        return x, shown, warnings, info

    def predict(self, img: Image.Image) -> Prediction:
        x, shown, warnings, info = self._prepare(img)
        cam, probs = self.cam(x.to(self.device))
        probs = probs.numpy()
        if probs.max() < 0.6:
            warnings.append("Low model confidence: no class has a score above 60%.")
        return Prediction(self.classes, probs, cam, shown, warnings, info)

    @staticmethod
    def png_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    def render(self, pred: Prediction) -> dict[str, bytes]:
        return {"image": self.png_bytes(pred.model_input_u8),
                "gradcam": self.png_bytes(overlay_rgb(pred.model_input_u8, pred.cam)),
                "heatmap": self.png_bytes(heatmap_rgba(pred.cam))}

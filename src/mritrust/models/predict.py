"""Single-image inference from a trained checkpoint (used by the API).

Pipeline stages, kept separate so each can be tested on its own:

1. ``inspect_input``  input-quality checks on the decoded image (no model involved).
2. ``preprocess``     the canonical preprocessing shared with training: PIL grayscale ->
                      bilinear resize to 256 (``gray_resized``, also used to build the training
                      cache) -> resize to 224 -> grayscale replicated to 3 channels -> ImageNet
                      normalisation. No augmentation.
3. ``Predictor.predict``  one forward/backward pass: logits, penultimate embedding and Grad-CAM
                      for the reported (or user-selected) class.
4. reliability        temperature-scaled probabilities, abstention threshold and Mahalanobis OOD
                      score, taken from the model manifest (artifacts/model_manifest.json) and
                      applied ONLY if the loaded checkpoint's SHA-256 matches the manifest.
5. ``decide``         turns the above into one of three outcomes: report the class, withhold it
                      (low confidence), or flag the input as outside the operating conditions.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax

from mritrust.config import MissingInput, default_run, load_config, load_manifest, runs_dir
from mritrust.evaluation.explainability import GradCAM, heatmap_rgba, overlay_rgb
from mritrust.models.architectures import build_model, gradcam_target_layer
from mritrust.models.data import eval_transform, gray_resized, to_tensor_3ch
from mritrust.reliability.ood import FeatureExtractor, MahalanobisModel

DEFAULT_RUN = default_run()
# Share of near-black pixels (< 10/255 at 256 px) measured on the 1,958 F-P seed-0 training slices:
# min 0.060, 0.5th percentile 0.106, 99.5th 0.733, max 0.788. The check warns outside a slightly wider band.
TRAIN_BACKGROUND_OBSERVED = (0.060, 0.788)
BACKGROUND_RANGE = (0.05, 0.85)
FALLBACK_CONFIDENCE = 0.6  # used only when no validated manifest threshold applies (stated in the response)


def default_checkpoint() -> Path:
    env = os.environ.get("MRITRUST_CHECKPOINT")
    return Path(env) if env else runs_dir() / default_run() / "best.pt"


class CheckpointMissing(MissingInput):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- stage 1
def inspect_input(img: Image.Image, gray256: np.ndarray) -> list[dict]:
    """Heuristic input-quality checks. Each is {check, status: ok|warn, message}. These describe the
    input; none of them can establish that an image is or is not an MRI."""
    checks = []

    def add(name, ok, msg_ok, msg_warn):
        checks.append({"check": name, "status": "ok" if ok else "warn", "message": msg_ok if ok else msg_warn})

    colour = False
    if img.mode in ("RGB", "RGBA", "P", "CMYK", "LA"):
        rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
        colour = np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean() > 3
    add("grayscale", not colour, "Grayscale content, like the training slices.",
        "The image contains colour. MRI slices are grayscale; this may be a photo, a screenshot or a colour-mapped image, "
        "which the model was never trained on.")
    ar = img.width / img.height
    add("aspect_ratio", 0.75 <= ar <= 1.33, f"Aspect ratio {ar:.2f} (training slices were square).",
        f"Unusual aspect ratio ({img.width}x{img.height}); the image is stretched to a square, as in training.")
    add("resolution", min(img.width, img.height) >= 128, f"{img.width}x{img.height} px.",
        "Low-resolution image (< 128 px); the training slices were 256-512 px.")
    add("contrast", gray256.std() >= 10, "Normal contrast.", "Very low contrast; predictions on such inputs are unreliable.")
    dark = float((gray256 < 10).mean())
    lo, hi = BACKGROUND_RANGE
    add("background", lo <= dark <= hi, f"{dark:.0%} near-black background, within the range seen in training slices.",
        f"{dark:.0%} of pixels are near-black; in the training slices this ranged from {TRAIN_BACKGROUND_OBSERVED[0]:.0%} to "
        f"{TRAIN_BACKGROUND_OBSERVED[1]:.0%}. This may not be a cross-sectional MRI slice like those the model was trained on.")
    return checks


# --------------------------------------------------------------------------- stage 2
def to_8bit(img: Image.Image) -> Image.Image:
    """High-bit-depth grayscale (I;16, I, F, e.g. DICOM exports) is min-max scaled to 8 bit, as `prepare.py` did
    for the int16 training slices. PIL's convert('L') would clip such images instead of scaling them."""
    if img.mode not in ("I;16", "I;16B", "I;16L", "I", "F"):
        return img
    a = np.asarray(img, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
    return Image.fromarray(np.round(a).astype(np.uint8))


def preprocess(img: Image.Image, cache_size: int, input_size: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Returns (1x3xHxW normalised tensor, 256 px grayscale, input-size grayscale for display)."""
    g256 = gray_resized(to_8bit(img), cache_size)
    x = eval_transform(input_size)(to_tensor_3ch(g256)).unsqueeze(0)
    shown = np.asarray(Image.fromarray(g256).resize((input_size, input_size), Image.Resampling.BILINEAR))
    return x, g256, shown


@dataclass
class Reliability:
    """Calibration / abstention / OOD parameters from the manifest, valid for one checkpoint."""
    temperature: float
    tau: float
    ood_threshold: float
    maha: MahalanobisModel
    manifest: dict

    @classmethod
    def load(cls, manifest: dict | None, ckpt_sha: str, checkpoint: Path | None = None) -> tuple[Reliability | None, str]:
        """Never raises: a missing, mismatched or malformed manifest degrades to (None, reason)."""
        if not manifest:
            return None, "No model manifest (artifacts/model_manifest.json); run `mritrust reliability`."
        try:
            if manifest.get("checkpoint", {}).get("sha256") != ckpt_sha:
                return None, ("The loaded checkpoint is not the one described by the model manifest (SHA-256 differs), so the "
                              "manifest's calibration, abstention and OOD thresholds do not apply to it.")
            name = Path(manifest["ood"]["stats_file"]).name
            # statistics live next to the checkpoint they were computed for (the SHA-256 check below guards the pairing)
            cands = ([checkpoint.parent / name] if checkpoint else []) + [runs_dir() / manifest["run"] / name]
            sp = next((c for c in cands if c.exists()), None)
            if sp is None:
                return None, f"Reliability statistics missing ({manifest['ood']['stats_file']}); run `mritrust reliability`."
            if sha256_file(sp) != manifest["ood"]["stats_sha256"]:
                return None, "Reliability statistics file does not match the manifest checksum; rerun `mritrust reliability`."
            z = np.load(sp)
            return cls(float(manifest["calibration"]["temperature"]), float(manifest["abstention"]["threshold"]),
                       float(manifest["ood"]["threshold"]), MahalanobisModel(z["means"], z["precision"]), manifest), "applied"
        except (KeyError, TypeError, ValueError, OSError) as e:
            return None, f"The model manifest is malformed ({type(e).__name__}: {e}); calibration and the OOD check are off."


@dataclass
class Prediction:
    classes: list[str]
    raw_probs: np.ndarray
    probs: np.ndarray                 # calibrated if reliability applies, else = raw_probs
    cam: np.ndarray
    cam_class: str
    model_input_u8: np.ndarray        # input-size grayscale as fed to the network (before normalisation)
    checks: list[dict]
    input_info: dict
    calibrated: bool
    ood_score: float | None
    ood_threshold: float | None
    tau: float
    decision: dict = field(default_factory=dict)

    @property
    def top_class(self) -> str:
        return self.classes[int(self.probs.argmax())]

    @property
    def predicted(self) -> str:  # backwards-compatible name
        return self.top_class

    @property
    def confidence(self) -> float:
        return float(self.probs.max())

    @property
    def entropy_normalized(self) -> float:
        p = np.clip(self.probs, 1e-12, 1)
        return float(-(p * np.log(p)).sum() / np.log(len(p)))

    @property
    def ood_flagged(self) -> bool | None:
        return None if self.ood_score is None else bool(self.ood_score >= self.ood_threshold)

    @property
    def warnings(self) -> list[str]:
        return [c["message"] for c in self.checks if c["status"] == "warn"]


def decide(p: Prediction) -> dict:
    """Outcome shown to the user. Order: OOD flag first, then confidence, then input warnings."""
    if p.ood_flagged:
        return {"status": "outside_operating_conditions", "reported_class": None,
                "message": "This image is unlike the slices the model was trained and validated on (feature-space distance "
                           "above the validation threshold). No class is reported. The scores below are shown for "
                           "transparency only and should not be read as a result."}
    if p.confidence < p.tau:
        return {"status": "abstain_low_confidence", "reported_class": None,
                "message": f"The model's {'calibrated ' if p.calibrated else ''}confidence ({p.confidence:.0%}) is below the "
                           f"threshold ({p.tau:.0%}) {'chosen on validation data' if p.calibrated else '(not validated for this checkpoint)'}. "
                           "No class is reported."}
    caveat = " Input-quality warnings apply; interpret with extra caution." if p.warnings else ""
    return {"status": "class_reported", "reported_class": p.top_class,
            "message": f"Highest-scoring tumour type among the three the model knows. A research model output, not a diagnosis.{caveat}"}


class Predictor:
    def __init__(self, checkpoint: Path | None = None, device: str = "cpu"):
        self.checkpoint = Path(checkpoint) if checkpoint else default_checkpoint()
        if not self.checkpoint.exists():
            raise CheckpointMissing(
                f"No trained checkpoint at {self.checkpoint}. Checkpoints are not distributed with this repository. "
                f"Train one locally (needs the datasets: `mritrust download`, `mritrust prepare`, `mritrust cache`, then "
                f"`mritrust train --protocol F-P --model efficientnet_b0_ft --seed 0`), use the Colab/Kaggle notebook in "
                f"notebooks/ and `mritrust import-runs`, or set MRITRUST_CHECKPOINT to an existing best.pt. "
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
        self.target_layer_name = {"resnet18_ft": "layer4", "resnet18_frozen": "net.layer4",
                                  "efficientnet_b0_ft": "features[-1]", "smallcnn": "features[-1]"}.get(self.model_name, "?")
        self.cam = GradCAM(self.model, gradcam_target_layer(self.model, self.model_name))
        self.features = FeatureExtractor(self.model, self.model_name)
        self.sha256 = sha256_file(self.checkpoint)
        self.cache_size = load_config()["image"]["cache_size"]
        self.run_dir = self.checkpoint.parent
        mp = self.run_dir / "metrics.json"
        self.metrics = json.loads(mp.read_text()) if mp.exists() else None
        self.manifest = load_manifest()
        self.reliability, self.reliability_status = Reliability.load(self.manifest, self.sha256, self.checkpoint)

    def predict(self, img: Image.Image, target_class: str | None = None) -> Prediction:
        info = {"width": img.width, "height": img.height, "mode": img.mode, "format": img.format}
        x, g256, shown = preprocess(img, self.cache_size, self.input_size)
        checks = inspect_input(img, g256)
        if target_class is not None and target_class not in self.classes:
            raise ValueError(f"unknown class {target_class!r}; choose from {self.classes}")
        # forward once to find the top class; Grad-CAM recomputes with gradients for the chosen class
        cam_idx = self.classes.index(target_class) if target_class else None
        cam, _ = self.cam(x.to(self.device), class_idx=cam_idx)
        feats = self.features.feats.float().cpu().numpy()
        logits = self.cam.logits.numpy().astype(np.float64)
        raw = softmax(logits)
        rel = self.reliability
        if rel:
            probs = softmax(logits / rel.temperature)
            ood = float(rel.maha.score(feats)[0])
            p = Prediction(self.classes, raw, probs, cam, "", shown, checks, info, True, ood, rel.ood_threshold, rel.tau)
        else:
            p = Prediction(self.classes, raw, raw, cam, "", shown, checks, info, False, None, None, FALLBACK_CONFIDENCE)
        if cam_idx is None and int(raw.argmax()) != int(p.probs.argmax()):  # cannot happen: T>0 preserves the argmax
            raise RuntimeError("calibration changed the top class")
        p.cam_class = target_class or p.top_class
        p.decision = decide(p)
        return p

    @staticmethod
    def png_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    def render(self, pred: Prediction) -> dict[str, bytes]:
        return {"image": self.png_bytes(pred.model_input_u8),
                "gradcam": self.png_bytes(overlay_rgb(pred.model_input_u8, pred.cam)),
                "heatmap": self.png_bytes(heatmap_rgba(pred.cam))}

"""Single-image inference from a trained checkpoint (used by the API).

Pipeline stages, kept separate so each can be tested on its own:

1. ``inspect_input``  input-quality checks on the decoded image (no model involved).
2. ``preprocess``     the canonical preprocessing shared with training: PIL grayscale ->
                      bilinear resize to 256 (``gray_resized``, also used to build the training
                      cache) -> resize to 224 -> grayscale replicated to 3 channels -> ImageNet
                      normalisation. No augmentation.
3. ``Predictor.predict``  one forward pass under ``torch.inference_mode`` (no backpropagation): logits and
                      the penultimate embedding, read from ``ModelStages`` (no hooks, nothing stored on the
                      predictor, so concurrent requests cannot mix state).
4. reliability        temperature-scaled probabilities, abstention threshold and Mahalanobis OOD
                      score, taken from the model manifest (artifacts/model_manifest.json) and
                      applied ONLY if the loaded checkpoint's SHA-256 matches the manifest, the statistics
                      file matches its checksum and every parameter is numerically valid.
5. ``decide``         turns the above into one of four outcomes: report the class, withhold it (low
                      confidence), flag the input as outside the operating conditions, or withhold it because
                      the reliability checks are unavailable for this checkpoint.
6. ``Predictor.explain`` / ``predict(explain=True)``  Grad-CAM, only when explicitly requested, for the top
                      class or a user-selected class.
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

from mritrust.config import MissingInput, default_run, load_config, load_manifest, manifest_path, runs_dir
from mritrust.evaluation.explainability import heatmap_rgba, overlay_rgb
from mritrust.models.architectures import ModelStages, build_model
from mritrust.models.data import eval_transform, gray_resized, to_tensor_3ch
from mritrust.reliability.ood import MahalanobisModel

DEFAULT_RUN = default_run()
# Share of near-black pixels (< 10/255 at 256 px) measured on the 1,958 F-P seed-0 training slices:
# min 0.060, 0.5th percentile 0.106, 99.5th 0.733, max 0.788. The check warns outside a slightly wider band.
TRAIN_BACKGROUND_OBSERVED = (0.060, 0.788)
BACKGROUND_RANGE = (0.05, 0.85)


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


RELIABILITY_REASONS = {
    "missing_manifest": "No model manifest (artifacts/model_manifest.json).",
    "checkpoint_mismatch": ("The loaded checkpoint is not the one described by the model manifest (SHA-256 differs), so the "
                            "manifest's calibration, abstention and OOD thresholds do not apply to it."),
    "missing_stats": "The reliability statistics file named in the manifest is missing.",
    "stats_mismatch": "The reliability statistics file does not match the manifest checksum.",
    "malformed_manifest": "The model manifest is malformed.",
    "invalid_parameters": "The reliability parameters are numerically invalid.",
}


class ReliabilityUnavailable(ValueError):
    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{RELIABILITY_REASONS[code]}{' ' + detail if detail else ''}")


def _finite(name: str, v, lo: float | None = None, hi: float | None = None, lo_open: bool = True) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ReliabilityUnavailable("invalid_parameters", f"{name} is not a number ({v!r}).")
    if not np.isfinite(f):
        raise ReliabilityUnavailable("invalid_parameters", f"{name} is not finite ({f}).")
    if lo is not None and (f <= lo if lo_open else f < lo):
        raise ReliabilityUnavailable("invalid_parameters", f"{name} = {f} is out of range.")
    if hi is not None and f > hi:
        raise ReliabilityUnavailable("invalid_parameters", f"{name} = {f} is out of range.")
    return f


@dataclass
class Reliability:
    """Calibration / abstention / OOD parameters from the manifest, valid for one checkpoint."""
    temperature: float
    tau: float
    ood_threshold: float
    maha: MahalanobisModel
    manifest: dict

    @classmethod
    def load(cls, manifest: dict | None, ckpt_sha: str, checkpoint: Path | None = None,
             classes: list[str] | None = None, embed_dim: int | None = None) -> tuple[Reliability | None, dict]:
        """Never raises. Returns (Reliability, state) with state = {available, code, reason}; ``code`` is
        "applied" or one of ``RELIABILITY_REASONS``. A loaded model whose reliability bundle is unavailable
        must not report a class (see ``decide``)."""
        try:
            return cls._load(manifest, ckpt_sha, checkpoint, classes, embed_dim)
        except ReliabilityUnavailable as e:
            return None, {"available": False, "code": e.code, "reason": str(e)}
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            return None, {"available": False, "code": "malformed_manifest",
                          "reason": f"{RELIABILITY_REASONS['malformed_manifest']} ({type(e).__name__}: {e})"}

    @classmethod
    def _load(cls, manifest, ckpt_sha, checkpoint, classes, embed_dim):
        if not manifest:
            raise ReliabilityUnavailable("missing_manifest")
        if not isinstance(manifest, dict):
            raise ReliabilityUnavailable("malformed_manifest", "Top level is not an object.")
        if manifest.get("checkpoint", {}).get("sha256") != ckpt_sha:
            raise ReliabilityUnavailable("checkpoint_mismatch")
        if classes is not None and manifest.get("classes") is not None and list(manifest["classes"]) != list(classes):
            raise ReliabilityUnavailable("invalid_parameters", "Manifest classes differ from the checkpoint's classes.")
        T = _finite("temperature", manifest["calibration"]["temperature"], lo=0.0)
        tau = _finite("abstention threshold", manifest["abstention"]["threshold"], lo=0.0, hi=1.0)
        thr = _finite("OOD threshold", manifest["ood"]["threshold"], lo=0.0)
        name = Path(manifest["ood"]["stats_file"]).name
        # statistics live next to the checkpoint they were computed for (the SHA-256 check below guards the pairing)
        cands = ([checkpoint.parent / name] if checkpoint else []) + [runs_dir() / manifest["run"] / name]
        sp = next((c for c in cands if c.exists()), None)
        if sp is None:
            raise ReliabilityUnavailable("missing_stats", f"({manifest['ood']['stats_file']})")
        try:
            ok = sha256_file(sp) == manifest["ood"]["stats_sha256"]
        except OSError as e:
            raise ReliabilityUnavailable("missing_stats", f"({type(e).__name__})")
        if not ok:
            raise ReliabilityUnavailable("stats_mismatch")
        try:
            with np.load(sp, allow_pickle=False) as z:
                arrays = {k: np.asarray(z[k]) for k in z.files}
        except (OSError, ValueError) as e:
            raise ReliabilityUnavailable("invalid_parameters", f"Statistics file unreadable ({type(e).__name__}).")
        if "means" not in arrays or "precision" not in arrays:
            raise ReliabilityUnavailable("invalid_parameters", "Statistics file lacks 'means' or 'precision'.")
        means, prec = arrays["means"].astype(np.float64), arrays["precision"].astype(np.float64)
        n_cls = len(classes) if classes is not None else means.shape[0] if means.ndim == 2 else -1
        if means.ndim != 2 or means.shape[0] != n_cls or (embed_dim is not None and means.shape[1] != embed_dim):
            raise ReliabilityUnavailable("invalid_parameters", f"Class means have shape {means.shape}.")
        if prec.shape != (means.shape[1], means.shape[1]):
            raise ReliabilityUnavailable("invalid_parameters", f"Precision matrix has shape {prec.shape}.")
        if not (np.isfinite(means).all() and np.isfinite(prec).all()):
            raise ReliabilityUnavailable("invalid_parameters", "Statistics contain NaN or infinite values.")
        if not np.allclose(prec, prec.T, rtol=1e-6, atol=1e-8 * max(1.0, float(np.abs(prec).max()))):
            raise ReliabilityUnavailable("invalid_parameters", "Precision matrix is not symmetric.")
        if (np.diag(prec) <= 0).any():
            raise ReliabilityUnavailable("invalid_parameters", "Precision matrix has a non-positive diagonal.")
        # the statistics file also records the scalars it was produced with; they must agree with the manifest
        for key, val in (("temperature", T), ("tau", tau), ("ood_threshold", thr)):
            if key in arrays and not np.isclose(float(arrays[key]), val, rtol=1e-9, atol=0):
                raise ReliabilityUnavailable("invalid_parameters", f"Manifest {key} differs from the statistics file.")
        rel = cls(T, tau, thr, MahalanobisModel(means, prec), manifest)
        return rel, {"available": True, "code": "applied", "reason": "Calibration, abstention and OOD check applied."}


@dataclass
class Explanation:
    """Grad-CAM for one image and one target class, computed only on request."""
    cam: np.ndarray          # input-size heatmap in [0, 1]
    target_class: str
    requested_class: str | None
    logits: np.ndarray       # logits of the backward pass (must equal the prediction's)


@dataclass
class Prediction:
    classes: list[str]
    logits: np.ndarray
    embedding: np.ndarray             # penultimate embedding (input of the final linear layer)
    raw_probs: np.ndarray
    probs: np.ndarray                 # calibrated if reliability applies, else = raw_probs (never used for a decision then)
    model_input_u8: np.ndarray        # input-size grayscale as fed to the network (before normalisation)
    checks: list[dict]
    input_info: dict
    calibrated: bool
    ood_score: float | None
    ood_threshold: float | None
    tau: float | None
    reliability: dict = field(default_factory=lambda: {"available": True, "code": "applied", "reason": ""})
    decision: dict = field(default_factory=dict)
    explanation: Explanation | None = None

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
    def below_threshold(self) -> bool | None:
        return None if self.tau is None else bool(self.confidence < self.tau)

    @property
    def warnings(self) -> list[str]:
        return [c["message"] for c in self.checks if c["status"] == "warn"]


DECISION_STATUSES = ("class_reported", "abstain_low_confidence", "outside_operating_conditions", "reliability_unavailable")


def decide(p: Prediction) -> dict:
    """Outcome shown to the user. Order: reliability bundle unavailable, then OOD flag, then confidence,
    then input warnings. (An unavailable model never gets here: the API answers 503.)"""
    if not p.reliability.get("available") or p.tau is None or p.ood_score is None:
        return {"status": "reliability_unavailable", "reported_class": None, "reason_code": p.reliability.get("code"),
                "message": "The model ran, but its validated reliability checks (calibration, abstention threshold and "
                           f"out-of-distribution check) are unavailable: {p.reliability.get('reason', 'unknown reason')} "
                           "Without them no class is reported. The raw scores below are shown for transparency only "
                           "and should not be read as a result."}
    if p.ood_flagged:
        return {"status": "outside_operating_conditions", "reported_class": None,
                "message": "This image is unlike the slices the model was trained and validated on (feature-space distance "
                           "above the validation threshold). No class is reported. The scores below are shown for "
                           "transparency only and should not be read as a result."}
    if p.confidence < p.tau:
        return {"status": "abstain_low_confidence", "reported_class": None,
                "message": f"The model's calibrated confidence ({p.confidence:.0%}) is below the threshold ({p.tau:.0%}) "
                           "chosen on validation data. No class is reported."}
    caveat = " Input-quality warnings apply; interpret with extra caution." if p.warnings else ""
    return {"status": "class_reported", "reported_class": p.top_class,
            "message": f"Highest-scoring tumour type among the three the model knows. A research model output, not a diagnosis.{caveat}"}


def _normalise_cam(cam: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    cam = torch.nn.functional.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().float().cpu().numpy()
    m = cam.max()
    return cam / m if m > 0 else cam


class Predictor:
    """Loaded once at start-up. ``predict`` and ``explain`` keep all per-request tensors local (no hooks and
    no attributes written after __init__), so concurrent calls cannot exchange logits, embeddings or heatmaps."""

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
        self.stages = ModelStages(self.model, self.model_name)
        self.target_layer_name = {"resnet18_ft": "layer4", "resnet18_frozen": "net.layer4",
                                  "efficientnet_b0_ft": "features[-1]", "smallcnn": "features[-1]"}.get(self.model_name, "?")
        self.sha256 = sha256_file(self.checkpoint)
        self.cache_size = load_config()["image"]["cache_size"]
        self.run_dir = self.checkpoint.parent
        mp = self.run_dir / "metrics.json"
        self.metrics = json.loads(mp.read_text()) if mp.exists() else None
        self.manifest = load_manifest()
        # a manifest file that exists but cannot be parsed is "malformed", not "missing"
        man = self.manifest if self.manifest is not None or not manifest_path().exists() else "unreadable"
        self.reliability, self.reliability_state = Reliability.load(
            man, self.sha256, self.checkpoint, self.classes, self.stages.head.in_features)

    @property
    def reliability_status(self) -> str:
        """Backwards-compatible one-line status ("applied" or the reason)."""
        return "applied" if self.reliability_state["available"] else self.reliability_state["reason"]

    def _prepare(self, img: Image.Image):
        x, g256, shown = preprocess(img, self.cache_size, self.input_size)
        return x.to(self.device), g256, shown

    def forward(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Logits and penultimate embedding for a 1x3xHxW batch, no autograd."""
        with torch.inference_mode():
            _, emb, logits = self.stages.forward(x)
        return logits[0].float().cpu().numpy().astype(np.float64), emb[0].float().cpu().numpy()

    def predict(self, img: Image.Image, explain: bool = False, target_class: str | None = None) -> Prediction:
        """Ordinary prediction: one forward pass, no backpropagation. Grad-CAM only if ``explain`` or a
        ``target_class`` is given (then computed by ``explain`` on the same preprocessed tensor)."""
        if target_class is not None and target_class not in self.classes:
            raise ValueError(f"unknown class {target_class!r}; choose from {self.classes}")
        info = {"width": img.width, "height": img.height, "mode": img.mode, "format": img.format}
        x, g256, shown = self._prepare(img)
        checks = inspect_input(img, g256)
        logits, emb = self.forward(x)
        raw = softmax(logits)
        rel = self.reliability
        if rel:
            probs = softmax(logits / rel.temperature)
            ood = float(rel.maha.score(emb[None].astype(np.float64))[0])
            p = Prediction(self.classes, logits, emb, raw, probs, shown, checks, info, True, ood, rel.ood_threshold, rel.tau,
                           dict(self.reliability_state))
        else:
            p = Prediction(self.classes, logits, emb, raw, raw, shown, checks, info, False, None, None, None,
                           dict(self.reliability_state))
        if int(raw.argmax()) != int(p.probs.argmax()):  # cannot happen: T>0 preserves the argmax
            raise RuntimeError("calibration changed the top class")
        p.decision = decide(p)
        if explain or target_class is not None:
            p.explanation = self._gradcam(x, target_class or p.top_class, target_class)
            if not np.allclose(p.explanation.logits, logits, rtol=1e-4, atol=1e-4):
                raise RuntimeError("Grad-CAM pass disagrees with the prediction pass")
        return p

    def explain(self, img: Image.Image, target_class: str | None = None) -> Explanation:
        """Grad-CAM only (top class unless ``target_class``)."""
        if target_class is not None and target_class not in self.classes:
            raise ValueError(f"unknown class {target_class!r}; choose from {self.classes}")
        x, _, _ = self._prepare(img)
        return self._gradcam(x, target_class, target_class)

    def _gradcam(self, x: torch.Tensor, target_class: str | None, requested: str | None) -> Explanation:
        """Grad-CAM (Selvaraju et al. 2017) at the last convolutional stage, via autograd.grad on local
        tensors. Gradients are taken w.r.t. the target-layer activations only, so no parameter .grad is
        written and the model is not mutated."""
        with torch.no_grad():
            acts = self.stages.trunk(x)
        acts = acts.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.stages.head(self.stages.embed(acts))
            c = int(logits.argmax(1)) if target_class is None else self.classes.index(target_class)
            (grads,) = torch.autograd.grad(logits[0, c], acts)
        w = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.nn.functional.relu((w * acts.detach()).sum(1, keepdim=True))
        return Explanation(_normalise_cam(cam, tuple(x.shape[-2:])), self.classes[c], requested,
                           logits.detach()[0].float().cpu().numpy().astype(np.float64))

    @staticmethod
    def png_bytes(arr: np.ndarray) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    def render(self, pred: Prediction) -> dict[str, bytes]:
        out = {"image": self.png_bytes(pred.model_input_u8)}
        if pred.explanation is not None:
            out["gradcam"] = self.png_bytes(overlay_rgb(pred.model_input_u8, pred.explanation.cam))
            out["heatmap"] = self.png_bytes(heatmap_rgba(pred.explanation.cam))
        return out

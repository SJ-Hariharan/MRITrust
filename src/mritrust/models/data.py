"""Torch datasets + transforms shared by training, evaluation and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(size: int = 224) -> T.Compose:
    return T.Compose([T.Resize((size, size), antialias=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(size: int = 224) -> T.Compose:
    # Mild, anatomy-preserving augmentation. Horizontal flips are acceptable for
    # axial/coronal slices (left/right tumour location is not a label); vertical
    # flips are not used.
    return T.Compose([
        T.RandomResizedCrop((size, size), scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        T.ColorJitter(brightness=0.15, contrast=0.15),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def gray_resized(im, size: int) -> np.ndarray:
    """Canonical first preprocessing step, shared by the training cache and live inference:
    PIL grayscale conversion, then a bilinear (non-aspect-preserving) resize to ``size`` x ``size``."""
    from PIL import Image

    return np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def to_tensor_3ch(gray_u8: np.ndarray) -> torch.Tensor:
    """HxW uint8 -> 3xHxW float in [0,1] (gray replicated)."""
    t = torch.from_numpy(np.array(gray_u8, dtype=np.uint8, copy=True)).float().div_(255.0)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


class CachedImages(Dataset):
    def __init__(self, uids: list[str], labels: list[int], cache, transform):
        self.uids, self.labels, self.cache, self.transform = list(uids), list(labels), cache, transform

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        x = self.transform(to_tensor_3ch(self.cache.image(self.uids[i])))
        return x, self.labels[i], i


def frame_for(split_df: pd.DataFrame, classes: list[str], which: str) -> pd.DataFrame:
    d = split_df[split_df.split == which].copy()
    d["y"] = d.label.map({c: i for i, c in enumerate(classes)})
    assert d.y.notna().all(), f"labels outside {classes}"
    return d

"""Image fingerprints used by the duplicate / provenance audit.

Three levels of "sameness" are computed, from strict to loose:

1. ``file_sha256``   – identical files on disk (byte-for-byte).
2. ``pixel_md5``     – identical decoded grayscale pixels (survives re-encoding
                       of a lossless file, NOT of a JPEG re-save).
3. near-duplicate    – 64-bit DCT perceptual hash (pHash) within a Hamming
                       radius, *confirmed* by normalised cross-correlation (NCC)
                       of 64x64 thumbnails, optionally under all 8 dihedral
                       transforms (rotations / flips).

Everything here is deterministic and dependency-light (NumPy + SciPy + Pillow)
so the audit is easy to reproduce and to unit-test.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

# ---------------------------------------------------------------------------
# Basic I/O
# ---------------------------------------------------------------------------


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def to_gray_u8(img: Image.Image) -> np.ndarray:
    """Decode any PIL image to a 2-D uint8 grayscale array (ITU-R 601 luma)."""
    if img.mode not in ("L",):
        img = img.convert("L")
    return np.asarray(img, dtype=np.uint8)


def pixel_md5(gray: np.ndarray) -> str:
    h = hashlib.md5()
    h.update(str(gray.shape).encode())
    h.update(np.ascontiguousarray(gray).tobytes())
    return h.hexdigest()


def pseudonymise_pid(pid: str) -> str:
    """Stable one-way pseudonym for a Figshare patient ID.

    The dataset's PIDs include strings shaped like hospital record numbers (e.g. "MR" + digits).
    They are public in the source dataset, but this repository never republishes them: manifests store
    ``P`` + the first 10 hex digits of a salted SHA-256 instead. The mapping is deterministic, so
    grouping by patient is unchanged, and it is collision-free for the 233 Figshare patients (tested).
    """
    return "P" + hashlib.sha256(("mritrust-figshare-pid:" + str(pid)).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Thumbnails, dihedral group
# ---------------------------------------------------------------------------


def thumbnail(gray: np.ndarray, size: int) -> np.ndarray:
    """Area-averaged square thumbnail (aspect ratio is NOT preserved, on purpose:
    near-duplicates in these datasets are often re-sized copies)."""
    im = Image.fromarray(gray)
    return np.asarray(im.resize((size, size), Image.Resampling.BOX), dtype=np.float32)


def dihedral(a: np.ndarray) -> list[np.ndarray]:
    """The 8 rotations/reflections of a square array, identity first."""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out.append(r)
        out.append(np.fliplr(r))
    return out


# ---------------------------------------------------------------------------
# pHash
# ---------------------------------------------------------------------------

_BIT_WEIGHTS = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def phash_from_thumb32(t32: np.ndarray) -> np.uint64:
    """64-bit DCT perceptual hash from a 32x32 thumbnail (classic pHash:
    keep the 8x8 low-frequency block, threshold at its median)."""
    d = dctn(t32.astype(np.float64), norm="ortho")[:8, :8]
    bits = (d > np.median(d)).ravel()
    return np.uint64(np.sum(_BIT_WEIGHTS[bits], dtype=np.uint64))


def phash(gray: np.ndarray) -> np.uint64:
    return phash_from_thumb32(thumbnail(gray, 32))


def phash_dihedral(gray: np.ndarray) -> np.ndarray:
    """pHash of each of the 8 dihedral transforms -> uint64[8]."""
    t32 = thumbnail(gray, 32)
    return np.array([phash_from_thumb32(t) for t in dihedral(t32)], dtype=np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise / broadcast Hamming distance between uint64 arrays."""
    return np.bitwise_count(np.bitwise_xor(a, b)).astype(np.int32)


# ---------------------------------------------------------------------------
# NCC
# ---------------------------------------------------------------------------


def ncc_vector(thumb: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-norm flattened thumbnail, so NCC(a, b) = dot(a, b).
    Constant images map to the zero vector (NCC = 0 with everything)."""
    v = thumb.astype(np.float32).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros_like(v)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(ncc_vector(a), ncc_vector(b)))

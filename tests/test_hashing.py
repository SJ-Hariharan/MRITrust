import io
import numpy as np
from PIL import Image
from mritrust.data import hashing


def _img(seed=0, n=128):
    rng = np.random.default_rng(seed)
    base = np.zeros((n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    for _ in range(6):  # smooth blobs -> image-like structure
        cy, cx, r = rng.integers(10, n - 10, 2).tolist() + [rng.integers(5, 25)]
        base += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * rng.uniform(50, 200)
    return np.clip(base, 0, 255).astype(np.uint8)


def test_pixel_md5_identity_and_shape_sensitivity():
    a = _img()
    assert hashing.pixel_md5(a) == hashing.pixel_md5(a.copy())
    assert hashing.pixel_md5(a) != hashing.pixel_md5(a.reshape(64, 256))


def test_phash_stable_under_jpeg_and_resize():
    a = _img()
    buf = io.BytesIO()
    Image.fromarray(a).resize((200, 200)).save(buf, format="JPEG", quality=70)
    b = hashing.to_gray_u8(Image.open(buf))
    assert hashing.hamming(hashing.phash(a), hashing.phash(b)) <= 4
    assert hashing.ncc(hashing.thumbnail(a, 64), hashing.thumbnail(b, 64)) > 0.97


def test_dihedral_matching_finds_rotated_copy():
    a = _img()
    rot = np.rot90(a, 1).copy()
    h = hashing.phash_dihedral(rot)
    assert hashing.hamming(h, hashing.phash(a)).min() <= 2
    assert max(hashing.ncc(t, hashing.thumbnail(a, 64)) for t in hashing.dihedral(hashing.thumbnail(rot, 64))) > 0.99


def test_different_images_not_near_duplicates():
    a, b = _img(1), _img(2)
    assert hashing.ncc(hashing.thumbnail(a, 64), hashing.thumbnail(b, 64)) < 0.95


def test_constant_image_ncc_is_zero():
    z = np.full((64, 64), 7, np.float32)
    assert hashing.ncc(z, z) == 0.0


def test_dihedral_has_8_distinct_transforms():
    a = np.arange(16).reshape(4, 4)
    assert len({t.tobytes() for t in hashing.dihedral(a)}) == 8

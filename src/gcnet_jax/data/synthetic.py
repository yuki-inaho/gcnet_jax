"""Synthetic Cityscapes-layout dataset generator, for smoke tests.

Writes a small directory tree matching the real Cityscapes layout
(``leftImg8bit/{split}/<city>/*_leftImg8bit.png`` and
``gtFine/{split}/<city>/*_gtFine_labelTrainIds.png``) so that
:class:`gcnet_jax.data.cityscapes.CityscapesDataset` can load it unmodified.

Images are a handful of horizontal colour bands (each tied to one real
Cityscapes trainId) plus a small mid-tone rectangle labelled as ignore
(255). The label map is derived from the exact same band/rectangle geometry
as the image, so the signal is learnable (a model can predict the label from
local colour) rather than pure noise -- this is what a training smoke test
needs to see the loss actually decrease.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gcnet_jax.data.transforms import IGNORE_INDEX

_CITIES = ("aachen", "bochum", "cologne")

# (trainId, BGR color) bands, top to bottom: sky, building, vegetation, road, car.
_BANDS: tuple[tuple[int, tuple[int, int, int]], ...] = (
    (10, (180, 130, 70)),  # sky
    (2, (70, 70, 70)),  # building
    (8, (35, 142, 107)),  # vegetation
    (0, (128, 64, 128)),  # road
    (13, (30, 0, 140)),  # car
)


def _make_sample(
    height: int, width: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Render one (img, seg) pair with band geometry shared by both."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    seg = np.zeros((height, width), dtype=np.uint8)

    n_bands = len(_BANDS)
    edges = np.linspace(0, height, n_bands + 1).round().astype(int)
    for i, (train_id, color) in enumerate(_BANDS):
        y0, y1 = edges[i], edges[i + 1]
        if y1 <= y0:
            continue
        base = np.array(color, dtype=np.int32)
        noise = rng.integers(-10, 11, size=(y1 - y0, width, 3), endpoint=False)
        img[y0:y1, :, :] = np.clip(base + noise, 0, 255).astype(np.uint8)
        seg[y0:y1, :] = train_id

    # A small ignore-labelled rectangle, rendered as a flat mid-grey patch so
    # it is visually distinct from every band colour above.
    rect_h = max(1, height // 8)
    rect_w = max(1, width // 8)
    ry = int(rng.integers(0, max(1, height - rect_h + 1)))
    rx = int(rng.integers(0, max(1, width - rect_w + 1)))
    img[ry : ry + rect_h, rx : rx + rect_w, :] = 128
    seg[ry : ry + rect_h, rx : rx + rect_w] = IGNORE_INDEX

    return img, seg


def make_synthetic_cityscapes(
    root: Path,
    *,
    num_train: int,
    num_val: int,
    height: int,
    width: int,
    seed: int,
) -> Path:
    """Write a synthetic Cityscapes-layout dataset under ``root`` and return it.

    Args:
        root: destination directory (created if missing).
        num_train: number of synthetic train images.
        num_val: number of synthetic val images.
        height, width: size of each generated image/label map.
        seed: seed for the internal ``numpy.random.Generator``.

    Returns:
        ``root``, unchanged, for convenient chaining.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)

    for split, count in (("train", num_train), ("val", num_val)):
        img_split_dir = root / "leftImg8bit" / split
        seg_split_dir = root / "gtFine" / split
        for i in range(count):
            city = _CITIES[i % len(_CITIES)]
            img_dir = img_split_dir / city
            seg_dir = seg_split_dir / city
            img_dir.mkdir(parents=True, exist_ok=True)
            seg_dir.mkdir(parents=True, exist_ok=True)

            name = f"{city}_{i:06d}_000019"
            img, seg = _make_sample(height, width, rng)

            cv2.imwrite(str(img_dir / f"{name}_leftImg8bit.png"), img)
            cv2.imwrite(str(seg_dir / f"{name}_gtFine_labelTrainIds.png"), seg)

    return root

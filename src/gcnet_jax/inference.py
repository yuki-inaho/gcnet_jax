"""Image-level inference helpers (pre/post-processing and visualisation).

The preprocessing reproduces mmsegmentation's ``SegDataPreProcessor``: BGR to
RGB, ``(x - mean) / std`` in float32, NCHW layout.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import IMAGENET_MEAN_RGB, IMAGENET_STD_RGB
from .data.cityscapes import CITYSCAPES_PALETTE, colorize

__all__ = [
    "blend",
    "colorize",
    "postprocess_logits",
    "preprocess_image",
    "read_image",
    "write_image",
]


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as ``HxWx3`` BGR ``uint8`` (OpenCV convention)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"failed to read image: {path}")
    return image


def write_image(path: str | Path, image_rgb: np.ndarray) -> Path:
    """Write an ``HxWx3`` RGB ``uint8`` array to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write image: {target}")
    return target


def preprocess_image(
    image_bgr: np.ndarray,
    target_hw: tuple[int, int] | None = None,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN_RGB,
    std: tuple[float, float, float] = IMAGENET_STD_RGB,
    bgr_to_rgb: bool = True,
) -> np.ndarray:
    """Normalise ``image_bgr`` into a ``[1, 3, H, W]`` float32 batch.

    Args:
        image_bgr: ``HxWx3`` BGR ``uint8`` image.
        target_hw: Optional ``(height, width)`` to bilinearly resize to first,
            which is required when the ONNX graph has a fixed input shape.
        mean: Per-channel mean in the *post* ``bgr_to_rgb`` channel order.
        std: Per-channel standard deviation, same order as ``mean``.
        bgr_to_rgb: Swap the channel order before normalising.
    """
    image = image_bgr
    if target_hw is not None and image.shape[:2] != tuple(target_hw):
        image = cv2.resize(
            image, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR
        )
    if bgr_to_rgb:
        image = image[:, :, ::-1]
    array = image.astype(np.float32)
    array = (array - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))[None]


def postprocess_logits(
    logits: np.ndarray, original_hw: tuple[int, int] | None = None
) -> np.ndarray:
    """Turn ``[1, C, H, W]`` logits into an ``HxW`` ``uint8`` train-id map."""
    prediction = np.asarray(logits)
    if prediction.ndim == 4:
        prediction = prediction[0]
    labels = np.argmax(prediction, axis=0).astype(np.uint8)
    if original_hw is not None and labels.shape != tuple(original_hw):
        labels = cv2.resize(
            labels, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST
        )
    return labels


def blend(
    image_bgr: np.ndarray, labels: np.ndarray, *, alpha: float = 0.5
) -> np.ndarray:
    """Overlay a colourised label map on the image; returns RGB ``uint8``."""
    colour = colorize(labels)
    base = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if base.shape[:2] != colour.shape[:2]:
        colour = cv2.resize(
            colour, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return np.clip(base * (1.0 - alpha) + colour * alpha, 0, 255).astype(np.uint8)


def class_distribution(labels: np.ndarray, num_classes: int = 19) -> dict[int, float]:
    """Fraction of pixels assigned to each class (useful as a sanity check)."""
    counts = np.bincount(labels.reshape(-1), minlength=num_classes).astype(np.float64)
    total = counts.sum()
    return {index: float(count / total) for index, count in enumerate(counts[:num_classes])}


__all__ += ["CITYSCAPES_PALETTE", "class_distribution"]

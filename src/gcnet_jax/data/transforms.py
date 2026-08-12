"""Pure-NumPy/OpenCV re-implementation of the MMSegmentation Cityscapes pipeline.

This module deliberately reproduces the exact numerical semantics of a handful
of ``mmcv``/``mmseg`` transforms and of ``SegDataPreProcessor`` /
``stack_batch`` (mmengine), so that a checkpoint trained with the official
GCNet config (``gcnet-s_4xb3-120k_cityscapes-1024x1024.py``) can be trained or
evaluated bit-for-bit-compatibly without depending on mmcv/mmengine/mmseg.

Reference sources read to derive this file (kept out of the dependency tree):

- ``mmseg/datasets/transforms/transforms.py`` (``RandomCrop``,
  ``PhotoMetricDistortion``, ``RandomFlip``, ``Resize``)
- ``mmcv/transforms/processing.py`` (``Resize``, ``RandomResize``,
  ``RandomFlip``)
- ``mmcv/image/geometric.py`` (``imresize``, ``imrescale``, ``rescale_size``,
  ``_scale_size``, ``imflip``)
- ``mmcv/image/colorspace.py`` (``bgr2hsv``/``hsv2bgr`` are thin
  ``cv2.cvtColor`` wrappers, reproduced here directly with ``cv2``)
- ``mmseg/utils/misc.py`` (``stack_batch``: bottom/right padding, applied
  *after* normalization)
- ``mmseg/models/data_preprocessor.py`` (``SegDataPreProcessor``: channel
  swap -> normalize -> pad order)

A ``Sample`` is a plain dict with (at least) keys ``"img"`` (HxWx3 uint8,
BGR channel order, as returned by ``cv2.imread``) and ``"seg"`` (HxW, any
integer dtype; Cityscapes trainIds use 0..18 plus 255 for ignored pixels).
All randomised transforms take an explicit ``numpy.random.Generator`` so that
no global RNG state is touched, which keeps data loading reproducible under
multiprocessing / jax's own PRNG discipline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

Sample = dict[str, Any]

IGNORE_INDEX = 255


# --------------------------------------------------------------------------
# Geometric helpers (mirrors mmcv.image.geometric)
# --------------------------------------------------------------------------


def _scale_size(size: tuple[int, int], scale: float | tuple[float, float]) -> tuple[int, int]:
    """Rescale a ``(w, h)`` size by a ratio. Mirrors ``mmcv._scale_size``.

    Uses mmcv's exact rounding: ``int(dim * factor + 0.5)``.
    """
    if isinstance(scale, (int, float)):
        scale = (float(scale), float(scale))
    w, h = size
    return int(w * float(scale[0]) + 0.5), int(h * float(scale[1]) + 0.5)


def rescale_size(
    old_size: tuple[int, int],
    scale: tuple[int, int],
    return_scale: bool = False,
) -> tuple[int, int] | tuple[tuple[int, int], float]:
    """Compute the keep-ratio target size. Mirrors ``mmcv.rescale_size``.

    Args:
        old_size: ``(w, h)`` of the source image.
        scale: an unordered pair such as ``(2048, 1024)``; the larger value
            bounds the longer edge, the smaller value bounds the shorter edge.
        return_scale: also return the scalar scale factor that was applied.

    Returns:
        ``(w, h)`` new size, or ``(new_size, scale_factor)`` if
        ``return_scale`` is set.
    """
    w, h = old_size
    max_long_edge = max(scale)
    max_short_edge = min(scale)
    scale_factor = min(max_long_edge / max(h, w), max_short_edge / min(h, w))
    new_size = _scale_size((w, h), scale_factor)
    if return_scale:
        return new_size, scale_factor
    return new_size


def imrescale(
    img: np.ndarray,
    scale: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resize ``img`` keeping aspect ratio, per ``rescale_size``. Mirrors ``mmcv.imrescale``."""
    h, w = img.shape[:2]
    new_size, _ = rescale_size((w, h), scale, return_scale=True)
    return cv2.resize(img, new_size, interpolation=interpolation)


def imresize(
    img: np.ndarray,
    size: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resize ``img`` to an exact ``(w, h)`` size, ignoring aspect ratio."""
    return cv2.resize(img, (int(size[0]), int(size[1])), interpolation=interpolation)


# --------------------------------------------------------------------------
# Resize / RandomResize
# --------------------------------------------------------------------------


class Resize:
    """Resize image (+ seg) to ``scale``. Mirrors ``mmseg``/``mmcv`` ``Resize``.

    Image uses bilinear interpolation, seg maps use nearest-neighbour, per
    ``mmseg.datasets.transforms.Resize._resize_seg``.
    """

    def __init__(self, scale: tuple[int, int], keep_ratio: bool = True) -> None:
        self.scale = scale
        self.keep_ratio = keep_ratio

    def __call__(self, sample: Sample) -> Sample:
        img = sample["img"]
        if self.keep_ratio:
            img_out = imrescale(img, self.scale, interpolation=cv2.INTER_LINEAR)
            new_size = (img_out.shape[1], img_out.shape[0])
        else:
            new_size = (int(self.scale[0]), int(self.scale[1]))
            img_out = imresize(img, new_size, interpolation=cv2.INTER_LINEAR)

        out = dict(sample)
        out["img"] = img_out
        seg = sample.get("seg")
        if seg is not None:
            if self.keep_ratio:
                out["seg"] = imrescale(seg, self.scale, interpolation=cv2.INTER_NEAREST)
            else:
                out["seg"] = imresize(seg, new_size, interpolation=cv2.INTER_NEAREST)
        return out


class RandomResize:
    """Sample a ratio in ``ratio_range``, scale ``scale`` by it, then keep-ratio ``Resize``.

    Mirrors ``mmcv.transforms.RandomResize._random_sample_ratio`` followed by
    a keep-ratio ``Resize``: a single ratio is drawn and multiplies *both*
    elements of ``scale`` (using ``int()`` truncation, matching
    ``int(scale[0] * ratio), int(scale[1] * ratio)`` exactly), and the
    resulting tuple is then used as the ``scale`` argument of a normal
    keep-ratio ``Resize`` (i.e. ``rescale_size`` is applied to the *original*
    image, not to an already-rescaled one).
    """

    def __init__(
        self,
        scale: tuple[int, int],
        ratio_range: tuple[float, float],
        keep_ratio: bool = True,
    ) -> None:
        self.scale = scale
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        min_ratio, max_ratio = self.ratio_range
        ratio = float(rng.random()) * (max_ratio - min_ratio) + min_ratio
        sampled_scale = (int(self.scale[0] * ratio), int(self.scale[1] * ratio))
        return Resize(scale=sampled_scale, keep_ratio=self.keep_ratio)(sample)


# --------------------------------------------------------------------------
# RandomCrop
# --------------------------------------------------------------------------


class RandomCrop:
    """Random crop with a category-balance retry loop. Mirrors ``mmseg.RandomCrop``.

    Up to 10 extra attempts are made (11 total draws in the worst case): a
    crop is accepted once, ignoring ``ignore_index`` pixels, more than one
    label is present and the most frequent label occupies less than
    ``cat_max_ratio`` of the labelled pixels. The bbox re-draw happens at the
    *end* of each failed attempt (not the start), matching the official RNG
    consumption order.
    """

    def __init__(
        self,
        crop_size: int | tuple[int, int],
        cat_max_ratio: float = 1.0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        self.crop_size = crop_size
        self.cat_max_ratio = cat_max_ratio
        self.ignore_index = ignore_index

    def _generate_crop_bbox(
        self, img: np.ndarray, rng: np.random.Generator
    ) -> tuple[int, int, int, int]:
        margin_h = max(img.shape[0] - self.crop_size[0], 0)
        margin_w = max(img.shape[1] - self.crop_size[1], 0)
        offset_h = int(rng.integers(0, margin_h + 1))
        offset_w = int(rng.integers(0, margin_w + 1))
        crop_y1, crop_y2 = offset_h, offset_h + self.crop_size[0]
        crop_x1, crop_x2 = offset_w, offset_w + self.crop_size[1]
        return crop_y1, crop_y2, crop_x1, crop_x2

    @staticmethod
    def _crop(arr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        y1, y2, x1, x2 = bbox
        return arr[y1:y2, x1:x2, ...]

    def _crop_bbox(self, sample: Sample, rng: np.random.Generator) -> tuple[int, int, int, int]:
        img = sample["img"]
        bbox = self._generate_crop_bbox(img, rng)
        if self.cat_max_ratio < 1.0:
            for _ in range(10):
                seg_temp = self._crop(sample["seg"], bbox)
                labels, cnt = np.unique(seg_temp, return_counts=True)
                cnt = cnt[labels != self.ignore_index]
                if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < self.cat_max_ratio:
                    break
                bbox = self._generate_crop_bbox(img, rng)
        return bbox

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        bbox = self._crop_bbox(sample, rng)
        out = dict(sample)
        out["img"] = np.ascontiguousarray(self._crop(sample["img"], bbox))
        seg = sample.get("seg")
        if seg is not None:
            out["seg"] = np.ascontiguousarray(self._crop(seg, bbox))
        return out


# --------------------------------------------------------------------------
# RandomFlip
# --------------------------------------------------------------------------


class RandomFlip:
    """Flip image (+ seg) with probability ``prob``. Mirrors ``mmcv.RandomFlip``."""

    def __init__(self, prob: float = 0.5, direction: str = "horizontal") -> None:
        if direction not in ("horizontal", "vertical"):
            raise ValueError(f"Unsupported flip direction: {direction!r}")
        self.prob = prob
        self.direction = direction

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        if float(rng.random()) >= self.prob:
            return sample
        axis = 1 if self.direction == "horizontal" else 0
        out = dict(sample)
        out["img"] = np.flip(sample["img"], axis=axis).copy()
        seg = sample.get("seg")
        if seg is not None:
            out["seg"] = np.flip(seg, axis=axis).copy()
        return out


# --------------------------------------------------------------------------
# PhotoMetricDistortion
# --------------------------------------------------------------------------


class PhotoMetricDistortion:
    """Reproduces ``mmseg.PhotoMetricDistortion`` op order and RNG consumption.

    Order: brightness -> (contrast if mode==1) -> saturation -> hue ->
    (contrast if mode==0), where ``mode`` is a single coin flip drawn right
    after brightness. Each of the four distortions is itself gated by an
    independent coin flip (``rng.integers(0, 2) == 1``, matching
    ``numpy.random.randint(2)``truthiness).
    """

    def __init__(
        self,
        brightness_delta: int = 32,
        contrast_range: tuple[float, float] = (0.5, 1.5),
        saturation_range: tuple[float, float] = (0.5, 1.5),
        hue_delta: int = 18,
    ) -> None:
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    @staticmethod
    def _convert(img: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
        out = img.astype(np.float32) * alpha + beta
        return np.clip(out, 0, 255).astype(np.uint8)

    def _coin(self, rng: np.random.Generator) -> bool:
        return int(rng.integers(0, 2)) == 1

    def _brightness(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._coin(rng):
            beta = float(rng.uniform(-self.brightness_delta, self.brightness_delta))
            return self._convert(img, beta=beta)
        return img

    def _contrast(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._coin(rng):
            alpha = float(rng.uniform(self.contrast_lower, self.contrast_upper))
            return self._convert(img, alpha=alpha)
        return img

    def _saturation(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._coin(rng):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            alpha = float(rng.uniform(self.saturation_lower, self.saturation_upper))
            hsv[:, :, 1] = self._convert(hsv[:, :, 1], alpha=alpha)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return img

    def _hue(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self._coin(rng):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            # Matches numpy legacy randint(-delta, delta): high bound exclusive.
            # Guard hue_delta == 0 (empty range) since Generator.integers rejects low == high.
            delta = 0 if self.hue_delta == 0 else int(rng.integers(-self.hue_delta, self.hue_delta))
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int32) + delta) % 180
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return img

    def __call__(self, sample: Sample, rng: np.random.Generator) -> Sample:
        img = np.ascontiguousarray(sample["img"])
        img = self._brightness(img, rng)

        mode = int(rng.integers(0, 2))
        if mode == 1:
            img = self._contrast(img, rng)

        img = self._saturation(img, rng)
        img = self._hue(img, rng)

        if mode == 0:
            img = self._contrast(img, rng)

        out = dict(sample)
        out["img"] = img
        return out


# --------------------------------------------------------------------------
# Normalize + pad (SegDataPreProcessor / stack_batch)
# --------------------------------------------------------------------------


def normalize_and_pad(
    img: np.ndarray,
    seg: np.ndarray | None,
    size: tuple[int, int] | None,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    bgr_to_rgb: bool = True,
    pad_val: float = 0.0,
    seg_pad_val: int = IGNORE_INDEX,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reproduces ``SegDataPreProcessor`` (channel swap -> normalize -> pad).

    Order matters: mmengine's ``stack_batch`` pads the image *after*
    normalization, so ``pad_val`` (default 0) is a value in normalized
    space, not a raw pixel value. Padding is bottom/right only.

    Args:
        img: HxWx3 uint8 (or float) image, BGR channel order.
        seg: HxW label map, or ``None``.
        size: ``(H, W)`` target size to pad up to, or ``None`` to skip
            padding entirely (used for validation, where mmseg's
            ``test_cfg`` is unset and no fixed-size padding happens).
        mean, std: per-channel statistics, in the *post-swap* (RGB by
            default) channel order, matching ``SegDataPreProcessor``.
        bgr_to_rgb: swap channels 0 and 2 before normalizing.
        pad_val: padding value for the image, applied after normalization.
        seg_pad_val: padding value for the seg map (255 = ignore).

    Returns:
        ``(img_chw_float32, seg_hw_int32_or_None)``.
    """
    if bgr_to_rgb:
        img = img[:, :, ::-1]
    img = img.astype(np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    img = (img - mean_arr) / std_arr
    img_chw = np.ascontiguousarray(img.transpose(2, 0, 1)).astype(np.float32)

    seg_hw = None if seg is None else seg.astype(np.int32)

    if size is not None:
        target_h, target_w = size
        h, w = img_chw.shape[1], img_chw.shape[2]
        pad_h = max(target_h - h, 0)
        pad_w = max(target_w - w, 0)
        if pad_h or pad_w:
            img_chw = np.pad(
                img_chw,
                ((0, 0), (0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=pad_val,
            )
            if seg_hw is not None:
                seg_hw = np.pad(
                    seg_hw,
                    ((0, pad_h), (0, pad_w)),
                    mode="constant",
                    constant_values=seg_pad_val,
                )

    return img_chw, seg_hw


# --------------------------------------------------------------------------
# Composed pipelines
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineConfig:
    """Hyperparameters for ``TrainPipeline``/``ValPipeline``.

    Defaults match ``gcnet-s_4xb3-120k_cityscapes-1024x1024.py``.
    """

    scale: tuple[int, int] = (2048, 1024)
    ratio_range: tuple[float, float] = (0.5, 2.0)
    crop_size: tuple[int, int] = (1024, 1024)
    cat_max_ratio: float = 0.75
    flip_prob: float = 0.5
    flip_direction: str = "horizontal"
    brightness_delta: int = 32
    contrast_range: tuple[float, float] = (0.5, 1.5)
    saturation_range: tuple[float, float] = (0.5, 1.5)
    hue_delta: int = 18
    mean: tuple[float, float, float] = (123.675, 116.28, 103.53)
    std: tuple[float, float, float] = (58.395, 57.12, 57.375)
    bgr_to_rgb: bool = True
    pad_val: float = 0.0
    seg_pad_val: int = IGNORE_INDEX
    ignore_index: int = IGNORE_INDEX


_DEFAULT_CONFIG = PipelineConfig()


@dataclass
class TrainPipeline:
    """LoadAnnotations -> RandomResize -> RandomCrop -> RandomFlip ->
    PhotoMetricDistortion -> normalize_and_pad(crop_size).

    Callable as ``img_chw, seg_hw = pipeline(sample, rng)``.
    """

    config: PipelineConfig = field(default_factory=lambda: _DEFAULT_CONFIG)

    def __post_init__(self) -> None:
        self._random_resize = RandomResize(
            self.config.scale, self.config.ratio_range, keep_ratio=True
        )
        self._random_crop = RandomCrop(
            self.config.crop_size, self.config.cat_max_ratio, self.config.ignore_index
        )
        self._random_flip = RandomFlip(self.config.flip_prob, self.config.flip_direction)
        self._photometric = PhotoMetricDistortion(
            self.config.brightness_delta,
            self.config.contrast_range,
            self.config.saturation_range,
            self.config.hue_delta,
        )

    def __call__(
        self, sample: Sample, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        sample = self._random_resize(sample, rng)
        sample = self._random_crop(sample, rng)
        sample = self._random_flip(sample, rng)
        sample = self._photometric(sample, rng)
        img, seg = normalize_and_pad(
            sample["img"],
            sample["seg"],
            self.config.crop_size,
            self.config.mean,
            self.config.std,
            self.config.bgr_to_rgb,
            self.config.pad_val,
            self.config.seg_pad_val,
        )
        assert seg is not None
        return img, seg


@dataclass
class ValPipeline:
    """Resize(keep_ratio) -> normalize_and_pad(size=None, i.e. no fixed-size padding).

    Matches ``val_dataloader``/``test_dataloader`` (batch_size=1, no
    ``test_cfg`` padding). Callable as ``img_chw, seg_hw = pipeline(sample, rng)``;
    ``rng`` is accepted but unused (no randomised ops), for interface symmetry
    with ``TrainPipeline``.
    """

    config: PipelineConfig = field(default_factory=lambda: _DEFAULT_CONFIG)

    def __post_init__(self) -> None:
        self._resize = Resize(self.config.scale, keep_ratio=True)

    def __call__(
        self, sample: Sample, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        sample = self._resize(sample)
        img, seg = normalize_and_pad(
            sample["img"],
            sample["seg"],
            None,
            self.config.mean,
            self.config.std,
            self.config.bgr_to_rgb,
            self.config.pad_val,
            self.config.seg_pad_val,
        )
        assert seg is not None
        return img, seg

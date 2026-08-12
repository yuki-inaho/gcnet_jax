"""Generic paired image/mask directory dataset, for training on non-Cityscapes data.

This is a much simpler counterpart to ``gcnet_jax.data.cityscapes.CityscapesDataset``:
images live in one directory, single-channel label maps in another, and the two are
paired by matching file stems. Useful for small segmentation datasets such as DRIVE
(retinal vessel segmentation) that don't follow the Cityscapes directory layout.

Matches the ``Sample`` dict contract of ``CityscapesDataset.__getitem__`` (keys
``"img"``, ``"seg"``, ``"img_path"``, ``"seg_path"``), so it is a drop-in dataset for
``gcnet_jax.data.cityscapes.iterate_batches`` and the pipelines in
``gcnet_jax.data.transforms``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gcnet_jax.data.transforms import Sample

_DEFAULT_IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
_DEFAULT_MASK_SUFFIXES: tuple[str, ...] = (".png", ".tif", ".tiff", ".bmp")


@dataclass(frozen=True)
class DatasetMeta:
    """Class names and RGB palette for a segmentation dataset."""

    classes: tuple[str, ...]
    palette: tuple[tuple[int, int, int], ...]
    ignore_index: int = 255

    def __post_init__(self) -> None:
        if len(self.classes) != len(self.palette):
            raise ValueError(
                f"classes and palette must have the same length, "
                f"got {len(self.classes)} classes and {len(self.palette)} palette entries"
            )


# DRIVE retinal vessel segmentation: 2 classes (background, vessel), 565x584 images.
DRIVE_META = DatasetMeta(
    classes=("background", "vessel"),
    palette=((0, 0, 0), (255, 0, 0)),
)


@dataclass(frozen=True)
class _Pair:
    stem: str
    img_path: Path
    seg_path: Path


class PairedSegmentationDataset:
    """Images in one directory, single-channel label maps in another, paired by file stem.

    Discovery is sorted by stem, so iteration order is deterministic across runs.
    """

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        *,
        meta: DatasetMeta,
        image_suffixes: Sequence[str] = _DEFAULT_IMAGE_SUFFIXES,
        mask_suffixes: Sequence[str] = _DEFAULT_MASK_SUFFIXES,
        mask_stem_suffix: str = "",
        binarize_threshold: int | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.meta = meta
        self.image_suffixes = tuple(image_suffixes)
        self.mask_suffixes = tuple(mask_suffixes)
        self.mask_stem_suffix = mask_stem_suffix
        self.binarize_threshold = binarize_threshold
        self._pairs = self._discover()

    def _discover(self) -> list[_Pair]:
        img_paths = sorted(
            p
            for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.image_suffixes
        )
        if not img_paths:
            raise FileNotFoundError(
                f"No images found in {self.image_dir} "
                f"(looked for suffixes {self.image_suffixes})"
            )

        pairs: list[_Pair] = []
        for img_path in img_paths:
            stem = img_path.stem
            mask_stem = f"{stem}{self.mask_stem_suffix}"
            seg_path = self._find_mask(mask_stem)
            if seg_path is None:
                candidates = [
                    self.mask_dir / f"{mask_stem}{suffix}" for suffix in self.mask_suffixes
                ]
                looked_for = ", ".join(str(c) for c in candidates)
                raise FileNotFoundError(
                    f"No matching mask for image {img_path} "
                    f"(looked for {looked_for})"
                )
            pairs.append(_Pair(stem=stem, img_path=img_path, seg_path=seg_path))
        return pairs

    def _find_mask(self, mask_stem: str) -> Path | None:
        for suffix in self.mask_suffixes:
            candidate = self.mask_dir / f"{mask_stem}{suffix}"
            if candidate.exists():
                return candidate
        return None

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int) -> Sample:
        pair = self._pairs[index]

        img = cv2.imread(str(pair.img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {pair.img_path}")

        raw_seg = cv2.imread(str(pair.seg_path), cv2.IMREAD_UNCHANGED)
        if raw_seg is None:
            raise FileNotFoundError(f"Failed to read mask: {pair.seg_path}")
        seg = self._to_label_map(raw_seg, pair.seg_path)

        if self.binarize_threshold is not None:
            seg = (seg > self.binarize_threshold).astype(np.uint8)
        else:
            seg = seg.astype(np.uint8)

        self._validate_labels(seg, pair.seg_path)

        return {
            "img": img,
            "seg": seg,
            "img_path": str(pair.img_path),
            "seg_path": str(pair.seg_path),
        }

    @staticmethod
    def _to_label_map(raw_seg: np.ndarray, seg_path: Path) -> np.ndarray:
        if raw_seg.ndim == 2:
            return raw_seg
        if raw_seg.ndim == 3:
            channels = [raw_seg[:, :, c] for c in range(raw_seg.shape[2])]
            if not all(np.array_equal(channels[0], c) for c in channels[1:]):
                raise ValueError(
                    f"Mask {seg_path} has {raw_seg.shape[2]} channels that disagree; "
                    f"expected a single-channel label map (or an identical-channel image)"
                )
            return channels[0]
        raise ValueError(f"Mask {seg_path} has unexpected ndim {raw_seg.ndim}")

    def _validate_labels(self, seg: np.ndarray, seg_path: Path) -> None:
        num_classes = len(self.meta.classes)
        valid = (seg < num_classes) | (seg == self.meta.ignore_index)
        if not np.all(valid):
            bad_values = sorted(np.unique(seg[~valid]).tolist())
            raise ValueError(
                f"Mask {seg_path} contains label values outside "
                f"[0, {num_classes}) and != ignore_index ({self.meta.ignore_index}): "
                f"{bad_values}"
            )

    @property
    def classes(self) -> tuple[str, ...]:
        return self.meta.classes

    @property
    def palette(self) -> tuple[tuple[int, int, int], ...]:
        return self.meta.palette

    @property
    def stems(self) -> tuple[str, ...]:
        return tuple(pair.stem for pair in self._pairs)


def colorize_with(labels: np.ndarray, meta: DatasetMeta) -> np.ndarray:
    """Map an HxW trainId index map to an HxWx3 uint8 RGB image via ``meta.palette``.

    Pixels outside ``[0, len(palette))`` (e.g. the ignore label) are left black.
    Mirrors the semantics of ``gcnet_jax.data.cityscapes.colorize``, generalised to
    an arbitrary :class:`DatasetMeta` instead of the hardcoded Cityscapes palette.
    """
    palette = np.asarray(meta.palette, dtype=np.uint8)
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (labels >= 0) & (labels < len(meta.palette))
    out[valid] = palette[labels[valid]]
    return out


__all__ = [
    "DRIVE_META",
    "DatasetMeta",
    "PairedSegmentationDataset",
    "colorize_with",
]

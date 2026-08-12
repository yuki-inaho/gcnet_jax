"""Cityscapes dataset loading, without mmcv/mmengine/mmseg.

Class names, palette and file-naming conventions are copied from
``mmseg/datasets/cityscapes.py``. The raw ``labelIds`` -> ``trainIds``
mapping is the standard table from ``cityscapesscripts`` (34 raw ids,
0..33; anything unmapped, e.g. license plate id -1, is treated as ignore).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gcnet_jax.data.transforms import IGNORE_INDEX, Sample

# (sample, rng) -> (img_chw_float32, seg_hw_int32); rng is unused by non-randomised
# pipelines (e.g. ValPipeline) but kept in the signature for a uniform call site.
PipelineFn = Callable[[Sample, np.random.Generator], tuple[np.ndarray, np.ndarray]]

CITYSCAPES_CLASSES: tuple[str, ...] = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)

# RGB triplets, copied verbatim from mmseg.datasets.cityscapes.CityscapesDataset.METAINFO.
CITYSCAPES_PALETTE: tuple[tuple[int, int, int], ...] = (
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
)

# Official Cityscapes labelId (0..33) -> trainId mapping (255 = ignore).
# See https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py
LABEL_ID_TO_TRAIN_ID: dict[int, int] = {
    0: 255,  # unlabeled
    1: 255,  # ego vehicle
    2: 255,  # rectification border
    3: 255,  # out of roi
    4: 255,  # static
    5: 255,  # dynamic
    6: 255,  # ground
    7: 0,  # road
    8: 1,  # sidewalk
    9: 255,  # parking
    10: 255,  # rail track
    11: 2,  # building
    12: 3,  # wall
    13: 4,  # fence
    14: 255,  # guard rail
    15: 255,  # bridge
    16: 255,  # tunnel
    17: 5,  # pole
    18: 255,  # polegroup
    19: 6,  # traffic light
    20: 7,  # traffic sign
    21: 8,  # vegetation
    22: 9,  # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    29: 255,  # caravan
    30: 255,  # trailer
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
}

_LABEL_ID_TO_TRAIN_ID_LUT = np.full(256, IGNORE_INDEX, dtype=np.uint8)
for _raw_id, _train_id in LABEL_ID_TO_TRAIN_ID.items():
    _LABEL_ID_TO_TRAIN_ID_LUT[_raw_id] = _train_id


def convert_label_ids_to_train_ids(label_ids: np.ndarray) -> np.ndarray:
    """Map raw ``_gtFine_labelIds.png`` values (0..33) to trainIds (0..18, 255=ignore)."""
    return _LABEL_ID_TO_TRAIN_ID_LUT[label_ids.astype(np.uint8)]


_IMG_SUFFIX = "_leftImg8bit.png"
_SEG_TRAIN_IDS_SUFFIX = "_gtFine_labelTrainIds.png"
_SEG_LABEL_IDS_SUFFIX = "_gtFine_labelIds.png"


@dataclass(frozen=True)
class _Pair:
    img_path: Path
    seg_path: Path
    seg_needs_conversion: bool


class CityscapesDataset:
    """Filesystem-backed Cityscapes dataset, mirroring mmseg's directory layout.

    Expects ``<root>/leftImg8bit/<split>/<city>/*_leftImg8bit.png`` and
    ``<root>/gtFine/<split>/<city>/*_gtFine_labelTrainIds.png``. When the
    ``labelTrainIds`` file is missing (the official prep script was never
    run), falls back to ``*_gtFine_labelIds.png`` and converts on the fly via
    :func:`convert_label_ids_to_train_ids`.
    """

    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split
        self._pairs = self._discover()

    def _discover(self) -> list[_Pair]:
        img_root = self.root / "leftImg8bit" / self.split
        seg_root = self.root / "gtFine" / self.split
        img_paths = sorted(img_root.glob(f"**/*{_IMG_SUFFIX}"))

        pairs: list[_Pair] = []
        for img_path in img_paths:
            stem = img_path.name[: -len(_IMG_SUFFIX)]
            city = img_path.parent.name

            train_ids_path = seg_root / city / f"{stem}{_SEG_TRAIN_IDS_SUFFIX}"
            if train_ids_path.exists():
                pairs.append(_Pair(img_path, train_ids_path, seg_needs_conversion=False))
                continue

            label_ids_path = seg_root / city / f"{stem}{_SEG_LABEL_IDS_SUFFIX}"
            if label_ids_path.exists():
                pairs.append(_Pair(img_path, label_ids_path, seg_needs_conversion=True))
                continue

            raise FileNotFoundError(
                f"No matching seg map for {img_path} "
                f"(looked for {train_ids_path.name} and {label_ids_path.name})"
            )
        return pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int) -> Sample:
        pair = self._pairs[index]

        img = cv2.imread(str(pair.img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {pair.img_path}")

        seg = cv2.imread(str(pair.seg_path), cv2.IMREAD_UNCHANGED)
        if seg is None:
            raise FileNotFoundError(f"Failed to read seg map: {pair.seg_path}")
        if pair.seg_needs_conversion:
            seg = convert_label_ids_to_train_ids(seg)

        return {
            "img": img,
            "seg": seg.astype(np.uint8),
            "img_path": str(pair.img_path),
            "seg_path": str(pair.seg_path),
        }

    @property
    def classes(self) -> tuple[str, ...]:
        return CITYSCAPES_CLASSES

    @property
    def palette(self) -> tuple[tuple[int, int, int], ...]:
        return CITYSCAPES_PALETTE


def iterate_batches(
    dataset: CityscapesDataset,
    pipeline: PipelineFn,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
    infinite: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(img_batch [B,3,H,W] float32, seg_batch [B,H,W] int32)`` batches.

    ``pipeline`` is any callable ``(sample, rng) -> (img_chw, seg_hw)``, e.g.
    :class:`gcnet_jax.data.transforms.TrainPipeline`. With ``infinite=True``
    this cycles through the dataset forever (reshuffling each pass when
    ``shuffle`` is set), suitable as an iteration-based training sampler.
    With ``infinite=False`` it stops after one pass, dropping a trailing
    partial batch.
    """
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot iterate over an empty dataset")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    def _epoch_order() -> list[int]:
        order = np.arange(n)
        if shuffle:
            rng.shuffle(order)
        return order.tolist()

    pending = _epoch_order()
    while True:
        while len(pending) < batch_size:
            if not infinite:
                return
            pending.extend(_epoch_order())

        batch_indices, pending = pending[:batch_size], pending[batch_size:]
        imgs = []
        segs = []
        for idx in batch_indices:
            sample = dataset[idx]
            img, seg = pipeline(sample, rng)
            imgs.append(img)
            segs.append(seg)
        yield np.stack(imgs).astype(np.float32), np.stack(segs).astype(np.int32)


def colorize(seg_index_map: np.ndarray) -> np.ndarray:
    """Map an HxW trainId index map to an HxWx3 uint8 RGB image via the palette.

    Pixels outside ``[0, len(palette))`` (e.g. the 255 ignore label) are left
    black.
    """
    palette = np.asarray(CITYSCAPES_PALETTE, dtype=np.uint8)
    h, w = seg_index_map.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (seg_index_map >= 0) & (seg_index_map < len(CITYSCAPES_PALETTE))
    out[valid] = palette[seg_index_map[valid]]
    return out

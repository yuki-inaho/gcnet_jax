"""Tests for gcnet_jax.data.folder (PairedSegmentationDataset, DatasetMeta, colorize_with)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from gcnet_jax.data.cityscapes import iterate_batches
from gcnet_jax.data.folder import DRIVE_META, DatasetMeta, PairedSegmentationDataset, colorize_with
from gcnet_jax.data.transforms import PipelineConfig, ValPipeline

HEIGHT, WIDTH = 24, 32


def _write_pair(
    image_dir,
    mask_dir,
    stem: str,
    mask: np.ndarray,
    mask_stem_suffix: str = "",
) -> None:
    """Write one tiny BGR image plus its label mask, following the stem-pairing convention."""
    img = np.random.default_rng(abs(hash(stem)) % (2**32)).integers(
        0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8
    )
    cv2.imwrite(str(image_dir / f"{stem}.png"), img)
    cv2.imwrite(str(mask_dir / f"{stem}{mask_stem_suffix}.png"), mask)


def _binary_mask(vessel_value: int = 1) -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[HEIGHT // 2 :, :] = vessel_value
    return mask


# --------------------------------------------------------------------------
# Discovery / __getitem__
# --------------------------------------------------------------------------


def test_discovery_count_stems_and_getitem(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    for stem in ("b", "a", "c"):
        _write_pair(image_dir, mask_dir, stem, _binary_mask())

    ds = PairedSegmentationDataset(image_dir, mask_dir, meta=DRIVE_META)
    assert len(ds) == 3
    assert ds.stems == ("a", "b", "c")  # sorted, deterministic

    sample = ds[0]
    assert sample["img"].shape == (HEIGHT, WIDTH, 3)
    assert sample["img"].dtype == np.uint8
    assert sample["seg"].shape == (HEIGHT, WIDTH)
    assert sample["seg"].dtype == np.uint8
    assert sample["img_path"] == str(image_dir / "a.png")
    assert sample["seg_path"] == str(mask_dir / "a.png")

    assert ds.classes == DRIVE_META.classes
    assert ds.palette == DRIVE_META.palette


def test_mask_stem_suffix_pairing(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    for stem in ("01", "02"):
        _write_pair(image_dir, mask_dir, stem, _binary_mask(), mask_stem_suffix="_manual1")

    ds = PairedSegmentationDataset(
        image_dir, mask_dir, meta=DRIVE_META, mask_stem_suffix="_manual1"
    )
    assert len(ds) == 2
    sample = ds[0]
    assert sample["seg_path"] == str(mask_dir / "01_manual1.png")


# --------------------------------------------------------------------------
# binarize_threshold / label validation
# --------------------------------------------------------------------------


def test_binarize_threshold_maps_0_255_to_0_1(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    _write_pair(image_dir, mask_dir, "a", _binary_mask(vessel_value=255))

    ds = PairedSegmentationDataset(
        image_dir, mask_dir, meta=DRIVE_META, binarize_threshold=127
    )
    seg = ds[0]["seg"]
    assert set(np.unique(seg).tolist()) == {0, 1}


def test_unbinarized_0_255_mask_raises_value_error_mentioning_bad_value(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    # Use a meta whose ignore_index is *not* 255, so an un-binarised 0/255 mask
    # (the classic "forgot to binarise" mistake) is actually caught rather than
    # silently treated as an ignore label.
    meta = DatasetMeta(
        classes=("background", "vessel"), palette=((0, 0, 0), (255, 0, 0)), ignore_index=254
    )

    _write_pair(image_dir, mask_dir, "a", _binary_mask(vessel_value=255))

    ds = PairedSegmentationDataset(image_dir, mask_dir, meta=meta)
    with pytest.raises(ValueError, match="255"):
        ds[0]


# --------------------------------------------------------------------------
# Missing pairs / empty directories
# --------------------------------------------------------------------------


def test_missing_mask_raises_file_not_found(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.imwrite(str(image_dir / "a.png"), img)

    with pytest.raises(FileNotFoundError):
        PairedSegmentationDataset(image_dir, mask_dir, meta=DRIVE_META)


def test_empty_image_dir_raises_file_not_found(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        PairedSegmentationDataset(image_dir, mask_dir, meta=DRIVE_META)


# --------------------------------------------------------------------------
# iterate_batches interop (cityscapes.iterate_batches is typed against
# CityscapesDataset but only needs __len__/__getitem__ at runtime)
# --------------------------------------------------------------------------


def test_iterate_batches_works_unchanged_with_paired_dataset(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    for stem in ("a", "b", "c"):
        _write_pair(image_dir, mask_dir, stem, _binary_mask())

    ds = PairedSegmentationDataset(image_dir, mask_dir, meta=DRIVE_META)
    pipeline = ValPipeline(PipelineConfig(scale=(WIDTH, HEIGHT), crop_size=(HEIGHT, WIDTH)))
    rng = np.random.default_rng(0)

    batches = list(
        iterate_batches(ds, pipeline, batch_size=2, rng=rng, shuffle=False, infinite=False)
    )
    assert len(batches) == 1
    imgs, segs = batches[0]
    assert imgs.shape == (2, 3, HEIGHT, WIDTH)
    assert imgs.dtype == np.float32
    assert segs.shape == (2, HEIGHT, WIDTH)
    assert segs.dtype == np.int32


# --------------------------------------------------------------------------
# colorize_with
# --------------------------------------------------------------------------


def test_colorize_with_shape_dtype_and_palette_mapping():
    labels = np.array([[0, 1], [1, DRIVE_META.ignore_index]], dtype=np.uint8)
    rgb = colorize_with(labels, DRIVE_META)

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0, 1], np.array(DRIVE_META.palette[1], dtype=np.uint8))
    np.testing.assert_array_equal(rgb[1, 0], np.array(DRIVE_META.palette[1], dtype=np.uint8))
    np.testing.assert_array_equal(rgb[1, 1], np.array([0, 0, 0], dtype=np.uint8))


# --------------------------------------------------------------------------
# DatasetMeta validation
# --------------------------------------------------------------------------


def test_dataset_meta_rejects_mismatched_palette_length():
    with pytest.raises(ValueError):
        DatasetMeta(classes=("background", "vessel"), palette=((0, 0, 0),))

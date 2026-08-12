"""Tests for gcnet_jax.data.cityscapes and gcnet_jax.data.synthetic."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from gcnet_jax.data.cityscapes import (
    CITYSCAPES_PALETTE,
    CityscapesDataset,
    colorize,
    convert_label_ids_to_train_ids,
    iterate_batches,
)
from gcnet_jax.data.synthetic import make_synthetic_cityscapes
from gcnet_jax.data.transforms import IGNORE_INDEX, PipelineConfig, TrainPipeline, ValPipeline

HEIGHT, WIDTH = 48, 96


@pytest.fixture
def synthetic_root(tmp_path):
    return make_synthetic_cityscapes(
        tmp_path / "cityscapes",
        num_train=6,
        num_val=3,
        height=HEIGHT,
        width=WIDTH,
        seed=0,
    )


# --------------------------------------------------------------------------
# convert_label_ids_to_train_ids
# --------------------------------------------------------------------------


def test_convert_label_ids_to_train_ids_known_values():
    raw = np.array([7, 8, 26, 0], dtype=np.uint8)
    train_ids = convert_label_ids_to_train_ids(raw)
    np.testing.assert_array_equal(train_ids, np.array([0, 1, 13, 255], dtype=np.uint8))


# --------------------------------------------------------------------------
# CityscapesDataset discovery / __getitem__
# --------------------------------------------------------------------------


def test_dataset_discovery_count(synthetic_root):
    train_ds = CityscapesDataset(synthetic_root, split="train")
    val_ds = CityscapesDataset(synthetic_root, split="val")
    assert len(train_ds) == 6
    assert len(val_ds) == 3


def test_dataset_getitem_shapes_and_dtypes(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    sample = ds[0]

    assert sample["img"].shape == (HEIGHT, WIDTH, 3)
    assert sample["img"].dtype == np.uint8
    assert sample["seg"].shape == (HEIGHT, WIDTH)
    assert sample["seg"].dtype == np.uint8
    assert sample["img_path"].endswith("_leftImg8bit.png")
    assert sample["seg_path"].endswith("_gtFine_labelTrainIds.png")

    # Labels are a handful of real trainIds plus the 255 ignore rectangle
    # (i.e. the synthetic label map is not degenerate/constant).
    unique_labels = np.unique(sample["seg"])
    assert len(unique_labels) > 1
    assert unique_labels.max() in (IGNORE_INDEX, *range(19))


def test_dataset_classes_and_palette(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    assert len(ds.classes) == 19
    assert len(ds.palette) == 19
    assert ds.palette == CITYSCAPES_PALETTE


# --------------------------------------------------------------------------
# iterate_batches
# --------------------------------------------------------------------------


def test_iterate_batches_train_pipeline_shapes(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    config = PipelineConfig(
        scale=(WIDTH, HEIGHT),
        ratio_range=(0.9, 1.1),
        crop_size=(32, 32),
        cat_max_ratio=0.75,
    )
    pipeline = TrainPipeline(config)
    rng = np.random.default_rng(42)

    batches = list(
        itertools.islice(iterate_batches(ds, pipeline, batch_size=2, rng=rng, shuffle=True), 3)
    )
    assert len(batches) == 3
    for imgs, segs in batches:
        assert imgs.shape == (2, 3, 32, 32)
        assert imgs.dtype == np.float32
        assert segs.shape == (2, 32, 32)
        assert segs.dtype == np.int32


def test_iterate_batches_finite_drops_partial_last_batch(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="val")  # 3 samples
    pipeline = ValPipeline(PipelineConfig(scale=(WIDTH, HEIGHT)))
    rng = np.random.default_rng(0)

    batches = list(
        iterate_batches(ds, pipeline, batch_size=2, rng=rng, shuffle=False, infinite=False)
    )
    # 3 samples, batch_size=2 -> exactly one full batch, trailing single sample dropped.
    assert len(batches) == 1
    imgs, segs = batches[0]
    assert imgs.shape[0] == 2
    assert segs.shape[0] == 2


def test_iterate_batches_infinite_wraps_around(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="val")  # 3 samples
    pipeline = ValPipeline(PipelineConfig(scale=(WIDTH, HEIGHT)))
    rng = np.random.default_rng(0)

    # batch_size larger than the dataset forces at least one wrap-around.
    batches = list(
        itertools.islice(
            iterate_batches(ds, pipeline, batch_size=5, rng=rng, shuffle=True, infinite=True), 4
        )
    )
    assert len(batches) == 4
    for imgs, segs in batches:
        assert imgs.shape[0] == 5
        assert segs.shape[0] == 5


# --------------------------------------------------------------------------
# colorize
# --------------------------------------------------------------------------


def test_colorize_shape_dtype_and_palette_mapping():
    seg = np.array([[0, 1], [13, IGNORE_INDEX]], dtype=np.uint8)
    rgb = colorize(seg)

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0, 0], np.array(CITYSCAPES_PALETTE[0], dtype=np.uint8))
    np.testing.assert_array_equal(rgb[0, 1], np.array(CITYSCAPES_PALETTE[1], dtype=np.uint8))
    np.testing.assert_array_equal(rgb[1, 0], np.array(CITYSCAPES_PALETTE[13], dtype=np.uint8))
    np.testing.assert_array_equal(rgb[1, 1], np.array([0, 0, 0], dtype=np.uint8))

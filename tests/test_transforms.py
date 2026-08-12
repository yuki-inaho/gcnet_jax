"""Tests for gcnet_jax.data.transforms against mmcv/mmseg semantics."""

from __future__ import annotations

import numpy as np
import pytest

from gcnet_jax.data.transforms import (
    IGNORE_INDEX,
    PhotoMetricDistortion,
    RandomCrop,
    RandomFlip,
    RandomResize,
    Resize,
    normalize_and_pad,
    rescale_size,
)


def _make_sample(height: int, width: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    seg = rng.integers(0, 19, size=(height, width), dtype=np.uint8)
    return {"img": img, "seg": seg}


# --------------------------------------------------------------------------
# rescale_size / Resize
# --------------------------------------------------------------------------


def test_rescale_size_no_op_when_already_within_scale():
    # 1024x2048 (HxW) input, scale=(2048, 1024): longest edge <= 2048, shortest <= 1024.
    # scale_factor = min(2048/2048, 1024/1024) = 1 -> unchanged size.
    new_size = rescale_size(old_size=(2048, 1024), scale=(2048, 1024))
    assert new_size == (2048, 1024)


def test_rescale_size_downscales_to_fit_both_bounds():
    # 2048x4096 (HxW) input, scale=(2048, 1024).
    # scale_factor = min(2048/4096, 1024/2048) = 0.5 -> 1024x2048.
    new_size = rescale_size(old_size=(4096, 2048), scale=(2048, 1024))
    assert new_size == (2048, 1024)


def test_rescale_size_long_edge_binds():
    # A very wide image: short edge already within bound, long edge does not fit.
    # old_size (w, h) = (4000, 500), scale = (2048, 1024).
    # scale_factor = min(2048/4000, 1024/500) = min(0.512, 2.048) = 0.512
    new_size, factor = rescale_size(old_size=(4000, 500), scale=(2048, 1024), return_scale=True)
    expected_factor = min(2048 / 4000, 1024 / 500)
    assert factor == pytest.approx(expected_factor)
    assert new_size == (int(4000 * expected_factor + 0.5), int(500 * expected_factor + 0.5))


def test_resize_keep_ratio_matches_rescale_size():
    sample = _make_sample(1024, 2048)
    out = Resize(scale=(2048, 1024), keep_ratio=True)(sample)
    assert out["img"].shape[:2] == (1024, 2048)
    assert out["seg"].shape == (1024, 2048)


# --------------------------------------------------------------------------
# RandomResize
# --------------------------------------------------------------------------


def test_random_resize_respects_ratio_range():
    scale = (2048, 1024)
    ratio_range = (0.5, 2.0)
    sample = _make_sample(1024, 2048)

    for seed in range(10):
        rng = np.random.default_rng(seed)
        out = RandomResize(scale=scale, ratio_range=ratio_range, keep_ratio=True)(sample, rng)

        # Recompute the expected sampled scale from an independent Generator
        # seeded identically, replicating mmcv's _random_sample_ratio math.
        ref_rng = np.random.default_rng(seed)
        ratio = float(ref_rng.random()) * (ratio_range[1] - ratio_range[0]) + ratio_range[0]
        sampled_scale = (int(scale[0] * ratio), int(scale[1] * ratio))
        expected_size = rescale_size(old_size=(2048, 1024), scale=sampled_scale)

        assert out["img"].shape[:2] == (expected_size[1], expected_size[0])
        # The achieved scale factor must lie within [min(ratio_range), max(ratio_range)]
        # of the base scale (up to keep-ratio rounding).
        h_scale = out["img"].shape[0] / 1024
        assert ratio_range[0] - 0.05 <= h_scale <= ratio_range[1] + 0.05


# --------------------------------------------------------------------------
# RandomCrop
# --------------------------------------------------------------------------


def test_random_crop_returns_exact_crop_size():
    sample = _make_sample(300, 300)
    crop = RandomCrop(crop_size=(128, 96), cat_max_ratio=1.0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        out = crop(sample, rng)
        assert out["img"].shape[:2] == (128, 96)
        assert out["seg"].shape == (128, 96)


def test_random_crop_honours_cat_max_ratio():
    # 110x100 image: rows 0-74 are label 0, rows 75-109 are label 1.
    # A crop starting at offset_h=0 (rows 0-99) has ratio exactly 0.75 (not < 0.75) -> rejected.
    # A crop starting at offset_h=10 (rows 10-109) has ratio 0.65 -> accepted.
    height, width = 110, 100
    seg = np.zeros((height, width), dtype=np.uint8)
    seg[75:, :] = 1
    img = np.zeros((height, width, 3), dtype=np.uint8)
    sample = {"img": img, "seg": seg}

    crop = RandomCrop(crop_size=(100, 100), cat_max_ratio=0.75)
    original_gen = crop._generate_crop_bbox
    call_count = 0

    def counting_gen(img_, rng_):
        nonlocal call_count
        call_count += 1
        return original_gen(img_, rng_)

    crop._generate_crop_bbox = counting_gen

    exercised_early_accept = False
    for seed in range(50):
        call_count = 0
        rng = np.random.default_rng(seed)
        bbox = crop._crop_bbox(sample, rng)
        y1, y2, x1, x2 = bbox
        assert (y2 - y1, x2 - x1) == (100, 100)

        seg_crop = seg[y1:y2, x1:x2]
        labels, counts = np.unique(seg_crop, return_counts=True)
        ratio = counts.max() / counts.sum()

        if call_count <= 10:
            # Accepted before exhausting retries: must satisfy the official condition.
            exercised_early_accept = True
            assert len(counts) > 1
            assert ratio < 0.75

    assert exercised_early_accept, "expected at least one seed to find a passing crop"


# --------------------------------------------------------------------------
# RandomFlip
# --------------------------------------------------------------------------


def test_random_flip_deterministic_given_seed():
    sample = _make_sample(16, 20)

    rng1 = np.random.default_rng(123)
    out1 = RandomFlip(prob=0.5, direction="horizontal")(sample, rng1)

    rng2 = np.random.default_rng(123)
    out2 = RandomFlip(prob=0.5, direction="horizontal")(sample, rng2)

    np.testing.assert_array_equal(out1["img"], out2["img"])
    np.testing.assert_array_equal(out1["seg"], out2["seg"])


def test_random_flip_prob_one_always_flips():
    sample = _make_sample(8, 10)
    rng = np.random.default_rng(0)
    out = RandomFlip(prob=1.0, direction="horizontal")(sample, rng)
    np.testing.assert_array_equal(out["img"], np.flip(sample["img"], axis=1))
    np.testing.assert_array_equal(out["seg"], np.flip(sample["seg"], axis=1))


def test_random_flip_prob_zero_never_flips():
    sample = _make_sample(8, 10)
    rng = np.random.default_rng(0)
    out = RandomFlip(prob=0.0, direction="horizontal")(sample, rng)
    np.testing.assert_array_equal(out["img"], sample["img"])
    np.testing.assert_array_equal(out["seg"], sample["seg"])


# --------------------------------------------------------------------------
# PhotoMetricDistortion
# --------------------------------------------------------------------------


def test_photometric_distortion_keeps_uint8_range():
    sample = _make_sample(32, 32)
    distortion = PhotoMetricDistortion()
    for seed in range(10):
        rng = np.random.default_rng(seed)
        out = distortion(sample, rng)
        assert out["img"].dtype == np.uint8
        assert out["img"].min() >= 0
        assert out["img"].max() <= 255
        assert out["img"].shape == sample["img"].shape


def test_photometric_distortion_identity_when_neutralised():
    # All deltas/ranges neutralised: brightness beta in [0,0], contrast/saturation
    # alpha == 1, hue delta == 0. The BGR->HSV->BGR round trip (cv2) is not
    # bit-exact even at alpha=1/delta=0 due to 8-bit quantization, so we allow a
    # small tolerance rather than requiring bitwise equality.
    sample = _make_sample(32, 32)
    distortion = PhotoMetricDistortion(
        brightness_delta=0,
        contrast_range=(1.0, 1.0),
        saturation_range=(1.0, 1.0),
        hue_delta=0,
    )
    for seed in range(20):
        rng = np.random.default_rng(seed)
        out = distortion(sample, rng)
        diff = np.abs(out["img"].astype(np.int32) - sample["img"].astype(np.int32))
        assert diff.max() <= 8


# --------------------------------------------------------------------------
# normalize_and_pad
# --------------------------------------------------------------------------


def test_normalize_and_pad_shape_dtype_and_padding():
    height, width = 20, 30
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Distinct per-channel constants to check RGB/BGR ordering explicitly.
    img[:, :, 0] = 10  # B
    img[:, :, 1] = 20  # G
    img[:, :, 2] = 30  # R
    seg = np.full((height, width), 5, dtype=np.uint8)

    mean = (100.0, 110.0, 120.0)  # applied in R, G, B order (post bgr_to_rgb swap)
    std = (1.0, 1.0, 1.0)

    target_size = (32, 40)  # (H, W), larger than the source -> bottom/right padding.
    img_chw, seg_hw = normalize_and_pad(
        img, seg, target_size, mean, std, bgr_to_rgb=True, pad_val=0.0, seg_pad_val=IGNORE_INDEX
    )

    assert img_chw.shape == (3, 32, 40)
    assert img_chw.dtype == np.float32
    assert seg_hw is not None
    assert seg_hw.shape == (32, 40)
    assert seg_hw.dtype == np.int32

    # Unpadded region: after BGR->RGB swap, channel 0 is R (=30), channel 1 is G (=20),
    # channel 2 is B (=10); normalized by (value - mean) / std.
    assert img_chw[0, 0, 0] == pytest.approx((30.0 - 100.0) / 1.0)
    assert img_chw[1, 0, 0] == pytest.approx((20.0 - 110.0) / 1.0)
    assert img_chw[2, 0, 0] == pytest.approx((10.0 - 120.0) / 1.0)

    # Padded region (bottom/right) uses pad_val / seg_pad_val.
    assert np.all(img_chw[:, height:, :] == 0.0)
    assert np.all(img_chw[:, :, width:] == 0.0)
    assert np.all(seg_hw[height:, :] == IGNORE_INDEX)
    assert np.all(seg_hw[:, width:] == IGNORE_INDEX)
    assert np.all(seg_hw[:height, :width] == 5)


def test_normalize_and_pad_no_padding_when_size_is_none():
    height, width = 17, 23
    img = np.zeros((height, width, 3), dtype=np.uint8)
    seg = np.zeros((height, width), dtype=np.uint8)
    mean = (123.675, 116.28, 103.53)
    std = (58.395, 57.12, 57.375)

    img_chw, seg_hw = normalize_and_pad(img, seg, None, mean, std)
    assert img_chw.shape == (3, height, width)
    assert seg_hw.shape == (height, width)

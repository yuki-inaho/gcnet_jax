"""Tests for gcnet_jax.data.loader (CachedDataset, prefetch, build_batches)."""

from __future__ import annotations

import itertools
import threading
import time

import numpy as np
import pytest

from gcnet_jax.data.cityscapes import CityscapesDataset, iterate_batches
from gcnet_jax.data.loader import CachedDataset, benchmark_loader, build_batches, prefetch
from gcnet_jax.data.synthetic import make_synthetic_cityscapes
from gcnet_jax.data.transforms import PipelineConfig, TrainPipeline, ValPipeline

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


def _pipeline_config() -> PipelineConfig:
    return PipelineConfig(
        scale=(WIDTH, HEIGHT),
        ratio_range=(0.9, 1.1),
        crop_size=(32, 32),
        cat_max_ratio=0.75,
    )


# --------------------------------------------------------------------------
# build_batches: shapes/dtypes match iterate_batches
# --------------------------------------------------------------------------


def test_build_batches_shapes_and_dtypes_match_iterate_batches(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    pipeline = TrainPipeline(_pipeline_config())

    rng = np.random.default_rng(42)
    reference = list(
        itertools.islice(iterate_batches(ds, pipeline, batch_size=2, rng=rng, shuffle=True), 3)
    )

    batches = list(itertools.islice(build_batches(ds, pipeline, batch_size=2, seed=42), 3))
    assert len(batches) == len(reference) == 3
    for (imgs, segs), (ref_imgs, ref_segs) in zip(batches, reference, strict=True):
        assert imgs.shape == ref_imgs.shape == (2, 3, 32, 32)
        assert imgs.dtype == ref_imgs.dtype == np.float32
        assert segs.shape == ref_segs.shape == (2, 32, 32)
        assert segs.dtype == ref_segs.dtype == np.int32


# --------------------------------------------------------------------------
# build_batches: workers=0 vs workers=4 bit-identical determinism
# --------------------------------------------------------------------------


def test_build_batches_deterministic_across_worker_counts(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    pipeline = TrainPipeline(_pipeline_config())

    def _first_batches(workers: int) -> list[tuple[np.ndarray, np.ndarray]]:
        gen = build_batches(
            ds, pipeline, batch_size=2, seed=7, workers=workers, prefetch_size=0
        )
        return list(itertools.islice(gen, 3))

    single = _first_batches(0)
    threaded = _first_batches(4)

    assert len(single) == len(threaded) == 3
    for (imgs_a, segs_a), (imgs_b, segs_b) in zip(single, threaded, strict=True):
        np.testing.assert_array_equal(imgs_a, imgs_b)
        np.testing.assert_array_equal(segs_a, segs_b)


def test_build_batches_same_seed_reproducible_different_seed_differs(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    pipeline = TrainPipeline(_pipeline_config())

    def _first_batch(seed: int) -> tuple[np.ndarray, np.ndarray]:
        gen = build_batches(ds, pipeline, batch_size=2, seed=seed, prefetch_size=0)
        return next(gen)

    imgs_a, segs_a = _first_batch(123)
    imgs_b, segs_b = _first_batch(123)
    np.testing.assert_array_equal(imgs_a, imgs_b)
    np.testing.assert_array_equal(segs_a, segs_b)

    imgs_c, _segs_c = _first_batch(456)
    assert not np.array_equal(imgs_a, imgs_c)


# --------------------------------------------------------------------------
# build_batches: infinite=False drops the trailing partial batch
# --------------------------------------------------------------------------


def test_build_batches_finite_drops_partial_last_batch(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="val")  # 3 samples
    pipeline = ValPipeline(PipelineConfig(scale=(WIDTH, HEIGHT)))

    batches = list(
        build_batches(
            ds, pipeline, batch_size=2, shuffle=False, infinite=False, prefetch_size=0
        )
    )
    assert len(batches) == 1
    imgs, segs = batches[0]
    assert imgs.shape[0] == 2
    assert segs.shape[0] == 2


# --------------------------------------------------------------------------
# CachedDataset
# --------------------------------------------------------------------------


def test_cached_dataset_returns_copies_and_reports_cached_count(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    cached = CachedDataset(ds)

    first = cached[0]
    first["img"][0, 0, 0] = 255
    first["seg"][0, 0] = 254

    second = cached[0]
    assert second["img"][0, 0, 0] != 255
    assert second["seg"][0, 0] != 254

    assert cached.cached_count == 1
    assert cached.cached_bytes == int(second["img"].nbytes) + int(second["seg"].nbytes)

    # A second distinct index adds to the cache.
    cached[1]
    assert cached.cached_count == 2


def test_cached_dataset_matches_wrapped_dataset_values(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    cached = CachedDataset(ds)

    for index in range(len(ds)):
        raw = ds[index]
        got = cached[index]
        np.testing.assert_array_equal(raw["img"], got["img"])
        np.testing.assert_array_equal(raw["seg"], got["seg"])


def test_cached_dataset_warm_populates_cache_eagerly(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")  # 6 samples
    cached = CachedDataset(ds, warm=True)
    assert cached.cached_count == 6


# --------------------------------------------------------------------------
# CachedDataset: max_bytes budget
# --------------------------------------------------------------------------


def test_cached_dataset_respects_max_bytes_budget(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")  # 6 samples
    sample0 = ds[0]
    one_sample_bytes = int(sample0["img"].nbytes) + int(sample0["seg"].nbytes)

    # Budget for a bit more than one sample, but well under two.
    cached = CachedDataset(ds, max_bytes=int(one_sample_bytes * 1.5))

    for index in range(len(ds)):
        got = cached[index]
        raw = ds[index]
        np.testing.assert_array_equal(raw["img"], got["img"])
        np.testing.assert_array_equal(raw["seg"], got["seg"])

    assert cached.cached_count == 1
    assert cached.cached_bytes <= int(one_sample_bytes * 1.5)


def test_cached_dataset_zero_max_bytes_never_caches(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    cached = CachedDataset(ds, max_bytes=0)

    for index in range(len(ds)):
        got = cached[index]
        raw = ds[index]
        np.testing.assert_array_equal(raw["img"], got["img"])

    assert cached.cached_count == 0
    assert cached.cached_bytes == 0


# --------------------------------------------------------------------------
# prefetch
# --------------------------------------------------------------------------


def test_prefetch_yields_same_sequence_as_finite_iterator():
    source = list(range(20))
    assert list(prefetch(iter(source), buffer_size=3)) == source


def test_prefetch_reraises_worker_exception_in_consumer():
    def _raising():
        yield 1
        yield 2
        raise RuntimeError("boom")

    out = []
    with pytest.raises(RuntimeError, match="boom"):
        for item in prefetch(_raising(), buffer_size=2):
            out.append(item)
    assert out == [1, 2]


def test_prefetch_does_not_leak_thread_on_early_stop():
    def _infinite():
        i = 0
        while True:
            yield i
            i += 1

    before = threading.active_count()
    gen = prefetch(_infinite(), buffer_size=3)
    next(gen)
    next(gen)
    gen.close()
    # Give the background thread a moment to actually exit after close().
    deadline = time.time() + 5.0
    while threading.active_count() > before and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() <= before


def test_prefetch_works_with_infinite_iterator():
    def _infinite():
        i = 0
        while True:
            yield i
            i += 1

    gen = prefetch(_infinite(), buffer_size=3)
    first_ten = list(itertools.islice(gen, 10))
    assert first_ten == list(range(10))
    gen.close()


# --------------------------------------------------------------------------
# build_batches + prefetch / CachedDataset integration
# --------------------------------------------------------------------------


def test_build_batches_with_prefetch_and_cached_dataset(synthetic_root):
    ds = CachedDataset(CityscapesDataset(synthetic_root, split="train"), warm=True)
    pipeline = TrainPipeline(_pipeline_config())

    gen = build_batches(ds, pipeline, batch_size=2, seed=0, workers=2, prefetch_size=2)
    batches = list(itertools.islice(gen, 4))
    assert len(batches) == 4
    for imgs, segs in batches:
        assert imgs.shape == (2, 3, 32, 32)
        assert segs.shape == (2, 32, 32)


# --------------------------------------------------------------------------
# benchmark_loader
# --------------------------------------------------------------------------


def test_benchmark_loader_returns_expected_keys(synthetic_root):
    ds = CityscapesDataset(synthetic_root, split="train")
    pipeline = TrainPipeline(_pipeline_config())

    result = benchmark_loader(ds, pipeline, batch_size=2, iters=3, warmup=1, prefetch_size=0)
    assert set(result) == {"ms_per_batch", "ms_per_sample", "samples_per_s"}
    assert result["ms_per_batch"] > 0
    assert result["ms_per_sample"] == pytest.approx(result["ms_per_batch"] / 2)
    assert result["samples_per_s"] > 0

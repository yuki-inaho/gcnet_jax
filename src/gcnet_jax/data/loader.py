"""Fast data loading: in-memory sample cache, background prefetch, threaded batching.

``CityscapesDataset.__getitem__``/``PairedSegmentationDataset.__getitem__`` both do a
synchronous ``cv2.imread`` from disk, and ``cityscapes.iterate_batches`` builds every
batch on the calling thread with no overlap against the GPU step. On small/medium
datasets (e.g. DRIVE, or Cityscapes once the working set fits in RAM) this makes the
data pipeline the training bottleneck. This module adds three independent, composable
pieces to close that gap without touching the pipeline semantics in ``transforms.py``:

* :class:`CachedDataset` -- read each sample from disk at most once.
* :func:`prefetch` -- run an iterator on a background thread with a bounded read-ahead
  buffer, so batch preparation overlaps with the training step.
* :func:`build_batches` -- ``iterate_batches``-compatible entry point that optionally
  parallelises the per-sample pipeline work across threads (``workers``) and wraps the
  result in :func:`prefetch`.

All three are opt-in: passing ``workers=0, prefetch_size=0`` and an un-cached dataset
to :func:`build_batches` reproduces ``iterate_batches``'s per-batch cost, just with a
self-consistent (rather than shared-stream) RNG discipline -- see :func:`build_batches`.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np

from gcnet_jax.data.cityscapes import PipelineFn
from gcnet_jax.data.transforms import Sample

__all__ = ["CachedDataset", "build_batches", "benchmark_loader", "prefetch"]


class _Dataset(Protocol):
    """Structural type matching ``CityscapesDataset``/``PairedSegmentationDataset``."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Sample: ...


# --------------------------------------------------------------------------
# CachedDataset
# --------------------------------------------------------------------------


def _copy_sample(sample: Sample) -> Sample:
    """Copy the mutable array fields; every ``transforms.py`` op may mutate in place.

    ``PhotoMetricDistortion`` in particular can return the exact same ``img`` array
    object it was given (e.g. ``np.ascontiguousarray`` on an already-contiguous crop
    is a no-op), so handing out a shared array here would let one pipeline call's
    in-place edits corrupt every other sample that came from the same cache slot.
    """
    out = dict(sample)
    out["img"] = sample["img"].copy()
    seg = sample.get("seg")
    if seg is not None:
        out["seg"] = seg.copy()
    return out


class CachedDataset:
    """Wrap a dataset so each decoded sample is read from disk at most once.

    Caching stops once the accumulated ``img.nbytes + seg.nbytes`` across cached
    samples would exceed ``max_bytes``; samples beyond that budget fall through to
    the wrapped dataset on every access (so wrapping e.g. full Cityscapes, whose
    2975 images don't fit in a couple of GB, degrades to "no caching" instead of
    exhausting memory).

    Thread-safe (guarded by a single ``threading.Lock``), since :func:`build_batches`
    may call ``__getitem__`` concurrently from several worker threads.
    """

    def __init__(self, dataset: _Dataset, *, max_bytes: int = 2 << 30, warm: bool = False) -> None:
        self._dataset = dataset
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._cache: dict[int, Sample] = {}
        self._cached_bytes = 0
        if warm:
            for index in range(len(dataset)):
                self[index]

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Sample:
        with self._lock:
            cached = self._cache.get(index)
        if cached is not None:
            return _copy_sample(cached)

        sample = self._dataset[index]
        nbytes = int(sample["img"].nbytes) + int(sample["seg"].nbytes)
        with self._lock:
            if index not in self._cache and self._cached_bytes + nbytes <= self._max_bytes:
                self._cache[index] = sample
                self._cached_bytes += nbytes
        return _copy_sample(sample)

    @property
    def cached_count(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return self._cached_bytes


# --------------------------------------------------------------------------
# prefetch
# --------------------------------------------------------------------------


class _Sentinel:
    """Marks normal exhaustion of the wrapped iterator."""


class _Error:
    """Carries an exception raised inside the wrapped iterator to the consumer."""

    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


_SENTINEL = _Sentinel()


def prefetch[T](iterator: Iterator[T], buffer_size: int = 3) -> Iterator[T]:
    """Run ``iterator`` on a background daemon thread, keeping up to ``buffer_size``
    items ready in a queue.

    Lets slow CPU-bound work (e.g. image decode + augmentation) overlap with whatever
    the consumer does with each item (e.g. a GPU training step). Works with an
    infinite ``iterator``. An exception raised while producing an item is captured on
    the background thread and re-raised from the consumer's ``next()`` call, instead
    of being silently dropped. If the consumer stops early (``break``, or this
    generator is closed/garbage-collected), the background thread observes that and
    exits -- it is never leaked.
    """
    if buffer_size < 1:
        raise ValueError("buffer_size must be >= 1")

    q: queue.Queue[T | _Sentinel | _Error] = queue.Queue(maxsize=buffer_size)
    stop_event = threading.Event()

    def _worker() -> None:
        try:
            for item in iterator:
                if stop_event.is_set():
                    return
                q.put(item)
            if not stop_event.is_set():
                q.put(_SENTINEL)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer side
            if not stop_event.is_set():
                q.put(_Error(exc))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    try:
        while True:
            item = q.get()
            if isinstance(item, _Sentinel):
                return
            if isinstance(item, _Error):
                raise item.exc
            yield item
    finally:
        # Unblock a worker possibly stuck in q.put() (queue full, consumer stopped
        # early) so it can observe stop_event on its next loop iteration and exit.
        stop_event.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=5.0)


# --------------------------------------------------------------------------
# build_batches
# --------------------------------------------------------------------------


def _sample_rng(seed: int, sample_id: int) -> np.random.Generator:
    """Deterministic per-sample RNG, independent of thread scheduling order.

    A pure function of ``(seed, sample_id)`` -- unlike a single shared
    ``numpy.random.Generator`` (what ``iterate_batches`` uses), this can be computed
    on any thread in any order and always yields the same stream for a given sample,
    which is what makes ``build_batches`` self-consistent across ``workers`` values.
    """
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(sample_id,)))


def _shuffle_rng(seed: int) -> np.random.Generator:
    """Epoch-order RNG, drawn from the same entropy but a distinct (root) stream.

    A ``SeedSequence`` with no ``spawn_key`` is an independent stream from every
    ``spawn_key=(sample_id,)`` child spawned from the same entropy, so this never
    collides with :func:`_sample_rng`.
    """
    return np.random.default_rng(np.random.SeedSequence(entropy=seed))


def build_batches(
    dataset: _Dataset,
    pipeline: PipelineFn,
    batch_size: int,
    *,
    seed: int = 0,
    shuffle: bool = True,
    infinite: bool = True,
    workers: int = 0,
    prefetch_size: int = 3,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """``iterate_batches``-compatible loader with optional threading and prefetch.

    Yields ``(img_batch [B,3,H,W] float32, seg_batch [B,H,W] int32)``, exactly like
    ``gcnet_jax.data.cityscapes.iterate_batches``. ``workers=0`` runs the pipeline for
    every sample of a batch on the calling thread (as ``iterate_batches`` does);
    ``workers>0`` fans them out across a ``ThreadPoolExecutor`` (useful with
    ``dataset=CachedDataset(...)`` or an I/O-bound wrapped dataset, since ``cv2``
    releases the GIL). ``prefetch_size>0`` additionally runs the whole batch-building
    generator on a background thread via :func:`prefetch`, so the *next* batch is
    being prepared while the caller consumes the current one; ``prefetch_size=0``
    disables that.

    Determinism: the output does *not* depend on ``workers`` -- see :func:`_sample_rng`.
    It *does* depend on ``seed`` (as expected) and is reproducible: the same ``seed``
    always yields the same sequence of batches. This intentionally does not reproduce
    ``iterate_batches``'s exact RNG stream (a single shared ``Generator``); it is a
    different, self-consistent scheme.
    """
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot iterate over an empty dataset")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    def _process(idx: int, sample_id: int) -> tuple[np.ndarray, np.ndarray]:
        rng = _sample_rng(seed, sample_id)
        sample = dataset[idx]
        return pipeline(sample, rng)

    def _batches() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        shuffle_rng = _shuffle_rng(seed)
        counter = 0

        def _epoch_order() -> list[int]:
            order = np.arange(n)
            if shuffle:
                shuffle_rng.shuffle(order)
            return order.tolist()

        pending = _epoch_order()
        executor = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
        try:
            while True:
                while len(pending) < batch_size:
                    if not infinite:
                        return
                    pending.extend(_epoch_order())

                batch_indices, pending = pending[:batch_size], pending[batch_size:]
                sample_ids = range(counter, counter + len(batch_indices))
                counter += len(batch_indices)

                if executor is None:
                    results = [
                        _process(idx, sid)
                        for idx, sid in zip(batch_indices, sample_ids, strict=True)
                    ]
                else:
                    # executor.map preserves argument order in its output, regardless
                    # of which worker finishes first, so this matches workers=0.
                    results = list(executor.map(_process, batch_indices, sample_ids))

                imgs = [r[0] for r in results]
                segs = [r[1] for r in results]
                yield np.stack(imgs).astype(np.float32), np.stack(segs).astype(np.int32)
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

    batches: Iterator[tuple[np.ndarray, np.ndarray]] = _batches()
    if prefetch_size > 0:
        batches = prefetch(batches, buffer_size=prefetch_size)
    return batches


# --------------------------------------------------------------------------
# benchmark_loader
# --------------------------------------------------------------------------


def benchmark_loader(
    dataset: _Dataset,
    pipeline: PipelineFn,
    batch_size: int,
    *,
    iters: int = 30,
    warmup: int = 3,
    **kwargs: Any,
) -> dict[str, float]:
    """Measure steady-state :func:`build_batches` throughput over ``iters`` batches.

    ``warmup`` batches are drawn and discarded first, so thread-pool/prefetch-thread
    startup cost doesn't pollute the measurement. ``**kwargs`` (``seed``, ``shuffle``,
    ``workers``, ``prefetch_size``, ...) are forwarded to :func:`build_batches`.
    """
    kwargs.setdefault("infinite", True)
    batches = build_batches(dataset, pipeline, batch_size, **kwargs)
    try:
        for _ in range(warmup):
            next(batches)

        started = time.perf_counter()
        for _ in range(iters):
            next(batches)
        elapsed = time.perf_counter() - started
    finally:
        close = getattr(batches, "close", None)
        if close is not None:
            close()

    ms_per_batch = elapsed / iters * 1000
    return {
        "ms_per_batch": ms_per_batch,
        "ms_per_sample": ms_per_batch / batch_size,
        "samples_per_s": batch_size * iters / elapsed,
    }

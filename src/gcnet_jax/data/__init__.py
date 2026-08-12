"""Dependency-free (no mmcv/mmengine/mmseg) Cityscapes data pipeline for GCNet-JAX."""

from __future__ import annotations

from gcnet_jax.data.cityscapes import (
    CITYSCAPES_CLASSES,
    CITYSCAPES_PALETTE,
    LABEL_ID_TO_TRAIN_ID,
    CityscapesDataset,
    PipelineFn,
    colorize,
    convert_label_ids_to_train_ids,
    iterate_batches,
)
from gcnet_jax.data.folder import (
    DRIVE_META,
    DatasetMeta,
    PairedSegmentationDataset,
    colorize_with,
)
from gcnet_jax.data.loader import (
    CachedDataset,
    benchmark_loader,
    build_batches,
    prefetch,
)
from gcnet_jax.data.synthetic import make_synthetic_cityscapes
from gcnet_jax.data.transforms import (
    IGNORE_INDEX,
    PhotoMetricDistortion,
    PipelineConfig,
    RandomCrop,
    RandomFlip,
    RandomResize,
    Resize,
    Sample,
    TrainPipeline,
    ValPipeline,
    imrescale,
    imresize,
    normalize_and_pad,
    rescale_size,
)

__all__ = [
    "CITYSCAPES_CLASSES",
    "CITYSCAPES_PALETTE",
    "LABEL_ID_TO_TRAIN_ID",
    "CityscapesDataset",
    "PipelineFn",
    "colorize",
    "convert_label_ids_to_train_ids",
    "iterate_batches",
    "DRIVE_META",
    "DatasetMeta",
    "PairedSegmentationDataset",
    "colorize_with",
    "CachedDataset",
    "benchmark_loader",
    "build_batches",
    "prefetch",
    "make_synthetic_cityscapes",
    "IGNORE_INDEX",
    "PhotoMetricDistortion",
    "PipelineConfig",
    "RandomCrop",
    "RandomFlip",
    "RandomResize",
    "Resize",
    "Sample",
    "TrainPipeline",
    "ValPipeline",
    "imrescale",
    "imresize",
    "normalize_and_pad",
    "rescale_size",
]

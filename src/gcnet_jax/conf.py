"""Hydra structured-config schemas for GCNet-JAX training.

``GCNetConfig``/``TrainConfig`` (see :mod:`gcnet_jax.config`) are frozen
dataclasses that use *tuples* for several fields (``num_blocks_per_stage``,
``crop_size``, ``base_scale``, ``ratio_range``, ``class_weight``). OmegaConf's
structured-config support cannot represent tuples, so they are never
registered with Hydra directly. Instead this module defines parallel
Hydra-friendly dataclasses (list-typed) plus explicit converters
(``to_model_config`` / ``to_train_config`` / ``to_pipeline_config``) that build
the real, frozen dataclasses used by the rest of the package.

``DataConf`` additionally captures everything needed to build one of the three
dataset kinds supported by the training CLI (``cityscapes``, ``paired``,
``synthetic``); the actual dataset construction lives in
:mod:`gcnet_jax.cli.train_hydra` since it touches the filesystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, ListConfig, OmegaConf

from .config import CITYSCAPES_CLASS_WEIGHT, GCNetConfig, TrainConfig, get_config
from .data.transforms import PipelineConfig

__all__ = [
    "Config",
    "DataConf",
    "ModelConf",
    "RunConf",
    "TrainConf",
    "register_configs",
    "to_model_config",
    "to_pipeline_config",
    "to_train_config",
]


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------
def _as_container(value: Any) -> Any:
    """Recursively turn an OmegaConf node into plain Python lists/values."""
    if isinstance(value, (ListConfig,)) or OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _as_list(value: Any) -> list:
    return list(_as_container(value))


def _normalise_blocks(raw: Any) -> tuple:
    """Convert a list-of-(int-or-list) ``num_blocks_per_stage`` into nested tuples.

    Re-implements the three lines of ``gcnet_jax.config._normalise_blocks``
    (private there) so this module does not reach into a private symbol.
    """
    blocks = _as_container(raw)
    return tuple(
        tuple(entry) if isinstance(entry, (list, tuple)) else int(entry) for entry in blocks
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class ModelConf:
    """Hydra view of :class:`~gcnet_jax.config.GCNetConfig`.

    When ``variant`` is set (``"s"``/``"m"``/``"l"``), :func:`to_model_config`
    honours the official preset via :func:`~gcnet_jax.config.get_config`
    (only ``num_classes`` may differ). Set ``variant: null`` to build a
    :class:`~gcnet_jax.config.GCNetConfig` from the explicit fields below
    instead (used e.g. to shrink the model for a fast self-test).
    """

    variant: str | None = "s"
    channels: int = 32
    ppm_channels: int = 128
    num_blocks_per_stage: Any = MISSING  # e.g. [4, 4, [5, 4], [5, 4], [2, 2]]
    head_channels: int = 64
    num_classes: int = 19
    in_channels: int = 3
    align_corners: bool = False
    num_3x3_paths: int = 2
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    name: str = "gcnet-s"


def to_model_config(conf: ModelConf) -> GCNetConfig:
    """Build a :class:`~gcnet_jax.config.GCNetConfig` from ``conf``."""
    if conf.variant is not None:
        return get_config(conf.variant, num_classes=conf.num_classes)
    return GCNetConfig(
        channels=conf.channels,
        ppm_channels=conf.ppm_channels,
        num_blocks_per_stage=_normalise_blocks(conf.num_blocks_per_stage),
        head_channels=conf.head_channels,
        num_classes=conf.num_classes,
        in_channels=conf.in_channels,
        align_corners=conf.align_corners,
        num_3x3_paths=conf.num_3x3_paths,
        bn_eps=conf.bn_eps,
        bn_momentum=conf.bn_momentum,
        name=conf.name,
    )


# ---------------------------------------------------------------------------
# Train (mirrors TrainConfig, plus Hydra-only run bookkeeping)
# ---------------------------------------------------------------------------
@dataclass
class TrainConf:
    """Hydra view of :class:`~gcnet_jax.config.TrainConfig`.

    ``crop_size``/``base_scale``/``ratio_range``/``class_weight`` are lists
    here (OmegaConf cannot hold tuples) and converted back by
    :func:`to_train_config`. The pipeline actually used to build batches is
    driven by ``DataConf`` (dataset-specific), not by the fields below; they
    exist so the resulting ``TrainConfig`` -- and its serialised recipe -- is
    complete and matches the non-Hydra CLI's behaviour.
    """

    crop_size: list[int] = field(default_factory=lambda: [1024, 1024])
    base_scale: list[int] = field(default_factory=lambda: [2048, 1024])
    ratio_range: list[float] = field(default_factory=lambda: [0.5, 2.0])
    cat_max_ratio: float = 0.75
    flip_prob: float = 0.5
    photometric_distortion: bool = True

    batch_size: int = 12
    max_iters: int = 120_000
    val_interval: int = 12_000
    log_interval: int = 50
    ckpt_interval: int = 12_000

    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    poly_power: float = 0.9
    min_lr: float = 0.0

    ohem_thresh: float = 0.9
    ohem_min_kept: int = 131_072
    ignore_index: int = 255
    aux_loss_weight: float = 0.4
    main_loss_weight: float = 1.0
    class_weight: list[float] = field(default_factory=lambda: list(CITYSCAPES_CLASS_WEIGHT))

    seed: int = 304
    #: Mirrors ``TrainConfig.conv_impl``; :func:`to_train_config` lets the
    #: caller (``run.conv_impl``) override this, since it is really a
    #: runtime/hardware concern rather than part of the training recipe.
    conv_impl: str = "auto"

    # -- Hydra-only additions, absent from `TrainConfig` --------------------
    work_dir: str = "work_dirs/gcnet"
    resume: str | None = None
    eval_at_end: bool = False


def to_train_config(conf: TrainConf, *, conv_impl: str | None = None) -> TrainConfig:
    """Build a :class:`~gcnet_jax.config.TrainConfig` from ``conf``.

    ``conv_impl``, when given, overrides ``conf.conv_impl`` (this is how
    ``RunConf.conv_impl`` -- an environment concern, e.g. "gemm" on Pascal
    GPUs -- wins over whatever the composed training recipe says).
    """
    return TrainConfig(
        crop_size=tuple(_as_list(conf.crop_size)),
        base_scale=tuple(_as_list(conf.base_scale)),
        ratio_range=tuple(_as_list(conf.ratio_range)),
        cat_max_ratio=conf.cat_max_ratio,
        flip_prob=conf.flip_prob,
        photometric_distortion=conf.photometric_distortion,
        batch_size=conf.batch_size,
        max_iters=conf.max_iters,
        val_interval=conf.val_interval,
        log_interval=conf.log_interval,
        ckpt_interval=conf.ckpt_interval,
        lr=conf.lr,
        momentum=conf.momentum,
        weight_decay=conf.weight_decay,
        poly_power=conf.poly_power,
        min_lr=conf.min_lr,
        ohem_thresh=conf.ohem_thresh,
        ohem_min_kept=conf.ohem_min_kept,
        ignore_index=conf.ignore_index,
        aux_loss_weight=conf.aux_loss_weight,
        main_loss_weight=conf.main_loss_weight,
        class_weight=tuple(_as_list(conf.class_weight)),
        seed=conf.seed,
        conv_impl=conf.conv_impl if conv_impl is None else conv_impl,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class DataConf:
    """Dataset selection + the pipeline hyperparameters shared by every kind.

    ``kind`` selects which dataset factory ``gcnet_jax.cli.train_hydra``
    builds:

    * ``"cityscapes"``: :class:`~gcnet_jax.data.cityscapes.CityscapesDataset`
      rooted at ``root``.
    * ``"paired"``: :class:`~gcnet_jax.data.folder.PairedSegmentationDataset`
      (e.g. DRIVE), using the ``*_image_dir``/``*_mask_dir``/``classes``/
      ``palette`` fields; ``fov_dir`` is only used at evaluation time.
    * ``"synthetic"``: :func:`~gcnet_jax.data.synthetic.make_synthetic_cityscapes`
      writes a throwaway Cityscapes-layout dataset under ``root`` first.
    """

    kind: str = "synthetic"

    # -- cityscapes / synthetic ---------------------------------------------
    root: str | None = None

    # -- paired (e.g. DRIVE) --------------------------------------------------
    train_image_dir: str | None = None
    train_mask_dir: str | None = None
    val_image_dir: str | None = None
    val_mask_dir: str | None = None
    classes: list[str] = field(default_factory=list)
    palette: Any = None  # list[list[int]]; kept as `Any` (nested lists)
    binarize_threshold: int | None = None
    mask_stem_suffix: str = ""
    fov_dir: str | None = None  # evaluation-only field-of-view mask directory

    # -- synthetic ------------------------------------------------------------
    num_train: int = 8
    num_val: int = 4
    height: int = 96
    width: int = 192

    # -- pipeline (shared by every kind) --------------------------------------
    scale: list[int] = field(default_factory=lambda: [2048, 1024])
    ratio_range: list[float] = field(default_factory=lambda: [0.5, 2.0])
    crop_size: list[int] = field(default_factory=lambda: [1024, 1024])
    cat_max_ratio: float = 0.75
    flip_prob: float = 0.5


def to_pipeline_config(conf: DataConf) -> PipelineConfig:
    """Build the :class:`~gcnet_jax.data.transforms.PipelineConfig` shared by
    ``TrainPipeline``/``ValPipeline``, from ``DataConf``'s pipeline fields."""
    return PipelineConfig(
        scale=tuple(_as_list(conf.scale)),
        ratio_range=tuple(_as_list(conf.ratio_range)),
        crop_size=tuple(_as_list(conf.crop_size)),
        cat_max_ratio=conf.cat_max_ratio,
        flip_prob=conf.flip_prob,
    )


# ---------------------------------------------------------------------------
# Run (environment / bookkeeping, not part of the training recipe)
# ---------------------------------------------------------------------------
@dataclass
class RunConf:
    """Environment knobs that are deliberately kept out of ``TrainConf``."""

    seed: int = 304
    #: ``"auto"`` or ``"gemm"``; passed to ``JaxBackend`` (``"gemm"`` avoids
    #: cuDNN entirely, which Pascal GPUs require).
    conv_impl: str = "auto"
    #: Path to an official ``.pth`` or a ``.gcjax.npz``; when set, initial
    #: parameters come from ``gcnet_jax.transfer.transfer_init`` instead of a
    #: fresh random init.
    pretrained: str | None = None
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# Top-level schema
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """The full composed configuration (``model``/``data``/``train``/``run``)."""

    model: ModelConf = field(default_factory=ModelConf)
    data: DataConf = field(default_factory=DataConf)
    train: TrainConf = field(default_factory=TrainConf)
    run: RunConf = field(default_factory=RunConf)


def register_configs() -> None:
    """Register every schema with Hydra's :class:`ConfigStore`.

    Idempotent (``ConfigStore.store`` overwrites the same name), so it is
    safe to call more than once -- e.g. once implicitly at import time here,
    and once more explicitly from a test that wants to be certain the store
    is populated before composing.
    """
    cs = ConfigStore.instance()
    cs.store(name="config_schema", node=Config)
    cs.store(group="model", name="model_schema", node=ModelConf)
    cs.store(group="data", name="data_schema", node=DataConf)


register_configs()

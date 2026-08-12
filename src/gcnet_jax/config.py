"""Model configuration for GCNet (Golden Cudgel Network, CVPR 2025).

The values here mirror the official configuration files of
``github.com/gyyang23/GCNet``:

* ``gcnet-s_4xb3-120k_cityscapes-1024x1024.py``
* ``gcnet-m_4xb3-120k_cityscapes-1024x1024.py``
* ``gcnet-l_4xb3-120k_cityscapes-1024x1024.py``
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = [
    "CITYSCAPES_CLASS_WEIGHT",
    "IMAGENET_MEAN_RGB",
    "IMAGENET_STD_RGB",
    "GCNetConfig",
    "TrainConfig",
    "VARIANTS",
    "get_config",
    "load_config",
]


# ``SegDataPreProcessor`` normalisation constants (RGB order) shared by every
# official GCNet configuration.
IMAGENET_MEAN_RGB: tuple[float, float, float] = (123.675, 116.28, 103.53)
IMAGENET_STD_RGB: tuple[float, float, float] = (58.395, 57.12, 57.375)

# ``class_weight`` of the two ``OhemCrossEntropy`` losses (Cityscapes, 19 classes).
CITYSCAPES_CLASS_WEIGHT: tuple[float, ...] = (
    0.8373, 0.918, 0.866, 1.0345, 1.0166, 0.9969, 0.9754, 1.0489, 0.8786,
    1.0023, 0.9539, 0.9843, 1.1116, 0.9037, 1.0865, 1.0955, 1.0865, 1.1529,
    1.0507,
)


@dataclass(frozen=True, slots=True)
class GCNetConfig:
    """Architecture hyper-parameters.

    Attributes mirror the ``backbone``/``decode_head`` arguments of the official
    config files one-to-one.

    Args:
        channels: Base width ``C`` of the backbone.
        ppm_channels: Branch width of the DAPPM module.
        num_blocks_per_stage: ``[stage2, stage3, stage4, stage5, stage6]`` where
            stages 4-6 carry a ``(semantic, detail)`` pair, exactly like the
            official ``num_blocks_per_stage`` list.
        head_channels: Width of the (auxiliary and main) decode head.
        num_classes: Number of segmentation classes.
        num_3x3_paths: Number of horizontal 3x3 paths inside a ``GCBlock``
            (the paper's ``N``; the official default is 2).
    """

    channels: int = 32
    ppm_channels: int = 128
    num_blocks_per_stage: tuple[int, int, tuple[int, int], tuple[int, int], tuple[int, int]] = (
        4,
        4,
        (5, 4),
        (5, 4),
        (2, 2),
    )
    head_channels: int = 64
    num_classes: int = 19
    in_channels: int = 3
    align_corners: bool = False
    num_3x3_paths: int = 2
    bn_eps: float = 1e-5
    bn_momentum: float = 0.1
    name: str = "gcnet-s"

    def __post_init__(self) -> None:
        if self.num_3x3_paths < 1:
            raise ValueError("num_3x3_paths must be >= 1")
        stages = self.num_blocks_per_stage
        if len(stages) != 5:
            raise ValueError("num_blocks_per_stage must have 5 entries")
        for idx in (2, 3, 4):
            if len(stages[idx]) != 2:  # type: ignore[arg-type]
                raise ValueError(f"num_blocks_per_stage[{idx}] must be a (semantic, detail) pair")
            if min(stages[idx]) < 2:  # type: ignore[type-var]
                raise ValueError(f"num_blocks_per_stage[{idx}] entries must be >= 2")
        if min(stages[0], stages[1]) < 1:  # type: ignore[type-var]
            raise ValueError("stage2/stage3 block counts must be >= 1")

    # -- convenient derived widths -------------------------------------------------
    @property
    def backbone_out_channels(self) -> int:
        """Channel count of the backbone output consumed by the main head."""
        return self.channels * 4

    @property
    def aux_in_channels(self) -> int:
        """Channel count of the ``c4`` feature consumed by the auxiliary head."""
        return self.channels * 2

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def _normalise_blocks(raw: object) -> tuple:
    """Convert a JSON/list ``num_blocks_per_stage`` into the nested tuple form."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 5:
        raise ValueError("num_blocks_per_stage must be a sequence of 5 entries")
    out: list = []
    for entry in raw:
        out.append(tuple(entry) if isinstance(entry, (list, tuple)) else int(entry))
    return tuple(out)


#: Official variants. ``num_blocks_per_stage`` and widths are copied verbatim
#: from the Cityscapes configs of the reference repository.
VARIANTS: dict[str, GCNetConfig] = {
    "s": GCNetConfig(
        channels=32,
        ppm_channels=128,
        num_blocks_per_stage=(4, 4, (5, 4), (5, 4), (2, 2)),
        head_channels=64,
        name="gcnet-s",
    ),
    "m": GCNetConfig(
        channels=64,
        ppm_channels=128,
        num_blocks_per_stage=(4, 4, (5, 4), (5, 4), (2, 2)),
        head_channels=128,
        name="gcnet-m",
    ),
    "l": GCNetConfig(
        channels=64,
        ppm_channels=128,
        num_blocks_per_stage=(5, 5, (5, 5), (5, 5), (3, 3)),
        head_channels=256,
        name="gcnet-l",
    ),
}


def get_config(variant: str, *, num_classes: int = 19) -> GCNetConfig:
    """Return the official configuration of ``variant`` in ``{"s", "m", "l"}``."""
    key = variant.strip().lower().removeprefix("gcnet-")
    if key not in VARIANTS:
        raise KeyError(f"unknown GCNet variant {variant!r}; expected one of {sorted(VARIANTS)}")
    base = VARIANTS[key]
    if num_classes == base.num_classes:
        return base
    return GCNetConfig(
        channels=base.channels,
        ppm_channels=base.ppm_channels,
        num_blocks_per_stage=base.num_blocks_per_stage,
        head_channels=base.head_channels,
        num_classes=num_classes,
        in_channels=base.in_channels,
        align_corners=base.align_corners,
        num_3x3_paths=base.num_3x3_paths,
        bn_eps=base.bn_eps,
        bn_momentum=base.bn_momentum,
        name=base.name,
    )


def load_config(path: str | Path) -> GCNetConfig:
    """Load a :class:`GCNetConfig` from a JSON file written by :meth:`GCNetConfig.to_json`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload["num_blocks_per_stage"] = _normalise_blocks(payload["num_blocks_per_stage"])
    return GCNetConfig(**payload)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Training recipe of the official Cityscapes configs.

    ``batch_size`` is the *global* batch size; the official recipe uses
    ``4 GPUs x 3 images = 12``.
    """

    crop_size: tuple[int, int] = (1024, 1024)
    base_scale: tuple[int, int] = (2048, 1024)
    ratio_range: tuple[float, float] = (0.5, 2.0)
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
    class_weight: tuple[float, ...] = field(default_factory=lambda: CITYSCAPES_CLASS_WEIGHT)

    seed: int = 304

    #: Convolution lowering passed to :class:`~gcnet_jax.backend.JaxBackend`.
    #: ``"gemm"`` avoids cuDNN entirely, which is required on Pascal GPUs.
    conv_impl: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)

"""Static description of the GCNet graph.

This module is the single source of truth for the network topology *and* for
the parameter names.  Every name produced here is byte-identical to the key of
the corresponding entry in the official PyTorch ``state_dict`` of
``github.com/gyyang23/GCNet``, e.g.::

    backbone.stem.0.conv.weight
    backbone.stem.2.path_3x3_1.conv1.bn.running_var
    backbone.spp.scales.3.1.conv.weight
    decode_head.aux_cls_seg_c4.bias

Keeping the names identical makes checkpoint conversion an identity mapping and
turns "is this the same network as the official one?" into a set comparison.

The descriptors are consumed by:

* :mod:`gcnet_jax.params`  - parameter initialisation and shape enumeration
* :mod:`gcnet_jax.model`   - the (backend agnostic) forward pass
* :mod:`gcnet_jax.reparam` - the training-form to deploy-form conversion
* :mod:`gcnet_jax.onnx`    - the ONNX graph builder
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from .config import GCNetConfig

__all__ = [
    "BatchNormSpec",
    "ConvBNSpec",
    "ConvSpec",
    "DAPPMSpec",
    "GCBlockSpec",
    "GCNetStructure",
    "HeadSpec",
    "ScaleSpec",
    "build_structure",
]

Order = Literal["conv_bn_act", "bn_act_conv"]
PoolKind = Literal["none", "average", "global_average"]


@dataclass(frozen=True, slots=True)
class ConvSpec:
    """A bare ``nn.Conv2d`` (no normalisation)."""

    name: str
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    bias: bool = True

    @property
    def weight_key(self) -> str:
        return f"{self.name}.weight"

    @property
    def bias_key(self) -> str | None:
        return f"{self.name}.bias" if self.bias else None

    @property
    def weight_shape(self) -> tuple[int, int, int, int]:
        return (self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)


@dataclass(frozen=True, slots=True)
class BatchNormSpec:
    """A bare ``nn.BatchNorm2d`` (mmcv ``build_norm_layer``)."""

    name: str
    num_features: int

    @property
    def weight_key(self) -> str:
        return f"{self.name}.weight"

    @property
    def bias_key(self) -> str:
        return f"{self.name}.bias"

    @property
    def running_mean_key(self) -> str:
        return f"{self.name}.running_mean"

    @property
    def running_var_key(self) -> str:
        return f"{self.name}.running_var"

    @property
    def num_batches_tracked_key(self) -> str:
        return f"{self.name}.num_batches_tracked"


@dataclass(frozen=True, slots=True)
class ConvBNSpec:
    """An mmcv ``ConvModule`` = conv + BatchNorm (+ optional ReLU).

    ``order`` selects between the default ``('conv', 'norm', 'act')`` layout and
    the ``('norm', 'act', 'conv')`` layout used inside DAPPM.  In the latter the
    BatchNorm operates on ``in_channels``.
    """

    name: str
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    act: bool = True
    order: Order = "conv_bn_act"
    conv_bias: bool = False

    @property
    def conv(self) -> ConvSpec:
        return ConvSpec(
            name=f"{self.name}.conv",
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=self.conv_bias,
        )

    @property
    def bn(self) -> BatchNormSpec:
        features = self.out_channels if self.order == "conv_bn_act" else self.in_channels
        return BatchNormSpec(name=f"{self.name}.bn", num_features=features)


@dataclass(frozen=True, slots=True)
class GCBlockSpec:
    """A ``GCBlock``: ``N`` 3x3 paths + one 1x1 path + an optional identity BN.

    Each path is a *vertical* pair of convolutions (mmcv ``ConvModule`` without
    activation), which is what the paper calls "vertical multi-convolutions";
    the paths themselves are the "horizontal multi-paths".  At inference all of
    them collapse into the single ``reparam_3x3`` convolution.
    """

    name: str
    in_channels: int
    out_channels: int
    stride: int
    act: bool
    num_3x3_paths: int = 2

    @property
    def has_residual(self) -> bool:
        return self.in_channels == self.out_channels and self.stride == 1

    def path_3x3(self, index: int) -> tuple[ConvBNSpec, ConvBNSpec]:
        """``path_3x3_{index+1}``: Conv3x3(stride) -> Conv1x1."""
        prefix = f"{self.name}.path_3x3_{index + 1}"
        first = ConvBNSpec(
            name=f"{prefix}.conv1",
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            act=False,
        )
        second = ConvBNSpec(
            name=f"{prefix}.conv2",
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            act=False,
        )
        return first, second

    @property
    def path_1x1(self) -> tuple[ConvBNSpec, ConvBNSpec]:
        """``path_1x1``: Conv1x1(stride) -> Conv1x1.

        The official ``Block1x1`` receives ``padding = padding - kernel_size // 2``
        which evaluates to ``1 - 1 = 0`` for every instantiation, so both
        convolutions are unpadded.
        """
        prefix = f"{self.name}.path_1x1"
        first = ConvBNSpec(
            name=f"{prefix}.conv1",
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=self.stride,
            padding=0,
            act=False,
        )
        second = ConvBNSpec(
            name=f"{prefix}.conv2",
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            act=False,
        )
        return first, second

    @property
    def residual_bn(self) -> BatchNormSpec | None:
        if not self.has_residual:
            return None
        return BatchNormSpec(name=f"{self.name}.path_residual", num_features=self.in_channels)

    @property
    def reparam_conv(self) -> ConvSpec:
        """The single 3x3 convolution the block collapses into at inference."""
        return ConvSpec(
            name=f"{self.name}.reparam_3x3",
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=True,
        )

    def train_conv_bn_specs(self) -> tuple[ConvBNSpec, ...]:
        """Every ``ConvModule`` of the training form, in state_dict order."""
        specs: list[ConvBNSpec] = []
        for index in range(self.num_3x3_paths):
            specs.extend(self.path_3x3(index))
        specs.extend(self.path_1x1)
        return tuple(specs)


@dataclass(frozen=True, slots=True)
class ScaleSpec:
    """One branch of the DAPPM pyramid."""

    pool: PoolKind
    conv: ConvBNSpec
    kernel_size: int = 1
    stride: int = 1
    padding: int = 0


@dataclass(frozen=True, slots=True)
class DAPPMSpec:
    """The ``backbone.spp`` module (``DAPPM`` with ``num_scales=5``)."""

    scales: tuple[ScaleSpec, ...]
    processes: tuple[ConvBNSpec, ...]
    compression: ConvBNSpec
    shortcut: ConvBNSpec


@dataclass(frozen=True, slots=True)
class HeadSpec:
    """``GCNetHead``: a main branch plus the training-only ``c4`` auxiliary branch."""

    pre_bn: BatchNormSpec
    conv: ConvBNSpec
    classifier: ConvSpec
    aux_pre_bn: BatchNormSpec
    aux_conv: ConvBNSpec
    aux_classifier: ConvSpec


@dataclass(frozen=True, slots=True)
class GCNetStructure:
    """The full network description."""

    config: GCNetConfig
    stem_convs: tuple[ConvBNSpec, ConvBNSpec]
    stem_blocks: tuple[GCBlockSpec, ...]
    semantic_stages: tuple[tuple[GCBlockSpec, ...], ...]
    detail_stages: tuple[tuple[GCBlockSpec, ...], ...]
    compression_1: ConvBNSpec
    down_1: ConvBNSpec
    compression_2: ConvBNSpec
    down_2: tuple[ConvBNSpec, ConvBNSpec]
    spp: DAPPMSpec
    head: HeadSpec

    @property
    def gc_blocks(self) -> tuple[GCBlockSpec, ...]:
        """Every ``GCBlock`` of the network, in construction order."""
        blocks: list[GCBlockSpec] = list(self.stem_blocks)
        for stage in self.semantic_stages:
            blocks.extend(stage)
        for stage in self.detail_stages:
            blocks.extend(stage)
        return tuple(blocks)


def _stage(
    prefix: str,
    *,
    in_channels: int,
    out_channels: int,
    count: int,
    first_stride: int,
    num_3x3_paths: int,
) -> tuple[GCBlockSpec, ...]:
    """Build one branch stage.

    The official code always writes a stage as "first block (possibly strided
    and/or widening) - middle blocks - final block with ``act=False``".
    """
    blocks: list[GCBlockSpec] = []
    for index in range(count):
        blocks.append(
            GCBlockSpec(
                name=f"{prefix}.{index}",
                in_channels=in_channels if index == 0 else out_channels,
                out_channels=out_channels,
                stride=first_stride if index == 0 else 1,
                act=index != count - 1,
                num_3x3_paths=num_3x3_paths,
            )
        )
    return tuple(blocks)


def _build_stem(
    config: GCNetConfig,
) -> tuple[tuple[ConvBNSpec, ConvBNSpec], tuple[GCBlockSpec, ...]]:
    c = config.channels
    n_stage2, n_stage3 = config.num_blocks_per_stage[0], config.num_blocks_per_stage[1]
    convs = (
        ConvBNSpec("backbone.stem.0", config.in_channels, c, 3, stride=2, padding=1),
        ConvBNSpec("backbone.stem.1", c, c, 3, stride=2, padding=1),
    )
    blocks: list[GCBlockSpec] = []
    index = 2  # ``stem`` is an ``nn.Sequential``; the two conv modules occupy 0 and 1.
    for _ in range(n_stage2):
        blocks.append(
            GCBlockSpec(
                name=f"backbone.stem.{index}",
                in_channels=c,
                out_channels=c,
                stride=1,
                act=True,
                num_3x3_paths=config.num_3x3_paths,
            )
        )
        index += 1
    for offset in range(n_stage3):
        blocks.append(
            GCBlockSpec(
                name=f"backbone.stem.{index}",
                in_channels=c if offset == 0 else 2 * c,
                out_channels=2 * c,
                stride=2 if offset == 0 else 1,
                act=True,
                num_3x3_paths=config.num_3x3_paths,
            )
        )
        index += 1
    return convs, tuple(blocks)


def _build_spp(config: GCNetConfig) -> DAPPMSpec:
    c, p = config.channels, config.ppm_channels
    in_ch = 16 * c

    def branch_conv(name: str, in_channels: int, out_channels: int, kernel: int) -> ConvBNSpec:
        return ConvBNSpec(
            name=name,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel,
            stride=1,
            padding=1 if kernel == 3 else 0,
            act=True,
            order="bn_act_conv",
        )

    scales: list[ScaleSpec] = [
        ScaleSpec(pool="none", conv=branch_conv("backbone.spp.scales.0", in_ch, p, 1))
    ]
    # ``kernel_sizes=[5, 9, 17]``, ``strides=[2, 4, 8]``, ``paddings=[2, 4, 8]``
    for index, (kernel, stride, padding) in enumerate(((5, 2, 2), (9, 4, 4), (17, 8, 8)), start=1):
        scales.append(
            ScaleSpec(
                pool="average",
                # The branch is an ``nn.Sequential(AvgPool2d, ConvModule)``,
                # so the ConvModule lives at index 1.
                conv=branch_conv(f"backbone.spp.scales.{index}.1", in_ch, p, 1),
                kernel_size=kernel,
                stride=stride,
                padding=padding,
            )
        )
    scales.append(
        ScaleSpec(
            pool="global_average",
            conv=branch_conv("backbone.spp.scales.4.1", in_ch, p, 1),
        )
    )
    processes = tuple(
        branch_conv(f"backbone.spp.processes.{index}", p, p, 3) for index in range(len(scales) - 1)
    )
    return DAPPMSpec(
        scales=tuple(scales),
        processes=processes,
        compression=branch_conv("backbone.spp.compression", p * len(scales), 4 * c, 1),
        shortcut=branch_conv("backbone.spp.shortcut", in_ch, 4 * c, 1),
    )


def _build_head(config: GCNetConfig) -> HeadSpec:
    in_ch = config.backbone_out_channels
    aux_ch = config.aux_in_channels
    hc = config.head_channels
    return HeadSpec(
        pre_bn=BatchNormSpec("decode_head.head.0", in_ch),
        conv=ConvBNSpec("decode_head.head.2", in_ch, hc, 3, stride=1, padding=1, act=True),
        classifier=ConvSpec("decode_head.conv_seg", hc, config.num_classes, 1, bias=True),
        aux_pre_bn=BatchNormSpec("decode_head.aux_head_c4.0", aux_ch),
        aux_conv=ConvBNSpec(
            "decode_head.aux_head_c4.2", aux_ch, hc, 3, stride=1, padding=1, act=True
        ),
        aux_classifier=ConvSpec("decode_head.aux_cls_seg_c4", hc, config.num_classes, 1, bias=True),
    )


@lru_cache(maxsize=16)
def build_structure(config: GCNetConfig) -> GCNetStructure:
    """Derive the full :class:`GCNetStructure` from ``config``."""
    c = config.channels
    paths = config.num_3x3_paths
    stage4, stage5, stage6 = config.num_blocks_per_stage[2:5]

    stem_convs, stem_blocks = _build_stem(config)

    semantic_stages = (
        _stage(
            "backbone.semantic_branch_layers.0",
            in_channels=2 * c,
            out_channels=4 * c,
            count=stage4[0],
            first_stride=2,
            num_3x3_paths=paths,
        ),
        _stage(
            "backbone.semantic_branch_layers.1",
            in_channels=4 * c,
            out_channels=8 * c,
            count=stage5[0],
            first_stride=2,
            num_3x3_paths=paths,
        ),
        _stage(
            "backbone.semantic_branch_layers.2",
            in_channels=8 * c,
            out_channels=16 * c,
            count=stage6[0],
            first_stride=2,
            num_3x3_paths=paths,
        ),
    )
    detail_stages = (
        _stage(
            "backbone.detail_branch_layers.0",
            in_channels=2 * c,
            out_channels=2 * c,
            count=stage4[1],
            first_stride=1,
            num_3x3_paths=paths,
        ),
        _stage(
            "backbone.detail_branch_layers.1",
            in_channels=2 * c,
            out_channels=2 * c,
            count=stage5[1],
            first_stride=1,
            num_3x3_paths=paths,
        ),
        _stage(
            "backbone.detail_branch_layers.2",
            in_channels=2 * c,
            out_channels=4 * c,
            count=stage6[1],
            first_stride=1,
            num_3x3_paths=paths,
        ),
    )

    return GCNetStructure(
        config=config,
        stem_convs=stem_convs,
        stem_blocks=stem_blocks,
        semantic_stages=semantic_stages,
        detail_stages=detail_stages,
        compression_1=ConvBNSpec("backbone.compression_1", 4 * c, 2 * c, 1, act=False),
        down_1=ConvBNSpec("backbone.down_1", 2 * c, 4 * c, 3, stride=2, padding=1, act=False),
        compression_2=ConvBNSpec("backbone.compression_2", 8 * c, 2 * c, 1, act=False),
        down_2=(
            ConvBNSpec("backbone.down_2.0", 2 * c, 4 * c, 3, stride=2, padding=1, act=True),
            ConvBNSpec("backbone.down_2.1", 4 * c, 8 * c, 3, stride=2, padding=1, act=False),
        ),
        spp=_build_spp(config),
        head=_build_head(config),
    )

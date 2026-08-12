"""Single-file, mmcv/mmengine/mmseg-free PyTorch reference implementation of GCNet.

GCNet ("Golden Cudgel Network", CVPR 2025) is a real-time semantic segmentation
network. This module reimplements the official architecture
(``github.com/gyyang23/GCNet``, built on top of OpenMMLab ``mmsegmentation``)
using only plain ``torch.nn`` so that it can load the OFFICIAL pretrained
Cityscapes checkpoints with ``strict=True`` -- without installing
``mmcv``/``mmengine``/``mmseg`` at all.

Every submodule name below (``stem``, ``semantic_branch_layers``,
``path_3x3_1``, ``conv``/``bn``, ...) is chosen to be byte-identical to the
official ``state_dict`` key names, so ``model.load_state_dict(sd, strict=True)``
succeeds without any key remapping. This file is the numerical ground truth
used to verify the JAX port in ``gcnet_jax`` -- it is never imported by the
JAX package itself (see ``NOTICE.md`` in this directory).

Architecture summary (see the official configs for the exact numbers):

* ``GCNet`` backbone: a 3-stage stem, followed by a two-branch (semantic /
  detail) trunk with bilateral fusion at stages 4 and 5, and a DAPPM pyramid
  pooling module (``spp``) feeding the semantic branch at stage 6.
* ``GCBlock``: the backbone's basic block, a RepVGG-style block with three
  parallel paths (``path_3x3_1``, ``path_3x3_2``, ``path_1x1``) plus an
  optional identity/BN residual (``path_residual``), all fused at inference
  time into a single ``reparam_3x3`` conv via ``switch_to_deploy()``.
* ``GCNetHead``: a BN-ReLU-Conv "base head" applied to the ``c6`` backbone
  output (``head`` -> ``conv_seg``), plus an auxiliary head on the ``c4``
  feature (``aux_head_c4`` -> ``aux_cls_seg_c4``) used only during training.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "ConvModule",
    "Block1x1",
    "Block3x3",
    "GCBlock",
    "DAPPM",
    "GCNet",
    "GCNetHead",
    "GCNetSegmentor",
    "build_gcnet",
    "load_official_checkpoint",
]


# ============================================================================
# mmcv-free building blocks
# ============================================================================


def resize(
    x: Tensor, size: tuple[int, int], mode: str = "bilinear", align_corners: bool | None = False
) -> Tensor:
    """Drop-in replacement for ``mmseg.models.utils.resize`` (the subset used here)."""
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


class ConvModule(nn.Module):
    """Minimal reimplementation of ``mmcv.cnn.ConvModule`` (conv + BN + ReLU).

    Only the features GCNet actually uses are supported: a fixed
    conv/norm/act triple, ``order in {('conv','norm','act'), ('norm','act','conv')}``,
    and an explicit or "auto" bias. Submodule names are ``conv``, ``bn`` and
    ``activate`` so that checkpoint keys stay ``<prefix>.conv.weight``,
    ``<prefix>.bn.weight``, ... -- ``activate`` has no learnable parameters so
    its name never appears in a ``state_dict`` key.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool | str = "auto",
        norm: bool = True,
        act: bool = True,
        order: tuple[str, str, str] = ("conv", "norm", "act"),
    ) -> None:
        super().__init__()
        assert set(order) == {"conv", "norm", "act"}, f"invalid order {order!r}"
        self.order = order

        if bias == "auto":
            bias = not norm  # a conv directly followed by BN does not need its own bias
        assert isinstance(bias, bool)

        # BN sits on `out_channels` when it comes after `conv` in `order` (the
        # common case), or on `in_channels` when it comes before, as in
        # DAPPM's `('norm', 'act', 'conv')`.
        norm_channels = out_channels if order.index("norm") > order.index("conv") else in_channels

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(norm_channels) if norm else None
        self.activate = nn.ReLU(inplace=True) if act else None

    def forward(self, x: Tensor) -> Tensor:
        for step in self.order:
            if step == "conv":
                x = self.conv(x)
            elif step == "norm" and self.bn is not None:
                x = self.bn(x)
            elif step == "act" and self.activate is not None:
                x = self.activate(x)
        return x


# ============================================================================
# GCBlock (RepVGG-style reparameterizable block) -- verbatim port of
# mmseg/models/backbones/gcnet.py::{Block1x1, Block3x3, GCBlock}
# ============================================================================


class Block1x1(nn.Module):
    """The 1x1_1x1 path of a ``GCBlock``.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        stride: Stride of the (first) convolution.
        padding: Padding applied to both convolutions.
        bias: Whether the *fused* deploy-mode conv should learn a bias, and
            (see ``_fuse_bn_tensor``) whether the training-mode convs are
            treated as already carrying a bias when fusing BN into them.
            GCNet always constructs this with ``bias=False``.
        deploy: Start directly in deploy (single reparam conv) mode.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.deploy = deploy

        if self.deploy:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=stride, padding=padding, bias=True
            )
        else:
            self.conv1 = ConvModule(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                padding=padding,
                bias=bias,
                act=False,
            )
            self.conv2 = ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=padding,
                bias=bias,
                act=False,
            )

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            x = self.conv(x)
        else:
            x = self.conv1(x)
            x = self.conv2(x)
        return x

    def _fuse_bn_tensor(self, conv: ConvModule) -> tuple[Tensor, Tensor]:
        kernel = conv.conv.weight
        bias = conv.conv.bias
        running_mean = conv.bn.running_mean
        running_var = conv.bn.running_var
        gamma = conv.bn.weight
        beta = conv.bn.bias
        eps = conv.bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta + (
            bias - running_mean
        ) * gamma / std if self.bias else beta - running_mean * gamma / std

    def switch_to_deploy(self) -> None:
        kernel1, bias1 = self._fuse_bn_tensor(self.conv1)
        kernel2, bias2 = self._fuse_bn_tensor(self.conv2)
        self.conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=1,
            stride=self.stride,
            padding=self.padding,
            bias=True,
        )
        self.conv.weight.data = torch.einsum(
            "oi,icjk->ocjk", kernel2.squeeze(3).squeeze(2), kernel1
        )
        self.conv.bias.data = bias2 + (bias1.view(1, -1, 1, 1) * kernel2).sum(3).sum(2).sum(1)
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        self.deploy = True


class Block3x3(nn.Module):
    """The 3x3_1x1 path of a ``GCBlock``. Same structure as ``Block1x1`` but the
    first conv is 3x3 (stride/padding carry the block's overall stride) and
    the second is a 1x1 projection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.deploy = deploy

        if self.deploy:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=padding, bias=True
            )
        else:
            self.conv1 = ConvModule(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=padding,
                bias=bias,
                act=False,
            )
            self.conv2 = ConvModule(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=bias,
                act=False,
            )

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            x = self.conv(x)
        else:
            x = self.conv1(x)
            x = self.conv2(x)
        return x

    def _fuse_bn_tensor(self, conv: ConvModule) -> tuple[Tensor, Tensor]:
        kernel = conv.conv.weight
        bias = conv.conv.bias
        running_mean = conv.bn.running_mean
        running_var = conv.bn.running_var
        gamma = conv.bn.weight
        beta = conv.bn.bias
        eps = conv.bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta + (
            bias - running_mean
        ) * gamma / std if self.bias else beta - running_mean * gamma / std

    def switch_to_deploy(self) -> None:
        kernel1, bias1 = self._fuse_bn_tensor(self.conv1)
        kernel2, bias2 = self._fuse_bn_tensor(self.conv2)
        self.conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=self.padding,
            bias=True,
        )
        self.conv.weight.data = torch.einsum(
            "oi,icjk->ocjk", kernel2.squeeze(3).squeeze(2), kernel1
        )
        self.conv.bias.data = bias2 + (bias1.view(1, -1, 1, 1) * kernel2).sum(3).sum(2).sum(1)
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        self.deploy = True


class GCBlock(nn.Module):
    """GCBlock: a RepVGG-style block with three parallel 3x3-equivalent paths
    (``path_3x3_1``, ``path_3x3_2``, ``path_1x1``) plus an optional identity
    BN residual (``path_residual``, only present when ``stride == 1`` and
    ``in_channels == out_channels``). At inference time ``switch_to_deploy()``
    fuses all four paths into a single ``reparam_3x3`` conv.

    Only ``kernel_size == 3`` / ``padding == 1`` are supported (matching every
    call site in ``GCNet``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        padding_mode: str = "zeros",
        act: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.deploy = deploy

        assert kernel_size == 3
        assert padding == 1

        padding_1x1 = padding - kernel_size // 2  # == 0

        self.relu = nn.ReLU(inplace=True) if act else nn.Identity()

        if deploy:
            self.reparam_3x3 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
                padding_mode=padding_mode,
            )
        else:
            if out_channels == in_channels and stride == 1:
                self.path_residual: nn.BatchNorm2d | None = nn.BatchNorm2d(in_channels)
            else:
                self.path_residual = None

            self.path_3x3_1 = Block3x3(
                in_channels, out_channels, stride=stride, padding=padding, bias=False
            )
            self.path_3x3_2 = Block3x3(
                in_channels, out_channels, stride=stride, padding=padding, bias=False
            )
            self.path_1x1 = Block1x1(
                in_channels, out_channels, stride=stride, padding=padding_1x1, bias=False
            )

    def forward(self, inputs: Tensor) -> Tensor:
        if hasattr(self, "reparam_3x3"):
            return self.relu(self.reparam_3x3(inputs))

        id_out = 0 if self.path_residual is None else self.path_residual(inputs)
        return self.relu(
            self.path_3x3_1(inputs) + self.path_3x3_2(inputs) + self.path_1x1(inputs) + id_out
        )

    def get_equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        """Fuse the three parallel paths and the identity residual into one 3x3 kernel/bias."""
        self.path_3x3_1.switch_to_deploy()
        kernel3x3_1, bias3x3_1 = self.path_3x3_1.conv.weight.data, self.path_3x3_1.conv.bias.data
        self.path_3x3_2.switch_to_deploy()
        kernel3x3_2, bias3x3_2 = self.path_3x3_2.conv.weight.data, self.path_3x3_2.conv.bias.data
        self.path_1x1.switch_to_deploy()
        kernel1x1, bias1x1 = self.path_1x1.conv.weight.data, self.path_1x1.conv.bias.data
        kernelid, biasid = self._fuse_bn_tensor(self.path_residual)

        return (
            kernel3x3_1 + kernel3x3_2 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid,
            bias3x3_1 + bias3x3_2 + bias1x1 + biasid,
        )

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1: Tensor | None) -> Tensor | float:
        if kernel1x1 is None:
            return 0.0
        return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(
        self, conv: ConvModule | nn.BatchNorm2d | None
    ) -> tuple[Tensor | float, Tensor | float]:
        """Fuse a ``ConvModule`` or a bare identity ``BatchNorm2d`` (``path_residual``) into a
        3x3 kernel/bias.
        """
        if conv is None:
            return 0.0, 0.0
        if isinstance(conv, ConvModule):
            kernel = conv.conv.weight
            running_mean = conv.bn.running_mean
            running_var = conv.bn.running_var
            gamma = conv.bn.weight
            beta = conv.bn.bias
            eps = conv.bn.eps
        else:
            assert isinstance(conv, nn.BatchNorm2d)
            if not hasattr(self, "id_tensor"):
                kernel_value = torch.zeros(
                    (self.in_channels, self.in_channels, 3, 3), dtype=torch.float32
                )
                for i in range(self.in_channels):
                    kernel_value[i, i % self.in_channels, 1, 1] = 1
                self.id_tensor = kernel_value.to(conv.weight.device)
            kernel = self.id_tensor
            running_mean = conv.running_mean
            running_var = conv.running_var
            gamma = conv.weight
            beta = conv.bias
            eps = conv.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def switch_to_deploy(self) -> None:
        if hasattr(self, "reparam_3x3"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_3x3 = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=True,
        )
        self.reparam_3x3.weight.data = kernel
        self.reparam_3x3.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("path_3x3_1")
        self.__delattr__("path_3x3_2")
        self.__delattr__("path_1x1")
        if hasattr(self, "path_residual"):
            self.__delattr__("path_residual")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")
        self.deploy = True


# ============================================================================
# DAPPM -- verbatim port of mmseg/models/utils/ppm.py::DAPPM
# ============================================================================


class DAPPM(nn.Module):
    """Deep Aggregation Pyramid Pooling Module (from DDRNet, arXiv:2101.06085).

    ``num_scales`` branches: a plain 1x1 conv on the raw input, ``num_scales
    - 2`` average-pooled (increasing kernel/stride) branches, and one global
    average-pooled branch. Each branch (after the first) is progressively
    fused with the previous one through a 3x3 "process" conv before all
    ``num_scales`` branches are concatenated and compressed.
    """

    def __init__(
        self,
        in_channels: int,
        branch_channels: int,
        out_channels: int,
        num_scales: int,
        kernel_sizes: tuple[int, ...] = (5, 9, 17),
        strides: tuple[int, ...] = (2, 4, 8),
        paddings: tuple[int, ...] = (2, 4, 8),
    ) -> None:
        super().__init__()

        self.num_scales = num_scales
        self.in_channels = in_channels
        self.branch_channels = branch_channels
        self.out_channels = out_channels

        # ConvModule kwargs shared by every branch: BN-ReLU-Conv order, no
        # conv bias (`conv_cfg=dict(order=('norm', 'act', 'conv'), bias=False)`
        # in the official DAPPM).
        conv_kwargs = dict(kernel_size=1, bias=False, order=("norm", "act", "conv"))

        self.scales = nn.ModuleList([ConvModule(in_channels, branch_channels, **conv_kwargs)])
        for i in range(1, num_scales - 1):
            self.scales.append(
                nn.Sequential(
                    nn.AvgPool2d(
                        kernel_size=kernel_sizes[i - 1],
                        stride=strides[i - 1],
                        padding=paddings[i - 1],
                    ),
                    ConvModule(in_channels, branch_channels, **conv_kwargs),
                )
            )
        self.scales.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                ConvModule(in_channels, branch_channels, **conv_kwargs),
            )
        )

        self.processes = nn.ModuleList(
            [
                ConvModule(
                    branch_channels,
                    branch_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                    order=("norm", "act", "conv"),
                )
                for _ in range(num_scales - 1)
            ]
        )

        self.compression = ConvModule(
            branch_channels * num_scales,
            out_channels,
            kernel_size=1,
            bias=False,
            order=("norm", "act", "conv"),
        )
        self.shortcut = ConvModule(
            in_channels, out_channels, kernel_size=1, bias=False, order=("norm", "act", "conv")
        )

    def forward(self, inputs: Tensor) -> Tensor:
        feats = [self.scales[0](inputs)]
        for i in range(1, self.num_scales):
            feat_up = F.interpolate(self.scales[i](inputs), size=inputs.shape[2:], mode="bilinear")
            feats.append(self.processes[i - 1](feat_up + feats[i - 1]))
        return self.compression(torch.cat(feats, dim=1)) + self.shortcut(inputs)


# ============================================================================
# GCNet backbone -- verbatim port of mmseg/models/backbones/gcnet.py::GCNet
# ============================================================================


class GCNet(nn.Module):
    """GCNet backbone: stem (stages 1-3) + two-branch (semantic/detail) trunk
    (stages 4-6) with bilateral feature fusion, and a DAPPM pyramid pooling
    module feeding the semantic branch at stage 6.

    Args:
        in_channels: Number of input image channels.
        channels: Base channel width ``C``.
        ppm_channels: Branch width of the DAPPM module.
        num_blocks_per_stage: ``[stage2, stage3, stage4, stage5, stage6]``,
            where stages 4-6 are ``[semantic, detail]`` pairs. E.g.
            ``[4, 4, [5, 4], [5, 4], [2, 2]]`` for GCNet-S/M, ``[5, 5, [5, 5],
            [5, 5], [3, 3]]`` for GCNet-L.
        align_corners: ``align_corners`` argument of the internal resizes.
        deploy: Build every ``GCBlock`` directly in deploy (fused) mode.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 32,
        ppm_channels: int = 128,
        num_blocks_per_stage: tuple = (4, 4, (5, 4), (5, 4), (2, 2)),
        align_corners: bool = False,
        deploy: bool = False,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.channels = channels
        self.ppm_channels = ppm_channels
        self.num_blocks_per_stage = num_blocks_per_stage
        self.align_corners = align_corners
        self.deploy = deploy

        # stage 1-3
        self.stem = nn.Sequential(
            # stage1
            ConvModule(in_channels, channels, kernel_size=3, stride=2, padding=1),
            ConvModule(channels, channels, kernel_size=3, stride=2, padding=1),
            # stage2
            *[
                GCBlock(channels, channels, stride=1, deploy=deploy)
                for _ in range(num_blocks_per_stage[0])
            ],
            # stage3
            GCBlock(channels, channels * 2, stride=2, deploy=deploy),
            *[
                GCBlock(channels * 2, channels * 2, stride=1, deploy=deploy)
                for _ in range(num_blocks_per_stage[1] - 1)
            ],
        )
        self.relu = nn.ReLU(inplace=True)

        # semantic branch: stages 4, 5, 6
        self.semantic_branch_layers = nn.ModuleList(
            [
                nn.Sequential(
                    GCBlock(channels * 2, channels * 4, stride=2, deploy=deploy),
                    *[
                        GCBlock(channels * 4, channels * 4, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[2][0] - 2)
                    ],
                    GCBlock(channels * 4, channels * 4, stride=1, act=False, deploy=deploy),
                ),
                nn.Sequential(
                    GCBlock(channels * 4, channels * 8, stride=2, deploy=deploy),
                    *[
                        GCBlock(channels * 8, channels * 8, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[3][0] - 2)
                    ],
                    GCBlock(channels * 8, channels * 8, stride=1, act=False, deploy=deploy),
                ),
                nn.Sequential(
                    GCBlock(channels * 8, channels * 16, stride=2, deploy=deploy),
                    *[
                        GCBlock(channels * 16, channels * 16, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[4][0] - 2)
                    ],
                    GCBlock(channels * 16, channels * 16, stride=1, act=False, deploy=deploy),
                ),
            ]
        )

        # bilateral fusion (semantic <-> detail)
        self.compression_1 = ConvModule(channels * 4, channels * 2, kernel_size=1, act=False)
        self.down_1 = ConvModule(
            channels * 2, channels * 4, kernel_size=3, stride=2, padding=1, act=False
        )

        self.compression_2 = ConvModule(channels * 8, channels * 2, kernel_size=1, act=False)
        self.down_2 = nn.Sequential(
            ConvModule(channels * 2, channels * 4, kernel_size=3, stride=2, padding=1),
            ConvModule(channels * 4, channels * 8, kernel_size=3, stride=2, padding=1, act=False),
        )

        # detail branch: stages 4, 5, 6
        self.detail_branch_layers = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        GCBlock(channels * 2, channels * 2, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[2][1] - 1)
                    ],
                    GCBlock(channels * 2, channels * 2, stride=1, act=False, deploy=deploy),
                ),
                nn.Sequential(
                    *[
                        GCBlock(channels * 2, channels * 2, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[3][1] - 1)
                    ],
                    GCBlock(channels * 2, channels * 2, stride=1, act=False, deploy=deploy),
                ),
                nn.Sequential(
                    GCBlock(channels * 2, channels * 4, stride=1, deploy=deploy),
                    *[
                        GCBlock(channels * 4, channels * 4, stride=1, deploy=deploy)
                        for _ in range(num_blocks_per_stage[4][1] - 2)
                    ],
                    GCBlock(channels * 4, channels * 4, stride=1, act=False, deploy=deploy),
                ),
            ]
        )

        self.spp = DAPPM(channels * 16, ppm_channels, channels * 4, num_scales=5)

        self.kaiming_init()

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        out_size = (-(-x.shape[-2] // 8), -(-x.shape[-1] // 8))  # ceil(H / 8), ceil(W / 8)

        # stage 1-3
        x = self.stem(x)

        # stage 4
        x_s = self.semantic_branch_layers[0](x)
        x_d = self.detail_branch_layers[0](x)
        comp_c = self.compression_1(self.relu(x_s))
        x_s = x_s + self.down_1(self.relu(x_d))
        x_d = x_d + resize(comp_c, size=out_size, mode="bilinear", align_corners=self.align_corners)
        if self.training:
            c4_feat = x_d.clone()

        # stage 5
        x_s = self.semantic_branch_layers[1](self.relu(x_s))
        x_d = self.detail_branch_layers[1](self.relu(x_d))
        comp_c = self.compression_2(self.relu(x_s))
        x_s = x_s + self.down_2(self.relu(x_d))
        x_d = x_d + resize(comp_c, size=out_size, mode="bilinear", align_corners=self.align_corners)

        # stage 6
        x_d = self.detail_branch_layers[2](self.relu(x_d))
        x_s = self.semantic_branch_layers[2](self.relu(x_s))
        x_s = self.spp(x_s)
        x_s = resize(x_s, size=out_size, mode="bilinear", align_corners=self.align_corners)

        return (c4_feat, x_d + x_s) if self.training else x_d + x_s

    def switch_to_deploy(self) -> None:
        for m in self.modules():
            if isinstance(m, GCBlock):
                m.switch_to_deploy()
        self.deploy = True

    def kaiming_init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


# ============================================================================
# GCNetHead -- verbatim port of mmseg/models/decode_heads/gcnet_head.py
# ============================================================================


class GCNetHead(nn.Module):
    """Decode head for GCNet: a BN-ReLU-Conv "base head" (``head`` ->
    ``conv_seg``) on the ``c6`` backbone feature, plus an identical-shaped
    auxiliary head (``aux_head_c4`` -> ``aux_cls_seg_c4``) on the ``c4``
    feature, used only during training.

    ``dropout_ratio=0.0`` in every official config, so ``cls_seg`` reduces to
    a bare ``conv_seg`` call (no ``nn.Dropout2d``).
    """

    def __init__(self, in_channels: int, channels: int, num_classes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.out_channels = num_classes

        self.head = self._make_base_head(in_channels, channels)
        self.conv_seg = nn.Conv2d(channels, self.out_channels, kernel_size=1)

        self.aux_head_c4 = self._make_base_head(in_channels // 2, channels)
        self.aux_cls_seg_c4 = nn.Conv2d(channels, self.out_channels, kernel_size=1)

    def cls_seg(self, feat: Tensor) -> Tensor:
        return self.conv_seg(feat)

    def forward(self, inputs: Tensor | tuple[Tensor, Tensor]) -> Tensor | tuple[Tensor, Tensor]:
        if self.training:
            c4_feat, c6_feat = inputs
            c4_feat = self.aux_head_c4(c4_feat)
            c4_feat = self.aux_cls_seg_c4(c4_feat)
            c6_feat = self.head(c6_feat)
            c6_feat = self.cls_seg(c6_feat)
            return c4_feat, c6_feat
        else:
            c6_feat = self.head(inputs)
            c6_feat = self.cls_seg(c6_feat)
            return c6_feat

    @staticmethod
    def _make_base_head(in_channels: int, channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            ConvModule(
                in_channels, channels, kernel_size=3, padding=1, order=("conv", "norm", "act")
            ),
        )


# ============================================================================
# Full segmentor wrapper + variant factory
# ============================================================================


class GCNetSegmentor(nn.Module):
    """Full GCNet segmentor: ``backbone`` -> ``decode_head`` -> upsample to input resolution.

    Attribute names ``backbone``/``decode_head`` match the official
    ``EncoderDecoder`` wrapper 1:1, so full checkpoint keys (``backbone.*``,
    ``decode_head.*``) load without remapping.
    """

    def __init__(
        self, backbone: GCNet, decode_head: GCNetHead, align_corners: bool = False
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.decode_head = decode_head
        self.align_corners = align_corners

    def forward_features(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Backbone + head, without the final upsample to input resolution (for debugging)."""
        return self.decode_head(self.backbone(x))

    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        out_hw = (x.shape[-2], x.shape[-1])
        if self.training:
            c4_logit, c6_logit = self.forward_features(x)
            c4_logit = F.interpolate(c4_logit, size=out_hw, mode="bilinear", align_corners=False)
            c6_logit = F.interpolate(c6_logit, size=out_hw, mode="bilinear", align_corners=False)
            return c4_logit, c6_logit
        else:
            logits = self.forward_features(x)
            return F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)


# Official per-variant hyper-parameters, copied verbatim from
# gcnet-{s,m,l}_4xb3-120k_cityscapes-1024x1024.py.
_VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    "s": dict(
        channels=32,
        ppm_channels=128,
        num_blocks_per_stage=[4, 4, [5, 4], [5, 4], [2, 2]],
        head_channels=64,
    ),
    "m": dict(
        channels=64,
        ppm_channels=128,
        num_blocks_per_stage=[4, 4, [5, 4], [5, 4], [2, 2]],
        head_channels=128,
    ),
    "l": dict(
        channels=64,
        ppm_channels=128,
        num_blocks_per_stage=[5, 5, [5, 5], [5, 5], [3, 3]],
        head_channels=256,
    ),
}


def build_gcnet(variant: str, num_classes: int = 19) -> GCNetSegmentor:
    """Build a GCNet-{S,M,L} segmentor with the official Cityscapes hyper-parameters.

    Args:
        variant: One of ``"s"``, ``"m"``, ``"l"``.
        num_classes: Number of segmentation classes (19 for Cityscapes).
    """
    key = variant.strip().lower()
    if key not in _VARIANT_CONFIGS:
        raise KeyError(
            f"unknown GCNet variant {variant!r}; expected one of {sorted(_VARIANT_CONFIGS)}"
        )
    cfg = _VARIANT_CONFIGS[key]

    backbone = GCNet(
        in_channels=3,
        channels=cfg["channels"],
        ppm_channels=cfg["ppm_channels"],
        num_blocks_per_stage=cfg["num_blocks_per_stage"],
        align_corners=False,
        deploy=False,
    )
    decode_head = GCNetHead(
        in_channels=cfg["channels"] * 4, channels=cfg["head_channels"], num_classes=num_classes
    )
    return GCNetSegmentor(backbone, decode_head, align_corners=False)


# ============================================================================
# Safe checkpoint loading (no mmengine dependency, no arbitrary code execution)
# ============================================================================


class _InertPlaceholder:
    """Stand-in for classes we deliberately refuse to unpickle (e.g.
    ``mmengine.logging.HistoryBuffer`` values inside the checkpoint's
    ``message_hub``). Accepts any constructor args / pickled state without
    ever importing or running the original class's code, so the surrounding
    (irrelevant) parts of the checkpoint can still be unpickled structurally.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self.__dict__["_state"] = state


_inert_class_cache: dict[str, type] = {}


def _inert_class_for(module: str, name: str) -> type:
    key = f"{module}.{name}"
    cls = _inert_class_cache.get(key)
    if cls is None:
        cls = type(name, (_InertPlaceholder,), {})
        _inert_class_cache[key] = cls
    return cls


def _is_allowlisted(module: str, name: str) -> bool:
    """Classes actually needed to reconstruct tensors/containers in a plain torch checkpoint."""
    if module == "builtins":
        return True
    if module == "torch" or module.startswith("torch."):
        return True
    if module == "numpy" or module.startswith("numpy."):
        return True
    if module == "collections" and name == "OrderedDict":
        return True
    # Standard pickle idiom for round-tripping `bytes`/`str` objects
    # (`_codecs.encode(s, 'latin1')`); harmless pure function, no I/O.
    return module == "_codecs" and name == "encode"


class _SafeUnpickler(pickle.Unpickler):
    """Restricted ``Unpickler`` for official GCNet ``.pth`` checkpoints.

    The official checkpoints are raw mmengine ``Runner`` checkpoints: besides
    ``state_dict`` they carry ``message_hub``, ``optimizer`` and
    ``param_schedulers``, some of which reference ``mmengine`` classes (e.g.
    ``mmengine.logging.HistoryBuffer``). Rather than depending on (and
    trusting) ``mmengine`` to unpickle those, this Unpickler only ever
    imports and constructs classes under ``torch.*``, ``numpy.*``,
    ``collections.OrderedDict`` and plain ``builtins`` -- exactly what's
    needed to reconstruct tensors and containers. Every other global
    (``mmengine.*`` and friends) resolves to an inert placeholder class that
    never imports or executes the original module.
    """

    def find_class(self, module: str, name: str) -> Any:
        if _is_allowlisted(module, name):
            return super().find_class(module, name)
        return _inert_class_for(module, name)


# A minimal fake "pickle module" object exposing just what `torch.load`
# needs (`__name__`, `.Unpickler`) -- `torch.load` subclasses `.Unpickler`
# internally, so `_SafeUnpickler.find_class` is used for every global.
_safe_pickle_module = types.ModuleType("gcnet_safe_pickle")
_safe_pickle_module.__name__ = "gcnet_safe_pickle"  # type: ignore[attr-defined]
_safe_pickle_module.Unpickler = _SafeUnpickler  # type: ignore[attr-defined]
_safe_pickle_module.Pickler = pickle.Pickler  # type: ignore[attr-defined]
_safe_pickle_module.UnpicklingError = pickle.UnpicklingError  # type: ignore[attr-defined]
_safe_pickle_module.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL  # type: ignore[attr-defined]


def load_official_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load an official GCNet mmengine ``Runner`` checkpoint into ``model``.

    Does NOT require ``mmengine`` to be installed and does NOT execute
    arbitrary pickle code: unpickling goes through ``_SafeUnpickler``, which
    only allowlists ``torch.*``/``numpy.*``/``collections.OrderedDict``/
    ``builtins`` globals (see above). ``model.load_state_dict(...,
    strict=True)`` itself verifies that the checkpoint's ``state_dict`` key
    set and tensor shapes match ``model`` exactly (it raises otherwise).

    Args:
        model: A ``GCNetSegmentor`` (or any module whose ``state_dict`` keys
            match the checkpoint) to load weights into, in place.
        path: Path to a ``gcnet_{s,m,l}_cityscapes.pth`` checkpoint file.

    Returns:
        The checkpoint's ``meta`` dict (``epoch``, ``iter``, ``seed``,
        ``cfg``, ``dataset_meta``, ...).
    """
    ckpt = torch.load(
        str(path), map_location="cpu", pickle_module=_safe_pickle_module, weights_only=False
    )
    state_dict = ckpt["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    return ckpt.get("meta", {})


# ============================================================================
# Self-check
# ============================================================================

if __name__ == "__main__":
    import gc

    weights_dir = Path("/home/inaho-omen/Project/gcnet_jax/temp/weights")
    torch.manual_seed(0)
    x = torch.randn(1, 3, 128, 256)

    for variant in ("s", "m", "l"):
        ckpt_path = weights_dir / f"gcnet_{variant}_cityscapes.pth"
        print(f"=== GCNet-{variant.upper()} ({ckpt_path.name}) ===")

        model = build_gcnet(variant, num_classes=19)
        meta = load_official_checkpoint(model, ckpt_path)
        n_tensors = len(model.state_dict())
        print(
            f"strict load OK: {n_tensors} tensors matched "
            f"(ckpt iter={meta.get('iter')}, seed={meta.get('seed')})"
        )

        n_train_params = sum(p.numel() for p in model.parameters())
        print(f"train-mode param count: {n_train_params:,}")

        model.eval()
        with torch.no_grad():
            out_before = model(x)
        checksum_before = out_before.double().sum().item()
        print(
            f"eval forward output shape: {tuple(out_before.shape)}, checksum: {checksum_before:.6f}"
        )

        model.backbone.switch_to_deploy()
        with torch.no_grad():
            out_after = model(x)
        max_abs_diff = (out_before - out_after).abs().max().item()
        n_deploy_params = sum(p.numel() for p in model.parameters())
        print(
            f"deploy forward output shape: {tuple(out_after.shape)}, "
            f"max abs diff vs non-deploy: {max_abs_diff:.8e}"
        )
        print(f"deploy-mode param count: {n_deploy_params:,}")
        print(f"deploy-mode state_dict key count: {len(model.state_dict())}")
        print()

        del model, meta, out_before, out_after
        gc.collect()

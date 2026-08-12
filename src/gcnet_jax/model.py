"""Backend-agnostic forward pass of GCNet.

Every function here takes a :class:`~gcnet_jax.backend.Backend` as its first
argument, so the exact same code evaluates the network in JAX and emits the
ONNX graph.  The control flow mirrors the official
``mmseg/models/backbones/gcnet.py`` and ``decode_heads/gcnet_head.py``
line by line.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from .backend import Backend
from .config import GCNetConfig
from .structure import (
    ConvBNSpec,
    ConvSpec,
    DAPPMSpec,
    GCBlockSpec,
    GCNetStructure,
    HeadSpec,
    build_structure,
)

__all__ = [
    "GCNetOutput",
    "conv_bn",
    "dappm",
    "forward",
    "forward_backbone",
    "forward_head",
    "gc_block",
]


class GCNetOutput(NamedTuple):
    """Network output.

    ``logits`` is always present.  ``aux_logits`` is only produced in training
    mode, mirroring the official head which returns ``(c4_logit, c6_logit)``.
    """

    logits: Any
    aux_logits: Any | None = None


def conv_bn(be: Backend, x: Any, spec: ConvBNSpec, *, eps: float) -> Any:
    """Evaluate an mmcv ``ConvModule``."""
    if spec.order == "conv_bn_act":
        x = be.conv(
            x,
            spec.conv.weight_key,
            spec.conv.bias_key,
            stride=spec.stride,
            padding=spec.padding,
        )
        x = be.bn(x, spec.bn.name, eps=eps)
        if spec.act:
            x = be.relu(x)
        return x

    # ``order=('norm', 'act', 'conv')`` as used inside DAPPM.
    x = be.bn(x, spec.bn.name, eps=eps)
    if spec.act:
        x = be.relu(x)
    return be.conv(
        x, spec.conv.weight_key, spec.conv.bias_key, stride=spec.stride, padding=spec.padding
    )


def plain_conv(be: Backend, x: Any, spec: ConvSpec) -> Any:
    """Evaluate a bare ``nn.Conv2d``."""
    return be.conv(x, spec.weight_key, spec.bias_key, stride=spec.stride, padding=spec.padding)


def gc_block(be: Backend, x: Any, spec: GCBlockSpec, *, eps: float, deploy: bool) -> Any:
    """Evaluate a ``GCBlock`` in either its training or its deploy form."""
    if deploy:
        y = plain_conv(be, x, spec.reparam_conv)
        return be.relu(y) if spec.act else y

    branches: list[Any] = []
    for index in range(spec.num_3x3_paths):
        first, second = spec.path_3x3(index)
        y = conv_bn(be, x, first, eps=eps)
        y = conv_bn(be, y, second, eps=eps)
        branches.append(y)

    first, second = spec.path_1x1
    y = conv_bn(be, x, first, eps=eps)
    y = conv_bn(be, y, second, eps=eps)
    branches.append(y)

    residual = spec.residual_bn
    if residual is not None:
        branches.append(be.bn(x, residual.name, eps=eps))

    out = be.add(*branches)
    return be.relu(out) if spec.act else out


def _stage(
    be: Backend, x: Any, blocks: tuple[GCBlockSpec, ...], *, eps: float, deploy: bool
) -> Any:
    for block in blocks:
        x = gc_block(be, x, block, eps=eps, deploy=deploy)
    return x


def dappm(be: Backend, x: Any, spec: DAPPMSpec, *, eps: float) -> Any:
    """Evaluate the ``DAPPM`` spatial pyramid (``num_scales=5``)."""
    size = be.spatial_shape(x)

    feats: list[Any] = [conv_bn(be, x, spec.scales[0].conv, eps=eps)]
    for index in range(1, len(spec.scales)):
        scale = spec.scales[index]
        if scale.pool == "average":
            pooled = be.avg_pool(
                x, kernel=scale.kernel_size, stride=scale.stride, padding=scale.padding
            )
        elif scale.pool == "global_average":
            pooled = be.global_avg_pool(x)
        else:  # pragma: no cover - only scale 0 is unpooled and handled above
            pooled = x
        branch = conv_bn(be, pooled, scale.conv, eps=eps)
        branch = be.resize(branch, size)
        merged = be.add(branch, feats[index - 1])
        feats.append(conv_bn(be, merged, spec.processes[index - 1], eps=eps))

    compressed = conv_bn(be, be.concat(feats), spec.compression, eps=eps)
    shortcut = conv_bn(be, x, spec.shortcut, eps=eps)
    return be.add(compressed, shortcut)


def forward_backbone(
    be: Backend,
    structure: GCNetStructure,
    x: Any,
    *,
    deploy: bool = False,
    training: bool = False,
) -> tuple[Any, Any | None]:
    """Evaluate the backbone.

    Returns ``(features, c4_features)`` where ``c4_features`` is ``None`` outside
    training mode, matching the official ``return (c4_feat, x_d + x_s) if
    self.training else x_d + x_s``.
    """
    eps = structure.config.bn_eps
    height, width = be.spatial_shape(x)
    out_size = (-(-height // 8), -(-width // 8))  # math.ceil(h / 8)

    for spec in structure.stem_convs:
        x = conv_bn(be, x, spec, eps=eps)
    x = _stage(be, x, structure.stem_blocks, eps=eps, deploy=deploy)

    # stage 4
    #
    # NOTE: the official backbone holds ``self.relu = nn.ReLU(inplace=True)``
    # and writes ``comp_c = self.compression_1(self.relu(x_s))`` followed by
    # ``x_s = x_s + self.down_1(self.relu(x_d))``.  Because the activation is
    # *in place*, ``x_s`` and ``x_d`` are themselves rectified before the
    # residual additions read them back.  Reproducing that aliasing is required
    # for bit-level agreement with the released weights, which were trained
    # under exactly these semantics.
    x_s = _stage(be, x, structure.semantic_stages[0], eps=eps, deploy=deploy)
    x_d = _stage(be, x, structure.detail_stages[0], eps=eps, deploy=deploy)
    x_s = be.relu(x_s)
    comp = conv_bn(be, x_s, structure.compression_1, eps=eps)
    x_d = be.relu(x_d)
    x_s = be.add(x_s, conv_bn(be, x_d, structure.down_1, eps=eps))
    x_d = be.add(x_d, be.resize(comp, out_size))
    # ``c4_feat = x_d.clone()`` - taken before stage 5 rectifies ``x_d`` again.
    c4_feat = x_d if training else None

    # stage 5 (same in-place ReLU aliasing as stage 4)
    x_s = _stage(be, be.relu(x_s), structure.semantic_stages[1], eps=eps, deploy=deploy)
    x_d = _stage(be, be.relu(x_d), structure.detail_stages[1], eps=eps, deploy=deploy)
    x_s = be.relu(x_s)
    comp = conv_bn(be, x_s, structure.compression_2, eps=eps)
    x_d = be.relu(x_d)
    down = x_d
    for spec in structure.down_2:
        down = conv_bn(be, down, spec, eps=eps)
    x_s = be.add(x_s, down)
    x_d = be.add(x_d, be.resize(comp, out_size))

    # stage 6
    x_d = _stage(be, be.relu(x_d), structure.detail_stages[2], eps=eps, deploy=deploy)
    x_s = _stage(be, be.relu(x_s), structure.semantic_stages[2], eps=eps, deploy=deploy)
    x_s = be.resize(dappm(be, x_s, structure.spp, eps=eps), out_size)

    return be.add(x_d, x_s), c4_feat


def _base_head(be: Backend, x: Any, pre_bn_name: str, conv: ConvBNSpec, *, eps: float) -> Any:
    """``GCNetHead._make_base_head``: BatchNorm -> ReLU -> ConvModule."""
    x = be.bn(x, pre_bn_name, eps=eps)
    x = be.relu(x)
    return conv_bn(be, x, conv, eps=eps)


def forward_head(
    be: Backend,
    head: HeadSpec,
    features: Any,
    c4_features: Any | None,
    *,
    eps: float,
) -> GCNetOutput:
    """Evaluate ``GCNetHead``.

    ``dropout_ratio`` is ``0.0`` in every official config, so ``cls_seg`` is just
    the ``conv_seg`` convolution.
    """
    main = _base_head(be, features, head.pre_bn.name, head.conv, eps=eps)
    logits = plain_conv(be, main, head.classifier)

    if c4_features is None:
        return GCNetOutput(logits=logits)

    aux = _base_head(be, c4_features, head.aux_pre_bn.name, head.aux_conv, eps=eps)
    return GCNetOutput(logits=logits, aux_logits=plain_conv(be, aux, head.aux_classifier))


def forward(
    be: Backend,
    config: GCNetConfig | GCNetStructure,
    x: Any,
    *,
    deploy: bool = False,
    training: bool = False,
    upsample: bool = True,
) -> GCNetOutput:
    """Full segmentor forward pass.

    Args:
        be: Operator backend.
        config: Either a :class:`~gcnet_jax.config.GCNetConfig` or a prebuilt
            :class:`~gcnet_jax.structure.GCNetStructure`.
        x: Normalised NCHW input.
        deploy: Use the reparameterised single-convolution ``GCBlock`` form.
        training: Also compute the auxiliary ``c4`` logits.  The backend must be
            configured with the same flag so BatchNorm uses batch statistics.
        upsample: Resize the logits back to the input resolution, which is what
            ``EncoderDecoder`` / ``BaseDecodeHead.predict`` does.
    """
    structure = config if isinstance(config, GCNetStructure) else build_structure(config)
    eps = structure.config.bn_eps
    input_size = be.spatial_shape(x)

    features, c4_features = forward_backbone(
        be, structure, x, deploy=deploy, training=training
    )
    out = forward_head(be, structure.head, features, c4_features, eps=eps)
    if not upsample:
        return out

    logits = be.resize(out.logits, input_size)
    aux = be.resize(out.aux_logits, input_size) if out.aux_logits is not None else None
    return GCNetOutput(logits=logits, aux_logits=aux)

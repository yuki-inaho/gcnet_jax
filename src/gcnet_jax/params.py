"""Parameter enumeration, initialisation and ``state_dict`` interoperability.

Parameters are stored as two *flat* dictionaries whose keys are exactly the keys
of the official PyTorch ``state_dict``:

``params``
    Learnable tensors: ``*.weight`` / ``*.bias`` of convolutions and BatchNorms.
``state``
    BatchNorm buffers: ``*.running_mean``, ``*.running_var`` and
    ``*.num_batches_tracked``.

Both are plain ``dict[str, jax.Array]`` and therefore ordinary JAX pytrees, so
``optax`` and ``jax.jit`` work on them without any wrapper type.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np

from .config import GCNetConfig
from .structure import (
    BatchNormSpec,
    ConvBNSpec,
    ConvSpec,
    GCBlockSpec,
    GCNetStructure,
    build_structure,
)

__all__ = [
    "PARAM_SUFFIXES",
    "STATE_SUFFIXES",
    "count_parameters",
    "init_params",
    "iter_module_specs",
    "merge_state_dict",
    "param_shapes",
    "split_state_dict",
    "state_dict_shapes",
    "state_shapes",
]

PARAM_SUFFIXES = (".weight", ".bias")
STATE_SUFFIXES = (".running_mean", ".running_var", ".num_batches_tracked")


def _expand_conv_bn(spec: ConvBNSpec) -> Iterator[ConvSpec | BatchNormSpec]:
    """An mmcv ``ConvModule`` registers ``conv`` first and ``bn`` second."""
    yield spec.conv
    yield spec.bn


def _expand_gc_block(block: GCBlockSpec, *, deploy: bool) -> Iterator[ConvSpec | BatchNormSpec]:
    if deploy:
        yield block.reparam_conv
        return
    # ``GCBlock.__init__`` creates ``path_residual`` before the convolution paths.
    residual = block.residual_bn
    if residual is not None:
        yield residual
    for conv_bn in block.train_conv_bn_specs():
        yield from _expand_conv_bn(conv_bn)


def iter_module_specs(
    structure: GCNetStructure, *, deploy: bool = False, include_aux: bool = True
) -> Iterator[ConvSpec | BatchNormSpec]:
    """Yield every leaf module in official ``state_dict`` order.

    Args:
        structure: The network description.
        deploy: Emit the reparameterised (single 3x3) form of every ``GCBlock``.
        include_aux: Emit the training-only auxiliary head of ``GCNetHead``.
    """
    for conv_bn in structure.stem_convs:
        yield from _expand_conv_bn(conv_bn)
    for block in structure.stem_blocks:
        yield from _expand_gc_block(block, deploy=deploy)
    for stage in structure.semantic_stages:
        for block in stage:
            yield from _expand_gc_block(block, deploy=deploy)
    yield from _expand_conv_bn(structure.compression_1)
    yield from _expand_conv_bn(structure.down_1)
    yield from _expand_conv_bn(structure.compression_2)
    for conv_bn in structure.down_2:
        yield from _expand_conv_bn(conv_bn)
    for stage in structure.detail_stages:
        for block in stage:
            yield from _expand_gc_block(block, deploy=deploy)

    spp = structure.spp
    for scale in spp.scales:
        yield from _expand_conv_bn(scale.conv)
    for process in spp.processes:
        yield from _expand_conv_bn(process)
    yield from _expand_conv_bn(spp.compression)
    yield from _expand_conv_bn(spp.shortcut)

    head = structure.head
    yield head.classifier
    yield head.pre_bn
    yield from _expand_conv_bn(head.conv)
    if include_aux:
        yield head.aux_pre_bn
        yield from _expand_conv_bn(head.aux_conv)
        yield head.aux_classifier


def param_shapes(
    structure: GCNetStructure, *, deploy: bool = False, include_aux: bool = True
) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every learnable tensor, in official order."""
    shapes: dict[str, tuple[int, ...]] = {}
    for spec in iter_module_specs(structure, deploy=deploy, include_aux=include_aux):
        if isinstance(spec, ConvSpec):
            shapes[spec.weight_key] = spec.weight_shape
            if spec.bias_key is not None:
                shapes[spec.bias_key] = (spec.out_channels,)
        else:
            shapes[spec.weight_key] = (spec.num_features,)
            shapes[spec.bias_key] = (spec.num_features,)
    return shapes


def state_shapes(
    structure: GCNetStructure, *, deploy: bool = False, include_aux: bool = True
) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every BatchNorm buffer, in official order."""
    shapes: dict[str, tuple[int, ...]] = {}
    for spec in iter_module_specs(structure, deploy=deploy, include_aux=include_aux):
        if isinstance(spec, BatchNormSpec):
            shapes[spec.running_mean_key] = (spec.num_features,)
            shapes[spec.running_var_key] = (spec.num_features,)
            shapes[spec.num_batches_tracked_key] = ()
    return shapes


def state_dict_shapes(
    structure: GCNetStructure, *, deploy: bool = False, include_aux: bool = True
) -> dict[str, tuple[int, ...]]:
    """Name -> shape of the *merged* ``state_dict``, in true PyTorch order.

    Unlike :func:`param_shapes` / :func:`state_shapes` this interleaves learnable
    tensors and buffers exactly the way ``nn.Module.state_dict()`` does, so the
    result can be compared to an official checkpoint key-by-key *and* in order.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    for spec in iter_module_specs(structure, deploy=deploy, include_aux=include_aux):
        if isinstance(spec, ConvSpec):
            shapes[spec.weight_key] = spec.weight_shape
            if spec.bias_key is not None:
                shapes[spec.bias_key] = (spec.out_channels,)
        else:
            shapes[spec.weight_key] = (spec.num_features,)
            shapes[spec.bias_key] = (spec.num_features,)
            shapes[spec.running_mean_key] = (spec.num_features,)
            shapes[spec.running_var_key] = (spec.num_features,)
            shapes[spec.num_batches_tracked_key] = ()
    return shapes


def count_parameters(
    structure: GCNetStructure, *, deploy: bool = False, include_aux: bool = True
) -> int:
    """Number of learnable scalars (matches ``sum(p.numel() for p in model.parameters())``)."""
    return sum(
        int(np.prod(shape)) if shape else 1
        for shape in param_shapes(structure, deploy=deploy, include_aux=include_aux).values()
    )


def _kaiming_normal_fan_out(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """``nn.init.kaiming_normal_(w, mode='fan_out', nonlinearity='relu')``."""
    out_channels, _, kh, kw = shape
    fan_out = out_channels * kh * kw
    std = math.sqrt(2.0 / fan_out)
    return jax.random.normal(key, shape, dtype=jnp.float32) * std


def _conv_bias_uniform(key: jax.Array, spec: ConvSpec) -> jax.Array:
    """PyTorch's default ``nn.Conv2d`` bias init: ``U(-1/sqrt(fan_in), 1/sqrt(fan_in))``."""
    fan_in = spec.in_channels * spec.kernel_size * spec.kernel_size
    bound = 1.0 / math.sqrt(fan_in)
    return jax.random.uniform(key, (spec.out_channels,), jnp.float32, -bound, bound)


def init_params(
    config: GCNetConfig,
    rng: jax.Array | int = 0,
    *,
    deploy: bool = False,
    include_aux: bool = True,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Initialise ``(params, state)`` the way the official implementation does.

    Convolutions use Kaiming-normal (``fan_out``, ReLU gain) as in
    ``GCNet.kaiming_init`` / ``GCNetHead.init_weights``; BatchNorm weights are 1
    and biases 0; running statistics start at 0 / 1.
    """
    key = jax.random.PRNGKey(rng) if isinstance(rng, int) else rng
    structure = build_structure(config)

    params: dict[str, jax.Array] = {}
    state: dict[str, jax.Array] = {}
    for spec in iter_module_specs(structure, deploy=deploy, include_aux=include_aux):
        if isinstance(spec, ConvSpec):
            key, w_key, b_key = jax.random.split(key, 3)
            params[spec.weight_key] = _kaiming_normal_fan_out(w_key, spec.weight_shape)
            if spec.bias_key is not None:
                params[spec.bias_key] = _conv_bias_uniform(b_key, spec)
        else:
            params[spec.weight_key] = jnp.ones((spec.num_features,), jnp.float32)
            params[spec.bias_key] = jnp.zeros((spec.num_features,), jnp.float32)
            state[spec.running_mean_key] = jnp.zeros((spec.num_features,), jnp.float32)
            state[spec.running_var_key] = jnp.ones((spec.num_features,), jnp.float32)
            state[spec.num_batches_tracked_key] = jnp.zeros((), jnp.int32)
    return params, state


def merge_state_dict(
    params: dict[str, jax.Array], state: dict[str, jax.Array]
) -> dict[str, np.ndarray]:
    """Merge ``params`` and ``state`` into a PyTorch-compatible ``state_dict``.

    ``num_batches_tracked`` is emitted as ``int64`` to match PyTorch; every other
    tensor is ``float32``.
    """
    merged: dict[str, np.ndarray] = {}
    for source in (params, state):
        for name, value in source.items():
            array = np.asarray(value)
            merged[name] = array.astype(np.int64) if name.endswith(".num_batches_tracked") else (
                array.astype(np.float32)
            )
    return merged


def split_state_dict(
    state_dict: dict[str, np.ndarray],
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Inverse of :func:`merge_state_dict`."""
    params: dict[str, jax.Array] = {}
    state: dict[str, jax.Array] = {}
    for name, value in state_dict.items():
        if name.endswith(".num_batches_tracked"):
            state[name] = jnp.asarray(np.asarray(value), dtype=jnp.int32)
        elif name.endswith((".running_mean", ".running_var")):
            state[name] = jnp.asarray(np.asarray(value), dtype=jnp.float32)
        else:
            params[name] = jnp.asarray(np.asarray(value), dtype=jnp.float32)
    return params, state

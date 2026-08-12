"""Structural reparameterisation: training form -> deploy form.

This is the "self-contraction" half of the Golden Cudgel idea.  Each
``GCBlock`` is a sum of ``N`` 3x3 paths, one 1x1 path and an optional identity
BatchNorm; all of them collapse into a single biased 3x3 convolution.

The maths follows ``GCBlock.get_equivalent_kernel_bias`` /
``Block3x3.switch_to_deploy`` of the official implementation exactly:

1. fuse every ``Conv -> BatchNorm`` pair into a biased convolution,
2. collapse the two stacked convolutions of a path (the second one is always
   1x1) into one,
3. zero-pad the 1x1 path to 3x3,
4. turn the identity BatchNorm into a 3x3 convolution with a centred identity
   kernel,
5. add all kernels and all biases.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .config import GCNetConfig
from .params import iter_module_specs
from .structure import BatchNormSpec, ConvSpec, GCBlockSpec, GCNetStructure, build_structure

__all__ = ["fuse_conv_bn", "reparameterize", "reparameterize_block"]


def fuse_conv_bn(
    weight: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    running_mean: jax.Array,
    running_var: jax.Array,
    eps: float,
    bias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Fold a BatchNorm into the preceding convolution.

    Returns ``(weight * gamma / sigma, beta + (bias - mu) * gamma / sigma)``.
    """
    sigma = jnp.sqrt(running_var + eps)
    scale = gamma / sigma
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    centred = -running_mean if bias is None else (bias - running_mean)
    fused_bias = beta + centred * scale
    return fused_weight, fused_bias


def _merge_serial(
    weight1: jax.Array, bias1: jax.Array, weight2: jax.Array, bias2: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Collapse ``conv1`` followed by a 1x1 ``conv2`` into a single convolution."""
    merged_weight = jnp.einsum("oi,icjk->ocjk", weight2[:, :, 0, 0], weight1)
    merged_bias = bias2 + jnp.einsum("i,oi->o", bias1, weight2[:, :, 0, 0])
    return merged_weight, merged_bias


def _pad_1x1_to_3x3(kernel: jax.Array) -> jax.Array:
    return jnp.pad(kernel, ((0, 0), (0, 0), (1, 1), (1, 1)))


def _identity_kernel(channels: int, dtype: jnp.dtype) -> jax.Array:
    """The 3x3 kernel that reproduces the identity: a 1 in the centre tap."""
    eye = jnp.eye(channels, dtype=dtype)
    kernel = jnp.zeros((channels, channels, 3, 3), dtype=dtype)
    return kernel.at[:, :, 1, 1].set(eye)


def reparameterize_block(
    block: GCBlockSpec,
    params: dict[str, jax.Array],
    state: dict[str, jax.Array],
    *,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    """Return the equivalent ``(weight, bias)`` of ``block.reparam_3x3``."""

    def fuse(conv_bn_name: str) -> tuple[jax.Array, jax.Array]:
        return fuse_conv_bn(
            params[f"{conv_bn_name}.conv.weight"],
            params[f"{conv_bn_name}.bn.weight"],
            params[f"{conv_bn_name}.bn.bias"],
            state[f"{conv_bn_name}.bn.running_mean"],
            state[f"{conv_bn_name}.bn.running_var"],
            eps,
        )

    def collapse_path(first_name: str, second_name: str) -> tuple[jax.Array, jax.Array]:
        w1, b1 = fuse(first_name)
        w2, b2 = fuse(second_name)
        return _merge_serial(w1, b1, w2, b2)

    total_weight: jax.Array | None = None
    total_bias: jax.Array | None = None

    for index in range(block.num_3x3_paths):
        first, second = block.path_3x3(index)
        weight, bias = collapse_path(first.name, second.name)
        total_weight = weight if total_weight is None else total_weight + weight
        total_bias = bias if total_bias is None else total_bias + bias

    first, second = block.path_1x1
    weight, bias = collapse_path(first.name, second.name)
    assert total_weight is not None and total_bias is not None
    total_weight = total_weight + _pad_1x1_to_3x3(weight)
    total_bias = total_bias + bias

    residual = block.residual_bn
    if residual is not None:
        identity = _identity_kernel(block.in_channels, total_weight.dtype)
        weight, bias = fuse_conv_bn(
            identity,
            params[residual.weight_key],
            params[residual.bias_key],
            state[residual.running_mean_key],
            state[residual.running_var_key],
            eps,
        )
        total_weight = total_weight + weight
        total_bias = total_bias + bias

    return total_weight, total_bias


def reparameterize(
    params: dict[str, jax.Array],
    state: dict[str, jax.Array],
    config: GCNetConfig | GCNetStructure,
    *,
    include_aux: bool = False,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Convert a training-form parameter set into the deploy form.

    Args:
        params: Training-form learnable tensors.
        state: Training-form BatchNorm buffers.
        config: Model configuration or prebuilt structure.
        include_aux: Keep the training-only auxiliary head in the output.  The
            auxiliary head is unused at inference, so the default drops it.

    Returns:
        ``(deploy_params, deploy_state)`` whose key sets are exactly those of the
        official model after ``switch_to_deploy()``.
    """
    structure = config if isinstance(config, GCNetStructure) else build_structure(config)
    eps = structure.config.bn_eps

    deploy_params: dict[str, jax.Array] = {}
    deploy_state: dict[str, jax.Array] = {}

    reparam_cache: dict[str, tuple[jax.Array, jax.Array]] = {}
    for block in structure.gc_blocks:
        reparam_cache[block.name] = reparameterize_block(block, params, state, eps=eps)

    for spec in iter_module_specs(structure, deploy=True, include_aux=include_aux):
        if isinstance(spec, ConvSpec):
            if spec.name.endswith(".reparam_3x3"):
                block_name = spec.name.removesuffix(".reparam_3x3")
                weight, bias = reparam_cache[block_name]
                deploy_params[spec.weight_key] = weight
                deploy_params[spec.bias_key] = bias  # type: ignore[index]
            else:
                deploy_params[spec.weight_key] = params[spec.weight_key]
                if spec.bias_key is not None:
                    deploy_params[spec.bias_key] = params[spec.bias_key]
        elif isinstance(spec, BatchNormSpec):
            deploy_params[spec.weight_key] = params[spec.weight_key]
            deploy_params[spec.bias_key] = params[spec.bias_key]
            deploy_state[spec.running_mean_key] = state[spec.running_mean_key]
            deploy_state[spec.running_var_key] = state[spec.running_var_key]
            deploy_state[spec.num_batches_tracked_key] = state[spec.num_batches_tracked_key]

    return deploy_params, deploy_state

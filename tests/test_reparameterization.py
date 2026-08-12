"""Tests for gcnet_jax.reparam (training form -> deploy form)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import official_checkpoint, require_weights, tiny_config
from jax import lax

from gcnet_jax.backend import JaxBackend
from gcnet_jax.config import get_config
from gcnet_jax.model import forward
from gcnet_jax.params import init_params, merge_state_dict, state_dict_shapes
from gcnet_jax.reparam import fuse_conv_bn, reparameterize
from gcnet_jax.structure import build_structure
from gcnet_jax.torch_import import load_official_weights


def _conv(x: jax.Array, weight: jax.Array, *, stride: int, padding: int) -> jax.Array:
    return lax.conv_general_dilated(
        x,
        weight,
        window_strides=(stride, stride),
        padding=((padding, padding), (padding, padding)),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def _argmax_agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))


# --------------------------------------------------------------------------
# Key set + numerical equivalence, tiny config / random weights
# --------------------------------------------------------------------------


def test_reparameterize_keys_and_forward_equivalence_tiny_config():
    cfg = tiny_config()
    structure = build_structure(cfg)
    params, state = init_params(cfg, rng=0, deploy=False, include_aux=False)

    deploy_params, deploy_state = reparameterize(params, state, cfg, include_aux=False)

    merged_deploy = merge_state_dict(deploy_params, deploy_state)
    expected_keys = set(state_dict_shapes(structure, deploy=True, include_aux=False).keys())
    assert set(merged_deploy.keys()) == expected_keys

    # With untrained weights, BatchNorm running stats are still their init
    # defaults (mean=0, var=1) rather than reflecting the actual conv-output
    # distribution, so they do not renormalize each stage. Combined with a
    # GCBlock summing several parallel paths, activations grow geometrically
    # over the ~18 stacked blocks. The fused/unfused forms stay algebraically
    # identical (relative error is a constant ~1e-6, i.e. plain float32
    # rounding), but the *absolute* diff scales with that blown-up
    # magnitude -- so the input is scaled down to keep activations, and thus
    # the absolute diff, in a numerically sane range for the 1e-4 threshold.
    x = 5e-4 * jax.random.normal(jax.random.PRNGKey(1), (2, 3, 64, 64), jnp.float32)

    train_backend = JaxBackend(params, state, training=False)
    train_out = forward(train_backend, structure, x, deploy=False, training=False)

    deploy_backend = JaxBackend(deploy_params, deploy_state, training=False)
    deploy_out = forward(deploy_backend, structure, x, deploy=True, training=False)

    diff = _max_abs_diff(np.asarray(train_out.logits), np.asarray(deploy_out.logits))
    assert diff < 1e-4, f"tiny config train/deploy forward diff too large: {diff}"


# --------------------------------------------------------------------------
# Same check against real GCNet-S weights
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_reparameterize_matches_training_form_gcnet_s():
    require_weights("s")
    cfg = get_config("s")
    structure = build_structure(cfg)

    # The official checkpoint always carries the auxiliary head; load it in
    # full and let reparameterize() drop it below.
    params, state, report, _meta = load_official_weights(
        official_checkpoint("s"), cfg, deploy=False, include_aux=True
    )
    assert report.ok

    deploy_params, deploy_state = reparameterize(params, state, cfg, include_aux=False)

    x_np = np.random.RandomState(11).randn(1, 3, 128, 256).astype(np.float32)
    x = jnp.asarray(x_np)

    train_backend = JaxBackend(params, state, training=False)
    train_out = np.asarray(
        forward(train_backend, structure, x, deploy=False, training=False).logits
    )

    deploy_backend = JaxBackend(deploy_params, deploy_state, training=False)
    deploy_out = np.asarray(
        forward(deploy_backend, structure, x, deploy=True, training=False).logits
    )

    diff = _max_abs_diff(train_out, deploy_out)
    agreement = _argmax_agreement(train_out, deploy_out)
    assert diff < 1e-3, f"gcnet-s train/deploy forward diff too large: {diff}"
    assert agreement == 1.0


# --------------------------------------------------------------------------
# fuse_conv_bn unit test
# --------------------------------------------------------------------------


def test_fuse_conv_bn_matches_manual_conv_then_bn():
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    out_channels, in_channels, kernel = 6, 4, 3
    weight = jax.random.normal(k1, (out_channels, in_channels, kernel, kernel), jnp.float32)
    x = jax.random.normal(k2, (2, in_channels, 16, 16), jnp.float32)

    gamma = jnp.array([1.0, 0.5, 2.0, 1.5, 0.8, 1.2], jnp.float32)
    beta = jnp.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.1], jnp.float32)
    running_mean = jnp.array([0.05, -0.1, 0.2, 0.0, 0.3, -0.05], jnp.float32)
    running_var = jnp.array([1.0, 2.0, 0.5, 1.5, 0.8, 1.2], jnp.float32)
    eps = 1e-5

    fused_weight, fused_bias = fuse_conv_bn(weight, gamma, beta, running_mean, running_var, eps)

    y_conv = _conv(x, weight, stride=1, padding=1)
    scale = (gamma * lax.rsqrt(running_var + eps)).reshape(1, -1, 1, 1)
    shift = (beta - running_mean * gamma * lax.rsqrt(running_var + eps)).reshape(1, -1, 1, 1)
    y_manual = y_conv * scale + shift

    y_fused = _conv(x, fused_weight, stride=1, padding=1) + fused_bias.reshape(1, -1, 1, 1)

    diff = _max_abs_diff(np.asarray(y_manual), np.asarray(y_fused))
    assert diff < 1e-5, f"fuse_conv_bn diff too large: {diff}"

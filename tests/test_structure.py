"""Tests for gcnet_jax.structure / gcnet_jax.params (no official weights needed)."""

from __future__ import annotations

import json

import jax.numpy as jnp
import pytest
from conftest import ckpt_keys_path, tiny_config

from gcnet_jax.backend import JaxBackend
from gcnet_jax.config import get_config
from gcnet_jax.model import forward
from gcnet_jax.params import (
    count_parameters,
    init_params,
    param_shapes,
    state_dict_shapes,
    state_shapes,
)
from gcnet_jax.structure import build_structure

# --------------------------------------------------------------------------
# state_dict shape/order agreement with the official checkpoints
# --------------------------------------------------------------------------


def _parse_ckpt_dump(path) -> tuple[list[str], dict[str, tuple[int, ...]]]:
    """Parse a ``key<TAB>[shape]<TAB>dtype`` dump into (ordered keys, shapes)."""
    keys: list[str] = []
    shapes: dict[str, tuple[int, ...]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, shape_str, _dtype = line.split("\t")
        keys.append(key)
        shapes[key] = tuple(json.loads(shape_str))
    return keys, shapes


@pytest.mark.parametrize("variant", ["s", "m", "l"])
def test_state_dict_shapes_match_official_dump_including_order(variant):
    dump_path = ckpt_keys_path(variant)
    if not dump_path.exists():
        pytest.skip(f"{dump_path} not found")

    expected_keys, expected_shapes = _parse_ckpt_dump(dump_path)

    structure = build_structure(get_config(variant))
    shapes = state_dict_shapes(structure, deploy=False, include_aux=True)

    assert list(shapes.keys()) == expected_keys
    assert shapes == expected_shapes


# --------------------------------------------------------------------------
# Parameter counts
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "deploy_with_aux", "deploy_main_only", "train_full"),
    [
        ("s", 9_208_326, 9_169_971, 20_695_430),
        ("m", 34_206_438, 34_056_019, 80_052_710),
        ("l", 45_162_150, 44_861_587, 106_206_566),
    ],
)
def test_parameter_counts(variant, deploy_with_aux, deploy_main_only, train_full):
    structure = build_structure(get_config(variant))
    assert count_parameters(structure, deploy=True, include_aux=True) == deploy_with_aux
    assert count_parameters(structure, deploy=True, include_aux=False) == deploy_main_only
    assert count_parameters(structure, deploy=False, include_aux=True) == train_full


# --------------------------------------------------------------------------
# init_params
# --------------------------------------------------------------------------


def test_init_params_keys_shapes_and_dtypes():
    cfg = tiny_config()
    structure = build_structure(cfg)
    params, state = init_params(cfg, rng=0)

    expected_params = param_shapes(structure)
    expected_state = state_shapes(structure)

    assert set(params.keys()) == set(expected_params.keys())
    assert set(state.keys()) == set(expected_state.keys())

    for key, shape in expected_params.items():
        arr = params[key]
        assert tuple(arr.shape) == shape
        assert arr.dtype == jnp.float32

    for key, shape in expected_state.items():
        arr = state[key]
        assert tuple(arr.shape) == shape
        if key.endswith(".num_batches_tracked"):
            assert arr.dtype == jnp.int32
        else:
            assert arr.dtype == jnp.float32


# --------------------------------------------------------------------------
# GCBlock residual presence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["s", "m", "l"])
def test_gc_block_residual_matches_in_out_stride_condition(variant):
    structure = build_structure(get_config(variant))
    for block in structure.gc_blocks:
        expected = block.in_channels == block.out_channels and block.stride == 1
        assert block.has_residual == expected
        assert (block.residual_bn is not None) == expected


# --------------------------------------------------------------------------
# Forward pass
# --------------------------------------------------------------------------


def test_forward_tiny_config_eval_and_train_modes():
    cfg = tiny_config()
    structure = build_structure(cfg)
    params, state = init_params(cfg, rng=0)
    x = jnp.zeros((1, 3, 64, 64), jnp.float32)

    eval_backend = JaxBackend(params, state, training=False)
    eval_out = forward(eval_backend, structure, x, deploy=False, training=False)
    assert eval_out.logits.shape == (1, cfg.num_classes, 64, 64)
    assert eval_out.aux_logits is None

    train_backend = JaxBackend(params, state, training=True, momentum=cfg.bn_momentum)
    train_out = forward(train_backend, structure, x, deploy=False, training=True)
    assert train_out.logits.shape == (1, cfg.num_classes, 64, 64)
    assert train_out.aux_logits is not None
    assert train_out.aux_logits.shape == (1, cfg.num_classes, 64, 64)


def test_forward_non_multiple_of_8_input_size():
    cfg = tiny_config()
    structure = build_structure(cfg)
    params, state = init_params(cfg, rng=0)
    x = jnp.zeros((1, 3, 100, 140), jnp.float32)

    backend = JaxBackend(params, state, training=False)
    out = forward(backend, structure, x, deploy=False, training=False)
    assert out.logits.shape == (1, cfg.num_classes, 100, 140)

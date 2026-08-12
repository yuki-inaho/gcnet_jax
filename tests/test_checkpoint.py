"""Tests for gcnet_jax.checkpoint and the training-checkpoint helpers in gcnet_jax.train."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from conftest import tiny_config

from gcnet_jax.checkpoint import load_checkpoint, save_checkpoint
from gcnet_jax.config import TrainConfig
from gcnet_jax.params import init_params, merge_state_dict, split_state_dict
from gcnet_jax.train import (
    TrainState,
    load_train_checkpoint,
    poly_schedule,
    save_train_checkpoint,
    sgd_with_momentum,
)


def _assert_trees_equal(a: dict[str, jax.Array], b: dict[str, jax.Array]) -> None:
    assert set(a.keys()) == set(b.keys())
    for key, value in a.items():
        np.testing.assert_array_equal(np.asarray(b[key]), np.asarray(value))


# --------------------------------------------------------------------------
# save_checkpoint / load_checkpoint
# --------------------------------------------------------------------------


def test_checkpoint_round_trip_bit_exact(tmp_path):
    cfg = tiny_config()
    params, state = init_params(cfg, rng=3)

    path = save_checkpoint(tmp_path / "model.gcjax.npz", cfg, params, state, deploy=False)
    ckpt = load_checkpoint(path)

    _assert_trees_equal(params, ckpt.params)
    _assert_trees_equal(state, ckpt.state)
    assert ckpt.config == cfg
    assert ckpt.deploy is False


def test_checkpoint_deploy_flag_preserved(tmp_path):
    cfg = tiny_config()
    params, state = init_params(cfg, rng=3, deploy=True, include_aux=False)

    path = save_checkpoint(tmp_path / "deploy.gcjax.npz", cfg, params, state, deploy=True)
    ckpt = load_checkpoint(path)

    assert ckpt.deploy is True
    _assert_trees_equal(params, ckpt.params)
    _assert_trees_equal(state, ckpt.state)


def test_checkpoint_config_round_trips_with_nested_blocks(tmp_path):
    cfg = tiny_config()
    path = save_checkpoint(tmp_path / "cfg.gcjax.npz", cfg, *init_params(cfg, rng=1))
    ckpt = load_checkpoint(path)

    assert ckpt.config.num_blocks_per_stage == cfg.num_blocks_per_stage
    assert ckpt.config.to_dict() == cfg.to_dict()


# --------------------------------------------------------------------------
# merge_state_dict / split_state_dict inverse
# --------------------------------------------------------------------------


def test_merge_and_split_state_dict_are_inverse():
    cfg = tiny_config()
    params, state = init_params(cfg, rng=5)

    merged = merge_state_dict(params, state)
    re_params, re_state = split_state_dict(merged)

    _assert_trees_equal(params, re_params)
    _assert_trees_equal(state, re_state)


def test_num_batches_tracked_dtype_int64_merged_int32_split():
    cfg = tiny_config()
    params, state = init_params(cfg, rng=5)

    merged = merge_state_dict(params, state)
    tracked_keys = [key for key in merged if key.endswith(".num_batches_tracked")]
    assert tracked_keys

    for key in tracked_keys:
        assert merged[key].dtype == np.int64

    _re_params, re_state = split_state_dict(merged)
    for key in tracked_keys:
        assert re_state[key].dtype == jnp.int32


# --------------------------------------------------------------------------
# save_train_checkpoint / load_train_checkpoint
# --------------------------------------------------------------------------


def test_train_checkpoint_round_trip_params_state_optimiser_step(tmp_path):
    cfg = tiny_config()
    params, state = init_params(cfg, rng=7)

    train_config = TrainConfig(lr=0.05, momentum=0.9, weight_decay=5e-4, max_iters=100)
    optimizer = sgd_with_momentum(
        poly_schedule(train_config),
        momentum=train_config.momentum,
        weight_decay=train_config.weight_decay,
    )
    opt_state = optimizer.init(params)
    # Perturb the momentum buffer/count so the round-trip check is non-trivial.
    opt_state = {
        "momentum": jax.tree.map(lambda x: x + 0.1, opt_state["momentum"]),
        "count": jnp.asarray(3, jnp.int32),
    }
    train_state = TrainState(params=params, state=state, opt_state=opt_state, step=3)

    path = save_train_checkpoint(tmp_path / "train.gcjax.npz", cfg, train_state)
    loaded_cfg, loaded_state, header = load_train_checkpoint(path)

    assert loaded_cfg == cfg
    assert loaded_state.step == 3
    assert header["step"] == 3

    _assert_trees_equal(params, loaded_state.params)
    _assert_trees_equal(state, loaded_state.state)
    _assert_trees_equal(opt_state["momentum"], loaded_state.opt_state["momentum"])
    assert int(loaded_state.opt_state["count"]) == 3

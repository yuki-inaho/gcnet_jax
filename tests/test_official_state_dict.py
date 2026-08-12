"""Tests for gcnet_jax.torch_import (loading official .pth checkpoints)."""

from __future__ import annotations

import sys

import pytest
from conftest import ckpt_keys_path, official_checkpoint, require_torch, require_weights

from gcnet_jax.config import get_config
from gcnet_jax.torch_import import load_official_state_dict, load_official_weights

pytestmark = [pytest.mark.needs_torch, pytest.mark.needs_weights]


@pytest.mark.parametrize("variant", ["s", "m", "l"])
def test_load_official_weights_matches_expected_structure(variant):
    require_torch()
    require_weights(variant)

    config = get_config(variant)
    path = official_checkpoint(variant)

    _params, _state, report, _meta = load_official_weights(path, config)

    assert report.ok
    assert report.missing == ()
    assert report.unexpected == ()
    assert report.shape_mismatch == ()

    dump_lines = ckpt_keys_path(variant).read_text(encoding="utf-8").splitlines()
    assert report.num_tensors == len(dump_lines)


def test_load_official_state_dict_does_not_require_mmengine():
    require_torch()
    require_weights("s")

    state_dict, _meta = load_official_state_dict(official_checkpoint("s"))

    assert len(state_dict) > 0
    assert "mmengine" not in sys.modules

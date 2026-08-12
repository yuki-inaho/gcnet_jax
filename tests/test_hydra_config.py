"""Tests for the Hydra-based training configuration (`gcnet_jax.conf`, `conf/`).

CPU-only and fast: every test either just composes YAML (no filesystem/model
work) or runs a deliberately tiny model/dataset, mirroring
``tests/test_train_smoke.py``.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import tiny_config
from hydra import compose, initialize_config_dir

import gcnet_jax.conf as conf_module
from gcnet_jax.checkpoint import save_checkpoint
from gcnet_jax.cli.train_hydra import run
from gcnet_jax.config import TrainConfig, get_config
from gcnet_jax.params import init_params
from gcnet_jax.transfer import transfer_init

ROOT = Path(__file__).resolve().parents[1]
CONF_DIR = ROOT / "conf"


def _compose(overrides: list[str] | None = None):
    """Compose ``conf/train.yaml`` (schemas are registered by importing `gcnet_jax.conf`)."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        return compose(config_name="train", overrides=overrides or [])


# ---------------------------------------------------------------------------
# 1. Every YAML under conf/ composes.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("data", ["cityscapes", "synthetic", "drive"])
@pytest.mark.parametrize("model", ["gcnet_s", "gcnet_m", "gcnet_l"])
def test_train_yaml_composes_for_every_model_and_data_group(data: str, model: str) -> None:
    cfg = _compose([f"data={data}", f"model={model}"])
    assert cfg.data.kind in {"cityscapes", "synthetic", "paired"}
    assert cfg.model.name.startswith("gcnet-")


def test_experiment_drive_finetune_composes() -> None:
    cfg = _compose(["+experiment=drive_finetune"])
    assert cfg.model.variant is None
    assert cfg.model.num_classes == 2
    assert cfg.data.kind == "paired"
    assert cfg.train.max_iters == 4000
    assert cfg.train.batch_size == 8
    assert cfg.train.lr == 0.01
    assert list(cfg.train.class_weight) == [1.0, 1.0]
    assert cfg.train.ohem_min_kept == 22020
    assert cfg.run.pretrained == "temp/weights/gcnet_s_cityscapes.pth"
    assert cfg.run.conv_impl == "gemm"


# ---------------------------------------------------------------------------
# 2. to_model_config on gcnet_s|m|l equals get_config("s"|"m"|"l") exactly.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["s", "m", "l"])
def test_to_model_config_matches_official_variant_exactly(variant: str) -> None:
    cfg = _compose([f"model=gcnet_{variant}"])
    assert conf_module.to_model_config(cfg.model) == get_config(variant)


# ---------------------------------------------------------------------------
# 3. to_train_config produces tuples (not lists) for the list-typed fields.
# ---------------------------------------------------------------------------
def test_to_train_config_produces_tuples_and_matches_the_default_recipe() -> None:
    cfg = _compose()
    train_config = conf_module.to_train_config(cfg.train, conv_impl=cfg.run.conv_impl)

    assert isinstance(train_config.crop_size, tuple)
    assert isinstance(train_config.base_scale, tuple)
    assert isinstance(train_config.ratio_range, tuple)
    assert isinstance(train_config.class_weight, tuple)

    # conf/train.yaml + conf/optim/poly_sgd.yaml reproduce TrainConfig()'s
    # official-recipe defaults exactly.
    assert train_config == TrainConfig()


# ---------------------------------------------------------------------------
# 4. Command-line style overrides land in the converted TrainConfig.
# ---------------------------------------------------------------------------
def test_overrides_reach_the_converted_train_config() -> None:
    cfg = _compose(["train.max_iters=7", "run.conv_impl=gemm"])
    train_config = conf_module.to_train_config(cfg.train, conv_impl=cfg.run.conv_impl)
    assert train_config.max_iters == 7
    # `run.conv_impl` (an environment concern), not `train.conv_impl`, wins.
    assert train_config.conv_impl == "gemm"


# ---------------------------------------------------------------------------
# 5. transfer_init copies everything except the 4 classifier tensors.
# ---------------------------------------------------------------------------
def test_transfer_init_reinitialises_only_the_classifier_heads(tmp_path: Path) -> None:
    src_cfg = tiny_config()  # num_classes=19
    dst_cfg = dataclasses.replace(src_cfg, num_classes=2)

    params, state = init_params(src_cfg, 0)
    ckpt_path = save_checkpoint(tmp_path / "src19.gcjax.npz", src_cfg, params, state)

    new_params, new_state, report = transfer_init(dst_cfg, ckpt_path, seed=1)

    assert len(report.reinitialised) == 4
    assert report.unused == 4  # the 4 old-shaped classifier tensors, unused on the source side
    assert set(report.reinitialised) == {
        "decode_head.conv_seg.weight",
        "decode_head.conv_seg.bias",
        "decode_head.aux_cls_seg_c4.weight",
        "decode_head.aux_cls_seg_c4.bias",
    }
    assert report.copied == len(new_params) + len(new_state) - len(report.reinitialised)


# ---------------------------------------------------------------------------
# 6. End-to-end tiny run: synthetic dataset, shrunk model, a handful of iters.
# ---------------------------------------------------------------------------
def test_end_to_end_tiny_run_writes_expected_artifacts(tmp_path: Path) -> None:
    overrides = [
        f"train.work_dir={tmp_path}",
        "model.channels=8",
        "model.ppm_channels=16",
        "model.head_channels=16",
        "model.num_blocks_per_stage=[2,2,[2,2],[2,2],[2,2]]",
        "train.max_iters=6",
        "train.batch_size=2",
        "data.crop_size=[64,64]",
        "train.ohem_min_kept=256",
        "train.eval_at_end=true",
    ]
    cfg = _compose(overrides)
    result = run(cfg)

    work_dir = result["work_dir"]
    assert work_dir == tmp_path
    assert (work_dir / "config.yaml").exists()
    assert (work_dir / "train_log.jsonl").exists()
    assert (work_dir / "metrics.json").exists()

    losses = [record["loss"] for record in result["history"]]
    assert len(losses) == 6
    assert np.all(np.isfinite(losses))

    metrics = json.loads((work_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics == result["metrics"]
    assert np.isfinite(metrics["mIoU"])
    assert np.isfinite(metrics["aAcc"])

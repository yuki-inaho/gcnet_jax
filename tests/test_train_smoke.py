"""End-to-end training smoke test: synthetic data -> training loop -> checkpoint -> eval.

Kept deliberately tiny (small model, small images, 40 iterations) so it runs in
about a minute on CPU while still exercising the full pipeline: data loading,
the OHEM losses on both heads, SGD+momentum, checkpointing/resuming and
``evaluate``.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import tiny_config

from gcnet_jax.config import TrainConfig
from gcnet_jax.data.cityscapes import CityscapesDataset, iterate_batches
from gcnet_jax.data.synthetic import make_synthetic_cityscapes
from gcnet_jax.data.transforms import PipelineConfig, TrainPipeline, ValPipeline
from gcnet_jax.structure import build_structure
from gcnet_jax.train import evaluate, load_train_checkpoint, train

_PIPELINE_CONFIG = PipelineConfig(scale=(192, 96), ratio_range=(0.75, 1.25), crop_size=(64, 64))


@pytest.fixture
def synthetic_root(tmp_path):
    # 2:1 aspect ratio, matching the pipeline's scale, so a random resize +
    # ratio jitter never shrinks below the (64, 64) crop in either dimension.
    return make_synthetic_cityscapes(
        tmp_path / "cityscapes",
        num_train=8,
        num_val=4,
        height=128,
        width=256,
        seed=0,
    )


def _train_batches(root, batch_size: int, seed: int):
    dataset = CityscapesDataset(root, split="train")
    pipeline = TrainPipeline(_PIPELINE_CONFIG)
    rng = np.random.default_rng(seed)
    return iterate_batches(
        dataset, pipeline, batch_size=batch_size, rng=rng, shuffle=True, infinite=True
    )


def _val_batches(root, batch_size: int, seed: int):
    dataset = CityscapesDataset(root, split="val")
    pipeline = ValPipeline(_PIPELINE_CONFIG)
    rng = np.random.default_rng(seed)
    return iterate_batches(
        dataset, pipeline, batch_size=batch_size, rng=rng, shuffle=False, infinite=False
    )


def test_train_smoke_loss_decreases_and_checkpoints_written(tmp_path, synthetic_root):
    cfg = tiny_config()
    train_config = TrainConfig(
        max_iters=40,
        log_interval=10,
        ckpt_interval=20,
        ohem_min_kept=256,
        batch_size=2,
        lr=0.05,
    )
    work_dir = tmp_path / "work"

    train_state, history = train(
        cfg,
        train_config,
        _train_batches(synthetic_root, train_config.batch_size, seed=1),
        work_dir=work_dir,
        seed=0,
        log_fn=lambda _msg: None,
    )

    assert len(history) == 40
    losses = [record["loss"] for record in history]
    assert np.all(np.isfinite(losses))
    assert np.mean(losses[-10:]) < np.mean(losses[:10])

    log_path = work_dir / "train_log.jsonl"
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 40

    assert (work_dir / "latest.gcjax.npz").exists()
    assert (work_dir / "iter_20.gcjax.npz").exists()

    # -- resume from `latest`: exact restoration, then a few more iterations --
    resumed_cfg, resumed_state, _header = load_train_checkpoint(work_dir / "latest.gcjax.npz")
    assert resumed_cfg == cfg
    assert resumed_state.step == train_state.step
    for key, value in train_state.params.items():
        np.testing.assert_array_equal(np.asarray(resumed_state.params[key]), np.asarray(value))
    for key, value in train_state.state.items():
        np.testing.assert_array_equal(np.asarray(resumed_state.state[key]), np.asarray(value))

    resumed_train_config = TrainConfig(
        max_iters=train_config.max_iters + 5,
        log_interval=10,
        ckpt_interval=20,
        ohem_min_kept=256,
        batch_size=2,
        lr=0.05,
    )
    final_state, more_history = train(
        cfg,
        resumed_train_config,
        _train_batches(synthetic_root, train_config.batch_size, seed=2),
        work_dir=work_dir,
        init_state=resumed_state,
        log_fn=lambda _msg: None,
    )
    assert final_state.step == 45
    assert len(more_history) == 5

    # -- evaluate --
    structure = build_structure(cfg)
    metrics = evaluate(
        structure,
        final_state.params,
        final_state.state,
        _val_batches(synthetic_root, batch_size=2, seed=3),
    )
    assert np.isfinite(metrics["mIoU"])
    assert np.isfinite(metrics["aAcc"])
    assert 0.0 <= metrics["mIoU"] <= 1.0
    assert 0.0 <= metrics["aAcc"] <= 1.0

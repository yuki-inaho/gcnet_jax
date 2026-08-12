"""``gcnet-train-hydra``: Hydra-configured training entry point.

A composable counterpart to :mod:`gcnet_jax.cli.train` (kept working
unmodified). Examples::

    uv run gcnet-train-hydra                              # synthetic self-test
    uv run gcnet-train-hydra data=cityscapes data.root=/path/to/cityscapes
    uv run gcnet-train-hydra +experiment=drive_finetune

``run(cfg)`` is the Hydra-independent core (used directly by tests via
``hydra.compose``); ``main`` just wraps it with ``@hydra.main``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import hydra
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from gcnet_jax.conf import to_model_config, to_pipeline_config, to_train_config
from gcnet_jax.data import (
    CityscapesDataset,
    DatasetMeta,
    PairedSegmentationDataset,
    TrainPipeline,
    ValPipeline,
    iterate_batches,
    make_synthetic_cityscapes,
)
from gcnet_jax.metrics import ConfusionMatrix
from gcnet_jax.structure import build_structure
from gcnet_jax.train import (
    TrainState,
    load_train_checkpoint,
    make_eval_step,
    poly_schedule,
    sgd_with_momentum,
    train,
)
from gcnet_jax.transfer import transfer_init

_CONF_DIR = Path(__file__).resolve().parents[3] / "conf"

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------
def build_datasets(data_conf: DictConfig, *, seed: int) -> tuple[Any, Any, Path | None]:
    """Build ``(train_dataset, val_dataset, fov_dir)`` from ``DataConf``."""
    kind = data_conf.kind
    if kind == "cityscapes":
        root = Path(data_conf.root)
        return CityscapesDataset(root, "train"), CityscapesDataset(root, "val"), None

    if kind == "synthetic":
        root = Path(data_conf.root)
        make_synthetic_cityscapes(
            root,
            num_train=data_conf.num_train,
            num_val=data_conf.num_val,
            height=data_conf.height,
            width=data_conf.width,
            seed=seed,
        )
        return CityscapesDataset(root, "train"), CityscapesDataset(root, "val"), None

    if kind == "paired":
        meta = DatasetMeta(
            classes=tuple(data_conf.classes),
            palette=tuple(tuple(p) for p in data_conf.palette),
        )
        kwargs = {
            "meta": meta,
            "mask_stem_suffix": data_conf.mask_stem_suffix,
            "binarize_threshold": data_conf.binarize_threshold,
        }
        train_ds = PairedSegmentationDataset(
            data_conf.train_image_dir, data_conf.train_mask_dir, **kwargs
        )
        val_ds = PairedSegmentationDataset(
            data_conf.val_image_dir, data_conf.val_mask_dir, **kwargs
        )
        fov_dir = Path(data_conf.fov_dir) if data_conf.fov_dir else None
        return train_ds, val_ds, fov_dir

    raise ValueError(f"unknown data.kind: {kind!r}")


# ---------------------------------------------------------------------------
# Evaluation (whole-image, with an optional field-of-view mask)
# ---------------------------------------------------------------------------
def _evaluate(
    structure, params, state, dataset, pipeline: ValPipeline, *, fov_dir, ignore_index, conv_impl
) -> dict[str, Any]:
    step = make_eval_step(structure, conv_impl=conv_impl)
    matrix = ConfusionMatrix(structure.config.num_classes, ignore_index=ignore_index)
    for index in range(len(dataset)):
        sample = dataset[index]
        image, label = pipeline(sample)
        prediction = np.asarray(step(params, state, jnp.asarray(image[None])))[0]
        if fov_dir is not None:
            fov_path = fov_dir / f"{Path(sample['img_path']).stem}.png"
            if fov_path.exists():
                fov = cv2.imread(str(fov_path), cv2.IMREAD_UNCHANGED)
                label = np.where(fov > 0, label, ignore_index).astype(np.int32)
        matrix.update(prediction, label)
    return matrix.compute()


def _per_class_iou(classes: tuple[str, ...], iou: np.ndarray) -> dict[str, float | None]:
    return {
        name: (float(value) if np.isfinite(value) else None)
        for name, value in zip(classes, iou, strict=True)
    }


# ---------------------------------------------------------------------------
# Core driver (Hydra-independent, directly testable)
# ---------------------------------------------------------------------------
def _resolve_work_dir(cfg: DictConfig) -> Path:
    """Prefer Hydra's resolved per-run output dir; fall back to ``train.work_dir``
    when there is no active Hydra job (e.g. composed via ``hydra.compose`` in tests)."""
    try:
        from hydra.core.hydra_config import HydraConfig

        return Path(HydraConfig.get().runtime.output_dir)
    except ValueError:
        return Path(cfg.train.work_dir)


def run(cfg: DictConfig) -> dict[str, Any]:
    """Resolve ``cfg``, run training, optionally evaluate, and return the metrics."""
    logging.basicConfig(level=getattr(logging, str(cfg.run.log_level).upper(), logging.INFO))
    np.random.seed(cfg.run.seed)

    work_dir = _resolve_work_dir(cfg)
    work_dir.mkdir(parents=True, exist_ok=True)

    resolved_yaml = OmegaConf.to_yaml(cfg)
    print(resolved_yaml)
    (work_dir / "config.yaml").write_text(resolved_yaml, encoding="utf-8")

    model_config = to_model_config(cfg.model)
    train_config = to_train_config(cfg.train, conv_impl=cfg.run.conv_impl)
    pipeline_config = to_pipeline_config(cfg.data)

    train_ds, val_ds, fov_dir = build_datasets(cfg.data, seed=cfg.run.seed)
    log.info("train=%d val=%d (kind=%s)", len(train_ds), len(val_ds), cfg.data.kind)

    rng = np.random.default_rng(cfg.run.seed)
    batches = iterate_batches(
        train_ds, TrainPipeline(pipeline_config), train_config.batch_size, rng
    )

    init_state: TrainState | None = None
    if cfg.train.resume:
        _, init_state, header = load_train_checkpoint(cfg.train.resume)
        log.info("resumed from %s at iteration %s", cfg.train.resume, header.get("step"))
    elif cfg.run.pretrained:
        params, state, report = transfer_init(model_config, cfg.run.pretrained, seed=cfg.run.seed)
        log.info(report.summary())
        optimizer = sgd_with_momentum(
            poly_schedule(train_config),
            momentum=train_config.momentum,
            weight_decay=train_config.weight_decay,
        )
        init_state = TrainState(params, state, optimizer.init(params), step=0)

    final_state, history = train(
        model_config,
        train_config,
        batches,
        work_dir=work_dir,
        init_state=init_state,
        seed=cfg.run.seed,
        log_fn=log.info,
    )

    metrics: dict[str, Any] = {}
    if cfg.train.eval_at_end:
        structure = build_structure(model_config)
        raw = _evaluate(
            structure,
            final_state.params,
            final_state.state,
            val_ds,
            ValPipeline(pipeline_config),
            fov_dir=fov_dir,
            ignore_index=train_config.ignore_index,
            conv_impl=train_config.conv_impl,
        )
        metrics = {
            "mIoU": raw["mIoU"],
            "aAcc": raw["aAcc"],
            "mAcc": raw["mAcc"],
            "IoU_per_class": _per_class_iou(val_ds.classes, raw["IoU"]),
        }
        metrics_json = json.dumps(metrics, indent=2) + "\n"
        (work_dir / "metrics.json").write_text(metrics_json, encoding="utf-8")
        log.info("val metrics: %s", json.dumps(metrics, indent=2))

    return {"history": history, "metrics": metrics, "work_dir": work_dir}


@hydra.main(version_base=None, config_path=str(_CONF_DIR), config_name="train")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()

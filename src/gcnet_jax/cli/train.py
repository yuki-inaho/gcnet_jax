"""``gcnet-train``: train GCNet on Cityscapes (or on a synthetic smoke dataset)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import TrainConfig, get_config, load_config
from ..data import (
    CityscapesDataset,
    PipelineConfig,
    TrainPipeline,
    ValPipeline,
    iterate_batches,
    make_synthetic_cityscapes,
)
from ..structure import build_structure
from ..train import evaluate, load_train_checkpoint, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train GCNet with the official Cityscapes recipe "
            "(OHEM cross entropy, SGD + poly LR, iteration based)."
        )
    )
    parser.add_argument("--variant", default="s", choices=["s", "m", "l"])
    parser.add_argument("--config", default=None, help="JSON config overriding --variant")
    parser.add_argument("--data-root", default=None, help="Cityscapes root directory")
    parser.add_argument(
        "--synthetic",
        default=None,
        help="generate a synthetic Cityscapes-layout dataset at this path and train on it",
    )
    parser.add_argument("--work-dir", default="./work_dirs/gcnet", help="output directory")
    parser.add_argument("--resume", default=None, help="resume from a train checkpoint")

    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--crop-size", default=None, help="H,W")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--ckpt-interval", type=int, default=None)
    parser.add_argument("--ohem-min-kept", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--eval", action="store_true", help="run a val-split mIoU evaluation afterwards"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny synthetic run used as a self test (40 iterations, 64x64 crops)",
    )
    return parser


def _train_config(args: argparse.Namespace) -> TrainConfig:
    defaults = TrainConfig()
    crop = (
        tuple(int(v) for v in args.crop_size.split(","))
        if args.crop_size
        else defaults.crop_size
    )
    return TrainConfig(
        crop_size=crop,  # type: ignore[arg-type]
        batch_size=args.batch_size or defaults.batch_size,
        max_iters=args.max_iters or defaults.max_iters,
        lr=defaults.lr if args.lr is None else args.lr,
        log_interval=args.log_interval or defaults.log_interval,
        ckpt_interval=args.ckpt_interval or defaults.ckpt_interval,
        ohem_min_kept=args.ohem_min_kept or defaults.ohem_min_kept,
        seed=defaults.seed if args.seed is None else args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.smoke:
        args.synthetic = args.synthetic or str(Path(args.work_dir) / "synthetic_data")
        args.max_iters = args.max_iters or 40
        args.batch_size = args.batch_size or 2
        args.crop_size = args.crop_size or "64,64"
        args.log_interval = args.log_interval or 10
        args.ckpt_interval = args.ckpt_interval or 20
        args.ohem_min_kept = args.ohem_min_kept or 256
        if args.lr is None:
            args.lr = 0.05

    config = load_config(args.config) if args.config else get_config(args.variant)
    train_config = _train_config(args)

    if args.synthetic:
        root = Path(args.synthetic)
        make_synthetic_cityscapes(
            root, num_train=8, num_val=4, height=96, width=192, seed=train_config.seed
        )
        pipeline_config = PipelineConfig(
            scale=(192, 96), ratio_range=(0.75, 1.25), crop_size=train_config.crop_size
        )
    elif args.data_root:
        root = Path(args.data_root)
        pipeline_config = PipelineConfig(
            scale=train_config.base_scale,
            ratio_range=train_config.ratio_range,
            crop_size=train_config.crop_size,
            cat_max_ratio=train_config.cat_max_ratio,
            flip_prob=train_config.flip_prob,
        )
    else:
        raise SystemExit("pass --data-root <cityscapes> or --synthetic <path> (or --smoke)")

    dataset = CityscapesDataset(root, "train")
    print(f"train images: {len(dataset)} from {root}")
    rng = np.random.default_rng(train_config.seed)
    batches = iterate_batches(
        dataset, TrainPipeline(pipeline_config), train_config.batch_size, rng
    )

    init_state = None
    if args.resume:
        config, init_state, header = load_train_checkpoint(args.resume)
        print(f"resumed from {args.resume} at iteration {header.get('step')}")

    state, history = train(
        config,
        train_config,
        batches,
        work_dir=args.work_dir,
        init_state=init_state,
        seed=train_config.seed,
    )
    losses = [record["loss"] for record in history]
    if losses:
        head = float(np.mean(losses[: min(10, len(losses))]))
        tail = float(np.mean(losses[-min(10, len(losses)) :]))
        print(f"loss: first={head:.4f} last={tail:.4f} finite={bool(np.isfinite(losses).all())}")

    if args.eval:
        val = CityscapesDataset(root, "val")
        val_batches = iterate_batches(
            val, ValPipeline(pipeline_config), 1, rng, shuffle=False, infinite=False
        )
        metrics = evaluate(build_structure(config), state.params, state.state, val_batches)
        printable = {k: v for k, v in metrics.items() if not isinstance(v, np.ndarray)}
        print("val:", json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

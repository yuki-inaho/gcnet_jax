"""``gcnet-import-ckpt``: convert an official ``.pth`` into a ``.gcjax.npz``."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..checkpoint import save_checkpoint
from ..reparam import reparameterize
from ._common import add_model_arguments, describe, resolve_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Import an official GCNet PyTorch checkpoint into the pickle-free "
            ".gcjax.npz container used by the JAX runtime."
        )
    )
    add_model_arguments(parser)
    parser.add_argument("--out", required=True, help="destination .gcjax.npz path")
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="also reparameterise every GCBlock into its single 3x3 inference form",
    )
    parser.add_argument(
        "--keep-aux",
        action="store_true",
        help="keep the training-only auxiliary head when --deploy is given",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ..torch_import import load_official_weights

    config = resolve_config(args)
    print(describe(config))

    params, state, report, meta = load_official_weights(Path(args.weights), config)
    print(report.summary())
    if not report.ok:
        return 1

    deploy = bool(args.deploy)
    if deploy:
        params, state = reparameterize(params, state, config, include_aux=args.keep_aux)

    written = save_checkpoint(
        args.out,
        config,
        params,
        state,
        deploy=deploy,
        meta={"source": Path(args.weights).name, "source_meta": meta},
    )
    print(f"wrote {written} ({written.stat().st_size / 1e6:.1f} MB, deploy={deploy})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

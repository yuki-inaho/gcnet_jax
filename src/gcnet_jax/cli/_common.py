"""Shared helpers for the command line entry points."""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

from ..checkpoint import Checkpoint, load_checkpoint
from ..config import GCNetConfig, get_config, load_config
from ..structure import build_structure

__all__ = [
    "add_model_arguments",
    "resolve_model",
    "variant_from_path",
]


def add_model_arguments(parser: argparse.ArgumentParser, *, require: bool = True) -> None:
    """Add the ``--weights``/``--variant``/``--config`` trio to ``parser``."""
    parser.add_argument(
        "--weights",
        required=require,
        help="official .pth checkpoint or a .gcjax.npz produced by gcnet-import-ckpt",
    )
    parser.add_argument(
        "--variant",
        default=None,
        choices=["s", "m", "l"],
        help="GCNet variant; inferred from the file name when omitted",
    )
    parser.add_argument(
        "--config", default=None, help="JSON configuration overriding --variant"
    )
    parser.add_argument(
        "--num-classes", type=int, default=19, help="number of segmentation classes"
    )


def variant_from_path(path: str | Path) -> str:
    """Guess ``s``/``m``/``l`` from a file name such as ``gcnet_s_cityscapes.pth``."""
    name = Path(path).name.lower()
    for variant in ("s", "m", "l"):
        for token in (f"gcnet_{variant}", f"gcnet-{variant}", f"_{variant}_"):
            if token in name:
                return variant
    raise ValueError(
        f"cannot infer the GCNet variant from {name!r}; pass --variant explicitly"
    )


def resolve_config(args: argparse.Namespace) -> GCNetConfig:
    if args.config:
        return load_config(args.config)
    variant = args.variant or variant_from_path(args.weights)
    return get_config(variant, num_classes=args.num_classes)


def resolve_model(
    args: argparse.Namespace,
) -> tuple[GCNetConfig, dict[str, jax.Array], dict[str, jax.Array], bool]:
    """Load ``(config, params, state, deploy)`` from ``--weights``.

    Accepts both the official PyTorch ``.pth`` (requires the ``torch`` extra)
    and the pickle-free ``.gcjax.npz`` container.
    """
    path = Path(args.weights)
    if path.suffix == ".npz" or path.name.endswith(".gcjax.npz"):
        checkpoint: Checkpoint = load_checkpoint(path)
        return checkpoint.config, checkpoint.params, checkpoint.state, checkpoint.deploy

    from ..torch_import import load_official_weights

    config = resolve_config(args)
    params, state, report, _ = load_official_weights(path, config)
    print(report.summary())
    return config, params, state, False


def describe(config: GCNetConfig) -> str:
    structure = build_structure(config)
    from ..params import count_parameters

    return (
        f"{config.name}: channels={config.channels} ppm={config.ppm_channels} "
        f"head={config.head_channels} classes={config.num_classes} | "
        f"train params={count_parameters(structure):,} "
        f"deploy params={count_parameters(structure, deploy=True):,}"
    )

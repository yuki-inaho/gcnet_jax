"""Transfer-learning initialisation: copy shape-compatible tensors from a checkpoint.

Library version of ``temp/experiments/drive/train_drive.py``'s
``transfer_init``. Because JAX parameter names *are* the official PyTorch
``state_dict`` keys (see :mod:`gcnet_jax.params`), "copy what still fits" is a
plain shape comparison per key: fine-tuning e.g. the 19-class Cityscapes
checkpoint on a 2-class dataset only re-initialises the two classifier
convolutions (weight + bias, main and auxiliary head -- four tensors).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp

from .checkpoint import load_checkpoint
from .config import GCNetConfig
from .params import init_params, split_state_dict
from .torch_import import load_official_state_dict

__all__ = ["TransferReport", "transfer_init"]


@dataclass(frozen=True, slots=True)
class TransferReport:
    """Outcome of :func:`transfer_init`."""

    copied: int
    reinitialised: tuple[str, ...]
    unused: int

    def summary(self) -> str:
        return (
            f"transfer: copied={self.copied} "
            f"reinitialised={len(self.reinitialised)} -> {list(self.reinitialised)} "
            f"unused={self.unused}"
        )


def transfer_init(
    config: GCNetConfig, checkpoint: str | Path, *, seed: int = 0
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], TransferReport]:
    """Initialise ``config`` fresh, then overwrite every shape-compatible tensor
    from ``checkpoint``.

    Args:
        config: Target architecture (e.g. Cityscapes ``s`` variant with
            ``num_classes=2`` for DRIVE).
        checkpoint: Either an official ``.pth`` (loaded via
            ``gcnet_jax.torch_import.load_official_state_dict``) or a
            ``.gcjax.npz`` (loaded via ``gcnet_jax.checkpoint.load_checkpoint``);
            dispatched on the file suffix.
        seed: PRNG seed for the fresh initialisation of tensors that do not
            transfer (shape mismatch or missing from the checkpoint).

    Returns:
        ``(params, state, report)``.
    """
    path = Path(checkpoint)
    params, state = init_params(config, seed)

    if path.suffix == ".npz":
        source = load_checkpoint(path)
        src_params, src_state = source.params, source.state
    else:
        raw, _meta = load_official_state_dict(path)
        src_params, src_state = split_state_dict(raw)

    copied = 0
    reinitialised: list[str] = []
    for target, source_dict in ((params, src_params), (state, src_state)):
        for key, value in target.items():
            candidate = source_dict.get(key)
            if candidate is not None and tuple(candidate.shape) == tuple(value.shape):
                target[key] = jnp.asarray(candidate, value.dtype)
                copied += 1
            else:
                reinitialised.append(key)

    unused = (len(src_params) + len(src_state)) - copied
    report = TransferReport(copied=copied, reinitialised=tuple(reinitialised), unused=unused)
    return params, state, report

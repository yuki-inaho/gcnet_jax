"""``.gcjax.npz`` checkpoint container.

A checkpoint is a plain ``numpy`` ``.npz`` archive, so loading never unpickles
anything and never needs PyTorch.  Arrays are stored under their official
``state_dict`` key; a single ``__meta__`` entry carries a JSON blob describing
the model configuration and provenance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import GCNetConfig, load_config
from .params import merge_state_dict, split_state_dict

__all__ = ["Checkpoint", "load_checkpoint", "save_checkpoint"]

_META_KEY = "__meta__"
_FORMAT_VERSION = 1


@dataclass(slots=True)
class Checkpoint:
    """A loaded checkpoint."""

    config: GCNetConfig
    params: dict[str, jax.Array]
    state: dict[str, jax.Array]
    deploy: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Merge into a PyTorch-compatible ``state_dict``."""
        return merge_state_dict(self.params, self.state)


def save_checkpoint(
    path: str | Path,
    config: GCNetConfig,
    params: dict[str, jax.Array],
    state: dict[str, jax.Array],
    *,
    deploy: bool = False,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write ``params``/``state`` to ``path`` as a ``.gcjax.npz`` archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {}
    for name, value in merge_state_dict(params, state).items():
        payload[name] = value

    header = {
        "format_version": _FORMAT_VERSION,
        "deploy": bool(deploy),
        "config": config.to_dict(),
        "num_params": len(params),
        "num_buffers": len(state),
        **(meta or {}),
    }
    payload[_META_KEY] = np.frombuffer(
        json.dumps(header, ensure_ascii=False).encode("utf-8"), dtype=np.uint8
    )
    np.savez(target, **payload)

    # ``np.savez`` appends ``.npz`` when the name does not already end with it.
    written = target if target.suffix == ".npz" else target.with_name(target.name + ".npz")
    return written


def load_checkpoint(path: str | Path, *, config: GCNetConfig | None = None) -> Checkpoint:
    """Read a ``.gcjax.npz`` archive written by :func:`save_checkpoint`."""
    source = Path(path)
    with np.load(source, allow_pickle=False) as archive:
        names = [name for name in archive.files if name != _META_KEY]
        if _META_KEY in archive.files:
            header = json.loads(bytes(archive[_META_KEY]).decode("utf-8"))
        else:  # pragma: no cover - checkpoints always carry metadata
            header = {}
        state_dict = {name: np.asarray(archive[name]) for name in names}

    params, state = split_state_dict(state_dict)
    if config is None:
        raw = header.get("config")
        if raw is None:
            raise ValueError(
                f"{source} carries no configuration; pass config= explicitly"
            )
        config = _config_from_dict(raw)

    return Checkpoint(
        config=config,
        params=params,
        state=state,
        deploy=bool(header.get("deploy", False)),
        meta={k: v for k, v in header.items() if k not in {"config"}},
    )


def _config_from_dict(raw: dict[str, Any]) -> GCNetConfig:
    payload = dict(raw)
    blocks = payload["num_blocks_per_stage"]
    payload["num_blocks_per_stage"] = tuple(
        tuple(entry) if isinstance(entry, (list, tuple)) else int(entry) for entry in blocks
    )
    return GCNetConfig(**payload)


def to_device(tree: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Move a flat parameter dictionary onto the default JAX device."""
    return {name: jnp.asarray(value) for name, value in tree.items()}


# Re-exported for convenience so callers do not need to import ``config`` too.
__all__ += ["load_config", "to_device"]

"""Import official PyTorch checkpoints of ``github.com/gyyang23/GCNet``.

The published ``.pth`` files are MMEngine ``Runner`` checkpoints:

.. code-block:: text

    {'meta': ..., 'state_dict': OrderedDict(...), 'message_hub': ...,
     'optimizer': ..., 'param_schedulers': ...}

``message_hub`` pickles ``mmengine`` objects, so a plain
``torch.load(..., weights_only=True)`` refuses the file and a
``weights_only=False`` load would need ``mmengine`` installed *and* would
execute arbitrary pickle opcodes.

This module therefore drives ``torch.load`` with a custom ``pickle_module``
whose ``find_class`` only resolves ``torch``/``numpy``/``collections`` names and
substitutes an inert placeholder for everything else.  No OpenMMLab package is
required and no foreign code is executed.

``torch`` itself is imported lazily and is only needed here - the JAX runtime
never touches it.
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np

from .config import GCNetConfig
from .params import split_state_dict, state_dict_shapes
from .structure import build_structure

__all__ = [
    "ImportReport",
    "import_torch",
    "load_official_state_dict",
    "load_official_weights",
    "validate_state_dict",
]


def import_torch():
    """Import and return the optional ``torch`` module.

    This is the single place in the package that names PyTorch, which keeps the
    "the JAX runtime never needs torch" boundary checkable by a static import
    scan (see ``tests/test_dependency_boundary.py``).
    """
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
        raise ModuleNotFoundError(
            "this operation requires the optional 'torch' extra: uv sync --extra torch"
        ) from exc
    return torch


# Modules whose attributes the unpickler is allowed to resolve.  ``torch`` needs
# its tensor-rebuild helpers and storage classes; ``numpy`` and ``collections``
# cover the remaining container types written by ``torch.save``.
_ALLOWED_MODULE_PREFIXES = ("torch", "numpy", "collections", "_codecs")

# Only these ``builtins`` names may be resolved.
_ALLOWED_BUILTINS = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
    }
)


class _Placeholder:
    """Inert stand-in for a class the unpickler refuses to import."""

    __slots__ = ("__dict__",)

    def __new__(cls, *args: Any, **kwargs: Any) -> _Placeholder:
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unresolved checkpoint object>"


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that resolves only tensor-related names."""

    def find_class(self, module: str, name: str) -> Any:
        root = module.split(".", 1)[0]
        if root in {"builtins", "__builtin__"}:
            if name in _ALLOWED_BUILTINS:
                return getattr(__import__("builtins"), name)
            return _Placeholder
        if root in _ALLOWED_MODULE_PREFIXES:
            return super().find_class(module, name)
        # e.g. ``mmengine.logging.history_buffer.HistoryBuffer``
        return _Placeholder


class _RestrictedPickleModule:
    """Duck-typed ``pickle`` module accepted by ``torch.load(pickle_module=...)``."""

    Unpickler = _RestrictedUnpickler

    @staticmethod
    def load(file: io.IOBase, **kwargs: Any) -> Any:  # pragma: no cover - torch uses Unpickler
        return _RestrictedUnpickler(file, **kwargs).load()


def load_official_state_dict(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read the ``state_dict`` of an official checkpoint.

    Returns:
        ``(state_dict, meta)`` where ``state_dict`` maps official key names to
        ``float32``/``int64`` numpy arrays and ``meta`` is the checkpoint's
        ``meta`` dictionary (empty when the file is a bare ``state_dict``).
    """
    torch = import_torch()

    source = Path(path)
    payload = torch.load(
        source, map_location="cpu", pickle_module=_RestrictedPickleModule, weights_only=False
    )

    meta: dict[str, Any] = {}
    if isinstance(payload, dict) and "state_dict" in payload:
        raw = payload["state_dict"]
        candidate = payload.get("meta")
        if isinstance(candidate, dict):
            # Keep only small scalars; ``meta['cfg']`` is the whole training
            # config as a multi-kilobyte string and is not useful here.
            meta = {
                key: value
                for key, value in candidate.items()
                if isinstance(value, (int, float, bool))
                or (isinstance(value, str) and len(value) <= 256)
            }
    else:
        raw = payload

    if not isinstance(raw, dict):
        raise ValueError(f"{source} does not contain a state_dict")

    state_dict: dict[str, np.ndarray] = {}
    for key, value in raw.items():
        name = key.removeprefix("module.")
        if not hasattr(value, "detach"):
            continue
        state_dict[name] = value.detach().cpu().numpy()
    return state_dict, meta


@dataclass(slots=True)
class ImportReport:
    """Outcome of matching a checkpoint against the expected structure."""

    variant: str
    deploy: bool
    num_tensors: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    shape_mismatch: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatch)

    def summary(self) -> str:
        status = "OK" if self.ok else "MISMATCH"
        return (
            f"[{status}] {self.variant} deploy={self.deploy} tensors={self.num_tensors} "
            f"missing={len(self.missing)} unexpected={len(self.unexpected)} "
            f"shape_mismatch={len(self.shape_mismatch)}"
        )


def validate_state_dict(
    state_dict: dict[str, np.ndarray],
    config: GCNetConfig,
    *,
    deploy: bool = False,
    include_aux: bool = True,
) -> ImportReport:
    """Compare a checkpoint against the key/shape set derived from ``config``."""
    expected = state_dict_shapes(build_structure(config), deploy=deploy, include_aux=include_aux)
    missing = tuple(key for key in expected if key not in state_dict)
    unexpected = tuple(key for key in state_dict if key not in expected)
    mismatch = tuple(
        (key, tuple(np.shape(state_dict[key])), shape)
        for key, shape in expected.items()
        if key in state_dict and tuple(np.shape(state_dict[key])) != shape
    )
    return ImportReport(
        variant=config.name,
        deploy=deploy,
        num_tensors=len(state_dict),
        missing=missing,
        unexpected=unexpected,
        shape_mismatch=mismatch,
    )


def load_official_weights(
    path: str | Path,
    config: GCNetConfig,
    *,
    deploy: bool = False,
    include_aux: bool = True,
    strict: bool = True,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], ImportReport, dict[str, Any]]:
    """Load an official ``.pth`` into JAX parameter dictionaries.

    Because the JAX parameter names *are* the official ``state_dict`` keys, this
    is an identity mapping: no renaming, no transposition.

    Raises:
        ValueError: If ``strict`` and the checkpoint does not match the expected
            key/shape set exactly.
    """
    state_dict, meta = load_official_state_dict(path)
    report = validate_state_dict(state_dict, config, deploy=deploy, include_aux=include_aux)
    if strict and not report.ok:
        details = []
        if report.missing:
            details.append(f"missing={list(report.missing[:8])}")
        if report.unexpected:
            details.append(f"unexpected={list(report.unexpected[:8])}")
        if report.shape_mismatch:
            details.append(f"shape_mismatch={list(report.shape_mismatch[:8])}")
        raise ValueError(f"checkpoint {path} does not match {config.name}: " + "; ".join(details))

    expected = set(
        state_dict_shapes(build_structure(config), deploy=deploy, include_aux=include_aux)
    )
    filtered = {key: value for key, value in state_dict.items() if key in expected}
    params, state = split_state_dict(filtered)
    return params, state, report, meta

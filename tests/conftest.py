"""Shared fixtures and helpers for the ``gcnet_jax`` test suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from gcnet_jax.config import GCNetConfig

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "temp" / "weights"
NOTES_DIR = ROOT / "temp" / "notes"
REFERENCE_TORCH_PATH = ROOT / "reference_torch" / "gcnet_torch_reference.py"


def official_checkpoint(variant: str) -> Path:
    """Path to the official ``gcnet_{variant}_cityscapes.pth`` checkpoint."""
    return WEIGHTS_DIR / f"gcnet_{variant}_cityscapes.pth"


def ckpt_keys_path(variant: str) -> Path:
    """Path to the ``key<TAB>[shape]<TAB>dtype`` dump of the official checkpoint."""
    return NOTES_DIR / f"ckpt_keys_gcnet_{variant}.txt"


def _torch_importable() -> bool:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def require_weights(variant: str) -> None:
    """Skip the calling test when the official checkpoint for ``variant`` is absent."""
    if not official_checkpoint(variant).exists():
        pytest.skip(f"official checkpoint for gcnet-{variant} not found under {WEIGHTS_DIR}")


def require_torch() -> None:
    """Skip the calling test when the optional ``torch`` extra is not installed."""
    if not _torch_importable():
        pytest.skip("torch is not installed (uv sync --extra torch)")


@pytest.fixture(scope="session")
def torch_reference_module() -> ModuleType:
    """Load ``reference_torch/gcnet_torch_reference.py`` by path (it has no ``__init__.py``)."""
    require_torch()
    spec = importlib.util.spec_from_file_location("gcnet_torch_reference", REFERENCE_TORCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tiny_config() -> GCNetConfig:
    """A small, fast-to-run architecture used by tests that don't need real weights."""
    return GCNetConfig(
        channels=8,
        ppm_channels=16,
        num_blocks_per_stage=(2, 2, (2, 2), (2, 2), (2, 2)),
        head_channels=16,
        num_classes=19,
        name="tiny",
    )

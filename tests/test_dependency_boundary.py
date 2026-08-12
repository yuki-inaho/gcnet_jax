"""Static + dynamic checks that the JAX runtime never depends on torch/mmcv/mmengine/mmseg."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "gcnet_jax"
_FORBIDDEN_MODULES = {"mmcv", "mmengine", "mmseg"}


def _iter_py_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def _iter_imports(tree: ast.Module):
    """Yield ``(node, root_module_name)`` for every ``Import``/``ImportFrom`` in ``tree``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name.split(".")[0]
        # ``from . import x`` (level > 0) has ``module is None`` and is skipped.
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node, node.module.split(".")[0]


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _is_function_scoped(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """True if ``node`` is lexically nested inside a function body (a lazy import)."""
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
        current = parents.get(current)
    return False


# --------------------------------------------------------------------------
# Static (AST) checks
# --------------------------------------------------------------------------


def test_no_mmcv_family_imports_anywhere():
    offenders = []
    for path in _iter_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node, root in _iter_imports(tree):
            if root in _FORBIDDEN_MODULES:
                offenders.append(f"{path}:{node.lineno} imports {root!r}")
    assert offenders == [], "\n".join(offenders)


def test_torch_only_imported_by_torch_import_module_and_lazily():
    violations = []
    for path in _iter_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = _parent_map(tree)
        for node, root in _iter_imports(tree):
            if root != "torch":
                continue
            if path.name != "torch_import.py":
                violations.append(f"{path}:{node.lineno} imports torch outside torch_import.py")
            elif not _is_function_scoped(node, parents):
                violations.append(f"{path}:{node.lineno} imports torch at module level")
    assert violations == [], "\n".join(violations)


# --------------------------------------------------------------------------
# Dynamic check: importing/using the JAX runtime never pulls torch/mmcv in
# --------------------------------------------------------------------------


def test_core_runtime_usage_never_imports_torch_or_mmcv(tmp_path):
    ckpt_path = tmp_path / "ckpt.gcjax.npz"
    script = tmp_path / "check_boundary.py"
    script.write_text(
        f"""
import sys

import jax.numpy as jnp

import gcnet_jax  # noqa: F401
from gcnet_jax.backend import JaxBackend
from gcnet_jax.checkpoint import load_checkpoint, save_checkpoint
from gcnet_jax.config import GCNetConfig
from gcnet_jax.model import forward
from gcnet_jax.params import init_params
from gcnet_jax.reparam import reparameterize

cfg = GCNetConfig(
    channels=8,
    ppm_channels=16,
    num_blocks_per_stage=(2, 2, (2, 2), (2, 2), (2, 2)),
    head_channels=16,
    num_classes=19,
    name="tiny",
)
params, state = init_params(cfg, rng=0)

backend = JaxBackend(params, state, training=False)
out = forward(backend, cfg, jnp.zeros((1, 3, 32, 32), jnp.float32))
assert out.logits.shape == (1, 19, 32, 32)

reparameterize(params, state, cfg)

path = save_checkpoint({str(ckpt_path)!r}, cfg, params, state)
load_checkpoint(path)

assert "torch" not in sys.modules, sorted(sys.modules)
assert "mmcv" not in sys.modules
assert "mmengine" not in sys.modules
print("OK")
""",
        encoding="utf-8",
    )

    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("OK")

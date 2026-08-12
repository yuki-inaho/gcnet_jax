"""Training loop for GCNet in JAX/Optax.

The recipe reproduces the official Cityscapes configuration:

* ``OhemCrossEntropy`` on both heads (``0.4`` on the auxiliary ``c4`` logits,
  ``1.0`` on the main ``c6`` logits),
* SGD with momentum ``0.9`` and weight decay ``5e-4`` applied to every tensor,
* a polynomial ("poly") learning-rate schedule with power ``0.9`` over
  ``max_iters`` iterations,
* iteration-based training with an infinite sampler.

The optimiser is an :class:`optax.GradientTransformation` whose state is a plain
dictionary of arrays, which keeps checkpointing (and therefore resuming) exact.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .backend import JaxBackend
from .config import GCNetConfig, TrainConfig
from .losses import ohem_cross_entropy
from .metrics import ConfusionMatrix
from .model import forward
from .params import init_params, merge_state_dict, split_state_dict
from .structure import GCNetStructure, build_structure

__all__ = [
    "TrainState",
    "enable_compilation_cache",
    "evaluate",
    "load_train_checkpoint",
    "make_train_step",
    "save_train_checkpoint",
    "sgd_with_momentum",
    "train",
]

Tree = dict[str, jax.Array]


def enable_compilation_cache(directory: str | Path, *, min_compile_time_s: float = 1.0) -> Path:
    """Persist XLA executables so repeated runs skip recompilation.

    GCNet's training step takes about a minute to compile on GPU; caching it
    turns every subsequent run of the same shape into a near-instant start.
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time_s)
    return path


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------
def sgd_with_momentum(
    schedule: optax.Schedule, *, momentum: float, weight_decay: float
) -> optax.GradientTransformation:
    """PyTorch-equivalent SGD.

    ``torch.optim.SGD(lr, momentum, weight_decay)`` folds the decay into the
    gradient *before* the momentum buffer update::

        g  <- g + weight_decay * p
        b  <- momentum * b + g
        p  <- p - lr * b

    The state is ``{"momentum": <tree>, "count": <scalar>}`` so it round-trips
    through a plain ``.npz`` checkpoint without any pytree bookkeeping.
    """

    def init(params: Tree) -> dict[str, Any]:
        return {
            "momentum": jax.tree.map(jnp.zeros_like, params),
            "count": jnp.zeros((), jnp.int32),
        }

    def update(
        grads: Tree, state: dict[str, Any], params: Tree | None = None
    ) -> tuple[Tree, dict[str, Any]]:
        if params is None:  # pragma: no cover - defensive
            raise ValueError("sgd_with_momentum requires params for weight decay")
        count = state["count"]
        lr = schedule(count)
        decayed = jax.tree.map(lambda g, p: g + weight_decay * p, grads, params)
        buffer = jax.tree.map(lambda b, g: momentum * b + g, state["momentum"], decayed)
        updates = jax.tree.map(lambda b: -lr * b, buffer)
        return updates, {"momentum": buffer, "count": count + 1}

    return optax.GradientTransformation(init, update)


def poly_schedule(train_config: TrainConfig) -> optax.Schedule:
    """mmengine's ``PolyLR``: ``(lr - min) * (1 - t / T) ** power + min``."""
    return optax.polynomial_schedule(
        init_value=train_config.lr,
        end_value=train_config.min_lr,
        power=train_config.poly_power,
        transition_steps=train_config.max_iters,
    )


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class TrainState:
    """Everything needed to resume training."""

    params: Tree
    state: Tree
    opt_state: dict[str, Any]
    step: int = 0


# ---------------------------------------------------------------------------
# Loss / step
# ---------------------------------------------------------------------------
def _loss_fn(
    params: Tree,
    state: Tree,
    images: jax.Array,
    labels: jax.Array,
    *,
    structure: GCNetStructure,
    class_weight: jax.Array | None,
    train_config: TrainConfig,
) -> tuple[jax.Array, tuple[Tree, dict[str, jax.Array]]]:
    backend = JaxBackend(
        params,
        state,
        training=True,
        momentum=structure.config.bn_momentum,
        conv_impl=train_config.conv_impl,
    )
    out = forward(backend, structure, images, deploy=False, training=True, upsample=True)
    assert out.aux_logits is not None

    common = {
        "thresh": train_config.ohem_thresh,
        "min_kept": train_config.ohem_min_kept,
        "class_weight": class_weight,
        "ignore_index": train_config.ignore_index,
    }
    loss_c4 = ohem_cross_entropy(
        out.aux_logits, labels, loss_weight=train_config.aux_loss_weight, **common
    )
    loss_c6 = ohem_cross_entropy(
        out.logits, labels, loss_weight=train_config.main_loss_weight, **common
    )
    total = loss_c4 + loss_c6
    metrics = {"loss": total, "loss_c4": loss_c4, "loss_c6": loss_c6}
    return total, (backend.new_state, metrics)


def make_train_step(
    structure: GCNetStructure,
    train_config: TrainConfig,
    optimizer: optax.GradientTransformation,
):
    """Build a jitted ``(state, images, labels) -> (state, metrics)`` step."""
    class_weight = (
        jnp.asarray(train_config.class_weight, jnp.float32)
        if train_config.class_weight is not None
        else None
    )
    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)

    # ``params``/``state``/``opt_state`` are replaced by the step's outputs, so
    # their buffers can be reused in place.  On an 8 GiB card this both removes
    # a full copy of the parameter tree per iteration and cuts peak memory.
    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def step(
        params: Tree,
        state: Tree,
        opt_state: dict[str, Any],
        images: jax.Array,
        labels: jax.Array,
    ) -> tuple[Tree, Tree, dict[str, Any], dict[str, jax.Array]]:
        (_, (new_state, metrics)), grads = grad_fn(
            params,
            state,
            images,
            labels,
            structure=structure,
            class_weight=class_weight,
            train_config=train_config,
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, {**state, **new_state}, opt_state, metrics

    return step


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def make_eval_step(
    structure: GCNetStructure, *, deploy: bool = False, conv_impl: str | None = None
):
    """Build a jitted inference step returning the per-pixel argmax."""

    @jax.jit
    def step(params: Tree, state: Tree, images: jax.Array) -> jax.Array:
        backend = JaxBackend(params, state, training=False, conv_impl=conv_impl)
        out = forward(backend, structure, images, deploy=deploy, training=False, upsample=True)
        return jnp.argmax(out.logits, axis=1)

    return step


def evaluate(
    structure: GCNetStructure,
    params: Tree,
    state: Tree,
    batches: Iterator[tuple[np.ndarray, np.ndarray]],
    *,
    ignore_index: int = 255,
    deploy: bool = False,
    conv_impl: str | None = None,
) -> dict[str, Any]:
    """Run inference over ``batches`` and return mIoU/aAcc/mAcc."""
    step = make_eval_step(structure, deploy=deploy, conv_impl=conv_impl)
    matrix = ConfusionMatrix(structure.config.num_classes, ignore_index=ignore_index)
    for images, labels in batches:
        prediction = np.asarray(step(params, state, jnp.asarray(images)))
        matrix.update(prediction, labels)
    return matrix.compute()


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
_OPT_PREFIX = "__optim__/"


def save_train_checkpoint(
    path: str | Path, config: GCNetConfig, train_state: TrainState, *, meta: dict | None = None
) -> Path:
    """Persist model *and* optimiser state so training can resume bit-exactly."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = dict(
        merge_state_dict(train_state.params, train_state.state)
    )
    for name, value in train_state.opt_state["momentum"].items():
        payload[f"{_OPT_PREFIX}momentum/{name}"] = np.asarray(value, dtype=np.float32)
    payload[f"{_OPT_PREFIX}count"] = np.asarray(train_state.opt_state["count"], dtype=np.int64)

    header = {
        "format_version": 1,
        "deploy": False,
        "kind": "train",
        "step": int(train_state.step),
        "config": config.to_dict(),
        **(meta or {}),
    }
    payload["__meta__"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    np.savez(target, **payload)
    return target if target.suffix == ".npz" else target.with_name(target.name + ".npz")


def load_train_checkpoint(path: str | Path) -> tuple[GCNetConfig, TrainState, dict]:
    """Inverse of :func:`save_train_checkpoint`."""
    from .checkpoint import _config_from_dict

    with np.load(Path(path), allow_pickle=False) as archive:
        header = json.loads(bytes(archive["__meta__"]).decode("utf-8"))
        model_arrays: dict[str, np.ndarray] = {}
        momentum: dict[str, jax.Array] = {}
        count = np.zeros((), np.int32)
        for name in archive.files:
            if name == "__meta__":
                continue
            if name == f"{_OPT_PREFIX}count":
                count = np.asarray(archive[name])
                continue
            if name.startswith(f"{_OPT_PREFIX}momentum/"):
                momentum[name[len(_OPT_PREFIX) + len("momentum/") :]] = jnp.asarray(archive[name])
                continue
            model_arrays[name] = np.asarray(archive[name])

    params, state = split_state_dict(model_arrays)
    opt_state = {"momentum": momentum, "count": jnp.asarray(count, jnp.int32)}
    train_state = TrainState(
        params=params, state=state, opt_state=opt_state, step=int(header.get("step", 0))
    )
    return _config_from_dict(header["config"]), train_state, header


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def train(
    config: GCNetConfig,
    train_config: TrainConfig,
    batches: Iterator[tuple[np.ndarray, np.ndarray]],
    *,
    work_dir: str | Path,
    init_state: TrainState | None = None,
    seed: int = 0,
    log_fn=print,
) -> tuple[TrainState, list[dict[str, float]]]:
    """Run ``train_config.max_iters`` iterations over ``batches``.

    Args:
        config: Architecture configuration.
        train_config: Optimisation/loss recipe.
        batches: Infinite iterator of ``(images [B,3,H,W], labels [B,H,W])``.
        work_dir: Directory for checkpoints and ``train_log.jsonl``.
        init_state: Resume from this state instead of a fresh initialisation.
        seed: PRNG seed for the initial parameters.
        log_fn: Callable used for progress output.

    Returns:
        ``(final_state, history)`` where ``history`` holds one record per
        logged iteration.
    """
    structure = build_structure(config)
    optimizer = sgd_with_momentum(
        poly_schedule(train_config),
        momentum=train_config.momentum,
        weight_decay=train_config.weight_decay,
    )

    if init_state is None:
        params, state = init_params(config, seed)
        train_state = TrainState(params, state, optimizer.init(params), step=0)
    else:
        train_state = init_state

    step_fn = make_train_step(structure, train_config, optimizer)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "train_log.jsonl"

    history: list[dict[str, float]] = []
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log_file:
        for _ in range(train_state.step, train_config.max_iters):
            images, labels = next(batches)
            params, state, opt_state, metrics = step_fn(
                train_state.params,
                train_state.state,
                train_state.opt_state,
                jnp.asarray(images),
                jnp.asarray(labels),
            )
            train_state = TrainState(params, state, opt_state, train_state.step + 1)

            record = {
                "iter": train_state.step,
                "loss": float(metrics["loss"]),
                "loss_c4": float(metrics["loss_c4"]),
                "loss_c6": float(metrics["loss_c6"]),
                "lr": float(poly_schedule(train_config)(train_state.step - 1)),
                "elapsed": round(time.time() - started, 3),
            }
            history.append(record)
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

            if train_state.step % train_config.log_interval == 0:
                log_fn(
                    f"iter {record['iter']:>7d}/{train_config.max_iters}  "
                    f"loss {record['loss']:.4f}  (c4 {record['loss_c4']:.4f}, "
                    f"c6 {record['loss_c6']:.4f})  lr {record['lr']:.5f}  "
                    f"{record['elapsed']:.1f}s"
                )
            if train_state.step % train_config.ckpt_interval == 0:
                save_train_checkpoint(
                    work / f"iter_{train_state.step}.gcjax.npz", config, train_state
                )

    save_train_checkpoint(work / "latest.gcjax.npz", config, train_state)
    return train_state, history

"""Export GCNet to a static-shape ONNX graph.

The graph is produced by running :func:`gcnet_jax.model.forward` once against
:class:`~gcnet_jax.onnx.backend.OnnxBackend` - the exact same code path used by
:class:`gcnet_jax.backend.JaxBackend` - so the exported graph and the JAX model
can never drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from ..backend import JaxBackend
from ..config import IMAGENET_MEAN_RGB, IMAGENET_STD_RGB, GCNetConfig
from ..model import forward
from ..params import merge_state_dict
from ..reparam import reparameterize
from .backend import OnnxBackend, OnnxValue

__all__ = ["export_onnx", "onnx_input_output_names", "verify_against_jax"]


def _is_deploy_form(params: Mapping[str, Any]) -> bool:
    """Whether ``params`` already carries the reparameterised ``reparam_3x3`` keys."""
    return any(key.endswith(".reparam_3x3.weight") for key in params)


def _value_info(
    name: str, shape: tuple[int, ...], dtype: int = TensorProto.FLOAT
) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, list(shape))


def onnx_input_output_names(*, output_argmax: bool = False) -> tuple[str, tuple[str, ...]]:
    """Convenience mirror of the names :func:`export_onnx` uses by default."""
    outputs = ("logits", "argmax") if output_argmax else ("logits",)
    return "input", outputs


def export_onnx(
    path: str | Path,
    config: GCNetConfig,
    params: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 1024, 2048),
    deploy: bool = True,
    reparameterize_if_needed: bool = True,
    output_argmax: bool = False,
    opset: int = 17,
    input_name: str = "input",
    output_name: str = "logits",
) -> Path:
    """Export ``config``/``params``/``state`` to a static-shape ONNX model.

    Args:
        path: Destination ``.onnx`` file.
        config: Architecture description.
        params: Learnable tensors keyed by official ``state_dict`` name.
        state: BatchNorm buffers keyed by official ``state_dict`` name.
        input_shape: Fixed ``(N, C, H, W)`` of the graph input.
        deploy: Use the reparameterised single-convolution ``GCBlock`` form.
        reparameterize_if_needed: If ``deploy`` and ``params`` is still in
            training form (no ``*.reparam_3x3.weight`` keys), call
            :func:`gcnet_jax.reparam.reparameterize` first.
        output_argmax: Also emit an ``int32`` ``"argmax"`` output
            (``ArgMax(logits, axis=1)``).
        opset: ONNX opset version.
        input_name: Name of the graph input.
        output_name: Name of the logits output.

    Returns:
        ``path`` as a :class:`~pathlib.Path`.
    """
    reparam_note = ""
    if deploy and reparameterize_if_needed and not _is_deploy_form(params):
        params, state = reparameterize(params, state, config)
        reparam_note = " Training-form params were auto-reparameterized to deploy form."

    merged = merge_state_dict(dict(params), dict(state))
    be = OnnxBackend(merged)

    n, c, h, w = (int(v) for v in input_shape)
    graph_input = OnnxValue(input_name, (n, c, h, w))
    out = forward(be, config, graph_input, deploy=deploy, training=False, upsample=True)

    logits = be.rename(out.logits, output_name)
    graph_outputs = [_value_info(logits.name, logits.shape)]

    if output_argmax:
        indices = be.argmax(logits, axis=1)
        argmax = be.cast(indices, "argmax", to=TensorProto.INT32)
        graph_outputs.append(_value_info(argmax.name, argmax.shape, TensorProto.INT32))

    graph = be.make_graph(
        name=f"{config.name}-{'deploy' if deploy else 'train'}",
        inputs=[_value_info(graph_input.name, graph_input.shape)],
        outputs=graph_outputs,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    # ``onnx.helper.make_model`` defaults ``ir_version`` to the installed onnx
    # package's own ``onnx.IR_VERSION``. Empirically (onnx 1.22 / onnxruntime
    # 1.28) that default loads fine, so it is left untouched; pin it explicitly
    # here if a future onnxruntime rejects it.
    model.producer_name = "gcnet-jax"
    model.doc_string = (
        f"GCNet variant={config.name} deploy={deploy} input_shape={tuple(input_shape)} "
        f"num_classes={config.num_classes}. Input is normalised RGB, NCHW, float32: "
        f"(pixel - mean) / std with mean={IMAGENET_MEAN_RGB}, std={IMAGENET_STD_RGB} "
        f"(0-255 scale)." + reparam_note
    )

    onnx.checker.check_model(model, full_check=True)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(target))
    return target


def verify_against_jax(
    onnx_path: str | Path,
    config: GCNetConfig,
    params: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 1024, 2048),
    deploy: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    seed: int = 0,
    raise_on_mismatch: bool = True,
) -> dict[str, float]:
    """Run onnxruntime CPU and :class:`~gcnet_jax.backend.JaxBackend` on the same
    random input and compare the logits.

    ``params``/``state`` are reparameterised the same way :func:`export_onnx`
    would (when ``deploy`` and they are still in training form) so both sides
    evaluate the same mathematical function the exported graph does.

    ``rtol``/``atol`` gate an internal ``np.testing.assert_allclose`` so a
    genuine mismatch fails loudly instead of being silently returned as a large
    number.  Pass ``raise_on_mismatch=False`` when the caller wants to report
    the diagnostics itself (the CLI does, so that a mismatch prints the actual
    numbers and returns a non-zero exit status instead of a traceback).

    Returns:
        ``{"max_abs_diff", "mean_abs_diff", "argmax_agreement"}``.

    Raises:
        AssertionError: If ``raise_on_mismatch`` and the onnxruntime and JAX
            outputs differ by more than ``atol + rtol * abs(jax_output)``
            anywhere.
    """
    if deploy and not _is_deploy_form(params):
        params, state = reparameterize(params, state, config)

    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal(input_shape).astype(np.float32)

    jax_params = {k: jnp.asarray(np.asarray(v)) for k, v in params.items()}
    jax_state = {k: jnp.asarray(np.asarray(v)) for k, v in state.items()}
    jax_be = JaxBackend(jax_params, jax_state, training=False)
    jax_out = forward(
        jax_be, config, jnp.asarray(x_np), deploy=deploy, training=False, upsample=True
    )
    jax_logits = np.asarray(jax_out.logits)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_input_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {onnx_input_name: x_np})[0]

    diff = np.abs(jax_logits.astype(np.float64) - ort_logits.astype(np.float64))
    argmax_jax = np.argmax(jax_logits, axis=1)
    argmax_ort = np.argmax(ort_logits, axis=1)

    if raise_on_mismatch:
        np.testing.assert_allclose(
            ort_logits,
            jax_logits,
            rtol=rtol,
            atol=atol,
            err_msg="ONNX output diverges from the JAX reference beyond tolerance",
        )

    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "argmax_agreement": float(np.mean(argmax_jax == argmax_ort)),
    }

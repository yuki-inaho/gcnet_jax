"""Tests for gcnet_jax.onnx.backend / gcnet_jax.onnx.export.

Uses a deliberately small :class:`~gcnet_jax.config.GCNetConfig` so the whole
file runs in well under a minute.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort

from gcnet_jax.backend import JaxBackend
from gcnet_jax.config import GCNetConfig
from gcnet_jax.model import forward
from gcnet_jax.onnx.export import export_onnx, verify_against_jax
from gcnet_jax.params import init_params

SMALL_CONFIG = GCNetConfig(
    channels=8,
    ppm_channels=16,
    num_blocks_per_stage=(2, 2, (2, 2), (2, 2), (2, 2)),
    head_channels=16,
    num_classes=19,
    name="gcnet-test",
)
INPUT_SHAPE = (1, 3, 64, 128)


def _to_jax(tree: dict[str, np.ndarray]) -> dict[str, jnp.ndarray]:
    return {name: jnp.asarray(value) for name, value in tree.items()}


def _jax_logits(
    config: GCNetConfig,
    params: dict[str, np.ndarray],
    state: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    deploy: bool,
) -> np.ndarray:
    be = JaxBackend(_to_jax(params), _to_jax(state), training=False)
    out = forward(be, config, jnp.asarray(x), deploy=deploy, training=False, upsample=True)
    return np.asarray(out.logits)


def _run_onnx(onnx_path, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: x})[0]


# --------------------------------------------------------------------------
# 1. structural validity
# --------------------------------------------------------------------------


def test_export_is_a_valid_standard_onnx_graph(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=0, deploy=True, include_aux=False)
    onnx_path = export_onnx(
        tmp_path / "model.onnx", SMALL_CONFIG, params, state, input_shape=INPUT_SHAPE, deploy=True
    )
    assert onnx_path.exists()

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model, full_check=True)

    default_domain_versions = [op.version for op in model.opset_import if op.domain == ""]
    assert default_domain_versions == [17]
    for node in model.graph.node:
        assert node.domain == "", f"unexpected non-standard domain on {node.op_type}"


# --------------------------------------------------------------------------
# 2. onnxruntime vs JAX, deploy-mode params
# --------------------------------------------------------------------------


def test_onnx_matches_jax_deploy_mode(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=1, deploy=True, include_aux=False)
    onnx_path = export_onnx(
        tmp_path / "model.onnx", SMALL_CONFIG, params, state, input_shape=INPUT_SHAPE, deploy=True
    )

    x = np.random.default_rng(42).standard_normal(INPUT_SHAPE).astype(np.float32)
    jax_logits = _jax_logits(SMALL_CONFIG, params, state, x, deploy=True)
    ort_logits = _run_onnx(onnx_path, x)

    diff = np.abs(jax_logits - ort_logits)
    assert diff.max() < 1e-4
    assert np.array_equal(np.argmax(jax_logits, axis=1), np.argmax(ort_logits, axis=1))


def test_verify_against_jax_helper(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=1, deploy=True, include_aux=False)
    onnx_path = export_onnx(
        tmp_path / "model.onnx", SMALL_CONFIG, params, state, input_shape=INPUT_SHAPE, deploy=True
    )
    result = verify_against_jax(
        onnx_path, SMALL_CONFIG, params, state, input_shape=INPUT_SHAPE, deploy=True
    )
    assert result.keys() == {"max_abs_diff", "mean_abs_diff", "argmax_agreement"}
    assert result["max_abs_diff"] < 1e-4
    assert result["argmax_agreement"] == 1.0


# --------------------------------------------------------------------------
# 3. auto-reparameterisation of training-form params
# --------------------------------------------------------------------------


def test_training_form_params_are_auto_reparameterized(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=2, deploy=False, include_aux=True)
    assert not any(key.endswith(".reparam_3x3.weight") for key in params)

    onnx_path = export_onnx(
        tmp_path / "model.onnx",
        SMALL_CONFIG,
        params,
        state,
        input_shape=INPUT_SHAPE,
        deploy=True,
        reparameterize_if_needed=True,
    )

    x = np.random.default_rng(7).standard_normal(INPUT_SHAPE).astype(np.float32)
    # Reparameterisation is an exact algebraic identity, so the exported
    # (deploy-form) ONNX graph must reproduce the *training-form* JAX output.
    # Random Kaiming init on an unnormalised ~20-layer stack yields
    # large-magnitude logits, so the comparison uses a relative tolerance
    # (float32 accumulates rounding error proportional to magnitude) rather
    # than a fixed absolute one.
    jax_logits = _jax_logits(SMALL_CONFIG, params, state, x, deploy=False)
    ort_logits = _run_onnx(onnx_path, x)

    np.testing.assert_allclose(ort_logits, jax_logits, rtol=1e-3, atol=5e-2)


# --------------------------------------------------------------------------
# 4. optional argmax output
# --------------------------------------------------------------------------


def test_output_argmax(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=3, deploy=True, include_aux=False)
    onnx_path = export_onnx(
        tmp_path / "model.onnx",
        SMALL_CONFIG,
        params,
        state,
        input_shape=INPUT_SHAPE,
        deploy=True,
        output_argmax=True,
    )

    model = onnx.load(str(onnx_path))
    assert [output.name for output in model.graph.output] == ["logits", "argmax"]
    assert model.graph.output[1].type.tensor_type.elem_type == onnx.TensorProto.INT32

    x = np.random.default_rng(11).standard_normal(INPUT_SHAPE).astype(np.float32)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    logits, argmax = session.run(None, {input_name: x})

    assert argmax.dtype == np.int32
    np.testing.assert_array_equal(argmax, np.argmax(logits, axis=1).astype(np.int32))


# --------------------------------------------------------------------------
# 5. batch size other than 1
# --------------------------------------------------------------------------


def test_export_with_batch_size_two(tmp_path):
    params, state = init_params(SMALL_CONFIG, rng=4, deploy=True, include_aux=False)
    shape = (2, 3, 64, 128)
    onnx_path = export_onnx(
        tmp_path / "model.onnx", SMALL_CONFIG, params, state, input_shape=shape, deploy=True
    )

    x = np.random.default_rng(21).standard_normal(shape).astype(np.float32)
    jax_logits = _jax_logits(SMALL_CONFIG, params, state, x, deploy=True)
    ort_logits = _run_onnx(onnx_path, x)

    assert ort_logits.shape == (2, SMALL_CONFIG.num_classes, 64, 128)
    assert np.abs(jax_logits - ort_logits).max() < 1e-4

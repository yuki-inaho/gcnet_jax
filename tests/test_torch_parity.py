"""JAX vs. the mmcv-free PyTorch reference: the numerical ground truth of this suite.

Every check here loads the *same* official ``.pth`` into both frameworks and
compares outputs on the *same* random input, so a passing test is direct
evidence that ``gcnet_jax`` reproduces the official released model.
"""

from __future__ import annotations

import gc

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from conftest import official_checkpoint, require_torch, require_weights

from gcnet_jax.backend import JaxBackend
from gcnet_jax.config import get_config
from gcnet_jax.model import forward
from gcnet_jax.reparam import reparameterize
from gcnet_jax.torch_import import load_official_weights

pytestmark = [pytest.mark.needs_torch, pytest.mark.needs_weights, pytest.mark.slow]


def _input() -> np.ndarray:
    return np.random.RandomState(7).randn(1, 3, 128, 256).astype(np.float32)


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def _argmax_agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))


@pytest.mark.parametrize("variant", ["s", "m", "l"])
def test_eval_and_deploy_forward_match_torch_reference(variant, torch_reference_module):
    require_torch()
    require_weights(variant)
    ref = torch_reference_module

    x_np = _input()
    ckpt_path = official_checkpoint(variant)

    model = ref.build_gcnet(variant, num_classes=19)
    ref.load_official_checkpoint(model, ckpt_path)
    model.eval()
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x_np)).numpy()

    cfg = get_config(variant)
    params, state, report, _meta = load_official_weights(ckpt_path, cfg)
    assert report.ok

    # -- eval-mode training-form parity --------------------------------------
    jax_backend = JaxBackend(params, state, training=False)
    jax_out = np.asarray(
        forward(jax_backend, cfg, jnp.asarray(x_np), deploy=False, training=False).logits
    )

    diff = _max_abs_diff(jax_out, torch_out)
    agreement = _argmax_agreement(jax_out, torch_out)
    assert diff < 1e-3, f"gcnet-{variant} train-form max_abs_diff={diff}"
    assert agreement == 1.0, f"gcnet-{variant} train-form argmax agreement={agreement}"

    # -- deploy-mode (reparameterized) parity against the same torch output --
    deploy_params, deploy_state = reparameterize(params, state, cfg, include_aux=False)
    deploy_backend = JaxBackend(deploy_params, deploy_state, training=False)
    deploy_out = np.asarray(
        forward(deploy_backend, cfg, jnp.asarray(x_np), deploy=True, training=False).logits
    )

    deploy_diff = _max_abs_diff(deploy_out, torch_out)
    deploy_agreement = _argmax_agreement(deploy_out, torch_out)
    assert deploy_diff < 1e-3, f"gcnet-{variant} deploy-form max_abs_diff={deploy_diff}"
    assert deploy_agreement == 1.0, (
        f"gcnet-{variant} deploy-form argmax agreement={deploy_agreement}"
    )

    del model, params, state, deploy_params, deploy_state
    gc.collect()


def test_training_mode_aux_c4_head_matches_torch_reference_gcnet_s(torch_reference_module):
    """Validate the auxiliary head path and the ``c4_feat`` tap point.

    The torch model is put in ``.train()`` but every ``BatchNorm2d`` is
    monkey-patched to ``.eval()`` so batch statistics do not diverge between
    the two frameworks; only the *control flow* difference (aux head + the c4
    tap) is being exercised here.
    """
    require_torch()
    require_weights("s")
    ref = torch_reference_module
    variant = "s"

    x_np = _input()
    ckpt_path = official_checkpoint(variant)

    model = ref.build_gcnet(variant, num_classes=19)
    ref.load_official_checkpoint(model, ckpt_path)
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()

    with torch.no_grad():
        torch_c4, torch_c6 = model(torch.from_numpy(x_np))
    torch_c4 = torch_c4.numpy()
    torch_c6 = torch_c6.numpy()

    cfg = get_config(variant)
    params, state, report, _meta = load_official_weights(ckpt_path, cfg, include_aux=True)
    assert report.ok

    # ``training=False`` on the backend freezes BatchNorm to running stats
    # (matching the frozen torch BN above); ``training=True`` on forward()
    # switches on the auxiliary c4 head.
    jax_backend = JaxBackend(params, state, training=False)
    jax_out = forward(jax_backend, cfg, jnp.asarray(x_np), deploy=False, training=True)
    jax_c4 = np.asarray(jax_out.aux_logits)
    jax_c6 = np.asarray(jax_out.logits)

    c4_diff = _max_abs_diff(jax_c4, torch_c4)
    c6_diff = _max_abs_diff(jax_c6, torch_c6)
    assert c4_diff < 1e-3, f"gcnet-s aux c4 head max_abs_diff={c4_diff}"
    assert c6_diff < 1e-3, f"gcnet-s main c6 head max_abs_diff={c6_diff}"

    del model, params, state
    gc.collect()

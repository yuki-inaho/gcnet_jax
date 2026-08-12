"""Tests for gcnet_jax.losses against the official PyTorch OHEM/CE implementations."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gcnet_jax.losses import cross_entropy, ohem_cross_entropy

pytestmark = pytest.mark.needs_torch


def official_ohem(
    score: torch.Tensor,
    target: torch.Tensor,
    thresh: float,
    min_kept: int,
    class_weight: torch.Tensor | None,
    ignore_label: int,
    loss_weight: float,
) -> torch.Tensor:
    """Verbatim port of ``OhemCrossEntropy.forward``.

    Source: ``temp/reference/GCNet/mmsegmentation/mmseg/models/losses/
    ohem_cross_entropy_loss.py``. Only change from the original method body:
    parameters that the original class reads off ``self`` are passed in
    directly, and ``min_kept`` is clamped the same way
    ``OhemCrossEntropy.__init__`` does (``self.min_kept = max(1, min_kept)``).
    """
    min_kept = max(1, min_kept)

    # score: (N, C, H, W)
    pred = F.softmax(score, dim=1)

    pixel_losses = (
        F.cross_entropy(
            score, target, weight=class_weight, ignore_index=ignore_label, reduction="none"
        )
        .contiguous()
        .view(-1)
    )  # (N*H*W)
    mask = target.contiguous().view(-1) != ignore_label  # (N*H*W)

    tmp_target = target.clone()  # (N, H, W)
    tmp_target[tmp_target == ignore_label] = 0
    # pred: (N, C, H, W) -> (N*H*W, C)
    pred = pred.gather(1, tmp_target.unsqueeze(1))
    # pred: (N*H*W, C) -> (N*H*W), ind: (N*H*W)
    pred, ind = pred.contiguous().view(-1)[mask].contiguous().sort()
    if pred.numel() > 0:
        min_value = pred[min(min_kept, pred.numel() - 1)]
    else:
        return score.new_tensor(0.0)
    threshold = max(min_value, thresh)

    pixel_losses = pixel_losses[mask][ind]
    pixel_losses = pixel_losses[pred < threshold]
    return loss_weight * pixel_losses.mean()


def _make_logits_labels(
    seed: int, ignore_prob: float = 0.0, num_classes: int = 19
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    logits = rng.randn(2, num_classes, 32, 64).astype(np.float32)
    labels = rng.randint(0, num_classes, size=(2, 32, 64)).astype(np.int64)
    if ignore_prob > 0:
        ignore_mask = rng.random((2, 32, 64)) < ignore_prob
        labels[ignore_mask] = 255
    return logits, labels


def _relative_diff(jax_value: float, torch_value: float) -> float:
    return abs(jax_value - torch_value) / max(abs(torch_value), 1e-8)


# --------------------------------------------------------------------------
# ohem_cross_entropy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("use_class_weight", [False, True])
@pytest.mark.parametrize("min_kept", [50, 2000, 131_072])
def test_ohem_cross_entropy_matches_official(seed, use_class_weight, min_kept):
    logits_np, labels_np = _make_logits_labels(seed, ignore_prob=0.1)
    class_weight_np = (
        np.random.RandomState(seed + 100).uniform(0.5, 1.5, size=19).astype(np.float32)
        if use_class_weight
        else None
    )
    thresh, loss_weight = 0.9, 0.4

    jax_loss = ohem_cross_entropy(
        jnp.asarray(logits_np),
        jnp.asarray(labels_np),
        thresh=thresh,
        min_kept=min_kept,
        class_weight=None if class_weight_np is None else jnp.asarray(class_weight_np),
        ignore_index=255,
        loss_weight=loss_weight,
    )
    torch_loss = official_ohem(
        torch.from_numpy(logits_np),
        torch.from_numpy(labels_np),
        thresh=thresh,
        min_kept=min_kept,
        class_weight=None if class_weight_np is None else torch.from_numpy(class_weight_np),
        ignore_label=255,
        loss_weight=loss_weight,
    )

    rel_diff = _relative_diff(float(jax_loss), float(torch_loss))
    assert rel_diff < 1e-5, f"seed={seed} weight={use_class_weight} min_kept={min_kept}: {rel_diff}"


def test_ohem_cross_entropy_all_ignored_returns_zero():
    logits_np, labels_np = _make_logits_labels(3)
    labels_np[...] = 255

    jax_loss = ohem_cross_entropy(
        jnp.asarray(logits_np),
        jnp.asarray(labels_np),
        thresh=0.9,
        min_kept=131_072,
        ignore_index=255,
        loss_weight=1.0,
    )
    assert float(jax_loss) == 0.0

    torch_loss = official_ohem(
        torch.from_numpy(logits_np),
        torch.from_numpy(labels_np),
        thresh=0.9,
        min_kept=131_072,
        class_weight=None,
        ignore_label=255,
        loss_weight=1.0,
    )
    assert float(torch_loss) == 0.0


def test_ohem_cross_entropy_many_ignored_pixels_matches_official():
    logits_np, labels_np = _make_logits_labels(4, ignore_prob=0.9)

    jax_loss = ohem_cross_entropy(
        jnp.asarray(logits_np),
        jnp.asarray(labels_np),
        thresh=0.9,
        min_kept=131_072,
        ignore_index=255,
        loss_weight=1.0,
    )
    torch_loss = official_ohem(
        torch.from_numpy(logits_np),
        torch.from_numpy(labels_np),
        thresh=0.9,
        min_kept=131_072,
        class_weight=None,
        ignore_label=255,
        loss_weight=1.0,
    )

    rel_diff = _relative_diff(float(jax_loss), float(torch_loss))
    assert rel_diff < 1e-5


# --------------------------------------------------------------------------
# cross_entropy
# --------------------------------------------------------------------------


@pytest.mark.parametrize("use_weight", [False, True])
def test_cross_entropy_matches_torch_functional(use_weight):
    logits_np, labels_np = _make_logits_labels(5, ignore_prob=0.15)
    weight_np = (
        np.random.RandomState(9).uniform(0.5, 1.5, size=19).astype(np.float32)
        if use_weight
        else None
    )

    per_pixel, valid = cross_entropy(
        jnp.asarray(logits_np),
        jnp.asarray(labels_np),
        class_weight=None if weight_np is None else jnp.asarray(weight_np),
        ignore_index=255,
    )

    torch_per_pixel = F.cross_entropy(
        torch.from_numpy(logits_np),
        torch.from_numpy(labels_np),
        weight=None if weight_np is None else torch.from_numpy(weight_np),
        ignore_index=255,
        reduction="none",
    )

    np.testing.assert_allclose(np.asarray(per_pixel), torch_per_pixel.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(valid), labels_np != 255)

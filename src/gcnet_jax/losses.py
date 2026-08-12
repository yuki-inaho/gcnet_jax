"""Segmentation losses.

:func:`ohem_cross_entropy` is a ``jax.jit``-friendly reimplementation of
mmsegmentation's ``OhemCrossEntropy`` (itself taken from PIDNet), which GCNet
uses for both its main and its auxiliary head::

    loss_decode=[
        dict(type='OhemCrossEntropy', thres=0.9, min_kept=131072,
             class_weight=..., loss_weight=0.4),   # auxiliary (c4)
        dict(type='OhemCrossEntropy', thres=0.9, min_kept=131072,
             class_weight=..., loss_weight=1.0),   # main (c6)
    ]

The official implementation selects hard pixels with boolean indexing, which
produces a data-dependent shape and therefore cannot be traced.  The version
here is mathematically identical but keeps every array shape static: the
selection becomes a mask and the mean a masked mean.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["cross_entropy", "ohem_cross_entropy"]


def cross_entropy(
    logits: jax.Array,
    labels: jax.Array,
    *,
    class_weight: jax.Array | None = None,
    ignore_index: int = 255,
) -> tuple[jax.Array, jax.Array]:
    """Per-pixel weighted cross entropy.

    Args:
        logits: ``[N, C, H, W]`` unnormalised scores.
        labels: ``[N, H, W]`` integer class indices, ``ignore_index`` for void.
        class_weight: Optional ``[C]`` per-class multiplier.  Matches
            ``F.cross_entropy(weight=...)``: the loss of a pixel is multiplied
            by the weight of its target class and is *not* renormalised.
        ignore_index: Label value excluded from the loss.

    Returns:
        ``(per_pixel_loss, valid_mask)`` both of shape ``[N, H, W]``.  Ignored
        pixels have a loss of exactly zero.
    """
    valid = labels != ignore_index
    safe_labels = jnp.where(valid, labels, 0)
    log_probs = jax.nn.log_softmax(logits, axis=1)
    picked = jnp.take_along_axis(log_probs, safe_labels[:, None, :, :], axis=1)[:, 0]
    loss = -picked
    if class_weight is not None:
        loss = loss * class_weight[safe_labels]
    return jnp.where(valid, loss, 0.0), valid


def ohem_cross_entropy(
    logits: jax.Array,
    labels: jax.Array,
    *,
    thresh: float = 0.9,
    min_kept: int = 131_072,
    class_weight: jax.Array | None = None,
    ignore_index: int = 255,
    loss_weight: float = 1.0,
) -> jax.Array:
    """Online hard example mining cross entropy.

    A pixel contributes when the softmax probability it assigns to its ground
    truth class is below ``threshold``, where
    ``threshold = max(kth_smallest_probability, thresh)`` and ``k`` is
    ``min(min_kept, num_valid - 1)``.  This is exactly the rule of the official
    implementation.

    Args:
        logits: ``[N, C, H, W]`` unnormalised scores.
        labels: ``[N, H, W]`` integer class indices.
        thresh: Probability threshold below which a pixel is always "hard".
        min_kept: Lower bound on the number of pixels kept.
        class_weight: Optional ``[C]`` per-class multiplier.
        ignore_index: Label value excluded from the loss.
        loss_weight: Scalar multiplier applied to the final mean.

    Returns:
        Scalar loss.
    """
    per_pixel, valid = cross_entropy(
        logits, labels, class_weight=class_weight, ignore_index=ignore_index
    )

    probs = jax.nn.softmax(logits, axis=1)
    safe_labels = jnp.where(valid, labels, 0)
    target_prob = jnp.take_along_axis(probs, safe_labels[:, None, :, :], axis=1)[:, 0]

    flat_prob = target_prob.reshape(-1)
    flat_valid = valid.reshape(-1)
    # Push invalid pixels past the end of the sorted order.
    sortable = jnp.where(flat_valid, flat_prob, 2.0)

    total = sortable.size
    num_valid = jnp.sum(flat_valid)
    # ``k`` must be static; ``min_kept + 1`` entries are always enough because
    # the index we read is ``min(min_kept, num_valid - 1)``.
    k = int(min(max(min_kept, 1) + 1, total))
    smallest = -lax.top_k(-sortable, k)[0]  # ascending

    index = jnp.clip(jnp.minimum(min_kept, num_valid - 1), 0, k - 1)
    min_value = smallest[index]
    threshold = jnp.maximum(min_value, thresh)

    keep = jnp.logical_and(flat_valid, flat_prob < threshold)
    kept = jnp.sum(keep)
    loss = jnp.sum(jnp.where(keep, per_pixel.reshape(-1), 0.0)) / jnp.maximum(kept, 1)
    # ``num_valid == 0`` reproduces the official early return of 0.0.
    loss = jnp.where(num_valid > 0, loss, 0.0)
    return loss_weight * loss

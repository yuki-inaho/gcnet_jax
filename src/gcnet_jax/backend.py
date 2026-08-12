"""Operator backends.

The forward pass in :mod:`gcnet_jax.model` is written **once** against the
:class:`Backend` protocol.  Two implementations exist:

* :class:`JaxBackend`  - evaluates with ``jax.numpy`` / ``jax.lax``
* :class:`gcnet_jax.onnx.backend.OnnxBackend` - emits ONNX nodes

That way the exported ONNX graph and the JAX model can never drift apart: they
are literally the same code path with a different interpreter.

All tensors are NCHW and all convolution kernels are OIHW, i.e. the exact layout
PyTorch uses, so no transposition is ever required when importing official
weights.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["Backend", "JaxBackend"]


@runtime_checkable
class Backend(Protocol):
    """Minimal operator set required to evaluate GCNet."""

    def param(self, key: str) -> Any:
        """Return the tensor registered under the official ``state_dict`` key."""

    def conv(
        self, x: Any, weight_key: str, bias_key: str | None, *, stride: int, padding: int
    ) -> Any:
        """2-D convolution with symmetric zero padding."""

    def bn(self, x: Any, prefix: str, *, eps: float) -> Any:
        """BatchNorm using ``{prefix}.weight/.bias/.running_mean/.running_var``."""

    def relu(self, x: Any) -> Any: ...

    def add(self, *xs: Any) -> Any: ...

    def concat(self, xs: list[Any]) -> Any:
        """Concatenate along the channel axis."""

    def resize(self, x: Any, size: tuple[int, int]) -> Any:
        """Bilinear resize with ``align_corners=False`` (PyTorch semantics)."""

    def avg_pool(self, x: Any, *, kernel: int, stride: int, padding: int) -> Any:
        """Average pooling with ``count_include_pad=True`` (PyTorch default)."""

    def global_avg_pool(self, x: Any) -> Any:
        """Average over the spatial dimensions, keeping them as size 1."""

    def spatial_shape(self, x: Any) -> tuple[int, int]:
        """Static ``(height, width)`` of ``x``."""


class JaxBackend:
    """Evaluate the network with JAX.

    Args:
        params: Learnable tensors keyed by official ``state_dict`` name.
        state: BatchNorm buffers keyed by official ``state_dict`` name.
        training: Use batch statistics and record updated running statistics.
        momentum: BatchNorm running-statistics momentum (PyTorch convention:
            ``new = (1 - momentum) * old + momentum * batch``).

    After a forward pass in training mode, :attr:`new_state` holds the updated
    buffers for every BatchNorm that was visited.
    """

    def __init__(
        self,
        params: dict[str, jax.Array],
        state: dict[str, jax.Array] | None = None,
        *,
        training: bool = False,
        momentum: float = 0.1,
    ) -> None:
        self.params = params
        self.state = state if state is not None else {}
        self.training = training
        self.momentum = momentum
        self.new_state: dict[str, jax.Array] = {}

    # -- parameter access ----------------------------------------------------------
    def param(self, key: str) -> jax.Array:
        try:
            return self.params[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise KeyError(f"missing parameter {key!r}") from exc

    def _buffer(self, key: str) -> jax.Array:
        try:
            return self.state[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise KeyError(f"missing buffer {key!r}") from exc

    # -- operators -----------------------------------------------------------------
    def conv(
        self,
        x: jax.Array,
        weight_key: str,
        bias_key: str | None,
        *,
        stride: int,
        padding: int,
    ) -> jax.Array:
        weight = self.param(weight_key)
        y = lax.conv_general_dilated(
            x,
            weight,
            window_strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
        if bias_key is not None:
            y = y + self.param(bias_key).reshape(1, -1, 1, 1)
        return y

    def bn(self, x: jax.Array, prefix: str, *, eps: float) -> jax.Array:
        gamma = self.param(f"{prefix}.weight")
        beta = self.param(f"{prefix}.bias")
        if self.training:
            mean = jnp.mean(x, axis=(0, 2, 3))
            # PyTorch normalises with the biased variance but tracks the
            # unbiased one in ``running_var``.
            var = jnp.mean(jnp.square(x - mean.reshape(1, -1, 1, 1)), axis=(0, 2, 3))
            count = x.shape[0] * x.shape[2] * x.shape[3]
            unbiased = var * (count / max(count - 1, 1))
            m = self.momentum
            running_mean = self._buffer(f"{prefix}.running_mean")
            running_var = self._buffer(f"{prefix}.running_var")
            tracked = self._buffer(f"{prefix}.num_batches_tracked")
            self.new_state[f"{prefix}.running_mean"] = lax.stop_gradient(
                (1.0 - m) * running_mean + m * mean
            )
            self.new_state[f"{prefix}.running_var"] = lax.stop_gradient(
                (1.0 - m) * running_var + m * unbiased
            )
            self.new_state[f"{prefix}.num_batches_tracked"] = tracked + 1
        else:
            mean = self._buffer(f"{prefix}.running_mean")
            var = self._buffer(f"{prefix}.running_var")

        scale = (gamma * lax.rsqrt(var + eps)).reshape(1, -1, 1, 1)
        shift = (beta - mean * gamma * lax.rsqrt(var + eps)).reshape(1, -1, 1, 1)
        return x * scale + shift

    def relu(self, x: jax.Array) -> jax.Array:
        return jnp.maximum(x, 0.0)

    def add(self, *xs: jax.Array) -> jax.Array:
        total = xs[0]
        for other in xs[1:]:
            total = total + other
        return total

    def concat(self, xs: list[jax.Array]) -> jax.Array:
        return jnp.concatenate(xs, axis=1)

    def resize(self, x: jax.Array, size: tuple[int, int]) -> jax.Array:
        height, width = size
        if x.shape[2] == height and x.shape[3] == width:
            return x
        # ``antialias=False`` plus the half-pixel sampling convention of
        # ``jax.image.resize`` reproduces ``F.interpolate(mode='bilinear',
        # align_corners=False)``.
        return jax.image.resize(
            x, (x.shape[0], x.shape[1], height, width), method="bilinear", antialias=False
        )

    def avg_pool(self, x: jax.Array, *, kernel: int, stride: int, padding: int) -> jax.Array:
        # Expressed as a depth-wise convolution with a constant ``1 / k^2``
        # kernel.  This is exactly ``nn.AvgPool2d(count_include_pad=True)``
        # (zero padding contributes 0 to the sum while the divisor stays the
        # full window area) and, unlike ``lax.reduce_window``, it supports
        # reverse-mode differentiation.
        channels = x.shape[1]
        weight = jnp.full((channels, 1, kernel, kernel), 1.0 / (kernel * kernel), x.dtype)
        return lax.conv_general_dilated(
            x,
            weight,
            window_strides=(stride, stride),
            padding=((padding, padding), (padding, padding)),
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
            feature_group_count=channels,
        )

    def global_avg_pool(self, x: jax.Array) -> jax.Array:
        return jnp.mean(x, axis=(2, 3), keepdims=True)

    def spatial_shape(self, x: jax.Array) -> tuple[int, int]:
        return int(x.shape[2]), int(x.shape[3])

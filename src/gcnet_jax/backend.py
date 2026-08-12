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

import os
from typing import Any, Literal, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax import lax

__all__ = ["DEFAULT_CONV_IMPL", "Backend", "ConvImpl", "JaxBackend"]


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


ConvImpl = Literal["auto", "gemm"]

#: Default convolution lowering, overridable with ``GCNET_JAX_CONV=gemm``.
#: See :class:`JaxBackend` for why ``gemm`` exists.
DEFAULT_CONV_IMPL: ConvImpl = os.environ.get("GCNET_JAX_CONV", "auto")  # type: ignore[assignment]


def _conv_as_gemm(
    x: jax.Array, weight: jax.Array, *, stride: int, padding: int
) -> jax.Array:
    """Convolution expressed purely as contractions, bypassing cuDNN.

    A ``kh x kw`` convolution is the sum over taps of ``kh * kw`` strided
    slices, each contracted with the corresponding ``[out, in]`` slice of the
    kernel.  XLA lowers every contraction to a cuBLAS GEMM, so this path works
    on devices whose cuDNN build has no usable convolution engine.

    Mathematically identical to ``lax.conv_general_dilated`` with NCHW/OIHW
    layout; only the floating-point accumulation order differs.
    """
    _, _, kernel_h, kernel_w = weight.shape
    if padding:
        x = jnp.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    batch, channels, height, width = x.shape
    out_h = (height - kernel_h) // stride + 1
    out_w = (width - kernel_w) // stride + 1

    total: jax.Array | None = None
    for i in range(kernel_h):
        for j in range(kernel_w):
            patch = lax.slice(
                x,
                (0, 0, i, j),
                (batch, channels, i + (out_h - 1) * stride + 1, j + (out_w - 1) * stride + 1),
                (1, 1, stride, stride),
            )
            term = jnp.einsum("nchw,oc->nohw", patch, weight[:, :, i, j])
            total = term if total is None else total + term
    assert total is not None
    return total


def _avg_pool_separable(
    x: jax.Array, *, kernel: int, stride: int, padding: int
) -> jax.Array:
    """``AvgPool2d(count_include_pad=True)`` as two separable shifted sums.

    Used by the ``gemm`` convolution path so that pooling does not go through a
    depth-wise convolution (and therefore not through cuDNN either).
    """
    if padding:
        x = jnp.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    batch, channels, height, width = x.shape
    out_h = (height - kernel) // stride + 1
    out_w = (width - kernel) // stride + 1

    rows: jax.Array | None = None
    for i in range(kernel):
        band = lax.slice(
            x,
            (0, 0, i, 0),
            (batch, channels, i + (out_h - 1) * stride + 1, width),
            (1, 1, stride, 1),
        )
        rows = band if rows is None else rows + band
    assert rows is not None

    total: jax.Array | None = None
    for j in range(kernel):
        band = lax.slice(
            rows,
            (0, 0, 0, j),
            (batch, channels, out_h, j + (out_w - 1) * stride + 1),
            (1, 1, 1, stride),
        )
        total = band if total is None else total + band
    assert total is not None
    return total / float(kernel * kernel)


class JaxBackend:
    """Evaluate the network with JAX.

    Args:
        params: Learnable tensors keyed by official ``state_dict`` name.
        state: BatchNorm buffers keyed by official ``state_dict`` name.
        training: Use batch statistics and record updated running statistics.
        momentum: BatchNorm running-statistics momentum (PyTorch convention:
            ``new = (1 - momentum) * old + momentum * batch``).
        conv_impl: How convolutions are lowered.

            ``"auto"``
                ``lax.conv_general_dilated``, which XLA:GPU maps onto cuDNN.
            ``"gemm"``
                Decompose a ``kh x kw`` convolution into ``kh * kw`` shifted
                contractions, each of which XLA lowers to a cuBLAS GEMM, and
                express average pooling as separable shifted sums.  The result
                is mathematically identical but **never calls cuDNN**.

            The ``gemm`` path exists because cuDNN 9 has no working convolution
            engine for Pascal (sm_61) GPUs: every algorithm fails with
            ``CUDNN_STATUS_EXECUTION_FAILED`` while cuBLAS works fine.  It is
            also useful on any device where cuDNN autotuning misbehaves.
            Defaults to :data:`DEFAULT_CONV_IMPL` (env ``GCNET_JAX_CONV``).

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
        conv_impl: ConvImpl | None = None,
    ) -> None:
        self.params = params
        self.state = state if state is not None else {}
        self.training = training
        self.momentum = momentum
        self.conv_impl: ConvImpl = conv_impl or DEFAULT_CONV_IMPL
        if self.conv_impl not in ("auto", "gemm"):
            raise ValueError(f"unknown conv_impl {self.conv_impl!r}; expected 'auto' or 'gemm'")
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
        if self.conv_impl == "gemm":
            y = _conv_as_gemm(x, weight, stride=stride, padding=padding)
        else:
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
        # ``nn.AvgPool2d(count_include_pad=True)``: zero padding contributes 0 to
        # the sum while the divisor stays the full window area.  Unlike
        # ``lax.reduce_window`` both formulations below support reverse-mode
        # differentiation.
        if self.conv_impl == "gemm":
            return _avg_pool_separable(x, kernel=kernel, stride=stride, padding=padding)
        # Depth-wise convolution with a constant ``1 / k^2`` kernel.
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

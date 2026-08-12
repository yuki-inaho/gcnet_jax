"""``Backend`` implementation that emits an ONNX graph instead of computing.

:class:`OnnxBackend` mirrors :class:`gcnet_jax.backend.JaxBackend` operator for
operator: every method appends the ``NodeProto`` an equivalent PyTorch/JAX op
would have produced and returns a small symbolic value (:class:`OnnxValue`)
carrying the resulting *static* NCHW shape instead of any real data. Because
:func:`gcnet_jax.model.forward` is written once against the
:class:`~gcnet_jax.backend.Backend` protocol, running it with this backend
yields a graph that computes exactly what the JAX backend computes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import helper, numpy_helper

__all__ = ["OnnxBackend", "OnnxValue"]


@dataclass(frozen=True, slots=True)
class OnnxValue:
    """A symbolic tensor: the name of the ONNX value that produces it plus its
    static NCHW shape."""

    name: str
    shape: tuple[int, ...]


class OnnxBackend:
    """Builds an ONNX graph while walking the backend-agnostic forward pass.

    Args:
        params: Merged deploy-form ``state_dict`` (learnable tensors *and*
            BatchNorm buffers), keyed by official ``state_dict`` name. Build it
            with :func:`gcnet_jax.params.merge_state_dict`.
    """

    def __init__(self, params: Mapping[str, np.ndarray]) -> None:
        self.params = params
        self._nodes: list[onnx.NodeProto] = []
        self._initializers: dict[str, onnx.TensorProto] = {}
        self._counter = 0

    # -- bookkeeping ----------------------------------------------------------------
    @property
    def nodes(self) -> list[onnx.NodeProto]:
        """Every node emitted so far, in emission order."""
        return self._nodes

    @property
    def initializers(self) -> list[onnx.TensorProto]:
        """Every initializer registered so far (parameters and constants)."""
        return list(self._initializers.values())

    def make_graph(
        self,
        name: str,
        inputs: list[onnx.ValueInfoProto],
        outputs: list[onnx.ValueInfoProto],
    ) -> onnx.GraphProto:
        """Assemble the accumulated nodes/initializers into a ``GraphProto``."""
        return helper.make_graph(self._nodes, name, inputs, outputs, initializer=self.initializers)

    def _next_name(self, op_type: str) -> str:
        self._counter += 1
        return f"{op_type}_{self._counter}"

    def _add_initializer(self, name: str, array: np.ndarray) -> str:
        if name not in self._initializers:
            self._initializers[name] = numpy_helper.from_array(array, name=name)
        return name

    # -- parameter access -------------------------------------------------------
    def param(self, key: str) -> OnnxValue:
        if key not in self._initializers:
            array = np.asarray(self.params[key], dtype=np.float32)
            self._add_initializer(key, array)
        return OnnxValue(key, tuple(self._initializers[key].dims))

    # -- operators ----------------------------------------------------------------
    def conv(
        self,
        x: OnnxValue,
        weight_key: str,
        bias_key: str | None,
        *,
        stride: int,
        padding: int,
    ) -> OnnxValue:
        weight = self.param(weight_key)
        inputs = [x.name, weight.name]
        if bias_key is not None:
            inputs.append(self.param(bias_key).name)

        out_channels, _, kh, kw = weight.shape
        name = self._next_name("Conv")
        self._nodes.append(
            helper.make_node(
                "Conv",
                inputs,
                [name],
                name=name,
                kernel_shape=[kh, kw],
                strides=[stride, stride],
                pads=[padding, padding, padding, padding],
                dilations=[1, 1],
                group=1,
            )
        )
        n, _, h, w = x.shape
        out_h = (h + 2 * padding - kh) // stride + 1
        out_w = (w + 2 * padding - kw) // stride + 1
        return OnnxValue(name, (n, out_channels, out_h, out_w))

    def bn(self, x: OnnxValue, prefix: str, *, eps: float) -> OnnxValue:
        weight = self.param(f"{prefix}.weight")
        bias = self.param(f"{prefix}.bias")
        mean = self.param(f"{prefix}.running_mean")
        var = self.param(f"{prefix}.running_var")

        name = self._next_name("BatchNormalization")
        # No ``training_mode`` attribute -> defaults to 0 (test mode), which is
        # the only mode with a single output.
        self._nodes.append(
            helper.make_node(
                "BatchNormalization",
                [x.name, weight.name, bias.name, mean.name, var.name],
                [name],
                name=name,
                epsilon=float(eps),
                momentum=0.9,
            )
        )
        return OnnxValue(name, x.shape)

    def relu(self, x: OnnxValue) -> OnnxValue:
        name = self._next_name("Relu")
        self._nodes.append(helper.make_node("Relu", [x.name], [name], name=name))
        return OnnxValue(name, x.shape)

    def add(self, *xs: OnnxValue) -> OnnxValue:
        total = xs[0]
        for other in xs[1:]:
            name = self._next_name("Add")
            self._nodes.append(
                helper.make_node("Add", [total.name, other.name], [name], name=name)
            )
            total = OnnxValue(name, total.shape)
        return total

    def concat(self, xs: list[OnnxValue]) -> OnnxValue:
        name = self._next_name("Concat")
        self._nodes.append(
            helper.make_node("Concat", [v.name for v in xs], [name], name=name, axis=1)
        )
        n, _, h, w = xs[0].shape
        channels = sum(v.shape[1] for v in xs)
        return OnnxValue(name, (n, channels, h, w))

    def resize(self, x: OnnxValue, size: tuple[int, int]) -> OnnxValue:
        height, width = size
        if x.shape[2] == height and x.shape[3] == width:
            return x

        name = self._next_name("Resize")
        sizes = np.array([x.shape[0], x.shape[1], height, width], dtype=np.int64)
        sizes_name = self._add_initializer(f"{name}.sizes", sizes)
        # Exactly what ``torch.onnx`` emits for
        # ``F.interpolate(mode='bilinear', align_corners=False)``.
        self._nodes.append(
            helper.make_node(
                "Resize",
                [x.name, "", "", sizes_name],
                [name],
                name=name,
                mode="linear",
                coordinate_transformation_mode="pytorch_half_pixel",
                nearest_mode="floor",
                cubic_coeff_a=-0.75,
            )
        )
        return OnnxValue(name, (x.shape[0], x.shape[1], height, width))

    def avg_pool(self, x: OnnxValue, *, kernel: int, stride: int, padding: int) -> OnnxValue:
        name = self._next_name("AveragePool")
        self._nodes.append(
            helper.make_node(
                "AveragePool",
                [x.name],
                [name],
                name=name,
                kernel_shape=[kernel, kernel],
                strides=[stride, stride],
                pads=[padding, padding, padding, padding],
                # ``nn.AvgPool2d`` defaults to ``count_include_pad=True``.
                count_include_pad=1,
            )
        )
        n, c, h, w = x.shape
        out_h = (h + 2 * padding - kernel) // stride + 1
        out_w = (w + 2 * padding - kernel) // stride + 1
        return OnnxValue(name, (n, c, out_h, out_w))

    def global_avg_pool(self, x: OnnxValue) -> OnnxValue:
        name = self._next_name("GlobalAveragePool")
        self._nodes.append(helper.make_node("GlobalAveragePool", [x.name], [name], name=name))
        return OnnxValue(name, (x.shape[0], x.shape[1], 1, 1))

    def spatial_shape(self, x: OnnxValue) -> tuple[int, int]:
        return (x.shape[2], x.shape[3])

    # -- export-only helpers (not part of the Backend protocol) -------------------
    def rename(self, x: OnnxValue, name: str) -> OnnxValue:
        """Force ``x`` to be materialised under an explicit tensor name.

        Used to give the final graph output a stable, caller-chosen name (e.g.
        ``"logits"``) instead of the auto-generated node name.
        """
        node_name = self._next_name("Identity")
        self._nodes.append(helper.make_node("Identity", [x.name], [name], name=node_name))
        return OnnxValue(name, x.shape)

    def argmax(self, x: OnnxValue, *, axis: int) -> OnnxValue:
        """``ArgMax`` along ``axis`` with ``keepdims=0`` (output is ``int64``)."""
        name = self._next_name("ArgMax")
        self._nodes.append(
            helper.make_node("ArgMax", [x.name], [name], name=name, axis=axis, keepdims=0)
        )
        shape = x.shape[:axis] + x.shape[axis + 1 :]
        return OnnxValue(name, shape)

    def cast(self, x: OnnxValue, name: str, *, to: int) -> OnnxValue:
        """``Cast`` to ONNX element type ``to``, materialised under ``name``."""
        node_name = self._next_name("Cast")
        self._nodes.append(helper.make_node("Cast", [x.name], [name], name=node_name, to=to))
        return OnnxValue(name, x.shape)

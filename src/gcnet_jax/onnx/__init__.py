"""ONNX backend and exporter for GCNet.

:mod:`gcnet_jax.onnx.backend` implements the same
:class:`gcnet_jax.backend.Backend` protocol as
:class:`gcnet_jax.backend.JaxBackend`, but emits ONNX ``NodeProto``s instead of
computing. :mod:`gcnet_jax.onnx.export` drives :func:`gcnet_jax.model.forward`
with it to produce a static-shape ``onnx.ModelProto``.
"""

from __future__ import annotations

from .backend import OnnxBackend, OnnxValue
from .export import export_onnx, onnx_input_output_names, verify_against_jax

__all__ = [
    "OnnxBackend",
    "OnnxValue",
    "export_onnx",
    "onnx_input_output_names",
    "verify_against_jax",
]

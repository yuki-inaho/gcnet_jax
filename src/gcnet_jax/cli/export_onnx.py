"""``gcnet-export-onnx``: build a static-shape ONNX graph from GCNet weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..onnx.export import export_onnx, verify_against_jax
from ._common import add_model_arguments, describe, resolve_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export GCNet to ONNX. The graph is built from the same "
            "backend-agnostic forward pass the JAX runtime uses, so the two "
            "cannot drift apart."
        )
    )
    add_model_arguments(parser)
    parser.add_argument("--out", required=True, help="destination .onnx path")
    parser.add_argument(
        "--input-shape", default="1,3,1024,2048", help="static input shape N,C,H,W"
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--argmax", action="store_true", help="add an int32 argmax output next to the logits"
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="skip the onnxruntime vs JAX comparison"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config, params, state, deploy_ckpt = resolve_model(args)
    print(describe(config))

    shape = tuple(int(v) for v in args.input_shape.split(","))
    if len(shape) != 4:
        raise SystemExit("--input-shape must be N,C,H,W")

    written = export_onnx(
        args.out,
        config,
        params,
        state,
        input_shape=shape,  # type: ignore[arg-type]
        deploy=True,
        output_argmax=args.argmax,
        opset=args.opset,
    )
    print(f"wrote {written} ({written.stat().st_size / 1e6:.1f} MB)")

    if not args.no_verify:
        report = verify_against_jax(
            written,
            config,
            params,
            state,
            input_shape=shape,  # type: ignore[arg-type]
            deploy=True,
            raise_on_mismatch=False,
        )
        print(json.dumps(report, indent=2))
        Path(str(written) + ".verification.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""``gcnet-validate``: reproducible equivalence checks.

Sub-commands
------------
``structure``
    Compare the parameter names/shapes derived from the configuration against
    an official ``.pth`` (or just report the parameter counts).
``reparam``
    Check that the deploy form reproduces the training form numerically.
``onnx``
    Check that onnxruntime reproduces the JAX model numerically.
``torch-parity``
    Check that the JAX model reproduces the mmcv-free PyTorch reference that
    loads the official checkpoint with ``strict=True``.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ..backend import JaxBackend
from ..config import get_config
from ..model import forward
from ..params import count_parameters, state_dict_shapes
from ..reparam import reparameterize
from ..structure import build_structure

_REFERENCE = Path(__file__).resolve().parents[3] / "reference_torch" / "gcnet_torch_reference.py"

_PAPER_PARAMS = {"s": 9_208_326, "m": 34_206_438, "l": 45_162_150}


def _random_input(shape: tuple[int, ...], seed: int = 7) -> np.ndarray:
    return np.random.RandomState(seed).randn(*shape).astype(np.float32)


def _compare(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a - b)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "argmax_agreement": float((a.argmax(1) == b.argmax(1)).mean()),
    }


def _load_reference():
    spec = importlib.util.spec_from_file_location("gcnet_torch_reference", _REFERENCE)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise FileNotFoundError(f"PyTorch reference not found at {_REFERENCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gcnet_torch_reference"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
def cmd_structure(args: argparse.Namespace) -> int:
    variants = ["s", "m", "l"] if args.variant == "all" else [args.variant]
    failures = 0
    for variant in variants:
        config = get_config(variant)
        structure = build_structure(config)
        expected = state_dict_shapes(structure)
        deploy_params = count_parameters(structure, deploy=True)
        record = {
            "variant": config.name,
            "state_dict_tensors": len(expected),
            "train_params": count_parameters(structure),
            "deploy_params": deploy_params,
            "deploy_params_main_path": count_parameters(
                structure, deploy=True, include_aux=False
            ),
            "paper_params_match": deploy_params == _PAPER_PARAMS[variant],
        }

        checkpoint = args.checkpoint or (
            str(Path(args.weights_dir) / f"gcnet_{variant}_cityscapes.pth")
            if args.weights_dir
            else None
        )
        if checkpoint and Path(checkpoint).exists():
            from ..torch_import import load_official_state_dict, validate_state_dict

            state_dict, _ = load_official_state_dict(checkpoint)
            report = validate_state_dict(state_dict, config)
            record["checkpoint"] = Path(checkpoint).name
            record["ok"] = report.ok
            record["missing"] = len(report.missing)
            record["unexpected"] = len(report.unexpected)
            record["shape_mismatch"] = len(report.shape_mismatch)
            record["order_matches"] = list(state_dict) == list(expected)
            if not report.ok:
                failures += 1
        print(json.dumps(record, indent=2))
    return 1 if failures else 0


def cmd_reparam(args: argparse.Namespace) -> int:
    from ._common import resolve_model

    config, params, state, deploy = resolve_model(args)
    if deploy:
        raise SystemExit("--weights is already in deploy form")
    structure = build_structure(config)
    x = jnp.asarray(_random_input(tuple(int(v) for v in args.shape.split(","))))

    train_form = np.asarray(forward(JaxBackend(params, state), structure, x).logits)
    deploy_params, deploy_state = reparameterize(params, state, config)
    deploy_form = np.asarray(
        forward(JaxBackend(deploy_params, deploy_state), structure, x, deploy=True).logits
    )
    report = _compare(train_form, deploy_form)
    report["variant"] = config.name
    print(json.dumps(report, indent=2))
    return 0 if report["max_abs_diff"] < args.tolerance else 1


def cmd_onnx(args: argparse.Namespace) -> int:
    from ..onnx.export import verify_against_jax
    from ._common import resolve_model

    config, params, state, _ = resolve_model(args)
    shape = tuple(int(v) for v in args.shape.split(","))
    report = verify_against_jax(
        args.onnx, config, params, state, input_shape=shape, deploy=True,
        raise_on_mismatch=False,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["max_abs_diff"] < args.tolerance else 1


def cmd_torch_parity(args: argparse.Namespace) -> int:
    from ..torch_import import import_torch, load_official_weights

    torch = import_torch()

    reference = _load_reference()
    variants = ["s", "m", "l"] if args.variant == "all" else [args.variant]
    shape = tuple(int(v) for v in args.shape.split(","))
    x = _random_input(shape)
    failures = 0

    for variant in variants:
        path = args.checkpoint or str(
            Path(args.weights_dir) / f"gcnet_{variant}_cityscapes.pth"
        )
        if not Path(path).exists():
            print(json.dumps({"variant": variant, "skipped": f"{path} not found"}))
            continue

        config = get_config(variant)
        structure = build_structure(config)

        model = reference.build_gcnet(variant)
        reference.load_official_checkpoint(model, path)
        model.eval()
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()

        params, state, _, _ = load_official_weights(path, config)
        actual = np.asarray(forward(JaxBackend(params, state), structure, jnp.asarray(x)).logits)
        record = {"variant": config.name, "form": "train", **_compare(actual, expected)}
        print(json.dumps(record, indent=2))
        failures += record["max_abs_diff"] >= args.tolerance

        deploy_params, deploy_state = reparameterize(params, state, config)
        actual = np.asarray(
            forward(
                JaxBackend(deploy_params, deploy_state), structure, jnp.asarray(x), deploy=True
            ).logits
        )
        record = {"variant": config.name, "form": "deploy", **_compare(actual, expected)}
        print(json.dumps(record, indent=2))
        failures += record["max_abs_diff"] >= args.tolerance

        del model, params, state, deploy_params, deploy_state
        gc.collect()
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    structure = subparsers.add_parser("structure", help="parameter names/shapes/counts")
    structure.add_argument("--variant", default="all", choices=["s", "m", "l", "all"])
    structure.add_argument("--checkpoint", default=None, help="a specific official .pth")
    structure.add_argument(
        "--weights-dir", default="temp/weights", help="directory with gcnet_<v>_cityscapes.pth"
    )
    structure.set_defaults(func=cmd_structure)

    reparam = subparsers.add_parser("reparam", help="train form vs deploy form")
    reparam.add_argument("--weights", required=True)
    reparam.add_argument("--variant", default=None, choices=["s", "m", "l"])
    reparam.add_argument("--config", default=None)
    reparam.add_argument("--num-classes", type=int, default=19)
    reparam.add_argument("--shape", default="1,3,128,256")
    reparam.add_argument("--tolerance", type=float, default=1e-3)
    reparam.set_defaults(func=cmd_reparam)

    onnx_cmd = subparsers.add_parser("onnx", help="onnxruntime vs JAX")
    onnx_cmd.add_argument("--weights", required=True)
    onnx_cmd.add_argument("--onnx", required=True)
    onnx_cmd.add_argument("--variant", default=None, choices=["s", "m", "l"])
    onnx_cmd.add_argument("--config", default=None)
    onnx_cmd.add_argument("--num-classes", type=int, default=19)
    onnx_cmd.add_argument("--shape", default="1,3,1024,2048")
    onnx_cmd.add_argument("--tolerance", type=float, default=1e-3)
    onnx_cmd.set_defaults(func=cmd_onnx)

    parity = subparsers.add_parser("torch-parity", help="JAX vs the official PyTorch reference")
    parity.add_argument("--variant", default="all", choices=["s", "m", "l", "all"])
    parity.add_argument("--checkpoint", default=None)
    parity.add_argument("--weights-dir", default="temp/weights")
    parity.add_argument("--shape", default="1,3,128,256")
    parity.add_argument("--tolerance", type=float, default=1e-3)
    parity.set_defaults(func=cmd_torch_parity)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

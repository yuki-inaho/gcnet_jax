"""``gcnet-reparam``: convert a training-form checkpoint into the deploy form."""

from __future__ import annotations

import argparse

import jax.numpy as jnp
import numpy as np

from ..backend import JaxBackend
from ..checkpoint import load_checkpoint, save_checkpoint
from ..model import forward
from ..reparam import reparameterize
from ..structure import build_structure


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reparameterise every GCBlock into a single biased 3x3 convolution."
    )
    parser.add_argument("--weights", required=True, help="training-form .gcjax.npz")
    parser.add_argument("--out", required=True, help="destination .gcjax.npz")
    parser.add_argument("--keep-aux", action="store_true", help="keep the auxiliary head")
    parser.add_argument(
        "--verify-shape",
        default="1,3,128,256",
        help="N,C,H,W input used to check train/deploy equivalence ('' to skip)",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checkpoint = load_checkpoint(args.weights)
    if checkpoint.deploy:
        print("checkpoint is already in deploy form; nothing to do")
        return 1

    config = checkpoint.config
    structure = build_structure(config)
    params, state = reparameterize(
        checkpoint.params, checkpoint.state, config, include_aux=args.keep_aux
    )

    if args.verify_shape:
        shape = tuple(int(v) for v in args.verify_shape.split(","))
        x = jnp.asarray(
            np.random.RandomState(args.seed).randn(*shape).astype(np.float32)
        )
        before = np.asarray(
            forward(JaxBackend(checkpoint.params, checkpoint.state), structure, x).logits
        )
        after = np.asarray(forward(JaxBackend(params, state), structure, x, deploy=True).logits)
        diff = float(np.abs(before - after).max())
        agree = float((before.argmax(1) == after.argmax(1)).mean())
        print(f"equivalence on {shape}: max_abs_diff={diff:.3e} argmax_agreement={agree:.6f}")

    written = save_checkpoint(args.out, config, params, state, deploy=True)
    print(f"wrote {written} ({written.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

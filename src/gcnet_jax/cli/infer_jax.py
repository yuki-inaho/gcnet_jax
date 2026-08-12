"""``gcnet-infer-jax``: run the JAX model on an image and write a segmentation map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ..backend import JaxBackend
from ..data.cityscapes import CITYSCAPES_CLASSES, colorize
from ..inference import blend, class_distribution, preprocess_image, read_image, write_image
from ..model import forward
from ..structure import build_structure
from ._common import add_model_arguments, resolve_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment an image with the JAX GCNet model.")
    add_model_arguments(parser)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True, help="output PNG (colourised segmentation)")
    parser.add_argument("--overlay", default=None, help="optional blended overlay PNG")
    parser.add_argument("--labels", default=None, help="optional raw train-id PNG")
    parser.add_argument("--size", default="1024,2048", help="inference resolution H,W")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config, params, state, deploy = resolve_model(args)
    structure = build_structure(config)

    image = read_image(args.image)
    height, width = (int(v) for v in args.size.split(","))
    batch = preprocess_image(image, (height, width))

    out = forward(JaxBackend(params, state), structure, jnp.asarray(batch), deploy=deploy)
    labels = np.asarray(jnp.argmax(out.logits, axis=1)[0]).astype(np.uint8)

    import cv2

    labels = cv2.resize(
        labels, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    write_image(args.out, colorize(labels))
    if args.overlay:
        write_image(args.overlay, blend(image, labels))
    if args.labels:
        cv2.imwrite(str(Path(args.labels)), labels)

    distribution = class_distribution(labels, config.num_classes)
    top = sorted(distribution.items(), key=lambda kv: -kv[1])[:8]
    print(json.dumps({CITYSCAPES_CLASSES[i]: round(v, 4) for i, v in top}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

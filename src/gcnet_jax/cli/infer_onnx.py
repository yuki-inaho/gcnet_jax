"""``gcnet-infer-onnx``: run an exported ONNX graph on an image with onnxruntime."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..data.cityscapes import CITYSCAPES_CLASSES, colorize
from ..inference import blend, class_distribution, preprocess_image, read_image, write_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment an image with an exported GCNet ONNX model."
    )
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True, help="output PNG (colourised segmentation)")
    parser.add_argument("--overlay", default=None, help="optional blended overlay PNG")
    parser.add_argument("--labels", default=None, help="optional raw train-id PNG")
    parser.add_argument(
        "--providers", default="CPUExecutionProvider", help="comma separated ORT providers"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    session = ort.InferenceSession(args.onnx, providers=args.providers.split(","))
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise SystemExit(f"expected a single graph input, got {[i.name for i in inputs]}")
    shape = inputs[0].shape
    height, width = int(shape[2]), int(shape[3])
    print(f"model input {inputs[0].name}{shape}; outputs {[o.name for o in session.get_outputs()]}")

    image = read_image(args.image)
    batch = preprocess_image(image, (height, width))

    started = time.time()
    results = session.run(None, {inputs[0].name: batch})
    elapsed = time.time() - started

    names = [o.name for o in session.get_outputs()]
    if "argmax" in names:
        labels = np.asarray(results[names.index("argmax")])[0].astype(np.uint8)
    else:
        labels = np.argmax(np.asarray(results[0])[0], axis=0).astype(np.uint8)

    labels = cv2.resize(
        labels, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    write_image(args.out, colorize(labels))
    if args.overlay:
        write_image(args.overlay, blend(image, labels))
    if args.labels:
        cv2.imwrite(str(Path(args.labels)), labels)

    distribution = class_distribution(labels)
    present = {
        CITYSCAPES_CLASSES[i]: round(v, 4)
        for i, v in sorted(distribution.items(), key=lambda kv: -kv[1])
        if v > 0.0
    }
    print(f"inference {elapsed:.2f}s at {height}x{width}; wrote {args.out}")
    print(json.dumps(present, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

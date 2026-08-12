# justfile for gcnet-jax
#
# All working data (checkpoints, exported ONNX models, training work dirs) lives
# under temp/, which is gitignored in full (see .gitignore). Run `just --list`
# to see this recipe list.

# Default recipe: list everything available.
default:
    just --list

# -- setup -----------------------------------------------------------------

# Install the JAX runtime plus the optional torch extra and dev tools
# (needed to read official .pth checkpoints and run parity checks).
sync:
    uv sync --extra torch

# -- quality -----------------------------------------------------------------

# Run the test suite.
test *ARGS:
    uv run pytest {{ARGS}}

# Lint with ruff.
lint:
    uv run ruff check .

# Format with ruff.
fmt:
    uv run ruff format .

# -- checkpoint / export pipeline --------------------------------------------

# Convert an official .pth (temp/weights/gcnet_<variant>_cityscapes.pth) into the
# pickle-free .gcjax.npz container (training form).
import-ckpt VARIANT:
    uv run gcnet-import-ckpt \
        --weights temp/weights/gcnet_{{VARIANT}}_cityscapes.pth \
        --variant {{VARIANT}} \
        --out temp/artifacts/gcnet_{{VARIANT}}.gcjax.npz

# Reparameterise a training-form .gcjax.npz (from `just import-ckpt`) into the
# deploy (single 3x3 conv per GCBlock) form, verifying train/deploy equivalence.
reparam VARIANT:
    uv run gcnet-reparam \
        --weights temp/artifacts/gcnet_{{VARIANT}}.gcjax.npz \
        --out temp/artifacts/gcnet_{{VARIANT}}_deploy.gcjax.npz

# Export a static-shape ONNX graph (default 1x3x1024x2048) from the training-form
# checkpoint (auto-reparameterised) and verify it against JAX.
export-onnx VARIANT SHAPE="1,3,1024,2048":
    uv run gcnet-export-onnx \
        --weights temp/artifacts/gcnet_{{VARIANT}}.gcjax.npz \
        --variant {{VARIANT}} \
        --out temp/artifacts/gcnet_{{VARIANT}}.onnx \
        --input-shape {{SHAPE}} \
        --argmax

# Segment IMAGE with an exported ONNX model (default: the GCNet-S export above).
infer-onnx IMAGE ONNX="temp/artifacts/gcnet_s.onnx":
    uv run gcnet-infer-onnx \
        --onnx {{ONNX}} \
        --image {{IMAGE}} \
        --out temp/artifacts/segmentation.png \
        --overlay temp/artifacts/overlay.png

# -- training ------------------------------------------------------------------

# Tiny end-to-end training run on synthetic Cityscapes-layout data (no download
# needed): 40 iterations, 64x64 crops. Self-test of the full training pipeline.
train-smoke:
    uv run gcnet-train --smoke --work-dir temp/work_dirs/smoke

# -- validation ------------------------------------------------------------------

# Compare the structurally-derived parameter names/shapes against the official
# .pth files under temp/weights/ (state_dict keys, order, and paper param counts).
validate-structure:
    uv run gcnet-validate structure --variant all --weights-dir temp/weights

# Compare JAX against the mmcv-free PyTorch reference (reference_torch/) loaded
# from the official .pth with strict=True, for both the train and deploy forms.
validate-parity:
    uv run gcnet-validate torch-parity --variant all --weights-dir temp/weights

# NOTICE

This repository (`gcnet-jax`) is licensed under the **MIT License** — see [LICENSE](LICENSE).
It contains no vendored source code from either project named below; it is an independent
reimplementation that reproduces the same module graph, parameter names (official
`state_dict` keys — see `temp/docs/CHECKPOINT_MAPPING.md`), and
forward-pass semantics (`temp/docs/PAPER_CONTRACT.md`) so that it can load
and reproduce the officially published checkpoints.

## GCNet

**Golden Cudgel Network for Real-Time Semantic Segmentation**
Guoyu Yang, Yuan Wang, Daming Shi, Yanzhong Wang. CVPR 2025.
[arXiv:2503.03325](https://arxiv.org/abs/2503.03325)

* Repository: [github.com/gyyang23/GCNet](https://github.com/gyyang23/GCNet)
* License: **MIT License** (Copyright (c) 2026 Guoyu Yang)

The architecture (module structure, submodule names, forward maths, and the RepVGG-style
reparameterisation), the training recipe, and the pretrained Cityscapes checkpoints
(`gcnet_{s,m,l}_cityscapes.pth`) this repository loads and validates against all originate
from this project.

## OpenMMLab mmsegmentation

The official GCNet release is distributed as a fork of `mmsegmentation`
(`temp/reference/GCNet/mmsegmentation/`), which supplies the surrounding framework GCNet is
built on: `EncoderDecoder`, `ConvModule`/`build_norm_layer`/`build_activation_layer`,
`BaseDecodeHead`, `DAPPM` (`mmseg/models/utils/ppm.py`), `CityscapesDataset` (including its
class names and colour palette), and the data-augmentation transforms this repository's
`src/gcnet_jax/data/transforms.py` reproduces the numerical semantics of.

* Repository: [github.com/open-mmlab/mmsegmentation](https://github.com/open-mmlab/mmsegmentation)
* License: **Apache License 2.0**

Cityscapes class names/train-ID mapping and the segmentation colour palette used by
`src/gcnet_jax/data/cityscapes.py` (`CITYSCAPES_CLASSES`, `CITYSCAPES_PALETTE`,
`LABEL_ID_TO_TRAIN_ID`) are copied verbatim from `mmseg/datasets/cityscapes.py`'s `METAINFO`
and the standard `cityscapesscripts` label table it encodes.

## `reference_torch/gcnet_torch_reference.py`

`reference_torch/gcnet_torch_reference.py` is a **derivative work** used only for numerical
verification — the ground truth `tests/test_torch_parity.py` and `gcnet-validate
torch-parity` compare the JAX implementation against. It is a standalone, mmcv/mmengine/mmseg-
free PyTorch reimplementation of GCNet's architecture (backbone, blocks, DAPPM, decode head)
written to load the official `.pth` checkpoints with `strict=True`, reproducing the module
structure and parameter names of `mmseg/models/backbones/gcnet.py`,
`mmseg/models/utils/ppm.py`, and `mmseg/models/decode_heads/gcnet_head.py`. It is **never
imported by the `gcnet_jax` package at runtime** — only by tests and the `gcnet-validate
torch-parity` command, both gated behind the optional `torch` extra
(`uv sync --extra torch`).

Full provenance, scope, and the checkpoint-loading approach used by this file are documented
in [`reference_torch/NOTICE.md`](reference_torch/NOTICE.md).

## Summary

| component | origin | license |
|---|---|---|
| This repository (`gcnet-jax`) | original | MIT |
| Architecture, training recipe, pretrained weights | `github.com/gyyang23/GCNet` | MIT |
| Framework conventions, `DAPPM`, `CityscapesDataset` metadata | `github.com/open-mmlab/mmsegmentation` | Apache-2.0 |
| `reference_torch/gcnet_torch_reference.py` | derivative, verification-only | see [`reference_torch/NOTICE.md`](reference_torch/NOTICE.md) |

# NOTICE

`gcnet_torch_reference.py` is a single-file, standalone PyTorch reference
implementation of **GCNet (Golden Cudgel Network, CVPR 2025)**, written to
load the official pretrained Cityscapes checkpoints with
`model.load_state_dict(state_dict, strict=True)` while depending only on
`torch` (no `mmcv`, `mmengine`, or `mmsegmentation`).

## Provenance

The architecture (module structure, submodule names, forward math, and the
RepVGG-style reparameterization used by `switch_to_deploy()`) is derived
from the official GCNet release:

- Backbone / blocks: `github.com/gyyang23/GCNet`,
  `mmsegmentation/mmseg/models/backbones/gcnet.py`
  (`GCNet`, `Block1x1`, `Block3x3`, `GCBlock`)
- Pyramid pooling: `mmsegmentation/mmseg/models/utils/ppm.py` (`DAPPM`)
- Decode head: `mmsegmentation/mmseg/models/decode_heads/gcnet_head.py`
  (`GCNetHead`)
- Configs (channel widths, block counts, etc.):
  `gcnet-{s,m,l}_4xb3-120k_cityscapes-1024x1024.py`

which is itself built on top of OpenMMLab's `mmsegmentation`
(`github.com/open-mmlab/mmsegmentation`), reusing its `ConvModule` /
`build_norm_layer` / `build_activation_layer` / `resize` conventions and its
`BaseDecodeHead` base class contract (`cls_seg`, `conv_seg`,
`dropout_ratio`, ...).

## Licenses

- `github.com/gyyang23/GCNet`: **MIT License**.
- `github.com/open-mmlab/mmsegmentation`: **Apache License 2.0**.

This file does not vendor or import any code from either repository; it is
an independent reimplementation using plain `torch.nn` that reproduces the
same module graph and parameter names (`state_dict` keys) so that it can
consume the officially published checkpoints (`gcnet_{s,m,l}_cityscapes.pth`)
unmodified.

## Purpose / scope

This module is **verification-only**: it is the numerical ground truth used
to check the JAX port under `src/gcnet_jax/` against the official pretrained
weights (forward-pass parity, and reparameterization parity between
training-mode and deploy-mode). It is **not** imported by the `gcnet_jax`
package at runtime (see the `torch` optional dependency group in
`pyproject.toml`, which exists solely for this reference script and for
reading the official `.pth` checkpoints during conversion/import tooling).

## Checkpoint loading note

The official `.pth` files are raw `mmengine` `Runner` checkpoints; besides
`state_dict` they contain `message_hub`, `optimizer`, and
`param_schedulers`, some of which reference `mmengine` classes (e.g.
`mmengine.logging.HistoryBuffer`) that a plain `torch`-only environment
cannot import. `load_official_checkpoint()` in this file avoids depending on
`mmengine` entirely, and avoids executing arbitrary pickle code, by using a
restricted `pickle.Unpickler` that only allowlists the classes actually
needed to reconstruct tensors and containers (`torch.*`, `numpy.*`,
`collections.OrderedDict`, `builtins`, and the standard `_codecs.encode`
pickle idiom for `bytes`/`str`); every other global resolves to an inert
placeholder that is never imported or executed.

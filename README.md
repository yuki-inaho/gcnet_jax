# GCNet-JAX

A JAX re-implementation of **GCNet — Golden Cudgel Network for Real-Time Semantic Segmentation**
(Guoyu Yang, Yuan Wang, Daming Shi, Yanzhong Wang; CVPR 2025,
[arXiv:2503.03325](https://arxiv.org/abs/2503.03325),
[github.com/gyyang23/GCNet](https://github.com/gyyang23/GCNet)).

* **No OpenMMLab dependency.** `mmcv`, `mmengine` and `mmseg` are never imported.
* **Loads the official pretrained checkpoints** — GCNet-S/M/L Cityscapes weights import with
  zero missing, zero unexpected and zero mismatched tensors.
* **Numerically equivalent to the official implementation** — max abs logit difference
  `6.2e-06`, argmax agreement `1.0` against a PyTorch reference that loads the released
  `.pth` with `strict=True`.
* **Trains** — OHEM cross entropy, SGD + poly LR, the official augmentation pipeline, all in
  JAX/Optax.
* **Exports ONNX** from the same forward code that JAX executes, so the graph cannot drift.

## Why the parameter names matter

The JAX parameter dictionary uses the **official PyTorch `state_dict` keys verbatim**:

```python
params["backbone.stem.2.path_3x3_1.conv1.conv.weight"]   # (32, 32, 3, 3), OIHW
state ["backbone.spp.scales.3.1.bn.running_var"]
params["decode_head.aux_cls_seg_c4.bias"]
```

Activations are NCHW and kernels are OIHW, exactly as in PyTorch, so importing a released
checkpoint is an *identity mapping* — no renaming, no transposition — and "is this the same
network?" reduces to a set comparison.

## Install

```bash
uv sync                 # JAX runtime only
uv sync --extra torch   # + torch, needed to read official .pth files and to run parity checks
```

## Quick start

```bash
# 1. Import the official checkpoint into the pickle-free .gcjax.npz container
uv run gcnet-import-ckpt --weights gcnet_s_cityscapes.pth --variant s \
    --out artifacts/gcnet_s.gcjax.npz

# 2. Segment an image with JAX
uv run gcnet-infer-jax --weights artifacts/gcnet_s.gcjax.npz \
    --image street.png --out seg.png --overlay overlay.png --size 1024,2048

# 3. Export ONNX (auto-reparameterises the GCBlocks) and run it with ONNX Runtime
uv run gcnet-export-onnx --weights artifacts/gcnet_s.gcjax.npz \
    --out artifacts/gcnet_s_1024x2048.onnx --input-shape 1,3,1024,2048 --argmax
uv run gcnet-infer-onnx --onnx artifacts/gcnet_s_1024x2048.onnx \
    --image street.png --out seg_onnx.png

# 4. Training smoke test (synthetic Cityscapes-layout data, no download needed)
uv run gcnet-train --smoke --work-dir ./work_dirs/smoke

# 5. Train on Cityscapes with the official recipe
uv run gcnet-train --variant s --data-root ./data/cityscapes --work-dir ./work_dirs/gcnet-s
```

Library use:

```python
import jax.numpy as jnp
from gcnet_jax import JaxBackend, build_structure, forward, get_config
from gcnet_jax.torch_import import load_official_weights

config = get_config("s")
params, state, report, _ = load_official_weights("gcnet_s_cityscapes.pth", config)
print(report.summary())          # [OK] gcnet-s ... missing=0 unexpected=0 shape_mismatch=0

logits = forward(JaxBackend(params, state), build_structure(config), images).logits
```

## Architecture

Training-time GCBlock (four parallel paths, each a pair of stacked convolutions) collapses into a
single biased 3×3 convolution at inference — the paper's "self-enlarge / self-contract":

```
                 ┌─ path_3x3_1: Conv3x3-BN → Conv1x1-BN ─┐
                 ├─ path_3x3_2: Conv3x3-BN → Conv1x1-BN ─┤
    x ───────────┼─ path_1x1  : Conv1x1-BN → Conv1x1-BN ─┼── + ── ReLU ──▶
                 └─ path_residual: BatchNorm ────────────┘
                                                              reparameterise
                                                                   ▼
                                            x ── Conv3x3 (bias) ── ReLU ──▶
```

| variant | channels | ppm | blocks per stage | head | deploy params | paper |
|---|---|---|---|---|---|---|
| GCNet-S | 32 | 128 | `[4, 4, [5,4], [5,4], [2,2]]` | 64 | 9,208,326 | 9.2 M |
| GCNet-M | 64 | 128 | `[4, 4, [5,4], [5,4], [2,2]]` | 128 | 34,206,438 | 34.2 M |
| GCNet-L | 64 | 128 | `[5, 5, [5,5], [5,5], [3,3]]` | 256 | 45,162,150 | 45.2 M |

## Verified equivalence

| check | result |
|---|---|
| `state_dict` keys / shapes / **order** vs official `.pth` (S, M, L) | exact match, 0 discrepancies |
| JAX vs official PyTorch reference, training form | max abs diff `6.2e-06`, argmax `1.0` |
| JAX vs official PyTorch reference, deploy form | max abs diff `1.1e-05`, argmax `1.0` |
| Reparameterisation (train form vs deploy form) | max abs diff `1.2e-05`, argmax `1.0` |
| ONNX Runtime vs JAX (1×3×1024×2048) | max abs diff `7.9e-06`, argmax `1.0` |
| Real-image JAX output vs ONNX output | pixel-identical |

Reproduce with `uv run gcnet-validate structure|reparam|onnx|torch-parity`.
Full numbers are printed by those commands.

## One forward pass, two backends

`src/gcnet_jax/model.py` is written against a small operator protocol
(`conv`, `bn`, `relu`, `add`, `concat`, `resize`, `avg_pool`, `global_avg_pool`).
`JaxBackend` evaluates it; `OnnxBackend` emits `NodeProto`s. The ONNX graph is therefore
generated by the very code the JAX model runs, rather than by a parallel hand-written exporter.

## A subtlety worth knowing

The official backbone holds `self.relu = nn.ReLU(inplace=True)` and writes

```python
comp_c = self.compression_1(self.relu(x_s))
x_s = x_s + self.down_1(self.relu(x_d))
x_d = x_d + resize(comp_c, size=out_size, ...)
```

Because the activation is **in place**, `x_s` and `x_d` are themselves rectified before the
residual additions read them back. Porting the code as written — without the aliasing — makes
the released weights produce garbage (argmax agreement drops to 0.09 for GCNet-M). This
implementation reproduces the aliasing; see `forward_backbone` in `src/gcnet_jax/model.py` and
[docs/ONBOARDING.md](docs/ONBOARDING.md) §2.

## Layout

```
src/gcnet_jax/
  config.py      structure.py   params.py     backend.py     model.py
  reparam.py     checkpoint.py  torch_import.py
  losses.py      metrics.py     train.py      inference.py
  data/          onnx/          cli/
reference_torch/ mmcv-free PyTorch reference used only for verification
docs/            ONBOARDING.md (the only document kept in-tree)
tests/           structure, parity, reparameterisation, losses, training, ONNX
```

## Documentation

[docs/ONBOARDING.md](docs/ONBOARDING.md) is the entry point: scope, the invariants that must
not be broken, where every other document lives, task boundaries and verification exercises.

The detailed design contracts (paper contract, checkpoint mapping, ONNX contract, training
recipe, measured results) are working documents kept under the untracked `temp/docs/`
directory, so they are not part of a clone. `docs/ONBOARDING.md` §3 lists them with their
paths and purpose.

## Licence

MIT — see [LICENSE](LICENSE). Third-party attribution in [NOTICE.md](NOTICE.md).
The reference implementation and the pretrained weights belong to the GCNet authors
(MIT) and OpenMMLab (Apache-2.0).

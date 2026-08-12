"""GCNet-JAX: a JAX re-implementation of GCNet (Golden Cudgel Network, CVPR 2025).

Reference: Guoyu Yang, Yuan Wang, Daming Shi, Yanzhong Wang,
"Golden Cudgel Network for Real-Time Semantic Segmentation", CVPR 2025
(`arXiv:2503.03325 <https://arxiv.org/abs/2503.03325>`_,
`github.com/gyyang23/GCNet <https://github.com/gyyang23/GCNet>`_).

The package is free of any OpenMMLab dependency.  Parameter dictionaries use
the official PyTorch ``state_dict`` key names verbatim, so importing a released
checkpoint is an identity mapping.

Quick start::

    from gcnet_jax import JaxBackend, build_structure, forward, get_config
    from gcnet_jax.torch_import import load_official_weights

    config = get_config("s")
    params, state, report, _ = load_official_weights("gcnet_s_cityscapes.pth", config)
    logits = forward(JaxBackend(params, state), build_structure(config), images).logits
"""

from __future__ import annotations

from ._version import __version__
from .backend import Backend, JaxBackend
from .checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from .config import GCNetConfig, TrainConfig, get_config, load_config
from .losses import cross_entropy, ohem_cross_entropy
from .metrics import ConfusionMatrix
from .model import GCNetOutput, forward, forward_backbone, forward_head
from .params import (
    count_parameters,
    init_params,
    merge_state_dict,
    param_shapes,
    split_state_dict,
    state_dict_shapes,
    state_shapes,
)
from .reparam import reparameterize
from .structure import GCNetStructure, build_structure

__all__ = [
    "Backend",
    "Checkpoint",
    "ConfusionMatrix",
    "GCNetConfig",
    "GCNetOutput",
    "GCNetStructure",
    "JaxBackend",
    "TrainConfig",
    "__version__",
    "build_structure",
    "count_parameters",
    "cross_entropy",
    "forward",
    "forward_backbone",
    "forward_head",
    "get_config",
    "init_params",
    "load_checkpoint",
    "load_config",
    "merge_state_dict",
    "ohem_cross_entropy",
    "param_shapes",
    "reparameterize",
    "save_checkpoint",
    "split_state_dict",
    "state_dict_shapes",
    "state_shapes",
]

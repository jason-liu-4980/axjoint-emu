# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Bit-exact cross-platform runtime and ONNX compiler for AXERA Gen-1 Pulsar `.joint` models."""

from .axir_compiler import compile_joint_to_axir
from .joint import JointNeuData, LayerMeta, ModelMeta, TensorSpec, parse_joint_neu, unpack_wbt_weights
from .session import AxirSession, JointSession, TensorIO, backend_name, metal_available

__version__ = "0.1.0"

__all__ = [
    "AxirSession",
    "JointNeuData",
    "JointSession",
    "LayerMeta",
    "ModelMeta",
    "TensorIO",
    "TensorSpec",
    "__version__",
    "backend_name",
    "compile_joint_to_axir",
    "metal_available",
    "parse_joint_neu",
    "unpack_wbt_weights",
]

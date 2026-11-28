# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Lifted FP32 NCHW ONNX compiler (`axjoint.onnx_clean_fp32`).

Converts AX620A/AX720 `.joint` NPU models (via `axjoint.ir_compiler` tile-merged
IR) into standard FP32 ONNX Opset-17 graphs in NCHW layout:
  - FP32 `Conv` with folded dequantized weights and biases:
        W_fp32 = 2.0 * w_c * scale
        B_fp32 = bias - ((2^if_bit - 1) * sum(w_c) * scale)   [computed in fp64 -> fp32]
    replacing `ConvInteger`, `Round`, integer epilogues, and 16-bit byte-split ops.
  - NCHW internal layout while keeping `.joint` input/output names, shapes, and
    dtypes at the graph boundary.
  - Op lifting:
      * Sparse 2-input `1x1` residual/FPN/tree-sum Convs -> `Mul + Add`
      * 4-FMA `Stats(Max) -> IDRC_Exp -> Stats(Sum) -> Div` -> `Softmax`
        (split into unpadded active-class runs)
      * Analytical IDRC LUT matcher (checks 256 knots against `Sigmoid`, `Exp`,
        `SiLU`, `Tanh`, `HardSwish`, `LeakyReLU`, threshold `< 1e-3`; falls back
        to exact 65,536-entry `Gather` LUT otherwise)
      * `Pack -> AreaResize -> Affine -> Unpack` -> `AveragePool` / `GlobalAveragePool`
      * `YUV_CCM` -> NCHW `Resize(nearest)` + `Conv 1x1` CCM + `Clip(0, 255)`
      * 2x/4x nearest-neighbor upsampling -> NCHW `Resize(mode="nearest")`
      * Lowered `(1, N*H*W, 1, C)` 1x1 Convs unflattened back to 4D `(N, C, H, W)`
      * Spatial elementwise FMAs promoted to 4D NCHW with `(1, C, 1, 1)` broadcast
  - Activation modes:
      * `clip` (default): `Clip(0, 255)` / `Clip(0, 65535)` matching hardware
        activation range clamping without `Round` quantization.
      * `relu`: replaces `Clip(0, qmax)` with unbounded `Relu`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from .ir_compiler import (
    AX620AMergedOnnxCompiler,
    IRAffine,
    IRAreaResize,
    IRBilinearResize,
    IRConv,
    IRFma,
    IRInput,
    IRMaxPool,
    IROp,
    IROutputSpec,
    IRPack,
    IRUnpack,
    IRYuvCcm,
    _i32_bits_to_f32,
)
from .joint import JointNeuData, ModelMeta, parse_joint_neu


# Lifted High-Level Clean FP32 IR Nodes

@dataclass
class IRSoftmax(IROp):
    """Fused hardware 4-FMA Softmax (`Max -> Exp -> Sum -> Div`)."""
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (times, g)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (times, g)
    times: int = 1
    group_len: int = 8
    # If all consumers only access columns < active_k and every row has exact prefix active_k:
    active_k: int = 0
    # Optional 4D spatial shape (N, H, W, K) when aligned to an NCHW producer
    spatial_shape: Optional[Tuple[int, int, int, int]] = None

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRAvgPool(IROp):
    """Fused `Pack -> AreaResize -> Affine(+0.5) -> Unpack` -> clean FP32 AveragePool."""
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (1, in_h, in_w, ch)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (1, in_h, in_w, ch)
    kh: int = 1
    kw: int = 1
    in_h: int = 1
    in_w: int = 1
    out_h: int = 1
    out_w: int = 1
    ch: int = 1

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRElemAdd(IROp):
    """Lifted sparse 2-input `1x1` Conv (`y[c] = wa[c]*xa[c] + wb[c]*xb[c] + b[c]`)."""
    xa_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, OC)
    xa_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    xb_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, OC)
    xb_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    wa: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))  # (OC,)
    wb: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))  # (OC,)
    bias: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))  # (OC,)
    pm: int = 20
    out_bit: int = 8

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.xa_n, self.xa_o), (self.xb_n, self.xb_o)]


# Analytical IDRC LUT Curve Matcher

def match_idrc_lut(
    idrc_cfg: Tuple[int, bool, bool, int, bytes, bytes, bytes],
    knot_tol: float = 1e-3,
) -> Dict[str, Any]:
    """Identify standard analytical activation curve represented by an AX620A 16-piece IDRC LUT.

    Evaluates exact hardware knot points AND the full 65,536-entry interpolated table against
    standard activations (`sigmoid`, `exp_neg`, `silu`, `tanh`, `hardswish`, `leaky_relu`).
    Returns dict with `kind`, `out_scale`, `max_knot_err`, `full_mae`, `full_max_err`.
    """
    exp_off, in_sign, out_sign, lut_type, starts_b, steps_b, lut_b = idrc_cfg
    if lut_type in (4, 5):
        return {
            "kind": "lut_fallback",
            "out_scale": 1.0,
            "max_knot_err": float("inf"),
            "full_mae": float("inf"),
            "full_max_err": float("inf"),
            "lut_type": lut_type,
            "exp_off": exp_off,
        }
    starts = np.frombuffer(starts_b, dtype=np.int64)
    steps = np.frombuffer(steps_b, dtype=np.int64)
    lut = np.frombuffer(lut_b, dtype=np.int64)
    scale_x = math.ldexp(1.0, exp_off)

    # Full 65,536-entry hardware table
    x_u16 = np.arange(65536, dtype=np.int64)
    p0 = np.searchsorted(starts, x_u16, side="right") - 1
    below = p0 < 0
    piece = np.clip(p0, 0, 15)
    v115 = np.where(below, 0x8000, steps[piece] * (x_u16 - starts[piece]) + 0x8000)
    sub = v115 >> 32
    frac = (v115 >> 16) & 0xFFFF
    idx = 16 * piece + np.clip(sub, 0, 15)
    y_u16 = np.where(sub > 15, lut[16 * piece + 16], (lut[idx] * (65536 - frac) + lut[idx + 1] * frac + 0x8000) >> 16)
    if out_sign:
        y_full = (y_u16 ^ 0x8000).astype(np.uint16).view(np.int16).astype(np.float64)
    else:
        y_full = y_u16.astype(np.float64)
    x_full = ((x_u16 - 32768) if in_sign else x_u16).astype(np.float64) / scale_x

    # Exact knot points (up to 256)
    kx_list: List[float] = []
    ky_list: List[float] = []
    for p in range(16):
        if steps[p] <= 0:
            continue
        dx_u16 = float(1 << 32) / float(steps[p])
        for j in range(16):
            xu = float(starts[p]) + j * dx_u16
            if xu > 65535.0:
                continue
            kx_list.append(((xu - 32768.0) if in_sign else xu) / scale_x)
            lv = int(lut[16 * p + j])
            if out_sign:
                lv = int(np.uint16(lv ^ 0x8000).view(np.int16))
            ky_list.append(float(lv))
    kx = np.asarray(kx_list, dtype=np.float64)
    ky = np.asarray(ky_list, dtype=np.float64)

    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))

    def _exp_neg(z: np.ndarray) -> np.ndarray:
        return np.exp(-np.clip(z, -60.0, 60.0))

    def _silu(z: np.ndarray) -> np.ndarray:
        return z * _sigmoid(z)

    def _hardswish(z: np.ndarray) -> np.ndarray:
        return z * np.clip(z + 3.0, 0.0, 6.0) / 6.0

    candidates: List[Tuple[str, Callable[[np.ndarray], np.ndarray], Sequence[float]]] = [
        ("sigmoid", _sigmoid, (65536.0, 65535.0)),
        ("exp_neg", _exp_neg, (65535.0, 65536.0)),
        ("tanh", np.tanh, (32768.0, 32767.0, 65535.0)),
        ("silu", _silu, (2048.0, 4096.0, 1024.0, 1.0)),
        ("hardswish", _hardswish, (2048.0, 4096.0, 1024.0, 1.0)),
    ]

    best: Optional[Dict[str, Any]] = None
    for kind, fn, scales in candidates:
        if kind == "exp_neg" and in_sign:
            continue
        ref_k = fn(kx)
        ref_f = fn(x_full)
        for s_out in scales:
            knot_err = float(np.max(np.abs(ky / s_out - ref_k))) if kx.size > 0 else 1e9
            if knot_err < knot_tol:
                full_diff = np.abs(y_full / s_out - ref_f)
                cand = {
                    "kind": kind,
                    "out_scale": s_out,
                    "max_knot_err": knot_err,
                    "full_mae": float(np.mean(full_diff)),
                    "full_max_err": float(np.max(full_diff)),
                    "lut_type": lut_type,
                    "exp_off": exp_off,
                }
                if best is None or cand["max_knot_err"] < best["max_knot_err"]:
                    best = cand

    if best is not None:
        return best
    return {
        "kind": "lut_fallback",
        "out_scale": 1.0,
        "max_knot_err": float("inf"),
        "full_mae": float("inf"),
        "full_max_err": float("inf"),
        "lut_type": lut_type,
        "exp_off": exp_off,
    }


# FP32 NCHW ONNX compiler

class AX620ACleanFp32OnnxCompiler:
    """Lifted FP32 NCHW ONNX Opset-17 compiler for AX620A `.joint` models."""

    def __init__(
        self,
        neu: JointNeuData,
        meta: Optional[ModelMeta] = None,
        wbt_index: int = 0,
        variant: str = "clip",
        lift_sparse_add: bool = True,
        run_shape_inference: bool = True,
    ) -> None:
        assert variant in ("clip", "relu"), f"Unsupported variant={variant!r}; expected 'clip' or 'relu'"
        self.neu = neu
        self.meta = meta
        self.wbt_index = wbt_index
        self.variant = variant
        self.lift_sparse_add = lift_sparse_add
        self.run_shape_inference = run_shape_inference

        self.ops: Dict[int, IROp] = {}
        self.outputs: List[IROutputSpec] = []
        self.stats: Dict[str, int] = collections.Counter()
        self.lut_matches: List[Dict[str, Any]] = []

        # ONNX emitter state
        self.nodes: List[onnx.NodeProto] = []
        self.initializers: List[onnx.TensorProto] = []
        self.graph_inputs: List[onnx.ValueInfoProto] = []
        self.graph_outputs: List[onnx.ValueInfoProto] = []
        self._op_seq: int = 0
        self._init_dedup: Dict[Tuple[int, Tuple[int, ...], bytes], str] = {}
        self._idrc_cache: Dict[Tuple[Any, ...], str] = {}

        # Native NCHW / flat producer registry:
        #   _prod_nchw[pid] = (tensor_name, (N, C, H, W), (N, H, W, C)) if spatial 4D NCHW
        #   _prod_flat[pid] = (tensor_name, total_len, native_shape) always populated (lazy flat for NCHW)
        #   _nchw_remap_dims[pid] = (N, H, W, C) if offsets into `pid` must be remapped NHWC -> NCHW
        self._prod_nchw: Dict[int, Tuple[str, Tuple[int, int, int, int], Tuple[int, int, int, int]]] = {}
        self._prod_flat_raw: Dict[int, Tuple[str, int, Tuple[int, ...]]] = {}
        self._prod_flat_lazy: Dict[int, str] = {}
        self._nchw_remap_dims: Dict[int, Tuple[int, int, int, int]] = {}
        self._reshaped_cache: Dict[Tuple[int, Tuple[int, ...]], str] = {}
        # Optional column-stride remap for compact Softmax (when active_k < group_len):
        #   _softmax_compact[pid] = (group_len, active_k)
        self._softmax_compact: Dict[int, Tuple[int, int]] = {}

    # Stage 2: Architectural IR Lifting Passes

    def _build_consumers(self) -> Dict[int, Set[int]]:
        consumers: Dict[int, Set[int]] = {pid: set() for pid in self.ops}
        for pid, op in self.ops.items():
            for p in op.src_pids():
                if p in consumers:
                    consumers[p].add(pid)
        for oi, out in enumerate(self.outputs):
            for v in np.unique(out.nids):
                vi = int(v)
                if vi >= 0 and vi in consumers:
                    consumers[vi].add(-(oi + 1))
        return consumers

    def _topological_order(self) -> List[int]:
        parents: Dict[int, Set[int]] = {pid: op.src_pids() & set(self.ops.keys()) for pid, op in self.ops.items()}
        in_deg: Dict[int, int] = {pid: len(parents[pid]) for pid in self.ops}
        adj: Dict[int, List[int]] = collections.defaultdict(list)
        for pid, ps in parents.items():
            for p in ps:
                adj[p].append(pid)
        q = collections.deque(sorted(pid for pid, deg in in_deg.items() if deg == 0))
        order: List[int] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(adj[u]):
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)
        assert len(order) == len(self.ops), f"IR DAG cycle detected: {len(order)}/{len(self.ops)}"
        return order

    def _pass_unflatten_1x1_convs(self) -> None:
        """Restore 4D `(N, H, W, C)` spatial shapes on `1x1` Convs flattened by FC33 lowering."""
        consumers = self._build_consumers()
        for pid in self._topological_order():
            op = self.ops[pid]
            if not (isinstance(op, IRConv) and op.is_1x1 and op.lp == 1 and op.pp == 1):
                continue
            N0, H0, W0, C0 = op.x_n.shape
            if W0 != 1 or H0 <= 1:
                continue
            tot_pix = N0 * H0
            # Try matching a 4D spatial producer with exact N*H*W == tot_pix and W > 1
            best_nhw: Optional[Tuple[int, int, int]] = None
            for spid in sorted(op.src_pids()):
                sop = self.ops.get(spid)
                if sop is None:
                    continue
                if len(sop.out_shape) == 4:
                    ns, hs, ws, _ = sop.out_shape
                    if ws > 1 and ns * hs * ws == tot_pix:
                        best_nhw = (ns, hs, ws)
                        break
                elif len(sop.out_shape) == 3:
                    hs, ws, _ = sop.out_shape
                    if ws > 1 and hs * ws == tot_pix:
                        best_nhw = (1, hs, ws)
                        break
            # Fallback: check 4D consumer output shape
            if best_nhw is None:
                for cid in sorted(consumers.get(pid, ())):
                    if cid < 0:
                        osh = self.outputs[-cid - 1].shape
                        if len(osh) == 4 and osh[2] > 1 and osh[0] * osh[1] * osh[2] == tot_pix:
                            best_nhw = (osh[0], osh[1], osh[2])
                            break
            if best_nhw is not None:
                ns, hs, ws = best_nhw
                op.x_n = op.x_n.reshape(ns, hs, ws, C0)
                op.x_o = op.x_o.reshape(ns, hs, ws, C0)
                op.out_shape = (ns, hs, ws, op.out_shape[3])
                op.pre_pool_oh = hs
                op.pre_pool_ow = ws
                self.stats["unflattened_1x1_conv"] += 1

    def _pass_fuse_softmax(self) -> None:
        """Fuse hardware 4-FMA `Stats(Max) -> IDRC_Exp -> Stats(Sum) -> Div` chains into `IRSoftmax`."""
        consumers = self._build_consumers()
        to_delete: Set[int] = set()
        new_ops: Dict[int, IROp] = {}

        for pid_div, op_div in list(self.ops.items()):
            if not isinstance(op_div, IRFma):
                continue
            if op_div.stats_cfg is not None or op_div.idrc_cfg is not None or op_div.out_mode != 5:
                continue
            # Wiring for Div(ch2, ch3): ((0, 12, ()), (6, 2, ()), (7, 3, ()))
            if op_div.wiring != ((0, 12, ()), (6, 2, ()), (7, 3, ())):
                continue
            ch2, ch3 = op_div.ch_inputs[2], op_div.ch_inputs[3]
            if ch2 is None or ch3 is None or len(ch2[2]) > 0 or len(ch3[2]) > 0:
                continue
            u2 = np.unique(ch2[0])
            u3 = np.unique(ch3[0])
            if len(u2) != 1 or len(u3) != 1 or int(u2[0]) < 0 or int(u3[0]) < 0:
                continue
            pid_exp, pid_sum = int(u2[0]), int(u3[0])
            op_exp = self.ops.get(pid_exp)
            op_sum = self.ops.get(pid_sum)
            if not (isinstance(op_exp, IRFma) and isinstance(op_sum, IRFma)):
                continue
            # Check op_sum: Stats(SUM, method=0) on op_exp (allows group-aligned row permutation)
            if op_sum.stats_cfg is None or op_sum.wiring != ((0, 4, ()),):
                continue
            g, times, do_abs, method_s, sc_s, pix_rep_s = op_sum.stats_cfg
            if do_abs != 0 or method_s != 0 or sc_s != 1.0:
                continue
            sum_c3 = op_sum.ch_inputs[3]
            if sum_c3 is None or len(sum_c3[0]) != times * g:
                continue
            if not (np.all(sum_c3[0] == pid_exp) and np.array_equal(sum_c3[1], ch2[1])):
                continue
            sum_idx_mat = sum_c3[1].reshape(times, g)
            # Every row of sum_idx_mat must be a contiguous g-aligned group [row_e*g.. row_e*g + g - 1]
            if not (
                np.all((sum_idx_mat[:, 0] % g) == 0)
                and np.array_equal(sum_idx_mat, sum_idx_mat[:, :1] + np.arange(g, dtype=np.int32)[None, :])
            ):
                continue
            row_e = (sum_idx_mat[:, 0] // g).astype(np.int64)
            # Verify div ch3 broadcasts each row k of op_sum (group k -> sum row k)
            div_c3_mat = ch3[1].reshape(times, g)
            if not np.all((div_c3_mat // max(1, pix_rep_s)) == np.arange(times, dtype=np.int32)[:, None]):
                continue
            # Check op_exp: IDRC_EXP(ch3 - ch2)
            if op_exp.idrc_cfg is None or op_exp.wiring != ((0, 13, ()), (2, 3, ()), (3, 2, ()), (8, 7, ())):
                continue
            lut_info = match_idrc_lut(op_exp.idrc_cfg)
            if lut_info["kind"] != "exp_neg":
                continue
            ec2, ec3 = op_exp.ch_inputs[2], op_exp.ch_inputs[3]
            if ec2 is None or ec3 is None or len(ec2[0]) != times * g or len(ec3[0]) != times * g:
                continue
            u_ec3 = np.unique(ec3[0])
            if len(u_ec3) != 1 or int(u_ec3[0]) < 0:
                continue
            pid_max = int(u_ec3[0])
            op_max = self.ops.get(pid_max)
            if not isinstance(op_max, IRFma) or op_max.stats_cfg is None or op_max.wiring != ((0, 4, ()),):
                continue
            g_m, times_m, do_abs_m, method_m, sc_m, pix_rep_m = op_max.stats_cfg
            if (g_m, times_m, do_abs_m, method_m, sc_m) != (g, times, 0, 1, 1.0):
                continue
            max_c3 = op_max.ch_inputs[3]
            if max_c3 is None or len(max_c3[0]) != times * g:
                continue
            # Verify each row r of op_exp subtracts max of the same row of max_c3 (handles permuted H-strips)
            ec3_rows = ec3[1].reshape(times, g) // max(1, pix_rep_m)
            if not np.all(ec3_rows == ec3_rows[:, :1]):
                continue
            r_m = ec3_rows[:, 0].astype(np.int64)
            max_n_mat = max_c3[0].reshape(times, g)
            max_o_mat = max_c3[1].reshape(times, g)
            ec2_n_mat = ec2[0].reshape(times, g)
            ec2_o_mat = ec2[1].reshape(times, g)
            if not (np.array_equal(max_n_mat[r_m], ec2_n_mat) and np.array_equal(max_o_mat[r_m], ec2_o_mat)):
                continue
            # Verify internal ops have NO external consumers
            if not (consumers[pid_max] <= {pid_exp}):
                continue
            if not (consumers[pid_exp] <= {pid_sum, pid_div}):
                continue
            if not (consumers[pid_sum] <= {pid_div}):
                continue

            # Matched exact 4-FMA Softmax
            self.lut_matches.append({"op_pid": pid_div, "fused_into": "Softmax", **lut_info})
            xn_mat = np.ascontiguousarray(ec2_n_mat[row_e])
            xo_mat = np.ascontiguousarray(ec2_o_mat[row_e])

            # Check if every row has uniform active prefix [0..K-1] with -inf in [K..g-1]
            # AND no consumer of pid_div reads column >= K
            active_k = 0
            dyn_mask = xn_mat >= 0
            row_ks = dyn_mask.sum(axis=1)
            if np.all(row_ks == row_ks[0]) and 2 <= int(row_ks[0]) < g:
                K = int(row_ks[0])
                if bool(np.all(dyn_mask[:, :K]) and np.all(~dyn_mask[:, K:])):
                    tail_vals = xo_mat[:, K:].view(np.float32)
                    if bool(np.all(np.isneginf(tail_vals) | (tail_vals < -1e4))):
                        # Check all consumers of pid_div
                        tail_used = False
                        for cid in consumers[pid_div]:
                            if cid < 0:
                                o = self.outputs[-cid - 1]
                                m = o.nids == pid_div
                                if np.any((o.offs[m] % g) >= K):
                                    tail_used = True
                            else:
                                cop = self.ops[cid]
                                for cn, co in cop.input_tag_pairs():
                                    m = cn == pid_div
                                    if np.any((co[m] % g) >= K):
                                        tail_used = True
                        if not tail_used:
                            active_k = K

            # Check if compact active_k aligns directly with a 4D spatial producer `(N, H, W, K)`
            spatial_shape: Optional[Tuple[int, int, int, int]] = None
            if active_k > 0:
                xn_k = xn_mat[:, :active_k]
                u_k = np.unique(xn_k)
                if len(u_k) == 1 and int(u_k[0]) >= 0:
                    sp = self.ops.get(int(u_k[0]))
                    if sp is not None and len(sp.out_shape) == 4:
                        ns, hs, ws, cs = sp.out_shape
                        if ns * hs * ws == times and cs == active_k:
                            spatial_shape = (ns, hs, ws, active_k)
                        elif ns * hs * ws == times and cs >= active_k:
                            spatial_shape = (ns, hs, ws, active_k)

            new_ops[pid_div] = IRSoftmax(
                pid=pid_div,
                op_type="softmax",
                out_shape=(times * g,),
                out_bpe=4,
                x_n=xn_mat,
                x_o=xo_mat,
                times=times,
                group_len=g,
                active_k=active_k,
                spatial_shape=spatial_shape,
            )
            to_delete.update({pid_max, pid_exp, pid_sum})
            self.stats["fused_softmax_4fma"] += 1

        for pid in to_delete:
            del self.ops[pid]
        for pid, op in new_ops.items():
            self.ops[pid] = op

    def _pass_fuse_avgpool(self) -> None:
        """Fuse `Pack(mode=0) -> AreaResize -> Affine(+128) -> Unpack(mode=0)` -> `IRAvgPool`."""
        consumers = self._build_consumers()
        to_delete: Set[int] = set()
        new_ops: Dict[int, IROp] = {}

        for pid_unp, op_unp in list(self.ops.items()):
            if not isinstance(op_unp, IRUnpack) or op_unp.unpack_mode != 0:
                continue
            u_unp = np.unique(op_unp.x_n)
            if len(u_unp) != 1 or int(u_unp[0]) < 0:
                continue
            pid_aff = int(u_unp[0])
            op_aff = self.ops.get(pid_aff)
            if not isinstance(op_aff, IRAffine) or op_aff.signed:
                continue
            if op_aff.k_q8 != (256, 256, 256, 256) or op_aff.b_q8 != (32768, 32768, 32768, 32768):
                continue
            if not np.array_equal(op_unp.x_o, np.arange(op_unp.out_len, dtype=np.int32)):
                continue
            u_aff = np.unique(op_aff.x_n)
            if len(u_aff) != 1 or int(u_aff[0]) < 0:
                continue
            pid_ar = int(u_aff[0])
            op_ar = self.ops.get(pid_ar)
            if not isinstance(op_ar, IRAreaResize) or op_ar.in_signed or op_ar.out_signed:
                continue
            if not np.array_equal(op_aff.x_o, np.arange(op_ar.out_len, dtype=np.int32)):
                continue
            u_ar = np.unique(op_ar.x_n)
            if len(u_ar) != 1 or int(u_ar[0]) < 0:
                continue
            pid_pk = int(u_ar[0])
            op_pk = self.ops.get(pid_pk)
            if not isinstance(op_pk, IRPack) or op_pk.pack_mode != 0:
                continue
            # Check single-consumer chain
            if not (consumers[pid_aff] <= {pid_unp} and consumers[pid_ar] <= {pid_aff} and consumers[pid_pk] <= {pid_ar}):
                continue
            # Map op_ar's input offsets directly through op_pk
            ar_offs = op_ar.x_o
            if int(ar_offs.max()) >= len(op_pk.x_n):
                continue
            src_n = op_pk.x_n[ar_offs].reshape(1, op_ar.in_h, op_ar.in_w, op_ar.ch)
            src_o = op_pk.x_o[ar_offs].reshape(1, op_ar.in_h, op_ar.in_w, op_ar.ch)

            new_ops[pid_unp] = IRAvgPool(
                pid=pid_unp,
                op_type="avgpool",
                out_shape=(1, op_ar.out_h, op_ar.out_w, op_ar.ch),
                out_bpe=1,
                x_n=src_n,
                x_o=src_o,
                kh=op_ar.kh,
                kw=op_ar.kw,
                in_h=op_ar.in_h,
                in_w=op_ar.in_w,
                out_h=op_ar.out_h,
                out_w=op_ar.out_w,
                ch=op_ar.ch,
            )
            to_delete.update({pid_aff, pid_ar, pid_pk})
            self.stats["fused_avgpool_4subip"] += 1

        for pid in to_delete:
            del self.ops[pid]
        for pid, op in new_ops.items():
            self.ops[pid] = op

    def _pass_lift_sparse_1x1_add(self) -> None:
        """Lift 2-input sparse `1x1` Convs (`w[c, c]` & `w[c, c+half]`) into elementwise `IRElemAdd`."""
        if not self.lift_sparse_add:
            return
        for pid, op in list(self.ops.items()):
            if not isinstance(op, IRConv):
                continue
            if not (op.is_1x1 and op.group == 1 and op.lp == 1 and op.pp == 1):
                continue
            if op.ftr_offset0 or op.oftr_signed:
                continue
            if op.pt or op.pb or op.pl or op.pr:
                continue
            N, H, W, IC = op.x_n.shape
            OC = op.out_shape[3]
            if OC < 4 or IC <= OC:
                continue
            w2 = op.w_c[:, :, 0, 0]  # (OC, IC) int8
            # Find candidate channel stride `half_c` from first row with 2 nonzeros
            half_c: Optional[int] = None
            for o in range(OC):
                cols = np.flatnonzero(w2[o] != 0)
                if len(cols) == 2 and int(cols[0]) == o:
                    half_c = int(cols[1]) - o
                    break
            if half_c is None or half_c < OC or half_c >= IC:
                continue
            # Verify every output channel o has nonzeros only in {o, o + half_c}
            ok = True
            n_pair = 0
            for o in range(OC):
                cols = np.flatnonzero(w2[o] != 0)
                allowed = {o}
                if o + half_c < IC:
                    allowed.add(o + half_c)
                if not set(int(c) for c in cols).issubset(allowed):
                    ok = False
                    break
                if len(cols) == 2:
                    n_pair += 1
            if not ok or n_pair < max(2, OC // 2):
                continue

            # Compute exact folded fp32 coefficients in fp64
            xb = float((1 << op.if_bit) - 1)
            w_f64 = w2.astype(np.float64)
            k_f64 = op.scale.astype(np.float64)
            b_f64 = op.bias.astype(np.float64)
            sum_wc = w_f64.sum(axis=1)
            wa_f64 = np.array([w_f64[o, o] for o in range(OC)], dtype=np.float64)
            wb_f64 = np.array([w_f64[o, o + half_c] if (o + half_c < IC) else 0.0 for o in range(OC)], dtype=np.float64)
            wa = (2.0 * wa_f64 * k_f64).astype(np.float32)
            wb = (2.0 * wb_f64 * k_f64).astype(np.float32)
            bias = (b_f64 - xb * sum_wc * k_f64).astype(np.float32)

            xa_n = np.ascontiguousarray(op.x_n[:, :, :, :OC])
            xa_o = np.ascontiguousarray(op.x_o[:, :, :, :OC])
            end_b = min(IC, half_c + OC)
            xb_n_part = op.x_n[:, :, :, half_c:end_b]
            xb_o_part = op.x_o[:, :, :, half_c:end_b]
            if end_b - half_c < OC:
                pad_c = OC - (end_b - half_c)
                xb_n = np.pad(xb_n_part, ((0, 0), (0, 0), (0, 0), (0, pad_c)), constant_values=-1)
                xb_o = np.pad(xb_o_part, ((0, 0), (0, 0), (0, 0), (0, pad_c)), constant_values=0)
            else:
                xb_n = np.ascontiguousarray(xb_n_part)
                xb_o = np.ascontiguousarray(xb_o_part)

            self.ops[pid] = IRElemAdd(
                pid=pid,
                op_type="elem_add",
                out_shape=op.out_shape,
                out_bpe=op.out_bpe,
                xa_n=xa_n,
                xa_o=xa_o,
                xb_n=xb_n,
                xb_o=xb_o,
                wa=wa,
                wb=wb,
                bias=bias,
                pm=op.pm,
                out_bit=op.out_bit,
            )
            self.stats["lifted_sparse_1x1_to_add"] += 1

    # Stage 3: Native NCHW Coordinate Mapping & Structured Tensor Assembly

    def _uid(self, prefix: str) -> str:
        self._op_seq += 1
        return f"{prefix}_{self._op_seq}"

    def _add_init_dedup(self, prefix: str, arr: np.ndarray) -> str:
        # Keep 0-D scalar arrays 0-D (`dims=[]`): `np.ascontiguousarray(scalar_0d)`
        # promotes 0-D to 1-D `[1]`, which breaks ONNX Clip scalar min/max fusion.
        a = arr if arr.ndim == 0 else np.ascontiguousarray(arr)
        t = numpy_helper.from_array(a)
        h = hashlib.blake2b(a.tobytes(), digest_size=16).digest()
        key = (int(t.data_type), tuple(a.shape), h)
        existing = self._init_dedup.get(key)
        if existing is not None:
            return existing
        name = self._uid(prefix)
        t.name = name
        self.initializers.append(t)
        self._init_dedup[key] = name
        return name

    def _const_i64(self, vals: Sequence[int]) -> str:
        return self._add_init_dedup("ci64", np.asarray(vals, dtype=np.int64))

    def _const_f32_scalar(self, val: float) -> str:
        return self._add_init_dedup("cf32", np.asarray(val, dtype=np.float32))

    def _emit_reshape(self, inp: str, shape: Sequence[int]) -> str:
        out = self._uid("reshape")
        self.nodes.append(helper.make_node("Reshape", [inp, self._const_i64(shape)], [out]))
        return out

    def _emit_activation(self, x: str, pm: int, out_bit: int, oftr_signed: bool = False) -> str:
        if pm == 26:
            return x
        if pm == 23:
            if oftr_signed:
                out = self._uid("clip_i16")
                self.nodes.append(
                    helper.make_node("Clip", [x, self._const_f32_scalar(-32768.0), self._const_f32_scalar(32767.0)], [out])
                )
                return out
            if self.variant == "relu":
                out = self._uid("relu")
                self.nodes.append(helper.make_node("Relu", [x], [out]))
                return out
            out = self._uid("clip16")
            self.nodes.append(
                helper.make_node("Clip", [x, self._const_f32_scalar(0.0), self._const_f32_scalar(65535.0)], [out])
            )
            return out
        if pm == 20:
            if self.variant == "relu":
                out = self._uid("relu")
                self.nodes.append(helper.make_node("Relu", [x], [out]))
                return out
            qmax = float((1 << out_bit) - 1)
            out = self._uid("clip8")
            self.nodes.append(
                helper.make_node("Clip", [x, self._const_f32_scalar(0.0), self._const_f32_scalar(qmax)], [out])
            )
            return out
        raise NotImplementedError(f"Clean FP32 unsupported pm={pm}")

    def _register_nchw_prod(
        self,
        pid: int,
        nchw_name: str,
        nhwc_shape: Tuple[int, int, int, int],
    ) -> None:
        N, H, W, C = nhwc_shape
        nchw_shape = (N, C, H, W)
        plen = N * C * H * W
        self._prod_nchw[pid] = (nchw_name, nchw_shape, nhwc_shape)
        self._prod_flat_raw[pid] = (nchw_name, plen, nchw_shape)
        self._reshaped_cache[(pid, nchw_shape)] = nchw_name
        # Only need offset permutation when C > 1 and H*W > 1 (otherwise NHWC == NCHW flat order)
        if C > 1 and H * W > 1:
            self._nchw_remap_dims[pid] = nhwc_shape

    def _register_flat_prod(self, pid: int, name: str, total_len: int, native_shape: Tuple[int, ...]) -> None:
        self._prod_flat_raw[pid] = (name, total_len, native_shape)
        if len(native_shape) == 1 and native_shape[0] == total_len:
            self._prod_flat_lazy[pid] = name
        else:
            self._reshaped_cache[(pid, native_shape)] = name

    def _get_prod_flat(self, pid: int) -> Tuple[str, int, Tuple[int, ...]]:
        name, plen, pshape = self._prod_flat_raw[pid]
        flat = self._prod_flat_lazy.get(pid)
        if flat is None:
            flat = name if pshape == (plen,) else self._emit_reshape(name, [plen])
            self._prod_flat_lazy[pid] = flat
        return flat, plen, pshape

    def _get_prod_reshaped(self, pid: int, shape: Tuple[int, ...]) -> str:
        key = (pid, shape)
        cached = self._reshaped_cache.get(key)
        if cached is not None:
            return cached
        name, plen, pshape = self._prod_flat_raw[pid]
        if pshape == shape:
            self._reshaped_cache[key] = name
            return name
        if shape == (plen,):
            flat, _, _ = self._get_prod_flat(pid)
            self._reshaped_cache[key] = flat
            return flat
        out = self._emit_reshape(name, shape)
        self._reshaped_cache[key] = out
        return out

    def _map_offsets_to_emitted(self, nids: np.ndarray, offs: np.ndarray) -> np.ndarray:
        """Map IR NHWC offsets -> emitted storage offsets (NCHW / compact Softmax) at compile time."""
        out_o = offs
        copied = False
        for pid in np.unique(nids):
            pid_i = int(pid)
            if pid_i < 0:
                continue
            sc = self._softmax_compact.get(pid_i)
            dims = self._nchw_remap_dims.get(pid_i)
            if sc is None and dims is None:
                continue
            if not copied:
                out_o = offs.copy()
                copied = True
            mask = nids == pid_i
            vals = out_o[mask].astype(np.int64)
            if sc is not None:
                g_len, act_k = sc
                vals = (vals // g_len) * act_k + (vals % g_len)
            if dims is not None:
                N, H, W, C = dims
                c = vals % C
                tmp = vals // C
                w = tmp % W
                tmp = tmp // W
                h = tmp % H
                n = tmp // H
                vals = ((n * C + c) * H + h) * W + w
            out_o[mask] = vals.astype(np.int32)
        return out_o

    def _assemble_nchw_from_nhwc(self, x_n_nhwc: np.ndarray, x_o_nhwc: np.ndarray) -> str:
        """Assemble a 4D `(N, C, H, W)` NCHW tensor directly from `(N, H, W, C)` IR tags."""
        xn = np.ascontiguousarray(np.transpose(x_n_nhwc, (0, 3, 1, 2)))
        xo = np.ascontiguousarray(np.transpose(x_o_nhwc, (0, 3, 1, 2)))
        return self._assemble_nd(xn, self._map_offsets_to_emitted(xn, xo), is_nchw_4d=True)

    def _assemble_from_ir(self, nids: np.ndarray, offs: np.ndarray, is_nchw_4d: bool = False) -> str:
        return self._assemble_nd(nids, self._map_offsets_to_emitted(nids, offs), is_nchw_4d=is_nchw_4d)

    def _emit_slice_1d(self, inp: str, start: int, end: int, step: int = 1) -> str:
        out = self._uid("slice")
        if step == 1:
            self.nodes.append(
                helper.make_node("Slice", [inp, self._const_i64([start]), self._const_i64([end]), self._const_i64([0])], [out])
            )
        else:
            self.nodes.append(
                helper.make_node(
                    "Slice",
                    [inp, self._const_i64([start]), self._const_i64([end]), self._const_i64([0]), self._const_i64([step])],
                    [out],
                )
            )
        return out

    def _try_affine_nd(self, pid: int, offs: np.ndarray) -> Optional[str]:
        """Exact N-D affine `Reshape` + `Slice` + `Transpose` + `Expand` directly on emitted layout."""
        S = offs.shape
        k = len(S)
        base = int(offs[(0,) * k])
        strides = []
        for j in range(k):
            if S[j] <= 1:
                strides.append(0)
            else:
                idx = [0] * k
                idx[j] = 1
                strides.append(int(offs[tuple(idx)]) - base)

        pred = np.full(S, base, dtype=np.int64)
        for j in range(k):
            if S[j] > 1 and strides[j] != 0:
                sh_b = [1] * k
                sh_b[j] = S[j]
                pred = pred + (np.arange(S[j], dtype=np.int64) * strides[j]).reshape(sh_b)
        if not np.array_equal(offs, pred):
            return None

        _, plen, pshape = self._prod_flat_raw[pid]
        active = [(j, S[j], strides[j]) for j in range(k) if S[j] > 1 and strides[j] != 0]
        has_bcast = any(S[j] > 1 and strides[j] == 0 for j in range(k))

        if not active:
            pname, _, _ = self._get_prod_flat(pid)
            sl = self._emit_slice_1d(pname, base, base + 1)
            if S == (1,):
                return sl
            out = self._uid("expand")
            self.nodes.append(helper.make_node("Expand", [sl, self._const_i64(S)], [out]))
            return out

        if any(st <= 0 for _, _, st in active):
            return None

        if len(active) == 1:
            aj, aL, aS = active[0]
            end = base + (aL - 1) * aS + 1
            if base < 0 or end > plen:
                return None
            # Try native multi-dim slice on pshape first if clean (avoids flattening)
            if len(pshape) >= 2:
                ps = [1] * len(pshape)
                for i in range(len(pshape) - 2, -1, -1):
                    ps[i] = ps[i + 1] * pshape[i + 1]
                rem = base
                coords = [0] * len(pshape)
                for i in range(len(pshape)):
                    coords[i] = rem // ps[i]
                    rem %= ps[i]
                for p_ax in range(len(pshape)):
                    if pshape[p_ax] > 1 and aS % ps[p_ax] == 0:
                        step = aS // ps[p_ax]
                        if coords[p_ax] + (aL - 1) * step < pshape[p_ax]:
                            x_nd = self._get_prod_reshaped(pid, pshape)
                            starts, ends, axes, steps = [], [], [], []
                            for qi in range(len(pshape)):
                                if qi == p_ax:
                                    s0, e0 = coords[qi], coords[qi] + (aL - 1) * step + 1
                                    if s0 != 0 or e0 != pshape[qi] or step != 1:
                                        starts.append(s0); ends.append(e0); axes.append(qi); steps.append(step)
                                elif pshape[qi] > 1:
                                    starts.append(coords[qi]); ends.append(coords[qi] + 1); axes.append(qi); steps.append(1)
                            cur = x_nd
                            if axes:
                                sl = self._uid("slice_nd")
                                if all(st == 1 for st in steps):
                                    self.nodes.append(helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes)], [sl]))
                                else:
                                    self.nodes.append(helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes), self._const_i64(steps)], [sl]))
                                cur = sl
                            if not has_bcast:
                                cur_sh = tuple(aL if qi == p_ax else 1 for qi in range(len(pshape)))
                                return cur if cur_sh == S else self._emit_reshape(cur, S)
                            bshape = [aL if j == aj else 1 for j in range(k)]
                            r = cur if tuple(bshape) == tuple(aL if qi == p_ax else 1 for qi in range(len(pshape))) else self._emit_reshape(cur, bshape)
                            out = self._uid("expand")
                            self.nodes.append(helper.make_node("Expand", [r, self._const_i64(S)], [out]))
                            return out
                            break
            pname, _, _ = self._get_prod_flat(pid)
            sl = self._emit_slice_1d(pname, base, end, aS)
            if not has_bcast:
                return sl if S == (aL,) else self._emit_reshape(sl, S)
            bshape = [aL if j == aj else 1 for j in range(k)]
            r = self._emit_reshape(sl, bshape)
            out = self._uid("expand")
            self.nodes.append(helper.make_node("Expand", [r, self._const_i64(S)], [out]))
            return out

        def finalize(t_name: str, cur_axes: List[int]) -> str:
            if cur_axes != sorted(cur_axes):
                order = sorted(range(len(cur_axes)), key=lambda idx: cur_axes[idx])
                tr = self._uid("tr")
                self.nodes.append(helper.make_node("Transpose", [t_name], [tr], perm=order))
                t_name = tr
                cur_axes = [cur_axes[i] for i in order]
            if not has_bcast:
                cur_shape = tuple(S[j] for j in cur_axes)
                return t_name if cur_shape == S else self._emit_reshape(t_name, S)
            bshape = [S[j] if j in cur_axes else 1 for j in range(k)]
            r = self._emit_reshape(t_name, bshape)
            out = self._uid("expand")
            self.nodes.append(helper.make_node("Expand", [r, self._const_i64(S)], [out]))
            return out

        def try_pshape(cand_shape: Tuple[int, ...]) -> Optional[str]:
            q = len(cand_shape)
            ps = [1] * q
            for i in range(q - 2, -1, -1):
                ps[i] = ps[i + 1] * cand_shape[i + 1]
            rem = base
            coords = [0] * q
            for i in range(q):
                coords[i] = rem // ps[i]
                rem %= ps[i]
            used_p: Dict[int, Tuple[int, int, int]] = {}
            for aj, aL, aS in active:
                matched_p = -1
                for p_ax in range(q):
                    if cand_shape[p_ax] <= 1 or p_ax in used_p:
                        continue
                    if aS % ps[p_ax] == 0:
                        step = aS // ps[p_ax]
                        if coords[p_ax] + (aL - 1) * step < cand_shape[p_ax]:
                            matched_p = p_ax
                            used_p[p_ax] = (aj, aL, step)
                            break
                if matched_p < 0:
                    return None
            x_nd = self._get_prod_reshaped(pid, cand_shape)
            starts, ends, axes, steps = [], [], [], []
            out_axes_order: List[int] = []
            sl_shape: List[int] = []
            for p_ax in range(q):
                if p_ax in used_p:
                    aj, aL, step = used_p[p_ax]
                    s0 = coords[p_ax]
                    e0 = s0 + (aL - 1) * step + 1
                    if s0 != 0 or e0 != cand_shape[p_ax] or step != 1:
                        starts.append(s0); ends.append(e0); axes.append(p_ax); steps.append(step)
                    out_axes_order.append(aj)
                    sl_shape.append(aL)
                else:
                    if cand_shape[p_ax] > 1:
                        starts.append(coords[p_ax]); ends.append(coords[p_ax] + 1); axes.append(p_ax); steps.append(1)
                    sl_shape.append(1)
            cur = x_nd
            if axes:
                sl = self._uid("slice_nd")
                if all(st == 1 for st in steps):
                    self.nodes.append(helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes)], [sl]))
                else:
                    self.nodes.append(helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes), self._const_i64(steps)], [sl]))
                cur = sl
            # Fast path: if sl_shape already equals S and axes are sorted, skip Reshape completely
            if not has_bcast and out_axes_order == sorted(out_axes_order) and tuple(sl_shape) == S:
                return cur
            active_shape = tuple(S[j] for j in out_axes_order)
            if tuple(sl_shape) != active_shape:
                cur = self._emit_reshape(cur, active_shape)
            return finalize(cur, out_axes_order)

        if len(pshape) >= 2:
            res = try_pshape(pshape)
            if res is not None:
                return res

        act_sorted = sorted(active, key=lambda t: -t[2])
        s_list = [t[2] for t in act_sorted]
        l_list = [t[1] for t in act_sorted]
        j_list = [t[0] for t in act_sorted]
        ok = True
        for r in range(len(act_sorted) - 1):
            if s_list[r] % s_list[r + 1] != 0 or l_list[r + 1] * s_list[r + 1] > s_list[r]:
                ok = False
                break
        if ok:
            s0 = s_list[0]
            need_end = base + l_list[0] * s0
            if need_end > plen and plen % s0 == 0:
                vshape_p = [plen // s0]
                for r in range(len(act_sorted) - 1):
                    vshape_p.append(s_list[r] // s_list[r + 1])
                if s_list[-1] > 1:
                    vshape_p.append(s_list[-1])
                res = try_pshape(tuple(vshape_p))
                if res is not None:
                    return res
            pname, _, _ = self._get_prod_flat(pid)
            if need_end <= plen:
                t_flat = self._emit_slice_1d(pname, base, need_end)
            else:
                pad_r = need_end - plen
                if pad_r >= s0:
                    t_flat = ""
                else:
                    t_sl = self._emit_slice_1d(pname, base, plen)
                    t_flat = self._uid("aff_tpad")
                    self.nodes.append(
                        helper.make_node("Pad", [t_sl, self._const_i64([0, pad_r]), self._const_f32_scalar(0.0)], [t_flat], mode="constant")
                    )
            if t_flat:
                vshape = [l_list[0]]
                for r in range(len(act_sorted) - 1):
                    vshape.append(s_list[r] // s_list[r + 1])
                if s_list[-1] > 1:
                    vshape.append(s_list[-1])
                cur = self._emit_reshape(t_flat, vshape)
                starts, ends, axes = [], [], []
                for r in range(1, len(act_sorted)):
                    if l_list[r] < vshape[r]:
                        starts.append(0); ends.append(l_list[r]); axes.append(r)
                if s_list[-1] > 1:
                    starts.append(0); ends.append(1); axes.append(len(vshape) - 1)
                if axes:
                    sl = self._uid("slice_nd")
                    self.nodes.append(helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes)], [sl]))
                    cur = sl
                cur = self._emit_reshape(cur, tuple(l_list))
                return finalize(cur, j_list)

        if len(act_sorted) >= 2:
            for r in range(len(act_sorted) - 1):
                if s_list[r] < l_list[r + 1] * s_list[r + 1] and s_list[r] % s_list[r + 1] == 0:
                    chunk = s_list[r] // s_list[r + 1]
                    ax_j = j_list[r + 1]
                    L_ax = l_list[r + 1]
                    if chunk >= 1 and (L_ax + chunk - 1) // chunk <= 16:
                        parts = []
                        for start_i in range(0, L_ax, chunk):
                            end_i = min(L_ax, start_i + chunk)
                            sl_obj = [slice(None)] * k
                            sl_obj[ax_j] = slice(start_i, end_i)
                            sub = self._try_affine_nd(pid, offs[tuple(sl_obj)])
                            if sub is None:
                                parts = []
                                break
                            parts.append(sub)
                        if parts:
                            out = self._uid("cat_win")
                            self.nodes.append(helper.make_node("Concat", parts, [out], axis=ax_j))
                            return out
        return None

    def _try_block_repeat(
        self, nids: np.ndarray, offs: np.ndarray, depth: int, is_nchw_4d: bool = False
    ) -> Optional[str]:
        """Detect spatial nearest-neighbor upsampling -> ONNX `Resize(nearest)` (or Expand)."""
        S = nids.shape
        k = len(S)
        if k == 1:
            n_el = S[0]
            if n_el < 64:
                return None
            for blk in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                if n_el % (2 * blk) == 0:
                    nm = nids.reshape(-1, 2, blk)
                    om = offs.reshape(-1, 2, blk)
                    if np.array_equal(nm[:, 0], nm[:, 1]) and np.array_equal(om[:, 0], om[:, 1]):
                        core = self._assemble_nd(nm[:, 0], om[:, 0], depth + 1, False)
                        n_grp = n_el // (2 * blk)
                        r1 = self._emit_reshape(core, [n_grp, 1, blk])
                        ex = self._uid("rep1d_exp")
                        self.nodes.append(helper.make_node("Expand", [r1, self._const_i64([n_grp, 2, blk])], [ex]))
                        return self._emit_reshape(ex, [n_el])
            return None

        rep_factors = [1] * k
        found = False
        cur_n, cur_o = nids, offs
        for ax in range(k):
            d = S[ax]
            if d >= 2 and d % 2 == 0:
                f = 1
                while (d // f) % 2 == 0:
                    nf = f * 2
                    sl0 = [slice(None)] * k
                    sl1 = [slice(None)] * k
                    sl0[ax] = slice(0, None, 2)
                    sl1[ax] = slice(1, None, 2)
                    t_n0 = cur_n[tuple(sl0)]
                    t_n1 = cur_n[tuple(sl1)]
                    if np.array_equal(t_n0, t_n1) and np.array_equal(cur_o[tuple(sl0)], cur_o[tuple(sl1)]):
                        cur_n = t_n0
                        cur_o = cur_o[tuple(sl0)]
                        f = nf
                        found = True
                    else:
                        break
                rep_factors[ax] = f
        if not found:
            return None

        core = self._assemble_nd(cur_n, cur_o, depth + 1, is_nchw_4d=is_nchw_4d)
        # Standard ONNX `Resize(mode="nearest")` for 4D NCHW spatial upsampling
        if is_nchw_4d and k == 4 and rep_factors[0] == 1 and rep_factors[1] == 1 and (rep_factors[2] > 1 or rep_factors[3] > 1):
            scales = self._add_init_dedup(
                "up_scales", np.array([1.0, 1.0, float(rep_factors[2]), float(rep_factors[3])], dtype=np.float32)
            )
            out = self._uid("resize_nn")
            self.nodes.append(helper.make_node("Resize", [core, "", scales], [out], mode="nearest"))
            self.stats["emitted_resize_nn"] += 1
            return out

        unsq_shape: List[int] = []
        exp_shape: List[int] = []
        for ax in range(k):
            unsq_shape.append(S[ax] // rep_factors[ax])
            exp_shape.append(S[ax] // rep_factors[ax])
            if rep_factors[ax] > 1:
                unsq_shape.append(1)
                exp_shape.append(rep_factors[ax])
        r1 = self._emit_reshape(core, unsq_shape)
        ex = self._uid("repeat_exp")
        self.nodes.append(helper.make_node("Expand", [r1, self._const_i64(exp_shape)], [ex]))
        return self._emit_reshape(ex, S)

    def _try_pixel_shuffle(self, pid: int, offs: np.ndarray) -> Optional[str]:
        """Detect exact 4D NCHW `DepthToSpace(bs=2)` or `SpaceToDepth(bs=2)` -> single ONNX op"""
        if offs.ndim != 4:
            return None
        sp = self._prod_nchw.get(pid)
        if sp is None:
            return None
        src_name, (pN, pC, pH, pW), _ = sp
        N, C, H, W = offs.shape
        if N != pN:
            return None
        # 1. DepthToSpace(blocksize=2): (N, 4*C, H//2, W//2) -> (N, C, H, W)
        if pC == 4 * C and H == 2 * pH and W == 2 * pW:
            n_g = np.arange(N, dtype=np.int64)[:, None, None, None]
            c_g = np.arange(C, dtype=np.int64)[None, :, None, None]
            h_g = np.arange(H, dtype=np.int64)[None, None, :, None]
            w_g = np.arange(W, dtype=np.int64)[None, None, None, :]
            hp, wp = h_g // 2, w_g // 2
            bh, bw = h_g % 2, w_g % 2
            for mode_name, c_src in (
                ("CRD", c_g * 4 + bh * 2 + bw),
                ("DCR", (bh * 2 + bw) * C + c_g),
            ):
                pred = ((n_g * pC + c_src) * pH + hp) * pW + wp
                if np.array_equal(offs, pred):
                    out = self._uid("d2s")
                    self.nodes.append(helper.make_node("DepthToSpace", [src_name], [out], blocksize=2, mode=mode_name))
                    self.stats["emitted_depth_to_space"] += 1
                    return out
        # 2. SpaceToDepth(blocksize=2): (N, C//4, 2*H, 2*W) -> (N, C, H, W)
        if C == 4 * pC and pH == 2 * H and pW == 2 * W:
            n_g = np.arange(N, dtype=np.int64)[:, None, None, None]
            c_g = np.arange(C, dtype=np.int64)[None, :, None, None]
            h_g = np.arange(H, dtype=np.int64)[None, None, :, None]
            w_g = np.arange(W, dtype=np.int64)[None, None, None, :]
            blk = c_g // pC
            c_src = c_g % pC
            h_src = h_g * 2 + (blk // 2)
            w_src = w_g * 2 + (blk % 2)
            pred = ((n_g * pC + c_src) * pH + h_src) * pW + w_src
            if np.array_equal(offs, pred):
                out = self._uid("s2d")
                self.nodes.append(helper.make_node("SpaceToDepth", [src_name], [out], blocksize=2))
                self.stats["emitted_space_to_depth"] += 1
                return out
        return None

    def _assemble_nd(
        self, nids: np.ndarray, offs: np.ndarray, depth: int = 0, is_nchw_4d: bool = False
    ) -> str:
        """Assemble a float32 ONNX tensor of exact shape `nids.shape` directly from emitted-layout offsets."""
        S = nids.shape
        n_el = nids.size
        assert n_el > 0
        flat_n = nids.reshape(-1)
        flat_o = offs.reshape(-1)

        uniq_nids = np.unique(flat_n)

        # Rule 0: All constant (`nid == -1`)
        if len(uniq_nids) == 1 and int(uniq_nids[0]) == -1:
            if n_el > 16 and np.all(flat_o == flat_o[0]):
                sc = self._const_f32_scalar(_i32_bits_to_f32(int(flat_o[0])))
                out = self._uid("const_exp")
                self.nodes.append(helper.make_node("Expand", [sc, self._const_i64(S)], [out]))
                return out
            if n_el > 64:
                for p in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024):
                    if p * 4 <= n_el and n_el % p == 0:
                        mat = flat_o.reshape(-1, p)
                        if np.all(mat == mat[:1]):
                            pat = self._add_init_dedup("const_pat", mat[:1].view(np.float32))
                            ex = self._uid("const_pexp")
                            self.nodes.append(helper.make_node("Expand", [pat, self._const_i64([n_el // p, p])], [ex]))
                            return self._emit_reshape(ex, S)
            vals = offs.view(np.float32)
            return self._add_init_dedup("const_nd", vals)

        # Rule 1: Single dynamic producer
        if len(uniq_nids) == 1:
            pid = int(uniq_nids[0])
            raw_name, plen, pshape = self._prod_flat_raw[pid]
            if flat_o[0] == 0 and n_el == plen and np.array_equal(flat_o, np.arange(n_el, dtype=np.int32)):
                if pshape == S:
                    return raw_name
                return self._get_prod_reshaped(pid, S)
            if flat_o[-1] - flat_o[0] == n_el - 1 and np.array_equal(
                flat_o, np.arange(flat_o[0], flat_o[0] + n_el, dtype=np.int32)
            ):
                # Prefer clean native multi-dim Slice over flatten+Slice when pshape matches
                aff_fast = self._try_affine_nd(pid, offs)
                if aff_fast is not None:
                    return aff_fast
                pname, _, _ = self._get_prod_flat(pid)
                sl = self._emit_slice_1d(pname, int(flat_o[0]), int(flat_o[0]) + n_el)
                return sl if S == (n_el,) else self._emit_reshape(sl, S)
            aff = self._try_affine_nd(pid, offs)
            if aff is not None:
                return aff
            if is_nchw_4d:
                ps = self._try_pixel_shuffle(pid, offs)
                if ps is not None:
                    return ps
            if depth < 3:
                rep = self._try_block_repeat(nids, offs, depth, is_nchw_4d=is_nchw_4d)
                if rep is not None:
                    return rep
            # Single-PID axis-run slab split (for NCHW check axis 1 first, else last axis)
            c_axis = 1 if (is_nchw_4d and len(S) == 4) else (len(S) - 1)
            if depth < 4 and n_el >= 256 and len(S) >= 2 and 2 <= S[c_axis] <= 2048:
                o_moved = np.moveaxis(offs, c_axis, -1).reshape(-1, S[c_axis])
                c_diffs = o_moved[:, 1:] - o_moved[:, :-1]
                # Expected constant stride between adjacent channels in NCHW or NHWC
                if is_nchw_4d and len(S) == 4 and len(pshape) == 4:
                    exp_d = pshape[2] * pshape[3]
                else:
                    exp_d = 1
                non_unit = np.any(c_diffs != exp_d, axis=0)
                c_trans = np.flatnonzero(non_unit) + 1
                if 1 <= len(c_trans) <= 15:
                    splits = [0] + c_trans.tolist() + [S[c_axis]]
                    parts_c: List[str] = []
                    for s0, s1 in zip(splits[:-1], splits[1:]):
                        sl_obj = [slice(None)] * len(S)
                        sl_obj[c_axis] = slice(s0, s1)
                        parts_c.append(self._assemble_nd(nids[tuple(sl_obj)], offs[tuple(sl_obj)], depth + 1, is_nchw_4d))
                    out_c = self._uid("cat_crun")
                    self.nodes.append(helper.make_node("Concat", parts_c, [out_c], axis=c_axis))
                    return out_c
            # Periodic spatial axis factoring (checks all axes including W at the last index in NCHW)
            if depth < 4 and n_el >= 256 and len(S) >= 2:
                spatial_axes = [2, 3, 1, 0] if (is_nchw_4d and len(S) == 4) else list(reversed(range(len(S))))
                for ax in spatial_axes:
                    d_ax = S[ax]
                    if d_ax < 4:
                        continue
                    d_unit = np.diff(offs.astype(np.int64), axis=ax)
                    if d_unit.size > 0 and np.all(d_unit == d_unit.flat[0]):
                        continue
                    for p in (2, 3, 4):
                        d_main = (d_ax // p) * p
                        if d_main < 2 * p:
                            continue
                        sl_main = [slice(None)] * len(S)
                        sl_main[ax] = slice(0, d_main)
                        o_main = offs[tuple(sl_main)]
                        sf = S[:ax] + (d_main // p, p) + S[ax + 1 :]
                        of = o_main.reshape(sf)
                        d0 = np.diff(of.astype(np.int64), axis=ax)
                        if d0.size > 0 and np.all(d0 == d0.flat[0]):
                            n_main = nids[tuple(sl_main)]
                            nf = n_main.reshape(sf)
                            parts_p: List[str] = []
                            for r in range(p):
                                sl_r = [slice(None)] * len(sf)
                                sl_r[ax + 1] = slice(r, r + 1)
                                parts_p.append(self._assemble_nd(nf[tuple(sl_r)], of[tuple(sl_r)], depth + 1, False))
                            cat_p = self._uid("cat_per")
                            self.nodes.append(helper.make_node("Concat", parts_p, [cat_p], axis=ax + 1))
                            main_shape = S[:ax] + (d_main,) + S[ax + 1 :]
                            main_t = self._emit_reshape(cat_p, main_shape)
                            if d_main == d_ax:
                                return main_t
                            sl_tail = [slice(None)] * len(S)
                            sl_tail[ax] = slice(d_main, d_ax)
                            tail_t = self._assemble_nd(nids[tuple(sl_tail)], offs[tuple(sl_tail)], depth + 1, is_nchw_4d)
                            out_full = self._uid("cat_ptail")
                            self.nodes.append(helper.make_node("Concat", [main_t, tail_t], [out_full], axis=ax))
                            return out_full

        # Rule 2: Uniform Constant Border Pad
        if depth < 4 and len(S) >= 2 and int(uniq_nids[0]) == -1 and len(uniq_nids) >= 2:
            dyn = nids != -1
            lo: List[int] = []
            hi: List[int] = []
            for ax in range(len(S)):
                other = tuple(i for i in range(len(S)) if i != ax)
                idx = np.flatnonzero(dyn.any(axis=other))
                lo.append(int(idx[0]))
                hi.append(int(idx[-1]) + 1)
            if any(lo[ax] > 0 or hi[ax] < S[ax] for ax in range(len(S))):
                outside_mask = np.ones(S, dtype=bool)
                box = tuple(slice(lo[ax], hi[ax]) for ax in range(len(S)))
                outside_mask[box] = False
                out_o = offs[outside_mask]
                if np.all(out_o == out_o[0]):
                    inner = self._assemble_nd(nids[box], offs[box], depth + 1, is_nchw_4d)
                    pads = lo + [S[ax] - hi[ax] for ax in range(len(S))]
                    cval = _i32_bits_to_f32(int(out_o[0]))
                    out = self._uid("pad_nd")
                    self.nodes.append(
                        helper.make_node("Pad", [inner, self._const_i64(pads), self._const_f32_scalar(cval)], [out], mode="constant")
                    )
                    return out

        # Rule 3: Multi-dimensional Axis Partition / Concat
        if depth < 4 and len(S) >= 2 and len(uniq_nids) >= 2:
            best_ax = -1
            best_splits: Optional[List[int]] = None
            best_score = (10**9, 10**9)
            for ax in range(len(S)):
                d = S[ax]
                if d <= 1:
                    continue
                n_flat = np.moveaxis(nids, ax, 0).reshape(d, -1)
                if bool(np.all(n_flat == n_flat[:, :1])):
                    col0 = n_flat[:, 0]
                    trans = np.flatnonzero(col0[1:] != col0[:-1]) + 1
                    n_slabs = len(trans) + 1
                    if 2 <= n_slabs <= 64:
                        score = (0, n_slabs)
                        if score < best_score:
                            best_score = score; best_ax = ax; best_splits = [0] + trans.tolist() + [d]
                else:
                    diff = np.any(n_flat[1:] != n_flat[:-1], axis=1)
                    trans = np.flatnonzero(diff) + 1
                    n_slabs = len(trans) + 1
                    if 2 <= n_slabs <= 32:
                        score = (1, n_slabs)
                        if score < best_score:
                            best_score = score; best_ax = ax; best_splits = [0] + trans.tolist() + [d]
            if best_ax >= 0 and best_splits is not None:
                parts: List[str] = []
                for s0, s1 in zip(best_splits[:-1], best_splits[1:]):
                    sl_obj = [slice(None)] * len(S)
                    sl_obj[best_ax] = slice(s0, s1)
                    parts.append(self._assemble_nd(nids[tuple(sl_obj)], offs[tuple(sl_obj)], depth + 1, is_nchw_4d))
                out = self._uid("cat_nd")
                self.nodes.append(helper.make_node("Concat", parts, [out], axis=best_ax))
                return out

        # Rule 4: Multi-pid spatial nearest-neighbor upsample
        if depth < 3 and len(S) >= 2:
            rep = self._try_block_repeat(nids, offs, depth, is_nchw_4d=is_nchw_4d)
            if rep is not None:
                return rep

        # Rule 5: 1D contiguous-run Concat (<= 16 runs)
        change = np.empty(n_el, dtype=bool)
        change[0] = True
        change[1:] = (
            (flat_n[1:] != flat_n[:-1])
            | ((flat_n[1:] >= 0) & (flat_o[1:] != flat_o[:-1] + 1))
            | ((flat_n[1:] == -1) & (flat_o[1:] != flat_o[:-1]))
        )
        run_starts = np.flatnonzero(change)
        if len(run_starts) <= 16:
            parts_1d: List[str] = []
            run_ends = np.append(run_starts[1:], n_el)
            for rs, re in zip(run_starts, run_ends):
                pid = int(flat_n[rs])
                rlen = int(re - rs)
                if pid == -1:
                    val = _i32_bits_to_f32(int(flat_o[rs]))
                    if rlen > 16:
                        sc = self._const_f32_scalar(val)
                        ex = self._uid("crun_exp")
                        self.nodes.append(helper.make_node("Expand", [sc, self._const_i64([rlen])], [ex]))
                        parts_1d.append(ex)
                    else:
                        parts_1d.append(self._add_init_dedup("crun", np.full(rlen, val, dtype=np.float32)))
                else:
                    pname, plen, _ = self._get_prod_flat(pid)
                    s0 = int(flat_o[rs])
                    if s0 == 0 and rlen == plen:
                        parts_1d.append(pname)
                    else:
                        parts_1d.append(self._emit_slice_1d(pname, s0, s0 + rlen))
            cat = self._uid("concat")
            self.nodes.append(helper.make_node("Concat", parts_1d, [cat], axis=0))
            return cat if S == (n_el,) else self._emit_reshape(cat, S)

        # Rule 6: Deduplicated Gather fallback
        self.stats["fallback_gather_count"] += 1
        self.stats["fallback_gather_elems"] += n_el
        src_tensors: List[str] = []
        base_map: Dict[int, int] = {}
        cur_base = 0
        has_const = bool(int(uniq_nids[0]) == -1)
        const_u32: Optional[np.ndarray] = None
        if has_const:
            const_u32 = np.unique(flat_o[flat_n == -1].view(np.uint32))
            src_tensors.append(self._add_init_dedup("ctbl", const_u32.view(np.float32)))
            base_map[-1] = 0
            cur_base += len(const_u32)
        for pid in uniq_nids:
            pid_i = int(pid)
            if pid_i < 0:
                continue
            pname, plen, _ = self._get_prod_flat(pid_i)
            src_tensors.append(pname)
            base_map[pid_i] = cur_base
            cur_base += plen

        pool_name = src_tensors[0] if len(src_tensors) == 1 else self._uid("pool")
        if len(src_tensors) > 1:
            self.nodes.append(helper.make_node("Concat", src_tensors, [pool_name], axis=0))

        gidx = np.empty(n_el, dtype=np.int32)
        for pid in uniq_nids:
            pid_i = int(pid)
            mask = flat_n == pid_i
            if pid_i == -1:
                assert const_u32 is not None
                gidx[mask] = np.searchsorted(const_u32, flat_o[mask].view(np.uint32)).astype(np.int32)
            else:
                gidx[mask] = (base_map[pid_i] + flat_o[mask]).astype(np.int32)
        idx_name = self._add_init_dedup("gidx", gidx)
        out = self._uid("gather")
        self.nodes.append(helper.make_node("Gather", [pool_name, idx_name], [out], axis=0))
        return out if S == (n_el,) else self._emit_reshape(out, S)

    # Per-IROp Clean FP32 NCHW Emitters

    def _emit_ir_input(self, op: IRInput) -> None:
        shape = list(op.out_shape)
        n_elems = op.out_len
        if op.is_f32:
            self.graph_inputs.append(helper.make_tensor_value_info(op.gname, TensorProto.FLOAT, shape))
            cur = op.gname
        else:
            in_tp = TensorProto.UINT16 if op.out_bpe == 2 else TensorProto.UINT8
            self.graph_inputs.append(helper.make_tensor_value_info(op.gname, in_tp, shape))
            cur = self._uid("in_f32")
            self.nodes.append(helper.make_node("Cast", [op.gname], [cur], to=TensorProto.FLOAT))

        # If 4D NHWC `(N, H, W, C)` with C > 1 (non-NV12 multi-channel tensor input),
        # transpose once at the graph boundary into native NCHW
        if len(shape) == 4 and shape[3] > 1 and shape[1] * shape[2] > 1:
            nchw = self._uid("in_nchw")
            self.nodes.append(helper.make_node("Transpose", [cur], [nchw], perm=[0, 3, 1, 2]))
            self._register_nchw_prod(op.pid, nchw, (shape[0], shape[1], shape[2], shape[3]))
        else:
            self._register_flat_prod(op.pid, cur, n_elems, tuple(shape))

    def _emit_ir_yuv_ccm(self, op: IRYuvCcm) -> None:
        """Clean NCHW NV12 -> YUV444 (`Resize`) -> `Conv 1x1` CCM -> `Clip(0, 255)`."""
        h, w = op.y_n.shape
        uv_h = h // 2
        y_2d = self._assemble_from_ir(op.y_n, op.y_o)
        uv_2d = self._assemble_from_ir(op.uv_n, op.uv_o)

        y_4d = self._emit_reshape(y_2d, [1, 1, h, w])
        uv_nhwc = self._emit_reshape(uv_2d, [1, uv_h, w // 2, 2])
        uv_nchw = self._uid("uv_nchw")
        self.nodes.append(helper.make_node("Transpose", [uv_nhwc], [uv_nchw], perm=[0, 3, 1, 2]))
        scales_name = self._add_init_dedup("uv_scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        uv_up = self._uid("uv_up")
        self.nodes.append(helper.make_node("Resize", [uv_nchw, "", scales_name], [uv_up], mode="nearest"))

        yuv3 = self._uid("yuv3")
        self.nodes.append(helper.make_node("Concat", [y_4d, uv_up], [yuv3], axis=1))

        # Fold NV21 UV swap (`fmt_42x == 1`) directly into CCM matrix columns (without Gather)
        M_eff = op.M.astype(np.float64).copy()  # (4, 3)
        if op.fmt_42x == 1:
            M_eff = M_eff[:, [0, 2, 1]]
        denom = float(1 << op.shift)
        qmax = float((1 << op.bit) - 1)
        W_ccm = (M_eff / denom).astype(np.float32).reshape(4, 3, 1, 1)
        B_ccm = (op.O.astype(np.float64) / denom).astype(np.float32)

        w_name = self._add_init_dedup("ccm_W", W_ccm)
        b_name = self._add_init_dedup("ccm_B", B_ccm)
        ccm_out = self._uid("ccm_conv")
        self.nodes.append(
            helper.make_node("Conv", [yuv3, w_name, b_name], [ccm_out], kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0])
        )
        clp = self._uid("ccm_clip")
        self.nodes.append(
            helper.make_node("Clip", [ccm_out, self._const_f32_scalar(0.0), self._const_f32_scalar(qmax)], [clp])
        )
        self._register_nchw_prod(op.pid, clp, (1, h, w, 4))

    def _emit_ir_conv(self, op: IRConv) -> None:
        """Clean standard FP32 `Conv` + `Clip`/`Relu` (+ optional `MaxPool`) natively in NCHW."""
        N, H, W, C = op.x_n.shape
        x_nchw = self._assemble_nchw_from_nhwc(op.x_n, op.x_o)  # (N, C, H, W)
        out_ch = op.out_shape[3]
        kh, kw = int(op.w_c.shape[2]), int(op.w_c.shape[3])
        conv_pads = [op.pt, op.pl, op.pb, op.pr]

        if (op.pt or op.pb or op.pl or op.pr) and op.pv_raw != 0:
            pad_out = self._uid("cpad")
            self.nodes.append(
                helper.make_node(
                    "Pad",
                    [x_nchw, self._const_i64([0, 0, op.pt, op.pl, 0, 0, op.pb, op.pr]), self._const_f32_scalar(float(op.pv_raw))],
                    [pad_out],
                    mode="constant",
                )
            )
            x_nchw = pad_out
            conv_pads = [0, 0, 0, 0]

        # Exact FP64 -> FP32 weight & bias folding (avoiding cancellation)
        xb = float((1 << op.if_bit) - 1)
        w_f64 = op.w_c.astype(np.float64)
        k_f64 = op.scale.astype(np.float64)
        b_f64 = op.bias.astype(np.float64)
        if op.ftr_offset0:
            w_eff = 2.0 * w_f64 + 1.0
            sum_we = w_eff.sum(axis=(1, 2, 3))
            W_fp32 = (w_eff * k_f64[:, None, None, None]).astype(np.float32)
            B_fp32 = (b_f64 - 0.5 * xb * sum_we * k_f64).astype(np.float32)
        else:
            sum_wc = w_f64.sum(axis=(1, 2, 3))
            W_fp32 = (2.0 * w_f64 * k_f64[:, None, None, None]).astype(np.float32)
            B_fp32 = (b_f64 - xb * sum_wc * k_f64).astype(np.float32)

        w_name = self._add_init_dedup("W", W_fp32)
        b_name = self._add_init_dedup("B", B_fp32)

        # Depthwise 1x1 Conv (`kh==1, kw==1, group==OC==IC, stride==1, pads==0`)
        # lowers directly to per-channel affine `Mul(x, W[1,C,1,1]) + Add(B[1,C,1,1])`.
        if (
            kh == 1
            and kw == 1
            and op.group == out_ch
            and op.w_c.shape[1] == 1
            and op.sh == 1
            and op.sw == 1
            and all(p == 0 for p in conv_pads)
        ):
            w_sc = self._add_init_dedup("dw1_W", W_fp32.reshape(1, out_ch, 1, 1))
            b_sc = self._add_init_dedup("dw1_B", B_fp32.reshape(1, out_ch, 1, 1))
            ym = self._uid("dw1_mul")
            self.nodes.append(helper.make_node("Mul", [x_nchw, w_sc], [ym]))
            y = self._uid("dw1_add")
            self.nodes.append(helper.make_node("Add", [ym, b_sc], [y]))
            self.stats["lifted_dw_1x1_to_affine"] += 1
        else:
            # Always include explicit `pads` for downstream ONNX runtime compatibility.
            conv_attrs: Dict[str, Any] = {"kernel_shape": [kh, kw], "strides": [op.sh, op.sw], "pads": conv_pads}
            if op.group > 1:
                conv_attrs["group"] = op.group

            y = self._uid("conv")
            self.nodes.append(helper.make_node("Conv", [x_nchw, w_name, b_name], [y], **conv_attrs))
        y = self._emit_activation(y, op.pm, op.out_bit, oftr_signed=op.oftr_signed)

        if op.pm == 20 and (op.lp > 1 or op.pp > 1):
            mp = self._uid("maxpool")
            self.nodes.append(
                helper.make_node("MaxPool", [y], [mp], kernel_shape=[op.lp, op.pp], strides=[op.lp, op.pp], pads=[0, 0, 0, 0])
            )
            y = mp

        self._register_nchw_prod(op.pid, y, (op.out_shape[0], op.out_shape[1], op.out_shape[2], out_ch))

    def _emit_ir_elem_add(self, op: IRElemAdd) -> None:
        """Clean elementwise residual / FPN `Mul + Mul + Add + Add` + Activation in NCHW."""
        OC = op.out_shape[3]
        xa = self._assemble_nchw_from_nhwc(op.xa_n, op.xa_o)
        xb = self._assemble_nchw_from_nhwc(op.xb_n, op.xb_o)

        if not np.allclose(op.wa, 1.0, atol=1e-7):
            wa_n = self._add_init_dedup("add_wa", op.wa.reshape(1, OC, 1, 1))
            ta = self._uid("add_ma")
            self.nodes.append(helper.make_node("Mul", [xa, wa_n], [ta]))
            xa = ta
        if not np.allclose(op.wb, 1.0, atol=1e-7):
            wb_n = self._add_init_dedup("add_wb", op.wb.reshape(1, OC, 1, 1))
            tb = self._uid("add_mb")
            self.nodes.append(helper.make_node("Mul", [xb, wb_n], [tb]))
            xb = tb

        y = self._uid("res_add")
        self.nodes.append(helper.make_node("Add", [xa, xb], [y]))
        if not np.allclose(op.bias, 0.0, atol=1e-7):
            bn = self._add_init_dedup("add_b", op.bias.reshape(1, OC, 1, 1))
            yb = self._uid("add_bias")
            self.nodes.append(helper.make_node("Add", [y, bn], [yb]))
            y = yb

        y = self._emit_activation(y, op.pm, op.out_bit)
        self._register_nchw_prod(op.pid, y, (op.out_shape[0], op.out_shape[1], op.out_shape[2], OC))

    def _emit_ir_maxpool(self, op: IRMaxPool) -> None:
        x_nchw = self._assemble_nchw_from_nhwc(op.x_n, op.x_o)
        # Guard against ORT's Pad+MaxPool fusion bug when an upstream spatial Pad has
        # pad >= kernel_shape (e.g. pad_h=1 before kernel_shape=[1, 2])
        if self.nodes and self.nodes[-1].op_type == "Pad" and self.nodes[-1].output[0] == x_nchw:
            pad_node = self.nodes[-1]
            # Check pad sizes from initializer
            pad_init = next((init for init in self.initializers if init.name == pad_node.input[1]), None)
            if pad_init is not None:
                pvals = numpy_helper.to_array(pad_init).tolist()
                if len(pvals) == 8 and (
                    pvals[2] >= op.lp or pvals[6] >= op.lp or pvals[3] >= op.pp or pvals[7] >= op.pp
                ):
                    # Replace Pad with Concat along padded axes (prevents illegal Pad+MaxPool fusion)
                    self.nodes.pop()
                    cur = pad_node.input[0]
                    c_init = next((init for init in self.initializers if init.name == pad_node.input[2]), None)
                    cval = float(numpy_helper.to_array(c_init).reshape(-1)[0]) if c_init is not None else 0.0
                    # Reconstruct current inner shape from op.x_n (N, H, W, C) -> (N, C, H, W)
                    N, H, W, C = op.x_n.shape
                    cur_shape = [N - pvals[0] - pvals[4], C - pvals[1] - pvals[5], H - pvals[2] - pvals[6], W - pvals[3] - pvals[7]]
                    for ax in range(4):
                        pb_lo, pb_hi = pvals[ax], pvals[ax + 4]
                        if pb_lo == 0 and pb_hi == 0:
                            continue
                        parts = []
                        if pb_lo > 0:
                            sh = list(cur_shape); sh[ax] = pb_lo
                            sc = self._const_f32_scalar(cval)
                            ex = self._uid("mp_padlo")
                            self.nodes.append(helper.make_node("Expand", [sc, self._const_i64(sh)], [ex]))
                            parts.append(ex)
                        parts.append(cur)
                        if pb_hi > 0:
                            sh = list(cur_shape); sh[ax] = pb_hi
                            sc = self._const_f32_scalar(cval)
                            ex = self._uid("mp_padhi")
                            self.nodes.append(helper.make_node("Expand", [sc, self._const_i64(sh)], [ex]))
                            parts.append(ex)
                        cat = self._uid("mp_padcat")
                        self.nodes.append(helper.make_node("Concat", parts, [cat], axis=ax))
                        cur = cat
                        cur_shape[ax] += pb_lo + pb_hi
                    x_nchw = cur
        mp = self._uid("maxpool")
        self.nodes.append(
            helper.make_node("MaxPool", [x_nchw], [mp], kernel_shape=[op.lp, op.pp], strides=[op.lp, op.pp], pads=[0, 0, 0, 0])
        )
        self._register_nchw_prod(op.pid, mp, (op.out_shape[0], op.out_shape[1], op.out_shape[2], op.out_shape[3]))

    def _emit_ir_avgpool(self, op: IRAvgPool) -> None:
        x_nchw = self._assemble_nchw_from_nhwc(op.x_n, op.x_o)  # (1, C, in_h, in_w)
        pad_h = max(op.kh * ((op.in_h + op.kh - 1) // op.kh), op.out_h * op.kh)
        pad_w = max(op.kw * ((op.in_w + op.kw - 1) // op.kw), op.out_w * op.kw)
        cur = x_nchw
        if pad_h != op.in_h or pad_w != op.in_w:
            p = self._uid("avg_pad")
            self.nodes.append(
                helper.make_node("Pad", [cur, self._const_i64([0, 0, 0, 0, 0, 0, pad_h - op.in_h, pad_w - op.in_w]), self._const_f32_scalar(0.0)], [p], mode="constant")
            )
            cur = p
        if pad_h == op.kh and pad_w == op.kw and op.out_h == 1 and op.out_w == 1:
            ap = self._uid("gap")
            self.nodes.append(helper.make_node("GlobalAveragePool", [cur], [ap]))
        else:
            ap = self._uid("avgpool")
            self.nodes.append(
                helper.make_node("AveragePool", [cur], [ap], kernel_shape=[op.kh, op.kw], strides=[op.kh, op.kw], pads=[0, 0, 0, 0])
            )
            if op.out_h != pad_h // op.kh or op.out_w != pad_w // op.kw:
                sl = self._uid("avg_sl")
                self.nodes.append(
                    helper.make_node("Slice", [ap, self._const_i64([0, 0]), self._const_i64([op.out_h, op.out_w]), self._const_i64([2, 3])], [sl])
                )
                ap = sl
        self._register_nchw_prod(op.pid, ap, (1, op.out_h, op.out_w, op.ch))

    def _emit_ir_softmax(self, op: IRSoftmax) -> None:
        """Emit standard ONNX `Softmax` over active classes without `-inf` padding."""
        # Uniform active prefix K aligned to 4D NCHW `(N, K, H, W)` -> `Softmax(axis=1)`.
        if op.active_k > 0 and op.spatial_shape is not None:
            N, H, W, K = op.spatial_shape
            xn_4d = op.x_n[:, :K].reshape(N, H, W, K)
            xo_4d = op.x_o[:, :K].reshape(N, H, W, K)
            x_nchw = self._assemble_nchw_from_nhwc(xn_4d, xo_4d)
            sm = self._uid("softmax")
            self.nodes.append(helper.make_node("Softmax", [x_nchw], [sm], axis=1))
            self._softmax_compact[op.pid] = (op.group_len, K)
            self._register_nchw_prod(op.pid, sm, (N, H, W, K))
            return

        # Uniform active prefix K (1D/2D `[times, K]`) -> `Softmax(axis=1)`.
        if op.active_k > 0:
            K = op.active_k
            x_2d = self._assemble_from_ir(op.x_n[:, :K], op.x_o[:, :K])
            sm = self._uid("softmax")
            self.nodes.append(helper.make_node("Softmax", [x_2d], [sm], axis=1))
            self._softmax_compact[op.pid] = (op.group_len, K)
            self._register_flat_prod(op.pid, sm, op.times * K, (op.times, K))
            return

        # General path: partition rows into contiguous uniform-K runs (e.g. 1250x3, 625x2, 625x8)
        # so each Softmax runs on active classes only without `-inf` padding constants.
        dyn = op.x_n >= 0
        row_ks = dyn.sum(axis=1)
        changes = np.flatnonzero(row_ks[1:] != row_ks[:-1]) + 1
        starts = np.concatenate([[0], changes])
        ends = np.concatenate([changes, [op.times]])
        if len(starts) <= 16 and all(
            int(row_ks[s]) >= 1 and bool(np.all(dyn[s:e, : int(row_ks[s])]) and np.all(~dyn[s:e, int(row_ks[s]) :]))
            for s, e in zip(starts, ends)
        ):
            parts: List[str] = []
            for s, e in zip(starts, ends):
                s_i, e_i = int(s), int(e)
                K = int(row_ks[s_i])
                x_run = self._assemble_from_ir(op.x_n[s_i:e_i, :K], op.x_o[s_i:e_i, :K])
                sm_r = self._uid("softmax")
                self.nodes.append(helper.make_node("Softmax", [x_run], [sm_r], axis=1))
                if K < op.group_len:
                    pad_r = self._uid("sm_pad")
                    self.nodes.append(
                        helper.make_node("Pad", [sm_r, self._const_i64([0, 0, 0, op.group_len - K]), self._const_f32_scalar(0.0)], [pad_r], mode="constant")
                    )
                    sm_r = pad_r
                parts.append(sm_r)
            out_2d = parts[0] if len(parts) == 1 else self._uid("sm_cat")
            if len(parts) > 1:
                self.nodes.append(helper.make_node("Concat", parts, [out_2d], axis=0))
            self._register_flat_prod(op.pid, out_2d, op.times * op.group_len, (op.times, op.group_len))
            return

        # Ultra-rare fallback: replace any `-inf` constants with FP16-safe `-1000.0` before Softmax
        xo_safe = op.x_o.copy()
        cmask = op.x_n == -1
        if np.any(cmask):
            c_f = xo_safe[cmask].view(np.float32)
            c_f = np.where(np.isneginf(c_f) | (c_f < -1000.0), np.float32(-1000.0), c_f)
            xo_safe[cmask] = c_f.view(np.int32)
        x_2d = self._assemble_from_ir(op.x_n, xo_safe)
        sm = self._uid("softmax")
        self.nodes.append(helper.make_node("Softmax", [x_2d], [sm], axis=1))
        self._register_flat_prod(op.pid, sm, op.times * op.group_len, (op.times, op.group_len))

    def _try_emit_spatial_fma(self, op: IRFma) -> bool:
        """Promote pointwise `IRFma` (scale/shift/dequant/sigmoid) to 4D NCHW when aligned"""
        if op.stats_cfg is not None:
            return False
        if any(dm in (0, 2, 4) for dm in op.ch_in_modes) or op.out_mode in (2, 4):
            return False
        # Identify dynamic channels and check if they all match one 4D NCHW spatial shape (N, H, W, C)
        spatial_nhwc: Optional[Tuple[int, int, int, int]] = None
        for ch in op.ch_inputs:
            if ch is None:
                continue
            cn, co, offs_tup = ch
            if len(offs_tup) > 0:
                return False
            u = np.unique(cn)
            if len(u) == 1 and int(u[0]) == -1:
                continue
            if len(u) != 1 or int(u[0]) < 0:
                return False
            sp = self._prod_nchw.get(int(u[0]))
            if sp is None:
                return False
            _, _, nhwc_s = sp
            if len(cn) != int(np.prod(nhwc_s)):
                return False
            if not np.array_equal(co, np.arange(len(cn), dtype=np.int32)):
                return False
            if spatial_nhwc is None:
                spatial_nhwc = nhwc_s
            elif spatial_nhwc != nhwc_s:
                return False
        if spatial_nhwc is None:
            return False
        N, H, W, C = spatial_nhwc
        if op.out_len != N * H * W * C:
            return False

        # Verify constant channels are either scalar or pure per-channel `(1, C, 1, 1)`
        ch_tensors: List[Optional[str]] = [None, None, None, None]
        for idx, ch in enumerate(op.ch_inputs):
            if ch is None:
                continue
            cn, co, _ = ch
            u = np.unique(cn)
            if len(u) == 1 and int(u[0]) == -1:
                vals = co.view(np.float32)
                if np.all(vals == vals[0]):
                    ch_tensors[idx] = self._const_f32_scalar(float(vals[0]))
                else:
                    mat = vals.reshape(N * H * W, C)
                    if np.all(mat == mat[:1]):
                        ch_tensors[idx] = self._add_init_dedup("fma_cvec", mat[0].reshape(1, C, 1, 1))
                    else:
                        return False
            else:
                ch_tensors[idx] = self._prod_nchw[int(u[0])][0]

        wiring = {l: (r, list(c)) for l, r, c in op.wiring}
        memo: Dict[int, str] = {}

        def _c_nchw(vals: List[float]) -> str:
            if len(vals) == 1:
                return self._const_f32_scalar(vals[0])
            arr = np.asarray(vals, dtype=np.float32)
            if len(arr) == C:
                return self._add_init_dedup("fma_cv", arr.reshape(1, C, 1, 1))
            return self._add_init_dedup("fma_cv", arr[np.arange(C) % len(arr)].reshape(1, C, 1, 1))

        def eval_right(right: int, const_vals: List[float]) -> Optional[str]:
            if right in memo and right != 14:
                return memo[right]
            if 0 <= right <= 3:
                res = ch_tensors[right]
                assert res is not None
            elif right == 14:
                res = _c_nchw(const_vals)
            elif right in (6, 7, 11, 12):
                la, lb = {6: (2, 3), 7: (2, 3), 11: (4, 5), 12: (6, 7)}[right]
                ra, ca = wiring[la]
                rb, cb = wiring[lb]
                # Fold Div(IDRC_Sigmoid(x), 65536.0) -> single Sigmoid(x)
                if right == 12 and ra == 13 and rb == 14 and len(cb) == 1 and op.idrc_cfg is not None:
                    lut_info = match_idrc_lut(op.idrc_cfg)
                    if lut_info["kind"] == "sigmoid" and abs(cb[0] - lut_info["out_scale"]) / lut_info["out_scale"] < 1e-3:
                        rin, cin = wiring[8]
                        xin = eval_right(rin, cin)
                        if xin is None:
                            return None
                        out = self._uid("sigmoid")
                        self.nodes.append(helper.make_node("Sigmoid", [xin], [out]))
                        self.lut_matches.append({"op_pid": op.pid, "fused_into": "Sigmoid", **lut_info})
                        self.stats["lifted_idrc_to_sigmoid"] += 1
                        memo[right] = out
                        return out
                na = eval_right(ra, ca)
                nb = eval_right(rb, cb)
                if na is None or nb is None:
                    return None
                op_name = {6: "Add", 7: "Sub", 11: "Mul", 12: "Div"}[right]
                out = self._uid(f"fma_{op_name.lower()}")
                self.nodes.append(helper.make_node(op_name, [na, nb], [out]))
                res = out
            elif right == 13:
                assert op.idrc_cfg is not None
                lut_info = match_idrc_lut(op.idrc_cfg)
                rin, cin = wiring[8]
                xin = eval_right(rin, cin)
                if xin is None:
                    return None
                if lut_info["kind"] in ("sigmoid", "exp_neg", "tanh", "silu"):
                    res = self._emit_matched_idrc(xin, lut_info, op.pid)
                else:
                    res = self._emit_idrc_lut_fallback(xin, op.idrc_cfg, lut_info, op.pid)
            else:
                return None
            memo[right] = res
            return res

        rout, cout = wiring[0]
        y_name = eval_right(rout, cout)
        if y_name is None:
            return False

        if op.out_mode == 1:
            y_name = self._emit_activation(y_name, 20, 8)
        elif op.out_mode == 3:
            y_name = self._emit_activation(y_name, 23, 16)
        elif op.out_mode != 5:
            return False

        self._register_nchw_prod(op.pid, y_name, spatial_nhwc)
        self.stats["promoted_spatial_fma_nchw"] += 1
        return True

    def _emit_idrc_lut_fallback(
        self,
        xin: str,
        idrc_cfg: Tuple[int, bool, bool, int, bytes, bytes, bytes],
        lut_info: Dict[str, Any],
        op_pid: int,
    ) -> str:
        exp_off, in_sign, out_sign, lut_type, starts_b, steps_b, lut_b = idrc_cfg
        key = (lut_type, in_sign, out_sign, starts_b, steps_b, lut_b)
        lut_name = self._idrc_cache.get(key)
        if lut_name is None:
            starts = np.frombuffer(starts_b, dtype=np.int64)
            steps = np.frombuffer(steps_b, dtype=np.int64)
            lut = np.frombuffer(lut_b, dtype=np.int64)
            x_raw = np.arange(65536, dtype=np.int64)
            x_u16 = (x_raw ^ 0x8000) if (lut_type in (4, 5) and in_sign) else x_raw
            piece = np.searchsorted(starts, x_u16, side="right") - 1
            below_min = piece < 0
            piece = np.clip(piece, 0, 15)
            v = steps[piece] * (x_u16 - starts[piece]) + 0x8000
            if np.any(below_min):
                v = np.where(below_min, 0x8000, v)
            sub = v >> 32
            frac = (v >> 16) & 0xFFFF
            idx = 16 * piece + np.clip(sub, 0, 15)
            y_interp = (lut[idx] * (65536 - frac) + lut[idx + 1] * frac + 0x8000) >> 16
            y_u16 = np.where(sub > 15, lut[16 * piece + 16], y_interp)
            if lut_type in (4, 5):
                if out_sign:
                    y_u16 = y_u16 ^ 0x8000
                mask = 0xFFFF if lut_type == 4 else 0xFF
                tbl = (y_u16 & mask).astype(np.float32)
            elif out_sign:
                tbl = (y_u16 ^ 0x8000).astype(np.uint16).view(np.int16).astype(np.float32)
            else:
                tbl = y_u16.astype(np.uint16).astype(np.float32)
            lut_name = self._add_init_dedup("idrc_lut65536", tbl)
            self._idrc_cache[key] = lut_name
        scale_v = math.ldexp(1.0, exp_off)
        x_sc = xin
        if scale_v != 1.0:
            x_sc = self._uid("idrc_sc")
            self.nodes.append(helper.make_node("Mul", [xin, self._const_f32_scalar(scale_v)], [x_sc]))
        x_rnd = self._uid("idrc_rnd")
        self.nodes.append(helper.make_node("Round", [x_sc], [x_rnd]))
        eff_in_sign = False if lut_type in (4, 5) else in_sign
        if eff_in_sign:
            x_clp = self._uid("idrc_clp")
            self.nodes.append(
                helper.make_node("Clip", [x_rnd, self._const_f32_scalar(-32768.0), self._const_f32_scalar(32767.0)], [x_clp])
            )
            x_u = self._uid("idrc_u16")
            self.nodes.append(helper.make_node("Add", [x_clp, self._const_f32_scalar(32768.0)], [x_u]))
        else:
            x_u = self._uid("idrc_clp")
            self.nodes.append(
                helper.make_node("Clip", [x_rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(65535.0)], [x_u])
            )
        x_idx = self._uid("idrc_idx")
        self.nodes.append(helper.make_node("Cast", [x_u], [x_idx], to=TensorProto.INT32))
        out = self._uid("idrc_lut")
        self.nodes.append(helper.make_node("Gather", [lut_name, x_idx], [out], axis=0))
        self.lut_matches.append({"op_pid": op_pid, "fused_into": "GatherLUT", **lut_info})
        self.stats["emitted_idrc_lut_fallback"] += 1
        return out

    def _emit_matched_idrc(self, xin: str, lut_info: Dict[str, Any], op_pid: int) -> str:
        kind = lut_info["kind"]
        s_out = float(lut_info["out_scale"])
        self.lut_matches.append({"op_pid": op_pid, "fused_into": kind, **lut_info})
        if kind == "sigmoid":
            act = self._uid("sigmoid")
            self.nodes.append(helper.make_node("Sigmoid", [xin], [act]))
            self.stats["lifted_idrc_to_sigmoid"] += 1
        elif kind == "exp_neg":
            neg = self._uid("neg")
            self.nodes.append(helper.make_node("Neg", [xin], [neg]))
            act = self._uid("exp")
            self.nodes.append(helper.make_node("Exp", [neg], [act]))
            self.stats["lifted_idrc_to_exp"] += 1
        elif kind == "tanh":
            act = self._uid("tanh")
            self.nodes.append(helper.make_node("Tanh", [xin], [act]))
        elif kind == "silu":
            sig = self._uid("silu_sig")
            self.nodes.append(helper.make_node("Sigmoid", [xin], [sig]))
            act = self._uid("silu")
            self.nodes.append(helper.make_node("Mul", [xin, sig], [act]))
        else:
            raise ValueError(f"Unexpected matched IDRC kind={kind}")
        if abs(s_out - 1.0) > 1e-6:
            scaled = self._uid("idrc_unsc")
            self.nodes.append(helper.make_node("Mul", [act, self._const_f32_scalar(s_out)], [scaled]))
            return scaled
        return act

    def _emit_ir_fma(self, op: IRFma) -> None:
        if self._try_emit_spatial_fma(op):
            return

        ch_tensors: List[Optional[Tuple[str, int]]] = [None, None, None, None]
        for idx, ch in enumerate(op.ch_inputs):
            if ch is None:
                continue
            cn, co, offs_tup = ch
            n_el = len(cn)
            dm = op.ch_in_modes[idx]
            if n_el > 1 and dm != 0 and np.all(cn == -1) and np.all(co == co[0]) and len(offs_tup) == 0:
                tname = self._const_f32_scalar(_i32_bits_to_f32(int(co[0])))
            else:
                tname = self._assemble_from_ir(cn, co)
                if dm == 2:
                    ge = self._uid("fma_i8_ge")
                    self.nodes.append(helper.make_node("GreaterOrEqual", [tname, self._const_f32_scalar(128.0)], [ge]))
                    sub = self._uid("fma_i8_sub")
                    self.nodes.append(helper.make_node("Sub", [tname, self._const_f32_scalar(256.0)], [sub]))
                    dec = self._uid("fma_i8_dec")
                    self.nodes.append(helper.make_node("Where", [ge, sub, tname], [dec]))
                    tname = dec
                elif dm == 4:
                    ge = self._uid("fma_i16_ge")
                    self.nodes.append(helper.make_node("GreaterOrEqual", [tname, self._const_f32_scalar(32768.0)], [ge]))
                    sub = self._uid("fma_i16_sub")
                    self.nodes.append(helper.make_node("Sub", [tname, self._const_f32_scalar(65536.0)], [sub]))
                    dec = self._uid("fma_i16_dec")
                    self.nodes.append(helper.make_node("Where", [ge, sub, tname], [dec]))
                    tname = dec
                elif dm == 0:
                    sc = self._uid("fma_u4_sc")
                    self.nodes.append(helper.make_node("Mul", [tname, self._const_f32_scalar(1.0 / 16.0)], [sc]))
                    hi = self._uid("fma_u4_hi")
                    self.nodes.append(helper.make_node("Floor", [sc], [hi]))
                    hi16 = self._uid("fma_u4_hi16")
                    self.nodes.append(helper.make_node("Mul", [hi, self._const_f32_scalar(16.0)], [hi16]))
                    lo = self._uid("fma_u4_lo")
                    self.nodes.append(helper.make_node("Sub", [tname, hi16], [lo]))
                    hi2 = self._emit_reshape(hi, [n_el // 2, 2])
                    lo2 = self._emit_reshape(lo, [n_el // 2, 2])
                    odd_mask = self._add_init_dedup("u4_odd", np.array([False, True], dtype=np.bool_))
                    sel = self._uid("fma_u4_sel")
                    self.nodes.append(helper.make_node("Where", [odd_mask, hi2, lo2], [sel]))
                    tname = self._emit_reshape(sel, [n_el])
                if len(offs_tup) > 0:
                    offs_v = np.asarray(offs_tup, dtype=np.float32)
                    off_full = offs_v[(np.arange(n_el) & 7) % len(offs_v)]
                    sub_o = self._uid("fma_in_off")
                    self.nodes.append(helper.make_node("Sub", [tname, self._add_init_dedup("cf32v", off_full)], [sub_o]))
                    tname = sub_o
            ch_tensors[idx] = (tname, n_el)

        stats_res: Optional[Tuple[str, int]] = None
        if op.stats_cfg is not None:
            group_len, times, do_abs, method, scale, pix_rep = op.stats_cfg
            assert ch_tensors[3] is not None
            src_name, src_len = ch_tensors[3]
            n_use = times * group_len
            if n_use < src_len:
                src_name = self._emit_slice_1d(src_name, 0, n_use)
            mat = self._emit_reshape(src_name, [times, group_len])
            if do_abs:
                abs_m = self._uid("stats_abs")
                self.nodes.append(helper.make_node("Abs", [mat], [abs_m]))
                mat = abs_m
            red = self._uid("stats")
            if method == 0:
                self.nodes.append(helper.make_node("ReduceSum", [mat, self._const_i64([1])], [red], keepdims=1))
            elif method == 1:
                self.nodes.append(helper.make_node("ReduceMax", [mat], [red], axes=[1], keepdims=1))
            elif method == 2:
                arg_i64 = self._uid("stats_argmax")
                self.nodes.append(helper.make_node("ArgMax", [mat], [arg_i64], axis=1, keepdims=1))
                self.nodes.append(helper.make_node("Cast", [arg_i64], [red], to=TensorProto.FLOAT))
            elif method == 3:
                self.nodes.append(helper.make_node("ReduceMin", [mat], [red], axes=[1], keepdims=1))
            elif method == 4:
                arg_i64 = self._uid("stats_argmin")
                self.nodes.append(helper.make_node("ArgMin", [mat], [arg_i64], axis=1, keepdims=1))
                self.nodes.append(helper.make_node("Cast", [arg_i64], [red], to=TensorProto.FLOAT))
            else:
                raise NotImplementedError(f"Clean FP32 stats method={method}")
            if method in (0, 1, 3) and scale != 1.0:
                red_sc = self._uid("stats_sc")
                self.nodes.append(helper.make_node("Mul", [red, self._const_f32_scalar(scale)], [red_sc]))
                red = red_sc
            if pix_rep > 1:
                tiled = self._uid("stats_rep")
                self.nodes.append(helper.make_node("Tile", [red, self._const_i64([1, pix_rep])], [tiled]))
                stats_res = (self._emit_reshape(tiled, [times * pix_rep]), times * pix_rep)
            else:
                stats_res = (self._emit_reshape(red, [times]), times)

        wiring = {l: (r, list(c)) for l, r, c in op.wiring}
        memo: Dict[int, Tuple[str, int]] = {}

        def _const_for(vals: List[float], target_len: int) -> Tuple[str, int]:
            if len(vals) == 1:
                return self._const_f32_scalar(vals[0]), target_len
            c = np.asarray(vals, dtype=np.float32)
            return self._add_init_dedup("cf32v", c[np.arange(target_len) % len(c)]), target_len

        def eval_pair(la: int, lb: int) -> Tuple[str, str, int]:
            ra, ca = wiring[la]
            rb, cb = wiring[lb]
            if ra == 14:
                nb, lb_len = eval_right(rb, cb)
                na, _ = _const_for(ca, lb_len)
                return na, nb, lb_len
            if rb == 14:
                na, la_len = eval_right(ra, ca)
                nb, _ = _const_for(cb, la_len)
                return na, nb, la_len
            na, la_len = eval_right(ra, ca)
            nb, lb_len = eval_right(rb, cb)
            n = min(la_len, lb_len)
            if la_len > n:
                na = self._emit_slice_1d(na, 0, n)
            if lb_len > n:
                nb = self._emit_slice_1d(nb, 0, n)
            return na, nb, n

        def eval_right(right: int, const_vals: List[float]) -> Tuple[str, int]:
            if right in memo and right != 14:
                return memo[right]
            if 0 <= right <= 3:
                entry = ch_tensors[right]
                assert entry is not None
                res = entry
            elif right == 4:
                assert stats_res is not None
                res = stats_res
            elif right == 6:
                na, nb, n = eval_pair(2, 3)
                out = self._uid("fma_add")
                self.nodes.append(helper.make_node("Add", [na, nb], [out]))
                res = (out, n)
            elif right == 7:
                na, nb, n = eval_pair(2, 3)
                out = self._uid("fma_sub")
                self.nodes.append(helper.make_node("Sub", [na, nb], [out]))
                res = (out, n)
            elif right == 11:
                na, nb, n = eval_pair(4, 5)
                out = self._uid("fma_mul")
                self.nodes.append(helper.make_node("Mul", [na, nb], [out]))
                res = (out, n)
            elif right == 12:
                # Fold Div(IDRC_Sigmoid(x), 65536.0) -> single Sigmoid(x)
                ra, _ = wiring[6]
                rb, cb = wiring[7]
                if ra == 13 and rb == 14 and len(cb) == 1 and op.idrc_cfg is not None:
                    lut_info = match_idrc_lut(op.idrc_cfg)
                    if lut_info["kind"] == "sigmoid" and abs(cb[0] - lut_info["out_scale"]) / lut_info["out_scale"] < 1e-3:
                        rin, cin = wiring[8]
                        xin, n = eval_right(rin, cin)
                        out = self._uid("sigmoid")
                        self.nodes.append(helper.make_node("Sigmoid", [xin], [out]))
                        self.lut_matches.append({"op_pid": op.pid, "fused_into": "Sigmoid", **lut_info})
                        self.stats["lifted_idrc_to_sigmoid"] += 1
                        memo[right] = (out, n)
                        return out, n
                na, nb, n = eval_pair(6, 7)
                out = self._uid("fma_div")
                self.nodes.append(helper.make_node("Div", [na, nb], [out]))
                res = (out, n)
            elif right == 13:
                assert op.idrc_cfg is not None
                rin, cin = wiring[8]
                xin, n = eval_right(rin, cin)
                lut_info = match_idrc_lut(op.idrc_cfg)
                if lut_info["kind"] in ("sigmoid", "exp_neg", "tanh", "silu"):
                    out = self._emit_matched_idrc(xin, lut_info, op.pid)
                    res = (out, n)
                else:
                    out = self._emit_idrc_lut_fallback(xin, op.idrc_cfg, lut_info, op.pid)
                    res = (out, n)
            else:
                raise NotImplementedError(f"Clean FP32 FMA CrossBar.Right={right}")
            memo[right] = res
            return res

        rout, cout = wiring[0]
        y_name, y_len = eval_right(rout, cout)
        target_len = op.out_len
        if y_len > target_len:
            y_name = self._emit_slice_1d(y_name, 0, target_len)
        elif y_len < target_len:
            pad_c = self._add_init_dedup("fma_pad", np.zeros(target_len - y_len, dtype=np.float32))
            cat_out = self._uid("fma_padcat")
            self.nodes.append(helper.make_node("Concat", [y_name, pad_c], [cat_out], axis=0))
            y_name = cat_out

        if all(
            ch is None or (len(ch[0]) > 1 and np.all(ch[0] == -1) and np.all(ch[1] == ch[1][0]) and len(ch[2]) == 0)
            for ch in op.ch_inputs
        ) and op.stats_cfg is None:
            ex = self._uid("fma_exp")
            self.nodes.append(helper.make_node("Expand", [y_name, self._const_i64([target_len])], [ex]))
            y_name = ex

        if op.out_mode == 1:
            y_name = self._emit_activation(y_name, 20, 8)
        elif op.out_mode == 2:
            clp = self._uid("fma_clip_i8")
            self.nodes.append(
                helper.make_node("Clip", [y_name, self._const_f32_scalar(-128.0), self._const_f32_scalar(127.0)], [clp])
            )
            y_name = clp
        elif op.out_mode == 3:
            y_name = self._emit_activation(y_name, 23, 16)
        elif op.out_mode == 4:
            y_name = self._emit_activation(y_name, 23, 16, oftr_signed=True)
        elif op.out_mode != 5:
            raise NotImplementedError(f"Clean FP32 FMA out_mode={op.out_mode}")

        self._register_flat_prod(op.pid, y_name, target_len, op.out_shape)

    def _emit_ir_pack(self, op: IRPack) -> None:
        # Check if aligned to a 4D NCHW producer -> stay in NCHW
        u = np.unique(op.x_n)
        if len(u) == 1 and int(u[0]) in self._prod_nchw:
            t_nchw, _, nhwc_s = self._prod_nchw[int(u[0])]
            if op.out_len == int(np.prod(nhwc_s)) and np.array_equal(op.x_o, np.arange(op.out_len, dtype=np.int32)):
                out = t_nchw
                if op.pack_mode == 0:
                    out = self._uid("pack_sc")
                    self.nodes.append(helper.make_node("Mul", [t_nchw, self._const_f32_scalar(256.0)], [out]))
                self._register_nchw_prod(op.pid, out, nhwc_s)
                return
        x = self._assemble_from_ir(op.x_n, op.x_o)
        if op.pack_mode == 0:
            out = self._uid("pack_sc")
            self.nodes.append(helper.make_node("Mul", [x, self._const_f32_scalar(256.0)], [out]))
        else:
            out = x
        self._register_flat_prod(op.pid, out, op.out_len, op.out_shape)

    def _emit_ir_unpack(self, op: IRUnpack) -> None:
        x = self._assemble_from_ir(op.x_n, op.x_o)
        if op.unpack_mode == 0:
            # Unbiased continuous approximation of hardware `u16 >> 8 = floor(x / 256)`:
            # `(x - 127.5) / 256` has zero mean bias, clamped to [0, 255]
            sub = self._uid("unpack_sub")
            self.nodes.append(helper.make_node("Sub", [x, self._const_f32_scalar(127.5)], [sub]))
            sc = self._uid("unpack_sc")
            self.nodes.append(helper.make_node("Mul", [sub, self._const_f32_scalar(1.0 / 256.0)], [sc]))
            out = self._emit_activation(sc, 20, 8)
        else:
            out = x
        self._register_flat_prod(op.pid, out, op.out_len, op.out_shape)

    def _emit_ir_area_resize(self, op: IRAreaResize) -> None:
        # Standalone AreaResize (if not fused into IRAvgPool) -> clean NCHW AveragePool
        x_4d = self._assemble_nchw_from_nhwc(op.x_n[None, ...], op.x_o[None, ...])
        pad_h = max(op.kh * ((op.in_h + op.kh - 1) // op.kh), op.out_h * op.kh)
        pad_w = max(op.kw * ((op.in_w + op.kw - 1) // op.kw), op.out_w * op.kw)
        cur = x_4d
        if pad_h != op.in_h or pad_w != op.in_w:
            p = self._uid("ar_pad")
            self.nodes.append(
                helper.make_node("Pad", [cur, self._const_i64([0, 0, 0, 0, 0, 0, pad_h - op.in_h, pad_w - op.in_w]), self._const_f32_scalar(0.0)], [p], mode="constant")
            )
            cur = p
        ap = self._uid("ar_avgpool")
        self.nodes.append(helper.make_node("AveragePool", [cur], [ap], kernel_shape=[op.kh, op.kw], strides=[op.kh, op.kw]))
        if op.out_h != pad_h // op.kh or op.out_w != pad_w // op.kw:
            sl = self._uid("ar_sl")
            self.nodes.append(
                helper.make_node("Slice", [ap, self._const_i64([0, 0]), self._const_i64([op.out_h, op.out_w]), self._const_i64([2, 3])], [sl])
            )
            ap = sl
        self._register_nchw_prod(op.pid, ap, (1, op.out_h, op.out_w, op.ch))

    def _emit_ir_bilinear_resize(self, op: IRBilinearResize) -> None:
        x_4d = self._assemble_nchw_from_nhwc(op.x_n[None, ...], op.x_o[None, ...])
        ac = 0 if op.align_centers else 1
        can_use_resize = (
            op.start_h == 0
            and op.start_w == 0
            and op.in_signed == op.out_signed
            and (op.in_h == op.out_h or op.out_h > ac)
            and (op.in_w == op.out_w or op.out_w > ac)
        )
        if can_use_resize:
            exp_sh = (1 << 32) if op.in_h == op.out_h else (((op.in_h - ac) << 32) // (op.out_h - ac))
            exp_sw = (1 << 32) if op.in_w == op.out_w else (((op.in_w - ac) << 32) // (op.out_w - ac))
            if exp_sh == (2 << 32):
                exp_sh -= 1
            if exp_sw == (2 << 32):
                exp_sw -= 1
            can_use_resize = (op.step_h == exp_sh and op.step_w == exp_sw)
        if can_use_resize:
            ctm = "asymmetric" if op.align_centers else "align_corners"
            out = self._uid("br_resize")
            sizes = self._const_i64([1, op.ch, op.out_h, op.out_w])
            roi = self._add_init_dedup("br_roi", np.empty(0, dtype=np.float32))
            scales = self._add_init_dedup("br_scales", np.empty(0, dtype=np.float32))
            self.nodes.append(
                helper.make_node(
                    "Resize",
                    [x_4d, roi, scales, sizes],
                    [out],
                    mode="linear",
                    coordinate_transformation_mode=ctm,
                )
            )
            self._register_nchw_prod(op.pid, out, (1, op.out_h, op.out_w, op.ch))
            return

        # H/W-striped bilinear resize with sub-pixel start offset: exact separable NCHW FP32 gather/lerp.
        oy = np.arange(op.out_h, dtype=np.uint64)
        py = np.uint64(op.start_h) + oy * np.uint64(op.step_h)
        y0 = np.minimum(py >> np.uint64(32), np.uint64(op.in_h - 1)).astype(np.int64)
        y1 = np.minimum(y0 + 1, op.in_h - 1).astype(np.int64)
        wy1 = ((((py & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)).astype(np.float64) / 65536.0).astype(np.float32)
        wy0 = (1.0 - wy1).astype(np.float32)

        ox = np.arange(op.out_w, dtype=np.uint64)
        px = np.uint64(op.start_w) + ox * np.uint64(op.step_w)
        x0 = np.minimum(px >> np.uint64(32), np.uint64(op.in_w - 1)).astype(np.int64)
        x1 = np.minimum(x0 + 1, op.in_w - 1).astype(np.int64)
        wx1 = ((((px & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)).astype(np.float64) / 65536.0).astype(np.float32)
        wx0 = (1.0 - wx1).astype(np.float32)

        g_y0 = self._uid("br_gy0")
        g_y1 = self._uid("br_gy1")
        self.nodes.append(helper.make_node("Gather", [x_4d, self._const_i64(y0.tolist())], [g_y0], axis=2))
        self.nodes.append(helper.make_node("Gather", [x_4d, self._const_i64(y1.tolist())], [g_y1], axis=2))
        m_y0 = self._uid("br_my0")
        m_y1 = self._uid("br_my1")
        self.nodes.append(helper.make_node("Mul", [g_y0, self._add_init_dedup("br_wy0_f", wy0.reshape(1, 1, op.out_h, 1))], [m_y0]))
        self.nodes.append(helper.make_node("Mul", [g_y1, self._add_init_dedup("br_wy1_f", wy1.reshape(1, 1, op.out_h, 1))], [m_y1]))
        v = self._uid("br_v")
        self.nodes.append(helper.make_node("Add", [m_y0, m_y1], [v]))

        g_x0 = self._uid("br_gx0")
        g_x1 = self._uid("br_gx1")
        self.nodes.append(helper.make_node("Gather", [v, self._const_i64(x0.tolist())], [g_x0], axis=3))
        self.nodes.append(helper.make_node("Gather", [v, self._const_i64(x1.tolist())], [g_x1], axis=3))
        m_x0 = self._uid("br_mx0")
        m_x1 = self._uid("br_mx1")
        self.nodes.append(helper.make_node("Mul", [g_x0, self._add_init_dedup("br_wx0_f", wx0.reshape(1, 1, 1, op.out_w))], [m_x0]))
        self.nodes.append(helper.make_node("Mul", [g_x1, self._add_init_dedup("br_wx1_f", wx1.reshape(1, 1, 1, op.out_w))], [m_x1]))
        out = self._uid("br_out")
        self.nodes.append(helper.make_node("Add", [m_x0, m_x1], [out]))
        self._register_nchw_prod(op.pid, out, (1, op.out_h, op.out_w, op.ch))

    def _emit_ir_affine(self, op: IRAffine) -> None:
        n_e = op.out_len
        x = self._assemble_from_ir(op.x_n, op.x_o)
        k_arr = (np.asarray(op.k_q8, dtype=np.float64) / 256.0).astype(np.float32)
        b_arr = (np.asarray(op.b_q8, dtype=np.float64) / 256.0).astype(np.float32)
        th_arr = np.asarray(op.th, dtype=np.float32)
        if n_e % 4 == 0:
            x_in = self._emit_reshape(x, [n_e // 4, 4])
            k_n = self._add_init_dedup("aff_k4", k_arr)
            b_n = self._add_init_dedup("aff_b4", b_arr)
            th_n = self._add_init_dedup("aff_th4", th_arr)
        else:
            idx = np.arange(n_e) & 3
            x_in = x
            k_n = self._add_init_dedup("aff_k", k_arr[idx])
            b_n = self._add_init_dedup("aff_b", b_arr[idx])
            th_n = self._add_init_dedup("aff_th", th_arr[idx])
        m = self._uid("aff_mul")
        self.nodes.append(helper.make_node("Mul", [x_in, k_n], [m]))
        a = self._uid("aff_add")
        self.nodes.append(helper.make_node("Add", [m, b_n], [a]))
        cl = self._uid("aff_min")
        self.nodes.append(helper.make_node("Min", [a, th_n], [cl]))
        out = self._uid("aff_relu")
        self.nodes.append(helper.make_node("Relu", [cl], [out]))
        if n_e % 4 == 0:
            out = self._emit_reshape(out, [n_e])
        self._register_flat_prod(op.pid, out, n_e, op.out_shape)

    # Graph Cleanup & Compilation Entrypoint

    def _cleanup_onnx_graph(self) -> None:
        """Eliminate redundant Reshapes, canceling Transposes, and dead nodes/initializers."""
        # 1. Collapse Reshape(Reshape(x, s1), s2) -> Reshape(x, s2)
        prod_node: Dict[str, onnx.NodeProto] = {}
        for n in self.nodes:
            for o in n.output:
                prod_node[o] = n

        for n in self.nodes:
            if n.op_type == "Reshape":
                cur_in = n.input[0]
                while cur_in in prod_node and prod_node[cur_in].op_type == "Reshape":
                    cur_in = prod_node[cur_in].input[0]
                n.input[0] = cur_in

        # 2. Eliminate canceling consecutive Transpose pairs: Transpose(Transpose(x, p1), p2) where p2 o p1 == id
        replace_map: Dict[str, str] = {}
        for n in self.nodes:
            if n.op_type == "Transpose" and n.input[0] in prod_node:
                prev = prod_node[n.input[0]]
                if prev.op_type == "Transpose":
                    p1 = list(prev.attribute[0].ints)
                    p2 = list(n.attribute[0].ints)
                    if len(p1) == len(p2) and [p1[i] for i in p2] == list(range(len(p1))):
                        replace_map[n.output[0]] = prev.input[0]
        if replace_map:
            out_names = {o.name for o in self.graph_outputs}
            for n in self.nodes:
                for i, inp in enumerate(n.input):
                    while inp in replace_map:
                        inp = replace_map[inp]
                    n.input[i] = inp
            # Restore if a graph output was mapped (insert Identity if needed)
            for o in self.graph_outputs:
                if o.name in replace_map:
                    del replace_map[o.name]

        # 3. Dead node & dead initializer pruning from graph_outputs
        out_names = {o.name for o in self.graph_outputs}
        live_tensors: Set[str] = set(out_names)
        live_idx: Set[int] = set()
        for i in range(len(self.nodes) - 1, -1, -1):
            n = self.nodes[i]
            if any(o in live_tensors for o in n.output):
                live_idx.add(i)
                for inp in n.input:
                    if inp:
                        live_tensors.add(inp)
        self.nodes = [self.nodes[i] for i in range(len(self.nodes)) if i in live_idx]
        self.initializers = [init for init in self.initializers if init.name in live_tensors]

    def compile(self) -> onnx.ModelProto:
        # Stage 1: Trace command stream and merge hardware tiles into IR.
        base = AX620AMergedOnnxCompiler(self.neu, meta=self.meta, wbt_index=self.wbt_index)
        base._trace_to_ir()
        base._run_merge_fixed_point()
        self.ops = base.ops
        self.outputs = base.outputs
        self.stats.update(base.stats)

        # Stage 2: Clean FP32 Architectural Lifting Passes
        self._pass_unflatten_1x1_convs()
        self._pass_fuse_softmax()
        self._pass_fuse_avgpool()
        self._pass_lift_sparse_1x1_add()

        for op in self.ops.values():
            self.stats[f"clean_ir_{op.op_type}"] += 1

        # Stage 3: Native NCHW Topological ONNX Emission
        order = self._topological_order()
        input_pids = [pid for pid in sorted(self.ops) if isinstance(self.ops[pid], IRInput)]
        for pid in input_pids:
            self._emit_ir_input(self.ops[pid])  # type: ignore[arg-type]

        for pid in order:
            op = self.ops[pid]
            if isinstance(op, IRInput):
                continue
            elif isinstance(op, IRYuvCcm):
                self._emit_ir_yuv_ccm(op)
            elif isinstance(op, IRConv):
                self._emit_ir_conv(op)
            elif isinstance(op, IRElemAdd):
                self._emit_ir_elem_add(op)
            elif isinstance(op, IRMaxPool):
                self._emit_ir_maxpool(op)
            elif isinstance(op, IRAvgPool):
                self._emit_ir_avgpool(op)
            elif isinstance(op, IRSoftmax):
                self._emit_ir_softmax(op)
            elif isinstance(op, IRFma):
                self._emit_ir_fma(op)
            elif isinstance(op, IRPack):
                self._emit_ir_pack(op)
            elif isinstance(op, IRUnpack):
                self._emit_ir_unpack(op)
            elif isinstance(op, IRAreaResize):
                self._emit_ir_area_resize(op)
            elif isinstance(op, IRBilinearResize):
                self._emit_ir_bilinear_resize(op)
            elif isinstance(op, IRAffine):
                self._emit_ir_affine(op)
            else:
                raise NotImplementedError(f"Unhandled IR op type: {op.op_type}")

        # Emit graph outputs preserving.joint output names, shapes, and dtypes.
        for out in self.outputs:
            # For 4D NHWC outputs (N, H, W, C) with C > 1 and H*W > 1, assemble in NCHW
            # and apply a single Transpose(0, 2, 3, 1) at the graph exit.
            if len(out.shape) == 4 and out.shape[3] > 1 and out.shape[1] * out.shape[2] > 1:
                # Check if all referenced producers are NCHW spatial producers
                u_o = np.unique(out.nids)
                if all(int(p) < 0 or int(p) in self._prod_nchw for p in u_o):
                    cur_nchw = self._assemble_nchw_from_nhwc(out.nids, out.offs)
                    cur = self._uid("out_nhwc")
                    self.nodes.append(helper.make_node("Transpose", [cur_nchw], [cur], perm=[0, 2, 3, 1]))
                else:
                    cur = self._assemble_from_ir(out.nids, out.offs)
            else:
                cur = self._assemble_from_ir(out.nids, out.offs)

            if out.is_u8:
                # Clamp to [0, 255] before uint8 cast for clean output boundary
                if self.variant == "relu":
                    c_u8 = self._uid("out_clp")
                    self.nodes.append(
                        helper.make_node("Clip", [cur, self._const_f32_scalar(0.0), self._const_f32_scalar(255.0)], [c_u8])
                    )
                    cur = c_u8
                self.nodes.append(helper.make_node("Cast", [cur], [out.gname], to=TensorProto.UINT8))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.UINT8, out.shape))
            elif out.out_bpe == 2:
                self.nodes.append(helper.make_node("Cast", [cur], [out.gname], to=TensorProto.UINT16))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.UINT16, out.shape))
            else:
                # Avoid extra Identity node if `cur` is produced by a single-output internal node
                self.nodes.append(helper.make_node("Identity", [cur], [out.gname]))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.FLOAT, out.shape))

        # Stage 4: Cleanup + static shape inference + onnx.checker validation
        self._cleanup_onnx_graph()

        graph = helper.make_graph(
            self.nodes,
            name=f"{self.neu.joint_path.stem}_clean_fp32_{self.variant}",
            inputs=self.graph_inputs,
            outputs=self.graph_outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        if self.run_shape_inference:
            try:
                model = shape_inference.infer_shapes(model)
            except Exception:
                pass
        onnx.checker.check_model(model)
        return model


# Public Export API & CLI

def export_joint_to_onnx_clean_fp32(
    joint_path: str | Path,
    out_onnx_path: str | Path,
    wbt_index: int = 0,
    meta: Optional[ModelMeta] = None,
    variant: str = "clip",
    lift_sparse_add: bool = True,
) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
    """Export an AX620A `.joint` model to a clean standard FP32 NCHW ONNX opset-17 file."""
    neu = parse_joint_neu(joint_path)
    compiler = AX620ACleanFp32OnnxCompiler(
        neu,
        meta=meta,
        wbt_index=wbt_index,
        variant=variant,
        lift_sparse_add=lift_sparse_add,
    )
    model = compiler.compile()
    out_p = Path(out_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_p))
    info = {
        "stats": dict(compiler.stats),
        "lut_matches": compiler.lut_matches,
        "op_counts": dict(collections.Counter(n.op_type for n in model.graph.node)),
        "total_nodes": len(model.graph.node),
        "file_mb": round(out_p.stat().st_size / (1024 * 1024), 4),
    }
    return model, info


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export a Pulsar v1 .joint model to a clean standard FP32 NCHW ONNX graph."
    )
    ap.add_argument("joint", type=Path, help="Path to input .joint (or .neu) file")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .onnx file path")
    ap.add_argument("--wbt-index", type=int, default=0, help="Weight bank index (default: 0)")
    ap.add_argument("--variant", choices=["clip", "relu"], default="clip", help="Activation variant")
    ap.add_argument("--no-lift-add", action="store_true", help="Keep sparse 1x1 Convs instead of lifting to Mul+Add")
    args = ap.parse_args()

    t0 = time.perf_counter()
    _, info = export_joint_to_onnx_clean_fp32(
        args.joint,
        args.output,
        wbt_index=args.wbt_index,
        variant=args.variant,
        lift_sparse_add=not args.no_lift_add,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    oc = info["op_counts"]
    print(
        f"[{args.joint.stem}] {info['total_nodes']} nodes | Conv={oc.get('Conv',0)} "
        f"Clip={oc.get('Clip',0)} Relu={oc.get('Relu',0)} MP={oc.get('MaxPool',0)} "
        f"SM={oc.get('Softmax',0)} Sig={oc.get('Sigmoid',0)} | {info['file_mb']:.2f} MB | {dt_ms:.0f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()

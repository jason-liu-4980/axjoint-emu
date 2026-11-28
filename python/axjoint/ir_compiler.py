# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Tile-merging IR and bit-exact integer ONNX compiler for Gen-1 Pulsar models.

Compiles AX620A/AX720 `.joint` NPU instruction streams (`part_0.neu` + `topo.bin`)
into ONNX Opset-17 (`ConvInteger`) graphs with 0-byte output parity against
`AX620ANativeSession`.

Pipeline:
1. Provenance trace -> IR graph:
   Walks `PulsarModel.cmds.cmds` once, evaluating static parameter loads (including
   FMA LUT decompression) and recording each compute op (`conv`, `maxpool`,
   `yuv_ccm`, `fma`, `pack`, `unpack`, `area_resize`, `affine`) with per-element
   provenance tags `(nids, offs)` where `nid >= 0` references `(producer_id, elem_idx)`
   and `nid == -1` stores IEEE-754 float32 literal bit patterns.
   - Exhaustively checks identity / channel-select Convs over `x in [0..255]`,
     forwarding tags directly for pure copies and lowering identity-conv +
     post-clamp MaxPool to `IRMaxPool`.
   - Forwards tags through no-op `Cast(uint8 -> float32)` FMAs.
   - Lowers diagonal Conv weights (`w_c[o, i] == 0` for `o != i`) to `group = C`
     depthwise `ConvInteger`.
2. Fixed-point IR tile merging (with DAG acyclicity checks):
   - `YUV_CCM` strip merging
   - `FMA` pointwise and `Stats` reduction merging
   - `Pack` / `Unpack` / `Affine` / `AreaResize` tile merging
   - `Conv` and `MaxPool` H-strip merge (`continue_mode` streaming strips,
     DDR-stitched halo tiles, and `ov == 0` row-contiguous chains)
   - `Conv` and `MaxPool` W-tile merge
   - `Conv` and `MaxPool` OC-split merge
   - `Conv` and `MaxPool` group / depthwise channel-concat merge
   - `Conv` and `MaxPool` batch-N merge and residual `FC33` H-merge
3. Structured N-D provenance assembly:
   Lowers provenance arrays to `Pad`, multi-axis `Concat`, N-D affine `Reshape` +
   strided `Slice` + `Transpose` + `Expand`, with `Gather` fallback for irregular
   index patterns.
4. Initializer deduplication (by content hash), dead-node pruning, and
   `onnx.checker.check_model` validation.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import math
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # Allow IR -> .axir compilation with NumPy only
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]
    helper = None  # type: ignore[assignment]
    numpy_helper = None  # type: ignore[assignment]

from .joint import JointNeuData, ModelMeta, parse_joint_neu, unpack_wbt_weights
from .ref_runner import (
    AX620ANativeSession,
    _BUILTIN_EXP_DRC,
    _bilinear_resize_params,
    _dma_read_detail,
    _dma_write_detail,
    _ftz32,
    _lower_resize_subip,
    _resize_cycle_widths,
    _get_addrs,
    _subip_fma,
)


def _require_onnx() -> None:
    if onnx is None:
        raise ImportError(
            "ONNX export requires the `onnx` package (install with `pip install 'axjoint-emu[onnx]'`)."
        )


# Byte-level provenance DMA helpers

def _tag_read_detail(
    nid_buf: np.ndarray,
    off_buf: np.ndarray,
    detail: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read `(node_id, elem_idx_or_byte)` int32 arrays matching `_dma_read_detail` byte-for-byte."""
    addrs = _get_addrs(detail)
    sub = int(detail.subsize)
    if not addrs or sub == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    steps = [int(x) for x in detail.step]
    times = [int(x) for x in detail.times]

    if len(addrs) > 1:
        addrsizes = [int(x) for x in detail.addrsize]
        nid_src = np.concatenate([nid_buf[a : a + sz] for a, sz in zip(addrs, addrsizes)])
        off_src = np.concatenate([off_buf[a : a + sz] for a, sz in zip(addrs, addrsizes)])
        base = 0
    else:
        nid_src = nid_buf
        off_src = off_buf
        base = addrs[0]

    ndim = len(times)
    if ndim == 0:
        return nid_src[base : base + sub].copy(), off_src[base : base + sub].copy()

    if ndim == 1:
        st0, t0 = steps[0], times[0]
        if st0 == sub:
            nbytes = t0 * sub
            return nid_src[base : base + nbytes].copy(), off_src[base : base + nbytes].copy()
        offs = base + np.arange(t0, dtype=np.int64)[:, None] * st0 + np.arange(sub, dtype=np.int64)[None, :]
        return nid_src[offs].reshape(-1), off_src[offs].reshape(-1)

    grid = np.array([base], dtype=np.int64)
    for d in range(ndim - 1, -1, -1):
        grid = (grid[:, None] + np.arange(times[d], dtype=np.int64)[None, :] * steps[d]).reshape(-1)
    offs = grid[:, None] + np.arange(sub, dtype=np.int64)[None, :]
    return nid_src[offs].reshape(-1), off_src[offs].reshape(-1)


def _tag_write_detail(
    nid_buf: np.ndarray,
    off_buf: np.ndarray,
    detail: Any,
    nids: np.ndarray,
    offs_val: np.ndarray,
) -> None:
    """Write `(node_id, elem_idx_or_byte)` int32 arrays matching `_dma_write_detail` byte-for-byte."""
    addrs = _get_addrs(detail)
    sub = int(detail.subsize)
    if not addrs or sub == 0:
        return
    assert len(addrs) == 1
    base = addrs[0]
    steps = [int(x) for x in detail.step]
    times = [int(x) for x in detail.times]
    ndim = len(times)
    if ndim == 0:
        nid_buf[base : base + sub] = nids[:sub]
        off_buf[base : base + sub] = offs_val[:sub]
        return
    if ndim == 1:
        st0, t0 = steps[0], times[0]
        nbytes = t0 * sub
        if st0 == sub:
            nid_buf[base : base + nbytes] = nids[:nbytes]
            off_buf[base : base + nbytes] = offs_val[:nbytes]
            return
        idx = base + np.arange(t0, dtype=np.int64)[:, None] * st0 + np.arange(sub, dtype=np.int64)[None, :]
        nid_buf[idx] = nids[:nbytes].reshape(t0, sub)
        off_buf[idx] = offs_val[:nbytes].reshape(t0, sub)
        return

    grid = np.array([base], dtype=np.int64)
    for d in range(ndim - 1, -1, -1):
        grid = (grid[:, None] + np.arange(times[d], dtype=np.int64)[None, :] * steps[d]).reshape(-1)
    idx = grid[:, None] + np.arange(sub, dtype=np.int64)[None, :]
    nbytes = idx.size
    nid_buf[idx] = nids[:nbytes].reshape(-1, sub)
    off_buf[idx] = offs_val[:nbytes].reshape(-1, sub)


def _stamp_elem_tags(node_id: int, n_elems: int, bpe: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create byte-level `(node_id, elem_idx)` arrays for a flat tensor of `n_elems` elements (`bpe` bytes each)."""
    nids = np.full(n_elems * bpe, node_id, dtype=np.int32)
    offs = np.repeat(np.arange(n_elems, dtype=np.int32), bpe)
    return nids, offs


def _bytes_to_elem_tags(
    raw_nids: np.ndarray,
    raw_offs: np.ndarray,
    elem_dtype: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert byte-level provenance `(raw_nids, raw_offs)` to canonical element-level `(nids, offs)`.

    In canonical element-level representation:
      - `nid >= 0`: element `off` of producer `nid` (whose ONNX tensor is float32)
      - `nid == -1`: literal float32 constant whose IEEE-754 uint32/int32 bit pattern is `off`
    """
    dt = np.dtype(elem_dtype)
    bpe = dt.itemsize
    n = len(raw_nids) // bpe
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if bpe == 1:
        nids = raw_nids[:n].copy()
        offs = raw_offs[:n].copy()
        const_mask = nids == -1
        if np.any(const_mask):
            c_f32 = offs[const_mask].astype(np.uint8).view(dt).astype(np.float32)
            offs[const_mask] = c_f32.view(np.int32)
        return nids, offs

    n_mat = raw_nids[: n * bpe].reshape(n, bpe)
    o_mat = raw_offs[: n * bpe].reshape(n, bpe)
    nids = n_mat[:, 0].copy()
    offs = o_mat[:, 0].copy()
    const_mask = nids == -1
    if np.any(const_mask):
        c_bytes = np.ascontiguousarray(o_mat[const_mask].astype(np.uint8))
        c_f32 = c_bytes.view(dt).reshape(-1).astype(np.float32)
        offs[const_mask] = c_f32.view(np.int32)
    return nids, offs


def _f32_to_i32_bits(val: float) -> int:
    return int(np.asarray([val], dtype=np.float32).view(np.int32)[0])


def _i32_bits_to_f32(bits: int) -> float:
    return float(np.asarray([bits], dtype=np.int32).view(np.float32)[0])


# Logical IR Nodes

@dataclass
class IROp:
    """Base mutable IR operation node."""
    pid: int
    op_type: str
    out_shape: Tuple[int, ...]
    out_bpe: int

    @property
    def out_len(self) -> int:
        res = 1
        for d in self.out_shape:
            res *= d
        return res

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return []

    def src_pids(self) -> Set[int]:
        s: Set[int] = set()
        for nids, _ in self.input_tag_pairs():
            if nids.size == 0:
                continue
            u = np.unique(nids)
            for v in u:
                vi = int(v)
                if vi >= 0:
                    s.add(vi)
        return s


@dataclass
class IRInput(IROp):
    gname: str = ""
    neu_name: str = ""
    is_f32: bool = False


@dataclass
class IRConv(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, C)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, C)
    w_c: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8))   # (out_ch, C//group, kh, kw)
    scale: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    bias: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    w_hash: bytes = b""
    group: int = 1
    sh: int = 1
    sw: int = 1
    pt: int = 0
    pb: int = 0
    pl: int = 0
    pr: int = 0
    pv_raw: int = 0
    if_bit: int = 8
    pm: int = 20
    out_bit: int = 8
    lp: int = 1
    pp: int = 1
    is_1x1: bool = False
    is_fc33: bool = False
    pre_pool_oh: int = 1
    pre_pool_ow: int = 1
    oftr_signed: bool = False
    ftr_offset0: bool = False

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]

    def recompute_w_hash(self) -> None:
        h = hashlib.blake2b(digest_size=16)
        h.update(struct.pack("<6i", *self.w_c.shape, self.group, self.if_bit))
        h.update(self.w_c.tobytes())
        h.update(self.scale.tobytes())
        h.update(self.bias.tobytes())
        self.w_hash = h.digest()


@dataclass
class IRMaxPool(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, C)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (N, H, W, C)
    lp: int = 2
    pp: int = 2

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRYuvCcm(IROp):
    y_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))   # (H, W)
    y_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))   # (H, W)
    uv_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (H//2, W)
    uv_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (H//2, W)
    fmt_42x: int = 0
    M: np.ndarray = field(default_factory=lambda: np.zeros((4, 3), dtype=np.float32))
    O: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    shift: int = 12
    bit: int = 8

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.y_n, self.y_o), (self.uv_n, self.uv_o)]


@dataclass
class IRFma(IROp):
    # Active channels (0..3): None or (nids_1d, offs_1d, offsets_tuple)
    ch_inputs: List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]]] = field(
        default_factory=lambda: [None, None, None, None]
    )
    ch_in_modes: Tuple[int, int, int, int] = (-1, -1, -1, -1)
    wiring: Tuple[Tuple[int, int, Tuple[float, ...]], ...] = ()
    # Optional stats config: (group_len, times, do_abs, method, scale, pix_rep)
    stats_cfg: Optional[Tuple[int, int, int, int, float, int]] = None
    # Optional IDRC config: (exp_offset, in_sign, out_sign, lut_type, starts_bytes, steps_bytes, lut_bytes)
    idrc_cfg: Optional[Tuple[int, bool, bool, int, bytes, bytes, bytes]] = None
    out_mode: int = 5
    ftz: bool = False
    mergeable: bool = True
    period: int = 1  # LCM of periodic const/offset lengths for pointwise merge

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        res: List[Tuple[np.ndarray, np.ndarray]] = []
        for ch in self.ch_inputs:
            if ch is not None:
                res.append((ch[0], ch[1]))
        return res


@dataclass
class IRPack(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    pack_mode: int = 0

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRUnpack(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    unpack_mode: int = 0

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRAreaResize(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (in_h, in_w, ch)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (in_h, in_w, ch)
    in_h: int = 1
    in_w: int = 1
    out_h: int = 1
    out_w: int = 1
    ch: int = 1
    kw: int = 1
    kh: int = 1
    in_signed: bool = False
    out_signed: bool = False

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRBilinearResize(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (in_h, in_w, ch)
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))  # (in_h, in_w, ch)
    in_h: int = 1
    in_w: int = 1
    out_h: int = 1
    out_w: int = 1
    ch: int = 1
    start_h: int = 0
    step_h: int = 0
    start_w: int = 0
    step_w: int = 0
    in_signed: bool = False
    out_signed: bool = False
    align_centers: bool = False

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IRAffine(IROp):
    x_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    x_o: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    k_q8: Tuple[int, int, int, int] = (1, 1, 1, 1)
    b_q8: Tuple[int, int, int, int] = (0, 0, 0, 0)
    th: Tuple[int, int, int, int] = (65535, 65535, 65535, 65535)
    signed: bool = False

    def input_tag_pairs(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.x_n, self.x_o)]


@dataclass
class IROutputSpec:
    gname: str
    neu_name: str
    shape: List[int]
    is_u8: bool
    nids: np.ndarray  # shape = tuple(shape)
    offs: np.ndarray  # shape = tuple(shape)
    out_bpe: int = 4


# Merged-IR and integer ONNX compiler

class AX620AMergedOnnxCompiler:
    """Tile-merged IR and bit-exact ONNX opset-17 compiler for AX620A `.joint` models."""

    def __init__(
        self,
        neu: JointNeuData,
        meta: Optional[ModelMeta] = None,
        wbt_index: int = 0,
    ) -> None:
        self.neu = neu
        self.meta = meta if meta is not None else neu.meta
        self.wbt_index = wbt_index

        # Static param execution buffers
        self.ddr_param = bytearray(neu.ddr_size)
        self.ocm_param = bytearray(neu.ocm_size)
        if neu.param_addrs:
            p0, p1 = neu.param_addrs[0]
            self.ddr_param[p0:p1] = neu.wbt_blobs[wbt_index]
        self._fetched: Optional[Tuple[bytes, int, int, int, int]] = None
        self._unpack_cache: Dict[Tuple[bytes, int, int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Byte-level provenance buffers
        self.ddr_nid = np.full(neu.ddr_size, -1, dtype=np.int32)
        self.ddr_off = np.zeros(neu.ddr_size, dtype=np.int32)
        if neu.param_addrs:
            p0, p1 = neu.param_addrs[0]
            self.ddr_off[p0:p1] = np.frombuffer(neu.wbt_blobs[wbt_index], dtype=np.uint8).astype(np.int32)
        self.ocm_nid = np.full(neu.ocm_size, -1, dtype=np.int32)
        self.ocm_off = np.zeros(neu.ocm_size, dtype=np.int32)
        self._continue_tags: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # IR Graph
        self.ops: Dict[int, IROp] = {}
        self.next_pid: int = 0
        self.outputs: List[IROutputSpec] = []

        # Merge statistics (for inspection / reporting)
        self.stats: Dict[str, int] = collections.Counter()

        # ONNX emitter state
        self.nodes: List[Any] = []
        self.initializers: List[Any] = []
        self.graph_inputs: List[Any] = []
        self.graph_outputs: List[Any] = []
        self._op_seq: int = 0
        self._init_dedup: Dict[Tuple[int, Tuple[int, ...], bytes], str] = {}
        self._idrc_cache: Dict[Tuple[Any, ...], str] = {}
        # Emitted producer lookup: pid -> (flat_f32_name, total_len, native_shape)
        self._emitted_flat: Dict[int, Tuple[str, int, Tuple[int, ...]]] = {}
        # Cache reshaped views of producers: (pid, target_shape) -> tensor_name
        self._reshaped_cache: Dict[Tuple[int, Tuple[int, ...]], str] = {}

    # Phase 1: Command Stream Trace -> Logical IR Graph

    def _alloc_pid(self) -> int:
        pid = self.next_pid
        self.next_pid += 1
        return pid

    def _unpack_wbt_cached(
        self, raw_w: bytes, ic: int, oc: int, w_bit: int, if_bit: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (hashlib.blake2b(raw_w, digest_size=16).digest(), ic, oc, w_bit, if_bit)
        cached = self._unpack_cache.get(key)
        if cached is not None:
            return cached
        res = unpack_wbt_weights(raw_w, ic, oc, w_bit, if_bit)
        self._unpack_cache[key] = res
        return res

    def _record_yuv_ccm(
        self,
        y_nids: np.ndarray,
        y_offs: np.ndarray,
        uv_nids: np.ndarray,
        uv_offs: np.ndarray,
        yuv_cfg: Any,
        ccm_cfg: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = int(yuv_cfg.yuv_format_in_h)
        w = int(yuv_cfg.yuv_format_in_w)
        fmt_42x = int(yuv_cfg.yuv_format_42x)
        assert int(yuv_cfg.yuv_format_bit) == 8 and int(ccm_cfg.ccm_bit) == 8

        y_stride = len(y_nids) // h
        yn = y_nids[: h * y_stride].reshape(h, y_stride)[:, :w].reshape(-1)
        yo = y_offs[: h * y_stride].reshape(h, y_stride)[:, :w].reshape(-1)
        yn_e, yo_e = _bytes_to_elem_tags(yn, yo, np.uint8)

        uv_h = h // 2
        uv_stride = len(uv_nids) // uv_h
        uvn = uv_nids[: uv_h * uv_stride].reshape(uv_h, uv_stride)[:, :w].reshape(-1)
        uvo = uv_offs[: uv_h * uv_stride].reshape(uv_h, uv_stride)[:, :w].reshape(-1)
        uvn_e, uvo_e = _bytes_to_elem_tags(uvn, uvo, np.uint8)

        mat_vals = list(ccm_cfg.ccm_mat33.immediate_values)
        off_vals = list(ccm_cfg.ccm_offset.immediate_values)
        M = np.zeros((4, 3), dtype=np.float32)
        if len(mat_vals) == 9:
            for r in range(3):
                for c in range(3):
                    M[r, c] = float(int(mat_vals[3 * r + c] * 4096.0))
        elif len(mat_vals) == 16:
            for r in range(4):
                for c in range(3):
                    M[r, c] = float(int(mat_vals[4 * r + c] * 4096.0))
        O = np.zeros(4, dtype=np.float32)
        for i in range(min(4, len(off_vals))):
            O[i] = float(int(off_vals[i] * 4096.0))

        pid = self._alloc_pid()
        op = IRYuvCcm(
            pid=pid,
            op_type="yuv_ccm",
            out_shape=(h, w, 4),
            out_bpe=1,
            y_n=yn_e.reshape(h, w),
            y_o=yo_e.reshape(h, w),
            uv_n=uvn_e.reshape(uv_h, w),
            uv_o=uvo_e.reshape(uv_h, w),
            fmt_42x=fmt_42x,
            M=M,
            O=O,
        )
        self.ops[pid] = op
        self.stats["init_yuv_ccm"] += 1
        return _stamp_elem_tags(pid, h * w * 4, 1)

    def _tag_padding(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        fbit = int(cfg.padding_fbit)
        ch = int(cfg.padding_ch)
        pl, pr = int(cfg.padding_left), int(cfg.padding_right)
        pt, pb = int(cfg.padding_top), int(cfg.padding_bottom)
        src_w, src_h = int(cfg.src_feat_width), int(cfg.src_feat_height)
        pad_val = int(cfg.padding_value)

        left_b = (fbit * ch * pl) // 8
        right_b = (fbit * ch * pr) // 8
        data_b = (fbit * ch * src_w) // 8
        out_row_b = left_b + data_b + right_b
        out_h = pt + src_h + pb

        out_n = np.full((out_h, out_row_b), -1, dtype=np.int32)
        bpe = max(1, fbit // 8)
        if bpe == 1:
            out_o = np.full((out_h, out_row_b), pad_val & 0xFF, dtype=np.int32)
        elif bpe == 2:
            pat = np.array([pad_val & 0xFF, (pad_val >> 8) & 0xFF], dtype=np.int32)
            out_o = np.broadcast_to(np.tile(pat, out_row_b // 2), (out_h, out_row_b)).copy()
        elif bpe == 4:
            pat = np.frombuffer(struct.pack("<I", pad_val & 0xFFFFFFFF), dtype=np.uint8).astype(np.int32)
            out_o = np.broadcast_to(np.tile(pat, out_row_b // 4), (out_h, out_row_b)).copy()
        else:
            out_o = np.full((out_h, out_row_b), pad_val & 0xFF, dtype=np.int32)
        if data_b > 0 and src_h > 0:
            out_n[pt : pt + src_h, left_b : left_b + data_b] = nids[: src_h * data_b].reshape(src_h, data_b)
            out_o[pt : pt + src_h, left_b : left_b + data_b] = offs[: src_h * data_b].reshape(src_h, data_b)
        return out_n.reshape(-1), out_o.reshape(-1)

    def _tag_byte_crop(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        line_num = max(1, int(cfg.line_num))
        in_v = int(cfg.input_valid_bytes)
        out_v = int(cfg.output_valid_bytes)
        if line_num == 1:
            return nids[:out_v].copy(), offs[:out_v].copy()
        in_aligned = ((in_v + 15) // 16) * 16
        in_stride = in_aligned if len(nids) >= line_num * in_aligned else in_v
        rn = nids[: line_num * in_stride].reshape(line_num, in_stride)[:, :out_v].reshape(-1).copy()
        ro = offs[: line_num * in_stride].reshape(line_num, in_stride)[:, :out_v].reshape(-1).copy()
        return rn, ro

    def _tag_bgr_pack(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        bit = int(cfg.bgr_pack_bit) or 8
        if bit not in (8, 16):
            raise NotImplementedError(f"Unsupported bgr_pack bit={bit}")
        elem_b = bit // 8
        in_pix_b = 3 * elem_b
        out_pix_b = 4 * elem_b
        n_pix = len(nids) // in_pix_b
        out_n = np.full((n_pix, out_pix_b), -1, dtype=np.int32)
        out_o = np.zeros((n_pix, out_pix_b), dtype=np.int32)
        out_n[:, :in_pix_b] = nids[: n_pix * in_pix_b].reshape(n_pix, in_pix_b)
        out_o[:, :in_pix_b] = offs[: n_pix * in_pix_b].reshape(n_pix, in_pix_b)
        return out_n.reshape(-1), out_o.reshape(-1)

    def _tag_bgr_unpack(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        bit = int(cfg.bgr_unpack_bit) or 8
        if bit not in (8, 16):
            raise NotImplementedError(f"Unsupported bgr_unpack bit={bit}")
        elem_b = bit // 8
        in_pix_b = 4 * elem_b
        out_pix_b = 3 * elem_b
        n_pix = len(nids) // in_pix_b
        rn = nids[: n_pix * in_pix_b].reshape(n_pix, in_pix_b)[:, :out_pix_b].reshape(-1).copy()
        ro = offs[: n_pix * in_pix_b].reshape(n_pix, in_pix_b)[:, :out_pix_b].reshape(-1).copy()
        return rn, ro

    def _record_pack(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        xn, xo = _bytes_to_elem_tags(nids, offs, np.uint8)
        n_el = len(xn)
        mode = int(cfg.pack_mode)
        pid = self._alloc_pid()
        self.ops[pid] = IRPack(
            pid=pid,
            op_type="pack",
            out_shape=(n_el,),
            out_bpe=2,
            x_n=xn,
            x_o=xo,
            pack_mode=mode,
        )
        self.stats["init_pack"] += 1
        return _stamp_elem_tags(pid, n_el, 2)

    def _record_unpack(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        xn, xo = _bytes_to_elem_tags(nids, offs, np.uint16)
        n_el = len(xn)
        mode = int(cfg.unpack_mode)
        pid = self._alloc_pid()
        self.ops[pid] = IRUnpack(
            pid=pid,
            op_type="unpack",
            out_shape=(n_el,),
            out_bpe=1,
            x_n=xn,
            x_o=xo,
            unpack_mode=mode,
        )
        self.stats["init_unpack"] += 1
        return _stamp_elem_tags(pid, n_el, 1)

    def _tag_extract(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any, in_stride: int, n_lines: int
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        in_byte = int(cfg.in_byte)
        out_byte = int(cfg.out_byte)
        pos_idx = int(cfg.pos) // out_byte
        if in_byte not in (2, 4, 8, 16) or out_byte not in (1, 2, 4, 8) or out_byte >= in_byte:
            raise NotImplementedError(f"Unsupported extract in_byte={in_byte} out_byte={out_byte}")
        ratio = in_byte // out_byte
        if ratio not in (2, 4, 8, 16) or not (0 <= pos_idx < ratio):
            raise NotImplementedError(f"Unsupported extract ratio={ratio} pos_idx={pos_idx}")
        if in_stride <= 0 or n_lines <= 0 or in_stride * n_lines != len(nids):
            in_stride = len(nids)
            n_lines = 1
        in_cycles = (in_stride + 15) // 16
        n_chunks = (in_cycles * 16) // in_byte
        out_valid = n_chunks * out_byte
        out_stride = ((out_valid + 15) // 16) * 16
        src_n = nids.reshape(n_lines, in_stride)
        src_o = offs.reshape(n_lines, in_stride)
        if in_cycles * 16 > in_stride:
            pad_n = np.full((n_lines, in_cycles * 16), -1, dtype=np.int32)
            pad_o = np.zeros((n_lines, in_cycles * 16), dtype=np.int32)
            pad_n[:, :in_stride] = src_n
            pad_o[:, :in_stride] = src_o
            src_n, src_o = pad_n, pad_o
        cn = src_n[:, : n_chunks * in_byte].reshape(n_lines, n_chunks, in_byte)
        co = src_o[:, : n_chunks * in_byte].reshape(n_lines, n_chunks, in_byte)
        pn = cn[:, :, pos_idx * out_byte : (pos_idx + 1) * out_byte].reshape(n_lines, out_valid)
        po = co[:, :, pos_idx * out_byte : (pos_idx + 1) * out_byte].reshape(n_lines, out_valid)
        out_n = np.full((n_lines, out_stride), -1, dtype=np.int32)
        out_o = np.zeros((n_lines, out_stride), dtype=np.int32)
        out_n[:, :out_valid] = pn
        out_o[:, :out_valid] = po
        return out_n.reshape(-1), out_o.reshape(-1), out_stride, n_lines

    def _tag_transpose(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        mode = int(cfg.mode) & 0xFF
        total_cycles = len(nids) // 16
        out_n = np.full(len(nids), -1, dtype=np.int32)
        out_o = np.zeros(len(nids), dtype=np.int32)
        if mode == 0:
            n_blk = total_cycles // 16
            used = n_blk * 256
            if used:
                out_n[:used] = nids[:used].reshape(n_blk, 16, 16).transpose(0, 2, 1).reshape(-1)
                out_o[:used] = offs[:used].reshape(n_blk, 16, 16).transpose(0, 2, 1).reshape(-1)
        elif mode == 1:
            n_blk = total_cycles // 4
            used = n_blk * 64
            if used:
                out_n[:used] = nids[:used].reshape(n_blk, 4, 16).transpose(0, 2, 1).reshape(-1)
                out_o[:used] = offs[:used].reshape(n_blk, 4, 16).transpose(0, 2, 1).reshape(-1)
        elif mode == 2:
            n_blk = total_cycles // 4
            used = n_blk * 64
            if used:
                out_n[:used] = nids[:used].reshape(n_blk, 16, 4).transpose(0, 2, 1).reshape(-1)
                out_o[:used] = offs[:used].reshape(n_blk, 16, 4).transpose(0, 2, 1).reshape(-1)
        elif mode == 3:
            n_blk = total_cycles // 4
            used = n_blk * 64
            if used:
                out_n[:used] = nids[:used].reshape(n_blk, 4, 4, 4).transpose(0, 2, 1, 3).reshape(-1)
                out_o[:used] = offs[:used].reshape(n_blk, 4, 4, 4).transpose(0, 2, 1, 3).reshape(-1)
        else:
            raise NotImplementedError(f"Unsupported transpose mode={mode}")
        return out_n, out_o

    def _record_area_resize(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any, force_out_cyc: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        ch = int(cfg.resize_ch)
        in_w = int(cfg.resize_in_w)
        in_h = int(cfg.resize_in_h)
        out_w_cfg = int(cfg.resize_out_w)
        out_h_cfg = int(cfg.resize_out_h)
        kw = int(round(1.0 / float(cfg.resize_w_ratio)))
        kh = int(round(1.0 / float(cfg.resize_h_ratio)))
        assert kw > 0 and (kw & (kw - 1)) == 0 and kh > 0 and (kh & (kh - 1)) == 0
        in_w_eff, out_w_eff = _resize_cycle_widths(ch, in_w, out_w_cfg, len(nids), in_h, force_out_cyc)
        if force_out_cyc and ch in (1, 2, 4, 8):
            pix_per_cyc = 8 // ch
            in_cycles = (in_w * ch * 2 + 15) // 16
            out_cycles = (in_cycles + kw - 1) // kw
            out_w_eff = out_cycles * pix_per_cyc
        pad_w = kw * ((in_w_eff + kw - 1) // kw)
        pad_h = kh * ((in_h + kh - 1) // kh)
        oh = out_h_cfg if (out_h_cfg > 0 and out_w_cfg > 0) else (pad_h // kh)
        ow = out_w_eff if (out_h_cfg > 0 and out_w_cfg > 0) else (pad_w // kw)

        n_in = in_h * in_w_eff * ch
        xn, xo = _bytes_to_elem_tags(nids[: n_in * 2], offs[: n_in * 2], np.uint16)
        pid = self._alloc_pid()
        self.ops[pid] = IRAreaResize(
            pid=pid,
            op_type="area_resize",
            out_shape=(oh, ow, ch),
            out_bpe=2,
            x_n=xn.reshape(in_h, in_w_eff, ch),
            x_o=xo.reshape(in_h, in_w_eff, ch),
            in_h=in_h,
            in_w=in_w_eff,
            out_h=oh,
            out_w=ow,
            ch=ch,
            kw=kw,
            kh=kh,
            in_signed=bool(cfg.resize_in_signed),
            out_signed=bool(cfg.resize_out_signed),
        )
        self.stats["init_area_resize"] += 1
        return _stamp_elem_tags(pid, oh * ow * ch, 2)

    def _record_bilinear_resize(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any, force_out_cyc: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        ch, in_h, in_w, out_h, out_w, start_h, step_h, start_w, step_w, in_signed, out_signed = (
            _bilinear_resize_params(cfg)
        )
        in_w_eff, out_w_eff = _resize_cycle_widths(ch, in_w, out_w, len(nids), in_h, force_out_cyc)
        n_in = in_h * in_w_eff * ch
        xn, xo = _bytes_to_elem_tags(nids[: n_in * 2], offs[: n_in * 2], np.uint16)
        xn_3d = np.ascontiguousarray(xn.reshape(in_h, in_w_eff, ch)[:, :in_w, :])
        xo_3d = np.ascontiguousarray(xo.reshape(in_h, in_w_eff, ch)[:, :in_w, :])
        pid = self._alloc_pid()
        self.ops[pid] = IRBilinearResize(
            pid=pid,
            op_type="bilinear_resize",
            out_shape=(out_h, out_w_eff, ch),
            out_bpe=2,
            x_n=xn_3d,
            x_o=xo_3d,
            in_h=in_h,
            in_w=in_w,
            out_h=out_h,
            out_w=out_w_eff,
            ch=ch,
            start_h=start_h,
            step_h=step_h,
            start_w=start_w,
            step_w=step_w,
            in_signed=in_signed,
            out_signed=out_signed,
            align_centers=bool(cfg.align_centers),
        )
        self.stats["init_bilinear_resize"] += 1
        return _stamp_elem_tags(pid, out_h * out_w_eff * ch, 2)

    def _record_affine(
        self, nids: np.ndarray, offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        xn, xo = _bytes_to_elem_tags(nids, offs, np.uint16)
        n_e = len(xn)
        k_raw = list(cfg.affine_k.immediate_values) if cfg.HasField("affine_k") else []
        b_raw = list(cfg.affine_b.immediate_values) if cfg.HasField("affine_b") else []
        th_raw = list(cfg.affine_th.immediate_values) if cfg.HasField("affine_th") else []
        k_q8 = tuple([int(256.0 * v) & 0xFFFF for v in k_raw[:4]] + [1] * max(0, 4 - len(k_raw)))
        b_q8 = tuple([int(256.0 * v) for v in b_raw[:4]] + [0] * max(0, 4 - len(b_raw)))
        th = tuple([int(v) & 0xFFFF for v in th_raw[:4]] + [0xFFFF] * max(0, 4 - len(th_raw)))
        pid = self._alloc_pid()
        self.ops[pid] = IRAffine(
            pid=pid,
            op_type="affine",
            out_shape=(n_e,),
            out_bpe=2,
            x_n=xn,
            x_o=xo,
            k_q8=k_q8,  # type: ignore[arg-type]
            b_q8=b_q8,  # type: ignore[arg-type]
            th=th,      # type: ignore[arg-type]
            signed=bool(cfg.affine_signed),
        )
        self.stats["init_affine"] += 1
        return _stamp_elem_tags(pid, n_e, 2)

    def _record_dynamic_fma(
        self, parent_nids: np.ndarray, parent_offs: np.ndarray, cfg: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        dtype_map = {1: np.uint8, 2: np.int8, 3: np.uint16, 4: np.int16, 5: np.float32}
        ch_inputs: List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]]] = [None, None, None, None]
        ch_in_modes: List[int] = [-1, -1, -1, -1]

        for idx, st in enumerate(cfg.input_stream):
            if idx >= 4:
                break
            tn: Optional[np.ndarray] = None
            to: Optional[np.ndarray] = None
            if st.HasField("from_ocm") and len(_get_addrs(st.from_ocm)) > 0:
                tn, to = _tag_read_detail(self.ocm_nid, self.ocm_off, st.from_ocm)
            elif st.HasField("from_ddr") and len(_get_addrs(st.from_ddr)) > 0:
                tn, to = _tag_read_detail(self.ddr_nid, self.ddr_off, st.from_ddr)
            elif int(st.split_details) >= 0:
                tn, to = parent_nids, parent_offs
            if tn is None or to is None:
                continue

            if st.HasField("broad_info"):
                bi = st.broad_info
                wn, wl, lr = int(bi.window_num), int(bi.window_length), int(bi.line_repeat_num)
                ws = int(bi.window_stride)
                if wn > 0 and wl > 0 and lr > 1:
                    if ws == wl or ws == 0:
                        tn = np.repeat(tn[: wn * wl].reshape(wn, wl), lr, axis=0).reshape(-1)
                        to = np.repeat(to[: wn * wl].reshape(wn, wl), lr, axis=0).reshape(-1)
                    else:
                        tn = np.repeat(np.stack([tn[i * ws : i * ws + wl] for i in range(wn)], axis=0), lr, axis=0).reshape(-1)
                        to = np.repeat(np.stack([to[i * ws : i * ws + wl] for i in range(wn)], axis=0), lr, axis=0).reshape(-1)
                pr = int(bi.pixel_repeat_num)
                if pr > 1:
                    eb = np.dtype(dtype_map[int(bi.data_mode)]).itemsize
                    tn = np.repeat(tn.reshape(-1, eb), pr, axis=0).reshape(-1)
                    to = np.repeat(to.reshape(-1, eb), pr, axis=0).reshape(-1)

            dm = int(st.data_mode)
            if dm == 0:
                en_b, eo_b = _bytes_to_elem_tags(tn, to, np.uint8)
                en = np.repeat(en_b, 2)
                eo = np.repeat(eo_b, 2)
            else:
                dt = np.dtype(dtype_map[dm])
                en, eo = _bytes_to_elem_tags(tn, to, dt)
            offs_tup = tuple(float(int(v) & 0xFFFF) for v in st.offset)
            ch_inputs[idx] = (en, eo, offs_tup)
            ch_in_modes[idx] = dm

        # Parse wiring & output length
        wiring_list = sorted(
            ((int(cb.left), int(cb.right), tuple(float(x) for x in cb.const_data)) for cb in cfg.crossbar_list),
            key=lambda t: t[0],
        )
        wiring_dict = {l: (r, c) for l, r, c in wiring_list}
        ri = cfg.res_info
        out_mode = int(ri.data_mode)
        bw_map = {1: 8, 2: 8, 3: 16, 4: 16, 5: 32}
        if out_mode not in bw_map:
            raise NotImplementedError(f"Unsupported FMA output data_mode={out_mode}")
        bw = bw_map[out_mode]
        out_bpe = bw // 8
        data_num = int(ri.data_num)

        # Stats config
        stats_cfg: Optional[Tuple[int, int, int, int, float, int]] = None
        stats_len = 0
        if cfg.HasField("stats"):
            st = cfg.stats
            group_len = 1
            for d in st.shape:
                group_len *= int(d)
            times = max(1, int(st.times))
            pix_rep = int(st.broad_info.pixel_repeat_num) if st.HasField("broad_info") else 1
            stats_cfg = (group_len, times, int(st.abs), int(st.method), float(st.scale), pix_rep)
            stats_len = times * pix_rep
            # Trim Ch3 to exact times * group_len so stats FMAs can merge
            assert ch_inputs[3] is not None
            c3n, c3o, c3off = ch_inputs[3]
            n_use = times * group_len
            if len(c3n) > n_use:
                ch_inputs[3] = (c3n[:n_use].copy(), c3o[:n_use].copy(), c3off)

        # Compute natural crossbar output length (exact mirror of ref_runner)
        def eval_len(right: int) -> int:
            if 0 <= right <= 3:
                assert ch_inputs[right] is not None
                return len(ch_inputs[right][0])
            if right == 4:
                return stats_len
            if right in (6, 7):
                la, lb = 2, 3
            elif right == 11:
                la, lb = 4, 5
            elif right == 12:
                la, lb = 6, 7
            elif right == 13:
                return eval_len(wiring_dict[8][0])
            else:
                raise NotImplementedError(f"ONNX FMA CrossBar.Right={right}")
            ra = wiring_dict[la][0]
            rb = wiring_dict[lb][0]
            if ra == 14:
                return eval_len(rb)
            if rb == 14:
                return eval_len(ra)
            return min(eval_len(ra), eval_len(rb))

        y_len_nat = eval_len(wiring_dict[0][0])

        # Exact hardware 16-byte cycle grouping (matches ref_runner._subip_fma)
        eff_dn = data_num if data_num > 0 else (256 // bw)
        eff_dn = min(eff_dn, y_len_nat) if y_len_nat > 0 else eff_dn
        in_stride_elems = (eff_dn + 7) & ~7
        out_cycles_per_grp = ((bw * eff_dn - 1) >> 7) + 1 if eff_dn > 0 else 1
        out_stride_bytes = 16 * out_cycles_per_grp
        n_groups = ((y_len_nat - 1) // in_stride_elems + 1) if (y_len_nat > 0 and in_stride_elems > 0) else 1
        total_bytes = max(n_groups * out_stride_bytes, data_num * out_bpe if data_num > 0 else 0)
        is_contiguous_out = (n_groups == 1) or (eff_dn == in_stride_elems and out_stride_bytes == eff_dn * out_bpe)

        # Check exact no-op Cast(uint8 -> float32) bypass
        if (
            stats_cfg is None
            and len(wiring_list) == 1
            and wiring_list[0][0] == 0
            and wiring_list[0][1] == 0
            and ch_inputs[0] is not None
            and ch_in_modes[0] == 1
            and len(ch_inputs[0][2]) == 0
            and out_mode == 5
            and is_contiguous_out
            and (data_num == 0 or data_num <= y_len_nat)
        ):
            c0n, c0o, _ = ch_inputs[0]
            use_n = eff_dn if n_groups == 1 else y_len_nat
            c0n = c0n[:use_n]
            c0o = c0o[:use_n]
            u = np.unique(c0n)
            all_u8_prods = all(self.ops[int(p)].out_bpe == 1 for p in u if int(p) >= 0)
            if all_u8_prods:
                out_n = np.repeat(c0n, 4)
                out_o = np.repeat(c0o, 4)
                cmask = c0n == -1
                if np.any(cmask):
                    c_bytes = np.ascontiguousarray(c0o[cmask].astype(np.int32)).view(np.uint8).reshape(-1, 4)
                    out_o_mat = out_o.reshape(-1, 4)
                    out_o_mat[cmask] = c_bytes.astype(np.int32)
                    out_o = out_o_mat.reshape(-1)
                if total_bytes > len(out_n):
                    pad_b = total_bytes - len(out_n)
                    out_n = np.concatenate([out_n, np.full(pad_b, -1, dtype=np.int32)])
                    out_o = np.concatenate([out_o, np.zeros(pad_b, dtype=np.int32)])
                self.stats["bypassed_u8_to_f32_fma"] += 1
                return out_n, out_o

        y_len = eff_dn if (is_contiguous_out and n_groups == 1) else y_len_nat

        # For pointwise FMAs (no stats), trim every referenced input channel to exact y_len
        if stats_cfg is None:
            for ci in range(4):
                if ch_inputs[ci] is not None:
                    cn, co, coff = ch_inputs[ci]
                    if len(cn) > y_len:
                        ch_inputs[ci] = (cn[:y_len].copy(), co[:y_len].copy(), coff)

        # Compute periodic phase constraint for pointwise merging
        period = 1
        for _, r, cvals in wiring_list:
            if r == 14 and len(cvals) > 1:
                period = math.lcm(period, len(cvals))
        for ci in range(4):
            if ch_inputs[ci] is not None:
                if len(ch_inputs[ci][2]) > 0:
                    period = math.lcm(period, 8)
                if ch_in_modes[ci] == 0:
                    period = math.lcm(period, 2)

        # Capture IDRC config if used
        idrc_cfg: Optional[Tuple[int, bool, bool, int, bytes, bytes, bytes]] = None
        if any(r == 13 for _, r, _ in wiring_list):
            in_sign = bool(cfg.drc_set.input_sign[0]) if len(cfg.drc_set.input_sign) else False
            out_sign = bool(cfg.drc_set.output_sign[0]) if len(cfg.drc_set.output_sign) else False
            sel = int(cfg.drc_set.select[0]) if len(cfg.drc_set.select) else 0
            dd = cfg.drc_set.drc_datas[sel]
            if dd.lut_type == 0:
                starts, steps, lut = _BUILTIN_EXP_DRC
            elif dd.lut_type == 3:
                starts = np.zeros(16, dtype=np.int64)
                for i, v in enumerate(dd.start[:16]):
                    starts[i] = int(v) & 0xFFFF
                steps = np.zeros(16, dtype=np.int64)
                for i, v in enumerate(dd.step[:16]):
                    steps[i] = int(v) & 0xFFFFFFFF
                lut = np.zeros(257, dtype=np.int64)
                for i, v in enumerate(dd.lut_data[:257]):
                    lut[i] = int(v) & 0xFFFF
            else:
                raise NotImplementedError(f"Unsupported IDRC lut_type={dd.lut_type}")
            idrc_cfg = (
                int(cfg.idrc_exp_offset),
                in_sign,
                out_sign,
                int(dd.lut_type),
                starts.tobytes(),
                steps.tobytes(),
                lut.tobytes(),
            )

        # Check if pointwise FMA has exact equal length on all active channels
        mergeable = True
        if stats_cfg is None:
            for ci in range(4):
                if ch_inputs[ci] is not None and len(ch_inputs[ci][0]) != y_len:
                    mergeable = False
        else:
            if not (len(wiring_list) == 1 and wiring_list[0][0] == 0 and wiring_list[0][1] == 4 and len(ch_inputs[3][2]) == 0):
                mergeable = False

        pid = self._alloc_pid()
        self.ops[pid] = IRFma(
            pid=pid,
            op_type="fma",
            out_shape=(y_len,),
            out_bpe=out_bpe,
            ch_inputs=ch_inputs,
            ch_in_modes=tuple(ch_in_modes),  # type: ignore[arg-type]
            wiring=tuple(wiring_list),
            stats_cfg=stats_cfg,
            idrc_cfg=idrc_cfg,
            out_mode=out_mode,
            ftz=False,
            mergeable=mergeable,
            period=period,
        )
        self.stats["init_fma"] += 1

        if is_contiguous_out:
            out_n, out_o = _stamp_elem_tags(pid, y_len, out_bpe)
            if total_bytes > len(out_n):
                pad_b = total_bytes - len(out_n)
                out_n = np.concatenate([out_n, np.full(pad_b, -1, dtype=np.int32)])
                out_o = np.concatenate([out_o, np.zeros(pad_b, dtype=np.int32)])
            return out_n, out_o

        raw_n, raw_o = _stamp_elem_tags(pid, y_len, out_bpe)
        out_n = np.full(total_bytes, -1, dtype=np.int32)
        out_o = np.zeros(total_bytes, dtype=np.int32)
        for g in range(n_groups):
            s0 = g * in_stride_elems
            s1 = min(y_len, s0 + eff_dn)
            if s1 <= s0:
                continue
            d0 = g * out_stride_bytes
            cnt_b = (s1 - s0) * out_bpe
            out_n[d0 : d0 + cnt_b] = raw_n[s0 * out_bpe : s1 * out_bpe]
            out_o[d0 : d0 + cnt_b] = raw_o[s0 * out_bpe : s1 * out_bpe]
        return out_n, out_o

    def _run_dma_subips_tags(
        self,
        nids: np.ndarray,
        offs: np.ndarray,
        uv_nids: np.ndarray,
        uv_offs: np.ndarray,
        dma_stream: Any,
        from_detail: Any = None,
        to_detail: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        in_stride = int(from_detail.subsize) if (from_detail is not None and int(from_detail.subsize) > 0) else len(nids)
        n_lines = (len(nids) // in_stride) if (in_stride > 0 and len(nids) % in_stride == 0) else 1
        to_sub = int(to_detail.subsize) if (to_detail is not None and int(to_detail.subsize) > 0) else 0
        to_tot = to_sub * (int(np.prod(list(to_detail.times))) if (to_detail is not None and to_detail.times) else 1)

        expanded: List[Tuple[str, Any]] = []
        for sip in dma_stream.sub_ips:
            for fd, fv in sip.ListFields():
                if fd.name == "resize":
                    expanded.extend(_lower_resize_subip(fv))
                else:
                    expanded.append((fd.name, fv))

        idx = 0
        cur_n, cur_o = nids, offs
        while idx < len(expanded):
            name, fv = expanded[idx]
            next_name = expanded[idx + 1][0] if (idx + 1 < len(expanded)) else None
            if name == "yuv_format" and idx + 1 < len(expanded) and expanded[idx + 1][0] == "ccm":
                cur_n, cur_o = self._record_yuv_ccm(cur_n, cur_o, uv_nids, uv_offs, fv, expanded[idx + 1][1])
                idx += 1
            elif name == "padding":
                cur_n, cur_o = self._tag_padding(cur_n, cur_o, fv)
            elif name == "byte_crop":
                cur_n, cur_o = self._tag_byte_crop(cur_n, cur_o, fv)
            elif name == "pack":
                cur_n, cur_o = self._record_pack(cur_n, cur_o, fv)
            elif name == "bgr_pack":
                cur_n, cur_o = self._tag_bgr_pack(cur_n, cur_o, fv)
            elif name == "unpack":
                cur_n, cur_o = self._record_unpack(cur_n, cur_o, fv)
            elif name == "bgr_unpack":
                cur_n, cur_o = self._tag_bgr_unpack(cur_n, cur_o, fv)
            elif name == "extract":
                cur_n, cur_o, in_stride, n_lines = self._tag_extract(cur_n, cur_o, fv, in_stride, n_lines)
            elif name == "transpose":
                cur_n, cur_o = self._tag_transpose(cur_n, cur_o, fv)
            elif name == "area_resize":
                ch = int(fv.resize_ch)
                tight_bytes = int(fv.resize_out_h) * int(fv.resize_out_w) * ch * 2
                force_cyc = (
                    ch in (1, 2, 4, 8)
                    and next_name in (None, "area_resize", "bilinear_resize")
                    and (next_name is not None or to_tot > tight_bytes)
                )
                cur_n, cur_o = self._record_area_resize(cur_n, cur_o, fv, force_out_cyc=force_cyc)
            elif name == "bilinear_resize":
                ch = int(fv.resize_ch)
                tight_bytes = int(fv.resize_out_h) * int(fv.resize_out_w) * ch * 2
                force_cyc = (
                    ch in (1, 2, 4, 8)
                    and next_name in (None, "area_resize", "bilinear_resize")
                    and (next_name is not None or to_tot > tight_bytes)
                )
                cur_n, cur_o = self._record_bilinear_resize(cur_n, cur_o, fv, force_out_cyc=force_cyc)
            elif name == "affine":
                cur_n, cur_o = self._record_affine(cur_n, cur_o, fv)
            elif name == "fma":
                cur_n, cur_o = self._record_dynamic_fma(cur_n, cur_o, fv)
            else:
                raise NotImplementedError(f"ONNX export unsupported SubIP '{name}'")
            idx += 1
        return cur_n, cur_o

    def _check_exact_identity_conv(
        self,
        w_c: np.ndarray,
        scale_use: np.ndarray,
        bias_use: np.ndarray,
        is_1x1: bool,
        is_fc33: bool,
        if_bit: int,
        pm: int,
        out_bit: int,
    ) -> Optional[np.ndarray]:
        """Return `src_c` (int64 array of shape `(out_ch,)`) if this Conv is an exact identity
        channel selection `y[o] == x[src_c[o]]` for all `x in 0..255`, else `None`."""
        if is_fc33 or if_bit != 8 or pm != 20 or out_bit != 8:
            return None
        out_ch, c_in, kh, kw = w_c.shape
        if is_1x1:
            center = w_c[:, :, 0, 0]
        else:
            if kh != 3 or kw != 3:
                return None
            # Every non-center tap must be identically zero
            if np.any(w_c[:, :, 0, :] != 0) or np.any(w_c[:, :, 2, :] != 0) or np.any(w_c[:, :, 1, 0] != 0) or np.any(w_c[:, :, 1, 2] != 0):
                return None
            center = w_c[:, :, 1, 1]  # (out_ch, c_in)

        nnz = (center != 0).sum(axis=1)
        if not np.all(nnz == 1):
            return None
        src_c = np.argmax(center != 0, axis=1)
        w_val = center[np.arange(out_ch), src_c].astype(np.int64)
        # Exhaustively verify all 256 possible uint8 input values
        x_test = np.arange(256, dtype=np.int64)[None, :]  # (1, 256)
        acc_half = (2 * x_test * w_val[:, None] - 255 * w_val[:, None]).astype(np.float32)
        y_fp = acc_half * scale_use[:, None].astype(np.float32) + bias_use[:, None].astype(np.float32)
        y_q = np.clip(np.rint(y_fp), 0.0, 255.0)
        if np.all(y_q == x_test):
            return src_c.astype(np.int64)
        return None

    def _emit_conv_drc_fma(self, src_pid: int, n_el: int, drc: Any) -> Tuple[int, int]:
        """Lower ConvDrcParam on a 16-bit Conv output to a pointwise IDRC IRFma."""
        drc_bw = int(drc.output_bitwidth) or 16
        if drc_bw not in (8, 16):
            raise NotImplementedError(f"Unsupported ConvDrc output_bitwidth={drc_bw}")
        in_sign = bool(drc.input_sign)
        out_sign = bool(drc.output_sign)
        starts = np.zeros(16, dtype=np.int64)
        for i, v in enumerate(drc.start[:16]):
            starts[i] = int(v) & 0xFFFF
        steps = np.zeros(16, dtype=np.int64)
        for i, v in enumerate(drc.step[:16]):
            steps[i] = int(v) & 0xFFFFFFFF
        lut = np.zeros(257, dtype=np.int64)
        for i, v in enumerate(drc.lut_data[:257]):
            lut[i] = int(v) & 0xFFFF
        if drc_bw == 8:
            lut_type = 5
        elif in_sign or out_sign:
            lut_type = 4
        else:
            lut_type = 3
        drc_out_bpe = drc_bw // 8
        drc_out_mode = 3 if drc_bw == 16 else 1
        in_n = np.full(n_el, src_pid, dtype=np.int32)
        in_o = np.arange(n_el, dtype=np.int32)
        drc_pid = self._alloc_pid()
        self.ops[drc_pid] = IRFma(
            pid=drc_pid,
            op_type="fma",
            out_shape=(n_el,),
            out_bpe=drc_out_bpe,
            ch_inputs=[(in_n, in_o, ()), None, None, None],
            ch_in_modes=(3, -1, -1, -1),
            wiring=((0, 13, ()), (8, 0, ())),
            stats_cfg=None,
            idrc_cfg=(0, in_sign, out_sign, lut_type, starts.tobytes(), steps.tobytes(), lut.tobytes()),
            out_mode=drc_out_mode,
            ftz=False,
            mergeable=True,
            period=1,
        )
        self.stats["init_conv_drc"] += 1
        return drc_pid, drc_out_bpe

    def _read_conv_add_tags(self, ain: Any) -> Tuple[np.ndarray, np.ndarray]:
        tn, to = _tag_read_detail(self.ocm_nid, self.ocm_off, ain.from_ocm)
        lc, w_in, c_in, bit = int(ain.line_count), int(ain.width), int(ain.c), int(ain.bit)
        row_b = (w_in * c_in * bit) // 8
        if len(tn) != lc * row_b:
            tn = tn.reshape(lc, -1)[:, :row_b].reshape(-1)
            to = to.reshape(lc, -1)[:, :row_b].reshape(-1)
        return tn, to

    def _record_conv(self, conv: Any) -> None:
        assert self._fetched is not None
        raw_w, ic, oc, w_bit, if_bit = self._fetched
        bh = max(1, int(conv.batch_h_cnt))
        sh = max(1, int(conv.l_stride))
        sw = max(1, int(conv.p_stride))
        out_ch = int(conv.output_ch)
        out_lc = int(conv.output_lc)
        out_w = int(conv.output_width)
        is_1x1_opt = bool(conv.conv_1x1_opt)
        is_yuv2bgr = bool(conv.yuv2bgr)

        if is_yuv2bgr:
            inp = conv.inputs[0]
            tn, to = _tag_read_detail(self.ocm_nid, self.ocm_off, inp.from_ocm)
            lc, w_in, bit = int(inp.line_count), int(inp.width), int(inp.bit)
            if bit not in (8, 16):
                raise NotImplementedError(f"Unsupported ConvCmd.yuv2bgr bit={bit}")
            in_bpe = bit // 8
            in_dt = np.uint16 if bit == 16 else np.uint8
            row_b = w_in * in_bpe
            if len(tn) != lc * row_b:
                tn = tn.reshape(lc, -1)[:, :row_b].reshape(-1)
                to = to.reshape(lc, -1)[:, :row_b].reshape(-1)
            h_img = (lc * 2) // 3
            uv_h = h_img // 2
            y_b = h_img * w_in * in_bpe
            uv_b = uv_h * w_in * in_bpe
            yn_e, yo_e = _bytes_to_elem_tags(tn[:y_b], to[:y_b], in_dt)
            uvn_e, uvo_e = _bytes_to_elem_tags(tn[y_b : y_b + uv_b], to[y_b : y_b + uv_b], in_dt)
            M_q14 = np.array(
                [
                    [16384.0, 29035.0, 16.0],
                    [16384.0, -5632.0, -11701.0],
                    [16384.0, -16.0, 22965.0],
                    [0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            O_q14 = np.array([-3718528.0, 2218624.0, -2937472.0, 0.0], dtype=np.float32)
            ypid = self._alloc_pid()
            self.ops[ypid] = IRYuvCcm(
                pid=ypid,
                op_type="yuv_ccm",
                out_shape=(h_img, w_in, 4),
                out_bpe=in_bpe,
                y_n=yn_e.reshape(h_img, w_in),
                y_o=yo_e.reshape(h_img, w_in),
                uv_n=uvn_e.reshape(uv_h, w_in),
                uv_o=uvo_e.reshape(uv_h, w_in),
                fmt_42x=0,
                M=M_q14,
                O=O_q14,
                shift=14,
                bit=bit,
            )
            self.stats["init_yuv_ccm"] += 1
            yuv_n, yuv_o = _stamp_elem_tags(ypid, h_img * w_in * 4, in_bpe)
            x_n = yuv_n.reshape(h_img, w_in, 4, in_bpe)
            x_o = yuv_o.reshape(h_img, w_in, 4, in_bpe)
            is_fc_3x3 = False
        else:
            in_bit = int(conv.inputs[0].bit)
            if in_bit not in (8, 16):
                raise NotImplementedError(f"Unsupported conv input bit={in_bit}")
            in_bpe = in_bit // 8
            in_dt = np.uint16 if in_bit == 16 else np.uint8

            # Hardware routes non-unpool inputs before unpool inputs.
            ordered_inputs = [inp for inp in conv.inputs if not bool(inp.unpool)] + [
                inp for inp in conv.inputs if bool(inp.unpool)
            ]
            in_n_list: List[np.ndarray] = []
            in_o_list: List[np.ndarray] = []
            for inp in ordered_inputs:
                tn, to = _tag_read_detail(self.ocm_nid, self.ocm_off, inp.from_ocm)
                lc, w_in, c_in, bit = int(inp.line_count), int(inp.width), int(inp.c), int(inp.bit)
                bpe = bit // 8
                row_b = w_in * c_in * bpe
                if len(tn) != lc * row_b:
                    tn = tn.reshape(lc, -1)[:, :row_b].reshape(-1)
                    to = to.reshape(lc, -1)[:, :row_b].reshape(-1)
                an = tn.reshape(lc, w_in, c_in, bpe)
                ao = to.reshape(lc, w_in, c_in, bpe)
                if bool(inp.unpool):
                    un = np.full((lc * 2, w_in * 2, c_in, bpe), -1, dtype=np.int32)
                    uo = np.zeros((lc * 2, w_in * 2, c_in, bpe), dtype=np.int32)
                    un[0::2, 0::2, :, :] = an
                    uo[0::2, 0::2, :, :] = ao
                    an, ao = un, uo
                in_n_list.append(an)
                in_o_list.append(ao)

            x_n = in_n_list[0] if len(in_n_list) == 1 else np.concatenate(in_n_list, axis=2)
            x_o = in_o_list[0] if len(in_o_list) == 1 else np.concatenate(in_o_list, axis=2)
            is_fc_3x3 = (sh == 3 and sw == 3 and out_w == 1 and x_n.shape[0] == 1 and not is_1x1_opt)

        if bh > 1:
            h_each = x_n.shape[0] // bh
            x_n = x_n.reshape(bh, h_each, x_n.shape[1], x_n.shape[2], in_bpe)
            x_o = x_o.reshape(bh, h_each, x_o.shape[1], x_o.shape[2], in_bpe)
        else:
            x_n = x_n[None, :, :, :, :]
            x_o = x_o[None, :, :, :, :]

        if is_fc_3x3:
            x_n = x_n.reshape(bh, 3 * (out_lc // bh), 3, ic, in_bpe)
            x_o = x_o.reshape(bh, 3 * (out_lc // bh), 3, ic, in_bpe)

        expected_c = 2 * ic if is_1x1_opt else ic
        if x_n.shape[3] != expected_c:
            if x_n.shape[3] > expected_c:
                x_n = x_n[:, :, :, :expected_c, :]
                x_o = x_o[:, :, :, :expected_c, :]
            else:
                pad_c = expected_c - x_n.shape[3]
                x_n = np.pad(x_n, ((0, 0), (0, 0), (0, 0), (0, pad_c), (0, 0)), constant_values=-1)
                x_o = np.pad(x_o, ((0, 0), (0, 0), (0, 0), (0, pad_c), (0, 0)), constant_values=0)

        if conv.continue_mode:
            assert self._continue_tags is not None
            cn, co = self._continue_tags
            n_keep = max(0, 3 - sh)
            if n_keep > 0:
                x_n = np.concatenate([cn[:, -n_keep:, :, :, :], x_n], axis=1)
                x_o = np.concatenate([co[:, -n_keep:, :, :, :], x_o], axis=1)
        if not is_1x1_opt and not is_fc_3x3 and x_n.shape[1] >= 1:
            k_save = min(2, x_n.shape[1])
            self._continue_tags = (x_n[:, -k_save:, :, :, :].copy(), x_o[:, -k_save:, :, :, :].copy())

        N, H, W, C, _ = x_n.shape

        # Unpack weights
        ftr_offset = int(conv.conv_ftr_offset)
        if ftr_offset not in (0, 1):
            raise NotImplementedError(f"Unsupported conv_ftr_offset={ftr_offset}")
        ftr_offset0 = (ftr_offset == 0)

        w_raw, bias, scale = self._unpack_wbt_cached(raw_w, ic, oc, w_bit, if_bit)
        w_sym = (2 * w_raw - ((1 << w_bit) - 1)).astype(np.int64)
        if is_1x1_opt:
            if ftr_offset == 1:
                w_sym[:, :, 1, 0] -= 1
                w_sym[:, :, 2, 2] -= 1
            w_rev = w_sym.reshape(oc, ic, 9)[:, :, ::-1]
            pows = np.array([1, 4, 16, 64], dtype=np.int64)[None, None, :]
            w0 = (w_rev[:, :, 0:4] * pows).sum(axis=2)
            w1 = (w_rev[:, :, 5:9] * pows).sum(axis=2)
            w_eff = np.concatenate([w0, w1], axis=1)[:, :, None, None]
            conv_sh, conv_sw = 1, 1
            pt = pb = pl = pr = 0
            kh, kw = 1, 1
        else:
            if ftr_offset == 1:
                w_sym -= 1
            w_eff = np.ascontiguousarray(w_sym[:, :, ::-1, ::-1])
            conv_sh, conv_sw = sh, sw
            pt = 1 if conv.padding_top else 0
            pb = 1 if conv.padding_bottom else 0
            pl = 1 if conv.padding_left else 0
            pr = 1 if conv.padding_right else 0
            kh, kw = 3, 3

        if ftr_offset0:
            assert np.all((w_eff & 1) == 1), "Expected odd w_eff when conv_ftr_offset == 0"
            w_c_i64 = (w_eff - 1) >> 1
        else:
            assert np.all((w_eff & 1) == 0), "Expected even w_eff when conv_ftr_offset == 1"
            w_c_i64 = w_eff >> 1
        if out_ch < oc:
            w_c_i64 = np.ascontiguousarray(w_c_i64[:out_ch])
            scale_use = np.ascontiguousarray(scale[:out_ch], dtype=np.float32)
            bias_use = np.ascontiguousarray(bias[:out_ch], dtype=np.float32)
        else:
            scale_use = np.ascontiguousarray(scale, dtype=np.float32)
            bias_use = np.ascontiguousarray(bias, dtype=np.float32)
        assert int(w_c_i64.min()) >= -128 and int(w_c_i64.max()) <= 127
        w_c = w_c_i64.astype(np.int8)

        pm = int(conv.post_process_mode)
        fp32_add_mode = int(conv.fp32_add_mode)
        oftr_signed = bool(conv.oftr_bit16_signed)
        out_bit = int(conv.output_bit)
        lp = max(1, int(conv.l_pooling))
        pp = max(1, int(conv.p_pooling))
        pv_raw = int(conv.padding_value[0]) if len(conv.padding_value) > 0 else 0
        if pm not in (20, 23, 24, 25, 26):
            raise NotImplementedError(f"Unsupported post_process_mode={pm}")

        pre_pool_oh = H if is_1x1_opt else ((H + pt + pb - kh) // conv_sh + 1)
        pre_pool_ow = W if is_1x1_opt else ((W + pl + pr - kw) // conv_sw + 1)
        out_h = out_lc // N
        assert out_h * N == out_lc
        assert pre_pool_oh // (lp if pm == 20 else 1) == out_h
        assert pre_pool_ow // (pp if pm == 20 else 1) == out_w

        # Convert input byte tags -> canonical element-level (N, H, W, C)
        en, eo = _bytes_to_elem_tags(x_n.reshape(-1), x_o.reshape(-1), in_dt)
        en4 = en.reshape(N, H, W, C)
        eo4 = eo.reshape(N, H, W, C)

        self.stats["init_conv"] += 1

        # 1. Exact bit-exact identity / channel-select Conv check
        if not ftr_offset0 and fp32_add_mode == 0 and pm == 20 and not oftr_signed:
            src_c = self._check_exact_identity_conv(
                w_c, scale_use, bias_use, is_1x1_opt, is_fc_3x3, if_bit, pm, out_bit
            )
            if src_c is not None:
                if is_1x1_opt:
                    h_idx = np.arange(pre_pool_oh, dtype=np.int64)
                    w_idx = np.arange(pre_pool_ow, dtype=np.int64)
                else:
                    h_idx = np.arange(pre_pool_oh, dtype=np.int64) * conv_sh + (1 - pt)
                    w_idx = np.arange(pre_pool_ow, dtype=np.int64) * conv_sw + (1 - pl)
                if (
                    h_idx.size > 0
                    and w_idx.size > 0
                    and int(h_idx.min()) >= 0
                    and int(h_idx.max()) < H
                    and int(w_idx.min()) >= 0
                    and int(w_idx.max()) < W
                ):
                    if lp == 1 and pp == 1:
                        sel_n = np.ascontiguousarray(x_n[:, h_idx][:, :, w_idx][:, :, :, src_c, :]).reshape(-1)
                        sel_o = np.ascontiguousarray(x_o[:, h_idx][:, :, w_idx][:, :, :, src_c, :]).reshape(-1)
                        _tag_write_detail(self.ocm_nid, self.ocm_off, conv.output_ocm, sel_n, sel_o)
                        self.stats["bypassed_identity_conv"] += 1
                        return
                    else:
                        h_use = h_idx[: out_h * lp]
                        w_use = w_idx[: out_w * pp]
                        mp_n = np.ascontiguousarray(en4[:, h_use][:, :, w_use][:, :, :, src_c])
                        mp_o = np.ascontiguousarray(eo4[:, h_use][:, :, w_use][:, :, :, src_c])
                        pid = self._alloc_pid()
                        self.ops[pid] = IRMaxPool(
                            pid=pid,
                            op_type="maxpool",
                            out_shape=(N, out_h, out_w, out_ch),
                            out_bpe=1,
                            x_n=mp_n,
                            x_o=mp_o,
                            lp=lp,
                            pp=pp,
                        )
                        self.stats["lowered_id_conv_to_maxpool"] += 1
                        out_n, out_o = _stamp_elem_tags(pid, out_lc * out_w * out_ch, 1)
                        _tag_write_detail(self.ocm_nid, self.ocm_off, conv.output_ocm, out_n, out_o)
                        return

        # 2. Lower `is_fc_3x3` (stride-3x3 packed 1x1/FC) to pruned `1x1` Conv
        if (
            not ftr_offset0
            and is_fc_3x3
            and lp == 1
            and pp == 1
            and pt == 0
            and pb == 0
            and pl == 0
            and pr == 0
            and W == 3
            and H % 3 == 0
        ):
            L_fc = H // 3
            en_fc = en4.reshape(N, L_fc, 1, 9 * C)
            eo_fc = eo4.reshape(N, L_fc, 1, 9 * C)
            w_fc = np.ascontiguousarray(np.transpose(w_c, (0, 2, 3, 1)).reshape(out_ch, 9 * C, 1, 1))
            nz_c = np.flatnonzero(np.any(w_fc[:, :, 0, 0] != 0, axis=0))
            keep_k = int(nz_c[-1]) + 1 if nz_c.size > 0 else 1
            en4 = np.ascontiguousarray(en_fc[:, :, :, :keep_k])
            eo4 = np.ascontiguousarray(eo_fc[:, :, :, :keep_k])
            w_c = np.ascontiguousarray(w_fc[:, :keep_k, :, :])
            N, H, W, C = en4.shape
            is_1x1_opt = True
            is_fc_3x3 = False
            conv_sh, conv_sw = 1, 1
            pre_pool_oh, pre_pool_ow = L_fc, 1
            self.stats["lowered_fc33_to_1x1"] += 1

        # 3. Detect diagonal depthwise weights (`group = C`), skipped when ftr_offset0 (w_c==0 means w_eff==+1)
        group = 1
        if not ftr_offset0 and out_ch == C and C > 1 and not is_fc_3x3:
            nz = np.any(w_c != 0, axis=(2, 3))
            diag_mask = np.eye(C, dtype=bool)
            if not np.any(nz & ~diag_mask):
                idx_c = np.arange(C)
                w_c = np.ascontiguousarray(w_c[idx_c, idx_c, :, :][:, None, :, :])
                group = C
                self.stats["lowered_depthwise_conv"] += 1

        # 4. Trim dead zero-weight constant-padding trailing channels
        if not ftr_offset0 and group == 1 and not is_fc_3x3 and C > 1:
            c_active = np.any(w_c != 0, axis=(0, 2, 3))
            c_const = np.all(en4 == -1, axis=(0, 1, 2))
            dead_tail = (~c_active) & c_const
            keep_c = C
            while keep_c > 1 and dead_tail[keep_c - 1]:
                keep_c -= 1
            if keep_c < C:
                en4 = np.ascontiguousarray(en4[:, :, :, :keep_c])
                eo4 = np.ascontiguousarray(eo4[:, :, :, :keep_c])
                w_c = np.ascontiguousarray(w_c[:, :keep_c, :, :])
                self.stats["trimmed_dead_pad_channels"] += 1

        # Path A: ConvCmd.fp32_add_mode (1=f32, 2=u8, 3=u4, 4=i16) -> IRConv(pm=26) + IRFma(Add, ftz=True)
        if fp32_add_mode != 0:
            if pm not in (20, 23, 26):
                raise NotImplementedError(f"ConvCmd.fp32_add_mode={fp32_add_mode} unsupported with pm={pm}")
            assert conv.HasField("add_input"), "fp32_add_mode requires ConvCmd.add_input"
            if conv.HasField("drc") and pm != 23:
                raise NotImplementedError(f"ConvDrc with post_process_mode={pm} is not supported")

            conv_pid = self._alloc_pid()
            op = IRConv(
                pid=conv_pid,
                op_type="conv",
                out_shape=(N, pre_pool_oh, pre_pool_ow, out_ch),
                out_bpe=4,
                x_n=en4,
                x_o=eo4,
                w_c=w_c,
                scale=np.ascontiguousarray(_ftz32(scale_use), dtype=np.float32),
                bias=np.full(out_ch, -0.0, dtype=np.float32),
                group=group,
                sh=conv_sh,
                sw=conv_sw,
                pt=pt,
                pb=pb,
                pl=pl,
                pr=pr,
                pv_raw=pv_raw,
                if_bit=if_bit,
                pm=26,
                out_bit=32,
                lp=1,
                pp=1,
                is_1x1=is_1x1_opt,
                is_fc33=is_fc_3x3,
                pre_pool_oh=pre_pool_oh,
                pre_pool_ow=pre_pool_ow,
                oftr_signed=False,
                ftr_offset0=ftr_offset0,
            )
            op.recompute_w_hash()
            self.ops[conv_pid] = op

            n_pre = N * pre_pool_oh * pre_pool_ow * out_ch
            an, ao = self._read_conv_add_tags(conv.add_input)
            if fp32_add_mode == 1:
                a_en, a_eo = _bytes_to_elem_tags(an[: n_pre * 4], ao[: n_pre * 4], np.float32)
                add_dm = 5
            elif fp32_add_mode == 2:
                a_en, a_eo = _bytes_to_elem_tags(an[:n_pre], ao[:n_pre], np.uint8)
                add_dm = 1
            elif fp32_add_mode == 3:
                b_en, b_eo = _bytes_to_elem_tags(an[: n_pre // 2], ao[: n_pre // 2], np.uint8)
                a_en, a_eo = np.repeat(b_en, 2), np.repeat(b_eo, 2)
                add_dm = 0
            elif fp32_add_mode == 4:
                a_en, a_eo = _bytes_to_elem_tags(an[: n_pre * 2], ao[: n_pre * 2], np.int16)
                add_dm = 4
            else:
                raise NotImplementedError(f"Unsupported ConvCmd.fp32_add_mode={fp32_add_mode}")

            fma_om = 5 if pm == 26 else (1 if pm == 20 else (4 if oftr_signed else 3))
            fma_bpe = {1: 1, 3: 2, 4: 2, 5: 4}[fma_om]
            c0_n = np.full(n_pre, conv_pid, dtype=np.int32)
            c0_o = np.arange(n_pre, dtype=np.int32)
            fma_pid = self._alloc_pid()
            self.ops[fma_pid] = IRFma(
                pid=fma_pid,
                op_type="fma",
                out_shape=(n_pre,),
                out_bpe=fma_bpe,
                ch_inputs=[(c0_n, c0_o, ()), (a_en, a_eo, ()), None, None],
                ch_in_modes=(5, add_dm, -1, -1),
                wiring=((0, 6, ()), (2, 0, ()), (3, 1, ())),
                stats_cfg=None,
                idrc_cfg=None,
                out_mode=fma_om,
                ftz=True,
                mergeable=True,
                period=2 if add_dm == 0 else 1,
            )
            self.stats["init_fma"] += 1

            cur_pid, cur_bpe = fma_pid, fma_bpe
            if pm == 23 and conv.HasField("drc"):
                cur_pid, cur_bpe = self._emit_conv_drc_fma(fma_pid, n_pre, conv.drc)
            elif pm == 20 and (lp > 1 or pp > 1):
                mp_n = np.full((N, pre_pool_oh, pre_pool_ow, out_ch), fma_pid, dtype=np.int32)
                mp_o = np.arange(n_pre, dtype=np.int32).reshape(N, pre_pool_oh, pre_pool_ow, out_ch)
                mp_n = np.ascontiguousarray(mp_n[:, : out_h * lp, : out_w * pp, :])
                mp_o = np.ascontiguousarray(mp_o[:, : out_h * lp, : out_w * pp, :])
                mp_pid = self._alloc_pid()
                self.ops[mp_pid] = IRMaxPool(
                    pid=mp_pid,
                    op_type="maxpool",
                    out_shape=(N, out_h, out_w, out_ch),
                    out_bpe=1,
                    x_n=mp_n,
                    x_o=mp_o,
                    lp=lp,
                    pp=pp,
                )
                cur_pid, cur_bpe = mp_pid, 1

            out_n, out_o = _stamp_elem_tags(cur_pid, out_lc * out_w * out_ch, cur_bpe)
            _tag_write_detail(self.ocm_nid, self.ocm_off, conv.output_ocm, out_n, out_o)
            return

        # Path B: ConvCmd.add_input integer add (pm=24 raw int16, pm=25 scaled 16-bit + optional ConvDrc)
        if pm in (24, 25):
            assert conv.HasField("add_input"), f"post_process_mode={pm} requires ConvCmd.add_input"
            conv_signed = True if pm == 24 else oftr_signed
            conv_scale = np.ones(out_ch, dtype=np.float32) if pm == 24 else scale_use
            conv_bias = np.zeros(out_ch, dtype=np.float32) if pm == 24 else bias_use
            conv_pid = self._alloc_pid()
            op = IRConv(
                pid=conv_pid,
                op_type="conv",
                out_shape=(N, out_h, out_w, out_ch),
                out_bpe=2,
                x_n=en4,
                x_o=eo4,
                w_c=w_c,
                scale=conv_scale,
                bias=conv_bias,
                group=group,
                sh=conv_sh,
                sw=conv_sw,
                pt=pt,
                pb=pb,
                pl=pl,
                pr=pr,
                pv_raw=pv_raw,
                if_bit=if_bit,
                pm=23,
                out_bit=16,
                lp=1,
                pp=1,
                is_1x1=is_1x1_opt,
                is_fc33=is_fc_3x3,
                pre_pool_oh=pre_pool_oh,
                pre_pool_ow=pre_pool_ow,
                oftr_signed=conv_signed,
                ftr_offset0=ftr_offset0,
            )
            op.recompute_w_hash()
            self.ops[conv_pid] = op

            n_el = out_lc * out_w * out_ch
            if conv.HasField("drc"):
                y_pid, _ = self._emit_conv_drc_fma(conv_pid, n_el, conv.drc)
                y_dm = 4 if bool(conv.drc.output_sign) else 3
            else:
                y_pid = conv_pid
                y_dm = 4 if conv_signed else 3

            plus_mode = int(conv.plus_mode)
            if plus_mode not in (0, 1, 2, 3):
                raise NotImplementedError(f"Unsupported ConvCmd.plus_mode={plus_mode}")
            add_signed = bool(conv.conv_add_iftr_signed)
            add_ch = out_ch if plus_mode in (0, 2) else (out_ch // 2)
            add_dt = (np.int16 if add_signed else np.uint16) if plus_mode in (0, 1) else np.uint8
            add_dm = (4 if add_signed else 3) if plus_mode in (0, 1) else 1
            add_bpe = 2 if plus_mode in (0, 1) else 1
            n_add = out_lc * out_w * add_ch
            an, ao = self._read_conv_add_tags(conv.add_input)
            a_en, a_eo = _bytes_to_elem_tags(an[: n_add * add_bpe], ao[: n_add * add_bpe], add_dt)

            if plus_mode in (0, 2):
                y_n = np.full(n_el, y_pid, dtype=np.int32)
                y_o = np.arange(n_el, dtype=np.int32)
                add_pid = self._alloc_pid()
                self.ops[add_pid] = IRFma(
                    pid=add_pid,
                    op_type="fma",
                    out_shape=(n_el,),
                    out_bpe=2,
                    ch_inputs=[(y_n, y_o, ()), (a_en, a_eo, ()), None, None],
                    ch_in_modes=(y_dm, add_dm, -1, -1),
                    wiring=((0, 6, ()), (2, 0, ()), (3, 1, ())),
                    stats_cfg=None,
                    idrc_cfg=None,
                    out_mode=3,
                    ftz=False,
                    mergeable=True,
                    period=1,
                )
                self.stats["init_fma"] += 1
                out_n, out_o = _stamp_elem_tags(add_pid, n_el, 2)
            else:
                act_c = [8 * g + j for g in range(add_ch // 4) for j in range(4)]
                y_grid_o = np.arange(n_el, dtype=np.int32).reshape(out_lc, out_w, out_ch)
                y_act_o = np.ascontiguousarray(y_grid_o[:, :, act_c]).reshape(-1)
                y_act_n = np.full(n_add, y_pid, dtype=np.int32)
                add_pid = self._alloc_pid()
                self.ops[add_pid] = IRFma(
                    pid=add_pid,
                    op_type="fma",
                    out_shape=(n_add,),
                    out_bpe=2,
                    ch_inputs=[(y_act_n, y_act_o, ()), (a_en, a_eo, ()), None, None],
                    ch_in_modes=(y_dm, add_dm, -1, -1),
                    wiring=((0, 6, ()), (2, 0, ()), (3, 1, ())),
                    stats_cfg=None,
                    idrc_cfg=None,
                    out_mode=3,
                    ftz=False,
                    mergeable=True,
                    period=1,
                )
                self.stats["init_fma"] += 1
                full_n, full_o = _stamp_elem_tags(y_pid, n_el, 2)
                full_n = full_n.reshape(out_lc, out_w, out_ch, 2)
                full_o = full_o.reshape(out_lc, out_w, out_ch, 2)
                add_n, add_o = _stamp_elem_tags(add_pid, n_add, 2)
                full_n[:, :, act_c, :] = add_n.reshape(out_lc, out_w, add_ch, 2)
                full_o[:, :, act_c, :] = add_o.reshape(out_lc, out_w, add_ch, 2)
                out_n = full_n.reshape(-1)
                out_o = full_o.reshape(-1)
            _tag_write_detail(self.ocm_nid, self.ocm_off, conv.output_ocm, out_n, out_o)
            return

        # Path C: standard Conv (pm=20/23/26) + optional ConvDrc
        out_bpe = {20: 1, 23: 2, 26: 4}[pm]
        pid = self._alloc_pid()
        op = IRConv(
            pid=pid,
            op_type="conv",
            out_shape=(N, out_h, out_w, out_ch),
            out_bpe=out_bpe,
            x_n=en4,
            x_o=eo4,
            w_c=w_c,
            scale=scale_use,
            bias=bias_use,
            group=group,
            sh=conv_sh,
            sw=conv_sw,
            pt=pt,
            pb=pb,
            pl=pl,
            pr=pr,
            pv_raw=pv_raw,
            if_bit=if_bit,
            pm=pm,
            out_bit=out_bit,
            lp=lp if pm == 20 else 1,
            pp=pp if pm == 20 else 1,
            is_1x1=is_1x1_opt,
            is_fc33=is_fc_3x3,
            pre_pool_oh=pre_pool_oh,
            pre_pool_ow=pre_pool_ow,
            oftr_signed=(pm == 23 and oftr_signed),
            ftr_offset0=ftr_offset0,
        )
        op.recompute_w_hash()
        self.ops[pid] = op

        if conv.HasField("drc"):
            if pm != 23:
                raise NotImplementedError(f"ConvDrc with post_process_mode={pm} is not supported")
            n_el = out_lc * out_w * out_ch
            drc_pid, drc_out_bpe = self._emit_conv_drc_fma(pid, n_el, conv.drc)
            out_n, out_o = _stamp_elem_tags(drc_pid, n_el, drc_out_bpe)
        else:
            out_n, out_o = _stamp_elem_tags(pid, out_lc * out_w * out_ch, out_bpe)
        _tag_write_detail(self.ocm_nid, self.ocm_off, conv.output_ocm, out_n, out_o)

    def _trace_to_ir(self) -> None:
        """Walk the entire PulsarModel command stream and populate `self.ops` + `self.outputs`."""
        neu_to_in_spec = {t.neu_op: t for t in self.meta.inputs} if self.meta else {}
        for neu_name, (s0, s1) in self.neu.input_addrs.items():
            nbytes = s1 - s0
            spec = neu_to_in_spec.get(neu_name)
            gname = spec.logical_name if spec is not None else neu_name
            is_f32 = spec is not None and spec.dtype == "float32" and spec.bit == 32
            is_u16 = spec is not None and spec.bit == 16
            if is_f32:
                bpe = 4
                n_elems = nbytes // 4
                shape = (
                    tuple(spec.neu_shape)
                    if (spec and spec.neu_shape and int(np.prod(spec.neu_shape)) == n_elems)
                    else (n_elems,)
                )
            elif is_u16:
                bpe = 2
                n_elems = nbytes // 2
                shape = (
                    tuple(spec.neu_shape)
                    if (spec and spec.neu_shape and int(np.prod(spec.neu_shape)) == n_elems)
                    else (n_elems,)
                )
            else:
                bpe = 1
                n_elems = nbytes
                shape = (n_elems,)
                if spec and spec.neu_shape and int(np.prod(spec.neu_shape)) == n_elems:
                    shape = tuple(spec.neu_shape)
                elif (
                    spec
                    and spec.joint_shape
                    and all(d > 0 for d in spec.joint_shape)
                    and int(np.prod(spec.joint_shape)) == n_elems
                ):
                    shape = tuple(spec.joint_shape)

            pid = self._alloc_pid()
            self.ops[pid] = IRInput(
                pid=pid,
                op_type="input",
                out_shape=shape,
                out_bpe=bpe,
                gname=gname,
                neu_name=neu_name,
                is_f32=is_f32,
            )
            tn, to = _stamp_elem_tags(pid, n_elems, bpe)
            self.ddr_nid[s0:s1] = tn
            self.ddr_off[s0:s1] = to

        for c in self.neu.pulsar_model.cmds.cmds:
            w = c.WhichOneof("cmd")
            if w == "ld":
                ld = c.ld
                has_sips = ld.HasField("dma_stream") and len(ld.dma_stream.sub_ips) > 0
                if ld.is_param:
                    data = _dma_read_detail(self.ddr_param, ld.from_ddr) if ld.HasField("from_ddr") else bytearray()
                    if has_sips:
                        for sip in ld.dma_stream.sub_ips:
                            if sip.HasField("fma"):
                                data = _subip_fma(self.ocm_param, self.ddr_param, data, sip.fma)
                            else:
                                raise NotImplementedError(f"Unsupported param LD SubIP: {sip}")
                    _dma_write_detail(self.ocm_param, ld.to_ocm, data)
                else:
                    tn, to = (
                        _tag_read_detail(self.ddr_nid, self.ddr_off, ld.from_ddr)
                        if ld.HasField("from_ddr")
                        else (np.empty(0, np.int32), np.empty(0, np.int32))
                    )
                    uvn, uvo = (
                        _tag_read_detail(self.ddr_nid, self.ddr_off, ld.uv_from_ddr)
                        if ld.HasField("uv_from_ddr")
                        else (np.empty(0, np.int32), np.empty(0, np.int32))
                    )
                    if has_sips:
                        tn, to = self._run_dma_subips_tags(
                            tn, to, uvn, uvo, ld.dma_stream,
                            from_detail=ld.from_ddr if ld.HasField("from_ddr") else None,
                            to_detail=ld.to_ocm if ld.HasField("to_ocm") else None,
                        )
                    _tag_write_detail(self.ocm_nid, self.ocm_off, ld.to_ocm, tn, to)
            elif w == "fetch":
                f = c.fetch
                a0 = _get_addrs(f.from_ocm)[0]
                sz = int(f.from_ocm.subsize)
                self._fetched = (
                    bytes(self.ocm_param[a0 : a0 + sz]),
                    int(f.ic),
                    int(f.oc),
                    int(f.w_bit),
                    int(f.if_bit),
                )
            elif w == "conv":
                self._record_conv(c.conv)
            elif w == "mv":
                mv = c.mv
                has_sips = mv.HasField("dma_stream") and len(mv.dma_stream.sub_ips) > 0
                tn, to = (
                    _tag_read_detail(self.ocm_nid, self.ocm_off, mv.from_ocm)
                    if mv.HasField("from_ocm")
                    else (np.empty(0, np.int32), np.empty(0, np.int32))
                )
                uvn, uvo = (
                    _tag_read_detail(self.ocm_nid, self.ocm_off, mv.uv_from_ocm)
                    if mv.HasField("uv_from_ocm")
                    else (np.empty(0, np.int32), np.empty(0, np.int32))
                )
                if has_sips:
                    tn, to = self._run_dma_subips_tags(
                        tn, to, uvn, uvo, mv.dma_stream,
                        from_detail=mv.from_ocm if mv.HasField("from_ocm") else None,
                        to_detail=mv.to_ocm if mv.HasField("to_ocm") else None,
                    )
                _tag_write_detail(self.ocm_nid, self.ocm_off, mv.to_ocm, tn, to)
            elif w == "st":
                st = c.st
                has_sips = st.HasField("dma_stream") and len(st.dma_stream.sub_ips) > 0
                tn, to = (
                    _tag_read_detail(self.ocm_nid, self.ocm_off, st.from_ocm)
                    if st.HasField("from_ocm")
                    else (np.empty(0, np.int32), np.empty(0, np.int32))
                )
                uvn, uvo = (
                    _tag_read_detail(self.ocm_nid, self.ocm_off, st.uv_from_ocm)
                    if st.HasField("uv_from_ocm")
                    else (np.empty(0, np.int32), np.empty(0, np.int32))
                )
                if has_sips:
                    tn, to = self._run_dma_subips_tags(
                        tn, to, uvn, uvo, st.dma_stream,
                        from_detail=st.from_ocm if st.HasField("from_ocm") else None,
                        to_detail=st.to_ddr if st.HasField("to_ddr") else None,
                    )
                _tag_write_detail(self.ddr_nid, self.ddr_off, st.to_ddr, tn, to)
            elif w in ("sync", "debug", None):
                pass

        # Capture graph output provenance
        neu_to_out_spec = {t.neu_op: t for t in self.meta.outputs} if self.meta else {}
        for neu_name, (s0, s1) in self.neu.output_addrs.items():
            nbytes = s1 - s0
            spec = neu_to_out_spec.get(neu_name)
            gname = spec.logical_name if spec is not None else neu_name
            is_u8 = spec is not None and spec.bit == 8
            is_u16 = spec is not None and spec.bit == 16
            bpe = 1 if is_u8 else (2 if is_u16 else 4)
            out_dt = np.uint8 if is_u8 else (np.uint16 if is_u16 else np.float32)
            n_elems = nbytes // bpe
            shape = [n_elems]
            if spec:
                if spec.joint_shape and all(d > 0 for d in spec.joint_shape) and int(np.prod(spec.joint_shape)) == n_elems:
                    shape = list(spec.joint_shape)
                elif spec.neu_shape and int(np.prod(spec.neu_shape)) == n_elems:
                    shape = list(spec.neu_shape)
            en, eo = _bytes_to_elem_tags(self.ddr_nid[s0:s1], self.ddr_off[s0:s1], out_dt)
            self.outputs.append(
                IROutputSpec(
                    gname=gname,
                    neu_name=neu_name,
                    shape=shape,
                    is_u8=is_u8,
                    nids=en.reshape(shape),
                    offs=eo.reshape(shape),
                    out_bpe=bpe,
                )
            )

        # Free large DDR/OCM shadow buffers now that IR is constructed
        self.ddr_nid = np.empty(0, dtype=np.int32)
        self.ddr_off = np.empty(0, dtype=np.int32)
        self.ocm_nid = np.empty(0, dtype=np.int32)
        self.ocm_off = np.empty(0, dtype=np.int32)
        self.ddr_param = bytearray()
        self.ocm_param = bytearray()
        self._continue_tags = None

    # Phase 2: Iterative Topological IR Tile Merging

    def _build_dag_info(self) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], Dict[int, int]]:
        """Build `(parents, consumers, topo_level)` for all live ops in `self.ops`."""
        parents: Dict[int, Set[int]] = {}
        consumers: Dict[int, Set[int]] = {pid: set() for pid in self.ops}
        for pid, op in self.ops.items():
            ps = op.src_pids()
            parents[pid] = ps
            for p in ps:
                if p in consumers:
                    consumers[p].add(pid)
        # Also mark output consumers with negative sentinel indices `-(idx+1)`
        for oi, out in enumerate(self.outputs):
            for v in np.unique(out.nids):
                vi = int(v)
                if vi >= 0 and vi in consumers:
                    consumers[vi].add(-(oi + 1))

        # Compute topological levels (Kahn / memoized DFS)
        levels: Dict[int, int] = {}

        def get_lvl(u: int) -> int:
            if u in levels:
                return levels[u]
            ps = parents.get(u, ())
            lvl = 0 if not ps else (1 + max(get_lvl(p) for p in ps))
            levels[u] = lvl
            return lvl

        for pid in self.ops:
            get_lvl(pid)
        return parents, consumers, levels

    def _is_group_independent(
        self,
        group: Sequence[int],
        parents: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> bool:
        """Return True iff NO node in `group` is a transitive ancestor of another node in `group`."""
        if len(group) <= 1:
            return True
        gset = set(group)
        min_lvl = min(levels[u] for u in gset)
        # Fast path: all at same topological level => guaranteed pairwise independent
        if all(levels[u] == min_lvl for u in gset):
            return True
        # Reverse-BFS from all nodes in gset with level > min_lvl, stopping below min_lvl
        visited: Set[int] = set()
        stack = [u for u in gset if levels[u] > min_lvl]
        while stack:
            cur = stack.pop()
            for p in parents.get(cur, ()):
                if p in gset:
                    return False
                if p not in visited and levels.get(p, 0) >= min_lvl:
                    visited.add(p)
                    stack.append(p)
        return True

    def _filter_independent_subset(
        self,
        candidates: Sequence[int],
        parents: Dict[int, Set[int]],
        levels: Dict[int, int],
        allow_mixed_level: bool = False,
    ) -> List[List[int]]:
        """Partition `candidates` into independent groups.

        By Theorem A, any number of uniform-level groups can be contracted simultaneously without
        ever creating a DAG cycle. Mixed-level groups are only returned when `allow_mixed_level=True`
        and must be contracted one group at a time (Theorem B).
        """
        if len(candidates) <= 1:
            return []
        by_lvl: Dict[int, List[int]] = collections.defaultdict(list)
        for u in candidates:
            by_lvl[levels[u]].append(u)
        if len(by_lvl) == 1:
            return [list(candidates)]
        if allow_mixed_level and self._is_group_independent(candidates, parents, levels):
            return [list(candidates)]
        return [grp for _, grp in sorted(by_lvl.items()) if len(grp) >= 2]

    def _apply_batch_remap(
        self,
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]],
        consumers: Dict[int, Set[int]],
    ) -> None:
        """Apply a batch of `(old_pid -> (new_pid, offset_transform_fn))` remaps to affected consumers."""
        if not remap_specs:
            return
        affected_ops: Set[int] = set()
        affected_outs: Set[int] = set()
        for old_pid in remap_specs:
            for c in consumers.get(old_pid, ()):
                if c >= 0:
                    c_live = remap_specs[c][0] if c in remap_specs else c
                    if c_live in self.ops:
                        affected_ops.add(c_live)
                else:
                    affected_outs.add(-c - 1)

        def remap_pair(nids: np.ndarray, offs: np.ndarray) -> None:
            if nids.size == 0:
                return
            present = np.unique(nids)
            hit = [int(v) for v in present if int(v) in remap_specs]
            if not hit:
                return
            # Mask against the original `nids` snapshot so a reused leader PID
            # that also appears in `hit` is not remapped twice.
            orig_nids = nids.copy()
            for old_pid in hit:
                new_pid, fn = remap_specs[old_pid]
                mask = orig_nids == old_pid
                nids[mask] = new_pid
                offs[mask] = fn(offs[mask])

        for cid in affected_ops:
            op = self.ops[cid]
            for nids, offs in op.input_tag_pairs():
                remap_pair(nids, offs)

        for oi in affected_outs:
            out = self.outputs[oi]
            remap_pair(out.nids, out.offs)

    def _first_dyn_key(self, nids: np.ndarray, offs: np.ndarray) -> Tuple[int, int]:
        """Return `(first_dynamic_nid, first_dynamic_off)` for deterministic spatial ordering."""
        fn = nids.reshape(-1)
        fo = offs.reshape(-1)
        idx = np.flatnonzero(fn >= 0)
        if idx.size == 0:
            return (-1, 0)
        k = int(idx[0])
        return (int(fn[k]), int(fo[k]))

    # --- Merge Pass 1: YUV_CCM strips ---

    def _pass_merge_yuv_ccm(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRYuvCcm):
                key = (op.y_n.shape[1], op.fmt_42x, op.shift, op.bit, op.M.tobytes(), op.O.tobytes())
                groups[key].append(pid)

        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0
        for _, pids in groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                # Sort by Y input start position so vertical image strips stay in exact top-to-bottom order
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].y_n, self.ops[p].y_o), p))  # type: ignore[attr-defined]
                ops_g: List[IRYuvCcm] = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                h_tot = sum(o.y_n.shape[0] for o in ops_g)
                w = leader.y_n.shape[1]
                new_op = IRYuvCcm(
                    pid=leader.pid,
                    op_type="yuv_ccm",
                    out_shape=(h_tot, w, 4),
                    out_bpe=leader.out_bpe,
                    y_n=np.concatenate([o.y_n for o in ops_g], axis=0),
                    y_o=np.concatenate([o.y_o for o in ops_g], axis=0),
                    uv_n=np.concatenate([o.uv_n for o in ops_g], axis=0),
                    uv_o=np.concatenate([o.uv_o for o in ops_g], axis=0),
                    fmt_42x=leader.fmt_42x,
                    M=leader.M,
                    O=leader.O,
                    shift=leader.shift,
                    bit=leader.bit,
                )
                self.ops[leader.pid] = new_op
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        b_cap = base
                        remap_specs[o.pid] = (leader.pid, lambda arr, b=b_cap: arr + b)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_yuv_ccm"] += merged_count
        return merged_count

    # --- Merge Pass 2: FMA (pointwise + stats) ---

    def _pass_merge_fma(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        pw_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        st_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)

        for pid, op in self.ops.items():
            if not isinstance(op, IRFma) or not op.mergeable:
                continue
            if op.stats_cfg is None:
                active_mask = tuple(c is not None for c in op.ch_inputs)
                offs_sig = tuple(c[2] if c is not None else () for c in op.ch_inputs)
                key = (active_mask, offs_sig, op.ch_in_modes, op.ftz, op.wiring, op.idrc_cfg, op.out_mode, op.period)
                pw_groups[key].append(pid)
            else:
                gl, _, do_abs, method, scale, pix_rep = op.stats_cfg
                key = (gl, do_abs, method, scale, pix_rep, op.ch_in_modes[3], op.ftz, op.out_mode)
                st_groups[key].append(pid)

        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        def first_fma_key(pid: int) -> Tuple[int, int, int]:
            op: IRFma = self.ops[pid]  # type: ignore[assignment]
            for ch in op.ch_inputs:
                if ch is not None:
                    k = self._first_dyn_key(ch[0], ch[1])
                    if k[0] >= 0:
                        return (k[0], k[1], pid)
            return (-1, 0, pid)

        # Merge pointwise FMAs
        for _, pids in pw_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=first_fma_key)
                ops_g: List[IRFma] = [self.ops[p] for p in grp]  # type: ignore[misc]
                # Respect periodic phase constraint if period > 1
                period = ops_g[0].period
                runs: List[List[IRFma]] = []
                cur: List[IRFma] = [ops_g[0]]
                for o in ops_g[1:]:
                    if period == 1 or (sum(x.out_len for x in cur) % period == 0):
                        cur.append(o)
                    else:
                        runs.append(cur)
                        cur = [o]
                runs.append(cur)

                for run in runs:
                    if len(run) < 2:
                        continue
                    leader = run[0]
                    new_chs: List[Optional[Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]]] = [None, None, None, None]
                    for ci in range(4):
                        if leader.ch_inputs[ci] is not None:
                            ns = np.concatenate([o.ch_inputs[ci][0] for o in run], axis=0)  # type: ignore[index]
                            os = np.concatenate([o.ch_inputs[ci][1] for o in run], axis=0)  # type: ignore[index]
                            new_chs[ci] = (ns, os, leader.ch_inputs[ci][2])
                    tot_len = sum(o.out_len for o in run)
                    self.ops[leader.pid] = IRFma(
                        pid=leader.pid,
                        op_type="fma",
                        out_shape=(tot_len,),
                        out_bpe=leader.out_bpe,
                        ch_inputs=new_chs,
                        ch_in_modes=leader.ch_in_modes,
                        wiring=leader.wiring,
                        stats_cfg=None,
                        idrc_cfg=leader.idrc_cfg,
                        out_mode=leader.out_mode,
                        ftz=leader.ftz,
                        mergeable=True,
                        period=leader.period,
                    )
                    base = 0
                    for o in run:
                        if o.pid != leader.pid:
                            del self.ops[o.pid]
                            b_cap = base
                            remap_specs[o.pid] = (leader.pid, lambda arr, b=b_cap: arr + b)
                        base += o.out_len
                    merged_count += len(run) - 1

        # Merge Stats FMAs
        for _, pids in st_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=first_fma_key)
                ops_g = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                assert leader.stats_cfg is not None and leader.ch_inputs[3] is not None
                gl, _, do_abs, method, scale, pix_rep = leader.stats_cfg
                tot_times = sum(o.stats_cfg[1] for o in ops_g)  # type: ignore[index]
                ns = np.concatenate([o.ch_inputs[3][0] for o in ops_g], axis=0)  # type: ignore[index]
                os = np.concatenate([o.ch_inputs[3][1] for o in ops_g], axis=0)  # type: ignore[index]
                tot_len = tot_times * pix_rep
                self.ops[leader.pid] = IRFma(
                    pid=leader.pid,
                    op_type="fma",
                    out_shape=(tot_len,),
                    out_bpe=leader.out_bpe,
                    ch_inputs=[None, None, None, (ns, os, ())],
                    ch_in_modes=leader.ch_in_modes,
                    wiring=leader.wiring,
                    stats_cfg=(gl, tot_times, do_abs, method, scale, pix_rep),
                    idrc_cfg=None,
                    out_mode=leader.out_mode,
                    ftz=leader.ftz,
                    mergeable=True,
                    period=1,
                )
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        b_cap = base
                        remap_specs[o.pid] = (leader.pid, lambda arr, b=b_cap: arr + b)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_fma"] += merged_count
        return merged_count

    # --- Merge Pass 3: Pack / Unpack / Affine / AreaResize ---

    def _pass_merge_misc_subips(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        # Pack & Unpack (100% pointwise)
        for cls, attr in ((IRPack, "pack_mode"), (IRUnpack, "unpack_mode")):
            groups: Dict[int, List[int]] = collections.defaultdict(list)
            for pid, op in self.ops.items():
                if isinstance(op, cls):
                    groups[getattr(op, attr)].append(pid)
            for mode, pids in groups.items():
                if len(pids) < 2:
                    continue
                for grp in self._filter_independent_subset(pids, parents, levels):
                    if len(grp) < 2:
                        continue
                    grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                    ops_g = [self.ops[p] for p in grp]
                    leader = ops_g[0]
                    tot_len = sum(o.out_len for o in ops_g)
                    if cls is IRPack:
                        self.ops[leader.pid] = IRPack(
                            pid=leader.pid, op_type="pack", out_shape=(tot_len,), out_bpe=2,
                            x_n=np.concatenate([o.x_n for o in ops_g]),  # type: ignore[attr-defined]
                            x_o=np.concatenate([o.x_o for o in ops_g]),  # type: ignore[attr-defined]
                            pack_mode=mode,
                        )
                    else:
                        self.ops[leader.pid] = IRUnpack(
                            pid=leader.pid, op_type="unpack", out_shape=(tot_len,), out_bpe=1,
                            x_n=np.concatenate([o.x_n for o in ops_g]),  # type: ignore[attr-defined]
                            x_o=np.concatenate([o.x_o for o in ops_g]),  # type: ignore[attr-defined]
                            unpack_mode=mode,
                        )
                    base = 0
                    for o in ops_g:
                        if o.pid != leader.pid:
                            del self.ops[o.pid]
                            b_cap = base
                            remap_specs[o.pid] = (leader.pid, lambda arr, b=b_cap: arr + b)
                        base += o.out_len
                    merged_count += len(ops_g) - 1

        # Affine (pointwise mod 4)
        aff_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRAffine):
                aff_groups[(op.k_q8, op.b_q8, op.th, op.signed)].append(pid)
        for key, pids in aff_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g = [self.ops[p] for p in grp]
                if not all(o.out_len % 4 == 0 for o in ops_g[:-1]):
                    continue
                leader = ops_g[0]
                tot_len = sum(o.out_len for o in ops_g)
                self.ops[leader.pid] = IRAffine(
                    pid=leader.pid, op_type="affine", out_shape=(tot_len,), out_bpe=2,
                    x_n=np.concatenate([o.x_n for o in ops_g]),  # type: ignore[attr-defined]
                    x_o=np.concatenate([o.x_o for o in ops_g]),  # type: ignore[attr-defined]
                    k_q8=key[0], b_q8=key[1], th=key[2], signed=key[3],
                )
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        b_cap = base
                        remap_specs[o.pid] = (leader.pid, lambda arr, b=b_cap: arr + b)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        # AreaResize channel-merge (exact same spatial geometry -> concat along C axis=2)
        ar_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRAreaResize):
                ar_groups[(op.in_h, op.in_w, op.out_h, op.out_w, op.kw, op.kh, op.in_signed, op.out_signed)].append(pid)
        for key, pids in ar_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g: List[IRAreaResize] = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                c_tot = sum(o.ch for o in ops_g)
                self.ops[leader.pid] = IRAreaResize(
                    pid=leader.pid,
                    op_type="area_resize",
                    out_shape=(leader.out_h, leader.out_w, c_tot),
                    out_bpe=2,
                    x_n=np.concatenate([o.x_n for o in ops_g], axis=2),
                    x_o=np.concatenate([o.x_o for o in ops_g], axis=2),
                    in_h=leader.in_h, in_w=leader.in_w,
                    out_h=leader.out_h, out_w=leader.out_w,
                    ch=c_tot, kw=leader.kw, kh=leader.kh,
                    in_signed=leader.in_signed, out_signed=leader.out_signed,
                )
                c_base = 0
                for o in ops_g:
                    ci = o.ch
                    cb = c_base
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                    # Remap all ops in ops_g (including leader) since C stride changed from ci to c_tot
                    remap_specs[o.pid] = (
                        leader.pid,
                        lambda arr, c_i=ci, c_b=cb, c_t=c_tot: (arr // c_i) * c_t + c_b + (arr % c_i),
                    )
                    c_base += ci
                merged_count += len(ops_g) - 1

        # BilinearResize channel-merge (identical spatial geometry and Q32.32 steps -> concat along C axis=2)
        br_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRBilinearResize):
                br_groups[
                    (
                        op.in_h, op.in_w, op.out_h, op.out_w,
                        op.start_h, op.step_h, op.start_w, op.step_w,
                        op.in_signed, op.out_signed, op.align_centers,
                    )
                ].append(pid)
        for key, pids in br_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g_br: List[IRBilinearResize] = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader_br = ops_g_br[0]
                c_tot = sum(o.ch for o in ops_g_br)
                self.ops[leader_br.pid] = IRBilinearResize(
                    pid=leader_br.pid,
                    op_type="bilinear_resize",
                    out_shape=(leader_br.out_h, leader_br.out_w, c_tot),
                    out_bpe=2,
                    x_n=np.concatenate([o.x_n for o in ops_g_br], axis=2),
                    x_o=np.concatenate([o.x_o for o in ops_g_br], axis=2),
                    in_h=leader_br.in_h, in_w=leader_br.in_w,
                    out_h=leader_br.out_h, out_w=leader_br.out_w,
                    ch=c_tot,
                    start_h=leader_br.start_h, step_h=leader_br.step_h,
                    start_w=leader_br.start_w, step_w=leader_br.step_w,
                    in_signed=leader_br.in_signed, out_signed=leader_br.out_signed,
                    align_centers=leader_br.align_centers,
                )
                c_base = 0
                for o in ops_g_br:
                    ci = o.ch
                    cb = c_base
                    if o.pid != leader_br.pid:
                        del self.ops[o.pid]
                    remap_specs[o.pid] = (
                        leader_br.pid,
                        lambda arr, c_i=ci, c_b=cb, c_t=c_tot: (arr // c_i) * c_t + c_b + (arr % c_i),
                    )
                    c_base += ci
                merged_count += len(ops_g_br) - 1

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_misc_subips"] += merged_count
        return merged_count

    # --- Helper: Row / Column contiguity check for ov == 0 spatial chaining ---

    def _is_row_contiguous_next(self, a_n: np.ndarray, a_o: np.ndarray, b_n: np.ndarray, b_o: np.ndarray) -> bool:
        """Return True iff `b`'s first row immediately continues `a`'s last row in the same producer(s)."""
        # a_n, b_n: (N, H, W, C)
        if a_n.shape[0] != b_n.shape[0] or a_n.shape[2] != b_n.shape[2] or a_n.shape[3] != b_n.shape[3]:
            return False
        la_n, la_o = a_n[:, -1, :, :], a_o[:, -1, :, :]
        fb_n, fb_o = b_n[:, 0, :, :], b_o[:, 0, :, :]
        dyn = (la_n >= 0) & (fb_n >= 0)
        if not np.any(dyn):
            return False
        if not np.array_equal(la_n[dyn], fb_n[dyn]):
            return False
        diffs = fb_o[dyn] - la_o[dyn]
        if int(diffs.min()) <= 0:
            return False
        # Verify row stride matches a's internal row stride (period-1 or period-2) or producer row stride
        if a_n.shape[1] >= 2:
            pa_n, pa_o = a_n[:, -2, :, :], a_o[:, -2, :, :]
            dyn2 = dyn & (pa_n == la_n)
            if np.any(dyn2):
                step_a = la_o[dyn2] - pa_o[dyn2]
                if np.array_equal(fb_o[dyn2] - la_o[dyn2], step_a):
                    return True
                # Period-2 row stride (e.g. 2x2 DepthToSpace / PixelShuffle):
                # step(row -1 -> b.row 0) matches step(row -3 -> row -2) and b.step(0->1) == step(-2 -> -1)
                if a_n.shape[1] >= 3 and b_n.shape[1] >= 2:
                    p2_n, p2_o = a_n[:, -3, :, :], a_o[:, -3, :, :]
                    nb_n, nb_o = b_n[:, 1, :, :], b_o[:, 1, :, :]
                    dyn3 = dyn2 & (p2_n == la_n) & (nb_n == fb_n)
                    if np.any(dyn3):
                        s_alt = pa_o[dyn3] - p2_o[dyn3]
                        if (
                            np.all(s_alt > 0)
                            and np.array_equal(fb_o[dyn3] - la_o[dyn3], s_alt)
                            and np.array_equal(nb_o[dyn3] - fb_o[dyn3], step_a[dyn3[dyn2]] if dyn3.sum() == dyn2.sum() else (la_o[dyn3] - pa_o[dyn3]))
                        ):
                            return True
                return False
        if b_n.shape[1] >= 2:
            nb_n, nb_o = b_n[:, 1, :, :], b_o[:, 1, :, :]
            dyn2 = dyn & (nb_n == fb_n)
            if np.any(dyn2):
                step_b = nb_o[dyn2] - fb_o[dyn2]
                return bool(np.array_equal(fb_o[dyn2] - la_o[dyn2], step_b))
        # Fallback for H_a == 1 and H_b == 1: check exact expected row stride W * C_prod
        u_pids = np.unique(la_n[dyn])
        for up in u_pids:
            up_i = int(up)
            if up_i not in self.ops:
                return False
            ps = self.ops[up_i].out_shape
            if len(ps) >= 3:
                row_st = ps[-2] * ps[-1]
            else:
                return False
            m = dyn & (la_n == up_i)
            if not np.all((fb_o[m] - la_o[m]) == row_st):
                return False
        return True

    def _is_col_contiguous_next(self, a_n: np.ndarray, a_o: np.ndarray, b_n: np.ndarray, b_o: np.ndarray) -> bool:
        """Return True iff `b`'s first column immediately continues `a`'s last column."""
        if a_n.shape[0] != b_n.shape[0] or a_n.shape[1] != b_n.shape[1] or a_n.shape[3] != b_n.shape[3]:
            return False
        la_n, la_o = a_n[:, :, -1, :], a_o[:, :, -1, :]
        fb_n, fb_o = b_n[:, :, 0, :], b_o[:, :, 0, :]
        dyn = (la_n >= 0) & (fb_n >= 0)
        if not np.any(dyn):
            return False
        if not np.array_equal(la_n[dyn], fb_n[dyn]):
            return False
        if a_n.shape[2] >= 2:
            pa_n, pa_o = a_n[:, :, -2, :], a_o[:, :, -2, :]
            dyn2 = dyn & (pa_n == la_n)
            if np.any(dyn2):
                step_a = la_o[dyn2] - pa_o[dyn2]
                return bool(np.all(step_a > 0) and np.array_equal(fb_o[dyn2] - la_o[dyn2], step_a))
        return False

    # --- Merge Pass 4: Spatial H-Strip Merge (Conv & MaxPool) ---

    def _pass_merge_spatial_h(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        # Group Conv ops by H-merge compatibility key
        conv_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and not op.is_fc33:
                N, H, W, C = op.x_n.shape
                key = (
                    op.w_hash, N, W, C, op.group, op.sh, op.sw, op.pl, op.pr,
                    op.pv_raw, op.if_bit, op.pm, op.out_bit, op.lp, op.pp, op.is_1x1,
                    op.oftr_signed, op.ftr_offset0,
                )
                conv_groups[key].append(pid)

        for _, pids in conv_groups.items():
            if len(pids) < 2:
                continue
            ops_map: Dict[int, IRConv] = {p: self.ops[p] for p in pids}  # type: ignore[misc]
            sample = ops_map[pids[0]]

            # Build directed links A -> B (B immediately follows A vertically)
            nxt: Dict[int, Tuple[int, int]] = {}  # A -> (B, ov)
            prv: Dict[int, int] = {}

            # 1. Exact halo-overlap matching (`ov > 0`) via O(1) hash table
            top_hash: Dict[Tuple[int, bytes], List[int]] = collections.defaultdict(list)
            # Determine possible ov values from candidates with pb == 0
            possible_ovs: Set[int] = set()
            for p, o in ops_map.items():
                if o.pb == 0 and (o.pre_pool_oh % o.lp == 0):
                    ov = 0 if o.is_1x1 else (o.x_n.shape[1] - (o.pre_pool_oh * o.sh - o.pt))
                    if ov > 0:
                        possible_ovs.add(ov)

            for ov in possible_ovs:
                for p, o in ops_map.items():
                    if o.pt == 0 and o.x_n.shape[1] >= ov:
                        tn = o.x_n[:, :ov]
                        if np.any(tn >= 0):
                            h = hashlib.blake2b(tn.tobytes() + o.x_o[:, :ov].tobytes(), digest_size=16).digest()
                            top_hash[(ov, h)].append(p)

            for p in sorted(pids):
                o = ops_map[p]
                if o.pb != 0 or (o.pre_pool_oh % o.lp != 0):
                    continue
                ov = 0 if o.is_1x1 else (o.x_n.shape[1] - (o.pre_pool_oh * o.sh - o.pt))
                if ov <= 0 or ov > o.x_n.shape[1]:
                    continue
                bn = o.x_n[:, -ov:]
                if not np.any(bn >= 0):
                    continue
                h = hashlib.blake2b(bn.tobytes() + o.x_o[:, -ov:].tobytes(), digest_size=16).digest()
                for cand in top_hash.get((ov, h), ()):
                    if cand == p or cand in prv:
                        continue
                    co = ops_map[cand]
                    if np.array_equal(bn, co.x_n[:, :ov]) and np.array_equal(o.x_o[:, -ov:], co.x_o[:, :ov]):
                        nxt[p] = (cand, ov)
                        prv[cand] = p
                        break

            # 2. Downstream H-adjacency & row-contiguous matching for `ov == 0` (1x1 convs / stride-3)
            ov0_a = [
                p for p in sorted(pids)
                if p not in nxt
                and ops_map[p].pb == 0
                and (ops_map[p].pre_pool_oh % ops_map[p].lp == 0)
                and (0 if ops_map[p].is_1x1 else (ops_map[p].x_n.shape[1] - (ops_map[p].pre_pool_oh * ops_map[p].sh - ops_map[p].pt))) == 0
            ]
            ov0_b = [p for p in sorted(pids) if p not in prv and ops_map[p].pt == 0]
            if ov0_a and ov0_b:
                ov0_a_set = set(ov0_a)
                ov0_b_set = set(ov0_b)
                # 2a. Check downstream 4D consumers that stitch A directly above B along H
                cand_consumers: Set[int] = set()
                for p in ov0_a_set:
                    for cid in consumers.get(p, ()):
                        if cid >= 0 and cid in self.ops:
                            cand_consumers.add(cid)
                for cid in sorted(cand_consumers):
                    cop = self.ops[cid]
                    if not isinstance(cop, (IRConv, IRMaxPool)) or getattr(cop, "is_fc33", False):
                        continue
                    Nc, Hc, Wc, Cc = cop.x_n.shape
                    if Hc < 2:
                        continue
                    wm = Wc // 2
                    for n_i in range(Nc):
                        col_n = cop.x_n[n_i, :, wm, 0]
                        col_o = cop.x_o[n_i, :, wm, 0]
                        for r_i in range(Hc - 1):
                            pa_i = int(col_n[r_i])
                            pb_i = int(col_n[r_i + 1])
                            if pa_i == pb_i or pa_i not in ov0_a_set or pb_i not in ov0_b_set:
                                continue
                            if pa_i in nxt or pb_i in prv:
                                continue
                            ao, bo = ops_map[pa_i], ops_map[pb_i]
                            if ao.out_shape[0] != 1 or bo.out_shape[0] != 1:
                                continue
                            exp_a_row = (ao.out_shape[1] - 1) * ao.out_shape[2] * ao.out_shape[3]
                            exp_b_row = 0
                            # Verify row offsets match last row of A and row 0 of B at column wm
                            if (
                                exp_a_row <= int(col_o[r_i]) < exp_a_row + ao.out_shape[2] * ao.out_shape[3]
                                and exp_b_row <= int(col_o[r_i + 1]) < bo.out_shape[2] * bo.out_shape[3]
                            ):
                                nxt[pa_i] = (pb_i, 0)
                                prv[pb_i] = pa_i

                # 2b. Fallback: input row-contiguity matching
                b_by_src: Dict[int, List[int]] = collections.defaultdict(list)
                for pb_id in ov0_b:
                    if pb_id in prv:
                        continue
                    bo = ops_map[pb_id]
                    fk = self._first_dyn_key(bo.x_n[:, 0:1], bo.x_o[:, 0:1])
                    if fk[0] >= 0:
                        b_by_src[fk[0]].append(pb_id)
                for pa_id in ov0_a:
                    if pa_id in nxt:
                        continue
                    ao = ops_map[pa_id]
                    fk = self._first_dyn_key(ao.x_n[:, -1:], ao.x_o[:, -1:])
                    if fk[0] < 0:
                        continue
                    for pb_id in b_by_src.get(fk[0], ()):
                        if pb_id == pa_id or pb_id in prv:
                            continue
                        bo = ops_map[pb_id]
                        if self._is_row_contiguous_next(ao.x_n, ao.x_o, bo.x_n, bo.x_o):
                            nxt[pa_id] = (pb_id, 0)
                            prv[pb_id] = pa_id
                            break

            # Walk maximal chains (avoiding cycles in nxt and verifying DAG independence)
            visited_chain: Set[int] = set()
            starts = [p for p in sorted(pids) if p in nxt and p not in prv]
            for s in starts:
                if s in visited_chain:
                    continue
                chain: List[Tuple[int, int]] = [(s, 0)]
                visited_chain.add(s)
                cur = s
                while cur in nxt:
                    nb, ov = nxt[cur]
                    if nb in visited_chain:
                        break
                    chain.append((nb, ov))
                    visited_chain.add(nb)
                    cur = nb
                if len(chain) < 2:
                    continue
                chain_pids = [p for p, _ in chain]
                is_mixed = len({levels[p] for p in chain_pids}) > 1
                if is_mixed and merged_count > 0:
                    continue
                if not self._is_group_independent(chain_pids, parents, levels):
                    continue
                # Merge the entire H-strip chain into leader
                leader_pid = chain_pids[0]
                leader = ops_map[leader_pid]
                xs_n = [leader.x_n]
                xs_o = [leader.x_o]
                for p, ov in chain[1:]:
                    co = ops_map[p]
                    xs_n.append(co.x_n[:, ov:])
                    xs_o.append(co.x_o[:, ov:])
                new_xn = np.concatenate(xs_n, axis=1)
                new_xo = np.concatenate(xs_o, axis=1)
                last_op = ops_map[chain_pids[-1]]
                N, _, _, _ = new_xn.shape
                out_w = leader.out_shape[2]
                out_ch = leader.out_shape[3]
                h_tot = sum(ops_map[p].out_shape[1] for p in chain_pids)
                pre_oh_tot = sum(ops_map[p].pre_pool_oh for p in chain_pids)
                self.ops[leader_pid] = IRConv(
                    pid=leader_pid,
                    op_type="conv",
                    out_shape=(N, h_tot, out_w, out_ch),
                    out_bpe=leader.out_bpe,
                    x_n=new_xn,
                    x_o=new_xo,
                    w_c=leader.w_c,
                    scale=leader.scale,
                    bias=leader.bias,
                    w_hash=leader.w_hash,
                    group=leader.group,
                    sh=leader.sh, sw=leader.sw,
                    pt=leader.pt, pb=last_op.pb,
                    pl=leader.pl, pr=leader.pr,
                    pv_raw=leader.pv_raw,
                    if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp,
                    is_1x1=leader.is_1x1, is_fc33=leader.is_fc33,
                    pre_pool_oh=pre_oh_tot, pre_pool_ow=leader.pre_pool_ow,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                row_stride = out_w * out_ch
                h_base = 0
                for p in chain_pids:
                    co = ops_map[p]
                    hi = co.out_shape[1]
                    hb = h_base
                    if p != leader_pid:
                        del self.ops[p]
                    if N == 1:
                        if p != leader_pid:
                            off_add = hb * row_stride
                            remap_specs[p] = (leader_pid, lambda arr, add=off_add: arr + add)
                    else:
                        in_b_stride = hi * row_stride
                        out_b_stride = h_tot * row_stride
                        off_add = hb * row_stride
                        remap_specs[p] = (
                            leader_pid,
                            lambda arr, is_=in_b_stride, os_=out_b_stride, add=off_add: (arr // is_) * os_ + add + (arr % is_),
                        )
                    h_base += hi
                merged_count += len(chain_pids) - 1
                if is_mixed:
                    self._apply_batch_remap(remap_specs, consumers)
                    self.stats["merged_spatial_h"] += merged_count
                    return merged_count

        # Also H-merge MaxPool ops (ov == 0 row-contiguous)
        mp_groups: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRMaxPool):
                N, _, W, C = op.x_n.shape
                mp_groups[(N, W, C, op.lp, op.pp)].append(pid)

        for _, pids in mp_groups.items():
            if len(pids) < 2:
                continue
            ops_map_mp: Dict[int, IRMaxPool] = {p: self.ops[p] for p in pids}  # type: ignore[misc]
            nxt_mp: Dict[int, int] = {}
            prv_mp: Dict[int, int] = {}
            b_by_src_mp: Dict[int, List[int]] = collections.defaultdict(list)
            for pb_id in sorted(pids):
                fk = self._first_dyn_key(ops_map_mp[pb_id].x_n[:, 0:1], ops_map_mp[pb_id].x_o[:, 0:1])
                if fk[0] >= 0:
                    b_by_src_mp[fk[0]].append(pb_id)
            for pa_id in sorted(pids):
                ao = ops_map_mp[pa_id]
                fk = self._first_dyn_key(ao.x_n[:, -1:], ao.x_o[:, -1:])
                if fk[0] < 0:
                    continue
                for pb_id in b_by_src_mp.get(fk[0], ()):
                    if pb_id == pa_id or pb_id in prv_mp:
                        continue
                    bo = ops_map_mp[pb_id]
                    if self._is_row_contiguous_next(ao.x_n, ao.x_o, bo.x_n, bo.x_o):
                        nxt_mp[pa_id] = pb_id
                        prv_mp[pb_id] = pa_id
                        break
            visited_mp: Set[int] = set()
            for s in [p for p in sorted(pids) if p in nxt_mp and p not in prv_mp]:
                if s in visited_mp:
                    continue
                chain_p = [s]
                visited_mp.add(s)
                cur = s
                while cur in nxt_mp and nxt_mp[cur] not in visited_mp:
                    cur = nxt_mp[cur]
                    chain_p.append(cur)
                    visited_mp.add(cur)
                if len(chain_p) < 2:
                    continue
                is_mixed_mp = len({levels[p] for p in chain_p}) > 1
                if is_mixed_mp and merged_count > 0:
                    continue
                if not self._is_group_independent(chain_p, parents, levels):
                    continue
                leader_pid = chain_p[0]
                leader = ops_map_mp[leader_pid]
                N, _, out_w, out_ch = leader.out_shape
                h_tot = sum(ops_map_mp[p].out_shape[1] for p in chain_p)
                self.ops[leader_pid] = IRMaxPool(
                    pid=leader_pid, op_type="maxpool", out_shape=(N, h_tot, out_w, out_ch), out_bpe=1,
                    x_n=np.concatenate([ops_map_mp[p].x_n for p in chain_p], axis=1),
                    x_o=np.concatenate([ops_map_mp[p].x_o for p in chain_p], axis=1),
                    lp=leader.lp, pp=leader.pp,
                )
                row_stride = out_w * out_ch
                h_base = 0
                for p in chain_p:
                    hi = ops_map_mp[p].out_shape[1]
                    hb = h_base
                    if p != leader_pid:
                        del self.ops[p]
                    if N == 1:
                        if p != leader_pid:
                            remap_specs[p] = (leader_pid, lambda arr, add=hb * row_stride: arr + add)
                    else:
                        remap_specs[p] = (
                            leader_pid,
                            lambda arr, is_=hi * row_stride, os_=h_tot * row_stride, add=hb * row_stride: (arr // is_) * os_ + add + (arr % is_),
                        )
                    h_base += hi
                merged_count += len(chain_p) - 1
                if is_mixed_mp:
                    self._apply_batch_remap(remap_specs, consumers)
                    self.stats["merged_spatial_h"] += merged_count
                    return merged_count

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_spatial_h"] += merged_count
        return merged_count

    # --- Merge Pass 5: Spatial W-Tile Merge (Conv & MaxPool) ---

    def _pass_merge_spatial_w(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        conv_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and not op.is_fc33:
                N, H, W, C = op.x_n.shape
                key = (
                    op.w_hash, N, H, C, op.group, op.sh, op.sw, op.pt, op.pb,
                    op.pv_raw, op.if_bit, op.pm, op.out_bit, op.lp, op.pp, op.is_1x1,
                    op.oftr_signed, op.ftr_offset0,
                )
                conv_groups[key].append(pid)

        for _, pids in conv_groups.items():
            if len(pids) < 2:
                continue
            ops_map: Dict[int, IRConv] = {p: self.ops[p] for p in pids}  # type: ignore[misc]
            nxt: Dict[int, Tuple[int, int]] = {}
            prv: Dict[int, int] = {}

            possible_ovs: Set[int] = set()
            for p, o in ops_map.items():
                if o.pr == 0 and (o.pre_pool_ow % o.pp == 0):
                    ov = 0 if o.is_1x1 else (o.x_n.shape[2] - (o.pre_pool_ow * o.sw - o.pl))
                    if ov > 0:
                        possible_ovs.add(ov)

            left_hash: Dict[Tuple[int, bytes], List[int]] = collections.defaultdict(list)
            for ov in possible_ovs:
                for p, o in ops_map.items():
                    if o.pl == 0 and o.x_n.shape[2] >= ov:
                        ln = o.x_n[:, :, :ov]
                        if np.any(ln >= 0):
                            h = hashlib.blake2b(ln.tobytes() + o.x_o[:, :, :ov].tobytes(), digest_size=16).digest()
                            left_hash[(ov, h)].append(p)

            for p in sorted(pids):
                o = ops_map[p]
                if o.pr != 0 or (o.pre_pool_ow % o.pp != 0):
                    continue
                ov = 0 if o.is_1x1 else (o.x_n.shape[2] - (o.pre_pool_ow * o.sw - o.pl))
                if ov <= 0 or ov > o.x_n.shape[2]:
                    continue
                rn = o.x_n[:, :, -ov:]
                if not np.any(rn >= 0):
                    continue
                h = hashlib.blake2b(rn.tobytes() + o.x_o[:, :, -ov:].tobytes(), digest_size=16).digest()
                for cand in left_hash.get((ov, h), ()):
                    if cand == p or cand in prv:
                        continue
                    co = ops_map[cand]
                    if np.array_equal(rn, co.x_n[:, :, :ov]) and np.array_equal(o.x_o[:, :, -ov:], co.x_o[:, :, :ov]):
                        nxt[p] = (cand, ov)
                        prv[cand] = p
                        break

            # Column-contiguous matching for ov == 0
            ov0_a = [
                p for p in sorted(pids)
                if p not in nxt
                and ops_map[p].pr == 0
                and (ops_map[p].pre_pool_ow % ops_map[p].pp == 0)
                and (0 if ops_map[p].is_1x1 else (ops_map[p].x_n.shape[2] - (ops_map[p].pre_pool_ow * ops_map[p].sw - ops_map[p].pl))) == 0
            ]
            ov0_b = [p for p in sorted(pids) if p not in prv and ops_map[p].pl == 0]
            if ov0_a and ov0_b:
                for pa_id in ov0_a:
                    ao = ops_map[pa_id]
                    for pb_id in ov0_b:
                        if pb_id == pa_id or pb_id in prv:
                            continue
                        bo = ops_map[pb_id]
                        if self._is_col_contiguous_next(ao.x_n, ao.x_o, bo.x_n, bo.x_o):
                            nxt[pa_id] = (pb_id, 0)
                            prv[pb_id] = pa_id
                            break

            visited_chain: Set[int] = set()
            for s in [p for p in sorted(pids) if p in nxt and p not in prv]:
                if s in visited_chain:
                    continue
                chain: List[Tuple[int, int]] = [(s, 0)]
                visited_chain.add(s)
                cur = s
                while cur in nxt:
                    nb, ov = nxt[cur]
                    if nb in visited_chain:
                        break
                    chain.append((nb, ov))
                    visited_chain.add(nb)
                    cur = nb
                if len(chain) < 2:
                    continue
                chain_pids = [p for p, _ in chain]
                is_mixed_w = len({levels[p] for p in chain_pids}) > 1
                if is_mixed_w and merged_count > 0:
                    continue
                if not self._is_group_independent(chain_pids, parents, levels):
                    continue
                leader_pid = chain_pids[0]
                leader = ops_map[leader_pid]
                new_xn = np.concatenate([leader.x_n] + [ops_map[p].x_n[:, :, ov:] for p, ov in chain[1:]], axis=2)
                new_xo = np.concatenate([leader.x_o] + [ops_map[p].x_o[:, :, ov:] for p, ov in chain[1:]], axis=2)
                last_op = ops_map[chain_pids[-1]]
                N, out_h, _, out_ch = leader.out_shape
                w_tot = sum(ops_map[p].out_shape[2] for p in chain_pids)
                pre_ow_tot = sum(ops_map[p].pre_pool_ow for p in chain_pids)
                self.ops[leader_pid] = IRConv(
                    pid=leader_pid,
                    op_type="conv",
                    out_shape=(N, out_h, w_tot, out_ch),
                    out_bpe=leader.out_bpe,
                    x_n=new_xn, x_o=new_xo,
                    w_c=leader.w_c, scale=leader.scale, bias=leader.bias, w_hash=leader.w_hash,
                    group=leader.group, sh=leader.sh, sw=leader.sw,
                    pt=leader.pt, pb=leader.pb, pl=leader.pl, pr=last_op.pr,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp, is_1x1=leader.is_1x1, is_fc33=leader.is_fc33,
                    pre_pool_oh=leader.pre_pool_oh, pre_pool_ow=pre_ow_tot,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                w_base = 0
                for p in chain_pids:
                    wi = ops_map[p].out_shape[2]
                    wb = w_base
                    if p != leader_pid:
                        del self.ops[p]
                    in_rs = wi * out_ch
                    out_rs = w_tot * out_ch
                    w_add = wb * out_ch
                    remap_specs[p] = (
                        leader_pid,
                        lambda arr, irs=in_rs, ors=out_rs, add=w_add: (arr // irs) * ors + add + (arr % irs),
                    )
                    w_base += wi
                merged_count += len(chain_pids) - 1
                if is_mixed_w:
                    self._apply_batch_remap(remap_specs, consumers)
                    self.stats["merged_spatial_w"] += merged_count
                    return merged_count

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_spatial_w"] += merged_count
        return merged_count

    # --- Merge Pass 6: OC-Split Merge (identical inputs -> concat output channels) ---

    def _infer_channel_order(self, pids: List[int], consumers: Dict[int, Set[int]]) -> List[int]:
        """Order OC-split PIDs to match downstream consumer channel order (fallback: PID order)."""
        pset = set(pids)
        # Look for a downstream Conv/MaxPool that reads multiple PIDs from pset at the same pixel
        for p in pids:
            for cid in consumers.get(p, ()):
                if cid < 0 or cid not in self.ops:
                    continue
                cop = self.ops[cid]
                if isinstance(cop, (IRConv, IRMaxPool)) and cop.x_n.ndim == 4:
                    # Inspect channel vector at middle pixel
                    _, H, W, C = cop.x_n.shape
                    cvec = cop.x_n[0, H // 2, W // 2, :]
                    seen: List[int] = []
                    seen_s: Set[int] = set()
                    for v in cvec:
                        vi = int(v)
                        if vi in pset and vi not in seen_s:
                            seen.append(vi)
                            seen_s.add(vi)
                    if len(seen) == len(pids):
                        return seen
        return sorted(pids)

    def _pass_merge_oc_split(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        # Group Conv ops by input hash and geometry/post-op with group == 1
        # (for group > 1, output channels would interleave across groups).
        groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and op.group == 1:
                ih = hashlib.blake2b(op.x_n.tobytes() + op.x_o.tobytes(), digest_size=16).digest()
                key = (
                    op.x_n.shape, ih, op.sh, op.sw, op.pt, op.pb, op.pl, op.pr,
                    op.pv_raw, op.if_bit, op.pm, op.out_bit, op.lp, op.pp, op.is_1x1, op.is_fc33,
                    op.oftr_signed, op.ftr_offset0,
                )
                groups[key].append(pid)

        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        for _, pids in groups.items():
            if len(pids) < 2:
                continue
            # Verify exact array equality (guard against any hash collision)
            buckets: List[List[int]] = []
            for p in pids:
                op: IRConv = self.ops[p]  # type: ignore[assignment]
                placed = False
                for b in buckets:
                    ref: IRConv = self.ops[b[0]]  # type: ignore[assignment]
                    if np.array_equal(op.x_n, ref.x_n) and np.array_equal(op.x_o, ref.x_o):
                        b.append(p)
                        placed = True
                        break
                if not placed:
                    buckets.append([p])

            for b in buckets:
                if len(b) < 2:
                    continue
                ordered = self._infer_channel_order(b, consumers)
                ops_g: List[IRConv] = [self.ops[p] for p in ordered]  # type: ignore[misc]
                leader = ops_g[0]
                N, out_h, out_w, _ = leader.out_shape
                c_tot = sum(o.out_shape[3] for o in ops_g)
                new_op = IRConv(
                    pid=leader.pid,
                    op_type="conv",
                    out_shape=(N, out_h, out_w, c_tot),
                    out_bpe=leader.out_bpe,
                    x_n=leader.x_n,
                    x_o=leader.x_o,
                    w_c=np.concatenate([o.w_c for o in ops_g], axis=0),
                    scale=np.concatenate([o.scale for o in ops_g], axis=0),
                    bias=np.concatenate([o.bias for o in ops_g], axis=0),
                    group=1,
                    sh=leader.sh, sw=leader.sw,
                    pt=leader.pt, pb=leader.pb, pl=leader.pl, pr=leader.pr,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp, is_1x1=leader.is_1x1, is_fc33=leader.is_fc33,
                    pre_pool_oh=leader.pre_pool_oh, pre_pool_ow=leader.pre_pool_ow,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                new_op.recompute_w_hash()
                self.ops[leader.pid] = new_op
                c_base = 0
                for o in ops_g:
                    ci = o.out_shape[3]
                    cb = c_base
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                    remap_specs[o.pid] = (
                        leader.pid,
                        lambda arr, c_i=ci, c_b=cb, c_t=c_tot: (arr // c_i) * c_t + c_b + (arr % c_i),
                    )
                    c_base += ci
                merged_count += len(ops_g) - 1

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_oc_split"] += merged_count
        return merged_count

    # --- Merge Pass 7: Group / Depthwise & MaxPool Channel-Concat Merge ---

    def _is_ch_contiguous_next(self, a_n: np.ndarray, a_o: np.ndarray, b_n: np.ndarray, b_o: np.ndarray) -> bool:
        """Return True iff `b`'s channels immediately follow `a`'s channels at every dynamic pixel."""
        if a_n.shape[:3] != b_n.shape[:3]:
            return False
        la_n, la_o = a_n[:, :, :, -1], a_o[:, :, :, -1]
        fb_n, fb_o = b_n[:, :, :, 0], b_o[:, :, :, 0]
        dyn = (la_n >= 0) & (fb_n >= 0)
        if not np.any(dyn):
            return False
        return bool(np.array_equal(la_n[dyn], fb_n[dyn]) and np.all(fb_o[dyn] == la_o[dyn] + 1))

    def _pass_merge_group_ch(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        # 1. Conv Group-Merge (depthwise / grouped channel-adjacent tiles)
        conv_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and not op.is_fc33 and not op.is_1x1:
                N, H, W, C = op.x_n.shape
                if H == 1 and W == 1:
                    continue
                cg = C // op.group
                ocg = op.out_shape[3] // op.group
                key = (
                    N, H, W, cg, ocg, op.w_c.shape[2], op.w_c.shape[3],
                    op.sh, op.sw, op.pt, op.pb, op.pl, op.pr, op.pv_raw,
                    op.if_bit, op.pm, op.out_bit, op.lp, op.pp, op.is_1x1,
                    op.oftr_signed, op.ftr_offset0,
                )
                conv_groups[key].append(pid)

        for _, pids in conv_groups.items():
            if len(pids) < 2:
                continue
            ops_map: Dict[int, IRConv] = {p: self.ops[p] for p in pids}  # type: ignore[misc]
            nxt: Dict[int, int] = {}
            prv: Dict[int, int] = {}

            # Index by (first_dyn_nid, first_dyn_off) of channel 0 for O(1) lookup
            b_by_first: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
            for pb_id in sorted(pids):
                bo = ops_map[pb_id]
                fk = self._first_dyn_key(bo.x_n[:, :, :, 0:1], bo.x_o[:, :, :, 0:1])
                if fk[0] >= 0:
                    b_by_first[fk].append(pb_id)

            for pa_id in sorted(pids):
                ao = ops_map[pa_id]
                fk = self._first_dyn_key(ao.x_n[:, :, :, -1:], ao.x_o[:, :, :, -1:])
                if fk[0] < 0:
                    continue
                target_fk = (fk[0], fk[1] + 1)
                for pb_id in b_by_first.get(target_fk, ()):
                    if pb_id == pa_id or pb_id in prv:
                        continue
                    bo = ops_map[pb_id]
                    if ao.w_hash != bo.w_hash and self._is_ch_contiguous_next(ao.x_n, ao.x_o, bo.x_n, bo.x_o):
                        nxt[pa_id] = pb_id
                        prv[pb_id] = pa_id
                        break

            visited: Set[int] = set()
            for s in [p for p in sorted(pids) if p in nxt and p not in prv]:
                if s in visited:
                    continue
                chain = [s]
                visited.add(s)
                cur = s
                while cur in nxt and nxt[cur] not in visited:
                    cur = nxt[cur]
                    chain.append(cur)
                    visited.add(cur)
                if len(chain) < 2:
                    continue
                is_mixed_gc = len({levels[p] for p in chain}) > 1
                if is_mixed_gc and merged_count > 0:
                    continue
                if not self._is_group_independent(chain, parents, levels):
                    continue
                ops_g = [ops_map[p] for p in chain]
                leader = ops_g[0]
                N, out_h, out_w, _ = leader.out_shape
                c_tot = sum(o.out_shape[3] for o in ops_g)
                g_tot = sum(o.group for o in ops_g)
                new_op = IRConv(
                    pid=leader.pid,
                    op_type="conv",
                    out_shape=(N, out_h, out_w, c_tot),
                    out_bpe=leader.out_bpe,
                    x_n=np.concatenate([o.x_n for o in ops_g], axis=3),
                    x_o=np.concatenate([o.x_o for o in ops_g], axis=3),
                    w_c=np.concatenate([o.w_c for o in ops_g], axis=0),
                    scale=np.concatenate([o.scale for o in ops_g], axis=0),
                    bias=np.concatenate([o.bias for o in ops_g], axis=0),
                    group=g_tot,
                    sh=leader.sh, sw=leader.sw,
                    pt=leader.pt, pb=leader.pb, pl=leader.pl, pr=leader.pr,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp, is_1x1=leader.is_1x1, is_fc33=leader.is_fc33,
                    pre_pool_oh=leader.pre_pool_oh, pre_pool_ow=leader.pre_pool_ow,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                new_op.recompute_w_hash()
                self.ops[leader.pid] = new_op
                c_base = 0
                for o in ops_g:
                    ci = o.out_shape[3]
                    cb = c_base
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                    remap_specs[o.pid] = (
                        leader.pid,
                        lambda arr, c_i=ci, c_b=cb, c_t=c_tot: (arr // c_i) * c_t + c_b + (arr % c_i),
                    )
                    c_base += ci
                merged_count += len(ops_g) - 1
                if is_mixed_gc:
                    self._apply_batch_remap(remap_specs, consumers)
                    self.stats["merged_group_ch"] += merged_count
                    return merged_count

        # 2. MaxPool channel-concat merge (e.g. 64+64 -> 128 channels)
        mp_groups: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRMaxPool):
                N, H, W, _ = op.x_n.shape
                mp_groups[(N, H, W, op.lp, op.pp)].append(pid)

        for _, pids in mp_groups.items():
            if len(pids) < 2:
                continue
            ops_map_mp: Dict[int, IRMaxPool] = {p: self.ops[p] for p in pids}  # type: ignore[misc]
            nxt_mp: Dict[int, int] = {}
            prv_mp: Dict[int, int] = {}
            b_by_first_mp: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
            for pb_id in sorted(pids):
                bo = ops_map_mp[pb_id]
                fk = self._first_dyn_key(bo.x_n[:, :, :, 0:1], bo.x_o[:, :, :, 0:1])
                if fk[0] >= 0:
                    b_by_first_mp[fk].append(pb_id)
            for pa_id in sorted(pids):
                ao = ops_map_mp[pa_id]
                fk = self._first_dyn_key(ao.x_n[:, :, :, -1:], ao.x_o[:, :, :, -1:])
                if fk[0] < 0:
                    continue
                for pb_id in b_by_first_mp.get((fk[0], fk[1] + 1), ()):
                    if pb_id == pa_id or pb_id in prv_mp:
                        continue
                    bo = ops_map_mp[pb_id]
                    if self._is_ch_contiguous_next(ao.x_n, ao.x_o, bo.x_n, bo.x_o):
                        nxt_mp[pa_id] = pb_id
                        prv_mp[pb_id] = pa_id
                        break
            visited_mp: Set[int] = set()
            for s in [p for p in sorted(pids) if p in nxt_mp and p not in prv_mp]:
                if s in visited_mp:
                    continue
                chain = [s]
                visited_mp.add(s)
                cur = s
                while cur in nxt_mp and nxt_mp[cur] not in visited_mp:
                    cur = nxt_mp[cur]
                    chain.append(cur)
                    visited_mp.add(cur)
                if len(chain) < 2:
                    continue
                is_mixed_gm = len({levels[p] for p in chain}) > 1
                if is_mixed_gm and merged_count > 0:
                    continue
                if not self._is_group_independent(chain, parents, levels):
                    continue
                ops_g_mp = [ops_map_mp[p] for p in chain]
                leader = ops_g_mp[0]
                N, out_h, out_w, _ = leader.out_shape
                c_tot = sum(o.out_shape[3] for o in ops_g_mp)
                self.ops[leader.pid] = IRMaxPool(
                    pid=leader.pid, op_type="maxpool", out_shape=(N, out_h, out_w, c_tot), out_bpe=1,
                    x_n=np.concatenate([o.x_n for o in ops_g_mp], axis=3),
                    x_o=np.concatenate([o.x_o for o in ops_g_mp], axis=3),
                    lp=leader.lp, pp=leader.pp,
                )
                c_base = 0
                for o in ops_g_mp:
                    ci = o.out_shape[3]
                    cb = c_base
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                    remap_specs[o.pid] = (
                        leader.pid,
                        lambda arr, c_i=ci, c_b=cb, c_t=c_tot: (arr // c_i) * c_t + c_b + (arr % c_i),
                    )
                    c_base += ci
                merged_count += len(ops_g_mp) - 1
                if is_mixed_gm:
                    self._apply_batch_remap(remap_specs, consumers)
                    self.stats["merged_group_ch"] += merged_count
                    return merged_count

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_group_ch"] += merged_count
        return merged_count

    # --- Merge Pass 8: Batch-N Merge & Residual FC33 / 1x1 H-Merge ---

    def _pass_merge_batch_and_fc33(
        self,
        parents: Dict[int, Set[int]],
        consumers: Dict[int, Set[int]],
        levels: Dict[int, int],
    ) -> int:
        remap_specs: Dict[int, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {}
        merged_count = 0

        # 1. Batch-N merge for identical-weight same-(H,W,C) Convs (e.g., 4/10/25 dynamic batches)
        n_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and not op.is_fc33:
                _, H, W, C = op.x_n.shape
                key = (
                    op.w_hash, H, W, C, op.group, op.sh, op.sw, op.pt, op.pb, op.pl, op.pr,
                    op.pv_raw, op.if_bit, op.pm, op.out_bit, op.lp, op.pp, op.is_1x1,
                    op.oftr_signed, op.ftr_offset0,
                )
                n_groups[key].append(pid)

        for _, pids in n_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g: List[IRConv] = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                _, out_h, out_w, out_ch = leader.out_shape
                n_tot = sum(o.out_shape[0] for o in ops_g)
                self.ops[leader.pid] = IRConv(
                    pid=leader.pid,
                    op_type="conv",
                    out_shape=(n_tot, out_h, out_w, out_ch),
                    out_bpe=leader.out_bpe,
                    x_n=np.concatenate([o.x_n for o in ops_g], axis=0),
                    x_o=np.concatenate([o.x_o for o in ops_g], axis=0),
                    w_c=leader.w_c, scale=leader.scale, bias=leader.bias, w_hash=leader.w_hash,
                    group=leader.group, sh=leader.sh, sw=leader.sw,
                    pt=leader.pt, pb=leader.pb, pl=leader.pl, pr=leader.pr,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp, is_1x1=leader.is_1x1, is_fc33=leader.is_fc33,
                    pre_pool_oh=leader.pre_pool_oh, pre_pool_ow=leader.pre_pool_ow,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        remap_specs[o.pid] = (leader.pid, lambda arr, add=base: arr + add)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        # 2. Batch-N merge for identical-(H,W,C,lp,pp) MaxPools
        mp_groups: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRMaxPool):
                _, H, W, C = op.x_n.shape
                mp_groups[(H, W, C, op.lp, op.pp)].append(pid)

        for _, pids in mp_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g_mp: List[IRMaxPool] = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g_mp[0]
                _, out_h, out_w, out_ch = leader.out_shape
                n_tot = sum(o.out_shape[0] for o in ops_g_mp)
                self.ops[leader.pid] = IRMaxPool(
                    pid=leader.pid, op_type="maxpool", out_shape=(n_tot, out_h, out_w, out_ch), out_bpe=1,
                    x_n=np.concatenate([o.x_n for o in ops_g_mp], axis=0),
                    x_o=np.concatenate([o.x_o for o in ops_g_mp], axis=0),
                    lp=leader.lp, pp=leader.pp,
                )
                base = 0
                for o in ops_g_mp:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        remap_specs[o.pid] = (leader.pid, lambda arr, add=base: arr + add)
                    base += o.out_len
                merged_count += len(ops_g_mp) - 1

        # 3. Residual FC33 H-merge (all independent FC33 tiles with same weight hash -> 1 FC33)
        # Note: FC33 has N=bh, H=3*(out_lc//bh), W=3, sh=3, sw=3, pad=0, so flattening (N, H, 3, C)
        # into (1, N*H, 3, C) preserves exact 1D row-major output layout (out_lc, 1, out_ch)
        fc_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if isinstance(op, IRConv) and op.is_fc33:
                _, _, W, C = op.x_n.shape
                key = (
                    op.w_hash, W, C, op.group, op.if_bit, op.pm, op.out_bit, op.lp, op.pp,
                    op.oftr_signed, op.ftr_offset0,
                )
                fc_groups[key].append(pid)

        for _, pids in fc_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                _, _, W, C = leader.x_n.shape
                out_ch = leader.out_shape[3]
                # Flatten each op's (N_i, H_i, 3, C) -> (1, N_i*H_i, 3, C)
                new_xn = np.concatenate([o.x_n.reshape(1, -1, W, C) for o in ops_g], axis=1)
                new_xo = np.concatenate([o.x_o.reshape(1, -1, W, C) for o in ops_g], axis=1)
                tot_lc = sum(o.out_shape[0] * o.out_shape[1] for o in ops_g)
                self.ops[leader.pid] = IRConv(
                    pid=leader.pid,
                    op_type="conv",
                    out_shape=(1, tot_lc, 1, out_ch),
                    out_bpe=leader.out_bpe,
                    x_n=new_xn, x_o=new_xo,
                    w_c=leader.w_c, scale=leader.scale, bias=leader.bias, w_hash=leader.w_hash,
                    group=leader.group, sh=3, sw=3, pt=0, pb=0, pl=0, pr=0,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=leader.lp, pp=leader.pp, is_1x1=False, is_fc33=True,
                    pre_pool_oh=tot_lc, pre_pool_ow=1,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        remap_specs[o.pid] = (leader.pid, lambda arr, add=base: arr + add)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        # 4. Also merge independent 1x1 convs (including lowered FC33) sharing exact weight & W,C even if N/H differ
        touched_pids = set(remap_specs.keys()) | {v[0] for v in remap_specs.values()}
        c1_groups: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for pid, op in self.ops.items():
            if pid in touched_pids:
                continue
            if isinstance(op, IRConv) and op.is_1x1 and op.lp == 1 and op.pp == 1:
                _, _, W, C = op.x_n.shape
                key = (
                    op.w_hash, W, C, op.group, op.if_bit, op.pm, op.out_bit,
                    op.oftr_signed, op.ftr_offset0,
                )
                c1_groups[key].append(pid)

        for _, pids in c1_groups.items():
            if len(pids) < 2:
                continue
            for grp in self._filter_independent_subset(pids, parents, levels):
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda p: (self._first_dyn_key(self.ops[p].x_n, self.ops[p].x_o), p))  # type: ignore[attr-defined]
                ops_g = [self.ops[p] for p in grp]  # type: ignore[misc]
                leader = ops_g[0]
                _, _, W, C = leader.x_n.shape
                _, _, out_w, out_ch = leader.out_shape
                h_tot = sum(o.out_shape[0] * o.out_shape[1] for o in ops_g)
                self.ops[leader.pid] = IRConv(
                    pid=leader.pid,
                    op_type="conv",
                    out_shape=(1, h_tot, out_w, out_ch),
                    out_bpe=leader.out_bpe,
                    x_n=np.concatenate([o.x_n.reshape(1, -1, W, C) for o in ops_g], axis=1),
                    x_o=np.concatenate([o.x_o.reshape(1, -1, W, C) for o in ops_g], axis=1),
                    w_c=leader.w_c, scale=leader.scale, bias=leader.bias, w_hash=leader.w_hash,
                    group=leader.group, sh=1, sw=1, pt=0, pb=0, pl=0, pr=0,
                    pv_raw=leader.pv_raw, if_bit=leader.if_bit, pm=leader.pm, out_bit=leader.out_bit,
                    lp=1, pp=1, is_1x1=True, is_fc33=False,
                    pre_pool_oh=h_tot, pre_pool_ow=out_w,
                    oftr_signed=leader.oftr_signed, ftr_offset0=leader.ftr_offset0,
                )
                base = 0
                for o in ops_g:
                    if o.pid != leader.pid:
                        del self.ops[o.pid]
                        remap_specs[o.pid] = (leader.pid, lambda arr, add=base: arr + add)
                    base += o.out_len
                merged_count += len(ops_g) - 1

        if remap_specs:
            self._apply_batch_remap(remap_specs, consumers)
            self.stats["merged_batch_and_fc33"] += merged_count
        return merged_count

    def _prune_dead_ir_ops(self) -> None:
        live: Set[int] = set()
        stack: List[int] = []
        for out in self.outputs:
            for v in np.unique(out.nids):
                vi = int(v)
                if vi >= 0 and vi not in live:
                    live.add(vi)
                    stack.append(vi)
        # Always keep IRInput nodes so graph signature matches original.joint exactly
        for pid, op in self.ops.items():
            if isinstance(op, IRInput) and pid not in live:
                live.add(pid)
        while stack:
            cur = stack.pop()
            op = self.ops.get(cur)
            if op is None:
                continue
            for p in op.src_pids():
                if p not in live:
                    live.add(p)
                    stack.append(p)
        dead = [pid for pid in self.ops if pid not in live]
        for pid in dead:
            del self.ops[pid]
        self.stats["pruned_dead_ir_ops"] += len(dead)

    def _run_merge_fixed_point(self) -> None:
        """Run iterative topological IR tile merging to a fixed point."""
        self._prune_dead_ir_ops()
        for outer_iter in range(64):
            outer_changed = 0
            # Inner spatial + channel + SubIP fixed-point loop (before Batch-N merge)
            for inner_iter in range(64):
                inner_changed = 0
                for pass_fn in (
                    self._pass_merge_yuv_ccm,
                    self._pass_merge_fma,
                    self._pass_merge_misc_subips,
                    self._pass_merge_spatial_h,
                    self._pass_merge_spatial_w,
                    self._pass_merge_oc_split,
                    self._pass_merge_group_ch,
                ):
                    parents, consumers, levels = self._build_dag_info()
                    n = pass_fn(parents, consumers, levels)
                    inner_changed += n
                    outer_changed += n
                if inner_changed == 0:
                    break
            # Batch-N + residual FC33 / 1x1 H-merge
            parents, consumers, levels = self._build_dag_info()
            nb = self._pass_merge_batch_and_fc33(parents, consumers, levels)
            outer_changed += nb
            if outer_changed == 0:
                break
        self._prune_dead_ir_ops()

    # Phase 3: Structured N-D Provenance Assembly & ONNX Emission

    def _uid(self, prefix: str) -> str:
        self._op_seq += 1
        return f"{prefix}_{self._op_seq}"

    def _add_init_dedup(self, prefix: str, arr: np.ndarray) -> str:
        """Add an ONNX initializer with content-hash deduplication."""
        a = np.ascontiguousarray(arr)
        t = numpy_helper.from_array(a)
        raw = a.tobytes()
        h = hashlib.blake2b(raw, digest_size=16).digest()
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

    def _const_i64_scalar(self, val: int) -> str:
        return self._add_init_dedup("ci64s", np.asarray(int(val), dtype=np.int64))

    def _const_i32_scalar(self, val: int) -> str:
        return self._add_init_dedup("ci32s", np.asarray(int(val), dtype=np.int32))

    def _const_u8_scalar(self, val: int) -> str:
        return self._add_init_dedup("cu8", np.asarray(int(val) & 0xFF, dtype=np.uint8))

    def _const_f32_scalar(self, val: float) -> str:
        return self._add_init_dedup("cf32", np.asarray(val, dtype=np.float32))

    def _emit_reshape(self, inp: str, shape: Sequence[int]) -> str:
        out = self._uid("reshape")
        self.nodes.append(helper.make_node("Reshape", [inp, self._const_i64(shape)], [out]))
        return out

    def _get_prod_reshaped(self, pid: int, shape: Tuple[int, ...]) -> str:
        pname, plen, _ = self._emitted_flat[pid]
        if len(shape) == 1 and shape[0] == plen:
            return pname
        key = (pid, shape)
        cached = self._reshaped_cache.get(key)
        if cached is not None:
            return cached
        out = self._emit_reshape(pname, shape)
        self._reshaped_cache[key] = out
        return out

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
        """Attempt exact N-D affine `Reshape` + `Slice` + `Transpose` + `Expand` for single-pid `offs`."""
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

        # Verify exact affine formula across all elements
        pred = np.full(S, base, dtype=np.int64)
        for j in range(k):
            if S[j] > 1 and strides[j] != 0:
                sh_b = [1] * k
                sh_b[j] = S[j]
                pred = pred + (np.arange(S[j], dtype=np.int64) * strides[j]).reshape(sh_b)
        if not np.array_equal(offs, pred):
            return None

        pname, plen, pshape = self._emitted_flat[pid]
        # Separate active axes (S[j] > 1 and strides[j] != 0) from broadcast axes (S[j] > 1 and strides[j] == 0)
        active = [(j, S[j], strides[j]) for j in range(k) if S[j] > 1 and strides[j] != 0]
        has_bcast = any(S[j] > 1 and strides[j] == 0 for j in range(k))

        # Case 0: All broadcast (single scalar element repeated)
        if not active:
            sl = self._emit_slice_1d(pname, base, base + 1)
            if S == (1,):
                return sl
            out = self._uid("expand")
            self.nodes.append(helper.make_node("Expand", [sl, self._const_i64(S)], [out]))
            return out

        # All active strides must be positive (can extend to negative if ever needed)
        if any(st <= 0 for _, _, st in active):
            return None

        # Case 1: Single active axis -> direct 1D strided Slice
        if len(active) == 1:
            aj, aL, aS = active[0]
            end = base + (aL - 1) * aS + 1
            if base < 0 or end > plen:
                return None
            sl = self._emit_slice_1d(pname, base, end, aS)
            if not has_bcast:
                return sl if S == (aL,) else self._emit_reshape(sl, S)
            bshape = [aL if j == aj else 1 for j in range(k)]
            r = self._emit_reshape(sl, bshape)
            out = self._uid("expand")
            self.nodes.append(helper.make_node("Expand", [r, self._const_i64(S)], [out]))
            return out

        # Helper to finalize an active tensor (shape `[S[j] for j in active_order]`) to full `S`
        def finalize(t_name: str, cur_axes: List[int]) -> str:
            # Permute cur_axes into ascending order of original axis index j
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

        # Method A: Match against producer's native `pshape` strides
        def try_pshape(cand_shape: Tuple[int, ...]) -> Optional[str]:
            q = len(cand_shape)
            # Compute native strides
            ps = [1] * q
            for i in range(q - 2, -1, -1):
                ps[i] = ps[i + 1] * cand_shape[i + 1]
            # Decode `base` into coordinates
            rem = base
            coords = [0] * q
            for i in range(q):
                coords[i] = rem // ps[i]
                rem %= ps[i]
            # Map each active axis to a DISTINCT producer dim `p_ax`
            used_p: Dict[int, Tuple[int, int, int]] = {}  # p_ax -> (orig_j, L, step)
            for aj, aL, aS in active:
                # Find the outermost (smallest index) producer dim with cand_shape[p]>1 whose stride divides aS
                # and stays in-bounds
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
            # Emit Reshape(pname, cand_shape) + single multi-axis Slice
            x_nd = self._get_prod_reshaped(pid, cand_shape)
            starts, ends, axes, steps = [], [], [], []
            out_axes_order: List[int] = []
            for p_ax in range(q):
                if p_ax in used_p:
                    aj, aL, step = used_p[p_ax]
                    s0 = coords[p_ax]
                    e0 = s0 + (aL - 1) * step + 1
                    if s0 != 0 or e0 != cand_shape[p_ax] or step != 1:
                        starts.append(s0)
                        ends.append(e0)
                        axes.append(p_ax)
                        steps.append(step)
                    out_axes_order.append(aj)
                else:
                    if cand_shape[p_ax] > 1:
                        starts.append(coords[p_ax])
                        ends.append(coords[p_ax] + 1)
                        axes.append(p_ax)
                        steps.append(1)
            cur = x_nd
            if axes:
                sl = self._uid("slice_nd")
                if all(st == 1 for st in steps):
                    self.nodes.append(
                        helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes)], [sl])
                    )
                else:
                    self.nodes.append(
                        helper.make_node(
                            "Slice",
                            [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes), self._const_i64(steps)],
                            [sl],
                        )
                    )
                cur = sl
            # Drop singleton non-active axes so shape matches `[S[j] for j in out_axes_order]`
            active_shape = tuple(S[j] for j in out_axes_order)
            cur = self._emit_reshape(cur, active_shape)
            return finalize(cur, out_axes_order)

        if len(pshape) >= 2:
            res = try_pshape(pshape)
            if res is not None:
                return res

        # Method B: Pure nested stride factorization (works even on 1D inputs or reshaped dims like FC33)
        # Sort active axes by descending stride
        act_sorted = sorted(active, key=lambda t: -t[2])
        # Build nested virtual shape from outer stride down to inner stride
        # Condition: each S_r is divisible by S_{r+1}, and (L_{r+1}-1)*S_{r+1} < S_r
        s_list = [t[2] for t in act_sorted]
        l_list = [t[1] for t in act_sorted]
        j_list = [t[0] for t in act_sorted]
        ok = True
        for r in range(len(act_sorted) - 1):
            if s_list[r] % s_list[r + 1] != 0 or l_list[r + 1] * s_list[r + 1] > s_list[r]:
                ok = False
                break
        if ok:
            # Construct virtual dimensions [outer_dim, s_0//s_1, s_1//s_2, ..., s_{m-2}//s_{m-1}, s_{m-1}]
            s0 = s_list[0]
            need_end = base + l_list[0] * s0
            # First try zero-pad native pshape when plen % s0 == 0 and need_end > plen
            if need_end > plen and plen % s0 == 0:
                vshape_p = [plen // s0]
                for r in range(len(act_sorted) - 1):
                    vshape_p.append(s_list[r] // s_list[r + 1])
                if s_list[-1] > 1:
                    vshape_p.append(s_list[-1])
                res = try_pshape(tuple(vshape_p))
                if res is not None:
                    return res
            # Otherwise slice [base : min(need_end, plen)] (+ right-pad unused tail < s0 if needed)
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
                        helper.make_node(
                            "Pad",
                            [t_sl, self._const_i64([0, pad_r]), self._const_f32_scalar(0.0)],
                            [t_flat],
                            mode="constant",
                        )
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
                        starts.append(0)
                        ends.append(l_list[r])
                        axes.append(r)
                if s_list[-1] > 1:
                    starts.append(0)
                    ends.append(1)
                    axes.append(len(vshape) - 1)
                if axes:
                    sl = self._uid("slice_nd")
                    self.nodes.append(
                        helper.make_node("Slice", [cur, self._const_i64(starts), self._const_i64(ends), self._const_i64(axes)], [sl])
                    )
                    cur = sl
                cur = self._emit_reshape(cur, tuple(l_list))
                return finalize(cur, j_list)

        # Method C: Overlapping sliding-window split along an inner axis (e.g., SpaceToDepth C=16 with S_w=8)
        # If there is an axis whose stride is smaller than a larger-size inner axis, split that axis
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

    def _try_block_repeat(self, nids: np.ndarray, offs: np.ndarray, depth: int) -> Optional[str]:
        """Detect 1D or N-D nearest-neighbor / broadcast block repeats to avoid gather indices"""
        S = nids.shape
        k = len(S)
        # 1D block repeat (e.g. [0,1,2,3, 0,1,2,3, 4,5,6,7, 4,5,6,7] in FMA Softmax broadcast)
        if k == 1:
            n_el = S[0]
            if n_el < 64:
                return None
            for blk in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                if n_el % (2 * blk) == 0:
                    nm = nids.reshape(-1, 2, blk)
                    om = offs.reshape(-1, 2, blk)
                    if np.array_equal(nm[:, 0], nm[:, 1]) and np.array_equal(om[:, 0], om[:, 1]):
                        core = self._assemble_nd(nm[:, 0], om[:, 0], depth + 1)
                        n_grp = n_el // (2 * blk)
                        r1 = self._emit_reshape(core, [n_grp, 1, blk])
                        ex = self._uid("rep1d_exp")
                        self.nodes.append(helper.make_node("Expand", [r1, self._const_i64([n_grp, 2, blk])], [ex]))
                        return self._emit_reshape(ex, [n_el])
            return None
        # Check axes (typically H, W) with size >= 2 and divisible by 2
        rep_factors = [1] * k
        found = False
        cur_n, cur_o = nids, offs
        for ax in range(k):
            d = S[ax]
            if d >= 2 and d % 2 == 0:
                # Check if pairs along `ax` are identical (e.g. 2x repeat, or 4x)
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
        # Assemble the downsampled core tensor, then Expand along repeated axes
        core = self._assemble_nd(cur_n, cur_o, depth + 1)
        # Reshape (d0, ..., d_k) -> insert 1 after each repeated axis -> Expand -> Reshape back to S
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

    def _assemble_nd(self, nids: np.ndarray, offs: np.ndarray, depth: int = 0) -> str:
        """Assemble a `float32` ONNX tensor of exact shape `nids.shape` from canonical element tags."""
        S = nids.shape
        n_el = nids.size
        assert n_el > 0
        flat_n = nids.reshape(-1)
        flat_o = offs.reshape(-1)

        # Rule 0: All constant (`nid == -1`)
        uniq_nids = np.unique(flat_n)
        if len(uniq_nids) == 1 and int(uniq_nids[0]) == -1:
            if n_el > 16 and np.all(flat_o == flat_o[0]):
                sc = self._const_f32_scalar(_i32_bits_to_f32(int(flat_o[0])))
                out = self._uid("const_exp")
                self.nodes.append(helper.make_node("Expand", [sc, self._const_i64(S)], [out]))
                return out
            # Check small periodic constant vectors (e.g. per-channel scale repeated H*W times)
            if n_el > 64:
                for p in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024):
                    if p * 4 <= n_el and n_el % p == 0:
                        mat = flat_o.reshape(-1, p)
                        if np.all(mat == mat[:1]):
                            pat = self._add_init_dedup("const_pat", mat[:1].view(np.float32))
                            ex = self._uid("const_pexp")
                            self.nodes.append(
                                helper.make_node("Expand", [pat, self._const_i64([n_el // p, p])], [ex])
                            )
                            return self._emit_reshape(ex, S)
            vals = offs.view(np.float32)
            return self._add_init_dedup("const_nd", vals)

        # Rule 1: Single dynamic producer (`len(uniq_nids) == 1`)
        if len(uniq_nids) == 1:
            pid = int(uniq_nids[0])
            pname, plen, _ = self._emitted_flat[pid]
            if flat_o[0] == 0 and n_el == plen and np.array_equal(flat_o, np.arange(n_el, dtype=np.int32)):
                return pname if S == (plen,) else self._get_prod_reshaped(pid, S)
            if flat_o[-1] - flat_o[0] == n_el - 1 and np.array_equal(
                flat_o, np.arange(flat_o[0], flat_o[0] + n_el, dtype=np.int32)
            ):
                sl = self._emit_slice_1d(pname, int(flat_o[0]), int(flat_o[0]) + n_el)
                return sl if S == (n_el,) else self._emit_reshape(sl, S)
            # Rule 1c: Exact N-D affine Slice + Transpose + Expand
            aff = self._try_affine_nd(pid, offs)
            if aff is not None:
                return aff
            # Rule 1d: Block repeat (1D broadcast or N-D nearest-neighbor upsampling)
            if depth < 3:
                rep = self._try_block_repeat(nids, offs, depth)
                if rep is not None:
                    return rep
            # Rule 1e: Single-PID C-run slab split (e.g. SpaceToDepth / 5x5 / 7x7 channel-packed rows)
            if depth < 4 and n_el >= 256 and len(S) >= 2 and 2 <= S[-1] <= 2048:
                c_mat = offs.reshape(-1, S[-1])
                c_diffs = c_mat[:, 1:] - c_mat[:, :-1]  # (-1, C-1)
                non_unit = np.any(c_diffs != 1, axis=0)
                c_trans = np.flatnonzero(non_unit) + 1
                if 1 <= len(c_trans) <= 15:
                    splits = [0] + c_trans.tolist() + [S[-1]]
                    parts_c: List[str] = []
                    for s0, s1 in zip(splits[:-1], splits[1:]):
                        parts_c.append(self._assemble_nd(nids[..., s0:s1], offs[..., s0:s1], depth + 1))
                    out_c = self._uid("cat_crun")
                    self.nodes.append(helper.make_node("Concat", parts_c, [out_c], axis=len(S) - 1))
                    return out_c
            # Rule 1f: Periodic spatial axis factoring (p in {2, 3, 4}, handles non-divisible tails too)
            if depth < 4 and n_el >= 256 and len(S) >= 2:
                for ax in range(len(S) - 1):
                    d_ax = S[ax]
                    if d_ax < 4:
                        continue
                    # Skip axes that are already constant-stride (p == 1)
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
                                parts_p.append(self._assemble_nd(nf[tuple(sl_r)], of[tuple(sl_r)], depth + 1))
                            cat_p = self._uid("cat_per")
                            self.nodes.append(helper.make_node("Concat", parts_p, [cat_p], axis=ax + 1))
                            main_shape = S[:ax] + (d_main,) + S[ax + 1 :]
                            main_t = self._emit_reshape(cat_p, main_shape)
                            if d_main == d_ax:
                                return main_t
                            sl_tail = [slice(None)] * len(S)
                            sl_tail[ax] = slice(d_main, d_ax)
                            tail_t = self._assemble_nd(nids[tuple(sl_tail)], offs[tuple(sl_tail)], depth + 1)
                            out_full = self._uid("cat_ptail")
                            self.nodes.append(helper.make_node("Concat", [main_t, tail_t], [out_full], axis=ax))
                            return out_full

        # Rule 2: Uniform Constant Border Pad (when -1 present alongside dynamic PIDs)
        if depth < 4 and len(S) >= 2 and int(uniq_nids[0]) == -1 and len(uniq_nids) >= 2:
            dyn = nids != -1
            lo: List[int] = []
            hi: List[int] = []
            for ax in range(len(S)):
                other = tuple(i for i in range(len(S)) if i != ax)
                any_ax = dyn.any(axis=other)
                idx = np.flatnonzero(any_ax)
                lo.append(int(idx[0]))
                hi.append(int(idx[-1]) + 1)
            if any(lo[ax] > 0 or hi[ax] < S[ax] for ax in range(len(S))):
                # Check if all elements outside the box have the exact same constant bit pattern
                outside_mask = np.ones(S, dtype=bool)
                box = tuple(slice(lo[ax], hi[ax]) for ax in range(len(S)))
                outside_mask[box] = False
                out_o = offs[outside_mask]
                if np.all(out_o == out_o[0]):
                    inner = self._assemble_nd(nids[box], offs[box], depth + 1)
                    pads = lo + [S[ax] - hi[ax] for ax in range(len(S))]
                    cval = _i32_bits_to_f32(int(out_o[0]))
                    out = self._uid("pad_nd")
                    self.nodes.append(
                        helper.make_node(
                            "Pad",
                            [inner, self._const_i64(pads), self._const_f32_scalar(cval)],
                            [out],
                            mode="constant",
                        )
                    )
                    return out

        # Rule 3: Multi-dimensional Axis Partition / Concat (eliminates channel-concat & 2D tile Gathers)
        if depth < 4 and len(S) >= 2 and len(uniq_nids) >= 2:
            best_ax = -1
            best_splits: Optional[List[int]] = None
            best_score = (10**9, 10**9)

            for ax in range(len(S)):
                d = S[ax]
                if d <= 1:
                    continue
                # Move axis `ax` to front for fast vectorized comparison
                n_ax = np.moveaxis(nids, ax, 0)  # (d, ...)
                # Check pure-slab partition (each slice has uniform nid) first
                n_flat = n_ax.reshape(d, -1)
                is_pure = bool(np.all(n_flat == n_flat[:, :1]))
                if is_pure:
                    col0 = n_flat[:, 0]
                    trans = np.flatnonzero(col0[1:] != col0[:-1]) + 1
                    n_slabs = len(trans) + 1
                    if 2 <= n_slabs <= 64:
                        score = (0, n_slabs)  # priority 0 = pure slab axis
                        if score < best_score:
                            best_score = score
                            best_ax = ax
                            best_splits = [0] + trans.tolist() + [d]
                else:
                    # Mixed-slab partition: split where the hyperplane `nids` pattern changes
                    diff = np.any(n_flat[1:] != n_flat[:-1], axis=1)
                    trans = np.flatnonzero(diff) + 1
                    n_slabs = len(trans) + 1
                    if 2 <= n_slabs <= 32:
                        score = (1, n_slabs)
                        if score < best_score:
                            best_score = score
                            best_ax = ax
                            best_splits = [0] + trans.tolist() + [d]

            if best_ax >= 0 and best_splits is not None:
                parts: List[str] = []
                for s0, s1 in zip(best_splits[:-1], best_splits[1:]):
                    sl_obj = [slice(None)] * len(S)
                    sl_obj[best_ax] = slice(s0, s1)
                    parts.append(self._assemble_nd(nids[tuple(sl_obj)], offs[tuple(sl_obj)], depth + 1))
                out = self._uid("cat_nd")
                self.nodes.append(helper.make_node("Concat", parts, [out], axis=best_ax))
                return out

        # Rule 4: Try block repeat even for multi-pid (e.g. nearest-neighbor upsample of multi-pid)
        if depth < 3 and len(S) >= 2:
            rep = self._try_block_repeat(nids, offs, depth)
            if rep is not None:
                return rep

        # Rule 5: 1D contiguous-run Concat (<= 16 runs) or Deduplicated Gather fallback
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
                    pname, plen, _ = self._emitted_flat[pid]
                    s0 = int(flat_o[rs])
                    if s0 == 0 and rlen == plen:
                        parts_1d.append(pname)
                    else:
                        parts_1d.append(self._emit_slice_1d(pname, s0, s0 + rlen))
            cat = self._uid("concat")
            self.nodes.append(helper.make_node("Concat", parts_1d, [cat], axis=0))
            return cat if S == (n_el,) else self._emit_reshape(cat, S)

        # Rule 6: Exact Deduplicated Gather Fallback
        self.stats["fallback_gather_count"] += 1
        self.stats["fallback_gather_elems"] += n_el
        src_tensors: List[str] = []
        base_map: Dict[int, int] = {}
        cur_base = 0
        has_const = bool(int(uniq_nids[0]) == -1)
        const_u32: Optional[np.ndarray] = None
        if has_const:
            const_mask = flat_n == -1
            const_u32 = np.unique(flat_o[const_mask].view(np.uint32))
            cname = self._add_init_dedup("ctbl", const_u32.view(np.float32))
            src_tensors.append(cname)
            base_map[-1] = 0
            cur_base += len(const_u32)
        for pid in uniq_nids:
            pid_i = int(pid)
            if pid_i < 0:
                continue
            pname, plen, _ = self._emitted_flat[pid_i]
            src_tensors.append(pname)
            base_map[pid_i] = cur_base
            cur_base += plen

        if len(src_tensors) == 1:
            pool_name = src_tensors[0]
        else:
            pool_name = self._uid("pool")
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

    def _get_idrc_lut65536(self, idrc_cfg: Tuple[int, bool, bool, int, bytes, bytes, bytes]) -> str:
        _, in_sign, out_sign, lut_type, starts_b, steps_b, lut_b = idrc_cfg
        key = (lut_type, in_sign, out_sign, starts_b, steps_b, lut_b)
        cached = self._idrc_cache.get(key)
        if cached is not None:
            return cached
        starts = np.frombuffer(starts_b, dtype=np.int64)
        steps = np.frombuffer(steps_b, dtype=np.int64)
        lut = np.frombuffer(lut_b, dtype=np.int64)
        x_raw = np.arange(65536, dtype=np.int64)
        x_u16 = (x_raw ^ 0x8000) if (lut_type in (4, 5) and in_sign) else x_raw
        piece = np.searchsorted(starts, x_u16, side="right") - 1
        below_min = piece < 0
        piece = np.clip(piece, 0, 15)
        v115 = steps[piece] * (x_u16 - starts[piece]) + 0x8000
        if np.any(below_min):
            v115 = np.where(below_min, 0x8000, v115)
        sub = v115 >> 32
        frac = (v115 >> 16) & 0xFFFF
        sub_clamped = np.clip(sub, 0, 15)
        idx = 16 * piece + sub_clamped
        y_interp = (lut[idx] * (65536 - frac) + lut[idx + 1] * frac + 0x8000) >> 16
        y_overflow = lut[16 * piece + 16]
        y_u16 = np.where(sub > 15, y_overflow, y_interp)
        if lut_type in (4, 5):
            if out_sign:
                y_u16 = y_u16 ^ 0x8000
            mask = 0xFFFF if lut_type == 4 else 0xFF
            tbl = (y_u16 & mask).astype(np.float32)
        elif out_sign:
            tbl = (y_u16 ^ 0x8000).astype(np.uint16).view(np.int16).astype(np.float32)
        else:
            tbl = y_u16.astype(np.uint16).astype(np.float32)
        name = self._add_init_dedup("idrc_lut65536", tbl)
        self._idrc_cache[key] = name
        return name

    # --- Per-IROp ONNX Emitters ---

    def _emit_ir_input(self, op: IRInput) -> None:
        shape = list(op.out_shape)
        n_elems = op.out_len
        if op.is_f32:
            self.graph_inputs.append(helper.make_tensor_value_info(op.gname, TensorProto.FLOAT, shape))
            flat = op.gname if len(shape) == 1 else self._emit_reshape(op.gname, [n_elems])
            if len(shape) > 1:
                self._reshaped_cache[(op.pid, op.out_shape)] = op.gname
        else:
            in_tp = TensorProto.UINT16 if op.out_bpe == 2 else TensorProto.UINT8
            self.graph_inputs.append(helper.make_tensor_value_info(op.gname, in_tp, shape))
            casted = self._uid("in_f32")
            self.nodes.append(helper.make_node("Cast", [op.gname], [casted], to=TensorProto.FLOAT))
            flat = casted if len(shape) == 1 else self._emit_reshape(casted, [n_elems])
            if len(shape) > 1:
                self._reshaped_cache[(op.pid, op.out_shape)] = casted
        self._emitted_flat[op.pid] = (flat, n_elems, op.out_shape)

    def _emit_ir_yuv_ccm(self, op: IRYuvCcm) -> None:
        h, w = op.y_n.shape
        uv_h = h // 2
        y_2d = self._assemble_nd(op.y_n, op.y_o)
        uv_2d = self._assemble_nd(op.uv_n, op.uv_o)

        y_4d = self._emit_reshape(y_2d, [1, 1, h, w])
        uv_nhwc = self._emit_reshape(uv_2d, [1, uv_h, w // 2, 2])
        uv_nchw = self._uid("uv_nchw")
        self.nodes.append(helper.make_node("Transpose", [uv_nhwc], [uv_nchw], perm=[0, 3, 1, 2]))
        scales_name = self._add_init_dedup("uv_scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
        uv_up = self._uid("uv_up")
        self.nodes.append(helper.make_node("Resize", [uv_nchw, "", scales_name], [uv_up], mode="nearest"))
        if op.fmt_42x == 1:
            uv_sw = self._uid("uv_swap")
            self.nodes.append(helper.make_node("Gather", [uv_up, self._const_i64([1, 0])], [uv_sw], axis=1))
            uv_up = uv_sw

        yuv3 = self._uid("yuv3")
        self.nodes.append(helper.make_node("Concat", [y_4d, uv_up], [yuv3], axis=1))
        yuv_nhwc = self._uid("yuv_nhwc")
        self.nodes.append(helper.make_node("Transpose", [yuv3], [yuv_nhwc], perm=[0, 2, 3, 1]))
        yuv_2d = self._emit_reshape(yuv_nhwc, [h * w, 3])

        if op.bit == 16 or op.shift != 12:
            qmax_i = (1 << op.bit) - 1
            half_i = 1 << (op.shift - 1)
            denom_i = 1 << op.shift
            yuv_i64 = self._uid("ccm_i64")
            self.nodes.append(helper.make_node("Cast", [yuv_2d], [yuv_i64], to=TensorProto.INT64))
            yuv_3d = self._emit_reshape(yuv_i64, [h * w, 3, 1])
            m_i64 = self._add_init_dedup("ccm_Mi64", np.rint(op.M).astype(np.int64).T.reshape(1, 3, 4))
            prod = self._uid("ccm_prod")
            self.nodes.append(helper.make_node("Mul", [yuv_3d, m_i64], [prod]))
            red = self._uid("ccm_sum")
            self.nodes.append(helper.make_node("ReduceSum", [prod, self._const_i64([1])], [red], keepdims=0))
            o_i64 = self._add_init_dedup("ccm_Oi64", (np.rint(op.O).astype(np.int64) + half_i).reshape(1, 4))
            acc = self._uid("ccm_acc")
            self.nodes.append(helper.make_node("Add", [red, o_i64], [acc]))
            pos = self._uid("ccm_pos")
            self.nodes.append(helper.make_node("Max", [acc, self._const_i64_scalar(0)], [pos]))
            sh = self._uid("ccm_sh")
            self.nodes.append(helper.make_node("Div", [pos, self._const_i64_scalar(denom_i)], [sh]))
            cl = self._uid("ccm_cl")
            self.nodes.append(helper.make_node("Min", [sh, self._const_i64_scalar(qmax_i)], [cl]))
            clp = self._uid("ccm_f32")
            self.nodes.append(helper.make_node("Cast", [cl], [clp], to=TensorProto.FLOAT))
        else:
            m_name = self._add_init_dedup("ccm_M", op.M.T)
            o_name = self._add_init_dedup("ccm_O", (op.O + 2048.0).astype(np.float32))
            mm = self._uid("ccm_mm")
            self.nodes.append(helper.make_node("MatMul", [yuv_2d, m_name], [mm]))
            add_o = self._uid("ccm_add")
            self.nodes.append(helper.make_node("Add", [mm, o_name], [add_o]))
            div_4096 = self._uid("ccm_div")
            self.nodes.append(helper.make_node("Mul", [add_o, self._const_f32_scalar(1.0 / 4096.0)], [div_4096]))
            flr = self._uid("ccm_flr")
            self.nodes.append(helper.make_node("Floor", [div_4096], [flr]))
            clp = self._uid("ccm_clip")
            self.nodes.append(
                helper.make_node("Clip", [flr, self._const_f32_scalar(0.0), self._const_f32_scalar(255.0)], [clp])
            )
        flat = self._emit_reshape(clp, [h * w * 4])
        self._emitted_flat[op.pid] = (flat, h * w * 4, op.out_shape)

    def _emit_ir_maxpool(self, op: IRMaxPool) -> None:
        x_nhwc = self._assemble_nd(op.x_n, op.x_o)  # (N, H, W, C) float32
        x_nchw = self._uid("mp_in")
        self.nodes.append(helper.make_node("Transpose", [x_nhwc], [x_nchw], perm=[0, 3, 1, 2]))
        mp = self._uid("maxpool")
        self.nodes.append(helper.make_node("MaxPool", [x_nchw], [mp], kernel_shape=[op.lp, op.pp], strides=[op.lp, op.pp]))
        y_nhwc = self._uid("mp_nhwc")
        self.nodes.append(helper.make_node("Transpose", [mp], [y_nhwc], perm=[0, 2, 3, 1]))
        n_out = op.out_len
        y_flat = self._emit_reshape(y_nhwc, [n_out])
        self._emitted_flat[op.pid] = (y_flat, n_out, op.out_shape)
        self._reshaped_cache[(op.pid, op.out_shape)] = y_nhwc

    def _emit_ir_conv(self, op: IRConv) -> None:
        N, H, W, C = op.x_n.shape
        if op.is_fc33 and W == 3 and H % 3 == 0:
            # Expose FC33's true `(N, L, 9*C)` pixel-by-channel structure so Rule 2/3/1e/1c eliminate FC33 gidx
            L = H // 3
            x_fc = self._assemble_nd(op.x_n.reshape(N, L, 9 * C), op.x_o.reshape(N, L, 9 * C))
            x_nhwc = self._emit_reshape(x_fc, [N, H, W, C])
        else:
            x_nhwc = self._assemble_nd(op.x_n, op.x_o)  # (N, H, W, C) float32
        out_ch = op.out_shape[3]
        k_shape = [int(op.w_c.shape[2]), int(op.w_c.shape[3])]
        conv_strides = [op.sh, op.sw]
        conv_pads = [op.pt, op.pl, op.pb, op.pr]

        w_c_i64 = op.w_c.astype(np.int64)
        w_u8 = (w_c_i64 + 128).astype(np.uint8)
        sum_wc = w_c_i64.sum(axis=(1, 2, 3))  # (out_ch,)

        w_name = self._add_init_dedup("Wu8", w_u8)
        zp0 = self._const_u8_scalar(0)
        zp128 = self._const_u8_scalar(128)
        conv_attrs: Dict[str, Any] = {"kernel_shape": k_shape, "strides": conv_strides}
        if op.group > 1:
            conv_attrs["group"] = op.group

        if op.if_bit == 8:
            x_u8_nhwc = self._uid("in_u8")
            self.nodes.append(helper.make_node("Cast", [x_nhwc], [x_u8_nhwc], to=TensorProto.UINT8))
            conv_in = self._uid("conv_in")
            self.nodes.append(helper.make_node("Transpose", [x_u8_nhwc], [conv_in], perm=[0, 3, 1, 2]))
            if (op.pt or op.pb or op.pl or op.pr) and op.pv_raw != 0:
                pad_out = self._uid("cpad_u8")
                self.nodes.append(
                    helper.make_node(
                        "Pad",
                        [conv_in, self._const_i64([0, 0, op.pt, op.pl, 0, 0, op.pb, op.pr]), self._const_u8_scalar(op.pv_raw)],
                        [pad_out],
                        mode="constant",
                    )
                )
                conv_in = pad_out
                conv_pads = [0, 0, 0, 0]

            acc_i32 = self._uid("iconvi")
            self.nodes.append(
                helper.make_node("ConvInteger", [conv_in, w_name, zp0, zp128], [acc_i32], pads=conv_pads, **conv_attrs)
            )
            if op.ftr_offset0:
                w_ones_name = self._add_init_dedup("Wones", np.full(w_u8.shape, 129, dtype=np.uint8))
                accx_i32 = self._uid("iconvx")
                self.nodes.append(
                    helper.make_node("ConvInteger", [conv_in, w_ones_name, zp0, zp128], [accx_i32], pads=conv_pads, **conv_attrs)
                )
                acc64 = self._uid("ia64")
                accx64 = self._uid("iax64")
                self.nodes.append(helper.make_node("Cast", [acc_i32], [acc64], to=TensorProto.INT64))
                self.nodes.append(helper.make_node("Cast", [accx_i32], [accx64], to=TensorProto.INT64))
                a4 = self._uid("ia4")
                ax2 = self._uid("iax2")
                self.nodes.append(helper.make_node("Mul", [acc64, self._const_i64_scalar(4)], [a4]))
                self.nodes.append(helper.make_node("Mul", [accx64, self._const_i64_scalar(2)], [ax2]))
                s1 = self._uid("ias1")
                self.nodes.append(helper.make_node("Add", [a4, ax2], [s1]))
                k_tot = int(op.w_c.shape[1]) * k_shape[0] * k_shape[1]
                off64_v = (-510 * sum_wc - 255 * k_tot).astype(np.int64).reshape(1, out_ch, 1, 1)
                s2 = self._uid("ias2")
                self.nodes.append(helper.make_node("Add", [s1, self._add_init_dedup("ioff0", off64_v)], [s2]))
                acc_half = self._uid("iacch0")
                self.nodes.append(helper.make_node("Div", [s2, self._const_i64_scalar(2)], [acc_half]))
                acc_f32 = self._uid("iaccf")
                self.nodes.append(helper.make_node("Cast", [acc_half], [acc_f32], to=TensorProto.FLOAT))
            else:
                acc2 = self._uid("iacc2")
                self.nodes.append(helper.make_node("Mul", [acc_i32, self._const_i32_scalar(2)], [acc2]))
                off_name = self._add_init_dedup("ioff", (-255 * sum_wc).astype(np.int32).reshape(1, out_ch, 1, 1))
                acc_half = self._uid("iacch")
                self.nodes.append(helper.make_node("Add", [acc2, off_name], [acc_half]))
                acc_f32 = self._uid("iaccf")
                self.nodes.append(helper.make_node("Cast", [acc_half], [acc_f32], to=TensorProto.FLOAT))
        else:
            # 16-bit input: exact byte split x = 256*hi_u8 + lo_u8 -> 2x ConvInteger -> INT64 combine
            x_nchw = self._uid("conv_in")
            self.nodes.append(helper.make_node("Transpose", [x_nhwc], [x_nchw], perm=[0, 3, 1, 2]))
            x_i32 = self._uid("x16_i32")
            self.nodes.append(helper.make_node("Cast", [x_nchw], [x_i32], to=TensorProto.INT32))
            c256_i32 = self._const_i32_scalar(256)
            hi_i32 = self._uid("x16_hi")
            self.nodes.append(helper.make_node("Div", [x_i32, c256_i32], [hi_i32]))
            hi_sh = self._uid("x16_hish")
            self.nodes.append(helper.make_node("Mul", [hi_i32, c256_i32], [hi_sh]))
            lo_i32 = self._uid("x16_lo")
            self.nodes.append(helper.make_node("Sub", [x_i32, hi_sh], [lo_i32]))
            hi_u8 = self._uid("hi_u8")
            lo_u8 = self._uid("lo_u8")
            self.nodes.append(helper.make_node("Cast", [hi_i32], [hi_u8], to=TensorProto.UINT8))
            self.nodes.append(helper.make_node("Cast", [lo_i32], [lo_u8], to=TensorProto.UINT8))
            if (op.pt or op.pb or op.pl or op.pr) and op.pv_raw != 0:
                hi_pad = self._uid("hipad")
                lo_pad = self._uid("lopad")
                pads_c = self._const_i64([0, 0, op.pt, op.pl, 0, 0, op.pb, op.pr])
                self.nodes.append(
                    helper.make_node("Pad", [hi_u8, pads_c, self._const_u8_scalar(op.pv_raw >> 8)], [hi_pad], mode="constant")
                )
                self.nodes.append(
                    helper.make_node("Pad", [lo_u8, pads_c, self._const_u8_scalar(op.pv_raw & 0xFF)], [lo_pad], mode="constant")
                )
                hi_u8, lo_u8 = hi_pad, lo_pad
                conv_pads = [0, 0, 0, 0]

            acc_hi = self._uid("iconvh")
            acc_lo = self._uid("iconvl")
            self.nodes.append(
                helper.make_node("ConvInteger", [hi_u8, w_name, zp0, zp128], [acc_hi], pads=conv_pads, **conv_attrs)
            )
            self.nodes.append(
                helper.make_node("ConvInteger", [lo_u8, w_name, zp0, zp128], [acc_lo], pads=conv_pads, **conv_attrs)
            )
            hi64 = self._uid("hi64")
            lo64 = self._uid("lo64")
            self.nodes.append(helper.make_node("Cast", [acc_hi], [hi64], to=TensorProto.INT64))
            self.nodes.append(helper.make_node("Cast", [acc_lo], [lo64], to=TensorProto.INT64))
            hi64_sh = self._uid("hi64_sh")
            self.nodes.append(helper.make_node("Mul", [hi64, self._const_i64_scalar(256)], [hi64_sh]))
            acc64 = self._uid("iacc64")
            self.nodes.append(helper.make_node("Add", [hi64_sh, lo64], [acc64]))
            if op.ftr_offset0:
                w_ones_name = self._add_init_dedup("Wones", np.full(w_u8.shape, 129, dtype=np.uint8))
                ax_hi = self._uid("iconvx_h")
                ax_lo = self._uid("iconvx_l")
                self.nodes.append(
                    helper.make_node("ConvInteger", [hi_u8, w_ones_name, zp0, zp128], [ax_hi], pads=conv_pads, **conv_attrs)
                )
                self.nodes.append(
                    helper.make_node("ConvInteger", [lo_u8, w_ones_name, zp0, zp128], [ax_lo], pads=conv_pads, **conv_attrs)
                )
                axh64 = self._uid("axh64")
                axl64 = self._uid("axl64")
                self.nodes.append(helper.make_node("Cast", [ax_hi], [axh64], to=TensorProto.INT64))
                self.nodes.append(helper.make_node("Cast", [ax_lo], [axl64], to=TensorProto.INT64))
                axh_sh = self._uid("axh_sh")
                self.nodes.append(helper.make_node("Mul", [axh64, self._const_i64_scalar(256)], [axh_sh]))
                accx64 = self._uid("iaccx64")
                self.nodes.append(helper.make_node("Add", [axh_sh, axl64], [accx64]))
                a4 = self._uid("ia64_4")
                ax2 = self._uid("iax64_2")
                self.nodes.append(helper.make_node("Mul", [acc64, self._const_i64_scalar(4)], [a4]))
                self.nodes.append(helper.make_node("Mul", [accx64, self._const_i64_scalar(2)], [ax2]))
                s1 = self._uid("ias64_1")
                self.nodes.append(helper.make_node("Add", [a4, ax2], [s1]))
                k_tot = int(op.w_c.shape[1]) * k_shape[0] * k_shape[1]
                off64_v = (-2 * 65535 * sum_wc - 65535 * k_tot).astype(np.int64).reshape(1, out_ch, 1, 1)
                s2 = self._uid("ias64_2")
                self.nodes.append(helper.make_node("Add", [s1, self._add_init_dedup("ioff64_0", off64_v)], [s2]))
                acc_half64 = self._uid("iacch64_0")
                self.nodes.append(helper.make_node("Div", [s2, self._const_i64_scalar(2)], [acc_half64]))
                acc_f32 = self._uid("iaccf")
                self.nodes.append(helper.make_node("Cast", [acc_half64], [acc_f32], to=TensorProto.FLOAT))
            else:
                acc64_2 = self._uid("iacc64_2")
                self.nodes.append(helper.make_node("Mul", [acc64, self._const_i64_scalar(2)], [acc64_2]))
                off64_name = self._add_init_dedup("ioff64", (-65535 * sum_wc).astype(np.int64).reshape(1, out_ch, 1, 1))
                acc_half64 = self._uid("iacch64")
                self.nodes.append(helper.make_node("Add", [acc64_2, off64_name], [acc_half64]))
                acc_f32 = self._uid("iaccf")
                self.nodes.append(helper.make_node("Cast", [acc_half64], [acc_f32], to=TensorProto.FLOAT))

        sc_name = self._add_init_dedup("K", op.scale.astype(np.float32).reshape(1, out_ch, 1, 1))
        bi_name = self._add_init_dedup("B", op.bias.astype(np.float32).reshape(1, out_ch, 1, 1))
        y_sc = self._uid("conv_sc")
        self.nodes.append(helper.make_node("Mul", [acc_f32, sc_name], [y_sc]))
        y = self._uid("conv")
        self.nodes.append(helper.make_node("Add", [y_sc, bi_name], [y]))

        if op.pm == 26:
            pass
        elif op.pm == 23:
            rnd = self._uid("rnd16")
            self.nodes.append(helper.make_node("Round", [y], [rnd]))
            clp = self._uid("clp16")
            if op.oftr_signed:
                self.nodes.append(
                    helper.make_node("Clip", [rnd, self._const_f32_scalar(-32768.0), self._const_f32_scalar(32767.0)], [clp])
                )
                is_neg = self._uid("i16_neg")
                self.nodes.append(helper.make_node("Less", [clp, self._const_f32_scalar(0.0)], [is_neg]))
                wrapped = self._uid("i16_wrap")
                self.nodes.append(helper.make_node("Add", [clp, self._const_f32_scalar(65536.0)], [wrapped]))
                y = self._uid("i16_u16")
                self.nodes.append(helper.make_node("Where", [is_neg, wrapped, clp], [y]))
            else:
                self.nodes.append(
                    helper.make_node("Clip", [rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(65535.0)], [clp])
                )
                y = clp
        elif op.pm == 20:
            qmax = float((1 << op.out_bit) - 1)
            rnd = self._uid("rnd8")
            self.nodes.append(helper.make_node("Round", [y], [rnd]))
            clp = self._uid("clp8")
            self.nodes.append(
                helper.make_node("Clip", [rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(qmax)], [clp])
            )
            y = clp
            if op.lp > 1 or op.pp > 1:
                mp = self._uid("maxpool")
                self.nodes.append(
                    helper.make_node("MaxPool", [y], [mp], kernel_shape=[op.lp, op.pp], strides=[op.lp, op.pp])
                )
                y = mp
        else:
            raise NotImplementedError(f"ONNX export unsupported pm={op.pm}")

        y_nhwc = self._uid("conv_nhwc")
        self.nodes.append(helper.make_node("Transpose", [y], [y_nhwc], perm=[0, 2, 3, 1]))
        n_out = op.out_len
        y_flat = self._emit_reshape(y_nhwc, [n_out])
        self._emitted_flat[op.pid] = (y_flat, n_out, op.out_shape)
        self._reshaped_cache[(op.pid, op.out_shape)] = y_nhwc

    def _emit_ir_fma(self, op: IRFma) -> None:
        ch_tensors: List[Optional[Tuple[str, int]]] = [None, None, None, None]
        for idx, ch in enumerate(op.ch_inputs):
            if ch is None:
                continue
            cn, co, offs_tup = ch
            n_el = len(cn)
            dm = op.ch_in_modes[idx]
            # Check if entire channel is a single scalar constant -> emit scalar directly (saves Expand)
            if n_el > 1 and dm != 0 and np.all(cn == -1) and np.all(co == co[0]) and len(offs_tup) == 0:
                tname = self._const_f32_scalar(_i32_bits_to_f32(int(co[0])))
            else:
                tname = self._assemble_nd(cn, co)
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
                raise NotImplementedError(f"ONNX stats method={method}")
            if method in (0, 1, 3) and scale != 1.0:
                red_sc = self._uid("stats_sc")
                self.nodes.append(helper.make_node("Mul", [red, self._const_f32_scalar(scale)], [red_sc]))
                red = red_sc
            if pix_rep > 1:
                tiled = self._uid("stats_rep")
                self.nodes.append(helper.make_node("Tile", [red, self._const_i64([1, pix_rep])], [tiled]))
                red_flat = self._emit_reshape(tiled, [times * pix_rep])
                stats_res = (red_flat, times * pix_rep)
            else:
                red_flat = self._emit_reshape(red, [times])
                stats_res = (red_flat, times)

        wiring = {l: (r, list(c)) for l, r, c in op.wiring}
        memo: Dict[int, Tuple[str, int]] = {}

        def _const_for(vals: List[float], target_len: int) -> Tuple[str, int]:
            if len(vals) == 1:
                return self._const_f32_scalar(vals[0]), target_len
            c = np.asarray(vals, dtype=np.float32)
            full = c[np.arange(target_len) % len(c)]
            return self._add_init_dedup("cf32v", full), target_len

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
            # Only slice if non-scalar and longer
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
                na, nb, n = eval_pair(6, 7)
                out = self._uid("fma_div")
                self.nodes.append(helper.make_node("Div", [na, nb], [out]))
                res = (out, n)
            elif right == 13:
                assert op.idrc_cfg is not None
                rin, cin = wiring[8]
                xin, n = eval_right(rin, cin)
                exp_off, in_sign, _, lut_type, _, _, _ = op.idrc_cfg
                lut_name = self._get_idrc_lut65536(op.idrc_cfg)
                scale_v = math.ldexp(1.0, exp_off)
                x_sc = self._uid("idrc_sc")
                self.nodes.append(helper.make_node("Mul", [xin, self._const_f32_scalar(scale_v)], [x_sc]))
                x_rnd = self._uid("idrc_rnd")
                self.nodes.append(helper.make_node("Round", [x_sc], [x_rnd]))
                eff_in_sign = False if lut_type in (4, 5) else in_sign
                if eff_in_sign:
                    x_clp = self._uid("idrc_clp")
                    self.nodes.append(
                        helper.make_node(
                            "Clip",
                            [x_rnd, self._const_f32_scalar(-32768.0), self._const_f32_scalar(32767.0)],
                            [x_clp],
                        )
                    )
                    x_u = self._uid("idrc_u16")
                    self.nodes.append(helper.make_node("Add", [x_clp, self._const_f32_scalar(32768.0)], [x_u]))
                else:
                    x_u = self._uid("idrc_clp")
                    self.nodes.append(
                        helper.make_node(
                            "Clip",
                            [x_rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(65535.0)],
                            [x_u],
                        )
                    )
                x_idx = self._uid("idrc_idx")
                self.nodes.append(helper.make_node("Cast", [x_u], [x_idx], to=TensorProto.INT32))
                out = self._uid("idrc_lut")
                self.nodes.append(helper.make_node("Gather", [lut_name, x_idx], [out], axis=0))
                res = (out, n)
            else:
                raise NotImplementedError(f"ONNX FMA CrossBar.Right={right}")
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

        # If all inputs were scalar (e.g. scalar const), ensure output has shape [target_len]
        if all(
            ch is None or (len(ch[0]) > 1 and np.all(ch[0] == -1) and np.all(ch[1] == ch[1][0]) and len(ch[2]) == 0)
            for ch in op.ch_inputs
        ) and op.stats_cfg is None:
            ex = self._uid("fma_exp")
            self.nodes.append(helper.make_node("Expand", [y_name, self._const_i64([target_len])], [ex]))
            y_name = ex

        if op.out_mode == 1:
            rnd = self._uid("fma_rnd")
            self.nodes.append(helper.make_node("Round", [y_name], [rnd]))
            clp = self._uid("fma_clp")
            self.nodes.append(
                helper.make_node("Clip", [rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(255.0)], [clp])
            )
            y_name = clp
        elif op.out_mode == 2:
            rnd = self._uid("fma_rnd")
            self.nodes.append(helper.make_node("Round", [y_name], [rnd]))
            clp = self._uid("fma_clp")
            self.nodes.append(
                helper.make_node("Clip", [rnd, self._const_f32_scalar(-128.0), self._const_f32_scalar(127.0)], [clp])
            )
            is_neg = self._uid("fma_i8_neg")
            self.nodes.append(helper.make_node("Less", [clp, self._const_f32_scalar(0.0)], [is_neg]))
            wr = self._uid("fma_i8_wrap")
            self.nodes.append(helper.make_node("Add", [clp, self._const_f32_scalar(256.0)], [wr]))
            y_u8 = self._uid("fma_i8_u8")
            self.nodes.append(helper.make_node("Where", [is_neg, wr, clp], [y_u8]))
            y_name = y_u8
        elif op.out_mode == 3:
            rnd = self._uid("fma_rnd")
            self.nodes.append(helper.make_node("Round", [y_name], [rnd]))
            clp = self._uid("fma_clp")
            self.nodes.append(
                helper.make_node("Clip", [rnd, self._const_f32_scalar(0.0), self._const_f32_scalar(65535.0)], [clp])
            )
            y_name = clp
        elif op.out_mode == 4:
            rnd = self._uid("fma_rnd")
            self.nodes.append(helper.make_node("Round", [y_name], [rnd]))
            clp = self._uid("fma_clp")
            self.nodes.append(
                helper.make_node("Clip", [rnd, self._const_f32_scalar(-32768.0), self._const_f32_scalar(32767.0)], [clp])
            )
            is_neg = self._uid("fma_i16_neg")
            self.nodes.append(helper.make_node("Less", [clp, self._const_f32_scalar(0.0)], [is_neg]))
            wr = self._uid("fma_i16_wrap")
            self.nodes.append(helper.make_node("Add", [clp, self._const_f32_scalar(65536.0)], [wr]))
            y_u16 = self._uid("fma_i16_u16")
            self.nodes.append(helper.make_node("Where", [is_neg, wr, clp], [y_u16]))
            y_name = y_u16
        elif op.out_mode == 5:
            pass
        else:
            raise NotImplementedError(f"ONNX FMA output mode={op.out_mode}")

        self._emitted_flat[op.pid] = (y_name, target_len, op.out_shape)

    def _emit_ir_pack(self, op: IRPack) -> None:
        x = self._assemble_nd(op.x_n, op.x_o)
        if op.pack_mode == 0:
            out = self._uid("pack")
            self.nodes.append(helper.make_node("Mul", [x, self._const_f32_scalar(256.0)], [out]))
        else:
            out = x
        self._emitted_flat[op.pid] = (out, op.out_len, op.out_shape)

    def _emit_ir_unpack(self, op: IRUnpack) -> None:
        x = self._assemble_nd(op.x_n, op.x_o)
        if op.unpack_mode == 0:
            sc = self._uid("unpack_sc")
            self.nodes.append(helper.make_node("Mul", [x, self._const_f32_scalar(1.0 / 256.0)], [sc]))
            out = self._uid("unpack_flr")
            self.nodes.append(helper.make_node("Floor", [sc], [out]))
        else:
            out = x
        self._emitted_flat[op.pid] = (out, op.out_len, op.out_shape)

    def _emit_ir_area_resize(self, op: IRAreaResize) -> None:
        x_3d_f = self._assemble_nd(op.x_n, op.x_o)  # (in_h, in_w, ch)
        x_3d = self._uid("ar_i64")
        self.nodes.append(helper.make_node("Cast", [x_3d_f], [x_3d], to=TensorProto.INT64))
        if op.in_signed:
            s1 = self._uid("ar_in_add")
            self.nodes.append(helper.make_node("Add", [x_3d, self._const_i64_scalar(32768)], [s1]))
            s2 = self._uid("ar_in_mod")
            self.nodes.append(helper.make_node("Mod", [s1, self._const_i64_scalar(65536)], [s2]))
            x_3d = s2

        pad_w = max(op.kw * ((op.in_w + op.kw - 1) // op.kw), op.out_w * op.kw)
        pad_h = max(op.kh * ((op.in_h + op.kh - 1) // op.kh), op.out_h * op.kh)
        if pad_h != op.in_h or pad_w != op.in_w:
            x_pad = self._uid("ar_pad")
            self.nodes.append(
                helper.make_node("Pad", [x_3d, self._const_i64([0, 0, 0, pad_h - op.in_h, pad_w - op.in_w, 0])], [x_pad], mode="constant")
            )
            x_3d = x_pad

        oh_p = pad_h // op.kh
        ow_p = pad_w // op.kw
        x_5d = self._emit_reshape(x_3d, [oh_p, op.kh, ow_p, op.kw, op.ch])
        cur = self._uid("ar_sum")
        self.nodes.append(helper.make_node("ReduceSum", [x_5d, self._const_i64([1, 3])], [cur], keepdims=0))
        shift = (op.kw.bit_length() - 1) + (op.kh.bit_length() - 1)
        bias = (1 << shift) >> 1
        denom = 1 << shift
        if bias > 0:
            added = self._uid("ar_add")
            self.nodes.append(helper.make_node("Add", [cur, self._const_i64_scalar(bias)], [added]))
            cur = added
        if denom > 1:
            divd = self._uid("ar_div")
            self.nodes.append(helper.make_node("Div", [cur, self._const_i64_scalar(denom)], [divd]))
            cur = divd
        if op.out_h != oh_p or op.out_w != ow_p:
            sl = self._uid("ar_slice")
            self.nodes.append(
                helper.make_node("Slice", [cur, self._const_i64([0, 0]), self._const_i64([op.out_h, op.out_w]), self._const_i64([0, 1])], [sl])
            )
            cur = sl
        if op.out_signed:
            s1 = self._uid("ar_out_add")
            self.nodes.append(helper.make_node("Add", [cur, self._const_i64_scalar(32768)], [s1]))
            s2 = self._uid("ar_out_mod")
            self.nodes.append(helper.make_node("Mod", [s1, self._const_i64_scalar(65536)], [s2]))
            cur = s2

        cur_f = self._uid("ar_f32")
        self.nodes.append(helper.make_node("Cast", [cur], [cur_f], to=TensorProto.FLOAT))
        flat = self._emit_reshape(cur_f, [op.out_len])
        self._emitted_flat[op.pid] = (flat, op.out_len, op.out_shape)
        self._reshaped_cache[(op.pid, op.out_shape)] = cur_f

    def _emit_ir_bilinear_resize(self, op: IRBilinearResize) -> None:
        x_3d_f = self._assemble_nd(op.x_n, op.x_o)  # (in_h, in_w, ch)
        x_3d = self._uid("br_i64")
        self.nodes.append(helper.make_node("Cast", [x_3d_f], [x_3d], to=TensorProto.INT64))
        if op.in_signed:
            s1 = self._uid("br_in_add")
            self.nodes.append(helper.make_node("Add", [x_3d, self._const_i64_scalar(32768)], [s1]))
            s2 = self._uid("br_in_mod")
            self.nodes.append(helper.make_node("Mod", [s1, self._const_i64_scalar(65536)], [s2]))
            x_3d = s2

        oy = np.arange(op.out_h, dtype=np.uint64)
        py = np.uint64(op.start_h) + oy * np.uint64(op.step_h)
        y0 = np.minimum(py >> np.uint64(32), np.uint64(op.in_h - 1)).astype(np.int64)
        y1 = np.minimum(y0 + 1, op.in_h - 1).astype(np.int64)
        wy1 = (((py & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)).astype(np.int64)
        wy0 = (0x10000 - wy1).astype(np.int64)

        ox = np.arange(op.out_w, dtype=np.uint64)
        px = np.uint64(op.start_w) + ox * np.uint64(op.step_w)
        x0 = np.minimum(px >> np.uint64(32), np.uint64(op.in_w - 1)).astype(np.int64)
        x1 = np.minimum(x0 + 1, op.in_w - 1).astype(np.int64)
        wx1 = (((px & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)).astype(np.int64)
        wx0 = (0x10000 - wx1).astype(np.int64)

        g_y0 = self._uid("br_gy0")
        g_y1 = self._uid("br_gy1")
        self.nodes.append(helper.make_node("Gather", [x_3d, self._const_i64(y0.tolist())], [g_y0], axis=0))
        self.nodes.append(helper.make_node("Gather", [x_3d, self._const_i64(y1.tolist())], [g_y1], axis=0))
        m_y0 = self._uid("br_my0")
        m_y1 = self._uid("br_my1")
        self.nodes.append(helper.make_node("Mul", [g_y0, self._add_init_dedup("br_wy0", wy0.reshape(op.out_h, 1, 1))], [m_y0]))
        self.nodes.append(helper.make_node("Mul", [g_y1, self._add_init_dedup("br_wy1", wy1.reshape(op.out_h, 1, 1))], [m_y1]))
        v = self._uid("br_v")
        self.nodes.append(helper.make_node("Add", [m_y0, m_y1], [v]))

        g_x0 = self._uid("br_gx0")
        g_x1 = self._uid("br_gx1")
        self.nodes.append(helper.make_node("Gather", [v, self._const_i64(x0.tolist())], [g_x0], axis=1))
        self.nodes.append(helper.make_node("Gather", [v, self._const_i64(x1.tolist())], [g_x1], axis=1))
        m_x0 = self._uid("br_mx0")
        m_x1 = self._uid("br_mx1")
        self.nodes.append(helper.make_node("Mul", [g_x0, self._add_init_dedup("br_wx0", wx0.reshape(1, op.out_w, 1))], [m_x0]))
        self.nodes.append(helper.make_node("Mul", [g_x1, self._add_init_dedup("br_wx1", wx1.reshape(1, op.out_w, 1))], [m_x1]))
        h = self._uid("br_h")
        self.nodes.append(helper.make_node("Add", [m_x0, m_x1], [h]))
        hr = self._uid("br_hr")
        self.nodes.append(helper.make_node("Add", [h, self._const_i64_scalar(0x80000000)], [hr]))
        cur = self._uid("br_div")
        self.nodes.append(helper.make_node("Div", [hr, self._const_i64_scalar(0x100000000)], [cur]))

        if op.out_signed:
            s1 = self._uid("br_out_add")
            self.nodes.append(helper.make_node("Add", [cur, self._const_i64_scalar(32768)], [s1]))
            s2 = self._uid("br_out_mod")
            self.nodes.append(helper.make_node("Mod", [s1, self._const_i64_scalar(65536)], [s2]))
            cur = s2

        cur_f = self._uid("br_f32")
        self.nodes.append(helper.make_node("Cast", [cur], [cur_f], to=TensorProto.FLOAT))
        flat = self._emit_reshape(cur_f, [op.out_len])
        self._emitted_flat[op.pid] = (flat, op.out_len, op.out_shape)
        self._reshaped_cache[(op.pid, op.out_shape)] = cur_f

    def _emit_ir_affine(self, op: IRAffine) -> None:
        n_e = op.out_len
        x_f = self._assemble_nd(op.x_n, op.x_o)
        x_i64 = self._uid("aff_i64")
        self.nodes.append(helper.make_node("Cast", [x_f], [x_i64], to=TensorProto.INT64))
        c0 = self._const_i64_scalar(0)
        if op.signed:
            ge = self._uid("aff_neg")
            self.nodes.append(helper.make_node("GreaterOrEqual", [x_i64, self._const_i64_scalar(32768)], [ge]))
            cl = self._uid("aff_spos")
            self.nodes.append(helper.make_node("Where", [ge, c0, x_i64], [cl]))
            x_i64 = cl

        k_arr = np.asarray(op.k_q8, dtype=np.int64)
        b_arr = np.asarray(op.b_q8, dtype=np.int64)
        th_arr = np.asarray(op.th, dtype=np.int64)
        # Compact mod-4 broadcast if n_e % 4 == 0: reshape [n_e // 4, 4] and broadcast 4-element vectors
        if n_e % 4 == 0:
            x_2d = self._emit_reshape(x_i64, [n_e // 4, 4])
            k_n = self._add_init_dedup("aff_k4", k_arr)
            b_n = self._add_init_dedup("aff_b4", b_arr)
            th_n = self._add_init_dedup("aff_th4", th_arr)
            in_t = x_2d
        else:
            idx = np.arange(n_e) & 3
            k_n = self._add_init_dedup("aff_k", k_arr[idx])
            b_n = self._add_init_dedup("aff_b", b_arr[idx])
            th_n = self._add_init_dedup("aff_th", th_arr[idx])
            in_t = x_i64

        mul = self._uid("aff_mul")
        self.nodes.append(helper.make_node("Mul", [in_t, k_n], [mul]))
        acc = self._uid("aff_acc")
        self.nodes.append(helper.make_node("Add", [mul, b_n], [acc]))
        is_neg = self._uid("aff_lt0")
        self.nodes.append(helper.make_node("Less", [acc, c0], [is_neg]))
        acc_pos = self._uid("aff_pos")
        self.nodes.append(helper.make_node("Max", [acc, c0], [acc_pos]))
        acc_rnd = self._uid("aff_rnd")
        self.nodes.append(helper.make_node("Add", [acc_pos, self._const_i64_scalar(128)], [acc_rnd]))
        acc_sh = self._uid("aff_sh")
        self.nodes.append(helper.make_node("Div", [acc_rnd, self._const_i64_scalar(256)], [acc_sh]))
        clamped = self._uid("aff_min")
        self.nodes.append(helper.make_node("Min", [acc_sh, th_n], [clamped]))
        res_i64 = self._uid("aff_res")
        self.nodes.append(helper.make_node("Where", [is_neg, c0, clamped], [res_i64]))
        res_f = self._uid("aff_f32")
        self.nodes.append(helper.make_node("Cast", [res_i64], [res_f], to=TensorProto.FLOAT))
        if n_e % 4 == 0:
            res_f = self._emit_reshape(res_f, [n_e])
        self._emitted_flat[op.pid] = (res_f, n_e, op.out_shape)

    # Phase 4: Topological Emit + Lightweight ONNX Graph Cleanup

    def _topological_order(self) -> List[int]:
        parents, _, _ = self._build_dag_info()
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
        assert len(order) == len(self.ops), f"IR DAG cycle detected! emitted={len(order)}/{len(self.ops)}"
        return order

    def _cleanup_onnx_graph(self) -> None:
        """Fuse consecutive Reshape chains and prune dead nodes/initializers."""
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

        # 2. Dead node & dead initializer pruning from graph_outputs
        out_names = {o.name for o in self.graph_outputs}
        live_tensors: Set[str] = set(out_names)
        live_nodes_idx: Set[int] = set()
        # Reverse walk (nodes are in topological order)
        for i in range(len(self.nodes) - 1, -1, -1):
            n = self.nodes[i]
            if any(o in live_tensors for o in n.output):
                live_nodes_idx.add(i)
                for inp in n.input:
                    if inp:
                        live_tensors.add(inp)
        self.nodes = [self.nodes[i] for i in range(len(self.nodes)) if i in live_nodes_idx]
        self.initializers = [init for init in self.initializers if init.name in live_tensors]

    def compile(self) -> Any:
        _require_onnx()
        """Compile `self.neu` into a tile-merged, bit-exact standard ONNX opset-17 `ModelProto`."""
        # Phase 1: Trace command stream -> IR
        self._trace_to_ir()

        # Phase 2: Iterative topological tile merging
        self._run_merge_fixed_point()

        # Record post-merge IR counts
        for op in self.ops.values():
            self.stats[f"final_{op.op_type}"] += 1

        # Phase 3: Topological ONNX emission
        order = self._topological_order()
        # Emit inputs in original declaration order first so ONNX input list order matches baseline
        input_pids = [pid for pid in sorted(self.ops) if isinstance(self.ops[pid], IRInput)]
        for pid in input_pids:
            self._emit_ir_input(self.ops[pid])  # type: ignore[arg-type]

        for pid in order:
            op = self.ops[pid]
            if isinstance(op, IRInput):
                continue
            elif isinstance(op, IRYuvCcm):
                self._emit_ir_yuv_ccm(op)
            elif isinstance(op, IRMaxPool):
                self._emit_ir_maxpool(op)
            elif isinstance(op, IRConv):
                self._emit_ir_conv(op)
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

        # Emit graph outputs
        for out in self.outputs:
            cur = self._assemble_nd(out.nids, out.offs)
            if out.is_u8:
                self.nodes.append(helper.make_node("Cast", [cur], [out.gname], to=TensorProto.UINT8))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.UINT8, out.shape))
            elif out.out_bpe == 2:
                self.nodes.append(helper.make_node("Cast", [cur], [out.gname], to=TensorProto.UINT16))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.UINT16, out.shape))
            else:
                self.nodes.append(helper.make_node("Identity", [cur], [out.gname]))
                self.graph_outputs.append(helper.make_tensor_value_info(out.gname, TensorProto.FLOAT, out.shape))

        # Phase 4: Graph cleanup & check
        self._cleanup_onnx_graph()

        graph = helper.make_graph(
            self.nodes,
            name=self.neu.joint_path.stem,
            inputs=self.graph_inputs,
            outputs=self.graph_outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        return model


# Public Export, Verify & Benchmark API

def export_joint_to_onnx_merged(
    joint_path: str | Path,
    out_onnx_path: str | Path,
    wbt_index: int = 0,
    meta: Optional[ModelMeta] = None,
) -> Tuple[Any, Dict[str, int]]:
    """Export an AX620A `.joint` model to a tile-merged, bit-exact standard ONNX opset-17 file."""
    neu = parse_joint_neu(joint_path)
    compiler = AX620AMergedOnnxCompiler(neu, meta=meta, wbt_index=wbt_index)
    model = compiler.compile()
    out_p = Path(out_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_p))
    return model, dict(compiler.stats)


def verify_onnx_vs_native(
    joint_path: str | Path,
    onnx_path: str | Path,
    inputs_raw: Optional[Dict[str, np.ndarray]] = None,
    wbt_index: int = 0,
    meta: Optional[ModelMeta] = None,
    seed: int = 42,
    bench_runs: int = 1,
) -> Dict[str, Any]:
    """Run exported `.onnx` in `onnxruntime` vs bit-exact `AX620ANativeSession`."""
    import onnxruntime as ort

    sess_nat = AX620ANativeSession(joint_path, wbt_index=wbt_index)
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    nat_in: Dict[str, bytes] = {}
    ort_in: Dict[str, np.ndarray] = {}

    for inp_info in ort_sess.get_inputs():
        gname = inp_info.name
        shape = inp_info.shape
        neu_op = gname
        if meta:
            for t in meta.inputs:
                if t.logical_name == gname:
                    neu_op = t.neu_op
                    break
        if inputs_raw is not None and (gname in inputs_raw or neu_op in inputs_raw):
            arr = inputs_raw.get(gname, inputs_raw.get(neu_op))
            dt = np.float32 if inp_info.type == "tensor(float)" else (np.uint16 if inp_info.type == "tensor(uint16)" else np.uint8)
            arr = np.frombuffer(np.ascontiguousarray(arr).tobytes(), dtype=dt).reshape(shape)
        else:
            if inp_info.type == "tensor(float)":
                arr = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
            elif inp_info.type == "tensor(uint16)":
                arr = rng.integers(0, 65536, size=shape, dtype=np.uint16)
            else:
                arr = rng.integers(0, 256, size=shape, dtype=np.uint8)
        ort_in[gname] = arr
        nat_in[neu_op] = arr.tobytes()

    t0 = time.perf_counter()
    nat_out = sess_nat.run_raw(nat_in)
    dt_nat_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup + timed ORT run(s)
    _ = ort_sess.run(None, ort_in)
    lat_ms: List[float] = []
    ort_outs: List[np.ndarray] = []
    for _ in range(max(1, bench_runs)):
        t1 = time.perf_counter()
        ort_outs = ort_sess.run(None, ort_in)
        lat_ms.append((time.perf_counter() - t1) * 1000.0)
    dt_ort_ms = float(np.median(lat_ms))

    max_abs = 0.0
    min_cos = 1.0
    per_out: Dict[str, Dict[str, float]] = {}
    for out_info, o_arr in zip(ort_sess.get_outputs(), ort_outs):
        gname = out_info.name
        neu_op = gname
        is_u8 = out_info.type == "tensor(uint8)"
        is_u16 = out_info.type == "tensor(uint16)"
        if meta:
            for t in meta.outputs:
                if t.logical_name == gname:
                    neu_op = t.neu_op
                    break
        dt = np.uint8 if is_u8 else (np.uint16 if is_u16 else np.float32)
        n_arr = np.frombuffer(nat_out[neu_op], dtype=dt).reshape(o_arr.shape).astype(np.float64)
        o64 = o_arr.astype(np.float64)
        mad = float(np.max(np.abs(n_arr - o64)))
        denom = float(np.linalg.norm(n_arr) * np.linalg.norm(o64))
        cos = float(np.dot(n_arr.ravel(), o64.ravel()) / denom) if denom > 1e-12 else 1.0
        max_abs = max(max_abs, mad)
        min_cos = min(min_cos, cos)
        per_out[gname] = {"max_abs_diff": mad, "cosine_sim": cos}

    return {
        "onnx_path": str(onnx_path),
        "native_ms": round(dt_nat_ms, 2),
        "ort_ms": round(dt_ort_ms, 2),
        "max_abs_diff": max_abs,
        "min_cosine_sim": min_cos,
        "outputs": per_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile a Pulsar v1 .joint model to a tile-merged, bit-exact standard ONNX graph."
    )
    ap.add_argument("joint", type=Path, help="Path to input .joint (or .neu) file")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .onnx file path")
    ap.add_argument("--wbt-index", type=int, default=0, help="Weight bank index (default: 0)")
    ap.add_argument("--verify", action="store_true", help="Verify 0.000e+00 parity against reference runner")
    ap.add_argument("--bench", type=int, default=1, help="Number of timed ORT inference runs")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, _ = export_joint_to_onnx_merged(args.joint, args.output, wbt_index=args.wbt_index)
    dt_exp = (time.perf_counter() - t0) * 1000.0
    ops_c = collections.Counter(n.op_type for n in model.graph.node)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    msg = (
        f"[{args.joint.stem}] {len(model.graph.node)} nodes | ConvI={ops_c['ConvInteger']} "
        f"MP={ops_c['MaxPool']} G={ops_c['Gather']} | {sz_mb:.2f} MB | exp={dt_exp:.0f}ms"
    )
    if args.verify:
        res = verify_onnx_vs_native(args.joint, args.output, wbt_index=args.wbt_index, bench_runs=args.bench)
        msg += f" | ORT={res['ort_ms']:.2f}ms (ref={res['native_ms']:.1f}ms) | err={res['max_abs_diff']:.3e}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()

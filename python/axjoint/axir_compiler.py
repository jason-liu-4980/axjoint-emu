# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Merged-IR to `.axir` binary execution-plan compiler.

Uses `axjoint.ir_compiler.AX620AMergedOnnxCompiler` Phase 1 and Phase 2 to
build the tile-merged IR graph, then:
  1. Prunes ops unreachable from graph outputs.
  2. Absorbs uniform constant spatial H/W border padding into 3x3+ `IRConv`
     padding attributes so padded inputs stay direct views.
  3. Lowers each `(nids, offs)` provenance map into an `AsmNode` tree
     (`DIRECT_VIEW`, `FILL_*`, `AFFINE_ND`, `PAD_ND`, `SPLIT_AXIS`,
     `BLOCK_REPEAT`, `RUNS_1D`, or `GATHER` fallback).
  4. Packs convolution weights into `(group, n_oc16, k4, 16, 4)` or depthwise
     `(kh, kw, C_pad16)` layouts with 64-byte alignment and content-hashed blob
     deduplication (including 65,536-entry IDRC LUTs).
  5. Computes producer slot lifetimes for arena reuse and writes the `.axir`
     container.
"""

from __future__ import annotations

import collections
import hashlib
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .joint import ModelMeta, parse_joint_neu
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
)

AXIR_MAGIC = b"AXIR0001"
AXIR_VERSION = 1

DTYPE_U8 = 0
DTYPE_U16 = 1
DTYPE_F32 = 2

OP_INPUT = 0
OP_CONV = 1
OP_MAXPOOL = 2
OP_YUV_CCM = 3
OP_FMA = 4
OP_PACK = 5
OP_UNPACK = 6
OP_AREA_RESIZE = 7
OP_AFFINE = 8
OP_BILINEAR_RESIZE = 9

WL_SME_16x4 = 0
WL_DW_HWC = 1

ASM_DIRECT_VIEW = 0
ASM_FILL_SCALAR = 1
ASM_FILL_PERIODIC = 2
ASM_FILL_BLOB = 3
ASM_AFFINE_ND = 4
ASM_PAD_ND = 5
ASM_SPLIT_AXIS = 6
ASM_BLOCK_REPEAT = 7
ASM_RUNS_1D = 8
ASM_GATHER = 9


def _bpe_to_dtype(bpe: int) -> int:
    if bpe == 1:
        return DTYPE_U8
    if bpe == 2:
        return DTYPE_U16
    if bpe == 4:
        return DTYPE_F32
    raise ValueError(f"Unsupported bpe={bpe}")


def _i32_bits_to_f32(bits: int) -> float:
    return float(np.asarray([bits], dtype=np.int32).view(np.float32)[0])


def _f32_to_u32_bits(val: float) -> int:
    return int(np.asarray([val], dtype=np.float32).view(np.uint32)[0])


def _const_bits_for_dtype(f32_i32_bits: int, dst_dtype: int) -> int:
    if dst_dtype == DTYPE_F32:
        return int(f32_i32_bits) & 0xFFFFFFFF
    val = _i32_bits_to_f32(int(f32_i32_bits))
    ival = int(round(val))
    if dst_dtype == DTYPE_U8:
        assert 0 <= ival <= 255 and float(ival) == val, f"Non-u8 const {val}"
        return ival & 0xFF
    if dst_dtype == DTYPE_U16:
        assert 0 <= ival <= 65535 and float(ival) == val, f"Non-u16 const {val}"
        return ival & 0xFFFF
    raise ValueError(f"Unknown dst_dtype={dst_dtype}")


def _const_array_for_dtype(offs_i32: np.ndarray, dst_dtype: int) -> np.ndarray:
    f32 = np.ascontiguousarray(offs_i32, dtype=np.int32).view(np.float32)
    if dst_dtype == DTYPE_F32:
        return np.ascontiguousarray(f32, dtype="<f4")
    if dst_dtype == DTYPE_U8:
        return np.ascontiguousarray(np.rint(f32).astype(np.uint8))
    if dst_dtype == DTYPE_U16:
        return np.ascontiguousarray(np.rint(f32).astype("<u2"))
    raise ValueError(f"Unknown dst_dtype={dst_dtype}")


def _build_idrc_lut65536(idrc_cfg: Tuple[int, bool, bool, int, bytes, bytes, bytes]) -> np.ndarray:
    _, in_sign, out_sign, lut_type, starts_b, steps_b, lut_b = idrc_cfg
    starts = np.frombuffer(starts_b, dtype=np.int64)
    steps = np.frombuffer(steps_b, dtype=np.int64)
    lut = np.frombuffer(lut_b, dtype=np.int64)
    x_u16 = np.arange(65536, dtype=np.int64)
    if lut_type in (4, 5) and in_sign:
        x_u16 = x_u16 ^ 0x8000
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
        return np.ascontiguousarray((y_u16 & mask).astype("<f4"))
    if out_sign:
        return np.ascontiguousarray((y_u16 ^ 0x8000).astype(np.uint16).view(np.int16).astype("<f4"))
    return np.ascontiguousarray(y_u16.astype(np.uint16).astype("<f4"))


class AxirBuilder:
    """Serializes a tile-merged AX620A IR graph into a compact 64-byte-aligned `.axir` binary."""

    def __init__(self, compiler: AX620AMergedOnnxCompiler) -> None:
        self.compiler = compiler
        self.stats: Dict[str, int] = collections.Counter()

        # Deduplicated 64-byte-aligned binary blob arena
        self.blob_descs: List[Tuple[int, int]] = []  # (offset, size)
        self.blob_chunks: List[bytes] = []
        self.blob_cursor: int = 0
        self._blob_dedup: Dict[Tuple[int, bytes], int] = {}

        # String table (null-terminated UTF-8)
        self.string_buf = bytearray()
        self._str_dedup: Dict[str, int] = {}

        # Auxiliary int32 & float32 arrays
        self.int32_aux: List[int] = []
        self.f32_aux: List[float] = []

        # Assembly node table
        self.asm_nodes: List[bytes] = []
        self.asm_src_slots: List[Set[int]] = []

        # Live slot mapping: old pid -> dense slot_id
        self.pid_to_slot: Dict[int, int] = {}
        self.slot_dtypes: List[int] = []
        self.slot_lens: List[int] = []

    def add_string(self, s: str) -> int:
        existing = self._str_dedup.get(s)
        if existing is not None:
            return existing
        off = len(self.string_buf)
        self.string_buf.extend(s.encode("utf-8"))
        self.string_buf.append(0)
        self._str_dedup[s] = off
        return off

    def add_blob(self, raw: bytes) -> int:
        h = hashlib.blake2b(raw, digest_size=16).digest()
        key = (len(raw), h)
        existing = self._blob_dedup.get(key)
        if existing is not None:
            return existing
        # Align cursor to 64 bytes
        rem = self.blob_cursor & 63
        if rem:
            pad = 64 - rem
            self.blob_chunks.append(b"\x00" * pad)
            self.blob_cursor += pad
        off = self.blob_cursor
        sz = len(raw)
        self.blob_chunks.append(raw)
        self.blob_cursor += sz
        bid = len(self.blob_descs)
        self.blob_descs.append((off, sz))
        self._blob_dedup[key] = bid
        return bid

    def add_int32_aux(self, vals: Sequence[int]) -> int:
        idx = len(self.int32_aux)
        self.int32_aux.extend(int(v) for v in vals)
        return idx

    def add_f32_aux(self, vals: Sequence[float]) -> int:
        idx = len(self.f32_aux)
        self.f32_aux.extend(float(v) for v in vals)
        return idx

    def _emit_asm_node(
        self,
        kind: int,
        dst_dtype: int,
        shape: Tuple[int, ...],
        src_slot: int = -1,
        param0: int = 0,
        const_bits: int = 0,
        blob_id: int = -1,
        blob_id2: int = -1,
        aux_idx: int = 0,
        deps: Optional[Set[int]] = None,
    ) -> int:
        ndim = len(shape)
        assert 1 <= ndim <= 6, f"Unsupported asm shape ndim={ndim}: {shape}"
        s6 = list(shape) + [1] * (6 - ndim)
        total = 1
        for d in shape:
            total *= int(d)
        packed = struct.pack(
            "<BBBBiiIiiii6iQ",
            kind,
            dst_dtype,
            ndim,
            0,
            int(src_slot),
            int(param0),
            int(const_bits) & 0xFFFFFFFF,
            int(blob_id),
            int(blob_id2),
            int(aux_idx),
            0,
            int(s6[0]),
            int(s6[1]),
            int(s6[2]),
            int(s6[3]),
            int(s6[4]),
            int(s6[5]),
            int(total),
        )
        assert len(packed) == 64
        nid = len(self.asm_nodes)
        self.asm_nodes.append(packed)
        self.asm_src_slots.append(set(deps) if deps else set())
        return nid

    def _try_affine_nd(
        self, slot: int, offs: np.ndarray, dst_dtype: int
    ) -> Optional[int]:
        S = offs.shape
        k = len(S)
        if k > 6:
            return None
        base = int(offs[(0,) * k])
        strides: List[int] = []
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
        aux = self.add_int32_aux(strides)
        self.stats["asm_affine_nd"] += 1
        return self._emit_asm_node(
            ASM_AFFINE_ND,
            dst_dtype,
            S,
            src_slot=slot,
            param0=base,
            aux_idx=aux,
            deps={slot},
        )

    def _try_block_repeat(
        self, nids: np.ndarray, offs: np.ndarray, dst_dtype: int, depth: int
    ) -> Optional[int]:
        S = nids.shape
        k = len(S)
        if k == 1:
            # Only apply 1D block repeat at root (depth == 0) so shape semantics remain 100% flat
            if depth != 0:
                return None
            n_el = S[0]
            if n_el < 64:
                return None
            for blk in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                if n_el % (2 * blk) == 0:
                    nm = nids.reshape(-1, 2, blk)
                    om = offs.reshape(-1, 2, blk)
                    if np.array_equal(nm[:, 0], nm[:, 1]) and np.array_equal(om[:, 0], om[:, 1]):
                        n_grp = n_el // (2 * blk)
                        core_n = nm[:, 0:1, :]  # (n_grp, 1, blk)
                        core_o = om[:, 0:1, :]
                        child = self.build_asm(core_n, core_o, dst_dtype, depth + 1)
                        aux = self.add_int32_aux([1, 2, 1])
                        self.stats["asm_block_repeat"] += 1
                        return self._emit_asm_node(
                            ASM_BLOCK_REPEAT,
                            dst_dtype,
                            (n_grp, 2, blk),
                            src_slot=child,
                            aux_idx=aux,
                            deps=self.asm_src_slots[child],
                        )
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
        child = self.build_asm(cur_n, cur_o, dst_dtype, depth + 1)
        aux = self.add_int32_aux(rep_factors)
        self.stats["asm_block_repeat"] += 1
        return self._emit_asm_node(
            ASM_BLOCK_REPEAT,
            dst_dtype,
            S,
            src_slot=child,
            aux_idx=aux,
            deps=self.asm_src_slots[child],
        )

    def build_asm(
        self, nids: np.ndarray, offs: np.ndarray, dst_dtype: int, depth: int = 0
    ) -> int:
        S = nids.shape
        n_el = int(nids.size)
        assert n_el > 0
        flat_n = nids.reshape(-1)
        flat_o = offs.reshape(-1)

        uniq_nids = np.unique(flat_n)

        # Rule 0: All constant (nid == -1)
        if len(uniq_nids) == 1 and int(uniq_nids[0]) == -1:
            if np.all(flat_o == flat_o[0]):
                cbits = _const_bits_for_dtype(int(flat_o[0]), dst_dtype)
                self.stats["asm_fill_scalar"] += 1
                return self._emit_asm_node(
                    ASM_FILL_SCALAR, dst_dtype, S, const_bits=cbits
                )
            if n_el > 64:
                for p in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024):
                    if p * 4 <= n_el and n_el % p == 0:
                        mat = flat_o.reshape(-1, p)
                        if np.all(mat == mat[:1]):
                            pat_arr = _const_array_for_dtype(mat[0], dst_dtype)
                            bid = self.add_blob(pat_arr.tobytes())
                            self.stats["asm_fill_periodic"] += 1
                            return self._emit_asm_node(
                                ASM_FILL_PERIODIC,
                                dst_dtype,
                                S,
                                param0=p,
                                blob_id=bid,
                            )
            carr = _const_array_for_dtype(flat_o, dst_dtype)
            bid = self.add_blob(carr.tobytes())
            self.stats["asm_fill_blob"] += 1
            return self._emit_asm_node(ASM_FILL_BLOB, dst_dtype, S, blob_id=bid)

        # Rule 1: Single dynamic producer
        if len(uniq_nids) == 1:
            pid = int(uniq_nids[0])
            slot = self.pid_to_slot[pid]
            # Contiguous 1D slice -> ASM_DIRECT_VIEW (zero-copy when root and same dtype)
            if flat_o[-1] - flat_o[0] == n_el - 1 and np.array_equal(
                flat_o, np.arange(flat_o[0], flat_o[0] + n_el, dtype=np.int32)
            ):
                self.stats["asm_direct_view"] += 1
                return self._emit_asm_node(
                    ASM_DIRECT_VIEW,
                    dst_dtype,
                    S,
                    src_slot=slot,
                    param0=int(flat_o[0]),
                    deps={slot},
                )
            # Exact N-D affine
            aff = self._try_affine_nd(slot, offs, dst_dtype)
            if aff is not None:
                return aff
            # Block repeat
            if depth < 3:
                rep = self._try_block_repeat(nids, offs, dst_dtype, depth)
                if rep is not None:
                    return rep
            # Single-PID C-run slab split (e.g. SpaceToDepth / 5x5 / 7x7 channel-packed rows)
            if depth < 4 and n_el >= 256 and len(S) >= 2 and 2 <= S[-1] <= 2048:
                c_mat = offs.reshape(-1, S[-1])
                c_diffs = c_mat[:, 1:] - c_mat[:, :-1]
                non_unit = np.any(c_diffs != 1, axis=0)
                c_trans = np.flatnonzero(non_unit) + 1
                if 1 <= len(c_trans) <= 15:
                    splits = [0] + c_trans.tolist() + [S[-1]]
                    children: List[int] = []
                    aux_vals: List[int] = []
                    deps: Set[int] = set()
                    for s0, s1 in zip(splits[:-1], splits[1:]):
                        ch = self.build_asm(nids[..., s0:s1], offs[..., s0:s1], dst_dtype, depth + 1)
                        children.append(ch)
                        deps.update(self.asm_src_slots[ch])
                    for ch, s0, s1 in zip(children, splits[:-1], splits[1:]):
                        aux_vals.extend([ch, s0, s1 - s0])
                    aux = self.add_int32_aux(aux_vals)
                    self.stats["asm_split_axis"] += 1
                    return self._emit_asm_node(
                        ASM_SPLIT_AXIS,
                        dst_dtype,
                        S,
                        src_slot=len(S) - 1,
                        param0=len(children),
                        aux_idx=aux,
                        deps=deps,
                    )

        # Rule 2: Uniform Constant Border Pad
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
                outside_mask = np.ones(S, dtype=bool)
                box = tuple(slice(lo[ax], hi[ax]) for ax in range(len(S)))
                outside_mask[box] = False
                out_o = offs[outside_mask]
                if np.all(out_o == out_o[0]):
                    child = self.build_asm(nids[box], offs[box], dst_dtype, depth + 1)
                    cbits = _const_bits_for_dtype(int(out_o[0]), dst_dtype)
                    aux = self.add_int32_aux(lo + hi)
                    self.stats["asm_pad_nd"] += 1
                    return self._emit_asm_node(
                        ASM_PAD_ND,
                        dst_dtype,
                        S,
                        src_slot=child,
                        const_bits=cbits,
                        aux_idx=aux,
                        deps=self.asm_src_slots[child],
                    )

        # Rule 3: Multi-dimensional Axis Partition / Split-Axis
        if depth < 4 and len(S) >= 2 and len(uniq_nids) >= 2:
            best_ax = -1
            best_splits: Optional[List[int]] = None
            best_score = (10**9, 10**9)
            for ax in range(len(S)):
                d = S[ax]
                if d <= 1:
                    continue
                n_ax = np.moveaxis(nids, ax, 0)
                n_flat = n_ax.reshape(d, -1)
                is_pure = bool(np.all(n_flat == n_flat[:, :1]))
                if is_pure:
                    col0 = n_flat[:, 0]
                    trans = np.flatnonzero(col0[1:] != col0[:-1]) + 1
                    n_slabs = len(trans) + 1
                    if 2 <= n_slabs <= 64:
                        score = (0, n_slabs)
                        if score < best_score:
                            best_score = score
                            best_ax = ax
                            best_splits = [0] + trans.tolist() + [d]
                else:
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
                children = []
                aux_vals = []
                deps = set()
                for s0, s1 in zip(best_splits[:-1], best_splits[1:]):
                    sl_obj = [slice(None)] * len(S)
                    sl_obj[best_ax] = slice(s0, s1)
                    ch = self.build_asm(nids[tuple(sl_obj)], offs[tuple(sl_obj)], dst_dtype, depth + 1)
                    children.append(ch)
                    deps.update(self.asm_src_slots[ch])
                for ch, s0, s1 in zip(children, best_splits[:-1], best_splits[1:]):
                    aux_vals.extend([ch, s0, s1 - s0])
                aux = self.add_int32_aux(aux_vals)
                self.stats["asm_split_axis"] += 1
                return self._emit_asm_node(
                    ASM_SPLIT_AXIS,
                    dst_dtype,
                    S,
                    src_slot=best_ax,
                    param0=len(children),
                    aux_idx=aux,
                    deps=deps,
                )

        # Rule 4: Multi-PID block repeat
        if depth < 3 and len(S) >= 2:
            rep = self._try_block_repeat(nids, offs, dst_dtype, depth)
            if rep is not None:
                return rep

        # Rule 5: 1D contiguous-run copy (<= 32 runs)
        change = np.empty(n_el, dtype=bool)
        change[0] = True
        change[1:] = (
            (flat_n[1:] != flat_n[:-1])
            | ((flat_n[1:] >= 0) & (flat_o[1:] != flat_o[:-1] + 1))
            | ((flat_n[1:] == -1) & (flat_o[1:] != flat_o[:-1]))
        )
        run_starts = np.flatnonzero(change)
        if len(run_starts) <= 32:
            run_ends = np.append(run_starts[1:], n_el)
            aux_vals = []
            deps = set()
            for rs, re in zip(run_starts, run_ends):
                pid = int(flat_n[rs])
                rlen = int(re - rs)
                if pid == -1:
                    cbits = _const_bits_for_dtype(int(flat_o[rs]), dst_dtype)
                    # Store as signed int32 bit pattern
                    cbits_i32 = struct.unpack("<i", struct.pack("<I", cbits))[0]
                    aux_vals.extend([-1, cbits_i32, rlen])
                else:
                    slot = self.pid_to_slot[pid]
                    deps.add(slot)
                    aux_vals.extend([slot, int(flat_o[rs]), rlen])
            aux = self.add_int32_aux(aux_vals)
            self.stats["asm_runs_1d"] += 1
            return self._emit_asm_node(
                ASM_RUNS_1D,
                dst_dtype,
                S,
                param0=len(run_starts),
                aux_idx=aux,
                deps=deps,
            )

        # Rule 6: Deduplicated Gather fallback
        self.stats["asm_gather"] += 1
        self.stats["asm_gather_elems"] += n_el
        has_const = bool(int(uniq_nids[0]) == -1)
        const_u32: Optional[np.ndarray] = None
        const_bid = -1
        cur_base = 0
        if has_const:
            const_mask = flat_n == -1
            const_u32 = np.unique(flat_o[const_mask].view(np.uint32))
            const_arr = _const_array_for_dtype(const_u32.view(np.int32), dst_dtype)
            const_bid = self.add_blob(const_arr.tobytes())
            cur_base += len(const_u32)

        pool_aux: List[int] = []
        base_map: Dict[int, int] = {}
        deps = set()
        n_pool = 0
        for pid_v in uniq_nids:
            pid_i = int(pid_v)
            if pid_i < 0:
                continue
            slot = self.pid_to_slot[pid_i]
            deps.add(slot)
            base_map[pid_i] = cur_base
            pool_aux.extend([slot, cur_base])
            cur_base += self.slot_lens[slot]
            n_pool += 1

        gidx = np.empty(n_el, dtype=np.int32)
        for pid_v in uniq_nids:
            pid_i = int(pid_v)
            mask = flat_n == pid_i
            if pid_i == -1:
                assert const_u32 is not None
                gidx[mask] = np.searchsorted(const_u32, flat_o[mask].view(np.uint32)).astype(np.int32)
            else:
                gidx[mask] = (base_map[pid_i] + flat_o[mask]).astype(np.int32)
        gidx_bid = self.add_blob(np.ascontiguousarray(gidx, dtype="<i4").tobytes())
        aux = self.add_int32_aux(pool_aux)
        return self._emit_asm_node(
            ASM_GATHER,
            dst_dtype,
            S,
            src_slot=len(const_u32) if const_u32 is not None else 0,
            param0=n_pool,
            blob_id=const_bid,
            blob_id2=gidx_bid,
            aux_idx=aux,
            deps=deps,
        )

    def _absorb_conv_spatial_pad(self, op: IRConv) -> None:
        """Absorb uniform constant H/W border padding directly into 3x3+ IRConv pad attrs."""
        kh, kw = int(op.w_c.shape[2]), int(op.w_c.shape[3])
        if kh <= 1 and kw <= 1:
            return
        x_n, x_o = op.x_n, op.x_o  # (N, H, W, C)
        N, H, W, C = x_n.shape
        if not np.any(x_n == -1):
            return
        dyn = x_n != -1
        if not np.any(dyn):
            return
        # Check if N and C are fully covered (no pad along N or C)
        any_h = dyn.any(axis=(0, 2, 3))
        any_w = dyn.any(axis=(0, 1, 3))
        any_n = dyn.any(axis=(1, 2, 3))
        any_c = dyn.any(axis=(0, 1, 2))
        if not (bool(any_n[0]) and bool(any_n[-1]) and bool(any_c[0]) and bool(any_c[-1])):
            return
        h_idx = np.flatnonzero(any_h)
        w_idx = np.flatnonzero(any_w)
        lo_h, hi_h = int(h_idx[0]), int(h_idx[-1]) + 1
        lo_w, hi_w = int(w_idx[0]), int(w_idx[-1]) + 1
        if lo_h == 0 and hi_h == H and lo_w == 0 and hi_w == W:
            return
        outside = np.ones((N, H, W, C), dtype=bool)
        outside[:, lo_h:hi_h, lo_w:hi_w, :] = False
        if np.any(x_n[outside] != -1):
            return
        out_o = x_o[outside]
        if not np.all(out_o == out_o[0]):
            return
        val_f = _i32_bits_to_f32(int(out_o[0]))
        val_i = int(round(val_f))
        max_v = 255 if op.if_bit == 8 else 65535
        if float(val_i) != val_f or not (0 <= val_i <= max_v):
            return
        has_existing_pad = (op.pt > 0 or op.pb > 0 or op.pl > 0 or op.pr > 0)
        if has_existing_pad and op.pv_raw != val_i:
            return
        # Uniform border pad matches conv padding; absorb into IRConv attributes.
        op.x_n = np.ascontiguousarray(x_n[:, lo_h:hi_h, lo_w:hi_w, :])
        op.x_o = np.ascontiguousarray(x_o[:, lo_h:hi_h, lo_w:hi_w, :])
        op.pt += lo_h
        op.pb += H - hi_h
        op.pl += lo_w
        op.pr += W - hi_w
        op.pv_raw = val_i
        self.stats["absorbed_conv_spatial_pad"] += 1

    def build(self) -> bytes:
        c = self.compiler
        order = c._topological_order()

        # Prune dead ops unreachable from outputs (preserve IRInput declaration order).
        live: Set[int] = set()
        stack: List[int] = []
        for out in c.outputs:
            for v in np.unique(out.nids):
                vi = int(v)
                if vi >= 0 and vi not in live:
                    live.add(vi)
                    stack.append(vi)
        while stack:
            u = stack.pop()
            for p in c.ops[u].src_pids():
                if p not in live:
                    live.add(p)
                    stack.append(p)

        input_pids = [pid for pid in sorted(c.ops) if isinstance(c.ops[pid], IRInput)]
        for pid in input_pids:
            live.add(pid)
        ordered_pids = input_pids + [pid for pid in order if pid in live and not isinstance(c.ops[pid], IRInput)]

        num_slots = len(ordered_pids)
        num_inputs = len(input_pids)
        for slot, pid in enumerate(ordered_pids):
            self.pid_to_slot[pid] = slot
            op = c.ops[pid]
            self.slot_dtypes.append(_bpe_to_dtype(op.out_bpe))
            self.slot_lens.append(int(op.out_len))

        # Build OpDesc metadata (two-pass for last_use_op)
        op_records: List[Dict[str, Any]] = []
        last_use = [-1] * num_slots

        for slot, pid in enumerate(ordered_pids):
            op = c.ops[pid]
            out_dt = self.slot_dtypes[slot]
            out_shape = list(op.out_shape)
            assert 1 <= len(out_shape) <= 6
            s6 = out_shape + [1] * (6 - len(out_shape))
            ival = [0] * 30
            lval = [0] * 4
            used_slots: Set[int] = set()

            if isinstance(op, IRInput):
                op_type = OP_INPUT
                ival[0] = self.add_string(op.gname)
                ival[1] = self.add_string(op.neu_name)

            elif isinstance(op, IRConv):
                op_type = OP_CONV
                self._absorb_conv_spatial_pad(op)
                in_dt = DTYPE_U8 if op.if_bit == 8 else DTYPE_U16
                in_asm = self.build_asm(op.x_n, op.x_o, in_dt)
                used_slots.update(self.asm_src_slots[in_asm])

                N, H, W, C = op.x_n.shape
                _, out_h, out_w, out_ch = op.out_shape
                kh, kw = int(op.w_c.shape[2]), int(op.w_c.shape[3])
                group = int(op.group)
                c_g = C // group
                oc_g = out_ch // group

                w_i64 = op.w_c.astype(np.int64)  # (out_ch, c_g, kh, kw)
                sum_wc = w_i64.sum(axis=(1, 2, 3))  # (out_ch,)

                is_dw = (group == C and C > 1 and out_ch == C and op.if_bit == 8 and not op.ftr_offset0)
                if is_dw:
                    wlayout = WL_DW_HWC
                    c_pad16 = ((C + 15) // 16) * 16
                    # w_c: (C, 1, kh, kw) -> (kh, kw, C) -> pad C to c_pad16
                    w_hwc = np.transpose(op.w_c[:, 0, :, :], (1, 2, 0))
                    w_pad = np.zeros((kh, kw, c_pad16), dtype=np.int8)
                    w_pad[:, :, :C] = w_hwc
                    w_bid = self.add_blob(np.ascontiguousarray(w_pad).tobytes())

                    sc_pad = np.zeros(c_pad16, dtype="<f4")
                    sc_pad[:C] = op.scale
                    bi_pad = np.zeros(c_pad16, dtype="<f4")
                    bi_pad[:C] = op.bias
                    off_pad = np.zeros(c_pad16, dtype="<i4")
                    off_pad[:C] = (-255 * sum_wc).astype(np.int32)
                    sc_bid = self.add_blob(sc_pad.tobytes())
                    bi_bid = self.add_blob(bi_pad.tobytes())
                    off_bid = self.add_blob(off_pad.tobytes())
                else:
                    wlayout = WL_SME_16x4
                    oc_g_pad16 = ((oc_g + 15) // 16) * 16
                    n_oc16 = oc_g_pad16 // 16
                    K = kh * kw * c_g
                    k_pad4 = ((K + 3) // 4) * 4
                    k4 = k_pad4 // 4
                    # (group, oc_g, c_g, kh, kw) -> (group, oc_g, kh, kw, c_g) -> (group, oc_g, K)
                    w_g = np.transpose(op.w_c.reshape(group, oc_g, c_g, kh, kw), (0, 1, 3, 4, 2)).reshape(group, oc_g, K)
                    w_padded = np.zeros((group, oc_g_pad16, k_pad4), dtype=np.int8)
                    w_padded[:, :oc_g, :K] = w_g
                    # Pack to (group, n_oc16, k4, 16, 4)
                    w_pack = np.ascontiguousarray(
                        np.transpose(w_padded.reshape(group, n_oc16, 16, k4, 4), (0, 1, 3, 2, 4))
                    )
                    w_bid = self.add_blob(w_pack.tobytes())

                    sc_pad = np.zeros((group, oc_g_pad16), dtype="<f4")
                    sc_pad[:, :oc_g] = op.scale.reshape(group, oc_g)
                    bi_pad = np.zeros((group, oc_g_pad16), dtype="<f4")
                    bi_pad[:, :oc_g] = op.bias.reshape(group, oc_g)
                    sc_bid = self.add_blob(sc_pad.tobytes())
                    bi_bid = self.add_blob(bi_pad.tobytes())

                    if op.if_bit == 8:
                        off_pad = np.zeros((group, oc_g_pad16), dtype="<i4")
                        off_pad[:, :oc_g] = (-255 * sum_wc).astype(np.int32).reshape(group, oc_g)
                        off_bid = self.add_blob(off_pad.tobytes())
                    else:
                        off_pad64 = np.zeros((group, oc_g_pad16), dtype="<i8")
                        off_pad64[:, :oc_g] = (-65535 * sum_wc).astype(np.int64).reshape(group, oc_g)
                        off_bid = self.add_blob(off_pad64.tobytes())

                ival[0] = in_asm
                ival[1], ival[2], ival[3], ival[4] = int(N), int(H), int(W), int(C)
                ival[5], ival[6], ival[7] = int(out_h), int(out_w), int(out_ch)
                ival[8], ival[9] = int(op.pre_pool_oh), int(op.pre_pool_ow)
                ival[10], ival[11], ival[12], ival[13] = kh, kw, int(op.sh), int(op.sw)
                ival[14], ival[15], ival[16], ival[17] = int(op.pt), int(op.pb), int(op.pl), int(op.pr)
                ival[18], ival[19], ival[20] = group, int(op.pv_raw), int(op.if_bit)
                ival[21], ival[22] = int(op.pm), int(op.out_bit)
                ival[23], ival[24] = int(op.lp), int(op.pp)
                ival[25] = wlayout
                ival[26], ival[27], ival[28], ival[29] = w_bid, sc_bid, bi_bid, off_bid
                lval[0] = (1 if op.oftr_signed else 0) | (2 if op.ftr_offset0 else 0)

            elif isinstance(op, IRMaxPool):
                op_type = OP_MAXPOOL
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U8)
                used_slots.update(self.asm_src_slots[in_asm])
                N, H, W, C = op.x_n.shape
                ival[0] = in_asm
                ival[1], ival[2], ival[3], ival[4] = int(N), int(H), int(W), int(C)
                ival[5], ival[6] = int(op.lp), int(op.pp)

            elif isinstance(op, IRYuvCcm):
                op_type = OP_YUV_CCM
                yuv_in_dt = DTYPE_U16 if op.bit == 16 else DTYPE_U8
                y_asm = self.build_asm(op.y_n, op.y_o, yuv_in_dt)
                uv_asm = self.build_asm(op.uv_n, op.uv_o, yuv_in_dt)
                used_slots.update(self.asm_src_slots[y_asm])
                used_slots.update(self.asm_src_slots[uv_asm])
                H, W = op.y_n.shape
                ival[0], ival[1] = y_asm, uv_asm
                ival[2], ival[3], ival[4] = int(H), int(W), int(op.fmt_42x)
                M_i32 = np.rint(op.M).astype(np.int32)
                O_i32 = np.rint(op.O).astype(np.int32)
                idx_m = 5
                for r in range(4):
                    for col in range(3):
                        ival[idx_m] = int(M_i32[r, col])
                        idx_m += 1
                for r in range(4):
                    ival[17 + r] = int(O_i32[r])
                ival[21] = int(op.shift)
                ival[22] = (1 << int(op.bit)) - 1

            elif isinstance(op, IRFma):
                op_type = OP_FMA
                fma_flags = 0
                for ci in range(4):
                    ch = op.ch_inputs[ci]
                    if ch is None:
                        ival[ci] = -1
                        ival[4 + ci] = 0
                        ival[8 + ci] = 0
                        ival[12 + ci] = 0
                    else:
                        cn, co, offs_tup = ch
                        ch_asm = self.build_asm(cn, co, DTYPE_F32)
                        used_slots.update(self.asm_src_slots[ch_asm])
                        ival[ci] = ch_asm
                        ival[4 + ci] = int(len(cn))
                        if len(offs_tup) > 0:
                            ival[8 + ci] = self.add_f32_aux(offs_tup)
                            ival[12 + ci] = len(offs_tup)
                        else:
                            ival[8 + ci] = 0
                            ival[12 + ci] = 0
                        dm = op.ch_in_modes[ci]
                        dec_code = 1 if dm == 2 else (2 if dm == 4 else (3 if dm == 0 else 0))
                        fma_flags |= dec_code << (2 * ci)
                if op.ftz:
                    fma_flags |= 1 << 8
                lval[0] = fma_flags

                if op.stats_cfg is not None:
                    gl, times, do_abs, method, scale, pix_rep = op.stats_cfg
                    ival[16] = 1
                    ival[17], ival[18], ival[19] = int(gl), int(times), int(do_abs)
                    ival[20], ival[21] = int(method), int(pix_rep)
                    ival[22] = struct.unpack("<i", struct.pack("<f", float(scale)))[0]
                else:
                    ival[16] = 0

                if op.idrc_cfg is not None:
                    exp_off, in_sign, _, lut_type, _, _, _ = op.idrc_cfg
                    lut_tbl = _build_idrc_lut65536(op.idrc_cfg)
                    lut_bid = self.add_blob(lut_tbl.tobytes())
                    ival[23] = 1
                    ival[24] = int(exp_off)
                    ival[25] = 0 if lut_type in (4, 5) else (1 if in_sign else 0)
                    ival[26] = lut_bid
                else:
                    ival[23] = 0
                    ival[26] = -1

                ival[27] = int(op.out_mode)
                ival[28] = len(op.wiring)
                w_aux: List[int] = []
                for left, right, cvals in op.wiring:
                    if len(cvals) > 0:
                        c_idx = self.add_f32_aux(cvals)
                        c_len = len(cvals)
                    else:
                        c_idx = 0
                        c_len = 0
                    w_aux.extend([int(left), int(right), c_idx, c_len])
                ival[29] = self.add_int32_aux(w_aux)

            elif isinstance(op, IRPack):
                op_type = OP_PACK
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U8)
                used_slots.update(self.asm_src_slots[in_asm])
                ival[0] = in_asm
                ival[1] = int(op.pack_mode)

            elif isinstance(op, IRUnpack):
                op_type = OP_UNPACK
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U16)
                used_slots.update(self.asm_src_slots[in_asm])
                ival[0] = in_asm
                ival[1] = int(op.unpack_mode)

            elif isinstance(op, IRAreaResize):
                op_type = OP_AREA_RESIZE
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U16)
                used_slots.update(self.asm_src_slots[in_asm])
                ival[0] = in_asm
                ival[1], ival[2] = int(op.in_h), int(op.in_w)
                ival[3], ival[4], ival[5] = int(op.out_h), int(op.out_w), int(op.ch)
                ival[6], ival[7] = int(op.kw), int(op.kh)
                ival[8], ival[9] = 1 if op.in_signed else 0, 1 if op.out_signed else 0

            elif isinstance(op, IRAffine):
                op_type = OP_AFFINE
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U16)
                used_slots.update(self.asm_src_slots[in_asm])
                ival[0] = in_asm
                ival[1] = 1 if op.signed else 0
                for j in range(4):
                    ival[2 + j] = int(op.k_q8[j])
                    ival[6 + j] = int(op.th[j])
                    lval[j] = int(op.b_q8[j])

            elif isinstance(op, IRBilinearResize):
                op_type = OP_BILINEAR_RESIZE
                in_asm = self.build_asm(op.x_n, op.x_o, DTYPE_U16)
                used_slots.update(self.asm_src_slots[in_asm])
                ival[0] = in_asm
                ival[1], ival[2] = int(op.in_h), int(op.in_w)
                ival[3], ival[4], ival[5] = int(op.out_h), int(op.out_w), int(op.ch)
                ival[6], ival[7] = 1 if op.in_signed else 0, 1 if op.out_signed else 0
                lval[0], lval[1] = int(op.start_h), int(op.step_h)
                lval[2], lval[3] = int(op.start_w), int(op.step_w)

            else:
                raise NotImplementedError(f"Unhandled IR op type: {op.op_type}")

            for s in used_slots:
                if slot > last_use[s]:
                    last_use[s] = slot

            op_records.append(
                {
                    "op_type": op_type,
                    "out_dtype": out_dt,
                    "out_elems": int(op.out_len),
                    "out_ndim": len(out_shape),
                    "s6": s6,
                    "ival": ival,
                    "lval": lval,
                }
            )

        # Build OutputDescs and mark their dependencies alive through num_slots
        out_descs_bytes: List[bytes] = []
        for out in c.outputs:
            out_dt = _bpe_to_dtype(out.out_bpe)
            asm_idx = self.build_asm(out.nids, out.offs, out_dt)
            for s in self.asm_src_slots[asm_idx]:
                last_use[s] = num_slots
            g_off = self.add_string(out.gname)
            n_off = self.add_string(out.neu_name)
            sh = list(out.shape)
            assert 1 <= len(sh) <= 6
            s6 = sh + [1] * (6 - len(sh))
            total = 1
            for d in sh:
                total *= int(d)
            packed = struct.pack(
                "<IIIIii6iQ",
                g_off,
                n_off,
                out_dt,
                len(sh),
                asm_idx,
                0,
                int(s6[0]),
                int(s6[1]),
                int(s6[2]),
                int(s6[3]),
                int(s6[4]),
                int(s6[5]),
                int(total),
            )
            assert len(packed) == 56
            out_descs_bytes.append(packed)

        # Pack OpDescs with finalized last_use_op
        op_descs_bytes: List[bytes] = []
        for slot, rec in enumerate(op_records):
            packed = struct.pack(
                "<IIQIi6i30i4q",
                rec["op_type"],
                rec["out_dtype"],
                rec["out_elems"],
                rec["out_ndim"],
                last_use[slot],
                *rec["s6"],
                *rec["ival"],
                *rec["lval"],
            )
            assert len(packed) == 200
            op_descs_bytes.append(packed)

        # Pad final blob arena to 64 bytes
        rem = self.blob_cursor & 63
        if rem:
            self.blob_chunks.append(b"\x00" * (64 - rem))
            self.blob_cursor += 64 - rem

        header = struct.pack(
            "<8s10IQQ",
            AXIR_MAGIC,
            AXIR_VERSION,
            num_slots,
            num_inputs,
            len(out_descs_bytes),
            len(self.asm_nodes),
            len(self.blob_descs),
            len(self.string_buf),
            len(self.int32_aux),
            len(self.f32_aux),
            0,
            self.blob_cursor,
            0,
        )
        assert len(header) == 64

        out_buf = bytearray()
        out_buf.extend(header)
        for b in op_descs_bytes:
            out_buf.extend(b)
        for b in out_descs_bytes:
            out_buf.extend(b)
        for b in self.asm_nodes:
            out_buf.extend(b)
        for off, sz in self.blob_descs:
            out_buf.extend(struct.pack("<QQ", off, sz))
        out_buf.extend(self.string_buf)
        if self.int32_aux:
            out_buf.extend(np.asarray(self.int32_aux, dtype="<i4").tobytes())
        if self.f32_aux:
            out_buf.extend(np.asarray(self.f32_aux, dtype="<f4").tobytes())
        # Align blob arena start in file to 64 bytes
        pad_pre = (64 - (len(out_buf) & 63)) & 63
        if pad_pre:
            out_buf.extend(b"\x00" * pad_pre)
        for ch in self.blob_chunks:
            out_buf.extend(ch)
        return bytes(out_buf)


def compile_joint_to_axir(
    joint_path: str | Path,
    out_axir_path: str | Path,
    wbt_index: int = 0,
    meta: Optional[ModelMeta] = None,
) -> Dict[str, Any]:
    """Compile an AX620A `.joint` model into a compact binary `.axir` execution plan."""
    t0 = time.perf_counter()
    neu = parse_joint_neu(joint_path)
    compiler = AX620AMergedOnnxCompiler(neu, meta=meta, wbt_index=wbt_index)
    compiler._trace_to_ir()
    compiler._run_merge_fixed_point()
    builder = AxirBuilder(compiler)
    blob = builder.build()
    out_p = Path(out_axir_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write via temp file to avoid partial reads during parallel compilation
    tmp_p = out_p.with_suffix(f".tmp.{id(blob)}")
    tmp_p.write_bytes(blob)
    tmp_p.replace(out_p)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "axir_path": str(out_p),
        "size_bytes": len(blob),
        "compile_ms": round(dt_ms, 1),
        "num_ops": len(builder.pid_to_slot),
        "stats": dict(builder.stats),
    }

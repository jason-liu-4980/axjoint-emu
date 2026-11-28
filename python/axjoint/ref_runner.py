# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Reference AX620A/AX630A/AX720 `.joint` command-stream interpreter (Python + PyTorch).

Executes Pulsar v1 hardware command streams (``LD``, ``FETCH``, ``CONV``,
``MV``, ``ST`` and DMA SubIPs ``yuv_format``, ``ccm``, ``padding``, ``byte_crop``,
``pack``, ``unpack``, ``fma``, ``area_resize``, ``affine``) with bit-exact
hardware arithmetic.

The DMA/SubIP helpers require only NumPy. PyTorch is imported lazily when
instantiating ``AX620ANativeSession``.
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .joint import JointNeuData, parse_joint_neu, unpack_wbt_weights
from .wire_pb import CROSSBAR_LEFT_NAMES, CROSSBAR_RIGHT_NAMES

torch: Any = None
F: Any = None


def _require_torch() -> None:
    global torch, F
    if torch is None:
        try:
            import torch as _torch
            import torch.nn.functional as _F
        except ImportError as exc:
            raise ImportError(
                "AX620ANativeSession requires PyTorch (install with `pip install 'axjoint-emu[ref]'`). "
                "For zero-PyTorch execution, use the native C++/Metal runtime (`axjoint.session`)."
            ) from exc
        torch = _torch
        F = _F


# DMA helpers (Detail strided I/O + SubIPs)

def _get_addrs(detail: Any) -> List[int]:
    if len(detail.addr):
        return [int(x) for x in detail.addr]
    return [int(x) for x in detail.__deprecated__addr]


def _dma_read_detail(mem: bytearray, detail: Any) -> bytearray:
    """Read raw byte stream described by a `Detail` (supports 1D-4D nested step/times)."""
    addrs = _get_addrs(detail)
    sub = int(detail.subsize)
    if not addrs or sub == 0:
        return bytearray()
    steps = [int(x) for x in detail.step]
    times = [int(x) for x in detail.times]
    if len(addrs) > 1:
        # Virtual scatter-gather contiguous buffer across [(addr[k], addrsize[k])]
        addrsizes = [int(x) for x in detail.addrsize]
        assert len(addrsizes) == len(addrs), f"addr/addrsize len mismatch: {addrs} vs {addrsizes}"
        mv_src = memoryview(mem)
        virt = bytearray(sum(addrsizes))
        vp = 0
        for a, sz in zip(addrs, addrsizes):
            virt[vp : vp + sz] = mv_src[a : a + sz]
            vp += sz
        mem = virt
        base = 0
    else:
        base = addrs[0]
    ndim = len(times)
    if ndim == 0:
        return bytearray(mem[base : base + sub])

    total_chunks = 1
    for t in times:
        total_chunks *= t
    out = bytearray(total_chunks * sub)
    mv_mem = memoryview(mem)
    mv_out = memoryview(out)

    # Fast path: contiguous 1D
    if ndim == 1:
        st0 = steps[0]
        t0 = times[0]
        if st0 == sub:
            nbytes = t0 * sub
            mv_out[:nbytes] = mv_mem[base : base + nbytes]
            return out
        # Vectorized strided 1D read via NumPy
        arr = np.frombuffer(mem, dtype=np.uint8)
        offs = base + np.arange(t0, dtype=np.int64)[:, None] * st0 + np.arange(sub, dtype=np.int64)[None, :]
        mv_out[:] = arr[offs].tobytes()
        return out

    # General 2D/3D/4D nested loop: outer dim is times[-1], inner dim is times[0]
    pos = 0
    if ndim == 2:
        s0, s1 = steps[0], steps[1]
        t0, t1 = times[0], times[1]
        for i1 in range(t1):
            a1 = base + i1 * s1
            for i0 in range(t0):
                a = a1 + i0 * s0
                mv_out[pos : pos + sub] = mv_mem[a : a + sub]
                pos += sub
    elif ndim == 3:
        s0, s1, s2 = steps[0], steps[1], steps[2]
        t0, t1, t2 = times[0], times[1], times[2]
        for i2 in range(t2):
            a2 = base + i2 * s2
            for i1 in range(t1):
                a1 = a2 + i1 * s1
                for i0 in range(t0):
                    a = a1 + i0 * s0
                    mv_out[pos : pos + sub] = mv_mem[a : a + sub]
                    pos += sub
    elif ndim == 4:
        s0, s1, s2, s3 = steps[0], steps[1], steps[2], steps[3]
        t0, t1, t2, t3 = times[0], times[1], times[2], times[3]
        for i3 in range(t3):
            a3 = base + i3 * s3
            for i2 in range(t2):
                a2 = a3 + i2 * s2
                for i1 in range(t1):
                    a1 = a2 + i1 * s1
                    for i0 in range(t0):
                        a = a1 + i0 * s0
                        mv_out[pos : pos + sub] = mv_mem[a : a + sub]
                        pos += sub
    else:
        raise NotImplementedError(f"Unsupported Detail ndim={ndim}")
    return out


def _dma_write_detail(mem: bytearray, detail: Any, data: bytes | bytearray | memoryview) -> None:
    """Write raw byte stream into `mem` according to `Detail` (supports 1D-4D nested step/times)."""
    addrs = _get_addrs(detail)
    sub = int(detail.subsize)
    if not addrs or sub == 0:
        return
    steps = [int(x) for x in detail.step]
    times = [int(x) for x in detail.times]
    if len(addrs) > 1:
        raise NotImplementedError(f"Ringbuffer multi-addr Detail write not yet implemented: addrs={addrs}")

    base = addrs[0]
    ndim = len(times)
    mv_mem = memoryview(mem)
    mv_in = memoryview(data)
    if ndim == 0:
        mv_mem[base : base + sub] = mv_in[:sub]
        return

    if ndim == 1:
        st0 = steps[0]
        t0 = times[0]
        if st0 == sub:
            nbytes = t0 * sub
            mv_mem[base : base + nbytes] = mv_in[:nbytes]
            return
        # Strided 1D write via a NumPy buffer view directly into mem.
        mem_arr = np.frombuffer(mem, dtype=np.uint8)
        src_arr = np.frombuffer(data, dtype=np.uint8, count=t0 * sub).reshape(t0, sub)
        offs = base + np.arange(t0, dtype=np.int64)[:, None] * st0 + np.arange(sub, dtype=np.int64)[None, :]
        mem_arr[offs] = src_arr
        return

    pos = 0
    if ndim == 2:
        s0, s1 = steps[0], steps[1]
        t0, t1 = times[0], times[1]
        for i1 in range(t1):
            a1 = base + i1 * s1
            for i0 in range(t0):
                a = a1 + i0 * s0
                mv_mem[a : a + sub] = mv_in[pos : pos + sub]
                pos += sub
    elif ndim == 3:
        s0, s1, s2 = steps[0], steps[1], steps[2]
        t0, t1, t2 = times[0], times[1], times[2]
        for i2 in range(t2):
            a2 = base + i2 * s2
            for i1 in range(t1):
                a1 = a2 + i1 * s1
                for i0 in range(t0):
                    a = a1 + i0 * s0
                    mv_mem[a : a + sub] = mv_in[pos : pos + sub]
                    pos += sub
    elif ndim == 4:
        s0, s1, s2, s3 = steps[0], steps[1], steps[2], steps[3]
        t0, t1, t2, t3 = times[0], times[1], times[2], times[3]
        for i3 in range(t3):
            a3 = base + i3 * s3
            for i2 in range(t2):
                a2 = a3 + i2 * s2
                for i1 in range(t1):
                    a1 = a2 + i1 * s1
                    for i0 in range(t0):
                        a = a1 + i0 * s0
                        mv_mem[a : a + sub] = mv_in[pos : pos + sub]
                        pos += sub
    else:
        raise NotImplementedError(f"Unsupported Detail ndim={ndim}")


def _subip_yuv_format(y_bytes: bytearray, uv_bytes: bytearray, cfg: Any) -> bytearray:
    """NV12 (yuv_format_42x==0) or NV21/YUV422 -> YUV4440 (H, W, 4) uint8/uint16."""
    h = int(cfg.yuv_format_in_h)
    w = int(cfg.yuv_format_in_w)
    bit = int(cfg.yuv_format_bit)
    fmt_42x = int(cfg.yuv_format_42x)
    func_sel = int(cfg.yuv_format_func_select)
    if bit != 8 or func_sel != 0:
        raise NotImplementedError(f"yuv_format bit={bit} func_sel={func_sel} fmt_42x={fmt_42x}")

    y_stride = len(y_bytes) // h
    y = np.frombuffer(y_bytes, dtype=np.uint8, count=h * y_stride).reshape(h, y_stride)[:, :w]
    if fmt_42x == 0:
        # NV12: UV interleaved (H//2, W//2, 2) -> repeat 2x2 -> (H, W, 2)
        uv_stride = len(uv_bytes) // (h // 2)
        uv = (
            np.frombuffer(uv_bytes, dtype=np.uint8, count=(h // 2) * uv_stride)
            .reshape(h // 2, uv_stride)[:, :w]
            .reshape(h // 2, w // 2, 2)
        )
        uv_up = uv.repeat(2, axis=0).repeat(2, axis=1)
        u = uv_up[:, :, 0]
        v = uv_up[:, :, 1]
    elif fmt_42x == 1:
        # NV21: VU interleaved
        uv_stride = len(uv_bytes) // (h // 2)
        uv = (
            np.frombuffer(uv_bytes, dtype=np.uint8, count=(h // 2) * uv_stride)
            .reshape(h // 2, uv_stride)[:, :w]
            .reshape(h // 2, w // 2, 2)
        )
        uv_up = uv.repeat(2, axis=0).repeat(2, axis=1)
        v = uv_up[:, :, 0]
        u = uv_up[:, :, 1]
    else:
        raise NotImplementedError(f"Unsupported yuv_format_42x={fmt_42x}")

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 0] = y
    out[:, :, 1] = u
    out[:, :, 2] = v
    return bytearray(out.tobytes())


def _subip_ccm(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact `ccm_top` + `load_ccm` implementation (Q12 fixed-point 3x3/4x4 + offset)."""
    bit = int(cfg.ccm_bit)
    h = int(cfg.ccm_h)
    w = int(cfg.ccm_w)
    if bit != 8:
        raise NotImplementedError(f"ccm_bit={bit} not yet supported")

    mat_vals = list(cfg.ccm_mat33.immediate_values)
    off_vals = list(cfg.ccm_offset.immediate_values)
    # Build 4x4 int64 matrix M and 4-vec int64 offset O using C int(x * 4096.0) truncation
    M = np.zeros((4, 4), dtype=np.int64)
    if len(mat_vals) == 9:
        for r in range(3):
            for c in range(3):
                M[r, c] = int(mat_vals[3 * r + c] * 4096.0)
    elif len(mat_vals) == 16:
        for r in range(4):
            for c in range(4):
                M[r, c] = int(mat_vals[4 * r + c] * 4096.0)
    else:
        raise ValueError(f"Unexpected ccm_mat33 len={len(mat_vals)}")

    O = np.zeros(4, dtype=np.int64)
    for i in range(min(4, len(off_vals))):
        O[i] = int(off_vals[i] * 4096.0)

    # Input: (H*W, 4) uint8 (or signed per channel if input_signed)
    arr = np.frombuffer(data, dtype=np.uint8, count=h * w * 4).reshape(-1, 4).astype(np.int64)
    if len(cfg.input_signed):
        for c, is_s in enumerate(cfg.input_signed):
            if is_s:
                arr[:, c] = arr[:, c].astype(np.uint8).view(np.int8).astype(np.int64)

    # Hardware Q12 fixed-point 4x3 CCM formula:
    #   res = ((x @ M.T) + O + 2048) >> 12, then clamp to [0, 255] (or [-128, 127] if output_signed)
    res = (arr @ M.T + O[None, :] + 2048) >> 12
    out = np.empty_like(arr, dtype=np.uint8)
    out_signed = list(cfg.output_signed) if hasattr(cfg, "output_signed") else []
    for c in range(4):
        if c < len(out_signed) and out_signed[c]:
            out[:, c] = np.clip(res[:, c], -128, 127).astype(np.int8).view(np.uint8)
        else:
            out[:, c] = np.clip(res[:, c], 0, 255).astype(np.uint8)
    return bytearray(out.tobytes())


def _subip_padding(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact `load_padding` + `dma_padding` implementation."""
    fbit = int(cfg.padding_fbit)
    ch = int(cfg.padding_ch)
    p_left = int(cfg.padding_left)
    p_right = int(cfg.padding_right)
    p_top = int(cfg.padding_top)
    p_bottom = int(cfg.padding_bottom)
    src_w = int(cfg.src_feat_width)
    src_h = int(cfg.src_feat_height)
    pad_val = int(cfg.padding_value)

    left_bytes = (fbit * ch * p_left) // 8
    right_bytes = (fbit * ch * p_right) // 8
    data_bytes = (fbit * ch * src_w) // 8

    # Tight logical row bytes (WDMA strips internal 16-byte FIFO cycle padding)
    out_row_bytes = left_bytes + data_bytes + right_bytes
    out_h = p_top + src_h + p_bottom

    out = bytearray(out_h * out_row_bytes)
    if pad_val != 0:
        if fbit == 8:
            fill_byte = pad_val & 0xFF
            out[:] = bytes([fill_byte]) * len(out)
        elif fbit == 16:
            fill_u16 = struct.pack("<H", pad_val & 0xFFFF)
            out[:] = fill_u16 * (len(out) // 2)
        else:
            raise NotImplementedError(f"padding fbit={fbit} pad_val={pad_val}")

    if data_bytes > 0 and src_h > 0:
        mv_in = memoryview(data)
        mv_out = memoryview(out)
        in_row_stride = data_bytes
        for r in range(src_h):
            dst_off = (p_top + r) * out_row_bytes + left_bytes
            src_off = r * in_row_stride
            mv_out[dst_off : dst_off + data_bytes] = mv_in[src_off : src_off + data_bytes]

    return out


def _subip_byte_crop(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA byte-crop SubIP implementation."""
    line_num = max(1, int(cfg.line_num))
    in_valid = int(cfg.input_valid_bytes)
    out_valid = int(cfg.output_valid_bytes)
    if line_num == 1:
        return bytearray(memoryview(data)[:out_valid])
    in_aligned = ((in_valid + 15) // 16) * 16
    in_stride = in_aligned if len(data) >= line_num * in_aligned else in_valid
    arr = np.frombuffer(data, dtype=np.uint8, count=line_num * in_stride).reshape(line_num, in_stride)
    return bytearray(np.ascontiguousarray(arr[:, :out_valid]).tobytes())


def _subip_pack(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA pixel-pack SubIP for pack_bit=8.

    PackUnpackMode.LSB (0): zero-pad the lower 8 bits (`u8 << 8`, MSB-aligned fixed-point 8->16).
    PackUnpackMode.MSB (1): zero-pad the upper 8 bits (`u8`).
    """
    bit = int(cfg.pack_bit)
    mode = int(cfg.pack_mode)
    if bit != 8:
        raise NotImplementedError(f"Unsupported pack bit={bit} mode={mode}")
    arr = np.frombuffer(data, dtype=np.uint8).astype("<u2")
    if mode == 0:
        arr = arr << 8
    return bytearray(arr.tobytes())


def _subip_unpack(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA pixel-unpack SubIP for unpack_bit=8.

    PackUnpackMode.LSB (0): strip the lower 8 bits (`u16 >> 8`, MSB-aligned fixed-point 16->8).
    PackUnpackMode.MSB (1): strip the upper 8 bits (`u16 & 0xFF`).
    """
    bit = int(cfg.unpack_bit)
    mode = int(cfg.unpack_mode)
    if bit != 8:
        raise NotImplementedError(f"Unsupported unpack bit={bit} mode={mode}")
    arr = np.frombuffer(data, dtype="<u2")
    out = (arr >> 8).astype(np.uint8) if mode == 0 else (arr & 0xFF).astype(np.uint8)
    return bytearray(out.tobytes())


def _subip_bgr_pack(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA BGR/RGB 3-channel -> 4-channel (BGR0) zero-pad packer."""
    bit = int(cfg.bgr_pack_bit) or 8
    if bit not in (8, 16):
        raise NotImplementedError(f"Unsupported bgr_pack bit={bit}")
    elem_b = bit // 8
    in_pix_b = 3 * elem_b
    n_pix = len(data) // in_pix_b
    arr = np.frombuffer(data, dtype=np.uint8, count=n_pix * in_pix_b).reshape(n_pix, in_pix_b)
    out = np.zeros((n_pix, 4 * elem_b), dtype=np.uint8)
    out[:, :in_pix_b] = arr
    return bytearray(out.tobytes())


def _subip_bgr_unpack(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA 4-channel (BGR0) -> 3-channel (BGR/RGB) unpacker."""
    bit = int(cfg.bgr_unpack_bit) or 8
    if bit not in (8, 16):
        raise NotImplementedError(f"Unsupported bgr_unpack bit={bit}")
    elem_b = bit // 8
    in_pix_b = 4 * elem_b
    n_pix = len(data) // in_pix_b
    arr = np.frombuffer(data, dtype=np.uint8, count=n_pix * in_pix_b).reshape(n_pix, in_pix_b)
    return bytearray(np.ascontiguousarray(arr[:, : 3 * elem_b]).tobytes())


def _lower_resize_subip(cfg: Any) -> List[Tuple[str, Any]]:
    """Lower ResizeSubIP into one or two hardware SubIP configs (bilinear and/or area)."""
    from .wire_pb import AreaResizeSubIP, BilinearResizeSubIP

    wr = float(np.float32(cfg.resize_w_ratio))
    hr = float(np.float32(cfg.resize_h_ratio))
    signed = bool(cfg.resize_signed)
    if wr > 0.5 and hr > 0.5:
        br = BilinearResizeSubIP()
        br.resize_ch = int(cfg.resize_ch)
        br.resize_bit = 16
        br.resize_w_ratio = wr
        br.resize_h_ratio = hr
        br.resize_in_signed = signed
        br.resize_out_signed = signed
        br.resize_in_w = int(cfg.resize_in_w)
        br.resize_in_h = int(cfg.resize_in_h)
        br.resize_out_w = int(cfg.resize_out_w)
        br.resize_out_h = int(cfg.resize_out_h)
        br.resize_context_ilc_range = list(cfg.resize_context_ilc_range)
        br.resize_context_olc_range = list(cfg.resize_context_olc_range)
        br.resize_context_tot_ilc = int(cfg.resize_context_tot_ilc)
        br.resize_context_tot_olc = int(cfg.resize_context_tot_olc)
        br.align_centers = bool(cfg.align_centers)
        br.resize_w_offset = 0
        br.resize_h_offset = 0
        br.resize_context_icc_range = list(cfg.resize_context_icc_range)
        br.resize_context_occ_range = list(cfg.resize_context_occ_range)
        br.resize_context_tot_icc = int(cfg.resize_context_tot_icc)
        br.resize_context_tot_occ = int(cfg.resize_context_tot_occ)
        return [("bilinear_resize", br)]

    pow2_ratios = (0.5, 0.25, 0.125, 0.0625)
    if wr in pow2_ratios and hr in pow2_ratios:
        ar = AreaResizeSubIP()
        ar.resize_ch = int(cfg.resize_ch)
        ar.resize_bit = 16
        ar.resize_w_ratio = wr
        ar.resize_h_ratio = hr
        ar.resize_in_signed = signed
        ar.resize_out_signed = signed
        ar.resize_in_w = int(cfg.resize_in_w)
        ar.resize_in_h = int(cfg.resize_in_h)
        ar.resize_out_w = int(cfg.resize_out_w)
        ar.resize_out_h = int(cfg.resize_out_h)
        return [("area_resize", ar)]

    def _inter_dim(in_d: int, out_d: int) -> int:
        q = in_d // out_d
        if q <= 1:
            return out_d
        if q <= 3:
            return 2 * out_d
        if q <= 7:
            return 4 * out_d
        if q <= 15:
            return 8 * out_d
        if q < 32:
            return 16 * out_d
        return out_d

    in_w = int(cfg.resize_in_w)
    in_h = int(cfg.resize_in_h)
    out_w = int(cfg.resize_out_w)
    out_h = int(cfg.resize_out_h)
    inter_w = _inter_dim(in_w, out_w)
    inter_h = _inter_dim(in_h, out_h)

    br = BilinearResizeSubIP()
    br.resize_ch = int(cfg.resize_ch)
    br.resize_bit = 16
    br.resize_w_ratio = float(np.float32(float(inter_w) / float(in_w)))
    br.resize_h_ratio = float(np.float32(float(inter_h) / float(in_h)))
    br.resize_in_signed = signed
    br.resize_out_signed = signed
    br.resize_in_w = in_w
    br.resize_in_h = in_h
    br.resize_out_w = inter_w
    br.resize_out_h = inter_h
    br.resize_context_ilc_range = list(cfg.resize_context_ilc_range)
    br.resize_context_olc_range = list(cfg.resize_context_olc_range)
    br.resize_context_tot_ilc = int(cfg.resize_context_tot_ilc)
    br.resize_context_tot_olc = int(cfg.resize_context_tot_olc)
    br.align_centers = False
    br.resize_w_offset = 0
    br.resize_h_offset = 0

    ar = AreaResizeSubIP()
    ar.resize_ch = int(cfg.resize_ch)
    ar.resize_bit = 16
    ar.resize_w_ratio = float(np.float32(float(out_w) / float(inter_w)))
    ar.resize_h_ratio = float(np.float32(float(out_h) / float(inter_h)))
    ar.resize_in_signed = signed
    ar.resize_out_signed = signed
    ar.resize_in_w = inter_w
    ar.resize_in_h = inter_h
    ar.resize_out_w = out_w
    ar.resize_out_h = out_h
    return [("bilinear_resize", br), ("area_resize", ar)]


def _subip_extract(data: bytearray, cfg: Any, in_stride: int, n_lines: int) -> Tuple[bytearray, int, int]:
    """Bit-exact DMA ExtractSubIp: select [pos_idx*out_byte : (pos_idx+1)*out_byte] per in_byte chunk."""
    in_byte = int(cfg.in_byte)
    out_byte = int(cfg.out_byte)
    pos_idx = int(cfg.pos) // out_byte
    if in_byte not in (2, 4, 8, 16) or out_byte not in (1, 2, 4, 8) or out_byte >= in_byte:
        raise NotImplementedError(f"Unsupported extract in_byte={in_byte} out_byte={out_byte}")
    ratio = in_byte // out_byte
    if ratio not in (2, 4, 8, 16) or not (0 <= pos_idx < ratio):
        raise NotImplementedError(f"Unsupported extract ratio={ratio} pos_idx={pos_idx}")

    if in_stride <= 0 or n_lines <= 0 or in_stride * n_lines != len(data):
        in_stride = len(data)
        n_lines = 1
    in_cycles = (in_stride + 15) // 16
    n_chunks = (in_cycles * 16) // in_byte
    out_valid = n_chunks * out_byte
    out_stride = ((out_valid + 15) // 16) * 16

    src = np.frombuffer(data, dtype=np.uint8).reshape(n_lines, in_stride)
    if in_cycles * 16 > in_stride:
        padded = np.zeros((n_lines, in_cycles * 16), dtype=np.uint8)
        padded[:, :in_stride] = src
        src = padded
    chunks = src[:, : n_chunks * in_byte].reshape(n_lines, n_chunks, in_byte)
    picked = chunks[:, :, pos_idx * out_byte : (pos_idx + 1) * out_byte].reshape(n_lines, out_valid)
    out = np.zeros((n_lines, out_stride), dtype=np.uint8)
    out[:, :out_valid] = picked
    return bytearray(out.tobytes()), out_stride, n_lines


def _subip_transpose(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA TransposeSubIP over 16-byte cycles (modes 0..3)."""
    mode = int(cfg.mode) & 0xFF
    total_cycles = len(data) // 16
    out = bytearray(len(data))
    if mode == 0:
        n_blk = total_cycles // 16
        used = n_blk * 256
        if used:
            arr = np.frombuffer(data, dtype=np.uint8, count=used).reshape(n_blk, 16, 16)
            out[:used] = np.ascontiguousarray(arr.transpose(0, 2, 1)).tobytes()
        return out
    if mode == 1:
        n_blk = total_cycles // 4
        used = n_blk * 64
        if used:
            arr = np.frombuffer(data, dtype=np.uint8, count=used).reshape(n_blk, 4, 16)
            out[:used] = np.ascontiguousarray(arr.transpose(0, 2, 1)).tobytes()
        return out
    if mode == 2:
        n_blk = total_cycles // 4
        used = n_blk * 64
        if used:
            arr = np.frombuffer(data, dtype=np.uint8, count=used).reshape(n_blk, 16, 4)
            out[:used] = np.ascontiguousarray(arr.transpose(0, 2, 1)).tobytes()
        return out
    if mode == 3:
        n_blk = total_cycles // 4
        used = n_blk * 64
        if used:
            arr = np.frombuffer(data, dtype="<u4", count=n_blk * 16).reshape(n_blk, 4, 4)
            out[:used] = np.ascontiguousarray(arr.transpose(0, 2, 1)).tobytes()
        return out
    raise NotImplementedError(f"Unsupported transpose mode={mode}")


def _resize_cycle_widths(ch: int, in_w: int, out_w: int, data_len: int, in_h: int, force_out_cyc: bool) -> Tuple[int, int]:
    """Resolve input row pixel width and output row pixel width (tight vs 16-byte cycle padded)."""
    if ch in (1, 2, 4, 8):
        pix_per_cyc = 8 // ch
        in_w_cyc = ((in_w * ch * 2 + 15) // 16) * pix_per_cyc
        out_w_cyc = ((out_w * ch * 2 + 15) // 16) * pix_per_cyc
        in_w_eff = in_w_cyc if (in_h > 0 and data_len >= in_h * in_w_cyc * ch * 2 and in_w_cyc > in_w) else in_w
        out_w_eff = out_w_cyc if force_out_cyc else out_w
        return in_w_eff, out_w_eff
    return in_w, out_w


def _subip_area_resize(data: bytearray, cfg: Any, force_out_cyc: bool = False) -> bytearray:
    """Bit-exact DMA box-filter area resize SubIP.

    Performs power-of-2 spatial box average pooling on 16-bit `(H, W, C)` tiles:
      out = (sum_{kh, kw}(x) + ((1 << (sh_w + sh_h)) >> 1)) >> (sh_w + sh_h)
    with optional `^ 0x8000` offset-binary conversion when `resize_in_signed` / `resize_out_signed`.
    """
    ch = int(cfg.resize_ch)
    in_w = int(cfg.resize_in_w)
    in_h = int(cfg.resize_in_h)
    out_w = int(cfg.resize_out_w)
    out_h = int(cfg.resize_out_h)
    kw = int(round(1.0 / float(cfg.resize_w_ratio)))
    kh = int(round(1.0 / float(cfg.resize_h_ratio)))
    assert kw > 0 and (kw & (kw - 1)) == 0 and kh > 0 and (kh & (kh - 1)) == 0, (
        f"area_resize ratios must be inverse powers of 2, got kw={kw}, kh={kh}"
    )
    sh_w = kw.bit_length() - 1
    sh_h = kh.bit_length() - 1
    shift = sh_w + sh_h
    bias = (1 << shift) >> 1

    in_w_eff, out_w_eff = _resize_cycle_widths(ch, in_w, out_w, len(data), in_h, force_out_cyc)
    if force_out_cyc and ch in (1, 2, 4, 8):
        pix_per_cyc = 8 // ch
        in_cycles = (in_w * ch * 2 + 15) // 16
        out_cycles = (in_cycles + kw - 1) // kw
        out_w_eff = out_cycles * pix_per_cyc

    arr = np.frombuffer(data, dtype="<u2", count=in_h * in_w_eff * ch).reshape(in_h, in_w_eff, ch).astype(np.int64)
    if bool(cfg.resize_in_signed):
        arr = arr ^ 0x8000

    pad_w = max(kw * ((in_w_eff + kw - 1) // kw), out_w_eff * kw)
    pad_h = kh * ((in_h + kh - 1) // kh)
    if pad_h != in_h or pad_w != in_w_eff:
        padded = np.zeros((pad_h, pad_w, ch), dtype=np.int64)
        padded[:in_h, :in_w_eff, :] = arr
        arr = padded

    oh = pad_h // kh
    ow = pad_w // kw
    s = arr.reshape(oh, kh, ow, kw, ch).sum(axis=(1, 3), dtype=np.int64)
    out = (s + bias) >> shift
    if out_h > 0 and out_w_eff > 0:
        out = out[:out_h, :out_w_eff, :]
    if bool(cfg.resize_out_signed):
        out = out ^ 0x8000
    return bytearray(np.ascontiguousarray(out.astype("<u2")).tobytes())


def _bilinear_resize_params(cfg: Any) -> Tuple[int, int, int, int, int, int, int, int, int, bool, bool]:
    """Decode Q32.32 fixed-point step/start coordinates for BilinearResizeSubIP."""
    ch = int(cfg.resize_ch)
    in_w = int(cfg.resize_in_w)
    in_h = int(cfg.resize_in_h)
    out_w = int(cfg.resize_out_w)
    out_h = int(cfg.resize_out_h)
    ac = 0 if bool(cfg.align_centers) else 1
    w_off = int(cfg.resize_w_offset) & 0xFFFFFFFF
    h_off = int(cfg.resize_h_offset) & 0xFFFFFFFF

    tot_icc = int(cfg.resize_context_tot_icc)
    tot_occ = int(cfg.resize_context_tot_occ)
    occ_start = int(cfg.resize_context_occ_range[0]) if cfg.resize_context_occ_range else 0
    if tot_icc > 0 and tot_occ > 0:
        step_w = ((tot_icc - ac) << 32) // (tot_occ - ac)
        start_w = (w_off + step_w * occ_start) & 0xFFFFFFFF
    else:
        step_w = (1 << 32) if in_w == out_w else ((in_w - ac) << 32) // (out_w - ac)
        start_w = w_off
    if step_w == (2 << 32):
        step_w = (2 << 32) - 1

    tot_ilc = int(cfg.resize_context_tot_ilc)
    tot_olc = int(cfg.resize_context_tot_olc)
    olc_start = int(cfg.resize_context_olc_range[0]) if cfg.resize_context_olc_range else 0
    if tot_ilc > 0 and tot_olc > 0:
        step_h = ((tot_ilc - ac) << 32) // (tot_olc - ac)
        start_h = (h_off + step_h * olc_start) & 0xFFFFFFFF
    else:
        step_h = (1 << 32) if in_h == out_h else ((in_h - ac) << 32) // (out_h - ac)
        start_h = h_off
    if step_h == (2 << 32):
        step_h = (2 << 32) - 1

    return (
        ch,
        in_h,
        in_w,
        out_h,
        out_w,
        start_h,
        step_h,
        start_w,
        step_w,
        bool(cfg.resize_in_signed),
        bool(cfg.resize_out_signed),
    )


def _subip_bilinear_resize(data: bytearray, cfg: Any, force_out_cyc: bool = False) -> bytearray:
    """Bit-exact DMA Q32.32 bilinear resize SubIP on 16-bit NHWC tiles."""
    ch, in_h, in_w, out_h, out_w, start_h, step_h, start_w, step_w, in_signed, out_signed = (
        _bilinear_resize_params(cfg)
    )
    in_w_eff, out_w_eff = _resize_cycle_widths(ch, in_w, out_w, len(data), in_h, force_out_cyc)
    arr = np.frombuffer(data, dtype="<u2", count=in_h * in_w_eff * ch).reshape(in_h, in_w_eff, ch)[:, :in_w, :].astype(np.uint64)
    if in_signed:
        arr = arr ^ np.uint64(0x8000)

    oy = np.arange(out_h, dtype=np.uint64)
    py = np.uint64(start_h) + oy * np.uint64(step_h)
    y0 = np.minimum(py >> np.uint64(32), np.uint64(in_h - 1)).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wy1 = ((py & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)
    wy0 = np.uint64(0x10000) - wy1

    # Separable vertical pass in exact uint64
    v = arr[y0] * wy0[:, None, None] + arr[y1] * wy1[:, None, None]

    ox = np.arange(out_w_eff, dtype=np.uint64)
    px = np.uint64(start_w) + ox * np.uint64(step_w)
    x0 = np.minimum(px >> np.uint64(32), np.uint64(in_w - 1)).astype(np.int64)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wx1 = ((px & np.uint64(0xFFFFFFFF)) + np.uint64(0x8000)) >> np.uint64(16)
    wx0 = np.uint64(0x10000) - wx1

    # Horizontal pass + Q32 round-half-up
    h = v[:, x0, :] * wx0[None, :, None] + v[:, x1, :] * wx1[None, :, None]
    out = (h + np.uint64(0x80000000)) >> np.uint64(32)
    if out_signed:
        out = out ^ np.uint64(0x8000)
    return bytearray(np.ascontiguousarray(out.astype("<u2")).tobytes())


def _subip_affine(data: bytearray, cfg: Any) -> bytearray:
    """Bit-exact DMA Q8 per-channel affine SubIP on 16-bit elements.

    Per-channel (mod 4) Q8 affine transform:
      k_q8 = uint16(int(256.0 * affine_k[c]))
      b_q8 = int64(int(256.0 * affine_b[c]))
      th   = uint16(int(affine_th[c]))
      acc  = x * k_q8 + b_q8
      out  = 0 if acc < 0 else min((acc + 128) >> 8, th)
    """
    k_raw = list(cfg.affine_k.immediate_values) if cfg.HasField("affine_k") else []
    b_raw = list(cfg.affine_b.immediate_values) if cfg.HasField("affine_b") else []
    th_raw = list(cfg.affine_th.immediate_values) if cfg.HasField("affine_th") else []

    k_q8 = np.array([int(256.0 * v) & 0xFFFF for v in k_raw[:4]] + [1] * max(0, 4 - len(k_raw)), dtype=np.int64)
    b_q8 = np.array([int(256.0 * v) for v in b_raw[:4]] + [0] * max(0, 4 - len(b_raw)), dtype=np.int64)
    th = np.array([int(v) & 0xFFFF for v in th_raw[:4]] + [0xFFFF] * max(0, 4 - len(th_raw)), dtype=np.int64)

    arr = np.frombuffer(data, dtype="<u2").astype(np.int64)
    if bool(cfg.affine_signed):
        arr = np.where((arr & 0x8000) != 0, 0, arr)

    idx = np.arange(arr.size) & 3
    acc = arr * k_q8[idx] + b_q8[idx]
    out = np.where(acc < 0, 0, np.minimum((acc + 128) >> 8, th[idx]))
    return bytearray(np.ascontiguousarray(out.astype("<u2")).tobytes())


# Built-in hardware EXP piecewise-linear LUT table (16 pieces x 16 sub-intervals)
def _build_builtin_exp_drc() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = [
        0.0, 1.011, 2.022, 3.033, 4.044, 5.055, 6.066, 7.077,
        8.673, 12.333, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0, 32.0,
    ]
    starts = np.zeros(16, dtype=np.int64)
    steps = np.zeros(16, dtype=np.int64)
    lut = np.zeros(257, dtype=np.int64)
    for p in range(16):
        x0, x1 = pts[p], pts[p + 1]
        dx = x1 - x0
        starts[p] = 0 if p == 0 else int(min(2048.0 * x0 + 0.5, 65535.0))
        steps[p] = int(33554432.0 / dx) if dx > 0.0 else 0
        for j in range(16):
            lut[16 * p + j] = int(65535.0 * math.exp(-(x0 + 0.0625 * dx * j)) + 0.5)
    lut[256] = 0
    return starts, steps, lut


_BUILTIN_EXP_DRC = _build_builtin_exp_drc()


def _fma_cvt2f32(raw: bytes | bytearray | memoryview, data_mode: int) -> np.ndarray:
    """Bit-exact FMA input conversion: raw bytes -> 1D float32 array."""
    if data_mode == 0:  # UINT4: low nibble first, high nibble second
        b = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty(len(b) * 2, dtype=np.float32)
        out[0::2] = (b & 0x0F).astype(np.float32)
        out[1::2] = (b >> 4).astype(np.float32)
        return out
    if data_mode == 1:  # UINT8
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    if data_mode == 2:  # INT8
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if data_mode == 3:  # UINT16
        return np.frombuffer(raw, dtype="<u2").astype(np.float32)
    if data_mode == 4:  # INT16
        return np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if data_mode == 5:  # FLOAT32
        return np.frombuffer(raw, dtype="<f4").copy()
    raise NotImplementedError(f"Unsupported FMA BitType={data_mode}")


def _fma_apply_broadcast(raw: bytearray, bi: Any) -> bytearray:
    """Bit-exact FMA input window/line/pixel broadcast on raw bytes."""
    win_num = int(bi.window_num)
    win_len = int(bi.window_length)
    win_stride = int(bi.window_stride)
    line_rep = int(bi.line_repeat_num)
    pix_rep = int(bi.pixel_repeat_num)
    if win_num > 0 and win_len > 0 and line_rep > 1:
        if win_stride == win_len:
            arr = np.frombuffer(raw, dtype=np.uint8, count=win_num * win_len).reshape(win_num, win_len)
            raw = bytearray(np.repeat(arr, line_rep, axis=0).tobytes())
        else:
            src = np.frombuffer(raw, dtype=np.uint8)
            chunks = [src[i * win_stride : i * win_stride + win_len] for i in range(win_num)]
            arr = np.stack(chunks, axis=0)
            raw = bytearray(np.repeat(arr, line_rep, axis=0).tobytes())
    if pix_rep > 1:
        dm = int(bi.data_mode)
        elem_bytes = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4}[dm]
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, elem_bytes)
        raw = bytearray(np.repeat(arr, pix_rep, axis=0).tobytes())
    return raw


def _fma_exec_idrc(x_f32: np.ndarray, idrc_exp_offset: int, drc_set: Any) -> np.ndarray:
    """Bit-exact vectorized IDRC 16-piece piecewise-linear LUT."""
    in_sign = bool(drc_set.input_sign[0]) if len(drc_set.input_sign) else False
    out_sign = bool(drc_set.output_sign[0]) if len(drc_set.output_sign) else False
    sel = int(drc_set.select[0]) if len(drc_set.select) else 0
    dd = drc_set.drc_datas[sel]

    if dd.lut_type == 0:  # EXP built-in LUT
        starts, steps, lut = _BUILTIN_EXP_DRC
    elif dd.lut_type == 3:  # INVALID = explicit custom LUT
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

    # Step 1: float32 -> float64 * 2^(exp_offset) -> nearbyint (round-to-nearest-even) -> 16-bit int
    scale = math.ldexp(1.0, int(idrc_exp_offset))
    x_scaled = x_f32.astype(np.float64) * scale
    x_rint = np.rint(x_scaled)
    if in_sign:
        x_i16 = np.clip(x_rint, -32768.0, 32767.0).astype(np.int64)
        x_u16 = (x_i16 & 0xFFFF) ^ 0x8000
    else:
        x_u16 = np.clip(x_rint, 0.0, 65535.0).astype(np.int64)

    # Step 2: 16-piece search & exact fixed-point linear interpolation
    # Largest piece p in 0..15 with starts[p] <= x_u16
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

    if out_sign:
        y_signed = (y_u16 ^ 0x8000).astype(np.uint16).view(np.int16)
        return y_signed.astype(np.float32)
    return y_u16.astype(np.uint16).astype(np.float32)


def _subip_fma(
    ocm: bytearray,
    ddr: bytearray,
    parent_data: bytearray,
    cfg: Any,
) -> bytearray:
    """Bit-exact vectorized FMA crossbar, stats, IDRC, and output quantizer."""
    # 1. Load and convert active input streams Ch0..Ch3
    channels: List[Optional[np.ndarray]] = [None, None, None, None]
    for idx, st in enumerate(cfg.input_stream):
        if idx >= 4:
            break
        raw: Optional[bytearray] = None
        if st.HasField("from_ocm") and len(_get_addrs(st.from_ocm)) > 0:
            raw = _dma_read_detail(ocm, st.from_ocm)
        elif st.HasField("from_ddr") and len(_get_addrs(st.from_ddr)) > 0:
            raw = _dma_read_detail(ddr, st.from_ddr)
        elif int(st.split_details) >= 0:
            raw = parent_data
        if raw is None:
            continue
        if st.HasField("broad_info"):
            raw = _fma_apply_broadcast(raw, st.broad_info)
        arr = _fma_cvt2f32(raw, int(st.data_mode))
        if len(st.offset) > 0:
            offs = np.asarray([int(v) & 0xFFFF for v in st.offset], dtype=np.float32)
            lane = np.arange(len(arr)) & 7
            arr = (arr - offs[lane % len(offs)]).astype(np.float32)
        channels[idx] = arr

    # 2. Compute Stats unit if configured (always reads Ch3 for stats.input == INPUT4)
    stats_out: Optional[np.ndarray] = None
    if cfg.HasField("stats"):
        st = cfg.stats
        if int(st.input) != 0:
            raise NotImplementedError(f"Unsupported stats.input={st.input}")
        src = channels[3]
        assert src is not None, "FMA Stats requires Ch3 input"
        group_len = 1
        for d in st.shape:
            group_len *= int(d)
        times = max(1, int(st.times))
        mat = src[: times * group_len].reshape(times, group_len)
        if int(st.abs):
            mat = np.abs(mat)
        method = int(st.method)
        if method == 0:  # SUM (accumulate sequentially/fp64 -> fp32)
            red = mat.astype(np.float64).sum(axis=1).astype(np.float32)
        elif method == 1:  # MAX
            red = mat.max(axis=1).astype(np.float32)
        elif method == 2:  # ARGMAX
            red = np.argmax(mat, axis=1).astype(np.float32)
        elif method == 3:  # MIN
            red = mat.min(axis=1).astype(np.float32)
        elif method == 4:  # ARGMIN
            red = np.argmin(mat, axis=1).astype(np.float32)
        else:
            raise NotImplementedError(f"Unsupported stats.method={method}")
        if method in (0, 1, 3) and float(st.scale) != 1.0:
            red = (red.astype(np.float64) * float(st.scale)).astype(np.float32)
        if st.HasField("broad_info") and int(st.broad_info.pixel_repeat_num) > 1:
            red = np.repeat(red, int(st.broad_info.pixel_repeat_num))
        stats_out = red

    # 3. Parse CrossBar wiring: left_port -> (right_port, const_vals)
    # CrossBar.Left: FMA0_l=0, FMA1_l=1, Add0=2, Add1=3, Mult0=4, Mult1=5, Div0=6, Div1=7, IDRC=8
    # CrossBar.Right: Ch0=0, Ch1=1, Ch2=2, Ch3=3, Stats=4, FMA0_r=5, Add=6, Sub=7,
    #                 Comp=8, Square=9, Sqrt=10, Mult=11, Div=12, Drc=13, Const=14
    wiring: Dict[int, Tuple[int, List[float]]] = {}
    for cb in cfg.crossbar_list:
        wiring[int(cb.left)] = (int(cb.right), [float(x) for x in cb.const_data])

    memo: Dict[int, np.ndarray] = {}

    def _const_vec(vals: List[float], target_len: int) -> np.ndarray:
        if len(vals) == 1:
            return np.full(target_len, vals[0], dtype=np.float32)
        c = np.asarray(vals, dtype=np.float32)
        return c[np.arange(target_len) % len(c)]

    def eval_pair(left_a: int, left_b: int) -> Tuple[np.ndarray, np.ndarray]:
        ra, ca = wiring[left_a]
        rb, cb = wiring[left_b]
        if ra == 14 and rb == 14:
            raise ValueError("Both operands of FMA binary op are Const")
        if ra == 14:
            vb = eval_right(rb, cb)
            va = _const_vec(ca, len(vb))
        elif rb == 14:
            va = eval_right(ra, ca)
            vb = _const_vec(cb, len(va))
        else:
            va = eval_right(ra, ca)
            vb = eval_right(rb, cb)
            n = min(len(va), len(vb))
            va, vb = va[:n], vb[:n]
        return va, vb

    def eval_right(right: int, const_vals: List[float]) -> np.ndarray:
        if right in memo and right != 14:
            return memo[right]
        if 0 <= right <= 3:
            res = channels[right]
            assert res is not None, f"FMA referenced empty channel Ch{right}"
        elif right == 4:  # Stats
            assert stats_out is not None
            res = stats_out
        elif right == 6:  # Add
            va, vb = eval_pair(2, 3)
            with np.errstate(over="ignore", invalid="ignore"):
                res = (va.astype(np.float64) + vb.astype(np.float64)).astype(np.float32)
        elif right == 7:  # Sub (Add0 - Add1)
            va, vb = eval_pair(2, 3)
            with np.errstate(over="ignore", invalid="ignore"):
                res = (va.astype(np.float64) - vb.astype(np.float64)).astype(np.float32)
        elif right == 11:  # Mult
            va, vb = eval_pair(4, 5)
            with np.errstate(over="ignore", invalid="ignore"):
                res = (va.astype(np.float64) * vb.astype(np.float64)).astype(np.float32)
        elif right == 12:  # Div (Div0 / Div1)
            va, vb = eval_pair(6, 7)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                res = (va.astype(np.float64) / vb.astype(np.float64)).astype(np.float32)
        elif right == 13:  # Drc (IDRC)
            r_in, c_in = wiring[8]
            x_in = eval_right(r_in, c_in)
            res = _fma_exec_idrc(x_in, int(cfg.idrc_exp_offset), cfg.drc_set)
        else:
            raise NotImplementedError(f"Unsupported FMA CrossBar.Right={right}")
        memo[right] = res
        return res

    # Output port is FMA0_l (0)
    r_out, c_out = wiring[0]
    y = eval_right(r_out, c_out)

    # 4. Output formatting & quantization (ResInfo.exp_offset and ResInfo.offset are ignored by hardware)
    ri = cfg.res_info
    out_mode = int(ri.data_mode)
    bw_map = {1: 8, 2: 8, 3: 16, 4: 16, 5: 32}
    if out_mode not in bw_map:
        raise NotImplementedError(f"Unsupported FMA output data_mode={out_mode}")
    bw = bw_map[out_mode]
    out_bpe = bw // 8
    n_in = int(y.size)
    data_num = int(ri.data_num)

    eff_dn = data_num if data_num > 0 else (256 // bw)
    eff_dn = min(eff_dn, n_in) if n_in > 0 else eff_dn
    in_stride_elems = (eff_dn + 7) & ~7
    out_cycles_per_grp = ((bw * eff_dn - 1) >> 7) + 1 if eff_dn > 0 else 1
    out_stride_bytes = 16 * out_cycles_per_grp
    n_groups = ((n_in - 1) // in_stride_elems + 1) if (n_in > 0 and in_stride_elems > 0) else 1

    total_bytes = max(n_groups * out_stride_bytes, data_num * out_bpe if data_num > 0 else 0)
    out_buf = bytearray(total_bytes)
    mv_out = memoryview(out_buf)

    for g in range(n_groups):
        yg = y[g * in_stride_elems : g * in_stride_elems + eff_dn]
        if out_mode == 5:
            chunk = yg.astype("<f4").tobytes()
        else:
            y64 = yg.astype(np.float64)
            with np.errstate(invalid="ignore"):
                y_rint = np.rint(y64)
                y_q16 = np.where(
                    np.isnan(y64) | np.isinf(y64),
                    np.where(np.signbit(y64), -65536.0, 65535.0),
                    np.clip(y_rint, -65536.0, 65535.0),
                )
            if out_mode == 1:
                chunk = np.clip(y_q16, 0.0, 255.0).astype(np.uint8).tobytes()
            elif out_mode == 2:
                chunk = np.clip(y_q16, -128.0, 127.0).astype(np.int8).tobytes()
            elif out_mode == 3:
                chunk = np.clip(y_q16, 0.0, 65535.0).astype("<u2").tobytes()
            else:
                chunk = np.clip(y_q16, -32768.0, 32767.0).astype("<i2").tobytes()
        dst_off = g * out_stride_bytes
        mv_out[dst_off : dst_off + len(chunk)] = chunk
    return out_buf


def _ftz32(x: np.ndarray) -> np.ndarray:
    """Flush float32 subnormals to signed zero (matches AX620A FP32 add unit)."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    exp = (u >> np.uint32(23)) & np.uint32(0xFF)
    frac = u & np.uint32(0x7FFFFF)
    sub = (exp == 0) & (frac != 0)
    if np.any(sub):
        u = np.where(sub, u & np.uint32(0x80000000), u)
    return u.view(np.float32)


def _conv_yuv420_nv12_to_bgr(yuv_bytes: bytes | bytearray, h_img: int, w_img: int, yuv_bit: int) -> np.ndarray:
    """Hardware ConvCmd.yuv2bgr NV12 -> (1, ic, H, W) Q14 BGR pre-process."""
    assert yuv_bit in (8, 16)
    dtype = np.uint8 if yuv_bit == 8 else "<u2"
    y_elems = h_img * w_img
    uv_elems = (h_img // 2) * w_img
    arr = np.frombuffer(yuv_bytes, dtype=dtype, count=y_elems + uv_elems)
    y_plane = arr[:y_elems].reshape(h_img, w_img).astype(np.int64)
    uv_plane = arr[y_elems:].reshape(h_img // 2, w_img).astype(np.int64)

    u_up = np.repeat(np.repeat(uv_plane[:, 0::2], 2, axis=0), 2, axis=1)
    v_up = np.repeat(np.repeat(uv_plane[:, 1::2], 2, axis=0), 2, axis=1)
    yo = y_plane
    uo = u_up - 128
    vo = v_up - 128

    qmax = (1 << yuv_bit) - 1
    b_ch = np.clip((16384 * yo + 29035 * uo + 16 * vo + 8192) >> 14, 0, qmax)
    g_ch = np.clip((16384 * yo - 5632 * uo - 11701 * vo + 8192) >> 14, 0, qmax)
    r_ch = np.clip((16384 * yo - 16 * uo + 22965 * vo + 8192) >> 14, 0, qmax)

    ic = 16 if yuv_bit == 8 else 8
    out = np.zeros((1, ic, h_img, w_img), dtype=np.int64)
    out[0, 0] = b_ch
    out[0, 1] = g_ch
    out[0, 2] = r_ch
    return out


def _apply_conv_drc(y_u16: np.ndarray, drc: Any) -> np.ndarray:
    """Bit-exact 16-piece piecewise-linear LUT post-processing on 16-bit Conv outputs."""
    in_sign = bool(drc.input_sign)
    out_sign = bool(drc.output_sign)
    out_bw = int(drc.output_bitwidth) or 16
    if out_bw not in (4, 8, 16):
        raise NotImplementedError(f"Unsupported ConvDrc output_bitwidth={out_bw}")
    mask = (1 << out_bw) - 1

    starts = np.zeros(16, dtype=np.int64)
    for i, v in enumerate(drc.start[:16]):
        starts[i] = int(v) & 0xFFFF
    steps = np.zeros(16, dtype=np.int64)
    for i, v in enumerate(drc.step[:16]):
        steps[i] = int(v) & 0xFFFFFFFF
    lut = np.zeros(257, dtype=np.int64)
    for i, v in enumerate(drc.lut_data[:257]):
        lut[i] = int(v) & 0xFFFF

    x = y_u16.astype(np.int64) & 0xFFFF
    if in_sign:
        x = x ^ 0x8000

    piece = np.searchsorted(starts, x, side="right") - 1
    below = piece < 0
    piece = np.clip(piece, 0, 15)

    v = steps[piece] * (x - starts[piece]) + 0x8000
    if np.any(below):
        v = np.where(below, 0x8000, v)
    sub = v >> 32
    frac = (v >> 16) & 0xFFFF

    idx = 16 * piece + np.clip(sub, 0, 15)
    interp = (((0x10000 - frac) * lut[idx] + frac * lut[idx + 1]) + 0x8000) >> 16
    y_val = np.where(sub > 15, lut[16 * piece + 16], interp)
    if out_sign:
        y_val = y_val ^ 0x8000
    return y_val & mask


# AX620A Native PyTorch Execution Engine

class AX620ANativeSession:
    """Bit-exact command-stream interpreter for AX620A/AX720 `.joint` models."""

    def __init__(self, joint_path: str | Path, wbt_index: int = 0):
        """Initialize an AX620A interpreter session (`wbt_index`: 0=default, 1=secondary)."""
        _require_torch()
        self.neu = parse_joint_neu(joint_path)
        self.wbt_index = wbt_index
        if wbt_index >= len(self.neu.wbt_blobs):
            raise ValueError(
                f"{joint_path}: wbt_index={wbt_index} out of range (num_wbts={len(self.neu.wbt_blobs)})"
            )

        # Persistent DDR (with WBT params pre-loaded) and OCM buffers
        self.ddr = bytearray(self.neu.ddr_size)
        self.ocm = bytearray(self.neu.ocm_size)

        # Load WBT parameter blob into DDR at base_addrs.params[0].start_addr
        wbt_blob = self.neu.wbt_blobs[wbt_index]
        if self.neu.param_addrs:
            p_start, p_end = self.neu.param_addrs[0]
            assert len(wbt_blob) == p_end - p_start, (
                f"WBT blob size {len(wbt_blob)} != param region {p_end - p_start}"
            )
            self.ddr[p_start:p_end] = wbt_blob

        # Cache unpacked weights by (ocm_addr_provenance_key, ic, oc, w_bit, if_bit, conv_1x1_opt)
        # Track provenance: ocm_addr -> ddr_addr whenever LD(is_param=True) writes to OCM
        self._ocm_param_src: Dict[int, Tuple[int, int]] = {}
        self._weight_cache: Dict[Tuple[int, int, int, int, int, int, bool], Tuple[Any, np.ndarray, np.ndarray]] = {}

        # Current fetched weight descriptor (mimics hardware weight buffer)
        self._fetched: Optional[Tuple[int, int, int, int, int, int, Optional[bytes]]] = None
        # Continue-mode line buffer (persists across continue_mode conv calls)
        self._continue_buf: Optional[np.ndarray] = None

    def _get_conv_weights(
        self,
        ddr_key: int,
        snap: Optional[bytes],
        subsize: int,
        ic: int,
        oc: int,
        w_bit: int,
        if_bit: int,
        conv_1x1_opt: bool,
        conv_ftr_offset: int,
    ) -> Tuple[Any, np.ndarray, np.ndarray]:
        if ddr_key >= 0:
            cache_key: Any = (ddr_key, subsize, ic, oc, w_bit, if_bit, conv_1x1_opt)
            cached = self._weight_cache.get(cache_key)
            if cached is not None:
                return cached
            raw_slice = memoryview(self.ddr)[ddr_key : ddr_key + subsize]
        else:
            assert snap is not None
            snap_hash = hashlib.blake2b(snap, digest_size=16).digest()
            cache_key = (snap_hash, subsize, ic, oc, w_bit, if_bit, conv_1x1_opt)
            cached = self._weight_cache.get(cache_key)
            if cached is not None:
                return cached
            raw_slice = memoryview(snap)
        w_raw, bias, scale = unpack_wbt_weights(raw_slice, ic, oc, w_bit, if_bit)

        # Hardware symmetric odd-integer weight centering:
        #   w_sym = 2 * w_raw - (2^w_bit - 1)
        w_sym = (2 * w_raw - ((1 << w_bit) - 1)).astype(np.int64)
        if conv_1x1_opt:
            # 1x1 conv path uses centered spatial tap (1, 1) of the 3x3 WBT slot:
            # conv_1x1_opt packs TWO 8-bit 1x1 weights (each split into 4 x 2-bit slices)
            # into the 8 outer taps of a w_bit=2 3x3 kernel (center (1,1) is unused/0).
            # Offset mask subtracts 1 at (kh=1, kw=0) [flat 3] and (kh=2, kw=2) [flat 8].
            if conv_ftr_offset == 1:
                w_sym[:, :, 1, 0] -= 1
                w_sym[:, :, 2, 2] -= 1
            elif conv_ftr_offset != 0:
                raise NotImplementedError(f"Unsupported conv_ftr_offset={conv_ftr_offset}")
            # Reverse 9 taps (true convolution order) and recombine 4 x 2-bit slices with 4^j:
            #   taps 0..3 -> channels [0 : ic] (center tap 4 in delay33)
            #   taps 5..8 -> channels [ic : 2ic] (right tap 5 in delay33)
            w_rev = w_sym.reshape(oc, ic, 9)[:, :, ::-1]
            pows = np.array([1, 4, 16, 64], dtype=np.int64)[None, None, :]
            w0 = (w_rev[:, :, 0:4] * pows).sum(axis=2)
            w1 = (w_rev[:, :, 5:9] * pows).sum(axis=2)
            w_1x1 = np.concatenate([w0, w1], axis=1)[:, :, None, None]  # (oc, 2*ic, 1, 1)
            w_t = torch.from_numpy(w_1x1.astype(np.float64))
            res = (w_t, bias, scale)
            self._weight_cache[cache_key] = res
            return res

        if conv_ftr_offset == 1:
            w_sym -= 1
        elif conv_ftr_offset != 0:
            raise NotImplementedError(f"Unsupported conv_ftr_offset={conv_ftr_offset}")

        # Hardware `delay33` + `convolve` performs true mathematical convolution (180-deg flipped
        # relative to PyTorch F.conv2d cross-correlation). Flip spatial (kh, kw) after applying
        # the conv_ftr_offset mask.
        w_sym = np.ascontiguousarray(w_sym[:, :, ::-1, ::-1])
        w_t = torch.from_numpy(w_sym.astype(np.float64))
        res = (w_t, bias, scale)
        self._weight_cache[cache_key] = res
        return res

    def _exec_dma_subips(
        self,
        data: bytearray,
        uv_data: bytearray,
        dma_stream: Any,
        cmd_kind: str,
        from_detail: Any = None,
        to_detail: Any = None,
    ) -> bytearray:
        cur = data
        in_stride = int(from_detail.subsize) if (from_detail is not None and int(from_detail.subsize) > 0) else len(data)
        n_lines = (len(data) // in_stride) if (in_stride > 0 and len(data) % in_stride == 0) else 1
        to_sub = int(to_detail.subsize) if (to_detail is not None and int(to_detail.subsize) > 0) else 0
        to_tot = to_sub * (int(np.prod(list(to_detail.times))) if (to_detail is not None and to_detail.times) else 1)

        # Expand ResizeSubIP into hardware bilinear/area steps up front.
        expanded: List[Tuple[str, Any]] = []
        for sip in dma_stream.sub_ips:
            for fdesc, fval in sip.ListFields():
                if fdesc.name == "resize":
                    expanded.extend(_lower_resize_subip(fval))
                else:
                    expanded.append((fdesc.name, fval))

        for si, (name, fval) in enumerate(expanded):
            next_name = expanded[si + 1][0] if (si + 1 < len(expanded)) else None
            if name == "yuv_format":
                cur = _subip_yuv_format(cur, uv_data, fval)
            elif name == "ccm":
                cur = _subip_ccm(cur, fval)
            elif name == "padding":
                cur = _subip_padding(cur, fval)
            elif name == "byte_crop":
                cur = _subip_byte_crop(cur, fval)
            elif name == "pack":
                cur = _subip_pack(cur, fval)
            elif name == "bgr_pack":
                cur = _subip_bgr_pack(cur, fval)
            elif name == "unpack":
                cur = _subip_unpack(cur, fval)
            elif name == "bgr_unpack":
                cur = _subip_bgr_unpack(cur, fval)
            elif name == "extract":
                cur, in_stride, n_lines = _subip_extract(cur, fval, in_stride, n_lines)
            elif name == "transpose":
                cur = _subip_transpose(cur, fval)
            elif name == "area_resize":
                ch = int(fval.resize_ch)
                out_h = int(fval.resize_out_h)
                out_w = int(fval.resize_out_w)
                tight_bytes = out_h * out_w * ch * 2
                force_cyc = (
                    ch in (1, 2, 4, 8)
                    and next_name in (None, "area_resize", "bilinear_resize")
                    and (next_name is not None or to_tot > tight_bytes)
                )
                cur = _subip_area_resize(cur, fval, force_out_cyc=force_cyc)
            elif name == "bilinear_resize":
                ch = int(fval.resize_ch)
                out_h = int(fval.resize_out_h)
                out_w = int(fval.resize_out_w)
                tight_bytes = out_h * out_w * ch * 2
                force_cyc = (
                    ch in (1, 2, 4, 8)
                    and next_name in (None, "area_resize", "bilinear_resize")
                    and (next_name is not None or to_tot > tight_bytes)
                )
                cur = _subip_bilinear_resize(cur, fval, force_out_cyc=force_cyc)
            elif name == "affine":
                cur = _subip_affine(cur, fval)
            elif name == "fma":
                cur = _subip_fma(self.ocm, self.ddr, cur, fval)
            else:
                raise NotImplementedError(f"DMA SubIP '{name}' in {cmd_kind} not yet implemented")
        return cur

    def _invalidate_ocm_param(self, to_ocm: Any) -> None:
        if not self._ocm_param_src:
            return
        to_addrs = _get_addrs(to_ocm)
        if not to_addrs:
            return
        sub = int(to_ocm.subsize)
        if sub <= 0:
            return
        steps = [int(x) for x in to_ocm.step]
        times = [int(x) for x in to_ocm.times]
        span = sub
        for st, tm in zip(steps, times):
            if tm > 1 and st > 0:
                span += (tm - 1) * st
        w_lo = min(to_addrs)
        w_hi = max(to_addrs) + span
        to_del = [
            k for k, (_, k_sub) in self._ocm_param_src.items()
            if k < w_hi and w_lo < k + k_sub
        ]
        for k in to_del:
            del self._ocm_param_src[k]

    def _exec_ld(self, ld: Any) -> None:
        has_sips = ld.HasField("dma_stream") and len(ld.dma_stream.sub_ips) > 0
        if ld.is_param and not has_sips and ld.HasField("from_ddr"):
            from_addrs = _get_addrs(ld.from_ddr)
            to_addrs = _get_addrs(ld.to_ocm)
            if len(from_addrs) == 1 and len(to_addrs) == 1 and list(ld.from_ddr.times) == [1]:
                self._ocm_param_src[to_addrs[0]] = (from_addrs[0], int(ld.from_ddr.subsize))
            else:
                self._invalidate_ocm_param(ld.to_ocm)
        else:
            self._invalidate_ocm_param(ld.to_ocm)
        data = _dma_read_detail(self.ddr, ld.from_ddr) if ld.HasField("from_ddr") else bytearray()
        uv_data = _dma_read_detail(self.ddr, ld.uv_from_ddr) if ld.HasField("uv_from_ddr") else bytearray()
        if has_sips:
            data = self._exec_dma_subips(
                data, uv_data, ld.dma_stream, "ld",
                from_detail=ld.from_ddr if ld.HasField("from_ddr") else None,
                to_detail=ld.to_ocm if ld.HasField("to_ocm") else None,
            )
        _dma_write_detail(self.ocm, ld.to_ocm, data)

    def _exec_mv(self, mv: Any) -> None:
        self._invalidate_ocm_param(mv.to_ocm)
        has_sips = mv.HasField("dma_stream") and len(mv.dma_stream.sub_ips) > 0
        data = _dma_read_detail(self.ocm, mv.from_ocm) if mv.HasField("from_ocm") else bytearray()
        uv_data = _dma_read_detail(self.ocm, mv.uv_from_ocm) if mv.HasField("uv_from_ocm") else bytearray()
        if has_sips:
            data = self._exec_dma_subips(
                data, uv_data, mv.dma_stream, "mv",
                from_detail=mv.from_ocm if mv.HasField("from_ocm") else None,
                to_detail=mv.to_ocm if mv.HasField("to_ocm") else None,
            )
        _dma_write_detail(self.ocm, mv.to_ocm, data)

    def _exec_st(self, st: Any) -> None:
        has_sips = st.HasField("dma_stream") and len(st.dma_stream.sub_ips) > 0
        data = _dma_read_detail(self.ocm, st.from_ocm) if st.HasField("from_ocm") else bytearray()
        uv_data = _dma_read_detail(self.ocm, st.uv_from_ocm) if st.HasField("uv_from_ocm") else bytearray()
        if has_sips:
            data = self._exec_dma_subips(
                data, uv_data, st.dma_stream, "st",
                from_detail=st.from_ocm if st.HasField("from_ocm") else None,
                to_detail=st.to_ddr if st.HasField("to_ddr") else None,
            )
        _dma_write_detail(self.ddr, st.to_ddr, data)

    def _exec_fetch(self, fetch: Any) -> None:
        addrs = _get_addrs(fetch.from_ocm)
        ocm_addr = addrs[0]
        subsize = int(fetch.from_ocm.subsize)
        src_info = self._ocm_param_src.get(ocm_addr)
        ddr_key = src_info[0] if (src_info is not None and src_info[1] == subsize) else -1
        # Keep snapshot if not cached by DDR provenance
        snap = None if ddr_key >= 0 else bytes(self.ocm[ocm_addr : ocm_addr + subsize])
        self._fetched = (
            ddr_key,
            ocm_addr,
            subsize,
            int(fetch.ic),
            int(fetch.oc),
            int(fetch.w_bit),
            int(fetch.if_bit),
            snap,
        )

    def _read_conv_add_bytes(self, ain: Any) -> bytes:
        raw = _dma_read_detail(self.ocm, ain.from_ocm)
        lc = int(ain.line_count)
        w_in = int(ain.width)
        c_in = int(ain.c)
        bit = int(ain.bit)
        row_bytes = (w_in * c_in * bit) // 8
        if len(raw) == lc * row_bytes:
            return bytes(raw)
        return np.frombuffer(raw, dtype=np.uint8).reshape(lc, -1)[:, :row_bytes].tobytes()

    def _exec_conv(self, conv: Any) -> None:
        assert self._fetched is not None, "CONV executed without preceding FETCH"
        ddr_key, f_ocm_addr, f_subsize, ic, oc, w_bit, if_bit, snap = self._fetched

        bh = max(1, int(conv.batch_h_cnt))
        sh = max(1, int(conv.l_stride))
        sw = max(1, int(conv.p_stride))
        out_ch = int(conv.output_ch)
        out_lc = int(conv.output_lc)
        out_w = int(conv.output_width)
        is_1x1_opt = bool(conv.conv_1x1_opt)
        is_yuv2bgr = bool(conv.yuv2bgr)

        # 1. Read and concatenate input feature map(s) from OCM -> (N, C_in, H_in, W_in)
        if is_yuv2bgr:
            inp = conv.inputs[0]
            raw = _dma_read_detail(self.ocm, inp.from_ocm)
            lc = int(inp.line_count)
            w_in = int(inp.width)
            bit = int(inp.bit)
            row_bytes = (w_in * bit) // 8
            if len(raw) != lc * row_bytes:
                raw = bytearray(np.frombuffer(raw, dtype=np.uint8).reshape(lc, -1)[:, :row_bytes].tobytes())
            h_img = (lc * 2) // 3
            x_nchw = _conv_yuv420_nv12_to_bgr(raw, h_img, w_in, bit)
            if bh > 1:
                x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1)).reshape(bh, h_img // bh, w_in, x_nchw.shape[1])
                x_nchw = np.transpose(x_nhwc, (0, 3, 1, 2))
            is_fc_3x3 = False
        else:
            # Hardware routes non-unpool inputs to RDMA 0..3 before unpool inputs (RDMA 4..7).
            ordered_inputs = [inp for inp in conv.inputs if not bool(inp.unpool)] + [
                inp for inp in conv.inputs if bool(inp.unpool)
            ]
            in_tensors: List[np.ndarray] = []
            for inp in ordered_inputs:
                raw = _dma_read_detail(self.ocm, inp.from_ocm)
                lc = int(inp.line_count)
                w_in = int(inp.width)
                c_in = int(inp.c)
                bit = int(inp.bit)
                if bit == 8:
                    row_elems = w_in * c_in
                    if len(raw) == lc * row_elems:
                        arr = np.frombuffer(raw, dtype=np.uint8, count=lc * row_elems).reshape(lc, w_in, c_in)
                    else:
                        arr = np.frombuffer(raw, dtype=np.uint8).reshape(lc, -1)[:, :row_elems].reshape(lc, w_in, c_in)
                elif bit == 16:
                    row_bytes = w_in * c_in * 2
                    if len(raw) == lc * row_bytes:
                        arr = np.frombuffer(raw, dtype="<u2", count=lc * w_in * c_in).reshape(lc, w_in, c_in)
                    else:
                        arr = (
                            np.frombuffer(raw, dtype=np.uint8)
                            .reshape(lc, -1)[:, :row_bytes]
                            .copy()
                            .view("<u2")
                            .reshape(lc, w_in, c_in)
                        )
                else:
                    raise NotImplementedError(f"Unsupported conv input bit={bit}")
                if bool(inp.unpool):
                    h_u, w_u, c_u = arr.shape
                    xu = np.zeros((h_u * 2, w_u * 2, c_u), dtype=arr.dtype)
                    xu[0::2, 0::2, :] = arr
                    arr = xu
                in_tensors.append(arr)

            x_hwc = in_tensors[0] if len(in_tensors) == 1 else np.concatenate(in_tensors, axis=2)
            # Split into batch along H if batch_h_cnt > 1 (batch_w_cnt is a no-op on AX620A)
            if bh > 1:
                h_each = x_hwc.shape[0] // bh
                x_nhwc = x_hwc.reshape(bh, h_each, x_hwc.shape[1], x_hwc.shape[2])
            else:
                x_nhwc = x_hwc[None, :, :, :]

            is_fc_3x3 = (sh == 3 and sw == 3 and out_w == 1 and x_hwc.shape[0] == 1 and not is_1x1_opt)
            if is_fc_3x3:
                x_nhwc = x_nhwc.reshape(bh, 3 * (out_lc // bh), 3, ic)

            x_nchw = np.transpose(x_nhwc, (0, 3, 1, 2)).astype(np.int64)

        expected_c = 2 * ic if is_1x1_opt else ic
        if x_nchw.shape[1] != expected_c:
            if x_nchw.shape[1] > expected_c:
                x_nchw = x_nchw[:, :expected_c, :, :]
            else:
                pad_c = expected_c - x_nchw.shape[1]
                x_nchw = np.pad(x_nchw, ((0, 0), (0, pad_c), (0, 0), (0, 0)))

        # Center input: x_sym = 2 * x - (2^if_bit - 1)
        x_bias = (1 << if_bit) - 1
        x_sym = 2 * x_nchw - x_bias

        # Hardware `continue_mode` line buffer: prepend `3 - l_stride` trailing input rows
        # from the previous 3x3 conv strip (2 rows for stride 1, 1 row for stride 2).
        if conv.continue_mode:
            assert self._continue_buf is not None, "continue_mode conv executed without previous linebuf"
            n_keep = max(0, 3 - sh)
            if n_keep > 0:
                x_sym = np.concatenate([self._continue_buf[:, :, -n_keep:, :], x_sym], axis=2)
        if not is_1x1_opt and not is_fc_3x3 and x_sym.shape[2] >= 1:
            k_save = min(2, x_sym.shape[2])
            self._continue_buf = x_sym[:, :, -k_save:, :].copy()

        x_t = torch.from_numpy(x_sym.astype(np.float64))

        # Fetch centered weights + (bias, scale)
        w_t, bias_np, scale_np = self._get_conv_weights(
            ddr_key=ddr_key,
            snap=snap,
            subsize=f_subsize,
            ic=ic,
            oc=oc,
            w_bit=w_bit,
            if_bit=if_bit,
            conv_1x1_opt=is_1x1_opt,
            conv_ftr_offset=int(conv.conv_ftr_offset),
        )

        # Run 2D convolution
        if is_1x1_opt:
            acc_t = F.conv2d(x_t, w_t, bias=None, stride=(1, 1), padding=0)
        else:
            pt = 1 if conv.padding_top else 0
            pb = 1 if conv.padding_bottom else 0
            pl = 1 if conv.padding_left else 0
            pr = 1 if conv.padding_right else 0
            if pt or pb or pl or pr:
                pv_raw = int(conv.padding_value[0]) if len(conv.padding_value) > 0 else 0
                pv_sym = float(2 * pv_raw - x_bias)
                x_t = F.pad(x_t, (pl, pr, pt, pb), mode="constant", value=pv_sym)
            acc_t = F.conv2d(x_t, w_t, bias=None, stride=(sh, sw), padding=0)

        # Post-process: y_fp = float32(trunc(acc / 2)) * scale + (add_input or bias)
        acc_half_i64 = torch.trunc(acc_t * 0.5).to(torch.int64).cpu().numpy()
        fp32_add_mode = int(conv.fp32_add_mode)
        if fp32_add_mode != 0:
            assert conv.HasField("add_input"), "fp32_add_mode requires ConvCmd.add_input"
            add_bytes = self._read_conv_add_bytes(conv.add_input)
            n_b, _, h_conv, w_conv = acc_half_i64.shape
            n_add = n_b * h_conv * w_conv * out_ch
            if fp32_add_mode == 1:
                add_f32 = _ftz32(np.frombuffer(add_bytes, dtype="<f4", count=n_add).reshape(n_b, h_conv, w_conv, out_ch))
            elif fp32_add_mode == 2:
                add_f32 = np.frombuffer(add_bytes, dtype=np.uint8, count=n_add).reshape(n_b, h_conv, w_conv, out_ch).astype(np.float32)
            elif fp32_add_mode == 3:
                packed = np.frombuffer(add_bytes, dtype=np.uint8, count=n_add // 2)
                nibs = np.empty(n_add, dtype=np.uint8)
                nibs[0::2] = packed & 0x0F
                nibs[1::2] = (packed >> 4) & 0x0F
                add_f32 = nibs.reshape(n_b, h_conv, w_conv, out_ch).astype(np.float32)
            elif fp32_add_mode == 4:
                add_f32 = np.frombuffer(add_bytes, dtype="<i2", count=n_add).reshape(n_b, h_conv, w_conv, out_ch).astype(np.float32)
            else:
                raise NotImplementedError(f"Unsupported ConvCmd.fp32_add_mode={fp32_add_mode}")
            add_nchw = np.transpose(add_f32, (0, 3, 1, 2))
            acc_f32 = _ftz32(acc_half_i64[:, :out_ch].astype(np.float32))
            s_f32 = _ftz32(scale_np[:out_ch].astype(np.float32)).reshape(1, out_ch, 1, 1)
            y_fp_np = _ftz32(_ftz32(acc_f32 * s_f32) + add_nchw)
            y_fp = torch.from_numpy(y_fp_np)
        else:
            acc_half = torch.from_numpy(acc_half_i64.astype(np.float32))
            k_t = torch.from_numpy(scale_np).to(torch.float32).view(1, oc, 1, 1)
            b_t = torch.from_numpy(bias_np).to(torch.float32).view(1, oc, 1, 1)
            y_fp = acc_half * k_t + b_t

        pm = int(conv.post_process_mode)
        lp = max(1, int(conv.l_pooling))
        pp = max(1, int(conv.p_pooling))

        if pm == 26:
            if conv.HasField("drc"):
                raise NotImplementedError("ConvDrc with post_process_mode=26 is not supported")
            out_nchw = y_fp[:, :out_ch, :, :].cpu().numpy().astype("<f4")
            out_nhwc = np.ascontiguousarray(np.transpose(out_nchw, (0, 2, 3, 1)))
            out_bytes = out_nhwc.reshape(out_lc, out_w, out_ch).tobytes()
        elif pm == 23:
            y_int = torch.round(y_fp)
            if conv.oftr_bit16_signed:
                y_u16 = torch.clamp(y_int, -32768.0, 32767.0).to(torch.int16).cpu().numpy().view(np.uint16)
            else:
                y_u16 = torch.clamp(y_int, 0.0, 65535.0).to(torch.int32).cpu().numpy().astype(np.uint16)
            y_u16 = y_u16[:, :out_ch, :, :]
            if conv.HasField("drc"):
                y_drc = _apply_conv_drc(y_u16, conv.drc)
                out_bw = int(conv.drc.output_bitwidth) or 16
                if out_bw == 16:
                    out_nchw = y_drc.astype("<u2")
                elif out_bw == 8:
                    out_nchw = y_drc.astype(np.uint8)
                else:
                    raise NotImplementedError(f"Unsupported ConvDrc output_bitwidth={out_bw}")
            else:
                out_nchw = y_u16.astype("<u2")
            out_nhwc = np.ascontiguousarray(np.transpose(out_nchw, (0, 2, 3, 1)))
            out_bytes = out_nhwc.reshape(out_lc, out_w, out_ch).tobytes()
        elif pm in (24, 25):
            assert conv.HasField("add_input"), f"post_process_mode={pm} requires ConvCmd.add_input"
            if pm == 24:
                y_i64 = np.clip(acc_half_i64[:, :out_ch], -32768, 32767)
            else:
                y_int = np.rint(y_fp[:, :out_ch].cpu().numpy()).astype(np.int64)
                if conv.oftr_bit16_signed:
                    y_i64 = np.clip(y_int, -32768, 32767)
                else:
                    y_i64 = np.clip(y_int, 0, 65535)
            if conv.HasField("drc"):
                y_drc = _apply_conv_drc(y_i64 & 0xFFFF, conv.drc)
                if bool(conv.drc.output_sign):
                    y_i64 = y_drc.astype(np.uint16).view(np.int16).astype(np.int64)
                else:
                    y_i64 = y_drc.astype(np.uint16).astype(np.int64)
            plus_mode = int(conv.plus_mode)
            add_signed = bool(conv.conv_add_iftr_signed)
            add_bytes = self._read_conv_add_bytes(conv.add_input)
            n_b, _, h_conv, w_conv = y_i64.shape
            add_ch = out_ch if plus_mode in (0, 2) else (out_ch // 2)
            add_dt = ("<i2" if add_signed else "<u2") if plus_mode in (0, 1) else np.uint8
            add_arr = np.frombuffer(add_bytes, dtype=add_dt, count=n_b * h_conv * w_conv * add_ch).reshape(
                n_b, h_conv, w_conv, add_ch
            )
            add_i64 = np.transpose(add_arr, (0, 3, 1, 2)).astype(np.int64)
            if plus_mode in (0, 2):
                y_i64 = np.clip(y_i64 + add_i64, 0, 65535)
            elif plus_mode in (1, 3):
                for g in range(add_ch // 4):
                    c0, c1 = 8 * g, 8 * g + 4
                    a0, a1 = 4 * g, 4 * g + 4
                    y_i64[:, c0:c1, :, :] = np.clip(y_i64[:, c0:c1, :, :] + add_i64[:, a0:a1, :, :], 0, 65535)
            else:
                raise NotImplementedError(f"Unsupported ConvCmd.plus_mode={plus_mode}")
            out_nchw = (y_i64 & 0xFFFF).astype("<u2")
            out_nhwc = np.ascontiguousarray(np.transpose(out_nchw, (0, 2, 3, 1)))
            out_bytes = out_nhwc.reshape(out_lc, out_w, out_ch).tobytes()
        elif pm == 20:
            if conv.HasField("drc"):
                raise NotImplementedError("ConvDrc with post_process_mode=20 is not supported")
            out_bit = int(conv.output_bit)
            qmax = float((1 << out_bit) - 1)
            y_q = torch.clamp(torch.round(y_fp), 0.0, qmax)
            if lp > 1 or pp > 1:
                y_q = F.max_pool2d(y_q, kernel_size=(lp, pp), stride=(lp, pp))
            out_nchw = y_q[:, :out_ch, :, :].to(torch.uint8).cpu().numpy()
            out_nhwc = np.ascontiguousarray(np.transpose(out_nchw, (0, 2, 3, 1)))
            out_bytes = out_nhwc.reshape(out_lc, out_w, out_ch).tobytes()
        else:
            raise NotImplementedError(f"Unsupported post_process_mode={pm}")

        # Write output NHWC bytes via conv.output_ocm Detail (supports channel-strided writes).
        self._invalidate_ocm_param(conv.output_ocm)
        _dma_write_detail(self.ocm, conv.output_ocm, out_bytes)

    def run_raw(self, inputs: Dict[str, bytes | np.ndarray]) -> Dict[str, bytes]:
        """Run one forward pass with raw input byte buffers keyed by PulsarModel input name."""
        # Reset OCM and volatile pipeline state for each frame.
        self.ocm = bytearray(self.neu.ocm_size)
        self._ocm_param_src.clear()
        self._continue_buf = None
        self._fetched = None

        # Write inputs into DDR
        for name, (start, end) in self.neu.input_addrs.items():
            if name not in inputs:
                raise KeyError(f"Missing input {name!r}; expected {list(self.neu.input_addrs.keys())}")
            val = inputs[name]
            raw = val.tobytes() if isinstance(val, np.ndarray) else bytes(val)
            expected = end - start
            if len(raw) != expected:
                raise ValueError(f"Input {name!r} byte size {len(raw)} != expected {expected}")
            self.ddr[start:end] = raw

        # Execute topologically sorted command list
        for c in self.neu.pulsar_model.cmds.cmds:
            w = c.WhichOneof("cmd")
            if w == "ld":
                self._exec_ld(c.ld)
            elif w == "fetch":
                self._exec_fetch(c.fetch)
            elif w == "conv":
                self._exec_conv(c.conv)
            elif w == "mv":
                self._exec_mv(c.mv)
            elif w == "st":
                self._exec_st(c.st)
            elif w in ("sync", "debug", None):
                pass
            else:
                raise NotImplementedError(f"Unsupported NPU command {w!r}")

        # Read output slices from DDR
        return {
            name: bytes(self.ddr[start:end])
            for name, (start, end) in self.neu.output_addrs.items()
        }

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Python unit and synthetic end-to-end tests for ``axjoint-emu``.

Runs without external `.joint` files by synthesizing minimal Pulsar v1 `.joint`
archives in memory/tempdir (FlatBuffer ``DotNeu`` + ``ExtraInfo`` +
``topo.bin`` + zlib ``PulsarModel`` + WBT-packed weights):

  1. ``wire_pb`` protobuf wire decoding (varints, signed int32, packed/unpacked,
     ``HasField`` / ``WhichOneof`` / ``ListFields`` / unknown field skipping)
  2. ``unpack_wbt_weights`` across ``w_bit in (2, 4, 8)`` x ``if_bit in (8, 16)``
  3. Synthetic ``.joint`` -> ``parse_joint_neu`` -> ``compile_joint_to_axir`` ->
     ``AxirSession`` / ``JointSession`` (CPU 1T, CPU 4T, Metal 4) vs exact math
  4. Optional ``ref_runner`` (if PyTorch installed) and ONNX bit-exact + NCHW
     optimizer + clean-FP32 export (if onnx/onnxruntime installed)
  5. CLI smoke tests (``inspect``, ``compile``, ``run``, ``bench``)
"""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from axjoint import (
    AxirSession,
    JointSession,
    backend_name,
    compile_joint_to_axir,
    metal_available,
    parse_joint_neu,
    unpack_wbt_weights,
)
from axjoint.wire_pb import Cmd, Detail, PulsarModel, parse_pulsar_model


# Minimal Protobuf wire encoder (test helper only)

def _enc_varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_varint(fn: int, v: int) -> bytes:
    return _enc_varint((fn << 3) | 0) + _enc_varint(v)


def _pb_bytes(fn: int, payload: bytes) -> bytes:
    return _enc_varint((fn << 3) | 2) + _enc_varint(len(payload)) + payload


def _pb_str(fn: int, text: str) -> bytes:
    return _pb_bytes(fn, text.encode("utf-8"))


def _pb_packed_i32(fn: int, vals: Sequence[int]) -> bytes:
    body = b"".join(_enc_varint(int(v)) for v in vals)
    return _pb_bytes(fn, body)


def _pb_f32(fn: int, val: float) -> bytes:
    return _enc_varint((fn << 3) | 5) + struct.pack("<f", float(val))


def _pb_packed_f64(fn: int, vals: Sequence[float]) -> bytes:
    body = b"".join(struct.pack("<d", float(v)) for v in vals)
    return _pb_bytes(fn, body)


# Inverse WBT weight packer (test helper for synthetic.joint & WBT unit tests)

def pack_wbt_weights(
    w_raw: np.ndarray,
    bias: np.ndarray,
    scale: np.ndarray,
    w_bit: int,
    if_bit: int,
) -> bytes:
    """Pack ``w_raw (oc, ic, 3, 3)`` + ``(bias, scale)`` into AX620A WBT layout."""
    oc, ic, kh, kw = w_raw.shape
    assert (kh, kw) == (3, 3)
    oc_blk = 64 // w_bit
    ic_blk = 128 // if_bit
    pad_oc = max(((oc + oc_blk - 1) // oc_blk) * oc_blk, oc_blk)
    pad_ic = max(((ic + ic_blk - 1) // ic_blk) * ic_blk, ic_blk)
    w_size = (9 * pad_oc * pad_ic * w_bit * if_bit) // 32
    w_buf = np.zeros(w_size, dtype=np.uint8)

    n_oc_blks = pad_oc // oc_blk
    slice_step = ic_blk * 9 * if_bit
    n_slices = w_bit // 2
    w_flat = w_raw.reshape(oc, ic, 9)
    for o in range(oc):
        for i in range(ic):
            for k in range(9):
                val = int(w_flat[o, i, k])
                block_term = (
                    ((oc_blk * w_bit * n_oc_blks * (i // ic_blk)) >> 1)
                    + ((w_bit * (o % oc_blk)) >> 1)
                    + ((oc_blk * w_bit * (o // oc_blk)) >> 1)
                )
                base = if_bit * (ic_blk * (k + 9 * block_term) + (i % ic_blk))
                for s in range(n_slices):
                    bits2 = (val >> (2 * s)) & 3
                    bit_pos = 2 * ((base + s * slice_step) >> 2)
                    w_buf[bit_pos >> 3] |= np.uint8(bits2 << (bit_pos & 7))

    aux = np.zeros(2 * pad_oc, dtype="<f4")
    aux[0 : 2 * oc : 2] = bias.astype("<f4")
    aux[1 : 2 * oc : 2] = scale.astype("<f4")
    return w_buf.tobytes() + aux.tobytes()


# Minimal FlatBuffer builder for synthetic DotNeu + ExtraInfo

class _FbBuilder:
    """Tiny bottom-up FlatBuffer builder for unit tests."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def align(self, n: int) -> None:
        rem = len(self.buf) & (n - 1)
        if rem:
            self.buf.extend(b"\x00" * (n - rem))

    def write_bytes_vec(self, data: bytes) -> int:
        self.align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(data)))
        self.buf.extend(data)
        return pos

    def write_string(self, s: str) -> int:
        raw = s.encode("utf-8")
        self.align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(raw)))
        self.buf.extend(raw)
        self.buf.append(0)
        return pos

    def write_i32_vec(self, vals: Sequence[int]) -> int:
        self.align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack(f"<I{len(vals)}i", len(vals), *vals))
        return pos

    def write_table_vec(self, offsets: Sequence[int]) -> int:
        self.align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(offsets)))
        for target in offsets:
            cur = len(self.buf)
            self.buf.extend(struct.pack("<I", target - cur))
        return pos

    def write_table(self, num_fields: int, field_specs: Dict[int, Tuple[str, int]]) -> int:
        """field_specs[fi] = ('u32_off' | 'i8' | 'u8' | 'i32', value_or_target_pos)."""
        self.align(4)
        vtable_size = 4 + 2 * num_fields
        # Layout table body first to compute offsets, then prepend vtable
        body_offsets: Dict[int, int] = {}
        body = bytearray(4)  # soffset to vtable filled after
        for fi in sorted(field_specs.keys()):
            kind, _ = field_specs[fi]
            if kind in ("u32_off", "i32"):
                while len(body) & 3:
                    body.append(0)
                body_offsets[fi] = len(body)
                body.extend(b"\x00\x00\x00\x00")
            else:
                body_offsets[fi] = len(body)
                body.append(0)
        while len(body) & 3:
            body.append(0)
        obj_size = len(body)

        vtable_pos = len(self.buf)
        vtable = bytearray(struct.pack("<HH", vtable_size, obj_size))
        for fi in range(num_fields):
            vtable.extend(struct.pack("<H", body_offsets.get(fi, 0)))
        self.buf.extend(vtable)
        self.align(4)
        tbl_pos = len(self.buf)
        struct.pack_into("<i", body, 0, tbl_pos - vtable_pos)
        for fi, (kind, val) in field_specs.items():
            off = body_offsets[fi]
            if kind == "u32_off":
                # FlatBuffer uoffset_t is unsigned and must point forward; use
                # _build_flatbuffer_extra_info / _build_flatbuffer_dot_neu for tables with offsets.
                raise RuntimeError("Use forward-offset builder for u32_off fields")
            elif kind == "i32":
                struct.pack_into("<i", body, off, val)
            elif kind == "i8":
                struct.pack_into("<b", body, off, val)
            elif kind == "u8":
                struct.pack_into("<B", body, off, val)
        self.buf.extend(body)
        return tbl_pos


def _build_flatbuffer_extra_info(layers: List[Tuple[str, int, int, List[int], int]]) -> bytes:
    """Build valid forward-offset FlatBuffer AX630ATensorMeta.

    layers: list of (name, io_type_code, data_fmt_code, shape, bit)
    """
    # FlatBuffer uoffset_t is unsigned forward offset, so write root -> vec -> tables -> payloads
    # Use a simple two-pass emitter with placeholder patching.
    buf = bytearray(4)  # root uoffset at 0
    patches: List[Tuple[int, str]] = []
    labels: Dict[str, int] = {}

    def align(n: int) -> None:
        rem = len(buf) & (n - 1)
        if rem:
            buf.extend(b"\x00" * (n - rem))

    def mark(name: str) -> int:
        labels[name] = len(buf)
        return labels[name]

    def emit_uoff(target: str) -> None:
        patches.append((len(buf), target))
        buf.extend(b"\x00\x00\x00\x00")

    # Root table: 1 field (field[0] = uoff to layers_vec)
    align(4)
    vtab_root = len(buf)
    buf.extend(struct.pack("<HHH", 6, 8, 4))
    align(4)
    tbl_root = mark("root")
    buf.extend(struct.pack("<i", tbl_root - vtab_root))
    emit_uoff("layers_vec")
    struct.pack_into("<I", buf, 0, tbl_root)

    align(4)
    mark("layers_vec")
    buf.extend(struct.pack("<I", len(layers)))
    for i in range(len(layers)):
        emit_uoff(f"lm_{i}")

    for i, (name, io_code, fmt_code, shape, bit) in enumerate(layers):
        align(4)
        vtab_lm = len(buf)
        # 10 fields: [0]=name@4, [1]=io@8, [2]=fmt@9, [3]=shape@12, [4]=bit@16, [9]=ori_name@20
        buf.extend(struct.pack("<HH10H", 24, 24, 4, 8, 9, 12, 16, 0, 0, 0, 0, 20))
        align(4)
        tbl_lm = mark(f"lm_{i}")
        buf.extend(struct.pack("<i", tbl_lm - vtab_lm))
        emit_uoff(f"lm_{i}_name")
        buf.extend(struct.pack("<bb", io_code, fmt_code))
        buf.extend(b"\x00\x00")
        emit_uoff(f"lm_{i}_shape")
        buf.extend(struct.pack("<B", bit))
        buf.extend(b"\x00\x00\x00")
        emit_uoff(f"lm_{i}_name")

        align(4)
        mark(f"lm_{i}_name")
        raw = name.encode("utf-8")
        buf.extend(struct.pack("<I", len(raw)))
        buf.extend(raw)
        buf.append(0)

        align(4)
        mark(f"lm_{i}_shape")
        buf.extend(struct.pack(f"<I{len(shape)}i", len(shape), *shape))

    for pos, target in patches:
        struct.pack_into("<I", buf, pos, labels[target] - pos)
    return bytes(buf)


def _build_flatbuffer_dot_neu(wbt: bytes, extra_info: bytes, pm_zlib: bytes) -> bytes:
    """Build a minimal valid DotNeu FlatBuffer with fields 4 (ModelParam), 7 (ExtraInfo), 8 (PulsarModelZlib)."""
    buf = bytearray(4)
    patches: List[Tuple[int, str]] = []
    labels: Dict[str, int] = {}

    def align(n: int) -> None:
        rem = len(buf) & (n - 1)
        if rem:
            buf.extend(b"\x00" * (n - rem))

    def mark(name: str) -> int:
        labels[name] = len(buf)
        return labels[name]

    def emit_uoff(target: str) -> None:
        patches.append((len(buf), target))
        buf.extend(b"\x00\x00\x00\x00")

    # Root table with 9 fields: [4]=wbt_vec@4, [7]=extra_info@8, [8]=pm_zlib@12
    align(4)
    vtab_root = len(buf)
    buf.extend(struct.pack("<HH9H", 22, 16, 0, 0, 0, 0, 4, 0, 0, 8, 12))
    align(4)
    tbl_root = mark("root")
    buf.extend(struct.pack("<i", tbl_root - vtab_root))
    emit_uoff("wbt_vec")
    emit_uoff("extra_info")
    emit_uoff("pm_zlib")
    struct.pack_into("<I", buf, 0, tbl_root)

    align(4)
    mark("wbt_vec")
    buf.extend(struct.pack("<I", 1))
    emit_uoff("wbt_tbl_0")

    align(4)
    vtab_mp = len(buf)
    buf.extend(struct.pack("<HH2H", 8, 12, 4, 8))
    align(4)
    tbl_mp = mark("wbt_tbl_0")
    buf.extend(struct.pack("<i", tbl_mp - vtab_mp))
    emit_uoff("wbt_bytes_0")
    emit_uoff("wbt_name_0")

    align(4)
    mark("wbt_bytes_0")
    buf.extend(struct.pack("<I", len(wbt)))
    buf.extend(wbt)

    align(4)
    mark("wbt_name_0")
    nm = b"default"
    buf.extend(struct.pack("<I", len(nm)))
    buf.extend(nm)
    buf.append(0)

    align(4)
    mark("extra_info")
    buf.extend(struct.pack("<I", len(extra_info)))
    buf.extend(extra_info)

    align(4)
    mark("pm_zlib")
    buf.extend(struct.pack("<I", len(pm_zlib)))
    buf.extend(pm_zlib)

    for pos, target in patches:
        struct.pack_into("<I", buf, pos, labels[target] - pos)
    return bytes(buf)


def build_synthetic_joint(out_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Create a complete synthetic 1-conv `.joint` tarball and return ``(sample_input, expected_f32_output)``."""
    H, W, C, OC = 4, 4, 4, 8
    w_bit, if_bit = 8, 8
    rng = np.random.default_rng(12345)
    x_u8 = rng.integers(0, 256, size=(1, H, W, C), dtype=np.uint8)
    w_raw = rng.integers(100, 156, size=(OC, C, 3, 3), dtype=np.int32)
    bias = rng.uniform(-1.0, 1.0, size=(OC,)).astype(np.float32)
    scale = rng.uniform(0.001, 0.01, size=(OC,)).astype(np.float32)
    wbt = pack_wbt_weights(w_raw, bias, scale, w_bit=w_bit, if_bit=if_bit)

    # Exact AX620A reference math:
    # x_sym = 2*x - 255, w_sym = 2*w_raw - 255 - 1 (conv_ftr_offset=1, w_bit=8)
    # Note: hardware kernel uses spatial flip vs cross-correlation; conv_1x1_opt=False, pad=1, stride=1
    w_sym = 2 * w_raw - 255 - 1  # even integer => w_c = w_raw - 128, w_sym = 2*w_c
    w_c = w_sym // 2
    # Spatial flip (180 deg) matching AX620A 3x3 convolution convention
    w_c_flip = w_c[:, :, ::-1, ::-1]
    y_ref = np.zeros((1, H, W, OC), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            for o in range(OC):
                acc_sym = 0
                for dy in range(3):
                    for dx in range(3):
                        iy, ix = y + dy - 1, x + dx - 1
                        for c in range(C):
                            xv = int(x_u8[0, iy, ix, c]) if (0 <= iy < H and 0 <= ix < W) else 128
                            acc_sym += (2 * xv - 255) * (2 * int(w_c_flip[o, c, dy, dx]))
                acc_half = int(acc_sym / 2)  # exact integer truncation toward 0
                y_ref[0, y, x, o] = np.float32(np.float32(acc_half) * scale[o] + bias[o])

    # Build PulsarModel protobuf wire stream:
    # DDR layout: [0..in_sz) input `data`, [in_sz..in_sz+out_sz) output `op_out`, [param_base..param_end) WBT
    in_sz = H * W * C
    out_sz = H * W * OC * 4
    param_base = 0x1000
    param_end = param_base + len(wbt)

    def _detail(addr: int, subsize: int, times: Sequence[int] = (), steps: Sequence[int] = ()) -> bytes:
        d = _pb_packed_i32(8, [addr]) + _pb_varint(3, subsize)
        if times:
            d += _pb_packed_i32(4, times)
        if steps:
            d += _pb_packed_i32(2, steps)
        return d

    # Cmd 0: LD(is_param=True) WBT from DDR param_base -> OCM 0x0
    ld_param = (
        _pb_bytes(1, _detail(param_base, len(wbt)))
        + _pb_bytes(4, _detail(0x0, len(wbt)))
        + _pb_varint(5, 1)
    )
    # Cmd 1: FETCH from OCM 0x0
    fetch_cmd = (
        _pb_bytes(1, _detail(0x0, len(wbt)))
        + _pb_varint(2, C)
        + _pb_varint(3, OC)
        + _pb_varint(4, w_bit)
        + _pb_varint(5, if_bit)
        + _pb_varint(6, 26)
    )
    # Cmd 2: LD input from DDR 0 -> OCM 0x10000
    ld_in = _pb_bytes(1, _detail(0, in_sz)) + _pb_bytes(4, _detail(0x10000, in_sz))
    # Cmd 3: CONV OCM 0x10000 -> OCM 0x20000 (pm=26 f32, pad=1, stride=1, conv_ftr_offset=1, padding_value=128)
    conv_in = (
        _pb_bytes(1, _detail(0x10000, in_sz))
        + _pb_varint(2, H)
        + _pb_varint(3, if_bit)
        + _pb_varint(4, C)
        + _pb_varint(5, W)
    )
    conv_cmd = (
        _pb_bytes(1, conv_in)
        + _pb_bytes(3, _detail(0x20000, out_sz))
        + _pb_varint(4, 1)  # batch_h_cnt
        + _pb_varint(5, 1)  # batch_w_cnt
        + _pb_varint(6, 1)  # l_pooling
        + _pb_varint(7, 1)  # p_pooling
        + _pb_varint(8, 1)  # padding_top
        + _pb_varint(9, 1)  # padding_bottom
        + _pb_varint(10, 1)  # padding_left
        + _pb_varint(11, 1)  # padding_right
        + _pb_varint(13, 1)  # l_stride
        + _pb_varint(14, 1)  # p_stride
        + _pb_varint(15, w_bit)
        + _pb_varint(16, 1)  # group_conv_num
        + _pb_varint(17, 26)  # post_process_mode = f32
        + _pb_varint(19, 32)  # output_bit
        + _pb_varint(20, OC)
        + _pb_varint(21, H)
        + _pb_varint(22, W)
        + _pb_varint(28, 1)  # conv_ftr_offset = 1
        + _pb_packed_i32(34, [128])
    )
    # Cmd 4: ST OCM 0x20000 -> DDR in_sz
    st_out = _pb_bytes(1, _detail(0x20000, out_sz)) + _pb_bytes(4, _detail(in_sz, out_sz))

    cmds_pb = (
        _pb_bytes(1, _pb_bytes(4, ld_param))
        + _pb_bytes(1, _pb_bytes(11, fetch_cmd))
        + _pb_bytes(1, _pb_bytes(4, ld_in))
        + _pb_bytes(1, _pb_bytes(12, conv_cmd))
        + _pb_bytes(1, _pb_bytes(5, st_out))
    )
    base_addrs_pb = (
        _pb_bytes(1, _pb_str(1, "data") + _pb_varint(2, 0) + _pb_varint(3, in_sz))
        + _pb_bytes(2, _pb_str(1, "op_out") + _pb_varint(2, in_sz) + _pb_varint(3, in_sz + out_sz))
        + _pb_bytes(4, _pb_str(1, "wbt0") + _pb_varint(2, param_base) + _pb_varint(3, param_end))
    )
    pm_pb = _pb_bytes(1, cmds_pb) + _pb_bytes(2, base_addrs_pb) + _pb_varint(9, 1)
    pm_zlib = zlib.compress(pm_pb)

    extra_info = _build_flatbuffer_extra_info([
        ("data", 1, 0, [1, H, W, C], 8),
        ("op_out", 2, 0, [1, H, W, OC], 32),
    ])
    dot_neu = _build_flatbuffer_dot_neu(wbt, extra_info, pm_zlib)

    topo_pb = (
        _pb_bytes(3, _pb_str(1, "part_0") + _pb_str(2, "data"))
        + _pb_bytes(4, _pb_str(1, "part_0") + _pb_str(2, "op_out"))
        + _pb_str(5, "output")
        + _pb_str(7, "input")
    )

    with tarfile.open(out_path, "w:gz") as tf:
        for name, blob in (("topo.bin", topo_pb), ("part_0.neu", dot_neu)):
            ti = tarfile.TarInfo(name)
            ti.size = len(blob)
            tf.addfile(ti, io.BytesIO(blob))

    return x_u8, y_ref


# Unit & integration tests

def test_wire_pb() -> None:
    # Packed vs unpacked signed negative int32, unknown field skip, WhichOneof, ListFields
    det_packed = _pb_packed_i32(2, [-12, 0, 42]) + _pb_varint(3, 64) + _pb_varint(99, 12345)
    d1 = Detail().parse_from_buffer(det_packed)
    assert d1.step == [-12, 0, 42]
    assert d1.subsize == 64

    det_unpacked = _pb_varint(2, -12) + _pb_varint(2, 0) + _pb_varint(2, 42) + _pb_varint(3, 64)
    d2 = Detail().parse_from_buffer(det_unpacked)
    assert d2.step == [-12, 0, 42]
    assert d2.subsize == 64

    # Debug alongside ld must NOT clobber WhichOneof("cmd")
    cmd_bytes = _pb_bytes(4, _pb_varint(5, 1)) + _pb_bytes(13, _pb_str(1, "conv1"))
    c = Cmd().parse_from_buffer(cmd_bytes)
    assert c.WhichOneof("cmd") == "ld"
    assert c.HasField("ld") and c.HasField("debug")
    assert c.ld.is_param is True
    assert c.debug.layer_name == "conv1"
    names = [fd.name for fd, _ in c.ListFields()]
    assert "ld" in names and "debug" in names
    print("  [PASS] wire_pb unit tests")


def test_wbt_pack_unpack() -> None:
    rng = np.random.default_rng(7)
    for w_bit in (2, 4, 8):
        for if_bit in (8, 16):
            oc, ic = 13, 19
            w_orig = rng.integers(0, 1 << w_bit, size=(oc, ic, 3, 3), dtype=np.int32)
            bias = rng.uniform(-5.0, 5.0, size=(oc,)).astype(np.float32)
            scale = rng.uniform(0.001, 0.1, size=(oc,)).astype(np.float32)
            packed = pack_wbt_weights(w_orig, bias, scale, w_bit=w_bit, if_bit=if_bit)
            w_dec, b_dec, s_dec = unpack_wbt_weights(packed, ic=ic, oc=oc, w_bit=w_bit, if_bit=if_bit)
            assert np.array_equal(w_dec, w_orig), f"w mismatch for {w_bit}w{if_bit}f"
            assert np.array_equal(b_dec, bias)
            assert np.array_equal(s_dec, scale)
    print("  [PASS] WBT pack/unpack (2w/4w/8w x 8f/16f)")


def test_bgr_pack_unpack() -> None:
    from axjoint.ref_runner import _subip_bgr_pack, _subip_bgr_unpack
    from axjoint.wire_pb import BGRPackSubIP, BGRUnpackSubIP

    cfg_p = BGRPackSubIP()
    cfg_p.bgr_pack_bit = 8
    cfg_u = BGRUnpackSubIP()
    cfg_u.bgr_unpack_bit = 8
    raw_bgr = bytearray([10, 20, 30, 40, 50, 60])
    packed = _subip_bgr_pack(raw_bgr, cfg_p)
    assert list(packed) == [10, 20, 30, 0, 40, 50, 60, 0]
    unpacked = _subip_bgr_unpack(packed, cfg_u)
    assert unpacked == raw_bgr
    print("  [PASS] BGR pack/unpack SubIP")


def test_synthetic_end_to_end() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="axjoint_py_test_"))
    try:
        jp = tmp / "tiny_conv.joint"
        x_u8, y_ref = build_synthetic_joint(jp)

        neu = parse_joint_neu(jp)
        assert neu.meta is not None
        assert neu.meta.inputs[0].logical_name == "input"
        assert neu.meta.outputs[0].logical_name == "output"
        assert neu.meta.inputs[0].neu_shape == [1, 4, 4, 4]
        assert neu.meta.outputs[0].neu_shape == [1, 4, 4, 8]

        axir_p = tmp / "tiny_conv.axir"
        info = compile_joint_to_axir(jp, axir_p)
        assert info["num_ops"] >= 2

        with AxirSession(axir_p, backend="cpu") as scpu:
            y_cpu1 = scpu.run({"input": x_u8}, num_threads=1)["output"]
            y_cpu4 = scpu.run({"input": x_u8}, num_threads=4)["output"]
            assert y_cpu1.tobytes() == y_ref.tobytes(), "CPU(1T) vs exact math mismatch"
            assert y_cpu4.tobytes() == y_ref.tobytes(), "CPU(4T) vs exact math mismatch"

        if metal_available():
            with AxirSession(axir_p, backend="metal") as smtl:
                y_mtl = smtl.run({"input": x_u8})["output"]
                assert y_mtl.tobytes() == y_ref.tobytes(), "Metal 4 vs exact math mismatch"

        with JointSession(jp, backend="auto", cache_dir=tmp / "cache") as js:
            y_js = js.run({"input": x_u8})["output"]
            assert y_js.tobytes() == y_ref.tobytes(), "JointSession vs exact math mismatch"

        print(f"  [PASS] synthetic .joint -> .axir -> CPU({backend_name('cpu')}) & Metal({metal_available()}) 0 B diff")

        # Optional: PyTorch reference runner
        try:
            import torch  # noqa: F401
            from axjoint.ref_runner import AX620ANativeSession

            ref = AX620ANativeSession(jp)
            ref_out = ref.run_raw({"data": x_u8.tobytes()})["op_out"]
            assert ref_out == y_ref.tobytes(), "PyTorch ref_runner mismatch"
            print("  [PASS] optional ref_runner (PyTorch) 0 B diff")
        except ImportError:
            print("  [SKIP] optional ref_runner (torch not installed)")

        # Optional: ONNX bit-exact + NCHW optimizer + Clean FP32
        try:
            import onnx
            import onnxruntime as ort
            from axjoint.ir_compiler import export_joint_to_onnx_merged
            from axjoint.onnx_clean_fp32 import export_joint_to_onnx_clean_fp32
            from axjoint.onnx_nchw_opt import optimize_onnx_model

            exact_p = tmp / "tiny_exact.onnx"
            m, _ = export_joint_to_onnx_merged(jp, exact_p)
            m_opt, _ = optimize_onnx_model(m)
            onnx.save(m_opt, str(exact_p))
            ort_s = ort.InferenceSession(str(exact_p), providers=["CPUExecutionProvider"])
            y_ort = ort_s.run(None, {"input": x_u8})[0]
            assert np.ascontiguousarray(y_ort).tobytes() == y_ref.tobytes(), "ONNX(opt) vs exact math mismatch"

            fp32_p = tmp / "tiny_fp32.onnx"
            export_joint_to_onnx_clean_fp32(jp, fp32_p)
            fp_s = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
            y_fp = fp_s.run(None, {"input": x_u8})[0]
            max_err = float(np.max(np.abs(y_fp - y_ref)))
            assert max_err < 1e-3, f"Clean FP32 drift too large: {max_err}"
            print(f"  [PASS] optional ONNX exact+opt (0 B diff) & clean-fp32 (max_err={max_err:.2e})")
        except ImportError:
            print("  [SKIP] optional ONNX tests (onnx/onnxruntime not installed)")

        # CLI smoke test
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "python")
        for subcmd in [
            [sys.executable, "-m", "axjoint", "inspect", str(jp)],
            [sys.executable, "-m", "axjoint", "compile", str(jp), "-o", str(tmp / "cli.axir")],
            [sys.executable, "-m", "axjoint", "inspect", str(tmp / "cli.axir")],
            [sys.executable, "-m", "axjoint", "run", str(tmp / "cli.axir"), "--backend", "cpu"],
            [sys.executable, "-m", "axjoint", "bench", str(tmp / "cli.axir"), "--backend", "cpu", "--runs", "3", "--warmup", "1"],
        ]:
            subprocess.run(subcmd, env=env, check=True, capture_output=True, text=True)
        print("  [PASS] CLI subcommands (inspect/compile/run/bench)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_conv_drc_stride2_continue_and_argmax() -> None:
    """Synthetic test covering stride-2 continue_mode (1-row halo), ConvCmd.drc LUT,
    and FMA Stats ARGMAX (verifying non-1.0 scale is ignored for index outputs)."""
    H, W, C, OC = 4, 4, 4, 8
    w_bit, if_bit = 8, 8
    rng = np.random.default_rng(2026)
    x_u8 = rng.integers(0, 256, size=(1, H, W, C), dtype=np.uint8)
    w_raw = rng.integers(100, 156, size=(OC, C, 3, 3), dtype=np.int32)
    bias = rng.uniform(10000.0, 50000.0, size=(OC,)).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, size=(OC,)).astype(np.float32)
    wbt = pack_wbt_weights(w_raw, bias, scale, w_bit=w_bit, if_bit=if_bit)

    # 2-segment piecewise-linear ConvDrc LUT (LeakyReLU-like):
    # segment 0: [0, 32768) -> [0, 8192]; segment 1: [32768, 65535] -> [8192, 65535]
    drc_starts = [0, 32768] + [65535] * 14
    drc_steps = [2097152.0, 2097216.0]
    drc_lut = [0] * 257
    for j in range(16):
        drc_lut[j] = int(round(j * 8192 / 16))
    for j in range(16):
        drc_lut[16 + j] = int(round(8192 + j * (65535 - 8192) / 16))
    for k in range(32, 257):
        drc_lut[k] = 65535

    def _eval_drc(val_u16: int) -> int:
        starts = np.asarray(drc_starts, dtype=np.int64)
        steps = np.zeros(16, dtype=np.int64)
        for idx, sv in enumerate(drc_steps):
            steps[idx] = int(sv) & 0xFFFFFFFF
        lut = np.asarray(drc_lut, dtype=np.int64)
        p = int(np.searchsorted(starts, val_u16, side="right") - 1)
        p = max(0, min(15, p))
        v = int(steps[p]) * (val_u16 - int(starts[p])) + 0x8000
        sub = v >> 32
        frac = (v >> 16) & 0xFFFF
        if sub > 15:
            return int(lut[16 * p + 16])
        i0 = 16 * p + sub
        return int((((0x10000 - frac) * int(lut[i0]) + frac * int(lut[i0 + 1])) + 0x8000) >> 16)

    # Exact reference for stride=(2,2) 3x3 conv with top/left pad=1, pv=0 -> output (1, 2, 2, OC) u16 -> DRC -> ARGMAX(OC)
    w_c_flip = ((2 * w_raw - 255 - 1) // 2)[:, :, ::-1, ::-1]
    y_drc = np.zeros((1, 2, 2, OC), dtype=np.uint16)
    for oy in range(2):
        for ox in range(2):
            for o in range(OC):
                acc_sym = 0
                for dy in range(3):
                    for dx in range(3):
                        iy = oy * 2 + dy - 1
                        ix = ox * 2 + dx - 1
                        for c in range(C):
                            xv = int(x_u8[0, iy, ix, c]) if (0 <= iy < H and 0 <= ix < W) else 0
                            acc_sym += (2 * xv - 255) * (2 * int(w_c_flip[o, c, dy, dx]))
                acc_half = int(acc_sym / 2)
                y_fp = np.float32(np.float32(acc_half) * scale[o] + bias[o])
                y_u16 = int(np.clip(np.rint(y_fp), 0.0, 65535.0))
                y_drc[0, oy, ox, o] = _eval_drc(y_u16)
    # ARGMAX along OC (4 spatial pixels -> 4 float32 indices, scale=3.5 ignored)
    y_ref = np.argmax(y_drc.reshape(4, OC), axis=1).astype("<f4")

    in_sz = H * W * C
    tile_in_sz = 2 * W * C
    tile_out_sz = 1 * 2 * OC * 2
    drc_tot_sz = 2 * tile_out_sz
    out_sz = 4 * 4
    param_base = 0x1000
    param_end = param_base + len(wbt)

    def _detail(addr: int, subsize: int) -> bytes:
        return _pb_packed_i32(8, [addr]) + _pb_varint(3, subsize)

    drc_pb = (
        _pb_varint(1, 0)
        + _pb_varint(2, 0)
        + _pb_varint(3, 16)
        + _pb_packed_i32(4, drc_lut)
        + _pb_packed_f64(5, drc_steps)
        + _pb_packed_i32(6, drc_starts)
    )

    def _conv_tile(in_addr: int, out_addr: int, pt: int, cont: int) -> bytes:
        cin = (
            _pb_bytes(1, _detail(in_addr, tile_in_sz))
            + _pb_varint(2, 2)
            + _pb_varint(3, if_bit)
            + _pb_varint(4, C)
            + _pb_varint(5, W)
        )
        return (
            _pb_bytes(1, cin)
            + _pb_bytes(3, _detail(out_addr, tile_out_sz))
            + _pb_varint(4, 1)
            + _pb_varint(5, 1)
            + _pb_varint(6, 1)
            + _pb_varint(7, 1)
            + (_pb_varint(8, 1) if pt else b"")
            + _pb_varint(10, 1)  # padding_left
            + (_pb_varint(12, 1) if cont else b"")
            + _pb_varint(13, 2)  # l_stride = 2
            + _pb_varint(14, 2)  # p_stride = 2
            + _pb_varint(15, w_bit)
            + _pb_varint(16, 1)
            + _pb_varint(17, 23)  # pm=23 (16-bit + DRC)
            + _pb_varint(19, 16)
            + _pb_varint(20, OC)
            + _pb_varint(21, 1)
            + _pb_varint(22, 2)
            + _pb_varint(28, 1)
            + _pb_bytes(33, drc_pb)
            + _pb_packed_i32(34, [0])
        )

    # FMA Stats ARGMAX on Ch3 (u16 from OCM 0x20000) -> FMA0_l(0)=Stats(4), f32 output -> OCM 0x30000
    in_empty = _pb_varint(2, -1) + _pb_varint(3, 0)
    in_ch3 = _pb_bytes(1, _detail(0x20000, drc_tot_sz)) + _pb_varint(2, -1) + _pb_varint(3, 3)
    cb_out = _pb_varint(1, 0) + _pb_varint(2, 4)
    stats_pb = (
        _pb_varint(4, 0)  # input=INPUT4(Ch3)
        + _pb_varint(5, 2)  # method=ARGMAX
        + _pb_varint(6, 0)
        + _pb_packed_i32(7, [OC, 1])
        + _pb_varint(8, 4)  # times=4
        + _pb_f32(10, 3.5)  # scale=3.5 (must be ignored for ARGMAX)
    )
    res_pb = _pb_varint(1, 5) + _pb_varint(3, 4)  # FLOAT32, 4 elements
    fma_pb = (
        _pb_bytes(1, in_empty)
        + _pb_bytes(1, in_empty)
        + _pb_bytes(1, in_empty)
        + _pb_bytes(1, in_ch3)
        + _pb_bytes(2, cb_out)
        + _pb_bytes(4, stats_pb)
        + _pb_bytes(5, res_pb)
    )
    mv_argmax = (
        _pb_bytes(2, _pb_bytes(1, _pb_bytes(15, fma_pb)))
        + _pb_bytes(3, _detail(0x30000, out_sz))
    )

    ld_param = _pb_bytes(1, _detail(param_base, len(wbt))) + _pb_bytes(4, _detail(0x0, len(wbt))) + _pb_varint(5, 1)
    fetch_cmd = (
        _pb_bytes(1, _detail(0x0, len(wbt)))
        + _pb_varint(2, C) + _pb_varint(3, OC) + _pb_varint(4, w_bit) + _pb_varint(5, if_bit) + _pb_varint(6, 23)
    )
    ld_in = _pb_bytes(1, _detail(0, in_sz)) + _pb_bytes(4, _detail(0x10000, in_sz))
    st_out = _pb_bytes(1, _detail(0x30000, out_sz)) + _pb_bytes(4, _detail(in_sz, out_sz))

    cmds_pb = (
        _pb_bytes(1, _pb_bytes(4, ld_param))
        + _pb_bytes(1, _pb_bytes(11, fetch_cmd))
        + _pb_bytes(1, _pb_bytes(4, ld_in))
        + _pb_bytes(1, _pb_bytes(12, _conv_tile(0x10000, 0x20000, pt=1, cont=0)))
        + _pb_bytes(1, _pb_bytes(12, _conv_tile(0x10000 + tile_in_sz, 0x20000 + tile_out_sz, pt=0, cont=1)))
        + _pb_bytes(1, _pb_bytes(6, mv_argmax))
        + _pb_bytes(1, _pb_bytes(5, st_out))
    )
    base_addrs_pb = (
        _pb_bytes(1, _pb_str(1, "data") + _pb_varint(2, 0) + _pb_varint(3, in_sz))
        + _pb_bytes(2, _pb_str(1, "op_out") + _pb_varint(2, in_sz) + _pb_varint(3, in_sz + out_sz))
        + _pb_bytes(4, _pb_str(1, "wbt0") + _pb_varint(2, param_base) + _pb_varint(3, param_end))
    )
    pm_zlib = zlib.compress(_pb_bytes(1, cmds_pb) + _pb_bytes(2, base_addrs_pb) + _pb_varint(9, 1))
    extra_info = _build_flatbuffer_extra_info([
        ("data", 1, 0, [1, H, W, C], 8),
        ("op_out", 2, 0, [4], 32),
    ])
    dot_neu = _build_flatbuffer_dot_neu(wbt, extra_info, pm_zlib)
    topo_pb = (
        _pb_bytes(3, _pb_str(1, "part_0") + _pb_str(2, "data"))
        + _pb_bytes(4, _pb_str(1, "part_0") + _pb_str(2, "op_out"))
        + _pb_str(5, "output")
        + _pb_str(7, "input")
    )

    tmp = Path(tempfile.mkdtemp(prefix="axjoint_drc_test_"))
    try:
        jp = tmp / "drc_cont_argmax.joint"
        with tarfile.open(jp, "w:gz") as tf:
            for nm, blob in (("topo.bin", topo_pb), ("part_0.neu", dot_neu)):
                ti = tarfile.TarInfo(nm)
                ti.size = len(blob)
                tf.addfile(ti, io.BytesIO(blob))

        axir_p = tmp / "drc_cont_argmax.axir"
        compile_joint_to_axir(jp, axir_p)
        with AxirSession(axir_p, backend="cpu") as scpu:
            y_c1 = scpu.run({"input": x_u8}, num_threads=1)["output"]
            y_c4 = scpu.run({"input": x_u8}, num_threads=4)["output"]
            assert y_c1.tobytes() == y_ref.tobytes(), f"CPU(1T) mismatch: {y_c1} vs {y_ref}"
            assert y_c4.tobytes() == y_ref.tobytes(), f"CPU(4T) mismatch: {y_c4} vs {y_ref}"
        if metal_available():
            with AxirSession(axir_p, backend="metal") as smtl:
                y_mt = smtl.run({"input": x_u8})["output"]
                assert y_mt.tobytes() == y_ref.tobytes(), f"Metal 4 mismatch: {y_mt} vs {y_ref}"
        try:
            import torch  # noqa: F401
            from axjoint.ref_runner import AX620ANativeSession
            ref_b = AX620ANativeSession(jp).run_raw({"data": x_u8.tobytes()})["op_out"]
            assert ref_b == y_ref.tobytes(), "ref_runner mismatch on ConvDrc+continue+ARGMAX"
        except ImportError:
            pass
        try:
            import onnx
            import onnxruntime as ort
            from axjoint.ir_compiler import export_joint_to_onnx_merged
            from axjoint.onnx_clean_fp32 import export_joint_to_onnx_clean_fp32
            from axjoint.onnx_nchw_opt import optimize_onnx_model

            ex_p = tmp / "drc_exact.onnx"
            m, _ = export_joint_to_onnx_merged(jp, ex_p)
            m_opt, _ = optimize_onnx_model(m)
            onnx.save(m_opt, str(ex_p))
            y_ort = ort.InferenceSession(str(ex_p), providers=["CPUExecutionProvider"]).run(None, {"input": x_u8})[0]
            assert np.ascontiguousarray(y_ort).tobytes() == y_ref.tobytes(), "ONNX(opt) mismatch on ConvDrc+continue+ARGMAX"

            fp_p = tmp / "drc_fp32.onnx"
            export_joint_to_onnx_clean_fp32(jp, fp_p)
            y_fp = ort.InferenceSession(str(fp_p), providers=["CPUExecutionProvider"]).run(None, {"input": x_u8})[0]
            assert y_fp.shape == y_ref.shape
        except ImportError:
            pass
        print("  [PASS] synthetic ConvDrc + stride-2 continue_mode + ARGMAX 0 B diff")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_bilinear_resize_pipeline() -> None:
    """Synthetic end-to-end test for MV(pack -> bilinear_resize -> unpack)
    including sub-pixel offsets, context ranges, and signed bit toggling."""
    in_h, in_w, ch = 4, 6, 4
    out_h, out_w = 7, 11
    tot_ilc, tot_olc = 8, 15
    olc0 = 3
    h_off = 0x12345678
    w_off = 0x00800001
    rng = np.random.default_rng(77)
    x_u8 = rng.integers(0, 256, size=(1, in_h, in_w, ch), dtype=np.uint8)

    # Exact reference: Pack(mode=0 -> v << 8) -> BilinearResize(signed in/out) -> Unpack(mode=0 -> v >> 8)
    x_u16 = (x_u8[0].astype(np.uint16) << 8)
    step_h = ((tot_ilc - 1) << 32) // (tot_olc - 1)
    step_w = ((in_w - 1) << 32) // (out_w - 1)
    start_h = (h_off + step_h * olc0) & 0xFFFFFFFF
    start_w = w_off & 0xFFFFFFFF

    y_u16 = np.zeros((out_h, out_w, ch), dtype=np.uint16)
    x_u = (x_u16 ^ 0x8000).astype(np.uint64)
    for oy in range(out_h):
        py = start_h + oy * step_h
        y0 = min(py >> 32, in_h - 1)
        y1 = min(y0 + 1, in_h - 1)
        wy1 = ((py & 0xFFFFFFFF) + 0x8000) >> 16
        wy0 = 0x10000 - wy1
        for ox in range(out_w):
            px = start_w + ox * step_w
            x0 = min(px >> 32, in_w - 1)
            x1 = min(x0 + 1, in_w - 1)
            wx1 = ((px & 0xFFFFFFFF) + 0x8000) >> 16
            wx0 = 0x10000 - wx1
            v0 = wy0 * x_u[y0, x0] + wy1 * x_u[y1, x0]
            v1 = wy0 * x_u[y0, x1] + wy1 * x_u[y1, x1]
            val = ((wx0 * v0 + wx1 * v1 + 0x80000000) >> 32) & 0xFFFF
            y_u16[oy, ox] = (val ^ 0x8000).astype(np.uint16)
    y_ref = (y_u16 >> 8).astype(np.uint8).reshape(1, out_h, out_w, ch)

    in_sz = in_h * in_w * ch
    out_sz = out_h * out_w * ch

    def _detail(addr: int, subsize: int) -> bytes:
        return _pb_packed_i32(8, [addr]) + _pb_varint(3, subsize)

    pack_pb = _pb_varint(1, 0) + _pb_varint(2, 8)
    br_pb = (
        _pb_varint(1, ch)
        + _pb_varint(2, 16)
        + _pb_varint(5, 1)  # resize_in_signed
        + _pb_varint(6, 1)  # resize_out_signed
        + _pb_varint(7, in_w)
        + _pb_varint(8, in_h)
        + _pb_varint(9, out_w)
        + _pb_varint(10, out_h)
        + _pb_packed_i32(12, [olc0, olc0 + out_h])
        + _pb_varint(13, tot_ilc)
        + _pb_varint(14, tot_olc)
        + _pb_varint(16, 0)  # align_centers=False
        + _pb_varint(17, w_off)
        + _pb_varint(18, h_off)
    )
    unpack_pb = _pb_varint(1, 0) + _pb_varint(2, 8)
    dma_stream = (
        _pb_bytes(1, _pb_bytes(7, pack_pb))
        + _pb_bytes(1, _pb_bytes(12, br_pb))
        + _pb_bytes(1, _pb_bytes(9, unpack_pb))
    )
    mv_br = (
        _pb_bytes(1, _detail(0x10000, in_sz))
        + _pb_bytes(2, dma_stream)
        + _pb_bytes(3, _detail(0x20000, out_sz))
    )
    ld_in = _pb_bytes(1, _detail(0, in_sz)) + _pb_bytes(4, _detail(0x10000, in_sz))
    st_out = _pb_bytes(1, _detail(0x20000, out_sz)) + _pb_bytes(4, _detail(in_sz, out_sz))

    cmds_pb = (
        _pb_bytes(1, _pb_bytes(4, ld_in))
        + _pb_bytes(1, _pb_bytes(6, mv_br))
        + _pb_bytes(1, _pb_bytes(5, st_out))
    )
    base_addrs_pb = (
        _pb_bytes(1, _pb_str(1, "data") + _pb_varint(2, 0) + _pb_varint(3, in_sz))
        + _pb_bytes(2, _pb_str(1, "op_out") + _pb_varint(2, in_sz) + _pb_varint(3, in_sz + out_sz))
    )
    pm_zlib = zlib.compress(_pb_bytes(1, cmds_pb) + _pb_bytes(2, base_addrs_pb) + _pb_varint(9, 1))
    extra_info = _build_flatbuffer_extra_info([
        ("data", 1, 0, [1, in_h, in_w, ch], 8),
        ("op_out", 2, 0, [1, out_h, out_w, ch], 8),
    ])
    dot_neu = _build_flatbuffer_dot_neu(b"\x00" * 64, extra_info, pm_zlib)
    topo_pb = (
        _pb_bytes(3, _pb_str(1, "part_0") + _pb_str(2, "data"))
        + _pb_bytes(4, _pb_str(1, "part_0") + _pb_str(2, "op_out"))
        + _pb_str(5, "output")
        + _pb_str(7, "input")
    )

    tmp = Path(tempfile.mkdtemp(prefix="axjoint_br_test_"))
    try:
        jp = tmp / "bilinear_resize.joint"
        with tarfile.open(jp, "w:gz") as tf:
            for nm, blob in (("topo.bin", topo_pb), ("part_0.neu", dot_neu)):
                ti = tarfile.TarInfo(nm)
                ti.size = len(blob)
                tf.addfile(ti, io.BytesIO(blob))

        axir_p = tmp / "bilinear_resize.axir"
        compile_joint_to_axir(jp, axir_p)
        with AxirSession(axir_p, backend="cpu") as scpu:
            y_c1 = scpu.run({"input": x_u8}, num_threads=1)["output"]
            y_c4 = scpu.run({"input": x_u8}, num_threads=4)["output"]
            assert y_c1.tobytes() == y_ref.tobytes(), "BilinearResize CPU(1T) mismatch"
            assert y_c4.tobytes() == y_ref.tobytes(), "BilinearResize CPU(4T) mismatch"
        if metal_available():
            with AxirSession(axir_p, backend="metal") as smtl:
                y_mt = smtl.run({"input": x_u8})["output"]
                assert y_mt.tobytes() == y_ref.tobytes(), "BilinearResize Metal 4 mismatch"
        try:
            import torch  # noqa: F401
            from axjoint.ref_runner import AX620ANativeSession
            ref_b = AX620ANativeSession(jp).run_raw({"data": x_u8.tobytes()})["op_out"]
            assert ref_b == y_ref.tobytes(), "BilinearResize ref_runner mismatch"
        except ImportError:
            pass
        try:
            import onnx
            import onnxruntime as ort
            from axjoint.ir_compiler import export_joint_to_onnx_merged
            from axjoint.onnx_clean_fp32 import export_joint_to_onnx_clean_fp32
            from axjoint.onnx_nchw_opt import optimize_onnx_model

            ex_p = tmp / "br_exact.onnx"
            m, _ = export_joint_to_onnx_merged(jp, ex_p)
            m_opt, _ = optimize_onnx_model(m)
            onnx.save(m_opt, str(ex_p))
            y_ort = ort.InferenceSession(str(ex_p), providers=["CPUExecutionProvider"]).run(None, {"input": x_u8})[0]
            assert np.ascontiguousarray(y_ort).tobytes() == y_ref.tobytes(), "BilinearResize ONNX(opt) mismatch"

            fp_p = tmp / "br_fp32.onnx"
            export_joint_to_onnx_clean_fp32(jp, fp_p)
            y_fp = ort.InferenceSession(str(fp_p), providers=["CPUExecutionProvider"]).run(None, {"input": x_u8})[0]
            assert y_fp.shape == y_ref.shape and np.all(np.isfinite(y_fp))
        except ImportError:
            pass
        print("  [PASS] synthetic bilinear_resize (sub-pixel + signed + ONNX) 0 B diff")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    print("axjoint-emu self-contained Python test suite")
    test_wire_pb()
    test_wbt_pack_unpack()
    test_bgr_pack_unpack()
    test_synthetic_end_to_end()
    test_conv_drc_stride2_continue_and_argmax()
    test_bilinear_resize_pipeline()
    print("ALL PYTHON SELF-CONTAINED TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

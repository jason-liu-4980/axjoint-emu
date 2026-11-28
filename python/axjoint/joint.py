# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Parser for AXERA Gen-1 Pulsar (`.joint` / `.neu`) archives.

Parses `.joint` tarballs (gzip or uncompressed) containing `part_0.neu`,
`topo.bin`, and optional `performance.json`, reads `DotNeu` FlatBuffer tables
(weight/bias/table banks, embedded `AX630ATensorMeta` I/O descriptors, and the
zlib-compressed command stream), and unpacks WBT 2-bit-slice weights and
interleaved `(bias, scale)` parameters using only the Python standard library
and NumPy.
"""

from __future__ import annotations

import json
import struct
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .wire_pb import (
    PulsarModel,
    VNPU_TYPE_NAMES,
    decode_packed_varints,
    parse_pulsar_model,
    parse_raw_pb,
)

# Minimal FlatBuffer reader helpers

def _u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _i32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<i", buf, off)[0]


def _u16(buf: bytes, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _i8(buf: bytes, off: int) -> int:
    return struct.unpack_from("<b", buf, off)[0]


def _fb_field(buf: bytes, tbl: int, fi: int) -> Optional[int]:
    vtab = tbl - _i32(buf, tbl)
    vlen = _u16(buf, vtab)
    if 4 + 2 * fi >= vlen:
        return None
    foff = _u16(buf, vtab + 4 + 2 * fi)
    return None if foff == 0 else tbl + foff


def _fb_bytes_vec(buf: bytes, tbl: int, fi: int) -> bytes:
    f = _fb_field(buf, tbl, fi)
    if f is None:
        return b""
    vp = f + _u32(buf, f)
    vl = _u32(buf, vp)
    return buf[vp + 4 : vp + 4 + vl]


def _fb_string(buf: bytes, tbl: int, fi: int) -> str:
    return _fb_bytes_vec(buf, tbl, fi).decode("utf-8", errors="replace")


def _fb_i32_vec(buf: bytes, tbl: int, fi: int) -> List[int]:
    f = _fb_field(buf, tbl, fi)
    if f is None:
        return []
    vp = f + _u32(buf, f)
    vl = _u32(buf, vp)
    return list(struct.unpack_from(f"<{vl}i", buf, vp + 4))


_IO_TYPE_NAMES = {
    0: "UNKNOWN",
    1: "INPUT",
    2: "OUTPUT",
}

_DATA_FORMAT_NAMES = {
    0: "NORMAL",
    5: "BGR",
    6: "RGB",
    7: "YUV420NV12",
    8: "YUV420NV21",
}


# Public dataclasses

@dataclass
class LayerMeta:
    """One tensor entry decoded from ``DotNeu.ExtraInfo`` (embedded FlatBuffer)."""

    name: str
    ori_name: str
    io_type: str
    data_format: str
    shape: List[int]
    bit: int
    batch_idx: int = 0


@dataclass
class TensorSpec:
    """Graph-level input or output tensor descriptor."""

    idx: int
    logical_name: str
    neu_op: str
    neu_shape: List[int]
    joint_shape: List[int]
    dtype: str
    bit: int
    data_format: str
    layout: str = "NHWC"


@dataclass
class ModelMeta:
    """Self-contained model metadata parsed directly from a `.joint` archive."""

    name: str
    joint_path: Path
    vnpu: str
    dynamic_batch: int
    inputs: List[TensorSpec]
    outputs: List[TensorSpec]
    parts: List[str] = field(default_factory=list)
    mcode_count: int = 0
    eu_count: int = 0

    def input_by_logical(self, name: str) -> TensorSpec:
        for t in self.inputs:
            if t.logical_name == name:
                return t
        raise KeyError(
            f"{self.name}: unknown input {name!r}; available={[t.logical_name for t in self.inputs]}"
        )

    def output_by_logical(self, name: str) -> TensorSpec:
        for t in self.outputs:
            if t.logical_name == name:
                return t
        raise KeyError(
            f"{self.name}: unknown output {name!r}; available={[t.logical_name for t in self.outputs]}"
        )


@dataclass
class JointNeuData:
    """Full parsed contents of a Pulsar v1 `.joint` (or standalone `.neu`) model."""

    joint_path: Path
    pulsar_model: PulsarModel
    wbt_blobs: List[bytes]
    wbt_names: List[str]
    ddr_size: int
    ocm_size: int
    input_addrs: Dict[str, Tuple[int, int]]
    output_addrs: Dict[str, Tuple[int, int]]
    param_addrs: List[Tuple[int, int]]
    layer_metas: List[LayerMeta] = field(default_factory=list)
    meta: Optional[ModelMeta] = None
    mcode_count: int = 0
    eu_count: int = 0
    parts: List[str] = field(default_factory=list)
    perf_json: Optional[Dict[str, Any]] = None


# DotNeu ExtraInfo (AX630ATensorMeta) & topo.bin parsing

def parse_extra_info_layers(extra_info: bytes) -> List[LayerMeta]:
    """Parse ``DotNeu.ExtraInfo`` embedded FlatBuffer into ``LayerMeta`` entries."""
    if not extra_info or len(extra_info) < 8:
        return []
    root = _u32(extra_info, 0)
    f0 = _fb_field(extra_info, root, 0)
    if f0 is None:
        return []
    vp = f0 + _u32(extra_info, f0)
    count = _u32(extra_info, vp)
    layers: List[LayerMeta] = []
    for i in range(count):
        ep = vp + 4 + 4 * i
        lm = ep + _u32(extra_info, ep)
        name = _fb_string(extra_info, lm, 0)
        f1 = _fb_field(extra_info, lm, 1)
        io_code = _i8(extra_info, f1) if f1 is not None else 0
        f2 = _fb_field(extra_info, lm, 2)
        fmt_code = _i8(extra_info, f2) if f2 is not None else 0
        shape = _fb_i32_vec(extra_info, lm, 3)
        f4 = _fb_field(extra_info, lm, 4)
        bit = int(extra_info[f4]) if f4 is not None else 8
        ori_name = _fb_string(extra_info, lm, 9) if _fb_field(extra_info, lm, 9) is not None else name
        f10 = _fb_field(extra_info, lm, 10)
        batch_idx = _i32(extra_info, f10) if f10 is not None else 0
        layers.append(
            LayerMeta(
                name=name,
                ori_name=ori_name or name,
                io_type=_IO_TYPE_NAMES.get(io_code, f"IO_{io_code}"),
                data_format=_DATA_FORMAT_NAMES.get(fmt_code, f"FMT_{fmt_code}"),
                shape=shape,
                bit=bit,
                batch_idx=batch_idx,
            )
        )
    return layers


def _infer_dtype(bit: int, is_input: bool) -> str:
    if bit == 8:
        return "uint8"
    if bit == 16:
        return "uint16"
    if bit == 32:
        return "float32"
    return "uint8" if is_input else "float32"


def _infer_joint_shape(
    neu_shape: List[int],
    explicit_shape: List[int],
    data_format: str,
    dynamic_batch: int,
    nbytes: Optional[int],
    bit: int,
) -> List[int]:
    if explicit_shape:
        shape = list(explicit_shape)
        if dynamic_batch > 1 and shape and shape[0] == dynamic_batch:
            shape[0] = -1
        return shape
    shape = list(neu_shape)
    if data_format in ("YUV420NV12", "YUV420NV21", "YUV420SP") and len(shape) == 4:
        # NV12/NV21 carries Y (H*W) + interleaved UV (H/2*W) => 1.5 * H
        if shape[1] > 0 and (shape[1] * 3) % 2 == 0:
            nv12_h = (shape[1] * 3) // 2
            if nbytes is None or (shape[0] * nv12_h * shape[2] * max(1, shape[3]) * (bit // 8) == nbytes):
                shape[1] = nv12_h
    if dynamic_batch > 1 and shape and shape[0] == 1:
        shape[0] = -1
    return shape


def _build_model_meta(
    joint_path: Path,
    topo_bytes: Optional[bytes],
    layer_metas: List[LayerMeta],
    pm: PulsarModel,
    input_addrs: Dict[str, Tuple[int, int]],
    output_addrs: Dict[str, Tuple[int, int]],
    parts: List[str],
    mcode_count: int,
    eu_count: int,
) -> ModelMeta:
    neu_by_name = {lm.name: lm for lm in layer_metas}
    neu_by_ori: Dict[str, List[LayerMeta]] = {}
    for lm in layer_metas:
        neu_by_ori.setdefault(lm.ori_name, []).append(lm)

    vnpu = VNPU_TYPE_NAMES.get(int(pm.ax620_virtual_npu_type), "AX620_VNPU_DISABLE")

    in_specs: List[TensorSpec] = []
    out_specs: List[TensorSpec] = []
    max_dyn_batch = 0

    if topo_bytes:
        topo = parse_raw_pb(topo_bytes)
        in_refs = [parse_raw_pb(v) for k, t, v in topo if k == 3 and t == "bytes"]
        out_refs = [parse_raw_pb(v) for k, t, v in topo if k == 4 and t == "bytes"]
        out_names = [v.decode("utf-8", errors="replace") for k, t, v in topo if k == 5 and t == "bytes"]
        in_names = [v.decode("utf-8", errors="replace") for k, t, v in topo if k == 7 and t == "bytes"]

        # Detect dynamic batching: a single topo input maps to multiple `<op>_batchN` NEU tensors
        for ref in in_refs:
            op = next((v.decode("utf-8", errors="replace") for k, t, v in ref if k == 2 and t == "bytes"), "")
            if op not in input_addrs and f"{op}_batch0" in input_addrs:
                n_b = 0
                while f"{op}_batch{n_b}" in input_addrs:
                    n_b += 1
                max_dyn_batch = max(max_dyn_batch, n_b)

        for idx, (ref, lname) in enumerate(zip(in_refs, in_names)):
            op = next((v.decode("utf-8", errors="replace") for k, t, v in ref if k == 2 and t == "bytes"), lname)
            exp_shape_raw = next((v for k, t, v in ref if k == 8 and t == "bytes"), b"")
            exp_shape = decode_packed_varints(exp_shape_raw) if exp_shape_raw else []
            lm = neu_by_name.get(op) or (neu_by_ori.get(op, [None])[0]) or neu_by_name.get(f"{op}_batch0")
            bit = lm.bit if lm is not None else 8
            data_format = lm.data_format if lm is not None else "NORMAL"
            neu_shape = list(lm.shape) if lm is not None else []
            addr_key = op if op in input_addrs else (f"{op}_batch0" if f"{op}_batch0" in input_addrs else None)
            nbytes = (input_addrs[addr_key][1] - input_addrs[addr_key][0]) if addr_key else None
            dyn_b = max_dyn_batch if (op not in input_addrs and f"{op}_batch0" in input_addrs) else 0
            joint_shape = _infer_joint_shape(neu_shape, exp_shape, data_format, dyn_b, nbytes, bit)
            in_specs.append(
                TensorSpec(
                    idx=idx,
                    logical_name=lname,
                    neu_op=op,
                    neu_shape=neu_shape,
                    joint_shape=joint_shape,
                    dtype=_infer_dtype(bit, is_input=True),
                    bit=bit,
                    data_format=data_format,
                    layout="NHWC",
                )
            )

        for idx, (ref, lname) in enumerate(zip(out_refs, out_names)):
            op = next((v.decode("utf-8", errors="replace") for k, t, v in ref if k == 2 and t == "bytes"), lname)
            exp_shape_raw = next((v for k, t, v in ref if k == 8 and t == "bytes"), b"")
            exp_shape = decode_packed_varints(exp_shape_raw) if exp_shape_raw else []
            lm = neu_by_name.get(op) or (neu_by_ori.get(op, [None])[0]) or neu_by_name.get(f"{op}_batch0")
            bit = lm.bit if lm is not None else 32
            data_format = lm.data_format if lm is not None else "NORMAL"
            neu_shape = list(lm.shape) if lm is not None else []
            addr_key = op if op in output_addrs else (f"{op}_batch0" if f"{op}_batch0" in output_addrs else None)
            nbytes = (output_addrs[addr_key][1] - output_addrs[addr_key][0]) if addr_key else None
            dyn_b = max_dyn_batch if (op not in output_addrs and f"{op}_batch0" in output_addrs) else 0
            joint_shape = _infer_joint_shape(neu_shape, exp_shape, data_format, dyn_b, nbytes, bit)
            out_specs.append(
                TensorSpec(
                    idx=idx,
                    logical_name=lname,
                    neu_op=op,
                    neu_shape=neu_shape,
                    joint_shape=joint_shape,
                    dtype=_infer_dtype(bit, is_input=False),
                    bit=bit,
                    data_format=data_format,
                    layout="NHWC",
                )
            )
    else:
        # Standalone `.neu` fallback: derive I/O specs directly from ExtraInfo / base_addrs
        in_layers = [lm for lm in layer_metas if lm.io_type == "INPUT"]
        out_layers = [lm for lm in layer_metas if lm.io_type == "OUTPUT"]
        for idx, lm in enumerate(in_layers):
            nbytes = (input_addrs[lm.name][1] - input_addrs[lm.name][0]) if lm.name in input_addrs else None
            in_specs.append(
                TensorSpec(
                    idx=idx,
                    logical_name=lm.ori_name or lm.name,
                    neu_op=lm.name,
                    neu_shape=list(lm.shape),
                    joint_shape=_infer_joint_shape(lm.shape, [], lm.data_format, 0, nbytes, lm.bit),
                    dtype=_infer_dtype(lm.bit, is_input=True),
                    bit=lm.bit,
                    data_format=lm.data_format,
                )
            )
        for idx, lm in enumerate(out_layers):
            nbytes = (output_addrs[lm.name][1] - output_addrs[lm.name][0]) if lm.name in output_addrs else None
            out_specs.append(
                TensorSpec(
                    idx=idx,
                    logical_name=lm.ori_name or lm.name,
                    neu_op=lm.name,
                    neu_shape=list(lm.shape),
                    joint_shape=_infer_joint_shape(lm.shape, [], lm.data_format, 0, nbytes, lm.bit),
                    dtype=_infer_dtype(lm.bit, is_input=False),
                    bit=lm.bit,
                    data_format=lm.data_format,
                )
            )

    return ModelMeta(
        name=joint_path.stem,
        joint_path=joint_path,
        vnpu=vnpu,
        dynamic_batch=max_dyn_batch,
        inputs=in_specs,
        outputs=out_specs,
        parts=parts,
        mcode_count=mcode_count,
        eu_count=eu_count,
    )


def parse_neu_bytes(
    neu: bytes,
    source_path: Path,
    topo_bytes: Optional[bytes] = None,
    parts: Optional[List[str]] = None,
    perf_json: Optional[Dict[str, Any]] = None,
) -> JointNeuData:
    """Parse raw `DotNeu` FlatBuffer bytes into ``JointNeuData``."""
    root = _u32(neu, 0)

    # Field 6 (optional): MicroCode table (field 0 = EuInfo vec, field 1 = Mcodes vec)
    mcode_count = 0
    eu_count = 0
    f6 = _fb_field(neu, root, 6)
    if f6 is not None:
        mc_tbl = f6 + _u32(neu, f6)
        f_eu = _fb_field(neu, mc_tbl, 0)
        if f_eu is not None:
            eu_count = _u32(neu, f_eu + _u32(neu, f_eu))
        f_mc = _fb_field(neu, mc_tbl, 1)
        if f_mc is not None:
            mcode_count = _u32(neu, f_mc + _u32(neu, f_mc))

    # Field 4: vector of ModelParam tables (field[0]=wbt bytes, field[1]=optional name)
    wbt_blobs: List[bytes] = []
    wbt_names: List[str] = []
    f4 = _fb_field(neu, root, 4)
    if f4 is not None:
        p4 = f4 + _u32(neu, f4)
        n4 = _u32(neu, p4)
        for i in range(n4):
            ep = p4 + 4 + 4 * i
            tp = ep + _u32(neu, ep)
            wbt_blobs.append(_fb_bytes_vec(neu, tp, 0))
            name = _fb_string(neu, tp, 1) if _fb_field(neu, tp, 1) is not None else f"wbt{i}"
            wbt_names.append(name)

    # Field 7: ExtraInfo embedded FlatBuffer (AX630ATensorMeta)
    extra_info = _fb_bytes_vec(neu, root, 7)
    layer_metas = parse_extra_info_layers(extra_info)

    # Field 8: zlib-compressed PulsarModel protobuf command stream
    pm_zlib = _fb_bytes_vec(neu, root, 8)
    if not pm_zlib:
        raise ValueError(f"{source_path}: missing PulsarModelZlib payload in DotNeu container")
    pm_bytes = zlib.decompress(pm_zlib)
    pm = parse_pulsar_model(pm_bytes)

    # If DotNeu.ExtraInfo was absent, fall back to PulsarModel.io_meta
    if not layer_metas and pm.io_meta:
        layer_metas = parse_extra_info_layers(pm.io_meta)

    input_addrs = {ba.name: (int(ba.start_addr), int(ba.end_addr)) for ba in pm.base_addrs.inputs}
    output_addrs = {ba.name: (int(ba.start_addr), int(ba.end_addr)) for ba in pm.base_addrs.outputs}
    param_addrs = [(int(ba.start_addr), int(ba.end_addr)) for ba in pm.base_addrs.params]

    max_ddr = 0
    for grp in (pm.base_addrs.inputs, pm.base_addrs.outputs, pm.base_addrs.swaps, pm.base_addrs.params):
        for ba in grp:
            if ba.end_addr > max_ddr:
                max_ddr = int(ba.end_addr)

    # Compute conservative OCM upper bound (standard AX620A models fit within 8 MB)
    max_ocm = 0x800000
    for c in pm.cmds.cmds:
        w = c.WhichOneof("cmd")
        if w == "ld":
            for a in (c.ld.to_ocm.addr or c.ld.to_ocm.__deprecated__addr):
                end = int(a) + int(c.ld.to_ocm.subsize) * max(1, sum(c.ld.to_ocm.times) or 1) + 0x20000
                if end > max_ocm:
                    max_ocm = end
        elif w == "conv":
            for a in (c.conv.output_ocm.addr or c.conv.output_ocm.__deprecated__addr):
                end = int(a) + int(c.conv.output_ocm.subsize) * max(1, sum(c.conv.output_ocm.times) or 1) + 0x20000
                if end > max_ocm:
                    max_ocm = end

    meta = _build_model_meta(
        joint_path=source_path,
        topo_bytes=topo_bytes,
        layer_metas=layer_metas,
        pm=pm,
        input_addrs=input_addrs,
        output_addrs=output_addrs,
        parts=parts or ["part_0.neu"],
        mcode_count=mcode_count,
        eu_count=eu_count,
    )

    return JointNeuData(
        joint_path=source_path,
        pulsar_model=pm,
        wbt_blobs=wbt_blobs,
        wbt_names=wbt_names,
        ddr_size=max_ddr + 4096,
        ocm_size=max_ocm,
        input_addrs=input_addrs,
        output_addrs=output_addrs,
        param_addrs=param_addrs,
        layer_metas=layer_metas,
        meta=meta,
        mcode_count=mcode_count,
        eu_count=eu_count,
        parts=parts or ["part_0.neu"],
        perf_json=perf_json,
    )


def parse_joint_neu(joint_path: str | Path, part_name: str = "part_0.neu") -> JointNeuData:
    """Parse a Pulsar v1 `.joint` archive (or standalone `.neu` file) with zero external files."""
    jp = Path(joint_path)
    if jp.suffix == ".neu":
        return parse_neu_bytes(jp.read_bytes(), jp, parts=[jp.name])

    with tarfile.open(jp) as tf:
        names = tf.getnames()
        neu_parts = sorted(n for n in names if n.endswith(".neu") and not n.endswith(".slim_neu"))
        if part_name not in names:
            if not neu_parts:
                raise ValueError(f"{jp}: archive contains no full `.neu` part (members={names})")
            part_name = neu_parts[0]
        neu = tf.extractfile(part_name).read()
        topo_bytes = tf.extractfile("topo.bin").read() if "topo.bin" in names else None
        perf_json: Optional[Dict[str, Any]] = None
        if "performance.json" in names:
            try:
                perf_json = json.loads(tf.extractfile("performance.json").read().decode("utf-8"))
            except Exception:
                perf_json = None

    return parse_neu_bytes(
        neu=neu,
        source_path=jp,
        topo_bytes=topo_bytes,
        parts=neu_parts or [part_name],
        perf_json=perf_json,
    )


# Vectorized WBT weight & aux (bias, scale) unpacking

def unpack_wbt_weights(
    raw_bytes: bytes | bytearray | memoryview,
    ic: int,
    oc: int,
    w_bit: int,
    if_bit: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized AX620A WBT 2-bit-slice weight and `(bias, scale)` unpacker.

    Hardware block dimensions:
      - ``oc_blk = 64 // w_bit`` (64-bit output-channel packing unit)
      - ``ic_blk = 128 // if_bit`` (128-bit input-channel packing unit)

    Returns:
        w_raw: int32 array of shape ``(oc, ic, 3, 3)`` with unsigned values in ``[0, 2^w_bit - 1]``
        bias:  float32 array of shape ``(oc,)``
        scale: float32 array of shape ``(oc,)``
    """
    oc_blk = 64 // w_bit
    ic_blk = 128 // if_bit
    pad_oc = max(((oc + oc_blk - 1) // oc_blk) * oc_blk, oc_blk)
    pad_ic = max(((ic + ic_blk - 1) // ic_blk) * ic_blk, ic_blk)

    w_size = (9 * pad_oc * pad_ic * w_bit * if_bit) // 32

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    w_buf = buf[:w_size]
    aux_fp32 = np.frombuffer(raw_bytes, dtype="<f4", count=2 * pad_oc, offset=w_size)
    bias = aux_fp32[0 : 2 * oc : 2].copy()
    scale = aux_fp32[1 : 2 * oc : 2].copy()

    n_oc_blks = pad_oc // oc_blk
    oc_idx = np.arange(oc, dtype=np.int64)[:, None, None]  # (oc, 1, 1)
    ic_idx = np.arange(ic, dtype=np.int64)[None, :, None]  # (1, ic, 1)
    k_idx = np.arange(9, dtype=np.int64)[None, None, :]    # (1, 1, 9)

    block_term = (
        ((oc_blk * w_bit * n_oc_blks * (ic_idx // ic_blk)) >> 1)
        + ((w_bit * (oc_idx % oc_blk)) >> 1)
        + ((oc_blk * w_bit * (oc_idx // oc_blk)) >> 1)
    )
    base = if_bit * (ic_blk * (k_idx + 9 * block_term) + (ic_idx % ic_blk))

    w_raw = np.zeros((oc, ic, 9), dtype=np.int32)
    slice_step = ic_blk * 9 * if_bit
    n_slices = w_bit // 2
    for s in range(n_slices):
        bit_pos = 2 * ((base + s * slice_step) >> 2)
        byte_idx = bit_pos >> 3
        bit_shift = (bit_pos & 7).astype(np.uint8)
        bits2 = (w_buf[byte_idx] >> bit_shift) & 3
        w_raw |= bits2.astype(np.int32) << (2 * s)

    return w_raw.reshape(oc, ic, 3, 3), bias, scale

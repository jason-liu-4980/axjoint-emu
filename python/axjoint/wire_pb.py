# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Minimal protobuf wire-format decoder for Pulsar v1 NPU models.

Decodes the subset of binary wire fields used by ``axjoint-emu`` without
``.proto`` descriptors or the ``protobuf`` package. Supports proto3 packed and
unpacked repeated scalars, signed 32-bit varints, and ``HasField`` /
``WhichOneof`` helpers needed by the reference runner and IR compiler.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Tuple

# Wire field kind tags
_T_DOUBLE = 1
_T_FLOAT = 2
_T_UINT64 = 4
_T_INT32 = 5
_T_BOOL = 8
_T_STRING = 9
_T_MSG = 11
_T_BYTES = 12
_T_UINT32 = 13
_T_ENUM = 14

CROSSBAR_LEFT_NAMES: Dict[int, str] = {
    0: "FMA0_l",
    1: "FMA1_l",
    2: "Add0",
    3: "Add1",
    4: "Mult0",
    5: "Mult1",
    6: "Div0",
    7: "Div1",
    8: "IDRC",
}

CROSSBAR_RIGHT_NAMES: Dict[int, str] = {
    0: "Ch0",
    1: "Ch1",
    2: "Ch2",
    3: "Ch3",
    4: "Stats",
    5: "FMA0_r",
    6: "Add",
    7: "Sub",
    8: "Comp",
    9: "Square",
    10: "Sqrt",
    11: "Mult",
    12: "Div",
    13: "Drc",
    14: "Const",
}

VNPU_TYPE_NAMES: Dict[int, str] = {
    0: "AX620_VNPU_DISABLE",
    1: "AX620_VNPU_1_1_1",
    2: "AX620_VNPU_1_1_2",
}


def _to_i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _to_u32(v: int) -> int:
    return v & 0xFFFFFFFF


def _read_varint(buf: memoryview | bytes, pos: int, end: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint in wire stream")


def _skip_field(buf: memoryview | bytes, pos: int, end: int, wt: int) -> int:
    if wt == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wt == 1:
        return pos + 8
    if wt == 2:
        ln, pos = _read_varint(buf, pos, end)
        return pos + ln
    if wt == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wt}")


def _decode_packed(buf: memoryview | bytes, start: int, end: int, ftype: int) -> List[Any]:
    out: List[Any] = []
    if ftype == _T_DOUBLE:
        n = (end - start) // 8
        return list(struct.unpack_from(f"<{n}d", buf, start))
    if ftype == _T_FLOAT:
        n = (end - start) // 4
        return list(struct.unpack_from(f"<{n}f", buf, start))
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos, end)
        if ftype in (_T_INT32, _T_ENUM):
            out.append(_to_i32(v))
        elif ftype == _T_UINT32:
            out.append(_to_u32(v))
        elif ftype == _T_UINT64:
            out.append(v)
        elif ftype == _T_BOOL:
            out.append(bool(v))
        else:
            out.append(v)
    return out


def _default_for(ftype: int, repeated: bool, msg_cls: Any) -> Any:
    if repeated:
        return []
    if ftype in (_T_INT32, _T_UINT32, _T_UINT64, _T_ENUM):
        return 0
    if ftype in (_T_FLOAT, _T_DOUBLE):
        return 0.0
    if ftype == _T_BOOL:
        return False
    if ftype == _T_STRING:
        return ""
    if ftype == _T_BYTES:
        return b""
    if ftype == _T_MSG:
        return msg_cls()
    return None


class _FieldDesc:
    __slots__ = ("name", "number")

    def __init__(self, name: str, number: int) -> None:
        self.name = name
        self.number = number


class WireMessage:
    """Lightweight proto3-compatible message container decoded from raw wire bytes."""

    # Map: field_num -> (attr_name, ftype, repeated, sub_cls_or_None)
    _FIELDS: Dict[int, Tuple[str, int, bool, Any]] = {}
    # Optional oneof map: oneof_group_name -> set of field attr names
    _ONEOFS: Dict[str, Tuple[str, ...]] = {}

    def __init__(self) -> None:
        self._present: set[str] = set()
        self._oneof_active: Dict[str, str] = {}
        for _, (name, ftype, repeated, sub_cls) in self._FIELDS.items():
            if repeated:
                setattr(self, name, [])
            elif ftype != _T_MSG:
                setattr(self, name, _default_for(ftype, False, None))
            else:
                # Lazily instantiate default submessages on attribute read
                pass

    def __getattr__(self, item: str) -> Any:
        # Lazily return an empty default instance for unset submessage fields
        for _, (name, ftype, repeated, sub_cls) in self._FIELDS.items():
            if name == item and ftype == _T_MSG and not repeated:
                val = sub_cls()
                setattr(self, name, val)
                return val
        raise AttributeError(f"{type(self).__name__!r} has no attribute {item!r}")

    def HasField(self, name: str) -> bool:
        return name in self._present

    def WhichOneof(self, group: str) -> Optional[str]:
        return self._oneof_active.get(group)

    def ListFields(self) -> List[Tuple[_FieldDesc, Any]]:
        out: List[Tuple[_FieldDesc, Any]] = []
        for fnum, (name, ftype, repeated, _) in self._FIELDS.items():
            if repeated:
                val = getattr(self, name)
                if val:
                    out.append((_FieldDesc(name, fnum), val))
            elif name in self._present:
                out.append((_FieldDesc(name, fnum), getattr(self, name)))
        return out

    def parse_from_buffer(self, buf: memoryview | bytes, start: int = 0, end: Optional[int] = None) -> "WireMessage":
        mv = memoryview(buf)
        pos = start
        limit = len(mv) if end is None else end
        fields = self._FIELDS
        oneof_lookup: Dict[str, str] = {}
        for grp, members in self._ONEOFS.items():
            for m in members:
                oneof_lookup[m] = grp

        while pos < limit:
            tag, pos = _read_varint(mv, pos, limit)
            fnum = tag >> 3
            wt = tag & 7
            spec = fields.get(fnum)
            if spec is None:
                pos = _skip_field(mv, pos, limit, wt)
                continue

            name, ftype, repeated, sub_cls = spec
            if repeated and wt == 2 and ftype not in (_T_MSG, _T_STRING, _T_BYTES):
                ln, pos = _read_varint(mv, pos, limit)
                getattr(self, name).extend(_decode_packed(mv, pos, pos + ln, ftype))
                pos += ln
                continue

            if ftype == _T_MSG:
                ln, pos = _read_varint(mv, pos, limit)
                sub_end = pos + ln
                if repeated:
                    inst = sub_cls()
                    inst.parse_from_buffer(mv, pos, sub_end)
                    getattr(self, name).append(inst)
                else:
                    if name in self._present:
                        inst = getattr(self, name)
                    else:
                        inst = sub_cls()
                        setattr(self, name, inst)
                        self._present.add(name)
                    inst.parse_from_buffer(mv, pos, sub_end)
                    grp = oneof_lookup.get(name)
                    if grp is not None:
                        self._oneof_active[grp] = name
                pos = sub_end
                continue

            if wt == 0:
                raw_v, pos = _read_varint(mv, pos, limit)
                if ftype in (_T_INT32, _T_ENUM):
                    val: Any = _to_i32(raw_v)
                elif ftype == _T_UINT32:
                    val = _to_u32(raw_v)
                elif ftype == _T_UINT64:
                    val = raw_v
                elif ftype == _T_BOOL:
                    val = bool(raw_v)
                else:
                    val = raw_v
            elif wt == 1:
                val = struct.unpack_from("<d", mv, pos)[0] if ftype == _T_DOUBLE else struct.unpack_from("<Q", mv, pos)[0]
                pos += 8
            elif wt == 5:
                val = struct.unpack_from("<f", mv, pos)[0] if ftype == _T_FLOAT else struct.unpack_from("<I", mv, pos)[0]
                pos += 4
            elif wt == 2:
                ln, pos = _read_varint(mv, pos, limit)
                chunk = bytes(mv[pos : pos + ln])
                pos += ln
                val = chunk.decode("utf-8", errors="replace") if ftype == _T_STRING else chunk
            else:
                raise ValueError(f"Unexpected wire type {wt} for field {name}")

            if repeated:
                getattr(self, name).append(val)
            else:
                setattr(self, name, val)
                self._present.add(name)
                grp = oneof_lookup.get(name)
                if grp is not None:
                    self._oneof_active[grp] = name
        return self


# Minimal message definitions for Pulsar v1 NPU instruction streams

class BaseAddr(WireMessage):
    _FIELDS = {
        1: ("name", _T_STRING, False, None),
        2: ("start_addr", _T_INT32, False, None),
        3: ("end_addr", _T_INT32, False, None),
    }


class BaseAddrs(WireMessage):
    _FIELDS = {
        1: ("inputs", _T_MSG, True, BaseAddr),
        2: ("outputs", _T_MSG, True, BaseAddr),
        3: ("swaps", _T_MSG, True, BaseAddr),
        4: ("params", _T_MSG, True, BaseAddr),
    }


class Detail(WireMessage):
    _FIELDS = {
        1: ("__deprecated__addr", _T_INT32, True, None),
        2: ("step", _T_INT32, True, None),
        3: ("subsize", _T_INT32, False, None),
        4: ("times", _T_INT32, True, None),
        5: ("addrsize", _T_INT32, True, None),
        8: ("addr", _T_UINT64, True, None),
    }


class Variable(WireMessage):
    _FIELDS = {
        1: ("runtime_name", _T_STRING, False, None),
        2: ("immediate_values", _T_DOUBLE, True, None),
    }


class PaddingSubIP(WireMessage):
    _FIELDS = {
        1: ("padding_value", _T_INT32, False, None),
        2: ("padding_fbit", _T_INT32, False, None),
        3: ("padding_left", _T_INT32, False, None),
        4: ("padding_right", _T_INT32, False, None),
        5: ("padding_top", _T_INT32, False, None),
        6: ("padding_bottom", _T_INT32, False, None),
        7: ("padding_ch", _T_INT32, False, None),
        8: ("src_feat_width", _T_INT32, False, None),
        9: ("src_feat_height", _T_INT32, False, None),
    }


class YUVFormatSubIP(WireMessage):
    _FIELDS = {
        1: ("yuv_format_in_h", _T_INT32, False, None),
        2: ("yuv_format_in_w", _T_INT32, False, None),
        3: ("yuv_format_out_h", _T_INT32, False, None),
        4: ("yuv_format_out_w", _T_INT32, False, None),
        5: ("yuv_format_bit", _T_INT32, False, None),
        6: ("yuv_format_func_select", _T_ENUM, False, None),
        7: ("yuv_format_42x", _T_ENUM, False, None),
    }


class CCMSubIP(WireMessage):
    _FIELDS = {
        1: ("ccm_input_format", _T_ENUM, False, None),
        2: ("ccm_output_format", _T_ENUM, False, None),
        3: ("ccm_bit", _T_INT32, False, None),
        4: ("ccm_h", _T_INT32, False, None),
        5: ("ccm_w", _T_INT32, False, None),
        6: ("ccm_mat33", _T_MSG, False, Variable),
        7: ("ccm_offset", _T_MSG, False, Variable),
        8: ("input_signed", _T_BOOL, True, None),
        9: ("output_signed", _T_BOOL, True, None),
    }


class AffineSubIP(WireMessage):
    _FIELDS = {
        1: ("affine_k", _T_MSG, False, Variable),
        2: ("affine_b", _T_MSG, False, Variable),
        3: ("affine_th", _T_MSG, False, Variable),
        4: ("affine_signed", _T_BOOL, False, None),
    }


class PackSubIP(WireMessage):
    _FIELDS = {
        1: ("pack_mode", _T_ENUM, False, None),
        2: ("pack_bit", _T_INT32, False, None),
        3: ("pack_subskip_before", _T_INT32, False, None),
        4: ("pack_subskip_after", _T_INT32, False, None),
    }


class BGRPackSubIP(WireMessage):
    _FIELDS = {
        1: ("bgr_pack_bit", _T_INT32, False, None),
    }


class BGRUnpackSubIP(WireMessage):
    _FIELDS = {
        1: ("bgr_unpack_bit", _T_INT32, False, None),
    }


class UnpackSubIP(WireMessage):
    _FIELDS = {
        1: ("unpack_mode", _T_ENUM, False, None),
        2: ("unpack_bit", _T_INT32, False, None),
    }


class ResizeSubIP(WireMessage):
    _FIELDS = {
        1: ("resize_ch", _T_INT32, False, None),
        2: ("resize_bit", _T_INT32, False, None),
        3: ("resize_w_ratio", _T_FLOAT, False, None),
        4: ("resize_h_ratio", _T_FLOAT, False, None),
        5: ("resize_signed", _T_BOOL, False, None),
        6: ("resize_in_w", _T_INT32, False, None),
        7: ("resize_in_h", _T_INT32, False, None),
        8: ("resize_out_w", _T_INT32, False, None),
        9: ("resize_out_h", _T_INT32, False, None),
        10: ("resize_context_ilc_range", _T_INT32, True, None),
        11: ("resize_context_olc_range", _T_INT32, True, None),
        12: ("resize_context_tot_ilc", _T_INT32, False, None),
        13: ("resize_context_tot_olc", _T_INT32, False, None),
        14: ("align_centers", _T_BOOL, False, None),
        15: ("resize_context_icc_range", _T_INT32, True, None),
        16: ("resize_context_occ_range", _T_INT32, True, None),
        17: ("resize_context_tot_icc", _T_INT32, False, None),
        18: ("resize_context_tot_occ", _T_INT32, False, None),
    }


class ExtractSubIp(WireMessage):
    _FIELDS = {
        1: ("in_byte", _T_INT32, False, None),
        2: ("out_byte", _T_INT32, False, None),
        3: ("pos", _T_INT32, False, None),
    }


class TransposeSubIP(WireMessage):
    _FIELDS = {
        1: ("mode", _T_INT32, False, None),
    }


class AreaResizeSubIP(WireMessage):
    _FIELDS = {
        1: ("resize_ch", _T_INT32, False, None),
        2: ("resize_bit", _T_INT32, False, None),
        3: ("resize_w_ratio", _T_FLOAT, False, None),
        4: ("resize_h_ratio", _T_FLOAT, False, None),
        5: ("resize_in_signed", _T_BOOL, False, None),
        6: ("resize_out_signed", _T_BOOL, False, None),
        7: ("resize_in_w", _T_INT32, False, None),
        8: ("resize_in_h", _T_INT32, False, None),
        9: ("resize_out_w", _T_INT32, False, None),
        10: ("resize_out_h", _T_INT32, False, None),
        11: ("resize_mask_value", _T_INT32, True, None),
    }


class BilinearResizeSubIP(WireMessage):
    _FIELDS = {
        1: ("resize_ch", _T_INT32, False, None),
        2: ("resize_bit", _T_INT32, False, None),
        3: ("resize_w_ratio", _T_FLOAT, False, None),
        4: ("resize_h_ratio", _T_FLOAT, False, None),
        5: ("resize_in_signed", _T_BOOL, False, None),
        6: ("resize_out_signed", _T_BOOL, False, None),
        7: ("resize_in_w", _T_INT32, False, None),
        8: ("resize_in_h", _T_INT32, False, None),
        9: ("resize_out_w", _T_INT32, False, None),
        10: ("resize_out_h", _T_INT32, False, None),
        11: ("resize_context_ilc_range", _T_INT32, True, None),
        12: ("resize_context_olc_range", _T_INT32, True, None),
        13: ("resize_context_tot_ilc", _T_INT32, False, None),
        14: ("resize_context_tot_olc", _T_INT32, False, None),
        15: ("resize_mask_value", _T_INT32, True, None),
        16: ("align_centers", _T_BOOL, False, None),
        17: ("resize_w_offset", _T_UINT32, False, None),
        18: ("resize_h_offset", _T_UINT32, False, None),
        19: ("resize_context_icc_range", _T_INT32, True, None),
        20: ("resize_context_occ_range", _T_INT32, True, None),
        21: ("resize_context_tot_icc", _T_INT32, False, None),
        22: ("resize_context_tot_occ", _T_INT32, False, None),
    }


class ByteCropSubIP(WireMessage):
    _FIELDS = {
        1: ("bubble_bytes", _T_INT32, False, None),
        2: ("stride", _T_INT32, False, None),
        3: ("line_num", _T_INT32, False, None),
        4: ("input_valid_bytes", _T_INT32, False, None),
        5: ("output_valid_bytes", _T_INT32, False, None),
    }


class BroadInfo(WireMessage):
    _FIELDS = {
        1: ("window_num", _T_INT32, False, None),
        2: ("window_stride", _T_INT32, False, None),
        3: ("window_length", _T_INT32, False, None),
        4: ("line_repeat_num", _T_INT32, False, None),
        5: ("pixel_repeat_num", _T_INT32, False, None),
        6: ("data_mode", _T_ENUM, False, None),
    }


class InputStream(WireMessage):
    _FIELDS = {
        1: ("from_ocm", _T_MSG, False, Detail),
        2: ("split_details", _T_INT32, False, None),
        3: ("data_mode", _T_ENUM, False, None),
        4: ("broad_info", _T_MSG, False, BroadInfo),
        5: ("offset", _T_INT32, True, None),
        6: ("from_ddr", _T_MSG, False, Detail),
    }


class CrossBar(WireMessage):
    _FIELDS = {
        1: ("left", _T_ENUM, False, None),
        2: ("right", _T_ENUM, False, None),
        3: ("const_data", _T_FLOAT, True, None),
    }


class ResInfo(WireMessage):
    _FIELDS = {
        1: ("data_mode", _T_ENUM, False, None),
        2: ("exp_offset", _T_INT32, True, None),
        3: ("data_num", _T_INT32, False, None),
        4: ("offset", _T_INT32, True, None),
    }


class Stats(WireMessage):
    _FIELDS = {
        1: ("res_info", _T_MSG, False, ResInfo),
        2: ("to_addr", _T_MSG, False, Detail),
        3: ("offset", _T_INT32, True, None),
        4: ("input", _T_ENUM, False, None),
        5: ("method", _T_ENUM, False, None),
        6: ("abs", _T_INT32, False, None),
        7: ("shape", _T_INT32, True, None),
        8: ("times", _T_INT32, False, None),
        9: ("equal_value", _T_FLOAT, False, None),
        10: ("scale", _T_FLOAT, False, None),
        11: ("broad_info", _T_MSG, False, BroadInfo),
        12: ("data_mode", _T_ENUM, False, None),
    }


class DrcData(WireMessage):
    _FIELDS = {
        1: ("lut_type", _T_ENUM, False, None),
        2: ("lut_data", _T_INT32, True, None),
        3: ("step", _T_UINT32, True, None),
        4: ("start", _T_INT32, True, None),
    }


class DrcSet(WireMessage):
    _FIELDS = {
        1: ("drc_datas", _T_MSG, True, DrcData),
        2: ("select", _T_INT32, True, None),
        3: ("input_sign", _T_INT32, True, None),
        4: ("output_sign", _T_INT32, True, None),
        5: ("lut_index", _T_INT32, False, None),
        6: ("lut_replace", _T_INT32, False, None),
    }


class FMASubIP(WireMessage):
    _FIELDS = {
        1: ("input_stream", _T_MSG, True, InputStream),
        2: ("crossbar_list", _T_MSG, True, CrossBar),
        3: ("compare", _T_FLOAT, True, None),
        4: ("stats", _T_MSG, False, Stats),
        5: ("res_info", _T_MSG, False, ResInfo),
        6: ("idrc_exp_offset", _T_INT32, False, None),
        7: ("drc_set", _T_MSG, False, DrcSet),
    }


class UnknownSubIP(WireMessage):
    """Opaque marker for unimplemented SubIPs so presence checks still work."""

    _FIELDS: Dict[int, Tuple[str, int, bool, Any]] = {}


class SubIP(WireMessage):
    _FIELDS = {
        1: ("padding", _T_MSG, False, PaddingSubIP),
        2: ("resize", _T_MSG, False, ResizeSubIP),
        3: ("yuv_format", _T_MSG, False, YUVFormatSubIP),
        4: ("ccm", _T_MSG, False, CCMSubIP),
        5: ("affine", _T_MSG, False, AffineSubIP),
        6: ("bayer2rggb", _T_MSG, False, UnknownSubIP),
        7: ("pack", _T_MSG, False, PackSubIP),
        8: ("bgr_pack", _T_MSG, False, BGRPackSubIP),
        9: ("unpack", _T_MSG, False, UnpackSubIP),
        10: ("extract", _T_MSG, False, ExtractSubIp),
        11: ("area_resize", _T_MSG, False, AreaResizeSubIP),
        12: ("bilinear_resize", _T_MSG, False, BilinearResizeSubIP),
        13: ("bgr_unpack", _T_MSG, False, BGRUnpackSubIP),
        14: ("byte_crop", _T_MSG, False, ByteCropSubIP),
        15: ("fma", _T_MSG, False, FMASubIP),
        16: ("haar", _T_MSG, False, UnknownSubIP),
        17: ("transpose", _T_MSG, False, TransposeSubIP),
    }
    _ONEOFS = {
        "sub_ip": tuple(spec[0] for spec in _FIELDS.values()),
    }


class DMAStream(WireMessage):
    _FIELDS = {
        1: ("sub_ips", _T_MSG, True, SubIP),
    }


class LdCmd(WireMessage):
    _FIELDS = {
        1: ("from_ddr", _T_MSG, False, Detail),
        2: ("uv_from_ddr", _T_MSG, False, Detail),
        3: ("dma_stream", _T_MSG, False, DMAStream),
        4: ("to_ocm", _T_MSG, False, Detail),
        5: ("is_param", _T_BOOL, False, None),
        6: ("from_line_size", _T_INT32, False, None),
        10: ("to_ddr", _T_MSG, False, Detail),
        11: ("uv_to_ocm", _T_MSG, False, Detail),
        12: ("uv_to_ddr", _T_MSG, False, Detail),
        15: ("pair_id", _T_INT32, False, None),
    }


class StCmd(WireMessage):
    _FIELDS = {
        1: ("from_ocm", _T_MSG, False, Detail),
        2: ("dma_stream", _T_MSG, False, DMAStream),
        3: ("uv_to_ddr", _T_MSG, False, Detail),
        4: ("to_ddr", _T_MSG, False, Detail),
        5: ("from_line_size", _T_INT32, False, None),
        8: ("uv_from_ocm", _T_MSG, False, Detail),
    }


class MvCmd(WireMessage):
    _FIELDS = {
        1: ("from_ocm", _T_MSG, False, Detail),
        2: ("dma_stream", _T_MSG, False, DMAStream),
        3: ("to_ocm", _T_MSG, False, Detail),
        4: ("from_line_size", _T_INT32, False, None),
        7: ("uv_from_ocm", _T_MSG, False, Detail),
        8: ("uv_to_ocm", _T_MSG, False, Detail),
    }


class FetchCmd(WireMessage):
    _FIELDS = {
        1: ("from_ocm", _T_MSG, False, Detail),
        2: ("ic", _T_INT32, False, None),
        3: ("oc", _T_INT32, False, None),
        4: ("w_bit", _T_INT32, False, None),
        5: ("if_bit", _T_INT32, False, None),
        6: ("post_process_mode", _T_INT32, False, None),
    }


class ConvInput(WireMessage):
    _FIELDS = {
        1: ("from_ocm", _T_MSG, False, Detail),
        2: ("line_count", _T_INT32, False, None),
        3: ("bit", _T_INT32, False, None),
        4: ("c", _T_INT32, False, None),
        5: ("width", _T_INT32, False, None),
        6: ("unpool", _T_BOOL, False, None),
        7: ("resize", _T_BOOL, False, None),
    }


class ConvDrcParam(WireMessage):
    _FIELDS = {
        1: ("input_sign", _T_BOOL, False, None),
        2: ("output_sign", _T_BOOL, False, None),
        3: ("output_bitwidth", _T_INT32, False, None),
        4: ("lut_data", _T_INT32, True, None),
        5: ("step", _T_DOUBLE, True, None),
        6: ("start", _T_INT32, True, None),
        7: ("lut_replace", _T_INT32, False, None),
    }


class ConvCmd(WireMessage):
    _FIELDS = {
        1: ("inputs", _T_MSG, True, ConvInput),
        2: ("add_input", _T_MSG, False, ConvInput),
        3: ("output_ocm", _T_MSG, False, Detail),
        4: ("batch_h_cnt", _T_INT32, False, None),
        5: ("batch_w_cnt", _T_INT32, False, None),
        6: ("l_pooling", _T_INT32, False, None),
        7: ("p_pooling", _T_INT32, False, None),
        8: ("padding_top", _T_BOOL, False, None),
        9: ("padding_bottom", _T_BOOL, False, None),
        10: ("padding_left", _T_BOOL, False, None),
        11: ("padding_right", _T_BOOL, False, None),
        12: ("continue_mode", _T_BOOL, False, None),
        13: ("l_stride", _T_INT32, False, None),
        14: ("p_stride", _T_INT32, False, None),
        15: ("w_bit", _T_INT32, False, None),
        16: ("group_conv_num", _T_INT32, False, None),
        17: ("post_process_mode", _T_INT32, False, None),
        18: ("yuv2bgr", _T_BOOL, False, None),
        19: ("output_bit", _T_INT32, False, None),
        20: ("output_ch", _T_INT32, False, None),
        21: ("output_lc", _T_INT32, False, None),
        22: ("output_width", _T_INT32, False, None),
        23: ("filter_mode_value", _T_INT32, False, None),
        24: ("LUT", _T_INT32, False, None),
        25: ("yuv2bgr_info", _T_MSG, False, Variable),
        26: ("weight0", _T_BOOL, False, None),
        27: ("__deprecated__plus_mode", _T_BOOL, False, None),
        28: ("conv_ftr_offset", _T_INT32, False, None),
        29: ("oftr_bit16_signed", _T_BOOL, False, None),
        30: ("conv_add_iftr_signed", _T_BOOL, False, None),
        31: ("plus_mode", _T_INT32, False, None),
        32: ("conv_1x1_opt", _T_BOOL, False, None),
        33: ("drc", _T_MSG, False, ConvDrcParam),
        34: ("padding_value", _T_INT32, True, None),
        35: ("fp32_add_mode", _T_INT32, False, None),
    }


class DebugInfo(WireMessage):
    _FIELDS = {
        1: ("layer_name", _T_STRING, False, None),
        4: ("internal", _T_STRING, False, None),
    }


class OpaqueCmd(WireMessage):
    _FIELDS: Dict[int, Tuple[str, int, bool, Any]] = {}


class Cmd(WireMessage):
    _FIELDS = {
        1: ("id", _T_INT32, False, None),
        2: ("eu_idx", _T_INT32, False, None),
        3: ("sync", _T_MSG, False, OpaqueCmd),
        4: ("ld", _T_MSG, False, LdCmd),
        5: ("st", _T_MSG, False, StCmd),
        6: ("mv", _T_MSG, False, MvCmd),
        7: ("warp", _T_MSG, False, OpaqueCmd),
        8: ("remap", _T_MSG, False, OpaqueCmd),
        9: ("blend", _T_MSG, False, OpaqueCmd),
        10: ("ccm", _T_MSG, False, OpaqueCmd),
        11: ("fetch", _T_MSG, False, FetchCmd),
        12: ("conv", _T_MSG, False, ConvCmd),
        13: ("debug", _T_MSG, False, DebugInfo),
        14: ("itp", _T_MSG, False, OpaqueCmd),
        15: ("ydrc", _T_MSG, False, OpaqueCmd),
        16: ("vnpu_enable", _T_BOOL, False, None),
    }
    _ONEOFS = {
        "cmd": (
            "sync", "ld", "st", "mv", "warp", "remap", "blend",
            "ccm", "fetch", "conv", "itp", "ydrc",
        ),
    }


class Cmds(WireMessage):
    _FIELDS = {
        1: ("cmds", _T_MSG, True, Cmd),
    }


class PulsarModel(WireMessage):
    _FIELDS = {
        1: ("cmds", _T_MSG, False, Cmds),
        2: ("base_addrs", _T_MSG, False, BaseAddrs),
        3: ("io_meta", _T_BYTES, False, None),
        7: ("virtual_npu_type", _T_ENUM, False, None),
        9: ("ax620_virtual_npu_type", _T_ENUM, False, None),
    }


def parse_pulsar_model(data: bytes | memoryview) -> PulsarModel:
    """Decode a decompressed Pulsar v1 model stream into a ``PulsarModel``."""
    return PulsarModel().parse_from_buffer(data)


def parse_raw_pb(buf: bytes | memoryview) -> List[Tuple[int, str, Any]]:
    """Minimal schema-less protobuf wire decoder (used for ``topo.bin``)."""
    mv = memoryview(buf)
    pos, limit = 0, len(mv)
    fields: List[Tuple[int, str, Any]] = []
    while pos < limit:
        key, pos = _read_varint(mv, pos, limit)
        fnum, wt = key >> 3, key & 7
        if wt == 0:
            val, pos = _read_varint(mv, pos, limit)
            fields.append((fnum, "varint", val))
        elif wt == 1:
            fields.append((fnum, "fixed64", bytes(mv[pos : pos + 8])))
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(mv, pos, limit)
            fields.append((fnum, "bytes", bytes(mv[pos : pos + ln])))
            pos += ln
        elif wt == 5:
            fields.append((fnum, "fixed32", bytes(mv[pos : pos + 4])))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
    return fields


def decode_packed_varints(buf: bytes) -> List[int]:
    """Decode a packed repeated varint byte string into signed int32 values."""
    mv = memoryview(buf)
    pos, limit = 0, len(mv)
    out: List[int] = []
    while pos < limit:
        v, pos = _read_varint(mv, pos, limit)
        out.append(_to_i32(v))
    return out

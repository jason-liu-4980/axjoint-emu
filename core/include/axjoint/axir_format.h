// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// AXIR binary plan format and C ABI for the AX620A execution engine.
//
// Every structure below matches the on-disk `.axir` container emitted by
// `axjoint.axir_compiler`; the `static_assert`s lock the interchange layout.
//
// Both the CPU engine and the optional Apple Metal engine
// (`libaxjoint_{cpu,metal}`) export the same C ABI symbols.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque loaded-plan handle.  Owned by `axir_load`, released by `axir_free`.
typedef struct AxirModel AxirModel;

#ifdef __cplusplus
}  // extern "C"
#endif

namespace axir {

// Container identity
inline constexpr char kMagic[8] = {'A', 'X', 'I', 'R', '0', '0', '0', '1'};
inline constexpr std::uint32_t kVersion = 1u;
inline constexpr int kMaxDims = 6;

// Element types (on-disk `Dtype` codes)
//
// `Dtype` values are part of the container format.  `.axir` blobs store the
// numeric codes directly, so the enumerators must stay in this order.
enum Dtype : std::uint32_t {
    kDtypeU8 = 0u,    // unsigned  8-bit, NHWC activations
    kDtypeU16 = 1u,   // unsigned 16-bit, NHWC activations (hi/lo split)
    kDtypeF32 = 2u,   // IEEE-754 binary32
};

constexpr std::size_t DtypeBytes(std::uint32_t dtype) {
    return (dtype == kDtypeU8) ? 1u : (dtype == kDtypeU16 ? 2u : 4u);
}

// Opcodes (`OpDesc::op_type`)
enum OpType : std::uint32_t {
    kOpInput = 0u,
    kOpConv = 1u,
    kOpMaxPool = 2u,
    kOpYuvCcm = 3u,
    kOpFma = 4u,
    kOpPack = 5u,
    kOpUnpack = 6u,
    kOpAreaResize = 7u,
    kOpAffine = 8u,
    kOpBilinearResize = 9u,
};

// Convolution weight packing (`OpDesc::i[25]`)
enum WeightLayout : std::uint32_t {
    // (group, ceil(out_ch/16), ceil(K/4), 16, 4) int8, 64 B per (oc16, k4).
    kWeightLayoutSme16x4 = 0u,
    // Depthwise: (kh, kw, C_pad16) int8.
    kWeightLayoutDwHwc = 1u,
};

// `kOpConv` flags (`OpDesc::l[0]`)
constexpr std::int64_t kConvFlagOftrSigned = 1LL << 0;  // pm=23 signed int16 output
constexpr std::int64_t kConvFlagFtrOffset0 = 1LL << 1;  // conv_ftr_offset=0 odd weights

// `kOpFma` flags (`OpDesc::l[0]`)
constexpr std::int64_t kFmaFlagFtz = 1LL << 8;  // flush float32 subnormals to signed zero

// Structured tensor-assembly node kinds (`AsmNode::kind`)
enum AsmKind : std::uint8_t {
    kAsmDirectView = 0u,
    kAsmFillScalar = 1u,
    kAsmFillPeriodic = 2u,
    kAsmFillBlob = 3u,
    kAsmAffineNd = 4u,
    kAsmPadNd = 5u,
    kAsmSplitAxis = 6u,
    kAsmBlockRepeat = 7u,
    kAsmRuns1d = 8u,
    kAsmGather = 9u,
};

#pragma pack(push, 1)

// File header (64 B).  `reserved*` fields are passive alignment filler emitted
// by the compiler and must never be interpreted.
struct FileHeader {
    char magic[8];                // "AXIR0001"
    std::uint32_t version;        // kVersion
    std::uint32_t num_slots;      // total topological tensor slots (inputs first)
    std::uint32_t num_inputs;     // leading slots bound directly to caller memory
    std::uint32_t num_outputs;
    std::uint32_t num_asm_nodes;
    std::uint32_t num_blobs;
    std::uint32_t string_table_bytes;
    std::uint32_t num_int32_aux;
    std::uint32_t num_f32_aux;
    std::uint32_t reserved0;
    std::uint64_t blob_data_bytes;
    std::uint64_t reserved1;
};
static_assert(sizeof(FileHeader) == 64, "FileHeader must be 64 bytes");
static_assert(offsetof(FileHeader, magic) == 0, "FileHeader::magic @ 0x00");
static_assert(offsetof(FileHeader, version) == 8, "FileHeader::version @ 0x08");
static_assert(offsetof(FileHeader, num_slots) == 12, "FileHeader::num_slots @ 0x0C");
static_assert(offsetof(FileHeader, num_inputs) == 16, "FileHeader::num_inputs @ 0x10");
static_assert(offsetof(FileHeader, num_outputs) == 20, "FileHeader::num_outputs @ 0x14");
static_assert(offsetof(FileHeader, num_asm_nodes) == 24, "FileHeader::num_asm_nodes @ 0x18");
static_assert(offsetof(FileHeader, num_blobs) == 28, "FileHeader::num_blobs @ 0x1C");
static_assert(offsetof(FileHeader, blob_data_bytes) == 48,
              "FileHeader::blob_data_bytes @ 0x30");

// One entry in the opaque blob arena (weights, LUTs, gather tables).
struct BlobDesc {
    std::uint64_t offset;  // byte offset into the 64 B-aligned blob arena
    std::uint64_t size;    // byte length
};
static_assert(sizeof(BlobDesc) == 16, "BlobDesc must be 16 bytes");
static_assert(offsetof(BlobDesc, offset) == 0, "BlobDesc::offset @ 0x00");
static_assert(offsetof(BlobDesc, size) == 8, "BlobDesc::size @ 0x08");

// One tensor-assembly node.  Nodes form a small expression tree per slot; the
// meaning of `src_slot` / `param0` depends on `kind` (see OpDesc comment block
struct AsmNode {
    std::uint8_t kind;        // AsmKind
    std::uint8_t dst_dtype;   // Dtype
    std::uint8_t ndim;        // 1..6
    std::uint8_t pad0;
    std::int32_t src_slot;    // producer slot / child node / axis (per kind)
    std::int32_t param0;      // base offset / period / count (per kind)
    std::uint32_t const_bits; // scalar payload bit pattern in `dst_dtype`
    std::int32_t blob_id;     // constant table blob or -1
    std::int32_t blob_id2;    // gather index blob or -1
    std::int32_t aux_idx;     // first index into the int32 aux table
    std::int32_t reserved;
    std::int32_t shape[kMaxDims];
    std::uint64_t total_elems;
};
static_assert(sizeof(AsmNode) == 64, "AsmNode must be 64 bytes");
static_assert(offsetof(AsmNode, kind) == 0, "AsmNode::kind @ 0x00");
static_assert(offsetof(AsmNode, src_slot) == 4, "AsmNode::src_slot @ 0x04");
static_assert(offsetof(AsmNode, param0) == 8, "AsmNode::param0 @ 0x08");
static_assert(offsetof(AsmNode, const_bits) == 12, "AsmNode::const_bits @ 0x0C");
static_assert(offsetof(AsmNode, blob_id) == 16, "AsmNode::blob_id @ 0x10");
static_assert(offsetof(AsmNode, blob_id2) == 20, "AsmNode::blob_id2 @ 0x14");
static_assert(offsetof(AsmNode, aux_idx) == 24, "AsmNode::aux_idx @ 0x18");
static_assert(offsetof(AsmNode, shape) == 32, "AsmNode::shape @ 0x20");
static_assert(offsetof(AsmNode, total_elems) == 56, "AsmNode::total_elems @ 0x38");

// One compute slot descriptor.  `i[]` and `l[]` are a union of per-opcode
// payloads documented in the comment block below.
struct OpDesc {
    std::uint32_t op_type;   // OpType
    std::uint32_t out_dtype; // Dtype
    std::uint64_t out_elems;
    std::uint32_t out_ndim;
    std::int32_t last_use_op;  // last consumer slot, drives arena reuse
    std::int32_t out_shape[kMaxDims];
    std::int32_t i[30];
    std::int64_t l[4];
};
static_assert(sizeof(OpDesc) == 200, "OpDesc must be 200 bytes");
static_assert(offsetof(OpDesc, op_type) == 0, "OpDesc::op_type @ 0x00");
static_assert(offsetof(OpDesc, out_dtype) == 4, "OpDesc::out_dtype @ 0x04");
static_assert(offsetof(OpDesc, out_elems) == 8, "OpDesc::out_elems @ 0x08");
static_assert(offsetof(OpDesc, out_ndim) == 16, "OpDesc::out_ndim @ 0x10");
static_assert(offsetof(OpDesc, last_use_op) == 20, "OpDesc::last_use_op @ 0x14");
static_assert(offsetof(OpDesc, out_shape) == 24, "OpDesc::out_shape @ 0x18");
static_assert(offsetof(OpDesc, i) == 48, "OpDesc::i @ 0x30");
static_assert(offsetof(OpDesc, l) == 168, "OpDesc::l @ 0xA8");

// One model output binding: string offsets + assembly node producing the value.
struct OutputDesc {
    std::uint32_t gname_off;
    std::uint32_t neu_name_off;
    std::uint32_t out_dtype;
    std::uint32_t out_ndim;
    std::int32_t asm_idx;
    std::int32_t reserved;
    std::int32_t out_shape[kMaxDims];
    std::uint64_t out_elems;
};
static_assert(sizeof(OutputDesc) == 56, "OutputDesc must be 56 bytes");
static_assert(offsetof(OutputDesc, gname_off) == 0, "OutputDesc::gname_off @ 0x00");
static_assert(offsetof(OutputDesc, neu_name_off) == 4, "OutputDesc::neu_name_off @ 0x04");
static_assert(offsetof(OutputDesc, out_dtype) == 8, "OutputDesc::out_dtype @ 0x08");
static_assert(offsetof(OutputDesc, out_ndim) == 12, "OutputDesc::out_ndim @ 0x0C");
static_assert(offsetof(OutputDesc, asm_idx) == 16, "OutputDesc::asm_idx @ 0x10");
static_assert(offsetof(OutputDesc, out_shape) == 24, "OutputDesc::out_shape @ 0x18");
static_assert(offsetof(OutputDesc, out_elems) == 48, "OutputDesc::out_elems @ 0x30");

#pragma pack(pop)

// OP_INPUT      i[0]=gname_off, i[1]=neu_name_off
//
// OP_CONV       i[0]=in_asm_idx, i[1]=N, i[2]=H, i[3]=W, i[4]=C,
//               i[5]=out_h, i[6]=out_w, i[7]=out_ch,
//               i[8]=pre_pool_oh, i[9]=pre_pool_ow,
//               i[10]=kh, i[11]=kw, i[12]=sh, i[13]=sw,
//               i[14]=pt, i[15]=pb, i[16]=pl, i[17]=pr,
//               i[18]=group, i[19]=pv_raw, i[20]=if_bit, i[21]=pm,
//               i[22]=out_bit, i[23]=lp, i[24]=pp, i[25]=weight_layout,
//               i[26..29]=weight / scale / bias / offset blob ids,
//               l[0]=flags (bit 0: signed 16-bit output for pm=23,
//                           bit 1: conv_ftr_offset == 0 odd weights)
//
// OP_MAXPOOL    i[0]=in_asm_idx, i[1]=N, i[2]=H, i[3]=W, i[4]=C, i[5]=lp, i[6]=pp
//
// OP_YUV_CCM    i[0]=y_asm_idx, i[1]=uv_asm_idx, i[2]=H, i[3]=W, i[4]=fmt_42x,
//               i[5..16]=M[4][3] int32, i[17..20]=O[4] int32,
//               i[21]=shift bits (0 defaults to 12),
//               i[22]=clamp max (0 defaults to 255)
//
// OP_FMA        i[0..3]=channel asm idx, i[4..7]=channel length,
//               i[8..11]=f32 offset idx, i[12..15]=f32 offset length,
//               i[16]=has_stats, i[17]=stats group len, i[18]=stats times,
//               i[19]=stats abs, i[20]=stats method, i[21]=stats pixel repeat,
//               i[22]=stats scale bits, i[23]=has_idrc, i[24]=idrc exp offset,
//               i[25]=idrc input sign, i[26]=idrc LUT blob id,
//               i[27]=out mode (1=u8, 2=i8, 3=u16, 4=i16, 5=f32),
//               i[28]=num wiring, i[29]=wiring aux idx,
//               l[0]=flags (bits [2*c+1:2*c] per-channel decode:
//                           0=none, 1=int8, 2=int16, 3=uint4 nibble;
//                           bit 8: flush float32 subnormals to signed zero)
//
// OP_PACK       i[0]=in_asm_idx, i[1]=pack mode
// OP_UNPACK     i[0]=in_asm_idx, i[1]=unpack mode
// OP_AREA_RESIZE i[0]=in_asm_idx, i[1]=in_h, i[2]=in_w, i[3]=out_h, i[4]=out_w,
//               i[5]=ch, i[6]=kw, i[7]=kh, i[8]=in_signed, i[9]=out_signed
// OP_AFFINE     i[0]=in_asm_idx, i[1]=signed flag, i[2..5]=k_q8, i[6..9]=th,
//               l[0..3]=b_q8
// OP_BILINEAR_RESIZE i[0]=in_asm_idx, i[1]=in_h, i[2]=in_w, i[3]=out_h,
//               i[4]=out_w, i[5]=ch, i[6]=in_signed, i[7]=out_signed,
//               l[0]=start_h, l[1]=step_h, l[2]=start_w, l[3]=step_w (Q32.32)

}  // namespace axir

// Stable C ABI (identical symbol set in the CPU and Metal engines).  These are
// declared at global scope with C language linkage so `dlsym(handle, "axir_*")`
// and plain C callers resolve them without namespace qualification.
#ifdef __cplusplus
extern "C" {
#endif

// Load an `.axir` plan from disk.  Returns nullptr on any format error.
AxirModel* axir_load(const char* path);
void axir_free(AxirModel* model);

std::uint32_t axir_num_inputs(const AxirModel* model);
std::uint32_t axir_num_outputs(const AxirModel* model);
std::uint32_t axir_num_ops(const AxirModel* model);

const char* axir_input_gname(const AxirModel* model, std::uint32_t index);
const char* axir_input_neu_name(const AxirModel* model, std::uint32_t index);
std::uint32_t axir_input_dtype(const AxirModel* model, std::uint32_t index);
std::uint64_t axir_input_elems(const AxirModel* model, std::uint32_t index);
// Copies the leading `out_ndim` dimensions into `shape_out`; returns `out_ndim`.
std::uint32_t axir_input_shape(const AxirModel* model, std::uint32_t index,
                               std::int32_t* shape_out);

const char* axir_output_gname(const AxirModel* model, std::uint32_t index);
const char* axir_output_neu_name(const AxirModel* model, std::uint32_t index);
std::uint32_t axir_output_dtype(const AxirModel* model, std::uint32_t index);
std::uint64_t axir_output_elems(const AxirModel* model, std::uint32_t index);
std::uint32_t axir_output_shape(const AxirModel* model, std::uint32_t index,
                                std::int32_t* shape_out);

// Execute one inference.  Inputs are read-only, outputs are caller-allocated;
// `num_threads <= 1` runs entirely on the calling thread.  Returns 0 on
// success and a negative code on an unsupported opcode.
int axir_run(AxirModel* model, const void* const* input_ptrs,
             void* const* output_ptrs, int num_threads);

// Profiling variant: fills optional per-slot microseconds and opcode arrays.
int axir_run_profiled(AxirModel* model, const void* const* input_ptrs,
                      void* const* output_ptrs, int num_threads,
                      double* op_times_us, std::uint32_t* op_types);

// Configure the persistent worker-pool size (default: 6).
void axir_set_pool_threads(int num_threads);

// Active backend identifier, e.g. "portable-scalar" or "metal4-mpp".
const char* axir_backend_name(void);

#ifdef __cplusplus
}  // extern "C"
#endif

// Global aliases for the container constants (the structs/opcodes above remain
// inside `axir` to keep the C++ side tidy).
inline constexpr char kAxirMagic[8] = {'A', 'X', 'I', 'R', '0', '0', '0', '1'};
inline constexpr std::uint32_t kAxirVersion = 1u;

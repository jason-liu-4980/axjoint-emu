// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// AX620A/AX720 Apple Silicon Metal 4 GPU backend (MPP Neural Accelerators).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "axjoint/axir_format.h"
#include "axir_validate.hpp"
#include "metal_backend_api.hpp"

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using namespace axir;

namespace {

static inline size_t align64(size_t v) { return (v + 63u) & ~size_t(63u); }

// Host-side mirrors of kernel parameter structs in ax620a_kernels.metal.
struct PadExtractParams {
    int32_t N, H, W, C;
    int32_t H_pad, W_pad, C_g;
    int32_t c_off, pt, pl;
    uint32_t pv_raw;
};

struct MppConvParams {
    int32_t N, H_pad, W_pad, C_g;
    int32_t OH, OW, OC_g;
    int32_t out_ch, oc_base;
    int32_t pm;
    float qmax;
};

struct GenericConvParams {
    int32_t N, H, W, C, OH, OW, OC_g, out_ch, C_g, c_off, oc_base;
    int32_t kh, kw, sh, sw, pt, pl, pm, ftr_offset0;
    uint32_t pv_raw;
    float qmax;
};

struct DwParams {
    int32_t N, H, W, C, c_pad16;
    int32_t OH, OW, kh, kw, sh, sw, pt, pl, pm;
    uint32_t pv_raw;
    float qmax;
};

struct PoolParams {
    int32_t N, H, W, C, OH, OW, lp, pp;
};

struct YuvParams {
    int32_t H, W, fmt, shift, qmax, is_u16;
    int32_t M[12];
    int32_t O[4];
};

struct FmaOffParams { int32_t n, off_len, decode_mode, ftz; };

struct FmaStatsParams {
    int32_t gl, times, do_abs, method, pix_rep;
    float scale_f;
};

struct FmaBinopParams {
    int32_t n, op_code;
    int32_t a_const, b_const;
    int32_t cal, cbl, ftz;
};

struct FmaIdrcParams { int32_t n, exp_off, in_sign; };
struct FmaOutParams  { int32_t n_copy, target_len, out_mode; };
struct PackParams    { uint32_t n; int32_t mode; };

struct AreaResizeParams {
    int32_t in_h, in_w, out_h, out_w, ch, kw, kh;
    int32_t in_signed, out_signed, shift;
    int64_t bias;
};

struct BilinearResizeParams {
    uint64_t start_h, step_h, start_w, step_w;
    int32_t in_h, in_w, out_h, out_w, ch, in_signed, out_signed, _pad;
};

struct AffineParams {
    uint32_t n;
    int32_t is_signed;
    int64_t k_q8[4];
    int64_t th[4];
    int64_t b_q8[4];
};

struct AsmAffine3DParams {
    uint32_t d0, d1, d2;
    uint32_t dst_dt, src_dt;
    int64_t src_base;
    int64_t s0, s1, s2;
    int64_t o0, o1, o2;
};

struct AsmFill3DParams {
    uint32_t d0, d1, d2;
    uint32_t dst_dt, const_bits;
    int64_t o0, o1, o2;
};

struct AsmCopyParams {
    uint32_t total_elems;
    uint32_t dst_dt, src_dt;
    int32_t ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

struct AsmFillScalarParams {
    uint32_t total_elems;
    uint32_t dst_dt, const_bits;
    int32_t ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

struct AsmFillPeriodicParams {
    uint32_t total_elems;
    uint32_t dst_dt, period;
    int32_t ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

struct AsmAffineParams {
    uint32_t total_elems;
    uint32_t dst_dt, src_dt;
    int32_t ndim, is_contig;
    int64_t src_base_off;
    int32_t shape[6];
    int32_t src_strides[6];
    int64_t dst_strides[6];
};

struct AsmBlockRepeatParams {
    uint32_t total_elems;
    uint32_t dst_dt;
    int32_t ndim, is_contig;
    int32_t shape[6];
    int32_t core_shape[6];
    int32_t reps[6];
    int64_t core_strides[6];
    int64_t dst_strides[6];
};

struct RunEntry {
    uint32_t cursor_start;
    uint32_t rlen;
    uint64_t src_byte_off;
    uint32_t src_kind;
    uint32_t src_dt;
};

struct AsmRunsParams {
    uint32_t total_elems;
    uint32_t dst_dt;
    int32_t ndim, is_contig, n_runs;
    uint32_t runs_base;
    int32_t shape[6];
    int64_t dst_strides[6];
};

struct GatherPoolEntry {
    uint64_t src_byte_off;
    int32_t  base_idx;
    uint32_t src_kind;
    uint32_t src_dt;
    uint32_t pad0;
};

struct AsmGatherParams {
    uint32_t total_elems;
    uint32_t dst_dt;
    uint64_t const_byte_off;
    int32_t ndim, is_contig, n_const, n_pool;
    uint32_t pool_base, _pad0;
    int32_t shape[6];
    int64_t dst_strides[6];
};

// Global Metal 4 Context

struct MetalGlobal {
    std::mutex init_mtx;
    bool initialized = false;
    bool ok = false;
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos;

    id<MTLComputePipelineState> p_pad_u8 = nil;
    id<MTLComputePipelineState> p_pad_u8_v4 = nil;
    id<MTLComputePipelineState> p_pad_u16 = nil;
    id<MTLComputePipelineState> p_pad_u16_v4 = nil;
    id<MTLComputePipelineState> p_mpp[6][3] = {};
    id<MTLComputePipelineState> p_conv_gen_u8 = nil;
    id<MTLComputePipelineState> p_conv_gen_u16 = nil;
    id<MTLComputePipelineState> p_dw_u8 = nil;
    id<MTLComputePipelineState> p_dw_u8_v4 = nil;
    id<MTLComputePipelineState> p_maxpool = nil;
    id<MTLComputePipelineState> p_maxpool_v4 = nil;
    id<MTLComputePipelineState> p_yuv = nil;
    id<MTLComputePipelineState> p_fma_off = nil;
    id<MTLComputePipelineState> p_fma_stats = nil;
    id<MTLComputePipelineState> p_fma_binop = nil;
    id<MTLComputePipelineState> p_fma_idrc = nil;
    id<MTLComputePipelineState> p_fma_out = nil;
    id<MTLComputePipelineState> p_pack = nil;
    id<MTLComputePipelineState> p_unpack = nil;
    id<MTLComputePipelineState> p_area_resize = nil;
    id<MTLComputePipelineState> p_bilinear_resize = nil;
    id<MTLComputePipelineState> p_affine = nil;
    id<MTLComputePipelineState> p_memcpy_u4 = nil;
    id<MTLComputePipelineState> p_asm_affine_3d = nil;
    id<MTLComputePipelineState> p_asm_fill_3d = nil;
    id<MTLComputePipelineState> p_asm_copy = nil;
    id<MTLComputePipelineState> p_asm_fill_scalar = nil;
    id<MTLComputePipelineState> p_asm_fill_periodic = nil;
    id<MTLComputePipelineState> p_asm_affine = nil;
    id<MTLComputePipelineState> p_asm_block_repeat = nil;
    id<MTLComputePipelineState> p_asm_runs = nil;
    id<MTLComputePipelineState> p_asm_gather = nil;

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:@(name)];
        if (!fn) {
            std::fprintf(stderr, "[axjoint_metal] Missing kernel function: %s\n", name);
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "[axjoint_metal] PSO error for %s: %s\n", name,
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nil;
        }
        psos[name] = pso;
        return pso;
    }

    bool ensure_init() {
        std::lock_guard<std::mutex> lk(init_mtx);
        if (initialized) return ok;
        initialized = true;
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) return false;
            queue = [device newCommandQueue];
            if (!queue) return false;

            NSError* err = nil;
            const char* env_path = std::getenv("AXJOINT_METALLIB_PATH");
            if (env_path != nullptr && env_path[0] != '\0') {
                library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(env_path)]
                                              error:&err];
                if (!library) {
                    std::fprintf(stderr,
                                 "[axjoint_metal] Failed to load AXJOINT_METALLIB_PATH=%s: %s\n",
                                 env_path,
                                 err ? err.localizedDescription.UTF8String : "unknown");
                    return false;
                }
            } else if (axjoint::metal::kEmbeddedMetallibSize > 0u) {
                dispatch_data_t data = dispatch_data_create(
                    axjoint::metal::kEmbeddedMetallibData,
                    axjoint::metal::kEmbeddedMetallibSize,
                    nullptr,
                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                library = [device newLibraryWithData:data error:&err];
#if !__has_feature(objc_arc)
                if (data != nullptr) {
                    dispatch_release(data);
                }
#endif
            }
            if (!library) {
                Dl_info info{};
                std::string lib_path = "ax620a_kernels.metallib";
                if (dladdr((void*)&align64, &info) && info.dli_fname) {
                    std::string p(info.dli_fname);
                    size_t slash = p.find_last_of('/');
                    if (slash != std::string::npos) {
                        lib_path = p.substr(0, slash + 1) + "ax620a_kernels.metallib";
                    }
                }
                library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(lib_path.c_str())]
                                              error:&err];
                if (!library) {
                    std::fprintf(stderr, "[axjoint_metal] Failed to load %s: %s\n",
                                 lib_path.c_str(),
                                 err ? err.localizedDescription.UTF8String : "unknown");
                    return false;
                }
            }

            bool all_ok = true;
            auto load = [&](id<MTLComputePipelineState> __strong& dst, const char* name) {
                dst = make_pso(name);
                if (!dst) all_ok = false;
            };

            load(p_pad_u8,     "k_pad_extract_u8");
            load(p_pad_u8_v4,  "k_pad_extract_u8_v4");
            load(p_pad_u16,    "k_pad_split_u16");
            load(p_pad_u16_v4, "k_pad_split_u16_v4");

            const char* mpp_names[6] = {
                "mpp_3x3_s11", "mpp_3x3_s22", "mpp_3x3_s33",
                "mpp_3x3_s31", "mpp_3x3_s13", "mpp_1x1_s11"
            };
            const char* mode_sfx[3] = {"_m0", "_m1", "_m2"};
            for (int k = 0; k < 6; ++k) {
                for (int m = 0; m < 3; ++m) {
                    std::string fn = std::string(mpp_names[k]) + mode_sfx[m];
                    load(p_mpp[k][m], fn.c_str());
                }
            }

            load(p_conv_gen_u8,       "k_conv_generic_u8");
            load(p_conv_gen_u16,      "k_conv_generic_u16");
            load(p_dw_u8,             "k_conv_dw_u8");
            load(p_dw_u8_v4,          "k_conv_dw_u8_v4");
            load(p_maxpool,           "k_maxpool_u8");
            load(p_maxpool_v4,        "k_maxpool_u8_v4");
            load(p_yuv,               "k_yuv_ccm");
            load(p_fma_off,           "k_fma_sub_off");
            load(p_fma_stats,         "k_fma_stats");
            load(p_fma_binop,         "k_fma_binop");
            load(p_fma_idrc,          "k_fma_idrc");
            load(p_fma_out,           "k_fma_out");
            load(p_pack,              "k_pack");
            load(p_unpack,            "k_unpack");
            load(p_area_resize,       "k_area_resize");
            load(p_bilinear_resize,   "k_bilinear_resize");
            load(p_affine,            "k_affine");
            load(p_memcpy_u4,         "k_memcpy_u4");
            load(p_asm_affine_3d,     "k_asm_affine_3d");
            load(p_asm_fill_3d,       "k_asm_fill_3d");
            load(p_asm_copy,          "k_asm_copy_flat_to_strided");
            load(p_asm_fill_scalar,   "k_asm_fill_scalar_nd");
            load(p_asm_fill_periodic, "k_asm_fill_periodic_nd");
            load(p_asm_affine,        "k_asm_affine_nd");
            load(p_asm_block_repeat,  "k_asm_block_repeat_nd");
            load(p_asm_runs,          "k_asm_runs_1d");
            load(p_asm_gather,        "k_asm_gather");

            ok = all_ok;
            return ok;
        }
    }
};

static MetalGlobal& mtl_global() {
    static MetalGlobal g;
    return g;
}

static inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint64_t n) {
    if (n == 0) return;
    NSUInteger tg = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
    if (tg == 0) tg = 64;
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg, (NSUInteger)n), 1, 1)];
}

static inline void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gx, uint32_t gy) {
    if (gx == 0 || gy == 0) return;
    NSUInteger tx = std::min<NSUInteger>(32, gx);
    NSUInteger ty = std::min<NSUInteger>(std::max<NSUInteger>(1, 256 / tx), gy);
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
}

static inline void dispatch_3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                               uint32_t gx, uint32_t gy, uint32_t gz) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    NSUInteger tx = std::min<NSUInteger>(32, gx);
    NSUInteger ty = std::min<NSUInteger>(std::max<NSUInteger>(1, 256 / tx), gy);
    NSUInteger tz = std::min<NSUInteger>(std::max<NSUInteger>(1, 256 / (tx * ty)), gz);
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

static inline bool is_contiguous_view(int ndim, const int32_t* shape, const int64_t* strides) {
    int64_t expected = 1;
    for (int d = ndim - 1; d >= 0; --d) {
        if (shape[d] > 1 && strides[d] != expected) return false;
        expected *= shape[d];
    }
    return true;
}

// Squeeze size-1 dims and coalesce adjacent contiguous dims on host.
static int coalesce_affine_dims(int ndim, const int32_t* shape, const int64_t* s_str, const int64_t* d_str,
                                int32_t* o_sh, int64_t* o_ss, int64_t* o_ds) {
    int k = 0;
    for (int d = 0; d < ndim; ++d) {
        if (shape[d] <= 1) continue;
        if (k > 0 && o_ss[k - 1] == s_str[d] * shape[d] && o_ds[k - 1] == d_str[d] * shape[d]) {
            o_sh[k - 1] *= shape[d];
            o_ss[k - 1] = s_str[d];
            o_ds[k - 1] = d_str[d];
        } else {
            o_sh[k] = shape[d];
            o_ss[k] = s_str[d];
            o_ds[k] = d_str[d];
            ++k;
        }
    }
    if (k == 0) {
        o_sh[0] = 1; o_ss[0] = 0; o_ds[0] = 0;
        k = 1;
    }
    return k;
}

static int coalesce_fill_dims(int ndim, const int32_t* shape, const int64_t* d_str,
                              int32_t* o_sh, int64_t* o_ds) {
    int k = 0;
    for (int d = 0; d < ndim; ++d) {
        if (shape[d] <= 1) continue;
        if (k > 0 && o_ds[k - 1] == d_str[d] * shape[d]) {
            o_sh[k - 1] *= shape[d];
            o_ds[k - 1] = d_str[d];
        } else {
            o_sh[k] = shape[d];
            o_ds[k] = d_str[d];
            ++k;
        }
    }
    if (k == 0) { o_sh[0] = 1; o_ds[0] = 0; k = 1; }
    return k;
}

// Per-Execution GPU Context

struct MetalExecCtx {
    id<MTLBuffer> input_buf   = nil;
    id<MTLBuffer> arena_buf   = nil;
    id<MTLBuffer> output_buf  = nil;
    id<MTLBuffer> scratch_buf = nil;
};

struct BufRef {
    id<MTLBuffer> buf = nil;
    size_t        off = 0;
};

struct MetalModelImpl {
    FileHeader              hdr{};
    std::vector<OpDesc>     ops;
    std::vector<OutputDesc> outputs;
    std::vector<AsmNode>    asm_nodes;
    std::vector<BlobDesc>   blobs;
    std::vector<char>       strings;
    std::vector<int32_t>    i32_aux;
    std::vector<float>      f32_aux;

    id<MTLBuffer> blob_buf     = nil;
    id<MTLBuffer> f32_aux_buf  = nil;
    id<MTLBuffer> hwio_buf     = nil;
    id<MTLBuffer> asm_runs_buf = nil;
    id<MTLBuffer> asm_pool_buf = nil;
    std::vector<size_t>   op_hwio_off;
    std::vector<uint32_t> asm_runs_base;
    std::vector<uint32_t> asm_pool_base;

    std::vector<size_t>  in_byte_offs;
    size_t               total_in_bytes = 64;

    std::vector<int32_t> slot_arena_idx;
    std::vector<size_t>  arena_buf_sizes;
    std::vector<size_t>  arena_byte_offs;
    size_t               total_arena_bytes = 64;

    std::vector<size_t>  out_byte_offs;
    std::vector<bool>    out_direct_view;
    size_t               total_out_bytes = 64;

    size_t scr_asm_off[4]  = {};
    std::vector<size_t> scr_asm_core;
    size_t scr_pad_hi      = 0;
    size_t scr_pad_lo      = 0;
    size_t scr_acc_hi      = 0;
    size_t scr_pre_pool    = 0;
    size_t scr_fma_off[12] = {};
    size_t total_scratch_bytes = 64;

    std::mutex ctx_mtx;
    std::vector<std::unique_ptr<MetalExecCtx>> ctx_pool;

    const char* str_at(uint32_t off) const { return strings.data() + off; }

    BufRef slot_ref(const MetalExecCtx& ctx, int slot) const {
        if ((uint32_t)slot < hdr.num_inputs) return {ctx.input_buf, in_byte_offs[slot]};
        return {ctx.arena_buf, arena_byte_offs[slot_arena_idx[slot]]};
    }

    uint32_t slot_kind(int slot) const { return ((uint32_t)slot < hdr.num_inputs) ? 0u : 1u; }

    size_t slot_byte_off(int slot) const {
        if ((uint32_t)slot < hdr.num_inputs) return in_byte_offs[slot];
        return arena_byte_offs[slot_arena_idx[slot]];
    }

    std::unique_ptr<MetalExecCtx> acquire_ctx() {
        std::lock_guard<std::mutex> lk(ctx_mtx);
        if (!ctx_pool.empty()) {
            auto c = std::move(ctx_pool.back());
            ctx_pool.pop_back();
            return c;
        }
        id<MTLDevice> dev = mtl_global().device;
        auto c = std::make_unique<MetalExecCtx>();
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        c->input_buf   = [dev newBufferWithLength:std::max<size_t>(total_in_bytes, 64) options:opts];
        c->arena_buf   = [dev newBufferWithLength:std::max<size_t>(total_arena_bytes, 64) options:opts];
        c->output_buf  = [dev newBufferWithLength:std::max<size_t>(total_out_bytes, 64) options:opts];
        c->scratch_buf = [dev newBufferWithLength:std::max<size_t>(total_scratch_bytes, 64) options:opts];
        return c;
    }

    void release_ctx(std::unique_ptr<MetalExecCtx> c) {
        std::lock_guard<std::mutex> lk(ctx_mtx);
        ctx_pool.push_back(std::move(c));
    }
};

// GPU AsmNode encoder (16-byte contiguous copy and 1D/2D/3D coalesced paths)

static void encode_affine_dispatch(id<MTLComputeCommandEncoder> enc,
                                   BufRef sref, uint32_t src_dt, int64_t src_base, const int64_t* src_strides,
                                   BufRef dst, uint32_t dst_dt, const int64_t* dst_strides,
                                   int ndim, const int32_t* shape, uint64_t total_elems) {
    auto& G = mtl_global();
    int32_t c_sh[6]; int64_t c_ss[6], c_ds[6];
    int ck = coalesce_affine_dims(ndim, shape, src_strides, dst_strides, c_sh, c_ss, c_ds);

    // 16-byte vectorized contiguous copy when same dtype and 16-byte aligned.
    if (ck == 1 && c_ss[0] == 1 && c_ds[0] == 1 && src_dt == dst_dt) {
        size_t bpe = DtypeBytes(dst_dt);
        size_t s_off_b = sref.off + (size_t)src_base * bpe;
        size_t d_off_b = dst.off;
        size_t n_bytes = (size_t)total_elems * bpe;
        if ((s_off_b & 15u) == 0 && (d_off_b & 15u) == 0 && (n_bytes & 15u) == 0 && n_bytes >= 64) {
            uint32_t n_u4 = (uint32_t)(n_bytes >> 4);
            [enc setBuffer:sref.buf offset:s_off_b atIndex:0];
            [enc setBuffer:dst.buf  offset:d_off_b atIndex:1];
            [enc setBytes:&n_u4 length:sizeof(n_u4) atIndex:2];
            dispatch_1d(enc, G.p_memcpy_u4, n_u4);
            return;
        }
    }

    // Division-free 1D/2D/3D path.
    if (ck <= 3) {
        AsmAffine3DParams p{};
        p.dst_dt = dst_dt; p.src_dt = src_dt; p.src_base = src_base;
        if (ck == 1) {
            p.d0 = 1; p.d1 = 1; p.d2 = (uint32_t)c_sh[0];
            p.s0 = 0; p.s1 = 0; p.s2 = c_ss[0];
            p.o0 = 0; p.o1 = 0; p.o2 = c_ds[0];
        } else if (ck == 2) {
            p.d0 = 1; p.d1 = (uint32_t)c_sh[0]; p.d2 = (uint32_t)c_sh[1];
            p.s0 = 0; p.s1 = c_ss[0]; p.s2 = c_ss[1];
            p.o0 = 0; p.o1 = c_ds[0]; p.o2 = c_ds[1];
        } else {
            p.d0 = (uint32_t)c_sh[0]; p.d1 = (uint32_t)c_sh[1]; p.d2 = (uint32_t)c_sh[2];
            p.s0 = c_ss[0]; p.s1 = c_ss[1]; p.s2 = c_ss[2];
            p.o0 = c_ds[0]; p.o1 = c_ds[1]; p.o2 = c_ds[2];
        }
        [enc setBuffer:sref.buf offset:sref.off atIndex:0];
        [enc setBuffer:dst.buf  offset:dst.off  atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_3d(enc, G.p_asm_affine_3d, p.d2, p.d1, p.d0);
        return;
    }

    // General <=6D (32-bit uint loop)
    AsmAffineParams p{};
    p.total_elems = (uint32_t)total_elems;
    p.dst_dt = dst_dt; p.src_dt = src_dt;
    p.ndim = ck;
    p.is_contig = is_contiguous_view(ck, c_sh, c_ds) ? 1 : 0;
    p.src_base_off = src_base;
    for (int d = 0; d < 6; ++d) {
        p.shape[d]       = (d < ck) ? c_sh[d] : 1;
        p.src_strides[d] = (d < ck) ? (int32_t)c_ss[d] : 0;
        p.dst_strides[d] = (d < ck) ? c_ds[d] : 0;
    }
    [enc setBuffer:sref.buf offset:sref.off atIndex:0];
    [enc setBuffer:dst.buf  offset:dst.off  atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_1d(enc, G.p_asm_affine, total_elems);
}

static void encode_fill_dispatch(id<MTLComputeCommandEncoder> enc,
                                 BufRef dst, uint32_t dst_dt, uint32_t const_bits,
                                 int ndim, const int32_t* shape, const int64_t* dst_strides, uint64_t total_elems) {
    auto& G = mtl_global();
    int32_t c_sh[6]; int64_t c_ds[6];
    int ck = coalesce_fill_dims(ndim, shape, dst_strides, c_sh, c_ds);
    if (ck <= 3) {
        AsmFill3DParams p{};
        p.dst_dt = dst_dt; p.const_bits = const_bits;
        if (ck == 1) {
            p.d0 = 1; p.d1 = 1; p.d2 = (uint32_t)c_sh[0];
            p.o0 = 0; p.o1 = 0; p.o2 = c_ds[0];
        } else if (ck == 2) {
            p.d0 = 1; p.d1 = (uint32_t)c_sh[0]; p.d2 = (uint32_t)c_sh[1];
            p.o0 = 0; p.o1 = c_ds[0]; p.o2 = c_ds[1];
        } else {
            p.d0 = (uint32_t)c_sh[0]; p.d1 = (uint32_t)c_sh[1]; p.d2 = (uint32_t)c_sh[2];
            p.o0 = c_ds[0]; p.o1 = c_ds[1]; p.o2 = c_ds[2];
        }
        [enc setBuffer:dst.buf offset:dst.off atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        dispatch_3d(enc, G.p_asm_fill_3d, p.d2, p.d1, p.d0);
        return;
    }
    AsmFillScalarParams p{};
    p.total_elems = (uint32_t)total_elems; p.dst_dt = dst_dt; p.const_bits = const_bits;
    p.ndim = ck; p.is_contig = is_contiguous_view(ck, c_sh, c_ds) ? 1 : 0;
    for (int d = 0; d < 6; ++d) { p.shape[d] = (d < ck) ? c_sh[d] : 1; p.dst_strides[d] = (d < ck) ? c_ds[d] : 0; }
    [enc setBuffer:dst.buf offset:dst.off atIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    dispatch_1d(enc, G.p_asm_fill_scalar, total_elems);
}

static void encode_asm_into(const MetalModelImpl& m, const MetalExecCtx& ctx,
                            id<MTLComputeCommandEncoder> enc,
                            int32_t node_idx, BufRef dst, const int64_t* dst_strides,
                            int repeat_depth = 0) {
    const AsmNode& nd = m.asm_nodes[node_idx];
    const uint32_t dst_dt = nd.dst_dtype;
    const size_t dst_bpe = DtypeBytes(dst_dt);
    const int ndim = nd.ndim;
    const bool contig = is_contiguous_view(ndim, nd.shape, dst_strides);
    auto& G = mtl_global();

    switch (nd.kind) {
        case kAsmDirectView: {
            int slot = nd.src_slot;
            uint32_t src_dt = m.ops[slot].out_dtype;
            BufRef sref = m.slot_ref(ctx, slot);
            int64_t s_strides[6] = {};
            s_strides[ndim - 1] = 1;
            for (int d = ndim - 2; d >= 0; --d) s_strides[d] = s_strides[d + 1] * nd.shape[d + 1];
            encode_affine_dispatch(enc, sref, src_dt, nd.param0, s_strides,
                                   dst, dst_dt, dst_strides, ndim, nd.shape, nd.total_elems);
            break;
        }
        case kAsmFillScalar: {
            encode_fill_dispatch(enc, dst, dst_dt, nd.const_bits, ndim, nd.shape, dst_strides, nd.total_elems);
            break;
        }
        case kAsmFillPeriodic: {
            AsmFillPeriodicParams p{};
            p.total_elems = (uint32_t)nd.total_elems;
            p.dst_dt = dst_dt; p.period = (uint32_t)nd.param0;
            p.ndim = ndim; p.is_contig = contig ? 1 : 0;
            for (int d = 0; d < 6; ++d) { p.shape[d] = nd.shape[d]; p.dst_strides[d] = dst_strides[d]; }
            [enc setBuffer:m.blob_buf offset:(size_t)m.blobs[nd.blob_id].offset atIndex:0];
            [enc setBuffer:dst.buf offset:dst.off atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            dispatch_1d(enc, G.p_asm_fill_periodic, nd.total_elems);
            break;
        }
        case kAsmFillBlob: {
            BufRef sref = {m.blob_buf, (size_t)m.blobs[nd.blob_id].offset};
            int64_t s_strides[6] = {};
            s_strides[ndim - 1] = 1;
            for (int d = ndim - 2; d >= 0; --d) s_strides[d] = s_strides[d + 1] * nd.shape[d + 1];
            encode_affine_dispatch(enc, sref, dst_dt, 0, s_strides,
                                   dst, dst_dt, dst_strides, ndim, nd.shape, nd.total_elems);
            break;
        }
        case kAsmAffineNd: {
            int slot = nd.src_slot;
            uint32_t src_dt = m.ops[slot].out_dtype;
            BufRef sref = m.slot_ref(ctx, slot);
            const int32_t* sstr32 = m.i32_aux.data() + nd.aux_idx;
            int64_t s_strides[6] = {};
            for (int d = 0; d < ndim; ++d) s_strides[d] = sstr32[d];
            encode_affine_dispatch(enc, sref, src_dt, nd.param0, s_strides,
                                   dst, dst_dt, dst_strides, ndim, nd.shape, nd.total_elems);
            break;
        }
        case kAsmPadNd: {
            encode_fill_dispatch(enc, dst, dst_dt, nd.const_bits, ndim, nd.shape, dst_strides, nd.total_elems);
            const int32_t* lo = m.i32_aux.data() + nd.aux_idx;
            int64_t off_el = 0;
            for (int d = 0; d < ndim; ++d) off_el += (int64_t)lo[d] * dst_strides[d];
            BufRef child_dst = {dst.buf, dst.off + (size_t)off_el * dst_bpe};
            encode_asm_into(m, ctx, enc, nd.src_slot, child_dst, dst_strides, repeat_depth);
            break;
        }
        case kAsmSplitAxis: {
            int ax = nd.src_slot;
            int nc = nd.param0;
            const int32_t* triples = m.i32_aux.data() + nd.aux_idx;
            int64_t ax_stride_b = dst_strides[ax] * (int64_t)dst_bpe;
            for (int c = 0; c < nc; ++c) {
                int32_t child = triples[3 * c + 0];
                int32_t s0    = triples[3 * c + 1];
                BufRef child_dst = {dst.buf, dst.off + (size_t)((int64_t)s0 * ax_stride_b)};
                encode_asm_into(m, ctx, enc, child, child_dst, dst_strides, repeat_depth);
            }
            break;
        }
        case kAsmBlockRepeat: {
            int32_t child = nd.src_slot;
            const AsmNode& cnd = m.asm_nodes[child];
            const int32_t* reps = m.i32_aux.data() + nd.aux_idx;
            int64_t c_strides[6] = {};
            c_strides[ndim - 1] = 1;
            for (int d = ndim - 2; d >= 0; --d) c_strides[d] = c_strides[d + 1] * cnd.shape[d + 1];

            BufRef core_ref = {ctx.scratch_buf, m.scr_asm_core[(size_t)repeat_depth]};
            encode_asm_into(m, ctx, enc, child, core_ref, c_strides, repeat_depth + 1);

            AsmBlockRepeatParams p{};
            p.total_elems = (uint32_t)nd.total_elems;
            p.dst_dt = dst_dt; p.ndim = ndim; p.is_contig = contig ? 1 : 0;
            for (int d = 0; d < 6; ++d) {
                p.shape[d] = nd.shape[d];
                p.core_shape[d] = cnd.shape[d];
                p.reps[d] = (d < ndim) ? reps[d] : 1;
                p.core_strides[d] = c_strides[d];
                p.dst_strides[d] = dst_strides[d];
            }
            [enc setBuffer:core_ref.buf offset:core_ref.off atIndex:0];
            [enc setBuffer:dst.buf      offset:dst.off      atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            dispatch_1d(enc, G.p_asm_block_repeat, nd.total_elems);
            break;
        }
        case kAsmRuns1d: {
            const int n_runs = nd.param0;
            AsmRunsParams p{};
            p.total_elems = (uint32_t)nd.total_elems;
            p.dst_dt = dst_dt; p.ndim = ndim; p.is_contig = contig ? 1 : 0; p.n_runs = n_runs;
            p.runs_base = m.asm_runs_base[node_idx];
            for (int d = 0; d < 6; ++d) { p.shape[d] = nd.shape[d]; p.dst_strides[d] = dst_strides[d]; }
            [enc setBuffer:ctx.input_buf  offset:0 atIndex:0];
            [enc setBuffer:ctx.arena_buf  offset:0 atIndex:1];
            [enc setBuffer:m.asm_runs_buf offset:0 atIndex:2];
            [enc setBuffer:dst.buf        offset:dst.off atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            dispatch_1d(enc, G.p_asm_runs, nd.total_elems);
            break;
        }
        case kAsmGather: {
            const int n_const = nd.src_slot;
            const int n_pool  = nd.param0;
            AsmGatherParams p{};
            p.total_elems = (uint32_t)nd.total_elems;
            p.dst_dt = dst_dt;
            p.const_byte_off = (nd.blob_id >= 0) ? m.blobs[nd.blob_id].offset : 0;
            p.ndim = ndim; p.is_contig = contig ? 1 : 0; p.n_const = n_const; p.n_pool = n_pool;
            p.pool_base = m.asm_pool_base[node_idx];
            for (int d = 0; d < 6; ++d) { p.shape[d] = nd.shape[d]; p.dst_strides[d] = dst_strides[d]; }
            [enc setBuffer:ctx.input_buf  offset:0 atIndex:0];
            [enc setBuffer:ctx.arena_buf  offset:0 atIndex:1];
            [enc setBuffer:m.blob_buf     offset:0 atIndex:2];
            [enc setBuffer:m.blob_buf     offset:(size_t)m.blobs[nd.blob_id2].offset atIndex:3];
            [enc setBuffer:m.asm_pool_buf offset:0 atIndex:4];
            [enc setBuffer:dst.buf        offset:dst.off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            dispatch_1d(enc, G.p_asm_gather, nd.total_elems);
            break;
        }
        default:
            std::abort();
    }
}

static BufRef encode_asm_root(const MetalModelImpl& m, const MetalExecCtx& ctx,
                              id<MTLComputeCommandEncoder> enc,
                              int32_t node_idx, int scratch_slot) {
    const AsmNode& nd = m.asm_nodes[node_idx];
    if (nd.kind == kAsmDirectView) {
        int slot = nd.src_slot;
        if (m.ops[slot].out_dtype == nd.dst_dtype) {
            BufRef r = m.slot_ref(ctx, slot);
            r.off += (size_t)nd.param0 * DtypeBytes(nd.dst_dtype);
            return r;
        }
    }
    BufRef dst = {ctx.scratch_buf, m.scr_asm_off[scratch_slot]};
    int64_t strides[6] = {};
    strides[nd.ndim - 1] = 1;
    for (int d = nd.ndim - 2; d >= 0; --d) strides[d] = strides[d + 1] * nd.shape[d + 1];
    encode_asm_into(m, ctx, enc, node_idx, dst, strides, 0);
    return dst;
}

// Per-Op GPU Encoders

static void encode_maxpool(id<MTLComputeCommandEncoder> enc, BufRef x, BufRef y,
                           int N, int H, int W, int C, int lp, int pp) {
    auto& G = mtl_global();
    int oh = H / lp, ow = W / pp;
    PoolParams p{N, H, W, C, oh, ow, lp, pp};
    [enc setBuffer:x.buf offset:x.off atIndex:0];
    [enc setBuffer:y.buf offset:y.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    if ((C & 3) == 0 && (x.off & 3) == 0 && (y.off & 3) == 0) {
        dispatch_3d(enc, G.p_maxpool_v4, (uint32_t)(C >> 2), (uint32_t)ow, (uint32_t)(N * oh));
    } else {
        dispatch_3d(enc, G.p_maxpool, (uint32_t)C, (uint32_t)ow, (uint32_t)(N * oh));
    }
}

static int mpp_shape_idx(int kh, int kw, int sh, int sw, int& tw, int& th) {
    if (kh == 3 && kw == 3) {
        tw = 16; th = 4;
        if (sh == 1 && sw == 1) return 0;
        if (sh == 2 && sw == 2) return 1;
        if (sh == 3 && sw == 3) return 2;
        if (sh == 3 && sw == 1) return 3;
        if (sh == 1 && sw == 3) return 4;
    } else if (kh == 1 && kw == 1 && sh == 1 && sw == 1) {
        tw = 32; th = 1;
        return 5;
    }
    return -1;
}

static void encode_op_conv(const MetalModelImpl& m, const MetalExecCtx& ctx,
                           id<MTLComputeCommandEncoder> enc, uint32_t op_idx, BufRef final_out) {
    const OpDesc& op = m.ops[op_idx];
    const int in_asm  = op.i[0];
    const int N       = op.i[1], H = op.i[2], W = op.i[3], C = op.i[4];
    const int out_ch  = op.i[7];
    const int pre_oh  = op.i[8], pre_ow = op.i[9];
    const int kh      = op.i[10], kw = op.i[11], sh = op.i[12], sw = op.i[13];
    const int pt      = op.i[14], pb = op.i[15], pl = op.i[16], pr = op.i[17];
    const int group   = op.i[18], pv_raw = op.i[19], if_bit = op.i[20];
    const int pm_raw  = op.i[21], out_bit = op.i[22];
    const bool oftr_signed = ((uint64_t)op.l[0] & 1u) != 0u;
    const int ftr_offset0 = (((uint64_t)op.l[0] & 2u) != 0u) ? 1 : 0;
    const int pm      = (pm_raw == 23 && oftr_signed) ? 230 : pm_raw;
    const int lp      = op.i[23], pp = op.i[24];
    const int wlayout = op.i[25];

    BufRef x_ref = encode_asm_root(m, ctx, enc, in_asm, 0);
    const size_t sc_off  = (size_t)m.blobs[op.i[27]].offset;
    const size_t bi_off  = (size_t)m.blobs[op.i[28]].offset;
    const size_t off_off = (size_t)m.blobs[op.i[29]].offset;

    const float qmax = static_cast<float>((1 << out_bit) - 1);
    const bool has_pool = (pm_raw == 20 && (lp > 1 || pp > 1));
    BufRef conv_out = has_pool ? BufRef{ctx.scratch_buf, m.scr_pre_pool} : final_out;
    auto& G = mtl_global();

    // 1. Depthwise Conv (3D vec4)
    if (wlayout == kWeightLayoutDwHwc) {
        const int c_pad16 = (C + 15) & ~15;
        DwParams p{N, H, W, C, c_pad16, pre_oh, pre_ow, kh, kw, sh, sw, pt, pl, pm, (uint32_t)pv_raw, qmax};
        [enc setBuffer:x_ref.buf    offset:x_ref.off atIndex:0];
        [enc setBuffer:m.blob_buf   offset:(size_t)m.blobs[op.i[26]].offset atIndex:1];
        [enc setBuffer:conv_out.buf offset:conv_out.off atIndex:2];
        [enc setBuffer:m.blob_buf   offset:off_off atIndex:3];
        [enc setBuffer:m.blob_buf   offset:sc_off  atIndex:4];
        [enc setBuffer:m.blob_buf   offset:bi_off  atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        if ((C & 3) == 0 && (x_ref.off & 3) == 0 && (conv_out.off & 15) == 0) {
            dispatch_3d(enc, G.p_dw_u8_v4, (uint32_t)(C >> 2), (uint32_t)pre_ow, (uint32_t)(N * pre_oh));
        } else {
            dispatch_3d(enc, G.p_dw_u8, (uint32_t)C, (uint32_t)pre_ow, (uint32_t)(N * pre_oh));
        }
        if (has_pool) encode_maxpool(enc, conv_out, final_out, N, pre_oh, pre_ow, out_ch, lp, pp);
        return;
    }

    const int c_g = C / group;
    const int oc_g = out_ch / group;
    const int oc_g_pad16 = (oc_g + 15) & ~15;
    const size_t grp_hwio_bytes = (size_t)kh * kw * c_g * oc_g;
    const size_t hwio_base = m.op_hwio_off[op_idx];

    int tw = 16, th = 4;
    int sidx = ftr_offset0 ? -1 : mpp_shape_idx(kh, kw, sh, sw, tw, th);

    if (sidx >= 0) {
        const int H_pad = H + pt + pb;
        const int W_pad = W + pl + pr;
        const bool need_pad = (pt > 0 || pb > 0 || pl > 0 || pr > 0);
        const bool flatten_1x1 = (sidx == 5 && !need_pad && (int64_t)N * pre_oh * pre_ow <= 65535LL * 32);

        for (int g = 0; g < group; ++g) {
            const size_t w_g_off   = hwio_base + (size_t)g * grp_hwio_bytes;
            const size_t sc_g_off  = sc_off + (size_t)g * oc_g_pad16 * 4;
            const size_t bi_g_off  = bi_off + (size_t)g * oc_g_pad16 * 4;
            const size_t off_g_off = off_off + (size_t)g * oc_g_pad16 * (if_bit == 8 ? 4 : 8);

            int eff_N = flatten_1x1 ? 1 : N;
            int eff_H = flatten_1x1 ? 1 : H_pad;
            int eff_W = flatten_1x1 ? (N * pre_oh * pre_ow) : W_pad;
            int eff_OH = flatten_1x1 ? 1 : pre_oh;
            int eff_OW = flatten_1x1 ? (N * pre_oh * pre_ow) : pre_ow;

            MppConvParams cp{eff_N, eff_H, eff_W, c_g, eff_OH, eff_OW, oc_g, out_ch, g * oc_g, pm, qmax};
            MTLSize grid = MTLSizeMake(
                (NSUInteger)((oc_g + 31) / 32),
                (NSUInteger)((eff_OW + tw - 1) / tw),
                (NSUInteger)(eff_N * ((eff_OH + th - 1) / th)));
            MTLSize tgsz = MTLSizeMake(128, 1, 1);

            if (if_bit == 8) {
                BufRef mpp_x = x_ref;
                if (need_pad || group > 1) {
                    PadExtractParams pp_p{N, H, W, C, H_pad, W_pad, c_g, g * c_g, pt, pl, (uint32_t)pv_raw};
                    mpp_x = {ctx.scratch_buf, m.scr_pad_hi};
                    [enc setBuffer:x_ref.buf offset:x_ref.off atIndex:0];
                    [enc setBuffer:mpp_x.buf offset:mpp_x.off atIndex:1];
                    [enc setBytes:&pp_p length:sizeof(pp_p) atIndex:2];
                    if ((c_g & 3) == 0 && (C & 3) == 0 && ((g * c_g) & 3) == 0 && (x_ref.off & 3) == 0) {
                        dispatch_3d(enc, G.p_pad_u8_v4, (uint32_t)(c_g >> 2), (uint32_t)W_pad, (uint32_t)(N * H_pad));
                    } else {
                        dispatch_3d(enc, G.p_pad_u8, (uint32_t)c_g, (uint32_t)W_pad, (uint32_t)(N * H_pad));
                    }
                }
                [enc setComputePipelineState:G.p_mpp[sidx][0]];
                [enc setBuffer:mpp_x.buf       offset:mpp_x.off    atIndex:0];
                [enc setBuffer:m.hwio_buf      offset:w_g_off      atIndex:1];
                [enc setBuffer:conv_out.buf    offset:conv_out.off atIndex:2];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:3];
                [enc setBuffer:m.blob_buf      offset:sc_g_off     atIndex:4];
                [enc setBuffer:m.blob_buf      offset:bi_g_off     atIndex:5];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_acc_hi atIndex:6];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:7];
                [enc setBytes:&cp length:sizeof(cp) atIndex:8];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
            } else {
                PadExtractParams pp_p{N, H, W, C, H_pad, W_pad, c_g, g * c_g, pt, pl, (uint32_t)pv_raw};
                [enc setBuffer:x_ref.buf       offset:x_ref.off   atIndex:0];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_pad_hi atIndex:1];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_pad_lo atIndex:2];
                [enc setBytes:&pp_p length:sizeof(pp_p) atIndex:3];
                if ((c_g & 3) == 0 && (C & 3) == 0 && ((g * c_g) & 3) == 0 && (x_ref.off & 7) == 0) {
                    dispatch_3d(enc, G.p_pad_u16_v4, (uint32_t)(c_g >> 2), (uint32_t)W_pad, (uint32_t)(N * H_pad));
                } else {
                    dispatch_3d(enc, G.p_pad_u16, (uint32_t)c_g, (uint32_t)W_pad, (uint32_t)(N * H_pad));
                }

                [enc setComputePipelineState:G.p_mpp[sidx][1]];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_pad_hi atIndex:0];
                [enc setBuffer:m.hwio_buf      offset:w_g_off      atIndex:1];
                [enc setBuffer:conv_out.buf    offset:conv_out.off atIndex:2];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:3];
                [enc setBuffer:m.blob_buf      offset:sc_g_off     atIndex:4];
                [enc setBuffer:m.blob_buf      offset:bi_g_off     atIndex:5];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_acc_hi atIndex:6];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:7];
                [enc setBytes:&cp length:sizeof(cp) atIndex:8];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];

                [enc setComputePipelineState:G.p_mpp[sidx][2]];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_pad_lo atIndex:0];
                [enc setBuffer:m.hwio_buf      offset:w_g_off      atIndex:1];
                [enc setBuffer:conv_out.buf    offset:conv_out.off atIndex:2];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:3];
                [enc setBuffer:m.blob_buf      offset:sc_g_off     atIndex:4];
                [enc setBuffer:m.blob_buf      offset:bi_g_off     atIndex:5];
                [enc setBuffer:ctx.scratch_buf offset:m.scr_acc_hi atIndex:6];
                [enc setBuffer:m.blob_buf      offset:off_g_off    atIndex:7];
                [enc setBytes:&cp length:sizeof(cp) atIndex:8];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
            }
        }
    } else {
        for (int g = 0; g < group; ++g) {
            const size_t w_g_off   = hwio_base + (size_t)g * grp_hwio_bytes;
            const size_t sc_g_off  = sc_off + (size_t)g * oc_g_pad16 * 4;
            const size_t bi_g_off  = bi_off + (size_t)g * oc_g_pad16 * 4;
            const size_t off_g_off = off_off + (size_t)g * oc_g_pad16 * (if_bit == 8 ? 4 : 8);
            GenericConvParams gp{N, H, W, C, pre_oh, pre_ow, oc_g, out_ch, c_g, g * c_g, g * oc_g,
                                 kh, kw, sh, sw, pt, pl, pm, ftr_offset0, (uint32_t)pv_raw, qmax};
            [enc setBuffer:x_ref.buf    offset:x_ref.off    atIndex:0];
            [enc setBuffer:m.hwio_buf   offset:w_g_off      atIndex:1];
            [enc setBuffer:conv_out.buf offset:conv_out.off atIndex:2];
            [enc setBuffer:m.blob_buf   offset:off_g_off    atIndex:3];
            [enc setBuffer:m.blob_buf   offset:sc_g_off     atIndex:4];
            [enc setBuffer:m.blob_buf   offset:bi_g_off     atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            dispatch_3d(enc, (if_bit == 8) ? G.p_conv_gen_u8 : G.p_conv_gen_u16,
                        (uint32_t)oc_g, (uint32_t)pre_ow, (uint32_t)(N * pre_oh));
        }
    }

    if (has_pool) {
        encode_maxpool(enc, conv_out, final_out, N, pre_oh, pre_ow, out_ch, lp, pp);
    }
}

static void encode_op_yuv_ccm(const MetalModelImpl& m, const MetalExecCtx& ctx,
                              id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef y_ref  = encode_asm_root(m, ctx, enc, op.i[0], 0);
    BufRef uv_ref = encode_asm_root(m, ctx, enc, op.i[1], 1);
    YuvParams p{};
    p.H = op.i[2]; p.W = op.i[3]; p.fmt = op.i[4];
    p.shift = (op.i[21] > 0) ? op.i[21] : 12;
    p.qmax = (op.i[22] > 0) ? op.i[22] : 255;
    p.is_u16 = (op.out_dtype == kDtypeU16) ? 1 : 0;
    const int32_t half_round = 1 << (p.shift - 1);
    for (int k = 0; k < 12; ++k) p.M[k] = op.i[5 + k];
    for (int r = 0; r < 4; ++r)  p.O[r] = op.i[17 + r] + half_round;
    [enc setBuffer:y_ref.buf  offset:y_ref.off  atIndex:0];
    [enc setBuffer:uv_ref.buf offset:uv_ref.off atIndex:1];
    [enc setBuffer:dst.buf    offset:dst.off    atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    dispatch_2d(enc, mtl_global().p_yuv, (uint32_t)p.W, (uint32_t)p.H);
}

static void encode_op_fma(const MetalModelImpl& m, const MetalExecCtx& ctx,
                          id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef out) {
    auto& G = mtl_global();
    BufRef ch_refs[4] = {};
    int ch_lens[4] = {};
    const uint64_t fma_flags = (uint64_t)op.l[0];
    const int ftz = (((fma_flags >> 8u) & 1u) != 0u) ? 1 : 0;

    for (int ci = 0; ci < 4; ++ci) {
        int asm_idx = op.i[ci];
        if (asm_idx < 0) continue;
        BufRef r = encode_asm_root(m, ctx, enc, asm_idx, ci);
        int n = op.i[4 + ci];
        int off_idx = op.i[8 + ci];
        int off_len = op.i[12 + ci];
        int decode_mode = (int)((fma_flags >> (2u * ci)) & 3u);
        if (off_len > 0 || decode_mode != 0 || ftz != 0) {
            BufRef dst = {ctx.scratch_buf, m.scr_fma_off[ci]};
            FmaOffParams p{n, off_len, decode_mode, ftz};
            [enc setBuffer:r.buf         offset:r.off atIndex:0];
            [enc setBuffer:m.f32_aux_buf offset:(off_len > 0 ? (size_t)off_idx * 4 : 0) atIndex:1];
            [enc setBuffer:dst.buf       offset:dst.off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            dispatch_1d(enc, G.p_fma_off, (uint64_t)n);
            r = dst;
        }
        ch_refs[ci] = r;
        ch_lens[ci] = n;
    }

    BufRef stats_ref{};
    int stats_len = 0;
    if (op.i[16]) {
        const int gl = op.i[17], times = op.i[18], do_abs = op.i[19], method = op.i[20], pix_rep = op.i[21];
        float scale_f;
        std::memcpy(&scale_f, &op.i[22], 4);
        stats_len = times * pix_rep;
        stats_ref = {ctx.scratch_buf, m.scr_fma_off[4]};
        FmaStatsParams p{gl, times, do_abs, method, pix_rep, scale_f};
        [enc setBuffer:ch_refs[3].buf offset:ch_refs[3].off atIndex:0];
        [enc setBuffer:stats_ref.buf  offset:stats_ref.off  atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(enc, G.p_fma_stats, (uint64_t)times);
    }

    struct Wire { int right = -1; int c_idx = 0; int c_len = 0; };
    Wire wiring[16];
    int n_wire = op.i[28];
    const int32_t* waux = m.i32_aux.data() + op.i[29];
    for (int k = 0; k < n_wire; ++k) {
        int l = waux[4 * k + 0];
        wiring[l] = {waux[4 * k + 1], waux[4 * k + 2], waux[4 * k + 3]};
    }

    BufRef memo_ref[16] = {};
    int    memo_len[16] = {};
    bool   memo_set[16] = {};
    int    scr_next = 5;

    std::function<std::pair<BufRef, int>(int)> eval_right = [&](int right) -> std::pair<BufRef, int> {
        if (right >= 0 && right < 16 && right != 14 && memo_set[right]) {
            return {memo_ref[right], memo_len[right]};
        }
        std::pair<BufRef, int> res{{nil, 0}, 0};
        if (right >= 0 && right <= 3) {
            res = {ch_refs[right], ch_lens[right]};
        } else if (right == 4) {
            res = {stats_ref, stats_len};
        } else if (right == 6 || right == 7 || right == 11 || right == 12) {
            int la = (right == 6 || right == 7) ? 2 : (right == 11 ? 4 : 6);
            int lb = la + 1;
            Wire wa = wiring[la], wb = wiring[lb];
            bool a_const = (wa.right == 14), b_const = (wb.right == 14);
            BufRef ra{}, rb{};
            int n = 0;
            if (a_const) {
                auto [r, l] = eval_right(wb.right);
                rb = r; n = l;
                ra = {m.f32_aux_buf, (size_t)wa.c_idx * 4};
            } else if (b_const) {
                auto [r, l] = eval_right(wa.right);
                ra = r; n = l;
                rb = {m.f32_aux_buf, (size_t)wb.c_idx * 4};
            } else {
                auto [r1, l1] = eval_right(wa.right);
                auto [r2, l2] = eval_right(wb.right);
                ra = r1; rb = r2; n = std::min(l1, l2);
            }
            BufRef dst = {ctx.scratch_buf, m.scr_fma_off[scr_next++]};
            FmaBinopParams p{n, right, a_const ? 1 : 0, b_const ? 1 : 0, wa.c_len, wb.c_len, ftz};
            [enc setBuffer:ra.buf  offset:ra.off  atIndex:0];
            [enc setBuffer:rb.buf  offset:rb.off  atIndex:1];
            [enc setBuffer:dst.buf offset:dst.off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            dispatch_1d(enc, G.p_fma_binop, (uint64_t)n);
            res = {dst, n};
        } else if (right == 13) {
            auto [xin, n] = eval_right(wiring[8].right);
            BufRef dst = {ctx.scratch_buf, m.scr_fma_off[scr_next++]};
            FmaIdrcParams p{n, op.i[24], op.i[25]};
            [enc setBuffer:xin.buf    offset:xin.off atIndex:0];
            [enc setBuffer:m.blob_buf offset:(size_t)m.blobs[op.i[26]].offset atIndex:1];
            [enc setBuffer:dst.buf    offset:dst.off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            dispatch_1d(enc, G.p_fma_idrc, (uint64_t)n);
            res = {dst, n};
        } else {
            std::abort();
        }
        if (right >= 0 && right < 16 && right != 14) {
            memo_ref[right] = res.first;
            memo_len[right] = res.second;
            memo_set[right] = true;
        }
        return res;
    };

    auto [y_ref, y_len] = eval_right(wiring[0].right);
    const int target_len = (int)op.out_elems;
    const int n_copy = std::min(y_len, target_len);
    FmaOutParams p{n_copy, target_len, op.i[27]};
    [enc setBuffer:y_ref.buf offset:y_ref.off atIndex:0];
    [enc setBuffer:out.buf   offset:out.off   atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_1d(enc, G.p_fma_out, (uint64_t)target_len);
}

static void encode_op_pack(const MetalModelImpl& m, const MetalExecCtx& ctx,
                           id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
    PackParams p{(uint32_t)op.out_elems, op.i[1]};
    [enc setBuffer:x.buf   offset:x.off   atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_1d(enc, mtl_global().p_pack, op.out_elems);
}

static void encode_op_unpack(const MetalModelImpl& m, const MetalExecCtx& ctx,
                             id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
    PackParams p{(uint32_t)op.out_elems, op.i[1]};
    [enc setBuffer:x.buf   offset:x.off   atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_1d(enc, mtl_global().p_unpack, op.out_elems);
}

static void encode_op_area_resize(const MetalModelImpl& m, const MetalExecCtx& ctx,
                                  id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
    int kw = op.i[6], kh = op.i[7];
    int shift = __builtin_ctz((unsigned)kw) + __builtin_ctz((unsigned)kh);
    int64_t bias = (int64_t(1) << shift) >> 1;
    AreaResizeParams p{op.i[1], op.i[2], op.i[3], op.i[4], op.i[5], kw, kh, op.i[8], op.i[9], shift, bias};
    [enc setBuffer:x.buf   offset:x.off   atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_3d(enc, mtl_global().p_area_resize, (uint32_t)p.ch, (uint32_t)p.out_w, (uint32_t)p.out_h);
}

static void encode_op_bilinear_resize(const MetalModelImpl& m, const MetalExecCtx& ctx,
                                      id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
    BilinearResizeParams p{};
    p.start_h = (uint64_t)op.l[0];
    p.step_h  = (uint64_t)op.l[1];
    p.start_w = (uint64_t)op.l[2];
    p.step_w  = (uint64_t)op.l[3];
    p.in_h = op.i[1];
    p.in_w = op.i[2];
    p.out_h = op.i[3];
    p.out_w = op.i[4];
    p.ch = op.i[5];
    p.in_signed = op.i[6];
    p.out_signed = op.i[7];
    p._pad = 0;
    [enc setBuffer:x.buf   offset:x.off   atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_3d(enc, mtl_global().p_bilinear_resize, (uint32_t)p.ch, (uint32_t)p.out_w, (uint32_t)p.out_h);
}

static void encode_op_affine(const MetalModelImpl& m, const MetalExecCtx& ctx,
                             id<MTLComputeCommandEncoder> enc, const OpDesc& op, BufRef dst) {
    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
    AffineParams p{};
    p.n = (uint32_t)op.out_elems;
    p.is_signed = op.i[1];
    for (int j = 0; j < 4; ++j) {
        p.k_q8[j] = op.i[2 + j];
        p.th[j]   = op.i[6 + j];
        p.b_q8[j] = op.l[j];
    }
    [enc setBuffer:x.buf   offset:x.off   atIndex:0];
    [enc setBuffer:dst.buf offset:dst.off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    dispatch_1d(enc, mtl_global().p_affine, op.out_elems);
}

// Single-CommandBuffer Execution Loop

static int run_metal_impl(MetalModelImpl& m, const void* const* in_ptrs, void* const* out_ptrs,
                          double* op_times_us, uint32_t* op_types_out) {
    @autoreleasepool {
        auto ctx_up = m.acquire_ctx();
        MetalExecCtx& ctx = *ctx_up;

        uint8_t* in_base = static_cast<uint8_t*>(ctx.input_buf.contents);
        for (uint32_t i = 0; i < m.hdr.num_inputs; ++i) {
            size_t nbytes = (size_t)m.ops[i].out_elems * DtypeBytes(m.ops[i].out_dtype);
            std::memcpy(in_base + m.in_byte_offs[i], in_ptrs[i], nbytes);
            if (op_times_us) op_times_us[i] = 0.0;
            if (op_types_out) op_types_out[i] = kOpInput;
        }

        id<MTLCommandQueue> queue = mtl_global().queue;

        auto encode_one_op = [&](id<MTLComputeCommandEncoder> enc, uint32_t s) -> bool {
            const OpDesc& op = m.ops[s];
            BufRef dst = m.slot_ref(ctx, (int)s);
            switch (op.op_type) {
                case kOpConv:        encode_op_conv(m, ctx, enc, s, dst); break;
                case kOpMaxPool: {
                    BufRef x = encode_asm_root(m, ctx, enc, op.i[0], 0);
                    encode_maxpool(enc, x, dst, op.i[1], op.i[2], op.i[3], op.i[4], op.i[5], op.i[6]);
                    break;
                }
                case kOpYuvCcm:     encode_op_yuv_ccm(m, ctx, enc, op, dst); break;
                case kOpFma:         encode_op_fma(m, ctx, enc, op, dst); break;
                case kOpPack:        encode_op_pack(m, ctx, enc, op, dst); break;
                case kOpUnpack:      encode_op_unpack(m, ctx, enc, op, dst); break;
                case kOpAreaResize:     encode_op_area_resize(m, ctx, enc, op, dst); break;
                case kOpAffine:         encode_op_affine(m, ctx, enc, op, dst); break;
                case kOpBilinearResize: encode_op_bilinear_resize(m, ctx, enc, op, dst); break;
                default: return false;
            }
            return true;
        };

        if (!op_times_us) {
            // Split large op graphs across multiple command buffers so a single
            // encoder never hits Metal's per-command-buffer inline argument limit.
            constexpr uint32_t kOpsPerCmdBuf = 256u;
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t ops_in_cb = 0u;

            for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
                if (!encode_one_op(enc, s)) {
                    [enc endEncoding];
                    m.release_ctx(std::move(ctx_up));
                    return -1;
                }
                if (op_types_out) op_types_out[s] = m.ops[s].op_type;
                if (++ops_in_cb >= kOpsPerCmdBuf && s + 1u < m.hdr.num_slots) {
                    [enc endEncoding];
                    [cb commit];
                    cb = [queue commandBufferWithUnretainedReferences];
                    enc = [cb computeCommandEncoder];
                    ops_in_cb = 0u;
                }
            }

            for (uint32_t oi = 0; oi < m.hdr.num_outputs; ++oi) {
                if (m.out_direct_view[oi]) continue;
                const OutputDesc& od = m.outputs[oi];
                const AsmNode& nd = m.asm_nodes[od.asm_idx];
                int64_t strides[6] = {};
                strides[nd.ndim - 1] = 1;
                for (int d = nd.ndim - 2; d >= 0; --d) strides[d] = strides[d + 1] * nd.shape[d + 1];
                encode_asm_into(m, ctx, enc, od.asm_idx, {ctx.output_buf, m.out_byte_offs[oi]}, strides, 0);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "[axjoint_metal] CommandBuffer failed: %s\n",
                             cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                m.release_ctx(std::move(ctx_up));
                return -2;
            }
        } else {
            for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!encode_one_op(enc, s)) {
                    [enc endEncoding];
                    m.release_ctx(std::move(ctx_up));
                    return -1;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                op_times_us[s] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
                if (op_types_out) op_types_out[s] = m.ops[s].op_type;
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t oi = 0; oi < m.hdr.num_outputs; ++oi) {
                if (m.out_direct_view[oi]) continue;
                const OutputDesc& od = m.outputs[oi];
                const AsmNode& nd = m.asm_nodes[od.asm_idx];
                int64_t strides[6] = {};
                strides[nd.ndim - 1] = 1;
                for (int d = nd.ndim - 2; d >= 0; --d) strides[d] = strides[d + 1] * nd.shape[d + 1];
                encode_asm_into(m, ctx, enc, od.asm_idx, {ctx.output_buf, m.out_byte_offs[oi]}, strides);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        uint8_t* out_base = static_cast<uint8_t*>(ctx.output_buf.contents);
        for (uint32_t oi = 0; oi < m.hdr.num_outputs; ++oi) {
            const OutputDesc& od = m.outputs[oi];
            size_t nbytes = (size_t)od.out_elems * DtypeBytes(od.out_dtype);
            if (m.out_direct_view[oi]) {
                const AsmNode& nd = m.asm_nodes[od.asm_idx];
                BufRef sr = m.slot_ref(ctx, nd.src_slot);
                sr.off += (size_t)nd.param0 * DtypeBytes(od.out_dtype);
                std::memcpy(out_ptrs[oi], static_cast<const uint8_t*>(sr.buf.contents) + sr.off, nbytes);
            } else {
                std::memcpy(out_ptrs[oi], out_base + m.out_byte_offs[oi], nbytes);
            }
        }

        m.release_ctx(std::move(ctx_up));
        return 0;
    }
}

} // anonymous namespace

namespace axjoint::metal {

struct MetalModel {
    MetalModelImpl impl;
};

const char* BackendName() { return "metal4-mpp"; }
bool IsAvailable() { return mtl_global().ensure_init(); }

MetalModel* Load(const char* path) {
    if (path == nullptr || !mtl_global().ensure_init()) return nullptr;

    FILE* f = std::fopen(path, "rb");
    if (!f) return nullptr;
    std::fseek(f, 0, SEEK_END);
    long fsz = std::ftell(f);
    if (fsz < (long)sizeof(FileHeader)) { std::fclose(f); return nullptr; }
    std::fseek(f, 0, SEEK_SET);

    std::vector<uint8_t> raw((size_t)fsz);
    if (std::fread(raw.data(), 1, (size_t)fsz, f) != (size_t)fsz) {
        std::fclose(f);
        return nullptr;
    }
    std::fclose(f);

    @autoreleasepool {
        auto* handle = new MetalModel();
        MetalModelImpl& m = handle->impl;

        size_t pos = 0;
        auto read_bytes = [&](void* dst, size_t n) -> bool {
            // Overflow-safe: never form `pos + n`, compare against the remainder.
            if (n > raw.size() - pos) return false;
            if (n > 0) std::memcpy(dst, raw.data() + pos, n);
            pos += n;
            return true;
        };

        if (!read_bytes(&m.hdr, sizeof(FileHeader))) { delete handle; return nullptr; }

        // Shared pre-allocation validation (magic/version, slot-count relations,
        // every section range) before trusting any header count for a resize.
        axjoint::detail::AxirSectionLayout layout{};
        if (!axjoint::detail::ValidateAxirLayout(
                m.hdr, static_cast<std::uint64_t>(raw.size()), &layout, nullptr)) {
            delete handle;
            return nullptr;
        }

        m.ops.resize(m.hdr.num_slots);
        m.outputs.resize(m.hdr.num_outputs);
        m.asm_nodes.resize(m.hdr.num_asm_nodes);
        m.blobs.resize(m.hdr.num_blobs);
        m.strings.resize(m.hdr.string_table_bytes);
        m.i32_aux.resize(m.hdr.num_int32_aux);
        m.f32_aux.resize(m.hdr.num_f32_aux);

        bool ok = true;
        ok &= read_bytes(m.ops.data(), m.ops.size() * sizeof(OpDesc));
        ok &= read_bytes(m.outputs.data(), m.outputs.size() * sizeof(OutputDesc));
        ok &= read_bytes(m.asm_nodes.data(), m.asm_nodes.size() * sizeof(AsmNode));
        ok &= read_bytes(m.blobs.data(), m.blobs.size() * sizeof(BlobDesc));
        ok &= read_bytes(m.strings.data(), m.strings.size());
        ok &= read_bytes(m.i32_aux.data(), m.i32_aux.size() * sizeof(int32_t));
        ok &= read_bytes(m.f32_aux.data(), m.f32_aux.size() * sizeof(float));
        pos = static_cast<size_t>(layout.blob_arena_offset);

        id<MTLDevice> dev = mtl_global().device;
        MTLResourceOptions opts = MTLResourceStorageModeShared;

        size_t blob_len = std::max<size_t>((size_t)m.hdr.blob_data_bytes, 64);
        m.blob_buf = [dev newBufferWithLength:blob_len options:opts];
        if (m.hdr.blob_data_bytes > 0) {
            ok &= read_bytes(m.blob_buf.contents, (size_t)m.hdr.blob_data_bytes);
        }
        if (!ok) { delete handle; return nullptr; }

        // Shared graph validation (names, blob ranges, operator indices/dims,
        // assembly acyclicity) before any index/weight/assembly dereference.
        if (!axjoint::detail::ValidateAxirPlan(
                m.hdr, m.ops.data(), m.outputs.data(), m.asm_nodes.data(), m.blobs.data(),
                m.strings.data(), m.i32_aux.data(), m.i32_aux.size(), m.f32_aux.size(),
                static_cast<std::uint64_t>(m.hdr.blob_data_bytes), nullptr)) {
            delete handle;
            return nullptr;
        }

        size_t f32_len = std::max<size_t>(m.f32_aux.size() * 4, 64);
        m.f32_aux_buf = [dev newBufferWithLength:f32_len options:opts];
        if (!m.f32_aux.empty()) {
            std::memcpy(m.f32_aux_buf.contents, m.f32_aux.data(), m.f32_aux.size() * 4);
        }

        // Unpack kWeightLayoutSme16x4 -> HWIO [group][kh][kw][c_g][oc_g]
        m.op_hwio_off.assign(m.hdr.num_slots, 0);
        size_t total_hwio = 0;
        for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
            const OpDesc& op = m.ops[s];
            if (op.op_type == kOpConv && op.i[25] == kWeightLayoutSme16x4) {
                int C = op.i[4], out_ch = op.i[7], kh = op.i[10], kw = op.i[11], grp = op.i[18];
                int c_g = C / grp, oc_g = out_ch / grp;
                m.op_hwio_off[s] = total_hwio;
                total_hwio += align64((size_t)grp * kh * kw * c_g * oc_g);
            }
        }
        m.hwio_buf = [dev newBufferWithLength:std::max<size_t>(total_hwio, 64) options:opts];
        const uint8_t* blob_ptr = static_cast<const uint8_t*>(m.blob_buf.contents);
        int8_t* hwio_base = static_cast<int8_t*>(m.hwio_buf.contents);
        for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
            const OpDesc& op = m.ops[s];
            if (op.op_type == kOpConv && op.i[25] == kWeightLayoutSme16x4) {
                int C = op.i[4], out_ch = op.i[7], kh = op.i[10], kw = op.i[11], grp = op.i[18];
                int c_g = C / grp, oc_g = out_ch / grp;
                int oc_g_pad16 = (oc_g + 15) & ~15;
                int n_oc16 = oc_g_pad16 / 16;
                int K = kh * kw * c_g;
                int k4 = (K + 3) / 4;
                const int8_t* wp = reinterpret_cast<const int8_t*>(blob_ptr + m.blobs[op.i[26]].offset);
                int8_t* dst = hwio_base + m.op_hwio_off[s];
                for (int g = 0; g < grp; ++g) {
                    const int8_t* w_g = wp + (size_t)g * n_oc16 * k4 * 64;
                    int8_t* d_g = dst + (size_t)g * K * oc_g;
                    for (int k = 0; k < K; ++k) {
                        int k4_i = k >> 2, k_rem = k & 3;
                        int8_t* d_row = d_g + (size_t)k * oc_g;
                        for (int oc = 0; oc < oc_g; ++oc) {
                            int o16 = oc >> 4, o_rem = oc & 15;
                            d_row[oc] = w_g[((size_t)o16 * k4 + k4_i) * 64 + o_rem * 4 + k_rem];
                        }
                    }
                }
            }
        }

        // Input layout
        m.in_byte_offs.resize(m.hdr.num_inputs, 0);
        size_t in_cur = 0;
        for (uint32_t i = 0; i < m.hdr.num_inputs; ++i) {
            m.in_byte_offs[i] = in_cur;
            in_cur += align64((size_t)m.ops[i].out_elems * DtypeBytes(m.ops[i].out_dtype));
        }
        m.total_in_bytes = std::max<size_t>(in_cur, 64);

        // Lifetime arena planner
        m.slot_arena_idx.assign(m.hdr.num_slots, -1);
        std::vector<int32_t> buf_free_after;
        for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
            size_t need = (size_t)m.ops[s].out_elems * DtypeBytes(m.ops[s].out_dtype);
            int best = -1;
            size_t best_diff = std::numeric_limits<size_t>::max();
            for (size_t b = 0; b < buf_free_after.size(); ++b) {
                if (buf_free_after[b] < (int32_t)s) {
                    size_t cur_sz = m.arena_buf_sizes[b];
                    size_t diff = (cur_sz >= need) ? (cur_sz - need) : (need - cur_sz) + (1u << 20);
                    if (diff < best_diff) { best_diff = diff; best = (int)b; }
                }
            }
            int32_t end_op = std::max<int32_t>(m.ops[s].last_use_op, (int32_t)s);
            if (best < 0) {
                best = (int)buf_free_after.size();
                buf_free_after.push_back(end_op);
                m.arena_buf_sizes.push_back(need);
            } else {
                buf_free_after[best] = end_op;
                if (need > m.arena_buf_sizes[best]) m.arena_buf_sizes[best] = need;
            }
            m.slot_arena_idx[s] = best;
        }
        m.arena_byte_offs.resize(m.arena_buf_sizes.size(), 0);
        size_t a_cur = 0;
        for (size_t b = 0; b < m.arena_buf_sizes.size(); ++b) {
            m.arena_byte_offs[b] = a_cur;
            a_cur += align64(m.arena_buf_sizes[b]);
        }
        m.total_arena_bytes = std::max<size_t>(a_cur, 64);

        // Pre-build static GPU lookup tables for kAsmRuns1d and kAsmGather so
        // arbitrary run/pool counts never overflow fixed inline parameter structs.
        m.asm_runs_base.assign(m.asm_nodes.size(), 0u);
        m.asm_pool_base.assign(m.asm_nodes.size(), 0u);
        std::vector<RunEntry> all_runs;
        std::vector<GatherPoolEntry> all_pool;
        for (size_t ni = 0; ni < m.asm_nodes.size(); ++ni) {
            const AsmNode& nd = m.asm_nodes[ni];
            if (nd.kind == kAsmRuns1d) {
                m.asm_runs_base[ni] = static_cast<uint32_t>(all_runs.size());
                const int n_runs = nd.param0;
                const int32_t* triples = m.i32_aux.data() + nd.aux_idx;
                uint32_t cursor = 0;
                for (int r = 0; r < n_runs; ++r) {
                    int32_t slot = triples[3 * r + 0];
                    int32_t off  = triples[3 * r + 1];
                    int32_t rlen = triples[3 * r + 2];
                    RunEntry re{};
                    re.cursor_start = cursor;
                    re.rlen = (uint32_t)rlen;
                    if (slot < 0) {
                        re.src_kind = 2u;
                        re.src_byte_off = (uint64_t)(uint32_t)off;
                        re.src_dt = nd.dst_dtype;
                    } else {
                        uint32_t sdt = m.ops[slot].out_dtype;
                        re.src_kind = m.slot_kind(slot);
                        re.src_byte_off = m.slot_byte_off(slot) + (size_t)off * DtypeBytes(sdt);
                        re.src_dt = sdt;
                    }
                    all_runs.push_back(re);
                    cursor += (uint32_t)rlen;
                }
            } else if (nd.kind == kAsmGather) {
                m.asm_pool_base[ni] = static_cast<uint32_t>(all_pool.size());
                const int n_pool = nd.param0;
                const int32_t* pool_aux = m.i32_aux.data() + nd.aux_idx;
                for (int pi = 0; pi < n_pool; ++pi) {
                    int slot = pool_aux[2 * pi + 0];
                    int base = pool_aux[2 * pi + 1];
                    GatherPoolEntry pe{};
                    pe.src_byte_off = m.slot_byte_off(slot);
                    pe.base_idx = base;
                    pe.src_kind = m.slot_kind(slot);
                    pe.src_dt   = m.ops[slot].out_dtype;
                    pe.pad0     = 0u;
                    all_pool.push_back(pe);
                }
            }
        }
        size_t runs_bytes = std::max<size_t>(all_runs.size() * sizeof(RunEntry), 64);
        m.asm_runs_buf = [dev newBufferWithLength:runs_bytes options:opts];
        if (!all_runs.empty()) {
            std::memcpy(m.asm_runs_buf.contents, all_runs.data(), all_runs.size() * sizeof(RunEntry));
        }
        size_t pool_bytes = std::max<size_t>(all_pool.size() * sizeof(GatherPoolEntry), 64);
        m.asm_pool_buf = [dev newBufferWithLength:pool_bytes options:opts];
        if (!all_pool.empty()) {
            std::memcpy(m.asm_pool_buf.contents, all_pool.data(), all_pool.size() * sizeof(GatherPoolEntry));
        }

        // Output layout
        m.out_byte_offs.resize(m.hdr.num_outputs, 0);
        m.out_direct_view.assign(m.hdr.num_outputs, false);
        size_t out_cur = 0;
        for (uint32_t oi = 0; oi < m.hdr.num_outputs; ++oi) {
            const OutputDesc& od = m.outputs[oi];
            const AsmNode& nd = m.asm_nodes[od.asm_idx];
            if (nd.kind == kAsmDirectView && m.ops[nd.src_slot].out_dtype == nd.dst_dtype) {
                m.out_direct_view[oi] = true;
            } else {
                m.out_byte_offs[oi] = out_cur;
                out_cur += align64((size_t)od.out_elems * DtypeBytes(od.out_dtype));
            }
        }
        m.total_out_bytes = std::max<size_t>(out_cur, 64);

        // Scratch layout
        size_t max_asm[4] = {64, 64, 64, 64};
        std::vector<size_t> max_asm_core;
        size_t max_pad_hi = 64, max_pad_lo = 64;
        size_t max_acc_hi = 64, max_pre_pool = 64, max_fma = 64;

        // Allocate disjoint scratch buffers per kAsmBlockRepeat nesting depth so
        // nested repeats never alias their core input with their output buffer.
        std::vector<int> seen_rdepth(m.asm_nodes.size(), -1);
        std::function<void(int32_t, int)> scan_asm = [&](int32_t ni, int rdepth) {
            if (ni < 0 || seen_rdepth[(size_t)ni] >= rdepth) return;
            seen_rdepth[(size_t)ni] = rdepth;
            const AsmNode& nd = m.asm_nodes[(size_t)ni];
            if (nd.kind == kAsmBlockRepeat) {
                const AsmNode& cnd = m.asm_nodes[(size_t)nd.src_slot];
                if ((size_t)rdepth >= max_asm_core.size()) {
                    max_asm_core.resize((size_t)rdepth + 1, 64);
                }
                max_asm_core[(size_t)rdepth] = std::max(
                    max_asm_core[(size_t)rdepth],
                    (size_t)cnd.total_elems * DtypeBytes(cnd.dst_dtype));
                scan_asm(nd.src_slot, rdepth + 1);
            } else if (nd.kind == kAsmPadNd) {
                scan_asm(nd.src_slot, rdepth);
            } else if (nd.kind == kAsmSplitAxis) {
                const int32_t* triples = m.i32_aux.data() + nd.aux_idx;
                for (int c = 0; c < nd.param0; ++c) {
                    scan_asm(triples[3 * c + 0], rdepth);
                }
            }
        };
        auto note_asm = [&](int slot_idx, int32_t asm_idx) {
            if (asm_idx < 0) return;
            const AsmNode& nd = m.asm_nodes[asm_idx];
            max_asm[slot_idx] = std::max(max_asm[slot_idx], (size_t)nd.total_elems * DtypeBytes(nd.dst_dtype));
            scan_asm(asm_idx, 0);
        };
        for (uint32_t oi = 0; oi < m.hdr.num_outputs; ++oi) {
            if (!m.out_direct_view[oi]) scan_asm(m.outputs[oi].asm_idx, 0);
        }
        for (uint32_t s = m.hdr.num_inputs; s < m.hdr.num_slots; ++s) {
            const OpDesc& op = m.ops[s];
            if (op.op_type == kOpConv) {
                note_asm(0, op.i[0]);
                int N = op.i[1], H = op.i[2], W = op.i[3], C = op.i[4];
                int out_ch = op.i[7], poh = op.i[8], pow_ = op.i[9];
                int pt = op.i[14], pb = op.i[15], pl = op.i[16], pr = op.i[17];
                int grp = op.i[18], if_bit = op.i[20], pm = op.i[21], lp = op.i[23], pp = op.i[24];
                int c_g = C / grp, oc_g = out_ch / grp;
                size_t pad_sz = (size_t)N * (H + pt + pb) * (W + pl + pr) * c_g;
                max_pad_hi = std::max(max_pad_hi, pad_sz);
                if (if_bit == 16) {
                    max_pad_lo = std::max(max_pad_lo, pad_sz);
                    max_acc_hi = std::max(max_acc_hi, (size_t)N * poh * pow_ * oc_g * 4);
                }
                if (pm == 20 && (lp > 1 || pp > 1)) {
                    max_pre_pool = std::max(max_pre_pool, (size_t)N * poh * pow_ * out_ch);
                }
            } else if (op.op_type == kOpYuvCcm) {
                note_asm(0, op.i[0]);
                note_asm(1, op.i[1]);
            } else if (op.op_type == kOpFma) {
                for (int ci = 0; ci < 4; ++ci) {
                    note_asm(ci, op.i[ci]);
                    if (op.i[ci] >= 0) max_fma = std::max(max_fma, (size_t)op.i[4 + ci] * 4);
                }
                if (op.i[16]) max_fma = std::max(max_fma, (size_t)op.i[18] * op.i[21] * 4);
                max_fma = std::max(max_fma, (size_t)op.out_elems * 4);
            } else if (op.op_type == kOpMaxPool || op.op_type == kOpPack ||
                       op.op_type == kOpUnpack || op.op_type == kOpAreaResize ||
                       op.op_type == kOpAffine || op.op_type == kOpBilinearResize) {
                note_asm(0, op.i[0]);
            }
        }

        size_t scur = 0;
        for (int i = 0; i < 4; ++i) { m.scr_asm_off[i] = scur; scur += align64(max_asm[i]); }
        m.scr_asm_core.resize(max_asm_core.size());
        for (size_t d = 0; d < max_asm_core.size(); ++d) {
            m.scr_asm_core[d] = scur;
            scur += align64(max_asm_core[d]);
        }
        m.scr_pad_hi   = scur; scur += align64(max_pad_hi);
        m.scr_pad_lo   = scur; scur += align64(max_pad_lo);
        m.scr_acc_hi   = scur; scur += align64(max_acc_hi);
        m.scr_pre_pool = scur; scur += align64(max_pre_pool);
        for (int i = 0; i < 12; ++i) { m.scr_fma_off[i] = scur; scur += align64(max_fma); }
        m.total_scratch_bytes = std::max<size_t>(scur, 64);

        return handle;
    }
}

void Free(MetalModel* model) { delete model; }

std::uint32_t NumInputs(const MetalModel* model) {
    return (model != nullptr) ? model->impl.hdr.num_inputs : 0u;
}
std::uint32_t NumOutputs(const MetalModel* model) {
    return (model != nullptr) ? model->impl.hdr.num_outputs : 0u;
}
std::uint32_t NumOps(const MetalModel* model) {
    return (model != nullptr) ? model->impl.hdr.num_slots : 0u;
}

const char* InputGname(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_inputs) return "";
    return m->impl.str_at((uint32_t)m->impl.ops[i].i[0]);
}
const char* InputNeuName(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_inputs) return "";
    return m->impl.str_at((uint32_t)m->impl.ops[i].i[1]);
}
std::uint32_t InputDtype(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_inputs) return 0u;
    return m->impl.ops[i].out_dtype;
}
std::uint64_t InputElems(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_inputs) return 0u;
    return m->impl.ops[i].out_elems;
}
std::uint32_t InputShape(const MetalModel* m, std::uint32_t i,
                         std::int32_t* out_shape6) {
    if (m == nullptr || i >= m->impl.hdr.num_inputs || out_shape6 == nullptr) return 0u;
    for (int d = 0; d < 6; ++d) out_shape6[d] = m->impl.ops[i].out_shape[d];
    return m->impl.ops[i].out_ndim;
}

const char* OutputGname(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_outputs) return "";
    return m->impl.str_at(m->impl.outputs[i].gname_off);
}
const char* OutputNeuName(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_outputs) return "";
    return m->impl.str_at(m->impl.outputs[i].neu_name_off);
}
std::uint32_t OutputDtype(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_outputs) return 0u;
    return m->impl.outputs[i].out_dtype;
}
std::uint64_t OutputElems(const MetalModel* m, std::uint32_t i) {
    if (m == nullptr || i >= m->impl.hdr.num_outputs) return 0u;
    return m->impl.outputs[i].out_elems;
}
std::uint32_t OutputShape(const MetalModel* m, std::uint32_t i,
                          std::int32_t* out_shape6) {
    if (m == nullptr || i >= m->impl.hdr.num_outputs || out_shape6 == nullptr) return 0u;
    for (int d = 0; d < 6; ++d) out_shape6[d] = m->impl.outputs[i].out_shape[d];
    return m->impl.outputs[i].out_ndim;
}

int Run(MetalModel* model, const void* const* in_ptrs, void* const* out_ptrs) {
    if (model == nullptr || in_ptrs == nullptr || out_ptrs == nullptr) return -3;
    return run_metal_impl(model->impl, in_ptrs, out_ptrs, nullptr, nullptr);
}

int RunProfiled(MetalModel* model, const void* const* in_ptrs,
                void* const* out_ptrs, double* op_times_us,
                std::uint32_t* op_types) {
    if (model == nullptr || in_ptrs == nullptr || out_ptrs == nullptr) return -3;
    return run_metal_impl(model->impl, in_ptrs, out_ptrs, op_times_us, op_types);
}

}  // namespace axjoint::metal

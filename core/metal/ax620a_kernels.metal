// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.

// AX620A/AX720 Metal 4 GPU compute kernels (Apple Silicon MPP).
// Compile with:
//   xcrun metal -std=metal4.0 -fno-fast-math -ffp-contract=off -O2 -c ax620a_kernels.metal -o ax620a_kernels.air
//   xcrun metallib ax620a_kernels.air -o ax620a_kernels.metallib

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint DTYPE_U8  = 0u;
constant uint DTYPE_U16 = 1u;
constant uint DTYPE_F32 = 2u;

// Generic Element Read/Write Helpers

inline float read_as_f32(device const uint8_t* base, uint dt, int64_t idx) {
    if (dt == DTYPE_F32) return ((device const float*)base)[idx];
    if (dt == DTYPE_U8)  return float(base[idx]);
    return float(((device const uint16_t*)base)[idx]);
}

inline uint32_t read_raw_bits(device const uint8_t* base, uint dt, int64_t idx) {
    if (dt == DTYPE_U8)  return uint32_t(base[idx]);
    if (dt == DTYPE_U16) return uint32_t(((device const uint16_t*)base)[idx]);
    return ((device const uint32_t*)base)[idx];
}

inline void write_raw_bits(device uint8_t* base, uint dt, int64_t idx, uint32_t bits) {
    if (dt == DTYPE_U8) {
        base[idx] = uint8_t(bits & 0xFFu);
    } else if (dt == DTYPE_U16) {
        ((device uint16_t*)base)[idx] = uint16_t(bits & 0xFFFFu);
    } else {
        ((device uint32_t*)base)[idx] = bits;
    }
}

inline void copy_convert_elem(device uint8_t* dst, uint dst_dt, int64_t dst_idx,
                              device const uint8_t* src, uint src_dt, int64_t src_idx) {
    if (dst_dt == src_dt) {
        write_raw_bits(dst, dst_dt, dst_idx, read_raw_bits(src, src_dt, src_idx));
    } else {
        float v = read_as_f32(src, src_dt, src_idx);
        if (dst_dt == DTYPE_F32) {
            ((device float*)dst)[dst_idx] = v;
        } else if (dst_dt == DTYPE_U8) {
            dst[dst_idx] = uint8_t(v);
        } else {
            ((device uint16_t*)dst)[dst_idx] = uint16_t(v);
        }
    }
}

inline int64_t flat_to_strided_u32(uint idx, int ndim, int is_contig,
                                   constant int32_t* shape, constant int64_t* strides) {
    if (is_contig != 0) return int64_t(idx);
    uint rem = idx;
    int64_t off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
        uint s = uint(shape[d]);
        uint q = rem / s;
        uint c = rem - q * s;
        rem = q;
        off += int64_t(c) * strides[d];
    }
    return off;
}

// Fast division-free N, H decode for small N (all models have N <= 16)
inline void split_nh(int nh, int N, int H, thread int& n_out, thread int& h_out) {
    if (N == 1) {
        n_out = 0;
        h_out = nh;
    } else {
        int n = 0;
        int h = nh;
        while (h >= H) { h -= H; ++n; }
        n_out = n;
        h_out = h;
    }
}

// Knuth TwoSum / Dekker Double-Float (exact IEEE-754 double emulation for Stats)

inline float2 two_sum(float a, float b) {
    float s  = a + b;
    float bb = s - a;
    float e  = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

inline float2 df64_add(float2 a, float b) {
    float2 t = two_sum(a.x, b);
    return two_sum(t.x, a.y + t.y);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    constexpr float SPLIT = 4097.0f;
    float ca = SPLIT * a;
    float ah = ca - (ca - a);
    float al = a - ah;
    float cb = SPLIT * b;
    float bh = cb - (cb - b);
    float bl = b - bh;
    float err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    return float2(p, err);
}

inline float2 df64_mul_f(float2 a, float b) {
    float2 p = two_prod(a.x, b);
    return two_sum(p.x, p.y + a.y * b);
}

// 1. 3D / Vec4 Pad and Group-Extract Kernels

struct PadExtractParams {
    int N, H, W, C;
    int H_pad, W_pad, C_g;
    int c_off, pt, pl;
    uint32_t pv_raw;
};

// Grid: (C_g, W_pad, N * H_pad)
kernel void k_pad_extract_u8(
    device const uint8_t* x   [[buffer(0)]],
    device uint8_t*       out [[buffer(1)]],
    constant PadExtractParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int pw = int(gid.y);
    int nh = int(gid.z);
    if (c >= p.C_g || pw >= p.W_pad || nh >= p.N * p.H_pad) return;
    int n, ph;
    split_nh(nh, p.N, p.H_pad, n, ph);

    int ih = ph - p.pt;
    int iw = pw - p.pl;
    uint8_t val = uint8_t(p.pv_raw & 0xFFu);
    if (ih >= 0 && ih < p.H && iw >= 0 && iw < p.W) {
        size_t sidx = ((size_t(n) * p.H + ih) * p.W + iw) * p.C + (p.c_off + c);
        val = x[sidx];
    }
    size_t didx = (size_t(nh) * p.W_pad + pw) * p.C_g + c;
    out[didx] = val;
}

// Grid: (C_g / 4, W_pad, N * H_pad), 4-channel uchar4 vectorized.
kernel void k_pad_extract_u8_v4(
    device const uchar4* x   [[buffer(0)]],
    device uchar4*       out [[buffer(1)]],
    constant PadExtractParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int pw = int(gid.y);
    int nh = int(gid.z);
    int C_g4 = p.C_g >> 2;
    if (c4 >= C_g4 || pw >= p.W_pad || nh >= p.N * p.H_pad) return;
    int n, ph;
    split_nh(nh, p.N, p.H_pad, n, ph);

    int ih = ph - p.pt;
    int iw = pw - p.pl;
    uint8_t pv8 = uint8_t(p.pv_raw & 0xFFu);
    uchar4 val = uchar4(pv8);
    if (ih >= 0 && ih < p.H && iw >= 0 && iw < p.W) {
        size_t sidx = ((size_t(n) * p.H + ih) * p.W + iw) * (p.C >> 2) + ((p.c_off >> 2) + c4);
        val = x[sidx];
    }
    size_t didx = (size_t(nh) * p.W_pad + pw) * C_g4 + c4;
    out[didx] = val;
}

kernel void k_pad_split_u16(
    device const uint16_t* x      [[buffer(0)]],
    device uint8_t*        out_hi [[buffer(1)]],
    device uint8_t*        out_lo [[buffer(2)]],
    constant PadExtractParams& p  [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int pw = int(gid.y);
    int nh = int(gid.z);
    if (c >= p.C_g || pw >= p.W_pad || nh >= p.N * p.H_pad) return;
    int n, ph;
    split_nh(nh, p.N, p.H_pad, n, ph);

    int ih = ph - p.pt;
    int iw = pw - p.pl;
    uint16_t v = uint16_t(p.pv_raw & 0xFFFFu);
    if (ih >= 0 && ih < p.H && iw >= 0 && iw < p.W) {
        size_t sidx = ((size_t(n) * p.H + ih) * p.W + iw) * p.C + (p.c_off + c);
        v = x[sidx];
    }
    size_t didx = (size_t(nh) * p.W_pad + pw) * p.C_g + c;
    out_hi[didx] = uint8_t(v >> 8);
    out_lo[didx] = uint8_t(v & 0xFFu);
}

kernel void k_pad_split_u16_v4(
    device const ushort4* x      [[buffer(0)]],
    device uchar4*        out_hi [[buffer(1)]],
    device uchar4*        out_lo [[buffer(2)]],
    constant PadExtractParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int pw = int(gid.y);
    int nh = int(gid.z);
    int C_g4 = p.C_g >> 2;
    if (c4 >= C_g4 || pw >= p.W_pad || nh >= p.N * p.H_pad) return;
    int n, ph;
    split_nh(nh, p.N, p.H_pad, n, ph);

    int ih = ph - p.pt;
    int iw = pw - p.pl;
    uint16_t pv16 = uint16_t(p.pv_raw & 0xFFFFu);
    ushort4 v = ushort4(pv16);
    if (ih >= 0 && ih < p.H && iw >= 0 && iw < p.W) {
        size_t sidx = ((size_t(n) * p.H + ih) * p.W + iw) * (p.C >> 2) + ((p.c_off >> 2) + c4);
        v = x[sidx];
    }
    size_t didx = (size_t(nh) * p.W_pad + pw) * C_g4 + c4;
    out_hi[didx] = uchar4(v >> 8);
    out_lo[didx] = uchar4(v & 0xFFu);
}

// 2. Metal 4 MPP Neural Accelerator Conv2D + Fused AX620A Epilogue

struct MppConvParams {
    int N, H_pad, W_pad, C_g;
    int OH, OW, OC_g;
    int out_ch, oc_base;
    int pm;
    float qmax;
};

template <int KH, int KW, int SH, int SW, int TW, int TH, int MODE>
kernel void mpp_conv_t(
    device const uint8_t* x       [[buffer(0)]],
    device const int8_t*  w       [[buffer(1)]],
    device uint8_t*       y       [[buffer(2)]],
    device const int32_t* off32   [[buffer(3)]],
    device const float*   sc      [[buffer(4)]],
    device const float*   bi      [[buffer(5)]],
    device int32_t*       acc_hi  [[buffer(6)]],
    device const int64_t* off64   [[buffer(7)]],
    constant MppConvParams& p     [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    constexpr int DYN = static_cast<int>(dynamic_extent);
    constexpr auto desc = convolution2d_descriptor(
        int4(32, TW, TH, 1),
        int4(DYN, DYN, DYN, 1),
        int2(KW, KH),
        convolution2d_activation_layout::nhwc,
        convolution2d_weights_layout::hwio,
        int2(SW, SH),
        int2(1, 1),
        1,
        false,
        convolution2d_descriptor::mode::multiply);
    convolution2d<desc, execution_simdgroups<4>> op;

    int oc0 = int(tgid.x) * 32;
    int ow0 = int(tgid.y) * TW;
    int th_tiles = (p.OH + TH - 1) / TH;
    int n, th_i;
    split_nh(int(tgid.z), p.N, th_tiles, n, th_i);
    int oh0 = th_i * TH;

    auto tX = tensor<device const uint8_t, dextents<int32_t, 4>, tensor_inline>(
        x, dextents<int32_t, 4>(p.C_g, p.W_pad, p.H_pad, p.N));
    auto tW = tensor<device const int8_t, dextents<int32_t, 4>, tensor_inline>(
        w, dextents<int32_t, 4>(p.OC_g, p.C_g, KW, KH));
    auto sX = tX.slice(0, 0, 0, n);
    auto sW = tW.slice(oc0, 0, 0, 0);
    op.set_offsets(int2(ow0 * SW + KW / 2, oh0 * SH + KH / 2));

    auto cT = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), int32_t>();
    op.run(sX, sW, cT);

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int oc = oc0 + int(idx[0]);
            int ow = ow0 + int(idx[1]);
            int oh = oh0 + int(idx[2]);
            if (oc < p.OC_g && ow < p.OW && oh < p.OH) {
                size_t pix = (size_t(n) * p.OH + oh) * p.OW + ow;
                if constexpr (MODE == 1) {
                    acc_hi[pix * p.OC_g + oc] = cT[i];
                } else {
                    float af;
                    if constexpr (MODE == 0) {
                        int32_t ah = (cT[i] << 1) + off32[oc];
                        af = float(ah);
                    } else {
                        int64_t a64 = (int64_t(acc_hi[pix * p.OC_g + oc]) << 8) + int64_t(cT[i]);
                        int64_t ah64 = (a64 << 1) + off64[oc];
                        af = float(ah64);
                    }
                    float prod = af * sc[oc];
                    float yf = prod + bi[oc];
                    size_t dst_idx = pix * p.out_ch + (p.oc_base + oc);
                    if (p.pm == 20) {
                        float r = clamp(rint(yf), 0.0f, p.qmax);
                        y[dst_idx] = uint8_t(r);
                    } else if (p.pm == 23) {
                        float r = clamp(rint(yf), 0.0f, 65535.0f);
                        ((device uint16_t*)y)[dst_idx] = uint16_t(r);
                    } else if (p.pm == 230) {
                        float r = clamp(rint(yf), -32768.0f, 32767.0f);
                        ((device int16_t*)y)[dst_idx] = int16_t(r);
                    } else {
                        ((device float*)y)[dst_idx] = yf;
                    }
                }
            }
        }
    }
}

#define INST_MPP(NAME, KH, KW, SH, SW, TW, TH) \
    template [[host_name(NAME "_m0")]] kernel void mpp_conv_t<KH,KW,SH,SW,TW,TH,0>( \
        device const uint8_t*, device const int8_t*, device uint8_t*, \
        device const int32_t*, device const float*, device const float*, \
        device int32_t*, device const int64_t*, constant MppConvParams&, uint3); \
    template [[host_name(NAME "_m1")]] kernel void mpp_conv_t<KH,KW,SH,SW,TW,TH,1>( \
        device const uint8_t*, device const int8_t*, device uint8_t*, \
        device const int32_t*, device const float*, device const float*, \
        device int32_t*, device const int64_t*, constant MppConvParams&, uint3); \
    template [[host_name(NAME "_m2")]] kernel void mpp_conv_t<KH,KW,SH,SW,TW,TH,2>( \
        device const uint8_t*, device const int8_t*, device uint8_t*, \
        device const int32_t*, device const float*, device const float*, \
        device int32_t*, device const int64_t*, constant MppConvParams&, uint3);

INST_MPP("mpp_3x3_s11", 3, 3, 1, 1, 16, 4)
INST_MPP("mpp_3x3_s22", 3, 3, 2, 2, 16, 4)
INST_MPP("mpp_3x3_s33", 3, 3, 3, 3, 16, 4)
INST_MPP("mpp_3x3_s31", 3, 3, 3, 1, 16, 4)
INST_MPP("mpp_3x3_s13", 3, 3, 1, 3, 16, 4)
INST_MPP("mpp_1x1_s11", 1, 1, 1, 1, 32, 1)

// Generic fallback conv (3D grid)
struct GenericConvParams {
    int N, H, W, C, OH, OW, OC_g, out_ch, C_g, c_off, oc_base;
    int kh, kw, sh, sw, pt, pl, pm, ftr_offset0;
    uint32_t pv_raw;
    float qmax;
};

kernel void k_conv_generic_u8(
    device const uint8_t* x     [[buffer(0)]],
    device const int8_t*  w     [[buffer(1)]],
    device uint8_t*       y     [[buffer(2)]],
    device const int32_t* off32 [[buffer(3)]],
    device const float*   sc    [[buffer(4)]],
    device const float*   bi    [[buffer(5)]],
    constant GenericConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int oc = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    if (oc >= p.OC_g || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    int32_t acc = 0;
    int64_t acc_x = 0;
    int ih0 = oh * p.sh - p.pt;
    int iw0 = ow * p.sw - p.pl;
    int32_t pv = int32_t(p.pv_raw & 0xFFu);
    for (int dy = 0; dy < p.kh; ++dy) {
        int ih = ih0 + dy;
        bool y_ok = (ih >= 0 && ih < p.H);
        for (int dx = 0; dx < p.kw; ++dx) {
            int iw = iw0 + dx;
            bool inb = (y_ok && iw >= 0 && iw < p.W);
            size_t w_base = (size_t(dy * p.kw + dx) * p.C_g) * p.OC_g + oc;
            if (inb) {
                size_t x_base = ((size_t(n) * p.H + ih) * p.W + iw) * p.C + p.c_off;
                for (int c = 0; c < p.C_g; ++c) {
                    int32_t xv = int32_t(x[x_base + c]);
                    acc += xv * int32_t(w[w_base + size_t(c) * p.OC_g]);
                    if (p.ftr_offset0 != 0) acc_x += int64_t(xv);
                }
            } else {
                for (int c = 0; c < p.C_g; ++c) {
                    acc += pv * int32_t(w[w_base + size_t(c) * p.OC_g]);
                }
                if (p.ftr_offset0 != 0) acc_x += int64_t(pv) * int64_t(p.C_g);
            }
        }
    }
    float af;
    if (p.ftr_offset0 != 0) {
        int64_t k_vol = int64_t(p.kh) * int64_t(p.kw) * int64_t(p.C_g);
        int64_t acc_full = 4 * int64_t(acc) + 2 * acc_x + 2 * int64_t(off32[oc]) - k_vol * 255;
        af = float(acc_full / 2);
    } else {
        int32_t ah = (acc << 1) + off32[oc];
        af = float(ah);
    }
    float prod = af * sc[oc];
    float yf = prod + bi[oc];
    size_t dst_idx = (size_t(nh) * p.OW + ow) * p.out_ch + (p.oc_base + oc);
    if (p.pm == 20) y[dst_idx] = uint8_t(clamp(rint(yf), 0.0f, p.qmax));
    else if (p.pm == 23) ((device uint16_t*)y)[dst_idx] = uint16_t(clamp(rint(yf), 0.0f, 65535.0f));
    else if (p.pm == 230) ((device int16_t*)y)[dst_idx] = int16_t(clamp(rint(yf), -32768.0f, 32767.0f));
    else ((device float*)y)[dst_idx] = yf;
}

kernel void k_conv_generic_u16(
    device const uint16_t* x     [[buffer(0)]],
    device const int8_t*   w     [[buffer(1)]],
    device uint8_t*        y     [[buffer(2)]],
    device const int64_t*  off64 [[buffer(3)]],
    device const float*    sc    [[buffer(4)]],
    device const float*    bi    [[buffer(5)]],
    constant GenericConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int oc = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    if (oc >= p.OC_g || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    int64_t acc = 0;
    int64_t acc_x = 0;
    int ih0 = oh * p.sh - p.pt;
    int iw0 = ow * p.sw - p.pl;
    int64_t pv16 = int64_t(p.pv_raw & 0xFFFFu);
    for (int dy = 0; dy < p.kh; ++dy) {
        int ih = ih0 + dy;
        bool y_ok = (ih >= 0 && ih < p.H);
        for (int dx = 0; dx < p.kw; ++dx) {
            int iw = iw0 + dx;
            bool inb = (y_ok && iw >= 0 && iw < p.W);
            size_t w_base = (size_t(dy * p.kw + dx) * p.C_g) * p.OC_g + oc;
            if (inb) {
                size_t x_base = ((size_t(n) * p.H + ih) * p.W + iw) * p.C + p.c_off;
                for (int c = 0; c < p.C_g; ++c) {
                    int64_t xv = int64_t(x[x_base + c]);
                    acc += xv * int64_t(w[w_base + size_t(c) * p.OC_g]);
                    if (p.ftr_offset0 != 0) acc_x += xv;
                }
            } else {
                for (int c = 0; c < p.C_g; ++c) {
                    acc += pv16 * int64_t(w[w_base + size_t(c) * p.OC_g]);
                }
                if (p.ftr_offset0 != 0) acc_x += pv16 * int64_t(p.C_g);
            }
        }
    }
    int64_t ah;
    if (p.ftr_offset0 != 0) {
        int64_t k_vol = int64_t(p.kh) * int64_t(p.kw) * int64_t(p.C_g);
        ah = (4 * acc + 2 * acc_x + 2 * off64[oc] - k_vol * 65535) / 2;
    } else {
        ah = (acc << 1) + off64[oc];
    }
    float prod = float(ah) * sc[oc];
    float yf = prod + bi[oc];
    size_t dst_idx = (size_t(nh) * p.OW + ow) * p.out_ch + (p.oc_base + oc);
    if (p.pm == 20) y[dst_idx] = uint8_t(clamp(rint(yf), 0.0f, p.qmax));
    else if (p.pm == 23) ((device uint16_t*)y)[dst_idx] = uint16_t(clamp(rint(yf), 0.0f, 65535.0f));
    else if (p.pm == 230) ((device int16_t*)y)[dst_idx] = int16_t(clamp(rint(yf), -32768.0f, 32767.0f));
    else ((device float*)y)[dst_idx] = yf;
}

// 3. Depthwise Conv2D (WL_DW_HWC, if_bit == 8)

struct DwParams {
    int N, H, W, C, c_pad16;
    int OH, OW, kh, kw, sh, sw, pt, pl, pm;
    uint32_t pv_raw;
    float qmax;
};

kernel void k_conv_dw_u8(
    device const uint8_t* x     [[buffer(0)]],
    device const int8_t*  w_hwc [[buffer(1)]],
    device uint8_t*       y     [[buffer(2)]],
    device const int32_t* off32 [[buffer(3)]],
    device const float*   sc    [[buffer(4)]],
    device const float*   bi    [[buffer(5)]],
    constant DwParams&    p     [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    if (c >= p.C || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    int ih0 = oh * p.sh - p.pt;
    int iw0 = ow * p.sw - p.pl;
    int32_t pv = int32_t(p.pv_raw & 0xFFu);
    int32_t acc = 0;
    for (int dy = 0; dy < p.kh; ++dy) {
        int ih = ih0 + dy;
        bool y_ok = (ih >= 0 && ih < p.H);
        for (int dx = 0; dx < p.kw; ++dx) {
            int iw = iw0 + dx;
            int32_t xv = (y_ok && iw >= 0 && iw < p.W)
                ? int32_t(x[((size_t(n) * p.H + ih) * p.W + iw) * p.C + c])
                : pv;
            int32_t wv = int32_t(w_hwc[(size_t(dy) * p.kw + dx) * p.c_pad16 + c]);
            acc += xv * wv;
        }
    }
    int32_t ah = (acc << 1) + off32[c];
    float prod = float(ah) * sc[c];
    float yf = prod + bi[c];
    size_t dst_idx = (size_t(nh) * p.OW + ow) * p.C + c;
    if (p.pm == 20) y[dst_idx] = uint8_t(clamp(rint(yf), 0.0f, p.qmax));
    else if (p.pm == 23) ((device uint16_t*)y)[dst_idx] = uint16_t(clamp(rint(yf), 0.0f, 65535.0f));
    else if (p.pm == 230) ((device int16_t*)y)[dst_idx] = int16_t(clamp(rint(yf), -32768.0f, 32767.0f));
    else ((device float*)y)[dst_idx] = yf;
}

// 4-channel vectorized DW conv (C % 4 == 0)
kernel void k_conv_dw_u8_v4(
    device const uchar4* x     [[buffer(0)]],
    device const char4*  w_hwc [[buffer(1)]],
    device uint8_t*      y     [[buffer(2)]],
    device const int4*   off32 [[buffer(3)]],
    device const float4* sc    [[buffer(4)]],
    device const float4* bi    [[buffer(5)]],
    constant DwParams&   p     [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    int C4 = p.C >> 2;
    if (c4 >= C4 || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    int ih0 = oh * p.sh - p.pt;
    int iw0 = ow * p.sw - p.pl;
    int4 pv = int4(int(p.pv_raw & 0xFFu));
    int4 acc = int4(0);
    int cp4 = p.c_pad16 >> 2;
    for (int dy = 0; dy < p.kh; ++dy) {
        int ih = ih0 + dy;
        bool y_ok = (ih >= 0 && ih < p.H);
        size_t row_off = (size_t(n) * p.H + ih) * p.W;
        for (int dx = 0; dx < p.kw; ++dx) {
            int iw = iw0 + dx;
            int4 xv = (y_ok && iw >= 0 && iw < p.W)
                ? int4(x[(row_off + iw) * C4 + c4])
                : pv;
            int4 wv = int4(w_hwc[(size_t(dy) * p.kw + dx) * cp4 + c4]);
            acc += xv * wv;
        }
    }
    int4 ah = (acc << 1) + off32[c4];
    float4 prod = float4(ah) * sc[c4];
    float4 yf = prod + bi[c4];
    size_t dst_v4 = (size_t(nh) * p.OW + ow) * C4 + c4;
    if (p.pm == 20) {
        ((device uchar4*)y)[dst_v4] = uchar4(clamp(rint(yf), float4(0.0f), float4(p.qmax)));
    } else if (p.pm == 23) {
        ((device ushort4*)y)[dst_v4] = ushort4(clamp(rint(yf), float4(0.0f), float4(65535.0f)));
    } else if (p.pm == 230) {
        ((device short4*)y)[dst_v4] = short4(clamp(rint(yf), float4(-32768.0f), float4(32767.0f)));
    } else {
        ((device float4*)y)[dst_v4] = yf;
    }
}

// 4. MaxPool2D (uint8)

struct PoolParams {
    int N, H, W, C, OH, OW, lp, pp;
};

kernel void k_maxpool_u8(
    device const uint8_t* x [[buffer(0)]],
    device uint8_t*       y [[buffer(1)]],
    constant PoolParams&  p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    if (c >= p.C || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    uint8_t mv = 0;
    for (int dy = 0; dy < p.lp; ++dy) {
        size_t row = (size_t(n) * p.H + (oh * p.lp + dy)) * p.W;
        for (int dx = 0; dx < p.pp; ++dx) {
            uint8_t v = x[(row + (ow * p.pp + dx)) * p.C + c];
            mv = max(mv, v);
        }
    }
    y[(size_t(nh) * p.OW + ow) * p.C + c] = mv;
}

kernel void k_maxpool_u8_v4(
    device const uchar4* x [[buffer(0)]],
    device uchar4*       y [[buffer(1)]],
    constant PoolParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int ow = int(gid.y);
    int nh = int(gid.z);
    int C4 = p.C >> 2;
    if (c4 >= C4 || ow >= p.OW || nh >= p.N * p.OH) return;
    int n, oh;
    split_nh(nh, p.N, p.OH, n, oh);

    uchar4 mv = uchar4(0);
    for (int dy = 0; dy < p.lp; ++dy) {
        size_t row = (size_t(n) * p.H + (oh * p.lp + dy)) * p.W;
        for (int dx = 0; dx < p.pp; ++dx) {
            mv = max(mv, x[(row + (ow * p.pp + dx)) * C4 + c4]);
        }
    }
    y[(size_t(nh) * p.OW + ow) * C4 + c4] = mv;
}

// 5. 2D Zero-Division YUV_CCM (NV12/NV21 -> Q12/Q14 4-channel, 8/16-bit)

struct YuvParams {
    int H, W, fmt, shift, qmax, is_u16;
    int32_t M[12];
    int32_t O[4];
};

kernel void k_yuv_ccm(
    device const uint8_t* y_in  [[buffer(0)]],
    device const uint8_t* uv_in [[buffer(1)]],
    device uint8_t*       out   [[buffer(2)]],
    constant YuvParams&   p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int x = int(gid.x);
    int r = int(gid.y);
    if (x >= p.W || r >= p.H) return;
    size_t idx = size_t(r) * p.W + x;
    size_t uv_off = size_t(r >> 1) * p.W + (x & ~1);
    int64_t yv, uv0, uv1;
    if (p.is_u16 != 0) {
        device const uint16_t* y16  = (device const uint16_t*)y_in;
        device const uint16_t* uv16 = (device const uint16_t*)uv_in;
        yv  = int64_t(y16[idx]);
        uv0 = int64_t(uv16[uv_off]);
        uv1 = int64_t(uv16[uv_off + 1]);
    } else {
        yv  = int64_t(y_in[idx]);
        uv0 = int64_t(uv_in[uv_off]);
        uv1 = int64_t(uv_in[uv_off + 1]);
    }
    int64_t u = (p.fmt == 0) ? uv0 : uv1;
    int64_t v = (p.fmt == 0) ? uv1 : uv0;

    int64_t c0 = (int64_t(p.M[0]) * yv + int64_t(p.M[1]) * u + int64_t(p.M[2])  * v + int64_t(p.O[0])) >> p.shift;
    int64_t c1 = (int64_t(p.M[3]) * yv + int64_t(p.M[4]) * u + int64_t(p.M[5])  * v + int64_t(p.O[1])) >> p.shift;
    int64_t c2 = (int64_t(p.M[6]) * yv + int64_t(p.M[7]) * u + int64_t(p.M[8])  * v + int64_t(p.O[2])) >> p.shift;
    int64_t c3 = (int64_t(p.M[9]) * yv + int64_t(p.M[10])* u + int64_t(p.M[11]) * v + int64_t(p.O[3])) >> p.shift;
    int64_t qm = int64_t(p.qmax);
    if (p.is_u16 != 0) {
        ((device ushort4*)out)[idx] = ushort4(
            uint16_t(clamp(c0, int64_t(0), qm)),
            uint16_t(clamp(c1, int64_t(0), qm)),
            uint16_t(clamp(c2, int64_t(0), qm)),
            uint16_t(clamp(c3, int64_t(0), qm)));
    } else {
        ((device uchar4*)out)[idx] = uchar4(
            uint8_t(clamp(c0, int64_t(0), qm)),
            uint8_t(clamp(c1, int64_t(0), qm)),
            uint8_t(clamp(c2, int64_t(0), qm)),
            uint8_t(clamp(c3, int64_t(0), qm)));
    }
}

// 6. FMA SubIP Kernels (32-bit indices, fast scalar-const path)

inline float flush_subnormal_f32(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u) {
        return as_type<float>(u & 0x80000000u);
    }
    return x;
}

struct FmaOffParams { int n, off_len, decode_mode, ftz; };

kernel void k_fma_sub_off(
    device const float* src  [[buffer(0)]],
    device const float* offs [[buffer(1)]],
    device float*       dst  [[buffer(2)]],
    constant FmaOffParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    float v = src[gid];
    if (p.decode_mode == 1 && v >= 128.0f) {
        v -= 256.0f;
    } else if (p.decode_mode == 2 && v >= 32768.0f) {
        v -= 65536.0f;
    } else if (p.decode_mode == 3) {
        int b = int(v);
        v = float(((gid & 1u) == 0u) ? (b & 15) : ((b >> 4) & 15));
    }
    if (p.ftz != 0) {
        v = flush_subnormal_f32(v);
    }
    if (p.off_len > 0) {
        v -= offs[(gid & 7u) % uint(p.off_len)];
    }
    dst[gid] = v;
}

struct FmaStatsParams {
    int gl, times, do_abs, method, pix_rep;
    float scale_f;
};

kernel void k_fma_stats(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant FmaStatsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.times) return;
    size_t base = size_t(gid) * p.gl;
    float rval = 0.0f;
    if (p.method == 0) {
        float2 sum = float2(0.0f, 0.0f);
        for (int j = 0; j < p.gl; ++j) {
            float v = src[base + j];
            if (p.do_abs != 0) v = fabs(v);
            sum = df64_add(sum, v);
        }
        if (p.scale_f != 1.0f) sum = df64_mul_f(sum, p.scale_f);
        rval = sum.x + sum.y;
    } else if (p.method == 1) {
        float mx = (p.do_abs != 0) ? fabs(src[base]) : src[base];
        for (int j = 1; j < p.gl; ++j) {
            float v = (p.do_abs != 0) ? fabs(src[base + j]) : src[base + j];
            if (v > mx) mx = v;
        }
        if (p.scale_f != 1.0f) { float2 pr = two_prod(mx, p.scale_f); rval = pr.x + pr.y; }
        else rval = mx;
    } else if (p.method == 2) {
        float mx = (p.do_abs != 0) ? fabs(src[base]) : src[base];
        int best_idx = 0;
        for (int j = 1; j < p.gl; ++j) {
            float v = (p.do_abs != 0) ? fabs(src[base + j]) : src[base + j];
            if (v > mx) { mx = v; best_idx = j; }
        }
        rval = float(best_idx);
    } else if (p.method == 3) {
        float mn = (p.do_abs != 0) ? fabs(src[base]) : src[base];
        for (int j = 1; j < p.gl; ++j) {
            float v = (p.do_abs != 0) ? fabs(src[base + j]) : src[base + j];
            if (v < mn) mn = v;
        }
        if (p.scale_f != 1.0f) { float2 pr = two_prod(mn, p.scale_f); rval = pr.x + pr.y; }
        else rval = mn;
    } else if (p.method == 4) {
        float mn = (p.do_abs != 0) ? fabs(src[base]) : src[base];
        int best_idx = 0;
        for (int j = 1; j < p.gl; ++j) {
            float v = (p.do_abs != 0) ? fabs(src[base + j]) : src[base + j];
            if (v < mn) { mn = v; best_idx = j; }
        }
        rval = float(best_idx);
    }
    size_t out_base = size_t(gid) * p.pix_rep;
    for (int r = 0; r < p.pix_rep; ++r) dst[out_base + r] = rval;
}

struct FmaBinopParams {
    int n, op_code;
    int a_const, b_const;
    int cal, cbl, ftz;
};

kernel void k_fma_binop(
    device const float* pa [[buffer(0)]],
    device const float* pb [[buffer(1)]],
    device float*       dst [[buffer(2)]],
    constant FmaBinopParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    float va = (p.a_const != 0) ? ((p.cal == 1) ? pa[0] : pa[gid % uint(p.cal)]) : pa[gid];
    float vb = (p.b_const != 0) ? ((p.cbl == 1) ? pb[0] : pb[gid % uint(p.cbl)]) : pb[gid];
    if (p.ftz != 0) {
        va = flush_subnormal_f32(va);
        vb = flush_subnormal_f32(vb);
    }
    float res;
    if (p.op_code == 6)       res = va + vb;
    else if (p.op_code == 7)  res = va - vb;
    else if (p.op_code == 11) res = va * vb;
    else                      res = va / vb;
    if (p.ftz != 0) res = flush_subnormal_f32(res);
    dst[gid] = res;
}

struct FmaIdrcParams { int n, exp_off, in_sign; };

kernel void k_fma_idrc(
    device const float* xin [[buffer(0)]],
    device const float* lut [[buffer(1)]],
    device float*       dst [[buffer(2)]],
    constant FmaIdrcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= p.n) return;
    float scaled = ldexp(xin[gid], p.exp_off);
    float xr = rint(scaled);
    if (p.in_sign != 0) {
        if (isnan(xr)) xr = 0.0f;
        else if (xr < -32768.0f) xr = -32768.0f;
        else if (xr > 32767.0f)  xr = 32767.0f;
        int32_t xi = int32_t(xr);
        uint32_t idx = uint32_t((xi & 0xFFFF) ^ 0x8000);
        dst[gid] = lut[idx];
    } else {
        if (isnan(xr) || xr < 0.0f) xr = 0.0f;
        else if (xr > 65535.0f)     xr = 65535.0f;
        dst[gid] = lut[uint32_t(int32_t(xr))];
    }
}

struct FmaOutParams { int n_copy, target_len, out_mode; };

kernel void k_fma_out(
    device const float* y_ptr [[buffer(0)]],
    device uint8_t*     out   [[buffer(1)]],
    constant FmaOutParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    if (i >= p.target_len) return;
    if (p.out_mode == 5) {
        ((device float*)out)[i] = (i < p.n_copy) ? y_ptr[i] : 0.0f;
    } else if (p.out_mode == 1) {
        if (i < p.n_copy) {
            float yr = rint(y_ptr[i]);
            if (isnan(yr) || yr < 0.0f) yr = 0.0f;
            else if (yr > 255.0f) yr = 255.0f;
            out[i] = uint8_t(yr);
        } else {
            out[i] = 0;
        }
    } else if (p.out_mode == 2) {
        if (i < p.n_copy) {
            float v = y_ptr[i];
            float yr;
            if (isnan(v) || isinf(v)) {
                yr = signbit(v) ? -128.0f : 127.0f;
            } else {
                yr = clamp(rint(v), -128.0f, 127.0f);
            }
            out[i] = as_type<uint8_t>(int8_t(yr));
        } else {
            out[i] = 0;
        }
    } else if (p.out_mode == 3) {
        if (i < p.n_copy) {
            float yr = rint(y_ptr[i]);
            if (isnan(yr) || yr < 0.0f) yr = 0.0f;
            else if (yr > 65535.0f) yr = 65535.0f;
            ((device uint16_t*)out)[i] = uint16_t(yr);
        } else {
            ((device uint16_t*)out)[i] = 0;
        }
    } else if (p.out_mode == 4) {
        if (i < p.n_copy) {
            float v = y_ptr[i];
            float yr;
            if (isnan(v) || isinf(v)) {
                yr = signbit(v) ? -32768.0f : 32767.0f;
            } else {
                yr = clamp(rint(v), -32768.0f, 32767.0f);
            }
            ((device int16_t*)out)[i] = int16_t(yr);
        } else {
            ((device int16_t*)out)[i] = 0;
        }
    }
}

// 7. Pack, Unpack, 3D AreaResize, Affine

struct PackParams { uint32_t n; int mode; };

kernel void k_pack(
    device const uint8_t* x   [[buffer(0)]],
    device uint16_t*      dst [[buffer(1)]],
    constant PackParams&  p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    uint16_t v = uint16_t(x[gid]);
    dst[gid] = (p.mode == 0) ? uint16_t(v << 8) : v;
}

kernel void k_unpack(
    device const uint16_t* x   [[buffer(0)]],
    device uint8_t*        dst [[buffer(1)]],
    constant PackParams&   p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    uint16_t v = x[gid];
    dst[gid] = (p.mode == 0) ? uint8_t(v >> 8) : uint8_t(v & 0xFFu);
}

struct AreaResizeParams {
    int in_h, in_w, out_h, out_w, ch, kw, kh;
    int in_signed, out_signed, shift;
    int64_t bias;
};

kernel void k_area_resize(
    device const uint16_t* x   [[buffer(0)]],
    device uint16_t*       dst [[buffer(1)]],
    constant AreaResizeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int ow = int(gid.y);
    int oh = int(gid.z);
    if (c >= p.ch || ow >= p.out_w || oh >= p.out_h) return;

    int64_t sum = 0;
    for (int dy = 0; dy < p.kh; ++dy) {
        int ih = oh * p.kh + dy;
        if (ih >= p.in_h) continue;
        for (int dx = 0; dx < p.kw; ++dx) {
            int iw = ow * p.kw + dx;
            if (iw >= p.in_w) continue;
            uint16_t v = x[(size_t(ih) * p.in_w + iw) * p.ch + c];
            if (p.in_signed != 0) v ^= 0x8000u;
            sum += int64_t(v);
        }
    }
    int64_t val = (sum + p.bias) >> p.shift;
    if (p.out_signed != 0) val ^= 0x8000;
    dst[(size_t(oh) * p.out_w + ow) * p.ch + c] = uint16_t(val & 0xFFFF);
}

struct BilinearResizeParams {
    uint64_t start_h, step_h, start_w, step_w;
    int in_h, in_w, out_h, out_w, ch, in_signed, out_signed, _pad;
};

kernel void k_bilinear_resize(
    device const uint16_t* x   [[buffer(0)]],
    device uint16_t*       dst [[buffer(1)]],
    constant BilinearResizeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c  = int(gid.x);
    int ow = int(gid.y);
    int oh = int(gid.z);
    if (c >= p.ch || ow >= p.out_w || oh >= p.out_h) return;

    uint64_t py = p.start_h + uint64_t(oh) * p.step_h;
    uint64_t iy = py >> 32u;
    int y0 = (iy >= uint64_t(p.in_h - 1)) ? (p.in_h - 1) : int(iy);
    int y1 = (y0 + 1 < p.in_h) ? (y0 + 1) : (p.in_h - 1);
    uint64_t wy1 = ((py & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
    uint64_t wy0 = 0x10000ull - wy1;

    uint64_t px = p.start_w + uint64_t(ow) * p.step_w;
    uint64_t ix = px >> 32u;
    int x0 = (ix >= uint64_t(p.in_w - 1)) ? (p.in_w - 1) : int(ix);
    int x1 = (x0 + 1 < p.in_w) ? (x0 + 1) : (p.in_w - 1);
    uint64_t wx1 = ((px & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
    uint64_t wx0 = 0x10000ull - wx1;

    uint16_t in_xor  = (p.in_signed  != 0) ? uint16_t(0x8000u) : uint16_t(0u);
    uint16_t out_xor = (p.out_signed != 0) ? uint16_t(0x8000u) : uint16_t(0u);
    size_t row0 = size_t(y0) * p.in_w;
    size_t row1 = size_t(y1) * p.in_w;
    uint64_t p00 = uint64_t(x[(row0 + x0) * p.ch + c] ^ in_xor);
    uint64_t p01 = uint64_t(x[(row0 + x1) * p.ch + c] ^ in_xor);
    uint64_t p10 = uint64_t(x[(row1 + x0) * p.ch + c] ^ in_xor);
    uint64_t p11 = uint64_t(x[(row1 + x1) * p.ch + c] ^ in_xor);
    uint64_t v0 = wy0 * p00 + wy1 * p10;
    uint64_t v1 = wy0 * p01 + wy1 * p11;
    uint64_t h  = wx0 * v0 + wx1 * v1;
    uint16_t val = uint16_t(((h + 0x80000000ull) >> 32u) & 0xFFFFull);
    dst[(size_t(oh) * p.out_w + ow) * p.ch + c] = val ^ out_xor;
}

struct AffineParams {
    uint32_t n;
    int is_signed;
    int64_t k_q8[4];
    int64_t th[4];
    int64_t b_q8[4];
};

kernel void k_affine(
    device const uint16_t* x   [[buffer(0)]],
    device uint16_t*       dst [[buffer(1)]],
    constant AffineParams& p   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    int64_t v = int64_t(x[gid]);
    if (p.is_signed != 0 && (v & 0x8000) != 0) v = 0;
    int c = int(gid & 3u);
    int64_t acc = v * p.k_q8[c] + p.b_q8[c];
    if (acc < 0) dst[gid] = 0;
    else {
        int64_t r = (acc + 128) >> 8;
        dst[gid] = uint16_t(min(r, p.th[c]));
    }
}

// 8. GPU AsmNode Kernels (16-byte copy and 2D/3D coalesced paths)

// 16-byte vectorized contiguous copy (same dtype)
kernel void k_memcpy_u4(
    device const uint4* src [[buffer(0)]],
    device uint4*       dst [[buffer(1)]],
    constant uint32_t&  n_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_u4) return;
    dst[gid] = src[gid];
}

// 2D/3D strided copy/affine for squeezed and coalesced dims (rank <= 3).
struct AsmAffine3DParams {
    uint32_t d0, d1, d2; // grid: (d2, d1, d0), d2 innermost
    uint32_t dst_dt, src_dt;
    int64_t src_base;
    int64_t s0, s1, s2;
    int64_t o0, o1, o2;
};

kernel void k_asm_affine_3d(
    device const uint8_t* src [[buffer(0)]],
    device uint8_t*       dst [[buffer(1)]],
    constant AsmAffine3DParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.d2 || gid.y >= p.d1 || gid.z >= p.d0) return;
    int64_t s_off = p.src_base + int64_t(gid.z) * p.s0 + int64_t(gid.y) * p.s1 + int64_t(gid.x) * p.s2;
    int64_t d_off = int64_t(gid.z) * p.o0 + int64_t(gid.y) * p.o1 + int64_t(gid.x) * p.o2;
    copy_convert_elem(dst, p.dst_dt, d_off, src, p.src_dt, s_off);
}

// 2D/3D scalar fill for squeezed dims (rank <= 3).
struct AsmFill3DParams {
    uint32_t d0, d1, d2;
    uint32_t dst_dt, const_bits;
    int64_t o0, o1, o2;
};

kernel void k_asm_fill_3d(
    device uint8_t* dst [[buffer(0)]],
    constant AsmFill3DParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.d2 || gid.y >= p.d1 || gid.z >= p.d0) return;
    int64_t d_off = int64_t(gid.z) * p.o0 + int64_t(gid.y) * p.o1 + int64_t(gid.x) * p.o2;
    write_raw_bits(dst, p.dst_dt, d_off, p.const_bits);
}

struct AsmCopyParams {
    uint32_t total_elems;
    uint32_t dst_dt, src_dt;
    int ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

kernel void k_asm_copy_flat_to_strided(
    device const uint8_t* src [[buffer(0)]],
    device uint8_t*       dst [[buffer(1)]],
    constant AsmCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    int64_t dst_idx = flat_to_strided_u32(gid, p.ndim, p.is_contig, p.shape, p.dst_strides);
    copy_convert_elem(dst, p.dst_dt, dst_idx, src, p.src_dt, int64_t(gid));
}

struct AsmFillScalarParams {
    uint32_t total_elems;
    uint32_t dst_dt, const_bits;
    int ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

kernel void k_asm_fill_scalar_nd(
    device uint8_t* dst [[buffer(0)]],
    constant AsmFillScalarParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    int64_t dst_idx = flat_to_strided_u32(gid, p.ndim, p.is_contig, p.shape, p.dst_strides);
    write_raw_bits(dst, p.dst_dt, dst_idx, p.const_bits);
}

struct AsmFillPeriodicParams {
    uint32_t total_elems;
    uint32_t dst_dt, period;
    int ndim, is_contig;
    int32_t shape[6];
    int64_t dst_strides[6];
};

kernel void k_asm_fill_periodic_nd(
    device const uint8_t* pat [[buffer(0)]],
    device uint8_t*       dst [[buffer(1)]],
    constant AsmFillPeriodicParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    int64_t dst_idx = flat_to_strided_u32(gid, p.ndim, p.is_contig, p.shape, p.dst_strides);
    int64_t p_idx = int64_t(gid % p.period);
    write_raw_bits(dst, p.dst_dt, dst_idx, read_raw_bits(pat, p.dst_dt, p_idx));
}

struct AsmAffineParams {
    uint32_t total_elems;
    uint32_t dst_dt, src_dt;
    int ndim, is_contig;
    int64_t src_base_off;
    int32_t shape[6];
    int32_t src_strides[6];
    int64_t dst_strides[6];
};

kernel void k_asm_affine_nd(
    device const uint8_t* src [[buffer(0)]],
    device uint8_t*       dst [[buffer(1)]],
    constant AsmAffineParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    uint rem = gid;
    int64_t s_off = p.src_base_off;
    int64_t d_off = 0;
    for (int d = p.ndim - 1; d >= 0; --d) {
        uint s = uint(p.shape[d]);
        uint q = rem / s;
        uint c = rem - q * s;
        rem = q;
        s_off += int64_t(c) * int64_t(p.src_strides[d]);
        d_off += int64_t(c) * p.dst_strides[d];
    }
    copy_convert_elem(dst, p.dst_dt, (p.is_contig != 0) ? int64_t(gid) : d_off, src, p.src_dt, s_off);
}

struct AsmBlockRepeatParams {
    uint32_t total_elems;
    uint32_t dst_dt;
    int ndim, is_contig;
    int32_t shape[6];
    int32_t core_shape[6];
    int32_t reps[6];
    int64_t core_strides[6];
    int64_t dst_strides[6];
};

kernel void k_asm_block_repeat_nd(
    device const uint8_t* core [[buffer(0)]],
    device uint8_t*       dst  [[buffer(1)]],
    constant AsmBlockRepeatParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    uint rem = gid;
    int64_t c_off = 0;
    int64_t d_off = 0;
    for (int d = p.ndim - 1; d >= 0; --d) {
        uint s = uint(p.shape[d]);
        uint q = rem / s;
        uint c = rem - q * s;
        rem = q;
        uint cc = c / uint(p.reps[d]);
        c_off += int64_t(cc) * p.core_strides[d];
        d_off += int64_t(c)  * p.dst_strides[d];
    }
    write_raw_bits(dst, p.dst_dt, (p.is_contig != 0) ? int64_t(gid) : d_off,
                   read_raw_bits(core, p.dst_dt, c_off));
}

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
    int ndim, is_contig, n_runs;
    uint32_t runs_base;
    int32_t shape[6];
    int64_t dst_strides[6];
};

kernel void k_asm_runs_1d(
    device const uint8_t*  input_buf [[buffer(0)]],
    device const uint8_t*  arena_buf [[buffer(1)]],
    device const RunEntry* all_runs  [[buffer(2)]],
    device uint8_t*        dst       [[buffer(3)]],
    constant AsmRunsParams& p        [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    device const RunEntry* runs = all_runs + p.runs_base;
    int lo = 0, hi = p.n_runs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (runs[mid].cursor_start <= gid) lo = mid;
        else hi = mid - 1;
    }
    RunEntry re = runs[lo];
    int64_t dst_idx = flat_to_strided_u32(gid, p.ndim, p.is_contig, p.shape, p.dst_strides);
    if (re.src_kind == 2u) {
        write_raw_bits(dst, p.dst_dt, dst_idx, uint32_t(re.src_byte_off));
    } else {
        device const uint8_t* src_base = (re.src_kind == 0u ? input_buf : arena_buf) + re.src_byte_off;
        int64_t local_i = int64_t(gid - re.cursor_start);
        copy_convert_elem(dst, p.dst_dt, dst_idx, src_base, re.src_dt, local_i);
    }
}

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
    int ndim, is_contig, n_const, n_pool;
    uint32_t pool_base, _pad0;
    int32_t shape[6];
    int64_t dst_strides[6];
};

kernel void k_asm_gather(
    device const uint8_t*         input_buf [[buffer(0)]],
    device const uint8_t*         arena_buf [[buffer(1)]],
    device const uint8_t*         blob_buf  [[buffer(2)]],
    device const int32_t*         gidx      [[buffer(3)]],
    device const GatherPoolEntry* all_pool  [[buffer(4)]],
    device uint8_t*               dst       [[buffer(5)]],
    constant AsmGatherParams&     p         [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_elems) return;
    int32_t gi = gidx[gid];
    int64_t dst_idx = flat_to_strided_u32(gid, p.ndim, p.is_contig, p.shape, p.dst_strides);
    if (gi < p.n_const) {
        device const uint8_t* ctbl = blob_buf + p.const_byte_off;
        write_raw_bits(dst, p.dst_dt, dst_idx, read_raw_bits(ctbl, p.dst_dt, int64_t(gi)));
        return;
    }
    device const GatherPoolEntry* pool = all_pool + p.pool_base;
    int lo = 0, hi = p.n_pool - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (pool[mid].base_idx <= gi) lo = mid;
        else hi = mid - 1;
    }
    GatherPoolEntry pe = pool[lo];
    device const uint8_t* src_base = (pe.src_kind == 0u ? input_buf : arena_buf) + pe.src_byte_off;
    copy_convert_elem(dst, p.dst_dt, dst_idx, src_base, pe.src_dt, int64_t(gi - pe.base_idx));
}

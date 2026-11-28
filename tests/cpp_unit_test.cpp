// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.
//
// Self-contained C++20 unit & cross-backend parity tests for axjoint-emu.
// Exercises container validation and synthetic `.axir` graphs covering every
// OpType and AsmKind across CPU(1T), CPU(4T), and Apple Metal 4 (when present).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "axjoint/axir_format.h"
#include "axjoint/runtime.hpp"

namespace {

int g_failures = 0;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++g_failures;
    }
}

std::string TempPath(const char* name) {
    const char* tmp = std::getenv("TMPDIR");
    std::string dir = (tmp != nullptr && tmp[0] != '\0') ? tmp : "/tmp";
    if (dir.back() != '/') {
        dir.push_back('/');
    }
    return dir + name;
}

float RintEven(float v) { return std::rint(v); }

// Minimal builder for synthetic `.axir` plans used by unit tests.
class SyntheticAxirBuilder {
public:
    std::uint32_t AddString(const std::string& s) {
        const std::uint32_t off = static_cast<std::uint32_t>(strings_.size());
        strings_.insert(strings_.end(), s.begin(), s.end());
        strings_.push_back('\0');
        return off;
    }

    std::int32_t AddBlob(const void* data, std::size_t bytes) {
        const std::size_t rem = blob_arena_.size() & 63u;
        if (rem != 0u) {
            blob_arena_.insert(blob_arena_.end(), 64u - rem, 0u);
        }
        axir::BlobDesc desc{};
        desc.offset = static_cast<std::uint64_t>(blob_arena_.size());
        desc.size = static_cast<std::uint64_t>(bytes);
        const auto* ptr = static_cast<const std::uint8_t*>(data);
        blob_arena_.insert(blob_arena_.end(), ptr, ptr + bytes);
        const std::int32_t id = static_cast<std::int32_t>(blobs_.size());
        blobs_.push_back(desc);
        return id;
    }

    std::int32_t AddInt32Aux(const std::vector<std::int32_t>& vals) {
        const std::int32_t idx = static_cast<std::int32_t>(int32_aux_.size());
        int32_aux_.insert(int32_aux_.end(), vals.begin(), vals.end());
        return idx;
    }

    std::int32_t AddF32Aux(const std::vector<float>& vals) {
        const std::int32_t idx = static_cast<std::int32_t>(f32_aux_.size());
        f32_aux_.insert(f32_aux_.end(), vals.begin(), vals.end());
        return idx;
    }

    std::int32_t AddAsm(const axir::AsmNode& node) {
        const std::int32_t idx = static_cast<std::int32_t>(asm_nodes_.size());
        asm_nodes_.push_back(node);
        return idx;
    }

    std::int32_t AddDirectView(std::int32_t slot, std::uint8_t dtype,
                               const std::vector<std::int32_t>& shape,
                               std::int32_t base_off = 0) {
        axir::AsmNode n{};
        n.kind = axir::kAsmDirectView;
        n.dst_dtype = dtype;
        n.ndim = static_cast<std::uint8_t>(shape.size());
        n.src_slot = slot;
        n.param0 = base_off;
        n.blob_id = -1;
        n.blob_id2 = -1;
        std::uint64_t total = 1u;
        for (int d = 0; d < axir::kMaxDims; ++d) {
            n.shape[d] = (d < static_cast<int>(shape.size())) ? shape[d] : 1;
            if (d < static_cast<int>(shape.size())) {
                total *= static_cast<std::uint64_t>(shape[d]);
            }
        }
        n.total_elems = total;
        return AddAsm(n);
    }

    std::int32_t AddInput(const std::string& name, std::uint32_t dtype,
                          const std::vector<std::int32_t>& shape) {
        axir::OpDesc op{};
        op.op_type = axir::kOpInput;
        op.out_dtype = dtype;
        op.out_ndim = static_cast<std::uint32_t>(shape.size());
        op.last_use_op = 1000;
        std::uint64_t total = 1u;
        for (int d = 0; d < axir::kMaxDims; ++d) {
            op.out_shape[d] = (d < static_cast<int>(shape.size())) ? shape[d] : 1;
            if (d < static_cast<int>(shape.size())) {
                total *= static_cast<std::uint64_t>(shape[d]);
            }
        }
        op.out_elems = total;
        const std::uint32_t off = AddString(name);
        op.i[0] = static_cast<std::int32_t>(off);
        op.i[1] = static_cast<std::int32_t>(off);
        const std::int32_t slot = static_cast<std::int32_t>(ops_.size());
        ops_.push_back(op);
        ++num_inputs_;
        return slot;
    }

    std::int32_t AddOp(axir::OpDesc op) {
        const std::int32_t slot = static_cast<std::int32_t>(ops_.size());
        ops_.push_back(op);
        return slot;
    }

    void AddOutput(const std::string& name, std::uint32_t dtype,
                   const std::vector<std::int32_t>& shape, std::int32_t asm_idx) {
        axir::OutputDesc out{};
        const std::uint32_t off = AddString(name);
        out.gname_off = off;
        out.neu_name_off = off;
        out.out_dtype = dtype;
        out.out_ndim = static_cast<std::uint32_t>(shape.size());
        out.asm_idx = asm_idx;
        std::uint64_t total = 1u;
        for (int d = 0; d < axir::kMaxDims; ++d) {
            out.out_shape[d] = (d < static_cast<int>(shape.size())) ? shape[d] : 1;
            if (d < static_cast<int>(shape.size())) {
                total *= static_cast<std::uint64_t>(shape[d]);
            }
        }
        out.out_elems = total;
        outputs_.push_back(out);
    }

    bool Write(const std::string& path) {
        const std::int32_t num_slots = static_cast<std::int32_t>(ops_.size());
        for (auto& op : ops_) {
            if (op.last_use_op > num_slots) {
                op.last_use_op = num_slots;
            }
        }
        const std::size_t rem = blob_arena_.size() & 63u;
        if (rem != 0u) {
            blob_arena_.insert(blob_arena_.end(), 64u - rem, 0u);
        }

        axir::FileHeader hdr{};
        std::memcpy(hdr.magic, axir::kMagic, 8);
        hdr.version = axir::kVersion;
        hdr.num_slots = static_cast<std::uint32_t>(ops_.size());
        hdr.num_inputs = num_inputs_;
        hdr.num_outputs = static_cast<std::uint32_t>(outputs_.size());
        hdr.num_asm_nodes = static_cast<std::uint32_t>(asm_nodes_.size());
        hdr.num_blobs = static_cast<std::uint32_t>(blobs_.size());
        hdr.string_table_bytes = static_cast<std::uint32_t>(strings_.size());
        hdr.num_int32_aux = static_cast<std::uint32_t>(int32_aux_.size());
        hdr.num_f32_aux = static_cast<std::uint32_t>(f32_aux_.size());
        hdr.blob_data_bytes = static_cast<std::uint64_t>(blob_arena_.size());

        std::vector<std::uint8_t> buf;
        auto append = [&](const void* p, std::size_t n) {
            if (n == 0u) return;
            const auto* b = static_cast<const std::uint8_t*>(p);
            buf.insert(buf.end(), b, b + n);
        };
        append(&hdr, sizeof(hdr));
        append(ops_.data(), ops_.size() * sizeof(axir::OpDesc));
        append(outputs_.data(), outputs_.size() * sizeof(axir::OutputDesc));
        append(asm_nodes_.data(), asm_nodes_.size() * sizeof(axir::AsmNode));
        append(blobs_.data(), blobs_.size() * sizeof(axir::BlobDesc));
        append(strings_.data(), strings_.size());
        append(int32_aux_.data(), int32_aux_.size() * sizeof(std::int32_t));
        append(f32_aux_.data(), f32_aux_.size() * sizeof(float));
        const std::size_t pre_pad = (64u - (buf.size() & 63u)) & 63u;
        buf.insert(buf.end(), pre_pad, 0u);
        append(blob_arena_.data(), blob_arena_.size());

        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        os.write(reinterpret_cast<const char*>(buf.data()),
                 static_cast<std::streamsize>(buf.size()));
        return static_cast<bool>(os);
    }

private:
    std::uint32_t num_inputs_ = 0u;
    std::vector<axir::OpDesc> ops_;
    std::vector<axir::OutputDesc> outputs_;
    std::vector<axir::AsmNode> asm_nodes_;
    std::vector<axir::BlobDesc> blobs_;
    std::vector<char> strings_;
    std::vector<std::int32_t> int32_aux_;
    std::vector<float> f32_aux_;
    std::vector<std::uint8_t> blob_arena_;
};

// Pack (oc, kh, kw, ic) int8 weights into kWeightLayoutSme16x4:
// (group=1, ceil(oc/16), ceil(K/4), 16, 4) where K = kh*kw*ic.
std::vector<std::int8_t> PackSme16x4(const std::vector<std::int8_t>& w_okkc,
                                     int oc, int kh, int kw, int ic) {
    const int K = kh * kw * ic;
    const int k4 = (K + 3) / 4;
    const int n_oc16 = (oc + 15) / 16;
    std::vector<std::int8_t> packed(static_cast<std::size_t>(n_oc16 * k4 * 64), 0);
    for (int o = 0; o < oc; ++o) {
        const int panel = o / 16;
        const int lane = o % 16;
        for (int k = 0; k < K; ++k) {
            const int kb = k / 4;
            const int kl = k % 4;
            packed[static_cast<std::size_t>(((panel * k4 + kb) * 64) + lane * 4 + kl)] =
                w_okkc[static_cast<std::size_t>(o * K + k)];
        }
    }
    return packed;
}

void VerifyCrossBackend(const std::string& path,
                        const std::vector<const void*>& in_ptrs,
                        const std::vector<std::vector<std::uint8_t>>& expected_outs,
                        const char* label) {
    std::string err;
    auto cpu = axjoint::Runtime::Load(path, axjoint::ExecutionBackend::kCpu, &err);
    Check(cpu != nullptr, label);
    if (!cpu) {
        std::fprintf(stderr, "  load failed (%s): %s\n", label, err.c_str());
        return;
    }

    auto run_and_check = [&](axjoint::Runtime& rt, int threads, const char* tag) {
        std::vector<std::vector<std::uint8_t>> outs;
        std::vector<void*> out_ptrs;
        for (const auto& info : rt.outputs()) {
            outs.emplace_back(info.ByteSize(), 0u);
        }
        for (auto& buf : outs) {
            out_ptrs.push_back(buf.data());
        }
        std::string rerr;
        Check(rt.Run(in_ptrs.data(), out_ptrs.data(), threads, &rerr), tag);
        for (std::size_t i = 0; i < expected_outs.size(); ++i) {
            if (outs[i] != expected_outs[i]) {
                std::fprintf(stderr, "FAIL: [%s/%s] output %zu mismatch\n", label, tag, i);
                ++g_failures;
            }
        }
    };

    run_and_check(*cpu, 1, "cpu-1t");
    run_and_check(*cpu, 4, "cpu-4t");

    if (axjoint::Runtime::MetalAvailable()) {
        auto metal = axjoint::Runtime::Load(path, axjoint::ExecutionBackend::kMetal, &err);
        Check(metal != nullptr, "Metal Load succeeds");
        if (metal) {
            run_and_check(*metal, 1, "metal4");
        }
    }
    std::printf("  [PASS] %s (cpu=%s, metal=%s)\n", label,
                axjoint::Runtime::CpuBackendName(),
                axjoint::Runtime::MetalAvailable() ? "metal4-mpp" : "n/a");
}

void TestContainerValidation() {
    Check(axir_load("/nonexistent/does-not-exist.axir") == nullptr,
          "axir_load rejects missing file");

    std::string err;
    Check(axjoint::Runtime::Load("/nonexistent/does-not-exist.axir",
                                 axjoint::ExecutionBackend::kCpu, &err) == nullptr,
          "Runtime::Load rejects missing file");
    Check(!err.empty(), "Runtime::Load fills error string");

    const std::string junk = TempPath("axjoint_invalid_test.axir");
    {
        std::ofstream os(junk, std::ios::binary | std::ios::trunc);
        os.write("BADMAGIC-not-an-axir-file", 25);
    }
    Check(axir_load(junk.c_str()) == nullptr, "rejects bad magic");

    {
        axir::FileHeader h{};
        std::memcpy(h.magic, axir::kMagic, 8);
        h.version = axir::kVersion + 1u;
        std::ofstream os(junk, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    Check(axir_load(junk.c_str()) == nullptr, "rejects bad version");

    {
        axir::FileHeader h{};
        std::memcpy(h.magic, axir::kMagic, 8);
        h.version = axir::kVersion;
        h.num_slots = 1u;
        h.num_inputs = 2u;  // invalid: inputs > slots
        std::ofstream os(junk, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(&h), sizeof(h));
    }
    Check(axir_load(junk.c_str()) == nullptr, "rejects num_inputs > num_slots");
    std::remove(junk.c_str());
    std::printf("  [PASS] container validation\n");
}

void TestSyntheticConvAndPool() {
    // 1x6x6x4 u8 -> 3x3 conv (pad=1, stride=1, oc=18) -> u8 + 2x2 post-pool -> 1x3x3x18 u8
    // Also test a depthwise 3x3 conv (18ch -> 18ch) -> f32 output.
    const int H = 6, W = 6, C = 4, OC = 18, KH = 3, KW = 3;
    std::vector<std::uint8_t> in_u8(static_cast<std::size_t>(H * W * C));
    for (std::size_t i = 0; i < in_u8.size(); ++i) {
        in_u8[i] = static_cast<std::uint8_t>((i * 37u + 13u) & 0xFFu);
    }

    const int K = KH * KW * C;
    std::vector<std::int8_t> w1(static_cast<std::size_t>(OC * K));
    for (std::size_t i = 0; i < w1.size(); ++i) {
        w1[i] = static_cast<std::int8_t>(static_cast<int>((i * 19u + 7u) % 21u) - 10);
    }
    const int oc_pad16 = ((OC + 15) / 16) * 16;
    std::vector<float> sc1(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<float> bi1(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<std::int32_t> off1(static_cast<std::size_t>(oc_pad16), 0);
    for (int o = 0; o < OC; ++o) {
        sc1[o] = 0.004f + 0.0005f * static_cast<float>(o % 5);
        bi1[o] = 120.0f + static_cast<float>(o - 9);
        std::int32_t wsum = 0;
        for (int k = 0; k < K; ++k) wsum += static_cast<std::int32_t>(w1[o * K + k]);
        off1[o] = -255 * wsum;
    }

    // Exact reference for conv1 + 2x2 maxpool
    const std::uint8_t pv = 127u;
    std::vector<std::uint8_t> pre_pool(static_cast<std::size_t>(H * W * OC), 0u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int o = 0; o < OC; ++o) {
                std::uint32_t acc = 0u;
                for (int dy = 0; dy < KH; ++dy) {
                    for (int dx = 0; dx < KW; ++dx) {
                        const int iy = y + dy - 1;
                        const int ix = x + dx - 1;
                        for (int c = 0; c < C; ++c) {
                            const std::uint8_t xv =
                                (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                    ? in_u8[(iy * W + ix) * C + c]
                                    : pv;
                            const std::int32_t wv = w1[o * K + (dy * KW + dx) * C + c];
                            acc += static_cast<std::uint32_t>(static_cast<std::int32_t>(xv) * wv);
                        }
                    }
                }
                const std::int32_t h = static_cast<std::int32_t>(
                    (acc << 1) + static_cast<std::uint32_t>(off1[o]));
                float yf = static_cast<float>(h) * sc1[o] + bi1[o];
                yf = std::clamp(RintEven(yf), 0.0f, 255.0f);
                pre_pool[(y * W + x) * OC + o] = static_cast<std::uint8_t>(yf);
            }
        }
    }
    const int OH = H / 2, OW = W / 2;
    std::vector<std::uint8_t> pool_ref(static_cast<std::size_t>(OH * OW * OC), 0u);
    for (int y = 0; y < OH; ++y) {
        for (int x = 0; x < OW; ++x) {
            for (int o = 0; o < OC; ++o) {
                std::uint8_t m = 0u;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        m = std::max(m, pre_pool[((y * 2 + dy) * W + (x * 2 + dx)) * OC + o]);
                    }
                }
                pool_ref[(y * OW + x) * OC + o] = m;
            }
        }
    }

    // Depthwise 3x3 (pad=1, stride=1) -> f32 output
    std::vector<std::int8_t> w_dw(static_cast<std::size_t>(KH * KW * oc_pad16), 0);
    std::vector<float> sc2(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<float> bi2(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<std::int32_t> off2(static_cast<std::size_t>(oc_pad16), 0);
    for (int o = 0; o < OC; ++o) {
        sc2[o] = 0.01f;
        bi2[o] = -0.25f * static_cast<float>(o);
        std::int32_t wsum = 0;
        for (int dy = 0; dy < KH; ++dy) {
            for (int dx = 0; dx < KW; ++dx) {
                const std::int8_t wv = static_cast<std::int8_t>(((o + dy * 3 + dx) % 7) - 3);
                w_dw[(dy * KW + dx) * oc_pad16 + o] = wv;
                wsum += wv;
            }
        }
        off2[o] = -255 * wsum;
    }
    std::vector<float> dw_ref(static_cast<std::size_t>(OH * OW * OC), 0.0f);
    for (int y = 0; y < OH; ++y) {
        for (int x = 0; x < OW; ++x) {
            for (int o = 0; o < OC; ++o) {
                std::uint32_t acc = 0u;
                for (int dy = 0; dy < KH; ++dy) {
                    for (int dx = 0; dx < KW; ++dx) {
                        const int iy = y + dy - 1;
                        const int ix = x + dx - 1;
                        const std::uint8_t xv =
                            (iy >= 0 && iy < OH && ix >= 0 && ix < OW)
                                ? pool_ref[(iy * OW + ix) * OC + o]
                                : 0u;
                        const std::int32_t wv = w_dw[(dy * KW + dx) * oc_pad16 + o];
                        acc += static_cast<std::uint32_t>(static_cast<std::int32_t>(xv) * wv);
                    }
                }
                const std::int32_t h = static_cast<std::int32_t>(
                    (acc << 1) + static_cast<std::uint32_t>(off2[o]));
                dw_ref[(y * OW + x) * OC + o] = static_cast<float>(h) * sc2[o] + bi2[o];
            }
        }
    }

    SyntheticAxirBuilder b;
    const std::int32_t s_in = b.AddInput("x", axir::kDtypeU8, {1, H, W, C});
    const auto w1_pack = PackSme16x4(w1, OC, KH, KW, C);
    axir::OpDesc c1{};
    c1.op_type = axir::kOpConv;
    c1.out_dtype = axir::kDtypeU8;
    c1.out_elems = static_cast<std::uint64_t>(OH * OW * OC);
    c1.out_ndim = 4u;
    c1.last_use_op = 1000;
    c1.out_shape[0] = 1; c1.out_shape[1] = OH; c1.out_shape[2] = OW; c1.out_shape[3] = OC;
    c1.out_shape[4] = 1; c1.out_shape[5] = 1;
    c1.i[0] = b.AddDirectView(s_in, axir::kDtypeU8, {1, H, W, C});
    c1.i[1] = 1; c1.i[2] = H; c1.i[3] = W; c1.i[4] = C;
    c1.i[5] = OH; c1.i[6] = OW; c1.i[7] = OC;
    c1.i[8] = H; c1.i[9] = W;
    c1.i[10] = KH; c1.i[11] = KW; c1.i[12] = 1; c1.i[13] = 1;
    c1.i[14] = 1; c1.i[15] = 1; c1.i[16] = 1; c1.i[17] = 1;
    c1.i[18] = 1; c1.i[19] = pv; c1.i[20] = 8; c1.i[21] = 20; c1.i[22] = 8;
    c1.i[23] = 2; c1.i[24] = 2; c1.i[25] = axir::kWeightLayoutSme16x4;
    c1.i[26] = b.AddBlob(w1_pack.data(), w1_pack.size());
    c1.i[27] = b.AddBlob(sc1.data(), sc1.size() * sizeof(float));
    c1.i[28] = b.AddBlob(bi1.data(), bi1.size() * sizeof(float));
    c1.i[29] = b.AddBlob(off1.data(), off1.size() * sizeof(std::int32_t));
    const std::int32_t s_c1 = b.AddOp(c1);

    axir::OpDesc c2{};
    c2.op_type = axir::kOpConv;
    c2.out_dtype = axir::kDtypeF32;
    c2.out_elems = static_cast<std::uint64_t>(OH * OW * OC);
    c2.out_ndim = 4u;
    c2.last_use_op = 1000;
    c2.out_shape[0] = 1; c2.out_shape[1] = OH; c2.out_shape[2] = OW; c2.out_shape[3] = OC;
    c2.out_shape[4] = 1; c2.out_shape[5] = 1;
    c2.i[0] = b.AddDirectView(s_c1, axir::kDtypeU8, {1, OH, OW, OC});
    c2.i[1] = 1; c2.i[2] = OH; c2.i[3] = OW; c2.i[4] = OC;
    c2.i[5] = OH; c2.i[6] = OW; c2.i[7] = OC;
    c2.i[8] = OH; c2.i[9] = OW;
    c2.i[10] = KH; c2.i[11] = KW; c2.i[12] = 1; c2.i[13] = 1;
    c2.i[14] = 1; c2.i[15] = 1; c2.i[16] = 1; c2.i[17] = 1;
    c2.i[18] = OC; c2.i[19] = 0; c2.i[20] = 8; c2.i[21] = 26; c2.i[22] = 32;
    c2.i[23] = 1; c2.i[24] = 1; c2.i[25] = axir::kWeightLayoutDwHwc;
    c2.i[26] = b.AddBlob(w_dw.data(), w_dw.size());
    c2.i[27] = b.AddBlob(sc2.data(), sc2.size() * sizeof(float));
    c2.i[28] = b.AddBlob(bi2.data(), bi2.size() * sizeof(float));
    c2.i[29] = b.AddBlob(off2.data(), off2.size() * sizeof(std::int32_t));
    const std::int32_t s_c2 = b.AddOp(c2);

    b.AddOutput("y_u8", axir::kDtypeU8, {1, OH, OW, OC},
                b.AddDirectView(s_c1, axir::kDtypeU8, {1, OH, OW, OC}));
    b.AddOutput("y_f32", axir::kDtypeF32, {1, OH, OW, OC},
                b.AddDirectView(s_c2, axir::kDtypeF32, {1, OH, OW, OC}));

    const std::string p = TempPath("axjoint_synth_conv.axir");
    Check(b.Write(p), "write synthetic conv .axir");
    std::vector<std::uint8_t> dw_bytes(dw_ref.size() * sizeof(float));
    std::memcpy(dw_bytes.data(), dw_ref.data(), dw_bytes.size());
    VerifyCrossBackend(p, {in_u8.data()}, {pool_ref, dw_bytes}, "synthetic conv+pool+dw");
    std::remove(p.c_str());
}

void TestSyntheticSubIpsAndU16Conv() {
    // NV12 (H=4, W=4) -> YUV_CCM -> PACK(u8->u16) -> AREA_RESIZE(2x2) -> AFFINE -> UNPACK(u16->u8) -> FMA(add const)
    const int H = 4, W = 4;
    std::vector<std::uint8_t> nv12(static_cast<std::size_t>((H * 3 / 2) * W));
    for (std::size_t i = 0; i < nv12.size(); ++i) {
        nv12[i] = static_cast<std::uint8_t>((i * 29u + 50u) & 0xFFu);
    }

    // Identity-like Q12 matrix: ch0=Y, ch1=U, ch2=V, ch3=0
    const std::int32_t M[12] = {4096, 0, 0, 0, 4096, 0, 0, 0, 4096, 0, 0, 0};
    const std::int32_t O[4] = {0, 0, 0, 0};
    std::vector<std::uint8_t> yuv_ref(static_cast<std::size_t>(H * W * 4), 0u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const std::uint8_t Y = nv12[y * W + x];
            const std::uint8_t U = nv12[H * W + (y / 2) * W + (x & ~1)];
            const std::uint8_t V = nv12[H * W + (y / 2) * W + (x & ~1) + 1];
            yuv_ref[(y * W + x) * 4 + 0] = Y;
            yuv_ref[(y * W + x) * 4 + 1] = U;
            yuv_ref[(y * W + x) * 4 + 2] = V;
            yuv_ref[(y * W + x) * 4 + 3] = 0u;
        }
    }

    // PACK mode 0 (v << 8) -> AREA_RESIZE 2x2 -> AFFINE(k=256, b=0, th=65535) -> UNPACK mode 0 (v >> 8)
    const int OH = 2, OW = 2;
    std::vector<std::uint8_t> resize_ref(static_cast<std::size_t>(OH * OW * 4), 0u);
    for (int y = 0; y < OH; ++y) {
        for (int x = 0; x < OW; ++x) {
            for (int c = 0; c < 4; ++c) {
                std::uint32_t sum = 0u;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        sum += static_cast<std::uint32_t>(
                                   yuv_ref[((y * 2 + dy) * W + (x * 2 + dx)) * 4 + c])
                               << 8;
                    }
                }
                const std::uint16_t avg = static_cast<std::uint16_t>((sum + 2u) >> 2);
                const std::int64_t aff = ((static_cast<std::int64_t>(avg) * 256 + 128) >> 8);
                const std::uint16_t clamped = static_cast<std::uint16_t>(
                    std::clamp<std::int64_t>(aff, 0, 65535));
                resize_ref[(y * OW + x) * 4 + c] = static_cast<std::uint8_t>(clamped >> 8);
            }
        }
    }

    // FMA: out = ch0 + 1.5f (copy f32 output mode 5)
    std::vector<float> fma_ref(resize_ref.size());
    for (std::size_t i = 0; i < resize_ref.size(); ++i) {
        fma_ref[i] = static_cast<float>(resize_ref[i]) + 1.5f;
    }

    SyntheticAxirBuilder b;
    const std::int32_t s_in = b.AddInput("nv12", axir::kDtypeU8, {1, H * 3 / 2, W, 1});
    const std::int32_t asm_y = b.AddDirectView(s_in, axir::kDtypeU8, {1, H, W, 1}, 0);
    const std::int32_t asm_uv = b.AddDirectView(s_in, axir::kDtypeU8, {1, H / 2, W, 1}, H * W);

    axir::OpDesc op_yuv{};
    op_yuv.op_type = axir::kOpYuvCcm;
    op_yuv.out_dtype = axir::kDtypeU8;
    op_yuv.out_elems = static_cast<std::uint64_t>(H * W * 4);
    op_yuv.out_ndim = 4u;
    op_yuv.last_use_op = 1000;
    op_yuv.out_shape[0] = 1; op_yuv.out_shape[1] = H; op_yuv.out_shape[2] = W; op_yuv.out_shape[3] = 4;
    op_yuv.out_shape[4] = 1; op_yuv.out_shape[5] = 1;
    op_yuv.i[0] = asm_y; op_yuv.i[1] = asm_uv;
    op_yuv.i[2] = H; op_yuv.i[3] = W; op_yuv.i[4] = 0;
    for (int k = 0; k < 12; ++k) op_yuv.i[5 + k] = M[k];
    for (int k = 0; k < 4; ++k) op_yuv.i[17 + k] = O[k];
    const std::int32_t s_yuv = b.AddOp(op_yuv);

    axir::OpDesc op_pack{};
    op_pack.op_type = axir::kOpPack;
    op_pack.out_dtype = axir::kDtypeU16;
    op_pack.out_elems = static_cast<std::uint64_t>(H * W * 4);
    op_pack.out_ndim = 4u;
    op_pack.last_use_op = 1000;
    op_pack.out_shape[0] = 1; op_pack.out_shape[1] = H; op_pack.out_shape[2] = W; op_pack.out_shape[3] = 4;
    op_pack.out_shape[4] = 1; op_pack.out_shape[5] = 1;
    op_pack.i[0] = b.AddDirectView(s_yuv, axir::kDtypeU8, {1, H, W, 4});
    op_pack.i[1] = 0;
    const std::int32_t s_pack = b.AddOp(op_pack);

    axir::OpDesc op_ar{};
    op_ar.op_type = axir::kOpAreaResize;
    op_ar.out_dtype = axir::kDtypeU16;
    op_ar.out_elems = static_cast<std::uint64_t>(OH * OW * 4);
    op_ar.out_ndim = 4u;
    op_ar.last_use_op = 1000;
    op_ar.out_shape[0] = 1; op_ar.out_shape[1] = OH; op_ar.out_shape[2] = OW; op_ar.out_shape[3] = 4;
    op_ar.out_shape[4] = 1; op_ar.out_shape[5] = 1;
    op_ar.i[0] = b.AddDirectView(s_pack, axir::kDtypeU16, {1, H, W, 4});
    op_ar.i[1] = H; op_ar.i[2] = W; op_ar.i[3] = OH; op_ar.i[4] = OW;
    op_ar.i[5] = 4; op_ar.i[6] = 2; op_ar.i[7] = 2; op_ar.i[8] = 0; op_ar.i[9] = 0;
    const std::int32_t s_ar = b.AddOp(op_ar);

    axir::OpDesc op_aff{};
    op_aff.op_type = axir::kOpAffine;
    op_aff.out_dtype = axir::kDtypeU16;
    op_aff.out_elems = static_cast<std::uint64_t>(OH * OW * 4);
    op_aff.out_ndim = 4u;
    op_aff.last_use_op = 1000;
    op_aff.out_shape[0] = 1; op_aff.out_shape[1] = OH; op_aff.out_shape[2] = OW; op_aff.out_shape[3] = 4;
    op_aff.out_shape[4] = 1; op_aff.out_shape[5] = 1;
    op_aff.i[0] = b.AddDirectView(s_ar, axir::kDtypeU16, {1, OH, OW, 4});
    op_aff.i[1] = 0;
    for (int k = 0; k < 4; ++k) {
        op_aff.i[2 + k] = 256;
        op_aff.i[6 + k] = 65535;
        op_aff.l[k] = 0;
    }
    const std::int32_t s_aff = b.AddOp(op_aff);

    axir::OpDesc op_unp{};
    op_unp.op_type = axir::kOpUnpack;
    op_unp.out_dtype = axir::kDtypeU8;
    op_unp.out_elems = static_cast<std::uint64_t>(OH * OW * 4);
    op_unp.out_ndim = 4u;
    op_unp.last_use_op = 1000;
    op_unp.out_shape[0] = 1; op_unp.out_shape[1] = OH; op_unp.out_shape[2] = OW; op_unp.out_shape[3] = 4;
    op_unp.out_shape[4] = 1; op_unp.out_shape[5] = 1;
    op_unp.i[0] = b.AddDirectView(s_aff, axir::kDtypeU16, {1, OH, OW, 4});
    op_unp.i[1] = 0;
    const std::int32_t s_unp = b.AddOp(op_unp);

    const std::int32_t c_idx = b.AddF32Aux({1.5f});
    // Crossbar wiring: (Add0 <- Ch0), (Add1 <- Const 1.5), (FMA0_l <- Add)
    const std::int32_t w_idx = b.AddInt32Aux({
        2, 0, 0, 0,
        3, 14, c_idx, 1,
        0, 6, 0, 0,
    });
    axir::OpDesc op_fma{};
    op_fma.op_type = axir::kOpFma;
    op_fma.out_dtype = axir::kDtypeF32;
    op_fma.out_elems = static_cast<std::uint64_t>(OH * OW * 4);
    op_fma.out_ndim = 1u;
    op_fma.last_use_op = 1000;
    op_fma.out_shape[0] = OH * OW * 4;
    for (int d = 1; d < 6; ++d) op_fma.out_shape[d] = 1;
    op_fma.i[0] = b.AddDirectView(s_unp, axir::kDtypeF32, {OH * OW * 4});
    op_fma.i[1] = -1; op_fma.i[2] = -1; op_fma.i[3] = -1;
    op_fma.i[4] = OH * OW * 4;
    op_fma.i[26] = -1;  // no IDRC LUT blob
    op_fma.i[27] = 5;   // copy f32 output
    op_fma.i[28] = 3;   // 3 wiring entries
    op_fma.i[29] = w_idx;
    const std::int32_t s_fma = b.AddOp(op_fma);

    b.AddOutput("out", axir::kDtypeF32, {OH * OW * 4},
                b.AddDirectView(s_fma, axir::kDtypeF32, {OH * OW * 4}));

    const std::string p = TempPath("axjoint_synth_subip.axir");
    Check(b.Write(p), "write synthetic subip .axir");
    std::vector<std::uint8_t> fma_bytes(fma_ref.size() * sizeof(float));
    std::memcpy(fma_bytes.data(), fma_ref.data(), fma_bytes.size());
    VerifyCrossBackend(p, {nv12.data()}, {fma_bytes}, "synthetic yuv+pack+resize+affine+unpack+fma");
    std::remove(p.c_str());
}

void TestBilinearResizeAndMetalAsmEdges() {
    // 1) kOpBilinearResize with non-zero sub-pixel start offsets, non-power-of-two
    //    geometry (5x7x6 -> 9x13x6), and signed XOR toggling (in_signed=1, out_signed=1).
    const int in_h = 5, in_w = 7, ch = 6;
    const int out_h = 9, out_w = 13;
    const std::uint64_t step_h = (static_cast<std::uint64_t>(in_h - 1) << 32u) /
                                 static_cast<std::uint64_t>(out_h - 1);
    const std::uint64_t step_w = (static_cast<std::uint64_t>(in_w - 1) << 32u) /
                                 static_cast<std::uint64_t>(out_w - 1);
    const std::uint64_t start_h = 0x35001234ull;
    const std::uint64_t start_w = 0x7FFF8001ull;

    std::vector<std::uint16_t> in_u16(static_cast<std::size_t>(in_h * in_w * ch));
    for (std::size_t i = 0; i < in_u16.size(); ++i) {
        in_u16[i] = static_cast<std::uint16_t>((i * 4099u + 173u) & 0xFFFFu);
    }

    std::vector<std::uint16_t> br_ref(static_cast<std::size_t>(out_h * out_w * ch), 0u);
    for (int oh = 0; oh < out_h; ++oh) {
        const std::uint64_t py = start_h + static_cast<std::uint64_t>(oh) * step_h;
        const std::uint64_t iy = py >> 32u;
        const int y0 = (iy >= static_cast<std::uint64_t>(in_h - 1)) ? (in_h - 1) : static_cast<int>(iy);
        const int y1 = (y0 + 1 < in_h) ? (y0 + 1) : (in_h - 1);
        const std::uint64_t wy1 = ((py & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
        const std::uint64_t wy0 = 0x10000ull - wy1;
        for (int ow = 0; ow < out_w; ++ow) {
            const std::uint64_t px = start_w + static_cast<std::uint64_t>(ow) * step_w;
            const std::uint64_t ix = px >> 32u;
            const int x0 = (ix >= static_cast<std::uint64_t>(in_w - 1)) ? (in_w - 1) : static_cast<int>(ix);
            const int x1 = (x0 + 1 < in_w) ? (x0 + 1) : (in_w - 1);
            const std::uint64_t wx1 = ((px & 0xFFFFFFFFull) + 0x8000ull) >> 16u;
            const std::uint64_t wx0 = 0x10000ull - wx1;
            for (int c = 0; c < ch; ++c) {
                const std::uint64_t p00 = static_cast<std::uint64_t>(in_u16[(y0 * in_w + x0) * ch + c] ^ 0x8000u);
                const std::uint64_t p01 = static_cast<std::uint64_t>(in_u16[(y0 * in_w + x1) * ch + c] ^ 0x8000u);
                const std::uint64_t p10 = static_cast<std::uint64_t>(in_u16[(y1 * in_w + x0) * ch + c] ^ 0x8000u);
                const std::uint64_t p11 = static_cast<std::uint64_t>(in_u16[(y1 * in_w + x1) * ch + c] ^ 0x8000u);
                const std::uint64_t v0 = wy0 * p00 + wy1 * p10;
                const std::uint64_t v1 = wy0 * p01 + wy1 * p11;
                const std::uint64_t h = wx0 * v0 + wx1 * v1;
                const std::uint16_t val = static_cast<std::uint16_t>(((h + 0x80000000ull) >> 32u) & 0xFFFFull);
                br_ref[(oh * out_w + ow) * ch + c] = static_cast<std::uint16_t>(val ^ 0x8000u);
            }
        }
    }

    // 2) Nested 2-level kAsmBlockRepeat (2x1x4 -> repeat(4,1,1) -> repeat(1,3,1) = 8x3x4)
    //    plus a 20-source kAsmGather (regression for >16 pool entries on Metal).
    SyntheticAxirBuilder b;
    const std::int32_t s_in = b.AddInput("x_u16", axir::kDtypeU16, {in_h, in_w, ch});

    axir::OpDesc op_br{};
    op_br.op_type = axir::kOpBilinearResize;
    op_br.out_dtype = axir::kDtypeU16;
    op_br.out_elems = static_cast<std::uint64_t>(out_h * out_w * ch);
    op_br.out_ndim = 3u;
    op_br.last_use_op = 1000;
    op_br.out_shape[0] = out_h; op_br.out_shape[1] = out_w; op_br.out_shape[2] = ch;
    op_br.out_shape[3] = 1; op_br.out_shape[4] = 1; op_br.out_shape[5] = 1;
    op_br.i[0] = b.AddDirectView(s_in, axir::kDtypeU16, {in_h, in_w, ch});
    op_br.i[1] = in_h; op_br.i[2] = in_w;
    op_br.i[3] = out_h; op_br.i[4] = out_w;
    op_br.i[5] = ch;
    op_br.i[6] = 1; op_br.i[7] = 1;
    op_br.l[0] = static_cast<std::int64_t>(start_h);
    op_br.l[1] = static_cast<std::int64_t>(step_h);
    op_br.l[2] = static_cast<std::int64_t>(start_w);
    op_br.l[3] = static_cast<std::int64_t>(step_w);
    const std::int32_t s_br = b.AddOp(op_br);

    // Create 20 small unpack ops (each 8 u8 elems) to feed a 20-source kAsmGather.
    std::vector<std::int32_t> pool_slots;
    std::vector<std::uint8_t> gather_ref(20u * 4u, 0u);
    for (int k = 0; k < 20; ++k) {
        axir::OpDesc u{};
        u.op_type = axir::kOpUnpack;
        u.out_dtype = axir::kDtypeU8;
        u.out_elems = 4u;
        u.out_ndim = 1u;
        u.last_use_op = 1000;
        u.out_shape[0] = 4;
        for (int d = 1; d < 6; ++d) u.out_shape[d] = 1;
        u.i[0] = b.AddDirectView(s_br, axir::kDtypeU16, {4}, k * 4);
        u.i[1] = (k & 1);
        pool_slots.push_back(b.AddOp(u));
        for (int j = 0; j < 4; ++j) {
            const std::uint16_t v = br_ref[static_cast<std::size_t>(k * 4 + j)];
            gather_ref[static_cast<std::size_t>(k * 4 + j)] =
                (k & 1) ? static_cast<std::uint8_t>(v & 0xFFu) : static_cast<std::uint8_t>(v >> 8u);
        }
    }

    // Nested BlockRepeat over first 8 u16 elems (2x1x4 -> 8x1x4 -> 8x3x4).
    const std::int32_t asm_leaf = b.AddDirectView(s_br, axir::kDtypeU16, {2, 1, 4}, 0);
    axir::AsmNode rep1{};
    rep1.kind = axir::kAsmBlockRepeat;
    rep1.dst_dtype = axir::kDtypeU16;
    rep1.ndim = 3u;
    rep1.src_slot = asm_leaf;
    rep1.blob_id = -1; rep1.blob_id2 = -1;
    rep1.aux_idx = b.AddInt32Aux({4, 1, 1});
    rep1.shape[0] = 8; rep1.shape[1] = 1; rep1.shape[2] = 4;
    rep1.shape[3] = 1; rep1.shape[4] = 1; rep1.shape[5] = 1;
    rep1.total_elems = 32u;
    const std::int32_t asm_rep1 = b.AddAsm(rep1);

    axir::AsmNode rep2{};
    rep2.kind = axir::kAsmBlockRepeat;
    rep2.dst_dtype = axir::kDtypeU16;
    rep2.ndim = 3u;
    rep2.src_slot = asm_rep1;
    rep2.blob_id = -1; rep2.blob_id2 = -1;
    rep2.aux_idx = b.AddInt32Aux({1, 3, 1});
    rep2.shape[0] = 8; rep2.shape[1] = 3; rep2.shape[2] = 4;
    rep2.shape[3] = 1; rep2.shape[4] = 1; rep2.shape[5] = 1;
    rep2.total_elems = 96u;
    const std::int32_t asm_rep2 = b.AddAsm(rep2);

    std::vector<std::uint16_t> rep_ref(96u, 0u);
    for (int i0 = 0; i0 < 8; ++i0) {
        for (int i1 = 0; i1 < 3; ++i1) {
            for (int i2 = 0; i2 < 4; ++i2) {
                rep_ref[(i0 * 3 + i1) * 4 + i2] = br_ref[(i0 / 4) * 4 + i2];
            }
        }
    }

    // 20-source Gather reading all 20 unpack slots in reverse order.
    std::vector<std::int32_t> pool_aux;
    std::vector<std::int32_t> gidx(80u);
    std::vector<std::uint8_t> g_expected(80u);
    for (int k = 0; k < 20; ++k) {
        pool_aux.push_back(pool_slots[static_cast<std::size_t>(k)]);
        pool_aux.push_back(k * 4);
    }
    for (int k = 0; k < 20; ++k) {
        const int src_k = 19 - k;
        for (int j = 0; j < 4; ++j) {
            gidx[static_cast<std::size_t>(k * 4 + j)] = src_k * 4 + j;
            g_expected[static_cast<std::size_t>(k * 4 + j)] =
                gather_ref[static_cast<std::size_t>(src_k * 4 + j)];
        }
    }
    axir::AsmNode gnode{};
    gnode.kind = axir::kAsmGather;
    gnode.dst_dtype = axir::kDtypeU8;
    gnode.ndim = 1u;
    gnode.src_slot = 0;   // n_const = 0
    gnode.param0 = 20;    // n_pool = 20 (> 16)
    gnode.blob_id = -1;
    gnode.blob_id2 = b.AddBlob(gidx.data(), gidx.size() * sizeof(std::int32_t));
    gnode.aux_idx = b.AddInt32Aux(pool_aux);
    gnode.shape[0] = 80;
    for (int d = 1; d < 6; ++d) gnode.shape[d] = 1;
    gnode.total_elems = 80u;
    const std::int32_t asm_gather = b.AddAsm(gnode);

    b.AddOutput("y_br", axir::kDtypeU16, {out_h, out_w, ch},
                b.AddDirectView(s_br, axir::kDtypeU16, {out_h, out_w, ch}));
    b.AddOutput("y_rep", axir::kDtypeU16, {8, 3, 4}, asm_rep2);
    b.AddOutput("y_gath", axir::kDtypeU8, {80}, asm_gather);

    const std::string p = TempPath("axjoint_synth_br_asm.axir");
    Check(b.Write(p), "write synthetic bilinear_resize + asm .axir");
    std::vector<std::uint8_t> br_bytes(br_ref.size() * sizeof(std::uint16_t));
    std::memcpy(br_bytes.data(), br_ref.data(), br_bytes.size());
    std::vector<std::uint8_t> rep_bytes(rep_ref.size() * sizeof(std::uint16_t));
    std::memcpy(rep_bytes.data(), rep_ref.data(), rep_bytes.size());
    VerifyCrossBackend(p, {in_u16.data()}, {br_bytes, rep_bytes, g_expected},
                       "synthetic bilinear_resize + nested repeat + 20-pool gather");
    std::remove(p.c_str());

    // Negative validation check: kOpBilinearResize with invalid output dtype (u8).
    SyntheticAxirBuilder bad;
    const std::int32_t bs = bad.AddInput("x", axir::kDtypeU16, {2, 2, 1});
    axir::OpDesc bad_br{};
    bad_br.op_type = axir::kOpBilinearResize;
    bad_br.out_dtype = axir::kDtypeU8;
    bad_br.out_elems = 4u;
    bad_br.out_ndim = 3u;
    bad_br.last_use_op = 10;
    bad_br.out_shape[0] = 2; bad_br.out_shape[1] = 2; bad_br.out_shape[2] = 1;
    bad_br.i[0] = bad.AddDirectView(bs, axir::kDtypeU16, {2, 2, 1});
    bad_br.i[1] = 2; bad_br.i[2] = 2; bad_br.i[3] = 2; bad_br.i[4] = 2; bad_br.i[5] = 1;
    bad.AddOp(bad_br);
    const std::string bad_p = TempPath("axjoint_bad_br.axir");
    Check(bad.Write(bad_p), "write invalid bilinear_resize .axir");
    Check(axir_load(bad_p.c_str()) == nullptr, "axir_load rejects non-u16 bilinear_resize");
    std::remove(bad_p.c_str());
}

void TestTier2OpsAndFlags() {
    // 1) kOpYuvCcm 16-bit Q14 BGR (exercises int64_t accumulation, shift=14, qmax=65535)
    const int YH = 2, YW = 4;
    std::vector<std::uint16_t> nv12_16(static_cast<std::size_t>((YH * 3 / 2) * YW));
    for (std::size_t i = 0; i < nv12_16.size(); ++i) {
        nv12_16[i] = static_cast<std::uint16_t>((i * 5113u + 40000u) & 0xFFFFu);
    }
    const std::int32_t M14[12] = {16384, 29035, 16, 16384, -5632, -11701, 16384, -16, 22965, 0, 0, 0};
    const std::int32_t O14[4] = {-3718528, 2218624, -2937472, 0};
    std::vector<std::uint16_t> yuv16_ref(static_cast<std::size_t>(YH * YW * 4), 0u);
    for (int y = 0; y < YH; ++y) {
        for (int x = 0; x < YW; ++x) {
            const std::int64_t Y = nv12_16[static_cast<std::size_t>(y * YW + x)];
            const std::int64_t U = nv12_16[static_cast<std::size_t>(YH * YW + (y / 2) * YW + (x & ~1))];
            const std::int64_t V = nv12_16[static_cast<std::size_t>(YH * YW + (y / 2) * YW + (x & ~1) + 1)];
            for (int c = 0; c < 4; ++c) {
                const std::int64_t s = static_cast<std::int64_t>(M14[c * 3 + 0]) * Y +
                                       static_cast<std::int64_t>(M14[c * 3 + 1]) * U +
                                       static_cast<std::int64_t>(M14[c * 3 + 2]) * V +
                                       static_cast<std::int64_t>(O14[c]) + 8192;
                const std::int64_t q = std::clamp<std::int64_t>(s >> 14, 0, 65535);
                yuv16_ref[static_cast<std::size_t>((y * YW + x) * 4 + c)] = static_cast<std::uint16_t>(q);
            }
        }
    }

    // 2) kOpConv signed 16-bit (oftr_signed=1) and ftr_offset0=1 across 18 channels (>16 tile)
    const int CH = 4, CW = 4, CC = 4, COC = 18;
    const int CK = 3 * 3 * CC;
    std::vector<std::uint8_t> conv_in(static_cast<std::size_t>(CH * CW * CC));
    for (std::size_t i = 0; i < conv_in.size(); ++i) {
        conv_in[i] = static_cast<std::uint8_t>((i * 53u + 17u) & 0xFFu);
    }
    std::vector<std::int8_t> cw(static_cast<std::size_t>(COC * CK));
    for (std::size_t i = 0; i < cw.size(); ++i) {
        cw[i] = static_cast<std::int8_t>(static_cast<int>((i * 23u + 5u) % 25u) - 12);
    }
    const int oc_pad16 = ((COC + 15) / 16) * 16;
    std::vector<float> csc(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<float> cbi(static_cast<std::size_t>(oc_pad16), 0.0f);
    std::vector<std::int32_t> coff(static_cast<std::size_t>(oc_pad16), 0);
    for (int o = 0; o < COC; ++o) {
        csc[o] = 0.5f + 0.25f * static_cast<float>(o % 4);
        cbi[o] = (o % 2 == 0) ? -25000.0f : 25000.0f;
        std::int32_t wsum = 0;
        for (int k = 0; k < CK; ++k) wsum += static_cast<std::int32_t>(cw[o * CK + k]);
        coff[o] = -255 * wsum;
    }

    std::vector<std::uint16_t> conv_i16_ref(static_cast<std::size_t>(CH * CW * COC), 0u);
    std::vector<std::uint16_t> conv_off0_ref(static_cast<std::size_t>(CH * CW * COC), 0u);
    for (int y = 0; y < CH; ++y) {
        for (int x = 0; x < CW; ++x) {
            for (int o = 0; o < COC; ++o) {
                std::int64_t acc = 0, acc_x = 0;
                for (int dy = 0; dy < 3; ++dy) {
                    for (int dx = 0; dx < 3; ++dx) {
                        const int iy = y + dy - 1, ix = x + dx - 1;
                        for (int c = 0; c < CC; ++c) {
                            const std::int64_t xv =
                                (iy >= 0 && iy < CH && ix >= 0 && ix < CW)
                                    ? static_cast<std::int64_t>(conv_in[(iy * CW + ix) * CC + c])
                                    : 128;
                            const std::int64_t wv = cw[o * CK + (dy * 3 + dx) * CC + c];
                            acc += xv * wv;
                            acc_x += xv;
                        }
                    }
                }
                const std::int32_t h1 = static_cast<std::int32_t>(
                    (static_cast<std::uint32_t>(acc) << 1) + static_cast<std::uint32_t>(coff[o]));
                const float y1 = std::clamp(RintEven(static_cast<float>(h1) * csc[o] + cbi[o]),
                                            -32768.0f, 32767.0f);
                conv_i16_ref[(y * CW + x) * COC + o] =
                    static_cast<std::uint16_t>(static_cast<std::int16_t>(y1));

                const std::int64_t full0 =
                    4 * acc + 2 * acc_x + 2 * static_cast<std::int64_t>(coff[o]) -
                    static_cast<std::int64_t>(CK) * 255;
                const std::int64_t h0 = full0 / 2;
                const float y0 = std::clamp(RintEven(static_cast<float>(h0) * csc[o] + cbi[o]),
                                            -32768.0f, 32767.0f);
                conv_off0_ref[(y * CW + x) * COC + o] =
                    static_cast<std::uint16_t>(static_cast<std::int16_t>(y0));
            }
        }
    }

    // 3) kOpFma INT8/INT16/UINT4 decode, FTZ, and INT8/INT16 outputs
    const int FN = 16;
    std::vector<std::uint8_t> fma_i8_raw(FN);
    std::vector<std::uint16_t> fma_i16_raw(FN);
    std::vector<float> fma_f32_in(FN);
    std::vector<std::uint8_t> fma_u4_in(FN);  // each byte repeated twice
    for (int i = 0; i < FN; ++i) {
        fma_i8_raw[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>((i * 19) - 120));
        fma_i16_raw[i] = static_cast<std::uint16_t>(static_cast<std::int16_t>((i * 5000) - 32700));
        fma_u4_in[i] = static_cast<std::uint8_t>(((i / 2) * 3 + 1) | (((i / 2) * 5 + 2) << 4));
    }
    fma_f32_in = {1.0e-40f, -1.0e-40f, 127.6f, -128.6f, 2.5f, 3.5f, -2.5f, -3.5f,
                  10.0f, -10.0f, 120.0f, -125.0f, 0.0f, -0.0f, 1.0e10f, -1.0e10f};

    std::vector<std::uint16_t> fma_out_i16_ref(FN);
    std::vector<std::uint8_t> fma_out_i8_ref(FN);
    auto ftz32 = [](float v) -> float {
        std::uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        if (((u >> 23) & 0xFFu) == 0u && (u & 0x7FFFFFu) != 0u) {
            u &= 0x80000000u;
            std::memcpy(&v, &u, sizeof(v));
        }
        return v;
    };
    for (int i = 0; i < FN; ++i) {
        const float a = static_cast<float>(static_cast<std::int8_t>(fma_i8_raw[i]));
        const float b = static_cast<float>(static_cast<std::int16_t>(fma_i16_raw[i]));
        const float s = static_cast<float>(static_cast<double>(a) + static_cast<double>(b));
        const double q = std::clamp(std::rint(static_cast<double>(s)), -32768.0, 32767.0);
        fma_out_i16_ref[i] = static_cast<std::uint16_t>(static_cast<std::int16_t>(q));

        const float xf = ftz32(fma_f32_in[i]);
        const int bv = fma_u4_in[i];
        const float nib = static_cast<float>((i & 1) ? ((bv >> 4) & 0xF) : (bv & 0xF));
        const float s2 = ftz32(static_cast<float>(static_cast<double>(xf) + static_cast<double>(nib)));
        const double q8 = std::clamp(std::rint(static_cast<double>(s2)), -128.0, 127.0);
        fma_out_i8_ref[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q8));
    }

    SyntheticAxirBuilder b;
    const std::int32_t s_nv12 = b.AddInput("nv12_16", axir::kDtypeU16, {1, YH * 3 / 2, YW, 1});
    const std::int32_t s_cin = b.AddInput("conv_in", axir::kDtypeU8, {1, CH, CW, CC});
    const std::int32_t s_fi8 = b.AddInput("fi8", axir::kDtypeU8, {FN});
    const std::int32_t s_fi16 = b.AddInput("fi16", axir::kDtypeU16, {FN});
    const std::int32_t s_ff32 = b.AddInput("ff32", axir::kDtypeF32, {FN});
    const std::int32_t s_fu4 = b.AddInput("fu4", axir::kDtypeU8, {FN});

    // Op: 16-bit Q14 YUV_CCM
    axir::OpDesc op_y16{};
    op_y16.op_type = axir::kOpYuvCcm;
    op_y16.out_dtype = axir::kDtypeU16;
    op_y16.out_elems = static_cast<std::uint64_t>(YH * YW * 4);
    op_y16.out_ndim = 4u;
    op_y16.last_use_op = 1000;
    op_y16.out_shape[0] = 1; op_y16.out_shape[1] = YH; op_y16.out_shape[2] = YW; op_y16.out_shape[3] = 4;
    op_y16.out_shape[4] = 1; op_y16.out_shape[5] = 1;
    op_y16.i[0] = b.AddDirectView(s_nv12, axir::kDtypeU16, {1, YH, YW, 1}, 0);
    op_y16.i[1] = b.AddDirectView(s_nv12, axir::kDtypeU16, {1, YH / 2, YW, 1}, YH * YW);
    op_y16.i[2] = YH; op_y16.i[3] = YW; op_y16.i[4] = 0;
    for (int k = 0; k < 12; ++k) op_y16.i[5 + k] = M14[k];
    for (int k = 0; k < 4; ++k) op_y16.i[17 + k] = O14[k];
    op_y16.i[21] = 14;
    op_y16.i[22] = 65535;
    const std::int32_t s_y16 = b.AddOp(op_y16);

    // Ops: signed i16 conv (offset=1 and offset=0)
    const auto cw_pack = PackSme16x4(cw, COC, 3, 3, CC);
    const std::int32_t b_cw = b.AddBlob(cw_pack.data(), cw_pack.size());
    const std::int32_t b_csc = b.AddBlob(csc.data(), csc.size() * sizeof(float));
    const std::int32_t b_cbi = b.AddBlob(cbi.data(), cbi.size() * sizeof(float));
    const std::int32_t b_coff = b.AddBlob(coff.data(), coff.size() * sizeof(std::int32_t));
    const std::int32_t asm_cin = b.AddDirectView(s_cin, axir::kDtypeU8, {1, CH, CW, CC});

    auto make_conv = [&](std::int64_t flags) -> std::int32_t {
        axir::OpDesc c{};
        c.op_type = axir::kOpConv;
        c.out_dtype = axir::kDtypeU16;
        c.out_elems = static_cast<std::uint64_t>(CH * CW * COC);
        c.out_ndim = 4u;
        c.last_use_op = 1000;
        c.out_shape[0] = 1; c.out_shape[1] = CH; c.out_shape[2] = CW; c.out_shape[3] = COC;
        c.out_shape[4] = 1; c.out_shape[5] = 1;
        c.i[0] = asm_cin;
        c.i[1] = 1; c.i[2] = CH; c.i[3] = CW; c.i[4] = CC;
        c.i[5] = CH; c.i[6] = CW; c.i[7] = COC;
        c.i[8] = CH; c.i[9] = CW;
        c.i[10] = 3; c.i[11] = 3; c.i[12] = 1; c.i[13] = 1;
        c.i[14] = 1; c.i[15] = 1; c.i[16] = 1; c.i[17] = 1;
        c.i[18] = 1; c.i[19] = 128; c.i[20] = 8; c.i[21] = 23; c.i[22] = 16;
        c.i[23] = 1; c.i[24] = 1; c.i[25] = axir::kWeightLayoutSme16x4;
        c.i[26] = b_cw; c.i[27] = b_csc; c.i[28] = b_cbi; c.i[29] = b_coff;
        c.l[0] = flags;
        return b.AddOp(c);
    };
    const std::int32_t s_ci16 = make_conv(axir::kConvFlagOftrSigned);
    const std::int32_t s_coff0 = make_conv(axir::kConvFlagOftrSigned | axir::kConvFlagFtrOffset0);

    // Ops: FMA i8 + i16 -> i16, and f32 + u4 (ftz) -> i8
    const std::int32_t w_add = b.AddInt32Aux({2, 0, 0, 0, 3, 1, 0, 0, 0, 6, 0, 0});
    axir::OpDesc f1{};
    f1.op_type = axir::kOpFma;
    f1.out_dtype = axir::kDtypeU16;
    f1.out_elems = FN;
    f1.out_ndim = 1u;
    f1.last_use_op = 1000;
    f1.out_shape[0] = FN;
    for (int d = 1; d < 6; ++d) f1.out_shape[d] = 1;
    f1.i[0] = b.AddDirectView(s_fi8, axir::kDtypeF32, {FN});
    f1.i[1] = b.AddDirectView(s_fi16, axir::kDtypeF32, {FN});
    f1.i[2] = -1; f1.i[3] = -1;
    f1.i[4] = FN; f1.i[5] = FN;
    f1.i[26] = -1;
    f1.i[27] = 4;  // INT16 output
    f1.i[28] = 3;
    f1.i[29] = w_add;
    f1.l[0] = (1 << 0) | (2 << 2);  // Ch0=i8, Ch1=i16
    const std::int32_t s_f1 = b.AddOp(f1);

    axir::OpDesc f2{};
    f2.op_type = axir::kOpFma;
    f2.out_dtype = axir::kDtypeU8;
    f2.out_elems = FN;
    f2.out_ndim = 1u;
    f2.last_use_op = 1000;
    f2.out_shape[0] = FN;
    for (int d = 1; d < 6; ++d) f2.out_shape[d] = 1;
    f2.i[0] = b.AddDirectView(s_ff32, axir::kDtypeF32, {FN});
    f2.i[1] = b.AddDirectView(s_fu4, axir::kDtypeF32, {FN});
    f2.i[2] = -1; f2.i[3] = -1;
    f2.i[4] = FN; f2.i[5] = FN;
    f2.i[26] = -1;
    f2.i[27] = 2;  // INT8 output
    f2.i[28] = 3;
    f2.i[29] = w_add;
    f2.l[0] = (3 << 2) | axir::kFmaFlagFtz;  // Ch1=u4_nibble + FTZ
    const std::int32_t s_f2 = b.AddOp(f2);

    b.AddOutput("y_yuv16", axir::kDtypeU16, {1, YH, YW, 4}, b.AddDirectView(s_y16, axir::kDtypeU16, {1, YH, YW, 4}));
    b.AddOutput("y_ci16", axir::kDtypeU16, {1, CH, CW, COC}, b.AddDirectView(s_ci16, axir::kDtypeU16, {1, CH, CW, COC}));
    b.AddOutput("y_coff0", axir::kDtypeU16, {1, CH, CW, COC}, b.AddDirectView(s_coff0, axir::kDtypeU16, {1, CH, CW, COC}));
    b.AddOutput("y_fi16", axir::kDtypeU16, {FN}, b.AddDirectView(s_f1, axir::kDtypeU16, {FN}));
    b.AddOutput("y_fi8", axir::kDtypeU8, {FN}, b.AddDirectView(s_f2, axir::kDtypeU8, {FN}));

    auto to_bytes = [](const auto& vec) -> std::vector<std::uint8_t> {
        std::vector<std::uint8_t> out(vec.size() * sizeof(vec[0]));
        std::memcpy(out.data(), vec.data(), out.size());
        return out;
    };
    const std::string p = TempPath("axjoint_tier2_ops.axir");
    Check(b.Write(p), "write tier2 ops .axir");
    VerifyCrossBackend(
        p,
        {nv12_16.data(), conv_in.data(), fma_i8_raw.data(), fma_i16_raw.data(),
         fma_f32_in.data(), fma_u4_in.data()},
        {to_bytes(yuv16_ref), to_bytes(conv_i16_ref), to_bytes(conv_off0_ref),
         to_bytes(fma_out_i16_ref), fma_out_i8_ref},
        "tier2 yuv16 + signed/off0 conv + fma i8/i16/u4/ftz");
    std::remove(p.c_str());

    // Negative validation check: kOpYuvCcm shift out of range (> 30)
    SyntheticAxirBuilder bad;
    const std::int32_t bs = bad.AddInput("x", axir::kDtypeU8, {1, 6, 4, 1});
    axir::OpDesc bad_y{};
    bad_y.op_type = axir::kOpYuvCcm;
    bad_y.out_dtype = axir::kDtypeU8;
    bad_y.out_elems = 4u * 4u * 4u;
    bad_y.out_ndim = 4u;
    bad_y.last_use_op = 10;
    bad_y.out_shape[0] = 1; bad_y.out_shape[1] = 4; bad_y.out_shape[2] = 4; bad_y.out_shape[3] = 4;
    bad_y.i[0] = bad.AddDirectView(bs, axir::kDtypeU8, {1, 4, 4, 1}, 0);
    bad_y.i[1] = bad.AddDirectView(bs, axir::kDtypeU8, {1, 2, 4, 1}, 16);
    bad_y.i[2] = 4; bad_y.i[3] = 4; bad_y.i[4] = 0; bad_y.i[21] = 31;
    bad.AddOp(bad_y);
    const std::string bad_p = TempPath("axjoint_bad_yuv.axir");
    Check(bad.Write(bad_p), "write invalid yuv shift .axir");
    Check(axir_load(bad_p.c_str()) == nullptr, "axir_load rejects invalid yuv shift");
    std::remove(bad_p.c_str());
}

}  // namespace

int main() {
    std::printf("axjoint_cpp_test (cpu=%s, metal=%s)\n",
                axjoint::Runtime::CpuBackendName(),
                axjoint::Runtime::MetalAvailable() ? "metal4-mpp" : "unavailable");
    TestContainerValidation();
    TestSyntheticConvAndPool();
    TestSyntheticSubIpsAndU16Conv();
    TestBilinearResizeAndMetalAsmEdges();
    TestTier2OpsAndFlags();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d test check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL C++ UNIT TESTS PASSED\n");
    return 0;
}

# `.axir` Binary Execution Plan Format (v1)

`.axir` is a 64-byte-aligned binary container compiled from AXERA Gen-1 Pulsar
(`.joint` / `.neu`) command streams for the C++20 CPU and Apple Metal 4
backends.

All on-disk structs are little-endian `#pragma pack(push, 1)` records defined in
[core/include/axjoint/axir_format.h](../core/include/axjoint/axir_format.h) with
`static_assert` size and offset checks.

## 1. File Layout

```text
[0x00 .. 0x40)      FileHeader   (64 B, magic = "AXIR0001", version = 1)
                    OpDesc[num_slots]            (200 B each, topological order; slots [0..num_inputs) are inputs)
                    OutputDesc[num_outputs]      (56 B each)
                    AsmNode[num_asm_nodes]       (64 B each, acyclic expression DAG)
                    BlobDesc[num_blobs]          (16 B each, 64 B-aligned offsets into blob arena)
                    char[string_table_bytes]     (NUL-terminated UTF-8 tensor names)
                    int32[num_int32_aux]         (stride/slice/wiring auxiliary table)
                    float32[num_f32_aux]         (FMA constant/offset auxiliary table)
                    zero padding to 64 B boundary
                    uint8[blob_data_bytes]       (deduplicated 64 B-aligned weight/LUT/table arena)
```

Every loaded file passes two-phase validation
([core/src/axir_validate.hpp](../core/src/axir_validate.hpp)) before memory
allocation or execution: overflow-safe section bounds, NUL-terminated string
offsets, blob range checks, positive tensor dimensions, valid dtypes and ranks,
conv/FMA parameter bounds, and acyclic `AsmNode` references.

## 2. Element Types (`axir::Dtype`)

| Code | Enum | Width | Usage |
|---:|---|---:|---|
| `0` | `kDtypeU8` | 1 B | Unsigned 8-bit NHWC activations |
| `1` | `kDtypeU16` | 2 B | Unsigned 16-bit NHWC activations (hi/lo byte-split in conv) |
| `2` | `kDtypeF32` | 4 B | IEEE-754 binary32 |

## 3. Compute Opcodes (`axir::OpType`)

| Code | Opcode | Semantics |
|---:|---|---|
| `0` | `kOpInput` | Caller-bound input tensor slot (`i[0]` = graph name offset, `i[1]` = NEU name offset) |
| `1` | `kOpConv` | 2D / grouped / depthwise quantized convolution (u8 or u16 input; u8 / u16 / i16 / f32 output; optional fused u8 max-pool; `l[0]` bit 0 = signed 16-bit `pm=23` output, bit 1 = `conv_ftr_offset=0` odd weights) |
| `2` | `kOpMaxPool` | NHWC uint8 window max-pooling (`lp x pp`, stride `lp x pp`) |
| `3` | `kOpYuvCcm` | Fused NV12/NV21 -> 4-channel fixed-point CCM (`int64` accumulation): `clamp((M[c]*[Y,U,V] + O[c] + (1 << (shift - 1))) >> shift, 0, qmax)`; `i[21]` = shift (0 defaults to 12), `i[22]` = qmax (0 defaults to 255), output `kDtypeU8` or `kDtypeU16` |
| `4` | `kOpFma` | 4-input crossbar FMA unit (add/sub/mul/div, optional fp64-accumulated stats reduction, optional 65,536-entry IDRC LUT; `l[0]` bits `2*c..2*c+1` per-channel input decode `0=none, 1=i8, 2=i16, 3=u4_nibble`, bit 8 = subnormal FTZ; `out_mode` 1=u8, 2=i8, 3=u16, 4=i16, 5=f32) |
| `5` | `kOpPack` | uint8 -> uint16 lane pack (mode 0: `v << 8`, mode 1: `v`) |
| `6` | `kOpUnpack` | uint16 -> uint8 lane unpack (mode 0: `v >> 8`, mode 1: `v & 0xFF`) |
| `7` | `kOpAreaResize` | Power-of-two `kw x kh` integer box average with optional `0x8000` signed bias toggle |
| `8` | `kOpAffine` | Per-4-lane Q8 affine transform: `clamp((v*k_q8 + b_q8 + 128) >> 8, 0, th)` |
| `9` | `kOpBilinearResize` | Q32.32 fixed-point separable bilinear interpolation on uint16 NHWC tensors with optional `0x8000` signed bias toggle |

## 4. Convolution Arithmetic & Weight Packing

### Weight Layouts (`axir::WeightLayout`)

- `kWeightLayoutSme16x4` (`0`): general and grouped convolution weights packed
  as `(group, ceil(oc_g / 16), ceil(K / 4), 16, 4)` `int8`, where
  `K = kh * kw * c_g`. Each 64-byte `(oc16, k4)` panel is read directly by SME2
  `svusmopa`, AVX-512 VNNI `vpdpbusd`, AVX2, Metal 4 MPP, and the scalar
  fallback without runtime repacking.
- `kWeightLayoutDwHwc` (`1`): depthwise 8-bit convolution
  (`group == C == out_ch`) packed as `(kh, kw, ceil(C / 16) * 16)` `int8`.

### Epilogue Formula

All backends build with `-ffp-contract=off -fno-fast-math` and apply the same
rounding sequence:

```text
u8  input (ftr_offset=1):  h = wrap32(2 * acc_u32 + off_i32)
                           y = float(h) * scale + bias
u8  input (ftr_offset=0):  h = trunc((4 * acc_i64 + 2 * acc_x + 2 * off_i64 - 255 * K) / 2)
                           y = float(h) * scale + bias
u16 input (ftr_offset=1):  a = (int64(acc_hi) << 8) + int64(acc_lo)
                           h = 2 * a + off_i64
                           y = float(h) * scale + bias
u16 input (ftr_offset=0):  h = trunc((4 * a + 2 * acc_x + 2 * off_i64 - 65535 * K) / 2)
                           y = float(h) * scale + bias

pm = 20 (u8 ):             uint8(clamp(rint_even(y), 0, (1 << out_bit) - 1))  [+ optional u8 MaxPool]
pm = 23 (u16, unsigned):   uint16(clamp(rint_even(y), 0, 65535))
pm = 23 (i16, l[0]&1):     uint16(int16(clamp(rint_even(y), -32768, 32767)))
pm = 26 (f32):             float32(y)
```

- `acc_u32` uses unsigned 32-bit two's-complement accumulation in portable C++
  so wraparound is well-defined and matches SIMD/GPU integer pipelines.
- `rint_even` is IEEE-754 round-to-nearest-even (`std::rint`, `vrintn`,
  `svrintn`, `_mm*_round_ps`, Metal `rint`).

## 5. Structured Tensor Assembly (`axir::AsmKind`)

Instead of materializing full index-gather tables for hardware DMA slicing,
striping, and channel concatenation, tensor inputs and outputs are represented
as `AsmNode` trees (using direct slice views whenever possible):

| Code | Kind | Role |
|---:|---|---|
| `0` | `kAsmDirectView` | Contiguous zero-copy slice view (when dtypes match) |
| `1` | `kAsmFillScalar` | Constant scalar broadcast |
| `2` | `kAsmFillPeriodic` | Periodic constant pattern tile |
| `3` | `kAsmFillBlob` | Full constant blob copy |
| `4` | `kAsmAffineNd` | General N-D strided affine view/copy (crops, channel slices, transpose, SpaceToDepth) |
| `5` | `kAsmPadNd` | Constant N-D border padding |
| `6` | `kAsmSplitAxis` | Multi-child concatenation along a single axis |
| `7` | `kAsmBlockRepeat` | N-D nearest-neighbor / block repeat upsampling |
| `8` | `kAsmRuns1d` | Run-length-encoded 1D copy/literal runs |
| `9` | `kAsmGather` | General gather fallback for irregular index patterns |

## 6. C ABI

Both `libaxjoint_cpu.{so,dylib}` and `libaxjoint_metal.dylib` export the same
`extern "C"` symbols:

```c
AxirModel*  axir_load(const char* path);
void        axir_free(AxirModel* model);
uint32_t    axir_num_inputs(const AxirModel* model);
uint32_t    axir_num_outputs(const AxirModel* model);
uint32_t    axir_num_ops(const AxirModel* model);
const char* axir_input_gname(const AxirModel* model, uint32_t index);
const char* axir_input_neu_name(const AxirModel* model, uint32_t index);
uint32_t    axir_input_dtype(const AxirModel* model, uint32_t index);
uint64_t    axir_input_elems(const AxirModel* model, uint32_t index);
uint32_t    axir_input_shape(const AxirModel* model, uint32_t index, int32_t* shape_out);
const char* axir_output_gname(const AxirModel* model, uint32_t index);
const char* axir_output_neu_name(const AxirModel* model, uint32_t index);
uint32_t    axir_output_dtype(const AxirModel* model, uint32_t index);
uint64_t    axir_output_elems(const AxirModel* model, uint32_t index);
uint32_t    axir_output_shape(const AxirModel* model, uint32_t index, int32_t* shape_out);
int         axir_run(AxirModel* model, const void* const* in_ptrs, void* const* out_ptrs, int num_threads);
int         axir_run_profiled(AxirModel* model, const void* const* in_ptrs, void* const* out_ptrs,
                              int num_threads, double* op_times_us, uint32_t* op_types);
void        axir_set_pool_threads(int num_threads);
const char* axir_backend_name(void);
```

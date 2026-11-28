# Architecture & Arithmetic Notes

`axjoint-emu` parses AXERA Gen-1 Pulsar (`.joint` / `.neu`) NPU binaries and
runs them through a reference interpreter, an ONNX exporter (bit-exact integer
or lifted FP32), or a compiled `.axir` execution plan on CPU/Metal backends.

## Container Parser (`python/axjoint/wire_pb.py`, `joint.py`)

- `.joint` files are tarballs (gzipped or plain) containing `part_0.neu`,
  `topo.bin`, and optional metadata.
- `joint.py` reads the `DotNeu` FlatBuffer header directly in Python (weight,
  bias, and table banks, embedded `AX630ATensorMeta` I/O descriptors, and the
  zlib-compressed command stream) and unpacks WBT 2-bit-slice weights and
  interleaved `(bias, scale)` parameters with NumPy.
- `wire_pb.py` decodes the subset of protobuf wire fields used by `PulsarModel`
  and `topo.bin` without `.proto` descriptors or the `protobuf` package.

## Reference Interpreter (`python/axjoint/ref_runner.py`)

`AX620ANativeSession` executes `PulsarModel.cmds.cmds` directly against flat
DDR and OCM byte arrays (`LD`, `FETCH`, `CONV`, `MV`, `ST`, and DMA SubIPs
`yuv_format`, `ccm`, `padding`, `byte_crop`, `pack`, `bgr_pack`, `unpack`,
`bgr_unpack`, `extract`, `transpose`, `fma`, `resize`, `area_resize`,
`bilinear_resize`, `affine`). It serves as the reference oracle for compiler
and backend parity tests.

## Tile-Merging IR & ONNX Compilers (`ir_compiler.py`, `onnx_nchw_opt.py`, `onnx_clean_fp32.py`)

AX620A OCM size limits cause the Pulsar compiler to split feature maps and
channels into many small hardware strips (`continue_mode` streaming strips,
DDR-stitched halo tiles, output-channel splits, and depthwise slices).

- Provenance trace (`ir_compiler.py`, Phase 1): walks the command stream once,
  evaluating static parameter loads and tracking each OCM/DDR byte as either
  `(producer_op, elem_idx)` or a literal constant bit pattern. Stride-aware
  `continue_mode` line-buffer halos, `ConvInput.unpool` 2x2 zero-interleaving,
  `ExtractSubIp`, and `TransposeSubIP` are resolved directly in tag space;
  `ResizeSubIP` lowers to `AreaResize` and/or `BilinearResize`; `ConvCmd.yuv2bgr`
  lowers to Q14 `IRYuvCcm`; signed/unsigned `ConvDrc`, integer `ConvCmd.add_input`
  (`pm=24/25`, `plus_mode=0..3`), and `ConvCmd.fp32_add_mode` (modes 1..4 with
  subnormal FTZ) lower to mergeable `IRFma` ops without introducing new `.axir`
  opcodes.
- Fixed-point tile merging (`ir_compiler.py`, Phase 2): iteratively merges
  adjacent `YUV_CCM`, `FMA`, `Pack`/`Unpack`/`Affine`/`AreaResize`/`BilinearResize`,
  `Conv`, and `MaxPool` tiles across H-strips, W-tiles, OC-splits, depthwise
  groups, and batches while checking DAG acyclicity.
- Bit-exact ONNX (`ir_compiler.py` + `onnx_nchw_opt.py`): emits Opset-17
  `ConvInteger` and 65,536-entry hardware IDRC LUTs, then propagates NCHW
  layout across elementwise/shape ops, pushes provable `uint8` casts upstream,
  and rewrites ORT CPU scalar-broadcast bottlenecks while maintaining 0-byte
  output parity.
- Clean FP32 ONNX (`onnx_clean_fp32.py`): folds `2.0 * w_c * scale` and bias
  offsets into native NCHW FP32 `Conv` (computed in float64 before narrowing to
  float32) and lifts common hardware idioms to standard ops (`4-FMA -> Softmax`,
  IDRC LUT curve matching to `Sigmoid`/`Exp`/`SiLU`/`Tanh`/`HardSwish`/`LeakyReLU`,
  `Pack+AreaResize+Affine+Unpack -> AveragePool`, full-frame `BilinearResize ->
  Resize(linear)`, sparse 1x1 residual `Conv -> Mul+Add`).

## `.axir` Plan Compiler & C++20 / Metal 4 Runtime (`axir_compiler.py`, `core/`)

`axir_compiler.py` lowers the merged IR graph to a 64-byte-aligned `.axir`
container: dead ops are pruned, uniform constant spatial padding is absorbed
into 3x3+ `IRConv` attributes, provenance maps are compressed into structured
`AsmNode` trees, weights and 65,536-entry IDRC LUTs are pre-packed and
deduplicated by content hash, and producer lifetimes are recorded for greedy
arena slot reuse.

### Arithmetic Contract

All CPU and GPU backends share the same integer and floating-point rules:

- Integer accumulation: 32-bit two's-complement wraparound (`uint32_t` in
  portable scalar C++ to avoid signed overflow UB; `svusmopa_za32_u8_m` in
  SME2; `vpdpbusd` in AVX-512 VNNI; exact hi/lo byte-split `int64`
  recombination for 16-bit inputs).
- Floating-point epilogue: every translation unit and Metal shader is compiled
  with `-ffp-contract=off -fno-fast-math` (plus `-fno-associative-math
  -fno-reciprocal-math` on C++) so multiply and add are never contracted into
  FMA and quantization uses round-to-nearest-even (`std::rint`, `vrintn`,
  `svrintn`, `_mm*_round_ps`, Metal `rint`).
- Metal 4 `Stats(SUM)` reduction: Metal shaders operate on `float32`, so
  `core/metal/ax620a_kernels.metal` uses Knuth `TwoSum` / Dekker double-float
  accumulation to match CPU `double` sums bit-for-bit.

### Backend Packaging & ISA Dispatch

- SME2 (`-march=armv8.5-a+sme2`), AVX2 (`-mavx2`), and AVX-512 VNNI
  translation units are compiled per file and entered only after runtime CPU
  feature checks (`sysctlbyname`, `getauxval`, `__builtin_cpu_supports`).
- On macOS with Metal 4 SDK support, `core/metal/ax620a_kernels.metal` is
  compiled to `.metallib` at build time and embedded into a C++ source file
  (`core/metal/embed_metallib.cmake`), loaded in-process via
  `newLibraryWithData:` without external `.metallib` files.
- `core/src/axir_validate.hpp` validates container layout and graph invariants
  before allocation or execution in both the CPU and Metal loaders.

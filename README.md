# axjoint-emu

Functional emulator, C++20 runtime, and ONNX compiler for AXERA Gen-1 Pulsar
(`.joint` / `.neu`) NPU models targeting AX620A, AX630A, and AX720 (M55H).

> Scope: `axjoint-emu` supports Gen-1 Pulsar (`.joint` / `.neu`) models only.
> It does not support Gen-2 Pulsar2 (`.axmodel`) devices (AX650N, AX620E,
> AX630C, AX8850).

## What Is Included

- `.joint` / `.neu` parser (`python/axjoint/wire_pb.py`, `python/axjoint/joint.py`):
  pure-Python FlatBuffer (`DotNeu` and embedded `AX630ATensorMeta`) and minimal
  protobuf wire-format decoder with vectorized 2-bit-slice WBT weight unpacking.
  Depends only on the Python standard library and NumPy.
- C++20 runtime (`core/`, `libaxjoint_cpu`, `libaxjoint_metal`, `libaxjoint_engine`):
  executes 64-byte-aligned `.axir` execution plans compiled from `.joint` command
  streams, with two-phase container validation (`core/src/axir_validate.hpp`),
  greedy arena memory reuse, and deterministic IEEE-754 arithmetic
  (`-ffp-contract=off -fno-fast-math`):
  - Apple Metal 4 GPU (`MetalPerformancePrimitives` Neural Accelerators,
    Dekker double-float `Stats` reduction, and build-time embedded `.metallib`)
  - ARM64 NEON and Apple Silicon SME2 / streaming SVE2 (`svusmopa`)
  - x86_64 AVX-512 VNNI (`vpdpbusd`) and AVX2 (runtime CPUID dispatch)
  - Portable C++20 scalar fallback (Linux ARM64, ARM32, generic targets)
- Tile-merging IR and ONNX compilers (`python/axjoint/ir_compiler.py`,
  `python/axjoint/onnx_nchw_opt.py`, `python/axjoint/onnx_clean_fp32.py`):
  - Bit-exact mode (`--mode bit-exact`): merges hardware H-strip, W-tile,
    OC-split, depthwise, and multi-batch tiles into ONNX Opset-17 (`ConvInteger`
    plus 65,536-entry hardware IDRC LUTs) and applies NCHW layout propagation and
    ORT graph rewrites.
  - Clean FP32 mode (`--mode clean-fp32`): folds dequantized weights into NCHW
    FP32 `Conv` and lifts hardware sequences back to standard ops (4-FMA to
    `Softmax`, analytical IDRC LUT matching to `Sigmoid` / `Exp` / `SiLU` /
    `Tanh` / `HardSwish` / `LeakyReLU`, `Pack+AreaResize+Affine+Unpack` to
    `AveragePool`, sparse 1x1 residual `Conv` to `Mul+Add`).
- Reference interpreter (`python/axjoint/ref_runner.py`): direct command-stream
  execution (`LD`, `FETCH`, `CONV`, `MV`, `ST`, and DMA SubIPs) for differential
  checks.
- CLI and tools (`axjoint`, `tools/axir_probe.cpp`): `inspect`, `compile`, `run`,
  `export-onnx`, and `bench`.

## Verification & Benchmarks

Measured on Apple Silicon (AppleClang 21, Metal 4 + SME2) against unmodified
public AX620A `.joint` models from
[`AXERA-TECH/ax-models/ax620`](https://github.com/AXERA-TECH/ax-models/tree/main/ax620).
Across all 49 public `.joint` models in that directory (`part_0.neu`,
142,984,188 output bytes on non-zero random inputs), `.axir` CPU (1T and 4T)
and `.axir` Metal 4 match the official AX620A x86 reference simulator with
0-byte difference (two models, `palm_detection.joint` and
`robot_obstacle_detect.joint`, also carry a small `part_1.axe` CPU `Concat`
tail outside `part_0.neu`). On the benchmarked subset below, `ref_runner`
(PyTorch) and bit-exact ONNX (`onnxruntime` CPU) also match with 0-byte
difference:

| Public Model (`ax620/*.joint`) | Input | Merged Ops | ORT CPU (exact ONNX) | CPU SME2 (4T) | Apple Metal 4 MPP | Parity |
|---|---|---:|---:|---:|---:|---|
| `mobileone_s0.joint` | `224x224x3` BGR | 50 | 7.94 ms | 2.90 ms (344 FPS) | 0.91 ms (1,104 FPS) | `0 B` |
| `mobilenetv2.joint` | `224x224x3` BGR | 94 | 11.64 ms | 3.99 ms (251 FPS) | 1.62 ms (617 FPS) | `0 B` |
| `yolo-fastbody.joint` | `320x320x3` BGR | 449 | 71.78 ms | 17.97 ms (56 FPS) | 45.58 ms (22 FPS) | `0 B` |
| `yolov8n.joint` | `640x640x3` BGR | 257 | 155.39 ms | 36.09 ms (28 FPS) | 8.16 ms (123 FPS) | `0 B` |
| `yolov5s_sub_nv12_11.joint` | `640x640` NV12 | 269 | 424.52 ms | 78.96 ms (13 FPS) | 10.37 ms (96 FPS) | `0 B` |

Build and test checks:

- macOS ARM64 (AppleClang 21, `-Wall -Wextra -Wpedantic -Werror -Wconversion
  -ffp-contract=off`): 0 warnings; SME2 + Metal 4 embedded `.metallib`.
- Linux ARM64 (GCC 12.2, `arm64-neon`, same warning/FP flags): 0 warnings;
  `ctest` passes.
- `make test`: synthetic C++ `.axir` unit tests and synthetic `.joint` / `.neu`
  Python, ONNX, and CLI tests (covering signed 16-bit and `conv_ftr_offset=0`
  convolutions, `ConvInput.unpool`, `ConvCmd.yuv2bgr`, `ConvCmd.add_input`
  `pm=24/25`, `ConvCmd.fp32_add_mode`, signed 8/16-bit `ConvDrc`, stride-2
  `continue_mode`, FMA `INT8`/`INT16`/`UINT4` + FTZ + `Stats` `ARGMAX`,
  `ResizeSubIP`, `BILINEAR_RESIZE`, `ExtractSubIp`, `TransposeSubIP`, nested
  `kAsmBlockRepeat`, and multi-pool `kAsmGather`) run without external model
  files.

### Supported Subset & Limitations

- Supported: `CONV` (`8w8f`, `4w8f`, `2w8f`, `8w16f`, 1x1 / 3x3 / general /
  grouped / depthwise / stride-aware `continue_mode` / `ConvInput.unpool` /
  `ConvCmd.yuv2bgr` 8-bit and 16-bit NV12 / `ConvCmd.add_input` `pm=24,25`
  `plus_mode=0..3` / `ConvCmd.fp32_add_mode=1..4` with subnormal FTZ /
  `conv_ftr_offset=0,1` / fused post-pool / `pm=20,23,26` / signed and unsigned
  16-bit outputs / fused signed and unsigned 8-bit and 16-bit `ConvDrc`
  activation LUTs), `MAXPOOL`, `YUV_CCM` (NV12/NV21, Q12 8-bit and Q14 8/16-bit),
  `FMA` (4-channel crossbar, `UINT4`/`UINT8`/`INT8`/`UINT16`/`INT16`/`FLOAT32`
  inputs, `Stats` `SUM`/`MAX`/`ARGMAX`/`MIN`/`ARGMIN`, 16-piece `IDRC` LUTs,
  `UINT8`/`INT8`/`UINT16`/`INT16`/`FLOAT32` outputs, 16-byte cycle `data_num`
  grouping), `PACK`/`UNPACK`, `BGR_PACK`/`BGR_UNPACK`, `PADDING`, `BYTE_CROP`,
  `EXTRACT`, `TRANSPOSE`, `AREA_RESIZE`, `BILINEAR_RESIZE`, `RESIZE`
  (single-stage and two-stage area+bilinear), `AFFINE`, multi-WBT weight banks,
  single-part `.joint` (`part_0.neu`), and standalone `.neu`.
- Not yet implemented: 4-bit Conv activations (`if_bit=4` / `output_bit=4`),
  ISP-specific DMA SubIPs (`warp`, `remap`, `blend`, `itp`, `ydrc`,
  `bayer2rggb`, `haar`), and multi-part CPU+NPU `.joint` archives
  (`part_1.axe` / `part_1.neu+`).

## Building

Requires CMake 3.20+, a C++20 compiler (`clang` or `gcc`), Python 3.10+, and
`numpy`. On macOS with an Xcode SDK supporting Metal 4
(`MetalPerformancePrimitives`), the Metal backend is enabled automatically;
otherwise CMake builds the CPU backend only.

```bash
make build                                # build C++20 libraries and probes in build/
make test                                 # run C++ CTest and synthetic Python tests
```

Optional Python extras:

```bash
pip install -e .                          # CLI, .axir compiler, and native runtime (numpy only)
pip install -e '.[onnx]'                  # ONNX export, NCHW optimizer, and ORT verification
pip install -e '.[all]'                   # adds PyTorch reference interpreter
```

## Usage

### CLI (`axjoint`)

```bash
# Inspect a Gen-1 .joint, .neu, or .axir file
axjoint inspect mobilenetv2.joint

# Compile .joint -> .axir execution plan
axjoint compile mobilenetv2.joint -o mobilenetv2.axir

# Run inference (auto selects Metal 4 on Apple Silicon, else CPU)
axjoint run mobilenetv2.joint --backend auto
axjoint bench mobilenetv2.axir --backend metal --runs 20

# Export bit-exact ONNX (with NCHW optimization) or lifted FP32 ONNX
axjoint export-onnx mobilenetv2.joint -o mobilenetv2_exact.onnx --mode bit-exact
axjoint export-onnx mobilenetv2.joint -o mobilenetv2_fp32.onnx --mode clean-fp32
```

### Python API

```python
import numpy as np
from axjoint import JointSession

with JointSession("mobilenetv2.joint", backend="auto") as sess:
    x = np.zeros(sess.inputs[0].shape, dtype=sess.inputs[0].dtype)
    outputs = sess.run({sess.inputs[0].gname: x})
    for name, arr in outputs.items():
        print(name, arr.shape, arr.dtype)
```

### C++20 / C ABI

```cpp
#include "axjoint/runtime.hpp"

std::string err;
auto rt = axjoint::Runtime::Load("mobilenetv2.axir", axjoint::ExecutionBackend::kAuto, &err);
// Bind caller-allocated input/output buffers matching rt->inputs() / rt->outputs()
rt->Run(in_ptrs.data(), out_ptrs.data(), /*num_threads=*/4, &err);
```

See [docs/axir_format.md](docs/axir_format.md) for the `.axir` binary format
and C ABI (`axir_*`), and [docs/architecture.md](docs/architecture.md) for the
compiler and backend implementation notes.

### Bring-Your-Own-Model Tests

To verify 0-byte parity across a local directory of `.joint` models (for
example, downloaded from `AXERA-TECH/ax-models/ax620`):

```bash
AXJOINT_MODEL_DIR=/path/to/joints make byom-test
# With PyTorch reference and ONNX Runtime cross-checks:
PYTHONPATH=python AXJOINT_BUILD_DIR=build python tests/run_byom_tests.py \
    --model-dir /path/to/joints --verify-ref --verify-onnx
```

## License

`axjoint-emu` is licensed under `GPL-3.0-or-later`. See [LICENSE](LICENSE) and
[NOTICE.md](NOTICE.md).

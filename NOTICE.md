# Attribution & Licensing

`axjoint-emu` is distributed under the GNU General Public License version 3 or
later (`GPL-3.0-or-later`). See [LICENSE](LICENSE).

## Original Work

Copyright (C) 2026 kojimako.

- Pure-Python parser for AXERA Gen-1 Pulsar `.joint` and `.neu` containers
  (`python/axjoint/wire_pb.py`, `python/axjoint/joint.py`) without bundled
  vendor `.proto` descriptors or SDK binaries.
- Python reference interpreter (`python/axjoint/ref_runner.py`), hardware
  tile-merging IR and ONNX compiler (`python/axjoint/ir_compiler.py`), NCHW
  layout optimizer (`python/axjoint/onnx_nchw_opt.py`), and FP32 op-lifting
  compiler (`python/axjoint/onnx_clean_fp32.py`).
- `.axir` binary execution-plan compiler (`python/axjoint/axir_compiler.py`)
  and C++20 multi-backend runtime (`core/`):
  - ARM64 NEON and Apple Silicon SME2/SVE2 microkernels
  - x86_64 AVX2 and AVX-512 VNNI microkernels
  - Portable scalar fallback
  - Apple Metal 4 GPU backend (`MetalPerformancePrimitives`) with build-time
    embedded `.metallib`

## Disclaimer & Trademarks

This project is an independent, unofficial open-source interoperability and
emulation toolkit. It is not affiliated with, endorsed by, or sponsored by
Axera Semiconductor (AXERA-TECH). All trademarks belong to their respective
owners.

This repository contains no vendor SDK binaries, closed-source simulators,
vendor protobuf descriptor files, encrypted firmware artifacts, or `.joint`
model weights. Optional `make byom-test` runs require users to supply their own
`.joint` models via `AXJOINT_MODEL_DIR` (for example, public sample models from
`AXERA-TECH/ax-models`).

#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Bring-Your-Own-Model (BYOM) differential regression suite for ``axjoint-emu``.

Compiles every ``*.joint`` model in ``$AXJOINT_MODEL_DIR`` (or ``--model-dir``)
to a temporary ``.axir`` plan and checks 0-byte output parity across:
  - CPU single-thread vs CPU multi-thread (SIMD/SME2/AVX2/AVX-512/scalar)
  - Apple Metal 4 GPU (when available)
  - Optional Python reference interpreter (``--verify-ref``)
  - Optional bit-exact ONNX + NCHW optimizer via ONNX Runtime (``--verify-onnx``)

When ``AXJOINT_MODEL_DIR`` is unset and ``--model-dir`` is omitted, exits 0.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict

import numpy as np

from axjoint import AxirSession, backend_name, compile_joint_to_axir, metal_available, parse_joint_neu


def _random_inputs(sess: AxirSession, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ins: Dict[str, np.ndarray] = {}
    for t in sess.inputs:
        if t.dtype == np.uint8:
            ins[t.gname] = rng.integers(0, 256, size=t.shape, dtype=np.uint8)
        elif t.dtype == np.uint16:
            ins[t.gname] = rng.integers(0, 65536, size=t.shape, dtype=np.uint16)
        else:
            ins[t.gname] = rng.uniform(-2.0, 2.0, size=t.shape).astype(np.float32)
    return ins


def main() -> int:
    ap = argparse.ArgumentParser(description="Bring-Your-Own-Model 0-byte parity regression suite.")
    ap.add_argument("--model-dir", type=Path, default=None, help="Directory containing .joint files")
    ap.add_argument("--threads", type=int, default=4, help="Multi-thread CPU worker count")
    ap.add_argument("--verify-ref", action="store_true", help="Also verify against PyTorch reference runner")
    ap.add_argument("--verify-onnx", action="store_true", help="Also verify bit-exact ONNX + NCHW optimizer via ORT")
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of .joint files to test")
    args = ap.parse_args()

    model_dir = args.model_dir
    if model_dir is None:
        env = os.environ.get("AXJOINT_MODEL_DIR", "").strip()
        if not env:
            print("SKIP: AXJOINT_MODEL_DIR is unset (pass --model-dir or set AXJOINT_MODEL_DIR to run BYOM tests)")
            return 0
        model_dir = Path(env)

    if not model_dir.is_dir():
        print(f"ERROR: model directory not found: {model_dir}", file=sys.stderr)
        return 2

    joints = sorted(model_dir.glob("*.joint"))
    if args.limit > 0:
        joints = joints[: args.limit]
    if not joints:
        print(f"ERROR: no *.joint files found under {model_dir}", file=sys.stderr)
        return 2

    has_metal = metal_available()
    print(f"BYOM suite: {len(joints)} model(s) | cpu={backend_name('cpu')} | metal={backend_name('metal') if has_metal else 'unavailable'}")

    tmp = Path(tempfile.mkdtemp(prefix="axjoint_byom_"))
    tested = 0
    t0 = time.perf_counter()
    try:
        for jp in joints:
            neu = parse_joint_neu(jp)
            n_wbt = max(1, len(neu.wbt_blobs))
            for wi in range(n_wbt):
                tested += 1
                axir_p = tmp / f"{jp.stem}_wbt{wi}.axir"
                info = compile_joint_to_axir(jp, axir_p, wbt_index=wi)
                with AxirSession(axir_p, backend="cpu") as scpu:
                    ins = _random_inputs(scpu, seed=1000 + tested)
                    o1 = scpu.run(ins, num_threads=1)
                    o_mt = scpu.run(ins, num_threads=args.threads)
                    for k in o1:
                        if o1[k].tobytes() != o_mt[k].tobytes():
                            raise AssertionError(f"{jp.name}[wbt={wi}] {k}: CPU 1T vs {args.threads}T mismatch")

                    if has_metal:
                        with AxirSession(axir_p, backend="metal") as smtl:
                            om = smtl.run(ins)
                            for k in o1:
                                if o1[k].tobytes() != om[k].tobytes():
                                    raise AssertionError(f"{jp.name}[wbt={wi}] {k}: CPU vs Metal 4 mismatch")

                    if args.verify_ref:
                        from axjoint.ref_runner import AX620ANativeSession

                        ref = AX620ANativeSession(jp, wbt_index=wi)
                        raw_in = {t.neu_name: np.ascontiguousarray(ins[t.gname]).tobytes() for t in scpu.inputs}
                        raw_out = ref.run_raw(raw_in)
                        for t in scpu.outputs:
                            if o1[t.gname].tobytes() != raw_out[t.neu_name]:
                                raise AssertionError(f"{jp.name}[wbt={wi}] {t.gname}: CPU vs ref mismatch")

                    if args.verify_onnx:
                        import onnx
                        import onnxruntime as ort
                        from axjoint.ir_compiler import export_joint_to_onnx_merged
                        from axjoint.onnx_nchw_opt import optimize_onnx_model

                        onnx_p = tmp / f"{jp.stem}_wbt{wi}.onnx"
                        model, _ = export_joint_to_onnx_merged(jp, onnx_p, wbt_index=wi)
                        opt_model, _ = optimize_onnx_model(model)
                        onnx.save(opt_model, str(onnx_p))
                        ort_s = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
                        ort_in = {inp.name: ins[inp.name] for inp in ort_s.get_inputs()}
                        ort_outs = dict(zip([o.name for o in ort_s.get_outputs()], ort_s.run(None, ort_in)))
                        for t in scpu.outputs:
                            if o1[t.gname].tobytes() != np.ascontiguousarray(ort_outs[t.gname]).tobytes():
                                raise AssertionError(f"{jp.name}[wbt={wi}] {t.gname}: CPU vs ONNX(opt) mismatch")

                print(f"  [PASS] {jp.name} (wbt={wi}, ops={info['num_ops']}, {info['size_bytes']/1024:.1f} KiB) -> 0 B diff")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"BYOM PASS: {tested}/{tested} variants verified 0 B diff in {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

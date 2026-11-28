# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Command-line interface for ``axjoint-emu``."""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .axir_compiler import compile_joint_to_axir
from .joint import parse_joint_neu
from .session import AxirSession, JointSession


def _make_random_inputs(ios: List[Any], seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: Dict[str, np.ndarray] = {}
    for info in ios:
        if info.dtype == np.uint8:
            arr = rng.integers(0, 256, size=info.shape, dtype=np.uint8)
        elif info.dtype == np.uint16:
            arr = rng.integers(0, 65536, size=info.shape, dtype=np.uint16)
        else:
            arr = rng.uniform(-1.0, 1.0, size=info.shape).astype(np.float32)
        out[info.gname] = arr
    return out


def _cmd_inspect(args: argparse.Namespace) -> int:
    path: Path = args.model
    if path.suffix == ".axir":
        with AxirSession(path, backend="cpu") as sess:
            print(f"File:    {path} ({path.stat().st_size / 1024:.1f} KiB)")
            print(f"Format:  AXIR v1 | ops={sess.num_ops}")
            print("Inputs:")
            for t in sess.inputs:
                print(f"  [{t.idx}] {t.gname} (neu={t.neu_name}) shape={list(t.shape)} dtype={np.dtype(t.dtype).name}")
            print("Outputs:")
            for t in sess.outputs:
                print(f"  [{t.idx}] {t.gname} (neu={t.neu_name}) shape={list(t.shape)} dtype={np.dtype(t.dtype).name}")
        return 0

    neu = parse_joint_neu(path)
    meta = neu.meta
    cmds = neu.pulsar_model.cmds.cmds
    cmd_hist: collections.Counter[str] = collections.Counter()
    quant_hist: collections.Counter[str] = collections.Counter()
    for c in cmds:
        w = c.WhichOneof("cmd")
        if w:
            cmd_hist[w] += 1
        if w == "conv":
            w_bit = c.conv.w_bit
            f_bit = c.conv.inputs[0].bit if c.conv.inputs else 0
            quant_hist[f"{w_bit}w{f_bit}f"] += 1

    print(f"File:       {path} ({path.stat().st_size / 1024:.1f} KiB)")
    print(f"Parts:      {neu.parts}")
    print(f"VNPU:       {meta.vnpu if meta else 'UNKNOWN'}")
    print(f"WBT banks:  {len(neu.wbt_blobs)} ({neu.wbt_names})")
    print(f"Microcode:  {neu.mcode_count} instructions across {neu.eu_count} EUs")
    print(f"Commands:   {len(cmds)} total — {dict(cmd_hist.most_common())}")
    if quant_hist:
        print(f"Conv quant: {dict(quant_hist.most_common())}")
    if meta:
        print(f"Inputs ({len(meta.inputs)}):")
        for t in meta.inputs:
            print(
                f"  [{t.idx}] {t.logical_name} (neu={t.neu_op}) "
                f"shape={t.joint_shape} neu_shape={t.neu_shape} dtype={t.dtype} fmt={t.data_format}"
            )
        print(f"Outputs ({len(meta.outputs)}):")
        for t in meta.outputs:
            print(
                f"  [{t.idx}] {t.logical_name} (neu={t.neu_op}) "
                f"shape={t.joint_shape} neu_shape={t.neu_shape} dtype={t.dtype}"
            )
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    info = compile_joint_to_axir(args.joint, args.output, wbt_index=args.wbt_index)
    print(
        f"Compiled {args.joint.name} -> {args.output} "
        f"({info['size_bytes'] / 1024:.1f} KiB, {info['num_ops']} ops, {info['compile_ms']:.1f} ms)"
    )
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if args.mode == "clean-fp32":
        from .onnx_clean_fp32 import export_joint_to_onnx_clean_fp32

        _, info = export_joint_to_onnx_clean_fp32(
            args.joint,
            args.output,
            wbt_index=args.wbt_index,
            variant=args.variant,
            lift_sparse_add=not args.no_lift_add,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Exported clean FP32 ONNX: {args.output} "
            f"({info['total_nodes']} nodes, {info['file_mb']:.2f} MB, {dt_ms:.0f} ms)"
        )
        return 0

    from .ir_compiler import export_joint_to_onnx_merged

    model, _ = export_joint_to_onnx_merged(args.joint, args.output, wbt_index=args.wbt_index)
    if not args.no_opt:
        import onnx
        from .onnx_nchw_opt import optimize_onnx_model

        model, _ = optimize_onnx_model(model)
        onnx.save(model, str(args.output))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"Exported bit-exact ONNX: {args.output} "
        f"({len(model.graph.node)} nodes, {sz_mb:.2f} MB, opt={not args.no_opt}, {dt_ms:.0f} ms)"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    path: Path = args.model
    if args.backend == "ref":
        from .ref_runner import AX620ANativeSession

        ref = AX620ANativeSession(path, wbt_index=args.wbt_index)
        raw_in: Dict[str, bytes] = {}
        rng = np.random.default_rng(args.seed)
        if args.input_npz:
            data = np.load(args.input_npz)
            for k in data.files:
                raw_in[k] = np.ascontiguousarray(data[k]).tobytes()
        for name, (s0, s1) in ref.neu.input_addrs.items():
            if name not in raw_in:
                raw_in[name] = rng.integers(0, 256, size=s1 - s0, dtype=np.uint8).tobytes()
        t0 = time.perf_counter()
        raw_out = ref.run_raw(raw_in)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Backend: ref-pytorch | elapsed={dt_ms:.2f} ms | outputs={len(raw_out)}")
        for k, v in raw_out.items():
            print(f"  {k}: {len(v)} bytes")
        if args.save_npz:
            np.savez(args.save_npz, **{k: np.frombuffer(v, dtype=np.uint8) for k, v in raw_out.items()})
        return 0

    sess_cm: Any = (
        AxirSession(path, backend=args.backend)
        if path.suffix == ".axir"
        else JointSession(path, backend=args.backend, wbt_index=args.wbt_index, num_threads=args.threads)
    )
    with sess_cm as sess:
        if args.input_npz:
            npz = np.load(args.input_npz)
            inputs = {k: npz[k] for k in npz.files}
        else:
            inputs = _make_random_inputs(sess.inputs, args.seed)
        t0 = time.perf_counter()
        outs = sess.run(inputs, num_threads=args.threads)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Backend: {sess.backend_name} | elapsed={dt_ms:.2f} ms | outputs={len(outs)}")
        for k, arr in outs.items():
            print(
                f"  {k}: shape={list(arr.shape)} dtype={arr.dtype} "
                f"min={float(arr.min()):.4g} max={float(arr.max()):.4g}"
            )
        if args.save_npz:
            np.savez(args.save_npz, **outs)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    path: Path = args.model
    sess_cm: Any = (
        AxirSession(path, backend=args.backend)
        if path.suffix == ".axir"
        else JointSession(path, backend=args.backend, wbt_index=args.wbt_index, num_threads=args.threads)
    )
    with sess_cm as sess:
        inputs = _make_random_inputs(sess.inputs, args.seed)
        for _ in range(args.warmup):
            sess.run(inputs, num_threads=args.threads)
        times_ms: List[float] = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sess.run(inputs, num_threads=args.threads)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times_ms))
        p95 = float(np.percentile(times_ms, 95))
        fps = 1000.0 / med if med > 0 else 0.0
        print(
            f"[{path.name}] backend={sess.backend_name} threads={args.threads} "
            f"runs={args.runs} | median={med:.2f} ms ({fps:.1f} FPS) | p95={p95:.2f} ms | min={min(times_ms):.2f} ms"
        )
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="axjoint",
        description="Bit-exact cross-platform runtime and ONNX compiler for AXERA Gen-1 Pulsar (.joint / .neu) models.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .joint, .neu, or .axir file")
    p_ins.add_argument("model", type=Path)
    p_ins.set_defaults(func=_cmd_inspect)

    p_cmp = sub.add_parser("compile", help="Compile a .joint/.neu model to a compact .axir execution plan")
    p_cmp.add_argument("joint", type=Path)
    p_cmp.add_argument("-o", "--output", type=Path, required=True)
    p_cmp.add_argument("--wbt-index", type=int, default=0)
    p_cmp.set_defaults(func=_cmd_compile)

    p_exp = sub.add_parser("export-onnx", help="Export a .joint/.neu model to standard ONNX Opset-17")
    p_exp.add_argument("joint", type=Path)
    p_exp.add_argument("-o", "--output", type=Path, required=True)
    p_exp.add_argument("--mode", choices=["bit-exact", "clean-fp32"], default="bit-exact")
    p_exp.add_argument("--no-opt", action="store_true", help="Skip bit-exact NCHW optimization (bit-exact mode)")
    p_exp.add_argument("--variant", choices=["clip", "relu"], default="clip", help="Activation variant (clean-fp32 mode)")
    p_exp.add_argument("--no-lift-add", action="store_true", help="Skip sparse 1x1 Conv -> Add lifting (clean-fp32 mode)")
    p_exp.add_argument("--wbt-index", type=int, default=0)
    p_exp.set_defaults(func=_cmd_export_onnx)

    p_run = sub.add_parser("run", help="Execute one inference on a .joint or .axir model")
    p_run.add_argument("model", type=Path)
    p_run.add_argument("--backend", choices=["auto", "cpu", "metal", "ref"], default="auto")
    p_run.add_argument("--threads", type=int, default=4)
    p_run.add_argument("--wbt-index", type=int, default=0)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--input-npz", type=Path, default=None)
    p_run.add_argument("--save-npz", type=Path, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_ben = sub.add_parser("bench", help="Benchmark a .joint or .axir model")
    p_ben.add_argument("model", type=Path)
    p_ben.add_argument("--backend", choices=["auto", "cpu", "metal"], default="auto")
    p_ben.add_argument("--threads", type=int, default=4)
    p_ben.add_argument("--wbt-index", type=int, default=0)
    p_ben.add_argument("--warmup", type=int, default=3)
    p_ben.add_argument("--runs", type=int, default=20)
    p_ben.add_argument("--seed", type=int, default=42)
    p_ben.set_defaults(func=_cmd_bench)

    ns = ap.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())

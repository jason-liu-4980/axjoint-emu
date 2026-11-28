# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Bit-exact NCHW layout propagation and graph optimizer for AX620A ONNX models.

Post-processes ONNX Opset-17 models emitted by `axjoint.ir_compiler` to reduce
NHWC<->NCHW transpose churn, redundant Cast/Reshape/Slice/Tile/Expand/Concat
copies, and ORT CPU trailing-1 broadcast bottlenecks while preserving 0-byte
output parity against `AX620ANativeSession`.

Passes (iterated to fixed point):
  - Pass 1 (Cleanup and canonicalization): remove redundant `Identity` and
    no-op `Reshape`/`Cast`/`Slice`/`Pad`/`Concat`/`Expand`, merge consecutive
    `Reshape`/`Transpose`/`Concat`/`Pad`, convert order-preserving `Transpose`
    to `Reshape`, CSE pure ops, fold small constant ops, prune dead nodes, and
    deduplicate initializers.
  - Pass 2 (Sparse `Gather(Concat(...), gidx)` decomposition and transpose
    index remapping): splits large `Concat` pools built only for sparse `Gather`
    and remaps static `Gather` indices into pre-`Transpose` NCHW tensors.
  - Pass 3 (Demand-driven `(N, *spatial, C) <-> (N, C, *spatial)` NCHW
    propagation): propagates NCHW twins through `Cast`, elementwise ops,
    `Concat`, `Pad`, `Slice`, `Expand`, `Resize`, spatial/batch `Reshape`, and
    1D pointwise FMA chains to cancel `Transpose` pairs.
  - Pass 4 (`uint8` range analysis and `Cast(f32 -> u8)` push-up): tracks
    tensors proven to hold exact integers in `[0..255]` and pushes
    `Cast(FLOAT->UINT8)` upstream of layout/shape ops while avoiding `MaxPool`.
  - Pass 5 (ORT CPU bit-exact rewrites):
      5A. Trailing-1 dim squeeze around scalar-broadcast binary ops.
      5B. Exact uint16 byte-split (`Div(i32, 256)` -> `Mul(1/256)/Floor`).
      5C. Replace `Tile([M, 1], [1, K]) -> Reshape -> BinOp` with 2D broadcast.
      5D. Un-expand periodic/scalar `Expand -> Reshape -> BinOp` via 2D broadcast.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


# Graph Metadata & Helpers

_UNARY_LAYOUT_INVARIANT = frozenset({"Cast", "Round", "Clip", "Relu", "Abs", "Floor", "Neg"})
_BINARY_ELEMENTWISE = frozenset({"Add", "Sub", "Mul", "Div", "Max", "Min"})
_CSE_PURE_OPS = frozenset({
    "Cast",
    "Transpose",
    "Reshape",
    "Slice",
    "Pad",
    "Concat",
    "Expand",
    "Round",
    "Clip",
    "Floor",
    "Abs",
    "Relu",
    "Neg",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Max",
    "Min",
    "Gather",
})


def _get_attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for a in node.attribute:
        if a.name == name:
            val = helper.get_attribute_value(a)
            if isinstance(val, bytes):
                return val.decode("utf-8", errors="ignore")
            return val
    return default


def _nc_to_nhc_perm(rank: int) -> Tuple[int, ...]:
    """`(N, C, d1, ..., dk) -> (N, d1, ..., dk, C)`."""
    return (0,) + tuple(range(2, rank)) + (1,)


def _nhc_to_nc_perm(rank: int) -> Tuple[int, ...]:
    """`(N, d1, ..., dk, C) -> (N, C, d1, ..., dk)`."""
    return (0, rank - 1) + tuple(range(1, rank - 1))


def _nhc_to_nc_axis(axis: int, rank: int) -> int:
    a = axis % rank
    if a == 0:
        return 0
    if a == rank - 1:
        return 1
    return a + 1


def _nhc_to_nc_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return (shape[0], shape[-1]) + shape[1:-1]


def _nc_to_nhc_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return (shape[0],) + shape[2:] + (shape[1],)


def _is_static_shape(sh: Optional[Tuple[int, ...]]) -> bool:
    return sh is not None and all(isinstance(d, int) and d > 0 for d in sh)


def _prod(sh: Sequence[int]) -> int:
    p = 1
    for d in sh:
        p *= int(d)
    return p


def _compose_perm(p1: Sequence[int], p2: Sequence[int]) -> Tuple[int, ...]:
    return tuple(p1[i] for i in p2)


def _transpose_preserves_order(in_shape: Tuple[int, ...], perm: Sequence[int]) -> bool:
    """True iff all dims > 1 remain in identical relative order (so Transpose == Reshape)."""
    nu_in = [i for i, d in enumerate(in_shape) if d > 1]
    nu_out = [int(p) for p in perm if in_shape[int(p)] > 1]
    return nu_in == nu_out


def _dtype_to_np(dt: int) -> Optional[np.dtype]:
    mapping = {
        TensorProto.FLOAT: np.dtype(np.float32),
        TensorProto.UINT8: np.dtype(np.uint8),
        TensorProto.INT8: np.dtype(np.int8),
        TensorProto.UINT16: np.dtype(np.uint16),
        TensorProto.INT16: np.dtype(np.int16),
        TensorProto.INT32: np.dtype(np.int32),
        TensorProto.INT64: np.dtype(np.int64),
        TensorProto.DOUBLE: np.dtype(np.float64),
        TensorProto.BOOL: np.dtype(np.bool_),
    }
    return mapping.get(dt)


def _np_to_dtype(dt: np.dtype) -> int:
    mapping = {
        np.dtype(np.float32): TensorProto.FLOAT,
        np.dtype(np.uint8): TensorProto.UINT8,
        np.dtype(np.int8): TensorProto.INT8,
        np.dtype(np.uint16): TensorProto.UINT16,
        np.dtype(np.int16): TensorProto.INT16,
        np.dtype(np.int32): TensorProto.INT32,
        np.dtype(np.int64): TensorProto.INT64,
        np.dtype(np.float64): TensorProto.DOUBLE,
        np.dtype(np.bool_): TensorProto.BOOL,
    }
    return mapping[np.dtype(dt)]


class _OptGraph:
    """Mutable working representation of an ONNX graph with fresh shape/dtype inference."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.model = copy.deepcopy(model)
        self.nodes: List[onnx.NodeProto] = list(self.model.graph.node)
        self.inits: Dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init).copy() for init in self.model.graph.initializer
        }
        self.inputs: List[onnx.ValueInfoProto] = list(self.model.graph.input)
        self.outputs: List[onnx.ValueInfoProto] = list(self.model.graph.output)
        self.input_names: Set[str] = {vi.name for vi in self.inputs}
        self.output_names: Set[str] = {vi.name for vi in self.outputs}
        self._uid_counter: int = 0
        self._init_dedup: Dict[Tuple[int, Tuple[int, ...], bytes], str] = {}
        self._rebuild_init_dedup()

        self.shapes: Dict[str, Tuple[int, ...]] = {}
        self.dtypes: Dict[str, int] = {}
        self.prod: Dict[str, Tuple[int, onnx.NodeProto]] = {}
        self.cons: Dict[str, List[Tuple[int, onnx.NodeProto]]] = {}
        self.refresh()

    def _rebuild_init_dedup(self) -> None:
        self._init_dedup.clear()
        for name, arr in self.inits.items():
            key = (_np_to_dtype(arr.dtype), arr.shape, arr.tobytes())
            if key not in self._init_dedup:
                self._init_dedup[key] = name

    def uid(self, prefix: str) -> str:
        while True:
            self._uid_counter += 1
            cand = f"opt_{prefix}_{self._uid_counter}"
            if (
                cand not in self.inits
                and cand not in self.prod
                and cand not in self.input_names
                and cand not in self.output_names
            ):
                return cand

    def add_const(self, prefix: str, arr: np.ndarray) -> str:
        arr = np.ascontiguousarray(arr)
        key = (_np_to_dtype(arr.dtype), arr.shape, arr.tobytes())
        existing = self._init_dedup.get(key)
        if existing is not None and existing in self.inits:
            return existing
        name = self.uid(prefix)
        self.inits[name] = arr
        self._init_dedup[key] = name
        self.shapes[name] = arr.shape
        self.dtypes[name] = _np_to_dtype(arr.dtype)
        return name

    def const_i64(self, vals: Sequence[int]) -> str:
        return self.add_const("i64", np.asarray(vals, dtype=np.int64))

    def const_scalar(self, val: Any, dtype: Any) -> str:
        return self.add_const("sc", np.asarray([val], dtype=dtype))

    def build_model(self) -> onnx.ModelProto:
        init_protos = [numpy_helper.from_array(arr, name=name) for name, arr in self.inits.items()]
        g = helper.make_graph(
            self.nodes,
            name=self.model.graph.name or "optimized",
            inputs=self.inputs,
            outputs=self.outputs,
            initializer=init_protos,
        )
        m = helper.make_model(g, opset_imports=list(self.model.opset_import))
        m.ir_version = self.model.ir_version or 8
        return m

    def refresh(self) -> None:
        """Re-index producers/consumers and run clean shape + type inference."""
        self.prod = {}
        self.cons = collections.defaultdict(list)
        for i, n in enumerate(self.nodes):
            for o in n.output:
                if o:
                    self.prod[o] = (i, n)
            for inp in n.input:
                if inp:
                    self.cons[inp].append((i, n))

        m = self.build_model()
        del m.graph.value_info[:]
        m = onnx.shape_inference.infer_shapes(m)
        g = m.graph

        self.shapes = {}
        self.dtypes = {}
        for vi in list(g.input) + list(g.output) + list(g.value_info):
            if vi.type.HasField("tensor_type"):
                tt = vi.type.tensor_type
                if tt.elem_type:
                    self.dtypes[vi.name] = tt.elem_type
                if tt.HasField("shape"):
                    dims = []
                    ok = True
                    for d in tt.shape.dim:
                        if d.HasField("dim_value") and d.dim_value > 0:
                            dims.append(int(d.dim_value))
                        else:
                            ok = False
                            break
                    if ok:
                        self.shapes[vi.name] = tuple(dims)
        for name, arr in self.inits.items():
            self.shapes[name] = arr.shape
            self.dtypes[name] = _np_to_dtype(arr.dtype)

    def replace_all_uses(self, old_name: str, new_name: str) -> None:
        if old_name == new_name:
            return
        for n in self.nodes:
            for j in range(len(n.input)):
                if n.input[j] == old_name:
                    n.input[j] = new_name
        if old_name in self.output_names:
            # Preserve exact graph output name via Identity (cleaned up if safe in DCE/cleanup)
            self.nodes.append(helper.make_node("Identity", [new_name], [old_name]))

    def prune_dead_and_dedup_inits(self) -> bool:
        """Topological reverse-reachability DCE + initializer content deduplication."""
        changed = False
        # 1. Deduplicate initializers with identical (dtype, shape, bytes)
        canon: Dict[Tuple[int, Tuple[int, ...], bytes], str] = {}
        remap: Dict[str, str] = {}
        for name in sorted(self.inits.keys()):
            arr = self.inits[name]
            key = (_np_to_dtype(arr.dtype), arr.shape, arr.tobytes())
            if key in canon:
                remap[name] = canon[key]
            else:
                canon[key] = name
        if remap:
            for n in self.nodes:
                for j in range(len(n.input)):
                    if n.input[j] in remap:
                        n.input[j] = remap[n.input[j]]
                        changed = True

        # 2. Reverse reachability from graph outputs (works even if nodes not sorted)
        prod_idx: Dict[str, int] = {}
        for i, n in enumerate(self.nodes):
            for o in n.output:
                if o:
                    prod_idx[o] = i

        live_tensors: Set[str] = set(self.output_names)
        live_nodes: Set[int] = set()
        stack: List[str] = list(self.output_names)
        while stack:
            t = stack.pop()
            ni = prod_idx.get(t)
            if ni is not None and ni not in live_nodes:
                live_nodes.add(ni)
                for inp in self.nodes[ni].input:
                    if inp and inp not in live_tensors:
                        live_tensors.add(inp)
                        stack.append(inp)

        if len(live_nodes) < len(self.nodes):
            self.nodes = [n for i, n in enumerate(self.nodes) if i in live_nodes]
            changed = True

        dead_inits = [k for k in self.inits if k not in live_tensors]
        if dead_inits:
            for k in dead_inits:
                del self.inits[k]
            changed = True

        self._rebuild_init_dedup()
        return changed

    def topological_sort(self) -> None:
        """Stable topological sort of `self.nodes`."""
        prod_idx: Dict[str, int] = {}
        for i, n in enumerate(self.nodes):
            for o in n.output:
                if o:
                    prod_idx[o] = i
        n_nodes = len(self.nodes)
        indeg = [0] * n_nodes
        adj: List[List[int]] = [[] for _ in range(n_nodes)]
        for i, n in enumerate(self.nodes):
            seen: Set[int] = set()
            for inp in n.input:
                p = prod_idx.get(inp)
                if p is not None and p != i and p not in seen:
                    seen.add(p)
                    adj[p].append(i)
                    indeg[i] += 1
        # Use min-heap / sorted order to preserve original relative order
        import heapq

        heap = [i for i in range(n_nodes) if indeg[i] == 0]
        heapq.heapify(heap)
        order: List[int] = []
        while heap:
            u = heapq.heappop(heap)
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, v)
        if len(order) == n_nodes:
            self.nodes = [self.nodes[i] for i in order]


# Pass 1: Cleanup, Identity/No-op Elimination, CSE, Small Constant Folding

def _is_identity_slice(g: _OptGraph, n: onnx.NodeProto) -> bool:
    x = n.input[0]
    sh = g.shapes.get(x)
    if not _is_static_shape(sh):
        return False
    assert sh is not None
    rank = len(sh)
    starts = g.inits.get(n.input[1])
    ends = g.inits.get(n.input[2])
    if starts is None or ends is None:
        return False
    axes = g.inits.get(n.input[3]) if len(n.input) >= 4 and n.input[3] else np.arange(len(starts), dtype=np.int64)
    steps = g.inits.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else np.ones(len(starts), dtype=np.int64)
    if axes is None or steps is None:
        return False
    for s, e, a, st in zip(starts.tolist(), ends.tolist(), axes.tolist(), steps.tolist()):
        if int(st) != 1:
            return False
        ax = int(a) % rank
        d = sh[ax]
        s_n = int(s) + d if int(s) < 0 else int(s)
        e_n = int(e) + d if int(e) < 0 else int(e)
        s_n = max(0, min(d, s_n))
        e_n = max(0, min(d, e_n))
        if s_n != 0 or e_n != d:
            return False
    return True


def _pass_cleanup(g: _OptGraph) -> bool:
    changed = False
    new_nodes: List[onnx.NodeProto] = []
    # Map old tensor -> replacement tensor during this sweep
    repl: Dict[str, str] = {}

    def resolve(t: str) -> str:
        seen: Set[str] = set()
        while t in repl and t not in seen:
            seen.add(t)
            t = repl[t]
        return t

    # Track producers in new_nodes for chaining
    cur_prod: Dict[str, onnx.NodeProto] = {}

    for n in g.nodes:
        # Resolve inputs
        for j in range(len(n.input)):
            if n.input[j]:
                r = resolve(n.input[j])
                if r != n.input[j]:
                    n.input[j] = r
                    changed = True

        op = n.op_type
        out = n.output[0] if len(n.output) == 1 else None
        is_gout = out in g.output_names if out else False

        # 1. Remove Identity (non-graph-output, or fold into unique producer when safe)
        if op == "Identity" and out is not None:
            src = n.input[0]
            if not is_gout:
                repl[out] = src
                changed = True
                continue
            # If src is produced by a node whose only consumer is this Identity and src is not a graph I/O/init:
            if (
                src not in g.input_names
                and src not in g.output_names
                and src not in g.inits
                and src in cur_prod
                and len(g.cons.get(src, [])) == 1
            ):
                pnode = cur_prod[src]
                if len(pnode.output) == 1 and pnode.output[0] == src:
                    pnode.output[0] = out
                    cur_prod[out] = pnode
                    del cur_prod[src]
                    changed = True
                    continue

        # 2. Pure constant folding (small results only: <= 65536 elems, never expand huge buffers)
        if out is not None and not is_gout and all((not inp or inp in g.inits) for inp in n.input):
            folded = _try_fold_const(g, n, max_elems=65536)
            if folded is not None:
                cname = g.add_const("cfold", folded)
                repl[out] = cname
                changed = True
                continue

        # 3. Reshape cleanup: no-op Reshape, Reshape(Reshape(x))
        if op == "Reshape" and out is not None:
            src = n.input[0]
            pnode = cur_prod.get(src)
            if pnode is not None and pnode.op_type == "Reshape":
                n.input[0] = pnode.input[0]
                src = n.input[0]
                changed = True
            in_sh = g.shapes.get(src)
            tgt_arr = g.inits.get(n.input[1])
            if in_sh is not None and tgt_arr is not None:
                tgt = tuple(int(v) for v in tgt_arr.tolist())
                if tuple(in_sh) == tgt and not is_gout:
                    repl[out] = src
                    changed = True
                    continue

        # 4. Transpose cleanup: Transpose(Transpose), identity perm, order-preserving Transpose -> Reshape
        if op == "Transpose" and out is not None:
            src = n.input[0]
            perm = tuple(int(v) for v in _get_attr(n, "perm", []))
            pnode = cur_prod.get(src)
            if pnode is not None and pnode.op_type == "Transpose":
                p1 = tuple(int(v) for v in _get_attr(pnode, "perm", []))
                if len(p1) == len(perm):
                    perm = _compose_perm(p1, perm)
                    n = helper.make_node("Transpose", [pnode.input[0]], [out], perm=list(perm))
                    src = pnode.input[0]
                    changed = True
            if list(perm) == list(range(len(perm))) and not is_gout:
                repl[out] = src
                changed = True
                continue
            in_sh = g.shapes.get(src)
            if _is_static_shape(in_sh) and len(in_sh) == len(perm):  # type: ignore[arg-type]
                assert in_sh is not None
                if _transpose_preserves_order(in_sh, perm):
                    out_sh = tuple(in_sh[p] for p in perm)
                    if out_sh == in_sh and not is_gout:
                        repl[out] = src
                        changed = True
                        continue
                    n = helper.make_node("Reshape", [src, g.const_i64(out_sh)], [out])
                    op = "Reshape"
                    changed = True

        # 5. Cast no-op & Cast(Cast)
        if op == "Cast" and out is not None:
            src = n.input[0]
            to_t = int(_get_attr(n, "to", 0))
            src_dt = g.dtypes.get(src)
            if src_dt is not None and src_dt == to_t and not is_gout:
                repl[out] = src
                changed = True
                continue
            pnode = cur_prod.get(src)
            if pnode is not None and pnode.op_type == "Cast":
                p_in = pnode.input[0]
                p_in_dt = g.dtypes.get(p_in)
                # UINT8 -> FLOAT -> UINT8 is bit-exact identity
                if p_in_dt == TensorProto.UINT8 and to_t == TensorProto.UINT8 and not is_gout:
                    repl[out] = p_in
                    changed = True
                    continue
                # INT32/INT64 -> FLOAT -> ... cannot simplify; UINT8 -> FLOAT -> INT32 == UINT8 -> INT32
                if p_in_dt == TensorProto.UINT8 and to_t in (TensorProto.INT32, TensorProto.INT64):
                    n = helper.make_node("Cast", [p_in], [out], to=to_t)
                    changed = True

        # 6. Identity Slice
        if op == "Slice" and out is not None and not is_gout:
            if _is_identity_slice(g, n):
                repl[out] = n.input[0]
                changed = True
                continue

        # 7. Zero Pad & consecutive constant Pad merge
        if op == "Pad" and out is not None:
            pads_arr = g.inits.get(n.input[1])
            mode = _get_attr(n, "mode", "constant")
            if pads_arr is not None:
                if np.all(pads_arr == 0) and not is_gout:
                    repl[out] = n.input[0]
                    changed = True
                    continue
                pnode = cur_prod.get(n.input[0])
                if (
                    mode == "constant"
                    and pnode is not None
                    and pnode.op_type == "Pad"
                    and _get_attr(pnode, "mode", "constant") == "constant"
                ):
                    p1_arr = g.inits.get(pnode.input[1])
                    v1 = g.inits.get(pnode.input[2]) if len(pnode.input) >= 3 and pnode.input[2] else None
                    v2 = g.inits.get(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
                    v1_val = float(v1.flat[0]) if v1 is not None else 0.0
                    v2_val = float(v2.flat[0]) if v2 is not None else 0.0
                    if p1_arr is not None and len(p1_arr) == len(pads_arr) and v1_val == v2_val:
                        merged_pads = p1_arr.astype(np.int64) + pads_arr.astype(np.int64)
                        ins = [pnode.input[0], g.add_const("pads", merged_pads)]
                        if len(n.input) >= 3 and n.input[2]:
                            ins.append(n.input[2])
                        n = helper.make_node("Pad", ins, [out], mode="constant")
                        changed = True

        # 8. Single-input Concat & same-axis nested Concat flattening
        if op == "Concat" and out is not None:
            if len(n.input) == 1 and not is_gout:
                repl[out] = n.input[0]
                changed = True
                continue
            ax = int(_get_attr(n, "axis", 0))
            in_sh0 = g.shapes.get(n.input[0])
            if _is_static_shape(in_sh0):
                assert in_sh0 is not None
                rank = len(in_sh0)
                ax_norm = ax % rank
                flat_ins: List[str] = []
                did_flat = False
                for cinp in n.input:
                    pn = cur_prod.get(cinp)
                    if pn is not None and pn.op_type == "Concat":
                        p_sh = g.shapes.get(pn.input[0])
                        if _is_static_shape(p_sh) and len(p_sh) == rank:  # type: ignore[arg-type]
                            p_ax = int(_get_attr(pn, "axis", 0)) % rank
                            if p_ax == ax_norm and len(g.cons.get(cinp, [])) == 1:
                                flat_ins.extend(pn.input)
                                did_flat = True
                                continue
                    flat_ins.append(cinp)
                if did_flat:
                    n = helper.make_node("Concat", flat_ins, [out], axis=ax_norm)
                    changed = True

        # 9. No-op Expand
        if op == "Expand" and out is not None and not is_gout:
            in_sh = g.shapes.get(n.input[0])
            sh_arr = g.inits.get(n.input[1])
            if in_sh is not None and sh_arr is not None:
                if tuple(in_sh) == tuple(int(v) for v in sh_arr.tolist()):
                    repl[out] = n.input[0]
                    changed = True
                    continue

        new_nodes.append(n)
        if out is not None:
            cur_prod[out] = n

    # Final pass over repl for any graph outputs or remaining refs
    if repl:
        for n in new_nodes:
            for j in range(len(n.input)):
                if n.input[j]:
                    r = resolve(n.input[j])
                    if r != n.input[j]:
                        n.input[j] = r
                        changed = True

    g.nodes = new_nodes

    # 10. CSE for pure ops (merges duplicate Cast(u8) / Transpose / Reshape on fan-out tensors)
    if _pass_cse(g):
        changed = True

    if g.prune_dead_and_dedup_inits():
        changed = True
    if changed:
        g.topological_sort()
        g.refresh()
    return changed


def _try_fold_const(g: _OptGraph, n: onnx.NodeProto, max_elems: int = 65536) -> Optional[np.ndarray]:
    op = n.op_type
    if op == "Reshape":
        arr = g.inits[n.input[0]]
        tgt = tuple(int(v) for v in g.inits[n.input[1]].tolist())
        return arr.reshape(tgt).copy()
    if op == "Transpose":
        arr = g.inits[n.input[0]]
        perm = [int(v) for v in _get_attr(n, "perm", list(range(arr.ndim - 1, -1, -1)))]
        return np.ascontiguousarray(np.transpose(arr, perm))
    if op == "Cast":
        arr = g.inits[n.input[0]]
        np_dt = _dtype_to_np(int(_get_attr(n, "to", 0)))
        if np_dt is None:
            return None
        return arr.astype(np_dt)
    if op == "Concat":
        arrs = [g.inits[x] for x in n.input]
        if sum(a.size for a in arrs) > max_elems:
            return None
        ax = int(_get_attr(n, "axis", 0))
        return np.ascontiguousarray(np.concatenate(arrs, axis=ax))
    if op == "Slice":
        arr = g.inits[n.input[0]]
        starts = g.inits[n.input[1]].tolist()
        ends = g.inits[n.input[2]].tolist()
        axes = g.inits[n.input[3]].tolist() if len(n.input) >= 4 and n.input[3] else list(range(len(starts)))
        steps = g.inits[n.input[4]].tolist() if len(n.input) >= 5 and n.input[4] else [1] * len(starts)
        sl = [slice(None)] * arr.ndim
        for s, e, a, st in zip(starts, ends, axes, steps):
            ax = int(a) % arr.ndim
            sl[ax] = slice(int(s), int(e), int(st))
        res = np.ascontiguousarray(arr[tuple(sl)])
        return res if res.size <= max_elems else None
    if op == "Gather":
        data = g.inits[n.input[0]]
        idx = g.inits[n.input[1]]
        ax = int(_get_attr(n, "axis", 0))
        out_elems = (data.size // data.shape[ax]) * idx.size
        if out_elems > max_elems:
            return None
        return np.ascontiguousarray(np.take(data, idx, axis=ax))
    if op == "Pad" and _get_attr(n, "mode", "constant") == "constant":
        arr = g.inits[n.input[0]]
        pads = g.inits[n.input[1]].tolist()
        r = arr.ndim
        pw = [(int(pads[i]), int(pads[i + r])) for i in range(r)]
        out_sh = [arr.shape[i] + pw[i][0] + pw[i][1] for i in range(r)]
        if _prod(out_sh) > max_elems:
            return None
        cval = g.inits[n.input[2]].flat[0] if len(n.input) >= 3 and n.input[2] else arr.dtype.type(0)
        return np.ascontiguousarray(np.pad(arr, pw, mode="constant", constant_values=cval))
    return None


def _pass_cse(g: _OptGraph) -> bool:
    seen: Dict[Tuple[Any, ...], str] = {}
    repl: Dict[str, str] = {}
    changed = False

    def attr_key(n: onnx.NodeProto) -> Tuple[Any, ...]:
        items = []
        for a in sorted(n.attribute, key=lambda x: x.name):
            v = helper.get_attribute_value(a)
            if isinstance(v, list):
                v = tuple(v)
            items.append((a.name, v))
        return tuple(items)

    new_nodes: List[onnx.NodeProto] = []
    for n in g.nodes:
        for j in range(len(n.input)):
            if n.input[j] in repl:
                n.input[j] = repl[n.input[j]]
                changed = True
        if n.op_type in _CSE_PURE_OPS and len(n.output) == 1 and n.output[0] not in g.output_names:
            key = (n.op_type, tuple(n.input), attr_key(n))
            prev = seen.get(key)
            if prev is not None:
                repl[n.output[0]] = prev
                changed = True
                continue
            seen[key] = n.output[0]
        new_nodes.append(n)
    if changed:
        g.nodes = new_nodes
    return changed


# Pass 2: Sparse `Gather(Concat(pool), gidx)` & Pre-Transpose Gather Remapping

def _unwrap_flat_transpose(
    g: _OptGraph, tname: str
) -> Optional[Tuple[str, Tuple[int, ...], Tuple[int, ...]]]:
    """If `tname` is `Reshape(Transpose(src, perm), [N])`, return `(src, src_shape, perm)`."""
    if tname not in g.prod:
        return None
    _, n = g.prod[tname]
    if n.op_type == "Reshape":
        inner = n.input[0]
        if inner in g.prod:
            _, tn = g.prod[inner]
            if tn.op_type == "Transpose":
                src = tn.input[0]
                src_sh = g.shapes.get(src)
                perm = tuple(int(v) for v in _get_attr(tn, "perm", []))
                if _is_static_shape(src_sh) and len(perm) == len(src_sh):  # type: ignore[arg-type]
                    assert src_sh is not None
                    return src, src_sh, perm
    return None


def _remap_flat_idx_through_transpose(
    flat_idx: np.ndarray, src_shape: Tuple[int, ...], perm: Tuple[int, ...]
) -> np.ndarray:
    """Map flat indices in `Transpose(src, perm)` back to exact flat indices in `src`."""
    out_shape = tuple(src_shape[p] for p in perm)
    coords_out = np.unravel_index(flat_idx.astype(np.int64), out_shape)
    coords_in: List[Optional[np.ndarray]] = [None] * len(perm)
    for d, p in enumerate(perm):
        coords_in[p] = coords_out[d]
    return np.ravel_multi_index(coords_in, src_shape).astype(np.int32)  # type: ignore[arg-type]


def _pass_sparse_gather_and_remap(g: _OptGraph) -> bool:
    changed = False
    added_nodes: List[onnx.NodeProto] = []
    replacements: Dict[str, str] = {}

    for _, gn in enumerate(g.nodes):
        if gn.op_type != "Gather" or int(_get_attr(gn, "axis", 0)) != 0:
            continue
        data_name = gn.input[0]
        idx_name = gn.input[1]
        out_name = gn.output[0]
        if out_name in g.output_names:
            continue
        gidx_arr = g.inits.get(idx_name)
        if gidx_arr is None:
            continue
        data_sh = g.shapes.get(data_name)
        if not _is_static_shape(data_sh) or len(data_sh) != 1:  # type: ignore[arg-type]
            continue
        assert data_sh is not None
        total_len = data_sh[0]
        gidx_flat = gidx_arr.reshape(-1).astype(np.int64)
        gidx_flat = np.where(gidx_flat < 0, gidx_flat + total_len, gidx_flat)
        out_shape = gidx_arr.shape

        # Case A: Gather(Concat([T0, T1, ...], axis=0), gidx, axis=0)
        if data_name in g.prod and g.prod[data_name][1].op_type == "Concat":
            _, cn = g.prod[data_name]
            if int(_get_attr(cn, "axis", 0)) == 0:
                src_names = list(cn.input)
                src_lens: List[int] = []
                ok_lens = True
                for s in src_names:
                    ssh = g.shapes.get(s)
                    if not _is_static_shape(ssh) or len(ssh) != 1:  # type: ignore[arg-type]
                        ok_lens = False
                        break
                    src_lens.append(ssh[0])  # type: ignore[index]
                if ok_lens:
                    # Check if decomposition is beneficial:
                    # (1) pool is much larger than gathered elements (avoids large Concat copy), OR
                    # (2) any source is a flattened Transpose whose indices can be remapped
                    has_trans_src = any(_unwrap_flat_transpose(g, s) is not None for s in src_names)
                    is_sparse = total_len > 2 * gidx_flat.size
                    if is_sparse or has_trans_src:
                        # Partition gidx across sources
                        offs = [0]
                        for l in src_lens:
                            offs.append(offs[-1] + l)
                        active_parts: List[Tuple[int, np.ndarray, np.ndarray]] = []
                        for k, (s_name, l) in enumerate(zip(src_names, src_lens)):
                            lo, hi = offs[k], offs[k + 1]
                            mask = (gidx_flat >= lo) & (gidx_flat < hi)
                            if np.any(mask):
                                pos = np.flatnonzero(mask)
                                loc = (gidx_flat[pos] - lo).astype(np.int32)
                                active_parts.append((k, pos, loc))

                        # Only rewrite if it avoids copying large unreferenced data or removes a Transpose
                        if len(active_parts) == 1:
                            k, pos, loc = active_parts[0]
                            s_name = src_names[k]
                            if s_name in g.inits:
                                c_out = g.inits[s_name][loc].reshape(out_shape)
                                replacements[out_name] = g.add_const("gconst", c_out)
                                changed = True
                                continue
                            unw = _unwrap_flat_transpose(g, s_name)
                            if unw is not None:
                                t_src, t_sh, t_perm = unw
                                loc_remapped = _remap_flat_idx_through_transpose(loc, t_sh, t_perm)
                                flat_src = g.uid("gflat")
                                added_nodes.append(helper.make_node("Reshape", [t_src, g.const_i64([_prod(t_sh)])], [flat_src]))
                                new_g = g.uid("gremap")
                                added_nodes.append(
                                    helper.make_node(
                                        "Gather",
                                        [flat_src, g.add_const("gidx_r", loc_remapped.reshape(out_shape))],
                                        [new_g],
                                        axis=0,
                                    )
                                )
                                replacements[out_name] = new_g
                                changed = True
                                continue
                            else:
                                new_g = g.uid("g1")
                                added_nodes.append(
                                    helper.make_node(
                                        "Gather",
                                        [s_name, g.add_const("gidx_1", loc.reshape(out_shape))],
                                        [new_g],
                                        axis=0,
                                    )
                                )
                                replacements[out_name] = new_g
                                changed = True
                                continue
                        elif len(active_parts) >= 2 and (is_sparse or has_trans_src):
                            # Gather only the unique referenced elements from each source,
                            # concat those tiny subsets, then (if non-sequential) Gather with tiny remap idx
                            sub_tensors: List[str] = []
                            final_idx = np.empty(gidx_flat.size, dtype=np.int32)
                            cur_base = 0
                            for k, pos, loc in active_parts:
                                s_name = src_names[k]
                                uniq_loc, inv = np.unique(loc, return_inverse=True)
                                if s_name in g.inits:
                                    sub_arr = g.inits[s_name][uniq_loc]
                                    sub_t = g.add_const("gsubc", sub_arr)
                                else:
                                    unw = _unwrap_flat_transpose(g, s_name)
                                    if unw is not None:
                                        t_src, t_sh, t_perm = unw
                                        remapped = _remap_flat_idx_through_transpose(uniq_loc, t_sh, t_perm)
                                        flat_src = g.uid("gflat")
                                        added_nodes.append(
                                            helper.make_node("Reshape", [t_src, g.const_i64([_prod(t_sh)])], [flat_src])
                                        )
                                        sub_t = g.uid("gsub")
                                        added_nodes.append(
                                            helper.make_node(
                                                "Gather",
                                                [flat_src, g.add_const("gidx_sr", remapped.astype(np.int32))],
                                                [sub_t],
                                                axis=0,
                                            )
                                        )
                                    else:
                                        sub_t = g.uid("gsub")
                                        added_nodes.append(
                                            helper.make_node(
                                                "Gather",
                                                [s_name, g.add_const("gidx_s", uniq_loc.astype(np.int32))],
                                                [sub_t],
                                                axis=0,
                                            )
                                        )
                                sub_tensors.append(sub_t)
                                final_idx[pos] = (cur_base + inv).astype(np.int32)
                                cur_base += len(uniq_loc)

                            cat_sub = g.uid("gcat")
                            added_nodes.append(helper.make_node("Concat", sub_tensors, [cat_sub], axis=0))
                            if cur_base == gidx_flat.size and np.array_equal(
                                final_idx, np.arange(gidx_flat.size, dtype=np.int32)
                            ):
                                if out_shape == (gidx_flat.size,):
                                    replacements[out_name] = cat_sub
                                else:
                                    rsh = g.uid("grsh")
                                    added_nodes.append(helper.make_node("Reshape", [cat_sub, g.const_i64(out_shape)], [rsh]))
                                    replacements[out_name] = rsh
                            else:
                                fin = g.uid("gfin")
                                added_nodes.append(
                                    helper.make_node(
                                        "Gather",
                                        [cat_sub, g.add_const("gidx_f", final_idx.reshape(out_shape))],
                                        [fin],
                                        axis=0,
                                    )
                                )
                                replacements[out_name] = fin
                            changed = True
                            continue

        # Case B: Direct Gather(Reshape(Transpose(src, perm), [N]), gidx, axis=0)
        unw = _unwrap_flat_transpose(g, data_name)
        if unw is not None:
            t_src, t_sh, t_perm = unw
            loc_remapped = _remap_flat_idx_through_transpose(gidx_flat, t_sh, t_perm)
            flat_src = g.uid("gflat")
            added_nodes.append(helper.make_node("Reshape", [t_src, g.const_i64([_prod(t_sh)])], [flat_src]))
            new_g = g.uid("gdir")
            added_nodes.append(
                helper.make_node(
                    "Gather",
                    [flat_src, g.add_const("gidx_d", loc_remapped.reshape(out_shape))],
                    [new_g],
                    axis=0,
                )
            )
            replacements[out_name] = new_g
            changed = True

    if changed:
        g.nodes.extend(added_nodes)
        for old_n, new_n in replacements.items():
            g.replace_all_uses(old_n, new_n)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
    return changed


# Pass 3: Demand-Driven Generalized NCHW Layout Propagation & Transpose Cancel

def _try_lift_1d_batch_slice(g: _OptGraph) -> bool:
    """Rewrite `Reshape(X[N,H,W,C], [N*H*W*C]) -> Slice[b0*S : b1*S]` into `Slice(X, axis=0) -> Reshape`
    so Pass 3 can keep the tensor in NCHW."""
    changed = False
    added: List[onnx.NodeProto] = []
    repl: Dict[str, str] = {}

    for n in g.nodes:
        if n.op_type != "Slice" or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        src = n.input[0]
        if src not in g.prod or g.prod[src][1].op_type != "Reshape":
            continue
        rn = g.prod[src][1]
        x4 = rn.input[0]
        x4_sh = g.shapes.get(x4)
        src_sh = g.shapes.get(src)
        if not (_is_static_shape(x4_sh) and _is_static_shape(src_sh)):
            continue
        assert x4_sh is not None and src_sh is not None
        if len(src_sh) != 1 or len(x4_sh) < 3:
            continue
        starts = g.inits.get(n.input[1])
        ends = g.inits.get(n.input[2])
        if starts is None or ends is None or len(starts) != 1:
            continue
        steps = g.inits.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else np.array([1], dtype=np.int64)
        if steps is None or int(steps[0]) != 1:
            continue
        s0, e0 = int(starts[0]), int(ends[0])
        if s0 < 0:
            s0 += src_sh[0]
        if e0 < 0:
            e0 += src_sh[0]
        s0 = max(0, min(src_sh[0], s0))
        e0 = max(0, min(src_sh[0], e0))
        stride0 = _prod(x4_sh[1:])
        if stride0 > 0 and s0 % stride0 == 0 and e0 % stride0 == 0 and (e0 - s0) < src_sh[0]:
            b0, b1 = s0 // stride0, e0 // stride0
            sl_nd = g.uid("bsl")
            added.append(
                helper.make_node(
                    "Slice",
                    [x4, g.const_i64([b0]), g.const_i64([b1]), g.const_i64([0])],
                    [sl_nd],
                )
            )
            rsh = g.uid("brsh")
            added.append(helper.make_node("Reshape", [sl_nd, g.const_i64([e0 - s0])], [rsh]))
            repl[n.output[0]] = rsh
            changed = True

    if changed:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
    return changed


def _pass_nchw_propagation(g: _OptGraph) -> bool:
    """Generalized `(N, *spatial, C) <-> (N, C, *spatial)` layout propagation and Transpose cancellation.

    Three phases:
      1. Forward availability: find tensors that have or can cheaply construct an NCHW twin.
      2. Backward demand: walk backward from `Transpose(nhc -> nc)` sinks so NHWC-only branches
         are not duplicated.
      3. Materialize NCHW twins for demanded nodes and rewire `Transpose(nhc -> nc)` sinks.
    """
    if _try_lift_1d_batch_slice(g):
        return True

    # Phase 1: Identify tensors that can have an NCHW `(N, C, *sp)` twin,
    # storing their recipe (how to compute the NCHW twin from inputs' NCHW twins).
    # `recipe[t]` = tuple describing how to materialize `t_nc` of shape `(N, C, *sp)`
    recipe: Dict[str, Tuple[Any, ...]] = {}
    # Also track 1D flattened versions of NCHW tensors: `flat_recipe[t1d] = (orig_nhc_shape, recipe)`
    flat_shape_map: Dict[str, Tuple[int, ...]] = {}
    flat_recipe: Dict[str, Tuple[Any, ...]] = {}

    # Seed from Transpose(nc -> nhc)
    for idx, n in enumerate(g.nodes):
        if n.op_type == "Transpose" and len(n.output) == 1:
            in_sh = g.shapes.get(n.input[0])
            perm = tuple(int(v) for v in _get_attr(n, "perm", []))
            if _is_static_shape(in_sh) and len(in_sh) >= 3:  # type: ignore[arg-type]
                assert in_sh is not None
                if perm == _nc_to_nhc_perm(len(in_sh)):
                    recipe[n.output[0]] = ("direct", n.input[0])

    # Propagate forward in topological order
    for idx, n in enumerate(g.nodes):
        if len(n.output) != 1:
            continue
        out = n.output[0]
        if out in recipe:
            continue
        op = n.op_type
        out_sh = g.shapes.get(out)
        if not _is_static_shape(out_sh):
            continue
        assert out_sh is not None

        # --- N-D `(N, *sp, C)` (rank >= 3) propagation ---
        if len(out_sh) >= 3:
            if op in _UNARY_LAYOUT_INVARIANT:
                x = n.input[0]
                if x in recipe:
                    recipe[out] = ("unary", idx)
            elif op == "Gather" and int(_get_attr(n, "axis", 0)) == 0:
                # 1D LUT Gather(lut[65536], idx_nhc)
                lut_sh = g.shapes.get(n.input[0])
                if lut_sh is not None and len(lut_sh) == 1 and n.input[1] in recipe:
                    recipe[out] = ("gather_lut", idx)
            elif op in _BINARY_ELEMENTWISE:
                a, b = n.input[0], n.input[1]
                a_sh, b_sh = g.shapes.get(a), g.shapes.get(b)
                if _is_static_shape(a_sh) and _is_static_shape(b_sh):
                    assert a_sh is not None and b_sh is not None
                    a_ok = a in recipe or a in g.inits
                    b_ok = b in recipe or b in g.inits
                    if (a in recipe or b in recipe) and a_ok and b_ok:
                        if _can_map_bin_operand(g, a, a_sh, out_sh, recipe) and _can_map_bin_operand(
                            g, b, b_sh, out_sh, recipe
                        ):
                            recipe[out] = ("binary", idx)
            elif op == "Concat":
                # Allow lifting Concat if at least 1 input has an NCHW twin and all inputs have same rank
                in_shs = [g.shapes.get(x) for x in n.input]
                if all(_is_static_shape(s) and len(s) == len(out_sh) for s in in_shs):  # type: ignore[arg-type]
                    has_nc = any(x in recipe for x in n.input)
                    if has_nc:
                        recipe[out] = ("concat", idx)
            elif op == "Pad":
                x = n.input[0]
                pads = g.inits.get(n.input[1])
                if pads is not None and len(pads) == 2 * len(out_sh):
                    # Always lift Pad if input has NCHW twin, OR even if input is NHWC (saves padding wider tensor)
                    if x in recipe or (len(out_sh) == 4 and _prod(out_sh) > _prod(g.shapes.get(x, out_sh))):
                        recipe[out] = ("pad", idx)
            elif op == "Slice":
                x = n.input[0]
                if x in recipe:
                    starts = g.inits.get(n.input[1])
                    ends = g.inits.get(n.input[2])
                    axes = g.inits.get(n.input[3]) if len(n.input) >= 4 and n.input[3] else None
                    steps = g.inits.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else None
                    if (
                        starts is not None
                        and ends is not None
                        and (len(n.input) < 4 or not n.input[3] or axes is not None)
                        and (len(n.input) < 5 or not n.input[4] or steps is not None)
                    ):
                        # Avoid lifting strided (`step > 1`) W-axis Slice into NCHW when C >= 8:
                        # in NHWC, innermost C is copied in contiguous blocks; in NCHW, W becomes
                        # the innermost axis so step > 1 forces a slower scalar loop in ORT
                        bad_inner_stride = False
                        if steps is not None and out_sh[-1] >= 8:
                            rank = len(out_sh)
                            ax_list = axes.tolist() if axes is not None else list(range(len(starts)))
                            for a, st_v in zip(ax_list, steps.tolist()):
                                if int(st_v) > 1 and _nhc_to_nc_axis(int(a), rank) == rank - 1:
                                    bad_inner_stride = True
                                    break
                        if not bad_inner_stride:
                            recipe[out] = ("slice", idx)
            elif op == "Expand":
                x = n.input[0]
                x_sh = g.shapes.get(x)
                sh_arr = g.inits.get(n.input[1])
                if x in recipe and _is_static_shape(x_sh) and sh_arr is not None and len(x_sh) == len(out_sh):  # type: ignore[arg-type]
                    assert x_sh is not None
                    # Check that N and C expand compatibility holds (broadcasting on N, C, spatial preserved under perm)
                    recipe[out] = ("expand", idx)
            elif op == "Reshape":
                x = n.input[0]
                x_sh = g.shapes.get(x)
                if x in recipe and _is_static_shape(x_sh) and len(x_sh) >= 3:  # type: ignore[arg-type]
                    assert x_sh is not None
                    # Case 7a/7c/7d: same N and same C -> pure spatial reshape in NCHW (no transposes)
                    if x_sh[0] == out_sh[0] and x_sh[-1] == out_sh[-1]:
                        recipe[out] = ("reshape_spatial", idx)
                    # Case 7b: batch-spatial fold/unfold with same C (1 transpose instead of 2)
                    elif x_sh[-1] == out_sh[-1] and (x_sh[0] == 1 or out_sh[0] == 1):
                        recipe[out] = ("reshape_batch_h", idx)
                elif x in flat_recipe:
                    orig_nhc = flat_shape_map[x]
                    # Unflattening 1D pointwise FMA back to (N, *sp, C) with matching N and C
                    if out_sh[0] == orig_nhc[0] and out_sh[-1] == orig_nhc[-1]:
                        recipe[out] = ("unflatten_1d", idx, orig_nhc)

        # --- 1D Flattened Pointwise FMA propagation ---
        elif len(out_sh) == 1:
            if op == "Reshape":
                x = n.input[0]
                x_sh = g.shapes.get(x)
                if x in recipe and _is_static_shape(x_sh) and len(x_sh) == 4:  # type: ignore[arg-type]
                    assert x_sh is not None
                    flat_shape_map[out] = x_sh
                    flat_recipe[out] = ("flatten_from_nd", x)
            elif op in _UNARY_LAYOUT_INVARIANT:
                x = n.input[0]
                if x in flat_recipe:
                    flat_shape_map[out] = flat_shape_map[x]
                    flat_recipe[out] = ("flat_unary", idx)
            elif op == "Gather" and int(_get_attr(n, "axis", 0)) == 0:
                lut_sh = g.shapes.get(n.input[0])
                if lut_sh is not None and len(lut_sh) == 1 and n.input[1] in flat_recipe:
                    flat_shape_map[out] = flat_shape_map[n.input[1]]
                    flat_recipe[out] = ("flat_gather_lut", idx)
            elif op in _BINARY_ELEMENTWISE:
                a, b = n.input[0], n.input[1]
                ref_sh = flat_shape_map.get(a) or flat_shape_map.get(b)
                if ref_sh is not None:
                    a_ok = (a in flat_recipe and flat_shape_map[a] == ref_sh) or _is_1d_const_for_nhwc(g, a, ref_sh)
                    b_ok = (b in flat_recipe and flat_shape_map[b] == ref_sh) or _is_1d_const_for_nhwc(g, b, ref_sh)
                    if a_ok and b_ok:
                        flat_shape_map[out] = ref_sh
                        flat_recipe[out] = ("flat_binary", idx)

    # Phase 2: Find all Transpose(nhc -> nc) sinks that can be cancelled/simplified
    sinks: List[Tuple[int, onnx.NodeProto, str]] = []
    for idx, n in enumerate(g.nodes):
        if n.op_type == "Transpose" and len(n.output) == 1:
            src = n.input[0]
            in_sh = g.shapes.get(src)
            perm = tuple(int(v) for v in _get_attr(n, "perm", []))
            if _is_static_shape(in_sh) and len(in_sh) >= 3 and src in recipe:  # type: ignore[arg-type]
                assert in_sh is not None
                if perm == _nhc_to_nc_perm(len(in_sh)):
                    sinks.append((idx, n, src))

    if not sinks:
        return False

    # Phase 3: Materialize NCHW twins only for tensors reachable backward from `sinks`
    memo_nd: Dict[str, str] = {}
    memo_1d: Dict[str, str] = {}
    added: List[onnx.NodeProto] = []

    def get_nd(t: str) -> str:
        if t in memo_nd:
            return memo_nd[t]
        t_sh = g.shapes[t]
        rank = len(t_sh)
        if t not in recipe:
            # Convert NHWC tensor or constant to NCHW
            if t in g.inits:
                arr = g.inits[t]
                if arr.ndim == rank:
                    res = g.add_const("nc_c", np.transpose(arr, _nhc_to_nc_perm(rank)))
                    memo_nd[t] = res
                    return res
            # Check if t is Expand(scalar, t_sh) -> emit Expand(scalar, nc_sh) directly
            if t in g.prod and g.prod[t][1].op_type == "Expand":
                en = g.prod[t][1]
                sc_sh = g.shapes.get(en.input[0])
                if sc_sh is not None and _prod(sc_sh) == 1:
                    nc_sh = _nhc_to_nc_shape(t_sh)
                    res = g.uid("nc_exp")
                    added.append(helper.make_node("Expand", [en.input[0], g.const_i64(nc_sh)], [res]))
                    memo_nd[t] = res
                    return res
            res = g.uid("to_nc")
            added.append(helper.make_node("Transpose", [t], [res], perm=list(_nhc_to_nc_perm(rank))))
            memo_nd[t] = res
            return res

        rec = recipe[t]
        kind = rec[0]
        if kind == "direct":
            res = rec[1]
        elif kind == "unary":
            orig = g.nodes[rec[1]]
            x_nc = get_nd(orig.input[0])
            res = g.uid(f"nc_{orig.op_type.lower()}")
            ins = [x_nc] + list(orig.input[1:])
            node_copy = helper.make_node(orig.op_type, ins, [res])
            node_copy.attribute.extend(orig.attribute)
            added.append(node_copy)
        elif kind == "gather_lut":
            orig = g.nodes[rec[1]]
            idx_nc = get_nd(orig.input[1])
            res = g.uid("nc_glut")
            added.append(helper.make_node("Gather", [orig.input[0], idx_nc], [res], axis=0))
        elif kind == "binary":
            orig = g.nodes[rec[1]]
            a_nc = _materialize_bin_operand(g, orig.input[0], t_sh, recipe, get_nd)
            b_nc = _materialize_bin_operand(g, orig.input[1], t_sh, recipe, get_nd)
            res = g.uid(f"nc_{orig.op_type.lower()}")
            added.append(helper.make_node(orig.op_type, [a_nc, b_nc], [res]))
        elif kind == "concat":
            orig = g.nodes[rec[1]]
            ax_nc = _nhc_to_nc_axis(int(_get_attr(orig, "axis", 0)), rank)
            ins_nc = [get_nd(x) for x in orig.input]
            res = g.uid("nc_cat")
            added.append(helper.make_node("Concat", ins_nc, [res], axis=ax_nc))
        elif kind == "pad":
            orig = g.nodes[rec[1]]
            x_nc = get_nd(orig.input[0])
            pads = g.inits[orig.input[1]].tolist()
            perm = _nhc_to_nc_perm(rank)
            pads_nc = [int(pads[p]) for p in perm] + [int(pads[p + rank]) for p in perm]
            ins = [x_nc, g.const_i64(pads_nc)]
            if len(orig.input) >= 3 and orig.input[2]:
                ins.append(orig.input[2])
            res = g.uid("nc_pad")
            node_copy = helper.make_node("Pad", ins, [res])
            node_copy.attribute.extend(orig.attribute)
            added.append(node_copy)
        elif kind == "slice":
            orig = g.nodes[rec[1]]
            x_nc = get_nd(orig.input[0])
            starts = orig.input[1]
            ends = orig.input[2]
            if len(orig.input) >= 4 and orig.input[3]:
                axes_arr = g.inits[orig.input[3]].tolist()
            else:
                axes_arr = list(range(len(g.inits[starts])))
            axes_nc = [_nhc_to_nc_axis(int(a), rank) for a in axes_arr]
            ins = [x_nc, starts, ends, g.const_i64(axes_nc)]
            if len(orig.input) >= 5 and orig.input[4]:
                ins.append(orig.input[4])
            res = g.uid("nc_slc")
            added.append(helper.make_node("Slice", ins, [res]))
        elif kind == "expand":
            orig = g.nodes[rec[1]]
            x_nc = get_nd(orig.input[0])
            nc_sh = _nhc_to_nc_shape(t_sh)
            res = g.uid("nc_exp")
            added.append(helper.make_node("Expand", [x_nc, g.const_i64(nc_sh)], [res]))
        elif kind == "reshape_spatial":
            orig = g.nodes[rec[1]]
            x_nc = get_nd(orig.input[0])
            nc_sh = _nhc_to_nc_shape(t_sh)
            res = g.uid("nc_rsh")
            added.append(helper.make_node("Reshape", [x_nc, g.const_i64(nc_sh)], [res]))
        elif kind == "reshape_batch_h":
            orig = g.nodes[rec[1]]
            x_sh = g.shapes[orig.input[0]]
            x_nc = get_nd(orig.input[0])
            C = x_sh[-1]
            if x_sh[0] == 1:
                # (1, C, *sp1) -> Reshape(C, N', *sp2) -> Transpose(1, 0, 2, ...) -> (N', C, *sp2)
                mid_sh = (C, t_sh[0]) + t_sh[1:-1]
                r1 = g.uid("nc_bh1")
                added.append(helper.make_node("Reshape", [x_nc, g.const_i64(mid_sh)], [r1]))
                p_swap = [1, 0] + list(range(2, len(mid_sh)))
                res = g.uid("nc_bh2")
                added.append(helper.make_node("Transpose", [r1], [res], perm=p_swap))
            else:
                # (N, C, *sp1) -> Transpose(1, 0, 2, ...) -> (C, N, *sp1) -> Reshape(1, C, *sp2)
                p_swap = [1, 0] + list(range(2, len(x_sh)))
                t1 = g.uid("nc_bh1")
                added.append(helper.make_node("Transpose", [x_nc], [t1], perm=p_swap))
                nc_sh = _nhc_to_nc_shape(t_sh)
                res = g.uid("nc_bh2")
                added.append(helper.make_node("Reshape", [t1, g.const_i64(nc_sh)], [res]))
        elif kind == "unflatten_1d":
            orig = g.nodes[rec[1]]
            orig_nhc = rec[2]
            x_nc4 = get_1d_as_nc4(orig.input[0])
            nc_sh = _nhc_to_nc_shape(t_sh)
            if nc_sh == _nhc_to_nc_shape(orig_nhc):
                res = x_nc4
            else:
                res = g.uid("nc_unf")
                added.append(helper.make_node("Reshape", [x_nc4, g.const_i64(nc_sh)], [res]))
        else:
            raise ValueError(f"Unknown recipe kind: {kind}")

        memo_nd[t] = res
        return res

    def get_1d_as_nc4(t1d: str) -> str:
        if t1d in memo_1d:
            return memo_1d[t1d]
        rec = flat_recipe[t1d]
        kind = rec[0]
        if kind == "flatten_from_nd":
            res = get_nd(rec[1])
        elif kind == "flat_unary":
            orig = g.nodes[rec[1]]
            x_nc = get_1d_as_nc4(orig.input[0])
            res = g.uid(f"nc1_{orig.op_type.lower()}")
            ins = [x_nc] + list(orig.input[1:])
            node_copy = helper.make_node(orig.op_type, ins, [res])
            node_copy.attribute.extend(orig.attribute)
            added.append(node_copy)
        elif kind == "flat_gather_lut":
            orig = g.nodes[rec[1]]
            idx_nc = get_1d_as_nc4(orig.input[1])
            res = g.uid("nc1_glut")
            added.append(helper.make_node("Gather", [orig.input[0], idx_nc], [res], axis=0))
        elif kind == "flat_binary":
            orig = g.nodes[rec[1]]
            ref_nhwc = flat_shape_map[t1d]
            a_nc = _materialize_1d_operand_nc4(g, orig.input[0], ref_nhwc, flat_recipe, get_1d_as_nc4)
            b_nc = _materialize_1d_operand_nc4(g, orig.input[1], ref_nhwc, flat_recipe, get_1d_as_nc4)
            res = g.uid(f"nc1_{orig.op_type.lower()}")
            added.append(helper.make_node(orig.op_type, [a_nc, b_nc], [res]))
        else:
            raise ValueError(f"Unknown 1D recipe kind: {kind}")
        memo_1d[t1d] = res
        return res

    # Wire every cancellable Transpose(nhc -> nc) sink directly to its NCHW twin
    repl: Dict[str, str] = {}
    for _, sn, src in sinks:
        nc_val = get_nd(src)
        repl[sn.output[0]] = nc_val

    g.nodes.extend(added)
    for o, nw in repl.items():
        g.replace_all_uses(o, nw)
    g.prune_dead_and_dedup_inits()
    g.topological_sort()
    g.refresh()
    return True


def _can_map_bin_operand(
    g: _OptGraph,
    name: str,
    sh: Tuple[int, ...],
    out_sh: Tuple[int, ...],
    recipe: Dict[str, Tuple[Any, ...]],
) -> bool:
    if name in recipe:
        return len(sh) == len(out_sh)
    if name in g.inits:
        if _prod(sh) == 1:
            return True
        if len(sh) == 1 and sh[0] == out_sh[-1]:
            return True
        if len(sh) == len(out_sh):
            return True
    return False


def _materialize_bin_operand(
    g: _OptGraph,
    name: str,
    out_sh: Tuple[int, ...],
    recipe: Dict[str, Tuple[Any, ...]],
    get_nd: Any,
) -> str:
    if name in recipe:
        return get_nd(name)
    arr = g.inits[name]
    rank = len(out_sh)
    if arr.size == 1:
        return name
    if arr.ndim == 1 and arr.shape[0] == out_sh[-1]:
        new_sh = (1, arr.shape[0]) + (1,) * (rank - 2)
        return g.add_const("nc_bc", arr.reshape(new_sh))
    if arr.ndim == rank:
        return g.add_const("nc_bt", np.transpose(arr, _nhc_to_nc_perm(rank)))
    raise ValueError(f"Unexpected binary operand shape {arr.shape} for {out_sh}")


def _is_1d_const_for_nhwc(g: _OptGraph, name: str, nhwc_sh: Tuple[int, int, int, int]) -> bool:
    N, H, W, C = nhwc_sh
    if name in g.inits:
        arr = g.inits[name]
        if arr.size == 1:
            return True
        if arr.size == N * H * W * C:
            return True
    # Also recognize Reshape(Expand(pat[1, C], [N*H*W, C]), [N*H*W*C]) or Expand(scalar, [N*H*W*C])
    if name in g.prod:
        _, pn = g.prod[name]
        if pn.op_type == "Expand" and pn.input[0] in g.inits and g.inits[pn.input[0]].size == 1:
            return True
        if pn.op_type == "Reshape" and pn.input[0] in g.prod:
            _, en = g.prod[pn.input[0]]
            if en.op_type == "Expand" and en.input[0] in g.inits:
                pat = g.inits[en.input[0]]
                if pat.size == 1 or (pat.shape == (1, C) and g.shapes.get(pn.input[0]) == (N * H * W, C)):
                    return True
    return False


def _materialize_1d_operand_nc4(
    g: _OptGraph,
    name: str,
    nhwc_sh: Tuple[int, int, int, int],
    flat_recipe: Dict[str, Tuple[Any, ...]],
    get_1d_as_nc4: Any,
) -> str:
    if name in flat_recipe:
        return get_1d_as_nc4(name)
    N, H, W, C = nhwc_sh
    if name in g.inits:
        arr = g.inits[name]
        if arr.size == 1:
            return name
        arr4 = arr.reshape(N, H, W, C)
        # Check if per-channel broadcastable (1, C, 1, 1) to save memory
        arr_nc = np.transpose(arr4, (0, 3, 1, 2))
        if np.all(arr_nc == arr_nc[:1, :, :1, :1]):
            return g.add_const("nc1_c", arr_nc[:1, :, :1, :1].copy())
        return g.add_const("nc1_t", np.ascontiguousarray(arr_nc))
    _, pn = g.prod[name]
    if pn.op_type == "Expand":
        return pn.input[0]
    _, en = g.prod[pn.input[0]]
    pat = g.inits[en.input[0]]
    if pat.size == 1:
        return en.input[0]
    return g.add_const("nc1_pat", pat.reshape(1, C, 1, 1))


# Pass 4: Provable Exact-Uint8 Analysis & `Cast(f32 -> u8)` Push-Up

def _analyze_exact_int_ranges(g: _OptGraph) -> Tuple[Set[str], Set[str]]:
    """Return `(exact_u8, exact_u16)` sets of `float32` tensors proven to hold exact integers
    in `[0..255]` and `[0..65535]` respectively."""
    exact_u8: Set[str] = set()
    exact_u16: Set[str] = set()

    # Seed from initializers
    for name, arr in g.inits.items():
        if arr.dtype == np.float32 and arr.size > 0:
            if np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr)):
                mn, mx = float(np.min(arr)), float(np.max(arr))
                if mn >= 0.0 and mx <= 255.0:
                    exact_u8.add(name)
                    exact_u16.add(name)
                elif mn >= 0.0 and mx <= 65535.0:
                    exact_u16.add(name)

    for n in g.nodes:
        if len(n.output) != 1:
            continue
        out = n.output[0]
        if g.dtypes.get(out) != TensorProto.FLOAT:
            continue
        op = n.op_type
        if op == "Cast":
            src_dt = g.dtypes.get(n.input[0])
            if src_dt == TensorProto.UINT8:
                exact_u8.add(out)
                exact_u16.add(out)
            elif src_dt == TensorProto.UINT16:
                exact_u16.add(out)
        elif op == "Clip":
            x = n.input[0]
            mn_arr = g.inits.get(n.input[1]) if len(n.input) >= 2 and n.input[1] else None
            mx_arr = g.inits.get(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
            if mn_arr is not None and mx_arr is not None:
                mn_v, mx_v = float(mn_arr.flat[0]), float(mx_arr.flat[0])
                p_op = g.prod[x][1].op_type if x in g.prod else ""
                if p_op in ("Round", "Floor", "Ceil") or x in exact_u16:
                    if mn_v >= 0.0 and mx_v <= 255.0 and mn_v == int(mn_v) and mx_v == int(mx_v):
                        exact_u8.add(out)
                        exact_u16.add(out)
                    elif mn_v >= 0.0 and mx_v <= 65535.0 and mn_v == int(mn_v) and mx_v == int(mx_v):
                        exact_u16.add(out)
        elif op == "Mul":
            # Pack mode 0: x_u8 * 256.0 -> exact integer in [0..65280] subset of u16
            a, b = n.input[0], n.input[1]
            if a in exact_u8 and b in g.inits and g.inits[b].size == 1 and float(g.inits[b].flat[0]) == 256.0:
                exact_u16.add(out)
            elif b in exact_u8 and a in g.inits and g.inits[a].size == 1 and float(g.inits[a].flat[0]) == 256.0:
                exact_u16.add(out)
        elif op in ("Transpose", "Reshape", "Slice", "Expand", "Tile", "MaxPool", "Identity"):
            if n.input[0] in exact_u8:
                exact_u8.add(out)
            if n.input[0] in exact_u16:
                exact_u16.add(out)
        elif op == "Resize" and _get_attr(n, "mode", "nearest") == "nearest":
            if n.input[0] in exact_u8:
                exact_u8.add(out)
            if n.input[0] in exact_u16:
                exact_u16.add(out)
        elif op == "Concat":
            if all(x in exact_u8 for x in n.input):
                exact_u8.add(out)
            if all(x in exact_u16 for x in n.input):
                exact_u16.add(out)
        elif op == "Pad" and _get_attr(n, "mode", "constant") == "constant":
            v_arr = g.inits.get(n.input[2]) if len(n.input) >= 3 and n.input[2] else None
            v = float(v_arr.flat[0]) if v_arr is not None else 0.0
            if v == int(v):
                if n.input[0] in exact_u8 and 0.0 <= v <= 255.0:
                    exact_u8.add(out)
                if n.input[0] in exact_u16 and 0.0 <= v <= 65535.0:
                    exact_u16.add(out)
        elif op == "Gather":
            if n.input[0] in exact_u8:
                exact_u8.add(out)
            if n.input[0] in exact_u16:
                exact_u16.add(out)

    return exact_u8, exact_u16


def _pass_cast_u8_pushup(g: _OptGraph) -> bool:
    """Push `Cast(FLOAT -> UINT8)` upstream of `Transpose`, `Concat`, `Pad`, `Expand`, `Reshape`
    (and `Slice` when input is already `Cast(u8->f32)`) so data-movement ops run at 1 byte/elem
    and `u8 -> f32 -> ... -> u8` round-trips cancel.

    Does not push before `MaxPool` because ORT CPU's float32 MaxPool SIMD kernel is faster
    than its uint8 kernel.
    """
    exact_u8, _ = _analyze_exact_int_ranges(g)
    changed = False
    added: List[onnx.NodeProto] = []
    repl: Dict[str, str] = {}

    def cast_to_u8(t: str) -> str:
        if g.dtypes.get(t) == TensorProto.UINT8:
            return t
        if t in g.inits:
            return g.add_const("u8c", g.inits[t].astype(np.uint8))
        if t in g.prod and g.prod[t][1].op_type == "Cast":
            inner = g.prod[t][1].input[0]
            if g.dtypes.get(inner) == TensorProto.UINT8:
                return inner
        out = g.uid("u8")
        added.append(helper.make_node("Cast", [t], [out], to=TensorProto.UINT8))
        return out

    # Precompute for each tensor X how many total elements are sliced from X into Cast(u8)
    # so pushing Cast(u8) above multiple Slices on the same X collapses via CSE into 1 Cast
    slice_u8_elems_by_src: Dict[str, int] = collections.defaultdict(int)
    slice_u8_cnt_by_src: Dict[str, int] = collections.defaultdict(int)
    for n in g.nodes:
        if n.op_type == "Cast" and int(_get_attr(n, "to", 0)) == TensorProto.UINT8 and len(n.output) == 1:
            s = n.input[0]
            if s in g.prod and g.prod[s][1].op_type == "Slice":
                sn = g.prod[s][1]
                osh = g.shapes.get(s)
                if _is_static_shape(osh):
                    slice_u8_elems_by_src[sn.input[0]] += _prod(osh)  # type: ignore[arg-type]
                    slice_u8_cnt_by_src[sn.input[0]] += 1

    # Also check if a tensor `t` originates (through <=2 Reshape/Slice/Pad/Concat) from uint8
    def _from_u8_input(t: str, depth: int = 0) -> bool:
        if depth > 3:
            return False
        if g.dtypes.get(t) == TensorProto.UINT8 or t in g.inits:
            return True
        if t not in g.prod:
            return False
        pn = g.prod[t][1]
        if pn.op_type == "Cast" and g.dtypes.get(pn.input[0]) == TensorProto.UINT8:
            return True
        if pn.op_type in ("Reshape", "Slice", "Pad", "Transpose", "Expand"):
            return _from_u8_input(pn.input[0], depth + 1)
        if pn.op_type == "Concat":
            return all(_from_u8_input(x, depth + 1) for x in pn.input)
        return False

    # Identify Cast(FLOAT -> UINT8) nodes whose producer is an eligible single-consumer (or all-u8-consumer) op
    for n in g.nodes:
        if n.op_type != "Cast" or int(_get_attr(n, "to", 0)) != TensorProto.UINT8:
            continue
        if len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        src = n.input[0]
        if src not in g.prod:
            continue
        _, pn = g.prod[src]
        pop = pn.op_type
        if src not in exact_u8:
            continue

        # Only push up if all consumers of `src` are `Cast(UINT8)` (avoids duplicating ops)
        consumers = g.cons.get(src, [])
        all_u8_cons = all(
            cn.op_type == "Cast" and int(_get_attr(cn, "to", 0)) == TensorProto.UINT8 for _, cn in consumers
        )
        if not all_u8_cons or src in g.output_names:
            continue

        if pop == "Transpose":
            u_in = cast_to_u8(pn.input[0])
            new_t = g.uid("u8_tr")
            tn = helper.make_node("Transpose", [u_in], [new_t])
            tn.attribute.extend(pn.attribute)
            added.append(tn)
            repl[n.output[0]] = new_t
            changed = True
        elif pop == "Reshape":
            u_in = cast_to_u8(pn.input[0])
            new_r = g.uid("u8_rsh")
            added.append(helper.make_node("Reshape", [u_in, pn.input[1]], [new_r]))
            repl[n.output[0]] = new_r
            changed = True
        elif pop == "Concat":
            if all(x in exact_u8 for x in pn.input):
                out_sh = g.shapes.get(src)
                n_in = len(pn.input)
                # Count inputs that are free, come from uint8, or share a common sliced parent
                n_good = sum(1 for x in pn.input if _from_u8_input(x))
                slice_parents = set()
                n_slices = 0
                for x in pn.input:
                    if x in g.prod and g.prod[x][1].op_type == "Slice":
                        n_slices += 1
                        slice_parents.add(g.prod[x][1].input[0])
                # Push if: small fan-in (<=4), OR inputs come from uint8 (cancels casts),
                # OR many slices share few parents (CSE collapses them into <=2 Casts),
                # OR large Concat (>=16K elems, where 4x uint8 bandwidth dominates).
                large_cat = _is_static_shape(out_sh) and _prod(out_sh) >= 16384  # type: ignore[arg-type]
                shared_slices = n_slices >= 2 and len(slice_parents) <= max(2, n_in // 3)
                if n_in <= 4 or n_good >= n_in - 1 or shared_slices or large_cat:
                    u_ins = [cast_to_u8(x) for x in pn.input]
                    new_c = g.uid("u8_cat")
                    cn = helper.make_node("Concat", u_ins, [new_c])
                    cn.attribute.extend(pn.attribute)
                    added.append(cn)
                    repl[n.output[0]] = new_c
                    changed = True
        elif pop == "Pad" and _get_attr(pn, "mode", "constant") == "constant":
            u_in = cast_to_u8(pn.input[0])
            v_arr = g.inits.get(pn.input[2]) if len(pn.input) >= 3 and pn.input[2] else None
            v_u8 = int(v_arr.flat[0]) if v_arr is not None else 0
            new_p = g.uid("u8_pad")
            added.append(
                helper.make_node(
                    "Pad",
                    [u_in, pn.input[1], g.const_scalar(v_u8, np.uint8)],
                    [new_p],
                    mode="constant",
                )
            )
            repl[n.output[0]] = new_p
            changed = True
        elif pop == "Expand":
            u_in = cast_to_u8(pn.input[0])
            new_e = g.uid("u8_exp")
            added.append(helper.make_node("Expand", [u_in, pn.input[1]], [new_e]))
            repl[n.output[0]] = new_e
            changed = True
        elif pop == "Slice":
            # Push before Slice if:
            #  (1) input comes from uint8 (cancels Cast(u8->f32)), OR
            #  (2) multiple Cast(u8)-feeding Slices share the same input (CSE collapses all Casts into 1), OR
            #  (3) Slice retains >= 50% of input elements (so casting before Slice makes Slice 4x smaller).
            pin0 = pn.input[0]
            in_sh = g.shapes.get(pin0)
            out_sh = g.shapes.get(src)
            in_from_u8 = _from_u8_input(pin0)
            shared_src_worth = (
                slice_u8_cnt_by_src[pin0] >= 2
                and _is_static_shape(in_sh)
                and (slice_u8_elems_by_src[pin0] * 4 >= _prod(in_sh) or slice_u8_cnt_by_src[pin0] >= 4)  # type: ignore[arg-type]
            )
            keeps_half = (
                _is_static_shape(in_sh) and _is_static_shape(out_sh) and _prod(out_sh) * 2 >= _prod(in_sh)  # type: ignore[arg-type]
            )
            if in_from_u8 or shared_src_worth or keeps_half:
                u_in = cast_to_u8(pin0)
                new_s = g.uid("u8_slc")
                added.append(helper.make_node("Slice", [u_in] + list(pn.input[1:]), [new_s]))
                repl[n.output[0]] = new_s
                changed = True

    if changed:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
    return changed


# Pass 5: ORT CPU Bit-Exact Kernel Hot-Spot Rewrites

def _pass_ort_kernel_hotspots(g: _OptGraph) -> bool:
    """Apply bit-exact ORT CPU graph rewrites:
      5A. Trailing-1 dim squeeze for scalar-broadcast binary ops.
      5B. Exact uint16 byte-split (`Div(i32, 256)` -> float32 `Mul(1/256) + Floor`).
      5C. `Tile([M, 1], [1, K]) -> Reshape([M*K]) -> BinOp` -> 2D broadcast.
      5D. `Expand(const_pat[1, P], [M, P]) -> Reshape([M*P]) -> BinOp` -> 2D broadcast.
    """
    changed = False

    # Pass 5B: uint16 byte-split (run before 5A so the new Mul/Floor also benefit).
    _, exact_u16 = _analyze_exact_int_ranges(g)
    added: List[onnx.NodeProto] = []
    repl: Dict[str, str] = {}
    for n in g.nodes:
        # Match: x_f32 (exact_u16) -> Cast(INT32) -> Div(256) -> Mul(256) -> Sub -> Cast(UINT8)
        if n.op_type != "Cast" or int(_get_attr(n, "to", 0)) != TensorProto.INT32:
            continue
        x_f32 = n.input[0]
        if x_f32 not in exact_u16:
            continue
        x_i32 = n.output[0]
        cons_i32 = [cn for _, cn in g.cons.get(x_i32, [])]
        if len(cons_i32) != 2:
            continue
        div_n = next((c for c in cons_i32 if c.op_type == "Div" and c.input[0] == x_i32), None)
        sub_n = next((c for c in cons_i32 if c.op_type == "Sub" and c.input[0] == x_i32), None)
        if div_n is None or sub_n is None:
            continue
        c256 = g.inits.get(div_n.input[1])
        if c256 is None or c256.size != 1 or int(c256.flat[0]) != 256:
            continue
        hi_i32 = div_n.output[0]
        cons_hi = [cn for _, cn in g.cons.get(hi_i32, [])]
        if len(cons_hi) != 2:
            continue
        mul_n = next((c for c in cons_hi if c.op_type == "Mul" and c.input[0] == hi_i32), None)
        hi_cast = next(
            (c for c in cons_hi if c.op_type == "Cast" and int(_get_attr(c, "to", 0)) == TensorProto.UINT8), None
        )
        if mul_n is None or hi_cast is None:
            continue
        c256_m = g.inits.get(mul_n.input[1])
        if c256_m is None or c256_m.size != 1 or int(c256_m.flat[0]) != 256:
            continue
        if sub_n.input[1] != mul_n.output[0]:
            continue
        cons_lo = [cn for _, cn in g.cons.get(sub_n.output[0], [])]
        if len(cons_lo) != 1 or cons_lo[0].op_type != "Cast" or int(_get_attr(cons_lo[0], "to", 0)) != TensorProto.UINT8:
            continue
        lo_cast = cons_lo[0]
        if hi_cast.output[0] in g.output_names or lo_cast.output[0] in g.output_names:
            continue

        # Exact float32 byte-split (verified for all integers x in [0..65535])
        x_sh = g.shapes.get(x_f32)
        use_1d = _is_static_shape(x_sh) and len(x_sh) >= 2 and x_sh[-1] == 1  # type: ignore[arg-type]
        if use_1d:
            assert x_sh is not None
            xin = g.uid("u16_flat")
            added.append(helper.make_node("Reshape", [x_f32, g.const_i64([_prod(x_sh)])], [xin]))
        else:
            xin = x_f32
        xs = g.uid("u16_sc")
        hf = g.uid("u16_hf")
        hs = g.uid("u16_hs")
        lf = g.uid("u16_lf")
        hu = g.uid("u16_hu")
        lu = g.uid("u16_lu")
        added.append(helper.make_node("Mul", [xin, g.const_scalar(1.0 / 256.0, np.float32)], [xs]))
        added.append(helper.make_node("Floor", [xs], [hf]))
        added.append(helper.make_node("Mul", [hf, g.const_scalar(256.0, np.float32)], [hs]))
        added.append(helper.make_node("Sub", [xin, hs], [lf]))
        added.append(helper.make_node("Cast", [hf], [hu], to=TensorProto.UINT8))
        added.append(helper.make_node("Cast", [lf], [lu], to=TensorProto.UINT8))
        if use_1d:
            assert x_sh is not None
            hu_nd = g.uid("u16_hu4")
            lu_nd = g.uid("u16_lu4")
            added.append(helper.make_node("Reshape", [hu, g.const_i64(x_sh)], [hu_nd]))
            added.append(helper.make_node("Reshape", [lu, g.const_i64(x_sh)], [lu_nd]))
            repl[hi_cast.output[0]] = hu_nd
            repl[lo_cast.output[0]] = lu_nd
        else:
            repl[hi_cast.output[0]] = hu
            repl[lo_cast.output[0]] = lu
        changed = True

    if changed:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()

    # --- Pass 5A: Trailing-1 dim squeeze for scalar-broadcast binary ops ---
    added = []
    repl = {}
    c5a = False
    for n in g.nodes:
        if n.op_type not in _BINARY_ELEMENTWISE or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        a, b = n.input[0], n.input[1]
        a_sh, b_sh = g.shapes.get(a), g.shapes.get(b)
        if not (_is_static_shape(a_sh) and _is_static_shape(b_sh)):
            continue
        assert a_sh is not None and b_sh is not None
        a_sz, b_sz = _prod(a_sh), _prod(b_sh)
        if a_sz > 1 and len(a_sh) >= 2 and a_sh[-1] == 1 and b_sz == 1:
            a1 = g.uid("t1_in")
            y1 = g.uid("t1_op")
            yo = g.uid("t1_out")
            added.append(helper.make_node("Reshape", [a, g.const_i64([a_sz])], [a1]))
            added.append(helper.make_node(n.op_type, [a1, b], [y1]))
            added.append(helper.make_node("Reshape", [y1, g.const_i64(a_sh)], [yo]))
            repl[n.output[0]] = yo
            c5a = True
        elif b_sz > 1 and len(b_sh) >= 2 and b_sh[-1] == 1 and a_sz == 1:
            b1 = g.uid("t1_in")
            y1 = g.uid("t1_op")
            yo = g.uid("t1_out")
            added.append(helper.make_node("Reshape", [b, g.const_i64([b_sz])], [b1]))
            added.append(helper.make_node(n.op_type, [a, b1], [y1]))
            added.append(helper.make_node("Reshape", [y1, g.const_i64(b_sh)], [yo]))
            repl[n.output[0]] = yo
            c5a = True
    if c5a:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
        changed = True

    # --- Pass 5C: Eliminate `Tile([M, 1], [1, K]) -> [Reshape -> Expand] -> Reshape -> BinOp` ---
    def _unwrap_row_repeat_source(t_1d: str, total_n: int) -> Optional[Tuple[str, int]]:
        """If `t_1d` is a 1D tensor of length `total_n` created by repeating `r[M, 1]`
        (via `Tile([1, K]) -> Reshape` or `Tile([1, K]) -> Reshape([M,1,K]) -> Expand([M,R,K]) -> Reshape`
        or `Expand([M, K]) -> Reshape`), return `(r, M)` where `total_n % M == 0`."""
        if t_1d not in g.prod or g.prod[t_1d][1].op_type != "Reshape":
            return None
        inner = g.prod[t_1d][1].input[0]
        if inner not in g.prod:
            return None
        in_node = g.prod[inner][1]
        # Pattern 1: Tile(r[M, 1], [1, K]) -> Reshape([M*K])
        if in_node.op_type == "Tile":
            r_src = in_node.input[0]
            r_sh = g.shapes.get(r_src)
            rep = g.inits.get(in_node.input[1])
            if (
                _is_static_shape(r_sh)
                and len(r_sh) == 2  # type: ignore[arg-type]
                and r_sh[1] == 1  # type: ignore[index]
                and rep is not None
                and total_n % r_sh[0] == 0  # type: ignore[index]
                and rep.tolist() == [1, total_n // r_sh[0]]  # type: ignore[index]
            ):
                return r_src, r_sh[0]  # type: ignore[index]
        # Pattern 2: Expand -> Reshape([M*R*K]) where Expand input is Reshape(Tile(r[M,1],[1,K]), [M,1,K])
        #            or Reshape(r[M,1], [M,1,1]) or r[M,1]
        if in_node.op_type == "Expand":
            ex_sh = g.shapes.get(inner)
            ex_in = in_node.input[0]
            ex_in_sh = g.shapes.get(ex_in)
            if _is_static_shape(ex_sh) and _is_static_shape(ex_in_sh):
                assert ex_sh is not None and ex_in_sh is not None
                # 2a: Expand(r[M, 1], [M, K])
                if len(ex_sh) == 2 and ex_in_sh == (ex_sh[0], 1) and total_n == _prod(ex_sh):
                    return ex_in, ex_sh[0]
                # 2b: Tile(r[M,1],[1,K]) -> Reshape([M,1,K]) -> Expand([M,R,K])
                if (
                    len(ex_sh) == 3
                    and ex_in_sh == (ex_sh[0], 1, ex_sh[2])
                    and total_n == _prod(ex_sh)
                    and ex_in in g.prod
                    and g.prod[ex_in][1].op_type == "Reshape"
                ):
                    t_out = g.prod[ex_in][1].input[0]
                    if t_out in g.prod and g.prod[t_out][1].op_type == "Tile":
                        tn = g.prod[t_out][1]
                        r_src = tn.input[0]
                        r_sh = g.shapes.get(r_src)
                        rep = g.inits.get(tn.input[1])
                        if (
                            r_sh == (ex_sh[0], 1)
                            and rep is not None
                            and rep.tolist() == [1, ex_sh[2]]
                        ):
                            return r_src, ex_sh[0]
                    elif t_out in g.prod and g.prod[t_out][1].op_type == "Expand":
                        en2 = g.prod[t_out][1]
                        r_src = en2.input[0]
                        r_sh = g.shapes.get(r_src)
                        if r_sh == (ex_sh[0], 1) and g.shapes.get(t_out) == (ex_sh[0], ex_sh[2]):
                            return r_src, ex_sh[0]
        return None

    added = []
    repl = {}
    c5c = False
    for n in g.nodes:
        if n.op_type not in _BINARY_ELEMENTWISE or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        out_sh = g.shapes.get(n.output[0])
        if not _is_static_shape(out_sh) or len(out_sh) != 1:  # type: ignore[arg-type]
            continue
        assert out_sh is not None
        for side in (0, 1):
            t_in = n.input[side]
            other = n.input[1 - side]
            if g.shapes.get(other) != out_sh:
                continue
            unw = _unwrap_row_repeat_source(t_in, out_sh[0])
            if unw is not None:
                r_src, M = unw
                K_tot = out_sh[0] // M
                o2d = g.uid("nt_2d")
                y2d = g.uid("nt_op")
                y1d = g.uid("nt_1d")
                added.append(helper.make_node("Reshape", [other, g.const_i64([M, K_tot])], [o2d]))
                ins = [r_src, o2d] if side == 0 else [o2d, r_src]
                added.append(helper.make_node(n.op_type, ins, [y2d]))
                added.append(helper.make_node("Reshape", [y2d, g.const_i64(out_sh)], [y1d]))
                repl[n.output[0]] = y1d
                c5c = True
                break
    # Also replace any remaining Tile(r[M, 1], [1, K]) with faster Expand(r[M, 1], [M, K])
    if not c5c:
        for n in g.nodes:
            if n.op_type == "Tile" and len(n.output) == 1 and n.output[0] not in g.output_names:
                r_src = n.input[0]
                r_sh = g.shapes.get(r_src)
                rep = g.inits.get(n.input[1])
                if (
                    _is_static_shape(r_sh)
                    and len(r_sh) == 2  # type: ignore[arg-type]
                    and r_sh[1] == 1  # type: ignore[index]
                    and rep is not None
                    and len(rep) == 2
                    and int(rep[0]) == 1
                    and int(rep[1]) > 1
                ):
                    assert r_sh is not None
                    ex_out = g.uid("t2exp")
                    added.append(
                        helper.make_node("Expand", [r_src, g.const_i64([r_sh[0], int(rep[1])])], [ex_out])
                    )
                    repl[n.output[0]] = ex_out
                    c5c = True
    if c5c:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
        changed = True

    # --- Pass 5D: Un-expand constant Expand(pat[1, P], [M, P]) -> Reshape([M*P]) -> BinOp ---
    #     and Expand(scalar, shape) -> BinOp
    added = []
    repl = {}
    c5d = False
    for n in g.nodes:
        if n.op_type not in _BINARY_ELEMENTWISE or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        out_sh = g.shapes.get(n.output[0])
        if not _is_static_shape(out_sh):
            continue
        assert out_sh is not None
        for side in (0, 1):
            t_in = n.input[side]
            other = n.input[1 - side]
            if g.shapes.get(other) != out_sh:
                continue
            # Case 1: Expand(scalar, out_sh) directly into BinOp
            if t_in in g.prod and g.prod[t_in][1].op_type == "Expand":
                en = g.prod[t_in][1]
                sc = en.input[0]
                sc_sh = g.shapes.get(sc)
                if sc_sh is not None and _prod(sc_sh) == 1:
                    ins = [sc, other] if side == 0 else [other, sc]
                    yo = g.uid("unex_sc")
                    added.append(helper.make_node(n.op_type, ins, [yo]))
                    repl[n.output[0]] = yo
                    c5d = True
                    break
            # Case 2: Reshape(Expand(pat[1, P], [M, P]), [M*P]) into 1D BinOp
            if len(out_sh) == 1 and t_in in g.prod and g.prod[t_in][1].op_type == "Reshape":
                rn = g.prod[t_in][1]
                ex_out = rn.input[0]
                if ex_out in g.prod and g.prod[ex_out][1].op_type == "Expand":
                    en = g.prod[ex_out][1]
                    pat = en.input[0]
                    pat_sh = g.shapes.get(pat)
                    ex_sh = g.shapes.get(ex_out)
                    if (
                        _is_static_shape(pat_sh)
                        and _is_static_shape(ex_sh)
                        and len(ex_sh) == 2  # type: ignore[arg-type]
                        and len(pat_sh) == 2  # type: ignore[arg-type]
                        and pat_sh[0] == 1  # type: ignore[index]
                        and pat_sh[1] == ex_sh[1]  # type: ignore[index]
                        and ex_sh[0] * ex_sh[1] == out_sh[0]  # type: ignore[index]
                    ):
                        assert ex_sh is not None
                        o2d = g.uid("unex_2d")
                        y2d = g.uid("unex_op")
                        y1d = g.uid("unex_1d")
                        added.append(helper.make_node("Reshape", [other, g.const_i64(ex_sh)], [o2d]))
                        ins = [pat, o2d] if side == 0 else [o2d, pat]
                        added.append(helper.make_node(n.op_type, ins, [y2d]))
                        added.append(helper.make_node("Reshape", [y2d, g.const_i64(out_sh)], [y1d]))
                        repl[n.output[0]] = y1d
                        c5d = True
                        break
    if c5d:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
        changed = True

    return changed


def _pass_safe_pad_maxpool(g: _OptGraph) -> bool:
    """Commute non-pooled `Pad` axes past `MaxPool` (faster + smaller MaxPool input),
    and prevent ORT's `PadFusion` bug when `Pad(pad >= kernel_shape) -> MaxPool`."""
    changed = False
    added: List[onnx.NodeProto] = []
    repl: Dict[str, str] = {}

    for n in g.nodes:
        if n.op_type != "MaxPool" or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        src = n.input[0]
        if src not in g.prod or g.prod[src][1].op_type != "Pad":
            continue
        pn = g.prod[src][1]
        if _get_attr(pn, "mode", "constant") != "constant":
            continue
        pads_arr = g.inits.get(pn.input[1])
        x_in = pn.input[0]
        x_sh = g.shapes.get(x_in)
        if pads_arr is None or not _is_static_shape(x_sh) or len(x_sh) != 4 or len(pads_arr) != 8:  # type: ignore[arg-type]
            continue
        assert x_sh is not None
        pads = [int(v) for v in pads_arr.tolist()]
        ks = [int(v) for v in _get_attr(n, "kernel_shape", [1, 1])]
        st = [int(v) for v in _get_attr(n, "strides", [1, 1])]
        mp_pads = [int(v) for v in _get_attr(n, "pads", [0, 0, 0, 0])]
        if len(ks) != 2 or len(st) != 2 or any(p != 0 for p in mp_pads):
            continue
        kh, kw = ks
        sh, sw = st
        pN0, pC0, pH0, pW0, pN1, pC1, pH1, pW1 = pads

        # Case 1: Pad is only on axes where MaxPool does not pool -> push Pad after MaxPool
        if pW0 == 0 and pW1 == 0 and kh == 1 and sh == 1:
            mp_out = g.uid("mp_prepad")
            mp_node = helper.make_node("MaxPool", [x_in], [mp_out])
            mp_node.attribute.extend(n.attribute)
            added.append(mp_node)
            pad_out = g.uid("pad_postmp")
            pad_ins = [mp_out, pn.input[1]]
            if len(pn.input) >= 3 and pn.input[2]:
                pad_ins.append(pn.input[2])
            added.append(helper.make_node("Pad", pad_ins, [pad_out], mode="constant"))
            repl[n.output[0]] = pad_out
            changed = True
            continue
        if pH0 == 0 and pH1 == 0 and kw == 1 and sw == 1:
            mp_out = g.uid("mp_prepad")
            mp_node = helper.make_node("MaxPool", [x_in], [mp_out])
            mp_node.attribute.extend(n.attribute)
            added.append(mp_node)
            pad_out = g.uid("pad_postmp")
            pad_ins = [mp_out, pn.input[1]]
            if len(pn.input) >= 3 and pn.input[2]:
                pad_ins.append(pn.input[2])
            added.append(helper.make_node("Pad", pad_ins, [pad_out], mode="constant"))
            repl[n.output[0]] = pad_out
            changed = True
            continue

        # Case 2: Guard against ORT PadFusion crash when pad >= kernel_shape (or non-spatial pad)
        if pH0 >= kh or pH1 >= kh or pW0 >= kw or pW1 >= kw:
            # Decompose Pad into Concat with Expand(cval) along each padded axis
            dt = _dtype_to_np(g.dtypes.get(x_in, TensorProto.FLOAT)) or np.dtype(np.float32)
            v_arr = g.inits.get(pn.input[2]) if len(pn.input) >= 3 and pn.input[2] else None
            cval = v_arr.flat[0] if v_arr is not None else dt.type(0)
            cval_t = g.const_scalar(cval, dt)
            cur = x_in
            cur_sh = list(x_sh)
            for ax in range(4):
                lo, hi = pads[ax], pads[ax + 4]
                if lo == 0 and hi == 0:
                    continue
                parts: List[str] = []
                if lo > 0:
                    psh = list(cur_sh)
                    psh[ax] = lo
                    pe = g.uid("pcat_lo")
                    added.append(helper.make_node("Expand", [cval_t, g.const_i64(psh)], [pe]))
                    parts.append(pe)
                parts.append(cur)
                if hi > 0:
                    psh = list(cur_sh)
                    psh[ax] = hi
                    pe = g.uid("pcat_hi")
                    added.append(helper.make_node("Expand", [cval_t, g.const_i64(psh)], [pe]))
                    parts.append(pe)
                nxt = g.uid("pcat")
                added.append(helper.make_node("Concat", parts, [nxt], axis=ax))
                cur = nxt
                cur_sh[ax] += lo + hi
            mp_out = g.uid("mp_safe")
            mp_node = helper.make_node("MaxPool", [cur], [mp_out])
            mp_node.attribute.extend(n.attribute)
            added.append(mp_node)
            repl[n.output[0]] = mp_out
            changed = True

    if changed:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
    return changed


def _pass_protect_strided_nhwc_slice(g: _OptGraph) -> bool:
    """Keep NHWC `Slice(x[1,H,W,C], step>1 on W, step==1 on C)` from being pushed to NCHW by ORT.

    ORT's `TransposeOptimizer` pushes `Transpose([0,2,3,1])` through strided-W `Slice` into NCHW,
    making W the innermost dim with `step > 1` (falling back to a scalar loop in ORT). Squeezing
    batch `1` via `Reshape([H,W,C]) -> Slice(3D) -> Reshape([1,H',W',C'])` preserves output values
    and keeps contiguous C-block copies in NHWC.
    """
    changed = False
    added: List[onnx.NodeProto] = []
    repl: Dict[str, str] = {}
    rsh3d_cache: Dict[str, str] = {}

    for n in g.nodes:
        if n.op_type != "Slice" or len(n.output) != 1 or n.output[0] in g.output_names:
            continue
        x = n.input[0]
        x_sh = g.shapes.get(x)
        out_sh = g.shapes.get(n.output[0])
        if not (_is_static_shape(x_sh) and _is_static_shape(out_sh)):
            continue
        assert x_sh is not None and out_sh is not None
        if len(x_sh) != 4 or x_sh[0] != 1 or x_sh[3] < 8 or x_sh[2] < 4:
            continue
        starts = g.inits.get(n.input[1])
        ends = g.inits.get(n.input[2])
        if starts is None or ends is None:
            continue
        axes = g.inits.get(n.input[3]) if len(n.input) >= 4 and n.input[3] else np.arange(len(starts), dtype=np.int64)
        steps = g.inits.get(n.input[4]) if len(n.input) >= 5 and n.input[4] else np.ones(len(starts), dtype=np.int64)
        if axes is None or steps is None:
            continue

        ax_step: Dict[int, int] = {}
        for a, st_v in zip(axes.tolist(), steps.tolist()):
            ax_step[int(a) % 4] = int(st_v)
        # Trigger iff W (axis 2) has step > 1 and C (axis 3) has step == 1 (or untouched)
        if ax_step.get(2, 1) <= 1 or ax_step.get(3, 1) != 1:
            continue
        if 0 in ax_step and out_sh[0] != 1:
            continue

        # Only trigger when x comes from a Transpose([0,2,3,1]) (or Cast thereof) that ORT could push
        cur = x
        if cur in g.prod and g.prod[cur][1].op_type == "Cast":
            cur = g.prod[cur][1].input[0]
        if not (
            cur in g.prod
            and g.prod[cur][1].op_type == "Transpose"
            and tuple(int(v) for v in _get_attr(g.prod[cur][1], "perm", [])) == (0, 2, 3, 1)
        ):
            continue

        x_3d = rsh3d_cache.get(x)
        if x_3d is None:
            x_3d = g.uid("sl3_in")
            added.append(helper.make_node("Reshape", [x, g.const_i64(x_sh[1:])], [x_3d]))
            rsh3d_cache[x] = x_3d

        s3, e3, a3, st3 = [], [], [], []
        for s_v, e_v, a_v, st_v in zip(starts.tolist(), ends.tolist(), axes.tolist(), steps.tolist()):
            ax = int(a_v) % 4
            if ax == 0:
                continue
            s3.append(int(s_v))
            e3.append(int(e_v))
            a3.append(ax - 1)
            st3.append(int(st_v))

        sl3 = g.uid("sl3")
        added.append(
            helper.make_node(
                "Slice",
                [x_3d, g.const_i64(s3), g.const_i64(e3), g.const_i64(a3), g.const_i64(st3)],
                [sl3],
            )
        )
        y4 = g.uid("sl3_out")
        added.append(helper.make_node("Reshape", [sl3, g.const_i64(out_sh)], [y4]))
        repl[n.output[0]] = y4
        changed = True

    if changed:
        g.nodes.extend(added)
        for o, nw in repl.items():
            g.replace_all_uses(o, nw)
        g.prune_dead_and_dedup_inits()
        g.topological_sort()
        g.refresh()
    return changed


# Public API

def optimize_onnx_model(
    model: onnx.ModelProto,
    *,
    max_iters: int = 8,
    verify_check: bool = True,
) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
    """Optimize an ONNX model with bit-exact NCHW layout propagation and cleanup passes."""
    t0 = time.perf_counter()
    before_counts = collections.Counter(n.op_type for n in model.graph.node)
    before_total = len(model.graph.node)

    g = _OptGraph(model)
    iters = 0
    for it in range(max_iters):
        iters = it + 1
        c1 = _pass_cleanup(g)
        c2 = _pass_sparse_gather_and_remap(g)
        if c2:
            _pass_cleanup(g)
        c3 = _pass_nchw_propagation(g)
        if c3:
            _pass_cleanup(g)
        c4 = _pass_cast_u8_pushup(g)
        if c4:
            _pass_cleanup(g)
        c5 = _pass_ort_kernel_hotspots(g)
        if c5:
            _pass_cleanup(g)
        c6 = _pass_safe_pad_maxpool(g)
        if c6:
            _pass_cleanup(g)
        if not (c1 or c2 or c3 or c4 or c5 or c6):
            break

    # Final protection against ORT TransposeOptimizer ruining strided-W NHWC Slices
    _pass_protect_strided_nhwc_slice(g)

    # Final topological sort, clean shape inference, and onnx.checker validation
    g.prune_dead_and_dedup_inits()
    g.topological_sort()
    opt_model = g.build_model()
    del opt_model.graph.value_info[:]
    opt_model = onnx.shape_inference.infer_shapes(opt_model)
    if verify_check:
        onnx.checker.check_model(opt_model)

    after_counts = collections.Counter(n.op_type for n in opt_model.graph.node)
    after_total = len(opt_model.graph.node)
    stats = {
        "iters": iters,
        "opt_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "before_nodes": before_total,
        "after_nodes": after_total,
        "before_ops": dict(before_counts),
        "after_ops": dict(after_counts),
        "before_transpose": before_counts["Transpose"],
        "after_transpose": after_counts["Transpose"],
        "before_reshape": before_counts["Reshape"],
        "after_reshape": after_counts["Reshape"],
        "before_cast": before_counts["Cast"],
        "after_cast": after_counts["Cast"],
    }
    return opt_model, stats


def optimize_onnx_file(
    in_path: str | Path,
    out_path: str | Path,
    *,
    max_iters: int = 8,
    verify_check: bool = True,
) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
    """Load an `.onnx` file, run `optimize_onnx_model`, and save to `out_path`."""
    model = onnx.load(str(in_path))
    opt_model, stats = optimize_onnx_model(model, max_iters=max_iters, verify_check=verify_check)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(opt_model, str(out_p))
    return opt_model, stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Strictly bit-exact (0.000e+00) NCHW Layout Propagation & ONNX Graph Optimizer."
    )
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory of input .onnx files")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for optimized .onnx files")
    ap.add_argument("--models", nargs="+", default=None, help="Optional subset of model stems")
    args = ap.parse_args()

    paths = sorted(args.in_dir.glob("*.onnx"))
    if args.models:
        wanted = set(args.models)
        paths = [p for p in paths if p.stem in wanted]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tot_b, tot_a = 0, 0
    tot_tb, tot_ta = 0, 0
    for p in paths:
        out_p = args.out_dir / p.name
        _, st = optimize_onnx_file(p, out_p)
        tot_b += st["before_nodes"]
        tot_a += st["after_nodes"]
        tot_tb += st["before_transpose"]
        tot_ta += st["after_transpose"]
        print(
            f"[{p.stem:18s}] nodes {st['before_nodes']:4d}->{st['after_nodes']:4d} | "
            f"Trans {st['before_transpose']:3d}->{st['after_transpose']:3d} | "
            f"Rshp {st['before_reshape']:3d}->{st['after_reshape']:3d} | "
            f"Cast {st['before_cast']:3d}->{st['after_cast']:3d} | "
            f"{st['opt_ms']:6.1f} ms (iters={st['iters']})",
            flush=True,
        )
    print(f"TOTAL: nodes {tot_b}->{tot_a} | Trans {tot_tb}->{tot_ta}")


if __name__ == "__main__":
    main()

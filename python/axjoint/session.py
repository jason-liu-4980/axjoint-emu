# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.

"""Native C++20/Metal `.axir` and `.joint` execution sessions.

Loads the compiled runtime shared libraries (`libaxjoint_cpu.{so,dylib}` and
optional `libaxjoint_metal.dylib` on macOS) via `ctypes`:

  - :class:`AxirSession`: direct inference over a compiled ``.axir`` plan
  - :class:`JointSession`: single-file ``.joint`` inference with on-demand
    ``.joint`` -> ``.axir`` compilation and disk caching
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .axir_compiler import DTYPE_F32, DTYPE_U8, DTYPE_U16, compile_joint_to_axir
from .joint import ModelMeta, parse_joint_neu

_DTYPE_TO_NP = {
    DTYPE_U8: np.uint8,
    DTYPE_U16: np.uint16,
    DTYPE_F32: np.float32,
}

_LIB_LOCK = threading.Lock()
_LIB_INSTANCES: Dict[str, ctypes.CDLL] = {}


def _shared_lib_names(kind: str) -> List[str]:
    base = "libaxjoint_cpu" if kind == "cpu" else "libaxjoint_metal"
    if sys.platform == "darwin":
        return [f"{base}.dylib", f"{base}.so"]
    if sys.platform == "win32":
        return [f"{base.removeprefix('lib')}.dll", f"{base}.dll"]
    return [f"{base}.so", f"{base}.dylib"]


def find_library(kind: str = "cpu") -> Optional[Path]:
    """Locate a compiled native runtime library (`cpu` or `metal`)."""
    names = _shared_lib_names(kind)
    candidates: List[Path] = []
    env_dir = os.environ.get("AXJOINT_BUILD_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    pkg_dir = Path(__file__).resolve().parent
    # Repo layout: <repo>/python/axjoint/session.py -> <repo>/build
    repo_root = pkg_dir.parent.parent
    candidates.extend([
        pkg_dir,
        repo_root / "build",
        repo_root / "build" / "Release",
    ])
    for d in candidates:
        for nm in names:
            p = d / nm
            if p.is_file():
                return p
    return None


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_int32 = ctypes.c_int32
    c_int = ctypes.c_int
    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_uint32_p = ctypes.POINTER(ctypes.c_uint32)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_void_pp = ctypes.POINTER(ctypes.c_void_p)

    lib.axir_load.argtypes = [c_char_p]
    lib.axir_load.restype = c_void_p

    lib.axir_free.argtypes = [c_void_p]
    lib.axir_free.restype = None

    lib.axir_num_inputs.argtypes = [c_void_p]
    lib.axir_num_inputs.restype = c_uint32
    lib.axir_num_outputs.argtypes = [c_void_p]
    lib.axir_num_outputs.restype = c_uint32
    lib.axir_num_ops.argtypes = [c_void_p]
    lib.axir_num_ops.restype = c_uint32

    lib.axir_input_gname.argtypes = [c_void_p, c_uint32]
    lib.axir_input_gname.restype = c_char_p
    lib.axir_input_neu_name.argtypes = [c_void_p, c_uint32]
    lib.axir_input_neu_name.restype = c_char_p
    lib.axir_input_dtype.argtypes = [c_void_p, c_uint32]
    lib.axir_input_dtype.restype = c_uint32
    lib.axir_input_elems.argtypes = [c_void_p, c_uint32]
    lib.axir_input_elems.restype = c_uint64
    lib.axir_input_shape.argtypes = [c_void_p, c_uint32, c_int32_p]
    lib.axir_input_shape.restype = c_uint32

    lib.axir_output_gname.argtypes = [c_void_p, c_uint32]
    lib.axir_output_gname.restype = c_char_p
    lib.axir_output_neu_name.argtypes = [c_void_p, c_uint32]
    lib.axir_output_neu_name.restype = c_char_p
    lib.axir_output_dtype.argtypes = [c_void_p, c_uint32]
    lib.axir_output_dtype.restype = c_uint32
    lib.axir_output_elems.argtypes = [c_void_p, c_uint32]
    lib.axir_output_elems.restype = c_uint64
    lib.axir_output_shape.argtypes = [c_void_p, c_uint32, c_int32_p]
    lib.axir_output_shape.restype = c_uint32

    lib.axir_run.argtypes = [c_void_p, c_void_pp, c_void_pp, c_int]
    lib.axir_run.restype = c_int

    lib.axir_run_profiled.argtypes = [c_void_p, c_void_pp, c_void_pp, c_int, c_double_p, c_uint32_p]
    lib.axir_run_profiled.restype = c_int

    lib.axir_set_pool_threads.argtypes = [c_int]
    lib.axir_set_pool_threads.restype = None

    if hasattr(lib, "axir_backend_name"):
        lib.axir_backend_name.argtypes = []
        lib.axir_backend_name.restype = c_char_p
    if hasattr(lib, "axir_metal_available"):
        lib.axir_metal_available.argtypes = []
        lib.axir_metal_available.restype = c_int
    return lib


def metal_available() -> bool:
    """Return True if the compiled Apple Metal 4 backend is present and active."""
    if sys.platform != "darwin":
        return False
    p = find_library("metal")
    if p is None:
        return False
    try:
        lib = _get_lib("metal")
        if hasattr(lib, "axir_metal_available"):
            return bool(lib.axir_metal_available())
        return True
    except Exception:
        return False


def resolve_backend(backend: str = "auto") -> str:
    b = backend.lower().strip()
    if b == "auto":
        return "metal" if metal_available() else "cpu"
    if b not in ("cpu", "metal"):
        raise ValueError(f"Unsupported backend {backend!r} (expected 'auto', 'cpu', or 'metal')")
    return b


def _get_lib(backend: str = "cpu") -> ctypes.CDLL:
    b = backend.lower().strip()
    if b == "auto":
        b = resolve_backend("auto")
    if b in _LIB_INSTANCES:
        return _LIB_INSTANCES[b]
    with _LIB_LOCK:
        if b in _LIB_INSTANCES:
            return _LIB_INSTANCES[b]
        lib_path = find_library(b)
        if lib_path is None:
            raise FileNotFoundError(
                f"Native library for backend {b!r} not found. Build it first with `make` "
                f"(or set AXJOINT_BUILD_DIR to the CMake build directory)."
            )
        lib = _configure_cdll(ctypes.CDLL(str(lib_path)))
        _LIB_INSTANCES[b] = lib
        return lib


def backend_name(backend: str = "auto") -> str:
    """Return the active runtime backend identifier (e.g. `arm64-sme2`, `metal4-mpp`)."""
    b = resolve_backend(backend)
    lib = _get_lib(b)
    if hasattr(lib, "axir_backend_name"):
        return lib.axir_backend_name().decode("utf-8")
    return b


@dataclass
class TensorIO:
    idx: int
    gname: str
    neu_name: str
    dtype: Any
    shape: Tuple[int, ...]
    n_elems: int
    n_bytes: int


class AxirSession:
    """Loaded `.axir` execution plan backed by CPU SIMD/scalar or Apple Metal 4."""

    def __init__(self, axir_path: str | Path, backend: str = "auto") -> None:
        self.path = Path(axir_path)
        self.backend = resolve_backend(backend)
        self._lib = _get_lib(self.backend)
        self._handle = self._lib.axir_load(str(self.path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"axir_load ({self.backend}) failed for {self.path}")

        self.num_ops = int(self._lib.axir_num_ops(self._handle))
        n_in = int(self._lib.axir_num_inputs(self._handle))
        n_out = int(self._lib.axir_num_outputs(self._handle))

        shape_buf = (ctypes.c_int32 * 6)()
        self.inputs: List[TensorIO] = []
        for i in range(n_in):
            gn = self._lib.axir_input_gname(self._handle, i).decode("utf-8")
            nn = self._lib.axir_input_neu_name(self._handle, i).decode("utf-8")
            dt = _DTYPE_TO_NP[int(self._lib.axir_input_dtype(self._handle, i))]
            el = int(self._lib.axir_input_elems(self._handle, i))
            nd = int(self._lib.axir_input_shape(self._handle, i, shape_buf))
            sh = tuple(int(shape_buf[d]) for d in range(nd))
            self.inputs.append(TensorIO(i, gn, nn, dt, sh, el, el * np.dtype(dt).itemsize))

        self.outputs: List[TensorIO] = []
        for i in range(n_out):
            gn = self._lib.axir_output_gname(self._handle, i).decode("utf-8")
            nn = self._lib.axir_output_neu_name(self._handle, i).decode("utf-8")
            dt = _DTYPE_TO_NP[int(self._lib.axir_output_dtype(self._handle, i))]
            el = int(self._lib.axir_output_elems(self._handle, i))
            nd = int(self._lib.axir_output_shape(self._handle, i, shape_buf))
            sh = tuple(int(shape_buf[d]) for d in range(nd))
            self.outputs.append(TensorIO(i, gn, nn, dt, sh, el, el * np.dtype(dt).itemsize))

        self.in_by_gname = {t.gname: t for t in self.inputs}
        self.in_by_neu = {t.neu_name: t for t in self.inputs}
        self._zero_inputs = [np.zeros(t.shape, dtype=t.dtype) for t in self.inputs]

    @property
    def backend_name(self) -> str:
        if hasattr(self._lib, "axir_backend_name"):
            return self._lib.axir_backend_name().decode("utf-8")
        return self.backend

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.axir_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "AxirSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _normalize_inputs(
        self, inputs: Union[Sequence[np.ndarray], Dict[str, np.ndarray]]
    ) -> List[np.ndarray]:
        if isinstance(inputs, dict):
            bound: List[Optional[np.ndarray]] = [None] * len(self.inputs)
            for k, arr in inputs.items():
                c_arr = np.ascontiguousarray(arr)
                info = self.in_by_gname.get(k) or self.in_by_neu.get(k)
                if info is not None:
                    if c_arr.dtype == info.dtype and c_arr.nbytes == info.n_bytes:
                        bound[info.idx] = c_arr
                    elif c_arr.nbytes == info.n_bytes:
                        bound[info.idx] = np.frombuffer(c_arr.tobytes(), dtype=info.dtype).reshape(info.shape)
                    else:
                        bound[info.idx] = np.ascontiguousarray(c_arr, dtype=info.dtype).reshape(info.shape)
                elif f"{k}_batch0" in self.in_by_gname or f"{k}_batch0" in self.in_by_neu:
                    info0 = self.in_by_gname.get(f"{k}_batch0") or self.in_by_neu[f"{k}_batch0"]
                    slot_sz = info0.n_bytes
                    raw = c_arr.tobytes()
                    n_slots = len(raw) // slot_sz
                    for b in range(n_slots):
                        bi = self.in_by_gname.get(f"{k}_batch{b}") or self.in_by_neu.get(f"{k}_batch{b}")
                        if bi is not None:
                            bound[bi.idx] = np.frombuffer(
                                raw[b * slot_sz : (b + 1) * slot_sz], dtype=bi.dtype
                            ).reshape(bi.shape)
                else:
                    raise KeyError(f"Unknown input {k!r}; expected {[t.gname for t in self.inputs]}")
            return [bound[i] if bound[i] is not None else self._zero_inputs[i] for i in range(len(self.inputs))]

        arrs = [np.ascontiguousarray(a) for a in inputs]
        if len(arrs) != len(self.inputs):
            raise ValueError(f"Expected {len(self.inputs)} inputs, got {len(arrs)}")
        return arrs

    def run_arrays(self, input_arrays: Sequence[np.ndarray], num_threads: int = 1) -> List[np.ndarray]:
        n_in = len(self.inputs)
        n_out = len(self.outputs)
        in_ptrs = (ctypes.c_void_p * max(1, n_in))()
        out_ptrs = (ctypes.c_void_p * max(1, n_out))()
        keep_in = [np.ascontiguousarray(a) for a in input_arrays]
        for i, a in enumerate(keep_in):
            in_ptrs[i] = a.ctypes.data
        out_arrays = [np.empty(t.shape, dtype=t.dtype) for t in self.outputs]
        for i, a in enumerate(out_arrays):
            out_ptrs[i] = a.ctypes.data
        rc = self._lib.axir_run(self._handle, in_ptrs, out_ptrs, int(num_threads))
        if rc != 0:
            raise RuntimeError(f"axir_run ({self.backend}) failed with status {rc}")
        return out_arrays

    def run(
        self,
        inputs: Union[Sequence[np.ndarray], Dict[str, np.ndarray]],
        num_threads: int = 1,
    ) -> Dict[str, np.ndarray]:
        """Run one synchronous inference and return ``{gname: ndarray}``."""
        arrs = self._normalize_inputs(inputs)
        outs = self.run_arrays(arrs, num_threads=num_threads)
        return {info.gname: arr for info, arr in zip(self.outputs, outs)}

    def run_profiled(
        self,
        inputs: Union[Sequence[np.ndarray], Dict[str, np.ndarray]],
        num_threads: int = 1,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        arrs = self._normalize_inputs(inputs)
        n_in = len(self.inputs)
        n_out = len(self.outputs)
        in_ptrs = (ctypes.c_void_p * max(1, n_in))()
        out_ptrs = (ctypes.c_void_p * max(1, n_out))()
        for i, a in enumerate(arrs):
            in_ptrs[i] = a.ctypes.data
        out_arrays = [np.empty(t.shape, dtype=t.dtype) for t in self.outputs]
        for i, a in enumerate(out_arrays):
            out_ptrs[i] = a.ctypes.data
        times_us = np.zeros(self.num_ops, dtype=np.float64)
        op_types = np.zeros(self.num_ops, dtype=np.uint32)
        rc = self._lib.axir_run_profiled(
            self._handle,
            in_ptrs,
            out_ptrs,
            int(num_threads),
            times_us.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            op_types.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        if rc != 0:
            raise RuntimeError(f"axir_run_profiled ({self.backend}) failed with status {rc}")
        return {info.gname: arr for info, arr in zip(self.outputs, out_arrays)}, times_us, op_types


class JointSession:
    """Single-file `.joint` inference session backed by the native C++/Metal runtime.

    Compiles the `.joint` archive into a cached `.axir` plan on first use and
    exposes logical graph input/output tensor bindings.
    """

    def __init__(
        self,
        joint_path: str | Path,
        backend: str = "auto",
        wbt_index: int = 0,
        cache_dir: Optional[str | Path] = None,
        num_threads: int = 4,
    ) -> None:
        self.joint_path = Path(joint_path)
        self.wbt_index = int(wbt_index)
        self.num_threads = max(1, int(num_threads))
        self.neu = parse_joint_neu(self.joint_path)
        self.meta: ModelMeta = self.neu.meta  # type: ignore[assignment]

        cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "axjoint_emu")
        cdir.mkdir(parents=True, exist_ok=True)
        h = hashlib.blake2b(self.joint_path.read_bytes(), digest_size=8).hexdigest()
        suffix = "" if self.wbt_index == 0 else f"_wbt{self.wbt_index}"
        self.axir_path = cdir / f"{self.joint_path.stem}_{h}{suffix}.axir"
        if not self.axir_path.exists():
            compile_joint_to_axir(self.joint_path, self.axir_path, wbt_index=self.wbt_index, meta=self.meta)

        self.axir = AxirSession(self.axir_path, backend=backend)

    @property
    def backend_name(self) -> str:
        return self.axir.backend_name

    @property
    def inputs(self) -> List[TensorIO]:
        return self.axir.inputs

    @property
    def outputs(self) -> List[TensorIO]:
        return self.axir.outputs

    def close(self) -> None:
        self.axir.close()

    def __enter__(self) -> "JointSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def run(
        self,
        inputs: Union[Sequence[np.ndarray], Dict[str, np.ndarray]],
        num_threads: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        nt = self.num_threads if num_threads is None else int(num_threads)
        return self.axir.run(inputs, num_threads=nt)

"""Compile explicitly contracted HIP kernels and call them with PyTorch tensors.

Fourteen presets fix the calling contract; all but ``matmul_f16``, ``conv3x3_f16``,
``qmatmul_i8``, ``spmv_f32`` and ``attention_f16`` take contiguous FP32 GPU tensors (``spmv_f32``
adds int32 indices). They launch ceil(n / block) blocks, one block per row for ``rows_f32``,
``norm_f32`` and ``topk_f32``, a grid that follows the caller's ``out`` for ``group_out_f32`` and
``thread_out_f32`` (optionally capped by grid_limit), one block per tile of the output for
``matmul_f32``, ``matmul_f16``, ``conv3x3_f16`` and ``qmatmul_i8``, one block per BM rows of the
output for ``spmv_f32``, or one block per BM queries of each head for ``attention_f16``:

- ``binary_f32`` (default): two same-shape inputs and an equally shaped output;
  the caller authors ``kernel(const float* a, const float* b, float* out, int n)``.
- ``bias_f32``: an input ``x`` with at least one dimension, a one-dimensional
  ``bias`` with ``x.size(-1)`` elements and an output shaped like ``x``; the
  caller authors ``kernel(const float* x, const float* bias, float* out, int n,
  int cols)``, where element i of x sits in column ``i % cols``.
- ``reduce_f32``: one non-empty input ``x`` read as n = ``x.numel()`` values and an
  output with one element per block (block g owns ``out[g]``; zero-filled when the
  caller does not pass one, so a kernel may also atomically add into ``out[0]``);
  the caller authors ``kernel(const float* x, float* out, int n)``. Each block gets
  ``block`` floats of dynamic LDS for ``extern __shared__ float lds[]``.
- ``rows_f32``: one input ``x`` with at least one element, read as rows × cols with
  cols = ``x.size(-1)``, and an output shaped like ``x``; block g handles row g, so
  the grid has one block per row. The caller authors ``kernel(const float* x,
  float* out, int rows, int cols)`` and may call ``block_max(v)`` and
  ``block_sum(v)`` (templates/rows_f32_helpers.hip), which give every thread of the
  block the combined value; ``block`` must be a multiple of the wave size.
- ``norm_f32``: as ``rows_f32``, plus a one-dimensional ``w`` and an optional
  one-dimensional ``b`` with ``x.size(-1)`` elements each (one value per column).
  The caller authors ``kernel(const float* x, const float* w, const float* b,
  float* out, int rows, int cols)``; without ``b`` (RMSNorm) the kernel gets a null
  pointer for it. ``block_max(v)`` and ``block_sum(v)`` are available as in ``rows_f32``.
- ``group_out_f32`` and ``thread_out_f32``: one input ``x`` read as rows × cols, and an
  ``out`` the caller always passes (any shape); the caller authors ``kernel(const
  float* x, float* out, int rows, int cols)``. ``group_out_f32`` gives each element
  of out one block (block g writes ``out[g]``; ``block_max(v)`` and ``block_sum(v)``
  are available and ``block`` must be a multiple of the wave size), ``thread_out_f32``
  gives each element one thread (thread i writes ``out[i]``, ceil(out.numel() / block)
  blocks). The two differ only in who reads x for one output: a whole block, or one thread.
- ``topk_f32``: one input ``x`` read as rows × cols and an int ``k`` between 1 and
  ``x.size(-1)``; block g handles row g and writes its k results into ``values``
  (FP32) and ``indices`` (int64), both shaped like x with the last dimension k. The
  caller authors ``kernel(const float* x, float* values, int64_t* indices, int rows,
  int cols, int k)`` and may call ``block_max(v)``, ``block_sum(v)`` and
  ``block_argmax(v, i)`` (templates/topk_f32_helpers.hip: the largest v and its i,
  the smaller i on ties); ``block`` must be a multiple of the wave size.
- ``matmul_f32``: two matrices ``a`` (M × K) and ``b`` (K × N) and an output
  ``out`` (M × N), all row-major; the caller authors ``kernel(const float* a, const
  float* b, float* c, int M, int N, int K)`` and defines ``constexpr int BM`` and
  ``constexpr int BN`` in the source: block (x, y) writes the BM × BN tile of c that
  starts at row y·BM and column x·BN, so the grid is ceil(N / BN) × ceil(M / BM)
  (blockIdx.x walks the columns, blockIdx.y the rows) and grid_limit is not
  supported. Each block has ``block`` threads in one dimension.
- ``matmul_f16``: as ``matmul_f32`` with FP16 matrices: ``a``, ``b`` and ``out`` are
  torch.float16 and the caller authors ``kernel(const _Float16* a, const _Float16* b,
  _Float16* c, int M, int N, int K)``. The vector types ``half8`` (8 FP16 values) and
  ``float8`` (8 FP32 values) are available (templates/matmul_f16_helpers.hip): one
  lane's share of the A or B matrix and of the C or D matrix of a 16 × 16 × 16 WMMA in
  wave32 (RDNA4 ISA 7.12).
- ``conv3x3_f16``: a 3 × 3 convolution with stride 1 and one ring of zero padding, so
  the output is as large as the input, with FP16 channels-last tensors: ``x`` is
  (N, H, W, C), ``w`` is (K, 3, 3, C) and ``out`` is (N, H, W, K), the same as
  ``F.conv2d`` with ``padding=1`` on the permuted tensors. As a matrix product the output
  pixels (n, p, q) are the M = N·H·W rows and the output channels the K columns: the
  caller authors ``kernel(const _Float16* x, const _Float16* w, _Float16* y, int N, int
  H, int W, int C, int K)`` and defines ``constexpr int BM`` (output pixels one block
  writes) and ``constexpr int BN`` (output channels): block (x, y) writes output pixels
  y·BM to y·BM + BM - 1 and channels x·BN to x·BN + BN - 1, so the grid is
  ceil(K / BN) × ceil(N·H·W / BM). grid_limit is not supported. ``half8`` and
  ``float8`` are available as in ``matmul_f16``.
- ``qmatmul_i8``: out = (a @ bᵀ) · sa[:, None] · sb[None, :], an INT8 matrix product
  with one FP32 scale per row of each input: ``a`` is M × K and ``b`` is N × K, both
  torch.int8 (``b`` is laid out like the weight of ``nn.Linear``: row j holds the K
  weights of output j), ``sa`` has M and ``sb`` has N torch.float32 values, ``out`` is
  M × N torch.float16, and K must be a multiple of 16. The caller authors
  ``kernel(const int8_t* a, const int8_t* b, const float* sa, const float* sb, _Float16*
  c, int M, int N, int K)`` and defines ``constexpr int BM`` and ``constexpr int BN``
  as in ``matmul_f16``: the grid is ceil(N / BN) × ceil(M / BM) and grid_limit is not
  supported. The vector types ``i8x8`` (8 INT8 values in 2 ints) and ``i32x8`` (8 INT32
  values) are available (templates/qmatmul_i8_helpers.hip): one lane's share of the A
  or B matrix and of the C or D matrix of a 16 × 16 × 16 IU8 WMMA in wave32 (RDNA4 ISA
  7.12.2).
- ``spmv_f32``: out = A x with a sparse A stored in CSR: ``row_ptr`` has rows + 1
  torch.int32 values running from 0 to nnz, and row i owns positions ``row_ptr[i]`` to
  ``row_ptr[i + 1] - 1`` of ``col`` (nnz torch.int32 column indices) and ``val`` (nnz
  FP32 values); ``x`` has cols FP32 values and ``out`` has rows. The caller authors
  ``kernel(const int* row_ptr, const int* col, const float* val, const float* x, float*
  y, int rows, int cols)`` and defines ``constexpr int BM`` (rows of y one block writes):
  block g writes rows g·BM to g·BM + BM - 1, so the grid is ceil(rows / BM), and
  grid_limit is not supported. ``block`` must be a multiple of the wave size;
  ``block_max(v)`` and ``block_sum(v)`` are available as in ``rows_f32``. The contents of
  ``row_ptr`` and ``col`` are checked once in Python (the row pointers run from 0 to nnz,
  every column index is inside x), so a wrong CSR cannot make the kernel read past x.
- ``attention_f16``: out = softmax(q kᵀ / sqrt(D)) v, the same as
  ``F.scaled_dot_product_attention(q, k, v)``, with FP16 tensors: ``q`` and ``out`` are
  (..., N, D), ``k`` and ``v`` are (..., L, D) with the same leading dimensions, which
  together are the heads. The caller authors ``kernel(const _Float16* q, const _Float16*
  k, const _Float16* v, _Float16* o, int N, int L, float scale)`` and defines ``constexpr
  int BM`` (queries one block handles) and ``constexpr int D`` (the head dimension; the
  last dimension of q, k and v must equal it). Block (x, y) handles queries x·BM to
  x·BM + BM - 1 of head y, so the grid is ceil(N / BM) × heads, head y starts at
  ``q + y * N * D`` and ``k + y * L * D``, and ``scale`` is 1 / sqrt(D). grid_limit is
  not supported. ``half8``, ``float8`` and ``wmma(a, b, c)``, which is
  ``__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)``, are available
  (templates/attention_f16_helpers.hip).

The authored kernel (or ``entry``) must write every output exactly as intended.
There is no source parser, implicit copy or autograd rule.
"""

from __future__ import annotations

import argparse
import contextlib
from functools import partial
import hashlib
from importlib.resources import files
import io
import json
import keyword
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

import torch

from .environment import require_rocm
from .paths import artifact_root

_MODULES: dict[str, object] = {}
_TORCH_OPS: dict[str, object] = {}
_BUILD_LOCK = threading.RLock()
# No -std here: cpp_extension already passes the standard the installed PyTorch headers require.
_FLAGS = ["-O3"]
#: Calling contracts; each has templates/<preset>.hip with validate() and launch().
_PRESETS = ("binary_f32", "bias_f32", "reduce_f32", "rows_f32", "norm_f32", "group_out_f32", "thread_out_f32",
            "topk_f32", "matmul_f32", "matmul_f16", "conv3x3_f16", "qmatmul_i8", "spmv_f32", "attention_f16")
#: One block per BM x BN tile of out (BM and BN are constexpr ints of the source); no grid_limit.
_MATMUL = {"matmul_f32": torch.float32, "matmul_f16": torch.float16}
#: Presets whose output tiles (or rows, for spmv_f32; queries, for attention_f16) decide the grid: grid_limit is
#: rejected.
_TILED = (*_MATMUL, "conv3x3_f16", "qmatmul_i8", "spmv_f32", "attention_f16")
#: Presets whose kernel reads one input: validate()/launch() take (x, out, block, grid_limit) and
#: templates/binding_unary.cpp declares them. norm_f32 takes (x, w, b, out, block, grid_limit) with an optional b,
#: templates/binding_norm.cpp; topk_f32 takes (x, values, indices, k, block, grid_limit), templates/binding_topk.cpp;
#: attention_f16 takes (q, k, v, out, block, grid_limit), templates/binding_attention.cpp; qmatmul_i8 takes
#: (a, b, sa, sb, out, block, grid_limit), templates/binding_qmatmul.cpp; spmv_f32 takes (row_ptr, col, val, x, out,
#: block, grid_limit), templates/binding_spmv.cpp; the others (conv3x3_f16 with x and w) take (a, b, out, block,
#: grid_limit), templates/binding.cpp.
_UNARY = ("reduce_f32", "rows_f32", "group_out_f32", "thread_out_f32")
#: Presets whose grid follows out.numel(): the caller always passes out, which fixes how many outputs there are.
_OUT_GIVEN = ("group_out_f32", "thread_out_f32")
#: Device helpers a preset puts in front of the authored kernel (templates/<file>, in this order), so the kernel can
#: call them. Presets without helpers generate the same source, and keep the same build identity, as before helpers
#: existed.
_HELPERS = {"rows_f32": ("rows_f32_helpers.hip",), "norm_f32": ("rows_f32_helpers.hip",),
            "group_out_f32": ("rows_f32_helpers.hip",),
            "topk_f32": ("rows_f32_helpers.hip", "topk_f32_helpers.hip"),
            "matmul_f16": ("matmul_f16_helpers.hip",), "conv3x3_f16": ("matmul_f16_helpers.hip",),
            "qmatmul_i8": ("qmatmul_i8_helpers.hip",), "spmv_f32": ("rows_f32_helpers.hip",),
            "attention_f16": ("attention_f16_helpers.hip",)}


def _binding(preset: str) -> str:
    """The pybind11 declaration file (templates/) matching the preset's validate()/launch() arguments."""
    if preset in _UNARY:
        return "binding_unary.cpp"
    return {"norm_f32": "binding_norm.cpp", "topk_f32": "binding_topk.cpp", "attention_f16": "binding_attention.cpp",
            "qmatmul_i8": "binding_qmatmul.cpp", "spmv_f32": "binding_spmv.cpp"}.get(preset, "binding.cpp")


def _template(name: str) -> str:
    return files("hello_gpu").joinpath("templates", name).read_text(encoding="utf-8")


def _compiler_identity(rocm_home: str | None) -> str:
    if not rocm_home:
        raise RuntimeError("PyTorch could not find ROCm; check the current HIP SDK paths and ROCm PyTorch installation.")
    compiler = Path(rocm_home) / "bin" / "hipcc"
    try:
        completed = subprocess.run(
            [str(compiler), "--version"], capture_output=True, text=True, timeout=15, check=True
        )
        return completed.stdout + completed.stderr
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot run HIP compiler {compiler}; check the current HIP SDK and compiler paths.") from error


def _write_if_changed(path: Path, contents: str) -> None:
    # Preserve mtimes so a fresh interpreter can reuse ninja's existing build.
    if not path.exists() or path.read_text(encoding="utf-8") != contents:
        path.write_text(contents, encoding="utf-8")


def _grid_limit(value: int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("grid_limit must be an integer or None")
    if value <= 0 or value > 2**31 - 1:
        raise ValueError("grid_limit must be a positive int32 or None")
    return value


def _target_architecture() -> str:
    override = os.environ.get("PYTORCH_ROCM_ARCH", "").strip()
    if override:
        return override
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]


def _check_block(block: int) -> None:
    if isinstance(block, bool) or not isinstance(block, int):
        raise TypeError("block must be an integer")
    if block <= 0 or block > 2**31 - 1:
        raise ValueError("block must be a positive int32; the device limit is checked before launch")


def _check_input(name: str, tensor: torch.Tensor, dtype: torch.dtype = torch.float32) -> None:
    if tensor.device.type != "cuda" or tensor.dtype != dtype:
        raise ValueError(f"{name} must be a ROCm GPU Tensor with dtype {dtype}")
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f"{name} must be a contiguous strided Tensor")
    if tensor.requires_grad:
        raise ValueError(f"{name} must not require gradients: this adapter is forward-only")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not have unresolved view bits")


def _arguments(a: torch.Tensor, b: torch.Tensor, block: int,
               out: torch.Tensor | None, preset: str = "binary_f32") -> torch.Tensor:
    _check_block(block)
    names = ("a", "b") if preset == "binary_f32" else ("x", "bias")
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(f"{names[0]} and {names[1]} must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor in zip(names, (a, b)):
        _check_input(name, tensor)
    if preset == "binary_f32":
        if a.device != b.device or a.shape != b.shape:
            raise ValueError("a and b must have the same shape and GPU device")
    else:
        if a.device != b.device:
            raise ValueError("x and bias must be on the same GPU device")
        if a.dim() == 0:
            raise ValueError("x must have at least one dimension: bias is added along its last dimension")
        if b.dim() != 1 or b.numel() != a.shape[-1]:
            raise ValueError(f"bias must be one-dimensional with x.size(-1) = {a.shape[-1]} elements, "
                             f"got shape {tuple(b.shape)}")
    if a.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if out is None:
        out = torch.empty_like(a)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's metadata and storage overlap before launching, including
    # when the tensors are modified after prepare(). No silent repair/copy.
    return out


def _blocks(n: int, block: int, grid_limit: int) -> int:
    """Blocks one launch uses: ceil(n / block), capped by a positive grid_limit (same rule as the C++ templates)."""
    full = -(-n // block)
    return min(full, grid_limit) if grid_limit else full


def _reduce_arguments(x: torch.Tensor, block: int, out: torch.Tensor | None, grid_limit: int) -> torch.Tensor:
    _check_block(block)
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    # Reject invalid input before any output allocation.
    _check_input("x", x)
    if x.numel() == 0:
        raise ValueError("x must not be empty: a reduction needs at least one element")
    if x.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if out is None:
        # Zero-filled, so a kernel that atomically adds into out[0] starts from 0.
        out = torch.zeros(_blocks(x.numel(), block, grid_limit), dtype=torch.float32, device=x.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks that out has one element per block and does not overlap x, before every launch.
    return out


def _rows_arguments(x: torch.Tensor, block: int, out: torch.Tensor | None) -> torch.Tensor:
    _check_block(block)
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    # Reject invalid input before any output allocation.
    _check_input("x", x)
    if x.dim() == 0 or x.numel() == 0:
        raise ValueError("x must have at least one dimension and one element: rows run along its last dimension")
    if x.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if out is None:
        out = torch.empty_like(x)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap, and that block is a multiple of the wave size, before every launch.
    return out


def _norm_arguments(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, block: int,
                    out: torch.Tensor | None) -> torch.Tensor:
    _check_block(block)
    if not isinstance(x, torch.Tensor) or not isinstance(w, torch.Tensor):
        raise TypeError("x and w must be torch.Tensor objects")
    if b is not None and not isinstance(b, torch.Tensor):
        raise TypeError("b must be a torch.Tensor, or None for a kernel without b (RMSNorm)")
    # Reject invalid input before any output allocation.
    columns = (("w", w),) if b is None else (("w", w), ("b", b))
    for name, tensor in (("x", x), *columns):
        _check_input(name, tensor)
    if x.dim() == 0 or x.numel() == 0:
        raise ValueError("x must have at least one dimension and one element: rows run along its last dimension")
    for name, tensor in columns:
        if tensor.device != x.device:
            raise ValueError(f"x and {name} must be on the same GPU device")
        if tensor.dim() != 1 or tensor.numel() != x.shape[-1]:
            raise ValueError(f"{name} must be one-dimensional with x.size(-1) = {x.shape[-1]} elements "
                             f"(one value per column), got shape {tuple(tensor.shape)}")
    if x.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if out is None:
        out = torch.empty_like(x)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap, and that block is a multiple of the wave size, before every launch.
    return out


def _out_arguments(x: torch.Tensor, block: int, out: torch.Tensor | None, preset: str) -> torch.Tensor:
    """group_out_f32 and thread_out_f32: the grid follows out.numel(), so the caller always passes out."""
    _check_block(block)
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    _check_input("x", x)
    if x.dim() == 0 or x.numel() == 0:
        raise ValueError("x must have at least one dimension and one element: it is read as rows × cols "
                         "with cols = x.size(-1)")
    if x.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if out is None:
        unit = "block" if preset == "group_out_f32" else "thread"
        raise TypeError(f"{preset} kernels need out=: each element of out gets one {unit}, "
                        f"so out decides the grid (for example out=torch.empty(rows, device=x.device))")
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's dtype, device and overlap (and for group_out_f32 the wave multiple) before every launch.
    return out


def _topk_arguments(x: torch.Tensor, k: int, block: int,
                    out: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, torch.Tensor]:
    """topk_f32: (values, indices) shaped like x with the last dimension k; allocated when the caller passes none."""
    _check_block(block)
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    # Reject invalid input before any output allocation.
    _check_input("x", x)
    if x.dim() == 0 or x.numel() == 0:
        raise ValueError("x must have at least one dimension and one element: rows run along its last dimension")
    if x.numel() > 2**31 - 1:
        raise ValueError("n exceeds the int32 kernel ABI")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if not 1 <= k <= x.shape[-1]:
        raise ValueError(f"k must be between 1 and x.size(-1) = {x.shape[-1]}, got {k}")
    if out is None:
        shape = (*x.shape[:-1], k)
        return (torch.empty(shape, dtype=torch.float32, device=x.device),
                torch.empty(shape, dtype=torch.int64, device=x.device))
    if not isinstance(out, (tuple, list)) or len(out) != 2 or not all(isinstance(t, torch.Tensor) for t in out):
        raise TypeError("out must be a (values, indices) pair of torch.Tensor objects")
    # C++ checks both shapes, dtypes and overlaps, and that block is a multiple of the wave size, before every launch.
    return out[0], out[1]


def _matmul_arguments(a: torch.Tensor, b: torch.Tensor, block: int, out: torch.Tensor | None,
                      preset: str = "matmul_f32") -> torch.Tensor:
    """matmul_f32 and matmul_f16: a is M × K, b is K × N, out is M × N (allocated when the caller passes none), all of
    the preset's dtype."""
    dtype = _MATMUL[preset]
    _check_block(block)
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor in (("a", a), ("b", b)):
        _check_input(name, tensor, dtype)
    if a.device != b.device:
        raise ValueError("a and b must be on the same GPU device")
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"a and b must be matrices: a is M x K and b is K x N, got shapes {tuple(a.shape)} and "
                         f"{tuple(b.shape)}")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"a is M x K = {a.shape[0]} x {a.shape[1]}, so b must have K = {a.shape[1]} rows, "
                         f"got shape {tuple(b.shape)}")
    if a.numel() == 0 or b.numel() == 0:
        raise ValueError("M, N and K must all be at least 1")
    if max(a.numel(), b.numel(), a.shape[0] * b.shape[1]) > 2**31 - 1:
        raise ValueError("a, b and out must each have at most 2^31 - 1 elements: the int32 kernel ABI")
    if out is None:
        out = torch.empty((a.shape[0], b.shape[1]), dtype=dtype, device=a.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap before every launch.
    return out


def _conv_arguments(x: torch.Tensor, w: torch.Tensor, block: int, out: torch.Tensor | None) -> torch.Tensor:
    """conv3x3_f16: x is (N, H, W, C), w is (K, 3, 3, C), out is (N, H, W, K) (allocated when the caller passes none),
    all FP16."""
    _check_block(block)
    if not isinstance(x, torch.Tensor) or not isinstance(w, torch.Tensor):
        raise TypeError("x and w must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor in (("x", x), ("w", w)):
        _check_input(name, tensor, torch.float16)
    if x.device != w.device:
        raise ValueError("x and w must be on the same GPU device")
    if x.dim() != 4:
        raise ValueError(f"x must be (N, H, W, C): channels-last images, got shape {tuple(x.shape)}")
    if w.dim() != 4 or tuple(w.shape[1:]) != (3, 3, x.shape[3]):
        raise ValueError(f"w must be (K, 3, 3, C) with the C = {x.shape[3]} channels of x, got shape {tuple(w.shape)}")
    if x.numel() == 0 or w.numel() == 0:
        raise ValueError("N, H, W, C and K must all be at least 1")
    if max(x.numel(), w.numel(), x.shape[0] * x.shape[1] * x.shape[2] * w.shape[0]) > 2**31 - 1:
        raise ValueError("x, w and out must each have at most 2^31 - 1 elements: the int32 kernel ABI")
    if out is None:
        out = torch.empty((*x.shape[:3], w.shape[0]), dtype=torch.float16, device=x.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap before every launch.
    return out


def _qmatmul_arguments(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, block: int,
                       out: torch.Tensor | None) -> torch.Tensor:
    """qmatmul_i8: a is M × K and b is N × K, int8; sa (M values) and sb (N values) are FP32; out is M × N FP16
    (allocated when the caller passes none). K must be a multiple of 16."""
    _check_block(block)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (a, b, sa, sb)):
        raise TypeError("a, b, sa and sb must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor, dtype in (("a", a, torch.int8), ("b", b, torch.int8), ("sa", sa, torch.float32),
                                ("sb", sb, torch.float32)):
        _check_input(name, tensor, dtype)
    if any(tensor.device != a.device for tensor in (b, sa, sb)):
        raise ValueError("a, b, sa and sb must be on the same GPU device")
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(f"a and b must be matrices: a is M x K and b is N x K, got shapes {tuple(a.shape)} and "
                         f"{tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"a is M x K = {a.shape[0]} x {a.shape[1]}, so b must be N x K with K = {a.shape[1]} "
                         f"columns, got shape {tuple(b.shape)}")
    if a.numel() == 0 or b.numel() == 0:
        raise ValueError("M, N and K must all be at least 1")
    if a.shape[1] % 16:
        raise ValueError(f"K must be a multiple of 16, got K = {a.shape[1]}")
    if sa.dim() != 1 or sa.numel() != a.shape[0]:
        raise ValueError(f"sa must be one-dimensional with M = {a.shape[0]} values, got shape {tuple(sa.shape)}")
    if sb.dim() != 1 or sb.numel() != b.shape[0]:
        raise ValueError(f"sb must be one-dimensional with N = {b.shape[0]} values, got shape {tuple(sb.shape)}")
    if max(a.numel(), b.numel(), a.shape[0] * b.shape[0]) > 2**31 - 1:
        raise ValueError("a, b and out must each have at most 2^31 - 1 elements: the int32 kernel ABI")
    if out is None:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float16, device=a.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap before every launch.
    return out


def _spmv_arguments(row_ptr: torch.Tensor, col: torch.Tensor, val: torch.Tensor, x: torch.Tensor, block: int,
                    out: torch.Tensor | None) -> torch.Tensor:
    """spmv_f32: row_ptr (rows + 1 values) and col are int32, val and x FP32, all one-dimensional; out has rows FP32
    values (allocated when the caller passes none). Besides the metadata, the contents are checked here, once per call
    or prepare(): the row pointers run from 0 to nnz without going back, and every column index is inside x, so the
    kernel never has a reason to read past col, val or x. C++ rechecks only the metadata, before every launch."""
    _check_block(block)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (row_ptr, col, val, x)):
        raise TypeError("row_ptr, col, val and x must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor, dtype in (("row_ptr", row_ptr, torch.int32), ("col", col, torch.int32),
                                ("val", val, torch.float32), ("x", x, torch.float32)):
        _check_input(name, tensor, dtype)
    if any(tensor.device != row_ptr.device for tensor in (col, val, x)):
        raise ValueError("row_ptr, col, val and x must be on the same GPU device")
    if row_ptr.dim() != 1 or row_ptr.numel() < 2:
        raise ValueError(f"row_ptr must be one-dimensional with rows + 1 values, at least 2 (one row), got shape "
                         f"{tuple(row_ptr.shape)}")
    if col.dim() != 1 or val.dim() != 1 or col.numel() != val.numel():
        raise ValueError(f"col and val must be one-dimensional with one value per stored entry (nnz each), got shapes "
                         f"{tuple(col.shape)} and {tuple(val.shape)}")
    if x.dim() != 1 or x.numel() == 0:
        raise ValueError(f"x must be one-dimensional with cols >= 1 values, got shape {tuple(x.shape)}")
    if max(row_ptr.numel(), col.numel(), x.numel()) > 2**31 - 1:
        raise ValueError("row_ptr, col, val and x must each have at most 2^31 - 1 elements: the int32 kernel ABI")
    nnz, first, last = col.numel(), int(row_ptr[0]), int(row_ptr[-1])
    if first != 0 or last != nnz:
        raise ValueError(f"row_ptr must run from 0 to nnz = {nnz} (the entries of col and val), got {first} to {last}")
    if bool((row_ptr[1:] < row_ptr[:-1]).any()):
        raise ValueError("row_ptr must not decrease: row i owns positions row_ptr[i] to row_ptr[i + 1] - 1")
    if nnz and (int(col.min()) < 0 or int(col.max()) >= x.numel()):
        raise ValueError(f"every column index must be between 0 and cols - 1 = {x.numel() - 1}: x has {x.numel()} "
                         f"values")
    if out is None:
        out = torch.empty(row_ptr.numel() - 1, dtype=torch.float32, device=row_ptr.device)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap, and that block is a multiple of the wave size, before every launch.
    return out


def _attention_arguments(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int,
                         out: torch.Tensor | None) -> torch.Tensor:
    """attention_f16: q is (..., N, D), k and v are (..., L, D) with the same leading dimensions (the heads), out is
    shaped like q (allocated when the caller passes none), all FP16. C++ also checks D against the kernel source."""
    _check_block(block)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (q, k, v)):
        raise TypeError("q, k and v must be torch.Tensor objects")
    # Reject invalid input before any output allocation.
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        _check_input(name, tensor, torch.float16)
    if k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on the same GPU device")
    shapes = f"got shapes {tuple(q.shape)}, {tuple(k.shape)} and {tuple(v.shape)}"
    if q.dim() < 2 or k.dim() != q.dim() or v.dim() != q.dim():
        raise ValueError(f"q is (..., N, D), k and v are (..., L, D): the same number of dimensions, at least 2; {shapes}")
    if k.shape[:-2] != q.shape[:-2] or v.shape[:-2] != q.shape[:-2]:
        raise ValueError(f"q, k and v must have the same leading dimensions (the heads); {shapes}")
    if k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
        raise ValueError(f"q, k and v must have the same last dimension D (the head dimension); {shapes}")
    if v.shape[-2] != k.shape[-2]:
        raise ValueError(f"k and v must have the same number of keys L; {shapes}")
    if q.numel() == 0 or k.numel() == 0:
        raise ValueError(f"N, L, D and the number of heads must all be at least 1; {shapes}")
    if max(q.numel(), k.numel()) > 2**31 - 1:
        raise ValueError("q, k, v and out must each have at most 2^31 - 1 elements: the int32 kernel ABI")
    if out is None:
        out = torch.empty_like(q)
    elif not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    # C++ checks out's shape and overlap, and D against the kernel source, before every launch.
    return out


class HIPKernel:
    """Compiled preset function (one of _PRESETS) with explicit launch size and optional output."""

    def __init__(self, name: str, source: str, module: object, build_id: str,
                 build_directory: Path, compile_seconds: float, cache_hit: bool,
                 build_config: dict | None = None):
        self.__name__ = name
        self.source = source
        self.module = module
        self.build_id = build_id
        self.module_name = f"hello_gpu_{build_id}"
        self.build_directory = build_directory
        self.compile_seconds = compile_seconds
        self.cache_hit = cache_hit
        self.build_config = dict(build_config or {})
        self.grid_limit = self.build_config.get("grid_limit")
        self.preset = self.build_config.get("preset", "binary_f32")

    def _tensors(self, a: torch.Tensor, b: torch.Tensor | int | None, c: torch.Tensor | None, d: torch.Tensor | None,
                 block: int, out: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
                 grid: int) -> tuple[torch.Tensor | int | None, ...]:
        """Checked arguments for module.launch/validate: (x, out) for the one-input presets, (x, w, b or None, out)
        for norm_f32, (x, values, indices, k) for topk_f32, (q, k, v, out) for attention_f16, (a, b, sa, sb, out) for
        qmatmul_i8, (row_ptr, col, val, x, out) for spmv_f32, (a, b, out) for the others (a: M × K, b: K × N and out:
        M × N for matmul_f32 and matmul_f16; x, w and out for conv3x3_f16). Only qmatmul_i8 and spmv_f32 read a fourth
        input d."""
        if self.preset in _UNARY:
            if b is not None or c is not None or d is not None:
                raise TypeError(f"{self.preset} kernels read one input: call {self.__name__}(x)")
            if self.preset == "rows_f32":
                return a, _rows_arguments(a, block, out)
            if self.preset in _OUT_GIVEN:
                return a, _out_arguments(a, block, out, self.preset)
            return a, _reduce_arguments(a, block, out, grid)
        if self.preset == "norm_f32":
            if b is None or d is not None:
                raise TypeError(f"norm_f32 kernels read x, w and an optional b: call {self.__name__}(x, w) "
                                f"or {self.__name__}(x, w, b)")
            return a, b, c, _norm_arguments(a, b, c, block, out)
        if self.preset == "topk_f32":
            if b is None or c is not None or d is not None:
                raise TypeError(f"topk_f32 kernels read x and k: call {self.__name__}(x, k)")
            return (a, *_topk_arguments(a, b, block, out), b)
        if self.preset == "attention_f16":
            if b is None or c is None or d is not None:
                raise TypeError(f"attention_f16 kernels read q, k and v: call {self.__name__}(q, k, v)")
            if grid:
                raise ValueError("attention_f16 launches one block per BM queries of each head: grid_limit is not "
                                 "supported")
            return a, b, c, _attention_arguments(a, b, c, block, out)
        if self.preset == "qmatmul_i8":
            if b is None or c is None or d is None:
                raise TypeError(f"qmatmul_i8 kernels read a, b, sa and sb: call {self.__name__}(a, b, sa, sb)")
            if grid:
                raise ValueError("qmatmul_i8 launches one block per BM x BN tile of out: grid_limit is not supported")
            return a, b, c, d, _qmatmul_arguments(a, b, c, d, block, out)
        if self.preset == "spmv_f32":
            if b is None or c is None or d is None:
                raise TypeError(f"spmv_f32 kernels read row_ptr, col, val and x: call "
                                f"{self.__name__}(row_ptr, col, val, x)")
            if grid:
                raise ValueError("spmv_f32 launches one block per BM rows of out: grid_limit is not supported")
            return a, b, c, d, _spmv_arguments(a, b, c, d, block, out)
        if b is None or c is not None or d is not None:
            names = {"bias_f32": "x, bias", "conv3x3_f16": "x, w"}.get(self.preset, "a, b")
            raise TypeError(f"{self.preset} kernels read two inputs: call {self.__name__}({names})")
        if self.preset in _TILED:
            if grid:
                raise ValueError(f"{self.preset} launches one block per BM x BN tile of out: grid_limit is not "
                                 f"supported")
            if self.preset == "conv3x3_f16":
                return a, b, _conv_arguments(a, b, block, out)
            return a, b, _matmul_arguments(a, b, block, out, self.preset)
        return a, b, _arguments(a, b, block, out, self.preset)

    def __call__(self, a: torch.Tensor, b: torch.Tensor | int | None = None, c: torch.Tensor | None = None,
                 d: torch.Tensor | None = None, *, block: int = 256,
                 out: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
                 grid_limit: int | None = None) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        grid = _grid_limit(self.grid_limit if grid_limit is None else grid_limit)
        tensors = self._tensors(a, b, c, d, block, out, grid)  # reject bad input before touching the compiled module
        return self.module.launch(*tensors, block, grid)

    def prepare(self, a: torch.Tensor, b: torch.Tensor | int | None = None, c: torch.Tensor | None = None,
                d: torch.Tensor | None = None, *, block: int = 256,
                out: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
                grid_limit: int | None = None) -> Callable[[], torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        """Validate/allocate once in Python and return a zero-argument launch.

        Preparation does not execute the kernel. The returned callable holds the
        input and output tensors alive and resolves PyTorch's current stream on
        each call. C++ validation, device guard and dispatch remain in each call;
        timing this callable is NOT isolated hardware kernel latency. Metadata
        changes after preparation are rechecked, never silently copied/repaired.
        A grid cap requires a grid-stride (or equivalent coverage) kernel; this
        adapter cannot infer whether the authored kernel covers all elements.
        reduce_f32 and rows_f32 kernels take one input, prepare(x); group_out_f32 and thread_out_f32 take
        prepare(x, out=out); norm_f32 takes prepare(x, w) or prepare(x, w, b); topk_f32 takes prepare(x, k);
        attention_f16 takes prepare(q, k, v); qmatmul_i8 takes prepare(a, b, sa, sb); spmv_f32 takes
        prepare(row_ptr, col, val, x); conv3x3_f16 takes prepare(x, w); the others take prepare(a, b) (for
        matmul_f32 and matmul_f16, a is M × K and b is K × N).
        """
        grid = _grid_limit(self.grid_limit if grid_limit is None else grid_limit)
        tensors = self._tensors(a, b, c, d, block, out, grid)
        self.module.validate(*tensors, block, grid)
        return partial(self.module.launch, *tensors, block, grid)

    def __repr__(self) -> str:
        return f"HIPKernel({self.__name__!r}, preset={self.preset!r}, build='{self.build_id}')"

    @property
    def op(self):
        """Lazy content-versioned torch.ops entry for this forward-only kernel.

        No autograd, FakeTensor or torch.compile implementation is registered.
        Use the direct callable when you need a preallocated output. group_out_f32 and thread_out_f32 have no
        entry: their grid follows the out the caller passes, which a functional op would have to invent.
        """
        with _BUILD_LOCK:
            if self.build_id not in _TORCH_OPS:
                name = f"{self.module_name}::{self.preset}"
                if self.preset in _OUT_GIVEN:
                    raise TypeError(f"{self.preset} kernels write into the out you pass, which decides the grid; "
                                    f"call {self.__name__}(x, out=...) directly")
                if self.preset in _UNARY:
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(x: torch.Tensor, block: int = 256, grid_limit: int = 0) -> torch.Tensor:
                        return self(x, block=block, grid_limit=grid_limit or None)
                elif self.preset == "norm_f32":
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None, block: int = 256,
                               grid_limit: int = 0) -> torch.Tensor:
                        return self(x, w, b, block=block, grid_limit=grid_limit or None)
                elif self.preset == "topk_f32":
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(x: torch.Tensor, k: int, block: int = 256,
                               grid_limit: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
                        return self(x, k, block=block, grid_limit=grid_limit or None)
                elif self.preset == "attention_f16":
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int = 256,
                               grid_limit: int = 0) -> torch.Tensor:
                        return self(q, k, v, block=block, grid_limit=grid_limit or None)
                elif self.preset == "qmatmul_i8":
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, block: int = 256,
                               grid_limit: int = 0) -> torch.Tensor:
                        return self(a, b, sa, sb, block=block, grid_limit=grid_limit or None)
                elif self.preset == "spmv_f32":
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(row_ptr: torch.Tensor, col: torch.Tensor, val: torch.Tensor, x: torch.Tensor,
                               block: int = 256, grid_limit: int = 0) -> torch.Tensor:
                        return self(row_ptr, col, val, x, block=block, grid_limit=grid_limit or None)
                else:
                    @torch.library.custom_op(name, mutates_args=(), device_types="cuda")
                    def launch(a: torch.Tensor, b: torch.Tensor, block: int = 256,
                               grid_limit: int = 0) -> torch.Tensor:
                        return self(a, b, block=block, grid_limit=grid_limit or None)

                _TORCH_OPS[self.build_id] = launch
        return getattr(getattr(torch.ops, self.module_name), self.preset).default


def compile_kernel(name: str, source: str | Path, *, preset: str = "binary_f32",
                   entry: str = "kernel", grid_limit: int | None = None) -> HIPKernel:
    """Compile source text (or read a Path), reusing content-addressed builds.

    Each output element must be written by the user's kernel. The preset launches
    ceil(n / block) blocks and passes (a, b, out, n) for binary_f32,
    (x, bias, out, n, cols) for bias_f32 or (x, out, n) for reduce_f32; rows_f32
    launches one block per row and passes (x, out, rows, cols), norm_f32 likewise
    passes (x, w, b, out, rows, cols) and topk_f32 (x, values, indices, rows, cols, k);
    group_out_f32 and thread_out_f32 pass (x, out, rows, cols) with one block or one
    thread per element of out; matmul_f32 and matmul_f16 launch one block per BM × BN
    tile of out (BM and BN are constexpr ints of the source) and pass (a, b, c, M, N, K);
    conv3x3_f16 launches one block per BM output pixels × BN output channels and passes
    (x, w, out, N, H, W, C, K); qmatmul_i8 launches one block per BM × BN tile of out and
    passes (a, b, sa, sb, out, M, N, K); spmv_f32 launches one block per BM rows of out
    (BM is a constexpr int of the source) and passes (row_ptr, col, val, x, out, rows, cols);
    attention_f16 launches one block per BM queries of each head (BM and D are constexpr
    ints of the source) and passes (q, k, v, out, N, L, scale)
    (see the module docstring). ``name`` is only the Python
    display name; changing it does not cause an unnecessary rebuild. A string is
    always source text; use pathlib.Path explicitly to compile from a file.
    grid_limit caps the number of blocks; use it only with a kernel that covers
    remaining elements (for example a grid-stride loop). Call-time caps override
    this default; None at call time inherits the compiled object's default.
    matmul_f32, matmul_f16, conv3x3_f16, qmatmul_i8, spmv_f32 and attention_f16 take no grid_limit: their outputs
    decide the grid.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII) or keyword.iskeyword(name):
        raise ValueError("name must be a valid ASCII Python identifier")
    if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z_]\w*", entry, re.ASCII):
        raise ValueError("entry must be a valid ASCII C++ function identifier")
    if preset not in _PRESETS:
        raise ValueError(f"--preset must be one of: {', '.join(_PRESETS)}")
    if isinstance(source, Path):
        source = source.read_text(encoding="utf-8")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("HIP source must not be empty")
    _grid_limit(grid_limit)
    if preset in _TILED and grid_limit is not None:
        raise ValueError(f"{preset} launches one block per tile of out: --grid-limit is not supported")
    require_rocm()
    # torch's compiler configuration uses process-wide environment variables.
    # Serializing compilation also avoids races in its extension-version cache.
    with _BUILD_LOCK:
        return _compile(name, source, preset, entry, grid_limit)


def _ensure_ninja() -> None:
    """Hosted images (e.g. AUP Learning Cloud) may ship PyTorch without ninja; install it on first use."""
    from torch.utils.cpp_extension import is_ninja_available
    if is_ninja_available():
        return
    import site, sysconfig
    in_venv = sys.prefix != sys.base_prefix
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *([] if in_venv else ["--user"]), "ninja"], check=True)
    bin_dir = sysconfig.get_path("scripts") if in_venv else os.path.join(site.getuserbase(), "bin")
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def _compile(name: str, source: str, preset: str, entry: str,
             grid_limit: int | None) -> HIPKernel:
    from torch.utils.cpp_extension import ROCM_HOME, load

    _ensure_ninja()

    previous_arch = os.environ.get("PYTORCH_ROCM_ARCH")
    target_arch = _target_architecture()
    binding = _template(_binding(preset))
    helpers = "".join(_template(file) for file in _HELPERS.get(preset, ()))
    generated = _template("header.hip") + helpers + '#line 1 "notebook_kernel.hip"\n' + source + "\n" + _template(f"{preset}.hip").replace("__HELLO_GPU_KERNEL_ENTRY__", entry)
    identity = {
        "source": generated, "binding": binding, "preset": preset,
        "torch": str(torch.__version__), "hip": torch.version.hip,
        "python": sys.version, "architecture": target_arch, "flags": _FLAGS,
        "abi": torch._C._GLIBCXX_USE_CXX11_ABI,
        "compiler": _compiler_identity(ROCM_HOME),
        "rocm_home": str(ROCM_HOME), "cxx": os.environ.get("CXX", "default"),
        "grid_limit": grid_limit,
    }
    config = {key: value for key, value in identity.items() if key not in ("source", "binding")}
    config["entry"] = entry
    build_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    build_directory = artifact_root() / "build" / build_id
    module_name = f"hello_gpu_{build_id}"
    if build_id in _MODULES:
        return HIPKernel(name, source, _MODULES[build_id], build_id, build_directory, 0.0, True, config)
    build_directory.mkdir(parents=True, exist_ok=True)
    _write_if_changed(build_directory / "binding.cpp", binding)
    _write_if_changed(build_directory / "kernel.hip", generated)
    _write_if_changed(build_directory / "build_identity.json", json.dumps(identity, indent=2))
    existed = any(build_directory.glob(f"{module_name}*.so"))
    captured = io.StringIO()
    started = time.perf_counter()
    os.environ["PYTORCH_ROCM_ARCH"] = target_arch
    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            module = load(
                name=module_name,
                sources=[str(build_directory / "binding.cpp"), str(build_directory / "kernel.hip")],
                extra_cflags=_FLAGS,
                extra_cuda_cflags=_FLAGS,
                build_directory=str(build_directory),
                with_cuda=True,
                verbose=False,
            )
    except Exception as error:
        log_path = build_directory / "build.log"
        log_path.write_text(captured.getvalue() + "\n" + str(error), encoding="utf-8")
        raise RuntimeError(
            f"HIP compilation failed. Kernel lines are labelled notebook_kernel.hip. "
            f"Full output: {log_path}\n{error}"
        ) from error
    finally:
        if previous_arch is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = previous_arch
    elapsed = time.perf_counter() - started
    (build_directory / "build.log").write_text(captured.getvalue(), encoding="utf-8")
    _MODULES[build_id] = module
    return HIPKernel(name, source, module, build_id, build_directory, elapsed, existed, config)


def load_ipython_extension(ipython) -> None:
    """Register %%hip and publish a callable only after successful compilation."""
    from IPython.core.error import UsageError

    def hip(line: str, cell: str) -> None:
        parser = argparse.ArgumentParser(prog="%%hip", add_help=False)
        parser.add_argument("name")
        parser.add_argument("--preset", default="binary_f32")
        parser.add_argument("--entry", default="kernel")
        parser.add_argument("--grid-limit", type=int)
        try:
            arguments = parser.parse_args(shlex.split(line))
        except (SystemExit, ValueError) as error:
            raise UsageError(f"Usage: %%hip vector_add [--preset {'|'.join(_PRESETS)}] [--entry kernel] [--grid-limit N]") from error
        kernel = compile_kernel(arguments.name, cell, preset=arguments.preset,
                                entry=arguments.entry, grid_limit=arguments.grid_limit)
        ipython.user_ns[arguments.name] = kernel
        action = "缓存已复用" if kernel.cache_hit else "编译完成"
        call = {"bias_f32": "(x, bias)", "reduce_f32": "(x)", "rows_f32": "(x)",
                "norm_f32": "(x, w) 或 (x, w, b)", "group_out_f32": "(x, out=out)",
                "thread_out_f32": "(x, out=out)", "topk_f32": "(x, k)",
                "conv3x3_f16": "(x, w)", "qmatmul_i8": "(a, b, sa, sb)", "spmv_f32": "(row_ptr, col, val, x)",
                "attention_f16": "(q, k, v)"}.get(kernel.preset, "(a, b)")
        print(f"{arguments.name} · {action} · {kernel.compile_seconds:.2f} s · "
              f"现在可以用 {arguments.name}{call} 调用")

    ipython.register_magic_function(hip, magic_kind="cell", magic_name="hip")

"""hg.widths、hg.banks（3-5 访存进阶）在没有 GPU 的机器上能验证的部分，顺带核对 Notebook 里 kernel 的写法。

- hg.banks 是纯 Python 的模型：逐个核对 Notebook 正文说的轮数。
- hg.widths 的 HIP 版换上假的 hipcc（手写的小样例汇编，不是真实的编译输出）。装了 Triton 时，Notebook 的 Triton kernel 用
  Triton 自己的编译器为 gfx1201 真编一遍（不启动、不要 GPU），核对正文说的读写宽度、LDS 字节和 swizzle 的异或；再在
  Triton 解释器里（CPU）跑转置和 add_loop，核对下标和掩码。有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，
  Notebook 的 HIP kernel 也真编一遍。
- Notebook 的 HIP kernel 原样编成 CPU 程序（g++ 加一个小的 HIP 外壳：一组的线程是真线程，__syncthreads 是 std::barrier），
  核对 naive、mine 的骨架、两种参考解法（padding、swizzle）、add4 的尾巴和 columns 的结果。没有 g++ 时跳过。
真卡上的耗时和星级阈值留给 R-07。
"""

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pandas as pd
import pytest

import hello_gpu as hg
from hello_gpu import assembly
from hello_gpu.hip import HIPKernel

SOURCE = Path(__file__).resolve().parents[1] / "src"
NOTEBOOK = Path(__file__).resolve().parents[2] / "src" / "trial" / "memory-advanced.md"


def _cells(lang: str, route: str) -> list[str]:
    """Notebook 源文件里 ```<lang> route=<route> …``` 围栏里的代码，按出现的顺序。"""
    text = NOTEBOOK.read_text(encoding="utf-8")
    return re.findall(rf"```{lang} route={route}[^\n]*\n(.*?)```", text, re.S)


def _hip(name: str) -> str:
    """HIP 版定义 __global__ void name(…) 的那个单元。"""
    return next(cell for cell in _cells("hip", "hip") if re.search(rf"__global__ void {name}\(", cell))


def _triton_kernels() -> str:
    """Triton 版定义 @triton.jit kernel 的两个单元（add_loop_kernel、transpose_kernel，连同启动它们的函数）。"""
    return "\n\n".join(cell for cell in _cells("python", "triton") if "@triton.jit" in cell)


# ---------------------------------------------------------------- hg.banks：模型

@pytest.mark.parametrize("stride,rounds32,rounds64", [
    (1, 1, 1), (2, 2, 1), (32, 32, 16), (33, 1, 1), (34, 2, 1), (36, 4, 2), (40, 8, 4), (48, 16, 8), (64, 32, 32),
])
def test_rounds_for_a_stride_follow_the_bank_count(stride, rounds32, rounds64):
    table = hg.banks({"s": stride}, plot=False).table
    assert (table.loc["s", "rounds32"], table.loc["s", "rounds64"]) == (rounds32, rounds64)
    assert table.loc["s", "ideal32"] == table.loc["s", "ideal64"] == 1
    assert table.loc["s", "ways32"] == rounds32


def test_rounds_for_a_pitch_are_its_gcd_with_32():
    # 练习 2 的规律：一行 p 个字、按列读，按 32 个 bank 算要 gcd(p, 32) 轮
    table = hg.banks({str(p): p for p in range(32, 65)}, plot=False).table
    assert [table.loc[str(p), "rounds32"] for p in range(32, 65)] == [math.gcd(p, 32) for p in range(32, 65)]


def test_the_same_word_counts_once_and_two_words_per_lane_need_two_rounds():
    table = hg.banks({"同一个字": 0, "两个字": lambda lane: [2 * lane, 2 * lane + 1]}, plot=False).table
    assert table.loc["同一个字", ["words", "rounds32"]].tolist() == [1, 1]
    # 64 个字：32 个 bank 至少 2 轮（理想），正好 2 轮；64 个 bank 一轮
    assert table.loc["两个字", ["words", "rounds32", "ideal32", "rounds64", "ideal64"]].tolist() == [64, 2, 2, 1, 1]
    assert table.loc["两个字", "ways32"] == 1


def test_steps_are_averaged():
    table = hg.banks({"按列读": lambda lane, k: 32 * lane + k, "斜着读": lambda lane, k: 32 * lane + (k + lane) % 32},
                     steps=32, plot=False).table
    assert table.loc["按列读", "rounds32"] == 32 and table.loc["斜着读", "rounds32"] == 1


def test_tile_layouts_match_what_the_notebook_says(capsys):
    layouts = {"不留空": lambda r, c: 32 * r + c, "每行多留一个": lambda r, c: 33 * r + c,
               "swizzle": lambda r, c: 32 * r + (c ^ r)}
    table = hg.banks(tile=layouts, plot=False).table
    assert table.loc["不留空 · 按行写", "rounds32"] == 1
    assert table.loc["不留空 · 按列读", ["rounds32", "rounds64"]].tolist() == [32, 16]
    for name in ("每行多留一个", "swizzle"):
        assert table.loc[f"{name} · 按行写", "rounds32"] == table.loc[f"{name} · 按列读", "rounds32"] == 1
    sizes = table["lds_bytes"]
    assert sizes["不留空 · 按列读"] == sizes["swizzle · 按列读"] == 4096
    assert round(sizes["每行多留一个 · 按列读"] / 4096 - 1, 2) == 0.03  # 正文：多用 3%
    assert "用到的 LDS（字节）" in capsys.readouterr().out
    # 练习 2：换到 c ^ (r % 8) 只错开 8 个 bank，按列读 4 轮
    other = hg.banks(tile={"r % 8": lambda r, c: 32 * r + (c ^ (r % 8))}, plot=False).table
    assert other.loc["r % 8 · 按列读", "rounds32"] == 4


def test_notebook_patterns_give_the_rounds_the_text_names():
    # 动手第二段：隔 2 个时两个模型不一样；隔 32 个 32 轮、16 轮
    table = hg.banks({f"隔 {p} 个": p for p in (1, 2, 32, 33)}, plot=False).table
    assert table["rounds32"].tolist() == [1, 2, 32, 1] and table["rounds64"].tolist() == [1, 1, 16, 1]


def _comparison(medians: dict) -> hg.lab.Comparison:
    timings = {name: hg.lab.Timing(name, ms, ms, ms, (ms,), None) for name, ms in medians.items()}
    return hg.lab.Comparison(pd.DataFrame(), timings, next(iter(medians)), None, None, None)


def test_measured_times_go_next_to_the_model(capsys):
    measured = _comparison({"隔 32 个": 8.0, "隔 33 个": 2.0, "别的": 1.0})
    table = hg.banks({"隔 32 个": 32, "隔 33 个": 33, "隔 64 个": 64}, measured=measured, plot=False).table
    # 比最快的慢几倍只在同名的几行里比：「别的」不算
    assert table.loc["隔 32 个", "slowdown"] == 4 and table.loc["隔 33 个", "slowdown"] == 1
    assert math.isnan(table.loc["隔 64 个", "measured_ms"])
    out = capsys.readouterr().out
    assert "4.00×" in out and "32 轮" in out and "16 轮" in out


@pytest.mark.parametrize("call,error,message", [
    (lambda: hg.banks(), TypeError, "patterns 和 tile 写一个"),
    (lambda: hg.banks({"a": 1}, tile={"b": lambda r, c: 32 * r + c}), TypeError, "patterns 和 tile 写一个"),
    (lambda: hg.banks({}), TypeError, "至少一种"),
    (lambda: hg.banks({"a": -1}), ValueError, "不能是负数"),
    (lambda: hg.banks({"a": True}), TypeError, "写步长"),
    (lambda: hg.banks({"a": lambda lane, k, j: 0}), TypeError, "lambda lane"),
    (lambda: hg.banks({"a": lambda lane: 1.5}), ValueError, "非负整数"),
    (lambda: hg.banks({"a": 1}, steps=0), ValueError, "steps"),
    (lambda: hg.banks(tile={"a": lambda r, c: c}), ValueError, "同一个字"),
    (lambda: hg.banks(tile={"a": lambda r, c: 32 * r + c}, steps=2), ValueError, "不用写 steps"),
    (lambda: hg.banks({"a": 1}, measured={"a": 1.0}), TypeError, "hg.compare"),
    (lambda: hg.banks({"a": 1}, measured=_comparison({"b": 1.0})), ValueError, "没有和访问方式同名"),
])
def test_bad_arguments_say_what_to_write(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_figures_show_each_bank_and_the_measured_times():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    hg.banks({"隔 1 个": 1, "隔 32 个": 32})
    heat = plt.gcf().axes[0].images[0].get_array()
    assert heat.shape == (2, 32) and heat[0].tolist() == [1] * 32 and heat[1, 0] == 32 and heat[1, 1:].sum() == 0
    hg.banks({"隔 32 个": 32, "隔 33 个": 33}, measured=_comparison({"隔 32 个": 4.0, "隔 33 个": 1.0}))
    assert len(plt.gcf().axes) == 2  # 右边是模型和实测并排的条形图
    plt.close("all")


# ---------------------------------------------------------------- hg.widths：假的 hipcc

#: 照 LLVM 的 AMDGPU 汇编格式手写：读写显存两种宽度，LDS 一条两个地址的读，原子操作和 global_inv 不算读写。
WIDE_ASSEMBLY = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.text
\t.globl\t_Z4add4PKfS0_Pfi
\t.type\t_Z4add4PKfS0_Pfi,@function
_Z4add4PKfS0_Pfi:
\t.file\t1 "/build" "notebook_kernel.hip"
\t.loc\t1 4 9 prologue_end
\tglobal_load_b128 v[0:3], v8, s[0:1]
\tglobal_load_b128 v[4:7], v8, s[2:3]
\ts_wait_loadcnt 0x0
\tglobal_store_b128 v8, v[0:3], s[4:5]
\tglobal_load_b32 v1, v9, s[0:1]
\tglobal_load_b32 v2, v9, s[2:3]
\ts_wait_loadcnt 0x0
\tglobal_store_b32 v9, v1, s[4:5]
\tds_store_b32 v10, v1
\tds_load_2addr_b32 v[2:3], v10 offset1:1
\tds_load_b32 v4, v10
\tglobal_inv scope:SCOPE_SE
\tglobal_atomic_add_f32 v9, v1, s[4:5]
\ts_endpgm
.Lfunc_end0:
\t.size\t_Z4add4PKfS0_Pfi, .Lfunc_end0-_Z4add4PKfS0_Pfi
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .group_segment_fixed_size: 4224
    .name:           _Z4add4PKfS0_Pfi
    .private_segment_fixed_size: 0
    .sgpr_count:     10
    .symbol:         _Z4add4PKfS0_Pfi.kd
    .vgpr_count:     12
    .wavefront_size: 32
...
\t.end_amdgpu_metadata
"""


@pytest.fixture
def hipcc(monkeypatch):
    def run(arguments, log):
        Path(arguments[arguments.index("-o") + 1]).write_text(WIDE_ASSEMBLY, encoding="utf-8")

    monkeypatch.setattr(assembly, "_run_hipcc", run)


def _kernel(tmp_path, name="add4", preset="binary_f32"):
    config = {"preset": preset, "entry": name, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, _hip(name), object(), "test", tmp_path / "build", 0.0, False, config)


def test_widths_count_bytes_per_lane_for_memory_and_lds(tmp_path, hipcc, capsys):
    result = hg.widths(_kernel(tmp_path))
    row = result.table.loc["add4"]
    assert row["读显存"] == "16 字节 ×2 · 4 字节 ×2" and row["写显存"] == "16 字节 ×1 · 4 字节 ×1"
    assert row["读 LDS"] == "8 字节 ×1 · 4 字节 ×1" and row["写 LDS"] == "4 字节 ×1"  # 2addr：一条两个字
    assert row["LDS 字节"] == 4224 and row["在路上的读"] == 32
    ops = set(result.instructions["add4"]["op"])
    assert "global_atomic_add_f32" not in ops and "global_inv" not in ops
    assert "不是执行了几次" in capsys.readouterr().out


def test_widths_take_names_and_say_which_kernels_they_read(tmp_path, hipcc):
    result = hg.widths({"一": _kernel(tmp_path), "二": _kernel(tmp_path)})
    assert list(result.table.index) == ["一", "二"]
    with pytest.raises(TypeError, match="至少一个"):
        hg.widths({})
    with pytest.raises(TypeError, match="hg.widths 认两种 kernel"):
        hg.widths(object())

    class JitFunction:  # 只像 @triton.jit 的结果
        fn = None

        def run(self):
            pass

    with pytest.raises(TypeError, match=r"再 hg.widths\(compiled\)"):
        hg.widths(JitFunction())


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编

TRITON_COMPILE = '''\
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
from kernels import add_loop_kernel, transpose_kernel


def build(fn, constexprs, aligned, num_warps):
    """像真启动时一样特化：aligned 里的参数是 16 的倍数（指针的地址、整数的值），张量不超过 2 GB。"""
    names = list(fn.arg_names)
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): found for name in names if name not in constexprs
             if (found := ([["tt.divisibility", 16]] if name in aligned else [])
                 + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else []))}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps})


pointers = {"a_ptr", "b_ptr", "out_ptr"}
whole = {"x_ptr", "out_ptr", "rows", "cols"}
kernels = {"对齐": build(add_loop_kernel, {"BLOCK": 128}, pointers | {"n"}, 1),
           "错开": build(add_loop_kernel, {"BLOCK": 128}, {"n"}, 1),
           "奇数": build(add_loop_kernel, {"BLOCK": 128}, pointers, 1),
           "转置": build(transpose_kernel, {"BM": 32, "BN": 32}, whole, 4),
           "naive": build(transpose_kernel, {"BM": 1, "BN": 1024}, whole, 4)}
table = hg.widths(kernels).table
store = hg.isa(kernels["转置"], listing=False).line("tl.store")
print("RESULT " + json.dumps({"table": table.to_dict(orient="index"), "store": list(store.table["op"])}))
'''


def _run_triton(tmp_path, script: str, *, interpret: bool) -> dict:
    """在子进程里跑：这个进程不 import triton（别的单测用解释器，见 test_assembly_triton.py 的说明）。"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    (tmp_path / "kernels.py").write_text("import triton\nimport triton.language as tl\n\n" + _triton_kernels(),
                                         encoding="utf-8")
    (tmp_path / "run.py").write_text(script, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SOURCE), str(tmp_path), env.get("PYTHONPATH")]))
    env["TRITON_CACHE_DIR"] = str(tmp_path / "cache")
    env["MPLBACKEND"] = "Agg"
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    done = subprocess.run([sys.executable, str(tmp_path / "run.py")], capture_output=True, text=True, timeout=900,
                          env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT ")).removeprefix("RESULT "))


def test_triton_widths_follow_alignment_and_the_transpose_goes_through_lds(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    rows = result["table"]
    # 动手第一段：对齐时 16 字节一条；地址错开、长度不是 16 的倍数，都退回 4 字节一条，在路上的读一样多
    assert rows["对齐"]["读显存"] == "16 字节 ×2" and rows["对齐"]["写显存"] == "16 字节 ×1"
    for name in ("错开", "奇数"):
        assert rows[name]["读显存"] == "4 字节 ×8" and rows[name]["写显存"] == "4 字节 ×4"
    assert rows["对齐"]["在路上的读"] == rows["错开"]["在路上的读"] == rows["奇数"]["在路上的读"] == 32
    assert rows["对齐"]["LDS 字节"] == 0
    # 动手第二、三段：转置经过 LDS，每组 4096 字节（32 × 32 个 float，没有留空），读写显存都 16 字节一条
    assert rows["转置"]["LDS 字节"] == 4096 and rows["转置"]["读 LDS"] != "–" and rows["转置"]["写 LDS"] != "–"
    assert rows["转置"]["读显存"].startswith("16 字节") and rows["转置"]["写显存"].startswith("16 字节")
    # tl.store 那一行：写进 LDS、等整组、读回来、写显存，地址里有异或（swizzle）
    ops = result["store"]
    assert {"v_xor_b32_e32", "s_barrier_signal", "s_barrier_wait"} <= set(ops)
    assert any(op.startswith("ds_store") for op in ops) and any(op.startswith("ds_load") for op in ops)
    assert any(op.startswith("buffer_store") for op in ops)
    # 挑战的 naive：块是 1 × 1024，写显存 4 字节一条
    assert rows["naive"]["写显存"].startswith("4 字节")


TRITON_INTERPRET = '''\
import json

import torch

from kernels import add_loop, transpose

torch.manual_seed(0)
transposed = {}
for shape in [(1, 1), (1, 1000), (1000, 3), (33, 65), (99, 100)]:
    x = torch.randn(shape)
    for name, config in {"1 × 1024": {"BM": 1, "BN": 1024}, "32 × 32": {},
                         "64 × 64": {"BM": 64, "BN": 64, "num_warps": 8}}.items():
        out = torch.full((shape[1], shape[0]), float("nan"))
        transpose(x, out, **config)
        transposed[f"{shape} {name}"] = bool(torch.equal(out, x.t()))
added = {}
for n in (1, 127, 129, 1000):
    a, b = torch.randn(n), torch.randn(n)
    for programs in (1, 3):
        out = torch.full((n,), float("nan"))
        add_loop(a, b, out, programs)
        added[f"{n} {programs}"] = bool(torch.equal(out, a + b))
print("RESULT " + json.dumps({"transposed": transposed, "added": added}))
'''


def test_triton_kernels_compute_the_right_thing_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    assert all(result["transposed"].values()), result["transposed"]
    assert all(result["added"].values()), result["added"]


# ---------------------------------------------------------------- Notebook 的 HIP kernel：编成 CPU 程序跑

#: 在 CPU 上跑 HIP kernel 的小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；组一个一个跑，__shared__ 是函数里的
#: static（每次只有一组在用）。只够跑这一关的几个 kernel，不是 HIP 的实现。
HOST_SHIM = r"""
#include <barrier>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>
struct uint3 { unsigned x = 0, y = 0, z = 0; };
struct float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
thread_local uint3 threadIdx, blockIdx;
uint3 blockDim, gridDim;
std::barrier<>* block_barrier = nullptr;
inline void __syncthreads() { block_barrier->arrive_and_wait(); }
#define __global__
#define __shared__ static
template <class Kernel, class... Args>
void launch(Kernel kernel, unsigned grid, unsigned block, Args... args) {
    gridDim = {grid, 1, 1};
    blockDim = {block, 1, 1};
    for (unsigned b = 0; b < grid; ++b) {
        std::barrier<> barrier(block);
        block_barrier = &barrier;
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < block; ++t)
            threads.emplace_back([=] { blockIdx = {b, 0, 0}; threadIdx = {t, 0, 0}; kernel(args...); });
        for (auto& thread : threads) thread.join();
    }
}
"""

#: 挑战的两种参考解法（Notebook 里不给，读者自己写）：同 mine 的骨架，tile 每行多留一个，或者第 r 行第 c 列放到 c ^ r。
SOLUTIONS = {
    "padding": ("__shared__ float tile[32][33];", "tile[k][tx]", "tile[tx][k]"),
    "swizzle": ("__shared__ float tile[32][32];", "tile[k][tx ^ k]", "tile[tx][k ^ tx]"),
}
SOLUTION = """\
__global__ void mine(const float* x, float* out, int rows, int cols) {{
    {tile}
    int tiles_c = (cols + 31) / 32, tiles = tiles_c * ((rows + 31) / 32);
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {{
        int r0 = t / tiles_c * 32, c0 = t % tiles_c * 32;
        int tx = threadIdx.x % 32, ty = threadIdx.x / 32;
        for (int k = ty; k < 32; k += 8)
            if (r0 + k < rows && c0 + tx < cols) {write} = x[(r0 + k) * cols + c0 + tx];
        __syncthreads();
        for (int k = ty; k < 32; k += 8)
            if (c0 + k < cols && r0 + tx < rows) out[(c0 + k) * rows + r0 + tx] = {read};
        __syncthreads();
    }}
}}
"""

HOST_MAIN = r"""
static int failures = 0, passes = 0;
static void report(bool ok, const char* what, int a, int b, int c) {
    if (ok) ++passes; else { ++failures; std::printf("FAIL %s %d %d %d\n", what, a, b, c); }
}
template <class Kernel>
static void transposes(Kernel kernel, const char* name) {
    const int shapes[][2] = {{1, 1}, {1, 1000}, {1000, 3}, {33, 65}, {99, 100}};
    for (auto& shape : shapes) {
        int rows = shape[0], cols = shape[1], tiles = ((rows + 31) / 32) * ((cols + 31) / 32);
        std::vector<float> x(rows * cols);
        for (int i = 0; i < rows * cols; ++i) x[i] = float(i % 977) - 3.5f;
        for (int grid : {tiles, 3}) {
            std::vector<float> out(rows * cols, NAN);
            launch(kernel, unsigned(grid), 256u, (const float*)x.data(), out.data(), rows, cols);
            bool ok = true;
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < cols; ++j) ok = ok && out[j * rows + i] == x[i * cols + j];
            report(ok, name, rows, cols, grid);
        }
    }
}
template <class Kernel>
static void adds(Kernel kernel, const char* name) {
    for (int n : {1, 3, 4, 5, 1000, 1001}) {
        std::vector<float> a(n), b(n);
        for (int i = 0; i < n; ++i) { a[i] = 0.5f * i; b[i] = 1.0f - i; }
        for (int grid : {1, 3}) {
            std::vector<float> out(n, NAN);
            launch(kernel, unsigned(grid), 32u, (const float*)a.data(), (const float*)b.data(), out.data(), n);
            bool ok = true;
            for (int i = 0; i < n; ++i) ok = ok && out[i] == a[i] + b[i];
            report(ok, name, n, grid, 0);
        }
    }
}
template <class Kernel>
static void columns(Kernel kernel, const char* name, int cols) {
    std::vector<float> x(32 * cols);
    for (int i = 0; i < 32 * cols; ++i) x[i] = float(i % 7) + 0.25f * (i % 5);
    const unsigned grid = 3, block = 128;
    std::vector<float> out(grid * block, NAN);
    launch(kernel, grid, block, (const float*)x.data(), out.data(), 32, cols);
    bool ok = true;
    for (unsigned i = 0; i < grid * block; ++i) {
        int lane = i % 32;
        double want = 0.0;  // 每个 lane 读第 lane 到 lane + 7 行（转一圈）的前 32 列
        for (int j = 0; j < 8; ++j)
            for (int c = 0; c < 32; ++c) want += x[((lane + j) % 32) * cols + c];
        ok = ok && std::fabs(out[i] - want) <= 1e-3 * std::fabs(want);
    }
    report(ok, name, cols, 0, 0);
}
int main() {
    transposes(k_naive::naive, "naive");
    transposes(k_mine::mine, "mine");
    transposes(k_padding::mine, "padding");
    transposes(k_swizzle::mine, "swizzle");
    adds(k_add_loop::add_loop, "add_loop");
    adds(k_add4::add4, "add4");
    columns(k_columns::columns, "columns", 32);
    columns(k_columns::columns, "columns", 33);
    columns(k_columns_xor::columns, "columns xor", 32);
    std::printf("RESULT %d %d\n", passes, failures);
    return failures != 0;
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {"k_naive": _hip("naive"), "k_mine": _hip("mine"), "k_add_loop": _hip("add_loop"),
               "k_add4": _hip("add4"), "k_columns": _hip("columns"),
               "k_columns_xor": _hip("columns").replace("constexpr int SWIZZLE = 0;", "constexpr int SWIZZLE = 1;")}
    assert "SWIZZLE = 1" in sources["k_columns_xor"]
    for name, (tile, write, read) in SOLUTIONS.items():
        sources[f"k_{name}"] = SOLUTION.format(tile=tile, write=write, read=read)
    program = HOST_SHIM + "".join(f"namespace {space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-3000:]
    passes = int(re.search(r"RESULT (\d+) 0", done.stdout).group(1))
    assert passes == 4 * 5 * 2 + 2 * 6 * 2 + 3  # 转置 4 个 × 5 种形状 × 2 种组数，加法 2 个 × 6 个长度 × 2，columns 3 次


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_widths_match_what_the_notebook_says(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    padding = SOLUTION.format(tile=SOLUTIONS["padding"][0], write=SOLUTIONS["padding"][1], read=SOLUTIONS["padding"][2])
    kernels = {name: _kernel(tmp_path / name, name, preset) for name, preset in
               (("add_loop", "binary_f32"), ("add4", "binary_f32"), ("columns", "thread_out_f32"),
                ("naive", "thread_out_f32"))}
    config = {"preset": "thread_out_f32", "entry": "mine", "architecture": "gfx1201", "grid_limit": None}
    kernels["padding"] = HIPKernel("mine", padding, object(), "test", tmp_path / "padding", 0.0, False, config)
    table = hg.widths(kernels).table
    # 动手第一段：add_loop 4 字节一条；add4 的循环里 16 字节一条，在路上的读是 4 倍
    assert table.loc["add_loop", "读显存"] == "4 字节 ×2" and table.loc["add4", "读显存"].startswith("16 字节 ×2")
    assert table.loc["add4", "在路上的读"] == 4 * table.loc["add_loop", "在路上的读"]
    # 动手第二段：columns 读 LDS 都是 4 字节一条（没有并成 ds_load_2addr），每组 4 份 tile、32 KB
    assert table.loc["columns", "读 LDS"] == "4 字节 ×32" and table.loc["columns", "LDS 字节"] == 32768
    # 挑战：naive 不用 LDS；每行多留一个的 tile 是 32 × 33 个 float
    assert table.loc["naive", "LDS 字节"] == 0 and table.loc["padding", "LDS 字节"] == 4224

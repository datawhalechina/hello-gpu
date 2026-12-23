"""试炼场副本「稀疏矩阵向量乘」「排序」（X-07）在没有 GPU 的机器上能验证的部分。

kernel 都从源头取：Notebook 源文件（notebooks/src/dungeon/*.md）里的 TODO 原样，副本页（docs/dungeon/*/index.md）题解里的
参考解；「改好的」是 TODO 原样照副本页第三级提示（答案）改出来的，所以提示写错了这里也会失败。

- 有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，为 gfx1201 真编一遍，核对正文说的：SpMV 改好的那一行是 __shfl_xor
  编成的 ds_bpermute_b32，参考解的长行记进 LDS（ds_add_rtn_u32）、用 block_sum 合；排序改好的跨 lane 是 ds_bpermute_b32，
  k、j 两层循环没有展开（汇编里只有 8 条）；排序的参考解 112 条 v_mov_b32_dpp（row_xmask:1、2、4、8）、8 条
  v_permlanex16_b32，不碰 LDS，一行读两条 global_load_b128；都没有 scratch。
- HIP 版原样编成 CPU 程序（g++ 加一个小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；一个 wave 的 32 个线程每换一次
  数都在一道 barrier 上交换，__shfl_xor、DPP 的 row_xmask、permlanex16 照 ISA 7.9 节取数；block_sum 用写法自带的那份），跑
  挑战的七种形状（大的换成同样形状、小一些的）：两道题的 TODO 原样都只有一行一个数的那种对；改好的和参考解七种都对，也没有
  写到输出外面。
- 装了 Triton 时，为 gfx1201 真编（不启动），核对 SpMV 的 tl.sum(acc, axis=1) 编成 DPP、循环的上界可以是 tl.max 算出来的；
  排序改好的 tl.gather 版是 288 条 ds_bpermute_b32，参考解 tl.sort 是 144 条 DPP、16 条 permlanex16，不碰 LDS；再在解释器里
  （CPU）跑七种形状。
真卡上的耗时、星级阈值留给 R-08。
"""

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

import hello_gpu as hg
from hello_gpu.hip import HIPKernel, _template

SOURCE = Path(__file__).resolve().parents[1] / "src"
REPO = Path(__file__).resolve().parents[3]
NOTEBOOKS = {"spmv": REPO / "notebooks" / "src" / "dungeon" / "spmv.md",
             "sort": REPO / "notebooks" / "src" / "dungeon" / "sort.md"}
PAGES = {"spmv": REPO / "docs" / "dungeon" / "spmv" / "index.md",
         "sort": REPO / "docs" / "dungeon" / "sort" / "index.md"}
PRESETS = {"spmv": "spmv_f32", "sort": "rows_f32"}
#: HIP 版 kernel 的名字（%%hip 的入口），Triton 版启动 kernel 的函数名。
ENTRIES = {"spmv": "spmv", "sort": "sort_rows"}

#: 副本页第三级提示（答案）给的改法：TODO 原样里的哪一行（或一段）换成什么。test_hint_answers_are_on_the_pages 核对
#: 页面上的答案写的正是这几处。
HIP_FIXES = {
    "spmv": [("// TODO：这一行的 g 个 lane 各有一部分和，要合成一个",
              "for (int d = g / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);")],
    "sort": [("float other = j < 32 ? v[r] : v[r ^ (j / 32)];",
              "float other = j < 32 ? __shfl_xor(v[r], j) : v[r ^ (j / 32)];")],
}
TRITON_FIXES = {
    "spmv": [("for t in range(0, G, G):", "for t in range(0, tl.max(end - start), G):")],
    "sort": [("other = v  # TODO：第 i 个数要和第 i ^ 2^t 个比：用 tl.gather 把它拿过来",
              "other = tl.gather(v, i ^ (1 << t), 0)")],
}


def _notebook_cells(problem: str, fence: str) -> list[str]:
    text = NOTEBOOKS[problem].read_text(encoding="utf-8")
    return re.findall(rf"```{fence}[^\n]*\n(.*?)```", text, re.S)


def _hip_todo(problem: str) -> str:
    """Notebook 里 TODO 原样的 %%hip 单元。"""
    (cell,) = _notebook_cells(problem, f"hip route=hip {ENTRIES[problem]} --preset {PRESETS[problem]}")
    return cell


def _fixed(source: str, fixes: list[tuple[str, str]]) -> str:
    """照答案改：每一处原样只出现一次，换成答案里的写法。"""
    for old, new in fixes:
        assert source.count(old) == 1, f"TODO 原样里找不到（或不止一处）：{old}"
        source = source.replace(old, new)
    return source


def _page_code(problem: str, fence: str) -> str:
    """副本页题解里的参考解：第一个 ```cpp（HIP）或带 @triton.jit 的 ```python（Triton）代码块。"""
    text = PAGES[problem].read_text(encoding="utf-8").split("<Solution>", 1)[1]
    return next(block for block in re.findall(rf"```{fence}\n(.*?)```", text, re.S)
                if fence == "cpp" or "@triton.jit" in block)


def test_hint_answers_are_on_the_pages():
    """页面第三级提示（答案）写的改法，和这里用来改 TODO 原样的是同一份（空白不算）。"""
    for problem in ("spmv", "sort"):
        page = PAGES[problem].read_text(encoding="utf-8")
        answer = re.sub(r"\s+", "", re.search(r"answer: '(.*?)',\n", page).group(1))
        for _, new in HIP_FIXES[problem] + TRITON_FIXES[problem]:
            assert re.sub(r"\s+", "", new) in answer, (problem, new)


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home() -> str | None:
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


def _kernel(tmp_path, problem: str, name: str, source: str) -> HIPKernel:
    config = {"preset": PRESETS[problem], "entry": ENTRIES[problem], "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source, object(), "test", tmp_path / name, 0.0, False, config)


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_matches_what_the_pages_say(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    kernels = {}
    for problem in ("spmv", "sort"):
        kernels[f"{problem}_todo"] = _kernel(tmp_path, problem, f"{problem}_todo", _hip_todo(problem))
        kernels[f"{problem}_fixed"] = _kernel(tmp_path, problem, f"{problem}_fixed",
                                              _fixed(_hip_todo(problem), HIP_FIXES[problem]))
        kernels[f"{problem}_solution"] = _kernel(tmp_path, problem, f"{problem}_solution", _page_code(problem, "cpp"))
    moves = hg.exchanges(kernels)
    table = moves.table
    # SpMV：TODO 原样不换数；改好的那一行是一条 ds_bpermute_b32（__shfl_xor，循环没展开）
    assert table.loc["spmv_todo", ["dpp", "permlane", "crossbar", "lds"]].sum() == 0
    fixed = hg.isa(kernels["spmv_fixed"], listing=False).line("for (int d = g / 2").table
    assert list(fixed["op"]).count("ds_bpermute_b32") == 1
    # SpMV 的参考解：长行记进 LDS（原子地数一数）、整组读完用 block_sum 合（先在 wave 内交换，再经 LDS）
    solution = hg.isa(kernels["spmv_solution"], listing=False)
    assert "ds_add_rtn_u32" in set(solution.line("longs[atomicAdd(&count, 1)] = row;").table["op"])
    assert table.loc["spmv_solution", "crossbar"] > 0 and table.loc["spmv_solution", "barrier"] >= 2
    # 排序：改好的跨 lane 是 ds_bpermute_b32；k、j 两层循环编译器没展开，汇编里只有一份（8 个寄存器各一条）
    assert table.loc["sort_todo", "crossbar"] == 0
    assert table.loc["sort_fixed", ["crossbar", "dpp", "permlane"]].tolist() == [8, 0, 0]
    # 排序的参考解：一个 lane 8 个挨着的数，15 步跨 lane：112 条 DPP（row_xmask:1、2、4、8）、8 条 permlanex16，不碰 LDS
    assert table.loc["sort_solution", ["dpp", "permlane", "crossbar", "lds", "barrier"]].tolist() == [112, 8, 0, 0, 0]
    dpp = moves.instructions["sort_solution"].query("`class` == 'dpp'")
    assert set(dpp["op"]) == {"v_mov_b32_dpp"}
    assert dpp["control"].value_counts().to_dict() == {"row_xmask:1": 40, "row_xmask:2": 32, "row_xmask:4": 24,
                                                       "row_xmask:8": 16}
    # 一行正好 256 个时，一个 lane 读 8 个挨着的数是两条 16 字节的读；permlanex16 按位传 float，没有转成整数的 v_cvt
    sort_isa = hg.isa(kernels["sort_solution"], listing=False)
    assert list(sort_isa.line("float4 a = ").table["op"]).count("global_load_b128") == 2
    assert not re.search(r"v_cvt_[iu]32_f32", moves.isas["sort_solution"].assembly)
    # 参考解一千四百多条指令（页面的说法）
    assert 1400 <= len(sort_isa.table) < 1500
    blocks = {"spmv_todo": 128, "spmv_fixed": 128, "spmv_solution": 256, "sort_todo": 32, "sort_fixed": 32,
              "sort_solution": 32}
    for name, kernel in kernels.items():
        assert hg.occupancy(kernel, block=blocks[name]).scratch == 0, name


# ---------------------------------------------------------------- HIP 版：编成 CPU 程序跑

#: 在 CPU 上跑 HIP kernel 的小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；一次启动起 block 个线程，组按 blockIdx.x
#: 的顺序一个一个跑，__shared__ 是函数里的 static。一个 wave 的 32 个线程每换一次数，都把自己的数放进一格、在这个 wave 的
#: barrier 上等齐，再去读来源 lane 的那一格：__shfl_xor 照 HIP 头文件（amd_warp_functions.h）的下标，DPP 的 row_xmask 和
#: permlanex16 照 ISA 7.9 节。只够跑这两道题的 kernel，不是 HIP 的实现。
HOST_SHIM = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>
struct uint3 { unsigned x = 0, y = 0, z = 0; };
thread_local uint3 threadIdx, blockIdx;
uint3 blockDim, gridDim;
constexpr int warpSize = 32;
static std::barrier<>* block_barrier = nullptr;
static std::vector<std::unique_ptr<std::barrier<>>> wave_barriers;
static std::vector<unsigned> lane_slots;
inline void __syncthreads() { block_barrier->arrive_and_wait(); }
#define __global__
#define __device__
#define __shared__ static
struct float4 { float x, y, z, w; };
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
template <class T> T lane_read(T value, int source) {
    static_assert(sizeof(T) == 4);
    unsigned wave = threadIdx.x / 32, bits;
    std::memcpy(&bits, &value, 4);
    lane_slots[threadIdx.x] = bits;
    wave_barriers[wave]->arrive_and_wait();
    T got;
    std::memcpy(&got, &lane_slots[wave * 32 + source], 4);
    wave_barriers[wave]->arrive_and_wait();
    return got;
}
inline int lane_id() { return threadIdx.x % 32; }
template <class T> T __shfl_xor(T v, int mask, int width = 32) {
    int self = lane_id(), index = self ^ mask;
    if (index >= ((self + width) & ~(width - 1))) index = self;
    return lane_read(v, index);
}
template <class T> T dpp_update(T old, T src, int ctrl, int row_mask, int bank_mask, bool bound_ctrl) {
    if (ctrl < 0x160 || ctrl > 0x16F || row_mask != 0xf || bank_mask != 0xf) std::abort();  // 只认 row_xmask
    int self = lane_id();
    return lane_read(src, (self & ~15) | ((self & 15) ^ (ctrl - 0x160)));  // 同一行 16 个 lane 里的 lane ^ k，总取得到
}
inline unsigned permlanex16(unsigned old, unsigned src, unsigned lo, unsigned hi, bool fi, bool bc) {
    int self = lane_id(), in = self & 15, other = (self & 16) ^ 16;
    unsigned select = in < 8 ? (lo >> (4 * in)) & 15 : (hi >> (4 * (in - 8))) & 15;
    return lane_read(src, other + int(select));
}
#define __builtin_amdgcn_update_dpp dpp_update
#define __builtin_amdgcn_permlanex16 permlanex16
template <class Body>
void run_grid(unsigned grid, unsigned block, Body body) {
    gridDim = {grid, 1, 1};
    blockDim = {block, 1, 1};
    lane_slots.assign(block, 0);
    std::barrier<> barrier(block);
    block_barrier = &barrier;
    wave_barriers.clear();
    for (unsigned w = 0; 32 * w < block; ++w) wave_barriers.push_back(std::make_unique<std::barrier<>>(32));
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < block; ++t)
        threads.emplace_back([=, &barrier] {
            threadIdx = {t, 0, 0};
            for (unsigned b = 0; b < grid; ++b) {
                blockIdx = {b, 0, 0};
                body();
                barrier.arrive_and_wait();
            }
        });
    for (auto& thread : threads) thread.join();
}
"""

HOST_MAIN = r"""
constexpr int GUARD = 64;  // 输出前后各留 64 个 NaN：写到外面就不是 NaN 了
static double worst = 0.0;  // SpMV：误差 ÷ (atol + rtol × |参考答案|) 最大是多少
template <class Kernel>
static bool run_sort(Kernel kernel, int rows, int cols) {
    std::mt19937 random(rows * 31 + cols);
    std::normal_distribution<float> normal;
    std::vector<float> x(size_t(rows) * cols), out(size_t(rows) * cols + 2 * GUARD, NAN);
    for (auto& v : x) v = normal(random);
    float* o = out.data() + GUARD;
    run_grid(rows, 32, [&] { kernel(x.data(), o, rows, cols); });
    bool ok = true;
    for (int g = 0; g < GUARD; ++g) ok = ok && std::isnan(out[g]) && std::isnan(o[size_t(rows) * cols + g]);
    for (int r = 0; r < rows; ++r) {
        std::vector<float> want(x.begin() + size_t(r) * cols, x.begin() + size_t(r + 1) * cols);
        std::sort(want.begin(), want.end());
        for (int c = 0; c < cols; ++c) ok = ok && o[size_t(r) * cols + c] == want[c];  // 排序只挪动数：逐位相同
    }
    return ok;
}
template <class Kernel>
static bool run_spmv(Kernel kernel, int bm, unsigned block, int rows, int cols) {
    // 同 Notebook 的校验：随机矩阵里绝对值大于 2 的留下，第 0、64、128……行整行留下
    std::mt19937 random(rows * 131 + cols);
    std::normal_distribution<float> normal;
    std::vector<float> x(cols), val, y(rows + 2 * GUARD, NAN);
    std::vector<int> row_ptr{0}, col;
    std::vector<double> want;
    for (auto& v : x) v = normal(random);
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int c = 0; c < cols; ++c) {
            float a = normal(random);
            if (std::fabs(a) > 2.0f || r % 64 == 0) { col.push_back(c); val.push_back(a); sum += double(a) * x[c]; }
        }
        row_ptr.push_back(int(col.size()));
        want.push_back(sum);
    }
    float* o = y.data() + GUARD;
    run_grid((rows + bm - 1) / bm, block, [&] { kernel(row_ptr.data(), col.data(), val.data(), x.data(), o, rows, cols); });
    bool ok = true;
    for (int g = 0; g < GUARD; ++g) ok = ok && std::isnan(y[g]) && std::isnan(o[rows + g]);
    for (int r = 0; r < rows; ++r) {
        double err = std::fabs(o[r] - want[r]) / (1e-3 + 1e-4 * std::fabs(want[r]));
        if (!(err <= 1.0)) ok = false;
        else worst = std::max(worst, err);
    }
    return ok;
}
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // 挑战的七种形状；行多的几种换成同样形状、行少一些的（一组的线程是真线程，跑得慢）
    const int sort_cases[][2] = {{1, 1}, {40, 3}, {7, 31}, {33, 32}, {16, 100}, {30, 255}, {20, 256}};
    for (int i = 0; i < 7; ++i) {
        const int* s = sort_cases[i];
        std::printf("sort todo %d %d\n", i, run_sort(k_sort_todo::sort_rows, s[0], s[1]));
        std::printf("sort fixed %d %d\n", i, run_sort(k_sort_fixed::sort_rows, s[0], s[1]));
        std::printf("sort solution %d %d\n", i, run_sort(k_sort_solution::sort_rows, s[0], s[1]));
    }
    // 一行十万个数的那种换成一行 3000 个，2049 × 4097 换成 130 × 700：长行都比一组的线程多
    const int spmv_cases[][2] = {{1, 1}, {1, 3000}, {300, 3}, {33, 65}, {200, 1000}, {130, 700}, {2000, 7}};
    for (int i = 0; i < 7; ++i) {
        const int* s = spmv_cases[i];
        std::printf("spmv todo %d %d\n", i, run_spmv(k_spmv_todo::spmv, k_spmv_todo::BM, 128, s[0], s[1]));
        std::printf("spmv fixed %d %d\n", i, run_spmv(k_spmv_fixed::spmv, k_spmv_fixed::BM, 128, s[0], s[1]));
        std::printf("spmv solution %d %d\n", i, run_spmv(k_spmv_solution::spmv, k_spmv_solution::BM, 256, s[0], s[1]));
    }
    std::printf("WORST %.6f\n", worst);
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    # block_sum 用 spmv_f32 写法自带的那份（templates/rows_f32_helpers.hip）
    helpers = _template("rows_f32_helpers.hip")
    sources = {}
    for problem in ("spmv", "sort"):
        sources[f"{problem}_todo"] = _hip_todo(problem)
        sources[f"{problem}_fixed"] = _fixed(_hip_todo(problem), HIP_FIXES[problem])
        sources[f"{problem}_solution"] = _page_code(problem, "cpp")
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{helpers}\n{code}\n}}\n" for space, code in sources.items())
    (tmp_path / "kernels.cpp").write_text(program + HOST_MAIN, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", "-w", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:]
    passed = {}
    for problem, version, case, ok in re.findall(r"^(spmv|sort) (todo|fixed|solution) (\d) (\d)$", done.stdout, re.M):
        passed.setdefault((problem, version), set()).update({int(case)} if ok == "1" else set())
    # TODO 原样：只有一行一个数的那种碰巧对（SpMV：g 个 lane 里只有 lane 0 那一份；排序：跨 lane 的几步没比）
    for problem in ("spmv", "sort"):
        assert passed[(problem, "todo")] == {0}, problem
        assert passed[(problem, "fixed")] == set(range(7)), problem
        assert passed[(problem, "solution")] == set(range(7)), problem
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.1  # 误差离 atol = 1e-3、rtol = 1e-4 还远


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编，再在解释器里跑

#: Notebook 里启动 Triton kernel 的函数名。
LAUNCHERS = {"spmv": "def spmv(", "sort": "def sort_rows("}


def _triton_module(problem: str, version: str) -> str:
    """Notebook 的 Triton kernel 和启动它的函数；version 是 todo（原样）、fixed（照答案改好）或 solution（页面的参考解）。"""
    kernel, launcher = (cell for cell in _notebook_cells(problem, "python route=triton")
                        if "@triton.jit" in cell or cell.startswith(LAUNCHERS[problem]))
    if version == "fixed":
        kernel = _fixed(kernel, TRITON_FIXES[problem])
    elif version == "solution":
        kernel = _page_code(problem, "python")
    return "import torch\nimport triton\nimport triton.language as tl\n\n" + kernel + "\n\n" + launcher


TRITON_COMPILE = '''\
import contextlib
import io
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
import spmv_todo, spmv_fixed, spmv_solution, sort_fixed, sort_solution

TYPES = {"row_ptr": "*i32", "col": "*i32", "val": "*fp32", "x": "*fp32", "y": "*fp32", "x_ptr": "*fp32", "out_ptr": "*fp32"}


def build(fn, constexprs, num_warps):
    """像真启动时一样特化：指针的地址是 16 的倍数，整数参数当 16 的倍数。"""
    names = list(fn.arg_names)
    signature = {name: "constexpr" if name in constexprs else TYPES.get(name, "i32") for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name in TYPES else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps, "num_stages": 1})


kernels = {"spmv_todo": build(spmv_todo.spmv_kernel, {"BM": 64, "G": 8}, 4),
           "spmv_fixed": build(spmv_fixed.spmv_kernel, {"BM": 64, "G": 8}, 4),
           "spmv_solution": build(spmv_solution.spmv_kernel, {"BM": 64, "G": 8, "LONG": 128}, 4),
           "sort_fixed": build(sort_fixed.sort_kernel, {"BLOCK": 256, "LOG": 8}, 1),
           "sort_solution": build(sort_solution.sort_kernel, {"BLOCK": 256, "LOG": 8}, 1)}
with contextlib.redirect_stdout(io.StringIO()):
    occupancy = hg.occupancy(kernels)
    moves = hg.exchanges(kernels)
    sums = sorted(set(hg.isa(kernels["spmv_fixed"], listing=False).line("tl.sum(acc, axis=1)").table["text"]))
result = {name: {"scratch": occupancy[name].scratch, **{key: int(value) for key, value in moves.table.loc[name].items()}}
          for name in kernels}
result["spmv_fixed_sum"] = [text for text in sums if "_dpp" in text]
print("RESULT " + json.dumps(result))
'''


TRITON_INTERPRET = '''\
import json

import torch

import spmv_todo, spmv_fixed, spmv_solution, sort_todo, sort_fixed, sort_solution

torch.manual_seed(0)


def kept(a):  # 同 Notebook：绝对值大于 2 的留下；第 0、64、128……行整行留下
    keep = (a.abs() > 2) | (torch.arange(a.shape[0]) % 64 == 0)[:, None]
    return torch.where(keep, a, 0.0)


# 挑战的七种形状；大的换成同样形状、小一些的：解释器里一个 program 一个 program 地跑
spmv_shapes = [(1, 1), (1, 3000), (1000, 3), (33, 65), (200, 1000), (130, 700), (5000, 7)]
sort_shapes = [(1, 1), (40, 3), (7, 31), (33, 32), (16, 100), (30, 255), (20, 256)]
result = {}
for name, module in (("todo", spmv_todo), ("fixed", spmv_fixed), ("solution", spmv_solution)):
    passed = []
    for rows, cols in spmv_shapes:
        a, x = torch.randn(rows, cols), torch.randn(cols)
        s = kept(a).to_sparse_csr()
        out = torch.full((rows,), float("nan"))
        module.spmv(s.crow_indices().int(), s.col_indices().int(), s.values(), x, out=out, BM=64, G=8)
        want = (kept(a).double() @ x.double()).float()
        passed.append(bool(torch.isclose(out.double(), want.double(), rtol=1e-4, atol=1e-3).all()))
    result["spmv " + name] = passed
for name, module in (("todo", sort_todo), ("fixed", sort_fixed), ("solution", sort_solution)):
    passed = []
    for rows, cols in sort_shapes:
        x = torch.randn(rows, cols)
        out = torch.full_like(x, float("nan"))
        module.sort_rows(x, out=out)
        passed.append(torch.equal(out, torch.sort(x, dim=1).values))
    result["sort " + name] = passed
print("RESULT " + json.dumps(result))
'''


def _run_triton(tmp_path, script: str, *, interpret: bool) -> dict:
    """在子进程里跑：这个进程不 import triton（别的单测用解释器，见 test_assembly_triton.py 的说明）。"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    for problem in ("spmv", "sort"):
        for version in ("todo", "fixed", "solution"):
            (tmp_path / f"{problem}_{version}.py").write_text(_triton_module(problem, version), encoding="utf-8")
    (tmp_path / "run.py").write_text(script, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SOURCE), str(tmp_path), env.get("PYTHONPATH")]))
    env["TRITON_CACHE_DIR"] = str(tmp_path / "cache")
    env["MPLBACKEND"] = "Agg"
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    done = subprocess.run([sys.executable, str(tmp_path / "run.py")], capture_output=True, text=True, timeout=1800,
                          env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT ")).removeprefix("RESULT "))


def test_triton_kernels_compile_to_the_exchanges_the_pages_name(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    # SpMV：一行 G 格用 tl.sum 合，编成 DPP 的 row_xmask（G = 8：异或 4、2、1）；循环上界可以是 tl.max 算出来的
    assert result.pop("spmv_fixed_sum")
    assert result["spmv_fixed"]["dpp"] > 0
    # 排序：tl.gather 每一步每个数一条 ds_bpermute_b32（36 步 × 8 个）；tl.sort 只有 DPP 和 permlanex16
    assert result["sort_fixed"]["crossbar"] == 288
    assert {key: result["sort_solution"][key] for key in ("dpp", "permlane", "crossbar", "lds", "barrier")} == \
        {"dpp": 144, "permlane": 16, "crossbar": 0, "lds": 0, "barrier": 0}
    assert all(item["scratch"] == 0 for item in result.values())


def test_triton_kernels_are_right_for_the_challenge_shapes_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    # SpMV 的 TODO 原样：一行只读前 G = 8 个，每行都不超过 8 个的三种（一个数、3 个、7 个一行）碰巧对
    assert result["spmv todo"] == [True, False, True, False, False, False, True]
    # 排序的 TODO 原样：每一步拿的都是自己，只有一行一个数的那种对
    assert result["sort todo"] == [True] + [False] * 6
    for name in ("spmv fixed", "spmv solution", "sort fixed", "sort solution"):
        assert result[name] == [True] * 7, name

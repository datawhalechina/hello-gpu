"""3-8 GEMM 二（矩阵核心）在没有 GPU 的机器上能验证的部分，顺带核对 Notebook 里 kernel 的写法。

- hg.fragments、hg.formats、hg.blas、hg.tiles(dtype=) 是 Python：按 ISA 7.12.2 节的排法读回 D 的位置，排错了、写重了说得出
  哪里不对；几种格式在 CPU 上各乘一遍，尾数越短误差越大，PyTorch 乘不了的格式记下原因；换矩阵库以后换回原来的设置。
- 有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，Notebook 的 HIP kernel 为 gfx1201 真编一遍，核对正文说的：
  A 的一行一条 global_load_b128、B 的一列 8 条 2 字节的读，一条 v_wmma_f32_16x16x16_f16；wmma_lds 每圈 4 条
  ds_load_b128、4 条 WMMA，B 凑齐 8 个数一条 ds_store_b128，LDS 4 KB；都没有 scratch。
- Notebook 的 HIP kernel 原样编成 CPU 程序（g++ 加一个小的 HIP 外壳：一组的线程是真线程，__syncthreads 是 std::barrier，
  WMMA 是一个 wave 的 32 个线程碰头、按 ISA 7.12.2 节的排法各算自己那 8 个数）：one_wmma 写出来的数交给 hg.fragments，
  和 ISA 的表一样；wmma_naive、wmma_lds 在整数矩阵上逐位相同；一种参考解法挑战的七种形状都对（最大的一种换成
  同样都不是块的整数倍、小一些的），mine 的骨架小的几种都对；误差离 atol = 1e-2、rtol = 2e-3 还远。没有 g++ 时跳过。
- 装了 Triton 时，Notebook 的 Triton kernel 用 Triton 自己的编译器为 gfx1201 真编（不启动、不要 GPU），核对 tl.dot 编成
  v_wmma_f32_16x16x16_f16、TTGIR 的布局、A、B 怎么进寄存器，BF16、FP8、BF8 各是哪条 WMMA；再在 Triton 解释器里（CPU）跑
  挑战的七种形状（两种大的换成同样形状、小一些的），核对 matmul_kernel 算得对。
真卡上的耗时、星级阈值、PyTorch 在这张卡上能乘哪几种格式留给 R-08。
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
import torch

import hello_gpu as hg
from hello_gpu import matrix
from hello_gpu.hip import HIPKernel
from hello_gpu.matrix import isa_place

SOURCE = Path(__file__).resolve().parents[1] / "src"
NOTEBOOK = Path(__file__).resolve().parents[2] / "src" / "trial" / "gemm-matrix-cores.md"


def _cells(lang: str, route: str) -> list[str]:
    """Notebook 源文件里 ```<lang> route=<route> …``` 围栏里的代码，按出现的顺序。"""
    text = NOTEBOOK.read_text(encoding="utf-8")
    return re.findall(rf"```{lang} route={route}[^\n]*\n(.*?)```", text, re.S)


def _hip(name: str) -> str:
    """HIP 版定义 __global__ void name(…) 的那个单元。"""
    return next(cell for cell in _cells("hip", "hip") if re.search(rf"__global__ void {name}\(", cell))


def _triton_kernels() -> str:
    """Triton 版定义 matmul_kernel 和启动它的 matmul 的两个单元。"""
    return "\n\n".join(cell for cell in _cells("python", "triton")
                       if "@triton.jit" in cell or cell.startswith("def matmul("))


# ---------------------------------------------------------------- hg.fragments

def _held(place=isa_place) -> torch.Tensor:
    """A 是单位矩阵、B 的第 r 行第 c 列是 16r + c 时，每个 lane 原样写出来的 8 个数（按 place 排）。"""
    held = torch.full((32, 8), -1.0)
    for row in range(16):
        for col in range(16):
            lane, vgpr = place(row, col)
            held[lane, vgpr] = 16 * row + col
    return held


def test_fragments_read_the_isa_layout_back(capsys):
    result = hg.fragments(_held().half(), plot=False)
    assert result.matches_isa
    assert result.lane.loc[0, 5] == 5 and result.lane.loc[8, 5] == 21 and result.lane.loc[15, 15] == 31
    assert result.vgpr.loc[3, 0] == 3 and result.vgpr.loc[11, 7] == 3
    out = capsys.readouterr().out
    assert "和 ISA 7.12.2 节的表一样" in out and "lane 0–15 拿着上 8 行" in out


def test_fragments_say_which_element_sits_in_the_wrong_lane(capsys):
    # A 的第 0 行、第 1 行放反了 lane：D 的上 8 行里第 0、1 列换了个 lane
    swapped = _held()
    swapped[[0, 1]] = swapped[[1, 0]]
    result = hg.fragments(swapped.tolist(), plot=False)
    assert not result.matches_isa and result.lane.loc[0, 0] == 1
    assert "16 个数的位置不同，例如 D[0][0] 在 lane 1 的第 0 个，表上是 lane 0 的第 0 个" in capsys.readouterr().out


@pytest.mark.parametrize("change,message", [
    (lambda held: held.view(-1)[:200], "256 个数，现在是 200 个"),
    (lambda held: held.index_put_((torch.tensor(3), torch.tensor(2)), torch.tensor(256.0)), "lane 3 的第 2 个数是 256"),
    (lambda held: held.index_put_((torch.tensor(0), torch.tensor(0)), torch.tensor(0.5)), "0 到 255 的整数"),
    (lambda held: held.index_put_((torch.tensor(0), torch.tensor(1)), torch.tensor(0.0)), r"D\[0\]\[0\] 出现了 2 次"),
])
def test_bad_fragments_say_what_went_wrong(change, message):
    with pytest.raises(ValueError, match=message):
        hg.fragments(change(_held()), plot=False)


def test_fragments_plot_one_cell_per_element():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    hg.fragments(_held())
    axes = plt.gcf().axes[0]
    assert len(axes.texts) == 256 and axes.texts[0].get_text() == "0\nv0"
    plt.close("all")


# ---------------------------------------------------------------- hg.formats

def test_formats_lose_precision_with_shorter_mantissas(capsys):
    torch.manual_seed(0)
    a, b = torch.randn(64, 128), torch.randn(128, 32)
    result = hg.formats(a, b, warmup=1, repeat=2, plot=False)
    table = result.table
    assert list(table.index) == ["FP32", "FP16", "BF16", "FP8", "BF8", "INT8"]
    if table["reason"].notna().any():  # 这版 PyTorch 在 CPU 上乘不了的，只查乘出来的那些
        pytest.skip(f"CPU 上乘不了：{dict(table['reason'].dropna())}")
    errors = table["error"]
    # 尾数 23、10、7、3、2 位：越短误差越大
    assert errors["FP32"] < 1e-6 < errors["FP16"] < errors["BF16"] < errors["FP8"] < errors["BF8"] < 0.2
    assert errors["INT8"] < 0.05  # 按最大的数缩放到 127：整数的台阶是最大的数的 1/127
    assert table.loc["FP16", "max"] == 65504 and table.loc["FP8", "max"] == 448 and table.loc["INT8", "max"] == 127
    assert table.loc["FP32", "speedup"] == 1.0 and (table["tflops"] > 0).all()
    out = capsys.readouterr().out
    assert "A 是 64 × 128，B 是 128 × 32" in out and "1·5·10" in out and "TOPS" in out


def test_formats_record_what_pytorch_cannot_multiply(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise RuntimeError("_int_mm: not supported on this device\nsecond line")

    monkeypatch.setattr(torch, "_int_mm", refuse)
    result = hg.formats(torch.randn(32, 16), torch.randn(16, 8), kinds=["FP32", "INT8"], warmup=1, repeat=2, plot=False)
    row = result.table.loc["INT8"]
    assert row["reason"] == "RuntimeError: _int_mm: not supported on this device"
    assert row["median_ms"] != row["median_ms"]  # nan：乘不了就不计时
    out = capsys.readouterr().out
    assert "不支持" in out and "INT8：PyTorch 在这里乘不了（RuntimeError: _int_mm: not supported on this device）" in out


@pytest.mark.parametrize("a,b,options,error,message", [
    (torch.randn(4, 3), torch.randn(4, 3), {}, ValueError, "M × K"),
    (torch.randn(4, 3).half(), torch.randn(3, 2).half(), {}, ValueError, "FP32"),
    (torch.randn(4, 3), torch.randn(3, 2), {"kinds": ["FP4"]}, ValueError, "FP4"),
    (torch.randn(4, 3), torch.randn(3, 2), {"kinds": []}, ValueError, "至少一种"),
    (torch.randn(4, 3), torch.randn(3, 2), {"plot": "yes"}, TypeError, "plot 只能写"),
    ([1.0], torch.randn(3, 2), {}, TypeError, "torch.Tensor"),
])
def test_bad_formats_say_what_to_write(a, b, options, error, message):
    with pytest.raises(error, match=message):
        hg.formats(a, b, **options)


# ---------------------------------------------------------------- hg.blas

class _Backend:
    def __init__(self, name):
        self.name = name


def _fake_preference(monkeypatch, *, hipblaslt: bool = True):
    """假的 torch.backends.cuda.preferred_blas_library：hipblaslt=False 时像 PyTorch 在不支持的卡上那样退回 rocBLAS。"""
    state = {"now": _Backend("Cublas"), "set": []}

    def preference(backend=None):
        if backend is not None:
            state["set"].append(backend if isinstance(backend, str) else backend.name)
            name = backend.name if isinstance(backend, _Backend) else {"cublas": "Cublas", "cublaslt": "Cublaslt",
                                                                        "default": "Cublaslt"}[backend]
            state["now"] = _Backend("Cublas" if name == "Cublaslt" and not hipblaslt else name)
        return state["now"]

    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", preference)
    monkeypatch.setattr(matrix, "_require_gpu", lambda caller: None)
    return state


def test_blas_switches_the_library_and_puts_it_back(monkeypatch, capsys):
    state = _fake_preference(monkeypatch)
    with hg.blas("hipblaslt") as used:
        assert used == "hipBLASLt" and state["now"].name == "Cublaslt"
    assert state["now"].name == "Cublas" and state["set"] == ["cublaslt", "Cublas"]
    with pytest.raises(KeyError):
        with hg.blas("rocblas"):
            raise KeyError("出错了也换回去")
    assert state["now"].name == "Cublas"
    assert "torch.mm 用 hipBLASLt" in capsys.readouterr().out


def test_blas_says_when_pytorch_falls_back_to_rocblas(monkeypatch, capsys):
    _fake_preference(monkeypatch, hipblaslt=False)
    with hg.blas("hipblaslt") as used:
        assert used == "rocBLAS"
    assert "要的是 hipBLASLt，PyTorch 在这张卡上退回了 rocBLAS" in capsys.readouterr().out
    with pytest.raises(ValueError, match="rocblas、hipblaslt、default"):
        with hg.blas("cublas"):
            pass


def test_loaded_finds_the_library_file_the_process_mapped():
    maps = ("7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/libc.so.6\n"
            "7f02-7f03 r-xp 00000000 08:01 2 /opt/rocm-7.0.0/lib/libhipblaslt.so.1.0.70000\n"
            "7f04-7f05 r-xp 00000000 08:01 3 /venv/torch/lib/librocblas-5d1f2e3a.so.5\n"
            "7f06-7f07 rw-p 00000000 00:00 0\n")
    assert matrix._loaded("libhipblaslt", maps) == "/opt/rocm-7.0.0/lib/libhipblaslt.so.1.0.70000"
    assert matrix._loaded("librocblas", maps) == "/venv/torch/lib/librocblas-5d1f2e3a.so.5"
    assert matrix._loaded("librocsolver", maps) is None


# ---------------------------------------------------------------- hg.tiles：FP16 每个数 2 字节

def test_tiles_count_two_bytes_for_fp16(capsys):
    plans = {"16×16": dict(BM=16, BN=16, BK=16, threads=32), "64×64": dict(BM=64, BN=64, BK=16, threads=128)}
    half = hg.tiles(plans, M=2048, N=2048, K=2048, cus=64, dtype=torch.float16, plot=False).table
    single = hg.tiles(plans, M=2048, N=2048, K=2048, cus=64, plot=False).table
    assert list(half["intensity"]) == [8, 32] and list(single["intensity"]) == [4, 16]  # 2·BM·BN ÷ (s·(BM + BN))
    assert list(half["lds"]) == [1024, 4096] and list(half["read_bytes"] * 2) == list(single["read_bytes"])
    assert list(half["read_times"]) == list(single["read_times"]) == [128, 32]
    assert "（FP16，每个数 2 字节）" in capsys.readouterr().out
    with pytest.raises(TypeError, match="浮点类型"):
        hg.tiles(plans, M=64, N=64, K=64, dtype=torch.int8)


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


def _kernel(tmp_path, name, source=None, entry=None):
    entry = entry or name
    config = {"preset": "matmul_f16", "entry": entry, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source or _hip(entry), object(), "test", tmp_path / name, 0.0, False, config)


#: 挑战的一种参考解法（Notebook 里不给，读者自己写）：一组 4 个 wave 算 64 × 64，每个 wave 2 × 2 块 WMMA，
#: 经过 LDS；读 A、B 时一个一个地读、出界的放 0，写 C 出界的不写。参考机器上大矩阵、长矩阵都只有 torch.mm 的 0.14，
#: 拿不到 ★2（R-08 档案 trial-gemm-matrix-cores/hip 末尾附加的表）；三颗星的写法见那条档案的「mine（参考解）」。
SOLUTION = """\
constexpr int BM = 64; constexpr int BN = 64;
__global__ void mine(const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {
    __shared__ half8 as[64][2], bs[64][2];
    int t = threadIdx.x, i = t % 16, h = t / 16 % 2, wm = t / 64 * 32, wn = t / 32 % 2 * 32;
    int row0 = blockIdx.y * 64, col0 = blockIdx.x * 64; float8 acc[4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        int r = row0 + t / 2, ka = k0 + 8 * (t % 2), n = col0 + t % 64, kb = k0 + 8 * (t / 64);
        half8 va, vb;
        for (int e = 0; e < 8; ++e) {
            va[e] = r < M && ka + e < K ? a[r * K + ka + e] : (_Float16)0;
            vb[e] = n < N && kb + e < K ? b[(kb + e) * N + n] : (_Float16)0;
        }
        as[t / 2][t % 2] = va; bs[t % 64][t / 64] = vb;
        __syncthreads();
        for (int x = 0; x < 4; ++x)
            acc[x] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as[wm + x / 2 * 16 + i][h], bs[wn + x % 2 * 16 + i][h], acc[x]);
        __syncthreads();
    }
    for (int x = 0; x < 32; ++x) {
        int r = row0 + wm + x / 16 * 16 + 8 * h + x % 8, cc = col0 + wn + x / 8 % 2 * 16 + i;
        if (r < M && cc < N) c[r * N + cc] = acc[x / 8][x % 8];
    }
}
"""


def _ops(isa, line: str) -> list[str]:
    return list(isa.line(line).table["op"])


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_matches_what_the_notebook_says(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    two_bytes = {"global_load_d16_b16", "global_load_d16_hi_b16"}
    # 动手第一段：A 的一行一条 global_load_b128；B 的一列 8 条 2 字节的读；一条 WMMA，C 是常数 0
    one = hg.isa(_kernel(tmp_path, "one_wmma"), listing=False)
    assert _ops(one, "af[e] = a").count("global_load_b128") == 1
    loads = [op for op in _ops(one, "bf[e] = b") if op.startswith("global_load")]
    assert len(loads) == 8 and set(loads) == two_bytes
    wmma = one.line("acc = __builtin").table
    assert list(wmma[wmma["op"].str.startswith("v_wmma")]["op"]) == ["v_wmma_f32_16x16x16_f16"]
    assert wmma[wmma["op"].str.startswith("v_wmma")]["text"].iloc[0].rstrip().endswith(" 0")
    # 动手第三段：wmma_naive 同样的读；wmma_lds 每圈 4 条 ds_load_b128、4 条 WMMA，B 凑齐 8 个数一条 ds_store_b128
    naive = hg.isa(_kernel(tmp_path, "wmma_naive"), listing=False)
    assert _ops(naive, "half8 af =").count("global_load_b128") == 1
    assert {op for op in _ops(naive, "bf[e] = b") if op.startswith("global_load")} == two_bytes
    lds = hg.isa(_kernel(tmp_path, "wmma_lds"), listing=False)
    stored, computed = _ops(lds, "bs[t % 64]"), _ops(lds, "acc[x] = __builtin")
    assert stored.count("ds_store_b128") == 1 and {op for op in stored if op.startswith("global_load")} == two_bytes
    assert computed.count("ds_load_b128") == 4 and computed.count("v_wmma_f32_16x16x16_f16") == 4
    assert _ops(lds, "as[t / 2]").count("global_load_b128") == 1
    resources = {name: hg.occupancy(_kernel(tmp_path, name), block=block)
                 for name, block in (("wmma_naive", 32), ("wmma_lds", 128), ("mine", 32))}
    assert resources["wmma_lds"].lds == 4096 and resources["wmma_naive"].lds == 0
    assert all(result.scratch == 0 for result in resources.values())
    # 挑战：参考解法编得过，没有 scratch
    assert hg.occupancy(_kernel(tmp_path, "solution", SOLUTION, entry="mine"), block=128).scratch == 0


# ---------------------------------------------------------------- Notebook 的 HIP kernel：编成 CPU 程序跑

#: 在 CPU 上跑 matmul_f16 写法的 HIP kernel 的小外壳（同 test_gemm.py 的，多了 WMMA）：一组的线程是真线程，__syncthreads 是
#: std::barrier；一次启动起 block 个线程，组按 blockIdx.y、blockIdx.x 的顺序一个一个跑。WMMA：同一个 wave 的 32 个线程放下
#: 手里的 A、B、C，等齐了，各自按 ISA 7.12.2 节的排法算自己那 8 个 D（A 的第 r 行在 lane r、r + 16，B 的第 c 列在 lane c、
#: c + 16，两边第 f 个数对第 f 个数），再等齐。half8、float8 用 GCC 的向量类型（clang 的 ext_vector_type g++ 不认）。
HOST_SHIM = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <deque>
#include <random>
#include <thread>
#include <vector>
struct uint3 { unsigned x = 0, y = 0, z = 0; };
thread_local uint3 threadIdx, blockIdx;
uint3 blockDim, gridDim;
static std::barrier<>* block_barrier = nullptr;
inline void __syncthreads() { block_barrier->arrive_and_wait(); }
#define __global__
#define __shared__ static
typedef _Float16 half8 __attribute__((vector_size(16)));
typedef float float8 __attribute__((vector_size(32)));
struct Wave { std::barrier<>* meet; half8 a[32], b[32]; float8 c[32]; };
static std::vector<Wave> waves;
inline float8 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(half8 a, half8 b, float8 c) {
    unsigned lane = threadIdx.x % 32;
    Wave& w = waves[threadIdx.x / 32];
    w.a[lane] = a; w.b[lane] = b; w.c[lane] = c;
    w.meet->arrive_and_wait();
    float8 d;
    for (int e = 0; e < 8; ++e) {
        int row = 8 * (lane / 16) + e, col = lane % 16;
        float sum = 0.0f;
        for (int g = 0; g < 2; ++g) for (int f = 0; f < 8; ++f) sum += float(w.a[16 * g + row][f]) * float(w.b[16 * g + col][f]);
        d[e] = sum + w.c[lane][e];
    }
    w.meet->arrive_and_wait();
    return d;
}
template <class Kernel>
void launch(Kernel kernel, int bm, int bn, unsigned block, const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {
    gridDim = {unsigned((N + bn - 1) / bn), unsigned((M + bm - 1) / bm), 1};
    blockDim = {block, 1, 1};
    std::barrier<> barrier(block);
    block_barrier = &barrier;
    std::deque<std::barrier<>> meets;
    for (unsigned w = 0; w < block / 32; ++w) meets.emplace_back(32);
    waves.assign(block / 32, Wave{});
    for (unsigned w = 0; w < block / 32; ++w) waves[w].meet = &meets[w];
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < block; ++t)
        threads.emplace_back([=, &barrier] {
            threadIdx = {t, 0, 0};
            for (unsigned y = 0; y < gridDim.y; ++y)
                for (unsigned x = 0; x < gridDim.x; ++x) {
                    blockIdx = {x, y, 0};
                    kernel(a, b, c, M, N, K);
                    barrier.arrive_and_wait();
                }
        });
    for (auto& thread : threads) thread.join();
}
"""

HOST_MAIN = r"""
static int failures = 0, passes = 0;
static double worst = 0.0;  // 正态分布的数据，误差 ÷ (atol + rtol × |参考答案|) 最大是多少
static void report(bool ok, const char* what, int M, int N, int K) {
    if (ok) ++passes; else { ++failures; std::printf("FAIL %s %d %d %d\n", what, M, N, K); }
}
template <class Kernel>
static void run(Kernel kernel, const char* name, int bm, int bn, unsigned block, int M, int N, int K, bool exact) {
    std::mt19937 random(M * 131 + N * 7 + K);
    std::normal_distribution<float> normal;
    std::vector<_Float16> a(size_t(M) * K), b(size_t(K) * N), c(size_t(M) * N, _Float16(NAN));
    for (auto* m : {&a, &b})
        for (auto& v : *m) v = exact ? _Float16(int(random() % 9) - 4) : _Float16(normal(random));
    launch(kernel, bm, bn, block, a.data(), b.data(), c.data(), M, N, K);
    bool ok = true;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum += double(a[size_t(i) * K + k]) * double(b[size_t(k) * N + j]);
            double want = double(_Float16(float(sum))), got = double(c[size_t(i) * N + j]);
            if (exact) ok = ok && got == want;  // 小整数：FP32 累加没有舍入，存成 FP16 只舍入一次
            else { worst = std::max(worst, std::fabs(got - want) / (1e-2 + 2e-3 * std::fabs(want))); ok = ok && !std::isnan(got); }
        }
    report(ok, name, M, N, K);
}
int main() {
    // 动手第一段：A 是单位矩阵，B 的第 r 行第 c 列是 16r + c，每个 lane 原样写出来的 8 个数
    std::vector<_Float16> a(256, _Float16(0)), b(256), held(256, _Float16(NAN));
    for (int i = 0; i < 16; ++i) a[i * 16 + i] = _Float16(1);
    for (int i = 0; i < 256; ++i) b[i] = _Float16(i);
    launch(k_one::one_wmma, k_one::BM, k_one::BN, 32, a.data(), b.data(), held.data(), 16, 16, 16);
    std::printf("HELD");
    for (auto v : held) std::printf(" %g", double(v));
    std::printf("\n");
    // 动手第三段：不查越界，M、N 是 64 的倍数，K 是 16 的倍数
    run(k_naive::wmma_naive, "wmma_naive", k_naive::BM, k_naive::BN, 32, 64, 48, 80, true);
    run(k_lds::wmma_lds, "wmma_lds", k_lds::BM, k_lds::BN, 128, 128, 192, 80, true);
    // 挑战的七种形状；最后一种在 Notebook 里是 1031 × 2049 × 515，这里换成同样都不是块的整数倍、小一些的 131 × 259 × 67
    const int cases[][3] = {{1, 1, 1}, {1, 1, 1000}, {1000, 1000, 1}, {64, 64, 64}, {33, 17, 65}, {129, 31, 4097},
                            {131, 259, 67}};
    for (auto& s : cases) {
        bool small = s[0] * s[1] <= 64 * 64;  // 一个 wave 算一块 16 × 16 的骨架，组多的两种只给参考解法跑
        if (small) run(k_mine::mine, "mine", k_mine::BM, k_mine::BN, 32, s[0], s[1], s[2], false);
        if (small) run(k_mine::mine, "mine", k_mine::BM, k_mine::BN, 32, s[0], s[1], s[2], true);
        run(k_solution::mine, "solution", k_solution::BM, k_solution::BN, 128, s[0], s[1], s[2], false);
        if (small) run(k_solution::mine, "solution", k_solution::BM, k_solution::BN, 128, s[0], s[1], s[2], true);
    }
    std::printf("WORST %.6f\n", worst);
    std::printf("RESULT %d %d\n", passes, failures);
    return failures != 0;
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path, capsys):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {"one": _hip("one_wmma"), "naive": _hip("wmma_naive"), "lds": _hip("wmma_lds"), "mine": _hip("mine"),
               "solution": SOLUTION}
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-Wno-narrowing", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    if built.returncode != 0 and "_Float16" in built.stderr:
        pytest.skip("这个 g++ 不认 _Float16（GCC 12 起才有）")
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=1200)
    assert done.returncode == 0, done.stdout[-3000:]
    held = [float(value) for value in re.search(r"HELD (.*)", done.stdout).group(1).split()]
    assert hg.fragments(held, plot=False).matches_isa  # one_wmma 的排法和 ISA 7.12.2 节的表一样
    passes = int(re.search(r"RESULT (\d+) 0", done.stdout).group(1))
    # 动手两个各一次整数矩阵；挑战的参考解法七种形状，骨架小的 5 种；小的 5 种再各跑一次整数
    assert passes == 2 + (7 + 5) + 2 * 5
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.5  # 离 atol = 1e-2、rtol = 2e-3 还远


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编

TRITON_COMPILE = '''\
import contextlib
import io
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
from kernels import matmul_kernel


def build(BM, BN, BK, num_warps, num_stages=1, dtype="fp16", out="fp16"):
    """像真启动时一样特化：指针的地址是 16 的倍数；M、N、K 当 2048 这样的 16 的倍数。"""
    names = list(matmul_kernel.arg_names)
    constexprs = {"BM": BM, "BN": BN, "BK": BK}
    signature = {name: ("constexpr" if name in constexprs else "*" + out if name == "c_ptr" else "*" + dtype
                        if name.endswith("_ptr") else "i32") for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=matmul_kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32),
                          options={"num_warps": num_warps, "num_stages": num_stages})


kernels = {"16×16 · 1 个 wave": build(16, 16, 16, 1), "64×64 · 4 个 wave": build(64, 64, 32, 4),
           "128×128 · 8 个 wave": build(128, 128, 32, 8, 2)}
kernels |= {dtype: build(64, 64, 32, 4, dtype=dtype, out="fp32") for dtype in ("bf16", "fp8e4nv", "fp8e5")}
result = {}
with contextlib.redirect_stdout(io.StringIO()):
    occupancy = hg.occupancy({name: kernels[name] for name in list(kernels)[:3]})
for name, kernel in kernels.items():
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):  # stages() 把 TTGIR 用到的布局（#mma = …）打印在 TTGIR 那几条下面
        isa = hg.isa(kernel, listing=False)
        lines = {key: list(isa.line(which).table["op"]) for key, which in
                 (("dot", "tl.dot"), ("load_a", "a = tl.load"), ("load_b", "b = tl.load"))}
        isa.stages("tl.dot")
    result[name] = {"scratch": occupancy[name].scratch if name in occupancy else None, **lines,
                    "stages": printed.getvalue()}
print("RESULT " + json.dumps(result))
'''


def _run_triton(tmp_path, script: str, *, interpret: bool) -> dict:
    """在子进程里跑：这个进程不 import triton（别的单测用解释器，见 test_assembly_triton.py 的说明）。"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    (tmp_path / "kernels.py").write_text("import torch\nimport triton\nimport triton.language as tl\n\n"
                                         + _triton_kernels(), encoding="utf-8")
    (tmp_path / "run.py").write_text(script, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SOURCE), str(tmp_path), env.get("PYTHONPATH")]))
    env["TRITON_CACHE_DIR"] = str(tmp_path / "cache")
    env["MPLBACKEND"] = "Agg"
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    done = subprocess.run([sys.executable, str(tmp_path / "run.py")], capture_output=True, text=True, timeout=1200,
                          env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT ")).removeprefix("RESULT "))


def test_triton_dot_becomes_wmma(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    one = result["16×16 · 1 个 wave"]
    # 动手第一段：一条 v_wmma_f32_16x16x16_f16；TTGIR 写着 RDNA4 的 WMMA 布局、每个 lane 拿 K 方向 8 个数、A、B 对调
    assert one["dot"].count("v_wmma_f32_16x16x16_f16") == 1
    ttgir = one["stages"].split("TTGIR（", 1)[1].split("LLIR（", 1)[0]
    assert "#ttg.amd_wmma<{version = 2" in ttgir and "isTranspose = true" in ttgir and "kWidth = 8" in ttgir
    # A：一条 buffer_load_b128，再在 lane 之间换；B：放进 LDS，再一个一个 2 字节地按列读出来
    assert "buffer_load_b128" in one["load_a"] and "ds_bpermute_b32" in one["load_a"]
    assert "ds_store_b128" in one["load_b"]
    assert sum(op.startswith("ds_load_u16_d16") for op in one["load_b"]) == 8
    # 动手第三段：64 × 64、BK = 32、4 个 wave：一个 wave 一圈 8 条 WMMA，ds_load_b128 记在两个 tl.load 那一行
    tile = result["64×64 · 4 个 wave"]
    assert tile["dot"].count("v_wmma_f32_16x16x16_f16") == 8 and not any(op.startswith("ds_") for op in tile["dot"])
    assert "ds_load_b128" in tile["load_a"] and "ds_load_b128" in tile["load_b"]
    assert all(result[name]["scratch"] == 0 for name in ("16×16 · 1 个 wave", "64×64 · 4 个 wave", "128×128 · 8 个 wave"))
    # 动手第二段：BF16、FP8（E4M3）、BF8（E5M2）各是一条 WMMA
    wmma = {name: {op for op in result[name]["dot"] if op.startswith("v_wmma")} for name in ("bf16", "fp8e4nv", "fp8e5")}
    assert wmma == {"bf16": {"v_wmma_f32_16x16x16_bf16"}, "fp8e4nv": {"v_wmma_f32_16x16x16_fp8_fp8"},
                    "fp8e5": {"v_wmma_f32_16x16x16_bf8_bf8"}}


TRITON_INTERPRET = '''\
import json

import torch

from kernels import matmul

torch.manual_seed(0)
configs = {"16 × 16": dict(BM=16, BN=16, BK=16, num_warps=1), "64 × 64": dict(BM=64, BN=64, BK=32, num_warps=4)}
# 挑战的七种形状；1000 × 1 乘 1 × 1000、1031 × 515 乘 515 × 2049 换成同样形状、小一些的：解释器里一个 program 一个 program 地跑
shapes = [((1, 1), (1, 1)), ((1, 1000), (1000, 1)), ((100, 1), (1, 130)), ((64, 64), (64, 64)), ((33, 65), (65, 17)),
          ((129, 4097), (4097, 31)), ((131, 67), (67, 259))]
result = {}
for name, config in configs.items():
    for left, right in shapes:
        whole_a, whole_b = torch.randint(-4, 5, left).half(), torch.randint(-4, 5, right).half()
        out = torch.full((left[0], right[1]), float("nan")).half()
        matmul(whole_a, whole_b, out, **config)
        exact = bool(torch.equal(out, (whole_a.double() @ whole_b.double()).half()))
        a, b = torch.randn(left).half(), torch.randn(right).half()
        out = torch.full((left[0], right[1]), float("nan")).half()
        matmul(a, b, out, **config)
        reference = (a.double() @ b.double()).half().double()
        ratio = float(((out.double() - reference).abs() / (1e-2 + 2e-3 * reference.abs())).max())
        result[f"{name} {left} {right}"] = [exact, ratio]
print("RESULT " + json.dumps(result))
'''


def test_triton_matmul_is_right_for_every_challenge_shape_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    for name, (exact, ratio) in result.items():
        assert exact, name  # 小整数：逐位相同
        assert ratio < 0.5, (name, ratio)  # 误差离 atol = 1e-2、rtol = 2e-3 还远

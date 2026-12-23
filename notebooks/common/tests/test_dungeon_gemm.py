"""试炼场副本「卷积（implicit GEMM）」「量化矩阵乘」（X-06）在没有 GPU 的机器上能验证的部分。

kernel 都从源头取：Notebook 源文件（notebooks/src/dungeon/*.md）里的 TODO 原样，副本页（docs/dungeon/*/index.md）题解里的
参考解；「改好的」是 TODO 原样照副本页第三级提示（答案）改出来的，所以提示写错了这里也会失败。

- 有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，为 gfx1201 真编一遍，核对正文说的：卷积的骨架和参考解是
  v_wmma_f32_16x16x16_f16；量化矩阵乘的 WMMA 是 v_wmma_i32_16x16x16_iu8，TODO 原样没有 neg_lo（A、B 当无符号读），改好以后
  是 neg_lo:[1,1,0]；参考解经过 LDS、没有 scratch，卷积的参考解在通道数是 8 的倍数时一次读 16 字节。
- HIP 版原样编成 CPU 程序（g++ 加一个小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；FP16 的 WMMA 同
  test_matrix.py，IU8 的 WMMA 按 ISA 7.12.2 节 8 位的排法、按 NEG 位认有没有符号），跑挑战的七种形状（大的换成同样形状、
  小一些的）：卷积 TODO 原样只有两种 1 × 1 的图对，量化矩阵乘 TODO 原样一种都不对；改好的和参考解七种都对，没有写到输出外面。
- 装了 Triton 时，为 gfx1201 真编（不启动），核对 tl.dot 编成哪条 WMMA、没有 scratch；再在解释器里（CPU）跑七种形状。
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
from hello_gpu.hip import HIPKernel

SOURCE = Path(__file__).resolve().parents[1] / "src"
REPO = Path(__file__).resolve().parents[3]
NOTEBOOKS = {"conv": REPO / "notebooks" / "src" / "dungeon" / "implicit-gemm-conv.md",
             "qmm": REPO / "notebooks" / "src" / "dungeon" / "quantized-matmul.md"}
PAGES = {"conv": REPO / "docs" / "dungeon" / "implicit-gemm-conv" / "index.md",
         "qmm": REPO / "docs" / "dungeon" / "quantized-matmul" / "index.md"}
PRESETS = {"conv": "conv3x3_f16", "qmm": "qmatmul_i8"}

#: 副本页第三级提示（答案）给的改法：TODO 原样里的哪一行（或一段）换成什么。test_hint_answers_are_on_the_pages 核对
#: 页面上的答案写的正是这几处。
HIP_FIXES = {
    "conv": [("af[e] = m < N * H * W && r == 1 && s == 1 ? x[m * C + c] : (_Float16)0;",
              "int n = m / (H * W), ih = m / W % H + r - 1, iw = m % W + s - 1; "
              "bool inside = m < N * H * W && k < 9 * C && ih >= 0 && ih < H && iw >= 0 && iw < W; "
              "af[e] = inside ? x[((n * H + ih) * W + iw) * C + c] : (_Float16)0;")],
    "qmm": [("__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, af, false, bf, acc, false)",
             "__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf, acc, false)"),
            ("c[r * N + col] = (_Float16)acc[e];", "c[r * N + col] = (_Float16)((float)acc[e] * sa[r] * sb[col]);")],
}
TRITON_FIXES = {
    "conv": [("inside = (m[:, None] < N * H * W) & (r[None, :] == 1) & (s[None, :] == 1)",
              "ih = (m // W % H)[:, None] + r[None, :] - 1; iw = (m % W)[:, None] + s[None, :] - 1; "
              "inside = (m[:, None] < N * H * W) & (k[None, :] < 9 * C) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)"),
             ("a = tl.load(x_ptr + m[:, None] * C + c[None, :], mask=inside, other=0.0)",
              "a = tl.load(x_ptr + (((m // (H * W))[:, None] * H + ih) * W + iw) * C + c[None, :], mask=inside, other=0.0)")],
    "qmm": [("c = acc.to(tl.float32)",
             "sa = tl.load(sa_ptr + rows, mask=rows < M, other=0.0); sb = tl.load(sb_ptr + cols, mask=cols < N, other=0.0); "
             "c = acc.to(tl.float32) * sa[:, None] * sb[None, :]")],
}


def _notebook_cells(problem: str, fence: str) -> list[str]:
    text = NOTEBOOKS[problem].read_text(encoding="utf-8")
    return re.findall(rf"```{fence}[^\n]*\n(.*?)```", text, re.S)


def _hip_todo(problem: str) -> str:
    """Notebook 里 TODO 原样的 %%hip 单元（去掉行尾注释，好按答案替换）。"""
    (cell,) = _notebook_cells(problem, f"hip route=hip {problem} --preset {PRESETS[problem]}")
    return cell


def _fixed(source: str, fixes: list[tuple[str, str]]) -> str:
    """照答案改：每一处原样只出现一次，换成答案里的写法（几句话用「; 」隔开，写在同一行）。"""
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
    for problem in ("conv", "qmm"):
        page = PAGES[problem].read_text(encoding="utf-8")
        answer = re.sub(r"\s+", "", re.search(r"answer: '(.*?)',\n", page).group(1))
        for _, new in HIP_FIXES[problem] + TRITON_FIXES[problem]:
            for part in new.split("; "):
                assert re.sub(r"\s+", "", part).rstrip(";") in answer, (problem, part)


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home() -> str | None:
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


def _kernel(tmp_path, problem: str, name: str, source: str) -> HIPKernel:
    config = {"preset": PRESETS[problem], "entry": problem, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source, object(), "test", tmp_path / name, 0.0, False, config)


def _wmma(isa, line: str) -> list[str]:
    table = isa.line(line).table
    return list(table[table["op"].str.startswith("v_wmma")]["text"])


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_matches_what_the_pages_say(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    # 卷积：骨架的 WMMA 那一行是一条 FP16 的 WMMA；参考解 4 条，经过 LDS（A、B 各 64 × 16 个 FP16），一次读 16 字节
    todo = hg.isa(_kernel(tmp_path, "conv", "conv_todo", _hip_todo("conv")), listing=False)
    assert [text.split()[0] for text in _wmma(todo, "acc = __builtin")] == ["v_wmma_f32_16x16x16_f16"]
    solution = _kernel(tmp_path, "conv", "conv_solution", _page_code("conv", "cpp"))
    ops = list(hg.isa(solution, listing=False).line("va = *(const half8*)").table["op"])
    assert "global_load_b128" in ops
    assert [text.split()[0] for text in _wmma(hg.isa(solution, listing=False), "acc[j] = __builtin")] == \
        ["v_wmma_f32_16x16x16_f16"] * 4
    resources = hg.occupancy(solution, block=128)
    assert resources.scratch == 0 and resources.lds == 4096
    # 量化矩阵乘：TODO 原样当无符号读（没有 neg_lo），改好以后 neg_lo:[1,1,0]；参考解一圈两步、每步 2 × 4 条，LDS 8 KB，
    # 没有 scratch
    todo = _wmma(hg.isa(_kernel(tmp_path, "qmm", "qmm_todo", _hip_todo("qmm")), listing=False), "acc = __builtin")
    assert len(todo) == 1 and todo[0].startswith("v_wmma_i32_16x16x16_iu8") and "neg_lo" not in todo[0]
    fixed = _kernel(tmp_path, "qmm", "qmm_fixed", _fixed(_hip_todo("qmm"), HIP_FIXES["qmm"]))
    assert [text.split()[-1] for text in _wmma(hg.isa(fixed, listing=False), "acc = __builtin")] == ["neg_lo:[1,1,0]"]
    solution = _kernel(tmp_path, "qmm", "qmm_solution", _page_code("qmm", "cpp"))
    computed = _wmma(hg.isa(solution, listing=False), "acc[4 * x + y] = __builtin")
    assert len(computed) == 16 and all(text.endswith("neg_lo:[1,1,0]") for text in computed)
    resources = hg.occupancy(solution, block=256)
    assert resources.scratch == 0 and resources.lds == 8192
    for problem in ("conv", "qmm"):
        assert hg.occupancy(_kernel(tmp_path, problem, f"{problem}_todo2", _hip_todo(problem)), block=32).scratch == 0


# ---------------------------------------------------------------- HIP 版：编成 CPU 程序跑

#: 在 CPU 上跑 conv3x3_f16、qmatmul_i8 写法的 HIP kernel 的小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；
#: 一次启动起 block 个线程，组按 blockIdx.y、blockIdx.x 的顺序一个一个跑。WMMA：同一个 wave 的 32 个线程放下手里的
#: A、B、C，等齐了，各自算自己那 8 个 D，再等齐。FP16 同 test_matrix.py（A 的第 r 行在 lane r、r + 16，B 的第 c 列在
#: lane c、c + 16，两边第 f 个数对第 f 个数）；IU8 按 ISA 7.12.2 节 8 位的排法（A 的第 k 列在 lane {k[3], 行号} 的第 k % 8
#: 个字节，B 同样），A、B 有没有符号按头两个布尔参数（ISA 7.12 节的 NEG 位）。向量类型用 GCC 的 vector_size。
HOST_SHIM = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
typedef int i8x8 __attribute__((vector_size(8)));
typedef int i32x8 __attribute__((vector_size(32)));
struct Wave { std::barrier<>* meet; half8 a[32], b[32]; float8 c[32]; i8x8 ia[32], ib[32]; i32x8 ic[32]; };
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
static int byte_of(const i8x8& v, int k, bool sign) {
    unsigned char raw;
    std::memcpy(&raw, reinterpret_cast<const unsigned char*>(&v) + k % 8, 1);
    return sign ? int(static_cast<signed char>(raw)) : int(raw);
}
inline i32x8 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(bool signed_a, i8x8 a, bool signed_b, i8x8 b, i32x8 c, bool) {
    unsigned lane = threadIdx.x % 32;
    Wave& w = waves[threadIdx.x / 32];
    w.ia[lane] = a; w.ib[lane] = b; w.ic[lane] = c;
    w.meet->arrive_and_wait();
    i32x8 d;
    for (int e = 0; e < 8; ++e) {
        int row = 8 * (lane / 16) + e, col = lane % 16;
        long long sum = w.ic[lane][e];
        for (int k = 0; k < 16; ++k)
            sum += (long long)byte_of(w.ia[16 * (k / 8) + row], k, signed_a) * byte_of(w.ib[16 * (k / 8) + col], k, signed_b);
        d[e] = int(sum);
    }
    w.meet->arrive_and_wait();
    return d;
}
template <class Body>
void run_grid(unsigned gx, unsigned gy, unsigned block, Body body) {
    gridDim = {gx, gy, 1};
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
                    body();
                    barrier.arrive_and_wait();
                }
        });
    for (auto& thread : threads) thread.join();
}
"""

HOST_MAIN = r"""
constexpr int GUARD = 64;  // 输出前后各留 64 个 NaN：写到外面就不是 NaN 了
static double worst = 0.0;  // 改好的和参考解：误差 ÷ (atol + rtol × |参考答案|) 最大是多少
static bool close(double got, double want, bool track) {
    double err = std::fabs(got - want) / (1e-2 + 2e-3 * std::fabs(want));
    if (!(err <= 1.0)) return false;
    if (track) worst = std::max(worst, err);
    return true;
}
template <class Kernel>
static bool run_conv(Kernel kernel, int bm, int bn, unsigned block, int N, int H, int W, int C, int K, bool track) {
    std::mt19937 random(N * 131 + H * 31 + W * 7 + C * 3 + K);
    std::normal_distribution<float> normal;
    int M = N * H * W;
    std::vector<_Float16> x(size_t(M) * C), w(size_t(K) * 9 * C), y(size_t(M) * K + 2 * GUARD, _Float16(NAN));
    for (auto& v : x) v = _Float16(normal(random));
    for (auto& v : w) v = _Float16(normal(random));
    _Float16* out = y.data() + GUARD;
    run_grid((K + bn - 1) / bn, (M + bm - 1) / bm, block, [&] { kernel(x.data(), w.data(), out, N, H, W, C, K); });
    bool ok = true;
    for (int g = 0; g < GUARD; ++g) ok = ok && std::isnan(float(y[g])) && std::isnan(float(out[size_t(M) * K + g]));
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) {
            int n = m / (H * W), p = m / W % H, q = m % W;
            double sum = 0.0;
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) {
                    int ih = p + r - 1, iw = q + s - 1;
                    if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                    for (int c = 0; c < C; ++c)
                        sum += double(x[((size_t(n) * H + ih) * W + iw) * C + c]) * double(w[(size_t(k) * 9 + r * 3 + s) * C + c]);
                }
            ok = close(double(out[size_t(m) * K + k]), double(_Float16(float(sum))), track) && ok;
        }
    return ok;
}
template <class Kernel>
static bool run_qmm(Kernel kernel, int bm, int bn, unsigned block, int M, int N, int K, bool track) {
    std::mt19937 random(M * 131 + N * 7 + K);
    std::uniform_int_distribution<int> q8(-127, 127);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    std::vector<int8_t> a(size_t(M) * K), b(size_t(N) * K);
    std::vector<float> sa(M), sb(N);
    std::vector<_Float16> c(size_t(M) * N + 2 * GUARD, _Float16(NAN));
    for (auto* m : {&a, &b}) for (auto& v : *m) v = int8_t(q8(random));
    for (auto* s : {&sa, &sb}) for (auto& v : *s) v = scale(random);
    _Float16* out = c.data() + GUARD;
    run_grid((N + bn - 1) / bn, (M + bm - 1) / bm, block, [&] { kernel(a.data(), b.data(), sa.data(), sb.data(), out, M, N, K); });
    bool ok = true;
    for (int g = 0; g < GUARD; ++g) ok = ok && std::isnan(float(c[g])) && std::isnan(float(out[size_t(M) * N + g]));
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            long long sum = 0;
            for (int k = 0; k < K; ++k) sum += (long long)a[size_t(i) * K + k] * b[size_t(j) * K + k];
            ok = close(double(out[size_t(i) * N + j]), double(_Float16(float(double(sum) * sa[i] * sb[j]))), track) && ok;
        }
    return ok;
}
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // 挑战的七种形状：x（N, H, W, C）和 K；最后一种在 Notebook 里是 4 × 28 × 28 × 128、K = 96，这里换成小一些的 2 × 12 × 12
    const int conv_cases[][5] = {{1, 1, 1, 1, 1}, {2, 1, 1, 70, 33}, {1, 5, 7, 3, 8}, {1, 1, 300, 32, 64}, {2, 8, 8, 16, 16},
                                 {3, 17, 13, 24, 40}, {2, 12, 12, 128, 96}};
    for (int i = 0; i < 7; ++i) {
        const int* s = conv_cases[i];
        std::printf("conv todo %d %d\n", i, run_conv(k_conv_todo::conv, k_conv_todo::BM, k_conv_todo::BN, 32, s[0], s[1], s[2], s[3], s[4], false));
        std::printf("conv fixed %d %d\n", i, run_conv(k_conv_fixed::conv, k_conv_fixed::BM, k_conv_fixed::BN, 32, s[0], s[1], s[2], s[3], s[4], true));
        std::printf("conv solution %d %d\n", i, run_conv(k_conv_solution::conv, k_conv_solution::BM, k_conv_solution::BN, 128, s[0], s[1], s[2], s[3], s[4], true));
    }
    // 七种形状：M、N、K；Notebook 里的 1 × 4096 乘 1000 个、1031 × 512 乘 2049 个换成同样形状、小一些的
    const int qmm_cases[][3] = {{1, 1, 16}, {1, 100, 1024}, {1000, 1, 16}, {64, 64, 64}, {33, 17, 80}, {129, 31, 1024}, {131, 259, 512}};
    for (int i = 0; i < 7; ++i) {
        const int* s = qmm_cases[i];
        std::printf("qmm todo %d %d\n", i, run_qmm(k_qmm_todo::qmm, k_qmm_todo::BM, k_qmm_todo::BN, 32, s[0], s[1], s[2], false));
        std::printf("qmm fixed %d %d\n", i, run_qmm(k_qmm_fixed::qmm, k_qmm_fixed::BM, k_qmm_fixed::BN, 32, s[0], s[1], s[2], true));
        std::printf("qmm solution %d %d\n", i, run_qmm(k_qmm_solution::qmm, k_qmm_solution::BM, k_qmm_solution::BN, 256, s[0], s[1], s[2], true));
    }
    std::printf("WORST %.6f\n", worst);
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {}
    for problem in ("conv", "qmm"):
        sources[f"{problem}_todo"] = _hip_todo(problem)
        sources[f"{problem}_fixed"] = _fixed(_hip_todo(problem), HIP_FIXES[problem])
        sources[f"{problem}_solution"] = _page_code(problem, "cpp")
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-w", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    if built.returncode != 0 and "_Float16" in built.stderr:
        pytest.skip("这个 g++ 不认 _Float16（GCC 12 起才有）")
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-3000:]
    passed = {}
    for problem, version, case, ok in re.findall(r"^(conv|qmm) (todo|fixed|solution) (\d) (\d)$", done.stdout, re.M):
        passed.setdefault((problem, version), set()).update({int(case)} if ok == "1" else set())
    # TODO 原样：卷积只有两种 1 × 1 的图碰巧对（只读中间那一格就是 1 × 1 卷积）；量化矩阵乘一种都不对
    assert passed[("conv", "todo")] == {0, 1}
    assert passed[("qmm", "todo")] == set()
    for problem in ("conv", "qmm"):
        assert passed[(problem, "fixed")] == set(range(7)), problem
        assert passed[(problem, "solution")] == set(range(7)), problem
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.6  # 最多差在 FP16 的最后一位上


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编，再在解释器里跑

def _triton_module(problem: str, version: str) -> str:
    """Notebook 的 Triton kernel 和启动它的函数；version 是 todo（原样）、fixed（照答案改好）或 solution（页面的参考解）。"""
    kernel, launcher = (cell for cell in _notebook_cells(problem, "python route=triton")
                        if "@triton.jit" in cell or cell.startswith(f"def {problem}("))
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
import conv_todo, conv_solution, qmm_todo, qmm_solution

TYPES = {"x_ptr": "*fp16", "w_ptr": "*fp16", "y_ptr": "*fp16", "a_ptr": "*i8", "b_ptr": "*i8", "sa_ptr": "*fp32",
         "sb_ptr": "*fp32", "c_ptr": "*fp16"}


def build(fn, BM, BN, BK, num_warps, num_stages=1):
    """像真启动时一样特化：指针的地址是 16 的倍数，整数参数当 16 的倍数。"""
    names = list(fn.arg_names)
    constexprs = {"BM": BM, "BN": BN, "BK": BK}
    signature = {name: "constexpr" if name in constexprs else TYPES.get(name, "i32") for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps, "num_stages": num_stages})


kernels = {"conv_todo": build(conv_todo.conv_kernel, 64, 64, 32, 4), "conv_solution": build(conv_solution.conv_kernel, 128, 64, 32, 4, 2),
           "qmm_todo": build(qmm_todo.qmm_kernel, 64, 64, 32, 4), "qmm_solution": build(qmm_solution.qmm_kernel, 128, 128, 64, 8, 2)}
result = {}
with contextlib.redirect_stdout(io.StringIO()):
    occupancy = hg.occupancy(kernels)
    for name, kernel in kernels.items():
        table = hg.isa(kernel, listing=False).line("tl.dot").table
        result[name] = {"scratch": occupancy[name].scratch,
                        "wmma": sorted(set(table[table["op"].str.startswith("v_wmma")]["text"].str.split().str[0])),
                        "neg": sorted({text.split()[-1] for text in table[table["op"].str.startswith("v_wmma")]["text"]})}
print("RESULT " + json.dumps(result))
'''


TRITON_INTERPRET = '''\
import json

import torch
import torch.nn.functional as F

import conv_todo, conv_fixed, conv_solution, qmm_todo, qmm_fixed, qmm_solution

torch.manual_seed(0)


def quantize(v):  # 同 Notebook 动手第一段
    v = v.float()
    scale = v.abs().amax(dim=1).clamp(min=1e-8) / 127
    return torch.round(v / scale[:, None]).clamp(-127, 127).to(torch.int8), scale


def close(out, want):
    return bool(((out.double() - want.double()).abs() <= 1e-2 + 2e-3 * want.double().abs()).all())


# 挑战的七种形状；最大的一种换成同样形状、小一些的：解释器里一个 program 一个 program 地跑
conv_shapes = [[(1, 1, 1, 1), (1, 3, 3, 1)], [(2, 1, 1, 70), (33, 3, 3, 70)], [(1, 5, 7, 3), (8, 3, 3, 3)],
               [(1, 1, 300, 32), (64, 3, 3, 32)], [(2, 8, 8, 16), (16, 3, 3, 16)], [(3, 17, 13, 24), (40, 3, 3, 24)],
               [(2, 12, 12, 128), (96, 3, 3, 128)]]
qmm_shapes = [[(1, 16), (1, 16)], [(1, 4096), (100, 4096)], [(100, 16), (1, 16)], [(64, 64), (64, 64)], [(33, 80), (17, 80)],
              [(129, 4096), (31, 4096)], [(131, 512), (259, 512)]]
result = {}
for name, module in (("todo", conv_todo), ("fixed", conv_fixed), ("solution", conv_solution)):
    config = {"BM": 32, "BN": 32, "BK": 16, "num_warps": 1}
    passed = []
    for xs, ws in conv_shapes:
        x, w = torch.randn(xs).half(), torch.randn(ws).half()
        want = F.conv2d(x.permute(0, 3, 1, 2).double(), w.permute(0, 3, 1, 2).double(), padding=1).permute(0, 2, 3, 1).half()
        out = torch.full(want.shape, float("nan")).half()
        module.conv(x, w, out=out, **config)
        passed.append(close(out, want))
    result["conv " + name] = passed
for name, module in (("todo", qmm_todo), ("fixed", qmm_fixed), ("solution", qmm_solution)):
    passed = []
    for xs, ws in qmm_shapes:
        (xq, sx), (wq, sw) = quantize(torch.randn(xs).half()), quantize(torch.randn(ws).half())
        want = ((xq.double() @ wq.double().t()) * sx.double()[:, None] * sw.double()[None, :]).half()
        out = torch.full(want.shape, float("nan")).half()
        module.qmm(xq, wq, sx, sw, out=out, BM=32, BN=32, BK=32, num_warps=1)
        passed.append(close(out, want))
    result["qmm " + name] = passed
print("RESULT " + json.dumps(result))
'''


def _run_triton(tmp_path, script: str, *, interpret: bool) -> dict:
    """在子进程里跑：这个进程不 import triton（别的单测用解释器，见 test_assembly_triton.py 的说明）。"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    for problem in ("conv", "qmm"):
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


def test_triton_dot_becomes_the_wmma_the_pages_name(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    # 卷积：FP16 的 tl.dot 是 v_wmma_f32_16x16x16_f16；量化矩阵乘：INT8 的是 v_wmma_i32_16x16x16_iu8，自己带着有符号的 NEG 位
    for name in ("conv_todo", "conv_solution"):
        assert result[name]["wmma"] == ["v_wmma_f32_16x16x16_f16"], name
    for name in ("qmm_todo", "qmm_solution"):
        assert result[name]["wmma"] == ["v_wmma_i32_16x16x16_iu8"] and result[name]["neg"] == ["neg_lo:[1,1,0]"], name
    assert all(item["scratch"] == 0 for item in result.values())


def test_triton_kernels_are_right_for_the_challenge_shapes_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    # TODO 原样：卷积只有两种 1 × 1 的图碰巧对；量化矩阵乘没乘 scale，一种都不对
    assert result["conv todo"] == [True, True] + [False] * 5
    assert result["qmm todo"] == [False] * 7
    for name in ("conv fixed", "conv solution", "qmm fixed", "qmm solution"):
        assert result[name] == [True] * 7, name

"""hg.tiles 和 matmul_f32 写法（3-7 GEMM 一）在没有 GPU 的机器上能验证的部分，顺带核对 Notebook 里 kernel 的写法。

- hg.tiles 是纯 Python：每种分块的账（读一次用几次、算术强度、一共读多少、LDS、组数）逐项核对；并上实测和占用率；
  写错的输入报中文说明。
- 有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，Notebook 的 HIP kernel 为 gfx1201 真编一遍，核对正文说的：
  naive 每做一次乘加发两条读显存的指令；tiled 每个 k 用 ds_load_b128 读 LDS、v_dual_fmac_f32 做乘加，T 到 8 都没有
  scratch，T = 8 时住的 wave 变少；tiled 读进 LDS 的那一行读完就等，double_buf 的读在一行发出、在下一圈开头那一行才等，
  LDS 是 tiled 的两倍。
- 装了 Triton 时，Notebook 的 Triton kernel 用 Triton 自己的编译器为 gfx1201 真编（不启动、不要 GPU），核对 tl.dot 经过
  LDS：tl.load 那一行读显存、放进 LDS、再用 ds_load_b128 读出来，tl.dot 那一行是 v_dual_fmac_f32；128 × 128 只派 4 个
  wave 时有 scratch；num_stages 是 1、2、3 时，LDS 是 8、8、16 KB，TTGIR 里 A 那一块放 1、2 份。再在 Triton 解释器里（CPU）
  跑挑战的七种形状（两种大的换成同样形状、小一些的），核对 matmul_kernel 算得对。
- Notebook 的 HIP kernel 原样编成 CPU 程序（g++ 加一个小的 HIP 外壳：一组的线程是真线程，__syncthreads 是 std::barrier），
  核对 naive、tiled、double_buf（T = 1、2、4、8）在整数矩阵上逐位相同；一种三颗星方向的参考解法挑战的七种形状都对（最大的
  一种换成同样都不是块的整数倍、小一些的），mine 的骨架小的几种都对；误差离 atol = 1e-3、rtol = 1e-4 还远。没有 g++ 时跳过。
真卡上的耗时和星级阈值留给 R-08。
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

import pytest

import hello_gpu as hg
from hello_gpu.hip import HIPKernel
from hello_gpu.lab import Timing
from hello_gpu.registers import Occupancy

SOURCE = Path(__file__).resolve().parents[1] / "src"
NOTEBOOK = Path(__file__).resolve().parents[2] / "src" / "trial" / "gemm-tiling.md"


def _cells(lang: str, route: str) -> list[str]:
    """Notebook 源文件里 ```<lang> route=<route> …``` 围栏里的代码，按出现的顺序。"""
    text = NOTEBOOK.read_text(encoding="utf-8")
    return re.findall(rf"```{lang} route={route}[^\n]*\n(.*?)```", text, re.S)


def _hip(name: str) -> str:
    """HIP 版定义 __global__ void name(…) 的那个单元。"""
    return next(cell for cell in _cells("hip", "hip") if re.search(rf"__global__ void {name}\(", cell))


def _with_t(source: str, t: int) -> str:
    """把源码里 constexpr int T = …; 换成 t（同 hg.variant）。"""
    changed, count = re.subn(r"constexpr int T = \d+;", f"constexpr int T = {t};", source)
    assert count == 1
    return changed


def _triton_kernels() -> str:
    """Triton 版定义 matmul_kernel 和启动它的 matmul 的两个单元。"""
    return "\n\n".join(cell for cell in _cells("python", "triton")
                       if "@triton.jit" in cell or cell.startswith("def matmul("))


#: 动手第二段 HIP 版的四种分块（同 Notebook）。
PLANS = {f"T={t}": dict(BM=16 * t, BN=16 * t, BK=16, threads=256) for t in (1, 2, 4, 8)}


# ---------------------------------------------------------------- hg.tiles

def test_tiles_account_for_reuse_reads_lds_and_groups(capsys):
    board = hg.tiles(PLANS, M=2048, N=2048, K=2048, cus=64, plot=False)
    table = board.table
    assert list(table["per_thread"]) == [1, 4, 16, 64]
    assert list(table["reuse_a"]) == list(table["reuse_b"]) == [16, 32, 64, 128]
    assert list(table["intensity"]) == [4, 8, 16, 32]  # BM·BN ÷ (2·(BM + BN))
    assert table.loc["T=1", "read_bytes"] == 4 * 2048 * (2048 * 128 + 2048 * 128)  # A、B 各读 128 遍
    assert list(table["read_times"]) == [128, 64, 32, 16]
    assert list(table["lds"]) == [2048, 4096, 8192, 16384]
    assert list(table["groups"]) == [16384, 4096, 1024, 256]
    assert list(table["per_cu"]) == [256, 64, 16, 4]
    out = capsys.readouterr().out
    assert "16 × 16 × 16" in out and "4.29 GB（128 倍）" in out and "256（每个 CU 4）" in out
    assert "VGPR" not in out and "TFLOPS" not in out  # 没并实测和占用率，就不列这几列


def test_tiles_count_partial_tiles_at_the_edges():
    board = hg.tiles({"64 × 32": dict(BM=64, BN=32, BK=8, threads=128)}, M=1000, N=100, K=3, cus=64, plot=False)
    row = board.table.loc["64 × 32"]
    assert row["groups"] == 16 * 4  # ceil(1000 / 64) × ceil(100 / 32)
    assert row["read_bytes"] == 4 * 3 * (1000 * 4 + 100 * 16)  # A 读 ceil(N / BN) = 4 遍，B 读 ceil(M / BM) = 16 遍
    assert row["read_times"] == pytest.approx(row["read_bytes"] / (4 * (1000 * 3 + 3 * 100)))
    assert row["intensity"] == pytest.approx(64 * 32 / (2 * 96))
    assert row["per_thread"] == 16


def test_tiles_take_triton_launch_parameters(capsys, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # 当作没有 GPU：有卡时 hg.tiles 读这张卡的 CU 数
    plans = {f"num_stages={s}": dict(BM=64, BN=64, BK=16, num_warps=4, num_stages=s) for s in (1, 2, 3)}
    plans["太大"] = dict(BM=256, BN=256, BK=64, num_warps=8)
    board = hg.tiles(plans, M=1024, N=1024, K=1024, plot=False)
    assert list(board.table["threads"]) == [128, 128, 128, 256]  # num_warps × 32
    assert list(board.table["buffers"]) == [1, 1, 2, 1]  # Triton 的 AMD 后端：num_stages − 1 份，至少 1 份
    assert list(board.table["lds"]) == [8192, 8192, 16384, 131072]
    out = capsys.readouterr().out
    assert "16 KB（2 份）" in out and "128 KB ✗" in out and "启动不了" in out
    assert "每个 CU" not in out  # 没有 GPU、也没写 cus：不列每个 CU 几组


def _timing(ms: float) -> Timing:
    return Timing("t", ms, ms, ms, (ms,), None)


def _occupancy(vgpr: int, lds: int, waves: float) -> Occupancy:
    return Occupancy("k", "gfx1201", 32, 256, True, vgpr, vgpr, lds, None, 0, 0, 0, {}, waves, int(waves), 1024,
                     "VGPR", 8, None)


class _Measured:
    """像 hg.rounds()、hg.compare() 的结果：有 timings。"""

    def __init__(self, timings):
        self.timings = timings


@pytest.mark.parametrize("wrap", [_Measured, dict])
def test_tiles_join_measured_speed_and_built_resources(wrap, capsys):
    occupancy = {"T=1": _occupancy(44, 2048, 16), "T=8": _occupancy(113, 16384, 12), "T=16": _occupancy(200, 1, 4)}
    measured = wrap({"T=1": _timing(12.0), "T=8": _timing(2.0), "多出来的": _timing(1.0)})
    board = hg.tiles(PLANS, M=2048, N=2048, K=2048, cus=64, measured=measured, occupancy=occupancy, plot=False)
    table = board.table
    assert table.loc["T=8", "tflops"] == pytest.approx(2 * 2048**3 / 2.0 / 1e9)  # 2·M·N·K ÷ 中位数
    assert table.loc["T=8", "median_ms"] == 2.0
    assert table.loc["T=8", "vgpr"] == 113 and table.loc["T=8", "waves"] == 12 and table.loc["T=8", "built_lds"] == 16384
    assert math.isnan(table.loc["T=2", "tflops"]) and math.isnan(table.loc["T=2", "vgpr"])
    out = capsys.readouterr().out
    assert "算力 TFLOPS" in out and "住几个 wave" in out and "—" in out
    assert "measured 里的 多出来的 不在 plans 里" in out and "occupancy 里的 T=16 不在 plans 里" in out


def test_tiles_plot_only_measured_rows():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    hg.tiles(PLANS, M=64, N=64, K=64, measured={"T=2": _timing(1.0)})
    assert len(plt.get_fignums()) == 1
    axes = plt.gcf().axes[0]
    assert list(axes.lines[0].get_xdata()) == [8]  # 只有 T=2 一个点，横轴是它的算术强度
    plt.close("all")
    hg.tiles(PLANS, M=64, N=64, K=64)
    hg.tiles(PLANS, M=64, N=64, K=64, measured={"T=2": _timing(1.0)}, plot=False)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("plans,options,error,message", [
    ({}, {}, TypeError, "至少一种"),
    ({"a": [16, 16, 16]}, {}, TypeError, "写成 dict"),
    ({"a": dict(BM=16, BN=16, threads=256)}, {}, ValueError, "缺少 BK"),
    ({"a": dict(BM=16, BN=16, BK=16)}, {}, ValueError, "threads=.*num_warps="),
    ({"a": dict(BM=16, BN=16, BK=16, threads=256, num_warps=8)}, {}, ValueError, "threads 和 num_warps 只写一个"),
    ({"a": dict(BM=16, BN=16, BK=16, threads=256, buffers=2, num_stages=3)}, {}, ValueError, "只写一个"),
    ({"a": dict(BM=16, BN=16, BK=16, threads=256, stages=2)}, {}, ValueError, "不认识 stages"),
    ({"a": dict(BM=0, BN=16, BK=16, threads=256)}, {}, ValueError, "BM 要是正整数"),
    ({"a": dict(BM=16.0, BN=16, BK=16, threads=256)}, {}, ValueError, "BM 要是正整数"),
    ({"a": dict(BM=True, BN=16, BK=16, threads=256)}, {}, ValueError, "BM 要是正整数"),
    (PLANS, {"M": 0}, ValueError, "M 要是正整数"),
    (PLANS, {"cus": 0}, ValueError, "cus 要是正整数"),
    (PLANS, {"measured": {"T=1": 1.0}}, TypeError, "measured 要是"),
    (PLANS, {"occupancy": {"T=1": 1.0}}, TypeError, "occupancy 要是"),
    (PLANS, {"plot": "yes"}, TypeError, "plot 只能写"),
])
def test_bad_tiles_say_what_to_write(plans, options, error, message):
    with pytest.raises(error, match=message):
        hg.tiles(plans, **{"M": 64, "N": 64, "K": 64, **options})


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


def _kernel(tmp_path, name, source=None, entry=None):
    entry = entry or name
    config = {"preset": "matmul_f32", "entry": entry, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source or _hip(entry), object(), "test", tmp_path / name, 0.0, False, config)


#: 挑战的一种三颗星方向的参考解法（Notebook 里不给，读者自己写）：一组 256 个线程，每个线程算 4 × 4 个数（64 × 64 的块），
#: LDS 放两份（双缓冲），读 A、B 出界的放 0，写 C 出界的不写。
SOLUTION = """\
constexpr int T = 4; constexpr int BM = 16 * T; constexpr int BN = 16 * T;
__global__ void mine(const float* a, const float* b, float* c, int M, int N, int K) {
    __shared__ float as[2][16][BM], bs[2][16][BN];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16, row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[T][T] = {}, ra[T], rb[T];
    int tiles = (K + 15) / 16;
    for (int t = -1; t < tiles; ++t) {
        if (t >= 0) for (int i = 0; i < T; ++i) { as[t % 2][tx][ty * T + i] = ra[i]; bs[t % 2][ty][tx + 16 * i] = rb[i]; }
        __syncthreads();
        if (t + 1 < tiles) for (int i = 0; i < T; ++i) {
            int r = row0 + ty * T + i, ka = 16 * (t + 1) + tx, kb = 16 * (t + 1) + ty, cb = col0 + tx + 16 * i;
            ra[i] = r < M && ka < K ? a[r * K + ka] : 0.0f;
            rb[i] = kb < K && cb < N ? b[kb * N + cb] : 0.0f;
        }
        if (t >= 0) for (int k = 0; k < 16; ++k) for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j)
            acc[i][j] += as[t % 2][k][ty * T + i] * bs[t % 2][k][tx * T + j];
    }
    for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) {
        int r = row0 + ty * T + i, cc = col0 + tx * T + j;
        if (r < M && cc < N) c[r * N + cc] = acc[i][j];
    }
}
"""


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_matches_what_the_notebook_says(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    # 动手第一段：naive 每做一次乘加，发两条读显存的指令
    naive = hg.isa(_kernel(tmp_path, "naive"), listing=False).line("acc += a[")
    ops = list(naive.table["op"])
    loads, fmas = sum(op.startswith("global_load") for op in ops), sum("fma" in op for op in ops)
    assert fmas >= 1 and loads == 2 * fmas
    # 动手第二段：T 到 8 都没有 scratch；VGPR 跟着 T 涨，T = 8 时住的 wave 变少；LDS 是 2·16·16T·4 字节
    tiled = hg.occupancy(_kernel(tmp_path, "tiled"), T=[1, 2, 4, 8])
    assert [tiled[f"T={t}"].scratch for t in (1, 2, 4, 8)] == [0, 0, 0, 0]
    assert [tiled[f"T={t}"].lds for t in (1, 2, 4, 8)] == [2048 * t for t in (1, 2, 4, 8)]
    vgprs = [tiled[f"T={t}"].vgpr for t in (1, 2, 4, 8)]
    assert vgprs == sorted(vgprs) and tiled["T=8"].waves < tiled["T=1"].waves
    # T = 4 的 acc[i][j] += 那一行：读 LDS 是 ds_load_b128，乘加是 v_dual_fmac_f32
    t4 = _kernel(tmp_path, "tiled_t4", _with_t(_hip("tiled"), 4), entry="tiled")
    compute = set(hg.isa(t4, listing=False).line("acc[i][j] +=").table["op"])
    assert "ds_load_b128" in compute and "v_dual_fmac_f32" in compute
    # 动手第三段：tiled 读进 LDS 的那一行读完就等；double_buf 这一行只发出读，等在下一圈开头那一行
    loaded = set(hg.isa(t4, listing=False).line("as[tx][ty * T + i] = a").table["op"])
    assert any(op.startswith("global_load") for op in loaded) and "s_wait_loadcnt" in loaded
    assert any(op.startswith("ds_store") for op in loaded)
    double = hg.isa(_kernel(tmp_path, "double_buf"), listing=False)
    issued, waited = set(double.line("ra[i] = a").table["op"]), set(double.line("= ra[i]").table["op"])
    assert any(op.startswith("global_load") for op in issued) and "s_wait_loadcnt" not in issued
    assert "s_wait_loadcnt" in waited and any(op.startswith("ds_store") for op in waited)
    both = hg.occupancy(_kernel(tmp_path, "double_buf"), T=[4, 8])
    assert [both[f"T={t}"].lds for t in (4, 8)] == [2 * tiled[f"T={t}"].lds for t in (4, 8)]
    assert [both[f"T={t}"].scratch for t in (4, 8)] == [0, 0]
    # 挑战：mine 的骨架和参考解法都编得过，参考解法没有 scratch
    assert hg.occupancy(_kernel(tmp_path, "mine")).scratch == 0
    assert hg.occupancy(_kernel(tmp_path, "solution", SOLUTION, entry="mine")).scratch == 0


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编

TRITON_COMPILE = '''\
import contextlib
import io
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
from kernels import matmul_kernel


def build(BM, BN, BK, num_warps, num_stages=1):
    """像真启动时一样特化：指针的地址是 16 的倍数；M、N、K 当 2048 这样的 16 的倍数。"""
    names = list(matmul_kernel.arg_names)
    constexprs = {"BM": BM, "BN": BN, "BK": BK}
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=matmul_kernel, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32),
                          options={"num_warps": num_warps, "num_stages": num_stages})


kernels = {"16 × 16": build(16, 16, 16, 1), "64 × 64": build(64, 64, 16, 4),
           "32×32 · 1 个 wave": build(32, 32, 8, 1), "64×64 · 4 个 wave": build(64, 64, 8, 4),
           "128×128 · 8 个 wave": build(128, 128, 8, 8), "128×128 · 4 个 wave": build(128, 128, 8, 4)}
kernels |= {f"num_stages={s}": build(64, 64, 16, 4, s) for s in (1, 2, 3)}
result = {}
with contextlib.redirect_stdout(io.StringIO()):
    occupancy = hg.occupancy(kernels)
    for name, kernel in kernels.items():
        isa = hg.isa(kernel, listing=False)
        result[name] = {"lds": occupancy[name].lds, "scratch": occupancy[name].scratch,
                        "load": sorted(set(isa.line("a = tl.load").table["op"])),
                        "dot": sorted(set(isa.line("tl.dot").table["op"])),
                        "ttgir": isa.stages("a = tl.load").stages["ttgir"]}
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


def test_triton_dot_goes_through_lds_and_num_stages_adds_copies(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    # 动手第一、二段：tl.dot 经过 LDS。a = tl.load 那一行读显存、放进 LDS、再按 tl.dot 要的排法读出来（ds_load_b128）；
    # tl.dot 那一行只剩乘加（v_dual_fmac_f32）
    for name, found in result.items():
        assert found["lds"] > 0, name
        assert {"buffer_load_b128", "ds_store_b128", "ds_load_b128"} <= set(found["load"]), name
        assert "v_dual_fmac_f32" in found["dot"] and not any(op.startswith("ds_") for op in found["dot"]), name
    # 动手第二段：128 × 128 只派 4 个 wave，每个线程算 128 个数，寄存器放不下；别的都放得下
    assert result["128×128 · 4 个 wave"]["scratch"] > 0
    assert all(result[name]["scratch"] == 0 for name in ("32×32 · 1 个 wave", "64×64 · 4 个 wave", "128×128 · 8 个 wave"))
    # 动手第三段：num_stages 是 1、2、3 时 LDS 8、8、16 KB；TTGIR 里 A 那一块放 1、2 份（num_stages=1 不先分配）
    assert [result[f"num_stages={s}"]["lds"] for s in (1, 2, 3)] == [8192, 8192, 16384]
    two, three = "\n".join(result["num_stages=2"]["ttgir"]), "\n".join(result["num_stages=3"]["ttgir"])
    assert "1x64x16xf32" in two and "2x64x16xf32" in three
    assert all(word in three for word in ("ttg.local_alloc", "amdg.buffer_load", "ttg.local_store", "ttg.memdesc_index"))


TRITON_INTERPRET = '''\
import json

import torch

from kernels import matmul

torch.manual_seed(0)
configs = {"16 × 16": dict(BM=16, BN=16, BK=16, num_warps=1), "64 × 64": dict(BM=64, BN=64, BK=16, num_warps=4),
           "128 × 64 · num_stages=3": dict(BM=128, BN=64, BK=8, num_warps=8, num_stages=3)}
# 挑战的七种形状；1000 × 1 乘 1 × 1000、1031 × 515 乘 515 × 2049 换成同样形状、小一些的：解释器里一个 program 一个 program 地跑
shapes = [((1, 1), (1, 1)), ((1, 1000), (1000, 1)), ((100, 1), (1, 130)), ((64, 64), (64, 64)), ((33, 65), (65, 17)),
          ((129, 4097), (4097, 31)), ((131, 67), (67, 259))]
result = {}
for name, config in configs.items():
    for left, right in shapes:
        whole_a, whole_b = torch.randint(-4, 5, left).float(), torch.randint(-4, 5, right).float()
        out = torch.full((left[0], right[1]), float("nan"))
        matmul(whole_a, whole_b, out, **config)
        exact = bool(torch.equal(out, (whole_a.double() @ whole_b.double()).float()))
        a, b = torch.randn(left), torch.randn(right)
        out = torch.full((left[0], right[1]), float("nan"))
        matmul(a, b, out, **config)
        reference = a.double() @ b.double()
        ratio = float(((out.double() - reference).abs() / (1e-3 + 1e-4 * reference.abs())).max())
        result[f"{name} {left} {right}"] = [exact, ratio]
print("RESULT " + json.dumps(result))
'''


def test_triton_matmul_is_right_for_every_challenge_shape_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    for name, (exact, ratio) in result.items():
        assert exact, name  # 小整数：逐位相同
        assert ratio < 0.5, (name, ratio)  # 误差离 atol = 1e-3、rtol = 1e-4 还远


# ---------------------------------------------------------------- Notebook 的 HIP kernel：编成 CPU 程序跑

#: 在 CPU 上跑 matmul_f32 写法的 HIP kernel 的小外壳：一组的线程是真线程，__syncthreads 是 std::barrier。一次启动起 block 个
#: 线程，组按 blockIdx.y、blockIdx.x 的顺序一个一个跑：每个线程跑完一组，在同一道 barrier 上等齐了再跑下一组（__shared__ 是
#: 函数里的 static，大家共用；先 return 的线程也要等）。只够跑这一关的几个 kernel，不是 HIP 的实现。
HOST_SHIM = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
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
template <class Kernel>
void launch(Kernel kernel, int bm, int bn, unsigned block, const float* a, const float* b, float* c, int M, int N, int K) {
    gridDim = {unsigned((N + bn - 1) / bn), unsigned((M + bm - 1) / bm), 1};
    blockDim = {block, 1, 1};
    std::barrier<> barrier(block);
    block_barrier = &barrier;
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
static void run(Kernel kernel, const char* name, int bm, int bn, int M, int N, int K, bool exact) {
    std::mt19937 random(M * 131 + N * 7 + K);
    std::normal_distribution<float> normal;
    std::vector<float> a(M * K), b(K * N), c(M * N, NAN);
    for (auto* m : {&a, &b})
        for (auto& v : *m) v = exact ? float(int(random() % 9) - 4) : normal(random);
    launch(kernel, bm, bn, 256u, a.data(), b.data(), c.data(), M, N, K);
    bool ok = true;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) sum += double(a[i * K + k]) * b[k * N + j];
            double error = std::fabs(c[i * N + j] - sum);
            if (exact) ok = ok && error == 0.0;  // 小整数：逐位相同
            else { worst = std::max(worst, error / (1e-3 + 1e-4 * std::fabs(sum))); ok = ok && !std::isnan(c[i * N + j]); }
        }
    report(ok, name, M, N, K);
}
// 动手的 kernel 不查越界：M、N 是 128 的整数倍（T = 8 的块），K 是 16 的整数倍；K 走 3 圈，双缓冲的两份 LDS 都轮到、第一份还用第二遍
#define DRILL(space, name) run(space::name, #space, space::BM, space::BN, 128, 256, 48, true)
template <class Kernel>
static void shapes(Kernel kernel, const char* name, int bm, int bn, bool every) {
    // M、N、K：挑战的七种形状；最后一种在 Notebook 里是 1031 × 2049 × 515，这里换成同样都不是块的整数倍、小一些的
    // 131 × 259 × 67：CPU 上一组 256 个线程每次同步都要等齐，组多了跑得太久
    const int cases[][3] = {{1, 1, 1}, {1, 1, 1000}, {1000, 1000, 1}, {64, 64, 64}, {33, 17, 65}, {129, 31, 4097},
                            {131, 259, 67}};
    for (auto& s : cases) {
        bool small = s[0] * s[1] <= 64 * 64;  // 一个线程算一个数的写法，组多的两种只给参考解法跑
        if (every || small) run(kernel, name, bm, bn, s[0], s[1], s[2], false);
        if (small) run(kernel, name, bm, bn, s[0], s[1], s[2], true);
    }
}
int main() {
    DRILL(k_naive, naive);
    DRILL(k_tiled_1, tiled); DRILL(k_tiled_2, tiled); DRILL(k_tiled_4, tiled); DRILL(k_tiled_8, tiled);
    DRILL(k_double_1, double_buf); DRILL(k_double_2, double_buf); DRILL(k_double_4, double_buf); DRILL(k_double_8, double_buf);
    shapes(k_naive::naive, "naive", k_naive::BM, k_naive::BN, false);
    shapes(k_mine::mine, "mine", k_mine::BM, k_mine::BN, false);
    shapes(k_solution::mine, "solution", k_solution::BM, k_solution::BN, true);
    std::printf("WORST %.6f\n", worst);
    std::printf("RESULT %d %d\n", passes, failures);
    return failures != 0;
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {"naive": _hip("naive"), "mine": _hip("mine"), "solution": SOLUTION}
    for t in (1, 2, 4, 8):
        sources[f"tiled_{t}"] = _with_t(_hip("tiled"), t)
        sources[f"double_{t}"] = _with_t(_hip("double_buf"), t)
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=1200)
    assert done.returncode == 0, done.stdout[-3000:]
    passes = int(re.search(r"RESULT (\d+) 0", done.stdout).group(1))
    # 动手的 9 个 kernel 各一次整数矩阵；挑战的参考解法七种形状，naive 和 mine 的骨架小的 5 种；小的 5 种再各跑一次整数
    assert passes == 9 + (7 + 5) + 2 * (5 + 5)
    # 挑战的误差：正态分布的数据，离 atol = 1e-3、rtol = 1e-4 还远
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.5

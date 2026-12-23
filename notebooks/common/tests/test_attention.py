"""3-9 Attention（在线 Softmax 与分块）在没有 GPU 的机器上能验证的部分，顺带核对 Notebook 里 kernel 的写法。

- hg.online 是纯 Python：Notebook 动手第一段的 step 在它的数据上每一块都对，m 每块都变大、α 小于 1；block 换成 1、16，O
  一样；把 acc * alpha 改成 acc，它指出第 2 块读完 acc 不对；m、l 写错、出现 nan、返回的东西不对时说得出哪里不对。
- hg.sdpa 在 CPU 上把三个后端各试一遍：用不了的写出原因（ROCm 上按 PyTorch 警告里的分段取那个后端的原因），能用的返回无参
  函数；输入不对时报中文说明。hg.traffic（2-7）数 Notebook 的 naive：四个算子，中间结果是六次 N × L 的读写。
- 有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）时，Notebook 的 HIP kernel 为 gfx1201 真编一遍，核对正文说的：
  tile16 的分数那一行 4 条 global_load_b128、4 条 WMMA，乘 V 那一行 32 条 2 字节的读、acc 换基准的乘法、4 条 WMMA，权重那一行
  8 个 v_exp_f32、__shfl_xor 是 ds_bpermute_b32，循环里不写显存；row 没有 WMMA；都没有 scratch；参考解法 LDS 4 KB。
- Notebook 的 HIP kernel 原样编成 CPU 程序（g++ 加一个小的 HIP 外壳：一组的线程是真线程，__syncthreads 是 std::barrier；
  WMMA 和 __shfl_xor 是一个 wave 的 32 个线程碰头，WMMA 按 ISA 7.12.2 节的排法算，同 test_matrix.py）：row、tile16、mine
  的骨架和一种三颗星方向的参考解法在 FP16 的随机数据上和 FP64 照定义算的比，误差离 atol = rtol = 2e-3 还远；参考解法挑战的
  七种形状都对（两种大的换成同样都不是 16 的倍数、小一些的）。没有 g++ 时跳过。
- 装了 Triton 时，Notebook 的 Triton kernel 用 Triton 自己的编译器为 gfx1201 真编（不启动、不要 GPU），核对 tile_kernel 的
  两个 tl.dot 各是 16 条 WMMA（64 × 64、4 个 wave）、K 经过 LDS、合一行时有 v_permlanex16_b32，row_kernel 没有 WMMA；再在
  Triton 解释器里（CPU）跑挑战的七种形状（两种大的换成小一些的），核对 row、tile 和 mine 的骨架算得对。
真卡上的耗时、星级阈值、PyTorch 在这张卡上能用哪几个 SDPA 后端留给 R-08。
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
import torch
import torch.nn.functional as F

import hello_gpu as hg
from hello_gpu import attention, lab
from hello_gpu.hip import HIPKernel
from hello_gpu.lab import Timing

SOURCE = Path(__file__).resolve().parents[1] / "src"
NOTEBOOK = Path(__file__).resolve().parents[2] / "src" / "trial" / "attention.md"


def _cells(lang: str, route: str | None) -> list[str]:
    """Notebook 源文件里 ```<lang> route=<route> …``` 围栏里的代码（route=None：两版共用、没写 route 的），按出现的顺序。"""
    text = NOTEBOOK.read_text(encoding="utf-8")
    pattern = rf"```{lang} route={route}[^\n]*\n(.*?)```" if route else rf"```{lang}\n(.*?)```"
    return re.findall(pattern, text, re.S)


def _hip(name: str) -> str:
    """HIP 版定义 __global__ void name(…) 的那个单元。"""
    return next(cell for cell in _cells("hip", "hip") if re.search(rf"__global__ void {name}\(", cell))


def _shared(start: str) -> str:
    """两版共用、以 start 开头（或含有 start）的那个 Python 单元。"""
    return next(cell for cell in _cells("python", None) if cell.startswith(start) or start in cell)


def _walk(step_cell: str | None = None, **options):
    """照 Notebook 动手第一段跑一遍：step 那个单元（可以换掉）和造数据、调用 hg.online 的那个单元。"""
    space = {"torch": torch, "hg": hg}
    exec(step_cell or _shared("def step("), space)
    data = _shared("walk = hg.online(")
    if options:
        data = data.replace("block=4)", ", ".join(f"{key}={value!r}" for key, value in options.items()) + ")")
    torch.manual_seed(0)
    exec(data, space)
    return space["walk"], space


# ---------------------------------------------------------------- hg.online：一块一块地推

def test_notebook_step_is_right_and_the_max_rises_every_block(capsys):
    walk, _ = _walk()
    assert walk.ok and walk.error < 1e-14
    table = walk.table
    assert list(table["keys"]) == ["0–3", "4–7", "8–11", "12–15"]
    assert table["alpha"].iloc[0] == 0 and (table["alpha"].iloc[1:] < 1).all()  # 正文：每读一块 m 都变大，α 小于 1
    assert table["m"].is_monotonic_increasing and table["m"].iloc[-1] == table["block_max"].max()
    out = capsys.readouterr().out
    assert "✓ 读完：O = acc / l" in out and "先存下 16 个分数" in out and "一块 4 个，一共 4 块" in out


def test_block_size_does_not_change_the_output():
    outputs = [_walk(block=block)[0].out for block in (1, 4, 16, 5)]
    for out in outputs[1:]:
        assert torch.allclose(out, outputs[0], rtol=0, atol=1e-12)


def test_forgetting_to_rescale_acc_is_caught_at_block_two(capsys):
    # 正文：把 step 里的 acc * alpha 改成 acc，hg.online 指出第 2 块读完 acc 就不对了
    cell = _shared("def step(")
    assert cell.count("acc * alpha") == 1
    walk, _ = _walk(cell.replace("acc * alpha", "acc"))
    assert not walk.ok and walk.problem.startswith("第 2 块读完，acc[")
    assert list(walk.table["ok"]) == [True, False, False, False]
    assert "旧的 acc 也要换到新的基准上" in capsys.readouterr().out


def test_wrong_steps_on_the_notebook_data_say_which_state_went_wrong():
    # l 没换基准：第 2 块读完 l 就不对
    walk, _ = _walk("def step(m, l, acc, s, v):\n    m_new = torch.maximum(m, s.max()); p = torch.exp(s - m_new)\n"
                    "    return m_new, l + p.sum(), acc * torch.exp(m - m_new) + p @ v\n")
    assert not walk.ok and walk.problem.startswith("第 2 块读完，l 是") and "旧的 l 换到新的基准上了吗" in walk.problem
    # m 一直是 -inf：e^(s - (-inf)) 是 inf，第一块读完就有 inf
    walk, _ = _walk("def step(m, l, acc, s, v):\n    p = torch.exp(s - m)\n    return m, l + p.sum(), acc + p @ v\n")
    assert not walk.ok and walk.problem.startswith("第 1 块读完") and "inf 或 nan" in walk.problem


def test_a_max_that_forgets_earlier_blocks_is_caught():
    # m 只记这一块的最大值：Notebook 的数据一块比一块大，碰巧看不出来；换成先大后小的分数
    space = {"torch": torch}
    exec("def step(m, l, acc, s, v):\n    m_new = s.max(); a = torch.exp(m - m_new); p = torch.exp(s - m_new)\n"
         "    return m_new, l * a + p.sum(), acc * a + p @ v\n", space)
    q = torch.randn(4, dtype=torch.float64)
    k = torch.stack([q * 2, q, q / 2, -q])
    result = hg.online(space["step"], q, k, torch.randn(4, 4, dtype=torch.float64), block=1)
    assert result.problem.startswith("第 2 块读完，m 是") and "读过的分数里最大的是" in result.problem


def test_float32_inputs_use_a_looser_tolerance():
    q, k, v = torch.randn(8), torch.randn(40, 8), torch.randn(40, 8)
    _, space = _walk()
    assert hg.online(space["step"], q, k, v, block=8).ok


@pytest.mark.parametrize("step,args,options,error,message", [
    (lambda m, l, acc, s, v: (m, l), None, {}, TypeError, r"要返回 \(m, l, acc\) 三样"),
    (lambda m, l, acc, s, v: (s.max(), l, acc[:3]), None, {}, ValueError, "acc 要有 d = 8 个数"),
    (lambda m, l, acc, s, v: (s, l, acc), None, {}, ValueError, "m 要是 1 个数"),
    ("step", None, {}, TypeError, "step 要是一个函数"),
    (None, (torch.randn(2, 8),), {}, ValueError, r"q 要是一维的 \(d,\)"),
    (None, (torch.randn(8), torch.randn(16, 4)), {}, ValueError, "d = 8"),
    (None, (torch.randn(8), torch.randn(16, 8), torch.randn(15, 8)), {}, ValueError, "一样多行"),
    (None, (torch.arange(8),), {}, TypeError, "浮点数"),
    (None, None, {"block": 0}, ValueError, "block 是一块几个 key"),
    (None, None, {"scale": -1.0}, ValueError, "scale 要是有限的正数"),
])
def test_bad_online_calls_say_what_to_write(step, args, options, error, message):
    defaults = [torch.randn(8), torch.randn(16, 8), torch.randn(16, 8)]
    inputs = list(args or ()) + defaults[len(args or ()):]
    _, space = _walk()
    with pytest.raises(error, match=message):
        hg.online(space["step"] if step is None else step, *inputs, **options)


# ---------------------------------------------------------------- hg.sdpa：库实现的几个后端

def test_sdpa_tries_each_backend_and_returns_what_works(capsys):
    q, k, v = torch.randn(2, 33, 16), torch.randn(2, 47, 16), torch.randn(2, 47, 16)
    libs = hg.sdpa(q, k, v)
    expect = torch.softmax(q @ k.mT / 4, dim=-1) @ v
    assert list(libs)[0] == "torch" and "math" in libs  # MATH 哪里都能用
    for name, run in libs.items():
        assert torch.allclose(run(), expect, atol=1e-5), name
    table = libs.table
    assert list(table.index) == ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"]
    assert table.loc["MATH", "usable"] and table.loc["MATH", "error"] < 1e-5
    for backend, row in table.iterrows():  # 用不了的不在返回的名字里，写着原因
        assert (row["name"] in libs) == row["usable"] and (row["usable"] or row["reason"])
    assert libs.default in {"MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "OVERRIDEABLE"}
    out = capsys.readouterr().out
    assert "不指定后端时默认挑：" in out and "S、P 都写进显存" in out and "返回的名字：torch（不指定后端）" in out


def test_sdpa_reason_is_the_section_of_the_forced_backend():
    # CUDA / ROCm 上用不了指定的后端时，PyTorch 先按后端分段给警告，再抛 RuntimeError
    messages = ["Memory efficient kernel not used because:", "Mem efficient attention requires last dimension to be "
                "divisible by 8", "Flash attention kernel not used because:",
                "Flash attention was not compiled for current AMD GPU architecture. Attempting to run on architecture "
                "gfx1201", "cuDNN attention kernel not used because:", "cuDNN is not supported on ROCm"]
    error = RuntimeError("No available kernel. Aborting execution.")
    assert attention._reason(messages, "Flash attention", error).startswith("Flash attention was not compiled")
    assert attention._reason(messages, "Memory efficient", error).endswith("divisible by 8")
    assert attention._reason([], "Flash attention", error) == "RuntimeError: No available kernel. Aborting execution."
    assert attention._reason(messages, None, error).startswith("RuntimeError")
    # AOTriton 把这张卡标成实验性的支持时，PyTorch 挑后端时给 FLASH、EFFICIENT 各警告一次（TORCH_WARN_ONCE），不在分段里，
    # 指定后端再跑时分段就空了：各用说自己的那一条
    flash = ("Flash Efficient attention on Current AMD GPU is still experimental. Enable it with "
             "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.")
    mem = ("Mem Efficient attention on Current AMD GPU is still experimental. Enable it with "
           "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1.")
    empty = [flash, mem, "Memory efficient kernel not used because:", "Flash attention kernel not used because:",
             "cuDNN attention kernel not used because:"]
    reasons = {name: attention._reason(empty, title, error, alone=alone) for name, _, title, alone in attention._BACKENDS}
    assert reasons["FLASH_ATTENTION"] == flash and reasons["EFFICIENT_ATTENTION"] == mem
    # 不在分段里的警告没有一条是说这个后端的：都写上
    assert attention._reason([flash], "Memory efficient", error, alone="Mem Efficient attention") == flash


def test_sdpa_records_a_backend_that_raises(monkeypatch, capsys):
    real = F.scaled_dot_product_attention

    def picky(q, k, v, **kwargs):
        from torch.nn.attention import _cur_sdpa_kernel_backends, SDPBackend

        if _cur_sdpa_kernel_backends() == [SDPBackend.FLASH_ATTENTION]:
            import warnings

            warnings.warn("Flash attention kernel not used because:")
            warnings.warn("Flash attention was not compiled for current AMD GPU architecture.")
            raise RuntimeError("No available kernel. Aborting execution.")
        return real(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", picky)
    libs = hg.sdpa(torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 4, 8))
    assert "flash" not in libs and not libs.table.loc["FLASH_ATTENTION", "usable"]
    assert libs.table.loc["FLASH_ATTENTION", "reason"] == "Flash attention was not compiled for current AMD GPU architecture."
    assert "FLASH_ATTENTION 用不了：Flash attention was not compiled" in capsys.readouterr().out


@pytest.mark.parametrize("args,error,message", [
    ((torch.randn(8), torch.randn(4, 8), torch.randn(4, 8)), ValueError, "至少两维"),
    ((torch.randn(2, 4, 8), torch.randn(3, 4, 8), torch.randn(3, 4, 8)), ValueError, "前面的维"),
    ((torch.randn(4, 8), torch.randn(5, 4), torch.randn(5, 8)), ValueError, "最后一维"),
    ((torch.randn(4, 8), torch.randn(5, 8), torch.randn(6, 8)), ValueError, "一样多行"),
    ((torch.randn(4, 8), torch.randn(5, 8).half(), torch.randn(5, 8)), ValueError, "同一种类型"),
    ((torch.randn(4, 8), [[0.0] * 8] * 5, torch.randn(5, 8)), TypeError, "k 要是 torch.Tensor"),
])
def test_bad_sdpa_inputs_say_what_is_wrong(args, error, message):
    with pytest.raises(error, match=message):
        hg.sdpa(*args)


# ---------------------------------------------------------------- hg.traffic 数 Notebook 的 naive

def test_traffic_sees_the_intermediate_matrices_of_naive(monkeypatch):
    # hg.traffic 开着 TorchDispatchMode 跑算子时，PyTorch 顺带 import triton（经过 torch._inductor）：这个进程里的 triton 要按
    # 解释器的方式 import，后面在进程里用解释器跑 Triton 的单测（test_boss.py）才不受影响（见 test_assembly_triton.py 的说明）
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(lab, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(lab, "_traffic_device", lambda: "cpu")
    monkeypatch.setattr(lab, "_cached_peak", lambda device: None)
    monkeypatch.setattr(lab, "_device", lambda: {"name": "test", "gfx": "gfx1201", "cus": 64})
    monkeypatch.setattr(lab, "_time", lambda fn, label, *rest: (fn(), Timing(label, 1.0, 1.0, 1.0, (1.0,), None))[1])
    space = {"math": math, "torch": torch}
    exec(re.search(r"def naive\(.*?\n\n", _shared("def naive("), re.S).group(0), space)
    heads, n, l, d = 2, 48, 80, 64  # 同 Notebook，(batch, head, N, d)，batch 是 1
    q, k, v = torch.randn(1, heads, n, d).half(), torch.randn(1, heads, l, d).half(), torch.randn(1, heads, l, d).half()
    result = hg.traffic({"naive": lambda: space["naive"](q, k, v)}, plot=False)
    frame = result.ops["naive"]
    # 正文：四个算子，q @ k.mT 写 S，除以 √d 读 S、写一份新的，softmax 读它、写 P，@ v 读 P
    assert list(frame["op"]) == ["aten::bmm", "aten::div", "aten::_softmax", "aten::bmm"]
    matrix = heads * n * l * 2
    assert int((frame["read_temp"] + frame["write_temp"]).sum()) == 6 * matrix
    assert result.least == {"naive": 2 * heads * n * d * 2 + 2 * heads * l * d * 2}


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


def _kernel(tmp_path, name, source=None, entry=None):
    entry = entry or name
    config = {"preset": "attention_f16", "entry": entry, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source or _hip(entry), object(), "test", tmp_path / name, 0.0, False, config)


#: 挑战的一种三颗星方向的参考解法（Notebook 里不给，读者自己写）：一组 4 个 wave，各管 16 个 query，一圈 16 个 key；K 的那
#: 16 行、V 转过来的那 16 列放进 LDS，四个 wave 共用；出界的 query 读 0、不写，出界的 key 分数记 -∞、K、V 读 0。
SOLUTION = """\
constexpr int BM = 64; constexpr int D = 64;
__global__ void mine(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, int N, int L, float scale) {
    __shared__ half8 ks[16][8], vs[64][2];  // K 的 16 行（每行 8 份 half8）；V 转过来：64 维 × 16 个 key（每维 2 份）
    int t = threadIdx.x, i = t % 16, h = t / 16 % 2, r = blockIdx.x * 64 + t / 32 * 16 + i, n = blockIdx.y * N + r;
    k += blockIdx.y * L * D; v += blockIdx.y * L * D;
    half8 qf[4]; float8 acc[4] = {}; float m = -INFINITY, l = 0;
    for (int c = 0; c < 4; ++c) qf[c] = r < N ? *(const half8*)(q + n * D + 16 * c + 8 * h) : half8{};
    for (int j = 0; j < L; j += 16) {
        int kr = j + t / 8;
        ks[t / 8][t % 8] = kr < L ? *(const half8*)(k + kr * D + 8 * (t % 8)) : half8{};
        half8 vv;
        for (int e = 0; e < 8; ++e) { int key = j + 8 * (t / 64) + e; vv[e] = key < L ? v[key * D + t % 64] : (_Float16)0; }
        vs[t % 64][t / 64] = vv;
        __syncthreads();
        float8 s = {};
        for (int c = 0; c < 4; ++c) s = wmma(ks[i][2 * c + h], qf[c], s);
        float mx = m;
        for (int e = 0; e < 8; ++e) { s[e] = j + 8 * h + e < L ? s[e] * scale : -INFINITY; mx = fmaxf(mx, s[e]); }
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        float alpha = expf(m - mx), sum = 0; half8 p;
        for (int e = 0; e < 8; ++e) { p[e] = expf(s[e] - mx); sum += p[e]; }
        l = l * alpha + sum + __shfl_xor(sum, 16); m = mx;
        for (int c = 0; c < 4; ++c) acc[c] = wmma(vs[16 * c + i][h], p, acc[c] * alpha);
        __syncthreads();
    }
    if (r < N) for (int c = 0; c < 4; ++c) for (int e = 0; e < 8; ++e) o[n * D + 16 * c + 8 * h + e] = acc[c][e] / l;
}
"""


def _ops(isa, line: str) -> list[str]:
    return list(isa.line(line).table["op"])


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_matches_what_the_notebook_says(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    tile = hg.isa(_kernel(tmp_path, "tile16"), listing=False)
    # 分数那一行：K 的一行 64 维 4 条 global_load_b128，4 条 WMMA
    scores = _ops(tile, "float8 s = {}")
    assert scores.count("global_load_b128") == 4 and scores.count("v_wmma_f32_16x16x16_f16") == 4
    # 乘 V 那一行：一列上的 8 个数隔 d 个一个，4 份共 32 条 2 字节的读；acc 换基准的乘法（一个 lane 32 个数，编译器可能把
    # 一两个排到旁边那一行），大多两个装进一条 v_dual_mul_f32；4 条 WMMA
    values = _ops(tile, "half8 vt")
    assert sum(op in ("global_load_d16_b16", "global_load_d16_hi_b16") for op in values) == 32
    muls = sum(text.count("v_mul_f32") + text.count("v_dual_mul_f32") for text in tile.line("half8 vt").table["text"])
    assert values.count("v_dual_mul_f32") > values.count("v_mul_f32_e32") > 0 and 28 < muls <= 32
    assert values.count("v_wmma_f32_16x16x16_f16") == 4
    # 权重那一行：8 个 expf 各一条 v_exp_f32，前后还有十几条；__shfl_xor 是 ds_bpermute_b32
    weights = _ops(tile, "p[e] = expf")
    assert weights.count("v_exp_f32_e32") == 8 and len(weights) > 8 * 10 and "ds_bpermute_b32" in weights
    assert "ds_bpermute_b32" in _ops(tile, "mx = fmaxf(mx, __shfl")
    # 循环里不写显存：写 O 的指令都在最后写 O 的那一行
    stores = int(tile.table["op"].str.startswith("global_store").sum())
    assert stores and stores == sum(op.startswith("global_store") for op in _ops(tile, "o[n * D"))
    row = hg.isa(_kernel(tmp_path, "row"), listing=False)
    assert not any(op.startswith("v_wmma") for op in row.table["op"])
    resources = {name: hg.occupancy(_kernel(tmp_path, name), block=block)
                 for name, block in (("row", 64), ("tile16", 32), ("mine", 64))}
    assert all(result.scratch == 0 for result in resources.values())
    assert resources["tile16"].vgpr < resources["row"].vgpr  # 分块的 acc 分给 32 个 lane 一起放
    solution = hg.occupancy(_kernel(tmp_path, "solution", SOLUTION, entry="mine"), block=128)
    assert solution.scratch == 0 and solution.lds == 4096


# ---------------------------------------------------------------- Notebook 的 HIP kernel：编成 CPU 程序跑

#: 在 CPU 上跑 attention_f16 写法的 HIP kernel 的小外壳（同 test_matrix.py 的，多了 __shfl_xor 和 attention 的组数）：一组的
#: 线程是真线程，__syncthreads 是 std::barrier；一次启动起 block 个线程，组按 head、query 块的顺序一个一个跑。一个 wave 的
#: 32 个线程在 WMMA、__shfl_xor 上碰头：WMMA 各自按 ISA 7.12.2 节的排法算自己那 8 个 D，__shfl_xor 读对面那个 lane 的数。
#: half8、float8 用 GCC 的向量类型（clang 的 ext_vector_type g++ 不认）；wmma 是 attention_f16 自带的那个。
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
struct Wave { std::barrier<>* meet; half8 a[32], b[32]; float8 c[32]; float x[32]; };
static std::vector<Wave> waves;
inline float8 wmma(half8 a, half8 b, float8 c) {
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
inline float __shfl_xor(float value, int mask, int width = 32) {
    int lane = threadIdx.x % 32, index = lane ^ mask;
    if (index >= ((lane + width) & ~(width - 1))) index = lane;
    Wave& w = waves[threadIdx.x / 32];
    w.x[lane] = value;
    w.meet->arrive_and_wait();
    float got = w.x[index];
    w.meet->arrive_and_wait();
    return got;
}
template <class Kernel>
void launch(Kernel kernel, int bm, unsigned block, const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o,
            int heads, int N, int L, int D) {
    gridDim = {unsigned((N + bm - 1) / bm), unsigned(heads), 1};
    blockDim = {block, 1, 1};
    const float scale = 1.0f / std::sqrt(float(D));
    std::barrier<> barrier(block);
    block_barrier = &barrier;
    std::deque<std::barrier<>> meets;
    const unsigned count = (block + 31) / 32;
    for (unsigned w = 0; w < count; ++w) meets.emplace_back(std::min(32u, block - 32 * w));
    waves.assign(count, Wave{});
    for (unsigned w = 0; w < count; ++w) waves[w].meet = &meets[w];
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < block; ++t)
        threads.emplace_back([=, &barrier] {
            threadIdx = {t, 0, 0};
            for (unsigned y = 0; y < gridDim.y; ++y)
                for (unsigned x = 0; x < gridDim.x; ++x) {
                    blockIdx = {x, y, 0};
                    kernel(q, k, v, o, N, L, scale);
                    barrier.arrive_and_wait();
                }
        });
    for (auto& thread : threads) thread.join();
}
"""

HOST_MAIN = r"""
static int failures = 0, passes = 0;
static double worst = 0.0;  // 误差 ÷ (atol + rtol × |参考答案|) 最大是多少，atol = rtol = 2e-3
template <class Kernel>
static void run(Kernel kernel, const char* name, int bm, unsigned block, int H, int N, int L) {
    const int D = 64;
    std::mt19937 random(H * 7919 + N * 131 + L);
    std::normal_distribution<float> normal;
    std::vector<_Float16> q(size_t(H) * N * D), k(size_t(H) * L * D), v(size_t(H) * L * D);
    std::vector<_Float16> o(size_t(H) * N * D, _Float16(NAN));
    for (auto* m : {&q, &k, &v}) for (auto& x : *m) x = _Float16(normal(random));
    launch(kernel, bm, block, q.data(), k.data(), v.data(), o.data(), H, N, L, D);
    bool ok = true;
    std::vector<double> w(L);
    for (int h = 0; h < H; ++h)
        for (int n = 0; n < N; ++n) {  // FP64 照定义算：softmax(q·kᵀ/√d)·v，再存成 FP16
            double big = -INFINITY, sum = 0.0;
            for (int j = 0; j < L; ++j) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += double(q[(size_t(h) * N + n) * D + d]) * double(k[(size_t(h) * L + j) * D + d]);
                w[j] = s / 8.0; big = std::max(big, w[j]);
            }
            for (int j = 0; j < L; ++j) { w[j] = std::exp(w[j] - big); sum += w[j]; }
            for (int d = 0; d < D; ++d) {
                double want = 0.0;
                for (int j = 0; j < L; ++j) want += w[j] * double(v[(size_t(h) * L + j) * D + d]);
                want = double(_Float16(float(want / sum)));
                double got = double(o[(size_t(h) * N + n) * D + d]), ratio = std::fabs(got - want) / (2e-3 + 2e-3 * std::fabs(want));
                ok = ok && ratio <= 1.0;  // nan 也不算对
                if (ratio == ratio) worst = std::max(worst, ratio);
            }
        }
    if (ok) ++passes; else { ++failures; std::printf("FAIL %s %d %d %d\n", name, H, N, L); }
}
int main() {
    // 动手：row 任意长度都对；tile16 不查越界，N、L 是 16 的倍数
    run(k_row::row, "row", k_row::BM, 64, 2, 70, 45);
    run(k_tile::tile16, "tile16", k_tile::BM, 32, 2, 64, 48);
    run(k_tile::tile16, "tile16", k_tile::BM, 32, 1, 16, 512);
    // 挑战的七种形状（head 数、N、L）；1000 个 query、515 × 333 换成同样不是 16 的倍数、小一些的
    const int cases[][3] = {{1, 1, 1}, {1, 1, 1000}, {1, 100, 1}, {2, 64, 64}, {3, 33, 65}, {4, 17, 4097}, {2, 131, 67}};
    for (auto& c : cases) {
        run(k_solution::mine, "solution", k_solution::BM, 128, c[0], c[1], c[2]);
        if (c[0] * c[1] * c[2] <= 70000) run(k_mine::mine, "mine", k_mine::BM, 64, c[0], c[1], c[2]);  // 骨架：小的几种
    }
    std::printf("WORST %.6f\n", worst);
    std::printf("RESULT %d %d\n", passes, failures);
    return failures != 0;
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {"row": _hip("row"), "tile": _hip("tile16"), "mine": _hip("mine"), "solution": SOLUTION}
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O2", "-pthread", "-Wno-narrowing", "-Wno-psabi", "kernels.cpp",
                            "-o", "kernels"], capture_output=True, text=True, cwd=tmp_path, timeout=300)
    if built.returncode != 0 and "_Float16" in built.stderr:
        pytest.skip("这个 g++ 不认 _Float16（GCC 12 起才有）")
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=1200)
    assert done.returncode == 0, done.stdout[-3000:]
    passes = int(re.search(r"RESULT (\d+) 0", done.stdout).group(1))
    assert passes == 3 + 7 + 6  # 动手 3 次；参考解法七种形状；骨架小的 6 种
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.5  # 离 atol = rtol = 2e-3 还远


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编，解释器里算

def _triton_cells() -> str:
    """Triton 版定义 row_kernel、row、ready、tile_kernel、tile、mine 的单元。"""
    return "\n\n".join(cell for cell in _cells("python", "triton")
                       if cell.startswith(("@triton.jit", "def row(", "def tile(", "def mine(")))


TRITON_COMPILE = '''\
import contextlib
import io
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
from kernels import row_kernel, tile_kernel


def build(fn, constexprs, num_warps, num_stages=1):
    """像真启动时一样特化：指针的地址是 16 的倍数，N、L 当 4096 这样的 16 的倍数；scale 是 FP32。"""
    names = list(fn.arg_names)
    signature = {name: "constexpr" if name in constexprs else "*fp16" if name.endswith("_ptr") else
                 "fp32" if name == "scale" else "i32" for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs and name != "scale"}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32),
                          options={"num_warps": num_warps, "num_stages": num_stages})


kernels = {"row": build(row_kernel, {"D": 64, "BN": 64}, 1),
           "16×16 · 1 个 wave": build(tile_kernel, {"D": 64, "BM": 16, "BN": 16}, 1),
           "64×64 · 4 个 wave": build(tile_kernel, {"D": 64, "BM": 64, "BN": 64}, 4)}
lines = {"scores": "tl.dot(q, tl.trans(k))", "values": "l, m, acc", "max": "mx = tl.maximum", "sum": "tl.sum(k * q"}
result = {}
with contextlib.redirect_stdout(io.StringIO()):
    occupancy = hg.occupancy(kernels)
    for name, kernel in kernels.items():
        isa = hg.isa(kernel, listing=False)
        found = {}
        for key, line in lines.items():
            try:
                found[key] = list(isa.line(line).table["op"])
            except ValueError:  # 这个 kernel 里没有这一行
                found[key] = None
        result[name] = {"scratch": occupancy[name].scratch, "ops": list(isa.table["op"]), **found}
print("RESULT " + json.dumps(result))
'''


def _run_triton(tmp_path, script: str, *, interpret: bool) -> dict:
    """在子进程里跑：这个进程不 import triton（别的单测用解释器，见 test_assembly_triton.py 的说明）。"""
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    (tmp_path / "kernels.py").write_text("import torch\nimport triton\nimport triton.language as tl\n\n"
                                         + _triton_cells(), encoding="utf-8")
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


def test_triton_tile_kernel_uses_wmma_and_row_kernel_does_not(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    wmma = "v_wmma_f32_16x16x16_f16"
    # row：分数用乘加再求和，没有 WMMA
    assert not any(op.startswith("v_wmma") for op in result["row"]["ops"]) and result["row"]["sum"]
    # 64 × 64、4 个 wave：一圈 64 条 WMMA 算分数、64 条乘 V，一个 wave 各 16 条；K 经过 LDS
    tile = result["64×64 · 4 个 wave"]
    assert tile["scores"].count(wmma) == 16 and tile["values"].count(wmma) == 16
    assert "ds_store_b128" in tile["scores"] and "ds_load_b128" in tile["scores"]
    # 合一行的最大值、指数和：在两半个 wave 之间换数
    assert "v_permlanex16_b32" in tile["max"] and "v_permlanex16_b32" in tile["values"]
    # 16 × 16、1 个 wave：一圈各 4 条
    small = result["16×16 · 1 个 wave"]
    assert small["scores"].count(wmma) == 4 and small["values"].count(wmma) == 4
    assert all(item["scratch"] == 0 for item in result.values())


TRITON_INTERPRET = '''\
import json

import torch
import torch.nn.functional as F

from kernels import mine, row, tile

torch.manual_seed(0)
# 挑战的七种形状（head 数、N、L，张量同 Notebook 是 (batch 1, head, N 或 L, 64)）；4 × 17 × 4097、1000 个 query、515 × 333
# 换成同样不是 16 的倍数、小一些的：解释器里一个 program 一个 program 地跑
cases = [(1, 1, 1), (1, 1, 1000), (1, 100, 1), (2, 64, 64), (3, 33, 65), (1, 17, 4097), (2, 131, 67)]
runs = {"row": (row, {}), "16×16 · 1 个 wave": (tile, dict(BM=16, BN=16, num_warps=1)),
        "64×64 · 4 个 wave": (tile, dict(BM=64, BN=64, num_warps=4)), "mine": (mine, {})}
result = {}
for name, (fn, config) in runs.items():
    for h, n, l in cases:
        q, k, v = torch.randn(1, h, n, 64).half(), torch.randn(1, h, l, 64).half(), torch.randn(1, h, l, 64).half()
        out = torch.full((1, h, n, 64), float("nan")).half()
        fn(q, k, v, out, **config)
        reference = F.scaled_dot_product_attention(q.double(), k.double(), v.double()).half().double()
        ratio = float(((out.double() - reference).abs() / (2e-3 + 2e-3 * reference.abs())).max())
        result[f"{name} {h} {n} {l}"] = ratio
print("RESULT " + json.dumps(result))
'''


def test_triton_kernels_are_right_for_the_challenge_shapes_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    assert len(result) == 4 * 7
    for name, ratio in result.items():
        assert ratio < 0.5, (name, ratio)  # 误差离 atol = rtol = 2e-3 还远（nan 不小于 0.5）

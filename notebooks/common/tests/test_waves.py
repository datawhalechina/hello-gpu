"""hg.lanes、hg.exchanges（3-6 wave 内协作）在没有 GPU 的机器上能验证的部分，顺带核对 Notebook 里 kernel 的写法。

- hg.lanes 是纯 Python：表、从另一行拿到数的个数、图的颜色，逐个核对；写错的输入报中文说明。
- hg.exchanges 的 HIP 版换上假的 hipcc（手写的小样例汇编，不是真实的编译输出），核对分类和按源码行的列法。有 hipcc（PyTorch 的
  ROCM_HOME 或 HG_TEST_ROCM_HOME）时，Notebook 的 HIP kernel 为 gfx1201 真编一遍，核对正文说的指令：__shfl 是
  ds_bpermute_b32，DPP 并进了加法，permlanex16、readlane 按位传 float（没有 v_cvt）。
- 装了 Triton 时，Notebook 的 Triton kernel 用 Triton 自己的编译器为 gfx1201 真编（不启动、不要 GPU），核对正文说的 tl.reduce
  用 DPP、tl.associative_scan 和 tl.gather 用 ds_bpermute、派几个 wave 时多了 LDS 和 barrier；再在 Triton 解释器里（CPU）
  跑一遍，核对换数、归约、扫描和挑战的 rows_kernel 算得对。
- Notebook 的 HIP kernel 原样编成 CPU 程序（g++ 加一个小的 HIP 外壳：一组的线程是真线程，__syncthreads 是 std::barrier；
  一个 wave 的 32 个线程每换一次数都在一道 barrier 上交换，DPP、permlanex16、readlane 照 ISA 7.9 节的规则取数），核对
  exchange 每个 lane 拿到的、三种归约逐位相同、两种扫描逐位相同，naive、mine 的骨架和一种三颗星方向的参考解法扫得对，
  并且按 FP64 扫的参考答案，挑战的误差（atol = 1e-3、rtol = 1e-4）留得够。没有 g++ 时跳过。
真卡上的耗时和星级阈值留给 R-07。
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
from hello_gpu import assembly, waves
from hello_gpu.hip import HIPKernel

SOURCE = Path(__file__).resolve().parents[1] / "src"
NOTEBOOK = Path(__file__).resolve().parents[2] / "src" / "trial" / "wave-cooperation.md"


def _cells(lang: str, route: str) -> list[str]:
    """Notebook 源文件里 ```<lang> route=<route> …``` 围栏里的代码，按出现的顺序。"""
    text = NOTEBOOK.read_text(encoding="utf-8")
    return re.findall(rf"```{lang} route={route}[^\n]*\n(.*?)```", text, re.S)


def _hip(name: str) -> str:
    """HIP 版定义 __global__ void name(…) 的那个单元。"""
    return next(cell for cell in _cells("hip", "hip") if re.search(rf"__global__ void {name}\(", cell))


def _triton_kernels() -> str:
    """Triton 版定义 @triton.jit kernel 的单元（连同启动它们的函数）。"""
    return "\n\n".join(cell for cell in _cells("python", "triton") if "@triton.jit" in cell)


#: 换之前每个 lane 拿出自己的编号，七种换法各拿到谁的（正文动手第一段说的，按 ISA 7.9 节和 HIP 头文件的规则）。
LANE = range(32)
EXPECTED = {
    "__shfl_xor(v, 1)": [lane ^ 1 for lane in LANE],
    "__shfl_up(v, 1)": [max(lane - 1, 0) for lane in LANE],
    "__shfl(v, 0)": [0] * 32,
    "DPP row_shr:1": [lane - 1 if lane % 16 else -1 for lane in LANE],
    "DPP row_xmask:1": [lane ^ 1 for lane in LANE],
    "permlanex16": [lane ^ 16 for lane in LANE],
    "readlane(v, 15)": [15] * 32,
}


# ---------------------------------------------------------------- hg.lanes

def test_lanes_print_two_rows_and_count_lanes_that_crossed_rows(capsys):
    result = hg.lanes({name: torch.tensor(values, dtype=torch.float32) for name, values in EXPECTED.items()}, plot=False)
    assert result.table.loc["DPP row_shr:1", 0] == -1 and result.table.loc["DPP row_shr:1", 16] == -1
    assert result.table.loc["permlanex16"].tolist() == EXPECTED["permlanex16"]
    # 正文：__shfl_up 的 lane 16 拿到 lane 15 的；__shfl(v, 0)、readlane 的另一行；DPP 不跨行；permlanex16 全跨
    assert result.other_row.to_dict() == {"__shfl_xor(v, 1)": 0, "__shfl_up(v, 1)": 1, "__shfl(v, 0)": 16,
                                          "DPP row_shr:1": 0, "DPP row_xmask:1": 0, "permlanex16": 32,
                                          "readlane(v, 15)": 16}
    out = capsys.readouterr().out
    assert "lane 0–15（第 1 行）" in out and "lane 16–31（第 2 行）" in out
    assert re.search(r"4  DPP row_shr:1\s+–\s+0\s+1", out)  # 行首没拿到，写 –
    assert "permlanex16 32 个" in out


def test_lanes_take_lists_and_tensors():
    result = hg.lanes({"a": list(range(16)), "b": torch.arange(16.0)}, plot=False)
    assert result.table.shape == (2, 16) and result.table.loc["b"].tolist() == list(range(16))


@pytest.mark.parametrize("got,error,message", [
    ({}, TypeError, "至少一种"),
    ([1, 2], TypeError, "至少一种"),
    ({"": list(range(32))}, ValueError, "名字"),
    ({"a": 3}, TypeError, "一串数"),
    ({"a": [0.5] * 32}, ValueError, "整数"),
    ({"a": [float("nan")] * 32}, ValueError, "整数"),
    ({"a": [True] * 32}, ValueError, "整数"),
    ({"a": list(range(31))}, ValueError, "16 的倍数"),
    ({"a": [32] * 32}, ValueError, "超出了这个 wave"),
    ({"a": list(range(32)), "b": list(range(16))}, ValueError, "同样大的 wave"),
])
def test_bad_lanes_say_what_to_write(got, error, message):
    with pytest.raises(error, match=message):
        hg.lanes(got, plot=False)


def test_lanes_plot_colors_same_row_other_row_itself_and_missing():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    hg.lanes({"row_shr:1": EXPECTED["DPP row_shr:1"], "x16": EXPECTED["permlanex16"], "itself": list(LANE)})
    kinds = plt.gcf().axes[0].images[0].get_array()
    assert kinds.shape == (3, 32)
    assert kinds[0, 0] == 0 and kinds[0, 1] == 2  # 没拿到；同一行的
    assert (kinds[1] == 3).all() and (kinds[2] == 1).all()  # 都从另一行拿；都是自己的
    plt.close("all")


def test_lanes_plot_flag_is_checked():
    with pytest.raises(TypeError, match="plot"):
        hg.lanes({"a": list(range(32))}, plot="no")


# ---------------------------------------------------------------- hg.exchanges：假的 hipcc

#: 照 LLVM 的 AMDGPU 汇编格式手写：每类换数的指令各一两条，第 3 行（.loc）编出的放在一起；global_load 和普通的 v_add 不算。
CROSS_ASSEMBLY = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.text
\t.globl\t_Z8exchangePKfPfii
\t.type\t_Z8exchangePKfPfii,@function
_Z8exchangePKfPfii:
\t.file\t1 "/build" "notebook_kernel.hip"
\t.loc\t1 3 9 prologue_end
\tglobal_load_b32 v1, v0, s[0:1]
\tds_bpermute_b32 v2, v3, v1
\ts_wait_dscnt 0x0
\tds_bpermute_b32 v4, v3, v1
\ts_wait_dscnt 0x0
\t.loc\t1 4 9
\tv_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
\tv_add_f32_dpp v1, v1, v1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
\tv_mov_b32_dpp v5, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
\tv_add_f32_e32 v1, v1, v5
\t.loc\t1 5 9
\tv_permlanex16_b32 v6, v1, -1, -1 op_sel:[1,0]
\tv_readlane_b32 s2, v1, 31
\t.loc\t1 6 9
\tds_store_b32 v7, v1
\ts_wait_storecnt_dscnt 0x0
\ts_barrier_signal -1
\ts_barrier_wait -1
\tds_load_2addr_b32 v[8:9], v7 offset1:16
\ts_wait_dscnt 0x0
\t.loc\t1 0 9
\ts_wait_dscnt 0x0
\tglobal_store_b32 v0, v8, s[2:3]
\ts_endpgm
.Lfunc_end0:
\t.size\t_Z8exchangePKfPfii, .Lfunc_end0-_Z8exchangePKfPfii
"""


@pytest.fixture
def hipcc(monkeypatch):
    def run(arguments, log):
        Path(arguments[arguments.index("-o") + 1]).write_text(CROSS_ASSEMBLY, encoding="utf-8")

    monkeypatch.setattr(assembly, "_run_hipcc", run)


def _kernel(tmp_path, name, preset, source=None):
    config = {"preset": preset, "entry": name, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(name, source or _hip(name), object(), "test", tmp_path / "build", 0.0, False, config)


def test_exchanges_sort_each_instruction_into_its_kind(tmp_path, hipcc, capsys):
    result = hg.exchanges(_kernel(tmp_path, "exchange", "thread_out_f32"))
    row = result.table.loc["exchange"]
    assert row.to_dict() == {"dpp": 3, "permlane": 1, "readlane": 1, "crossbar": 2, "lds": 2, "wait": 5, "barrier": 1}
    found = result.instructions["exchange"]
    assert list(found[found["class"] == "dpp"]["control"]) == ["row_xmask:8", "row_xmask:4", "quad_perm:[1,0,3,2]"]
    assert "global_load_b32" not in set(found["op"]) and "v_add_f32_e32" not in set(found["op"])
    out = capsys.readouterr().out
    assert "ds_bpermute_b32 ×2 · s_wait_dscnt ×2" in out  # 同一行里同样的指令合起来写
    assert "v_add_f32_dpp row_xmask:8 ×1" in out
    assert "（编译器没把它们记在哪一行上）" in out
    assert "不是执行了几次" in out


def test_exchanges_take_names_and_say_which_kernels_they_read(tmp_path, hipcc, capsys):
    result = hg.exchanges({"一": _kernel(tmp_path, "exchange", "thread_out_f32"),
                           "二": _kernel(tmp_path, "exchange", "thread_out_f32")})
    assert list(result.table.index) == ["一", "二"]
    with pytest.raises(TypeError, match="至少一个"):
        hg.exchanges({})
    with pytest.raises(TypeError, match="hg.exchanges 认两种 kernel"):
        hg.exchanges(object())


@pytest.mark.parametrize("op,text,kind", [
    ("ds_swizzle_b32", "ds_swizzle_b32 v1, v2 offset:swizzle(SWAP,16)", "crossbar"),
    ("ds_permute_b32", "ds_permute_b32 v1, v2, v3", "crossbar"),
    ("ds_add_u32", "ds_add_u32 v1, v2", "lds"),
    ("v_mov_b32_e32", "v_mov_b32_e32 v1, v2 dpp8:[7,6,5,4,3,2,1,0]", "dpp"),
    ("v_permlane16_var_b32", "v_permlane16_var_b32 v1, v2, v3", "permlane"),
    ("v_readfirstlane_b32", "v_readfirstlane_b32 s1, v2", "readlane"),
    ("v_writelane_b32", "v_writelane_b32 v1, s2, 3", "readlane"),
    ("s_waitcnt", "s_waitcnt lgkmcnt(0)", "wait"),
    ("s_waitcnt", "s_waitcnt vmcnt(0)", None),
    ("s_barrier", "s_barrier", "barrier"),
    ("s_barrier_signal", "s_barrier_signal -1", None),
    ("v_add_f32_e32", "v_add_f32_e32 v1, v2, v3", None),
])
def test_instruction_kinds(op, text, kind):
    assert waves._class(op, text) == kind


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


#: 挑战的一种三颗星方向的参考解法（Notebook 里不给，读者自己写）：一组几个 wave，每个 lane 拿 4 个挨着的数先在寄存器里扫，
#: lane 之间用 DPP 扫，每个 wave 的和经过 LDS 交给后面的 wave。
SOLUTION = """\
constexpr int ROW_SHR = 0x110;
__global__ void mine(const float* x, float* out, int rows, int cols) {
    __shared__ float waves[32];
    int lane = threadIdx.x % 32, w = threadIdx.x / 32, count = blockDim.x / 32;
    float carry = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += 4 * blockDim.x) {
        int c = c0 + 4 * threadIdx.x;
        float v[4], s = 0.0f;
        for (int j = 0; j < 4; ++j) { s += c + j < cols ? x[blockIdx.x * cols + c + j] : 0.0f; v[j] = s; }
        float t = s;
        t += __builtin_amdgcn_update_dpp(0.0f, t, ROW_SHR + 1, 0xf, 0xf, false);
        t += __builtin_amdgcn_update_dpp(0.0f, t, ROW_SHR + 2, 0xf, 0xf, false);
        t += __builtin_amdgcn_update_dpp(0.0f, t, ROW_SHR + 4, 0xf, 0xf, false);
        t += __builtin_amdgcn_update_dpp(0.0f, t, ROW_SHR + 8, 0xf, 0xf, false);
        float first = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(t), 15));
        if (lane >= 16) t += first;
        if (lane == 31) waves[w] = t;
        __syncthreads();
        float before = t - s, total = 0.0f;
        for (int k = 0; k < count; ++k) { if (k < w) before += waves[k]; total += waves[k]; }
        __syncthreads();
        for (int j = 0; j < 4; ++j) if (c + j < cols) out[blockIdx.x * cols + c + j] = carry + before + v[j];
        carry += total;
    }
}
"""


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_instructions_match_what_the_notebook_says(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    presets = {"exchange": "thread_out_f32", "lds_tree": "reduce_f32", "wave_shfl": "reduce_f32",
               "wave_dpp": "reduce_f32", "scan_shfl": "rows_f32", "scan_dpp": "rows_f32", "naive": "rows_f32",
               "mine": "rows_f32"}
    kernels = {name: _kernel(tmp_path / name, name, preset) for name, preset in presets.items()}
    kernels["solution"] = _kernel(tmp_path / "solution", "mine", "rows_f32", SOLUTION)
    result = hg.exchanges(kernels)
    table = result.table
    # 动手第一段：三个 __shfl 是 ds_bpermute_b32；两个 DPP 是 v_mov_b32_dpp；permlanex16、readlane 各一条
    assert table.loc["exchange", ["dpp", "permlane", "readlane", "crossbar", "lds", "barrier"]].tolist() == [2, 1, 1, 3, 0, 0]
    assert table.loc["exchange", "wait"] > 0  # ds_bpermute 要等
    dpp = result.instructions["exchange"].query("`class` == 'dpp'")
    assert set(dpp["op"]) == {"v_mov_b32_dpp"} and set(dpp["control"]) == {"row_shr:1", "row_xmask:1"}
    # 动手第二段：LDS 树读写 LDS、有 barrier；__shfl_xor 只有 ds_bpermute（展开几份就是 5 的几倍）；DPP 不碰 LDS
    assert table.loc["lds_tree", "lds"] > 0 and table.loc["lds_tree", "barrier"] >= 6
    assert table.loc["lds_tree", ["dpp", "crossbar"]].tolist() == [0, 0]
    assert table.loc["wave_shfl", "crossbar"] % 5 == 0 and table.loc["wave_shfl", ["lds", "barrier", "dpp"]].sum() == 0
    shfl_dpp = result.instructions["wave_dpp"].query("`class` == 'dpp'")
    assert set(shfl_dpp["op"]) == {"v_add_f32_dpp"}  # 取数并进了加法
    assert set(shfl_dpp["control"]) == {"row_xmask:8", "row_xmask:4", "row_xmask:2", "row_xmask:1"}
    assert table.loc["wave_dpp", "permlane"] > 0 and table.loc["wave_dpp", ["lds", "crossbar", "barrier"]].sum() == 0
    # 动手第三段：__shfl_up 5 条 ds_bpermute；DPP 4 条 v_add_f32_dpp（row_shr:1、2、4、8）和 1 条 v_readlane_b32
    assert table.loc["scan_shfl", "crossbar"] == 5 and table.loc["scan_shfl", "dpp"] == 0
    assert table.loc["scan_dpp", ["dpp", "readlane", "crossbar", "lds"]].tolist() == [4, 1, 0, 0]
    assert list(result.instructions["scan_dpp"].query("`class` == 'dpp'")["control"]) == [
        "row_shr:1", "row_shr:2", "row_shr:4", "row_shr:8"]
    # 挑战：naive 和 mine 的骨架一样，5 条扫、1 条取 lane 31；参考解法没有 ds_bpermute，用 DPP、readlane 和 LDS
    assert table.loc["naive", "crossbar"] == table.loc["mine", "crossbar"] == 6
    assert table.loc["solution", "crossbar"] == 0 and table.loc["solution", ["dpp", "readlane"]].tolist() == [4, 1]
    assert table.loc["solution", "lds"] > 0 and table.loc["solution", "barrier"] >= 2
    # permlanex16、readlane 的内建函数只收整数：Notebook 按位传 float，汇编里不该有把值转成整数的 v_cvt
    for name in ("wave_dpp", "scan_dpp", "solution"):
        assert not re.search(r"v_cvt_[iu]32_f32|s_cvt_[iu]32_f32", result.isas[name].assembly), name


# ---------------------------------------------------------------- 真的 Triton：为 gfx1201 编

TRITON_COMPILE = '''\
import json

import triton
from triton.backends.compiler import GPUTarget

import hello_gpu as hg
from kernels import exchange_kernel, rows_kernel, scan_kernel, sums_kernel


def build(fn, constexprs, num_warps):
    """像真启动时一样特化：指针的地址是 16 的倍数，张量不超过 2 GB；整数参数（cols）当 8192 这样的 16 的倍数。"""
    names = list(fn.arg_names)
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps})


kernels = {"exchange": build(exchange_kernel, {}, 1)}
kernels |= {f"sums {w}": build(sums_kernel, {"BLOCK": 256}, w) for w in (1, 2, 4, 8)}
kernels |= {f"scan {w}": build(scan_kernel, {"BLOCK": 128}, w) for w in (1, 4)}
kernels["naive"] = build(rows_kernel, {"BLOCK": 32}, 1)
kernels["rows 2048 8"] = build(rows_kernel, {"BLOCK": 2048}, 8)
result = hg.exchanges(kernels)
controls = {name: sorted(set(found[found["class"] == "dpp"]["control"])) for name, found in result.instructions.items()}
print("RESULT " + json.dumps({"table": result.table.to_dict(orient="index"), "controls": controls}))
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


def test_triton_reduce_uses_dpp_and_scan_and_gather_use_ds_bpermute(tmp_path):
    result = _run_triton(tmp_path, TRITON_COMPILE, interpret=False)
    rows, controls = result["table"], result["controls"]
    # 动手第一段：按下标取的三种是 ds_bpermute；都拿 lane 0 的那种，编译器换成了 v_readlane
    assert rows["exchange"]["crossbar"] == 3 and rows["exchange"]["readlane"] == 1
    assert rows["exchange"]["dpp"] == rows["exchange"]["lds"] == rows["exchange"]["barrier"] == 0
    # 动手第二段：1 个 wave 只有 DPP（row_shr:8、4、2、1）、permlanex16、readlane；2 个 wave 以上多了 LDS 和 barrier
    one = rows["sums 1"]
    assert one["dpp"] > 0 and one["permlane"] > 0 and one["readlane"] > 0
    assert one["lds"] == one["barrier"] == one["crossbar"] == 0
    assert {"row_shr:8", "row_shr:4", "row_shr:2", "row_shr:1"} <= set(controls["sums 1"])
    for w in (2, 4, 8):
        assert rows[f"sums {w}"]["lds"] > 0 and rows[f"sums {w}"]["barrier"] > 0, w
    # 动手第三段：扫描往前取用 ds_bpermute，不用 DPP；1 个 wave 6 条、没有 LDS，4 个 wave 5 条、多了 LDS 和 barrier
    assert rows["scan 1"]["crossbar"] == 6 and rows["scan 1"]["dpp"] == rows["scan 1"]["lds"] == 0
    assert rows["scan 4"]["crossbar"] == 5 and rows["scan 4"]["lds"] > 0 and rows["scan 4"]["barrier"] > 0
    # 挑战的 naive：5 条 ds_bpermute 扫一段，tl.sum 合这一段的和用 DPP；没有 LDS
    assert rows["naive"]["crossbar"] == 5 and rows["naive"]["dpp"] > 0 and rows["naive"]["lds"] == 0
    assert rows["rows 2048 8"]["lds"] > 0


TRITON_INTERPRET = '''\
import json

import torch

from kernels import exchange, naive, rows_kernel, scan, sums

torch.manual_seed(0)
result = {}
got = torch.full((4, 32), -9.0)
exchange(torch.arange(32.0), got)
result["exchange"] = got.int().tolist()
x = torch.randint(-8, 9, (256 * 6,)).float()
result["sums"] = {}
for w in (1, 2, 4, 8):
    out = torch.full((6,), float("nan"))
    sums(x, out, w)
    result["sums"][w] = bool(torch.equal(out, 64 * x.view(-1, 256).sum(1) + 256 * sum(range(64))))
rows = x[:1024].view(-1, 128)
result["scan"] = {}
for w in (1, 4):
    out = torch.full_like(rows, float("nan"))
    scan(rows, out, w)
    result["scan"][w] = bool(torch.equal(out, rows.cumsum(1)))
result["rows"] = {}
for shape in [(1, 1), (1, 1000), (50, 3), (33, 65), (3, 4097), (4, 1031)]:
    for label, launch in {"naive": naive,
                          "1024 4": lambda x, out: rows_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=1024, num_warps=4),
                          "4096 8": lambda x, out: rows_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=4096, num_warps=8)
                          }.items():
        whole = torch.randint(-8, 9, shape).float()
        out = torch.full(shape, float("nan"))
        launch(whole, out)
        exact = bool(torch.equal(out, whole.cumsum(1)))
        normal = torch.randn(shape)
        out = torch.full(shape, float("nan"))
        launch(normal, out)
        reference = normal.double().cumsum(1)
        ratio = float(((out.double() - reference).abs() / (1e-3 + 1e-4 * reference.abs())).max())
        result["rows"][f"{shape} {label}"] = [exact, ratio]
print("RESULT " + json.dumps(result))
'''


def test_triton_kernels_compute_the_right_thing_in_the_interpreter(tmp_path):
    result = _run_triton(tmp_path, TRITON_INTERPRET, interpret=True)
    lanes = list(range(32))
    assert result["exchange"] == [[lane ^ 1 for lane in lanes], [max(lane - 1, 0) for lane in lanes], [0] * 32,
                                  [lane ^ 16 for lane in lanes]]
    assert all(result["sums"].values()) and all(result["scan"].values())
    for name, (exact, ratio) in result["rows"].items():
        assert exact, name  # 小整数：逐位相同
        assert ratio < 0.5, (name, ratio)  # 误差离 atol = 1e-3、rtol = 1e-4 还远


# ---------------------------------------------------------------- Notebook 的 HIP kernel：编成 CPU 程序跑

#: 在 CPU 上跑 HIP kernel 的小外壳：一组的线程是真线程，__syncthreads 是 std::barrier；组一个一个跑，__shared__ 是函数里的
#: static，reduce_f32 的 extern __shared__ 换成一块全局的数组（每次只有一组在用）。一个 wave 的 32 个线程每换一次数，都把
#: 自己的数放进一格、在这个 wave 的 barrier 上等齐，再去读来源 lane 的那一格。__shfl 系列照 HIP 头文件
#: （amd_warp_functions.h）的下标；DPP、permlanex16、readlane 照 ISA 7.9 节。只够跑这一关的几个 kernel，不是 HIP 的实现。
HOST_SHIM = r"""
#include <algorithm>
#include <barrier>
#include <cmath>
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
static std::vector<float> dynamic_lds;
inline void __syncthreads() { block_barrier->arrive_and_wait(); }
#define __global__
#define __device__
#define __shared__ static
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
template <class T> T lane_read(T value, int source, T missing) {
    static_assert(sizeof(T) == 4);
    unsigned wave = threadIdx.x / 32, bits;
    std::memcpy(&bits, &value, 4);
    lane_slots[threadIdx.x] = bits;
    wave_barriers[wave]->arrive_and_wait();
    T got = missing;
    if (source >= 0) std::memcpy(&got, &lane_slots[wave * 32 + source], 4);
    wave_barriers[wave]->arrive_and_wait();
    return got;
}
inline int lane_id() { return threadIdx.x % 32; }
template <class T> T __shfl(T v, int src, int width = 32) {
    int self = lane_id();
    return lane_read(v, (src & (width - 1)) + (self & ~(width - 1)), v);
}
template <class T> T __shfl_xor(T v, int mask, int width = 32) {
    int self = lane_id(), index = self ^ mask;
    if (index >= ((self + width) & ~(width - 1))) index = self;
    return lane_read(v, index, v);
}
template <class T> T __shfl_up(T v, unsigned delta, int width = 32) {
    int self = lane_id(), index = self - int(delta);
    if (index < (self & ~(width - 1))) index = self;
    return lane_read(v, index, v);
}
inline int dpp_source(int ctrl) {  // DPP16 的来源 lane；越过一行 16 个 lane 的是 -1（ISA 7.9.1 节）
    int self = lane_id(), row = self & ~15, in = self & 15;
    if (ctrl <= 0xFF) return (self & ~3) | ((ctrl >> (2 * (self & 3))) & 3);
    if (ctrl >= 0x101 && ctrl <= 0x10F) return in + (ctrl - 0x100) < 16 ? self + (ctrl - 0x100) : -1;
    if (ctrl >= 0x111 && ctrl <= 0x11F) return in >= ctrl - 0x110 ? self - (ctrl - 0x110) : -1;
    if (ctrl >= 0x121 && ctrl <= 0x12F) return row | ((in - (ctrl - 0x120)) & 15);
    if (ctrl == 0x140) return row | (15 - in);
    if (ctrl == 0x141) return (self & ~7) | (7 - (self & 7));
    if (ctrl >= 0x150 && ctrl <= 0x15F) return row | (ctrl - 0x150);
    if (ctrl >= 0x160 && ctrl <= 0x16F) return row | (in ^ (ctrl - 0x160));
    std::fprintf(stderr, "unknown dpp_ctrl %#x\n", ctrl);
    std::abort();
}
template <class T> T dpp_update(T old, T src, int ctrl, int row_mask, int bank_mask, bool bound_ctrl) {
    if (row_mask != 0xf || bank_mask != 0xf) std::abort();
    return lane_read(src, dpp_source(ctrl), bound_ctrl ? T(0) : old);  // 取不到：bound_ctrl 时当 0，否则不写（old）
}
inline unsigned permlanex16(unsigned old, unsigned src, unsigned lo, unsigned hi, bool fi, bool bc) {
    int self = lane_id(), in = self & 15, other = (self & 16) ^ 16;
    unsigned select = in < 8 ? (lo >> (4 * in)) & 15 : (hi >> (4 * (in - 8))) & 15;
    return lane_read(src, other + int(select), old);
}
inline int readlane(int v, int lane) { return lane_read(v, lane, v); }
#define __builtin_amdgcn_update_dpp dpp_update
#define __builtin_amdgcn_permlanex16 permlanex16
#define __builtin_amdgcn_readlane readlane
template <class Kernel, class... Args>
void launch(Kernel kernel, unsigned grid, unsigned block, Args... args) {
    gridDim = {grid, 1, 1};
    blockDim = {block, 1, 1};
    lane_slots.assign(block, 0);
    dynamic_lds.assign(block, 0.0f);
    for (unsigned b = 0; b < grid; ++b) {
        std::barrier<> barrier(block);
        block_barrier = &barrier;
        wave_barriers.clear();
        for (unsigned w = 0; 32 * w < block; ++w)
            wave_barriers.push_back(std::make_unique<std::barrier<>>(std::min(32u, block - 32 * w)));
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < block; ++t)
            threads.emplace_back([=] { blockIdx = {b, 0, 0}; threadIdx = {t, 0, 0}; kernel(args...); });
        for (auto& thread : threads) thread.join();
    }
}
"""

HOST_MAIN = r"""
static int failures = 0, passes = 0;
static void report(bool ok, const char* what, int a, int b, int c) {
    if (ok) ++passes; else { ++failures; std::printf("FAIL %s %d %d %d\n", what, a, b, c); }
}
static void exchanges() {
    std::vector<float> x(32), out(7 * 32, NAN);
    for (int i = 0; i < 32; ++i) x[i] = float(i);
    launch(k_exchange::exchange, 7u, 32u, (const float*)x.data(), out.data(), 1, 32);
    for (int m = 0; m < 7; ++m) {
        std::printf("LANES");
        for (int i = 0; i < 32; ++i) std::printf(" %d", int(out[m * 32 + i]));
        std::printf("\n");
    }
}
template <class Kernel>
static void reduces(Kernel kernel, const char* name) {
    const int groups = 37, n = 32 * groups;
    std::vector<float> x(n), out(groups, NAN);
    for (int i = 0; i < n; ++i) x[i] = float(int((i * 7919u) % 17) - 8);
    launch(kernel, unsigned(groups), 32u, (const float*)x.data(), out.data(), n);
    bool ok = true;
    for (int g = 0; g < groups; ++g) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum += x[32 * g + k];
        ok = ok && out[g] == 64.0f * sum + 32.0f * 2016.0f;  // 每次加上 r：32 × (0 + 1 + … + 63)
    }
    report(ok, name, n, 0, 0);
}
template <class Kernel>
static void scans(Kernel kernel, const char* name, int cols) {
    const int rows = 23;
    std::vector<float> x(rows * cols), out(rows * cols, NAN);
    for (int i = 0; i < rows * cols; ++i) x[i] = float(int((i * 2654435761u) % 17) - 8);
    launch(kernel, unsigned(rows), 32u, (const float*)x.data(), out.data(), rows, cols);
    bool ok = true;
    for (int r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < cols; ++c) { sum += x[r * cols + c]; ok = ok && out[r * cols + c] == sum; }
    }
    report(ok, name, cols, 0, 0);
}
static double worst = 0.0;  // 正态分布的数据，误差 ÷ (atol + rtol × |参考答案|) 最大是多少
template <class Kernel>
static void rows_scans(Kernel kernel, const char* name, unsigned block) {
    const int shapes[][2] = {{1, 1}, {1, 1000}, {100, 3}, {33, 65}, {3, 4097}, {5, 1031}};
    std::mt19937 random(7);
    std::normal_distribution<float> normal;
    for (auto& shape : shapes) {
        int rows = shape[0], cols = shape[1];
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<float> x(rows * cols), out(rows * cols, NAN);
            for (int i = 0; i < rows * cols; ++i) x[i] = kind ? normal(random) : float(int((i * 40503u) % 17) - 8);
            launch(kernel, unsigned(rows), block, (const float*)x.data(), out.data(), rows, cols);
            bool ok = true;
            for (int r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (int c = 0; c < cols; ++c) {
                    sum += x[r * cols + c];
                    double error = std::fabs(out[r * cols + c] - sum);
                    if (kind == 0) ok = ok && error == 0.0;  // 小整数：逐位相同
                    else { worst = std::max(worst, error / (1e-3 + 1e-4 * std::fabs(sum))); ok = ok && !std::isnan(out[r * cols + c]); }
                }
            }
            report(ok, name, rows, cols, kind);
        }
    }
}
int main() {
    exchanges();
    reduces(k_lds_tree::lds_tree, "lds_tree");
    reduces(k_wave_shfl::wave_shfl, "wave_shfl");
    reduces(k_wave_dpp::wave_dpp, "wave_dpp");
    for (int cols : {32, 20}) {
        scans(k_scan_shfl::scan_shfl, "scan_shfl", cols);
        scans(k_scan_dpp::scan_dpp, "scan_dpp", cols);
    }
    rows_scans(k_naive::naive, "naive", 32u);
    rows_scans(k_mine::mine, "mine", 32u);
    rows_scans(k_solution::mine, "solution 64", 64u);
    rows_scans(k_solution::mine, "solution 256", 256u);
    std::printf("WORST %.6f\n", worst);
    std::printf("RESULT %d %d\n", passes, failures);
    return failures != 0;
}
"""


def test_notebook_hip_kernels_compute_the_right_thing_on_the_cpu(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("没有 g++")
    sources = {name: _hip(name) for name in ("exchange", "wave_shfl", "wave_dpp", "scan_shfl", "scan_dpp", "naive",
                                             "mine")}
    sources["lds_tree"] = _hip("lds_tree").replace("extern __shared__ float lds[];", "float* lds = dynamic_lds.data();")
    assert "dynamic_lds" in sources["lds_tree"]
    sources["solution"] = SOLUTION
    program = HOST_SHIM + "".join(f"namespace k_{space} {{\n{code}\n}}\n" for space, code in sources.items()) + HOST_MAIN
    (tmp_path / "kernels.cpp").write_text(program, encoding="utf-8")
    built = subprocess.run([compiler, "-std=c++20", "-O1", "-pthread", "kernels.cpp", "-o", "kernels"],
                           capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert built.returncode == 0, built.stderr[-3000:]
    done = subprocess.run([str(tmp_path / "kernels")], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:]
    # 动手第一段：七种换法每个 lane 拿到的，和正文说的一样
    got = [[int(value) for value in line.split()[1:]] for line in done.stdout.splitlines() if line.startswith("LANES")]
    assert got == list(EXPECTED.values())
    passes = int(re.search(r"RESULT (\d+) 0", done.stdout).group(1))
    assert passes == 3 + 2 * 2 + 4 * 6 * 2  # 归约 3 个，扫描 2 个 × 2 种列数，一整行的扫描 4 种 × 6 种形状 × 2 种数据
    # 挑战的误差：正态分布的数据，离 atol = 1e-3、rtol = 1e-4 还远
    assert float(re.search(r"WORST ([\d.]+)", done.stdout).group(1)) < 0.5

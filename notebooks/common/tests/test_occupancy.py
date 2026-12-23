"""hg.occupancy、hg.variant、hg.residency（3-4 占用率与寄存器压力）在没有 GPU 的机器上能验证的部分。

HIP 版换上假的 hipcc：它照下面 _fake_hipcc 的小模型（不是真实的编译器）从源码里读 C 和 launch bounds，写出照 LLVM 的 AMDGPU
汇编格式手写的汇编，包括元数据和编译器算的「; Occupancy」。有 ROCm（PyTorch 的 ROCM_HOME，或者环境变量 HG_TEST_ROCM_HOME
指向一个有 bin/hipcc 的目录）时，再用真的 hipcc 为 gfx1201 编一遍，核对 Notebook 讲的几件事。Triton 版装了 Triton 时，在子进程
里用 Triton 自己的编译器为 gfx1201 真编（不启动 kernel，不要 GPU；子进程的原因见 test_assembly_triton.py）。
hg.residency 换上假的计时，在 CPU 上跑。编译器换了版本，寄存器个数可能不同；真卡上的耗时留给 R-06 核对。
"""

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

import hello_gpu as hg
from hello_gpu import assembly, registers
from hello_gpu.hip import HIPKernel
from hello_gpu.measurement import Measurement

SOURCE = Path(__file__).resolve().parents[1] / "src"

#: Notebook 里的 add_batch（notebooks/src/trial/occupancy.md 的 HIP 版）。
ADD_BATCH = """\
constexpr int C = 1;  // 一圈每个线程先读 C 个 a、C 个 b，再一起加、写
__global__ void add_batch(const float* a, const float* b, float* out, int n) {
    int step = gridDim.x * blockDim.x;  // 一轮的线程数
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += C * step) {
        float x[C], y[C];  // C 是常数，下面三个循环都全部展开：x、y 放在寄存器里
        for (int c = 0; c < C; ++c) x[c] = i + c * step < n ? a[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c) y[c] = i + c * step < n ? b[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c)
            if (i + c * step < n) out[i + c * step] = x[c] + y[c];
    }
}
"""
SYMBOL = "_Z9add_batchPKfS0_Pfi"


def _assembly(symbol, *, vgpr, scratch=0, spill=0, occupancy=16, max_block=1024, lds=0, wgp=1, arch="gfx1201",
              loads=2, other=True):
    """照 LLVM 的 AMDGPU 汇编格式手写的一份汇编：前面先放一个别的 kernel（它的 Occupancy 不能算到这个头上）。"""
    first = """\
\t.globl\t_Z5otherPf
\t.type\t_Z5otherPf,@function
_Z5otherPf:
\tv_mov_b32_e32 v0, 1.0
\ts_endpgm
.Lfunc_end0:
\t.size\t_Z5otherPf, .Lfunc_end0-_Z5otherPf
; Kernel info:
; Occupancy: 3
""" if other else ""
    body = "".join(f"\tglobal_load_b32 v{index + 1}, v0, s[0:1]\n" for index in range(loads))
    spills = "\tscratch_store_b32 off, v1, off\n\tscratch_load_b32 v1, off, off\n" if scratch else ""
    meta_other = "  - .name:           _Z5otherPf\n    .vgpr_count:     1\n" if other else ""
    return f"""\t.amdgcn_target "amdgcn-amd-amdhsa--{arch}"
\t.text
{first}\t.globl\t{symbol}
\t.type\t{symbol},@function
{symbol}:
\t.file\t1 "/build" "notebook_kernel.hip"
\t.loc\t1 6 9 prologue_end
{body}{spills}\ts_wait_loadcnt 0x0
\tv_add_f32_e32 v1, v1, v2
\tglobal_store_b32 v0, v1, s[4:5]
\ts_endpgm
.Lfunc_end1:
\t.size\t{symbol}, .Lfunc_end1-{symbol}
\t.rodata
\t.amdhsa_kernel {symbol}
\t\t.amdhsa_next_free_vgpr {vgpr}
\t.end_amdhsa_kernel
\t.section\t.AMDGPU.csdata,"",@progbits
; Kernel info:
; NumVgprs: {vgpr}
; ScratchSize: {scratch}
; Occupancy: {occupancy}
\t.amdgpu_metadata
---
amdhsa.kernels:
{meta_other}  - .group_segment_fixed_size: {lds}
    .max_flat_workgroup_size: {max_block}
    .name:           {symbol}
    .private_segment_fixed_size: {scratch}
    .sgpr_count:     10
    .symbol:         {symbol}.kd
    .vgpr_count:     {vgpr}
    .vgpr_spill_count: {spill}
    .wavefront_size: 32
    .workgroup_processor_mode: {wgp}
...
\t.end_amdgpu_metadata
"""


def _fake_compile(source):
    """假的编译器（小模型，不是真实的）：每个 lane 要 4 + 3C 个 VGPR；预算按 launch bounds 算（同 LLVM 的算法：
    一组的 wave 分给 4 条 SIMD，再按第二个数，1536 个分下来按 24 个一块取整，最多 256），放不下的存进 scratch。"""
    count = int(re.search(r"constexpr int C = (-?\d+);", source).group(1))
    bounds = re.search(r"__launch_bounds__\((\d+)(?:, (\d+))?\)", source)
    max_block = int(bounds.group(1)) if bounds else 1024
    waves = max(-(-max_block // 32) // 4, int(bounds.group(2)) if bounds and bounds.group(2) else 1, 1)
    budget = min(256, 1536 // waves // 24 * 24)
    need = 4 + 3 * count
    vgpr = min(need, budget)
    compiler = min(16, 1536 // (-(-vgpr // 24) * 24))
    return _assembly(SYMBOL, vgpr=vgpr, scratch=4 * (need - vgpr), spill=need - vgpr, occupancy=compiler,
                     max_block=max_block, loads=min(2 * count, 64))


@pytest.fixture
def hipcc(monkeypatch):
    """假的 hipcc：照 _fake_compile 写汇编，记下每次编的源码。"""
    calls = []

    def run(arguments, log):
        source = open(arguments[-1], encoding="utf-8").read()
        calls.append(source)
        with open(arguments[arguments.index("-o") + 1], "w", encoding="utf-8") as file:
            file.write(_fake_compile(source))

    monkeypatch.setattr(assembly, "_run_hipcc", run)
    return calls


def _kernel(tmp_path, source=ADD_BATCH, preset="binary_f32", entry="add_batch"):
    config = {"preset": preset, "entry": entry, "architecture": "gfx1201", "grid_limit": None}
    return HIPKernel(entry, source, object(), "test", tmp_path / "build", 0.0, False, config)


def _isa(text, symbol=SYMBOL, name="add_batch"):
    function = assembly._parse_assembly(text, lambda found: found == symbol, name)
    table = assembly._table(function, lambda file, line: line)
    return assembly.Isa(name, re.search(r"gfx[0-9a-f]+", text).group(0), "hip", table, {}, function.info, text, "-",
                        symbol=function.symbol)


# ---------------------------------------------------------------- 资源怎么算

@pytest.mark.parametrize("arch,wave,expected", [
    ("gfx1201", 32, (1536, 24)), ("gfx1100", 32, (1536, 24)), ("gfx1151", 32, (1536, 24)),
    ("gfx1150", 32, (1024, 16)), ("gfx1201", 64, (768, 12)), ("gfx1102", 64, (512, 8)), ("gfx942", 64, None),
])
def test_vgpr_file_follows_the_spec_table_and_the_isa_block_sizes(arch, wave, expected):
    # VGPR File（KiB，一个 WGP 的）÷ 4 条 SIMD ÷（wave 大小 × 4 字节）；1536 个的芯片按 24 个一块（ISA 3.3.2.1 节）
    assert registers._vgpr_file(arch, wave) == expected


@pytest.mark.parametrize("vgpr,by_vgpr,limiter", [
    (1, 64, "wave 槽"), (96, 16, "VGPR、wave 槽"), (97, 12, "VGPR"), (120, 12, "VGPR"), (121, 10, "VGPR"),
    (192, 8, "VGPR"), (193, 7, "VGPR"), (256, 5, "VGPR"),
])
def test_vgpr_limit_matches_what_the_compiler_reports_on_gfx1201(vgpr, by_vgpr, limiter):
    # 只用这么多 VGPR、不用 LDS 时，ROCm 7.13 的 hipcc 为 gfx1201 编的 kernel 在汇编里写的 Occupancy 是 min(这一项, 16)
    compiler = min(by_vgpr, 16)
    result = registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=vgpr, occupancy=compiler)), 256, 0)
    assert (result.limits["VGPR"], result.waves, result.limiter) == (by_vgpr, compiler, limiter)


@pytest.mark.parametrize("lds,block,wgp,expected", [
    (48 * 1024, 256, 1, (2, 4)),        # 128 KB 放得下 2 组，每组 8 个 wave，分给 4 条 SIMD
    (40 * 1024, 256, 1, (3, 6)),        # 合着用的 128 KB：3 组（CU 模式只有 1 组）
    (40 * 1024, 256, 0, (1, 4)),        # CU 模式：一个 CU 64 KB，2 条 SIMD
    (33 * 1024 - 100, 256, 1, (3, 6)),  # 按 1 KB 一块：32.9 KB 按 33 KB 算
    (48 * 1024, 32, 1, (2, 0.5)),       # 一组只有一个 wave：平均每条 SIMD 半个
])
def test_lds_limit_counts_groups_per_wgp_then_waves_per_simd(lds, block, wgp, expected):
    assert registers._lds_share(lds, block, 32, bool(wgp), "gfx1201") == expected


def test_occupancy_takes_the_smaller_of_the_compiler_and_the_lds_at_the_real_block_size():
    # 编译器按一组 1024 个线程算 LDS：48 KB 也住得满 16 个；按每组 256 个线程启动，只住得下 4 个
    result = registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=8, lds=48 * 1024, occupancy=16)), 256, 48 * 1024)
    assert (result.waves, result.limiter, result.compiler) == (4, "LDS", 16)
    assert "它按一组 1024 个线程算" in registers._compiler_note(result)


def test_kernel_info_is_read_for_this_kernel_not_the_one_before_it():
    text = _assembly(SYMBOL, vgpr=130, occupancy=10)
    assert registers._compiler_waves(text, SYMBOL) == 10
    assert registers._compiler_waves(text, "_Z5otherPf") == 3
    assert registers._compiler_waves(text, "_Z7missingv") is None


def test_unknown_arch_uses_the_compiler_number():
    result = registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=130, occupancy=9, arch="gfx9999")), 256, 0)
    assert result.limits == {"VGPR": None, "LDS": None, "wave 槽": None}
    assert (result.waves, result.limiter, result.vgpr_alloc) == (9, "编译器算的", None)


def test_scratch_counts_into_the_vgprs_a_kernel_needs():
    result = registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=192, scratch=260, spill=65, occupancy=8)), 256, 0)
    assert (result.vgpr, result.vgpr_needed, result.scratch_ops) == (192, 257, 2)
    assert result.metrics() == {"vgpr": 192.0, "vgpr_needed": 257.0, "waves": 8.0}
    fits = registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=196, occupancy=7, max_block=256)), 256, 0)
    assert fits.metrics()["vgpr"] == fits.metrics()["vgpr_needed"]  # ★2 的规则：两个一样就是没用 scratch


def test_launch_bigger_than_the_bounds_or_too_much_lds_is_refused():
    with pytest.raises(ValueError, match="每组最多 256 个线程"):
        registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=8, max_block=256)), 512, 0)
    with pytest.raises(ValueError, match="一组最多 64 KB"):
        registers._occupancy("k", _isa(_assembly(SYMBOL, vgpr=8)), 256, 65 * 1024)


# ---------------------------------------------------------------- 换常数、换 launch bounds

def test_constants_and_bounds_are_replaced_in_the_source():
    kernel = HIPKernel("add_batch", ADD_BATCH, object(), "t", Path("."), 0.0, False, {"entry": "add_batch"})
    source = registers._apply(kernel, {"C": 64, "bounds": (256, 12)})
    assert "constexpr int C = 64;  // 一圈" in source
    assert "__global__ void __launch_bounds__(256, 12) add_batch(" in source
    again = registers._set_bounds(source, "add_batch", (256,))
    assert "__global__ void __launch_bounds__(256) add_batch(" in again and "(256, 12)" not in again
    assert registers._set_bounds(again, "add_batch", None) == registers._apply(kernel, {"C": 64})


@pytest.mark.parametrize("call,message", [
    (lambda: registers._set_constant(ADD_BATCH, "K", 4), "没有 constexpr int K"),
    (lambda: registers._set_constant(ADD_BATCH + "constexpr int C = 2;\n", "C", 4), "有 2 行 constexpr int C"),
    (lambda: registers._set_constant(ADD_BATCH, "C", 1.5), "C 要是整数"),
    (lambda: registers._set_bounds(ADD_BATCH, "mine", None), "找不到 __global__ void mine"),
    (lambda: registers._check_bounds(2048), "不超过 1024"),
    (lambda: registers._check_bounds((256, 0)), "bounds 写成"),
])
def test_bad_knobs_say_what_to_write(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_occupancy_compiles_each_combination_and_lists_them(tmp_path, hipcc, capsys):
    table = hg.occupancy(_kernel(tmp_path), C=[16, 64], bounds=[None, 256, (256, 12)])
    printed = capsys.readouterr().out
    assert list(table) == ["C=16，不写 launch bounds", "C=16，__launch_bounds__(256)", "C=16，__launch_bounds__(256, 12)",
                           "C=64，不写 launch bounds", "C=64，__launch_bounds__(256)", "C=64，__launch_bounds__(256, 12)"]
    assert len(hipcc) == 6 and all("#line 1" in source for source in hipcc)
    # 小模型：C=64 要 196 个；不写 launch bounds 只给 192 个（溢出），写了 256 就放得下，要 12 个 wave 只给 120 个
    assert [table[name].vgpr for name in table] == [52, 52, 52, 192, 196, 120]
    assert [table[name].scratch for name in table] == [0, 0, 0, 16, 0, 304]
    assert table["C=64，__launch_bounds__(256)"].waves == 7
    assert list(table.table.columns)[:3] == ["waves_per_group", "vgpr", "vgpr_alloc"]
    assert "C=64，不写 launch bounds" in printed and "16 字节 · 2 条" in printed
    hg.occupancy(_kernel(tmp_path), C=[16, 64], bounds=[None, 256, (256, 12)])
    assert len(hipcc) == 6  # 源码没变：用上次的汇编


def test_single_occupancy_prints_the_three_limits(tmp_path, hipcc, capsys):
    result = hg.occupancy(_kernel(tmp_path))
    printed = capsys.readouterr().out
    assert (result.name, result.block, result.vgpr, result.waves) == ("add_batch", 256, 7, 16)
    assert "add_batch · gfx1201 · wave32 · 每组 256 个线程（8 个 wave）" in printed
    assert "一条 SIMD 1536 个 → 放得下 64 个 wave" in printed and "卡在 wave 槽" in printed
    assert "编译器在汇编里算的也是 16" in printed and "没有，要的值都放得下" in printed
    lds = hg.occupancy(_kernel(tmp_path), lds=[0, 32 * 1024])
    assert [lds[name].waves for name in lds] == [16, 8]


def test_dynamic_lds_of_the_reduce_preset_is_counted(tmp_path, hipcc):
    result = hg.occupancy(_kernel(tmp_path, preset="reduce_f32"), block=1024)
    assert result.lds == 4096  # 每组 block 个 float


@pytest.mark.parametrize("call,error,message", [
    (lambda kernel: hg.occupancy({"a": kernel}, C=[1]), ValueError, "只能配一个 %%hip kernel"),
    (lambda kernel: hg.occupancy(kernel, block=0), ValueError, "block 要是正整数"),
    (lambda kernel: hg.occupancy(kernel, lds=-1), ValueError, "lds 要是不小于 0 的整数"),
    (lambda kernel: hg.occupancy(kernel, C=[]), ValueError, "C 至少写一个值"),
    (lambda kernel: hg.occupancy(object()), TypeError, "认两种 kernel"),
])
def test_occupancy_arguments_are_checked(tmp_path, hipcc, call, error, message):
    with pytest.raises(error, match=message):
        call(_kernel(tmp_path))


def test_triton_kernels_take_the_group_size_and_lds_from_their_metadata(capsys):
    class Metadata:
        num_warps, warp_size, shared, name = 2, 32, 16 * 1024, "add_batch_kernel"

    class Compiled:
        name, metadata = "add_batch_kernel", Metadata()
        asm = {"amdgcn": _assembly("add_batch_kernel", vgpr=40, max_block=64)}

    result = hg.occupancy(Compiled())
    # LDS 在启动时给（编译器看不到）：128 KB 放得下 8 组，每组 2 个 wave，平均每条 SIMD 4 个
    assert (result.block, result.lds, result.waves, result.limiter) == (64, 16 * 1024, 4, "LDS")
    assert "启动时给的 LDS 它看不到" in capsys.readouterr().out
    with pytest.raises(TypeError, match="Triton 版换配置直接改启动参数"):
        hg.occupancy(Compiled(), BLOCK=[1024])
    with pytest.raises(ValueError, match="不用写 block"):
        hg.occupancy(Compiled(), block=64)

    class JitFunction:  # 只像 @triton.jit 的结果
        fn = None

        def run(self):
            pass

    with pytest.raises(TypeError, match=r"compiled = add_kernel\[grid\]"):
        hg.occupancy(JitFunction())


def test_variant_compiles_the_changed_source_with_the_same_settings(tmp_path, monkeypatch, capsys):
    seen = {}

    def compile_kernel(name, source, *, preset, entry, grid_limit):
        seen.update(name=name, source=source, preset=preset, entry=entry, grid_limit=grid_limit)
        return HIPKernel(name, source, object(), "variant", tmp_path, 1.5, False, {"preset": preset, "entry": entry})

    monkeypatch.setattr(registers, "compile_kernel", compile_kernel)
    result = hg.variant(_kernel(tmp_path), C=16, bounds=(256, 12))
    assert seen["name"] == "add_batch_C16_bounds256_12" and seen["entry"] == "add_batch"
    assert seen["preset"] == "binary_f32" and seen["grid_limit"] is None
    assert "constexpr int C = 16;" in seen["source"] and "__launch_bounds__(256, 12) add_batch(" in seen["source"]
    assert isinstance(result, HIPKernel)
    assert "add_batch 换成 C=16，__launch_bounds__(256, 12) · 编译完成 · 1.50 s" in capsys.readouterr().out
    with pytest.raises(ValueError, match="只写一个值"):
        hg.variant(_kernel(tmp_path), C=[1, 2])
    with pytest.raises(TypeError, match="只认 %%hip 编好的 kernel"):
        hg.variant(object(), C=1)


# ---------------------------------------------------------------- 真的 hipcc

def _rocm_home():
    from torch.utils.cpp_extension import ROCM_HOME

    home = os.environ.get("HG_TEST_ROCM_HOME") or ROCM_HOME
    return home if home and (Path(home) / "bin" / "hipcc").is_file() else None


@pytest.mark.skipif(_rocm_home() is None, reason="没有 hipcc（PyTorch 的 ROCM_HOME 或 HG_TEST_ROCM_HOME）")
def test_real_hipcc_budgets_follow_the_launch_bounds(tmp_path, monkeypatch, capsys):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", _rocm_home())
    table = hg.occupancy(_kernel(tmp_path), C=[1, 16, 32, 64], bounds=[None, 256, (256, 12)])
    rows = {name: table[name] for name in table}
    # 预算：不写 launch bounds 192 个（一组 1024 个线程），256 时 256 个，再要 12 个 wave 时 120 个
    assert max(row.vgpr for name, row in rows.items() if "不写" in name) <= 192
    assert max(row.vgpr for name, row in rows.items() if "(256, 12)" in name) <= 120
    assert all(row.compiler == row.waves for row in rows.values())
    # Notebook 讲的：C 小的放得下、住满 16 个；挑战的 heavy（C=64）不写 launch bounds 会溢出，写上 256 就放得下
    assert rows["C=1，不写 launch bounds"].waves == 16 and rows["C=16，不写 launch bounds"].scratch == 0
    assert rows["C=64，不写 launch bounds"].scratch > 0
    assert rows["C=64，__launch_bounds__(256)"].scratch == 0 and rows["C=64，__launch_bounds__(256)"].vgpr > 192
    assert rows["C=32，__launch_bounds__(256)"].scratch == 0
    assert rows["C=16，不写 launch bounds"].inflight == 16 * rows["C=1，不写 launch bounds"].inflight


# ---------------------------------------------------------------- 真的 Triton

TRITON_SCRIPT = '''\
import json

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

import hello_gpu as hg


@triton.jit
def add_batch_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK, num_stages=STAGES):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(a_ptr + offsets, mask=mask)
        y = tl.load(b_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


def build(block, num_warps=1, stages=1):
    """像真启动时一样特化：指针按 16 字节对齐、张量不超过 2 GB，n 是 16 的倍数。"""
    fn = add_batch_kernel
    names = list(fn.arg_names)
    signature = {name: "*fp32" for name in names if name.endswith("_ptr")} | {"n": "i32", "BLOCK": "constexpr",
                                                                              "STAGES": "constexpr"}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr")
                                                                else [])
             for name in signature if name not in ("BLOCK", "STAGES")}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={"BLOCK": block, "STAGES": stages},
                                       attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps})


table = hg.occupancy({"light": build(32), "heavy": build(8192), "spread": build(8192, num_warps=4),
                      "staged": build(1024, stages=3), "flat": build(1024)})
lds = hg.occupancy(build(32), lds=[0, 16 * 1024])
print("RESULT " + json.dumps({
    name: {"vgpr": row.vgpr, "needed": row.vgpr_needed, "waves": row.waves, "compiler": row.compiler,
           "block": row.block, "inflight": row.inflight}
    for name, row in table.items()} | {"lds": [lds[name].waves for name in lds]}))
'''


@pytest.fixture(scope="module")
def triton_compiled(tmp_path_factory):
    if importlib.util.find_spec("triton") is None:
        pytest.skip("没有装 Triton")
    folder = tmp_path_factory.mktemp("triton")
    script = folder / "kernels.py"  # Triton 要从文件里读 kernel 的源码
    script.write_text(TRITON_SCRIPT, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SOURCE), env.get("PYTHONPATH")]))
    env["TRITON_CACHE_DIR"] = str(folder / "cache")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    result = next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))
    return json.loads(result.removeprefix("RESULT "))


def test_triton_block_warps_and_stages_set_the_registers(triton_compiled):
    rows = triton_compiled
    assert all(rows[name]["compiler"] == rows[name]["waves"] for name in ("light", "heavy", "spread", "staged", "flat"))
    assert rows["light"]["waves"] == 16 and rows["light"]["block"] == 32
    # 挑战的 heavy：BLOCK 8192、一个 wave，放不下（用了 scratch）；num_warps 改成 4 就放得下，住得下的 wave 多一倍以上
    assert rows["heavy"]["needed"] > rows["heavy"]["vgpr"]
    assert rows["spread"]["needed"] == rows["spread"]["vgpr"] and rows["spread"]["block"] == 128
    assert rows["spread"]["waves"] >= 2 * rows["heavy"]["waves"]
    # num_stages：提前发的读也要先放在寄存器里
    assert rows["staged"]["vgpr"] > rows["flat"]["vgpr"] and rows["staged"]["inflight"] > rows["flat"]["inflight"]
    # 一组只有一个 wave 时，每组 16 KB LDS：一个 WGP 8 组，平均每条 SIMD 2 个
    assert triton_compiled["lds"] == [16, 2]


# ---------------------------------------------------------------- 派几个 wave 才够

N = 10_000


@pytest.fixture
def fake_gpu(monkeypatch):
    """没有 GPU：计时换成测试给的中位数（每一档先真的调用一次），没有缓存的峰值。"""
    times, timed = {}, []

    def fake_time(fn, label, warmup, repeat, device, caller):
        fn()
        timed.append(label)
        median = times.get(label, 1.0)
        measured = Measurement(label, (median,), "fixture", "cpu", 0, 1, 1, "unit-test data")
        return hg.lab.Timing(label, median, median, median, (median,), measured)

    monkeypatch.setattr(registers, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(registers, "_device", lambda: {"name": "fake", "gfx": "gfx1201", "cus": 4})
    monkeypatch.setattr(registers, "_cached_peak", lambda device: None)
    monkeypatch.setattr(registers, "_time", fake_time)
    return times, timed


def test_residency_times_each_count_and_finds_how_many_waves_are_enough(fake_gpu, capsys):
    times, timed = fake_gpu
    a, b, out = torch.randn(N), torch.randn(N), torch.empty(N)
    times.update({f"one，{k} 个": t for k, t in zip((1, 2, 4, 8, 16), (8.0, 4.0, 2.0, 1.1, 1.0))})
    times.update({f"many，{k} 个": t for k, t in zip((1, 2, 4, 8, 16), (2.0, 1.05, 1.0, 1.0, 1.0))})

    def loop(k):  # 循环着算：派几个都算得对
        out.copy_(a + b)

    def no_loop(k):  # 一个线程只算一个：组少了，后面的元素没人算
        done = min(N, k * 1000)
        out[:done] = (a + b)[:done]

    result = hg.residency({"one": loop, "many": loop, "short": no_loop}, out=out, expect=a + b,
                          bytes_moved=12 * N, plot=False)
    assert list(result.table.index) == [1, 2, 4, 8, 16]
    assert result.enough == {"one": 8, "many": 2, "short": 16}  # 1.0 / 1.1 ≥ 0.9；1.0 / 1.05 ≥ 0.9
    assert set(result.problems) == {("short", 1), ("short", 2), ("short", 4), ("short", 8)}
    assert "没写到" in result.problems[("short", 1)]
    assert math.isnan(result.table.loc[1, "short_ms"]) and result.table.loc[16, "short_ms"] == 1.0
    assert result.table.loc[2, "many_gbps"] == pytest.approx(12 * N / 1.05 / 1e6)
    assert timed[:5] == [f"one，{k} 个" for k in (1, 2, 4, 8, 16)]
    printed = capsys.readouterr().out
    assert "one：每条 SIMD 派到 8 个 wave，带宽就到了它最快那一档的九成" in printed
    assert "✗ short，每条 SIMD 1 个" in printed


def test_residency_without_bytes_compares_speed_and_draws_a_line_per_kernel(fake_gpu):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, _ = fake_gpu
    times.update({f"one，{k} 个": t for k, t in zip((1, 4, 16), (3.0, 1.1, 1.0))})
    a, out = torch.randn(N), torch.empty(N)
    result = hg.residency({"one": lambda k: out.copy_(a), "two": lambda k: out.copy_(a)}, out=out, expect=a,
                          waves=(1, 4, 16))
    assert list(result.table.columns) == ["one_ms", "two_ms"] and result.enough == {"one": 4, "two": 1}
    assert len(plt.gca().get_lines()) == 2
    plt.close("all")


@pytest.mark.parametrize("kwargs,error,message", [
    ({"launches": {}}, TypeError, "至少写一个"),
    ({"launches": {"a": 1}}, TypeError, "要是函数"),
    ({"waves": (1, 1)}, ValueError, "不重复的正整数"),
    ({"waves": (0, 2)}, ValueError, "不重复的正整数"),
    ({"bytes_moved": 0}, ValueError, "有限的正数"),
    ({"expect": torch.zeros(3)}, ValueError, "一样的形状"),
])
def test_residency_arguments_are_checked(fake_gpu, kwargs, error, message):
    out = torch.zeros(N)
    arguments = {"launches": {"a": lambda k: None}, "out": out, "expect": out.clone(), "plot": False} | kwargs
    with pytest.raises(error, match=message):
        hg.residency(**arguments)

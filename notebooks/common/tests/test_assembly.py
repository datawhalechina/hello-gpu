"""hg.isa（3-2 读懂 ISA）在没有 GPU 的机器上能验证的部分。

HIP 版换上假的 hipcc：它把下面照 LLVM 的 AMDGPU 汇编格式手写的小样例（不是真实的编译输出）写到 -o 指定的文件。
Triton 版装了 Triton 时，用 Triton 自己的编译器在 CPU 上为 gfx1201 真编一遍（不启动 kernel，不要 GPU）。
真卡上 hipcc 编出的汇编和 %%hip 编进扩展的是不是同一份代码，留给 R-06 核对。
"""

import re

import pytest

import hello_gpu as hg
from hello_gpu import assembly
from hello_gpu.hip import HIPKernel

HIP_SOURCE = """\
__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
__global__ void other(float* out) { out[0] = 1.0f; }
"""

#: 照 LLVM 的 AMDGPU 汇编格式手写：两个 kernel，C++ 改过的名字；第 2 号文件是 HIP 的头文件，它的行不算单元里的行。
HIP_ASSEMBLY = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.text
\t.globl\t_Z5otherPf
\t.type\t_Z5otherPf,@function
_Z5otherPf:
\t.file\t0 "/build" "isa.hip" md5 0x00112233445566778899aabbccddeeff
\t.file\t1 "/build" "notebook_kernel.hip"
\t.loc\t1 5 37 prologue_end
\tv_mov_b32_e32 v0, 1.0
\ts_endpgm
.Lfunc_end0:
\t.size\t_Z5otherPf, .Lfunc_end0-_Z5otherPf
\t.globl\t_Z10vector_addPKfS0_Pfi         ; -- Begin function _Z10vector_addPKfS0_Pfi
\t.type\t_Z10vector_addPKfS0_Pfi,@function
_Z10vector_addPKfS0_Pfi:                ; @_Z10vector_addPKfS0_Pfi
.Lfunc_begin1:
\t.loc\t1 2 13 prologue_end             ; notebook_kernel.hip:2:13
\ts_load_b32 s2, s[0:1], 0x2c
\t.file\t2 "/opt/rocm/include/hip/amd_detail" "amd_hip_runtime.h"
\t.loc\t2 100 3
\ts_wait_kmcnt 0x0
\t.loc\t1 2 0
\tv_mad_u32_u24 v0, ttmp9, s2, v0
\t.loc\t1 3 9
\ts_load_b32 s2, s[0:1], 0x18
\ts_wait_kmcnt 0x0
\tv_cmpx_gt_i32_e32 s2, v0
\ts_cbranch_execz .LBB1_2
; %bb.1:
\t.loc\t1 3 25 is_stmt 0
\ts_load_b128 s[4:7], s[0:1], 0x0
\tv_lshlrev_b32_e32 v0, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_load_b32 v1, v0, s[4:5]
\tglobal_load_b32 v2, v0, s[6:7]
\ts_wait_loadcnt 0x0
\tv_add_f32_e32 v1, v1, v2      ; 注释不算指令
\tglobal_store_b32 v0, v1, s[8:9]
.LBB1_2:
\t.loc\t1 0 0
\ts_endpgm
.Lfunc_end1:
\t.size\t_Z10vector_addPKfS0_Pfi, .Lfunc_end1-_Z10vector_addPKfS0_Pfi
\t.rodata
\t.amdhsa_kernel _Z5otherPf
\t\t.amdhsa_next_free_vgpr 1
\t.end_amdhsa_kernel
\t.amdhsa_kernel _Z10vector_addPKfS0_Pfi
\t\t.amdhsa_group_segment_fixed_size 0
\t\t.amdhsa_private_segment_fixed_size 16
\t\t.amdhsa_next_free_vgpr 3
\t\t.amdhsa_next_free_sgpr 10
\t\t.amdhsa_wavefront_size32 1
\t.end_amdhsa_kernel
"""

METADATA = """\
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .name:           out
        .offset:         0
    .name:           _Z5otherPf
    .vgpr_count:     1
  - .args:
      - .name:           a
        .offset:         0
    .group_segment_fixed_size: 0
    .name:           _Z10vector_addPKfS0_Pfi
    .private_segment_fixed_size: 0
    .sgpr_count:     12
    .symbol:         _Z10vector_addPKfS0_Pfi.kd
    .vgpr_count:     3
    .vgpr_spill_count: 0
    .wavefront_size: 32
...
\t.end_amdgpu_metadata
"""


@pytest.fixture
def hipcc(monkeypatch):
    """假的 hipcc：把 HIP_ASSEMBLY（加上 .amdgpu_metadata）写到 -o 指定的文件，记下每次编的源码和参数。"""
    calls = []

    def run(arguments, log):
        output = arguments[arguments.index("-o") + 1]
        calls.append({"arguments": arguments, "source": open(arguments[-1], encoding="utf-8").read()})
        with open(output, "w", encoding="utf-8") as file:
            file.write(HIP_ASSEMBLY + METADATA)

    monkeypatch.setattr(assembly, "_run_hipcc", run)
    return calls


def _kernel(tmp_path, preset="binary_f32", entry="vector_add", source=HIP_SOURCE):
    config = {"preset": preset, "entry": entry, "architecture": "gfx1201"}
    return HIPKernel(entry, source, object(), "test", tmp_path / "build", 0.0, False, config)


@pytest.mark.parametrize("op,kind", [
    ("s_load_b128", "标量访存"), ("s_buffer_load_b32", "标量访存"), ("s_add_co_i32", "标量运算"),
    ("s_and_saveexec_b32", "标量运算"), ("v_add_f32_e32", "向量运算"), ("v_dual_mov_b32", "向量运算"),
    ("global_load_b128", "向量访存"), ("buffer_store_b32", "向量访存"), ("scratch_load_b32", "向量访存"),
    ("ds_load_b32", "LDS"), ("s_wait_loadcnt", "等访存"), ("s_wait_loadcnt_dscnt", "等访存"), ("s_waitcnt", "等访存"),
    ("s_waitcnt_vscnt", "等访存"), ("s_wait_kmcnt", "等访存"), ("s_wait_alu", "调度"), ("s_waitcnt_depctr", "调度"),
    ("s_delay_alu", "调度"), ("s_clause", "调度"), ("s_cbranch_execz", "程序控制"), ("s_endpgm", "程序控制"),
    ("s_barrier_signal", "程序控制"),
])
def test_kinds_follow_the_instruction_prefixes(op, kind):
    # s_wait_alu 等的是运算，不是访存：和 s_wait_loadcnt 分在两类
    assert assembly._kind(op) == kind


@pytest.mark.parametrize("code,expected", [
    (["global_load_b32 v1, v0, s[0:1]", "global_load_b32 v2, v0, s[2:3]", "s_wait_loadcnt 0x0",
      "global_store_b32 v0, v1, s[4:5]"], 8),  # 读两条再等：8 字节；写不算
    (["global_load_b128 v[0:3], v4, s[0:1]", "global_load_b32 v5, v4, s[2:3]", "global_load_b32 v6, v4, s[2:3]",
      "s_wait_loadcnt 0x1", "global_load_b128 v[8:11], v4, s[0:1]"], 24),  # 等到只剩最后 1 条：4 + 16 < 24
    (["global_load_b64 v[0:1], v4, s[0:1]", "s_wait_loadcnt_dscnt 0x100", "global_load_b64 v[2:3], v4, s[0:1]",
      "global_load_b64 v[6:7], v4, s[0:1]"], 24),  # 高 8 位是 load：留 1 条
    (["global_load_dwordx4 v[0:3], v4, s[0:1]", "s_waitcnt lgkmcnt(0)", "global_load_dword v5, v4, s[0:1]",
      "s_waitcnt vmcnt(0) lgkmcnt(0)", "global_load_dword v6, v4, s[0:1]"], 20),  # RDNA3 的写法：lgkmcnt 不管向量读
    (["s_load_b128 s[0:3], s[0:1], 0x0", "ds_load_b32 v1, v0", "global_atomic_add_f32 v0, v1, s[0:1]",
      "global_atomic_add_f32 v2, v0, v1, s[0:1] th:TH_ATOMIC_RETURN"], 4),  # 标量读、LDS、不带返回值的原子操作不算
    (["v_add_f32_e32 v0, v1, v2"], 0),
])
def test_inflight_counts_bytes_still_on_the_way(code, expected):
    assert assembly._inflight((line.split()[0], line) for line in code)[0] == expected


def test_hip_isa_maps_instructions_to_cell_lines(tmp_path, hipcc, capsys):
    result = hg.isa(_kernel(tmp_path))
    printed = capsys.readouterr().out
    assert (result.name, result.arch, result.route) == ("vector_add", "gfx1201", "hip")
    assert len(result.table) == 16  # 只有 vector_add 的指令，没有 other 的
    by_line = result.table.groupby("line")["text"].apply(list).to_dict()
    assert by_line[2] == ["s_load_b32 s2, s[0:1], 0x2c", "v_mad_u32_u24 v0, ttmp9, s2, v0"]
    assert by_line[0] == ["s_wait_kmcnt 0x0", "s_endpgm"]  # 头文件里的行、行号 0 都不算单元里的行
    assert "v_add_f32_e32 v1, v1, v2" in by_line[3]
    assert result.counts["向量访存"] == 3 and result.counts["等访存"] == 4
    assert result.inflight == 8
    assert result.info == {"vgpr": 3, "sgpr": 12, "wave": 32, "lds": 0, "scratch": 0, "vgpr_spill": 0,
                           "sgpr_spill": None}
    assert "同时在路上的读：每个 lane 最多 8 字节（2 条读）" in printed
    assert "if (i < n) out[i] = a[i] + b[i];" in printed


def test_hip_isa_compiles_the_cell_alone_with_line_numbers_and_reuses_the_result(tmp_path, hipcc):
    hg.isa(_kernel(tmp_path, preset="rows_f32"), listing=False)
    source = hipcc[0]["source"]
    # 单元里的第 1 行记作 notebook_kernel.hip 的第 1 行；rows_f32 自带的 block_sum 放在前面，kernel 能调用
    assert f'#line 1 "{assembly.HIP_FILE}"\n{HIP_SOURCE}' in source
    assert "float block_sum(float v)" in source.split("#line 1 \"notebook_kernel.hip\"")[0]
    assert "torch" not in source
    assert "--offload-arch=gfx1201" in hipcc[0]["arguments"]
    hg.isa(_kernel(tmp_path, preset="rows_f32"), listing=False)
    assert len(hipcc) == 1  # 源码没变：用上次的汇编
    hg.isa(_kernel(tmp_path, preset="rows_f32", source=HIP_SOURCE.replace("1.0f", "2.0f")), listing=False)
    assert len(hipcc) == 2


def test_resources_fall_back_to_the_kernel_descriptor(tmp_path, monkeypatch):
    def run(arguments, log):
        with open(arguments[arguments.index("-o") + 1], "w", encoding="utf-8") as file:
            file.write(HIP_ASSEMBLY)  # 没有 .amdgpu_metadata

    monkeypatch.setattr(assembly, "_run_hipcc", run)
    result = hg.isa(_kernel(tmp_path), listing=False)
    assert result.info == {"vgpr": 3, "sgpr": 10, "wave": 32, "lds": 0, "scratch": 16, "vgpr_spill": None,
                           "sgpr_spill": None}


def test_line_takes_a_number_or_text_from_the_source(tmp_path, hipcc, capsys):
    result = hg.isa(_kernel(tmp_path), listing=False)
    by_text = result.line("if (i < n)")
    assert by_text.number == 3 and list(by_text.table["line"]) == [3] * len(by_text.table)
    assert result.line(2).table["text"].tolist() == ["s_load_b32 s2, s[0:1], 0x2c", "v_mad_u32_u24 v0, ttmp9, s2, v0"]
    assert "这一行没有编出指令" in (result.line(4), capsys.readouterr().out)[1]
    with pytest.raises(ValueError, match="没有哪一行含有"):
        result.line("blockIdx.y")
    with pytest.raises(ValueError, match="HIP 版只有汇编"):
        result.stages(3)


def test_entry_that_is_not_in_the_assembly_lists_what_is(tmp_path, hipcc):
    with pytest.raises(ValueError, match=r"kernel add_more.*_Z5otherPf、_Z10vector_addPKfS0_Pfi"):
        hg.isa(_kernel(tmp_path, entry="add_more"))


def test_hipcc_failure_keeps_the_command_and_output_in_the_log(tmp_path, monkeypatch):
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", "/opt/rocm")
    monkeypatch.setattr(assembly.subprocess, "run", lambda *args, **kwargs: type(
        "Done", (), {"returncode": 1, "stdout": "", "stderr": "clang: error: unknown argument: '-gno-inline-line-tables'"})())
    log = tmp_path / "isa.log"
    with pytest.raises(RuntimeError, match="hipcc 没能把这个 kernel 编成汇编") as error:
        assembly._run_hipcc(["-S", "x.hip"], log)
    assert str(log) in str(error.value) and "unknown argument" in str(error.value)
    assert log.read_text(encoding="utf-8").startswith("/opt/rocm/bin/hipcc -S x.hip")


def test_triton_needs_the_compiled_kernel_not_the_function():
    class JitFunction:  # 只像 @triton.jit 的结果：有 run 和 fn，没有 asm
        fn = None

        def run(self):
            pass

    with pytest.raises(TypeError, match=r"compiled = add_kernel\[grid\]"):
        hg.isa(JitFunction())

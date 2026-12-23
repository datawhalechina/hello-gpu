"""hg.check_profiler、hg.counters、hg.thread_trace（3-3 硬件计数器与指令追踪）在没有 GPU 的机器上能验证的部分。

rocprofv3 换成假的：subprocess.run 换掉，按命令行在 --output-directory 里写出 rocprofv3 会写的 CSV。
指令追踪的样例 REAL_STATS 是真实的解码输出：RX 9070 XT（gfx1201）、ROCm 10.0.0、ROCprofiler-SDK 1.3.5 上追踪
vector_add_v0 第 7 次启动（SE 0、SIMD 0）解码出的 stats_*.csv，原件在旧版 code/part2-kernels/chapter8/evidence/
tool-audit/att/instruction-stats.csv；这里只把 Source 列的路径缩短了，数一个没改。计数器的读数是编的。
"""

import csv
import json
from pathlib import Path
import re

import pandas as pd
import pytest

import hello_gpu as hg
from hello_gpu import profiling, rocprof
from hello_gpu.hip import HIPKernel

REAL_STATS = '''\
"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"
2,13568,"; _ZN12_GLOBAL__N_113vector_add_v0EPKfS1_Pfm",0,0,0,0,"(anonymous namespace)::vector_add_v0(float const*, float const*, float*, unsigned long)"
2,13568,"s_clause 0x1",4124,4124,0,131694,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13572,"s_load_b32 s8, s[0:1], 0x2c",4124,11020,6896,0,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13580,"s_load_b256 s[0:7], s[0:1], 0x0",4124,4143,19,3,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13588,"v_mov_b32_e32 v1, 0",4124,4124,0,1806,"vector_add_hip.hip:40"
2,13592,"s_wait_kmcnt 0x0",4124,159748,155624,0,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13596,"s_and_b32 s8, s8, 0xffff",4124,4124,0,47,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13604,"s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)",0,0,0,0,"amd_hip_runtime.h:258 -> amd_hip_runtime.h:317 -> vector_add_hip.hip:40"
2,13608,"v_mad_co_u64_u32 v[0:1], null, s8, ttmp9, v[0:1]",4124,16496,0,34124,"vector_add_hip.hip:40"
2,13616,"s_delay_alu instid0(VALU_DEP_1)",0,0,0,0,"vector_add_hip.hip:40"
2,13620,"v_cmp_gt_u64_e32 vcc_lo, s[6:7], v[0:1]",4124,8248,0,17131,"vector_add_hip.hip:41"
2,13624,"s_and_saveexec_b32 s6, vcc_lo",4124,4124,0,62166,"vector_add_hip.hip:41"
2,13628,"s_cbranch_execz 27",4124,4124,0,32920,"vector_add_hip.hip:41"
2,13632,"v_lshlrev_b64_e32 v[0:1], 2, v[0:1]",4124,8248,0,9557,"vector_add_hip.hip:?"
2,13636,"s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)",0,0,0,0,"vector_add_hip.hip:?"
2,13640,"v_add_co_u32 v2, vcc_lo, s0, v0",4124,4124,0,16613,"vector_add_hip.hip:?"
2,13648,"v_add_co_ci_u32_e64 v3, null, s1, v1, vcc_lo",4124,5267,1143,16446,"vector_add_hip.hip:?"
2,13656,"v_add_co_u32 v4, vcc_lo, s2, v0",4124,4124,0,71,"vector_add_hip.hip:?"
2,13664,"s_wait_alu depctr_va_vcc(0)",0,0,0,0,"vector_add_hip.hip:?"
2,13668,"v_add_co_ci_u32_e64 v5, null, s3, v1, vcc_lo",4124,4124,0,66921,"vector_add_hip.hip:?"
2,13676,"global_load_b32 v2, v[2:3], off",4124,8255,7,61975,"vector_add_hip.hip:42"
2,13688,"global_load_b32 v3, v[4:5], off",4124,8248,0,0,"vector_add_hip.hip:42"
2,13700,"v_add_co_u32 v0, vcc_lo, s4, v0",4124,4124,0,34588,"vector_add_hip.hip:42"
2,13708,"s_wait_alu depctr_va_vcc(0)",0,0,0,0,"vector_add_hip.hip:42"
2,13712,"v_add_co_ci_u32_e64 v1, null, s5, v1, vcc_lo",4124,4124,0,62432,"vector_add_hip.hip:42"
2,13720,"s_wait_loadcnt 0x0",4124,11111887,11107763,0,"vector_add_hip.hip:42"
2,13724,"v_add_f32_e32 v2, v2, v3",4124,4124,0,124,"vector_add_hip.hip:42"
2,13728,"global_store_b32 v[0:1], v2, off",4124,12372,0,65950,"vector_add_hip.hip:42"
2,13740,"s_endpgm",4124,1481481,0,0,"vector_add_hip.hip:44"
'''

SOURCE = """\
__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
"""


def _kernel(tmp_path, entry="vector_add", preset="binary_f32", grid_limit=None):
    config = {"entry": entry, "preset": preset, "grid_limit": grid_limit}
    return HIPKernel(entry, SOURCE.replace("vector_add", entry), object(), "test", tmp_path / "build", 0.0, True, config)


@pytest.fixture
def stats_path(tmp_path):
    path = tmp_path / "stats_ui_output_agent_3208_dispatch_8.csv"
    path.write_text(REAL_STATS, encoding="utf-8")
    return path


# ---------------------------------------------------------------- 指令追踪：解析真实输出

def test_real_trace_per_wave_numbers(stats_path):
    traced = rocprof._traced("vector_add_v0", stats_path, None)
    assert traced.waves == 4124  # 入口那条指令的 Hitcount：每个追踪到的 wave 执行一次
    rows = list(csv.DictReader(REAL_STATS.splitlines()))[1:]
    total = sum(int(row["Latency"]) + int(row["Idle"]) for row in rows)
    assert traced.cycles == pytest.approx(total / 4124)
    # 访存：两条 s_load、s_wait_kmcnt、两条 global_load、s_wait_loadcnt、global_store，和 s_endpgm（它先等读写全部
    # 做完，RDNA4 指令集手册 16.5 节）；都是 Latency + Idle
    memory = 11020 + (4143 + 3) + 159748 + (8255 + 61975) + 8248 + 11111887 + (12372 + 65950) + 1481481
    assert traced.memory == pytest.approx(memory / 4124)
    assert traced.by_kind()["等访存"] == pytest.approx((159748 + 11111887) / 4124)
    top = traced.table.loc[traced.table["cycles"].idxmax()]
    assert top["text"] == "s_wait_loadcnt 0x0" and top["kind"] == "等访存"
    assert top["cycles"] / 4124 / traced.cycles > 0.8  # 一个 wave 八成多的周期在等这两条读
    assert "; _ZN" not in " ".join(traced.table["text"])  # kernel 名字那行注释不算指令


def test_print_shows_top_instruction_and_shares(stats_path, capsys):
    traced = rocprof._traced("vector_add_v0", stats_path, None)
    rocprof._print_traced(traced, {"waves": 524288}, 0)
    out = capsys.readouterr().out
    assert "追踪到 4124 个 wave（这次启动一共 524288 个" in out
    assert re.search(r"按类别：等访存 83\.\d% · 程序控制", out)
    assert re.search(r"s_wait_loadcnt 0x0\s+1\s+2694\s+2693\s+82\.3%", out)
    assert "按源码行" not in out  # 没有对上的行号就不列


def test_source_column_gives_cell_lines():
    frame = pd.DataFrame({"op": ["s_load_b32", "global_load_b32", "s_endpgm"],
                          "source": ["amd_hip_runtime.h:258 -> notebook_kernel.hip:2", "notebook_kernel.hip:3",
                                     "other.hip:9"]})
    assert rocprof._source_lines(frame, None) == [2, 3, 0]


def test_lines_aligned_with_isa_when_source_is_empty():
    static = pd.DataFrame({"line": [2, 2, 3, 3, 3, 4],
                           "op": ["s_load_b32", "v_mad_co_u64_u32", "v_cmpx_gt_i32_e64", "global_load_b32",
                                  "v_add_f32_e32", "s_endpgm"]})
    # 反汇编多出一条 s_nop、v_cmpx 没写 _e64：对上的照抄行号，多出的那条是 0
    frame = pd.DataFrame({"op": ["s_load_b32", "v_mad_co_u64_u32", "s_nop", "v_cmpx_gt_i32", "global_load_b32",
                                 "v_add_f32_e32", "s_endpgm"], "source": [""] * 7})
    assert rocprof._source_lines(frame, static) == [2, 2, 0, 3, 3, 3, 4]


def test_missing_columns_are_reported(tmp_path):
    path = tmp_path / "stats_x.csv"
    path.write_text('"Vaddr","Instruction","Hitcount"\n1,"s_endpgm",1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="latency"):
        rocprof._stats_frame(path)


# ---------------------------------------------------------------- 计数器：读数、对照、核对

def test_medians_drop_the_warmup_launch():
    records = [{"kernel": "add", "counter": "SQ_WAVES_sum", "value": value, "dispatch": dispatch}
               for dispatch, value in ((5, 1.0), (2, 999.0), (9, 3.0), (7, 2.0))]
    assert rocprof._medians(records) == {("add", "SQ_WAVES_sum"): (2.0, 3)}
    single = [{"kernel": "add", "counter": "X", "value": 4.0, "dispatch": 1}]
    assert rocprof._medians(single) == {("add", "X"): (4.0, 1)}


def test_counter_rows_compare_with_launch_assembly_and_bytes():
    launch = {"n": 1 << 24, "block": 256, "blocks": 65536, "wave": 32, "waves": 524288, "grid_limit": None}
    static = pd.DataFrame({"kind": ["向量运算"] * 11 + ["标量访存"] * 4})
    waves = rocprof._counter_row("add", "SQ_WAVES_sum", (524288.0, 3), launch, static, None)
    assert waves["check"].startswith("✓") and waves["reference"] == "按启动配置算：524288"
    wrong = rocprof._counter_row("add", "SQ_WAVES_sum", (262144.0, 3), launch, static, None)
    assert wrong["check"].startswith("✗")
    valu = rocprof._counter_row("add", "SQ_INSTS_VALU", (11 * 524288.0, 3), launch, static, None)
    assert valu["per_wave"] == 11 and valu["reference"] == "汇编里的向量运算：11 条"
    fetch = rocprof._counter_row("add", "FETCH_SIZE", (0.0, 3), launch, static, None)
    assert fetch["reference"] == "a、b 各读一遍：131072 KB" and fetch["check"] == "0：没测到"
    lds = rocprof._counter_row("add", "SQ_INSTS_LDS", (0.0, 3), launch, static, None)
    assert lds["check"] == "0"  # 没用 LDS 的 kernel 本来就是 0，不说没测到
    lost = rocprof._counter_row("add", "TCP_REQ", None, launch, static, "退出码 1")
    assert pd.isna(lost["value"]) and lost["check"] == "没读出来：退出码 1"


def test_include_regex_picks_only_the_named_entries(tmp_path):
    kernels = {"add": _kernel(tmp_path), "chunks": _kernel(tmp_path, "chunks")}
    pattern = rocprof._include_regex(kernels)
    assert pattern == r"(^|\W)(vector_add|chunks)\("
    # rocprofv3 的正则引擎认分组、|、\W，不认 (?: 和 \b；这里用 Python 的 re 验同一个写法的意思
    for name, expected in (("vector_add(float const*, float const*, float*, int)", True),
                           ("(anonymous namespace)::chunks(float const*, float const*, float*, int)", True),
                           ("my_vector_add(float const*)", False), ("vector_add2(float const*)", False)):
        assert bool(re.search(pattern, name)) is expected, name
    assert "(?:" not in pattern and r"\b" not in pattern


def test_kernel_and_launch_checks(tmp_path):
    with pytest.raises(ValueError, match="binary_f32"):
        rocprof._kernel_table(_kernel(tmp_path, preset="reduce_f32"), "hg.counters()")
    with pytest.raises(ValueError, match="同名"):
        rocprof._kernel_table({"a": _kernel(tmp_path), "b": _kernel(tmp_path)}, "hg.counters()")
    table = rocprof._kernel_table({"add": _kernel(tmp_path), "chunks": _kernel(tmp_path, "chunks")}, "x")
    launches = rocprof._launches(table, 1 << 24, 256, {"chunks": 2048}, 32)
    assert (launches["add"]["blocks"], launches["add"]["waves"]) == (65536, 524288)
    assert (launches["chunks"]["blocks"], launches["chunks"]["waves"]) == (2048, 16384)
    assert rocprof._launches(table, 1000, 256, 3, 32)["add"]["blocks"] == 3  # 一个整数给每个 kernel 用
    with pytest.raises(ValueError, match="不认识的 kernel"):
        rocprof._launches(table, 1000, 256, {"typo": 1}, 32)


def test_counter_groups():
    assert rocprof._counter_groups(None) == [tuple(group) for group in rocprof.DEFAULT_COUNTERS]
    assert rocprof._counter_groups(["A", ("B", "C")]) == [("A",), ("B", "C")]
    with pytest.raises(TypeError):
        rocprof._counter_groups("SQ_WAVES")
    with pytest.raises(ValueError, match="两遍"):
        rocprof._counter_groups(["A", ("A", "B")])
    with pytest.raises(ValueError, match="名字"):
        rocprof._counter_groups(["TCC_HIT[0]"])


# ---------------------------------------------------------------- 假的 rocprofv3：整条流程

@pytest.fixture
def fake_profiler(tmp_path, monkeypatch):
    """换掉 GPU、rocprofv3 和 hipcc：pmc 按 readings 写 counter_collection.csv，att 按 stats 写 stats_*.csv。
    calls 记下每次的命令和 input.json。"""
    state = {"readings": {}, "stats": {}, "fail_groups": set(), "calls": []}
    monkeypatch.setattr(rocprof, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(rocprof, "_device", lambda: {"gfx": "gfx1201", "wave": 32, "cus": 64})
    monkeypatch.setattr(rocprof, "artifact_root", lambda: tmp_path / "artifacts")
    monkeypatch.setattr(profiling, "capabilities", lambda: {
        "available": True, "enabled": True, "rocprofv3": "/sdk/bin/rocprofv3", "rocm_root": "/sdk",
        "library_dirs": ["/sdk/lib"]})
    monkeypatch.setattr(rocprof, "_decoder_dirs", lambda caps: ["/sdk/lib"])
    monkeypatch.setattr(rocprof, "_static_kinds", lambda kernel: pd.DataFrame({
        "line": [2] * 11 + [3], "kind": ["向量运算"] * 11 + ["程序控制"], "op": ["v_add_f32_e32"] * 11 + ["s_endpgm"]}))
    monkeypatch.setattr(rocprof, "_perf_level", lambda: ("auto", "auto（card1，PCI 0000:03:00.0）"))
    monkeypatch.setattr(rocprof, "_AVAILABLE", {})

    def run(command, **kwargs):
        out = Path(command[command.index("--output-directory") + 1])
        payload = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        state["calls"].append({"command": command, "input": payload, "env": kwargs.get("env")})
        out.mkdir(parents=True, exist_ok=True)
        if "--pmc" in command:
            group = tuple(command[command.index("--pmc") + 1:command.index("--kernel-include-regex")])
            if group in state["fail_groups"]:
                return type("Done", (), {"returncode": 1, "stdout": "", "stderr": "E fatal: cannot collect together"})()
            with (out / "run_counter_collection.csv").open("w", newline="", encoding="utf-8") as sink:
                writer = csv.DictWriter(sink, ["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
                writer.writeheader()
                dispatch = 0
                for name, spec in payload["kernels"].items():
                    for launch in range(payload["launches"]):
                        dispatch += 1
                        for counter in group:
                            if (name, counter) not in state["readings"]:  # 这张卡上没有的计数器：什么也不写
                                continue
                            value = state["readings"][(name, counter)] * (9 if launch == 0 else 1)  # 热身那次故意不一样
                            writer.writerow({"Dispatch_Id": dispatch, "Counter_Name": counter, "Counter_Value": value,
                                             "Kernel_Name": f"{spec['entry']}(float const*, float const*, float*, int)"})
        else:
            name = next(iter(payload["kernels"]))
            if name in state["stats"]:
                (out / "stats_ui_output_agent_7_dispatch_3.csv").write_text(state["stats"][name], encoding="utf-8")
                (out / "ui_output_agent_7_dispatch_3").mkdir()
                (out / "ui_output_agent_7_dispatch_3" / "code.json").write_text("{}", encoding="utf-8")
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": "W ok"})()

    monkeypatch.setattr(rocprof.subprocess, "run", run)
    return state


def test_counters_flow_reads_groups_and_splits_a_failed_group(tmp_path, fake_profiler, capsys):
    kernels = {"chunks": _kernel(tmp_path, "chunks"), "mine": _kernel(tmp_path, "mine")}
    for name in kernels:
        fake_profiler["readings"].update({(name, "SQ_WAVES_sum"): 16384, (name, "SQ_INSTS_VALU"): 16384 * 300,
                                          (name, "TCP_REQ"): 0, (name, "FETCH_SIZE"): 0})
    fake_profiler["fail_groups"].add(("SQ_WAVES_sum", "SQ_INSTS_VALU"))  # 两个一起读不出来：拆开再读
    result = hg.counters(kernels, n=1 << 24, grid_limits=2048)
    commands = [call["command"] for call in fake_profiler["calls"]]
    groups = [tuple(c[c.index("--pmc") + 1:c.index("--kernel-include-regex")]) for c in commands]
    assert groups == [("SQ_WAVES_sum", "SQ_INSTS_VALU"), ("SQ_WAVES_sum",), ("SQ_INSTS_VALU",), ("TCP_REQ",),
                      ("FETCH_SIZE",)]
    first = commands[0]
    assert first[:3] == ["/sdk/bin/rocprofv3", "--rocm-root", "/sdk"]
    assert first[first.index("--kernel-include-regex") + 1] == r"(^|\W)(chunks|mine)\("
    assert first[first.index("--output-format") + 1] == "csv"
    payload = fake_profiler["calls"][0]["input"]
    assert payload["launches"] == 4 and payload["kernels"]["mine"]["grid_limit"] == 2048
    assert payload["kernels"]["mine"]["build_grid_limit"] is None  # 照原来的设置编译：构建目录里的能直接用
    assert result.value("mine", "SQ_WAVES_sum") == 16384  # 热身那次（9 倍）不算
    assert result.value("mine", "SQ_INSTS_VALU") / 16384 == 300
    out = capsys.readouterr().out
    assert "✓ 对得上" in out and "0：没测到" in out and "auto" in out
    assert "mine：2048 组 × 256 个线程（wave32），一共 16384 个 wave" in out


def test_counters_still_try_names_this_card_does_not_list(tmp_path, fake_profiler, capsys):
    fake_profiler["readings"].update({("add", "SQ_WAVES_sum"): 524288})
    rocprof._AVAILABLE["gfx1201"] = ("SQ_WAVES_sum",)
    result = hg.counters({"add": _kernel(tmp_path)}, n=1 << 24, names=[("SQ_WAVES_sum", "TCP_REQ")])
    groups = [tuple(c[c.index("--pmc") + 1:c.index("--kernel-include-regex")])
              for c in (call["command"] for call in fake_profiler["calls"])]
    assert groups == [("SQ_WAVES_sum",), ("TCP_REQ",)]  # 没列出来的名字单独读，不连累同组的
    assert result.value("add", "SQ_WAVES_sum") == 524288 and result.value("add", "TCP_REQ") is None
    assert "列出的计数器里没有它" in capsys.readouterr().out


def test_thread_trace_flow_metrics_and_cleanup(tmp_path, fake_profiler, capsys):
    fake_profiler["stats"]["chunks"] = REAL_STATS
    fake_profiler["stats"]["mine"] = REAL_STATS.replace("11111887,11107763", "1111887,1107763")  # 等得少
    kernels = {"chunks": _kernel(tmp_path, "chunks"), "mine": _kernel(tmp_path, "mine")}
    result = hg.thread_trace(kernels, n=1 << 24, grid_limits=2048, simd=2)
    command = fake_profiler["calls"][0]["command"]
    for flag, value in (("--att-simd-select", "2"), ("--att-shader-engine-mask", "0x1"),
                        ("--kernel-iteration-range", "2"), ("--att-library-path", "/sdk/lib")):
        assert command[command.index(flag) + 1] == value
    assert fake_profiler["calls"][0]["input"]["launches"] == 2
    assert not list(result.directory.rglob("ui_output_*"))  # 默认删掉解码出的大目录
    assert list(result.directory.rglob("stats_*.csv"))
    metrics = result.metrics("mine", base="chunks")
    assert set(metrics) == {"cycles", "mem_cycles", "base_cycles", "base_mem_cycles"}
    assert metrics["base_mem_cycles"] / metrics["mem_cycles"] > 3
    assert metrics["base_mem_cycles"] - metrics["mem_cycles"] == pytest.approx(10000000 / 4124)
    table = result.table("chunks")
    assert table["share"].sum() == pytest.approx(1.0) and table["runs"].max() == 1
    out = capsys.readouterr().out
    assert "每个 wave 平均的周期，比一比" in out and "访存（发读写、等数据、等写完）" in out


def test_thread_trace_failure_keeps_going_and_metrics_is_empty(tmp_path, fake_profiler, capsys):
    result = hg.thread_trace({"add": _kernel(tmp_path)}, n=1024)
    assert "add" in result.failures and not result.kernels
    assert result.metrics("add") == {}
    assert "没有追踪成" in capsys.readouterr().out
    with pytest.raises(KeyError):
        result.metrics("typo")
    with pytest.raises(ValueError, match="simd"):
        hg.thread_trace({"add": _kernel(tmp_path)}, n=1024, simd=4)


def test_child_process_can_import_this_checkout(tmp_path, fake_profiler):
    fake_profiler["stats"]["add"] = REAL_STATS
    hg.thread_trace({"add": _kernel(tmp_path)}, n=1024)
    source = str(Path(rocprof.__file__).resolve().parents[1])
    assert fake_profiler["calls"][0]["env"]["PYTHONPATH"].split(":")[0] == source


# ---------------------------------------------------------------- 检查工具

AVAIL_ROCM7 = """\
GPU                           :\t0
Name                          :\tgfx1201
PMC                           :

GRBM_COUNT      GRBM_GUI_ACTIVE SQ_WAVES        SQ_WAVES_sum
TCP_REQ         FETCH_SIZE


"""

AVAIL_ROCM10 = """\
GPU                           :\t0
Name                          :\tgfx1201
pmc                           :

SQ_WAVES_sum  SQ_INSTS_VALU


GPU                           :\t1
Name                          :\tgfx1100
pmc                           :

                               No pmc counters supported

"""


def test_parse_avail_both_formats():
    assert rocprof._parse_avail(AVAIL_ROCM7) == {
        "gfx1201": ["GRBM_COUNT", "GRBM_GUI_ACTIVE", "SQ_WAVES", "SQ_WAVES_sum", "TCP_REQ", "FETCH_SIZE"]}
    assert rocprof._parse_avail(AVAIL_ROCM10) == {"gfx1201": ["SQ_WAVES_sum", "SQ_INSTS_VALU"], "gfx1100": []}


def _card(root, name, vendor, level=None):
    device = root / f"{name}-device"
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor + "\n")
    if level is not None:
        (device / "power_dpm_force_performance_level").write_text(level + "\n")
    (root / name).mkdir()
    (root / name / "device").symlink_to(device)


def test_performance_level_from_sysfs(tmp_path, monkeypatch):
    monkeypatch.setattr(rocprof, "_DRM", tmp_path)
    monkeypatch.setattr(rocprof, "_pci_prefix", lambda: None)
    _card(tmp_path, "card0", "0x8086", "auto")  # 不是 AMD 的卡不算
    _card(tmp_path, "card1", "0x1002", "auto")
    level, detail = rocprof._perf_level()
    assert level == "auto" and "card1" in detail
    _card(tmp_path, "card2", "0x1002", "profile_standard")
    level, detail = rocprof._perf_level()  # 两块 AMD 卡、认不出是哪一块、又不一样
    assert level is None and "card1：auto" in detail and "card2：profile_standard" in detail


def test_check_items(monkeypatch):
    monkeypatch.setattr(rocprof, "_guide", lambda anchor: f"https://site/handbook/setup/#{anchor}")
    missing, found = rocprof._check_items({"available": False, "enabled": True}, "gfx1201")
    assert not found and [item.status for item in missing.items] == ["fail", "skip", "skip", "skip"]

    monkeypatch.setattr(rocprof, "_version", lambda caps: ("1.3.5", "10.0.0", None))
    monkeypatch.setattr(rocprof, "_list_counters", lambda caps, gfx: (("SQ_WAVES_sum", "TCP_REQ"), None))
    monkeypatch.setattr(rocprof, "_decoder_dirs", lambda caps: ["/sdk/lib"])
    monkeypatch.setattr(rocprof, "_perf_level", lambda: ("auto", "auto（card1，PCI 0000:03:00.0）"))
    monkeypatch.setattr(rocprof, "_AVAILABLE", {})
    caps = {"available": True, "enabled": True, "rocprofv3": "/sdk/bin/rocprofv3"}
    check, found = rocprof._check_items(caps, "gfx1201")
    assert found and check.ok and check.counters == ("SQ_WAVES_sum", "TCP_REQ") and check.att == "trace"
    statuses = {item.name: item.status for item in check.items}
    assert statuses == {"rocprofv3": "ok", "硬件计数器": "ok", "指令追踪": "ok", "功耗模式": "warn"}
    assert rocprof._AVAILABLE["gfx1201"] == ("SQ_WAVES_sum", "TCP_REQ")  # hg.counters 读不出来时用它说明原因
    power = check.items[-1]
    assert power.link == rocprof.PERF_LEVEL_DOC and "profile_standard" in power.hint

    monkeypatch.setattr(rocprof, "_perf_level", lambda: ("profile_standard", "profile_standard（card1）"))
    monkeypatch.setattr(rocprof, "_decoder_dirs", lambda caps: [])
    check, _ = rocprof._check_items(caps, "gfx90c")
    statuses = {item.name: item.status for item in check.items}
    assert statuses["指令追踪"] == "warn" and statuses["功耗模式"] == "ok"  # 支持表里没有 gfx90c；不是 RDNA3、RDNA4


def test_avail_tool_runs_python_scripts_with_this_python(tmp_path):
    tool = tmp_path / "rocprofv3"
    tool.write_text("#!/usr/bin/env python3\n")
    (tmp_path / "rocprofv3-avail").write_text("#!/usr/bin/env python3\nimport sys\n")
    command = rocprof._avail_tool({"rocprofv3": str(tool)})
    assert command[0].endswith("python") or "python" in Path(command[0]).name
    assert command[1] == str(tmp_path / "rocprofv3-avail")


def test_avail_library_points_to_the_versioned_list_tool_of_pip_rocm(tmp_path):
    # pip 装的 ROCm（rocm_sdk_core）：lib/rocprofiler-sdk 里只有 .so.1，rocprofv3-avail 默认去找的 .so 不在，要把它交过去
    tool = tmp_path / "bin" / "rocprofv3-avail"
    tool.parent.mkdir()
    tool.write_text("#!/usr/bin/env python3\n")
    library = tmp_path / "lib" / "rocprofiler-sdk"
    library.mkdir(parents=True)
    (library / "librocprofv3-list-avail.so.1").write_bytes(b"")
    assert rocprof._avail_library(str(tool)) == str(library / "librocprofv3-list-avail.so.1")
    # /opt/rocm 那种：不带版本号的 .so 在，rocprofv3-avail 自己找得到，不用管
    (library / "librocprofv3-list-avail.so").write_bytes(b"")
    assert rocprof._avail_library(str(tool)) is None
    # 都没有：交给 rocprofv3-avail 自己报错
    assert rocprof._avail_library(str(tmp_path / "elsewhere" / "bin" / "rocprofv3-avail")) is None

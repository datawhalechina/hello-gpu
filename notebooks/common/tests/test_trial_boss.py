"""试炼场 Boss（hello_gpu.trialboss）在没有 GPU 的机器上能验证的部分。

模型、换进模型、模块的标注、前向 A/B 用一个缩小的模型在 CPU 上真跑；profile 和计数器换成编的 profiler 事件和假的
rocprofv3（按命令行写 CSV）；报告的结论用照请求交回的计时核对（数是编的），Triton 路线另用解释器（TRITON_INTERPRET=1）
在子进程里把报告真跑一遍。CPU 上的耗时没有意义，真卡上的结果留给 R-10。
"""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from hello_gpu import agentlab as A
from hello_gpu import boss as forge
from hello_gpu import lab, multiagent as M, profiling, rocprof, stars
from hello_gpu import trialboss as B

needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                  reason="没装 Triton：Triton 路线用它的解释器在 CPU 上跑")
#: 缩小的模型：2 层，每个 token 64 维；一批 2 条序列 × 16 个 token。
SMALL = {"dim": 64, "heads": 4, "hidden": 128, "layers": 2, "batch": 2, "seq": 16}
OUTLINE = json.loads((Path(__file__).resolve().parents[3] / "docs" / "course" / "outline.json").read_text(encoding="utf-8"))
RULES = next(stage for stage in OUTLINE["stages"] if stage["id"] == B.STAGE)["lab"]["stars"]


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))
    return tmp_path


def small_model(**changes):
    return B.model(device="cpu", **(SMALL | changes))


def make_task(route="triton", pairs=5):
    net, h = small_model()
    return B.task(route, net, h, device="cpu", data={"warmup": 1, "repeat": 3}, pairs=pairs)


def torch_version(task, name="mine", eps=B.EPS):
    """一版用 PyTorch 写的 RMSNorm（结果写进 out），当成读者交的版本。"""
    return forge.Version(name, B.OP, task.route, f"源码 {name} {eps}", {},
                         lambda x, w, *, out: out.copy_(F.rms_norm(x, (x.shape[-1],), w, eps)))


# ---------------------------------------------------------------- 模型

def test_model_is_seeded_and_counts_its_parameters(capsys):
    net, h = small_model()
    again, h2 = small_model()
    assert torch.equal(h, h2) and all(torch.equal(a, b) for a, b in zip(net.parameters(), again.parameters()))
    _, h3 = B.model(device="cpu", seed=1, **SMALL)
    assert not torch.equal(h, h3)
    assert sum(p.numel() for p in net.parameters()) == B._parameters(SMALL)
    assert not any(p.requires_grad for p in net.parameters()) and net.config == SMALL and net.seed == 0
    norm = net.layers[0].attention_norm.weight
    assert not torch.equal(norm, torch.ones_like(norm))  # 当成训练过的权重：不全是 1
    assert net(h).shape == h.shape
    assert "照 Llama 2 参考实现" in capsys.readouterr().out
    with pytest.raises(ValueError, match="整数倍"):
        B.model(device="cpu", **(SMALL | {"heads": 5}))
    with pytest.raises(ValueError, match="不认识的设置"):
        B.model(device="cpu", width=3)
    assert B._parameters(B.CONFIG) == 4 * (4 * 1024 ** 2 + 3 * 1024 * 2816 + 2 * 1024) + 1024


def test_swap_shares_the_weights_and_leaves_the_model_alone():
    net, h = small_model()
    calls = []

    def kernel(x, w, out):
        calls.append(tuple(x.shape))
        return out.copy_(F.rms_norm(x, (x.shape[-1],), w, B.EPS))

    other = B._swapped(net, kernel, "torch_norm")
    assert isinstance(net.layers[0].attention_norm, B.RMSNorm) and isinstance(other.norm, B._Swapped)
    assert other.layers[1].ffn_norm.weight is net.layers[1].ffn_norm.weight
    assert other.layers[0].attention.wq.weight is net.layers[0].attention.wq.weight
    assert torch.allclose(other(h), net(h), rtol=1e-5, atol=1e-5)
    assert len(calls) == 2 * SMALL["layers"] + 1  # 每层 2 个，最后 1 个
    with B._SiteMarks(other):  # 往复制品上挂钩子，不碰原模型
        assert len(other.layers[0]._forward_hooks) == 1 and len(net.layers[0]._forward_hooks) == 0
    assert len(other.layers[0]._forward_hooks) == 0
    with pytest.raises(TypeError, match="make"):
        B.swap(net, "不是函数")


def test_site_marks_put_every_op_under_its_place():
    net, h = small_model()
    with B._SiteMarks(net), profile(activities=[ProfilerActivity.CPU]) as recorder, torch.no_grad():
        net(h)

    def site(event):
        node = event.cpu_parent
        while node is not None:
            if node.name.startswith(B._TAG):
                return node.name[len(B._TAG):]
            node = node.cpu_parent
        return None

    places = {}
    for event in recorder.events():
        if event.name.startswith("aten::") and site(event) is not None and event.cpu_parent.name.startswith(B._TAG):
            places.setdefault(event.name, set()).add(site(event))
    assert places["aten::linear"] == {"matmul"}
    assert places["aten::pow"] == places["aten::rsqrt"] == places["aten::mean"] == {"rms_norm"}
    assert places["aten::silu"] == {"silu_mul"} and places["aten::scaled_dot_product_attention"] == {"attention"}
    assert places["aten::add"] == {"rms_norm", "residual"}  # 加 ε 在 RMSNorm 里，残差相加在每一层
    assert places["aten::mul"] == {"rms_norm", "silu_mul"}


# ---------------------------------------------------------------- 前向的时间花在哪

def fake_line(kernels):
    """编一遍前向（lab._trace_runs 的格式）：kernels 是 [(标注, 算子, kernel 名, 微秒)]，标注下面挂算子，算子启动 kernel。"""
    ops, gpu, index = [], [], {}
    for mark, op, name, us in kernels:
        if mark not in index:
            index[mark] = len(ops)
            ops.append({"name": mark, "start": 0.0, "dur": 1.0, "parent": None})
        ops.append({"name": op, "start": 0.0, "dur": 1.0, "parent": index[mark]})
        gpu.append({"name": name, "start": 0.0, "dur": us, "kind": "kernel", "stream": 0, "op": len(ops) - 1,
                    "launch": None})
    gpu.append({"name": "Memcpy HtoD", "start": 0.0, "dur": 5.0, "kind": "memcpy", "stream": 0, "op": None, "launch": None})
    gpu.append({"name": "orphan_kernel", "start": 0.0, "dur": 2.0, "kind": "kernel", "stream": 0, "op": None, "launch": None})
    return {"span_us": 1000.0, "cpu_us": 100.0, "gpu_us": 900.0, "ops": ops, "launches": [], "gpu": gpu}


LINE = fake_line([("hg.site:matmul", "aten::mm", "void Cijk_Ailk_Bljk(float*)", 600.0),
                  ("hg.site:rms_norm", "aten::pow", "void at::native::vectorized_elementwise_kernel<4, pow>(int)", 40.0),
                  ("hg.site:rms_norm", "aten::mean", "void at::native::reduce_kernel<512, 1>(float)", 50.0),
                  ("hg.site:silu_mul", "aten::silu", "silu_kernel", 60.0),
                  ("hg.site:residual", "aten::add", "add_kernel", 30.0),
                  ("hg.site:attention", "aten::_flash_attention_forward", "attn_fwd", 120.0)])


def test_site_times_walk_up_to_the_nearest_mark():
    times = B._site_times(LINE)
    assert times["matmul"] == {"kernels": 1, "us": 600.0, "names": {"Cijk_Ailk_Bljk": 1}}
    assert times["rms_norm"]["kernels"] == 2 and times["rms_norm"]["us"] == 90.0
    assert times["other"]["us"] == 2.0  # 找不到标注的 kernel 算「别的」；拷贝不算 kernel


def test_rows_put_the_roof_next_to_each_place_and_pick_an_eager_one():
    config = B.CONFIG
    bill = B._bill(config)
    t = config["batch"] * config["seq"]
    assert bill["rms_norm"]["calls"] == 9 and bill["rms_norm"]["bytes"] == 9 * 4 * (2 * t * 1024 + 1024)
    assert bill["matmul"]["flops"] == 4 * 2 * t * (4 * 1024 * 1024 + 3 * 1024 * 2816)
    assert bill["attention"]["flops"] == 4 * 2 * 16 * 1024 * 1024 * 1024  # 因果：q·k 只算一半
    peak = {"gbps": 600.0, "tflops": 40.0}
    times = {"matmul": {"kernels": 28, "us": 60000.0, "names": {}}, "attention": {"kernels": 8, "us": 6000.0, "names": {}},
             "rms_norm": {"kernels": 54, "us": 8000.0, "names": {}}, "silu_mul": {"kernels": 8, "us": 4000.0, "names": {}},
             "residual": {"kernels": 8, "us": 2000.0, "names": {}}}
    rows = B._profile_rows(times, bill, peak)
    assert [row["site"] for row in rows] == ["matmul", "rms_norm", "attention", "silu_mul", "residual"]
    norm = next(row for row in rows if row["site"] == "rms_norm")
    roof = bill["rms_norm"]["bytes"] / (600.0 * 1e6)
    assert norm["roof_ms"] == pytest.approx(roof) and norm["saved_ms"] == pytest.approx(8.0 - roof)
    assert norm["bound"] == pytest.approx(80.0 / (80.0 - (8.0 - roof))) and norm["share"] == pytest.approx(0.1)
    assert B._pick(rows) == "rms_norm"  # 矩阵乘能省得更多，可它是库的 kernel
    fast = B._profile_rows(times | {"rms_norm": {"kernels": 9, "us": 100.0, "names": {}}}, bill, peak)
    assert next(row for row in fast if row["site"] == "rms_norm")["saved_ms"] == 0.0  # 比屋顶还快：缓存
    assert B._pick(fast) == "silu_mul"
    bare = B._profile_rows(times, bill, None)
    assert all(row["roof_ms"] is None for row in bare) and B._pick(bare) is None


def test_profile_records_runs_and_keeps_the_middle_one(artifacts, monkeypatch, capsys):
    net, h = small_model()
    slow = fake_line([("hg.site:rms_norm", "aten::pow", "pow_kernel", 2000.0)])
    lines = [LINE, slow, fake_line([("hg.site:rms_norm", "aten::pow", "pow_kernel", 1.0)])]
    recorded = []
    monkeypatch.setattr(lab, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(lab, "_device", lambda: {"name": "编的卡", "gfx": "gfx1201", "cus": 64, "wave": 32})
    monkeypatch.setattr(lab, "_synchronize", lambda: None)
    monkeypatch.setattr(lab, "_record", lambda fn, labels: (recorded.append(labels), fn(), [])[2])
    monkeypatch.setattr(lab, "_trace_runs", lambda events, labels: lines)
    result = B.profile(net, h, repeat=3, peak={"gbps": 600.0, "tflops": 40.0})
    assert recorded == [[f"{B._RUN_TAG} #1", f"{B._RUN_TAG} #2", f"{B._RUN_TAG} #3"]]
    assert result.data["runs"] == 3 and result.data["gpu_ms"] == pytest.approx(0.902)  # GPU 时间排中间的是 LINE
    assert result.pick == "rms_norm" and list(result.table.index)[0] == "matmul"
    saved = json.loads(result.path.read_text(encoding="utf-8"))
    assert saved["stage"] == B.STAGE and saved["config"] == SMALL and saved["sites"][0]["site"] == "matmul"
    out = capsys.readouterr().out
    assert "照公式写的几处里，RMSNorm（照公式的 6 个算子）最多能省" in out and "库的 kernel" in out
    monkeypatch.setattr(lab, "_trace_runs", lambda events, labels: [])
    assert B.profile(net, h, repeat=1, peak={"gbps": 1.0, "tflops": 1.0}).data["sites"] == []


# ---------------------------------------------------------------- 任务、一版实现、比较、前向 A/B

def test_task_card_names_the_model_the_opponent_and_the_stars():
    task = make_task("hip")
    card = repr(task)
    assert "模型里照公式写的 6 个算子" in card and A._OPS["rms_norm"]["contract"]["hip"] in card
    assert "32×64" in card and "★3" in card and "RMSNorm 一次前向调用 5 次" in card
    assert task.tools.task["timing"] == [[32, 64], [64]] and task.start == A._HIP_RMS_START
    with pytest.raises(ValueError, match="model、again"):
        task.version(A._TRITON_RMS_ONE, name="model")
    with pytest.raises(TypeError):
        task.version(A._TRITON_RMS_ONE, block=128)  # 配置写在源码里
    net, h = small_model()
    with pytest.raises(ValueError, match="h 要是"):
        B.task("triton", net, h[0])
    with pytest.raises(TypeError, match="boss.model"):
        B.task("triton", torch.nn.Linear(2, 2), h)


def test_compare_uses_the_model_as_the_baseline(monkeypatch):
    seen = []
    monkeypatch.setattr(lab, "compare", lambda lines, **kwargs: seen.append((sorted(lines), kwargs)) or "table")
    task = make_task()
    mine = torch_version(task)
    assert task.compare(mine) == "table" and seen[-1][0] == ["copy", "model", "torch"]  # 还没校验：不计时
    assert task.check(mine).all_passed
    task.compare(mine)
    assert seen[-1] == (["copy", "mine", "model", "torch"], {"bytes_moved": 4 * (2 * 32 * 64 + 64), "baseline": "model"})


def test_ab_checks_the_forward_before_it_times_it(capsys):
    task = make_task()
    mine = torch_version(task)
    assert task.ab(mine) is None and "还没过七种形状的校验" in capsys.readouterr().out
    task.check(mine)
    result = task.ab(mine)
    assert result.checks.passed == result.checks.total == 3
    assert set(result.times) == {"model", "again", "mine"} and len(result.times["mine"]) == 5
    assert set(result.stats["mine"]) >= {"median_ms", "gain", "verdict"} and result.stats["model"]["noise"] >= B.NOISE_FLOOR
    out = capsys.readouterr().out
    assert "前向的输出和按 FP64 算的原模型比" in out and "换上 mine 的模型" in out
    wrong = torch_version(task, "wrong", eps=1e-2)  # ε 写错：七种形状的误差放得下（数都不小），换进模型就对不上了
    wrong.checks = lab.CheckReport((lab.CheckCase("编的", True),))
    gated = task.ab(wrong)
    assert gated.times is None and not gated.checks.all_passed and "没计时" in repr(gated)


def test_paired_stats_follow_the_noise_band():
    base = [1.0, 1.0, 1.0, 1.0, 1.0]
    times = {"model": base, "again": [1.002, 0.998, 1.0, 1.001, 0.999], "fast": [0.9] * 5, "slow": [1.1] * 5,
             "same": [0.999, 1.001, 1.0, 1.0, 1.0]}
    stats = B._paired_stats(times, ["fast", "slow", "same", "missing"])
    assert stats["model"]["noise"] == pytest.approx(0.0016)
    assert (stats["fast"]["verdict"], stats["slow"]["verdict"], stats["same"]["verdict"]) == ("faster", "slower", "same")
    assert "missing" not in stats
    flat = B._paired_stats({"model": base, "again": base, "x": base}, ["x"])
    assert flat["model"]["noise"] == B.NOISE_FLOOR and flat["x"]["verdict"] == "same"


# ---------------------------------------------------------------- 计数器（假的 rocprofv3）

def dispatches(names, calls, setup=()):
    """编的启动：先是 setup，再把 names 调用 calls 次；每次启动的计数器读数都是 1。"""
    sequence = list(setup) + list(names) * calls
    return [{"id": index, "name": name, "values": {"SQ_WAVES_sum": 1.0}} for index, name in enumerate(sequence, 1)]


def test_split_calls_finds_the_repeating_kernels():
    eager = ["pow", "mean", "add", "rsqrt", "mul_a", "mul_b"]
    groups = B._split_calls(dispatches(eager, 4, setup=["fill", "fill"]), 3)
    assert len(groups) == 3 and [item["name"] for item in groups[0]] == eager
    fused = B._split_calls(dispatches(["rms_norm_kernel"], 5, setup=["rms_norm_kernel", "fill"]), 3)
    assert [len(group) for group in fused] == [1, 1, 1]
    assert "分不出" in B._split_calls(dispatches(["a"], 2) + dispatches(["b"], 1), 3)
    assert B._split_calls([], 3) == "rocprofv3 没写出计数器的读数"


@pytest.fixture
def fake_rocprof(tmp_path, monkeypatch):
    """换掉 GPU 和 rocprofv3：按 input.json 里的实现写 counter_collection.csv。model 每次调用 6 个 kernel，别的 1 个；
    readings 是每个实现每次调用的读数（按 kernel 平分），fail 是读不出来的计数器组。calls 记下每次的命令。"""
    state = {"readings": {}, "fail": set(), "calls": []}
    monkeypatch.setattr(lab, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(lab, "_device", lambda: {"name": "编的卡", "gfx": "gfx1201", "cus": 64, "wave": 32})
    monkeypatch.setattr(profiling, "capabilities", lambda: {"available": True, "enabled": True,
                                                           "rocprofv3": "/sdk/bin/rocprofv3", "rocm_root": "/sdk"})
    monkeypatch.setattr(rocprof, "_perf_level", lambda: ("auto", "auto（card1）"))
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))

    def run(command, **kwargs):
        out = Path(command[command.index("--output-directory") + 1])
        request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        group = tuple(command[command.index("--pmc") + 1:command.index("--output-format")])
        state["calls"].append({"command": command, "request": request, "group": group})
        if group in state["fail"]:
            return type("Done", (), {"returncode": 1, "stdout": "", "stderr": "E fatal: counters cannot be collected together"})()
        out.mkdir(parents=True, exist_ok=True)
        kind = request["impl"]["kind"]
        names = ["pow", "mean", "add", "rsqrt", "mul", "mul2"] if kind == "model" else [f"{kind}_kernel"]
        key = "model" if kind == "model" else "torch" if kind == "torch" else request["impl"]["source"]
        with (out / "run_counter_collection.csv").open("w", newline="", encoding="utf-8") as sink:
            writer = csv.DictWriter(sink, ["Dispatch_Id", "Kernel_Name", "Counter_Name", "Counter_Value"])
            writer.writeheader()
            writer.writerow({"Dispatch_Id": 1, "Kernel_Name": "__amd_rocclr_copyBuffer", "Counter_Name": group[0],
                             "Counter_Value": 7})
            dispatch = 1
            for _ in range(request["calls"]):
                for name in names:
                    dispatch += 1
                    for counter in group:
                        value = state["readings"].get(key, {}).get(counter)
                        if value is not None:
                            writer.writerow({"Dispatch_Id": dispatch, "Kernel_Name": f"void {name}(float const*)",
                                             "Counter_Name": counter, "Counter_Value": value / len(names)})
        return type("Done", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(B.subprocess, "run", run)
    return state


def test_evidence_reads_each_implementation_in_its_own_process(fake_rocprof, capsys):
    task = make_task()
    mine = torch_version(task)
    least = 4 * (2 * 32 * 64 + 64)
    fake_rocprof["readings"] = {"model": {"SQ_WAVES_sum": 600.0, "FETCH_SIZE": 5 * least / 1024, "WRITE_SIZE": 4 * least / 1024},
                                "torch": {"SQ_WAVES_sum": 100.0, "FETCH_SIZE": 0.0, "WRITE_SIZE": 0.0},
                                mine.source: {"SQ_WAVES_sum": 100.0, "FETCH_SIZE": least / 2048, "WRITE_SIZE": least / 2048}}
    fake_rocprof["fail"].add(("SQ_WAVES_sum", "FETCH_SIZE", "WRITE_SIZE"))  # 三个一起读不出来：拆开一个一个地读
    result = task.evidence(mine)
    groups = [call["group"] for call in fake_rocprof["calls"]]
    assert groups[:4] == [("SQ_WAVES_sum", "FETCH_SIZE", "WRITE_SIZE"), ("SQ_WAVES_sum",), ("FETCH_SIZE",), ("WRITE_SIZE",)]
    first = fake_rocprof["calls"][0]["command"]
    assert first[:3] == ["/sdk/bin/rocprofv3", "--rocm-root", "/sdk"]
    assert first[first.index("--") + 3:] == ["hello_gpu.trialboss", "--counters", first[-1]]
    assert fake_rocprof["calls"][-1]["request"]["impl"] == {"kind": "version", "source": mine.source}
    model = result.data["impls"]["model"]
    assert model["kernels"] == 6 and model["values"]["SQ_WAVES_sum"] == pytest.approx(600.0)
    assert result.ratio("model") == pytest.approx(9.0) and result.ratio("mine") == pytest.approx(1.0)
    assert result.ratio("torch") is None  # 读到 0：没测到
    assert result.data["impls"]["mine"]["sha256"] == hashlib.sha256(mine.source.encode()).hexdigest()
    out = capsys.readouterr().out
    assert "模型里的写法每次调用启动 6 个 kernel" in out and "是最少的 9.00 倍" in out and "0：没测到" in out
    assert "auto（card1）" in out


def test_evidence_without_rocprofv3_does_not_stop_the_notebook(monkeypatch, capsys):
    monkeypatch.setattr(lab, "_require_gpu", lambda caller: None)
    monkeypatch.setattr(profiling, "capabilities", lambda: {"available": False, "enabled": True})
    result = make_task().evidence()
    assert result.problem and "rocprofv3" in result.problem and "照样能运行" in capsys.readouterr().out


def test_counter_problems_are_named_per_counter(fake_rocprof):
    task = make_task()
    fake_rocprof["readings"] = {"model": {"SQ_WAVES_sum": 6.0}, "torch": {"SQ_WAVES_sum": 1.0}}
    result = task.evidence(counters=("SQ_WAVES_sum", "WRITE_SIZE"))
    model = result.data["impls"]["model"]
    assert model["values"] == {"SQ_WAVES_sum": 6.0} and "没有这个计数器的读数" in model["problems"]["WRITE_SIZE"]
    assert "没读出来" in repr(result) and result.ratio("model") is None


# ---------------------------------------------------------------- 团队

def test_trial_boss_recordings_do_not_bind_a_start():
    for route in A._ROUTES:
        script = M.recorded(route, op="rms_norm", stage=B.STAGE)
        assert script.start is None and script.meta["illustrative"] is True and script.meta["stage"] == B.STAGE
        rounds = {call["round"] for call in script.calls}
        for number in rounds:
            plan = script.answer("plan", number)
            keys = [direction["key"] for direction in plan.get("directions", [])]
            assert keys == [call["key"] for call in script.calls if call["role"] == "implement" and call["round"] == number]
            assert all(script.seen("implement", number, key) == {"ok": True, "stage": "pair", "passed": 7, "total": 7}
                       for key in keys)
            assert script.seen("remember", number) == {}  # 不绑起点：录的时候不写各方向的结论
        assert script.answer("plan", max(rounds))["stop"] is True
    hip = {call["key"]: call["output"]["source"] for call in M.recorded("hip", op="rms_norm", stage=B.STAGE).calls
           if call["role"] == "implement"}
    assert hip["one-pass"] == A._HIP_RMS_ONE and "float4" in hip["vec4"]
    assert all(source.startswith("__global__ void rms_norm(const float* x, const float* w, const float* b, float* out,")
               for source in hip.values())
    with pytest.raises(ValueError, match="stage 只能是"):
        M.recorded("hip", op="rms_norm", stage="forge-boss")


@needs_triton
def test_joint_team_starts_from_your_version(artifacts, capsys):
    task = make_task()
    script = task.recorded()
    for call in script.calls:
        if call["role"] == "implement":
            assert task.tools.check(call["output"]["source"])["passed"] == 7, call["key"]
    mine = task.version(A._TRITON_RMS_ONE)
    task.check(mine)
    team = task.team(mine, pairs=5)
    assert team.start == mine.source
    team.run(script)  # 不绑起点：不会报「起点不一样」
    assert team.rounds == 2 and len(team.ledger) == 2 and team.stopped == "lead"
    joint = task.joint(team)
    assert (joint is mine) == (team.incumbent == mine.source)
    out = capsys.readouterr().out
    assert "不绑起点" in out and "工程师交的是录好的完整源码" in out
    with pytest.raises(ValueError, match="这个任务的团队"):
        make_task().joint(team)


# ---------------------------------------------------------------- 报告与复核（编的计时）

def observation(*, mine_ok=True, joint=True, joint_model_ok=True, joint_gain=0.3, forward_gain=0.04,
                wobble=(-0.004, 0.002, 0.0, -0.001, 0.003)):
    """工作进程交回的报告观察（数是编的）：模型的写法每轮 1 ms，again 在 wobble 里晃；前向每轮 100 ms。"""
    checked = {"ok": True, "stage": "check", "passed": 7, "total": 7, "max_abs_error": 1e-7}
    model_ok = {"ok": True, "passed": 3, "total": 3, "cases": [{"shape": f"形状 {i}", "passed": True} for i in range(3)]}
    model_bad = {"ok": False, "passed": 2, "total": 3, "cases": [{"shape": "形状 0", "passed": True},
                                                                 {"shape": "形状 1", "passed": True},
                                                                 {"shape": "2×77×64", "passed": False, "reason": "最大差 0.3"}]}
    versions = {"mine": checked if mine_ok else A._failure("check", "wrong_value", "1×1 上第 0 个元素开始不对", shape="1×1",
                                                          passed=0, total=7, index=0)}
    if joint:
        versions["joint"] = dict(checked)
    result = {"ok": True, "stage": "report", "timed": False, "versions": versions, "models": {},
              "device": {"name": "编的卡", "gfx": "gfx1201", "cus": 64}, "env": {"rocm": None, "torch": "x", "triton": "y"}}
    if not mine_ok:
        return result
    result["models"] = {"original": model_ok, "mine": model_ok} | ({"joint": model_ok if joint_model_ok else model_bad}
                                                                    if joint else {})
    n = len(wobble)
    times = {"model": [1.0] * n, "again": [round(1 - w, 6) for w in wobble], "torch": [0.3] * n,
             "mine": [round(0.32 - w / 10, 6) for w in wobble]}
    forward = {"model": [100.0] * n, "again": [round(100 * (1 - w), 6) for w in wobble],
               "mine": [round(100 * (1 - forward_gain / 2 - w / 2), 6) for w in wobble]}
    if joint and joint_model_ok:
        times["joint"] = [round(0.32 * (1 - joint_gain) - w / 10, 6) for w in wobble]
        forward["joint"] = [round(100 * (1 - forward_gain - w / 2), 6) for w in wobble]
    return result | {"timed": True,
                     "kernel": {"shape": "32×64", "pairs": n, "bytes": 4 * (2 * 32 * 64 + 64), "times": times, "copy_ms": 0.2},
                     "forward": {"shape": "2×16×64", "pairs": n, "times": forward}}


def scripted(tools, answers):
    """不开子进程：_spawn 依次交回 answers 里的观察，交回的列表记下每次的 request.json。"""
    requests = []

    def spawn(call):
        requests.append(json.loads((call / "request.json").read_text(encoding="utf-8")))
        return answers.pop(0)

    tools._spawn = spawn
    return requests


def stars_of(report):
    checks = report.checks
    return stars.evaluate(RULES, {"checks": {"passed": checks.passed, "total": checks.total}, "metrics": report.metrics()})


def test_report_verdicts_metrics_and_stars(artifacts, capsys):
    task = make_task()
    mine = torch_version(task)
    requests = scripted(task.tools, [observation()])
    report = task.report(mine, joint=A._TRITON_RMS_ONE)
    request = requests[0]
    assert request["tool"] == "trial_report" and request["joint"] == A._TRITON_RMS_ONE and request["pairs"] == 5
    assert request["config"] == SMALL and request["seed"] == 0 and request["source"] == mine.source
    data = json.loads(report.path.read_text(encoding="utf-8"))
    assert data["final"] == "joint" and data["versions"]["joint"]["origin"] == {"kind": "source"}
    assert data["kernel"]["model"]["noise"] == pytest.approx(0.0028)  # again 的「改进」p10 −0.28%、p90 +0.26%：取离 0 远的
    assert data["versions"]["joint"]["kernel"]["verdict"] == "faster"
    assert data["versions"]["joint"]["forward"]["verdict"] == "faster"
    metrics = report.metrics()
    assert set(metrics) == {"median_ms", "p10_ms", "p90_ms", "gbps", "copy_ms", "model_ms", "torch_ms", "mine_ms",
                            "forward_ms", "forward_noise", "swapped_ms", "forward_gain"}
    assert metrics["median_ms"] == pytest.approx(0.224, abs=1e-3) and metrics["model_ms"] == 1.0
    assert metrics["forward_gain"] == pytest.approx(0.04, abs=2e-3)
    assert (report.checks.passed, report.checks.total) == (16, 16)
    assert stars_of(report) == [True, metrics["copy_ms"] / metrics["median_ms"] >= 0.8, True]
    out = capsys.readouterr().out
    assert "比模型的写法快" in out and "比原模型快" in out and "换上联合版本的模型" in out


def test_report_gates_on_your_version_and_on_the_model_check(artifacts):
    task = make_task()
    mine = torch_version(task)
    scripted(task.tools, [observation(mine_ok=False, joint=False)])
    gated = task.report(mine)
    assert gated.metrics() == {} and (gated.checks.passed, gated.checks.total) == (0, 8)
    assert "七种形状没过" in gated.checks.cases[-1].reason and stars_of(gated) == [False, False, False]
    scripted(task.tools, [observation(joint_model_ok=False)])
    broken = task.report(mine, joint="另一份源码")
    metrics = broken.metrics()
    assert (broken.checks.passed, broken.checks.total) == (15, 16) and "median_ms" not in metrics
    assert "forward_gain" not in metrics and {"mine_ms", "forward_ms", "forward_noise"} <= set(metrics)
    assert stars_of(broken) == [False, False, False]  # 和样例「联合版本换进模型以后前向对不上」一样
    with pytest.raises(ValueError, match="没有源码"):
        task.report(forge.Version("x", B.OP, "triton", None, {}, print))


def test_report_takes_the_joint_version_from_the_team(artifacts, capsys):
    task = make_task()
    mine = torch_version(task)
    team = task.team(mine)
    team.incumbent = A._TRITON_RMS_ONE
    team.ledger.append({"round": 1, "key": "warps-8", "title": "num_warps 改成 8", "verdict": "confirmed", "gain": 0.1,
                        "noise": 0.01, "expected": 0.03, "ok": True, "accepted": True, "lesson": ""})
    requests = scripted(task.tools, [observation()])
    report = task.report(mine, joint=team, evidence=B.Evidence({"impls": {}}, None, "没有 rocprofv3"))
    origin = report.data["versions"]["joint"]["origin"]
    assert requests[0]["joint"] == A._TRITON_RMS_ONE and origin["kind"] == "team" and origin["ledger"][0]["key"] == "warps-8"
    assert origin["start_sha256"] == hashlib.sha256(mine.source.encode()).hexdigest() and "evidence" not in report.data
    assert "换上 1 次" in capsys.readouterr().out
    scripted(task.tools, [observation(joint=False)])
    alone = task.report(mine, joint=task.team(mine))  # 团队没换上：联合版本就是你的版本
    assert set(alone.data["versions"]) == {"mine"} and alone.data["final"] == "mine"
    with pytest.raises(ValueError, match="起点不是这一版"):
        task.report(torch_version(task, "other"), joint=team)


def test_verify_reruns_the_report_and_compares_conclusions(artifacts, monkeypatch, capsys):
    task = make_task()
    mine = torch_version(task)
    scripted(task.tools, [observation()])
    path = task.report(mine, joint=A._TRITON_RMS_ONE).path
    answers = [observation(joint_gain=0.2), observation(forward_gain=0.0)]
    built = []

    class Tools(A.Toolbox):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)
            scripted(self, answers)

    monkeypatch.setattr(A, "Toolbox", Tools)
    same = B.verify(path, device="cpu")
    assert same.ok and built[0].task == task.tools.task  # 倍数变了，结论没变
    flipped = B.verify(path, device="cpu")
    failed = [row["item"] for row in flipped.rows if not row["same"]]
    assert not flipped.ok and failed == ["你的版本的前向 A/B", "联合版本的前向 A/B"]
    data = json.loads(path.read_text(encoding="utf-8"))
    data["versions"]["joint"]["source"] += "\n# 改过"
    tampered = path.with_name("tampered.json")
    tampered.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    caught = B.verify(tampered, device="cpu")
    assert not caught.ok and caught.report is None and len(built) == 2
    assert "指纹对不上" in capsys.readouterr().out
    data["stage"] = "forge-boss"
    tampered.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="不是 version 1 的试炼场 Boss 报告"):
        B.verify(tampered, device="cpu")


# ---------------------------------------------------------------- 报告在子进程里真跑（Triton 解释器）

@needs_triton
def test_triton_report_runs_end_to_end(artifacts):
    task = make_task()
    mine = task.version(A._TRITON_RMS_ONE)
    assert task.check(mine).all_passed
    joint = M.recorded("triton", op="rms_norm", stage=B.STAGE).answer("implement", 1, "rows-2")["source"]
    report = task.report(mine, joint=joint)
    data = report.data
    assert data["device"]["name"] == "cpu" and (report.checks.passed, report.checks.total) == (16, 16)
    assert data["original"]["ok"] is True  # 原模型（FP32）自己和 FP64 也对得上：误差的门槛放得下
    assert set(data["kernel"]["times"]) == {"model", "again", "torch", "mine", "joint"}
    assert set(data["forward"]["times"]) == {"model", "again", "mine", "joint"} and data["forward"]["shape"] == "2×16×64"
    assert {"median_ms", "copy_ms", "model_ms", "forward_ms", "forward_noise", "swapped_ms"} <= set(report.metrics())
    wrong = task.version(A._BOSS_SOURCES["rms_norm"]["triton"]["candidates"][0][1])  # 乘 1/4096：列数写死
    gated = task.report(wrong)
    assert gated.metrics() == {} and gated.data["versions"]["mine"]["check"]["shape"] == "1×1"
    assert B.verify(gated.path, device="cpu").ok  # 同一个错，重跑还是这个错


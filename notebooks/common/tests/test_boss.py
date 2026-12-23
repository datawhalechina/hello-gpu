"""铸造城 Boss（hello_gpu.boss，和 agentlab 工具箱的三个算子）在没有 GPU 的机器上能验证的部分。

Triton 路线用解释器（TRITON_INTERPRET=1）在子进程里把校验、报告、复核真跑一遍；HIP 路线只核对编译器的报错和
源码的约定。CPU 上的耗时没有意义：报告里比 torch 快不快的结论，用照请求交回的计时核对（数是编的）。真卡上的结果
在实验档案馆的参考记录里（docs/lab/data/forge-boss/）。
"""

import hashlib
import importlib.util
import json
import pathlib

import pytest
import torch

from hello_gpu import agentlab as A
from hello_gpu import boss, lab, stars

needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                  reason="没装 Triton：Triton 路线用它的解释器在 CPU 上跑")
ROW_OPS = ("softmax", "rms_norm")


def small(op):
    """缩小的任务：计时的数据 64×4096，预热 1 次、计时 3 次。"""
    return {"timing": [[64, 4096]] + ([[4096]] if op != "softmax" else []), "warmup": 1, "repeat": 3}


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))
    return tmp_path


def make_task(op="softmax", route="triton"):
    return boss.task(op, route, device="cpu", data=small(op), pairs=5)


# ---------------------------------------------------------------- 任务和源码的约定

def test_each_op_is_a_task_with_seven_shapes():
    for op in boss.OPS:
        task = A.op_task(op)
        assert task["name"] == op and len(task["shapes"]) == 7 and task["timing"][0] == [16384, 4096]
        assert all(len(case) == len(A._OPS[op]["inputs"]) for case in task["shapes"])
    with pytest.raises(ValueError, match=r"每项写成 \[x 的形状\]"):
        A.op_task("softmax", shapes=[[[3, 1000], [1000]]])
    with pytest.raises(ValueError, match="w 一维"):
        A.op_task("rms_norm", shapes=[[[3, 1000], [999]]])
    with pytest.raises(ValueError, match="不认识的算子"):
        A.op_task("layer_norm")
    with pytest.raises(ValueError, match="工具箱的算子是 softmax"):
        A.Toolbox("hip", op="softmax", task=A.op_task("rms_norm"))


@pytest.mark.parametrize("route", A._ROUTES)
def test_toolbox_contract_start_and_prompt_follow_the_op(route):
    for op in ROW_OPS:
        tools = A.Toolbox(route, op=op)
        assert tools.start == A._BOSS_SOURCES[op][route]["start"] and tools.faults == {}
        assert op in tools.contract and A._OPS[op]["reference"] in repr(tools)
        loop = A.Loop(tools)
        assert loop.start == tools.start and A._OPS[op]["goal"] in A._loop_prompt(loop)
    # 2-12、2-13 的任务没变：起点、三份毛病、交给大模型的说明都和录好的轨迹一致
    tools = A.Toolbox(route)
    assert tools.op == "bias_gelu" and set(tools.faults) == {"编译不过", "没有边界检查", "偏置没取模"}
    assert json.loads(A._trajectory_path(route).read_text(encoding="utf-8"))["goal"] == A._agent_prompt(tools)
    loop_goal = json.loads(A._trajectory_path(route, A.RELIABLE_LOOP_STAGE).read_text(encoding="utf-8"))["goal"]
    assert loop_goal == A._loop_prompt(A.Loop(tools))


def test_hip_signature_problem_names_the_entry_and_its_parameters():
    text = ("/opt/HIP-CPU/include/hip/hip_api.h:431:28: error: ‘softmax’ was not declared in this scope\n"
            "hello_gpu_generated_wrapper:2:5: note: in expansion of macro ‘hipLaunchKernelGGL’\n")
    seen = A._hip_compile_failure(text, A._HIP_SOFTMAX_START, "softmax")
    assert seen["reason"] == "signature" and "kernel 要叫 softmax" in seen["message"]
    assert A._OPS["softmax"]["signature"] in seen["message"]


# ---------------------------------------------------------------- 录好的候选

@pytest.mark.parametrize("op", ROW_OPS)
@pytest.mark.parametrize("route", A._ROUTES)
def test_boss_trajectories_match_the_sources(op, route):
    plan = A.recorded(route, op=op)
    data = A.load_trajectory(A._trajectory_path(route, A.BOSS_STAGE, op), A.BOSS_STAGE)
    spec = A._BOSS_SOURCES[op][route]
    assert data["task"] == op and data["illustrative"] is True and data["model"] is None
    assert plan.start == spec["start"] and data["goal"] == A._loop_prompt(A.Loop(A.Toolbox(route, op=op)))
    assert [(item["note"], item["source"]) for item in plan.candidates] == list(spec["candidates"])
    first, *rest = [item["observation"] for item in plan.candidates]
    assert (first["ok"], first["stage"], first["shape"], first["passed"]) == (False, "check", "1×1", 0)
    assert all(seen == {"ok": True, "stage": "pair", "passed": 7, "total": 7} for seen in rest)
    assert len({spec["start"], *(source for _, source in spec["candidates"])}) == len(spec["candidates"]) + 1


def test_recorded_candidates_belong_to_one_task(artifacts):
    with pytest.raises(ValueError, match="任务是 softmax"):
        A.recorded("hip", A._trajectory_path("hip", A.BOSS_STAGE, "softmax"), op="rms_norm")
    assert A.recorded("triton", op="bias_gelu").start == A._LOOP_SOURCES["triton"]["start"]  # 2-13 的那一份
    loop = A.Loop(A.Toolbox("triton", op="rms_norm", device="cpu"), start=A._BOSS_SOURCES["softmax"]["triton"]["start"])
    with pytest.raises(ValueError, match="闭环的任务是 rms_norm"):
        loop.step(A.recorded("triton", op="softmax"))


@needs_triton
@pytest.mark.parametrize("op", ROW_OPS)
def test_triton_candidates_check_as_recorded(op, artifacts):
    tools = A.Toolbox("triton", op=op, device="cpu", task=small(op))
    assert tools.check(tools.start)["ok"] is True
    for item in A.recorded("triton", op=op).candidates:
        seen = tools.check(item["source"])
        recorded = item["observation"]
        if recorded["ok"]:
            assert (seen["ok"], seen["passed"]) == (True, 7), item["note"]
        else:
            assert {key: seen.get(key) for key in A._LOOP_STRUCTURAL if key in recorded} == {
                key: recorded[key] for key in A._LOOP_STRUCTURAL if key in recorded}


# ---------------------------------------------------------------- 任务卡、一版实现、校验与比较

def test_task_card_shows_the_contract_the_start_and_the_stars():
    card = repr(boss.task("rms_norm", "hip"))
    assert "F.rms_norm(x, (cols,), w, eps=1e-5)" in card and A._OPS["rms_norm"]["contract"]["hip"] in card
    assert "7 种形状" in card and "读两遍的那一版" in card and "★3" in card
    assert "537 MB" in repr(boss.task("softmax", "triton"))  # 16384×4096：读一遍、写一遍
    with pytest.raises(ValueError, match="OP 只能是"):
        boss.task("gelu", "hip")
    with pytest.raises(ValueError, match="ROUTE"):
        boss.task("softmax", "cuda")


def test_version_keeps_the_source_and_the_launch_config(tmp_path, monkeypatch):
    class Kernel:  # 像 %%hip 编出来的 HIPKernel：源码、写法、入口
        source, preset, build_config = A._HIP_RMS_ONE, "norm_f32", {"entry": "rms_norm"}

        def __call__(self, x, w, *, out, block=256):
            return out

    task = boss.task("rms_norm", "hip", device="cpu")
    mine = task.version(Kernel(), block=512)
    assert mine.source == A._HIP_RMS_ONE and mine.options == {"block": 512} and mine.sha256 == hashlib.sha256(
        A._HIP_RMS_ONE.encode()).hexdigest()
    wrong = Kernel()
    wrong.preset = "rows_f32"
    with pytest.raises(ValueError, match="--preset norm_f32 --entry rms_norm"):
        task.version(wrong)
    with pytest.raises(ValueError, match="只有 block"):
        task.version(Kernel(), num_warps=8)
    with pytest.raises(TypeError, match="%%hip"):
        task.version(lambda x, w, out: out)

    cell = tmp_path / "cell.py"  # Triton：定义启动函数的那个单元，整段都是源码
    cell.write_text("def softmax_kernel():\n    pass\n\ndef softmax(x, out=None, num_warps=4):\n    return out\n",
                    encoding="utf-8")
    spec = importlib.util.spec_from_file_location("cell", cell)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    version = boss.task("softmax", "triton", device="cpu").version(module.softmax, num_warps=8)
    assert version.source.startswith("import torch\nimport triton\n") and "def softmax_kernel" in version.source
    assert version.options == {"num_warps": 8}
    with pytest.raises(TypeError, match="名字就叫 softmax"):
        boss.task("softmax", "triton", device="cpu").version(module.softmax_kernel)


@pytest.mark.parametrize("op, passed", [("bias_gelu", 0), ("softmax", 0), ("rms_norm", 1)])
def test_the_same_checks_catch_each_common_mistake(op, passed, capsys):
    report = make_task(op).check(make_task(op).trap)
    assert (report.passed, report.total) == (passed, 7)
    if op == "rms_norm":  # 列数写死成 4096：只有 64×4096 那一种对
        assert [case.passed for case in report.cases].index(True) == 5
    assert make_task(op).trap.note in capsys.readouterr().out


def test_compare_times_a_version_only_after_it_passed(monkeypatch):
    seen = []
    monkeypatch.setattr(lab, "compare", lambda lines, **kwargs: seen.append((sorted(lines), kwargs)) or "table")
    task = make_task("softmax")
    right = boss.Version("mine", "softmax", "triton", "源码", {}, lambda x, *, out: out.copy_(torch.softmax(x, dim=-1)))
    assert task.compare(right) == "table" and seen[-1][0] == ["copy", "torch"]  # 还没校验：不计时
    assert task.check(right).all_passed
    task.compare(right)
    assert seen[-1] == (["copy", "mine", "torch"], {"bytes_moved": 8 * 64 * 4096})
    assert right.checks.passed == 7
    with pytest.raises(ValueError, match="任务是 softmax"):
        task.check(boss.Version("mine", "rms_norm", "triton", "源码", {}, lambda x, w, *, out: out))


# ---------------------------------------------------------------- 报告与复核（编的计时）

def report_observation(*, mine_gain=0.2, agent_gain=0.004, wobble=(-0.006, 0.004, 0.0, -0.002, 0.005), mine_ok=True):
    """工作进程交回的报告观察（数是编的）：torch 每轮 1 ms；again 是 torch 自己再跑一次，「改进」在 wobble 里晃。"""
    torch_times = [1.0] * len(wobble)
    versions = {"mine": {"ok": True, "stage": "check", "passed": 7, "total": 7, "max_abs_error": 1e-7} if mine_ok else
                A._failure("check", "not_finite", "1×1 上第 0 个元素开始不对", shape="1×1", passed=0, total=7, index=0),
                "agent": {"ok": True, "stage": "check", "passed": 7, "total": 7, "max_abs_error": 1e-7}}
    result = {"ok": True, "stage": "report", "timed": mine_ok, "versions": versions,
              "device": {"name": "编的卡", "gfx": "gfx1201", "cus": 64}, "env": {"rocm": None, "torch": "x", "triton": "y"}}
    if mine_ok:
        result |= {"shape": "64×4096", "pairs": len(wobble), "bytes": 8 * 64 * 4096, "copy_ms": 0.5,
                   "times": {"torch": torch_times, "again": [round(1 - w, 6) for w in wobble],
                             "mine": [round(1 - mine_gain - w / 2, 6) for w in wobble],
                             "agent": [round(1 - agent_gain - w / 2, 6) for w in wobble]}}
    return result


def scripted(tools, answers):
    """不开子进程：_spawn 依次交回 answers 里的观察，交回的列表记下每次的 request.json。"""
    requests = []

    def spawn(call):
        requests.append(json.loads((call / "request.json").read_text(encoding="utf-8")))
        return answers.pop(0)

    tools._spawn = spawn
    return requests


def stars_of(report):
    outline = json.loads((pathlib.Path(__file__).resolve().parents[3] / "docs/course/outline.json").read_text("utf-8"))
    rules = next(stage for stage in outline["stages"] if stage["id"] == "forge-boss")["lab"]["stars"]
    checks = report.checks
    return stars.evaluate(rules, {"checks": {"passed": checks.passed, "total": checks.total}, "metrics": report.metrics()})


def test_report_verdicts_metrics_and_stars(artifacts, capsys):
    task = make_task("softmax")
    mine = boss.Version("mine", "softmax", "triton", A._TRITON_SOFTMAX_ONE, {"num_warps": 8}, print)
    requests = scripted(task.tools, [report_observation(mine_gain=0.20123)])
    report = task.report(mine, agent=A._TRITON_SOFTMAX_ONLINE)
    assert requests[0]["tool"] == "report" and requests[0]["options"] == {"num_warps": 8}
    assert requests[0]["agent"] == A._TRITON_SOFTMAX_ONLINE and requests[0]["pairs"] == 5
    data = json.loads(report.path.read_text(encoding="utf-8"))
    assert data["versions"]["mine"]["sha256"] == mine.sha256 and data["task"]["name"] == "softmax"
    assert data["torch"]["noise"] == pytest.approx(0.0046)  # 自己和自己比的「改进」p10 −0.44%、p90 +0.46%：取离 0 远的
    assert (data["versions"]["mine"]["verdict"], data["versions"]["agent"]["verdict"]) == ("faster", "same")
    metrics = report.metrics()
    assert set(metrics) == {"median_ms", "p10_ms", "p90_ms", "gbps", "torch_ms", "noise", "agent_ms", "copy_ms", "gain",
                            "agent_gain"}
    assert metrics["gain"] / metrics["noise"] >= 1 > metrics["agent_gain"] / metrics["noise"]
    # 交成绩的耗时按每一轮的毫秒数现算：实验档案馆拿凭证里的 median_ms 和原始样本的中位数对，只留 4 位有效数字就对不上
    assert metrics["median_ms"] == pytest.approx(0.79877, rel=1e-12)
    assert data["versions"]["mine"]["median_ms"] == 0.7988 and metrics["torch_ms"] == 1.0
    assert metrics["p10_ms"] == pytest.approx(0.79647, rel=1e-12)
    assert (report.checks.passed, report.checks.total) == (14, 14)
    assert stars_of(report) == [True, True, False]  # Agent 那一版快得太少：在噪声带里
    out = capsys.readouterr().out
    assert "比 torch 快" in out and "在噪声带里" in out and "噪声带 ±0.46%" in out


def test_report_times_nothing_when_your_version_is_wrong(artifacts):
    task = make_task("softmax")
    mine = boss.Version("mine", "softmax", "triton", A._TRITON_SOFTMAX_UNSAFE, {}, print)
    scripted(task.tools, [report_observation(mine_ok=False)])
    report = task.report(mine, agent=A._TRITON_SOFTMAX_ONE)
    assert report.metrics() == {} and (report.checks.passed, report.checks.total) == (7, 14)
    assert [case.passed for case in report.checks.cases[:7]] == [False] * 7
    assert stars_of(report) == [False, False, False]  # Agent 那一版再快，也拿不到 ★3：报告没计时
    with pytest.raises(ValueError, match="没有源码"):
        task.report(task.trap)


def test_report_takes_the_agent_version_from_the_loop(artifacts):
    task = make_task("softmax")
    loop = task.loop(pairs=5)
    loop.incumbent = A._TRITON_SOFTMAX_ONE
    loop.ledger.append({"candidate": 1, "note": "只读一遍", "thought": "", "source": A._TRITON_SOFTMAX_ONE,
                        "observation": {"ok": True, "accepted": True, "gain": 0.3, "noise": 0.01}})
    requests = scripted(task.tools, [report_observation()])
    report = task.report(boss.Version("mine", "softmax", "triton", A._TRITON_SOFTMAX_ONE, {}, print), agent=loop)
    origin = report.data["versions"]["agent"]["origin"]
    assert requests[0]["agent"] == A._TRITON_SOFTMAX_ONE and origin["kind"] == "loop" and origin["accepted"] == 1
    assert origin["start_sha256"] == hashlib.sha256(A._TRITON_SOFTMAX_START.encode()).hexdigest()
    with pytest.raises(ValueError, match="不是同一个任务"):
        task.report(boss.Version("mine", "softmax", "triton", "源码", {}, print), agent=make_task("rms_norm").loop())


def test_verify_reruns_the_report_and_compares_conclusions(artifacts, monkeypatch, capsys):
    task = make_task("softmax")
    mine = boss.Version("mine", "softmax", "triton", A._TRITON_SOFTMAX_ONE, {}, print)
    scripted(task.tools, [report_observation()])
    path = task.report(mine, agent=A._TRITON_SOFTMAX_ONLINE).path
    answers = [report_observation(mine_gain=0.15), report_observation(agent_gain=0.05)]
    built = []

    class Tools(A.Toolbox):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)
            scripted(self, answers)

    monkeypatch.setattr(A, "Toolbox", Tools)
    same = boss.verify(path, device="cpu")
    assert same.ok and built[0].task == task.tools.task  # 倍数变了，结论没变
    flipped = boss.verify(path, device="cpu")
    assert not flipped.ok and [row["item"] for row in flipped.rows if not row["same"]] == ["Agent 的版本比 torch"]
    data = json.loads(path.read_text(encoding="utf-8"))
    data["versions"]["mine"]["source"] = data["versions"]["mine"]["source"].replace("num_warps=4", "num_warps=2")
    tampered = path.with_name("tampered.json")
    tampered.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    caught = boss.verify(tampered, device="cpu")
    assert not caught.ok and caught.report is None and len(built) == 2  # 指纹对不上：不重跑
    assert "指纹对不上" in capsys.readouterr().out
    data["version"] = 2
    tampered.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="不是 version 1"):
        boss.verify(tampered, device="cpu")


# ---------------------------------------------------------------- 报告在子进程里真跑（Triton 解释器）

@needs_triton
def test_triton_report_and_verify_run_end_to_end(artifacts):
    task = make_task("rms_norm")
    mine = task.version(A._TRITON_RMS_ONE, num_warps=4)
    assert task.check(mine).all_passed
    report = task.report(mine, agent=A._TRITON_RMS_START)
    assert report.data["device"]["name"] == "cpu" and (report.checks.passed, report.checks.total) == (14, 14)
    assert {"median_ms", "torch_ms", "agent_ms", "copy_ms", "noise"} <= set(report.metrics())
    assert len(report.data["times"]["mine"]) == 5 and set(report.data["times"]) == {"torch", "again", "mine", "agent"}
    wrong = task.version(A._BOSS_SOURCES["rms_norm"]["triton"]["candidates"][0][1])
    gated = task.report(wrong)
    assert gated.metrics() == {} and gated.data["versions"]["mine"]["check"]["shape"] == "1×1"
    assert boss.verify(gated.path, device="cpu").ok  # 同一个错，重跑还是这个错

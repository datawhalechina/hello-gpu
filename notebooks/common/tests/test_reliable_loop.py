"""2-13 可靠的优化闭环（hello_gpu.agentlab 的 Loop、裁决、录好的候选、在线 Agent）在没有 GPU 的机器上能验证的部分。

收不收、停不停的规则，用照请求交回的配对计时核对（数是编的，只看规则）；Triton 路线另用解释器
（TRITON_INTERPRET=1）在子进程里把闭环真跑一遍。CPU 上的耗时没有意义，真卡上收不收、停在哪儿留给 R-04。
"""

import importlib.util
import json
import statistics

import pytest

from hello_gpu import agentlab as A
from hello_gpu import stars

needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                  reason="没装 Triton：Triton 路线用它的解释器在 CPU 上跑")
SMALL = A.op_task("bias_gelu", timing=[[64, 4096], [4096]], warmup=1, repeat=3)
KEY = "sk-test-0123456789abcdef"
#: 编的配对计时里，当前版本自己和自己比的「改进」：噪声带是 ±0.8%。
WOBBLE = (-0.01, 0.005, 0.0, -0.005, 0.01)
CANDIDATES = {route: [source for _, source in spec["candidates"]] for route, spec in A._LOOP_SOURCES.items()}
WRONG_AT_3X1000 = A._failure("check", "wrong_value", "3×1000 上第 8 个元素（第 0 行第 8 列）开始不对", shape="3×1000",
                             passed=1, total=7, index=8)


@pytest.fixture
def make_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))

    def make(route="triton"):
        return A.Toolbox(route, device="cpu", task=SMALL)

    return make


def paired(gain, *, base=2.0, copy_ms=0.5):
    """一次配对计时的结果（数是编的）：候选每一对快 gain 左右；当前版本自己和自己比时，「改进」在 WOBBLE 里晃。"""
    return {"ok": True, "stage": "pair", "passed": 7, "total": 7, "shape": "64×4096", "pairs": len(WOBBLE),
            "same": [[base, round(base * (1 - wobble), 6)] for wobble in WOBBLE],
            "times": [[base, round(base * (1 - gain - wobble / 2), 6)] for wobble in WOBBLE],
            "copy_ms": copy_ms, "bytes": 4 * (2 * 64 * 4096 + 4096)}


def scripted(tools, answers):
    """不开子进程：_spawn 按这次的源码交回 answers 里排好的结果；交回的列表记下每次的 request.json。"""
    requests = []

    def spawn(call):
        request = json.loads((call / "request.json").read_text(encoding="utf-8"))
        requests.append(request)
        return dict(answers[request["source"]])

    tools._spawn = spawn
    return requests


def tool_call(ident, name, arguments):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


# ---------------------------------------------------------------- 裁决函数（挑战 ★1）

def todo_decide(e):  # Notebook 里 TODO 原样的样子
    gains = ...
    middle = statistics.median(gains)
    return ...


def flipped(e):  # 改进的符号弄反了：候选更慢反而收
    return statistics.median([(new - old) / old for old, new in e["pairs"]]) > e["noise"]


def above_zero(e):  # 忘了噪声带：中位数大于 0 就收
    return statistics.median([(old - new) / old for old, new in e["pairs"]]) > 0


def over_candidate(e):  # 改进除以候选的耗时
    return statistics.median([(old - new) / new for old, new in e["pairs"]]) > e["noise"]


def mean_gain(e):  # 用平均数：一次很慢的样本就能把它拉过门槛
    gains = [(old - new) / old for old, new in e["pairs"]]
    return sum(gains) / len(gains) > e["noise"]


@pytest.mark.parametrize("fn, passed", [(A.decide, 7), (todo_decide, 0), (flipped, 4), (above_zero, 3),
                                        (over_candidate, 6), (mean_gain, 6)])
def test_check_decide_counts_what_the_reader_got_right(fn, passed, capsys):
    report = A.check_decide(fn)
    assert (report.passed, report.total) == (passed, 7)
    assert f"通过 {passed}/7" in capsys.readouterr().out


# ---------------------------------------------------------------- 收不收（编的配对计时）

def test_loop_keeps_the_incumbent_until_a_candidate_clears_the_noise(make_tools, capsys):
    tools = make_tools()
    start = A._LOOP_SOURCES["triton"]["start"]
    wrong, hint, fast, small = CANDIDATES["triton"]
    requests = scripted(tools, {wrong: WRONG_AT_3X1000, hint: paired(0.003), fast: paired(0.4), small: paired(0.002)})
    loop = A.Loop(tools, pairs=5)
    seen = []
    loop.use(lambda e: seen.append(e) or A.decide(e))
    first = loop.judge(wrong, note="位与")
    assert (first["ok"], first["accepted"], first["reason"], first["shape"]) == (False, False, "wrong_value", "3×1000")
    assert seen == []  # 没过校验：不计时，也不交给裁决函数
    second = loop.judge(hint, note="提示")
    assert second["accepted"] is False and loop.incumbent == start
    assert second["gain"] == pytest.approx(0.003, abs=1e-4) and second["noise"] == pytest.approx(0.008, abs=1e-4)
    assert "改进没超出噪声带" in second["message"]
    third = loop.judge(fast, note="float")
    assert third["accepted"] is True and third["wins"] == 5 and loop.incumbent == fast
    fourth = loop.judge(small, note="少一次乘法")
    assert fourth["accepted"] is False and loop.stopped is None and fourth["left"] == 2
    assert [request["incumbent"] for request in requests] == [start, start, start, fast]
    assert [request["check_incumbent"] for request in requests] == [True, True, False, False]  # 起点过了一次校验就够
    assert len(seen) == 3 and seen[0] == {"pairs": paired(0.003)["times"], "noise": pytest.approx(0.008, abs=1e-4)}
    assert list(loop.table()["裁决"]) == ["不收", "不收", "收下", "不收"]


def test_loop_stops_at_the_roof_after_misses_or_when_the_budget_is_spent(make_tools):
    sources = [f"# 第 {number} 版\n{A._TRITON_DONE}" for number in range(3)]
    tools = make_tools()
    scripted(tools, {sources[0]: paired(0.4, copy_ms=1.0)})
    roof = A.Loop(tools, pairs=5)
    seen = roof.judge(sources[0])
    assert seen["accepted"] and seen["vs_copy"] >= 0.8 and roof.stopped == seen["stop"] == "roof"
    assert roof.judge(sources[1])["reason"] == "stopped" and len(roof.ledger) == 1
    tools = make_tools()
    scripted(tools, {source: paired(0.001) for source in sources})
    patience = A.Loop(tools, pairs=5, patience=2)
    patience.judge(sources[0])
    assert patience.judge(sources[1])["stop"] == "patience" and patience.incumbent == patience.start
    tools = make_tools()
    scripted(tools, {source: paired(0.4) for source in sources})
    budget = A.Loop(tools, pairs=5, budget=2)
    budget.judge(sources[0])
    assert budget.judge(sources[1])["stop"] == "budget" and budget.incumbent == sources[1]


def test_loop_refuses_repeats_and_survives_a_broken_decide(make_tools):
    tools = make_tools()
    fast, small = CANDIDATES["triton"][2:]
    requests = scripted(tools, {fast: paired(0.4), small: paired(0.4)})
    loop = A.Loop(tools, pairs=5)
    assert loop.judge(loop.start)["reason"] == "duplicate" and loop.judge("  ")["reason"] == "bad_arguments"
    loop.use(lambda e: 1 / 0)
    crashed = loop.judge(fast)
    assert crashed["accepted"] is False and "ZeroDivisionError" in crashed["message"]
    assert loop.judge(fast)["reason"] == "duplicate" and len(requests) == 1  # 裁决过的源码不重复测
    loop.use(lambda e: "收")
    assert "True 或 False" in loop.judge(small)["message"] and loop.incumbent == loop.start


@pytest.mark.parametrize("reason", ["environment", "incumbent"])
def test_problems_that_are_not_the_candidates_fault_stop_the_loop(make_tools, reason):
    tools = make_tools()
    fast = CANDIDATES["triton"][2]
    scripted(tools, {fast: A._failure("check", reason, "看不到 GPU")})
    loop = A.Loop(tools, pairs=5)
    seen = loop.judge(fast)
    assert loop.stopped == seen["stop"] == "broken" and loop.ledger == [] and "看不到 GPU" in repr(loop)


def test_finish_remeasures_against_the_start_and_feeds_the_star_rules(make_tools, capsys):
    tools = make_tools()
    fast = CANDIDATES["triton"][2]
    requests = scripted(tools, {fast: paired(0.4)})
    loop = A.Loop(tools, pairs=5)
    with pytest.raises(RuntimeError, match="finish"):
        loop.metrics()
    loop.judge(fast)
    final = loop.finish()
    assert (requests[-1]["incumbent"], requests[-1]["source"], requests[-1]["check_incumbent"]) == (loop.start, fast, True)
    assert final["speedup"] == pytest.approx(1 / 0.6, rel=0.01) and final["claimed"] == pytest.approx(1 / 0.6, rel=0.01)
    metrics = loop.metrics()
    assert set(metrics) == {"start_ms", "median_ms", "p10_ms", "p90_ms", "gbps", "copy_ms"}
    outline = json.loads((A._trajectory_path("hip").parents[2] / "outline.json").read_text(encoding="utf-8"))
    rules = next(stage for stage in outline["stages"] if stage["id"] == A.RELIABLE_LOOP_STAGE)["lab"]["stars"]
    # 交上去的数覆盖规则用到的每一项：起点快了 1.67 倍，拷贝 0.5 ms ÷ 最终 1.2 ms 还不到 0.8
    assert stars.evaluate(rules, {"checks": {"passed": 7, "total": 7}, "metrics": metrics}) == [True, True, False]


# ---------------------------------------------------------------- 录好的候选与回放

@pytest.mark.parametrize("route", A._ROUTES)
def test_recorded_candidates_start_where_the_loop_starts(route):
    plan = A.recorded(route)
    assert plan.start == A.Loop(A.Toolbox(route)).start
    assert [(item["note"], item["source"]) for item in plan.candidates] == list(A._LOOP_SOURCES[route]["candidates"])
    assert plan.meta["illustrative"] is True
    assert all("accepted" not in item["observation"] for item in plan.candidates)  # 收不收看读者的卡，示意轨迹不录


def test_bad_plans_are_rejected(tmp_path, make_tools):
    data = json.loads(A._trajectory_path("hip", A.RELIABLE_LOOP_STAGE).read_text(encoding="utf-8"))
    path = tmp_path / "plan.json"
    del data["steps"][0]["note"]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="note"):
        A.recorded("hip", path)
    with pytest.raises(ValueError, match="stage"):
        A.recorded("hip", A._trajectory_path("hip"))  # 2-12 的轨迹不是交候选的
    with pytest.raises(ValueError, match="HIP"):
        A.recorded("triton", A._trajectory_path("hip", A.RELIABLE_LOOP_STAGE))
    with pytest.raises(ValueError, match="起点"):
        A.Loop(make_tools("hip"), start=A._HIP_DONE).step(A.recorded("hip"))


def test_run_replays_until_the_loop_stops_and_flags_what_differs(make_tools, capsys):
    tools = make_tools("hip")
    plan = A.recorded("hip")
    wrong, hint, fast, _ = CANDIDATES["hip"]
    scripted(tools, {wrong: WRONG_AT_3X1000, hint: A._failure("compile", "compile_error", "第 2 行编译出错", line=2),
                     fast: paired(0.5, copy_ms=0.9)})
    loop = A.Loop(tools, pairs=5)
    first = loop.step(plan)
    assert first["index"] == 8 and plan.position == 1
    loop.run(plan)
    out = capsys.readouterr().out
    assert "录制时不一样：ok 是 true，stage 是 \"pair\"" in out  # 第 2 个候选录制时过了校验
    assert loop.stopped == "roof" and plan.remaining == 1 and "录好的候选还有 1 个没交" in out
    assert loop.step(plan) is None and plan.remaining == 1


# ---------------------------------------------------------------- 子进程里真跑（Triton 解释器）

@needs_triton
def test_triton_loop_runs_in_worker_processes(make_tools):
    tools = make_tools()
    plan = A.recorded("triton")
    wrong = plan.candidates[0]["source"]
    assert tools.only([64, 4096]).check(wrong)["ok"] is True  # 只测 cols 是 2 的幂的那一种形状：看不出毛病
    loop = A.Loop(tools, pairs=5)
    noise = loop.noise()
    assert noise["ok"] is True and noise["pairs"] == 5 and noise["noise"] >= 0
    first = loop.step(plan)
    assert (first["ok"], first["stage"], first["reason"], first["shape"], first["index"]) == (
        False, "check", "wrong_value", "3×1000", 8)
    second = loop.step(plan)
    assert (second["ok"], second["stage"], second["passed"], second["pairs"]) == (True, "pair", 7, 5)
    assert loop.finish()["ok"] is True and all(value > 0 for value in loop.metrics().values())
    broken = A.Loop(tools, pairs=5, start=wrong)  # 起点自己就不对：第一次裁决先查出来，不怪候选
    seen = broken.judge(A._TRITON_DONE)
    assert (seen["reason"], seen["cause"], broken.stopped) == ("incumbent", "wrong_value", "broken")


# ---------------------------------------------------------------- 在线 Agent（假的 OpenAI 兼容接口）

def test_online_agent_proposes_to_the_loop_and_stops_with_it(make_tools, fake_llm, tmp_path):
    url, replies, seen = fake_llm
    tools = make_tools()
    fast = CANDIDATES["triton"][2]
    scripted(tools, {fast: paired(0.5, copy_ms=0.9)})
    replies.append((200, {"choices": [{"message": {"content": "GELU 改回按 float32 算。", "tool_calls": [
        tool_call("p1", "propose", json.dumps({"source": fast, "shape": [8]})),
        tool_call("p2", "propose", json.dumps({"source": fast, "note": "按 float32 算"})),
        tool_call("p3", "analyze", json.dumps({"source": fast}))]}}]}))
    loop = A.Loop(tools, pairs=5)
    run = A.run_loop(loop, base_url=url, model="fixture-model", api_key=KEY, show=False)
    assert len(seen) == 1 and run.meta["stopped"] == "loop" and loop.stopped == "roof"  # 闭环停了，不再请求大模型
    assert run.final == fast and [step["observation"].get("reason") for step in run.steps] == [
        "bad_arguments", None, "unknown_tool"]
    assert run.steps[1]["note"] == "按 float32 算" and run.steps[1]["observation"]["accepted"] is True
    assert [schema["function"]["name"] for schema in seen[0]["body"]["tools"]] == ["compile", "check", "bench", "propose"]
    assert seen[0]["auth"] == f"Bearer {KEY}" and KEY not in json.dumps(seen[0]["body"])
    path = run.save(tmp_path / "loop.json")
    assert KEY not in path.read_text(encoding="utf-8")
    again = A.recorded("triton", path)
    assert [item["note"] for item in again.candidates] == ["按 float32 算"] and again.meta["illustrative"] is False
    assert again.start == A.Loop(tools).start

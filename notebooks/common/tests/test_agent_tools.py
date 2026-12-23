"""2-12 Agent 的工具箱（hello_gpu.agentlab 的 Toolbox、分析、回放、在线 Agent）在没有 GPU 的机器上能验证的部分。

工具箱在子进程里运行候选。这里用 Triton 的解释器（TRITON_INTERPRET=1）在 CPU 上真跑 Triton 路线；HIP 路线换上假的
编译器，只核对编译器的报错怎样变成观察（报错是照 clang、g++ 的格式写的样例）。CPU 上的耗时没有意义，真卡上的
结果留给 R-04。
"""

import importlib.util
import json
import time

import pytest
import torch
import torch.nn.functional as F

from hello_gpu import agentlab as A
from hello_gpu import hip

needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                  reason="没装 Triton：Triton 路线用它的解释器在 CPU 上跑")
SMALL = A.op_task("bias_gelu", timing=[[64, 4096], [4096]], warmup=1, repeat=3)
DONE = {"hip": A._HIP_DONE, "triton": A._TRITON_DONE}
TIMING_FIELDS = ("median_ms", "p10_ms", "p90_ms", "gbps", "torch_ms", "copy_ms")


@pytest.fixture
def make_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))

    def make(route="triton", task=SMALL, **kwargs):
        return A.Toolbox(route, device="cpu", task=task, **kwargs)

    return make


def canned(tools, answer):
    """不开子进程：_spawn 照 answer(request) 交回结果，request 是这次调用的 request.json。"""
    tools._spawn = lambda call: answer(json.loads((call / "request.json").read_text(encoding="utf-8")))
    return tools


# ---------------------------------------------------------------- 源码、任务、参数

@pytest.mark.parametrize("route", A._ROUTES)
def test_each_fault_is_the_finished_kernel_with_one_defect(route):
    import difflib

    tools = A.Toolbox(route)
    assert tools.start != DONE[route]
    assert set(tools.faults) == {"编译不过", "没有边界检查", "偏置没取模"}
    for name, source in tools.faults.items():
        changed = [line for line in difflib.unified_diff(DONE[route].splitlines(), source.splitlines(), lineterm="", n=0)
                   if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        assert 0 < len(changed) <= 6, (name, changed)


def test_task_and_toolbox_arguments_are_checked():
    with pytest.raises(ValueError, match="bias 一维"):
        A.op_task("bias_gelu", shapes=[[[3, 1000], [999]]])
    with pytest.raises(ValueError, match="repeat"):
        A.op_task("bias_gelu", repeat=0)
    with pytest.raises(ValueError, match="route"):
        A.Toolbox("cuda")
    with pytest.raises(ValueError, match="device"):
        A.Toolbox("hip", device="gpu")
    with pytest.raises(ValueError, match="不认识的步骤"):
        A.Toolbox("hip", timeouts={"link": 1})
    assert A.Toolbox("triton").task == A.op_task("bias_gelu")


def test_agent_can_only_pass_one_source(make_tools):
    tools = make_tools()
    refused = [tools.call("check", {"source": tools.start, "shapes": [[8]]}), tools.call("check", tools.start),
               tools.check("   "), tools.call("profile", {"source": tools.start})]
    assert [item["reason"] for item in refused] == ["bad_arguments"] * 3 + ["unknown_tool"]
    assert all(item["stage"] == "call" and item["ok"] is False for item in refused)
    assert tools.calls == refused
    assert not tools.root.exists()  # 没开过子进程
    for schema in tools.schemas():
        parameters = schema["function"]["parameters"]
        assert parameters["required"] == ["source"] and list(parameters["properties"]) == ["source"]
        assert parameters["additionalProperties"] is False
    assert [schema["function"]["name"] for schema in tools.schemas()] == list(A.Toolbox.TOOLS)


# ---------------------------------------------------------------- 子进程里真跑（Triton 解释器）

@needs_triton
def test_triton_tools_give_structured_reasons_and_no_numbers_for_wrong_code(make_tools):
    tools = make_tools()
    compiled = tools.compile(tools.start)
    assert compiled["ok"] is True and compiled["stage"] == "compile" and "compile_s" in compiled
    wrong = tools.check(tools.start)
    assert {key: wrong[key] for key in ("stage", "reason", "shape", "passed", "total", "index", "row", "col")} == {
        "stage": "check", "reason": "wrong_value", "shape": "1×4096", "passed": 0, "total": 7, "index": 0, "row": 0,
        "col": 0}
    assert isinstance(wrong["expected"], float) and isinstance(wrong["got"], float)
    gated = tools.bench(tools.start)
    assert gated["tool"] == "bench" and gated["stage"] == "check" and gated["reason"] == "wrong_value"
    assert not set(TIMING_FIELDS) & set(gated)

    seen = {name: tools.check(source) for name, source in tools.faults.items()}
    syntax = seen["编译不过"]
    assert (syntax["stage"], syntax["reason"], syntax["line"]) == ("compile", "syntax", 10)
    assert syntax["code"].startswith("bias = tl.load(b_ptr")
    outside = seen["没有边界检查"]
    assert {key: outside[key] for key in ("reason", "shape", "passed", "before", "after", "first", "last", "of")} == {
        "reason": "out_of_bounds", "shape": "3×1000", "passed": 1, "before": 0, "after": 72, "first": 3000,
        "last": 3071, "of": 3000}
    shifted = seen["偏置没取模"]
    assert (shifted["reason"], shifted["shape"], shifted["index"], shifted["row"], shifted["col"]) == (
        "wrong_value", "3×1000", 1000, 1, 0)

    measured = tools.measure(DONE["triton"])
    assert measured["ok"] is True and measured["passed"] == measured["total"] == 7
    assert measured["shape"] == "64×4096" and measured["bytes"] == 4 * (2 * 64 * 4096 + 4096)
    assert set(tools.metrics()) == set(TIMING_FIELDS)
    assert all(tools.metrics()[key] > 0 for key in ("median_ms", "torch_ms", "copy_ms"))
    raw = (syntax._call / "raw.txt").read_text(encoding="utf-8")
    assert "SyntaxError" in raw and len(raw.splitlines()) > 3


@needs_triton
def test_bench_checks_the_output_of_a_timed_call_again(make_tools):
    # 七种形状都没超过 65536 个元素的候选，只在计时用的大数据上出错：计时以后再算一遍才查得出来
    task = A.op_task("bias_gelu", shapes=[[[3, 1000], [1000]], [[64, 512], [512]]], timing=[[64, 4096], [4096]],
                     warmup=1, repeat=3)
    tools = make_tools(task=task)
    lazy = DONE["triton"].replace("mask = offsets < n", "mask = (offsets < n) & (offsets < (1 << 16))")
    assert tools.check(lazy)["ok"] is True
    timed = tools.bench(lazy)
    assert {key: timed[key] for key in ("stage", "reason", "shape", "index", "passed", "total")} == {
        "stage": "bench", "reason": "unwritten", "shape": "64×4096", "index": 1 << 16, "passed": 2, "total": 2}
    assert timed["missing"] == 64 * 4096 - (1 << 16) and "median_ms" not in timed
    assert timed["message"].startswith("计时以后再算一遍：")


def test_crash_and_timeout_come_back_as_observations(make_tools):
    crashed = make_tools().compile("import os\n\ndef bias_gelu(x, b, out=None):\n    os.abort()\n")
    assert (crashed["stage"], crashed["reason"]) == ("compile", "crashed")
    assert crashed["exit_code"] < 0 and isinstance(crashed["log"], list)
    started = time.monotonic()
    stuck = make_tools(timeouts={"compile": 3}).compile("import time\n\ndef bias_gelu(x, b, out=None):\n    time.sleep(120)\n")
    assert (stuck["stage"], stuck["reason"], stuck["limit_s"]) == ("compile", "timeout", 3)
    assert time.monotonic() - started < 60


def test_python_level_failures_point_at_the_source_line(make_tools):
    tools = make_tools()
    load = tools.compile("import torch\nvalue = undefined_name + 1\n\ndef bias_gelu(x, b, out=None):\n    return out\n")
    assert (load["reason"], load["line"], load["code"]) == ("load_error", 2, "value = undefined_name + 1")
    missing = tools.compile("import torch\n\ndef bias_add(x, b, out=None):\n    return out\n")
    assert missing["reason"] == "missing_entry"
    signature = tools.compile("import torch\n\ndef bias_gelu(x, b):\n    return x + b\n")
    assert signature["reason"] == "signature" and "unexpected keyword argument 'out'" in signature["error"]
    inside = tools.check("import torch\n\ndef bias_gelu(x, b, out=None):\n    out.copy_(torch.nn.functional.gelu(x + b))\n"
                         "    if x.shape[0] == 3:\n        raise RuntimeError('only three rows')\n    return out\n")
    assert {key: inside[key] for key in ("stage", "reason", "shape", "passed", "line")} == {
        "stage": "check", "reason": "exception", "shape": "3×1000", "passed": 1, "line": 6}


@pytest.mark.skipif(torch.version.hip is not None and torch.cuda.is_available(), reason="这台机器有 GPU")
def test_missing_gpu_is_an_environment_problem_not_the_source(tmp_path, monkeypatch):
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))
    result = A.Toolbox("triton", task=SMALL).compile(DONE["triton"])
    assert (result["stage"], result["reason"]) == ("start", "environment")
    assert "不是源码的错" in result["message"]


# ---------------------------------------------------------------- 工作进程里的校验（同一个进程里直接调用）

def test_check_cases_cover_every_reason():
    cpu = torch.device("cpu")

    def explain(error, stage):
        return A._failure(stage, "exception", f"运行出错：{type(error).__name__}")

    def nan_at_five(x, b, out):
        out.copy_(F.gelu(x + b))
        out.view(-1)[5] = float("nan")
        return out

    passed = A._check_cases(lambda x, b, out: out.copy_(F.gelu(x + b)), explain, SMALL, cpu)
    assert passed["ok"] is True and passed["passed"] == passed["total"] == 7 and passed["max_abs_error"] < 1e-5
    with pytest.raises(A._Stop) as stop:
        A._check_cases(nan_at_five, explain, SMALL, cpu)
    observation = stop.value.observation
    assert (observation["reason"], observation["index"], observation["got"]) == ("not_finite", 5, "nan")
    with pytest.raises(A._Stop) as stop:
        A._check_cases(lambda x, b, out: F.gelu(x + b), explain, SMALL, cpu)
    observation = stop.value.observation
    assert (observation["reason"], observation["missing"], observation["index"], observation["returned_other"]) == (
        "unwritten", 4096, 0, True)
    assert "结果要写进 out" in observation["message"]


# ---------------------------------------------------------------- HIP：编译器的报错 → 观察

CLANG_LINE = """\
notebook_kernel.hip:5:37: error: use of undeclared identifier 'erf_f'
    5 |         out[i] = 0.5f * v * (1.0f + erf_f(v * 0.70710678f));
      |                                     ^
1 error generated when compiling for gfx1201.
notebook_kernel.hip:5:37: error: use of undeclared identifier 'erf_f'
1 error generated when compiling for host.
"""
CLANG_ARITY = """\
hello_gpu_generated_wrapper:51:5: error: no matching function for call to 'bias_gelu'
notebook_kernel.hip:1:17: note: candidate function not viable: requires 4 arguments, but 5 were provided
"""
GCC_MACRO = """\
/opt/HIP-CPU/include/hip/hip_api.h:431:28: error: ‘bias_gelu’ was not declared in this scope
hello_gpu_generated_wrapper:2:5: note: in expansion of macro ‘hipLaunchKernelGGL’
"""


def test_hip_compiler_output_becomes_a_line_or_a_signature_problem():
    source = DONE["hip"]
    line = A._hip_compile_failure(CLANG_LINE, source, "bias_gelu")
    assert (line["reason"], line["line"], line["column"], line["errors"]) == ("compile_error", 5, 37, 1)
    assert line["code"].startswith("out[i] = 0.5f * v")
    colored = A._hip_compile_failure("\x1b[1mnotebook_kernel.hip:3:25: \x1b[0;1;31merror: \x1b[0mexpected ';'\n", source,
                                     "bias_gelu")
    assert (colored["line"], colored["error"]) == (3, "expected ';'")
    arity = A._hip_compile_failure(CLANG_ARITY, source, "bias_gelu")
    assert (arity["reason"], arity["line"]) == ("signature", 1)
    macro = A._hip_compile_failure(GCC_MACRO, source, "bias_gelu")
    assert macro["reason"] == "signature" and "line" not in macro
    unknown = A._hip_compile_failure("ninja: build stopped: subcommand failed.\n", source, "bias_gelu")
    assert unknown["reason"] == "compile_error" and unknown["error"] == "ninja: build stopped: subcommand failed."


def test_hip_build_separates_compile_errors_from_a_missing_toolchain(tmp_path, monkeypatch):
    log = tmp_path / "build.log"
    log.write_text(CLANG_LINE, encoding="utf-8")

    def failing(*args, **kwargs):
        raise RuntimeError(f"HIP compilation failed. Kernel lines are labelled notebook_kernel.hip. Full output: {log}\n"
                           "Error building extension")

    monkeypatch.setattr(hip, "compile_kernel", failing)
    with pytest.raises(A._Stop) as stop:
        A._build_hip(DONE["hip"], tmp_path, SMALL, torch.device("cpu"))
    assert (stop.value.observation["reason"], stop.value.observation["line"]) == ("compile_error", 5)
    assert "use of undeclared identifier" in (tmp_path / "raw.txt").read_text(encoding="utf-8")

    def no_rocm(*args, **kwargs):
        raise RuntimeError("PyTorch is not a ROCm build")

    monkeypatch.setattr(hip, "compile_kernel", no_rocm)
    with pytest.raises(RuntimeError, match="ROCm"):
        A._build_hip(DONE["hip"], tmp_path, SMALL, torch.device("cpu"))

    calls = []

    class Kernel:
        cache_hit, compile_seconds = True, 0.5

        def __call__(self, x, b, *, out):
            calls.append((x, b, out))
            return out

    monkeypatch.setattr(hip, "compile_kernel", lambda *args, **kwargs: Kernel())
    fn, info, explain = A._build_hip(DONE["hip"], tmp_path, SMALL, torch.device("cpu"))
    assert info == {"cached": True, "compile_s": 0.5}
    assert fn(1, 2, 3) == 3 and calls == [(1, 2, 3)]
    assert explain(ValueError("bad block"), "check")["reason"] == "exception"


# ---------------------------------------------------------------- 分析

MEASURED = A._measured_sample(0.9, 1.8, 0.85)


def todo_analyze(m):  # Notebook 里 TODO 原样的样子
    if not m["ok"]:
        return ...
    vs_copy = ...
    return {"ok": True, "vs_torch": m["torch_ms"] / m["median_ms"], "vs_copy": vs_copy, "near_roof": vs_copy >= 0.8}


def no_gate(m):  # 忘了守门：没量出数也照样算
    vs_copy = m["copy_ms"] / m["median_ms"]
    return {"ok": True, "vs_torch": m["torch_ms"] / m["median_ms"], "vs_copy": vs_copy, "near_roof": vs_copy >= 0.8}


def upside_down(m):  # vs_copy 除反了
    if not m["ok"]:
        return m
    vs_copy = m["median_ms"] / m["copy_ms"]
    return {"ok": True, "vs_torch": m["torch_ms"] / m["median_ms"], "vs_copy": vs_copy, "near_roof": vs_copy >= 0.8}


@pytest.mark.parametrize("fn, passed", [(A.analyze, 6), (todo_analyze, 0), (no_gate, 4), (upside_down, 2)])
def test_check_analyze_counts_what_the_reader_got_right(fn, passed, capsys):
    report = A.check_analyze(fn)
    assert (report.passed, report.total) == (passed, 6)
    assert f"通过 {passed}/6" in capsys.readouterr().out


def test_reference_analysis_passes_failures_through_and_marks_the_roof():
    failure = dict(A._ANALYZE_SAMPLES[0][1])
    assert A.analyze(failure) == failure
    view = A.analyze(MEASURED)
    assert (view["vs_torch"], view["near_roof"]) == (2.0, True) and abs(view["vs_copy"] - 0.85 / 0.9) < 1e-3
    assert A.analyze(A._measured_sample(1.0, 1.6, 0.8))["near_roof"] is True
    assert A.analyze(A._measured_sample(1.8, 1.8, 0.85))["near_roof"] is False


def test_toolbox_analyze_survives_any_analyzer(make_tools, capsys):
    tools = canned(make_tools(), lambda request: {key: value for key, value in MEASURED.items() if key != "tool"})
    with pytest.raises(RuntimeError, match="还没有成功的测量"):
        tools.metrics()
    assert tools.analyze(DONE["triton"])["near_roof"] is True  # 默认用工具箱自带的分析
    tools.use(lambda m: 1 / 0)
    broken = tools.analyze(DONE["triton"])
    assert (broken["tool"], broken["stage"], broken["reason"]) == ("analyze", "analyze", "exception")
    tools.use(lambda m: None)
    assert tools.analyze(DONE["triton"])["reason"] == "bad_result"
    tools.use(todo_analyze)
    assert tools.analyze(DONE["triton"])["reason"] == "exception"  # TODO 原样：Ellipsis >= 0.8
    assert tools.metrics() == {key: MEASURED[key] for key in TIMING_FIELDS}
    with pytest.raises(TypeError):
        tools.use("analyze")
    assert "analyze 工具现在用" in capsys.readouterr().out


# ---------------------------------------------------------------- 录好的轨迹与回放

@pytest.mark.parametrize("route", A._ROUTES)
def test_trajectory_files_match_the_toolbox(route):
    tools = A.Toolbox(route)
    data = A.load_trajectory(A._trajectory_path(route))
    assert data["route"] == route and data["illustrative"] is True and data["model"] is None
    assert data["start"] == tools.start and data["final"]["source"] == DONE[route]
    assert data["goal"] == A._agent_prompt(tools)
    for step in data["steps"]:
        assert set(step["observation"]) <= set(A._STRUCTURAL) | {"bad", "of", "before", "after", "first", "last"}
    assert [step["observation"].get("reason") for step in data["steps"]] == [
        "wrong_value", "compile_error", "out_of_bounds", None, None]


def test_bad_trajectories_are_rejected(tmp_path):
    path = tmp_path / "bad.json"
    data = json.loads(A._trajectory_path("hip").read_text(encoding="utf-8"))
    del data["steps"][1]["observation"]["ok"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="第 2 步"):
        A.load_trajectory(path)
    path.write_text(json.dumps({"version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="version 1"):
        A.load_trajectory(path)
    with pytest.raises(ValueError, match="工具箱是"):
        A.replay(A.Toolbox("triton"), A._trajectory_path("hip"), show=False)


def test_replay_reruns_each_step_and_flags_what_differs(make_tools, capsys):
    data = A.load_trajectory(A._trajectory_path("hip"))
    recorded = {(step["tool"], step["source"]): step["observation"] for step in data["steps"]}
    tools = canned(make_tools("hip"), lambda request: dict(recorded[request["tool"], request["source"]]))
    run = A.replay(tools)
    out = capsys.readouterr().out
    assert run.final == DONE["hip"] and run.meta["mismatches"] == [] and len(run.steps) == 5
    assert "示意轨迹" in out and "源码就是起点" in out and "+    if (i < n) {" in out
    second = ("check", data["steps"][1]["source"])
    changed = dict(recorded[second]) | {"reason": "syntax"}
    tools = canned(make_tools("hip"), lambda request: changed if (request["tool"], request["source"]) == second
                   else dict(recorded[request["tool"], request["source"]]))
    run = A.replay(tools, show=False)
    assert run.meta["mismatches"] == [2]
    assert run.steps[1]["recorded"]["reason"] == "compile_error" and run.steps[1]["observation"]["reason"] == "syntax"


@needs_triton
def test_triton_trajectory_reproduces_on_this_toolbox(make_tools):
    run = A.replay(make_tools(), show=False)
    # 只有最后一步的计时形状不同：单测把 16384×4096 缩成了 64×4096
    assert run.meta["mismatches"] == [5]
    assert run.steps[4]["observation"]["ok"] is True and run.steps[4]["observation"]["shape"] == "64×4096"
    assert run.final == DONE["triton"]


# ---------------------------------------------------------------- 在线 Agent（假的 OpenAI 兼容接口）

KEY = "sk-test-0123456789abcdef"


def tool_call(ident, name, arguments):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def answer_by_source(request):
    if request["source"] == DONE["triton"]:
        return {"ok": True, "stage": request["tool"], "passed": 7, "total": 7}
    return A._failure("check", "wrong_value", "1×4096 上第 0 个元素开始不对", shape="1×4096", index=0)


def test_online_agent_uses_tools_and_keeps_the_key_private(make_tools, fake_llm, tmp_path):
    url, replies, seen = fake_llm
    replies += [
        (200, {"choices": [{"message": {"content": "先看起点。", "tool_calls": [
            tool_call("c1", "check", json.dumps({"source": A._TRITON_START}))]}}]}),
        (200, {"choices": [{"message": {"content": None, "tool_calls": [
            tool_call("c2", "check", "{not json"), tool_call("c3", "bench", json.dumps({"source": DONE["triton"]}))]}}]}),
        (200, {"choices": [{"message": {"content": "交最后一版：七种形状都对。"}}]}),
    ]
    tools = canned(make_tools(), answer_by_source)
    run = A.run_agent(tools, base_url=url, model="fixture-model", api_key=KEY, show=False)
    assert run.final == DONE["triton"] and run.report == "交最后一版：七种形状都对。"
    assert [step["tool"] for step in run.steps] == ["check", "check", "bench"]
    assert run.steps[0]["thought"] == "先看起点。" and run.steps[1]["observation"]["reason"] == "bad_arguments"
    assert all(request["path"] == "/v1/chat/completions" and request["auth"] == f"Bearer {KEY}" for request in seen)
    first = seen[0]["body"]
    assert first["model"] == "fixture-model" and first["tools"] == tools.schemas()
    assert first["messages"][0]["role"] == "system" and A._TRITON_START in first["messages"][1]["content"]
    reply = [message for message in seen[1]["body"]["messages"] if message["role"] == "tool"]
    assert reply[0]["tool_call_id"] == "c1" and json.loads(reply[0]["content"])["reason"] == "wrong_value"
    assert KEY not in json.dumps([request["body"] for request in seen]) and KEY not in json.dumps(run.meta)
    saved = run.save(tmp_path / "run.json").read_text(encoding="utf-8")
    assert KEY not in saved
    again = A.load_trajectory(tmp_path / "run.json")
    assert again["illustrative"] is False and again["model"] == "fixture-model" and len(again["steps"]) == 3


def test_online_agent_stops_on_http_errors_and_step_limits(make_tools, fake_llm):
    url, replies, _ = fake_llm
    replies.append((401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}))
    tools = canned(make_tools(), answer_by_source)
    failed = A.run_agent(tools, base_url=url, model="m", api_key=KEY, show=False)
    assert "HTTP 401" in failed.meta["error"] and KEY not in failed.meta["error"] and KEY not in failed.report
    assert failed.steps == [] and failed.final is None
    call = tool_call("c", "check", json.dumps({"source": A._TRITON_START}))
    replies += [(200, {"choices": [{"message": {"content": "", "tool_calls": [call]}}]})] * 2
    limited = A.run_agent(tools, base_url=url, model="m", api_key=KEY, max_steps=2, show=False)
    assert limited.meta["stopped"] == "max_steps" and len(limited.steps) == 2 and limited.final is None


def test_endpoint_and_key_rules():
    assert A._endpoint("https://api.example.com/v1/") == "https://api.example.com/v1/chat/completions"
    assert A._endpoint("https://api.example.com/v1/chat/completions") == "https://api.example.com/v1/chat/completions"
    assert A._endpoint("http://localhost:11434/v1") == "http://localhost:11434/v1/chat/completions"
    for bad in ("http://api.example.com/v1", "https://user:pass@api.example.com/v1", "https://api.example.com/v1?key=1", ""):
        with pytest.raises(ValueError):
            A._endpoint(bad)
    tools = A.Toolbox("triton")
    with pytest.raises(ValueError, match="空格"):
        A.run_agent(tools, base_url="https://api.example.com/v1", model="m", api_key="sk-abc def")
    with pytest.raises(ValueError, match="model"):
        A.run_agent(tools, base_url="https://api.example.com/v1", model=f"m-{KEY}", api_key=KEY)
    assert A._redact(f"key {KEY} and sk-other-secret-value", KEY) == "key *** and sk-***"

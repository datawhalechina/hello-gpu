"""3-11 多 Agent（hello_gpu.multiagent 的团队、编排器的一轮、记忆、回放、在线）在没有 GPU 的机器上能验证的部分。

换不换、记什么、停不停的规则，用照请求交回的配对计时核对（数是编的，只看规则）；仓库里的 Triton 示意轨迹另用解释器
（TRITON_INTERPRET=1）在子进程里真跑一遍，核对录好的校验结果。CPU 上的耗时没有意义，真卡上换不换、停在哪儿留给 R-09。
"""

import importlib.util
import json
from pathlib import Path

import pytest

from hello_gpu import agentlab as A
from hello_gpu import multiagent as M
from hello_gpu import stars

needs_triton = pytest.mark.skipif(importlib.util.find_spec("triton") is None,
                                  reason="没装 Triton：Triton 路线用它的解释器在 CPU 上跑")
SMALL = {op: A.op_task(op, timing=[[64, 4096], [4096]], warmup=1, repeat=3) for op in ("bias_gelu", "rms_norm")}
KEY = "sk-test-0123456789abcdef"
#: 编的配对计时里，当前版本自己和自己比的「改进」：噪声带是 ±0.8%。
WOBBLE = (-0.01, 0.005, 0.0, -0.005, 0.01)
WRONG_AT_3X1000 = A._failure("check", "wrong_value", "3×1000 上第 8 个元素（第 0 行第 8 列）开始不对", shape="3×1000",
                             passed=1, total=7, index=8)
#: 示意轨迹的作者预期：float 版收下，位与算错，第 2 轮的两个都在噪声带里。
EXPECTED = {"fp32-gelu": 0.6, "mod-to-and": WRONG_AT_3X1000, "hints": 0.002, "fewer-mul": -0.001}
OUTLINE = json.loads((Path(__file__).resolve().parents[3] / "docs" / "course" / "outline.json").read_text(encoding="utf-8"))
RULES = next(stage for stage in OUTLINE["stages"] if stage["id"] == M.STAGE)["lab"]["stars"]


@pytest.fixture
def make_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setenv("HELLO_GPU_ARTIFACTS", str(tmp_path))

    def make(route="triton", op="bias_gelu"):
        return A.Toolbox(route, op=op, device="cpu", task=SMALL[op])

    return make


def paired(gain, *, base=2.0, copy_ms=0.5):
    """一次配对计时的结果（数是编的）：候选每一对快 gain 左右；当前版本自己和自己比时，「改进」在 WOBBLE 里晃。"""
    return {"ok": True, "stage": "pair", "passed": 7, "total": 7, "shape": "64×4096", "pairs": len(WOBBLE),
            "same": [[base, round(base * (1 - wobble), 6)] for wobble in WOBBLE],
            "times": [[base, round(base * (1 - gain - wobble / 2), 6)] for wobble in WOBBLE],
            "copy_ms": copy_ms, "bytes": 4 * (2 * 64 * 4096 + 4096)}


def sources(script):
    """录好的输出里每个方向的源码：{key: source}。"""
    return {call["key"]: call["output"]["source"] for call in script.calls if call["role"] == "implement"}


def scripted(tools, script, outcomes, *, copy_ms=0.5):
    """不开子进程：先量起点、复测时交回编的配对计时；验证一个方向时按 outcomes 给（数是改进，dict 是失败的观察）。
    交回的列表记下每次的 request.json。"""
    keys = {source: key for key, source in sources(script).items()}
    requests = []

    def spawn(call):
        request = json.loads((call / "request.json").read_text(encoding="utf-8"))
        requests.append(request)
        if request["source"] == request["incumbent"]:
            return paired(0.0, copy_ms=copy_ms)
        outcome = outcomes[keys[request["source"]]]
        return dict(outcome) if isinstance(outcome, dict) else paired(outcome, copy_ms=copy_ms)

    tools._spawn = spawn
    return requests


# ---------------------------------------------------------------- 编排器的一轮（挑战 ★1）

def todo_round(team):  # Notebook 里 TODO 原样的样子
    plan = team.plan()
    if plan["stop"]:
        return False
    tried = []
    for direction in plan["directions"]:
        source = team.implement(direction)
        tried.append(team.verify(direction, source))
    winner = ...
    if winner is not None:
        team.commit(winner)
    team.remember(tried)
    return True


def _round(pick, *, sliced=True, remember_always=True):
    """几种常见写法：pick(tried) 挑赢家；sliced 是派方向前看不看预算；remember_always 是没换上时写不写记忆。"""
    def fn(team):
        plan = team.plan()
        if plan["stop"]:
            return False
        directions = plan["directions"][:team.budget_left] if sliced else plan["directions"]
        tried = [team.verify(direction, team.implement(direction)) for direction in directions]
        winner = pick(tried)
        if winner is not None:
            team.commit(winner)
        if winner is not None or remember_always:
            team.remember(tried)
        return True
    return fn


def accepted(tried):
    return [seen for seen in tried if seen["accepted"]]


@pytest.mark.parametrize("fn, passed", [
    (M.one_round, 6),
    (todo_round, 0),
    (_round(lambda tried: max(accepted(tried), key=lambda seen: seen["expected_gain"], default=None)), 5),  # 按预期挑
    (_round(lambda tried: next(iter(accepted(tried)), None)), 5),  # 挑第一个收下的
    (_round(lambda tried: max(accepted(tried), key=lambda seen: seen["gain"])), 4),  # 都没收下时 max 出错
    (_round(lambda tried: max(tried, key=lambda seen: seen.get("gain", -1))), 3),  # 不看收没收下
    (_round(lambda tried: max(accepted(tried), key=lambda seen: seen["gain"], default=None), sliced=False), 5),
    (_round(lambda tried: max(accepted(tried), key=lambda seen: seen["gain"], default=None), remember_always=False), 4),
])
def test_check_round_counts_what_the_reader_got_right(fn, passed, capsys):
    report = M.check_round(fn)
    assert (report.passed, report.total) == (passed, 6)
    assert f"通过 {passed}/6" in capsys.readouterr().out


def test_check_round_says_which_step_went_wrong(capsys):
    M.check_round(_round(lambda tried: next(iter(accepted(tried)), None)))
    out = capsys.readouterr().out
    assert "应该第 1 轮换上 one-pass，你的编排器第 1 轮换上 fewer-mul" in out
    M.check_round(todo_round)
    assert "第 1 轮出错：TypeError: commit 要交这一轮 team.verify(...) 交回的结果" in capsys.readouterr().out


# ---------------------------------------------------------------- 团队：回放录好的角色输出，规则在代码里

def test_team_replays_the_roles_and_keeps_the_rules_in_code(make_tools, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    requests = scripted(tools, script, EXPECTED)
    team = M.Team(tools)
    team.run(script)
    fp32 = sources(script)["fp32-gelu"]
    assert (team.stopped, team.rounds, team.spent, team.budget_left, team.incumbent) == ("lead", 3, 4, 2, fp32)
    # 先量起点；第 1 轮的两个方向都和起点比，第 2 轮的都和换上的 float 版比
    assert (requests[0]["source"], requests[0]["incumbent"]) == (team.start, team.start)
    assert [request["incumbent"] for request in requests[1:]] == [team.start, team.start, fp32, fp32]
    assert all(request["tool"] == "pair" and request["pairs"] == 30 for request in requests)
    assert [row["verdict"] for row in team.ledger] == ["confirmed", "wrong", "no_gain", "no_gain"]
    assert all(row["lesson"] for row in team.ledger)
    assert [item["keys"] for item in team.board] == [["mod-to-and"], ["fp32-gelu"], ["hints", "fewer-mul"]]
    assert list(team.table()["结论"]) == ["换上了", "算错了", "没快", "没快"]
    out = capsys.readouterr().out
    assert "录制时不一样" not in out and "技术负责人说停" in out
    # 第 3 轮技术负责人拿到的输入里有台账的四行和黑板
    team.brief("plan")
    brief = capsys.readouterr().out
    assert "第 3 轮" in brief and brief.count("结论 ") == 4 and team.board[2]["text"] in brief


def test_board_only_keeps_what_the_readers_card_supports(make_tools, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    scripted(tools, script, EXPECTED | {"fewer-mul": 0.3})  # 少一次乘法在这张「卡」上快了三成
    team = M.Team(tools)
    team.run(script)
    assert team.incumbent == sources(script)["fewer-mul"]
    assert [(row["key"], row["verdict"], bool(row["lesson"])) for row in team.ledger[2:]] == [
        ("hints", "no_gain", True), ("fewer-mul", "confirmed", False)]
    assert [item["keys"] for item in team.board] == [["mod-to-and"], ["fp32-gelu"]]
    out = capsys.readouterr().out
    assert "录制时不一样：fewer-mul 录制时是「没快」，你的卡上是「换上了」" in out
    assert "编排器没留这一条（它的证据在你的卡上和录制时不一样）" in out


def test_team_stops_on_budget_and_on_patience(make_tools):
    tools = make_tools()
    script = M.recorded("triton")
    scripted(tools, script, EXPECTED)
    short = M.Team(tools, budget=2)
    short.run(script)
    assert (short.stopped, short.rounds, short.spent) == ("budget", 1, 2)

    tools = make_tools()
    scripted(tools, script, {"fp32-gelu": -0.1, "mod-to-and": WRONG_AT_3X1000, "hints": 0.0, "fewer-mul": 0.0})
    stuck = M.Team(tools)
    stuck.run(script)
    assert (stuck.stopped, stuck.rounds, stuck.incumbent) == ("patience", 2, stuck.start)
    assert [row["verdict"] for row in stuck.ledger] == ["no_gain", "wrong", "no_gain", "no_gain"]


def test_a_broken_reader_round_stops_the_team_and_finish_compares_the_start_with_itself(make_tools, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    scripted(tools, script, EXPECTED)
    team = M.Team(tools)
    team.use(todo_round)
    team.run(script)
    assert (team.stopped, team.rounds, team.incumbent, team.ledger) == ("error", 1, team.start, [])
    assert "编排器出错了：TypeError: commit 要交这一轮 team.verify(...) 交回的结果" in capsys.readouterr().out
    team.finish()
    assert "团队一次也没换上当前版本" in capsys.readouterr().out
    metrics = team.metrics()
    assert set(metrics) == {"start_ms", "median_ms", "p10_ms", "p90_ms", "gbps", "copy_ms"}
    assert stars.evaluate(RULES, {"checks": {"passed": 0, "total": 6}, "metrics": metrics}) == [False, False, False]


def test_finish_remeasures_the_final_version_and_feeds_the_star_rules(make_tools, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    requests = scripted(tools, script, EXPECTED, copy_ms=0.7)
    team = M.Team(tools)
    team.run(script)
    final = team.finish()
    assert (requests[-1]["source"], requests[-1]["incumbent"], requests[-1]["check_incumbent"]) == (
        sources(script)["fp32-gelu"], team.start, True)
    assert final["speedup"] == pytest.approx(2.5, rel=0.01) and final["claimed"] == pytest.approx(2.5, rel=0.01)
    assert "团队换上了 1 次当前版本" in capsys.readouterr().out
    metrics = team.metrics()
    assert metrics["start_ms"] / metrics["median_ms"] == pytest.approx(2.5, rel=0.01)
    assert stars.evaluate(RULES, {"checks": {"passed": 6, "total": 6}, "metrics": metrics}) == [True, True, True]


def test_the_five_actions_guard_their_invariants(make_tools):
    tools = make_tools()
    script = M.recorded("triton")
    requests = scripted(tools, script, EXPECTED)
    team = M.Team(tools)
    with pytest.raises(RuntimeError, match="只能在编排器的一轮里用"):
        team.plan()

    def misuse(team):
        plan = team.plan()
        first, second = plan["directions"]
        with pytest.raises(RuntimeError, match="一轮只定一次方向"):
            team.plan()
        with pytest.raises(ValueError, match="只做技术负责人这一轮派的方向"):
            team.implement({"key": "made-up"})
        missing = team.verify(first, None)  # 工程师没交源码：不开进程
        same = team.verify(second, team.incumbent)  # 和当前版本一样：不开进程
        with pytest.raises(RuntimeError, match="这一轮已经验证过了"):
            team.verify(first, "x")
        with pytest.raises(ValueError, match="没过验证的不能换成当前版本"):
            team.commit(missing)
        with pytest.raises(TypeError, match="commit 要交这一轮"):
            team.commit(A.Observation({"accepted": True}))
        with pytest.raises(TypeError, match="remember 要交"):
            team.remember([dict(missing)])
        team.remember([missing, same])
        with pytest.raises(RuntimeError, match="写过记忆"):
            team.remember([missing, same])
        return False

    team.use(misuse)
    team.round(script)
    assert team.stopped == "orchestrator" and len(requests) == 1  # 只量了起点
    assert [(row["verdict"], row["reason"]) for row in team.ledger] == [("untested", "no_source"), ("untested", "duplicate")]

    tools = make_tools()
    scripted(tools, script, EXPECTED)
    tight = M.Team(tools, budget=1)

    def greedy(team):
        for direction in team.plan()["directions"]:  # 不看预算
            team.implement(direction)
        return True

    tight.use(greedy)
    tight.round(script)
    assert tight.stopped == "error" and "预算用完了" in tight._stop_text()


def test_cards_go_to_the_next_task_and_never_skip_a_verification(make_tools, tmp_path, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    scripted(tools, script, EXPECTED)
    team = M.Team(tools)
    team.run(script)
    cards = team.cards(tmp_path / "cards.json")
    assert [card["evidence"][0]["key"] for card in cards["cards"]] == ["mod-to-and", "fp32-gelu", "hints"]
    capsys.readouterr()

    rms_tools = make_tools(op="rms_norm")
    rms_script = M.recorded("triton", op="rms_norm")
    requests = scripted(rms_tools, rms_script, {"one-pass": 0.3})
    rms = M.Team(rms_tools, cards=tmp_path / "cards.json")
    rms.run(rms_script)
    out = capsys.readouterr().out
    assert "录制时技术负责人" not in out  # 卡片和录制时一样
    assert (rms.stopped, [row["verdict"] for row in rms.ledger], len(requests)) == ("lead", ["confirmed"], 2)
    rms.brief("plan")
    brief = capsys.readouterr().out
    assert all(card["text"] in brief for card in cards["cards"]) and "来自 bias_gelu · Triton 路线" in brief

    bare_tools = make_tools(op="rms_norm")
    scripted(bare_tools, rms_script, {"one-pass": 0.3})
    M.Team(bare_tools).run(rms_script)
    assert "录制时技术负责人带着 3 张经验卡片；你这次没给" in capsys.readouterr().out


def test_bad_cards_recordings_and_pairings_are_rejected(make_tools, tmp_path):
    tools = make_tools()
    with pytest.raises(ValueError, match="cards 要是"):
        M.Team(tools, cards={"version": 1})
    with pytest.raises(ValueError, match="evidence"):
        M.Team(tools, cards={"version": 1, "stage": M.STAGE, "task": "bias_gelu", "route": "triton",
                             "cards": [{"text": "没有证据的结论", "evidence": []}]})
    path = M._recording_path("triton", "bias_gelu")
    data = json.loads(path.read_text(encoding="utf-8"))
    for change, message in [(lambda d: d.update(stage="forge-boss"), "stage 要是"),
                            (lambda d: d["calls"][1]["output"].pop("source"), "output.source"),
                            (lambda d: d["calls"][0]["output"].pop("stop"), "output.stop"),
                            (lambda d: d["calls"][0].update(round=0), "round（从 1 起）")]:
        broken = json.loads(json.dumps(data))
        change(broken)
        target = tmp_path / "bad.json"
        target.write_text(json.dumps(broken, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            M.load(target)
    with pytest.raises(ValueError, match="Triton 路线的"):
        M.recorded("hip", path)
    with pytest.raises(ValueError, match="录好的输出是 Triton 路线的"):
        M.Team(make_tools("hip")).run(M.recorded("triton"))
    with pytest.raises(ValueError, match="起点不一样"):
        M.Team(tools, start=A._TRITON_DONE).run(M.recorded("triton"))


@pytest.mark.parametrize("route", A._ROUTES)
def test_repository_recordings_fit_the_team(route):
    bias, rms = M.recorded(route), M.recorded(route, op="rms_norm")
    assert bias.start == A._loop_sources("bias_gelu", route)["start"]
    assert rms.start == A._loop_sources("rms_norm", route)["start"]
    for script in (bias, rms):
        assert script.meta["illustrative"] is True
        rounds = {call["round"] for call in script.calls}
        for number in rounds:
            plan = script.answer("plan", number)
            keys = [direction["key"] for direction in plan.get("directions", [])]
            built = [call["key"] for call in script.calls if call["role"] == "implement" and call["round"] == number]
            assert keys == built
            assert all("accepted" not in script.seen("implement", number, key) for key in keys)  # 收不收看读者的卡
            if keys:
                assert set(script.seen("remember", number)) == set(keys)
        assert script.answer("plan", max(rounds))["stop"] is True
    last = [call for call in bias.calls if call["role"] == "remember"][-1]
    assert rms.cards_seen == [item["text"] for item in last["output"]["insights"]]


def test_context_counts_what_each_role_and_the_single_agent_would_carry(make_tools, capsys):
    tools = make_tools()
    script = M.recorded("triton")
    scripted(tools, script, EXPECTED)
    team = M.Team(tools)
    team.run(script)
    table = team.context()
    solo = list(table[table["谁"].str.startswith("单 Agent")]["字数"])
    mine = list(table[table["谁"].str.startswith("团队")]["字数"])
    assert len(mine) == 9 and len(solo) == 5  # 3 次定方向、4 次写源码、2 次写记忆；单 Agent 带着 0 到 4 个候选
    assert solo == sorted(solo) and len(set(solo)) == 5 and max(mine) < solo[-1]
    assert "单 Agent（同样这 4 个候选" in capsys.readouterr().out


@pytest.mark.parametrize("text", ['{"stop": true}', '```json\n{"stop": true}\n```', '好的。\n{"stop": true}\n就这样。'])
def test_json_objects_are_read_out_of_the_reply(text):
    assert M._json_object(text) == {"stop": True}


def test_plan_fields_are_cleaned_by_the_orchestrator():
    plan, problems = M._clean_plan({"stop": False, "reasoning": "试试", "accepted": True, "directions": [
        {"key": "Bad Key", "title": "x", "prompt": "y"}, {"key": "a", "title": "甲", "prompt": "改甲", "expected": "大"},
        {"key": "a", "title": "甲", "prompt": "又改甲"}, {"key": "b", "title": "乙", "prompt": "改乙", "expected": 0.1},
        {"key": "c", "title": "丙", "prompt": "改丙"}]}, 2)
    assert [direction["key"] for direction in plan["directions"]] == ["a", "b"] and "accepted" not in plan
    assert plan["directions"][0]["expected"] is None and len(problems) == 3
    assert M._clean_plan({"directions": []}, 2)[0]["stop"] is True


# ---------------------------------------------------------------- 在线（假的 OpenAI 兼容接口）

def _reply(value, *, fence=False):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return 200, {"choices": [{"message": {"role": "assistant", "content": f"```json\n{text}\n```" if fence else text}}]}


def test_online_team_asks_each_role_in_a_fresh_conversation_and_saves_a_replayable_run(make_tools, fake_llm, tmp_path):
    url, replies, seen = fake_llm
    script = M.recorded("triton")
    plan1 = script.answer("plan", 1)
    replies += [_reply("我先想一想。"), _reply(plan1, fence=True),
                _reply(script.answer("implement", 1, "fp32-gelu")), _reply(script.answer("implement", 1, "mod-to-and")),
                _reply(script.answer("remember", 1)), _reply({"stop": True, "reasoning": "够了"})]
    tools = make_tools()
    scripted(tools, script, EXPECTED)
    team = M.run_team(M.Team(tools), base_url=url, model="test-model", api_key=KEY)
    assert len(seen) == 6 and all(item["auth"] == f"Bearer {KEY}" and item["path"] == "/v1/chat/completions" for item in seen)
    assert [len(item["body"]["messages"]) for item in seen] == [2, 4, 2, 2, 2, 2]  # 第 2 次是回复不是 JSON 以后的重问
    assert all("tools" not in item["body"] for item in seen)
    assert (team.stopped, team.incumbent) == ("lead", sources(script)["fp32-gelu"])
    saved = team.save(tmp_path / "run.json")
    text = saved.read_text(encoding="utf-8")
    assert KEY not in text and json.loads(text)["model"] == "test-model" and json.loads(text)["illustrative"] is False

    again_tools = make_tools()
    scripted(again_tools, script, EXPECTED)
    again = M.Team(again_tools)
    again.run(M.recorded("triton", saved))
    assert again.incumbent == team.incumbent
    assert [row["verdict"] for row in again.ledger] == [row["verdict"] for row in team.ledger] == ["confirmed", "wrong"]


def test_online_team_stops_when_the_requests_run_out(make_tools, fake_llm, capsys):
    url, replies, seen = fake_llm
    script = M.recorded("triton")
    replies += [_reply(script.answer("plan", 1)), _reply(script.answer("implement", 1, "fp32-gelu"))]
    tools = make_tools()
    requests = scripted(tools, script, EXPECTED)
    team = M.run_team(M.Team(tools), base_url=url, model="test-model", api_key=KEY, max_requests=2)
    assert len(seen) == 2 and team.stopped == "lead" and team.rounds == 2
    assert [row["verdict"] for row in team.ledger] == ["confirmed", "untested"]  # 第二个方向没拿到源码，没开进程
    assert len(requests) == 2 and "一共请求大模型 2 次（最多 2 次）" in capsys.readouterr().out


# ---------------------------------------------------------------- 子进程里真跑（Triton 解释器）

@needs_triton
def test_triton_recordings_check_out_in_worker_processes(make_tools):
    team = M.Team(make_tools(), pairs=5)
    team.run(M.recorded("triton"))
    seen = {row["key"]: (row["ok"], row.get("reason"), row.get("shape")) for row in team.ledger}
    assert seen["mod-to-and"] == (False, "wrong_value", "3×1000")
    assert seen["fp32-gelu"][0] and seen["hints"][0] and seen["fewer-mul"][0]
    rms = M.Team(make_tools(op="rms_norm"), pairs=5, cards=team.cards())
    rms.run(M.recorded("triton", op="rms_norm"))
    assert rms.ledger[0]["key"] == "one-pass" and rms.ledger[0]["ok"] is True

"""3-12 GEAK 剖析与复现（hello_gpu.geak）在没有 GPU、没有 docker、不调用大模型的机器上能验证的部分。

GEAK 的运行轨迹和评测目录是照 v4.3.0 的格式编的（数是编的，只看解析和规则）；docker、getpass 和容器里的复测都换成假的，
核对命令行、Key 的去向和结果的读法。复测脚本 geak_measure.py 在 CPU 上用两份假的 knn（纯 torch）真跑一遍。
真卡上 GEAK 跑不跑得完、复测的数，留给 R-09。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hello_gpu import geak
from hello_gpu import stars

ROOT = Path(__file__).resolve().parents[3]
OUTLINE = json.loads((ROOT / "docs" / "course" / "outline.json").read_text(encoding="utf-8"))
RULES = next(stage for stage in OUTLINE["stages"] if stage["id"] == geak.STAGE)["lab"]["stars"]
KEY = "sk-ant-test-0123456789abcdef"
TEAM = "team_knn_20261130_120000"


def agent(label, result, *, status="completed", calls=2, cost=0.05):
    return {"label": label, "status": status, "result": result if status == "completed" else None,
            "totals": {"calls": calls, "input_tokens": 1000, "cache_read_input_tokens": 500,
                       "cache_creation_input_tokens": 0, "output_tokens": 200, "cost_usd": cost}}


def direction(key, title, specialty, expected):
    return {"id": key, "title": title, "specialty": specialty, "expected_speedup": expected, "prompt": "（编的）"}


def trace_agents():
    """预算 3 的一次运行：第 1 轮派两个方向（第三个提到峰值，被代码滤掉），都通过验证，Integrator 合并得更快，换上；
    第 2 轮一个方向，重测比累计最优只快 1.7%，不换；预算用完。"""
    return [
        agent("director:setup", {"eval_dir": f"/work/GEAK/exp/{TEAM}/knn", "workspace": "/work/ws", "kernel_name": "knn",
                                 "device_gfx": "gfx1201", "device_target": "unknown", "device_name": "AMD Radeon RX 9070 XT",
                                 "physical_cu_count": 64}),
        agent("tech_lead:analyze", {"kernel_type": "hip", "roadmap_summary": "（编的）"}),
        agent("benchmark_engineer", {"commandment_path": "/work/c.md", "baseline_geomean_ms": 0.05, "num_test_cases": 15,
                                     "baseline_per_case": []}),
        agent("tech_lead:plan r1", {"stop": False, "reasoning": "堆在 scratch 里", "directions": [
            direction("r1_d0", "k 做模板参数", "compute", 2.0), direction("r1_d1", "xyz 搬进 LDS", "memory", 1.5),
            direction("r1_d2", "贴近 roofline 的分块", "memory", 3.0)]}),
        agent("eng r1_d0:compute", {"status": "done", "speedup_geomean": 3.1, "measurement_valid": True}),
        agent("eng r1_d1:memory", {"status": "done", "speedup_geomean": 1.6, "measurement_valid": True}),
        agent("verify r1_d0", '```json\n{"status": "verified", "correctness": "pass", "verified_geomean": 2.6}\n```'),
        agent("verify r1_d1", {"status": "verified", "correctness": "pass", "verified_geomean": 1.4}),
        agent("integrate r1", {"attempted": True, "conclusion": "improved", "best": {"geomean": 2.9}}),
        agent("commit r1", {"committed": True}),
        agent("tech_lead:memory r1", {"insights": ["k 做成模板参数以后，堆留在寄存器里"], "ledger": [
            {"direction": "r1_d0", "verdict": "confirmed"}, {"direction": "r1_d1", "verdict": "partial"}]}),
        agent("tech_lead:plan r2", {"stop": False, "reasoning": "包装层", "directions": [
            direction("r2_d0", "去掉多余的 contiguous", "host_runtime", 1.2)]}),
        agent("eng r2_d0:host_runtime", {"status": "done", "speedup_geomean": 3.0, "measurement_valid": True}),
        agent("verify r2_d0", {"status": "verified", "correctness": "pass", "verified_geomean": 2.95}),
        agent("tech_lead:memory r2", {"insights": ["k 做成模板参数以后，堆留在寄存器里", "包装层省不出 2%"],
                                      "ledger": [{"direction": "r2_d0", "verdict": "dead_end"}],
                                      "suggest_next": "consider stopping"}),
        agent("tech_lead:report", {"final_speedup_geomean": 2.9, "rounds": 2, "budget_used": 3,
                                   "report_path": "r.md", "final_patch": "f.diff"}),
        agent("director:validate", {"director_verified_speedup_geomean": 2.8, "validation_status": "accepted",
                                    "correctness": "pass", "timing_basis": "not_applicable",
                                    "per_case": [{"name": "shape_0_standard", "baseline_ms": 0.02, "optimized_ms": 0.01,
                                                  "speedup": 2.0}]}),
    ]


def make_work(root: Path, agents=None, *, budget=3, trace=True, validation=True) -> Path:
    """编一个跑完的工作目录：GEAK/exp 下的评测目录和运行轨迹，外加 Run 写的 run.json。"""
    work = root / "knn-budget3"
    eval_dir = work / "GEAK" / "exp" / TEAM / "knn"
    (eval_dir / "round_1" / "engineer_0").mkdir(parents=True)
    (eval_dir / "round_1" / "engineer_0" / "worker_result.json").write_text(json.dumps(
        {"engineer_id": "r1_d0", "specialty": "compute", "strategy": "k 做模板参数", "speedup_geomean": 3.1,
         "status": "done", "measurement_valid": True}), encoding="utf-8")
    (eval_dir / "final_patch.diff").write_text("diff --git a/src/knn_cuda.hip b/src/knn_cuda.hip\n", encoding="utf-8")
    if validation:
        (eval_dir / "director_validation.json").write_text(json.dumps(
            {"director_verified_speedup_geomean": 2.8, "validation_status": "accepted", "correctness": "pass"}),
            encoding="utf-8")
    if trace:
        (work / "GEAK" / "exp" / "geak_trace_run1.json").write_text(json.dumps(
            {"schema": "geak.trace/1", "run": {"status": "complete", "elapsed_ms_est": 5_400_000},
             "agents": trace_agents() if agents is None else agents}, ensure_ascii=False), encoding="utf-8")
    (work / "run.json").write_text(json.dumps({"budget": budget}), encoding="utf-8")
    return work


@pytest.fixture
def no_docker(monkeypatch):
    monkeypatch.setattr(geak.shutil, "which", lambda name: None)
    monkeypatch.setattr(geak, "_inside_container", lambda: False)


# ---------------------------------------------------------------- 挑战：一轮的收尾

def wrong_winner_by_claim(results, best, min_improve=0.02):
    counted = [r for r in results if r["status"] == "verified" and r["correctness"] == "pass" and r["verified"] > 1.0]
    winner = max(counted, key=lambda r: r["claimed"], default=None)
    return winner, winner is not None and winner["verified"] > best * (1 + min_improve)


def wrong_no_correctness(results, best, min_improve=0.02):
    counted = [r for r in results if r["status"] in ("verified", "correctness_failed") and r["verified"] > 1.0]
    winner = max(counted, key=lambda r: r["verified"], default=None)
    return winner, winner is not None and winner["verified"] > best * (1 + min_improve)


def wrong_floor(results, best, min_improve=0.02):
    counted = [r for r in results if r["status"] == "verified" and r["correctness"] == "pass" and r["verified"] >= 1.0]
    winner = max(counted, key=lambda r: r["verified"], default=None)
    return winner, winner is not None and winner["verified"] > best * (1 + min_improve)


def wrong_against_start(results, best, min_improve=0.02):
    winner, _ = geak.settle(results, best, min_improve)
    return winner, winner is not None and winner["verified"] > 1 + min_improve


def wrong_no_margin(results, best, min_improve=0.02):
    winner, _ = geak.settle(results, best, min_improve)
    return winner, winner is not None and winner["verified"] > best


def todo(results, best, min_improve=0.02):
    counted = [r for r in results if ...]
    winner = ...
    commit = ...
    return winner, commit


@pytest.mark.parametrize("fn, passed", [
    (geak.settle, 8), (todo, 0), (wrong_winner_by_claim, 7), (wrong_no_correctness, 7), (wrong_floor, 7),
    (wrong_against_start, 6), (wrong_no_margin, 7)])
def test_check_settle_counts_each_plausible_mistake(fn, passed, capsys):
    report = geak.check_settle(fn)
    assert (report.passed, report.total) == (passed, 8)
    if passed == 0:
        assert "换不换要交 True 或 False，你交了 Ellipsis" in capsys.readouterr().out


def test_check_settle_explains_the_first_wrong_decision(capsys):
    geak.check_settle(wrong_winner_by_claim)
    out = capsys.readouterr().out
    assert "✗ d0 自报 3.0×" in out and "赢家应该是 d1，你挑了 d0" in out
    geak.check_settle(wrong_no_margin)
    assert "应该不换，你的收尾换上了" in capsys.readouterr().out
    geak.check_settle(lambda results, best: 1 / 0)
    assert "出错：ZeroDivisionError" in capsys.readouterr().out
    with pytest.raises(TypeError):
        geak.check_settle("settle")


# ---------------------------------------------------------------- 读一次运行

def test_load_rebuilds_each_round_from_the_trace(tmp_path):
    result = geak.load(make_work(tmp_path))
    first, second = result.rounds
    rows = {row["id"]: row for row in first["tried"]}
    assert rows["r1_d0"]["verify"]["verified_geomean"] == 2.6  # 包在 ```json 里的文本也认
    assert rows["r1_d2"]["dispatched"] is False and rows["r1_d2"]["verdict"].startswith("没派")
    assert [rows[key]["verdict"] for key in ("r1_d0", "r1_d1")] == ["通过了，不是最快"] * 2
    assert (first["winner"], first["winner_speedup"], first["committed"]) == ("integrated", 2.9, True)
    assert second["best_before"] == 2.9 and second["winner"] == "r2_d0"
    assert second["committed"] is False and second["tried"][0]["verdict"] == "最快，没比累计最优快 2%"
    assert result.dispatched == 3 and result.budget == 3 and result.stopped_by == "budget"
    assert result.ready and result.geak_speedup == 2.8
    assert result.setup["device_target"] == "unknown"
    totals = result.totals()
    assert totals["agents"] == 17 and totals["calls"] == 34 and totals["cost_usd"] == pytest.approx(0.85)


def test_table_puts_the_rule_next_to_what_the_tech_lead_wrote(tmp_path):
    table = geak.load(make_work(tmp_path)).table()
    assert list(table["方向"]) == ["r1_d0「k 做模板参数」", "r1_d1「xyz 搬进 LDS」", "r1_d2「贴近 roofline 的分块」",
                                 "integrated（Integrator 合并）", "r2_d0「去掉多余的 contiguous」"]
    assert list(table["TechLead 写进台账的"]) == ["确认", "部分", "—", "—", "死路"]
    assert list(table["工程师自报"])[:2] == ["3.1×", "1.6×"] and list(table["verify 重测"])[0] == "2.6×（verified，pass）"
    assert list(table["结论（按规则推）"])[3] == "换上了"


def test_replay_checks_the_readers_settle_against_what_geak_did(tmp_path, capsys):
    result = geak.load(make_work(tmp_path))
    capsys.readouterr()
    assert result.replay(geak.settle) == 2
    assert "✓ 第 1 轮（之前累计 1×）：GEAK 换上 integrated；你的收尾 换上 integrated" in capsys.readouterr().out
    assert result.replay(wrong_no_margin) == 1
    assert "✗ 第 2 轮" in capsys.readouterr().out
    assert result.replay(todo) == 0


def test_stop_reasons_follow_the_lane(tmp_path):
    agents = trace_agents()
    stop = agent("tech_lead:plan r3", {"stop": True, "reasoning": "够了", "directions": []})
    filtered = agent("tech_lead:replan r3#1", {"stop": False, "directions": [direction("r3_d0", "到 90% 峰值", "memory", 2)]})
    cases = {"tech_lead_stop": [stop], "filtered": [filtered]}
    for reason, extra in cases.items():
        work = make_work(tmp_path / reason, agents[:-2] + extra + agents[-2:], budget=6)
        result = geak.load(work)
        assert result.stopped_by == reason
    no_gain = [item for item in agents if item["label"] != "commit r1"]  # 两轮都没换上
    assert geak.load(make_work(tmp_path / "no_gain", no_gain, budget=6)).stopped_by == "no_improve"


def test_load_reads_what_there_is_while_running(tmp_path, capsys):
    agents = trace_agents()[:7] + [agent("verify r1_d1", None, status="running_or_incomplete")]
    result = geak.load(make_work(tmp_path, agents, validation=False))
    (round_,) = result.rounds
    assert round_["committed"] is None and result.stopped_by is None and not result.ready
    assert [row["verdict"] for row in round_["tried"]][:2] == ["最快，这一轮还没跑完", "没有 verify 的结果，这一轮还没跑完"]
    assert "在跑" in capsys.readouterr().out
    capsys.readouterr()
    assert result.replay(geak.settle) == 0
    assert "没有可核对的轮" in capsys.readouterr().out


def test_without_a_trace_only_the_engineers_claims_are_read(tmp_path):
    result = geak.load(make_work(tmp_path, trace=False))
    (row,) = result.rounds[0]["tried"]
    assert row["engineer"]["speedup_geomean"] == 3.1 and row["verdict"].startswith("—：没有运行轨迹")
    assert result.ready  # Director 的结论和 final_patch.diff 在评测目录里


def test_load_accepts_the_eval_dir_and_reports_an_empty_run(tmp_path, capsys):
    work = make_work(tmp_path)
    assert geak.load(work / "GEAK" / "exp" / TEAM / "knn").rounds
    empty = geak.load(tmp_path / "nothing")
    assert not empty.rounds and not empty.ready and "没有读到" in capsys.readouterr().out
    assert empty.table().empty
    empty.notes()
    assert "还没有读到 TechLead 写的记忆" in capsys.readouterr().out


# ---------------------------------------------------------------- 和 3-11 的团队比

def test_compare_fills_the_run_column_from_the_trace(tmp_path, capsys):
    table = geak.compare(geak.load(make_work(tmp_path)))
    column = dict(zip(table["环节"], table["这次 GEAK 运行"]))
    assert column["预算"] == "派了 3 个方向（预算 3）"
    assert column["换上的门槛"] == "换上 1 次：第 1 轮 integrated（2.9×）"
    assert column["最后一关"] == "Director 2.8×（accepted），TechLead 报 2.9×"
    assert column["停"] == "预算用完" and column["记忆"] == "黑板 2 条，台账 3 行"
    assert "r1_d0 自报 3.1× → 重测 2.6×" in column["谁量、和谁比"]
    team = dict(zip(table["环节"], table["你的团队（3-11）"]))
    assert team["预算"] == "6 个方向（每派一个算 1）" and "配对测 30 对" in team["谁量、和谁比"]
    capsys.readouterr()
    empty = geak.compare(None)
    assert set(empty["这次 GEAK 运行"]) == {"—"} and "还没有读到 GEAK 的运行" in capsys.readouterr().out


# ---------------------------------------------------------------- 剖析：引的源码

def test_anatomy_checks_each_quote_against_a_checkout(tmp_path):
    for step in geak._ANATOMY:
        for file, line, quote in step.where:
            path = tmp_path / file
            path.parent.mkdir(parents=True, exist_ok=True)
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
            lines += [""] * (line - len(lines))
            lines[line - 1] = "  " + quote + "  "
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = geak.anatomy(tmp_path)
    assert set(table["核对"]) == {"✓"} and len(table) == len(geak._ANATOMY)
    lane = tmp_path / "kernel_workflow" / "kernel_lane.js"
    lane.write_text(lane.read_text(encoding="utf-8").replace("cumulative * (1 + MIN_IMPROVE)", "cumulative"),
                    encoding="utf-8")  # 版本变了：换不换那一行对不上
    checked = geak.anatomy(tmp_path)
    assert dict(zip(checked["环节"], checked["核对"]))["换不换"] == "✗ kernel_lane.js:3234"
    assert list(checked["核对"]).count("✓") == len(geak._ANATOMY) - 1
    assert "核对" not in geak.anatomy().columns


@pytest.mark.skipif(not os.environ.get("HG_TEST_GEAK_CHECKOUT"), reason="设 HG_TEST_GEAK_CHECKOUT 指向 GEAK v4.3.0 的源码再跑")
def test_anatomy_quotes_match_geak_v4_3_0():
    assert set(geak.anatomy(os.environ["HG_TEST_GEAK_CHECKOUT"])["核对"]) == {"✓"}


# ---------------------------------------------------------------- 一次运行：只在容器里启动，Key 只经过环境变量

def test_run_writes_a_container_script_and_a_keyless_command(tmp_path, monkeypatch):
    monkeypatch.setattr(geak.shutil, "which", lambda name: "/usr/bin/docker")
    run = geak.Run(budget=2, root=tmp_path, model="claude-opus-4-8")
    script = (run.dir / "run.sh").read_text(encoding="utf-8")
    assert "git clone --depth 1 --branch v4.3.0 https://github.com/AMD-AGI/GEAK.git" in script
    assert "bash -s 2.1.310" in script and "GEAK_SKIP_BOOTSTRAP=1" in script
    assert ("IS_SANDBOX=1 timeout --kill-after=120 180m claude -p" in script
            and "examples/tasks/knn, budget 2, gpu_ids 0" in script and "--model claude-opus-4-8" in script)
    assert "@@" not in script and "geak_trace_collector.py" in script and "--any-run" in script
    subprocess.run(["bash", "-n", str(run.dir / "run.sh")], check=True)  # 模板拼出来的脚本语法要对
    command = run.command()
    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--device") + 1] == "/dev/kfd" and f"{run.dir}:/work" in command
    assert "--privileged" not in command and "ANTHROPIC_API_KEY" in command and command[-2:] == ["bash", "/work/run.sh"]
    assert run.state == "not_started" and "docker 新开一个容器" in repr(run)
    assert geak.Run(budget=2, root=tmp_path).dir == run.dir  # 同一个名字就是同一次运行


@pytest.mark.parametrize("kwargs", [{"budget": 0}, {"budget": True}, {"hours": 30}, {"name": "Bad Name"},
                                    {"engine": "podman"}, {"model": "two words"}, {"image": "a b"}])
def test_run_rejects_bad_settings(tmp_path, kwargs):
    with pytest.raises(ValueError):
        geak.Run(root=tmp_path, **kwargs)


def test_start_refuses_without_a_container(tmp_path, no_docker, capsys):
    run = geak.Run(root=tmp_path)
    assert run.engine is None and run.start(KEY) is False
    assert "不在宿主机上直接启动" in capsys.readouterr().out and run.state == "not_started"
    here = geak.Run(root=tmp_path, name="here", engine="here")
    assert here.start(KEY) is False and "不是容器" in capsys.readouterr().out


def test_start_refuses_when_docker_is_not_usable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(geak.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(geak, "_docker", lambda: (None, "docker info 失败"))
    assert geak.Run(root=tmp_path).start(KEY) is False
    assert "docker 用不了：docker info 失败" in capsys.readouterr().out


class FakePopen:
    seen = []

    def __init__(self, argv, **kwargs):
        self.pid = 4242
        FakePopen.seen.append((argv, kwargs))


def test_start_hands_the_key_to_the_container_only_through_the_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(geak.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(geak, "_docker", lambda: ("27.3.1", None))
    monkeypatch.setattr(geak.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "should-not-leak")
    FakePopen.seen.clear()
    run = geak.Run(root=tmp_path)
    assert run.start(KEY) is True
    (argv, kwargs), = FakePopen.seen
    assert KEY not in " ".join(argv) and argv[argv.index("ANTHROPIC_API_KEY") - 1] == "-e"
    assert kwargs["env"]["ANTHROPIC_API_KEY"] == KEY and "ANTHROPIC_AUTH_TOKEN" not in kwargs["env"]
    assert kwargs["start_new_session"] is True and kwargs["env"]["HOST_UID"] == str(os.getuid())
    for path in run.dir.rglob("*"):
        assert not path.is_file() or KEY not in path.read_text(encoding="utf-8", errors="replace")
    launch = json.loads((run.logs / "launch.json").read_text(encoding="utf-8"))
    assert launch["engine"] == "docker" and launch["container"] == "hello-gpu-geak-knn-budget2"
    assert run.state == "stopped"  # 假的进程不在：启动过、没有退出码
    assert run.start(KEY) is False and len(FakePopen.seen) == 1  # 已经启动过：不再启动


def test_start_through_a_gateway_and_with_an_empty_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(geak.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(geak, "_docker", lambda: ("27.3.1", None))
    monkeypatch.setattr(geak.subprocess, "Popen", FakePopen)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    FakePopen.seen.clear()
    with pytest.raises(ValueError):
        geak.Run(root=tmp_path, name="plain").start(KEY, base_url="http://gateway.example.com")
    gateway = geak.Run(root=tmp_path, name="gateway")
    assert gateway.start(KEY, base_url="https://gateway.example.com/") is True
    (argv, kwargs), = FakePopen.seen
    assert "ANTHROPIC_AUTH_TOKEN" in argv and "ANTHROPIC_BASE_URL" in argv and "ANTHROPIC_API_KEY" not in argv
    assert kwargs["env"]["ANTHROPIC_BASE_URL"] == "https://gateway.example.com"
    monkeypatch.setattr("getpass.getpass", lambda prompt: "  ")
    assert geak.Run(root=tmp_path, name="empty").start() is False
    assert "没有 Key：这次不启动 GEAK" in capsys.readouterr().out and len(FakePopen.seen) == 1


def test_status_reads_the_steps_and_the_trace(tmp_path, capsys):
    run = geak.Run(root=tmp_path, name="knn-budget3", budget=3)
    make_work(tmp_path, trace_agents()[:9])
    run.logs.mkdir(parents=True, exist_ok=True)
    (run.logs / "steps.log").write_text("2026-11-30T10:00:00Z 检查 GPU\n2026-11-30T11:15:00Z 开跑：kernel_workflow\n",
                                        encoding="utf-8")
    (run.logs / "launch.json").write_text(json.dumps({"engine": "docker", "pid": os.getpid(), "container": "x"}),
                                          encoding="utf-8")
    info = run.status()
    assert info["state"] == "stopped" and info["round"] == 1 and info["dispatched"] == 2
    assert info["last"] == "integrate r1" and "GEAK：第 1 轮，派了 2 个方向" in capsys.readouterr().out
    (run.logs / "exit_code").write_text("124\n", encoding="utf-8")
    assert run.status()["state"] == "failed"
    (run.logs / "exit_code").write_text("0\n", encoding="utf-8")
    assert run.state == "finished" and "1 小时 15 分钟" in (run.status() and capsys.readouterr().out)


def test_sandbox_prefers_docker_and_only_runs_here_inside_a_container(monkeypatch, capsys):
    monkeypatch.setattr(geak, "_docker", lambda: (None, "没装 docker（找不到 docker 命令）"))
    monkeypatch.setattr(geak, "_inside_container", lambda: True)
    box = geak.sandbox()
    assert box.engine is None and box.inside and 'engine="here"' in capsys.readouterr().out
    monkeypatch.setattr(geak, "_inside_container", lambda: False)
    geak.sandbox()
    assert "不在宿主机上直接以跳过权限的方式运行 GEAK" in capsys.readouterr().out
    monkeypatch.setattr(geak, "_docker", lambda: ("27.3.1", None))
    monkeypatch.setattr(geak, "_image_present", lambda image: False)
    box = geak.sandbox()
    assert box.engine == "docker" and "第一次启动先拉取" in capsys.readouterr().out


# ---------------------------------------------------------------- 复测：读容器交回的数、交成绩

def measured(*, start=0.08, final=0.04, wrong=None, extra=False):
    cases = []
    for index in range(5):
        for layout in ("standard", "transposed", "self_query"):
            name = f"shape_{index}_{layout}"
            ok = name != wrong
            cases.append({"name": name, "B": 2, "N": 64, "M": 16, "k": 3, "layout": layout, "extra": False,
                          "start_ok": True, "final_ok": ok, "problem": None if ok else "最终版本：下标越界",
                          "start_ms": start if ok else None, "final_ms": final if ok else None})
    if extra:
        cases.append({"name": "extra_0_standard", "B": 2, "N": 2048, "M": 128, "k": 32, "layout": "standard",
                      "extra": True, "start_ok": True, "final_ok": False, "problem": "最终版本：下标越界",
                      "start_ms": None, "final_ms": None})
    return {"version": 1, "pairs": 30, "inner": 20, "device": {"name": "AMD Radeon RX 9070 XT", "gfx": "gfx1201"},
            "torch": "2.15.0", "cases": cases, "error": None}


def fake_container(data, calls):
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        repro = Path(argv[argv.index("-v") + 1].split(":/work")[0]) / "repro" if argv[0] == "docker" else Path(argv[1]).parent
        (repro / "exit_code").write_text("0\n", encoding="utf-8")
        (repro / "result.json").write_text(json.dumps(data), encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)
    return run


def test_reproduce_runs_in_a_container_and_scores_with_the_outline(tmp_path, monkeypatch, capsys):
    result = geak.load(make_work(tmp_path))
    calls = []
    monkeypatch.setattr(subprocess, "run", fake_container(measured(extra=True), calls))
    rep = geak.reproduce(result, engine="docker", extra=[(2, 2048, 128, 32)])
    (argv, kwargs), = calls
    assert argv[:3] == ["docker", "run", "--rm"] and "/dev/kfd" in argv and argv[-1] == "/work/repro/run.sh"
    script = (result.work / "repro" / "run.sh").read_text(encoding="utf-8")
    assert "git apply" in script and "--pairs 30 --inner 20 --extra 2,2048,128,32" in script and "@@" not in script
    subprocess.check_call(["bash", "-n", str(result.work / "repro" / "run.sh")])  # subprocess.run 换成了假的容器
    assert (result.work / "repro" / "geak_measure.py").read_text(encoding="utf-8") == (
        Path(geak.__file__).with_name("geak_measure.py").read_text(encoding="utf-8"))
    assert rep.ok and "加的形状校验没过 3 个" not in repr(rep) and "加的形状校验没过 1 个" in repr(rep)
    metrics = rep.metrics()
    assert metrics == pytest.approx({"start_ms": 0.08, "median_ms": 0.04, "speedup": 2.0, "geak_speedup": 2.8})
    credential = {"checks": {"passed": 8, "total": 8}, "metrics": metrics}
    assert stars.evaluate(RULES, credential) == [True, True, False]  # 复测 2.0 是 Director 报的 2.8 的 71%
    assert list(rep.table()["Director 报的"])[0] == "2×" and "你复测的 ÷ Director 报的 = 0.71" in capsys.readouterr().out


def test_reproduce_gives_no_metrics_when_a_case_is_wrong_or_nothing_ran(tmp_path, monkeypatch, capsys):
    result = geak.load(make_work(tmp_path))
    monkeypatch.setattr(subprocess, "run", fake_container(measured(wrong="shape_3_transposed"), []))
    rep = geak.reproduce(result, engine="docker")
    assert not rep.ok and rep.metrics() == {} and "官方用例校验没过 1 个：shape_3_transposed" in repr(rep)
    capsys.readouterr()
    nothing = geak.reproduce(geak.load(tmp_path / "nothing"))
    assert nothing.metrics() == {} and "还没有 GEAK 交出的版本" in capsys.readouterr().out
    assert stars.evaluate(RULES, {"checks": {"passed": 8, "total": 8}, "metrics": {}}) == [True, False, False]


def test_reproduce_refuses_without_a_container_and_checks_extra_shapes(tmp_path, no_docker, capsys):
    result = geak.load(make_work(tmp_path))
    capsys.readouterr()
    assert geak.reproduce(result).data is None and "没有可用的容器" in capsys.readouterr().out
    for shape in [(2, 64, 16, 65), (2, 4096, 4096, 3), (0, 64, 16, 3), (2, 64, 16)]:
        with pytest.raises(ValueError):
            geak.reproduce(result, extra=[shape])


# ---------------------------------------------------------------- 复测脚本：CPU 上用假的 knn 真跑一遍

FAKE_KNN = """\
import torch


def knn(k, xyz, center_xyz=None, transposed=False):
    if center_xyz is None:
        center_xyz = xyz
    if transposed:
        xyz, center_xyz = xyz.transpose(2, 1).contiguous(), center_xyz.transpose(2, 1).contiguous()
    dist = ((center_xyz.double()[:, :, None, :] - xyz.double()[:, None, :, :]) ** 2).sum(-1)
    idx = dist.topk(k, dim=2, largest=LARGEST)[1]
    return idx.transpose(2, 1).contiguous().int()
"""


def task(root: Path, name: str, largest: bool) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "knn_wrapper.py").write_text(FAKE_KNN.replace("LARGEST", str(largest)), encoding="utf-8")
    return folder


def test_measure_script_checks_and_times_both_trees_on_cpu(tmp_path):
    pytest.importorskip("torch")
    script = Path(geak.__file__).with_name("geak_measure.py")
    out = tmp_path / "result.json"
    argv = [sys.executable, str(script), "--start", str(task(tmp_path, "start", False)), "--final",
            str(task(tmp_path, "final", False)), "--out", str(out), "--pairs", "3", "--inner", "1", "--device", "cpu",
            "--extra", "1,128,8,32"]
    subprocess.run(argv, check=True, capture_output=True, timeout=600)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["error"] is None and len(data["cases"]) == 18
    official = [case for case in data["cases"] if not case["extra"]]
    assert [case["name"] for case in official[:3]] == ["shape_0_standard", "shape_0_transposed", "shape_0_self_query"]
    assert all(case["start_ok"] and case["final_ok"] and case["start_ms"] > 0 and case["final_ms"] > 0 for case in official)
    assert all(case["start_ok"] and case["final_ok"] and case["start_ms"] is None for case in data["cases"][15:])
    argv[argv.index(str(tmp_path / "final"))] = str(task(tmp_path, "farthest", True))
    subprocess.run(argv, check=True, capture_output=True, timeout=600)
    wrong = json.loads(out.read_text(encoding="utf-8"))["cases"][0]
    assert wrong["start_ok"] and not wrong["final_ok"] and wrong["problem"].startswith("最终版本：第 0 批第 0 个查询点")


def test_measure_script_reports_a_tree_that_does_not_load(tmp_path):
    pytest.importorskip("torch")
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "knn_wrapper.py").write_text("raise ImportError('hipcc 编译失败')\n", encoding="utf-8")
    out = tmp_path / "result.json"
    subprocess.run([sys.executable, str(Path(geak.__file__).with_name("geak_measure.py")), "--start",
                    str(task(tmp_path, "start", False)), "--final", str(broken), "--out", str(out), "--device", "cpu"],
                   check=True, capture_output=True, timeout=600)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["cases"] == [] and data["error"].startswith("GEAK 的最终版本加载失败") and "hipcc 编译失败" in data["error"]


def test_outline_rules_use_only_fields_that_reproduce_submits():
    names = {name for star in RULES if "ratio" in star["rule"] for name in star["rule"]["ratio"]}
    assert names == {"start_ms", "median_ms", "speedup", "geak_speedup"}
    assert [star["rule"].get("checksAll") for star in RULES] == [True, None, None]

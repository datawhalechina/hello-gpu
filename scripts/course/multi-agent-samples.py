"""3-11「多 Agent：分工、编排与记忆」关卡页探索二的样例：团队每次请求大模型带了多少字，同样这几个候选交给 2-13 的
单 Agent 时又带多少字，每次请求按「固定的说明、源码、测量、记忆」分成几段。存成 docs/trial/multi-agent/samples.json。

数出自这一关的参考运行（实验档案馆的条目写在 capture 的 entry 里，也存进 samples.json）：Notebook 在真卡上回放仓库里
录好的角色输出（bias_gelu，两条路线），编排器量起点、验证每个方向，每次请求的系统提示和输入都是它那一次真拼出来的（测量是真卡上的数，角色的回复照录）。
跑 Notebook 时记下了每次请求的输入（capture），本脚本只按段切开、数字数：数法同 Notebook 的 team.context()
（multiagent._chars：请求正文里 messages 的 JSON，不转义中文）；单 Agent 的对话照 multiagent._solo_sizes 摆。脚本核对
团队每次请求的总数等于那一次记下的、单 Agent 的总数等于那一次 _solo_sizes 算的；单测再核对它们和档案条目里
team.context() 打印的表一样。

capture 是一个 JSON 文件：{"entry": 档案条目的 id, "routes": {"hip": 路线, "triton": 路线}}，每条路线是参考运行里
bias_gelu 团队（HIP 是 team，Triton 是 team_triton）的这几样：start（起点的源码）、pairs、requests（team.requests）、
asked（按先后每次请求的 role、round、key、system、user，verified 是请求时已经验证过几个候选）、trials（team._trials：
prompt、note、source、observation）、solo（multiagent._solo_sizes(team)）。

用法（不要 GPU；要 notebooks/common 的依赖：PyTorch、pandas）：

    PYTHONPATH=notebooks/common/src python scripts/course/multi-agent-samples.py --run <capture.json>

录好的角色输出、hello_gpu.multiagent 拼请求的写法、2-13 的系统提示和工具说明改了，在真卡上重跑 Notebook、换档案条目，
再用那一次的 capture 重新运行本脚本。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/trial/multi-agent/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import agentlab as A  # noqa: E402
from hello_gpu import multiagent as M  # noqa: E402

#: 段的种类：页面上按这几种上色。fixed 是系统提示、工具说明、任务和约定这类每次都一样的；source 是源码；measure 是测量
#: 和观察；memory 是洞察黑板、假设台账、经验卡片、前几个候选的思路；other 是 JSON 的括号和字段名。
KINDS = ("fixed", "source", "measure", "memory", "other")


def escaped(text: str) -> int:
    """一段文字写进 JSON 字符串以后占几个字符（不算两边的引号），同 multiagent._chars 的数法。"""
    return len(json.dumps(text, ensure_ascii=False)) - 2


def split_lines(text: str, cuts: list[tuple[int, str, str]]) -> list[dict]:
    """按行切开一段请求输入：cuts 是 (从第几行起, 种类, 名字)，按行号排好。每段带上它后面的换行。"""
    lines = text.split("\n")
    parts = []
    for number, (begin, kind, label) in enumerate(cuts):
        end = cuts[number + 1][0] if number + 1 < len(cuts) else len(lines)
        if end <= begin:
            continue
        chunk = "\n".join(lines[begin:end]) + ("\n" if end < len(lines) else "")
        parts.append({"kind": kind, "label": label, "chars": escaped(chunk)})
    return parts


def first(lines: list[str], prefix: str, start: int = 0) -> int | None:
    return next((number for number in range(start, len(lines)) if lines[number].startswith(prefix)), None)


def fence_end(lines: list[str], start: int) -> int:
    """从 start 往后，第二个 ``` 那一行的下一行（源码段的结尾）。"""
    opened = first(lines, "```", start)
    closed = first(lines, "```", opened + 1)
    return closed + 1


def plan_parts(user: str) -> list[dict]:
    """技术负责人定方向的输入（multiagent.Team._plan_brief）：任务和约定、当前版本的源码、测量和预算、经验卡片、黑板、台账。"""
    lines = user.split("\n")
    code = first(lines, "当前版本（")
    measured = fence_end(lines, code)
    cards = first(lines, "经验卡片")
    board = first(lines, "洞察黑板：")
    ledger = first(lines, "假设台账：")
    cuts = [(0, "fixed", "任务和约定"), (code, "source", "当前版本的源码"), (measured, "measure", "测量和预算")]
    if cards is not None:
        cuts.append((cards, "memory", "经验卡片"))
    cuts += [(board, "memory", "洞察黑板"), (ledger, "memory", "假设台账")]
    return split_lines(user, cuts)


def implement_parts(user: str) -> list[dict]:
    """工程师的输入（_implement_brief）：方向、约定、当前版本的源码、黑板。"""
    lines = user.split("\n")
    contract = first(lines, "源码的约定：")
    code = first(lines, "当前版本的源码：")
    cuts = [(0, "memory", "方向"), (contract, "fixed", "源码的约定"), (code, "source", "当前版本的源码")]
    board = first(lines, "洞察黑板")
    if board is not None:
        cuts.append((board, "memory", "洞察黑板"))
    return split_lines(user, cuts)


def remember_parts(user: str) -> list[dict]:
    """技术负责人写记忆的输入（_remember_brief）：这一轮的结果、黑板、之前几轮的台账。"""
    lines = user.split("\n")
    return split_lines(user, [(0, "measure", "这一轮的结果"), (first(lines, "现在的洞察黑板："), "memory", "洞察黑板"),
                              (first(lines, "之前几轮的台账："), "memory", "之前几轮的台账")])


PARTS = {"plan": plan_parts, "implement": implement_parts, "remember": remember_parts}
SYSTEM_LABELS = {"plan": "系统提示", "implement": "系统提示", "remember": "系统提示"}


def with_other(parts: list[dict], total: int) -> list[dict]:
    """补上 JSON 的括号和字段名，几段加起来正好是总数。"""
    rest = total - sum(part["chars"] for part in parts)
    if rest < 0:
        raise SystemExit(f"切出来的几段（{sum(part['chars'] for part in parts)} 字）比总数（{total} 字）还多：切法不对")
    return parts + [{"kind": "other", "label": "JSON 的括号和字段名", "chars": rest}]


def team_requests(requests: list[dict], asked: list[dict]) -> list[dict]:
    rows = []
    for item, request in zip(asked, requests, strict=True):
        assert (item["role"], item["round"]) == (request["role"], request["round"])
        system, user = item["system"], item["user"]
        total = M._chars([{"role": "system", "content": system}, {"role": "user", "content": user}])
        if total != request["chars"]:
            raise SystemExit(f"第 {item['round']} 轮 {item['role']} 的请求：记下的输入数出来 {total} 字，那一次记的是 {request['chars']} 字")
        parts = with_other([{"kind": "fixed", "label": SYSTEM_LABELS[item["role"]], "chars": escaped(system)}]
                           + PARTS[item["role"]](user), total)
        rows.append({"role": item["role"], "round": item["round"], "key": item["key"], "verified": item["verified"],
                     "chars": total, "parts": parts})
    return rows


class Recorded:
    """参考运行里记下的团队：单 Agent 的对话要的几样（同 multiagent._solo_sizes 读的 tools、start、pairs、_trials）。"""

    def __init__(self, route: str, captured: dict):
        self.tools = A.Toolbox(route, op="bias_gelu", device="cpu")  # 只用它的约定、工具说明和 2-13 的系统提示
        self.start, self.pairs, self._trials = captured["start"], captured["pairs"], captured["trials"]


def solo_requests(team: Recorded, recorded: list[int]) -> list[dict]:
    """同样这几个候选交给 2-13 的单 Agent：照 multiagent._solo_sizes 摆对话，每次请求分段；总数要和它算的一样，
    也要和参考运行那一次算的（recorded）一样。"""
    tools = team.tools
    loop = A.Loop(tools, start=team.start, pairs=team.pairs)
    schemas = ([schema for schema in tools.schemas() if schema["function"]["name"] in A._LOOP_TOOLS]
               + [A._propose_schema(tools)])
    system = A._loop_prompt(loop)
    user = f"当前版本（起点）的源码：\n```\n{team.start}```\n它在七种形状上都对。开始吧。"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    head = [{"kind": "fixed", "label": "系统提示", "chars": escaped(system)},
            {"kind": "fixed", "label": "工具说明", "chars": len(json.dumps(schemas, ensure_ascii=False))},
            {"kind": "source", "label": "起点的源码", "chars": escaped(user)}]
    rows = [{"candidates": 0, "chars": M._chars(messages, schemas), "parts": with_other(head, M._chars(messages, schemas))}]
    added: list[dict] = []
    trials = [item for item in team._trials if item["source"].strip()]
    for number, trial in enumerate(trials, 1):
        seen = {key: value for key, value in trial["observation"].items() if key not in ("round", "key", "title", "expected_gain")}
        seen = {"tool": "propose", "candidate": number} | {key: value for key, value in seen.items() if key != "tool"}
        arguments = json.dumps({"source": trial["source"], "note": trial["note"]}, ensure_ascii=False)
        call = {"id": f"call_{number}", "type": "function", "function": {"name": "propose", "arguments": arguments}}
        observation = json.dumps(seen, ensure_ascii=False)
        messages += [{"role": "assistant", "content": trial["prompt"], "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": call["id"], "content": observation}]
        added += [{"kind": "memory", "label": f"候选 {number} 的思路", "chars": escaped(trial["prompt"])},
                  {"kind": "source", "label": f"候选 {number} 的源码", "chars": escaped(arguments)},
                  {"kind": "measure", "label": f"候选 {number} 的观察", "chars": escaped(observation)}]
        total = M._chars(messages, schemas)
        rows.append({"candidates": number, "chars": total, "parts": with_other(head + added, total)})
    expected = M._solo_sizes(team)
    if [row["chars"] for row in rows] != expected:
        raise SystemExit(f"单 Agent 的字数和 multiagent._solo_sizes 对不上：{[row['chars'] for row in rows]} ≠ {expected}")
    if expected != recorded:
        raise SystemExit(f"单 Agent 的字数和参考运行那一次算的对不上：{expected} ≠ {recorded}")
    return rows


def route_samples(route: str, captured: dict) -> dict:
    return {"team": team_requests(captured["requests"], captured["asked"]),
            "solo": solo_requests(Recorded(route, captured), captured["solo"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="3-11 探索二的字数：从参考运行记下的请求生成 samples.json")
    parser.add_argument("--run", type=Path, required=True, help="参考运行记下的请求（capture，格式见文件开头）")
    capture = json.loads(parser.parse_args().run.read_text(encoding="utf-8"))
    data = {
        "note": (f"参考运行（档案条目 {capture['entry']}）：Notebook 在真卡上回放录好的角色输出（bias_gelu，示意轨迹），"
                 "编排器量起点、验证每个方向，每次请求的输入是它那一次真拼出来的：测量是真卡上的数，角色的回复照录。"
                 "字数按请求正文里 messages（和 tools）的 JSON 数，同 Notebook 的 team.context()。"
                 "生成：scripts/course/multi-agent-samples.py --run。"),
        "entry": capture["entry"],
        "kinds": list(KINDS),
        "routes": {route: route_samples(route, capture["routes"][route]) for route in ("hip", "triton")},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for route, value in data["routes"].items():
        team = ", ".join(f"{row['role']}{row['round']}:{row['chars']}" for row in value["team"])
        solo = ", ".join(str(row["chars"]) for row in value["solo"])
        print(f"{route}：团队 {team}\n  单 Agent {solo}")
    print(f"写入 {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

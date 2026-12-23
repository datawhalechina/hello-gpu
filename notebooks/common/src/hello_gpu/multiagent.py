"""3-11 多 Agent：分工、编排与记忆（关卡 trial-multi-agent）的实验室接口。

把 2-13 的单 Agent 拆成几个角色，照 AMD GEAK v4 单 kernel 流程（kernel_workflow）的分工缩小成一张卡、一个进程能跑的版本：
技术负责人定方向、工程师写源码，这两个是大模型；验证和编排器是代码。谁先谁后、每轮派几个方向、预算还剩多少、换不换
当前版本、台账的结论、停不停，都写在 Python 里；大模型只在固定的几处交回固定格式的 JSON。

    team = Team(tools)               2-12 的工具箱（任务、路线）；起点同 2-13：七种形状都对，但还不够快
    team.round(script)               跑一轮：第一轮先量起点；技术负责人定方向，工程师写源码，验证，换不换，写记忆
    team.run(script)                 一轮一轮地跑，直到技术负责人说停、预算用完，或者连续 patience 轮没换上当前版本
    team.table()、team.notes()       假设台账（结论由编排器按验证的数写，教训由技术负责人写）、洞察黑板（每条指向台账里的证据）
    team.cards()                     黑板上有证据的结论存成经验卡片，Team(tools2, cards=...) 带到下一个任务
    team.context()                   每次请求大模型带了多少字，和同样这几个候选交给 2-13 的单 Agent 时比
    team.use(fn)、check_round(fn)    编排器的一轮换成读者写的；check_round 用六个编的样例核对它（不调用大模型、不用 GPU）
    team.finish()、team.metrics()    停下以后复测：新进程里最终版本和起点配对比，再过一遍七种形状；交成绩
    run_team(team, base_url=…, model=…)   让你自己的大模型当技术负责人和工程师；team.save(path) 存下来，recorded(ROUTE, path) 回放

script = recorded(ROUTE) 读仓库里录好的角色输出（docs/course/agent/teams/trial-multi-agent-<算子>-<路线>.json），
不调用大模型。验证就是 2-13 的裁决：七种形状校验，再和这一轮开始时的当前版本在一个进程里配对测 pairs 对，配对改进的
中位数超出噪声带才算收下；每次验证在一个新进程里跑（2-12 工具箱的工作进程）。这个模块自己不用 torch，torch 只在工作进程里用。
试炼场 Boss 的团队也用这一套（recorded(ROUTE, op="rms_norm", stage="trial-boss")）：那几份录好的输出不绑起点（start 是
null），团队从读者自己的版本开始。
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import zip_longest
import json
import math
from pathlib import Path
import re

from . import agentlab
from .agentlab import Observation, Toolbox

#: 关卡 id：轨迹文件、经验卡片、通关凭证都用它。
STAGE = "trial-multi-agent"
#: 录好的角色输出可以属于这几关：3-11，和用同一个团队的试炼场 Boss。
_STAGES = (STAGE, "trial-boss")
#: 录好的角色输出、经验卡片的格式版本。
VERSION = 1
#: 大模型的三处判断：技术负责人定方向（plan）、工程师写源码（implement）、技术负责人写记忆（remember）。
ROLES = ("plan", "implement", "remember")
_ROLE_NAMES = {"plan": "技术负责人 · 定方向", "implement": "工程师 · 写源码", "remember": "技术负责人 · 写记忆"}
#: 方向的 key：小写字母、数字和连字符。同一个改法用同一个 key，台账靠它认出「这个方向试过了」。
_KEY = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
#: 台账的「结论」列，编排器按验证的数写：换上了（这一轮的赢家）、快了没换上（收下了，但这一轮有更快的）、没快（配对改进
#: 没超出噪声带，或者更慢）、算错了（校验没过：在这个任务的形状上不成立）、没测成（编译不过、崩了、超时、没交源码……）。
VERDICTS = {"confirmed": "换上了", "partial": "快了，没换上", "no_gain": "没快", "wrong": "算错了", "untested": "没测成"}
#: 校验没过的这几种原因算「算错了」（同 2-12 校验的原因）；别的失败（编译、运行时出错、崩溃、超时）算「没测成」。
_WRONG = frozenset({"wrong_value", "not_finite", "out_of_bounds", "unwritten"})
#: 记忆和角色输出的上限，代码定的：黑板最多几条、每条多少字，教训每条多少字；方向的标题、说明，技术负责人的思路，
#: 工程师的说明各多少字。记忆不会越写越长。
_BOARD_LIMIT, _TEXT_LIMIT, _LESSON_LIMIT = 8, 160, 120
_TITLE_LIMIT, _PROMPT_LIMIT, _REASON_LIMIT, _NOTE_LIMIT = 24, 600, 600, 100
#: 回放时拿这些字段比较录制时和这一次的验证（示意轨迹只录了校验的结果；收不收看读者的卡）。
_STRUCTURAL = ("ok", "stage", "reason", "shape", "index", "passed", "total", "accepted")
#: 没测成时停在哪一步（工具箱的步骤，加上工程师没交源码）。
_STAGE_NAMES = agentlab._STAGE_NAMES | {"implement": "写源码"}

_PLAN_SYSTEM = (
    "你是 GPU kernel 优化团队的技术负责人。你不写源码，也不跑测量：编排器把测量、洞察黑板、假设台账和经验卡片交给你，"
    "你决定这一轮让工程师试哪几个方向，或者说停。\n"
    "每个方向只改一处，同一轮的几个方向互不重叠。台账里结论是「算错了」「没快」的方向不要再派；真要再试，换一个 key，"
    "并在 prompt 里写清这次为什么不一样。经验卡片来自别的任务，只能帮你多想到方向，不能当成这里的结论。收不收、换不换"
    "当前版本由验证和编排器按实测决定，不由你决定。\n"
    "只交回一个 JSON 对象，不要别的文字：\n"
    '{"stop": false, "reasoning": "为什么派这几个方向", "directions": [{"key": "小写字母、数字和连字符", '
    '"title": "十几个字以内", "expected": 0.3, "prompt": "交给工程师的说明：改哪里、怎么改、不要动什么"}]}\n'
    'expected 是你预计的配对改进（0.3 表示快 30%）。不再派方向时交回 {"stop": true, "reasoning": "为什么停"}。')
_IMPLEMENT_SYSTEM = (
    "你是 GPU kernel 优化团队的工程师。技术负责人派给你一个方向，你照它改当前版本的源码：只改这一处，其余一个字不动。"
    "你没有工具，改完由验证在真卡上校验、计时。\n"
    '只交回一个 JSON 对象，不要别的文字：{"source": "改好的完整源码", "note": "一句话：改了什么"}')
_REMEMBER_SYSTEM = (
    "你是 GPU kernel 优化团队的技术负责人，这一轮做完了。台账的「结论」列由编排器按验证的数写好了，你写两样：\n"
    "1. lessons：这一轮每个方向一句教训，key 照台账写；\n"
    f"2. insights：整理后的洞察黑板，能带到下一轮、下一个任务的结论，最多 {_BOARD_LIMIT} 条；每条用 keys 指向台账里支持"
    "它的行（哪一轮的都行），没有证据的结论不要写。\n"
    '只交回一个 JSON 对象，不要别的文字：{"lessons": {"key": "一句话"}, "insights": [{"text": "一句话结论", "keys": ["key"]}]}')


def _route_label(route: str) -> str:
    return agentlab._ROUTE_LABELS[route]


def _chars(messages: list[dict], tools: list[dict] | None = None) -> int:
    """一次请求正文里 messages（和 tools）有多少字：按 JSON 写出来（不转义中文）数字符。"""
    body = {"messages": messages} | ({"tools": tools} if tools else {})
    return len(json.dumps(body, ensure_ascii=False))


def _verdict_code(seen: Mapping, committed: bool) -> str:
    if seen.get("ok") is True:
        if committed:
            return "confirmed"
        return "partial" if seen.get("accepted") else "no_gain"
    return "wrong" if seen.get("reason") in _WRONG else "untested"


def _expected_text(expected) -> str:
    return "预期没写" if expected is None else f"预期 {agentlab._pct(expected)}"


def _facts(seen: Mapping) -> str:
    """一次验证的数，写成一句话：量出来的写配对改进和噪声带；没量成的写停在哪一步、什么原因。"""
    if seen.get("ok") is True:
        return f"配对改进 {agentlab._pct(seen['gain'])}，噪声带 ±{agentlab._pct(seen['noise'], sign=False)}"
    where = _STAGE_NAMES.get(seen.get("stage"), seen.get("stage") or "某一步")
    shape = f"，{seen['shape']}" if seen.get("shape") else ""
    return f"停在{where}（{seen.get('reason')}{shape}）"


def _json_object(text: str) -> dict | None:
    """从大模型的回复里取出一个 JSON 对象：允许包在 ``` 里，或者前后多了几句话。取不出来交回 None。"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z]*\s*|\s*```$", "", text)
    for candidate in (text, text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""):
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


# ---------------------------------------------------------------- 大模型交回的 JSON：编排器只读约定的字段

def _clean_plan(raw, width: int) -> tuple[dict, list[str]]:
    """技术负责人的计划 → {"stop", "reasoning", "directions"}，和编排器丢掉了什么、为什么。别的字段一概不读。"""
    if not isinstance(raw, Mapping):
        return {"stop": True, "reasoning": "（没交回计划，按停处理）", "directions": []}, ["没交回一个 JSON 对象"]
    reasoning = str(raw.get("reasoning") or "").strip()[:_REASON_LIMIT]
    if raw.get("stop") is True:
        return {"stop": True, "reasoning": reasoning or "（没写理由）", "directions": []}, []
    directions, problems = [], []
    items = raw.get("directions") if isinstance(raw.get("directions"), list) else []
    for item in items:
        key = item.get("key") if isinstance(item, Mapping) else None
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            problems.append(f"key {key!r} 不合格式（小写字母、数字和连字符，最多 32 个）")
            continue
        title, prompt, expected = item.get("title"), item.get("prompt"), item.get("expected")
        if key in {direction["key"] for direction in directions}:
            problems.append(f"{key} 派了两次")
        elif not isinstance(title, str) or not title.strip() or not isinstance(prompt, str) or not prompt.strip():
            problems.append(f"{key} 没写 title 或 prompt")
        else:
            number = (float(expected) if isinstance(expected, (int, float)) and not isinstance(expected, bool)
                      and math.isfinite(expected) else None)
            directions.append({"key": key, "title": title.strip()[:_TITLE_LIMIT], "expected": number,
                               "prompt": prompt.strip()[:_PROMPT_LIMIT]})
    if len(directions) > width:
        problems.append(f"派了 {len(directions)} 个方向，每轮最多 {width} 个：后面的不派")
        directions = directions[:width]
    if not directions:
        problems.append("没有能派的方向，按停处理")
        return {"stop": True, "reasoning": reasoning or "（没写理由）", "directions": []}, problems
    return {"stop": False, "reasoning": reasoning, "directions": directions}, problems


def _clean_draft(raw) -> dict:
    """工程师交回的 → {"source", "note"}；没交源码时 source 是空字符串。"""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("source"), str):
        return {"source": "", "note": "（没交回源码）"}
    note = raw.get("note") if isinstance(raw.get("note"), str) else ""
    return {"source": raw["source"], "note": note.strip()[:_NOTE_LIMIT]}


def _clean_memory(raw) -> tuple[dict[str, str], list[dict] | None, list[str]]:
    """技术负责人写的记忆 → (每个 key 一句教训, 新的黑板或 None, 问题)。黑板交回 None 时编排器保留原来的黑板。"""
    if not isinstance(raw, Mapping):
        return {}, None, ["没交回一个 JSON 对象：教训空着，黑板不变"]
    problems = []
    lessons = raw.get("lessons") if isinstance(raw.get("lessons"), Mapping) else {}
    lessons = {key: text.strip()[:_LESSON_LIMIT] for key, text in lessons.items()
               if isinstance(key, str) and isinstance(text, str) and text.strip()}
    if not isinstance(raw.get("insights"), list):
        return lessons, None, ["insights 不是列表：黑板不变"]
    board = []
    for item in raw["insights"]:
        text = item.get("text") if isinstance(item, Mapping) else None
        keys = item.get("keys") if isinstance(item, Mapping) else None
        if not isinstance(text, str) or not text.strip():
            problems.append("有一条没写 text")
            continue
        board.append({"text": text.strip()[:_TEXT_LIMIT],
                      "keys": [key for key in keys if isinstance(key, str)] if isinstance(keys, list) else []})
    if len(board) > _BOARD_LIMIT:
        problems.append(f"写了 {len(board)} 条，黑板最多 {_BOARD_LIMIT} 条：后面的没留")
        board = board[:_BOARD_LIMIT]
    return lessons, board, problems


# ---------------------------------------------------------------- 录好的角色输出

@dataclass
class Recording:
    """录好的角色输出，回放用：技术负责人每一轮的计划和记忆、工程师每个方向的源码，和录制时验证的结果。

    team.round(script)、team.run(script) 按轮次取录好的输出，验证在你的卡上重新做；不调用大模型，不需要 Key。
    同一份录好的输出可以给几个团队用（它不记位置）。start 是录制时的起点；None 表示录的时候不绑起点（试炼场 Boss：
    团队从读者自己的版本开始，工程师交的是录好的完整源码，不是在读者的版本上改的）。
    """

    route: str
    task: str
    start: str | None
    calls: list[dict]
    meta: dict = field(default_factory=dict)

    @property
    def cards_seen(self) -> list[str]:
        """录制时技术负责人看到的经验卡片（只有文字）。"""
        return list(self.meta.get("cards_seen") or [])

    def answer(self, role: str, number: int, key: str | None = None) -> dict | None:
        for call in self.calls:
            if call["role"] == role and call["round"] == number and (role != "implement" or call["key"] == key):
                return copy.deepcopy(call["output"])
        return None

    def seen(self, role: str, number: int, key: str | None = None) -> dict:
        """录制时看到的：implement 是那一次验证的结果（observation），remember 是当时各方向的结论（seen）。"""
        for call in self.calls:
            if call["role"] == role and call["round"] == number and (role != "implement" or call["key"] == key):
                return dict(call.get("observation" if role == "implement" else "seen") or {})
        return {}

    @property
    def label(self) -> str:
        return "示意" if self.meta.get("illustrative") else f"录制，{self.meta.get('model') or '模型没有写'}"

    def __repr__(self) -> str:
        counts = {role: sum(call["role"] == role for call in self.calls) for role in ROLES}
        rounds = max((call["round"] for call in self.calls), default=0)
        return (f"录好的角色输出（{self.label} · {_route_label(self.route)} · {self.task} · {rounds} 轮：计划 {counts['plan']} 次、"
                f"源码 {counts['implement']} 份、记忆 {counts['remember']} 次）")


def load(path: str | Path) -> dict:
    """读一份录好的角色输出（version 1）并检查格式；格式不对时抛 ValueError，写明哪里不对。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise ValueError(f"{path}：不是 version {VERSION} 的录好的角色输出")
    problems = []
    if data.get("stage") not in _STAGES:
        problems.append(f"stage 要是 {' 或 '.join(_STAGES)}")
    if data.get("task") not in agentlab._OPS:
        problems.append(f"task 要是 {'、'.join(agentlab._OPS)} 之一")
    if data.get("route") not in agentlab._ROUTES:
        problems.append('route 要是 "hip" 或 "triton"')
    if not isinstance(data.get("illustrative"), bool):
        problems.append("illustrative 要写 true 或 false")
    start = data.get("start")
    if start is not None and (not isinstance(start, str) or not start.strip()):
        problems.append("start 要是起点的源码（不绑起点时写 null）")
    seen_cards = data.get("cards_seen", [])
    if not isinstance(seen_cards, list) or any(not isinstance(text, str) for text in seen_cards):
        problems.append("cards_seen 要是字符串的列表")
    calls = data.get("calls")
    if not isinstance(calls, list) or not calls:
        problems.append("calls 至少要有一次调用")
        calls = []
    for number, call in enumerate(calls, 1):
        if (not isinstance(call, dict) or call.get("role") not in ROLES or isinstance(call.get("round"), bool)
                or not isinstance(call.get("round"), int) or call["round"] < 1 or not isinstance(call.get("output"), dict)):
            problems.append(f"第 {number} 次调用要有 role（{'、'.join(ROLES)}）、round（从 1 起）和 output（对象）")
        elif call["role"] == "implement" and (not isinstance(call.get("key"), str) or not _KEY.fullmatch(call["key"])
                                              or not isinstance(call["output"].get("source"), str)):
            problems.append(f"第 {number} 次调用是工程师：要写方向的 key 和 output.source")
        elif call["role"] == "plan" and not isinstance(call["output"].get("stop"), bool):
            problems.append(f"第 {number} 次调用是技术负责人定方向：output.stop 要写 true 或 false")
    if problems:
        raise ValueError(f"{path}：" + "；".join(problems))
    return data


def _recording_path(route: str, op: str, stage: str = STAGE) -> Path:
    """仓库里录好的角色输出：docs/course/agent/teams/<关卡>-<算子>-<路线>.json。格式和 2-12、2-13 的轨迹
    （docs/course/agent/trajectories/，一步一个工具调用）不同：一次调用一个角色，所以放在另一个目录。"""
    name = f"{stage}-{op}-{route}.json"
    for parent in Path(__file__).resolve().parents:
        path = parent / "docs" / "course" / "agent" / "teams" / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到录好的角色输出 {name}：请保留仓库的 docs/course/agent/teams/ 目录")


def recorded(route: str, path: str | Path | None = None, *, op: str = "bias_gelu", stage: str = STAGE) -> Recording:
    """读录好的角色输出。path 不写时读仓库里这一关、这个算子、这条路线的示意轨迹（docs/course/agent/teams/
    <关卡>-<算子>-<路线>.json。3-11：bias_gelu 是 2-13 的任务，rms_norm 是带着经验卡片做的下一个任务；试炼场 Boss
    的 stage 是 trial-boss，只有 rms_norm，不绑起点）；team.save(path) 存下的运行也能读。"""
    if route not in agentlab._ROUTES:
        raise ValueError('route 只能是 "hip" 或 "triton"')
    if op not in agentlab._OPS:
        raise ValueError(f"不认识的算子 {op!r}：只有 {'、'.join(agentlab._OPS)}")
    if stage not in _STAGES:
        raise ValueError(f"stage 只能是 {'、'.join(_STAGES)}")
    source = Path(path) if path is not None else _recording_path(route, op, stage)
    data = load(source)
    if data["route"] != route:
        raise ValueError(f"这份录好的输出是 {_route_label(data['route'])}的，你选的是 {_route_label(route)}")
    if data["task"] != op:
        raise ValueError(f"这份录好的输出的任务是 {data['task']}，你选的是 {op}")
    meta = ({key: data.get(key) for key in ("illustrative", "model", "note", "recorded_at", "cards_seen", "stage")}
            | {"path": str(source)})
    return Recording(route, op, data.get("start"), data["calls"], meta)


# ---------------------------------------------------------------- 在线：读者自己的大模型

class _Online:
    """读者自己的大模型：每次调用是一段新的对话（系统提示 + 这一次的输入），只用标准库发请求。"""

    def __init__(self, url: str, key: str, model: str, max_requests: int, temperature: float, timeout: float):
        self.url, self._key, self.model = url, key, model
        self.max_requests, self.temperature, self.timeout = max_requests, temperature, timeout
        self.used = 0
        self.error: str | None = None

    def ask(self, system: str, user: str) -> dict | None:
        """请求一次；回复取不出 JSON 对象时再请求一次。请求次数用完、接口出错时交回 None。"""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(2):
            if self.error or self.used >= self.max_requests:
                return None
            self.used += 1
            payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
            try:
                message = agentlab._llm_message(self.url, self._key, payload, self.timeout)
            except agentlab.AgentError as failure:
                self.error = str(failure)
                print(f"大模型的接口出错了：{failure}")
                return None
            content = message.get("content") if isinstance(message.get("content"), str) else ""
            parsed = _json_object(content)
            if parsed is not None:
                return parsed
            messages = messages + [{"role": "assistant", "content": content},
                                   {"role": "user", "content": "上一条回复不是一个 JSON 对象。只交回 JSON，不要别的文字。"}]
        return None


def run_team(team: Team, *, base_url: str, model: str, api_key: str | None = None, max_requests: int = 12,
             temperature: float = 0.2, timeout: float = 120) -> Team:
    """让你自己的大模型当技术负责人和工程师：OpenAI 兼容接口（POST <base_url>/chat/completions），只用标准库发请求。

    每次请求是一段新的对话，只带这个角色要的东西。api_key 不写时读环境变量 HELLO_GPU_API_KEY，还没有就用 getpass 现场
    输入：Key 只在内存里、只发给 base_url，不打印、不存。max_requests 是最多请求几次（费用按服务商算），用完了技术负责人
    按停处理。验证、换不换当前版本、停不停照样由编排器按实测决定。交回 team；team.save(path) 存下来，以后
    recorded(ROUTE, path, op=...) 不请求大模型也能回放。
    """
    if isinstance(max_requests, bool) or not isinstance(max_requests, int) or not 1 <= max_requests <= 50:
        raise ValueError("max_requests 要是 1 到 50 的整数")
    url = agentlab._endpoint(base_url)
    model, api_key = agentlab._online_key(url, model, max_requests, api_key)
    brain = _Online(url, api_key, model, max_requests, temperature, timeout)
    team.run(brain)
    print(f"一共请求大模型 {brain.used} 次（最多 {max_requests} 次）" + (f"；出错停下：{brain.error}" if brain.error else ""))
    return team


# ---------------------------------------------------------------- 团队

@dataclass
class _Round:
    """一轮里编排器要记的事：这一轮开始时的当前版本、派了哪些方向、工程师交了什么、验证了什么、换上了谁。"""

    number: int
    base: str
    plan_called: bool = False
    lead_stop: bool = False
    planned: dict = field(default_factory=dict)
    drafts: dict = field(default_factory=dict)
    tried: list = field(default_factory=list)
    winner: Observation | None = None
    remembered: bool = False


class Team:
    """3-11 的多 Agent 团队：技术负责人、工程师两个大模型角色，验证、编排器两段代码，围着 2-12 的工具箱。

    tools：2-12 的工具箱（路线、任务、在哪儿跑都跟它走）。start：起点，不写时同 2-13（bias_gelu 是 GELU 按 double 算的
    那一版，rms_norm、softmax 是铸造城 Boss 的起点：都对，但还不够快）。cards：经验卡片（team.cards() 交回的，或者它存的
    JSON 文件），交给技术负责人参考，编排器不拿它跳过任何验证。budget：最多派几个方向给工程师；width：每轮最多几个；
    patience：连续几轮没换上当前版本就停；pairs：每次验证配对测几对。
    """

    def __init__(self, tools: Toolbox, *, cards=None, budget: int = 6, width: int = 2, patience: int = 2, pairs: int = 30,
                 start: str | None = None):
        if not isinstance(tools, Toolbox):
            raise TypeError("tools 要是 agentlab.Toolbox(ROUTE)：验证用 2-12 的工具箱在真卡上校验、计时")
        for name, value, low, high in (("budget", budget, 1, 50), ("width", width, 1, 4), ("patience", patience, 1, 10),
                                       ("pairs", pairs, 5, 1000)):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{name} 要是 {low} 到 {high} 的整数")
        start = agentlab._loop_sources(tools.op, tools.route)["start"] if start is None else start
        if not isinstance(start, str) or not start.strip():
            raise ValueError("start 要是起点的完整源码")
        self.tools, self.start, self.incumbent = tools, start, start
        self.budget, self.width, self.patience, self.pairs = budget, width, patience, pairs
        self.cards_in: list[dict] = _load_cards(cards)
        #: 派出去的方向数（每派一个方向给工程师算一个）、跑了几轮。
        self.spent = 0
        self.rounds = 0
        #: 假设台账：每个验证过的方向一行。round、key、title、expected、验证的数（ok、accepted、gain、noise、stage、reason、
        #: shape），verdict（编排器按验证的数写）和 lesson（技术负责人写）。
        self.ledger: list[dict] = []
        #: 洞察黑板：每条 {"text", "keys"}，keys 指向台账里支持它的行。
        self.board: list[dict] = []
        #: 停下的理由：None，或者 lead（技术负责人说停）、orchestrator（编排器的一轮交回 False）、budget（预算用完）、
        #: patience（连续几轮没换上）、broken（起点或工具出了问题）、error（编排器出错）。
        self.stopped: str | None = None
        #: 编排器量的当前版本：median_ms、copy_ms、vs_copy（拷贝 ÷ 当前版本）、noise（噪声带）、label（它是哪一版）。
        self.measured: dict | None = None
        #: 每次请求大模型的角色、轮次和字数（回放时也算：输入是编排器真的拼出来的，只有回复是录好的）。
        self.requests: list[dict] = []
        self._round_fn = one_round
        self._brain = None
        self._state: _Round | None = None
        self._checked = False
        self._misses = 0
        self._reason = ""
        self._mismatched: set[str] = set()
        self._dropped: set[str] = set()
        self._verified: dict[str, str] = {}
        self._trials: list[dict] = []
        self._log: list[dict] = []
        self._briefs: dict[str, tuple[str, str]] = {}
        self._committed: list[float] = []
        self._final: Observation | None = None
        self._remeasured: Observation | None = None

    # ------------------------------------------------------------ 编排器用的五个动作（读者的一轮也只用这几个）

    @property
    def budget_left(self) -> int:
        """预算还剩几个方向。"""
        return self.budget - self.spent

    @property
    def _who(self) -> str:
        return "大模型 · " + ("在线" if isinstance(self._brain, _Online) else "回放")

    def plan(self) -> dict:
        """问技术负责人（大模型）：这一轮派哪几个方向，或者说停。交回 {"stop", "reasoning", "directions"}，每个方向是
        {"key", "title", "expected", "prompt"}；编排器只读这几个字段，超过 width 个的不派。一轮只问一次。"""
        state = self._now("plan")
        if state.plan_called:
            raise RuntimeError("这一轮已经问过技术负责人了：一轮只定一次方向")
        state.plan_called = True
        user = self._plan_brief(state)
        plan, problems = _clean_plan(self._ask("plan", _PLAN_SYSTEM, user, state), self.width)
        state.lead_stop = plan["stop"]
        state.planned = {direction["key"]: direction for direction in plan["directions"]}
        self._log.append({"role": "plan", "round": state.number, "output": copy.deepcopy(plan)})
        print(f"技术负责人（{self._who}）定方向：这次请求 {self.requests[-1]['chars']:,} 字")
        print(f"  思路：{plan['reasoning']}")
        if problems:
            print("  编排器没照收的：" + "；".join(problems))
        if plan["stop"]:
            print("  说停：这一轮不派方向")
        for number, direction in enumerate(plan["directions"], 1):
            print(f"  {number}. {direction['key']}「{direction['title']}」：{_expected_text(direction['expected'])}")
        return copy.deepcopy(plan)

    def implement(self, direction: Mapping) -> str | None:
        """把一个方向派给工程师（大模型），花 1 个预算，交回它写的完整源码（没交源码时是 None）。预算用完了就不派。"""
        state = self._now("implement")
        key = direction.get("key") if isinstance(direction, Mapping) else None
        if key not in state.planned:
            raise ValueError("工程师只做技术负责人这一轮派的方向：direction 要是 team.plan() 交回的 directions 里的一个")
        if key in state.drafts:
            raise RuntimeError(f"{key} 这一轮已经派过工程师了")
        if self.budget_left <= 0:
            raise RuntimeError(f"预算用完了（一共 {self.budget} 个方向）：派方向之前先看 team.budget_left")
        self.spent += 1
        planned = state.planned[key]
        draft = _clean_draft(self._ask("implement", _IMPLEMENT_SYSTEM, self._implement_brief(planned, state), state, key))
        state.drafts[key] = draft
        self._log.append({"role": "implement", "round": state.number, "key": key, "output": copy.deepcopy(draft)})
        print(f"工程师（{self._who}）写 {key}「{planned['title']}」：这次请求 {self.requests[-1]['chars']:,} 字；"
              f"预算还剩 {self.budget_left} 个")
        if not draft["source"].strip():
            print("  没交源码")
            return None
        print(f"  说明：{draft['note'] or '（没写）'}")
        changed = agentlab._changed_lines(state.base, draft["source"])
        print("  源码相对当前版本改了这几行：" if changed else "  源码和当前版本一样")
        for line in changed:
            print("    " + line)
        return draft["source"]

    def verify(self, direction: Mapping, source: str | None) -> Observation:
        """验证（代码）：七种形状校验，再和这一轮开始时的当前版本在一个新进程里配对测 pairs 对，配对改进的中位数超出
        噪声带才收下（2-13 的 decide）。交回验证的结果：ok、accepted；量出来时有 gain、noise、wins、两边的耗时和 vs_copy，
        没量成时是停在哪一步、什么原因。工程师说了什么都不算数。"""
        state = self._now("verify")
        key = direction.get("key") if isinstance(direction, Mapping) else None
        if key not in state.planned:
            raise ValueError("只验证技术负责人这一轮派的方向：direction 要是 team.plan() 交回的 directions 里的一个")
        if any(seen["key"] == key for seen in state.tried):
            raise RuntimeError(f"{key} 这一轮已经验证过了")
        planned = state.planned[key]
        head = {"tool": "verify", "round": state.number, "key": key, "title": planned["title"],
                "expected_gain": planned["expected"]}
        if not isinstance(source, str) or not source.strip():
            seen = Observation(head | {"accepted": False} | agentlab._failure("implement", "no_source", "工程师没交源码：这个方向没测成"))
        elif self.stopped == "broken":
            seen = Observation(head | {"accepted": False} | agentlab._failure("call", "stopped", f"团队已经停了：{self._reason}"))
        elif source == state.base or source in self._verified:
            where = "就是这一轮开始时的当前版本" if source == state.base else f"和{self._verified[source]}一样，已经验证过"
            seen = Observation(head | {"accepted": False} | agentlab._failure("call", "duplicate", f"这份源码{where}：不重复测"))
        else:
            seen = self._measure(head, source, state)
            self._verified[source] = f"第 {state.number} 轮的 {key}"
        seen._source = source if isinstance(source, str) else ""
        state.tried.append(seen)
        self._trials.append({"prompt": planned["prompt"], "note": state.drafts.get(key, {}).get("note", ""),
                             "source": seen._source, "observation": dict(seen)})
        for call in reversed(self._log):
            if call["role"] == "implement" and call["round"] == state.number and call["key"] == key:
                call["observation"] = {name: seen[name] for name in _STRUCTURAL if name in seen}
                break
        self._print_verdict(seen)
        return seen

    def commit(self, verdict: Observation) -> None:
        """当前版本换成这个方向的源码（编排器）：只收这一轮验证收下了的，一轮只换一次。"""
        state = self._now("commit")
        if not isinstance(verdict, Observation) or not any(verdict is seen for seen in state.tried):
            raise TypeError("commit 要交这一轮 team.verify(...) 交回的结果")
        if verdict.get("accepted") is not True:
            raise ValueError(f"{verdict['key']} 没收下（{verdict.get('message', '')}）：没过验证的不能换成当前版本")
        if state.winner is not None:
            raise RuntimeError(f"这一轮已经换上了 {state.winner['key']}：一轮只换一次当前版本，几处改动要合起来，下一轮再派")
        state.winner = verdict
        self.incumbent = verdict._source
        self._committed.append(verdict["gain"])
        self.measured = {"median_ms": verdict["candidate_ms"], "copy_ms": verdict["copy_ms"], "vs_copy": verdict["vs_copy"],
                         "noise": verdict["noise"], "label": f"第 {state.number} 轮换上的 {verdict['key']}「{verdict['title']}」"}
        print(f"编排器（代码）换上 {verdict['key']}：当前版本换成它（配对改进 {agentlab._pct(verdict['gain'])}）；"
              f"拷贝 ÷ 当前版本 = {verdict['vs_copy']:.2f}")

    def remember(self, tried: list) -> None:
        """写记忆。台账的结论由编排器按验证的数写（每个验证过的方向一行）；教训和整理后的洞察黑板由技术负责人（大模型）写，
        黑板上每条要用 keys 指向台账里的行，指不到的编排器不留。一轮只写一次；不管这一轮换没换上，都要写。"""
        state = self._now("remember")
        if state.remembered:
            raise RuntimeError("这一轮已经写过记忆了")
        if (not isinstance(tried, (list, tuple))
                or any(not any(item is seen for seen in state.tried) for item in tried)):
            raise TypeError("remember 要交这一轮 team.verify(...) 交回的结果，放在一个列表里")
        state.remembered = True
        rows = [self._row(seen, state) for seen in tried]
        self.ledger.extend(rows)
        raw = self._ask("remember", _REMEMBER_SYSTEM, self._remember_brief(rows, state), state)
        lessons, board, problems = _clean_memory(raw)
        notes = self._replay_check(rows, state)
        for row in rows:
            if row["key"] in lessons and row["key"] not in self._mismatched:
                row["lesson"] = lessons[row["key"]]
        dropped = []
        if board is not None:
            known = {row["key"] for row in self.ledger}
            kept = [item for item in board if item["keys"] and set(item["keys"]) <= known
                    and not set(item["keys"]) & self._mismatched]
            dropped = [item for item in board if item not in kept]
            self.board = kept
        memory = {"lessons": lessons} | ({"insights": board} if board is not None else {})  # 没交回黑板：回放时也不换黑板
        self._log.append({"role": "remember", "round": state.number, "output": memory,
                          "seen": {row["key"]: row["verdict"] for row in rows}})
        print(f"技术负责人（{self._who}）写记忆：这次请求 {self.requests[-1]['chars']:,} 字")
        print(f"  台账 +{len(rows)} 行（结论是编排器写的）：" + ("；".join(f"{row['key']} {VERDICTS[row['verdict']]}" for row in rows)
                                                       or "这一轮没有验证过的方向"))
        for line in notes + problems:
            print("  " + line)
        for item in dropped:  # 同一条只说一次：回放时录好的黑板每轮都整个交回
            if item["text"] in self._dropped:
                continue
            self._dropped.add(item["text"])
            why = ("没有指向台账里的行" if not item["keys"] or not set(item["keys"]) <= known
                   else "它的证据在你的卡上和录制时不一样")
            print(f"  编排器没留这一条（{why}）：{item['text']}")
        print(f"  黑板 {len(self.board)} 条" + ("：" if self.board else ""))
        for item in self.board:
            print(f"    · {item['text']}（证据：{'、'.join(item['keys'])}）")

    # ------------------------------------------------------------ 跑一轮、跑到停

    def use(self, fn) -> None:
        """编排器的一轮换成你的函数：fn(team) 用 plan、implement、verify、commit、remember 跑一轮，交回 True（接着跑）
        或 False（停）。"""
        if not callable(fn):
            raise TypeError("要交一个函数：它拿到团队 team，跑一轮，交回 True（接着跑）或 False（停）")
        self._round_fn = fn
        print(f"编排器的一轮现在用 {getattr(fn, '__name__', '你的函数')}：问谁、按什么顺序、派几个方向、换不换当前版本，由它安排")

    def round(self, brain) -> bool:
        """跑一轮（第一轮先量起点）。brain 是 recorded(ROUTE) 读出来的录好的输出，或者 run_team 里的在线大模型。
        交回还能不能接着跑。"""
        self._bind(brain)
        if self.stopped:
            print(f"团队已经停了：{self._stop_text()}")
            return False
        print(f"\n—— 第 {self.rounds + 1} 轮 ——")
        if self.measured is None:
            self._baseline()
            if self.stopped:
                return False
        self.rounds += 1
        self._state = _Round(self.rounds, self.incumbent)
        try:
            go_on = self._round_fn(self)
        except Exception as error:  # 读者的一轮出错：团队停下，说清原因
            self.stopped, self._reason = "error", f"{type(error).__name__}: {agentlab._first_line(error)}"
            go_on = False
        self._close(bool(go_on))
        return not self.stopped

    def run(self, brain) -> None:
        """一轮一轮地跑，直到技术负责人说停、预算用完、连续 patience 轮没换上当前版本，或者出了问题。"""
        self._bind(brain)
        if self.stopped:
            print(f"团队已经停了：{self._stop_text()}")
        while not self.stopped:
            self.round(brain)
        print()
        print(self._summary())

    def _bind(self, brain) -> None:
        if isinstance(brain, Recording):
            if brain.route != self.tools.route:
                raise ValueError(f"录好的输出是 {_route_label(brain.route)}的，团队是 {_route_label(self.tools.route)}的")
            if brain.task != self.tools.op:
                raise ValueError(f"录好的输出的任务是 {brain.task}，团队的任务是 {self.tools.op}")
            if brain.start is not None and brain.start != self.start:
                raise ValueError("录好的输出和团队的起点不一样：用 Team(tools, start=script.start)")
        elif not isinstance(brain, _Online):
            raise TypeError("要交 multiagent.recorded(ROUTE) 读出来的录好的输出（在线的大模型用 multiagent.run_team）")
        if self._brain is brain:
            return
        if self._brain is not None:
            raise ValueError("这个团队已经在用另一份录好的输出（或者在线的大模型）跑了：新建一个团队再换")
        self._brain = brain
        if isinstance(brain, _Online):
            print(f"在线 · 多 Agent 团队 · {_route_label(self.tools.route)} · {self.tools.op} · 模型 {brain.model} · "
                  f"最多请求 {brain.max_requests} 次")
            return
        kind = "示意轨迹" if brain.meta.get("illustrative") else f"录制的轨迹（{brain.meta.get('model') or '模型没有写'}）"
        print(f"{kind} · {_route_label(brain.route)} · {brain.task}。{brain.meta.get('note') or ''}")
        if brain.start is None:
            print("这份录好的输出不绑起点：团队从你给的起点开始量、开始比；工程师交的是录好的完整源码，不是在你的版本上改的。")
        mine = [card["text"] for card in self.cards_in]
        if brain.cards_seen != mine:
            had = f"带着 {len(brain.cards_seen)} 张经验卡片" if brain.cards_seen else "没带经验卡片"
            got = f"给了 {len(mine)} 张" if mine else "没给"
            print(f"录制时技术负责人{had}；你这次{got}{'，内容不一样' if mine and brain.cards_seen else ''}：它的计划照录。")

    def _now(self, action: str) -> _Round:
        if self._state is None:
            raise RuntimeError(f"{action} 只能在编排器的一轮里用：team.round(script) 或 team.run(script) 会调用你的一轮")
        return self._state

    def _ask(self, role: str, system: str, user: str, state: _Round, key: str | None = None) -> dict | None:
        """请求一个角色：记下这次请求带了多少字，回放时取录好的回复，在线时请求大模型。"""
        self._briefs[role] = (system, user)
        self.requests.append({"role": role, "round": state.number,
                              "chars": _chars([{"role": "system", "content": system}, {"role": "user", "content": user}])})
        if isinstance(self._brain, Recording):
            return self._brain.answer(role, state.number, key)
        return self._brain.ask(system, user)

    def _baseline(self) -> None:
        """第一轮之前先量起点：同一份源码自己和自己配对比（量噪声带），再量拷贝一遍 x。起点不对、工具没能运行，团队停下。"""
        measured = self.tools._run("pair", self.incumbent, incumbent=self.incumbent, pairs=self.pairs, check_incumbent=False)
        if measured.get("ok") is not True:
            self.stopped, self._reason = "broken", f"量起点没成：{measured.get('message')}"
            print(f"编排器（代码）{self._reason}\n团队停了：起点要能编译、过七种形状，工具要能运行。")
            return
        self._checked = True
        paired = agentlab._paired(measured)
        median = paired["incumbent_ms"]
        self.measured = {"median_ms": median, "copy_ms": measured["copy_ms"], "vs_copy": measured["copy_ms"] / median,
                         "noise": paired["band"], "label": "起点"}
        print(f"编排器（代码）先量起点：七种形状 ✓ {measured['passed']}/{measured['total']}；同一份源码自己和自己配对测 "
              f"{len(paired['gains'])} 对，再量拷贝一遍 x。")
        print(f"  起点 {median:.4g} ms（中位数）；拷贝一遍 x {measured['copy_ms']:.4g} ms，拷贝 ÷ 当前版本 = "
              f"{self.measured['vs_copy']:.2f}；噪声带 ±{agentlab._pct(paired['band'], sign=False)}")

    def _measure(self, head: dict, source: str, state: _Round) -> Observation:
        measured = self.tools._run("pair", source, incumbent=state.base, pairs=self.pairs, check_incumbent=not self._checked)
        if measured.get("ok") is True:
            self._checked = True
        fields = {key: value for key, value in measured.items() if key not in ("tool", "seconds", "ok", "message")}
        if measured.get("ok") is not True and measured.get("reason") in ("environment", "incumbent"):
            self.stopped, self._reason = "broken", measured.get("message", "")
            return Observation(head | {"ok": False, "accepted": False} | fields | {"message": f"没能验证，不是候选的错：{self._reason}"})
        if measured.get("ok") is not True:
            where = _STAGE_NAMES.get(measured.get("stage"), measured.get("stage"))
            return Observation(head | {"ok": False, "accepted": False} | fields | {"message": f"不收：停在{where}。{measured.get('message', '')}"})
        paired = agentlab._paired(measured)
        accepted = bool(agentlab.decide(paired["evidence"]))
        facts = agentlab._pair_text(paired)
        if accepted:
            text = f"收下：{facts}"
        elif paired["middle"] < -paired["band"]:
            text = f"不收：候选更慢。{facts}"
        else:
            text = f"不收：{facts}，改进没超出噪声带"
        return Observation(head | {
            "ok": True, "accepted": accepted, "stage": "pair", "passed": measured["passed"], "total": measured["total"],
            "message": text, "gain": agentlab._round(paired["middle"], 3), "noise": agentlab._round(paired["band"], 3),
            "wins": paired["wins"], "pairs": len(paired["gains"]), "incumbent_ms": agentlab._round(paired["incumbent_ms"]),
            "candidate_ms": agentlab._round(paired["candidate_ms"]), "copy_ms": measured["copy_ms"],
            "vs_copy": agentlab._round(measured["copy_ms"] / paired["candidate_ms"], 3)})

    def _print_verdict(self, seen: Observation) -> None:
        if seen.get("ok") is True:
            print(f"验证（代码）{seen['key']}：七种形状 ✓ {seen['passed']}/{seen['total']}；和这一轮开始时的当前版本配对测 "
                  f"{seen['pairs']} 对：{seen['message']}")
        else:
            print(f"验证（代码）{seen['key']}：{seen.get('message')}（reason 是 {seen.get('reason')}）")
        if isinstance(self._brain, Recording):
            recorded_view = self._brain.seen("implement", seen["round"], seen["key"])
            differ = [key for key in _STRUCTURAL if key in recorded_view and recorded_view[key] != seen.get(key)]
            if differ:
                print("  录制时不一样：" + "，".join(f"{key} 是 {json.dumps(recorded_view[key], ensure_ascii=False)}"
                                               for key in differ) + "。后面录好的计划是照录制时的结果写的。")

    def _row(self, seen: Observation, state: _Round) -> dict:
        row = {"round": state.number, "key": seen["key"], "title": seen["title"], "expected": seen["expected_gain"],
               "ok": seen.get("ok") is True, "accepted": seen.get("accepted") is True, "lesson": ""}
        row |= {name: seen[name] for name in ("gain", "noise", "stage", "reason", "shape") if name in seen}
        row["verdict"] = _verdict_code(seen, seen is state.winner)
        return row

    def _replay_check(self, rows: list[dict], state: _Round) -> list[str]:
        """回放时：录制时各方向的结论和你的卡上不一样的，记下来；技术负责人照录的教训、指向它们的黑板条目都不留。"""
        if not isinstance(self._brain, Recording):
            return []
        seen = self._brain.seen("remember", state.number)
        notes = []
        for row in rows:
            want = seen.get(row["key"])
            if want is not None and want != row["verdict"]:
                self._mismatched.add(row["key"])
                notes.append(f"录制时不一样：{row['key']} 录制时是「{VERDICTS.get(want, want)}」，你的卡上是"
                             f"「{VERDICTS[row['verdict']]}」。照录的教训不写，指向它的黑板条目不留；后面录好的计划是照录制时的结果写的")
        return notes

    def _close(self, go_on: bool) -> None:
        """一轮结束：按最后换没换上补正这一轮台账的结论，算连续几轮没换上，看停不停。"""
        state, self._state = self._state, None
        rows = [row for row in self.ledger if row["round"] == state.number]
        for row in rows:
            row["verdict"] = _verdict_code(row, state.winner is not None and row["key"] == state.winner["key"])
        for call in self._log:  # 存档里这一轮的结论也跟着补正（先写记忆、后换当前版本时会变）
            if call["role"] == "remember" and call["round"] == state.number:
                call["seen"] = {row["key"]: row["verdict"] for row in rows}
        if state.tried and not state.remembered and self.stopped != "error":
            print("编排器（代码）提醒：这一轮验证过的方向没写进台账（没调用 team.remember）：技术负责人下一轮看不到它们")
        self._misses = 0 if state.winner is not None else self._misses + 1
        if self.stopped is None:
            if not state.plan_called:
                self.stopped, self._reason = "error", "这一轮没问技术负责人（没调用 team.plan）"
            elif not go_on:
                self.stopped = "lead" if state.lead_stop else "orchestrator"
            elif self.budget_left <= 0:
                self.stopped = "budget"
            elif self._misses >= self.patience:
                self.stopped = "patience"
        current = self.measured["label"] if self.measured else "起点"
        print(f"编排器（代码）第 {state.number} 轮结束：派了 {len(state.drafts)} 个方向，预算还剩 {self.budget_left} 个；"
              f"当前版本是{current}" + (f"。团队停了：{self._stop_text()}" if self.stopped else ""))

    def _stop_text(self) -> str:
        return {
            "lead": "技术负责人说停",
            "orchestrator": "编排器的一轮交回了 False，不再开新的一轮",
            "budget": f"预算用完了：{self.budget} 个方向都派出去了",
            "patience": f"连续 {self.patience} 轮没换上当前版本",
            "broken": f"没能验证，不是候选的错：{self._reason}",
            "error": f"编排器出错了：{self._reason}。改好以后新建一个团队再跑",
        }.get(self.stopped or "", "还没停")

    def _summary(self) -> str:
        confirmed = sum(row["verdict"] == "confirmed" for row in self.ledger)
        roof = f"；拷贝 ÷ 当前版本 = {self.measured['vs_copy']:.2f}" if self.measured else ""
        return (f"跑了 {self.rounds} 轮：派了 {self.spent} 个方向（预算 {self.budget} 个），验证了 {len(self._trials)} 个，"
                f"换上当前版本 {confirmed} 次；台账 {len(self.ledger)} 行，黑板 {len(self.board)} 条{roof}")

    # ------------------------------------------------------------ 角色拿到的输入

    def _plan_brief(self, state: _Round) -> str:
        spec, task = agentlab._OPS[self.tools.op], self.tools.task
        shapes = "、".join(agentlab._shape_text(case[0]) for case in task["shapes"])
        data = f"，{spec['data']}" if spec["data"] else ""
        measured = self.measured
        lines = [f"第 {state.number} 轮。任务：{spec['goal']}", f"源码的约定：{self.tools.contract}。",
                 f"校验：{len(task['shapes'])} 种形状（x 的形状依次是 {shapes}）{data}，和参考答案 {spec['reference']} 比；"
                 f"计时：{agentlab._shape_text(task['timing'][0])}。",
                 f"当前版本（{measured['label']}）：", "```", state.base.rstrip("\n"), "```",
                 f"编排器量的：当前版本 {measured['median_ms']:.4g} ms（中位数）；拷贝一遍 x {measured['copy_ms']:.4g} ms，"
                 f"拷贝 ÷ 当前版本 = {measured['vs_copy']:.2f}（到 {agentlab.NEAR_ROOF:g} 算贴近屋顶）；"
                 f"噪声带 ±{agentlab._pct(measured['noise'], sign=False)}。",
                 f"预算：还剩 {self.budget_left} 个方向（一共 {self.budget} 个）；这一轮最多 {self.width} 个。"]
        if self.cards_in:
            lines.append("经验卡片（别的任务上验证过的结论，只能帮你多想到方向，不能当成这里的结论）：")
            lines += [f"- {card['text']}（来自 {card['origin']}；证据：{_evidence_text(card['evidence'])}）"
                      for card in self.cards_in]
        lines.append("洞察黑板：" + ("（空）" if not self.board else ""))
        lines += [f"- {item['text']}（证据：{'、'.join(item['keys'])}）" for item in self.board]
        lines.append("假设台账：" + ("（空）" if not self.ledger else ""))
        lines += [_ledger_line(row) for row in self.ledger]
        return "\n".join(lines)

    def _implement_brief(self, planned: dict, state: _Round) -> str:
        lines = [f"方向：{planned['key']}「{planned['title']}」", planned["prompt"], f"源码的约定：{self.tools.contract}。",
                 "当前版本的源码：", "```", state.base.rstrip("\n"), "```"]
        if self.board:
            lines.append("洞察黑板（团队到现在的结论）：")
            lines += [f"- {item['text']}" for item in self.board]
        return "\n".join(lines)

    def _remember_brief(self, rows: list[dict], state: _Round) -> str:
        lines = [f"第 {state.number} 轮的结果（结论是编排器按验证的数写的）："]
        lines += [f"- {row['key']}「{row['title']}」：{_expected_text(row['expected'])}；{_facts(row)}；"
                  f"结论 {VERDICTS[row['verdict']]}" for row in rows] or ["- 这一轮没有验证过的方向"]
        winner = state.winner
        lines.append(f"这一轮换上了 {winner['key']}。" if winner else "这一轮没换上当前版本。")
        lines.append(f"编排器量的当前版本：拷贝 ÷ 当前版本 = {self.measured['vs_copy']:.2f}。")
        lines.append("现在的洞察黑板：" + ("（空）" if not self.board else ""))
        lines += [f"- {item['text']}（证据：{'、'.join(item['keys'])}）" for item in self.board]
        earlier = [row for row in self.ledger if row["round"] < state.number]
        lines.append("之前几轮的台账：" + ("（空）" if not earlier else ""))
        lines += [_ledger_line(row) for row in earlier]
        return "\n".join(lines)

    def brief(self, role: str = "plan") -> None:
        """打印这个角色最近一次拿到的全部输入（系统提示和这一次的输入）：大模型看到的就是这些。"""
        if role not in ROLES:
            raise ValueError(f"role 只能是 {'、'.join(ROLES)}")
        if role not in self._briefs:
            print(f"还没有请求过{_ROLE_NAMES[role]}")
            return
        system, user = self._briefs[role]
        size = _chars([{"role": "system", "content": system}, {"role": "user", "content": user}])
        print(f"{_ROLE_NAMES[role]}最近一次拿到的输入（{size:,} 字）\n—— 系统提示 ——\n{system}\n—— 这一次的输入 ——\n{user}")

    # ------------------------------------------------------------ 记忆：台账、黑板、经验卡片

    def table(self):
        """假设台账（pandas 表格）：每个验证过的方向一行。结论是编排器按验证的数写的，教训是技术负责人写的。"""
        import pandas as pd

        rows = [{"轮": row["round"], "方向": f"{row['key']}「{row['title']}」",
                 "预期": "—" if row["expected"] is None else agentlab._pct(row["expected"]),
                 "实测": _facts(row), "结论": VERDICTS[row["verdict"]], "教训": row["lesson"] or "—"} for row in self.ledger]
        return pd.DataFrame(rows, columns=["轮", "方向", "预期", "实测", "结论", "教训"])

    def notes(self) -> None:
        """打印洞察黑板：每条结论下面是它在台账里的证据。"""
        print(f"洞察黑板（{len(self.board)} 条）" + ("：" if self.board else "：空的"))
        for number, item in enumerate(self.board, 1):
            print(f"{number}. {item['text']}")
            print(f"   证据：{_evidence_text([self._evidence(key) for key in item['keys']])}")

    def _evidence(self, key: str) -> dict:
        row = next(row for row in reversed(self.ledger) if row["key"] == key)
        return {name: row[name] for name in ("round", "key", "title", "verdict", "gain", "noise", "stage", "reason", "shape")
                if name in row}

    def cards(self, path: str | Path | None = None) -> dict:
        """把黑板上的结论连同它们在台账里的证据存成经验卡片，交给下一个任务的团队：Team(tools2, cards=...)。
        path 写了就另存一份 JSON。卡片只交给技术负责人参考，编排器不拿它跳过任何验证。"""
        data = {"version": VERSION, "stage": STAGE, "task": self.tools.op, "route": self.tools.route,
                "illustrative": bool(isinstance(self._brain, Recording) and self._brain.meta.get("illustrative")),
                "cards": [{"text": item["text"], "evidence": [self._evidence(key) for key in item["keys"]]}
                          for item in self.board]}
        if path is not None:
            agentlab._write_json(Path(path), data)
        print(f"经验卡片 {len(data['cards'])} 张：来自 {self.tools.op} · {_route_label(self.tools.route)}，每张连着它在台账里的证据"
              + (f"；已存到 {path}" if path is not None else ""))
        return data

    # ------------------------------------------------------------ 上下文：每次请求带了多少字

    def context(self):
        """每次请求大模型带了多少字（按请求正文里 messages 的 JSON 数字符），和同样这几个候选交给 2-13 的单 Agent 时比：
        单 Agent 照 run_loop 的格式摆出它的对话（系统提示和工具说明、起点源码，每个候选一条 propose 和一条观察）。
        交回一张表（pandas），每次请求一行。"""
        import pandas as pd

        if not self.requests:
            raise RuntimeError("团队还没请求过大模型：先跑一轮")
        solo = _solo_sizes(self)
        rows = [{"谁": f"团队 · {_ROLE_NAMES[item['role']]}", "第几轮": str(item["round"]), "字数": item["chars"]}
                for item in self.requests]
        rows += [{"谁": f"单 Agent · 第 {number} 次请求（带着前 {number - 1} 个候选）", "第几轮": "—", "字数": size}
                 for number, size in enumerate(solo, 1)]
        print(f"团队：请求大模型 {len(self.requests)} 次，每次是一段新对话，只带这个角色要的东西：")
        for role in ROLES:
            sizes = [item["chars"] for item in self.requests if item["role"] == role]
            if sizes:
                print(f"  {_ROLE_NAMES[role]}：{len(sizes)} 次，{min(sizes):,} 到 {max(sizes):,} 字")
        if len(solo) > 1:
            step = (solo[-1] - solo[0]) / (len(solo) - 1)
            print(f"单 Agent（同样这 {len(solo) - 1} 个候选，照 2-13 run_loop 的格式摆出来）：一段对话越说越长，第 1 次请求 "
                  f"{solo[0]:,} 字，第 {len(solo)} 次 {solo[-1]:,} 字，每多一个候选多约 {step:,.0f} 字。")
        return pd.DataFrame(rows, columns=["谁", "第几轮", "字数"])

    # ------------------------------------------------------------ 复测、交成绩、存档

    def finish(self) -> Observation:
        """复测：新进程里，最终的当前版本和起点在计时的形状上配对测 pairs 对，两边再过一遍七种形状，再量拷贝一遍 x。
        台账里的改进是一轮一轮比出来的，这一次直接拿最终版本和起点比。"""
        measured = self.tools._run("pair", self.incumbent, incumbent=self.start, pairs=self.pairs, check_incumbent=True)
        if measured.get("ok") is not True:
            print(f"复测没成：{measured.get('message')}")
            self._final = self._remeasured = None
            return measured
        self._remeasured = measured
        self._final = final = agentlab._finish_view(measured, self._committed)
        print(f"复测：新进程里，起点和最终版本在 {measured['shape']} 上配对测 {final['pairs']} 对；两边又过了一遍 "
              f"{measured['total']} 种形状的校验。")
        if not self._committed:
            print("团队一次也没换上当前版本：最终版本就是起点，这一次是它自己和自己比。")
        print(f"起点 {final['start_ms']:.4g} ms → 最终 {final['median_ms']:.4g} ms（中位数），起点 ÷ 最终 = {final['speedup']:.3g}"
              f"（配对改进的中位数 {agentlab._pct(final['gain'])}，噪声带 ±{agentlab._pct(final['noise'], sign=False)}）。")
        if self._committed:
            print(f"团队换上了 {len(self._committed)} 次当前版本：按各次验证的配对改进推算，起点 ÷ 最终应该是 {final['claimed']:.3g}。")
        print(f"拷贝一遍 x：{final['copy_ms']:.4g} ms，拷贝 ÷ 最终版本 = {final['copy_ms'] / final['median_ms']:.2f}"
              f"（到 {agentlab.NEAR_ROOF:g} 算贴近屋顶）。")
        return final

    def metrics(self) -> dict[str, float]:
        """复测的数，交成绩用：start_ms（起点）、median_ms、p10_ms、p90_ms、gbps（最终版本）、copy_ms（拷贝一遍 x）。"""
        if self._final is None:
            raise RuntimeError("还没有复测：团队停下以后先运行 team.finish()")
        return agentlab._finish_metrics(self._remeasured)

    def save(self, path: str | Path) -> Path:
        """把这次运行里各角色交回的输出存成录好的角色输出（同仓库里示意轨迹的格式），以后 recorded(ROUTE, path, op=...)
        不请求大模型也能回放。不含 Key。"""
        online = isinstance(self._brain, _Online)
        payload = {"version": VERSION, "stage": STAGE, "task": self.tools.op, "route": self.tools.route,
                   "illustrative": False if online else bool(self._brain is not None and self._brain.meta.get("illustrative")),
                   "note": ("在线运行：计划、源码、教训是大模型的原话，验证的结果是这次在真卡上的" if online else
                            "回放：角色的输出照录，验证的结果是这次在真卡上的"),
                   "model": self._brain.model if online else (self._brain.meta.get("model") if self._brain else None),
                   "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "start": self.start,
                   "cards_seen": [card["text"] for card in self.cards_in], "calls": copy.deepcopy(self._log)}
        target = Path(path)
        agentlab._write_json(target, payload)
        return target

    def __repr__(self) -> str:
        spec = agentlab._OPS[self.tools.op]
        cards = (f"{len(self.cards_in)} 张（来自 {'、'.join(sorted({card['origin'] for card in self.cards_in}))}）"
                 if self.cards_in else "没有")
        current = self.measured["label"] if self.measured else "起点"
        return "\n".join([
            f"多 Agent 团队 · {_route_label(self.tools.route)} · {spec['title']}",
            "角色：",
            f"  技术负责人（大模型）：拿到测量、洞察黑板、假设台账和经验卡片，定这一轮的方向（每轮最多 {self.width} 个），"
            "或者说停；每轮结束写教训，整理黑板",
            "  工程师（大模型）：拿到源码的约定、当前版本的源码、一个方向和黑板，交回改好的完整源码",
            f"  验证（代码）：七种形状校验，再和这一轮开始时的当前版本配对测 {self.pairs} 对，配对改进的中位数超出噪声带才算收下"
            "（2-13 的裁决）",
            "  编排器（代码）：谁先谁后、派几个方向、换不换当前版本、台账的结论、停不停",
            f"预算 {self.budget} 个方向（每派一个方向给工程师算一个）；连续 {self.patience} 轮没换上当前版本就停；"
            "技术负责人也可以提前说停",
            f"经验卡片：{cards}",
            f"现在：跑了 {self.rounds} 轮，预算还剩 {self.budget_left} 个；当前版本是{current}"
            + (f"；已经停了（{self._stop_text()}）" if self.stopped else ""),
        ])


def _ledger_line(row: dict) -> str:
    lesson = f"；教训：{row['lesson']}" if row["lesson"] else ""
    return (f"- 第 {row['round']} 轮 {row['key']}「{row['title']}」：{_expected_text(row['expected'])}；实测 {_facts(row)}；"
            f"结论 {VERDICTS[row['verdict']]}{lesson}")


def _evidence_text(evidence: list[dict]) -> str:
    return "；".join(f"第 {item['round']} 轮 {item['key']}「{item['title']}」{VERDICTS.get(item['verdict'], item['verdict'])}："
                    f"{_facts(item | {'ok': 'gain' in item})}" for item in evidence) or "没有"


def _load_cards(cards) -> list[dict]:
    """经验卡片：None、team.cards() 交回的字典，或者它存的 JSON 文件。交回 [{"text", "origin", "evidence"}]。"""
    if cards is None:
        return []
    data = json.loads(Path(cards).read_text(encoding="utf-8")) if isinstance(cards, (str, Path)) else cards
    if (not isinstance(data, Mapping) or data.get("version") != VERSION or data.get("stage") != STAGE
            or data.get("task") not in agentlab._OPS or data.get("route") not in agentlab._ROUTES
            or not isinstance(data.get("cards"), list)):
        raise ValueError("cards 要是 team.cards() 交回的经验卡片（或者它存的 JSON 文件）")
    origin = f"{data['task']} · {_route_label(data['route'])}"
    loaded = []
    for card in data["cards"]:
        if (not isinstance(card, Mapping) or not isinstance(card.get("text"), str) or not card["text"].strip()
                or not isinstance(card.get("evidence"), list) or not card["evidence"]
                or any(not isinstance(item, Mapping) or not {"round", "key", "title", "verdict"} <= set(item)
                       for item in card["evidence"])):
            raise ValueError("每张经验卡片要有 text 和 evidence（它在台账里的证据，至少一行）")
        loaded.append({"text": card["text"].strip()[:_TEXT_LIMIT], "origin": origin,
                       "evidence": [dict(item) for item in card["evidence"]]})
    return loaded


def _solo_sizes(team: Team) -> list[int]:
    """同样这几个候选交给 2-13 的单 Agent（run_loop）时，它每次请求带多少字：照 run_loop 的格式摆出对话，系统提示、工具说明、
    起点源码，每个候选一条 propose（思考用技术负责人给这个方向写的说明）和一条观察（验证交回的 JSON）。"""
    tools = team.tools
    loop = agentlab.Loop(tools, start=team.start, pairs=team.pairs)
    schemas = ([schema for schema in tools.schemas() if schema["function"]["name"] in agentlab._LOOP_TOOLS]
               + [agentlab._propose_schema(tools)])
    messages = [{"role": "system", "content": agentlab._loop_prompt(loop)},
                {"role": "user", "content": f"当前版本（起点）的源码：\n```\n{team.start}```\n它在七种形状上都对。开始吧。"}]
    sizes = [_chars(messages, schemas)]
    for number, trial in enumerate((item for item in team._trials if item["source"].strip()), 1):
        seen = {key: value for key, value in trial["observation"].items()
                if key not in ("round", "key", "title", "expected_gain")}
        seen = {"tool": "propose", "candidate": number} | {key: value for key, value in seen.items() if key != "tool"}
        call = {"id": f"call_{number}", "type": "function", "function": {
            "name": "propose", "arguments": json.dumps({"source": trial["source"], "note": trial["note"]}, ensure_ascii=False)}}
        messages += [{"role": "assistant", "content": trial["prompt"], "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(seen, ensure_ascii=False)}]
        sizes.append(_chars(messages, schemas))
    return sizes


# ---------------------------------------------------------------- 编排器的一轮（参考答案）和核对它的样例

def one_round(team) -> bool:
    """编排器的一轮，也是挑战里那个函数的参考答案：问技术负责人要方向；预算够的方向派给工程师，每份源码都交给验证；
    验证收下的里面，换上配对改进最大的那个；不管换没换，都把这一轮写进记忆。技术负责人说停时交回 False。"""
    plan = team.plan()
    if plan["stop"]:
        return False
    tried = []
    for direction in plan["directions"][:team.budget_left]:
        source = team.implement(direction)
        tried.append(team.verify(direction, source))
    accepted = [seen for seen in tried if seen["accepted"]]
    winner = max(accepted, key=lambda seen: seen["gain"], default=None)
    if winner is not None:
        team.commit(winner)
    team.remember(tried)
    return True


def _measured(gain: float, noise: float, accepted: bool, expected: float) -> dict:
    return {"ok": True, "accepted": accepted, "gain": gain, "noise": noise, "expected": expected}


def _failed(reason: str, shape: str, expected: float) -> dict:
    return {"ok": False, "reason": reason, "shape": shape, "expected": expected}


#: check_round 的六个样例：（名字，预算，每一轮技术负责人派的方向和验证的结果；None 是这一轮技术负责人说停）。
#: 方向的名字、配对改进和噪声带都是编的，只看编排器的先后、预算和换不换。
_ROUND_SAMPLES = (
    ("工程师说在 16384×4096 上核对过，验证在 3×1000 上算错了：不换当前版本，照样写进台账", 6, [
        [("mod-to-and", _failed("wrong_value", "3×1000", 0.05))], None]),
    ("两个方向都收下：换上配对改进大的那个，不看技术负责人预期的", 6, [
        [("fewer-mul", _measured(0.06, 0.01, True, 0.4)), ("one-pass", _measured(0.3, 0.01, True, 0.05))], None]),
    ("配对改进最大的那个没超出它那一次的噪声带，没收下：换上收下的那个", 6, [
        [("hint", _measured(0.013, 0.02, False, 0.02)), ("fp32-gelu", _measured(0.011, 0.004, True, 0.1))], None]),
    ("一轮两个方向都没收下：不换，照样写进台账，下一轮接着派", 6, [
        [("restrict", _measured(0.002, 0.01, False, 0.03)), ("unroll", _measured(-0.15, 0.01, False, 0.1))],
        [("fp32-gelu", _measured(0.5, 0.01, True, 0.5))], None]),
    ("技术负责人派了三个方向，预算只剩两个：只派前两个", 2, [
        [("fp32-gelu", _measured(0.4, 0.01, True, 0.5)), ("restrict", _measured(0.001, 0.01, False, 0.03)),
         ("fewer-mul", _measured(0.45, 0.01, True, 0.02))]]),
    ("换上以后，技术负责人下一轮说停：交回 False，不再派方向", 6, [
        [("fp32-gelu", _measured(0.5, 0.01, True, 0.5))], None]),
)


class _Probe:
    """check_round 用的假团队：和 Team 一样的五个动作，技术负责人的计划、验证的结果照样例给，不调用大模型、不用 GPU；
    记下编排器每一步做了什么。"""

    def __init__(self, budget: int, rounds: list):
        self.budget, self.spent, self.events = budget, 0, []
        self._rounds, self._number, self._state = rounds, 0, None

    @property
    def budget_left(self) -> int:
        return self.budget - self.spent

    def begin(self) -> None:
        self._number += 1
        self._state = {"plan": False, "planned": {}, "tried": [], "winner": None, "remembered": False}

    def plan(self) -> dict:
        state = self._state
        if state["plan"]:
            raise RuntimeError("这一轮已经问过技术负责人了：一轮只定一次方向")
        state["plan"] = True
        self.events.append(("plan", self._number))
        spec = self._rounds[self._number - 1] if self._number <= len(self._rounds) else None
        if spec is None:
            return {"stop": True, "reasoning": "（样例）不再派方向", "directions": []}
        directions = [{"key": key, "title": f"方向 {key}", "expected": result["expected"], "prompt": "（样例）"}
                      for key, result in spec]
        state["planned"] = {key: result for key, result in spec}
        return {"stop": False, "reasoning": "（样例）", "directions": copy.deepcopy(directions)}

    def _key(self, direction) -> str:
        key = direction.get("key") if isinstance(direction, Mapping) else None
        if key not in self._state["planned"]:
            raise ValueError("工程师只做技术负责人这一轮派的方向：direction 要是 team.plan() 交回的 directions 里的一个")
        return key

    def implement(self, direction) -> str:
        key = self._key(direction)
        if self.budget_left <= 0:
            raise RuntimeError(f"预算用完了（一共 {self.budget} 个方向）：派方向之前先看 team.budget_left")
        self.spent += 1
        self.events.append(("implement", self._number, key))
        return f"// {key} 的源码（样例）\n"

    def verify(self, direction, source) -> Observation:
        key = self._key(direction)
        result = self._state["planned"][key]
        self.events.append(("verify", self._number, key))
        seen = Observation({"tool": "verify", "round": self._number, "key": key, "title": f"方向 {key}",
                            "expected_gain": result["expected"], "ok": result["ok"], "accepted": result.get("accepted", False)})
        if result["ok"]:
            seen |= {"stage": "pair", "gain": result["gain"], "noise": result["noise"]}
        else:
            seen |= {"stage": "check", "reason": result["reason"], "shape": result["shape"]}
        seen._source = source
        self._state["tried"].append(seen)
        return seen

    def commit(self, verdict) -> None:
        state = self._state
        if not isinstance(verdict, Observation) or not any(verdict is seen for seen in state["tried"]):
            raise TypeError("commit 要交这一轮 team.verify(...) 交回的结果")
        if verdict.get("accepted") is not True:
            raise ValueError(f"{verdict['key']} 没收下：没过验证的不能换成当前版本")
        if state["winner"] is not None:
            raise RuntimeError(f"这一轮已经换上了 {state['winner']['key']}：一轮只换一次当前版本")
        state["winner"] = verdict
        self.events.append(("commit", self._number, verdict["key"]))

    def remember(self, tried) -> None:
        state = self._state
        if state["remembered"]:
            raise RuntimeError("这一轮已经写过记忆了")
        if not isinstance(tried, (list, tuple)) or any(not any(item is seen for seen in state["tried"]) for item in tried):
            raise TypeError("remember 要交这一轮 team.verify(...) 交回的结果，放在一个列表里")
        state["remembered"] = True
        self.events.append(("remember", self._number, tuple(item["key"] for item in tried)))


def _probe(fn, budget: int, rounds: list) -> list[tuple]:
    """在假团队上一轮一轮地跑 fn，同 Team.run：预算用完、fn 交回 False 或出错就停。交回编排器做过的每一步。"""
    probe = _Probe(budget, rounds)
    for _ in range(len(rounds) + 1):
        if probe.budget_left <= 0:
            break
        probe.begin()
        try:
            go_on = fn(probe)
        except Exception as error:  # 读者的一轮出错只算这个样例没通过
            probe.events.append(("error", probe._number, f"{type(error).__name__}: {agentlab._first_line(error)}"))
            break
        probe.events.append(("end", probe._number, bool(go_on)))
        if not go_on:
            break
    return probe.events


def _event_text(event: tuple | None) -> str:
    if event is None:
        return "什么也没做就结束了"
    kind, number, detail = event[0], event[1], event[-1]
    if kind == "remember":
        detail = "、".join(detail) or "（空列表）"
    return f"第 {number} 轮" + {"plan": "问技术负责人", "implement": f"把 {detail} 派给工程师", "verify": f"验证 {detail}",
                                "commit": f"换上 {detail}", "remember": f"把 {detail} 写进记忆",
                                "end": f"结束时交回 {detail}", "error": f"出错：{detail}"}[kind]


def check_round(fn):
    """核对读者写的编排器的一轮：六个样例（技术负责人的计划、验证的结果都是编的），在假团队上跑，和参考答案 one_round
    比每一步。fn 出错或者走错一步，只算这个样例没通过。交回 hg.check 那样的校验结果（CheckReport），交成绩时用。"""
    from .lab import CheckCase, CheckReport

    if not callable(fn):
        raise TypeError("要交一个函数：它拿到团队 team，跑一轮，交回 True（接着跑）或 False（停）")
    cases = []
    for label, budget, rounds in _ROUND_SAMPLES:
        want, got = _probe(one_round, budget, rounds), _probe(fn, budget, rounds)
        problem = None
        for expected, actual in zip_longest(want, got):
            if expected != actual:
                problem = (f"{_event_text(actual)}" if actual and actual[0] == "error" else
                           f"应该{_event_text(expected)}，你的编排器{_event_text(actual)}")
                break
        cases.append(CheckCase(label, problem is None, None, problem))
    report = CheckReport(tuple(cases))
    print(f"核对编排器的一轮：{report.total} 个样例（计划和验证的结果是编的，不调用大模型、不用 GPU）")
    for case in report.cases:
        print(f"  ✓ {case.shape}" if case.passed else f"  ✗ {case.shape}：{case.reason}")
    print(f"通过 {report.passed}/{report.total}")
    return report

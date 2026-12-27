"""铸造城 Boss：毕业考（关卡 forge-boss）的实验室接口。

读者选一个 torch 算子（bias_gelu、softmax、rms_norm），用自己的路线写一个比它快的 kernel；再让 Agent 在同一个任务上
复现（2-13 的闭环，回放录好的候选）；最后交一份可复核的报告。

    task = boss.task(OP, ROUTE)      任务卡：算什么、参考答案（就是要打败的 torch 写法）、七种形状、计时的数据、
                                     你这条路线的约定、三颗星
    task.check(task.trap)            这个算子最常见的错（PyTorch 写的），交给同一套校验，看它查得出什么
    task.version(task.start)         Agent 的起点：对，但还不够快
    mine = task.version(fn, **cfg)   你写的 kernel（%%hip 单元编出的 kernel，或者 Triton 的启动函数）加上启动配置
    task.check(mine)                 七种形状校验（hg.check，guard=True）
    task.compare(mine)               在计时的数据上和 torch、拷贝一遍 x 比（hg.compare）；没过校验的不计时
    task.loop()、task.recorded()     2-13 的闭环和录好的 Agent 候选，同一个任务
    report = task.report(mine, agent=loop)   新进程里复测，存成 JSON；report.checks、report.metrics() 交成绩
    boss.verify(report.path)         拿一份报告在这张卡上重跑一遍，看结论是不是一样

报告和复核都在新的 Python 进程里跑（2-12 工具箱的工作进程）：两版源码各编译一次、各过一遍七种形状；你的版本过了，
才和 torch 在同一份数据上轮流计时。源码、配置、任务、这张卡和软件版本、每一轮的耗时都写进报告。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import hashlib
import json
import linecache
import math
from pathlib import Path
import statistics
import types

import torch

from . import agentlab, lab
from .lab import CheckCase, CheckReport
from .paths import artifact_root
from .stars import plain

STAGE = agentlab.BOSS_STAGE
#: 三个候选算子：同 agentlab 的 _OPS。
OPS = tuple(agentlab._OPS)
#: 报告测多少轮：每轮 torch 跑两次（量噪声）、每一版各跑一次。
PAIRS = 30
#: 报告 JSON 的格式版本。
REPORT_VERSION = 1
#: 噪声带最小按 0.01% 算：每次调用的耗时只记 5 位有效数字，再小的差别分不出来，不能算「比 torch 快」。
NOISE_FLOOR = 1e-4

_WHO = {"mine": "你的版本", "agent": "Agent 的版本"}
_VERDICTS = {"faster": "比 torch 快", "same": "在噪声带里", "slower": "比 torch 慢"}
_TRITON_HEADER = "import torch\nimport triton\nimport triton.language as tl\n\n"
#: Agent 的起点是哪一版（动手第三段先评它）。
_START_NOTES = {
    "bias_gelu": "GELU 按 double 算的那一版（2-13 闭环的起点）",
    "softmax": "读三遍的那一版（2-9 动手里的 three_pass）",
    "rms_norm": "读两遍的那一版（2-10 动手里的 rms_two）",
}


def _sha(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _route_label(route: str) -> str:
    return agentlab._ROUTE_LABELS[route]


# ---------------------------------------------------------------- 一版实现

class Version:
    """一版实现：源码（报告、复核按它在新进程里重新编译）、启动配置和这个进程里能直接调用的函数。

    调用方式同工具箱：version(*输入, out=输出)，结果写进 out。checks 是最近一次 task.check 的结果。
    """

    def __init__(self, name: str, op: str, route: str, source: str | None, options: dict, fn: Callable,
                 note: str = ""):
        self.name, self.op, self.route = name, op, route
        self.source, self.options, self.fn, self.note = source, options, fn, note
        self.checks: CheckReport | None = None

    def __call__(self, *inputs, out):
        return self.fn(*inputs, out=out, **self.options)

    @property
    def sha256(self) -> str | None:
        """源码的指纹（SHA-256）：别人拿到你说的那份源码，算一下就知道是不是同一份。"""
        return _sha(self.source) if self.source is not None else None

    def __repr__(self) -> str:
        options = "、".join(f"{key}={value!r}" for key, value in self.options.items()) or "默认"
        checked = "还没校验" if self.checks is None else f"校验 {self.checks.passed}/{self.checks.total}"
        return f"Version（{self.name} · {self.op} · {_route_label(self.route)} · 配置 {options} · {checked}）"


def _options(route: str, options: Mapping) -> dict:
    """启动配置：HIP 只有 block（每组几个线程），Triton 是传给启动函数的关键字参数（例如 num_warps）。"""
    result = {}
    for key, value in options.items():
        if not key.isidentifier() or isinstance(value, (list, dict, tuple, set)) or value is None:
            raise ValueError(f"配置 {key}={value!r} 写法不对：名字是标识符，值是一个数（或者字符串、True/False）")
        result[key] = value
    if route == "hip":
        unknown = set(result) - {"block"}
        if unknown:
            raise ValueError(f"HIP 版的配置只有 block（每组几个线程），没有 {'、'.join(sorted(unknown))}")
        block = result.get("block")
        if block is not None and (isinstance(block, bool) or not isinstance(block, int) or not 0 < block <= 1024):
            raise ValueError("block 要是 1 到 1024 的整数，还要是 wave 大小的整数倍（softmax、rms_norm）")
    return result


def _source_of(fn, op: str, route: str) -> str:
    """一版实现的源码：HIP 是 %%hip 单元里的 kernel；Triton 是定义启动函数的那个单元（kernel 要和它写在一起）。"""
    spec = agentlab._OPS[op]
    if route == "hip":
        source = getattr(fn, "source", None)
        if not isinstance(source, str):
            raise TypeError(f"HIP 版要交 %%hip 单元编出来的 kernel（例如 {op}），不是 {type(fn).__name__}")
        preset, entry = getattr(fn, "preset", None), (getattr(fn, "build_config", None) or {}).get("entry")
        if preset != spec["preset"] or entry != op:
            raise ValueError(f"这个 kernel 是按 {preset} 写法、入口 {entry} 编的；{op} 要用 --preset {spec['preset']} "
                             f"--entry {op}，照任务卡上的约定写")
        return source
    if not callable(fn) or getattr(fn, "__name__", None) != op:
        raise TypeError(f"Triton 版要交启动函数 {spec['launcher']}，名字就叫 {op}")
    code = getattr(fn, "__code__", None)
    text = "".join(linecache.getlines(code.co_filename)) if code is not None else ""
    if f"def {op}(" not in text:
        raise ValueError(f"找不到定义 {op} 的那段源码：启动函数和它的 kernel 要写在同一个单元里")
    return _TRITON_HEADER + text


def _trap(op: str) -> tuple[Callable, str]:
    """这个算子最常见的错，用 PyTorch 写成一个函数（结果写进 out），和一句说明。"""
    import torch.nn.functional as F

    if op == "bias_gelu":
        def trap(x, b, *, out):
            return out.copy_(F.gelu(x + b, approximate="tanh"))

        return trap, '用 tanh 近似公式算 GELU（F.gelu(v, approximate="tanh")，2-5 里分步写的就是它）；参考答案按 erf 算'
    if op == "softmax":
        def trap(x, *, out):
            return out.copy_(torch.exp(x) / torch.exp(x).sum(-1, keepdim=True))

        return trap, "照公式直接算：exp(x) 除以这一行的 exp(x) 之和，没先减这一行的最大值"

    def trap(x, w, *, out):
        return out.copy_(x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / 4096 + 1e-5) * w)

    return trap, "列数写死成 4096：mean(x²) 用这一行的平方和除以 4096 算"


# ---------------------------------------------------------------- 任务

class Task:
    """铸造城 Boss 的任务：一个算子、一条路线。参考答案就是要打败的 torch 写法；校验、计时、报告都按同一个任务。

    device="cpu"、data（缩小的任务：shapes、timing、warmup、repeat、seed，同 agentlab.op_task）、timeouts 只给没有
    GPU 的单测和冒烟用。pairs 是报告测多少轮。
    """

    def __init__(self, op: str, route: str, *, device: str = "cuda", data: Mapping | None = None, pairs: int = PAIRS,
                 timeouts: Mapping[str, float] | None = None):
        if op not in agentlab._OPS:
            raise ValueError(f'OP 只能是 {"、".join(repr(name) for name in OPS)} 之一，现在是 {op!r}')
        if route not in agentlab._ROUTES:
            raise ValueError(f'ROUTE 只能是 "hip" 或 "triton"，现在是 {route!r}')
        if isinstance(pairs, bool) or not isinstance(pairs, int) or not 5 <= pairs <= 1000:
            raise ValueError("pairs 要是 5 到 1000 的整数")
        self.op, self.route, self.device, self.pairs = op, route, device, pairs
        self.tools = agentlab.Toolbox(route, op=op, device=device, task=dict(data) if data else None, timeouts=timeouts)
        self.spec = agentlab._OPS[op]
        self._timing: tuple | None = None

    # ------------------------------------------------------------ 起点、常见的错、一版实现

    @property
    def start(self) -> str:
        """Agent 的起点（源码）：对，但还不够快。"""
        return agentlab._loop_sources(self.op, self.route)["start"]

    @property
    def trap(self) -> Version:
        """这个算子最常见的错，用 PyTorch 写成一个函数：交给 task.check，看同一套校验查得出什么。"""
        fn, note = _trap(self.op)
        return Version("trap", self.op, self.route, None, {}, fn, note)

    def version(self, fn, *, name: str = "mine", **options) -> Version:
        """一版实现。fn 是 %%hip 单元编出来的 kernel、Triton 的启动函数，或者一段完整的源码（字符串：HIP 版要编译，
        要等一会儿）。options 是启动配置，校验、比较、报告都带着它：HIP 是 block，Triton 是启动函数的关键字参数。"""
        if not isinstance(name, str) or not name.isidentifier() or name in ("torch", "copy"):
            raise ValueError("name 要是标识符，不能叫 torch、copy（对比表里已经有这两行）")
        options = _options(self.route, options)
        if isinstance(fn, str):
            if not fn.strip():
                raise ValueError("源码是空的")
            return Version(name, self.op, self.route, fn, options, self._build(fn, name))
        return Version(name, self.op, self.route, _source_of(fn, self.op, self.route), options, fn)

    def _build(self, source: str, name: str) -> Callable:
        """在这个进程里编译一段源码，交回能调用的 kernel 或启动函数（工作进程里也是这样编的）。"""
        if self.route == "hip":
            from . import hip

            return hip.compile_kernel(name, source, preset=self.spec["preset"], entry=self.op)
        path = artifact_root() / "boss" / "sources" / f"{name}-{_sha(source)[:12]}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")  # Triton 要读得到 kernel 的源码文件
        module = types.ModuleType(f"hello_gpu_boss_{name}")
        module.__file__ = str(path)
        exec(compile(source, str(path), "exec"), module.__dict__)
        fn = getattr(module, self.op, None)
        if not callable(fn):
            raise ValueError(f"源码里没有 {self.op}：要定义启动函数 {self.spec['launcher']}")
        return fn

    # ------------------------------------------------------------ 校验、比较

    def _feed(self, args, *, pad: bool) -> list:
        """hg.check 生成的输入 → 这个算子的输入：softmax 的 x 整行加减 1000（同 2-9），pad 时后面再接一段 0。"""
        if self.op != "softmax":
            return list(args)
        shifted = agentlab._shifted(args[0])
        return [lab._padded(shifted) if pad else shifted]

    def check(self, version) -> CheckReport:
        """七种形状校验（hg.check，guard=True）：每种形状换两组随机数各比一次，查越界写和没写到的位置。"""
        version = self._own(version)
        if version.note:
            print(f"{version.name}：{version.note}")
        shapes = [case[0] if len(case) == 1 else case for case in self.tools.task["shapes"]]

        def run(*args, out):
            return version(*self._feed(args, pad=True), out=out)

        def reference(*args):
            return agentlab._op_reference(self.op, self._feed(args, pad=False))

        report = lab.check(run, reference, shapes, guard=True, seed=self.tools.task["seed"], device=self.device)
        version.checks = report
        return report

    def _timing_data(self) -> tuple:
        """计时用的数据（同报告的那一份：同一个种子造的），和两块输出：你的版本写一块，拷贝写一块。"""
        if self._timing is None:
            target = torch.device(self.device)
            generator = torch.Generator().manual_seed(agentlab._seed(self.tools.task) + 1)
            inputs = agentlab._op_inputs(self.op, self.tools.task["timing"], generator, target)
            self._timing = (inputs, torch.empty_like(inputs[0]), torch.empty_like(inputs[0]))
        return self._timing

    def compare(self, version):
        """在计时的数据上和 torch、拷贝一遍 x 比（hg.compare，基线是 torch）。没过七种形状校验的版本不计时（守门）。"""
        version = self._own(version)
        inputs, out, copied = self._timing_data()
        lines = {"torch": lambda: agentlab._op_reference(self.op, inputs), "copy": lambda: copied.copy_(inputs[0])}
        total = len(self.tools.task["shapes"])
        if version.checks is not None and version.checks.all_passed:
            lines[version.name] = lambda: version(*inputs, out=out)
        else:
            print(f"{version.name} 还没过 {total} 种形状的校验：不计时（守门）。先运行 task.check({version.name})，"
                  f"{total} 种全 ✓ 再来比。下面只有 torch 和拷贝。")
        return lab.compare(lines, bytes_moved=agentlab._op_bytes(inputs))

    def _own(self, version) -> Version:
        if not isinstance(version, Version):
            raise TypeError("要交 task.version(...) 包好的一版实现，例如 mine = task.version(softmax, **config)")
        if (version.op, version.route) != (self.op, self.route):
            raise ValueError(f"这一版是 {version.op} · {_route_label(version.route)}的，任务是 {self.op} · "
                             f"{_route_label(self.route)}")
        return version

    # ------------------------------------------------------------ Agent

    def loop(self, **settings) -> agentlab.Loop:
        """2-13 的闭环，同一个任务：起点是 task.start，裁决、停止的规则同 2-13（settings 同 agentlab.Loop）。"""
        return agentlab.Loop(self.tools, **settings)

    def recorded(self) -> agentlab.Recorded:
        """录好的 Agent 候选（示意轨迹）：思考、改了什么、源码，回放时不调用大模型。"""
        return agentlab.recorded(self.route, op=self.op)

    # ------------------------------------------------------------ 报告

    def _agent(self, agent) -> tuple[str | None, dict | None]:
        """Agent 交的版本：闭环最后的当前版本、在线运行最后交的源码，或者直接一段源码；交回（源码，来历）。"""
        if agent is None:
            return None, None
        if isinstance(agent, agentlab.Loop):
            if (agent.tools.op, agent.tools.route) != (self.op, self.route):
                raise ValueError("这个闭环不是同一个任务的：用 task.loop() 建")
            ledger = [{"candidate": row["candidate"], "note": row["note"], "accepted": row["observation"]["accepted"]}
                      | {key: row["observation"][key] for key in ("reason", "gain", "noise") if key in row["observation"]}
                      for row in agent.ledger]
            return agent.incumbent, {"kind": "loop", "start_sha256": _sha(agent.start), "stopped": agent.stopped,
                                     "accepted": sum(row["accepted"] for row in ledger), "candidates": ledger}
        if isinstance(agent, agentlab.AgentRun):
            if agent.task != self.op or agent.route != self.route:
                raise ValueError("这次 Agent 运行不是同一个任务的")
            if not agent.final:
                raise ValueError("这次 Agent 运行没有交出源码")
            return agent.final, {"kind": agent.planner, "model": agent.meta.get("model"), "steps": len(agent.steps)}
        if isinstance(agent, str) and agent.strip():
            return agent, {"kind": "source"}
        raise TypeError("agent 要是 task.loop() 跑完的闭环、agentlab.run_loop 交回的结果，或者一段源码")

    def report(self, mine, *, agent=None) -> Report:
        """交一份可复核的报告：新进程里，你的版本和 Agent 的版本各编译一次、各过一遍七种形状；你的版本过了，再和 torch
        在计时的数据上轮流测 pairs 轮，最后量拷贝一遍 x。报告存成 JSON（源码、配置、任务、这张卡和软件版本、每一轮
        的耗时），交回 Report：checks、metrics() 交成绩用。"""
        mine = self._own(mine)
        if mine.source is None:
            raise ValueError(f"{mine.name} 没有源码（例如 task.trap），报告要能在新进程里重新编译")
        source, origin = self._agent(agent)
        who = "你的版本和 Agent 的版本" if source else "你的版本"
        print(f"复测：新进程里，{who}各编译一次、各过一遍 {len(self.tools.task['shapes'])} 种形状，再和 torch 轮流测 "
              f"{self.pairs} 轮。HIP 版没编译过的源码要先编译，要等一会儿。")
        observed = self.tools._run("report", mine.source, options=mine.options, agent=source, pairs=self.pairs)
        data = _report_data(self.op, self.route, self.tools.task, self.pairs, mine.source, mine.options, source, origin,
                            observed)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = artifact_root() / "boss" / f"{stamp}-{self.op}-{self.route}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report = Report(data, path)
        print(report)
        return report

    def __repr__(self) -> str:
        spec, task = self.spec, self.tools.task
        shapes = "、".join(agentlab._shape_text(case[0]) for case in task["shapes"])
        data = f"；{spec['data']}" if spec["data"] else ""
        sizes = [math.prod(shape) for shape in task["timing"]]
        least = 4 * (2 * sizes[0] + sum(sizes[1:]))
        lines = [f"铸造城 Boss · {_route_label(self.route)} · {spec['title']}",
                 f"算什么：{spec['formula']}",
                 f"参考答案，也是要打败的对手：{spec['reference']}（同一张卡、同一份数据上比）",
                 f"校验：{len(task['shapes'])} 种形状（{shapes}）{data}；FP32 的默认误差，输出前后留护栏，"
                 "每种形状换两组随机数各比一次",
                 f"计时：{agentlab._shape_text(task['timing'][0])}，和 torch、拷贝一遍 x 比；有效带宽按最少要搬的 "
                 f"{lab._bytes(least)} 算（每个输入读一遍、结果写一遍）",
                 f"你这条路线的约定：{self.tools.contract}",
                 f"Agent 的起点：{_START_NOTES[self.op]}，对，但还不够快"]
        stars = _stars()
        if stars:
            lines.append("三颗星（关卡页按报告里的数算）：")
            lines += [f"  ★{number} {plain(star['text'])}" for number, star in enumerate(stars, 1)]
        return "\n".join(lines)


def task(op: str, route: str, **kwargs) -> Task:
    """铸造城 Boss 的任务：op 是 "bias_gelu"、"softmax" 或 "rms_norm"，route 是 "hip" 或 "triton"。显示它就是任务卡。"""
    return Task(op, route, **kwargs)


def _stars() -> list[dict]:
    """outline.json 里本关的三颗星；不在仓库里运行时没有。"""
    path = lab._repo_file("docs", "course", "outline.json")
    if path is None:
        return []
    outline = json.loads(path.read_text(encoding="utf-8"))
    stage = next((item for item in outline.get("stages", []) if item.get("id") == STAGE), {})
    return list((stage.get("lab") or {}).get("stars", []))


# ---------------------------------------------------------------- 报告的数据

def _report_data(op: str, route: str, task_spec: Mapping, pairs: int, source: str, options: Mapping,
                 agent: str | None, origin: Mapping | None, observed: Mapping) -> dict:
    """工作进程交回的观察 → 报告（JSON）。每一版的中位数、p10、p90 按每一轮的毫秒数算；比 torch 快不快看配对改进的
    中位数：改进 = (torch − 这一版) ÷ torch，不小于噪声带（torch 自己和自己比，同 2-13）才算快。改进和噪声带都按报告里
    写的有效数字比，结论和关卡页按 gain ÷ noise 算的星一致。"""
    versions = {"mine": {"source": source, "sha256": _sha(source), "options": dict(options)}}
    if agent is not None:
        versions["agent"] = {"source": agent, "sha256": _sha(agent), "options": {}, "origin": dict(origin or {})}
    data = {"version": REPORT_VERSION, "stage": STAGE, "op": op, "route": route,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": observed.get("device"), "env": observed.get("env"), "task": dict(task_spec), "pairs": pairs,
            "rule": (f"新进程里，每一版先过 {len(task_spec['shapes'])} 种形状的校验（输出前后留护栏）；你的版本过了，才在 "
                     f"{agentlab._shape_text(task_spec['timing'][0])} 上和 torch 轮流计时：torch 跑两次（量噪声）、每一版各跑"
                     f"一次算一轮，谁先谁后每轮换一次，测 {pairs} 轮；每次调用之前先换掉缓存（同 2-3 的冷缓存），单独计时。"
                     "配对改进的中位数不小于噪声带，才算比 torch 快（同 2-13）。"),
            "versions": versions}
    if observed.get("ok") is not True:  # 工作进程没做完：崩了、超时了，或者环境有问题
        failure = {key: value for key, value in observed.items() if key not in ("tool", "seconds")}
        data["error"] = failure
        for version in versions.values():
            version["check"] = failure
        return data
    for name, version in versions.items():
        version["check"] = observed["versions"].get(name, {"ok": False, "message": "没有校验结果"})
    if not observed.get("timed"):
        return data
    times = observed["times"]
    torch_times = times["torch"]
    noise = agentlab._round(max(agentlab._noise_band(list(zip(torch_times, times["again"]))), NOISE_FLOOR), 3)
    data |= {"shape": observed["shape"], "bytes": observed["bytes"], "copy_ms": observed["copy_ms"],
             "torch": _spread_of(torch_times) | {"noise": noise}, "times": times}
    for name, version in versions.items():
        if name not in times:
            continue
        gain = agentlab._round(statistics.median(agentlab._pair_gains(list(zip(torch_times, times[name])))), 3)
        summary = _spread_of(times[name])
        version |= summary | {"gbps": agentlab._round(observed["bytes"] / summary["median_ms"] / 1e6), "gain": gain,
                              "verdict": "faster" if gain >= noise else "slower" if gain <= -noise else "same"}
    return data


def _spread_of(values: list[float]) -> dict:
    ordered = sorted(values)
    return {key: agentlab._round(agentlab._quantile(ordered, q)) for key, q in
            (("median_ms", 0.5), ("p10_ms", 0.1), ("p90_ms", 0.9))}


def _check_text(check: Mapping, *, brief: bool = False) -> str:
    """一版的校验结果：✓ 7/7，或者 ✗、停在哪一步和那句说明；brief 时只写到停在哪个形状。"""
    if check.get("ok") is True:
        return f"✓ {check['passed']}/{check['total']}"
    where = f"停在{agentlab._STAGE_NAMES.get(check.get('stage'), check.get('stage') or '某一步')}"
    count = f" {check['passed']}/{check['total']}" if "total" in check else ""
    if brief:
        return f"✗{count}（{where}" + (f" · {check['shape']}）" if check.get("shape") else "）")
    return f"✗{count}（{where}：{check.get('message', check.get('reason', ''))}）"


def _origin_text(origin: Mapping | None) -> str:
    if not origin:
        return ""
    if origin.get("kind") == "loop":
        return f"（2-13 的闭环：交了 {len(origin.get('candidates', []))} 个候选，收下 {origin.get('accepted', 0)} 个）"
    if origin.get("kind") == "online":
        return f"（在线 Agent：{origin.get('model') or '模型没有写'}，{origin.get('steps', 0)} 步）"
    return ""


class Report:
    """一份报告：data 是写进 JSON 的全部内容，path 是 JSON 的位置。checks、metrics() 交成绩用。"""

    def __init__(self, data: Mapping, path: Path | None):
        self.data, self.path = dict(data), path

    @property
    def checks(self) -> CheckReport:
        """每一版、每种形状一条（你的版本在前）：都对才拿得到 ★1。没查到的形状（前面的形状没过、没编译过）算没过。"""
        labels = [agentlab._shape_text(case[0]) for case in self.data["task"]["shapes"]]
        cases = []
        for name, version in self.data["versions"].items():
            check = version.get("check", {})
            if check.get("ok") is True:
                cases += [CheckCase(f"{_WHO[name]} · {label}", True) for label in labels]
                continue
            passed = check.get("passed", 0) if check.get("stage") == "check" else 0
            for index, label in enumerate(labels):
                reason = (None if index < passed else check.get("message", "没有校验结果") if index == passed
                          else "前面的形状没过，后面的没再查")
                cases.append(CheckCase(f"{_WHO[name]} · {label}", index < passed, None, reason))
        return CheckReport(tuple(cases))

    def metrics(self) -> dict[str, float]:
        """交成绩用的数（都在这次复测里量的）：你的版本的 median_ms、p10_ms、p90_ms、gbps，torch_ms，Agent 版本的
        agent_ms，拷贝一遍 x 的 copy_ms；噪声带 noise，和比 torch 快的那几版的配对改进的中位数（你的版本是 gain，Agent 的
        版本是 agent_gain：不快时没有，凭证里的数都要是正数）。gain ÷ noise 不小于 1，就是报告里「比 torch 快」的结论。
        你的版本没过校验时报告不计时，这些数都没有。

        耗时按报告里每一轮的毫秒数现算（同一种分位数算法），不用报告里只留 4 位有效数字的 median_ms：凭证里的数要和
        报告里的原始样本对得上（实验档案馆按样本核对）。"""
        result = {}
        data = self.data
        mine, agent = data["versions"]["mine"], data["versions"].get("agent")
        times = data.get("times") or {}

        def spread(name: str) -> dict:
            ordered = sorted(times[name])
            return {key: agentlab._quantile(ordered, q) for key, q in
                    (("median_ms", 0.5), ("p10_ms", 0.1), ("p90_ms", 0.9))}

        if "median_ms" in mine:
            result |= spread("mine")
            result["gbps"] = data["bytes"] / result["median_ms"] / 1e6
        if "torch" in data:
            result |= {"torch_ms": spread("torch")["median_ms"], "noise": data["torch"]["noise"]}
        if agent is not None and "median_ms" in agent:
            result["agent_ms"] = spread("agent")["median_ms"]
        if "copy_ms" in data:
            result["copy_ms"] = data["copy_ms"]
        for key, version in (("gain", mine), ("agent_gain", agent)):
            if version is not None and version.get("gain", 0) > 0:
                result[key] = version["gain"]
        return result

    def __repr__(self) -> str:
        data = self.data
        spec = agentlab._OPS[data["op"]]
        device, env = data.get("device") or {}, data.get("env") or {}
        lines = [f"报告 · 铸造城 Boss · {spec['title']} · {_route_label(data['route'])}"]
        if device:
            card = f"{device.get('name')}（{device.get('gfx')}，{device.get('cus')} CU）" if device.get("gfx") else device.get("name")
            lines.append(f"在 {card} 上，新进程里复测；ROCm {env.get('rocm') or '未知'} · PyTorch {env.get('torch')} · "
                         f"Triton {env.get('triton') or '未找到'}")
        lines.append(f"校验（{len(data['task']['shapes'])} 种形状，同任务卡）：")
        for name, version in data["versions"].items():
            origin = _origin_text(version.get("origin")) if name == "agent" else ""
            lines.append(f"  {_WHO[name]}：{_check_text(version.get('check', {}))}{origin}")
        if "error" in data:
            lines.append(f"复测没做成：{data['error'].get('message', data['error'].get('reason'))}")
        elif "torch" not in data:
            lines.append("你的版本没过校验：报告只记下校验的结果，没有计时。先把挑战里的 kernel 改对，再交报告。")
        else:
            torch_row = data["torch"]
            lines.append(f"计时：{data['shape']}，torch 跑两次（量噪声）、每一版各跑一次算一轮，测 {data['pairs']} 轮，"
                         "谁先谁后每轮换一次，每次调用之前先换掉缓存：")
            rows = [["", "中位数 ms", "p10 ms", "p90 ms", "带宽 GB/s", "比 torch（配对改进的中位数）", "结论"],
                    ["torch", f"{torch_row['median_ms']:.4g}", f"{torch_row['p10_ms']:.4g}", f"{torch_row['p90_ms']:.4g}",
                     f"{data['bytes'] / torch_row['median_ms'] / 1e6:.1f}", "—",
                     f"噪声带 ±{agentlab._pct(torch_row['noise'], sign=False)}"]]
            for name, version in data["versions"].items():
                if "median_ms" in version:
                    rows.append([_WHO[name], f"{version['median_ms']:.4g}", f"{version['p10_ms']:.4g}",
                                 f"{version['p90_ms']:.4g}", f"{version['gbps']:.1f}", agentlab._pct(version["gain"]),
                                 _VERDICTS[version["verdict"]]])
                elif version.get("check", {}).get("ok") is not True:
                    rows.append([_WHO[name], "—", "—", "—", "—", "—", "没过校验，不计时"])
            rows.append(["拷贝一遍 x", f"{data['copy_ms']:.4g}", "", "", f"{data['bytes'] / data['copy_ms'] / 1e6:.1f}",
                         "", "屋顶"])
            lines.append(lab._aligned(rows, right={1, 2, 3, 4, 5}, indent="  "))
        if self.path is not None:
            lines.append(f"报告存在：{self.path}")
            lines.append("里面有两版的源码和指纹（SHA-256）、配置、任务、这张卡和软件版本、每一轮的耗时；"
                         "boss.verify(路径) 在任何一张卡上重跑一遍。")
        return "\n".join(lines)


# ---------------------------------------------------------------- 复核

def _load_report(path: str | Path) -> dict:
    """读一份报告 JSON 并检查格式；格式不对时抛 ValueError，写明哪里不对。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if not isinstance(data, dict) or data.get("version") != REPORT_VERSION or data.get("stage") != STAGE:
        raise ValueError(f"{path}：不是 version {REPORT_VERSION} 的铸造城 Boss 报告")
    if data.get("op") not in agentlab._OPS:
        problems.append(f"op 要是 {'、'.join(OPS)} 之一")
    if data.get("route") not in agentlab._ROUTES:
        problems.append('route 要是 "hip" 或 "triton"')
    if not isinstance(data.get("task"), dict) or data["task"].get("name") != data.get("op"):
        problems.append("task 要是这个算子的任务")
    pairs = data.get("pairs")
    if isinstance(pairs, bool) or not isinstance(pairs, int) or not 5 <= pairs <= 1000:
        problems.append("pairs 要是 5 到 1000 的整数")
    versions = data.get("versions")
    if not isinstance(versions, dict) or "mine" not in versions or set(versions) - set(_WHO):
        problems.append("versions 要有 mine（Agent 的版本 agent 可以没有）")
        versions = {}
    for name, version in versions.items():
        if (not isinstance(version, dict) or not isinstance(version.get("source"), str)
                or not isinstance(version.get("sha256"), str) or not isinstance(version.get("options"), dict)):
            problems.append(f"{name} 要有 source、sha256 和 options")
    if problems:
        raise ValueError(f"{path}：" + "；".join(problems))
    return data


class Verification:
    """一次复核：ok 是结论有没有重现；rows 是每一项报告里、这一次的结果；report 是这一次重测的报告（没重测时是
    None）；problem 是没能下结论的原因（重跑没做成），能下结论时是 None。"""

    def __init__(self, ok: bool, rows: list[dict], report: Report | None, problem: str | None = None):
        self.ok, self.rows, self.report, self.problem = ok, rows, report, problem

    def __repr__(self) -> str:
        if self.ok:
            return "Verification（复核通过：校验结果和比 torch 的结论都重现了）"
        if self.problem:
            return f"Verification（复核没做成：{self.problem}）"
        failed = "、".join(row["item"] for row in self.rows if not row["same"])
        return f"Verification（复核没通过：{failed}）"


def verify(path: str | Path, *, device: str = "cuda", timeouts: Mapping[str, float] | None = None) -> Verification:
    """复核一份报告：先对指纹（报告里的源码有没有被改过），再在这张卡上、新进程里把同一个任务重跑一遍，比每一版的
    校验结果，和比 torch 的结论（快、慢、在噪声带里）。倍数每次、每张卡都不一样，只并排列出来，不比。"""
    data = _load_report(path)
    rows = [{"item": f"{_WHO[name]}的指纹", "reported": version["sha256"][:12], "again": _sha(version["source"])[:12],
             "same": _sha(version["source"]) == version["sha256"]} for name, version in data["versions"].items()]
    if not all(row["same"] for row in rows):
        _print_rows(rows)
        print("指纹对不上：报告里的源码被改过（或者指纹被改过），这份报告不能当证据。没有重跑。")
        return Verification(False, rows, None)
    tools = agentlab.Toolbox(data["route"], op=data["op"], device=device, task=data["task"], timeouts=timeouts)
    mine, agent = data["versions"]["mine"], data["versions"].get("agent")
    print(f"复核：在这张卡上，新进程里把同一个任务重跑一遍（{len(data['task']['shapes'])} 种形状、和 torch 轮流测 "
          f"{data['pairs']} 轮）。")
    observed = tools._run("report", mine["source"], options=mine["options"], agent=agent["source"] if agent else None,
                          pairs=data["pairs"])
    again = _report_data(data["op"], data["route"], tools.task, data["pairs"], mine["source"], mine["options"],
                         agent["source"] if agent else None, agent.get("origin") if agent else None, observed)
    if "error" in again and again["error"].get("reason") in ("environment", "timeout", "crashed"):
        problem = again["error"].get("message", again["error"].get("reason"))
        _print_rows(rows)
        print(f"复核没做成，没法下结论：{problem}")
        return Verification(False, rows, Report(again, None), problem)
    for name, version in data["versions"].items():
        now = again["versions"][name]
        rows.append({"item": f"{_WHO[name]}的校验", "reported": _check_text(version.get("check", {}), brief=True),
                     "again": _check_text(now.get("check", {}), brief=True),
                     "same": (version.get("check", {}).get("ok"), version.get("check", {}).get("passed"))
                     == (now.get("check", {}).get("ok"), now.get("check", {}).get("passed"))})
        if "verdict" in version or "verdict" in now:
            rows.append({"item": f"{_WHO[name]}比 torch", "reported": _verdict_text(version),
                         "again": _verdict_text(now), "same": version.get("verdict") == now.get("verdict")})
    _print_rows(rows)
    then, here = data.get("device") or {}, again.get("device") or {}
    if then != here:
        print(f"报告是在 {then.get('name')} 上测的，这次在 {here.get('name')} 上：倍数会不一样，只比结论。")
    ok = all(row["same"] for row in rows)
    print("复核通过：校验结果和比 torch 的结论都重现了。" if ok else
          "复核没通过：有结论没有重现（见上面的 ✗）。报告里的结论不能当证据，先查是哪一项、为什么。")
    return Verification(ok, rows, Report(again, None))


def _verdict_text(version: Mapping) -> str:
    """比 torch 的结论和配对改进的中位数，例如「比 torch 快（+12%）」；没计时的版本写「没计时」。"""
    if "verdict" not in version:
        return "没计时"
    return f"{_VERDICTS[version['verdict']]}（{agentlab._pct(version['gain'])}）"


def _print_rows(rows: list[dict]) -> None:
    cells = [["", "报告里", "这一次", ""]]
    cells += [[row["item"], row["reported"], row["again"], "✓" if row["same"] else "✗"] for row in rows]
    print(lab._aligned(cells, right=set()))

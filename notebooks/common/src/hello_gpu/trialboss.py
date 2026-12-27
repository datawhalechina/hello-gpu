"""试炼场 Boss：毕业考（关卡 trial-boss）的实验室接口。

一个照 Llama 2 参考实现（model.py）缩小的模型，前向里哪一处值得自己写 kernel？先用测量回答，再写、再和 3-11 的团队一起
往屋顶推，最后换进模型、用前向 A/B 证明收益，交一份谁都能复核的报告。

    net, h = boss.model()               模型和一批输入：同一个种子，权重和数据每次都一样
    prof = boss.profile(net, h)         前向的时间花在哪：torch.profiler 记几遍前向，按模块归到几处；每一处最少要搬多少字节、
                                        要算多少次，按这张卡的实测峰值（hg.peak）最快多快、最多能省多少
    task = boss.task(ROUTE, net, h)     任务卡：在模型里的形状上写一个 RMSNorm，对手是模型里照公式写的 6 个算子
    task.evidence(*版本)                硬件计数器作证（rocprofv3，3-3）：每个实现每次调用启动几个 kernel、几个 wave，
                                        从显存读进来、写回去多少字节
    task.version / check / compare      同铸造城 Boss：七种形状校验；在模型里的形状上和模型的写法、torch 的融合版、拷贝比
    task.ab(版本)                       换进模型：先核对前向的输出，再和原模型轮流测（前向 A/B）
    task.team(mine)、task.recorded()    3-11 的团队从你的版本开始往屋顶推；task.joint(team) 是团队最后的当前版本
    report = task.report(mine, joint=team, evidence=ev, profile=prof)
                                        新进程里复测，存成 JSON；report.checks、report.metrics() 交成绩
    boss.verify(report.path)            拿一份报告在这张卡上重跑一遍，看结论是不是一样

报告和复核在新的 Python 进程里跑（2-12 工具箱的工作进程，工具 trial_report）：两版源码各编译一次、各过一遍七种形状，再换进
同一个种子造的模型，前向的输出和按 FP64 算的原模型比；你的版本过了，才在模型里的形状上计时，再做前向 A/B。读计数器要让
rocprofv3 从头启动进程，另起进程（python -m hello_gpu.trialboss --counters），读数随报告存下，复核不重读。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import agentlab, lab, multiagent, profiling, rocprof
from . import boss as forge
from .lab import CheckCase, CheckReport
from .paths import artifact_root
from .stars import plain

#: 关卡 id：报告、通关凭证、录好的团队输出都用它。
STAGE = "trial-boss"
#: 本关的挑战做哪个算子（工具箱 agentlab._OPS 里的那一个）：模型里照公式写的 RMSNorm。
OP = "rms_norm"
#: 模型的大小，照 Llama 2 参考实现（meta-llama/llama 的 model.py）缩小：dim 是每个 token 的维数，heads 个注意力头，
#: hidden 是 SwiGLU 的中间层（照 model.py 的算法：4·dim 的三分之二，向上取 256 的整数倍），layers 层；一批 batch 条序列、
#: 每条 seq 个 token。
CONFIG = {"dim": 1024, "heads": 8, "hidden": 2816, "layers": 4, "batch": 16, "seq": 1024}
SEED = 0
#: RMSNorm 的 ε：同 model.py 的 ModelArgs.norm_eps，也是工具箱 rms_norm 的约定（kernel 里写死 1e-5f）。
EPS = 1e-5
#: 报告测多少轮。
PAIRS = 30
#: 报告 JSON 的格式版本。
REPORT_VERSION = 1
#: 噪声带最小按 0.01% 算（同铸造城 Boss：每次调用的耗时只记 5 位有效数字）。
NOISE_FLOOR = forge.NOISE_FLOOR
#: 换进模型以后，前向的输出和按 FP64 算的原模型比：rtol、atol 都是 1e-4（同 2-11：矩阵乘会把舍入误差放大一点）。
MODEL_TOLERANCE = 1e-4
#: 核对前向用的三种输入：(条数, 每条几个 token)，每个 token dim 维。
MODEL_SHAPES = ((1, 1), (2, 77), (1, 512))
#: task.evidence() 默认读的计数器：发出的 wave 数、从显存读进来的 KB、写回显存的 KB。
EVIDENCE_COUNTERS = ("SQ_WAVES_sum", "FETCH_SIZE", "WRITE_SIZE")
_COUNTER_NOTES = {"SQ_WAVES_sum": "发出的 wave 数", "FETCH_SIZE": "从显存读进来的 KB（1 KB = 1024 字节）",
                  "WRITE_SIZE": "写回显存的 KB"}
#: 读计数器：每个实现先热身 1 次，再调用这么多次，取每次调用读数之和的中位数。
_COUNTER_CALLS = 3
#: 前向里每个模块套的标注：hg.site:<位置>。profiler 记下的 kernel 按离它最近的标注归到一处。
_TAG = "hg.site:"
_RUN_TAG = "hg.boss.forward"
#: 前向里的几处：名字、怎么写的。「库」是 rocBLAS / hipBLASLt（矩阵乘）和 SDPA 选的后端（注意力）；「照公式」的几处，
#: 每一步是一个 PyTorch 算子，各自启动一个 kernel。
SITES = {
    "matmul": ("矩阵乘（每层 7 个 nn.Linear）", "库"),
    "attention": ("注意力（SDPA 和换布局）", "库"),
    "rms_norm": ("RMSNorm（照公式的 6 个算子）", "照公式"),
    "silu_mul": ("SwiGLU 门控（silu、相乘）", "照公式"),
    "residual": ("残差相加", "照公式"),
    "other": ("别的", "—"),
}
_WHO = {"mine": "你的版本", "joint": "联合版本"}
_IMPL_LABELS = {"model": "模型里的写法（照公式的 6 个算子）", "torch": "torch 的融合版（F.rms_norm）"}
_VERDICTS = {"faster": "比原模型快", "same": "在噪声带里", "slower": "比原模型慢"}
_KERNEL_VERDICTS = {"faster": "比模型的写法快", "same": "在噪声带里", "slower": "比模型的写法慢"}


def _route_label(route: str) -> str:
    return agentlab._ROUTE_LABELS[route]


def _shape_text(shape) -> str:
    return agentlab._shape_text(shape)


# ---------------------------------------------------------------- 模型

def _eager(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """模型里的 RMSNorm，照 Llama 2 参考实现的公式一步一步写：pow、mean、加 ε、rsqrt、乘、再乘 w，6 个 kernel。"""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


class RMSNorm(nn.Module):
    """照 Llama 2 参考实现写的 RMSNorm（model.py 的 RMSNorm._norm）：一次调用 6 个 PyTorch 算子。"""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return _eager(x, self.weight)


class Attention(nn.Module):
    """因果注意力：q、k、v、o 四个不带偏置的 nn.Linear。model.py 先乘出 s × s 的分数矩阵、再 softmax，这里换成 3-9 的
    F.scaled_dot_product_attention；model.py 还要先给 q、k 转 RoPE，这里省掉了：它是几个照公式写的算子，不改变找热点的办法。"""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(dim, dim, bias=False) for _ in range(4))

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = (w(x).view(b, s, self.heads, d // self.heads).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(o.transpose(1, 2).reshape(b, s, d))


class FeedForward(nn.Module):
    """SwiGLU 的 MLP（model.py 的 FeedForward）：w2(silu(w1(x)) · w3(x))，三个不带偏置的 nn.Linear。"""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    """一层（model.py 的 TransformerBlock）：先 RMSNorm、注意力、加回残差，再 RMSNorm、MLP、加回残差。"""

    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.attention_norm, self.attention = RMSNorm(dim), Attention(dim, heads)
        self.ffn_norm, self.feed_forward = RMSNorm(dim), FeedForward(dim, hidden)

    def forward(self, x):
        h = x + self.attention(self.attention_norm(x))
        return h + self.feed_forward(self.ffn_norm(h))


class Model(nn.Module):
    """layers 层，最后再 RMSNorm 一次。输入是每个 token 的向量（没有词表那一层：本关只看前向里的计算）。"""

    def __init__(self, dim: int, heads: int, hidden: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList(Block(dim, heads, hidden) for _ in range(layers))
        self.norm = RMSNorm(dim)
        self.config: dict = {}
        self.seed: int | None = None

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


def _config(overrides: Mapping) -> dict:
    unknown = set(overrides) - set(CONFIG)
    if unknown:
        raise ValueError(f"不认识的设置 {'、'.join(sorted(unknown))}：只有 {'、'.join(CONFIG)}")
    config = CONFIG | dict(overrides)
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} 要是正整数，现在是 {value!r}")
    if config["dim"] % config["heads"]:
        raise ValueError(f"dim（{config['dim']}）要是 heads（{config['heads']}）的整数倍：每个头分到一样多的维数")
    return config


def _build(config: Mapping, seed: int, device) -> tuple[Model, torch.Tensor]:
    """按设置和种子造模型和一批输入：都在 CPU 上生成再搬到 device，同一个种子每次都一样（报告的工作进程也这样造）。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Model(config["dim"], config["heads"], config["hidden"], config["layers"])
        for module in net.modules():
            if isinstance(module, RMSNorm):  # 当成训练过的权重：不全是 1（同 2-11）
                module.weight.data = 1 + 0.1 * torch.randn(config["dim"])
        h = torch.randn(config["batch"], config["seq"], config["dim"])
    net = net.to(device).requires_grad_(False).eval()
    net.config, net.seed = dict(config), seed
    return net, h.to(device)


def _parameters(config: Mapping) -> int:
    d, hidden, layers = config["dim"], config["hidden"], config["layers"]
    return layers * (4 * d * d + 3 * d * hidden + 2 * d) + d


def model(*, seed: int = SEED, device: str = "cuda", **config) -> tuple[Model, torch.Tensor]:
    """照 Llama 2 参考实现缩小的模型，和一批输入 h：交回 (模型, h)。config 可以改 CONFIG 里的几项（练习用），
    seed 定权重和输入。模型只做前向：参数不要梯度。"""
    config = _config(config)
    if torch.device(device).type == "cuda":
        lab._require_gpu("boss.model()")
    net, h = _build(config, seed, device)
    count = _parameters(config)
    print(f"模型：照 Llama 2 参考实现（model.py）缩小，{config['layers']} 层，每个 token {config['dim']} 维，"
          f"{config['heads']} 个注意力头，SwiGLU 的中间层 {config['hidden']} 维；参数 {lab._amount(count, '个')}"
          f"（FP32，{lab._bytes(4 * count)}），权重由种子 {seed} 生成")
    print(f"  每一层：RMSNorm → 注意力（因果）→ 加回残差 → RMSNorm → SwiGLU 的 MLP → 加回残差；最后再 RMSNorm 一次")
    print(f"输入 h：{config['batch']} 条序列 × {config['seq']} 个 token × {config['dim']} 维（FP32，"
          f"{lab._bytes(4 * h.numel())}）")
    return net, h


def _check_model(net) -> None:
    if not isinstance(net, Model) or not net.config:
        raise TypeError("要交 boss.model() 造的模型：net, h = boss.model()")


def _check_input(net: Model, h) -> None:
    if not isinstance(h, torch.Tensor) or h.dim() != 3 or h.shape[-1] != net.config["dim"]:
        raise ValueError(f"h 要是 (条数, token 数, {net.config['dim']}) 的 Tensor：boss.model() 交回的第二个")


class _Swapped(nn.Module):
    """换上去的 RMSNorm：权重沿用原来那个的（同一个 Parameter），计算交给一版 kernel，call(x, w, out) 把结果写进 out。"""

    def __init__(self, old: RMSNorm, call: Callable, name: str):
        super().__init__()
        self.weight = old.weight
        self.call, self.name = call, name

    def forward(self, x):
        out = torch.empty_like(x)
        self.call(x, self.weight, out)
        return out

    def extra_repr(self) -> str:
        return f"换上 {self.name}"


def swap(net: nn.Module, make: Callable[[nn.Module], nn.Module], kind: type = RMSNorm) -> nn.Module:
    """复制一份模型的架子，把里面每个 kind 类型的模块（默认 RMSNorm）换成 make(原来那个)。权重不复制，和原模型共用；
    原模型不动，留着比。"""
    if not callable(make):
        raise TypeError("make 要是函数：拿到原来的模块，交回换上去的模块")

    def clone(module):
        if isinstance(module, kind):
            return make(module)
        twin = copy.copy(module)
        for key, value in vars(module).items():  # 参数表、钩子表这些都另拷一份：往复制品上挂钩子，不碰原模型
            if isinstance(value, (dict, set)):
                twin.__dict__[key] = copy.copy(value)
        twin.__dict__["_modules"] = {name: None if child is None else clone(child)
                                     for name, child in module._modules.items()}
        return twin

    return clone(net)


def _swapped(net: Model, call: Callable, name: str) -> nn.Module:
    return swap(net, lambda old: _Swapped(old, call, name))


# ---------------------------------------------------------------- 前向的时间花在哪

def _site_of(module: nn.Module) -> str | None:
    if isinstance(module, (RMSNorm, _Swapped)):
        return "rms_norm"
    if isinstance(module, Attention):
        return "attention"
    if isinstance(module, FeedForward):
        return "silu_mul"
    if isinstance(module, nn.Linear):
        return "matmul"
    if isinstance(module, Block):
        return "residual"
    if isinstance(module, Model):
        return "other"
    return None


class _SiteMarks:
    """前向时给每个模块套一个 record_function（名字是 hg.site:<位置>）：模块里启动的 kernel，离它最近的标注就是它属于
    哪一处。nn.Linear 套在 FeedForward、Attention 里面，所以矩阵乘归矩阵乘，剩下的 silu、相乘归 SwiGLU 门控。"""

    def __init__(self, net: nn.Module):
        self.net, self.handles, self.stack = net, [], []

    def __enter__(self):
        for module in self.net.modules():
            site = _site_of(module)
            if site is not None:
                self.handles.append(module.register_forward_pre_hook(self._enter(site)))
                self.handles.append(module.register_forward_hook(self._exit))
        return self

    def _enter(self, site: str):
        def hook(module, args):
            mark = torch.profiler.record_function(_TAG + site)
            mark.__enter__()
            self.stack.append(mark)
        return hook

    def _exit(self, module, args, output):
        self.stack.pop().__exit__(None, None, None)

    def __exit__(self, *error):
        while self.stack:  # 前向出错时还没关上的标注
            self.stack.pop().__exit__(None, None, None)
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _site_times(line: Mapping) -> dict[str, dict]:
    """一遍前向（lab._trace_runs 整理好的一行）里，每个 kernel 归到哪一处：从启动它的算子往上找最近的 hg.site: 标注，
    找不到算「别的」。交回 {位置: {"kernels": 个数, "us": 微秒数, "names": {kernel 的短名: 个数}}}。"""
    ops, result = line["ops"], {}
    for event in line["gpu"]:
        if event["kind"] != "kernel":
            continue
        index, site = event["op"], "other"
        while index is not None:
            name = ops[index]["name"]
            if name.startswith(_TAG):
                site = name[len(_TAG):]
                break
            index = ops[index]["parent"]
        entry = result.setdefault(site if site in SITES else "other", {"kernels": 0, "us": 0.0, "names": {}})
        entry["kernels"] += 1
        entry["us"] += event["dur"]
        short = lab._short_kernel(event["name"])
        entry["names"][short] = entry["names"].get(short, 0) + 1
    return result


def _bill(config: Mapping) -> dict[str, dict]:
    """一次前向里每一处按算法最少要搬的字节和要算的次数（FP32 一个数 4 字节）：每个输入读一遍、结果写一遍；矩阵乘一次
    乘加算 2 次；因果注意力只算一半的 q·k（flash 那样不写出 s × s 的分数矩阵，3-9）。calls 是一次前向里调用几次。"""
    d, hidden, heads, layers = config["dim"], config["hidden"], config["heads"], config["layers"]
    b, s = config["batch"], config["seq"]
    t = b * s

    def linear(k: int, n: int) -> tuple[int, int]:
        return 2 * t * k * n, 4 * (t * k + k * n + t * n)

    q, up, down = linear(d, d), linear(d, hidden), linear(hidden, d)
    return {
        "matmul": {"calls": 7 * layers, "flops": layers * (4 * q[0] + 2 * up[0] + down[0]),
                   "bytes": layers * (4 * q[1] + 2 * up[1] + down[1])},
        "attention": {"calls": layers, "flops": layers * 2 * b * s * s * d, "bytes": layers * 4 * 4 * t * d},
        "rms_norm": {"calls": 2 * layers + 1, "flops": (2 * layers + 1) * 4 * t * d,
                     "bytes": (2 * layers + 1) * 4 * (2 * t * d + d)},
        "silu_mul": {"calls": layers, "flops": layers * 4 * t * hidden, "bytes": layers * 4 * 3 * t * hidden},
        "residual": {"calls": 2 * layers, "flops": 2 * layers * t * d, "bytes": 2 * layers * 4 * 3 * t * d},
    }


def _profile_rows(times: Mapping[str, dict], bill: Mapping[str, dict], peak: Mapping | None) -> list[dict]:
    """每一处一行：实测（kernel 数、GPU 毫秒数、占前向的比例），最少要搬、要算，和按峰值算的屋顶、到屋顶的几成、
    最多省多少、只把这一处做到屋顶时前向最多快几倍。没有峰值时后面几列是 None。按 GPU 毫秒数从多到少排。"""
    total = sum(entry["us"] for entry in times.values()) / 1000
    rows = []
    for site in SITES:
        if site not in times and site not in bill:
            continue
        entry, spec = times.get(site, {"kernels": 0, "us": 0.0, "names": {}}), bill.get(site)
        ms = entry["us"] / 1000
        row = {"site": site, "label": SITES[site][0], "kind": SITES[site][1], "kernels": entry["kernels"], "ms": ms,
               "share": ms / total if total > 0 else 0.0, "names": dict(entry["names"]),
               "bytes": spec["bytes"] if spec else None, "flops": spec["flops"] if spec else None,
               "roof_ms": None, "of_roof": None, "saved_ms": None, "bound": None}
        if spec and peak and ms > 0:
            roof = max(spec["bytes"] / (peak["gbps"] * 1e6), spec["flops"] / (peak["tflops"] * 1e9))
            saved = max(ms - roof, 0.0)
            row |= {"roof_ms": roof, "of_roof": roof / ms, "saved_ms": saved,
                    "bound": total / (total - saved) if total > saved else None}
        rows.append(row)
    return sorted(rows, key=lambda row: -row["ms"])


def _pick(rows: list[dict]) -> str | None:
    """照公式写的几处里，最多能省的那一处。"""
    eager = [row for row in rows if row["kind"] == "照公式" and row["bound"] is not None]
    return max(eager, key=lambda row: row["saved_ms"])["site"] if eager else None


@dataclass(frozen=True, eq=False)
class Profile:
    """boss.profile() 的结果：data 是存成 JSON 的那份（每一处一行，见 _profile_rows），path 是保存的位置。"""

    data: dict
    path: Path | None

    @property
    def table(self) -> pd.DataFrame:
        """每一处一行：kernel 数、GPU ms、占前向、最少要搬（字节）、要算（次）、屋顶 ms、到屋顶、最多省 ms、前向最多快。"""
        columns = ["kernels", "ms", "share", "bytes", "flops", "roof_ms", "of_roof", "saved_ms", "bound"]
        return pd.DataFrame([{key: row[key] for key in columns} for row in self.data["sites"]],
                            index=[row["site"] for row in self.data["sites"]], columns=columns)

    @property
    def pick(self) -> str | None:
        """照公式写的几处里，最多能省的那一处（没有峰值时是 None）。"""
        return self.data.get("pick")

    def __repr__(self) -> str:
        data = self.data
        if not data["sites"]:
            return "前向的 profile：GPU 上一个 kernel 也没记到"
        lines = [f"一次前向（记了 {data['runs']} 遍，取 GPU 时间排在中间的一遍）：GPU 上 "
                 f"{sum(row['kernels'] for row in data['sites'])} 个 kernel，一共 {data['gpu_ms']:.4g} ms；"
                 f"从开始到算完 {data['span_ms']:.4g} ms"]
        rows = [["位置", "写法", "kernel 数", "GPU ms", "占前向", "最少要搬", "要算", "屋顶 ms", "到屋顶", "最多省 ms",
                 "前向最多快"]]
        for row in data["sites"]:
            known = row["roof_ms"] is not None
            rows.append([row["label"], row["kind"], str(row["kernels"]), f"{row['ms']:.4g}", f"{row['share']:.1%}",
                         lab._bytes(row["bytes"]) if row["bytes"] else "—",
                         lab._amount(row["flops"], "次") if row["flops"] else "—",
                         f"{row['roof_ms']:.3g}" if known else "—", f"{row['of_roof']:.0%}" if known else "—",
                         f"{row['saved_ms']:.3g}" if known else "—",
                         f"{row['bound']:.3g}×" if row["bound"] is not None else "—"])
        lines.append(lab._aligned(rows, right={2, 3, 4, 5, 6, 7, 8, 9, 10}))
        peak = data.get("peak")
        if peak:
            lines.append(f"屋顶按这张卡的实测峰值算（hg.peak，2-4）：带宽 {peak['gbps']:.1f} GB/s、算力 {peak['tflops']:.2f} TFLOPS；"
                         "一处的屋顶是「最少要搬 ÷ 带宽」和「要算 ÷ 算力」里大的那个。「到屋顶」是屋顶 ÷ 实测，100% 就是贴着"
                         "屋顶；超过 100% 是有一部分数据从缓存里读，屋顶按显存带宽算。「前向最多快」：只把这一处做到屋顶，"
                         "整个前向最多快几倍。")
        else:
            lines.append("没有这张卡的实测峰值（hg.peak() 没测成，原因见上面）：后几列空着，只能看时间的占比。")
        pick = data.get("pick")
        if pick:
            chosen = next(row for row in data["sites"] if row["site"] == pick)
            lines.append(f"照公式写的几处里，{chosen['label']}最多能省 {chosen['saved_ms']:.3g} ms：只把它做到屋顶，前向最多快 "
                         f"{chosen['bound']:.3g} 倍。矩阵乘、注意力是库的 kernel（rocBLAS / hipBLASLt、SDPA 选的后端）：3-7、3-8、"
                         "3-9 自己写的版本，星级门槛只是追上它们的一半上下；在它们身上省时间要换精度、换算法，不在本关。")
        if self.path is not None:
            lines.append(f"profile 已保存：{self.path}")
        return "\n".join(lines)


def _profile_summary(data: Mapping) -> dict:
    """写进报告的 profile：每一处的 kernel 数、毫秒数、占比和屋顶。"""
    keys = ("site", "kernels", "ms", "share", "bytes", "flops", "roof_ms", "saved_ms")
    return {"at": data["at"], "gpu_ms": data["gpu_ms"], "pick": data.get("pick"), "peak": data.get("peak"),
            "sites": [{key: row[key] for key in keys} for row in data["sites"]]}


def profile(net: Model, h: torch.Tensor, *, repeat: int = 5, peak: Mapping | None = None) -> Profile:
    """前向的时间花在哪：先跑两遍前向热身（矩阵乘库、SDPA 第一次调用要初始化），再在 torch.profiler 里记 repeat 遍，
    每个 kernel 按模块归到一处（矩阵乘、注意力、RMSNorm、SwiGLU 门控、残差相加），取 GPU 时间排在中间的那一遍。
    再按这张卡的实测峰值（hg.peak()，2-4；peak 可以直接给 {"gbps", "tflops"}）算每一处的屋顶和最多能省多少。
    profile 存成 JSON，放在 artifact 目录的 trial-boss/ 下。"""
    _check_model(net)
    _check_input(net, h)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= 50:
        raise ValueError("repeat 要是 1 到 50 的整数")
    lab._require_gpu("boss.profile()")
    if peak is None:
        try:
            peak = lab.peak()
        except RuntimeError as error:
            print(f"峰值没测成，后面不算屋顶：{lab._first_line(error)}")
    labels = [f"{_RUN_TAG} #{index + 1}" for index in range(repeat)]
    with torch.no_grad():
        for _ in range(2):
            net(h)
        lab._synchronize()
        with _SiteMarks(net):
            events = lab._record(lambda: net(h), labels)
    runs = [(run, _site_times(run)) for run in lab._trace_runs(events, labels)]
    runs = [(run, times) for run, times in runs if times]
    moment = lab._now()
    data = {"v": 1, "stage": STAGE, "at": lab._stamp(moment), "device": lab._identity(lab._device()), "env": lab._versions(),
            "config": dict(net.config), "seed": net.seed, "peak": dict(peak) if peak else None, "runs": len(runs),
            "sites": []}
    if not runs:
        print("profiler 在 GPU 上一个 kernel 都没记到：可能是这个 PyTorch 的 profiler 没带 GPU 支持，回到「准备」看 "
              "hg.check_env() 的 PyTorch 那一项")
        return Profile(data, None)
    runs.sort(key=lambda item: sum(entry["us"] for entry in item[1].values()))
    run, times = runs[(len(runs) - 1) // 2]
    rows = _profile_rows(times, _bill(net.config), peak)
    data |= {"gpu_ms": sum(row["ms"] for row in rows), "span_ms": run["span_us"] / 1000, "sites": rows,
             "pick": _pick(rows)}
    path = artifact_root() / "trial-boss" / f"profile-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result = Profile(data, path)
    print(result)
    return result


# ---------------------------------------------------------------- 前向 A/B

def _spread(values: list[float]) -> dict:
    return forge._spread_of(values)


def _verdict(gain: float, noise: float) -> str:
    return "faster" if gain >= noise else "slower" if gain <= -noise else "same"


def _rounds(calls: list[tuple[str, Callable]], rounds: int, warmup: int, target) -> dict[str, list[float]]:
    """轮流计时：每一轮把 calls 各调用一次，谁先谁后每轮轮换一次；每次调用之前先换掉缓存（同 2-3 的冷缓存），单独计时，
    调用之后等 GPU 空下来。前 warmup 轮是预热，不要。交回 {名字: [每一轮的毫秒数]}。"""
    timer, cold = agentlab._call_timer(target), agentlab._cold_start(target)
    times = {name: [] for name, _ in calls}
    from .measurement import spin_up

    spin_up(calls[0][1])
    for index in range(warmup + rounds):
        shift = index % len(calls)
        for name, fn in calls[shift:] + calls[:shift]:
            cold()
            elapsed = timer(fn)
            if index >= warmup:
                times[name].append(agentlab._round(elapsed, 5))
    return times


def _paired_stats(times: Mapping[str, list[float]], names) -> dict:
    """配对计时的数：基线（model）每一轮跑两次，和自己比的「改进」量出噪声带；每一版和同一轮的基线比，配对改进的中位数
    不小于噪声带才算快（同 2-13 的裁决）。交回 {名字: 中位数、p10、p90，版本还有 gain、verdict}，model 那一项带 noise。"""
    base = times["model"]
    noise = agentlab._round(max(agentlab._noise_band(list(zip(base, times["again"]))), NOISE_FLOOR), 3)
    result = {"model": _spread(base) | {"noise": noise}}
    for name in names:
        if name in times:
            gain = agentlab._round(statistics.median(agentlab._pair_gains(list(zip(base, times[name])))), 3)
            result[name] = _spread(times[name]) | {"gain": gain, "verdict": _verdict(gain, noise)}
    return result


def _model_checks(net: Model, others: Mapping[str, Callable], device: str, *, seed: int | None = None
                  ) -> dict[str, CheckReport]:
    """换进模型以后的前向，和按 FP64 算的原模型比（hg.check，MODEL_SHAPES 三种输入，rtol、atol 都是 MODEL_TOLERANCE）。"""
    reference = copy.deepcopy(net).double()
    shapes = [(batch, tokens, net.config["dim"]) for batch, tokens in MODEL_SHAPES]
    result = {}
    with torch.no_grad():
        for name, other in others.items():
            result[name] = lab.check(other, lambda v: reference(v.double()).float(), shapes, rtol=MODEL_TOLERANCE,
                                     atol=MODEL_TOLERANCE, seed=seed, device=device)
    del reference
    return result


@dataclass(frozen=True, eq=False)
class AB:
    """一次前向 A/B：checks 是换好的模型核对前向输出的结果；times 是每一轮的毫秒数（没过核对时是 None），stats 是算出的
    中位数、噪声带、配对改进和结论。"""

    name: str
    checks: CheckReport
    times: dict | None
    stats: dict | None
    shape: str

    def __repr__(self) -> str:
        if self.stats is None:
            return f"前向 A/B · 换上 {self.name}：前向的输出对不上，没计时"
        return _ab_text(self.stats, [self.name], self.shape, len(self.times["model"]), {self.name: f"换上 {self.name} 的"})


def _ab_text(stats: Mapping, names, shape: str, rounds: int, labels: Mapping[str, str]) -> str:
    shown = [labels[name] + "模型" for name in names if name in stats]
    lines = [f"前向 A/B：h 是 {shape}；每一轮原模型跑两次（量噪声）、{'、'.join(shown)}{'各' if len(shown) > 1 else ''}"
             f"跑一次，谁先谁后每轮换一次，每次调用之前先换掉缓存；测 {rounds} 轮"]
    base = stats["model"]
    rows = [["", "中位数 ms", "p10 ms", "p90 ms", "比原模型（配对改进的中位数）", "结论"],
            ["原模型", f"{base['median_ms']:.4g}", f"{base['p10_ms']:.4g}", f"{base['p90_ms']:.4g}", "—",
             f"噪声带 ±{agentlab._pct(base['noise'], sign=False)}"]]
    for name in names:
        if name in stats:
            row = stats[name]
            rows.append([labels[name] + "模型", f"{row['median_ms']:.4g}", f"{row['p10_ms']:.4g}", f"{row['p90_ms']:.4g}",
                         agentlab._pct(row["gain"]), _VERDICTS[row["verdict"]]])
    lines.append(lab._aligned(rows, right={1, 2, 3, 4}, indent="  "))
    return "\n".join(lines)


def ab(net: Model, h: torch.Tensor, other: Callable, *, name: str = "other", pairs: int = PAIRS) -> AB:
    """前向 A/B：other 是换过某一处的模型（swap(net, ...) 交回的）。先核对它的前向输出（和按 FP64 算的原模型比），对了再在
    h 上和原模型轮流测 pairs 轮：每一轮原模型跑两次（量噪声）、other 跑一次。配对改进的中位数不小于噪声带，才算比原模型快。"""
    _check_model(net)
    _check_input(net, h)
    if not callable(other):
        raise TypeError("other 要是换好的模型（可以调用：other(h) 交回前向的输出）")
    if isinstance(pairs, bool) or not isinstance(pairs, int) or not 5 <= pairs <= 1000:
        raise ValueError("pairs 要是 5 到 1000 的整数")
    device = str(h.device)
    print(f"换上 {name} 的模型：前向的输出和按 FP64 算的原模型比")
    checks = _model_checks(net, {name: other}, device)[name]
    shape = _shape_text(h.shape)
    if not checks.all_passed:
        print(f"前向的输出对不上：不计时（守门）。换进去的那一处要和原来的算得一样，结果才有比的意义。")
        return AB(name, checks, None, None, shape)
    warmup, _ = lab._counts_or_config(None, None)
    with torch.no_grad():
        times = _rounds([("model", lambda: net(h)), ("again", lambda: net(h)), (name, lambda: other(h))], pairs,
                        warmup, h.device)
    result = AB(name, checks, times, _paired_stats(times, [name]), shape)
    print(result)
    return result


# ---------------------------------------------------------------- 硬件计数器作证（rocprofv3）

def _counter_run(caps: dict, request: dict, group: tuple[str, ...], directory: Path) -> rocprof._Run:
    """让 rocprofv3 带着 --pmc 运行一遍工作负载（python -m hello_gpu.trialboss --counters input.json）。"""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "input.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    command = [caps["rocprofv3"]] + (["--rocm-root", caps["rocm_root"]] if caps.get("rocm_root") else [])
    command += ["--pmc", *group, "--output-format", "csv", "--output-directory", str(directory / "out"),
                "--output-file", "run", "--", sys.executable, "-m", "hello_gpu.trialboss", "--counters",
                str(directory / "input.json")]
    (directory / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    env = profiling._profiler_environment(caps)
    env["HELLO_GPU_ARTIFACTS"] = str(artifact_root())
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=rocprof._TIMEOUT, env=env,
                                   cwd=directory)
    except subprocess.TimeoutExpired as error:
        (directory / "stdout.log").write_text(rocprof._text(error.stdout), encoding="utf-8")
        (directory / "stderr.log").write_text(rocprof._text(error.stderr), encoding="utf-8")
        return rocprof._Run(directory, None, f"超过 {rocprof._TIMEOUT} 秒还没跑完（日志：{directory}）")
    except OSError as error:
        return rocprof._Run(directory, None, f"rocprofv3 起不来：{lab._first_line(error)}")
    (directory / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (directory / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    return rocprof._Run(directory, completed.returncode)


def _dispatches(directory: Path) -> list[dict]:
    """rocprofv3 写的 *counter_collection.csv → 每次启动一项 {"id", "name", "values": {计数器: 读数}}，按 Dispatch_Id 排。
    同一个计数器分几行（按硬件单元拆开）的加起来。ROCm 运行时自己的拷贝 kernel（__amd_rocclr_ 开头）不算。"""
    seen: dict[int, dict] = {}
    for path in sorted(directory.rglob("*counter_collection.csv")):
        try:
            with path.open(newline="", encoding="utf-8", errors="replace") as source:
                for row in csv.DictReader(source):
                    dispatch, name = rocprof._int(row.get("Dispatch_Id")), (row.get("Kernel_Name") or "").strip()
                    if dispatch is None or not name or name.startswith("__amd_rocclr"):
                        continue
                    entry = seen.setdefault(dispatch, {"id": dispatch, "name": name, "values": {}})
                    counter, value = (row.get("Counter_Name") or "").strip(), rocprof._float(row.get("Counter_Value"))
                    if counter and value is not None:
                        entry["values"][counter] = entry["values"].get(counter, 0.0) + value
        except (OSError, csv.Error):
            continue
    return [seen[key] for key in sorted(seen)]


def _split_calls(dispatches: list[dict], calls: int) -> list[list[dict]] | str:
    """最后 calls 次调用各启动了哪几个 kernel：每次调用启动的 kernel 一样（名字按顺序一样），找最小的 k，让最后 calls·k
    次启动按 k 个一组、每组的名字都一样。热身、编译时启动的 kernel 都在前面，不算。分不出来时交回原因。"""
    names = [item["name"] for item in dispatches]
    for k in range(1, len(names) // calls + 1):
        start = len(names) - calls * k
        tail = names[start:]
        if all(name == tail[index % k] for index, name in enumerate(tail)):
            return [dispatches[start + call * k:start + (call + 1) * k] for call in range(calls)]
    return (f"rocprofv3 记下 {len(names)} 次启动，分不出最后 {calls} 次调用各是哪几次（每次调用启动的 kernel 要一样）"
            if names else "rocprofv3 没写出计数器的读数")


def _collect(caps: dict, request: dict, counters: tuple[str, ...], directory: Path) -> dict:
    """一个实现的读数：先把全部计数器放在一遍里读，读不出来再一个一个地读。交回 {"kernels"、"names"、"values"、"problems"}：
    values 是每次调用（几个 kernel 加起来）的读数的中位数，problems 是没读出来的计数器和原因。"""
    result = {"kernels": None, "names": [], "values": {}, "problems": {}}

    def once(group: tuple[str, ...], tag: str):
        run = _counter_run(caps, request, group, directory / tag)
        if run.reason is not None:
            return run.reason
        calls = _split_calls(_dispatches(run.output), _COUNTER_CALLS)
        return rocprof._failure(run, calls) if isinstance(calls, str) else calls

    def take(calls: list[list[dict]], group: tuple[str, ...]) -> None:
        result["kernels"] = len(calls[-1])
        result["names"] = [lab._short_kernel(item["name"]) for item in calls[-1]]
        for counter in group:
            if not any(counter in item["values"] for call in calls for item in call):
                result["problems"][counter] = "rocprofv3 的输出里没有这个计数器的读数"
                continue
            result["values"][counter] = float(statistics.median(
                sum(item["values"].get(counter, 0.0) for item in call) for call in calls))

    first = once(counters, "all")
    if not isinstance(first, str):
        take(first, counters)
        return result
    if len(counters) == 1:
        result["problems"][counters[0]] = first
        return result
    for counter in counters:  # 一起读不出来：拆开一个一个地读，别让一个读不了的连累别的
        single = once((counter,), counter)
        if isinstance(single, str):
            result["problems"][counter] = single
        else:
            take(single, (counter,))
    return result


def _impl_bytes(entry: Mapping) -> float | None:
    """一个实现每次调用从显存读写的字节（FETCH_SIZE + WRITE_SIZE，单位 KB）；有一个没读出来或者是 0（没测到）时是 None。"""
    values = entry.get("values", {})
    fetch, write = values.get("FETCH_SIZE"), values.get("WRITE_SIZE")
    if not fetch or not write:
        return None
    return (fetch + write) * 1024


@dataclass(frozen=True, eq=False)
class Evidence:
    """task.evidence() 的结果：data 是读数（写进报告，复核不重读），directory 是 rocprofv3 的输出和日志；没读成时 problem
    是原因。"""

    data: dict
    directory: Path | None
    problem: str | None = None

    @property
    def table(self) -> pd.DataFrame:
        """每个实现一行：每次调用的 kernel 数，和每个计数器每次调用的读数（没读出来是 NaN）。"""
        rows = {}
        for name, entry in self.data.get("impls", {}).items():
            rows[name] = {"kernels": entry["kernels"]} | {
                counter: entry["values"].get(counter, math.nan) for counter in self.data["counters"]}
        return pd.DataFrame.from_dict(rows, orient="index")

    def ratio(self, name: str) -> float | None:
        """name 每次调用从显存读写的字节 ÷ 最少要搬的字节；没测到时是 None。"""
        moved = _impl_bytes(self.data["impls"][name])
        return None if moved is None else moved / self.data["least_bytes"]

    def __repr__(self) -> str:
        if self.problem:
            return f"计数器没读成：{self.problem}"
        return _evidence_text(self.data, self.directory)


def _cell(entry: Mapping, counter: str) -> str:
    if counter not in entry["values"]:
        return "没读出来"
    value = entry["values"][counter]
    if value == 0:
        return "0：没测到"
    return lab._bytes(value * 1024) if counter in ("FETCH_SIZE", "WRITE_SIZE") else rocprof._plain(value)


def _evidence_text(data: Mapping, directory: Path | None) -> str:
    lines = [f"硬件计数器（rocprofv3 --pmc；每个实现先热身 1 次，再调用 {_COUNTER_CALLS} 次，每次调用的几个 kernel 加起来，"
             "取中位数）",
             f"数据：{data['shape']}（模型里一层的激活），最少要搬 {lab._bytes(data['least_bytes'])}：读一遍 x 和 w、写一遍结果"]
    rows = [["", "每次调用的 kernel", "wave 数", "从显存读进来", "写回显存", "读写 ÷ 最少"]]
    for name, entry in data["impls"].items():
        moved = _impl_bytes(entry)
        rows.append([entry.get("label", name), "—" if entry["kernels"] is None else str(entry["kernels"]),
                     _cell(entry, "SQ_WAVES_sum"), _cell(entry, "FETCH_SIZE"), _cell(entry, "WRITE_SIZE"),
                     "—" if moved is None else f"{moved / data['least_bytes']:.2f}×"])
    lines.append(lab._aligned(rows, right={1, 2, 3, 4, 5}, indent="  "))
    for name, entry in data["impls"].items():
        if entry["names"] and entry["kernels"] and entry["kernels"] > 1:
            lines.append(f"  {name} 每次调用依次启动：{'、'.join(entry['names'])}")
        for counter, problem in entry["problems"].items():
            lines.append(f"  {name} 的 {counter} 没读出来：{problem}")
    notes = [f"{counter} 是{_COUNTER_NOTES[counter]}" for counter in data["counters"] if counter in _COUNTER_NOTES]
    if notes:
        lines.append("  " + "；".join(notes))
    if any(entry["values"].get(counter) == 0 for entry in data["impls"].values() for counter in data["counters"]):
        lines.append(f"  标「0：没测到」的不能用来下结论：kernel 确实读写了显存，读数却是 0。功耗模式：{data['perf_level']}；"
                     f"RDNA3、RDNA4 在 auto 下关掉了一部分模块的计数器时钟（3-3，{rocprof.PERF_LEVEL_DOC}）。")
    model = data["impls"].get("model")
    if model and model["kernels"]:
        moved = _impl_bytes(model)
        text = f"模型里的写法每次调用启动 {model['kernels']} 个 kernel"
        if moved is not None:
            text += (f"，从显存读写 {lab._bytes(moved)}，是最少的 {moved / data['least_bytes']:.2f} 倍：多出来的是中间结果"
                     "（x²、均值、x·r）写回显存再读回来（2-7）")
        else:
            text += "；读写的字节没测到，剩下的证据是 kernel 数和 wave 数：每个 kernel 都把整块数据过一遍"
        lines.append(text + "。")
    if directory is not None:
        lines.append(f"  rocprofv3 的输出和日志：{directory}")
    return "\n".join(lines)


def _counters_main(path: Path) -> int:
    """rocprofv3 运行的工作负载：按 input.json 造计时用的数据（CPU 上生成再拷进显存），建好一个实现，热身 1 次再调用
    几次，每次之后等 GPU 算完。"""
    request = json.loads(path.read_text(encoding="utf-8"))
    target = torch.device("cuda")
    task, impl = request["task"], request["impl"]
    generator = torch.Generator().manual_seed(agentlab._seed(task) + 1)
    x, w = agentlab._op_inputs(OP, task["timing"], generator, target)
    out = torch.empty_like(x)
    if impl["kind"] == "model":
        def call():
            return _eager(x, w)
    elif impl["kind"] == "torch":
        def call():
            return F.rms_norm(x, (x.shape[-1],), w, EPS)
    else:
        build = agentlab._build_hip if request["route"] == "hip" else agentlab._build_triton
        try:
            run, _, _ = build(impl["source"], path.parent, task, target, "version")
        except agentlab._Stop as stop:
            print(f"这一版没能编译：{stop.observation.get('message')}", file=sys.stderr)
            return 1

        def call():
            return run(x, w, out)
    for _ in range(request["calls"]):
        call()
        torch.cuda.synchronize()
    return 0


# ---------------------------------------------------------------- 任务

def _stars() -> list[dict]:
    """outline.json 里本关的三颗星；不在仓库里运行时没有。"""
    path = lab._repo_file("docs", "course", "outline.json")
    if path is None:
        return []
    outline = json.loads(path.read_text(encoding="utf-8"))
    stage = next((item for item in outline.get("stages", []) if item.get("id") == STAGE), {})
    return list((stage.get("lab") or {}).get("stars", []))


class Task(forge.Task):
    """试炼场 Boss 的任务：模型里的 RMSNorm，一条路线。校验同铸造城 Boss（七种形状，参考答案 F.rms_norm）；计时用模型里
    的形状（batch·seq 行、dim 列），对手是模型里照公式写的 6 个算子。

    device="cpu"、data（缩小的任务，同 agentlab.op_task）、timeouts 只给没有 GPU 的单测和冒烟用。pairs 是报告测多少轮。
    """

    def __init__(self, route: str, net: Model, h: torch.Tensor, *, device: str = "cuda", data: Mapping | None = None,
                 pairs: int = PAIRS, timeouts: Mapping[str, float] | None = None):
        _check_model(net)
        _check_input(net, h)
        rows, cols = h.numel() // h.shape[-1], h.shape[-1]
        super().__init__(OP, route, device=device, data={"timing": [[rows, cols], [cols]]} | dict(data or {}),
                         pairs=pairs, timeouts=timeouts)
        self.net, self.h = net, h
        self._starts: dict[int, forge.Version] = {}

    # ------------------------------------------------------------ 一版实现、比较

    def version(self, fn, *, name: str = "mine") -> forge.Version:
        """一版实现：%%hip 单元编出来的 kernel、Triton 的启动函数，或者一段完整的源码（HIP 版要编译）。启动配置写在源码里：
        HIP 每组 256 个线程（约定），Triton 写在启动函数的默认参数里。报告、团队都只认源码。"""
        if name in ("model", "again"):
            raise ValueError("name 不能叫 model、again（对比表里已经有这两行）")
        return super().version(fn, name=name)

    def compare(self, version):
        """在模型里的形状上，和模型里照公式写的 6 个算子（基线）、torch 的融合版 F.rms_norm、拷贝一遍 x 比（hg.compare）。
        没过七种形状校验的版本不计时（守门）。"""
        version = self._own(version)
        inputs, out, copied = self._timing_data()
        x, w = inputs
        lines = {"model": lambda: _eager(x, w), "torch": lambda: F.rms_norm(x, (x.shape[-1],), w, EPS),
                 "copy": lambda: copied.copy_(x)}
        total = len(self.tools.task["shapes"])
        if version.checks is not None and version.checks.all_passed:
            lines[version.name] = lambda: version(*inputs, out=out)
        else:
            print(f"{version.name} 还没过 {total} 种形状的校验：不计时（守门）。先运行 task.check({version.name})，"
                  f"{total} 种全 ✓ 再来比。下面只有模型的写法、torch 的融合版和拷贝。")
        return lab.compare(lines, bytes_moved=agentlab._op_bytes(inputs), baseline="model")

    def ab(self, version, *, pairs: int | None = None) -> AB | None:
        """把这一版换进模型（每个 RMSNorm 都换，权重沿用原来的），前向 A/B：先核对前向的输出，再和原模型轮流测。
        没过七种形状校验的版本不换（守门）。"""
        version = self._own(version)
        if version.checks is None or not version.checks.all_passed:
            print(f"{version.name} 还没过七种形状的校验：不换进模型。先运行 task.check({version.name})。")
            return None
        other = _swapped(self.net, lambda x, w, out: version(x, w, out=out), version.name)
        return ab(self.net, self.h, other, name=version.name, pairs=self.pairs if pairs is None else pairs)

    # ------------------------------------------------------------ 计数器

    def evidence(self, *versions, counters=EVIDENCE_COUNTERS) -> Evidence:
        """让 rocprofv3 读硬件计数器（3-3）：模型里的写法、torch 的融合版，和交进来的几版（task.version 包好的），在模型里的
        形状上各跑一遍。每个实现另起一个进程：热身 1 次，再调用 3 次，每次调用的几个 kernel 加起来取中位数。没有 rocprofv3
        时打印原因，交回空的结果，后面的单元照样能运行。"""
        names = rocprof._counter_groups([tuple(counters)])[0]
        impls = {"model": {"kind": "model"}, "torch": {"kind": "torch"}}
        labels = dict(_IMPL_LABELS)
        for version in versions:
            version = self._own(version)
            if version.source is None:
                raise ValueError(f"{version.name} 没有源码：计数器要在另起的进程里按源码重新编译")
            if version.name in impls:
                raise ValueError(f"已经有一个叫 {version.name} 的实现了")
            impls[version.name] = {"kind": "version", "source": version.source}
            labels[version.name] = _WHO.get(version.name, version.name)
        lab._require_gpu("task.evidence()")
        try:
            caps = rocprof._capabilities("task.evidence()")
        except RuntimeError as error:
            print(f"{error}。计数器这一段先跳过，后面的单元照样能运行。")
            return Evidence({}, None, str(error))
        directory = artifact_root() / "trial-boss" / "counters" / rocprof._stamp()
        print(f"读计数器：{len(impls)} 个实现，每个另起进程让 rocprofv3 运行；HIP 版的源码没编译过的要先编译，要等一会儿。")
        _, detail = rocprof._perf_level()
        rows, cols = self.tools.task["timing"][0]
        data = {"v": 1, "at": lab._stamp(lab._now()), "device": lab._identity(lab._device()), "counters": list(names),
                "perf_level": detail, "shape": _shape_text((rows, cols)), "least_bytes": 4 * (2 * rows * cols + cols),
                "impls": {}}
        for name, impl in impls.items():
            request = {"impl": impl, "route": self.route, "task": self.tools.task, "calls": 1 + _COUNTER_CALLS}
            entry = _collect(caps, request, names, directory / name)
            entry["label"] = labels[name]
            if impl["kind"] == "version":
                entry["sha256"] = forge._sha(impl["source"])
            data["impls"][name] = entry
        result = Evidence(data, directory)
        print(result)
        return result

    # ------------------------------------------------------------ 团队

    def team(self, version, **settings) -> multiagent.Team:
        """3-11 的团队，起点是你的版本：技术负责人定方向、工程师写源码，验证和编排器是代码。每个方向都要和这一轮开始时的
        当前版本配对比，改进超出噪声带才换上。settings 同 multiagent.Team（budget、width、patience、pairs）。"""
        version = self._own(version)
        if version.source is None:
            raise ValueError(f"{version.name} 没有源码：团队的验证要在新进程里按源码重新编译")
        if version.checks is None or not version.checks.all_passed:
            print(f"提醒：{version.name} 还没过七种形状的校验。团队先量起点，起点不对就停下。")
        team = multiagent.Team(self.tools, start=version.source, **settings)
        self._starts[id(team)] = version
        return team

    def recorded(self) -> multiagent.Recording:
        """录好的团队输出（示意轨迹，不绑起点）：技术负责人的计划和记忆、工程师交的源码，回放时不调用大模型。"""
        return multiagent.recorded(self.route, op=OP, stage=STAGE)

    def joint(self, team: multiagent.Team) -> forge.Version:
        """联合版本：团队最后的当前版本。团队换上过新的版本，就编好、校验它（名字叫 joint）；一次也没换上，就是你的版本。"""
        if not isinstance(team, multiagent.Team) or team.tools is not self.tools:
            raise ValueError("要交这个任务的团队：team = task.team(mine)")
        start = self._starts.get(id(team))
        if team.incumbent == team.start and start is not None:
            print(f"团队一次也没换上新的当前版本：联合版本就是起点 {start.name}。")
            return start
        joint = self.version(team.incumbent, name="joint")
        print(f"团队最后的当前版本是{team.measured['label'] if team.measured else '起点'}，校验一遍：")
        self.check(joint)
        return joint

    # ------------------------------------------------------------ 报告

    def _joint_source(self, joint, mine: forge.Version) -> tuple[str | None, dict | None]:
        """联合版本的源码和来历：团队（最后的当前版本）、task.version 包好的一版，或者一段源码；和你的版本一样时是 None。"""
        if joint is None:
            return None, None
        if isinstance(joint, multiagent.Team):
            if joint.tools is not self.tools:
                raise ValueError("这个团队不是这个任务的：用 task.team(mine) 建")
            if joint.start != mine.source:
                raise ValueError("这个团队的起点不是这一版：联合版本要从你交的这一版开始，用 task.team(mine) 建")
            ledger = [{key: row[key] for key in ("round", "key", "title", "verdict", "gain", "noise") if key in row}
                      for row in joint.ledger]
            origin = {"kind": "team", "start_sha256": forge._sha(joint.start), "rounds": joint.rounds,
                      "spent": joint.spent, "stopped": joint.stopped, "ledger": ledger,
                      "board": [item["text"] for item in joint.board],
                      "brain": None if joint._brain is None else (
                          "online" if isinstance(joint._brain, multiagent._Online) else "recorded")}
            source = joint.incumbent
        elif isinstance(joint, forge.Version):
            joint = self._own(joint)
            if joint.source is None:
                raise ValueError(f"{joint.name} 没有源码，报告要能在新进程里重新编译")
            source, origin = joint.source, {"kind": "version", "name": joint.name}
        elif isinstance(joint, str) and joint.strip():
            source, origin = joint, {"kind": "source"}
        else:
            raise TypeError("joint 要是 task.team(mine) 跑完的团队、task.version 包好的一版，或者一段源码")
        if source == mine.source:
            print("联合版本和你的版本是同一份源码：报告里只有你的版本。")
            return None, None
        return source, origin

    def report(self, mine, *, joint=None, evidence: Evidence | None = None, profile: Profile | None = None) -> Report:
        """交一份可复现的报告：新进程里，你的版本和联合版本各编译一次、各过一遍七种形状，再换进同一个种子造的模型核对前向
        的输出；你的版本都过了，才在模型里的形状上和模型的写法、torch 的融合版轮流测 pairs 轮，最后做前向 A/B。报告存成
        JSON（源码和指纹、模型的设置和种子、任务、这张卡和软件版本、每一轮的耗时；evidence、profile 给了就一起存下），
        交回 Report：checks、metrics() 交成绩用。"""
        mine = self._own(mine)
        if mine.source is None:
            raise ValueError(f"{mine.name} 没有源码，报告要能在新进程里重新编译")
        if evidence is not None and not isinstance(evidence, Evidence):
            raise TypeError("evidence 要是 task.evidence(...) 交回的结果")
        if profile is not None and not isinstance(profile, Profile):
            raise TypeError("profile 要是 boss.profile(...) 交回的结果")
        source, origin = self._joint_source(joint, mine)
        who = "你的版本和联合版本各" if source else "你的版本"
        print(f"复测：新进程里，{who}编译一次、过一遍 {len(self.tools.task['shapes'])} 种形状、换进模型核对前向的输出；"
              f"再和模型的写法轮流测 {self.pairs} 轮，最后做前向 A/B。HIP 版没编译过的源码要先编译，要等一会儿。")
        observed = self.tools._run("trial_report", mine.source, joint=source, pairs=self.pairs, config=self.net.config,
                                   seed=self.net.seed)
        sources = {"mine": (mine.source, None)} | ({"joint": (source, origin)} if source else {})
        data = _report_data(self.route, self.tools.task, self.net.config, self.net.seed, self.pairs, sources, observed)
        if evidence is not None and not evidence.problem:
            data["evidence"] = evidence.data
        if profile is not None and profile.data["sites"]:
            data["profile"] = _profile_summary(profile.data)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = artifact_root() / "trial-boss" / f"{stamp}-{self.route}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        result = Report(data, path)
        print(result)
        return result

    def __repr__(self) -> str:
        spec, task, config = self.spec, self.tools.task, self.net.config
        shapes = "、".join(_shape_text(case[0]) for case in task["shapes"])
        rows, cols = task["timing"][0]
        least = 4 * (2 * rows * cols + cols)
        lines = [f"试炼场 Boss · {_route_label(self.route)} · 模型里的 RMSNorm",
                 f"模型：照 Llama 2 参考实现缩小，{config['layers']} 层，每个 token {config['dim']} 维；RMSNorm 一次前向调用 "
                 f"{2 * config['layers'] + 1} 次（每层 2 次，最后 1 次）",
                 f"算什么：{spec['formula']}",
                 "对手：模型里照公式写的 6 个算子 x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ε) * w；"
                 "torch 的融合版 F.rms_norm 也列出来作参照",
                 f"校验：{len(task['shapes'])} 种形状（{shapes}），和 {spec['reference']} 比；FP32 的默认误差，输出前后留护栏，"
                 "每种形状换两组随机数各比一次。换进模型以后，前向的输出和按 FP64 算的原模型比（3 种输入，rtol、atol 都是 1e-4）",
                 f"计时：{_shape_text(task['timing'][0])}（模型里一层的激活：{config['batch']} 条序列 × {config['seq']} 个 token），"
                 f"和模型的写法、torch 的融合版、拷贝一遍 x 比；有效带宽按最少要搬的 {lab._bytes(least)} 算",
                 f"你这条路线的约定：{self.tools.contract}",
                 "团队：3-11 的技术负责人、工程师（大模型）和验证、编排器（代码），起点是你的版本",
                 "报告：新进程里重新编译、校验、计时，再做前向 A/B；boss.verify(路径) 在任何一张卡上重跑一遍"]
        stars = _stars()
        if stars:
            lines.append("三颗星（关卡页按报告里的数算）：")
            lines += [f"  ★{number} {plain(star['text'])}" for number, star in enumerate(stars, 1)]
        return "\n".join(lines)


def task(route: str, net: Model, h: torch.Tensor, **kwargs) -> Task:
    """试炼场 Boss 的任务：route 是 "hip" 或 "triton"，net、h 是 boss.model() 交回的。显示它就是任务卡。"""
    return Task(route, net, h, **kwargs)


# ---------------------------------------------------------------- 报告（工作进程这一边）

def _check_dict(report: CheckReport) -> dict:
    cases = [{"shape": case.shape, "passed": case.passed}
             | ({"max_abs_error": case.max_abs_error} if case.max_abs_error is not None else {})
             | ({"reason": case.reason} if case.reason else {}) for case in report.cases]
    return {"ok": report.all_passed, "passed": report.passed, "total": report.total, "cases": cases}


def _worker_report(request: dict, call: Path, task: dict, target, mark, build) -> dict:
    """试炼场 Boss 的报告（agentlab 工作进程的 trial_report 工具）：两版各编译一次、各过一遍七种形状；按设置和种子造模型，
    换进去核对前向的输出（原模型自己也比一次，作参照）；你的版本都过了，才在计时的数据上和模型的写法（跑两次量噪声）、
    torch 的融合版轮流计时，最后量拷贝一遍 x；再把原模型和换上每一版的模型轮流测，做前向 A/B。"""
    sources = {"mine": request["source"]} | ({"joint": request["joint"]} if request.get("joint") else {})
    seen, built = {}, {}
    for name, source in sources.items():
        try:
            fn, _, explain = build(source, call, task, target, name)
        except agentlab._Stop as stop:
            seen[name] = stop.observation
        else:
            built[name] = (fn, explain)
    mark("check")
    for name, (fn, explain) in list(built.items()):
        try:
            seen[name] = agentlab._check_cases(fn, explain, task, target)
        except agentlab._Stop as stop:
            seen[name] = stop.observation
            del built[name]
    result = {"ok": True, "stage": "report", "timed": False, "versions": seen, "models": {}} | agentlab._report_device(target)
    if not built:
        return result
    net, h = _build(request["config"], request["seed"], target)
    models = {"original": net} | {name: _swapped(net, fn, name) for name, (fn, _) in built.items()}
    checked = _model_checks(net, models, str(target), seed=agentlab._seed(task))
    result["models"] = {name: _check_dict(report) for name, report in checked.items()}
    for name in list(built):
        if not checked[name].all_passed:
            del built[name]
    if "mine" not in built:
        return result
    mark("report")
    kernel = _worker_kernel(built, seen, task, target, request.get("pairs"))
    if "mine" not in kernel.get("times", {}):
        return result | {"kernel": kernel}
    warmup, repeat = lab._counts_or_config(task["warmup"], task["repeat"])
    rounds = repeat if request.get("pairs") is None else request["pairs"]
    calls = [("model", lambda: net(h)), ("again", lambda: net(h))]
    calls += [(name, (lambda other=models[name]: other(h))) for name in built if name in kernel["times"]]
    with torch.no_grad():
        times = _rounds(calls, rounds, warmup, target)
    return result | {"timed": True, "kernel": kernel,
                     "forward": {"shape": _shape_text(h.shape), "pairs": rounds, "times": times}}


def _worker_kernel(built: dict, seen: dict, task: dict, target, pairs: int | None) -> dict:
    """在计时的数据上轮流计时：模型的写法（model、again：量噪声）、torch 的融合版和每一版各跑一次算一轮。哪一版计时时
    出错、或者计时以后再算一遍、再对一遍不对，就去掉它（记下原因，从 built 里删掉：后面不做它的前向 A/B），其余的接着测。
    最后量拷贝一遍 x（屋顶）。你的版本被去掉时不再计时，交回的没有 times。"""
    inputs, expect = agentlab._timing_inputs(task, target)
    label = _shape_text(task["timing"][0])
    warmup, repeat = lab._counts_or_config(task["warmup"], task["repeat"])
    rounds = repeat if pairs is None else pairs
    fences = {name: lab._fenced(expect, target) for name in built}
    x, w = inputs

    def drop(name: str, observation: dict) -> None:
        seen[name] = observation
        del built[name]

    while True:
        calls = [("model", lambda: _eager(x, w)), ("again", lambda: _eager(x, w)),
                 ("torch", lambda: F.rms_norm(x, (x.shape[-1],), w, EPS))]
        calls += [(name, (lambda fn=fn, out=fences[name][1]: fn(*inputs, out))) for name, (fn, _) in built.items()]
        try:
            times = _rounds(_guarded(calls), rounds, warmup, target)
            break
        except _CallFailed as failure:
            if failure.name not in built:
                raise failure.error from None  # 模型的写法、torch 自己出错：环境问题
            name = failure.name
            drop(name, agentlab._located(built[name][1](failure.error, "report"), label, seen[name]["passed"],
                                         seen[name]["total"], "计时用的 "))
            if "mine" not in built:
                return {"shape": label}
    for name, (fn, _) in list(built.items()):
        bits, out = fences[name]
        problem = agentlab._recheck(fn, inputs, expect, bits, out, target, "report", label, seen[name]["passed"],
                                    seen[name]["total"], OP)
        if problem is not None:
            drop(name, problem)
            times.pop(name)
    if "mine" not in built:
        return {"shape": label}
    copied = torch.empty_like(x)
    copy_timing = lab._time(lambda: copied.copy_(x), "copy", warmup, repeat, target.type, "试炼场 Boss 的报告")
    return {"shape": label, "pairs": rounds, "bytes": agentlab._op_bytes(inputs), "times": times,
            "copy_ms": agentlab._round(copy_timing.median_ms)}


class _CallFailed(Exception):
    """轮流计时时某一个调用出错了：name 是谁，error 是原来的异常。"""

    def __init__(self, name: str, error: BaseException):
        super().__init__(str(error))
        self.name, self.error = name, error


def _guarded(calls: list[tuple[str, Callable]]) -> list[tuple[str, Callable]]:
    """每个调用出错时，换成带着它名字的 _CallFailed。"""
    def guard(name: str, fn: Callable) -> Callable:
        def call():
            try:
                return fn()
            except Exception as error:
                raise _CallFailed(name, error) from error
        return call

    return [(name, guard(name, fn)) for name, fn in calls]


# ---------------------------------------------------------------- 报告的数据

def _report_data(route: str, task_spec: Mapping, config: Mapping, seed: int, pairs: int,
                 sources: Mapping[str, tuple[str, dict | None]], observed: Mapping) -> dict:
    """工作进程交回的观察 → 报告（JSON）。kernel 的结论按模型的写法比（同 2-13 的裁决：配对改进的中位数不小于噪声带才算
    快）；前向 A/B 按原模型比。"""
    versions = {}
    for name, (source, origin) in sources.items():
        versions[name] = {"source": source, "sha256": forge._sha(source)} | ({"origin": dict(origin)} if origin else {})
    data = {"version": REPORT_VERSION, "stage": STAGE, "op": OP, "route": route,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "device": observed.get("device"),
            "env": observed.get("env"), "config": dict(config), "seed": seed, "task": dict(task_spec), "pairs": pairs,
            "rule": (f"新进程里，每一版先过 {len(task_spec['shapes'])} 种形状的校验（输出前后留护栏），再换进按种子 {seed} 造的"
                     f"模型，前向的输出和按 FP64 算的原模型比（{len(MODEL_SHAPES)} 种输入，rtol、atol 都是 "
                     f"{MODEL_TOLERANCE:g}）。你的版本都过了，才在 {_shape_text(task_spec['timing'][0])} 上计时：模型里照公式"
                     "写的 RMSNorm 跑两次（量噪声）、torch 的融合版和每一版各跑一次算一轮，谁先谁后每轮换一次，每次调用之前先换掉"
                     f"缓存，测 {pairs} 轮；再把原模型（跑两次）和换上每一版的模型轮流测 {pairs} 轮。配对改进的中位数不小于"
                     "噪声带，才算快（同 2-13）。"),
            "versions": versions, "final": "joint" if "joint" in versions else "mine"}
    if observed.get("ok") is not True:  # 工作进程没做完：崩了、超时了，或者环境有问题
        failure = {key: value for key, value in observed.items() if key not in ("tool", "seconds")}
        data["error"] = failure
        for version in versions.values():
            version["check"] = failure
        return data
    models = observed.get("models") or {}
    if "original" in models:
        data["original"] = models["original"]
    for name, version in versions.items():
        version["check"] = observed["versions"].get(name, {"ok": False, "message": "没有校验结果"})
        if name in models:
            version["model_check"] = models[name]
    kernel = observed.get("kernel")
    if kernel and "times" in kernel:
        times = kernel["times"]
        stats = _paired_stats(times, versions)
        data["kernel"] = {"shape": kernel["shape"], "bytes": kernel["bytes"], "copy_ms": kernel["copy_ms"],
                          "pairs": kernel["pairs"], "model": stats["model"], "torch": _spread(times["torch"]),
                          "times": times}
        for name, version in versions.items():
            if name in stats:
                version["kernel"] = stats[name] | {
                    "gbps": agentlab._round(kernel["bytes"] / stats[name]["median_ms"] / 1e6),
                    "vs_copy": agentlab._round(kernel["copy_ms"] / stats[name]["median_ms"], 3)}
    forward = observed.get("forward")
    if forward:
        stats = _paired_stats(forward["times"], versions)
        data["forward"] = {"shape": forward["shape"], "pairs": forward["pairs"], "model": stats["model"],
                           "times": forward["times"]}
        for name, version in versions.items():
            if name in stats:
                version["forward"] = stats[name]
    return data


def _median(values: list[float]) -> float:
    return agentlab._quantile(sorted(values), 0.5)


def _check_brief(version: Mapping) -> str:
    """一版的校验，简写：七种形状 ✓ 7/7、换进模型 ✓ 3/3，或者停在哪儿。"""
    text = forge._check_text(version.get("check", {}), brief=True)
    model = version.get("model_check")
    if model is not None:
        text += f"；换进模型 {'✓' if model['ok'] else '✗'} {model['passed']}/{model['total']}"
    return text


def _origin_text(origin: Mapping | None) -> str:
    if not origin or origin.get("kind") != "team":
        return ""
    committed = sum(row.get("verdict") == "confirmed" for row in origin.get("ledger", []))
    brain = {"online": "在线的大模型", "recorded": "录好的输出"}.get(origin.get("brain"), "")
    return (f"（3-11 的团队{('，' + brain) if brain else ''}：跑了 {origin.get('rounds', 0)} 轮，验证 "
            f"{len(origin.get('ledger', []))} 个方向，换上 {committed} 次）")


class Report:
    """一份报告：data 是写进 JSON 的全部内容，path 是 JSON 的位置。checks、metrics() 交成绩用。"""

    def __init__(self, data: Mapping, path: Path | None):
        self.data, self.path = dict(data), path

    @property
    def checks(self) -> CheckReport:
        """每一版：七种形状各一条，换进模型一条（你的版本在前）。都对才拿得到 ★1。没查到的算没过。"""
        labels = [_shape_text(case[0]) for case in self.data["task"]["shapes"]]
        cases = []
        for name, version in self.data["versions"].items():
            check, who = version.get("check", {}), _WHO[name]
            if check.get("ok") is True:
                cases += [CheckCase(f"{who} · {label}", True) for label in labels]
            else:
                passed = check.get("passed", 0) if check.get("stage") == "check" else 0
                for index, label in enumerate(labels):
                    reason = (None if index < passed else check.get("message", "没有校验结果") if index == passed
                              else "前面的形状没过，后面的没再查")
                    cases.append(CheckCase(f"{who} · {label}", index < passed, None, reason))
            model = version.get("model_check")
            if model is None:
                cases.append(CheckCase(f"{who} · 换进模型的前向", False, None, "七种形状没过，没换进模型"))
            else:
                failed = next((case for case in model["cases"] if not case["passed"]), None)
                cases.append(CheckCase(f"{who} · 换进模型的前向", model["ok"], None,
                                       None if failed is None else f"{failed['shape']}：{failed.get('reason', '')}"))
        return CheckReport(tuple(cases))

    def metrics(self) -> dict[str, float]:
        """交成绩用的数（都在这次复测里量的）：最终版本（有联合版本就是它，没有就是你的版本）在模型里的形状上的
        median_ms、p10_ms、p90_ms、gbps；拷贝一遍 x 的 copy_ms；模型的写法 model_ms、torch 的融合版 torch_ms，有联合版本时
        还有你的版本 mine_ms。前向：原模型 forward_ms、换上最终版本以后 swapped_ms、噪声带 forward_noise，和配对改进的中位数
        forward_gain（不快时没有：凭证里的数都要是正数）。你的版本没过校验时报告不计时，这些数都没有。

        耗时按报告里每一轮的毫秒数现算（同一种分位数算法），不用只留 4 位有效数字的中位数：凭证里的数要和报告里的原始样本
        对得上。"""
        data, result = self.data, {}
        final = data["versions"][data["final"]]
        kernel, forward = data.get("kernel"), data.get("forward")
        if kernel:
            times = kernel["times"]
            if "kernel" in final:
                ordered = sorted(times[data["final"]])
                result |= {key: agentlab._quantile(ordered, q) for key, q in
                           (("median_ms", 0.5), ("p10_ms", 0.1), ("p90_ms", 0.9))}
                result["gbps"] = kernel["bytes"] / result["median_ms"] / 1e6
            result |= {"copy_ms": kernel["copy_ms"], "model_ms": _median(times["model"]),
                       "torch_ms": _median(times["torch"])}
            if data["final"] == "joint" and "mine" in times:
                result["mine_ms"] = _median(times["mine"])
        if forward:
            result |= {"forward_ms": _median(forward["times"]["model"]), "forward_noise": forward["model"]["noise"]}
            if "forward" in final:
                result["swapped_ms"] = _median(forward["times"][data["final"]])
                if final["forward"]["gain"] > 0:
                    result["forward_gain"] = final["forward"]["gain"]
        return result

    def __repr__(self) -> str:
        data = self.data
        device, env = data.get("device") or {}, data.get("env") or {}
        lines = [f"报告 · 试炼场 Boss · 模型里的 RMSNorm · {_route_label(data['route'])}"]
        if device:
            card = f"{device.get('name')}（{device.get('gfx')}，{device.get('cus')} CU）" if device.get("gfx") else device.get("name")
            lines.append(f"在 {card} 上，新进程里复测；ROCm {env.get('rocm') or '未知'} · PyTorch {env.get('torch')} · "
                         f"Triton {env.get('triton') or '未找到'}")
        lines.append(f"校验（{len(data['task']['shapes'])} 种形状，同任务卡；换进模型以后，前向的输出和按 FP64 算的原模型比）：")
        for name, version in data["versions"].items():
            lines.append(f"  {_WHO[name]}：{_check_brief(version)}{_origin_text(version.get('origin'))}")
        if "error" in data:
            lines.append(f"复测没做成：{data['error'].get('message', data['error'].get('reason'))}")
        elif "kernel" not in data:
            lines.append("你的版本没过校验：报告只记下校验的结果，没有计时。先把挑战里的 kernel 改对，再交报告。")
        else:
            kernel = data["kernel"]
            lines.append(f"kernel：{kernel['shape']}，模型的写法跑两次（量噪声）、torch 的融合版和每一版各跑一次算一轮，测 "
                         f"{kernel['pairs']} 轮，谁先谁后每轮换一次，每次调用之前先换掉缓存：")
            model, torch_row = kernel["model"], kernel["torch"]
            rows = [["", "中位数 ms", "p10 ms", "p90 ms", "带宽 GB/s", "比模型的写法", "结论", "拷贝 ÷ 它"],
                    ["模型的写法", f"{model['median_ms']:.4g}", f"{model['p10_ms']:.4g}", f"{model['p90_ms']:.4g}",
                     f"{kernel['bytes'] / model['median_ms'] / 1e6:.1f}", "—",
                     f"噪声带 ±{agentlab._pct(model['noise'], sign=False)}", f"{kernel['copy_ms'] / model['median_ms']:.2f}"],
                    ["torch 的融合版", f"{torch_row['median_ms']:.4g}", f"{torch_row['p10_ms']:.4g}",
                     f"{torch_row['p90_ms']:.4g}", f"{kernel['bytes'] / torch_row['median_ms'] / 1e6:.1f}", "", "",
                     f"{kernel['copy_ms'] / torch_row['median_ms']:.2f}"]]
            for name, version in data["versions"].items():
                if "kernel" in version:
                    row = version["kernel"]
                    rows.append([_WHO[name], f"{row['median_ms']:.4g}", f"{row['p10_ms']:.4g}", f"{row['p90_ms']:.4g}",
                                 f"{row['gbps']:.1f}", agentlab._pct(row["gain"]), _KERNEL_VERDICTS[row["verdict"]],
                                 f"{row['vs_copy']:.2f}"])
                else:
                    rows.append([_WHO[name], "—", "—", "—", "—", "—", "没过校验，不计时", "—"])
            rows.append(["拷贝一遍 x", f"{kernel['copy_ms']:.4g}", "", "", f"{kernel['bytes'] / kernel['copy_ms'] / 1e6:.1f}",
                         "", "屋顶", "1.00"])
            lines.append(lab._aligned(rows, right={1, 2, 3, 4, 5, 7}, indent="  "))
            if "forward" in data:
                forward = data["forward"]
                stats = {"model": forward["model"]} | {name: version["forward"] for name, version in data["versions"].items()
                                                       if "forward" in version}
                labels = {name: f"换上{_WHO[name]}的" for name in data["versions"]}
                lines.append(_ab_text(stats, list(data["versions"]), forward["shape"], forward["pairs"], labels))
        evidence = data.get("evidence")
        if evidence:
            parts = []
            for name, entry in evidence["impls"].items():
                moved = _impl_bytes(entry)
                parts.append(f"{name} {entry['kernels'] if entry['kernels'] is not None else '—'} 个 kernel"
                             + (f"、读写 ÷ 最少 {moved / evidence['least_bytes']:.2f}×" if moved is not None else ""))
            lines.append(f"计数器（{evidence['at']} 采集的读数，复核不重读）：" + "；".join(parts))
        if self.path is not None:
            lines.append(f"报告存在：{self.path}")
            lines.append("里面有每一版的源码和指纹（SHA-256）、模型的设置和种子、任务、这张卡和软件版本、每一轮的耗时；"
                         "boss.verify(路径) 在任何一张卡上重跑一遍。")
        return "\n".join(lines)


# ---------------------------------------------------------------- 复核

def _load_report(path: str | Path) -> dict:
    """读一份报告 JSON 并检查格式；格式不对时抛 ValueError，写明哪里不对。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != REPORT_VERSION or data.get("stage") != STAGE:
        raise ValueError(f"{path}：不是 version {REPORT_VERSION} 的试炼场 Boss 报告")
    problems = []
    if data.get("route") not in agentlab._ROUTES:
        problems.append('route 要是 "hip" 或 "triton"')
    if not isinstance(data.get("task"), dict) or data["task"].get("name") != OP:
        problems.append(f"task 要是 {OP} 的任务")
    try:
        _config(data.get("config") if isinstance(data.get("config"), dict) else {"?": None})
    except ValueError:
        problems.append("config 要是模型的设置（CONFIG 里的几项）")
    if isinstance(data.get("seed"), bool) or not isinstance(data.get("seed"), int) or data["seed"] < 0:
        problems.append("seed 要是非负整数")
    pairs = data.get("pairs")
    if isinstance(pairs, bool) or not isinstance(pairs, int) or not 5 <= pairs <= 1000:
        problems.append("pairs 要是 5 到 1000 的整数")
    versions = data.get("versions")
    if not isinstance(versions, dict) or "mine" not in versions or set(versions) - set(_WHO):
        problems.append("versions 要有 mine（联合版本 joint 可以没有）")
        versions = {}
    for name, version in versions.items():
        if not isinstance(version, dict) or not isinstance(version.get("source"), str) \
                or not isinstance(version.get("sha256"), str):
            problems.append(f"{name} 要有 source 和 sha256")
    if problems:
        raise ValueError(f"{path}：" + "；".join(problems))
    return data


def _verdict_text(section: Mapping | None, names: Mapping[str, str]) -> str:
    if not section:
        return "没计时"
    return f"{names[section['verdict']]}（{agentlab._pct(section['gain'])}）"


class Verification(forge.Verification):
    """一次复核（字段同铸造城 Boss）：ok 是结论有没有重现；rows 是每一项报告里、这一次的结果；report 是这一次重测的报告
    （没重测时是 None）；problem 是没能下结论的原因。"""

    def __repr__(self) -> str:
        if self.ok:
            return "Verification（复核通过：校验、换进模型的核对和快不快的结论都重现了）"
        if self.problem:
            return f"Verification（复核没做成：{self.problem}）"
        failed = "、".join(row["item"] for row in self.rows if not row["same"])
        return f"Verification（复核没通过：{failed}）"


def verify(path: str | Path, *, device: str = "cuda", timeouts: Mapping[str, float] | None = None) -> Verification:
    """复核一份报告：先对指纹（报告里的源码有没有被改过），再在这张卡上、新进程里按报告里的源码、模型的设置和种子重跑一遍，
    比每一版的校验、换进模型的核对、比模型的写法快不快、前向 A/B 的结论。倍数每次、每张卡都不一样，只比结论。"""
    data = _load_report(path)
    rows = [{"item": f"{_WHO[name]}的指纹", "reported": version["sha256"][:12], "again": forge._sha(version["source"])[:12],
             "same": forge._sha(version["source"]) == version["sha256"]} for name, version in data["versions"].items()]
    if not all(row["same"] for row in rows):
        forge._print_rows(rows)
        print("指纹对不上：报告里的源码被改过（或者指纹被改过），这份报告不能当证据。没有重跑。")
        return Verification(False, rows, None)
    tools = agentlab.Toolbox(data["route"], op=OP, device=device, task=data["task"], timeouts=timeouts)
    joint = data["versions"].get("joint")
    print(f"复核：在这张卡上，新进程里把同一个任务重跑一遍（{len(data['task']['shapes'])} 种形状、换进模型核对、和模型的写法"
          f"轮流测 {data['pairs']} 轮、前向 A/B）。")
    observed = tools._run("trial_report", data["versions"]["mine"]["source"], joint=joint["source"] if joint else None,
                          pairs=data["pairs"], config=data["config"], seed=data["seed"])
    sources = {name: (version["source"], version.get("origin")) for name, version in data["versions"].items()}
    again = _report_data(data["route"], tools.task, data["config"], data["seed"], data["pairs"], sources, observed)
    if "error" in again and again["error"].get("reason") in ("environment", "timeout", "crashed"):
        problem = again["error"].get("message", again["error"].get("reason"))
        forge._print_rows(rows)
        print(f"复核没做成，没法下结论：{problem}")
        return Verification(False, rows, Report(again, None), problem)
    for name, version in data["versions"].items():
        now = again["versions"][name]
        rows.append({"item": f"{_WHO[name]}的校验", "reported": _check_brief(version), "again": _check_brief(now),
                     "same": _check_key(version) == _check_key(now)})
        for key, names, what in (("kernel", _KERNEL_VERDICTS, "比模型的写法"), ("forward", _VERDICTS, "的前向 A/B")):
            if key in version or key in now:
                rows.append({"item": f"{_WHO[name]}{what}", "reported": _verdict_text(version.get(key), names),
                             "again": _verdict_text(now.get(key), names),
                             "same": (version.get(key) or {}).get("verdict") == (now.get(key) or {}).get("verdict")})
    forge._print_rows(rows)
    then, here = data.get("device") or {}, again.get("device") or {}
    if then != here:
        print(f"报告是在 {then.get('name')} 上测的，这次在 {here.get('name')} 上：倍数会不一样，只比结论。")
    ok = all(row["same"] for row in rows)
    print("复核通过：校验、换进模型的核对和快不快的结论都重现了。" if ok else
          "复核没通过：有结论没有重现（见上面的 ✗）。报告里的结论不能当证据，先查是哪一项、为什么。")
    return Verification(ok, rows, Report(again, None))


def _check_key(version: Mapping) -> tuple:
    check, model = version.get("check", {}), version.get("model_check") or {}
    return check.get("ok"), check.get("passed"), model.get("ok"), model.get("passed")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--counters":
        sys.exit(_counters_main(Path(sys.argv[2])))
    sys.exit("用法：python -m hello_gpu.trialboss --counters <input.json>（由 task.evidence() 启动，不用手动运行）")

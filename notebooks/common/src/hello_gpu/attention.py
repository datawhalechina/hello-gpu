"""Attention（3-9）：在线 softmax 和分块怎样省掉中间矩阵。

    hg.online(step, q, k, v)   一个 query 的在线 softmax：K、V 一块一块地读（block 个 key 一块），每读一块调用你写的
                               step(m, l, acc, s, v) 更新三样状态，打印每一块读完的 m、l 和 acc，并和照定义算出的对一对：
                               从哪一块开始不对、是哪一样不对。读完 O = acc / l，和 softmax(q·Kᵀ·scale)·V 比。
    hg.sdpa(q, k, v)           F.scaled_dot_product_attention 的三个后端（FLASH_ATTENTION、EFFICIENT_ATTENTION、MATH）在这组
                               输入上能不能用、和 FP32 照公式算的差多少、不写 sdpa_kernel 时默认挑哪个。返回 {名字: 无参函数}：
                               torch 是默认的那个，flash、efficient、math 是指定后端的，能用的才有；交给 hg.rounds、hg.compare 计时。

在线 softmax 的三样状态（读过的 key 记作 j）：m 是见过的最大分数，l = Σ e^(s_j − m)，acc = Σ e^(s_j − m)·v_j（d 个数）。
新读进一块，m 变成 m′ = max(m, 这一块的最大分数)，旧的 l、acc 乘上 α = e^(m − m′) 换到新的基准上，再加上这一块的。读完
O = acc / l，和先算出整行分数再 softmax 一样。m 一开始是 −∞，第一块的 α = e^(−∞) = 0。出处：Milakov、Gimelshein，
Online normalizer calculation for softmax（arXiv:1805.02867，2-9 用过它的 m、l）；FlashAttention（Dao 等，arXiv:2205.14135）
把它和分块的矩阵乘放进同一个 kernel，第 3.1 节就是这里的 m、l 加上输出。

hg.online 怎样判对：m 要等于读过的分数里最大的那个；l、acc 按你的 m 当基准照定义算一遍（FP64），差在 rtol 以内就对
（rtol 按 step 收到的数的类型取：FP64 1e-9、FP32 1e-4、FP16 和 BF16 1e-2；acc 的误差按 Σ e^(s_j − m)·|v_j| 量）。

后端（torch.nn.attention.SDPBackend）：指定一个后端用 torch.nn.attention.sdpa_kernel；用不了时 PyTorch 抛 RuntimeError，在
CUDA / ROCm 上先给几条警告，按「Flash attention kernel not used because:」这样的标题分段写原因（PyTorch 的
aten/src/ATen/native/transformers/cuda/sdp_utils.cpp），这里取指定的那个后端那一段。ROCm 上 AOTriton 把这张卡标成实验性的
支持时，PyTorch 在挑后端时给 FLASH_ATTENTION、EFFICIENT_ATTENTION 各警告一次、不进分段（开头分别是「Flash Efficient
attention」「Mem Efficient attention」，要设 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1），那一段空着就用这个后端的这条警告。
FLASH_ATTENTION、EFFICIENT_ATTENTION 在 CUDA / ROCm 上只收四维的输入 (batch, head, N, d)（sdp_utils_cpp.h 的
check_tensor_shapes），三维的只能用 MATH。默认挑哪个读 torch._fused_sdp_choice（PyTorch 自己分派时调用的同一个函数）。
MATH 照公式一步一步算，S、P 都写进显存。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
import math
import numbers
import re
import warnings

import pandas as pd
import torch

from .lab import _aligned, _first_line

#: hg.online 判对的相对误差，按 step 收到的数的类型取。
_RTOL = {torch.float64: 1e-9, torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 1e-2}
#: hg.online 的表里 acc 写出前几个数。
_SHOWN = 3


# ---------------------------------------------------------------- 在线 softmax：一块一块地推

@dataclass(frozen=True, eq=False)
class Online:
    """hg.online() 的结果。table 每读一块一行：块号（block）、这一块的 key（keys，例如 "4–7"）、这一块的最大分数（block_max）、
    读完这一块的 m、换基准乘的 α = e^(m − m′)（alpha）、l、acc 的前几个数（acc）、对不对（ok）。out 是 O = acc / l（FP64），
    error 是它和 softmax(q·Kᵀ·scale)·V 的最大绝对误差；problem 是第一处不对的地方（都对是 None）。"""

    table: pd.DataFrame
    out: torch.Tensor
    error: float
    problem: str | None

    @property
    def ok(self) -> bool:
        return self.problem is None

    def __repr__(self) -> str:
        return f"Online（{len(self.table)} 块，{'都对' if self.ok else '有不对的地方'}）"


def _vector(name: str, value, dims: int) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} 要是 torch.Tensor")
    if value.dim() != dims or value.numel() == 0:
        shape = "一维的 (d,)：一个 query 的 d 个数" if dims == 1 else "二维的 (L, d)：L 个 key，每个 d 个数"
        raise ValueError(f"{name} 要是{shape}，现在的形状是 {tuple(value.shape)}")
    if value.dtype not in _RTOL:
        raise TypeError(f"{name} 要是浮点数（float64、float32、float16 或 bfloat16），现在是 {value.dtype}")
    return value


def _state(result, d: int, block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """step 的返回值 → (m, l, acc)：m、l 各 1 个数，acc 有 d 个数。写错时说清楚是哪一样。"""
    if not isinstance(result, (tuple, list)) or len(result) != 3:
        raise TypeError(f"第 {block} 块：step 要返回 (m, l, acc) 三样，现在返回的是 {type(result).__name__}"
                        + (f"（{len(result)} 样）" if isinstance(result, (tuple, list)) else ""))
    m, l, acc = (torch.as_tensor(value) for value in result)
    for name, value in (("m", m), ("l", l)):
        if value.numel() != 1:
            raise ValueError(f"第 {block} 块：{name} 要是 1 个数，现在的形状是 {tuple(value.shape)}")
    if acc.numel() != d:
        raise ValueError(f"第 {block} 块：acc 要有 d = {d} 个数（这个 query 的输出还没除以 l 的那一行），"
                         f"现在的形状是 {tuple(acc.shape)}")
    return m.reshape(()), l.reshape(()), acc.reshape(d)


def _number(value: float) -> str:
    if math.isinf(value):
        return "-∞" if value < 0 else "∞"
    if value == 0:
        return "0"
    return f"{value:.4g}"


def _step_problem(t: int, m: float, l: float, acc: torch.Tensor, scores: torch.Tensor, values: torch.Tensor,
                  rtol: float) -> str | None:
    """读完第 t 块（scores、values 是读过的全部 key，FP64）以后，(m, l, acc) 对不对：不对返回原因。"""
    if not all(math.isfinite(x) for x in (m, l)) or not torch.isfinite(acc).all():
        return f"第 {t} 块读完，m、l、acc 里出现了 inf 或 nan：e 的指数要先减去最大值，m 一开始是 -∞ 时也是"
    biggest = float(scores.max())
    if abs(m - biggest) > rtol * max(1.0, abs(biggest)):
        return (f"第 {t} 块读完，m 是 {_number(m)}，读过的分数里最大的是 {_number(biggest)}：m 要记见过的最大分数，"
                f"新的一块来了取 max(m, 这一块的最大分数)")
    weights = torch.exp(scores - m)
    want_l = float(weights.sum())
    if abs(l - want_l) > rtol * want_l:
        return (f"第 {t} 块读完，l 是 {_number(l)}，按 m = {_number(m)} 当基准应该是 Σ e^(s − m) = {_number(want_l)}："
                f"旧的 l 换到新的基准上了吗（乘 e^(m − m′)）？")
    want_acc = weights @ values
    scale = weights @ values.abs()
    wrong = ((acc - want_acc).abs() > rtol * scale + 1e-300).nonzero()
    if len(wrong):
        i = int(wrong[0])
        return (f"第 {t} 块读完，acc[{i}] 是 {_number(float(acc[i]))}，按 m = {_number(m)} 当基准应该是 "
                f"Σ e^(s − m)·v[:, {i}] = {_number(float(want_acc[i]))}：旧的 acc 也要换到新的基准上（乘 e^(m − m′)），"
                f"再加上这一块的 e^(s − m′)·v")
    return None


def online(step: Callable, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, block: int = 4,
           scale: float | None = None) -> Online:
    """一个 query 的在线 softmax，一块一块地推（模块说明）。

    step(m, l, acc, s, v) → (m, l, acc)：m、l 各是 1 个数（0 维 Tensor），acc 是 d 个数；s 是这一块的分数（这一块有几个 key
    就有几个数，已经乘过 scale），v 是这一块的 V（几个 key × d）。q 是一个 query（d,），k、v 是 L 个 key（L × d）；
    step 收到的数和 q 同类型、同设备，一开始 m = −∞、l = 0、acc 全是 0。block 是一块几个 key，最后一块可以不满；
    scale 不写时是 1 / √d（同 F.scaled_dot_product_attention）。每读一块打印一行，从第一处不对的地方说明原因；
    读完打印 O = acc / l 和 softmax(q·Kᵀ·scale)·V（FP64 照定义算）差多少。返回 Online。
    """
    if not callable(step):
        raise TypeError("step 要是一个函数：step(m, l, acc, s, v) 返回 (m, l, acc)")
    q, k, v = _vector("q", q, 1), _vector("k", k, 2), _vector("v", v, 2)
    d, keys = q.shape[0], k.shape[0]
    if k.shape[1] != d or v.shape[1] != d:
        raise ValueError(f"k、v 的每一行要和 q 一样有 d = {d} 个数，现在 k 是 {tuple(k.shape)}，v 是 {tuple(v.shape)}")
    if v.shape[0] != keys:
        raise ValueError(f"k、v 要一样多行（L 个 key），现在 k 有 {keys} 行，v 有 {v.shape[0]} 行")
    if k.dtype != q.dtype or v.dtype != q.dtype or k.device != q.device or v.device != q.device:
        raise ValueError("q、k、v 要是同一种类型、在同一个设备上")
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise ValueError(f"block 是一块几个 key，要是正整数，现在是 {block!r}")
    if scale is None:
        scale = 1 / math.sqrt(d)
    elif isinstance(scale, bool) or not isinstance(scale, numbers.Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale 要是有限的正数，现在是 {scale!r}")
    rtol = _RTOL[q.dtype]
    scores = (k.double().cpu() @ q.double().cpu()) * float(scale)  # 照定义算的分数（FP64），判对用
    values = v.double().cpu()
    m = torch.tensor(-math.inf, dtype=q.dtype, device=q.device)
    l = torch.zeros((), dtype=q.dtype, device=q.device)
    acc = torch.zeros(d, dtype=q.dtype, device=q.device)
    rows, problem = [], None
    for t, start in enumerate(range(0, keys, block), 1):
        end = min(start + block, keys)
        s = (k[start:end] @ q) * scale
        before = float(m)
        m, l, acc = _state(step(m, l, acc, s, v[start:end]), d, t)
        now, total, held = float(m), float(l), acc.detach().double().cpu()
        found = _step_problem(t, now, total, held, scores[:end], values[:end], rtol)
        problem = problem or found
        alpha = math.exp(before - now) if math.isfinite(now) and before <= now else math.nan
        rows.append({"block": t, "keys": f"{start}–{end - 1}" if end - start > 1 else str(start),
                     "block_max": float(scores[start:end].max()), "m": now, "alpha": alpha, "l": total,
                     "acc": held[:_SHOWN].tolist(), "ok": found is None})
    table = pd.DataFrame(rows)
    out = acc.detach().double().cpu() / float(l)
    expect = torch.softmax(scores, dim=0) @ values
    error = float((out - expect).abs().max())
    if problem is None and not error <= rtol * max(1.0, float(expect.abs().max())):
        problem = f"每一块读完都对，O = acc / l 却和 softmax(q·Kᵀ·scale)·V 差 {error:.3g}：最后要用 acc 除以 l"
    result = Online(table, out, error, problem)
    _print_online(result, d=d, keys=keys, block=block, dtype=q.dtype)
    return result


def _print_online(result: Online, *, d: int, keys: int, block: int, dtype: torch.dtype) -> None:
    kind = str(dtype).removeprefix("torch.")
    print(f"一个 query（d = {d}），{keys} 个 key，一块 {block} 个，一共 {len(result.table)} 块（{kind}）。"
          f"每读一块，step 返回的状态：")
    cells = [["块", "key", "这块最大", "m", "α = e^(m − m′)", "l", f"acc 的前 {min(_SHOWN, d)} 个", ""]]
    for row in result.table.to_dict("records"):
        alpha = "—" if math.isnan(row["alpha"]) else _number(row["alpha"])
        cells.append([str(row["block"]), row["keys"], _number(row["block_max"]), _number(row["m"]), alpha,
                      _number(row["l"]), "[" + ", ".join(_number(x) for x in row["acc"]) + "]",
                      "✓" if row["ok"] else "✗"])
    print(_aligned(cells, right={0, 2, 3, 4, 5}, indent="  "))
    if result.problem is not None:
        print(f"✗ {result.problem}")
    else:
        print("✓ 每一块读完，m 都是见过的最大分数，l、acc 都和按 m 当基准照定义算的一样")
    mark = "✓" if result.problem is None else "✗"
    print(f"{mark} 读完：O = acc / l，和 softmax(q·Kᵀ/√d)·V 最多差 {result.error:.2g}")
    print(f"一直只记着 m、l 两个数和 acc 的 {d} 个数，不管有多少个 key；先算出整行分数再 softmax，要先存下 {keys} 个分数")


# ---------------------------------------------------------------- 库实现：F.scaled_dot_product_attention 的后端

#: 试哪几个后端：(SDPBackend 的名字, 返回的名字, PyTorch 警告里那一段的标题开头, 不在分段里、只说这个后端的那条警告的开头)。
#: 后一种是 AOTriton 把这张卡标成实验性的支持时，PyTorch 挑后端时给这个后端警告一次的那条（sdp_utils.cpp）。
_BACKENDS = (("FLASH_ATTENTION", "flash", "Flash attention", "Flash Efficient attention"),
             ("EFFICIENT_ATTENTION", "efficient", "Memory efficient", "Mem Efficient attention"),
             ("MATH", "math", None, None))
#: 算参考答案用第一个 head 的前几个 query：够看出算得对不对，又不用在显存里放一个 FP32 的 N × L。
_REFERENCE_QUERIES = 256
#: PyTorch 用不了指定的后端时，警告按后端分段：每段的第一条是「<后端> kernel not used because:」。
_SECTION = re.compile(r"^(.*?) kernel not used because:?\s*$")


@dataclass(frozen=True, eq=False)
class Sdpa(Mapping):
    """hg.sdpa() 的结果：{名字: 无参函数}，可以直接交给 hg.rounds().add、hg.compare（写成 {**libs, ...} 也行）。
    torch 是不指定后端、PyTorch 默认挑的那个；flash、efficient、math 是指定后端的，能用的才有。
    table 每个后端一行：能不能用（usable）、和 FP32 照公式算的最大绝对误差（error）、用不了的原因（reason）；
    default 是不指定时 PyTorch 挑的后端（读不出来是 None）。"""

    runs: dict[str, Callable[[], torch.Tensor]]
    table: pd.DataFrame
    default: str | None = None
    shapes: tuple = field(default=())

    def __getitem__(self, name: str) -> Callable[[], torch.Tensor]:
        return self.runs[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.runs)

    def __len__(self) -> int:
        return len(self.runs)

    def __repr__(self) -> str:
        return f"Sdpa（默认 {self.default or '读不出来'}；能用的：{'、'.join(self.runs)}）"


def _attention_inputs(q, k, v) -> None:
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} 要是 torch.Tensor")
        if tensor.dim() < 2 or tensor.numel() == 0:
            raise ValueError(f"{name} 要至少两维、有元素：q 是 (..., N, d)，k、v 是 (..., L, d)；"
                             f"现在 {name} 的形状是 {tuple(tensor.shape)}")
    if not (q.dim() == k.dim() == v.dim()) or k.shape[:-2] != q.shape[:-2] or v.shape[:-2] != q.shape[:-2]:
        raise ValueError(f"q、k、v 前面的维（batch、head）要一样：现在是 {tuple(q.shape)}、{tuple(k.shape)}、{tuple(v.shape)}")
    if k.shape[-1] != q.shape[-1] or v.shape[-2] != k.shape[-2]:
        raise ValueError(f"k 的最后一维要和 q 一样（d），v 要和 k 一样多行（L）：现在是 {tuple(q.shape)}、{tuple(k.shape)}、"
                         f"{tuple(v.shape)}")
    if k.dtype != q.dtype or v.dtype != q.dtype or k.device != q.device or v.device != q.device:
        raise ValueError("q、k、v 要是同一种类型、在同一个设备上")


def _backend(name: str):
    from torch.nn.attention import SDPBackend

    return getattr(SDPBackend, name)


def _default_backend(q, k, v) -> tuple[str | None, list[str]]:
    """不写 sdpa_kernel 时 PyTorch 挑哪个后端（torch._fused_sdp_choice，F.scaled_dot_product_attention 分派时调用的那个），
    和挑的时候 PyTorch 给的警告（例如 AOTriton 把这张卡标成实验性的支持，只警告一次）。"""
    from torch.nn.attention import SDPBackend

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            chosen = int(torch._fused_sdp_choice(q, k, v))
        except Exception:  # 私有接口：这版 PyTorch 没有、或者这组输入挑不出来，就说读不出来
            chosen = None
    name = next((name for name, member in SDPBackend.__members__.items() if int(member) == chosen), None)
    return name, [str(item.message) for item in caught]


def _reason(messages: list[str], title: str | None, error: BaseException, *, alone: str | None = None) -> str:
    """用不了的原因：PyTorch 警告里这个后端那一段（标题后面、下一个标题前面的几条）；没有这一段，就用不在任何一段里、
    以 alone 开头的那条（挑后端时先给的，例如实验性的支持要设环境变量），再没有就用不在任何一段里的全部警告；
    都没有，就是报错的第一行。"""
    own, loose, section = [], [], None
    for message in messages:
        for line in message.strip().splitlines():
            line = line.strip()
            header = _SECTION.match(line)
            if header:
                section = header.group(1).strip().lower()
            elif line and section is None:
                loose.append(line)
            elif line and title is not None and section.startswith(title.lower()):
                own.append(line)
    lines = own or [line for line in loose if alone is not None and line.startswith(alone)] or loose
    return "；".join(dict.fromkeys(lines)) if lines else _first_line(error)


def _forced(name: str, q, k, v) -> Callable[[], torch.Tensor]:
    def run() -> torch.Tensor:
        from torch.nn.attention import sdpa_kernel

        with sdpa_kernel(_backend(name)):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    run.__name__ = name.lower()
    return run


def _head_slice(x: torch.Tensor, rows: int) -> torch.Tensor:
    """第一个 head 的前 rows 行（FP32）。"""
    return x.reshape(-1, x.shape[-2], x.shape[-1])[0, :rows].float()


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Sdpa:
    """F.scaled_dot_product_attention(q, k, v) 的三个后端在这组输入上能不能用、算得对不对、默认挑哪个（模块说明）。

    q 是 (..., N, d)，k、v 是 (..., L, d)，前面的维一样；FLASH_ATTENTION、EFFICIENT_ATTENTION 在 GPU 上只收四维的
    (batch, head, N, d)，三维的只能用 MATH。每个后端用 sdpa_kernel 指定、算一遍：用不了的记下 PyTorch 给的原因；
    能用的取第一个 head 的前 256 个 query，和 FP32 照公式算的（softmax(q·kᵀ/√d)·v）比最大绝对误差。打印一张表，
    返回 Sdpa：{"torch": 不指定后端的, "flash" / "efficient" / "math": 指定后端的（能用的才有）}，每个都是无参函数，
    返回 (..., N, d) 的结果。只算这几遍，不计时；计时交给 hg.rounds 或 hg.compare。
    """
    _attention_inputs(q, k, v)
    F = torch.nn.functional
    rows = min(_REFERENCE_QUERIES, q.shape[-2])
    q0, k0, v0 = _head_slice(q, rows), _head_slice(k, k.shape[-2]), _head_slice(v, v.shape[-2])
    expect = torch.softmax(q0 @ k0.mT / math.sqrt(q.shape[-1]), dim=-1) @ v0
    default, chosen = _default_backend(q, k, v)
    runs: dict[str, Callable[[], torch.Tensor]] = {"torch": lambda: F.scaled_dot_product_attention(q, k, v)}
    records = []
    for name, short, title, alone in _BACKENDS:
        run = _forced(name, q, k, v)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                out = run()
                error = float((_head_slice(out, rows) - expect).abs().max())
            except Exception as failure:  # 用不了：记下原因，接着试下一个
                messages = chosen + [str(item.message) for item in caught]
                records.append({"backend": name, "name": short, "usable": False, "error": math.nan,
                                "reason": _reason(messages, title, failure, alone=alone)})
                continue
        runs[short] = run
        records.append({"backend": name, "name": short, "usable": True, "error": error, "reason": None})
    table = pd.DataFrame(records).set_index("backend")
    result = Sdpa(runs, table, default, (tuple(q.shape), tuple(k.shape), tuple(v.shape)))
    _print_sdpa(result, q.dtype, q.device)
    return result


def _print_sdpa(result: Sdpa, dtype: torch.dtype, device: torch.device) -> None:
    q, k, _ = result.shapes
    kind = str(dtype).removeprefix("torch.")
    print(f"F.scaled_dot_product_attention：q 是 {q}，k、v 是 {k}，{kind}，在 {device} 上")
    print(f"  不指定后端时默认挑：{result.default or '读不出来（这版 PyTorch 没有 torch._fused_sdp_choice）'}")
    cells = [["后端", "能不能用", "和 FP32 照公式算的最多差"]]
    for backend, row in result.table.iterrows():
        note = "（照公式一步一步算：S、P 都写进显存）" if backend == "MATH" else ""
        cells.append([backend, "✓" if row["usable"] else "✗", f"{row['error']:.2g}{note}" if row["usable"] else "—"])
    print(_aligned(cells, right=set(), indent="  "))
    for backend, row in result.table.iterrows():
        if not row["usable"]:
            print(f"  {backend} 用不了：{row['reason']}")
    names = [f"{name}（不指定后端）" if name == "torch" else name for name in result.runs]
    print(f"返回的名字：{'、'.join(names)}")

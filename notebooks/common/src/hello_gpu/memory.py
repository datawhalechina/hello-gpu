"""访存进阶（3-5）：一条指令读写几个字节；LDS 的 bank 冲突。

    hg.widths(kernels)     读 kernel 编成的汇编（同 3-2 的 hg.isa），列出读写显存和 LDS 的指令：每条给每个 lane 读写几个
                           字节、写了几条，LDS 用了多少字节，每个 lane 同时在路上的读。
    hg.banks(patterns)     bank 冲突的模型：一个 wave 的 32 个 lane 同一步各要几个 4 字节的字，按 32 个 bank 和 64 个 bank
                           各算一遍要几轮。tile= 看一块 32 × 32 的 tile 按行写、按列读；measured= 把实测的耗时并进来对照。

一条指令读写几个字节：向量访存（global_、buffer_ 开头）和 LDS（ds_ 开头）的指令名里写着宽度，b32 是 4 字节，b64 是 8 字节，
b128 是 16 字节（RDNA4 指令集手册第 9、11、12 章：buffer、global、LDS，下文简称 ISA）；ds_load_2addr_b32 这类一条读两个地址，
每个 lane 两个字。
表里数的是汇编里写了几条，不是运行时执行了几次：循环里的一条要执行很多遍，只在尾巴上用的几条可能一次也不执行。

bank 冲突（模型）：
- RDNA4 一个 WGP 的 LDS 有 64 个 bank，每个 bank 512 个 4 字节的格子（ISA 1.2.2.1 节）。64 个 bank 分成两组，每组 32 个，
  各归一对 SIMD32（一个 CU）；4 字节的字依次放进各个 bank（ISA 12.1 节）。同一时刻几个访问落在同一个 bank 的不同地址上，
  就是 bank 冲突，硬件把它们排成先后几轮（ISA 第 12 章开头、12.5 节）。
- 一个 wave 的一条 LDS 指令一次能用几个 bank，手册没有写。AMD 的 RDNA 性能指南（GPUOpen）按 32 个 bank 讲，
  rocprof-compute 给 gfx1201 写的也是每个 CU 32 个（soc_gfx1201.py 的 lds_banks_per_cu）。这里两种都算：
  32 个 bank（一个 CU 的）和 64 个 bank（整个 WGP 的），哪种对得上你的卡，用实测检验（3-5 动手第二段）。
- 算法：第 w 个字（地址 ÷ 4）在第 w % bank 数 个 bank。一步里几个 lane 要同一个字只算一次：这是模型的假设（同新手村的
  模拟器），ISA 没写同一个字算不算冲突。一轮里每个 bank 只送一个字：轮数 = 要的字最多的那个 bank 要几个；理想轮数 =
  要的字数 ÷ bank 数（向上取整）。
  一个 wave 每个 lane 要一个字时，理想是 1 轮，轮数就是常说的「n 路冲突」的 n。实测的耗时还掺着发指令、等数据的时间，
  不会正好是轮数的倍数。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import inspect
import math
import numbers
import re

import pandas as pd

from .assembly import _WIDTHS, Isa, _read
from .lab import Comparison, _aligned

#: 按几个 bank 算：一个 CU 的 32 个（ISA 12.1 节），整个 WGP 的 64 个（ISA 1.2.2.1 节）。
BANK_MODELS = (32, 64)
#: 一个 bank 的一个格子几个字节（ISA 1.2.2.1 节：each with 512 entries of 4 bytes）。
WORD_BYTES = 4
#: 一个 wave 几个 lane（RDNA 的计算 kernel 用 wave32）。
LANES = 32
#: tile= 看的那一块是几行几列。
TILE = 32

_DS_READ = re.compile(r"ds_(?:load|read)")
_DS_WRITE = re.compile(r"ds_(?:store|write)")
_VMEM_READ = re.compile(r"(?:global|buffer|flat|tbuffer|image)_load")
_VMEM_WRITE = re.compile(r"(?:global|buffer|flat|tbuffer|image)_store")
_TWO_ADDRESSES = re.compile(r"2addr|(?:read|write)2")
#: 宽度表的四列，按打印的顺序：（空间, 读写）→ 列名。
_COLUMNS = {("显存", "读"): "读显存", ("显存", "写"): "写显存", ("LDS", "读"): "读 LDS", ("LDS", "写"): "写 LDS"}


# ---------------------------------------------------------------- 一条指令读写几个字节

def _access(op: str) -> tuple[str, str] | None:
    """这条指令是读写显存还是 LDS、是读还是写；别的指令（包括原子操作、scratch、global_inv 这类）是 None。"""
    for pattern, place in ((_VMEM_READ, ("显存", "读")), (_VMEM_WRITE, ("显存", "写")),
                           (_DS_READ, ("LDS", "读")), (_DS_WRITE, ("LDS", "写"))):
        if pattern.match(op):
            return place
    return None


def _lane_bytes(op: str) -> int:
    """一条指令给每个 lane 读写几个字节：按指令名里的宽度（同 hg.isa），一条两个地址的（2addr）乘 2。"""
    size = next((size for pattern, size in _WIDTHS if pattern.search(op)), 4)
    return size * 2 if _TWO_ADDRESSES.search(op) else size


def _lds_bytes(kernel, isa: Isa) -> int:
    """kernel 一组用的 LDS 字节：编译时定的（汇编元数据），Triton 再看 metadata.shared（启动时给）。"""
    static = isa.info.get("lds") or 0
    shared = getattr(getattr(kernel, "metadata", None), "shared", 0)
    return max(static, shared if isinstance(shared, numbers.Integral) else 0)


def _cell(rows: pd.DataFrame) -> str:
    """一格：从宽到窄，「16 字节 ×2 · 4 字节 ×2」；没有就是 –。"""
    if rows.empty:
        return "–"
    counts = rows.groupby("bytes")["count"].sum().sort_index(ascending=False)
    return " · ".join(f"{size} 字节 ×{count}" for size, count in counts.items())


@dataclass(frozen=True, eq=False)
class Widths:
    """hg.widths() 的结果。table 每个 kernel 一行：读显存、写显存、读 LDS、写 LDS 四格（每格从宽到窄写几字节几条）、
    LDS 字节、在路上的读（字节）。instructions[名字] 是这个 kernel 读写显存和 LDS 的每种指令：op、space（显存 / LDS）、
    direction（读 / 写）、bytes（每个 lane 几个字节）、count（汇编里几条）。isas[名字] 是 hg.isa 读出的汇编。"""

    table: pd.DataFrame
    instructions: dict[str, pd.DataFrame]
    isas: dict[str, Isa]

    def __repr__(self) -> str:
        return f"Widths({'、'.join(self.instructions)})"


def _named(kernels) -> dict:
    """{名字: kernel}；只给一个 kernel 时用它自己的名字。"""
    if isinstance(kernels, Mapping):
        if not kernels:
            raise TypeError("kernels 要是一个 kernel，或者 {名字: kernel}，至少一个")
        for name in kernels:
            if not isinstance(name, str) or not name:
                raise ValueError("每个 kernel 都要有名字（非空字符串）")
        return dict(kernels)
    name = getattr(kernels, "__name__", None) or getattr(kernels, "name", None) or "kernel"
    return {str(name): kernels}


def widths(kernels) -> Widths:
    """一条指令给每个 lane 读写几个字节（3-5 访存进阶，模块说明）。

    kernels：一个 kernel，或者 {名字: kernel}。HIP 版是 %%hip 编好的 kernel（hg.variant 的结果也行）；Triton 版是启动 kernel
    时返回的、编好的 kernel，例如 compiled = add_kernel[grid](...)。每个 kernel 读一遍汇编（同 hg.isa），打印一张表：
    读写显存、读写 LDS 的指令各几个字节、几条（汇编里写了几条，不是执行了几次），一组用多少字节 LDS，每个 lane 同时在路上的读。
    """
    named = _named(kernels)
    rows, instructions, isas = {}, {}, {}
    for name, kernel in named.items():
        isa = _read(kernel, "hg.widths")
        kinds = [(op, _access(op)) for op in isa.table["op"]]
        found = pd.DataFrame([(op, place[0], place[1], _lane_bytes(op)) for op, place in kinds if place],
                             columns=["op", "space", "direction", "bytes"])
        found = (found.groupby(["op", "space", "direction", "bytes"], sort=False).size().rename("count").reset_index()
                 if len(found) else found.assign(count=pd.Series(dtype=int)))
        lds = _lds_bytes(kernel, isa)
        row = {label: _cell(found[(found["space"] == space) & (found["direction"] == direction)])
               for (space, direction), label in _COLUMNS.items()}
        rows[name] = row | {"LDS 字节": lds, "在路上的读": isa.inflight}
        instructions[name], isas[name] = found, isa
    table = pd.DataFrame.from_dict(rows, orient="index")
    head = ["", *_COLUMNS.values(), "LDS（每组）", "在路上的读（每个 lane）"]
    lines = [head] + [[name, *(row[label] for label in _COLUMNS.values()),
                       f"{row['LDS 字节']} 字节" if row["LDS 字节"] else "–", f"{row['在路上的读']} 字节"]
                      for name, row in rows.items()]
    print("每条指令给每个 lane 读写几个字节 ×汇编里写了几条（不是执行了几次）：")
    print(_aligned(lines, right={5, 6}, indent="  "))
    return Widths(table, instructions, isas)


# ---------------------------------------------------------------- bank 冲突的模型

@dataclass(frozen=True, eq=False)
class Banks:
    """hg.banks() 的结果。table 每个访问方式一行：words（一步要几个不同的字）；rounds32、ideal32、rounds64、ideal64（按 32、
    64 个 bank 算，平均每步几轮、理想几轮）；ways32、ways64（几轮 ÷ 理想几轮：一个 lane 一个字时就是几路冲突）；
    tile= 时还有 lds_bytes（这种排布用到的 LDS：用到的最后一个字 + 1，乘 4 字节）；measured= 时还有 measured_ms
    （实测的中位数）、slowdown（比最快的慢几倍）。requests[名字] 是第一步每个 bank 要几个字（按 32 个 bank 算，画图用）。"""

    table: pd.DataFrame
    requests: dict[str, list[int]]

    def __repr__(self) -> str:
        worst = self.table["ways32"].idxmax() if len(self.table) else None
        return f"Banks({len(self.table)} 种访问，按 32 个 bank 冲突最多的是 {worst!r})"


def _arity(fn: Callable) -> int:
    """fn 要几个位置参数：1（lane）或 2（lane, 第几步）。"""
    try:
        parameters = [p for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    except (TypeError, ValueError):
        return 1
    if len(parameters) not in (1, 2):
        raise TypeError("访问方式写成 lambda lane: 字号，或者 lambda lane, k: 字号（k 是第几步）")
    return len(parameters)


def _words(value, where: str) -> list[int]:
    """一个 lane 这一步要的字：一个非负整数，或者几个。"""
    items = value if isinstance(value, Iterable) and not isinstance(value, (str, bytes)) else [value]
    words = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral) or item < 0:
            raise ValueError(f"{where}：字号要是非负整数（第几个 4 字节的字），现在是 {item!r}")
        words.append(int(item))
    if not words:
        raise ValueError(f"{where}：至少要一个字")
    return words


def _pattern(name: str, spec) -> Callable[[int, int], list[int]]:
    """访问方式 → f(lane, k)，返回这个 lane 第 k 步要的字。整数 p 是步长：lane 要第 lane × p 个字。"""
    if isinstance(spec, bool):
        raise TypeError(f"{name}：写步长（整数）或者函数，不是 {spec!r}")
    if isinstance(spec, numbers.Integral):
        if spec < 0:
            raise ValueError(f"{name}：步长不能是负数")
        stride = int(spec)
        return lambda lane, k: [lane * stride]
    if callable(spec):
        if _arity(spec) == 1:
            return lambda lane, k: _words(spec(lane), f"{name}，lane {lane}")
        return lambda lane, k: _words(spec(lane, k), f"{name}，lane {lane}，第 {k} 步")
    raise TypeError(f"{name}：写步长（整数，相邻两个 lane 隔几个字），或者 lambda lane: 字号")


def _step(words_of_lanes: list[list[int]], banks: int) -> tuple[int, int, list[int]]:
    """一步：返回（几轮, 理想几轮, 每个 bank 要几个字）。同一个字只算一次。"""
    distinct = {word for words in words_of_lanes for word in words}
    per_bank = [0] * banks
    for word in distinct:
        per_bank[word % banks] += 1
    return max(per_bank), math.ceil(len(distinct) / banks), per_bank


def _evaluate(fn: Callable[[int, int], list[int]], steps: int) -> tuple[dict, list[int]]:
    """一种访问方式按每种 bank 数各算一遍：平均每步几个字、几轮、理想几轮、几倍；另返回第一步每个 bank 要几个字
    （按 32 个 bank 算，画图用）。"""
    totals = {banks: [0, 0] for banks in BANK_MODELS}
    words, first = 0, []
    for k in range(steps):
        lanes = [fn(lane, k) for lane in range(LANES)]
        words += len({word for item in lanes for word in item})
        for banks in BANK_MODELS:
            rounds, ideal, per_bank = _step(lanes, banks)
            totals[banks][0] += rounds
            totals[banks][1] += ideal
            if k == 0 and banks == BANK_MODELS[0]:
                first = per_bank
    row = {"words": words / steps}
    for banks, (rounds, ideal) in totals.items():
        row |= {f"rounds{banks}": rounds / steps, f"ideal{banks}": ideal / steps, f"ways{banks}": rounds / ideal}
    return row, first


def _tile_patterns(layouts) -> tuple[dict, dict, int]:
    """tile= 的排布 → 访问方式：每种排布两行，按行写（lane 是列号，第 k 步写第 k 行）和按列读（lane 是行号，第 k 步读第 k 列）。
    另返回每种排布用到的 LDS 字节（用到的最后一个字 + 1，乘 4）。"""
    if not isinstance(layouts, Mapping) or not layouts:
        raise TypeError("tile 要是 {名字: lambda r, c: 字号}：第 r 行第 c 列放在第几个 4 字节的字，至少一种")
    patterns, sizes = {}, {}
    for name, layout in layouts.items():
        if not isinstance(name, str) or not name:
            raise ValueError("每种排布都要有名字（非空字符串）")
        if not callable(layout):
            raise TypeError(f"{name}：排布写成 lambda r, c: 字号（第 r 行第 c 列放在第几个字）")
        cells = {}
        for r in range(TILE):
            for c in range(TILE):
                word = _words(layout(r, c), f"{name}，第 {r} 行第 {c} 列")
                if len(word) != 1:
                    raise ValueError(f"{name}：一个格子放一个字，第 {r} 行第 {c} 列给了 {len(word)} 个")
                if word[0] in cells:
                    other = cells[word[0]]
                    raise ValueError(f"{name}：第 {other[0]} 行第 {other[1]} 列和第 {r} 行第 {c} 列放在了同一个字"
                                     f"（第 {word[0]} 个）：排布要一格一个位置")
                cells[word[0]] = (r, c)
        sizes[name] = (max(cells) + 1) * WORD_BYTES
        patterns[f"{name} · 按行写"] = (lambda f, where: lambda lane, k: _words(f(k, lane), where))(layout, name)
        patterns[f"{name} · 按列读"] = (lambda f, where: lambda lane, k: _words(f(lane, k), where))(layout, name)
    return patterns, sizes, TILE


def _ways_text(rounds: float, ideal: float) -> str:
    """「32 轮」；理想不是 1 轮时写上理想：「4 轮（理想 2）」。"""
    text = f"{rounds:g} 轮"
    return text if ideal == 1 else f"{text}（理想 {ideal:g}）"


def _print_banks(table: pd.DataFrame, steps: int) -> None:
    measured = "measured_ms" in table
    head = ["#", "访问方式", "一步几个字", "32 个 bank", "64 个 bank"]
    head += ["用到的 LDS（字节）"] if "lds_bytes" in table else []
    head += ["实测 ms", "比最快的慢"] if measured else []
    rows = [head]
    for index, (name, row) in enumerate(table.iterrows(), 1):
        line = [str(index), name, f"{row['words']:g}", _ways_text(row["rounds32"], row["ideal32"]),
                _ways_text(row["rounds64"], row["ideal64"])]
        if "lds_bytes" in table:
            line.append(f"{int(row['lds_bytes'])}")
        if measured:
            missing = pd.isna(row["measured_ms"])
            line += ["–" if missing else f"{row['measured_ms']:.4g}", "–" if missing else f"{row['slowdown']:.2f}×"]
        rows.append(line)
    each = "平均每步" if steps > 1 else "一步"
    print(f"一个 wave 的 {LANES} 个 lane 同一步各要几个 4 字节的字；{each}要几轮（模型：同一个字只算一次，一轮里每个 bank 送一个字）：")
    print(_aligned(rows, right={0, 2, *range(5, len(head))}, indent="  "))


#: 热力图的颜色：一个 bank 要 0 个字是白的，1 个（不冲突）是绿的，越多越红。分界是要几个字。
_HEAT = ((0, "#ffffff"), (1, "#9fd5b0"), (2, "#fde0a1"), (4, "#f8b26a"), (8, "#ef7d4a"), (16, "#d2452b"),
         (32, "#8f1d16"), (math.inf, "#4a0d0a"))


def _plot_banks(result: Banks):
    """左边：每种访问方式（一行）第一步每个 bank 要几个字，按 32 个 bank 算（白的没人要，绿的一个，越多越红）；有实测时
    右边并排画模型的倍数和实测慢几倍。图上的字用英文，行号同表里的 #：不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import numpy as np

    names = list(result.table.index)
    grid = np.array([result.requests[name] for name in names])
    measured = "measured_ms" in result.table
    size = (9.5 if measured else 7.5, 0.42 * len(names) + 1.4)
    if measured:
        figure, (left, right) = plt.subplots(1, 2, figsize=size, sharey=True, width_ratios=[3, 1.6], layout="constrained")
    else:
        figure, left = plt.subplots(figsize=size, layout="constrained")
    edges = [-0.5, *(limit + 0.5 for limit, _ in _HEAT[:-1]), max(64.5, float(grid.max()) + 0.5)]
    image = left.imshow(grid, aspect="auto", cmap=ListedColormap([color for _, color in _HEAT]),
                        norm=BoundaryNorm(edges, len(_HEAT)))
    left.set_xticks(np.arange(-0.5, BANK_MODELS[0]), minor=True)
    left.set_yticks(np.arange(-0.5, len(names)), minor=True)
    left.grid(which="minor", color="#e2e8f0", linewidth=0.5)
    left.tick_params(which="minor", length=0)
    left.set_yticks(range(len(names)), [str(index) for index in range(1, len(names) + 1)])
    left.set_xticks(range(0, BANK_MODELS[0], 4))
    left.set_xlabel(f"bank (model: {BANK_MODELS[0]} banks x {WORD_BYTES} bytes)")
    left.set_ylabel("access pattern (# in the table)")
    left.set_title("words requested from each bank in one step (green: 1, red: conflict)", fontsize=10)
    if not measured:
        for row, name in enumerate(names):
            rounds = result.table.loc[name, "rounds32"]
            left.annotate(f"{rounds:g} round{'' if rounds == 1 else 's'}", (1.01, row),
                          xycoords=("axes fraction", "data"), va="center", fontsize=8)
    if not measured:
        return left
    rows = np.arange(len(names))
    timed = result.table["slowdown"].notna().to_numpy()
    right.barh(rows - 0.25, result.table["ways32"], height=0.25, color="#b35b30", label="model, 32 banks")
    right.barh(rows, result.table["ways64"], height=0.25, color="#e0a77f", label="model, 64 banks")
    right.barh(rows[timed] + 0.25, result.table["slowdown"][timed], height=0.25, color="#2f6f83", label="measured")
    right.set_xscale("log", base=2)
    right.set_xlim(left=0.8)
    right.set_xlabel("x (model: rounds / ideal; measured: time / fastest)", fontsize=8)
    right.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    right.grid(axis="x", alpha=0.2)
    return left


def banks(patterns=None, *, tile=None, steps: int = 1, measured: Comparison | None = None,
          plot: bool = True) -> Banks:
    """bank 冲突的模型（3-5 访存进阶，模块说明）：一个 wave 的 32 个 lane 同一步各要几个 4 字节的字，按 32 个和 64 个 bank
    各算要几轮。

    patterns：{名字: 访问方式}。访问方式写步长（整数 p：第 lane 个 lane 要第 lane × p 个字，相邻两个 lane 隔 p 个字），或者
    函数：lambda lane: 字号；要看好几步时写 lambda lane, k: 字号，steps 写一共几步（k 从 0 数到 steps − 1）。字号是第几个
    4 字节的字（float 数组的下标）；一个 lane 一步要几个字时返回一个列表。
    tile：{名字: lambda r, c: 字号}，一块 32 × 32 的 tile 第 r 行第 c 列放在第几个字。每种排布算两行：按行写（第 k 步 32 个
    lane 写第 k 行的 32 列）和按列读（第 k 步 32 个 lane 读第 k 列的 32 行），各 32 步；再写这种排布用到的 LDS（用到的
    最后一个字 + 1，乘 4 字节：数组声明得更大时，多出来的不算）。
    patterns 和 tile 写一个。
    measured：hg.compare 的结果。名字和访问方式一样的那几行，并进实测的中位数和比最快的慢几倍，再画在模型旁边。
    plot=True 时画图：每种访问方式第一步每个 bank 要几个字（按 32 个 bank 算），图上的字是英文，行号同表里的 #。
    """
    if (patterns is None) == (tile is None):
        raise TypeError("patterns 和 tile 写一个：patterns={名字: 步长或 lambda lane: 字号}，或者 tile={名字: lambda r, c: 字号}")
    sizes = {}
    if tile is not None:
        if steps != 1:
            raise ValueError("tile= 自己定步数（32 行、32 列各一步），不用写 steps")
        found, sizes, steps = _tile_patterns(tile)
    else:
        if not isinstance(patterns, Mapping) or not patterns:
            raise TypeError("patterns 要是 {名字: 访问方式}，至少一种")
        if isinstance(steps, bool) or not isinstance(steps, numbers.Integral) or steps < 1:
            raise ValueError(f"steps 是一共看几步，要是正整数，现在是 {steps!r}")
        found = {}
        for name, spec in patterns.items():
            if not isinstance(name, str) or not name:
                raise ValueError("每种访问方式都要有名字（非空字符串）")
            found[name] = _pattern(name, spec)
    rows, requests = {}, {}
    for name, fn in found.items():
        rows[name], requests[name] = _evaluate(fn, steps)
        if sizes:
            rows[name]["lds_bytes"] = sizes[name.rsplit(" · ", 1)[0]]
    table = pd.DataFrame.from_dict(rows, orient="index")
    if measured is not None:
        if not isinstance(measured, Comparison):
            raise TypeError("measured 要是 hg.compare 的结果")
        matched = {name: measured.timings[name].median_ms for name in table.index if name in measured.timings}
        if not matched:
            raise ValueError(f"measured 里没有和访问方式同名的实现：访问方式是 {'、'.join(table.index)}，"
                             f"hg.compare 里是 {'、'.join(measured.timings)}")
        fastest = min(matched.values())
        table["measured_ms"] = [matched.get(name, math.nan) for name in table.index]
        table["slowdown"] = table["measured_ms"] / fastest
    result = Banks(table, requests)
    _print_banks(table, steps)
    if plot:
        _plot_banks(result)
    return result

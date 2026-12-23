"""wave 内协作（3-6）：一个 wave 里的 lane 怎样不经过 LDS 交换数据。

    hg.lanes(got)          每个 lane 拿到的是哪个 lane 的数。got 是 {换法: 每个 lane 拿到的数}：换之前每个 lane 拿出自己的编号
                           （0 到 31），换完拿到几，就是从哪个 lane 来的；负数是没拿到。打印一张表（一行 16 个 lane，分两段），
                           再画一张图：同一行来的、另一行来的、自己的、没拿到的，颜色不一样。
    hg.exchanges(kernels)  读 kernel 编成的汇编（同 3-2 的 hg.isa），数 lane 之间换数的指令：DPP、v_permlane、v_readlane、
                           借 LDS 硬件换数的 ds_bpermute，和真的读写 LDS、等 LDS、barrier 各几条；再按源码一行一行列出来。

lane 之间换数的几种指令（RDNA4 指令集手册，下文简称 ISA）：
- DPP（ISA 7.9 节）：运算指令的一个操作数修饰，第一个源操作数从别的 lane 取，取数和运算是同一条指令。DPP16 只在一行 16 个
  lane 里取（lane 0–15、16–31 各是一行，ISA 7.9.1 节）：row_shr:k 取同一行往前第 k 个，row_xmask:k 取同一行的 lane ^ k，
  quad_perm 在相邻 4 个 lane 里任意取；DPP8 在相邻 8 个 lane 里任意取（ISA 7.9.2 节）。取不到的（例如 row_shr 越过了一行的
  开头）按 bound_ctrl 处理：当 0 用，或者这个 lane 不写。
- v_permlane16_b32、v_permlanex16_b32（ISA 7.9 节）：在一行 16 个 lane 里任意取，或者到另一行去取；RDNA4 另有每个 lane 自己
  选的 _var 版。
- v_readlane_b32、v_readfirstlane_b32、v_writelane_b32（ISA 7.2 节）：把一个 lane 的 VGPR 读进 SGPR（标量寄存器，整个 wave
  只有一份），或者反过来写进一个 lane。
- ds_bpermute_b32、ds_permute_b32、ds_swizzle_b32（ISA 12.5 节、12.5.2 节）：借 LDS 的硬件在 lane 之间换数，不往 LDS 里存，
  也不占 LDS；可它们是 LDS 指令，结果要用 s_wait_dscnt 等回来。HIP 的 __shfl、__shfl_xor、__shfl_up、__shfl_down 编出来都是
  ds_bpermute_b32（ROCm 的 hip/amd_detail/amd_warp_functions.h）。

表里数的是汇编里写了几条，不是执行了几次：循环里的一条要执行很多遍；编译器把循环展开几份时，同一条指令也写几遍。
「等 LDS」数的是 s_wait_dscnt 这类等 LDS 指令回来的等待（RDNA4 的写法；RDNA3 写成 s_waitcnt lgkmcnt(N)，那里面还掺着标量
读）。「barrier」数的是 __syncthreads() 编出的等待：RDNA4 是一对 s_barrier_signal、s_barrier_wait（ISA 5.6 节），只数后一条。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import numbers
import re

import pandas as pd

from .assembly import Isa, _clip, _read
from .lab import _aligned
from .memory import _named

#: 一行几个 lane：DPP16 只在一行里取数（ISA 7.9.1 节），v_permlanex16 到另一行去取。
ROW = 16
#: 换数的指令按这几类数，按打印的顺序：（键, 表头）。
CLASSES = (("dpp", "DPP"), ("permlane", "permlane"), ("readlane", "readlane"), ("crossbar", "ds_bpermute 等"),
           ("lds", "读写 LDS"), ("wait", "等 LDS"), ("barrier", "barrier"))

_CROSSBAR = re.compile(r"ds_(?:b?permute|swizzle)")
_READLANE = re.compile(r"v_(?:readlane|readfirstlane|writelane)_b32$")
#: DPP 的写法：DPP16 的 row_shr:1、row_xmask:8、row_mirror、quad_perm:[1,0,3,2]，DPP8 的 dpp8:[…]（LLVM 的汇编格式）。
_DPP_CONTROL = re.compile(r"\b(row_(?:shl|shr|ror|share|xmask|bcast|newbcast):\d+|row_(?:half_)?mirror|wave_(?:shl|shr|rol|ror):\d+|"
                          r"quad_perm:\[[\d,\s]+\]|dpp8:\[[\d,\s]+\])")
_LDS_WAIT = re.compile(r"s_wait_(?:\w+_)?dscnt$")


def _class(op: str, text: str) -> str | None:
    """这条指令属于哪一类（CLASSES 的键）；和 lane 之间换数、等 LDS、barrier 都无关的是 None。"""
    if op.startswith("ds_"):
        return "crossbar" if _CROSSBAR.match(op) else "lds"
    if op.startswith("v_"):
        if op.endswith("_dpp") or _DPP_CONTROL.search(text):
            return "dpp"
        if op.startswith("v_permlane"):
            return "permlane"
        if _READLANE.match(op):
            return "readlane"
        return None
    if _LDS_WAIT.match(op) or (op == "s_waitcnt" and "lgkmcnt" in text):
        return "wait"
    if op in ("s_barrier", "s_barrier_wait"):
        return "barrier"
    return None


def _control(text: str) -> str:
    """DPP 指令取数的方式，例如 row_shr:1；别的指令是空字符串。"""
    found = _DPP_CONTROL.search(text)
    return found.group(1).replace(" ", "") if found else ""


@dataclass(frozen=True, eq=False)
class Exchanges:
    """hg.exchanges() 的结果。table 每个 kernel 一行，每类指令（CLASSES）汇编里写了几条。instructions[名字] 是这个
    kernel 里这几类指令的每一条：line（源码第几行，0 是没记在哪一行上）、class（类别）、op、control（DPP 取数的方式）、
    text（整条指令）。isas[名字] 是 hg.isa 读出的汇编。"""

    table: pd.DataFrame
    instructions: dict[str, pd.DataFrame]
    isas: dict[str, Isa]

    def __repr__(self) -> str:
        return f"Exchanges({'、'.join(self.instructions)})"


def _found(isa: Isa) -> pd.DataFrame:
    rows = [(line, kind, op, _control(text) if kind == "dpp" else "", text)
            for line, op, text in zip(isa.table["line"], isa.table["op"], isa.table["text"])
            if (kind := _class(op, text)) is not None]
    return pd.DataFrame(rows, columns=["line", "class", "op", "control", "text"])


def _by_line(found: pd.DataFrame, isa: Isa) -> str:
    """按源码一行一行列成表：行号、源码、这一行编出的这几类指令（同样的指令合起来写几条，例如 ds_bpermute_b32 ×20）。"""
    rows = [["行", "源码", "指令"]]
    for number in sorted(set(found["line"]), key=lambda value: (value == 0, value)):
        here = found[found["line"] == number]
        counts: dict[str, int] = {}
        for op, control in zip(here["op"], here["control"]):
            key = f"{op} {control}" if control else op
            counts[key] = counts.get(key, 0) + 1
        source = _clip(isa.source.get(number, ""), 44) if number else "（编译器没把它们记在哪一行上）"
        rows.append([str(number) if number else "–", source, " · ".join(f"{key} ×{count}" for key, count in counts.items())])
    return _aligned(rows, right={0}, indent="    ")


def exchanges(kernels) -> Exchanges:
    """lane 之间换数的指令（3-6 wave 内协作，模块说明）。

    kernels：一个 kernel，或者 {名字: kernel}。HIP 版是 %%hip 编好的 kernel（hg.variant 的结果也行）；Triton 版是启动 kernel
    时返回的、编好的 kernel，例如 compiled = sums_kernel[grid](...)。每个 kernel 读一遍汇编（同 hg.isa），打印一张表：DPP、
    permlane、readlane、ds_bpermute 这类借 LDS 硬件换数的、真的读写 LDS 的、等 LDS 的、barrier 各写了几条（汇编里写了几条，
    不是执行了几次）；再按源码一行一行列出这几类指令，同一行里同样的指令合起来写几条。
    """
    named = _named(kernels)
    rows, instructions, isas, listing = {}, {}, {}, []
    for name, kernel in named.items():
        isa = _read(kernel, "hg.exchanges")
        found = _found(isa)
        counts = found["class"].value_counts()
        rows[name] = {key: int(counts.get(key, 0)) for key, _ in CLASSES}
        instructions[name], isas[name] = found, isa
        listing.append(f"  {name}：" + ("没有这几类指令" if found.empty else ""))
        if not found.empty:
            listing.append(_by_line(found, isa))
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[key for key, _ in CLASSES])
    head = ["", *(label for _, label in CLASSES)]
    lines = [head] + [[name, *(str(row[key]) if row[key] else "–" for key, _ in CLASSES)] for name, row in rows.items()]
    print("lane 之间换数的指令，汇编里写了几条（不是执行了几次；循环展开几份，同一条就写几遍）：")
    print(_aligned(lines, right=set(range(1, len(head))), indent="  "))
    print("按源码一行一行看：")
    print("\n".join(listing))
    return Exchanges(table, instructions, isas)


# ---------------------------------------------------------------- 每个 lane 拿到的是谁的数

@dataclass(frozen=True, eq=False)
class Lanes:
    """hg.lanes() 的结果。table 每种换法一行、每个 lane 一列：这个 lane 拿到的是第几个 lane 的数，-1 是没拿到。
    other_row 是每种换法有几个 lane 从另一行（隔 16 个 lane 的那一半）拿到数。"""

    table: pd.DataFrame
    other_row: pd.Series

    def __repr__(self) -> str:
        return f"Lanes({len(self.table)} 种换法，{self.table.shape[1]} 个 lane)"


def _sources(name: str, values, width: int | None) -> list[int]:
    """一种换法的结果 → 每个 lane 拿到的 lane 编号（-1 是没拿到）。"""
    if hasattr(values, "detach"):
        values = values.detach().cpu().reshape(-1).tolist()
    elif isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name}：要是每个 lane 拿到的数，一个 Tensor 或者一串数")
    found = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or value != value or float(value) != int(value):
            raise ValueError(f"{name}：每个数要是拿到的 lane 编号（整数），现在有 {value!r}")
        found.append(int(value))
    if not found or len(found) % ROW:
        raise ValueError(f"{name}：一个 wave 的 lane 数要是 {ROW} 的倍数（RDNA 的计算 kernel 是 32 个），现在是 {len(found)} 个")
    if width is not None and len(found) != width:
        raise ValueError(f"{name} 有 {len(found)} 个 lane，前面的换法是 {width} 个：几种换法要在同样大的 wave 里比")
    if max(found) >= len(found):
        raise ValueError(f"{name}：拿到的编号 {max(found)} 超出了这个 wave（0 到 {len(found) - 1}）；换之前每个 lane 要拿出自己的编号")
    return [value if value >= 0 else -1 for value in found]


def _print_lanes(table: pd.DataFrame, other_row: pd.Series) -> None:
    lanes = table.shape[1]
    print(f"每个 lane 拿到的是哪个 lane 的数（– 是没拿到）。{ROW} 个 lane 是一行：DPP 只在一行里取数。")
    for start in range(0, lanes, ROW):
        print(f"lane {start}–{start + ROW - 1}（第 {start // ROW + 1} 行）：")
        rows = [["#", "换法", *(str(lane) for lane in range(start, start + ROW))]]
        for index, (name, row) in enumerate(table.iterrows(), 1):
            rows.append([str(index), name, *("–" if value < 0 else str(value) for value in row.iloc[start:start + ROW])])
        print(_aligned(rows, right={0, *range(2, ROW + 2)}, indent="  "))
    print("从另一行拿到数的 lane：" + " · ".join(f"{name} {count} 个" for name, count in other_row.items()))


#: 图上的颜色：没拿到、自己的、同一行别的 lane 的、另一行的。
_COLORS = ("#ffffff", "#e2e8f0", "#7fb3d5", "#f0a35e")


def _plot_lanes(result: Lanes):
    """每种换法一行、每个 lane 一格，格子里写拿到的是第几个 lane 的：蓝的来自同一行别的 lane，橙的来自另一行，灰的是自己的，
    白的没拿到；竖线分开两行。图上的字用英文，行号同表里的 #：不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import numpy as np

    table = result.table
    count, lanes = table.shape
    sources = table.to_numpy()
    kinds = np.zeros_like(sources)
    for lane in range(lanes):
        column = sources[:, lane]
        kinds[:, lane] = np.where(column < 0, 0, np.where(column == lane, 1, np.where(column // ROW == lane // ROW, 2, 3)))
    _, axes = plt.subplots(figsize=(min(0.3 * lanes + 1.8, 13), 0.42 * count + 1.3), layout="constrained")
    axes.imshow(kinds, aspect="auto", cmap=ListedColormap(_COLORS), vmin=-0.5, vmax=3.5)
    for row in range(count):
        for lane in range(lanes):
            if sources[row, lane] >= 0:
                axes.text(lane, row, str(sources[row, lane]), ha="center", va="center", fontsize=6)
    for edge in range(ROW, lanes, ROW):
        axes.axvline(edge - 0.5, color="#334155", linewidth=1.2)
    axes.set_xticks(np.arange(-0.5, lanes), minor=True)
    axes.set_yticks(np.arange(-0.5, count), minor=True)
    axes.grid(which="minor", color="#cbd5e1", linewidth=0.5)
    axes.tick_params(which="minor", length=0)
    axes.set_xticks(range(0, lanes, 4))
    axes.set_yticks(range(count), [str(index) for index in range(1, count + 1)])
    axes.set_xlabel(f"lane (one row = {ROW} lanes)")
    axes.set_ylabel("exchange (# in the table)")
    axes.set_title("which lane each lane got its value from (blue: same row, orange: other row, gray: itself, white: none)",
                   fontsize=9, loc="left")
    return axes


def lanes(got, *, plot: bool = True) -> Lanes:
    """每个 lane 拿到的是哪个 lane 的数（3-6 wave 内协作，模块说明）。

    got：{换法: 每个 lane 拿到的数}，例如 {"__shfl_xor(v, 1)": out[0], …}。换之前每个 lane 拿出自己的编号（0 到 31），换完
    拿到几，就是从哪个 lane 来的；没拿到的写负数（例如 DPP 不写的 lane 留着事先填的 -1）。每种换法一样多个 lane。
    打印一张表：每 16 个 lane（一行）一段，再写每种换法有几个 lane 从另一行拿到数。plot=True 时画图：每种换法一行，格子里写
    拿到的是第几个 lane 的，颜色分同一行、另一行、自己的、没拿到。
    """
    if not isinstance(got, Mapping) or not got:
        raise TypeError("got 要是 {换法: 每个 lane 拿到的数}，至少一种")
    if not isinstance(plot, bool):
        raise TypeError("plot 只能写 True 或 False")
    rows, width = {}, None
    for name, values in got.items():
        if not isinstance(name, str) or not name:
            raise ValueError("每种换法都要有名字（非空字符串）")
        rows[name] = _sources(name, values, width)
        width = len(rows[name])
    table = pd.DataFrame.from_dict(rows, orient="index", columns=range(width))
    other_row = pd.Series({name: sum(1 for lane, source in enumerate(row) if source >= 0 and source // ROW != lane // ROW)
                           for name, row in rows.items()}, dtype=int)
    result = Lanes(table, other_row)
    _print_lanes(table, other_row)
    if plot:
        _plot_lanes(result)
    return result

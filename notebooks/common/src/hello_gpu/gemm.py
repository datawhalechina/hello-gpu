"""GEMM 一：分块与复用（3-7）：一块 tile 选多大，读进来的数用几次、LDS 要多少、组数够不够分。

    hg.tiles(plans, M=…, N=…, K=…)  每种分块算一笔账（见下面几条），列成一张表。给了 measured=（hg.rounds 或 hg.compare 的
                                    结果），再并上实测的中位数和算力；给了 occupancy=（hg.occupancy 的结果），再并上编出来的
                                    VGPR、LDS 和一条 SIMD 住几个 wave。有实测的行时画一张「算力—算术强度」图。

C = A @ B：A 是 M × K，B 是 K × N，C 是 M × N，都按行存；一共 M·N·K 次乘加，2·M·N·K 次浮点运算（2-4）。每个数 s 个字节：
默认是 FP32（s = 4），3-8 的 FP16 写 dtype=torch.float16（s = 2）。
一种分块写成 {"BM": …, "BN": …, "BK": …, "threads": …}（Triton 版可以写 num_warps、num_stages，同启动参数）：
- 一组线程算 C 的一块 BM × BN。K 方向一圈走 BK：读 A 的 BM × BK 一块、B 的 BK × BN 一块，s·BK·(BM + BN) 字节，
  做 BM·BN·BK 次乘加。
- 读进来的数用几次：A 的每个数和这一块的 BN 列各乘一次，用 BN 次；B 的每个数用 BM 次。
- 算术强度（每读 1 字节做几次浮点运算）= 2·BM·BN·BK ÷ (s·BK·(BM + BN)) = 2·BM·BN ÷ (s·(BM + BN)) FLOP/字节，和 BK
  无关；FP32 是 BM·BN ÷ (2·(BM + BN))。不分块（一个线程算一个数，每次乘加读 A、B 各一个数）相当于 1 × 1 的块：FP32 是
  0.25 FLOP/字节。同样的块，FP16 的数只有一半大，算术强度翻倍。
- 一共读多少：每一块读 A 的 BM 行、B 的 BN 列，各 K 个数（出界的不读）。A 一共读 ceil(N / BN) 遍、B 读 ceil(M / BM)
  遍：s·K·(M·ceil(N / BN) + N·ceil(M / BM)) 字节。最少是 A、B 各读一遍，s·(M·K + K·N)。按读指令算，读的是显存里的
  A、B，中间经过各级缓存：重复读的不一定每次都到显存。
- LDS：A、B 各一块，s·BK·(BM + BN) 字节；buffers 份（双缓冲是 2）。Triton 写 num_stages 时按 Triton 3.9 的 AMD 后端
  算：LDS 里放 num_stages − 1 份，num_stages 是 1 时 1 份（编出来的 TTGIR 里 ttg.local_alloc 的形状）。Triton 还可能借
  LDS 做别的（例如把结果换成写显存的排法），编出来的 LDS 看 occupancy=。一组最多 64 KB（ISA 2.3 节），超了的标 ✗。
- 组数：ceil(M / BM)·ceil(N / BN)，平均每个 CU 几组（CU 数读这张卡的，没有 GPU 时写 cus=，都没有就不列）。
- 每个线程算几个数：BM·BN ÷ threads。Triton 一组是 num_warps 个 wave，threads = num_warps × 32：RDNA 上 Triton 按
  wave32 编（gfx12 的 warp_size 是 32）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import numbers

import pandas as pd
import torch

from .lab import Timing, _aligned, _bytes, _cached_peak, _device, _plain, _rate
from .registers import LDS_PER_GROUP, _kib

#: Triton 一个 warp 几个 lane（RDNA 上按 wave32 编）。
TRITON_WARP = 32
#: 一种分块能写的键：块的大小三个必写；每组线程写 threads（HIP）或 num_warps（Triton）；LDS 几份写 buffers 或 num_stages。
_KEYS = ("BM", "BN", "BK", "threads", "num_warps", "buffers", "num_stages")
#: 表头里写的格式名；别的类型照 PyTorch 的写法。
_DTYPE_NAMES = {torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16", torch.float64: "FP64"}


def _dtype_name(dtype: torch.dtype) -> str:
    return _DTYPE_NAMES.get(dtype, str(dtype).removeprefix("torch."))


@dataclass(frozen=True)
class Plan:
    """一种分块：一组算 C 的 BM × BN，K 一圈走 BK，每组 threads 个线程，LDS 里 A、B 各放 buffers 份。"""

    BM: int
    BN: int
    BK: int
    threads: int
    buffers: int


@dataclass(frozen=True, eq=False)
class Tiles:
    """hg.tiles() 的结果：plans 是每种分块（名字 → Plan），table 是打印的那张表的数（一种分块一行），dtype 是 A、B 存成的
    类型（每个数几个字节跟着它算）。"""

    M: int
    N: int
    K: int
    plans: dict[str, Plan]
    table: pd.DataFrame
    dtype: torch.dtype = torch.float32

    def __repr__(self) -> str:
        return (f"Tiles({len(self.plans)} 种分块：{'、'.join(self.plans)}；C 是 {self.M} × {self.N}，K = {self.K}，"
                f"{_dtype_name(self.dtype)})")


def _size(name: str, key: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name}：{key} 要是正整数，现在是 {value!r}")
    return int(value)


def _plan(name, spec) -> Plan:
    """检查一种分块的写法，换成 Plan。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("每种分块都要有名字（非空字符串）")
    if not isinstance(spec, Mapping):
        raise TypeError(f'{name}：写成 dict(BM=64, BN=64, BK=16, threads=256)，Triton 版可以写 num_warps、num_stages')
    unknown = [key for key in spec if key not in _KEYS]
    if unknown:
        raise ValueError(f"{name}：不认识 {'、'.join(map(str, unknown))}；能写的是 {'、'.join(_KEYS)}")
    missing = [key for key in ("BM", "BN", "BK") if key not in spec]
    if missing:
        raise ValueError(f"{name}：缺少 {'、'.join(missing)}：块的大小 BM、BN、BK 都要写")
    for one, other in (("threads", "num_warps"), ("buffers", "num_stages")):
        if one in spec and other in spec:
            raise ValueError(f"{name}：{one} 和 {other} 只写一个")
    if "threads" not in spec and "num_warps" not in spec:
        raise ValueError(f"{name}：要写每组几个线程：HIP 版写 threads=，Triton 版写 num_warps=")
    sizes = {key: _size(name, key, spec[key]) for key in spec}
    threads = sizes["threads"] if "threads" in sizes else sizes["num_warps"] * TRITON_WARP
    buffers = sizes.get("buffers", max(1, sizes.get("num_stages", 1) - 1))
    return Plan(sizes["BM"], sizes["BN"], sizes["BK"], threads, buffers)


def _account(plan: Plan, M: int, N: int, K: int, cus: int | None, size: int = 4) -> dict:
    """一种分块的账（模块说明）；size 是每个数几个字节。"""
    tiles_m, tiles_n = -(-M // plan.BM), -(-N // plan.BN)
    groups = tiles_m * tiles_n
    read = size * K * (M * tiles_n + N * tiles_m)
    row = {"BM": plan.BM, "BN": plan.BN, "BK": plan.BK, "threads": plan.threads, "per_thread": plan.BM * plan.BN / plan.threads,
           "reuse_a": plan.BN, "reuse_b": plan.BM, "intensity": 2 * plan.BM * plan.BN / (size * (plan.BM + plan.BN)),
           "read_bytes": read, "read_times": read / (size * (M * K + K * N)),
           "lds": size * plan.BK * (plan.BM + plan.BN) * plan.buffers, "buffers": plan.buffers, "groups": groups}
    if cus:
        row["per_cu"] = groups / cus
    return row


def _timings(measured) -> dict[str, Timing]:
    """measured 里每种写法的计时：hg.rounds、hg.compare 的结果（有 .timings），或者 {名字: hg.bench 的结果}。"""
    found = getattr(measured, "timings", measured)
    if not isinstance(found, Mapping) or not all(isinstance(value, Timing) for value in found.values()):
        raise TypeError("measured 要是 hg.rounds() 或 hg.compare() 的结果，或者 {名字: hg.bench() 的结果}")
    return dict(found)


def _occupancies(occupancy) -> dict:
    """occupancy 里每种写法的资源：hg.occupancy() 一次算了好几份时的结果（名字 → Occupancy）。"""
    from .registers import Occupancy

    if not isinstance(occupancy, Mapping) or not all(isinstance(value, Occupancy) for value in occupancy.values()):
        raise TypeError("occupancy 要是 hg.occupancy() 一次算了好几份时的结果（例如 hg.occupancy(tiled, T=[1, 2, 4, 8])），"
                        "名字和 plans 里的一样")
    return dict(occupancy)


def _num(value: float) -> str:
    """整数照写，别的三四位有效数字：16.0 → 16，0.25 → 0.25，21.47 → 21.5。"""
    value = float(value)
    return str(int(value)) if value.is_integer() else _plain(value)


def _cells(name: str, row: Mapping, columns: list[str]) -> list[str]:
    """表里一行的字。row 是 table 的一行：没并上的数是 nan，写成 —。"""
    def known(key: str) -> bool:
        return key in row and not math.isnan(row[key])

    text = {
        "tile": " × ".join(_num(row[key]) for key in ("BM", "BN", "BK")),
        "threads": _num(row["threads"]),
        "per_thread": _num(row["per_thread"]),
        "reuse": f"{_num(row['reuse_a'])} / {_num(row['reuse_b'])}",
        "intensity": _num(row["intensity"]),
        "read": f"{_bytes(row['read_bytes'])}（{_num(row['read_times'])} 倍）",
        "lds": _kib(row["lds"]) + ("" if row["buffers"] == 1 else f"（{_num(row['buffers'])} 份）")
               + (" ✗" if row["lds"] > LDS_PER_GROUP else ""),
        "groups": _num(row["groups"]) + (f"（每个 CU {_num(row['per_cu'])}）" if known("per_cu") else ""),
        "vgpr": _num(row["vgpr"]) if known("vgpr") else "—",
        "built_lds": _kib(row["built_lds"]) if known("built_lds") else "—",
        "waves": _num(row["waves"]) if known("waves") else "—",
        "median_ms": f"{row['median_ms']:.4g}" if known("median_ms") else "—",
        "tflops": _plain(row["tflops"]) if known("tflops") else "—",
    }
    return [name] + [text[column] for column in columns]


_HEADERS = {"tile": "块 BM × BN × BK", "threads": "每组线程", "per_thread": "每个线程算几个", "reuse": "读一次用几次 A / B",
            "intensity": "算术强度", "read": "一共读（是最少的几倍）", "lds": "LDS（A、B 各一块）", "groups": "组数",
            "vgpr": "VGPR", "built_lds": "LDS（编出来的）", "waves": "住几个 wave", "median_ms": "中位数 ms",
            "tflops": "算力 TFLOPS"}


def _print_tiles(result: Tiles, unmatched: dict[str, list[str]]) -> None:
    table = result.table
    columns = ["tile", "threads", "per_thread", "reuse", "intensity", "read", "lds", "groups"]
    columns += [key for key in ("vgpr", "built_lds", "waves") if key in table and table[key].notna().any()]
    columns += [key for key in ("median_ms", "tflops") if key in table and table[key].notna().any()]
    rows = [[""] + [_HEADERS[column] for column in columns]]
    rows += [_cells(name, table.loc[name].to_dict(), columns) for name in table.index]
    right = {index + 1 for index, column in enumerate(columns) if column not in ("tile", "read", "lds", "groups")}
    print(f"分块的账 · C = A @ B，A 是 {result.M} × {result.K}，B 是 {result.K} × {result.N}（{_dtype_name(result.dtype)}，"
          f"每个数 {result.dtype.itemsize} 字节）：一组算 C 的一块，K 一圈走 BK")
    print(_aligned(rows, right=right, indent="  "))
    print("  读一次用几次：从显存那一层读进来的 A、B 的数，各和几个数相乘；算术强度 = 2·BM·BN·BK ÷ 一圈读的字节"
          "（FLOP/字节）；一共读：A 读 ceil(N / BN) 遍、B 读 ceil(M / BM) 遍，最少是各读一遍")
    if "lds" in table and (table["lds"] > LDS_PER_GROUP).any():
        print(f"  ✗：一组要的 LDS 超过 {_kib(LDS_PER_GROUP)}（一组最多这么多，ISA 2.3 节），这种分块启动不了")
    if "tflops" in table and table["tflops"].notna().any():
        print("  算力 = 2·M·N·K ÷ 中位数")
    for what, names in unmatched.items():
        if names:
            print(f"  （{what} 里的 {'、'.join(names)} 不在 plans 里，没有并进来：名字要和 plans 的一样）")


def _plot_tiles(result: Tiles):
    """有实测的分块画成点：横轴算术强度（对数），纵轴实测算力；这张卡缓存了实测峰值时画一条横虚线。图上的字用英文：
    不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt

    table = result.table[result.table["tflops"].notna()]
    _, axes = plt.subplots(figsize=(6.4, 4), layout="constrained")
    axes.set_xscale("log", base=2)
    axes.plot(table["intensity"], table["tflops"], marker="o", linestyle="none", color="#2f6f83")
    for name, row in table.iterrows():
        axes.annotate(str(name), (row["intensity"], row["tflops"]), xytext=(5, 4), textcoords="offset points",
                      fontsize=8)
    peak = None
    if torch.version.hip is not None and torch.cuda.is_available():
        record = _cached_peak(_device())
        peak = record["tflops"] if record else None
    if peak:
        axes.axhline(peak, linestyle="--", linewidth=1, color="#94a3b8")
        axes.annotate("measured FP32 FMA peak (hg.peak)", (table["intensity"].min(), peak), xytext=(0, -12),
                      textcoords="offset points", fontsize=7, color="#64748b")
    axes.set_ylim(0, max([*table["tflops"], peak or 0]) * 1.15)
    axes.set_xlabel("arithmetic intensity of the tile (FLOP/byte read, log scale)")
    axes.set_ylabel("measured TFLOPS")
    axes.set_title(f"C = A @ B, M = {result.M}, N = {result.N}, K = {result.K}", fontsize=9, loc="left")
    axes.grid(alpha=0.2)
    return axes


def tiles(plans: Mapping[str, Mapping], *, M: int, N: int, K: int, measured=None, occupancy=None, cus: int | None = None,
          dtype: torch.dtype = torch.float32, plot: bool = True) -> Tiles:
    """每种分块算一笔账，列成一张表（3-7 GEMM 一，模块说明）。

    plans：{名字: dict(BM=…, BN=…, BK=…, threads=…)}；Triton 版的 threads 可以写成 num_warps，LDS 几份可以写 num_stages
    （同 Triton 的启动参数），HIP 版双缓冲写 buffers=2。M、N、K：C = A @ B 里 A 是 M × K，B 是 K × N。
    measured：hg.rounds() 或 hg.compare() 的结果（或者 {名字: hg.bench() 的结果}），名字和 plans 一样的行并上中位数和
    算力 2·M·N·K ÷ 中位数；occupancy：hg.occupancy() 一次算了好几份时的结果，并上 VGPR、编出来的 LDS 和一条 SIMD 住几个
    wave。cus：CU 数，不写时读这张卡的（没有 GPU 就不列每个 CU 几组）。dtype：A、B 存成什么（3-8 的 FP16 是 torch.float16），
    每个数几个字节跟着它算：读的字节、算术强度和 LDS 都按它。plot=True 且有实测的行时画「算力—算术强度」图。
    打印一张表，返回 Tiles（table 是表里的数）。不用 GPU 也能算账。
    """
    if not isinstance(plans, Mapping) or not plans:
        raise TypeError('plans 要写成 {名字: dict(BM=…, BN=…, BK=…, threads=…)}，至少一种，例如 {"T=1": dict(BM=16, BN=16, '
                        'BK=16, threads=256)}')
    sizes = {key: _size("矩阵的大小", key, value) for key, value in (("M", M), ("N", N), ("K", K))}
    M, N, K = sizes["M"], sizes["N"], sizes["K"]
    if cus is not None:
        cus = _size("cus", "cus", cus)
    elif torch.version.hip is not None and torch.cuda.is_available():
        cus = int(_device()["cus"])
    if not isinstance(plot, bool):
        raise TypeError("plot 只能写 True 或 False")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError(f"dtype 要是浮点类型，例如 torch.float32、torch.float16，现在是 {dtype!r}")
    normalized = {name: _plan(name, spec) for name, spec in plans.items()}
    rows = {name: _account(plan, M, N, K, cus, dtype.itemsize) for name, plan in normalized.items()}
    unmatched = {}
    if occupancy is not None:
        found = _occupancies(occupancy)
        for name, row in rows.items():
            if name in found:
                result = found[name]
                row.update(vgpr=float(result.vgpr), built_lds=float(result.lds), waves=float(result.waves))
        unmatched["occupancy"] = [name for name in found if name not in rows]
    if measured is not None:
        timings = _timings(measured)
        for name, row in rows.items():
            if name in timings:
                median = timings[name].median_ms
                row.update(median_ms=median, tflops=_rate(2 * M * N * K, median, 1e9))
        unmatched["measured"] = [name for name in timings if name not in rows]
    table = pd.DataFrame.from_dict(rows, orient="index")
    result = Tiles(M, N, K, normalized, table, dtype)
    _print_tiles(result, unmatched)
    if plot and "tflops" in table and table["tflops"].notna().any():
        _plot_tiles(result)
    return result

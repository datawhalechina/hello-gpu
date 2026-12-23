"""GEMM 二：矩阵核心（3-8）：RDNA4 的矩阵指令（WMMA）怎样把数分给一个 wave 的 32 个 lane，低精度换来多少速度、丢掉多少精度。

    hg.fragments(held)   一条 16 × 16 × 16 的 WMMA 算完，每个 lane 手里 8 个数是 D 的哪几个。held 是每个 lane 原样写出来的
                         8 个数（32 × 8）：A 是单位矩阵、B 的第 r 行第 c 列是 16r + c 时，D = B，看到几就知道是 D 的哪个数。
                         打印 D 的每个数在哪个 lane、第几个 VGPR，和 ISA 7.12.2 节的表对一对，再画一张图。
    hg.formats(a, b)     同一对矩阵换成 FP32、FP16、BF16、FP8、BF8、INT8 各乘一遍（PyTorch 调用矩阵库）：先和 FP64 的参考答案
                         比误差，再计时。PyTorch 在这张卡上不支持的格式写出报错，不计时。
    hg.blas(library)     with hg.blas("rocblas"): 里的 torch.mm 用 rocBLAS，hg.blas("hipblaslt") 用 hipBLASLt，"default"
                         让 PyTorch 自己挑；进去时打印用的是哪个库、哪一版，出来时换回原来的。

WMMA（ISA 7.12 节）：一条指令算 D = A·B + C，A、B、C、D 都是 16 × 16，一个 wave 的 32 个 lane 一起算，每个矩阵分散在 32 个
lane 的寄存器里。FP16 的 A、B 每个 lane 拿 8 个数（4 个 VGPR），FP32 的 C、D 每个 lane 拿 8 个数（8 个 VGPR）。ISA 7.12.2 节
给 32 位结果的排法：D[行][列] 在 lane (行 ÷ 8)·16 + 列 的第 行 % 8 个 VGPR。

格式（位数是 符号·指数·尾数）：FP32 1·8·23，FP16 1·5·10，BF16 1·8·7（IEEE 754 和 bfloat16 的定义）；FP8 1·4·3（E4M3）、
BF8 1·5·2（E5M2），RDNA4 的叫法和两种范围见 ISA 7.5 节；INT8 是 8 位整数。最大的数用 torch.finfo、torch.iinfo 读。
FP8、BF8、INT8 的范围小，乘之前每个矩阵按自己绝对值最大的数缩放进范围：FP8、BF8 缩放到最大的数，INT8 缩放到 127 再四舍五入；
乘完再乘回两个缩放系数。FP8、BF8 用 torch._scaled_mm（结果存成 BF16），INT8 用 torch._int_mm（结果是 32 位整数）。
相对误差 = ‖C − C₆₄‖ ÷ ‖C₆₄‖（Frobenius 范数），C₆₄ 是两个 FP32 矩阵按 FP64 乘出来的；FP16、BF16 的结果也存成 FP16、BF16。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
import math
import numbers
import os

import pandas as pd
import torch

from .lab import _aligned, _first_line, _plain, _require_gpu, _time

#: 一个 wave 几个 lane（wave32）、一个 lane 拿 D 的几个数。
LANES = 32
PER_LANE = 8
#: D 是 SIZE × SIZE。
SIZE = 16


# ---------------------------------------------------------------- 一条 WMMA：谁拿着哪个数

@dataclass(frozen=True, eq=False)
class Fragments:
    """hg.fragments() 的结果。lane、vgpr 都是 16 × 16：D 的第 r 行第 c 列在哪个 lane 的第几个 VGPR（lane.loc[r, c]、
    vgpr.loc[r, c]）。matches_isa：每个数的位置都和 ISA 7.12.2 节的表一样。"""

    lane: pd.DataFrame
    vgpr: pd.DataFrame
    matches_isa: bool

    def __repr__(self) -> str:
        return f"Fragments（和 ISA 7.12.2 节的排法{'一样' if self.matches_isa else '不一样'}）"


def isa_place(row: int, col: int) -> tuple[int, int]:
    """ISA 7.12.2 节：wave32 里 32 位的 D[row][col] 在哪个 lane 的第几个 VGPR。"""
    return (row // 8) * 16 + col, row % 8


def _codes(held) -> list[int]:
    """held → 256 个整数（lane 0 的 8 个、lane 1 的 8 个……）；不是 0 到 255 的整数时报错。"""
    if hasattr(held, "detach"):
        held = held.detach().float().cpu().reshape(-1).tolist()
    elif isinstance(held, (str, bytes)) or not isinstance(held, Iterable):
        raise TypeError("held 要是每个 lane 写出来的 8 个数：一个 32 × 8 的 Tensor（lane 0 的 8 个在最前面）")
    values = list(held)
    if values and not isinstance(values[0], numbers.Real):
        values = [value for row in values for value in row]
    if len(values) != LANES * PER_LANE:
        raise ValueError(f"held 要有 {LANES} 个 lane × {PER_LANE} 个数 = {LANES * PER_LANE} 个数，现在是 {len(values)} 个")
    found = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or value != value \
                or float(value) != int(value) or not 0 <= value < SIZE * SIZE:
            raise ValueError(f"lane {index // PER_LANE} 的第 {index % PER_LANE} 个数是 {value!r}：A 是单位矩阵、B 的第 r 行"
                             f"第 c 列是 16r + c 时，D 里只有 0 到 255 的整数。看看 A、B 是不是这样给的，kernel 是不是"
                             f"把每个 lane 的 8 个数原样写到 lane·8 到 lane·8 + 7")
        found.append(int(value))
    return found


def _print_grid(title: str, grid: pd.DataFrame) -> None:
    rows = [["", *(str(col) for col in grid.columns)]]
    rows += [[f"行 {row}", *(str(value) for value in grid.loc[row])] for row in grid.index]
    print(title)
    print(_aligned(rows, right=set(range(1, SIZE + 1)), indent="  "))


def _plot_fragments(result: Fragments):
    """D 的 16 × 16 个格子，颜色分 lane 0–15、16–31，越深 VGPR 的编号越大；格子里写 lane 和第几个 VGPR。图上的字用英文：
    不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt
    import numpy as np

    lanes, vgprs = result.lane.to_numpy(), result.vgpr.to_numpy()
    shade = (lanes // 16) * PER_LANE + vgprs  # 0–7：lane 0–15，8–15：lane 16–31
    colors = [plt.get_cmap("Blues")(0.25 + 0.6 * v / 7) for v in range(PER_LANE)]
    colors += [plt.get_cmap("Oranges")(0.25 + 0.6 * v / 7) for v in range(PER_LANE)]
    _, axes = plt.subplots(figsize=(7.2, 6.4), layout="constrained")
    axes.imshow(shade, cmap=plt.matplotlib.colors.ListedColormap(colors), vmin=-0.5, vmax=2 * PER_LANE - 0.5)
    for row in range(SIZE):
        for col in range(SIZE):
            axes.text(col, row, f"{lanes[row, col]}\nv{vgprs[row, col]}", ha="center", va="center", fontsize=6)
    axes.set_xticks(range(SIZE))
    axes.set_yticks(range(SIZE))
    axes.set_xticks(np.arange(-0.5, SIZE), minor=True)
    axes.set_yticks(np.arange(-0.5, SIZE), minor=True)
    axes.grid(which="minor", color="#ffffff", linewidth=0.6)
    axes.tick_params(which="minor", length=0)
    axes.set_xlabel("column of D")
    axes.set_ylabel("row of D")
    axes.set_title("D = A·B + C (16x16, FP32): lane / VGPR holding each element (blue: lanes 0-15, orange: 16-31)",
                   fontsize=8, loc="left")
    return axes


def fragments(held, *, plot: bool = True) -> Fragments:
    """一条 16 × 16 × 16 的 WMMA 算完，每个 lane 手里的 8 个数是 D 的哪几个（3-8 GEMM 二，模块说明）。

    held：每个 lane 把手里的 8 个 FP32 原样写出来，lane l 的第 e 个放在第 l·8 + e 个位置，一共 256 个数（例如 32 × 8 的
    Tensor）。要先让 D 的每个数自己说出位置：A 是单位矩阵，B 的第 r 行第 c 列是 16r + c，C 是 0，这时 D = B，看到几就知道
    是 D 的第几行第几列。打印两张 16 × 16 的表（D 的每个数在哪个 lane、第几个 VGPR），和 ISA 7.12.2 节的表核对；
    plot=True 时画图。
    """
    if not isinstance(plot, bool):
        raise TypeError("plot 只能写 True 或 False")
    codes = _codes(held)
    where: dict[int, list[tuple[int, int]]] = {}
    for index, code in enumerate(codes):
        where.setdefault(code, []).append(divmod(index, PER_LANE))
    twice = {code: places for code, places in where.items() if len(places) > 1}
    if twice:
        code, places = next(iter(twice.items()))
        holders = "、".join(f"lane {lane} 的第 {vgpr} 个" for lane, vgpr in places)
        missing = SIZE * SIZE - len(where)
        raise ValueError(f"D[{code // SIZE}][{code % SIZE}] 出现了 {len(places)} 次（{holders}），另有 {missing} 个数一次也"
                         f"没出现：A 或 B 有的数放错了 lane，或者放了两遍")
    lane = pd.DataFrame(0, index=range(SIZE), columns=range(SIZE))
    vgpr = pd.DataFrame(0, index=range(SIZE), columns=range(SIZE))
    for code, [(holder, register)] in where.items():
        lane.loc[code // SIZE, code % SIZE] = holder
        vgpr.loc[code // SIZE, code % SIZE] = register
    differ = [(row, col) for row in range(SIZE) for col in range(SIZE)
              if (lane.loc[row, col], vgpr.loc[row, col]) != isa_place(row, col)]
    result = Fragments(lane, vgpr, not differ)
    _print_grid("D（16 × 16）的每个数在哪个 lane：", lane)
    _print_grid("在这个 lane 的第几个 VGPR（每个 lane 拿 8 个 FP32，第 0 个到第 7 个）：", vgpr)
    if differ:
        row, col = differ[0]
        isa_lane, isa_vgpr = isa_place(row, col)
        print(f"和 ISA 7.12.2 节的表不一样：{len(differ)} 个数的位置不同，例如 D[{row}][{col}] 在 lane "
              f"{lane.loc[row, col]} 的第 {vgpr.loc[row, col]} 个，表上是 lane {isa_lane} 的第 {isa_vgpr} 个。"
              f"看看 A 的第 i 行、B 的第 i 列是不是放在 lane i 和 lane i + 16")
    else:
        print("和 ISA 7.12.2 节的表一样：D[行][列] 在 lane (行 ÷ 8)·16 + 列 的第 行 % 8 个 VGPR。lane 0–15 拿着上 8 行，"
              "lane 16–31 拿着下 8 行；一个 lane 拿的是同一列上的 8 个数")
    if plot:
        _plot_fragments(result)
    return result


# ---------------------------------------------------------------- 低精度换来了什么

#: hg.formats() 认的格式：名字 → (torch 的类型, 符号·指数·尾数)。按打印的顺序。
FORMATS = {
    "FP32": ("float32", "1·8·23"),
    "FP16": ("float16", "1·5·10"),
    "BF16": ("bfloat16", "1·8·7"),
    "FP8": ("float8_e4m3fn", "1·4·3"),
    "BF8": ("float8_e5m2", "1·5·2"),
    "INT8": ("int8", "8 位整数"),
}


@dataclass(frozen=True, eq=False)
class Formats:
    """hg.formats() 的结果。table 一种格式一行：bits（符号·指数·尾数）、max（最大的数）、error（相对误差）、
    median_ms、tflops（INT8 是每秒万亿次整数运算）、speedup（FP32 的耗时 ÷ 这一行的）、reason（不支持时的报错）。"""

    M: int
    N: int
    K: int
    table: pd.DataFrame

    def __repr__(self) -> str:
        done = int(self.table["median_ms"].notna().sum())
        return f"Formats（{done}/{len(self.table)} 种格式乘出来了；A 是 {self.M} × {self.K}，B 是 {self.K} × {self.N}）"


def _dtype(name: str) -> torch.dtype:
    found = getattr(torch, FORMATS[name][0], None)
    if not isinstance(found, torch.dtype):
        raise RuntimeError(f"这版 PyTorch 没有 torch.{FORMATS[name][0]}")
    return found


def _largest(dtype: torch.dtype) -> float:
    return float(torch.iinfo(dtype).max if dtype == torch.int8 else torch.finfo(dtype).max)


def _scaled(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x 按自己绝对值最大的数缩放进 dtype 的范围：返回（缩放后存成 dtype 的 x，缩放系数）。x ≈ 返回的 × 系数。"""
    largest = _largest(dtype)
    scale = (x.abs().max() / largest).clamp_min(torch.finfo(torch.float32).tiny).float()
    scaled = (x / scale).clamp(-largest, largest)
    return (scaled.round() if dtype == torch.int8 else scaled).to(dtype), scale


def _prepare(name: str, a: torch.Tensor, b: torch.Tensor):
    """一种格式的准备（转换、缩放都在计时之外）：返回（无参函数：乘一次、返回结果；把结果换回真实数值的函数）。"""
    dtype = _dtype(name)
    if name in ("FP32", "FP16", "BF16"):
        x, y = a.to(dtype), b.to(dtype)
        return (lambda: torch.mm(x, y)), (lambda out: out)
    x, scale_x = _scaled(a, dtype)
    y, scale_y = _scaled(b, dtype)
    if name == "INT8":
        return (lambda: torch._int_mm(x, y)), (lambda out: out.double() * float(scale_x) * float(scale_y))
    y = y.t().contiguous().t()  # torch._scaled_mm 要 B 按列存
    return (lambda: torch._scaled_mm(x, y, scale_a=scale_x, scale_b=scale_y, out_dtype=torch.bfloat16)), (lambda out: out)


def _check_matrices(a, b) -> None:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a、b 要是 torch.Tensor：A 是 M × K，B 是 K × N 的 FP32 矩阵")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError(f"a、b 要是 FP32（torch.float32），hg.formats 自己换成别的格式；现在是 {a.dtype}、{b.dtype}")
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0] or a.numel() == 0 or b.numel() == 0:
        raise ValueError(f"A 要是 M × K、B 要是 K × N 的矩阵，现在是 {tuple(a.shape)} 和 {tuple(b.shape)}")
    if a.device != b.device:
        raise ValueError(f"a、b 要在同一个设备上，现在一个在 {a.device}，一个在 {b.device}")


def _print_formats(result: Formats) -> None:
    table = result.table
    rows = [["格式", "符号·指数·尾数", "最大的数", "相对误差", "中位数 ms", "算力 TFLOPS", "比 FP32 快"]]
    for name, row in table.iterrows():
        largest = f"{row['max']:.4g}"
        if isinstance(row["reason"], str):
            rows.append([name, row["bits"], largest, "—", "—", "—", "不支持"])
            continue
        unit = " TOPS" if name == "INT8" else ""
        speedup = f"{row['speedup']:.2f}×" if not math.isnan(row["speedup"]) else "—"
        rows.append([name, row["bits"], largest, f"{row['error']:.2g}", f"{row['median_ms']:.4g}",
                     _plain(row["tflops"]) + unit, speedup])
    print(f"同一对矩阵（A 是 {result.M} × {result.K}，B 是 {result.K} × {result.N}）换成几种格式各乘一遍：")
    print(_aligned(rows, right={2, 3, 4, 5, 6}, indent="  "))
    print("  相对误差 = ‖C − C₆₄‖ ÷ ‖C₆₄‖，C₆₄ 按 FP64 乘；算力 = 2·M·N·K ÷ 中位数（INT8 记 TOPS：每秒万亿次整数运算）")
    print("  FP8 是 E4M3、BF8 是 E5M2（ISA 7.5 节）：乘之前按绝对值最大的数缩放进范围，用 torch._scaled_mm，结果存成 BF16；"
          "INT8 缩放到 127 再取整，用 torch._int_mm")
    for name, reason in table["reason"].items():
        if isinstance(reason, str):
            print(f"  {name}：PyTorch 在这里乘不了（{reason}）")


def _plot_formats(result: Formats):
    """算出来的格式画成点：横轴相对误差（对数），纵轴算力。图上的字用英文：不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt

    table = result.table[result.table["median_ms"].notna()]
    _, axes = plt.subplots(figsize=(6.4, 4), layout="constrained")
    axes.set_xscale("log")
    axes.plot(table["error"], table["tflops"], marker="o", linestyle="none", color="#2f6f83")
    for name, row in table.iterrows():
        axes.annotate(str(name), (row["error"], row["tflops"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axes.set_ylim(0, table["tflops"].max() * 1.15)
    axes.set_xlabel("relative error vs FP64 (log scale)")
    axes.set_ylabel("measured TFLOPS (INT8: TOPS)")
    axes.set_title(f"torch matmul, M = {result.M}, N = {result.N}, K = {result.K}", fontsize=9, loc="left")
    axes.grid(alpha=0.2)
    return axes


def formats(a: torch.Tensor, b: torch.Tensor, *, kinds: Iterable[str] | None = None, warmup: int | None = None,
            repeat: int | None = None, plot: bool = True) -> Formats:
    """同一对 FP32 矩阵换成几种格式各乘一遍：误差和速度（3-8 GEMM 二，模块说明）。

    a 是 M × K、b 是 K × N 的 FP32 矩阵。kinds 默认是 FORMATS 里的全部（FP32、FP16、BF16、FP8、BF8、INT8）。每种格式先在
    计时之外转换（FP8、BF8、INT8 先缩放），乘一次、和 FP64 的参考答案比，再按 hg.bench 的协议计时（warmup、repeat 不写时用
    config.toml 的 [experiment]）。PyTorch 在这张卡上乘不了的格式记下报错的第一行，不计时。a、b 在 GPU 上时要 ROCm 的
    GPU；在 CPU 上也能跑（计墙钟时间）。打印一张表，plot=True 时画「算力—误差」图，返回 Formats。
    """
    _check_matrices(a, b)
    names = list(FORMATS) if kinds is None else list(kinds)
    unknown = [name for name in names if name not in FORMATS]
    if unknown or not names:
        raise ValueError(f"kinds 只能从 {'、'.join(FORMATS)} 里挑，至少一种；现在有 {'、'.join(map(str, unknown)) or '空的'}")
    if not isinstance(plot, bool):
        raise TypeError("plot 只能写 True 或 False")
    device = "cuda" if a.device.type == "cuda" else "cpu"
    if device == "cuda":
        _require_gpu("hg.formats()")
    M, K, N = a.shape[0], a.shape[1], b.shape[1]
    exact = a.double() @ b.double()
    norm = float(exact.norm()) or 1.0
    rows = {}
    for name in names:
        row = {"bits": FORMATS[name][1], "max": math.nan, "error": math.nan, "median_ms": math.nan,
               "tflops": math.nan, "speedup": math.nan, "reason": None}
        try:
            row["max"] = _largest(_dtype(name))
            run, value = _prepare(name, a, b)
            out = run()
            row["error"] = float((value(out).double() - exact).norm()) / norm
        except Exception as failure:  # PyTorch 在这张卡上不支持这种格式：记下原因，接着试下一种
            row["reason"] = _first_line(failure)
            rows[name] = row
            continue
        timing = _time(run, name, warmup, repeat, device, "hg.formats()")
        row["median_ms"] = timing.median_ms
        row["tflops"] = 2 * M * N * K / timing.median_ms / 1e9
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    if "FP32" in table.index and not math.isnan(table.loc["FP32", "median_ms"]):
        table["speedup"] = table.loc["FP32", "median_ms"] / table["median_ms"]
    result = Formats(M, N, K, table)
    _print_formats(result)
    if plot and table["median_ms"].notna().any():
        _plot_formats(result)
    return result


# ---------------------------------------------------------------- rocBLAS 还是 hipBLASLt

#: hg.blas() 的库名 → torch.backends.cuda.preferred_blas_library 的写法（ROCm 上 cublas 指 rocBLAS，cublaslt 指 hipBLASLt）。
_BLAS = {"rocblas": "cublas", "hipblaslt": "cublaslt", "default": "default"}
#: preferred_blas_library() 返回值的名字 → 在 ROCm 上是哪个库。
_BLAS_NAMES = {"Cublas": "rocBLAS", "Cublaslt": "hipBLASLt", "Ck": "CK", "Default": "PyTorch 自己挑"}
#: 进程里加载的库文件名开头。
_BLAS_FILES = {"rocBLAS": "librocblas", "hipBLASLt": "libhipblaslt"}


def _loaded(prefix: str, maps: str | None = None) -> str | None:
    """这个进程加载的、文件名以 prefix 开头的共享库（/proc/self/maps 里的路径）；没有是 None。"""
    if maps is None:
        try:
            with open("/proc/self/maps", encoding="utf-8", errors="replace") as file:
                maps = file.read()
        except OSError:
            return None
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        path = fields[5].strip() if len(fields) == 6 else ""
        if os.path.basename(path).startswith((prefix + ".so", prefix + "-")):
            return path
    return None


def _rocblas_version(path: str) -> str | None:
    """rocBLAS 自己报的版本（rocblas_get_version_string）；调用不了是 None。"""
    try:
        library = ctypes.CDLL(path)
        size = ctypes.c_size_t(0)
        library.rocblas_get_version_string_size.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
        if library.rocblas_get_version_string_size(ctypes.byref(size)) != 0 or not 0 < size.value < 4096:
            return None
        text = ctypes.create_string_buffer(size.value)
        library.rocblas_get_version_string.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        if library.rocblas_get_version_string(text, size) != 0:
            return None
        return text.value.decode(errors="replace").strip() or None
    except (OSError, AttributeError):
        return None


def _hipblaslt_version(path: str) -> str | None:
    """hipBLASLt 自己报的版本：hipblasLtGetVersion 给 主版本·100000 + 次版本·100 + 补丁号（hipBLASLt 的源码）。
    要先建一个 handle（用一下 GPU），查完就释放；调用不了是 None。"""
    try:
        library = ctypes.CDLL(path)
        handle, number = ctypes.c_void_p(), ctypes.c_int(0)
        library.hipblasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        library.hipblasLtGetVersion.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        library.hipblasLtDestroy.argtypes = [ctypes.c_void_p]
        if library.hipblasLtCreate(ctypes.byref(handle)) != 0 or not handle.value:
            return None
        try:
            if library.hipblasLtGetVersion(handle, ctypes.byref(number)) != 0:
                return None
        finally:
            library.hipblasLtDestroy(handle)
        return f"{number.value // 100000}.{number.value // 100 % 1000}.{number.value % 100}"
    except (OSError, AttributeError):
        return None


def _library_text(name: str) -> str:
    """「hipBLASLt 1.0.0（/opt/rocm/lib/libhipblaslt.so.1.0.70000）」：库名、它自己报的版本和加载的文件。"""
    path = _loaded(_BLAS_FILES[name]) if name in _BLAS_FILES else None
    if path is None:
        return f"{name}（这个进程里没找到它的库文件）"
    version = _rocblas_version(path) if name == "rocBLAS" else _hipblaslt_version(path)
    return f"{name}{' ' + version if version else ''}（{path}）"


def _backend_name(backend) -> str:
    return _BLAS_NAMES.get(getattr(backend, "name", str(backend).rsplit(".", 1)[-1]), str(backend))


@contextmanager
def blas(library: str):
    """with hg.blas(library): 里的 torch.mm 用哪个矩阵库（3-8 GEMM 二，模块说明）。

    library："rocblas"、"hipblaslt"，或者 "default"（让 PyTorch 自己挑）。用的是 torch.backends.cuda.preferred_blas_library：
    ROCm 上它的 cublas 指 rocBLAS、cublaslt 指 hipBLASLt；PyTorch 认为这张卡用不了 hipBLASLt 时会退回 rocBLAS，打印的是
    实际用的那一个。进去时打印用的是哪个库、哪一版（库自己报的版本和加载的文件），出来时换回原来的设置。
    """
    if library not in _BLAS:
        raise ValueError(f"library 只能是 {'、'.join(_BLAS)}，现在是 {library!r}")
    _require_gpu("hg.blas()")
    preference = torch.backends.cuda.preferred_blas_library
    before = preference()
    try:
        now = _backend_name(preference(_BLAS[library]))
        wanted = {"rocblas": "rocBLAS", "hipblaslt": "hipBLASLt"}.get(library)
        fallback = f"（要的是 {wanted}，PyTorch 在这张卡上退回了 {now}）" if wanted and wanted != now else ""
        print(f"torch.mm 用 {_library_text(now) if now in _BLAS_FILES else now}{fallback}")
        yield now
    finally:
        preference(before)

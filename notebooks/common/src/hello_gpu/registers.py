"""占用率与寄存器压力（3-4）：一条 SIMD 住得下几个 wave；寄存器用多了、放不下了各会怎样；派几个 wave 才够。

    hg.occupancy(kernel)          读 kernel 编成的汇编：每个 wave 用几个 VGPR、每组要多少 LDS、有没有 scratch，算一条 SIMD
                                  最多住几个 wave（占用率）、卡在哪样资源。HIP 版还能把源码里的 constexpr int 常数和
                                  launch bounds 各换几个值（C=[1, 16]、bounds=[None, 256]），只编汇编，列成一张表。
    hg.variant(kernel, C=16)      HIP 版：同一个 %%hip kernel 换掉常数或 launch bounds，再编一份能调用的。
    hg.residency(launches, ...)   每条 SIMD 平均派 1、2、4、8、16 个 wave，各校验、计时一次：派几个才够。

占用率（occupancy）在这里是理论值：一条 SIMD 上最多能同时住几个 wave（AMD GPUOpen 的 Occupancy explained 叫它 theoretical
occupancy）。一个 wave 先要分到资源才住得进 SIMD，RDNA 上看三样（RDNA4 指令集手册，下文简称 ISA）：
- VGPR：一条 SIMD 的 VGPR 分给住在上面的 wave，每个 wave 按块分。wave32 每块 16 个；每条 SIMD 有 1536 个 VGPR 的芯片
  每块 24 个（wave64 各减半，ISA 3.3.2.1 节）。每条 SIMD 有几个按 ROCm 的 GPU 规格表（VGPR_FILE_KIB）：表里的 VGPR File
  没写按哪一级算，这里按一个 WGP（4 条 SIMD）算：768 KiB 就是每条 SIMD 192 KiB，和 AMD 在 Hot Chips 2025 的 RDNA 4 报告
  第 5 页一致，也和 GPUOpen 那篇文章写的 RX 7900 XTX 每条 SIMD 1536 个 VGPR 一致；wave32 下一个 VGPR 是 32 个 lane ×
  4 字节 = 128 字节，192 KiB 是 1536 个。
- LDS：一组线程（work-group）要的 LDS 一起分，一组的 wave 都住在同一个 WGP 上（ISA 2.3 节）。WGP 模式下一个 WGP 的 128 KB
  合着用，4 条 SIMD 都能住；CU 模式下每个 CU 用一半，只住它的 2 条 SIMD（ISA 1.2.2.1、2.3 节）。RDNA4 按 1 KB 一块分
  （ISA 3.3.5 节）。hipcc 和 Triton 编出的 kernel 默认是 WGP 模式（汇编元数据 workgroup_processor_mode: 1）。
- wave 槽：每条 SIMD 最多 16 个。hipcc 和 Triton 用的编译器（LLVM 的 AMDGPU 后端）按这个数算；GPUOpen 那篇文章写的是
  RDNA 2、RDNA 3 每条 SIMD 16 个。
SGPR 不算：RDNA 给每个 wave 固定分 106 个（ISA 3.3.1.1 节），总是够。一个 WGP 最多住 32 组，只有一个 wave 的组不算（ISA 2.3
节）：两个 wave 以上的组住满 32 组，一个 WGP 就有 64 个 wave，每条 SIMD 16 个，卡不住，这里不列。

编译器在汇编里写了它算的占用率（; Occupancy: N），按 kernel 允许的最大一组线程数算：HIP 是 launch bounds 的第一个数，没写
是 1024；Triton 是 num_warps × wave 大小（汇编元数据 max_flat_workgroup_size）。hg.occupancy 自己把三样各算一遍，LDS 那一样
按真正启动的每组线程数和这一组全部的 LDS 算（启动时给的动态 LDS 编译器看不到：Triton 的 LDS、reduce_f32 写法每组 block 个
float，lds= 加上去的也算）。占用率取编译器的数和 LDS 那一项里小的那个：编译器的数里 VGPR、wave 槽两项和每组线程数无关，
LDS 那项按最大的一组算，只会偏大。不认识的架构（不在 VGPR_FILE_KIB 里）不列 VGPR、wave 槽两项，用编译器的数。

放不下时：一个 wave 最多 256 个 VGPR（ISA 3.3.2.1 节），编译器给的往往更少。HIP 版不写 launch bounds 时，一组最多 1024 个
线程、32 个 wave，4 条 SIMD 每条都要住得下 8 个，每个 wave 最多 1536 ÷ 8 = 192 个；launch bounds 的第二个数是每条 SIMD
至少要住几个 wave，编译器按它再压（HIP 文档 hip_cpp_language_extensions 的 __launch_bounds__ 一节）。放不下的值存进
scratch：每个 lane 私有的一块显存（ISA 3.3.6 节），汇编里多出 scratch_store、scratch_load，元数据的
private_segment_fixed_size 是每个 lane 用了几个字节。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import itertools
import math
import numbers
import re

import pandas as pd
import torch

from .assembly import Isa, _from_hip, _from_triton, _metadata_entry, _number
from .hip import HIPKernel, compile_kernel
from .lab import (_GUARD_BITS, _TOLERANCES, Timing, _aligned, _cached_peak, _counts_or_config, _device, _difference,
                  _first_line, _rate, _require_gpu, _time)
from .measurement import _counts

#: ROCm 的 GPU 规格表（https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html ，2026-11-25 核对）里 RDNA 各架构的
#: VGPR File (KiB)：表里没写按哪一级算；768 KiB 是 RX 9070 XT 一个 WGP 4 条 SIMD 合起来的（每条 192 KB，HC2025 第 5 页）。
VGPR_FILE_KIB = {"gfx1100": 768, "gfx1101": 768, "gfx1102": 512, "gfx1103": 512, "gfx1150": 512, "gfx1151": 768,
                 "gfx1152": 512, "gfx1200": 768, "gfx1201": 768}
#: 一个 WGP 4 条 SIMD（ISA 1.1 节表 2：CU 是半个 WGP，有 2 条 SIMD32）。
SIMDS_PER_WGP = 4
#: 一个 WGP 的 LDS（ISA 1.2.2.1 节；GPU 规格表里 RDNA 各架构的 LDS 都是 128 KiB）。CU 模式下一个 CU 用一半。
LDS_PER_WGP = 128 * 1024
#: 一组最多要多少 LDS（ISA 2.3 节）。
LDS_PER_GROUP = 64 * 1024
#: RDNA4（gfx12）的 LDS 按 1 KB 一块分（ISA 3.3.5 节）；别的架构不知道块多大，按字节算（同编译器）。
_LDS_BLOCK = {"gfx12": 1024}
#: 每条 SIMD 的 wave 槽（编译器的算法；GPUOpen 写 RDNA 2、RDNA 3 是 16）。
WAVE_SLOTS = 16
#: 启动时每个线程给多少字节动态 LDS 的写法（hip.py：reduce_f32 每组 block 个 float）。
_DYNAMIC_LDS = {"reduce_f32": 4}

_OCCUPANCY = re.compile(r"\s*;\s*Occupancy:\s*(\d+)\s*$")
_FUNCTION = re.compile(r"\s*\.type\s+([^,\s]+),\s*@function")
#: 换 launch bounds 的参数名；hg.occupancy、hg.variant 别的关键字参数是源码里的 constexpr int 常数。
_BOUNDS = "bounds"


# ---------------------------------------------------------------- 读汇编

def _compiler_waves(text: str, symbol: str) -> int | None:
    """编译器在这个 kernel 后面写的「; Occupancy: N」；找不到是 None。"""
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith(f"{symbol}:")), None)
    if start is None:
        return None
    for line in lines[start + 1:]:
        match = _OCCUPANCY.match(line)
        if match:
            return int(match.group(1))
        other = _FUNCTION.match(line)
        if other and other.group(1) != symbol:
            return None
    return None


def _check_kind(kernel) -> str:
    """kernel 是哪一种：hip（%%hip 编好的）或 triton（启动时返回的、编好的）；都不是时抛错。"""
    if isinstance(kernel, HIPKernel):
        return "hip"
    asm = getattr(kernel, "asm", None)
    if isinstance(asm, dict) or hasattr(asm, "keys"):
        if "amdgcn" not in asm:
            raise ValueError(f"这个 kernel 不是为 AMD GPU 编的：它的 asm 里只有 {'、'.join(asm.keys())}，没有 amdgcn")
        return "triton"
    if hasattr(kernel, "run") and hasattr(kernel, "fn"):
        raise TypeError("Triton 版要传编好的 kernel：启动 kernel 时的返回值，例如 compiled = add_kernel[grid](...)，"
                        "再 hg.occupancy(compiled)")
    raise TypeError("hg.occupancy 认两种 kernel：%%hip 编好的 kernel，和 Triton 启动 kernel 时返回的、编好的 kernel")


# ---------------------------------------------------------------- 换常数、换 launch bounds

def _positive(value) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value > 0


def _check_bounds(value) -> tuple[int, ...] | None:
    """launch bounds 的写法：None（不写）、每组最多几个线程、或者（每组最多几个线程, 每条 SIMD 至少住几个 wave）。"""
    if value is None:
        return None
    parts = tuple(value) if isinstance(value, (tuple, list)) else (value,)
    if not 1 <= len(parts) <= 2 or not all(_positive(part) for part in parts) or parts[0] > 1024:
        raise ValueError(f"bounds 写成 None（不写 launch bounds）、256（一组最多 256 个线程，不超过 1024）或者 (256, 12)"
                         f"（再要求每条 SIMD 至少住 12 个 wave）；现在是 {value!r}")
    return tuple(int(part) for part in parts)


def _bounds_text(bounds: tuple[int, ...] | None) -> str:
    return "不写 launch bounds" if bounds is None else f"__launch_bounds__({', '.join(map(str, bounds))})"


def _knob_text(name: str, value) -> str:
    return _bounds_text(value) if name == _BOUNDS else f"{name}={value}"


def _set_constant(source: str, name: str, value) -> str:
    """把源码里 constexpr int name = …; 那一行的值换成 value。"""
    if not isinstance(value, numbers.Integral) or isinstance(value, bool):
        raise ValueError(f"{name} 要是整数，现在是 {value!r}")
    pattern = re.compile(rf"(\bconstexpr\s+int\s+{re.escape(name)}\s*=\s*)([^;]+)(;)")
    count = len(pattern.findall(source))
    if count != 1:
        where = "没有" if count == 0 else f"有 {count} 行"
        raise ValueError(f"源码里{where} constexpr int {name} = …; 这一行：{name}= 只能换源码里这样写的一个常数")
    return pattern.sub(lambda match: f"{match.group(1)}{int(value)}{match.group(3)}", source, count=1)


def _set_bounds(source: str, entry: str, bounds: tuple[int, ...] | None) -> str:
    """给 kernel entry 换上（或者去掉）launch bounds：写在 __global__ void 和 kernel 名字中间。"""
    pattern = re.compile(rf"(__global__\s+void\s+)(?:__launch_bounds__\s*\([^)]*\)\s*)?({re.escape(entry)}\s*\()")
    if len(pattern.findall(source)) != 1:
        raise ValueError(f"源码里找不到 __global__ void {entry}(…) 这一行：launch bounds 要写在 void 和 kernel 名字中间，"
                         f"例如 __global__ void __launch_bounds__(256) {entry}(…)")
    text = "" if bounds is None else _bounds_text(bounds) + " "
    return pattern.sub(lambda match: match.group(1) + text + match.group(2), source, count=1)


def _apply(kernel: HIPKernel, chosen: Mapping) -> str:
    """kernel 的源码换掉 chosen 里的常数和 launch bounds（每个都是单个值，bounds 已经检查过）。"""
    source = kernel.source
    for name, value in chosen.items():
        if name == _BOUNDS:
            source = _set_bounds(source, kernel.build_config.get("entry", "kernel"), value)
        else:
            source = _set_constant(source, name, value)
    return source


def _values(name: str, value) -> list:
    """一个参数写的一组值：bounds 只认列表（(256, 12) 是一个值），别的认列表和元组。"""
    if isinstance(value, list) or (name != _BOUNDS and isinstance(value, tuple)):
        if not value:
            raise ValueError(f"{name} 至少写一个值")
        return list(value)
    return [value]


# ---------------------------------------------------------------- 算占用率

def _kib(amount: float) -> str:
    """字节数的写法：不到 1 KB 写字节，整 KB 写 KB，别的写一位小数。"""
    if amount < 1024:
        return f"{amount:g} 字节"
    value = amount / 1024
    return f"{value:g} KB" if float(value).is_integer() else f"{value:.1f} KB"


def _count(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


@dataclass(frozen=True, eq=False)
class Occupancy:
    """一个 kernel（或者换了常数的一份）的资源和占用率，hg.occupancy() 算出来的。

    block：每组几个线程；wgp：是不是 WGP 模式。vgpr：每个 lane 用了几个 VGPR（汇编元数据的 vgpr_count）；vgpr_alloc：按块
    分到几个（不认识的架构是 None）。lds：一组的 LDS 字节（编译时定的、启动时给的、lds= 加上的合起来）；lds_groups：一个 WGP
    （CU 模式下一个 CU）放得下几组（不占 LDS 是 None）。scratch：每个 lane 的 scratch 字节；spilled：溢出了几个 VGPR（元数据
    vgpr_spill_count）；scratch_ops：汇编里 scratch_ 开头的指令几条。limits：VGPR、LDS、wave 槽各让一条 SIMD 住几个 wave
    （不占 LDS、不认识的架构是 None）；waves：占用率，一条 SIMD 最多住几个 wave（LDS 卡住、一组 wave 少时可能不是整数：
    平均每条 SIMD）；compiler：编译器在汇编里算的；max_block：kernel 允许的最大一组线程数；limiter：卡在哪样资源。
    inflight：每个 lane 同时在路上的读（字节，同 hg.isa）；isa 是 hg.isa 的结果，汇编全文在 isa.assembly。
    """

    name: str
    arch: str
    wave: int
    block: int
    wgp: bool
    vgpr: int
    vgpr_alloc: int | None
    lds: int
    lds_groups: int | None
    scratch: int
    spilled: int
    scratch_ops: int
    limits: dict
    waves: float
    compiler: int | None
    max_block: int | None
    limiter: str
    inflight: int
    isa: Isa

    @property
    def vgpr_needed(self) -> int:
        """要的 VGPR：寄存器里的，加上存进 scratch 的（每 4 字节算一个）。没用 scratch 时等于 vgpr。"""
        return self.vgpr + math.ceil(self.scratch / 4)

    @property
    def simd_inflight(self) -> float:
        """住满时一条 SIMD 同时在路上的读（字节）：占用率 × wave 大小 × 每个 lane 在路上的读。"""
        return self.waves * self.wave * self.inflight

    def metrics(self) -> dict[str, float]:
        """交成绩用的测量项：vgpr、vgpr_needed（两个一样就是没用 scratch），waves（占用率；一个 wave 都住不下时不写）。"""
        result = {"vgpr": float(self.vgpr), "vgpr_needed": float(self.vgpr_needed)}
        if self.waves > 0:
            result["waves"] = float(self.waves)
        return result

    def __repr__(self) -> str:
        return f"Occupancy({self.name}：VGPR {self.vgpr} 个，一条 SIMD 最多住 {_count(self.waves)} 个 wave)"


@dataclass(frozen=True, eq=False)
class Occupancies(Mapping):
    """hg.occupancy() 一次算了好几份时的结果：名字 → Occupancy，按表里的顺序；table 是同一张表的 DataFrame。"""

    rows: dict[str, Occupancy]
    table: pd.DataFrame

    def __getitem__(self, name: str) -> Occupancy:
        return self.rows[name]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        return f"Occupancies({len(self.rows)} 份：{'、'.join(self.rows)})"


def _vgpr_file(arch: str, wave: int) -> tuple[int, int] | None:
    """这个架构一条 SIMD 有几个 VGPR、按几个一块分（按这个 wave 大小数）；不认识的架构是 None。"""
    kib = VGPR_FILE_KIB.get(arch)
    if kib is None or wave not in (32, 64):
        return None
    per_simd = kib * 1024 // SIMDS_PER_WGP
    granule = (24 if per_simd // 128 == 1536 else 16) * 32 // wave
    return per_simd // (4 * wave), granule


def _lds_share(lds: int, block: int, wave: int, wgp: bool, arch: str) -> tuple[int, float] | tuple[None, None]:
    """LDS 让一个 WGP（CU 模式下一个 CU）住几组，平均每条 SIMD 住几个 wave；不占 LDS 是 (None, None)。"""
    if lds <= 0:
        return None, None
    unit = next((size for prefix, size in _LDS_BLOCK.items() if arch.startswith(prefix)), 1)
    groups = (LDS_PER_WGP if wgp else LDS_PER_WGP // 2) // (-(-lds // unit) * unit)
    value = groups * -(-block // wave) / (SIMDS_PER_WGP if wgp else SIMDS_PER_WGP // 2)
    return groups, int(value) if float(value).is_integer() else value


def _occupancy(name: str, isa: Isa, block: int, lds: int) -> Occupancy:
    """按汇编和这次启动的每组线程数、每组 LDS 算一份。"""
    entry = _metadata_entry(isa.assembly, isa.symbol) or {}
    vgpr, wave = isa.info.get("vgpr"), isa.info.get("wave") or 32
    if vgpr is None:
        raise ValueError(f"{name}：汇编里没写它用了几个 VGPR（元数据 vgpr_count），算不了占用率")
    max_block = _number(entry.get("max_flat_workgroup_size", ""))
    if max_block is not None and block > max_block:
        raise ValueError(f"{name}：kernel 每组最多 {max_block} 个线程（launch bounds），按每组 {block} 个启动会出错，"
                         "HIP 启动时会检查（HIP 文档 __launch_bounds__ 一节）")
    if lds > LDS_PER_GROUP:
        raise ValueError(f"{name}：一组要 {_kib(lds)} LDS，一组最多 64 KB（ISA 2.3 节），启动不了")
    wgp = entry.get("workgroup_processor_mode", "1").strip() != "0"
    spec = _vgpr_file(isa.arch, wave)
    alloc = None if spec is None else -(-max(vgpr, 1) // spec[1]) * spec[1]
    groups, lds_waves = _lds_share(lds, block, wave, wgp, isa.arch)
    limits = {"VGPR": None if spec is None else spec[0] // alloc, "LDS": lds_waves,
              "wave 槽": None if spec is None else WAVE_SLOTS}
    compiler = _compiler_waves(isa.assembly, isa.symbol)
    candidates = [value for value in (compiler, lds_waves) if value is not None] \
        or [value for value in limits.values() if value is not None]
    if not candidates:
        raise ValueError(f"{name}：汇编里没有编译器算的占用率（; Occupancy），{isa.arch} 又不在 VGPR_FILE_KIB 里，算不了")
    waves = min(candidates)
    limiter = "、".join(key for key, value in limits.items() if value is not None and value == waves) or "编译器算的"
    return Occupancy(name, isa.arch, wave, block, wgp, vgpr, alloc, lds, groups, isa.info.get("scratch") or 0,
                     isa.info.get("vgpr_spill") or 0, int(isa.table["op"].str.startswith("scratch_").sum()), limits,
                     waves, compiler, max_block, limiter, isa.inflight, isa)


def _compiler_note(result: Occupancy) -> str:
    """编译器的数和这里一样时说一声；不一样时说为什么。"""
    if result.compiler is None:
        return "汇编里没有编译器算的占用率"
    if result.compiler == result.waves:
        return f"编译器在汇编里算的也是 {result.compiler}"
    if result.limiter == "LDS" or (result.limits["LDS"] is not None and result.waves == result.limits["LDS"]):
        static = result.isa.info.get("lds") or 0
        why = (f"它按一组 {result.max_block} 个线程算" if result.max_block and result.max_block > result.block
               else "启动时给的 LDS 它看不到" if result.lds > static else "LDS 按块分它没算")
        return f"编译器在汇编里算的是 {result.compiler}：{why}，这里按真正启动的算"
    return f"编译器在汇编里算的是 {result.compiler}，这里用编译器的"


def _scratch_text(result: Occupancy) -> str:
    if not result.scratch:
        return "没有，要的值都放得下"
    spilled = f"（元数据写着溢出了 {result.spilled} 个 VGPR）" if result.spilled else ""
    return (f"每个 lane {result.scratch} 字节{spilled}，汇编里有 {result.scratch_ops} 条 scratch_ 指令："
            "放不下的值存进显存，用的时候再读回来")


def _print_one(result: Occupancy, title: str) -> None:
    per_group = -(-result.block // result.wave)
    print(f"{title} · {result.arch} · wave{result.wave} · 每组 {result.block} 个线程（{per_group} 个 wave）")
    spec = _vgpr_file(result.arch, result.wave)
    if spec is None:
        rows = [["VGPR", f"每个 lane 用 {result.vgpr} 个（{result.arch} 不在 VGPR_FILE_KIB 里：这一项和 wave 槽看编译器的）"]]
    else:
        rows = [["VGPR", f"每个 lane 用 {result.vgpr} 个，按 {spec[1]} 个一块分到 {result.vgpr_alloc} 个；"
                         f"一条 SIMD {spec[0]} 个 → 放得下 {result.limits['VGPR']} 个 wave"]]
    if result.limits["LDS"] is None:
        rows.append(["LDS", "每组 0 字节 → 不占"])
    else:
        where = "一个 WGP 128 KB" if result.wgp else "一个 CU 64 KB"
        simds = SIMDS_PER_WGP if result.wgp else SIMDS_PER_WGP // 2
        rows.append(["LDS", f"每组 {_kib(result.lds)}；{where}，放得下 {result.lds_groups} 组、每组 {per_group} 个 wave，"
                            f"分给 {simds} 条 SIMD → 平均每条 {_count(result.limits['LDS'])} 个"])
    if spec is not None:
        rows.append(["wave 槽", f"一条 SIMD {WAVE_SLOTS} 个"])
    rows += [["占用率", f"一条 SIMD 最多住 {_count(result.waves)} 个 wave（{_count(result.waves)}/{WAVE_SLOTS}），"
                       f"卡在 {result.limiter}；{_compiler_note(result)}"],
             ["scratch", _scratch_text(result)],
             ["在路上的读", f"每个 lane {result.inflight} 字节（hg.isa 数的）；住满 {_count(result.waves)} 个 wave 时，"
                           f"一条 SIMD 同时 {_kib(result.simd_inflight)}"]]
    print(_aligned(rows, right=set(), indent="  "))


def _print_table(results: dict[str, Occupancy], title: str) -> pd.DataFrame:
    """好几份列成一张表，返回同样内容的 DataFrame。"""
    groups = len({result.block for result in results.values()}) > 1
    head = [""] + ["每组 wave"] * groups + ["VGPR", "scratch", "LDS", "住几个 wave", "卡在", "编译器", "在路上 · 每个 lane",
                                            "在路上 · 一条 SIMD"]
    rows, data = [head], {}
    for name, result in results.items():
        per_group = -(-result.block // result.wave)
        rows.append([name] + [str(per_group)] * groups + [
            str(result.vgpr) if result.vgpr_alloc is None else f"{result.vgpr} → {result.vgpr_alloc}",
            f"{result.scratch} 字节 · {result.scratch_ops} 条" if result.scratch else "0",
            _kib(result.lds) if result.lds else "0", _count(result.waves), result.limiter,
            "—" if result.compiler is None else str(result.compiler), _kib(result.inflight),
            _kib(result.simd_inflight)])
        data[name] = {"waves_per_group": per_group, "vgpr": result.vgpr, "vgpr_alloc": result.vgpr_alloc,
                      "scratch": result.scratch, "scratch_ops": result.scratch_ops, "lds": result.lds,
                      "waves": result.waves, "limiter": result.limiter, "compiler": result.compiler,
                      "inflight": result.inflight, "simd_inflight": result.simd_inflight}
    first = next(iter(results.values()))
    shape = "" if groups else f" · 每组 {first.block} 个线程（{-(-first.block // first.wave)} 个 wave）"
    print(f"{title} · {first.arch} · wave{first.wave}{shape}：一条 SIMD 最多住几个 wave（占用率）")
    print(_aligned(rows, right=set(range(1, len(head))) - {len(head) - 4}, indent="  "))
    unseen = any(result.lds > (result.isa.info.get("lds") or 0) for result in results.values())
    print("  VGPR：每个 lane 用了几个 → 按块分到几个；scratch：每个 lane 存进显存的字节、汇编里 scratch_ 指令几条；"
          "编译器：它在汇编里算的占用率" + ("（启动时给的 LDS、lds= 加的，它都看不到）" if unseen else ""))
    return pd.DataFrame.from_dict(data, orient="index")


def _kernel_name(kernel) -> str:
    name = getattr(kernel, "__name__", None) or getattr(kernel, "name", None) \
        or getattr(getattr(kernel, "metadata", None), "name", None)
    return name if isinstance(name, str) and name else "kernel"


def occupancy(kernels, *, block: int | None = None, lds=0, **knobs) -> Occupancy | Occupancies:
    """kernel 的资源和占用率：一条 SIMD 最多住几个 wave，卡在 VGPR、LDS、wave 槽哪一样（3-4，模块说明）。

    kernels：%%hip 编好的 kernel；Triton 启动 kernel 时返回的、编好的 kernel；或者 {名字: 这样的 kernel}，列成一张表。
    block：HIP 版每组几个线程，同启动时的 block=（不写是 256，%%hip kernel 的默认值）；Triton 版一个 program 就是一组，
    num_warps 个 wave，不用写。lds：每组再加多少字节 LDS，像启动时给的动态 LDS；写一组值时每个值算一份。
    HIP 版还能换源码再编：constexpr int 常数写成同名参数（C=16，或者 C=[1, 16, 32] 一组值）；bounds 换 launch bounds
    （None 去掉，256，或者 (256, 12)；一组值写成列表，例如 [None, 256, (256, 12)]）。写了一组值的参数，每种组合各编一份
    汇编（只编 GPU 那一半，源码没变就复用）。
    只有一份时打印三样资源各让一条 SIMD 住几个 wave、占用率、scratch、在路上的读，返回 Occupancy；好几份时打印一张表，
    返回 Occupancies（名字 → Occupancy）。
    """
    if block is not None and not _positive(block):
        raise ValueError(f"block 要是正整数（每组几个线程），现在是 {block!r}")
    extras = _values("lds", lds)
    if not all(isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 0 for value in extras):
        raise ValueError(f"lds 要是不小于 0 的整数（字节），现在是 {lds!r}")
    if isinstance(kernels, Mapping):
        if not kernels:
            raise ValueError("kernels 至少要有一个")
        if knobs:
            raise ValueError(f"{'、'.join(knobs)} 只能配一个 %%hip kernel：换常数、launch bounds 时 kernels 只写一个")
        named = {str(name): kernel for name, kernel in kernels.items()}
    else:
        named = {None: kernels}
    kinds = {name: _check_kind(kernel) for name, kernel in named.items()}
    if knobs and kinds[None] != "hip":
        raise TypeError(f"{'、'.join(knobs)}：Triton 版换配置直接改启动参数（BLOCK、num_warps、num_stages），"
                        "再把编好的几个 kernel 写成 {名字: kernel} 传进来")
    if block is not None and "triton" in kinds.values():
        raise ValueError("Triton 版一个 program 就是一组，每组线程数是 num_warps × wave 大小，不用写 block")
    choices = [[(name, _check_bounds(value) if name == _BOUNDS else value) for value in _values(name, values)]
               for name, values in knobs.items()]
    titles = {_kernel_name(kernel) for kernel in named.values()}
    title = titles.pop() if len(titles) == 1 else "这几个 kernel"
    results: dict[str, Occupancy] = {}
    for name, kernel in named.items():
        for combination in itertools.product(*choices):
            chosen = dict(combination)
            if kinds[name] == "hip":
                isa = _from_hip(kernel, _apply(kernel, chosen)) if chosen else _from_hip(kernel)
                threads = block or 256
                given = (isa.info.get("lds") or 0) + _DYNAMIC_LDS.get(kernel.preset, 0) * threads
            else:
                isa, metadata = _from_triton(kernel), kernel.metadata
                warps, size = getattr(metadata, "num_warps", None), getattr(metadata, "warp_size", None)
                threads = int(warps) * int(size or isa.info.get("wave") or 32) if warps else 0
                given = (isa.info.get("lds") or 0) + int(getattr(metadata, "shared", 0) or 0)
                if not threads:
                    raise ValueError("这个 Triton kernel 的 metadata 里没有 num_warps，不知道一组几个线程")
            for extra in extras:
                parts = [_knob_text(key, value) for key, value in chosen.items()]
                parts += [f"LDS 加 {_kib(extra)}"] if len(extras) > 1 or extra else []
                row = "，".join(([name] if name is not None else []) + parts) or title
                if row in results:
                    raise ValueError(f"{row} 写了两遍")
                results[row] = _occupancy(row, isa, threads, given + extra)
    if len(results) == 1:
        result = next(iter(results.values()))
        _print_one(result, title if result.name == title else f"{title}（{result.name}）")
        return result
    return Occupancies(results, _print_table(results, title))


def variant(kernel: HIPKernel, **knobs) -> HIPKernel:
    """HIP 版：同一个 %%hip kernel 换掉源码里的 constexpr int 常数（C=16）或 launch bounds（bounds=256、bounds=(256, 12)、
    bounds=None 去掉），再编一份能调用的 kernel（同 %%hip：编进 PyTorch 扩展，源码没变就复用上次的）。调用方法同原来的。"""
    if not isinstance(kernel, HIPKernel):
        raise TypeError("hg.variant 只认 %%hip 编好的 kernel；Triton 版换配置直接改启动参数（BLOCK、num_warps、num_stages）")
    if not knobs:
        raise ValueError("要写换哪个：例如 hg.variant(add_batch, C=16) 或者 hg.variant(add_batch, bounds=256)")
    chosen = {}
    for name, value in knobs.items():
        if isinstance(value, list) or (name != _BOUNDS and isinstance(value, tuple)):
            raise ValueError(f"{name} 只写一个值：hg.variant 编一份；想比好几个值，用 hg.occupancy 列成表")
        chosen[name] = _check_bounds(value) if name == _BOUNDS else value
    source = _apply(kernel, chosen)
    suffix = "_".join(name + ("_".join(map(str, value)) if isinstance(value, tuple) else str(value))
                      for name, value in chosen.items())
    result = compile_kernel(re.sub(r"[^0-9A-Za-z_]", "_", f"{kernel.__name__}_{suffix}"), source, preset=kernel.preset,
                            entry=kernel.build_config.get("entry", "kernel"), grid_limit=kernel.grid_limit)
    action = "缓存已复用" if result.cache_hit else "编译完成"
    label = "，".join(_knob_text(name, value) for name, value in chosen.items())
    print(f"{kernel.__name__} 换成 {label} · {action} · {result.compile_seconds:.2f} s")
    return result


# ---------------------------------------------------------------- 派几个 wave 才够

#: hg.residency() 默认让每条 SIMD 平均派这些个 wave。
RESIDENCY_WAVES = (1, 2, 4, 8, 16)
#: 带宽（或速度）到这个 kernel 最快那一档的几成，算派够了。
ENOUGH = 0.9


@dataclass(frozen=True, eq=False)
class Residency:
    """hg.residency() 的结果。table 每行是每条 SIMD 派几个 wave，每个 kernel 两列：<名字>_ms（中位数）、<名字>_gbps
    （给了 bytes_moved 才有）；没算对、没计时的是 nan。timings[(名字, 几个)] 是计了时的，problems[(名字, 几个)] 是没计时的
    和原因；enough[名字] 是带宽（没给 bytes_moved 时是速度）到这个 kernel 最快那一档九成的、最少的 wave 数。"""

    table: pd.DataFrame
    timings: dict[tuple[str, int], Timing]
    problems: dict[tuple[str, int], str]
    waves: tuple[int, ...]
    enough: dict[str, int]
    peak_gbps: float | None

    def __repr__(self) -> str:
        found = "，".join(f"{name} 派到 {count} 个" for name, count in self.enough.items())
        return f"Residency({len(self.waves)} 档：{found or '一个都没算对'})"


def _filled_problem(run: Callable[[], object], out: torch.Tensor, expect: torch.Tensor, rtol: float,
                    atol: float) -> str | None:
    """out 每一位都先填成 1，再运行，和 expect 比：对的返回 None，不对返回原因（同 hg.sweep）。"""
    bits = out.view(_GUARD_BITS[out.element_size()]) if out.element_size() in _GUARD_BITS else None
    if bits is not None:
        bits.fill_(-1)
    run()
    if bits is not None:
        missing = int((bits == -1).sum())
        if missing:
            return f"算错了：有 {missing}/{out.numel()} 个元素没写到（还是事先填的值）"
    problem, _ = _difference(out, [expect], rtol, atol)
    return None if problem is None else f"算错了：{problem}"


def _print_residency(result: Residency, names: list[str], gbps: bool) -> None:
    head = ["每条 SIMD 派几个 wave"]
    for name in names:
        head += [f"{name} · ms"] + ([f"{name} · GB/s"] if gbps else [])
    rows = [head]
    for count in result.waves:
        row = [str(count)]
        for name in names:
            failed = (name, count) in result.problems
            row.append("✗" if failed else f"{result.table.loc[count, f'{name}_ms']:.4g}")
            if gbps:
                row.append("" if failed else f"{result.table.loc[count, f'{name}_gbps']:.1f}")
        rows.append(row)
    print("每组一个 wave，组数 = SIMD 数 × 第一列：平均每条 SIMD 派到这么多个 wave")
    print(_aligned(rows, right=set(range(len(head))), indent="  "))
    for (name, count), reason in result.problems.items():
        print(f"  ✗ {name}，每条 SIMD {count} 个：{reason}；没计时")
    what = "带宽" if gbps else "速度"
    for name in names:
        if name in result.enough:
            print(f"{name}：每条 SIMD 派到 {result.enough[name]} 个 wave，{what}就到了它最快那一档的九成")
    if gbps and result.peak_gbps:
        print(f"（这张卡实测的峰值带宽是 {result.peak_gbps:.1f} GB/s）")


def _plot_residency(result: Residency, names: list[str], gbps: bool):
    """每个 kernel 一条线：横轴是每条 SIMD 派几个 wave（按 2 倍取刻度），纵轴是带宽（没给 bytes_moved 时是中位数）。
    有这张卡的实测峰值带宽时画一条虚线。图上的字用英文：不少 Jupyter 环境没有中文字体。返回 Axes。"""
    import matplotlib.pyplot as plt

    column = "gbps" if gbps else "ms"
    _, axes = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for name in names:
        points = [(count, float(result.table.loc[count, f"{name}_{column}"])) for count in result.waves
                  if (name, count) not in result.problems]
        if points:
            axes.plot([x for x, _ in points], [y for _, y in points], marker="o", label=name)
    if gbps and result.peak_gbps:
        axes.axhline(result.peak_gbps, linestyle="--", linewidth=1, color="#94a3b8")
        axes.annotate("measured peak", (result.waves[0], result.peak_gbps), xytext=(0, 2), textcoords="offset points",
                      va="bottom", fontsize=7, color="#64748b")
    axes.set_xscale("log", base=2)
    axes.set_xticks(list(result.waves), [str(count) for count in result.waves])
    axes.set_xlabel("waves per SIMD")
    axes.set_ylabel("effective bandwidth (GB/s)" if gbps else "median time (ms)")
    axes.grid(alpha=0.2)
    axes.legend(fontsize=8)
    return axes


def residency(launches: Mapping[str, Callable[[int], object]], *, out: torch.Tensor, expect: torch.Tensor,
              waves: Iterable[int] = RESIDENCY_WAVES, bytes_moved: float | None = None, warmup: int | None = None,
              repeat: int | None = None, plot: bool = True) -> Residency:
    """每条 SIMD 平均派几个 wave 才够（3-4）：每个 kernel、每一档各先校验、再计时。

    launches：{名字: launch}，launch(k) 让平均每条 SIMD 派 k 个 wave，结果写进 out。每组只有一个 wave 时，组数 = SIMD 数 × k
    （HIP：block=32、grid_limit=k * simds；Triton：num_warps=1、programs=k * simds）。kernel 要循环着算完全部元素（2-6 的
    add_loop 那样），组少了也算得对。waves 是 k 取的值（默认 1、2、4、8、16）。
    每一档先把 out 每一位都填成 1，运行一次，和 expect 比（误差同 hg.check）：有元素没写到、算错了或者出错，这一档不计时，
    接着量后面的。算对了的按 hg.bench 的协议计时（warmup、repeat 不写时用 config.toml 的 [experiment]）。打印每一档的中位数，
    给了 bytes_moved（一次调用按算法搬的字节数）再加有效带宽；最后写每个 kernel 派到几个 wave，带宽（没给 bytes_moved 时是
    速度）就到了它最快那一档的九成。plot=True 时画折线图（图上的字是英文）。
    """
    if not isinstance(launches, Mapping) or not launches:
        raise TypeError("launches 要是 {名字: launch}，launch(k) 让每条 SIMD 派 k 个 wave，至少写一个")
    for name, launch in launches.items():
        if not isinstance(name, str) or not name:
            raise ValueError("每个 kernel 都要有名字（非空字符串）")
        if not callable(launch):
            raise TypeError(f"{name}：要是函数，launch(k) 让每条 SIMD 派 k 个 wave")
    if not isinstance(out, torch.Tensor) or not isinstance(expect, torch.Tensor):
        raise TypeError("out 是 kernel 写的输出，expect 是参考答案，都要是 Tensor")
    if out.shape != expect.shape or out.dtype != expect.dtype or expect.numel() == 0:
        raise ValueError("out 和 expect 要一样的形状和类型，并且有元素")
    counts = tuple(waves)
    if not counts or not all(_positive(count) for count in counts) or len(set(counts)) != len(counts):
        raise ValueError(f"waves 要是一组不重复的正整数，例如 (1, 2, 4, 8, 16)，现在是 {waves!r}")
    if bytes_moved is not None and not (isinstance(bytes_moved, numbers.Real) and not isinstance(bytes_moved, bool)
                                        and math.isfinite(bytes_moved) and bytes_moved > 0):
        raise ValueError("bytes_moved 要是有限的正数")
    if not isinstance(plot, bool):
        raise TypeError("plot 只能写 True 或 False")
    warmup, repeat = _counts_or_config(warmup, repeat)
    _counts(warmup, repeat)
    _require_gpu("hg.residency()")
    rtol, atol = _TOLERANCES.get(expect.dtype, (0.0, 0.0))
    peak = _cached_peak(_device()) if bytes_moved is not None else None
    timings, problems, columns = {}, {}, {}
    for name, launch in launches.items():
        medians = []
        for count in counts:
            def run(launch=launch, count=count):
                return launch(count)

            try:
                problem = _filled_problem(run, out, expect, rtol, atol)
            except Exception as error:  # 这一档出错，只是这一档不计时，接着量后面的
                problem = f"运行出错：{_first_line(error)}"
            if problem is None:
                try:
                    timings[(name, count)] = _time(run, f"{name}，{count} 个", warmup, repeat, "cuda", "hg.residency()")
                except Exception as error:
                    problem = f"计时的时候出错：{_first_line(error)}"
            if problem is not None:
                problems[(name, count)] = problem
            medians.append(timings[(name, count)].median_ms if (name, count) in timings else math.nan)
        columns[f"{name}_ms"] = medians
        if bytes_moved is not None:
            columns[f"{name}_gbps"] = [math.nan if math.isnan(median) else _rate(bytes_moved, median, 1e6)
                                       for median in medians]
    table = pd.DataFrame(columns, index=pd.Index(counts, name="waves"))
    enough = {}
    for name in launches:
        speeds = {count: float(table.loc[count, f"{name}_gbps"]) if bytes_moved is not None
                  else 1 / float(table.loc[count, f"{name}_ms"])
                  for count in counts if (name, count) not in problems}
        if speeds:
            best = max(speeds.values())
            enough[name] = min(count for count, speed in speeds.items() if speed >= ENOUGH * best)
    result = Residency(table, timings, problems, counts, enough, float(peak["gbps"]) if peak is not None else None)
    _print_residency(result, list(launches), bytes_moved is not None)
    if plot:
        _plot_residency(result, list(launches), bytes_moved is not None)
    return result

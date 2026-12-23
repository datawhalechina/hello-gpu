"""硬件计数器与指令追踪（3-3）：用 rocprofv3 看 %%hip 编好的 kernel 在真卡上做了什么。

    hg.check_profiler()              查这一关的工具：rocprofv3 在哪、哪一版；它在这张卡上列出了哪些硬件计数器；指令追踪
                                     支不支持这个架构、解码库在哪；GPU 的功耗模式。没有 rocprofv3 时打印完就抛 RuntimeError。
    hg.counters(kernels, n=...)      让 rocprofv3 运行 kernel 并读硬件计数器，和按启动配置、汇编、算法算出来的数对照。
    hg.thread_trace(kernels, n=...)  让 rocprofv3 追踪一次启动里一部分 wave 的每一条指令，按指令、类别、源码行汇总每个 wave
                                     花的周期。

kernel 怎么跑：rocprofv3 要在程序启动时把自己的库装进去，所以每次都另起一个进程。新进程用同一个 Python，照 kernel 的源码
和编译设置再调一次 hg.compile_kernel（构建目录里有现成的就不重编），每个 kernel 连着启动几次。数据是 n 个 [0, 1) 的随机数，
在 CPU 上生成再拷进显存：进程里不跑 PyTorch 自己的 kernel，rocprofv3 只看得到这一关的 kernel。只认 binary_f32 写法
（kernel(a, b, out, n)，%%hip 不写 --preset 时就是它）；每组 block 个线程，组数同 kernel 自己的调用（grid_limit 封顶）。

硬件计数器（rocprofv3 --pmc）：GPU 里各个模块的事件计数，一次启动从头加到尾。默认读 DEFAULT_COUNTERS，一组另跑一遍进程，
读不出来的那组拆开一个一个再读。每个 kernel 先启动 1 次热身，再启动 3 次，取 3 次读数的中位数。读计数器时 rocprofv3 让 kernel
一个接一个地跑（AMD 文档 what-is-rocprofiler-sdk 的对照表），测出来的时间不能当成绩。RDNA3、RDNA4 在 auto 功耗模式下关掉了
一部分模块的计数器时钟，读出来是 0（PERF_LEVEL_DOC）；只要 kernel 跑了就不可能是 0 的计数器读到 0，表里标「没测到」。
计数器的名字和意思按 ROCm 10.0 的定义（ROCm/rocm-systems 仓库 release/therock-10.0 分支的
projects/rocprofiler-sdk/source/share/rocprofiler-sdk/config.yaml）。

指令追踪（rocprofv3 --att，AMD 叫 thread trace）：一个 kernel 另跑一遍进程，启动 2 次，追踪第 2 次（rocprofv3 按每个 kernel
自己的启动次数从 1 数起）。只追踪 SE 0 里一个 WGP 上的一条 SIMD（--att-shader-engine-mask 0x1、--att-simd-select；WGP 用
rocprofv3 的默认）。解码出的 stats_*.csv 每条指令一行：Hitcount 是追踪到的 wave 一共执行了几次，Latency 是这条指令从开始到
做完（含发不出去、卡住的 Stall），Idle 是上一条做完到这一条开始之间空着的时间，单位都是周期（STATS_DOC）。这里把
Latency + Idle 记作这一条花的周期，一个 wave 的全部加起来近似它从开始到结束；都除以追踪到的 wave 数（入口那条指令的
Hitcount），是每个 wave 的平均。访存的周期（ThreadTrace.metrics 的 mem_cycles）：标量访存、向量访存、LDS、等访存四类指令，
加上 s_endpgm：RDNA4 指令集手册 16.5 节写着它先隐含一条 s_wait_idle，等这个 wave 的读写全部做完再结束。
行号：Source 列要编译时带行号信息才有，%%hip 编的不带；按指令的顺序和 hg.isa 的汇编（它带行号，3-2）对齐，对上的记上行号。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import difflib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from uuid import uuid4

import pandas as pd
import torch

from . import profiling
from .assembly import KINDS, _kind
from .hip import HIPKernel
from .lab import _MARKS, EnvItem, _aligned, _device, _first_line, _guide, _require_gpu
from .paths import artifact_root

_DOCS = "https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/"
#: AMD 的 rocprofv3 文档：RDNA3、RDNA4 在 auto 功耗模式下关掉一部分模块的计数器时钟，profile_standard（STABLE_STD）下都开。
PERF_LEVEL_DOC = _DOCS + "using-rocprofv3.html#gpu-performance-level"
#: 指令追踪支持哪些架构。
ATT_DOC = _DOCS + "using-thread-trace.html#supported-devices"
#: stats_*.csv 每一列的意思。
STATS_DOC = _DOCS + "using-thread-trace.html#stats-csv"

#: 指令追踪支持的架构（ATT_DOC 的 Supported devices，2026-11 核对）：full 是指令追踪加计数器流（Instinct），
#: trace 是只追踪指令（Radeon 和 Ryzen AI 的 RDNA 系列）。
ATT_SUPPORT = {
    "gfx950": "full", "gfx942": "full", "gfx90a": "full",
    "gfx1030": "trace", "gfx1100": "trace", "gfx1101": "trace", "gfx1102": "trace",
    "gfx1150": "trace", "gfx1151": "trace", "gfx1152": "trace", "gfx1153": "trace",
    "gfx1200": "trace", "gfx1201": "trace",
}

#: hg.counters() 默认读的计数器：一组一遍进程，同一组在同一遍里读。
DEFAULT_COUNTERS = (("SQ_WAVES_sum", "SQ_INSTS_VALU"), ("TCP_REQ",), ("FETCH_SIZE",))
#: 打印时附在表下面的说明。
COUNTER_NOTES = {
    "SQ_WAVES": "发出的 wave 数",
    "SQ_WAVES_sum": "发出的 wave 数",
    "SQ_INSTS_VALU": "执行的向量运算指令（v_ 开头）",
    "SQ_INSTS_SALU": "执行的标量运算指令",
    "SQ_INSTS_SMEM": "执行的标量读（s_load 等）",
    "SQ_INSTS_LDS": "执行的 LDS 指令",
    "TCP_REQ": "L0 向量缓存收到的缓存行访问",
    "TCP_REQ_MISS": "其中 L0 没命中的",
    "FETCH_SIZE": "从显存读进来的 KB（1 KB = 1024 字节）",
    "FetchSize": "从显存读进来的 KB（1 KB = 1024 字节）",
    "GL2C_HIT_sum": "L2 命中的次数",
    "GL2C_MISS_sum": "L2 没命中的次数",
    "GRBM_GUI_ACTIVE": "GPU 忙着的周期",
    "GRBM_COUNT": "经过的周期",
}
#: 只要 kernel 跑了、读了显存，就不可能是 0 的计数器：读到 0 是没测到。
_MUST_COUNT = frozenset({"SQ_WAVES", "SQ_WAVES_sum", "SQ_INSTS_VALU", "TCP_REQ", "FETCH_SIZE", "FetchSize",
                         "GRBM_GUI_ACTIVE", "GRBM_COUNT"})
#: 读数和汇编里某一类指令的条数对照（hg.isa 的类别，3-2）。
_STATIC = {"SQ_INSTS_VALU": "向量运算", "SQ_INSTS_SMEM": "标量访存", "SQ_INSTS_LDS": "LDS"}
#: 按 wave 平均有意义的计数器（指令条数、请求次数）：名字的开头。
_PER_WAVE = ("SQ_INSTS_", "TCP_REQ")
_WAVE_COUNTERS = ("SQ_WAVES", "SQ_WAVES_sum")
_FETCH = ("FETCH_SIZE", "FetchSize")
#: 读计数器：先热身 1 次，再读这么多次。
_COUNTER_RUNS = 3
#: 指令追踪：启动 2 次，追踪第 2 次。
_TRACE_LAUNCHES = 2
#: 指令追踪的缓冲区（字节）；AMD 文档写的范围是 1 MB 到 2 GB。
_TRACE_BUFFER = 256 << 20
#: 一遍 rocprofv3 最多等这么久（秒）。
_TIMEOUT = 600
#: 访存的几类指令（hg.isa 的类别）：发读写、等它们回来。另外 s_endpgm 也算访存：它先隐含一条 s_wait_idle，等这个 wave 的
#: 读写都做完再结束（RDNA4 指令集手册 16.5 节），最后那几条写的时间记在它头上。
MEMORY_KINDS = ("标量访存", "向量访存", "LDS", "等访存")
#: 功耗模式在 sysfs 里的位置（测试里换成假的目录）。
_DRM = Path("/sys/class/drm")
#: 指令追踪的解码库。
_DECODER = "librocprof-trace-decoder.so"
#: hg.check_profiler() 读出的计数器列表：gfx 架构 → 名字。hg.counters() 照样读不在列表里的名字，读不出来时用它说明原因。
_AVAILABLE: dict[str, tuple[str, ...]] = {}
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
#: stats_*.csv 的 Source 列里，单元源码的行（%%hip 的 #line 把单元记作这个文件）。
_SOURCE_LINE = re.compile(r"notebook_kernel\.hip:(\d+)$")


# ---------------------------------------------------------------- 小工具

def _int(text) -> int | None:
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError, OverflowError):
        return None


def _float(text) -> float | None:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _plain(value) -> str:
    """表里的数：没有就写 –，整数不带小数点，别的保留 4 位有效数字。"""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.4g}"


def _cycles_text(value: float) -> str:
    """周期数：100 以上取整，小的留一位小数（整数不带小数点）。"""
    if abs(value) >= 100:
        return f"{value:.0f}"
    rounded = round(value, 1)
    return str(int(rounded)) if float(rounded).is_integer() else f"{rounded:.1f}"


def _clip(text: str, width: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1] + "…"


def _entry(kernel: HIPKernel) -> str:
    return kernel.build_config.get("entry", "kernel")


def _stamp() -> str:
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"


# ---------------------------------------------------------------- 检查工具

@dataclass(frozen=True, eq=False)
class ProfilerCheck:
    """hg.check_profiler() 的结果。counters 是 rocprofv3 在这张卡上列出的硬件计数器（读不出来时是空的）；
    att 是 AMD 支持表里这个架构的支持（full、trace，没有是 None）；decoder 是找到解码库的目录；perf_level 是功耗模式。"""

    rocprofv3: str | None
    version: str | None
    rocm: str | None
    gfx: str | None
    counters: tuple[str, ...]
    att: str | None
    decoder: tuple[str, ...]
    perf_level: str | None
    items: tuple[EnvItem, ...]

    @property
    def ok(self) -> bool:
        return not any(item.status == "fail" for item in self.items)

    def __repr__(self) -> str:
        count = {status: sum(item.status == status for item in self.items) for status in _MARKS}
        return f"ProfilerCheck(✓ {count['ok']}，✗ {count['fail']}，⚠ {count['warn']}，– {count['skip']})"


def _version(caps: dict) -> tuple[str | None, str | None, str | None]:
    """rocprofv3 --version 里的 ROCprofiler-SDK 版本和 ROCm 版本；运行出错时第三项是原因。"""
    try:
        completed = subprocess.run([caps["rocprofv3"], "--version"], capture_output=True, text=True, timeout=120,
                                   env=profiling._profiler_environment(caps))
    except (OSError, subprocess.SubprocessError) as error:
        return None, None, _first_line(error)
    fields = dict(re.findall(r"^\s*(\w+):\s*(\S+)\s*$", completed.stdout + "\n" + completed.stderr, re.M))
    if completed.returncode != 0 and "version" not in fields:
        tail = (completed.stderr or completed.stdout).strip().splitlines()
        return None, None, _clip(tail[-1]) if tail else f"退出码 {completed.returncode}"
    return fields.get("version"), fields.get("rocm_version"), None


def _avail_tool(caps: dict) -> list[str] | None:
    """运行 rocprofv3-avail 的命令开头：和 rocprofv3 放在一起的那个，找不到再找 PATH；它是 Python 脚本时用这个 Python 运行。"""
    tool = Path(caps["rocprofv3"]).with_name("rocprofv3-avail")
    if not tool.is_file():
        found = shutil.which("rocprofv3-avail")
        if not found:
            return None
        tool = Path(found)
    try:
        head = tool.read_bytes()[:200]
    except OSError:
        return None
    if head.startswith(b"#!") and b"python" in head.split(b"\n", 1)[0]:
        return [sys.executable, str(tool)]
    return [str(tool)]


def _avail_library(tool: str) -> str | None:
    """rocprofv3-avail 默认载入 <根目录>/lib/rocprofiler-sdk/librocprofv3-list-avail.so。pip 装的 ROCm（rocm_sdk_core）
    那里只有带版本号的 .so.1，这时把它的位置交给 rocprofv3-avail（环境变量 ROCPROF_LIST_AVAIL_TOOL_LIBRARY）。"""
    directory = Path(tool).resolve().parent.parent / "lib" / "rocprofiler-sdk"
    if (directory / "librocprofv3-list-avail.so").exists():
        return None
    versioned = sorted(directory.glob("librocprofv3-list-avail.so.*"))
    return str(versioned[0]) if versioned else None


def _parse_avail(text: str) -> dict[str, list[str]]:
    """rocprofv3-avail list --pmc 的输出：每块 GPU 的名字（gfx 架构）→ 计数器的名字。块的开头是「GPU : 序号」、
    「Name : 名字」，接着一行「pmc :」（ROCm 7 写作 PMC），后面是排成几列的名字，没有的写 No pmc counters supported。"""
    blocks: dict[str, list[str]] = {}
    name, collecting = None, False
    for line in text.splitlines():
        stripped = line.strip()
        head = re.fullmatch(r"(GPU|Name|pmc|PMC)\s*:\s*(.*)", stripped)
        if head:
            key, value = head.group(1), head.group(2).strip()
            if key == "GPU":
                name, collecting = None, False
            elif key == "Name":
                name, collecting = value, False
                blocks.setdefault(name, [])
            else:
                collecting = name is not None
            continue
        if collecting and stripped and not stripped.startswith("No "):
            blocks[name].extend(token for token in stripped.split() if _NAME.fullmatch(token))
    return blocks


def _list_counters(caps: dict, gfx: str) -> tuple[tuple[str, ...], str | None]:
    """rocprofv3 在这张卡上列出的硬件计数器；读不出来时第二项是原因。"""
    command = _avail_tool(caps)
    if command is None:
        return (), "没找到 rocprofv3-avail（它和 rocprofv3 装在一起）"
    env = profiling._profiler_environment(caps)
    library = _avail_library(command[-1])
    if library and "ROCPROF_LIST_AVAIL_TOOL_LIBRARY" not in env:
        env["ROCPROF_LIST_AVAIL_TOOL_LIBRARY"] = library
    try:
        completed = subprocess.run([*command, "list", "--pmc"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError) as error:
        return (), f"运行 rocprofv3-avail 出错：{_first_line(error)}"
    blocks = _parse_avail(completed.stdout)
    names = blocks.get(gfx)
    if names is None and len(blocks) == 1:
        names = next(iter(blocks.values()))
    if not names:
        tail = (completed.stderr or completed.stdout).strip().splitlines()
        return (), "rocprofv3-avail 的输出里没有这张卡的计数器" + (f"：{_clip(tail[-1])}" if tail else "")
    return tuple(dict.fromkeys(names)), None


def _decoder_dirs(caps: dict) -> list[str]:
    """放着指令追踪解码库的目录：rocprofv3 自己的库目录、PyTorch 找到的 ROCm、ROCM_PATH、HIP_PATH、/opt/rocm。
    有不带版本号的 librocprof-trace-decoder.so 的目录排在前面。"""
    from torch.utils.cpp_extension import ROCM_HOME

    candidates = list(caps.get("library_dirs") or [])
    for root in (ROCM_HOME, os.environ.get("ROCM_PATH"), os.environ.get("HIP_PATH"), "/opt/rocm"):
        if root:
            candidates += [str(Path(root) / "lib"), str(Path(root) / "lib64")]
    found = [directory for directory in dict.fromkeys(candidates)
             if Path(directory).is_dir() and any(Path(directory).glob(_DECODER + "*"))]
    return sorted(found, key=lambda directory: not (Path(directory) / _DECODER).exists())


def _performance_levels() -> list[tuple[str, str, str | None]]:
    """sysfs 里每块 AMD 显卡（vendor 0x1002）的（cardN、PCI 地址、功耗模式）；读不到功耗模式的是 None。"""
    found = []
    for card in sorted(_DRM.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        try:
            vendor = (device / "vendor").read_text().strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue
        try:
            level = (device / "power_dpm_force_performance_level").read_text().strip() or None
        except OSError:
            level = None
        found.append((card.name, Path(os.path.realpath(device)).name, level))
    return found


def _pci_prefix() -> str | None:
    """当前 GPU 的 PCI 地址开头（域:总线:设备），PyTorch 不给就是 None。"""
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
    except Exception:
        return None
    parts = [getattr(props, key, None) for key in ("pci_domain_id", "pci_bus_id", "pci_device_id")]
    if any(not isinstance(part, int) for part in parts):
        return None
    return f"{parts[0]:04x}:{parts[1]:02x}:{parts[2]:02x}"


def _perf_level() -> tuple[str | None, str]:
    """（这块 GPU 的功耗模式, 说明）。认不出是哪一块、几块又不一样时，第一项是 None，说明里列出每一块。"""
    cards = _performance_levels()
    if not cards:
        return None, "读不到（/sys/class/drm 下没有 AMD 显卡的功耗模式，容器里常见）"
    prefix = _pci_prefix()
    mine = [card for card in cards if prefix and card[1].startswith(prefix)]
    if len(mine) == 1 or len(cards) == 1:
        card, pci, level = (mine or cards)[0]
        return level, f"{level or '读不到'}（{card}，PCI {pci}）"
    levels = {level for _, _, level in cards}
    listed = "；".join(f"{card}：{level or '读不到'}" for card, _, level in cards)
    return (levels.pop() if len(levels) == 1 else None), f"认不出是哪一块，几块 AMD 显卡分别是 {listed}"


def _rdna34(gfx: str | None) -> bool:
    return bool(gfx) and re.fullmatch(r"gfx1[12][0-9a-f]{2}", gfx) is not None


def _check_items(caps: dict, gfx: str | None) -> tuple[ProfilerCheck, bool]:
    items = []
    local = _guide("local")
    if not caps.get("enabled", True) or not caps.get("available"):
        items.append(EnvItem(
            "rocprofv3", "fail", "没找到 rocprofv3" if caps.get("enabled", True) else "config.toml 里关掉了 [profiling]",
            "rocprofv3 跟 ROCm 一起装：在 ROCm 的 bin 目录里，pip 装的 ROCm 在 rocm-sdk-core 里。让 PATH 或环境变量 "
            "ROCM_PATH 找得到它，再重启内核；也可以在 notebooks/config.toml 的 [profiling] 里写 rocprofv3 = \"它的路径\"。",
            local))
        for name in ("硬件计数器", "指令追踪", "功耗模式"):
            items.append(EnvItem(name, "skip", "没有 rocprofv3，没法检查"))
        return ProfilerCheck(None, None, None, gfx, (), None, (), None, tuple(items)), False
    version, rocm, problem = _version(caps)
    if problem:
        items.append(EnvItem("rocprofv3", "warn", f"在 {caps['rocprofv3']}，运行 rocprofv3 --version 出错：{problem}",
                             "先在终端里运行一次 rocprofv3 --version，看报错。", local))
    else:
        items.append(EnvItem("rocprofv3", "ok", f"{caps['rocprofv3']}（ROCprofiler-SDK {version or '版本未知'}，"
                                                f"ROCm {rocm or '版本未知'}）"))
    names, problem = _list_counters(caps, gfx or "")
    if names:
        if gfx:
            _AVAILABLE[gfx] = names
        items.append(EnvItem("硬件计数器", "ok", f"rocprofv3 在这张卡（{gfx}）上列出了 {len(names)} 个，名字在 .counters 里"))
    else:
        items.append(EnvItem("硬件计数器", "warn", f"读不出这张卡的计数器列表：{problem}"))
    att = ATT_SUPPORT.get(gfx or "")
    decoder = tuple(_decoder_dirs(caps))
    support = {"full": "指令追踪和计数器流都支持", "trace": "只追踪指令，不带计数器流"}.get(att)
    if att is None:
        items.append(EnvItem("指令追踪", "warn", f"AMD 的支持表里没有 {gfx}：指令追踪多半用不了", None, ATT_DOC))
    elif not decoder:
        items.append(EnvItem("指令追踪", "warn", f"{gfx} 在 AMD 的支持表里（{support}），但没找到解码库 {_DECODER}",
                             "解码库跟 ROCm 一起装，在 ROCm 的 lib 目录里；找不到它，指令追踪采得到、解不出来。", ATT_DOC))
    else:
        items.append(EnvItem("指令追踪", "ok", f"{gfx} 在 AMD 的支持表里（{support}）；解码库在 {decoder[0]}"))
    level, detail = _perf_level()
    if level is None and "读不到" in detail:
        items.append(EnvItem("功耗模式", "skip", detail))
    elif _rdna34(gfx) and level == "profile_standard":
        items.append(EnvItem("功耗模式", "ok", f"{detail}：各模块的计数器时钟都开着"))
    elif _rdna34(gfx):
        why = ("RDNA3、RDNA4 在 auto 模式下关掉了一部分硬件模块的计数器时钟，那些计数器读出来是 0；profile_standard 下都开着。"
               if level == "auto" else "AMD 的文档只说了 auto 会关掉一部分模块的计数器时钟、profile_standard 下都开着。")
        items.append(EnvItem("功耗模式", "warn", detail,
                             why + "本机有 sudo 时可以照文档临时切到 profile_standard，做完切回 auto；云平台上一般改不了，"
                                   "这一关照样能做：读到 0 的计数器会标出来。", PERF_LEVEL_DOC))
    else:
        items.append(EnvItem("功耗模式", "ok", detail))
    check = ProfilerCheck(caps["rocprofv3"], version, rocm, gfx, names, att, decoder, level, tuple(items))
    return check, True


def check_profiler() -> ProfilerCheck:
    """查这一关的工具（3-3），每一项打印一行，没通过的附上怎么改：

    rocprofv3 在哪、哪一版（rocprofv3 --version）；它在这张卡上列出了哪些硬件计数器（rocprofv3-avail list --pmc，
    名字存在结果的 counters 里）；AMD 的支持表里这个架构能不能做指令追踪、解码库在哪；GPU 的功耗模式（sysfs 里的
    power_dpm_force_performance_level）：RDNA3、RDNA4 在 auto 下有些模块的计数器读出来是 0（PERF_LEVEL_DOC）。
    没有 rocprofv3 时打印完抛 RuntimeError：这一关的计数器和指令追踪都要用它。
    """
    _require_gpu("hg.check_profiler()")
    gfx = _device()["gfx"]
    caps = profiling.capabilities()
    result, found = _check_items(caps, gfx)
    lines = ["rocprofv3 检查"]
    for item in result.items:
        lines.append(f"  {_MARKS[item.status]} {item.name}：{item.detail}")
        if item.hint:
            lines.append(f"      {item.hint}")
        if item.link:
            lines.append(f"      说明：{item.link}")
    print("\n".join(lines))
    if not found:
        raise RuntimeError("没找到 rocprofv3：这一关的计数器和指令追踪都要用它。按上面的提示装好，重启内核再从头运行。")
    return result


# ---------------------------------------------------------------- 另起进程运行 kernel

_WORKLOAD = '''"""hello_gpu 的 rocprofv3 工作负载（hg.counters、hg.thread_trace 写的），参数在 input.json。"""
import json
import sys
from pathlib import Path

import torch
from hello_gpu import compile_kernel

p = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
g = torch.Generator().manual_seed(0)
a = torch.rand(p["n"], generator=g).to("cuda")  # 在 CPU 上生成再拷过去：进程里不跑 PyTorch 自己的 kernel
b = torch.rand(p["n"], generator=g).to("cuda")
out = torch.empty_like(a)
for name, spec in p["kernels"].items():
    kernel = compile_kernel(name, spec["source"], entry=spec["entry"], grid_limit=spec["build_grid_limit"])
    run = kernel.prepare(a, b, block=p["block"], out=out, grid_limit=spec["grid_limit"])
    for _ in range(p["launches"]):
        run()
    torch.cuda.synchronize()
print("hello_gpu workload done", flush=True)
'''


@dataclass(frozen=True)
class _Run:
    """另起的一遍：directory 里有 input.json、workload.py、命令和日志，rocprofv3 的输出在 out/。
    reason 是没跑完的原因（超时、起不来），跑完了是 None（退出码在 returncode）。"""

    directory: Path
    returncode: int | None
    reason: str | None = None

    @property
    def output(self) -> Path:
        return self.directory / "out"


def _text(data) -> str:
    if data is None:
        return ""
    return data.decode(errors="replace") if isinstance(data, bytes) else data


def _run(caps: dict, kernels: dict[str, HIPKernel], launches: dict[str, dict], *, n: int, block: int, repeat: int,
         arguments: list[str], directory: Path) -> _Run:
    """在 directory 里写好工作负载，让 rocprofv3 带着 arguments 运行它；每个 kernel 启动 repeat 次。"""
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"n": n, "block": block, "launches": repeat, "kernels": {
        name: {"source": kernel.source, "entry": _entry(kernel), "build_grid_limit": kernel.grid_limit,
               "grid_limit": launches[name]["grid_limit"]} for name, kernel in kernels.items()}}
    (directory / "input.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "workload.py").write_text(_WORKLOAD, encoding="utf-8")
    command = [caps["rocprofv3"]]
    if caps.get("rocm_root"):
        command += ["--rocm-root", caps["rocm_root"]]
    command += [*arguments, "--output-format", "csv", "--output-directory", str(directory / "out"),
                "--output-file", "run", "--", sys.executable, str(directory / "workload.py"),
                str(directory / "input.json")]
    (directory / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=_TIMEOUT,
                                   env=profiling._profiler_environment(caps), cwd=directory)
    except subprocess.TimeoutExpired as error:
        (directory / "stdout.log").write_text(_text(error.stdout), encoding="utf-8")
        (directory / "stderr.log").write_text(_text(error.stderr), encoding="utf-8")
        return _Run(directory, None, f"超过 {_TIMEOUT} 秒还没跑完（日志：{directory}）")
    except OSError as error:
        return _Run(directory, None, f"rocprofv3 起不来：{_first_line(error)}")
    (directory / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (directory / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    return _Run(directory, completed.returncode)


def _failure(run: _Run, fallback: str) -> str:
    """这一遍为什么没拿到数：没跑完的原因，或者日志里最像报错的那一行。"""
    if run.reason:
        return run.reason
    try:
        text = (run.directory / "stderr.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    lines = [line.strip() for line in text.splitlines()
             if line.strip() and "Opened result file" not in line and "simple_timer" not in line]
    picked = [line for line in lines if re.search(r"error|fatal|invalid|not found|unsupported|failed|abort", line, re.I)]
    detail = (picked or lines or [fallback])[-1]
    if run.returncode:
        detail = f"退出码 {run.returncode}，{detail}"
    return f"{_clip(detail)}（日志：{run.directory / 'stderr.log'}）"


def _include_regex(kernels: dict[str, HIPKernel]) -> str:
    """给 rocprofv3 的 --kernel-include-regex：名字以这几个入口函数开头的 kernel。rocprofv3 用自己写的正则引擎（只认分组、
    |、字符类、\\W 这类转义，不认 (?: 和 \\b），所以写成 (^|\\W)(名字|名字)\\(。"""
    return r"(^|\W)(" + "|".join(_entry(kernel) for kernel in kernels.values()) + r")\("


def _attribution(kernels: dict[str, HIPKernel]) -> dict[str, re.Pattern]:
    """kernel 的名字 → 认它的正则（rocprofv3 输出里的 Kernel_Name 是去掉改名的函数签名，例如 vector_add(float const*, …)）。"""
    return {name: re.compile(r"(?<![A-Za-z0-9_])" + re.escape(_entry(kernel)) + r"(?=\s*(?:[<(]|$))")
            for name, kernel in kernels.items()}


def _kernel_table(kernels, caller: str) -> dict[str, HIPKernel]:
    if isinstance(kernels, HIPKernel):
        kernels = {kernels.__name__: kernels}
    if not isinstance(kernels, Mapping) or not kernels:
        raise TypeError(f"{caller} 的 kernels 要是 %%hip 编好的 kernel，或者 {{名字: kernel}}，至少一个")
    table = {}
    for name, kernel in kernels.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"kernel 的名字只能用英文字母、数字和下划线，不以数字开头：{name!r}")
        if not isinstance(kernel, HIPKernel):
            raise TypeError(f"{name}：要是 %%hip 编好的 kernel（hg.compile_kernel 的结果也行）")
        if kernel.preset != "binary_f32":
            raise ValueError(f"{name} 是 {kernel.preset} 写法：{caller} 只认 binary_f32，即 kernel(a, b, out, n)")
        table[name] = kernel
    entries = [_entry(kernel) for kernel in table.values()]
    if len(set(entries)) != len(entries):
        raise ValueError("有几个 kernel 的入口函数同名：rocprofv3 按函数名认 kernel，要用不同的名字")
    return table


def _positive(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 2**31 - 1:
        raise ValueError(f"{what} 要是正整数（不超过 2³¹ − 1），现在是 {value!r}")
    return value


def _launches(kernels: dict[str, HIPKernel], n: int, block: int, grid_limits, wave: int | None) -> dict[str, dict]:
    """每个 kernel 怎么启动：组数（grid_limit 封顶）、每组线程数、wave 数。grid_limits 是 None（用 kernel 自己的）、
    一个整数（每个 kernel 都用它）或 {名字: 整数}。"""
    if grid_limits is None:
        caps = {name: kernel.grid_limit for name, kernel in kernels.items()}
    elif isinstance(grid_limits, Mapping):
        unknown = sorted(str(name) for name in grid_limits if name not in kernels)
        if unknown:
            raise ValueError(f"grid_limits 里有不认识的 kernel：{'、'.join(unknown)}；现有：{'、'.join(kernels)}")
        caps = {name: grid_limits.get(name, kernel.grid_limit) for name, kernel in kernels.items()}
    else:
        caps = dict.fromkeys(kernels, grid_limits)
    launches = {}
    for name, cap in caps.items():
        if cap is not None:
            _positive(cap, f"{name} 的 grid_limit")
        full = -(-n // block)
        blocks = min(full, cap) if cap else full
        launches[name] = {"n": n, "block": block, "grid_limit": cap, "blocks": blocks, "wave": wave,
                          "waves": blocks * -(-block // wave) if wave else None}
    return launches


def _launch_text(launch: Mapping) -> str:
    text = f"{launch['blocks']} 组 × {launch['block']} 个线程"
    if launch.get("waves"):
        text += f"（wave{launch['wave']}），一共 {launch['waves']} 个 wave"
    return text


def _capabilities(caller: str) -> dict:
    caps = profiling.capabilities()
    if not caps.get("enabled", True) or not caps.get("available"):
        raise RuntimeError(f"{caller} 要用 rocprofv3，没找到它：先运行 hg.check_profiler()，按它的提示装好")
    return caps


def _static_kinds(kernel: HIPKernel) -> pd.DataFrame | None:
    """hg.isa 的汇编表（行号、类别、指令），编不出来时是 None（只是少了行号和对照）。"""
    from .assembly import _from_hip

    try:
        return _from_hip(kernel).table
    except Exception:
        return None


# ---------------------------------------------------------------- 硬件计数器

def _counter_groups(names) -> list[tuple[str, ...]]:
    """要读的计数器，按组：None 是 DEFAULT_COUNTERS；一个名字单独一组，一个列表（元组）是一组。"""
    if names is None:
        return [tuple(group) for group in DEFAULT_COUNTERS]
    if isinstance(names, str) or not isinstance(names, Sequence) or not names:
        raise TypeError('names 要是计数器名字的列表，例如 ["SQ_WAVES_sum", "TCP_REQ"]；要放在同一遍里读的写成一组，'
                        '例如 [("GL2C_HIT_sum", "GL2C_MISS_sum")]')
    groups, seen = [], set()
    for item in names:
        group = (item,) if isinstance(item, str) else tuple(item) if isinstance(item, Sequence) else None
        if not group or any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in group):
            raise ValueError(f"计数器的名字只能用英文字母、数字和下划线（照 rocprofv3 列出的写）：{item!r}")
        repeated = [name for name in group if name in seen]
        if repeated:
            raise ValueError(f"计数器 {repeated[0]} 写了两遍")
        seen.update(group)
        groups.append(group)
    return groups


def _counter_records(directory: Path, patterns: dict[str, re.Pattern]) -> list[dict]:
    """rocprofv3 写的 *counter_collection.csv：每行一次启动的一个计数器。只留这几个 kernel 的。"""
    records = []
    for path in sorted(directory.rglob("*counter_collection.csv")):
        try:
            with path.open(newline="", encoding="utf-8", errors="replace") as source:
                for row in csv.DictReader(source):
                    kernel = row.get("Kernel_Name") or ""
                    name = next((key for key, pattern in patterns.items() if pattern.search(kernel)), None)
                    value, dispatch = _float(row.get("Counter_Value")), _int(row.get("Dispatch_Id"))
                    if name is None or value is None or dispatch is None:
                        continue
                    records.append({"kernel": name, "counter": (row.get("Counter_Name") or "").strip(),
                                    "value": value, "dispatch": dispatch})
        except (OSError, csv.Error):
            continue
    return records


def _medians(records: list[dict]) -> dict[tuple[str, str], tuple[float, int]]:
    """(kernel, 计数器) → (读数的中位数, 用了几次)。按启动的先后排，第一次是热身，有两次以上时不算。"""
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for record in records:
        grouped.setdefault((record["kernel"], record["counter"]), []).append((record["dispatch"], record["value"]))
    result = {}
    for key, values in grouped.items():
        ordered = [value for _, value in sorted(values)]
        kept = ordered[1:] if len(ordered) > 1 else ordered
        result[key] = (float(statistics.median(kept)), len(kept))
    return result


def _counter_row(kernel: str, counter: str, reading, launch: Mapping, static: pd.DataFrame | None,
                 failure: str | None) -> dict:
    """表里的一行：读数、每个 wave、对照、核对。"""
    row = {"kernel": kernel, "counter": counter, "value": math.nan, "per_wave": math.nan, "reference": "", "check": ""}
    if failure is not None:
        row["check"] = f"没读出来：{failure}"
        return row
    if reading is None:
        row["check"] = "没读出来：rocprofv3 的输出里没有这个 kernel 的读数"
        return row
    value = reading[0]
    row["value"] = value
    waves = launch.get("waves")
    if counter.startswith(_PER_WAVE) and waves:
        row["per_wave"] = value / waves
    if counter in _WAVE_COUNTERS and waves:
        row["reference"] = f"按启动配置算：{waves}"
        row["check"] = "✓ 对得上" if value == waves else "✗ 对不上"
    elif counter in _STATIC and static is not None:
        kind = _STATIC[counter]
        row["reference"] = f"汇编里的{kind}：{int((static['kind'] == kind).sum())} 条"
    elif counter in _FETCH:
        row["reference"] = f"a、b 各读一遍：{_plain(8 * launch['n'] / 1024)} KB"
    if value == 0:
        row["check"] = "0：没测到" if counter in _MUST_COUNT else "0"
    return row


@dataclass(frozen=True, eq=False)
class Counters:
    """hg.counters() 的结果。table 每行一个（kernel, 计数器）：value 是每次启动的读数（中位数，没读出来是 NaN），
    per_wave 是除以 wave 数的（只有指令条数、请求次数这类有），reference 是对照，check 是核对的结论。
    launches 是每个 kernel 的启动（组数、每组线程数、wave 数），directory 是 rocprofv3 的输出和日志。"""

    table: pd.DataFrame
    launches: dict[str, dict]
    directory: Path

    def value(self, kernel: str, counter: str) -> float | None:
        """kernel 的这个计数器每次启动的读数（中位数）；没读出来是 None。"""
        rows = self.table[(self.table["kernel"] == kernel) & (self.table["counter"] == counter)]
        if rows.empty:
            raise KeyError(f"没有读 {kernel} 的 {counter}：现有的 kernel 是 {'、'.join(self.launches)}")
        value = float(rows["value"].iloc[0])
        return None if math.isnan(value) else value

    def __repr__(self) -> str:
        counters = list(dict.fromkeys(self.table["counter"]))
        return f"Counters({'、'.join(self.launches)}：{len(counters)} 个计数器)"


def _print_counters(result: Counters) -> None:
    print(f"硬件计数器（rocprofv3 --pmc；每个 kernel 先热身 1 次，再读 {_COUNTER_RUNS} 次，取中位数）")
    for name, launch in result.launches.items():
        print(f"  {name}：{_launch_text(launch)}")
    many = len(result.launches) > 1
    rows = [["计数器", *(["kernel"] if many else []), "每次启动", "每个 wave", "对照", "核对"]]
    counters = list(dict.fromkeys(result.table["counter"]))
    for counter in counters:
        for index, row in enumerate(result.table[result.table["counter"] == counter].itertuples()):
            rows.append([counter if index == 0 else "", *([row.kernel] if many else []), _plain(row.value),
                         _plain(row.per_wave), row.reference, row.check])
    right = {2, 3} if many else {1, 2}
    print(_aligned(rows, right=right, indent="  "))
    notes = [f"{counter} {COUNTER_NOTES[counter]}" for counter in counters if counter in COUNTER_NOTES]
    if notes:
        print("  " + "；".join(notes))
    if result.table["check"].str.startswith("0：没测到").any():
        level, detail = _perf_level()
        reason = ("RDNA3、RDNA4 在 auto 下关掉了一部分模块的计数器时钟" if level == "auto"
                  else "这个计数器所在的模块没在计数（AMD 文档：RDNA3、RDNA4 在 auto 功耗模式下会这样）")
        print(f"  标「0：没测到」的不能用来下结论：kernel 确实跑了，读数却是 0。功耗模式：{detail}；{reason}。"
              f"说明：{PERF_LEVEL_DOC}")
    print(f"  rocprofv3 的输出和日志：{result.directory}")


def counters(kernels, *, n: int, block: int = 256, grid_limits=None, names=None) -> Counters:
    """让 rocprofv3 运行 kernel 并读硬件计数器（3-3，模块说明「硬件计数器」）。

    kernels：%%hip 编好的 kernel，或者 {名字: kernel}（binary_f32 写法）。n：元素个数；block：每组线程数；
    grid_limits：组数封顶，None 用 kernel 自己的，一个整数给每个 kernel 用，或者 {名字: 整数}。
    names：要读的计数器，默认 DEFAULT_COUNTERS；一个名字单独读一遍，写成一组（元组）的在同一遍里读。
    打印每个计数器每次启动的读数、除以 wave 数的读数，和能算出来的数对照：SQ_WAVES 和按启动配置算的 wave 数，
    SQ_INSTS_VALU 和 hg.isa 在汇编里数的向量运算条数（没有循环、分支的 kernel 两个数该一样），FETCH_SIZE 和 a、b 各读
    一遍的字节。只要 kernel 跑了就不可能是 0 的计数器读到 0，标「没测到」。返回 Counters。
    """
    _require_gpu("hg.counters()")
    table = _kernel_table(kernels, "hg.counters()")
    _positive(n, "n")
    _positive(block, "block")
    groups = _counter_groups(names)
    caps = _capabilities("hg.counters()")
    device = _device()
    launches = _launches(table, n, block, grid_limits, device["wave"])
    available = _AVAILABLE.get(device["gfx"])
    directory = artifact_root() / "profiles" / "counters" / _stamp()
    patterns = _attribution(table)
    readings: dict[tuple[str, str], tuple[float, int]] = {}
    failures: dict[str, str] = {}

    def collect(group: tuple[str, ...], tag: str) -> dict[tuple[str, str], tuple[float, int]] | str:
        arguments = ["--pmc", *group, "--kernel-include-regex", _include_regex(table)]
        run = _run(caps, table, launches, n=n, block=block, repeat=1 + _COUNTER_RUNS, arguments=arguments,
                   directory=directory / tag)
        found = _medians(_counter_records(run.output, patterns)) if run.reason is None else {}
        if run.reason is None and run.returncode == 0 and found:
            return found
        return found or _failure(run, "rocprofv3 没写出计数器的读数")

    def failed(name: str, reason: str) -> None:
        if available is not None and name not in available:
            reason = f"hg.check_profiler() 列出的计数器里没有它，这张卡上多半没有；{reason}"
        failures[name] = reason

    for index, group in enumerate(groups, 1):
        # 组里有 rocprofv3 没列出来的名字时直接一个一个读，别让它连累同组的；一组读不出来，也拆开一个一个再读
        unlisted = available is not None and any(name not in available for name in group)
        found = None if unlisted and len(group) > 1 else collect(group, f"{index}-" + "-".join(group))
        if found is None or (isinstance(found, str) and len(group) > 1):
            for name in group:
                single = collect((name,), f"{index}-{name}-alone")
                if isinstance(single, str):
                    failed(name, single)
                else:
                    readings.update(single)
        elif isinstance(found, str):
            failed(group[0], found)
        else:
            readings.update(found)
    statics = {name: _static_kinds(kernel) for name, kernel in table.items()}
    rows = [_counter_row(kernel, counter, readings.get((kernel, counter)), launches[kernel], statics[kernel],
                         failures.get(counter))
            for group in groups for counter in group for kernel in table]
    frame = pd.DataFrame(rows, columns=["kernel", "counter", "value", "per_wave", "reference", "check"])
    for kernel in table:  # L2 命中、没命中都读到 0：一次 L2 访问也没有是不可能的
        both = frame[(frame["kernel"] == kernel) & frame["counter"].isin(["GL2C_HIT_sum", "GL2C_MISS_sum"])]
        if len(both) == 2 and (both["value"] == 0).all():
            frame.loc[both.index, "check"] = "0：没测到"
    result = Counters(frame, launches, directory)
    _print_counters(result)
    return result


# ---------------------------------------------------------------- 指令追踪

_STATS_COLUMNS = ("vaddr", "instruction", "hitcount", "latency", "stall", "idle")


def _stats_frame(path: Path) -> pd.DataFrame:
    """解码出的 stats_*.csv：每条指令一行，按 code object 和地址排好（程序顺序）。注释行（; 开头，例如 kernel 的名字）
    和标签不要。列名按 AMD 文档（Codeobj、Vaddr、Instruction、Hitcount、Latency、Stall、Idle、Source），不分大小写。"""
    with path.open(newline="", encoding="utf-8", errors="replace") as source:
        reader = csv.DictReader(source)
        columns = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        missing = [name for name in _STATS_COLUMNS if name not in columns]
        if missing:
            raise ValueError(f"{path.name} 缺少这几列：{'、'.join(missing)}")
        rows = []
        for row in reader:
            text = " ".join((row.get(columns["instruction"]) or "").split())
            if not text or text.startswith(";") or text.endswith(":"):
                continue
            op = text.split()[0]
            rows.append({
                "codeobj": _int(row.get(columns.get("codeobj", ""), 0)) or 0,
                "addr": _int(row.get(columns["vaddr"])) or 0,
                "op": op, "text": text, "kind": _kind(op),
                "source": " ".join((row.get(columns["source"]) or "").split()) if "source" in columns else "",
                **{key: _int(row.get(columns[key])) or 0 for key in ("hitcount", "latency", "stall", "idle")},
            })
    frame = pd.DataFrame(rows, columns=["codeobj", "addr", "op", "text", "kind", "source", "hitcount", "latency",
                                        "stall", "idle"])
    return frame.sort_values(["codeobj", "addr"], kind="stable").reset_index(drop=True)


def _op_key(op: str) -> str:
    """对齐用的助记符：去掉 _e32、_e64 这类写法后缀（汇编和反汇编有时一个写、一个不写）。"""
    return re.sub(r"_(?:e32|e64|dpp|sdwa)$", "", op)


def _source_lines(frame: pd.DataFrame, static: pd.DataFrame | None) -> list[int]:
    """每条指令来自单元源码第几行（0 是没对上）。Source 列里有单元的行号就用它（内联进来的写成 a -> b，取最后一段）；
    没有就按助记符的顺序和 hg.isa 的汇编对齐（difflib），对上的那几条抄它的行号。"""
    lines = [0] * len(frame)
    direct = [_SOURCE_LINE.search(text.split("->")[-1].strip()) for text in frame["source"]]
    if any(direct):
        return [int(match.group(1)) if match else 0 for match in direct]
    if static is None or static.empty:
        return lines
    static_lines = [int(line) for line in static["line"]]
    matcher = difflib.SequenceMatcher(None, [_op_key(op) for op in frame["op"]],
                                      [_op_key(op) for op in static["op"]], autojunk=False)
    for left, right, size in matcher.get_matching_blocks():
        for offset in range(size):
            lines[left + offset] = static_lines[right + offset]
    return lines


@dataclass(frozen=True, eq=False)
class TracedKernel:
    """一个 kernel 的指令追踪。table 每条指令一行（程序顺序）：line（单元源码第几行，0 是没对上）、kind（hg.isa 的类别）、
    op、text、hitcount、latency、stall、idle，和 cycles（latency + idle），都是追踪到的 wave 加起来的总数。
    waves 是追踪到的 wave 数（入口那条指令的 Hitcount），stats 是解码出的 stats_*.csv。"""

    name: str
    table: pd.DataFrame
    waves: int
    stats: Path

    @property
    def cycles(self) -> float:
        """每个 wave 平均花的周期（每条指令的 Latency + Idle 加起来）。"""
        return float(self.table["cycles"].sum()) / self.waves

    def by_kind(self) -> dict[str, float]:
        """每类指令每个 wave 平均花的周期，按 KINDS 的顺序，没有的不列。"""
        sums = self.table.groupby("kind")["cycles"].sum()
        return {kind: float(sums[kind]) / self.waves for kind in KINDS if kind in sums and sums[kind] > 0}

    def by_line(self) -> dict[int, float]:
        """源码每一行每个 wave 平均花的周期（0 是没对上行号的那些指令）。"""
        sums = self.table.groupby("line")["cycles"].sum()
        return {int(line): float(value) / self.waves for line, value in sums.items() if value > 0}

    @property
    def memory(self) -> float:
        """每个 wave 平均花在访存上的周期：发读写（标量访存、向量访存、LDS）、等它们回来（等访存），和 s_endpgm 等读写
        全部做完的那段（见 MEMORY_KINDS）。"""
        frame = self.table
        picked = frame["kind"].isin(MEMORY_KINDS) | frame["op"].str.startswith("s_endpgm")
        return float(frame.loc[picked, "cycles"].sum()) / self.waves

    def __repr__(self) -> str:
        return f"TracedKernel({self.name}，{self.waves} 个 wave，每个 {self.cycles:.0f} 周期)"


def _traced(name: str, stats: Path, static: pd.DataFrame | None) -> TracedKernel | str:
    """读 stats_*.csv，配上行号；一条指令也没执行时返回原因。"""
    frame = _stats_frame(stats)
    executed = frame[frame["hitcount"] > 0]
    if executed.empty:
        return "追踪到的 wave 一条指令也没执行：这次启动可能没有 wave 落在追踪的那条 SIMD 上"
    frame = frame.assign(line=_source_lines(frame, static), cycles=frame["latency"] + frame["idle"])
    columns = ["line", "kind", "op", "text", "hitcount", "latency", "stall", "idle", "cycles", "addr", "codeobj"]
    return TracedKernel(name, frame[columns], int(executed["hitcount"].iloc[0]), stats)


@dataclass(frozen=True, eq=False)
class ThreadTrace:
    """hg.thread_trace() 的结果。kernels 是追踪成了的（名字 → TracedKernel），failures 是没成的（名字 → 原因），
    launches 是每个 kernel 的启动，simd 是追踪的那条 SIMD，directory 是 rocprofv3 的输出和日志。"""

    kernels: dict[str, TracedKernel]
    failures: dict[str, str]
    launches: dict[str, dict]
    simd: int
    directory: Path

    def table(self, name: str) -> pd.DataFrame:
        """name 每条指令一行，按程序顺序，数都是每个 wave 平均：runs 执行几次、cycles 周期、stall 其中卡住的、
        idle 其中空着的，share 占这个 kernel 周期的比例。"""
        traced = self._get(name)
        frame = traced.table
        total = frame["cycles"].sum() or 1
        return pd.DataFrame({"line": frame["line"], "kind": frame["kind"], "text": frame["text"],
                             "runs": frame["hitcount"] / traced.waves, "cycles": frame["cycles"] / traced.waves,
                             "stall": frame["stall"] / traced.waves, "idle": frame["idle"] / traced.waves,
                             "share": frame["cycles"] / total})

    def _get(self, name: str) -> TracedKernel:
        if name in self.kernels:
            return self.kernels[name]
        if name in self.failures:
            raise KeyError(f"{name} 没有追踪成：{self.failures[name]}")
        raise KeyError(f"没有追踪 {name}：现有的 kernel 是 {'、'.join(self.launches)}")

    def metrics(self, name: str, *, base: str | None = None) -> dict[str, float]:
        """交成绩用的测量数据：cycles（name 每个 wave 平均的周期）、mem_cycles（其中花在访存上的）；给了 base 时再加
        base_cycles、base_mem_cycles（base 的）。哪一个没追踪成，打印原因、返回空字典：交成绩照样能交，只是少了这几个数。"""
        result = {}
        for key, prefix in ((name, ""), (base, "base_")):
            if key is None:
                continue
            if key not in self.launches:
                raise KeyError(f"没有追踪 {key}：现有的 kernel 是 {'、'.join(self.launches)}")
            traced = self.kernels.get(key)
            if traced is None:
                print(f"{key} 没有追踪成（{self.failures.get(key, '原因见上面')}），metrics 里不放指令追踪的数")
                return {}
            values = {f"{prefix}cycles": traced.cycles, f"{prefix}mem_cycles": traced.memory}
            result.update({metric: value for metric, value in values.items() if value > 0})
        return result

    def __repr__(self) -> str:
        done = "、".join(self.kernels) or "无"
        return f"ThreadTrace(追踪成了：{done}" + (f"；没成：{'、'.join(self.failures)})" if self.failures else ")")


def _share_text(values: dict, total: float, label) -> str:
    ordered = sorted(values.items(), key=lambda item: -item[1])
    return " · ".join(f"{label(key)} {value / total:.1%}" for key, value in ordered if value / total >= 0.001)


def _print_traced(traced: TracedKernel, launch: Mapping, simd: int, top: int = 8) -> None:
    total = traced.cycles
    launched = f"这次启动一共 {launch['waves']} 个，" if launch.get("waves") else ""
    print(f"{traced.name}：追踪到 {traced.waves} 个 wave（{launched}只追踪 SE 0 里一个 WGP 的 SIMD {simd}），"
          f"每个 wave 平均 {total:.0f} 个周期")
    print("  按类别：" + _share_text(traced.by_kind(), total, str))
    lines = traced.by_line()
    if any(lines):
        print("  按源码行：" + _share_text(lines, total, lambda line: f"第 {line} 行" if line else "–（没对上行号）"))
    frame = traced.table
    order = frame["cycles"].sort_values(ascending=False, kind="stable")
    picked = [index for index in order.index[:top] if frame.at[index, "cycles"] / traced.waves / total >= 0.005]
    rows = [["#", "行", "类别", "指令", "执行", "周期", "其中卡住", "占"]]
    for index in sorted(picked):
        row = frame.loc[index]
        rows.append([str(index), str(row["line"]) if row["line"] else "–", row["kind"], _clip(row["text"], 48),
                     _plain(round(row["hitcount"] / traced.waves, 2)), _cycles_text(row["cycles"] / traced.waves),
                     _cycles_text(row["stall"] / traced.waves), f"{row['cycles'] / traced.waves / total:.1%}"])
    print("  周期最多的几条（每个 wave 平均；执行：几次，周期：Latency + Idle，其中卡住：Stall）：")
    print(_aligned(rows, right={0, 1, 4, 5, 6, 7}, indent="    "))
    rest = frame.drop(index=picked)
    if len(rest):
        print(f"    其余 {len(rest)} 条共占 {rest['cycles'].sum() / traced.waves / total:.1%}")


def _print_trace(result: ThreadTrace) -> None:
    print(f"指令追踪（rocprofv3 --att；每个 kernel 启动 {_TRACE_LAUNCHES} 次，追踪第 {_TRACE_LAUNCHES} 次）")
    for name in result.launches:
        if name in result.kernels:
            _print_traced(result.kernels[name], result.launches[name], result.simd)
        else:
            print(f"{name}：没有追踪成：{result.failures[name]}")
    if len(result.kernels) > 1:
        names = list(result.kernels)
        rows = [["", *names]]
        for label, pick in (("合计", lambda t: t.cycles), ("访存（发读写、等数据、等写完）", lambda t: t.memory),
                            ("  其中等访存", lambda t: t.by_kind().get("等访存", 0.0)),
                            ("向量运算", lambda t: t.by_kind().get("向量运算", 0.0)),
                            ("其他", lambda t: t.cycles - t.memory - t.by_kind().get("向量运算", 0.0))):
            rows.append([label, *(_cycles_text(pick(result.kernels[name])) for name in names)])
        print("每个 wave 平均的周期，比一比：")
        print(_aligned(rows, right=set(range(1, len(names) + 1)), indent="  "))
    if result.failures:
        print("没追踪成的先看 hg.check_profiler() 的「指令追踪」那一行。")
    print(f"rocprofv3 的输出和日志：{result.directory}；每列的意思：{STATS_DOC}")


def thread_trace(kernels, *, n: int, block: int = 256, grid_limits=None, simd: int = 0,
                 keep: bool = False) -> ThreadTrace:
    """让 rocprofv3 追踪一次启动里一部分 wave 的每一条指令（3-3，模块说明「指令追踪」）。

    kernels、n、block、grid_limits 同 hg.counters()。simd：追踪 WGP 里的哪一条 SIMD（0–3）。每个 kernel 另跑一遍进程，
    启动 2 次、追踪第 2 次。打印每个 kernel 追踪到几个 wave、每个 wave 平均多少周期，按类别、按源码行各占多少，周期最多的
    几条指令；追踪了几个 kernel 时再列一张对照表。keep=True 时留下解码出的 ui_output_* 目录（给 ROCprof Compute
    Viewer 看），默认删掉，只留 stats_*.csv 和原始的追踪文件。返回 ThreadTrace。
    """
    _require_gpu("hg.thread_trace()")
    table = _kernel_table(kernels, "hg.thread_trace()")
    _positive(n, "n")
    _positive(block, "block")
    if isinstance(simd, bool) or not isinstance(simd, int) or not 0 <= simd <= 3:
        raise ValueError(f"simd 是 WGP 里第几条 SIMD：0、1、2、3，现在是 {simd!r}")
    caps = _capabilities("hg.thread_trace()")
    launches = _launches(table, n, block, grid_limits, _device()["wave"])
    decoder = _decoder_dirs(caps)
    directory = artifact_root() / "profiles" / "thread-trace" / _stamp()
    traced, failures = {}, {}
    for name, kernel in table.items():
        arguments = ["--att", *(["--att-library-path", *decoder] if decoder else []),
                     "--att-simd-select", str(simd), "--att-shader-engine-mask", "0x1",
                     "--att-buffer-size", str(_TRACE_BUFFER), "--kernel-include-regex", _include_regex({name: kernel}),
                     "--kernel-iteration-range", str(_TRACE_LAUNCHES)]
        run = _run(caps, {name: kernel}, launches, n=n, block=block, repeat=_TRACE_LAUNCHES, arguments=arguments,
                   directory=directory / name)
        stats = sorted(run.output.rglob("stats_*.csv")) if run.reason is None else []
        if not stats:
            failures[name] = _failure(run, "没解出指令追踪（输出里没有 stats_*.csv）")
            continue
        try:
            outcome = _traced(name, stats[0], _static_kinds(kernel))
        except (OSError, ValueError, csv.Error) as error:
            outcome = f"读不了 {stats[0].name}：{_first_line(error)}"
        if isinstance(outcome, str):
            failures[name] = outcome
        else:
            traced[name] = outcome
        if not keep:
            for folder in run.output.rglob("ui_output_*"):
                if folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
    result = ThreadTrace(traced, failures, launches, simd, directory)
    _print_trace(result)
    return result

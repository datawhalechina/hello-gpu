"""读懂 ISA（3-2）：把 kernel 编成的 AMD GPU 汇编，按源码一行一行列出来。

    hg.isa(kernel)      HIP 版传 %%hip 编好的 kernel；Triton 版传启动 kernel 时返回的、编好的 kernel。打印 kernel
                        用了几个寄存器、每类指令几条、一个 wave 同时在路上的读，再按源码一行一行列出指令。
    isa.line(行)         只看一行源码编出的指令。行写行号，或者这一行里的一段文字（取第一个含有它的行）。
    isa.stages(行)       Triton 版：这一行在 TTIR、TTGIR、LLIR、AMDGCN 四步里各变成了什么。
    isa.inflight        同时在路上的读，见下面。

汇编从哪来：
- HIP 版：%%hip 编进 PyTorch 扩展的是整个文件，里面还有 PyTorch 的头文件和启动 kernel 的 C++。hg.isa 让 hipcc 把单元里的
  源码（连同这种写法自带的设备函数，例如 rows_f32 的 block_sum）单独再编一份：只编 GPU 那一半（--offload-device-only），
  输出汇编（-S）；目标架构和优化选项同 %%hip，另加行号信息（-gline-tables-only），内联进来的代码记在调用它的那一行
  （-gno-inline-line-tables）。汇编存进这个 kernel 的构建目录，源码没变就不重编。
- Triton 版：Triton 编译时把每一步的结果都存在编好的 kernel 的 asm 里：ttir、ttgir、llir、amdgcn。

哪条指令来自哪一行：汇编里的 .loc 写着下面的指令来自哪个文件的哪一行（DWARF 行号表）。行号是 0 的，编译器没把它记在
哪一行上。Triton 把 tl.sum、tl.sigmoid 这类库函数内联进来时，.loc 写的是库函数的文件；hg.isa 按 LLIR 里的内联记录
（inlinedAt）把它们记回 kernel 里调用它的那一行，库函数里的同一行被 kernel 的几行用到时，记不回去，算行号 0。

指令按开头分八类（RDNA4 指令集手册第 5–12 章；RDNA3 的写法有出入，例如等待写成 s_waitcnt vmcnt(N)）：
    标量运算   s_ 开头的运算：一个 wave 只算一份，读写 SGPR，也包括改 exec、vcc 这些掩码的指令
    标量访存   s_load、s_buffer_load 等：经标量缓存把全组一样的数（例如 kernel 参数）读进 SGPR，用 s_wait_kmcnt 等
    向量运算   v_ 开头：每个 lane 算一份，读写 VGPR；v_dual_ 开头的一条装两个运算（VOPD）
    向量访存   global_、buffer_、flat_、scratch_ 开头：每个 lane 读写自己的地址；读用 s_wait_loadcnt 等
    LDS        ds_ 开头：读写 LDS，用 s_wait_dscnt 等
    等访存     s_wait_loadcnt、s_wait_kmcnt、s_wait_dscnt 等：等到这类访存在路上的不超过 N 条（ISA 5.7 节）
    调度       s_delay_alu（告诉硬件这一条依赖前面哪一条，ISA 5.8 节）、s_wait_alu（等前面的运算把 SGPR 写好，
               ISA 5.7 节）、s_clause（几条访存连着发，ISA 5.3 节）、s_nop：都不算数、不访存
    程序控制   s_branch、s_cbranch_*、s_endpgm、s_barrier 等：跳转、结束、同步

同时在路上的读（inflight）：按程序顺序走一遍，每条向量读（global_load 等，带返回值的原子操作也算）记下它给每个 lane
读的字节数；遇到 s_wait_loadcnt N（RDNA3：s_waitcnt vmcnt(N)）只留最后发的 N 条。读按发出的顺序回来（ISA 5.7.1 节），
所以留下的就是还在路上的。走的过程中，留下的字节数最多是多少，就是一个 lane 同时等着的读。不跟着跳转走，
循环只按写下的顺序数一遍；标量读、LDS 不算。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import linecache
import posixpath
from pathlib import Path
import re
import subprocess

import pandas as pd
import torch

from .hip import _FLAGS, _HELPERS, HIPKernel, _template
from .lab import _aligned, _text_width

#: 指令的类别，按打印的顺序；「其他」是认不出来的（计算 kernel 里一般没有）。
KINDS = ("标量运算", "标量访存", "向量运算", "向量访存", "LDS", "等访存", "调度", "程序控制", "其他")
#: HIP 版单独编汇编时，单元里的源码记在这个文件名下（同 %%hip 的 #line）：.loc 指向它的就是单元里的行。
HIP_FILE = "notebook_kernel.hip"
#: HIP 版单独编汇编时放在源码前面的头文件：%%hip 的 header.hip 去掉 PyTorch 的几个（GPU 那一半用不到）。
_ISA_HEADER = "#include <hip/hip_runtime.h>\n#include <cmath>\n#include <cstdint>\n#include <limits>\n"
#: 只编 GPU 那一半、不打包、输出汇编、带行号、内联的代码记在调用它的那一行。
_ISA_FLAGS = ("--offload-device-only", "--no-gpu-bundle-output", "-S", "-gline-tables-only", "-gno-inline-line-tables")
#: Triton 版能看的四步，按编译的顺序。
STAGES = ("ttir", "ttgir", "llir", "amdgcn")
_STAGE_NAMES = {"ttir": "TTIR", "ttgir": "TTGIR", "llir": "LLIR", "amdgcn": "AMDGCN"}
#: stages() 每一步最多列几条，多的只写还有几条。
_STAGE_LIMIT = 12
#: 表里源码那一列最宽占几格（中文两格）。
_SOURCE_WIDTH = 60

_VMEM = ("global_", "buffer_", "flat_", "scratch_", "image_", "tbuffer_")
_SMEM = re.compile(r"s_(?:buffer_)?(?:load|store|atomic|prefetch)|s_(?:dcache|scratch)_|s_atc_probe$|"
                   r"s_mem(?:real)?time$|s_gl1_inv$")
_SCHEDULE = re.compile(r"s_(?:delay_alu|wait_alu|waitcnt_depctr|clause|nop|set_inst_prefetch_distance|inst_prefetch|"
                       r"singleuse_vdst|wait_event)$")
_WAIT = re.compile(r"s_waitcnt(?:_(?:vm|vs|lgkm|exp)cnt)?$|s_wait_\w*cnt$|s_wait_idle$")
_CONTROL = re.compile(r"s_(?:branch|cbranch_\w+|endpgm\w*|barrier\w*|setpc_\w+|getpc_\w+|swappc_\w+|call_\w+|rfe_\w+|"
                      r"trap|sendmsg\w*|sleep\w*|setprio|sethalt|icache_inv|code_end|wakeup\w*)$")
#: 读进 VGPR 的向量访存：读，和原子操作（带返回值的才算读，见 _read_bytes）。
_VECTOR_READ = re.compile(r"(?:global|buffer|flat|scratch|tbuffer|image)_(?:load|atomic)")
#: 一条读给每个 lane 读几个字节：按指令名里的宽度，从宽到窄认；都没写的按 4 字节。
_WIDTHS = ((re.compile(r"b128|dwordx4|_x4\b|xyzw\b"), 16), (re.compile(r"b96|dwordx3|_x3\b|xyz\b"), 12),
           (re.compile(r"b64|dwordx2|_x2\b|_xy\b|[uif]64"), 8), (re.compile(r"[uib]16|d16|short"), 2),
           (re.compile(r"[uib]8\b|byte"), 1))

_FILE = re.compile(r'\s*\.file\s+(\d+)\s+"((?:[^"\\]|\\.)*)"(?:\s+"((?:[^"\\]|\\.)*)")?')
_LOC = re.compile(r"\s*\.loc\s+(\d+)\s+(\d+)")
_KERNEL = re.compile(r"\s*\.amdhsa_kernel\s+(\S+)")
_FUNCTION = re.compile(r"\s*\.type\s+([^,\s]+),\s*@function")
_INSTRUCTION = re.compile(r"\s+([a-z_][a-z0-9_]*)\b\s*(.*)$")
_END = re.compile(r"\.Lfunc_end\d*:|\s*\.size\s|\s*;\s*-- End function")
#: .amdgpu_metadata 里一个 kernel 的顶层字段（缩进 4 格；「- 」开头的是下一个 kernel）。
_META = re.compile(r" {2}(- | {2})\.(\w+):\s*(.*?)\s*$")
_META_KEYS = {"vgpr_count": "vgpr", "sgpr_count": "sgpr", "wavefront_size": "wave", "group_segment_fixed_size": "lds",
              "private_segment_fixed_size": "scratch", "vgpr_spill_count": "vgpr_spill",
              "sgpr_spill_count": "sgpr_spill"}
#: 没有 .amdgpu_metadata 时，从 .amdhsa_kernel 那一段读。
_DESCRIPTOR_KEYS = {"amdhsa_next_free_vgpr": "vgpr", "amdhsa_next_free_sgpr": "sgpr",
                    "amdhsa_group_segment_fixed_size": "lds", "amdhsa_private_segment_fixed_size": "scratch"}


# ---------------------------------------------------------------- 指令

def _kind(op: str) -> str:
    """指令属于哪一类（KINDS），按助记符认。"""
    if op.startswith(_VMEM):
        return "向量访存"
    if op.startswith("ds_"):
        return "LDS"
    if op.startswith("v_"):
        return "向量运算"
    if not op.startswith("s_"):
        return "其他"
    for pattern, kind in ((_SCHEDULE, "调度"), (_WAIT, "等访存"), (_CONTROL, "程序控制"), (_SMEM, "标量访存")):
        if pattern.match(op):
            return kind
    return "标量运算"


def _read_bytes(op: str, text: str) -> int:
    """这条指令给每个 lane 读进 VGPR 几个字节：向量读按指令名里的宽度；原子操作带返回值（gfx12 的 TH_ATOMIC_RETURN，
    更早的 glc）才算读；别的指令是 0。"""
    if not _VECTOR_READ.match(op):
        return 0
    if "_atomic" in op and "TH_ATOMIC_RETURN" not in text and not re.search(r"\bglc\b", text):
        return 0
    return next((size for pattern, size in _WIDTHS if pattern.search(op)), 4)


def _number(text: str) -> int | None:
    try:
        return int(text.strip(), 0)
    except ValueError:
        return None


def _read_wait(op: str, text: str) -> int | None:
    """这条指令等到在路上的向量读不超过几条；不等向量读的返回 None。"""
    operands = text[len(op):].strip()
    if op == "s_wait_loadcnt":
        return _number(operands)
    if op == "s_wait_loadcnt_dscnt":  # SIMM16 的高 8 位是 load 的计数，低 8 位是 DS 的（ISA 5.7 节表 26）
        value = _number(operands)
        return None if value is None else value >> 8
    if op == "s_wait_idle":
        return 0
    if op == "s_waitcnt_vmcnt":  # RDNA2、RDNA3 的另一种写法：s_waitcnt_vmcnt null, 0x0
        return _number(operands.split(",")[-1])
    if op == "s_waitcnt":
        match = re.search(r"vmcnt\((\d+)\)", operands)
        if match:
            return int(match.group(1))
        return 0 if _number(operands) == 0 else None  # s_waitcnt 0：所有计数器都等到 0
    return None


def _inflight(instructions) -> tuple[int, int]:
    """同时在路上的读（模块说明里的走法）：返回（每个 lane 最多的字节数，那时在路上的读有几条）。instructions 是
    (助记符, 整条指令)，按程序顺序。"""
    queue: list[int] = []  # 还在路上的读，每条给每个 lane 读几个字节，先发的在前
    best = (0, 0)
    for op, text in instructions:
        size = _read_bytes(op, text)
        if size:
            queue.append(size)
            if sum(queue) > best[0]:
                best = (sum(queue), len(queue))
            continue
        keep = _read_wait(op, text)
        if keep is not None and keep < len(queue):
            queue = queue[len(queue) - keep:] if keep > 0 else []
    return best


# ---------------------------------------------------------------- 汇编

@dataclass(frozen=True)
class _Function:
    """汇编里的一个 kernel：instructions 是 (助记符, 整条指令, .loc 的文件号, 行号)，files 是文件号 → 路径。"""
    symbol: str
    instructions: tuple[tuple[str, str, int | None, int], ...]
    files: dict[int, str]
    info: dict


def _file_path(first: str, second: str | None) -> str:
    """.file 的路径：写了目录和文件名两段的拼起来，只写一段的就是它。"""
    if second is None:
        return first
    return posixpath.join(first, second) if first and not second.startswith("/") else second


def _metadata_entry(text: str, symbol: str) -> dict[str, str] | None:
    """.amdgpu_metadata 里 symbol 这个 kernel 的顶层字段（名字不带点 → 原样的值）；没有元数据或者里面没有它，是 None。"""
    if ".amdgpu_metadata" not in text:
        return None
    entries, current = [], None
    block = text.split(".amdgpu_metadata", 1)[1].split(".end_amdgpu_metadata", 1)[0]
    for line in block.splitlines():
        match = _META.match(line)
        if not match:
            continue
        if match.group(1) == "- ":
            current = {}
            entries.append(current)
        if current is not None:
            current[match.group(2)] = match.group(3)
    return next((e for e in entries if e.get("name") == symbol or e.get("symbol") == f"{symbol}.kd"), None)


def _kernel_info(text: str, symbol: str) -> dict:
    """kernel 用的资源：VGPR、SGPR 个数，wave 大小，编译时定的 LDS 和每个 lane 的 scratch 字节数，溢出了几个寄存器。
    先读 .amdgpu_metadata，没有就读 .amdhsa_kernel 那一段；都没写的是 None。"""
    info = dict.fromkeys(("vgpr", "sgpr", "wave", "lds", "scratch", "vgpr_spill", "sgpr_spill"))
    entry = _metadata_entry(text, symbol)
    if entry is not None:
        for key, name in _META_KEYS.items():
            if key in entry:
                info[name] = _number(entry[key])
        return info
    inside = False
    for line in text.splitlines():
        match = _KERNEL.match(line)
        if match:
            inside = match.group(1) == symbol
            continue
        if inside and line.strip().startswith(".end_amdhsa_kernel"):
            break
        if inside:
            parts = line.split()
            if len(parts) == 2 and parts[0].lstrip(".") in _DESCRIPTOR_KEYS:
                info[_DESCRIPTOR_KEYS[parts[0].lstrip(".")]] = _number(parts[1])
            elif len(parts) == 2 and parts[0] == ".amdhsa_wavefront_size32":
                info["wave"] = 32 if _number(parts[1]) == 1 else 64
    return info


def _parse_assembly(text: str, pick: Callable[[str], bool], what: str) -> _Function:
    """从汇编全文里找出 pick 认的那个 kernel，返回它的指令、.file 表和资源。what 是报错时说的「哪个 kernel」。"""
    lines = text.splitlines()
    files = {}
    for line in lines:
        match = _FILE.match(line)
        if match:
            files[int(match.group(1))] = _file_path(match.group(2), match.group(3))
    kernels = [match.group(1) for line in lines if (match := _KERNEL.match(line))] \
        or [match.group(1) for line in lines if (match := _FUNCTION.match(line))]
    symbol = next((name for name in kernels if pick(name)), None)
    if symbol is None:
        found = "、".join(kernels) or "一个也没有"
        raise ValueError(f"汇编里没有找到 {what}；里面的 kernel：{found}")
    start = next((index for index, line in enumerate(lines) if line.startswith(f"{symbol}:")), None)
    if start is None:
        raise ValueError(f"汇编里有 {symbol} 的说明，却找不到它的指令（{symbol}: 那一行）")
    instructions, current = [], (None, 0)
    for line in lines[start + 1:]:
        if _END.match(line):
            break
        loc = _LOC.match(line)
        if loc:
            current = (int(loc.group(1)), int(loc.group(2)))
            continue
        code = line.split(";", 1)[0]
        match = _INSTRUCTION.match(code)
        if not match or not code[:1].isspace():
            continue  # 标签、空行、注释
        op = match.group(1)
        operands = " ".join(match.group(2).split())
        instructions.append((op, f"{op} {operands}".strip(), *current))
    return _Function(symbol, tuple(instructions), files, _kernel_info(text, symbol))


# ---------------------------------------------------------------- Triton 的调试信息

_DI = re.compile(r"!(\d+) = (?:distinct )?!(\w+)\((.*)\)\s*$")


def _field(body: str, name: str) -> str | None:
    match = re.search(rf'\b{name}: (?:!(\d+)|"((?:[^"\\]|\\.)*)"|(\d+))', body)
    return None if match is None else next(group for group in match.groups() if group is not None)


class _LlirDebug:
    """LLIR 末尾的调试信息：每个 !N = !DILocation(...) 是第几行、内联进来的记在哪一行（inlinedAt），kernel 在哪个文件。"""

    def __init__(self, llir: str, kernel: str):
        self.nodes = {}
        for line in llir.splitlines():
            match = _DI.match(line)
            if match:
                self.nodes[match.group(1)] = (match.group(2), match.group(3))
        defined = [(body, _field(body, "name")) for kind, body in self.nodes.values()
                   if kind == "DISubprogram" and "DISPFlagDefinition" in body]
        chosen = next((body for body, name in defined if name == kernel), defined[0][0] if defined else None)
        self.user = self._path(_field(chosen, "file")) if chosen else None
        # 内联进来的库函数：（库函数的文件, 行）→ kernel 里调用它的那些行
        self.inlined: dict[tuple[str, int], set[int]] = {}
        for node, (kind, body) in self.nodes.items():
            if kind != "DILocation" or _field(body, "inlinedAt") is None:
                continue
            inner, outer = self._place(node), self.outermost(node)
            if inner and outer and outer[0] == self.user:
                self.inlined.setdefault(inner, set()).add(outer[1])

    def _path(self, node: str | None, depth: int = 0) -> str | None:
        """一个作用域（文件、函数、块）所在文件的路径。"""
        if node is None or node not in self.nodes or depth > 20:
            return None
        kind, body = self.nodes[node]
        if kind == "DIFile":
            return _file_path(_field(body, "directory") or "", _field(body, "filename") or "")
        return self._path(_field(body, "file"), depth + 1) or self._path(_field(body, "scope"), depth + 1)

    def _place(self, node: str) -> tuple[str, int] | None:
        """一个 DILocation 自己写的（文件, 行），不管内联。"""
        kind, body = self.nodes.get(node, ("", ""))
        line = _field(body, "line")
        path = self._path(_field(body, "scope"))
        return (path, int(line)) if kind == "DILocation" and line and path else None

    def outermost(self, node: str) -> tuple[str, int] | None:
        """顺着 inlinedAt 走到最外层：kernel 里调用它的那一行。"""
        for _ in range(50):
            kind, body = self.nodes.get(node, ("", ""))
            outer = _field(body, "inlinedAt") if kind == "DILocation" else None
            if outer is None:
                return self._place(node)
            node = outer
        return None

    def line_of(self, path: str | None, line: int) -> int:
        """汇编里 .loc 写的（文件, 行）是 kernel 的第几行：kernel 文件里的照写；内联进来的库函数按 inlinedAt 记回调用它的
        那一行，被 kernel 的几行用到时记不回去，算 0。"""
        if line == 0 or path is None:
            return 0
        if path == self.user:
            return line
        callers = self.inlined.get((path, line), set())
        return next(iter(callers)) if len(callers) == 1 else 0


# ---------------------------------------------------------------- MLIR 的位置（TTIR、TTGIR）

def _split_top(text: str, separator: str) -> list[str]:
    """按 separator 切开，圆括号、方括号和引号里的不切。"""
    parts, depth, start, index, quoted = [], 0, 0, 0, False
    while index < len(text):
        char = text[index]
        if char == '"' and (index == 0 or text[index - 1] != "\\"):
            quoted = not quoted
        elif not quoted and char in "([":
            depth += 1
        elif not quoted and char in ")]":
            depth -= 1
        elif not quoted and depth == 0 and text.startswith(separator, index):
            parts.append(text[start:index])
            start = index + len(separator)
            index = start
            continue
        index += 1
    parts.append(text[start:])
    return parts


def _matching(text: str, opening: int) -> int:
    """text[opening] 是左圆括号：返回和它配对的右括号的位置，配不上返回 -1。引号里的括号不算。"""
    depth, quoted = 0, False
    for index in range(opening, len(text)):
        char = text[index]
        if char == '"' and text[index - 1] != "\\":
            quoted = not quoted
        elif not quoted and char == "(":
            depth += 1
        elif not quoted and char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _without_locs(line: str) -> tuple[str, str | None]:
    """一行 MLIR 去掉所有 loc(...)：返回（剩下的写法，行末那个 loc 括号里的；行末没有 loc 是 None）。"""
    kept, trailing, index = [], None, 0
    while (start := line.find(" loc(", index)) >= 0:
        end = _matching(line, start + 4)
        if end < 0:
            break
        kept.append(line[index:start])
        if not line[end + 1:].strip():
            trailing = line[start + 5:end]
        index = end + 1
    kept.append(line[index:])
    return "".join(kept).rstrip(), trailing


def _mlir_place(expression: str, aliases: dict[str, str], depth: int = 0) -> tuple[str, int] | None:
    """MLIR 的一个位置写的是哪个文件的第几行。内联进来的（callsite(被调的 at 调用处)）取最外层的调用处。"""
    text = expression.strip()
    if depth > 50 or not text or text == "unknown":
        return None
    if text.startswith("#"):
        return _mlir_place(aliases.get(text[1:], ""), aliases, depth + 1)
    match = re.fullmatch(r'"((?:[^"\\]|\\.)*)":(\d+):\d+(?:\s+to\s+\S+)?', text)
    if match:
        return match.group(1), int(match.group(2))
    match = re.fullmatch(r"callsite\((.*)\)", text)
    if match:
        parts = _split_top(match.group(1), " at ")
        if len(parts) == 2:
            return _mlir_place(parts[1], aliases, depth + 1) or _mlir_place(parts[0], aliases, depth + 1)
    match = re.fullmatch(r"fused(?:<.*?>)?\[(.*)\]", text)
    if match:
        return next((place for part in _split_top(match.group(1), ",")
                     if (place := _mlir_place(part, aliases, depth + 1))), None)
    match = re.fullmatch(r'"(?:[^"\\]|\\.)*"\((.*)\)', text)  # 带名字的位置：名字(位置)
    if match:
        return _mlir_place(match.group(1), aliases, depth + 1)
    return None


def _mlir_ops(text: str) -> tuple[list[tuple[tuple[str, int] | None, str]], dict[str, str]]:
    """TTIR、TTGIR 里每个 op 的位置和写法（去掉所有 loc）。带区域的 op（例如 scf.for、tt.reduce）写成开头那一行，
    位置在收尾的 } 那一行上。另返回别名表：#loc 以外的别名（TTGIR 的布局 #blocked 等）→ 定义。"""
    aliases, layouts = {}, {}
    for line in text.splitlines():
        match = re.match(r"#([\w.]+) = (.*)$", line.strip())
        if match:
            value = match.group(2)
            if value.startswith("loc(") and value.endswith(")"):
                aliases[match.group(1)] = value[4:-1]
            else:
                layouts[match.group(1)] = value
    ops, regions = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        body, loc = _without_locs(line)
        if line.startswith("}"):
            if not body.endswith("{"):  # } else { 这类是区域之间的分界，不收尾
                index = regions.pop() if regions else None
                if index is not None and loc is not None:
                    ops[index][0] = _mlir_place(loc, aliases)
            continue
        if body.endswith("{"):
            module = line.startswith("module")
            regions.append(None if module else len(ops))
            if not module:
                ops.append([None, body[:-1].rstrip()])
            continue
        ops.append([_mlir_place(loc, aliases) if loc is not None else None, body])
    return [(place, body) for place, body in ops], layouts


def _llir_ops(text: str, debug: _LlirDebug) -> list[tuple[tuple[str, int] | None, str]]:
    """LLIR 里带 !dbg 的每条指令：（最外层的文件和行, 去掉 !dbg 这些附加信息的写法）。"""
    ops = []
    for line in text.splitlines():
        match = re.search(r"!dbg !(\d+)", line)
        if not match or line.startswith("!") or not line.startswith(" "):
            continue
        body = re.sub(r"(?:, ![\w.]+ !\d+)+\s*$", "", line.strip())
        ops.append((debug.outermost(match.group(1)), body))
    return ops


# ---------------------------------------------------------------- HIP 版：编汇编

def _single_arch(value: str | None) -> str:
    """单独编汇编的目标架构：%%hip 用的那个。PYTORCH_ROCM_ARCH 写了几个时，取这张卡的；看不到卡就取第一个。"""
    names = [name for name in re.split(r"[;,\s]+", value or "") if name]
    if len(names) == 1:
        return names[0]
    try:
        current = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    except Exception:  # 看不到 GPU
        current = None
    if current and (current in names or not names):
        return current
    if names:
        return names[0]
    raise RuntimeError("不知道该为哪个架构编汇编：这个 kernel 没记下目标架构，也看不到 GPU")


def _run_hipcc(arguments: list[str], log: Path) -> None:
    """用 PyTorch 找到的 ROCm 里的 hipcc（%%hip 用的同一个）运行 arguments；失败时把命令和输出写进 log，抛出 RuntimeError。"""
    from torch.utils.cpp_extension import ROCM_HOME

    if not ROCM_HOME:
        raise RuntimeError("找不到 ROCm：PyTorch 的 ROCM_HOME 是空的。HIP 版要在装了 ROCm 版 PyTorch 的环境里运行")
    command = [str(Path(ROCM_HOME) / "bin" / "hipcc"), *arguments]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        log.write_text(f"{' '.join(command)}\n\n{error}\n", encoding="utf-8")
        raise RuntimeError(f"运行 hipcc 出错：{error}。命令见 {log}") from error
    log.write_text(f"{' '.join(command)}\n\n{result.stdout}{result.stderr}", encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-8:])
        raise RuntimeError(f"hipcc 没能把这个 kernel 编成汇编。完整的命令和输出：{log}\n{tail}")


def _hip_assembly(kernel: HIPKernel, cell: str | None = None) -> tuple[str, str, Path]:
    """把 %%hip 单元里的源码单独编成汇编（模块说明「汇编从哪来」）：返回（汇编全文, 目标架构, .s 的路径）。
    cell 不写时编 kernel 自己的源码；写了就编这一份（3-4 的 hg.occupancy 换掉常数后的源码），编译设置不变。"""
    arch = _single_arch(kernel.build_config.get("architecture"))
    helpers = "".join(_template(name) for name in _HELPERS.get(kernel.preset, ()))
    source = _ISA_HEADER + helpers + f'#line 1 "{HIP_FILE}"\n' + (kernel.source if cell is None else cell) + "\n"
    options = [f"--offload-arch={arch}", *_ISA_FLAGS, *_FLAGS]
    key = hashlib.sha256((source + "\0" + " ".join(options)).encode()).hexdigest()[:16]
    directory = Path(kernel.build_directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"isa-{key}.s"
    if not output.is_file():
        path = directory / f"isa-{key}.hip"
        path.write_text(source, encoding="utf-8")
        _run_hipcc([*options, "-o", str(output), str(path)], directory / f"isa-{key}.log")
    return output.read_text(encoding="utf-8"), arch, output


# ---------------------------------------------------------------- 结果

def _clip(text: str, width: int = _SOURCE_WIDTH) -> str:
    """太长的源码截断，末尾写 …（按等宽字体的格数算）。"""
    text = text.strip()
    if _text_width(text) <= width:
        return text
    kept = ""
    for char in text:
        if _text_width(kept + char) > width - 1:
            break
        kept += char
    return kept + "…"


def _kinds_text(rows: pd.DataFrame) -> str:
    counts = rows["kind"].value_counts()
    return "、".join(f"{kind} {counts[kind]}" for kind in KINDS if kind in counts)


@dataclass(frozen=True, eq=False)
class IsaLine:
    """isa.line() 的结果：第几行、这一行的源码、编出的指令（isa.table 里的那几行）。"""

    number: int
    source: str
    table: pd.DataFrame

    def __repr__(self) -> str:
        return f"IsaLine(第 {self.number} 行，{len(self.table)} 条指令)"


@dataclass(frozen=True, eq=False)
class IsaStages:
    """isa.stages() 的结果：第几行，和这一行在每一步里的写法（ttir、ttgir、llir、amdgcn → 每条一行）。"""

    number: int
    source: str
    stages: dict[str, list[str]]

    def __repr__(self) -> str:
        counts = "，".join(f"{_STAGE_NAMES[stage]} {len(items)} 条" for stage, items in self.stages.items())
        return f"IsaStages(第 {self.number} 行：{counts})"


@dataclass(frozen=True, eq=False)
class Isa:
    """hg.isa() 的结果。

    table 每条指令一行，按程序顺序：line 是它来自源码第几行（0：编译器没把它记在哪一行上），kind 是类别（KINDS），
    op 是助记符，text 是整条指令。source 是源码（行号 → 这一行）；info 是资源（vgpr、sgpr、wave、lds、scratch 字节、
    vgpr_spill、sgpr_spill，汇编里没写的是 None）；assembly 是汇编全文；ir 是 Triton 版的 ttir、ttgir、llir（HIP 版没有）；
    symbol 是这个 kernel 在汇编里的符号（HIP 版是 C++ 改过的名字，例如 _Z10vector_addPKfS0_Pfi）。
    """

    name: str
    arch: str
    route: str
    table: pd.DataFrame
    source: dict[int, str]
    info: dict
    assembly: str
    where: str
    ir: dict[str, str] = field(default_factory=dict)
    _debug: _LlirDebug | None = None
    symbol: str = ""

    @property
    def counts(self) -> dict[str, int]:
        """每类指令几条，按 KINDS 的顺序。"""
        counts = self.table["kind"].value_counts()
        return {kind: int(counts.get(kind, 0)) for kind in KINDS}

    @property
    def inflight(self) -> int:
        """同时在路上的读：一个 lane 最多同时等着多少字节的读（模块说明里的走法）。"""
        return _inflight(zip(self.table["op"], self.table["text"]))[0]

    def _number(self, which) -> int:
        if isinstance(which, bool):
            raise TypeError("行要写行号（整数），或者这一行里的一段文字")
        if isinstance(which, int):
            if which not in self.source and which not in set(self.table["line"]):
                raise ValueError(f"源码里没有第 {which} 行：hg.isa 的表里列出了行号")
            return which
        if isinstance(which, str) and which.strip():
            found = next((number for number, text in sorted(self.source.items()) if which in text), None)
            if found is None:
                raise ValueError(f"源码里没有哪一行含有 {which!r}：照源码原样写一段，空格也要一样")
            return found
        raise TypeError("行要写行号（整数），或者这一行里的一段文字")

    def line(self, which) -> IsaLine:
        """只看一行源码编出的指令（按程序顺序；# 是它在整个 kernel 里排第几条）。which 是行号，或者这一行里的一段文字：
        取第一个含有它的行。"""
        number = self._number(which)
        rows = self.table[self.table["line"] == number]
        source = self.source.get(number, "")
        print(f"第 {number} 行：{source.strip()}")
        if rows.empty:
            print("这一行没有编出指令：它的活可能合进了别的行，或者编译器把它算掉了")
        else:
            print(f"编出 {len(rows)} 条指令：{_kinds_text(rows)}")
            table = [["#", "类别", "指令"]] + [[str(index), kind, text]
                                              for index, kind, text in zip(rows.index, rows["kind"], rows["text"])]
            print(_aligned(table, right={0}, indent="  "))
        return IsaLine(number, source, rows)

    def stages(self, which) -> IsaStages:
        """Triton 版：这一行在 TTIR、TTGIR、LLIR、AMDGCN 四步里各变成了什么。which 同 line()。"""
        if self.route != "triton":
            raise ValueError("stages() 看的是 Triton 的中间表示，HIP 版只有汇编：用 isa.line(...) 看一行编出的指令")
        number = self._number(which)
        source = self.source.get(number, "")
        user = self._debug.user if self._debug else None
        found: dict[str, list[str]] = {}
        layouts: dict[str, str] = {}
        for stage in ("ttir", "ttgir"):
            ops, table = _mlir_ops(self.ir.get(stage, ""))
            found[stage] = [body for place, body in ops if place == (user, number)]
            if stage == "ttgir":
                used = {name for body in found[stage] for name in re.findall(r"#([\w.]+)", body)}
                layouts = {name: table[name] for name in sorted(used) if name in table}
        found["llir"] = [body for place, body in _llir_ops(self.ir.get("llir", ""), self._debug)
                         if place == (user, number)] if self._debug else []
        found["amdgcn"] = list(self.table[self.table["line"] == number]["text"])
        print(f"第 {number} 行：{source.strip()}")
        for stage in STAGES:
            items = found[stage]
            print(f"{_STAGE_NAMES[stage]}（{len(items)} 条）：")
            for item in items[:_STAGE_LIMIT]:
                print(f"  {item}")
            if len(items) > _STAGE_LIMIT:
                print(f"  ……还有 {len(items) - _STAGE_LIMIT} 条")
            if stage == "ttgir":
                for name, value in layouts.items():
                    print(f"  布局 #{name} = {value}")
        return IsaStages(number, source, found)

    def __repr__(self) -> str:
        return f"Isa({self.name}，{self.arch}，{len(self.table)} 条指令)"


def _print_isa(result: Isa, listing: bool) -> None:
    info = result.info
    parts = [result.name, result.arch]
    if info.get("wave"):
        parts.append(f"wave{info['wave']}")
    parts.append(f"{len(result.table)} 条指令")
    parts += [f"{label} {info[key]} 个" for key, label in (("vgpr", "VGPR"), ("sgpr", "SGPR"))
              if info.get(key) is not None]
    if info.get("lds"):
        parts.append(f"LDS（编译时定的）{info['lds']} 字节")
    print(" · ".join(parts))
    print("  " + " · ".join(f"{kind} {count}" for kind, count in result.counts.items() if count))
    size, loads = _inflight(zip(result.table["op"], result.table["text"]))
    print(f"  同时在路上的读：每个 lane 最多 {size} 字节（{loads} 条读）" if size
          else "  同时在路上的读：没有向量读")
    spilled = [f"{label} {info[key]} 个" for key, label in (("vgpr_spill", "VGPR"), ("sgpr_spill", "SGPR"))
               if info.get(key)]
    if info.get("scratch") or spilled:
        detail = f"，溢出的寄存器：{'、'.join(spilled)}" if spilled else ""
        print(f"  用了 scratch：每个 lane {info.get('scratch') or 0} 字节{detail}（寄存器放不下时往显存里放，3-4 关细讲）")
    print(f"  完整的汇编：{result.where}")
    if not listing:
        return
    mapped = sorted({number for number in result.table["line"] if number})
    rows = [["行", "条数", "源码", "其中"]]
    if mapped:
        for number in range(mapped[0], mapped[-1] + 1):
            lines = result.table[result.table["line"] == number]
            rows.append([str(number), str(len(lines)) if len(lines) else "", _clip(result.source.get(number, "")),
                         _kinds_text(lines) if len(lines) else ""])
    unmapped = result.table[result.table["line"] == 0]
    if len(unmapped):
        rows.append(["–", str(len(unmapped)), "（编译器没把它们记在哪一行上）", _kinds_text(unmapped)])
    print("\n按源码一行一行看（条数：这一行编出几条指令）：")
    print(_aligned(rows, right={0, 1}, indent="  "))
    print("\n按程序顺序（#：第几条；行：来自源码第几行，– 是没记在哪一行上）：")
    listing_rows = [["#", "行", "类别", "指令"]] + [
        [str(index), str(number) if number else "–", kind, text]
        for index, number, kind, text in zip(result.table.index, result.table["line"], result.table["kind"],
                                             result.table["text"])]
    print(_aligned(listing_rows, right={0, 1}, indent="  "))


def _table(function: _Function, line_of: Callable[[int | None, int], int]) -> pd.DataFrame:
    return pd.DataFrame({
        "line": [line_of(file, line) for _, _, file, line in function.instructions],
        "kind": [_kind(op) for op, _, _, _ in function.instructions],
        "op": [op for op, _, _, _ in function.instructions],
        "text": [text for _, text, _, _ in function.instructions],
    }, columns=["line", "kind", "op", "text"])


def _from_hip(kernel: HIPKernel, cell: str | None = None) -> Isa:
    """cell 同 _hip_assembly：不写时读 kernel 自己的源码，写了就读这一份。"""
    assembly, arch, path = _hip_assembly(kernel, cell)
    entry = kernel.build_config.get("entry", "kernel")
    mangled = re.compile(rf"_Z{len(entry)}{re.escape(entry)}\w*")  # C++ 改过的名字：_Z10vector_addPKfS0_Pfi
    function = _parse_assembly(assembly, lambda name: name == entry or bool(mangled.fullmatch(name)),
                               f"kernel {entry}（%%hip 的 --entry）")
    users = {index for index, path in function.files.items() if posixpath.basename(path) == HIP_FILE}
    table = _table(function, lambda file, line: line if file in users else 0)
    source = dict(enumerate((kernel.source if cell is None else cell).splitlines(), 1))
    return Isa(entry, arch, "hip", table, source, function.info, assembly, str(path), symbol=function.symbol)


def _from_triton(compiled) -> Isa:
    asm = compiled.asm
    name = getattr(compiled, "name", None) or getattr(compiled.metadata, "name", None)
    metadata = compiled.metadata
    arch = getattr(metadata, "arch", None) or getattr(getattr(metadata, "target", None), "arch", None)
    if not isinstance(arch, str):
        match = re.search(r"gfx[0-9a-f]+", asm["amdgcn"])
        arch = match.group(0) if match else "未知"
    function = _parse_assembly(asm["amdgcn"], lambda symbol: symbol == name, f"kernel {name}")
    debug = _LlirDebug(asm.get("llir", ""), name)
    table = _table(function, lambda file, line: debug.line_of(function.files.get(file), line))
    mapped = [number for number in table["line"] if number]
    source = {}
    if debug.user and mapped:
        for number in range(min(mapped), max(mapped) + 1):
            source[number] = linecache.getline(debug.user, number).rstrip("\n")
    ir = {stage: asm[stage] for stage in ("ttir", "ttgir", "llir") if stage in asm}
    where = 'compiled.asm["amdgcn"]（中间表示在 compiled.asm 的 "ttir"、"ttgir"、"llir"）'
    return Isa(name, arch, "triton", table, source, function.info, asm["amdgcn"], where, ir, debug,
               symbol=function.symbol)


def _read(kernel, caller: str = "hg.isa") -> Isa:
    """读出 kernel 编成的汇编，不打印（hg.isa 和 3-5 的 hg.widths 共用）。caller 是报错时说的函数名。"""
    if isinstance(kernel, HIPKernel):
        return _from_hip(kernel)
    if isinstance(getattr(kernel, "asm", None), dict) or hasattr(getattr(kernel, "asm", None), "keys"):
        if "amdgcn" not in kernel.asm:
            stages = "、".join(kernel.asm.keys())
            raise ValueError(f"这个 kernel 不是为 AMD GPU 编的：它的 asm 里只有 {stages}，没有 amdgcn")
        return _from_triton(kernel)
    if hasattr(kernel, "run") and hasattr(kernel, "fn"):
        raise TypeError("Triton 版要传编好的 kernel：启动 kernel 时的返回值，例如 compiled = add_kernel[grid](...)，"
                        f"再 {caller}(compiled)")
    raise TypeError(f"{caller} 认两种 kernel：%%hip 编好的 kernel，和 Triton 启动 kernel 时返回的、编好的 kernel")


def isa(kernel, *, listing: bool = True) -> Isa:
    """把 kernel 编成的 AMD GPU 汇编按源码一行一行列出来（3-2 读懂 ISA，模块说明）。

    kernel：HIP 版是 %%hip 编好的 kernel（hg.compile_kernel 的结果也行）；Triton 版是启动 kernel 时返回的、编好的 kernel，
    例如 compiled = add_kernel[grid](...)。listing=False 时只打印第一段（资源、每类几条、同时在路上的读）。
    """
    result = _read(kernel)
    _print_isa(result, listing)
    return result

"""3-3「硬件计数器与指令追踪」关卡页的样例：docs/trial/counters-trace/samples.json。关卡页的三个交互都读这份数据。

用法（在参考机器上跑完这一关的 Notebook 以后；要 hipcc 和 hello_gpu 的依赖：pandas、torch）：

    python scripts/course/trace-samples.py --hipcc <hipcc> \\
        --entry docs/lab/data/trial-counters-trace/<条目>.json \\
        --counters <artifact 目录>/profiles/counters/<那一次> \\
        --stats <artifact 目录>/profiles/thread-trace/<那一次>/vector_add/out/stats_<…>.csv

三块数据：
- counters：实验档案馆里 3-3 参考运行（--entry）动手第一段 hg.counters(vector_add, n=n) 那次 rocprofv3 --pmc 的原始输出
  （--counters 目录下每组一个 *counter_collection.csv），每个计数器每次启动的读数。每组先热身 1 次，热身那次不要
  （同 hello_gpu.rocprof._medians）。
- trace：同一次运行动手第二段 hg.thread_trace(vector_add, n=n) 解出的 stats CSV（--stats），每条指令一行。%%hip 编的
  kernel 不带行号信息，CSV 的 Source 列是空的；这里照 hg.thread_trace 的做法，按助记符的顺序和 hg.isa 的汇编对齐
  （hello_gpu.rocprof._source_lines），对上的写成 notebook_kernel.hip:行号，行号就是 Notebook 单元里的行号。
  summary（追踪到几个 wave、每个 wave 的周期、按类别、访存周期）由 hello_gpu.rocprof 读同一个文件算出，和 Notebook 里
  hg.thread_trace 打印的是同一份代码。
- asm：Notebook 里的 vector_add、poly、chunks 照 hg.isa 的做法编成汇编（同 isa-samples.py），每条指令的类别、行号由
  hello_gpu.assembly 算出；runs 是一个 wave 把这条指令执行几次：往回跳的分支和它跳到的标签之间是循环，循环里的指令
  执行 trips 次（trips = 源码里的总次数 ÷ 循环里每圈做几次，见 KERNELS）。用参考机器的 hipcc 编，和参考运行里
  hg.isa、hg.counters 用的是同一个编译器。
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/counters-trace.md"
OUTPUT = ROOT / "docs/trial/counters-trace/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly, rocprof  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS  # noqa: E402

#: 汇编样例：kernel 名 → （页面上的名字、循环的总次数、每圈做一次的那条指令）。没有循环的写 None。
KERNELS = {
    "vector_add": ("vector add（2-2）", None),
    "poly": ("poly（1024 次乘加）", (1024, "v_fma_f32")),
    "chunks": ("chunks（挑战）", (32, "v_add_f32")),
}
#: 计数器在页面上的顺序：同 hg.counters 默认读的（hello_gpu.rocprof.DEFAULT_COUNTERS）。
ORDER = [name for group in rocprof.DEFAULT_COUNTERS for name in group]
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)
LABEL = re.compile(r"^(\.?L\w+):")
TARGET = re.compile(r"(\.?L\w+)\s*$")


def counters(folder: Path) -> tuple[list[dict], dict]:
    """hg.counters 那次的 *counter_collection.csv（一组一个进程，各自从 1 数启动）：每个计数器按启动的先后列出读数，
    第一次（热身）不要；再交回启动配置（一共几个线程、一组几个线程：CSV 的 Grid_Size、Workgroup_Size）。"""
    found: dict[str, dict[int, float]] = {}
    launch = {}
    for path in sorted(folder.rglob("*counter_collection.csv")):
        with path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                found.setdefault(row["Counter_Name"], {})[int(row["Dispatch_Id"])] = float(row["Counter_Value"])
                launch = {"n": int(row["Grid_Size"]), "block": int(row["Workgroup_Size"])}
    names = sorted(found, key=lambda name: (ORDER.index(name) if name in ORDER else len(ORDER), name))
    result = []
    for name in names:
        kept = sorted(found[name])[1:]
        result.append({"counter": name, "dispatches": kept, "values": [found[name][d] for d in kept]})
    return result, launch


def trace(stats: Path, static) -> dict:
    """stats CSV 的每一行（注释行和标签不要，按 code object 和地址排好），行号照 hg.thread_trace 和 hg.isa 的汇编对齐；
    和 hello_gpu.rocprof 读同一个文件算出的汇总。"""
    frame = rocprof._stats_frame(stats)
    traced = rocprof._traced("vector_add", stats, static)
    if isinstance(traced, str):
        raise SystemExit(f"{stats}：{traced}")
    rows = [{"codeobj": int(r.codeobj), "vaddr": int(r.addr), "text": r.text, "kind": r.kind,
             "hitcount": int(r.hitcount), "latency": int(r.latency), "stall": int(r.stall), "idle": int(r.idle),
             "source": f"{assembly.HIP_FILE}:{line}" if line else r.source}
            for r, line in zip(frame.itertuples(), traced.table["line"])]
    summary = {"waves": traced.waves, "cycles": traced.cycles, "memory": traced.memory, "byKind": traced.by_kind()}
    return {"rows": rows, "summary": summary}


def run_of(entry_path: Path, stats: Path, launch: dict) -> dict:
    """参考运行的条件：设备、软件、日期从档案条目里读；ROCprofiler-SDK 的版本和功耗模式从准备那一段 hg.check_profiler()
    的输出里读；追踪的是第几次启动、哪条 SIMD、哪几个 SE，从那次追踪的 rocprofv3 命令（command.txt）里读。"""
    entry = json.loads(entry_path.read_text(encoding="utf-8"))
    software = entry["environment"]["software"]
    first = "\n".join(output.get("text", "") for output in entry["cells"][0]["outputs"])
    sdk = re.search(r"ROCprofiler-SDK ([\w.]+)", first)
    level = re.search(r"功耗模式：(\w+)", first)
    command = (stats.parent.parent / "command.txt").read_text(encoding="utf-8")

    def option(name: str) -> str:
        return re.search(rf"--{name} '?([^\s']+)", command).group(1)

    return {
        "entry": f"{entry_path.parent.name}/{entry_path.stem}",
        "device": entry["credential"]["device"]["name"], "gfx": entry["credential"]["device"]["gfx"],
        "date": entry["date"],
        "software": " · ".join(filter(None, [f"ROCm {software['rocm']}", sdk and f"ROCprofiler-SDK {sdk.group(1)}",
                                             f"HIP {software['hip']}"])),
        "perfLevel": level.group(1) if level else None,
        "kernel": "vector_add", "launch": launch | {"wave": entry["environment"]["device"]["wave"]},
        "calls": {"warmup": 1, "repeat": rocprof._COUNTER_RUNS},
        "trace": {"launches": rocprof._TRACE_LAUNCHES, "call": int(option("kernel-iteration-range").strip("[]")),
                  "simd": int(option("att-simd-select")), "seMask": option("att-shader-engine-mask")},
    }


def cell(marker: str) -> str:
    """Notebook 源文件里含有 marker 的 HIP 代码块（共用 Notebook，代码块不分路线）。"""
    for lang, _info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if lang == "hip" and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到含有「{marker}」的 HIP 代码块")


def labels_of(text: str, symbol: str) -> dict[str, int]:
    """每个标签后面第一条指令是第几条：数指令的办法和 assembly._parse_assembly 一样。"""
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(f"{symbol}:"))
    labels, count = {}, 0
    for line in lines[start + 1:]:
        if assembly._END.match(line):
            break
        label = LABEL.match(line)
        if label:
            labels[label.group(1)] = count
            continue
        if assembly._LOC.match(line):
            continue
        code = line.split(";", 1)[0]
        if assembly._INSTRUCTION.match(code) and code[:1].isspace():
            count += 1
    return labels


def runs_of(table, labels: dict[str, int], loop) -> tuple[list[int], int]:
    """一个 wave（32 个 lane 都满足 if）把每条指令执行几次，和循环转几圈。往回跳的分支到它的目标之间是循环：
    同一个目标有几条往回跳的分支（例如 if 不满足时跳回循环尾的 s_cbranch_execz），取跳得最远的那条。"""
    runs = [1] * len(table)
    if loop is None:
        return runs, 1
    total, marker = loop
    spans: dict[int, int] = {}
    for index, (op, text) in enumerate(zip(table["op"], table["text"])):
        target = TARGET.search(text) if op.startswith(("s_branch", "s_cbranch")) else None
        if target and labels.get(target.group(1), index + 1) <= index:
            start = labels[target.group(1)]
            spans[start] = max(spans.get(start, index), index)
    if len(spans) != 1:
        raise SystemExit(f"汇编里往回跳到 {len(spans)} 个不同的标签，这里只认一层循环")
    first, last = next(iter(spans.items()))
    per_trip = sum(1 for op in table["op"][first:last + 1] if op.startswith(marker))
    if not per_trip or total % per_trip:
        raise SystemExit(f"循环里 {marker} 有 {per_trip} 条，{total} 次分不成整圈")
    trips = total // per_trip
    for index in range(first, last + 1):
        runs[index] = trips
    return runs, trips


def compile_kernel(hipcc: str, arch: str, source: str, entry: str, work: Path) -> tuple[list[dict], int, str]:
    """照 hg.isa（同 isa-samples.py 的 hip_sample）把单元源码单独编成汇编，返回每条指令、循环转几圈和编译命令。"""
    options = [f"--offload-arch={arch}", *assembly._ISA_FLAGS, *_FLAGS]
    path = work / f"{entry}.hip"
    path.write_text(assembly._ISA_HEADER + f'#line 1 "{assembly.HIP_FILE}"\n' + source + "\n", encoding="utf-8")
    output = work / f"{entry}.s"
    subprocess.run([hipcc, *options, "-o", str(output), str(path)], check=True, capture_output=True, text=True)
    text = output.read_text(encoding="utf-8")
    mangled = re.compile(rf"_Z{len(entry)}{re.escape(entry)}\w*")
    function = assembly._parse_assembly(text, lambda name: name == entry or bool(mangled.fullmatch(name)), entry)
    users = {index for index, name in function.files.items() if Path(name).name == assembly.HIP_FILE}
    table = assembly._table(function, lambda file, line: line if file in users else 0)
    runs, trips = runs_of(table, labels_of(text, function.symbol), KERNELS[entry][1])
    rows = [{"line": int(line), "kind": kind, "op": op, "text": body, "runs": count}
            for line, kind, op, body, count in zip(table["line"], table["kind"], table["op"], table["text"], runs)]
    return rows, trips, " ".join(["hipcc", *options])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hipcc", default="hipcc", help="hipcc 的路径（默认在 PATH 里找）")
    parser.add_argument("--arch", default="gfx1201", help="目标架构（默认 gfx1201，RX 9070 XT）")
    parser.add_argument("--entry", type=Path, required=True, help="实验档案馆里 3-3 参考运行的条目（JSON 文件）")
    parser.add_argument("--counters", type=Path, required=True, help="那次运行 hg.counters(vector_add, n=n) 的输出目录")
    parser.add_argument("--stats", type=Path, required=True, help="那次运行 hg.thread_trace(vector_add, n=n) 解出的 stats CSV")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    version = subprocess.run([args.hipcc, "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}", clang and f"AMD clang {clang.group(1)}"])) + "）"
    kernels = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (title, _loop) in KERNELS.items():
            source = cell(f"__global__ void {name}(")
            rows, trips, command = compile_kernel(args.hipcc, args.arch, source, name, Path(tmp))
            kernels[name] = {"title": title, "command": command, "source": source.splitlines(), "trips": trips, "rows": rows}
            valu = sum(r["runs"] for r in rows if r["kind"] == "向量运算")
            print(f"{name}：{len(rows)} 条指令，循环 {trips} 圈，每个 wave 执行 {valu} 条向量运算")
    import pandas as pd

    traced = trace(args.stats, pd.DataFrame(kernels["vector_add"]["rows"]))
    readings, launch = counters(args.counters)
    result = {
        "note": "由 scripts/course/trace-samples.py 生成，不要手改。run、counters、trace 来自实验档案馆里 3-3 的参考运行"
                "（run.entry）：counters 是 hg.counters(vector_add, n=n) 那次 rocprofv3 --pmc 的原始读数（热身那次不要），"
                "trace 是 hg.thread_trace(vector_add, n=n) 解出的 stats CSV，source 一列照 hg.thread_trace 和 hg.isa 的汇编"
                "对齐成单元里的行号；trace.summary 由 hello_gpu.rocprof 读同一个 stats CSV 算出。asm 是 Notebook 里的 kernel "
                "用参考机器的 hipcc 照 hg.isa 的做法编出的汇编，类别、行号由 hello_gpu.assembly 算出。",
        "date": date.today().isoformat(),
        "run": run_of(args.entry, args.stats, launch),
        "counters": readings,
        "trace": traced,
        "asm": {"arch": args.arch, "tool": tool, "kernels": kernels},
    }
    print(f"指令追踪：{traced['summary']['waves']} 个 wave，每个 {traced['summary']['cycles']:.1f} 个周期")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

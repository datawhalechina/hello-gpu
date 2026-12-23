"""3-4「占用率与寄存器压力」关卡页的样例：把实验室 Notebook 里的 add_batch 换几组配置编成汇编，按 hg.occupancy 的算法
算出 VGPR、scratch、占用率和在路上的读，存成 docs/trial/occupancy/samples.json。关卡页「寄存器多了会怎样」「派几个
wave 才够」两个交互和挑战那一段的数都从这里读。

用法（要 hipcc 和 Triton；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/occupancy-samples.py --hipcc /opt/rocm/bin/hipcc

- add_batch：源码直接从 notebooks/src/trial/occupancy.md 里取，和 Notebook 一字不差。HIP 版换 constexpr int C 和
  launch bounds（hello_gpu.registers 的 _set_constant、_set_bounds，同 hg.occupancy），Triton 版换 BLOCK、num_warps、
  num_stages。
- 2-6 的 add_loop、add_pair：源码取自实验档案馆里 2-6 参考运行的单元（探索三引用的实测耗时就是这几段代码跑出来的），
  只为数每个 lane 同时在路上的读。
- 编法同 isa-samples.py：HIP 照 hg.isa 单独编一遍（同样的头文件、#line、目标架构和选项，加上 %%hip 的 -O3
  -std=c++17）；Triton 照真启动时的特化编译：指针 16 字节对齐、张量不超过 2 GB，n 是 16 的倍数。
- 资源、占用率、卡在哪样、scratch、在路上的读：都用 hello_gpu.registers._occupancy 算（同 hg.occupancy），HIP 版按
  每组 256 个线程（%%hip kernel 不写 block= 时的默认值），Triton 版一个 program 是一组，num_warps 个 wave。

页面用的样例在参考机器上编（R-06），用的是参考运行里 hg.occupancy 用的同一个编译器。Notebook 改了 add_batch，或者参考机器
换了 ROCm、Triton 版本，就在参考机器上重新运行本脚本。
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/occupancy.md"
ARCHIVE = ROOT / "docs/lab/data/forge-route-advanced"
OUTPUT = ROOT / "docs/trial/occupancy/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly, registers  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS  # noqa: E402

#: HIP 版换的常数和 launch bounds：Notebook「寄存器多了会怎样」两张表里的值，再补几个，让页面上的旋钮连得起来。
HIP_CS = (1, 4, 8, 16, 24, 32, 48, 64, 80)
HIP_BOUNDS = (None, (256,), (256, 12))
#: HIP 版按每组 256 个线程算（%%hip kernel 的默认 block）。
HIP_BLOCK = 256
#: Triton 版换的 BLOCK、num_warps、num_stages：Notebook 两张表和挑战里的配置都在里面。
TRITON_BLOCKS = (32, 256, 512, 1024, 2048, 4096, 8192)
TRITON_WARPS = (1, 2, 4)
TRITON_STAGES = (1, 2, 3, 4)
#: 2-6 参考运行里 Triton 版 add_loop 扫过的 BLOCK、num_warps（探索三的实测耗时）。
LOOP_BLOCKS = (128, 256, 512, 1024)
LOOP_WARPS = (1, 4)
#: 样例里留几条 scratch 指令给页面看。
SPILL_LINES = 4
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def notebook_cell(route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块（同 isa-samples.py）。"""
    for lang, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if f"route={route}" in info and lang in ("hip", "python") and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的代码块")


def archive_cell(route: str, marker: str) -> str:
    """2-6 参考运行（实验档案馆）里代码含有 marker 的单元；%%hip 那一行去掉，只留源码。"""
    entry = next(ARCHIVE.glob(f"{route}-*.json"))
    for cell in json.loads(entry.read_text(encoding="utf-8"))["cells"]:
        if marker in cell["code"]:
            lines = cell["code"].splitlines()
            return "\n".join(lines[1:] if lines[0].startswith("%%hip") else lines)
    raise SystemExit(f"{entry} 里没有代码含有「{marker}」的单元")


def hip_isa(hipcc: str, arch: str, source: str, entry: str, work: Path) -> assembly.Isa:
    """照 hg.isa（_hip_assembly、_from_hip）把源码单独编成汇编，读成 Isa。"""
    options = [f"--offload-arch={arch}", *assembly._ISA_FLAGS, *_FLAGS]
    key = hashlib.sha256(source.encode()).hexdigest()[:12]
    path = work / f"{entry}-{key}.hip"
    path.write_text(assembly._ISA_HEADER + f'#line 1 "{assembly.HIP_FILE}"\n' + source + "\n", encoding="utf-8")
    output = work / f"{entry}-{key}.s"
    subprocess.run([hipcc, *options, "-o", str(output), str(path)], check=True, capture_output=True, text=True)
    text = output.read_text(encoding="utf-8")
    mangled = re.compile(rf"_Z{len(entry)}{re.escape(entry)}\w*")
    function = assembly._parse_assembly(text, lambda name: name == entry or bool(mangled.fullmatch(name)), entry)
    table = assembly._table(function, lambda file, line: line)
    return assembly.Isa(entry, arch, "hip", table, dict(enumerate(source.splitlines(), 1)), function.info, text, "",
                        symbol=function.symbol)


def triton_compile(path: Path, name: str, arch: str, block: int, warps: int, stages: int | None):
    """照真启动时的特化编译 path 文件里的 @triton.jit kernel（同 isa-samples.py、test_occupancy.py）。"""
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    scope = {"triton": triton, "tl": tl}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    fn = scope[name]
    names = list(fn.arg_names)
    constexprs = {"BLOCK": block} | ({} if stages is None else {"STAGES": stages})
    signature = {arg: "*fp32" for arg in names if arg.endswith("_ptr")} | {"n": "i32"} \
        | {arg: "constexpr" for arg in constexprs}
    attrs = {(names.index(arg),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if arg.endswith("_ptr") else [])
             for arg in signature if arg not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps})


def loads(isa: assembly.Isa) -> dict:
    """每个 lane 同时在路上的读：最多多少字节、那时有几条读（同 hg.isa 的数法；LOADcnt 最多记 63 条，ISA 5.7.1 节）。"""
    inflight, count = assembly._inflight(zip(isa.table["op"], isa.table["text"]))
    return {"inflight": inflight, "inflightLoads": count}


def row(result: registers.Occupancy) -> dict:
    """页面要的一行：资源、三样各让一条 SIMD 住几个、占用率、卡在哪样、编译器的数、scratch、在路上的读。"""
    return {"vgpr": result.vgpr, "alloc": result.vgpr_alloc, "scratch": result.scratch, "spilled": result.spilled,
            "scratchOps": result.scratch_ops, "lds": result.lds, "limits": result.limits, "waves": result.waves,
            "limiter": result.limiter, "compiler": result.compiler, "maxBlock": result.max_block} | loads(result.isa)


def spill_lines(isa: assembly.Isa) -> list[str]:
    """汇编里头几条 scratch_ 指令（存一条、读一条交替着挑，没有读就只给存）。"""
    texts = list(isa.table["text"])
    stores = [text for text in texts if text.startswith("scratch_store")]
    loads = [text for text in texts if text.startswith("scratch_load")]
    half = SPILL_LINES // 2
    return stores[:half] + loads[:SPILL_LINES - min(half, len(stores))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hipcc", default="hipcc", help="hipcc 的路径（默认在 PATH 里找）")
    parser.add_argument("--arch", default="gfx1201", help="目标架构（默认 gfx1201，RX 9070 XT）")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    import triton

    version = subprocess.run([args.hipcc, "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    hip_tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}",
                                                   clang and f"AMD clang {clang.group(1)}"])) + "）"
    hip_source = notebook_cell("hip", "__global__ void add_batch(")
    triton_source = notebook_cell("triton", "def add_batch_kernel(")
    triton_source = triton_source[:triton_source.index("\ndef add_batch(")]  # 只留 kernel，包装函数要 GPU

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hip_rows, spill = [], {}
        modes = []  # 每一份 add_batch：是不是 WGP 模式、汇编里有没有动态 VGPR 的 s_alloc_vgpr（ISA 3.3.3 节）
        for bounds in HIP_BOUNDS:
            for c in HIP_CS:
                source = registers._set_constant(hip_source, "C", c)
                source = registers._set_bounds(source, "add_batch", bounds)
                isa = hip_isa(args.hipcc, args.arch, source, "add_batch", work)
                result = registers._occupancy("add_batch", isa, HIP_BLOCK, isa.info.get("lds") or 0)
                hip_rows.append({"C": c, "bounds": list(bounds) if bounds else None} | row(result))
                modes.append((result.wgp, "s_alloc_vgpr" in set(isa.table["op"])))
                if c == 64 and bounds is None:
                    spill["hip"] = spill_lines(isa)
                print(f"HIP C={c} {registers._bounds_text(bounds)}：VGPR {result.vgpr}，scratch {result.scratch} 字节，"
                      f"住 {result.waves} 个")

        path = work / "add_batch_kernel.py"  # Triton 从文件里读 kernel 的源码
        path.write_text(triton_source + "\n", encoding="utf-8")
        triton_rows = []
        for block in TRITON_BLOCKS:
            for warps in TRITON_WARPS:
                for stages in TRITON_STAGES:
                    compiled = triton_compile(path, "add_batch_kernel", args.arch, block, warps, stages)
                    isa = assembly._from_triton(compiled)
                    lds = (isa.info.get("lds") or 0) + int(getattr(compiled.metadata, "shared", 0) or 0)
                    result = registers._occupancy("add_batch_kernel", isa, warps * 32, lds)
                    triton_rows.append({"BLOCK": block, "warps": warps, "stages": stages} | row(result))
                    modes.append((result.wgp, "s_alloc_vgpr" in set(isa.table["op"])))
                    if block == 8192 and warps == 1 and stages == 1:
                        spill["triton"] = spill_lines(isa)
                    print(f"Triton BLOCK={block} num_warps={warps} num_stages={stages}：VGPR {result.vgpr}，"
                          f"scratch {result.scratch} 字节，住 {result.waves} 个")

        # 2-6 的参考运行用的 kernel：只数每个 lane 同时在路上的读
        loop_hip = hip_isa(args.hipcc, args.arch, archive_cell("hip", "__global__ void add_loop("), "add_loop", work)
        pair_hip = hip_isa(args.hipcc, args.arch, archive_cell("hip", "__global__ void add_pair("), "add_pair", work)
        loop_path = work / "add_loop_kernel.py"
        loop_source = archive_cell("triton", "def add_loop_kernel(")
        loop_path.write_text(loop_source[:loop_source.index("\ndef add_loop(")] + "\n", encoding="utf-8")
        loops = {}
        for block in LOOP_BLOCKS:
            for warps in LOOP_WARPS:
                isa = assembly._from_triton(triton_compile(loop_path, "add_loop_kernel", args.arch, block, warps, None))
                loops[f"{block}/{warps}"] = {"vgpr": isa.info.get("vgpr")} | loads(isa)
        inflight = {"hip": {"add_loop": {"vgpr": loop_hip.info.get("vgpr")} | loads(loop_hip),
                            "add_pair": {"vgpr": pair_hip.info.get("vgpr")} | loads(pair_hip)},
                    "triton": loops}
        print(f"2-6：{json.dumps(inflight, ensure_ascii=False)}")

    result = {
        "note": "由 scripts/course/occupancy-samples.py 生成，不要手改。add_batch 的源码取自 notebooks/src/trial/occupancy.md，"
                "2-6 的 add_loop、add_pair 取自实验档案馆里 2-6 参考运行的单元；资源、占用率、scratch、在路上的读都由 "
                "hello_gpu.registers 算出（同 hg.occupancy）。HIP 版按每组 256 个线程，Triton 版一个 program 一组。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}"},
        "hipBlock": HIP_BLOCK,
        "sources": {"hip": hip_source.splitlines(), "triton": triton_source.splitlines()},
        "allWgp": all(wgp for wgp, _ in modes),
        "dynamicVgpr": any(dynamic for _, dynamic in modes),
        "hip": hip_rows,
        "triton": triton_rows,
        "spill": spill,
        "loops": inflight,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")


if __name__ == "__main__":
    main()

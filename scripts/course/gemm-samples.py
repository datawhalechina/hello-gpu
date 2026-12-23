"""3-7「GEMM 一：分块与复用」关卡页的样例：把实验室 Notebook 里的矩阵乘 kernel 换几种分块编成汇编，用 hg.occupancy 的
算法读出 VGPR、scratch、LDS 和占用率，再按源码一行一行列出几行关键的指令，存成 docs/trial/gemm-tiling/samples.json。
关卡页 tile 选择游戏里每种分块的寄存器、LDS，探索一、三里的指令名和条数都从这里读。

用法（要 hipcc 和 Triton；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/gemm-samples.py --hipcc /opt/rocm/bin/hipcc

- 源码直接从 notebooks/src/trial/gemm-tiling.md 里取，和 Notebook 一字不差。
- HIP：tiled、double_buf 换 constexpr int T（1、2、4、8、16，同 hg.variant），每组 256 个线程（Notebook 里 block=256）；
  照 hg.isa 单独编一遍（同样的头文件、#line、目标架构和选项，加上 %%hip 的 -O3 -std=c++17）。naive、T = 4 的 tiled 和
  double_buf 再按源码列出几行的指令（探索一、三）。
- Triton：照真启动时的特化编译（同 notebooks/common/tests/test_gemm.py）：指针 16 字节对齐、张量不超过 2 GB，M、N、K 是
  16 的倍数。游戏用的分块同 Notebook 动手第二段：BK = 8、num_stages = 1，块和 num_warps 换几种；一个线程要算的数比一个
  wave 最多的 VGPR（256 个）还多的不编（累加就放不下，页面上按「一定溢出」算）。动手第三段的 64 × 64 × 16、4 个 wave 换
  num_stages 1、2、3，记下 LDS 和 TTGIR 里 LDS 那一块的形状。
- 资源和占用率用 hello_gpu.registers._occupancy 算（同 hg.occupancy）。

页面用的样例在参考机器上编（R-08），用的是参考运行里 hg.occupancy、hg.isa 用的同一个编译器。Notebook 改了这几个 kernel，
或者参考机器换了 ROCm、Triton 版本，就在参考机器上重新运行本脚本。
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
NOTEBOOK = ROOT / "notebooks/src/trial/gemm-tiling.md"
OUTPUT = ROOT / "docs/trial/gemm-tiling/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly, registers  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS  # noqa: E402

#: HIP 版换的 T（每个线程算 T × T 个数，一组算 16T × 16T）：Notebook 动手第二段的 1、2、4、8，再加一个放不下的 16。
HIP_TS = (1, 2, 4, 8, 16)
#: HIP 版每组几个线程：Notebook 里 tiled、double_buf 都是 block=256（16 × 16 个线程）。
HIP_BLOCK = 256
#: 探索一、三看汇编用的 T：Notebook 里 hg.isa 看的是 T = 4。
HIP_LISTED_T = 4
#: Triton 版游戏里的块（BM, BN）和 num_warps；BK、num_stages 同 Notebook 动手第二段。
TRITON_BLOCKS = ((16, 16), (32, 32), (64, 64), (128, 64), (128, 128), (256, 128))
TRITON_WARPS = (1, 2, 4, 8)
TRITON_BK = 8
#: 一个 wave 最多 256 个 VGPR（ISA 3.3.2.1 节）：一个线程要算的数比这还多，累加就放不下，不编。
MAX_VGPRS = 256
#: 动手第三段：64 × 64 × 16、4 个 wave，换 num_stages。
STAGES_PLAN = {"BM": 64, "BN": 64, "BK": 16, "warps": 4}
#: 探索一看 Triton 汇编用的那一种：Notebook 里 isa = hg.isa(built["64×64 · 4 个 wave"])。
TRITON_LISTED = {"BM": 64, "BN": 64, "BK": TRITON_BK, "warps": 4}
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def notebook_cell(lang: str, route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块（同 wave-samples.py）。"""
    for found, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if found == lang and f"route={route}" in info and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的 {lang} 代码块")


def hip_isa(hipcc: str, arch: str, source: str, entry: str, work: Path) -> assembly.Isa:
    """照 hg.isa（_hip_assembly、_from_hip）把源码单独编成汇编，读成 Isa（同 occupancy-samples.py）。"""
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


def triton_compile(path: Path, arch: str, bm: int, bn: int, bk: int, warps: int, stages: int):
    """照真启动时的特化编译 matmul_kernel（同 test_gemm.py 的 build）：指针的地址、M、N、K 都是 16 的倍数，张量不超过 2 GB。"""
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    scope = {"triton": triton, "tl": tl}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    fn = scope["matmul_kernel"]
    names = list(fn.arg_names)
    constexprs = {"BM": bm, "BN": bn, "BK": bk}
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps, "num_stages": stages})


def resources(result: registers.Occupancy) -> dict:
    """页面要的资源：VGPR、按块分到几个、scratch 字节、编出来的 LDS、编译器算的占用率、hg.occupancy 的占用率。"""
    return {"vgpr": result.vgpr, "alloc": result.vgpr_alloc, "scratch": result.scratch, "lds": result.lds,
            "compiler": result.compiler, "waves": result.waves}


def line_ops(isa: assembly.Isa, marker: str) -> dict:
    """含有 marker 的第一行源码编出的指令：每种几条，按第一次出现的顺序（hg.isa 的 isa.line(marker)）。"""
    number = isa._number(marker)
    rows = isa.table[isa.table["line"] == number]
    ops: dict[str, int] = {}
    for op in rows["op"]:
        ops[op] = ops.get(op, 0) + 1
    return {"line": int(number), "source": isa.source.get(number, "").strip(),
            "ops": [{"op": op, "count": count} for op, count in ops.items()]}


def order(isa: assembly.Isa, markers: dict[str, str]) -> list[dict]:
    """按程序顺序走一遍汇编，相邻、来自同一行的指令合成一段；只留 markers 里的几行（名字 → 这一行里的一段文字）。
    每段写是哪一行、第几条到第几条、这一段里每种指令几条。看一圈里先做什么、后做什么。"""
    numbers = {isa._number(marker): name for name, marker in markers.items()}
    segments: list[dict] = []
    for index, (number, op) in enumerate(zip(isa.table["line"], isa.table["op"])):
        if number not in numbers:
            continue
        if segments and segments[-1]["name"] == numbers[number] and segments[-1]["last"] == index - 1:
            segment = segments[-1]
        else:
            segment = {"name": numbers[number], "line": int(number), "first": index, "last": index, "ops": {}}
            segments.append(segment)
        segment["last"] = index
        segment["ops"][op] = segment["ops"].get(op, 0) + 1
    return segments


def shapes(ttgir: str) -> list[str]:
    """TTGIR 里 ttg.local_alloc 分配的 LDS 的形状（例如 2x64x16xf32），按出现的顺序、不重复。"""
    found = []
    for line in ttgir.splitlines():
        if "ttg.local_alloc" not in line:
            continue
        for shape in re.findall(r"!ttg\.memdesc<([0-9x]+xf32)", line):
            if shape not in found:
                found.append(shape)
    return found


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
    hip_sources = {entry: notebook_cell("hip", "hip", f"__global__ void {entry}(") for entry in ("naive", "tiled", "double_buf")}
    triton_source = notebook_cell("python", "triton", "def matmul_kernel(")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hip_rows = {}
        listed = {}
        for entry in ("tiled", "double_buf"):
            hip_rows[entry] = []
            for t in HIP_TS:
                source = registers._set_constant(hip_sources[entry], "T", t)
                isa = hip_isa(args.hipcc, args.arch, source, entry, work)
                result = registers._occupancy(entry, isa, HIP_BLOCK, isa.info.get("lds") or 0)
                hip_rows[entry].append({"T": t} | resources(result))
                if t == HIP_LISTED_T:
                    listed[entry] = isa
                print(f"HIP {entry} T={t}：VGPR {result.vgpr}，scratch {result.scratch} 字节，LDS {result.lds} 字节，"
                      f"住 {result.waves} 个")
        naive = hip_isa(args.hipcc, args.arch, hip_sources["naive"], "naive", work)
        tiled, double = listed["tiled"], listed["double_buf"]
        hip_lines = {
            "naive": line_ops(naive, "acc += a["),
            "tiledLoad": line_ops(tiled, "as[tx][ty * T + i] = a"),
            "tiledCompute": line_ops(tiled, "acc[i][j] +="),
            "doubleIssue": line_ops(double, "ra[i] = a"),
            "doubleWait": line_ops(double, "= ra[i]"),
            "doubleCompute": line_ops(double, "acc[i][j] +="),
        }
        hip_order = {
            "tiled": order(tiled, {"load": "as[tx][ty * T + i] = a", "sync1": "__syncthreads();  // 整组都放好了",
                                   "compute": "acc[i][j] +=", "sync2": "__syncthreads();  // 整组都算完了"}),
            "double_buf": order(double, {"store": "= ra[i]", "sync": "__syncthreads();", "issue": "ra[i] = a",
                                         "compute": "acc[i][j] +="}),
        }

        path = work / "matmul_kernel.py"  # Triton 从文件里读 kernel 的源码（hg.isa 按行号对源码）
        path.write_text("import triton\nimport triton.language as tl\n\n" + triton_source + "\n", encoding="utf-8")
        triton_rows = []
        triton_lines = None
        for bm, bn in TRITON_BLOCKS:
            for warps in TRITON_WARPS:
                if bm * bn / (warps * 32) > MAX_VGPRS:
                    continue
                compiled = triton_compile(path, args.arch, bm, bn, TRITON_BK, warps, 1)
                isa = assembly._from_triton(compiled)
                lds = (isa.info.get("lds") or 0) + int(getattr(compiled.metadata, "shared", 0) or 0)
                result = registers._occupancy("matmul_kernel", isa, warps * 32, lds)
                triton_rows.append({"BM": bm, "BN": bn, "BK": TRITON_BK, "warps": warps} | resources(result))
                if {"BM": bm, "BN": bn, "BK": TRITON_BK, "warps": warps} == TRITON_LISTED:
                    triton_lines = {"load": line_ops(isa, "a = tl.load"), "dot": line_ops(isa, "tl.dot")}
                print(f"Triton {bm}×{bn}×{TRITON_BK} num_warps={warps}：VGPR {result.vgpr}，scratch {result.scratch} 字节，"
                      f"LDS {result.lds} 字节，住 {result.waves} 个")
        stages = []
        plan = STAGES_PLAN
        for s in (1, 2, 3):
            compiled = triton_compile(path, args.arch, plan["BM"], plan["BN"], plan["BK"], plan["warps"], s)
            isa = assembly._from_triton(compiled)
            lds = (isa.info.get("lds") or 0) + int(getattr(compiled.metadata, "shared", 0) or 0)
            result = registers._occupancy("matmul_kernel", isa, plan["warps"] * 32, lds)
            stages.append({"stages": s} | resources(result) | {"shapes": shapes(compiled.asm["ttgir"])})
            print(f"Triton 64×64×16 num_stages={s}：LDS {result.lds} 字节，TTGIR 里 LDS 的形状 {shapes(compiled.asm['ttgir'])}")

    result = {
        "note": "由 scripts/course/gemm-samples.py 生成，不要手改。源码取自 notebooks/src/trial/gemm-tiling.md；VGPR、scratch、"
                "LDS、占用率由 hello_gpu 的 hg.occupancy 读出，按源码一行一行的指令由 hg.isa 读出（同 Notebook）。条数是汇编里写了"
                "几条，不是执行了几次。Triton 版按真启动时的特化编译。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}"},
        "sources": {"hip": {entry: text.splitlines() for entry, text in hip_sources.items()},
                    "triton": triton_source.splitlines()},
        "hip": {"block": HIP_BLOCK, "listedT": HIP_LISTED_T, "rows": hip_rows, "lines": hip_lines, "order": hip_order},
        "triton": {"bk": TRITON_BK, "rows": triton_rows, "listed": TRITON_LISTED, "lines": triton_lines,
                   "stagesPlan": STAGES_PLAN, "stages": stages},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")


if __name__ == "__main__":
    main()

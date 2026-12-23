"""3-8「GEMM 二：矩阵核心」关卡页的样例：把实验室 Notebook 里的 WMMA kernel 编成汇编，按源码一行一行列出几行关键的指令，
用 hg.occupancy 的算法读出 VGPR、scratch、LDS；再在 CPU 上看几种格式存数的样子。存成
docs/trial/gemm-matrix-cores/samples.json，关卡页探索一到三里的指令名、条数、寄存器，探索二里的存数都从这里读。

用法（要 hipcc、Triton 和 PyTorch；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/matrix-samples.py --hipcc /opt/rocm/bin/hipcc

- 源码直接从 notebooks/src/trial/gemm-matrix-cores.md 里取，和 Notebook 一字不差。
- HIP：one_wmma、wmma_naive、wmma_lds 和挑战 mine 的骨架，照 hg.isa 单独编一遍（同样的头文件、matmul_f16 自带的
  half8、float8、#line、目标架构和选项，加上 %%hip 的 -O3 -std=c++17），一组几个线程同 Notebook（32、32、128、32）。
- Triton：照真启动时的特化编译 matmul_kernel（同 notebooks/common/tests/test_matrix.py 的 build）：指针 16 字节对齐、
  张量不超过 2 GB，M、N、K 是 16 的倍数。动手第一段的 16 × 16 × 16、一个 wave 记下 TTGIR 里的 WMMA 布局和几行指令；
  第三段的三种块记下资源和 tl.dot 那一行做几条 WMMA；第二段的 BF16、FP8（fp8e4nv）、BF8（fp8e5）各是哪条 WMMA。
- 存数：一组数各转成 FP16、BF16、FP8（E4M3）、BF8（E5M2）再转回 FP32（PyTorch 的 .to()），单测拿它核对页面上的舍入。

页面用的样例在参考机器上编（R-08），编译器和 PyTorch 同参考运行；hg.formats 的误差和耗时取参考运行的实测（实验档案馆）。
Notebook 改了这几个 kernel，或者参考机器换了 ROCm、Triton、PyTorch 版本，就在参考机器上重新运行本脚本。
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/gemm-matrix-cores.md"
OUTPUT = ROOT / "docs/trial/gemm-matrix-cores/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly, registers  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS, _HELPERS, _template  # noqa: E402

#: HIP 版的 kernel 和一组几个线程（Notebook 里 block=32、32、128；挑战 mine_block = 32）。
HIP_KERNELS = {"one_wmma": 32, "wmma_naive": 32, "wmma_lds": 128, "mine": 32}
#: 每个 kernel 要列的几行：名字 → 这一行源码里的一段文字（同 Notebook 里 isa.line(...) 的写法）。
HIP_LINES = {
    "one_wmma": {"loadA": "af[e] = a", "loadB": "bf[e] = b", "wmma": "acc = __builtin", "store": "c[lane * 8 + e]"},
    "wmma_naive": {"loadA": "half8 af =", "loadB": "bf[e] = b", "wmma": "acc = __builtin", "store": "c[(blockIdx.y"},
    "wmma_lds": {"loadA": "as[t / 2][t % 2] =", "storeB": "bs[t % 64]", "compute": "acc[x] = __builtin"},
}
#: 动手第三段 Triton 的三种块（同 Notebook 的 configs），和动手第一段的 16 × 16 × 16、一个 wave。
TRITON_CONFIGS = {
    "16×16 · 1 个 wave": {"BM": 16, "BN": 16, "BK": 16, "warps": 1, "stages": 1},
    "64×64 · 4 个 wave": {"BM": 64, "BN": 64, "BK": 32, "warps": 4, "stages": 1},
    "128×128 · 8 个 wave": {"BM": 128, "BN": 128, "BK": 32, "warps": 8, "stages": 2},
}
TRITON_ONE = "16×16 · 1 个 wave"
#: 动手第二段：同一个 matmul_kernel 换输入的类型（Triton 的写法 → 页面上的名字），64 × 64 × 32、4 个 wave，C 是 FP32。
TRITON_FORMATS = {"bf16": "BF16", "fp8e4nv": "FP8", "fp8e5": "BF8"}
#: 存数：页面「存哪个数」的几个数，再加上几个落在两数正中间、次正规、刚好溢出的数（单测拿它们核对舍入）。
STORE_VALUES = [0.1, 1.001, 1000.3, 70000.0, 3_000_000.0, 0.00001,
                1.0, 3.14159265, 448.0, 464.0, 470.0, 500.0, 57344.0, 61440.0, 65504.0, 65519.0, 65520.0,
                1e-7, 3e-8, 2.9e-8, 0.0009765625, 0.0029296875, 1.0004882812, 1.0009765625 + 0.00048828125,
                -0.1, -70000.0, 1e38, 3.4e38]
STORE_FORMATS = {"FP16": "float16", "BF16": "bfloat16", "FP8": "float8_e4m3fn", "BF8": "float8_e5m2"}
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def notebook_cell(lang: str, route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块（同 gemm-samples.py）。"""
    for found, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if found == lang and f"route={route}" in info and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的 {lang} 代码块")


def hip_isa(hipcc: str, arch: str, source: str, entry: str, work: Path) -> assembly.Isa:
    """照 hg.isa（_hip_assembly、_from_hip）把源码单独编成汇编，带上 matmul_f16 自带的类型，读成 Isa。"""
    helpers = "".join(_template(name) for name in _HELPERS.get("matmul_f16", ()))
    options = [f"--offload-arch={arch}", *assembly._ISA_FLAGS, *_FLAGS]
    key = hashlib.sha256(source.encode()).hexdigest()[:12]
    path = work / f"{entry}-{key}.hip"
    path.write_text(assembly._ISA_HEADER + helpers + f'#line 1 "{assembly.HIP_FILE}"\n' + source + "\n", encoding="utf-8")
    output = work / f"{entry}-{key}.s"
    subprocess.run([hipcc, *options, "-o", str(output), str(path)], check=True, capture_output=True, text=True)
    text = output.read_text(encoding="utf-8")
    mangled = re.compile(rf"_Z{len(entry)}{re.escape(entry)}\w*")
    function = assembly._parse_assembly(text, lambda name: name == entry or bool(mangled.fullmatch(name)), entry)
    table = assembly._table(function, lambda file, line: line)
    return assembly.Isa(entry, arch, "hip", table, dict(enumerate(source.splitlines(), 1)), function.info, text, "",
                        symbol=function.symbol)


def triton_compile(path: Path, arch: str, bm: int, bn: int, bk: int, warps: int, stages: int,
                   dtype: str = "fp16", out: str = "fp16"):
    """照真启动时的特化编译 matmul_kernel（同 test_matrix.py 的 build）：指针的地址、M、N、K 都是 16 的倍数。"""
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    scope = {"triton": triton, "tl": tl}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    fn = scope["matmul_kernel"]
    names = list(fn.arg_names)
    constexprs = {"BM": bm, "BN": bn, "BK": bk}
    signature = {name: ("constexpr" if name in constexprs else "*" + out if name == "c_ptr" else "*" + dtype
                        if name.endswith("_ptr") else "i32") for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps, "num_stages": stages})


def resources(result: registers.Occupancy) -> dict:
    """页面要的资源：VGPR、scratch 字节、编出来的 LDS、hg.occupancy 的占用率（一条 SIMD 住几个 wave）。"""
    return {"vgpr": result.vgpr, "scratch": result.scratch, "lds": result.lds, "waves": result.waves}


def line_ops(isa: assembly.Isa, marker: str) -> dict:
    """含有 marker 的第一行源码编出的指令：每种几条，按第一次出现的顺序（hg.isa 的 isa.line(marker)）。"""
    number = isa._number(marker)
    rows = isa.table[isa.table["line"] == number]
    ops: dict[str, int] = {}
    for op in rows["op"]:
        ops[op] = ops.get(op, 0) + 1
    return {"line": int(number), "source": isa.source.get(number, "").strip(),
            "ops": [{"op": op, "count": count} for op, count in ops.items()]}


def first_text(isa: assembly.Isa, prefix: str) -> str:
    """汇编里第一条以 prefix 开头的指令的原文（去掉注释、合并空白），例如 v_wmma 那一条的寄存器。"""
    for op, text in zip(isa.table["op"], isa.table["text"]):
        if op.startswith(prefix):
            return " ".join(text.split(";")[0].split())
    raise SystemExit(f"{isa.name} 的汇编里没有 {prefix}")


def wmma_layouts(ttgir: str) -> dict:
    """TTGIR 里 tl.dot 用的布局：#ttg.amd_wmma<{...}> 那一行的原文、version、isTranspose，A、B 的 kWidth，
    还有一组里的 wave 怎样排：ctaLayout 的 warp 基向量以一块 16 × 16 为单位，[0, x] 沿 N 排、[x, 0] 沿 M 排。"""
    found = re.search(r"^#\w+ = (#ttg\.amd_wmma<.*>)\s*$", ttgir, re.M)
    if not found:
        raise SystemExit("TTGIR 里没有 #ttg.amd_wmma 布局")
    text = found.group(1)
    version = re.search(r"version = (\d+)", text)
    widths = sorted({int(k) for k in re.findall(r"#ttg\.dot_op<\{opIdx = [01], parent = #\w+, kWidth = (\d+)\}>", ttgir)})
    bases = re.search(r"warp = (\[\[[\d, \[\]]*\]\])", text)
    vectors = json.loads(bases.group(1)) if bases else []
    warps = {"m": 2 ** sum(1 for v in vectors if v[1] == 0), "n": 2 ** sum(1 for v in vectors if v[0] == 0)}
    return {"text": text, "version": int(version.group(1)) if version else None,
            "isTranspose": "isTranspose = true" in text, "kWidth": widths, "warps": warps}


def stored_values() -> dict:
    """STORE_VALUES 转成几种格式再转回 FP32（PyTorch 的 .to()）：inf 写成 "inf"，NaN 写成 "nan"。"""
    import torch

    table = {"values": STORE_VALUES}
    for name, dtype in STORE_FORMATS.items():
        back = torch.tensor(STORE_VALUES, dtype=torch.float32).to(getattr(torch, dtype)).float().tolist()
        table[name] = [("inf" if value > 0 else "-inf") if math.isinf(value) else "nan" if math.isnan(value) else value
                       for value in back]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hipcc", default="hipcc", help="hipcc 的路径（默认在 PATH 里找）")
    parser.add_argument("--arch", default="gfx1201", help="目标架构（默认 gfx1201，RX 9070 XT）")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    # Triton 的编译缓存放进这次运行自己的目录：hg.isa 按缓存里记的源文件路径对行号，旧缓存指向的临时文件已经删了。
    cache = tempfile.TemporaryDirectory()
    os.environ["TRITON_CACHE_DIR"] = cache.name
    import torch
    import triton

    version = subprocess.run([args.hipcc, "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    hip_tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}",
                                                   clang and f"AMD clang {clang.group(1)}"])) + "）"
    hip_sources = {entry: notebook_cell("hip", "hip", f"__global__ void {entry}(") for entry in HIP_KERNELS}
    triton_source = notebook_cell("python", "triton", "def matmul_kernel(")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hip_rows, hip_lines, hip_wmma = {}, {}, {}
        for entry, block in HIP_KERNELS.items():
            isa = hip_isa(args.hipcc, args.arch, hip_sources[entry], entry, work)
            result = registers._occupancy(entry, isa, block, isa.info.get("lds") or 0)
            hip_rows[entry] = {"block": block} | resources(result)
            if entry in HIP_LINES:
                hip_lines[entry] = {name: line_ops(isa, marker) for name, marker in HIP_LINES[entry].items()}
                hip_wmma[entry] = first_text(isa, "v_wmma")
            print(f"HIP {entry}：VGPR {result.vgpr}，scratch {result.scratch} 字节，LDS {result.lds} 字节，"
                  f"住 {result.waves} 个")

        path = work / "matmul_kernel.py"  # Triton 从文件里读 kernel 的源码（hg.isa 按行号对源码）
        path.write_text("import triton\nimport triton.language as tl\n\n" + triton_source + "\n", encoding="utf-8")
        triton_rows, triton_lines = {}, {}
        layout, triton_wmma = None, None
        for name, config in TRITON_CONFIGS.items():
            compiled = triton_compile(path, args.arch, config["BM"], config["BN"], config["BK"], config["warps"],
                                      config["stages"])
            isa = assembly._from_triton(compiled)
            lds = (isa.info.get("lds") or 0) + int(getattr(compiled.metadata, "shared", 0) or 0)
            result = registers._occupancy("matmul_kernel", isa, config["warps"] * 32, lds)
            layouts = wmma_layouts(compiled.asm["ttgir"])
            triton_rows[name] = config | resources(result) | {"waveGrid": layouts["warps"]}
            triton_lines[name] = {key: line_ops(isa, marker) for key, marker in
                                  (("loadA", "a = tl.load"), ("loadB", "b = tl.load"), ("dot", "tl.dot"),
                                   ("store", "tl.store"))}
            if name == TRITON_ONE:
                layout = layouts
                triton_wmma = first_text(isa, "v_wmma")
            print(f"Triton {name}：VGPR {result.vgpr}，scratch {result.scratch} 字节，LDS {result.lds} 字节，"
                  f"住 {result.waves} 个，wave 排成 {layouts['warps']['m']} × {layouts['warps']['n']}")
        formats = {}
        for dtype, label in TRITON_FORMATS.items():
            compiled = triton_compile(path, args.arch, 64, 64, 32, 4, 1, dtype=dtype, out="fp32")
            isa = assembly._from_triton(compiled)
            ops = [o["op"] for o in line_ops(isa, "tl.dot")["ops"] if o["op"].startswith("v_wmma")]
            formats[label] = {"triton": dtype, "wmma": ops}
            print(f"Triton {label}（{dtype}）：{ops}")

    stores = stored_values()

    result = {
        "note": "由 scripts/course/matrix-samples.py 生成，不要手改。源码取自 notebooks/src/trial/gemm-matrix-cores.md；VGPR、"
                "scratch、LDS、占用率由 hello_gpu 的 hg.occupancy 读出，按源码一行一行的指令由 hg.isa 读出（同 Notebook）。"
                "条数是汇编里写了几条，不是执行了几次。Triton 版按真启动时的特化编译。stores 是 PyTorch 的 .to() 存数再读回来的"
                "样子。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}", "torch": f"PyTorch {torch.__version__}"},
        "sources": {"hip": {entry: text.splitlines() for entry, text in hip_sources.items()},
                    "triton": triton_source.splitlines()},
        "hip": {"rows": hip_rows, "lines": hip_lines, "wmma": hip_wmma},
        "triton": {"one": TRITON_ONE, "layout": layout, "wmma": triton_wmma, "rows": triton_rows, "lines": triton_lines,
                   "formats": formats},
        "stores": stores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")
    cache.cleanup()


if __name__ == "__main__":
    main()

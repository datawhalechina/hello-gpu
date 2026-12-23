"""3-5「访存进阶」关卡页的样例：把实验室 Notebook 里的 kernel 编成汇编，用 hg.widths 数出读写显存、读写 LDS 的指令
每条给每个 lane 几个字节、汇编里写了几条，存成 docs/trial/memory-advanced/samples.json。关卡页「一次读几个数」的交互、
Triton 路线「编译器替你做了哪些」那几段和挑战里的数都从这里读。

用法（要 hipcc 和 Triton；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/memory-samples.py --rocm-home /opt/rocm

- 源码直接从 notebooks/src/trial/memory-advanced.md 里取，和 Notebook 一字不差。
- HIP：add_loop、add4、columns（还有 SWIZZLE 换成 1 的一份，同 hg.variant）、naive，当成 %%hip 编好的 kernel 交给
  hg.widths：它照 hg.isa 的做法单独编一遍汇编（同样的头文件、#line、目标架构和选项），用的是 --rocm-home 里的 hipcc。
- Triton：照真启动时的特化编译（同 notebooks/common/tests/test_memory.py）：张量不超过 2 GB 时指针带 tt.pointer_range = 32；
  地址是 16 的倍数的指针、值是 16 的倍数的整数带 tt.divisibility = 16（triton/backends/compiler.py 的
  get_tensor_specialization、get_int_specialization）。add_loop 按 Notebook 动手第一段的三种实参各编一份：对齐、地址错开
  4 字节、长度不是 16 的倍数；另编一份 num_warps = 4 的（2-6 参考记录里的另一种配置）。转置按 Notebook 的几种块形状编。
- 每条指令几个字节、几条、LDS 字节、每个 lane 在路上的读：都用 hg.widths 算，和 Notebook 是同一份代码。转置 32 × 32
  那一份再用 isa.line("tl.store") 取出 tl.store 那一行编出的指令。

页面用的样例在参考机器上编（R-07），用的是参考运行里 hg.widths 用的同一个编译器。Notebook 改了这几个 kernel，或者参考机器
换了 ROCm、Triton 版本，就在参考机器上重新运行本脚本。
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import date
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/memory-advanced.md"
OUTPUT = ROOT / "docs/trial/memory-advanced/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)

#: HIP 版的 kernel：样例 id → （kernel 名、%%hip 的 --preset、要换的常数）。
HIP_KERNELS = {
    "add_loop": ("add_loop", "binary_f32", {}),
    "add4": ("add4", "binary_f32", {}),
    "columns": ("columns", "thread_out_f32", {}),
    "columns_swizzle": ("columns", "thread_out_f32", {"SWIZZLE": 1}),
    "naive": ("naive", "thread_out_f32", {}),
}
POINTERS = {"a_ptr", "b_ptr", "out_ptr"}
WHOLE = {"x_ptr", "out_ptr", "rows", "cols"}
#: Triton 版：样例 id → （kernel、constexpr、哪些参数是 16 的倍数、num_warps、页面上怎么叫它）。
TRITON_KERNELS = {
    "aligned": ("add_loop_kernel", {"BLOCK": 128}, POINTERS | {"n"}, 1, "对齐"),
    "shifted": ("add_loop_kernel", {"BLOCK": 128}, {"n"}, 1, "地址错开 4 字节"),
    "ragged": ("add_loop_kernel", {"BLOCK": 128}, POINTERS, 1, "长度不是 16 的倍数"),
    "four_warps": ("add_loop_kernel", {"BLOCK": 128}, POINTERS | {"n"}, 4, "num_warps = 4"),
    "naive": ("transpose_kernel", {"BM": 1, "BN": 1024}, WHOLE, 4, "naive：块 1 × 1024"),
    "tile32": ("transpose_kernel", {"BM": 32, "BN": 32}, WHOLE, 4, "块 32 × 32"),
    "tile64": ("transpose_kernel", {"BM": 64, "BN": 64}, WHOLE, 8, "块 64 × 64，num_warps = 8"),
}


def notebook_cell(lang: str, route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块（同 occupancy-samples.py）。"""
    for found, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if found == lang and f"route={route}" in info and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的 {lang} 代码块")


def triton_compile(fn, constexprs: dict, aligned: set, warps: int, arch: str):
    """照真启动时的特化编译（同 test_memory.py 的 build）：aligned 里的参数是 16 的倍数，张量不超过 2 GB。"""
    import triton
    from triton.backends.compiler import GPUTarget

    names = list(fn.arg_names)
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): found for name in names if name not in constexprs
             if (found := ([["tt.divisibility", 16]] if name in aligned else [])
                 + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else []))}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps})


def row(table, instructions, name: str) -> dict:
    """页面要的一行：hg.widths 打印的四格、每种指令（op、显存 / LDS、读 / 写、每个 lane 几个字节、几条）、LDS 字节、在路上的读。"""
    cells = table.loc[name]
    found = instructions[name]
    return {
        "cells": {label: str(cells[label]) for label in ("读显存", "写显存", "读 LDS", "写 LDS")},
        "instructions": [{"op": op, "space": space, "direction": direction, "bytes": int(size), "count": int(count)}
                         for op, space, direction, size, count in found[["op", "space", "direction", "bytes", "count"]]
                         .itertuples(index=False)],
        "ldsBytes": int(cells["LDS 字节"]),
        "inflight": int(cells["在路上的读"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rocm-home", required=True, help="ROCm 的目录（里面有 bin/hipcc）")
    parser.add_argument("--arch", default="gfx1201", help="目标架构（默认 gfx1201，RX 9070 XT）")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    import triton
    import triton.language as tl
    from torch.utils import cpp_extension

    import hello_gpu as hg
    from hello_gpu import registers
    from hello_gpu.hip import HIPKernel

    cpp_extension.ROCM_HOME = str(args.rocm_home)  # hg.widths 用 PyTorch 找到的 ROCm 里的 hipcc（同 %%hip）
    hipcc = Path(args.rocm_home) / "bin" / "hipcc"
    version = subprocess.run([str(hipcc), "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    hip_tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}",
                                                   clang and f"AMD clang {clang.group(1)}"])) + "）"

    hip_sources = {entry: notebook_cell("hip", "hip", f"__global__ void {entry}(")
                   for entry in {entry for entry, _, _ in HIP_KERNELS.values()}}
    triton_sources = {name: notebook_cell("python", "triton", f"def {name}(") for name in ("add_loop_kernel", "transpose_kernel")}

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        kernels = {}
        for key, (entry, preset, constants) in HIP_KERNELS.items():
            source = hip_sources[entry]
            for name, value in constants.items():
                source = registers._set_constant(source, name, value)
            config = {"preset": preset, "entry": entry, "architecture": args.arch, "grid_limit": None}
            kernels[key] = HIPKernel(entry, source, object(), key, work / key, 0.0, False, config)
        with contextlib.redirect_stdout(io.StringIO()):
            hip_result = hg.widths(kernels)
        hip_rows = {key: row(hip_result.table, hip_result.instructions, key) for key in kernels}

        # Triton 从文件里读 kernel 的源码（hg.isa 按行号对源码），两个 kernel 连同启动它们的函数放进一个模块
        path = work / "kernels.py"
        path.write_text("import triton\nimport triton.language as tl\n\n" + "\n\n".join(triton_sources.values()) + "\n",
                        encoding="utf-8")
        scope = {"triton": triton, "tl": tl}
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
        compiled = {key: triton_compile(scope[name], constexprs, aligned, warps, args.arch)
                    for key, (name, constexprs, aligned, warps, _) in TRITON_KERNELS.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            triton_result = hg.widths(compiled)
            store = triton_result.isas["tile32"].line("tl.store")
        triton_rows = {key: row(triton_result.table, triton_result.instructions, key)
                       | {"label": TRITON_KERNELS[key][4], "warps": TRITON_KERNELS[key][3],
                          "constexprs": TRITON_KERNELS[key][1]} for key in compiled}

    for route, rows in (("HIP", hip_rows), ("Triton", triton_rows)):
        for key, found in rows.items():
            cells = "；".join(f"{label} {value}" for label, value in found["cells"].items())
            print(f"{route} {key}：{cells}；LDS {found['ldsBytes']} 字节；在路上的读 {found['inflight']} 字节")

    result = {
        "note": "由 scripts/course/memory-samples.py 生成，不要手改。源码取自 notebooks/src/trial/memory-advanced.md；"
                "每条指令几个字节、几条、LDS 字节、在路上的读都由 hello_gpu 的 hg.widths 算出（同 Notebook）。"
                "Triton 版按真启动时的特化编译：对齐时指针和 n 带 tt.divisibility = 16。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}"},
        "sources": {"hip": {entry: text.splitlines() for entry, text in hip_sources.items()},
                    "triton": {name: text.splitlines() for name, text in triton_sources.items()}},
        "hip": hip_rows,
        "triton": triton_rows,
        "store": {"line": store.source.strip(), "ops": list(store.table["op"]), "text": list(store.table["text"])},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")


if __name__ == "__main__":
    main()

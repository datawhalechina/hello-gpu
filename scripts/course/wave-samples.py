"""3-6「wave 内协作」关卡页的样例：把实验室 Notebook 里的 kernel 编成汇编，用 hg.exchanges 数出 lane 之间换数的几类指令
（DPP、permlane、readlane、ds_bpermute 这类借 LDS 硬件换数的）和真的读写 LDS、等 LDS、barrier 各写了几条，再按源码一行一行
列出来，存成 docs/trial/wave-cooperation/samples.json。关卡页三段探索和挑战里的指令名、条数都从这里读。

用法（要 hipcc 和 Triton；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/wave-samples.py --rocm-home /opt/rocm

- 源码直接从 notebooks/src/trial/wave-cooperation.md 里取，和 Notebook 一字不差。
- HIP：exchange、lds_tree、wave_shfl、wave_dpp、scan_shfl、scan_dpp、naive，当成 %%hip 编好的 kernel 交给 hg.exchanges：
  它照 hg.isa 的做法单独编一遍汇编（同样的头文件、#line、目标架构和选项），用的是 --rocm-home 里的 hipcc。
- Triton：照真启动时的特化编译（同 notebooks/common/tests/test_waves.py）：指针的地址、整数参数都是 16 的倍数，张量不超过
  2 GB（指针带 tt.pointer_range = 32）。exchange_kernel 派 1 个 wave；sums_kernel（BLOCK = 256）派 1、2、4、8 个 wave；
  scan_kernel（BLOCK = 128）派 1、4 个 wave；rows_kernel 是挑战的 naive（BLOCK = 32，1 个 wave）。
- 每个 kernel 的名字同 Notebook 里交给 hg.exchanges 的名字（「LDS 树」「1 个 wave」……）。

页面用的样例在参考机器上编（R-07），用的是参考运行里 hg.exchanges 用的同一个编译器。Notebook 改了这几个 kernel，或者参考
机器换了 ROCm、Triton 版本，就在参考机器上重新运行本脚本。
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import date
import importlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/wave-cooperation.md"
OUTPUT = ROOT / "docs/trial/wave-cooperation/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)

#: HIP 版：样例 id → （kernel 名、%%hip 的 --preset、Notebook 里交给 hg.exchanges 的名字）。
HIP_KERNELS = {
    "exchange": ("exchange", "thread_out_f32", "exchange"),
    "lds_tree": ("lds_tree", "reduce_f32", "LDS 树"),
    "wave_shfl": ("wave_shfl", "reduce_f32", "__shfl_xor"),
    "wave_dpp": ("wave_dpp", "reduce_f32", "DPP"),
    "scan_shfl": ("scan_shfl", "rows_f32", "__shfl_up"),
    "scan_dpp": ("scan_dpp", "rows_f32", "DPP"),
    "naive": ("naive", "rows_f32", "naive"),
}
#: Triton 版：样例 id → （kernel、constexpr、num_warps、Notebook 里交给 hg.exchanges 的名字）。
TRITON_KERNELS = {
    "exchange": ("exchange_kernel", {}, 1, "exchange"),
    "sums_1": ("sums_kernel", {"BLOCK": 256}, 1, "1 个 wave"),
    "sums_2": ("sums_kernel", {"BLOCK": 256}, 2, "2 个 wave"),
    "sums_4": ("sums_kernel", {"BLOCK": 256}, 4, "4 个 wave"),
    "sums_8": ("sums_kernel", {"BLOCK": 256}, 8, "8 个 wave"),
    "scan_1": ("scan_kernel", {"BLOCK": 128}, 1, "1 个 wave"),
    "scan_4": ("scan_kernel", {"BLOCK": 128}, 4, "4 个 wave"),
    "naive": ("rows_kernel", {"BLOCK": 32}, 1, "naive"),
}
#: Triton 的几个代码单元（按 Notebook 的顺序放进一个模块：sums_kernel、scan_kernel、rows_kernel 都要用 add）。
TRITON_CELLS = ("def exchange_kernel(", "def add(", "def scan_kernel(", "def rows_kernel(")


def notebook_cell(lang: str, route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块（同 memory-samples.py）。"""
    for found, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if found == lang and f"route={route}" in info and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的 {lang} 代码块")


def triton_compile(fn, constexprs: dict, warps: int, arch: str):
    """照真启动时的特化编译（同 test_waves.py 的 build）：整数参数和指针的地址都是 16 的倍数，张量不超过 2 GB。"""
    import triton
    from triton.backends.compiler import GPUTarget

    names = list(fn.arg_names)
    signature = {name: ("*fp32" if name.endswith("_ptr") else "constexpr" if name in constexprs else "i32")
                 for name in names}
    attrs = {(names.index(name),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if name.endswith("_ptr") else [])
             for name in names if name not in constexprs}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps})


def sample(result, key: str, name: str) -> dict:
    """页面要的一个 kernel：每类几条（hg.exchanges 的表）、按源码一行一行的这几类指令（同一行里同样的指令合起来写几条，
    DPP 带取数方式）、汇编里一共几条指令。"""
    counts = {column: int(value) for column, value in result.table.loc[key].items()}
    found = result.instructions[key]
    isa = result.isas[key]
    lines = []
    for number in sorted(set(found["line"]), key=lambda value: (value == 0, value)):
        here = found[found["line"] == number]
        ops: dict[tuple[str, str, str], int] = {}
        for kind, op, control in zip(here["class"], here["op"], here["control"]):
            ops[(kind, op, control)] = ops.get((kind, op, control), 0) + 1
        lines.append({"line": int(number), "source": isa.source.get(number, "").strip() if number else "",
                      "ops": [{"class": kind, "op": op, "control": control, "count": count}
                              for (kind, op, control), count in ops.items()]})
    return {"name": name, "counts": counts, "lines": lines, "instructions": int(len(isa.table))}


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
    from hello_gpu.hip import HIPKernel

    cpp_extension.ROCM_HOME = str(args.rocm_home)  # hg.exchanges 用 PyTorch 找到的 ROCm 里的 hipcc（同 %%hip）
    hipcc = Path(args.rocm_home) / "bin" / "hipcc"
    version = subprocess.run([str(hipcc), "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    hip_tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}",
                                                   clang and f"AMD clang {clang.group(1)}"])) + "）"

    hip_sources = {entry: notebook_cell("hip", "hip", f"__global__ void {entry}(") for entry, _, _ in HIP_KERNELS.values()}
    triton_sources = [notebook_cell("python", "triton", marker) for marker in TRITON_CELLS]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        kernels = {}
        for key, (entry, preset, _) in HIP_KERNELS.items():
            config = {"preset": preset, "entry": entry, "architecture": args.arch, "grid_limit": None}
            kernels[key] = HIPKernel(entry, hip_sources[entry], object(), key, work / key, 0.0, False, config)
        with contextlib.redirect_stdout(io.StringIO()):
            hip_result = hg.exchanges(kernels)
        hip_rows = {key: sample(hip_result, key, HIP_KERNELS[key][2]) for key in kernels}

        # Triton 从文件里读 kernel 的源码（hg.isa 按行号对源码），几个代码单元按 Notebook 的顺序放进一个模块。要真的 import：
        # sums_kernel 这几个调用了另一个 @triton.jit 的 add，Triton 要按模块名找到它（exec 进字典里找不到）。
        path = work / "wave_kernels.py"
        path.write_text("import triton\nimport triton.language as tl\n\n" + "\n\n".join(triton_sources) + "\n",
                        encoding="utf-8")
        sys.path.insert(0, str(work))
        module = importlib.import_module("wave_kernels")
        compiled = {key: triton_compile(getattr(module, name), constexprs, warps, args.arch)
                    for key, (name, constexprs, warps, _) in TRITON_KERNELS.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            triton_result = hg.exchanges(compiled)
        triton_rows = {key: sample(triton_result, key, TRITON_KERNELS[key][3]) | {"warps": TRITON_KERNELS[key][2]}
                       for key in compiled}

    for route, rows in (("HIP", hip_rows), ("Triton", triton_rows)):
        for key, found in rows.items():
            counts = "，".join(f"{kind} {count}" for kind, count in found["counts"].items())
            print(f"{route} {key}（{found['name']}）：{counts}；一共 {found['instructions']} 条")

    result = {
        "note": "由 scripts/course/wave-samples.py 生成，不要手改。源码取自 notebooks/src/trial/wave-cooperation.md；"
                "每类指令几条、按源码一行一行的指令都由 hello_gpu 的 hg.exchanges 读出（同 Notebook）。条数是汇编里写了几条，"
                "不是执行了几次。Triton 版按真启动时的特化编译。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}"},
        "sources": {"hip": {entry: text.splitlines() for entry, text in hip_sources.items()},
                    "triton": [text.splitlines() for text in triton_sources]},
        "hip": hip_rows,
        "triton": triton_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")


if __name__ == "__main__":
    main()

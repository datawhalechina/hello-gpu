"""3-2「读懂 ISA」关卡页的样例：把实验室 Notebook 里的 vector add 和 add_loop 编成汇编，存成
docs/trial/read-isa/samples.json。关卡页的「源码与汇编对照」和「等数据」两个交互都读这份数据。

用法（要 hipcc 和 Triton；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/isa-samples.py --hipcc /opt/rocm/bin/hipcc

- 源码：直接从 notebooks/src/trial/read-isa.md 里取（HIP 版是 hip route=hip 代码块，Triton 版是带 @triton.jit 的
  代码块），和 Notebook 一字不差。行号是单元里的行号，和 Notebook 里 hg.isa 打印的一样。
- HIP：照 hg.isa 的做法单独编一遍：同样的头文件、#line、目标架构和选项（hello_gpu.assembly 的 _ISA_HEADER、
  _ISA_FLAGS，加上 %%hip 的 -O3 -std=c++17）。
- Triton：照真启动时的特化编译：指针 16 字节对齐，张量不超过 2 GB 时带 tt.pointer_range = 32（Triton 的 AMD 后端
  据此把读写编成 buffer 指令，见 triton/backends/amd/compiler.py 的 get_tensor_specialization），n 是 16 的倍数；
  BLOCK、num_warps 同 Notebook。
- 读汇编、分类、对行号、每条读几个字节、s_wait_loadcnt 等到几条：都用 hello_gpu.assembly 自己的函数，
  和 Notebook 里的 hg.isa 是同一份代码。

页面用的样例在参考机器上编（R-06），用的是参考运行里 hg.isa 用的同一个编译器。Notebook 改了这几段 kernel，或者参考机器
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
NOTEBOOK = ROOT / "notebooks/src/trial/read-isa.md"
OUTPUT = ROOT / "docs/trial/read-isa/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS  # noqa: E402

#: 页面用到的四段 kernel：样例 id → （路线、kernel 名、在源文件里认它的那一段文字、页面上的名字、编译参数）。
KERNELS = {
    "hip-vector-add": ("hip", "vector_add", "__global__ void vector_add(", "vector add（2-2）", {}),
    "hip-add-loop": ("hip", "add_loop", "__global__ void add_loop(", "add_loop（2-6）", {}),
    "triton-vector-add": ("triton", "add_kernel", "def add_kernel(", "vector add（2-2）", {"BLOCK": 1024, "num_warps": 4}),
    "triton-add-loop": ("triton", "add_loop_kernel", "def add_loop_kernel(", "add_loop（2-6）",
                        {"BLOCK": 32, "num_warps": 1}),
}
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def cell(route: str, marker: str) -> str:
    """Notebook 源文件里这条路线的、含有 marker 的那个代码块。"""
    for lang, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        if f"route={route}" in info and lang in ("hip", "python") and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route} 路线含有「{marker}」的代码块")


def row(op: str, text: str, line: int, kind: str) -> dict:
    """表里的一条指令：行号、类别、助记符、整条指令；向量读给每个 lane 读几个字节，s_wait_loadcnt 等到还剩几条。"""
    return {"line": line, "kind": kind, "op": op, "text": text,
            "reads": assembly._read_bytes(op, text), "keep": assembly._read_wait(op, text)}


def rows_of(isa) -> list[dict]:
    return [row(op, text, int(line), kind)
            for line, kind, op, text in zip(isa.table["line"], isa.table["kind"], isa.table["op"], isa.table["text"])]


def hip_sample(hipcc: str, arch: str, source: str, entry: str, work: Path) -> tuple[dict, str]:
    """照 hg.isa（_hip_assembly、_from_hip）把单元源码单独编成汇编，返回样例和编译命令。"""
    options = [f"--offload-arch={arch}", *assembly._ISA_FLAGS, *_FLAGS]
    path = work / f"{entry}.hip"
    path.write_text(assembly._ISA_HEADER + f'#line 1 "{assembly.HIP_FILE}"\n' + source + "\n", encoding="utf-8")
    output = work / f"{entry}.s"
    subprocess.run([hipcc, *options, "-o", str(output), str(path)], check=True, capture_output=True, text=True)
    mangled = re.compile(rf"_Z{len(entry)}{re.escape(entry)}\w*")
    function = assembly._parse_assembly(output.read_text(encoding="utf-8"),
                                        lambda name: name == entry or bool(mangled.fullmatch(name)), entry)
    users = {index for index, name in function.files.items() if Path(name).name == assembly.HIP_FILE}
    table = assembly._table(function, lambda file, line: line if file in users else 0)
    isa = assembly.Isa(entry, arch, "hip", table, dict(enumerate(source.splitlines(), 1)), function.info, "", "")
    return {"rows": rows_of(isa), "info": isa.info, "inflight": isa.inflight}, " ".join(["hipcc", *options])


def triton_sample(arch: str, source: str, name: str, params: dict, work: Path) -> tuple[dict, str]:
    """照真启动时的特化编译一个 @triton.jit kernel（单元源码单独放一个文件，行号就是单元里的行号）。"""
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    path = work / f"{name}.py"  # Triton 从文件里读 kernel 的源码
    path.write_text(source + "\n", encoding="utf-8")
    scope = {"triton": triton, "tl": tl}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    fn = scope[name]
    names = list(fn.arg_names)
    signature = {arg: "*fp32" for arg in names if arg.endswith("_ptr")} | {"n": "i32", "BLOCK": "constexpr"}
    attrs = {(names.index(arg),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if arg.endswith("_ptr") else [])
             for arg in signature if arg != "BLOCK"}
    compiled = triton.compile(
        triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={"BLOCK": params["BLOCK"]}, attrs=attrs),
        target=GPUTarget("hip", arch, 32), options={"num_warps": params["num_warps"]})
    isa = assembly._from_triton(compiled)
    stages = {}
    _, layouts = assembly._mlir_ops(isa.ir.get("ttgir", ""))
    for number in sorted(isa.source):  # hg.isa 认得的行：汇编里记到的第一行到最后一行
        with contextlib.redirect_stdout(io.StringIO()):
            found = isa.stages(number).stages
        if not any(found.values()):
            continue
        used = sorted({alias for body in found["ttgir"] for alias in re.findall(r"#([\w.]+)", body)})
        stages[str(number)] = {stage: found[stage] for stage in ("ttir", "ttgir", "llir")} | {
            "layouts": {alias: layouts[alias] for alias in used if alias in layouts}}
    command = (f"triton.compile（{arch}，wave32，num_warps={params['num_warps']}，BLOCK={params['BLOCK']}；"
               "指针带 tt.divisibility = 16、tt.pointer_range = 32，n 带 tt.divisibility = 16）")
    return {"rows": rows_of(isa), "info": isa.info, "inflight": isa.inflight, "stages": stages}, command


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
    samples = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for key, (route, name, marker, title, params) in KERNELS.items():
            source = cell(route, marker)
            if route == "hip":
                data, command = hip_sample(args.hipcc, args.arch, source, name, work)
            else:
                data, command = triton_sample(args.arch, source, name, params, work)
            samples[key] = {"route": route, "kernel": name, "title": title, "command": command,
                            "source": source.splitlines()} | data
            print(f"{key}: {len(data['rows'])} 条指令，同时在路上的读 {data['inflight']} 字节")
    result = {
        "note": "由 scripts/course/isa-samples.py 生成，不要手改。源码取自 notebooks/src/trial/read-isa.md；"
                "指令的类别、行号、每条读的字节数、s_wait_loadcnt 等到几条都由 hello_gpu.assembly 算出（同 hg.isa）。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}"},
        "samples": samples,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

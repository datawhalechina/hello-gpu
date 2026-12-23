"""3-9「Attention：在线 Softmax 与分块」关卡页的样例：在 CPU 上用 hg.online 把 Notebook 动手第一段走几遍，再把实验室
Notebook 里的 attention kernel 编成汇编，按源码一行一行列出几行关键的指令，用 hg.occupancy 的算法读出 VGPR、scratch、LDS。
存成 docs/trial/attention/samples.json，关卡页探索一的推进器核对用的表、探索二和三里的指令名、条数、寄存器都从这里读。

用法（要 hipcc、Triton 和 PyTorch；只编译、不启动 kernel，没有 GPU 也能跑）：

    python scripts/course/attention-samples.py --hipcc /opt/rocm/bin/hipcc

- 在线 softmax：Notebook 动手第一段的 step 和数据（torch.manual_seed(0) 以后在 CPU 上生成的 q、k、v，FP64），用 hg.online
  按一块 1、2、4、8、16 个 key 各走一遍，记下每块读完的 m、α、l、acc；再把 step 里的 acc * alpha 换成 acc、l * alpha 换成 l
  各走一遍（一块 4 个），记下 hg.online 指出的第一处不对。单测拿这些表核对页面上的推进器。
- HIP：row、tile16 和挑战 mine 的骨架，照 hg.isa 单独编一遍（同样的头文件、attention_f16 自带的 half8、float8、wmma、
  #line、目标架构和选项，加上 %%hip 的 -O3 -std=c++17），一组几个线程同 Notebook（64、32、64）。
- Triton：照真启动时的特化编译 row_kernel（BN = 64、一个 wave）和 tile_kernel 的两种配置（同 Notebook 的 configs，
  num_stages = 1），同 notebooks/common/tests/test_attention.py 的 build：指针 16 字节对齐、张量不超过 2 GB，N、L 是 16 的
  倍数。记下 TTGIR 里 WMMA 的布局（isTranspose）和权重进第二个 tl.dot 之前的那次 convert_layout。

页面用的样例在参考机器上编（R-08），编译器同参考运行。Notebook 改了这几个 kernel，或者参考机器换了 ROCm、Triton 版本，
就在参考机器上重新运行本脚本。
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import date
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/src/trial/attention.md"
OUTPUT = ROOT / "docs/trial/attention/samples.json"
sys.path.insert(0, str(ROOT / "notebooks/common/src"))

from hello_gpu import assembly, registers  # noqa: E402  (要先把 notebooks/common/src 放进 sys.path)
from hello_gpu.hip import _FLAGS, _HELPERS, _template  # noqa: E402

#: HIP 版的 kernel 和一组几个线程（Notebook 里 block=64、32；挑战 mine_block = 64）。
HIP_KERNELS = {"row": 64, "tile16": 32, "mine": 64}
#: 每个 kernel 要列的几行：名字 → 这一行源码里的一段文字（同 Notebook 里 isa.line(...) 的写法）。
HIP_LINES = {
    "row": {"scores": "float s = 0; for", "weights": "float mx = fmaxf(m, s * scale)", "values": "acc[d] = acc[d] * alpha"},
    "tile16": {"scores": "float8 s = {}", "max": "mx = fmaxf(mx, __shfl", "weights": "p[e] = expf",
               "values": "half8 vt", "store": "o[n * D"},
}
#: Triton 版：row_kernel 和动手第三段的两种块（同 Notebook 的 configs）。
TRITON_CONFIGS = {
    "row": {"kernel": "row_kernel", "BN": 64, "warps": 1},
    "16×16 · 1 个 wave": {"kernel": "tile_kernel", "BM": 16, "BN": 16, "warps": 1},
    "64×64 · 4 个 wave": {"kernel": "tile_kernel", "BM": 64, "BN": 64, "warps": 4},
}
TRITON_LINES = {
    "row_kernel": {"scores": "tl.sum(k * q", "max": "mx = tl.maximum", "weights": "alpha, p = tl.exp", "values": "l, acc, m"},
    "tile_kernel": {"scores": "tl.dot(q, tl.trans(k))", "max": "mx = tl.maximum", "weights": "p, alpha = tl.exp",
                    "values": "l, m, acc", "store": "tl.store"},
}
#: hg.online 走几遍：一块几个 key。
ONLINE_BLOCKS = [1, 2, 4, 8, 16]
#: 把 step 改错的两种写法：名字 → (原文, 改成)。
ONLINE_BUGS = {"acc": ("acc * alpha + p @ v", "acc + p @ v"), "l": ("l * alpha + p.sum()", "l + p.sum()")}
ONLINE_BUG_BLOCK = 4
FENCE = re.compile(r"^```(\w+)([^\n]*)\n(.*?)^```\s*$", re.M | re.S)


def notebook_cell(lang: str, route: str | None, marker: str) -> str:
    """Notebook 源文件里这条路线（None：两版共用、没写 route）的、含有 marker 的那个代码块。"""
    for found, info, body in FENCE.findall(NOTEBOOK.read_text(encoding="utf-8")):
        shared = "route=" not in info
        if found == lang and (shared if route is None else f"route={route}" in info) and marker in body:
            return body.rstrip("\n")
    raise SystemExit(f"{NOTEBOOK} 里没有找到 {route or '共用'} 的、含有「{marker}」的 {lang} 代码块")


def online_walks() -> dict:
    """Notebook 动手第一段：同样的种子、同样的数据和 step，hg.online 按几种块走一遍；再把 step 改错走一遍。"""
    import torch

    import hello_gpu as hg

    step_source = notebook_cell("python", None, "def step(")
    data_source = notebook_cell("python", None, "walk = hg.online(")
    data_lines = [line for line in data_source.splitlines() if not line.startswith("walk = ")]
    torch.manual_seed(0)  # 同 Notebook 的「准备」：hg.check_env()、hg.device_card() 不用 PyTorch 的全局随机数
    space = {"torch": torch}
    exec("\n".join(data_lines), space)
    q, k, v = space["q"], space["k"], space["v"]

    def build(source: str):
        scope = {"torch": torch}
        exec(source, scope)
        return scope["step"]

    def walk(step, block: int) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            result = hg.online(step, q, k, v, block=block)
        rows = []
        for row in result.table.to_dict("records"):
            rows.append({"keys": row["keys"], "block_max": row["block_max"], "m": row["m"],
                         "alpha": None if math.isnan(row["alpha"]) else row["alpha"], "l": row["l"], "acc": row["acc"],
                         "ok": bool(row["ok"])})
        return {"rows": rows, "out": result.out.tolist(), "error": result.error, "problem": result.problem}

    step = build(step_source)
    walks = {str(block): walk(step, block) for block in ONLINE_BLOCKS}
    bugs = {}
    for name, (old, new) in ONLINE_BUGS.items():
        if old not in step_source:
            raise SystemExit(f"step 里没有「{old}」：Notebook 改了，ONLINE_BUGS 跟着改")
        bugs[name] = walk(build(step_source.replace(old, new)), ONLINE_BUG_BLOCK) | {"block": ONLINE_BUG_BLOCK}
    return {"q": q.tolist(), "k": k.tolist(), "v": v.tolist(), "walks": walks, "bugs": bugs,
            "sources": {"step": step_source.splitlines(), "data": data_lines}}


def hip_isa(hipcc: str, arch: str, source: str, entry: str, work: Path) -> assembly.Isa:
    """照 hg.isa（_hip_assembly、_from_hip）把源码单独编成汇编，带上 attention_f16 自带的类型和 wmma，读成 Isa。"""
    helpers = "".join(_template(name) for name in _HELPERS.get("attention_f16", ()))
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


def triton_compile(path: Path, name: str, arch: str, constexprs: dict, warps: int):
    """照真启动时的特化编译（同 test_attention.py 的 build）：指针的地址是 16 的倍数，N、L 当 16 的倍数，scale 是 FP32。"""
    import triton
    from triton.backends.compiler import GPUTarget

    scope: dict = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), scope)
    fn = scope[name]
    names = list(fn.arg_names)
    signature = {arg: "constexpr" if arg in constexprs else "*fp16" if arg.endswith("_ptr") else
                 "fp32" if arg == "scale" else "i32" for arg in names}
    attrs = {(names.index(arg),): [["tt.divisibility", 16]] + ([["tt.pointer_range", 32]] if arg.endswith("_ptr") else [])
             for arg in names if arg not in constexprs and arg != "scale"}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton.compile(source, target=GPUTarget("hip", arch, 32), options={"num_warps": warps, "num_stages": 1})


def resources(result: registers.Occupancy) -> dict:
    """页面要的资源：VGPR、scratch 字节、编出来的 LDS、hg.occupancy 的占用率（一条 SIMD 住几个 wave）。"""
    return {"vgpr": result.vgpr, "scratch": result.scratch, "lds": result.lds, "waves": result.waves}


def line_ops(isa: assembly.Isa, marker: str) -> dict:
    """含有 marker 的第一行源码编出的指令：一共几条，每种几条，按第一次出现的顺序（hg.isa 的 isa.line(marker)）。"""
    number = isa._number(marker)
    rows = isa.table[isa.table["line"] == number]
    ops: dict[str, int] = {}
    for op in rows["op"]:
        ops[op] = ops.get(op, 0) + 1
    return {"line": int(number), "source": isa.source.get(number, "").strip(), "total": int(len(rows)),
            "ops": [{"op": op, "count": count} for op, count in ops.items()]}


def stores(isa: assembly.Isa, marker: str) -> dict:
    """往显存写的指令一共几条、几条在写 O 的那一行（循环里不写显存时两个数一样）。"""
    number = isa._number(marker)
    writes = isa.table["op"].str.startswith(("global_store", "buffer_store"))
    return {"all": int(writes.sum()), "line": int((writes & (isa.table["line"] == number)).sum())}


def wmma_layout(ttgir: str) -> dict:
    """TTGIR 里 tl.dot 用的 #ttg.amd_wmma 布局（原文、version、isTranspose），和权重 P 进第二个 tl.dot 之前的
    convert_layout：从累加的布局（#mma）换成第一个操作数的布局（dot_op opIdx = 0）。"""
    found = re.search(r"^#(\w+) = (#ttg\.amd_wmma<.*>)\s*$", ttgir, re.M)
    if not found:
        raise SystemExit("TTGIR 里没有 #ttg.amd_wmma 布局")
    alias, text = found.groups()
    version = re.search(r"version = (\d+)", text)
    convert = re.search(rf"ttg\.convert_layout %\w+ : tensor<(\w+), #{alias}> -> "
                        rf"tensor<\w+, #ttg\.dot_op<\{{opIdx = (\d), parent = #{alias}, kWidth = (\d+)\}}>>", ttgir)
    return {"text": text, "version": int(version.group(1)) if version else None,
            "isTranspose": "isTranspose = true" in text,
            "convert": None if convert is None else {"type": convert.group(1), "opIdx": int(convert.group(2)),
                                                     "kWidth": int(convert.group(3))}}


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

    online = online_walks()
    print(f"hg.online：一块 {ONLINE_BLOCKS} 个 key 各走一遍；改错的 step：" +
          "；".join(f"{name} → {walk['problem']}" for name, walk in online["bugs"].items()))

    version = subprocess.run([args.hipcc, "--version"], capture_output=True, text=True).stdout
    hip = re.search(r"^HIP version: (\S+)", version, re.M)
    clang = re.search(r"^AMD clang version (\S+)", version, re.M)
    hip_tool = "hipcc（" + "，".join(filter(None, [hip and f"HIP {hip.group(1)}",
                                                   clang and f"AMD clang {clang.group(1)}"])) + "）"
    hip_sources = {entry: notebook_cell("hip", "hip", f"__global__ void {entry}(") for entry in HIP_KERNELS}
    triton_sources = {name: notebook_cell("python", "triton", f"def {name}(") for name in ("row_kernel", "tile_kernel")}

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        hip_rows, hip_lines, hip_stores = {}, {}, {}
        for entry, block in HIP_KERNELS.items():
            isa = hip_isa(args.hipcc, args.arch, hip_sources[entry], entry, work)
            result = registers._occupancy(entry, isa, block, isa.info.get("lds") or 0)
            wmma = int(isa.table["op"].str.startswith("v_wmma").sum())
            hip_rows[entry] = {"block": block, "wmma": wmma} | resources(result)
            if entry in HIP_LINES:
                hip_lines[entry] = {name: line_ops(isa, marker) for name, marker in HIP_LINES[entry].items()}
                hip_stores[entry] = stores(isa, "o[n * D" if entry == "tile16" else "o[d] = acc[d] / l")
            print(f"HIP {entry}：VGPR {result.vgpr}，scratch {result.scratch} 字节，LDS {result.lds} 字节，"
                  f"住 {result.waves} 个，WMMA {wmma} 条")

        path = work / "kernels.py"  # Triton 从文件里读 kernel 的源码（hg.isa 按行号对源码）
        path.write_text("import triton\nimport triton.language as tl\n\n" + "\n\n".join(triton_sources.values()) + "\n",
                        encoding="utf-8")
        triton_rows, triton_lines, layout = {}, {}, None
        for name, config in TRITON_CONFIGS.items():
            kernel = config["kernel"]
            constexprs = {"D": 64, "BN": config["BN"]} | ({"BM": config["BM"]} if "BM" in config else {})
            compiled = triton_compile(path, kernel, args.arch, constexprs, config["warps"])
            isa = assembly._from_triton(compiled)
            lds = (isa.info.get("lds") or 0) + int(getattr(compiled.metadata, "shared", 0) or 0)
            result = registers._occupancy(kernel, isa, config["warps"] * 32, lds)
            wmma = int(isa.table["op"].str.startswith("v_wmma").sum())
            triton_rows[name] = config | {"wmma": wmma} | resources(result)
            triton_lines[name] = {key: line_ops(isa, marker) for key, marker in TRITON_LINES[kernel].items()}
            if name == "64×64 · 4 个 wave":
                layout = wmma_layout(compiled.asm["ttgir"])
            print(f"Triton {name}：VGPR {result.vgpr}，scratch {result.scratch} 字节，LDS {result.lds} 字节，"
                  f"住 {result.waves} 个，WMMA {wmma} 条")
        print(f"Triton 的 WMMA 布局：{layout}")

    result = {
        "note": "由 scripts/course/attention-samples.py 生成，不要手改。online 是 Notebook 动手第一段的数据和 hg.online 的表"
                "（CPU、FP64）。kernel 的源码取自 notebooks/src/trial/attention.md；VGPR、scratch、LDS、占用率由 hello_gpu 的 "
                "hg.occupancy 读出，按源码一行一行的指令由 hg.isa 读出（同 Notebook）。条数是汇编里写了几条，不是执行了几次。"
                "Triton 版按真启动时的特化编译。",
        "arch": args.arch,
        "date": date.today().isoformat(),
        "tools": {"hip": hip_tool, "triton": f"Triton {triton.__version__}", "torch": f"PyTorch {torch.__version__}"},
        "sources": {"hip": {entry: text.splitlines() for entry, text in hip_sources.items()},
                    "triton": {name: text.splitlines() for name, text in triton_sources.items()}},
        "online": online,
        "hip": {"rows": hip_rows, "lines": hip_lines, "stores": hip_stores},
        "triton": {"rows": triton_rows, "lines": triton_lines, "layout": layout},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"写入 {args.output}")
    cache.cleanup()


if __name__ == "__main__":
    main()

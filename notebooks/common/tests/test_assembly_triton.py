"""hg.isa（3-2 读懂 ISA）的 Triton 版：用 Triton 自己的编译器为 gfx1201 真编一遍（不启动 kernel，不要 GPU）。

编译放在子进程里：这个进程不 import triton。别的单测（2-12、Boss）在这个进程里用 Triton 的解释器
（TRITON_INTERPRET=1），import triton 时没设它，triton.language 里的库函数就成了真编译的版本，解释器调用不了。
没装 Triton 时跳过。编译器换了版本，指令可能不同；这里只查读汇编要靠的几件事，和挑战（Triton 版）的前提。
"""

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="没有装 Triton")

#: 子进程运行的脚本：编译下面三个 kernel，用 hg.isa 读，最后一行打印 RESULT 和 JSON。
SCRIPT = '''\
import inspect
import json

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

import hello_gpu as hg


@triton.jit
def add_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask)
    y = tl.load(b_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def add_loop(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(a_ptr + offsets, mask=mask)
        y = tl.load(b_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def sigmoid_sum(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)
    total = tl.sum(tl.sigmoid(x), axis=0)
    tl.store(out_ptr, total)


def build(fn, block, num_warps=4):
    """像真启动时一样特化：指针按 16 字节对齐，n 是 16 的倍数。"""
    names = list(fn.arg_names)
    signature = {name: "*fp32" for name in names if name.endswith("_ptr")} | {"n": "i32", "BLOCK": "constexpr"}
    aligned = {(names.index(name),): [["tt.divisibility", 16]] for name in signature if name != "BLOCK"}
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={"BLOCK": block}, attrs=aligned)
    return triton.compile(source, target=GPUTarget("hip", "gfx1201", 32), options={"num_warps": num_warps})


add = hg.isa(build(add_kernel, 1024))
load = add.line("x = tl.load")
stages = add.stages("x = tl.load")
library = hg.isa(build(sigmoid_sum, 256), listing=False)
lines, start = inspect.getsourcelines(sigmoid_sum.fn)
total = library.line("tl.sum")
small = hg.isa(build(add_loop, 32, num_warps=1), listing=False)
large = hg.isa(build(add_loop, 128, num_warps=1), listing=False)
print("RESULT " + json.dumps({
    "add": {"name": add.name, "arch": add.arch, "route": add.route, "load": list(load.table["text"]),
            "stages": stages.stages},
    "library": {"lines": sorted(int(line) for line in set(library.table["line"]) - {0}),
                "span": [start, start + len(lines) - 1],
                "sum_valu": int(total.table["kind"].eq("向量运算").sum())},
    "inflight": [small.inflight, large.inflight],
}, ensure_ascii=False))
'''


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    script = tmp_path_factory.mktemp("triton") / "kernels.py"  # Triton 要从文件里读 kernel 的源码
    script.write_text(SCRIPT, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SOURCE), env.get("PYTHONPATH")]))
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    result = next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))
    return json.loads(result.removeprefix("RESULT "))


def test_triton_isa_follows_one_line_through_every_stage(compiled):
    add = compiled["add"]
    assert (add["name"], add["arch"], add["route"]) == ("add_kernel", "gfx1201", "triton")
    assert any(re.match(r"(global|buffer)_load", text) for text in add["load"])
    stages = add["stages"]
    assert any("tt.load" in op for op in stages["ttir"])
    assert any("tt.load" in op and "#blocked" in op for op in stages["ttgir"])
    assert any(re.search(r"= load <\d+ x float>", op) for op in stages["llir"])
    assert stages["amdgcn"] == add["load"]


def test_triton_library_code_counts_on_the_line_that_calls_it(compiled):
    library = compiled["library"]
    first, last = library["span"]
    assert all(first <= line <= last for line in library["lines"])  # 没有记到库函数的文件里去
    assert library["sum_valu"] > 0  # tl.sigmoid、tl.sum 内联进来的指令记在调用它们的这一行


def test_triton_block_sets_the_bytes_each_wave_waits_for(compiled):
    # 挑战（Triton 版）的前提：一个 program 一个 wave 时，BLOCK 从 32 换成 128，每个 lane 同时在路上的读多 4 倍
    small, large = compiled["inflight"]
    assert small > 0 and large == 4 * small

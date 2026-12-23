"""3-12 复测 GEAK 的交付：hello_gpu.geak.reproduce 把这个文件拷进工作目录，在容器里运行。

    python3 geak_measure.py --start <起点的任务目录> --final <打上 final_patch.diff 的任务目录> --out result.json \
        [--pairs 30] [--inner 20] [--device cuda]

两份任务目录在这一个进程里各自加载（各自的 knn_wrapper.knn、各自的扩展编译目录）。用例同 GEAK v4.3.0 的
examples/tasks/knn/scripts/task_runner.py：5 个形状（B, N, M, k），每个 3 种用法（标准、转置、自己查自己），种子是
42 + 形状序号。先在这 15 个用例上和 CPU 的参考答案比（返回的 k 个点到查询点的距离，排好序以后和最近的 k 个距离一致），
两边都对的用例再交替配对计时：每一对里起点、最终版本各连跑 inner 遍取平均，第奇数对先跑起点，第偶数对先跑最终版本。
用自己的协议，不用 GEAK 改过的计时脚本。只依赖标准库和 torch（容器镜像里有），不 import hello_gpu。
--device cpu 只给单测用：CPU 上的耗时没有意义。
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

#: GEAK v4.3.0 examples/tasks/knn/scripts/task_runner.py 的 TEST_SHAPES：(B, N, M, k)。
SHAPES = ((2, 64, 16, 3), (4, 256, 64, 5), (8, 1024, 128, 5), (2, 2048, 256, 10), (4, 512, 512, 3))
#: 同一个文件 run_performance 的三种用法。
LAYOUTS = ("standard", "transposed", "self_query")
_LOCAL_MODULES = ("knn_wrapper", "kernel_loader")


def load(tree: Path):
    """在这个进程里加载一份任务目录的 knn：进到它的目录（kernel_loader 用相对路径找源码），扩展编译到它自己的目录，
    重新导入 knn_wrapper。两份目录的模块名相同，导入前后都从 sys.modules 里拿掉。"""
    tree = tree.resolve()
    os.chdir(tree)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(tree / ".torch_extensions")
    for name in _LOCAL_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(tree))
    importlib.invalidate_caches()
    try:
        return importlib.import_module("knn_wrapper").knn
    finally:
        sys.path.remove(str(tree))
        for name in _LOCAL_MODULES:
            sys.modules.pop(name, None)


def cases(device: str, extra=()):
    """用例：（名字，形状，用法，k，调用 knn 的参数，查询点，被查的点，只校验不计时）。先是官方的 5 个形状 × 3 种用法，
    种子 42 + 形状序号；再是 extra 里加的形状（只校验），种子 1000 + 序号。"""
    import torch

    shapes = [(f"shape_{index}", shape, 42 + index, False) for index, shape in enumerate(SHAPES)]
    shapes += [(f"extra_{index}", tuple(shape), 1000 + index, True) for index, shape in enumerate(extra)]
    for prefix, shape, seed, only_check in shapes:
        batch, points, queries, k = shape
        torch.manual_seed(seed)
        xyz = torch.randn(batch, points, 3, device=device, dtype=torch.float32)
        center = torch.randn(batch, queries, 3, device=device, dtype=torch.float32)
        xyz_t, center_t = xyz.transpose(1, 2).contiguous(), center.transpose(1, 2).contiguous()
        yield f"{prefix}_standard", shape, "standard", k, (k, xyz, center), center, xyz, only_check
        yield f"{prefix}_transposed", shape, "transposed", k, (k, xyz_t, center_t, True), center, xyz, only_check
        yield f"{prefix}_self_query", shape, "self_query", k, (k, xyz, xyz), xyz, xyz, only_check


def check(idx, query, points, k: int) -> str | None:
    """knn 交回的下标 (B, k, M) 对不对：形状、下标范围、每个查询点的 k 个下标不重复，它们到查询点的距离排好序以后和真正
    最近的 k 个距离一致（双精度算，相对误差 1e-5 以内；距离几乎一样的两个点谁先谁后都算对）。对就交回 None。"""
    import torch

    batch, queries, count = query.shape[0], query.shape[1], points.shape[1]
    if not isinstance(idx, torch.Tensor):
        return f"交回的不是 Tensor，是 {type(idx).__name__}"
    if tuple(idx.shape) != (batch, k, queries):
        return f"输出的形状是 {tuple(idx.shape)}，应该是 {(batch, k, queries)}"
    idx = idx.detach().cpu().long().transpose(1, 2)
    if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= count):
        return f"下标越界：最小 {int(idx.min())}，最大 {int(idx.max())}，点只有 {count} 个"
    ordered = idx.sort(dim=2).values
    if k > 1 and bool((ordered[:, :, 1:] == ordered[:, :, :-1]).any()):
        return "同一个查询点的 k 个下标里有重复的"
    dist = torch.cdist(query.detach().cpu().double(), points.detach().cpu().double())
    want = dist.topk(k, dim=2, largest=False).values.sort(dim=2).values
    got = dist.gather(2, idx).sort(dim=2).values
    close = torch.isclose(got, want, rtol=1e-5, atol=1e-9)
    if not bool(close.all()):
        b, m, j = (int(value) for value in (~close).nonzero()[0])
        return f"第 {b} 批第 {m} 个查询点：第 {j + 1} 近的距离应该是 {float(want[b, m, j]):.6g}，交回的点是 {float(got[b, m, j]):.6g}"
    return None


def timed(fn, inner: int, device: str) -> float:
    """连跑 inner 遍，交回每遍的平均毫秒数：GPU 上用事件计时，CPU 上用 perf_counter。"""
    if device == "cuda":
        import torch

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / inner
    begin = time.perf_counter()
    for _ in range(inner):
        fn()
    return (time.perf_counter() - begin) * 1e3 / inner


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _first_line(error: BaseException) -> str:
    return (str(error).strip().splitlines() or [""])[0][:200]


def measure(start, final, *, pairs: int, inner: int, device: str, extra=()) -> list[dict]:
    """逐个用例：两边先校验，都对了再交替配对计时 pairs 对；extra 里加的形状只校验。"""
    import torch

    rows = []
    for name, shape, layout, k, arguments, query, points, only_check in cases(device, extra):
        row = {"name": name, "B": shape[0], "N": shape[1], "M": shape[2], "k": k, "layout": layout, "extra": only_check,
               "start_ok": False, "final_ok": False, "problem": None, "start_ms": None, "final_ms": None}
        calls = {}
        for side, fn in (("start", start), ("final", final)):
            def call(fn=fn):
                return fn(*arguments)
            try:
                problem = check(call(), query, points, k)
            except Exception as error:  # 一边出错只算这个用例没过
                problem = f"运行出错：{type(error).__name__}: {_first_line(error)}"
            row[f"{side}_ok"] = problem is None
            if problem is not None and row["problem"] is None:
                row["problem"] = ("起点：" if side == "start" else "最终版本：") + problem
            calls[side] = call
        if row["start_ok"] and row["final_ok"] and not only_check:
            for _ in range(3):  # 预热：两边各跑几遍，编译、分配都在计时之前做完
                calls["start"]()
                calls["final"]()
            if device == "cuda":
                torch.cuda.synchronize()
            samples = {"start": [], "final": []}
            for pair in range(pairs):
                for side in (("start", "final") if pair % 2 == 0 else ("final", "start")):
                    samples[side].append(timed(calls[side], inner, device))
            for side, values in samples.items():
                row[f"{side}_ms"] = statistics.median(values)
                row[f"{side}_p10"] = quantile(values, 0.1)
                row[f"{side}_p90"] = quantile(values, 0.9)
        rows.append(row)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="3-12：复测 GEAK 交出的 knn")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--inner", type=int, default=20)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--extra", action="append", default=[], metavar="B,N,M,k",
                        help="再加一个只校验、不计时的形状，可以写多次")
    args = parser.parse_args(argv)
    out, trees = args.out.resolve(), {"start": args.start.resolve(), "final": args.final.resolve()}  # load() 会换工作目录
    extra = [tuple(int(part) for part in item.split(",")) for item in args.extra]
    if any(len(shape) != 4 or min(shape) < 1 or shape[3] > shape[1] for shape in extra):
        parser.error("--extra 要写成 B,N,M,k：四个正整数，k 不超过 N")
    report = {"version": 1, "pairs": args.pairs, "inner": args.inner, "cases": [], "error": None}
    try:
        import torch

        report["torch"], report["hip"] = torch.__version__, getattr(torch.version, "hip", None)
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch 看不到 GPU")
            props = torch.cuda.get_device_properties(0)
            report["device"] = {"name": str(props.name).strip(), "gfx": str(getattr(props, "gcnArchName", "")).split(":")[0]}
        else:
            report["device"] = {"name": "CPU（只给单测用）", "gfx": None}
        loaded = {}
        for side, tree in trees.items():
            try:
                loaded[side] = load(tree)
            except Exception as error:
                label = "起点" if side == "start" else "GEAK 的最终版本"
                raise RuntimeError(f"{label}加载失败（编译或导入 knn_wrapper）：{type(error).__name__}: "
                                   f"{str(error).strip()[:300]}") from error
        report["cases"] = measure(loaded["start"], loaded["final"], pairs=args.pairs, inner=args.inner,
                                  device=args.device, extra=extra)
    except Exception as error:  # 交给 hello_gpu 打印，不在这里退出非零
        report["error"] = str(error)
        traceback.print_exc()
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""没有实验室 Notebook 的页面用的真卡数据：新手村、浅层副本，还有 3-1 和副本 SpMV 里的缓存延迟，存成 docs/course/real-card.json。

用法（要 ROCm 和 RX 9070 XT；一共要几分钟，运行时别让别的程序用这块卡）：

    python scripts/course/real-card-samples.py --collector <署名>

- 测的程序是同目录的 real-card-samples.hip：kernel 照关卡页的写法，数据换大，让时间花在 kernel 里。算完都核对结果，不对就停。
- 计时：hipEvent 记 GPU 上的耗时；launch、first 两组用 CPU 的 steady_clock。每一项先连着跑一阵，等核心和显存的频率升上去，
  再测。整套在两个新进程里各跑一遍（first 每次一个新进程，20 次），原始样本都收进 JSON。
- 显存延迟是一个线程顺着随机排好的链一步一步读，读到上一个才知道下一个在哪；包含算地址和地址翻译的时间。
- transpose、spmv 会受「前面有没有大量读写显存」影响，所以两种预热各测 3 种显存位置：before = memory / alu。
- 驱动报的缓存行大小、wave 名额读自 /sys/class/kfd。
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_suffix(".hip")
OUTPUT = ROOT / "docs/course/real-card.json"
GROUPS = ("launch", "hist", "scan", "transpose", "agent", "boss", "latency", "line", "spmv")
FIRST_RUNS = 20


def run(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def driver_facts() -> dict:
    for node in sorted(Path("/sys/class/kfd/kfd/topology/nodes").iterdir()):
        props = dict(line.split() for line in (node / "properties").read_text().splitlines())
        if int(props["simd_count"]) == 0:
            continue
        caches = set()
        for cache in (node / "caches").iterdir():
            c = dict(line.split()[:2] for line in (cache / "properties").read_text().splitlines() if line.strip())
            if int(c["cache_line_size"]):
                caches.add((int(c["level"]), int(c["size"]), int(c["cache_line_size"])))
        return {"max_waves_per_simd": int(props["max_waves_per_simd"]),
                "caches": [{"level": a, "kb": b, "line_bytes": c} for a, b, c in sorted(caches)]}
    raise SystemExit("找不到 GPU")


def environment(hipcc: str) -> dict:
    info = run("rocminfo")
    gpu = info[info.index("gfx"):]
    os_release = dict(re.findall(r'^(\w+)="?(.*?)"?$', Path("/etc/os-release").read_text(), re.M))
    cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text()).group(1)
    return {"device": re.search(r"Marketing Name:\s*(.+?)\s*\n", gpu).group(1), "gfx": re.match(r"gfx\w+", gpu).group(0),
            "hip": re.search(r"HIP version:\s*(\S+)", run(hipcc, "--version")).group(1),
            "os": os_release["PRETTY_NAME"], "kernel": platform.release(), "cpu": cpu}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collector", required=True)
    parser.add_argument("--rocm", required=True, help="ROCm 的版本号，例如 10.0.0")
    parser.add_argument("--hipcc", default="hipcc")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    env = environment(options.hipcc)
    with tempfile.TemporaryDirectory() as folder:
        exe = os.path.join(folder, "samples")
        subprocess.run([options.hipcc, "-O3", "-std=c++17", f"--offload-arch={env['gfx']}", "-Wno-unused-result",
                        "-Wno-unused-value", str(SOURCE), "-o", exe], check=True)
        series: dict[str, dict] = {}
        for process, group in [(p, "first") for p in range(FIRST_RUNS)] + [(p, g) for p in range(2) for g in GROUPS]:
            for line in run(exe, group).splitlines():
                item = json.loads(line)
                ms = item.pop("ms")
                key = json.dumps({k: v for k, v in item.items() if k not in ("wrong_groups", "init_ms")}, sort_keys=True)
                kept = series.setdefault(key, {**item, "runs": []})
                kept["runs"].append([float(f"{x:.5g}") for x in ms])
                for name in ("wrong_groups", "init_ms"):
                    if name in item:
                        kept[name] = [*(kept[name] if len(kept["runs"]) > 1 else []), item[name]]
    data = {"note": "scripts/course/real-card-samples.py 生成，不要手改。runs 是每个新进程里的原始耗时（毫秒）。",
            "date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(), "collector": options.collector,
            "environment": {**env, "rocm": options.rocm}, "driver": driver_facts(), "series": list(series.values())}
    head = json.dumps({k: v for k, v in data.items() if k != "series"}, ensure_ascii=False, indent=2)[:-2]
    rows = ",\n".join("    " + json.dumps(s, ensure_ascii=False, separators=(",", ":")) for s in data["series"])
    options.output.write_text(f'{head},\n  "series": [\n{rows}\n  ]\n}}\n', encoding="utf-8")
    for s in data["series"]:
        if s["group"] != "agent" and s["runs"][0]:
            print({k: v for k, v in s.items() if k != "runs" and k != "init_ms"}, [f"{statistics.median(r):.4g}" for r in s["runs"][:2]])


if __name__ == "__main__":
    main()

"""Notebook views and single steps over Part 3's authoritative evaluator, the 2-12 toolbox and the 2-13 loop.

The learner owns the kernel and the loop. This module owns file bookkeeping,
small views, and replayable observations. It never invents timings or provides
an alternative acceptance rule. Online models are used only by ``run_online``,
``run_agent`` and ``run_loop``.

``Lab`` wraps Part 3's Triton-only evaluator (chapters 15–17). ``Toolbox`` is the
forge stage 2-12 toolbox: compile, check, bench and analyze one source of the
reader's route (HIP or Triton) in a fresh process, returning structured reasons.
Its task is one operator of ``_OPS``: 2-12 and 2-13 use the fused bias + GELU, the
forge Boss (``hello_gpu.boss``) also softmax and RMSNorm, and adds the ``report``
worker tool that checks two sources and times them against torch in one process;
the trial Boss (``hello_gpu.trialboss``) adds ``trial_report``, which also swaps
them into a model and times the forward pass.
``Loop`` is the forge stage 2-13 loop around that toolbox: it checks each
candidate on every shape, times it against the incumbent in interleaved pairs,
accepts it only when the median paired gain clears the same-source noise band,
and stops at the roof, after ``patience`` misses or after ``budget`` candidates.
``hello_gpu.multiagent`` (trial stage 3-11) splits that single agent into roles
around the same toolbox and reuses the paired evidence and the final re-measure.
Importing this module never imports torch.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import difflib
import hashlib
import html
import importlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from .paths import artifact_root


def _part_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        part = parent / "code" / "part3-agent"
        if (part / "kernel_optimize" / "tools.py").is_file():
            return part
    raise RuntimeError("找不到 Part 3 评测代码。请保留仓库的 notebooks/ 和 code/part3-agent/ 目录。")


def _backend():
    part = str(_part_root())
    if part not in sys.path:
        sys.path.insert(0, part)
    return importlib.import_module("kernel_optimize.tools")


def __getattr__(name: str):
    if name == "ToolExecutor":
        return _backend().ToolExecutor
    raise AttributeError(name)


def _hash(source: str | bytes) -> str:
    return hashlib.sha256(source.encode() if isinstance(source, str) else source).hexdigest()


def _source_identity(source: str) -> str:
    # The evaluator stores Python sources with a final newline. The guard still
    # compares the original supplied strings, without normalizing its protocol.
    return _hash(source if source.endswith("\n") else source + "\n")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse(observation: str) -> dict:
    try:
        value = json.loads(observation)
    except (TypeError, json.JSONDecodeError):
        value = None
    if isinstance(value, dict):
        return value
    return {"ok": False, "stage": "tool", "error": observation}


def task_spec(cfg: dict) -> dict:
    """Adapt the checked-in FP16 vector-add contract without allocating tensors."""
    settings = {"n": 1 << 20, "block": 256, "warmup": 5, "repeat": 30, "seed": 0} | dict(cfg)
    for key in ("n", "block", "warmup", "repeat", "seed"):
        value = settings[key]
        minimum = 0 if key in {"warmup", "seed"} else (5 if key == "repeat" else 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} 必须是 >= {minimum} 的整数。repeat 至少为 5，才能形成配对判定证据。")
    if settings["block"] & (settings["block"] - 1):
        raise ValueError("Triton block 必须是 2 的幂。")
    n = settings["n"]
    cols = n if n <= 1_000_000 else math.gcd(n, 2048)
    rows = n // cols
    if rows > 1_000_000:
        raise ValueError("n 无法在评测器的维度限制内表达；请选择可拆成两维的元素数。")
    fixture = _part_root() / "chapter15" / "fixtures" / "vector_add" / "task.json"
    task = _read_json(fixture)
    task["description"] = "Notebook vector add: output = x + y，固定 FP16 任务。"
    task["shape"] = {"rows": rows, "cols": cols}
    task["reference"]["selfCheckPassed"] = False
    task["correctness"]["seeds"] = [settings["seed"], settings["seed"] + 1]
    task["benchmark"].update(warmup=settings["warmup"], samples=settings["repeat"])
    for tensor in task["tensors"]:
        if tensor["name"] == "n_elements":
            tensor["value"] = n
    task["costModel"].update(flops=n, bytes=3 * n * 2)
    task["costModel"]["label"] = "FP16 add: 1 FLOP/element; logical read x+y and write output (6 bytes/element)"
    return task


def _display_html(markup: str):
    from IPython.display import HTML, display

    display(HTML(markup))


def show(result: dict, title: str | None = None) -> None:
    """Show a small conclusion first and HTML-escaped full evidence on demand."""
    okay = result.get("ok", result.get("status") == "ok")
    if "accepted" in result:
        label = "接受：更新当前实现" if result["accepted"] else "拒绝：保留当前实现"
    elif okay:
        label = "通过"
    else:
        label = "未通过"
    fields = []
    for key, caption in (("status", "结果"), ("stage", "阶段"), ("median_ms", "中位时间 / ms"),
                         ("latencyMs", "候选中位时间 / ms"), ("bandwidth_gbps", "有效带宽 / GB/s"),
                         ("reason", "原因"), ("error", "错误")):
        value = result.get(key)
        if value is not None:
            fields.append(f"<div><b>{caption}</b>：{html.escape(format(value, '.3g') if isinstance(value, float) else str(value))}</div>")
    if result.get("errors"):
        fields.append("<div><b>错误</b>：" + html.escape("；".join(str(item.get("msg", item)) for item in result["errors"])) + "</div>")
    evaluation = result.get("evidence", {})
    correctness = evaluation.get("correctness") or {}
    if correctness and not correctness.get("passed", True):
        fields.append("<div><b>正确性</b>：" + html.escape(str(correctness.get("reason", correctness))) + "</div>")
    if result.get("improvementFraction") is not None:
        fields.append(f"<div><b>本轮配对改善</b>：{result['improvementFraction']:.1%}</div>")
    environment = evaluation.get("environment") or {}
    if environment:
        fields.append("<div><b>本次环境</b>：" + html.escape(json.dumps(environment, ensure_ascii=False)) + "</div>")
    raw = html.escape(json.dumps(result, ensure_ascii=False, indent=2))
    heading = html.escape(title or result.get("tool", "工具结果"))
    _display_html(f'<div style="border:1px solid #aaa;border-radius:8px;padding:12px;margin:8px 0">'
                  f'<b>{heading} · {label}</b>{"".join(fields)}'
                  f'<details style="margin-top:8px"><summary>完整结果与证据</summary>'
                  f'<pre style="white-space:pre-wrap;max-height:360px;overflow:auto">{raw}</pre></details></div>')


def source_diff(before: str, after: str) -> None:
    """Display an exact source diff; source text never becomes executable HTML."""
    diff = "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                          fromfile="当前实现", tofile="候选实现", lineterm=""))
    _display_html('<pre style="white-space:pre-wrap;border:1px solid #aaa;padding:12px">'
                  + html.escape(diff or "源码相同。") + "</pre>")


def _gpu_ready() -> None:
    # Importing/constructing a Lab is CPU-only. Only an actual GPU tool reaches here.
    try:
        import torch
        import triton  # noqa: F401
    except ImportError as error:
        raise RuntimeError("GPU 实验需要当前 notebook Python 中的 ROCm PyTorch 和 Triton。") from error
    if not getattr(torch.version, "hip", None):
        raise RuntimeError("当前 Python 的 PyTorch 不是 ROCm 版本；请切换到已配置 ROCm 的 notebook kernel。")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 notebook 看不到 AMD GPU。请检查设备分配、驱动以及 /dev/kfd、/dev/dri 的访问权限。")


_GPU_TOOLS = frozenset({"compile_kernel", "bench_kernel", "accept_candidate", "profile_kernel", "measure_peak"})
_NOTEBOOK_TOOLS = _GPU_TOOLS | {"get_environment", "read_reference"}


class Lab:
    """One fresh task workspace, never an alternative evaluator or optimizer."""

    def __init__(self, name: str, cfg: dict, *, baseline_source: str | None = None):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError("实验名称只能包含字母、数字、下划线和连字符。")
        self.cfg = dict(cfg)
        task = task_spec(cfg)
        fixture = _part_root() / "chapter15" / "fixtures" / "vector_add"
        source = baseline_source if baseline_source is not None else (fixture / "baseline.py").read_text(encoding="utf-8")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("baseline_source 必须是完整的非空源码字符串。")
        if baseline_source is None:
            source = re.sub(r"block_size = 256[^\n]*", f"block_size = {cfg.get('block', 256)}", source)
        source = source if source.endswith("\n") else source + "\n"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10]
        self.root = artifact_root() / "agent" / name / stamp
        self.workspace = _backend().Workspace(self.root)
        _write_json(self.workspace.task_path, task)
        self.workspace.reference_path.write_bytes((fixture / "reference.py").read_bytes())
        self.baseline_path = self.root / "baseline.py"
        self.baseline_path.write_text(source, encoding="utf-8")
        self.workspace.best_path.write_text(source, encoding="utf-8")
        self.executor, _ = _backend().build_tools(self.workspace, batch=True)
        # No implicit model calls, task regeneration, terminal questions or run_code.
        self.executor.tools = {name: tool for name, tool in self.executor.tools.items() if name in _NOTEBOOK_TOOLS}
        self._pending: str | None = None
        self._candidate: str | None = None
        self._activity = False
        self._stopped: str | None = None
        self._planner = "manual"
        self._llm_calls = 0
        self._step = 0
        _write_json(self.root / "notebook-run.json", {"planner": "manual", "llmCalls": 0})

    @property
    def task(self) -> dict:
        return self.workspace.task()

    @property
    def baseline_source(self) -> str:
        return self.baseline_path.read_text(encoding="utf-8")

    @property
    def best_path(self) -> Path:
        return self.workspace.best_path

    def task_summary(self) -> dict:
        task = self.task
        return {"任务": "output = x + y", "入口": task["entrypoint"], "shape": task["shape"],
                "元素数": task["costModel"]["flops"], "dtype": "float16",
                "逻辑流量 / bytes": task["costModel"]["bytes"],
                "warmup": task["benchmark"]["warmup"], "samples": task["benchmark"]["samples"],
                "innerRepeats": task["benchmark"]["innerRepeats"],
                "接受阈值": task["optimization"]["minImprovementFraction"]}

    def _decorate(self, result: dict, name: str, artifact: Path | None) -> dict:
        result = dict(result)
        result["tool"] = name
        if artifact is not None:
            result["evaluation"] = str(artifact)
            result["result_file"] = str(artifact / "result.json")
            if (artifact / "result.json").is_file():
                result["evidence"] = _read_json(artifact / "result.json")
            if (artifact / "candidate.py").is_file():
                result["sourceSha256"] = _hash((artifact / "candidate.py").read_bytes())
        return result

    @property
    def state(self) -> dict:
        pending = self.root / "pending_candidate.py"
        phase = self._stopped or ("pending_accept" if pending.is_file() else "candidate" if self._activity else "ready")
        return {"state": phase, "pendingCandidate": pending.is_file(),
                "candidateSha256": _source_identity(pending.read_text(encoding="utf-8")) if pending.is_file() else _source_identity(self._candidate) if self._candidate else None,
                "pendingSourceSha256": _hash(pending.read_bytes()) if pending.is_file() else None,
                "bestSha256": _hash(self.best_path.read_bytes()), "baselineSha256": _hash(self.baseline_path.read_bytes()),
                "trajectoryRows": len(_rows(self.root / "trajectory.jsonl")),
                "planner": self._planner, "llmCalls": self._llm_calls}

    def _event(self, name: str, result: dict, before: str) -> None:
        event = {"step": self._step, "recordedAt": datetime.now(timezone.utc).isoformat(),
                 "tool": name, "result": result, "state": self.state,
                 "phase": self.state["state"],
                 "bestChanged": before != _hash(self.best_path.read_bytes())}
        with (self.root / "notebook-events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _invoke(self, name: str, arguments: dict, *, guard: bool) -> dict:
        if not isinstance(arguments, dict):
            raise TypeError("工具参数必须是 dict。")
        self._step += 1
        before = _hash(self.best_path.read_bytes())
        error = None
        if guard:
            protocol = importlib.import_module("kernel_optimize.agent").pending_protocol_error
            error = protocol(name, arguments, self._pending)
            self._stopped = None
        if error:
            result = {"ok": False, "stage": "pending_accept", "error": error, "tool": name}
        else:
            if name in self.executor.tools and name in _GPU_TOOLS:
                _gpu_ready()
            self.workspace.last_evaluation = None
            rows_before = len(_rows(self.root / "trajectory.jsonl"))
            result = self._decorate(_parse(self.executor.call(name, arguments)), name, self.workspace.last_evaluation)
            if guard:
                source = arguments.get("source")
                if name in {"compile_kernel", "bench_kernel", "accept_candidate"} and isinstance(source, str):
                    self._candidate = source
                    if source != self.best_path.read_text(encoding="utf-8"):
                        self._activity = True
                if (name == "bench_kernel" and result.get("ok") is True
                        and isinstance(source, str)
                        and source != self.best_path.read_text(encoding="utf-8")):
                    self._pending = source
                    (self.root / "pending_candidate.py").write_text(source, encoding="utf-8")
                if name == "accept_candidate" and len(_rows(self.root / "trajectory.jsonl")) > rows_before:
                    self._pending = None
                    self._activity = False
                    (self.root / "pending_candidate.py").unlink(missing_ok=True)
        self._event(name, result, before)
        return result

    @staticmethod
    def _arguments(arguments: dict | None, kwargs: dict) -> dict:
        if arguments is not None and kwargs:
            raise TypeError("使用一个参数 dict，或使用关键字参数，不能同时使用。")
        return arguments if arguments is not None else kwargs

    def call(self, name: str, arguments: dict | None = None, **kwargs) -> dict:
        """Call an isolated authoritative tool, as in the Chapter 15 lesson."""
        return self._invoke(name, self._arguments(arguments, kwargs), guard=False)

    def step(self, name: str, arguments: dict | None = None, **kwargs) -> dict:
        """One visible loop step, sharing the CLI's pending-source guard."""
        return self._invoke(name, self._arguments(arguments, kwargs), guard=True)

    def finish(self) -> dict:
        self._stopped = "complete" if self.state["trajectoryRows"] and not self.state["pendingCandidate"] and not self._activity else "incomplete"
        state = self.state | {"evidenceReady": self._stopped == "complete", "report": "手动教学循环已停止；结果见实际轨迹。"}
        _write_json(self.root / "agent-status.json", state)
        return state

    def state_view(self) -> None:
        state = self.state
        labels = {"ready": "尚未提交候选", "candidate": "候选尚未完成裁决", "pending_accept": "候选等待裁决",
                  "complete": "已完成裁决", "complete_with_warning": "已有裁决，末尾仍有未完成尝试", "incomplete": "已停止，证据未完成"}
        _display_html('<div style="border:1px solid #aaa;padding:10px;margin:8px 0">'
                      f'<b>{labels.get(state["state"], state["state"])}</b> · 已裁决 {state["trajectoryRows"]} 轮'
                      f' · 待裁决：{"是" if state["pendingCandidate"] else "否"} · 模型调用 {state["llmCalls"]}'
                      f'<div>当前实现：{state["bestSha256"][:12]} · 候选：{(state["candidateSha256"] or "未提交")[:12]}</div></div>')

    def show(self, result: dict, title: str | None = None) -> None:
        show(result, title)

    def preflight(self) -> dict:
        result = self.call("bench_kernel", source=self.baseline_source)
        if result.get("ok"):
            _write_json(self.root / "preflight.json", result | {"taskSha256": _hash(self.workspace.task_path.read_bytes()),
                                                               "referenceSha256": _hash(self.workspace.reference_path.read_bytes()),
                                                               "baselineSha256": _hash(self.baseline_path.read_bytes())})
        return result

    def _require_preflight(self) -> None:
        path = self.root / "preflight.json"
        if not path.is_file():
            raise RuntimeError("请先运行 lab.preflight()，确认固定基线正确且可计时。")
        preflight = _read_json(path)
        expected = {"taskSha256": _hash(self.workspace.task_path.read_bytes()),
                    "referenceSha256": _hash(self.workspace.reference_path.read_bytes()),
                    "baselineSha256": _hash(self.baseline_path.read_bytes())}
        if any(preflight.get(key) != value for key, value in expected.items()):
            raise RuntimeError("任务、正确性参考或基线已改变，请创建新的 Lab 并重新做 preflight。")

    def table(self):
        import pandas as pd

        rows = _rows(self.root / "trajectory.jsonl")
        columns = ["round", "change", "status", "latencyMs", "improvementFraction", "accepted", "reason"]
        return pd.DataFrame([{"round": index, **row} for index, row in enumerate(rows, 1)]).reindex(columns=columns)

    def events(self):
        import pandas as pd

        return pd.DataFrame(_rows(self.root / "notebook-events.jsonl"))

    def inspect_round(self, index: int | None = None, *, change: str | None = None) -> None:
        """Review the frozen source and paired evidence of one actual judgement."""
        rows = _rows(self.root / "trajectory.jsonl")
        if change is not None:
            selected = [row for row in rows if row.get("change") == change]
            if not selected:
                raise ValueError(f"没有名为 {change!r} 的裁决。")
            row = selected[-1]
        else:
            if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= len(rows):
                raise ValueError("index 是从 1 开始的实际裁决轮次。")
            row = rows[index - 1]
        artifact = self.root / row["evaluation"]
        candidate = (artifact / "candidate.py").read_text(encoding="utf-8")
        incumbent = (artifact / "incumbent.py").read_text(encoding="utf-8")
        source_diff(incumbent, candidate)
        result = self._decorate(row, "accept_candidate", artifact)
        show(result, row.get("change") or "实际裁决")
        if result["evidence"].get("status") == "ok" and result["evidence"].get("comparison"):
            from IPython.display import display

            figure = self.pair_plot(result)
            display(figure)
            import matplotlib.pyplot as plt
            plt.close(figure)

    @staticmethod
    def _evidence(result: dict) -> dict:
        # Always load the file attached to this observation, never "last evaluation".
        path = result.get("result_file")
        return _read_json(Path(path)) if path else result.get("evidence", {})

    def sample_plot(self, result: dict):
        import matplotlib.pyplot as plt

        evidence = self._evidence(result)
        samples = (evidence.get("benchmark") or {}).get("samplesMs") or []
        if evidence.get("status") != "ok" or not samples:
            raise ValueError("这次结果没有成功计时的样本，不能画性能图。")
        figure, ax = plt.subplots(figsize=(7, 3))
        ax.plot(range(1, len(samples) + 1), samples, "o-", label="Measured candidate")
        ax.set(xlabel="Sample", ylabel="GPU event time / ms", title="Samples from this evaluation")
        ax.legend()
        figure.tight_layout()
        return figure

    def pair_plot(self, result: dict):
        import matplotlib.pyplot as plt

        evidence = self._evidence(result)
        comparison = evidence.get("comparison") or {}
        candidate = (evidence.get("benchmark") or {}).get("samplesMs") or []
        incumbent = (comparison.get("incumbentBenchmark") or {}).get("samplesMs") or []
        improvements = comparison.get("pairedImprovements") or []
        if evidence.get("status") != "ok" or not candidate or len(candidate) != len(incumbent) or len(improvements) != len(candidate):
            raise ValueError("这次结果没有完整的配对样本，不能画配对图。")
        figure, axes = plt.subplots(1, 2, figsize=(10, 3))
        indexes = range(1, len(candidate) + 1)
        axes[0].plot(indexes, incumbent, "o-", label="Incumbent")
        axes[0].plot(indexes, candidate, "o-", label="Candidate")
        axes[0].set(xlabel="Paired sample", ylabel="GPU event time / ms")
        axes[0].legend()
        axes[1].plot(indexes, [100 * value for value in improvements], "o-")
        threshold = 100 * self.task["optimization"]["minImprovementFraction"]
        axes[1].axhline(threshold, ls="--", label="Acceptance threshold")
        axes[1].axhline(0, color="gray", lw=1)
        axes[1].set(xlabel="Paired sample", ylabel="Improvement / %")
        axes[1].legend()
        figure.tight_layout()
        return figure

    def plot(self):
        import matplotlib.pyplot as plt

        rows = _rows(self.root / "trajectory.jsonl")
        if not rows:
            raise ValueError("没有实际裁决轨迹。先完成至少一次 accept_candidate。")
        preflight = _read_json(self.root / "preflight.json") if (self.root / "preflight.json").exists() else {}
        current = (preflight.get("evidence", {}).get("latencyMs"))
        figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        current_points = []
        round_labels = []
        failed_rounds = []
        for index, row in enumerate(rows, 1):
            evidence = _read_json(self.root / row["evaluation"] / "result.json")
            latency = row.get("latencyMs")
            if latency is not None and evidence.get("status") == "ok":
                round_labels.append(str(index))
                axes[0].scatter(index, latency, marker="o" if row["accepted"] else "x", color="tab:blue")
                comparison = evidence.get("comparison") or {}
                current = latency if row["accepted"] else comparison.get("incumbentLatencyMs", current)
            else:
                # A failed round has no latency point. Put its status in the
                # round label, so it cannot overlap data or look like a zero.
                round_labels.append(f"{index}\n{row.get('status', 'failed')}")
                failed_rounds.append(index - 1)
            current_points.append(current)
            if row.get("improvementFraction") is not None:
                axes[1].scatter(index, 100 * row["improvementFraction"],
                                marker="o" if row["accepted"] else "x", color="tab:blue")
        axes[0].plot(range(1, len(rows) + 1), current_points, "--", color="tab:orange", label="Incumbent observed in this round")
        baseline = preflight.get("evidence", {}).get("latencyMs")
        if baseline is not None:
            axes[0].axhline(baseline, color="gray", ls=":", label="Initial baseline preflight")
        axes[0].set(xlabel="Round (o accepted, x rejected)", ylabel="GPU event time / ms")
        axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8)
        axes[1].axhline(0, color="gray", lw=1)
        axes[1].axhline(100 * self.task["optimization"]["minImprovementFraction"], ls="--")
        axes[1].set(xlabel="Round", ylabel="Paired improvement / %")
        for ax in axes:
            ax.set_xticks(range(1, len(rows) + 1), round_labels, fontsize=8)
            for index in failed_rounds:
                ax.get_xticklabels()[index].set_color("#a33b22")
        figure.tight_layout()
        return figure

    def _run(self, *, chat, planner: str, max_steps: int, on_step, live: bool) -> dict:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= 100:
            raise ValueError("max_steps 必须是 1 到 100 的整数。")
        self._require_preflight()
        _gpu_ready()
        self._planner = planner
        self._stopped = None
        observed = set((self.root / "evaluations").glob("evaluation-*"))
        before_hash = _hash(self.best_path.read_bytes())

        def callback(step, action, observation):
            nonlocal observed, before_hash
            if action.startswith("tool:"):
                before_hash = _hash(self.best_path.read_bytes())
                if live:
                    _display_html(f'<div><b>第 {step} 步</b> · 执行 {html.escape(action[5:])}</div>')
            elif action.startswith("result:"):
                self._step += 1
                fresh = set((self.root / "evaluations").glob("evaluation-*")) - observed
                observed |= fresh
                artifact = next(iter(fresh)) if len(fresh) == 1 else None
                result = self._decorate(_parse(observation), action[7:], artifact)
                if artifact is not None and (artifact / "candidate.py").exists():
                    self._candidate = (artifact / "candidate.py").read_text(encoding="utf-8")
                    if action[7:] in {"compile_kernel", "bench_kernel"}:
                        self._activity = self._candidate != self.best_path.read_text(encoding="utf-8")
                if action[7:] == "accept_candidate" and "accepted" in result:
                    self._activity = False
                self._event(action[7:], result, before_hash)
                before_hash = _hash(self.best_path.read_bytes())
                if live:
                    show(result, f"第 {step} 步 · {action[7:]}")
            if on_step:
                on_step(step, action, observation)

        runner = importlib.import_module("kernel_optimize.agent").run_agent
        try:
            report = runner(self.root, max_steps=max_steps, batch=True, chat=chat,
                            allowed_tools=set(_NOTEBOOK_TOOLS), on_step=callback)
        except BaseException:
            self._stopped = "incomplete"
            pending = self.root / "pending_candidate.py"
            self._pending = pending.read_text(encoding="utf-8") if pending.is_file() else None
            _write_json(self.root / "agent-status.json", self.state | {
                "evidenceReady": False, "report": "运行中断；请检查实际工具记录，未完成的候选仍需裁决。"})
            raise
        finally:
            _write_json(self.root / "notebook-run.json", {"planner": planner, "llmCalls": self._llm_calls})
        status = _read_json(self.root / "agent-status.json")
        self._stopped = status["state"]
        self._activity = status.get("pendingCandidate", False)
        pending = self.root / "pending_candidate.py"
        self._pending = pending.read_text(encoding="utf-8") if pending.exists() else None
        return status | {"planner": planner, "llmCalls": self._llm_calls, "report": report,
                         "workspace": str(self.root)}

    def run(self, candidates: list[dict], *, max_steps: int | None = None, on_step=None, live: bool = True) -> dict:
        """A disclosed deterministic planner over the SAME agent loop, no model calls."""
        actions = []
        for candidate in candidates:
            if not isinstance(candidate.get("source"), str):
                raise ValueError("每个候选需要完整的 source 字符串和可选的 change。")
            arguments = {"source": candidate["source"]}
            actions.extend([("compile_kernel", arguments), ("bench_kernel", arguments),
                            ("accept_candidate", arguments | {"change": candidate.get("change", "教学候选")})])
        queue = iter(actions)
        call_count = 0

        def scripted(history, *, tools):
            nonlocal call_count
            action = next(queue, None)
            if action and action[0] == "bench_kernel" and history[-1].get("role") == "tool" and _parse(history[-1]["content"]).get("ok") is False:
                action = next(queue, None)
            if action is None:
                return SimpleNamespace(content="预设策略已结束；结论以工具轨迹和独立复测为准。", tool_calls=None)
            call_count += 1
            name, arguments = action
            return SimpleNamespace(content="预设教学行动", tool_calls=[SimpleNamespace(
                id=f"scripted-{call_count}", function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)))])

        return self._run(chat=scripted, planner="scripted", max_steps=max_steps if max_steps is not None else max(4, len(actions) + 1), on_step=on_step, live=live)

    def run_online(self, *, max_steps: int = 12, on_step=None, live: bool = True) -> dict:
        """Explicitly opt into the configured online model; never called by ``run``."""
        llm = importlib.import_module("kernel_optimize.llm")
        llm._model_config()  # Validate the existing configuration without displaying credentials.

        def online(history, *, tools):
            self._llm_calls += 1
            return llm.chat(history, tools=tools)

        return self._run(chat=online, planner="online", max_steps=max_steps, on_step=on_step, live=live)

    def final_retest(self, *, runs: int = 3) -> dict:
        """Use compare.py's independent fresh processes against the frozen baseline."""
        if isinstance(runs, bool) or not isinstance(runs, int) or runs < 3:
            raise ValueError("独立复测至少需要 3 次。")
        self._require_preflight()
        if (self.root / "pending_candidate.py").exists():
            raise RuntimeError("还有候选等待裁决；请先完成 accept_candidate。")
        _gpu_ready()
        directory = self.root / ("retest-" + uuid4().hex[:10])
        directory.mkdir()
        for name, path in (("task.json", self.workspace.task_path), ("reference.py", self.workspace.reference_path),
                           ("baseline.py", self.baseline_path), ("candidate.py", self.best_path)):
            (directory / name).write_bytes(path.read_bytes())
        command = [sys.executable, str(_part_root() / "chapter14" / "compare.py"),
                   "--task", str(directory / "task.json"), "--candidate", str(directory / "candidate.py"),
                   "--incumbent", str(directory / "baseline.py"), "--runs", str(runs)]
        _write_json(directory / "request.json", {"command": command, "runs": runs,
                                                 "taskSha256": _hash((directory / "task.json").read_bytes()),
                                                 "referenceSha256": _hash((directory / "reference.py").read_bytes()),
                                                 "baselineSha256": _hash((directory / "baseline.py").read_bytes()),
                                                 "candidateSha256": _hash((directory / "candidate.py").read_bytes())})
        timeout = runs * self.task["benchmark"]["timeoutSeconds"] + 60
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
            (directory / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (directory / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            report = _parse(completed.stdout)
            if completed.returncode and report.get("status") != "failed":
                report = {"status": "failed", "error": completed.stderr[-2000:] or completed.stdout[-2000:]}
        except subprocess.TimeoutExpired:
            report = {"status": "failed", "error": "独立复测进程超时，没有可报告的性能结论。"}
        report.update(directory=str(directory), taskSha256=_hash((directory / "task.json").read_bytes()),
                      referenceSha256=_hash((directory / "reference.py").read_bytes()),
                      baselineSha256=_hash((directory / "baseline.py").read_bytes()),
                      candidateSha256=_hash((directory / "candidate.py").read_bytes()))
        _write_json(directory / "report.json", report)
        _write_json(self.root / "final-retest.json", report)
        return report

    def retest_plot(self, report: dict):
        import matplotlib.pyplot as plt

        if report.get("status") != "ok":
            raise ValueError("独立复测未成功，不能画性能结论。")
        baseline = report["incumbentMediansMs"]
        candidate = report["candidateMediansMs"]
        figure, axes = plt.subplots(1, 2, figsize=(10, 3))
        indexes = range(1, len(baseline) + 1)
        axes[0].plot(indexes, baseline, "o-", label="Frozen baseline")
        axes[0].plot(indexes, candidate, "o-", label="Final incumbent")
        axes[0].set(xlabel="Independent process", ylabel="Median GPU event time / ms")
        axes[0].legend()
        axes[1].plot(indexes, [100 * value for value in report["pairedImprovementFractions"]], "o-")
        axes[1].axhline(0, color="gray", lw=1)
        axes[1].set(xlabel="Independent process", ylabel="Paired improvement / %")
        figure.tight_layout()
        return figure

    def report(self, retest: dict | None = None) -> dict:
        rows = _rows(self.root / "trajectory.jsonl")
        retest = retest if retest is not None else _read_json(self.root / "final-retest.json") if (self.root / "final-retest.json").exists() else {}
        if retest.get("status") == "ok":
            expected = {"taskSha256": _hash(self.workspace.task_path.read_bytes()),
                        "referenceSha256": _hash(self.workspace.reference_path.read_bytes()),
                        "baselineSha256": _hash(self.baseline_path.read_bytes()),
                        "candidateSha256": _hash(self.best_path.read_bytes())}
            if any(retest.get(key) != value for key, value in expected.items()):
                raise ValueError("复测对应的任务、基线或最终实现已改变。请重新 final_retest()，不能把旧复测归到当前实现。")
        report = {"planner": self._planner, "llmCalls": self._llm_calls, "task": self.task_summary(),
                  "rounds": len(rows), "acceptedRounds": sum(bool(row.get("accepted")) for row in rows),
                  "state": self.state, "retest": retest,
                  "interpretation": "改善来自固定基线与最终实现的独立配对复测；不累乘各轮收益。"}
        if retest.get("status") == "ok":
            fraction = retest["medianPairedImprovementFraction"]
            print(f"完成 {len(rows)} 轮实际裁决，接受 {report['acceptedRounds']} 轮；规划器 {self._planner}，模型调用 {self._llm_calls} 次。")
            print(f"最终实现与固定基线独立复测 {retest['runs']} 次，配对改善中位数 {fraction:.1%}。")
            positive = sum(value > 0 for value in retest["pairedImprovementFractions"])
            print(f"其中 {positive}/{retest['runs']} 次配对改善为正；请结合接受阈值和各次波动判断稳定性。")
            if fraction <= 0:
                print("本次中位估计没有改善；保留这一结果，不把失败改写成加速。")
        else:
            print("尚无成功的独立复测，不能据此报告最终加速。")
        _write_json(self.root / "notebook-report.json", report)
        return report


# =====================================================================================================================
# 2-12 Agent 的工具箱：把编译、校验、计时、分析封装成 Agent 能调用的工具（关卡 forge-agent-tools）
#
# 上面的 Lab 包的是 Part 3 的评测器（只认 Triton、FP16 向量加法）。下面这一套给铸造城 2-12 用：任务是 2-7 的
# 融合 bias + GELU，Agent 改的是读者所选路线（HIP 或 Triton）的源码。铸造城 Boss 用同一套工具箱，任务换成读者
# 选的算子（_OPS：bias_gelu、softmax、rms_norm），Toolbox(route, op=...)。
#
#   tools = Toolbox("hip")      任务定死：七种形状、参考答案、计时用的数据和次数；Agent 只能交源码
#   tools.compile(source)       编译（Triton 还在小数据上启动一次，触发编译）
#   tools.check(source)         先编译，再在七种形状上和参考答案比，查越界写和没写到的元素
#   tools.bench(source)         先过 check，再计时；计时以后再算一遍、再对一遍
#   tools.analyze(source)       先测量（候选、torch 的写法、拷贝），再交给分析函数；tools.use(fn) 换成读者写的
#
# 每次调用在一个新的 Python 进程里运行候选：候选让进程崩了、卡住了，工具照样交回结构化的原因。交回的是一个
# JSON 对象（Observation）：ok；失败时 stage 是停在哪一步，reason 是原因，message 是一句话，其余字段指出位置。
# 没过校验的源码不计时：bench、analyze 交回的是校验的失败，没有耗时。
#
# replay(tools) 读录好的轨迹，在读者的卡上一步一步重新调用工具（不调用大模型）；run_agent(tools, ...) 让读者
# 自己的大模型当 Agent（OpenAI 兼容接口，只用标准库发请求）。torch 只在子进程和用到它的函数里导入。
# =====================================================================================================================

_ROUTES = ("hip", "triton")
_ROUTE_LABELS = {"hip": "HIP 路线", "triton": "Triton 路线"}
#: 关卡 id（档案、轨迹文件、通关凭证都用它）：2-12 Agent 的工具箱、2-13 可靠的优化闭环、铸造城 Boss。
AGENT_TOOLS_STAGE = "forge-agent-tools"
RELIABLE_LOOP_STAGE = "forge-reliable-loop"
BOSS_STAGE = "forge-boss"

#: 同 2-9、2-10 的七种形状：只有一个数的、不到一个 wave 的、列数不是 2 的幂的、正好 4096 列的、行很多的。
_ROW_SHAPES = ((1, 1), (3, 31), (3, 1000), (5, 333), (6, 4095), (64, 4096), (300, 777))

#: 工具箱认识的任务（算子）。2-12、2-13 只用 bias_gelu；铸造城 Boss 让读者三个里选一个。参考答案就是要打败的
#: torch 写法，FP32 的默认误差。HIP 版的 kernel、Triton 版的启动函数都叫算子的名字；contract 是源码的约定，
#: Agent 和读者都照这个写，工具箱照这个调用。shapes 是校验用的七种形状（每项是每个输入的形状），timing 是计时用的。
_OPS = {
    "bias_gelu": {
        "title": "融合的 bias + GELU",
        "formula": "out = GELU(x + bias)，GELU(v) = 0.5·v·(1 + erf(v/√2))（同 F.gelu 的默认公式）",
        "goal": ("融合的 bias + GELU，out = GELU(x + bias)，GELU(v) = 0.5·v·(1 + erf(v/√2))，和 torch.nn.functional.gelu "
                 "的默认公式一样；bias 每列一个数，加到每一行上。"),
        "reference": "F.gelu(x + bias)",
        "torch": "torch 分步写法 F.gelu(x + bias)",
        "inputs": ("x", "bias"),
        "data": "",
        "preset": "bias_f32",
        "signature": "(const float* x, const float* bias, float* out, int n, int cols)",
        "launcher": "bias_gelu(x, b, out=None)",
        "call": "bias_gelu(x, b, out=out)",
        "contract": {
            "hip": ("一个 HIP kernel：__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols)。"
                    "n 是 x 的元素个数，cols 是 x 的列数（最后一维），x 的第 i 个元素在第 i % cols 列；"
                    "每组 256 个线程，派 ⌈n / 256⌉ 组（hello_gpu 的 bias_f32 写法，同 2-7）"),
            "triton": ("一段 Python 源码：import torch、triton，写 @triton.jit 的 kernel 和启动函数 bias_gelu(x, b, out=None)。"
                       "bias_gelu 把结果写进传进来的 out 并返回它（不给 out 时自己新建）；"
                       "x 的第 i 个元素在第 i % cols 列，cols = b.numel()"),
        },
        "shapes": [[[1, 4096], [4096]], [[3, 1000], [1000]], [[7, 333], [333]], [[64, 4096], [4096]],
                   [[4, 16, 768], [768]], [[5, 1], [1]], [[1000], [1000]]],
        "timing": [[16384, 4096], [4096]],
    },
    "softmax": {
        "title": "按行的 softmax",
        "formula": "out 的每一行 = softmax(x 的这一行)：每个数取指数，再除以这一行的指数和",
        "goal": ("按行的 softmax：out 的每一行 = softmax(x 的这一行)，和 torch.softmax(x, dim=-1) 一样。"
                 "有的行整体加了 1000 或减了 1000，照公式直接取指数会溢出：要先减这一行的最大值。"),
        "reference": "torch.softmax(x, dim=-1)",
        "torch": "torch.softmax(x, dim=-1)",
        "inputs": ("x",),
        "data": "每三行一轮，第一行整体加 1000、第二行不变、第三行减 1000（同 2-9）",
        "preset": "rows_f32",
        "signature": "(const float* x, float* out, int rows, int cols)",
        "launcher": "softmax(x, out=None)",
        "call": "softmax(x, out=out)",
        "contract": {
            "hip": ("一个 HIP kernel：__global__ void softmax(const float* x, float* out, int rows, int cols)。"
                    "x 是 rows 行、cols 列（cols 是最后一维）；派 rows 组，第 g 组管第 g 行，每组 256 个线程；kernel 前面"
                    "已经有 block_max(v)、block_sum(v)，组里每个线程都拿到合好的数（hello_gpu 的 rows_f32 写法，同 2-9）"),
            "triton": ("一段 Python 源码：import torch、triton，写 @triton.jit 的 kernel 和启动函数 softmax(x, out=None)。"
                       "softmax 按行算（x 的最后一维是一行），把结果写进传进来的 out 并返回它（不给 out 时自己新建）"),
        },
        "shapes": [[list(shape)] for shape in _ROW_SHAPES],
        "timing": [[16384, 4096]],
    },
    "rms_norm": {
        "title": "按行的 RMSNorm",
        "formula": "out = x / √(mean(x²) + ε) · w，mean 是这一行的均值，ε = 1e-5，w 每列一个数",
        "goal": ("按行的 RMSNorm：out = x / √(mean(x²) + ε) · w，mean 是这一行的均值，ε = 1e-5，w 每列一个数，"
                 "和 F.rms_norm(x, (cols,), w, eps=1e-5) 一样。"),
        "reference": "F.rms_norm(x, (cols,), w, eps=1e-5)",
        "torch": "F.rms_norm(x, (cols,), w, eps=1e-5)",
        "inputs": ("x", "w"),
        "data": "",
        "preset": "norm_f32",
        "signature": "(const float* x, const float* w, const float* b, float* out, int rows, int cols)",
        "launcher": "rms_norm(x, w, out=None)",
        "call": "rms_norm(x, w, out=out)",
        "contract": {
            "hip": ("一个 HIP kernel：__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, "
                    "int rows, int cols)。x 是 rows 行、cols 列（cols 是最后一维），w 每列一个数；RMSNorm 没有 b，kernel "
                    "拿到的 b 是空指针，不能读；ε 写成 1e-5f。派 rows 组，第 g 组管第 g 行，每组 256 个线程；kernel 前面"
                    "已经有 block_max(v)、block_sum(v)（hello_gpu 的 norm_f32 写法，同 2-10）"),
            "triton": ("一段 Python 源码：import torch、triton，写 @triton.jit 的 kernel 和启动函数 rms_norm(x, w, out=None)。"
                       "rms_norm 按行算（x 的最后一维是一行，w 每列一个数，ε = 1e-5），把结果写进传进来的 out 并返回它"
                       "（不给 out 时自己新建）"),
        },
        "shapes": [[list(shape), [shape[-1]]] for shape in _ROW_SHAPES],
        "timing": [[16384, 4096], [4096]],
    },
}

# 起点是 2-7 动手里的加偏置 kernel（名字改成了本任务的入口 bias_gelu），还没有 GELU。
_HIP_START = """\
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    if (i < n) out[i] = x[i] + bias[i % cols];      // 第 i 个元素在第 i % cols 列
}
"""
_HIP_DONE = """\
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    if (i < n) {
        float v = x[i] + bias[i % cols];                       // 第 i 个元素在第 i % cols 列
        out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))
    }
}
"""
_HIP_NO_GUARD = """\
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    float v = x[i] + bias[i % cols];                       // 第 i 个元素在第 i % cols 列
    out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))
}
"""
_TRITON_HEAD = """\
import torch
import triton
import triton.language as tl

@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    bias = tl.load(b_ptr + offsets % cols, mask=mask)  # 第 i 个元素在第 i % cols 列
"""
_TRITON_LAUNCH = """\

def bias_gelu(x, b, out=None, BLOCK=1024):
    out = torch.empty_like(x) if out is None else out
    grid = (triton.cdiv(x.numel(), BLOCK),)
    bias_gelu_kernel[grid](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK)
    return out
"""
_TRITON_START = _TRITON_HEAD + "    tl.store(out_ptr + offsets, x + bias, mask=mask)\n" + _TRITON_LAUNCH
_TRITON_DONE = (_TRITON_HEAD + "    v = x + bias\n"
                "    y = 0.5 * v * (1 + tl.erf(v * 0.7071067811865476))  # GELU(v) = 0.5·v·(1 + erf(v/√2))\n"
                "    tl.store(out_ptr + offsets, y, mask=mask)\n" + _TRITON_LAUNCH)

#: 2-12 每条路线的起点和三份各有一处毛病的源码（动手第二段），只有 bias_gelu 有。毛病都改在一份正确的融合 kernel 上。
_SOURCES = {
    "hip": {"start": _HIP_START, "faults": {
        "编译不过": _HIP_DONE.replace("erff(", "erf_f("),
        "没有边界检查": _HIP_NO_GUARD,
        "偏置没取模": _HIP_DONE.replace("bias[i % cols]", "bias[i]"),
    }},
    "triton": {"start": _TRITON_START, "faults": {
        "编译不过": _TRITON_DONE.replace("mask=mask)  # 第 i 个", "mask=mask  # 第 i 个"),
        "没有边界检查": _TRITON_DONE.replace("tl.store(out_ptr + offsets, y, mask=mask)", "tl.store(out_ptr + offsets, y)"),
        "偏置没取模": _TRITON_DONE.replace("b_ptr + offsets % cols", "b_ptr + offsets"),
    }},
}

#: 每一步最多等多久（秒），超过就结束进程、交回 timeout。HIP 第一次编译要编 PyTorch 的扩展，给得宽一些。
#: pair 是 2-13 闭环的配对计时：当前版本和候选轮流测，外加同一份源码自己和自己比。report 是铸造城 Boss 的报告：
#: 读者的版本、Agent 的版本和 torch 轮流测。
_TIMEOUTS = {"start": 180, "compile": 600, "check": 120, "bench": 300, "measure": 300, "pair": 300, "report": 600}
_STAGE_NAMES = {"call": "调用", "start": "启动", "compile": "编译", "check": "校验", "bench": "计时",
                "measure": "测量", "analyze": "分析", "pair": "配对计时", "report": "复测"}
#: 回放时拿这些字段比较录制时和读者的卡上的观察（耗时、带宽每张卡都不一样，不比）。
_STRUCTURAL = ("ok", "stage", "reason", "shape", "line", "index", "row", "col", "passed", "total")
#: 分析时「贴近屋顶」的门槛：拷贝一遍 x 的耗时 ÷ 候选的耗时（同 2-7 ★3 的 0.8）。
NEAR_ROOF = 0.8


def op_task(op: str, *, shapes=None, timing=None, warmup: int | None = None, repeat: int | None = None,
            seed: int | None = None) -> dict:
    """工具箱的任务：op 是哪个算子（bias_gelu、softmax 或 rms_norm，见 _OPS），参考答案是 torch 的写法，FP32 的默认误差。

    shapes：校验用的形状，每项是每个输入的形状（bias_gelu 写 [x 的形状, bias 的形状]，softmax 写 [x 的形状]，rms_norm
    写 [x 的形状, w 的形状]），默认是这个算子的七种；timing：计时用的那一项，默认 16384×4096；warmup、repeat、seed
    不写时用 config.toml 的 [experiment]。这些参数只给没有 GPU 的单测和冒烟缩小数据用：Agent 改不了任务，工具只收源码。
    """
    if op not in _OPS:
        raise ValueError(f"不认识的算子 {op!r}：只有 {'、'.join(_OPS)}")
    spec = _OPS[op]
    task = {"name": op, "shapes": shapes if shapes is not None else spec["shapes"],
            "timing": timing if timing is not None else spec["timing"],
            "warmup": warmup, "repeat": repeat, "seed": seed}
    names = spec["inputs"]
    for case in list(task["shapes"]) + [task["timing"]]:
        if (not isinstance(case, (list, tuple)) or len(case) != len(names)
                or any(not isinstance(part, (list, tuple)) or not part or any(
                    isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in part) for part in case)
                or any(len(part) != 1 or part[0] != case[0][-1] for part in case[1:])):
            layout = ", ".join(f"{name} 的形状" for name in names)
            extra = "".join(f"，{name} 一维、长度等于 x 的最后一维" for name in names[1:])
            raise ValueError(f"看不懂的形状 {case!r}：每项写成 [{layout}]{extra}")
    for key in ("warmup", "repeat", "seed"):
        value = task[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "repeat" else 0)):
            raise ValueError(f"{key} 要是非负整数（repeat 至少 1），或者不写")
    return json.loads(json.dumps(task))


def _shape_text(shape) -> str:
    return "×".join(str(size) for size in shape)


def _round(value: float, digits: int = 4) -> float:
    """交给 Agent 的数只留几位有效数字：观察短一点，也不假装更准。"""
    return float(f"{value:.{digits}g}")


def _first_line(error: BaseException) -> str:
    return (str(error).strip().splitlines() or [""])[0][:300]


def _failure(stage: str, reason: str, message: str, **fields) -> dict:
    """一次失败的观察：ok、stage、reason、message 在前，其余字段指出位置；值是 None 的字段不写。"""
    return {"ok": False, "stage": stage, "reason": reason, "message": message} | {
        key: value for key, value in fields.items() if value is not None}


def _json_text(value: Mapping) -> str:
    """一个键一行的 JSON，值写成紧凑的 JSON：打印出来就是 Agent 读到的东西。"""
    if not value:
        return "{}"
    rows = [f"  {json.dumps(key, ensure_ascii=False)}: {json.dumps(item, ensure_ascii=False)}"
            for key, item in value.items()]
    return "{\n" + ",\n".join(rows) + "\n}"


class Observation(dict):
    """工具交给 Agent 的观察：一个 JSON 对象。在 Notebook 里显示出来的，就是 Agent 读到的样子。"""

    def __repr__(self) -> str:
        return _json_text(self)

    def _repr_pretty_(self, printer, cycle) -> None:
        printer.text(repr(self))


class Toolbox:
    """2-12 Agent 的工具箱：编译、校验、计时、分析，每个工具只收一份源码，交回一个 JSON 观察。

    route：Agent 改哪条路线的源码，"hip" 或 "triton"。op：哪个算子（_OPS 的键），2-12、2-13 是 bias_gelu，铸造城
    Boss 是读者选的那一个。任务（七种形状、参考答案、计时的数据和次数）在创建时定死，工具只收 source，别的参数
    一概不收。每次调用在一个新的 Python 进程里运行：候选让进程崩了、卡住了，工具交回 reason 为 crashed、timeout
    的观察，Notebook 和 Agent 都不受影响。这是为了实验条件一致、坏候选伤不到调用它的进程，不是操作系统级的安全
    沙箱：候选的代码有当前用户的全部权限。device="cpu"、task、timeouts 只给没有 GPU 的单测和冒烟用。
    """

    TOOLS = ("compile", "check", "bench", "analyze")

    def __init__(self, route: str, *, op: str = "bias_gelu", device: str = "cuda", task: dict | None = None,
                 timeouts: Mapping[str, float] | None = None):
        if route not in _ROUTES:
            raise ValueError('route 只能是 "hip" 或 "triton"：Agent 改的是你这条路线的源码')
        if op not in _OPS:
            raise ValueError(f"不认识的算子 {op!r}：只有 {'、'.join(_OPS)}")
        if device not in ("cuda", "cpu"):
            raise ValueError('device 只能是 "cuda"（ROCm 的 GPU 也叫 cuda），"cpu" 只给没有 GPU 的单测用')
        unknown = set(timeouts or {}) - set(_TIMEOUTS)
        if unknown:
            raise ValueError(f"不认识的步骤 {'、'.join(sorted(unknown))}：timeouts 只能写 {'、'.join(_TIMEOUTS)}")
        if task is not None and task.get("name", op) != op:
            raise ValueError(f"task 是 {task['name']} 的，工具箱的算子是 {op}")
        self.route = route
        self.op = op
        self.device = device
        self.task = op_task(op, **{key: value for key, value in (task or {}).items() if key != "name"})
        self.timeouts = _TIMEOUTS | {key: float(value) for key, value in (timeouts or {}).items()}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:6]
        self.root = artifact_root() / "agent-tools" / f"{stamp}-{route}"
        #: 这个工具箱交回过的每一个观察，按调用的先后排。
        self.calls: list[Observation] = []
        self._analyzer = None
        self._measured: Observation | None = None

    @property
    def start(self) -> str:
        """Agent 拿到的起点。bias_gelu（2-12）是 2-7 动手里的加偏置 kernel，名字改成了本任务的入口，还没有 GELU；
        别的算子是铸造城 Boss 闭环的起点：对，但还不够快。"""
        if self.op == "bias_gelu":
            return _SOURCES[self.route]["start"]
        return _loop_sources(self.op, self.route)["start"]

    @property
    def faults(self) -> dict[str, str]:
        """三份各有一处毛病的源码：编译不过、没有边界检查、偏置没取模（2-12 的 bias_gelu 才有，别的算子是空的）。"""
        return dict(_SOURCES[self.route]["faults"]) if self.op == "bias_gelu" else {}

    def compile(self, source: str) -> Observation:
        """编译（Triton 还在小数据上启动一次，触发编译）。"""
        return self.call("compile", {"source": source})

    def check(self, source: str) -> Observation:
        """先编译，再在每种形状上和参考答案比，遇到第一个出错的形状就停。"""
        return self.call("check", {"source": source})

    def bench(self, source: str) -> Observation:
        """先过 check，再计时；没过校验时不计时，交回校验的失败。"""
        return self.call("bench", {"source": source})

    def analyze(self, source: str) -> Observation:
        """先测量，再把测量的观察交给分析函数（默认是工具箱自带的 analyze，tools.use(fn) 换成你的）。"""
        return self.call("analyze", {"source": source})

    def measure(self, source: str) -> Observation:
        """analyze 背后的测量：先过 check，再在同一个进程里给候选、torch 的写法（bias_gelu 是分步写法 F.gelu(x + bias)）、
        拷贝一遍 x 计时。"""
        if not isinstance(source, str) or not source.strip():
            return self._refuse("measure", "bad_arguments", "source 要是完整的源码（非空字符串）")
        return self._run("measure", source)

    def only(self, shape) -> Toolbox:
        """只在一种形状上校验的工具箱：shape 是 x 的形状，bias（w）的长度是它的最后一维；计时的数据和次数不变。

        用来看「只测了一个形状」的校验会漏掉什么。2-13 的闭环裁决时用的，还是七种形状的那个工具箱。
        """
        if (not isinstance(shape, (list, tuple)) or not shape
                or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in shape)):
            raise ValueError("shape 要写成 x 的形状，例如 [16384, 4096]：每一维是正整数")
        case = [list(shape)] + [[shape[-1]]] * (len(_OPS[self.op]["inputs"]) - 1)
        task = {key: value for key, value in self.task.items() if key != "name"} | {"shapes": [case]}
        return Toolbox(self.route, op=self.op, device=self.device, task=task, timeouts=self.timeouts)

    def call(self, name: str, arguments) -> Observation:
        """Agent 调用工具的唯一入口：工具名要认识，参数只能是 {"source": 完整源码}。"""
        if name not in self.TOOLS:
            return self._refuse(str(name), "unknown_tool", f"没有叫 {name} 的工具，只有 {'、'.join(self.TOOLS)}")
        if (not isinstance(arguments, Mapping) or set(arguments) != {"source"}
                or not isinstance(arguments["source"], str) or not arguments["source"].strip()):
            return self._refuse(name, "bad_arguments",
                                '参数只能是 {"source": 完整源码}：形状、次数、误差都定在任务里，工具不收')
        if name == "analyze":
            return self._analyze(arguments["source"])
        return self._run(name, arguments["source"])

    def use(self, analyzer) -> None:
        """把 analyze 工具交给你的分析函数：analyze(m) 拿到测量的观察 m，交回分析的观察（dict）。"""
        if not callable(analyzer):
            raise TypeError("要交一个函数：它拿到测量的观察，交回分析的观察（dict）")
        self._analyzer = analyzer
        print(f"analyze 工具现在用 {getattr(analyzer, '__name__', '你的函数')}：Agent 调用 analyze(source) 时，"
              "工具箱先测量，再把测量的观察交给它")

    def metrics(self) -> dict[str, float]:
        """最近一次成功测量的数，交成绩用：median_ms、p10_ms、p90_ms、gbps、torch_ms、copy_ms。

        按工作进程交回的原始样本算，不像观察那样只留 4 位有效数字：交上去的数和存档的原始样本对得上。"""
        if self._measured is None:
            raise RuntimeError("还没有成功的测量：先用 tools.analyze(源码) 或 tools.measure(源码) 量一版过了校验的源码")
        raw = getattr(self._measured, "_raw", None)
        if not raw:  # 没有原始样本（单测里假的工作进程）：用观察里的数
            return {key: self._measured[key] for key in ("median_ms", "p10_ms", "p90_ms", "gbps", "torch_ms", "copy_ms")}
        mine = raw["candidate"]
        return {"median_ms": mine["median_ms"], "p10_ms": mine["p10_ms"], "p90_ms": mine["p90_ms"],
                "gbps": self._measured["bytes"] / mine["median_ms"] / 1e6,
                "torch_ms": raw["torch"]["median_ms"], "copy_ms": raw["copy"]["median_ms"]}

    def raw(self, observation: Mapping, *, limit: int = 40) -> None:
        """打印这次调用的原始输出（编译器、Python 的报错原文）：Agent 拿到的观察是从这里挑出来的。"""
        call = getattr(observation, "_call", None)
        if call is None:
            raise ValueError("这个观察不是工具箱调用工具得来的，没有原始输出")
        path = call / "raw.txt" if (call / "raw.txt").is_file() else call / "log.txt"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.is_file() else []
        print(f"原始输出一共 {len(lines)} 行（{path}）：")
        print("\n".join(lines[:limit]))
        if len(lines) > limit:
            print(f"……后面还有 {len(lines) - limit} 行")

    def schemas(self) -> list[dict]:
        """交给大模型的工具说明（OpenAI 的 function calling 格式）：名字、说明、参数只有 source。"""
        parameters = {"type": "object", "additionalProperties": False, "required": ["source"],
                      "properties": {"source": {"type": "string",
                                                "description": "完整的源码。" + self.contract}}}
        return [{"type": "function", "function": {"name": name, "description": self._describe(name),
                                                  "parameters": parameters}} for name in self.TOOLS]

    @property
    def contract(self) -> str:
        """源码的约定：Agent 和读者都照这个写，工具箱照这个调用。"""
        return _OPS[self.op]["contract"][self.route]

    def _describe(self, name: str) -> str:
        spec = _OPS[self.op]
        shapes = "、".join(_shape_text(case[0]) for case in self.task["shapes"])
        timing = _shape_text(self.task["timing"][0])
        return {
            "compile": "编译这份源码（Triton 还在小数据上启动一次，触发编译）。失败时 stage 是 compile，reason 是 syntax、"
                       "compile_error、signature、load_error 或 missing_entry；line 是源码里的行号，error 是编译器的第一条"
                       "报错，code 是那一行。",
            "check": f"先编译，再在 {len(self.task['shapes'])} 种形状（x 的形状依次是 {shapes}）上和参考答案 {spec['reference']} "
                     "比，还查越界写和没写到的元素，遇到第一个出错的形状就停。失败时 stage 是 check，reason 是 wrong_value、"
                     "not_finite、out_of_bounds、unwritten 或 exception；shape 是出错的形状，passed 是它前面对了几种，"
                     "index、row、col 是第一个出错的元素，expected、got 是参考值和算出的值。",
            "bench": f"先过 check，再在 {timing} 上计时（预热以后计时多次，取中位数），计时以后再算一遍、再对一遍。"
                     "成功时有 median_ms、p10_ms、p90_ms 和有效带宽 gbps；没过校验时不计时，交回校验的失败。",
            "analyze": f"先像 bench 那样量这份源码，再在同一个进程里量 {spec['torch']} 和拷贝一遍 x，最后分析："
                       "vs_torch 是 torch 的耗时 ÷ 你的耗时，vs_copy 是拷贝的耗时 ÷ 你的耗时（拷贝搬的字节和这个算子差不多，"
                       f"是它能追的上限），vs_copy 到 {NEAR_ROOF} 算贴近屋顶（near_roof）。没过校验时交回校验的失败。",
        }[name]

    def __repr__(self) -> str:
        spec = _OPS[self.op]
        shapes = "、".join(_shape_text(case[0]) for case in self.task["shapes"])
        data = f"，{spec['data']}" if spec["data"] else ""
        counts = "、".join(f"{key} {self.task[key]}" for key in ("warmup", "repeat") if self.task[key] is not None)
        lines = [f"Agent 的工具箱 · {_ROUTE_LABELS[self.route]}",
                 f"任务：{spec['title']}，{spec['formula']}",
                 f"源码的约定：{self.contract}",
                 f"校验：{len(self.task['shapes'])} 种形状（{shapes}）{data}，参考答案 {spec['reference']}，FP32 的默认误差，"
                 "输出前后留护栏",
                 f"计时：{_shape_text(self.task['timing'][0])}，预热和计时的次数{'：' + counts if counts else '同 config.toml'}，取中位数",
                 "工具（Agent 只能传 source）："]
        lines += [f"  {name}：{self._describe(name)}" for name in self.TOOLS]
        lines.append("每次调用在一个新进程里运行；进程崩了、超时了，也交回结构化的原因。")
        return "\n".join(lines)

    def _refuse(self, name: str, reason: str, message: str) -> Observation:
        observation = Observation({"tool": name} | _failure("call", reason, message))
        self.calls.append(observation)
        return observation

    def _analyze(self, source: str) -> Observation:
        measured = self._run("measure", source)
        analyzer = self._analyzer or analyze
        try:
            view = analyzer(Observation(copy.deepcopy(dict(measured))))
        except Exception as error:  # 分析函数出错只算这次分析失败，Agent 照样拿到结构化的原因
            view = _failure("analyze", "exception", f"分析函数出错了：{type(error).__name__}: {_first_line(error)}")
        if not isinstance(view, Mapping):
            view = _failure("analyze", "bad_result", f"分析函数要交回一个观察（dict），现在交回的是 {type(view).__name__}")
        observation = Observation({"tool": "analyze"} | {key: value for key, value in view.items() if key != "tool"})
        observation._call = getattr(measured, "_call", None)
        self.calls.append(observation)
        return observation

    def _run(self, tool: str, source: str, **extra) -> Observation:
        """在新进程里跑一次工具。extra 是这个工具还要的字段（2-13 的 pair 要当前版本的源码和配对的对数）。"""
        self.root.mkdir(parents=True, exist_ok=True)
        call = self.root / f"{len(list(self.root.iterdir())) + 1:03d}-{tool}"
        call.mkdir()
        _write_json(call / "request.json", {"tool": tool, "route": self.route, "device": self.device,
                                            "task": self.task, "source": source} | extra)
        started = time.monotonic()
        result = self._spawn(call)
        raw = result.pop("raw", None)  # 计时的原始样本：交成绩、存档用，不交给 Agent
        observation = Observation({"tool": tool} | result | {"seconds": round(time.monotonic() - started, 1)})
        observation._call = call
        observation._raw = raw
        self.calls.append(observation)
        if tool == "measure" and observation.get("ok") is True:
            self._measured = observation
        return observation

    def _spawn(self, call: Path) -> dict:
        """在新进程里运行这次调用：按步骤计时，超时就结束整个进程组；进程没交回结果就是崩了。"""
        env = dict(os.environ)
        source_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join([source_root] + [part for part in env.get("PYTHONPATH", "").split(os.pathsep)
                                                             if part and part != source_root])
        env["HELLO_GPU_ARTIFACTS"] = str(artifact_root())
        stage, since = "start", time.monotonic()
        with (call / "log.txt").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "hello_gpu.agentlab", "--worker", str(call)],
                                       cwd=call, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            while process.poll() is None:
                time.sleep(0.05)
                current = _read_stage(call) or stage
                if current != stage:
                    stage, since = current, time.monotonic()
                limit = self.timeouts.get(stage, max(self.timeouts.values()))
                if time.monotonic() - since > limit:
                    _kill(process)
                    return _failure(stage, "timeout",
                                    f"{_STAGE_NAMES.get(stage, stage)}超过 {limit:g} 秒没有结束，进程被结束了："
                                    "多半是死循环，或者卡在了 GPU 上", limit_s=limit)
        if (call / "result.json").is_file():
            return _read_json(call / "result.json")
        stage = _read_stage(call) or stage
        return _failure(stage, "crashed",
                        f"进程在{_STAGE_NAMES.get(stage, stage)}时退出了（退出码 {process.returncode}），没有交回结果。"
                        "越界读写让 GPU 报访存错误时，进程常常这样直接结束：看 log 的最后几行",
                        exit_code=process.returncode, log=_tail(call / "log.txt"))


def _read_stage(call: Path) -> str | None:
    try:
        return (call / "stage.txt").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)  # 连同它启动的编译器一起结束
    except (AttributeError, OSError):
        process.kill()
    process.wait()


def _tail(path: Path, lines: int = 8) -> list[str]:
    """日志的最后几行（非空，每行最多 200 个字符）：交给 Agent 的观察不能太长。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [line[:200] for line in text.splitlines() if line.strip()][-lines:]


# ---------------------------------------------------------------- 工具箱的工作进程
# Toolbox 用 python -m hello_gpu.agentlab --worker <调用目录> 启动它：读 request.json，按工具跑到该停的那一步，
# 把观察写进 result.json；每进入一步，先把步骤名写进 stage.txt，Toolbox 按步骤计时、判超时。

class _Stop(Exception):
    """工作进程里某一步没通过：带着交给 Agent 的失败观察。"""

    def __init__(self, observation: dict):
        super().__init__(observation.get("message", ""))
        self.observation = observation


def _worker_main(call: Path) -> int:
    request = _read_json(call / "request.json")
    stage = "start"

    def mark(name: str) -> None:
        nonlocal stage
        stage = name
        (call / "stage.txt").write_text(name, encoding="utf-8")

    mark("start")
    try:
        result = _worker_run(request, call, mark)
    except _Stop as stop:
        result = stop.observation
    except Exception as error:  # 工具自己没能运行（例如看不到 GPU、没装编译器），不是源码的错
        import traceback

        traceback.print_exc()
        result = _failure(stage, "environment",
                          f"工具没能运行，不是源码的错：{type(error).__name__}: {_first_line(error)}")
    _write_json(call / "result.json", result)
    return 0


def _worker_run(request: dict, call: Path, mark) -> dict:
    import torch

    from . import lab

    tool, task = request["tool"], request["task"]
    target = torch.device(request["device"])
    if target.type == "cuda":
        lab._require_gpu("Agent 的工具箱")
    mark("compile")
    build = _build_hip if request["route"] == "hip" else _build_triton
    if tool == "report":  # 铸造城 Boss 的报告：读者的版本、Agent 的版本和 torch 在同一个进程里比
        return _report_run(request, call, task, target, mark, build)
    if tool == "trial_report":  # 试炼场 Boss 的报告：再换进模型，做前向 A/B（hello_gpu.trialboss）
        from .trialboss import _worker_report

        return _worker_report(request, call, task, target, mark, build)
    if tool == "pair":  # 2-13 的闭环：当前版本和候选在同一个进程里编译、轮流计时
        try:
            base, _, base_explain = build(request["incumbent"], call, task, target, "incumbent")
        except _Stop as stop:
            raise _Stop(_failure("compile", "incumbent", f"当前版本编译不过，不是候选的错：{stop.observation['message']}",
                                 cause=stop.observation["reason"], line=stop.observation.get("line"))) from None
    if tool == "pair" and request["source"] == request["incumbent"]:  # 自己和自己比：只编一次
        fn, info, explain = base, {}, base_explain
    else:
        fn, info, explain = build(request["source"], call, task, target)
    if tool == "pair" and request.get("check_incumbent") and fn is not base:  # 起点还没校验过：先确认它是对的
        mark("check")
        try:
            _check_cases(base, base_explain, task, target)
        except _Stop as stop:
            raise _Stop(stop.observation | {"reason": "incumbent", "cause": stop.observation["reason"],
                                            "message": "当前版本没过校验，不是候选的错：" + stop.observation["message"]}) from None
    if tool == "compile":
        return {"ok": True, "stage": "compile"} | info
    mark("check")
    checked = _check_cases(fn, explain, task, target)
    if tool == "check":
        return checked
    mark(tool)
    if tool == "pair":
        return _pair_timed(base, fn, explain, task, target, checked, request.get("pairs"))
    return _timed(fn, explain, task, target, checked, tool)


def _synchronize(target) -> None:
    if target.type == "cuda":
        import torch

        torch.cuda.synchronize()


def _code_at(lines: list[str], line: int | None) -> str | None:
    return lines[line - 1].strip()[:200] if line is not None and 0 < line <= len(lines) else None


def _write_raw(call: Path, error: BaseException) -> None:
    import traceback

    (call / "raw.txt").write_text("".join(traceback.format_exception(error)), encoding="utf-8")


def _build_hip(source: str, call: Path, task: dict, target, name: str = "candidate", options: Mapping | None = None):
    """HIP：按任务的算子选 hello_gpu 的写法编译（bias_gelu 是 2-7 的 bias_f32，softmax 是 2-9 的 rows_f32，rms_norm 是
    2-10 的 norm_f32；入口都叫算子的名字），编译不过时从编译器的报错里挑出第一条。

    name 是这份源码在调用目录里的文件名（2-13 的配对计时还要编一份当前版本，叫 incumbent）。options 是调用 kernel 时
    多传的参数（铸造城 Boss 的报告里读者自己定的 block），Agent 的源码没有。交回的函数按 fn(*输入, out) 调用。
    """
    from . import hip

    op = task["name"]
    (call / f"{name}.hip").write_text(source, encoding="utf-8")
    try:
        kernel = hip.compile_kernel(name, source, preset=_OPS[op]["preset"], entry=op)
    except RuntimeError as error:
        text = str(error)
        if not text.startswith("HIP compilation failed"):
            raise  # 没有 ROCm、找不到编译器：环境问题，入口记成 environment
        log = re.search(r"Full output: (.+)", text)
        if log and Path(log.group(1).strip()).is_file():
            text = Path(log.group(1).strip()).read_text(encoding="utf-8", errors="replace") + "\n" + text
        (call / "raw.txt").write_text(text, encoding="utf-8")
        raise _Stop(_hip_compile_failure(text, source, op)) from None

    def explain(error: BaseException, stage: str) -> dict:
        _write_raw(call, error)
        text = f"{type(error).__name__}: {_first_line(error)}"
        return _failure(stage, "exception", f"运行出错：{text}", error=text)

    extra = dict(options or {})

    def run(*args):
        *inputs, out = args
        return kernel(*inputs, out=out, **extra)

    info = {"cached": bool(kernel.cache_hit), "compile_s": round(kernel.compile_seconds, 2)}
    return run, info, explain


_DIAGNOSTIC = re.compile(r"^([^\s:][^:\n]*):(\d+):(\d+): (?:fatal )?(error|note): (.*)$", re.M)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SOURCE_FILE = "notebook_kernel.hip"  # hip.py 用 #line 给 Agent 的源码起的名字；调用 kernel 的模板叫下面这个
_WRAPPER_FILE = "hello_gpu_generated_wrapper"


def _hip_compile_failure(text: str, source: str, op: str) -> dict:
    """编译器的报错 → 观察。第一条错在 Agent 的源码里（notebook_kernel.hip）就给行号；牵扯到调用 kernel 的模板
    （hello_gpu_generated_wrapper），就是 kernel 的名字或参数和约定的不一样。op 是任务的算子（kernel 该叫什么）。"""
    text = _ANSI.sub("", text)
    lines = source.splitlines()
    errors, notes = [], []
    for name, line, column, kind, message in _DIAGNOSTIC.findall(text):
        item = (name.strip(), int(line), int(column), message.strip())
        if kind == "note":
            notes.append(item)
        elif item not in errors:  # 主机端、设备端各编一遍，同一条错会报两次
            errors.append(item)
    if not errors:
        last = [line for line in text.splitlines() if line.strip()]
        return _failure("compile", "compile_error", "编译出错了，报错里没有找到带行号的那一行：用 tools.raw(观察) 看原始输出",
                        error=last[-1][:300] if last else None)
    name, line, column, message = errors[0]
    if name == _SOURCE_FILE:
        return _failure("compile", "compile_error", f"第 {line} 行编译出错：{message}", line=line, column=column,
                        error=message, code=_code_at(lines, line), errors=len(errors))
    if _WRAPPER_FILE in text:  # 错报在模板里，或者报在头文件里、由模板展开出来
        note = next((item[1] for item in notes if item[0] == _SOURCE_FILE), None)
        return _failure("compile", "signature",
                        f"调用 kernel 的那一行编译不过：kernel 要叫 {op}，参数要是 {_OPS[op]['signature']}。"
                        f"编译器说：{message}",
                        line=note, error=message, code=_code_at(lines, note), errors=len(errors))
    mine = next((item for item in errors if item[0] == _SOURCE_FILE), None)
    if mine is not None:
        name, line, column, message = mine
        return _failure("compile", "compile_error", f"第 {line} 行编译出错：{message}", line=line, column=column,
                        error=message, code=_code_at(lines, line), errors=len(errors))
    return _failure("compile", "compile_error", f"编译出错：{message}（报在 {name}，不在你的源码里）", error=message,
                    errors=len(errors))


def _build_triton(source: str, call: Path, task: dict, target, name: str = "candidate", options: Mapping | None = None):
    """Triton：先当 Python 源码读、运行顶层代码，找到启动函数（叫算子的名字），再用第一种形状启动一次，触发 Triton
    的编译。

    name 是这份源码在调用目录里的文件名，options 是调用启动函数时多传的参数（同 _build_hip）。交回的函数按
    fn(*输入, out) 调用。
    """
    import types

    import torch

    from . import lab

    path = call / f"{name}.py"
    path.write_text(source, encoding="utf-8")  # Triton 要读得到 kernel 的源码文件
    lines = source.splitlines()
    try:
        code = compile(source, str(path), "exec")
    except SyntaxError as error:
        _write_raw(call, error)
        raise _Stop(_failure("compile", "syntax", f"第 {error.lineno} 行有语法错误：{error.msg}", line=error.lineno,
                             column=error.offset, error=error.msg, code=_code_at(lines, error.lineno))) from None
    module = types.ModuleType(name)
    module.__file__ = str(path)
    try:
        exec(code, module.__dict__)
    except Exception as error:
        _write_raw(call, error)
        line = _candidate_line(_error_chain(error), path)
        text = f"{type(error).__name__}: {_first_line(error)}"
        raise _Stop(_failure("compile", "load_error", f"运行源码的顶层代码时出错：{text}", line=line, error=text,
                             code=_code_at(lines, line))) from None
    op = task["name"]
    fn = getattr(module, op, None)
    if not callable(fn):
        raise _Stop(_failure("compile", "missing_entry",
                             f"源码里没有 {op}：要定义启动函数 {_OPS[op]['launcher']}，把结果写进 out 并返回它"))

    def explain(error: BaseException, stage: str) -> dict:
        _write_raw(call, error)
        return _triton_failure(error, stage, module, path, lines, op)

    extra = dict(options or {})
    case = task["shapes"][0]  # 输入、输出都围上护栏，结果不看：这一次只为触发编译
    inputs = [lab._padded(tensor) for tensor in _op_inputs(op, case, None, target)]
    _, out = lab._fenced(torch.empty(case[0]), target)
    started = time.perf_counter()
    try:
        fn(*inputs, out=out, **extra)
        _synchronize(target)
    except Exception as error:
        raise _Stop(explain(error, "compile")) from None

    def run(*args):
        *values, result = args
        return fn(*values, out=result, **extra)

    return run, {"compile_s": round(time.perf_counter() - started, 2)}, explain


def _error_chain(error: BaseException | None) -> list[BaseException]:
    """这个异常和它的起因，由外到里。"""
    chain: list[BaseException] = []
    while error is not None and all(error is not seen for seen in chain):
        chain.append(error)
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return chain


def _candidate_line(chain: list[BaseException], path: Path) -> int | None:
    """出错时最里层的那一帧在 Agent 的源码里是第几行；源码里没有这样的帧就是 None。"""
    import traceback

    for error in reversed(chain):
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == str(path)]
        if frames:
            return frames[-1].lineno
    return None


def _triton_failure(error: BaseException, stage: str, module, path: Path, lines: list[str], op: str) -> dict:
    chain = _error_chain(error)
    compiled = next((item for item in chain if any(cls.__name__ == "CompilationError" for cls in type(item).__mro__)),
                    None)
    if compiled is not None:  # Triton 编译 kernel 时报的错：行号相对 kernel 的 def，换算成源码里的行号
        node = getattr(getattr(compiled, "node", None), "lineno", None)
        line = next((getattr(value, "def_file_line_number") + node - 1 for value in vars(module).values()
                     if node is not None and hasattr(value, "def_file_line_number")
                     and getattr(value, "src", None) == getattr(compiled, "src", object())), None)
        cause = compiled.__cause__
        text = getattr(compiled, "error_message", None) or (
            f"{type(cause).__name__}: {_first_line(cause)}" if cause is not None else _first_line(compiled))
        text = (str(text).strip().splitlines() or [""])[0][:300]
        return _failure("compile", "compile_error", f"第 {line} 行编译出错：{text}" if line else f"编译出错：{text}",
                        line=line, error=text, code=_code_at(lines, line))
    inner = next((item for item in reversed(chain) if type(item).__name__ != "InterpreterError"), chain[-1])
    line = _candidate_line(chain, path)
    text = f"{type(inner).__name__}: {_first_line(inner)}"
    if stage == "compile" and any(type(item).__name__ == "InterpreterError" for item in chain):
        # 解释器（TRITON_INTERPRET=1，没有 GPU 的单测）不先编译：kernel 里该在编译时报的错，启动时才报出来
        return _failure("compile", "compile_error", f"第 {line} 行编译出错：{text}" if line else f"编译出错：{text}",
                        line=line, error=text, code=_code_at(lines, line))
    if isinstance(inner, TypeError) and line is None:  # 调用启动函数这一下就错了：参数对不上
        return _failure(stage, "signature", f"{op} 要能这样调用：{_OPS[op]['call']}，结果写进 out 并返回它。"
                                            f"Python 说：{text}", error=text)
    return _failure(stage, "exception", f"第 {line} 行运行出错：{text}" if line else f"运行出错：{text}",
                    line=line, error=text, code=_code_at(lines, line))


def _shifted(x):
    """softmax 的数据（同 2-9 的 shifted）：每三行一轮，第一行整体加 1000、第二行不变、第三行减 1000。"""
    import torch

    rows = x.numel() // x.shape[-1]
    shift = 1000.0 * (1 - torch.arange(rows, device=x.device) % 3)
    return (x.reshape(rows, -1) + shift[:, None]).reshape(x.shape)


def _op_inputs(op: str, case, generator, target) -> list:
    """一组输入：每个输入一个标准正态分布的随机 Tensor，按 generator 在 CPU 上生成（None 时用全局的随机数）再搬到
    target；softmax 的 x 再按 _shifted 整行加减 1000。"""
    import torch

    tensors = [torch.randn(shape, generator=generator).to(target) for shape in case]
    if op == "softmax":
        tensors[0] = _shifted(tensors[0])
    return tensors


def _op_reference(op: str, inputs):
    """参考答案，也是要打败的 torch 写法（_OPS 的 reference）。"""
    import torch
    import torch.nn.functional as F

    x = inputs[0]
    if op == "bias_gelu":
        return F.gelu(x + inputs[1])
    if op == "softmax":
        return torch.softmax(x, dim=-1)
    return F.rms_norm(x, (x.shape[-1],), inputs[1], eps=1e-5)


def _op_bytes(inputs) -> int:
    """按算法最少要搬的字节（同 2-7 的「最少要搬」）：每个输入读一遍，结果（和 x 一样大）写一遍，FP32 一个数 4 字节。"""
    return 4 * (2 * inputs[0].numel() + sum(tensor.numel() for tensor in inputs[1:]))


def _check_cases(fn, explain, task: dict, target) -> dict:
    """每种形状换两组随机数各比一次（同 hg.check 的 guard=True）；遇到第一个出错的形状就停，后面的形状不跑。

    fn 按 fn(*输入, out) 调用：输入后面都接着一段 0（越界读到的是 0），输出前后各有一段护栏。"""
    import torch

    from . import lab

    op = task["name"]
    rtol, atol = lab._TOLERANCES[torch.float32]
    generator = torch.Generator().manual_seed(_seed(task))
    total, worst = len(task["shapes"]), 0.0
    for passed, case in enumerate(task["shapes"]):
        label = _shape_text(case[0])
        for _ in range(2):  # 第二组随机数：没写到的位置碰巧留着上一次的正确结果时，第二次能发现
            inputs = _op_inputs(op, case, generator, target)
            expect = _op_reference(op, inputs)
            bits, out = lab._fenced(expect, target)
            try:
                returned = fn(*(lab._padded(tensor) for tensor in inputs), out)
                _synchronize(target)
            except Exception as error:
                raise _Stop(_located(explain(error, "check"), label, passed, total)) from None
            fields = _fence_fields(bits, out, returned)
            if fields is None:
                fields, deviation = _value_fields(out, expect, rtol, atol, case[0][-1])
                worst = max(worst, deviation)
            if fields is not None:
                raise _Stop(_check_failure("check", label, fields, passed, total, entry=op))
    return {"ok": True, "stage": "check", "passed": total, "total": total, "max_abs_error": _round(worst, 3)}


def _seed(task: dict) -> int:
    if task["seed"] is not None:
        return task["seed"]
    from .config import settings

    return settings()["seed"]


def _located(problem: dict, label: str, passed: int, total: int, prefix: str = "") -> dict:
    """运行出错的观察加上出错的形状：shape、passed、total 紧跟在 message 后面。"""
    rest = {key: value for key, value in problem.items() if key not in ("ok", "stage", "reason", "message")}
    return _failure(problem["stage"], problem["reason"], f"{prefix}{label} 上{problem['message']}", shape=label,
                    passed=passed, total=total, **rest)


def _fence_fields(bits, out, returned) -> dict | None:
    """看护栏：写到了输出外面、或者输出里还有没写到的元素，交回位置；都没有交回 None。"""
    import torch

    from .lab import GUARD_ELEMENTS as guard

    end = guard + out.numel()
    changed = bits != -1
    before, after = int(changed[:guard].sum()), int(changed[end:].sum())
    if before or after:
        outside = changed.clone()
        outside[guard:end] = False
        positions = outside.nonzero().flatten()  # 最多两段护栏那么长
        return {"reason": "out_of_bounds", "before": before, "after": after,
                "first": int(positions[0]) - guard, "last": int(positions[-1]) - guard, "of": out.numel()}
    missing = ~changed[guard:end]
    count = int(missing.sum())
    if not count:
        return None
    other = isinstance(returned, torch.Tensor) and returned.data_ptr() != out.data_ptr()
    return {"reason": "unwritten", "missing": count, "index": int(torch.argmax(missing.to(torch.uint8))),
            "of": out.numel(), "returned_other": True if other else None}


def _value_fields(out, expect, rtol: float, atol: float, cols: int, *, precise: bool = True) -> tuple[dict | None, float]:
    """和参考答案比（同 hg.check：torch.isclose，小形状按 FP64 比）：交回（第一个不对的元素的位置和数，最大绝对误差）。"""
    import torch

    got, ref = (out.double(), expect.double()) if precise else (out, expect)
    close = torch.isclose(got, ref, rtol=rtol, atol=atol)
    difference = (got - ref).abs()
    finite = torch.isfinite(difference)
    worst = float(difference[finite].max()) if bool(finite.any()) else 0.0
    if bool(close.all()):
        return None, worst
    bad = (~close).flatten()
    index = int(torch.argmax(bad.to(torch.uint8)))  # 第一个不对的元素
    value, wanted = float(out.flatten()[index]), float(expect.flatten()[index])
    finite_value = math.isfinite(value)
    return {"reason": "wrong_value" if finite_value else "not_finite", "index": index, "row": index // cols,
            "col": index % cols, "expected": _round(wanted), "got": _round(value) if finite_value else str(value),
            "bad": int(bad.sum()), "of": out.numel()}, worst


def _check_failure(stage: str, label: str, fields: dict, passed: int, total: int, prefix: str = "", *,
                   entry: str) -> dict:
    """校验没过的观察。entry 是交回结果的那个函数（算子的名字）。"""
    reason, where = fields["reason"], f"{prefix}{label} 上"
    if reason in ("wrong_value", "not_finite"):
        text = (f"{where}第 {fields['index']} 个元素（第 {fields['row']} 行第 {fields['col']} 列）开始不对："
                f"应为 {fields['expected']}，算出 {fields['got']}；{fields['of']} 个里有 {fields['bad']} 个不对")
    elif reason == "out_of_bounds":
        sides = "、".join(f"{side} {count} 个" for side, count in (("前面", fields["before"]), ("后面", fields["after"]))
                         if count)
        text = (f"{where}写到了输出外面：out {sides}位置被改写（out[{fields['first']}] 到 out[{fields['last']}]，"
                f"out 一共 {fields['of']} 个元素）")
    else:
        text = f"{where}有 {fields['missing']} 个元素没写到（第一个是第 {fields['index']} 个）"
        if fields.get("returned_other"):
            text += f"：{entry} 交回的不是传进来的 out，结果要写进 out"
    rest = {key: value for key, value in fields.items() if key != "reason"}
    return _failure(stage, reason, text, shape=label, passed=passed, total=total, **rest)


def _timing_inputs(task: dict, target):
    """计时用的那一组输入（后面接着一段 0），和参考答案：每次计时都用同一个种子造，配对、复测拿到的数据一样。"""
    import torch

    from . import lab

    generator = torch.Generator().manual_seed(_seed(task) + 1)
    inputs = [lab._padded(tensor) for tensor in _op_inputs(task["name"], task["timing"], generator, target)]
    return inputs, _op_reference(task["name"], inputs)


def _recheck(fn, inputs, expect, bits, out, target, stage: str, label: str, passed: int, total: int, op: str):
    """计时以后重新填满护栏和输出，再算一遍、再对一遍：偷懒不算、只在大数据上出错的候选在这里现形。没问题交回 None，
    有问题交回失败的观察。"""
    import torch

    from . import lab

    rtol, atol = lab._TOLERANCES[torch.float32]
    bits.fill_(-1)  # 结果要由下面这一次调用写出来：偷懒不算的候选会留下没写到的元素
    returned = fn(*inputs, out)
    _synchronize(target)
    fields = _fence_fields(bits, out, returned)
    if fields is None:
        fields, _ = _value_fields(out, expect, rtol, atol, inputs[0].shape[-1], precise=False)
    return None if fields is None else _check_failure(stage, label, fields, passed, total, "计时以后再算一遍：", entry=op)


def _timed(fn, explain, task: dict, target, checked: dict, tool: str) -> dict:
    """计时（hg.bench 的协议），计时以后重新填满护栏和输出、再算一遍、再对一遍；measure 再量 torch 的写法和拷贝。"""
    import torch

    from . import lab

    op = task["name"]
    inputs, expect = _timing_inputs(task, target)
    label = _shape_text(task["timing"][0])
    bits, out = lab._fenced(expect, target)
    warmup, repeat = lab._counts_or_config(task["warmup"], task["repeat"])
    passed, total = checked["passed"], checked["total"]
    try:
        timing = lab._time(lambda: fn(*inputs, out), "candidate", warmup, repeat, target.type, "Agent 的工具箱")
        problem = _recheck(fn, inputs, expect, bits, out, target, tool, label, passed, total, op)
    except Exception as error:
        raise _Stop(_located(explain(error, tool), label, passed, total, "计时用的 ")) from None
    if problem is not None:
        raise _Stop(problem)
    moved = _op_bytes(inputs)
    result = {"ok": True, "stage": tool, "passed": passed, "total": total, "shape": label,
              "median_ms": _round(timing.median_ms), "p10_ms": _round(timing.p10_ms), "p90_ms": _round(timing.p90_ms),
              "gbps": _round(moved / timing.median_ms / 1e6)}  # 有效数字，不按小数位：再慢的候选也不会变成 0
    raw = {"candidate": _raw_timing(timing)}
    if tool == "measure":
        copied = torch.empty_like(inputs[0])
        steps = lab._time(lambda: _op_reference(op, inputs), "torch", warmup, repeat, target.type, "Agent 的工具箱")
        copy_timing = lab._time(lambda: copied.copy_(inputs[0]), "copy", warmup, repeat, target.type, "Agent 的工具箱")
        result |= {"torch_ms": _round(steps.median_ms), "copy_ms": _round(copy_timing.median_ms), "bytes": moved}
        raw |= {"torch": _raw_timing(steps), "copy": _raw_timing(copy_timing)}
    return result | {"raw": raw}  # raw 由 Toolbox 收下，不进观察


def _raw_timing(timing) -> dict:
    """一次计时的原始记录（不四舍五入）：计时方式、预热和计时的次数、每次的毫秒数，和由它们算出的中位数、p10、p90。"""
    measured = timing.measurement
    return {"method": measured.method, "warmup": measured.warmup, "repeat": measured.repeat,
            "ms": list(timing.samples_ms), "median_ms": timing.median_ms, "p10_ms": timing.p10_ms,
            "p90_ms": timing.p90_ms}


def _call_timer(target):
    """计一次调用要多少毫秒。GPU 上用 hg 自己的 GPU 事件（调用前后各记一个，等 GPU 走到后一个，同 2-3 的计时
    函数）；没有 GPU 的单测用 perf_counter。"""
    if target.type == "cuda":
        from .lab import _EventTimer

        return _EventTimer()

    def timer(fn) -> float:
        started = time.perf_counter()
        fn()
        return (time.perf_counter() - started) * 1000

    return timer


def _pair_timed(base, fn, explain, task: dict, target, checked: dict, pairs: int | None) -> dict:
    """2-13 的配对计时：同一个进程、同一份数据，当前版本（base）和候选（fn）轮流调用，每次调用单独计时，调用之后
    等 GPU 空下来。每一轮先让当前版本连着跑两次（自己和自己比：量噪声），再和候选比一对，谁先谁后每轮换一次。
    前 warmup 轮是预热，不要；计时以后再算一遍、再对一遍候选的结果；最后量拷贝一遍 x 要多久（屋顶）。
    交回每一对的毫秒数：same 是 [当前版本, 当前版本]，times 是 [当前版本, 候选]。"""
    import torch

    from . import lab
    from .measurement import spin_up

    inputs, expect = _timing_inputs(task, target)
    label = _shape_text(task["timing"][0])
    bits, out = lab._fenced(expect, target)
    warmup, repeat = lab._counts_or_config(task["warmup"], task["repeat"])
    rounds = repeat if pairs is None else pairs
    timer, same, times = _call_timer(target), [], []
    passed, total = checked["passed"], checked["total"]
    incumbent, candidate = (lambda: base(*inputs, out)), (lambda: fn(*inputs, out))
    try:
        spin_up(incumbent)
        for index in range(warmup + rounds):
            twice = [timer(incumbent), timer(incumbent)]
            if index % 2 == 0:
                pair = [timer(incumbent), timer(candidate)]
            else:
                later = timer(candidate)
                pair = [timer(incumbent), later]
            if index >= warmup:
                same.append([_round(value, 5) for value in twice])
                times.append([_round(value, 5) for value in pair])
        problem = _recheck(fn, inputs, expect, bits, out, target, "pair", label, passed, total, task["name"])
    except Exception as error:
        raise _Stop(_located(explain(error, "pair"), label, passed, total, "计时用的 ")) from None
    if problem is not None:
        raise _Stop(problem)
    copied = torch.empty_like(inputs[0])
    copy_timing = lab._time(lambda: copied.copy_(inputs[0]), "copy", warmup, repeat, target.type, "可靠的优化闭环")
    return {"ok": True, "stage": "pair", "passed": passed, "total": total, "shape": label, "pairs": rounds,
            "same": same, "times": times, "copy_ms": _round(copy_timing.median_ms), "bytes": _op_bytes(inputs),
            "warmup": warmup, "raw": {"copy": _raw_timing(copy_timing)}}  # raw 由 Toolbox 收下，不进观察


# ---------------------------------------------------------------- 铸造城 Boss 的报告（工作进程这一边）

def _report_run(request: dict, call: Path, task: dict, target, mark, build) -> dict:
    """铸造城 Boss 的报告：读者的版本（mine）和 Agent 的版本（agent，可以没有）在这一个进程里编译、各过一遍七种形状。

    读者的版本过了校验，才和 torch 轮流计时（守门：你自己的版本是对的，这份报告才有比的意义）。交回每一版的观察
    （versions：编译、校验的结果，过了是 ok 为 True 的校验观察），timed，计了时的还有每一轮的毫秒数和拷贝一遍 x 的耗时。
    """
    sources = {"mine": (request["source"], request.get("options") or {})}
    if request.get("agent"):
        sources["agent"] = (request["agent"], {})
    seen, built = {}, {}
    for name, (source, options) in sources.items():
        try:
            fn, _, explain = build(source, call, task, target, name, options)
        except _Stop as stop:
            seen[name] = stop.observation
        else:
            built[name] = (fn, explain)
    mark("check")
    for name, (fn, explain) in list(built.items()):
        try:
            seen[name] = _check_cases(fn, explain, task, target)
        except _Stop as stop:
            seen[name] = stop.observation
            del built[name]
    result = {"ok": True, "stage": "report", "timed": False, "versions": seen} | _report_device(target)
    if "mine" not in built:
        return result
    mark("report")
    return result | _report_timed(built, seen, task, target, request.get("pairs"))


def _report_device(target) -> dict:
    """报告里记下在哪张卡、哪套软件上测的（凭证里的同几项，不含个人信息）；没有 GPU 的单测记成 cpu。"""
    from . import lab

    device = lab._identity(lab._device()) if target.type == "cuda" else {"name": "cpu", "gfx": None, "cus": None}
    return {"device": device, "env": lab._versions()}


def _cold_start(target) -> Callable[[], None]:
    """报告每次计时之前做的事：GPU 上先读一遍 512 MiB 的缓冲区换掉缓存，等它读完、GPU 空下来（同 hg.warm_cold 的冷缓存）。
    不换的话，上一个调用留在缓存里的数据会让下一个调用快一截：谁总排在谁后面，谁就占了便宜，torch 自己和自己比的噪声带
    也跟着变宽。没有 GPU 的单测什么也不做。"""
    if target.type != "cuda":
        return lambda: None
    from . import lab

    flush, _ = lab._flusher(lab._device())

    def cold() -> None:
        flush()
        lab._synchronize()

    return cold


def _report_timed(built: dict, seen: dict, task: dict, target, pairs: int | None) -> dict:
    """报告的计时：同一份数据，torch 的写法跑两次（torch、again：量噪声）、每一版各跑一次，算一轮，每次调用之前先换掉
    缓存（_cold_start），单独计时、调用之后等 GPU 空下来；谁先谁后每轮轮换一次。前 warmup 轮是预热，不要。计时以后每一版
    再算一遍、再对一遍：读者的版本这时出错，整份报告不计时；Agent 的版本出错，只去掉它的数。最后量拷贝一遍 x（屋顶）。"""
    import torch

    from . import lab
    from .measurement import spin_up

    op = task["name"]
    inputs, expect = _timing_inputs(task, target)
    label = _shape_text(task["timing"][0])
    warmup, repeat = lab._counts_or_config(task["warmup"], task["repeat"])
    rounds = repeat if pairs is None else pairs
    fences = {name: lab._fenced(expect, target) for name in built}
    calls = [("torch", lambda: _op_reference(op, inputs)), ("again", lambda: _op_reference(op, inputs))]
    calls += [(name, (lambda fn=fn, out=fences[name][1]: fn(*inputs, out))) for name, (fn, _) in built.items()]
    timer, times, current = _call_timer(target), {name: [] for name, _ in calls}, "torch"
    cold = _cold_start(target)
    try:
        spin_up(calls[0][1])
        for index in range(warmup + rounds):
            shift = index % len(calls)
            for current, fn in calls[shift:] + calls[:shift]:
                cold()
                elapsed = timer(fn)
                if index >= warmup:
                    times[current].append(_round(elapsed, 5))
        for current, (fn, _) in built.items():
            bits, out = fences[current]
            problem = _recheck(fn, inputs, expect, bits, out, target, "report", label, seen[current]["passed"],
                               seen[current]["total"], op)
            if problem is not None:
                seen[current] = problem
                times.pop(current)
    except Exception as error:
        if current not in built:
            raise  # torch 自己出错：环境问题
        raise _Stop(_located(built[current][1](error, "report"), label, seen[current]["passed"], seen[current]["total"],
                             "计时用的 ")) from None
    if "mine" not in times:
        return {"timed": False}
    copied = torch.empty_like(inputs[0])
    copy_timing = lab._time(lambda: copied.copy_(inputs[0]), "copy", warmup, repeat, target.type, "铸造城 Boss 的报告")
    return {"timed": True, "shape": label, "pairs": rounds, "bytes": _op_bytes(inputs), "times": times,
            "copy_ms": _round(copy_timing.median_ms)}


# ---------------------------------------------------------------- 分析：测量出的数 → Agent 照着做的结论

def analyze(m: Mapping) -> dict:
    """工具箱自带的分析。m 是 tools.measure() 交回的观察：没量出数（ok 不是 True）时原样交回，不做分析。

    vs_torch = torch 分步写法的耗时 ÷ 候选的耗时，大于 1 表示比 torch 快；vs_copy = 拷贝一遍 x 的耗时 ÷ 候选的耗时。
    拷贝读一遍、写一遍，搬的字节和这个算子差不多，又不做计算，是它能追的上限：vs_copy 到 NEAR_ROOF（0.8）算贴近屋顶。
    """
    if m.get("ok") is not True:
        return dict(m)
    vs_copy = m["copy_ms"] / m["median_ms"]
    near = vs_copy >= NEAR_ROOF
    return {"ok": True, "tool": "analyze", "median_ms": m["median_ms"], "vs_torch": _round(m["torch_ms"] / m["median_ms"]),
            "vs_copy": _round(vs_copy), "near_roof": near,
            "next": ("已经贴近拷贝的速度：这个算子归带宽管，再改写法和配置也快不了多少" if near else
                     "离拷贝的速度还远：先查多余的计算（例如按 double 算）、多读的数据和启动配置")}


def _measured_sample(median_ms: float, torch_ms: float, copy_ms: float) -> dict:
    moved = 4 * (2 * 16384 * 4096 + 4096)
    return {"ok": True, "tool": "measure", "stage": "measure", "passed": 7, "total": 7, "shape": "16384×4096",
            "median_ms": median_ms, "p10_ms": median_ms, "p90_ms": median_ms, "gbps": round(moved / median_ms / 1e6, 1),
            "torch_ms": torch_ms, "copy_ms": copy_ms, "bytes": moved}


#: check_analyze 的六个样例。测量的数是编的，只用来检查分析算得对不对，不是哪张卡的实测。
_ANALYZE_SAMPLES = (
    ("校验没过：原样交回", {"ok": False, "tool": "measure", "stage": "check", "reason": "wrong_value",
                         "message": "3×1000 上第 1000 个元素（第 1 行第 0 列）开始不对", "shape": "3×1000",
                         "passed": 1, "total": 7, "index": 1000, "row": 1, "col": 0}),
    ("编译没过：原样交回", {"ok": False, "tool": "measure", "stage": "compile", "reason": "compile_error",
                         "message": "第 5 行编译出错：use of undeclared identifier 'erf_f'", "line": 5,
                         "error": "use of undeclared identifier 'erf_f'"}),
    ("融合得好", _measured_sample(0.9, 1.8, 0.85)),
    ("和 torch 一样慢", _measured_sample(1.8, 1.8, 0.85)),
    ("正好是拷贝的 0.8 倍", _measured_sample(1.0, 1.6, 0.8)),
    ("比拷贝还快（数据还在缓存里）", _measured_sample(0.5, 1.0, 0.6)),
)


def _analysis_problem(got, sample: dict) -> str | None:
    if not isinstance(got, Mapping):
        return f"要交回一个观察（dict），现在交回的是 {type(got).__name__}"
    if sample["ok"] is not True:
        if dict(got) != sample:
            return "没量出数的观察要原样交回：失败不分析，Agent 才看得到原因"
        return None
    if got.get("ok") is not True:
        return "量出了数，ok 要是 True"
    wanted = {"vs_torch": sample["torch_ms"] / sample["median_ms"], "vs_copy": sample["copy_ms"] / sample["median_ms"]}
    for key, value in wanted.items():
        mine = got.get(key)
        if isinstance(mine, bool) or not isinstance(mine, (int, float)) or not math.isclose(mine, value, rel_tol=1e-3):
            return f"{key} 应为 {value:.4g}，现在是 {mine!r}"
    near = wanted["vs_copy"] >= NEAR_ROOF
    if not isinstance(got.get("near_roof"), bool) or got["near_roof"] != near:
        return f"near_roof 应为 {near}（vs_copy 不小于 {NEAR_ROOF} 算贴近屋顶），现在是 {got.get('near_roof')!r}"
    return None


def check_analyze(fn):
    """核对读者写的分析函数：六个样例（测量的数是编的），和工具箱自带的 analyze 比。

    没量出数的观察要原样交回（失败不分析）；量出数的要算对 vs_torch、vs_copy（相对误差 10⁻³ 以内）和 near_roof。
    fn 出错只算这个样例没通过。交回 hg.check 那样的校验结果（CheckReport），交成绩时用。
    """
    from .lab import CheckCase, CheckReport

    if not callable(fn):
        raise TypeError("要交一个函数：它拿到测量的观察，交回分析的观察（dict）")
    cases = []
    for label, sample in _ANALYZE_SAMPLES:
        try:
            problem = _analysis_problem(fn(Observation(copy.deepcopy(sample))), sample)
        except Exception as error:  # 分析函数出错只算这个样例没通过
            problem = f"分析函数出错：{type(error).__name__}: {_first_line(error)}"
        cases.append(CheckCase(label, problem is None, None, problem))
    report = CheckReport(tuple(cases))
    print(f"核对分析函数：{report.total} 个样例（测量的数是编的，只看算得对不对）")
    for case in report.cases:
        print(f"  ✓ {case.shape}" if case.passed else f"  ✗ {case.shape}：{case.reason}")
    print(f"通过 {report.passed}/{report.total}")
    return report


def table(observations: Mapping[str, Mapping]) -> None:
    """几个观察并排看：一个一行，名字、停在哪一步、原因和那句说明。"""
    for name, observation in observations.items():
        stage = observation.get("stage")
        if observation.get("ok") is True:
            print(f"{name}：✓ 通过（{_STAGE_NAMES.get(stage, stage)}）")
        else:
            print(f"{name}：✗ 停在{_STAGE_NAMES.get(stage, stage)}，reason 是 {observation.get('reason')}。"
                  f"{observation.get('message', '')}")


# ---------------------------------------------------------------- 回放与在线 Agent

class AgentError(RuntimeError):
    """在线 Agent 没法继续：大模型的接口出错，或者回复不像 OpenAI 兼容接口。"""


@dataclass
class AgentRun:
    """一次 Agent 运行（回放或在线）。

    steps：每一步的思考（thought）、调用的工具（tool）、源码（source）和工具交回的观察（observation）；回放时还有
    录制时的观察（recorded），2-13 交候选的那几步还有 note。final：Agent 交上来的源码（回放：轨迹里写的；在线：
    最后一次通过校验的源码；2-13：闭环最后的当前版本）；report：它最后说的话。stage：哪一关的运行；task：哪个算子。
    """

    route: str
    planner: str
    steps: list[dict]
    final: str | None
    report: str
    meta: dict = field(default_factory=dict)
    stage: str = AGENT_TOOLS_STAGE
    task: str = "bias_gelu"

    def __repr__(self) -> str:
        handed = "交了源码" if self.final else "没有交出通过校验的源码"
        return f"AgentRun（{'回放' if self.planner == 'replay' else '在线'}，{len(self.steps)} 步，{handed}）"

    def save(self, path: str | Path) -> Path:
        """存成轨迹 JSON（和录好的轨迹同一个格式），以后可以再回放：2-12 用 replay(tools, path)，2-13 和铸造城 Boss
        用 recorded(route, path, op=...)。不含 Key。"""
        online = self.planner == "online"
        payload = {"version": 1, "stage": self.stage, "task": self.task, "route": self.route,
                   "illustrative": False if online else bool(self.meta.get("illustrative")),
                   "note": ("在线运行：思考是大模型的原话，观察是这次在真卡上的结果" if online else
                            "回放：思考照录，观察是这次在真卡上重新调用工具的结果"),
                   "model": self.meta.get("model"),
                   "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "goal": self.meta.get("goal", ""), "start": self.meta.get("start", ""),
                   "steps": [{key: step[key] for key in ("thought", "tool", "source", "observation")}
                             | ({"note": step.get("note", "")} if step["tool"] == "propose" else {})  # 2-13 交的候选
                             for step in self.steps],
                   "final": {"source": self.final, "report": self.report}}
        target = Path(path)
        _write_json(target, payload)
        return target


def _trajectory_path(route: str, stage: str = AGENT_TOOLS_STAGE, op: str | None = None) -> Path:
    """仓库里录好的轨迹：<关卡 id>-<路线>.json；铸造城 Boss 一个算子一份，<关卡 id>-<算子>-<路线>.json。"""
    name = f"{stage}-{op}-{route}.json" if op else f"{stage}-{route}.json"
    for parent in Path(__file__).resolve().parents:
        path = parent / "docs" / "course" / "agent" / "trajectories" / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到录好的轨迹 {name}：请保留仓库的 docs/course/agent/trajectories/ 目录")


#: 交候选（propose）的轨迹：2-13 的闭环和铸造城 Boss 的闭环，交候选的那几步要写 note。
_LOOP_STAGES = (RELIABLE_LOOP_STAGE, BOSS_STAGE)


def load_trajectory(path: str | Path, stage: str | tuple[str, ...] = AGENT_TOOLS_STAGE) -> dict:
    """读一份轨迹 JSON 并检查格式（version 1）；格式不对时抛 ValueError，写明哪里不对。

    stage 是哪一关的轨迹（几关都行时写成元组）：2-12 的工具调用（forge-agent-tools），或者 2-13、铸造城 Boss 闭环里
    交的候选（forge-reliable-loop、forge-boss，交候选的那几步还要写 note）。
    """
    data = _read_json(Path(path))
    problems = []
    allowed = (stage,) if isinstance(stage, str) else tuple(stage)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"{path}：不是 version 1 的轨迹")
    if data.get("stage") not in allowed:
        problems.append(f"stage 要是 {' 或 '.join(allowed)}")
    if data.get("task") not in _OPS:
        problems.append(f"task 要是 {'、'.join(_OPS)} 之一")
    if data.get("route") not in _ROUTES:
        problems.append('route 要是 "hip" 或 "triton"')
    if not isinstance(data.get("illustrative"), bool):
        problems.append("illustrative 要写 true 或 false")
    if not isinstance(data.get("start"), str) or not data["start"].strip():
        problems.append("start 要是起点的源码")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        problems.append("steps 至少要有一步")
        steps = []
    for number, step in enumerate(steps, 1):
        # 在线运行时大模型可能叫错工具、参数不合规：那一步照样记下来（source 为空），回放时工具照样拒绝
        if (not isinstance(step, dict) or not isinstance(step.get("thought"), str)
                or not isinstance(step.get("tool"), str) or not step["tool"] or not isinstance(step.get("source"), str)
                or not isinstance(step.get("observation"), dict) or not isinstance(step["observation"].get("ok"), bool)):
            problems.append(f"第 {number} 步要有 thought、tool、source（字符串）和带 ok 的 observation")
        elif data.get("stage") in _LOOP_STAGES and step["tool"] == "propose" and not isinstance(step.get("note"), str):
            problems.append(f"第 {number} 步交了候选（propose），要写 note：一句话说明改了什么")
    final = data.get("final")
    if (not isinstance(final, dict) or not isinstance(final.get("report"), str)
            or not (final.get("source") is None or isinstance(final.get("source"), str))):
        problems.append("final 要写 source（源码或 null）和 report")
    if problems:
        raise ValueError(f"{path}：" + "；".join(problems))
    return data


def _changed_lines(before: str, after: str) -> list[str]:
    return [line for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
            if line[:1] in "+-" and not line.startswith(("+++", "---"))]


def _print_step(number: int, thought: str, tool: str, previous: str, source: str, first: bool) -> None:
    print(f"\n—— 第 {number} 步 ——")
    if thought:
        print(f"思考：{thought}")
    if not source:
        print(f"行动：{tool}(…)，参数不合规，没有交源码")
    elif source == previous:
        print(f"行动：{tool}(source)，源码{'就是起点' if first else '和上一步一样'}")
    else:
        print(f"行动：{tool}(source)，源码相对{'起点' if first else '上一步'}改了这几行：")
        for line in _changed_lines(previous, source):
            print("  " + line)


def replay(tools: Toolbox, path: str | Path | None = None, *, show: bool = True) -> AgentRun:
    """回放录好的 Agent 轨迹：每一步的思考照录，工具在你的卡上重新调用，不调用大模型，不需要 Key。

    path 不写时读仓库里本关、本路线的轨迹（docs/course/agent/trajectories/）。录制时和这一次的观察在 ok、stage、
    reason、shape、line、index、row、col、passed、total 上不一样时，那一步会标出来：Agent 下一步是照录制时的观察
    想的。耗时和带宽每张卡都不一样，不比。
    """
    source = Path(path) if path is not None else _trajectory_path(tools.route)
    data = load_trajectory(source)
    if data["route"] != tools.route:
        raise ValueError(f"这份轨迹是 {_ROUTE_LABELS[data['route']]}的，工具箱是 {_ROUTE_LABELS[tools.route]}的")
    if data["task"] != tools.op:
        raise ValueError(f"这份轨迹的任务是 {data['task']}，工具箱的任务是 {tools.op}")
    if show:
        kind = "示意轨迹" if data["illustrative"] else f"录制的轨迹（{data.get('model') or '模型没有写'}）"
        print(f"{kind} · {_ROUTE_LABELS[tools.route]} · {len(data['steps'])} 步")
        if data.get("note"):
            print(data["note"])
    steps, mismatches, previous = [], [], data["start"]
    for number, step in enumerate(data["steps"], 1):
        if show:
            _print_step(number, step["thought"], step["tool"], previous, step["source"], number == 1)
        live = tools.call(step["tool"], {"source": step["source"]})
        recorded = step["observation"]
        differ = [key for key in _STRUCTURAL if key in recorded and recorded[key] != live.get(key)]
        if show:
            print("观察（在你的卡上）：")
            print(_json_text(live))
            if differ:
                print("录制时不一样：" + "，".join(f"{key} 是 {json.dumps(recorded[key], ensure_ascii=False)}" for key in differ)
                      + "。Agent 下一步是照录制时的观察想的。")
        if differ:
            mismatches.append(number)
        steps.append({"thought": step["thought"], "tool": step["tool"], "source": step["source"],
                      "observation": dict(live), "recorded": recorded})
        previous = step["source"] or previous
    final = data["final"]
    if show:
        print(f"\n—— Agent 收尾 ——\n{final['report']}")
        print("run.final 是它交上来的源码。" if final["source"] else "它没有交出通过校验的源码。")
    return AgentRun(tools.route, "replay", steps, final["source"], final["report"],
                    {"trajectory": str(source), "illustrative": data["illustrative"], "model": data.get("model"),
                     "mismatches": mismatches, "goal": data.get("goal", ""), "start": data["start"]}, task=tools.op)


def _agent_prompt(tools: Toolbox) -> str:
    return (f"你是一个写 GPU kernel 的 Agent，在 {_ROUTE_LABELS[tools.route]}上工作。任务：写一个{_OPS[tools.op]['goal']}\n"
            f"源码的约定：{tools.contract}。\n"
            "你只能通过工具在真卡上编译、校验、计时、分析源码。每个工具只收一个参数 source（完整源码），交回一个 JSON："
            "ok 表示通过；失败时 stage 是停在哪一步，reason 是原因，message 是一句说明，其余字段指出位置（line 是源码里的"
            "行号；shape、index、row、col 是第一个出错的形状和元素）。没过校验的源码，bench、analyze 不给耗时。\n"
            "做法：每次只改一处，先 check 再 bench 或 analyze；所有形状都对、量过耗时以后，用一段话收尾（不再调用工具），"
            "说明最后一版改了什么、为什么。")


def _endpoint(base_url: str) -> str:
    from urllib.parse import urlsplit

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url 要写服务商 OpenAI 兼容接口的地址，例如 https://<服务商>/v1")
    url = base_url.strip().rstrip("/")
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ValueError("base_url 要用 https（只有本机的 localhost、127.0.0.1 可以用 http）")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("base_url 里不要写用户名、密码、? 和 #：Key 用 api_key 传")
    return url if url.endswith("/chat/completions") else url + "/chat/completions"


def _redact(text: str, key: str) -> str:
    """报错原文给人看之前抹掉 Key：整段 Key、服务商回显的 Key 前后几位、sk- 开头的长串。"""
    secrets = {key, key[:8], key[-4:]} if len(key) >= 12 else {key}
    for secret in sorted(secrets, key=len, reverse=True):  # 先抹整段，再抹前后几位
        if secret:
            text = text.replace(secret, "***")
    return re.sub(r"sk-[A-Za-z0-9_\-*]{6,}", "sk-***", text)


def _llm_message(url: str, key: str, payload: dict, timeout: float) -> dict:
    import socket
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read(2000).decode("utf-8", errors="replace")
        raise AgentError(f"大模型的接口回了 HTTP {error.code}：{_redact(detail, key)[:300]}") from None
    except urllib.error.URLError as error:
        raise AgentError(f"连不上 {url}：{_redact(str(error.reason), key)}") from None
    except (TimeoutError, socket.timeout):
        raise AgentError(f"等了 {timeout:g} 秒还没有回复") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AgentError("回复不是 JSON：这个地址不像 OpenAI 兼容接口") from None
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise AgentError("回复里没有 choices[0].message：这个地址不像 OpenAI 兼容接口") from None
    if not isinstance(message, dict):
        raise AgentError("回复里的 message 不是一个对象：这个地址不像 OpenAI 兼容接口")
    return message


def _online_key(url: str, model, max_steps, api_key) -> tuple[str, str]:
    """在线 Agent 的参数：模型名、最多请求几次、Key（参数、环境变量 HELLO_GPU_API_KEY 或 getpass 现场输入）。
    交回（模型名，Key）；Key 只在内存里，不打印。"""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model 要写服务商的模型名")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= 50:
        raise ValueError("max_steps 要是 1 到 50 的整数")
    if api_key is None:
        api_key = os.environ.get("HELLO_GPU_API_KEY")
    if api_key is None:
        import getpass

        api_key = getpass.getpass("API Key（只用在这次运行，不保存、不显示）：")
    api_key = api_key.strip()
    if not api_key or any(character.isspace() for character in api_key):
        raise ValueError("Key 是空的，或者里面有空格、换行：只填 Key 本身")
    if api_key in url or api_key in model:
        raise ValueError("Key 不能写进 base_url 或 model：用 api_key 传")
    return model.strip(), api_key


def _source_of(arguments) -> str:
    return arguments["source"] if isinstance(arguments, dict) and isinstance(arguments.get("source"), str) else ""


def _converse(url: str, key: str, model: str, goal: str, opening: str, schemas: list[dict], dispatch, *,
              start: str, max_steps: int, temperature: float, timeout: float, done=None) -> tuple[list[dict], str, dict]:
    """和大模型一轮一轮地说：每一轮请求一次，它要调用的工具交给 dispatch(name, arguments, thought, previous, number)
    运行，dispatch 交回（观察，这一步记下的源码）；它不再调用工具时，那段话就是收尾。done() 交回一句话（2-13 的
    闭环停了）时不再请求，那句话就是收尾。交回（步骤，收尾的话，要并进 meta 的 stopped 或 error）。"""
    messages = [{"role": "system", "content": goal}, {"role": "user", "content": opening}]
    steps, report, extra, previous = [], "", {}, start
    try:
        for _ in range(max_steps):
            payload = {"model": model, "messages": messages, "tools": schemas, "tool_choice": "auto",
                       "temperature": temperature}
            message = _llm_message(url, key, payload, timeout)
            content = message.get("content") if isinstance(message.get("content"), str) else ""
            calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
            if not calls:
                report = content.strip() or "（大模型没有说话就停了）"
                break
            messages.append({"role": "assistant", "content": content or None, "tool_calls": calls})
            for order, item in enumerate(calls):
                function = item.get("function") if isinstance(item, dict) else None
                name = function.get("name") if isinstance(function, dict) else None
                try:
                    arguments = json.loads(function.get("arguments") or "{}") if isinstance(function, dict) else None
                except (TypeError, json.JSONDecodeError):
                    arguments = None
                thought = content.strip() if order == 0 else ""
                observation, code = dispatch(str(name), arguments, thought, previous, len(steps) + 1)
                step = {"thought": thought, "tool": str(name), "source": code, "observation": dict(observation)}
                if isinstance(arguments, dict) and isinstance(arguments.get("note"), str):
                    step["note"] = arguments["note"]
                steps.append(step)
                previous = code or previous
                messages.append({"role": "tool", "tool_call_id": item.get("id") if isinstance(item, dict) else None,
                                 "content": json.dumps(observation, ensure_ascii=False)})
            ended = done() if done is not None else None
            if ended:
                extra["stopped"] = "loop"
                report = ended
                break
        else:
            extra["stopped"] = "max_steps"
            report = f"（请求了 {max_steps} 次大模型，它还没有收尾）"
    except AgentError as failure:
        extra["error"] = str(failure)
        report = f"（出错停下：{failure}）"
    return steps, report, extra


def run_agent(tools: Toolbox, *, base_url: str, model: str, api_key: str | None = None, max_steps: int = 12,
              start: str | None = None, temperature: float = 0.2, timeout: float = 120, show: bool = True) -> AgentRun:
    """让你自己的大模型当 Agent：OpenAI 兼容接口（POST <base_url>/chat/completions，带上工具说明），只用标准库发请求。

    api_key 不写时读环境变量 HELLO_GPU_API_KEY，还没有就用 getpass 现场输入：Key 只在这次运行的内存里、只发给
    base_url，不打印、不写进轨迹。每一轮请求一次大模型：它要调用工具，工具就在你的卡上运行，观察交回给它；它不再
    调用工具时，那段话就是收尾。max_steps 是最多请求几次（费用按服务商算）。出错时停下，交回已经走过的步骤，
    meta["error"] 写着原因。start 不写时从 tools.start 开始。
    """
    url = _endpoint(base_url)
    model, api_key = _online_key(url, model, max_steps, api_key)
    begin = tools.start if start is None else start
    goal = _agent_prompt(tools)
    if show:
        print(f"在线 Agent · {_ROUTE_LABELS[tools.route]} · 模型 {model} · 最多请求 {max_steps} 次")

    def dispatch(name, arguments, thought, previous, number):
        code = _source_of(arguments)
        if show:
            _print_step(number, thought, name, previous, code, number == 1)
        observation = tools.call(name, arguments)
        if observation.get("reason") == "bad_arguments":
            code = ""  # 参数不合规时只记下「没有交源码」：回放时工具照样拒绝
        if show:
            print("观察：")
            print(_json_text(observation))
        return observation, code

    steps, report, extra = _converse(url, api_key, model, goal, f"起点源码：\n```\n{begin}```\n开始吧。", tools.schemas(),
                                     dispatch, start=begin, max_steps=max_steps, temperature=temperature,
                                     timeout=timeout)
    meta = {"model": model, "base_url": url, "goal": goal, "start": begin, "illustrative": False} | extra
    final = next((step["source"] for step in reversed(steps) if step["tool"] in ("check", "bench", "analyze")
                  and step["observation"].get("ok") is True), None)
    if show:
        print(f"\n—— Agent 收尾 ——\n{report}")
        print("run.final 是最后一次通过校验的源码。" if final else "它没有交出通过校验的源码。")
    return AgentRun(tools.route, "online", steps, final, report, meta, task=tools.op)


# =====================================================================================================================
# 2-13 可靠的优化闭环：候选、裁决与停止（关卡 forge-reliable-loop）
#
# 2-12 的工具箱让 Agent 能编译、校验、计时。这一关在工具箱外面套一个闭环：Agent 只管交候选，收不收、停不停由闭环
# 按证据决定，不听 Agent 自己说「对了」「快了」。
#
#   loop = Loop(tools)            当前版本是起点（Agent 的第一版：七种形状都对，GELU 却按 double 算）；台账是空的
#   loop.noise()                  当前版本自己和自己配对比，量噪声带
#   loop.judge(source, note=…)    一个候选：七种形状校验 → 和当前版本在一个进程里配对计时 → 裁决 → 记账 → 看停不停
#   loop.step(plan)、run(plan)    从录好的候选里交下一个 / 一直交到闭环说停（plan = recorded(route)，不调用大模型）
#   loop.finish()                 停下以后复测：新进程里，起点和最终版本配对比、再校验一遍、再量拷贝；metrics() 交成绩
#
# 裁决只看配对计时：同一轮里先后调用当前版本和候选，算一对；改进 = (当前版本 − 候选) ÷ 当前版本，谁先谁后每轮换一次。
# 配对改进的中位数超出噪声带才收。噪声带是同一轮里当前版本连着跑两次的那一对：八成的「改进」落在 ± 噪声带以内。
# 停：当前版本贴近屋顶（拷贝一遍 x 的耗时 ÷ 当前版本的耗时 ≥ NEAR_ROOF）、连续 patience 个没收下、或者交满 budget 个。
# =====================================================================================================================

# 起点：Agent 的第一版。七种形状都对，GELU 那一行却按 double 算（同 2-7 练习 2）：HIP 版的常数没带 f，Triton 版先把
# v 转成了 float64。
_HIP_DOUBLE = _HIP_DONE.replace("0.5f * v * (1.0f + erff(v * 0.70710678f));",
                                "0.5 * v * (1.0 + erf(v * 0.7071067811865476));")
_TRITON_DOUBLE = _TRITON_DONE.replace("    v = x + bias\n",
                                      "    v = x + bias\n    v = v.to(tl.float64)  # 按 float64 算：和 torch 对得更准\n")

#: 录好的候选（docs/course/agent/trajectories/forge-reliable-loop-<路线>.json）用的源码：起点，和 Agent 依次交的四个
#: 候选（改了什么，源码）。位与只在 cols 是 2 的幂时对；加提示、少一次乘法都碰不到这个算子要搬的字节；按 float 算就是
#: 2-12 交出的那一版。
_LOOP_SOURCES = {
    "hip": {"start": _HIP_DOUBLE, "candidates": (
        ("取模换成位与", _HIP_DOUBLE.replace("bias[i % cols];                       // 第 i 个元素在第 i % cols 列",
                                         "bias[i & (cols - 1)];                 // cols 是 2 的幂时，i % cols 等于 i & (cols - 1)")),
        ("三个指针加 __restrict__", _HIP_DOUBLE.replace(
            "bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {",
            "bias_gelu(const float* __restrict__ x, const float* __restrict__ bias,\n"
            "                          float* __restrict__ out, int n, int cols) {")),
        ("GELU 按 float 算", _HIP_DONE),
        ("少一次乘法", _HIP_DONE.replace("0.5f * v * (1.0f + erff(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))",
                                    "v * (0.5f + 0.5f * erff(v * 0.70710678f));  // 0.5·v·(1 + e) = v·(0.5 + 0.5·e)：少一次乘法")),
    )},
    "triton": {"start": _TRITON_DOUBLE, "candidates": (
        ("取模换成位与", _TRITON_DOUBLE.replace(
            "tl.load(b_ptr + offsets % cols, mask=mask)  # 第 i 个元素在第 i % cols 列",
            "tl.load(b_ptr + (offsets & (cols - 1)), mask=mask)  # cols 是 2 的幂时，i % cols 等于 i & (cols - 1)")),
        ("加对齐和连续的提示", _TRITON_DOUBLE.replace(
            "    mask = offsets < n\n",
            "    offsets = tl.max_contiguous(tl.multiple_of(offsets, BLOCK), BLOCK)  # 提示编译器：按 BLOCK 对齐、连续\n"
            "    mask = offsets < n\n")),
        ("GELU 按 float32 算", _TRITON_DONE),
        ("少一次乘法", _TRITON_DONE.replace(
            "0.5 * v * (1 + tl.erf(v * 0.7071067811865476))  # GELU(v) = 0.5·v·(1 + erf(v/√2))",
            "v * (0.5 + 0.5 * tl.erf(v * 0.7071067811865476))  # 0.5·v·(1 + e) = v·(0.5 + 0.5·e)：少一次乘法")),
    )},
}

# 铸造城 Boss 的另外两个算子：Agent 的起点和录好的候选。起点都对，但还不够快：softmax 是 2-9 动手里读三遍的那一版，
# rms_norm 是 2-10 动手里读两遍的那一版（名字改成了任务的入口）。每个算子的第一个候选都是一个只在部分数据上对的
# 「省事」（不减最大值；除以列数换成乘 1/4096），中间是真加速（少读一遍、整行留在寄存器里），最后是碰不到要搬的字节的
# 小改动。录好的候选在 docs/course/agent/trajectories/forge-boss-<算子>-<路线>.json。
_HIP_SOFTMAX_START = """\
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float m = -INFINITY, s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);  // 第一遍：最大值
    m = block_max(m);  // 组里合成整行的最大值，每个线程都拿到一份
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(row[c] - m);  // 第二遍：指数和
    s = block_sum(s);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - m) / s;  // 第三遍
}
"""
_HIP_SOFTMAX_UNSAFE = """\
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(row[c]);  // 不求最大值：少读一遍
    s = block_sum(s);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c]) / s;
}
"""
_HIP_SOFTMAX_ONLINE = """\
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float m = -INFINITY, s = 0.0f;  // 见过的最大值 m，以 m 为基准的指数和 s
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {  // 第一遍同时求 m 和 s
        float v = row[c], bigger = fmaxf(m, v);
        s = s * expf(m - bigger) + expf(v - bigger);  // 最大值变了，旧的 s 先换到新的基准上
        m = bigger;
    }
    float row_max = block_max(m);
    s = block_sum(s * expf(m - row_max));  // 每个线程的 s 先换到整行的基准上，再合起来
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - row_max) / s;
}
"""
_HIP_SOFTMAX_ONE = """\
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float v[16], m = -INFINITY, s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍
        v[k] = c < cols ? row[c] : -INFINITY;  // 没有数的位置填 -∞：不改变最大值，指数是 0
        m = fmaxf(m, v[k]);
    }
    m = block_max(m);
    for (int k = 0; k < 16; ++k) s += expf(v[k] - m);
    s = block_sum(s);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = expf(v[k] - m) / s;
}
"""
_TRITON_SOFTMAX_LAUNCH = """\

def softmax(x, out=None, BLOCK=1024, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    softmax_kernel[(x.numel() // x.shape[-1],)](x, out, x.shape[-1], BLOCK=BLOCK, num_warps=num_warps)
    return out
"""
_TRITON_SOFTMAX_START = """\
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：最大值
        m = tl.maximum(m, tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")))
    m = tl.max(m, axis=0)
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：指数和
        s += tl.exp(tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")) - m)
    s = tl.sum(s, axis=0)
    for start in tl.range(0, cols, BLOCK):  # 第三遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
""" + _TRITON_SOFTMAX_LAUNCH
_TRITON_SOFTMAX_UNSAFE = """\
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 不求最大值：少读一遍
        s += tl.exp(tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")))
    s = tl.sum(s, axis=0)
    for start in tl.range(0, cols, BLOCK):
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x) / s, mask=start + c < cols)
""" + _TRITON_SOFTMAX_LAUNCH
_TRITON_SOFTMAX_ONLINE = """\
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)
    m = tl.full((), float("-inf"), tl.float32)  # 见过的最大值 m，以 m 为基准的指数和 s
    s = tl.zeros((), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍同时求 m 和 s
        x = tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf"))
        bigger = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - bigger) + tl.sum(tl.exp(x - bigger), axis=0)  # 旧的 s 先换到新的基准上，再加上这一段
        m = bigger
    for start in tl.range(0, cols, BLOCK):  # 第二遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
""" + _TRITON_SOFTMAX_LAUNCH
_TRITON_SOFTMAX_ONE = """\
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=float("-inf"))  # 没有数的位置填 -∞
    e = tl.exp(x - tl.max(x, axis=0))
    tl.store(out_ptr + tl.program_id(0) * cols + c, e / tl.sum(e, axis=0), mask=c < cols)

def softmax(x, out=None, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    softmax_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
"""
_HIP_RMS_START = """\
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b，不读它
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c] * row[c];  // 第一遍：平方和
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);  // r = 1 / √(mean(x²) + ε)
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = row[c] * r * w[c];  // 第二遍
}
"""
_HIP_RMS_ONE = """\
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b，不读它
    float v[16], s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：平方和不变
        s += v[k] * v[k];
    }
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)  // 从寄存器里拿，不再读显存
        if (c < cols) out[blockIdx.x * cols + c] = v[k] * r * w[c];
}
"""
_TRITON_RMS_START = """\
import torch
import triton
import triton.language as tl

@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：平方和
        v = tl.load(x_row + start + c, mask=start + c < cols, other=0.0)
        s += v * v
    r = tl.rsqrt(tl.sum(s, axis=0) / cols + 1e-5)  # r = 1 / √(mean(x²) + ε)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：再读一遍 x，乘上 r 和 w，写输出
        mask = start + c < cols
        v = tl.load(x_row + start + c, mask=mask)
        tl.store(out_row + start + c, v * r * tl.load(w_ptr + start + c, mask=mask), mask=mask)

def rms_norm(x, w, out=None, BLOCK=1024, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    rms_norm_kernel[(x.numel() // x.shape[-1],)](x, w, out, x.shape[-1], BLOCK=BLOCK, num_warps=num_warps)
    return out
"""
_TRITON_RMS_ONE = """\
import torch
import triton
import triton.language as tl

@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：平方和不变
    r = tl.rsqrt(tl.sum(v * v, axis=0) / cols + 1e-5)
    tl.store(out_ptr + tl.program_id(0) * cols + c, v * r * tl.load(w_ptr + c, mask=c < cols), mask=c < cols)

def rms_norm(x, w, out=None, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_norm_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
"""
_BOSS_SOURCES = {
    "softmax": {
        "hip": {"start": _HIP_SOFTMAX_START, "candidates": (
            ("不减最大值，少读一遍", _HIP_SOFTMAX_UNSAFE),
            ("前两遍合成一遍：在线算法", _HIP_SOFTMAX_ONLINE),
            ("只读一遍：整行留在寄存器里", _HIP_SOFTMAX_ONE),
            ("除法换成乘倒数", _HIP_SOFTMAX_ONE.replace(
                "    s = block_sum(s);\n",
                "    float inv = 1.0f / block_sum(s);  // 只除这一次，下面都乘倒数\n").replace(
                "expf(v[k] - m) / s;", "expf(v[k] - m) * inv;")),
        )},
        "triton": {"start": _TRITON_SOFTMAX_START, "candidates": (
            ("不减最大值，少读一遍", _TRITON_SOFTMAX_UNSAFE),
            ("前两遍合成一遍：在线算法", _TRITON_SOFTMAX_ONLINE),
            ("只读一遍：整行留在寄存器里", _TRITON_SOFTMAX_ONE),
            ("除法换成乘倒数", _TRITON_SOFTMAX_ONE.replace(
                "e / tl.sum(e, axis=0)", "e * (1.0 / tl.sum(e, axis=0))")),
        )},
    },
    "rms_norm": {
        "hip": {"start": _HIP_RMS_START, "candidates": (
            ("除以列数换成乘 1/4096", _HIP_RMS_START.replace(
                "rsqrtf(block_sum(s) / cols + 1e-5f);  // r = 1 / √(mean(x²) + ε)",
                "rsqrtf(block_sum(s) * (1.0f / 4096) + 1e-5f);  // 每行 4096 列：除法换成乘常数")),
            ("整行留在寄存器里", _HIP_RMS_ONE),
            ("四个指针加 __restrict__", _HIP_RMS_ONE.replace(
                "rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {",
                "rms_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,\n"
                "                         float* __restrict__ out, int rows, int cols) {")),
        )},
        "triton": {"start": _TRITON_RMS_START, "candidates": (
            ("除以列数换成乘 1/4096", _TRITON_RMS_START.replace(
                "tl.sum(s, axis=0) / cols + 1e-5)  # r = 1 / √(mean(x²) + ε)",
                "tl.sum(s, axis=0) * (1.0 / 4096) + 1e-5)  # 每行 4096 列：除法换成乘常数")),
            ("整行留在寄存器里", _TRITON_RMS_ONE),
            ("num_warps 从 4 改成 8", _TRITON_RMS_ONE.replace(
                "def rms_norm(x, w, out=None, num_warps=4):", "def rms_norm(x, w, out=None, num_warps=8):")),
        )},
    },
}
#: 在线 Agent 在闭环里自己试用的工具（analyze 不给：收不收看闭环的配对裁决）。
_LOOP_TOOLS = ("compile", "check", "bench")
#: 回放时拿这些字段比较录制时和这一次的裁决（示意轨迹只录了和平台无关的几项，没有 accepted）。
_LOOP_STRUCTURAL = ("ok", "stage", "reason", "shape", "index", "passed", "total", "accepted")


def _loop_sources(op: str, route: str) -> dict:
    """闭环的起点和录好的候选：bias_gelu 是 2-13 的那一套，softmax、rms_norm 是铸造城 Boss 的。"""
    return _LOOP_SOURCES[route] if op == "bias_gelu" else _BOSS_SOURCES[op][route]


def _quantile(ordered: list[float], q: float) -> float:
    """线性插值的分位数，和 hg 的 p10、p90 同一种算法（numpy.percentile 的默认算法）。"""
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _pair_gains(pairs) -> list[float]:
    """每一对的改进：(前一个 − 后一个) ÷ 前一个。pairs 是 [[当前版本 ms, 候选 ms], …]。"""
    return [(first - second) / first for first, second in pairs if first > 0]


def _spread(gains: list[float]) -> tuple[float, float, float]:
    """改进的 p10、中位数、p90。"""
    ordered = sorted(gains)
    return _quantile(ordered, 0.1), _quantile(ordered, 0.5), _quantile(ordered, 0.9)


def _noise_band(same) -> float:
    """噪声带：当前版本自己和自己比的那些对，「改进」的 p10、p90 哪个离 0 远取哪个，八成的配对落在 ± 它以内。"""
    low, _, high = _spread(_pair_gains(same))
    return max(abs(low), abs(high))


def _pct(value: float, *, sign: bool = True) -> str:
    """比例写成百分数：+41%、+3.2%、−0.48%（够 10% 不要小数，够 1% 一位，再小两位）。"""
    percent = value * 100
    digits = 0 if abs(percent) >= 10 else 1 if abs(percent) >= 1 else 2
    text = f"{percent:+.{digits}f}%" if sign else f"{abs(percent):.{digits}f}%"
    return text.replace("-", "−")


def _paired(measured: Mapping) -> dict:
    """一次配对计时（工作进程的 pair）算出的数：交给裁决函数的证据 evidence（每一对的毫秒数和噪声带）、每一对的改进
    gains、改进的中位数 middle、噪声带 band、候选快的对数 wins，和两边耗时的中位数。2-13 的闭环、3-11 的验证都用它。"""
    evidence = {"pairs": copy.deepcopy(measured["times"]), "noise": _noise_band(measured["same"])}
    gains = _pair_gains(measured["times"])
    return {"evidence": evidence, "gains": gains, "middle": statistics.median(gains), "band": evidence["noise"],
            "wins": sum(gain > 0 for gain in gains),
            "incumbent_ms": statistics.median(first for first, _ in measured["times"]),
            "candidate_ms": statistics.median(second for _, second in measured["times"])}


def _pair_text(paired: Mapping) -> str:
    """配对计时的结论那半句：配对改进的中位数、噪声带、候选快的对数。"""
    return (f"配对改进的中位数 {_pct(paired['middle'])}，噪声带 ±{_pct(paired['band'], sign=False)}，"
            f"{len(paired['gains'])} 对里候选快的有 {paired['wins']} 对")


def decide(e: Mapping) -> bool:
    """工具箱自带的裁决，也是 2-13 挑战里那个裁决函数的参考答案：收下候选交回 True。

    e["pairs"]：[(当前版本 ms, 候选 ms), …]，同一个进程里轮流测的；e["noise"]：噪声带（同一轮里当前版本自己和自己比，
    八成配对的「改进」落在 ± 它以内）。每一对的改进 = (当前版本 − 候选) ÷ 当前版本；改进的中位数超出噪声带才收。
    """
    gains = [(incumbent - candidate) / incumbent for incumbent, candidate in e["pairs"]]
    return statistics.median(gains) > e["noise"]


def _decide_sample(noise: float, gains: list[float], *, step: float = 0.004) -> dict:
    """一个裁决样例：第 k 对里当前版本耗时 1 + step·k 毫秒，候选 = 当前版本 × (1 − 改进)。数是编的。"""
    pairs = [[round(1 + step * k, 6), round((1 + step * k) * (1 - gain), 6)] for k, gain in enumerate(gains)]
    return {"pairs": pairs, "noise": noise}


#: check_decide 的七个样例：（名字，证据，该不该收）。耗时是编的，只用来检查裁决对不对，不是哪张卡的实测。
_DECIDE_SAMPLES = (
    ("同一份源码自己和自己比", _decide_sample(0.012, [-0.004, 0.006, -0.009, 0.002, 0.011, -0.001, 0.003, -0.007, 0.005]),
     False),
    ("单独测两次像是快了 3%，配对的改进只有 0.4%",
     _decide_sample(0.012, [0.002, 0.009, -0.003, 0.004, 0.011, 0.001, 0.006, -0.005, 0.004]), False),
    ("真加速：每一对都快三成多", _decide_sample(0.01, [0.35, 0.36, 0.34, 0.37, 0.35, 0.33, 0.36, 0.35, 0.34]), True),
    ("更慢了：每一对都慢一成多", _decide_sample(0.01, [-0.12, -0.15, -0.13, -0.14, -0.12, -0.16, -0.13, -0.15, -0.14]),
     False),
    ("偶尔一次很慢：有一对碰上当前版本慢的那一次，其余都在噪声带里",
     _decide_sample(0.01, [0.002, -0.004, 0.5, 0.003, -0.002, 0.001, 0.004, -0.003, 0.002]), False),
    ("测着测着降频了：两边一起变慢，候选每一对都快 5%", _decide_sample(0.02, [0.05] * 9, step=0.05), True),
    ("改进 4.8%，噪声带 5%：改进要除以当前版本的耗时", _decide_sample(0.05, [0.048] * 9), False),
)


def _is_bool(value) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"  # numpy 的 True / False 也算


def check_decide(fn):
    """核对读者写的裁决函数：七个样例（耗时是编的），和工具箱自带的 decide 比收不收。

    fn(e) 要交回 True（收）或 False（不收）；出错或者交回别的，只算这个样例没通过。交回 hg.check 那样的校验结果
    （CheckReport），交成绩时用。
    """
    from .lab import CheckCase, CheckReport

    if not callable(fn):
        raise TypeError("要交一个函数：它拿到一个候选的证据 e，交回 True（收）或 False（不收）")
    cases = []
    for label, sample, wanted in _DECIDE_SAMPLES:
        try:
            got = fn(copy.deepcopy(sample))
        except Exception as error:  # 裁决函数出错只算这个样例没通过
            problem = f"裁决函数出错：{type(error).__name__}: {_first_line(error)}"
        else:
            middle = statistics.median(_pair_gains(sample["pairs"]))
            facts = f"配对改进的中位数 {_pct(middle)}，噪声带 ±{_pct(sample['noise'], sign=False)}"
            if not _is_bool(got):
                problem = f"要交回 True 或 False，现在交回的是 {got!r}"[:160]
            elif bool(got) != wanted:
                problem = f"应该{'收' if wanted else '不收'}（{facts}），你的裁决是 {bool(got)}"
            else:
                problem = None
        cases.append(CheckCase(label, problem is None, None, problem))
    report = CheckReport(tuple(cases))
    print(f"核对裁决函数：{report.total} 个样例（耗时是编的，只看收不收）")
    for case in report.cases:
        print(f"  ✓ {case.shape}" if case.passed else f"  ✗ {case.shape}：{case.reason}")
    print(f"通过 {report.passed}/{report.total}")
    return report


def _loop_prompt(loop: Loop) -> str:
    return (f"你是一个优化 GPU kernel 的 Agent，在 {_ROUTE_LABELS[loop.tools.route]}上工作。任务：{_OPS[loop.tools.op]['goal']}\n"
            f"源码的约定：{loop.tools.contract}。\n"
            f"当前版本已经在七种形状上算对了，目标是让它在 {_shape_text(loop.tools.task['timing'][0])} 上更快。"
            f"{'、'.join(_LOOP_TOOLS)} 三个工具随你试，每个只收 source（完整源码）。想换掉当前版本时，调用 "
            "propose(source, note)，note 用一句话说明改了什么、为什么会更快。\n"
            "收不收由闭环裁决，不由你说了算：先在七种形状上校验；过了，再和当前版本在同一个进程里轮流测 "
            f"{loop.pairs} 对，每一对的改进 = (当前版本 − 候选) ÷ 当前版本；改进的中位数超出噪声带（当前版本自己和自己比时，"
            "八成配对的「改进」落在 ± 噪声带以内）才收下，当前版本换成它，否则当前版本不变。bench 的数单独看会被噪声骗。\n"
            f"当前版本贴近屋顶（拷贝一遍 x 的耗时 ÷ 当前版本的耗时 ≥ {loop.roof:g}）、连续 {loop.patience} 个候选没收下、"
            f"或者交满 {loop.budget} 个候选，闭环就停。每次只改一处。")


def _propose_schema(tools: Toolbox) -> dict:
    return {"type": "function", "function": {
        "name": "propose",
        "description": "把一份候选源码交给闭环裁决：七种形状校验，再和当前版本配对计时；改进的中位数超出噪声带才收下。"
                       "交回 accepted（收没收）、gain（配对改进的中位数）、noise（噪声带）和 message；闭环停了时还有 stop。",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["source", "note"], "properties": {
            "source": {"type": "string", "description": "完整的源码。" + tools.contract},
            "note": {"type": "string", "description": "一句话：这一版相对当前版本改了什么、为什么会更快"}}}}}


@dataclass
class Recorded:
    """录好的候选，回放用：Agent 每一步的思考（thought）、改了什么（note）、源码（source），和录制时的观察。

    loop.step(plan) 交下一个，loop.run(plan) 一直交到闭环说停或者交完；不调用大模型，不需要 Key。
    """

    route: str
    start: str
    candidates: list[dict]
    report: str
    meta: dict = field(default_factory=dict)
    position: int = 0

    @property
    def remaining(self) -> int:
        """还有几个候选没交。"""
        return len(self.candidates) - self.position

    def next(self) -> dict | None:
        if self.position >= len(self.candidates):
            return None
        self.position += 1
        return self.candidates[self.position - 1]

    def __repr__(self) -> str:
        kind = "示意" if self.meta.get("illustrative") else f"录制，{self.meta.get('model') or '模型没有写'}"
        return (f"录好的候选（{kind} · {_ROUTE_LABELS[self.route]} · {len(self.candidates)} 个，"
                f"交了 {self.position} 个）：" + "；".join(f"{number}. {item['note']}"
                                                   for number, item in enumerate(self.candidates, 1)))


def recorded(route: str, path: str | Path | None = None, *, op: str = "bias_gelu") -> Recorded:
    """读录好的候选。path 不写时读仓库里这个算子、这条路线的示意轨迹（docs/course/agent/trajectories/：bias_gelu 是
    2-13 的，softmax、rms_norm 是铸造城 Boss 的）；run_loop 存下的在线运行也能读，只回放其中交候选（propose）的那几步。"""
    if route not in _ROUTES:
        raise ValueError('route 只能是 "hip" 或 "triton"')
    if op not in _OPS:
        raise ValueError(f"不认识的算子 {op!r}：只有 {'、'.join(_OPS)}")
    if path is not None:
        source = Path(path)
    else:
        source = _trajectory_path(route, RELIABLE_LOOP_STAGE) if op == "bias_gelu" else _trajectory_path(route, BOSS_STAGE, op)
    data = load_trajectory(source, _LOOP_STAGES)
    if data["route"] != route:
        raise ValueError(f"这份轨迹是 {_ROUTE_LABELS[data['route']]}的，你选的是 {_ROUTE_LABELS[route]}")
    if data["task"] != op:
        raise ValueError(f"这份轨迹的任务是 {data['task']}，你选的是 {op}")
    candidates = [{"thought": step["thought"], "note": step["note"], "source": step["source"],
                   "observation": step["observation"]}
                  for step in data["steps"] if step["tool"] == "propose" and step["source"].strip()]
    return Recorded(route, data["start"], candidates, data["final"]["report"],
                    {"path": str(source), "illustrative": data["illustrative"], "model": data.get("model"),
                     "note": data.get("note", ""), "task": op})


class Loop:
    """2-13 可靠的优化闭环：Agent 交候选，闭环在真卡上校验、配对计时、裁决，决定收不收、停不停。

    tools：2-12 的工具箱（路线、任务、在哪儿跑都跟它走）。start：起点，不写时是这个算子的 Agent 第一版（bias_gelu 是
    GELU 按 double 算的那一版，铸造城 Boss 的 softmax、rms_norm 是读三遍、读两遍的那一版：都对，但还不够快）。
    pairs：每次裁决配对测几对；budget：最多交几个候选；patience：连续几个没收下就停；roof：拷贝一遍 x 的耗时 ÷
    当前版本的耗时到了多少就停（贴近屋顶，默认 NEAR_ROOF = 0.8，同 2-7、2-12）。
    每次裁决都在一个新进程里跑（工具箱的工作进程）：当前版本和候选一起编译，候选先过七种形状的校验，再轮流计时。
    """

    def __init__(self, tools: Toolbox, *, start: str | None = None, pairs: int = 30, budget: int = 6, patience: int = 3,
                 roof: float = NEAR_ROOF):
        if not isinstance(tools, Toolbox):
            raise TypeError("tools 要是 agentlab.Toolbox(ROUTE)：闭环用 2-12 的工具箱在真卡上校验、计时")
        for name, value, low in (("pairs", pairs, 5), ("budget", budget, 1), ("patience", patience, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= 1000:
                raise ValueError(f"{name} 要是 {low} 到 1000 的整数")
        if isinstance(roof, bool) or not isinstance(roof, (int, float)) or not 0 < roof <= 2:
            raise ValueError("roof 要是 0 到 2 之间的数：拷贝一遍 x 的耗时 ÷ 当前版本的耗时到了它就停")
        start = _loop_sources(tools.op, tools.route)["start"] if start is None else start
        if not isinstance(start, str) or not start.strip():
            raise ValueError("start 要是起点的完整源码")
        self.tools, self.start, self.incumbent = tools, start, start
        self.pairs, self.budget, self.patience, self.roof = pairs, budget, patience, float(roof)
        #: 台账：每个裁决过的候选一行，candidate、note、thought、source 和交给 Agent 的观察（observation）。
        self.ledger: list[dict] = []
        #: 停下的理由：None、"roof"、"patience"、"budget"，或者 "broken"（工具、当前版本出了问题，不是候选的错）。
        self.stopped: str | None = None
        #: 当前版本最近一次量到的「拷贝一遍 x 的耗时 ÷ 当前版本的耗时」。
        self.vs_copy: float | None = None
        self._decide = None
        self._checked = False  # 当前版本校验过没有：起点要先过一次七种形状，收下的候选都过过
        self._broken = ""
        self._final: Observation | None = None
        self._remeasured: Observation | None = None  # 复测那次配对计时的原始观察（每一对的毫秒数），交成绩、存档用

    def use(self, fn) -> None:
        """裁决换成你的函数：fn(e) 拿到一个候选的证据，交回 True（收）或 False（不收）。"""
        if not callable(fn):
            raise TypeError("要交一个函数：它拿到一个候选的证据 e，交回 True（收）或 False（不收）")
        self._decide = fn
        print(f"闭环的裁决现在用 {getattr(fn, '__name__', '你的函数')}：候选过了校验、配对测完以后，交给它决定收不收")

    # ------------------------------------------------------------ 量噪声、裁决一个候选

    def noise(self) -> Observation:
        """当前版本自己和自己配对比：一个进程里轮流调用它，看每一对的「改进」能有多大，交回噪声带。"""
        measured = self._measure(self.incumbent)
        if measured.get("ok") is not True:
            print(f"没量成：{measured.get('message')}")
            return measured
        gains = _pair_gains(measured["same"])
        low, middle, high = _spread(gains)
        band = max(abs(low), abs(high))
        current = statistics.median(first for first, _ in measured["times"])
        ratio = measured["copy_ms"] / current
        self.vs_copy = ratio
        print(f"同一份源码自己和自己比：{len(gains)} 对，一个进程里连着调用两次算一对，每次调用之后等 GPU 空下来。")
        print(f"每一对的「改进」(前 − 后) ÷ 前：p10 {_pct(low)}，中位数 {_pct(middle)}，p90 {_pct(high)}。")
        print(f"噪声带 ±{_pct(band, sign=False)}：源码一个字没改，八成配对的「改进」都在这个范围以内。")
        print(f"当前版本 {current:.4g} ms（中位数）；拷贝一遍 x {measured['copy_ms']:.4g} ms，拷贝 ÷ 当前版本 = {ratio:.2f}"
              f"（到 {self.roof:g} 算贴近屋顶）。")
        return Observation({"tool": "noise", "ok": True, "pairs": len(gains), "p10": _round(low, 3),
                            "median": _round(middle, 3), "p90": _round(high, 3), "noise": _round(band, 3),
                            "median_ms": _round(current), "copy_ms": measured["copy_ms"], "vs_copy": _round(ratio, 3)})

    def judge(self, source: str, *, note: str = "", thought: str = "", show: bool = True) -> Observation:
        """裁决一个候选：七种形状校验 → 和当前版本在一个进程里配对测 pairs 对 → 裁决 → 记进台账 → 看停不停。

        交回交给 Agent 的观察：accepted 是收没收；过了校验时有 gain（配对改进的中位数）、noise（噪声带）、wins
        （候选更快的对数）；没过时是校验的失败（stage、reason、shape……）。闭环停了，观察里有 stop。
        """
        if self.stopped:
            return self._refuse("stopped", f"闭环已经停了：{self._stop_text()}。不再收候选")
        if not isinstance(source, str) or not source.strip():
            return self._refuse("bad_arguments", "source 要是完整的源码（非空字符串）")
        if not isinstance(note, str):
            return self._refuse("bad_arguments", "note 要是一句话（字符串）：这一版改了什么")
        if source == self.incumbent or any(row["source"] == source for row in self.ledger):
            return self._refuse("duplicate", "这份源码就是当前版本，或者已经裁决过：不重复测，换一处再改")
        number = len(self.ledger) + 1
        if show:
            self._print_candidate(number, note, thought, source)
        measured = self._measure(source)
        if measured.get("ok") is not True and measured.get("reason") in ("environment", "incumbent"):
            self.stopped, self._broken = "broken", measured.get("message", "")
            observation = Observation({"tool": "propose", "candidate": number, "ok": False, "accepted": False} | {
                key: value for key, value in measured.items() if key not in ("tool", "seconds", "ok")} | {"stop": "broken"})
            if show:
                print(f"没能裁决，不是候选的错：{self._broken}\n闭环停了：先把问题修好，再新建一个闭环。")
            return observation
        if measured.get("ok") is not True:
            stage = measured.get("stage")
            fields = {key: value for key, value in measured.items() if key not in ("tool", "seconds", "ok", "message")}
            observation = Observation({"tool": "propose", "candidate": number, "ok": False, "accepted": False} | fields | {
                "message": f"不收：停在{_STAGE_NAMES.get(stage, stage)}。{measured.get('message', '')}。当前版本不变"})
        else:
            observation = self._weigh(number, measured, source)
        self.ledger.append({"candidate": number, "note": note, "thought": thought, "source": source,
                            "observation": observation})
        self._check_stop()
        observation["left"] = self.budget - len(self.ledger)
        if self.stopped:
            observation["stop"] = self.stopped
        if show:
            self._print_verdict(observation)
        return observation

    def _measure(self, source: str) -> Observation:
        measured = self.tools._run("pair", source, incumbent=self.incumbent, pairs=self.pairs,
                                   check_incumbent=not self._checked)
        if measured.get("ok") is True:
            self._checked = True
        return measured

    def _weigh(self, number: int, measured: Mapping, source: str) -> Observation:
        """配对测完了：交给裁决函数，收下就换当前版本；交回观察（不含 left、stop）。"""
        paired = _paired(measured)
        gains, middle, band, wins = (paired[key] for key in ("gains", "middle", "band", "wins"))
        accepted, problem = self._verdict(paired["evidence"])
        incumbent_ms, candidate_ms = paired["incumbent_ms"], paired["candidate_ms"]
        facts = _pair_text(paired)
        if problem:
            text = f"不收：{problem}。{facts}。当前版本不变"
        elif accepted:
            text = f"收下：{facts}。当前版本换成这个候选"
        elif middle < -band:
            text = f"不收：候选更慢。{facts}。当前版本不变"
        else:
            text = f"不收：{facts}，改进没超出噪声带。当前版本不变"
        if accepted:
            self.incumbent = source
        self.vs_copy = measured["copy_ms"] / (candidate_ms if accepted else incumbent_ms)
        return Observation({"tool": "propose", "candidate": number, "ok": True, "accepted": accepted,
                            "stage": "pair", "passed": measured["passed"], "total": measured["total"],
                            "message": text, "gain": _round(middle, 3), "noise": _round(band, 3), "wins": wins,
                            "pairs": len(gains), "incumbent_ms": _round(incumbent_ms), "candidate_ms": _round(candidate_ms),
                            "vs_copy": _round(self.vs_copy, 3)})

    def _verdict(self, evidence: dict) -> tuple[bool, str | None]:
        """交给裁决函数（默认是工具箱自带的 decide）：交回（收不收，裁决函数自己出的问题）。出错、交回的不是 True
        或 False，都按不收处理。"""
        try:
            result = (self._decide or decide)(copy.deepcopy(evidence))
        except Exception as error:  # 裁决函数出错只算这个候选没收下，闭环照样往下走
            return False, f"裁决函数出错了（{type(error).__name__}: {_first_line(error)}），按不收处理"
        if not _is_bool(result):
            return False, f"裁决函数要交回 True 或 False，现在交回的是 {result!r}"[:160] + "，按不收处理"
        return bool(result), None

    def _refuse(self, reason: str, message: str) -> Observation:
        return Observation({"tool": "propose", "ok": False, "accepted": False, "stage": "call", "reason": reason,
                            "message": message})

    # ------------------------------------------------------------ 停不停

    def _misses(self) -> int:
        """台账末尾连续几个候选没收下。"""
        count = 0
        for row in reversed(self.ledger):
            if row["observation"]["accepted"]:
                break
            count += 1
        return count

    def _check_stop(self) -> None:
        if self.vs_copy is not None and self.vs_copy >= self.roof:
            self.stopped = "roof"
        elif self._misses() >= self.patience:
            self.stopped = "patience"
        elif len(self.ledger) >= self.budget:
            self.stopped = "budget"

    def _stop_text(self) -> str:
        return {
            "roof": f"当前版本已经贴近屋顶：拷贝一遍 x 的耗时 ÷ 当前版本的耗时 = {self.vs_copy or 0:.2f}，不小于 {self.roof:g}。"
                    "这个算子归带宽管，再改也快不了多少",
            "patience": f"连续 {self.patience} 个候选都没收下",
            "budget": f"交满了 {self.budget} 个候选",
            "broken": f"没能裁决，不是候选的错：{self._broken}",
        }.get(self.stopped or "", "还没停")

    # ------------------------------------------------------------ 回放录好的候选

    def step(self, plan: Recorded) -> Observation | None:
        """从录好的候选里交下一个给闭环裁决；闭环停了或者候选交完了，就说一声，交回 None。"""
        self._check_plan(plan)
        if self.stopped:
            print(f"闭环已经停了：{self._stop_text()}。" + (f"还有 {plan.remaining} 个候选没交。" if plan.remaining else ""))
            return None
        if plan.position == 0:
            kind = "示意轨迹" if plan.meta.get("illustrative") else f"录制的轨迹（{plan.meta.get('model') or '模型没有写'}）"
            print(f"{kind} · {_ROUTE_LABELS[plan.route]} · {len(plan.candidates)} 个候选。{plan.meta.get('note', '')}")
        candidate = plan.next()
        if candidate is None:
            print(f"Agent 不再交候选：{plan.report}")
            return None
        observation = self.judge(candidate["source"], note=candidate["note"], thought=candidate["thought"])
        recorded_view = candidate.get("observation") or {}
        differ = [key for key in _LOOP_STRUCTURAL if key in recorded_view and recorded_view[key] != observation.get(key)]
        if differ:
            print("录制时不一样：" + "，".join(f"{key} 是 {json.dumps(recorded_view[key], ensure_ascii=False)}"
                                         for key in differ) + "。Agent 后面的思考是照录制时的结果想的。")
        return observation

    def run(self, plan: Recorded) -> None:
        """一直交下去，直到闭环说停，或者录好的候选交完。"""
        self._check_plan(plan)
        already = self.stopped  # 停下的那一步自己会说停在哪条规则上；之前就停了，这里再说一遍
        while not self.stopped and plan.remaining:
            self.step(plan)
        print()
        if already:
            print(f"闭环已经停了：{self._stop_text()}。")
        if self.stopped:
            print(f"录好的候选还有 {plan.remaining} 个没交。" if plan.remaining else "录好的候选都交完了。")
        else:
            print(f"Agent 不再交候选：{plan.report}")
        print(self._summary())

    def _check_plan(self, plan) -> None:
        if not isinstance(plan, Recorded):
            raise TypeError("plan 要是 agentlab.recorded(ROUTE) 读出来的录好的候选")
        if plan.route != self.tools.route:
            raise ValueError(f"录好的候选是 {_ROUTE_LABELS[plan.route]}的，闭环是 {_ROUTE_LABELS[self.tools.route]}的")
        if plan.meta["task"] != self.tools.op:
            raise ValueError(f"录好的候选的任务是 {plan.meta['task']}，闭环的任务是 {self.tools.op}")
        if plan.start != self.start:
            raise ValueError("录好的候选和闭环的起点不一样：用 agentlab.Loop(tools, start=plan.start)")

    # ------------------------------------------------------------ 显示

    def _print_candidate(self, number: int, note: str, thought: str, source: str) -> None:
        print(f"\n—— 候选 {number}：{note or '（没写改了什么）'} ——")
        if thought:
            print(f"Agent：{thought}")
        print("源码相对当前版本改了这几行：")
        for line in _changed_lines(self.incumbent, source):
            print("  " + line)

    def _print_verdict(self, observation: Mapping) -> None:
        if observation.get("ok") is True:
            print(f"校验：✓ {observation['passed']}/{observation['total']} 种形状")
            print(f"配对：{observation['pairs']} 对；当前版本 {observation['incumbent_ms']:.4g} ms，"
                  f"候选 {observation['candidate_ms']:.4g} ms（中位数）")
            print(f"裁决：{observation['message']}")
        else:
            print(f"裁决：{observation['message']}（reason 是 {observation.get('reason')}）")
        print(self._summary())
        if self.stopped:
            print(f"闭环停了：{self._stop_text()}。")

    def _summary(self) -> str:
        taken = sum(row["observation"]["accepted"] for row in self.ledger)
        roof = f"；拷贝 ÷ 当前版本 = {self.vs_copy:.2f}" if self.vs_copy is not None else ""
        return (f"台账：交了 {len(self.ledger)} 个，收下 {taken} 个，末尾连续 {self._misses()} 个没收下"
                f"（预算 {self.budget} 个，耐心 {self.patience} 个）{roof}")

    def table(self):
        """台账：每个候选一行，改了什么、校验、配对改进的中位数、噪声带、裁决（pandas 表格）。"""
        import pandas as pd

        rows = []
        for row in self.ledger:
            seen = row["observation"]
            measured = seen.get("ok") is True
            rows.append({"候选": row["candidate"], "改了什么": row["note"],
                         "校验": f"✓ {seen['passed']}/{seen['total']}" if measured else f"✗ {seen.get('shape') or seen.get('stage')}",
                         "配对改进（中位数）": _pct(seen["gain"]) if measured else "—",
                         "噪声带": "±" + _pct(seen["noise"], sign=False) if measured else "—",
                         "候选快的对数": f"{seen['wins']}/{seen['pairs']}" if measured else "—",
                         "裁决": "收下" if seen["accepted"] else "不收"})
        columns = ["候选", "改了什么", "校验", "配对改进（中位数）", "噪声带", "候选快的对数", "裁决"]
        return pd.DataFrame(rows, columns=columns).set_index("候选")

    def __repr__(self) -> str:
        taken = sum(row["observation"]["accepted"] for row in self.ledger)
        current = "起点" if self.incumbent == self.start else f"候选 {self._incumbent_number()}"
        judge = getattr(self._decide, "__name__", "你的函数") if self._decide else "工具箱自带的 decide"
        return "\n".join([
            f"可靠的优化闭环 · {_ROUTE_LABELS[self.tools.route]}",
            f"当前版本：{current}；台账：交了 {len(self.ledger)} 个候选，收下 {taken} 个"
            + (f"；已经停了（{self._stop_text()}）" if self.stopped else ""),
            f"裁决：先在 {len(self.tools.task['shapes'])} 种形状上校验，再和当前版本在一个进程里配对测 {self.pairs} 对；"
            f"配对改进的中位数超出噪声带才收（裁决函数：{judge}）",
            f"停：当前版本贴近屋顶（拷贝一遍 x 的耗时 ÷ 当前版本的耗时 ≥ {self.roof:g}）、连续 {self.patience} 个没收下、"
            f"或者交满 {self.budget} 个",
        ])

    def _incumbent_number(self) -> int | None:
        return next((row["candidate"] for row in self.ledger if row["source"] == self.incumbent), None)

    # ------------------------------------------------------------ 复测、交成绩

    def finish(self) -> Observation:
        """复测：新进程里，起点和最终的当前版本在计时的形状上配对测 pairs 对，最终版本再过一遍七种形状的校验，
        再量拷贝一遍 x。台账里的改进是一步一步比出来的，这一次直接拿最终版本和起点比。"""
        measured = self.tools._run("pair", self.incumbent, incumbent=self.start, pairs=self.pairs, check_incumbent=True)
        if measured.get("ok") is not True:
            print(f"复测没成：{measured.get('message')}")
            self._final = self._remeasured = None
            return measured
        self._remeasured = measured
        taken = [row["observation"] for row in self.ledger if row["observation"]["accepted"]]
        self._final = final = _finish_view(measured, [seen["gain"] for seen in taken])
        print(f"复测：新进程里，起点和最终版本在 {measured['shape']} 上配对测 {final['pairs']} 对；最终版本又过了一遍 "
              f"{measured['total']} 种形状的校验。")
        if not taken:
            print("台账里一个候选都没收下：最终版本就是起点，这一次是它自己和自己比。")
        print(f"起点 {final['start_ms']:.4g} ms → 最终 {final['median_ms']:.4g} ms（中位数），起点 ÷ 最终 = {final['speedup']:.3g}"
              f"（配对改进的中位数 {_pct(final['gain'])}，噪声带 ±{_pct(final['noise'], sign=False)}）。")
        if taken:
            print(f"台账里收下了 {len(taken)} 个候选：按各次裁决时的配对改进推算，起点 ÷ 最终应该是 {final['claimed']:.3g}。")
        print(f"拷贝一遍 x：{final['copy_ms']:.4g} ms，拷贝 ÷ 最终版本 = {final['copy_ms'] / final['median_ms']:.2f}"
              f"（到 {self.roof:g} 算贴近屋顶）。")
        return final

    def metrics(self) -> dict[str, float]:
        """复测的数，交成绩用：start_ms（起点）、median_ms、p10_ms、p90_ms、gbps（最终版本）、copy_ms（拷贝一遍 x）。

        按复测的每一对毫秒数算，不像观察那样只留 4 位有效数字：交上去的数和存档的原始样本对得上。"""
        if self._final is None:
            raise RuntimeError("还没有复测：闭环停下以后先运行 loop.finish()")
        return _finish_metrics(self._remeasured)


def _finish_view(measured: Mapping, taken: list[float]) -> Observation:
    """复测（起点和最终版本配对测完）的观察：两边的中位数、最终版本的 p10、p90 和有效带宽、起点 ÷ 最终、配对改进和
    噪声带；taken 是各次换上当前版本时的配对改进，claimed 是按它们推算的起点 ÷ 最终。2-13 的闭环、3-11 的团队都用它。"""
    start_times = sorted(first for first, _ in measured["times"])
    final_times = sorted(second for _, second in measured["times"])
    start_ms, final_ms = _quantile(start_times, 0.5), _quantile(final_times, 0.5)
    gains = _pair_gains(measured["times"])
    claimed = math.prod(1 / (1 - gain) for gain in taken if gain < 1)
    return Observation({
        "tool": "finish", "ok": True, "pairs": len(gains), "accepted": len(taken),
        "start_ms": _round(start_ms), "median_ms": _round(final_ms), "p10_ms": _round(_quantile(final_times, 0.1)),
        "p90_ms": _round(_quantile(final_times, 0.9)), "gbps": _round(measured["bytes"] / final_ms / 1e6),
        "copy_ms": measured["copy_ms"], "speedup": _round(start_ms / final_ms, 3),
        "gain": _round(statistics.median(gains), 3), "noise": _round(_noise_band(measured["same"]), 3),
        "claimed": _round(claimed, 3)})


def _finish_metrics(measured: Mapping) -> dict[str, float]:
    """复测交成绩的数：按每一对的毫秒数算（不四舍五入），拷贝用工作进程交回的原始样本的中位数。"""
    start = sorted(first for first, _ in measured["times"])
    final = sorted(second for _, second in measured["times"])
    middle = _quantile(final, 0.5)
    raw = getattr(measured, "_raw", None) or {}
    return {"start_ms": _quantile(start, 0.5), "median_ms": middle, "p10_ms": _quantile(final, 0.1),
            "p90_ms": _quantile(final, 0.9), "gbps": measured["bytes"] / middle / 1e6,
            "copy_ms": raw["copy"]["median_ms"] if "copy" in raw else measured["copy_ms"]}


def run_loop(loop: Loop, *, base_url: str, model: str, api_key: str | None = None, max_steps: int = 12,
             temperature: float = 0.2, timeout: float = 120, show: bool = True) -> AgentRun:
    """让你自己的大模型在闭环里当 Agent：它能用 compile、check、bench 自己试，用 propose(source, note) 把候选交给
    闭环裁决。闭环停了（贴近屋顶、连续 patience 个没收下、交满 budget 个），就不再请求大模型。

    接口、Key 和 max_steps 同 run_agent。交回的 AgentRun 里 final 是闭环最后的当前版本；run.save(path) 存下来，
    以后 loop.run(recorded(route, path)) 不请求大模型也能回放它交的候选。
    """
    url = _endpoint(base_url)
    model, api_key = _online_key(url, model, max_steps, api_key)
    tools, goal = loop.tools, _loop_prompt(loop)
    schemas = [schema for schema in tools.schemas() if schema["function"]["name"] in _LOOP_TOOLS] + [_propose_schema(tools)]
    if show:
        print(f"在线 Agent · 可靠的优化闭环 · {_ROUTE_LABELS[tools.route]} · 模型 {model} · 最多请求 {max_steps} 次")

    def dispatch(name, arguments, thought, previous, number):
        if name == "propose":
            if (not isinstance(arguments, dict) or set(arguments) - {"source", "note"}
                    or not _source_of(arguments).strip() or not isinstance(arguments.get("note", ""), str)):
                observation = loop._refuse("bad_arguments", '参数只能是 {"source": 完整源码, "note": 一句话}')
                if show:
                    print(f"\n—— 第 {number} 步 ——\n行动：propose(…)，参数不合规\n观察：\n{_json_text(observation)}")
                return observation, ""
            source = arguments["source"]
            return loop.judge(source, note=arguments.get("note", ""), thought=thought, show=show), source
        code = _source_of(arguments)
        if show:
            _print_step(number, thought, name, previous, code, number == 1)
        if name in _LOOP_TOOLS:
            observation = tools.call(name, arguments)
        else:
            observation = tools._refuse(name, "unknown_tool", f"没有叫 {name} 的工具，只有 {'、'.join(_LOOP_TOOLS)} 和 propose")
        if observation.get("reason") == "bad_arguments":
            code = ""
        if show:
            print("观察：")
            print(_json_text(observation))
        return observation, code

    opening = f"当前版本（起点）的源码：\n```\n{loop.incumbent}```\n它在七种形状上都对。开始吧。"
    steps, report, extra = _converse(url, api_key, model, goal, opening, schemas, dispatch, start=loop.incumbent,
                                     max_steps=max_steps, temperature=temperature, timeout=timeout,
                                     done=lambda: f"（闭环停了：{loop._stop_text()}）" if loop.stopped else None)
    meta = {"model": model, "base_url": url, "goal": goal, "start": loop.start, "illustrative": False,
            "loop": loop.stopped} | extra
    if show:
        print(f"\n—— Agent 收尾 ——\n{report}")
        print(loop._summary())
    stage = RELIABLE_LOOP_STAGE if tools.op == "bias_gelu" else BOSS_STAGE  # 2-13 的任务，或者铸造城 Boss 的另外两个算子
    return AgentRun(tools.route, "online", steps, loop.incumbent, report, meta, stage, task=tools.op)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(_worker_main(Path(sys.argv[2])))
    sys.exit("用法：python -m hello_gpu.agentlab --worker <调用目录>（由 agentlab.Toolbox 启动，不用手动运行）")

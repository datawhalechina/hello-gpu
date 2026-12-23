"""3-12 GEAK 剖析与复现（关卡 trial-geak）的实验室接口。

GEAK（https://github.com/AMD-AGI/GEAK，Apache-2.0）是 AMD 的算子优化 Agent。这一关只看它的单 kernel 流程 kernel_workflow，
版本钉在 v4.3.0，任务是它的官方示例 examples/tasks/knn（HIP 写的 k 近邻）：

    geak.anatomy()                 kernel_workflow 的一轮拆开看：每个环节在 v4.3.0 源码的哪一行，3-11 的团队怎么做
    geak.sandbox()                 GEAK 在哪儿跑：docker 新开的容器，或者本来就是容器的实例；宿主机上一律不启动
    run = geak.Run(budget=2)       准备工作目录和容器里的启动脚本 run.sh；run.start() 启动，run.status() 看进度，run.stop() 停
    result = geak.load(run)        读这次运行：每轮的方向、工程师自报、verify 重测、合并、换没换、Director 的最终验证
    geak.compare(result)           和 3-11 的团队并排比
    geak.check_settle(fn)          核对读者照源码写的「一轮收尾」：八个编的样例，不调用大模型、不用 GPU；result.replay(fn) 拿这次运行核对
    rep = geak.reproduce(result)   在容器里另开进程，按配对计时复测 GEAK 交出的版本（官方示例的 15 个用例）；rep.metrics() 交成绩

GEAK 要以 IS_SANDBOX=1 claude --dangerously-skip-permissions 启动 Claude Code（GEAK 的 README），大模型能在机器上执行任何
命令，所以这个模块只在容器里启动它：GEAK 的源码、依赖、Claude Code 和运行的产出都放在工作目录里，docker 只挂这一个目录。
Key 只经过环境变量交给容器，不写文件、不进命令行。复测也在容器里跑，因为 GEAK 改过的源码和 Python 包装也是大模型写的。
这个模块自己不用 torch；复测脚本 geak_measure.py 在容器里用。
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .paths import artifact_root

#: 关卡 id：通关凭证用它。
STAGE = "trial-geak"
GEAK_REPO = "https://github.com/AMD-AGI/GEAK"
#: 钉的版本：GitHub 上的 v4.3.0 release（2026-11-16 发布，2026-11-30 核对时是最新的一版）。行号、默认值都按这一版。
GEAK_REF = "v4.3.0"
#: Claude Code 的版本：GEAK 要 2.1.177 或更新（README、geak/bootstrap.py 的 CLAUDE_MIN_VERSION），v4.3.0 的发布说明写了和
#: 2.1.310 兼容，就装这一版（安装命令同 geak/bootstrap.py：curl -fsSL https://claude.ai/install.sh | bash -s <版本>）。
CLAUDE_VERSION = "2.1.310"
#: 容器镜像：Docker Hub 上 rocm/pytorch 的这个标签（ROCm 10.2.0、Ubuntu 24.04、Python 3.12、PyTorch 2.15.0；2026-11-18 推送，
#: 和 latest 是同一个镜像，Docker Hub 标的大小 12,518,961,170 字节；2026-11-30 核对）。
IMAGE = "rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0"
#: 官方示例任务：examples/tasks/knn。
TASK = "knn"
#: kernel_lane.js 的三个默认值：赢家比累计最优快 2% 以上才换上（第 84 行），候选要比起点快（第 92–95 行，默认 1.0），
#: Director 的结果比 TechLead 报的低 10% 以上就标 flagged（roles/director.md 第 346 行）。
MIN_IMPROVE = 0.02
CANDIDATE_FLOOR = 1.0
DIRECTOR_TOLERANCE = 0.10

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_TEXT_LIMIT = 80


def _x(value) -> str:
    """加速比写成 1.23×；没有就是 —。"""
    return f"{value:.3g}×" if _number(value) is not None else "—"


def _number(value) -> float | None:
    """有限的数转成 float，否则 None（bool 不算数）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _short(text, limit: int = _TEXT_LIMIT) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


# ---------------------------------------------------------------- 剖析：kernel_workflow 的一轮

@dataclass(frozen=True)
class _Step:
    """kernel_workflow 的一个环节：GEAK 怎么做、在 v4.3.0 源码的哪几行（文件、行号、这一行里的一段原文）、3-11 的团队怎么做。"""

    name: str
    geak: str
    where: tuple[tuple[str, int, str], ...]
    team: str


_LANE = "kernel_workflow/kernel_lane.js"
_ANATOMY = (
    _Step("定方向", "TechLead（Claude 子 Agent）读测量、黑板和台账，定这一轮互不重叠的方向（角色说明要它每轮约 2–3 个），或者说停",
          ((_LANE, 2934, "roleAgent('tech_lead', 'plan_round'"), ("kernel_workflow/roles/tech_lead.md", 209, "~2–3 directions")),
          "技术负责人（大模型）每轮最多 width 个方向，或者说停"),
    _Step("派活、扣预算", "代码把方向截到剩余预算；一个方向算 1，deep_explore 算 2，并且那一轮只派它",
          ((_LANE, 2987, "plan.directions.slice(0, remaining)"), (_LANE, 2999, "DEEP_COST : 1")),
          "编排器只派预算够的方向，一个算 1"),
    _Step("改源码", "专职工程师（algorithm、memory、compute、host_runtime，或 deep_explore）在自己的工作区里改、编译、测，"
                    "交回自报的加速比和补丁",
          ((_LANE, 3079, "${isDeep ? 'deep' : 'eng'} ${d.id}:${d.specialty}"),),
          "工程师（大模型）只交一份完整源码，自己不编译、不测"),
    _Step("验证", "verify_engineer（另一个子 Agent）在干净的工作区重放补丁，跑 COMMANDMENT 里的校验和全部计时用例，"
                  "和真起点比几何平均；工程师自报的数不算",
          ((_LANE, 3118, "roleAgent('verify_engineer', 'verify'"),),
          "代码：七种形状校验，再和这一轮开始时的当前版本在一个进程里配对测"),
    _Step("哪些算数", "verify 说 verified、校验 pass、加速比大于 1.0（比起点快）",
          ((_LANE, 3157, "says(r.ver.status, 'verified')"), (_LANE, 3158, "says(r.ver.correctness, 'pass')")),
          "配对改进的中位数超出噪声带才收下"),
    _Step("合并", "两个以上算数时 Integrator 试着合并，比单个最好的还快才进候选",
          ((_LANE, 3202, "if (verified.length >= 2)"), (_LANE, 3221, "integPrim > Math.max(")),
          "没有：一轮只换上一个"),
    _Step("换不换", "候选按重测的加速比排序，最快的比累计最优快 2%（min_improve）以上才换上，提交进标准工作区",
          ((_LANE, 3232, "candidates.sort((a, b) => b.geomean - a.geomean)"),
           (_LANE, 3234, "winner.geomean > cumulative * (1 + MIN_IMPROVE)"), (_LANE, 84, ": 0.02")),
          "收下的里配对改进最大的那个，收下就换"),
    _Step("停", "预算用完、连续 2 轮没进展，或者 TechLead 说停",
          ((_LANE, 2862, "dispatched < BUDGET && noImprove < MAX_NO_IMPROVE"), (_LANE, 442, ": 2, 10)"),
           (_LANE, 2978, "plan.stop")),
          "预算用完、连续 patience 轮没换上，或者技术负责人说停"),
    _Step("记忆", "每轮 TechLead 重写洞察黑板、往假设台账追加几行，结论（confirmed、partial、dead_end）也是它写",
          ((_LANE, 3577, "roleAgent('tech_lead', 'update_memory'"), (_LANE, 3591, "history.insights = mem.insights"),
           (_LANE, 3592, "history.ledger.concat(mem.ledger)")),
          "台账的结论由编排器按验证的数写，教训和黑板由技术负责人写，黑板每条要指向台账"),
    _Step("最后一关", "Director 从原始任务新建工作区，重放 final_patch，和真起点比；比 TechLead 报的低 10% 以上标 flagged",
          ((_LANE, 3699, "roleAgent('director', 'validate'"), ("kernel_workflow/roles/director.md", 346,
                                                               "Director LOWER than claim by >10%")),
          "复测：新进程里最终版本和起点配对测"),
    _Step("在 RX 9070 XT 上", "gfx1201 但不是 R9700：屋顶线记为 unknown-device-not-r9700，提到峰值、屋顶的方向被代码滤掉；"
                              "整个 gfx1201 一族（包括 R9700）都不读专家技能和学到的卡片",
          ((_LANE, 2351, "'unknown-device-not-r9700'"), (_LANE, 2961, "ROOFLINE_STATUS.startsWith('unknown')"),
           (_LANE, 2360, "USE_LEARNED_READ = false")),
          "—"),
)


def anatomy(checkout: str | Path | None = None):
    """把 kernel_workflow 的一轮拆成几个环节：GEAK 怎么做、在 v4.3.0 源码的哪一行、3-11 的团队怎么做。交回一张表（pandas）。

    checkout 是一份 GEAK 的源码（例如跑完以后工作目录里的 GEAK/，Run.checkout）：写了就逐行核对引的原文还在不在那一行，
    版本变了、行号挪了会标出来。"""
    import pandas as pd

    rows, problems = [], []
    for step in _ANATOMY:
        row = {"环节": step.name, "GEAK": step.geak, "源码（v4.3.0）": "、".join(f"{Path(file).name}:{line}"
                                                                        for file, line, _ in step.where),
               "你的团队（3-11）": step.team}
        if checkout is not None:
            missing = [f"{Path(file).name}:{line}" for file, line, quote in step.where
                       if not _quote_at(Path(checkout), file, line, quote)]
            row["核对"] = "✓" if not missing else "✗ " + "、".join(missing)
            problems += missing
        rows.append(row)
    print(f"GEAK {GEAK_REF} 的 kernel_workflow：一轮里谁定、谁改、谁验、谁合，对照 3-11 的团队。"
          f"源码在 {GEAK_REPO}/tree/{GEAK_REF}/kernel_workflow")
    if checkout is not None:
        print(f"拿 {checkout} 核对：{len(_ANATOMY) - sum(row['核对'] != '✓' for row in rows)}/{len(_ANATOMY)} 个环节引的原文都在原来那一行"
              + (f"；对不上的：{'、'.join(problems)}（版本不是 {GEAK_REF}，或者源码改过）" if problems else ""))
    return pd.DataFrame(rows)


def _quote_at(root: Path, file: str, line: int, quote: str) -> bool:
    try:
        lines = (root / file).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    return 0 < line <= len(lines) and quote in lines[line - 1]


# ---------------------------------------------------------------- 在哪儿跑：只在容器里

#: 容器里常见的几个标记：docker 的 /.dockerenv、podman 的 /run/.containerenv、systemd-nspawn 等设的环境变量 container、
#: Kubernetes 给每个 Pod 设的 KUBERNETES_SERVICE_HOST，以及 1 号进程的 cgroup 路径。
_CONTAINER_FILES = ("/.dockerenv", "/run/.containerenv")
_CGROUP_MARKS = ("docker", "kubepods", "containerd", "libpod", "lxc")


def _inside_container() -> bool:
    if any(Path(path).exists() for path in _CONTAINER_FILES):
        return True
    if os.environ.get("container") or os.environ.get("KUBERNETES_SERVICE_HOST"):
        return True
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(mark in cgroup for mark in _CGROUP_MARKS)


def _docker() -> tuple[str | None, str | None]:
    """docker 能不能用：交回（服务端版本，None）或者（None，为什么不能用）。"""
    if shutil.which("docker") is None:
        return None, "没装 docker（找不到 docker 命令）"
    try:
        done = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True,
                              timeout=20)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"docker info 没有回应：{error}"
    if done.returncode != 0:
        lines = (done.stderr or done.stdout).strip().splitlines()
        detail = _short(lines[-1] if lines else "没有输出", 120)
        return None, f"docker info 失败（当前用户要能访问 docker 服务，通常是加进 docker 组）：{detail}"
    return done.stdout.strip() or "?", None


def _image_present(image: str) -> bool | None:
    try:
        done = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.returncode == 0


@dataclass(frozen=True)
class Sandbox:
    """GEAK 能在哪儿跑。docker：docker 服务端版本（不能用时是 None，why 是原因）；inside：这台机器本身是不是容器；
    kfd、render：GPU 的设备节点；image：镜像在不在本地（没查是 None）。"""

    docker: str | None
    why: str | None
    inside: bool
    kfd: bool
    render: tuple[str, ...]
    image: bool | None

    @property
    def engine(self) -> str | None:
        """默认的启动方式：有 docker 就新开容器；没有就是 None。本来就在容器里时，要在 Run 里明写 engine="here"。"""
        return "docker" if self.docker else None


def sandbox(image: str = IMAGE) -> Sandbox:
    """检查 GEAK 能在哪儿跑，打印每一项。GEAK 要以跳过权限的方式启动 Claude Code，所以只在容器里跑：
    有 docker 就新开一个容器，只挂工作目录；这台机器本身就是容器（云平台的实例）时，可以在 Run 里写 engine="here" 直接跑；
    两样都没有就不启动。"""
    version, why = _docker()
    inside = _inside_container()
    render = tuple(sorted(str(path) for path in Path("/dev/dri").glob("renderD*")))
    box = Sandbox(version, why, inside, Path("/dev/kfd").exists(), render, _image_present(image) if version else None)
    print("GEAK 在哪儿跑（它要以跳过权限的方式启动 Claude Code，只在容器里跑）")
    print(f"  ✓ docker {version}：新开一个容器，只挂工作目录" if version else f"  ✗ docker：{why}")
    print("  ✓ 这台机器本身是容器：没有 docker 时可以写 Run(..., engine=\"here\") 在这里直接跑" if inside
          else "  – 这台机器不是容器：只能用 docker 新开容器")
    devices = (["/dev/kfd"] if box.kfd else []) + list(render)
    print(f"  ✓ GPU 设备：{'、'.join(devices)}" if box.kfd and render
          else "  ✗ GPU 设备：/dev/kfd 或 /dev/dri/renderD* 不在，容器里也看不到 GPU")
    if version:
        print(f"  ✓ 镜像 {image} 已经在本地" if box.image else
              f"  ⚠ 本地还没有镜像 {image}：第一次启动先拉取（Docker Hub 标的大小约 12.5 GB）")
        print("→ Run 默认用 docker 新开容器。")
    elif inside:
        print("→ 没有 docker；这里本身是容器，确认里面没有别的重要文件以后，用 Run(..., engine=\"here\")。")
    else:
        print("→ 两样都没有：不在宿主机上直接以跳过权限的方式运行 GEAK。装好 docker 再来，或者换到云平台的实例。")
    return box


# ---------------------------------------------------------------- 一次运行：工作目录、启动脚本、启动、进度

_RUN_SCRIPT = r"""#!/usr/bin/env bash
# 3-12 GEAK 剖析与复现：hello_gpu.geak 生成的启动脚本。只在容器里运行：docker 新开的容器，或者本来就是容器的实例。
# 装的东西和产出都留在这个目录里：GEAK 的源码 GEAK/、它的 Python 依赖 venv/、Claude Code home/.local/bin、日志 logs/。
set -uo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HOME="$WORK/home"
export PATH="$WORK/venv/bin:$HOME/.local/bin:$PATH"
mkdir -p "$HOME" "$WORK/logs"
step() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$WORK/logs/steps.log"; }
finish() {
  code=$?
  step "结束（退出码 $code）"
  printf '%s\n' "$code" > "$WORK/logs/exit_code"
  if [ -n "${HOST_UID:-}" ]; then chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$WORK" 2>/dev/null || true; fi
}
trap finish EXIT
fail() { step "出错：$1"; exit "${2:-1}"; }

step "检查 GPU"
command -v rocminfo > /dev/null || fail "容器里没有 rocminfo"
rocminfo > "$WORK/logs/rocminfo.txt" 2>&1 || fail "rocminfo 运行失败：容器看不到 GPU"
grep -m1 -oE 'gfx[0-9a-f]+' "$WORK/logs/rocminfo.txt" > "$WORK/logs/gfx" || fail "rocminfo 没有列出 GPU"

step "取 GEAK @@GEAK_REF@@"
if [ ! -d "$WORK/GEAK/.git" ]; then
  git clone --depth 1 --branch @@GEAK_REF@@ @@GEAK_REPO@@.git "$WORK/GEAK" > "$WORK/logs/git.log" 2>&1 \
    || fail "git clone 失败，看 logs/git.log"
fi

step "装 GEAK 的 Python 依赖（venv）"
if [ ! -x "$WORK/venv/bin/python" ]; then
  python3 -m venv --system-site-packages "$WORK/venv" > "$WORK/logs/venv.log" 2>&1 || fail "建 venv 失败，看 logs/venv.log"
fi
GEAK_SKIP_BOOTSTRAP=1 "$WORK/venv/bin/pip" install "$WORK/GEAK" > "$WORK/logs/pip.log" 2>&1 \
  || fail "pip install 失败，看 logs/pip.log"

step "装 Claude Code @@CLAUDE_VERSION@@"
if ! claude --version 2> /dev/null | grep -q '^@@CLAUDE_VERSION@@'; then
  curl -fsSL https://claude.ai/install.sh | bash -s @@CLAUDE_VERSION@@ > "$WORK/logs/claude-install.log" 2>&1 \
    || fail "装 Claude Code 失败，看 logs/claude-install.log"
fi
claude --version > "$WORK/logs/claude-version" 2>&1 || fail "找不到 claude"

step "开跑：kernel_workflow 优化 @@TASK@@，预算 @@BUDGET@@，最长 @@MINUTES@@ 分钟"
cd "$WORK/GEAK"
IS_SANDBOX=1 timeout --kill-after=120 @@MINUTES@@m claude -p \
  "use $WORK/GEAK/kernel_workflow to optimize $WORK/GEAK/examples/tasks/@@TASK@@, budget @@BUDGET@@, gpu_ids 0" \
  --dangerously-skip-permissions --output-format json @@MODEL@@> "$WORK/logs/claude.json" 2> "$WORK/logs/claude.err"
code=$?
step "收一遍运行轨迹"  # 容器一停，跟着跑的 geak_trace_collector 也停了；跑完再收一次，最后几个子 Agent 不漏
python3 "$WORK/GEAK/interface/geak_trace_collector.py" --exp-root "$WORK/GEAK/exp" --any-run \
  --script-dir "$WORK/GEAK/kernel_workflow" --resolve-timeout 60 --out-dir "$WORK/GEAK/exp" \
  > "$WORK/logs/trace.log" 2>&1 || true
[ "$code" -ne 124 ] || fail "到了 @@MINUTES@@ 分钟还没跑完，停下了" 124
[ "$code" -eq 0 ] || fail "claude 的退出码是 $code，看 logs/claude.err" "$code"
step "GEAK 跑完了"
"""

#: 启动时交给容器的环境变量：Key 只经过这里。没写 base_url 时用 Anthropic 的接口（ANTHROPIC_API_KEY）；写了就是网关
#: （ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN），同 GEAK README 的两种写法。
_KEY_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")


class Run:
    """一次 GEAK 运行：工作目录 artifact_root()/geak/<name> 和容器里的启动脚本 run.sh。

    budget：派给工程师的方向数（GEAK 默认 6，这里默认 2）；name：工作目录的名字，默认 knn-budget<预算>，同一个名字再建一次
    就是同一次运行（重跑 Notebook 不会重复启动）；engine：None 是有 docker 就用 docker，"here" 是本来就在容器里、直接跑；
    image：容器镜像；hours：最长跑多久，到时间就停（timeout）；model：交给 claude --model 的模型名，不写用账号的默认。
    """

    def __init__(self, budget: int = 2, *, name: str | None = None, engine: str | None = None, image: str = IMAGE,
                 hours: float = 3, model: str | None = None, root: str | Path | None = None):
        if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 12:
            raise ValueError("budget 要是 1 到 12 的整数：一次派给工程师的方向数")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not 0.25 <= hours <= 24:
            raise ValueError("hours 要在 0.25 到 24 之间")
        if model is not None and (not isinstance(model, str) or not _MODEL.fullmatch(model)):
            raise ValueError("model 要是模型名本身：字母、数字和 . _ : -")
        name = f"{TASK}-budget{budget}" if name is None else name
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("name 只用小写字母、数字和连字符")
        if engine not in (None, "docker", "here"):
            raise ValueError('engine 只能是 None、"docker" 或 "here"')
        if not isinstance(image, str) or not image.strip() or any(char.isspace() for char in image):
            raise ValueError("image 要是镜像名，例如 " + IMAGE)
        self.budget, self.image, self.hours, self.model, self.name = budget, image, hours, model, name
        self._engine = engine
        self.dir = (Path(root) if root is not None else artifact_root() / "geak") / name
        self.logs = self.dir / "logs"
        settings = {"stage": STAGE, "task": TASK, "budget": budget, "geak": GEAK_REF, "claude": CLAUDE_VERSION,
                    "image": image, "hours": hours, "model": model}
        saved = self.dir / "run.json"
        if saved.exists() and self.state != "not_started":
            before = json.loads(saved.read_text(encoding="utf-8"))
            if before != settings:
                raise ValueError(f"{self.dir} 已经按别的设置跑过（{before}）：换一个 name")
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_if_changed(saved, json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
        _write_if_changed(self.dir / "run.sh", self.script())  # 在跑时 bash 一边执行一边读这个文件，内容没变就不碰它

    # ---- 设置

    @property
    def engine(self) -> str | None:
        """这次用什么启动：docker（新开容器）、here（本来就在容器里），或者 None（哪个都用不了）。"""
        if self._engine is not None:
            return self._engine
        return "docker" if shutil.which("docker") else None

    @property
    def container(self) -> str:
        return f"hello-gpu-geak-{self.name}"

    @property
    def checkout(self) -> Path:
        """容器里取下来的 GEAK 源码（跑过以后才有）。"""
        return self.dir / "GEAK"

    def script(self) -> str:
        """容器里运行的启动脚本 run.sh 的内容。"""
        minutes = max(1, round(self.hours * 60))
        model = f"--model {shlex.quote(self.model)} " if self.model else ""
        text = _RUN_SCRIPT
        for key, value in (("GEAK_REF", GEAK_REF), ("GEAK_REPO", GEAK_REPO), ("CLAUDE_VERSION", CLAUDE_VERSION),
                           ("TASK", TASK), ("BUDGET", str(self.budget)), ("MINUTES", str(minutes)), ("MODEL", model)):
            text = text.replace(f"@@{key}@@", value)
        return text

    def command(self, keys: tuple[str, ...] = ("ANTHROPIC_API_KEY",)) -> list[str]:
        """docker 的命令行：只挂工作目录，只交 GPU 的两个设备节点；Key 只写变量名，值从启动它的进程的环境里取。"""
        argv = ["docker", "run", "--rm", "--name", self.container, "--device", "/dev/kfd", "--device", "/dev/dri",
                "-v", f"{self.dir}:/work", "-w", "/work", "-e", "HOST_UID", "-e", "HOST_GID"]
        for key in keys:
            argv += ["-e", key]
        return argv + [self.image, "bash", "/work/run.sh"]

    def __repr__(self) -> str:
        engine = self.engine
        how = {"docker": f"docker 新开一个容器（镜像 {self.image}），只挂工作目录、只交 /dev/kfd 和 /dev/dri",
               "here": "这台机器本身是容器，直接在这里运行 run.sh",
               None: "没有可用的容器：先运行 geak.sandbox() 看原因"}[engine]
        lines = [
            f"GEAK {GEAK_REF} · kernel_workflow · 官方示例 {TASK} · 预算 {self.budget} 个方向 · 最长 {self.hours:g} 小时",
            f"工作目录：{self.dir}",
            f"启动方式：{how}",
            "容器里依次做（run.sh）：检查 GPU → 取 GEAK 的源码 → 在 venv 里装它的 Python 依赖 → 装 Claude Code "
            f"{CLAUDE_VERSION} → IS_SANDBOX=1 claude -p \"use …/kernel_workflow to optimize …/examples/tasks/{TASK}, "
            f"budget {self.budget}, gpu_ids 0\" --dangerously-skip-permissions",
            "Key 只经过环境变量交给容器，不写进文件和命令行。",
        ]
        if engine == "docker":
            lines.append("也可以在终端里自己跑（先 export ANTHROPIC_API_KEY=…）：")
            lines.append("  HOST_UID=$(id -u) HOST_GID=$(id -g) " + shlex.join(self.command()))
        lines.append(f"现在：{_STATE_TEXT[self.state]}")
        return "\n".join(lines)

    # ---- 启动、进度、停

    @property
    def state(self) -> str:
        """not_started（还没启动）、running（在跑）、finished（跑完了）、failed（出错或超时）、stopped（手动停下，或者进程中断了）。"""
        if (self.logs / "stopped").exists():
            return "stopped"
        code = self.exit_code
        if code is not None:
            return "finished" if code == 0 else "failed"
        if not (self.logs / "launch.json").exists():
            return "not_started"
        return "running" if self._alive() else "stopped"

    @property
    def exit_code(self) -> int | None:
        try:
            return int((self.logs / "exit_code").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _launch(self) -> dict:
        try:
            return json.loads((self.logs / "launch.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _alive(self) -> bool:
        pid = self._launch().get("pid")
        if not isinstance(pid, int) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        except (OSError, ProcessLookupError):
            return False
        return b"run.sh" in cmdline

    def start(self, api_key: str | None = None, *, base_url: str | None = None) -> bool:
        """在容器里启动 GEAK，马上返回；进度看 run.status()。已经启动过就只打印现在的状态。

        Key：api_key 参数、环境变量（没写 base_url 时是 ANTHROPIC_API_KEY，写了是 ANTHROPIC_AUTH_TOKEN），都没有就 getpass
        现场输入；直接回车就不启动。base_url 是 Anthropic 兼容的网关地址（同 GEAK README 的写法），要用 https。
        费用按你的账号或网关计，GEAK 一次运行会调用很多次大模型。"""
        if self.state != "not_started":
            print(f"这次运行已经启动过：{_STATE_TEXT[self.state]}。要再跑一次，换一个 name 新建 Run。")
            return False
        engine = self.engine
        if engine is None:
            print("没有可用的容器：GEAK 要以跳过权限的方式运行，不在宿主机上直接启动。运行 geak.sandbox() 看原因。")
            return False
        if engine == "here" and not _inside_container():
            print("engine=\"here\" 只给本来就在容器里的机器用；这台机器看起来不是容器，不启动。")
            return False
        if engine == "docker":
            version, why = _docker()
            if version is None:
                print(f"docker 用不了：{why}。不在宿主机上直接以跳过权限的方式运行 GEAK。")
                return False
        names = ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL") if base_url else ("ANTHROPIC_API_KEY",)
        if base_url is not None:
            base_url = _gateway(base_url)
        key = api_key if api_key is not None else os.environ.get(names[0])
        if key is None:
            import getpass

            key = getpass.getpass("Claude 的 API Key（只交给这次的容器，不保存、不显示；直接回车不启动）：")
        key = key.strip()
        if not key:
            print("没有 Key：这次不启动 GEAK。")
            return False
        if any(char.isspace() for char in key):
            raise ValueError("Key 里有空格或换行：只填 Key 本身")
        env = {name: value for name, value in os.environ.items() if name not in _KEY_VARS}
        env |= {"HOST_UID": str(os.getuid()), "HOST_GID": str(os.getgid()), names[0]: key}
        if base_url:
            env["ANTHROPIC_BASE_URL"] = base_url
        argv = self.command(names) if engine == "docker" else ["bash", str(self.dir / "run.sh")]
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.logs / "launch.log", "ab") as log:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       cwd=self.dir, start_new_session=True)
        launch = {"engine": engine, "pid": process.pid, "container": self.container if engine == "docker" else None,
                  "at": _stamp()}
        (self.logs / "launch.json").write_text(json.dumps(launch, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"已经在{'新开的容器' if engine == 'docker' else '这个容器'}里启动 GEAK（预算 {self.budget}，"
              f"最长 {self.hours:g} 小时）。进度：run.status()；要停：run.stop()。")
        if engine == "docker":
            print("第一次要先拉镜像（约 12.5 GB），再装 GEAK 的依赖和 Claude Code，开跑之前要等一阵。")
        return True

    def stop(self) -> None:
        """停下这次运行：docker 的容器 kill 掉，直接跑的整个进程组发 SIGTERM。已经停了就什么也不做。"""
        if self.state != "running":
            print(f"没有在跑：{_STATE_TEXT[self.state]}")
            return
        launch = self._launch()
        if launch.get("engine") == "docker":
            subprocess.run(["docker", "kill", launch["container"]], capture_output=True, timeout=60)
        else:
            try:
                os.killpg(launch["pid"], signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass
        (self.logs / "stopped").write_text(_stamp() + "\n", encoding="utf-8")
        _append(self.logs / "steps.log", f"{_stamp()} 手动停下（run.stop()）")
        print("已经停下。产出留在工作目录里，geak.load(run) 能读到停之前的部分。")

    def steps(self) -> list[tuple[str, str]]:
        """run.sh 记下的每一步：（UTC 时间，做了什么）。"""
        try:
            lines = (self.logs / "steps.log").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [tuple(line.split(" ", 1)) if " " in line else (line, "") for line in lines if line.strip()]

    def status(self) -> dict:
        """打印并交回现在的状态：做到哪一步、跑了多久、GEAK 跑到第几轮、最近完成的是哪个子 Agent。"""
        steps = self.steps()
        state = self.state
        info = {"state": state, "step": steps[-1][1] if steps else None, "exit_code": self.exit_code, "dir": str(self.dir)}
        print(f"状态：{_STATE_TEXT[state]}" + (f"（退出码 {info['exit_code']}）" if state == "failed" else ""))
        if steps:
            elapsed = _minutes(steps[0][0], steps[-1][0] if state != "running" else _stamp())
            span = "从开始到现在" if state == "running" else "从开始到最后一步"
            print(f"  最近一步：{steps[-1][1]}" + (f"；{span} {elapsed}" if elapsed else ""))
        progress = _progress(self.dir)
        if progress:
            info |= progress
            print(f"  GEAK：第 {progress['round']} 轮，派了 {progress['dispatched']} 个方向；子 Agent 启动 "
                  f"{progress['agents']} 个、交回 {progress['returned']} 个；最近交回的：{progress['last'] or '—'}")
        if state == "failed":
            print(f"  日志在 {self.logs}：steps.log 是每一步，claude.err、pip.log 等是各步的输出")
        if state == "finished":
            print("  跑完了：接着运行 geak.load(run)。")
        return info


_STATE_TEXT = {"not_started": "还没启动", "running": "在跑", "finished": "跑完了", "failed": "出错停下了",
               "stopped": "停了（手动停下，或者进程中断了），没有跑完"}


def _gateway(base_url) -> str:
    from urllib.parse import urlsplit

    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url 要写网关的地址")
    url = base_url.strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("base_url 要用 https")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("base_url 里不要写用户名、密码、? 和 #：Key 用 api_key 传")
    return url


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _minutes(first: str, last: str) -> str | None:
    try:
        start = datetime.strptime(first, "%Y-%m-%dT%H:%M:%SZ")
        end = datetime.strptime(last, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    minutes = max(0, round((end - start).total_seconds() / 60))
    return f"{minutes // 60} 小时 {minutes % 60} 分钟" if minutes >= 60 else f"{minutes} 分钟"


def _write_if_changed(path: Path, text: str) -> None:
    try:
        if path.read_text(encoding="utf-8") == text:
            return
    except OSError:
        pass
    path.write_text(text, encoding="utf-8")


def _append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# ---------------------------------------------------------------- 读一次运行

#: 子 Agent 的标签（kernel_lane.js 里 agentT 的 label）：哪一轮、哪个方向、哪个角色。
_PLAN = re.compile(r"tech_lead:(?:re)?plan r(\d+)(?:#\d+)?")
_ENGINEER = re.compile(r"(eng|deep) (.+):(algorithm|memory|compute|host_runtime|deep_explore)")
_VERIFY = re.compile(r"verify (.+?)( \(recovered\))?")
_ROUNDED = re.compile(r"(integrate|commit|tech_lead:memory) r(\d+)( retry)?")
#: TechLead 写在台账里的结论（tech_lead.md 的 update_memory）。
_LEDGER_VERDICTS = {"confirmed": "确认", "partial": "部分", "dead_end": "死路", "dead-end": "死路"}
#: 停下的理由：同 kernel_lane.js 返回的 stopped_by，多一个 filtered（这一轮的方向都提到峰值、屋顶，被代码滤掉）。
_STOPS = {"budget": "预算用完", "no_improve": "连续 2 轮没进展", "tech_lead_stop": "TechLead 说停",
          "filtered": "TechLead 派的方向都提到峰值或屋顶，被代码滤掉（这张卡的峰值未知）",
          "other": "别的原因（看评测目录里的 tech_lead_report.md）"}


def _payload(result, keys: tuple[str, ...]):
    """子 Agent 交回工作流的结果：对象，或者 JSON 文本。找一个含 keys 里任一个键的对象，找不到是 None。"""
    if isinstance(result, str):
        text = result.strip()
        try:
            result = json.loads(text)
        except ValueError:
            start, end = text.find("{"), text.rfind("}")
            try:
                result = json.loads(text[start:end + 1]) if 0 <= start < end else None
            except ValueError:
                result = None
    if isinstance(result, Mapping):
        if any(key in result for key in keys):
            return dict(result)
        for value in result.values():
            found = _payload(value, keys) if isinstance(value, (Mapping, str)) else None
            if found is not None:
                return found
    return None


def _speedup(payload: Mapping | None, *names: str) -> float | None:
    for name in names:
        value = _number(payload.get(name)) if payload else None
        if value is not None:
            return value
    return None


def _says(value, word: str) -> bool:
    """同 kernel_lane.js 的 says：不分大小写，包含这个词就算。"""
    return isinstance(value, str) and word in value.lower()


def _new_round(number: int) -> dict:
    return {"number": number, "plan": None, "tried": [], "integrate": None, "committed": None, "memory": None}


class GeakRun:
    """读出来的一次 GEAK 运行。rounds 是每一轮：plan（TechLead 的计划）、tried（计划里的每个方向：派没派、工程师自报、
    verify 重测、按规则推的结论）、integrate、committed（换没换，这一轮没跑完是 None）、memory（黑板和台账）；validation 是
    Director 的最终验证，report 是 TechLead 的最终报告，setup 是 Director 建工作区时读到的卡，baseline 是起点的计时。
    ready：Director 验证过、final_patch.diff 也在，可以复测。"""

    def __init__(self, work: Path | None, eval_dir: Path | None, trace: dict | None, run: Run | None = None):
        self.work, self.eval_dir, self.trace, self.run = work, eval_dir, trace, run
        self.setup = self.baseline = self.validation = self.report = None
        self.rounds: list[dict] = []
        self.agents: list[dict] = list((trace or {}).get("agents") or [])
        self._parse()

    # ---- 解析

    def _parse(self) -> None:
        current = None
        for agent in self.agents:
            label = str(agent.get("label") or "")
            result = agent.get("result") if agent.get("status") == "completed" else None
            if label == "director:setup":
                self.setup = _payload(result, ("device_gfx", "eval_dir"))
            elif label == "benchmark_engineer":
                self.baseline = _payload(result, ("baseline_geomean_ms", "baseline_per_case"))
            elif label == "tech_lead:report":
                self.report = _payload(result, ("final_speedup_geomean",))
            elif label == "director:validate":
                self.validation = _payload(result, ("director_verified_speedup_geomean", "validation_status"))
            elif match := _PLAN.fullmatch(label):
                if current is None or current["number"] != int(match[1]):
                    current = _new_round(int(match[1]))
                    self.rounds.append(current)
                plan = _payload(result, ("directions", "stop"))
                if plan is not None:  # 说停被驳回、重新计划时，后一次为准
                    current["plan"] = plan
            elif current is not None and (match := _ENGINEER.fullmatch(label)):
                row = self._row(current, match[2])
                row |= {"specialty": match[3], "dispatched": True, "engineer": _payload(result, ("speedup_geomean", "status"))}
            elif current is not None and (match := _VERIFY.fullmatch(label)):
                # 工程师没交回结果时，verify 照样会验它留在磁盘上的补丁（kernel_lane.js 第 3110 行）
                row = self._row(current, match[1])
                row |= {"dispatched": True, "verify": _payload(result, ("verified_geomean", "status"))}
            elif match := _ROUNDED.fullmatch(label):
                round_ = next((item for item in self.rounds if item["number"] == int(match[2])), None)
                if round_ is None:
                    continue
                if match[1] == "integrate":
                    round_["integrate"] = _payload(result, ("conclusion", "attempted", "best"))
                elif match[1] == "commit":
                    commit = _payload(result, ("committed",))
                    if commit is not None and round_["committed"] is not True:
                        round_["committed"] = commit.get("committed") is True
                else:
                    round_["memory"] = _payload(result, ("insights", "ledger"))
        if self.validation is None and self.eval_dir is not None:
            self.validation = _read_json(self.eval_dir / "director_validation.json")
        for index, round_ in enumerate(self.rounds):
            self._add_planned(round_)
            finished = (round_["memory"] is not None or index + 1 < len(self.rounds) or self.validation is not None)
            if round_["committed"] is None and finished:
                round_["committed"] = False  # 没有 commit 这个子 Agent：这一轮 GEAK 没换
        if self.trace is None and self.eval_dir is not None:
            self._from_disk()
        self._settle_rounds()

    def _row(self, round_: dict, key: str) -> dict:
        """这一轮里 id 是 key 的方向；计划里没有就新建一行（标题、专长、预期从计划里找）。"""
        row = next((row for row in reversed(round_["tried"]) if row["id"] == key), None)
        if row is None:
            planned = next((item for index, item in enumerate((round_["plan"] or {}).get("directions") or [])
                            if isinstance(item, Mapping) and _direction_id(item, round_["number"], index) == key), {})
            row = {"round": round_["number"], "id": key, "title": _short(planned.get("title") or "", 40),
                   "specialty": str(planned.get("specialty") or ""), "expected": _number(planned.get("expected_speedup")),
                   "dispatched": False, "engineer": None, "verify": None}
            round_["tried"].append(row)
        return row

    def _add_planned(self, round_: dict) -> None:
        """计划里有、却没派出去的方向也记一行：超出剩余预算被截掉，或者提到峰值、屋顶被代码滤掉（kernel_lane.js 第 2961、2987 行）。"""
        plan = round_["plan"] or {}
        if plan.get("stop"):
            return
        for index, item in enumerate(plan.get("directions") or []):
            if isinstance(item, Mapping):
                self._row(round_, _direction_id(item, round_["number"], index))

    def _from_disk(self) -> None:
        """没有运行轨迹（geak_trace_*.json）时，从评测目录里的 worker_result.json 读工程师自报的数；读不到 verify 的重测。"""
        for folder in sorted(self.eval_dir.glob("round_*"), key=lambda path: _index(path.name)):
            round_ = _new_round(_index(folder.name))
            for engineer in sorted(folder.glob("engineer_*"), key=lambda path: _index(path.name)):
                claim = _read_json(engineer / "worker_result.json")
                if claim is not None:
                    round_["tried"].append({"round": round_["number"], "id": str(claim.get("engineer_id") or engineer.name),
                                            "title": _short(claim.get("task") or claim.get("strategy") or "", 40),
                                            "specialty": str(claim.get("specialty") or ""), "expected": None,
                                            "dispatched": True, "engineer": claim, "verify": None})
            self.rounds.append(round_)

    def _settle_rounds(self) -> None:
        """照 kernel_lane.js 的规则给每一轮推一遍（settle）：哪些算数、赢家、按规则该不该换；再给每个方向写结论。
        累计最优按 GEAK 实际换上的往下传。"""
        best = 1.0
        for round_ in self.rounds:
            winner, improve = settle(_results(round_), best)
            round_ |= {"best_before": best, "winner": winner["id"] if winner else None,
                       "winner_speedup": winner["verified"] if winner else None, "rule_commit": improve}
            if round_["committed"] and winner is not None:
                best = winner["verified"]
            for row in round_["tried"]:
                row["verdict"] = _verdict(row, round_) if self.trace is not None else "—：没有运行轨迹，读不到 verify"

    # ---- 汇总

    @property
    def ready(self) -> bool:
        return (self.validation is not None and self.eval_dir is not None
                and (self.eval_dir / "final_patch.diff").exists())

    @property
    def geak_speedup(self) -> float | None:
        """Director 验证的几何平均加速比（GEAK 交出的结论）。"""
        return _speedup(self.validation, "director_verified_speedup_geomean")

    @property
    def budget(self) -> int | None:
        """这次给的预算：Run 的设置，或者工作目录里 run.json 记的。"""
        if self.run is not None:
            return self.run.budget
        saved = _read_json(self.work / "run.json") if self.work is not None else None
        budget = (saved or {}).get("budget")
        return budget if isinstance(budget, int) and not isinstance(budget, bool) else None

    @property
    def dispatched(self) -> int:
        """派出去的方向花掉的预算：一个算 1，deep_explore 算 2（kernel_lane.js 第 2999 行）。"""
        return sum(2 if row["specialty"] == "deep_explore" else 1 for round_ in self.rounds for row in round_["tried"]
                   if row["dispatched"])

    @property
    def stopped_by(self) -> str | None:
        """停下的理由（_STOPS 的键），同 kernel_lane.js 返回的 stopped_by 的推法；Director 还没验证（没跑完）是 None。"""
        if self.validation is None:
            return None
        last = self.rounds[-1] if self.rounds else None
        if last is not None and not any(row["dispatched"] for row in last["tried"]):
            plan = last["plan"] or {}
            return "filtered" if plan.get("directions") and not plan.get("stop") else "tech_lead_stop"
        if self.budget is not None and self.dispatched >= self.budget:
            return "budget"
        worked = [round_ for round_ in self.rounds if any(row["dispatched"] for row in round_["tried"])]
        if len(worked) >= 2 and not any(round_["committed"] for round_ in worked[-2:]):
            return "no_improve"
        return "other"

    def totals(self) -> dict:
        """子 Agent 一共调用大模型几次、多少 token、按 GEAK 的价目表估多少美元（运行轨迹里每个子 Agent 的 totals 相加）。"""
        keys = ("calls", "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens",
                "cost_usd")
        total = dict.fromkeys(keys, 0.0)
        for agent in self.agents:
            for key in keys:
                total[key] += _number((agent.get("totals") or {}).get(key)) or 0.0
        total["agents"] = len(self.agents)
        total["elapsed_ms"] = _number(((self.trace or {}).get("run") or {}).get("elapsed_ms_est"))
        return total

    def table(self):
        """计划里的每个方向一行（pandas）：TechLead 的预期、工程师自报、verify 重测、按规则推的结论，
        和 TechLead 自己写进台账的结论（confirmed、partial、dead_end）。"""
        import pandas as pd

        written = {}
        for round_ in self.rounds:
            for item in (round_["memory"] or {}).get("ledger") or []:
                if isinstance(item, Mapping) and item.get("direction") is not None:
                    verdict = str(item.get("verdict") or "")
                    written[(round_["number"], str(item["direction"]))] = _LEDGER_VERDICTS.get(verdict.lower(),
                                                                                             _short(verdict, 12) or "—")
        rows = []
        for round_ in self.rounds:
            for row in round_["tried"]:
                rows.append({"轮": round_["number"], "方向": row["id"] + (f"「{row['title']}」" if row["title"] else ""),
                             "专长": row["specialty"] or "—", "TechLead 预期": _x(row["expected"]),
                             "工程师自报": _x(_speedup(row["engineer"], "speedup_weighted", "speedup_geomean")),
                             "verify 重测": _verify_text(row["verify"]), "结论（按规则推）": row["verdict"],
                             "TechLead 写进台账的": written.get((round_["number"], row["id"]), "—")})
            merged = round_["integrate"]
            if merged and merged.get("attempted"):
                best = merged.get("best") if isinstance(merged.get("best"), Mapping) else {}
                rows.append({"轮": round_["number"], "方向": "integrated（Integrator 合并）", "专长": "integrate",
                             "TechLead 预期": "—", "工程师自报": "—", "verify 重测": _x(_speedup(best, "weighted", "geomean")),
                             "结论（按规则推）": _merged_verdict(round_), "TechLead 写进台账的": "—"})
        return pd.DataFrame(rows, columns=["轮", "方向", "专长", "TechLead 预期", "工程师自报", "verify 重测",
                                           "结论（按规则推）", "TechLead 写进台账的"])

    def notes(self) -> None:
        """打印最后一轮的洞察黑板（TechLead 每轮重写）和它给下一轮的建议。"""
        memory = next((round_["memory"] for round_ in reversed(self.rounds) if round_["memory"]), None)
        if memory is None:
            print("还没有读到 TechLead 写的记忆（tech_lead:memory）。" + (self._empty() if not self.rounds else ""))
            return
        insights = [item for item in memory.get("insights") or [] if isinstance(item, str)]
        print(f"洞察黑板（{len(insights)} 条，TechLead 写的；GEAK 不要求每条指向台账里的行）：")
        for number, text in enumerate(insights, 1):
            print(f"{number}. {_short(text, 160)}")
        if memory.get("suggest_next"):
            print(f"给下一轮的建议：{_short(memory['suggest_next'], 160)}")

    def replay(self, fn: Callable) -> int:
        """拿这次运行核对读者写的一轮收尾 fn(results, best)：每一轮交给它 verify 的结果和这一轮之前的累计最优，
        和 GEAK 这一轮实际做的比（换没换、换上的是谁）。交回对上的轮数。"""
        if not callable(fn):
            raise TypeError("要交一个函数：settle(results, best) 交回 (赢家, 换不换)")
        checked = matched = 0
        for round_ in self.rounds:
            if round_["committed"] is None or not any(row["verify"] is not None for row in round_["tried"]):
                continue
            checked += 1
            actual = (round_["winner"] if round_["committed"] else None, round_["committed"])
            try:
                winner, commit = fn(_results(round_), round_["best_before"])
                got = (winner.get("id") if isinstance(winner, Mapping) else winner, commit)
            except Exception as error:  # 读者的函数出错只算这一轮没对上
                got = (None, f"出错：{type(error).__name__}: {error}")
            same = got[1] is actual[1] and (not actual[1] or got[0] == actual[0])
            matched += same
            print(f"{'✓' if same else '✗'} 第 {round_['number']} 轮（之前累计 {_x(round_['best_before'])}）："
                  f"GEAK {_decision_text(actual)}；你的收尾 {_decision_text(got)}")
        if not checked:
            print("没有可核对的轮：" + (self._empty() if not self.rounds else "还没有跑完一轮、拿到 verify 的结果。"))
        else:
            print(f"对上 {matched}/{checked} 轮。")
        return matched

    def _empty(self) -> str:
        if self.run is not None and self.run.state != "finished":
            return f"这次运行{_STATE_TEXT[self.run.state]}，还没有可读的结果。"
        return "没有读到 GEAK 的运行轨迹和评测目录。"

    def __repr__(self) -> str:
        if not self.rounds and self.validation is None:
            return self._empty()
        lines = [f"GEAK {GEAK_REF} · kernel_workflow · {TASK}" + (f" · 评测目录 {self.eval_dir}" if self.eval_dir else "")]
        if self.setup:
            lines.append(f"卡：{self.setup.get('device_name') or '?'}（{self.setup.get('device_gfx') or '?'}，"
                         f"device_target {self.setup.get('device_target') or '?'}）")
        if self.baseline:
            cases = self.baseline.get("num_test_cases") or len(self.baseline.get("baseline_per_case") or []) or "?"
            lines.append(f"起点：{_number(self.baseline.get('baseline_geomean_ms')) or '?'} ms（{cases} 个用例的几何平均）")
        for round_ in self.rounds:
            plan = round_["plan"] or {}
            sent = [row for row in round_["tried"] if row["dispatched"]]
            if not sent:
                reason = (f"TechLead 说停（{_short(plan.get('reasoning'), 60)}）" if plan.get("stop") or not plan.get("directions")
                          else _STOPS["filtered"])
                lines.append(f"第 {round_['number']} 轮：{reason}")
                continue
            tried = "、".join(f"{row['id']}（{row['verdict']}）" for row in round_["tried"])
            done = ("在跑" if round_["committed"] is None else
                    f"换上 {round_['winner']}（{_x(round_['winner_speedup'])}）" if round_["committed"] else "没换")
            lines.append(f"第 {round_['number']} 轮：{tried}；{done}")
        if self.validation:
            reported = (_speedup(self.report, "final_speedup_geomean")
                        or _speedup(self.validation, "tech_lead_reported_speedup_geomean"))
            lines.append(f"Director：{_x(self.geak_speedup)}（{self.validation.get('validation_status') or '?'}，"
                         f"correctness {self.validation.get('correctness') or '?'}）；TechLead 报 {_x(reported)}；"
                         f"停下：{_STOPS[self.stopped_by]}")
        totals = self.totals()
        if totals["agents"]:
            lines.append(f"子 Agent {totals['agents']} 个，调用大模型 {totals['calls']:.0f} 次，输出 {totals['output_tokens']:,.0f} "
                         f"token；按 GEAK 的价目表估 ${totals['cost_usd']:.2f}")
        return "\n".join(lines)


def _direction_id(item: Mapping, number: int, index: int) -> str:
    """计划里一个方向的 id：TechLead 没写时，代码按 r<轮>_d<序号> 补（kernel_lane.js 第 2990 行）。"""
    return str(item.get("id") or f"r{number}_d{index}")


def _index(name: str) -> int:
    digits = re.findall(r"\d+", name)
    return int(digits[-1]) if digits else 0


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _results(round_: dict) -> list[dict]:
    """一轮交给收尾的候选：每个派出去的方向一条（工程师自报 claimed、verify 的 status、correctness、重测 verified；没送
    验证的 status 是 not_verified、重测记 0）；Integrator 合并后比单个最好的还快时（kernel_lane.js 第 3220–3221 行）
    再加一条 integrated。"""
    results = []
    for row in round_["tried"]:
        if not row["dispatched"]:
            continue
        verify = row["verify"] or {}
        results.append({"id": row["id"], "claimed": _speedup(row["engineer"], "speedup_weighted", "speedup_geomean") or 0.0,
                        "status": str(verify.get("status") or "not_verified"), "correctness": str(verify.get("correctness") or ""),
                        "verified": _speedup(verify, "verified_weighted", "verified_geomean") or 0.0})
    merged = round_["integrate"] or {}
    counted = [item["verified"] for item in results if _counts(item)]
    speedup = _speedup(merged.get("best") if isinstance(merged.get("best"), Mapping) else None, "weighted", "geomean")
    if len(counted) >= 2 and merged.get("conclusion") == "improved" and speedup is not None and speedup > max(counted):
        results.append({"id": "integrated", "claimed": speedup, "status": "verified", "correctness": "pass",
                        "verified": speedup})
    return results


def _counts(result: Mapping) -> bool:
    return (_says(result.get("status"), "verified") and _says(result.get("correctness"), "pass")
            and (_number(result.get("verified")) or 0.0) > CANDIDATE_FLOOR)


def _winner_text(round_: dict) -> str:
    if round_["committed"]:
        return "换上了"
    if round_["committed"] is None:
        return "最快，这一轮还没跑完"
    return f"最快，没比累计最优快 {MIN_IMPROVE:.0%}" if not round_["rule_commit"] else "最快，GEAK 没换上"


def _verdict(row: dict, round_: dict) -> str:
    verify, engineer = row["verify"], row["engineer"]
    if not row["dispatched"]:
        return "没派：超出剩余预算，或者提到峰值被滤掉"
    if verify is None:
        claimed = _speedup(engineer, "speedup_weighted", "speedup_geomean")
        if engineer is not None and engineer.get("measurement_valid") is True and claimed is not None and claimed <= CANDIDATE_FLOOR:
            return "自报不比起点快，没送验证"
        return "没有 verify 的结果" + ("，这一轮还没跑完" if round_["committed"] is None else "")
    status, correctness = str(verify.get("status") or ""), str(verify.get("correctness") or "")
    if _says(status, "apply_failed"):
        return "补丁打不上"
    if _says(status, "invalid_measurement"):
        return "量得不可信"
    if _says(status, "correctness_failed") or _says(correctness, "fail"):
        return "算错了"
    verified = _speedup(verify, "verified_weighted", "verified_geomean")
    if not _counts({"status": status, "correctness": correctness, "verified": verified}):
        return "不比起点快" if verified is not None else "没测成"
    return _winner_text(round_) if round_["winner"] == row["id"] else "通过了，不是最快"


def _merged_verdict(round_: dict) -> str:
    if round_["winner"] == "integrated":
        return _winner_text(round_)
    return "没比单个最好的快" if (round_["integrate"] or {}).get("conclusion") != "improved" else "没进候选"


def _verify_text(verify: Mapping | None) -> str:
    if verify is None:
        return "—"
    status = str(verify.get("status") or "?")
    correctness = str(verify.get("correctness") or "")
    return (f"{_x(_speedup(verify, 'verified_weighted', 'verified_geomean'))}（{status}"
            + (f"，{correctness}" if correctness else "") + "）")


def _decision_text(decision: tuple) -> str:
    winner, commit = decision
    if isinstance(commit, str):
        return commit
    if commit is True:
        return f"换上 {winner}"
    if commit is False:
        return "不换" + (f"（最快的是 {winner}）" if winner else "")
    return f"换不换交回了 {commit!r}，要是 True 或 False"


def _progress(work: Path) -> dict | None:
    """在跑的时候看进度：最新的运行轨迹里到了第几轮、派了几个方向、启动和交回了几个子 Agent、最近交回的是谁。"""
    trace = _latest_trace(work / "GEAK" / "exp")
    if trace is None:
        return None
    labels = [str(agent.get("label") or "") for agent in trace.get("agents") or []]
    rounds = [int(match[1]) for label in labels if (match := _PLAN.fullmatch(label))]
    dispatched = sum(2 if match[3] == "deep_explore" else 1 for label in labels if (match := _ENGINEER.fullmatch(label)))
    returned = [agent for agent in trace.get("agents") or [] if agent.get("status") == "completed"]
    return {"round": max(rounds, default=0), "dispatched": dispatched, "agents": len(labels), "returned": len(returned),
            "last": str(returned[-1].get("label")) if returned else None}


def _latest_trace(exp: Path, team: str | None = None) -> dict | None:
    """exp 目录里最新的运行轨迹 geak_trace_<runId>.json（GEAK 的 interface/geak_trace_collector.py 写的）。team 写了就挑
    Director 建的评测目录在 team_<…> 下的那一份；一份都对不上时退回最新的一份。"""
    found = []
    for path in exp.glob("geak_trace_*.json"):
        data = _read_json(path)
        if data is None or not isinstance(data.get("agents"), list):
            continue
        setup = next((agent for agent in data["agents"] if agent.get("label") == "director:setup"), None)
        eval_dir = (_payload((setup or {}).get("result"), ("eval_dir",)) or {}).get("eval_dir")
        mine = team is not None and isinstance(eval_dir, str) and f"/{team}/" in eval_dir + "/"
        found.append((mine, path.stat().st_mtime, path.name, data))
    return max(found, key=lambda item: item[:3])[3] if found else None


def load(source: Run | str | Path) -> GeakRun:
    """读一次 GEAK 运行。source 是 Run，或者它的工作目录、某次运行的评测目录（GEAK/exp/team_<…>/<kernel>/）。

    每轮的计划、工程师自报、verify 重测、合并、提交和记忆从运行轨迹 GEAK/exp/geak_trace_<runId>.json 读（GEAK 的
    geak_trace_collector.py 一边跑一边写，记着每个子 Agent 交回工作流的结果）；Director 的最终验证也在评测目录的
    director_validation.json 里。没有轨迹时只读得到评测目录里工程师自报的数。没跑完时读到哪儿算哪儿。"""
    run = source if isinstance(source, Run) else None
    work, eval_dir = _locate(run.dir if run is not None else Path(source), run is not None)
    exp = work / "GEAK" / "exp" if work is not None else (eval_dir.parents[1] if eval_dir is not None else None)
    trace = _latest_trace(exp, eval_dir.parent.name if eval_dir is not None else None) if exp is not None else None
    result = GeakRun(work, eval_dir, trace, run)
    print(result)
    return result


def _locate(path: Path, is_work: bool = False) -> tuple[Path | None, Path | None]:
    """交回（工作目录，评测目录）。评测目录是工作目录下的 GEAK/exp/team_<kernel>_<时间>/<kernel>/，挑名字最新的一个。"""
    path = path.expanduser().resolve()
    if not is_work and ((path / "director_validation.json").exists() or any(path.glob("round_*"))):
        work = path.parents[3] if len(path.parents) > 3 and (path.parents[3] / "GEAK" / "exp").is_dir() else None
        return work, path
    teams = sorted((path / "GEAK" / "exp").glob(f"team_{TASK}_*"))
    eval_dir = next((team / TASK for team in reversed(teams) if (team / TASK).is_dir()), None)
    return path, eval_dir


# ---------------------------------------------------------------- 挑战：GEAK 一轮的收尾

def settle(results: list[dict], best: float, min_improve: float = MIN_IMPROVE):
    """GEAK 一轮的收尾，照 kernel_lane.js 第 3157–3234 行，也是挑战里那个函数的参考答案。

    results 是这一轮的候选，每条 {"id", "claimed"（工程师自报）, "status"（verify 的结论）, "correctness", "verified"（verify
    和真起点比的几何平均）}；best 是这一轮之前的累计最优（起点是 1.0）。只算 verify 重测过、算对了、比起点快的；挑重测最快的
    当赢家；赢家比累计最优快 min_improve 以上才换上。交回（赢家那一条或 None，换不换）。"""
    counted = [result for result in results if _counts(result)]
    winner = max(counted, key=lambda result: result["verified"], default=None)
    commit = winner is not None and winner["verified"] > best * (1 + min_improve)
    return winner, commit


def _r(key: str, claimed: float, verified: float, status: str = "verified", correctness: str = "pass") -> dict:
    return {"id": key, "claimed": claimed, "status": status, "correctness": correctness, "verified": verified}


#: check_settle 的八个样例：（名字，累计最优，这一轮的候选，期望的（赢家，换不换））。数都是编的，只看规则。
_SETTLE_SAMPLES = (
    ("d0 自报 3.0×、verify 重测只有 1.2×；d1 自报 1.5×、重测 1.4×：按重测挑 d1", 1.0,
     [_r("d0", 3.0, 1.2), _r("d1", 1.5, 1.4)], ("d1", True)),
    ("d0 重测 2.0× 最快，可是校验没过（correctness fail）：不算数，换上 d1", 1.0,
     [_r("d0", 2.1, 2.0, "correctness_failed", "fail"), _r("d1", 1.3, 1.25)], ("d1", True)),
    ("两个都不比起点快（重测 0.95×、1.0×）：没有赢家，不换", 1.0,
     [_r("d0", 1.1, 0.95, "regression"), _r("d1", 1.05, 1.0)], (None, False)),
    ("补丁打不上、量得不可信的两个重测记 0：只剩 d2", 1.0,
     [_r("d0", 2.5, 0.0, "apply_failed", ""), _r("d1", 1.8, 0.0, "invalid_measurement", "not_checked"),
      _r("d2", 1.2, 1.15)], ("d2", True)),
    ("累计已经 1.6×，这一轮最好的重测 1.55×：比起点快，可是不比累计最优快，不换", 1.6,
     [_r("d0", 1.7, 1.55)], ("d0", False)),
    ("累计 1.6×，重测 1.62×：只快了 1.25%，不到 2%，不换", 1.6,
     [_r("d0", 1.65, 1.62)], ("d0", False)),
    ("累计 1.6×，d0 重测 1.70×（快了 6%）、d1 重测 1.58×：换上 d0", 1.6,
     [_r("d0", 1.8, 1.70), _r("d1", 1.6, 1.58)], ("d0", True)),
    ("Integrator 合并出的 1.9× 比单个最好的 1.45× 还快：换上 integrated", 1.0,
     [_r("d0", 1.5, 1.45), _r("d1", 1.4, 1.3), _r("integrated", 1.9, 1.9)], ("integrated", True)),
)


def check_settle(fn: Callable):
    """核对读者写的一轮收尾 fn(results, best)：八个样例（候选和累计最优都是编的，不调用大模型、不用 GPU），和参考答案比
    赢家和换不换。fn 出错只算这个样例没通过。交回 hg.check 那样的校验结果（CheckReport），交成绩时用。"""
    from .lab import CheckCase, CheckReport

    if not callable(fn):
        raise TypeError("要交一个函数：settle(results, best) 交回 (赢家, 换不换)")
    cases = []
    for label, best, results, want in _SETTLE_SAMPLES:
        problem = None
        try:
            winner, commit = fn([dict(result) for result in results], best)
        except Exception as error:  # 读者的函数出错只算这个样例没通过
            problem = f"出错：{type(error).__name__}: {error}"
        else:
            got = winner.get("id") if isinstance(winner, Mapping) else winner
            if not isinstance(commit, bool):
                problem = f"换不换要交 True 或 False，你交了 {commit!r}"
            elif got != want[0]:
                problem = f"赢家应该是 {want[0] or 'None（没有算数的）'}，你挑了 {got or 'None'}"
            elif commit != want[1]:
                problem = f"应该{'换上' if want[1] else '不换'}，你的收尾{'换上了' if commit else '没换'}"
        cases.append(CheckCase(label, problem is None, None, problem))
    report = CheckReport(tuple(cases))
    print(f"核对一轮收尾：{report.total} 个样例（候选和累计最优是编的，不调用大模型、不用 GPU）")
    for case in report.cases:
        print(f"  ✓ {case.shape}" if case.passed else f"  ✗ {case.shape}：{case.reason}")
    print(f"通过 {report.passed}/{report.total}")
    return report


# ---------------------------------------------------------------- 和 3-11 的团队并排比

def compare(result: GeakRun | None = None, team=None):
    """GEAK 的 kernel_workflow 和 3-11 的团队并排比（pandas 表格）。「你的团队」一列是 multiagent.Team 的设计和默认值，
    写了 team（跑过的 multiagent.Team）就补上它这一次的数；「这次 GEAK 运行」一列来自 geak.load 读到的结果。"""
    import pandas as pd

    from . import multiagent

    defaults = {name: param.default for name, param in inspect.signature(multiagent.Team).parameters.items()}
    budget, width, patience, pairs = (defaults[name] for name in ("budget", "width", "patience", "pairs"))
    mine = _team_facts(team) if team is not None else {}
    facts = _run_facts(result) if isinstance(result, GeakRun) and (result.rounds or result.validation) else {}
    rows = [
        ("谁管流程", "Python 写的编排器（multiagent.Team），一个进程",
         "JavaScript 写的 Workflow（kernel_lane.js），每个角色是一个 Claude Code 子 Agent", facts.get("agents")),
        ("大模型做什么", "技术负责人定方向、写记忆，工程师写源码；每次请求一段新对话，没有工具",
         "TechLead 定方向、写记忆和报告；工程师、verify、Integrator、Director 带着工具读文件、编译、跑测量",
         facts.get("calls")),
        ("预算", f"{budget} 个方向（每派一个算 1）", "默认 6 个方向（deep_explore 算 2）", facts.get("budget")),
        ("每轮几个方向", f"最多 {width} 个", "约 2–3 个，截到剩余预算", facts.get("rounds")),
        ("谁量、和谁比", f"代码：和这一轮开始时的当前版本在一个进程里配对测 {pairs} 对",
         "工程师自报；verify_engineer 在干净工作区重放补丁，按全部计时用例和真起点比几何平均", facts.get("claims")),
        ("换上的门槛", "收下的里配对改进最大的；收下要超出噪声带",
         f"重测最快的，比累计最优快 {MIN_IMPROVE:.0%} 以上", facts.get("commits")),
        ("合并", "没有：一轮只换一个", "两个以上算数时 Integrator 合并，比单个最好的还快才算", facts.get("merged")),
        ("停", f"技术负责人说停、预算用完、连续 {patience} 轮没换上", "TechLead 说停、预算用完、连续 2 轮没进展",
         facts.get("stopped")),
        ("记忆", "台账的结论由编排器按数写；黑板每条要指向台账", "黑板和台账都由 TechLead 写，结论也是", facts.get("memory")),
        ("最后一关", "复测：新进程里最终版本和起点配对测",
         f"Director 重放 final_patch 和真起点比；比 TechLead 报的低 {DIRECTOR_TOLERANCE:.0%} 以上标 flagged", facts.get("final")),
    ]
    keys = ("agents", "calls", "budget", "rounds", "claims", "commits", "merged", "stopped", "memory", "final")
    table = pd.DataFrame([{"环节": name, "你的团队（3-11）": team_text + (f"（这次：{mine[key]}）" if mine.get(key) else ""),
                           f"GEAK（{GEAK_REF}）": geak_text, "这次 GEAK 运行": run or "—"}
                          for (name, team_text, geak_text, run), key in zip(rows, keys)])
    if not facts:
        print("还没有读到 GEAK 的运行：「这次 GEAK 运行」一列先空着，跑完再 geak.compare(geak.load(run))。")
    return table


def _run_facts(result: GeakRun) -> dict:
    totals = result.totals()
    tried = [row for round_ in result.rounds for row in round_["tried"]]
    claims = []
    for row in tried:
        claimed = _speedup(row["engineer"], "speedup_weighted", "speedup_geomean")
        verified = _speedup(row["verify"], "verified_weighted", "verified_geomean")
        if claimed is not None or verified is not None:
            claims.append(f"{row['id']} 自报 {_x(claimed)} → 重测 {_x(verified)}")
    commits = [f"第 {round_['number']} 轮 {round_['winner']}（{_x(round_['winner_speedup'])}）"
               for round_ in result.rounds if round_["committed"]]
    merged = [round_["number"] for round_ in result.rounds if (round_["integrate"] or {}).get("attempted")]
    memory = next((round_["memory"] for round_ in reversed(result.rounds) if round_["memory"]), None)
    ledger = sum(len((round_["memory"] or {}).get("ledger") or []) for round_ in result.rounds)
    budget = result.budget
    validation = result.validation or {}
    report = _speedup(result.report, "final_speedup_geomean") or _speedup(validation, "tech_lead_reported_speedup_geomean")
    return {
        "agents": f"子 Agent {totals['agents']} 个" if totals["agents"] else None,
        "calls": (f"调用大模型 {totals['calls']:.0f} 次，输入 {totals['input_tokens'] + totals['cache_read_input_tokens']:,.0f} "
                  f"token、输出 {totals['output_tokens']:,.0f} token；按 GEAK 的价目表估 ${totals['cost_usd']:.2f}")
        if totals["agents"] else None,
        "budget": f"派了 {result.dispatched} 个方向" + (f"（预算 {budget}）" if budget else ""),
        "rounds": "；".join(_round_text(round_) for round_ in result.rounds),
        "claims": "；".join(claims) or None,
        "commits": f"换上 {len(commits)} 次" + (f"：{'；'.join(commits)}" if commits else ""),
        "merged": f"合并 {len(merged)} 次" if merged else "没有合并",
        "stopped": _STOPS[result.stopped_by] if result.stopped_by else "还没停",
        "memory": f"黑板 {len(memory.get('insights') or [])} 条，台账 {ledger} 行" if memory else None,
        "final": (f"Director {_x(result.geak_speedup)}（{validation.get('validation_status') or '?'}），TechLead 报 {_x(report)}"
                  if result.validation else None),
    }


def _round_text(round_: dict) -> str:
    sent = sum(row["dispatched"] for row in round_["tried"])
    planned = len(round_["tried"])
    if not planned:
        return f"第 {round_['number']} 轮说停"
    return f"第 {round_['number']} 轮派了 {sent} 个" + (f"（计划里 {planned} 个）" if planned != sent else "")


def _team_facts(team) -> dict:
    confirmed = sum(row.get("verdict") == "confirmed" for row in team.ledger)
    final = getattr(team, "_final", None)
    return {"calls": f"请求大模型 {len(team.requests)} 次", "budget": f"派了 {team.spent} 个方向",
            "rounds": f"跑了 {team.rounds} 轮", "commits": f"换上 {confirmed} 次",
            "stopped": team._stop_text() if team.stopped else None,
            "memory": f"黑板 {len(team.board)} 条，台账 {len(team.ledger)} 行",
            "final": f"起点 ÷ 最终 {final['speedup']:.3g}" if final else None}


# ---------------------------------------------------------------- 挑战：在容器里复测 GEAK 的交付

_REPRO_SCRIPT = r"""#!/usr/bin/env bash
# 3-12 复测 GEAK 的交付：hello_gpu.geak.reproduce 生成，在容器里运行。GEAK 改过的源码是大模型写的，所以也在容器里编译、运行。
set -uo pipefail
REPRO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(dirname "$REPRO")"
export HOME="$WORK/home"
finish() {
  code=$?
  printf '%s\n' "$code" > "$REPRO/exit_code"
  if [ -n "${HOST_UID:-}" ]; then chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$REPRO" 2>/dev/null || true; fi
}
trap finish EXIT
rm -rf "$REPRO/start" "$REPRO/final" "$REPRO/result.json"
cp -r "$WORK/GEAK/examples/tasks/@@TASK@@" "$REPRO/start" || exit 2
cp -r "$REPRO/start" "$REPRO/final" || exit 2
if [ -s "$REPRO/final_patch.diff" ]; then
  (cd "$REPRO/final" && git apply "$REPRO/final_patch.diff") || exit 3
fi
@@PYTHON@@ "$REPRO/geak_measure.py" --start "$REPRO/start" --final "$REPRO/final" --out "$REPRO/result.json" \
  --pairs @@PAIRS@@ --inner @@INNER@@@@EXTRA@@
"""

_REPRO_EXITS = {2: "拷不出官方示例的源码（工作目录里没有 GEAK/）", 3: "final_patch.diff 打不上",
                124: "超时"}


class Reproduction:
    """复测的结果：每个用例起点和 GEAK 最终版本的耗时中位数（配对测）、两边的校验；和 GEAK 自己报的数并排。"""

    def __init__(self, data: dict | None, result: GeakRun | None, problem: str | None = None):
        self.data, self.result, self.problem = data, result, problem

    @property
    def cases(self) -> list[dict]:
        return list((self.data or {}).get("cases") or [])

    @property
    def official(self) -> list[dict]:
        """官方的 15 个用例（不含 extra 里加的、只校验的形状）。"""
        return [case for case in self.cases if not case.get("extra")]

    @property
    def ok(self) -> bool:
        """两边在官方的每个用例上都算对了，每个用例都量到了耗时。"""
        cases = self.official
        return bool(cases) and self.problem is None and all(
            case.get("start_ok") is True and case.get("final_ok") is True
            and _number(case.get("start_ms")) and _number(case.get("final_ms")) for case in cases)

    @property
    def start_ms(self) -> float | None:
        return _geomean(case.get("start_ms") for case in self.official) if self.ok else None

    @property
    def median_ms(self) -> float | None:
        return _geomean(case.get("final_ms") for case in self.official) if self.ok else None

    def table(self):
        """每个用例一行（pandas）：起点、GEAK 最终版本的耗时中位数，你复测的加速比，Director 在这个用例上报的加速比。"""
        import pandas as pd

        reported = {}
        for item in ((self.result.validation or {}).get("per_case") or []) if self.result else []:
            if isinstance(item, Mapping) and item.get("name") is not None:
                reported[str(item["name"])] = _speedup(item, "speedup")
        rows = [{"用例": case.get("name") + ("（加的，只校验）" if case.get("extra") else ""),
                 "形状 (B, N, M, k)": f"({case.get('B')}, {case.get('N')}, {case.get('M')}, {case.get('k')})",
                 "起点 (ms)": _number(case.get("start_ms")), "GEAK 最终 (ms)": _number(case.get("final_ms")),
                 "你复测的加速比": _x(_ratio(case.get("start_ms"), case.get("final_ms"))),
                 "Director 报的": _x(reported.get(str(case.get("name")))),
                 "校验": "✓" if case.get("start_ok") and case.get("final_ok") else f"✗ {case.get('problem') or ''}"}
                for case in self.cases]
        return pd.DataFrame(rows, columns=["用例", "形状 (B, N, M, k)", "起点 (ms)", "GEAK 最终 (ms)", "你复测的加速比",
                                           "Director 报的", "校验"])

    def metrics(self) -> dict[str, float]:
        """交成绩的数：start_ms、median_ms（起点、GEAK 最终版本，15 个用例耗时中位数的几何平均）、speedup（两者之比）、
        geak_speedup（Director 验证的几何平均加速比）。没复测成、有用例算错时交回空字典，只交得上 ★1 的校验。"""
        if not self.ok:
            print(f"没有可交的测量：{(self.problem or '复测没有全部通过').rstrip('。')}。metrics 是空的，交上去只算 ★1。")
            return {}
        metrics = {"start_ms": self.start_ms, "median_ms": self.median_ms, "speedup": self.start_ms / self.median_ms}
        claimed = self.result.geak_speedup if self.result is not None else None
        if claimed is not None and claimed > 0:
            metrics["geak_speedup"] = claimed
        return metrics

    def __repr__(self) -> str:
        if self.data is None:
            return f"没有复测：{self.problem}"
        device = self.data.get("device") or {}
        lines = [f"复测：{device.get('name') or '?'}（{device.get('gfx') or '?'}），PyTorch {self.data.get('torch') or '?'}；"
                 f"{len(self.cases)} 个用例，每个配对测 {self.data.get('pairs') or '?'} 对，起点和最终版本在同一个进程里交替跑"]
        for label, group in (("官方用例", self.official), ("加的形状", [case for case in self.cases if case.get("extra")])):
            bad = [case for case in group if not (case.get("start_ok") and case.get("final_ok"))]
            if bad:
                names = "、".join(str(case.get("name")) for case in bad[:3]) + ("……" if len(bad) > 3 else "")
                lines.append(f"{label}校验没过 {len(bad)} 个：{names}（第一个：{bad[0].get('problem') or '?'}）")
            elif group and label == "加的形状":
                lines.append(f"加的形状 {len(group)} 个用例：两边都算对了")
        if self.problem:
            lines.append(f"问题：{self.problem}")
        if self.ok:
            speedup = self.start_ms / self.median_ms
            claimed = self.result.geak_speedup if self.result is not None else None
            lines.append(f"起点 {self.start_ms:.4g} ms → GEAK 最终 {self.median_ms:.4g} ms（15 个用例耗时中位数的几何平均），"
                         f"你复测的加速比 {speedup:.3g}×")
            if claimed:
                lines.append(f"Director 报的 {claimed:.3g}×：你复测的 ÷ Director 报的 = {speedup / claimed:.2f}"
                             f"（Director 判 TechLead 的结论用 {1 - DIRECTOR_TOLERANCE:.1f} 这条线）")
        return "\n".join(lines)


def _ratio(top, bottom) -> float | None:
    top, bottom = _number(top), _number(bottom)
    return top / bottom if top and bottom and top > 0 and bottom > 0 else None


def _geomean(values) -> float | None:
    numbers = [_number(value) for value in values]
    if not numbers or any(value is None or value <= 0 for value in numbers):
        return None
    return math.exp(sum(math.log(value) for value in numbers) / len(numbers))


def reproduce(result: GeakRun, *, engine: str | None = None, pairs: int = 30, inner: int = 20, extra=(),
              timeout: float = 1800) -> Reproduction:
    """在容器里另开一个进程复测 GEAK 交出的版本：从官方示例拷一份起点、再拷一份打上 final_patch.diff，两份都在这个进程里
    编译加载；先在 5 个形状、3 种用法（同 GEAK 的 task_runner.py）上和 CPU 的参考答案比，再在这 15 个用例上交替配对测
    pairs 对，每次连跑 inner 遍取平均。用自己的协议，不用 GEAK 改过的计时脚本。extra 是再加的形状 (B, N, M, k)，只校验、
    不计时、不进成绩。engine 同 Run，不写时跟着 Run 走。"""
    if not isinstance(result, GeakRun):
        raise TypeError("result 要是 geak.load(run) 交回的结果")
    for name, value, low, high in (("pairs", pairs, 5, 200), ("inner", inner, 1, 1000)):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} 要是 {low} 到 {high} 的整数")
    extra = [tuple(shape) for shape in extra]
    for shape in extra:
        if (len(shape) != 4 or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in shape)
                or shape[3] > min(shape[1], 100) or shape[0] * shape[1] * shape[2] > 1 << 24):
            raise ValueError("extra 里每个形状写成 (B, N, M, k)：正整数，k 不超过 N，也不超过 100（原来的 kernel 最多留 "
                             "100 个近邻），B × N × M 不超过 2^24（CPU 上算参考答案）")
    if not result.ready:
        rep = Reproduction(None, result, "还没有 GEAK 交出的版本（Director 验证过的 final_patch.diff）：" + result._empty()
                           if not result.rounds else "还没有 GEAK 交出的版本（Director 验证过的 final_patch.diff）")
        print(rep)
        return rep
    work = result.work
    engine = engine or (result.run.engine if result.run is not None else ("docker" if shutil.which("docker") else None))
    if work is None or engine is None or (engine == "here" and not _inside_container()):
        rep = Reproduction(None, result, "没有可用的容器（GEAK 改过的代码只在容器里跑）：运行 geak.sandbox() 看原因"
                           if work is not None else "找不到工作目录（GEAK/ 所在的目录）：用 geak.load(run) 读")
        print(rep)
        return rep
    repro = work / "repro"
    repro.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(result.eval_dir / "final_patch.diff", repro / "final_patch.diff")
    shutil.copyfile(Path(__file__).with_name("geak_measure.py"), repro / "geak_measure.py")
    script = _REPRO_SCRIPT.replace("@@TASK@@", TASK).replace("@@PAIRS@@", str(pairs)).replace("@@INNER@@", str(inner))
    script = script.replace("@@EXTRA@@", "".join(f" --extra {','.join(map(str, shape))}" for shape in extra))
    script = script.replace("@@PYTHON@@", "python3" if engine == "docker" else shlex.quote(sys.executable))
    (repro / "run.sh").write_text(script, encoding="utf-8")
    for leftover in ("exit_code", "result.json"):
        (repro / leftover).unlink(missing_ok=True)
    image = result.run.image if result.run is not None else IMAGE
    container = "hello-gpu-geak-repro-" + re.sub(r"[^A-Za-z0-9_.-]", "-", work.name)
    if engine == "docker":
        argv = ["docker", "run", "--rm", "--name", container, "--device", "/dev/kfd", "--device", "/dev/dri",
                "-v", f"{work}:/work", "-w", "/work", "-e", "HOST_UID", "-e", "HOST_GID", image, "bash",
                "/work/repro/run.sh"]
    else:
        argv = ["bash", str(repro / "run.sh")]
    env = {name: value for name, value in os.environ.items() if name not in _KEY_VARS}
    env |= {"HOST_UID": str(os.getuid()), "HOST_GID": str(os.getgid())}
    print(f"在{'新开的容器' if engine == 'docker' else '这个容器'}里复测：编译起点和 GEAK 的最终版本，校验 15 个用例，"
          f"每个配对测 {pairs} 对……")
    problem = None
    with open(repro / "log.txt", "wb") as log:
        try:
            subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                           timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            problem = f"复测超过 {timeout:g} 秒，停下了"
            if engine == "docker":
                subprocess.run(["docker", "kill", container], capture_output=True, timeout=60)
    code = _read_int(repro / "exit_code")
    data = _read_json(repro / "result.json")
    if problem is None and code not in (None, 0):
        problem = _REPRO_EXITS.get(code, f"复测脚本的退出码是 {code}") + f"，看 {repro / 'log.txt'}"
    if problem is None and data is None:
        problem = f"没有写出 result.json，看 {repro / 'log.txt'}"
    if problem is None and data.get("error"):
        problem = str(data["error"])
    rep = Reproduction(data, result, problem)
    print(rep)
    return rep


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None

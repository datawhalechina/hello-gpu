---
layout: stage
stage: trial-geak
newTerms: [independent-verification, container-isolation, final-arbitration]
evidence: simulated
description: 拆开 AMD 的算子优化 Agent GEAK：看它的单 kernel 流程 kernel_workflow 一轮里谁定方向、谁改、谁量、谁判，小预算的一次运行启动多少段子 Agent，它交出的加速比要过几道独立的关。挑战是照源码写出一轮的收尾，再在容器里用自己的协议复测 GEAK 交出的版本。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import RoundAnatomy from './scenes/RoundAnatomy.vue'
import BudgetLoop from './scenes/BudgetLoop.vue'
import TrustChain from './scenes/TrustChain.vue'
import {
  CLAUDE_VERSION, DEFAULTS, END, GEAK_REF, GEAK_REPO, IMAGE, KNN, KNN_CASES, LANE, NOTEBOOK_BUDGET, START, STAGE_ID, TEAM, WARMUP,
  geakTree, geakUrl, pct, simulate,
} from './geak.ts'

const S = STAGE_ID
const GOAL = '拆开 GEAK 的单 kernel 流程，照源码写出它一轮的收尾；再在容器里用小预算跑一遍官方示例，用你自己的协议复测它交出的版本。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = stageById(S).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const TOOLS = stageById('forge-agent-tools')
const LOOP = stageById('forge-reliable-loop')
const METHOD = stageById('trial-experiment-method')

// 一手资料：GEAK v4.3.0 的源码（geak.ts 里钉的版本），和 AMD 的 GEAK v4 介绍（2026-07-23）。
const GEAK_V4 = 'https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html'
const README_LAUNCH = geakUrl('README.md', 99)
const KW_README = geakUrl('kernel_workflow/README.md')
const KW_BUDGET = geakUrl('kernel_workflow/README.md', 50)
const KW_LANE = geakUrl(LANE)
const VERIFY_MD = geakUrl('kernel_workflow/roles/verify_engineer.md')
const DIRECTOR_MD = geakUrl('kernel_workflow/roles/director.md', 343)
const GPU_IDENTITY = geakUrl('scripts/gpu_identity.py')
const KNN_DIR = geakTree('examples/tasks/knn')
const KNN_RUNNER = geakUrl('examples/tasks/knn/scripts/task_runner.py')
const GEOMEAN_LEVERS = geakUrl('kernel_workflow/knowledge/geomean_levers.md')
const GEAK_PY = githubUrl('notebooks/common/src/hello_gpu/geak.py')
const line = (n) => geakUrl(LANE, n)

// 两张卡都是 gfx1201（hardware.json，出处是 ROCm 的 GPU 规格表）。
const RX = HARDWARE_DEVICES['rx-9070-xt'].params
const R97 = HARDWARE_DEVICES['ai-pro-r9700'].params

// 探索二的先猜：Notebook 的小预算，TechLead 第 1 轮派 2 个、换上了一个（geak.ts 的 simulate，照 kernel_lane.js 推）。
const RUN = simulate({ budget: NOTEBOOK_BUDGET, plan: 2, outcome: 'commit' })
const ROUND = RUN.rounds[0].events.filter((e) => e.kind === 'agent').length

// 热身：同 Notebook 挑战里 check_settle 的第一个样例（geak.ts 的 WARMUP，数是编的；按 settle 换上的是 d1）。
const [D0, D1] = WARMUP.results
const x1 = (value) => `${value.toFixed(1)}×`

const pClaim = [
  { label: `${D0.id}：工程师自报 ${x1(D0.claimed)}`, why: `自报不算数。verify_engineer 在干净的工作区重放 ${D0.id} 的补丁，把全部用例重跑一遍，只量出 ${x1(D0.verified)}；kernel_lane.js 只拿 verify 的数排序。` },
  { label: `${D1.id}：verify 重测 ${x1(D1.verified)}`, correct: true, why: `两个都算数：verified、校验 pass、比起点快。按重测排序 ${D1.id} 最快，${x1(D1.verified)} 比累计最优（起点 ${x1(WARMUP.best)}）快 ${pct(DEFAULTS.minImprove)} 以上，换上。` },
  { label: '都不换：自报和重测差太多，这一轮不可信', why: '规则里没有这一条。工程师的数本来就不进规则，换不换只看 verify 的重测；差得多这件事，TechLead 写记忆时可以记一笔。' },
  { label: '我不确定', why: '下面把 kernel_workflow 的一轮拆开，看自报的数在哪一步被丢掉。' },
]

const pSessions = [
  { label: `${NOTEBOOK_BUDGET} 段：预算就是 ${NOTEBOOK_BUDGET} 个方向`, why: '预算只数派给工程师的方向。verify、Integrator、提交、写记忆、收尾都不花预算，可每一样都是一段子 Agent。' },
  { label: '5 段左右', why: `光这一轮就有 ${ROUND} 段：TechLead 定方向，2 个工程师，2 个 verify，Integrator，提交，重新看瓶颈，写记忆，清磁盘。` },
  { label: '十几段', correct: true, why: `${RUN.sessions} 段：开头 ${START.length} 段，这一轮 ${ROUND} 段，收尾 ${END.length} 段；Director 收下、确实变快时再加 1 段写经验卡片。花预算的只有 ${RUN.paid} 段。` },
  { label: '我不确定', why: '下面的推演把一次运行的每一段都列出来。' },
]

const checkpoint = [
  {
    q: `GEAK 在一张 MI300X 上优化 softmax，预算 ${DEFAULTS.budget}。第 1 轮派 3 个方向，换上了一个；第 2 轮派 3 个，verify 都说 correctness_failed。接下来？`,
    options: [
      { label: '开第 3 轮：连续没进展才 1 轮', why: `主循环要两个条件都成立才开新的一轮：派出去的方向少于预算，并且连续没进展不到 ${DEFAULTS.maxNoImprove} 轮。3 + 3 = 6，预算已经用完。` },
      { label: '不再开新的一轮：TechLead 写报告，Director 验收', correct: true, why: 'stopped_by 记的是 budget：kernel_lane.js 先判预算，再判连续没进展。第 2 轮虽然没换上，也照样写记忆。' },
      { label: 'TechLead 再派一个 deep_explore，把剩下的路一次走完', why: `deep_explore 一个方向算 ${DEFAULTS.deepCost} 个预算，预算已经是 0。TechLead 也只能在主循环开新的一轮时才计划。` },
    ],
  },
  {
    q: '一个工程师的补丁顺手把任务计时脚本里的迭代次数从 100 改成 10，自报快了 3 倍。哪一道关最靠得住？',
    options: [
      { label: 'verify_engineer', why: '它的角色说明写了：改了计时脚本的补丁要拒绝（verify_engineer.md 第 5 步）。可这是写给大模型的说明，靠它自己发现，代码里没有强制。' },
      { label: 'Director', why: 'Director 在打上最终补丁的工作区里跑计时。补丁连计时脚本一起改了，它跑的就是改过的那份；冻结计时脚本那一步要设 GEAK_FREEZE_HARNESS=1，默认关。' },
      { label: '你在容器里的复测', correct: true, why: '复测的计时循环是 hello_gpu 自己的，不跑任务里的计时脚本；起点和最终版本在一个进程里交替配对测。补丁靠改计时「变快」的，到这里就露馅，★2、★3 都拿不到。' },
    ],
  },
  {
    q: '累计最优 1.50×。这一轮 d0 重测 1.52×、d1 重测 1.49×，都算对了；Integrator 把两个合在一起，重测 1.60×。GEAK 怎么收尾？',
    options: [
      { label: '换上 d0：单个的里面它最快', why: '合并出来的版本比单个最好的 1.52× 还快，会进候选；按重测排序，最快的是它。' },
      { label: '不换：单个的都没比累计最优快 2%', why: `赢家是合并出来的那一版：1.60× 比 1.50 × (1 + ${pct(DEFAULTS.minImprove)}) = 1.53× 大，换上。` },
      { label: '换上合并出来的那一版', correct: true, why: '两个以上算数才派 Integrator；它合出来的比单个最好的快，进候选；1.60× 是最快的，也比累计最优快 2% 以上。' },
    ],
  },
]
</script>

# 3-12 GEAK 剖析与复现

<div class="tr12-hello">
  <Mascot class="tr12-hello__art" :size="64" />
  <p class="tr12-hello__line">拆开一个真 Agent，看它凭什么信一个数。</p>
</div>

{{ PREV.code }} 关的团队，是照 AMD GEAK v4 的单 kernel 流程缩小的。这一关拆开原版：<a :href="GEAK_REPO">GEAK</a>（Apache-2.0）的 kernel_workflow，版本钉在 {{ GEAK_REF }}（2026-11-16 发布）。

GEAK 由 Claude Code 驱动，流程写在确定性的 JavaScript Workflow 里。它有两个流程：kernel_workflow 优化单个 kernel；e2e_workflow 优化整个模型在 vLLM、SGLang 上的服务吞吐，不在本书范围。

三个问题：一轮里谁做什么？小预算的一次运行，花在哪？它交出的加速比，凭什么信？任务是 GEAK 的官方示例 knn。

Notebook 只在容器里启动 GEAK，要用你自己的 Claude 账号或网关，会产生费用。没有 GPU、没有 Key，挑战的第一件事照样能做，另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看你照源码写的一轮收尾，八个样例全对；★2、★3 看你在容器里的复测：GEAK 的最终版本比起点快多少，你复测的加速比和 Director 报的对不对得上。

</Mission>

## 热身：自报和重测，信哪个

GEAK 的一轮：TechLead 派了两个方向，两个工程师各交一个补丁和自报的加速比，verify_engineer 再各重测一遍。

| 方向 | 工程师自报 | verify 重测 | verify 的结论 |
| --- | --- | --- | --- |
| {{ D0.id }} | {{ x1(D0.claimed) }} | {{ x1(D0.verified) }} | {{ D0.status }}，校验 {{ D0.correctness }} |
| {{ D1.id }} | {{ x1(D1.claimed) }} | {{ x1(D1.verified) }} | {{ D1.status }}，校验 {{ D1.correctness }} |

累计最优是起点 {{ x1(WARMUP.best) }}。两个都算数时 Integrator 会试着合并，这里合出来的没比 {{ x1(D1.verified) }} 快。数是编的，同 Notebook 挑战里 `check_settle` 的第一个样例。

<Predict :stage="S" id="tr12-p-claim" question="这一轮换上哪一个？" :options="pClaim">

下面把 kernel_workflow 的一轮拆开，看自报的数在哪一步被丢掉。

</Predict>

## 探索一：拆开一轮

GEAK 把流程交给代码：预算循环、派活和验证写在 JavaScript 里，每一个要判断的地方交给一个大模型子 Agent，它交回结构化的 JSON（<a :href="KW_README">kernel_workflow README</a> 第一段）。{{ PREV.code }} 的[编排器（orchestrator）](/handbook/#orchestrator)就是照这个分工缩小的。

这段 JavaScript 自己不执行命令。改源码、编译、计时、提交，连清理磁盘都要派一个子 Agent 去做（<a :href="line(3656)">kernel_lane.js 第 3656 行</a>的注释），每个子 Agent 是一段带工具的 Claude Code 会话。

```python
geak.anatomy()  # 每个环节：GEAK 怎么做、在 v4.3.0 源码的哪一行、3-11 的团队怎么做
```

<RoundAnatomy />

**规则在代码里，数在 Agent 手里**。哪些算数、换不换、停不停，是 kernel_lane.js 里的几行比较；比较用的数，却是 verify_engineer 照 COMMANDMENT 跑完、写进 JSON 交回来的。所以 GEAK 不信工程师自报：另派一个 verify 在干净的工作区重放补丁，最后还有 Director 从原始任务再验一遍。

**你的团队把量也写成了代码**。验证在一个进程里配对测，大模型碰不到计时。代价是一张卡、一个进程：没有并行的工程师，也没有 Integrator。

**在 RX 9070 XT 上**，GEAK 按 rocminfo 里的型号名认卡（<a :href="GPU_IDENTITY">scripts/gpu_identity.py</a>）。RX 9070 XT 和 R9700 都是 {{ RX.gfx.value }}、{{ RX.cuCount.value }} 个 CU，GEAK 却只认 R9700、R9600D 两个型号名；认不出的卡，屋顶线记为未知，提到峰值、屋顶的方向被代码滤掉，一轮的方向全被滤掉就直接收尾（<a :href="line(2961)">第 2961 行</a>）。RX 9070 XT 不在 GEAK 的验证名单里，一次运行能不能跑完：[待实测]。

## 探索二：在容器里跑官方示例

GEAK 要以跳过权限的方式启动 Claude Code，所以 Notebook 只在容器里启动它。GEAK 的 README 写明：Workflow 会启动很多子 Agent，在机器上跑 profile、benchmark 和编译，要用 `IS_SANDBOX=1 claude --dangerously-skip-permissions` 启动，Claude Code 要 2.1.177 或更新（<a :href="README_LAUNCH">README</a>）。

这样启动以后，每个子 Agent 都能执行任何命令。{{ TOOLS.code }} 关的[进程隔离](/handbook/#process-isolation)防不住：它只防候选崩溃和卡死。Notebook 用的是[容器隔离（container isolation）](/handbook/#container-isolation)：docker 新开一个容器，只挂这一次的工作目录，只交 GPU 的两个设备节点，Key 只经过环境变量。

```python
run = geak.Run(budget=2)  # 准备工作目录和容器里的启动脚本 run.sh
run.start()  # 在容器里启动，马上返回；Key 现场输入，直接回车就不启动
run.status()  # 做到哪一步了、GEAK 跑到第几轮、最近交回的是哪个子 Agent
```

容器里依次做：检查 GPU，取 GEAK {{ GEAK_REF }} 的源码，在 venv 里装它的依赖，装 Claude Code {{ CLAUDE_VERSION }}，开跑，最后收一遍运行轨迹。镜像是 Docker Hub 上的 `{{ IMAGE }}`，标的大小约 12.5 GB（2026-11-30 核对）。

官方示例 <a :href="KNN_DIR">knn</a> 是 HIP 写的 k 近邻：每个线程拿一个查询点，扫一遍所有点，用开了 {{ KNN.heap }} 格的堆留下最近的 k 个。任务脚本在 {{ KNN.shapes.length }} 个形状上校验，计时 {{ KNN_CASES }} 个用例。Notebook 给 {{ NOTEBOOK_BUDGET }} 个方向的预算，GEAK 默认 {{ DEFAULTS.budget }} 个。

<Predict :stage="S" id="tr12-p-sessions" :question="`预算 ${NOTEBOOK_BUDGET}，TechLead 第 1 轮派 2 个方向，都过了 verify，换上了一个。这一次运行，Workflow 一共启动几段 Claude Code 会话？`" :options="pSessions">

下面的推演把一次运行的每一段都列出来。

</Predict>

预算是 TechLead 能派给工程师的方向总数；benchmark、profile、verify、integrate、commit、validate 都不花预算（<a :href="KW_BUDGET">kernel_workflow README</a> 的 Budget 一节）。下面照 kernel_lane.js 的主循环推一次运行：

<BudgetLoop />

**预算 {{ NOTEBOOK_BUDGET }} 一般只够一轮**。TechLead 的角色说明要它每轮派 2–3 个方向；派完 2 个，预算就用完了。只有每轮只派 1 个，才有第 2 轮。

**花预算的少，开会话的多**。上面先猜的那一次，花预算的只有 {{ RUN.paid }} 段工程师，Workflow 一共启动 {{ RUN.sessions }} 段子 Agent，每一段都调用大模型。一次运行要多久、花多少钱 [待实测]；Notebook 默认最多跑 3 小时，到时间就停。

**停不停看代码**：预算用完、连续 {{ DEFAULTS.maxNoImprove }} 轮没进展，就不再开新的一轮。没换上的轮照样写记忆、清磁盘；deep_explore 一次花 {{ DEFAULTS.deepCost }} 个预算，那一轮只派它。

## 探索三：读这次运行，和你的团队比

读 GEAK 的运行，先比两列：工程师自报和 verify 重测；再看每个方向的结论，是规则推的，还是 TechLead 写的。GEAK 一边跑，一边把每个子 Agent 交回的结果记进运行轨迹；Director 的结论另写在评测目录的 director_validation.json 里。

```python
result = geak.load(run)  # 每轮的方向、工程师自报、verify 重测、合并、换没换、Director 的结论
result.table()  # 「结论（按规则推）」和「TechLead 写进台账的」并排
geak.compare(result)  # 和 3-11 的团队并排比
```

[假设台账](/handbook/#hypothesis-ledger)里的结论，GEAK 由 TechLead 写（confirmed、partial、dead_end），你的团队由编排器按验证的数写。`table()` 照 kernel_lane.js 的规则从 verify 的数再推一遍，两列对不上的那一行最值得读。

一个候选会被量好几遍。下面的数是编的，规则照源码：

<TrustChain />

**每一道关只认自己量的数**。verify 不看工程师自报；Director 查的是 TechLead 报的数，低 {{ pct(DEFAULTS.directorTolerance) }} 以上就标 flagged（<a :href="DIRECTOR_MD">director.md 第 343–347 行</a>）；挑战的 ★3 用同一条线查 Director。

**量法不同，数就可能对不上**。verify 和 Director 都拿 benchmark_engineer 开头量的那一份起点耗时当分母，候选是后来另量的（<a :href="line(3706)">第 3706 行</a>）。verify 跑两遍，两遍差 5% 以上时取好的那遍或中位数（<a :href="VERIFY_MD">verify_engineer.md</a> 第 4 步）。你的复测把起点和最终版本放进一个进程，交替配对测，同 {{ LOOP.code }} 关的[配对比较](/handbook/#paired-comparison)。

`geak.compare(result)` 把两边并排。量法和门槛这几行：

| 环节 | 你的团队（{{ PREV.code }}） | GEAK（{{ GEAK_REF }}） |
| --- | --- | --- |
| 谁量、和谁比 | 代码：和这一轮开始时的当前版本在一个进程里配对测 {{ TEAM.pairs }} 对 | verify_engineer 在干净工作区重放补丁，按全部计时用例和真起点比几何平均 |
| 换上的门槛 | 收下的里配对改进最大的；收下要超出[噪声带](/handbook/#noise-band) | 重测最快的，比累计最优快 {{ pct(DEFAULTS.minImprove) }} 以上 |
| 合并 | 没有：一轮只换一个 | 两个以上算数时 Integrator 合并，比单个最好的还快才算 |
| 最后一关 | 复测：新进程里最终版本和起点配对测 | Director 重放 final_patch，和真起点比 |

两边的骨架一样：大模型出主意，代码按测量定去留。门槛不一样：GEAK 的 {{ pct(DEFAULTS.minImprove) }} 是一个旋钮 min_improve，源码的注释说吵的机器上调高（<a :href="line(81)">第 81 行</a>）；你的团队的噪声带每一轮现量，代价是候选和当前版本得在同一个进程里。

## 原理：独立重测、容器隔离和最终仲裁

一个工业级的算子优化 Agent 怎么设计？照 GEAK 的 kernel_workflow，可以拆成五条：

- 流程写成代码：预算循环、派活、停止条件在 Workflow 里，大模型交回结构化的 JSON。
- 分工：TechLead 定方向，专职工程师各在自己的工作区里改，方向互不重叠、能合并。
- 不信自报：verify 独立重测，换上要比累计最优快 {{ pct(DEFAULTS.minImprove) }}。
- 记得试过什么：[洞察黑板](/handbook/#insight-blackboard)和假设台账带到下一轮，死路不再试。
- 最后一关：Director 拿真起点独立复核最终版本。

工程上还有一个前提：这些子 Agent 能执行任何命令，整个运行要关进容器。

<ConceptCard term="independent-verification" code="roleAgent('verify_engineer', 'verify', 'Independently re-measure this candidate patch.', …)">

GEAK 里这个角色是 verify_engineer：补丁打在当前最优的一份干净副本上，每个用例算一个相对真起点的加速比，再取几何平均；整套计时跑两遍。它的角色说明开头写着：工程师自报的加速比可能有噪声、比错了起点，或者干脆是错的；脚本只信 verify 的数（<a :href="VERIFY_MD">verify_engineer.md</a> 第 3–6 行）。

</ConceptCard>

<ConceptCard term="container-isolation" code="docker run --device /dev/kfd --device /dev/dri -v <工作目录>:/work -e ANTHROPIC_API_KEY …">

跳过权限的 Agent 能删文件、装软件、读家目录。放进容器以后，宿主机上的文件它只碰得到挂进去的工作目录：GEAK 的源码、它的依赖、Claude Code 和这一次的产出都装在这里，跑完再把文件的属主改回你的用户。没有 docker、这台机器本身又不是容器，Notebook 就不启动；云平台的实例本身是容器，要明写 `engine="here"`。

</ConceptCard>

<ConceptCard term="final-arbitration" code="roleAgent('director', 'validate', 'Independently validate the final patch vs the TRUE baseline.', …)">

GEAK 里是 Director：它没参与任何一轮，从原始任务目录新建验证工作区，打上 final_patch，照 COMMANDMENT 重跑。比 TechLead 报的低不到 {{ pct(DEFAULTS.directorTolerance) }}，或者更高，收下（accepted）；低 {{ pct(DEFAULTS.directorTolerance) }} 以上、算错了、补丁打不上，都标 flagged（<a :href="DIRECTOR_MD">director.md 第 343–347 行</a>）。挑战的 ★3 拿同一条线查 Director 自己。

</ConceptCard>

<DeepDive title="出处：GEAK v4.3.0 的源码">

- <a :href="KW_README">kernel_workflow README</a>：Key properties 七条（确定性编排、每个自报的加速比都要独立验证、专职工程师、Host/Runtime 方向、跨轮记忆、Integrator、Director 仲裁）；Pipeline 一节：Setup → Analyze → Benchmark → Profile → [Research] → 每轮 Plan → Optimize ‖ Verify → Integrate → Commit → Re-profile → Update memory → Report → Director Validation；加速比是真起点耗时 ÷ 优化后耗时的几何平均。
- <a :href="KW_LANE">kernel_lane.js</a>：第 78 行预算默认 6；第 84 行 min_improve 默认 0.02；第 442 行连续没进展默认 2 轮；第 2862 行主循环；第 2987–3000 行截到剩余预算、deep_explore 只派它、扣预算；第 3157–3158 行哪些算数；第 3202–3234 行合并、排序、换不换；第 3577 行写记忆；第 3699 行 Director 验收。
- 角色说明：<a :href="VERIFY_MD">verify_engineer.md</a>（独立重测，跑两遍，改了计时脚本的补丁要拒绝），<a :href="DIRECTOR_MD">director.md</a>（验收和仲裁），tech_lead.md（每轮约 2–3 个方向，什么时候能说停）。
- AMD 的 <a :href="GEAK_V4">GEAK v4 介绍</a>（2026-07-23）：控制流交给 Workflow，大模型只做结构化的判断。
- Notebook 用的 <a :href="GEAK_PY">hello_gpu.geak</a>：`geak.anatomy()` 引的每一行，和这一页引的是同一行（单测核对）；给它一份 GEAK 的源码，它逐行核对原文还在不在那一行。

</DeepDive>

<DeepDive title="GEAK 怎么认卡">

- <a :href="GPU_IDENTITY">scripts/gpu_identity.py</a>：只有 rocminfo 报的型号名正好是「AMD Radeon AI PRO R9700」「AMD Radeon AI PRO R9600D」时，target 才是 r9700、r9600d，别的都记 unknown。它的文档字符串写明：gfx1201 是几种产品共用的指令集。
- kernel_lane.js 第 2349–2353 行：target 是 r9700、r9600d 的 gfx1201 屋顶线记为已校准；别的 gfx120x 记为 unknown-device-not-r9700。第 2961 行起，屋顶线未知时，标题或说明里提到 roofline、峰值的方向被滤掉。
- 第 71 行和第 2355–2361 行：整个 gfx1201 一族（包括 R9700）不读专家技能、学到的卡片，也不做 warm start；这几样是照 MI 系列标定的。
- 两张卡的参数（hardware.json，出处是 ROCm 的 GPU 规格表）：RX 9070 XT 是 {{ RX.gfx.value }}、{{ RX.cuCount.value }} 个 CU、{{ RX.vramSize.value }} GB 显存；R9700 是 {{ R97.gfx.value }}、{{ R97.cuCount.value }} 个 CU、{{ R97.vramSize.value }} GB 显存。

</DeepDive>

<DeepDive title="官方示例 knn 和它的计时">

- <a :href="KNN_RUNNER">scripts/task_runner.py</a>：校验用 {{ KNN.shapes.length }} 个形状 (B, N, M, k)，和 CPU 上按距离取最近 k 个的结果比；计时时每个形状测 {{ KNN.layouts.length }} 种用法（standard、transposed、self_query），一共 {{ KNN_CASES }} 个用例，每个先空跑 {{ KNN.warmup }} 次，再连跑 {{ KNN.iters }} 次取平均。
- 加速比是 {{ KNN_CASES }} 个用例加速比的[几何平均](/handbook/#geometric-mean)（{{ METHOD.code }} 关），最小的形状只有 16 个查询点。GEAK 的知识文件 <a :href="GEOMEAN_LEVERS">geomean_levers.md</a> 讲的就是这类用例：kernel 本身变快以后，小形状的墙钟常被包装、分配、启动这些固定开销卡住；几何平均又被最差的几个用例拖住。README 把攻这块的 host_runtime 列为专门的一类方向。
- 原来的 kernel 每个线程开了 {{ KNN.heap }} 格的堆，k 最大能到 {{ KNN.heap }}；官方示例校验的 k 最大是 10。Notebook 的练习 3 加一个 k = 32 的形状，看 GEAK 交出的版本还对不对。

</DeepDive>

<DeepDive title="这一关不讲的">

- e2e_workflow：优化整个模型在 vLLM、SGLang 上的服务吞吐，会递归调用 kernel_workflow。本书不涉及推理框架。
- kernel_workflow 的 author、bakeoff 两种模式（从头写一份、几种语言比一场）、可选的 Research 阶段（联网检索），和默认关的路由（routing）。Notebook 只跑默认的 optimize 模式。
- 跨运行的学习：学到的卡片、warm start 和 perf_knowledge 知识库。在 gfx1201 上，这几样默认不读。

</DeepDive>

## 挑战：写一轮的收尾，再复测 GEAK 的交付

挑战在实验室 Notebook 里做，两件事，三颗星和任务卡上写的一样。

**写一轮的收尾**：一轮的工程师和 verify 都跑完以后，kernel_lane.js 第 3157–3234 行决定这一轮的结果：哪些候选算数、谁是赢家、换不换。`results` 里每条候选有 `claimed`（工程师自报）、`status` 和 `correctness`（verify 的结论）、`verified`（verify 和真起点比的几何平均）；`best` 是这一轮之前的累计最优，起点是 1.0。改标了 TODO 的三处：

```python
def settle(results, best, min_improve=0.02):  # GEAK 一轮的收尾，照 kernel_lane.js 第 3157–3234 行
    counted = [r for r in results if ...]  # TODO：status 是 "verified"、correctness 是 "pass"、verified 大于 1.0
    winner = ...  # TODO：counted 里 r["verified"] 最大的那条；counted 是空的就是 None
    commit = ...  # TODO：有赢家，并且 winner["verified"] 大于 best * (1 + min_improve)
    return winner, commit

checks = geak.check_settle(settle)
```

`check_settle` 用八个编的样例核对：自报和重测对不上、最快的那个算错了、都不比起点快、补丁打不上、没超过累计最优、只快了 1.25%、两个都算数、Integrator 合并得更快。八个全 ✓ 拿 ★1，不调用大模型、不用 GPU。跑过 GEAK 以后，`result.replay(settle)` 拿真运行的每一轮再核对一遍。

**在容器里复测 GEAK 的交付**：起点和 GEAK 的最终版本在同一个进程里，先和 CPU 的参考答案比，再交替配对计时。GEAK 改过的源码和 Python 包装也是大模型写的，所以复测也在容器里跑。

```python
rep = geak.reproduce(result)  # 新开容器：15 个用例，每个配对测 30 对
metrics = rep.metrics()  # start_ms、median_ms、speedup、geak_speedup
rep.table()
```

起点 ÷ 最终不小于 {{ STAR2 }} 拿 ★2；你复测的加速比不低于 Director 报的 {{ Math.round(STAR3 * 100) }}% 拿 ★3。没跑 GEAK、或者复测时有用例算错，`metrics` 是空的，只算 ★1。

Director 已经验过一次，为什么还要复测？它在打上补丁的任务目录里跑任务自己的计时脚本：补丁要是连计时脚本也改了，GEAK 默认不拦（director.md 里冻结计时脚本的那一步要设 GEAK_FREEZE_HARNESS=1，默认关）。复测的计时是 hello_gpu 自己的，不在补丁里。

这一关的参考记录还没有：GEAK 在参考机器上跑官方示例的轮数、会话数、加速比、复测和花费，都是 [待实测]。

<LabCard />

导入通关码以后，LabCard 列出复测的数：speedup 是你复测的加速比，geak_speedup 是 Director 报的。

## 你现在能……

- 说出 GEAK 的一轮里谁做什么：大模型子 Agent 定方向、改、量、合、最后验收，Workflow 的代码定哪些算数、换不换、停不停
- 在容器里用小预算跑一次 GEAK，读懂它的运行：自报和重测差在哪，结论是规则推的还是 TechLead 写的，钱花在哪几段会话上
- 照源码写出 GEAK 一轮的收尾，用自己的协议复测它交出的版本，判断它的结论站不站得住

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：选一个 PyTorch 模型里的热点算子，人和 Agent 一起优化，用计数器给出瓶颈证据，换进模型以后用前向 A/B 证明收益。

- 回到基础：[{{ PREV.code }}「{{ PREV.title }}」](/trial/multi-agent/)讲编排器、假设台账和洞察黑板，这一关拿它和 GEAK 对照；[{{ TOOLS.code }}「{{ TOOLS.title }}」](/forge/agent-tools/)讲工具说明、守门和进程隔离；[{{ METHOD.code }}「{{ METHOD.title }}」](/trial/experiment-method/)讲几何平均和适用边界，GEAK 的加速比就是几何平均。
- 深入一层：<a :href="GEAK_REPO">GEAK 仓库</a>（{{ GEAK_REF }}）的 <a :href="KW_README">kernel_workflow README</a>、<a :href="KW_LANE">kernel_lane.js</a>、<a :href="VERIFY_MD">verify_engineer.md</a> 和 <a :href="DIRECTOR_MD">director.md</a>；AMD 的 <a :href="GEAK_V4">GEAK v4 介绍</a>。

<EvidenceCard kind="simulated">这一页没有实测数字。探索二照 GEAK {{ GEAK_REF }} 的 kernel_lane.js 在浏览器里推一次运行，派几个方向、启动哪些子 Agent 由源码的规则定，TechLead 怎么计划、每轮的结果是你选的假设；热身、探索三的加速比是编的示意值。默认值、行号和官方示例的形状出自 GEAK 的源码。GEAK 在真卡上跑官方示例的轮数、会话数、加速比、复测和花费还没有参考记录，写的是 [待实测]。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-11 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr12-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr12-hello__art {
  flex: none;
}

.tr12-hello__line {
  flex: 1 1 auto;
  max-width: 34em;
  margin: 10px 0 0;
  padding: 12px 18px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  border-top-left-radius: 4px;
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  font-size: 17px;
}

/* 简洁模式收起插画（01 第 4 节），台词照样留着。 */
.hg-shell.is-plain .tr12-hello__art {
  display: none;
}

.hg-shell.is-plain .tr12-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

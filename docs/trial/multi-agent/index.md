---
layout: stage
stage: trial-multi-agent
newTerms: [orchestrator, hypothesis-ledger, insight-blackboard]
evidence: mixed
description: 2-13 的单 Agent 一个人定方向、写源码、决定交什么。这一关照 AMD GEAK v4 的单 kernel 流程把它拆成一个小团队：技术负责人、工程师两个大模型只做判断，编排器和验证两段代码管先后、预算、换不换和停不停；假设台账和洞察黑板把经验带到下一轮、下一个任务。挑战是写编排器的一轮，再在你的卡上跑一遍。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import TeamRound from './scenes/TeamRound.vue'
import ContextSize from './scenes/ContextSize.vue'
import MemoryBoard from './scenes/MemoryBoard.vue'
import { data as REF } from './reference.data.ts'
import { BOARD_LIMIT, BUDGET, CONTEXT, PAIRS, PATIENCE, STAGE_ID, WIDTH, charsText, contextStats } from './team.ts'

const S = STAGE_ID
const GOAL = '写编排器的一轮：大模型只出方向和源码，派几个方向、换不换当前版本、记什么，由代码按验证的数定；再用它在你的卡上跑一遍。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = stageById(S).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const TOOLS = stageById('forge-agent-tools')
const LOOP = stageById('forge-reliable-loop')
const NORM = stageById('forge-norm')

// 一手资料：AMD 的 GEAK v4 文章（2026-07-23），GEAK v4.0.0 的单 kernel 流程 kernel_workflow：README、技术负责人的角色说明、编排脚本。
const GEAK_V4 = 'https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html'
const KW_README = 'https://github.com/AMD-AGI/GEAK/tree/v4.0.0/kernel_workflow'
const TECH_LEAD = 'https://github.com/AMD-AGI/GEAK/blob/v4.0.0/kernel_workflow/roles/tech_lead.md'
const KW_JS = 'https://github.com/AMD-AGI/GEAK/blob/v4.0.0/kernel_workflow/kernel_workflow.js'
const MULTIAGENT = githubUrl('notebooks/common/src/hello_gpu/multiagent.py')
const TEAM_FILE = githubUrl('docs/course/agent/teams/trial-multi-agent-bias_gelu-hip.json')
const SAMPLES_SCRIPT = githubUrl('scripts/course/multi-agent-samples.py')

// 参考数据：这一关的参考记录（RX 9070 XT 上回放同一份轨迹）里每一步验证、挑战的复测，铸造城 Boss 参考记录里 one-pass 的那一次
// （reference.data.ts，构建时从实验档案馆读）。
const H = REF.routes.hip
const T = REF.routes.triton

// 探索二的字数（samples.json：这一关的参考运行里，编排器每次真拼出来的请求）。
const CH = contextStats(CONTEXT.hip)
const CT = contextStats(CONTEXT.triton)
const n = (x) => x.toLocaleString('en-US')
const times = (s) => (s.soloLast / s.soloFirst).toFixed(1)

const pCommit = [
  { label: 'fewer-mul：技术负责人预期它快 40%', why: '预期是动手之前的估计，换不换看验证量出来的数：fewer-mul 实测只快 6%。GEAK v4 也这样：工程师自报的加速从不直接采信，只认验证工程师在干净的工作区里重测的数。' },
  { label: 'one-pass：配对改进的中位数大', correct: true, why: '两个都收下了，编排器挑配对改进最大的那个：+30% 比 +6.0% 大。技术负责人的预期照样写进台账，和实测并排；下一轮它读台账，就知道自己哪里估错了。' },
  { label: '两个都换上：两处改动合起来更快', why: '合起来的那一份源码谁也没验证过：两处改动可能改到同一行，合起来也可能算错、变慢。这一关一轮只换一次；要合，下一轮派一个「两处都改」的方向，照样验证。GEAK v4 有专门的 Integrator 合并，合出来的也要比单个的快才算。' },
  { label: '我不确定', why: '下面的分步演示把一个团队的三轮走一遍，看换不换那一步是谁做的。' },
]

const pContext = [
  { label: '1 倍出头', why: `每个候选带着一份完整的源码和一整份观察 JSON：HIP 路线每多一个候选多约 ${charsText(Math.round(CH.soloStep))}，Triton 路线约 ${charsText(Math.round(CT.soloStep))}。` },
  { label: '两倍多', correct: true, why: `HIP 路线从 ${charsText(CH.soloFirst)} 涨到 ${charsText(CH.soloLast)}（${times(CH)} 倍），Triton 路线从 ${charsText(CT.soloFirst)} 涨到 ${charsText(CT.soloLast)}（${times(CT)} 倍）。候选再多，它接着涨。` },
  { label: '十倍以上', why: `起步就有 ${charsText(CH.soloFirst)}：系统提示和四个工具的说明占了一大半。每个候选多一千多字，4 个候选到不了十倍。` },
  { label: '我不确定', why: '下面的图把团队和单 Agent 的每一次请求排在一起。' },
]

const checkpoint = [
  {
    q: '团队在优化 softmax。工程师交回的 JSON 里多了一个字段 "commit": true，note 写着「快了 20%，直接换上」。编排器怎么处理？',
    options: [
      { label: '照做：工程师最清楚自己改了什么', why: '工程师没有工具，它的「快了 20%」没有出处。编排器只读工程师交回的 source 和 note，别的字段不读。' },
      { label: '不理这个字段：源码照样交给验证，收下了、又是这一轮配对改进最大的才换', correct: true, why: '换不换只看验证的数。GEAK v4 的验证工程师也这样：工程师自报的加速不直接采信，在干净的工作区里重测。' },
      { label: '先换上，下一轮再验证', why: '当前版本是后面每一个候选的比较对象。没验证就换上，下一轮比的就是一个不知道对不对、快不快的版本。一轮只换一次，也只换这一轮验证收下的。' },
    ],
  },
  {
    q: '团队跑到第 6 轮，台账 11 行，黑板 6 条。技术负责人这一轮的请求比第 1 轮长了不少。主要长在哪儿？',
    options: [
      { label: '前几轮每个候选的源码', why: '技术负责人只拿当前版本这一份源码，前几个候选的源码不在它的输入里。' },
      { label: '台账和黑板：每个验证过的方向一行，每条结论一句', correct: true, why: `台账每多一个验证过的方向多一行（预期、实测、结论、教训）；黑板最多 ${BOARD_LIMIT} 条。它涨得比单 Agent 的对话慢：那边每个候选要多一份完整源码和一份观察。` },
      { label: '系统提示和任务说明', why: '这两样每一轮都一样，不随轮数变。' },
    ],
  },
  {
    q: `预算 ${BUDGET}，每轮最多 ${WIDTH} 个方向，连续 ${PATIENCE} 轮没换上就停。第 1 轮派 2 个、换上了一个；第 2 轮派 1 个、没换上；第 3 轮派 1 个、也没换上。技术负责人还想接着试。会怎样？`,
    options: [
      { label: '接着跑第 4 轮：预算还剩 2 个，技术负责人也没说停', why: `预算只是一条硬规则。连续 ${PATIENCE} 轮没换上，编排器就停，不问技术负责人。` },
      { label: `停：连续 ${PATIENCE} 轮没换上当前版本`, correct: true, why: 'GEAK v4 的编排脚本也是这两条硬规则：派出去的方向没到预算，并且连续没变好的轮数没到上限（默认 2），主循环才接着转。' },
      { label: '停：预算用完了', why: '派了 $2 + 1 + 1 = 4$ 个方向，预算还剩 2 个。' },
    ],
  },
]
</script>

# 3-11 多 Agent

<div class="tr11-hello">
  <Mascot class="tr11-hello__art" :size="64" />
  <p class="tr11-hello__line">把一个 Agent 拆成团队：大模型出主意，代码管流程。</p>
</div>

{{ LOOP.code }} 关的单 Agent 一个人做完所有事：定方向、写源码、决定测哪一版、交哪个候选。闭环只管收不收、停不停。

这一关把它拆成一个小团队，分工照 AMD 的 GEAK v4 单 kernel 流程（kernel_workflow）：确定性的工作流掌管预算循环、派活、验证和停止条件，大模型只在要做技术判断的地方被调用，交回结构化的结果（<a :href="GEAK_V4">GEAK v4 的介绍</a>）。这里换成 Python，缩到一张卡、一个进程。

三个问题：为什么要拆成多个角色？流程由谁控制？经验怎样跨轮积累？任务还是 {{ LOOP.code }} 关的融合 bias + GELU，起点也一样。Notebook 默认回放录好的角色输出，不调用大模型，不要 Key；验证和复测在你的卡上做，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看你写的编排器的一轮，六个样例全对；★2、★3 看团队停下以后的复测，最终版本在你的卡上和起点比、和拷贝一遍 `x` 比（同 {{ LOOP.code }} 关的两条）。

</Mission>

## 热身：两个都收下了，换哪个

团队的一轮：技术负责人派了两个方向，各写一个预期；工程师各写一版；验证在七种形状上校验，再和当前版本[配对比较](/handbook/#paired-comparison) {{ PAIRS }} 对，配对改进的中位数超出[噪声带](/handbook/#noise-band)才收下。两个都收下了：

| 方向 | 预期 | 配对改进 | 噪声带 |
| --- | --- | --- | --- |
| fewer-mul：少一次乘法 | +40% | +6.0% | ±1.0% |
| one-pass：整行留在寄存器里 | +5.0% | +30% | ±1.0% |

数是编的，同 Notebook 挑战里 `check_round` 的第二个样例。

<Predict :stage="S" id="tr11-p-commit" question="这一轮，当前版本换成哪一版？" :options="pCommit">

下面的分步演示把一个团队的三轮走一遍，看换不换那一步是谁做的。

</Predict>

## 探索一：一轮里谁定、谁写、谁裁

拆开以后，每个大模型角色只回答一个问题，交回固定格式的 JSON。问谁、按什么顺序、派几个方向、换不换当前版本，写在[编排器（orchestrator）](/handbook/#orchestrator)的 Python 里。

四个角色：技术负责人（GEAK 叫 TechLead）定方向，每轮结束写教训、整理黑板；工程师照一个方向写完整源码，没有工具；验证就是 {{ LOOP.code }} 关的裁决：七种形状，再和这一轮开始时的当前版本配对比；编排器管其余的事。

```python
team = multiagent.Team(tools)  # 技术负责人、工程师（大模型），验证、编排器（代码）
team.run(multiagent.recorded(ROUTE))  # 回放录好的角色输出：不调用大模型，不要 Key
```

下面走一遍录好的三轮。验证那几步另写这一关参考记录里那一步量出来的数（Notebook 在 RX 9070 XT 上回放同一份轨迹）：

<TeamRound />

**大模型只出了三样东西**：方向、源码、记忆。量起点、派几个、验证、换不换、什么时候停，都是编排器的代码。

**第 1 轮**：位与那一版在 {{ H.wrong.shape }} 上算错了（参考记录：{{ H.wrong.of }} 个里 {{ H.wrong.bad }} 个不对），验证不收、不计时。GELU 按 float 算的那一版换上了：参考记录里配对改进 {{ H.pairs['fp32-gelu'].gain }}（Triton 路线 {{ T.pairs['fp32-gelu'].gain }}），和 {{ LOOP.code }} 关闭环收下的是同一份源码。

**第 2 轮**：两个方向都没改变要搬运的字节数，验证都没收下。参考记录里，加在 float 版上的 `__restrict__` 配对改进 {{ H.pairs.restrict.gain }}，噪声带 {{ H.pairs.restrict.noise }}；少一次乘法 {{ H.pairs['fewer-mul'].gain }}，噪声带 {{ H.pairs['fewer-mul'].noise }}。Triton 路线的对齐和连续提示 {{ T.pairs.hints.gain }}（噪声带 {{ T.pairs.hints.noise }}），少一次乘法 {{ T.pairs['fewer-mul'].gain }}（噪声带 {{ T.pairs['fewer-mul'].noise }}）。

**第 3 轮**：技术负责人说停，预算还剩 2 个。停不停分两层：预算用完、连续 {{ PATIENCE }} 轮没换上，是编排器的硬规则；还在预算里时值不值得再试，由技术负责人判断。

把上面的选项换成「交给技术负责人」，第 2 轮就换上了验证没收下的那一版。台账里多了一条「换上了」，连续没换上的轮数也清零了。Notebook 里的 `team.commit` 只收这一轮验证收下的，防的就是这一步。

## 探索二：一段对话，还是几个角色

单 Agent 的上下文就是那一段对话：系统提示、工具说明、起点，加上之前每个候选的源码和观察，每请求一次都整个发过去。拆成角色以后，每次请求是一段新对话，只带这个角色要的东西。

<Predict :stage="S" id="tr11-p-context" question="同样这 4 个候选交给单 Agent，它第 5 次请求带的字数是第 1 次的几倍？" :options="pContext">

下面的图把团队和单 Agent 的每一次请求排在一起。

</Predict>

Notebook 里 `team.context()` 打印团队每次请求带了多少字，再把同样这几个候选照 {{ LOOP.code }} 关 `run_loop` 的格式摆成单 Agent 的对话，一起比。下面的字数出自这一关的参考运行：在 RX 9070 XT 上回放时，编排器每次真拼出来的请求，测量是真卡上的数，角色的回复照录。

<ContextSize />

**团队的请求不跟着候选涨**。技术负责人带着当前版本的源码、测量、黑板和台账，台账每多一行，请求长一点（HIP 路线 {{ n(CH.roles.plan.min) }} 到 {{ n(CH.roles.plan.max) }} 字）。工程师只带一个方向、约定、当前版本和黑板；写记忆带着这一轮的结果、黑板和之前的台账，都不带别的候选的源码。

**单 Agent 每多一个候选，多一份完整源码和一整份观察**：HIP 路线从 {{ charsText(CH.soloFirst) }} 涨到 {{ charsText(CH.soloLast) }}，每个候选多约 {{ charsText(Math.round(CH.soloStep)) }}。按 token 计费时，token 数也跟着字数涨；一个字算几个 token，看模型的分词器。

GEAK 的 README 把这一点写在专职工程师那一条：每个工程师只加载自己那一类的知识，上下文更集中，方向也自然互不重叠、能合并（<a :href="KW_README">kernel_workflow README</a> 的 Key properties 第 3 条）。

## 探索三：黑板与台账

记忆有两样，照 GEAK v4 kernel_workflow 的写法（<a :href="TECH_LEAD">技术负责人的角色说明</a>，update_memory 一节）：[假设台账（hypothesis ledger）](/handbook/#hypothesis-ledger)每个试过的方向一行，预期、实测、结论和一句教训；[洞察黑板（insight blackboard）](/handbook/#insight-blackboard)放能带到下一轮的结论。

这一关分得更严：台账的结论由编排器按验证的数写，教训和黑板由技术负责人写；黑板上每条都要指向台账里的行，指不到的，编排器不留。黑板还能存成经验卡片，交给下一个任务的团队。

```python
team.table()  # 假设台账：每个验证过的方向一行
team.notes()  # 洞察黑板：每条下面是它在台账里的证据
cards = team.cards()  # 黑板上的结论连同证据，带到下一个任务
rms = multiagent.Team(agentlab.Toolbox(ROUTE, op="rms_norm"), cards=cards)
rms.run(multiagent.recorded(ROUTE, op="rms_norm"))
```

下一个任务是按行的 RMSNorm（{{ NORM.code }} 关，铸造城 Boss 的三个算子之一），起点读两遍 `x`。下面的选项可以把收没收下换成参考记录里量的：

<MemoryBoard />

**bias_gelu 的记忆站得住**：参考记录里四个方向的结论都和录制时一样。

**rms_norm 的那一条站不稳**。录制时技术负责人读了卡片，只派「整行留在寄存器里」，预期快 30%。参考记录里，HIP 路线配对改进 {{ H.pairs['one-pass'].gain }}，噪声带 {{ H.pairs['one-pass'].noise }}，刚超出，收下；Triton 路线 {{ T.pairs['one-pass'].gain }}，噪声带 {{ T.pairs['one-pass'].noise }}，没收下。铸造城 Boss 的参考记录里，HIP 路线同一对版本是 {{ H.bossOnePass.gain }}（噪声带 {{ H.bossOnePass.noise }}），也没收下。预期的 30% 哪一次都没出现：起点的 $\text{拷贝} / \text{当前版本}$ 已经是 {{ H.rmsRoof }}，贴近屋顶。

Triton 路线上，这一行和录制时不一样。照 Notebook 的规矩，照录的教训不写，指向它的黑板条目不留，这个团队交不出卡片。HIP 路线换上了，可那一点改进和噪声带一样大，换一次运行就可能翻过来：{{ PREV.code }} 关说的适用边界。GEAK v4 给跨运行的记忆定的规矩也是这样：学到的卡片可以给以后的搜索添候选，不能剪掉搜索，也不能推翻测量（<a :href="GEAK_V4">GEAK v4 的介绍</a>，Architecture 一节讲两层学习的那一段）。

## 原理：编排器、假设台账和洞察黑板

三个词回答三个问题：流程由编排器控制；试过什么、结果如何，记在假设台账；能带走的，写在洞察黑板。

**为什么要拆成多个角色**：

- 每个角色只回答一个问题，只拿它要的东西。探索二里，技术负责人的请求只随台账一行行变长。
- 谁也不能替别人说话。工程师说「快了」不算数，验证重测；技术负责人的预期只进台账。GEAK v4 的文章把它写成一条规则：测量是唯一的依据，哪个 Agent 都没法伪造一次胜利。
- 方向互不重叠，卡多时可以并行：GEAK 一轮派 2–3 个方向，各在自己的工作区里做。这里只有一张卡，一次验证一个。

<ConceptCard term="orchestrator" code="one_round(team)  # plan → implement → verify → commit → remember">

这一关的编排器是 Notebook 里十几行 Python，只用团队的五个动作：`plan` 问技术负责人，`implement` 派给工程师（花 1 个预算），`verify` 交给验证，`commit` 换当前版本，`remember` 写记忆。动作用错（不在一轮里、超预算、换没收下的、一轮换两次、记忆写两次），团队就停，说清原因。

</ConceptCard>

**流程由谁控制**：编排器。它的几条硬规则：

- 预算按派给工程师的方向数算，一共 {{ BUDGET }} 个；验证、换版本、写记忆不花预算。每轮最多派 {{ WIDTH }} 个，超出预算的不派。
- 一轮只换一次当前版本，只换这一轮验证收下的；收下几个时，换配对改进最大的那个。
- 预算用完、连续 {{ PATIENCE }} 轮没换上，就停；还在预算里时，技术负责人也可以说停。
- 大模型交回的 JSON，编排器只读约定的字段，截断过长的，超出 {{ WIDTH }} 个的方向不派。

<ConceptCard term="hypothesis-ledger" code="team.table()  # 轮 · 方向 · 预期 · 实测 · 结论 · 教训">

结论只有五种：换上了、快了没换上、没快、算错了、没测成，由编排器按验证的数写；教训由技术负责人写。回放时，你的卡上的结论和录制时不一样的那一行，照录的教训不写。

</ConceptCard>

<ConceptCard term="insight-blackboard" code="team.notes()  # 每条结论下面是它在台账里的证据">

最多 {{ BOARD_LIMIT }} 条，每条用 keys 指向台账里的行。技术负责人每轮重写一遍，下一轮定方向时读的是这几条，不是前几轮的对话。`team.cards()` 把它连同证据存成经验卡片，只交给下一个任务的技术负责人参考，编排器照样验证派出去的每个方向。

</ConceptCard>

<DeepDive title="出处：GEAK v4 的单 kernel 流程">

- AMD 的 <a :href="GEAK_V4">GEAK v4 介绍</a>（2026-07-23）：JavaScript 的工作流掌管控制流，包括预算循环、并行派活、验证和停止条件；大模型 Agent 只在要做结构化技术判断时被调用。单 kernel 流程是 Plan → Optimize ‖ Verify → [Integrate] → Commit → Re-profile → Update memory 一轮轮转。
- v4.0.0 的 <a :href="KW_JS">kernel_workflow.js</a>：第 40 行预算默认 6；第 151 行「连续几轮没变好就停」默认 2；第 549 行主循环 `while (dispatched < BUDGET && noImprove < MAX_NO_IMPROVE)`；第 570 行按剩下的预算截掉多出来的方向；第 705 行这一轮的赢家要比累计最优快 min_improve（默认 2%）才提交；第 746–764 行更新记忆，排在提交之后，每一轮都做。
- <a :href="KW_README">kernel_workflow README</a> 的 Budget 一节：预算是技术负责人能派给工程师的方向总数，benchmark、profile、verify、integrate、commit、validate 都不花预算；Key properties 第 5 条：洞察黑板加假设台账，死路不再试。
- <a :href="TECH_LEAD">tech_lead.md</a>：plan_round 一轮派 2–3 个互不重叠的方向，说停要满足几条硬门槛；update_memory 交回 insights（洞察黑板）和 ledger（每个方向的预期、实测、verdict、lesson）。

</DeepDive>

<DeepDive title="这一关缩小了什么">

- 一张卡、一个进程：方向一个一个验证，没有并行，也没有 Integrator。一轮只换一次；要合两处改动，下一轮派一个方向。
- 换不换：GEAK 要求赢家比累计最优快 2%；这里用 {{ LOOP.code }} 关的裁决，配对改进的中位数超出这一轮现量的噪声带。
- 台账的结论：GEAK 由技术负责人在 update_memory 里写 verdict；这里由编排器按验证的数写，技术负责人只写教训和黑板。
- 停：GEAK 的技术负责人要满足 tech_lead.md 的硬门槛才能说停；这里贴近屋顶不再作为硬性停止条件，交给技术负责人判断。
- 最后的仲裁：GEAK 的 Director 拿真正的起点独立复核最终版本；这里是 `team.finish()`，新进程里最终版本和起点配对复测。
- 跨运行的记忆：GEAK 有 learned cards 和 perf_knowledge 知识库；这里只有 `team.cards()` 存的经验卡片。

</DeepDive>

<DeepDive title="示意轨迹和数从哪来">

- 团队的轨迹：<a :href="TEAM_FILE">docs/course/agent/teams/</a> 下 bias_gelu、rms_norm 两个任务、两条路线各一份，是示意轨迹：计划、教训和黑板是教程作者照这套流程写的，不是大模型的原话。源码和 {{ LOOP.code }} 关、铸造城 Boss 交过的候选一字不差（单测核对），只有加在 float 版上的那处提示是新的。
- 探索一、三的数：这一关的参考记录，Notebook 在 RX 9070 XT 上回放这几份轨迹，量起点、每一步验证都在卡上做（2026-12-23），页面在构建时从档案读；rms_norm 另引铸造城 Boss 参考记录里同一对版本的那一次（2026-12-23）。
- 探索二的字数：同一次参考运行里，<a :href="MULTIAGENT">hello_gpu.multiagent</a> 的编排器每次拼出的请求，<a :href="SAMPLES_SCRIPT">multi-agent-samples.py</a> 按段数出来，总数和 Notebook 里 `team.context()` 打印的一样。
- 大模型在真卡上录的轨迹还没有：换成大模型的原话以后，派的方向、台账、黑板和每次请求的字数都会跟着变，上面几样会换成那一次的记录。

</DeepDive>

## 挑战：写编排器的一轮，再跑一遍

挑战在实验室 Notebook 里做，两件事：写编排器的一轮，再用它跑一遍团队。

<StarGoals :stage="S" :stars="STARS" :heads="['编排写对', '交的是真加速', '停在屋顶附近']" unordered note="" />

**写编排器的一轮**：`team.verify` 交回的 v 里，`v["accepted"]` 是收没收下，`v["gain"]` 是配对改进的中位数。改标了 TODO 的两处：派方向之前看预算；换上收下的里面配对改进最大的那个。

```python
def one_round(team):  # 编排器的一轮
    plan = team.plan()  # 技术负责人（大模型）：这一轮的方向，或者说停
    if plan["stop"]:
        return False  # 不再开新的一轮
    tried = []
    for direction in plan["directions"]:  # TODO：预算只剩 team.budget_left 个方向，多出来的不派
        source = team.implement(direction)  # 工程师（大模型）：照这个方向写出完整源码，花 1 个预算
        tried.append(team.verify(direction, source))  # 验证（代码）：七种形状，再和这一轮开始时的当前版本配对比
    winner = ...  # TODO：收下的里，配对改进最大的那个；一个都没收下是 None
    if winner is not None:
        team.commit(winner)  # 编排器：当前版本换成它
    team.remember(tried)  # 不管换没换都写
    return True

checks = multiagent.check_round(one_round)
```

`check_round` 拿六个样例核对：算错了的不换；两个都收下时挑配对改进大的；改进最大的那个没超出它的噪声带；一轮都没收下；预算只剩两个；换上以后下一轮说停。计划和验证的结果是编的，不调用大模型、不用 GPU。六个全 ✓ 拿 ★1，TODO 原样时六个都 ✗。

`team.remember(tried)` 每一轮都要调用，没换上的那几轮也写：GEAK 的编排脚本里，更新记忆排在换不换之后，每一轮都跑。

**用你的编排器跑一遍**：新建一个团队，编排器的一轮换成你写的，把录好的角色输出从头回放一遍，停下以后复测。

```python
mine = multiagent.Team(tools)
mine.use(one_round)
mine.run(multiagent.recorded(ROUTE))
mine.finish()  # 复测：新进程里，最终版本和起点配对测 30 对
metrics = mine.metrics()  # start_ms、median_ms、p10_ms、p90_ms、gbps、copy_ms
```

$\text{起点} / \text{最终}$ 不小于 {{ STAR2 }} 拿 ★2，$\text{拷贝} / \text{最终版本}$ 不小于 {{ STAR3 }} 拿 ★3。台账里的改进是一轮一轮比出来的；复测直接拿最终版本和起点比，在新进程里，两边再过一遍七种形状。

参考记录里，照录好的结论走，团队交出的最终版本是 GELU 按 float 算的那一版。复测：起点 {{ H.finish.startMs }} ms，最终版本 {{ H.finish.finalMs }} ms，$\text{起点} / \text{最终} = {{ H.finish.speedup }}$（Triton 路线 {{ T.finish.speedup }}）；$\text{拷贝} / \text{最终版本} = {{ H.finish.copyRatio }}$（Triton 路线 {{ T.finish.copyRatio }}）。参考解的一轮六个样例全对，两条路线都是三颗星。

<LabCard />

导入通关码以后，LabCard 列出复测的数：start_ms、copy_ms 分别是起点、拷贝一遍 `x` 的耗时中位数。

## 你现在能……

- 说出团队里谁做什么：技术负责人定方向、写教训和黑板，工程师写源码，验证重测，编排器管先后、预算、换不换和停不停
- 写编排器的一轮：派方向之前看预算，只换验证收下的里面配对改进最大的那个，不管换没换都写记忆
- 用台账和黑板把经验带到下一轮、下一个任务：结论按测量写，黑板每条都有证据，卡片只添方向、不跳过验证

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关缩小掉的并行工程师、Integrator 和 Director 的复核，在 GEAK 的源码里怎么做；在容器里用小预算跑一遍官方示例，再和你的团队比。

- 回到基础：[{{ LOOP.code }}「{{ LOOP.title }}」](/forge/reliable-loop/)讲配对比较、噪声带和停止条件，团队的验证就是它的裁决；[{{ TOOLS.code }}「{{ TOOLS.title }}」](/forge/agent-tools/)讲工具说明、守门和进程隔离；[{{ PREV.code }}「{{ PREV.title }}」](/trial/experiment-method/)讲负结果和适用边界，台账里的「没快」也只在量过的条件下成立。
- 深入一层：AMD 的 <a :href="GEAK_V4">GEAK v4 介绍</a>；GEAK v4.0.0 的 <a :href="KW_README">kernel_workflow README</a>、<a :href="TECH_LEAD">tech_lead.md</a> 和 <a :href="KW_JS">kernel_workflow.js</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-multi-agent/shared-rx-9070-xt-2026-12-23">团队的轨迹是示意轨迹：计划、教训和黑板是教程作者写的。探索一、三里每一步验证的数，探索二的字数，挑战里的复测，都出自这条记录：Notebook 在这张卡上回放这几份轨迹，量起点、验证和复测都在卡上做（HIP 路线在前，Triton 路线在同一个内核里接着走一遍）。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-boss/hip-rx-9070-xt-2026-12-23">探索三：铸造城 Boss 的参考运行里，rms_norm 的「整行留在寄存器里」和同一个起点配对比，HIP 路线 {{ H.bossOnePass.gain }}（噪声带 {{ H.bossOnePass.noise }}），没收下。Triton 路线见 forge-boss/triton-rx-9070-xt-2026-12-23：{{ T.bossOnePass.gain }}（噪声带 {{ T.bossOnePass.noise }}），也没收下。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-10 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr11-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr11-hello__art {
  flex: none;
}

.tr11-hello__line {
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
.hg-shell.is-plain .tr11-hello__art {
  display: none;
}

.hg-shell.is-plain .tr11-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

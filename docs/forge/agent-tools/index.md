---
layout: stage
stage: forge-agent-tools
newTerms: [tool-schema, gating, process-isolation]
evidence: mixed
description: Agent 看不到报错的整页日志，也看不到你画的图，只读得到工具交回的那一份 JSON。这一关把编译、校验、计时、分析封装成四个工具：只收源码，失败时交回停在哪一步、为什么、在哪，没过校验就不给耗时；再回放一段 Agent 照着这些反馈把融合 bias + GELU 改对的轨迹，最后补上分析工具。
---

<script setup>
import { withBase } from 'vitepress'
import { isPublished, neighborsOf, stageById, stageHref } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import ToolCall from './scenes/ToolCall.vue'
import FaultReport from './scenes/FaultReport.vue'
import AgentReplay from './scenes/AgentReplay.vue'
import { CHECK_SHAPES, GUARD_ELEMENTS, NEAR_ROOF, STAGE_ID, STEP_TIMEOUTS, TIMING_SHAPE, TRACES } from './toolbox.ts'

const S = STAGE_ID
// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const TIMING = stageById('forge-trusted-timing')
const FUSION = stageById('forge-fusion')
// 新手村 1-13 上线了（draft / ready）才链接过去，还是占位页时只写名字。
const MEET = stageById('novice-meet-agent')
const MEET_OPEN = isPublished(MEET)
const MEET_HREF = withBase(stageHref(MEET))
const AGENTLAB = githubUrl('notebooks/common/src/hello_gpu/agentlab.py')

const GOAL = '把分析工具补进 Agent 的工具箱，再在你的卡上量 Agent 交的那一版融合 bias + GELU：分析写对，比 torch 的分步写法快，贴近拷贝的速度。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

const SHAPES = CHECK_SHAPES.length
const STEPS = TRACES.hip.steps.length

const pGate = [
  { label: '耗时：计时的那个形状上它算得对', why: '计时只看一个形状，越界的毛病出在 3×1000 上。先给了耗时，Agent 会把这一版当成能用的，接着在它上面改。' },
  { label: '校验的失败：没过校验就不计时，交回 3×1000 上越界写的位置', correct: true, why: 'bench 先跑校验：七种形状里有一种没过，就停在校验，交回校验的观察，不计时。这一关管这个叫守门。' },
  { label: '耗时，再附一句「校验没过」', why: '有了数，Agent 就会拿它比快慢、写进报告。算错的 kernel 测得再快也不能用：只交回失败，它才会先去修。' },
  { label: '我不确定', why: '不确定也没关系，探索一会把四个工具逐个调用一遍，看 bench 碰上过不了校验的源码会怎样。' },
]

const checkpoint = [
  {
    q: '假设你给工具箱加第五个工具 profile：编译以后，交回这一版 kernel 每个线程用了几个寄存器。Agent 交来的源码编译不过，profile 该交回什么？',
    options: [
      { label: '寄存器数写 0：没编译出来，就是没用寄存器', why: '0 是一个能拿来比的数，Agent 会以为这一版特别省寄存器。没跑出来的数，不能编一个交回去。' },
      { label: '编译的失败：stage 是 compile，带上行号和那一行代码', correct: true, why: 'profile 先跑编译，没过就停，交回编译的观察：和 bench 先跑校验一样。Agent 照行号改完，再调用 profile。' },
      { label: '只写一句「profile 失败」', why: 'Agent 分不清是编译没过，还是 profile 自己出了错，只能再试一次或者乱改。交回前一步的失败，原因和位置都在里面。' },
    ],
  },
  {
    q: '假设 Agent 交的一版读 `x` 读出去太远，GPU 报了访存错误，运行候选的进程直接退出了。Agent 拿到什么？',
    options: [
      { label: '什么也拿不到：Notebook 跟着崩了，Agent 也停了', why: '候选在单独的进程里运行。那个进程退出了，Notebook 和 Agent 所在的进程照常运行。' },
      { label: '一份 reason 是 crashed 的观察：停在哪一步、退出码、日志最后几行', correct: true, why: '工具箱发现子进程没交回结果就退出了，按它退出时在哪一步写 stage，再附上退出码和日志最后 8 行。Agent 照样能读，接着改。' },
      { label: '一份 wrong_value 的观察：结果不对', why: '进程没交回结果，工具不知道算出了什么，没法和参考答案比。说成算错，Agent 会去改算式，找错了地方。' },
    ],
  },
  {
    q: 'analyze 交回 vs_torch 2.1、vs_copy 0.97、near_roof 为 true。Agent 想接着把 erf 换成查表，少算几次。值得吗？',
    options: [
      { label: '值得：vs_torch 还能再大', why: 'vs_copy 是 0.97：这一版和拷贝一遍 `x` 差不多快了。拷贝不做计算，少算几次也快不过它。' },
      { label: '不值得：已经贴近拷贝的速度，这个算子归带宽管', correct: true, why: '它读 `x`、bias，写 `out`，搬的字节和拷贝差不多，时间花在搬数据上。就算追平拷贝，也只快 3%（$1 / 0.97 \\approx 1.03$）。' },
      { label: '先把 near_roof 的门槛从 0.8 提到 0.99，再接着改', why: '门槛改高，变的只是「近不近屋顶」的说法，速度一点没变。贴近屋顶就该停，下一关讲 Agent 怎么判断该停。' },
    ],
  },
]
</script>

# 2-12 Agent 的工具箱

<div class="at-hello">
  <Mascot class="at-hello__art" :size="64" />
  <p class="at-hello__line">Agent 只看得到工具交回的那几行。</p>
</div>

{{ PREV.code }} 关你亲手注册、校验、计时。这一关把编译、校验、计时、分析做成四个工具，交给 Agent 调用：它交源码，工具在真卡上跑，交回一份 JSON。

Agent 看不到整页的报错日志，也看不到你画的图，只读得到工具交回的观察：[ReAct 循环](/handbook/#react-loop)里的那一环。工具怎么封装，决定了它失败时知道多少、下一步改得对不对。

任务沿用 {{ FUSION.code }} 关的融合 bias + GELU。两条路线共用这一关：Agent 改的是你这条路线的源码，HIP 路线是一个 kernel，Triton 路线是一段带启动函数的 Python。要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了；没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看你写的分析工具，六个样例全对；★2、★3 量 Agent 交上来的那一版，在你的卡上和 torch 的分步写法比、和拷贝一遍 `x` 比。

</Mission>

## 热身：没过校验，给不给耗时

Agent 交来一版融合 bias + GELU，漏了边界检查。计时用的 {{ TIMING_SHAPE }} 正好凑成整组，这一版在它上面算得对；在 3×1000 上，它写到了输出外面。

<Predict :stage="S" id="at-p-gate" question="Agent 调用 bench，想知道这一版有多快。工具箱该交回什么？" :options="pGate">

探索一会把四个工具逐个调用一遍。

</Predict>

## 探索一：逐个调用工具

工具箱只有四个工具：compile、check、bench、analyze。每个只收一个参数 source，也就是完整的源码；形状、参考答案、误差、计时的数据都定在工具箱里，Agent 改不了。

Notebook 先建工具箱，再打印它：任务、源码的约定、每个工具做什么、失败时交回什么。这段说明写成 JSON Schema 交给大模型，就是它的[工具说明](/handbook/#tool-schema)（tool schema）。

```python
tools = agentlab.Toolbox(ROUTE)  # ROUTE 是 "hip" 或 "triton"：Agent 改哪条路线的源码
tools.check(tools.start)         # 和 Agent 调用 check 一样：交源码，拿回一份观察
```

起点是 {{ FUSION.code }} 关「动手」里的加偏置 kernel，入口改名叫 bias_gelu，还没有 GELU。换一换工具和参数：

<ToolCall />

工具按编译、校验、计时的顺序跑，后面的工具先跑前面的步骤。起点过不了校验，bench 和 analyze 交回的都是校验的失败，没有耗时；多传一个 shapes，工具一步也不跑。

## 探索二：失败时拿到什么

失败的观察要说清三件事：停在哪一步（stage），为什么（reason），在哪（行号，或者出错的形状和元素）。Agent 照这几项，就找得到要改的那一行。

Notebook 准备了三份源码，各有一处毛病：编译不过；没有边界检查；偏置没取模（{{ FUSION.code }} 关讲过的那个错）。三份都交给 check，再换一种返回方式，看 Agent 能拿到多少：

<FaultReport />

只交回 ok，三种毛病看起来一模一样。原始输出只在出了异常时才有：越界写、算错，kernel 照样跑完，什么也不报。工具主动去查，护栏和参考答案才把它们变成带位置的观察。

Notebook 用 `agentlab.table(seen)` 把三份观察并排列出来，用 `tools.raw(seen["编译不过"])` 对照报错原文。

## 探索三：让 Agent 来改

Agent 每一步只改一处，改哪里全看上一步的观察。下面这段轨迹从起点出发，{{ STEPS }} 步交出算对的版本。

现在是示意轨迹：思考是教程作者照工具的观察写的，每一步的源码都用这套工具跑过。参考记录（RX 9070 XT）里，两条路线都在真卡上回放了这段轨迹，每一步的观察和录制时一样。以后会换成大模型在真卡上的录制。

<AgentReplay />

第 1 步的 wrong_value 让它补上 GELU。第 2 步的 compile_error 指到那一行（HIP 第 3 行、Triton 第 11 行），它改成照公式自己算。第 3 步 out_of_bounds 的 `"after": 72`，让它想起漏掉的边界检查。

收尾时它说：bench 只给了耗时，不知道比 torch 快多少、离拷贝还差多少。挑战里你要补的分析工具，回答的就是这两个问题。

Notebook 里是 `run = agentlab.replay(tools)`：思考照录，工具在你的卡上重新调用一遍；哪一步的观察和录制时不一样，会标出来。

## 原理：工具箱替 Agent 守住三件事

把编译、校验、计时、分析交给 Agent，工具箱要守住三件事：Agent 只交源码，改不了评测的条件；失败时交回带位置的原因；没过校验的源码，后面的步骤不给它出数。

**接口要窄**：四个工具的参数都只有 source。{{ SHAPES }} 种形状、参考答案 `F.gelu(x + bias)`、FP32 的默认误差、计时的数据和次数，都在建工具箱时定死。每一版源码都在同样的条件下测，测出来的数才能比。

<ConceptCard term="tool-schema" code='"parameters": {"required": ["source"], "additionalProperties": false}'>

这一关有四份说明：compile、check、bench、analyze，参数都只有 source。说明里写着失败时 stage、reason 会是哪几种；Notebook 打印的工具箱，列的就是这几份说明。

</ConceptCard>

**观察要能定位**：失败的观察都有 stage、reason 和一句 message，再加指出位置的字段。Agent 照这张表读：

| stage | reason | 指出位置的字段 | Agent 下一步 |
| --- | --- | --- | --- |
| call | bad_arguments、unknown_tool | — | 照工具说明重新调用 |
| compile | compile_error、syntax、signature、load_error、missing_entry | line、column、code、error | 改那一行；signature 对照约定的签名 |
| check | wrong_value、not_finite | shape、passed、index、row、col、expected、got | 从第一个错的元素倒推哪一行算错了 |
| check | out_of_bounds、unwritten | shape、before、after、first、last、missing | 查边界检查，查结果写没写进 `out` |
| check | exception | shape、line、error | 看那一行为什么在这个形状上出错 |
| 任何一步 | crashed、timeout | exit_code、log、limit_s | 查越界读写、死循环 |
| 任何一步 | environment | — | 不是源码的错，先修环境 |

bench、analyze 先跑校验，没过校验时交回的就是上面 check 那几行。

**守门**：后面的工具先跑前面的步骤，前一步没过就停，交回前一步的失败。算错的 kernel 测得再快也不能用；先给了数，Agent 就会拿它比快慢。

<ConceptCard term="gating" code="tools.bench(tools.start)  # 交回的是校验的失败">

这一关有两道门：bench、analyze 先跑 {{ SHAPES }} 种形状的校验，没过就停；bench 计时以后再算一遍、再对一遍，只在大数据上出错的候选也停在这里。

</ConceptCard>

**硬件落点**：工具在你的卡上运行，坏的候选也在你的卡上出事。编译用这张卡的编译器：HIP 路线编成一个 PyTorch 扩展，Triton 路线第一次启动时，由 Triton 的 AMD 后端编译。校验在卡上算，输出前后各留 {{ GUARD_ELEMENTS }} 个元素的护栏，越界写落在护栏里才数得出来；计时用 {{ TIMING.code }} 关的 GPU 事件。

读写越界太远，GPU 可能报访存错误，进程直接退出；循环写错了，kernel 会一直占着 GPU。这些也要变成观察交回去，Agent 才能接着改。办法是每次调用都开一个新进程：

<ConceptCard term="process-isolation" code="python -m hello_gpu.agentlab --worker <调用目录>">

进程没交回结果就退出了，交回 crashed、退出码和日志最后 8 行；一步超过时限（编译 {{ STEP_TIMEOUTS.compile }} 秒、校验 {{ STEP_TIMEOUTS.check }} 秒、计时 {{ STEP_TIMEOUTS.bench }} 秒），结束整个进程组，交回 timeout。

</ConceptCard>

<DeepDive title="出处：工具箱的几个约定">

- 工具箱在 hello_gpu 的 <a :href="AGENTLAB">agentlab.py</a>：`Toolbox` 的四个工具都只经过 `call(name, arguments)` 这一个入口，工具名不认识交回 unknown_tool，参数不是只有 source 交回 bad_arguments。
- 每次调用在调用目录里写下请求，用 `python -m hello_gpu.agentlab --worker <调用目录>` 起一个新进程；每进入一步，先把步骤名写进 stage.txt，工具箱按步骤计时、判超时。进程崩了、超时了，Notebook 和 Agent 都不受影响。
- 工具自己没能运行（看不到 GPU、没装编译器），交回 environment，message 写明不是源码的错，Agent 不会去改一份本来没毛病的源码。
- 新进程是为了实验条件一致、坏候选伤不到调用它的进程，不是操作系统级的沙箱：候选的代码有当前用户的全部权限。
- 越界读写在真卡上是落进护栏，还是让进程崩溃，看越界多远。参考记录（RX 9070 XT）里，没有边界检查的那一版只多写了 72 个位置，落在护栏里：两条路线都交回 out_of_bounds，进程没有崩。

</DeepDive>

<DeepDive title="计时以后为什么还要再对一遍">

- {{ SHAPES }} 种形状里最大的是 64×4096，26 万多个元素。只在大数据上出错的候选，校验全过。
- bench 计时用的是 {{ TIMING_SHAPE }}。计时以后，工具箱把护栏和输出重新填满，再算一遍、再对一遍：计时时偷懒不算的、只在大数据上算错的，都停在计时这一步，交回的观察里 message 以「计时以后再算一遍」开头。
- Notebook 的练习 2 拿一个这样的候选试一试：它停在哪一步，第一个出错的是第几个元素。

</DeepDive>

<DeepDive title="接上真的大模型">

- `tools.schemas()` 把四个工具写成 OpenAI 兼容接口的工具说明：名字、说明，参数的 JSON Schema 只有 source，`additionalProperties` 是 false（[OpenAI 的 function calling 文档](https://platform.openai.com/docs/guides/function-calling)）。
- `agentlab.run_agent(tools, base_url=…, model=…)` 用 Python 标准库请求 chat completions，默认最多请求 12 次。Key 从参数、环境变量 HELLO_GPU_API_KEY 或现场输入来，只发给 base_url，不打印、不写进轨迹。
- 跑完 `save("my-run.json")`，存成和示意轨迹同一个格式（version 1），以后 `agentlab.replay(tools, "my-run.json")` 不请求大模型也能再看一遍。这个页面上的控制台读的也是这个格式。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做，两件事：写分析工具，再用它量一量 Agent 交的 kernel。

<StarGoals :stage="S" :stars="STARS" :heads="['工具写对', '比分步写法快', '贴近屋顶']" unordered note="" />

**写分析工具**：bench 只给耗时，Agent 不知道这个数算快还是慢。`tools.measure(source)` 先过校验，再在同一个进程里量三个数：这一版的 median_ms、torch 分步写法 `F.gelu(x + bias)` 的 torch_ms、拷贝一遍 `x` 的 copy_ms。

拷贝读一遍、写一遍，搬的字节和这个算子差不多，又不做计算，是它能追的上限（{{ FUSION.code }} 关的 ★3 也拿它比）。vs_copy 到 {{ NEAR_ROOF }} 算贴近屋顶。

你写的 analyze 把测量结果变成 Agent 能照着做的结论，改标了 TODO 的两处：

```python
def analyze(m):  # m：tools.measure 交回的观察
    if not m["ok"]:
        return ...  # TODO：没量出数，把 m 原样交回，不做分析
    vs_copy = ...  # TODO：拷贝的耗时 m["copy_ms"] ÷ 这一版的耗时 m["median_ms"]
    return {"ok": True, "tool": "analyze", "median_ms": m["median_ms"],
            "vs_torch": m["torch_ms"] / m["median_ms"],  # 大于 1：比 torch 的分步写法快
            "vs_copy": vs_copy, "near_roof": vs_copy >= 0.8}  # 到 0.8 算贴近屋顶

checks = agentlab.check_analyze(analyze)
```

失败原样交回，也是守门：Agent 才看得到停在哪一步、为什么。`check_analyze` 拿六个样例核对：两个没量出数的要原样交回，四个量出数的要和工具箱自带的分析一致。六个全 ✓ 拿 ★1，TODO 没改时六个都 ✗。

**量一量 Agent 交的 kernel**：`tools.use(analyze)` 把你的函数装进工具箱，再分析探索三里 Agent 交的那一版。

```python
tools.use(analyze)
tools.analyze(run.final)
metrics = tools.metrics()  # median_ms、p10_ms、p90_ms、gbps、torch_ms、copy_ms
```

vs_torch 不小于 1.5 拿 ★2，vs_copy 不小于 {{ NEAR_ROOF }} 拿 ★3。这两颗星看的是 Agent 交的那一版在你的卡上多快。参考记录（RX 9070 XT）里，它比 torch 的分步写法快：vs_torch 1.99（HIP）、1.96（Triton），分步写法把中间结果写回显存再读回来，多搬了一倍字节；vs_copy 是 1.03、1.02，比拷贝一遍 `x` 还快一点。拷贝用的是 PyTorch 的 copy_，它是追的目标，不是上限。你也可以自己改一版，或者用自己的大模型交别的版本（练习 1）。

<LabCard />

导入通关码以后，LabCard 列出这次测量的数：torch_ms、copy_ms 分别是 torch 分步写法、拷贝一遍 `x` 的耗时中位数。

## 你现在能……

- 说出给 Agent 的工具为什么只收源码：形状、参考答案、计时的条件定在工具箱里，Agent 改不了
- 读一份失败的观察，说出它停在哪一步、为什么、在哪，并据此找到要改的那一行
- 给工具守门：没过校验不计时、不分析，候选崩了、卡住了也交回带原因的观察

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：工具交回的耗时每次都有出入。下一关让 Agent 管理一串候选：配对比较，快出噪声的范围才收下，贴近屋顶就停。

- 回到基础：<template v-if="MEET_OPEN">新手村的 <a :href="MEET_HREF">{{ MEET.code }}「{{ MEET.title }}」</a>：思考、行动、观察转一圈，观察是下一步的材料。</template><template v-else>新手村的 {{ MEET.code }}「{{ MEET.title }}」还在建设中。</template>[旧版第 14 章 14.4 模型怎样调用工具](/part3-agent/chapter14/#_14-4-模型怎样调用工具)：模型只提出调用，执行和返回结果的是程序。
- 深入一层：[旧版第 15 章 15.6 根据失败阶段决定下一步](/part3-agent/chapter15/#_15-6-根据失败阶段决定下一步)：Part 3 评测器的返回字段怎样对应到下一步该改什么。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-agent-tools/shared-rx-9070-xt-2026-12-23">探索一、二的观察和原始输出是参考记录里工具箱在真卡上跑出来的：两条路线交回的观察，和在没有 GPU 的机器上跑出来的（CPU 版 PyTorch 2.15.0，Triton 用解释器）逐字一样，原始输出的路径缩短了。探索三回放的是示意轨迹：思考是教程作者照工具的观察写的，只留了和平台无关的字段，没有耗时；参考记录里两条路线在真卡上回放过，每一步的观察和录制时一样。挑战的 vs_torch、vs_copy 是参考记录实测的：HIP 路线是凭证里的数，Triton 路线在同一个内核里换路线又量了一遍，见条目末尾「附：」开头的单元。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-11 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.at-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.at-hello__art {
  flex: none;
}

.at-hello__line {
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
.hg-shell.is-plain .at-hello__art {
  display: none;
}

.hg-shell.is-plain .at-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

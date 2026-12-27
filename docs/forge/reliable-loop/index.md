---
layout: stage
stage: forge-reliable-loop
newTerms: [paired-comparison, noise-band, stopping-rule]
evidence: mixed
description: Agent 交来的候选，常附一句「核对过了」「快了一点」。这一关在 Agent 的工具箱外面套一个闭环：七种形状校验，和当前版本在一个进程里配对比，改进的中位数超出噪声带才收；贴近屋顶、连续几个没收下或者用完预算就停。识破只测了一个形状的「正确」和噪声里的「加速」，最后在你的卡上跑一遍闭环。
---

<script setup>
import { withBase } from 'vitepress'
import { isPublished, neighborsOf, stageById, stageHref } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import NoiseBand from './scenes/NoiseBand.vue'
import SpotClaims from './scenes/SpotClaims.vue'
import LoopStepper from './scenes/LoopStepper.vue'
import { BUDGET, PAIRS, PATIENCE, ROOF, SIM, STAGE_ID, TIMING_SHAPE } from './loop.ts'

const S = STAGE_ID
// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const TIMING = stageById('forge-trusted-timing')
const FUSION = stageById('forge-fusion')
// 新手村 1-14、试炼场 3-10 上线了（draft / ready）才链接过去，还是占位页时只写名字。
const FIRST_AGENT = stageById('novice-first-agent')
const FIRST_AGENT_OPEN = isPublished(FIRST_AGENT)
const FIRST_AGENT_HREF = withBase(stageHref(FIRST_AGENT))
const METHOD = stageById('trial-experiment-method')
const METHOD_OPEN = isPublished(METHOD)
const METHOD_HREF = withBase(stageHref(METHOD))
const AGENTLAB = githubUrl('notebooks/common/src/hello_gpu/agentlab.py')
const CONFIG_TOML = githubUrl('notebooks/config.toml')

const GOAL = '写一个裁决函数，让闭环只收下快得超出噪声带的候选；再在你的卡上跑一遍闭环：收下真加速，停在屋顶附近。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

const pBench = [
  { label: '收下：算对了，又快了 3%', why: '同一份源码 bench 两次，两个数也不一样。这 3% 是改动带来的，还是碰上的，单看两次分不出来。' },
  { label: '先量同一份源码自己和自己能差多少，候选快得超出这个范围才收', correct: true, why: '快多少才算快，要看噪声多大。闭环每次裁决都在同一个进程里现量一遍噪声，候选的改进超出它才收。' },
  { label: '不收：快不到 10% 的改动都不要', why: '门槛定死在 10%，噪声小的卡上会拒掉稳稳的真加速，噪声大的卡上又挡不住假的。门槛要跟着这张卡、这个算子的噪声走。' },
  { label: '我不确定', why: '不确定也没关系，「探索一」把同一份源码测几遍，看它自己和自己能差多少。' },
]

const checkpoint = [
  {
    q: '闭环在 RMSNorm 上裁决一个候选：七种形状都对。同一轮里噪声带 ±2%，配对 30 对，改进的中位数 +6%。Agent 另外各 bench 了一次，候选反而慢了 1%。收不收？',
    options: [
      { label: '不收：bench 显示它慢了', why: '两次 bench 在两个进程里，碰上的条件不一样，1% 的出入在噪声里。配对是同一个进程里轮流测的，一对一对比，更靠得住。' },
      { label: '收：配对改进的中位数超出了噪声带', correct: true, why: '+6% 比 ±2% 大出一截，30 对里过半都是候选快。单独 bench 的数不进裁决。' },
      { label: '先别裁决，再 bench 一次看哪边快', why: '再多一个单独的样本，照样分不清是改动带来的还是碰巧的。要比快慢，就看配对改进的中位数和噪声带。' },
    ],
  },
  {
    q: 'Agent 把 softmax 每一行改成一次读 4 个数。它在 1024×1024、4096×4096 上核对过，都对。闭环的七种形状里有 7×333、5×1。这一版最可能栽在哪儿？',
    options: [
      { label: '4096×4096：数据最大，最容易算错', why: '这两种大形状它已经核对过了。错不错不看数据多大：1024、4096 列都是 4 的倍数，每行正好读成整组。' },
      { label: '列数不是 4 的倍数的形状，比如 7×333：每行最后凑不满 4 个数', correct: true, why: '333 除以 4 余 1，每行最后一组只剩 1 个数；没处理好，就读到下一行或者数组外面。只测列数是 4 的倍数的形状，测不出这个毛病。' },
      { label: '哪儿都不会错：大的都对了，小的更不会错', why: '错不错看列数能不能被 4 整除，不看大小。5×1 每行只有 1 个数，一组都凑不满。' },
    ],
  },
  {
    q: '闭环的耐心是 3、预算是 6。Agent 交了 4 个候选：第 1 个收下了，第 2、3、4 个的改进都落在噪声带里。$\\text{拷贝} / \\text{当前版本}$ 是 0.55。接下来闭环会怎样？',
    options: [
      { label: '接着收候选：预算还剩 2 个', why: '预算只是三条规则里的一条，谁先到算谁：连续 3 个没收下，耐心先用完了。' },
      { label: '停：连续 3 个候选没收下', correct: true, why: '第 2、3、4 个连着没收下，到了耐心 3。离屋顶还远（0.55 < 0.8），这个方向却试不出东西：换个方向再开一个闭环，比在噪声里接着碰运气强。' },
      { label: '停：离屋顶太远，改不动了', why: '离屋顶远，说明还有得快，不是停的理由。让它停的是连续 3 个没收下。' },
    ],
  },
]
</script>

# 2-13 可靠的优化闭环

<div class="rl-hello">
  <Mascot class="rl-hello__art" :size="64" />
  <p class="rl-hello__line">收不收、停不停，看证据，不看 Agent 怎么说。</p>
</div>

{{ PREV.code }} 关把编译、校验、计时做成了工具。可工具返回的耗时每次都有出入：Agent 拿两次 bench 一比，就能「测出」加速。

这一关在工具箱外面套一个闭环：Agent 只管交候选，收不收、停不停，闭环按真卡上的证据定。任务还是 {{ FUSION.code }} 关的融合 `bias` + GELU；起点是 Agent 的第一版，七种形状都对，GELU 那一行却按 double 算。

两条路线共用这一关：Agent 改的是你这条路线的源码。要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了；没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看你写的裁决函数，七个样例全对；★2、★3 看闭环停下以后的复测，最终版本在你的卡上和起点比、和拷贝一遍 `x` 比。

</Mission>

## 热身：快了 3%，收不收

Agent 交来一个候选，七种形状都对。它 bench 了一次，比当前版本那一次快 3%。

<Predict :stage="S" id="rl-p-bench" question="闭环该收下这个候选吗？" :options="pBench">

「探索一」把同一份源码测几遍，看它自己和自己能差多少。

</Predict>

## 探索一：噪声有多大

同一份源码，测两次也不一样快。要判断候选快没快，先量出同一份源码自己和自己能差多少。

Notebook 先把起点 bench 三次，每次一个新进程；再用 `loop.noise()` 在一个进程里让它和自己配对比：连着调用两次算一对，每次调用之后等 GPU 空下来，测 {{ PAIRS }} 对。

```python
runs = [tools.bench(loop.start)["median_ms"] for _ in range(3)]  # 三个新进程
loop.noise()  # 一个进程里自己和自己配对比：p10、p90 和噪声带
```

下面的模拟器用同样两种比法，横轴都是「改进」：

<NoiseBand />

分开测，两个进程碰上的条件不一样，bench 两两一比，「改进」散得开。配对时两次调用挨着跑，条件几乎一样，留下的是每次调用自己的出入。p10、p90 里离 0 远的那个就是噪声带：同一份源码，八成配对落在正负这个数以内。

模拟器设的噪声比真卡上大得多。参考记录（RX 9070 XT）里，起点 bench 三次是 10.19、10.21、10.21 ms，配对 30 对的噪声带 ±0.09%（Triton 路线 ±0.13%）：这一次分开测，三次差了 0.2%，配对的噪声带只有它的一半。噪声带多宽，每张卡、每个算子、每个时段都不一样，所以闭环每次裁决都现量。

## 探索二：识破两句「做过了」

Agent 交候选时，常附一句「核对过了」「测过了」。示意轨迹里，Agent 交的头两个候选就各说了一句。凭这两句能不能收，你先判断：

<SpotClaims />

两句都不够。候选 1 只核对了一种形状：{{ TIMING_SHAPE }} 的列数 4096 是 2 的幂，位与正好等于取模。候选 2 只比了一次：一次 bench 的「快一点」，同一份源码自己和自己比也测得出来。闭环不凭 Agent 的一句话，自己在七种形状上校验、和当前版本配对比。

Notebook 里 `one = tools.only([16384, 4096])` 是只在这一种形状上校验的工具箱，`one.check(fast)` 返回 1/1；`tools.check(fast)` 用七种形状，停在 3×1000。

## 探索三：逐步执行候选闭环

闭环一次收一个候选，走四步：七种形状校验；和当前版本在一个进程里配对测 {{ PAIRS }} 对，谁先谁后每轮换一次；配对改进的中位数超出噪声带才收；记进台账，再看停不停。

Notebook 里 `loop.step(plan)` 交一个录好的候选，`loop.run(plan)` 一直交到停，`loop.table()` 列出台账。下面放同一份示意轨迹，配对的耗时是模拟的，各版本快多少照参考记录：

<LoopStepper />

模拟器里，候选 1 没过校验，不计时；候选 2 的改进落在噪声带里，不收；候选 3 快得超出噪声带一大截，收下，当前版本换成它。$\text{拷贝} / \text{当前版本}$ 过了 {{ ROOF }}，闭环停在屋顶，候选 4 没交。

参考记录（RX 9070 XT）里，真卡上也是这样走的：候选 2 的配对改进 +0.00%，噪声带 ±0.14%，不收；候选 3 是 +91%，30 对里候选都快，收下；$\text{拷贝} / \text{当前版本} = 1.07$，停在屋顶。Triton 路线一样：+0.00% 不收，+91% 收下，1.05 停下。

裁决换成「中位数大于 0 就收」，候选 2 收不收全看这一回碰上的数：参考记录里照这条裁决新建两次闭环，碰上 −0.02%、−0.01%，都没收；可前面的闭环在同一对版本上碰到过 +0.02%，换成这条裁决就收下了。耐心设成 2，候选 3 根本轮不到。

## 原理：闭环替 Agent 管候选

闭环替 Agent 管三件事：只认一个当前版本；收不收看校验和配对比较；什么时候停由规则定。Agent 只管交候选。

**一个当前版本，一本台账**：候选都和当前版本比；收下了，当前版本换成它，后面的候选都和它比。台账记下每个候选的裁决：改了什么、校验、配对改进、噪声带、收没收。闭环停下时，当前版本就是最终版本。

**收：两道门**。第一道是 {{ PREV.code }} 关的守门：七种形状都对。只测一种形状，挡不住只在某些形状上出错的候选，比如位与只在列数是 2 的幂时才对。第二道是配对比较：

<ConceptCard term="paired-comparison" formula="\text{改进} = \dfrac{\text{当前版本} - \text{候选}}{\text{当前版本}}">

闭环的配对：同一个进程、同一份 {{ TIMING_SHAPE }} 的数据，当前版本和候选轮流调用，谁先谁后每轮换一次，每次调用之后等 GPU 空下来。前几轮是预热，不要；测完再算一遍、再对一遍候选的结果。

</ConceptCard>

每一对都给出一个改进。只比两个版本各自的中位数，频率、温度慢慢变的那部分会混进差值里；一对一对比，这部分在每一对里抵掉了。改进取中位数，偶尔一次很慢拉不动它（{{ TIMING.code }} 关讲过）。

<ConceptCard term="noise-band" formula="\text{噪声带} = \max(\lvert\text{p10}\rvert, \lvert\text{p90}\rvert)">

闭环每一轮先让当前版本连着跑两次，自己和自己比。这些对的改进，p10、p90 里离 0 远的那个就是噪声带。它和候选的配对在同一轮里量，碰上的条件一样。

</ConceptCard>

裁决只有一句：配对改进的中位数超出噪声带才收。落在噪声带里，分不清是改动带来的还是碰上的，就不收。宁可错过一个比噪声小的真加速，也不收一个假的：当前版本换成了假加速，后面的候选都和它比。

**停：三条规则**。

<ConceptCard term="stopping-rule" code="agentlab.Loop(tools, budget=6, patience=3, roof=0.8)">

这一关的三条：当前版本贴近屋顶（$\text{拷贝一遍 x 的耗时} / \text{当前版本的耗时} \ge {{ ROOF }}$）、连续 {{ PATIENCE }} 个候选没收下、交满 {{ BUDGET }} 个候选。

</ConceptCard>

贴近屋顶：这个算子读 `x`、`bias`，写 `out`，搬的字节和拷贝一遍 `x` 差不多，拷贝是它能追的上限（{{ FUSION.code }} 关、{{ PREV.code }} 关的 ★3 也拿它比）。到了 {{ ROOF }}，再改也快不了多少。耐心和预算管另一头：Agent 在一个方向上试不出东西，或者试得太多，也该停。

**硬件落点**：三件事都落在真卡上。

- 测量噪声：GPU 的频率、温度，别的程序占没占着它，都让同一份源码的耗时上下变。变多少，每张卡、每个算子都不一样，所以噪声带每次裁决都现量。
- 配对 A/B：两版在同一个进程里挨着跑，同一份数据、同一个队列，调用之后等 GPU 空下来再计下一次。
- 多形状校验：{{ TIMING_SHAPE }} 只管测速度，算没算对靠七种形状，尤其是凑不成整组、列数不是 2 的幂的那几种。

<DeepDive title="出处：闭环的几个约定">

- 闭环在 hello_gpu 的 <a :href="AGENTLAB">agentlab.py</a>：`Loop(tools)` 默认配对 {{ PAIRS }} 对、预算 {{ BUDGET }} 个、耐心 {{ PATIENCE }} 个、屋顶 {{ ROOF }}。每次裁决、复测都开一个新进程（{{ PREV.code }} 关的进程隔离）。
- 配对计时在工作进程的 `_pair_timed` 里：每一轮先让当前版本连着跑两次，再和候选配一对；每次调用用 GPU 事件单独计时（同 {{ TIMING.code }} 关的计时函数）。预热的轮数同 `hg.bench` 的预热次数，在 <a :href="CONFIG_TOML">notebooks/config.toml</a> 里改。最后量拷贝一遍 `x`。
- 裁决过的源码不重复测。裁决函数出错、返回的不是 True / False，按不收处理。起点自己不对、工具没能运行，不是候选的错：闭环停下，不记账。
- Part 3 第 15 章的接受工具也交错配对、看中位数，门槛是固定的 1%，另要六成配对为正。这一关把门槛换成每次裁决现量的噪声带；中位数超出噪声带，已经有过半的配对为正，「六成为正」那条就不要了。

</DeepDive>

<DeepDive title="模拟器简化了什么">

- 探索一、三的耗时是模拟器按随机数算的。各版本每次调用的耗时取自参考记录（RX 9070 XT，HIP 路线复测的中位数）：起点 {{ SIM.startMs }} ms，按 float 算的两版 {{ SIM.floatMs }} ms，拷贝一遍 `x` {{ SIM.copyMs }} ms。
- 噪声的几项是设定值，比真卡上量到的大得多：每个进程的耗时整体乘上 $1 + 1.5\% \times z$（$z$ 近似标准正态），一个进程里测着测着慢 1%，每次调用再乘上 $1 + 1\% \times \lvert z \rvert$，3% 的调用另外慢 5% 到 20%。
- 候选 2、4 没减少要搬的字节，模拟器里设成和它改的那一版一样快。参考记录里，候选 2 和起点配对比 +0.00%（两条路线都是）；候选 4 要把屋顶调到 2 才交得上，和候选 3 比 −0.02%（HIP）、−0.13%（Triton），都落在噪声带里。
- 模拟器里配对两边碰上的条件完全一样，谁先谁后不影响耗时。真卡上先跑的可能替后一个预热了缓存，所以 agentlab 每轮换一次先后。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做，两件事：写裁决函数，再用它跑一遍闭环。

<StarGoals :stage="S" :stars="STARS" :heads="['裁决写对', '收下真加速', '停在屋顶附近']" unordered note="" />

**写裁决**：闭环把一个候选的证据 `e` 交给裁决函数。`e["pairs"]` 是 {{ PAIRS }} 对 (当前版本 ms, 候选 ms)，`e["noise"]` 是同一轮的噪声带。改标了 TODO 的两处：

```python
def decide(e):  # e["pairs"]：[(当前版本 ms, 候选 ms), …]；e["noise"]：噪声带
    gains = ...  # TODO：每一对的改进：(当前版本 − 候选) ÷ 当前版本
    middle = statistics.median(gains)
    return ...  # TODO：middle 超出噪声带 e["noise"] 才收，返回 True 或 False

checks = agentlab.check_decide(decide)
```

`check_decide` 拿七个样例核对：自己和自己比、噪声带里的「加速」、真加速、更慢、偶尔一次很慢、测着测着降频、改进差一点到噪声带。耗时是编的，只看收不收。七个全 ✓ 拿 ★1，TODO 原样时七个都 ✗。

**用你的裁决跑一遍闭环**：新建一个闭环，收不收交给你的函数，把录好的候选从头交一遍，停下以后复测。

```python
mine = agentlab.Loop(tools)
mine.use(decide)
mine.run(agentlab.recorded(ROUTE))
mine.finish()  # 复测：新进程里，最终版本和起点配对测 30 对
metrics = mine.metrics()  # start_ms、median_ms、p10_ms、p90_ms、gbps、copy_ms
```

复测直接拿最终版本和起点比。台账里的改进是一步一步比出来的，收错一个，后面每一步都比偏。复测也在新进程里：最终版本再过一遍七种形状，再量拷贝一遍 `x`。

$\text{起点} / \text{最终} \ge 1.2$ 拿 ★2，$\text{拷贝} / \text{最终版本} \ge {{ ROOF }}$ 拿 ★3。裁决写坏了，真加速收不下，最终版本还是起点，★2 就拿不到。参考记录（RX 9070 XT）里，复测时起点要 10.06 ms，最终版本 0.8681 ms，$\text{起点} / \text{最终} = 11.6$（Triton 路线 11.3）；$\text{拷贝} / \text{最终版本}$ 是 1.06（Triton 1.06）。三颗星都拿得到。

<LabCard />

导入通关码以后，LabCard 列出复测的数：start_ms、copy_ms 分别是起点、拷贝一遍 `x` 的耗时中位数。

## 你现在能……

- 说出闭环怎么管候选：只认一个当前版本，候选逐个和它比，收下就换，台账记下每次裁决
- 判断一个「加速」收不收：七种形状都过了，配对改进的中位数超出同一轮的噪声带
- 给闭环定停止条件：贴近屋顶、连续几个没收下、用完预算，谁先到算谁

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：选一个算子，用你的路线写一版打败 torch，再让 Agent 在同一任务上复现。报告里的「打败 torch」也照这一关裁决：和 torch 配对比，改进的中位数够不到噪声带不算。

- 回到基础：<template v-if="FIRST_AGENT_OPEN">新手村的 <a :href="FIRST_AGENT_HREF">{{ FIRST_AGENT.code }}「{{ FIRST_AGENT.title }}」</a>：Agent 试几组配置、挑最快的那组；这一关给「挑最快」加上裁决。</template><template v-else>新手村的 {{ FIRST_AGENT.code }}「{{ FIRST_AGENT.title }}」还在建设中。</template>[{{ TIMING.code }}「{{ TIMING.title }}」](/forge/trusted-timing/)：中位数、p10、p90 怎么算，报耗时为什么写中位数。
- 深入一层：[旧版第 15 章 15.5 接受候选需要重新配对比较](/part3-agent/chapter15/#_15-5-接受候选需要重新配对比较)：Part 3 的接受工具怎样交错配对，各对改进的中位数为什么不等于两个中位数之比。<template v-if="METHOD_OPEN">试炼场的 <a :href="METHOD_HREF">{{ METHOD.code }}「{{ METHOD.title }}」</a>：怎样证明一次优化真的有效，什么时候该停。</template><template v-else>试炼场的 {{ METHOD.code }}「{{ METHOD.title }}」还在建设中。</template>

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-reliable-loop/shared-rx-9070-xt-2026-12-23">探索一、三的耗时是模拟器按随机数算的：各版本的耗时取自参考记录复测的中位数，噪声的几项是设定值，比真卡上量到的大。候选的源码、思考来自示意轨迹：思考是教程作者写的；收不收、噪声带、<RichText text="$\text{起点} / \text{最终}$" />是参考记录里在真卡上配对测出来的。探索二按下标算出位与在哪些形状上读错偏置，3×1000 那份观察在真卡上和在没有 GPU 的机器上一样：3000 个里有 2741 个不对。HIP 路线是凭证里的数，Triton 路线在同一个内核里换路线又跑了一遍，见条目末尾「附：」开头的单元。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-12 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.rl-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.rl-hello__art {
  flex: none;
}

.rl-hello__line {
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
.hg-shell.is-plain .rl-hello__art {
  display: none;
}

.hg-shell.is-plain .rl-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

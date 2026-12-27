---
layout: stage
stage: trial-experiment-method
newTerms: [applicability-boundary, negative-result, geometric-mean]
evidence: measured
description: 试炼场前几关量出了很多「更快」。这一关不写 kernel，翻实验档案馆里的逐轮证据：换个形状，排名还在不在；自动调参挑出的配置能用到哪；没收下的几轮怎么记。最后给一组证据写一份站得住的结论：哪一行在哪个形状上快，下一步试什么，负结果怎么记。
---

<script setup>
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '@course/hardware.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { data } from './evidence.data.ts'
import ShapeFlip from './scenes/ShapeFlip.vue'
import TuneKey from './scenes/TuneKey.vue'
import NegativeLedger from './scenes/NegativeLedger.vue'
import ReportChallenge from './scenes/ReportChallenge.vue'
import {
  STAGE_ID, changeText, flipsOf, rankOf, speedOf, speedText, spreadOf, stepOf, tableById, thresholdText, tuneBest, tunePlan,
  twoShapeTables, wayIndex, winnerOf,
} from './method.ts'
import { STAR_LABELS } from './challenge.ts'

const S = STAGE_ID
const GOAL = '给一组逐轮证据写结论：每一行在哪个形状上快，下一步试什么，负结果怎么记。'
const TH = thresholdText()

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const TIMING = stageById('forge-trusted-timing')
const ROUTE_ADV = stageById('forge-route-advanced')
const LOOP = stageById('forge-reliable-loop')
const MEM = stageById('trial-memory-advanced')
const SCAN = stageById('trial-wave-cooperation')
const MM = stageById('trial-gemm-matrix-cores')
const ATT = stageById('trial-attention')

// 一手资料：Hoefler、Belli 的 SC'15 论文，Fleming、Wallace 的 CACM 文章，Triton 3.8.0 的源码和矩阵乘教程。
const HOEFLER = 'https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf'
const FLEMING = 'https://doi.org/10.1145/5666.5673'
const AUTOTUNER = 'https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/runtime/autotuner.py#L217-L266'
const MATMUL_TUTORIAL = 'https://github.com/triton-lang/triton/blob/v3.8.0/python/tutorials/03-matrix-multiplication.py#L228-L231'
const AUTOTUNE_DOC = 'https://triton-lang.org/main/python-api/generated/triton.autotune.html'

// 参考机器和本书那张卡（hardware.json）
const REF = HARDWARE_DEVICES['rx-9070-xt']
const BOOK = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]

// 实测：evidence.data.ts 在构建时从实验档案馆读出来的数（archive.ts 的 buildEvidence），正文里的数都从这里算。
const TABLES = twoShapeTables(data)
const pct = (x) => `${(x * 100).toFixed(1)}%`

// 热身、探索一：3-8 Triton 那张表
const T8 = tableById(data, 'gemm-matrix-cores-triton')
const WIDE = wayIndex(T8, '128×256×32 · 8 个 wave · 2 级')
const SQUARE = wayIndex(T8, '128×128×64 · 8 个 wave · 2 级')
const M8 = {
  wideBig: speedText(speedOf(T8, 0, WIDE)),
  wideLong: speedText(speedOf(T8, 1, WIDE)),
  wideRank: rankOf(T8, 1, WIDE),
  squareBig: speedText(speedOf(T8, 0, SQUARE)),
  squareLong: speedText(speedOf(T8, 1, SQUARE)),
  smallLong: speedText(speedOf(T8, 1, wayIndex(T8, '128×128×32 · 8 个 wave · 2 级'))),
  // 两个形状上，128 × 256 × 32 和 128 × 128 × 64 各差多少
  bigGap: changeText(stepOf(T8, 0, WIDE, SQUARE)),
  longGap: changeText(stepOf(T8, 1, SQUARE, WIDE)),
}
// 输出只有 1024 × 1024（长矩阵）：一组算一块，块越大组数越少。
const GROUPS_WIDE = (1024 / 128) * (1024 / 256)
const GROUPS_SQUARE = (1024 / 128) * (1024 / 128)

// 探索一：3-5 HIP 那张表，转置拆成两样改动
const T5 = tableById(data, 'memory-advanced-hip')
const W5 = {
  base: wayIndex(T5, '不留空 · 一行一行'),
  pad: wayIndex(T5, '每行多留一个 · 一行一行'),
  diag: wayIndex(T5, '不留空 · 对角'),
  both: wayIndex(T5, '每行多留一个 · 对角'),
}
const s5 = (s, w) => speedText(speedOf(T5, s, w))
const step5 = (s, from, to) => changeText(stepOf(T5, s, from, to))
const DIAG_TIMES = (speedOf(T5, 0, W5.diag) / speedOf(T5, 0, W5.base)).toFixed(1)

// 探索一：门槛。3-9 两条路线的挑战里，同一个 SDPA、naive 在几张 hg.compare 表里各测了一遍。
const repeat = (route, name) => data.repeats.find((r) => r.route === route && r.name === name)
const SDPA_T = repeat('triton', 'torch')
const SDPA_H = repeat('hip', 'torch')
const NAIVE_MAX = Math.max(spreadOf(repeat('triton', 'naive').ms), spreadOf(repeat('hip', 'naive').ms))

// 探索一：门槛定 5% 时，几张表里有排名翻过来的；换成 10%，还剩几张
const FLIPPED = TABLES.filter((t) => flipsOf(t).length > 0)
const FLIPPED_10 = TABLES.filter((t) => flipsOf(t, 0.1).length > 0)
// 3-5 Triton：两个形状的赢家不一样，小矩阵上差多少
const T5T = tableById(data, 'memory-advanced-triton')
const T5T_GAP = pct(Math.abs(stepOf(T5T, 1, winnerOf(T5T, 1), winnerOf(T5T, 0))))

// 探索二：2-6 Triton 真跑的 autotune，和练习 1 的扫表推一遍
const RUN = data.autotune
const SWEEP = data.tune.find((c) => c.id === 'route-advanced-triton')
const SWEEP_BEST = SWEEP.conditions.map((c, i) => `${c}时是 ${SWEEP.configs[tuneBest(SWEEP, i)]}`).join('，')
const ONCE_FROM_1 = tunePlan(SWEEP, { each: false, first: 0 })
const ONCE_FROM_8 = tunePlan(SWEEP, { each: false, first: SWEEP.conditions.length - 1 })
const LOSS_FROM_1_TO_8 = changeText(ONCE_FROM_1.at(-1).change)
const LOSS_FROM_8_TO_1 = changeText(ONCE_FROM_8.find((s) => s.condition === 0).change)
// 每个 CU 8 组时，最快的两个候选差多少（数是有效带宽，越大越快）
const CU8 = [...SWEEP.values[SWEEP.conditions.length - 1]].sort((a, b) => b - a)
const CU8_TOP_GAP = pct(CU8[0] / CU8[1] - 1)
const T8_LOSS = changeText(tunePlan(data.tune.find((c) => c.id === T8.id), { each: false, first: 0 }).at(-1).change)

// 探索三：2-13 的台账
const LEDGER = data.loop.rows
const DROPPED = LEDGER.filter((r) => !r.accepted).length

const pRank = [
  { label: '还是第一：大矩阵上快，$K$ 长的也快', why: `$K$ 长的矩阵上它只有 ${M8.wideLong}，五种块里排第 ${M8.wideRank}：两种 128 × 128 都比它快。` },
  { label: '第二：只输给 128 × 128 × 64', why: `128 × 128 × 32 也比它快，是 ${M8.smallLong}。它是 ${M8.wideLong}，排第 ${M8.wideRank}。` },
  { label: `第 ${M8.wideRank}：两种 128 × 128 都比它快`, correct: true, why: `输出只有 1024 × 1024 时，128 × 256 的块只分得出 ${GROUPS_WIDE} 组，128 × 128 的有 ${GROUPS_SQUARE} 组。大矩阵上 128 × 128 × 64 只比它${M8.bigGap}，分不出；$K$ 长的矩阵上它比 128 × 128 × 64 ${M8.longGap}。` },
  { label: '我不确定', why: '下面探索一的交互图默认就是这张表：看这条线在两边各排第几。' },
]

const pKey = [
  { label: '会：组数变了，最快的配置可能也变了', why: `它不看组数。\`key\` 里只有 $n$，$n$ 没变，缓存里有这一项，直接用：参考记录里换成 4 倍以后，还是 ${RUN.picks[1].config}。` },
  { label: '不会：`key` 里的 $n$ 没变，直接用缓存里那一个', correct: true, why: 'autotune 只拿 `key` 里那几个参数的值（再加上张量参数的 dtype）查缓存。组数是启动网格，不是 kernel 的参数，写不进 `key`。' },
  { label: '会：每次调用都重新挑最快的', why: `那样每次调用都要把 ${RUN.candidates} 个候选各跑一遍。autotune 只在 \`key\` 的值第一次出现时挑一次。` },
  { label: '我不确定', why: '下面的交互图拿同一关练习 1 扫的八个候选推一遍。' },
]

const checkpoint = [
  {
    q: '一个改动在三个形状上的加速比（$\\text{旧的耗时} / \\text{新的耗时}$）是 2.0、0.5、1.0。报告写「平均快了 17%」。哪里不对？',
    options: [
      { label: '没错：$(2.0 + 0.5 + 1.0) / 3 \\approx 1.17$', why: '倍数的算术平均把「快一倍」和「慢一倍」算成了净赚。2.0 和 0.5 正好抵消，几何平均是 1.0。' },
      { label: '合起来不快不慢（几何平均 1.0）；第二个形状慢了一倍，要写进适用边界', correct: true, why: '(2.0 × 0.5 × 1.0) 开三次方是 1.0。总数之外还要逐个形状写，慢的那个形状单独写出来，别人才知道哪里不能用它。' },
      { label: '只报最快的那个形状：快了一倍', why: '这是只挑好看的结果。三个形状都要写，慢的也写。' },
    ],
  },
  {
    q: '一个 Triton softmax 写了 `@triton.autotune(configs, key=["n_cols"])`。先在 16384 × 4096 上调过，同一个进程里接着算 64 × 4096。会怎样？',
    options: [
      { label: '重新挑一次：行数变了', why: '`key` 里只有 `n_cols`，还是 4096；输入的 dtype 也没变。缓存里有，直接用。' },
      { label: '不重新挑，用 16384 行时挑的那个；行少了，它未必还是最快的', correct: true, why: `行数一变，组数跟着变。${ROUTE_ADV.code} 关那三张扫表里，组数一变，最快的那一个就换了。要按行数挑，就把行数也写进 \`key\`（行数种类多时，先分几档）。` },
      { label: '不重新挑，也不用担心：最快的配置只跟列数有关', why: '没量过就不知道。组数、每组分到多少活，都跟着行数变。' },
    ],
  },
  {
    q: '你在一张 RX 9070 XT 上试了「一组 256 个线程换成 512 个」：配对改进的中位数 +0.1%，噪声带 ±0.3%。台账里怎么记？',
    options: [
      { label: '一组 512 个线程没用，以后别试', why: '只在这张卡、这个算子、这个形状上量过。换个形状，比如行短、组数少的，结论可能不一样。' },
      { label: '不收：这张卡、这个算子和形状上，+0.1% 落在噪声带（±0.3%）里；别的形状、别的卡没量', correct: true, why: '负结果照样记，条件写全：下一轮知道这个方向在哪试过、量到多少。' },
      { label: '不记：没收下的不进台账', why: '删掉它，报告里看不出试过这个方向；下一个人，或者下一轮的 Agent，还会再试一遍。' },
    ],
  },
]
</script>

# 3-10 实验方法

<div class="tr10-hello">
  <Mascot class="tr10-hello__art" :size="64" />
  <p class="tr10-hello__line">前几关量出了很多「更快」。这一关翻档案，看哪些站得住。</p>
</div>

试炼场到 {{ PREV.code }} 关为止，每一关的参考运行末尾都把几种写法放进同一张表比。这些表存在[实验档案馆](/lab/)里：哪一版快、快多少，在哪张卡、哪个形状上量的。

一张表只回答一件事：在这张卡、这几个形状、这个版本的软件上，谁快。这一关不写 kernel，读档案里的逐轮证据，回答两个问题：怎样证明一次优化真的有效？什么时候该停？

三段探索各读一类证据：换了形状，排名还在不在；自动调参挑出的配置，能用到哪；没收下的几轮，怎么记。数都出自参考机器（{{ REF.name }}）上的参考记录，这一关不用 GPU。

<Mission :stage="S" :goal="GOAL" :stars="STAR_LABELS">

挑战用 {{ SCAN.code }} 关 HIP 路线的一张表：同一个前缀和，三行改动，两个形状。三颗星由网页按门槛（{{ TH }}）判。

</Mission>

## 热身：大矩阵上最快的那一档

{{ MM.code }} 关 Triton 路线的参考运行末尾，五种块在两个形状上和 torch.mm 比：4096 × 4096 乘 4096 × 4096 的大矩阵，和 $K$ 长的矩阵（1024 × 8192 乘 8192 × 1024），都是 FP16。数是 $\frac{\text{torch.mm 的耗时}}{\text{这一种的耗时}}$，越大越快。

大矩阵上最快的是 128 × 256 × 32（8 个 wave，两级流水）：{{ M8.wideBig }}。

<Predict :stage="S" id="tr10-p-rank" question="换到 $K$ 长的矩阵，128 × 256 × 32 在五种块里排第几？" :options="pRank">

下面探索一的交互图默认就是这张表：看这条线在两边各排第几。

</Predict>

## 探索一：换个形状，排名还在吗

一张表里的排名，只在量过的形状上成立。档案里有 {{ TABLES.length }} 张「几种写法 × 两个形状」的表：{{ MEM.code }} 到 {{ MM.code }} 关，两条路线各一张。

**先定门槛**。这些表不是配对比的：`hg.compare` 测完一行，再测下一行。同一个 SDPA，在 {{ ATT.code }} 关 Triton 参考运行的三张表里是 {{ SDPA_T.ms.join('、') }} ms，最慢的比最快的多用 {{ pct(spreadOf(SDPA_T.ms)) }} 的时间；HIP 那一次只差 {{ pct(spreadOf(SDPA_H.ms)) }}，naive 最多差 {{ pct(NAIVE_MAX) }}。同一份代码重测，差 {{ pct(spreadOf(SDPA_T.ms)) }} 也不稀奇，门槛要比它宽出一截：下面把差不到 {{ TH }} 的两行算作分不出。门槛要在看数之前定好，写进报告。

下文说「快 $x%$」「慢 $x%$」，都是两行里慢的那一行比快的多用 $x%$ 的时间。

<ShapeFlip />

**赢家换了**。{{ MM.code }} 关 Triton 那张表，128 × 256 × 32 在 $K$ 长的矩阵上只有 {{ M8.wideLong }}，排第 {{ M8.wideRank }}；128 × 128 × 64 是 {{ M8.squareLong }}，128 × 256 × 32 比它{{ M8.longGap }}。大矩阵上，128 × 128 × 64 比 128 × 256 × 32 {{ M8.bigGap }}，分不出。两个形状都要算时，交 128 × 128 × 64：两边都和最快的分不出。

为什么换了，{{ MM.code }} 关的星级标准里写过：输出只有 1024 × 1024 时，块大了组数就少。128 × 256 的块只分得出 {{ GROUPS_WIDE }} 组，128 × 128 的有 {{ GROUPS_SQUARE }} 组。这一关没有用计数器核对，只是一个对得上实测的解释。

**两样改动，各管一个形状**。{{ MEM.code }} 关 HIP 那张表把矩阵转置拆成两样改动，都和「不留空、块一行一行排」那一行比：

- LDS 的 tile 每行多留一个：小矩阵从 {{ s5(1, W5.base) }} 到 {{ s5(1, W5.pad) }}，{{ step5(1, W5.base, W5.pad) }}；大矩阵{{ step5(0, W5.base, W5.pad) }}，分不出。
- 块按对角顺序排：大矩阵从 {{ s5(0, W5.base) }} 到 {{ s5(0, W5.diag) }}，速度是原来的 {{ DIAG_TIMES }} 倍；小矩阵{{ step5(1, W5.base, W5.diag) }}，分不出。

只在大矩阵上量，会把「每行多留一个」记成没用；只在小矩阵上量，会把「对角顺序」记成没用。两样都做，两个形状都过了 {{ MEM.code }} 关的目标：{{ s5(0, W5.both) }}、{{ s5(1, W5.both) }}。

**翻转要差距超过门槛才算**。门槛 {{ TH }} 下，{{ TABLES.length }} 张表里有 {{ FLIPPED.length }} 张排名翻过来。{{ MEM.code }} 关 Triton 那张表，两个形状的赢家不一样，可小矩阵上两者只差 {{ T5T_GAP }}，不算翻转。门槛换成 10%，还剩 {{ FLIPPED_10.length }} 张：{{ SCAN.code }} 关 Triton 那张表的翻转就不算了。

**几个形状合成一个数**：要一个汇总数时，用[几何平均](/handbook/#geometric-mean)。它照样会掩盖垫底的那个形状，所以先逐个形状写，再写几何平均。交互图里点一行，就看得到它的几何平均。

这几张表说的是同一件事：一个结论有它的[适用边界](/handbook/#applicability-boundary)，就是量过的卡、软件版本和形状。出了这个范围，要重新量。

## 探索二：自动调参挑的是谁

[自动调参](/handbook/#autotune)也是一次实验：在一份候选清单里，按 `key` 里那几个参数的取值，各挑一次最快的。它的结论只在这两样的范围里成立。

Triton 3.8.0 的 `triton.autotune` 拿 `key` 里那几个参数的值，再加上张量参数的 dtype，查一张缓存表。查不到，把候选都测一遍，记下最快的；查到了，直接用（<a :href="AUTOTUNER">autotuner.py</a> 第 217–266 行，<a :href="AUTOTUNE_DOC">文档</a>里的 `key`：「值一变，就把全部候选重新评估一遍」）。启动网格不是 kernel 的参数，组数写不进 `key`，除非把它也当参数传进去。

{{ ROUTE_ADV.code }} 关 Triton 路线的参考记录里真跑过一次：`key=["n"]`，{{ RUN.candidates }} 个候选。组数等于 CU 数时，它挑了 {{ RUN.picks[0].config }}。

<Predict :stage="S" id="tr10-p-key" question="同一个进程里，组数换成 CU 数的 4 倍再调用。`key` 只有 $n$，autotune 会重新挑吗？" :options="pKey">

下面的交互图拿同一关练习 1 扫的八个候选推一遍：组数一变，最快的那一个跟着变不变。

</Predict>

<TuneKey />

**`key` 没写的，它不管**。参考记录里组数换成 4 倍，它没有重新挑，还是 {{ RUN.picks[1].config }}。可练习 1 的三张扫表说明，最快的那一个跟着组数变：{{ SWEEP_BEST }}。只挑一次，先在每个 CU 1 组时挑，到 8 组时{{ LOSS_FROM_1_TO_8 }}；先在 8 组时挑，回到 1 组时{{ LOSS_FROM_8_TO_1 }}。

**形状也一样**。{{ MM.code }} 关 Triton 那张表，只在大矩阵上挑，$K$ 长的矩阵上{{ T8_LOSS }}。Triton 的矩阵乘教程把 $M$、$N$、$K$ 都写进了 `key`（<a :href="MATMUL_TUTORIAL">03-matrix-multiplication.py</a>）。

**挑出来的不一定是「最好」**。autotune 自己计时，挑中位数最小的。差不到门槛的几个候选，挑到哪个纯属碰巧：练习 1 里每个 CU 8 组时，最快的两个只差 {{ CU8_TOP_GAP }}。报告里写「autotune 在这些条件下挑了 X」，不写「X 最好」。

## 探索三：没收下的几轮

[负结果](/handbook/#negative-result)也是证据：它说明哪个方向在什么条件下没用。删掉它们，报告只剩好看的那几行，下一个人，或者下一轮的 Agent，还会再试一遍。

高性能计算的论文也这样要求：结果要全报，没有起到作用的也报（Hoefler、Belli，<a :href="HOEFLER">SC'15</a> 2.1.3 节）。{{ LOOP.code }} 关的闭环交过 {{ LEDGER.length }} 个候选，没收下的 {{ DROPPED }} 个各有各的原因：

<NegativeLedger />

照台账写负结果，四类各有一个要写清的地方：

- **算错了**：写清在哪些形状上错。位与只在列数是 2 的幂时才等于取模。
- **分不出**：写清在哪量的。`__restrict__` 在这个 kernel 上分不出，不等于在别的 kernel 上也没用。
- **更慢**：写清对照。{{ SCAN.code }} 关「DPP」那一行和 naive 差的不止 DPP，只能记「这一版更慢」。
- **只在一个形状上**：写清是哪个形状。负结果也有适用边界。

## 原理：适用边界、负结果和几何平均

三个词管报告里的三件事：结论在哪里成立，没用的怎么记，几个形状怎样合成一个数。

<ConceptCard term="applicability-boundary" code="RX 9070 XT · ROCm 10.0.0 · Triton 3.8.0 · 4096×4096 FP16">

上面那行是探索一里 {{ MM.code }} 关 Triton 那张表的条件，档案里每一条都这样记着卡、软件版本和形状。这一关的表都在 {{ REF.name }} 上量，换一张卡、换一版软件，都要重新量。

</ConceptCard>

<ConceptCard term="negative-result" code="改了什么 · 和谁比 · 在哪量的 · 量到多少 · 别推广到">

探索三里的每一条都照这五样写。「分不出」「更慢」只在量过的条件下成立；没量过的条件，写「没量」，不写「没用」。

</ConceptCard>

<ConceptCard term="geometric-mean" formula="(r_1 r_2 \cdots r_n)^{1/n}">

算术平均把 2 倍和 0.5 倍合成 1.25 倍，好像快了 25%；几何平均是 1，不快不慢。Hoefler、Belli 的规则 4 更严：能合耗时就合耗时，手里只剩倍数时才用几何平均。

</ConceptCard>

把这一关和 {{ LOOP.code }} 关合起来，就是两个问题的答案。

**怎样证明一次优化真的有效**：

1. 先对：多种形状都过校验，凑不满整组的、很长的都要有（{{ LOOP.code }} 关的七种形状）。
2. 再快：和当前版本比，快得超过门槛。配对比时，门槛是同一轮现量的噪声带。
3. 每个要用的形状都比：逐个写；排名翻了，写进适用边界；要一个汇总数时，用几何平均，再写最差的那个。
4. 条件写全，换个条件再复测：换形状、换组数，autotune 的 `key` 也跟着写。

**什么时候该停**：

- 每个要用的形状都到了目标（屋顶附近，或者事先定好的比值）。
- 剩下的方向，台账里都是负结果，或者改进都没超过门槛。
- 预算用完。
- 剩下的提升只在不用的形状上：停下，把适用边界写进报告。

<DeepDive title="出处：报告性能的几条规矩">

- Hoefler、Belli 的 <a :href="HOEFLER">Scientific Benchmarking of Parallel Computing Systems</a>（SC'15）给高性能计算的实验定了十二条规则。这一关用到四条：规则 2，只报一部分结果时写明原因（2.1.3 节：不要只挑好看的）；规则 4，倍数尽量不平均，非平均不可时用几何平均；规则 7，不确定的数据要用站得住的方法比，例如置信区间不重叠；规则 9，写清所有变的因素和它们的取值，以及完整的实验环境。
- Fleming、Wallace 的 <a :href="FLEMING">How not to lie with statistics</a>（CACM，1986）论证：归一化以后的结果要用几何平均，换哪一台当基准，排名都不变；算术平均做不到。
- {{ LOOP.code }} 关的配对比和噪声带，就是规则 7 的一种做法。这一关的表没有配对，只能用更粗的门槛（{{ TH }}）；要分清几个百分点的差，就像 {{ LOOP.code }} 关那样配对测。

</DeepDive>

<DeepDive title="autotune 在源码里怎么挑">

- `key`：`key` 里每个参数的值，再加上每个张量参数的 dtype，拼成一个元组查缓存（<a :href="AUTOTUNER">autotuner.py</a> 第 223–227 行）。所以换 dtype 会重新挑，换组数不会。
- 查不到：每个候选用 `do_bench` 计时，取中位数、20% 和 80% 分位，挑中位数最小的那个记进缓存（第 169、228–243 行）。计时也有噪声，{{ TIMING.code }} 关讲过它从哪来。
- 查到了：直接用缓存里的那一个（第 266 行）。缓存默认只在这个进程里；`cache_results=True` 或者环境变量 `TRITON_CACHE_AUTOTUNING=1` 时，才把计时存到磁盘，下一个进程直接用。

</DeepDive>

<DeepDive title="数从哪来">

- 探索一的 {{ TABLES.length }} 张表：{{ MEM.code }} 到 {{ MM.code }} 关两条路线参考运行末尾「附：……比一比」的单元（2026-12-23，{{ REF.name }}）。图给出写法和形状，两张 `hg.compare` 表给出中位数；页面在构建时从档案读，每一格都和图上的数核对过。
- 门槛的几个数：{{ ATT.code }} 关两条路线参考记录里，挑战的几张 `hg.compare` 表。
- 探索二：{{ ROUTE_ADV.code }} 关 Triton 路线的参考记录（2026-12-23）里 autotune 挑的两次，和练习 1 的扫表。交互图只用表里测出的数推，没有另外跑 autotune。
- 探索三：{{ LOOP.code }} 关参考记录里「屋顶调到 2」那一遍的台账；别的几条出自探索一的表和 {{ ATT.code }} 关 Triton 的「几种块比一比」。
- 挑战：{{ SCAN.code }} 关 HIP 路线参考运行末尾「三个方向分开比」那张表。

</DeepDive>

## 挑战：写一份站得住的结论

挑战用 {{ SCAN.code }} 关 HIP 路线的一张表：同一个前缀和，「DPP」那一行每个 lane 一个数、一组一个 wave，另外三行各改一样或两样都改，大矩阵、小矩阵各测一遍。

<StarGoals :stage="S" :stars="STAR_LABELS" :heads="['三行都判对', '下一步定对', '负结果写对']" unordered note="没过不扣分，可以一直试；没过两次以后会出现提示。" />

<ReportChallenge />

## 你现在能……

- 把一组逐轮证据按形状分开读：哪一行在哪个形状上快得超过门槛、哪一行分不出；几个形状用几何平均合，再写出最差的那个
- 说出自动调参的结论在哪里成立：候选清单之内，`key` 里那几个参数的取值上；`key` 没写的参数变了，它不会重新挑
- 写一条负结果：改了什么、和谁比、在哪量的、量到多少、别推广到哪；按目标和台账决定停不停、下一步试什么

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的台账、适用边界和停不停，都是你自己写的。下一关把它们交给一个小团队：编排器按验证的数写台账，技术负责人读台账和洞察黑板，定下一轮的方向。

- 回到基础：[{{ LOOP.code }}「{{ LOOP.title }}」](/forge/reliable-loop/)讲配对比较、噪声带和停止条件；[{{ ROUTE_ADV.code }}「{{ ROUTE_ADV.title }}」](/forge/route-advanced/)讲 autotune 的候选和 `key`。
- 深入一层：Hoefler、Belli 的 <a :href="HOEFLER">Scientific Benchmarking of Parallel Computing Systems</a>（十二条规则）；Fleming、Wallace 的 <a :href="FLEMING">How not to lie with statistics</a>；Triton 3.8.0 的 <a :href="AUTOTUNER">autotuner.py</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-gemm-matrix-cores/triton-rx-9070-xt-2026-12-23">热身和探索一、二里 {{ MM.code }} 关 Triton 那张表：五种块在大矩阵、<RichText text="$K$" /> 长的矩阵上的中位数。探索一另外几张表出自 {{ MEM.code }}、{{ SCAN.code }}、{{ stageById('trial-gemm-tiling').code }} 关两条路线和 {{ MM.code }} 关 HIP 路线的参考记录（同一天、同一张卡），交互图里每张表都链到它的条目。几何平均、排名、「快 <code>x</code>%」都是拿这些中位数算的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-attention/triton-rx-9070-xt-2026-12-23">门槛用到的数：同一个 SDPA、naive 在挑战的三张 hg.compare 表里各测一遍的中位数；HIP 路线那一次见 trial-attention/hip-rx-9070-xt-2026-12-23。探索三里 <code>num_stages</code> 那一条也出自这条记录。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/triton-rx-9070-xt-2026-12-23">探索二：autotune 真挑的两次（<code>key</code>、候选个数、挑了谁），和练习 1 的扫表（组数是 CU 数的 1、2、8 倍，八个候选的有效带宽）。交互图里「只挑一次」「每种各挑一次」是拿这些测出的数推的，没有另外跑 autotune。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-reliable-loop/shared-rx-9070-xt-2026-12-23">探索三的台账：参考记录里「屋顶调到 2」那一遍，四个候选的校验、配对改进、噪声带和裁决。候选的思考来自示意轨迹（教程作者写的），收不收是在真卡上配对测出来的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-wave-cooperation/hip-rx-9070-xt-2026-12-23">挑战那张表：同一个前缀和的 mine 拆成三个方向，大矩阵、小矩阵各一张 hg.compare 表。三颗星的标准答案由网页按这些中位数和门槛现算。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-9 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr10-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr10-hello__art {
  flex: none;
}

.tr10-hello__line {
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
.hg-shell.is-plain .tr10-hello__art {
  display: none;
}

.hg-shell.is-plain .tr10-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

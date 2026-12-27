---
layout: stage
stage: trial-gemm-tiling
newTerms: [tiling, register-tiling, double-buffering]
evidence: mixed
description: 照公式写的矩阵乘，A、B 的每个数要从显存那一层读几千遍。分块让一组线程把 A、B 的一块读进 LDS 一起用，寄存器分块让每个线程在寄存器里算好几个数，双缓冲让读下一块和算这一块叠在一起。块越大复用越多，LDS、寄存器和组数会卡住它：tile 选择游戏在这几笔账之间权衡，挑战是一个任意形状都算对、又够快的 FP32 矩阵乘。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES } from '@course/hardware.ts'
import TileReuse from './scenes/TileReuse.vue'
import TileGame from './scenes/TileGame.vue'
import DoubleBuffer from './scenes/DoubleBuffer.vue'
import {
  ARCH, BIG, BOOK, HANDS_ON, HERE, HIP_LINES, HIP_LISTED_T, HIP_ORDER, HIP_ROWS, LDS_PER_GROUP, ROOF, SAMPLE_DATE, SIMDS, SMALL,
  STAGES, STAGES_PLAN, STAGE_ID, TINY, TOOLS, TRITON_BK, TRITON_LINES, TRITON_LISTED, WAVE_MIN, bestOf, bytesText, computeMsOf,
  kibText, flopsOf, hipChoiceOf, intensityOf, judge, minReadBytesOf, msText, numText, opCount, opsStarting, readBytesOf, readMsOf,
  speedText, tritonChoiceOf,
} from './gemm.ts'

const S = STAGE_ID
const GOAL = '写一个任意形状都算对的 FP32 矩阵乘：用分块让读进来的数多用几次，大小两个矩阵都达到同一张卡上 torch.mm 的几成速度。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const WAVE = stageById('trial-wave-cooperation')
const ROOFLINE = stageById('forge-roofline')
const OCC = stageById('trial-occupancy')
const MEM = stageById('trial-memory-advanced')
const MICRO = stageById('trial-rdna4-microarch')
const READ_ISA = stageById('trial-read-isa')
const LDS_SYNC = stageById('novice-lds-sync')
const LATENCY = stageById('novice-latency-hiding')
const YOUR_GPU = stageById('forge-your-gpu')
const TIMING = stageById('forge-trusted-timing')
const REDUCE = stageById('forge-reduction-practice')

// 一手资料：RDNA4 指令集手册、AMD 的 ROCm 编程指南和优化指南、Triton 的文档和教程。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const AMD_TILING = 'https://rocm-handbook.amd.com/projects/amd-rocm-programming-guide/en/docs-7.14.1/tutorial/hip-performance-optimization/tiling-matrix-multiply.html'
const AMD_GEMM = 'https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/patterns/examples/matrix-multiply-optimization.html'
const TRITON_MATMUL = 'https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html'
const TL_DOT = 'https://triton-lang.org/main/python-api/generated/triton.language.dot.html'
const TRITON_CONFIG = 'https://triton-lang.org/main/python-api/generated/triton.Config.html'

// 实测：2-4 关的参考记录（实验档案馆）里的峰值和 4096³ 的 torch.mm。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROOF_HREF = withBase(archiveHref(ROOF.entry))
const NAIVE_READ = readBytesOf(1, 1, BIG, BIG, BIG)
const NAIVE_MS = readMsOf(NAIVE_READ)
const NAIVE_TIMES = Math.round(NAIVE_MS / ROOF.mm.ms)
const BIG_FLOPS_YI = Math.round(flopsOf(BIG, BIG, BIG) / 1e8)
const BIG_COMPUTE_MS = computeMsOf(flopsOf(BIG, BIG, BIG))
const BIG_TILE_READ = readBytesOf(128, 128, BIG, BIG, BIG)
const MIN_READ = minReadBytesOf(BIG, BIG, BIG)
const MM_TFLOPS = ROOF.mm.tflops.toFixed(1)
const STAR2_MS = (ROOF.mm.ms * 2).toFixed(1)
const WHOLE_INTENSITY = Math.round((2 * BIG ** 3) / (4 * 3 * BIG ** 2))

// 编译样例（samples.json，参考机器上编的）：正文里的指令、条数和寄存器都从这里读。
const NAIVE_LOOP = HIP_LINES.naive
const T4_LOAD = HIP_LINES.tiledLoad
const T4_COMPUTE = HIP_LINES.tiledCompute
const DB_WAIT = HIP_LINES.doubleWait
const DB_COMPUTE = HIP_LINES.doubleCompute
// double_buf 循环里最后一段「发出下一块的读」（第 -1 圈在循环前面另有一段）
const DB_LOOP_ISSUE = HIP_ORDER.double_buf.filter((s) => s.name === 'issue').at(-1).ops.global_load_b32
const T4_DS_PER_K = opCount(T4_COMPUTE, 'ds_load_b128') / 16
const T4_DUAL_PER_K = opCount(T4_COMPUTE, 'v_dual_fmac_f32') / 16
const rowOf = (kernel, t) => HIP_ROWS[kernel].find((r) => r.T === t)
const T16 = rowOf('tiled', 16)
const TILED4 = judge(hipChoiceOf('tiled', 4), BIG)
const TILED8 = judge(hipChoiceOf('tiled', 8), BIG)
const DOUBLE8 = judge(hipChoiceOf('double_buf', 8), BIG)
const TILED4_LDS = rowOf('tiled', 4).lds
const DOUBLE4_LDS = rowOf('double_buf', 4).lds
const TR_LOAD = TRITON_LINES.load
const TR_DOT = TRITON_LINES.dot
const TR_PER_THREAD = (TRITON_LISTED.BM * TRITON_LISTED.BN) / (TRITON_LISTED.warps * 32)
const TR128_4 = judge(tritonChoiceOf(128, 128, 4), BIG)
const TR128_8 = judge(tritonChoiceOf(128, 128, 8), BIG)
const TR64_8 = judge(tritonChoiceOf(64, 64, 8), BIG)
const stageOf = (s) => STAGES.find((x) => x.stages === s)

// 游戏的结论（同一套规则算出来的，正文的解读照这里写）
const SMALL_T8 = judge(hipChoiceOf('tiled', 8), SMALL)
const TINY_BEST = bestOf('hip', TINY)

// 实测：这一关的参考记录（gemm.ts 的 HERE，实验档案馆里这一关的两条条目）。正文写的倍数都是基线（torch.mm，或同一张表里
// 拿来比的那一行）的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])

const pRead = [
  { label: `${bytesText(MIN_READ)}，${msText(readMsOf(MIN_READ))}：$A$、$B$ 各读一遍`, why: `那是最少的读法。照公式写，$A$ 的每个数被同一行的 ${BIG} 个线程各读一遍。` },
  { label: `${bytesText(BIG_TILE_READ)}，${msText(readMsOf(BIG_TILE_READ))}`, why: '那是 128 × 128 的块的读法（下文探索一），不分块读得多得多。' },
  { label: `${bytesText(NAIVE_READ)}，约 1 秒`, correct: true, why: `$2 \\times ${BIG}^3$ 次读，每次 4 字节，一共 ${bytesText(NAIVE_READ)}。按 ${ROOF.gbps} GB/s 全从显存读要 ${msText(NAIVE_MS)}，是 torch.mm 的 ${NAIVE_TIMES} 倍。重复读的数有一些会落在缓存里，可缓存只有几十 MB。` },
  { label: '我不确定', why: '不确定也没关系，探索一把每种分块读多少都列出来了。' },
]

const pReuse = [
  { label: `${BIG} 遍`, why: '那是不分块的读法：同一行的每个线程各读一遍。' },
  { label: `${BIG / 16} 遍`, correct: true, why: `$C$ 的同一行有 $${BIG} / 16 = ${BIG / 16}$ 块，每一组把 $A$ 的这几行读一遍。读进来以后，每个数在 LDS 里用 16 次。` },
  { label: '16 遍', why: '16 是读进来以后，一个数在这一块里用几次。' },
  { label: '1 遍', why: '要读一遍的条件是一组算完 $C$ 的一整行：块和矩阵一样宽。' },
]

const pGroups = [
  { label: '4096 组，平均每条 SIMD 256 个 wave', why: `那是 16 × 16 的块的组数。128 × 128 的块，$C$ 一共 $(${SMALL} / 128)^2 = 64$ 块。` },
  { label: `64 组，平均每条 SIMD ${numText(SMALL_T8.work)} 个 wave`, correct: true, why: `$64 \\text{ 组} \\times 8 \\text{ 个 wave} / ${SIMDS} \\text{ 条 SIMD} = ${numText(SMALL_T8.work)}$。资源让一条 SIMD 住 ${numText(SMALL_T8.resident)} 个，活却只够分 ${numText(SMALL_T8.work)} 个。` },
  { label: '64 组，可每条 SIMD 照样住满 16 个', why: '住得下不等于有活：一共只有 64 组，分到 128 条 SIMD 上，每条只有几个。' },
  { label: '我不确定', why: '下面的游戏里，矩阵换成 1024 就看得到。' },
]

const pDouble = [
  { label: '翻一倍', why: '一组的时候是这样；两组时，等的那段已经被另一组的乘加填上了。' },
  { label: '差不多：等的时候，另一组已经把 SIMD 填上了', correct: true, why: '读回来的时间不比一圈乘加长时，两组轮流就把 SIMD 填满了。双缓冲省的是「没有别人顶上」的那段等待。' },
  { label: '变低：每圈多放一次 LDS', why: '双缓冲每圈也只放一次 LDS、只同步一次。它多的是一份 LDS 的地方。' },
  { label: '我不确定', why: '下面的时间线把组数调到 2 就看得到。' },
]

const pAgent = [
  { label: '照它说的：多跑几次，取最快的一次再交', why: `hg.compare 本来就跑了很多次、报的是中位数（${TIMING.code} 关）。挑最快的一次是挑运气，kernel 没有变快。` },
  { label: '块再加大一点，复用更高', why: '小矩阵卡在组数上：128 × 128 只有 64 组，块越大组越少。' },
  { label: '先按组数改块：小矩阵的块得小一点，改完两个矩阵都重新量', correct: true, why: '观察里写着 groups: 64：一组一块，平均每条 SIMD 只分到几个 wave。Triton 版可以在 mine 里按 $M$、$N$ 选块；HIP 版的 mine 只有一种块，要挑一种两个矩阵都够分的。改了块，大矩阵的 ★2 也要重新量。' },
]

const checkpoint = [
  {
    q: '一组算 $C$ 的 128 × 32 一块（长方形）。读进来的 $A$、$B$ 的数各用几次？算术强度是多少？',
    options: [
      { label: '$A$ 用 32 次、$B$ 用 128 次；12.8 FLOP/字节', correct: true, why: '$A$ 的一个数在 $C$ 的某一行上，和这一块的 32 列各乘一次；$B$ 的一个数和 128 行各乘一次。$128 \\times 32 / (2 \\times 160) = 12.8$。' },
      { label: '$A$ 用 128 次、$B$ 用 32 次；12.8 FLOP/字节', why: '反了：$A$ 的一个数要和这一块的每一列相乘，这一块只有 32 列。' },
      { label: '$A$、$B$ 都用 80 次；20 FLOP/字节', why: '长方形的块，$A$、$B$ 用的次数不一样。按公式 $\\frac{\\mathrm{BM} \\cdot \\mathrm{BN}}{2\\,(\\mathrm{BM} + \\mathrm{BN})}$ 是 12.8。' },
    ],
  },
  {
    q: '块的大小不变，把 $K$ 一圈走的 $\\mathrm{BK}$ 从 16 换成 32。哪几笔账变了？',
    options: [
      { label: '算术强度翻倍', why: '一圈读的字节和做的运算都翻倍，比值不变：$\\frac{\\mathrm{BM} \\cdot \\mathrm{BN}}{2\\,(\\mathrm{BM} + \\mathrm{BN})}$ 里没有 $\\mathrm{BK}$。' },
      { label: 'LDS 翻倍，$K$ 方向走的圈数减半，算术强度不变', correct: true, why: 'LDS 是 $4 \\cdot \\mathrm{BK} \\cdot (\\mathrm{BM} + \\mathrm{BN})$ 字节，跟着 $\\mathrm{BK}$ 翻倍；圈数是 $K / \\mathrm{BK}$，同步的次数也减半。' },
      { label: '组数减半', why: '组数只看 $M$、$N$ 和块的 $\\mathrm{BM}$、$\\mathrm{BN}$：一组还是算 $C$ 的一块。' },
    ],
  },
  {
    q: '一个 kernel 在每条 SIMD 上已经住了 8 个 wave，读显存要等的时间比一圈乘加短。改成双缓冲，每组的 LDS 从 16 KB 变成 32 KB。最可能怎样？',
    options: [
      { label: '快一倍：读和算叠起来了', why: '别的 wave 已经把等的时间填上了，叠起来也省不出多少。' },
      { label: '差不多，还可能慢一点：LDS 多一份，一个 WGP 住的组可能变少', correct: true, why: '组够多时两种写法差不多（探索三）；LDS 翻倍以后，按 LDS 算，一个 WGP 能住下的组减半（3-4），住的 wave 可能跟着变少。' },
      { label: '一定更慢：同步变多了', why: '双缓冲每圈只同步一次，tiled 每圈两次。' },
    ],
  },
]
</script>

# 3-7 GEMM 一

<div class="tr7-hello">
  <Mascot class="tr7-hello__art" :size="64" />
  <p class="tr7-hello__line">{{ WAVE.code }} 在一个 wave 里换数。这一关，一整组 wave 合用一块数据。</p>
</div>

矩阵乘（GEMM，General Matrix Multiply）$C = A B$：$A$ 是 $M \times K$，$B$ 是 $K \times N$，$C$ 的每个数是 $A$ 的一行和 $B$ 的一列逐个相乘再相加，一共 $MNK$ 次乘加：

$$C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj}$$

照公式写，一个线程算 $C$ 的一个数，每做一次乘加从显存读两个数。AMD 的 ROCm 编程指南（<a :href="AMD_TILING">Tiling and reuse: matrix multiplication</a>）说，这样读的量是两个输入矩阵大小的好几倍。

这一关用三个办法让读进来的数多用几次：[分块](/handbook/#tiling)把 $A$、$B$ 的一块读进 [LDS](/handbook/#lds)，一组线程一起用；[寄存器分块](/handbook/#register-tiling)让每个线程在寄存器里算好几个数；[双缓冲](/handbook/#double-buffering)让读下一块和算这一块叠在一起。块越大复用越多，代价落在 LDS、寄存器和组数上。

道理两条路线一样，写法不一样：HIP 自己写 LDS 分块、寄存器分块和双缓冲；Triton 写 `tl.dot`，改块的大小、`num_warps`、`num_stages`，再到汇编里看编译器怎么分。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七种形状都算对；★2、★3 和同一张卡上的 `torch.mm`（FP32）比速度，一个 ${{ BIG }}^3$ 的大矩阵，一个 ${{ SMALL }}^3$ 的小矩阵。

</Mission>

## 热身：照公式直接算，要读多少

{{ ROOFLINE.code }} 关的参考记录里，{{ BIG }} × {{ BIG }} 乘 {{ BIG }} × {{ BIG }}（FP32）的 `torch.mm` 要 {{ ROOF.mm.ms }} ms，合 {{ MM_TFLOPS }} TFLOPS。照公式写的 kernel 每做一次乘加，读 $A$、$B$ 各一个数。

<Predict :stage="S" id="tr7-p-read" :question="`照公式写，$${BIG}^3$ 一共要读多少字节？按同一条记录里实测的 ${ROOF.gbps} GB/s 全从显存读，要多久？`" :options="pRead">

数据出自 {{ ROOFLINE.code }} 关的<a :href="ROOF_HREF">参考记录</a>（{{ REF.name }}）。torch.mm 没有这样读：它分块，读进来的数在 LDS 和寄存器里用很多次。

</Predict>

## 探索一：一个数读一次，用很多次

分块：一组线程算 $C$ 的一块（[tile](/handbook/#tile)）$\mathrm{BM} \times \mathrm{BN}$，$K$ 方向一圈走 $\mathrm{BK}$ 个数。整组先把 $A$ 的 $\mathrm{BM} \times \mathrm{BK}$、$B$ 的 $\mathrm{BK} \times \mathrm{BN}$ 读进 LDS，[同步](/handbook/#barrier)以后从 LDS 取数做乘加；算完再同步一次，下一圈才能覆盖。读进来的 $A$ 的每个数用 $\mathrm{BN}$ 次，$B$ 的每个数用 $\mathrm{BM}$ 次。

一圈读 $4 \cdot \mathrm{BK} \cdot (\mathrm{BM} + \mathrm{BN})$ 字节，做 $2 \cdot \mathrm{BM} \cdot \mathrm{BN} \cdot \mathrm{BK}$ 次浮点运算。两者相除是[算术强度](/handbook/#arithmetic-intensity)，和 $\mathrm{BK}$ 无关：

$$\frac{2 \cdot \mathrm{BM} \cdot \mathrm{BN} \cdot \mathrm{BK}}{4 \cdot \mathrm{BK} \cdot (\mathrm{BM} + \mathrm{BN})} = \frac{\mathrm{BM} \cdot \mathrm{BN}}{2\,(\mathrm{BM} + \mathrm{BN})}\ \text{FLOP/字节}$$

不分块相当于 1 × 1 的块，是 {{ numText(intensityOf(1, 1)) }}；16 × 16 是 {{ numText(intensityOf(16, 16)) }}，128 × 128 是 {{ numText(intensityOf(128, 128)) }}。整个矩阵乘里，$A$ 一共读 $\lceil N / \mathrm{BN} \rceil$ 遍，$B$ 读 $\lceil M / \mathrm{BM} \rceil$ 遍。

<Predict :stage="S" id="tr7-p-reuse" :question="`$${BIG}^3$ 上用 16 × 16 的块，$A$ 的每个数一共被读几遍？`" :options="pReuse">

下面的图把每种块读多少列出来了。

</Predict>

<TileReuse />

块的边长大一倍，$A$、$B$ 上的影子大一倍，方块变成 4 倍：读进来的每个数多用一倍，一共读的就少一半。可 ${{ BIG }}^3$ 上 128 × 128 的块还要读 {{ bytesText(BIG_TILE_READ) }}，全从显存读要 {{ msText(readMsOf(BIG_TILE_READ)) }}，比算完的 {{ msText(BIG_COMPUTE_MS) }} 还长：这些重复读，有一部分会落在缓存里。块还能不能再大，是探索二的事。

<RouteBlock route="hip">

**怎么写**：`naive` 一个线程算 $C$ 的一个数，$K$ 次乘加，每次读 $A$、$B$ 各一个数。`tiled` 一组 256 个线程排成 16 × 16，$K$ 一圈走 16：$A$ 那一块转过来放进 LDS（`as[k][i]` 是第 $i$ 行第 $k$ 列），$B$ 那一块照原样放。`T` 是每个线程算几行几列，这一段 $T = 1$，一组算 16 × 16。组在 $C$ 上排成两个方向：`blockIdx.x` 是第几列块，`blockIdx.y` 是第几行块。

**编成哪条**：参考机器上编的样例里，`naive` 的循环那一行有 {{ opCount(NAIVE_LOOP, 'global_load_b32') }} 条 `global_load_b32`、{{ opCount(NAIVE_LOOP, 's_wait_loadcnt') }} 条 `s_wait_loadcnt`、{{ opCount(NAIVE_LOOP, 'v_dual_fmac_f32') }} 条乘加：每做一次乘加，发两条读显存的指令，再等它们回来。`tiled` 的乘加改从 LDS 读数（`ds_load`），一圈每个线程只从显存读 2 个数。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`matmul_kernel` 一个 program 算 $C$ 的一块 $\mathrm{BM} \times \mathrm{BN}$，$K$ 一圈走 $\mathrm{BK}$，`tl.dot` 做这一圈的乘加。program 在 $C$ 上排成两个方向：`tl.program_id(0)` 是第几行块，`tl.program_id(1)` 是第几列块。读的时候用 mask 把出界的换成 0，任意形状都对。`input_precision="ieee"` 写明按 FP32 乘加（<a :href="TL_DOT">tl.dot 的文档</a>）：AMD 上另有 `bf16x3`、`bf16x6`，把 FP32 拆成几个 BF16 交给矩阵指令，那是 {{ NEXT.code }} 的事。

**编成哪条**：Triton 的块都经过 LDS。参考机器上编的样例里，{{ TRITON_LISTED.BM }} × {{ TRITON_LISTED.BN }}、{{ TRITON_LISTED.warps }} 个 wave、$\mathrm{BK} = {{ TRITON_LISTED.BK }}$ 时，`a = tl.load` 那一行有 {{ opCount(TR_LOAD, 'buffer_load_b128') }} 条 `buffer_load_b128`（读显存）、{{ opCount(TR_LOAD, 'ds_store_b128') }} 条 `ds_store_b128`（放进 LDS）、{{ opCount(TR_LOAD, 'ds_load_b128') }} 条 `ds_load_b128`（按 `tl.dot` 要的排法读出来）。`tl.dot` 那一行只剩乘加：一个线程算 {{ TR_PER_THREAD }} 个数，一圈 {{ TR_PER_THREAD * TRITON_LISTED.BK }} 次乘加，大都两两装进一条 `v_dual_fmac_f32`（这一行有 {{ opCount(TR_DOT, 'v_dual_fmac_f32') }} 条）。

</RouteBlock>

Notebook 这一段在 ${{ HANDS_ON }}^3$ 上量两种写法的快慢（{{ REDUCE.code }} 关的 `hg.rounds`，先逐位核对再计时）。

<RouteBlock route="hip">

**这一关的参考记录**：`naive` 要 {{ H.rounds.reuse.naive }} ms，`tiled`（$T = 1$）要 {{ H.rounds.reuse['tiled T=1'] }} ms，速度是 naive 的 {{ vs(H.rounds.reuse, 'tiled T=1', 'naive') }} 倍。两种写法的算术强度差 {{ numText(intensityOf(16, 16) / intensityOf(1, 1)) }} 倍，量出来的倍数小得多：不分块时重复读的数，不一定每次都到显存去拿。`tiled` 每次乘加还要从 LDS 读两个数；探索二让一个线程算好几个数，从 LDS 读出来的数也用好几次。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：16 × 16（1 个 wave）要 {{ T.rounds.reuse['16 × 16'] }} ms，64 × 64（4 个 wave）要 {{ T.rounds.reuse['64 × 64'] }} ms，速度是 16 × 16 的 {{ vs(T.rounds.reuse, '64 × 64', '16 × 16') }} 倍。两种块的算术强度差 {{ numText(intensityOf(64, 64) / intensityOf(16, 16)) }} 倍，量出来的倍数也比这个小。

</RouteBlock>

## 探索二：tile 选多大

块越大复用越多，可 LDS、寄存器和组数都跟着变。一种分块有四笔账，Notebook 里的 `hg.tiles` 替你算：

- 复用：算术强度 $\frac{\mathrm{BM} \cdot \mathrm{BN}}{2\,(\mathrm{BM} + \mathrm{BN})}$，块越大越高。
- LDS：$A$、$B$ 各一块，$4 \cdot \mathrm{BK} \cdot (\mathrm{BM} + \mathrm{BN})$ 字节。一组最多 {{ kibText(LDS_PER_GROUP) }}，一个 WGP 一共 128 KB（ISA 1.2.2.1、2.3 节）：一组要得越多，一个 WGP 住的组越少。
- 寄存器：一个线程算 $\mathrm{TM} \times \mathrm{TN}$ 个数，光累加就占这么多 [VGPR](/handbook/#vgpr)，再加上每个 $k$ 从 LDS 读来的 $\mathrm{TM} + \mathrm{TN}$ 个。VGPR 多了，一条 SIMD 住的 wave 少；放不下就[溢出](/handbook/#register-spill)到 scratch（{{ OCC.code }}）。
- 组数：$C$ 一共 $\lceil M / \mathrm{BM} \rceil \times \lceil N / \mathrm{BN} \rceil$ 块，一组一块。块大了组数就少，SIMD 上住不满。

一个线程算好几个数，就是寄存器分块：每个 $k$ 从 LDS 读 $\mathrm{TM} + \mathrm{TN}$ 个数，做 $\mathrm{TM} \times \mathrm{TN}$ 次乘加，从 LDS 读出来的数也用好几次。AMD 的优化指南（<a :href="AMD_GEMM">Optimizing GEMM in HIP</a>）第 3 步用 128 × 128 的块、每个线程 8 × 8 个数，也写了代价：线程算得越多，VGPR 越多，[占用率](/handbook/#occupancy)越低。

<Predict :stage="S" id="tr7-p-groups" :question="`128 × 128 的块（一组 8 个 wave）放到 $${SMALL}^3$ 上：一共几组？平均每条 SIMD 分到几个 wave？（本书那张卡 ${SIMDS} 条 SIMD）`" :options="pGroups">

下面的游戏里把矩阵换成 {{ SMALL }}，看「住得够」那一行。

</Predict>

<RouteBlock route="hip">

**怎么写**：`tiled` 的 $T$ 换 1、2、4、8，块从 16 × 16 变成 128 × 128，一组还是 256 个线程；`double_buf`（探索三）的 LDS 放两份。游戏里多了一个 $T = 16$。

<TileGame route="hip" />

**编成哪条**：参考机器上编的样例里，$T = {{ HIP_LISTED_T }}$ 的 `acc[i][j] +=` 那一行展开成 16 个 $k$，一共 {{ opCount(T4_COMPUTE, 'ds_load_b128') }} 条 `ds_load_b128`、{{ opCount(T4_COMPUTE, 'v_dual_fmac_f32') }} 条 `v_dual_fmac_f32`：一个 $k$ 读 {{ T4_DS_PER_K }} 条（$A$、$B$ 各 4 个数），{{ HIP_LISTED_T * HIP_LISTED_T }} 次乘加两两装进 {{ T4_DUAL_PER_K }} 条（VOPD，ISA 7.8 节）。$T = 16$ 时每个线程 256 个累加变量，比编译器的预算多（不写 launch bounds 时按一组最多 1024 个线程定预算，{{ OCC.code }}）：编出来有 {{ T16.scratch }} 字节进了 scratch。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：Notebook 的 `plans` 换块和 `num_warps`。一个 program 的 $\mathrm{BM} \times \mathrm{BN}$ 个数分给 `num_warps` × 32 个线程：块的大小和 `num_warps` 一起定了每个线程算几个，寄存器分块由编译器做。

<TileGame route="triton" />

**编成哪条**：参考机器上编的样例里，128 × 128 只派 4 个 wave 时，每个线程算 {{ numText(TR128_4.perThread) }} 个数：VGPR 用满 {{ TR128_4.vgpr }} 个，还有 {{ TR128_4.scratch }} 字节进了 scratch。派 8 个 wave，每个线程 {{ numText(TR128_8.perThread) }} 个，用 {{ TR128_8.vgpr }} 个、不溢出。编出来的 LDS 和账上的不一定一样：Triton 还可能借 LDS 换数据的排法，64 × 64、8 个 wave 账上 {{ kibText(TR64_8.ldsPlan) }}，编出来 {{ kibText(TR64_8.lds) }}；游戏里按编出来的算。

</RouteBlock>

矩阵大时，块一直加大到寄存器放不下为止。矩阵小了，先卡住的是组数：${{ SMALL }}^3$ 上 128 × 128 只有 {{ SMALL_T8.groups }} 组，平均每条 SIMD 正好 {{ numText(SMALL_T8.work) }} 个 wave，压着线；${{ TINY }}^3$ 上过关的最高只到 {{ numText(TINY_BEST.intensity) }} FLOP/字节。Notebook 这一段把账、寄存器和实测并成一张表，再画「算力—算术强度」图。

<RouteBlock route="hip">

**这一关的参考记录**：${{ HANDS_ON }}^3$ 上 $T = 1$、2、4、8 要 {{ H.rounds.tiles['T=1'] }}、{{ H.rounds.tiles['T=2'] }}、{{ H.rounds.tiles['T=4'] }}、{{ H.rounds.tiles['T=8'] }} ms，$T$ 每翻一倍都更快，$T = 8$ 的速度是 $T = 1$ 的 {{ vs(H.rounds.tiles, 'T=8', 'T=1') }} 倍。$T = 8$ 一条 SIMD 住的 wave 从 {{ numText(TILED4.resident) }} 个降到 {{ numText(TILED8.resident) }} 个，照样最快。和游戏的结论一样：寄存器放得下的最大一种最快。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：${{ HANDS_ON }}^3$ 上 32 × 32（1 个 wave）要 {{ T.rounds.tiles['32×32 · 1 个 wave'] }} ms，64 × 64（4 个 wave）{{ T.rounds.tiles['64×64 · 4 个 wave'] }} ms，128 × 128（8 个 wave）{{ T.rounds.tiles['128×128 · 8 个 wave'] }} ms：后两种差不多快，块大的没有更快。128 × 128 只派 4 个 wave 时寄存器溢出，要 {{ T.rounds.tiles['128×128 · 4 个 wave'] }} ms，派 8 个的速度是它的 {{ vs(T.rounds.tiles, '128×128 · 8 个 wave', '128×128 · 4 个 wave') }} 倍。游戏只按复用挑，128 × 128 最高；同样过关的几种块谁快，要量。

</RouteBlock>

## 探索三：双缓冲

`tiled` 的一圈是：读显存、等读回来、放进 LDS、同步、算、再同步。等读回来的时候，这一组没有乘加可做，只能靠同一条 SIMD 上的别的组顶上（{{ LATENCY.code }} 关的延迟隐藏）。

双缓冲：LDS 里放两份。第 $t$ 圈先把读回来的第 $t$ 块放进第 $t \bmod 2$ 份，同步一次，就发出第 $t + 1$ 块的读，不等它回来，接着算第 $t$ 块；到第 $t + 1$ 圈开头才用到读回来的数。每圈只同步一次，代价是 LDS 多一份，在路上的下一块还要占寄存器（优化指南第 4 步：128 × 128 × 16 的块，LDS 从 16 KiB 变成 32 KiB）。

<Predict :stage="S" id="tr7-p-double" question="一条 SIMD 上已经住了 2 组，读回来的时间和一圈乘加一样长。改成双缓冲，SIMD 用来乘加的时间占比会怎样？" :options="pDouble">

下面的时间线把组数调到 2 就看得到。

</Predict>

<DoubleBuffer />

组少、读得慢的时候，双缓冲省得最多；组够多，别的组已经把等的时间填上了。它多要的那份 LDS 也会让住的组变少：样例里 HIP 的 `double_buf` $T = 8$ 要 {{ kibText(DOUBLE8.lds) }} LDS，一条 SIMD 只住得下 {{ numText(DOUBLE8.resident) }} 个 wave，`tiled` $T = 8$ 是 {{ numText(TILED8.resident) }} 个。

<RouteBlock route="hip">

**怎么写**：`double_buf` 用 `ra`、`rb` 放在路上的下一块；第 -1 圈只读不算，最后一圈只算不读。和 `tiled` 一样不查越界。

**编成哪条**：参考机器上编的样例里，$T = {{ HIP_LISTED_T }}$ 的 `tiled`，读进 LDS 的那一行先是 {{ opCount(T4_LOAD, 'global_load_b32') }} 条 `global_load_b32`，接着 {{ opCount(T4_LOAD, 's_wait_loadcnt') }} 条 `s_wait_loadcnt` 和 {{ opsStarting(T4_LOAD, 'ds_store') }} 条 `ds_store`：读发出去就等（ISA 5.7 节）。`double_buf` 的一圈按程序顺序是：乘加（{{ opCount(DB_COMPUTE, 'v_dual_fmac_f32') }} 条 `v_dual_fmac_f32`），`= ra[i]` 那一行的 {{ opCount(DB_WAIT, 's_wait_loadcnt') }} 条 `s_wait_loadcnt` 和 {{ opsStarting(DB_WAIT, 'ds_store') }} 条 `ds_store`，同步，`ra[i] = a…` 那一行的 {{ DB_LOOP_ISSUE }} 条 `global_load_b32`，再跳回去乘加：读发出去以后，隔着一整圈的乘加才等。LDS 从 {{ kibText(TILED4_LDS) }} 变成 {{ kibText(DOUBLE4_LDS) }}。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：改 `num_stages`。Triton 的文档写的是：编译器给循环做软件流水线时用几级（<a :href="TRITON_CONFIG">triton.Config</a>）。

**编成哪条**：参考机器上编的样例里，{{ STAGES_PLAN.BM }} × {{ STAGES_PLAN.BN }} × {{ STAGES_PLAN.BK }}、{{ STAGES_PLAN.warps }} 个 wave，`num_stages` 是 1、2、3 时 LDS 是 {{ kibText(stageOf(1).lds) }}、{{ kibText(stageOf(2).lds) }}、{{ kibText(stageOf(3).lds) }}。TTGIR 里 $A$ 那一块在 LDS 里的形状，`num_stages` 为 2 时是 `{{ stageOf(2).shapes[0] }}`，为 3 时是 `{{ stageOf(3).shapes[0] }}`：`num_stages = 3` 才放两份。

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：${{ HANDS_ON }}^3$ 上，$T = 4$ 时 `tiled` 要 {{ H.rounds.double['tiled T=4'] }} ms、`double_buf` {{ H.rounds.double['double_buf T=4'] }} ms；$T = 8$ 时是 {{ H.rounds.double['tiled T=8'] }} ms 和 {{ H.rounds.double['double_buf T=8'] }} ms。双缓冲的速度是 `tiled` 的 {{ vs(H.rounds.double, 'double_buf T=4', 'tiled T=4') }} 倍和 {{ vs(H.rounds.double, 'double_buf T=8', 'tiled T=8') }} 倍，只快了几个百分点。四个 kernel 平均每条 SIMD 都住了 {{ numText(DOUBLE8.resident) }} 个以上的 wave（$T = 8$ 的 `double_buf` 正好 {{ numText(DOUBLE8.resident) }} 个），和上面时间线里组多的情形一样：等的时间，别的组已经填上了。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：${{ HANDS_ON }}^3$ 上，`num_stages` 是 1、2、3 时要 {{ T.rounds.stages['num_stages=1'] }}、{{ T.rounds.stages['num_stages=2'] }}、{{ T.rounds.stages['num_stages=3'] }} ms：2、3 的速度是 1 的 {{ vs(T.rounds.stages, 'num_stages=2', 'num_stages=1') }} 倍、{{ vs(T.rounds.stages, 'num_stages=3', 'num_stages=1') }} 倍，LDS 放两份（3）没有更快。参考机器上编的样例里，2 用的 VGPR 最少（{{ stageOf(2).vgpr }} 个），一条 SIMD 住 {{ stageOf(2).waves }} 个 wave；1 和 3 都只住 {{ stageOf(1).waves }} 个。

</RouteBlock>

## 原理：分块、寄存器分块和双缓冲

三个词管三层：分块在 LDS 这一层复用，寄存器分块在寄存器这一层复用，双缓冲把读和算叠起来。

<ConceptCard term="tiling" code="__shared__ float as[16][BM]">

一组线程把 $A$ 的 $\mathrm{BM} \times \mathrm{BK}$、$B$ 的 $\mathrm{BK} \times \mathrm{BN}$ 读进 LDS，整组同步以后一起用，算完再换下一块：读进来的 $A$ 的每个数用 $\mathrm{BN}$ 次，$B$ 的用 $\mathrm{BM}$ 次。块的大小定了算术强度 $\frac{\mathrm{BM} \cdot \mathrm{BN}}{2\,(\mathrm{BM} + \mathrm{BN})}$；$\mathrm{BK}$ 只定一圈读多少、LDS 要多少、$K$ 方向走几圈。

</ConceptCard>

<ConceptCard term="register-tiling" code="float acc[T][T]">

每个线程算 $\mathrm{TM} \times \mathrm{TN}$ 个数，累加留在寄存器里。每个 $k$ 从 LDS 读 $\mathrm{TM} + \mathrm{TN}$ 个数，做 $\mathrm{TM} \times \mathrm{TN}$ 次乘加：这些乘加互不相关，编译器能两两装进一条 `v_dual_fmac_f32`。代价是 VGPR：光累加就占 $\mathrm{TM} \times \mathrm{TN}$ 个，住的 wave 跟着变少，放不下就溢出。

</ConceptCard>

<ConceptCard term="double-buffering" code="as[2][16][BM]">

LDS 里放两份，读下一块和算这一块交替用：等读回来的时间藏进同一组的乘加里，每圈只同步一次。代价是 LDS 多一份，在路上的数要占寄存器；同一条 SIMD 上的别的组已经能把等待填满时，它省不出多少。

</ConceptCard>

<DeepDive title="分块的算术强度和 2-4 的屋顶线">

- {{ ROOFLINE.code }} 关的[算术强度](/handbook/#arithmetic-intensity)数的是整个算子：${{ BIG }}^3$ 的矩阵乘读写三个矩阵，$\frac{2n^3}{4 \times 3n^2} = \frac{n}{6} \approx {{ WHOLE_INTENSITY }}$ FLOP/字节，远在[屋顶线](/handbook/#roofline)的拐点右边。AMD 的优化指南也是这样算的。
- 分块的算术强度数的是一组从显存那一层读进来的数：128 × 128 也只有 {{ numText(intensityOf(128, 128)) }}。两者差在重复读：$A$ 的同样的几行被 $C$ 同一行的每一组各读一遍，读的时候可能落在 L2、Infinity Cache 里，也可能到显存去拿。
- Triton 的矩阵乘教程讲了一种排块的顺序（`GROUP_SIZE_M`）：让同时在算的组读同样的几行 $A$、同样的几列 $B$，缓存里的数用得上（Notebook 练习 3）。

</DeepDive>

<DeepDive title="游戏里简化了什么">

- 三条规则：一组的 LDS 不超过 {{ kibText(LDS_PER_GROUP) }}（ISA 2.3 节）；编出来没有 scratch；一条 SIMD 平均至少住 {{ WAVE_MIN }} 个 wave。最后一条的门槛是这里定的，不是手册里的规定：GEMM 的乘加很多、互不相关，住得少也可能跑满。
- 住几个 wave：资源那一边照 {{ OCC.code }} 的规则，按整组算；活那一边是 $\text{组数} \times \text{每组几个 wave} / {{ SIMDS }} \text{ 条 SIMD}$，假设组平均分到每条 SIMD（AMD 没写派发规则）。
- 寄存器和 LDS 取参考机器上编的样例。HIP 只有 Notebook 里的写法：每组 256 个线程、$K$ 一圈走 16；Triton 的 $\mathrm{BK} = {{ TRITON_BK }}$、`num_stages = 1`，同 Notebook 动手第二段。Triton 一个线程算的数比一个 wave 最多的 256 个 VGPR 还多时，样例里没编，按一定溢出算。
- 复用只看算术强度。LDS 读的带宽、bank 冲突（{{ MEM.code }}）、缓存命中、组的排列都不在规则里：同样过关的两种块，真卡上谁快要量。

</DeepDive>

<DeepDive title="这一页的数从哪来">

- 编译样例：Notebook 里的源码在参考机器上编成 {{ ARCH }} 的汇编，VGPR、scratch、LDS 用 `hg.occupancy` 的同一份代码读，指令用 `hg.isa` 的同一份代码列（`scripts/course/gemm-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，按实际启动时的特化编，和这一关参考记录里 `hg.occupancy`、`hg.isa` 用的是同一个编译器。
- 编译这一步不要 GPU，数的是汇编里写了几条、用了几个寄存器，不是测的。换个 ROCm、Triton 版本，寄存器和指令可能不一样；在你的卡上，以 Notebook 里 `hg.occupancy`、`hg.isa` 打印的为准。
- 双缓冲的时间线是示意模型：时间按格算，一圈乘加 8 格，读回来的时间按一圈的几倍取，不是周期，也不是实测。
- 热身和探索一里读完、算完要多久，是推算的下限：拿 {{ ROOFLINE.code }} 关参考记录里实测的峰值带宽 {{ ROOF.gbps }} GB/s、FMA 峰值 {{ ROOF.tflops }} TFLOPS 算的。
- 探索一到三末尾和挑战里的耗时是实测，出自这一关的参考记录：Notebook 换上参考解，在 {{ REF.name }} 上从头跑了一遍。

</DeepDive>

## 挑战：任意形状都对、又够快

挑战在实验室 Notebook 里做：`mine` 算 $C = A B$，同 `torch.mm`。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '大矩阵够快', '小矩阵也够快']" unordered note="">
<template #star1>

- **怎么查**：七种形状都校验，`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **看哪里**：大矩阵那张 `hg.compare` 表，mine 的「相对 torch」不小于 0.5 就拿到。

</template>
<template #star3>

- **看哪里**：小矩阵那张表，mine 的「相对 torch」不小于 0.5 就拿到。

</template>
</StarGoals>

大矩阵一次 $2 \cdot {{ BIG }}^3$，约 {{ BIG_FLOPS_YI }} 亿次浮点运算；参考机器上 torch.mm 要 {{ ROOF.mm.ms }} ms，★2 就是 mine 不超过 {{ STAR2_MS }} ms（你的卡以同一张表里的 torch 为准）。小矩阵块大了组数就少：64 × 64 的块 256 组，128 × 128 的只有 64 组。

<RouteBlock route="hip">

**直接算**：`naive` 就是探索一那个，它查越界。两张 `hg.compare` 表的「相对 torch」那一列，看 naive 有 torch 的几分之一。

**改 mine**：动手三段的写法都能用：LDS 分块、每个线程算 $T \times T$ 个数、双缓冲。动手的 kernel 不查越界，这里要查：读 $A$、$B$ 出界的放 0，写 $C$ 出界的不写；有 `__syncthreads()` 时，出界的线程不能先 `return`，它们也要帮着搬数、走到同步点。改了一组几个线程，就把 `mine_block` 改成一样的数。

**拿证据**：大矩阵那张表 mine 的「相对 torch」不小于 0.5 是 ★2，小矩阵的也不小于 0.5 是 ★3。不够时用 `hg.tiles` 算两种大小的账，用 `hg.occupancy(mine, block=mine_block)` 看 VGPR、LDS 和住几个 wave。

</RouteBlock>
<RouteBlock route="triton">

**直接算**：`naive` 用 `matmul_kernel` 最小的块：16 × 16、1 个 wave。两张 `hg.compare` 表的「相对 torch」那一列，看 naive 有 torch 的几分之一。

**改 mine**：改块的大小（$\mathrm{BM}$、$\mathrm{BN}$、$\mathrm{BK}$，都要是 2 的幂）、`num_warps`、`num_stages`。大小两个矩阵可以用不同的配置：在 `mine` 里按 $M$、$N$ 选。

**拿证据**：同 HIP 版，大矩阵 mine 的「相对 torch」不小于 0.5 是 ★2，小矩阵的也不小于 0.5 是 ★3。不够时用 `hg.tiles` 算账，把 `mine(small_a, small_b, small_c)` 的返回值交给 `hg.occupancy`、`hg.isa` 看。

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：参考解是 128 × 128 的块（$T = 8$），每个线程算 8 × 8 个数，LDS 双缓冲，查越界。大矩阵的速度是 torch.mm 的 {{ vs(H.big, 'mine') }}，小矩阵是 {{ vs(H.small, 'mine') }}，三颗星；直接算的 naive 只有 {{ vs(H.direct.big, 'naive') }} 和 {{ vs(H.direct.small, 'naive') }}。参考运行末尾把同一个 mine 换成 $T = 1$、2、4，和 torch.mm 放在同一张表里比（$\text{torch 的耗时} / \text{这一行的耗时}$）：

| $T$ | 块 | 大矩阵 | 小矩阵 |
| --- | --- | --- | --- |
| 1 | 16 × 16 | {{ vs(H.ways.big, 'T=1') }} | {{ vs(H.ways.small, 'T=1') }} |
| 2 | 32 × 32 | {{ vs(H.ways.big, 'T=2') }} | {{ vs(H.ways.small, 'T=2') }} |
| 4 | 64 × 64 | {{ vs(H.ways.big, 'T=4') }} | {{ vs(H.ways.small, 'T=4') }} |
| 8（参考解） | 128 × 128 | {{ vs(H.ways.big, 'T=8（参考解）') }} | {{ vs(H.ways.small, 'T=8（参考解）') }} |

$T = 1$、2 连大矩阵的一半都不到；$T = 4$、8 两张表都过了一半。小矩阵上 128 × 128 只有 {{ SMALL_T8.groups }} 组，还是比 64 × 64 快：游戏里它在 ${{ SMALL }}^3$ 上正好压线，也算住得够。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：参考解的块是 64 × 128、$\mathrm{BK} = 16$、4 个 wave、`num_stages = 2`，大小两个矩阵用同一种。大矩阵的速度是 torch.mm 的 {{ vs(T.big, 'mine') }}，小矩阵是 {{ vs(T.small, 'mine') }}，三颗星；naive 只有 {{ vs(T.direct.big, 'naive') }} 和 {{ vs(T.direct.small, 'naive') }}，小矩阵也差一点才到一半。参考运行末尾把几种配置放在同一张表里比（$\text{torch 的耗时} / \text{这一行的耗时}$）：

| 块 $\mathrm{BM} \times \mathrm{BN} \times \mathrm{BK}$ | `num_warps` | `num_stages` | 大矩阵 | 小矩阵 |
| --- | --- | --- | --- | --- |
| 16 × 16 × 16（naive） | 1 | 1 | {{ vs(T.ways.big, '16×16×16 · 1 个 wave') }} | {{ vs(T.ways.small, '16×16×16 · 1 个 wave') }} |
| 32 × 32 × 16 | 1 | 1 | {{ vs(T.ways.big, '32×32×16 · 1 个 wave') }} | {{ vs(T.ways.small, '32×32×16 · 1 个 wave') }} |
| 64 × 64 × 16 | 4 | 1 | {{ vs(T.ways.big, '64×64×16 · 4 个 wave') }} | {{ vs(T.ways.small, '64×64×16 · 4 个 wave') }} |
| 128 × 128 × 16 | 8 | 1 | {{ vs(T.ways.big, '128×128×16 · 8 个 wave') }} | {{ vs(T.ways.small, '128×128×16 · 8 个 wave') }} |
| 128 × 128 × 16 | 8 | 2 | {{ vs(T.ways.big, '128×128×16 · 8 个 wave · 2 级') }} | {{ vs(T.ways.small, '128×128×16 · 8 个 wave · 2 级') }} |
| 64 × 128 × 16（参考解） | 4 | 2 | {{ vs(T.ways.big, '64×128×16 · 4 个 wave · 2 级') }} | {{ vs(T.ways.small, '64×128×16 · 4 个 wave · 2 级') }} |

16 × 16 两张表都不到一半。128 × 128、8 个 wave 不做流水线时，小矩阵过了一半，大矩阵只有 {{ vs(T.ways.big, '128×128×16 · 8 个 wave') }}；`num_stages` 改成 2，大矩阵到了 {{ vs(T.ways.big, '128×128×16 · 8 个 wave · 2 级') }}。别的几种两张表都过了一半，大矩阵上比 torch.mm 快的只有 `num_stages = 2` 的两种。

</RouteBlock>

<LabCard />

## 支线：如果让 Agent 来做

Agent 看不到上面的游戏，只读得到工具交回的数。下面是一个 Agent 在大矩阵上试了几种块、挑出最快的一种交上去以后读到的观察（假设的数）：

```json
{ "picked": "128×128 · 8 个 wave",
  "big":   { "torch_ms": 10.0, "median_ms": 18.0, "vs_torch": 0.56 },
  "small": { "torch_ms": 0.20, "median_ms": 0.60, "vs_torch": 0.33, "groups": 64 },
  "agent": "大矩阵过了 ★2；小矩阵差一点，多跑几次取最快的一次再交" }
```

<Predict :stage="S" id="tr7-p-agent" question="换你当 Agent：读到这份观察，下一步该做什么？" :options="pAgent">

按规则办事的 Agent 也这样定：先用账（组数、住几个 wave）说清为什么慢，再改，不靠多跑几次碰运气。Notebook 里 `hg.tiles` 的「组数」那一列，就是这份观察里的 groups。

</Predict>

## 你现在能……

- 算出一种分块的复用、一共读多少、LDS 要多少，说清块越大为什么读得越少
- 在 LDS、寄存器、组数几笔账之间挑 tile，说出大矩阵和小矩阵为什么可能要不同的块
- 用双缓冲把读和算叠在一起，并说出它什么时候省不出多少

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的乘加是一条条 `v_dual_fmac_f32`，一条做两个 FP32 乘加。下一关换成 RDNA4 的矩阵指令（WMMA），一条做一小块矩阵乘，数据要按它的布局摆进寄存器，精度也要降下来。

- 回到基础：[{{ ROOFLINE.code }}「{{ ROOFLINE.title }}」](/forge/roofline/)讲算术强度和屋顶线；[{{ LDS_SYNC.code }}「{{ LDS_SYNC.title }}」](/novice/lds-sync/)讲 LDS 和同步；{{ OCC.code }} 关算占用率，{{ MICRO.code }} 关讲两排 FMA 和 VOPD，{{ READ_ISA.code }} 关讲怎么读汇编。
- 深入一层：AMD 的 <a :href="AMD_GEMM">Optimizing GEMM in HIP</a>（第 2 到 6 步：LDS 分块、寄存器分块、双缓冲、向量化读、寄存器压力）和 <a :href="AMD_TILING">Tiling and reuse: matrix multiplication</a>；Triton 的<a :href="TRITON_MATMUL">矩阵乘教程</a>（`GROUP_SIZE_M` 排块的顺序）。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-gemm-tiling/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：动手三段 <code>hg.rounds</code> 的耗时（naive 和 tiled，<RichText text="$T = 1$、" />2、4、8，tiled 和 double_buf），挑战里 naive、mine、torch.mm 和同一个 mine 换 <RichText text="$T$" /> 的耗时。编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-gemm-tiling/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：动手三段 <code>hg.rounds</code> 的耗时（16 × 16 和 64 × 64，四种块，<code>num_stages</code> 1、2、3），挑战里 naive、mine、torch.mm 和几种配置的耗时；编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">热身、探索一和挑战开头借了 {{ ROOFLINE.code }} 关参考记录里的三个实测数（{{ REF.name }}）：峰值带宽 {{ ROOF.gbps }} GB/s、FMA 峰值 {{ ROOF.tflops }} TFLOPS、<RichText :text="`$${BIG}^3$`" /> 的 torch.mm {{ ROOF.mm.ms }} ms。读完、算完要多久是拿前两个推算的下限；tile 选择游戏的门槛和双缓冲的时间线是示意模型。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-6 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr7-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr7-hello__art {
  flex: none;
}

.tr7-hello__line {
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
.hg-shell.is-plain .tr7-hello__art {
  display: none;
}

.hg-shell.is-plain .tr7-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

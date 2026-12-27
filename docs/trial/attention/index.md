---
layout: stage
stage: trial-attention
newTerms: [attention, flash-attention, sdpa-backend]
evidence: mixed
description: attention 照公式算要先写出两个 N × L 的中间矩阵 S、P。这一关用在线 softmax 让一个 query 只记 m、l 和 acc 三样，再让一组 query 一起读 K、V、用 WMMA 连着算两次矩阵乘，S、P 只留在寄存器里；最后和照公式算的 naive、PyTorch 的 SDPA 比。挑战是一个任意长度都算对、又够快的 FP16 attention。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES, formatParam } from '@course/hardware.ts'
import { lazy } from '@kit/lazy.ts'
import {
  ARCH, BOOK, HANDS_ON, HERE, HIP_LINES, HIP_ROWS, HIP_STORES, LONG, MM16, ONLINE_D, ONLINE_KEYS, ROOF, SAMPLE_DATE, STAGE_ID,
  TOOLS, TRITON_LINES, TRITON_ROWS, keyBytes, kvPasses, matrixBytes, msText, opCount, opsStarting, queryBytes, readMsOf,
  speedText, tinyTex, trafficBytes, trafficOf,
} from './attention.ts'

// 四个交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const OnlineStepper = lazy(() => import('./scenes/OnlineStepper.vue'))
const MiddleMatrix = lazy(() => import('./scenes/MiddleMatrix.vue'))
const TileLayout = lazy(() => import('./scenes/TileLayout.vue'))
const AttentionBench = lazy(() => import('./scenes/AttentionBench.vue'))

const S = STAGE_ID
const GOAL = '写一个任意长度都算对的 FP16 attention：分数和权重都留在寄存器里，在长序列上比照公式算的快一倍，追上 SDPA 的一半。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = stageById(S).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const MATRIX = stageById('trial-gemm-matrix-cores')
const SOFTMAX = stageById('forge-softmax')
const FUSION = stageById('forge-fusion')
const WAVE = stageById('trial-wave-cooperation')
const OCC = stageById('trial-occupancy')
const COUNTERS = stageById('trial-counters-trace')
const MICRO = stageById('trial-rdna4-microarch')
const ROOFLINE = stageById('forge-roofline')
const REDUCE = stageById('forge-reduction-practice')
const YOUR_GPU = stageById('forge-your-gpu')

// 一手资料：RDNA4 指令集手册、FlashAttention 两篇论文、PyTorch 的文档和源码、Triton 的教程。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const FA = 'https://arxiv.org/abs/2205.14135'
const FA2 = 'https://arxiv.org/abs/2307.08691'
const ONLINE_PAPER = 'https://arxiv.org/abs/1805.02867'
const SDPA_DOC = 'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html'
const SDPA_KERNEL = 'https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html'
const ROCM_FA = 'https://docs.pytorch.org/docs/stable/backends.html#torch.backends.cuda.preferred_rocm_fa_library'
const SDP_UTILS = 'https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/sdp_utils_cpp.h'
const SDPA_MATH = 'https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/attention.cpp'
const AOTRITON = 'https://github.com/ROCm/aotriton'
const TRITON_FA = 'https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html'

// 本书那张卡的参数（hardware.json）
const RX = HARDWARE_DEVICES['rx-9070-xt'].params
const L2 = formatParam(RX.l2Cache)
const TLU = RX.tluPerSimd.value
const FMA_UNITS = RX.valuFma.value

// 实测：2-4 关的参考记录（实验档案馆）里的峰值带宽和 <RichText text="$4096^3$" /> 的 FP16 torch.mm。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROOF_HREF = withBase(archiveHref(ROOF.entry))

// 探索二、挑战的账（同 MiddleMatrix、hg.traffic 的数法）
const HANDS = trafficOf(HANDS_ON)
const LONG_T = trafficOf(LONG)
const Q_BYTES = trafficBytes(queryBytes(HANDS_ON))
const S_BYTES = trafficBytes(matrixBytes(HANDS_ON))
const S_TIMES = HANDS_ON.L / HANDS_ON.d
const KV_HEAD = trafficBytes((2 * keyBytes(HANDS_ON)) / HANDS_ON.heads)
// 一组管 16 个 query 时（HIP 的 tile16、Triton 的 16 × 16），K、V 一共读多少字节：每组读一遍整个 K、V
const KV16 = kvPasses(16) * 2 * keyBytes(HANDS_ON)

// 实测：这一关的参考记录（attention.ts 的 HERE，实验档案馆里这一关的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])
// hg.traffic 量的 naive 比推算的下限多百分之几
const over = (ms) => Math.round((ms / HANDS.naiveMs - 1) * 100)

// 编译样例（samples.json，参考机器上编的）：正文里的指令、寄存器都从这里读。
const ROW = HIP_LINES.row
const T16 = HIP_LINES.tile16
const TR_ROW = TRITON_LINES.row
const TR16 = '16×16 · 1 个 wave'
const TR64 = '64×64 · 4 个 wave'
const TR64_LINES = TRITON_LINES[TR64]

const pSize = [
  { label: `${Q_BYTES}：和 $Q$ 一样大`, why: `$Q$ 每个 head 是 $N \\times d$，$S$ 是 $N \\times L$：$L = ${HANDS_ON.L}$ 是 $d = ${HANDS_ON.d}$ 的 ${S_TIMES} 倍。` },
  { label: `${trafficBytes(HANDS.fusedBytes)}：$Q$、$K$、$V$、$O$ 加起来`, why: '那是融合以后最少要搬的：$Q$、$K$、$V$ 读一遍，$O$ 写一遍。' },
  { label: `${S_BYTES}：$Q$ 的 ${S_TIMES} 倍`, correct: true, why: `$${HANDS_ON.heads} \\times ${HANDS_ON.N} \\times ${HANDS_ON.L} \\times 2$ 字节。照公式算还有一个 $P = \\operatorname{softmax}(S)$，一样大，都要写进显存再读回来。` },
  { label: '我不确定', why: '下面探索二的计数器停在这组尺寸上，换 $N$ 看看它怎么涨。' },
]

const pAlpha = [
  { label: '不用管：$\\mathrm{acc}$ 是 $V$ 的加权和，和 $m$ 无关', why: '$\\mathrm{acc}$ 的每一项都是 $e^{s-m}\\,v$，是按旧的 $m$ 算的。$m$ 变了不跟着换，后来的项和前面的项基准不一样。' },
  { label: `和 $l$ 一样，乘 $\\alpha = e^{m-m'}$`, correct: true, why: `$l$、$\\mathrm{acc}$ 都是按 $m$ 当基准的和，换基准都乘 $e^{m-m'}$。读完 $o = \\mathrm{acc}/l$，基准约掉了。` },
  { label: '先除以旧的 $l$，再接着加', why: '除以 $l$ 留到读完最后一块再做（FlashAttention-2 3.1.1 节就这样省下每块的除法）。中途除了，$\\mathrm{acc}$ 成了加权平均，后面的块照原样加进来，权重就对不上了。' },
  { label: '存下读过的分数，读完再一起算', why: '那就回到了要存 $L$ 个分数的老路。在线算法只记 $m$、$l$、$\\mathrm{acc}$。' },
]

const pLanes = [
  { label: '1 个 lane：一个 lane 拿一整行 16 个', why: '一个 lane 只拿 $D$ 的 8 个数（8 个 VGPR），一行 16 个放不下。' },
  { label: '2 个 lane：lane $i$ 拿前 8 个 key，lane $i + 16$ 拿后 8 个', correct: true, why: `$S^\\top = KQ^\\top$ 的第 $i$ 列就是第 $i$ 个 query 的 16 个分数，$D$ 的一列在 lane $i$ 和 lane $i + 16$（${MATRIX.code} 关的排法）。` },
  { label: '16 个 lane，一个 lane 拿一个', why: '那是照写 $S = QK^\\top$ 时一行的样子：$D$ 按列分，第 $i$ 行散在 16 个 lane 上，求一行的最大值要换 4 次。' },
  { label: '我不确定', why: '下面的图里选一个 query 就看到了。' },
]

const checkpoint = [
  {
    q: '两组 wave 各读一半的 key，给同一个 query 算出 $(m_1, l_1, \\mathrm{acc}_1)$ 和 $(m_2, l_2, \\mathrm{acc}_2)$。合起来的 $l$ 是多少？',
    options: [
      { label: '$l_1 + l_2$', why: '两份的基准不一样：$l_1$ 按 $m_1$ 算，$l_2$ 按 $m_2$ 算，不能直接加。' },
      { label: '$m = \\max(m_1, m_2)$，$l = l_1 e^{m_1 - m} + l_2 e^{m_2 - m}$', correct: true, why: '先换到同一个基准再加，$\\mathrm{acc}$ 也一样，最后 $o = \\mathrm{acc}/l$。只有一个 query、$K$ 和 $V$ 很长时，把 $L$ 分给几组各算一份再合，靠的就是这一步（Notebook 练习 3）。' },
      { label: '$\\max(l_1, l_2)$', why: '$l$ 是指数和，两半的 key 都要算进去。' },
    ],
  },
  {
    q: '每个 head 从 64 维换成 128 维（$d = 128$），$N$、$L$ 不变。照公式算的中间矩阵 $S$ 变不变？融合的写法里，一个 query 要记的变不变？',
    options: [
      { label: '$S$ 大一倍，要记的不变', why: '$S$ 是 $N \\times L$，和 $d$ 没有关系。' },
      { label: '$S$ 不变；$\\mathrm{acc}$ 多一倍，寄存器更紧', correct: true, why: '$m$、$l$ 还是两个数，$\\mathrm{acc}$ 是 $d$ 个数。tile16 那样一个 wave 管 16 个 query 时，每个 lane 放 $\\mathrm{acc}$ 的 VGPR 从 32 个变成 64 个，一条 SIMD 住得下的 wave 可能变少（3-4 关的那笔账）。' },
      { label: '两个都不变', why: '$\\mathrm{acc}$ 是 $d$ 个数：$d$ 翻倍，它也翻倍。' },
    ],
  },
  {
    q: 'Triton 的 fused attention 教程把分数先乘上 $\\log_2 e$，再用 `exp2` 代替 `exp`。在线 softmax 的换基准还对吗？',
    options: [
      { label: `不对：$\\alpha$ 只能是 $e^{m-m'}$`, why: `底数换成 2，只要 $m$ 也按乘过 $\\log_2 e$ 的分数记，$\\alpha = 2^{m-m'}$ 和原来的 $\\alpha$ 是同一个数。` },
      { label: `对：$m$ 按乘过的分数记，$\\alpha = 2^{m-m'}$，读完 $\\mathrm{acc}/l$ 一样`, correct: true, why: '$e^x = 2^{x \\log_2 e}$。分数、$m$、$\\alpha$ 都换成以 2 为底，$l$、$\\mathrm{acc}$ 每一项的值不变，基准照样约掉。Notebook 练习 2 让你数换完以后一个指数还剩几条指令。' },
      { label: '对，但读完要再乘 $\\log_2 e$', why: '$l$、$\\mathrm{acc}$ 每一项的值和用 $e$ 时一样，$o = \\mathrm{acc}/l$ 不用再改。' },
    ],
  },
]
</script>

# 3-9 Attention

<div class="tr9-hello">
  <Mascot class="tr9-hello__art" :size="64" />
  <p class="tr9-hello__line">{{ MATRIX.code }} 的 WMMA 算一次矩阵乘。这一关连着算两次，中间的 softmax 不出寄存器。</p>
</div>

[attention](/handbook/#attention) 一个 head 算的是：

$$O = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

$Q$ 有 $N$ 个 query，$K$、$V$ 有 $L$ 个 key，每个 $d$ 维。照公式算分三步：$S = QK^\top/\sqrt{d}$，$P = \operatorname{softmax}(S)$，$O = PV$。$S$、$P$ 都是 $N \times L$，序列越长，它们比 $Q$、$K$、$V$、$O$ 大得越多。

这一关把三步放进一个 kernel，$S$、$P$ 一个数也不写进显存。{{ SOFTMAX.code }} 关的[在线 softmax](/handbook/#online-softmax) 让一个 query 读一块 key 就更新一次状态；分块让一组 query 一起读 $K$、$V$，用 {{ MATRIX.code }} 关的 WMMA 算。这就是 [FlashAttention](/handbook/#flash-attention)（<a :href="FA">Dao 等，2022</a>）的做法。

道理两条路线一样，写法不一样：HIP 用 WMMA 自己排数，Triton 写两个 `tl.dot`，到 TTGIR 和汇编里看编译器怎么排。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。做这一关要一块 RDNA4 的 GPU，环境在 {{ YOUR_GPU.code }} 关准备好了；没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七种形状都算对（FP16，$d = 64$）；★2、★3 在长序列上比（{{ LONG.heads }} 个 head，$N = L = {{ LONG.N }}$）：$\text{naive 的耗时} / \text{mine 的耗时}$ 不小于 {{ STAR2 }}，同一张卡上 $\text{SDPA 的耗时} / \text{mine 的耗时}$ 不小于 {{ STAR3 }}。

</Mission>

## 热身：中间矩阵有多大

Notebook 动手的数据是 {{ HANDS_ON.heads }} 个 head，$N = L = {{ HANDS_ON.N }}$，$d = {{ HANDS_ON.d }}$，FP16：$Q$、$K$、$V$、$O$ 各 {{ Q_BYTES }}。

<Predict :stage="S" id="tr9-p-size" question="照公式算的第一步 $S = QK^\top/\sqrt{d}$，一共有多大？" :options="pSize">

$N \times L$ 和 $N \times d$ 差的是 $L/d$ 倍。下面探索二的计数器里，换一换 $N$，看它涨得多快。

</Predict>

## 探索一：在线 softmax：一块一块地推

一个 query 只要记三样：见过的最大分数 $m$，以 $m$ 为基准的指数和 $l$，还有加权和 $\mathrm{acc}$（$d$ 个数）：

$$l = \sum_j e^{s_j - m}, \qquad \mathrm{acc} = \sum_j e^{s_j - m}\, v_j, \qquad o = \frac{\mathrm{acc}}{l}$$

前两样是 {{ SOFTMAX.code }} 关的 $m$、$l$，attention 多了 $\mathrm{acc}$；全部读完才除以 $l$，得到输出 $o$。

$K$、$V$ 一块一块地读。新读进一块，$m$ 变成 $m' = \max(m, \text{这一块的最大分数})$，旧的 $l$、$\mathrm{acc}$ 都乘 $\alpha = e^{m-m'}$ 换到新的基准上，再加上这一块的。FlashAttention 论文 3.1 节的算法就是这样边读边换；在线 softmax 本身出自 <a :href="ONLINE_PAPER">Milakov、Gimelshein</a>。

<Predict :stage="S" id="tr9-p-alpha" question="读进第 2 块，最大分数从 $m$ 变成了 $m'$。旧的 $\mathrm{acc}$ 该怎么办？" :options="pAlpha">

下面的单步演示里，把「step 的最后一行」换成「$\mathrm{acc}$ 不乘 $\alpha$」，看哪一块开始不对。

</Predict>

<OnlineStepper />

不管有多少个 key，一个 query 只记 $m$、$l$ 两个数和 $\mathrm{acc}$ 的 {{ ONLINE_D }} 个数，读完一块就能丢。一块 1 个 key 是 {{ SOFTMAX.code }} 关的写法，一块 {{ ONLINE_KEYS }} 个就是普通的 softmax，$o$ 都一样。Notebook 这一段让你自己写 `step`，`hg.online` 按同样的规则核对每一块。

## 探索二：中间矩阵：照公式算要搬多少

照公式算，$S$、$P$ 都要写进显存再读回来：动手的这组尺寸上，中间结果的读写是 $Q$、$K$、$V$、$O$ 加起来的 {{ Math.round(HANDS.tempBytes / HANDS.fusedBytes) }} 倍。{{ FUSION.code }} 关的 `hg.traffic` 数得出 naive 经过四个算子：`q @ k.mT` 写 $S$，除以 $\sqrt{d}$ 读 $S$、写一份新的，softmax 读它、写 $P$，`@ v` 读 $P$。

库实现是 <a :href="SDPA_DOC">F.scaled_dot_product_attention</a>（下文简称 SDPA）。它背后有几个 [SDPA 后端](/handbook/#sdpa-backend)：FLASH_ATTENTION、EFFICIENT_ATTENTION 把三步[融合](/handbook/#fusion)进一个 kernel，MATH 照公式一步一步算。FLASH_ATTENTION 在 ROCm 上默认用 AMD 的 <a :href="AOTRITON">AOTriton</a>（<a :href="ROCM_FA">preferred_rocm_fa_library 的说明</a>）。

<MiddleMatrix />

融合以后，$S$、$P$ 这些[中间结果](/handbook/#intermediate)一个也不进显存。按 {{ ROOFLINE.code }} 关<a :href="ROOF_HREF">参考记录</a>的峰值带宽推算，naive 光搬数据就要 {{ msText(HANDS.naiveMs) }} ms；融合的写法搬数据只要 {{ msText(HANDS.fusedReadMs) }} ms，剩下的是两次矩阵乘，按同一条记录里 FP16 torch.mm 的算力要 {{ msText(HANDS.computeMs) }} ms。瓶颈从搬数据换成了算。

FLASH_ATTENTION、EFFICIENT_ATTENTION 在 GPU 上只收四维的输入 `(batch, head, N, d)`，三维的只能走 MATH（PyTorch 源码 <a :href="SDP_UTILS">sdp_utils_cpp.h</a> 的 check_tensor_shapes），所以 Notebook 的数据多写了一维 batch。`hg.sdpa` 用 <a :href="SDPA_KERNEL">sdpa_kernel</a> 把每个后端指定一遍：能不能用、和 FP32 照公式算的差多少、不指定时默认挑哪个。

参考机器上三个后端都能用，不指定时默认挑 {{ H.sdpa.default }}，两条路线的参考记录一样。和 FP32 照公式算的比，FLASH_ATTENTION、EFFICIENT_ATTENTION 最多差 ${{ tinyTex(H.sdpa.errors.FLASH_ATTENTION) }}$；MATH 差得少一些（${{ tinyTex(H.sdpa.errors.MATH) }}$），它默认先把 FP16 的输入换成 FP32 再算（PyTorch 源码 <a :href="SDPA_MATH">attention.cpp</a> 的 `_scaled_dot_product_attention_math`）。

<RouteBlock route="hip">

**怎么写**：Notebook 的 `--preset attention_f16`：q、k、v、out 都是 FP16，kernel 拿到 `(q, k, v, o, N, L, scale)`，`scale` 是 $1/\sqrt{d}$；源码里写 `constexpr int BM`（一组管几个 query）和 `constexpr int D`，组数是 $\lceil N/\mathrm{BM} \rceil \times \text{head 数}$。`row` 一组 64 个线程，一个线程管一个 query：$K$、$V$ 一个 key 一个 key 地读，$m$、$l$ 和 `acc[64]` 都在这个线程的寄存器里，读完才除以 $l$、写一次 $O$。

**编成哪条**：参考机器上编的样例里，分数和乘 $V$ 都是 `v_fma_mix_f32`（FP16 的数直接进 FP32 的乘加），乘 $V$ 那一行写了 {{ opCount(ROW.values, 'v_fma_mix_f32') }} 条，一个维度一条；整个 kernel 没有一条 WMMA。VGPR {{ HIP_ROWS.row.vgpr }} 个，一条 SIMD 住 {{ HIP_ROWS.row.waves }} 个 wave；往显存写的 {{ HIP_STORES.row.all }} 条都在最后写 $O$ 的那一行。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`row_kernel` 一个 program 管一个 query，一圈读 $\mathrm{BN} = {{ TRITON_ROWS.row.BN }}$ 个 key：分数用乘加再求和（`tl.sum(k * q[None, :], 1)`），没有 `tl.dot`。$m$、$l$、$\mathrm{acc}$ 都是这个 program 的局部变量，读完才写一次 $O$。

**编成哪条**：参考机器上编的样例里，分数那一行写了 {{ opCount(TR_ROW.scores, 'v_fma_mix_f32') }} 条 `v_fma_mix_f32`；求这一圈的最大值要在 lane 之间换数（{{ opCount(TR_ROW.max, 'v_permlanex16_b32') }} 条 `v_permlanex16_b32`，{{ WAVE.code }} 关）。整个 kernel 没有一条 WMMA。VGPR {{ TRITON_ROWS.row.vgpr }} 个，一条 SIMD 住 {{ TRITON_ROWS.row.waves }} 个 wave。

</RouteBlock>

row 一个中间矩阵也不写，却未必比 naive 快：每个 query 自己把整个 $K$、$V$ 读一遍，一个 head 读 {{ kvPasses(1) }} 遍；分数和输出都用一个一个的乘加算，用不上矩阵指令。naive 的两次矩阵乘交给矩阵库（{{ MATRIX.code }} 关比过的 rocBLAS、hipBLASLt）。Notebook 这一段用 {{ REDUCE.code }} 关的 `hg.rounds` 把它们放进一张表，先和参考答案比、对了再计时。

<RouteBlock route="hip">

**这一关的参考记录**：`hg.traffic` 数的 naive 一共搬 {{ H.traffic.naive.bytes }}，和上面的账一样；量出来 {{ H.traffic.naive.ms }} ms，只比推算的下限多 {{ over(H.traffic.naive.ms) }}%。SDPA 挑的 {{ H.sdpa.default }} 只搬 {{ H.traffic.sdpa.bytes }}，却要 {{ H.traffic.sdpa.ms }} ms，比两次矩阵乘的下限还长：时间花在算上。`hg.rounds` 那张表里，row 要 {{ H.rounds.row }} ms，速度只有 naive 的 {{ vs(H.rounds, 'row', 'naive') }} 倍；MATH 要 {{ H.rounds.math }} ms，也比 naive 慢。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：`hg.traffic` 数的 naive 一共搬 {{ T.traffic.naive.bytes }}，和上面的账一样；量出来 {{ T.traffic.naive.ms }} ms，只比推算的下限多 {{ over(T.traffic.naive.ms) }}%。SDPA 挑的 {{ T.sdpa.default }} 只搬 {{ T.traffic.sdpa.bytes }}，却要 {{ T.traffic.sdpa.ms }} ms，比两次矩阵乘的下限还长：时间花在算上。`hg.rounds` 那张表里，row 要 {{ T.rounds.row }} ms，速度只有 naive 的 {{ vs(T.rounds, 'row', 'naive') }} 倍；MATH 要 {{ T.rounds.math }} ms，也比 naive 慢。

</RouteBlock>

## 探索三：分块：一组 query 一起读 K、V

一组管一块 query（BM 个），$K$、$V$ 一圈读一块 key（BN 个）：读进来的每个 key 给 BM 个 query 用，$S$ 的一块 $\mathrm{BM} \times \mathrm{BN}$ 用 WMMA 算，算完就丢。外层循环管 query，内层循环读 $K$、$V$，每组只在最后写一次 $O$：这是 FlashAttention-2（<a :href="FA2">Dao，2023</a>）3.2 节的分工。

$K$、$V$ 不是只读一遍：每一组都把整个 $K$、$V$ 读一遍，一个 head 读 $N/\mathrm{BM}$ 遍。一个 head 的 $K$、$V$ 加起来 {{ KV_HEAD }}，比 L2（{{ L2 }}）小，重复读的可能在缓存里截住；截住多少，可以用 {{ COUNTERS.code }} 关的计数器在你的卡上量。参考机器在 auto 功耗模式下，L2 命中、未命中的计数器（`GL2C_HIT`、`GL2C_MISS`）读出来都是 0（2026-12-23 试过），切换模式要管理员权限，所以没有量到。

连着做两次 WMMA，要紧的是排法：第一次算出的分数，最好正好摆成第二次要的输入。HIP 算 $S^\top = KQ^\top$ 而不是 $S = QK^\top$，Triton 的编译器也这样排。

<Predict :stage="S" id="tr9-p-lanes" question="一条 WMMA 算完 $S$ 的一块（16 个 query × 16 个 key），第 $i$ 个 query 的 16 个分数在几个 lane 手里？" :options="pLanes">

下面的图里选一个 query，再换「看哪一步」，看这 16 个分数从算出来到乘 $V$，换没换过 lane。

</Predict>

<RouteBlock route="hip">

**怎么写**：`tile16` 一组一个 wave，管 16 个 query，一圈读 16 个 key，$d = 64$ 分成 4 份，每份 16 维；它不查越界，$N$、$L$ 必须是 16 的倍数。分数算 $S^\top = KQ^\top$：$A$ 是 $K$ 的 16 行，$B$ 是 $Q^\top$，4 份各一条 WMMA 累加。乘 $V$ 算 $O^\top = V^\top P^\top$：$B$ 是刚换成 FP16 的权重，$A$ 是 $V^\top$ 的 16 行（$V$ 的一列上 8 个 key 每隔 $d$ 个数取一个，读 8 次）。

<TileLayout route="hip" />

**编成哪条**：参考机器上编的样例里，分数那一行是 {{ opCount(T16.scores, 'global_load_b128') }} 条 `global_load_b128` 和 {{ opsStarting(T16.scores, 'v_wmma') }} 条 WMMA；乘 $V$ 那一行是 {{ opsStarting(T16.values, 'global_load_d16') }} 条 2 字节的读（`global_load_d16_b16`、`global_load_d16_hi_b16`），{{ opCount(T16.values, 'v_mul_f32_e32') }} 条 `v_mul_f32` 和 {{ opCount(T16.values, 'v_dual_mul_f32') }} 条 `v_dual_mul_f32`（$\mathrm{acc}$ 换基准；`v_dual_` 开头的一条装两个运算，{{ MICRO.code }} 关讲的 VOPD），再加 {{ opsStarting(T16.values, 'v_wmma') }} 条 WMMA。往显存写的只有 {{ HIP_STORES.tile16.all }} 条，在最后写 $O$ 的那一行：循环里 $S$、$P$ 一个数也不写。

VGPR {{ HIP_ROWS.tile16.vgpr }} 个，比 row 少 {{ HIP_ROWS.row.vgpr - HIP_ROWS.tile16.vgpr }} 个：一个 wave 的 $\mathrm{acc}$ 是 16 个 query × 64 维，分给 32 个 lane，每个 lane 32 个。一条 SIMD 住 {{ HIP_ROWS.tile16.waves }} 个 wave。

**和 naive、库比**：

<AttentionBench route="hip" />

**这一关的参考记录**：tile16 要 {{ H.rounds.tile16 }} ms，速度是 naive 的 {{ vs(H.rounds, 'tile16', 'naive') }} 倍、row 的 {{ vs(H.rounds, 'tile16', 'row') }} 倍，是 SDPA（不指定后端）的 {{ vs(H.rounds, 'tile16') }} 倍。它一组管 16 个 query，$K$、$V$ 一共要读 {{ trafficBytes(KV16) }}；照 {{ ROOFLINE.code }} 关的峰值带宽全从显存读要 {{ msText(readMsOf(KV16)) }} ms，比整个 kernel 的实测长得多：重复读的大都在缓存里截住了。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`tile_kernel` 一个 program 管 BM 个 query，一圈读 BN 个 key。`tl.dot(q, tl.trans(k))` 算 $S$ 的一块，出界的 key 记 $-\infty$；`p.to(v.dtype)` 把权重换成 FP16，再和 $V$ 做 `tl.dot`。两个 `tl.dot` 的输入都是 FP16，编成 WMMA；读的时候用 mask，任意长度都对。

<TileLayout route="triton" />

**编成哪条**：参考机器上编的样例里，{{ TR64 }} 的两个 `tl.dot` 各是 {{ opsStarting(TR64_LINES.scores, 'v_wmma') }} 条 WMMA，正好是一个 wave 的量：$(64 \div 16) \cdot (64 \div 16) \cdot (64 \div 16) \div 4$。$K$、$V$ 先放进 [LDS](/handbook/#lds)，再按 WMMA 要的排法读出来（`ds_load_b128`），同 {{ MATRIX.code }} 关的 $B$。VGPR {{ TRITON_ROWS[TR64].vgpr }} 个，LDS {{ TRITON_ROWS[TR64].lds / 1024 }} KB，一条 SIMD 住 {{ TRITON_ROWS[TR64].waves }} 个 wave；{{ TR16 }} 是 {{ TRITON_ROWS[TR16].vgpr }} 个、{{ TRITON_ROWS[TR16].lds / 1024 }} KB、{{ TRITON_ROWS[TR16].waves }} 个。

**和 naive、库比**：

<AttentionBench route="triton" />

**这一关的参考记录**：{{ TR64 }} 要 {{ T.rounds[TR64] }} ms，是这张表里最快的，速度是 SDPA（不指定后端）的 {{ vs(T.rounds, TR64) }} 倍；{{ TR16 }} 要 {{ T.rounds[TR16] }} ms，是 SDPA 的 {{ vs(T.rounds, TR16) }} 倍。{{ TR16 }} 一个 program 管 16 个 query，$K$、$V$ 一共要读 {{ trafficBytes(KV16) }}；照 {{ ROOFLINE.code }} 关的峰值带宽全从显存读要 {{ msText(readMsOf(KV16)) }} ms，比实测长得多：重复读的大都在缓存里截住了。

</RouteBlock>

两条路线拿到的是同一种排法：第 $i$ 个 query 的分数在 lane $i$ 和 $i + 16$，求一行的最大值和指数和只在这两个 lane 之间换一次（{{ WAVE.code }} 关的[跨 lane 操作](/handbook/#cross-lane)），权重原地就是乘 $V$ 的输入。Notebook 这一段再用 `hg.occupancy`、`hg.isa` 看寄存器和汇编，在你的卡上以它们打印的为准。

## 原理：attention、FlashAttention 和 SDPA 的后端

三个词管三件事：attention 是要算什么，FlashAttention 是怎么算才不写中间矩阵，SDPA 的后端是 PyTorch 替你挑的实现。

<ConceptCard term="attention" formula="O = \operatorname{softmax}(QK^\top/\sqrt{d})\,V">

每个 query 和 $L$ 个 key 各做一次点积，除以 $\sqrt{d}$，过一遍 softmax 得到权重，再把 $V$ 的 $L$ 行按权重加起来。一个 head 两次矩阵乘，各 $2NLd$ 次浮点运算；中间的 $S$、$P$ 是 $N \times L$。

</ConceptCard>

<ConceptCard term="flash-attention" formula="(m,\ l,\ \mathrm{acc})">

$K$、$V$ 一块一块地读，每读一块用在线 softmax 换一次基准，读完才除以 $l$。一组 query 一起读一块 $K$、$V$，$S$、$P$ 那一块算完就丢。出处是 FlashAttention（3.1 节）和 FlashAttention-2（3.1.1 节只在最后除以 $l$，3.2 节外层循环管 query，3.3 节一组的几个 wave 各管一份 query、共用 $K$、$V$）。

</ConceptCard>

<ConceptCard term="sdpa-backend" code="sdpa_kernel(SDPBackend.MATH)">

SDPA 不指定后端时，PyTorch 按输入的形状、类型和这张卡支不支持挑一个；用 `sdpa_kernel` 指定时，那个后端做不了就报错。FLASH_ATTENTION、EFFICIENT_ATTENTION 融合，MATH 照公式算，$S$、$P$ 都进显存。

</ConceptCard>

<DeepDive title="换基准为什么对">

- $l$、$\mathrm{acc}$ 都是以 $m$ 为基准的和：$l = \sum_j e^{s_j - m}$。换成 $m'$：$\sum_j e^{s_j - m'} = e^{m-m'} \sum_j e^{s_j - m}$，所以乘 $\alpha$。$\mathrm{acc}$ 的每一项多一个 $v_j$，同理。
- 读完 $o = \mathrm{acc}/l$：分子分母是同一个基准，基准约掉了。$m$ 取最大值，只是为了 $e$ 的指数不大于 0、不溢出（{{ SOFTMAX.code }} 关）。
- $m$ 一开始是 $-\infty$，第一块的 $\alpha = e^{-\infty} = 0$；Notebook 的 `step` 不用为第一块单写一种情况。一整行的分数都是 $-\infty$（mask 掉了）时，$m - m'$ 成了 $-\infty - (-\infty)$，是 nan，Notebook 练习 1 让你想这件事。

</DeepDive>

<DeepDive title="指数的账">

- softmax 的指数不在矩阵指令里：每个分数一个 `v_exp_f32`。{{ MICRO.code }} 关的剖面图里，一条 SIMD 有 {{ TLU }} 个超越函数单元，乘加单元有 {{ FMA_UNITS }} 个。
- HIP 的 `expf` 每个编成十几条指令（`v_exp_f32` 算的是 2 的幂，前后还要换底、查范围）：参考机器上编的样例里，tile16 权重那一行有 8 个 `expf`，连同求和、换成 FP16 一共 {{ T16.weights.total }} 条。Triton {{ TR16 }} 的那一行只有指数：{{ opCount(TRITON_LINES[TR16].weights, 'v_exp_f32_e32') }} 个 `tl.exp`（8 个权重和 $\alpha$），一共 {{ TRITON_LINES[TR16].weights.total }} 条。
- FlashAttention-2 的 3.1 节专门为少做这些不是矩阵乘的运算改了算法；<a :href="TRITON_FA">Triton 的 fused attention 教程</a>用 `exp2`，检查点第三题问的就是它。

</DeepDive>

<DeepDive title="编译样例和推算的数从哪来">

- 编译样例：Notebook 里的源码在参考机器上编成 {{ ARCH }} 的汇编，VGPR、scratch、LDS 用 `hg.occupancy` 的同一份代码读，指令用 `hg.isa` 的同一份代码列（`scripts/course/attention-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，按实际启动时的特化编，和这一关参考记录里 `hg.occupancy`、`hg.isa` 用的是同一个编译器。
- 编译这一步不要 GPU，数的是汇编里写了几条，不是测的。换个 ROCm、Triton 版本，寄存器和指令可能不一样；在你的卡上，以 Notebook 里 `hg.occupancy`、`hg.isa` 打印的为准。
- 探索一的数：Notebook 动手第一段的 q、k、v（CPU 上 `torch.manual_seed(0)` 以后生成），页面在浏览器里按 FP64 算一遍，单测拿 `hg.online` 在 {{ TOOLS.torch }} 上打印的表逐块核对。
- 探索二、三的下限：字节和浮点运算是按算法数的，除以 {{ ROOFLINE.code }} 关参考记录的峰值带宽（{{ ROOF.gbps }} GB/s）和 FP16 torch.mm 的算力（{{ MM16.tflops }} TFLOPS），是推算的下限，不是量出来的。
- `hg.sdpa`、`hg.traffic` 打印的，动手和挑战的耗时，出自这一关的参考记录。

</DeepDive>

## 挑战：任意长度都对、又够快

挑战在实验室 Notebook 里做：`mine` 算 $O = \operatorname{softmax}(QK^\top/\sqrt{d})\,V$，$Q$、$K$、$V$、$O$ 都是 FP16，$d = 64$，不带 mask，同 `F.scaled_dot_product_attention(q, k, v)`。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '比 naive 快一倍', '有 SDPA 一半的速度']" unordered note="">
<template #star1>

- **怎么查**：七种形状都校验，`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **看哪里**：长序列上，$\text{naive 的耗时} / \text{mine 的耗时}$ 不小于 {{ STAR2 }} 就拿到。

</template>
<template #star3>

- **看哪里**：长序列上，mine 的「相对 torch」（$\text{SDPA 的耗时} / \text{mine 的耗时}$）不小于 {{ STAR3 }} 就拿到。

</template>
</StarGoals>

长序列是 {{ LONG.heads }} 个 head，$N = L = {{ LONG.N }}$：$S$ 有 {{ trafficBytes(LONG_T.matrix) }}，naive 一共要搬 {{ trafficBytes(LONG_T.naiveBytes) }}；两次矩阵乘一共 {{ (LONG_T.flops / 1e9).toFixed(0) }} GFLOP。

<RouteBlock route="hip">

**直接算**：一张 `hg.compare` 表放 SDPA（不指定后端）、naive 和动手的 `row`、`tile16`，看「相对 torch」那一列：naive 有 SDPA 的几分之一，动手的两种呢？

**改 mine**：骨架是动手的 `row`：任意长度都对，只是慢。照动手第三段改成分块的，再查越界：

- 出界的 query（最后一组不满）读 0、不写 $O$；WMMA 要整个 wave 一起做（ISA 16.10 节的伪代码先把 EXEC 设成全 1），出界的 lane 不能先 `return`；
- 出界的 key 分数记 $-\infty$，权重就是 0，$V$ 那几行读 0，不要读到别的 head 去；
- 再往快里改：一组几个 wave 各管 16 个 query，共用 LDS 里的一块 $K$、$V$（FlashAttention-2 的 3.3 节）；$V$ 转过来放进 LDS，每个 lane 要的 8 个数挨着；
- 改了一组几个线程，就把 `mine_block` 改成一样的数。

**拿证据**：mine 那一行 $\text{naive 的耗时} / \text{mine 的耗时}$ 不小于 {{ STAR2 }} 是 ★2，「相对 torch」不小于 {{ STAR3 }} 是 ★3。不够时，用 `hg.occupancy(mine, block=mine_block)` 看 VGPR、LDS 和住几个 wave，用 `hg.isa(mine)` 数一圈读几次 $K$、$V$、做几条 WMMA、算几个指数。

</RouteBlock>
<RouteBlock route="triton">

**直接算**：一张 `hg.compare` 表放 SDPA（不指定后端）、naive 和动手的 `row`、`tile`（默认 64 × 64、4 个 wave），看「相对 torch」那一列：naive 有 SDPA 的几分之一，动手的两种呢？

**改 mine**：骨架是动手的 `row`，换成 `tile`，再挑 BM、BN（2 的幂，至少 16）、`num_warps`、`num_stages`。`tile` 读的时候用了 mask，任意长度本来就对。

**拿证据**：同 HIP 版，$\text{naive 的耗时} / \text{mine 的耗时}$ 不小于 {{ STAR2 }} 是 ★2，「相对 torch」不小于 {{ STAR3 }} 是 ★3。不够时，把 `mine(lq, lk, lv, lo)` 的返回值交给 `hg.occupancy`、`hg.isa` 看。

</RouteBlock>

SDPA 默认挑的是融合的后端还是 MATH，★3 的难度差很多。参考机器上挑的是融合的 {{ H.sdpa.default }}（探索二 `hg.sdpa` 打印的）。

<RouteBlock route="hip">

**这一关的参考记录**：「直接算」那张表里，相对 torch 那一列 naive 是 {{ vs(H.direct, 'naive') }}，row 是 {{ vs(H.direct, 'row') }}，tile16 是 {{ vs(H.direct, 'tile16') }}；tile16 不查越界，任意长度算不对。参考解一组 4 个 wave、各管 16 个 query，$K$、$V$ 的一块放进 LDS、四个 wave 共用，再查越界（`mine_block = 128`）：「拿证据」那张表里 $\text{naive 的耗时} / \text{mine 的耗时}$ 是 {{ vs(H.board, 'mine', 'naive') }}，相对 torch 是 {{ vs(H.board, 'mine') }}，三颗星。参考运行末尾把动手的 tile16 加上查越界（一组一个 wave，就是「改 mine」的前两条），和参考解放进同一张表（naive、torch 的耗时除以这一行的）：

| 写法 | 一组几个 wave | $\text{naive} / \text{这一行}$（★2） | 相对 torch（★3） |
| --- | --- | --- | --- |
| tile16 · 查越界 | 1 | {{ vs(H.ways, 'tile16 · 查越界', 'naive') }} | {{ vs(H.ways, 'tile16 · 查越界') }} |
| mine（参考解） | 4 | {{ vs(H.ways, 'mine（参考解）', 'naive') }} | {{ vs(H.ways, 'mine（参考解）') }} |

只做前两条也是三颗星，相对 torch 刚过 {{ STAR3 }}；一组 4 个 wave 共用 LDS，耗时从 {{ H.ways['tile16 · 查越界'] }} ms 降到 {{ H.ways['mine（参考解）'] }} ms，只快了一点。差得多的是查越界：tile16 和它加上查越界的那一版只差这一样，不查的在「直接算」那张表里只要 {{ H.direct.tile16 }} ms。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：「直接算」那张表里，相对 torch 那一列 naive 是 {{ vs(T.direct, 'naive') }}，row 是 {{ vs(T.direct, 'row') }}，tile 是 {{ vs(T.direct, 'tile') }}：动手的 tile 已经比 SDPA 快。参考解就用它，$\mathrm{BM} = \mathrm{BN} = 64$、4 个 wave、`num_stages = 1`：「拿证据」那张表里 $\text{naive 的耗时} / \text{mine 的耗时}$ 是 {{ vs(T.board, 'mine', 'naive') }}，相对 torch 是 {{ vs(T.board, 'mine') }}，三颗星。参考运行末尾几种块放进同一张表（naive、torch 的耗时除以这一行的）：

| $\mathrm{BM} \times \mathrm{BN}$ | `num_warps` | `num_stages` | $\text{naive} / \text{这一行}$（★2） | 相对 torch（★3） |
| --- | --- | --- | --- | --- |
| 16 × 16 | 1 | 1 | {{ vs(T.ways, '16×16 · 1 个 wave', 'naive') }} | {{ vs(T.ways, '16×16 · 1 个 wave') }} |
| 64 × 64 | 4 | 1 | {{ vs(T.ways, '64×64 · 4 个 wave', 'naive') }} | {{ vs(T.ways, '64×64 · 4 个 wave') }} |
| 64 × 64 | 4 | 2 | {{ vs(T.ways, '64×64 · 4 个 wave · 2 级', 'naive') }} | {{ vs(T.ways, '64×64 · 4 个 wave · 2 级') }} |
| 128 × 64 | 8 | 1 | {{ vs(T.ways, '128×64 · 8 个 wave', 'naive') }} | {{ vs(T.ways, '128×64 · 8 个 wave') }} |

四种块的两个比值都过了线；`tile` 读的时候用了 mask，任意长度本来就对。`num_stages = 2` 反而慢了将近一倍。

</RouteBlock>

<LabCard />

## 你现在能……

- 一块一块地推一个 query 的 $m$、$l$、$\mathrm{acc}$，说出换基准为什么乘 $e^{m-m'}$、读完为什么除以 $l$
- 用 hg.traffic 的数法算出照公式算时，中间矩阵读写多少，说出融合以后瓶颈换成了什么
- 把分数和权重留在寄存器里连着做两次 WMMA（HIP 自己排 $S^\top = KQ^\top$，Triton 看 isTranspose），再和 naive、SDPA 比

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：前面几关量出了不少「更快」。下一关问：怎样证明一次优化真的有效，量出来不快时又该怎么写、什么时候该停。

- 回到基础：[{{ SOFTMAX.code }}「{{ SOFTMAX.title }}」](/forge/softmax/)讲在线 softmax 的 $m$、$l$；[{{ FUSION.code }}「{{ FUSION.title }}」](/forge/fusion/)讲融合和 `hg.traffic`；[{{ MATRIX.code }}「{{ MATRIX.title }}」](/trial/gemm-matrix-cores/)讲 WMMA 的排法；{{ WAVE.code }} 关讲 lane 之间换数，{{ OCC.code }} 关讲寄存器和占用率。
- 深入一层：<a :href="FA">FlashAttention</a> 的 3.1 节和算法 1；<a :href="FA2">FlashAttention-2</a> 的 3.1–3.3 节；<a :href="TRITON_FA">Triton 的 fused attention 教程</a>；ROCm 上 SDPA 用的 <a :href="AOTRITON">AOTriton</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-attention/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索二 hg.sdpa 挑的后端和误差、hg.traffic 量的读写，动手 hg.rounds 的耗时（「naive、库和自己写的，并排对比」默认画的就是它），挑战里 SDPA、naive、row、tile16、参考解的耗时，和末尾 tile16 加上查越界的那一版。编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的。探索一的数是 Notebook 第一段的数据在浏览器里按 FP64 算的，不是测的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-attention/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：探索二 hg.sdpa、hg.traffic 打印的，动手 hg.rounds 的耗时，挑战里 SDPA、naive、row、tile、参考解的耗时和末尾几种块的比较；编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">峰值带宽 {{ ROOF.gbps }} GB/s 和 <RichText text="$4096^3$" /> 的 FP16 torch.mm {{ MM16.ms }} ms（{{ MM16.tflops }} TFLOPS）出自 {{ ROOFLINE.code }} 关的参考记录（{{ REF.name }}）；探索二、三的下限是拿这两个数推算的，不是量出来的。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-8 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr9-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr9-hello__art {
  flex: none;
}

.tr9-hello__line {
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
.hg-shell.is-plain .tr9-hello__art {
  display: none;
}

.hg-shell.is-plain .tr9-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

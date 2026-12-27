---
layout: stage
stage: trial-gemm-matrix-cores
newTerms: [wmma, matrix-fragment, mixed-precision]
evidence: mixed
description: RDNA4 的矩阵指令 WMMA 一条算 16 × 16 × 16 的 D = A·B + C，32 个 lane 一起算，每个矩阵按规定的位置分在各个 lane 的寄存器里。这一关先看数据布局，再看 FP16、BF16、FP8 这些低精度格式换来多少速度、丢掉多少精度，最后把一条指令扩成整个矩阵乘，和 rocBLAS、hipBLASLt 比；挑战是一个任意形状都算对、又够快的 FP16 矩阵乘。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES, formatParam } from '@course/hardware.ts'
import { lazy } from '@kit/lazy.ts'
import {
  ARCH, BIG, BOOK, CUS, HANDS_ON, HERE, HIP_LINES, HIP_ROWS, HIP_WMMA, KERNELS, LONG, MM16, PER_CLOCK, CARD_FP16_MATRIX, ROOF,
  SAMPLE_DATE, STAGE_ID, TOOLS, TRITON_FORMATS, TRITON_LAYOUT, TRITON_LINES, TRITON_ONE, TRITON_ROWS, TRITON_WMMA, accountOf,
  dSlot, errorText, groupsOf, intensityOf, numText, opCount, opsStarting, peakOf, speedText, vgprCount, wmmaOperands,
} from './matrix.ts'

// 这一关的交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const WmmaLayout = lazy(() => import('./scenes/WmmaLayout.vue'))
const FormatLab = lazy(() => import('./scenes/FormatLab.vue'))
const BlasBench = lazy(() => import('./scenes/BlasBench.vue'))

const S = STAGE_ID
const GOAL = '写一个任意形状都算对的 FP16 矩阵乘：用 WMMA 算，大矩阵和 $K$ 很长的矩阵都达到同一张卡上 torch.mm 的几成速度。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = stageById(S).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const TILING = stageById('trial-gemm-tiling')
const ROOFLINE = stageById('forge-roofline')
const WAVE = stageById('trial-wave-cooperation')
const OCC = stageById('trial-occupancy')
const READ_ISA = stageById('trial-read-isa')
const YOUR_GPU = stageById('forge-your-gpu')
const REDUCE = stageById('forge-reduction-practice')

// 一手资料：RDNA4 指令集手册、GPUOpen 的两篇文章、产品页、PyTorch 的源码、Triton 的文档。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const PRODUCT = HARDWARE_SOURCES['amd-rx-9070-xt'].url
const GPUOPEN = 'https://gpuopen.com/learn/using_matrix_core_amd_rdna4/'
const GPUOPEN_FUSED = 'https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/'
const CALCULATOR = 'https://github.com/ROCm/amd_matrix_instruction_calculator'
const TORCH_CONTEXT = 'https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/Context.cpp'
const TORCH_HOOKS = 'https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/detail/CUDAHooks.cpp'
const TORCH_BLAS = 'https://docs.pytorch.org/docs/stable/backends.html#torch.backends.cuda.preferred_blas_library'
const TL_DOT = 'https://triton-lang.org/main/python-api/generated/triton.language.dot.html'

// 产品页的峰值（hardware.json）
const RX = HARDWARE_DEVICES['rx-9070-xt'].params
const FP32 = formatParam(RX.peakFp32)
const FP16_MATRIX = formatParam(RX.peakFp16Matrix)
const FP8_MATRIX = formatParam(RX.peakFp8Matrix)
const INT8_MATRIX = formatParam(RX.peakInt8Matrix)
const INT4_MATRIX = formatParam(RX.peakInt4Matrix)
const SPARSE = formatParam(RX.peakFp16MatrixSparse)
const RATIO = Math.round(RX.peakFp16Matrix.value / RX.peakFp32.value)
const RDNA4 = PER_CLOCK[2]
const RDNA3 = PER_CLOCK[1]
const CLOCK_PEAK = Math.round(peakOf(RDNA4.fp16))
const BOOST_GHZ = (RX.boostClock.value / 1000).toFixed(2)

// 实测：2-4 关的参考记录（实验档案馆）里 4096³ 的 torch.mm，FP32 和 FP16 各一次。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROOF_HREF = withBase(archiveHref(ROOF.entry))
const SPEEDUP = (ROOF.mm.ms / MM16.ms).toFixed(1)
const OF_ROOF = MM16.ofRoof.toFixed(1)
const OF_PEAK = Math.round((MM16.tflops / CARD_FP16_MATRIX.value) * 100)
const FP32_OF_FMA = Math.round((ROOF.mm.tflops / ROOF.tflops) * 100)
const STAR2_MS = (MM16.ms / STAR2).toFixed(2)

// 编译样例（samples.json，参考机器上编的）：正文里的指令、寄存器都从这里读。
const ONE = wmmaOperands(HIP_WMMA.one_wmma)
const ONE_LINES = HIP_LINES.one_wmma
const NAIVE_LINES = HIP_LINES.wmma_naive
const LDS_LINES = HIP_LINES.wmma_lds
const TR_ONE = TRITON_LINES[TRITON_ONE]
const TR_WMMA = wmmaOperands(TRITON_WMMA)
const TR64 = '64×64 · 4 个 wave'
const TR128 = '128×128 · 8 个 wave'
const PROBE = dSlot(10, 3)

// 探索三的账（同 hg.tiles(dtype=torch.float16)）
const ACC = Object.fromEntries([...KERNELS.hip, ...KERNELS.triton].map((k) => [k.name, accountOf(k)]))
const LONG_GROUPS_64 = groupsOf(64, 64, LONG.M, LONG.N)
const LONG_GROUPS_128 = groupsOf(128, 128, LONG.M, LONG.N)
const WIDE_GROUPS = groupsOf(128, 256, LONG.M, LONG.N)

// 实测：这一关的参考记录（matrix.ts 的 HERE，实验档案馆里这一关的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const F = H.formats.rows
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])
const ofFp32 = (id) => speedText(F.FP32.ms, F[id].ms)
const ofRocblas = (run, name) => speedText(run.blas.rocBLAS.ms, run.blas[name].ms)

const pSpeed = [
  { label: `约 ${(ROOF.mm.ms / 2).toFixed(1)} ms：每个数的字节少了一半`, why: `读的字节确实少了一半，可 $${BIG}^3$ 的矩阵乘归算力管（${ROOFLINE.code} 关的屋顶线），快慢不看读了多少字节。` },
  { label: `约 ${(ROOF.mm.ms / RATIO).toFixed(1)} ms：FP16 矩阵峰值是 FP32 的 ${RATIO} 倍`, why: `产品页的两个峰值差 ${RATIO} 倍（${FP16_MATRIX} 对 ${FP32}）。实测差得更多：FP32 那一次只到了 FMA 峰值的 ${FP32_OF_FMA}%。` },
  { label: `约 ${MM16.ms} ms，快了 ${SPEEDUP} 倍`, correct: true, why: `${MM16.tflops} TFLOPS，是 ${ROOFLINE.code} 关测的 FP32 FMA 峰值（${ROOF.tflops} TFLOPS）的 ${OF_ROOF} 倍。光靠 FP32 的乘加到不了这么快：PyTorch 调的库用上了矩阵指令。` },
  { label: '差不多：GPU 里都按 FP32 算', why: 'RDNA4 的矩阵指令直接收 FP16 的 $A$、$B$（ISA 7.12 节），只有累加用 FP32。' },
]

const pWhere = [
  { label: 'lane 10 的第 3 个 VGPR', why: '$D$ 不按行分。一个 lane 拿的是一列：lane 0–15 拿上 8 行，lane 16–31 拿下 8 行。' },
  { label: 'lane 3 的第 10 个 VGPR', why: '一个 lane 只拿 $D$ 的 8 个数，占 8 个 VGPR。第 10 行在下 8 行里，归 lane 3 + 16。' },
  { label: `lane ${PROBE.lane} 的第 ${PROBE.vgpr} 个 VGPR`, correct: true, why: `第 3 列在 lane 3 和 lane 19 手里；第 10 行是下 8 行里的第 2 行（10 − 8），所以在 lane 19 的第 2 个 VGPR（编号从 0 起）。` },
  { label: '我不确定', why: '下面的图里，在 $D$ 上用方向键走到第 10 行第 3 列就看到了。' },
]

const pRange = [
  { label: 'FP16 两个都存得更准', why: 'FP16 最大只到 65504，70000 存进去变成 inf。' },
  { label: 'BF16 装得下 70000，FP16 把 1.001 存得更准', correct: true, why: 'BF16 的指数和 FP32 一样宽，70000 存成 70144；尾数只有 7 位，1.001 存成 1。FP16 的尾数有 10 位，1.001 存成 1.0009766。' },
  { label: '两个一样：都是 16 位', why: '位数一样，分法不同：FP16 是 5 位指数、10 位尾数，BF16 是 8 位指数、7 位尾数。' },
  { label: 'BF16 两个都存得更准', why: 'BF16 的尾数比 FP16 少 3 位，1 附近的间隔是 FP16 的 8 倍：1.001 存成 1。' },
]

const pFeed = [
  { label: '$A$ 4 份、$B$ 4 份，做 4 条：一条 WMMA 配一份 $A$、一份 $B$', why: '那是 wmma_naive 的读法：读进来的一份只进一条 WMMA。' },
  { label: '$A$ 2 份、$B$ 2 份，做 4 条：每份用 2 次', correct: true, why: '32 × 32 是 2 × 2 块 16 × 16。上下两块行的 $A$ 和左右两块列的 $B$ 两两配对，正好 4 条 WMMA。' },
  { label: '$A$ 1 份、$B$ 1 份，做 4 条', why: '一份 $A$ 只管 16 行，32 行要两份；$B$ 也一样。' },
  { label: '我不确定', why: '下面的表把每种写法的这笔账都算了。' },
]

const checkpoint = [
  {
    q: '想把一条 WMMA 算出的 $D$（FP32）直接当下一条 WMMA 的 $B$ 用（GPUOpen 的 MLP 例子就这样连着算两层）。$A$、$B$ 按 GPUOpen 的写法放，要在 lane 之间换数吗？',
    options: [
      { label: '要换：$D$ 按列分，$B$ 按行分', why: '$B$ 也按列分：$B$ 的第 $j$ 列在 lane $j$ 和 $j + 16$。按行分的是 $A$。' },
      { label: '不用换：$D$ 的第 $j$ 列和 $B$ 的第 $j$ 列都在 lane $j$、$j + 16$，只要把 8 个 FP32 转成 FP16', correct: true, why: '两种排法都是一个 lane 拿一列的一半：lane $j$ 拿前 8 个，lane $j + 16$ 拿后 8 个（$D$ 是行号，$B$ 是 $K$）。GPUOpen 的文章写的正是这一点：只要转类型，不用在 lane 之间换数。' },
      { label: '要先写回显存，再读进来', why: '数已经在对的 lane、对的位置上，写回去再读是白跑一趟。' },
    ],
  },
  {
    q: '一组激活值最大到 30 万。只有 16 位可用，也不想先缩放，选哪种格式？代价是什么？',
    options: [
      { label: 'FP16：尾数长，精度高', why: 'FP16 最大 65504，30 万存进去是 inf。' },
      { label: 'BF16：范围和 FP32 一样宽，代价是尾数只有 7 位', correct: true, why: 'BF16 用 8 位指数换来 FP32 的范围。1 附近的间隔是 $2^{-7}$，是 FP16 的 8 倍，存进去的相对误差也大约大 8 倍。' },
      { label: 'FP8（E4M3）：一个时钟算得最多', why: 'E4M3 最大 448，不缩放就装不下；它也只有 8 位。' },
    ],
  },
  {
    q: '一个 wave 算 $C$ 的 4 × 4 块 16 × 16（64 × 64）。$K$ 每走 16，读几份 $A$、几份 $B$，做几条 WMMA？光累加占几个 VGPR？',
    options: [
      { label: '$A$ 16 份、$B$ 16 份，16 条；累加 16 个 VGPR', why: '一块 $D$ 在每个 lane 占 8 个 VGPR，不是 1 个；$A$、$B$ 也不用每条 WMMA 各读一份。' },
      { label: '$A$ 4 份、$B$ 4 份，8 条；累加 64 个 VGPR', why: '4 份 $A$ 和 4 份 $B$ 两两配对是 16 条，不是 8 条。' },
      { label: '$A$ 4 份、$B$ 4 份，16 条；累加 128 个 VGPR', correct: true, why: '每份用 4 次。累加是 $16 \\text{ 块} \\times 8 \\text{ 个 FP32} = 128$ 个 VGPR，读进来的 8 份还要 $8 \\times 4 = 32$ 个：复用越高，寄存器越多（3-4、3-7 关的那笔账）。' },
    ],
  },
]
</script>

# 3-8 GEMM 二

<div class="tr8-hello">
  <Mascot class="tr8-hello__art" :size="64" />
  <p class="tr8-hello__line">{{ TILING.code }} 的乘加是一条条 v_dual_fmac_f32。这一关，一条指令算一整块。</p>
</div>

RDNA4 的矩阵指令 [WMMA](/handbook/#wmma)（ISA 7.12 节）一条算 $D = A B + C$：$A$、$B$、$C$、$D$ 都是 16 × 16，一共 4096 次乘加。它不是每个 lane 各算各的：一个 wave 的 32 个 lane 一起算这一块，四个矩阵都分散在 32 个 lane 的寄存器里。ISA 原文写的是「One matrix is striped across all of the lanes - it's not one matrix per lane」。

RX 9070 XT 的<a :href="PRODUCT">产品页</a>写着 FP16 矩阵峰值 {{ FP16_MATRIX }}，是 FP32 向量峰值（{{ FP32 }}）的 {{ RATIO }} 倍。要拿到它，要做三件事：按 WMMA 规定的位置把数摆进寄存器，选对数的格式，再让读进来的每一份数进好几条 WMMA。这一关一样一样看，最后和 PyTorch 调的矩阵库 rocBLAS、hipBLASLt 比。

道理两条路线一样，写法不一样：HIP 用 intrinsic 直接调 WMMA，数自己排；Triton 写 `tl.dot`，到中间表示和汇编里看编译器怎么排、用了哪条。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。

做这一关要一块 RDNA4 的 GPU（WMMA 的这种写法只有 gfx12 有），环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七种形状都算对（FP16）；★2、★3 和同一张卡上的 `torch.mm`（FP16）比速度，一个 ${{ BIG }}^3$ 的大矩阵，一个 $K$ 有 {{ LONG.K }}、输出只有 {{ LONG.M }} × {{ LONG.N }} 的长矩阵。

</Mission>

## 热身：换成 FP16，快了几倍

{{ ROOFLINE.code }} 关的参考记录里，{{ BIG }} × {{ BIG }} 乘 {{ BIG }} × {{ BIG }} 的 `torch.mm` 用 FP32 要 {{ ROOF.mm.ms }} ms，合 {{ ROOF.mm.tflops.toFixed(1) }} TFLOPS。同一条记录的练习 3 把矩阵换成 FP16，别的都不变。

<Predict :stage="S" id="tr8-p-speed" :question="`$${BIG}^3$ 的 torch.mm 从 FP32 换成 FP16，要多久？`" :options="pSpeed">

数据出自 {{ ROOFLINE.code }} 关的<a :href="ROOF_HREF">参考记录</a>（{{ REF.name }}）。FP16 那一次的 {{ MM16.tflops }} TFLOPS 是这张卡 FP16 矩阵峰值（{{ formatParam(CARD_FP16_MATRIX) }}，产品页）的 {{ OF_PEAK }}%。

</Predict>

## 探索一：一条 WMMA：谁拿着哪个数

一条 WMMA 要的数，按规定的位置摆在 32 个 lane 的寄存器里：$A$ 按行分，$B$ 按列分，$D$ 按列分成上下两半。摆错了不报错，算出来的数就错了。

以 `v_wmma_f32_16x16x16_f16` 为例（$A$、$B$ 是 FP16，$C$、$D$ 是 FP32）。每个矩阵在一个 lane 里的那一份是一个[矩阵片段](/handbook/#matrix-fragment)：$A$、$B$ 各 8 个 FP16，占 4 个 [VGPR](/handbook/#vgpr)（ISA 7.12.2 节表 43）；$C$、$D$ 各 8 个 FP32，占 8 个。GPUOpen 的文章（<a :href="GPUOPEN">Using the Matrix Cores of AMD RDNA 4 architecture GPUs</a>）这样摆：

- $A$ 的第 $i$ 行在 lane $i$ 和 lane $i + 16$：lane $i$ 拿前 8 个 $K$，lane $i + 16$ 拿后 8 个。
- $B$ 的第 $j$ 列也在 lane $j$ 和 lane $j + 16$，各拿 8 个。
- $D$ 的第 $j$ 列：上 8 行在 lane $j$，下 8 行在 lane $j + 16$，第 $e$ 个 VGPR 是第 $e$（或 $8 + e$）行。

ISA 7.12.2 节的表给 $K$ 编号的顺序不一样：lane 0–15 拿第 0–3、8–11 个。$K$ 是求和的下标，$A$、$B$ 按同一种顺序放，$D$ 就一样。$D$ 的排法只有一种，ISA 的写法是 lane {行[3], 列[3:0]}、VGPR 行[2:0]。

<Predict :stage="S" id="tr8-p-where" question="一条 v_wmma_f32_16x16x16_f16 算完，$D$ 的第 10 行第 3 列在哪个 lane 的第几个 VGPR？" :options="pWhere">

下面的图里，选一个 lane 看它拿着哪几个数；在 $D$ 上用方向键走，看每一格在谁手里。

</Predict>

<RouteBlock route="hip">

**怎么写**：Notebook 的 `--preset matmul_f16` 同 {{ TILING.code }} 的 `matmul_f32`，只是 `a`、`b`、`out` 都是 FP16（`_Float16*`），还自带两个向量类型：`half8` 是 8 个 FP16，`float8` 是 8 个 FP32，正好是一个 lane 的一份。intrinsic 是 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)`：`_gfx12` 结尾，`w32` 是 wave32。`one_wmma` 照 GPUOpen 的写法读：`af[e] = a[i * K + 8 * h + e]`，`h` 是 $\text{lane} / 16$。

<WmmaLayout route="hip" />

**编成哪条**：参考机器上编的样例里，WMMA 那一行是一条 `{{ HIP_WMMA.one_wmma }}`：$D$ 是 `{{ ONE.d }}`（{{ vgprCount(ONE.d) }} 个 VGPR），$A$、$B$ 各 {{ vgprCount(ONE.a) }} 个，$C$ 写成了常数 `{{ ONE.c }}`（`acc` 一开始全是 0）。$A$ 的一行上 8 个数在显存里挨着，`af[e] = a` 那一行是 {{ opCount(ONE_LINES.loadA, 'global_load_b128') }} 条 `global_load_b128`；$B$ 的一列上 8 个数，相邻两个相隔 $N$ 个，要 {{ opsStarting(ONE_LINES.loadB, 'global_load') }} 条 2 字节的读（`global_load_d16_b16` 写低 16 位，`global_load_d16_hi_b16` 写高 16 位）。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`matmul_kernel` 同 {{ TILING.code }}，只是没写 `input_precision="ieee"`：$A$、$B$ 是 FP16 时，`tl.dot` 交给矩阵指令（<a :href="TL_DOT">tl.dot 的文档</a>），累加用 FP32，写回时换成 $C$ 的类型。数怎么排由编译器定，[中间表示](/handbook/#intermediate-representation) TTGIR 里写着它排成了什么。

<WmmaLayout route="triton" />

**编成哪条**：参考机器上编的样例里，16 × 16 × 16、一个 wave 的 TTGIR 写着 `{{ TRITON_LAYOUT.text }}`：<code>version = {{ TRITON_LAYOUT.version }}</code> 是 RDNA4 的 WMMA，`isTranspose = true` 是 $A$、$B$ 对调（GPUOpen 的 <a :href="GPUOPEN_FUSED">WMMA guide part 1</a> 讲过这个办法：算 $C^{\top} = B^{\top} A^{\top}$），操作数的 `kWidth = {{ TRITON_LAYOUT.kWidth[0] }}` 是每个 lane 拿 $K$ 方向连着的 8 个数。

`tl.dot` 那一行是一条 `{{ TR_WMMA.op }}`。$A$ 先一条 `buffer_load_b128` 读进来，再用 {{ opCount(TR_ONE.loadA, 'ds_bpermute_b32') }} 条 `ds_bpermute_b32` 在 lane 之间换（{{ WAVE.code }} 关的[跨 lane 操作](/handbook/#cross-lane)）；$B$ 先放进 [LDS](/handbook/#lds)，再按列读出来（{{ opsStarting(TR_ONE.loadB, 'ds_load_u16') }} 条 2 字节的读）。写回 $C$ 那一行只有 {{ opCount(TR_ONE.store, 'buffer_store_b128') }} 条 `buffer_store_b128`：对调以后，一个 lane 拿 $C$ 一行上连着的 8 个数。

</RouteBlock>

两条路线拿到的是同一种排法：硬件只认这一种，写法不同，区别只在由谁来排。Notebook 这一段让每个 lane 把手里的 8 个数原样写出来，`hg.fragments` 读回 $D$ 的每个数在哪个 lane、第几个 VGPR，和 ISA 的表核对；在你的卡上以它打印的为准。

## 探索二：低精度换来了什么

数越短，一个时钟算得越多，代价是精度和范围。RDNA4 的 WMMA 支持好几种格式（ISA 7.12 节表 41）：$A$、$B$ 可以是 FP16、BF16、FP8、BF8、8 位或 4 位整数，累加和结果是 FP32、FP16、BF16 或 32 位整数。乘法用低精度、累加用 FP32，就是[混合精度](/handbook/#mixed-precision)：`v_wmma_f32_16x16x16_f16` 的名字里，前一个 f32 是 $C$、$D$，后一个 f16 是 $A$、$B$。

GPUOpen 的表写 RX 9070 XT 每个 CU 每个时钟 FP16、BF16 各 {{ RDNA4.fp16 }} 次浮点运算，INT8 {{ RDNA4.int8 }} 次；{{ RDNA3.gpu }}（{{ RDNA3.arch }}）三种都是 {{ RDNA3.fp16 }} 次。按 64 个 CU、{{ BOOST_GHZ }} GHz 算，FP16 是 {{ CLOCK_PEAK }} TFLOPS，和产品页的 {{ FP16_MATRIX }} 对得上。产品页另写 FP8 {{ FP8_MATRIX }}、INT8 {{ INT8_MATRIX }}、4 位整数 {{ INT4_MATRIX }}：每短一半，峰值翻一倍。

<Predict :stage="S" id="tr8-p-range" question="FP16 和 BF16 都是 16 位。把 70000 和 1.001 各存一下，哪个格式存得好？" :options="pRange">

下面的表里换「存哪个数」，看六种格式各存成几。

</Predict>

<FormatLab />

FP16 和 BF16 一样长，分法不同：FP16 精度高、范围小，BF16 范围和 FP32 一样宽、尾数短。FP8（E4M3）最大只到 448，没有 inf（ISA 7.5 节）；BF8（E5M2）最大 57344。

这么小的范围，乘之前要先缩放：Notebook 里的 `hg.formats` 按每个矩阵绝对值最大的数缩放，乘完再乘回去。参考机器上 {{ H.formats.n }} × {{ H.formats.n }} 的误差里，FP16 是 <RichText :text="`${errorText(F.FP16.error)}，`" />BF16 是 <RichText :text="`${errorText(F.BF16.error)}，`" />FP8 到了 <RichText :text="`${errorText(F.FP8.error)}：`" />尾数每少一位，误差大约翻一倍。

<RouteBlock route="hip">

**怎么写**：换格式就是换 intrinsic，都是 `_gfx12` 结尾：`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`（$A$、$B$ 各 8 个 `__bf16`）、`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`（$A$、$B$ 各 8 个 FP8，装在 2 个 32 位整数里）、`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`（多两个参数表示 $A$、$B$ 有没有符号）。Notebook 的 `matmul_f16` 写法只收 FP16，别的格式留在练习里。

**编成哪条**：一个 intrinsic 对一条指令：`v_wmma_f32_16x16x16_bf16`、`v_wmma_f32_16x16x16_fp8_fp8`、`v_wmma_i32_16x16x16_iu8`（ISA 7.12 节表 41）。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：换格式就是换输入的类型：`torch.bfloat16`、`torch.float8_e4m3fn`、`torch.float8_e5m2`，`matmul_kernel` 一个字不改。

**编成哪条**：参考机器上编的样例里，64 × 64、$\mathrm{BK} = 32$ 的 `tl.dot`，BF16 编成 `{{ TRITON_FORMATS.BF16.wmma[0] }}`，FP8（Triton 叫 {{ TRITON_FORMATS.FP8.triton }}）编成 `{{ TRITON_FORMATS.FP8.wmma[0] }}`，BF8（{{ TRITON_FORMATS.BF8.triton }}）编成 `{{ TRITON_FORMATS.BF8.wmma[0] }}`。FP32 的 `tl.dot` 写 `input_precision="ieee"` 时编成 {{ TILING.code }} 的 `v_dual_fmac_f32`：WMMA 不支持 FP32。

</RouteBlock>

Notebook 这一段用 `hg.formats` 在你的卡上把同一对 {{ H.formats.n }} × {{ H.formats.n }} 的矩阵换成六种格式各乘一遍，先比误差再计时；这版 PyTorch 在这张卡上乘不了的格式，表下面会打印报错。

参考机器上六种都乘得了，表下面没有报错。上面「六种格式」里的误差和耗时就出自这张表（HIP 版的参考记录；两条路线这一段的代码一样）。FP16、BF16 的速度是 FP32 的 {{ ofFp32('FP16') }}、{{ ofFp32('BF16') }} 倍；FP8、BF8 是 {{ ofFp32('FP8') }}、{{ ofFp32('BF8') }} 倍，又比 FP16 快七八成。INT8 是 {{ ofFp32('INT8') }} 倍，比 FP8 慢一些。

## 探索三：从一块到整个矩阵

$C$ 的每一块 16 × 16 要 $K / 16$ 条 WMMA。一条 WMMA 做 4096 次乘加，喂数成了要紧事：读进来的一份 $A$、$B$ 只进一条 WMMA，读就跟不上算。{{ TILING.code }} 的[分块](/handbook/#tiling)和[寄存器分块](/handbook/#register-tiling)在这里接着用，只是每个数 2 个字节：同样大的块，[算术强度](/handbook/#arithmetic-intensity)是 FP32 的两倍，16 × 16 的块是 {{ numText(intensityOf(16, 16)) }} FLOP/字节，64 × 64 的是 {{ numText(intensityOf(64, 64)) }}。

一个 wave 算 $C$ 的 $w_m \times w_n$ 块 16 × 16：$K$ 每走 16，读 $w_m$ 份 $A$、$w_n$ 份 $B$，两两配对做 $w_m \times w_n$ 条 WMMA，每份 $A$ 用 $w_n$ 次、每份 $B$ 用 $w_m$ 次。代价是寄存器：每块光累加就占 8 个 VGPR。

<Predict :stage="S" id="tr8-p-feed" question="wmma_lds 一组 4 个 wave 算 64 × 64，每个 wave 算 32 × 32。$K$ 每走 16，一个 wave 读几份 $A$、几份 $B$，做几条 WMMA？" :options="pFeed">

下面的表把每种写法的这笔账都算了。

</Predict>

<RouteBlock route="hip">

**怎么写**：`wmma_naive` 一组一个 wave，算 $C$ 的一块 16 × 16：$A$ 的一行一次读 16 字节（`*(const half8*)`），$B$ 的一列读 8 次，读进来的一份只进一条 WMMA。`wmma_lds` 一组 4 个 wave 算 64 × 64：每圈整组先把 $A$ 的 64 行、$B$ 的 64 列各 16 个数搬进 LDS，$B$ 转过来放，再让每个 wave 读 2 份 $A$、2 份 $B$ 做 4 条 WMMA。两个都不查越界。

<BlasBench route="hip" />

**编成哪条**：参考机器上编的样例里，`wmma_lds` 搬 $B$ 的那一行是 {{ opsStarting(LDS_LINES.storeB, 'global_load') }} 条 2 字节的读，凑齐 8 个数再一条 `ds_store_b128` 放进 LDS；WMMA 那一行是 {{ opCount(LDS_LINES.compute, 'ds_load_b128') }} 条 `ds_load_b128` 和 {{ opsStarting(LDS_LINES.compute, 'v_wmma') }} 条 `v_wmma_f32_16x16x16_f16`。LDS {{ HIP_ROWS.wmma_lds.lds / 1024 }} KB，VGPR {{ HIP_ROWS.wmma_lds.vgpr }} 个，没有溢出。`wmma_naive` 写回 $D$ 是 {{ opsStarting(NAIVE_LINES.store, 'global_store') }} 条 2 字节的写（`global_store_b16` 写一个 VGPR 的低 16 位，`global_store_d16_hi_b16` 写高 16 位）：$D$ 的一列在显存里相邻两个相隔 $N$ 个。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：同一个 `matmul_kernel` 换块的大小和 `num_warps`：{{ KERNELS.triton.map((k) => k.name).join('、') }}。块和 wave 怎样对到一条条 WMMA 上，由编译器排。

<BlasBench route="triton" />

**编成哪条**：参考机器上编的样例里，{{ TR64 }}（$\mathrm{BK} = {{ TRITON_ROWS[TR64].BK }}$）的 TTGIR 把 4 个 wave 排成 {{ TRITON_ROWS[TR64].waveGrid.m }} × {{ TRITON_ROWS[TR64].waveGrid.n }}，每个 wave 算 {{ ACC[TR64].aFrags }} × {{ ACC[TR64].bFrags }} 块；`tl.dot` 那一行有 {{ opsStarting(TRITON_LINES[TR64].dot, 'v_wmma') }} 条 WMMA，正好是 $K$ 走 {{ TRITON_ROWS[TR64].BK }} 时一个 wave 的量。{{ TR128 }} 排成 {{ TRITON_ROWS[TR128].waveGrid.m }} × {{ TRITON_ROWS[TR128].waveGrid.n }}，每个 wave {{ ACC[TR128].aFrags }} × {{ ACC[TR128].bFrags }} 块：VGPR {{ TRITON_ROWS[TR128].vgpr }} 个，LDS {{ TRITON_ROWS[TR128].lds / 1024 }} KB，一条 SIMD 住 {{ TRITON_ROWS[TR128].waves }} 个 wave（{{ OCC.code }} 关的算法）。

</RouteBlock>

Notebook 这一段在 ${{ HANDS_ON }}^3$ 上测：数据是 −4 到 4 的整数，存成 FP16，几种写法用 {{ REDUCE.code }} 关的 `hg.rounds` 先逐位核对再计时。

表里的库是 PyTorch 在 ROCm 上调的两个矩阵库 rocBLAS 和 hipBLASLt：Notebook 用 `hg.blas` 换 <a :href="TORCH_BLAS">torch.backends.cuda.preferred_blas_library</a>，进去时打印用的是哪个库、哪一版。PyTorch main 的源码（<a :href="TORCH_CONTEXT">Context.cpp</a> 的 blasDefaultBackend、<a :href="TORCH_HOOKS">CUDAHooks.cpp</a>）里，所有 GPU 都是 gfx1200、gfx1201（ROCm 6.4 以上编的）时默认用 hipBLASLt；你那版 PyTorch 用哪个，以 `hg.blas` 打印的为准。

<RouteBlock route="hip">

**这一关的参考记录**：`hg.blas` 打印的是 rocBLAS {{ H.libraries.rocBLAS }}、hipBLASLt {{ H.libraries.hipBLASLt }}。两个库差不多：rocBLAS {{ H.blas.rocBLAS.ms }} ms，hipBLASLt {{ H.blas.hipBLASLt.ms }} ms。`wmma_lds` 要 {{ H.blas.wmma_lds.ms }} ms，速度是 `wmma_naive` 的 {{ speedText(H.blas.wmma_naive.ms, H.blas.wmma_lds.ms) }} 倍，只有 rocBLAS 的 {{ ofRocblas(H, 'wmma_lds') }}。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：`hg.blas` 打印的是 rocBLAS {{ T.libraries.rocBLAS }}、hipBLASLt {{ T.libraries.hipBLASLt }}，中位数是 {{ T.blas.rocBLAS.ms }} ms 和 {{ T.blas.hipBLASLt.ms }} ms，差不多。三种块里 {{ TR128 }} 最快，{{ T.blas[TR128].ms }} ms，是 rocBLAS 的 {{ ofRocblas(T, TR128) }}；{{ TR64 }} 是 {{ ofRocblas(T, TR64) }}，{{ TRITON_ONE }} 只有 {{ ofRocblas(T, TRITON_ONE) }}。

</RouteBlock>

上面的「账和实测并排」默认画的就是这张表；你卡上的表也可以贴进去。

## 原理：WMMA、矩阵片段和混合精度

三个词管三件事：WMMA 是一条指令算一块，矩阵片段是这一块怎样分到每个 lane，混合精度是用什么格式乘、用什么格式加。

<ConceptCard term="wmma" code="v_wmma_f32_16x16x16_f16">

一个 wave 的 32 个 lane 一起算 $D = A B + C$，RDNA4 上一条是 16 × 16 × 16。ISA 16.10 节的伪代码先把[执行掩码](/handbook/#exec-mask) EXEC 设成全 1，算完再换回来：不管 `if` 里留下几个 lane，32 个 lane 的寄存器都会被拿去算。所以出界的 lane 不能先 `return`，读不到的数放 0，照样参加。

</ConceptCard>

<ConceptCard term="matrix-fragment" code="half8 af; float8 acc;">

一个矩阵在一个 lane 里的那一份：$A$、$B$ 各 8 个 FP16（4 个 VGPR），$C$、$D$ 各 8 个 FP32（8 个 VGPR）。哪一份给谁是指令规定的：$A$ 按行、$B$ 按列、$D$ 按列分成上下两半。想要别的排法，要么在 lane 之间换数，要么像 Triton 那样把 $A$、$B$ 对调。

</ConceptCard>

<ConceptCard term="mixed-precision" formula="\text{FP16} \times \text{FP16} \to \text{FP32}">

$A$、$B$ 用低精度存、低精度乘，累加用 FP32。乘的格式越短，一个时钟算得越多；丢掉的精度和范围，累加补不回来。FP16 范围小，BF16 精度低，FP8、BF8 两样都少，要先缩放。

</ConceptCard>

<DeepDive title="$K$ 的编号为什么可以不一样">

- 硬件把一个寄存器位置认作「第几个 $K$」：ISA 7.12.2 节的表是 lane {K[2], 行[3:0]}、VGPR {K[3], K[1]}、半个 VGPR K[0]。
- 你往这个位置放 $A_{ik}$ 和 $B_{kj}$ 时，只要两边放的是同一个 $k$，乘出来的就是 $A_{ik} B_{kj}$；$K$ 是求和的下标，加的顺序变了，和不变。所以 GPUOpen 的写法（lane $i$ 拿前 8 个 $K$）和 ISA 的表都对，从乘积上也分不出硬件到底按哪种编号。
- 只有一边换了顺序才会错：$A$ 照 GPUOpen 放、$B$ 照 ISA 的表放，有一半的乘积配错了 $K$。
- 想查别的 WMMA 的排法，ISA 7.12 节推荐 AMD 的 <a :href="CALCULATOR">Matrix Instruction Calculator</a>。

</DeepDive>

<DeepDive title="产品页的峰值从哪来">

- FP16 的 {{ FP16_MATRIX }} 是每个 CU 每个时钟 ${{ RDNA4.fp16 }} \text{ 次} \times 64 \text{ 个 CU} \times \text{ {{ BOOST_GHZ }} GHz}$：按标称最高的加速频率算，是上限。
- 产品页还写了带结构化稀疏的数（FP16 {{ SPARSE }}），那是另一种指令 SWMMAC（ISA 7.12.3 节）：$A$ 每 4 个数里有 2 个是 0，只存另外 2 个。这一关的 WMMA 不用它。
- ISA 16.10 节说 WMMA 把行列的点积分到向量 ALU 上算（distributed across the vector ALU）。7.12.1 节列了它和前后指令的数据相关：例如紧接着的 VALU 指令要读上一条 WMMA 的结果，硬件可能停下来等。

</DeepDive>

<DeepDive title="编译样例和实测从哪来">

- 编译样例：Notebook 里的源码在参考机器上编成 {{ ARCH }} 的汇编，VGPR、scratch、LDS 用 `hg.occupancy` 的同一份代码读，指令用 `hg.isa` 的同一份代码列（`scripts/course/matrix-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，按实际启动时的特化编，和这一关参考记录里 `hg.isa`、`hg.occupancy` 用的是同一个编译器。
- 编译这一步不要 GPU，数的是汇编里写了几条，不是测的。换个 ROCm、Triton 版本，寄存器和指令可能不一样；在你的卡上，以 Notebook 里 `hg.isa`、`hg.occupancy` 打印的为准。
- 存数的结果是按就近舍入算的（同 PyTorch 的 `.to()`），单测拿 {{ TOOLS.torch }} 的结果逐个核对过。
- 峰值是产品页的标称值。实测的有两份：{{ ROOFLINE.code }} 关参考记录里的 FMA 峰值和两次 torch.mm（热身用的），这一关参考记录里 `hg.formats` 和动手第三段、挑战的几张表。

</DeepDive>

## 挑战：任意形状都对、又够快

挑战在实验室 Notebook 里做：`mine` 算 $C = A B$，$A$、$B$、$C$ 都是 FP16，同 `torch.mm`。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '大矩阵够快', '长矩阵也够快']" unordered note="">
<template #star1>

- **怎么查**：七种形状都校验，`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **看哪里**：大矩阵那张 `hg.compare` 表，mine 的「相对 torch」不小于 {{ STAR2 }} 就拿到。

</template>
<template #star3>

- **看哪里**：长矩阵那张表，mine 的「相对 torch」不小于 {{ STAR3 }} 就拿到。

</template>
</StarGoals>

{{ ROOFLINE.code }} 关的参考记录里，${{ BIG }}^3$ 的 FP16 torch.mm 要 {{ MM16.ms }} ms，★2 就是 mine 不超过 {{ STAR2_MS }} ms（你的卡以同一张表里的 torch 为准）。长矩阵是 {{ LONG.M }} × {{ LONG.K }} 乘 {{ LONG.K }} × {{ LONG.N }}：64 × 64 的块只有 {{ LONG_GROUPS_64 }} 组，128 × 128 的只有 {{ LONG_GROUPS_128 }} 组；$K$ 一圈走 16 时，每组要走 {{ LONG.K / 16 }} 圈。

<RouteBlock route="hip">

**直接算**：`naive` 就是探索三的 `wmma_naive`：两组矩阵的边都是 16 的倍数，它算得对。两张 `hg.compare` 表的「相对 torch」那一列，看 naive 有 torch 的几分之一。

**改 mine**：骨架是一个 wave 算一块 16 × 16、每个数都查越界的 WMMA，任意形状都对，只是慢。探索三的写法都能用：LDS、每个 wave 算几块、一次读 16 字节。要查的：

- 出界的读放 0，出界的不写；
- $K$ 或 $N$ 不是 8 的倍数时，一行的开头对不齐，别用 16 字节的读；
- WMMA 要整个 wave 一起做，出界的 lane 不能先 `return`；
- 改了一组几个线程，就把 `mine_block` 改成一样的数。

**拿证据**：大矩阵那张表 mine 的「相对 torch」不小于 {{ STAR2 }} 是 ★2，长矩阵的不小于 {{ STAR3 }} 是 ★3。不够时，用 `hg.tiles(..., dtype=torch.float16)` 算两组矩阵的账，用 `hg.occupancy(mine, block=mine_block)` 看 VGPR、LDS 和住几个 wave，用 `hg.isa(mine)` 数一圈读几次、做几条 WMMA。

</RouteBlock>
<RouteBlock route="triton">

**直接算**：`naive` 用 `matmul_kernel` 最小的块：16 × 16、1 个 wave。两张 `hg.compare` 表的「相对 torch」那一列，看 naive 有 torch 的几分之一。

**改 mine**：改块的大小（$\mathrm{BM}$、$\mathrm{BN}$、$\mathrm{BK}$，都要是 2 的幂，至少 16）、`num_warps`、`num_stages`。大矩阵和长矩阵可以用不同的配置：在 `mine` 里按 $M$、$N$、$K$ 选。

**拿证据**：同 HIP 版，大矩阵 mine 的「相对 torch」不小于 {{ STAR2 }} 是 ★2，长矩阵的不小于 {{ STAR3 }} 是 ★3。不够时用 `hg.tiles(..., dtype=torch.float16)` 算账，把 `mine(big_a, big_b, big_c)` 的返回值交给 `hg.occupancy`、`hg.isa` 看。

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：参考解一组 8 个 wave 算 128 × 128（`mine_block = 256`），每个 wave 算 2 × 4 块 WMMA；$K$ 是 8 的倍数时，$A$ 一行上 8 个数一次读 16 字节，$B$ 还是逐个读。七种形状都对，大矩阵是 torch.mm 的 {{ vs(H.big, 'mine') }}，长矩阵是 {{ vs(H.long, 'mine') }}，三颗星。参考运行末尾把几种写法放进同一张表比（$\text{torch 的耗时} / \text{这一行的耗时}$）：

| 写法 | 一组几个 wave | 大矩阵 | 长矩阵 |
| --- | --- | --- | --- |
| `wmma_naive`（不查越界） | 1 | {{ vs(H.ways.big, 'wmma_naive') }} | {{ vs(H.ways.long, 'wmma_naive') }} |
| 64 × 64，$A$、$B$ 都逐个读 | 4 | {{ vs(H.ways.big, '64×64 · 逐个读') }} | {{ vs(H.ways.long, '64×64 · 逐个读') }} |
| 64 × 64，$A$ 一次读 16 字节 | 4 | {{ vs(H.ways.big, '64×64 · A 一次 16 字节') }} | {{ vs(H.ways.long, '64×64 · A 一次 16 字节') }} |
| 128 × 128，$A$ 一次读 16 字节（参考解） | 8 | {{ vs(H.ways.big, '128×128 · A 一次 16 字节（参考解）') }} | {{ vs(H.ways.long, '128×128 · A 一次 16 字节（参考解）') }} |

$A$ 改成一次读 16 字节，大矩阵、长矩阵都快了一倍多。块从 64 × 64 换成 128 × 128，大矩阵从 {{ vs(H.ways.big, '64×64 · A 一次 16 字节') }} 涨到 {{ vs(H.ways.big, '128×128 · A 一次 16 字节（参考解）') }}，过了 {{ STAR2 }}；长矩阵只从 {{ vs(H.ways.long, '64×64 · A 一次 16 字节') }} 到 {{ vs(H.ways.long, '128×128 · A 一次 16 字节（参考解）') }}。

长矩阵只有三成多，没改的是 $B$：一列上 8 个数，相邻两个相隔 $N$ 个，每个线程每圈还要读 8 次、每次 2 字节。练习 3 的 `global_load_tr_b128` 一条指令就能把 $B$ 读成 WMMA 要的排法。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：参考解的块是 128 × 128、$\mathrm{BK} = 64$、8 个 wave、`num_stages = 2`，大矩阵、长矩阵用同一种。七种形状都对，大矩阵是 torch.mm 的 {{ vs(T.big, 'mine') }}，长矩阵是 {{ vs(T.long, 'mine') }}：比 torch.mm 还快，三颗星。参考运行末尾几种配置比一比（$\text{torch 的耗时} / \text{这一行的耗时}$）：

| 块 $\mathrm{BM} \times \mathrm{BN} \times \mathrm{BK}$ | `num_warps` | `num_stages` | 大矩阵 | 长矩阵 |
| --- | --- | --- | --- | --- |
| 16 × 16 × 16 | 1 | 1 | {{ vs(T.ways.big, '16×16×16 · 1 个 wave') }} | {{ vs(T.ways.long, '16×16×16 · 1 个 wave') }} |
| 64 × 64 × 32 | 4 | 1 | {{ vs(T.ways.big, '64×64×32 · 4 个 wave') }} | {{ vs(T.ways.long, '64×64×32 · 4 个 wave') }} |
| 128 × 128 × 32 | 8 | 2 | {{ vs(T.ways.big, '128×128×32 · 8 个 wave · 2 级') }} | {{ vs(T.ways.long, '128×128×32 · 8 个 wave · 2 级') }} |
| 128 × 128 × 64（参考解） | 8 | 2 | {{ vs(T.ways.big, '128×128×64 · 8 个 wave · 2 级') }} | {{ vs(T.ways.long, '128×128×64 · 8 个 wave · 2 级') }} |
| 128 × 256 × 32 | 8 | 2 | {{ vs(T.ways.big, '128×256×32 · 8 个 wave · 2 级') }} | {{ vs(T.ways.long, '128×256×32 · 8 个 wave · 2 级') }} |

64 × 64 × 32、4 个 wave 两条线都过了，大矩阵只比 {{ STAR2 }} 高一点。几种配置里，128 × 256 的块在大矩阵上最快，在长矩阵上却比两种 128 × 128 都慢：输出 {{ LONG.M }} × {{ LONG.N }} 只分得出 {{ WIDE_GROUPS }} 组，比 {{ CUS }} 个 CU 还少。

</RouteBlock>

<LabCard />

## 你现在能……

- 说出一条 WMMA 的 $A$、$B$、$D$ 各分到哪个 lane 的哪个 VGPR，按这个排法写读写（HIP），或读懂编译器排的布局（Triton）
- 按精度、范围和速度挑格式：说出 FP16、BF16、FP8 各丢掉什么、换来多少
- 让读进来的每一份 $A$、$B$ 进好几条 WMMA，写出整个矩阵乘，再和 rocBLAS、hipBLASLt 比

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的 WMMA 算一次矩阵乘。下一关要连着算两次，中间夹一个 softmax：第一次的结果不写回显存，留在寄存器里接着用，就像检查点第一题那样。

- 回到基础：[{{ TILING.code }}「{{ TILING.title }}」](/trial/gemm-tiling/)讲分块和复用；[{{ ROOFLINE.code }}「{{ ROOFLINE.title }}」](/forge/roofline/)讲屋顶线和 FP16 冒出 FMA 屋顶的那次实测；{{ WAVE.code }} 关讲 lane 之间换数，{{ READ_ISA.code }} 关讲怎么读汇编。
- 深入一层：ISA 7.12 节（WMMA）、7.5 节（8 位浮点）；GPUOpen 的 <a :href="GPUOPEN">Using the Matrix Cores of AMD RDNA 4 architecture GPUs</a> 和 <a :href="GPUOPEN_FUSED">WMMA guide part 1</a>（$A$、$B$ 对调拿到转置的 $D$，连着算两次矩阵乘）。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-gemm-matrix-cores/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索二 hg.formats 那张表（六种格式的误差和耗时，「六种格式」画的就是它；两条路线这一段的代码一样），动手第三段 rocBLAS、hipBLASLt 和 wmma_naive、wmma_lds 的耗时（「账和实测并排」默认画它），挑战里 mine、torch.mm 和几种写法拆开比的耗时。编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-gemm-matrix-cores/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：动手第三段两个库和三种块的耗时，挑战里 mine、torch.mm 和几种配置的耗时；编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">热身和「账和实测并排」最上面两行出自 {{ ROOFLINE.code }} 关的参考记录（{{ REF.name }}）：<RichText :text="`$${BIG}^3$`" /> 的 torch.mm，FP32 {{ ROOF.mm.ms }} ms（{{ ROOF.mm.tflops.toFixed(1) }} TFLOPS），FP16 {{ MM16.ms }} ms（{{ MM16.tflops }} TFLOPS）；FMA 峰值 {{ ROOF.tflops }} TFLOPS。峰值是产品页的标称值。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-7 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr8-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr8-hello__art {
  flex: none;
}

.tr8-hello__line {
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
.hg-shell.is-plain .tr8-hello__art {
  display: none;
}

.hg-shell.is-plain .tr8-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

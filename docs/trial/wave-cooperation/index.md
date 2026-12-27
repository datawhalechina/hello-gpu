---
layout: stage
stage: trial-wave-cooperation
newTerms: [cross-lane, dpp, scan]
evidence: mixed
description: 一个 wave 的 lane 不经过 LDS 也能换数：ds_bpermute 借 LDS 的硬件按下标取，DPP 在一行 16 个 lane 里取、取数和运算是一条指令，permlanex16 到另一行取，readlane 读进 SGPR。归约和前缀和都能在一个 wave 里做完；挑战是很长一行的前缀和。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES } from '@course/hardware.ts'
import LaneExchange from './scenes/LaneExchange.vue'
import ReduceSteps from './scenes/ReduceSteps.vue'
import ScanSteps from './scenes/ScanSteps.vue'
import RoundsBench from './scenes/RoundsBench.vue'
import {
  ARCH, BIG, BOOK, HERE, HIP_SAMPLES, INFINITY_CACHE_MB, LANES, LDS_VS_WAVE, ROW, SAMPLE_DATE, SCAN_ADDS, SCAN_ROW, SMALL,
  STAGE_ID, TOOLS, TRITON_SAMPLES, lineOps, mibOf, opText, reduceMethod, speedText, stepCounts,
} from './waves.ts'

const S = STAGE_ID
const GOAL = '让一个 wave 里的 lane 不经过 LDS 换数：看清每种换法编成哪条指令，再写很长一行的前缀和，大小两个矩阵都接近拷贝的速度。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const MEM = stageById('trial-memory-advanced')
const READ_ISA = stageById('trial-read-isa')
const REDUCE = stageById('forge-reduction-practice')
const NOVICE_REDUCE = stageById('novice-reduction')
const YOUR_GPU = stageById('forge-your-gpu')

// 一手资料：RDNA4 指令集手册、AMD GPUOpen、ROCm 的文档和源码、Triton 的文档和源码。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const GPUOPEN_XLANE = 'https://gpuopen.com/learn/amd-gcn-assembly-cross-lane-operations/'
const HIP_SHUFFLE_DOC = 'https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#warp-shuffle-functions'
const HIP_WARP = 'https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/hipamd/include/hip/amd_detail/amd_warp_functions.h'
const TL_GATHER = 'https://triton-lang.org/main/python-api/generated/triton.language.gather.html'
const TL_REDUCE = 'https://triton-lang.org/main/python-api/generated/triton.language.reduce.html'
const TL_SCAN = 'https://triton-lang.org/main/python-api/generated/triton.language.associative_scan.html'
const TRITON_UTILITY = 'https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp'
const TRITON_TARGET = 'https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp'
const TRITON_SCAN = 'https://github.com/triton-lang/triton/blob/v3.8.0/lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp'

// 实测：2-8 关的参考记录（实验档案馆），HIP 版练习 3 的两行。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROUND_HREF = withBase(archiveHref(LDS_VS_WAVE.entry))
const { wave: WAVE, lds: TREE_RUN } = LDS_VS_WAVE
const GAP = ((TREE_RUN.ms / WAVE.ms - 1) * 100).toFixed(1)

// 汇编样例（samples.json，参考机器上编的）：正文里的指令和条数都从这里读。
const EX_HIP = HIP_SAMPLES.exchange
const EX_TRITON = TRITON_SAMPLES.exchange
const opsOf = (sample, marker) => lineOps(sample, marker).map(opText).join(' · ')
const HIP_DPP = ['0x111', '0x161'].map((marker) => opsOf(EX_HIP, marker)).join('、')
const TREE = stepCounts(reduceMethod('lds').steps)
const UNROLL = HIP_SAMPLES.wave_shfl.counts.crossbar / stepCounts(reduceMethod('shfl').steps).crossbar
const BIG_MIB = mibOf(BIG)
const SMALL_MIB = mibOf(SMALL)

// 实测：这一关的参考记录（waves.ts 的 HERE，实验档案馆里这一关的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'copy') => speedText(table[base], table[name])

const pTree = [
  { label: 'wave 内快得多：LDS 树每轮都要等整组', why: `参考记录里 ${WAVE.name} 是 ${WAVE.ms} ms，${TREE_RUN.name} 是 ${TREE_RUN.ms} ms，只差 ${GAP}%。` },
  { label: 'LDS 树快：少了 wave 内那几步交换', why: `${TREE_RUN.name} 是 ${TREE_RUN.ms} ms，比 ${WAVE.name} 的 ${WAVE.ms} ms 还慢一点点，差 ${GAP}%。` },
  { label: '差不多', correct: true, why: `${WAVE.name} ${WAVE.ms} ms（${WAVE.gbps} GB/s），${TREE_RUN.name} ${TREE_RUN.ms} ms（${TREE_RUN.gbps} GB/s），差 ${GAP}%。两种都在等显存：合的那几步，藏在读 256 MiB 的时间里。` },
  { label: '我不确定', why: '不确定也没关系，探索二就是为这个改了实验。' },
]

const pRow = [
  { label: 'lane 15 的', why: 'lane 15 在第一行，lane 16 是第二行的开头。DPP 只在一行 16 个 lane 里取。' },
  { label: '没拿到', correct: true, why: 'lane 16 是第二行的开头，往前没有第 1 个。手册把这叫越界：bound_ctrl = 0 时这个 lane 不写（ISA 7.9.1 节的表 39），留着原来的数。lane 0 也一样。' },
  { label: 'lane 31 的：在一行里转一圈', why: '转一圈是 row_ror（循环右移），不是 row_shr。' },
  { label: '我不确定', why: '不确定也没关系，下面的图把每个 lane 拿到谁的都写出来了。' },
]

const pBarrier = [
  { label: '1 次：写完 LDS 等一次就够', why: '每一轮都要等上一轮写完，才能去读后一半的格子。' },
  { label: '5 次：一轮一次', why: '5 轮各一次；最后线程 0 读第 0 格之前还要一次。' },
  { label: '6 次', correct: true, why: `每轮开头一次，5 轮；读第 0 格之前再一次。参考机器上编的样例里，汇编有 ${HIP_SAMPLES.lds_tree.counts.barrier} 条 s_barrier_wait、${TREE.lds} 条读写 LDS 的指令。wave 内的两种写法，一次 barrier 也不用。` },
  { label: '我不确定', why: '下面的分步演示可以一步一步数。' },
]

const pScan = [
  { label: '7 次：128 是 2 的 7 次方', why: '每个 lane 先在寄存器里扫自己的 4 个数，lane 之间扫的还是 32 个和。' },
  { label: '20 次：每个数都要换 5 次', why: '同一个 lane 的 4 个数在寄存器里扫，不用换。' },
  { label: '6 次：扫 5 步，再取一次前一个 lane 的', correct: true, why: `lane 之间扫 32 个和：5 步。扫完，每个 lane 再取前一个 lane 扫到的（前面几个 lane 的和），加回自己的 4 个数。Triton 派 1 个 wave 时就是这样：样例里 ${TRITON_SAMPLES.scan_1.counts.crossbar} 条 ds_bpermute_b32。` },
  { label: '我不确定', why: '下面的分步演示可以换成每个 lane 4 个数。' },
]

const checkpoint = [
  {
    q: '一个 wave32 里做 DPP 的 row_shr:2（每个 lane 取同一行往前第 2 个），bound_ctrl = 0。哪几个 lane 不写？',
    options: [
      { label: 'lane 0、1', why: '只数了第一行。lane 16、17 是第二行的开头，往前第 2 个在另一行：DPP 不跨行，也算取不到。' },
      { label: 'lane 0、1、16、17', correct: true, why: '每一行的前两个 lane 往前没有第 2 个：一行 16 个 lane，两行各两个。' },
      { label: '一个也没有：lane 16 取 lane 14', why: '那是 __shfl_up(v, 2) 的取法：它编成 ds_bpermute，不分行。DPP 只在一行里取。' },
    ],
  },
  {
    q: '用 DPP 的 row_shr 写前缀积：第 $i$ 个位置是前 $i + 1$ 个数的乘积。update_dpp 的 old（取不到时留下的数）该填几？',
    options: [
      { label: '0，同前缀和', why: '乘上 0，后面全变成 0。前缀和填 0，是因为加 0 不改变结果。' },
      { label: '1', correct: true, why: '取不到就乘 1，不改变结果：1 是乘法的单位元。求最大值要填 $-\\infty$，道理一样。' },
      { label: '这个 lane 自己的数', why: '自己的数乘了两遍：lane 0 会变成 $x_0$ 的平方。' },
    ],
  },
  {
    q: '一组 256 个线程（8 个 wave）求和，每个 wave 先用 DPP 合出自己的和。8 个 wave 的和怎么合到一起？',
    options: [
      { label: '接着用 DPP，跨 wave 去取', why: 'DPP 只在一个 wave 的一行里取，跨不了 wave。' },
      { label: '每个 wave 的和放进 LDS，__syncthreads() 以后再合', correct: true, why: '跨 lane 操作只在同一个 wave 里。wave 之间要经过 LDS、等同步屏障：2-8 的 block_sum、Triton 派 2 个 wave 以上的 tl.reduce 都是这样。' },
      { label: '用 v_readlane_b32 读别的 wave 的 lane', why: 'readlane 读的是同一个 wave 里的 lane，读进的是这个 wave 自己的 SGPR。' },
    ],
  },
]
</script>

# 3-6 wave 内协作

<div class="tr6-hello">
  <Mascot class="tr6-hello__art" :size="64" />
  <p class="tr6-hello__line">{{ MEM.code }} 在货架上换数。这一关，小队里直接递。</p>
</div>

一个 wave 的 {{ LANES }} 个 lane 各有各的[向量寄存器](/handbook/#vgpr)。要拿别的 lane 的数，{{ MEM.code }} 走的是 [LDS](/handbook/#lds)：先写进去，用[同步屏障](/handbook/#barrier)等整组写好，再读出来。

同一个 wave 里还有更近的路：[跨 lane 操作](/handbook/#cross-lane)直接拿别的 lane 寄存器里的数，不经过 LDS 的读写。这一关先看有哪几种、各编成哪条指令，再测 LDS 归约和 wave 内归约差多少，最后写[前缀和](/handbook/#scan)。

道理两条路线一样，写法不一样：HIP 自己调用 `__shfl` 系列和 [DPP](/handbook/#dpp)；Triton 写 `tl.reduce`、`tl.associative_scan`，再到汇编里找编译器用了哪条。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七种形状都算对；★2、★3 和同一张卡上用 `copy_` 拷贝同样多的数据比速度，一个放不进缓存的大矩阵，一个放得进的小矩阵。

</Mission>

## 热身：换一种合并的办法，快了吗

{{ REDUCE.code }} 关的两阶段归约，组里用的是 [wave 内归约](/handbook/#wave-reduction)：`partial_sum` 在一个 wave 里用 `__shfl_down` 交换，几个 wave 的和再经过 LDS。练习 3 换成 `partial_lds`：组里全用 LDS 半距树，每轮 `__syncthreads()`。

<Predict :stage="S" id="tr6-p-tree" question="2-8 的练习 3：组数、读法都不变，只把组内合并从 wave 内交换换成 LDS 半距树。读 $2^{26}$ 个 FP32，哪个快？" :options="pTree">

数据是 {{ REDUCE.code }} 关的<a :href="ROUND_HREF">参考记录</a>（{{ REF.name }}，HIP 版练习 3，组数是 CU 数的 4 倍）。卡在读显存上时，比不出合并本身的快慢；探索二让数留在寄存器里再比。

</Predict>

## 探索一：谁拿到谁的数

一个 lane 要拿别的 lane 的数，RDNA4 有四种指令（ISA 7.9 节有一张总表）：

- `ds_bpermute_b32`：借 LDS 的硬件按下标取，哪两个 lane 都行（ISA 12.5.2 节）。它不往 LDS 里存，没分配 LDS 的 wave 也能用；可它是 LDS 指令，结果要用 `s_wait_dscnt` 等回来。
- DPP：加在向量指令上的修饰，第一个源操作数从别的 lane 取，取数和运算是同一条指令（ISA 7.9.1 节）。它只在一行 {{ ROW }} 个 lane 里取：`row_shr:k` 取同一行往前第 $k$ 个，`row_xmask:k` 取同一行的 `lane ^ k`。
- `v_permlanex16_b32`：到另一行去取，每个位置取哪一个由两个选择参数决定（ISA 16.12 节的伪代码）。
- `v_readlane_b32`：把一个 lane 的数读进[标量寄存器](/handbook/#sgpr)，整个 wave 共用这一份（ISA 16.12 节）。

<Predict :stage="S" id="tr6-p-row" question="DPP 的 row_shr:1：每个 lane 取同一行往前第 1 个 lane 的数。lane 16 拿到谁的？" :options="pRow">

下面的图可以切换换法、换 $k$ 看。

</Predict>

<RouteBlock route="hip">

**怎么写**：`__shfl_xor`、`__shfl_up`、`__shfl` 是 HIP 的 shuffle 函数（<a :href="HIP_SHUFFLE_DOC">HIP 文档 Warp shuffle functions</a>）。ROCm 的 <a :href="HIP_WARP">amd_warp_functions.h</a> 把它们都写成 `__builtin_amdgcn_ds_bpermute`：先算出要取的 lane，再按下标取；`__shfl_up(v, d)` 的前 $d$ 个 lane 往前没有，拿自己的。DPP、permlanex16、readlane 用 clang 的内建函数：`__builtin_amdgcn_update_dpp(old, src, dpp_ctrl, row_mask, bank_mask, bound_ctrl)` 的 `dpp_ctrl` 按 ISA 7.9.1 节的编码写，`row_shr:k` 是 0x110 + $k$，`row_xmask:k` 是 0x160 + $k$。permlanex16 和 readlane 的内建函数只收整数，float 要用 `__float_as_int` 按位传。

<LaneExchange route="hip" />

**编成哪条**：参考机器上编的样例里，三个 `__shfl` 各是一条 `ds_bpermute_b32`，整段一共 {{ EX_HIP.counts.crossbar }} 条，只在写回之前等了 {{ EX_HIP.counts.wait }} 次 `s_wait_dscnt`：编译器先把三条都发出去，再一起等。两个 DPP 是 {{ HIP_DPP }}；permlanex16、readlane 各一条，都不用等 LDS。

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：Triton 没有直接的 shuffle。`tl.gather(v, index, 0)` 按下标取（<a :href="TL_GATHER">tl.gather</a>）；一个 program 只有一个 wave 时，编译器在 wave 里换。Notebook 的 `exchange_kernel` 用它写了四种换法。

<LaneExchange route="triton" />

**编成哪条**：参考机器上编的样例里，按下标取的三种（`lane ^ 1`、`lane - 1`、`lane ^ 16`）各是一条 `ds_bpermute_b32`，一共 {{ EX_TRITON.counts.crossbar }} 条；都取 lane 0 的那一种，编译器换成了 `v_readlane_b32`：下标在整个 wave 里都一样，读一个 lane 就够。Triton 3.8.0 的 AMD 后端（<a :href="TRITON_UTILITY">Utility.cpp</a> 的 `shuffleCommonImpl`）里，按下标取、往前取都用 `ds_bpermute`；按异或取在 RDNA 上用 DPP 的 `row_xmask`（掩码小于 16）或 permlanex16（16 到 31）。

</RouteBlock>

能跨行、能按任意下标取的只有 ds_bpermute，代价是等 LDS 的硬件把数送回来；DPP 只在一行里取，可取数和运算在一条指令里。

## 探索二：归约：LDS 还是 wave 内

热身里比不出快慢，是因为合的那几步藏在等显存的时间里。Notebook 这一段让数留在寄存器里：每组只读一次，再合 64 次，每次先给每个数加上 r（第几次），编译器就不能把 64 次并成一次。

<Predict :stage="S" id="tr6-p-barrier" question="LDS 半距树合一次 32 个数（Notebook 的 lds_tree），要几次 __syncthreads()？" :options="pBarrier">

分步演示里选「LDS 树」，数一数 barrier。

</Predict>

<ReduceSteps />

LDS 树每一轮都是 写 LDS → barrier → 读 LDS → 加。蝶形每一步一条 `ds_bpermute_b32`，不用 barrier，可每步都要等它送回来。DPP 一步就是一条 `v_add_f32_dpp`，跨行那一步换成 `v_permlanex16_b32`，都不碰 LDS。

<RouteBlock route="hip">

**怎么写**：三种写法都是一组一个 wave。`lds_tree`：数放进 LDS，半距树 5 轮。`wave_shfl`：`__shfl_xor` 蝶形 5 步，每个 lane 都拿到 32 个数的和。`wave_dpp`：前 4 步用 DPP 的 `row_xmask:8、4、2、1` 在一行里换，最后一步用 `v_permlanex16_b32` 拿另一行的和（分步演示里的「DPP · row_xmask」）。

**编成哪条**：参考机器上编的样例里，LDS 树的 64 次循环没有展开（里面的 5 轮展开了）：合一次要 {{ HIP_SAMPLES.lds_tree.counts.lds }} 条读写 LDS 的指令、{{ HIP_SAMPLES.lds_tree.counts.barrier }} 条 `s_barrier_wait`。另两种展开成 {{ UNROLL }} 份：`__shfl_xor` 有 {{ HIP_SAMPLES.wave_shfl.counts.crossbar }} 条 `ds_bpermute_b32`，DPP 有 {{ HIP_SAMPLES.wave_dpp.counts.dpp }} 条 `v_add_f32_dpp`、{{ HIP_SAMPLES.wave_dpp.counts.permlane }} 条 `v_permlanex16_b32`，一条读写 LDS 的指令也没有。

<RoundsBench route="hip" kind="reduce" />

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`tl.reduce(v + r, 0, add)` 配上自己写的 `add`，和 `tl.sum` 一样（<a :href="TL_REDUCE">tl.reduce</a>）。一个 program 合 256 个数，派 1、2、4、8 个 wave：1 个 wave 时每个 lane 先在寄存器里加 8 个数，再在 wave 里合；8 个 wave 时每个 lane 一个数，每个 wave 合完，8 个和经过 LDS 再合。

**编成哪条**：参考机器上编的样例里，1 个 wave 时没有读写 LDS 和 barrier，只有 `v_add_f32_dpp`（`row_shr:8、4、2、1`）、`v_permlanex16_b32` 和 `v_readlane_b32`，就是分步演示里的「DPP · row_shr」，出自 Triton 3.8.0 的 <a :href="TRITON_TARGET">TargetInfo.cpp</a>（`warpReduce`），源码注释里引的就是 GPUOpen 讲跨 lane 操作的那篇文章。2 个 wave 以上多了读写 LDS 和 barrier（样例里 2 个 wave 时读写 LDS {{ TRITON_SAMPLES.sums_2.counts.lds }} 条、barrier {{ TRITON_SAMPLES.sums_2.counts.barrier }} 条），读回来的几个 wave 的和再用 DPP 的 `row_xmask` 合。

<RoundsBench route="triton" kind="reduce" />

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：合 64 次，LDS 树要 {{ H.rounds.reduce['LDS 树'] }} ms，`__shfl_xor` {{ H.rounds.reduce.__shfl_xor }} ms，DPP {{ H.rounds.reduce.DPP }} ms：DPP 的速度是 LDS 树的 {{ vs(H.rounds.reduce, 'DPP', 'LDS 树') }} 倍。快慢顺序和上面数的条数对得上：要等 LDS 的越多，越慢。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：合 64 次，派 1 个 wave 最快，{{ T.rounds.reduce['1 个 wave'] }} ms；2、4、8 个 wave 是 {{ T.rounds.reduce['2 个 wave'] }}、{{ T.rounds.reduce['4 个 wave'] }}、{{ T.rounds.reduce['8 个 wave'] }} ms。program 数不变，一个 program 多派几个 wave，64 次合并每个 wave 都要做一遍，wave 之间还要经过 LDS、等 barrier。

</RouteBlock>

每一行都画在上面的「条数和实测并排」里；你卡上的表也可以贴进去。

## 探索三：前缀和

前缀和：第 $i$ 个位置是前 $i + 1$ 个数的和，`torch.cumsum` 算的就是它。一个 wave 里扫 32 个数，常用 Hillis–Steele 的办法：按跨度 $d = 1$、2、4、8、16 走 5 步，每步每个 lane 加上往前第 $d$ 个 lane 手里的数，往前没有的不加；5 步以后，lane $i$ 手里就是前 $i + 1$ 个数的和。

<Predict :stage="S" id="tr6-p-scan" question="一个 wave 扫 32 个数，lane 之间换 5 次数。每个 lane 先拿 4 个挨着的数，一个 wave 扫 128 个数，lane 之间要换几次？" :options="pScan">

分步演示里把「每个 lane 几个数」换成 4 个看。

</Predict>

<ScanSteps />

每个 lane 多拿几个数，lane 之间扫的步数不变，平均到每个数的换数指令就少了：这是挑战的第一个方向。

<RouteBlock route="hip">

**怎么写**：`scan_shfl` 用 `__shfl_up` 取往前第 $d$ 个。`scan_dpp` 前 4 步用 DPP 的 `row_shr:1、2、4、8`，两行各扫各的，一行开头取不到时 `old` 填 0，相当于加 0；第 5 步第二行的 16 个 lane 加上第一行的和，也就是 lane 15 手里的数，用 `v_readlane_b32` 读进 SGPR。一行 {{ SCAN_ROW.hip }} 个数，一组（一个 wave）扫一行。

**编成哪条**：参考机器上编的样例里，`__shfl_up` 编出 {{ HIP_SAMPLES.scan_shfl.counts.crossbar }} 条 `ds_bpermute_b32`，等了 {{ HIP_SAMPLES.scan_shfl.counts.wait }} 次；DPP 编出 {{ HIP_SAMPLES.scan_dpp.counts.dpp }} 条 `v_add_f32_dpp`（`row_shr:1、2、4、8`）和 {{ HIP_SAMPLES.scan_dpp.counts.readlane }} 条 `v_readlane_b32`，不碰 LDS。两个 kernel 分别有 {{ HIP_SAMPLES.scan_shfl.instructions }} 条和 {{ HIP_SAMPLES.scan_dpp.instructions }} 条指令。

<RoundsBench route="hip" kind="scan" />

</RouteBlock>
<RouteBlock route="triton">

**怎么写**：`tl.associative_scan(v, 0, add)`，和 `tl.cumsum(v, 0)` 一样（<a :href="TL_SCAN">tl.associative_scan</a>）。一行 {{ SCAN_ROW.triton }} 个数：派 1 个 wave 时每个 lane 拿 4 个挨着的数，就是分步演示里的「4 个」；派 4 个 wave 时每个 lane 一个数，4 个 wave 各扫各的，再经过 LDS 加上前面几个 wave 的和。

**编成哪条**：参考机器上编的样例里，扫描往前取用的是 `ds_bpermute_b32`，不是归约那样的 DPP：Triton 的 <a :href="TRITON_SCAN">ScanOpToLLVM.cpp</a> 每一步调 `shuffleUp`，AMD 后端把它编成 `ds_bpermute`。1 个 wave 时 {{ TRITON_SAMPLES.scan_1.counts.crossbar }} 条，没有读写 LDS；4 个 wave 时 {{ TRITON_SAMPLES.scan_4.counts.crossbar }} 条，多了 {{ TRITON_SAMPLES.scan_4.counts.lds }} 条读写 LDS 和 {{ TRITON_SAMPLES.scan_4.counts.barrier }} 条 barrier。

<RoundsBench route="triton" kind="scan" />

</RouteBlock>

一行只有 {{ SCAN_ROW.hip }} 或 {{ SCAN_ROW.triton }} 个数时，读写显存各一次，扫的那几步只占一部分。

<RouteBlock route="hip">

**这一关的参考记录**：一行 {{ SCAN_ROW.hip }} 个数、32768 行，`torch.cumsum` 要 {{ H.rounds.scan['torch.cumsum'] }} ms，`__shfl_up` {{ H.rounds.scan.__shfl_up }} ms，DPP {{ H.rounds.scan.DPP }} ms。DPP 的速度是 `__shfl_up` 的 {{ vs(H.rounds.scan, 'DPP', '__shfl_up') }} 倍；两种手写的都比 `torch.cumsum` 快得多。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：一行 {{ SCAN_ROW.triton }} 个数、8192 行，`torch.cumsum` 要 {{ T.rounds.scan['torch.cumsum'] }} ms，派 1 个 wave {{ T.rounds.scan['1 个 wave'] }} ms，4 个 wave {{ T.rounds.scan['4 个 wave'] }} ms：1 个 wave 最快，不用经过 LDS、等 barrier。

</RouteBlock>

## 原理：跨 lane 操作、DPP 和前缀和

三个词各管一处：跨 lane 操作是 wave 里换数的几种指令的总称，DPP 是其中最省的一种、也管得最窄，前缀和是这一关拿它们做的事。

<ConceptCard term="cross-lane" code="ds_bpermute_b32">

四种指令能取的范围和代价不一样（ISA 7.9 节）：`ds_bpermute_b32` 能取任意 lane，要等 LDS 的硬件送回来；DPP 在一行 16 个 lane 里取，取数和运算是一条指令；`v_permlanex16_b32` 到另一行取；`v_readlane_b32` 把一个 lane 读进 SGPR。它们都只在同一个 wave 里：别的 wave 的数，还是要经过 LDS、等同步屏障。

</ConceptCard>

<ConceptCard term="dpp" code="row_shr:1">

DPP 写在向量指令的第一个源操作数上：取数方式由 `dpp_ctrl` 选（`row_shr`、`row_xmask`、`quad_perm` 等），`row_mask`、`bank_mask` 选哪些 lane 写结果（ISA 7.9.1 节）。取不到的 lane 看 `bound_ctrl`：0 是这个 lane 不写，1 是当 0 用。GPUOpen 那篇讲跨 lane 操作的文章写明，DPP 是照扫描的需要设计的。

</ConceptCard>

<ConceptCard term="scan" code="torch.cumsum">

Hillis–Steele 扫 $n$ 个数要 $\log_2 n$ 步，跨度为 $d$ 那一步有 $n - d$ 个 lane 做加法：{{ LANES }} 个数一共 {{ SCAN_ADDS }} 次，比一个接一个往后加的 {{ LANES - 1 }} 次多；换来的是 {{ LANES }} 个 lane 一起动，5 步扫完。换成求最大值，只要合并的运算满足结合律，同样能扫：`tl.associative_scan` 名字里的 associative 就是这个意思。

</ConceptCard>

<DeepDive title="DPP 取不到时：bound_ctrl 和 FI">

- ISA 7.9.1 节表 39：`FI = 0` 时，要取的 lane 越出了这一行，或者被执行掩码关掉了，`bound_ctrl = 0` 就不写，是 1 就当 0 用；`FI = 1` 时，被关掉的 lane 照样取。Notebook 用的内建函数只有 `bound_ctrl`，没有 `FI` 这一项。
- `__builtin_amdgcn_update_dpp(old, src, …, bound_ctrl)`：不写的 lane 留着 `old`。Notebook 的 exchange 填 -1，看得出谁没拿到；归约和扫描填 0，取不到就加 0。0 是加法的[单位元](/handbook/#identity-element)：换一种合并的运算，填的就是那种运算的单位元。
- Triton 的 `warpReduce` 让 `bound_ctrl = 1`（取不到当 0），old 和 src 是同一个数，再按 `add` 合。

</DeepDive>

<DeepDive title="__shfl 为什么要等">

- ISA 12.5.2 节：`ds_permute_b32`、`ds_bpermute_b32` 用 LDS 的硬件在 lane 之间换数，不用 LDS 的存储；下标按字节算（lane 号乘 4），wave32 只用第 2 到 6 位，超出的绕回来。
- 它们走 LDS 那条路，发出去以后要 `s_wait_dscnt` 等回来（GPUOpen 那篇文章也这么写）。比自己写 LDS、barrier、读 LDS 省：一条指令，不占 LDS，也没有 bank 冲突。
- 编译器会把几条 `ds_bpermute` 先发出去再一起等，等的时间能藏起来一部分：探索一 HIP 版的样例就是这样。

</DeepDive>

<DeepDive title="换成 wave64 会怎样">

- RDNA4 的 kernel 可以按 wave32 编，也可以按 wave64 编（ISA 2.1 节）。wave64 时一行还是 16 个 lane，一个 wave 变成 4 行：DPP 照样只在一行里取，`v_permlanex16_b32` 在第 0、1 行之间和第 2、3 行之间换（16.12 节的伪代码），`v_permlane64_b32` 交换前后两半，wave32 下它什么也不做（7.9 节）。
- `ds_bpermute_b32` 在 wave64 下 64 个 lane 都能取到（ISA 12.5.2 节）。HIP 的 `__shfl` 系列 width 默认是 `warpSize`，跟着变成 64。
- 这一关 Notebook 的 kernel 都按 32 个 lane 写死了（`blockDim.x` 是 32，`__shfl(s, 31)` 取的是最后一个 lane），换到 wave64 的卡上要跟着改。

</DeepDive>

<DeepDive title="分步演示和编译样例从哪来">

- 分步演示里的数是 -8 到 8 的整数，按下标算出来，每次一样（举例用的输入，不是测的）；每一步谁取谁、要哪些指令，都是照 Notebook 的源码、ISA 和 Triton 3.8.0 的源码来的。
- 编译样例：Notebook 里的源码在参考机器上编成 {{ ARCH }} 的汇编，用 `hg.exchanges` 的同一份代码数出来（`scripts/course/wave-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，按实际启动时的特化编，和这一关参考记录里 `hg.exchanges` 用的是同一个编译器。
- 编译这一步不需要 GPU，数的是汇编里写了几条，不是测的。换个 ROCm、Triton 版本，指令和展开的份数可能不一样；在你的卡上，以 Notebook 里 `hg.exchanges` 打印的为准。
- 热身里的两个耗时出自 {{ REDUCE.code }} 关的参考记录；探索二、三和挑战的耗时出自这一关的参考记录。

</DeepDive>

## 挑战：很长一行的前缀和

挑战在实验室 Notebook 里做：`out` 的每一行是 `x` 那一行的前缀和，同 `torch.cumsum(x, dim=1)`。读一遍、写一遍，搬的数据和拷贝一样多；难在后面的数要等前面的和。

<StarGoals :stage="S" :stars="STARS" :heads="['扫对了', '大矩阵够快', '小矩阵也够快']" unordered note="">
<template #star1>

- **怎么查**：七种形状都校验，`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **看哪里**：大矩阵那张 `hg.compare` 表，mine 的「相对 copy」不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：小矩阵那张表，mine 的「相对 copy」不小于 0.7 就拿到。

</template>
</StarGoals>

大矩阵 {{ BIG[0] }} × {{ BIG[1] }}，读写一共 {{ BIG_MIB }} MiB，放不进缓存。小矩阵 {{ SMALL[0] }} × {{ SMALL[1] }}，读写一共 {{ SMALL_MIB }} MiB，比 {{ BOOK.name }} 的 Infinity Cache（{{ INFINITY_CACHE_MB }} MB）小：反复计时时，数据可能一直留在缓存里，扫的那几步就藏不住了。

<RouteBlock route="hip">

**一段一段地扫**：`naive` 是探索三的扫描接成一整行：一组一个 wave，一段 32 个数地往后走；每段扫完加上前面几段的和 `carry`，再用 `__shfl(s, 31)` 把这一段的和加进 `carry`。参考机器上编的样例里，它有 {{ HIP_SAMPLES.naive.counts.crossbar }} 条 `ds_bpermute_b32`，每条都要等：读回来、扫 5 步、写出去，才轮到下一段。

**改 mine**：三个方向，可以只做一个，也可以都做。每个 lane 一次拿几个挨着的数（例如 4 个），先在寄存器里扫，lane 之间只扫每个 lane 的和；lane 之间那 5 步换成 DPP，`carry` 用 `v_readlane_b32` 读 lane 31 的；一组派几个 wave，每个 wave 的和放进 LDS，`__syncthreads()` 以后加上前面几个 wave 的和。改了一组几个线程，就把 `mine_block` 改成一样的数。

**拿证据**：两张 `hg.compare` 表的「相对 copy」那一列：大矩阵的 mine 不小于 0.8 是 ★2，小矩阵的不小于 0.7 是 ★3。不够时，用 `hg.exchanges(mine)` 看 lane 之间还剩几条 `ds_bpermute_b32`、有没有多余的 barrier，用 {{ MEM.code }} 的 `hg.widths(mine)` 看一条读几个字节。

</RouteBlock>
<RouteBlock route="triton">

**一段一段地扫**：`naive` 是 `rows_kernel` 配 `BLOCK = 32`、`num_warps = 1`：一个 program 扫一行，一段 32 个数，这一段的和用 `tl.sum` 再合一遍。参考机器上编的样例里，扫描是 {{ TRITON_SAMPLES.naive.counts.crossbar }} 条 `ds_bpermute_b32`；`tl.sum` 那一行是 {{ TRITON_SAMPLES.naive.counts.dpp }} 条 `v_add_f32_dpp`、permlanex16 和 readlane，同探索二的「DPP · row_shr」。

**改 mine**：改 `mine` 的 `BLOCK` 和 `num_warps`。`BLOCK` 越大，每个 lane 拿的数越多，就是探索三的「4 个」；`num_warps` 多了，一段分给几个 wave，wave 之间经过 LDS。`BLOCK` 要是 2 的幂。

**拿证据**：同 HIP 版，大矩阵的 mine 不小于 0.8 是 ★2，小矩阵的不小于 0.7 是 ★3。多换几组 `BLOCK` 和 `num_warps`，用 `hg.exchanges(mine(small_x, small_out))` 看 lane 之间的换数指令和 LDS。

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：参考解三个方向都做了：每个 lane 一次拿 4 个数，lane 之间用 DPP，一组 8 个 wave（`mine_block = 256`）。大矩阵是 copy 的 {{ vs(H.big, 'mine') }}，小矩阵是 {{ vs(H.small, 'mine') }}，三颗星；同一张表里 naive 是 {{ vs(H.big, 'naive') }}、{{ vs(H.small, 'naive') }}，`torch.cumsum` 是 {{ vs(H.big, 'cumsum') }}、{{ vs(H.small, 'cumsum') }}。参考运行末尾把三个方向拆开比（同一个 `mine`，`hg.variant` 换 `K`，`block` 换一组几个线程；表里是 $\text{copy 的耗时} / \text{这一行的耗时}$）：

| 写法 | 一组几个 wave | 大矩阵 | 小矩阵 |
| --- | --- | --- | --- |
| naive | 1 | {{ vs(H.ways.big, 'naive') }} | {{ vs(H.ways.small, 'naive') }} |
| DPP | 1 | {{ vs(H.ways.big, 'DPP') }} | {{ vs(H.ways.small, 'DPP') }} |
| DPP · 4 个数 | 1 | {{ vs(H.ways.big, 'DPP · 4 个数') }} | {{ vs(H.ways.small, 'DPP · 4 个数') }} |
| DPP · 8 个 wave | 8 | {{ vs(H.ways.big, 'DPP · 8 个 wave') }} | {{ vs(H.ways.small, 'DPP · 8 个 wave') }} |
| DPP · 4 个数 · 8 个 wave | 8 | {{ vs(H.ways.big, 'DPP · 4 个数 · 8 个 wave') }} | {{ vs(H.ways.small, 'DPP · 4 个数 · 8 个 wave') }} |

一组一个 wave 的几行，大矩阵都不到八成（参考解拆出来的这两行，经过 LDS 传各 wave 的和，那几步照样要做）。派 8 个 wave，大矩阵就过了八成；小矩阵要每个 lane 再多拿几个数。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：参考解 `BLOCK = 1024`、`num_warps = 8`，也是每个 lane 4 个数、一个 program 8 个 wave。大矩阵是 copy 的 {{ vs(T.big, 'mine') }}，小矩阵是 {{ vs(T.small, 'mine') }}，三颗星；同一张表里 naive 是 {{ vs(T.big, 'naive') }}、{{ vs(T.small, 'naive') }}，`torch.cumsum` 是 {{ vs(T.big, 'cumsum') }}、{{ vs(T.small, 'cumsum') }}。参考运行末尾几组比一比（$\text{copy 的耗时} / \text{这一行的耗时}$）：

| `BLOCK` | `num_warps` | 每个 lane 几个数 | 大矩阵 | 小矩阵 |
| --- | --- | --- | --- | --- |
| 32 | 1 | 1 | {{ vs(T.ways.big, 'BLOCK=32，1 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=32，1 个 wave') }} |
| 128 | 1 | 4 | {{ vs(T.ways.big, 'BLOCK=128，1 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=128，1 个 wave') }} |
| 256 | 8 | 1 | {{ vs(T.ways.big, 'BLOCK=256，8 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=256，8 个 wave') }} |
| 1024 | 4 | 8 | {{ vs(T.ways.big, 'BLOCK=1024，4 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=1024，4 个 wave') }} |
| 1024 | 8 | 4 | {{ vs(T.ways.big, 'BLOCK=1024，8 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=1024，8 个 wave') }} |
| 4096 | 8 | 16 | {{ vs(T.ways.big, 'BLOCK=4096，8 个 wave') }} | {{ vs(T.ways.small, 'BLOCK=4096，8 个 wave') }} |

一个 wave 的两行，大矩阵都不到八成；派 8 个 wave、每个 lane 一个数，大矩阵够了，小矩阵不够；每个 lane 再多拿几个数，两张表才都过。

</RouteBlock>

<LabCard />

## 你现在能……

- 说出 wave 里换数的四种指令各能取哪些 lane、要不要等 LDS，认出 `__shfl`、`tl.gather`、`tl.reduce`、`tl.associative_scan` 编成了哪一种
- 用 `hg.exchanges` 数出一次归约经过 LDS 和在 wave 内各要几条指令，再拿实测对照
- 写出 wave 内的前缀和，并把它接成一整行：每个 lane 多拿几个数，lane 之间换成 DPP，wave 之间经过 LDS

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关换数都在一个 wave 里。下一关的矩阵乘法要一整组 wave 合用同一块数据：分块放进 LDS，读一次，算很多遍。

- 回到基础：[{{ NOVICE_REDUCE.code }}「{{ NOVICE_REDUCE.title }}」](/novice/reduction/)讲半距树和同步；[{{ REDUCE.code }}「{{ REDUCE.title }}」](/forge/reduction-practice/)讲 wave 内归约和两阶段归约；{{ READ_ISA.code }} 关讲怎么读汇编。
- 深入一层：<a :href="ISA">RDNA4 指令集手册</a> 7.9 节（跨 lane 和 DPP）、12.5.2 节（LDS lane-permute）、16.12 节（`v_permlanex16_b32`、`v_readlane_b32` 的伪代码）；GPUOpen 的 <a :href="GPUOPEN_XLANE">AMD GCN Assembly: Cross-Lane Operations</a>；Triton 3.8.0 的 <a :href="TRITON_TARGET">TargetInfo.cpp</a>（`warpReduce`）和 <a :href="TRITON_SCAN">ScanOpToLLVM.cpp</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-wave-cooperation/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索二、三 hg.rounds 的耗时（「条数和实测并排」默认画的就是它），挑战里 naive、mine、copy、torch.cumsum 和三个方向拆开的耗时。编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的。分步演示里的数是举例用的输入，每一步谁取谁都是照 ISA 和 Notebook 的源码来的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-wave-cooperation/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：探索二、三 hg.rounds 的耗时，挑战里 naive、mine、copy、torch.cumsum 和几组 <code>BLOCK</code>、<code>num_warps</code> 的耗时；编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-reduction-practice/hip-rx-9070-xt-2026-12-23">热身里的两个耗时：{{ REDUCE.code }} 关在 {{ REF.name }}上的参考记录，HIP 版练习 3 的 fixed、fixed_lds 两行。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-5 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr6-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr6-hello__art {
  flex: none;
}

.tr6-hello__line {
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
.hg-shell.is-plain .tr6-hello__art {
  display: none;
}

.hg-shell.is-plain .tr6-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

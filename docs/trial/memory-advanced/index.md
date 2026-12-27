---
layout: stage
stage: trial-memory-advanced
newTerms: [vector-load, bank-conflict, swizzle]
evidence: mixed
description: 一条读指令给每个 lane 读几个字节，写在指令名里；16 字节一条要地址对齐，HIP 用 float4 自己保证，Triton 由编译器按实参挑。LDS 按 bank 组织，同一步几个 lane 挤进同一个 bank 就要排好几轮；padding 和 swizzle 两种排法去掉冲突。挑战是经过 LDS 的矩阵转置。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES } from '@course/hardware.ts'
import LoadWidth from './scenes/LoadWidth.vue'
import BankMap from './scenes/BankMap.vue'
import TileLayout from './scenes/TileLayout.vue'
import BankBench from './scenes/BankBench.vue'
import {
  ARCH, BANK_MODELS, BOOK, HERE, HIP_WIDTHS, INFINITY_CACHE_MB, LANES, LAYOUTS, SAMPLE_DATE, STAGE_ID, STORE, TILE, TOOLS,
  TRITON_WIDTHS, WGP_BANKS, WIDE_RUN, ldsBytesOf, speedText, widthCell,
} from './memory.ts'

const S = STAGE_ID
const GOAL = '读懂一条指令读几个字节、一次 LDS 访问排几轮；写一个经过 LDS 的矩阵转置，大小两个矩阵都接近拷贝的速度。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const OCC = stageById('trial-occupancy')
const READ_ISA = stageById('trial-read-isa')
const YOUR_GPU = stageById('forge-your-gpu')
const ROUTE = stageById('forge-route-advanced')
const COALESCING = stageById('novice-coalescing')
const LDS_SYNC = stageById('novice-lds-sync')

// 一手资料：RDNA4 指令集手册、AMD GPUOpen、ROCm 的文档和源码、Triton 和 PyTorch 的源码。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const RDNA_GUIDE = 'https://gpuopen.com/learn/rdna-performance-guide/'
const SOC_GFX1201 = 'https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-compute/src/rocprof_compute_soc/soc_gfx1201.py'
const CK_DOC = 'https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/lds_bank_conflicts.html'
const TRANSPOSE_DOC = 'https://rocm-handbook.amd.com/projects/amd-rocm-programming-guide/en/latest/tutorial/hip-performance-optimization/tiling-matrix-transpose.html'
const HIP_VECTOR_DOC = 'https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#vector-types'
const TRITON_SPEC = 'https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/backends/compiler.py#L83-L92'
const ATEN_VEC = 'https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/MemoryAccess.cuh'
const NV_TRANSPOSE = 'https://developer.download.nvidia.com/assets/cuda/files/MatrixTranspose.pdf'

// 实测：2-6 关的参考记录（实验档案馆），Triton 版练习 1 里 program 数 64 的两行。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROUTE_HREF = withBase(archiveHref(WIDE_RUN.entry))
const { narrow: NARROW, wide: WIDE } = WIDE_RUN
const WIDE_GAP = ((1 - WIDE.gbps / NARROW.gbps) * 100).toFixed(1)

// 汇编样例（samples.json，参考机器上编的）：正文里的指令、条数和 LDS 字节都从这里读。
const COLUMNS_LDS = widthCell(HIP_WIDTHS.columns, 'LDS', '读')
const STORE_KEY = STORE.text.filter((t) => /^(ds_store|s_barrier|ds_load|v_xor|buffer_store)/.test(t)).join('\n')
const [PLAIN, PADDED, SWIZZLED] = LAYOUTS
const PADDED_EXTRA = Math.round((ldsBytesOf(PADDED) / ldsBytesOf(PLAIN) - 1) * 100)

// 实测：这一关的参考记录（memory.ts 的 HERE，实验档案馆里这一关的两条条目）。正文写的倍数都是 copy（或基线）的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'copy') => speedText(table[base], table[name])
const P = (name) => H.pitches[name]
const L = (name) => H.layouts[name]

const pColumn = [
  { label: '1 轮：32 个 lane 读 32 个不同的数', why: '数不同，可都在同一个 bank 里：第 $r$ 行第 0 列是第 $32r$ 个字，$32r \\bmod 32 = 0$。一个 bank 一轮只送一个字。' },
  { label: '2 轮', why: '32 个字全在第 0 个 bank，只能一个一个送：32 轮。' },
  { label: '32 轮', correct: true, why: `第 $r$ 行第 $c$ 列是第 $32r + c$ 个字，在第 $c$ 个 bank：同一列的 32 个数挤在同一个 bank，排 32 轮。按 ${WGP_BANKS} 个 bank 算是 16 轮；哪种对得上你的卡，探索二用实测分辨。` },
  { label: '我不确定', why: '不确定也没关系，探索二的图默认就是这一列。' },
]

const pWide = [
  { label: 'A 快：wave 是 4 倍', why: `2-6 参考记录里（Triton 版，program 数 64），A 是 ${NARROW.gbps} GB/s，B 是 ${WIDE.gbps} GB/s，只差 ${WIDE_GAP}%。` },
  { label: 'B 快：一条读 16 字节', why: `B 每个 lane 读得多，可 wave 只有四分之一：A 是 ${NARROW.gbps} GB/s，B 是 ${WIDE.gbps} GB/s。` },
  { label: '差不多', correct: true, why: `A 是 ${NARROW.gbps} GB/s，B 是 ${WIDE.gbps} GB/s（2-6 参考记录，Triton 版）。一条 SIMD 同时在路上的读一样多：A 平均 ${NARROW.waves} 个 wave × 32 × 8 字节，B 平均半个 wave × 32 × 32 字节，都是 512 字节（${OCC.code} 探索三）。四分之一的 wave，跑出了差不多的带宽。` },
  { label: '我不确定', why: '不确定也没关系，下面先看一条读指令到底读几个字节。' },
]

const pXor = [
  { label: '全在第 0 个 bank：读的都是第 0 列', why: '第 $r$ 行第 0 列放到了第 $0 \\oplus r = r$ 列，在第 $r$ 个 bank。' },
  { label: '第 0 到 31 个 bank 各一个：一轮', correct: true, why: '第 $r$ 行第 0 列放到第 $r$ 列，32 行正好铺满 32 个 bank。换成别的列也一样：$c$ 不变时，$c \\oplus r$ 对 32 个不同的 $r$ 给出 32 个不同的列。' },
  { label: '第 0 和第 32 个 bank：16 轮', why: `那是不留空时按 ${WGP_BANKS} 个 bank 算的。换成 swizzle 以后，按 32 个、${WGP_BANKS} 个 bank 算都是一轮。` },
  { label: '我不确定', why: '不确定也没关系，下面的图把三种排法都画出来了。' },
]

const checkpoint = [
  {
    q: '一个 wave 的 32 个 lane 同一步各读一个 double（8 字节），读的是挨着的 32 个 double。按 32 个 bank、每个 bank 4 字节算，要几轮？',
    options: [
      { label: '1 轮：32 个 lane 读 32 个不同的数', why: '一个 double 占两个字，32 个 double 是 64 个字；32 个 bank 一轮最多送 32 个字。' },
      { label: '2 轮，理想也是 2 轮：没有冲突', correct: true, why: '64 个字依次落在 32 个 bank 上，每个 bank 2 个：排 2 轮，理想是 $64 / 32 = 2$ 轮。轮数比 1 多，可一轮也没浪费；比理想多出来的那几轮才是冲突。' },
      { label: '16 轮：lane 0 和 lane 16 撞在同一组 bank 上', why: 'lane 0 和 lane 16 确实落在同样的两个 bank 上，可每个 bank 一共也只要送 2 个字：2 轮。' },
    ],
  },
  {
    q: '一个张量从 torch.empty(n + 2)[2:] 切出来，地址除以 16 余 8。HIP 版把它当 float4* 读；Triton 版每个 lane 拿 4 个挨着的数。各会怎样？',
    options: [
      { label: '两个都自动退回 4 字节一条', why: 'Triton 会退回；HIP 不会：float4 按 16 字节对齐，编译器照对齐来编，把不对齐的地址当 float4 读是未定义行为。' },
      { label: 'HIP 版是未定义行为，要先查地址；Triton 版拆成 4 字节一条', correct: true, why: 'HIP 里对齐是你对编译器的保证；Triton 启动时自己查地址是不是 16 的倍数，查不过就照不对齐来编，一个 lane 的 4 个数用 4 条读指令。' },
      { label: '两个都照样 16 字节一条，只是慢一点', why: 'Triton 查过地址，不会这样编；HIP 版编出的是 16 字节一条，可行为没有保证，算对算错都说不准。' },
    ],
  },
  {
    q: '一块 64 × 64 的 float tile 不留空，一行 64 个字。32 个 lane 按列读（lane $r$ 读第 $r$ 行）。按 32 个 bank 算排几轮？每行多留一个字（一行 65 个字）以后呢？',
    options: [
      { label: '32 轮；多留一个以后 1 轮', correct: true, why: '同一列相邻两行隔 64 个字，$64 \\bmod 32 = 0$，32 个数全在一个 bank：32 轮。一行 65 个字时，第 $r$ 行从第 $65r$ 个字起，$65r \\bmod 32 = r \\bmod 32$：32 行落在 32 个不同的 bank，一轮。' },
      { label: '16 轮；多留一个以后 1 轮', why: '16 轮是隔 32 个字、按 64 个 bank 算的结果。这里隔 64 个字，按 32 个 bank 算是 32 轮（按 64 个也是 32 轮）。' },
      { label: '32 轮；多留一个以后还是 32 轮：tile 太宽了', why: '要紧的不是一行多宽，是同一列相邻两个数隔几个字：隔 65 个字时，每往下一行就错开一个 bank。' },
    ],
  },
]
</script>

# 3-5 访存进阶

<div class="tr5-hello">
  <Mascot class="tr5-hello__art" :size="64" />
  <p class="tr5-hello__line">{{ OCC.code }} 算清了寄存器。这一关看数据怎么搬：一次搬几个，货架上怎么放。</p>
</div>

读显存时，一条指令给每个 lane 读几个字节，写在指令名里：一次读得多，同样多的数用的指令少，在路上的读也多。这叫[向量化加载](/handbook/#vector-load)，前提是地址对齐。

读 [LDS](/handbook/#lds) 时，一个 wave 的 32 个 lane 落在哪些 bank 上，决定这条指令要排几轮，挤在一起就是 [bank 冲突](/handbook/#bank-conflict)。这一关把两件事各量一遍，最后写一个经过 LDS 的矩阵转置，把它们用上。

道理两条路线一样，写法不一样：HIP 自己用 `float4` 读写，自己排 tile 在 LDS 里的位置；Triton 只改块的形状和 `num_warps`，读几个字节、要不要经过 LDS、怎么排，都由编译器定。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七种形状都转置对；★2、★3 和同一张卡上用 `copy_` 拷贝同样多的数据比速度，一个放不进缓存的大矩阵，一个放得进的小矩阵。

</Mission>

## 热身：一列一列地读

经过 LDS 转置时，一块 tile 先按行放进 LDS，再按列读出来。按列读的那一步，就是这一关的主角。

<Predict :stage="S" id="tr5-p-column" question="一块 32 × 32 的 float tile 按行放在 LDS 里，一行 32 个数挨着。一个 wave 的 32 个 lane 同一步读同一列：lane $r$ 读第 $r$ 行。按 32 个 bank、每个 bank 4 字节算，要排几轮？" :options="pColumn">

探索二从这一列讲起：bank 怎么排，换一种读法会怎样。

</Predict>

## 探索一：一次读几个数

读显存的指令名里写着宽度：`global_load_b32` 给每个 lane 读 4 字节，`global_load_b128` 读 16 字节（ISA 第 11 章；Triton 编出的多是 `buffer_load_*`，ISA 第 9 章）。16 字节一条，一个 wave 一条指令就读 ${{ LANES }} \times 16 = 512$ 字节。

{{ READ_ISA.code }}、{{ OCC.code }} 两关数过「在路上的读」：派的 wave 少时，每个 lane 一次读得多，等数据的时间才藏得住。

<Predict :stage="S" id="tr5-p-wide" question="两种 vector add，都派 64 组。A 每组 4 个 wave，每个 lane 一圈读 `a`、`b` 各 1 个 float，4 字节一条；B 每组 1 个 wave，每个 lane 一圈读 `a`、`b` 各 4 个，16 字节一条。B 的 wave 只有 A 的四分之一，谁快？" :options="pWide">

数据是 2-6 关的<a :href="ROUTE_HREF">参考记录</a>（{{ REF.name }}，FP32，$n = 2^{26}$）。下面看一条读指令到底读几个字节。

</Predict>

<RouteBlock route="hip">

**怎么一次读 16 字节**：HIP 的向量类型 `float4` 把 4 个 float 打包成一个 16 字节的值（<a :href="HIP_VECTOR_DOC">HIP 文档的 Vector types 一节</a>）。`add4` 把 `a`、`b`、`out` 当 `float4*` 读写，一圈每个线程算 4 个数，循环里是一条 `global_load_b128`；凑不满 4 个的尾巴一个一个算。

<LoadWidth route="hip" />

**地址要对齐**：`float4` 按 16 字节对齐（`alignof(float4)` 是 16），把地址不是 16 的倍数的指针当 `float4*` 读写，是 C++ 的未定义行为，编译器照对齐来编。所以 Notebook 里的 `add` 先查三个地址：都是 16 的倍数才用 `add4`，否则退回 `add_loop`。PyTorch 自己的向量化 kernel 也是启动前先查对齐（ATen 的 <a :href="ATEN_VEC"><code>can_vectorize_up_to</code></a>）。

</RouteBlock>
<RouteBlock route="triton">

**怎么一次读 16 字节**：一个 program 的 `BLOCK` 个数分给 `num_warps` 个 wave，每个 lane 拿 $\mathrm{BLOCK} / (32 \times \mathrm{num\_warps})$ 个挨着的数。`BLOCK = 128` 时，`num_warps = 1` 每个 lane 4 个，对齐时编译器用一条 `buffer_load_b128` 读进来；`num_warps = 4` 每个 lane 1 个，4 字节一条。先猜里的 A、B 就是这两种。

<LoadWidth route="triton" />

**地址要对齐**：Triton 启动 kernel 时先看实参：张量的地址是 16 的倍数、整数实参是 16 的倍数，就把这一点记下来再编（<a :href="TRITON_SPEC">triton/backends/compiler.py</a> 的 `get_tensor_specialization`、`get_int_specialization`）。记下了，编译器才敢一次读 16 字节。地址错开 4 字节，或者 $n$ 不是 16 的倍数，同一份源码编出来都是 4 字节一条，条数是 4 倍；每个 lane 一圈还是读 16 字节，在路上的读一样多。

</RouteBlock>

在路上的读一样多时，差的只是读写指令的条数；慢了多少，就是多发这些指令的代价。Notebook 这一段分两种情况计时：每条 SIMD 只派一个 wave，和派满。

<RouteBlock route="hip">

**这一关的参考记录**：每条 SIMD 只派一个 wave 时，`add_loop` 要 {{ H.reads.add_loop }} ms，`add4` 是 {{ H.reads.add4 }} ms，速度是 `add_loop` 的 {{ vs(H.reads, 'add4', 'add_loop') }} 倍；地址错开 4 字节的 `add` 退回 `add_loop`，{{ H.reads['add（错开 4 字节）'] }} ms。派满以后两个差不多：{{ H.reads['add_loop（派满）'] }} ms 和 {{ H.reads['add4（派满）'] }} ms。wave 少时，一条读几个字节最要紧；wave 多了，一个 wave 等数据时别的 wave 接着读。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：每条 SIMD 只派一个 wave 时，对齐的那一行 {{ T.reads['对齐'] }} ms；地址错开 4 字节的 {{ T.reads['地址错开 4 字节'] }} ms，速度是对齐的 {{ vs(T.reads, '地址错开 4 字节', '对齐') }} 倍；长度不是 16 的倍数的 {{ T.reads['长度不是 16 的倍数'] }} ms。派满以后，对齐和错开是 {{ T.reads['对齐（派满）'] }} ms、{{ T.reads['地址错开（派满）'] }} ms。多发的那几条读写指令，在这里慢不到一成。

</RouteBlock>

## 探索二：bank 冲突

LDS 按 bank 组织：RDNA4 一个 WGP 的 LDS 有 {{ WGP_BANKS }} 个 bank，每个 bank 512 个 4 字节的格子（ISA 1.2.2.1 节）。第 $w$ 个字放在第 $w \bmod {{ WGP_BANKS }}$ 个 bank；{{ WGP_BANKS }} 个 bank 分成两组，每组 32 个，归一对 SIMD32，也就是一个 CU（ISA 12.1 节）。

一条 LDS 指令里，几个 lane 要同一个 bank 的不同字，硬件把它们排成先后几轮（ISA 第 12 章开头、12.5 节）。轮数看挤得最多的那个 bank：32 个 lane 落在 32 个不同的 bank，一轮送完；全挤在一个 bank，排 32 轮。

一个 wave 的一条指令一次能用几个 bank，手册没写。AMD 的 <a :href="RDNA_GUIDE">RDNA 性能指南</a>按 32 个讲；AMD 的性能分析工具 rocprof-compute 给 gfx1201 写的也是每个 CU 32 个（<a :href="SOC_GFX1201">soc_gfx1201.py</a> 里的 `lds_banks_per_cu`）。这一关两种都算，用实测分辨。

下面的图里，lane $i$ 要第 $i \times \text{步长}$ 个字（[访问步长](/handbook/#stride)，这里按 4 字节的字数）。同一个字几个 lane 一起要只算一次：这是模型的假设，手册没写（同 Notebook 的 `hg.banks` 和新手村的模拟器）。

<BankMap />

隔 32 个就是热身那一列：按 32 个 bank 排 32 轮，按 {{ WGP_BANKS }} 个排 16 轮。隔 33 个，相邻两个 lane 正好错开一个 bank，一轮送完。隔 2 个时两个模型不一样：按 32 个 bank，lane 0 和 lane 16 撞在一起，2 轮；按 {{ WGP_BANKS }} 个，一轮。

<RouteBlock route="hip">

**在真卡上量**：Notebook 的 `columns` 把一块 32 行的 [tile](/handbook/#tile) 原样放进 LDS（一行 cols 个数），再让每个 lane 读一行：同一步 32 个 lane 读同一列的 32 行，相邻两个 lane 隔 cols 个字。cols 取 32、33、34、36、40、48、64；每个 lane 读 256 次 LDS，耗时主要看一次读排几轮。为了量得准，每个 lane 每次读的都是没读过的格子，列号的起点跟着组号转，编译器就不会把相邻两次读并成一条 `ds_load_2addr_b32`：参考机器上编的样例里，读 LDS 是 {{ COLUMNS_LDS }}，一组 4 份 tile 共 {{ HIP_WIDTHS.columns.ldsBytes }} 字节。

**看哪几行**：隔 33 个最快，隔 32 个、64 个最慢。隔 34 个那一行最要紧：和隔 33 个一样快，说明一个 wave 一次能用 {{ WGP_BANKS }} 个 bank；慢一截，就是 32 个。实测的倍数比轮数小：除了读 LDS，还有发指令、算地址的时间。

</RouteBlock>
<RouteBlock route="triton">

**在真卡上量**：Triton 不能直接读写 LDS：`tl.load`、`tl.store` 读写的是显存，要不要经过 LDS、怎么排，由编译器定。这一段在 Notebook 里只用模型算，再用 `hg.widths` 看编译器什么时候用 LDS。

**看哪几行**：参考机器上编的样例里，add_loop 一条 LDS 指令也没有。转置（块 32 × 32、`num_warps = 4`）多了 {{ widthCell(TRITON_WIDTHS.tile32, 'LDS', '写') }} 的写和 {{ widthCell(TRITON_WIDTHS.tile32, 'LDS', '读') }} 的读，每组 {{ TRITON_WIDTHS.tile32.ldsBytes }} 字节，正好 32 × 32 个 float。`tl.load` 按 `x` 的行读进来，`tl.store` 要按 `out` 的行写，两边每个线程拿的数不一样，编译器就借 LDS 换一遍（TTGIR 里的 `ttg.convert_layout`）。换过以后，读写显存都是 16 字节一条。

</RouteBlock>

参考机器上（HIP 版的参考记录），隔 33 个最快，{{ P('隔 33 个').ms }} ms；隔 34 个的耗时是它的 {{ P('隔 34 个').slowdown }} 倍，隔 32 个、隔 64 个是 {{ P('隔 32 个').slowdown }} 倍、{{ P('隔 64 个').slowdown }} 倍。按 32 个 bank 的模型，隔 34 个要 2 轮，隔 32 个和隔 64 个都是 32 轮；按 {{ WGP_BANKS }} 个，隔 34 个只要 1 轮，隔 32 个的轮数是隔 64 个的一半。两处都对得上按 32 个 bank 算的模型。

每一行都画在探索三末尾的「模型和实测并排」里；你卡上的表也可以贴进去。

## 探索三：padding 与 swizzle

去掉按列读的冲突有两种办法，改的都是 tile 在 LDS 里怎么放。padding：每行后面空一个字，一行占 33 个字，相邻两行的同一列错开一个 bank，代价是多用一点 LDS；RDNA 性能指南也建议加 padding 减少冲突。[swizzle](/handbook/#swizzle)：一行还是 32 个字，第 $r$ 行第 $c$ 列放到第 $c \oplus r$ 列（异或），不多用 LDS。

AMD 的 Composable Kernel 文档讲了这两种做法，它把 swizzle 叫作 XOR preshuffle（<a :href="CK_DOC">LDS bank conflicts</a>）。

<Predict :stage="S" id="tr5-p-xor" question="swizzle 把第 $r$ 行第 $c$ 列放到第 $c \oplus r$ 列。按列读第 0 列时，32 个 lane 读第 $r$ 行第 0 列（$r$ 从 0 到 31），落在哪些 bank？" :options="pXor">

下面的图可以换排法、换方向、换第几列看。

</Predict>

<TileLayout />

不留空：按行写一轮，按列读 32 轮（按 {{ WGP_BANKS }} 个 bank 是 16 轮）。每行多留一个、swizzle：两个方向都是一轮。代价不一样：每行多留一个用到 {{ ldsBytesOf(PADDED) }} 字节，多 {{ PADDED_EXTRA }}%（声明成 `float tile[32][33]` 是 4224 字节）；swizzle 还是 {{ ldsBytesOf(SWIZZLED) }} 字节，只是算地址多一次异或。

<RouteBlock route="hip">

**在真卡上量**：每行多留一个，就是探索二「隔 33 个」的那块 tile。swizzle 用 `hg.variant(columns, SWIZZLE=1)` 把源码里的 `SWIZZLE` 换成 1 再编一份（{{ OCC.code }} 用过），第 col 列改到 `col ^ r` 去读。`columns` 只读不写、tile 原样放：照 `col ^ r` 去读，地址和「第 $r$ 行第 $c$ 列存到 `c ^ r`，再按第 col 列去读」一模一样，落在同样的 bank 上；每个 lane 还是把自己那一行的 32 个数全读一遍。挑战的转置又写又读，两边要按同一个规则换。

**看哪几行**：每行多留一个和 swizzle 应该差不多快，不留空慢得多。参考机器上（参考记录），按列读时每行多留一个 {{ L('每行多留一个 · 按列读').ms }} ms、swizzle {{ L('swizzle · 按列读').ms }} ms，不留空 {{ L('不留空 · 按列读').ms }} ms，是最快那一行的 {{ L('不留空 · 按列读').slowdown }} 倍。你卡上的 `plan` 表贴进下面。

</RouteBlock>
<RouteBlock route="triton">

**在真卡上量**：块 32 × 32 的转置，从汇编看，编译器在 LDS 里排的是 swizzle。参考机器上编的样例里，`tl.store` 那一行编出 {{ STORE.ops.length }} 条指令：先 `ds_store_b32` 把读进来的数写进 LDS，`s_barrier_signal`、`s_barrier_wait` 等整组写完，再 `ds_load_b32` 按写出去要的拿法读回来，最后 `buffer_store_b128` 写显存。算 LDS 地址的指令里有 `v_xor_b32`（异或），LDS 又正好 {{ TRITON_WIDTHS.tile32.ldsBytes }} 字节，一个字都没多用。

**看哪几行**：下面是那 {{ STORE.ops.length }} 条里的异或、读写 LDS、等整组和写显存几样，按程序顺序：

<pre class="tr5-asm"><code>{{ STORE_KEY }}</code></pre>

这个排布 Triton 不让你改；你能改的是块的形状和 `num_warps`，挑战里试。「排的是 swizzle」是从异或和 LDS 的大小推出来的，没有读 Triton 的源码核对它的排法。

</RouteBlock>

模型说的轮数，和真卡上慢几倍，放在一起看：

<BankBench />

## 原理：向量化加载、bank 冲突和 swizzle

三个词各管一处：向量化加载是显存那一侧一条指令搬多少，bank 冲突是 LDS 一次访问排几轮，swizzle 是不多占 LDS 去掉冲突的一种排法。

<ConceptCard term="vector-load" code="global_load_b128">

指令名里的 b32、b64、b128 是每个 lane 读写的位数（ISA 第 9、11 章：buffer、global）。HIP 用向量类型 `float2`、`float4` 写出来；Triton 由编译器按块的形状和实参的对齐挑。`float4` 按 16 字节对齐；Triton 只在知道地址、长度都是 16 的倍数时才 16 字节一条。

</ConceptCard>

<ConceptCard term="bank-conflict" code="ds_load_b32">

同一条指令里，一个 bank 一轮只送一个字，轮数 = 挤得最多的那个 bank 要送几个字。ISA 第 12 章开头写明：同一时刻几个访问落在同一个 bank，硬件把它们变成先后几次访问，LDS 的有效带宽就降了。一个 lane 一个字时理想是一轮，冲突时的轮数就是常说的「几路冲突」。

</ConceptCard>

<ConceptCard term="swizzle" code="c ^ r">

$r$、$c$ 都小于 32 时，$c$ 不变，$c \oplus r$ 对 32 个不同的 $r$ 给出 32 个不同的列：同一列的数换进 32 个不同的 bank；同一行的数只是换了顺序，按行写还是一轮。放和取要按同一个规则。CK 文档里叫 XOR preshuffle。

</ConceptCard>

<DeepDive title="32 个 bank 还是 64 个：资料对不上">

- ISA 1.2.2.1 节：一个 WGP 的 LDS 有 64 个 bank，每个 bank 512 个 4 字节的格子。12.1 节：64 个 bank 分成两组，每组 32 个，各归一对 SIMD32。
- AMD 的 <a :href="RDNA_GUIDE">RDNA 性能指南</a>：RDNA 和 GCN 的 LDS 分成 32 个 bank，每个 4 字节，冲突会让指令的延迟变长，建议加 padding。
- rocprof-compute 给 gfx1201 写的是每个 CU 32 个（<a :href="SOC_GFX1201">soc_gfx1201.py</a>，源码，不是文档）。CK 文档写的是按架构不同，32 个或 64 个。
- 一个 wave 的一条指令一次能用几个，这几份都没直接说。这一页和 Notebook 两种都算；HIP 版动手第二段里，看隔 34 个和隔 33 个一样快还是慢一截，就能分辨。参考机器上慢一截（{{ P('隔 34 个').slowdown }} 倍），隔 32 个和隔 64 个又差不多慢：对得上按 32 个 bank 算的模型。

</DeepDive>

<DeepDive title="模型没管的几件事">

- 同一个字几个 lane 一起要，只算一次（广播）：ISA 没写这种算不算冲突，这是模型的假设，同新手村的模拟器。
- 一个 lane 一次读写 8 或 16 字节的 LDS 指令（`ds_load_b64`、`ds_load_b128`、`ds_load_2addr_*`）要占好几个 bank。CK 文档讲 `ds_write_b128` 时把一个 wave 分成几批 lane 处理，模型把 32 个 lane 当成同一步，没有分批。Notebook 的 `columns` 只用 4 字节的 `ds_load_b32`，就是为了待在模型管得到的地方。
- 显存那一侧，硬件要不要求地址对齐，看驱动设的 `SH_MEM_CONFIG.alignment_mode`（ISA 3.3.4 节）。这一关讲的对齐都是编译器那一侧的：HIP 的 `float4` 怎样保证，Triton 怎样查。

</DeepDive>

<DeepDive title="编译样例从哪来">

- 读写宽度、指令条数、LDS 字节、在路上的读：Notebook 里的源码在参考机器上编成 {{ ARCH }} 的汇编，用 `hg.widths` 的同一份代码数出来（`scripts/course/memory-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，按实际启动时的特化编，和这一关参考记录里 `hg.widths` 用的是同一个编译器。
- 编译这一步不要 GPU，数的是汇编里写了几条，不是测的。换个 ROCm、Triton 版本，指令可能不一样；在你的卡上，以 Notebook 里 `hg.widths` 打印的为准。
- 探索一先猜里的两个带宽是实测，出自 2-6 关的参考记录；那张表里的 kernel 和这一关的 Triton 版 add_loop 是同一份源码，只差注释。

</DeepDive>

## 挑战：矩阵转置

挑战在实验室 Notebook 里做：`out` 的第 $j$ 行第 $i$ 列等于 `x` 的第 $i$ 行第 $j$ 列。读一遍、写一遍，搬的字节和拷贝一样多；难在读和写只有一边挨着（[合并访存](/handbook/#coalescing)，{{ COALESCING.code }} 关）。

<StarGoals :stage="S" :stars="STARS" :heads="['转置对了', '大矩阵够快', '小矩阵也够快']" unordered note="">
<template #star1>

- **怎么查**：七种形状加护栏校验。

</template>
<template #star2>

- **看哪里**：大矩阵那张 `hg.compare` 表，mine 的「相对 copy」不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：小矩阵那张表，mine 的「相对 copy」不小于 0.7 就拿到。

</template>
</StarGoals>

大矩阵 8192 × 8192，读写一共 512 MiB，放不进缓存。小矩阵 2048 × 2048，读写一共 32 MiB，比 {{ BOOK.name }} 的 Infinity Cache（{{ INFINITY_CACHE_MB }} MB）小：反复计时时，数据可能一直留在缓存里，显存不再是瓶颈，LDS 冲突的那几轮可能就藏不住了。

<RouteBlock route="hip">

**直接转置**：`naive` 一组 256 个线程搬一块 32 × 32：8 行 × 32 列的线程，每个线程搬 4 个数，转着圈搬完所有的块。读 `x` 时，同一步 32 个 lane 读一行里挨着的 32 个数；写 `out` 时，它们写在 `out` 的 32 行上，隔着 rows 个数。参考机器上编的样例里，读写显存都是 {{ widthCell(HIP_WIDTHS.naive, '显存', '写') }}，不用 LDS。

**改 mine**：加一块 `__shared__` 的 tile。先让同一步的 32 个 lane 按行把 `x` 的一块读进 tile，`__syncthreads()` 等整组放好；再按列从 tile 里读、按行写进 `out`；写完再 `__syncthreads()`，下一圈才能覆盖 tile。按列读 tile 就是探索二的「隔 32 个」，用探索三的 padding 或 swizzle 排。AMD 的 ROCm 编程指南也是这么转的（<a :href="TRANSPOSE_DOC">Tiling and coalescing: matrix transpose</a>）。

**块的顺序**：经过 LDS 以后，小矩阵够了，大矩阵还差得远：参考记录里每行多留一个、块一行一行地排，大矩阵只有 copy 的 {{ vs(H.ways.big, '每行多留一个 · 一行一行') }}。这时挨着的几组搬的是 `x` 的同一个块行，写的是 `out` 里同样的 32 列；`out` 一行 8192 个数（32 KiB），这几组写的地址低位都一样。把块斜着排（对角顺序）：第 $t$ 块放在第 `t % tiles_r` 个块行、第 `(t / tiles_r + t % tiles_r) % tiles_c` 个块列（`tiles_r` 是一共几个块行），挨着的几组就写在 `out` 不同的列上。同一个 mine 只换成对角顺序，大矩阵是 copy 的 {{ vs(H.ways.big, '每行多留一个 · 对角') }}。

**拿证据**：两张 `hg.compare` 表的「相对 copy」那一列：大矩阵的 mine 不小于 0.8 是 ★2，小矩阵的不小于 0.7 是 ★3。大矩阵够了、小矩阵不够，多半是 LDS 里还有冲突；`hg.widths(mine)` 看一组用了多少 LDS：每行多留一个是 4224 字节，swizzle 是 4096 字节。小矩阵够了、大矩阵不够，看块的顺序。

</RouteBlock>
<RouteBlock route="triton">

**直接转置**：`naive` 用探索二的 `transpose`，块是 1 × 1024：一个 program 读 `x` 一行里挨着的 1024 个数，写到 `out` 的 1024 行上。参考机器上编的样例里，读显存 {{ widthCell(TRITON_WIDTHS.naive, '显存', '读') }}，写显存 {{ widthCell(TRITON_WIDTHS.naive, '显存', '写') }}；编译器也借了 LDS（{{ TRITON_WIDTHS.naive.ldsBytes }} 字节）换拿法，可块只有一行，写出去的每个数还是落在 `out` 的不同行上。

**改 mine**：改 mine 的块形状（$\mathrm{BM}$、$\mathrm{BN}$，都要是 2 的幂，可以不一样大）和 `num_warps`，让读和写都挨着；LDS 怎么排，编译器替你定。参考机器上编的样例里，块 32 × 32（`num_warps = 4`）读写显存都是 {{ widthCell(TRITON_WIDTHS.tile32, '显存', '写') }}，一组 {{ TRITON_WIDTHS.tile32.ldsBytes }} 字节 LDS；64 × 64（`num_warps = 8`）是 {{ widthCell(TRITON_WIDTHS.tile64, '显存', '写') }}，一组 {{ TRITON_WIDTHS.tile64.ldsBytes }} 字节。

**块的形状**：Triton 改不了块的顺序：program_id(0) 挨着的几个 program 是上下挨着的几块，读的是 `x` 里同样的几列，地址低位都一样。块是方的时候，每个 program 每行只读 $\mathrm{BN}$ 个数。参考记录里，块 32 × 32、64 × 64、128 × 128 的大矩阵只有 copy 的 {{ vs(T.shapes.big, '32 × 32，4 个 wave') }}、{{ vs(T.shapes.big, '64 × 64，8 个 wave') }}、{{ vs(T.shapes.big, '128 × 128，8 个 wave') }}；改成又扁又宽的 32 × 512（`num_warps = 8`），每行一次读 512 个数，到了 {{ vs(T.shapes.big, '32 × 512，8 个 wave') }}。

**拿证据**：同 HIP 版，大矩阵的 mine 不小于 0.8 是 ★2，小矩阵的不小于 0.7 是 ★3。多换几种块形状和 `num_warps`，用 `hg.widths(mine(small_x, small_out))` 看读写显存是不是都 16 字节一条。

</RouteBlock>

<RouteBlock route="hip">

**这一关的参考记录**：参考解经过 LDS、每行多留一个、块按对角顺序排，大矩阵是 copy 的 {{ vs(H.big, 'mine') }}，小矩阵是 {{ vs(H.small, 'mine') }}，三颗星；同一张表里 naive 是 {{ vs(H.big, 'naive') }}、{{ vs(H.small, 'naive') }}。参考运行末尾把块的顺序和每行多不多留一个拆开，放在同一张表里比（$\text{copy 的耗时} / \text{这一行的耗时}$）：

| 写法 | 大矩阵 | 小矩阵 |
| --- | --- | --- |
| 不留空 · 一行一行 | {{ vs(H.ways.big, '不留空 · 一行一行') }} | {{ vs(H.ways.small, '不留空 · 一行一行') }} |
| 每行多留一个 · 一行一行 | {{ vs(H.ways.big, '每行多留一个 · 一行一行') }} | {{ vs(H.ways.small, '每行多留一个 · 一行一行') }} |
| 不留空 · 对角 | {{ vs(H.ways.big, '不留空 · 对角') }} | {{ vs(H.ways.small, '不留空 · 对角') }} |
| 每行多留一个 · 对角 | {{ vs(H.ways.big, '每行多留一个 · 对角') }} | {{ vs(H.ways.small, '每行多留一个 · 对角') }} |

块的顺序管大矩阵，每行多不多留一个管小矩阵：两样都做，才是三颗星。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：参考解块 32 × 512、`num_warps = 8`，大矩阵是 copy 的 {{ vs(T.big, 'mine') }}，小矩阵是 {{ vs(T.small, 'mine') }}，三颗星；同一张表里 naive 是 {{ vs(T.big, 'naive') }}、{{ vs(T.small, 'naive') }}。参考运行末尾把几种块形状放在同一张表里比（$\text{copy 的耗时} / \text{这一行的耗时}$）：

| 块形状 | 大矩阵 | 小矩阵 |
| --- | --- | --- |
| 1 × 1024，`num_warps = 4`（naive） | {{ vs(T.shapes.big, '1 × 1024，4 个 wave') }} | {{ vs(T.shapes.small, '1 × 1024，4 个 wave') }} |
| 32 × 32，`num_warps = 4` | {{ vs(T.shapes.big, '32 × 32，4 个 wave') }} | {{ vs(T.shapes.small, '32 × 32，4 个 wave') }} |
| 64 × 64，`num_warps = 8` | {{ vs(T.shapes.big, '64 × 64，8 个 wave') }} | {{ vs(T.shapes.small, '64 × 64，8 个 wave') }} |
| 128 × 128，`num_warps = 8` | {{ vs(T.shapes.big, '128 × 128，8 个 wave') }} | {{ vs(T.shapes.small, '128 × 128，8 个 wave') }} |
| 16 × 512，`num_warps = 8` | {{ vs(T.shapes.big, '16 × 512，8 个 wave') }} | {{ vs(T.shapes.small, '16 × 512，8 个 wave') }} |
| 32 × 512，`num_warps = 8` | {{ vs(T.shapes.big, '32 × 512，8 个 wave') }} | {{ vs(T.shapes.small, '32 × 512，8 个 wave') }} |

方块的小矩阵都过了七成，大矩阵都不到一半；又扁又宽的块，大矩阵才上得去。

</RouteBlock>

<DeepDive title="大矩阵卡在块的顺序上：为什么">

- 显存分成好几个通道，地址按一小段一小段轮流放进各个通道；同时来的访问分散到各个通道，带宽才用得满。RDNA4 按地址的哪几位分通道，AMD 没有公开。
- 块一行一行地排时，同时在跑的几组写 `out` 的地址相隔 32 KiB 的整数倍（`out` 一行 8192 个 float），低位都一样；分通道要是看这几位，这些写就挤在同几个通道上。NVIDIA 的转置优化文章（2010 年版）把这叫 partition camping，解法就是对角顺序（<a :href="NV_TRANSPOSE">Optimizing Matrix Transpose in CUDA</a>）；文章也说，NVIDIA 从 Fermi 起按地址的哈希分区，不再有这个问题。
- 在参考机器上，这只是一个对得上实测的解释：同一个 mine 只换块的顺序，大矩阵从 copy 的 {{ vs(H.ways.big, '每行多留一个 · 一行一行') }} 到了 {{ vs(H.ways.big, '每行多留一个 · 对角') }}。这一关没有用计数器核对是哪几个通道忙。
- Triton 版改不了块的顺序。又扁又宽的块（32 × 512）让每个 program 每行读一长段（2 KiB），同时在跑的 program 读的地址就跨了更多通道。

</DeepDive>

<LabCard />

## 你现在能……

- 从指令名读出一条读写给每个 lane 几个字节，说出 16 字节一条要什么对齐，HIP 和 Triton 各由谁来保证
- 按「第 $w$ 个字在第 $w \bmod \text{bank 数}$ 个 bank」算出一次 LDS 访问排几轮，知道手册没写一次能用 32 个还是 64 个，用实测分辨
- 用 padding 或 swizzle 去掉按列读的冲突，说出两者的代价，写出经过 LDS、读写显存都挨着的矩阵转置

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关 lane 之间交换数据都经过 LDS，要排 bank、要等整组。下一关让一个 wave 里的 lane 直接交换寄存器里的数（跨 lane 操作），不用先写进 LDS 再读回来。

- 回到基础：[{{ COALESCING.code }}「{{ COALESCING.title }}」](/novice/coalescing/)讲读写挨着为什么省；[{{ LDS_SYNC.code }}「{{ LDS_SYNC.title }}」](/novice/lds-sync/)讲 LDS 和 `__syncthreads()`；副本[「矩阵转置」](/dungeon/transpose/)在模拟器里数读、写各搬几车。
- 深入一层：<a :href="ISA">RDNA4 指令集手册</a> 1.2.2.1 节、3.3.4 节和第 12 章（LDS）；AMD 的 <a :href="RDNA_GUIDE">RDNA 性能指南</a>（LDS 一节）；CK 文档 <a :href="CK_DOC">LDS bank conflicts</a>；ROCm 编程指南 <a :href="TRANSPOSE_DOC">Tiling and coalescing: matrix transpose</a>；块的对角顺序见 NVIDIA 的 <a :href="NV_TRANSPOSE">Optimizing Matrix Transpose in CUDA</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-memory-advanced/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索一 add_loop、add4 的耗时，探索二、三 columns 的实测（「模型和实测并排」默认画的就是它），挑战里 naive、mine、copy 和几种写法的耗时。编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的。bank 冲突的轮数按模型算（同 Notebook 的 hg.banks、新手村模拟器的 analyzeLdsBanks），不是测的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-memory-advanced/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：探索一三种实参的耗时，挑战里 naive、mine、copy 和几种块形状的耗时；编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/triton-rx-9070-xt-2026-12-23">探索一先猜里的两个带宽：{{ ROUTE.code }} 关在 {{ REF.name }}上的参考记录，Triton 版练习 1 里 program 数 64 的两行。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-4 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr5-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr5-hello__art {
  flex: none;
}

.tr5-hello__line {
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
.hg-shell.is-plain .tr5-hello__art {
  display: none;
}

.hg-shell.is-plain .tr5-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}

/* tl.store 那一行的几条指令：样例里抽出来的，同代码块的底色和字体，长行在窄屏上折行。 */
.tr5-asm {
  margin: 12px 0;
  padding: 12px 16px;
  overflow-x: auto;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.tr5-asm code {
  padding: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
</style>

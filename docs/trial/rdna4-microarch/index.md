---
layout: stage
stage: trial-rdna4-microarch
newTerms: [instruction-issue, sgpr, vgpr]
evidence: mixed
description: 把 RX 9070 XT 的一个 WGP 剖开：每条 SIMD、每个 CU、整个 WGP 各有哪些部件，各有多大，出处都是 AMD 的一手资料；再一个周期一个周期地看，一条指令怎样从调度器发到执行单元，wave 为什么会睡着等数据。
---

<script setup>
import { withBase } from 'vitepress'
import { data as archive } from '@course/labArchive.data.ts'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES, PENDING, formatParam } from '@course/hardware.ts'
import { data as REAL } from '@course/realCard.data.ts'
import MicroarchCutaway from './scenes/MicroarchCutaway.vue'
import IssueTimeline from './scenes/IssueTimeline.vue'
import IssueChallenge from './scenes/IssueChallenge.vue'
import { BOOK, FLOPS_PER_FMA, N } from './microarch.ts'
import { LATENCY, NAIVE_ORDER, busyPercent, programOf, simulate } from './issue.ts'
import { BEST_CYCLES, STAGE_ID, STAR_LABELS, TARGET_CYCLES } from './challenge.ts'

const S = STAGE_ID
const GOAL = '重排一个 wave 的指令：结果要对，在 SIMD 上等得越少越好。'

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const PANORAMA = stageById('novice-gpu-panorama')
const HIDING = stageById('novice-latency-hiding')
const ROOF = stageById('forge-roofline')
const OCCUPANCY = stageById('trial-occupancy')
const TRACE = stageById('trial-counters-trace')

// 硬件参数和出处从 hardware.json 读（09 第 4 节），正文不手写。
const p = (key) => formatParam(BOOK.params[key])
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const HC = HARDWARE_SOURCES['amd-hotchips-2025-rdna4'].url
const SPECS = HARDWARE_SOURCES['rocm-gpu-specs'].url
const PEAK = N.peakTflops.toFixed(1)
const LDS_KB = BOOK.params.ldsPerWgp.value
const L0_SUM = BOOK.params.l0PerCu.value * N.cusPerWgp
const VGPR_TIMES = N.vgprPerWgp / LDS_KB

// 实测：2-4 关 FMA 测试在 RX 9070 XT 上量到的峰值（实验档案馆的参考记录）。
const FMA_ENTRY = 'forge-roofline/shared-rx-9070-xt-2026-12-23'
const fma = archive.entries.find((e) => e.id === FMA_ENTRY)
const FMA_TFLOPS = fma ? fma.metrics.peak_tflops.toFixed(2) : PENDING
const FMA_HREF = withBase(archiveHref(FMA_ENTRY))
const REF = HARDWARE_DEVICES['rx-9070-xt']
// 按每条 SIMD 只用一排 ALU 算 RX 9070 XT 的 FP32：CU 数 × SIMD × lane × 2 次浮点运算 × 加速频率（MHz）。
const ONE_ROW = (REF.params.cuCount.value * N.simdsPerCu * N.lanes * FLOPS_PER_FMA * REF.params.boostClock.value) / 1e6
const REF_ONE_ROW = ONE_ROW.toFixed(1)
const FMA_RATIO = fma ? (fma.metrics.peak_tflops / ONE_ROW).toFixed(1) : PENDING

// 探索二：示意程序在一条 SIMD 上跑（issue.ts），正文里的周期数和时间线是同一个模型算的。
const program = programOf(NAIVE_ORDER)
const one = simulate(program, { waveSize: 32, waves: 1 })
const four = simulate(program, { waveSize: 32, waves: 4 })
const eight = simulate(program, { waveSize: 32, waves: 8 })
const one64 = simulate(program, { waveSize: 64, waves: 1 })

const pStorage = [
  { label: `LDS：${p('ldsPerWgp')}`, why: `LDS 是 ${p('ldsPerWgp')}。四条 SIMD 的向量寄存器加起来 ${N.vgprPerWgp} KB，是它的 ${VGPR_TIMES} 倍。` },
  { label: '两块 L0 缓存', why: `每个 CU 一块，各 ${p('l0PerCu')}，两块加起来 ${L0_SUM} KB。` },
  { label: '向量寄存器（VGPR）', correct: true, why: `每条 SIMD 一块 ${p('vgprPerSimd')}，四条加起来 ${N.vgprPerWgp} KB：WGP 里最大的一块存储是寄存器。` },
  { label: '我不确定', why: '不确定也没关系，下面剖开一个 WGP，每一块都标着大小。' },
]

const pWaves = [
  { label: '4 倍左右：SIMD 一次只发一个 wave 的指令', why: `指令确实一次只发一条，可每个 wave 大部分时间在睡觉等数据：1 个 wave 的 ${one.cycles} 个周期里，只有 ${one.busy} 个在发指令。` },
  { label: '1 倍多一点：等数据的时候，别的 wave 在发指令', correct: true, why: `模拟里 1 个 wave 要 ${one.cycles} 个周期，4 个 wave 一共 ${four.cycles} 个：四个 wave 的等待叠在一起，只多出几个发指令的周期。` },
  { label: '比 1 个 wave 还快', why: '每个 wave 的活一点没少，等的时间也一样长，最快也就和 1 个 wave 一样。' },
  { label: '我不确定', why: '不确定也没关系，在时间线里把 wave 数从 1 调到 4，看总周期数。' },
]

const checkpoint = [
  {
    q: '一个 kernel 里，每个线程都要乘同一个系数 alpha（kernel 参数，所有线程都一样）。alpha 放在哪最合适？',
    options: [
      { label: 'VGPR：每个 lane 一份，读起来快', why: `放得下，但 ${N.lanes} 个 lane 各存一份一样的数，占的地方是 SGPR 里存一份的 ${N.lanes} 倍。v_ 指令本来就能直接读 SGPR。` },
      { label: 'SGPR：全队一样的数存一份，用 s_load 取进来', correct: true, why: 'kernel 参数全队一样：s_load 经标量缓存读进 SGPR，v_mul_f32 这样的向量指令直接拿它当操作数（ISA 第 2 章）。' },
      { label: 'LDS：一个 work-group 共享', why: 'LDS 要先由线程写进去、同步以后才能读，多了一来一回。全队一样的数，直接放 SGPR。' },
    ],
  },
  {
    q: '一个 wave64 的循环体有 6 条 v_ 运算、2 条 s_ 运算、1 条 global_load_b32。不算等待，照这一关的模拟（每个周期发一条），循环每转一圈占几个发射周期？',
    options: [
      { label: '9 个', why: '这是 wave32 的数：每条只发一遍。wave64 的 v_ 和 global_ 指令都要发两遍。' },
      { label: '15 个', why: 'global_load_b32 是向量访存，wave64 下也发两遍：$6 \\times 2 + 2 + 1 \\times 2 = 16$。' },
      { label: '16 个', correct: true, why: 'v_ 运算 $6 \\times 2 = 12$，global_ 访存 $1 \\times 2 = 2$，s_ 运算一个 wave 只算一份，$2 \\times 1 = 2$，一共 16（ISA 2.1 节）。' },
      { label: '18 个', why: 's_ 指令不分前后两半：标量运算一个 wave 只算一份，只发一遍。' },
    ],
  },
  {
    q: `一个 work-group 想申请 96 KB 的 LDS。一个 WGP 的 LDS 有 ${p('ldsPerWgp')}，这个 work-group 能启动吗？`,
    options: [
      { label: `能：WGP 有 ${p('ldsPerWgp')}，装得下`, why: `WGP 一共 ${p('ldsPerWgp')}，可一个 work-group 最多只能申请 ${p('ldsPerBlock')}（ISA 2.3 节）。` },
      { label: `不能：一个 work-group 最多申请 ${p('ldsPerBlock')}`, correct: true, why: '上限按 work-group 算，不按 WGP 算。要么把 tile 改小，要么分几轮装进 LDS。' },
      { label: '能，换成 CU 模式就行', why: `CU 模式下 LDS 分成上下两半，每个 CU 只用自己那一半，上限照样是 ${p('ldsPerBlock')}（ISA 2.3 节）。` },
    ],
  },
]
</script>

# 3-1 RDNA4 微架构深入

<div class="tr1-hello">
  <Mascot class="tr1-hello__art" :size="64" />
  <p class="tr1-hello__line">全景图里的 SIMD 只是一格。这一关把它剖开。</p>
</div>

试炼场要把 kernel 推到硬件的上限。上限从哪来，先得看清一个 WGP 里装了什么，一条指令又是怎样发出去的。

{{ PANORAMA.code }} 关的全景图停在「芯片 → WGP → CU → SIMD → lane」。这一关把 WGP 和 SIMD 剖开，只用 AMD 的一手资料：<a :href="ISA">RDNA4 指令集手册</a>（下文简称 ISA）、<a :href="HC">AMD 在 Hot Chips 2025 的 RDNA 4 报告</a>（下文简称 HC2025）、<a :href="SPECS">ROCm 文档的 GPU 规格表</a>。剖面图里每个数都标着出处。

<Mission :stage="S" :goal="GOAL" :stars="STAR_LABELS">

挑战在后面：一段向量加法的示意程序，只许换指令的顺序。周期数由示意模型算出，三颗星的标准就是上面三条。

</Mission>

## 热身：WGP 里最大的一块存储

一个 WGP 里能存数据的地方有好几处：LDS、每个 CU 一块的 L0、指令缓存、标量缓存，还有寄存器。它们的大小差得很远。

<Predict :stage="S" id="tr1-p-storage" question="一个 WGP 里，哪一块存储最大？" :options="pStorage">

下面的剖面图里，每一块都标着大小和出处，可以点开对一对。

</Predict>

## 探索一：剖开一个 WGP

剖面图分三层：芯片、WGP、SIMD。点一个部件，旁边写着它管什么、多大、出处在哪；WGP 和 SIMD 还能接着剖开。只用键盘也行：Tab 进到图里，方向键换部件。

<MicroarchCutaway />

按合用的范围，部件分成四层，前三层在 WGP 里。[向量寄存器](/handbook/#vgpr)（VGPR）和[标量寄存器](/handbook/#sgpr)（SGPR）都在每条 SIMD 里：

| 合用的范围 | 部件 | 大小 |
| --- | --- | --- |
| 每条 SIMD 一份 | 调度器、标量单元、两排向量 ALU、超越函数单元、矩阵单元；VGPR、SGPR | VGPR {{ p('vgprPerSimd') }}，SGPR {{ p('sgprPerSimd') }} |
| 每个 CU 一份 | 读写单元、L0 | L0 {{ p('l0PerCu') }} |
| 整个 WGP 一份 | 指令缓存、标量缓存、LDS | {{ p('instructionCache') }}、{{ p('scalarCache') }}、{{ p('ldsPerWgp') }} |
| 整个芯片一份 | L2、Infinity Cache | {{ p('l2Cache') }}、{{ p('infinityCache') }} |

一次向量读先找这个 CU 的 L0，没命中依次找 L2、Infinity Cache，最后才去显存（ISA 1.2.2 节图 2，HC2025 第 16 页）。每一级要多少个周期，官方资料没有给。真卡上（{{ REAL.where }}，<a :href="REAL.href">原始数据</a>），一个线程顺着随机的链一步一步读：寄存器里的数接着算一步约 {{ REAL.ns.fma }} ns；读一个数，LDS 约 {{ REAL.ns.lds }} ns，L0 约 {{ REAL.ns.l0 }} ns，L2 约 {{ REAL.ns.l2 }}～{{ REAL.ns.l2Far }} ns，Infinity Cache 约 {{ REAL.ns.infinity }} ns，显存约 {{ REAL.ns.vram }} ns。这些数都包含算地址的几条指令；数据多到 6 MB 时还在 L2 里，却慢到了 {{ REAL.ns.l2Far }} ns，多半是地址翻译的开销，没有单独量。

寄存器是 WGP 里最大的一块存储：四条 SIMD 的 VGPR 加起来 {{ N.vgprPerWgp }} KB，是 LDS 的 {{ VGPR_TIMES }} 倍。把数据留在寄存器里，是后面几关反复用的手段。可 VGPR 是一条 SIMD 上所有 wave 合用的，够几个 wave 分，{{ OCCUPANCY.code }} 关细算。

一个 work-group 的 wave 全都派到同一个 WGP 上（ISA 2.3 节）。WGP 模式下，这些 wave 可以分到 {{ N.simdsPerWgp }} 条 SIMD 上，LDS 是一整块；CU 模式下只用一个 CU 的 {{ N.simdsPerCu }} 条 SIMD，LDS 也只用这一半。两种模式可以在每次启动时选。

每条 SIMD 的向量 ALU 有两排，各 {{ p('valuFma') }}（HC2025 第 5 页）。产品页的 FP32 峰值就是按两排都忙算的：

$${{ N.cus }} \text{ 个 CU} \times {{ N.simdsPerCu }} \text{ 条 SIMD} \times {{ N.fmaPerSimd }} \text{ 次 FMA} \times {{ FLOPS_PER_FMA }} \text{ 次浮点运算} \times \text{ {{ p('boostClock') }} } \approx {{ PEAK }} \text{ TFLOPS}$$

和产品页的 {{ p('peakFp32') }} 对得上。

一个 wave 要同时用上两排，ISA 7.8 节给的写法是 VOPD：一条指令装两个互不相干的运算，只能在 wave32 里用。{{ ROOF.code }} 关的 FMA 测试就编成一条条 `v_dual_fmac_f32`，在 {{ REF.name }}上量到 <a :href="FMA_HREF">{{ FMA_TFLOPS }} TFLOPS</a>（实验档案馆）。按每条 SIMD 只用一排算，这张卡只有 {{ REF_ONE_ROW }} TFLOPS；实测是它的 {{ FMA_RATIO }} 倍，两排都用上了。

## 探索二：一条指令怎样发出去

指令一条条[发射](/handbook/#instruction-issue)（issue）出去。每条 SIMD 有自己的调度器（Scheduler，HC2025 第 5 页）：每个周期从准备好的 wave 里挑一个，把它的下一条指令送进对应的单元。

送到哪里，看指令的前缀。`s_` 开头的标量指令进标量单元，`s_load` 经标量缓存取数；`v_` 开头的进向量 ALU；`global_` 开头的经读写单元和 L0 去读写显存。

同一个 wave 只能按程序顺序发（ISA 3.2.1 节）。访存指令发出去，wave 就接着发下一条，不等数据回来。要用数据之前，程序得自己写一条 `s_wait_*cnt`，等计数器降下来（ISA 5.7 节）；等的时候 wave 睡着，调度器去发别的 wave。

下面这段示意程序算 `z[i] = x[i] + y[i]`。指令照 ISA 的写法，省掉了算全局下标的几条：

- 两条 `s_load` 从标量缓存取 kernel 参数（`x`、`y`、`z` 的地址），结果进 SGPR，记在 KMcnt 上。
- `v_lshlrev_b32` 把下标左移 2 位，得到字节偏移。每个 lane 一份，放在 VGPR。
- 两条 `global_load_b32` 读 `x[i]`、`y[i]`，记在 LOADcnt 上；每次读完，马上用 `s_wait_loadcnt` 等它回来。
- `v_add_f32` 相加，`global_store_b32` 写回 `z[i]`，`s_endpgm` 结束这个 wave。

<Predict :stage="S" id="tr1-p-waves" question="同一条 SIMD 上住 4 个 wave，都跑这段程序。全部跑完，大约是只住 1 个 wave 时的几倍？" :options="pWaves">

在下面的时间线里，把 wave 数从 1 调到 4，看总周期数怎么变。

</Predict>

<IssueTimeline />

时间几乎全花在等数据上。模拟里 1 个 wave 要 {{ one.cycles }} 个周期，只有 {{ one.busy }} 个周期在发指令；4 个 wave 一共 {{ four.cycles }} 个周期。一个 wave 睡着的时候，调度器正好去发别的 wave。

一个 wave 某个周期没发出指令，ISA 3.4.9 节的性能快照寄存器（PERF_SNAPSHOT_DATA）列了几种原因：没有可发的指令、等运算的依赖、等 `s_wait_*cnt`、仲裁输给了别的 wave、正在执行 `s_sleep`、等同步屏障。时间线里的「睡着」是等计数器，「没轮到」是仲裁输了。{{ TRACE.code }} 关用计数器和指令追踪，在真卡上量这些原因。

切到 wave64，`v_` 和 `global_` 指令都发两遍：低 32 个 lane 一遍，高 32 个一遍；`s_` 指令只发一遍（ISA 2.1 节）。1 个 wave64 要 {{ one64.cycles }} 个周期。

多住 wave 也补不满：住到 8 个，SIMD 也只有 {{ busyPercent(eight) }}% 的周期在发指令，而一条 SIMD 能住几个 wave 还受 VGPR 限制（{{ OCCUPANCY.code }} 关）。剩下的办法，是让每个 wave 自己少等，挑战就做这件事。

## 原理：标量、向量和发射

发射的单位是一个 wave 的一条指令。哪个 wave 发、发去哪、什么时候发不了，规则都在 ISA 里：

<ConceptCard term="instruction-issue">

调度器每个周期挑一个准备好的 wave：下一条指令不用再等，前面的 `s_wait_*cnt` 已经等到了。几个 wave 都准备好时比优先级，优先级一样比年龄：ISA 5.2 节表 18 写明，wave 的优先级是 `{MIN(3, SysPrio + UserPrio), WaveAge}`。

</ConceptCard>

一个 wave 的数分两种：全队一样的，和每个 lane 各不相同的。前一种放 SGPR，后一种放 VGPR。

<ConceptCard term="sgpr" code="s[4:7]">

示意程序里，`x`、`y` 的地址（`s[4:7]`）和 `z` 的地址（`s[8:9]`）全队一样，存一份就够。每个 wave 固定分到 {{ p('sgprsPerWave') }}（ISA 3.3.1.1 节），一条 SIMD 的 SGPR 一共 {{ p('sgprPerSimd') }}（HC2025 第 5 页）。

</ConceptCard>

<ConceptCard term="vgpr" code="v[1:4]">

字节偏移（`v1`）、读回来的 `x[i]` 和 `y[i]`（`v2`、`v3`），每个 lane 都不一样。一个 wave 最多用 {{ p('vgprsPerThread') }}（ISA 3.3.2.1 节）；一条 SIMD 的 VGPR 有 {{ p('vgprPerSimd') }}，排成 {{ N.vgprRows }} 行，每行是 {{ N.lanes }} 个 lane 各一个 32 位寄存器。

</ConceptCard>

`v_` 指令也能直接读 SGPR（ISA 第 2 章：VALU 的操作数可以来自 VGPR、SGPR 或常数），所以全队一样的数不用复制 {{ N.lanes }} 份。这一关见过的规则排成一张表：

| 指令（举例） | 去哪个单元 | 读写哪里 | 记在哪个计数器 | wave64 发几遍 |
| --- | --- | --- | --- | --- |
| `s_add_co_u32`、`s_cbranch_scc1` | 标量单元 | SGPR | — | 1 |
| `s_load_b128` | 标量缓存 | SGPR | KMcnt | 1 |
| `v_add_f32`、`v_exp_f32` | 向量 ALU、超越函数单元 | VGPR，也能读 SGPR | — | 2 |
| `global_load_b32`、`global_store_b32` | 读写单元，再到 L0 | VGPR | LOADcnt、STOREcnt | 2 |
| `ds_load_b32` | LDS | VGPR | DScnt | 2 |
| `s_endpgm`、`s_branch` | 程序控制 | — | — | 1 |

前缀、计数器和遍数出自 ISA 2.1 节和 5.7 节；去哪个单元，对照的是剖面图。

运算之间的依赖，大多由硬件自己处理（ISA 5.7 节）。编译器还可以插一条 `s_delay_alu`，写明这一条依赖前面哪一条，等几个周期由硬件定；不插也算得对（ISA 5.8 节）。访存不一样，硬件不替程序等（ISA 5.7 节）：少写一条 `s_wait_*cnt`，读到的就是旧值。挑战的 ★1 查的就是这一条。

比喻的边界：调度器像流水线的调度员，可它只挑小队、不改顺序，一个 wave 前一条在等，后面的都只能等。全景图里一条流水线是一排工位；剖开看，一条 SIMD 有两排向量 ALU，旁边还有一套标量的工位。

<DeepDive title="wave32 和 wave64 还差在哪">

- 两遍怎么发：wave64 的向量运算和向量访存，先发低 32 个 lane，再发高 32 个；两遍都按发之前的状态算，第一遍的结果不影响第二遍的输入（ISA 2.1 节）。
- 可以少发一遍：某一半 lane 的执行掩码全是 0，硬件可以跳过那一遍。向量访存一般不两遍都跳，那样会搅乱计数器；只有这个 wave 没有还在路上的向量访存时才例外（ISA 2.1 节、3.2.2.1 节）。
- 只有 wave32 能用：VOPD 双发射（ISA 7.8 节）；动态 VGPR，wave 跑到一半用 `s_alloc_vgpr` 申请、归还寄存器（ISA 3.3.3 节）。HC2025 第 10 页写明，RDNA3 只能按最坏情况一次分好寄存器，动态分配是 RDNA4 新加的。
- 一个 kernel 按哪种 wave 大小编译，跑的时候就固定是哪种（ISA 2.1 节）。

</DeepDive>

<DeepDive title="缓存的细节：标量这一路、GL1 和 SCOPE">

- 标量访存和取指令不经过 L0：走 WGP 自己的标量缓存（{{ p('scalarCache') }}）和指令缓存（{{ p('instructionCache') }}），没命中也去 L2（ISA 1.2.2 节图 2）。
- 规格表的 Graphics L1 Cache 一列，{{ BOOK.name }} 写的是 {{ p('gl1Cache') }}。ISA 1.2.3 节说 GL1 是合并写操作用的一级（write-combining），图 2 里画作 GL1 Buffer，剖面图没把它算成一级缓存。
- 访存指令里的 SCOPE 位写明结果要在哪一级才算数：CU、SE（着色器引擎）、DEV（整张卡）、SYS（整个系统）。比这一级小的缓存，要把读写往外传（ISA 4.1.1 节）。

</DeepDive>

<DeepDive title="模拟里简化了什么">

- 延迟是示意值：标量读 {{ LATENCY.km }} 个周期，向量读 {{ LATENCY.load }} 个周期，次次一样，不管命中哪一级缓存。真卡上命中哪一级差得很远：L0 约 {{ REAL.ns.l0 }} ns，显存约 {{ REAL.ns.vram }} ns（{{ REAL.where }}）。
- 每个周期最多发一条。真卡一个周期能发几条、哪几类能同时发，ISA 没有写；3.4.9 节的性能快照寄存器（PERF_SNAPSHOT_DATA1）按指令类型各记一位，一个周期能记下好几类。
- wave64 的两遍连着发；等待指令本身不占发射周期；向量运算的结果下一个周期就能用；不模拟带宽，几个 wave 同时读也不排队。
- 所有 wave 一开始就住在 SIMD 上，优先级都一样，按年龄挑。
- 示意程序省掉了算全局下标的几条，{{ NEXT.code }} 关看编译器真正生成的指令。

</DeepDive>

<DeepDive title="数从哪来">

- 产品页给了计算单元 {{ p('cuCount') }}、流处理器 {{ p('streamProcessors') }}、FP32 峰值 {{ p('peakFp32') }}。ISA 给了每个 WGP {{ N.cusPerWgp }} 个 CU、每个 CU {{ N.simdsPerCu }} 条 SIMD32。HC2025 给了每条 SIMD 的两排 ALU（各 {{ p('valuFma') }}）、VGPR {{ p('vgprPerSimd') }}、SGPR {{ p('sgprPerSimd') }}，以及 L0、标量缓存、指令缓存的大小。规格表给了 L2、VGPR File、SGPR File。
- 几份资料互相对得上：{{ N.cus }} × {{ N.simdsPerCu }} × {{ N.lanes }} 正好是流处理器的个数；按两排算的峰值约等于产品页的峰值；四条 SIMD 的 VGPR 加起来等于规格表的 {{ p('vgprFile') }}；{{ N.cus }} 块 L0 加起来等于 HC2025 第 3 页的 {{ p('l0Total') }}。
- 剖面图里标「推算」的数都是这样乘出来的。每个参数在出处的哪一页、哪一列，点开部件看「这些数从哪来」。

</DeepDive>

## 挑战：重排一个 wave

挑战里只有一个 wave，没有别的 wave 来填空：它等多久，SIMD 就闲多久。程序和探索二一样，起点也是那种「读完马上等」的顺序。

换一换中间八行的顺序：每条指令读的数都要等到，周期越少越好。周期数是示意模型算的。

<StarGoals :stage="S" :stars="STAR_LABELS" :heads="['结果对', '只等一趟显存', '周期最少']" note="没过不扣分，可以一直试；没过两次以后会出现提示。" />

<IssueChallenge />

## 你现在能……

- 说出 WGP、CU、SIMD 各装着什么：哪些部件每条 SIMD 一份、每个 CU 一份、整个 WGP 一份，各有多大，出处在哪
- 看指令的前缀，说出它去哪个单元、读写哪种寄存器、记在哪个计数器上、wave64 时发几遍
- 解释一个 wave 为什么会睡着，以及多住几个 wave、重排指令顺序各自怎样减少 SIMD 闲着的周期

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的指令是照手册写的示意。下一关从你自己写的 HIP、Triton kernel 编出真正的汇编，把 `s_`、`v_`、`global_` 一条条对回今天的剖面图。

- 回到基础：[{{ PANORAMA.code }}「{{ PANORAMA.title }}」](/novice/gpu-panorama/)从芯片一层层放大到 lane；[{{ HIDING.code }}「{{ HIDING.title }}」](/novice/latency-hiding/)用模拟器讲多住几个 wave 怎样盖住等待。
- 深入一层：<a :href="ISA">RDNA4 指令集手册</a>第 1、2 章（硬件和 wave）、5.7 节（计数器和等待）、7.8 节（VOPD）；<a :href="HC">HC2025</a> 第 5 页的 WGP 框图。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">硬件参数出自 AMD 的官方资料：{{ BOOK.name }} 的产品页、ROCm 文档的 GPU 规格表、RDNA4 指令集手册和 AMD 在 Hot Chips 2025 的报告。每个数的出处写在剖面图里，标「推算」的是用这些参数乘出来的。实测的数有两处：各级缓存的延迟，来自一次单独的测量，正文里链接了原始数据；探索一里 FMA 测试的 {{ FMA_TFLOPS }} TFLOPS，出自实验档案馆 {{ ROOF.code }} 关的参考记录，在 {{ REF.name }} 上测（和 {{ BOOK.name }} 同为 {{ REF.params.gfx.value }}）。发射时间线和挑战里的周期数是示意模型算的。标量读 {{ LATENCY.km }} 个周期、向量读 {{ LATENCY.load }} 个周期都是示意值，每个周期最多发一条也是简化，不代表真卡上的周期数。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村、铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr1-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr1-hello__art {
  flex: none;
}

.tr1-hello__line {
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
.hg-shell.is-plain .tr1-hello__art {
  display: none;
}

.hg-shell.is-plain .tr1-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

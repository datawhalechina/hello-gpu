---
layout: stage
stage: trial-occupancy
newTerms: [wave-slot, register-spill, launch-bounds]
evidence: mixed
description: 一条 SIMD 上住得下几个 wave，由每个 wave 的 VGPR、每组的 LDS 和 wave 槽三样资源决定。这一关按 RDNA4 的规则算占用率；看寄存器用多了、放不下了各会怎样，HIP 用 launch bounds、Triton 用 num_warps、num_stages 和块大小控制；再用 2-6 的实测数据看每条 SIMD 派几个 wave 才够。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES } from '@course/hardware.ts'
import OccupancyCalc from './scenes/OccupancyCalc.vue'
import RegisterBudget from './scenes/RegisterBudget.vue'
import ResidencyChart from './scenes/ResidencyChart.vue'
import {
  ALL_WGP, ARCH, BOOK, DYNAMIC_VGPR, HERE, HIP_BLOCK, HIP_WAVES_PER_GROUP, LANES, LDS_PER_WGP, LOADCNT_MAX, MAX_VGPRS,
  RESIDENCY, GROUPS_PER_WGP, ROCMINFO, SAMPLE_DATE, SGPRS_PER_WAVE, SIMDS_PER_WGP, SPILL_LINES, STAGE_ID, THREADS_PER_GROUP,
  TOOLS, VGPRS_PER_SIMD, VGPR_GRANULE,
  WAVE_SLOTS, allocOf, enoughWaves, hipBudget, hipRow, occupancyOf, percentText, speedText, tritonBudget, tritonRow,
} from './occupancy.ts'

const S = STAGE_ID
const GOAL = '算清一条 SIMD 住得下几个 wave；给寄存器放不下的 heavy 松绑，让它不再用 scratch，跑得和 add 差不多快。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const MICRO = stageById('trial-rdna4-microarch')
const READ_ISA = stageById('trial-read-isa')
const YOUR_GPU = stageById('forge-your-gpu')
const ROUTE = stageById('forge-route-advanced')
const LATENCY = stageById('novice-latency-hiding')

// 一手资料：RDNA4 指令集手册、AMD GPUOpen、HIP 文档、Triton 文档、LLVM 的 AMDGPU 后端。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const GPUOPEN = 'https://gpuopen.com/learn/occupancy-explained/'
const HIP_BOUNDS_DOC = 'https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#launch-bounds'
const TRITON_RANGE = 'https://triton-lang.org/main/python-api/generated/triton.language.range.html'
const LLVM_SRC = 'https://github.com/llvm/llvm-project/blob/llvmorg-20.1.0/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp'
const LLVM_WAVES = `${LLVM_SRC}#L1002-L1009`
const LLVM_BUDGET = `${LLVM_SRC}#L1255-L1262`
const LLVM_AMDGPU = 'https://llvm.org/docs/AMDGPUUsage.html'
const HC2025 = HARDWARE_SOURCES['amd-hotchips-2025-rdna4'].url

// 参考机器：参数从 hardware.json 读；本书的卡（BOOK）从 occupancy.ts 拿，计算器用的同一张。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const LDS_KB = LDS_PER_WGP / 1024
const HIP_DEFAULT_BUDGET = hipBudget(null)
const HIP_DEFAULT_PER_SIMD = THREADS_PER_GROUP / LANES / SIMDS_PER_WGP

// 编译样例：heavy 和几种松绑的办法（samples.json，在参考机器上用参考运行的编译器编的）。
const HEAVY_HIP = hipRow(64, null)
const FIX_HIP = hipRow(64, [256])
const FIX_HIP_OCC = occupancyOf({ vgpr: FIX_HIP.vgpr, wavesPerGroup: HIP_WAVES_PER_GROUP, lds: 0 })
const TIGHT_HIP = hipRow(64, [256, 12])
const C32 = hipRow(32, null)
const C48 = hipRow(48, null)
const HEAVY_TRI = tritonRow(8192, 1, 1)
const FIX_TRI = tritonRow(8192, 4, 1)
const TWO_TRI = tritonRow(8192, 2, 1)
const STAGED = [1, 2, 3, 4].map((s) => tritonRow(1024, 1, s))
const HIP_SPILL = SPILL_LINES.hip.join('\n')
const TRITON_SPILL = SPILL_LINES.triton.join('\n')

// 实测：这一关的参考记录（occupancy.ts 的 HERE，实验档案馆里这一关的两条条目）。
const gb = (value) => value.toFixed(1)
function curveOf(route, name) {
  const { waves, series } = HERE[route].residency
  const gbps = series[name]
  const enough = enoughWaves(waves, gbps)
  const range = (from) => [gb(Math.min(...gbps.slice(from))), gb(Math.max(...gbps.slice(from)))]
  return { gbps: gbps.map(gb), enough, at: gb(gbps[waves.indexOf(enough)]), range }
}
const C1 = curveOf('hip', 'C=1')
const C16 = curveOf('hip', 'C=16')
const B32 = curveOf('triton', 'BLOCK=32')
const B512 = curveOf('triton', 'BLOCK=512')
const HR = {
  hip: { c1: C1.gbps, c1Enough: C1.enough, c1At: C1.at, c16: C16.gbps, c16Low: C16.range(2)[0], c16High: C16.range(2)[1] },
  triton: { b32: B32.gbps, b32Enough: B32.enough, b32At: B32.at, b512Low: B512.range(0)[0], b512High: B512.range(0)[1] },
}
const fixesOf = (route) => Object.fromEntries(
  Object.entries(HERE[route].fixes).map(([name, ms]) => [name, speedText(HERE[route].fixes.add, ms)]))
const FH = fixesOf('hip')
const FT = fixesOf('triton')
const HIP_FIX = { bounds: FH['C=64, (256)'], c32: FH['C=32'], c16: FH['C=16'], c8: FH['C=8'], heavy: FH.heavy }
const TRITON_FIX = {
  w2: FT['BLOCK=8192, num_warps=2'], w4: FT['BLOCK=8192, num_warps=4'], w8: FT['BLOCK=8192, num_warps=8'],
  b1024: FT['BLOCK=1024'], b512: FT['BLOCK=512'], heavy: FT.heavy,
}

// 先猜一：每个 lane 100 个 VGPR。
const ALLOC_100 = allocOf(100)
const pVgpr = [
  { label: `${Math.floor(VGPRS_PER_SIMD / 100)} 个：$${VGPRS_PER_SIMD} / 100$`, why: `VGPR 按 ${VGPR_GRANULE} 个一块分，100 个要分到 ${ALLOC_100} 个：$${VGPRS_PER_SIMD} / ${ALLOC_100} = ${(VGPRS_PER_SIMD / ALLOC_100).toFixed(1)}$。` },
  { label: `${Math.floor(VGPRS_PER_SIMD / ALLOC_100)} 个`, correct: true, why: `100 个按 ${VGPR_GRANULE} 个一块分到 ${ALLOC_100} 个，$${VGPRS_PER_SIMD} / ${ALLOC_100} = ${(VGPRS_PER_SIMD / ALLOC_100).toFixed(1)}$，住 ${Math.floor(VGPRS_PER_SIMD / ALLOC_100)} 个。省到 ${VGPRS_PER_SIMD / WAVE_SLOTS} 个，正好 ${VGPRS_PER_SIMD / WAVE_SLOTS / VGPR_GRANULE} 块，才住得满 ${WAVE_SLOTS} 个。` },
  { label: `${WAVE_SLOTS} 个：wave 槽有 ${WAVE_SLOTS} 个`, why: `wave 槽够，VGPR 先不够了：${VGPRS_PER_SIMD} 个 VGPR 只分得出 ${Math.floor(VGPRS_PER_SIMD / ALLOC_100)} 份 ${ALLOC_100} 个。` },
  { label: '我不确定', why: '不确定也没关系，下面的计算器默认就是每个 lane 100 个，拖一拖滑块看。' },
]

const pSpill = [
  { label: '编译报错：寄存器不够', why: '不报错。编译器有退路：把放不下的值存到显存里，用到时再读回来。' },
  { label: '照样编、照样跑，也算得对：放不下的值存进了显存', correct: true, why: `这叫寄存器溢出：放不下的值存进 scratch，每个 lane 私有的一块显存（ISA 3.3.6 节），汇编里多出 scratch_store、scratch_load。参考机器上编的 heavy，HIP 版每个 lane 存了 ${HEAVY_HIP.scratch} 字节，Triton 版存了 ${HEAVY_TRI.scratch} 字节。` },
  { label: '运行时少派几个 wave，让每个 wave 分到更多寄存器', why: '每个 wave 用几个 VGPR，编译时就写进了 kernel 的元数据（vgpr_count），硬件照着分，不会临时多给。' },
  { label: '我不确定', why: '不确定也没关系，探索二换着配置看编译器怎么办。' },
]

// 先猜三：2-6 的实测（实验档案馆），一圈读 1 + 1 个的版本。
const LOOP = RESIDENCY.hip.series[0]
const LOOP_BEST = Math.max(...LOOP.points.map((p) => p.gbps))
const at = (waves) => LOOP.points.find((p) => p.waves === waves)
const share = (waves) => percentText(at(waves).gbps / LOOP_BEST)
const TRITON_ONE = RESIDENCY.triton.series[0]
const TRITON_BEST = Math.max(...TRITON_ONE.points.map((p) => p.gbps))
const tAt = (waves) => TRITON_ONE.points.find((p) => p.waves === waves)
const pEnough = [
  { label: '1 个', why: `参考记录里，add_loop 每条 SIMD 派 1 个只有 ${at(1).gbps} GB/s，是它最快那一档的 ${share(1)}。` },
  { label: '2 个', why: `派 2 个是 ${at(2).gbps} GB/s，${share(2)}：每条 SIMD 同时在路上的读只有 $2 \\times 32 \\times 8 = 512$ 字节。` },
  { label: '4 个', correct: true, why: `派 4 个到了 ${at(4).gbps} GB/s，是最快那一档的 ${share(4)}。Triton 版每个 lane 一圈读 1 + 1 个的配置也一样：派 2 个 ${percentText(tAt(2).gbps / TRITON_BEST)}，派 4 个 ${percentText(tAt(4).gbps / TRITON_BEST)}。` },
  { label: `${WAVE_SLOTS} 个：要住满`, why: `住满 ${WAVE_SLOTS} 个是 ${at(16).gbps} GB/s，比派 4 个只多 ${percentText(at(16).gbps / at(4).gbps - 1)}：在路上的读够了，再多住也快不了多少。` },
  { label: '我不确定', why: '不确定也没关系，下面是 2-6 关参考记录里的实测带宽。' },
]

const checkpoint = [
  {
    q: '一个 kernel 每组 128 个线程（4 个 wave），每组要 40 KB LDS，每个 lane 用 32 个 VGPR。RDNA4、WGP 模式下，一条 SIMD 平均最多住几个 wave？',
    options: [
      { label: `${WAVE_SLOTS} 个：VGPR 和 wave 槽都够`, why: `32 个 VGPR 分到 ${allocOf(32)} 个，一条 SIMD 放得下 ${VGPRS_PER_SIMD / allocOf(32)} 个，wave 槽也够；可 LDS 先不够了：一个 WGP ${LDS_KB} KB 只放得下 3 组。` },
      { label: '3 个：一个 WGP 放得下 3 组，12 个 wave 分到 4 条 SIMD', correct: true, why: `40 KB 按 1 KB 一块是 40 块，${LDS_KB} KB 放得下 3 组，剩下 8 KB 是零头。3 组 × 4 个 wave = 12 个，平均每条 SIMD ${occupancyOf({ vgpr: 32, wavesPerGroup: 4, lds: 40 * 1024 }).waves} 个。` },
      { label: '12 个', why: '12 是一个 WGP 一共住的 wave，要分到 4 条 SIMD 上，每条平均 3 个。' },
    ],
  },
  {
    q: '一个 HIP kernel 总是按每组 64 个线程启动，没写 launch bounds。汇编里 VGPR 正好 192 个，还有 scratch。给它写上 __launch_bounds__(64) 会怎样？',
    options: [
      { label: '没变化：launch bounds 只管启动时检查', why: '它也告诉编译器一组最多几个线程：64 个线程只有 2 个 wave，每条 SIMD 只要住得下 1 个，预算从 192 涨到 256。' },
      { label: '预算涨到 256，可能就不用 scratch 了；以后按每组 128 个线程启动会出错', correct: true, why: `一组最多 2 个 wave，预算到了一个 wave 的上限 ${hipBudget([64])}。写上了就得守：每组比 64 多，HIP 启动时报错。要的比 256 还多，照样溢出。` },
      { label: '预算变成 64 个：括号里写的是寄存器个数', why: '第一个数是每组最多几个线程，不是寄存器个数；第二个数（可选）是每条 SIMD 至少住几个 wave。' },
    ],
  },
  {
    q: 'kernel A 每个 lane 同时有 16 字节的读在路上，一条 SIMD 住 16 个 wave；kernel B 每个 lane 有 128 字节在路上，VGPR 用得多，一条 SIMD 只住 2 个。两个都只是读、加、写。谁更可能先把显存带宽用满？',
    options: [
      { label: 'A：占用率高', why: 'A 的 wave 多，每个却只有 16 字节在路上：$16 \\times 32 \\times 16 \\text{ 字节} = 8 \\text{ KB}$，和 B 一样多。' },
      { label: 'B：每个 wave 读得多', why: 'B 每个 wave 读得多，却只住 2 个：$2 \\times 32 \\times 128 \\text{ 字节} = 8 \\text{ KB}$，和 A 一样多。' },
      { label: '差不多：一条 SIMD 同时在路上的读一样多', correct: true, why: '两个都是 8 KB。探索三的实测里，在路上的读一样多，带宽就差不多；多住 wave 只是凑出在路上的读的一种办法。' },
    ],
  },
]
</script>

# 3-4 占用率与寄存器压力

<div class="tr4-hello">
  <Mascot class="tr4-hello__art" :size="64" />
  <p class="tr4-hello__line">{{ READ_ISA.code }} 让 wave 读得更多。读得越多，寄存器越多，这一关算这笔账。</p>
</div>

一条 SIMD 上同时住着好几个 wave：一个在等数据，别的接着算（{{ LATENCY.code }} 关）。住得下几个，叫[占用率](/handbook/#occupancy)，由三样资源决定：每个 wave 的 [VGPR](/handbook/#vgpr)、每组的 [LDS](/handbook/#lds)、SIMD 上的 [wave 槽](/handbook/#wave-slot)。

寄存器用多了，住的 wave 就少；再多，放不下的值就存进显存，叫[寄存器溢出](/handbook/#register-spill)。这一关把三件事算清楚：占用率按 RDNA4 的规则算，溢出看编译器写的汇编，派几个 wave 才够看实测。

占用率的算法两条路线一样。控制寄存器的手段不一样：HIP 写 [launch bounds](/handbook/#launch-bounds)，Triton 调 `num_warps`、`num_stages` 和块大小。下文的「ISA x 节」都指 <a :href="ISA">RDNA4 指令集手册</a>。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 七个长度都算对；★2 用 `hg.occupancy` 读 mine 的汇编，没有 scratch；★3 计时，和同一张卡上一圈只读一个的 add 比。比的都是同一张卡、同一个编译器编出的版本。

</Mission>

## 热身：寄存器不够用了

{{ READ_ISA.code }} 关的挑战让一个 wave 一圈读得更多。读回来的数要先放进寄存器，等齐了再加。heavy 把这条路走到头：每个线程一圈要放进寄存器的数，比编译器肯给一个 wave 的还多。

<Predict :stage="S" id="tr4-p-spill" question="kernel 要的寄存器，比编译器肯给一个 wave 的还多。编译、运行时会怎样？" :options="pSpill">

探索二换着配置看编译器怎么办：用了 scratch 的那几份，就是这种情况。

</Predict>

## 探索一：一条 SIMD 住得下几个 wave

一个 wave 先要分到资源，才住得进 SIMD：自己的 VGPR、一个 wave 槽，它那一组还要分到 LDS（ISA 2.3、3.3 节）。三样各算一遍能住几个，最少的那个就是占用率。这一关说的占用率是理论值，最多住几个；真住几个，还要看派了多少（探索三）。

VGPR 和 LDS 都按块分。{{ BOOK.name }} 每条 SIMD 有 {{ VGPRS_PER_SIMD }} 个 VGPR（wave32 下每个 lane 一份，{{ MICRO.code }} 关的剖面图），按 {{ VGPR_GRANULE }} 个一块分给每个 wave（ISA 3.3.2.1 节），用 1 个也占一块。LDS 每个 WGP {{ LDS_KB }} KB，按 1 KB 一块分给每组（ISA 3.3.5 节）。wave 槽每条 SIMD {{ WAVE_SLOTS }} 个，一个 wave 占一个。

<Predict :stage="S" id="tr4-p-vgpr" question="每个 lane 用 100 个 VGPR，不要 LDS。一条 SIMD 最多住几个 wave？" :options="pVgpr">

下面的计算器默认就是这个数。

</Predict>

<OccupancyCalc />

三样里最少的那样卡住占用率。VGPR 要省过一块的边界，才多住得下；LDS 按组分，一组的 wave 越少，同样的 LDS 让一条 SIMD 住得越少。

资源还按整组分：一组的 wave 要一起住进同一个 WGP，一起分资源、一起还（ISA 2.3 节；GPUOpen 的<a :href="GPUOPEN">《Occupancy explained》</a>）。一组 8 个 wave、每条 SIMD 的 VGPR 只够 5 个时，4 条 SIMD 一共 20 个位置只放得下 2 组，平均每条 4 个。

<RouteBlock route="hip">

**汇编里写着什么**：`hg.occupancy` 读 hipcc 编出的汇编。元数据里 `.vgpr_count` 是每个 lane 用了几个 VGPR，`.group_segment_fixed_size` 是编译时定下的 LDS，`.private_segment_fixed_size` 是每个 lane 的 scratch 字节；kernel 后面的注释 `; Occupancy: N` 是编译器自己算的占用率。字段的意思见 <a :href="LLVM_AMDGPU">LLVM 的 AMDGPU 后端文档</a>。

**一组几个 wave**：`%%hip` kernel 不写 `block=` 时每组 {{ HIP_BLOCK }} 个线程，{{ HIP_WAVES_PER_GROUP }} 个 wave，`hg.occupancy` 也按它算；启动时换了 block，就给 `hg.occupancy` 写同样的 `block=`。启动时给的动态 LDS 编译器看不到，`hg.occupancy(…, lds=…)` 替它加上。

</RouteBlock>
<RouteBlock route="triton">

**汇编里写着什么**：启动 kernel 时返回的、编好的 kernel 里，`compiled.asm["amdgcn"]` 是同一种汇编，元数据和 `; Occupancy: N` 注释都在；`compiled.metadata.shared` 是 Triton 自己要的 LDS。`hg.occupancy` 读的就是这几样。

**一组几个 wave**：一个 program 就是一组，有 `num_warps` 个 wave。把计算器的「每组几个 wave」选成 1，就是 `num_warps = 1`：每组同样要 48 KB LDS，一条 SIMD 只住得下 {{ occupancyOf({ vgpr: 8, wavesPerGroup: 1, lds: 48 * 1024 }).waves }} 个。这一关的 kernel 都不要 LDS，Notebook 用 `lds=` 假装每组多要一些。

</RouteBlock>

编译器在汇编里写的占用率，VGPR 那一项只看一条 SIMD 放得下几个，不按整组凑，有时比按整组算的多一个；Notebook 里 `hg.occupancy` 打印的就是它（原理那一段细说）。

## 探索二：寄存器多了会怎样

一个 wave 最多 {{ MAX_VGPRS }} 个 VGPR（ISA 3.3.2.1 节），编译器给的预算往往更少：它要保证按每组线程数上限算，整组都能一起住进同一个 WGP。要的比预算多，编译器不报错，把放不下的值存进 scratch，用的时候再读回来（ISA 3.3.6 节）。

<RouteBlock route="hip">

**换配置**：$C$ 是每个线程一圈先读进寄存器的 `a`、`b` 各几个。hipcc 不知道每组会派多少线程，按最多 {{ THREADS_PER_GROUP }} 个算（<a :href="HIP_BOUNDS_DOC">HIP 文档 <code>\_\_launch_bounds\_\_</code> 一节</a>）：{{ THREADS_PER_GROUP / LANES }} 个 wave 分到 {{ SIMDS_PER_WGP }} 条 SIMD，每条要住得下 {{ HIP_DEFAULT_PER_SIMD }} 个，预算是 ${{ VGPRS_PER_SIMD }} / {{ HIP_DEFAULT_PER_SIMD }} = {{ HIP_DEFAULT_BUDGET }}$ 个。写上 `__launch_bounds__(256)`，一组最多 {{ HIP_WAVES_PER_GROUP }} 个 wave，预算涨到 {{ hipBudget([256]) }}；第二个数要求每条 SIMD 至少住几个 wave，`(256, 12)` 把预算压到 {{ hipBudget([256, 12]) }}。

<RegisterBudget route="hip" />

**看哪几份**：$C = 48$ 起，不写 launch bounds 就用满 {{ HIP_DEFAULT_BUDGET }} 个，开始溢出（$C = 48$ 每个 lane {{ C48.scratch }} 字节，$C = 64$ 是 {{ HEAVY_HIP.scratch }} 字节）。同一个 $C$ 写上 `__launch_bounds__(256)` 可能就放得下了，代价是每个 wave 占得多、住得少。`(256, 12)` 住得最多，scratch 也最多。

</RouteBlock>
<RouteBlock route="triton">

**换配置**：一个 program 一组，Triton 的 AMD 后端照 `num_warps` 告诉编译器一组最多几个线程（元数据 `max_flat_workgroup_size`）。`num_warps` 不超过 8 时，每条 SIMD 最多分到这一组的 2 个 wave，预算就是一个 wave 的上限 {{ tritonBudget(1) }}。`BLOCK` 和 `num_warps` 一起定每个 lane 一圈读几个数：$\frac{\mathrm{BLOCK}}{32 \times \mathrm{num\_warps}}$。`num_stages` 写在 `tl.range` 里，把循环分成几级流水，最多同时有 `num_stages` 圈在路上（<a :href="TRITON_RANGE">Triton 文档</a>），先读回来的数也要放在寄存器里。

<RegisterBudget route="triton" />

**看哪几份**：`num_warps = 1` 时，`BLOCK = 8192` 用满 {{ HEAVY_TRI.vgpr }} 个、开始溢出；`BLOCK` 不变，`num_warps` 加倍，每个 lane 读的数减半。`num_stages` 每加一级，VGPR 都涨：`BLOCK = 1024`、`num_warps = 1` 时是 {{ STAGED.map((r) => r.vgpr).join('、') }} 个，到 4 级用了 scratch；每个 lane 在路上的读到 3 级才变多（{{ STAGED.map((r) => r.inflight).join('、') }} 字节）。启动参数里的 `num_stages` 不管这个循环：文档写着它只给传给 `tl.dot` 的数据读取做流水。

</RouteBlock>

溢出要付两份代价。scratch 的读写走访存那条路，比读寄存器慢得多，GPUOpen 那篇文章的最后一节专门提醒看 kernel 有没有溢出。放不下的值要先存、再读，读回来之前得等，在路上的读也少了：HIP 版的 heavy 每个 lane 只有 {{ HEAVY_HIP.inflight }} 字节在路上，比放得下的 $C = 32$（{{ C32.inflight }} 字节）还少；`(256, 12)` 那一份只剩 {{ TIGHT_HIP.inflight }} 字节。scratch_load 也记在 LOADcnt 上（ISA 5.7.1 节）。

## 探索三：派几个 wave 才够

占用率是最多住几个，真住几个看派了多少：组数乘每组的 wave，平均分到每条 SIMD。派的不超过占用率时，派的都住得下。

每个 wave 一圈有多少字节的读在路上，{{ READ_ISA.code }} 关从汇编里数过。一条 SIMD 同时在路上的读：

$$\text{在路上的读} = \text{住着的 wave} \times 32 \times \text{每个 lane 在路上的读}$$

<Predict :stage="S" id="tr4-p-enough" question="2-6 的 add_loop 一圈读 1 + 1 个数，每个 lane 只有 8 字节在路上。每条 SIMD 平均派几个 wave，带宽才到它最快那一档的九成？" :options="pEnough">

下面是 2-6 关参考记录里的实测带宽，可以换横轴看。

</Predict>

<RouteBlock route="hip">

**参考记录**：组数 64（等于 CU 数），每组 64 到 1024 个线程，平均每条 SIMD 派 1 到 16 个 wave。add_loop 是 2-6 挑战的参考解；add_pair 是练习 3，一圈先把两处的 2 + 2 个数读进来再写。

<ResidencyChart route="hip" />

**怎么派**：Notebook 里 `hg.residency` 每组一个 wave（`block=32`），组数是 SIMD 数的 $k$ 倍，$k$ 取 1 到 16；比的是 $C = 1$ 和 $C = 16$ 的 add_batch。

</RouteBlock>
<RouteBlock route="triton">

**参考记录**：2-6 的练习 1，program 数是 CU 数的 1、2、8 倍；挑了三种 `BLOCK`、`num_warps`，每个 lane 一圈读 1 + 1、4 + 4、32 + 32 个。`num_warps = 1`、program 数 64 时一共 64 个 wave，平均每条 SIMD 0.5 个。

<ResidencyChart route="triton" />

**怎么派**：Notebook 里 `hg.residency` 每个 program 一个 wave（`num_warps = 1`），program 数是 SIMD 数的 $k$ 倍，$k$ 取 1 到 16；比的是 `BLOCK = 32` 和 `BLOCK = 512`。

</RouteBlock>

换成「在路上的读」，几条线叠在了一起：带宽看的是同时在路上的字节，多派 wave 和让每个 wave 多读都能凑出来。在路上的读够了，再多住也快不了多少，占用率不必追满。heavy 想走第二条路，可读得太多，寄存器放不下了。

<RouteBlock route="hip">

**这一关的参考记录**：Notebook 里 `hg.residency` 比的两个 add_batch（$n = 2^{24}$）。$C = 1$ 每条 SIMD 派 1 个只有 {{ HR.hip.c1[0] }} GB/s，派到 {{ HR.hip.c1Enough }} 个（{{ HR.hip.c1At }} GB/s）才到它最快那一档的九成。$C = 16$ 派 1 个就有 {{ HR.hip.c16[0] }} GB/s；派到 4 个以上反而降到 {{ HR.hip.c16Low }}–{{ HR.hip.c16High }} GB/s：住满不一定更快。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：Notebook 里 `hg.residency` 比的两个 add_batch（$n = 2^{24}$）。`BLOCK = 32` 每条 SIMD 派 1 个只有 {{ HR.triton.b32[0] }} GB/s，派到 {{ HR.triton.b32Enough }} 个（{{ HR.triton.b32At }} GB/s）才到它最快那一档的九成。`BLOCK = 512` 从派 1 个到派 16 个，一直在 {{ HR.triton.b512Low }}–{{ HR.triton.b512High }} GB/s。

</RouteBlock>

## 原理：wave 槽、寄存器溢出和 launch bounds

三个词各管一处：wave 槽是一条 SIMD 上的位置，寄存器溢出是 VGPR 不够时编译器的退路，launch bounds 是 HIP 告诉编译器预算的办法。

<ConceptCard term="wave-slot" code="16 / SIMD">

RDNA 2、RDNA 3 每条 SIMD {{ WAVE_SLOTS }} 个（<a :href="GPUOPEN">GPUOpen</a>）。RDNA4 的指令集手册没写这个数；LLVM 的 AMDGPU 后端从 gfx10.3 起都按 {{ WAVE_SLOTS }} 个算（<a :href="LLVM_WAVES">getMaxWavesPerEU</a>）。参考机器（{{ REF.name }}，{{ REF.params.gfx.value }}）上 rocminfo 报每个 CU {{ ROCMINFO.simdsPerCu }} 条 SIMD、最多 {{ ROCMINFO.maxWavesPerCu }} 个 wave，合每条 {{ WAVE_SLOTS }} 个。

</ConceptCard>

<ConceptCard term="register-spill" code="scratch_store_b32 / scratch_load_b32">

scratch 是 wave 启动时分给它的一块显存，每个 lane 一份（ISA 3.3.6 节）。元数据的 `private_segment_fixed_size` 是每个 lane 用了几个字节，`vgpr_spill_count` 是溢出了几个 VGPR。`hg.occupancy` 把它们和 scratch_ 指令的条数一起打印：scratch 不是 0，就是有值没放下。

</ConceptCard>

HIP 路线还有一个词：

<ConceptCard term="launch-bounds" code="__launch_bounds__(256, 12)">

写在 `__global__ void` 和 kernel 名字中间。第一个数保证每组最多几个线程，启动时每组比它多，HIP 报错；第二个数可选，是每条 SIMD 至少要同时住几个 wave，编译器按它压预算（<a :href="HIP_BOUNDS_DOC">HIP 文档</a>）。不写时，按这张卡每组最多的 {{ THREADS_PER_GROUP }} 个线程算。

</ConceptCard>

<DeepDive title="按整组住：编译器写的数为什么有时多一个">

- GPUOpen 的<a :href="GPUOPEN">《Occupancy explained》</a>：计算 kernel 的一组，资源要一起分、一起还，VGPR、LDS 都要够整组用；所以有一类占用率限制叫「Limited by Thread Group Size」。
- 编译器在汇编里写的 `; Occupancy`，VGPR 那一项是 $\frac{ {{ VGPRS_PER_SIMD }} }{\text{分到的个数}}$，不按整组凑（LLVM 的 AMDGPU 后端）。一组的 wave 少时两种算法一样；一组 8 个 wave、每条 SIMD 放得下的个数是单数时，就差出来了。
- 样例里 $C = 64$ 写上 `__launch_bounds__(256)`：每个 lane {{ FIX_HIP.vgpr }} 个，按块分到 {{ FIX_HIP_OCC.alloc }} 个，一条 SIMD 放得下 {{ FIX_HIP_OCC.vgprWaves }} 个，编译器写的是 {{ FIX_HIP.compiler }}；按每组 8 个 wave 整组算，4 条 SIMD 的 {{ SIMDS_PER_WGP * FIX_HIP_OCC.vgprWaves }} 个位置只放得下 {{ FIX_HIP_OCC.groups.vgpr }} 组，平均每条 {{ FIX_HIP_OCC.waves }} 个。
- 这一页的计算器和探索二都按整组算；Notebook 里的 `hg.occupancy` 取的是编译器的数，所以这一份它会打印 {{ FIX_HIP.compiler }}。

</DeepDive>

<DeepDive title="预算怎么来的：从一组最多几个线程倒推">

- 编译器要保证按每组线程数上限算，整组都能一起住下：这一组的 wave 分到 4 条 SIMD，每条要住得下 $\lceil \text{wave 数} / 4 \rceil$ 个；launch bounds 的第二个数再要求每条至少住几个。预算是 $\frac{ {{ VGPRS_PER_SIMD }} }{\text{要住的个数}}$，往下取到 {{ VGPR_GRANULE }} 的倍数，最多 {{ MAX_VGPRS }} 个（LLVM 的 <a :href="LLVM_BUDGET">getMaxNumVGPRs</a>）。
- HIP 不写 launch bounds：每组最多 {{ THREADS_PER_GROUP }} 个线程，每条 SIMD {{ HIP_DEFAULT_PER_SIMD }} 个，预算 {{ HIP_DEFAULT_BUDGET }}。`__launch_bounds__(256, 12)`：${{ VGPRS_PER_SIMD }} / 12 = 128$，往下取到 {{ hipBudget([256, 12]) }}。
- 样例里用了 scratch 的每一份，VGPR 都正好等于这样算出的预算：编译器先用满预算，再往 scratch 里放。
- 一个 wave 用满 {{ MAX_VGPRS }} 个时，按 {{ VGPR_GRANULE }} 个一块要分到 {{ allocOf(MAX_VGPRS) }} 个，一条 SIMD 只放得下 {{ Math.floor(VGPRS_PER_SIMD / allocOf(MAX_VGPRS)) }} 个。

</DeepDive>

<DeepDive title="LDS 的两种模式、SGPR 和动态 VGPR">

- WGP 模式下，一组的 LDS 可以放在 WGP 的 {{ LDS_KB }} KB 里任何地方，这一组的 wave 能分到 {{ SIMDS_PER_WGP }} 条 SIMD；CU 模式下，LDS 分成两半，一组的 wave 只住在一个 CU 的 {{ SIMDS_PER_WGP / 2 }} 条 SIMD 上（ISA 2.3、3.3.5 节）。{{ ALL_WGP ? '这一关编出的每一份 kernel 都是 WGP 模式（元数据 workgroup_processor_mode: 1）。' : '' }}
- SGPR 不算：RDNA 给每个 wave 固定分 {{ SGPRS_PER_WAVE }} 个（ISA 3.3.1.1 节），总是够；GPUOpen 那篇文章也这样写。
- 一个 WGP 最多住 {{ GROUPS_PER_WGP }} 组，只有一个 wave 的组不受这个限制（ISA 2.3 节）。一组两个 wave 以上时，{{ GROUPS_PER_WGP }} 组已经住满 {{ WAVE_SLOTS }} × {{ SIMDS_PER_WGP }} 个 wave 槽，卡不住。
- RDNA4 还有一种动态分配 VGPR 的模式：计算 kernel 可以按 dynamic VGPR 模式启动，跑的时候用 `s_alloc_vgpr` 要、还 VGPR（ISA 3.3.3 节）；AMD 在 <a :href="HC2025">Hot Chips 2025 的报告</a>第 10 页说它让 RDNA 4 能多住 wave。{{ DYNAMIC_VGPR ? '' : '这一关编出的 kernel 汇编里都没有 s_alloc_vgpr，按元数据的 vgpr_count 一开始就分好，这一页的算法只管这一种。' }}

</DeepDive>

<DeepDive title="编译样例从哪来">

- 探索二和挑战的 VGPR、scratch、编译器写的占用率、每个 lane 在路上的读：Notebook 里的 add_batch 换了配置，在参考机器上照 `hg.occupancy` 的做法编成 {{ ARCH }} 的汇编，用 hello_gpu 同一份代码读出来（`scripts/course/occupancy-samples.py`，{{ SAMPLE_DATE }}）。HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，和这一关参考记录里 `hg.occupancy` 用的是同一个编译器。
- 探索三每个 lane 在路上的读，是把 2-6 参考运行里那几段源码（档案条目里的单元）同样编出来数的。
- 编译这一步不要 GPU，算的是汇编里写的数，不是测的。换个 ROCm、Triton 版本，VGPR 个数和会不会溢出可能不一样；在你的卡上，以 Notebook 里 `hg.occupancy` 打印的为准。
- 「在路上的读」按 {{ READ_ISA.code }} 关的数法，照写下的顺序数一遍：一个 wave 最多同时记 {{ LOADCNT_MAX }} 条读（LOADcnt 是 6 位，ISA 5.7.1 节），汇编里写得再多，同时在路上的也不超过这个数。

</DeepDive>

## 挑战：给 heavy 松绑

挑战在实验室 Notebook 里做：heavy 每个线程一圈读得太多，寄存器放不下了。先看它的资源和耗时，再改配置，让寄存器放得下、速度也回来。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '寄存器放得下', '速度回来']" unordered note="">
<template #star1>

- **怎么查**：七个长度加护栏校验。

</template>
<template #star2>

- **看哪里**：`hg.occupancy` 读 mine 的汇编，VGPR 和要的一样多，没有 scratch。

</template>
<template #star3>

- **看哪里**：`hg.compare` 的「相对 add」那一列，mine 不小于 0.9 就拿到。

</template>
</StarGoals>

<RouteBlock route="hip">

**heavy 放不下**：$C = 64$，每个线程一圈读 64 个 `a`、64 个 `b`。参考机器上编的样例里，不写 launch bounds 时，编译器用满 {{ HEAVY_HIP.vgpr }} 个 VGPR，每个 lane 另存 {{ HEAVY_HIP.scratch }} 字节 scratch，汇编里 {{ HEAVY_HIP.scratchOps }} 条 scratch_ 指令。头几条是这样的：

<pre class="tr4-asm"><code>{{ HIP_SPILL }}</code></pre>

**给 heavy 松绑**：改 mine 里标了 TODO 的那一行：把 $C$ 改小，或者写上 `__launch_bounds__(256)`，或者两样都改。样例里 $C = 64$ 写上 `__launch_bounds__(256)`，用 {{ FIX_HIP.vgpr }} 个 VGPR、不用 scratch，每组 8 个 wave 时一条 SIMD 平均住 {{ FIX_HIP_OCC.waves }} 个。挑战按每组 256 个线程启动，launch bounds 的第一个数不能比 256 小。

**拿证据**：`hg.occupancy(mine)` 的 scratch 那一行写着「没有」，是 ★2；`hg.compare` 的「相对 add」那一列，mine 不小于 0.9，是 ★3。

</RouteBlock>
<RouteBlock route="triton">

**heavy 放不下**：`BLOCK = 8192`、`num_warps = 1`，每个 lane 一圈读 256 个 `a`、256 个 `b`。参考机器上编的样例里，编译器用满 {{ HEAVY_TRI.vgpr }} 个 VGPR，每个 lane 另存 {{ HEAVY_TRI.scratch }} 字节 scratch，汇编里 {{ HEAVY_TRI.scratchOps }} 条 scratch_ 指令。头几条是这样的：

<pre class="tr4-asm"><code>{{ TRITON_SPILL }}</code></pre>

**给 heavy 松绑**：改 mine 的 `BLOCK`、`num_warps`、`num_stages`，program 数不用改。样例里 `num_warps` 改成 4，同样 8192 个数分给 4 个 wave，每个 lane 读 64 + 64 个，只用 {{ FIX_TRI.vgpr }} 个 VGPR；改成 2 用 {{ TWO_TRI.vgpr }} 个，也不用 scratch。

**拿证据**：`hg.occupancy(mine(x, y, out))` 的 scratch 那一行写着「没有」，是 ★2；`hg.compare` 的「相对 add」那一列，mine 不小于 0.9，是 ★3。

</RouteBlock>

放得下了却还慢，回去看探索三：住的 wave 少，每个 wave 在路上的读也少，一条 SIMD 在路上的读就不够。

<RouteBlock route="hip">

**这一关的参考记录**：用和挑战一样的启动配置，heavy 的速度是 add 的 {{ speedText(HERE.hip.slow.add, HERE.hip.slow.heavy) }}；参考解把 $C$ 改成 16，是 {{ speedText(HERE.hip.mine.add, HERE.hip.mine.mine) }}，三颗星。参考运行末尾另把几种松绑方案和 add、heavy 放在同一张表里计时：$C = 64$ 写上 `__launch_bounds__(256)` 是 {{ HIP_FIX.bounds }}，$C$ 改成 32、16、8 是 {{ HIP_FIX.c32 }}、{{ HIP_FIX.c16 }}、{{ HIP_FIX.c8 }}（同一张表里 heavy 是 {{ HIP_FIX.heavy }}）。这几种都不用 scratch，都过了九成。

</RouteBlock>
<RouteBlock route="triton">

**这一关的参考记录**：用和挑战一样的启动配置，heavy 的速度是 add 的 {{ speedText(HERE.triton.slow.add, HERE.triton.slow.heavy) }}；参考解把 `num_warps` 改成 4，是 {{ speedText(HERE.triton.mine.add, HERE.triton.mine.mine) }}，三颗星。参考运行末尾另把几种松绑方案和 add、heavy 放在同一张表里计时：`BLOCK` 还是 8192，`num_warps` 改成 2、4、8 是 {{ TRITON_FIX.w2 }}、{{ TRITON_FIX.w4 }}、{{ TRITON_FIX.w8 }}；`num_warps` 还是 1，`BLOCK` 改成 1024、512 是 {{ TRITON_FIX.b1024 }}、{{ TRITON_FIX.b512 }}（同一张表里 heavy 是 {{ TRITON_FIX.heavy }}）。这几种都不用 scratch，都过了九成。

</RouteBlock>

<LabCard />

## 你现在能……

- 按 VGPR、LDS、wave 槽三样资源算出一条 SIMD 最多住几个 wave，说出卡在哪一样，知道资源按整组分
- 从汇编里认出寄存器溢出（scratch 字节、scratch_ 指令），用 launch bounds（HIP）或 `num_warps`、`BLOCK`、`num_stages`（Triton）把寄存器控制在预算里
- 用 $\text{在路上的读} = \text{住着的 wave} \times 32 \times \text{每个 lane 在路上的读}$ 判断派几个 wave 才够，不为占用率追求住满

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的 kernel 都不真用 LDS。下一关让一组的线程真的合用 LDS，看 bank 冲突怎样把访问串成好几轮；一次读多个元素，是让每个 lane 在路上的读变多的另一条路。

- 回到基础：[{{ LATENCY.code }}「{{ LATENCY.title }}」](/novice/latency-hiding/)用模拟器讲多住几个 wave 怎样盖住等待；[{{ ROUTE.code }}「{{ ROUTE.title }}」](/forge/route-advanced/)讲组数定死时每组该多大。
- 深入一层：GPUOpen 的<a :href="GPUOPEN">《Occupancy explained》</a>（理论占用率、实测占用率、溢出）；<a :href="ISA">RDNA4 指令集手册</a> 2.3 节（work-group）、3.3 节（VGPR、动态 VGPR、LDS、scratch）、5.7 节（计数器）；<a :href="HIP_BOUNDS_DOC">HIP 文档的 <code>\_\_launch_bounds\_\_</code> 一节</a>；LLVM 的 AMDGPU 后端（<a :href="LLVM_BUDGET">getMaxNumVGPRs</a>、<a :href="LLVM_WAVES">getMaxWavesPerEU</a>）。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-occupancy/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索三末尾 hg.residency 的带宽，挑战里 heavy、mine 和几种松绑方案的耗时。探索二和挑战的编译样例是在参考机器上用同一个编译器（{{ TOOLS.hip }}）编的，VGPR、scratch、编译器写的占用率和这条记录里 hg.occupancy 打印的一样。占用率计算器按 ISA 的规则和 hardware.json 的参数算，不是测的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-occupancy/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：同上，编译样例用 {{ TOOLS.triton }}。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/hip-rx-9070-xt-2026-12-23">探索三的图和先猜三：{{ ROUTE.code }} 关在 {{ REF.name }} 上的参考记录，HIP 版见这一条，Triton 版见下一条；wave 槽 {{ WAVE_SLOTS }} 个也出自这一条里 rocminfo 的输出。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/triton-rx-9070-xt-2026-12-23">{{ ROUTE.code }} 关 Triton 路线的参考记录：练习 1 里 program 数是 CU 数的 1、2、8 倍时，<code>BLOCK = 128</code>（<code>num_warps</code> 是 1、4）和 <code>BLOCK = 1024</code>（<code>num_warps</code> 是 1）的耗时和带宽。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-3 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr4-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr4-hello__art {
  flex: none;
}

.tr4-hello__line {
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
.hg-shell.is-plain .tr4-hello__art {
  display: none;
}

.hg-shell.is-plain .tr4-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}

/* heavy 的 scratch 指令：样例里抽出来的几行，同代码块的底色和字体，长行在窄屏上折行。 */
.tr4-asm {
  margin: 12px 0;
  padding: 12px 16px;
  overflow-x: auto;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.tr4-asm code {
  padding: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
</style>

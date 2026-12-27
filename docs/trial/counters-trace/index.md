---
layout: stage
stage: trial-counters-trace
newTerms: [hardware-counter, thread-trace, performance-level]
evidence: mixed
description: 计时只说一个 kernel 慢，不说慢在哪。这一关用 ROCm 的 rocprofv3 拿两样证据：硬件计数器数一次启动里发生了多少事，读数先和能算出来的数核对；指令追踪看一个 wave 的周期花在哪几条指令上。再加上计时，三样证据指向同一处，才算证明了它慢在访存还是慢在算。
---

<script setup>
import { withBase } from 'vitepress'
import { data as archive } from '@course/labArchive.data.ts'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES, PENDING, formatParam } from '@course/hardware.ts'
import CounterBoard from './scenes/CounterBoard.vue'
import TraceBrowser from './scenes/TraceBrowser.vue'
import ExecCount from './scenes/ExecCount.vue'
import {
  ASM_ARCH, ASM_TOOL, COUNTERS, HERE, RUN, SAMPLE_DATE, STAGE_ID, TRACE,
  asmOf, countKind, cyclesText, loopSpan, median, percent, runsAt, summarize,
} from './trace.ts'

const S = STAGE_ID
const GOAL = '用计数器和指令追踪给一个慢 kernel 定罪；改一行以后，拿同样的证据证明改对了。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const MICRO = stageById('trial-rdna4-microarch')
const YOUR_GPU = stageById('forge-your-gpu')
const FIRST = stageById('forge-first-real-kernel')
const ROOF = stageById('forge-roofline')
const BEHIND = stageById('forge-behind-pytorch')
const AGENT_TOOLS = stageById('forge-agent-tools')
const COALESCING = stageById('novice-coalescing')

// 一手资料：AMD 的 ROCprofiler-SDK 文档、ROCm 10.0 的计数器定义、RDNA4 指令集手册。
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const SDK = 'https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/'
const PERF_DOC = `${SDK}how-to/using-rocprofv3.html#gpu-performance-level`
const ATT_DOC = `${SDK}how-to/using-thread-trace.html`
const COMPARE_DOC = `${SDK}what-is-rocprofiler-sdk.html#glance-att-comparison`
const COUNTER_DEFS = 'https://github.com/ROCm/rocm-systems/blob/release/therock-10.0/projects/rocprofiler-sdk/source/share/rocprofiler-sdk/config.yaml'

// 实测：这一关的参考运行（实验档案馆 RUN.entry；trace.ts、samples.json），正文里的读数和周期都从这里算。
const RUN_HREF = withBase(archiveHref(RUN.entry))
const { n: N, wave: WAVE } = RUN.launch
const INPUT_MIB = (8 * N) / 2 ** 20
const RUN_WAVES = median(COUNTERS.find((c) => c.counter === 'SQ_WAVES_sum').values)
const trace = summarize(TRACE.rows)
const rowOf = (op) => trace.rows.find((r) => r.op.startsWith(op))
const WAIT = rowOf('s_wait_loadcnt')
const END = rowOf('s_endpgm')
const LOADS = trace.rows.filter((r) => r.op.startsWith('global_load'))
const STORE = rowOf('global_store')
const ADD = rowOf('v_add_f32')
const ADD_WAITING = percent(trace.byKind.find(([kind]) => kind === '等访存')[1] / trace.cycles)

// Notebook 里 vector_add、poly、chunks 在参考机器上编出的汇编，执行几条按汇编里的循环算。
const poly = asmOf('poly')
const chunks = asmOf('chunks')
const addAsm = asmOf('vector_add')
const POLY_VALU = countKind(poly.rows, runsAt(poly.rows, poly.trips), '向量运算')
const polyLoop = loopSpan(poly.rows)
const POLY_LOOP_VALU = poly.rows.slice(polyLoop.first, polyLoop.last + 1).filter((r) => r.kind === '向量运算').length
const ADD_VALU = countKind(addAsm.rows, runsAt(addAsm.rows, 1), '向量运算').executed
const VALU_TIMES = Math.round(POLY_VALU.executed / ADD_VALU)

// 实测：2-4 关的参考记录（实验档案馆），同样 2²⁴ 个数的加法和这张卡的峰值；poly 最快多久是拿它推算的。
const ROOF_ENTRY = 'forge-roofline/shared-rx-9070-xt-2026-12-23'
const roof = archive.entries.find((e) => e.id === ROOF_ENTRY)
const ROOF_HREF = withBase(archiveHref(ROOF_ENTRY))
const REF = HARDWARE_DEVICES['rx-9070-xt']
const H = HERE
const POLY_SLOWER = (H.heavy.poly / H.heavy.vector_add).toFixed(1)
const POLY_FLOP = 2 * 1024 * 2 ** 24
const POLY_INTENSITY = Math.round((2 * 1024) / 12)
const ADD_MS = roof ? roof.metrics.add_ms.toFixed(3) : PENDING
const PEAK_TFLOPS = roof ? roof.metrics.peak_tflops.toFixed(2) : PENDING
const RIDGE = roof ? roof.metrics.ridge.toFixed(1) : PENDING
const polyMs = roof ? (POLY_FLOP / (roof.metrics.peak_tflops * 1e12)) * 1e3 : 0
const POLY_MIN_MS = roof ? polyMs.toFixed(2) : PENDING
const POLY_TIMES = roof ? (polyMs / roof.metrics.add_ms).toFixed(1) : PENDING

const pZero = [
  { label: '`a`、`b` 都在缓存里，不用读显存', why: `\`a\`、\`b\` 一共 ${INPUT_MIB} MiB，比 L2（${formatParam(REF.params.l2Cache)}）和 Infinity Cache（${formatParam(REF.params.infinityCache)}）加起来还大，每次启动至少一大半要从显存读。` },
  { label: 'kernel 没跑起来', why: `同一次采集里 SQ_WAVES_sum 读到 ${RUN_WAVES}，正好是 $${N} / ${WAVE}$（线程数除以 wave 大小）：wave 都发出去了。` },
  { label: '这个计数器没测到，读数不能用', correct: true, why: `kernel 跑了，也读了 ${INPUT_MIB} MiB，读数却是 0。AMD 的文档写着：RDNA3、RDNA4 在 auto 功耗模式下，一部分硬件模块的计数器不计数。` },
  { label: '我不确定', why: '不确定也没关系，下面这张核对表就是那一次采集的全部读数。' },
]

const pWhere = [
  { label: 'global_load_b32：发起读', why: `两条读每个 wave 平均只花 ${cyclesText(LOADS[0].cycles)} 和 ${cyclesText(LOADS[1].cycles)} 个周期：发出去就往下走，不等数据回来。` },
  { label: 's_wait_loadcnt：等读回来', correct: true, why: `每个 wave 平均 ${cyclesText(WAIT.cycles)} 个周期，占 ${percent(WAIT.share)}：两条读发出去以后，wave 停在这里等数据。` },
  { label: 'v_add_f32：加', why: `加法每个 wave 平均只花 ${cyclesText(ADD.cycles)} 个周期。` },
  { label: 'global_store_b32：写', why: `写也是发出去就走，这一条只记 ${cyclesText(STORE.cycles)} 个周期；写什么时候做完，记在最后的 s_endpgm 上（占 ${percent(END.share)}）。` },
  { label: '我不确定', why: '不确定也没关系，下面的查看器把每条指令的周期画成了一根横条。' },
]

const pValu = [
  { label: `${POLY_VALU.written} 条左右：汇编里写了多少，就执行多少`, why: `循环要转 ${poly.trips} 圈：循环里的 ${POLY_LOOP_VALU} 条 v_ 指令，每转一圈都再执行一遍。` },
  { label: '一千出头', correct: true, why: `循环外的 ${POLY_VALU.written - POLY_LOOP_VALU} 条各执行一次，循环里的 ${POLY_LOOP_VALU} 条各执行 ${poly.trips} 次：一共 ${POLY_VALU.executed} 条。` },
  { label: '三万多：32 个 lane 各算一次', why: `计数器数的是指令：一条 v_ 指令 32 个 lane 一起算，只记 1 条。$${POLY_VALU.executed} \\times 32 = ${POLY_VALU.executed * 32}$ 是 lane 上做的运算次数。` },
  { label: '我不确定', why: '不确定也没关系，下面拖动滑块，看一圈圈转下来执行了多少条。' },
]

const pAgent = [
  { label: '照它的结论办：读的一样多，去查 chunks 算了什么', why: 'FETCH_SIZE、TCP_REQ 两边都是 0。kernel 读了几十 MiB，读数却是 0，是没测到；两个没测到的数比不出「一样多」。' },
  { label: '先核对：0 是没测到，这两个计数器不能拿来比；改看指令追踪的访存周期', correct: true, why: `SQ_WAVES_sum 对得上（$${N} / 1024 = ${N / 1024}$），说明工具是通的；FETCH_SIZE、TCP_REQ 不可能是 0。换一样能用的证据：指令追踪里每个 wave 花在访存上的周期，或者在能改功耗模式的机器上重读。` },
  { label: '多读几遍取平均，0 就没了', why: 'auto 功耗模式下，那几个模块的计数器没开时钟，读几遍都是 0。' },
]

const checkpoint = [
  {
    q: '一个 kernel 每组 64 个线程，启动 1000 组。rocprofv3 读到 SQ_WAVES_sum = 1000，你原以为是 wave32。怎么解读？',
    options: [
      { label: '有一半的组没跑：少了 1000 个 wave', why: '真有组没跑，输出就有一半没写，校验过不了。读数正好等于组数，更像每组只有一个 wave。' },
      { label: '这个 kernel 是按 wave64 编的：对照要按实际的 wave 大小算', correct: true, why: 'RDNA4 支持 wave32 和 wave64，用哪种在编译时决定。按 wave64 算，$1000 \\text{ 组} \\times 64 / 64 = 1000$，对得上。对不上时，先查自己算对照用的配置。' },
      { label: '这台机器的计数器坏了，一个也不能用', why: '读数正好是组数的整数倍，说明它在认真数。对不上的是你的对照，不是计数器。' },
    ],
  },
  {
    q: '一个 kernel 一共 8192 个 wave。指令追踪说每个 wave 平均 5000 个周期，GPU 跑在 2.5 GHz。同事算：$\\frac{8192 \\times 5000}{2.5 \\times 10^9} \\approx 0.016$ 秒，也就是 16 ms，说这就是 kernel 的耗时。哪里不对？',
    options: [
      { label: '没错：每个 wave 的周期加起来就是 kernel 的时间', why: 'wave 不是一个接一个跑的：几十个 CU 一起跑，每条 SIMD 上还同时住着好几个 wave。它们的周期叠在一起，加起来远比耗时长。' },
      { label: 'wave 是同时跑的，周期叠在一起；耗时要计时', correct: true, why: '追踪里的周期是一个 wave 从开始到结束，同一时刻别的 wave 也在跑。kernel 多久跑完，只能计时（hg.compare）；追踪回答的是一个 wave 的时间花在哪。' },
      { label: '要再除以追踪到的 wave 数', why: '除完也只是一个 wave 的周期。追踪只看一条 SIMD，看不出整块 GPU 同时跑着多少 wave。' },
    ],
  },
  {
    q: '你改了一个 kernel，耗时从 1.0 ms 降到 0.7 ms。计数器：SQ_INSTS_VALU 每个 wave 少了一半；指令追踪：s_wait_loadcnt 每个 wave 的周期几乎没变。省下的时间主要来自哪？',
    options: [
      { label: '访存：读得少了', why: '等数据的周期几乎没变，说明访存没少等。读得少了，s_wait_loadcnt 的周期会跟着降。' },
      { label: '运算：执行的 v_ 少了一半，等数据的时间没变', correct: true, why: '计数器说活少了，追踪说等的没变，两样都指向运算。再看追踪里 v_ 指令的周期，应该少了一大块。' },
      { label: '说不准：只有计时能说明问题', why: '计时只说快了多少，不说快在哪。计数器和指令追踪就是用来回答「哪里」的。' },
    ],
  },
]
</script>

# 3-3 硬件计数器与指令追踪

<div class="tr3-hello">
  <Mascot class="tr3-hello__art" :size="64" />
  <p class="tr3-hello__line">{{ PREV.code }} 看的是 kernel 打算怎么做。这一关看它在真卡上把时间花在哪。</p>
</div>

计时只告诉你一个 kernel 慢，不告诉你慢在哪。这一关用 ROCm 自带的 [profiler](/handbook/#profiler) rocprofv3 拿两样证据：[硬件计数器](/handbook/#hardware-counter)数一次启动里发生了多少事，[指令追踪](/handbook/#thread-trace)看一个 wave 的周期花在哪几条指令上。

再加上计时，三样证据指向同一处，才算证明了它慢在哪。只拿一样，往往还有别的解释。

两条路线共用这一关：rocprofv3 看的是编好的机器指令，HIP 和 Triton 编出来的是同一种指令（{{ PREV.code }} 关）。Notebook 里被看的 kernel 都用 HIP 写，Triton 路线也要准备好 HIP 编译工具。做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了；没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七个长度是不是都算对；★2 用 `hg.thread_trace` 量每个 wave 花在访存上的周期，和改之前的 chunks 比；★3 计时，和同一张卡上的 vector_add 比。★2 要你的卡能做指令追踪，Notebook 准备那一段的 `hg.check_profiler()` 会告诉你。

</Mission>

## 热身：读数是 0，说明什么

还是 {{ FIRST.code }} 关的 vector add：读 `a`、`b` 两个数组，写 `out`。$n = 2^{24}$ 时，一个数组 64 MiB。

<Predict :stage="S" id="tr3-p-zero" question="rocprofv3 读这个 kernel 的 FETCH_SIZE（从显存读进来多少 KB），3 次启动读到的都是 0。这说明什么？" :options="pZero">

下面的核对表，就是这一关的参考运行在那一次采集里读到的全部计数器。

</Predict>

## 探索一：计数器：先核对，再相信

计数器的读数，要先和一个能算出来的数对上，才能拿来下结论。

`rocprofv3 --pmc` 让程序照常跑，每次启动时开始计数，跑完读出：读到的是这一次启动从头加到尾的总数。计数器名字的开头多半表示它属于哪个模块：`SQ_` 是派发 wave、发指令的调度器（AMD 的定义里叫 sequencer），`GL2C_` 是 L2。名字和意思以 ROCm 的<a :href="COUNTER_DEFS">计数器定义</a>为准。

读计数器时，rocprofv3 让 kernel 一个接一个地跑（AMD 的<a :href="COMPARE_DOC">对照表</a>），这时测出的时间不能当成绩：计时还是交给 `hg.compare`。

下面是这一关的<a :href="RUN_HREF">参考运行</a>在 {{ RUN.device }} 上读的，就是 Notebook 动手第一段的 `hg.counters(vector_add, n=n)`：默认的四个计数器，每组先热身 1 次，再读 3 次。先看「对照」一栏能不能算出这个数，再选结论。

<CounterBoard />

四个读数里，只有 `SQ_WAVES_sum` 能拿来下结论。`SQ_INSTS_VALU`、`TCP_REQ`、`FETCH_SIZE` 读到 0，不是没发生，是没测到：kernel 执行了向量运算，也读了 {{ INPUT_MIB }} MiB。

这几个 0，最可能的原因是[功耗模式](/handbook/#performance-level)。AMD 的 <a :href="PERF_DOC">rocprofv3 文档</a>写着：RDNA3、RDNA4 在 auto 模式下关掉了一部分硬件模块的计数器时钟，那些计数器给不出有意义的读数；切到 profile_standard（`amd-smi` 里叫 STABLE_STD）才都开。参考运行时是 {{ RUN.perfLevel }}（`hg.check_profiler()` 的最后一行），切换要管理员权限，这台机器上没有，所以没有切过来重读对照，切换以后这几个读数是多少，[待实测]。

Notebook 里的 `hg.counters` 默认读的就是这四个计数器，每个都配了能核对的数：`SQ_WAVES_sum` 对启动配置，`SQ_INSTS_VALU` 对 `hg.isa` 数的向量运算条数，`FETCH_SIZE` 对 `a`、`b` 各读一遍的量，`TCP_REQ` 查是不是 0。不可能是 0 的读到 0，表里直接标「0：没测到」。哪些对得上、哪些是 0，以你这张卡的输出为准。

## 探索二：指令追踪：一个 wave 的周期花在哪

计数器算的是一整次启动的总数；指令追踪看得到一个 wave 的周期花在哪一条指令上。

指令追踪（thread trace，AMD 也叫 ATT）记下一部分 wave 执行的每一条指令。`rocprofv3 --att` 在每个被追踪的着色器引擎（SE）里只记一个 WGP 上的 wave（<a :href="`${ATT_DOC}#rocprofv3-parameters-for-thread-tracing`">AMD 文档</a>）；`hg.thread_trace` 只追踪 SE 0，再只看其中一条 SIMD。RDNA 的卡只能追踪指令，<a :href="`${ATT_DOC}#supported-devices`">支持表</a>里写作 trace-only。

解出来的 stats 表每条指令一行。Hitcount 是追踪到的 wave 一共执行了几次；Latency 是这条指令从开始到做完的周期，其中 Stall 是硬件发不出去、卡住的周期；Idle 是上一条做完到这一条开始之间空着的周期（<a :href="`${ATT_DOC}#stats-csv`">AMD 的定义</a>）。这一关把 Latency + Idle 记作这一条花的周期，再除以追踪到的 wave 数：把所有指令的周期加起来，近似一个 wave 从开始到结束的总周期。

<Predict :stage="S" id="tr3-p-where" question="vector add 的一个 wave 从开始到结束，周期最多花在哪一条指令上？" :options="pWhere">

下面的查看器打开的就是这一关参考运行里 `hg.thread_trace(vector_add, n=n)` 的那次追踪（{{ RUN.device }}）。

</Predict>

<TraceBrowser />

`s_wait_loadcnt 0x0` 一条就占了每个 wave {{ percent(WAIT.share) }} 的周期：两条读发出去以后，wave 大部分时间停在这里等数据。这就是「慢在访存」在指令追踪里的样子。

第二多的是最后的 `s_endpgm`（{{ percent(END.share) }}）：结束前它先隐含执行一条 `s_wait_idle`，等这个 wave 的读写全部做完（<a :href="ISA">RDNA4 指令集手册</a> 16.5 节），最后那条写什么时候做完，就记在它头上。发起读写、等数据、等写完加起来，是 `hg.thread_trace` 说的「访存」：这一次占 {{ percent(trace.memory / trace.cycles) }}。

用这些数时记住两点。追踪到的 {{ trace.waves }} 个 wave，只是这次启动 {{ N / WAVE }} 个里的一小部分，都在同一条 SIMD 上。一个 wave 的 {{ cyclesText(trace.cycles) }} 个周期也不是 kernel 的耗时：同一条 SIMD 上同时住着好几个 wave，它们的周期是叠在一起的。

Notebook 里 `hg.thread_trace` 打印的就是这几样：每个 wave 平均多少周期、按类别各占多少、周期最多的几条。把你的 stats 表贴进查看器下面的「换成你自己卡上的数据」，看到的数和 Notebook 打印的一样。

## 探索三：算得多的 kernel

换一个算得多的 kernel，三样证据一起换了方向。Notebook 里的 poly 也是读两个数、写一个数，中间多了 1024 次乘加，每一次都要用上一次的结果：

```cpp
for (int k = 0; k < 1024; ++k) y = y * x + 0.5f;  // 1024 次乘加，后一次要用前一次的 y
```

在参考机器上编成汇编，这个循环展开成每圈 {{ POLY_LOOP_VALU }} 条 `v_fma_f32`，转 {{ poly.trips }} 圈；整个 kernel 写了 {{ POLY_VALU.written }} 条 v_ 指令。

<Predict :stage="S" id="tr3-p-valu" question="一个 wave 跑完 poly，SQ_INSTS_VALU（执行的 v_ 指令）除以 wave 数，大约是多少？" :options="pValu">

下面的滑块让一个 wave 一圈圈转下去，数出每类指令写了几条、执行了几条。

</Predict>

<ExecCount kernel="poly" />

汇编数的是写了几条，计数器数的是执行了几条：循环每转一圈，圈里的指令都再执行一遍。vector add 没有循环，两个数一样（{{ ADD_VALU }} 条），所以 Notebook 动手的第一段拿它核对 `SQ_INSTS_VALU`。

**计数器**：poly 每个 wave 执行 {{ POLY_VALU.executed }} 条 v_，是 vector add 的 {{ VALU_TIMES }} 倍（都按汇编算：参考运行在 {{ RUN.perfLevel }} 功耗模式下读 `SQ_INSTS_VALU`，poly 和 vector add 都读到 0，没测到）。读写的字节一点没多。

**指令追踪**：周期从 `s_wait_loadcnt` 挪到了运算上。参考运行追踪 poly（$n = 2^{20}$）：追踪到 {{ H.poly.waves }} 个 wave，每个 wave 平均 {{ H.poly.cycles }} 个周期，按类别看，向量运算占 {{ H.poly.valu }}，等访存只剩 {{ H.poly.wait }}（vector add 是 {{ ADD_WAITING }}）。每条乘加都要等上一条的结果，AMD 列的 Idle 原因里就有「等寄存器」；发射的机会还要和同一条 SIMD 上别的 wave 轮着用（{{ MICRO.code }} 关的发射）。周期最多的一条反而是开头算下标的 `{{ H.poly.top.op }}`：每个 wave {{ H.poly.top.cycles }} 个周期、占 {{ H.poly.top.share }}，全记在 Idle 里；AMD 列的三种原因是哪一种，stats 表分不出来。在你的卡上，把 Notebook 里 poly 的追踪贴进上面的查看器看。

**计时**：{{ ROOF.code }} 关的<a :href="ROOF_HREF">参考记录</a>里，同样 $2^{24}$ 个数的加法（`torch.add`）在 {{ REF.name }} 上要 {{ ADD_MS }} ms。poly 每读写一个字节要做 {{ POLY_INTENSITY }} 次浮点运算，在这张卡的拐点（{{ RIDGE }} FLOP/字节）右边。按同一条记录里的 FMA 峰值 {{ PEAK_TFLOPS }} TFLOPS 算，它最快也要 {{ POLY_MIN_MS }} ms，是加法的 {{ POLY_TIMES }} 倍。这还是下限：poly 的汇编里全是单发的 `v_fma_f32`，没有 {{ MICRO.code }} 关讲的 VOPD（`v_dual_` 开头的指令）。这一关的<a :href="RUN_HREF">参考运行</a>实测：vector_add {{ H.heavy.vector_add }} ms，poly {{ H.heavy.poly }} ms，慢了 {{ POLY_SLOWER }} 倍。

三样证据指向同一处：执行的运算多了，周期花在运算上，字节一样耗时却长了，poly 慢在算。只拿其中一样都还有别的解释：活多了不一定慢，慢了也可能是读得乱。挑战里的 chunks 就是后一种。

## 原理：硬件计数器、指令追踪和功耗模式

两样工具的颗粒度不一样：计数器数整次启动，追踪看一个 CU 上的每一条指令。AMD 的<a :href="COMPARE_DOC">对照表</a>给它们各写了一个用途：计数器回答「离峰值还有多远」，追踪回答「哪一条指令在卡、为什么」。

<ConceptCard term="hardware-counter" code="rocprofv3 --pmc SQ_WAVES_sum">

`rocprofv3-avail` 列出这张卡上有哪些计数器。有的是硬件直接数的，有的是几个计数器算出来的：gfx1201 上的 `FETCH_SIZE`，是 L2 往显存发的读请求按 32、64、128、256 字节分开数，乘上字节数加起来，再换成 KB；旧版用的 `FetchSize` 在 gfx1201 上就等于它（<a :href="COUNTER_DEFS">ROCm 10.0 的定义</a>）。参考机器（{{ REF.name }}，{{ REF.params.gfx.value }}）上它列出 {{ H.avail }} 个名字，全表在<a :href="RUN_HREF">参考记录</a>的附加单元里；小写的那些（例如 `wave_front_size`、`simd_per_cu`）是这张卡的属性，不是计数器。

</ConceptCard>

<ConceptCard term="thread-trace" code="rocprofv3 --att">

追踪只看一部分：一个 SE 里一个 WGP 上的 wave，`hg.thread_trace` 再只取一条 SIMD。拿追踪比两个 kernel 时，要比同一种数：都是每个 wave 的平均，都在同一条 SIMD 上，组数、每组线程数也一样。

</ConceptCard>

<ConceptCard term="performance-level" code="power_dpm_force_performance_level">

Linux 上在 `/sys/class/drm/card<N>/device/power_dpm_force_performance_level` 里读得到，也可以用 `amd-smi` 查和改（<a :href="PERF_DOC">AMD 文档</a>）。改要 sudo，做完照文档切回 auto；云平台上一般改不了。`hg.check_profiler()` 的最后一行打印它。

</ConceptCard>

<DeepDive title="Latency、Stall、Idle 和这一关的「周期」">

- Latency：gfx10 以后是「Stall time + Execute time」，卡住的加上执行的（<a :href="`${ATT_DOC}#stats-csv`">AMD 的 Stats CSV 说明</a>）。查看器里的「在做」就是 Latency 减去 Stall。
- Stall：硬件发不出这条指令的周期，常见原因是执行单元忙，例如向量缓存（TCP）或 LDS 堵住了。`s_wait_loadcnt` 等数据的周期也记在这里。
- Idle：上一条做完到这一条开始的空档。AMD 列了三种原因：轮到别的 wave 发射（arbiter loss）、等寄存器（上一条的结果还没好）、指令缓存没命中。
- 这一关的「周期」是 Latency + Idle，把所有指令的周期加起来，近似一个 wave 从开始到结束的总周期。这是本教程的口径：AMD 只定义了这几列，没说怎样加。Notebook 里的 `hg.thread_trace` 也这样算；拿别的工具的数来比时，先看它是怎么加的。
- 「访存」的周期是标量访存、向量访存、LDS、等访存四类，加上 `s_endpgm`（它隐含等读写做完）。所以它比「按类别」里的等访存多出发起读写的几条指令和 `s_endpgm`：{{ PREV.code }} 关的八类里，`s_endpgm` 归程序控制。
- `s_delay_alu` 在追踪里执行 0 次：它可以和前一条一起执行、不占周期（<a :href="ISA">ISA</a> 5.8 节），追踪里没有单独记。

</DeepDive>

<DeepDive title="两样工具开着时，计时为什么不算数">

- AMD 的<a :href="COMPARE_DOC">对照表</a>写着：按每次启动读计数器，要让 kernel 一个接一个地跑；指令追踪只让被追踪的 kernel 这样跑，解出来的数据也大得多。
- `hg.counters`、`hg.thread_trace` 每次另起一个进程，让 rocprofv3 带着 kernel 跑（它要在程序启动时装进自己的库）；计时留给不开工具的 `hg.compare`。
- 一组计数器能不能在同一遍里读，`rocprofv3-avail pmc-check` 会说；`hg.counters` 一组读不出来，就拆开一个一个读。

</DeepDive>

<DeepDive title="页面上的数据从哪来">

- 计数器核对表和指令追踪查看器：这一关的<a :href="RUN_HREF">参考运行</a>（{{ RUN.device }}、{{ RUN.software }}，{{ RUN.date }}，功耗模式 {{ RUN.perfLevel }}），就是 Notebook 动手第一、二段那两个单元。计数器是 `hg.counters` 那次 rocprofv3 的原始读数，每组热身 {{ RUN.calls.warmup }} 次不算，读 {{ RUN.calls.repeat }} 次；追踪的是第 {{ RUN.trace.call }} 次启动、SE 掩码 {{ RUN.trace.seMask }}、SIMD {{ RUN.trace.simd }}。`%%hip` 编的 kernel 不带行号，stats 表的 Source 一列是空的；查看器里的「源码」是照 `hg.thread_trace` 的做法、和 `hg.isa` 的汇编对齐出来的。
- 「写了几条，执行了几条」：Notebook 里的源码在参考机器上照 `hg.isa` 的做法编成 {{ ASM_ARCH }} 的汇编，用的是 {{ ASM_TOOL }}（`scripts/course/trace-samples.py`，{{ SAMPLE_DATE }}），和参考运行里的是同一个编译器。执行几条按汇编里的循环算，假定 32 个 lane 都满足 if。
- [旧版第 8 章 8.5.3 节](/part2-kernels/chapter8/#_8-5-3-进阶诊断-计数器与指令跟踪)在本书的 RX 9070 XT 上也盘点过这两样工具（kernel 是旧版的 vector_add_v0），同样是 auto 功耗模式下只有 `SQ_WAVES_sum` 对得上。

</DeepDive>

## 挑战：给 chunks 定罪，再改一行

挑战在实验室 Notebook 里做：先用三样证据给一个慢 kernel 定罪，再改一行，用同样的证据证明改对了。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '访存的周期降下来', '追上 vector_add']" unordered note="" />

**给 chunks 定罪**：chunks 也是 vector add。每个 wave 管连续 1024 个数，每个线程转 32 圈、一圈算一个：

```cpp
int i = wave * 1024 + lane * 32 + r;  // 第 r 圈：lane 0 管第 0–31 个，lane 1 管第 32–63 个……
```

它比 vector_add 慢得多，读写的字节却一样多。追踪它，先看「执行」那一列：循环里的指令每个 wave 执行 {{ chunks.trips }} 次（上面「写了几条，执行了几条」里换成 chunks，就是这个循环）。再看「按类别」，周期的大头落在哪一类。同一圈里 lane 0 读第 $1024w + r$ 个数，lane 1 读第 $1024w + 32 + r$ 个：一条读指令的 32 个 lane 散在 32 处（{{ COALESCING.code }} 关讲过这样为什么慢）。

**改一行，再拿证据**：改 `mine` 里标了 TODO 的那一行。每个 wave 还管那 1024 个数，每个线程还转 32 圈，只换第 $r$ 圈谁读哪个数。七个长度全对是 ★1。再拿 chunks 和 mine 比三样证据：计数器说活一样多（`SQ_WAVES_sum`、`SQ_INSTS_VALU` 几乎一样）；指令追踪说每个 wave 花在访存上的周期少了多少，★2 要求不到 chunks 的三分之一；计时说和 vector_add 差多少，★3 要求不超过它的 1.25 倍。

三颗星都是相对的：比的是同一张卡上、同一次运行里的几个 kernel，和你的卡多快无关。卡做不了指令追踪就拿不到 ★2，凭证照样能交。

<LabCard />

## 支线：如果让 Agent 来做

Agent 看不到上面的表，只读得到工具交回的数。下面是一个 Agent 给 chunks、mine 读完计数器、各计了时以后的观察，和它写下的结论（假设的数，照参考运行在 auto 功耗模式下读到的 0 编的）：

```json
{ "chunks": { "SQ_WAVES_sum": 16384, "FETCH_SIZE": 0, "TCP_REQ": 0, "median_ms": 1.8 },
  "mine":   { "SQ_WAVES_sum": 16384, "FETCH_SIZE": 0, "TCP_REQ": 0, "median_ms": 0.4 },
  "agent":  "两个 kernel 从显存读的一样多，L0 的访问也一样：chunks 慢不在访存，下一步查它算了什么" }
```

<Predict :stage="S" id="tr3-p-agent" question="换你当 Agent：读到这份观察，下一步该做什么？" :options="pAgent">

按规则办事的 Agent 也这样定：读数先核对，不可能是 0 的读到 0，标成「没测到」，不拿它比。{{ AGENT_TOOLS.code }} 关给工具加的守门是同一个道理：没核对过的数，不交给 Agent 当证据。

</Predict>

## 你现在能……

- 用 rocprofv3 读硬件计数器，先拿能算出来的数核对读数，认出功耗模式造成的「0：没测到」
- 读指令追踪的 stats 表：执行几次、Latency、Stall、Idle，算出一个 wave 的周期花在哪几条、哪几类指令上
- 把计数器、指令追踪、计时三样证据放在一起，说明一个 kernel 慢在访存还是慢在算，改完以后拿同样的证据验收

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：一条 SIMD 上能同时住几个 wave，由每个 wave 用多少 VGPR、LDS 决定。下一关算这个数，再用这一关的工具看住得多、住得少时，等待盖不盖得住。

- 回到基础：[{{ BEHIND.code }}「{{ BEHIND.title }}」](/forge/behind-pytorch/)用 kernel 级的 trace 先找出哪个 kernel 慢；[{{ COALESCING.code }}「{{ COALESCING.title }}」](/novice/coalescing/)讲同一条读的 32 个 lane 读挨着的数，为什么搬得少。
- 深入一层：AMD 的 <a :href="PERF_DOC">rocprofv3 文档</a>（读计数器、功耗模式）和<a :href="ATT_DOC">指令追踪文档</a>（参数、stats 表、排错）；[旧版第 8 章 8.5.3 节](/part2-kernels/chapter8/#_8-5-3-进阶诊断-计数器与指令跟踪)（RX 9070 XT 上同样的工具盘点，有原始 CSV 和命令）；ROCm 10.0 的<a :href="COUNTER_DEFS">计数器定义</a>。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-counters-trace/shared-rx-9070-xt-2026-12-23">这一关的参考记录：计数器核对表、指令追踪查看器的数据，探索三 poly 的追踪和计时，rocprofv3-avail 列出的计数器。「写了几条，执行了几条」的汇编在参考机器上用 {{ ASM_TOOL }} 编，执行几条按汇编里的循环算。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">探索三的计时那一段：{{ ROOF.code }} 关参考记录里加法的耗时和这张卡的峰值，在 {{ REF.name }} 上测；poly 最快要多久是拿它推算的。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1、3-2 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr3-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr3-hello__art {
  flex: none;
}

.tr3-hello__line {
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
.hg-shell.is-plain .tr3-hello__art {
  display: none;
}

.hg-shell.is-plain .tr3-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

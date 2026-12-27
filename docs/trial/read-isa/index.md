---
layout: stage
stage: trial-read-isa
newTerms: [isa, memory-counter, intermediate-representation]
evidence: mixed
description: 把 2-2 的 vector add 和 2-6 的 add_loop 编成 RDNA4 的汇编，一行一行对回源码：s_ 和 v_ 指令各管什么，数放在 SGPR 还是 VGPR，wave 在哪里等数据、同时有多少字节的读在路上。HIP 看 hipcc 的输出，Triton 从中间表示一路看到汇编。
---

<script setup>
import { withBase } from 'vitepress'
import { archiveHref } from '@course/labArchive.ts'
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, HARDWARE_SOURCES } from '@course/hardware.ts'
import SourceAsm from './scenes/SourceAsm.vue'
import LoadWait from './scenes/LoadWait.vue'
import { N } from '../rdna4-microarch/microarch.ts'
import { ARCH, HERE, KIND_INFO, KINDS, MEASURED, SAMPLE_DATE, STAGE_ID, TOOLS, lineOf, rowsAt, sampleOf, walkLoads } from './isa.ts'

const S = STAGE_ID
const GOAL = '把自己写的 vector add 编成机器指令，一行一行对上；再让一个 wave 一圈同时读更多的数。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const PREV = stageById('trial-rdna4-microarch')
const YOUR_GPU = stageById('forge-your-gpu')
const FIRST = stageById('forge-first-real-kernel')
const ROUTE = stageById('forge-route-advanced')
const DIVERGENCE = stageById('novice-divergence')
const LATENCY = stageById('novice-latency-hiding')
const OCCUPANCY = stageById('trial-occupancy')
const ISA = HARDWARE_SOURCES['rdna4-isa'].url
const LLVM_AMDGPU = 'https://llvm.org/docs/AMDGPUUsage.html'
const TRITON_BUFFER = 'https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/backend/compiler.py#L210-L240'
const TRITON_KNOB = 'https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/knobs.py#L517'

// 汇编样例：scripts/course/isa-samples.py 在参考机器上编出的 vector add、add_loop，正文里的条数和指令都从这里读。
const hipAdd = sampleOf('hip', 'add')
const tritonAdd = sampleOf('triton', 'add')
const hipLoop = sampleOf('hip', 'loop')
const rowsOn = (sample, text) => rowsAt(sample, lineOf(sample, text)).map((i) => sample.rows[i])
const HIP_IF = rowsOn(hipAdd, 'if (i < n)')
const TRITON_X = rowsOn(tritonAdd, 'x = tl.load')
const HIP_ADD_BEST = walkLoads(hipAdd.rows).best
const TRITON_BEST = walkLoads(tritonAdd.rows).best
const LOOP_BEST = walkLoads(hipLoop.rows).best
const KIND_ROWS = KINDS.filter((kind) => kind !== '其他').map((kind) => ({ kind, ...KIND_INFO[kind] }))

// 实测：2-6 关的参考记录（实验档案馆），
const REF = HARDWARE_DEVICES['rx-9070-xt']
const REF_SIMDS = REF.params.cuCount.value * N.simdsPerCu
const M = MEASURED
const HIP_HREF = withBase(archiveHref(M.hip.entry))
const TRITON_HREF = withBase(archiveHref(M.triton.entry))
const times = (slow, fast) => (slow / fast).toFixed(1)
// 实测：这一关的参考记录（isa.ts 的 HERE）。
const H = HERE
const HERE_HIP_HREF = withBase(archiveHref(H.hip.entry))
const HERE_TRITON_HREF = withBase(archiveHref(H.triton.entry))

const pCount = [
  { label: '5 条以内：读两次、加一次、写一次', why: `读、加、写只占 4 条。样例里 hipcc 编出 ${hipAdd.rows.length} 条，Triton 编出 ${tritonAdd.rows.length} 条：其余的在取 kernel 参数、算地址、判断越界、等数据。` },
  { label: '三四十条', correct: true, why: `参考机器上编的样例里，hipcc 编出 ${hipAdd.rows.length} 条，Triton 编出 ${tritonAdd.rows.length} 条。读、加、写只占几条，其余的在取 kernel 参数、算地址、判断越界、等数据。` },
  { label: '几百条', why: `kernel 里没有循环，一个 wave 从头到尾只走一遍：样例里 hipcc 编出 ${hipAdd.rows.length} 条，Triton 编出 ${tritonAdd.rows.length} 条。` },
  { label: '我不确定', why: '不确定也没关系，下面左边点一行源码，右边就亮出它编出的指令。' },
]

const pUniform = [
  { label: '组的编号（HIP：blockIdx.x；Triton：tl.program_id(0)）', why: '一组里的 wave 组号都一样。RDNA4 在 wave 开始时就把它放进标量寄存器 ttmp9（ISA 3.5.3.4 节表 12）。' },
  { label: '每组的大小（HIP：blockDim.x；Triton：BLOCK）', why: '全组一样。HIP 的样例用一条 s_load 从 kernel 参数里读进 SGPR；Triton 的 BLOCK 编译时就定了，直接写进指令里。' },
  { label: '线程在组里的编号（HIP：threadIdx.x；Triton：tl.arange 那一份）', correct: true, why: '每个 lane 不一样：wave 开始时放在 VGPR 的 v0（ISA 3.5.3.4 节）。一条运算只要有一个数在 VGPR，就是 v_ 指令，结果也在 VGPR。' },
  { label: '我不确定', why: '不确定也没关系，下面把这一行的寄存器按全组一份、每个 lane 一份上了色。' },
]

const pInflight = [
  { label: '4 字节：读一个，等一个', why: `两条读先都发出去，再一起等：加法之前的 s_wait_loadcnt 0x0 前面有两条 4 字节的读，一共 ${LOOP_BEST.bytes} 字节。` },
  { label: '8 字节', correct: true, why: `a[i]、b[i] 两条读一起发出去，再一起等，一共 ${LOOP_BEST.bytes} 字节。一圈只有这么多在路上，等的时间全露在外面。` },
  { label: '16 字节以上：编译器会把下一圈的读提前', why: '样例里没有：加法前的 s_wait_loadcnt 0x0 把两条读都等完，写完才跳回去读下一圈。' },
  { label: '我不确定', why: '不确定也没关系，下面一条条走一遍，看在路上的读怎么加、怎么减。' },
]

const checkpoint = [
  {
    q: '一个 wave 连发三条读：global_load_b32 v1、global_load_b32 v2、global_load_b32 v3，接着一条 s_wait_loadcnt 0x1，再 v_add_f32 v4, v1, v2。这时哪几条读一定回来了？',
    options: [
      { label: '只有第一条', why: 's_wait_loadcnt 0x1 等到在路上的只剩 1 条。三条里回来了两条，同类的读按发出的顺序回来，就是前两条。' },
      { label: '前两条：v1、v2 能用，v3 还可能在路上', correct: true, why: 'LOADcnt 从 3 降到不超过 1，回来的是先发的两条（ISA 5.7.1 节：同类的读按发出的顺序完成）。所以这条加法只用 v1、v2。' },
      { label: '三条都回来了', why: '那要写 s_wait_loadcnt 0x0。等到 0x1，最后发的那一条还可能在路上。' },
      { label: '说不准，读回来的顺序不定', why: '向量读按发出的顺序回来，计数器才有用。顺序不定的是标量读（s_load），所以 s_wait_kmcnt 只能等到 0。' },
    ],
  },
  {
    q: '一条 v_mul_f32 v3, s6, v2 在一个 wave32 里执行。s6 和 v2 各是什么样的数？',
    options: [
      { label: 's6 每个 lane 一份，v2 全组一份', why: '反了。s 开头的是 SGPR，一个 wave 只有一份；v 开头的是 VGPR，每个 lane 各有一份。' },
      { label: 's6 全组一份，v2 每个 lane 一份', correct: true, why: '32 个 lane 各算一次乘法，用的是同一个 s6、各自的 v2。v_ 指令的源操作数可以是 SGPR（ISA 7.2 节表 34），全组一样的数不用复制 32 份。' },
      { label: '两个都是每个 lane 一份：这是 v_ 指令', why: 'v_ 指令说的是每个 lane 各算一份，操作数可以来自 SGPR。结果写进 VGPR，读进来的 s6 还是全组一份。' },
    ],
  },
  {
    q: 'HIP 的 `if (i < n)` 编出 v_cmpx_gt_i32 和 s_cbranch_execz。一个 wave 的 32 个 lane 里，只有 5 个满足 $i < n$。if 里面的读写会怎样？',
    options: [
      { label: '整个 wave 跳过：不是全都满足', why: 's_cbranch_execz 只在 exec 全是 0 时才跳。还有 5 个 lane 的位是 1，就不跳。' },
      { label: '5 个 lane 读写，另外 27 个跟着走、不干活', correct: true, why: 'v_cmpx 把比较结果写进 exec，位是 0 的 lane 不执行之后的向量指令（ISA 3.2.2 节）。整个 wave 还是走同一条路。' },
      { label: '先做满足的 5 个，再给另外 27 个做一遍', why: '这段代码只走一遍。另外 27 个 lane 在 if 里什么也不做；有 else 时，才轮到它们在 else 那一段干活。' },
    ],
  },
]
</script>

# 3-2 读懂 ISA

<div class="tr2-hello">
  <Mascot class="tr2-hello__art" :size="64" />
  <p class="tr2-hello__line">{{ PREV.code }} 的指令是照手册写的。这一关看编译器真写了什么。</p>
</div>

你改的是源码，GPU 跑的是机器指令。读得懂中间这一步，才知道一行改动变成了什么：多了几条指令、换了哪种读、在哪里等。

这一关把 {{ FIRST.code }} 关的 vector add 和 {{ ROUTE.code }} 关的 add_loop 编成 RDNA4 的汇编，一行一行对回源码。每条指令怎么写、做什么，由 RDNA4 的[指令集架构](/handbook/#isa)（ISA）规定，写在 <a :href="ISA">RDNA4 指令集手册</a>里；下文的「ISA x 节」都指这本手册。

两条路线编出的是同一套指令，读法也一样。HIP 路线看 hipcc 的输出；Triton 路线多看几步，从[中间表示](/handbook/#intermediate-representation)（IR）一路看到汇编。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七个长度是不是都算对；★2 用 `hg.isa` 从汇编里数每个 lane 同时在路上的读；★3 计时。★2、★3 都只和同一张卡上、同一个编译器编出的 add_loop 比。

</Mission>

## 热身：两行 kernel 有几条指令

{{ FIRST.code }} 关的 vector add，干活的只有两行：算全局下标；没越界就读两个数、加、写。

<Predict :stage="S" id="tr2-p-count" question="这两行编成 RDNA4 的汇编，大约有几条指令？" :options="pCount">

下面的对照视图里，每一行源码旁边写着它编出几条。

</Predict>

## 探索一：一行源码变成几条指令

汇编里，每段指令前面有一行 `.loc`，写明下面的指令来自哪个文件的哪一行。这是编译器记下的行号表（DWARF line table），`hg.isa` 读的就是它。

<RouteBlock route="hip">

**汇编从哪来**：`%%hip` 把单元编进 PyTorch 扩展。`hg.isa` 让 hipcc 把单元里的源码单独再编一遍：只编 GPU 那一半（`--offload-device-only`），输出汇编（`-S`），只带行号表（`-gline-tables-only`）。`threadIdx.x` 这类内联进来的代码记在调用它的那一行（`-gno-inline-line-tables`）。

<SourceAsm route="hip" focus="if (i < n)" />

**读一行**：`if (i < n) out[i] = a[i] + b[i];` 编出 {{ HIP_IF.length }} 条。`v_cmpx_gt_i32` 每个 lane 比一次，`s_cbranch_execz` 在 32 个 lane 都不满足时整段跳过；两条 `global_load_b32` 读 a[i]、b[i]，`s_wait_loadcnt 0x0` 等它们回来，`v_add_f32` 加，`global_store_b32` 写。

</RouteBlock>
<RouteBlock route="triton">

**汇编从哪来**：启动 kernel 时，Triton 先编译、再启动，返回编好的 kernel。从中间表示到汇编，每一步的结果都存在它的 `asm` 里：`ttir`、`ttgir`、`llir`、`amdgcn`。`hg.isa` 读 `amdgcn`，按 `.loc` 把指令对回 Python 源码的行。

<SourceAsm route="triton" focus="x = tl.load" />

**读一行**：`x = tl.load(...)` 编出 {{ TRITON_X.length }} 条。在下面的「哪一步」里换着看：TTIR 是对整块 1024 个数的一条 `tt.load`；TTGIR 换成了 `amdg.buffer_load`，挂上布局 `#blocked`，`sizePerThread = [4]` 是每个线程拿 4 个连续的数；LLIR 里是返回 `<4 x float>` 的 buffer 读；汇编里是两条 `buffer_load_b128`，每条给每个 lane 读 16 字节。4 个 wave、每个 32 个 lane，一次读 512 个数，1024 个数要读两次。

</RouteBlock>

一行源码编出好几条，同一行的指令也不一定挨着：编译器把几行的指令交错排开，先做不依赖数据的活。`.loc` 是编译器尽量记的：HIP 的样例里，a[i]、b[i] 的地址是从 $i$ 算出来的，就记在了算 $i$ 的第 2 行。

## 探索二：标量和向量

指令按开头分成两种。`s_` 开头的标量指令，一个 wave 只算一份，数放在 [SGPR](/handbook/#sgpr)；`v_` 开头的向量指令，每个 lane 算一份，数放在 [VGPR](/handbook/#vgpr)。读数据也分两种：`s_load` 经标量缓存把全组一样的数读进 SGPR，`global_load`、`buffer_load` 每个 lane 读自己的地址，读进 VGPR。

<Predict :stage="S" id="tr2-p-uniform" question="算全局下标的那一行里，哪个数在一个 wave 的 32 个 lane 上各不相同？" :options="pUniform">

下面的视图换成「按寄存器」上色：紫色是全组一份的，蓝色是每个 lane 一份的。

</Predict>

<RouteBlock route="hip">

**算下标**：`blockIdx.x * blockDim.x + threadIdx.x` 的乘加只有一条 `v_mad_co_u64_u32`：`ttmp9`（组号）乘 `s2`（组大小），加上 `v0`（线程号）。ISA 3.5.3.4 节写的就是这个式子。组大小是 kernel 参数后面的隐藏参数，`s_load_b32 s2, s[0:1], 0x2c` 把它读进来，再用一条 `s_and_b32` 只留低 16 位。

<SourceAsm route="hip" focus="int i =" lens="reg" />

**判断越界**：`v_cmpx_gt_i32` 把每个 lane 的比较结果直接写进 [exec](/handbook/#exec-mask)，位是 0 的 lane 不执行后面的向量指令。`s_cbranch_execz` 在 exec 全是 0 时整段跳过。这就是 {{ DIVERGENCE.code }} 关的分支：整个 wave 走同一条路，不满足条件的 lane 跟着走、不干活。

</RouteBlock>
<RouteBlock route="triton">

**算下标**：`tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)` 编出 s_ 和 v_ 交错的几条。`v_and_b32 v0, 31, v0` 取出 lane 号；`s_bfe_u32 s2, ttmp8, 0x50019` 从 `ttmp8` 里取出这个 wave 在 program 里排第几（ISA 3.5.3.4 节表 12 的 waveIDinGroup）；`v_and_or_b32` 把两个拼成线程号。`s_lshl_b32 s7, ttmp9, 10` 用标量算 $\text{program 编号} \times 1024$，最后 `v_lshl_or_b32` 算出每个线程从第几个数开始拿：$\text{线程号} \times 4$，加上 program 的起点。

<SourceAsm route="triton" focus="offsets =" lens="reg" />

**判断越界**：`mask = offsets < n` 编出 `v_cmp_gt_i32`，每个 lane 一位的结果存进 `vcc`。读写没有改 [exec](/handbook/#exec-mask)：`v_cndmask_b32` 把越界 lane 的偏移换成 `0x80000000`，buffer 读越界返回 0，写越界就丢掉（ISA 9.4.1 节）。全组还是走同一条路，越界的 lane 读到 0、什么也不写。

</RouteBlock>

全组一样的数，编译器放进 SGPR，用 s_ 指令算一份；每个 lane 不一样的，放进 VGPR，用 v_ 指令算 32 份。v_ 指令能直接读 SGPR，所以组号、组大小不用复制 32 份。

## 探索三：等数据

读显存的指令发出去，wave 接着往下发，不等数据回来。每个 wave 为每类访存记一个[访存计数器](/handbook/#memory-counter)（memory dependency counter）：发出一条向量读，LOADcnt 加 1；`s_wait_loadcnt N` 让 wave 睡着，等到 LOADcnt 不超过 $N$ 再往下发（ISA 5.7 节）。同类的读按发出的顺序回来（ISA 5.7.1 节），所以等到只剩 $N$ 条时，回来的是先发的那几条。

{{ ROUTE.code }} 关的 add_loop 组数定死，每个线程（Triton：每个 program）循环算完自己那一份。一圈读 `a`、`b` 各一个数，再加、再写。

<Predict :stage="S" id="tr2-p-inflight" question="走到加法之前，add_loop 的一个 lane 同时等着几个字节的读？" :options="pInflight">

下面按程序顺序一条条走，看在路上的读怎么加、怎么减。

</Predict>

<RouteBlock route="hip">

**走一遍**：拖动滑块一条条走，点两个按钮跳到上一条、下一条读或等待。

<LoadWait route="hip" />

**换到 vector add**：也是两条 `global_load_b32` 一起在路上，{{ HIP_ADD_BEST.bytes }} 字节。一个线程只算一个数，从头到尾就这两条读。

</RouteBlock>
<RouteBlock route="triton">

**走一遍**：拖动滑块一条条走，点两个按钮跳到上一条、下一条读或等待。

<LoadWait route="triton" />

**换到 vector add**：`BLOCK = 1024` 让一个 lane 有 {{ TRITON_BEST.loads }} 条 `buffer_load_b128` 一起在路上，{{ TRITON_BEST.bytes }} 字节。它的 `s_wait_loadcnt 0x1` 只等先发的三条：`x` 的两条和 `y` 的第一条回来了，就先加前一半。

</RouteBlock>

add_loop 一圈只有两条 4 字节的读在路上：发完就等，等完才算下一圈。

一条 SIMD 上住着很多 wave 时，一个 wave 等着，别的 wave 接着发读（{{ LATENCY.code }} 关）。wave 少的时候，每个 wave 一圈在路上的读有多少，就决定了显存用不用得满。

<RouteBlock route="hip">

**参考记录**：{{ ROUTE.code }} 关的<a :href="HIP_HREF">档案</a>里正好有 wave 少的配置（FP32，$n = 2^{26}$）：组数 64、每组 64 个线程，一共 128 个 wave，和 {{ REF.name }} 的 {{ REF_SIMDS }} 条 SIMD 一样多。一圈算一个的 add_loop 要 {{ M.hip.loop.ms }} ms，是派满组的 vector add（{{ M.hip.full.ms }} ms）的 {{ times(M.hip.loop.ms, M.hip.full.ms) }} 倍。练习 3 的 add_pair 一圈先把两处的四个数都读进来再写，同样 128 个 wave，降到 {{ M.hip.pair.ms }} ms。

</RouteBlock>
<RouteBlock route="triton">

**参考记录**：{{ ROUTE.code }} 关的<a :href="TRITON_HREF">档案</a>里有 wave 更少的配置（FP32，$n = 2^{26}$）：program 数 64、`num_warps = 1`，一共 64 个 wave，只有 {{ REF.name }} 的 {{ REF_SIMDS }} 条 SIMD 的一半。add_loop 的 `BLOCK = 128`（每个 lane 一圈 4 个数）要 {{ M.triton.small.ms }} ms；`BLOCK = 1024`（一圈 32 个数）只要 {{ M.triton.large.ms }} ms，和派满的 vector add（{{ M.triton.full.ms }} ms）差不多。

</RouteBlock>

wave 一样少，每个 wave 一圈读得多，等待就被盖住了一部分。挑战就做这件事。Notebook 这一段比的是同一个 add_loop：full 派满，few 只派和 SIMD 数量一样多的 wave。这一关的<a :href="HERE_HIP_HREF">参考记录</a>里（$n = 2^{24}$），few 的耗时是 full 的 {{ times(H.hip.waits.few, H.hip.waits.full) }} 倍（HIP），Triton 版是 {{ times(H.triton.waits.few, H.triton.waits.full) }} 倍（<a :href="HERE_TRITON_HREF">参考记录</a>）。

## 原理：指令集、访存计数器和中间表示

读汇编的依据是 ISA：每条指令做什么、读写哪种寄存器、什么时候要等，都写在里面。

<ConceptCard term="isa" code="gfx1201">

汇编第一行的 `.amdgcn_target "amdgcn-amd-amdhsa--{{ ARCH }}"` 写明了目标架构。RX 9070 XT 是 gfx1201，指令按 RDNA4 的 ISA 编。别的架构指令名有出入：RDNA3（gfx11）上，等向量读的指令写作 `s_waitcnt vmcnt(N)`。

</ConceptCard>

指令按开头分八类，和 `hg.isa` 表里的「类别」一列一样：

<ul class="tr2-kinds">
  <li v-for="k in KIND_ROWS" :key="k.kind">
    <strong class="tr2-kinds__name">{{ k.kind }}</strong>
    <code class="tr2-kinds__prefix">{{ k.prefix }}</code>
    <span class="tr2-kinds__what"><RichText :text="k.what" />（ISA {{ k.isa }}）</span>
  </li>
</ul>

访存的指令发出去就不管了，什么时候能用读回来的数，要程序自己等：

<ConceptCard term="memory-counter" code="s_wait_loadcnt N">

一个 wave 有好几个计数器：LOADcnt 记向量读，STOREcnt 记向量写，KMcnt 记标量读，DScnt 记 LDS（ISA 5.7.1 节）。计数器记的是指令条数，不是线程数，也不管一条读几个字节。LOADcnt 有 6 位，最多记 63 条：再发一条就要溢出时，硬件先停下不发，等有读回来。标量读回来的顺序不定，所以只能等到 `s_wait_kmcnt 0x0`。

</ConceptCard>

计数器只数条数，所以 `hg.isa` 数「同时在路上的读」按字节算：一条 `buffer_load_b128` 和一条 `global_load_b32` 在 LOADcnt 上都是 1，给每个 lane 读的字节差 4 倍。

Triton 路线还有一个词：

<ConceptCard term="intermediate-representation" code="compiled.asm">

TTIR 是不管硬件的块级程序；TTGIR 给数据挂上布局，定下每个线程拿哪几个数；LLIR 是一个线程自己的 LLVM IR；AMDGCN 是汇编。读写编成 buffer 指令也是在 TTGIR 这一步定的。

</ConceptCard>

<DeepDive title="行号怎么对上：.loc 和行号表">

- `.loc 1 3 25` 是第 1 个文件、第 3 行、第 25 列，下面的指令都算这一行，直到下一条 `.loc`。LLVM 把 DWARF 的行号表这样写进汇编（<a :href="LLVM_AMDGPU">LLVM 的 AMDGPU 后端文档</a>）。
- HIP：`-gline-tables-only` 只生成行号表，不带变量信息；`-gno-inline-line-tables` 让内联进来的函数（例如 `threadIdx.x` 的实现）记在调用它的那一行。`hg.isa` 在单元源码前面加一行 `#line 1`，行号就是单元里的行号。
- Triton：`.loc` 指向 Python 源码的行。`tl.sum` 这类库函数内联进来时，`.loc` 指向 Triton 自己的源文件，`hg.isa` 按 LLIR 里的内联记录（inlinedAt）记回调用它的那一行。
- 编译器挪动、合并指令以后，记的行不一定是你以为的那一行；记不清的写行号 0，`hg.isa` 的表里写「–」。

</DeepDive>

<DeepDive title="kernel 参数、组号和线程号从哪来">

- `s[0:1]` 是 kernel 参数区的地址：kernel descriptor 里写了 `.amdhsa_user_sgpr_kernarg_segment_ptr 1`，wave 开始时硬件就把它放进头两个 SGPR（<a :href="LLVM_AMDGPU">LLVM 的 AMDGPU 后端文档</a>）。
- 汇编末尾的 `.amdgpu_metadata` 列出每个参数在参数区里的位置。HIP 样例里，$n$ 在第 24 字节（`0x18`）；组大小是隐藏参数 `hidden_group_size_x`，在第 44 字节（`0x2c`），2 字节宽，所以读进来以后用 `s_and_b32 … 0xffff` 只留低 16 位。
- `ttmp9` 是组号 X，`ttmp8` 的第 25–29 位是这个 wave 在组里排第几，`v0` 是线程在组里的编号：都是 wave 开始时硬件填好的（ISA 3.5.3.4 节表 12）。

</DeepDive>

<DeepDive title="Triton 的 buffer 指令和掩码">

- Triton 3.8.0 的 AMD 后端：张量的存储不超过 2 GB 时，指针参数带上 `tt.pointer_range = 32`（<a :href="TRITON_BUFFER">compiler.py</a>），TTGIR 这一步再把读写换成 buffer 指令；环境变量 `AMDGCN_USE_BUFFER_OPS=0` 可以关掉（<a :href="TRITON_KNOB">knobs.py</a>）。
- buffer 指令的地址分两半：四个 SGPR 写基地址和范围（样例里范围是 `0x7ffffffe` 字节），一个 VGPR 写每个 lane 的偏移。偏移超出范围的读返回 0，写直接丢掉（ISA 9.4.1 节），所以掩码只要把越界 lane 的偏移换成 `0x80000000`。
- 关掉 buffer 指令，或者张量超过 2 GB，读写编成 `global_load`、`global_store`，掩码就要像 HIP 版一样写进 exec（`s_and_saveexec_b32`），再用 `s_cbranch_execz` 跳过。
- {{ ROUTE.code }} 关讲过它的另一面：buffer 指令读到没分配的地址，不一定报错。

</DeepDive>

<DeepDive title="调度类指令：s_delay_alu、s_wait_alu、s_clause">

- `s_delay_alu` 写明下一条依赖前面哪一条运算，等几个周期由硬件定；不插也算得对（ISA 5.8 节）。
- `s_wait_alu` 等运算把 SGPR、VCC 写好再读：样例里 `v_add_co_u32` 写了 `vcc_lo`，下一条 `v_add_co_ci_u32` 要读它，中间插一条 `s_wait_alu depctr_va_vcc(0)`（ISA 5.7 节）。
- `s_clause 0x1` 让后面两条同类访存连着发，中间不插别的 wave 的同类指令（ISA 5.3 节）。
- 这三类都不做运算、不访存，`hg.isa` 把它们归进「调度」，和等访存的 `s_wait_*cnt` 分开。

</DeepDive>

<DeepDive title="循环怎么转：每个 lane 的 $i$ 和整组的 start">

- HIP 的 add_loop：循环变量 $i$ 每个 lane 不一样。循环条件编成 `v_cmp_le_i32`，`s_or_b32` 记下做完的 lane，`s_and_not1_b32 exec_lo, exec_lo, …` 把它们关掉，`s_cbranch_execnz` 还有 lane 没做完就跳回去。
- Triton 的 add_loop：循环变量 start 整个 program 一样，用 `s_add_co_i32`、`s_cmp_lt_i32` 在标量单元里算，`s_cbranch_scc1` 跳回去；最后一块越界的 lane，交给 buffer 指令的范围检查。
- 两种循环在探索三「一个 wave 在路上的读」的列表里都看得到；`hg.isa` 数在路上的读时不跟着跳转走，循环只按写下的顺序数一遍。

</DeepDive>

<DeepDive title="样例从哪来">

- 两条路线的样例都用 Notebook 里的源码，在参考机器上照 `hg.isa` 的做法编出来（`scripts/course/isa-samples.py`，{{ SAMPLE_DATE }}）：HIP 用 {{ TOOLS.hip }}，Triton 用 {{ TOOLS.triton }}，目标 {{ ARCH }}。Triton 照实际启动时的特化编译：指针 16 字节对齐、张量不超过 2 GB，$n$ 是 16 的倍数。
- 用的编译器和这一关参考记录里 `hg.isa` 用的是同一个，指令一样；编译这一步不要 GPU。换个 ROCm、Triton 版本，指令可能不一样；在你的卡上，以 Notebook 里 `hg.isa` 打印的为准。

</DeepDive>

## 挑战：wave 一样少，读得更多

挑战在实验室 Notebook 里做：一组只有一个 wave，组数等于 SIMD 数，让每个 wave 一圈同时在路上的读多起来。{{ PREV.code }} 关的挑战在示意模型里排指令；这一关在真卡上改源码，用汇编验收。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '同时读得更多', '快一倍以上']" unordered note="">
<template #star1>

- **怎么查**：用七个长度校验：有比一轮还短的、凑不满整圈的、要转很多圈的；`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **看哪里**：`hg.isa` 从汇编里数的同时在路上的读，你的版本要到 add_loop 的 4 倍。

</template>
<template #star3>

- **怎么比**：计时。wave 一样少，耗时不到 add_loop 的一半。

</template>
</StarGoals>

<RouteBlock route="hip">

**一圈多读几个**：改 `add_more` 里标了 TODO 的地方：在原来的循环前面加一个一圈算 4 个的循环，先把 8 个数都读进寄存器，再加、再写；凑不满 4 个的尾巴，留给后面那个一圈算一个的循环。只展开循环、读写交错着来，汇编里多半还是读两条等一次：编译器不知道 `out` 和 `a`、`b` 不重叠，写 `out` 可能改掉后面要读的数。

**用汇编验收**：`hg.isa(add_more, listing=False)` 只打印第一段：VGPR 个数、每类指令几条、同时在路上的读。读多了却没快多少，去掉 `listing=False`，看 `s_wait_loadcnt` 等在哪里。

</RouteBlock>
<RouteBlock route="triton">

**一圈多读几个**：一个 program 只有一个 wave。改 `add_more` 的 `BLOCK`：`BLOCK` 越大，每个 lane 一圈读的数越多，读也越宽，从 `buffer_load_b32` 换成 `_b64`、`_b128`，再多就是好几条 `_b128`。TTGIR 布局里的 `sizePerThread` 写着每个线程拿几个连续的数。

**用汇编验收**：`hg.isa(add_more(...), listing=False)` 只打印第一段：VGPR 个数、每类指令几条、同时在路上的读。读多了却没快多少，去掉 `listing=False`，看 `s_wait_loadcnt` 等在哪里。

</RouteBlock>

比的是同一张卡、同一个编译器编出的两个版本，和你的卡多快无关。一圈读得越多，要的 VGPR 也越多，寄存器够几个 wave 分，{{ OCCUPANCY.code }} 关细算。

参考记录里，两条路线的参考解（HIP 一圈先读 8 个数再写 4 个，Triton 的 `BLOCK` 改成 128）都拿到三颗星：每个 lane 在路上的读是 {{ H.hip.challenge.inflight }} 字节，add_loop 的 4 倍；速度是原来的 {{ times(H.hip.challenge.base, H.hip.challenge.mine) }} 倍（HIP）、{{ times(H.triton.challenge.base, H.triton.challenge.mine) }} 倍（Triton）。

<LabCard />

## 你现在能……

- 用 `hg.isa`（HIP 背后是 hipcc 的 `-S`，Triton 是编好的 kernel 的 `asm`）把自己的 kernel 编成汇编，按 `.loc` 把指令对回源码的每一行
- 看指令的开头分出标量和向量、运算和访存，说出一个数为什么放在 SGPR 或 VGPR，exec 掩码怎样让不满足条件的 lane 不干活
- 找出 kernel 在哪里等数据：`s_wait_loadcnt N` 等的是什么，一个 lane 同时有多少字节的读在路上

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：汇编写的是 kernel 打算怎么做。下一关用 rocprofv3 的硬件计数器和指令追踪，看它在真卡上实际花了多少周期、在哪里等。

- 回到基础：[{{ LATENCY.code }}「{{ LATENCY.title }}」](/novice/latency-hiding/)用模拟器讲多住几个 wave 怎样盖住等待；[{{ ROUTE.code }}「{{ ROUTE.title }}」](/forge/route-advanced/)讲 add_loop 和 wave 的派法。
- 深入一层：<a :href="ISA">RDNA4 指令集手册</a> 3.5.3.4 节（wave 开始时的寄存器）、5.7 节（计数器和等待）、9.4.1 节（buffer 的范围检查）；<a :href="LLVM_AMDGPU">LLVM 的 AMDGPU 后端文档</a>（kernel descriptor、参数的 metadata）。

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-read-isa/hip-rx-9070-xt-2026-12-23">这一关的参考记录，HIP 路线：探索三 few 和 full 的耗时，挑战参考解的在路上的读和耗时。对照视图、条数和「在路上的读」所用的汇编样例，在参考机器上用同一个编译器（{{ TOOLS.hip }}）编出，和这条记录里 hg.isa 打印的一样。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-read-isa/triton-rx-9070-xt-2026-12-23">这一关的参考记录，Triton 路线：同上，汇编样例用 {{ TOOLS.triton }} 编。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/hip-rx-9070-xt-2026-12-23">探索三的「参考记录」：{{ ROUTE.code }} 关在 {{ REF.name }}上 <RichText text="$n = 2^{26}$" /> 时 add_loop、add_pair 和派满的 vector add 的耗时，HIP 版见这一条，Triton 版见下一条。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/triton-rx-9070-xt-2026-12-23">{{ ROUTE.code }} 关 Triton 路线的参考记录：program 数 64、<code>num_warps = 1</code> 时 <code>BLOCK = 128</code> 和 1024 的耗时，以及派满的 vector add。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tr2-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tr2-hello__art {
  flex: none;
}

.tr2-hello__line {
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
.hg-shell.is-plain .tr2-hello__art {
  display: none;
}

.hg-shell.is-plain .tr2-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}

/* 八类指令：宽屏三列（类别、开头、做什么），窄屏叠成两行，不挤成一列一个字。 */
.tr2-kinds {
  margin: 12px 0 20px;
  padding: 0;
  list-style: none;
}

.tr2-kinds li {
  display: grid;
  grid-template-columns: 5.5em minmax(0, 1fr);
  gap: 2px 12px;
  margin: 0;
  padding: 8px 0;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
}

.tr2-kinds__name {
  white-space: nowrap;
}

.tr2-kinds__prefix {
  justify-self: start;
  overflow-wrap: anywhere;
}

.tr2-kinds__what {
  grid-column: 2;
  color: var(--hg-ink-2);
  font-size: 15px;
}

@media (min-width: 760px) {
  .tr2-kinds li {
    grid-template-columns: 5.5em 15em minmax(0, 1fr);
  }

  .tr2-kinds__what {
    grid-column: auto;
  }
}
</style>

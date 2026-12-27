---
layout: stage
stage: forge-reduction-practice
newTerms: [wave-reduction, two-stage-reduction, identity-element]
evidence: mixed
description: 把 2²⁶ 个数合成一个：从每个元素一次原子加起步，一轮改一处，先在组里用 wave 内交换和 LDS 合起来，再改成每组只交一个数的两阶段归约；挑战把求和换成求最大值，和 torch.amax 比有效带宽。
---

<script setup>
import { withBase } from 'vitepress'
import { isPublished, neighborsOf, stageById, stageHref } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import SameAddress from './scenes/SameAddress.vue'
import WaveSum from './scenes/WaveSum.vue'
import RoundBook from './scenes/RoundBook.vue'
import {
  FIXED_MULTIPLE_DEFAULT, GROUP_THREADS, N, N_EXPONENT, QUEUE_X, STAGE_ID, WAVE, X_BYTES, fullGroups, shuffleCount,
} from './reduction.ts'
import { BOOK_DEVICE } from '../route-advanced/launch.ts'
import { countText, powerText } from '../roofline/roofline.ts'

const S = STAGE_ID
const GOAL = '把两阶段的求和改成求最大值：七种长度都算对，有效带宽追上同一张卡上的 torch.amax。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const FUSION = stageById('forge-fusion')
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const ROUTE = stageById('forge-route-advanced')
const READ_ISA = stageById('trial-read-isa')
const WAVE_COOP = stageById('trial-wave-cooperation')
// 新手村 1-10 上线了（draft / ready）才链接过去，还是占位页时只写名字。
const NOVICE = stageById('novice-reduction')
const NOVICE_OPEN = isPublished(NOVICE)
const NOVICE_HREF = withBase(stageHref(NOVICE))

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const L2 = formatParam(HW.params.l2Cache)
const IC = formatParam(HW.params.infinityCache)
// 实验档案馆的参考记录在这张卡上测（R-03），硬件参数同样从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const REDUCE_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/reduce_f32.hip')
const LAB_PY = githubUrl('notebooks/common/src/hello_gpu/lab.py')

// Notebook 的数据和几轮按代码数出来的数（reduction.ts）。
const BIG = powerText(N_EXPONENT)
const BIG_COUNT = countText(N)
const X_MIB = X_BYTES / 2 ** 20
const SHUFFLES = shuffleCount(WAVE)
const BLOCK_ATOMICS = { hip: countText(fullGroups('hip')), triton: countText(fullGroups('triton')) }
const FIXED_GROUPS = FIXED_MULTIPLE_DEFAULT * BOOK_DEVICE.cus
// 编译器先在 wave 里合一次（原理一节的 DeepDive，参考机器上看过编译出的指令）：每 WAVE 个数还剩一次原子加。
const PER_WAVE_ATOMICS = countText(N / WAVE)

const qQueue = `\`x\` 有 ${BIG} 个数。每个线程执行一次 \`atomicAdd(out, x[i])\`，都加到同一个 \`out[0]\` 上，和是对的。这一轮的时间主要花在哪？`
const pQueue = [
  { label: `读 \`x\`：${X_MIB} MiB 要从显存读进来`, why: `读一遍 \`x\` 是五轮都要做的，谁也省不掉。几轮的差别在怎么合：这一轮的 ${BIG} 次加法，都落在同一个地址上。` },
  { label: '排队：同一个地址上的原子加，一次只做一个', correct: true, why: `几个线程对同一个地址做原子操作，按不确定的顺序一个接一个做（HIP 文档）。源码里有 ${BIG} 次，就要排 ${BIG} 次；读 \`x\` 的时间每一轮都一样。` },
  { label: `派线程：${BIG} 个线程太多了`, why: `${ROUTE.code} 派满组的 vector add 也是 ${BIG} 个线程。多出来的是每个线程都要和别人抢同一个 out[0]。` },
  { label: '我不确定', why: '不确定也没关系，「探索一」把 8 个线程的原子加一步一步走一遍。' },
]

// 检查点第 2 题：同一个 block_sum 换到 wave 64 的卡上。
const WIDE = 64
const WIDE_STEPS = shuffleCount(WIDE)
const WIDE_WAVES = GROUP_THREADS / WIDE

const checkpoint = [
  {
    q: '两阶段归约改成求最小值。累加的起点、没有数的位置，该拿什么？',
    options: [
      { label: '0：和求和一样', why: '数全是正的时候，0 比谁都小，最小值就成了 0。起点要拿一个和谁比都不会更小的数。' },
      { label: '$+\\infty$：HIP 写 INFINITY，Triton 写 float("inf")', correct: true, why: '取小的那个时，$+\\infty$ 和谁比都输，不改变结果：它是取小的单位元。没有数的位置拿它顶上，就混不进结果里。' },
      { label: '$-\\infty$：和求最大值一样', why: '$-\\infty$ 比谁都小，取小的时候它总是赢：最后的最小值就成了 $-\\infty$。' },
    ],
  },
  {
    q: `同一个 block_sum 拿到 wave ${WIDE} 的卡上跑（gfx9 的卡，warpSize 是 ${WIDE}），一组还是 ${GROUP_THREADS} 个线程。wave 内交换要几步？LDS 里放几个 wave 的和？`,
    options: [
      { label: `${WIDE_STEPS} 步，${WIDE_WAVES} 个`, correct: true, why: `$d$ 从 ${WIDE / 2} 开始减半，到 1 一共 ${WIDE_STEPS} 步。$${GROUP_THREADS} / ${WIDE} = ${WIDE_WAVES}$ 个 wave，LDS 里 ${WIDE_WAVES} 格。代码里写的是 warpSize，不用改。` },
      { label: `${SHUFFLES} 步，${GROUP_THREADS / WAVE} 个`, why: `这是 wave ${WAVE} 的数。warpSize 是 ${WIDE} 时，$d$ 从 ${WIDE / 2} 开始，多一步；一组的 wave 也只剩 ${WIDE_WAVES} 个。` },
      { label: `${WIDE_STEPS} 步，${GROUP_THREADS / WAVE} 个`, why: `wave 内交换是 ${WIDE_STEPS} 步没错。可一个 wave 有 ${WIDE} 个线程，${GROUP_THREADS} 个线程只有 ${WIDE_WAVES} 个 wave。` },
    ],
  },
  {
    q: '有人想把两阶段写成一个 kernel：每组写完自己的 partial，接着 __syncthreads()，再让第 0 组的线程 0 把所有 partial 加起来。行不行？',
    options: [
      { label: '行：__syncthreads() 等全部线程都写完', why: '__syncthreads() 只等同一组的线程。第 0 组走过它时，别的组可能还没算完，甚至还没住进 CU。' },
      { label: '不行：别的组的 partial 可能还没写', correct: true, why: '组和组之间没有这样的屏障。组数比整张卡住得下的多时，后面的组要等前面的走了才开始。常见的做法是结束这个 kernel，下一个 kernel 再合：kernel 结束时，每一组都写完了。' },
      { label: '行，只要把 partial 放进 LDS', why: 'LDS 只有本组看得见，第 0 组读不到别的组的 LDS。组和组之间只能经过显存交接。' },
    ],
  },
]
</script>

# 2-8 归约实战

<div class="rp-hello">
  <Mascot class="rp-hello__art" :size="64" />
  <p class="rp-hello__line">都挤到同一格去加，就得排队。先在组里合好，每组只交一个数。</p>
</div>

{{ FUSION.code }} 关的逐元素运算，一个线程管一个数，谁也不用等谁。[归约](/handbook/#reduction)要把 $n$ 个数合成一个，线程之间得交接。这一关从最直接的写法起步，一轮改一处，每轮记下耗时和有效带宽。

两条路线做同一道题：先求和，挑战里换成求最大值。HIP 路线自己写 wave 内交换和 LDS；Triton 路线写 `tl.sum`，编译器生成同样的几步。硬件上发生了什么，两条路线共用一套讲解。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七种长度是不是都算对，数全是负的也要对；★2、★3 和同一张卡上的 `torch.amax` 比。两边都只读一遍 `x`，耗时之比就是有效带宽之比。

</Mission>

## 热身：时间花在哪？

Notebook 的数据是 <RichText :text="BIG" /> 个 -8 到 8 的整数，存成 FP32，一共 {{ X_MIB }} MiB。最直接的求和：每个线程把自己的数原子加到同一个 `out[0]` 上。

<Predict :stage="S" id="rp-p-queue" :question="qQueue" :options="pQueue">

「探索一」把 8 个线程的原子加一步一步走一遍。

</Predict>

## 探索一：抢同一个地址

几个线程往同一个地址加数：普通的 `+=` 会丢数，[原子操作](/handbook/#atomic)不丢，代价是排队。`+=` 是三步：读 `out[0]`，加上 `x[i]`，写回去。几个线程同时做这三步，就是[数据竞争](/handbook/#race-condition)。

<SameAddress />

原子加把读、加、写一次做完，同一个地址上一次只做一个。{{ QUEUE_X.length }} 个数排 {{ QUEUE_X.length }} 步；Notebook 里 <RichText :text="BIG" /> 个数，源码里就有 {{ BIG_COUNT }}次原子加排在 `out[0]` 上。

<RouteBlock route="hip">

**每个元素一次原子加**：Notebook 用 `%%hip` 的 `reduce_f32` 写法：kernel 只有一个输入 `x`，派 $\lceil n / 256 \rceil$ 组，`out` 每组一格，不给 `out` 就新建一个全 0 的（<a :href="REDUCE_TEMPLATE">reduce_f32.hip</a>）。这一版只用到 `out[0]`：

```cpp
__global__ void atomic_sum(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);  // 读 out[0]、加上 x[i]、写回，一次做完
}
```

</RouteBlock>
<RouteBlock route="triton">

**每个元素一次原子加**：`tl.atomic_add` 的第一个参数是一块指针，这里每个都指向 `out[0]`；`out` 由调用的函数新建，全是 0：

```python
@triton.jit
def atomic_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.atomic_add(out_ptr + tl.zeros_like(offsets), x, mask=mask, sem="relaxed")
```

`sem="relaxed"` 只要求每次加都不丢，不要求和别的读写排先后。不写时是 `acq_rel`，每次原子加还要额外保证读写的先后顺序（[Triton 文档：atomic_add](https://triton-lang.org/main/python-api/generated/triton.language.atomic_add.html)）。

</RouteBlock>

Notebook「抢同一个地址」一段用 `hg.rounds` 记第一轮：先算两遍，都和 `x.sum()` 逐位相同才计时。看 atomic 那一行的「带宽 GB/s」，和 {{ ROOF.code }} 测的峰值带宽比一比。

实验档案馆的参考记录（{{ REF.name }}）里，atomic 这一轮 HIP 版 143.7 ms，Triton 版 143.6 ms，带宽都是 1.9 GB/s。开跑前 `hg.peak()` 测的峰值带宽是 567.3 GB/s，这一轮只到它的 0.3%，时间几乎都花在排队上。

## 探索二：先在组里合起来

少排队的办法：每组先把自己的数合成一个，再原子加一次。组里分两步合：一个 wave 里的 lane 直接交换寄存器，几个 wave 之间经过 [LDS](/handbook/#lds)。

<WaveSum />

一个 wave 的 {{ WAVE }} 个数，[wave 内归约](/handbook/#wave-reduction)（wave-level reduction）{{ SHUFFLES }} 步合完：不占 LDS，也不用 `__syncthreads()`。几个 wave 之间才要 LDS 和一次[同步屏障](/handbook/#barrier)。`out[0]` 上的原子加，源码里从 {{ BIG_COUNT }}次少到 {{ BLOCK_ATOMICS.hip }}次（Triton 版 {{ BLOCK_ATOMICS.triton }}次）。

<RouteBlock route="hip">

**组里怎么合**：`__shfl_down(v, d)` 取往后第 $d$ 个 lane 的 `v`。$d$ 从 `warpSize / 2` 开始，每步减半，减到 1 为止：

```cpp
__global__ void block_sum(const float* x, float* out, int n) {
    extern __shared__ float lds[];  // reduce_f32 给每组 blockDim.x 个 float 的 LDS
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.0f;  // 没有数的线程拿 0：加 0 不改变和
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);  // wave 内
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;  // 每个 wave 的和放进 LDS
    __syncthreads();  // 等这一组的 wave 都放好
    if (threadIdx.x == 0) {  // 线程 0 手里是第 0 个 wave 的和，再加上别的 wave 的
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];
        atomicAdd(out, v);  // 每组只原子加一次
    }
}
```

</RouteBlock>
<RouteBlock route="triton">

**组里怎么合**：只写 `tl.sum`。Triton 3.8.0 把它编译成同样的几步：每个线程先合自己手里的几个数，再在 wave 内交换，跨 wave 时经过 LDS（[ReduceOpToLLVM.cpp](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp)）。一块 1024 个数、4 个 wave，一个线程手里 8 个：

```python
@triton.jit
def block_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)  # 没有数的位置拿 0：加 0 不改变和
    tl.atomic_add(out_ptr, tl.sum(x, axis=0), sem="relaxed")  # 先在组里合成一个数，每组只原子加一次
```

</RouteBlock>

Notebook「先在组里合起来」一段记第二轮。看「比上一轮快」那一列：原子加少了这么多，快了几倍？离峰值带宽还差多少？

参考记录里，block 这一轮 HIP 版 17.51 ms、15.3 GB/s，比 atomic 快 8.21 倍；Triton 版 4.4 ms、61.0 GB/s，快 32.6 倍。离峰值带宽还远：HIP 版只到 2.7%，Triton 版 10.8%。Triton 版快得多，是因为一个 program 管 1024 个数，原子加只有 HIP 版的四分之一。

按次数平摊，每次原子加都是 66 ns 上下：atomic {{ PER_WAVE_ATOMICS }}次 144 ms，HIP 版 block {{ BLOCK_ATOMICS.hip }}次 17.5 ms，Triton 版 block {{ BLOCK_ATOMICS.triton }}次 4.40 ms。atomic 那一轮不按 {{ BIG_COUNT }}次算：编译器先在 wave 里合过，{{ WAVE }} 个数才原子加一次（原理一节的「编译器先替你合了一次？」）。所以源码里的原子加少到 1/256，HIP 版只快了 8 倍多。

## 探索三：每组只交一个数

剩下的原子加照样排在同一个地址上。第三轮不再原子加：每组把自己的和写进 `out` 里自己的那一格，叫 partial；第二个 kernel 再把 partial 合成一个。这就是[两阶段归约](/handbook/#two-stage-reduction)（two-stage reduction）。

第二阶段只派一组，用的还是同一个 kernel，要合的数换成了 partial。所以 kernel 里加了 {{ ROUTE.code }} 的[网格跨步循环](/handbook/#grid-stride-loop)：组数少时，一个线程先在寄存器里加好几个数。

<RouteBlock route="hip">

**两个阶段**：`partial_sum` 在组里怎么合，同 `block_sum`，只有开头的循环和最后一行不一样：

```cpp
__global__ void partial_sum(const float* x, float* out, int n) {
    extern __shared__ float lds[];
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += x[i];  // 组数少时，一个线程隔一轮（全部线程数）取一个数，先在寄存器里加起来
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];
        out[blockIdx.x] = v;  // 每组写自己的那一格：不用原子加
    }
}
```

`grid_limit` 限组数，不写就派满 $\lceil n / 256 \rceil$ 组：

```python
def two_stage(x, groups=None, stage=partial_sum):
    partials = stage(x, grid_limit=groups)  # 第一阶段：每组写一格 partial
    return stage(partials, grid_limit=1)[0]  # 第二阶段：只派一组，同一个 kernel 把 partial 合成一个
```

派满组和组数定死，partial 差多少？一轮轮记下来：

<RoundBook route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**两个阶段**：`acc` 这一块有 `BLOCK` 个格子，循环里各加各的，最后 `tl.sum` 合成一个：

```python
@triton.jit
def partial_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)  # 块里每个位置先各加各的
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):  # 组数少时，一组读好几块
        offsets = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))  # 每组写自己的那一格：不用原子加
```

`partial_sum(x, groups)` 派 groups 个 program，不写就派满 $\lceil n / 1024 \rceil$ 个，返回每组一格的 `out`：

```python
def two_stage(x, groups=None, stage=partial_sum):
    partials = stage(x, groups)  # 第一阶段：每组写一格 partial
    return stage(partials, 1)[0]  # 第二阶段：只派一组，同一个 kernel 把 partial 合成一个
```

派满组和组数定死，partial 差多少？一轮轮记下来：

<RoundBook route="triton" />

</RouteBlock>

派满组时，每组只读 256 个数（Triton 版 1024 个），组里的合并每组都要做一遍；第二阶段那一组要合的 partial 和组数一样多，只有一个 CU 在干活。组数定死在每个 CU {{ FIXED_MULTIPLE_DEFAULT }} 组（本书的卡上 {{ FIXED_GROUPS }} 组），一个线程先在寄存器里加上千个数，partial 只剩 {{ FIXED_GROUPS }} 个。Notebook「每组只交一个数」一段记 two_stage、fixed 和 torch 的 `x.sum()` 三轮：fixed 比 two_stage 快几倍？离 torch 还差多少？

参考记录里，HIP 版 two_stage 0.8831 ms、304.0 GB/s，比 block 快 19.8 倍，到峰值带宽的 53.6%。fixed 又快 1.99 倍：0.4437 ms、605.0 GB/s，是峰值带宽的 106.7%，和 torch 的 0.4429 ms 差不到 1%。超过 100% 不是算错：`hg.peak()` 的峰值是拷贝测出来的，又读又写；归约只读 `x`，能比它高。

Triton 版一个 program 管 1024 个数，派满组时组数和 partial 都只有 HIP 版的四分之一：two_stage 已经到 600.4 GB/s（0.4471 ms），比 block 快 9.84 倍。fixed 再快 1.04 倍：0.4304 ms、623.7 GB/s（峰值带宽的 109.9%），比 torch 的 0.4424 ms 还短。

## 原理：合并放在哪一层

合并越早在寄存器里做完，碰共享位置的次数越少，归约就越快。从里到外四层，越往外越贵：

- **线程自己**：一个线程循环着读好几个数，在寄存器里加起来。不和谁交接，最便宜。
- **一个 wave 里**：lane 一起走，`__shfl_down` 直接读别的 lane 的寄存器，不占 LDS，不用同步。{{ WAVE }} 个数 {{ SHUFFLES }} 步。
- **一组里**：几个 wave 要交接，就把各自的和放进 LDS，用 `__syncthreads()` 等齐。LDS 只有本组看得见。
- **组和组之间**（跨块合并）：没有同步屏障能等齐别的组，只能经过显存。一种是原子加到同一个地址：同一个地址上的原子操作一个接一个做，次数越多排得越久。另一种是每组写一格 partial，下一个 kernel 再合：kernel 结束时，每一组都写完了。

求最大值用同一套四层，只换两样：两个数怎么合成一个，从相加换成取大的那个；没有数的位置拿什么，从 0 换成[单位元](/handbook/#identity-element)（identity element）$-\infty$。

<ConceptCard term="wave-reduction" code="v += __shfl_down(v, d)">

$d$ 从 wave 大小的一半开始，每步减半：后一半 lane 的数加到前一半上，$\log_2(\text{wave 大小})$ 步后 lane 0 手里是和。别的 lane 照样做，结果没人用。Triton 的 `tl.sum` 到了 wave 这一层，做的也是这件事。

</ConceptCard>

<ConceptCard term="two-stage-reduction" code="stage(stage(x), 1)">

第一阶段每组只写自己的那一格，不碰别人的，不用原子加。两个 kernel 之间经过显存交接，和 {{ FUSION.code }} 的中间结果一样；组数定死在 CU 数的几倍，partial 只有几百个，这一写一读可以不计。

</ConceptCard>

<ConceptCard term="identity-element" code="0.0f · -INFINITY">

累加的起点也要拿它。拿错了就会混进结果：求最大值时拿 0 顶上，数全是负的，0 就成了最大值。

</ConceptCard>

<DeepDive title="出处：原子加、wave 内交换和 tl.sum">

- 几个线程对同一个地址做原子操作，按不确定的顺序一个接一个做（[HIP 文档：Atomic functions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#atomic-functions)）。所以原子加的和总是对的，谁先谁后不一定。
- `__shfl_down(var, delta)` 读第 `laneIdx + delta` 个 lane 的 `var`，超出 wave 的就拿自己的；wave 里的线程交换数不用显式同步。warpSize 在 gfx9 上是 64，gfx10 起是 32（[HIP 文档：Warp shuffle functions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#warp-shuffle-functions)）。
- `reduce_f32` 派 $\lceil n / \text{block} \rceil$ 组，`grid_limit` 只往少里限；每组给 block 个 float 的动态 LDS，kernel 里用 `extern __shared__ float lds[]` 接（<a :href="REDUCE_TEMPLATE">reduce_f32.hip</a>）。
- Triton 3.8.0 的 `tl.sum`：先在每个线程里合，再在 wave 内合；还要跨 wave 时，经过 LDS 换一次排布，再在 wave 内合（[ReduceOpToLLVM.cpp](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp)）。
- `hg.rounds` 每轮先算两遍，两遍都和参考答案逐位相同才计时；第一遍对、第二遍错，多半是原子加之前没把 `out` 清零（<a :href="LAB_PY">lab.py</a>）。数据是 -8 到 8 的整数，加到哪一步都远小于 $2^{24}$，FP32 能精确表示，所以谁先加都一样。

</DeepDive>

<DeepDive title="编译器先替你合了一次？">

- LLVM 的 AMDGPU 后端有一步 atomic optimizer：一个 wave 里的 lane 往同一个地址原子加时，先在 wave 内把数合起来，只由一个 lane 发一次原子加。LLVM 20.1.0 里它默认开着，float 的加法也在内（[AMDGPUAtomicOptimizer.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.0/llvm/lib/Target/AMDGPU/AMDGPUAtomicOptimizer.cpp)）。
- 示意图统计的是「源码里」的原子加。在参考机器（{{ REF.name }}，也是 {{ HW.params.gfx.value }}）上看过编译出的指令，两条路线都先在 wave 里合了：每 {{ WAVE }} 个数还要排一次，<RichText :text="BIG" /> 个数是 {{ PER_WAVE_ATOMICS }}次。试炼场 {{ READ_ISA.code }}「{{ READ_ISA.title }}」讲怎么看编译出的指令。
- hipcc（ROCm 10.0.0）编的 `atomic_sum`，先把各 lane 的数一个个读出来加好，再由一个 lane 发一次原子加，每个 wave 一次。Triton 3.8.0 编的 `atomic_kernel`，一个线程手里 8 个数，每个都先在 wave 里合好，再由一个 lane 原子加。
- HIP 的 float `atomicAdd` 默认生成「安全」的版本，有的卡上用比较并交换的循环来做；编译时加 `-munsafe-fp-atomics` 才允许换成更快的硬件指令（[HIP 文档：Unsafe floating-point atomic operations](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#unsafe-floating-point-atomic-operations)）。hello_gpu 编译时只带 `-O3`，参考机器上编出来的已经是硬件的 `global_atomic_add_f32`，没有比较并交换的循环；Triton 3.8.0 发的也是这条指令。

</DeepDive>

<DeepDive title="示意图简化了什么">

- 探索一：普通加最后留下谁的数不一定，图里画成最后一个；原子加谁先谁后也不一定，图里按线程号排。一步只表示先后，不是时间。
- 探索二只画 wave 0；别的 wave 同时做同样的 {{ SHUFFLES }} 步。Triton 版一个线程手里有好几个数，先在线程里合，图里没画这一步。
- 探索三按代码统计组数、每组读几个数、源码里的原子加和 partial，不是计时。住满按 {{ ROUTE.code }} 的算法算，只看 wave 的名额；「读一遍 `x` 最快多久」按 {{ ROOF.code }} 的峰值算，用的是标称峰值时标着「示意」。
- 这一关的 `x` 有 {{ X_MIB }} MiB，比 {{ HW.name }} 的 L2（{{ L2 }}）和 Infinity Cache（{{ IC }}）都大，每一轮都要从显存读 `x`。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先把求和改成求最大值，再和 `torch.amax` 比速度。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '达到 torch 的八成', '追上 torch']" note="">
<template #star1>

- **做什么**：把两阶段的求和改成求最大值。`partial_max` 照着 `partial_sum` 写。
- **改哪里**：标了 TODO 的地方。合并从相加换成取大的那个，起点和没有数的位置换成单位元 $-\infty$。
- **怎么查**：`hg.check` 校验七个长度，参考答案是 `torch.amax`：有只有一个数的、不到一个 wave 的、比一轮多一个的，也有要读好多轮的。

</template>
<template #star2>

- **怎么比**：`hg.compare` 比 `torch.amax(x)` 和你的两阶段求最大值。
- **看哪里**：「相对 torch」那一列，是 $\text{torch 的耗时} / \text{你的耗时}$，不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：还是「相对 torch」那一列，不小于 0.95 就拿到。

</template>
</StarGoals>

校验前数都先减去 10，全成了负数。没有数的位置要是拿 0 顶上，0 就成了最大值，这样的错一定查得出来。没改 TODO 时 `partial_max` 算的还是和，只有长度 1 碰巧对。

<RouteBlock route="hip">

**换成求最大值**：四处 TODO。取大的那个用 `fmaxf`，$-\infty$ 写成 `-INFINITY`；wave 内那一步写成 `v = fmaxf(v, __shfl_down(v, d))`：

```cpp
__global__ void partial_max(const float* x, float* out, int n) {
    extern __shared__ float lds[];
    float v = 0.0f;  // TODO：起点换成单位元 -INFINITY
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += x[i];  // TODO：换成取大的那个：v = fmaxf(v, x[i]);
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);  // TODO：同上
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];  // TODO：同上
        out[blockIdx.x] = v;
    }
}
```

</RouteBlock>
<RouteBlock route="triton">

**换成求最大值**：四处 TODO。取大的那个用 `tl.maximum`，组里合用 `tl.max`，$-\infty$ 写成 `float("-inf")`：

```python
@triton.jit
def partial_max_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)  # TODO：起点换成单位元：tl.full([BLOCK], float("-inf"), tl.float32)
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)  # TODO：没有数的位置也拿单位元
        acc += x  # TODO：换成取大的那个：acc = tl.maximum(acc, x)
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))  # TODO：tl.sum 换成 tl.max
```

</RouteBlock>

和 torch 比的单元两条路线一样。两边都只读一遍 `x`，读的字节一样多：

```python
result = hg.compare(
    {"torch": lambda: torch.amax(x), "mine": lambda: two_stage(x, groups, stage=partial_max)},
    bytes_moved=4 * n,  # 读一遍 x
)
metrics = result.metrics("mine")
```

Notebook 里 `groups` 先取 CU 数的 {{ FIXED_MULTIPLE_DEFAULT }} 倍。不够快就换组数：改成 CU 数的 2、8 或 16 倍，校验和比较的单元都重新运行。

参考记录里，挑战填参考解，组数不改，七个长度都对。HIP 版 mine 0.4436 ms，`torch.amax` 0.4435 ms，相对 torch 1.00；Triton 版 mine 0.4307 ms，`torch.amax` 0.4421 ms，相对 torch 1.03。两条路线三颗星都拿到。

参考记录还换过组数。HIP 版一个线程一轮只读一个数，组数少了不够：CU 数的 1、2 倍只有 0.43、0.85，4、8 倍是 1.00，16 倍是 1.00。Triton 版一个 program 一轮读 1024 个数，组数少也够用：从 CU 数的 1 倍到 16 倍都在 1.01–1.03。

<LabCard />

## 你现在能……

- 说清原子加的代价在哪：同一个地址上的原子操作一个接一个做，次数越多排得越久
- 用 wave 内交换和 LDS 把一组的数合成一个，分清哪一步要同步、哪一步不用
- 用两阶段归约求和、求最大值：按 CU 数定组数，换合并的运算和单位元，用有效带宽和 torch 比

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：一行数据做两次归约。softmax 先求一行的最大值，再求指数和，两次都在一组里合。

- 回到基础：[旧版第 9 章 9.1、9.2 归约的数据依赖和求和树](/part2-kernels/chapter9/#reduction-dependency)：8 个数怎样两两合并、为什么是 $\log_2 N$ 轮，越界的位置为什么拿单位元。<template v-if="NOVICE_OPEN">新手村的 <a :href="NOVICE_HREF">{{ NOVICE.code }}「{{ NOVICE.title }}」</a>在 LDS 里做树状归约。</template><template v-else>新手村的 {{ NOVICE.code }}「{{ NOVICE.title }}」还在建设中。</template>
- 深入一层：[旧版第 9 章 9.4 HIP 与 Triton 优化路线](/part2-kernels/chapter9/#reduction-implementation)：同一个两阶段归约，HIP 路线比较 LDS 和 wave 内交换，Triton 路线调 program 数。试炼场的 {{ WAVE_COOP.code }}「{{ WAVE_COOP.title }}」再讲 shuffle、DPP 这些跨 lane 操作和 wave 级的扫描。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-reduction-practice/hip-rx-9070-xt-2026-12-23">组数、每组读几个数、源码里的原子加和 partial 按 Notebook 的代码统计，wave 内交换每一步按 __shfl_down 的定义算。「读一遍 <code>x</code> 最快多久」按 {{ ROOF.code }} 的峰值算：参考峰值是实验档案馆里 {{ ROOF.code }} 关的记录，导入带峰值的 GPU 卡片以后按你的卡算。探索一里普通加留下谁的数、原子加谁先谁后是示意。正文里五轮的耗时和带宽、mine 和 torch.amax 比是多少、换组数以后怎样，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了换组数的对比和三道练习。每次原子加 66 ns 上下，是拿这些耗时除以原子加的次数算的；编译出的原子加指令也在这台机器上看过（见档案条目的 note）。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-reduction-practice/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-7 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.rp-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.rp-hello__art {
  flex: none;
}

.rp-hello__line {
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
.hg-shell.is-plain .rp-hello__art {
  display: none;
}

.hg-shell.is-plain .rp-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

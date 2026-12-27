---
layout: stage
stage: forge-route-advanced
newTerms: [stream, num-warps, grid-stride-loop]
evidence: mixed
description: 同一个 vector add，换一种派法：HIP 在主机端写启动配置、查错、排进 stream，Triton 调 BLOCK、num_warps，再交给自动调参；再看每组多大、派几组、每个线程算几个，怎样决定一个 CU 住不住得满。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import LaunchCheck from './scenes/LaunchCheck.vue'
import WaveFill from './scenes/WaveFill.vue'
import GridStride from './scenes/GridStride.vue'
import {
  BOOK_DEVICE, HIP_BLOCK_DEFAULT, N, N_EXPONENT, SIMDS_PER_CU, SLOTS_PER_CU, SLOTS_PER_SIMD, STAGE_ID, coverage, grouped, shareText,
} from './launch.ts'
import { powerText } from '../roofline/roofline.ts'

const S = STAGE_ID
const GOAL = '让组数定死的 vector add 也能算完任意长度，再调每组的配置，组很少时也把这张卡用满。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const FIRST = stageById('forge-first-real-kernel')
const YOUR_GPU = stageById('forge-your-gpu')
const TIMING = stageById('forge-trusted-timing')
const LATENCY = stageById('novice-latency-hiding')
const OCCUPANCY = stageById('trial-occupancy')

// 本书的卡：CU 数出自 hardware.json；每条 SIMD 最多住几个 wave 和新手村模拟器同一个数（出处见 launch.ts 文件头）。
const HW = BOOK_DEVICE
const SLOTS = grouped(HW.cus * SLOTS_PER_CU)
const BIG = powerText(N_EXPONENT)
// 实验档案馆的参考记录在这张卡上测（R-02），硬件参数同样从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']
// hello_gpu 的源码在 GitHub 上的位置（同 LabCard 的「在 GitHub 查看」）。
const HIP_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/binary_f32.hip')
const LAB_PY = githubUrl('notebooks/common/src/hello_gpu/lab.py')

// 热身：组数定成 CU 数的 4 倍，每组 256 个线程，一个线程算一个（launch.ts 的 coverage）。
const WARM_GROUPS = 4 * HW.cus
const WARM = coverage(N, WARM_GROUPS, HIP_BLOCK_DEFAULT, false)
const WARM_SHARE = shareText(WARM.written, N)

const qFast = `$n = 2^{${N_EXPONENT}}$，他用自己写的计时循环测，比派满组的版本快了一大截。这么快可信吗？`
const pFast = [
  { label: '可信：组少了，派组的开销省下了', why: `$${WARM_GROUPS} \\text{ 组} \\times ${HIP_BLOCK_DEFAULT} \\text{ 个线程}$只有 ${grouped(WARM.written)} 个线程，一个只算一个，只盖住 ${BIG} 个元素里的 ${WARM_SHARE}。省下的是没做的活。` },
  { label: '可信：kernel 没改，结果也不会变', why: `下标还是 blockIdx.x * blockDim.x + threadIdx.x。组少了，最大的下标只到 ${grouped(WARM.written - 1)}，后面的元素没有线程碰。` },
  { label: '不可信：大部分元素没人算', correct: true, why: `只有开头 ${grouped(WARM.written)} 个元素写到了，其余 ${grouped(WARM.missing)} 个还是原来的数。快是因为活少了：hg.sweep 先校验再计时，这样的配置不计时。` },
  { label: '我不确定', why: '不确定也没关系，探索三把没写到的元素画出来。' },
]

const checkpoint = [
  {
    q: '一张 RDNA 3 的卡有 96 个 CU。逐元素 kernel 的组数定成 96，每组 256 个线程（wave 32），循环写对了。平均每个 CU 同时住几个 wave，占它最多能住的多少？',
    options: [
      { label: '8 个，占 1/4', correct: true, why: '$256 / 32 = 8$ 个 wave。一个 CU 有 2 条 SIMD，每条最多住 16 个，一共 32 个：8 个是四分之一。' },
      { label: '8 个，占一半', why: '一个 CU 不止 16 个位置：它有 2 条 SIMD，每条最多住 16 个，一共 32 个。' },
      { label: '256 个，住满了', why: '256 是线程数。wave 32 时，256 个线程排成 8 个 wave。' },
    ],
  },
  {
    q: '组数定死的循环版 vector add：2 组，每组 128 个线程，$n = 1000$。blockIdx.x = 1、threadIdx.x = 5 的线程，依次算哪几个下标？',
    options: [
      { label: '133、389、645、901', correct: true, why: '起点是 $1 \\times 128 + 5 = 133$。一轮是 $2 \\times 128 = 256$ 个，每次加 256，加到 1157 超过 $n$，停。' },
      { label: '133、261、389、517、645、773、901', why: '这是步长写成了 blockDim.x（128）。两组会重复算同一批下标：blockIdx.x = 0 的 5 号线程也会算到 133、261……' },
      { label: '5、261、517、773', why: '这是 blockIdx.x = 0 的 5 号线程。起点要加上 `blockIdx.x * blockDim.x`。' },
    ],
  },
  {
    q: '两个 stream：s1 上的 kernel 写 `y`，s2 上的 kernel 读 `y` 算 `z`。两次启动之间什么都没写。会怎样？',
    options: [
      { label: 's2 自动等 s1：同一张卡按启动的先后做', why: '只有同一个 stream 里的活按排队的顺序做，不同 stream 之间不保证先后。' },
      { label: '`z` 可能算错：s2 可能在 `y` 写完之前就读', correct: true, why: '要让 s2 等 s1：HIP 用事件加 hipStreamWaitEvent，PyTorch 用 s2.wait_stream(s1)。' },
      { label: '第二次启动时报错', why: '启动只查配置对不对，不查两个 stream 谁先谁后。这种错不报，结果时对时错。' },
    ],
  },
]
</script>

# 2-6 路线进阶

<div class="ra-hello">
  <Mascot class="ra-hello__art" :size="64" />
  <p class="ra-hello__line">同一份工作单，派几组、每组几个，由你来定。</p>
</div>

{{ FIRST.code }} 关的 vector add 已经算对了。这一关不改它算什么，改它怎么派：每组多大，派几组，每个线程算几个。派法决定了这张卡用不用得满。

两条路线调的东西不一样：HIP 在主机端写启动配置、查错、排进 [stream](/handbook/#stream)；Triton 调 `BLOCK` 和 [`num_warps`](/handbook/#num-warps)，再让[自动调参](/handbook/#autotune)挑。配置怎样影响硬件，两条路线共用一套讲解。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七个长度是不是都算完、没写到输出外面；★2、★3 拿有效带宽和你自己派满组的那一版比，只和同一张卡比。

</Mission>

## 热身：组数少了，就快了？

组数可以不跟着 $n$ 走。有人把 vector add 的组数定成 CU 数的 4 倍，在本书的卡上是 {{ WARM_GROUPS }} 组，每组 {{ HIP_BLOCK_DEFAULT }} 个线程。kernel 没改，一个线程还是算一个。

<Predict :stage="S" id="ra-p-fast" :question="qFast" :options="pFast">

探索三把这一行画出来。

</Predict>

## 探索一：启动配置

kernel 只写一个线程（Triton：一个 program）做什么。派几组、每组多大，是启动时交给 GPU 的配置：同一份 kernel，可以按很多种配置启动。

<RouteBlock route="hip">

**启动这一行**：三尖括号里依次是组数、每组线程数、动态 LDS 的字节数和 stream。Notebook 里的 `vector_add(x, y, out=out, block=256)` 由 hello_gpu 替你写这一行；主机端自己写是这样：

```cpp
hipStream_t side;
HIP_CHECK(hipStreamCreate(&side));                 // 另开一个 stream
int block = 256;                                   // 每组线程数
int groups = (n + block - 1) / block;              // 组数：n ÷ block，向上取整
vector_add<<<groups, block, 0, side>>>(d_a, d_b, d_out, n);
HIP_CHECK(hipGetLastError());                      // 启动不返回错误码，紧跟着查
HIP_CHECK(hipDeviceSynchronize());                 // 等 GPU 算完；运行中的错在这里报
HIP_CHECK(hipStreamDestroy(side));
```

**排队和等待**：同一个 stream 里的活按排队的顺序做，不同 stream 之间不保证先后。side 要读默认 stream 上生成的 `x`、`y`，就得先等它：Notebook 用 `side.wait_stream(...)`，HIP 里是 `hipStreamWaitEvent`。

**配置写错了**：`HIP_CHECK` 是 HIP 文档里的写法，返回的不是 `hipSuccess` 就打印错误和行号。配置错和运行中的错，报在不同的地方：

<LaunchCheck route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**启动这一行**：方括号里是启动网格，一个数就是派几个 program；`BLOCK` 是每块几个元素，`num_warps` 是一个 program 几个 wave（Triton 把 wave 叫 warp）。Triton 的教程常写 `BLOCK_SIZE`，这里沿用 {{ FIRST.code }} 的 `BLOCK`：

```python
def vector_add(a, b, out, BLOCK=1024, num_warps=4, programs=None):
    grid = (programs or triton.cdiv(a.numel(), BLOCK),)  # 不写 programs 就派满
    add_kernel[grid](a, b, out, a.numel(), BLOCK=BLOCK, num_warps=num_warps)
    return out
```

**排队和等待**：Triton 的启动也排进 PyTorch 当前的 stream，交出去就返回。同一个 stream 里的活按顺序做；`torch.equal` 要把结果拿回 CPU，会先等 GPU 算完。

**配置写错了**：`BLOCK`、`num_warps` 在编译时就定死了，换一组就另编一份。写错了，多半在编译这一步或更早就报：

<LaunchCheck route="triton" />

</RouteBlock>

配置写错，报得早：HIP 在启动前后就报，Triton 在编译时就报。kernel 跑起来以后的错要等到同步才报：报错的那一行，不一定是出错的那一行。Notebook「动手」的「启动配置」一段，各跑一次对的、一次错的。

## 探索二：每组多大

每组多大，定下一组有几个 wave；组数乘每组的 wave 数，就是一共派出的 wave。wave 要住进 CU 才能算：一个 CU 有 {{ SIMDS_PER_CU }} 条 SIMD，按每条最多住 {{ SLOTS_PER_SIMD }} 个 wave 算，本书的卡一共住得下 {{ SLOTS }} 个。

<RouteBlock route="hip">

**换每组的大小**：Notebook 用 `hg.sweep` 把 block 从 32 试到 1024，一个线程还是算一个元素。换一换，看一个 CU 里住着几组：

<WaveFill route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**换每组的大小**：Notebook 用 `hg.sweep` 把 `BLOCK`、`num_warps` 各试三个值。`BLOCK` 定一块几个元素，`num_warps` 定一个 program 几个 wave，两个合起来定每个线程算几个：

<WaveFill route="triton" />

</RouteBlock>

派满组时，派出的 wave 比整张卡住得下的多好几倍：住满一批，做完的走，后面的补进来。配置改的是一组几个 wave、一共派多少组、每个 wave 干多少活。

`hg.sweep` 打印的表就是这几列，再加上耗时和带宽。实验档案馆的参考记录（{{ REF.name }}）里没有哪一行明显慢：HIP 版 block 从 32 到 1024 都在 612 GB/s 上下，Triton 版九种配置在 588–612 GB/s，最慢的也有最快的 96%。

## 探索三：组数定死以后

组数也可以按这张卡来定：比如每个 CU 派 4 组，数据再多也是这么多组。kernel 不改，就有元素没人算。

<RouteBlock route="hip">

**一轮管多少**：组数定死，一轮的线程数就是 `gridDim.x * blockDim.x`，组数乘每组线程数。一个线程只算一个，一轮以外的元素没人碰：

<GridStride route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**一轮管多少**：program 数定死，一轮管 `tl.num_programs(0) * BLOCK` 个元素，每个 program 一块。一个 program 只算一块，一轮以外的元素没人碰：

<GridStride route="triton" />

</RouteBlock>

组数定死，写法就得跟着改：算完这一个，往后跳一轮再算，直到超出 $n$。这就是挑战里要补的[网格跨步循环](/handbook/#grid-stride-loop)。Notebook「组数定死以后」一段把组数定成 CU 数的 1、4、16、64 倍：没补循环时这四行都算错，`hg.sweep` 写明有几个元素没写到，不给它计时。

## 原理：配置怎样决定硬件用不用得满

硬件用得满要两件事：CU 里住满 wave，住进去的 wave 有足够的活。

- **住满**：一个 wave 等数据时，同一条 SIMD 上的别的 wave 顶上来算（[延迟隐藏](/handbook/#latency-hiding)，新手村 {{ LATENCY.code }} 关）。住了几成叫[占用率](/handbook/#occupancy)，住得越满，越不容易断档。
- **派出的 wave 不够**：组数定死、组又小，一共派出的 wave 比住得下的少，空位一直空着。每个 CU 一组、一组 {{ HIP_BLOCK_DEFAULT }} 个线程，只住了四分之一。
- **每个 wave 的活太少**：GPU 派一个 wave 也要时间。一个线程只算一个，wave 很快干完，派的速度可能跟不上。让一个线程多算几个，派 wave 的开销就摊开了。

调到合适：派出的 wave 够住满 CU，每个 wave 的活也够。组数、每组多大、每个线程算几个，三个数一起定。

<ConceptCard term="stream" code="hipStream_t · torch.cuda.Stream">

不写 stream 时，kernel 排进默认的那个（HIP 写 0）。PyTorch 的算子也排进当前的 stream，所以 Notebook 用 `torch.cuda.stream(side)` 切过去，前后各用 `wait_stream` 说清谁等谁。

</ConceptCard>

<ConceptCard term="grid-stride-loop" code="i += gridDim.x * blockDim.x">

组数定死以后，一个线程要算几个跟着 $n$ 变：$n$ 是一轮的 $k$ 倍，就算 $k$ 轮。同一轮里，相邻的线程仍然读相邻的地址。Triton 版一轮是 `tl.num_programs(0) * BLOCK` 个元素。

</ConceptCard>

Triton 路线还有两个词：

<ConceptCard term="num-warps" code="num_warps=4">

一个 program 的线程数是 $\mathrm{num\_warps} \times \text{wave 大小}$，`BLOCK` 个元素由这些线程分。它和 `BLOCK` 一样在编译时定死，必须是 2 的幂；不写时 Triton 3.8.0 在 AMD 卡上用 4。

</ConceptCard>

<ConceptCard term="autotune" code="triton.autotune(configs, key)">

configs 里写几组候选（`BLOCK`、`num_warps` 等），key 里写哪些参数变了要重新挑。第一次调用时，每个候选都编译、计时，之后直接用最快的那组。

</ConceptCard>

<DeepDive title="出处：启动配置、stream 和错误检查">

- 三尖括号和 `hipLaunchKernelGGL` 的配置依次是网格、线程块、动态 LDS 的字节数和 stream，stream 写 0 是默认的那个（[HIP 文档：Calling \_\_global\_\_ functions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#calling-global-functions)）。
- stream 是按顺序执行的命令队列，同一张卡上的几个 stream 之间不保证先后；`hipStreamWaitEvent` 让一个 stream 等某个事件（[HIP 文档：Streams and concurrent execution](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html#streams-and-concurrent-execution)）。
- 启动 kernel 不返回错误码，用 `hipGetLastError` 查；文档的例子启动后先查它，再用 `hipDeviceSynchronize` 查 kernel 运行中的错（[HIP 文档：Error handling](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/error_handling.html)）。
- hello_gpu 启动前用 `hipDeviceGetAttribute` 查这张卡一组最多几个线程，按 $\lceil n / \text{block} \rceil$ 和 `grid_limit` 定组数，用 `hipLaunchKernelGGL` 排进 PyTorch 当前的 stream，再查 `hipGetLastError`（<a :href="HIP_TEMPLATE">binary_f32.hip</a>）。
- Triton 3.8.0 的 AMD 后端：`num_warps` 不是 2 的幂就断言失败，gfx10 起按 wave 32 编译（[compiler.py](https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/backend/compiler.py#L112-L117)）；启动排进 PyTorch 当前的 stream（[jit.py](https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/runtime/jit.py#L732)、[driver.py](https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/backends/driver.py#L167-L169)）。
- 自动调参：key 里的参数一变，就把全部候选重新评估一遍（[triton.autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html)）；候选的 `num_warps` 默认 4（[triton.Config](https://triton-lang.org/main/python-api/generated/triton.Config.html)）。
- 读到没分配的地址，ROCm 不等同步。在一块 R9700（同为 gfx1201，ROCm 10.0.0）上试过：HIP 版启动照常返回，GPU 一出错，进程就打印 `Memory access fault by GPU node-1 (Agent handle: …) on address 0x…. Reason: Page not present or supervisor privilege.`，前一行写着是哪个 kernel，随后整个进程被结束。Notebook 的内核跟着死掉，那台机器上当前目录还多出一个约 175 MB 的 GPU 转储文件 `gpucore.<进程号>.gpu`，可以删掉；Notebook 里不演示。
- Triton 3.8.0 默认把读写编成 buffer 指令，同样的错不一定出：同一块 R9700 上偏移多加了 $2^{36}$ 个元素，不报错，读到的还是原来那个位置的数。设环境变量 `AMDGCN_USE_BUFFER_OPS=0` 关掉 buffer 指令，进程才和 HIP 版一样被结束。

</DeepDive>

<DeepDive title="出处：一个 CU 住得下几个 wave">

- 每条 SIMD 最多住 {{ SLOTS_PER_SIMD }} 个 wave，是 RDNA 2、RDNA 3 的数。AMD GPUOpen 的文章写：RDNA 2 起每条 SIMD 有 16 个 wave 的名额，占用率是住着的 wave 除以 16；派出的 wave 不够填满名额，占用率到不了 100%；wave 干得比派得快，占用率也会掉下来（[Occupancy explained](https://gpuopen.com/learn/occupancy-explained/)）。
- RDNA 4 的指令集手册没写这个数。LLVM 的 AMDGPU 后端算占用率时，gfx10.3 起（包括 {{ HW.gfx }}）都按每条 SIMD 16 个算（[getMaxWavesPerEU](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.0/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1002-L1009)）。参考机器（{{ REF.name }}）上，rocminfo 报每个 CU 2 条 SIMD、最多 32 个 wave（Max Waves Per CU），合每条 16 个。新手村的模拟器用的是同一套规则。
- 一组的 wave 都住进同一个 WGP，可以分到它的 4 条 SIMD 上；一个 WGP 最多住 32 组，只有一个 wave 的组不算（[RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) 2.3 节）。一个 WGP 是两个 CU，示意图按 WGP 算出住得下几组，再平均分给两个 CU；哪一组住进哪个 CU 不固定。
- 示意图只看 wave 的名额。真卡上每个 wave 还要占寄存器，一组还要占 LDS，用得多就住得少（[HIP 文档：Hardware implementation](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html#workgroup-manager-spi)）。导入的 GPU 卡片是 RDNA 2 起的卡时，示意图按它的 CU 数算；别的卡按本书的卡画。
- 占用率高不一定更快：住得满只是更有机会把等待藏起来。参考记录里，组数只等于 CU 数时，HIP 版 `block = 256`（每个 CU 住 8 个 wave，四分之一）到 full 的 0.93，`block = 512`（一半）0.99，`block = 1024`（住满）1.00。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先让组数定死也算得对，再看派多少组才够快。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '每个 CU 4 组', '组数等于 CU 数']" unordered note="">
<template #star1>

- **做什么**：补上循环，让组数定死的 `add_loop` 算完任意长度。组数等于 CU 数。
- **怎么查**：`hg.check` 带着护栏校验七个长度：有比一轮还短的，有比一轮少一个、多一个的，也有要算很多轮的。

</template>
<template #star2>

- **怎么比**：`hg.compare` 把四个版本各测一遍：torch、full（派满组的 vector add）、four（每个 CU 4 组的 `add_loop`）、one（组数只等于 CU 数、调好配置的 `add_loop`）。
- **看哪里**：「相对 full」是 full 的耗时除以这一版的耗时，four 那一行不小于 0.9 就拿到。

</template>
<template #star3>

- **看哪里**：同一张表，one 那一行的「相对 full」不小于 0.9 就拿到。

</template>
</StarGoals>

比的是同一张卡、同一份数据上的耗时之比，和你的卡多快无关。组少了，每组就得大一些，CU 才住得满。

<RouteBlock route="hip">

**补上循环**：改 `add_loop` 里标了 TODO 的那一行：算完 $i$，$i$ 加上一轮的线程数，直到 $i \ge n$。一轮是整个网格的线程数；写成 `blockDim.x`，几组就会重复算同一批元素。

**调每组的配置**：four 用默认的 `block = 256`。one 的组数只等于 CU 数，Notebook 里起始的候选只有 64、128，在 `hg.sweep` 的候选里补上更大的 block，`best` 是算对了的配置里最快的那个。补哪几个，先在下面看看各住几成：

<WaveFill route="hip" mode="fixed" />

</RouteBlock>
<RouteBlock route="triton">

**补上循环**：改 `add_loop_kernel` 里标了 TODO 的那一行，写成 `for start in tl.range(这一块的开头, n, 步长):`，下面五行缩进进循环。步长是一轮的元素数 `tl.num_programs(0) * BLOCK`。

**调每组的配置**：four 用默认的 `BLOCK = 1024`、`num_warps = 4`。one 的组数只等于 CU 数，Notebook 里起始的候选只有 `BLOCK = 128`、`num_warps = 4` 一个，在 `triton.autotune` 的候选里把 `BLOCK` 和 `num_warps` 都换一换，让它挑最快的。写哪几个候选，先在下面看看各住几成：

<WaveFill route="triton" mode="fixed" />

</RouteBlock>

住满不是唯一的办法：一个线程一次读的数多了，同时发出去的读请求也多，住得不满也可能够用。参考记录里（{{ REF.name }}），Triton 版 program 数等于 CU 数、一个 program 只有一个 wave 时，`BLOCK = 1024` 也和 full 差不多快；HIP 版练习 3 让一个线程一轮算两个，`block = 128` 时从 full 的 0.62 涨到 0.90。

参考记录里，HIP 版 four、one（挑出 `block = 1024`）都是 full 的 0.99；Triton 版 four 是 0.98，one（autotune 挑出 `BLOCK = 1024`、`num_warps = 4`）是 1.00。起始的候选拿不到 ★3，两条路线都只有 full 的六成。计时的门道在 {{ TIMING.code }} 关，这里由 `hg.sweep`、`hg.compare` 负责（<a :href="LAB_PY">lab.py</a>）。

<LabCard />

## 你现在能……

- 读懂一次启动交给 GPU 的配置：HIP 的组数、每组线程数、LDS 和 stream，Triton 的启动网格、`BLOCK` 和 `num_warps`，说出写错时在哪一步报错
- 从组数、每组 wave 数和每个线程算几个，算出一共派出几个 wave、一个 CU 住不住得满
- 用网格跨步循环让组数定死的 kernel 算完任意长度，再用 `hg.sweep`（HIP）或自动调参（Triton）挑出组很少时也够快的配置

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：配置调好了，下一关把几步逐元素运算合进一个 kernel，少读写几遍显存。

- 回到基础：[旧版第 3 章补充「执行资源与占用率」](/part0-intro/chapter3/experiments#执行资源与占用率)：一个 wave 等数据时，别的 wave 顶上来算；能同时住下多少，受寄存器和 LDS 限制。新手村的 {{ LATENCY.code }}「{{ LATENCY.title }}」还在建设中。
- 深入一层：[旧版第 8 章 8.4.3 Grid-Stride](/part2-kernels/chapter8/#_8-4-3-grid-stride-减少-block-数是否有收益)：固定一份循环代码，只把 grid 改小，看少派 block 有没有收益；8.4.8 节再讲到自动调参。试炼场的 {{ OCCUPANCY.code }}「{{ OCCUPANCY.title }}」再定量算寄存器和 LDS 怎样限制住几个 wave。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/hip-rx-9070-xt-2026-12-23">组数、每组 wave、每个 CU 分到的 wave、每个线程算几个按配置算，和 hg.sweep 表里这几列的算法相同；示意图只看 wave 的名额，住进哪个 CU 按平均分画。每条 SIMD 最多住 16 个 wave 出自 AMD GPUOpen 和 LLVM 的 AMDGPU 后端，参考机器上 rocminfo 报的数和它一致。配置写错时报在哪一步按 HIP 文档、hello_gpu 和 Triton 3.8.0 的源码排出来，报错原文和读到没分配的地址时的样子在参考机器上试过（见档案条目的 note）。各配置的有效带宽、four 和 one 是 full 的几成，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-route-advanced/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-5 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.ra-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.ra-hello__art {
  flex: none;
}

.ra-hello__line {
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
.hg-shell.is-plain .ra-hello__art {
  display: none;
}

.hg-shell.is-plain .ra-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

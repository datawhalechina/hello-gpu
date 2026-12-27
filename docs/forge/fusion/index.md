---
layout: stage
stage: forge-fusion
newTerms: [traffic-counter, intermediate, fusion]
evidence: mixed
description: torch 分两步算 F.gelu(x + b)，x + b 的结果要写回显存再读出来。用读写字节计数器数清每个算子搬了多少，看归带宽管时耗时怎样跟着字节走，再自己写一个 kernel，把加偏置和 GELU 合成一步。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import TrafficCounter from './scenes/TrafficCounter.vue'
import BytesTime from './scenes/BytesTime.vue'
import BiasIndex from './scenes/BiasIndex.vue'
import {
  BIAS, LINES, NOTEBOOK_SHAPE, STAGE_ID, breakEvenFlops, byteRatio, countTraffic, ratioText, tensorBytes, trafficBytes,
} from './fusion.ts'
import { SPEC_PEAK, balance, msText, powerText, ridgeOf, sig } from '../roofline/roofline.ts'

const S = STAGE_ID
const GOAL = '把加偏置和 GELU 合进一个 kernel：只读一遍 $x$、写一遍结果，在你的卡上比 torch 的分步写法快。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const NEXT = neighborsOf(S).next
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const BEHIND = stageById('forge-behind-pytorch')
const ROUTE = stageById('forge-route-advanced')
const NOVICE_TIMING = stageById('novice-timing')
const COUNTERS = stageById('trial-counters-trace')
const ATTENTION = stageById('trial-attention')

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const BW = formatParam(HW.params.memoryBandwidth)
const FP32 = formatParam(HW.params.peakFp32)
const L2 = formatParam(HW.params.l2Cache)
const IC = formatParam(HW.params.infinityCache)
// 实验档案馆的参考记录在这张卡上测（R-02），硬件参数同样从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const LAB_PY = githubUrl('notebooks/common/src/hello_gpu/lab.py')
const BIAS_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/bias_f32.hip')

// Notebook 的数据：x 是 16384×4096 的 FP32，偏置每列一个数。字节按 hg.traffic 的算法数（fusion.ts）。
const SHAPE = `${NOTEBOOK_SHAPE.rows}×${NOTEBOOK_SHAPE.cols}`
const X_BYTES = tensorBytes('x', NOTEBOOK_SHAPE)
const X = trafficBytes(X_BYTES)
const B = trafficBytes(tensorBytes(BIAS, NOTEBOOK_SHAPE))
const TWO = countTraffic(LINES.bias_gelu)
const TOTAL = trafficBytes(TWO.total)
const LEAST = trafficBytes(TWO.least)
const TWO_RATIO = ratioText(TWO.ratio)
const STEPS = countTraffic(LINES.steps)
const STEPS_RATIO = sig(STEPS.ratio)

// 归带宽管时，耗时之比就是字节之比；拐点和「每个数算几次才归算力管」按本书那张卡的标称峰值算。
const RIDGE = sig(ridgeOf(SPEC_PEAK))
const K_STAR = sig(breakEvenFlops(SPEC_PEAK))
const STEPS_OVER_MINE = ratioText(byteRatio('bias_gelu', 'mine'))
const COPY_OVER_MINE = ratioText(byteRatio('copy', 'mine'))

const qBytes = `$x$ 是 ${SHAPE} 的 FP32（${X}），偏置 $b$ 有 ${NOTEBOOK_SHAPE.cols} 个数。按算法数，\`F.gelu(x + b)\` 在 GPU 上一共读写多少字节？`
const pBytes = [
  { label: `约 ${X}：写一遍结果`, why: `读也要算：$x$ 得从显存读进来。光是读一遍 $x$、写一遍结果，就有 ${LEAST}。` },
  { label: `约 ${LEAST}：读一遍 $x$、写一遍结果`, why: `这是最少要搬的，一个 kernel 一次算完才这么多。PyTorch 一个算子一个 kernel：$x + b$ 的结果先写回显存，gelu 再把它读回来。` },
  { label: `约 ${TOTAL}：中间结果写回去，再读回来`, correct: true, why: `aten::add 读 $x$、$b$，把 $x + b$ 的结果写回显存；aten::gelu 把它读回来，再写出结果。读 $x$、写、读、写各 ${X}，再加 ${B} 的偏置，是最少的 ${TWO_RATIO} 倍。` },
  { label: `约 ${trafficBytes(5 * X_BYTES)}：每个数还要读一次偏置`, why: `偏置只有 ${NOTEBOOK_SHAPE.cols} 个数（${B}），广播到每一行。按算法数，广播出来的那些只算一份。` },
  { label: '我不确定', why: '不确定也没关系，探索一的计数器一个算子一个算子数给你看。' },
]

// 检查点第 2 题：只有一行的 x（同挑战里 1×4096 那种形状）。
const ONE = countTraffic(LINES.bias_gelu, { rows: 1, cols: NOTEBOOK_SHAPE.cols })
const ONE_PART = trafficBytes(tensorBytes('x', { rows: 1, cols: NOTEBOOK_SHAPE.cols }))
// 检查点第 3 题：每个数读 4 字节、写 4 字节、算 2000 次的逐元素算子，前面接一个加偏置；按标称峰值算最快多久。
const HEAVY_FLOPS = 2000
const N = NOTEBOOK_SHAPE.rows * NOTEBOOK_SHAPE.cols
const ADD_MS = balance(SPEC_PEAK, { flops: N, bytes: 8 * N }).ms
const HEAVY_MS = balance(SPEC_PEAK, { flops: HEAVY_FLOPS * N, bytes: 8 * N }).ms
const FUSED_MS = balance(SPEC_PEAK, { flops: (HEAVY_FLOPS + 1) * N, bytes: 8 * N }).ms
const SPLIT = msText(ADD_MS + HEAVY_MS)
const FUSED = msText(FUSED_MS)
const FUSED_TIMES = sig((ADD_MS + HEAVY_MS) / FUSED_MS)

const checkpoint = [
  {
    q: '`y = torch.sigmoid(x) * x`，$x$ 是 $n$ 个 FP32 数。PyTorch 一个算子一个 kernel，按计数器的算法，这一行一共读写多少字节？合成一个 kernel 呢？',
    options: [
      { label: '一共 $20n$ 字节，合成后 $8n$', correct: true, why: 'sigmoid 读 $x$、写中间结果：$8n$；乘法读中间结果、再读一遍 $x$、写 $y$：$12n$，一共 $20n$。合成一个 kernel，$x$ 只读一遍、$y$ 只写一遍：$8n$。' },
      { label: '一共 $16n$ 字节，合成后 $8n$', why: '乘法也要读 $x$：两个算子各读一遍，一共 $20n$。合成以后，$x$ 读进寄存器一次，两步都用它。' },
      { label: '一共 $12n$ 字节，合成后 $4n$', why: '读和写要分开算：每个算子把它的输入各读一遍，结果写一遍。只读不写，结果就留不下来。' },
    ],
  },
  {
    q: `$x$ 只有一行 ${NOTEBOOK_SHAPE.cols} 个数，偏置也是 ${NOTEBOOK_SHAPE.cols} 个。\`F.gelu(x + b)\` 一共读写的字节是最少要搬的几倍？`,
    options: [
      { label: '2 倍：中间结果多搬了一写一读', why: `多搬的确实是一写一读，各 ${ONE_PART}。可这回偏置和 $x$ 一样大：最少要搬 $x$、$b$、结果三份（${trafficBytes(ONE.least)}），多出的两份是它的三分之二。` },
      { label: `${ratioText(ONE.ratio)} 倍`, correct: true, why: `一共是读 $x$、读 $b$、写中间结果、读中间结果、写结果五份，各 ${ONE_PART}：${trafficBytes(ONE.total)}。最少是三份：${trafficBytes(ONE.least)}。偏置不再是零头，融合省下的比例就小一些。` },
      { label: '1 倍：数据这么小，没有多搬', why: '计数器按算法数，和数据大小无关：中间结果照样写回去、再读回来。数据小时这一写一读可能在缓存里就完成了，计数器不看缓存。' },
    ],
  },
  {
    q: `一个逐元素算子每个数读 4 字节、写 4 字节，要做 ${HEAVY_FLOPS} 次浮点运算；前面接一个加偏置。$x$ 有 ${powerText(Math.log2(N))} 个数，按 ${HW.name} 的标称峰值算，把两步合进一个 kernel，能快一倍吗？`,
    options: [
      { label: '能：中间结果不进显存，少搬一半字节', why: `少搬的字节只在归带宽管时换成时间。它每搬 1 字节要算 ${HEAVY_FLOPS / 8} 次，在拐点（${RIDGE} FLOP/字节）右边，归算力管：分开算最快 ${SPLIT}，合起来最快 ${FUSED}，速度只是分开算的 ${FUSED_TIMES} 倍。` },
      { label: '快不到一倍：它归算力管，省下的只是加偏置那一趟', correct: true, why: `合起来以后，时间由 ${HEAVY_FLOPS} 次运算说了算，和原来那个算子差不多。按标称峰值，分开算最快 ${SPLIT}，合起来 ${FUSED}，速度是分开算的 ${FUSED_TIMES} 倍。` },
      { label: '反而更慢：一个 kernel 里算的事多了', why: `运算的总量没变，搬的字节还少了：按屋顶线算，合起来最快 ${FUSED}，比分开算的 ${SPLIT} 快。` },
    ],
  },
]
</script>

# 2-7 少搬一次数据

<div class="fu-hello">
  <Mascot class="fu-hello__art" :size="64" />
  <p class="fu-hello__line">半成品别送回仓库，接着做完再送。</p>
</div>

{{ BEHIND.code }} 关数过：照公式一步一步写的 GELU，每一步都把整个数组读进来、写回去。这一关把账算到字节：哪些是非搬不可的，哪些是中间多搬的。再自己写一个 kernel，把加偏置和 GELU 合成一步。

两条路线做同一道题：`bias` + GELU。数字节、计时都用 PyTorch 自带的算子；把两步[融合](/handbook/#fusion)（kernel fusion）成一个 kernel，一条路线用 HIP 写，一条用 Triton 写。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七种形状是不是都算对、没写到输出外面；★2 和 torch 的分步写法比，★3 和拷贝一遍比，都只看同一张卡上的耗时之比。

</Mission>

## 热身：这一行搬了多少字节？

神经网络里常见的一步：矩阵乘的结果加上偏置，再过 GELU。Notebook 里 $x$ 是 {{ SHAPE }} 的 FP32，一共 {{ X }}；偏置每列一个数，加到每一行上。

<Predict :stage="S" id="fu-p-bytes" :question="qBytes" :options="pBytes">

探索一的计数器把这一行拆开，一个算子一个算子地数。

</Predict>

## 探索一：数一数搬了多少

`hg.traffic` 是[读写字节计数器](/handbook/#traffic-counter)（memory traffic counter）：把一行代码运行一遍，记下每个 PyTorch 算子读了哪些 Tensor、写了哪些，按算法数字节。读写分四类：读输入、读[中间结果](/handbook/#intermediate)（intermediate result）、写中间结果、写输出。

换一行看看。`gelu_steps` 是 {{ BEHIND.code }} 关那个照 tanh 公式一步一步写的 GELU，前面先加偏置：

<TrafficCounter />

`F.gelu(x + b)` 是最少的 {{ TWO_RATIO }} 倍，`gelu_steps` 是 {{ STEPS_RATIO }} 倍：多搬的全是中间结果。把几步融合进一个 kernel，中间结果留在寄存器里，就只剩最少要搬的 {{ LEAST }}。Notebook「数一数搬了多少」一段，看表里「写中间结果」「读中间结果」两列。

## 探索二：耗时跟着字节走

归带宽管的算子，耗时主要花在读写显存上：搬的字节多几倍，耗时也多几倍。{{ ROOF.code }} 关的屋顶线说过：算术强度在拐点左边，就归带宽管，算几次不要紧。

下面按峰值算 Notebook 那几行最快多久。融合 kernel 一个 kernel 做了好几步，运算多了，会不会就不归带宽管了？试着选一选 mine 每个数算几次：

<BytesTime />

加偏置、GELU 合在一起，每个数大约二十次浮点运算（见原理一节「GELU 每个数算几次」）。按 {{ HW.name }} 的标称峰值，每个数要算到约 {{ K_STAR }} 次才归算力管，差了一个数量级还多。所以融合省下多少字节，就省下差不多多少时间。

Notebook「耗时跟着字节走」一段把四行各量一遍，画成字节—耗时图。看四个点是不是差不多落在一条过原点的直线上；copy 和 gelu 搬的一样多，耗时差多少？

实验档案馆的参考记录（{{ REF.name }}）里，四个点差不多落在一条过原点的直线上，斜率合 606 GB/s。steps 一共搬的字节是 bias_gelu 的 5 倍，耗时也是 5 倍（8.85 ms 对 1.76 ms）；copy 和 gelu 搬的一样多，耗时也差不多（0.92 ms 对 0.89 ms），每个数多算一次 erf，没多花时间。

## 探索三：自己加偏置

融合 kernel 要自己写。先把加偏置这一步写成 kernel：$x$ 在显存里一行接一行排，kernel 只拿到一维的下标 $i$。第 $i$ 个元素在第几列，就加第几个偏置：

<BiasIndex />

<RouteBlock route="hip">

**加偏置的 kernel**：Notebook 用 `%%hip` 的 `bias_f32` 写法，kernel 比 vector add 多一个参数 cols。hello_gpu 先查偏置的长度等于 $x$ 的最后一维，再派 $\lceil n / \text{block} \rceil$ 组（<a :href="BIAS_TEMPLATE">bias_f32.hip</a>）：

```cpp
__global__ void bias_add(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    if (i < n) out[i] = x[i] + bias[i % cols];      // 第 i 个元素在第 i % cols 列
}
```

</RouteBlock>
<RouteBlock route="triton">

**加偏置的 kernel**：一个 program 管一块（`BLOCK` 个）元素，偏置的下标同样是 `offsets % cols`；启动时多传一个 cols，就是偏置的长度：

```python
@triton.jit
def bias_add_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    bias = tl.load(b_ptr + offsets % cols, mask=mask)  # 第 i 个元素在第 i % cols 列
    tl.store(out_ptr + offsets, x + bias, mask=mask)
```

</RouteBlock>

自己写不等于少搬：`bias_add` 读 $x$、读偏置、写 out 各一遍，和 torch 的 `x + b` 一样多。少搬要靠把下一步也放进来，挑战就做这件事。Notebook「自己加偏置」一段用 `torch.equal` 和 `x + b` 比，要逐位相同。

## 原理：为什么合成一个 kernel 会快

合成一个 kernel 快，是因为少搬：归带宽管时，搬的字节少一半，耗时也差不多少一半。三件事连起来：

- **归带宽管**：逐元素运算每个数只算几次到几十次，在 {{ ROOF.code }} 屋顶线拐点的左边。$\text{耗时} \approx \frac{\text{一共搬的字节}}{\text{带宽}}$。
- **kernel 之间只能经过显存交接**：PyTorch 一个算子一个 kernel。前一个 kernel 算完就退场，结果只能写回显存；后一个 kernel 再从显存读回来。每多一个中间结果，就多搬一写一读。
- **融合把交接挪进寄存器**：一个线程读进 `x[i]` 和 `b[i % cols]`，加完偏置的 `v` 留在寄存器里接着算 GELU，只写出结果。显存只剩最少要搬的：输入读一遍，结果写一遍。

<ConceptCard term="traffic-counter" code="hg.traffic({名字: 一行代码})">

它在 PyTorch 分派算子的那一层记账，按存储认 Tensor：同一块存储的视图算一个，改形状的视图、`empty_like` 不搬数据。自己写的 kernel 不经过这一层，它看不见。

</ConceptCard>

<ConceptCard term="intermediate" code="v = x + b">

计数器把它的写和读单独列成两类。它和 $x$ 一样大：$x$ 是 {{ X }}，它也是 {{ X }}，一写一读就是 {{ trafficBytes(2 * X_BYTES) }}。

</ConceptCard>

<ConceptCard term="fusion" code="bias_gelu(x, b)">

融合省的是中间结果的一写一读，运算一步也没少。逐元素的每一步只用自己那个数，最好合；要用到别的线程的数（比如求和），就得想别的办法。

</ConceptCard>

<DeepDive title="出处：hg.traffic 怎么数">

- 用 PyTorch 的 `TorchDispatchMode` 在算子分派这一层记下每个算子的参数和结果；按算子的签名认哪个参数是原地写的、哪个是 `out=`。视图只改形状，`empty_like` 只分配不写，都不算搬（<a :href="LAB_PY">lab.py</a> 的 `_TrafficCounter`）。
- 广播出来的维（步长是 0）只算一份：`x + b` 里的 $b$ 记 {{ B }}，不是 {{ X }}。
- 最少要搬的字节：读到的每个输入读一遍，返回的结果写一遍；挑战里拿它当 `bytes_moved` 算有效带宽。
- 按算法数，不是硬件计数器的读数：缓存截住的读写不扣。显存上真实的读写量要用 rocprofv3 的计数器量，试炼场 {{ COUNTERS.code }}「{{ COUNTERS.title }}」再讲。

</DeepDive>

<DeepDive title="GELU 每个数算几次">

- `F.gelu` 默认按 erf 算：$\operatorname{GELU}(v) = \frac{v}{2} \left(1 + \operatorname{erf}\left(\frac{v}{\sqrt{2}}\right)\right)$；`approximate='tanh'` 换成 {{ BEHIND.code }} 关那个 tanh 公式（[PyTorch 文档：torch.nn.functional.gelu](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gelu.html)）。Notebook 动手部分里的 steps 一行用 tanh 公式，挑战的参考答案用 erf。
- HIP 的 `erff` 由 ROCm 的 ocml 实现。ROCm 7.0.0 的版本：$|x| < 1$ 时一次乘法、6 次乘加；别的情况 7 次乘加，再算一个 exp（[erfF.cl](https://github.com/ROCm/llvm-project/blob/rocm-7.0.0/amd/device-libs/ocml/src/erfF.cl)）。
- 照 $|x| < 1$ 那一支数，乘加记 2 次：erf 13 次，GELU 公式里再乘 3 次、加 1 次，加偏置 1 次，一共 18 次。另一支多一个 exp，也是几十次的量级。
- 按 {{ HW.name }} 的标称峰值（{{ BW }}、{{ FP32 }}），拐点是 {{ RIDGE }} FLOP/字节；融合 kernel 每个数搬 8 字节，要算到约 {{ K_STAR }} 次才归算力管。

</DeepDive>

<DeepDive title="融合省不了多少的时候">

- **归算力管**：运算的时间比搬数据长，少搬的那部分藏在运算里，检查点第 3 题算了一个例子。
- **数据很小**：{{ BEHIND.code }} 关讲过，几个小 kernel 的时间大多花在启动的开销上。融合照样有用，省的是启动的次数。
- **中间结果装得进缓存**：{{ HW.name }} 有 {{ L2 }} 的 L2 和 {{ IC }} 的 Infinity Cache。中间结果小到装得下时，写回去、读回来可能在缓存里就完成了，计数器照样数它。这一关的 $x$ 有 {{ X }}，比两级缓存都大。
- **一次合得太多**：一个线程同时要记的数多了，寄存器用得多，同时住得下的 wave 就少（{{ ROUTE.code }} 关的占用率）。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先把 GELU 融合进来，再和分步写法、拷贝各比一次。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '比分步写法快', '追上拷贝']" unordered note="">
<template #star1>

- **做什么**：把 GELU 也放进来。`bias_gelu` 照着 `bias_add` 写。
- **改哪里**：标了 TODO 的那一行。加完偏置的 `v` 不写回显存，接着算 GELU，再写 `out`。
- **怎么查**：`hg.check` 带着护栏校验七种形状：一行的、好几行的、列数不是 2 的幂的、三维的、只有一列的、一维的，参考答案是 `F.gelu(x + b)`。

</template>
<template #star2>

- **怎么比**：`hg.compare` 比三行。steps 是 torch 分步写法 `F.gelu(x + b)`（和探索二的 steps 不是同一行），copy 是拷贝一遍 $x$，mine 是你的 `bias_gelu`。
- **看哪里**：$\text{steps 的耗时} / \text{mine 的耗时}$，不小于 1.5 就拿到。

</template>
<template #star3>

- **看哪里**：$\text{copy 的耗时} / \text{mine 的耗时}$，不小于 0.8 就拿到。

</template>
</StarGoals>

按字节估：steps 搬的是 mine 的 {{ STEPS_OVER_MINE }} 倍，归带宽管时最多快这么多；copy 和 mine 搬的一样多（{{ COPY_OVER_MINE }} 倍），又不做计算，是融合 kernel 能追的参照。参考记录里（{{ REF.name }}），挑战填参考解：HIP 版 mine 的速度是 steps 的 1.98 倍，比 copy 还快 2.5%；Triton 版是 1.95 倍，比 copy 快 1%，三颗星都拿得到。按 double 算的写法（练习 2）慢了 11 倍多，★2、★3 都拿不到。

<RouteBlock route="hip">

**把 GELU 也放进来**：改 TODO 那一行。erf 用 float 版的 `erff`，常数都带 f：`0.5f`、`1.0f`、`0.70710678f`（$1/\sqrt{2}$）。

```cpp
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] + bias[i % cols];  // 加完偏置，v 留在寄存器里
        out[i] = v;  // TODO：改成 GELU(v)
    }
}
```

不带 f 的 `0.5` 是 double：float 和它一乘就变成 double，拿它当参数的 erf 也按 double 算。不够快时，先查这一行有没有 double；Notebook 练习 2 量一量它慢多少。

</RouteBlock>
<RouteBlock route="triton">

**把 GELU 也放进来**：改 TODO 那一行。erf 是 `tl.erf`，$1/\sqrt{2} \approx 0.7071067811865476$；启动方式和 `bias_add` 一样。

```python
@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    v = tl.load(x_ptr + offsets, mask=mask) + tl.load(b_ptr + offsets % cols, mask=mask)  # 留在寄存器里
    y = v  # TODO：改成 GELU(v)
    tl.store(out_ptr + offsets, y, mask=mask)
```

Triton 里的浮点常数不参与类型提升：FP32 的 `v` 乘 0.7071… 还是 FP32（[Triton 文档：Type Promotion](https://triton-lang.org/main/python-api/triton-semantics.html#type-promotion)）。Notebook 练习 2 在算 GELU 之前把 `v` 换成 FP64，量一量它慢多少。

</RouteBlock>

比一比的单元两条路线一样。`bytes_moved` 用计数器数出的最少要搬，三行的有效带宽都按它算：

```python
out = torch.empty_like(x)
result = hg.compare(
    {"steps": lambda: F.gelu(x + b),  # torch 分步：两个 kernel，中间结果进出显存
     "copy": lambda: out.copy_(x),  # 只拷贝一遍
     "mine": lambda: bias_gelu(x, b, out=out)},
    bytes_moved=lines.least["bias_gelu"],  # 读 x、读 b、写结果各一遍
)
metrics = result.metrics("mine")
```

<LabCard />

## 你现在能……

- 用读写字节计数器数出一行 PyTorch 读写了多少字节，分清输入、中间结果和输出，算出最少要搬的字节
- 说清归带宽管的逐元素运算为什么耗时跟着字节走，以及运算多到什么程度它就不再跟着字节走
- 用 HIP 或 Triton 把加偏置和 GELU 写进一个 kernel，用它和 torch 分步写法、拷贝一遍的耗时之比判断合得好不好

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：逐元素运算一个线程管一个数，谁也不用等谁。下一关把一大堆数合成一个：求和、求最大值，线程之间得协作。

- 回到基础：[旧版第 5 章 5.5 从时间算出有效带宽](/part1-profiling/chapter5/#_5-5-从时间算出有效带宽)：按算法数一次读写多少字节，再除以时间；5.5.3 节说明它为什么不等于显存总线上的真实流量。新手村的 {{ NOVICE_TIMING.code }}「{{ NOVICE_TIMING.title }}」还在建设中。
- 深入一层：[旧版第 12 章 12.2 中间矩阵与物化成本](/part2-kernels/chapter12/#attention-materialization)：Attention 的中间矩阵按序列长度的平方增长，写回显存、再读出来的代价比这一关大得多。试炼场的 {{ ATTENTION.code }}「{{ ATTENTION.title }}」把几个阶段融合进一个 kernel，中间结果留在寄存器和 LDS 里。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-fusion/hip-rx-9070-xt-2026-12-23">字节按算法数，同 hg.traffic：每个算子把读的 Tensor 读一遍、结果写一遍，广播的偏置只算一份；不是硬件计数器的读数，缓存截住的读写不扣。最快耗时按 {{ ROOF.code }} 的屋顶线算：参考峰值是实验档案馆里 {{ ROOF.code }} 关的记录，导入带峰值的 GPU 卡片以后按你的卡算。GELU 每个数的运算次数照 ROCm 7.0.0 的 erff 源码数。正文里各行的耗时、融合 kernel 比 torch 分步写法快几倍、和拷贝比怎样，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-fusion/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-6 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.fu-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.fu-hello__art {
  flex: none;
}

.fu-hello__line {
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
.hg-shell.is-plain .fu-hello__art {
  display: none;
}

.hg-shell.is-plain .fu-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

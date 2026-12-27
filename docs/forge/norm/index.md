---
layout: stage
stage: forge-norm
newTerms: [rms-norm, layer-norm, catastrophic-cancellation]
evidence: mixed
description: 照公式分步写的 Norm，中间结果一遍遍进出显存。用读写字节计数器数清搬了多少，再把一行的归约和逐元素操作融合进一个 kernel，整行留在寄存器里只读一遍 x。挑战写一个只读一遍的 LayerNorm，方差先减均值再平方，在 16384 × 4096 上和 F.layer_norm 比。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import { lazy } from '@kit/lazy.ts'
import {
  L1_LINE, LIVE_ROWS, NORM_LINES, NOTEBOOK_SHAPE, STAGE_ID, VAR_SHIFT_DEFAULT, countNormTraffic, extentBytes, fp32Text,
  roundPlan, ulpOf, varianceTrace,
} from './norm.ts'
import { ratioText, trafficBytes } from '../fusion/fusion.ts'
import { sig } from '../roofline/roofline.ts'
import { bytesText } from '../trusted-timing/timing.ts'

// 这一关的交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const NormTraffic = lazy(() => import('./scenes/NormTraffic.vue'))
const NormRounds = lazy(() => import('./scenes/NormRounds.vue'))
const RowSlots = lazy(() => import('./scenes/RowSlots.vue'))
const VarianceLab = lazy(() => import('./scenes/VarianceLab.vue'))

const S = STAGE_ID
// Notebook 的数据：16384 × 4096 的 FP32（同 2-9），w、b 每列一个数。
const SHAPE = `${NOTEBOOK_SHAPE.rows} × ${NOTEBOOK_SHAPE.cols}`
const GOAL = `写一个只读一遍 $x$ 的 LayerNorm：整行偏移 1000 也算对，在 ${SHAPE} 上比同一张卡上的 F.layer_norm 至少快 2%。`
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const FUSION = stageById('forge-fusion')
const REDUCTION = stageById('forge-reduction-practice')
const ROUTE = stageById('forge-route-advanced')

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const BW = formatParam(HW.params.memoryBandwidth)
const L2 = formatParam(HW.params.l2Cache)
// 实验档案馆的参考记录在这张卡上测（R-03），硬件参数同样从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const NORM_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/norm_f32.hip')
const HELPERS = githubUrl('notebooks/common/src/hello_gpu/templates/rows_f32_helpers.hip')

// 字节按 hg.traffic 的算法数（norm.ts）。
const X = trafficBytes(extentBytes('full'))
const ROW_STAT = trafficBytes(extentBytes('row'))
const RMS = countNormTraffic(NORM_LINES.rms_steps)
const LAYER = countNormTraffic(NORM_LINES.layer_steps)
const RMS_RATIO = ratioText(RMS.ratio)
const LAYER_RATIO = ratioText(LAYER.ratio)
const LEAST = trafficBytes(RMS.least)

// 探索二：two_pass 的第二遍读 x 回显存、在缓存里，各比 steps 快几倍（按字节算）。
const TWO_MISS = roundPlan('two_pass', false)
const TWO_HIT = roundPlan('two_pass', true)
const MISS_TIMES = ratioText(RMS.total / TWO_MISS.bytes)
const HIT_TIMES = ratioText(RMS.total / TWO_HIT.bytes)
// 第二遍读的是这一组刚读过的那一行；整张卡同时在算几行按 2-6 的算法估（同 2-9 原理一节）。
const ROW_SIZE = bytesText(NOTEBOOK_SHAPE.cols * 4)
const LIVE_SIZE = bytesText(LIVE_ROWS * NOTEBOOK_SHAPE.cols * 4)

// 原理：整行加 1000 时 mean(x²) 在 10⁶ 上下，FP32 在那里相邻两个数差多少。
const ULP = fp32Text(ulpOf(varianceTrace('square', VAR_SHIFT_DEFAULT).meanSquares))

const qBytes = '按 hg.traffic 的算法（每个算子把读的读一遍、写的写一遍），最后一行一共读写显存多少字节？'
const pBytes = [
  { label: `约 ${LEAST}：读一遍 $x$、写一遍 $y$`, why: '这是最少要搬的，一个 kernel 一次算完才这么多。分步写一个算子一个 kernel，中间结果要先写回显存。' },
  { label: `约 ${trafficBytes(TWO_MISS.bytes)}：$x$ 读两遍、$y$ 写一遍`, why: '$x$ 确实读了两遍：`x.pow(2)` 一遍，乘 $r$ 一遍。可中间结果也要进出显存：$x^2$ 和 $x \\cdot r$ 都和 $x$ 一样大。' },
  { label: `约 ${trafficBytes(RMS.total)}：最少要搬的 ${RMS_RATIO} 倍`, correct: true, why: `${RMS.ops.length} 个算子：$x^2$ 和 $x \\cdot r$ 两个中间结果和 $x$ 一样大，各写回显存一遍、再读回来；$x$ 读两遍，$y$ 写一遍。一共 7 份 $x$ 那么多，最少只要 2 份。` },
  { label: `约 ${trafficBytes(LAYER.total)}：最少的 ${LAYER_RATIO} 倍`, why: '这是分步写的 LayerNorm，9 个算子。RMSNorm 不减均值，少了 $x - \\mu$ 和它的平方两个中间结果。' },
  { label: '我不确定', why: '不确定也没关系，探索一的计数器一个算子一个算子数给你看。' },
]

// 检查点第 2 题：[10000, 10001] 用平方的均值减均值的平方，方差算成 0。
const PAIR = varianceTrace('square', 0, [10000, 10001], 2)
const PAIR_SQ = fp32Text(Math.fround(10001 ** 2))
const PAIR_MU2 = fp32Text(PAIR.meanSquared)
const PAIR_R = sig(PAIR.r)
const PAIR_Y = sig(PAIR.y[1])
// 检查点第 3 题：每行除以绝对值的和。
const L1 = countNormTraffic(L1_LINE)

const checkpoint = [
  {
    q: '一个只读一遍的 RMSNorm：一组 256 个线程，每个线程 16 个寄存器位置（float v[16]），循环固定走 16 步。拿它算一行 8192 个数，会怎样？',
    options: [
      { label: '照样对：装不下的数，编译器会挪进 LDS', why: '寄存器装不下不会自己挪进 LDS。循环只走 16 步，线程 $t$ 只碰得到第 $t$、$t + 256$……$t + 15 \\times 256$ 列，最多到第 4095 列。' },
      { label: '后 4096 列没人读、也没人写；平方和少了一半，前一半的结果也错', correct: true, why: '$16 \\times 256 = 4096$ 个位置装不下 8192 个数。平方和少了后一半，$r$ 跟着错；后一半的输出没人写，guard=True 查得出来。改法：block 改成 512，或者读两遍。' },
      { label: '编译时报错：数组越界', why: '`k` 只走到 15，`v[k]` 没有越界，编译器不报错。kernel 照常跑完，结果是错的，要靠校验查出来。' },
    ],
  },
  {
    q: '一行两个数 [10000, 10001]（FP32），准确的方差是 0.25。用平方的均值减均值的平方算，每一步都存成 FP32：两个平方都在 $10^8$ 上下，FP32 在那里相邻两个数差 8。算出来的方差是多少？',
    options: [
      { label: '0.25：只有两个数，误差攒不起来', why: `一次舍入就够了：$10001^2 = 100020001$ 存成 FP32 是 ${PAIR_SQ}，$\\mu^2 = 100010000.25$ 存成 ${PAIR_MU2}。0.25 比 8 小得多，被舍入吃掉了。` },
      { label: '0：$\\operatorname{mean}(x^2)$ 和 $\\mu^2$ 存成 FP32 是同一个数', correct: true, why: `两个都存成 ${PAIR_MU2}，一减是 0。$\\sigma^2 = 0$ 时 $r = 1 / \\sqrt{\\varepsilon} \\approx ${PAIR_R}$，输出成了 $\\pm ${PAIR_Y}$，应该是 $\\pm 1$。先减均值：$x - \\mu$ 是 $\\pm 0.5$，平方再平均正好 0.25。` },
      { label: 'nan：方差减成了负数，开不了方', why: '每一步都存成 FP32 时，这一行减出来正好是 0，不是负数。编译器把最后一步合成乘加（FMA）时，$\\mu^2$ 不先舍入，减出来是 $-0.25$，`rsqrt` 才是 nan（见挑战一节）。两种都是灾难性抵消。' },
    ],
  },
  {
    q: `另一个按行算的操作：每行除以这一行绝对值的和。$x$ 是 ${SHAPE}，照公式写成 \`x / x.abs().sum(-1, keepdim=True)\`。计数器会数出搬了最少的几倍？`,
    options: [
      { label: '1.00：只有一次归约，统计量每行一个数', why: '统计量确实小，可 `x.abs()` 的结果和 $x$ 一样大，要写回显存、再读出来。' },
      { label: `${ratioText(L1.ratio)}：$|x|$ 写一遍、读一遍，$x$ 读两遍，$y$ 写一遍`, correct: true, why: `${L1.ops.length} 个算子：abs、sum、div。$|x|$ 是唯一和 $x$ 一样大的中间结果；$x$ 被 abs 和 div 各读一遍。5 份 $x$ 对最少的 2 份。一组管一行合进一个 kernel，第二遍读 $x$ 在缓存里时，只剩最少的 2 份。` },
      { label: `${RMS_RATIO}：和分步写的 RMSNorm 一样`, why: 'RMSNorm 还有 $x \\cdot r$ 那个和 $x$ 一样大的中间结果。这里除法直接写出 $y$，少一个中间结果，少搬 2 份。' },
    ],
  },
]
</script>

# 2-10 Norm 与融合

<div class="nm-hello">
  <Mascot class="nm-hello__art" :size="64" />
  <p class="nm-hello__line">先把一行合成一两个数，再逐个算完：两步写进一张工作单。</p>
</div>

{{ PREV.code }} 关一组管一行：先合出整行的最大值和指数和，再逐个算出结果。Norm 也是这两步：先把一行归约成一两个统计量，再拿它们逐个处理这一行的数。[RMSNorm](/handbook/#rms-norm) 只要平方和，[LayerNorm](/handbook/#layer-norm) 要均值和方差。

照公式分步写，每一步是一个算子，中间结果一遍遍进出显存。这一关先数清分步写法搬了多少，再把归约和逐元素操作[融合](/handbook/#fusion)进一个 kernel，最后让整行留在寄存器里，$x$ 只读一遍。

两条路线做同一道题。HIP 路线用 `%%hip` 的 `norm_f32` 写法，组内合并照样用 `block_sum`；Triton 路线一个 program 管一行，合并用 `tl.sum`。硬件上发生了什么，两条路线共用一套讲解。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看一次读完的 LayerNorm 七种形状是不是都对，行里有整行加减 1000 的，也不能写到输出外面；★2、★3 在 {{ SHAPE }} 上和同一张卡上的 `F.layer_norm` 比。两边读写的字节一样，耗时之比就是有效带宽之比。

</Mission>

## 热身：分步写的 RMSNorm 搬了多少

照公式一步一步写 RMSNorm：每行平方的均值加 $\varepsilon$，开方取倒数，再乘回 $x$ 和 $w$。

```python
x = torch.randn(16384, 4096, device="cuda")  # 268 MB
w = torch.randn(4096, device="cuda")  # 每列一个数
y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
```

<Predict :stage="S" id="nm-p-bytes" :question="qBytes" :options="pBytes">

探索一的计数器把这一行拆成算子，一个一个数给你看。

</Predict>

## 探索一：数一数分步写法搬了多少

分步写法多搬的，大头是和 $x$ 一样大的[中间结果](/handbook/#intermediate)，其余是 $x$ 多读的一遍。统计量每行只有一两个数，进出显存花不了多少。

Notebook 用 {{ FUSION.code }} 关的[读写字节计数器](/handbook/#traffic-counter) `hg.traffic` 数四行：分步写的 RMSNorm、LayerNorm，PyTorch 自带的 `F.rms_norm`、`F.layer_norm`。数据同 {{ PREV.code }} 关：{{ SHAPE }} 的 FP32，{{ X }}。

<NormTraffic />

分步写的 RMSNorm 搬了最少的 {{ RMS_RATIO }} 倍，LayerNorm {{ LAYER_RATIO }} 倍，多出来的大头是 $x^2$、$x - \mu$ 这样整块的中间结果。自带的两行在 GPU 上各是一个算子，只多写每行一两个统计量，留给反向传播用。

归带宽管时，耗时跟着字节走（{{ FUSION.code }} 关）。Notebook 这一段在真卡上数这四行、计时，画字节—耗时图，看四个点是不是落在一条过原点的直线上。

实验档案馆的参考记录（{{ REF.name }}，HIP 路线那次）里，四个点差不多落在一条过原点的直线上，斜率合 600 GB/s。分步写的 RMSNorm 搬 1.88 GB、用 3.13 ms，LayerNorm 搬 3.22 GB、用 5.354 ms；`F.rms_norm`、`F.layer_norm` 各搬 537 MB，用 0.9377 ms、0.9347 ms。按一共搬的字节算，四行的带宽在 572.7–601.7 GB/s，Triton 路线那次几乎一样。

这几个带宽都比开跑前 `hg.peak()` 测的峰值（567.3 GB/s）高。峰值是拷贝测出来的（又读又写），不是上限：读多写少、或者有一部分读写落在缓存里的算子，有效带宽能比它高。

## 探索二：一行交给一组

归约和逐元素操作合进一个 kernel：统计量在组里合好，中间结果不再进显存，只剩读 $x$、写 $y$。

平方和要看完整行才知道，每个输出又都要用到它。所以同 {{ PREV.code }} 关，第 $g$ 组管第 $g$ 行：每个线程先在寄存器里加自己那几列的平方，组里合成整行的，再发给每个线程。每个线程拿着 $r = 1 / \sqrt{\operatorname{mean}(x^2) + \varepsilon}$，接着写自己那几列。

<RouteBlock route="hip">

**一组管一行**：Notebook 用 `%%hip` 的 `norm_f32` 写法，kernel 是 `kernel(const float* x, const float* w, const float* b, float* out, int rows, int cols)`（<a :href="NORM_TEMPLATE">norm_f32.hip</a>）。派组同 {{ PREV.code }} 关的 `rows_f32`：派 rows 组，第 $g$ 组管第 $g$ 行，`block_sum` 照样能用（<a :href="HELPERS">rows_f32_helpers.hip</a>）。$w$、$b$ 每列一个数；RMSNorm 没有 $b$，这时 kernel 拿到的 `b` 是空指针，不能读。

```cpp
__global__ void rms_two(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b，不读它
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c] * row[c];  // 第一遍：每个线程先算自己那几列
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);  // 组里合成整行的平方和：r = 1 / √(mean(x²) + ε)
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = row[c] * r * w[c];  // 第二遍：写
}
```

</RouteBlock>
<RouteBlock route="triton">

**一组管一行**：第 $g$ 个 program 管第 $g$ 行，一次读 `BLOCK` 个数，循环读完整行，同 {{ PREV.code }} 关的 `three_pass`。第一遍每个位置先各加各的平方，`tl.sum` 再合成整行的。

```python
@triton.jit
def rms_two_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # 一次读 BLOCK 个数：从 start 起的第 c 个
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：每个位置先各加各的平方
        v = tl.load(x_row + start + c, mask=start + c < cols, other=0.0)
        s += v * v
    r = tl.rsqrt(tl.sum(s, axis=0) / cols + 1e-5)  # 合成整行的平方和：r = 1 / √(mean(x²) + ε)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：再读一遍 x，乘上 r 和 w，写输出
        mask = start + c < cols
        v = tl.load(x_row + start + c, mask=mask)
        tl.store(out_row + start + c, v * r * tl.load(w_ptr + start + c, mask=mask), mask=mask)
```

</RouteBlock>

$r$ 每行只有一个数，在组里合好、发给每个线程，不写回显存。Notebook 用 {{ REDUCTION.code }} 关的记录本 `hg.rounds` 一轮轮记：先记分步写法和 two_pass。下面按字节估一估：

<NormRounds />

6 个算子合成一个，按字节算 two_pass 比 steps 快 {{ MISS_TIMES }} 到 {{ HIT_TIMES }} 倍，看第二遍读 $x$ 回不回显存。第二遍读的是这一组刚读过的那一行（{{ ROW_SIZE }}）。

按 {{ ROUTE.code }} 关的算法估，整张卡同时在算 {{ LIVE_ROWS }} 行，一共 {{ LIVE_SIZE }}，比 L2（{{ L2 }}）小（示意，只看 wave 的名额）：第二遍多半在缓存里。

参考记录里，two_pass 比 steps 快 3.34 倍（HIP）、3.37 倍（Triton），离按缓存算的 {{ HIT_TIMES }} 倍不远：第二遍读 $x$ 落在缓存里，没有变慢。two_pass 用了 0.9334 ms（HIP）、0.9246 ms（Triton），和 `F.rms_norm` 的 0.9377 ms 差不多。

## 探索三：整行留在寄存器里

整行读进寄存器，第二遍从寄存器里拿，$x$ 只读一遍。代价是每个线程要占住一段寄存器，行太长就装不下。

<RouteBlock route="hip">

**只读一遍**：同 {{ PREV.code }} 关挑战里的 `one_read`。每个线程拿 16 个数，放在 `float v[16]` 里，一组 256 个线程正好装下 4096 列。

```cpp
__global__ void rms_one(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：第 k 个数在第 c 列
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：平方和不变
        s += v[k] * v[k];
    }
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)  // 从寄存器里拿，不再读显存
        if (c < cols) out[blockIdx.x * cols + c] = v[k] * r * w[c];
}
```

<RowSlots route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**只读一遍**：同 {{ PREV.code }} 关挑战里的 `one_read`。`BLOCK` 取不小于列数的 2 的幂，整行一次读进来，留在寄存器里。

```python
@triton.jit
def rms_one_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：平方和不变
    r = tl.rsqrt(tl.sum(v * v, axis=0) / cols + 1e-5)
    tl.store(out_ptr + tl.program_id(0) * cols + c, v * r * tl.load(w_ptr + c, mask=c < cols), mask=c < cols)
```

<RowSlots route="triton" />

</RouteBlock>

没有数的位置填 0：0 是求和的[单位元](/handbook/#identity-element)，平方和不变。寄存器用得越多，一个 SIMD 上同时住得下的 wave 越少（[占用率](/handbook/#occupancy)），藏起等待的余地也越小。

Notebook「整行留在寄存器里」再记两轮：one_read 和 `F.rms_norm`。把上面的记录本记到第 4 轮，看按字节的估计。

参考记录里，one_read 没比 two_pass 快：HIP 0.9271 ms 对 0.9334 ms（1.01×），Triton 0.9509 ms 对 0.9246 ms（0.97×）。two_pass 的第二遍本来就在缓存里，只读一遍省下的只是从缓存再读一遍的时间。`F.rms_norm` 这一轮是 0.9325 ms、0.9324 ms：HIP 的 one_read 和它一样快，Triton 的慢 2%。

## 原理：融合的边界和方差的算法

Norm 是行归约加逐元素操作。归约的范围是一行，一组看得完，两步就合得进一个 kernel；逐元素那步要等归约做完，所以 $x$ 要么读两遍，要么整行留在寄存器里。

**两种 Norm**：一行有 $n$ 个数，$w$、$b$ 每列一个数，$\varepsilon$ 取 $10^{-5}$。RMSNorm 只要平方和一个统计量：

$$y = \frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \cdot w$$

LayerNorm 要两个，$\mu$、$\sigma^2$ 是这一行的均值和方差：

$$y = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot w + b$$

<ConceptCard term="rms-norm" code="F.rms_norm(x, (n,), w, eps)">

这一关的 rms_two、rms_one：组里合出平方和，$r = 1 / \sqrt{\operatorname{mean}(x^2) + \varepsilon}$ 发给每个线程，每个线程乘自己那几列。

</ConceptCard>

<ConceptCard term="layer-norm" code="F.layer_norm(x, (n,), w, b, eps)">

这一关挑战的 layer_one：两个统计量都在组里合，整行留在寄存器里，算方差时在寄存器里再走一遍。

</ConceptCard>

**融合的边界**：归约的范围决定能合到哪一步。一行的平方和，一组看得完，组里合好发给每个线程，统计量不用出组。归约要是跨了组，例如整个 $x$ 的均值，一组看不完，就要回到 {{ REDUCTION.code }} 关的两阶段，中间多一次显存往返。

**方差的算法**：LayerNorm 的方差有两种算法，数学上相等。平方的均值减均值的平方，$\sigma^2 = \operatorname{mean}(x^2) - \mu^2$，和、平方和在同一遍里求；先减均值再平方，$\sigma^2 = \operatorname{mean}((x - \mu)^2)$，要先有 $\mu$，得再走一遍。整行在寄存器里时，再走一遍不用读显存。

FP32 里两种算法不一样。下面一行 6 个数（示意），装进 8 个位置，后 2 个是空位：整行加 1000，再换方差的算法。

<VarianceLab />

整行加 1000，$\operatorname{mean}(x^2)$ 和 $\mu^2$ 都在 $10^6$ 上下，FP32 在那里相邻两个数差 {{ ULP }}。一减，前面的有效位都抵消了，方差只剩 {{ ULP }} 的整数倍。两个相近的大数相减，差里大半是舍入误差，这叫[灾难性抵消](/handbook/#catastrophic-cancellation)（catastrophic cancellation）。

先减均值，$x - \mu$ 回到 1 上下再平方，就避开了它：这是 {{ PREV.code }} 关[数值稳定](/handbook/#numerical-stability)的又一个例子。空位也要小心：填 0 对求和没有影响，减完均值就成了 $-\mu$，改好的写法只累加有数的位置。

<ConceptCard term="catastrophic-cancellation" code="(x * x).mean() - x.mean() ** 2">

这一关的例子：整行偏移 1000 时，$\operatorname{mean}(x^2)$ 和 $\mu^2$ 前六位都一样，FP32 一共只有七位上下的有效数字。先减均值再平方，就不用拿两个大数相减。

</ConceptCard>

<DeepDive title="出处：两个 Norm 算子和方差的算法">

- `F.layer_norm` 在 GPU 上调用 `aten::native_layer_norm`，返回 $y$、每行的均值和 rstd（$1 / \sqrt{\sigma^2 + \varepsilon}$）三个 Tensor，后两个给反向传播用；计数器把它们记成写中间结果，每个 {{ ROW_STAT }}。
- `F.rms_norm`：PyTorch 2.9 起，它在 GPU 上调用 `aten::_fused_rms_norm`，返回 $y$ 和每行的 rstd（[layer_norm.cpp 的 rms_norm_symint](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/layer_norm.cpp)）。按源码，ROCm 的 GPU（在 PyTorch 里也叫 cuda）走的是同一条路：参考记录（{{ REF.name }}、PyTorch 2.13.0）里，`hg.traffic` 数出 1 个算子 `aten::_fused_rms_norm`，读 $x$、写 $y$ 各 268 MB，每行的 rstd 一共 65.5 KB。CPU 上它还是分步算，没有 GPU 的机器上数出来是 6 个算子。
- 一行太长、寄存器装不下时，读两遍也能算对方差：第一遍按 Welford 的递推边读边更新均值和 $(x - \mu)^2$ 的和，组里按 Chan 等人的公式合并（[维基百科上的推导](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm)）。Notebook 的练习 2 做的就是这个。
- Notebook 挑战的误差放宽到 $5 \times 10^{-3}$：整行偏移 1000 时，算对了也有舍入误差。FP32 在 1000 附近相邻两个数差 $6 \times 10^{-5}$；一行 4096 个数加起来在 $4 \times 10^6$ 上下，那里相邻两个数差 0.25，均值本身就带着误差。

</DeepDive>

<DeepDive title="示意图简化了什么">

- 探索一按算法数，同 `hg.traffic`：不是硬件计数器的读数，缓存截住的也照记。`F.rms_norm` 那一行按 GPU 上的一个算子画。
- 探索二的「最快」只按搬的字节和峰值带宽算，没算启动和计算；$w$ 每组都读，按一遍算；第二遍读 $x$ 在不在缓存里是开关，不是模拟。同时在算几行按 {{ ROUTE.code }} 关的算法估，只看 wave 的名额，没算寄存器。
- 探索三只画两个线程的位置。Triton 怎样把数分给线程由编译器定，这里按平均分算。
- 原理的方差按 FP32 一步一步算、从左往右加，每一步分开舍入；GPU 上先各个线程加、再在组里合，舍入的位置不同，误差的大小会变，量级一样。编译器还可能把 $\operatorname{mean}(x^2) - \mu^2$ 合成一条乘加（FMA），$\mu^2$ 不先舍入：这时一行只有一个数也会算错，见挑战一节。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先把只读一遍的 `layer_one` 写对，再和 `F.layer_norm` 比速度。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '达到 torch 的八成', '比 torch 快 2%']" note="">
<template #star1>

- **写什么**：只读一遍的 `layer_one`。整行留在寄存器里，均值、方差、结果都从寄存器里算。
- **改哪里**：标了 TODO 的地方。方差换成在寄存器里再走一遍，先减均值再平方，只算有数的位置。
- **怎么查**：`hg.check` 用七种形状校验，形状同 {{ PREV.code }} 关。输入都先过 `shifted`，每三行依次整行加 1000、不变、减 1000；参考答案按 FP64 算，误差放宽到 $5 \times 10^{-3}$，`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：`hg.compare` 在 {{ SHAPE }} 上比分步写的 `layer_steps`、`F.layer_norm` 和你的 `layer_one`。
- **看哪里**：「相对 torch」那一列，是 $\text{torch 的耗时} / \text{你的耗时}$，不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：还是「相对 torch」那一列，不小于 1.02 就拿到。

</template>
</StarGoals>

★3 要快出 2%，是因为 `F.layer_norm` 已经贴着峰值带宽跑：参考记录（{{ REF.name }}）里，它占峰值的 101.8%（HIP）、101.9%（Triton）。默认配置的 HIP 版 layer_one 和它一样快（相对 torch 1.00），谁快谁慢差在噪声里；调过配置能快 3%–4%，数字在本节末尾。

没改 TODO 时，七种形状都错，连 1 × 1 也是：一行只有一个数，按公式方差是 0；可 GPU 上编译器把「平方的均值减均值的平方」编成一条乘加（FMA）指令，$\mu^2$ 不先舍入，减出来的是 $x^2$ 的舍入误差。它可能是负数，开方得 NaN。参考记录的说明里记着这条指令：HIP 版是 `s_fmac_f32`，Triton 版是 `v_fma_f32`。

只改了先减均值、空位还算进方差时，1 × 1 和 64 × 4096 是对的。1 × 1 那一行 $x - \mu$ 正好是 0，方差算大了也不影响结果；64 × 4096 一行正好装满，没有空位。

<RouteBlock route="hip">

**一次读完的 LayerNorm**：起手代码同一遍求和、求平方和，方差用平方的均值减均值的平方。两处 TODO：删掉求平方和的那一行；照写输出的那个循环，在寄存器里再走一遍 `v[k]`，只累加 `c < cols` 的位置。

```cpp
__global__ void layer_one(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], s = 0.0f, q = 0.0f;  // 每个线程拿 16 个数，留在寄存器里
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：同时求和、求平方和
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：和、平方和都不变
        s += v[k];
        q += v[k] * v[k];  // TODO：删掉这一行
    }
    float mean = block_sum(s) / cols;
    float var = block_sum(q) / cols - mean * mean;  // TODO：改成在寄存器里再走一遍，先减均值再平方
    float r = rsqrtf(var + 1e-5f);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = (v[k] - mean) * r * w[c] + b[c];
}
```

Notebook 里 `config = {"block": 256}`，校验和比较都用它。一行最多 $16 \times \mathrm{block}$ 个数，所以校验的形状都不超过 4096 列。不够快就把 block 改成 512 或 1024：每个线程只用得上 8 个或 4 个位置，可以把 16 改小再编译。

</RouteBlock>
<RouteBlock route="triton">

**一次读完的 LayerNorm**：起手代码的方差用平方的均值减均值的平方。一处 TODO：改成先减均值再平方，用 `tl.where(c < cols, v - mean, 0.0)` 把没有数的位置换成 0。

```python
@triton.jit
def layer_one_kernel(x_ptr, w_ptr, b_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：和、平方和都不变
    mean = tl.sum(v, axis=0) / cols
    var = tl.sum(v * v, axis=0) / cols - mean * mean  # TODO：改成先减均值再平方，没有数的位置不算
    y = (v - mean) * tl.rsqrt(var + 1e-5)
    y = y * tl.load(w_ptr + c, mask=c < cols) + tl.load(b_ptr + c, mask=c < cols)
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)
```

Notebook 里 `config = {"num_warps": 4}`，校验和比较都用它。wave 32 的卡上，一个 program 是 $4 \times 32 = 128$ 个线程，4096 个数每个线程拿 32 个。不够快就把 `num_warps` 改成 8 或 16。

</RouteBlock>

和 torch 比的单元两条路线一样。有效带宽都按计数器数出的 layer_norm「最少要搬」算：$x$、$w$、$b$ 各读一遍，结果写一遍。

```python
out = torch.empty_like(x)
result = hg.compare(
    {"steps": lambda: layer_steps(x),  # 分步写法：9 个算子，中间结果进出显存
     "torch": lambda: F.layer_norm(x, (4096,), w, b, eps),
     "mine": lambda: layer_one(x, w, b, out=out, **config)},
    bytes_moved=lines.least["layer_norm"],  # x、w、b 各读一遍，结果写一遍
)
metrics = result.metrics("mine")
```

按字节算，steps 搬的是另外两行的 {{ LAYER_RATIO }} 倍。参考记录（{{ REF.name }}）里，steps 用了 5.343 ms，是 `F.layer_norm` 的 5.7 倍（相对 torch 0.17）。

挑战填参考解、换过配置时，mine 比 `F.layer_norm` 快 3%–4%：HIP 版 `block = 512`，0.8991 ms 对 0.9293 ms，相对 torch 1.03；Triton 版 `num_warps = 16`，0.8918 ms 对 0.9291 ms，1.04。默认配置只有 1.00（HIP，`block = 256`）和 0.98（Triton，`num_warps = 4`），拿得到 ★2，拿不到 ★3。

Notebook 练习 3 让 `torch.compile` 把 steps 的 9 个 kernel 合成 1 个：0.9094 ms，相对 `F.layer_norm` 也是 1.03。

<LabCard />

## 你现在能……

- 用读写字节计数器数出分步写的 Norm 搬了最少的几倍，说出多搬的是哪几个中间结果
- 把一行的归约和逐元素操作融合进一个 kernel：一组管一行，统计量在组里合好、发给每个线程
- 让整行留在寄存器里只读一遍 $x$，用先减均值再平方算方差，避开灾难性抵消，空位不算进方差

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关的 rms_one 只能直接调用，PyTorch 看不见它。下一关把它注册成 PyTorch 的算子，再换进一个小模型。

- 回到基础：[旧版第 13 章 13.1 行统计量与逐列权重](/part2-kernels/chapter13/#rmsnorm-semantics)：一行 [3, 4] 的 RMSNorm 一步一步算；[13.2 归约依赖与融合范围](/part2-kernels/chapter13/#rmsnorm-dataflow)：哪几步依赖整行，哪几步能合进一个 kernel。
- 深入一层：[旧版第 13 章 13.4 HIP 与 Triton 优化路线](/part2-kernels/chapter13/#rmsnorm-implementation)：HIP 比较一行交给多少个线程，Triton 比较 warps 和短行时一个 program 管几行。残差加法也融合进来，见外部练习题 [LeetGPU Fused Residual Add and RMS Norm 的题解](/dungeon/external/leetgpu-fused-residual-add-rms-norm/)。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-norm/hip-rx-9070-xt-2026-12-23">探索一的字节按算法数，同 hg.traffic：分步写的两行和 F.layer_norm，和没有 GPU 的机器上数出来的逐个算子一样（torch 2.15）；F.rms_norm 按 GPU 上的一个算子数，参考记录里数出来也是一个。探索二的「最快」按峰值带宽算：导入了带峰值的 GPU 卡片就按你的卡，档案馆里有 {{ ROOF.code }} 关的记录就按记录，都没有时按 {{ HW.name }} 的标称带宽（{{ BW }}，出自 AMD 产品页），标「示意」；同时在算几行按 {{ ROUTE.code }} 关的算法估。探索三的位置按代码数；原理的一行 6 个数是示意，方差按 FP32 每一步分开舍入算。正文里四行的字节和耗时、四轮和挑战的耗时、相对 torch 的倍数，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，配置换成 <code>block = 512</code>，末尾接了换配置的对比和三道练习；没改 TODO 时方差那一行编成哪条指令，写在记录的说明里。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-norm/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战的配置换成 <code>num_warps = 16</code>。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-9 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.nm-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.nm-hello__art {
  flex: none;
}

.nm-hello__line {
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
.hg-shell.is-plain .nm-hello__art {
  display: none;
}

.hg-shell.is-plain .nm-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

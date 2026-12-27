---
layout: stage
stage: forge-softmax
newTerms: [softmax, numerical-stability, online-softmax]
evidence: mixed
description: 照公式直接算 softmax，数一大就是 nan；先减最大值就稳了。再让一组线程合力算一行：各自求最大值和指数和，在组里合好发给每个线程；用在线算法把读三遍减成两遍。挑战只读一遍，在 16384 × 4096 上和 torch.softmax 比。
---

<script setup>
import { neighborsOf, stageById } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import OverflowLab from './scenes/OverflowLab.vue'
import RowTeam from './scenes/RowTeam.vue'
import OnlineSweep from './scenes/OnlineSweep.vue'
import {
  ELEMENT_BYTES, EXP_LIMIT, FP32_MAX, NOTEBOOK_COLS, NOTEBOOK_ROWS, ONE_READ_SLOTS, PASSES, PASS_READS, ROW_GROUP_THREADS,
  ROW_LENGTHS, STAGE_ID, WAVE, X_BYTES, rowFit, softmaxRow, valueTex, valueText,
} from './softmax.ts'
import { SPEC_PEAK, msText } from '../roofline/roofline.ts'
import { trafficBytes } from '../fusion/fusion.ts'
import { BOOK_DEVICE, SLOTS_PER_CU } from '../route-advanced/launch.ts'
import { bytesText } from '../trusted-timing/timing.ts'

const S = STAGE_ID
// Notebook 的数据：16384 × 4096 的 FP32（同 2-7 的 x）。
const SHAPE = `${NOTEBOOK_ROWS} × ${NOTEBOOK_COLS}`
const GOAL = `写一个只读一遍的 softmax：整行加减 1000 也能算对，在 ${SHAPE} 上打败同一张卡上的 torch.softmax。`
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const ROUTE = stageById('forge-route-advanced')
const TOOLS = stageById('forge-agent-tools')
const RELIABLE = stageById('forge-reliable-loop')
const ATTENTION = stageById('trial-attention')

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const BW = formatParam(HW.params.memoryBandwidth)
const L2 = formatParam(HW.params.l2Cache)
const IC = formatParam(HW.params.infinityCache)
// 实验档案馆的参考记录在这张卡上测（R-03），硬件参数同样从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']
const ROWS_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/rows_f32.hip')
const HELPERS = githubUrl('notebooks/common/src/hello_gpu/templates/rows_f32_helpers.hip')

const X_SIZE = trafficBytes(X_BYTES)
const ROW_SIZE = bytesText(NOTEBOOK_COLS * ELEMENT_BYTES)
const LIMIT = EXP_LIMIT.toFixed(1)
const MAX_TEX = valueTex(FP32_MAX)

// 原理一节：2^26 个数换三种行长，一行交给一组 256 个线程或一个 wave，每个线程拿几个、one_read 的 v[16] 装不装得下。
const GROUP_WAVES = ROW_GROUP_THREADS / WAVE
const FIT = ROW_LENGTHS.map((cols) => {
  const fits = [ROW_GROUP_THREADS, WAVE].map((threads) => rowFit(cols, threads))
  return { cols, rows: fits[0].rows, cells: fits.map((f) => `${f.perThread} 个，${f.fits ? '装得下' : '装不下'}`) }
})
const LONG = rowFit(ROW_LENGTHS[2], WAVE)
// 三种写法各读几遍 x：每次读都回显存时搬多少字节，按标称带宽最快多久（示意）。
const PASS_ROWS = PASSES.map((name) => {
  const bytes = (PASS_READS[name] + 1) * X_BYTES // x 读几遍，再写一遍结果
  return { name, reads: PASS_READS[name], bytes: trafficBytes(bytes), ms: msText((bytes / (SPEC_PEAK.gbps * 1e9)) * 1000) }
})
// 同时在算几行：按 2-6 的算法，一个 CU 最多住 SLOTS_PER_CU 个 wave，一组 8 个 wave（只看 wave 的名额）。
const LIVE_ROWS = (SLOTS_PER_CU / GROUP_WAVES) * BOOK_DEVICE.cus
const LIVE_SIZE = bytesText(LIVE_ROWS * NOTEBOOK_COLS * ELEMENT_BYTES)
// 原理一节拿参考记录对照：按上表的字节，three_pass 搬的是 one_read、online 的几倍；练习 2 的一行有多大。
const OVER_ONE_READ = (PASS_READS.three_pass + 1) / (PASS_READS.one_read + 1)
const OVER_ONLINE = ((PASS_READS.three_pass + 1) / (PASS_READS.online + 1)).toFixed(2)
const LONG_ROW_SIZE = bytesText(ROW_LENGTHS[2] * ELEMENT_BYTES)

const pNaive = [
  { label: '[0.0900, 0.245, 0.665]：和 [0, 1, 2] 算出来的一样', why: `数学上一样：整行加同一个数，结果不变。可 FP32 存不下 $e^{1000}$：指数超过约 ${LIMIT}，就成了 inf。` },
  { label: '[nan, nan, nan]', correct: true, why: `$e^{1000}$ 超过 FP32 最大的数（约 $${MAX_TEX}$），三个指数都成了 inf，指数和也是 inf；$\\text{inf} / \\text{inf}$ 是 nan。` },
  { label: '[0, 0, 1]：最大的那个占满', why: 'inf 不是最大的有限数。$\\text{inf} / \\text{inf}$ 没有定义，结果是 nan，不是 1。' },
  { label: '程序报错，停下来', why: '浮点溢出不报错，安安静静地成了 inf，再传成 nan。所以要先减最大值，再拿大数、小数都校验一遍。' },
  { label: '我不确定', why: '不确定也没关系，「探索一」会把这一行的每一步都摆出来。' },
]

const pAgent = [
  { label: '收下：randn 上七种形状都对，还快了 2%', why: `randn 的数离 0 不远，指数要超过约 ${LIMIT} 才溢出，这组校验查不出来。整行加 1000，$e^{1000}$ 就成了 inf。` },
  { label: '退回改动：整行加减 1000 的那组校验全错了', correct: true, why: '先减最大值换来的就是不溢出。去掉它省一次减法，换来的是数一大就出 nan。正确性先过关，才轮得到比快慢。' },
  { label: '收下，把加减 1000 的那组校验删掉：真实数据没那么大', why: '删掉校验，错还在。softmax 的输入可能很大，例如注意力分数；整行偏大、偏小，正是这一关挑战要查的。' },
]

// 检查点第 1 题：每个指数都存得下，指数和溢出。
const SUM_CASE = softmaxRow([88, 88, 88, 88], false)
const E88 = valueTex(SUM_CASE.exps[0])
const SUM_OUT = `[${SUM_CASE.out.map(valueText).join(', ')}]`
// 检查点第 2 题：m = 1、s = 2.0 时读到 3。
const SCALE = valueTex(Math.exp(1 - 3))
const REBASED = valueTex(2 * Math.exp(1 - 3) + 1)
const KEPT = valueTex(2 + Math.exp(3 - 1))

const checkpoint = [
  {
    q: `一行是 [88, 88, 88, 88]（FP32），照公式直接算，不先减最大值。$e^{88}$ 约 $${E88}$，FP32 最大的数约 $${MAX_TEX}$。结果是什么？`,
    options: [
      { label: '[0.250, 0.250, 0.250, 0.250]：每个指数都存得下', why: `每个指数都存得下，加起来就超了：四个 $${E88}$ 的和成了 inf。溢出不只看单个数，也看指数和。` },
      { label: SUM_OUT, correct: true, why: '指数和超过上限成了 inf，$\\text{有限的数} / \\text{inf}$ 是 0。四个结果加起来不是 1，也不报错。先减最大值，每个指数都是 $e^0 = 1$，指数和是 4。' },
      { label: '[nan, nan, nan, nan]', why: 'nan 要 $\\text{inf} / \\text{inf}$ 或 $0 / 0$。这里分子都是有限的数，只有分母成了 inf，结果是 0。' },
    ],
  },
  {
    q: '在线算法读到一半：$m = 1$，$s = 2.0$（以 1 为基准）。下一个数是 3。读完它，$m$ 和 $s$ 是多少？',
    options: [
      { label: `$m = 3$，$s \\approx ${REBASED}$`, correct: true, why: `最大值换成 3：旧的 $s$ 乘 $e^{1-3} \\approx ${SCALE}$，换到新基准，再加 $e^{3-3} = 1$。` },
      { label: '$m = 3$，$s = 3.0$', why: '这是直接加上 $e^{3-3} = 1$。旧的 $s$ 是按 1 算的，基准换成 3，要先乘 $e^{1-3}$。' },
      { label: `$m = 1$，$s \\approx ${KEPT}$`, why: `基准不换，加上 $e^{3-1}$，数学上也对：它是 ${REBASED} 的 $e^2$ 倍。可新来的数比 $m$ 大得多时，$e^{x-m}$ 会溢出，所以基准要换成更大的那个。` },
    ],
  },
  {
    q: `three_pass 里，有人照 ${PREV.code} 的 block_sum 写了一个 block_max：只有线程 0 拿到整行的最大值，别的线程手里是没合完的数。结果会怎样？`,
    options: [
      { label: '还是对的：每个数减去哪个数，结果都不变', why: '整行减同一个数，结果才不变。各个线程减的不一样，同一行的指数各按各的基准算，指数和也合不对。' },
      { label: '结果不对：别的线程减的不是整行的 $m$', correct: true, why: '第二遍、第三遍，每个线程都要用整行的 $m$ 和 $s$。所以 rows_f32 的 block_max、block_sum 多一步：合好的数，组里每个线程都拿到一份。' },
      { label: '还是对的，只是慢：别的线程要等线程 0', why: '别的线程不会等，拿着手里的数接着算。kernel 不报错，结果是错的，要靠校验查出来。' },
    ],
  },
]
</script>

# 2-9 Softmax

<div class="sm-hello">
  <Mascot class="sm-hello__art" :size="64" />
  <p class="sm-hello__line">数一大，指数就存不下。先减最大值，再让一组人合力算一行。</p>
</div>

{{ PREV.code }} 关把一串数合成一个。[softmax](/handbook/#softmax) 一行要合两次：先求最大值，再求指数和，每个输出又都要用到这两个数。这一关先看照公式直接算为什么出 nan，再让一组线程合力算一行，最后把读这一行的遍数从三遍减到一遍。

两条路线做同一道题。HIP 路线自己写一组线程怎样分一行，组内合并用 `%%hip` 自带的 `block_max`、`block_sum`；Triton 路线写 `tl.max`、`tl.sum`。硬件上发生了什么，两条路线共用一套讲解。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看七种形状是不是都算对，行里有整行加减 1000 的，也不能写到输出外面；★2、★3 在 {{ SHAPE }} 上和同一张卡上的 `torch.softmax` 比。两边读写的字节一样，耗时之比就是有效带宽之比。

</Mission>

## 热身：照公式直接算

softmax 把一行数变成一行概率：每个数取指数，再除以整行的指数和。

$$\operatorname{softmax}(x)_c = \frac{e^{x_c}}{\sum_j e^{x_j}}$$

照这个公式算一行 FP32 数：

```python
x = torch.tensor([1000.0, 1001.0, 1002.0], device="cuda")
torch.exp(x) / torch.exp(x).sum()
```

<Predict :stage="S" id="sm-p-naive" question="这一行算出来是什么？" :options="pNaive">

「探索一」会把这一行的每一步摆出来，再换几种大小试试。

</Predict>

## 探索一：指数会溢出

照公式直接算，数大了指数成 inf，数小了指数成 0，结果都是 nan。先减最大值，结果不变，也不会溢出。

FP32 最大的数约 ${{ MAX_TEX }}$，也就是 $e^{{{ LIMIT }}}$。给一行数整行加一个数，再打开或关掉「先减最大值」：

<OverflowLab />

每个数都减去同一个数 $a$，分子分母都乘上 $e^{-a}$，结果不变：

$$\frac{e^{x_c - a}}{\sum_j e^{x_j - a}} = \frac{e^{-a}\,e^{x_c}}{e^{-a} \sum_j e^{x_j}} = \frac{e^{x_c}}{\sum_j e^{x_j}}$$

减的是最大值时，最大的一项是 $e^0 = 1$，其余都在 0 和 1 之间：不会溢出，指数和至少是 1，也不会出现 $0 / 0$。换一个等价的算法，让中间结果不出界，这叫[数值稳定](/handbook/#numerical-stability)（numerical stability）。

Notebook「指数会溢出」一段在真卡上算 [1000, 1001, 1002] 和 [-1002, -1001, -1000] 两行，再和 `torch.softmax` 对照。之后的数据是 {{ SHAPE }} 的 FP32（{{ X_SIZE }}），每三行一轮：整行加 1000、不变、减 1000。大数、小数都在里面，没先减最大值一定查得出来。

## 探索二：一行交给一组

一行的最大值和指数和，要看完整行才知道，每个输出又都要用到它们。所以一组管一行：组里每个线程管几列，先在寄存器里合自己那几列，再在组里合；合好的数，每个线程都要拿到一份。

Notebook 里 $x$ 有 {{ NOTEBOOK_ROWS }} 行，就派 {{ NOTEBOOK_ROWS }} 组，第 $g$ 组管第 $g$ 行。最直接的写法分三遍：最大值、指数和、写输出，每一遍都把这一行读一遍。

<RouteBlock route="hip">

**一组管一行**：Notebook 用 `%%hip` 的 `rows_f32` 写法：kernel 是 `kernel(const float* x, float* out, int rows, int cols)`，派 rows 组，`out` 和 `x` 一样大（<a :href="ROWS_TEMPLATE">rows_f32.hip</a>）。`block_max`、`block_sum` 是它放在你的 kernel 前面的两个函数，写法同 {{ PREV.code }} 关的组内合并，多一步：合好的数发给组里每个线程（<a :href="HELPERS">rows_f32_helpers.hip</a>）。

```cpp
__global__ void three_pass(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float m = -INFINITY, s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);  // 第一遍：每个线程先看自己那几列
    m = block_max(m);  // 组里合成整行的最大值，每个线程都拿到一份
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(row[c] - m);  // 第二遍：指数和
    s = block_sum(s);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - m) / s;  // 第三遍：写
}
```

<RowTeam route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**一组管一行**：第 $g$ 个 program 管第 $g$ 行，一次读 `BLOCK` 个数，循环读完整行。第一遍的 $m$ 有 `BLOCK` 个格子，第 $c$ 个位置记下它见过的最大值；`tl.max` 再把这些格子合成一个数，program 里接下来的代码都能用它。

```python
@triton.jit
def three_pass_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # 一次读 BLOCK 个数：从 start 起的第 c 个
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：每个位置记下见过的最大值
        m = tl.maximum(m, tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")))
    m = tl.max(m, axis=0)  # 合成整行的最大值
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：指数和
        s += tl.exp(tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")) - m)
    s = tl.sum(s, axis=0)
    for start in tl.range(0, cols, BLOCK):  # 第三遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
```

<RowTeam route="triton" />

</RouteBlock>

没有数的位置拿 $-\infty$ 顶上：取最大值时它总是输，取指数是 0。它就是 {{ PREV.code }} 关说的[单位元](/handbook/#identity-element)。

三遍各把这一行读一遍，最少只要读一遍。后两遍读的是这一组刚读过的那一行（{{ ROW_SIZE }}），还在缓存里就不用回显存。Notebook「一行交给一组」一段用 `hg.rounds` 记 three_pass 这一轮，带宽按读一遍、写一遍算，再和 {{ ROOF.code }} 测的峰值带宽比。

实验档案馆的参考记录（{{ REF.name }}，峰值带宽 567.3 GB/s）里，three_pass 这一轮 HIP 版 0.9852 ms、544.9 GB/s，占峰值的 96.1%；Triton 版 0.9173 ms、585.3 GB/s，占 103.2%。读了三遍，按读一遍、写一遍算的带宽还在峰值附近：后两遍多半落在缓存里，没回显存。

占峰值超过 100% 不是算错：峰值是 `hg.peak()` 拷贝测出来的，不是这张卡的上限。同一条参考记录里，`torch.softmax` 也是读一遍、写一遍，跑到 596.2 GB/s，比它高 5.1%。

## 探索三：少读一遍：在线算法

前两遍能合成一遍：边读边记见过的最大值 $m$ 和以 $m$ 为基准的指数和 $s = \sum_j e^{x_j - m}$。最大值从 $m$ 变成 $m'$ 时，先把旧的 $s$ 乘 $e^{m-m'}$，换到新的基准上。这叫[在线 softmax](/handbook/#online-softmax)（online softmax）。

<OnlineSweep />

换个顺序读，读完的 $m$、$s$ 都一样，变的只是换了几次基准。组里合的时候也要换基准：先合出整行的最大值，每份 $s$ 都换到这个基准上，再加起来。第二遍写输出，一共读两遍。

<RouteBlock route="hip">

**边读边换基准**：每个线程读自己那几列，各记一份 $m$、$s$，最后在组里合：

```cpp
__global__ void online(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float m = -INFINITY, s = 0.0f;  // 见过的最大值 m，以 m 为基准的指数和 s
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {  // 第一遍同时求 m 和 s
        float v = row[c], bigger = fmaxf(m, v);
        s = s * expf(m - bigger) + expf(v - bigger);  // 最大值变了，旧的 s 先换到新的基准上
        m = bigger;
    }
    float row_max = block_max(m);
    s = block_sum(s * expf(m - row_max));  // 每个线程的 s 先换到整行的基准上，再合起来
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - row_max) / s;  // 第二遍
}
```

</RouteBlock>
<RouteBlock route="triton">

**边读边换基准**：每读一段，先用 `tl.max`、`tl.sum` 合出这一段的，再并进整个 program 的那一份：

```python
@triton.jit
def online_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols
    c = tl.arange(0, BLOCK)
    m = tl.full((), float("-inf"), tl.float32)  # 见过的最大值 m，以 m 为基准的指数和 s
    s = tl.zeros((), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍同时求 m 和 s
        x = tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf"))
        bigger = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - bigger) + tl.sum(tl.exp(x - bigger), axis=0)  # 旧的 s 先换到新的基准上，再加上这一段
        m = bigger
    for start in tl.range(0, cols, BLOCK):  # 第二遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
```

</RouteBlock>

少读一遍，换基准却要多算指数：HIP 版每个数多算一次，Triton 版每一段多算一次。Notebook「少读一遍：在线算法」一段再记 online 和 torch 两轮。

参考记录里，少读一遍没省下多少时间：HIP 版 online 0.9309 ms，速度是 three_pass 的 1.06 倍；Triton 版 0.926 ms，反倒比 three_pass 慢一点（0.99 倍）。省掉的那一遍，多半本来读的就是缓存。`torch.softmax` 还要快一些：HIP 那次 0.9005 ms，速度是 online 的 1.03 倍；Triton 那次 0.8983 ms，1.03 倍。

## 原理：一行交给谁、读几遍

一组管一行：先各自合，再一起合，合好的数每个线程拿一份。行多长，决定交给一组还是一个 wave，也决定能不能只读一遍。

**交给一组，还是一个 wave**：一组 {{ ROW_GROUP_THREADS }} 个线程是 {{ GROUP_WAVES }} 个 wave。组里合一次，先做 [wave 内归约](/handbook/#wave-reduction)，再经 LDS 合 {{ GROUP_WAVES }} 个 wave，中间要[同步屏障](/handbook/#barrier)等齐。一组只有一个 wave 时，只剩 wave 内归约，不用等别的 wave。

同样 $2^{26}$ 个数，换三种行长（Notebook 的练习 1、正文、练习 2）。每个线程拿几个数，HIP 的 one_read 用 `float v[16]` 装不装得下：

| 一行多少个数 | 一共几行 | 一组 {{ ROW_GROUP_THREADS }} 个线程 | 一个 wave（{{ WAVE }} 个线程） |
| --- | --- | --- | --- |
| {{ FIT[0].cols }} | {{ FIT[0].rows }} | {{ FIT[0].cells[0] }} | {{ FIT[0].cells[1] }} |
| {{ FIT[1].cols }} | {{ FIT[1].rows }} | {{ FIT[1].cells[0] }} | {{ FIT[1].cells[1] }} |
| {{ FIT[2].cols }} | {{ FIT[2].rows }} | {{ FIT[2].cells[0] }} | {{ FIT[2].cells[1] }} |

- 行短：一组 {{ ROW_GROUP_THREADS }} 个线程，每个线程只拿 1 个数，组里合两次的开销摊不开；交给一个 wave，每个线程拿 8 个，只在 wave 内交换。
- {{ NOTEBOOK_COLS }} 列：一组每个线程正好 {{ ONE_READ_SLOTS }} 个，整行能留在寄存器里，这就是挑战的 one_read。
- 行很长：寄存器放不下整行，只能多读几遍，在线算法读两遍。这时一共只有 {{ FIT[2].rows }} 行：一行一个 wave，整张卡只派出 {{ LONG.waves }} 个 wave，每个 CU {{ LONG.waves / BOOK_DEVICE.cus }} 个，{{ ROUTE.code }} 的算法里一个 CU 能住 {{ SLOTS_PER_CU }} 个。

**读几遍**：{{ SHAPE }} 的 $x$ 有 {{ X_SIZE }}。三种写法都只写一遍结果，读 $x$ 的遍数不一样。每次读都回显存时：

| 写法 | 读 $x$ 几遍 | 一共搬多少 | 按 {{ HW.name }} 的标称带宽最快多久（示意） |
| --- | --- | --- | --- |
| three_pass | {{ PASS_ROWS[0].reads }} | {{ PASS_ROWS[0].bytes }} | {{ PASS_ROWS[0].ms }} |
| online | {{ PASS_ROWS[1].reads }} | {{ PASS_ROWS[1].bytes }} | {{ PASS_ROWS[1].ms }} |
| one_read | {{ PASS_ROWS[2].reads }} | {{ PASS_ROWS[2].bytes }} | {{ PASS_ROWS[2].ms }} |

后两遍读的是同一行，还在缓存里就不用回显存。按 {{ ROUTE.code }} 的算法估，一个 CU 同时住 {{ SLOTS_PER_CU / GROUP_WAVES }} 组，整张卡同时在算 {{ LIVE_ROWS }} 行，一共 {{ LIVE_SIZE }}，比 L2（{{ L2 }}）小（示意，只看 wave 的名额）。

真卡上落没落在缓存里，比一比三种写法就知道。参考记录里它们差得不多：HIP 版 three_pass、online、one_read 依次是 0.9852、0.9309、0.893 ms，Triton 版是 0.9173、0.926、0.889 ms（one_read 是挑战调过配置的参考解）。按上表，three_pass 搬的字节是 one_read 的 {{ OVER_ONE_READ }} 倍，耗时只多 3%–10%：后两遍多半落在缓存里。

行长了，后两遍就不在缓存里了。练习 2 还是 $2^{26}$ 个数，一行拉长到 {{ FIT[2].cols }} 个（{{ LONG_ROW_SIZE }}），几百行同时在读：online 的速度是 three_pass 的 1.30 倍（HIP 版 1.416 ms 对 1.844 ms），Triton 版 1.29 倍（1.427 ms 对 1.848 ms）。按上表的字节算是 {{ OVER_ONLINE }} 倍，实测差不多：几乎每一遍都回了显存，少读一遍就省一遍的时间。

<ConceptCard term="softmax" code="torch.softmax(x, dim=-1)">

第 $c$ 个结果是 $e^{x_c}$ 除以整行的指数和：都是正数，一行加起来是 1，大的数分得多。整行加同一个数，结果不变，所以总能先减最大值再算。

</ConceptCard>

<ConceptCard term="numerical-stability" code="x - x.max()">

数学上等价的几种算法，存成 FP32 以后结果不一样。照公式直接算，指数超过约 {{ LIMIT }} 成了 inf，很小的数成了 0；先减最大值，每个指数都落在 0 到 1 之间。

</ConceptCard>

<ConceptCard term="online-softmax" code="s = s * exp(m - bigger) + exp(x - bigger)">

一对 $(m, s)$ 就能代表读过的一段。两段合起来：$m = \max(m_1, m_2)$，两份 $s$ 换到新的基准上再相加，$s = s_1 e^{m_1 - m} + s_2 e^{m_2 - m}$。一个线程里边读边并、组里合、组和组之间合，用的都是这一条。

</ConceptCard>

<DeepDive title="出处：FP32 的上限、在线 softmax 和组内合并">

- FP32 最大的有限数是 $(2 - 2^{-23}) \times 2^{127}$，约 ${{ MAX_TEX }}$，自然对数约 {{ EXP_LIMIT.toFixed(2) }}。Notebook 第一个单元用 `torch.finfo(torch.float32).max` 打印它和它的对数。超过它的结果存成 inf；$\text{inf} / \text{inf}$、$0 / 0$ 是 nan（IEEE 754）。
- 在线 softmax 出自 Milakov 和 Gimelshein 的论文 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)：边读边求最大值和指数和，换基准的就是上面那条式子。
- `rows_f32` 的 `block_max`、`block_sum`：先用 `__shfl_xor` 在 wave 内两两交换，每个 lane 都拿到整个 wave 的结果；再经 LDS 合几个 wave，组里每个线程按同样的顺序合一遍，拿到的数逐位相同。block 必须是 wave 大小的整数倍，`rows_f32` 启动前查过（<a :href="HELPERS">rows_f32_helpers.hip</a>）。
- Triton 的 `tl.max`、`tl.sum` 合出来的是一个数，program 里后面的代码都能直接用；编译成什么样，见 {{ PREV.code }} 关的出处。

</DeepDive>

<DeepDive title="示意图简化了什么">

- 探索一按 FP32 舍入算：$e^x$ 先按双精度算，再舍入到 FP32。GPU 上 `expf`、`tl.exp` 算的最后一位可能不同，页面只写三位有效数字。
- 探索二只画一行 16 个数、一组 4 个线程，组里合并画成一步。Notebook 里一组 {{ ROW_GROUP_THREADS }} 个线程（Triton 的 `BLOCK` 是 1024）、一行 {{ NOTEBOOK_COLS }} 个数，合并是 wave 内交换加 LDS。
- 探索三按双精度算，一次读一个数；Triton 版一次读一段，规则一样。
- 原理一节的「最快多久」按标称带宽算，假设每次读都回显存；同时在算几行按 {{ ROUTE.code }} 的算法估，只看 wave 的名额，没算寄存器。这一关的 $x$ 有 {{ X_SIZE }}，比 {{ HW.name }} 的 L2（{{ L2 }}）和 Infinity Cache（{{ IC }}）都大。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先把 `one_read` 写对，再和 `torch.softmax` 比速度。

<StarGoals :stage="S" :stars="STARS" :heads="['算对', '达到 torch 的八成', '比 torch 快']" note="">
<template #star1>

- **写什么**：只读一遍的 `one_read`。一行读进寄存器就不再回显存，最大值、指数和、结果都从寄存器里算。
- **改哪里**：标了 TODO 的地方。一是先减最大值，二是没有数的位置填 $-\infty$。
- **怎么查**：`hg.check` 用七种形状校验，参考答案是 `torch.softmax`。输入都先过 `shifted`，有整行加 1000 的，也有减 1000 的；`guard=True` 还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：`hg.compare` 在 {{ SHAPE }} 上比 `torch.softmax` 和你的 `one_read`。
- **看哪里**：「相对 torch」那一列，是 $\text{torch 的耗时} / \text{你的耗时}$，不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：还是「相对 torch」那一列，不小于 1 就拿到。

</template>
</StarGoals>

TODO 原样时，加了 1000 的那一行 $e^{1000}$ 是 inf，七种形状都不对。只减了最大值、空位还填 0，也有好几种不对：减 1000 的那一行，填进去的 0 成了最大值。

<RouteBlock route="hip">

**只读一遍**：一行 {{ NOTEBOOK_COLS }} 个数，一组 {{ ROW_GROUP_THREADS }} 个线程，每个线程拿 {{ ONE_READ_SLOTS }} 个，放在 `float v[16]` 里。三处 TODO，$-\infty$ 写成 `-INFINITY`：

```cpp
__global__ void one_read(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], m = -INFINITY, s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：第 k 个数在第 c 列
        v[k] = c < cols ? row[c] : 0.0f;  // TODO：没有数的位置填 -INFINITY
        m = fmaxf(m, v[k]);
    }
    m = block_max(m);
    for (int k = 0; k < 16; ++k) s += expf(v[k]);  // TODO：先减最大值：expf(v[k] - m)
    s = block_sum(s);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = expf(v[k]) / s;  // TODO：同上
}
```

Notebook 里 `config = {"block": 256}`，校验和比较都用它。一行最多 $16 \times \mathrm{block}$ 个数，所以校验的形状都不超过 {{ NOTEBOOK_COLS }} 列。不够快就把 block 改成 512 或 1024：每个线程只用得上 8 个或 4 个位置，可以把 16 改小再编译。

</RouteBlock>
<RouteBlock route="triton">

**只读一遍**：`BLOCK` 取不小于列数的 2 的幂，整行一次读进来，留在寄存器里。两处 TODO，$-\infty$ 写成 `float("-inf")`：

```python
@triton.jit
def one_read_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # TODO：没有数的位置填 float("-inf")
    m = tl.max(x, axis=0)
    e = tl.exp(x)  # TODO：先减最大值：tl.exp(x - m)
    tl.store(out_ptr + tl.program_id(0) * cols + c, e / tl.sum(e, axis=0), mask=c < cols)

def one_read(x, out=None, num_warps=4):  # 调用方式同 three_pass；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    one_read_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

Notebook 里 `config = {"num_warps": 4}`，校验和比较都用它。wave 32 的卡上，一个 program 是 $4 \times 32 = 128$ 个线程，{{ NOTEBOOK_COLS }} 个数每个线程拿 32 个。不够快就把 `num_warps` 改成 8 或 16。

</RouteBlock>

和 torch 比的单元两条路线一样。两边都读一遍 $x$、写一遍结果，字节一样多：

```python
out = torch.empty_like(x)
result = hg.compare({"torch": lambda: torch.softmax(x, dim=-1), "mine": lambda: one_read(x, out=out, **config)},
                    bytes_moved=8 * x.numel())  # 读一遍 x、写一遍结果
metrics = result.metrics("mine")
```

参考记录里（{{ REF.name }}），Notebook 起始的配置只拿得到 ★2：「相对 torch」HIP 版 `block = 256` 是 0.97，Triton 版 `num_warps = 4` 是 0.95。换过配置才有 ★3：HIP 版 `block = 512` 是 1.01（0.893 ms 对 torch 的 0.8997 ms），Triton 版 `num_warps = 16` 是 1.01（0.889 ms 对 0.9004 ms）；`num_warps = 8` 是 0.9039 ms 对 0.9006 ms，还差一点。block 也不是越大越好：HIP 版改成 1024，只有 0.77。

<LabCard />

## 支线：如果让 Agent 来做

Agent 看不到上面的表，只读得到校验和计时工具返回的数。下面是一个 Agent 改了 one_read 以后读到的观察（假设的数）：

```json
{ "change": "one_read 去掉了减最大值，省一次减法",
  "checks_randn":   { "passed": 7, "total": 7 },
  "checks_shifted": { "passed": 0, "total": 7, "first_bad": "nan" },
  "median_ms": { "before": 0.95, "after": 0.93 } }
```

<Predict :stage="S" id="sm-p-agent" question="换你当 Agent：读到这份观察，下一步该做什么？" :options="pAgent">

按规则办事的 Agent 也这样定：哪一组校验没过，改动就不收。{{ TOOLS.code }} 关让 Agent 的工具多一层把关，{{ RELIABLE.code }} 关再让闭环识破只测了一种输入的「正确」。

</Predict>

## 你现在能……

- 说清照公式直接算 softmax 为什么出 nan，用先减最大值让指数不溢出
- 把一行交给一组：每个线程隔几列取数、先在寄存器里合，组里合好以后每个线程拿一份
- 说出三遍、在线算法、只读一遍各读几遍 $x$，按行长选一组还是一个 wave

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：LayerNorm、RMSNorm 也是一行先做归约，再逐个算出结果。这一关的一组管一行、整行留在寄存器里，下一关接着用。

- 回到基础：[旧版第 10 章 10.2 平移输入，避免指数溢出](/part2-kernels/chapter10/#softmax-stability)：整行减去同一个数为什么结果不变，[1000, 1001, 1002] 一步一步算。
- 深入一层：[旧版第 10 章 10.5 HIP 与 Triton 优化路线](/part2-kernels/chapter10/#softmax-implementation)：HIP 路线比较三阶段和融合，Triton 路线比较 warps 和逻辑宽度。只有一长行时，拆给很多组、再合各组的 $(m, s)$，见外部练习题 [LeetGPU Softmax 的题解](/dungeon/external/leetgpu-softmax/)。试炼场的 {{ ATTENTION.code }}「{{ ATTENTION.title }}」把在线 softmax 用到一块一块的注意力分数上。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-softmax/hip-rx-9070-xt-2026-12-23">探索一的结果按 FP32 舍入算<RichText text="（$e^x$" /> 先按双精度算再舍入），FP32 的上限由这种格式定死；探索二、三的数是示意，按 Notebook 的算法一步一步算出来。原理一节「最快多久」按 {{ HW.name }} 的标称带宽（{{ BW }}，出自 AMD 产品页）算，同时在算几行按 {{ ROUTE.code }} 的算法估；支线里的耗时是假设的数。正文里三轮和 one_read 的耗时、带宽，one_read 达到 torch.softmax 的几成，换配置和练习 2 的耗时，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解（block 换成 512），末尾接了换配置的对比和三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-softmax/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战的参考解把 <code>num_warps</code> 换成 16。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-8 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.sm-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.sm-hello__art {
  flex: none;
}

.sm-hello__line {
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
.hg-shell.is-plain .sm-hello__art {
  display: none;
}

.hg-shell.is-plain .sm-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

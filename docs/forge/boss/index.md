---
layout: stage
stage: forge-boss
newTerms: [reproducible-report, fingerprint]
evidence: mixed
description: 铸造城的毕业考：侦察三个 torch 对手（bias + GELU、softmax、RMSNorm），挑一个，用你的路线写一版七种形状都对、又比它快出噪声带的 kernel；再让 Agent 在同一个任务上复现，最后交一份带着源码和指纹、谁都能重跑复核的报告。
---

<script setup>
import { ref } from 'vue'
import { withBase } from 'vitepress'
import { isPublished, neighborsOf, stageById, stageHref } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import { lazy } from '@kit/lazy.ts'
import { OP_DEFAULT, PAIRS, STAGE_ID, TIMING_SHAPE, byteHeadroom } from './boss.ts'
import { ratioText } from '../fusion/fusion.ts'

// 这一关的交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const OpScout = lazy(() => import('./scenes/OpScout.vue'))
const TrapCheck = lazy(() => import('./scenes/TrapCheck.vue'))
const StartScore = lazy(() => import('./scenes/StartScore.vue'))
const OpPick = lazy(() => import('./scenes/OpPick.vue'))
const BossAgent = lazy(() => import('./scenes/BossAgent.vue'))
const ReportVerify = lazy(() => import('./scenes/ReportVerify.vue'))

const S = STAGE_ID
// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: LOOP, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const FIRST = stageById('forge-first-real-kernel')
const TIMING = stageById('forge-trusted-timing')
const ROOF = stageById('forge-roofline')
const ROUTE = stageById('forge-route-advanced')
const FUSION = stageById('forge-fusion')
const REDUCTION = stageById('forge-reduction-practice')
const SOFTMAX = stageById('forge-softmax')
const NORM = stageById('forge-norm')
const TOOLS = stageById('forge-agent-tools')
// 试炼场 3-10 上线了（draft / ready）才链接过去，还是占位页时只写名字。
const METHOD = stageById('trial-experiment-method')
const METHOD_OPEN = isPublished(METHOD)
const METHOD_HREF = withBase(stageHref(METHOD))
const BOSS_PY = githubUrl('notebooks/common/src/hello_gpu/boss.py')
const AGENTLAB = githubUrl('notebooks/common/src/hello_gpu/agentlab.py')

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const BW = formatParam(HW.params.memoryBandwidth)
// 参考记录（实验档案馆里这一关的两条记录）测的那张卡。
const REF = HARDWARE_DEVICES['rx-9070-xt']

// 整页共用的对手：三段探索、起手代码、Agent 回放都跟着它；默认同 Notebook 里 OP 的默认值。
const op = ref(OP_DEFAULT)
const HEADROOM = ratioText(byteHeadroom('bias_gelu'))

const GOAL = '挑一个 torch 算子，用你这条路线写一版比它快的；再让 Agent 在同一个任务上复现，交一份谁都能重跑的报告。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

const pScout = [
  { label: 'bias_gelu：$x + b$ 的结果先写回显存，GELU 再读回来', correct: true, why: `\`F.gelu(x + b)\` 是两个 kernel，中间结果进出显存一次，搬的字节是最少要搬的 ${HEADROOM} 倍。一个 kernel 算完，按字节最多快这么多。` },
  { label: 'softmax：一行要读好几遍，torch 肯定慢', why: 'torch.softmax 在 GPU 上是一个 kernel，计数器只看到它读一遍 $x$、写一遍结果。kernel 里面读几遍，光数字节看不出来，要看耗时。' },
  { label: 'rms_norm：照公式要分 6 步，中间结果最多', why: `分 6 步是 ${NORM.code} 关照公式写的写法。F.rms_norm 在 GPU 上是一个 kernel（PyTorch 2.9 起），只多写每行一个数。` },
  { label: '我不确定', why: '不确定也没关系，探索一里会数给你看，三个对手各搬了多少。' },
]

const checkpoint = [
  {
    q: '又来一个对手：SwiGLU 的后半 `F.silu(x) * y`，$x$、$y$ 一样大。照 hg.traffic 的算法，把它融合成一个 kernel，按字节算最多比 torch 快几倍？',
    options: [
      { label: '2 倍：分两步，就是两个 kernel', why: '两个 kernel 不等于多搬一倍。中间结果 `s = F.silu(x)` 写一遍、读一遍，多搬 2 份；最少要搬的是读 $x$、读 $y$、写结果，3 份。' },
      { label: '约 1.67 倍：一共搬 5 份 $x$ 那么大，最少只要 3 份', correct: true, why: 'silu 读 $x$、写 $s$；乘法读 $s$、读 $y$、写结果，一共 5 份。融合以后剩读 $x$、读 $y$、写结果 3 份，$5 / 3 \\approx 1.67$。前提是两边都贴着屋顶：torch 离屋顶越远，能赢得越多。' },
      { label: '1 倍：逐元素操作没什么可省的', why: '逐元素也有中间结果：$s$ 和 $x$ 一样大，要写回显存再读回来。融合把它留在寄存器里，省下 2 份。' },
    ],
  },
  {
    q: 'task.compare 显示你的版本「相对 torch」是 1.03。交了报告：你的版本和 torch 配对，改进的中位数 +2.6%；同一次复测里，torch 自己和自己比的噪声带 ±3.4%。★2 拿得到吗？',
    options: [
      { label: '拿得到：相对 torch 大于 1，就是比 torch 快', why: '相对 torch 是两次单独计时的中位数之比。★2 看报告里的配对改进够不够大：+2.6% 没快出 ±3.4%。' },
      { label: '拿不到：改进的中位数没到噪声带，$\\mathrm{gain} / \\mathrm{noise} \\approx 0.76$', correct: true, why: '这张卡上 torch 自己和自己比都能差 3.4%，2.6% 分不清是改动带来的还是碰上的。要么再改快一截，要么查查卡上是不是有别的程序在跑。' },
      { label: '拿得到：多交几次报告，总有一次超过噪声带', why: '挑最好的那次交，就是在噪声里碰运气。别人拿去复核，重跑一遍，结论多半翻回来。' },
    ],
  },
  {
    q: '同学在他的 W7900D 上复核你的报告：指纹对得上，两版都 ✓ 7/7；你的版本在报告里比 torch 快 12%，在他那里快 7%，都超出了噪声带。复核通过吗？',
    options: [
      { label: '不通过：12% 和 7% 对不上', why: '倍数每次复测、每张卡都不一样，复核不比倍数。两次的结论都是「比 torch 快」。' },
      { label: '通过：源码没被改，校验结果和「比 torch 快」的结论都重现了', correct: true, why: '复核比三样：指纹、校验结果、快慢的结论。7% 只说明在他的卡上快得少一些，结论没变。' },
      { label: '没法复核：换了一张卡，就不是同一个实验', why: '报告里写着任务、源码和配置，换一张卡照样能重跑；卡不一样时 boss.verify 会提醒倍数会变，结论照比。' },
    ],
  },
]
</script>

# Boss 铸造城毕业考

<div class="fb-hello">
  <Mascot class="fb-hello__art" :size="64" />
  <p class="fb-hello__line">毕业考：打败 torch，再交一份谁都能重跑的报告。</p>
</div>

铸造城的委托到这里收尾：在真卡上铸一个比 torch 更快的算子，再让 Agent 照着做一遍。这一关不教新本事，选对手、写对、写快、量准、交给 Agent，前面十三关都用得上。

三个对手都在 16384 × 4096 的 FP32 上算：{{ FUSION.code }} 关的 bias + GELU，{{ SOFTMAX.code }} 关的 softmax，{{ NORM.code }} 关的 RMSNorm。题目和评分标准两条路线共用；HIP 路线写 HIP kernel，Triton 路线写 Triton kernel，Agent 改的也是你这条路线的源码。

要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都看你交的那份报告：报告在新进程里把两版重新校验一遍，再和 torch 轮流复测。★1 看两版的校验，★2、★3 看两版各自比 torch 快出多少，和同一次复测里的噪声带比。

</Mission>

## 热身：先挑一个对手

三个对手是三行 torch。$x$ 是 16384 × 4096 的 FP32，$b$、$w$ 每列一个数：

```python
F.gelu(x + b)                    # bias_gelu
torch.softmax(x, dim=-1)         # softmax
F.rms_norm(x, (4096,), w, 1e-5)  # rms_norm
```

<Predict :stage="S" id="fb-p-scout" question="只看读写显存的字节，哪个对手最好打？" :options="pScout">

探索一里会数给你看，三个对手各搬了多少。

</Predict>

## 探索一：侦察三个对手

对手好不好打，看两个数：torch 搬的字节是最少要搬的几倍，它离屋顶多远。前一个用计数器数，后一个拿它的耗时和拷贝比。

Notebook 用 {{ FUSION.code }} 关的[读写字节计数器](/handbook/#traffic-counter) `hg.traffic` 数四行：拷贝一遍 $x$ 是屋顶（{{ ROOF.code }} 关），另外三行是三个对手。

```python
scout = hg.traffic({
    "copy": lambda: x.clone(),  # 屋顶：读一遍、写一遍
    "bias_gelu": lambda: F.gelu(x + b),
    "softmax": lambda: torch.softmax(x, dim=-1),
    "rms_norm": lambda: F.rms_norm(x, (4096,), w, 1e-5),
})
```

<OpScout v-model="op" />

按字节算，只有 bias_gelu 有可省的：torch 多搬了一倍。softmax、rms_norm 在 GPU 上各是一个 kernel，只搬最少的字节，要赢只能比它们更贴近屋顶。参考记录（RX 9070 XT）里，拷贝一遍 $x$ 要 0.9197 ms；`F.gelu(x + b)` 要 1.765 ms，耗时是拷贝的 1.9 倍；torch.softmax 0.899 ms、F.rms_norm 0.9327 ms，和拷贝差不多（softmax 比拷贝还快 3%：拷贝不是上限）。

选好一个，写进 `OP`。`task = boss.task(OP, ROUTE)` 打印任务卡：参考答案就是要打败的 torch 写法，七种形状，计时用的数据，你这条路线的约定，三颗星。这一页的算子选项是连着的：在哪一段换了算子，后面几段、起手代码和 Agent 回放都跟着换。

## 探索二：评分标准查得出什么

评分标准对两条路线一样，对你和 Agent 也一样：七种形状，每种换两组随机数各比一次，输出前后留护栏（{{ FIRST.code }} 关的 `guard=True`）。

每个算子都有一个常见的错，`task.trap` 用 PyTorch 把它写了出来，交给同一套校验：

```python
task.check(task.trap)  # 七种形状，每种一行 ✓ 或 ✗
```

<TrapCheck v-model="op" />

bias_gelu、softmax 的错，哪种形状都查得出来。rms_norm 把列数写死成 4096，只有列数不是 4096 的形状才查得出来：只在计时那一种形状上核对，它就漏过去了，这正是 {{ LOOP.code }} 关说的只测了一个形状的「正确」。

## 探索三：先评一版对但不够快的

同一套评测分两步：先过七种形状，再在 {{ TIMING_SHAPE }} 上和 torch、拷贝一起计时。没过校验的不计时，同 {{ TOOLS.code }} 关的[守门](/handbook/#gating)。

先评一版对、但还不够快的：bias_gelu 是 GELU 按 double 算的那一版（{{ LOOP.code }} 关闭环的起点），softmax 是 {{ SOFTMAX.code }} 关读三遍的 three_pass，rms_norm 是 {{ NORM.code }} 关读两遍的 rms_two。它也是挑战里 Agent 的起点。

```python
start = task.version(task.start, name="start")  # HIP 版这一步要编译，要等一会儿
task.check(start)
result = task.compare(start)  # 和 torch、拷贝一起计时
```

<StartScore v-model="op" />

softmax、rms_norm 的起点多读了 $x$：后几遍从显存读，按字节就比 torch 慢；落在缓存里，差距小得多。bias_gelu 的起点搬的字节最少，慢在 double 上。Notebook 表里「相对 torch」是 $\text{torch 的耗时} / \text{这一版的耗时}$，小于 1 就是比 torch 慢。

参考记录（RX 9070 XT）里是落在缓存里的那一头：读三遍的 softmax 起点 0.9871 ms，「相对 torch」0.91；读两遍的 rms_norm 起点 0.9295 ms，「相对 torch」1.00，和 torch 一样快。bias_gelu 的起点按 double 算，9.987 ms，「相对 torch」只有 0.18。Triton 路线的起点是另一份源码，耗时在场景的说明里。

## 原理：一份报告凭什么算数

「打败 torch」要经得起别人重跑：报告带上重跑要的全部东西，复核只比结论。这一关用到的铸造城本事，都落在报告的某一项上：

| 这一步 | 用到的本事 | 在哪一关学的 |
| --- | --- | --- |
| 选对手 | 数 torch 搬的字节是最少要搬的几倍，拿耗时和拷贝比 | {{ FUSION.code }}、{{ ROOF.code }} |
| 写对 | 先减最大值，方差先减均值，空位填对；七种形状加护栏 | {{ SOFTMAX.code }}、{{ NORM.code }}、{{ FIRST.code }} |
| 写快 | 一组管一行，组内合并，整行留在寄存器里，每组多大 | {{ SOFTMAX.code }}、{{ REDUCTION.code }}、{{ NORM.code }}、{{ ROUTE.code }} |
| 量准 | GPU 事件、预热、中位数；配对比较、噪声带 | {{ TIMING.code }}、{{ LOOP.code }} |
| 交给 Agent | 工具只收源码、守门；闭环收候选、按规则停 | {{ TOOLS.code }}、{{ LOOP.code }} |

**报告**：`task.report` 把你的版本和 Agent 的版本放进一个新进程，各编译一次、各过一遍七种形状；你的版本过了，才和 torch 轮流复测。结果存成一个 JSON：

<ConceptCard term="reproducible-report" code="report = task.report(mine, agent=loop)">

这一关的报告里有：两版的源码和指纹、启动配置、任务（七种形状、计时的数据、种子）、这张卡和软件版本、每一轮的耗时，Agent 的版本还附着闭环的台账。

</ConceptCard>

报告的结论只有一句：配对改进的中位数不小于噪声带，才算比 torch 快。gain 是每一轮 $\frac{\text{torch} - \text{你的版本}}{\text{torch}}$ 的中位数，noise 是同一次复测里 torch 自己和自己比的噪声带。这是 {{ LOOP.code }} 关的[配对比较](/handbook/#paired-comparison)和[噪声带](/handbook/#noise-band)，只是当前版本换成了 torch。

**复核**：拿到报告的人先确认源码没被改过，再重跑一遍。确认靠指纹：

<ConceptCard term="fingerprint" code="sha256(source.encode())">

报告里每一版都写着源码和它的 SHA-256（`hashlib.sha256(source.encode()).hexdigest()`）。`boss.verify` 先按报告里的源码重算，和写着的比；对不上，报告就不能当证据，不再重跑。

</ConceptCard>

指纹对上了，再在这张卡上、新进程里把同一个任务重跑一遍，比两版的校验结果和「比 torch」的结论。下面是参考记录（RX 9070 XT）里的两份报告，换几种情况复核：

<ReportVerify />

指纹管报告里的源码是不是交上来的那一份；重跑管这份源码换一个进程、换一张卡，结论还成不成立。倍数每次都差一点，只比结论。差别落在噪声带里时，连正负都靠不住：参考记录里 Triton 路线的 softmax，你的版本报告里快 0.24%，重跑一遍慢 0.25%，两次的结论都是「在噪声带里」。没超出噪声带的「加速」不能当证据。

<DeepDive title="出处：报告和复核怎么做">

- 报告在 hello_gpu 的 <a :href="BOSS_PY">boss.py</a>：`task.report` 把两版源码交给工具箱的工作进程（<a :href="AGENTLAB">agentlab.py</a> 的 report），新进程里各编译一次、各过一遍七种形状，遇到第一个没过的形状就停。
- 你的版本过了，才在 {{ TIMING_SHAPE }} 上轮流测 {{ PAIRS }} 轮：每轮 torch 跑两次（量噪声）、每一版各跑一次，谁先谁后每轮换一次。每次调用之前先读一遍 512 MiB 的缓冲区换掉缓存（{{ TIMING.code }} 关的冷缓存），再单独计时：不换的话，上一个调用留在缓存里的数据会让下一个调用快一截，谁总排在谁后面，谁就占了便宜。计时以后再算一遍、再对一遍，最后量拷贝一遍 $x$。
- noise 取 torch 两次配对改进的 p10、p90 里离 0 远的那个（同 {{ LOOP.code }} 关），最小按 0.01% 算：每次调用的耗时只记 5 位有效数字，再小的差别分不出来。
- `boss.verify(path)` 用报告里的任务重跑；环境出错、超时、进程崩了，写「复核没做成」，不下结论。卡不一样时提醒倍数会变，结论照比。SHA-256 用 Python 标准库的 [hashlib](https://docs.python.org/3/library/hashlib.html)。

</DeepDive>

<DeepDive title="数从哪来，简化了什么">

- 探索一、三的「最快」只按搬的字节和峰值带宽算，没算启动和计算；$b$、$w$ 每组都读，按一遍算。起点后几遍读 $x$ 从缓存读还是从显存读，是手动开关，不是模拟。三行真卡上的耗时照参考记录。
- 探索二不对的个数照参考记录（RX 9070 XT）。没有 GPU 的机器上算出来的差几个，过没过一样：tanh 近似差到 $4.7 \times 10^{-4}$，远超误差；nan 和除错了数也和舍入无关。
- 挑战里回放的是示意轨迹：思考是教程作者写的，只录了校验。收不收、闭环停在哪，是参考记录里在真卡上配对测出来的，你的卡上可能不一样。
- 复核演示是参考记录里的两份报告（HIP 路线练习 2 的 rms_norm、Triton 路线的 softmax）：源码、指纹、配对改进、噪声带都照档案；改源码的两种情况，参考记录末尾附的两个单元就是这样改的。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做，三件事：写你的版本，让 Agent 复现，交一份可复核的报告。三颗星都看最后那份报告。

<StarGoals :stage="S" :stars="STARS" :heads="['两版都算对', '打败 torch', 'Agent 也打败 torch']" unordered note="" />

### 写你的版本

Notebook 里三个起手单元都有，签名和调用方式照任务卡上的约定，只改你选的那一个。怎么写由你定：读几遍 $x$、每个线程拿几个数、每组多大。TODO 保持原样时 kernel 算的不是这个算子，校验全 ✗。

<RouteBlock route="hip">

**起手代码**：每个 `%%hip` 单元按算子用 {{ FUSION.code }}、{{ SOFTMAX.code }}、{{ NORM.code }} 关的写法：bias_gelu 是 `--preset bias_f32`，softmax 是 `rows_f32`（kernel 前面有 `block_max`、`block_sum`），rms_norm 是 `norm_f32`。入口都叫算子名。

<OpPick v-model="op">
<template #bias_gelu>

```cpp
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标；第 i 个元素在第 i % cols 列
    if (i < n) out[i] = x[i] + bias[i % cols];  // TODO：写 GELU(x + bias)，整行按 float 算（2-7）
}
```

</template>
<template #softmax>

```cpp
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；组里合用 block_max、block_sum（2-9）
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c];  // TODO：写这一行的 softmax，先减这一行的最大值
}
```

</template>
<template #rms_norm>

```cpp
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b（空指针），不能读
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c] * w[c];  // TODO：再乘 1 / √(mean(x²) + ε)，ε 写成 1e-5f（2-10）
}
```

</template>
</OpPick>

**配置**：`config = {"block": 256}`，校验、比较、报告都带着它。softmax、rms_norm 的 block 要是 wave 大小的整数倍；Agent 的工具约定每组 256 个线程，它改不了 block。

</RouteBlock>
<RouteBlock route="triton">

**起手代码**：每个算子一个单元，kernel 和启动函数写在一起，启动函数叫算子名：报告按这个单元的源码在新进程里重新编译。softmax、rms_norm 一个 program 管一行，`BLOCK` 取不小于列数的 2 的幂。

<OpPick v-model="op">
<template #bias_gelu>

```python
@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    v = tl.load(x_ptr + offsets, mask=mask) + tl.load(b_ptr + offsets % cols, mask=mask)
    tl.store(out_ptr + offsets, v, mask=mask)  # TODO：存 GELU(v)，不是 v（2-7）

def bias_gelu(x, b, out=None, BLOCK=1024, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    bias_gelu_kernel[(triton.cdiv(x.numel(), BLOCK),)](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK, num_warps=num_warps)
    return out
```

</template>
<template #softmax>

```python
@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    tl.store(out_ptr + tl.program_id(0) * cols + c, x, mask=c < cols)  # TODO：存这一行的 softmax（2-9：先减最大值，空位别填 0）

def softmax(x, out=None, num_warps=4):  # 一个 program 管一行
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    softmax_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

</template>
<template #rms_norm>

```python
@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    y = x * tl.load(w_ptr + c, mask=c < cols)  # TODO：再乘 1 / √(mean(x²) + ε)，ε 取 1e-5（2-10）
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)

def rms_norm(x, w, out=None, num_warps=4):  # 一个 program 管一行
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_norm_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

</template>
</OpPick>

**配置**：`config = {"num_warps": 4}`，校验、比较、报告都带着它。Agent 也能在启动函数里改 `num_warps`。

</RouteBlock>

包成一版，先校验，再和 torch 比。两条路线的这几个单元一样：

```python
mine = task.version({"bias_gelu": bias_gelu, "softmax": softmax, "rms_norm": rms_norm}[OP], **config)
task.check(mine)  # 七种形状全 ✓ 才算对
result = task.compare(mine)  # 没过校验时不计时 mine
```

「相对 torch」不小于 1 才可能打败 torch。不够快就回头看 {{ ROUTE.code }}、{{ SOFTMAX.code }}、{{ NORM.code }} 关：读几遍 $x$、每个线程拿几个数、每组多大。参考记录（RX 9070 XT）里的参考解：softmax、rms_norm 只读一遍，HIP 每组 512 个线程、Triton 的 `num_warps` 取 16，「相对 torch」1.01、1.04；bias_gelu 按 float 算，1.95（HIP）、1.99（Triton）。

### 让 Agent 复现

Agent 拿到同一个任务：同样的约定、七种形状、计时的数据。它从探索三那一版开始，在 {{ LOOP.code }} 关的闭环里交候选：先过七种形状，再和当前版本配对计时，配对改进的中位数超出噪声带才收。

```python
loop = task.loop()  # 2-13 的闭环，同一个任务；起点是 task.start
loop.run(task.recorded())  # 录好的候选：思考、改了什么、源码
loop.table()  # 台账：哪个没过校验，哪个落在噪声带里，哪个收下了
```

<RouteBlock route="hip">

**录好的候选**：Agent 改的是 HIP kernel，每组 256 个线程。下面回放的是示意轨迹，不调用大模型：

<BossAgent v-model="op" route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**录好的候选**：Agent 改的是 Triton 的 kernel 和启动函数，`num_warps` 也能改。下面回放的是示意轨迹，不调用大模型：

<BossAgent v-model="op" route="triton" />

</RouteBlock>

每个算子的第一个候选都是一处「省事」，只在一部分数据上对：softmax 不减最大值、rms_norm 把除以列数换成乘 1/4096，1×1 上就查出来；bias_gelu 把取模换成位与，停在 3×1000。过了校验的候选收不收、闭环停在哪，要在你的卡上配对测出来，轨迹里没有录。闭环最后的当前版本，就是 Agent 交的版本。

参考记录（RX 9070 XT）里，闭环在真卡上这样走：bias_gelu 两条路线一样，候选 2 的配对改进落在噪声带里，候选 3 按 float 算，快了九成多，收下以后 $\text{拷贝} / \text{当前版本}$ 过了 0.8，停在屋顶。softmax、rms_norm 的起点本来就贴近屋顶，闭环交完候选 2 就停：只有 softmax 的 HIP 路线收下了在线算法（+7.3%），别的候选 2 都落在噪声带里。录好的后几个候选没交上去，所以这两个算子 Agent 交的是起点或者在线算法。

### 交一份可复核的报告

报告在一个新进程里复测你的版本和 Agent 的版本，存成 JSON。交成绩之前，先自己复核一遍：

```python
report = task.report(mine, agent=loop)  # 新进程里：两版各过七种形状，你的版本过了才和 torch 轮流测 30 轮
checks, metrics = report.checks, report.metrics()
boss.verify(report.path)  # 指纹、校验结果、比 torch 的结论都重现了，才算复核通过
```

checks 是两版各七种形状，全对拿 ★1。metrics 里 gain、agent_gain 是两版的配对改进（不比 torch 快时没有），noise 是噪声带：$\mathrm{gain} / \mathrm{noise} \ge 1$ 拿 ★2，$\mathrm{agent\_gain} / \mathrm{noise} \ge 1$ 拿 ★3。你的版本没过校验，报告不计时，一颗星都没有：Agent 的版本再快也不行。

参考记录（RX 9070 XT）里，softmax 最难赢：HIP 路线 ★★☆，你的版本快 1.0%，噪声带 ±0.27%；Triton 路线只有 ★☆☆，快 0.24%，没超出 ±0.40% 的噪声带。Agent 交的版本比 torch 慢 4.5%、5.3%。练习 2 换成 rms_norm，HIP 路线 ★★★（你的版本快 5.3%；Agent 的版本是起点，快 2.0%，噪声带 ±0.10%），Triton 路线 ★★☆（你的版本快 3.8%，Agent 的版本慢 1.4%）；换成 bias_gelu，两条路线都是 ★★★。想拿三颗星，bias_gelu 最稳。

<LabCard />

导入通关码以后，LabCard 列出报告里的数：torch_ms、agent_ms、copy_ms 是 torch、Agent 的版本、拷贝一遍 $x$ 的耗时中位数；gain、agent_gain、noise 是比例，0.05 就是 5%。

## 你现在能……

- 侦察一个 torch 算子：数它搬的字节是最少要搬的几倍，拿耗时和拷贝比，看离屋顶多远，挑出值得打的对手
- 写一版七种形状都对、又比 torch 快出噪声带的 kernel，再让 Agent 在同一个任务上复现
- 交一份谁都能重跑的报告，用指纹和重跑复核它，只拿结论当证据

## 检查点

答完这三道题，毕业考就完成了：你会拿到 500 XP 和「铸造城毕业」徽章。看完观摩回放、还没用真卡拿到星时，按观摩完成：100 XP，没有徽章；以后用真卡交成绩、拿到 ★1，徽章照发。

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

铸造城到这里就毕业了。{{ NEXT.code }}「{{ NEXT.title }}」走进试炼场：拆开 RDNA4 的 WGP、CU 和 SIMD，看指令怎样发射。

- 回到基础：[铸造城地图](/forge/)，报告哪一项没过，就回到那一关：选对手看 {{ FUSION.code }}、{{ ROOF.code }} 关，写对看 {{ SOFTMAX.code }}、{{ NORM.code }} 关，写快看 {{ ROUTE.code }}、{{ REDUCTION.code }} 关，量准看 {{ TIMING.code }}、{{ LOOP.code }} 关，Agent 看 {{ TOOLS.code }}、{{ LOOP.code }} 关。
- 深入一层：[旧版第 17 章 17.6 写一份读者能核对的报告](/part3-agent/chapter17/#_17-6-写一份读者能核对的报告)：Part 3 的报告写哪几项，每条结论怎样连回证据。<template v-if="METHOD_OPEN">试炼场的 <a :href="METHOD_HREF">{{ METHOD.code }}「{{ METHOD.title }}」</a>：怎样证明一次优化真的有效。</template><template v-else>试炼场的 {{ METHOD.code }}「{{ METHOD.title }}」还在建设中。</template>

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-boss/hip-rx-9070-xt-2026-12-23">探索一的字节按算法数，同 hg.traffic，参考记录里数出来的算子也一样；「最快」按峰值带宽算，导入了带峰值的 GPU 卡片就按你的卡，档案馆里有 {{ ROOF.code }} 关的记录就按记录，都没有时按 {{ HW.name }} 的标称带宽（{{ BW }}，出自 AMD 产品页），标「示意」。三个对手、三个起点的耗时，探索二的校验结果，挑战里参考解的「相对 torch」、闭环在真卡上怎么走、三份报告的配对改进和噪声带，复核演示的报告和重跑，都来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，三个起手单元填的是参考解，OP 用默认的 softmax，末尾接了练习 2（rms_norm、bias_gelu 各考一遍）和练习 3。这张卡记的是 HIP 路线，Triton 路线见下一张。挑战回放的候选来自示意轨迹：思考是教程作者写的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-boss/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，配置换成 <code>num_warps = 16</code>；复核演示里「另一份」报告就是这一次挑战交的 softmax。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-13 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.fb-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.fb-hello__art {
  flex: none;
}

.fb-hello__line {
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
.hg-shell.is-plain .fb-hello__art {
  display: none;
}

.hg-shell.is-plain .fb-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

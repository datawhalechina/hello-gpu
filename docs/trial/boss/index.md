---
layout: stage
stage: trial-boss
newTerms: [hotspot, amdahls-law, forward-ab]
evidence: mixed
description: 试炼场的毕业考：一个照 Llama 2 参考实现缩小的模型，前向里哪一处值得自己写 kernel？用 profile 和屋顶线找出热点，用硬件计数器作证，写一版贴着屋顶的 RMSNorm，交给 3-11 的团队接着推，换进模型用前向 A/B 证明模型真的变快了，最后交一份谁都能复核的报告。
---

<script setup>
import { withBase } from 'vitepress'
import { data as archive } from '@course/labArchive.data.ts'
import { archiveHref } from '@course/labArchive.ts'
import { dungeonHref, stageById } from '@course/outline.ts'
import { evaluateStars, githubUrl } from '@course/lab.ts'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { lazy } from '@kit/lazy.ts'
import { msText, percentText, sig } from '../../forge/roofline/roofline.ts'
import { ratioText, trafficBytes } from '../../forge/fusion/fusion.ts'
import {
  COMPILE_COMPARE, COUNTERS_ENTRY, COUNTERS_LISTED, INTEGRATION_ENTRY, MODEL, NORM_CALLS, PAIRS, ROOF_ENTRY, SITE_INFO, STAGE_ID, TEAM, TEAM_PLANS,
  X_SHAPE, anchorsFrom, bytesSpeedup, forwardGain, implTraffic, integrationShares, parameterCount, pct, profileFrom, rowOf,
} from './boss.ts'
import { data as REC } from './reference.data.ts'

// 三段探索的交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const HotspotProfile = lazy(() => import('./scenes/HotspotProfile.vue'))
const CounterWitness = lazy(() => import('./scenes/CounterWitness.vue'))
const ForwardAB = lazy(() => import('./scenes/ForwardAB.vue'))

const S = STAGE_ID
const GOAL = '在一个模型的前向里找出热点，写一版贴着屋顶的 kernel，和 Agent 团队一起推；换进模型以后，用前向 A/B 证明模型真的变快了。'
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = stageById(S).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。这是最后一关，没有下一关。
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const BEHIND = stageById('forge-behind-pytorch')
const FUSION = stageById('forge-fusion')
const NORM = stageById('forge-norm')
const INTEG = stageById('forge-torch-integration')
const LOOP = stageById('forge-reliable-loop')
const FORGE_BOSS = stageById('forge-boss')
const COUNTERS = stageById('trial-counters-trace')
const OCC = stageById('trial-occupancy')
const MEM = stageById('trial-memory-advanced')
const WAVE = stageById('trial-wave-cooperation')
const TILING = stageById('trial-gemm-tiling')
const MATRIX = stageById('trial-gemm-matrix-cores')
const ATTN = stageById('trial-attention')
const METHOD = stageById('trial-experiment-method')
const MULTI = stageById('trial-multi-agent')
const GEAK = stageById('trial-geak')
const DUNGEON_HREF = withBase(dungeonHref('trial'))

// 一手资料：Llama 2 的参考实现、PyTorch profiler 和 ROCprofiler-SDK 的文档、Amdahl 1967 年的论文。
const LLAMA = 'https://github.com/meta-llama/llama/blob/main/llama/model.py'
const PROFILER_DOC = 'https://docs.pytorch.org/docs/stable/profiler.html'
const PERF_DOC = 'https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html#gpu-performance-level'
const AMDAHL = 'https://doi.org/10.1145/1465482.1465560'
const TRIALBOSS_PY = githubUrl('notebooks/common/src/hello_gpu/trialboss.py')

// 实测：这一关的参考记录（RX 9070 XT，两条路线各一条）给探索一的 profile、探索二的计数器读数、探索三对照的前向 A/B 和挑战的报告；
// 2-4 的峰值、2-11 的三次前向、3-3 的计数器列表是别的关卡的参考记录，拿来对照。
const anchors = anchorsFrom(archive.entries)
const ROOF_HREF = withBase(archiveHref(ROOF_ENTRY))
const INTEG_HREF = withBase(archiveHref(INTEGRATION_ENTRY))
const COUNTERS_HREF = withBase(archiveHref(COUNTERS_ENTRY))
const STAGE_HREF = { hip: withBase(archiveHref(REC.entries.hip)), triton: withBase(archiveHref(REC.entries.triton)) }
const PROFILE_HREF = STAGE_HREF[REC.profileRoute]
const REF = HARDWARE_DEVICES['rx-9070-xt']
const INFINITY = formatParam(REF.params.infinityCache)

const PARAMS = `${Math.round(parameterCount() / 1e4)} 万`
const profile = profileFrom(REC.profile.sites, REC.profile.peak)
const NORM_ROW = rowOf(profile, 'rms_norm')
const MM_ROW = rowOf(profile, 'matmul')
const ATTN_ROW = rowOf(profile, 'attention')
const GATE_ROW = rowOf(profile, 'silu_mul')
const RESIDUAL_ROW = rowOf(profile, 'residual')
// 矩阵乘、注意力「最多省」都是 RMSNorm 的几倍以上（取整，往下）。
const LIBRARY_TIMES = Math.floor(Math.min(MM_ROW.savedMs, ATTN_ROW.savedMs) / NORM_ROW.savedMs)
const ATTN_NAMES = REC.profile.sites.find((s) => s.site === 'attention').names.join('、')
const MODEL_COUNTERS = REC.counters.model
const TORCH_COUNTERS = REC.counters.torch
const steps = implTraffic('model')
const STEPS_TOTAL = trafficBytes(steps.total)
const STEPS_RATIO = ratioText(steps.total / steps.least)
const X_BYTES = trafficBytes(4 * X_SHAPE.rows * X_SHAPE.cols)
const real = integrationShares(anchors)
const CALL_GBPS = sig(steps.total / real.callMs / 1e6)
const ONE_K = bytesSpeedup('one').toFixed(2)
const ONE_GAIN = forwardGain(NORM_ROW.share, bytesSpeedup('one'))
const START_K = bytesSpeedup('start')
const START_GAIN = forwardGain(NORM_ROW.share, START_K)
const share = (value) => pct(value, { sign: false })

// 挑战：两条路线的报告（凭证里交成绩的数，星按大纲的 lab.stars 算，同 LabCard）和团队每个方向的验证。联合版本是团队收下的
// 那个方向（两条路线各收下一个，单测核对）；一个都没收下就是你的版本。
const ROUTE_NAMES = { hip: 'HIP', triton: 'Triton' }
const report = (route) => {
  const { metrics, checks, startAB, team } = REC.routes[route]
  const earned = evaluateStars(LAB.stars, { checks, metrics })
  const taken = TEAM_PLANS[route].directions.filter((d) => team[d.key]?.accepted)
  return {
    name: ROUTE_NAMES[route], href: STAGE_HREF[route], startAB, team, checks,
    jointText: 'mine_ms' in metrics ? `团队换上的「${taken.map((d) => d.title).join('」「')}」` : '你的版本（团队没换上）',
    copyRatio: (metrics.copy_ms / metrics.median_ms).toFixed(2), gain: metrics.forward_gain, noise: metrics.forward_noise,
    stars: earned.map((got) => (got ? '★' : '☆')).join(''),
  }
}
const RPT = { hip: report('hip'), triton: report('triton') }
/** 团队一个方向的验证：收没收下、配对改进的中位数、噪声带（照 Notebook 打印的写法）。 */
const verdict = (pair) => `${pair.accepted ? '收下' : '没收下'}（${pair.gain}，噪声带 ${pair.noise}）`

const pHotspot = [
  { label: '矩阵乘：占前向的大头', why: `它确实占得最多（参考记录里 ${share(MM_ROW.share)}），可它是库的 kernel，FP32 下只到屋顶的 ${percentText(MM_ROW.ofRoof)}：RDNA4 的矩阵指令不支持 FP32（${MATRIX.code} 关）。在它身上省时间要换精度，不是自己写一个 kernel。` },
  { label: '注意力：3-9 刚写过', why: `注意力也是库的：SDPA 按输入挑后端。参考记录里它占前向的 ${share(ATTN_ROW.share)}，FP32 下只到屋顶的 ${percentText(ATTN_ROW.ofRoof)}；${ATTN.code} 关的星级门槛是追上它的一半，不是超过它。` },
  { label: 'RMSNorm：照公式写的 6 个算子', correct: true, why: `照公式写的几处里，它多搬的字节最多：6 个算子每次调用把和 \`x\` 一样大的数据读写 7 遍，最少只要 2 遍；一次前向调用 ${NORM_CALLS} 次。做成一个贴着屋顶的 kernel，省得最多，你也写得出来。` },
  { label: '残差相加：每层两次', why: '加法读两个、写一个，本来就是最少的字节。要省，只能和前后的算子合进一个 kernel。' },
  { label: '我不确定', why: '下面的 profile 把一次前向的账摆出来。' },
]

const pGain = [
  { label: `快 ${ONE_K} 倍：kernel 快多少，前向就快多少`, why: `前向里只有 RMSNorm 那 ${share(NORM_ROW.share)} 跟着快，其余 ${share(1 - NORM_ROW.share)} 一点没变。` },
  { label: `快 ${share(ONE_GAIN)} 左右`, correct: true, why: `$${share(NORM_ROW.share)} \\times (1 - 1 / ${ONE_K}) = ${share(ONE_GAIN)}$：RMSNorm 那部分省下 $1 - 1 / ${ONE_K}$，再乘上它占的比例。` },
  { label: `快 ${share(NORM_ROW.share)}：RMSNorm 那部分全省了`, why: '全省掉是把 RMSNorm 拿掉的上限。换上的 kernel 还要读一遍 `x`、写一遍结果，省不到全部。' },
  { label: '我不确定', why: '下面的模拟把 $k$ 和 $s$ 分开调。' },
]

const checkpoint = [
  {
    q: '另一个模型换成 BF16，矩阵乘走矩阵指令。profile 里矩阵乘占前向 55%，照公式写的 LayerNorm（9 个算子，读写是最少的 6 倍）占 12%，每一步都贴着带宽。把 LayerNorm 做成一个贴着屋顶的 kernel，前向最多快多少？',
    options: [
      { label: '6 倍：kernel 快了 6 倍', why: 'kernel 快 6 倍，前向里只有那 12% 跟着快，其余 88% 一点没变。' },
      { label: '约 1.11 倍：省下 12% 的六分之五，也就是 10%', correct: true, why: '$s = 12\\%$、$k = 6$：前向的改进是 $12\\% \\times (1 - \\frac{1}{6}) = 10\\%$，$\\frac{1}{1 - 0.10} \\approx 1.11$ 倍。这还是两边都贴着屋顶时的上限。' },
      { label: '约 1.14 倍：LayerNorm 那部分全省了', why: '$\\frac{1}{1 - 0.12} \\approx 1.14$ 倍是把 LayerNorm 整个拿掉。做成一个 kernel 还要读一遍 `x`、写一遍结果，省不到全部。' },
    ],
  },
  {
    q: '在云平台上跑 task.evidence()：SQ_WAVES_sum 有读数，FETCH_SIZE 全是 0，WRITE_SIZE 没读出来。还能给「模型里的 RMSNorm 慢在中间结果进出显存」作证吗？',
    options: [
      { label: '不能：读字节的计数器都没读出来', why: 'kernel 数和 wave 数照样读得出：每次调用 6 个 kernel，每个都发出一批 wave，把整块数据过一遍。字节按算法数，再拿计时核对。' },
      { label: '能：kernel 数、wave 数作证，字节按算法数，计时核对', correct: true, why: 'auto 下关掉的只是一部分模块的计数器时钟（3-3）。剩下的读数、按算法数的 3.50 倍和计时指向同一处。报告里写明 FETCH_SIZE 没测到，不写成读了 0 字节。' },
      { label: '能：FETCH_SIZE 是 0，说明数据都在缓存里，慢在算', why: '0 是没测到，不是没读：kernel 确实读了显存。把 0 当读数，结论就反了。' },
    ],
  },
  {
    q: '换到一个大得多的模型上：你的 RMSNorm 比模型的写法快 3 倍，可 profile 里 RMSNorm 只占前向的 0.6%。前向 A/B：配对改进的中位数 +0.4%，噪声带 ±0.6%。报告怎么写？',
    options: [
      { label: '★3 拿到了：kernel 快了 3 倍', why: '★3 看的是前向，不是 kernel。+0.4% 没快出 ±0.6% 的噪声带。' },
      { label: '多测几次，挑一次超出噪声带的交', why: '挑最好的那次交，就是在噪声里碰运气。别人拿去重跑一遍，结论多半翻回来。' },
      { label: '照实写：在这个模型上测不出前向的收益，记成负结果，写清模型、形状和噪声带', correct: true, why: '$0.6\\% \\times (1 - \\frac{1}{3}) = 0.4\\%$，本来就小于噪声带。这是一条有边界的负结果（3-10）：换一个 RMSNorm 占得多的输入，或者先把噪声带降下来，再测。' },
    ],
  },
]
</script>

# Boss 试炼场毕业考

<div class="tb-hello">
  <Mascot class="tb-hello__art" :size="64" />
  <p class="tb-hello__line">毕业考：让一个真模型变快，再证明给别人看。</p>
</div>

试炼场的委托到这里收尾：找出模型里最耗时的算子，和 Agent 一起把它推近硬件上限。这一关不教新本事，前面十二关的工具都要用上。

模型照 Llama 2 的参考实现（<a :href="LLAMA">model.py</a>）缩小：{{ MODEL.layers }} 层，每个 token {{ MODEL.dim }} 维，{{ MODEL.heads }} 个注意力头，SwiGLU 的中间层 {{ MODEL.hidden }} 维，参数 {{ PARAMS }}个。一批 {{ MODEL.batch }} 条序列 × {{ MODEL.seq }} 个 token，FP32。题目和评分标准两条路线共用；HIP 路线写 HIP kernel，Triton 路线写 Triton kernel，团队改的也是你这条路线的源码。

要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了；读计数器还要 rocprofv3（{{ COUNTERS.code }} 关）。没有 GPU 也能读完，挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都看你交的那份报告：它在新进程里把你的版本和联合版本重新校验、计时，再换进模型做前向 A/B。联合版本是团队最后留下的版本；团队一次也没换上，就是你的版本。★1 看校验，★2 看联合版本离屋顶多远，★3 看前向快出噪声带没有。

</Mission>

## 热身：只改一处，改哪一处

一次前向，每层先 RMSNorm、注意力、加回残差，再 RMSNorm、SwiGLU 的 MLP、加回残差；最后再 RMSNorm 一次：

```python
def rms_norm(x, w):  # 照 model.py 一步一个 PyTorch 算子
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w

h = x + attention(attention_norm(x))  # 注意力：wq、wk、wv、wo 四个矩阵乘，中间是 SDPA
out = h + feed_forward(ffn_norm(h))  # SwiGLU：w2(F.silu(w1(h)) * w3(h))，三个矩阵乘
```

RMSNorm 和 SwiGLU 的门控照公式写，一步一个 PyTorch 算子；矩阵乘交给 rocBLAS / hipBLASLt，注意力交给 SDPA。注意力省掉了 RoPE，它也是几个照公式写的算子，不改变找热点的办法。

<Predict :stage="S" id="tb-p-hotspot" question="前向里只能挑一处自己写 kernel，挑哪一处？" :options="pHotspot">

下面先把一次前向的账摆出来。

</Predict>

## 探索一：前向的时间花在哪

热点不是占时间最多的那一处，而是只把它做到屋顶、前向省得最多的那一处，还得是你写得出来的。Notebook 用 {{ BEHIND.code }} 关的 [profiler](/handbook/#profiler) 记 5 遍前向，按模块归账，再和这张卡的[屋顶线](/handbook/#roofline)比（{{ ROOF.code }} 关）：

```python
net, h = boss.model()  # 4 层，每个 token 1024 维；一批 16 条序列 × 1024 个 token
prof = boss.profile(net, h)  # 每个模块套一个 record_function 标注，kernel 归到离它最近的标注
```

下面是这个模型在参考机器上的 profile（<a :href="PROFILE_HREF">这一关的参考记录</a>，RX 9070 XT，FP32）：一次前向 GPU 上 {{ msText(profile.totalMs) }}，屋顶按算法数的字节和次数、同一次运行测的峰值算：

<HotspotProfile />

**最多能省，不等于你能省**。矩阵乘、注意力「最多省」各有 {{ msText(MM_ROW.savedMs) }}、{{ msText(ATTN_ROW.savedMs) }}，都是 RMSNorm 的 {{ LIBRARY_TIMES }} 倍以上，可那是按 FP32 的 FMA 峰值算的屋顶：库的 kernel 只到 {{ percentText(MM_ROW.ofRoof) }}、{{ percentText(ATTN_ROW.ofRoof) }}，你自己写的 GEMM、attention 更到不了（{{ TILING.code }}、{{ MATRIX.code }}、{{ ATTN.code }} 关）。所以 `boss.profile` 只在照公式写的几处里挑，挑出来的是{{ SITE_INFO[profile.pick].short }}。

**照公式写的几处里，RMSNorm 离屋顶最远**。它的 6 个算子只到屋顶的 {{ percentText(NORM_ROW.ofRoof) }}：中间结果 $x^2$、均值、$x \cdot r$ 写回显存再读回来（{{ FUSION.code }} 关的[中间结果](/handbook/#intermediate)）；SwiGLU 门控到了 {{ percentText(GATE_ROW.ofRoof) }}，残差相加 {{ percentText(RESIDUAL_ROW.ofRoof) }}（超过 100% 是有一部分从缓存里读）。可 RMSNorm 只占前向的 {{ share(NORM_ROW.share) }}，做到屋顶，前向最多快 {{ NORM_ROW.bound.toFixed(3) }} 倍。这么小的收益测不测得出来，探索三和 ★3 回答。

## 探索二：计数器作证

profile 说时间花在 RMSNorm 上，计数器回答它慢在哪。`task.evidence()` 让 rocprofv3 运行模型里的写法和 torch 的融合版，数每次调用启动几个 kernel、发出几个 wave、读写多少字节（{{ COUNTERS.code }} 关的[硬件计数器](/handbook/#hardware-counter)）：

```python
task = boss.task(ROUTE, net, h)  # 任务卡：在模型里的形状上写一个 RMSNorm，对手是照公式写的 6 个算子
ev = task.evidence()  # 每个实现另起一个进程，热身 1 次、再调用 3 次
```

<CounterWitness />

**auto 下，证据是 kernel 数和 wave 数**。这一关的参考记录是在[功耗模式](/handbook/#performance-level) auto 下读的：模型里的写法每次调用 {{ MODEL_COUNTERS.kernels }} 个 kernel、SQ_WAVES_sum {{ MODEL_COUNTERS.waves }}，torch 的融合版 {{ TORCH_COUNTERS.kernels }} 个 kernel、{{ TORCH_COUNTERS.waves }}；FETCH_SIZE 读出 0，WRITE_SIZE 没读出来（<a :href="COUNTERS_HREF">{{ COUNTERS.code }} 关的参考记录</a>里，rocprofv3 在 gfx1201 上列出的 {{ COUNTERS_LISTED }} 个计数器就没有它）。字节只能按算法数：模型里的写法每次调用读写 {{ STEPS_TOTAL }}，是最少的 {{ STEPS_RATIO }} 倍。

**按算法数的字节，不一定都到了显存**。<a :href="INTEG_HREF">{{ INTEG.code }} 关的参考记录</a>里，同一个形状上照公式写的 Norm 平均每次调用 {{ msText(real.callMs) }}。按算法的字节算，带宽是 {{ CALL_GBPS }} GB/s，比 {{ ROOF.code }} 关测的峰值 {{ sig(anchors.peak.gbps) }} GB/s 还高：有一部分读写没到显存，落在了缓存里（一份激活 {{ X_BYTES }}，RX 9070 XT 的 Infinity Cache 是 {{ INFINITY }}）。FETCH_SIZE 数的是 L2 往外发的读请求（{{ COUNTERS.code }} 关），按算法数的是要搬的字节，两个数说的不是一回事，不拿一个代替另一个。

## 探索三：先换一版进模型

先换一版算得对、但不一定够快的：起点读两遍 `x`（{{ NORM.code }} 关的 rms_two，也是{{ FORGE_BOSS.title }}里 Agent 的起点）。它先过七种形状，再换进模型：{{ NORM_CALLS }} 个 RMSNorm 都换成它，权重沿用原来的。

```python
start = task.version(task.start, name="start")  # HIP 版这一步要编译，要等一会儿
task.check(start)
ab = task.ab(start)  # 先核对前向的输出，再和原模型轮流测 30 轮
```

`task.ab` 先核对：三种输入，换好的模型和按 FP64 算的原模型比，`rtol`、`atol` 都是 1e-4（{{ INTEG.code }} 关）。对上了才计时：每一轮原模型跑两次、换好的跑一次，谁先谁后每轮换一次。

<Predict :stage="S" id="tb-p-gain" :question="`RMSNorm 占前向 ${share(NORM_ROW.share)}（探索一的 profile）。换上一版按字节比模型的写法快 ${ONE_K} 倍的 kernel，前向快多少？`" :options="pGain">

下面的模拟把 $k$ 和 $s$ 分开调。

</Predict>

<ForwardAB />

**kernel 快几倍，前向只快几个百分点**。$s$ 是这一处占前向的比例，它快了 $k$ 倍：

$$\text{前向的改进} = s \left(1 - \frac{1}{k}\right)$$

kernel 再快，前向的改进也超不过 $s$。这条式子就是下面原理一节的阿姆达尔定律。

**快没快，交给前向 A/B 判**。改进只有几个百分点时，一次前向的抖动就能把它淹掉。原模型自己和自己比，量出[噪声带](/handbook/#noise-band)；换上的和原模型[配对比较](/handbook/#paired-comparison)，改进的中位数不小于噪声带才算快（{{ LOOP.code }} 关）。

<a :href="INTEG_HREF">{{ INTEG.code }} 关的参考记录</a>（RX 9070 XT，同样 {{ MODEL.batch }} × {{ MODEL.seq }} 个 token 的 FP32 小模型，没有注意力）里，Norm 全拿掉，前向快 {{ share(real.share) }}；换上只读一遍的版本，快 {{ share(real.gain) }}。反推回去，Norm 那部分快了 {{ sig(real.speedup) }} 倍，和按字节算的 {{ ONE_K }} 倍差不多。那三次是 `hg.compare` 各测各的，不是配对比的。

这一关的参考记录里配对测了：动手部分里换上起点（读两遍 `x`），HIP 路线前向快 {{ share(RPT.hip.startAB.gain) }}（噪声带 ±{{ share(RPT.hip.startAB.noise) }}），Triton 路线快 {{ share(RPT.triton.startAB.gain) }}（±{{ share(RPT.triton.startAB.noise) }}），都判「比原模型快」。按阿姆达尔定律，$s = {{ share(NORM_ROW.share) }}$、$k$ 取按字节算的 {{ START_K.toFixed(2) }} 到 {{ ONE_K }} 倍，前向该快 {{ share(START_GAIN) }} 到 {{ share(ONE_GAIN) }}，实测落在这中间。机器安静时噪声带只有零点几个百分点，几个百分点的改进测得出来；模拟里抖 3% 的机器就测不出来。

## 原理：热点、阿姆达尔定律和前向 A/B

一个模型快没快，要拿模型的前向来证明，kernel 的倍数只是中间一步。这一关用到的本事，都落在报告的某一项上：

| 这一步 | 用到的本事 | 在哪一关学的 |
| --- | --- | --- |
| 找热点 | profiler 按模块归账，屋顶线算每一处最快多快 | {{ BEHIND.code }}、{{ ROOF.code }} |
| 作证 | 计数器数 kernel、wave 和字节；功耗模式 | {{ COUNTERS.code }} |
| 写快 | 整行留在寄存器里、一次读 4 个数、组里合 | {{ OCC.code }}、{{ MEM.code }}、{{ WAVE.code }} |
| 一起推 | 编排器按配对改进换上，台账记下每个方向 | {{ MULTI.code }}、{{ GEAK.code }} |
| 换进模型 | 换掉模块，和按 FP64 算的原模型核对 | {{ INTEG.code }} |
| 证明收益 | 前向 A/B：配对改进和噪声带；写清适用边界 | {{ LOOP.code }}、{{ METHOD.code }} |
| 交报告 | 源码和指纹，新进程里重跑，只比结论 | {{ FORGE_BOSS.title }} |

探索一挑热点的规矩，就是 Notebook 里 `prof.pick` 的算法：

<ConceptCard term="hotspot" code="prof.pick">

`boss.profile` 只在照公式写的几处里挑，挑「最多省」最大的那一处：这一处的耗时减去它的屋顶。库的几处不在里面，在它们身上省时间要换精度、换算法。

</ConceptCard>

探索三的那条式子，也是 profile 表里「前向最多快」那一列的来历：

<ConceptCard term="amdahls-law" formula="\dfrac{1}{1 - s + s/k}">

两个数都要量：$s$ 读 profile 表的「占前向」，$k$ 读 kernel 对比表里的倍数。探索一的「前向最多快」，就是把 $k$ 取到屋顶时的值。名字来自 Gene Amdahl 1967 年的论文（<a :href="AMDAHL">AFIPS 1967</a>）。

</ConceptCard>

★3 的裁决，同 {{ LOOP.code }} 关裁决一个候选，只是比的东西换成了整个模型的前向：

<ConceptCard term="forward-ab" code="ab = task.ab(joint)">

计时之前先核对前向的输出，对不上的不计时。每一轮原模型跑两次、换好的跑一次，谁先谁后每轮换一次，每次调用之前换掉缓存（{{ LOOP.code }} 关的协议）。报告里的 forward_gain、forward_noise 就是配对改进的中位数和噪声带。

</ConceptCard>

<DeepDive title="出处：模型、profile 和计数器">

- 模型照 Llama 2 的参考实现 <a :href="LLAMA">model.py</a>：`RMSNorm._norm` 是 `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)`，TransformerBlock 里传的 $\varepsilon$ 是 `ModelArgs.norm_eps = 1e-5`；`FeedForward.forward` 是 `w2(F.silu(w1(x)) * w3(x))`，中间层是 4 · dim 的三分之二，再向上取 256 的整数倍；`TransformerBlock` 两处残差。本关省掉了 RoPE 和词表那一层，注意力换成 {{ ATTN.code }} 关的 `F.scaled_dot_product_attention`。实现在 hello_gpu 的 <a :href="TRIALBOSS_PY">trialboss.py</a>。
- profile：每个模块套一个 <a :href="PROFILER_DOC">torch.profiler.record_function</a> 标注（名字是 `hg.site:<位置>`），profiler 记下的每个 kernel 从启动它的算子往上找最近的标注；记 5 遍，取 GPU 时间排在中间的那一遍。
- 屋顶：$\max\left(\frac{\text{最少要搬的字节}}{\text{峰值带宽}},\ \frac{\text{要算的次数}}{\text{峰值算力}}\right)$；峰值是 `hg.peak()`（{{ ROOF.code }} 关），参考记录里是同一次运行开跑前测的。矩阵乘、注意力按 FP32 的 FMA 峰值算。
- 计数器：`rocprofv3 --pmc`，每个实现另起一个进程，按 kernel 名的重复认出最后 3 次调用各启动了哪几个 kernel；三个计数器一遍读不出来，就拆开一个一个读。功耗模式的说明在 <a :href="PERF_DOC">ROCprofiler-SDK 文档</a>。

</DeepDive>

<DeepDive title="估的、模拟的数，简化了什么">

- 探索一是参考机器上的一次 profile（RX 9070 XT，FP32）：库的几处跟着卡和库的版本变，换一张卡要自己重测。屋顶按显存带宽算，没算缓存：残差相加读的有一部分落在缓存里，达到了屋顶的 100% 以上。
- 参考机器上，前向里的 FP32 矩阵乘有的进程里慢三四倍，整个进程都这样，换个新进程才可能变，原因没查明：另外开的 20 个新进程里有 9 个是慢的。两条路线的参考记录走的都是快的那种（HIP 那条是第 2 次跑到的）。你的前向要是到了五六百毫秒，先重启内核再量：慢的进程里矩阵乘占得更多，RMSNorm 能换来的比例就小了。
- 探索二的字节按算法数，同 `hg.traffic`；读数是这一关的参考记录在 auto 下读的。profile_standard 下 FETCH_SIZE 的读数 [待实测]：切换功耗模式要管理员权限，参考机器上没有。
- 探索三的 {{ PAIRS }} 轮是模拟的：每次前向乘上 $1 + \text{抖动} \times z$，没有进程之间的差别，也没有越测越慢，所以谁先谁后不影响结果；真卡上要轮换次序。$k$ 的两档按字节、两边都贴着屋顶算；真卡上第二遍读 `x` 可能落在缓存里（{{ FORGE_BOSS.title }}的探索三）。

</DeepDive>

<DeepDive title="这一关不讲的">

- 换精度：矩阵乘、注意力占了前向的 {{ share(MM_ROW.share + ATTN_ROW.share) }}，在它们身上省时间要换成 BF16、FP16，走矩阵指令（{{ MATRIX.code }} 关）。本关的模型和工具箱的 kernel 都是 FP32 的。
- 让编译器融合：<a :href="INTEG_HREF">{{ INTEG.code }} 关参考记录</a>的练习 3 里，`torch.compile` 编译原模型以后，一次前向 {{ COMPILE_COMPARE.compiled }} ms，比换上手写 Norm 的 {{ COMPILE_COMPARE.mine }} ms 还快一点（原模型 {{ COMPILE_COMPARE.torch }} ms）。trace 里 Norm 和前面的加法合成了一个 Triton kernel。手写不是唯一的路，前向 A/B 照样能裁决编译器的版本。
- 一次只来几个 token：数据小的时候，时间花在启动 kernel 上（{{ BEHIND.code }} 关），融合省下的是启动的次数。Notebook 的练习 3 看这件事。
- 注意力的后端：参考记录里，FP32 的因果注意力每层启动一个 attn_fwd，再加一个换布局的 kernel（{{ ATTN_NAMES }}）；同样形状的 FP32 输入，`hg.sdpa` 说不指定后端时挑 {{ REC.profile.sdpaDefault }}。它只到屋顶的 {{ percentText(ATTN_ROW.ofRoof) }}，要快得换精度（{{ ATTN.code }} 关用的是 FP16）。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做，四件事：写你的版本，交给团队接着推，换进模型做前向 A/B，交一份可复现的报告。三颗星都看最后那份报告。

<StarGoals :stage="S" :stars="STARS" :heads="['两版都算对', '逼近屋顶', '前向真的快了']" unordered note="" />

### 写你的版本

起手代码只把 `x` 乘上了 $w$。补上标了 TODO 的那一行，再往屋顶推：读几遍 `x`、每个线程拿几个数（{{ OCC.code }} 关）、一次读几个字节（{{ MEM.code }} 关）、组里怎么合（{{ WAVE.code }} 关），你定。TODO 原样时校验全 ✗。

<RouteBlock route="hip">

**起手代码**：`%%hip` 单元，`--preset norm_f32`，入口叫 `rms_norm`。kernel 前面有 {{ NORM.code }} 关的 `block_sum`。

```cpp
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行，每组 256 个线程；RMSNorm 没有 b（空指针），不能读
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c] * w[c];  // TODO：再乘 1 / √(mean(x²) + ε)，ε 写成 1e-5f；组里合用 block_sum（2-10）
}
```

**约定**：每组 256 个线程，一组管一行，这是工具箱的约定，改不了。团队、报告都按源码在新进程里重新编译。

</RouteBlock>
<RouteBlock route="triton">

**起手代码**：kernel 和启动函数写在一个单元里，启动函数叫 `rms_norm`。一个 program 管一行，`BLOCK` 取不小于列数的 2 的幂。

```python
@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    y = x * tl.load(w_ptr + c, mask=c < cols)  # TODO：再乘 1 / √(mean(x²) + ε)，ε 取 1e-5（2-10）
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)

def rms_norm(x, w, out=None, num_warps=4):  # 一个 program 管一行；配置写在默认参数里
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_norm_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

**约定**：配置写在启动函数的默认参数里，`num_warps` 默认 4。团队、报告只认这个单元的源码，在新进程里重新编译。

</RouteBlock>

包成一版，先校验，再比。两条路线的这几行一样：

```python
mine = task.version(rms_norm)  # 记下源码：团队、报告都在新进程里按它重新编译
task.check(mine)  # 七种形状全 ✓ 才算对
result = task.compare(mine)  # 在模型里的形状上，和模型的写法、torch 的融合版、拷贝一遍 x 比
```

看 mine 那一行的带宽，和 copy 那一行比：$\text{拷贝} / \text{它} \ge {{ STAR2 }}$，才算贴近屋顶。

### 和团队一起往屋顶推

{{ MULTI.code }} 关的团队从你的版本开始：技术负责人看测量定方向，工程师写源码，验证和编排由代码完成。每个方向先过七种形状，再和这一轮开始时的当前版本配对测 {{ TEAM.pairs }} 对，改进超出噪声带才换上。这里回放录好的角色输出，不调用大模型。

```python
team = task.team(mine)  # 起点是你的版本
team.run(task.recorded())  # 计划和源码照录；量起点、每次验证都在你的卡上重新做
joint = task.joint(team)  # 联合版本：团队最后留下的版本
ab = task.ab(joint)  # 换进模型，前向 A/B
```

<RouteBlock route="hip">

**录好的计划**：第 1 轮派两个和读写有关的方向，第 2 轮技术负责人说停。

<ul class="tb-plan">
  <li v-for="d in TEAM_PLANS.hip.directions" :key="d.key"><strong>{{ d.title }}</strong>（预期 {{ pct(d.expected) }}）：{{ d.prompt }}</li>
</ul>

</RouteBlock>
<RouteBlock route="triton">

**录好的计划**：第 1 轮派两个只改怎么分活的方向，第 2 轮技术负责人说停。

<ul class="tb-plan">
  <li v-for="d in TEAM_PLANS.triton.directions" :key="d.key"><strong>{{ d.title }}</strong>（预期 {{ pct(d.expected) }}）：{{ d.prompt }}</li>
</ul>

</RouteBlock>

录好的输出里，工程师交的是完整源码，不是在你的版本上改的。参考记录里，你的版本已经只读一遍 `x`（HIP 每个线程拿 16 个数留在寄存器里，Triton 整行一次读进来）。HIP 团队的「{{ TEAM_PLANS.hip.directions[0].title }}」和你的版本几乎是同一份写法，{{ verdict(RPT.hip.team[TEAM_PLANS.hip.directions[0].key]) }}；「{{ TEAM_PLANS.hip.directions[1].title }}」{{ verdict(RPT.hip.team[TEAM_PLANS.hip.directions[1].key]) }}。Triton 团队的「{{ TEAM_PLANS.triton.directions[0].title }}」{{ verdict(RPT.triton.team[TEAM_PLANS.triton.directions[0].key]) }}，「{{ TEAM_PLANS.triton.directions[1].title }}」{{ verdict(RPT.triton.team[TEAM_PLANS.triton.directions[1].key]) }}。贴近屋顶以后，换上的也只快零点几个百分点。换上了，联合版本就是团队的，★2、★3 量的也是它。

### 交一份可复现的报告

报告把你的版本和联合版本放进一个新进程：各编译一次、各过一遍七种形状，再换进按同一个种子造的模型核对前向。你的版本都过了，才在模型里的形状上和模型的写法、torch 的融合版轮流测 {{ PAIRS }} 轮，最后做前向 A/B。

```python
ev = task.evidence(joint)  # 换上以后再读一遍计数器：kernel 少了几个
report = task.report(mine, joint=team, evidence=ev, profile=prof)
checks, metrics = report.checks, report.metrics()
boss.verify(report.path)  # 指纹、校验和快不快的结论都重现了，才算复核通过
```

checks 是两版的校验，每版七种形状加一项换进模型，全对拿 ★1。metrics 里 $\frac{\text{拷贝的耗时}}{\text{联合版本的耗时}} \ge {{ STAR2 }}$ 拿 ★2；$\mathrm{forward\_gain} / \mathrm{forward\_noise} \ge 1$ 拿 ★3。前向没变快时没有 forward_gain；你的版本没过校验，报告不计时，一颗星都没有。计数器和 profile 只进报告，不进星级：auto 下读字节的计数器是 0。

参考机器上两条路线的报告（RX 9070 XT，参考解）：

- <a :href="RPT.hip.href">HIP 路线</a>：联合版本是{{ RPT.hip.jointText }}，$\text{拷贝} / \text{它}$ 是 {{ RPT.hip.copyRatio }}，前向的配对改进 {{ pct(RPT.hip.gain) }}（噪声带 ±{{ share(RPT.hip.noise) }}），{{ RPT.hip.stars }}。
- <a :href="RPT.triton.href">Triton 路线</a>：联合版本是{{ RPT.triton.jointText }}，$\text{拷贝} / \text{它}$ 是 {{ RPT.triton.copyRatio }}，前向的配对改进 {{ pct(RPT.triton.gain) }}（噪声带 ±{{ share(RPT.triton.noise) }}），{{ RPT.triton.stars }}。

两条路线都是三颗星。联合版本比拷贝一遍 `x` 还快一点，前向的提速是噪声带的十几倍：把 6 个算子合成一个 kernel，前向就快 2% 多。★3 的门槛不高，动手部分里读两遍 `x` 的起点换进模型，前向也快出了噪声带；它卡住的是没把模型的写法换掉、或者换进去算错的报告。

<LabCard />

导入通关码以后，LabCard 列出报告里的数：model_ms、torch_ms、copy_ms 是模型的写法、torch 的融合版、拷贝一遍 `x` 的耗时中位数；forward_ms、swapped_ms 是原模型和换上联合版本的前向；forward_gain、forward_noise 是比例，0.05 就是 5%。

## 你现在能……

- 读一个模型的 profile：按模块归账，拿屋顶线算每一处最多能省多少，挑出你写得出来的热点
- 用计数器、按算法数的字节和计时给热点作证，说清在哪种功耗模式下哪个读数能信
- 写一版贴着屋顶的 kernel，和 Agent 团队一起推，换进模型用前向 A/B 证明收益，交一份谁都能复核的报告

## 检查点

答完这三道题，毕业考就完成了：你会拿到 500 XP 和「试炼场毕业」徽章。看完观摩回放、还没用真卡拿到星时，按观摩完成：100 XP，没有徽章；以后用真卡交成绩、拿到 ★1，徽章照发。

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

试炼场到这里就毕业了，主线也走完了。试炼场的<a :href="DUNGEON_HREF">副本</a>还开着：卷积、量化矩阵乘、稀疏矩阵向量乘、排序，挑一道没做过的，用这一关的流程从头做一遍。

- 回到基础：[试炼场地图](/trial/)。报告哪一项没过，就回到那一关：找热点看 {{ BEHIND.code }}、{{ ROOF.code }} 关，作证看 {{ COUNTERS.code }} 关，写快看 {{ OCC.code }}、{{ MEM.code }}、{{ WAVE.code }} 关，团队看 {{ MULTI.code }} 关，换进模型看 {{ INTEG.code }} 关，前向 A/B 看 {{ LOOP.code }}、{{ METHOD.code }} 关。
- 深入一层：Llama 2 的参考实现 <a :href="LLAMA">model.py</a>；PyTorch 的 <a :href="PROFILER_DOC">torch.profiler 文档</a>；<a :href="PERF_DOC">ROCprofiler-SDK 文档</a>里的功耗模式一节；Amdahl 的 <a :href="AMDAHL">1967 年论文</a>。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-boss/hip-rx-9070-xt-2026-12-23">探索一的 profile、探索二的计数器读数、探索三对照的前向 A/B 和挑战里 HIP 路线的报告出自这条参考记录（参考解，ROUTE = "hip"）。探索三的 {{ PAIRS }} 轮是模拟的；字节、次数和屋顶按算法算，星级读大纲的 lab.stars。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-boss/triton-rx-9070-xt-2026-12-23">探索三对照的前向 A/B 和挑战里 Triton 路线的报告出自这条参考记录（参考解，ROUTE = "triton"）。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-torch-integration/hip-rx-9070-xt-2026-12-23">探索二、三对照用的三次前向（原模型、换上只读一遍的 Norm、Norm 全拿掉），和「这一关不讲的」里 torch.compile 那张表，出自这条参考记录（{{ INTEG.code }} 关，HIP 路线）。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-roofline/shared-rx-9070-xt-2026-12-23">探索二里拿来比的峰值带宽出自这条记录（{{ ROOF.code }} 关）。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="trial-counters-trace/shared-rx-9070-xt-2026-12-23">gfx1201 上列得出哪些计数器：rocprofv3 列出的 {{ COUNTERS_LISTED }} 个计数器里没有 WRITE_SIZE；功耗模式 auto 下 SQ_WAVES_sum 和启动配置对得上，FETCH_SIZE 读出 0（{{ COUNTERS.code }} 关）。</EvidenceCard>

<style scoped>
/* 小核开场：同 3-1 到 3-12 和铸造城各关的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.tb-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.tb-hello__art {
  flex: none;
}

.tb-hello__line {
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
.hg-shell.is-plain .tb-hello__art {
  display: none;
}

.hg-shell.is-plain .tb-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}

/* 团队录好的计划：每个方向一条，标题加粗。 */
.tb-plan li {
  overflow-wrap: anywhere;
}
</style>

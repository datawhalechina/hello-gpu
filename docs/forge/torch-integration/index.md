---
layout: stage
stage: forge-torch-integration
newTerms: [custom-op, op-schema, fake-tensor]
evidence: mixed
description: 直接调用自己写的 kernel，PyTorch 只看见一次 kernel 启动。把 2-10 的 RMSNorm 注册成自定义算子：有名字、有签名，profiler 和读写字节计数器都认得它；补上假 Tensor 那一块，torch.compile、torch.export 也走得通。最后换进一个小模型，校验数值，数据大、数据小各测一次前向。
---

<script setup>
import { neighborsOf, stageById, stageHref } from '@course/outline.ts'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import { withBase } from 'vitepress'
import { lazy } from '@kit/lazy.ts'
import { DATA, MODEL, NORMS, OP_SCHEMA, STAGE_ID, STEP_OPS, X_SHAPE, callInfo, caughtBelow, speedup } from './integration.ts'
import { trafficBytes } from '../fusion/fusion.ts'
import { SPEC_PEAK, sig } from '../roofline/roofline.ts'

// 这一关的交互单独打包、滚到附近才接管，不进首屏 JS（09 第 6 节）。
const OpLens = lazy(() => import('./scenes/OpLens.vue'))
const EpsCheck = lazy(() => import('./scenes/EpsCheck.vue'))
const FakeWalk = lazy(() => import('./scenes/FakeWalk.vue'))
const ForwardBill = lazy(() => import('./scenes/ForwardBill.vue'))

const S = STAGE_ID
// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时也从大纲取。
const { prev: PREV, next: NEXT } = neighborsOf(S)
const YOUR_GPU = stageById('forge-your-gpu')
const ROOF = stageById('forge-roofline')
const BEHIND = stageById('forge-behind-pytorch')
const FUSION = stageById('forge-fusion')
const BEHIND_HREF = withBase(stageHref(BEHIND))
const NORM_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/norm_f32.hip')

const GOAL = `把 ${PREV.code} 关的 RMSNorm kernel 注册成 PyTorch 的算子，换进一个小模型：结果和原模型一致，一次前向比原模型快。`
// 星级标准从大纲的 lab.stars 读（06 第 7 节）：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = stageById(S).lab.stars.map((star) => star.text)

// 硬件参数从 hardware.json 读（09 第 4 节），正文不手写。
const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
const BW = formatParam(HW.params.memoryBandwidth)
const FP32 = formatParam(HW.params.peakFp32)

const SHAPE = `${X_SHAPE.rows} × ${X_SHAPE.cols}`
const OP_BYTES = trafficBytes(callInfo('op').traffic.total)
const BIG = `${DATA.big.batch} 条序列 × ${DATA.big.seq} 个 token`
const EDGE = sig(caughtBelow(1e-6), 2)
// 挑战：按本书那张卡的标称峰值估的两个倍数（示意，同 ForwardBill 没导入卡片时）。
const BIG_MINE = sig(speedup('big', 'mine', SPEC_PEAK))
const BIG_NONE = sig(speedup('big', 'none', SPEC_PEAK))

const qOwner = 'direct 那一行，kernel 表的「算子」一列写什么？'
const pOwner = [
  { label: 'aten::rms_norm：算的是 RMSNorm，PyTorch 认得出来', why: 'PyTorch 不看 kernel 里算的是什么。aten::rms_norm 是 F.rms_norm 走的那个算子，rms_one 没经过它。' },
  { label: 'rms_one：函数叫什么就记什么', why: '「算子」一列记的是经过 PyTorch 算子分派的那些，例如 aten::mul。rms_one 是你自己的函数（HIP 版是扩展里的函数），不在 PyTorch 的算子里。' },
  { label: '—：PyTorch 只看见一次 kernel 启动，不知道它属于哪个算子', correct: true, why: 'profiler 在 CPU 上记 PyTorch 的算子和启动 kernel 的运行时调用，GPU 上的 kernel 也都记得下。可这次启动不在任何算子里面，kernel 就挂不到算子名下。' },
  { label: '什么都没有：profiler 记不下自己写的 kernel', why: 'GPU 上的 kernel 不管谁启动的都记得下，耗时照样有。缺的只是它属于哪个算子。' },
]

const checkpoint = [
  {
    q: '你给 rms_one 写了个原地版：先把 `x` 原地改成结果，再返回它的一份拷贝。注册时照抄了 `mutates_args=()`。opcheck 会怎样？',
    options: [
      { label: 'test_schema 没过：签名说不改写输入，可 `x` 被改写了', correct: true, why: 'opcheck 拿真 Tensor 跑一遍，跑完看输入变没变。报错原文是 `Argument x is not defined as mutable but was mutated`。真要写回，就写 `mutates_args=("x",)`，签名里的 `x` 变成 `Tensor(a0!) x`。' },
      { label: 'test_faketensor 没过：fake 不知道 `x` 会被改写', why: 'fake 只交代结果长什么样，返回的照样是新的 Tensor，这一项过得了。没过的是查签名的那一项。' },
      { label: '四项都过：结果对就行', why: 'opcheck 不查算得对不对，查的是注册的约定。mutates_args 写得不准，custom_op 的文档说后果没有定义：PyTorch 照签名安排计算，不知道 `x` 变了。' },
    ],
  },
  {
    q: '另一个算子：每行找最大的数和它在第几列，签名是 `hello::row_max(Tensor x) -> (Tensor, Tensor)`，`x` 是 $n \\times k$ 的 FP32。fake 该返回什么？',
    options: [
      { label: '两个 `torch.empty_like(x)`', why: '形状不对：每行只有一个最大值，结果是 $n$ 个数，不是 $n \\times k$。`x` 是 5 × 7 时，opcheck 报 `Shapes torch.Size([5]) and torch.Size([5, 7]) are not equal`。' },
      { label: '`x.new_empty(x.shape[:-1])`，再来一个同样形状、`dtype=torch.long` 的', correct: true, why: '最大值是 FP32，列号是整数（同 torch.max 返回的 int64），形状都是去掉最后一维。fake 只交代这些，用不着真去找最大值。' },
      { label: '两个 `x.new_empty(x.shape[:-1])`', why: '形状对了，类型错了：列号是 int64。opcheck 报 `Dtypes torch.int64 and torch.float32 are not equal`。' },
    ],
  },
  {
    q: '数据大的那张表里，none 的「相对 torch」是 1.25：Norm 占了原模型一次前向的五分之一。你的 Norm 比原来的快 3 倍，mine 的「相对 torch」大约是多少？',
    options: [
      { label: '3：Norm 快了 3 倍', why: '快了 3 倍的只是 Norm 那五分之一，矩阵乘那些一点没变。' },
      { label: '约 1.15', correct: true, why: '原来 1 份时间里 Norm 占 0.2，换上以后剩 $0.2 / 3 \\approx 0.067$，一共 0.867，$1 / 0.867 \\approx 1.15$。' },
      { label: '1.25：和 none 一样', why: '1.25 是 Norm 一点时间都不花的上限。你的 Norm 还要读一遍 `x`、写一遍 `y`，到不了。' },
    ],
  },
]
</script>

# 2-11 把算子接回 PyTorch

<div class="ti-hello">
  <Mascot class="ti-hello__art" :size="64" />
  <p class="ti-hello__line">kernel 算对了，还得让 PyTorch 认得它。</p>
</div>

{{ PREV.code }} 关的 `rms_one` 只读一遍 `x`，又对又快。可它只能直接调用：PyTorch 只看见一次 kernel 启动，不知道这是哪个算子。这一关把它注册成[自定义算子](/handbook/#custom-op)（custom operator），再换进一个小模型，校验数值，测一次前向。

两条路线做同一件事，差别只在注册。HIP 路线用 `%%hip` 把 kernel 编译成 C++/HIP 扩展，再用 `torch.library.custom_op` 注册；Triton 路线用 `torch.library.triton_op` 直接包装 Triton kernel。换进模型、校验、测前向，两条路线一样。

做这一关要一块 AMD GPU，环境在 {{ YOUR_GPU.code }} 关准备好了。没有 GPU 也能读完；挑战另有观摩模式。

<Mission :stage="S" :goal="GOAL" :stars="STARS">

三颗星都在实验室 Notebook 里拿：★1 看注册全不全、换进模型对不对，一共 8 项校验；★2、★3 和同一张卡上的原模型比一次前向的耗时，数据大、数据小各比一次。

</Mission>

## 热身：profiler 认得出它吗

Notebook 动手第一段，直接调用 {{ PREV.code }} 关的 kernel：`rms_one(x, w)`。再用 {{ BEHIND.code }} 关的 `hg.trace` 记两行：`torch` 是 PyTorch 自带的 `F.rms_norm`，`direct` 是直接调用。

<Predict :stage="S" id="ti-p-owner" :question="qOwner" :options="pOwner">

探索一把两种调用摆在一起看。

</Predict>

## 探索一：直接调用：PyTorch 看不见

直接调用时，kernel 照样算对，PyTorch 却只看见一次 kernel 启动。[profiler](/handbook/#profiler) 按算子记账，{{ FUSION.code }} 关的[读写字节计数器](/handbook/#traffic-counter)也按算子数字节，它们都接不上。

<RouteBlock route="hip">

**直接调用的 rms_one**：`%%hip` 把 {{ PREV.code }} 关的 `rms_one` 编译成一个 C++/HIP 扩展。`rms_one(x, w)` 先用 `torch.empty_like` 分配 out，再调用扩展里的 `launch`：它拿着 Tensor 的数据地址直接启动 kernel，中间不经过 PyTorch 的算子（节选自 <a :href="NORM_TEMPLATE">norm_f32.hip</a>，简化过）。

```cpp
torch::Tensor launch(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> b,
                     torch::Tensor out, int64_t block, int64_t grid_limit) {
    validate(x, w, b, out, block, grid_limit);  // 形状、类型、设备不对就报错，不启动
    const int cols = static_cast<int>(x.size(-1));
    const int rows = static_cast<int>(x.numel() / cols);
    const auto stream = c10::hip::getCurrentHIPStream(x.get_device()).stream();
    const float* bias = b.has_value() ? b->data_ptr<float>() : nullptr;  // RMSNorm 没有 b
    hipLaunchKernelGGL(rms_one, dim3(rows), dim3(block), 0, stream,  // 第 g 组管第 g 行
                       x.data_ptr<float>(), w.data_ptr<float>(), bias,
                       out.data_ptr<float>(), rows, cols);
    return out;
}
```

</RouteBlock>
<RouteBlock route="triton">

**直接调用的 rms_one**：`rms_one_kernel` 同 {{ PREV.code }} 关探索三，启动函数先用 `torch.empty_like` 分配 out，再按行数派 program。启动这一步由 Triton 做，不经过 PyTorch 的算子。

```python
def rms_one(x, w, out=None):  # 一个 program 管一行，派「行数」个；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_one_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols))
    return out
```

</RouteBlock>

两条路线调用起来一样。`x` 和模型里一层的激活一样大：{{ SHAPE }}，$\varepsilon = 10^{-5}$ 写死在 kernel 里。

```python
x = torch.randn(16384, 1024, device="cuda")  # 16384 个 token，每个 1024 维
w = torch.randn(1024, device="cuda")  # 每列一个 w
eps = 1e-5  # 同 kernel 里写死的 ε
print((rms_one(x, w) - F.rms_norm(x, (1024,), w, eps)).abs().max())  # 和 PyTorch 自带的比一比
seen = hg.trace({"torch": lambda: F.rms_norm(x, (1024,), w, eps), "direct": lambda: rms_one(x, w)})
```

<OpLens :modes="['torch', 'direct']" initial="direct" title="PyTorch 看见了什么：自带的和直接调用" />

两行在 GPU 上都是一个 kernel，算的都是 RMSNorm；差别在 PyTorch 的账上：直接调用的 kernel 不归任何算子。

PyTorch 的别的功能也按算子工作：torch.compile、torch.export 按算子搭计算图，autograd 按算子求梯度。绕过算子直接调用，这些功能未必接得上（[PyTorch 关于自定义算子的说明](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html)）。

## 探索二：注册成算子

注册给 kernel 一个算子的身份：名字、签名、实现。调用先经过 PyTorch 的算子分派，profiler 和计数器就认得它。

`torch.library.custom_op` 把一个 Python 函数注册成算子，名字写成「命名空间::算子名」。函数里面照旧调用 `rms_one`，两条路线这一步写法一样。

```python
@torch.library.custom_op("hello::rms_norm", mutates_args=())  # 命名空间::算子名；不改写任何输入
def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:  # 类型注解就是算子的签名
    return rms_one(x, w)  # 里面照旧调用 rms_one

seen = hg.trace({"op": lambda: torch.ops.hello.rms_norm(x, w)})
```

注册以后用 `torch.ops.hello.rms_norm` 调用。PyTorch 照类型注解推出[签名](/handbook/#op-schema)：`{{ OP_SCHEMA }}`；`mutates_args=()` 说它不改写任何输入，结果放在新的 Tensor 里。

<OpLens :modes="['direct', 'op']" initial="op" title="PyTorch 看见了什么：直接调用和注册以后" />

注册没改 kernel 一个字，改的是它在 PyTorch 里的身份：按算子工作的工具从此接得上它。计数器数出的 {{ OP_BYTES }} 正好是最少要搬的：读 `x`、`w`，写结果。

注册得全不全，用 `torch.library.opcheck` 体检。它查注册的约定，不查算得对不对，一共四项：

- test_schema：签名和实际行为对得上，例如声明了不改写输入，就真的没改写；
- test_autograd_registration：要梯度时，反向按规矩注册了；
- test_faketensor：假 Tensor 走得通；
- test_aot_dispatch_dynamic：torch.compile 那条路走得通，结果和直接运行一样。

`hg.check_op` 先做这四项，再和 FP64 算的参考答案比。

```python
def ref(x, w):  # 参考答案：F.rms_norm 按 FP64 算
    return F.rms_norm(x.double(), x.shape[-1:], w.double(), eps).float()

early = hg.check_op(torch.ops.hello.rms_norm.default, ref, [[(64, 1024), (1024,)]])  # 每项是 x、w 的形状
```

输出是 ✗，原因写着 There was no fake impl registered：还没有 fake。torch.compile、torch.export 运行之前，先拿[假 Tensor](/handbook/#fake-tensor) 把模型走一遍；走到这个算子，PyTorch 不知道结果长什么样。补上这一块是挑战的第一件事。

## 探索三：换进小模型

换的是模块，不是整个模型：新的 Norm 沿用原来的权重，计算交给注册好的算子，别的层不动。

Notebook 的模型只有 MLP 块：每块先过 RMSNorm，再过 MLP（{{ MODEL.dim }} → {{ MODEL.hidden }} → {{ MODEL.dim }}），最后加回残差；{{ MODEL.blocks }} 块之后再 Norm 一次。RMSNorm 照公式写，同 {{ PREV.code }} 关的 `rms_steps`，每次调用 {{ STEP_OPS }} 个算子。

```python
class RMSNorm(nn.Module):  # 照公式写的 RMSNorm：每次调用 6 个算子
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(1 + 0.1 * torch.randn(dim))  # 当成训练过的权重：不全是 1
    def forward(self, v):
        return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight  # ε 同 kernel

class MyRMSNorm(nn.Module):  # 换上去的 Norm：权重沿用原来那个的，计算交给注册好的算子
    def __init__(self, old):
        super().__init__()
        self.weight = old.weight
    def forward(self, v):
        return torch.ops.hello.rms_norm(v, self.weight)

mine = swap(model, MyRMSNorm)  # 复制一份模型，把每个 RMSNorm 换成 MyRMSNorm；原模型不动，留着比
```

一次前向 {{ NORMS }} 个 Norm：原来每个启动 {{ STEP_OPS }} 个 kernel，一共 {{ NORMS * STEP_OPS }} 个；换上以后每个 1 个，一共 {{ NORMS }} 个。

换算子时，常数也要和模型对上。kernel 把 $\varepsilon = 10^{-5}$ 写死了，原模型的 $\varepsilon$ 是多少，要看它构造 Norm 时传了什么。

例如 Llama 2 的参考实现：RMSNorm 这个类的 $\varepsilon$ 默认是 $10^{-6}$，可模型构造每个 Norm 时，传的是配置里的 `norm_eps`，默认 $10^{-5}$（[model.py](https://github.com/meta-llama/llama/blob/main/llama/model.py)）。

<EpsCheck />

$\varepsilon$ 差十倍，均方根比 {{ EDGE }} 小的行才查得出来。Notebook 这一段比两个模型的输出：最大差很小，只差在求平方和的先后。这说明 kernel 换对了，不说明常数一定对上了。

## 原理：注册了什么，假 Tensor 怎么走

注册一个算子，就是告诉 PyTorch 三件事：它叫什么，收什么、交什么，在真 Tensor 和假 Tensor 上各怎么算。分派按这些把调用交给对的实现，profiler、计数器、torch.compile 也靠它们认出这个算子。

<ConceptCard term="custom-op" code="torch.ops.hello.rms_norm(x, w)">

这一关的 hello::rms_norm：用 torch.library.custom_op 注册，调用时经过 PyTorch 的算子分派，再交给你的函数。

</ConceptCard>

**签名**：custom_op 照函数的类型注解推出签名，`mutates_args` 也写进去。签名说不改写，PyTorch 就当它不改写；custom_op 的文档说，写得不准，后果没有定义。opcheck 的 test_schema 拿真 Tensor 跑一遍，查实际行为和签名对不对得上。

<ConceptCard term="op-schema" code="hello::rms_norm(Tensor x, Tensor w) -> Tensor">

真要把结果写回 `x`，就写 `mutates_args=("x",)`：签名里的 `x` 变成 `Tensor(a0!) x`，PyTorch 知道调用以后 `x` 变了。

</ConceptCard>

**假 Tensor**：搭计算图时，每个算子都要交代拿到这样的输入、结果长什么样。PyTorch 自带的算子都写好了这一块；自己注册的，HIP 路线要写 fake，Triton 路线让 PyTorch 照函数本身走。

<ConceptCard term="fake-tensor" code="torch.empty_like(x)  # x 是假 Tensor，结果也是">

这一关的 fake：拿到假的 `x`、`w`，返回形状、类型、设备、步长都和真结果一样的空 Tensor，不读数，也不运行 kernel。

</ConceptCard>

<RouteBlock route="hip">

**假 Tensor 走到你的算子**：PyTorch 看不进 `%%hip` 编出来的扩展，只能照你注册的 fake 往下走。换几种 fake 的写法，看它走到哪一步：

<FakeWalk route="hip" />

</RouteBlock>
<RouteBlock route="triton">

**假 Tensor 走到你的算子**：`triton_op` 让 PyTorch 拿函数本身走假 Tensor；启动 kernel 那一行套了 `wrap_triton`，才不会真去启动。换几种注册的写法，看它走到哪一步：

<FakeWalk route="triton" />

</RouteBlock>

fake 说错了，不一定当场报错：少一维的那一种，错的形状一路往下传，到加回残差才露出来。opcheck 拿假结果和真结果逐项比，在 Norm 这一步就查得出来。

<DeepDive title="出处：torch.library 的几个接口">

- `torch.library.custom_op`、`register_fake`、`opcheck` 是 PyTorch 2.4 加的，`triton_op`、`wrap_triton` 是 2.6 加的（各版本的 [torch.library 文档](https://docs.pytorch.org/docs/stable/library.html)）。
- 文档写明：custom_op 注册的算子对 torch.compile、torch.export 是黑盒，它们从不看进去；triton_op 让它们看得见里面的 Triton kernel，还能接着优化。
- 文档也说，只想让 torch.compile 用上 Triton kernel，不注册更简单；要它像 PyTorch 自带的算子一样被 profiler、TorchDispatchMode（hg.traffic 就是一个）、torch.export 认出来，再注册。
- opcheck 的四项同它的 `test_utils` 默认值。这一关的算子只有前向，校验的输入也不要梯度，test_autograd_registration 过得了；反向（`register_autograd`）本关不讲。
- 原理一节每种写法 opcheck 报什么、走模型停在哪一步，都在 CPU 上用 PyTorch 2.15.0 跑过，`%%hip` 的扩展换成同样结果的 PyTorch 写法。Triton 不套 wrap_triton 时的报错是真卡上的原文：参考记录（RX 9070 XT、PyTorch 2.13.0、Triton 3.8.0）里，五种形状都停在 test_faketensor，报 `Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor)`，后面一句建议把 kernel 包进不透明的自定义算子。

</DeepDive>

## 挑战：在你的卡上交成绩

挑战在实验室 Notebook 里做：先把算子注册完整、换进模型，再测一次前向快了没有。

<StarGoals :stage="S" :stars="STARS" :heads="['注册完整、算对', '数据大时更快', '数据小时也更快']" unordered note="">
<template #star1>

- **做什么**：补上假 Tensor 那一块。
- **先查算子**：`hg.check_op` 用五种形状校验：一行一列的、列数不是 2 的幂的、和模型一样宽的，最后一个是三维的。
- **再查模型**：换好的模型用三种输入校验，参考答案是原模型按 FP64 算，误差放宽到 $10^{-4}$。一共 8 项，全 ✓ 才算过。

</template>
<template #star2>

- **怎么比**：`hg.compare` 测一次前向，数据大（{{ BIG }}）、数据小各一张表。「相对 torch」是<RichText text="$\text{原模型的耗时} / \text{你的耗时}$。" />
- **看哪里**：数据大那张表，「相对 torch」不小于 1 就拿到。

</template>
<template #star3>

- **看哪里**：数据小那张表，「相对 torch」不小于 1 就拿到。

</template>
</StarGoals>

TODO 保持原样时通过 3/8：五种形状都卡在 test_faketensor，模型的三种输入都对。不用 torch.compile 时，算子照常能用。

<RouteBlock route="hip">

**让假 Tensor 走得通**：`register_fake` 注册一个函数：拿到假的 `x`、`w`，返回一个形状、类型、设备、步长都和真结果一样的空 Tensor。它不能读数，也不运行 kernel。

```python
@rms_norm.register_fake
def _(x, w):  # 拿到的是假 Tensor：只有形状、类型、设备，没有数据
    return ...  # TODO：返回一个形状、类型、设备都和真结果一样的空 Tensor
```

</RouteBlock>
<RouteBlock route="triton">

**让假 Tensor 走得通**：把 `rms_one` 的内容搬进注册的函数，注册换成 `torch.library.triton_op`，启动 kernel 的那一行套上 `torch.library.wrap_triton`。PyTorch 拿同一个函数走假 Tensor，走到 kernel 不运行它。

```python
@torch.library.triton_op("hello::rms_norm", mutates_args=())  # 同一个名字重新注册，换成 triton_op
def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:  # 内容同 rms_one
    out = torch.empty_like(x)
    cols = x.shape[-1]
    rms_one_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols))  # TODO：套上 torch.library.wrap_triton
    return out
```

</RouteBlock>

校验的单元两条路线一样。模型里的矩阵乘会把舍入误差放大一点，所以误差放宽到 $10^{-4}$。

```python
sizes = [(1, 1), (3, 1000), (64, 1024), (300, 777), (2, 77, 1024)]
op_checks = hg.check_op(torch.ops.hello.rms_norm.default, ref, [[s, s[-1:]] for s in sizes])  # 每项是 x、w 的形状
model64 = copy.deepcopy(model).double()  # 参考答案：原模型按 FP64 算
model_checks = hg.check(mine, lambda v: model64(v.double()).float(),
                        [(1, 1, 1024), (2, 77, 1024), (8, 512, 1024)], rtol=1e-4, atol=1e-4)
checks = op_checks + model_checks  # 一共 8 项，全 ✓ 才有 ★1
```

再测一次前向。数据大时 GPU 一直有活干，比的是读写显存；数据小时 kernel 一下就算完，比的是 CPU 交活：原来每个 Norm 交 {{ STEP_OPS }} 个算子，你的只交 1 个，可每次调用要多走一段 Python（分派到注册的函数，再调用 rms_one）。

```python
none = swap(model, lambda old: nn.Identity())  # Norm 全拿掉：结果不对，只为计时
big = hg.compare({"torch": lambda: model(h), "mine": lambda: mine(h), "none": lambda: none(h)})
hs = torch.randn(1, 16, 1024, device="cuda")  # 数据小：1 条序列、16 个 token
small = hg.compare({"torch": lambda: model(hs), "mine": lambda: mine(hs)})
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

量之前，先按峰值和示意的开销估一估这两张表：

<ForwardBill />

按 {{ HW.name }} 的标称峰值估，数据大时 mine 的速度是 torch 的 {{ BIG_MINE }} 倍，none 是 {{ BIG_NONE }} 倍（示意）。none 是换掉 Norm 的上限：kernel 再快，前向也快不过它。

参考记录（RX 9070 XT）里，数据大时原模型一次前向 41.3 ms（HIP 那次）、37.19 ms（Triton 那次），mine 的速度是它的 1.06 倍、1.07 倍，none 是 1.09 倍、1.09 倍：Norm 换快了，矩阵乘一点没变，mine 比 none 只慢 2%–3%。

数据小时比的是 CPU 交活，两边都在 1 ms 上下：mine 的速度是原模型的 1.12 倍（HIP）、1.09 倍（Triton）。注册的算子每次调用多走一段 Python，省下的 25 次启动比它多一点。这次比较对 CPU 忙不忙很敏感：同一台机器上有别人的程序抢 CPU、抢卡的时候，这张表可能反过来。

<LabCard />

导入通关码以后，LabCard 列出两张表的数：`median_ms`、`torch_ms`、`none_ms` 来自数据大的那张，`small_` 开头的来自数据小的那张。

## 你现在能……

- 说出直接调用自己的 kernel 时，PyTorch 的哪些功能看不见它，为什么
- 用 torch.library 把 kernel 注册成算子：签名写对，补上假 Tensor 那一块（HIP 用 register_fake，Triton 用 triton_op 加 wrap_triton），再用 opcheck 查注册全不全
- 把模型里的模块换成调用自己算子的版本：沿用权重、对上常数，校验数值，再分数据大、数据小测一次前向

## 检查点

<Checkpoint :stage="S" :questions="checkpoint" />

## 下一关

{{ NEXT.code }}「{{ NEXT.title }}」：这一关你亲手注册、校验、计时。下一关把编译、校验、计时封装成工具，交给 Agent 调用。

- 回到基础：<a :href="BEHIND_HREF">{{ BEHIND.code }}「{{ BEHIND.title }}」</a>：profiler 怎样把 CPU 上的算子和 GPU 上的 kernel 对起来，一行 PyTorch 启动了哪些 kernel。
- 深入一层：PyTorch 的教程 [Custom C++ and CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)：在 C++ 里用 `TORCH_LIBRARY` 注册，调用不再走 Python；[Using User-Defined Triton Kernels with torch.compile](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html)：triton_op、wrap_triton 和 torch.compile 怎样配合。

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-torch-integration/hip-rx-9070-xt-2026-12-23">探索一、二的 kernel 表按 hg.trace 的规则画，读写字节按算法数，同 hg.traffic；F.rms_norm 在 GPU 上的算子和 kernel 名按 PyTorch v2.9.0 的源码写，参考记录里 hg.trace 记下的也是 aten::rms_norm 启动的 vectorized_layer_norm_kernel。探索三的相对差按公式算。原理一节每种 fake 的结果在没有 GPU 的机器上用 PyTorch 2.15.0 跑过，Triton 不套 wrap_triton 那一条是参考记录里的原文。挑战的估计：GPU 上按峰值算最快多久，导入了带峰值的 GPU 卡片就按你的卡，档案馆里有 {{ ROOF.code }} 关的记录就按记录，都没有时按 {{ HW.name }} 的标称峰值（{{ BW }}、{{ FP32 }}，出自 AMD 产品页）；CPU 上每个算子的开销、注册的算子多走的 Python 是示意值。两张表的耗时是参考记录（RX 9070 XT，HIP 路线这一条）实测的。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="forge-torch-integration/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

<style scoped>
/* 小核开场：同新手村各关和 2-1 到 2-10 的「小核 + 对话框」，对话框左上角收成小圆角，指向小核。 */
.ti-hello {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  margin: 0 0 20px;
}

.ti-hello__art {
  flex: none;
}

.ti-hello__line {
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
.hg-shell.is-plain .ti-hello__art {
  display: none;
}

.hg-shell.is-plain .ti-hello__line {
  margin-top: 0;
  border-radius: var(--hg-radius-card);
  box-shadow: none;
}
</style>

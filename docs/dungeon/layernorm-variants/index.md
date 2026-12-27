---
layout: dungeon
dungeon: dungeon-layernorm-variants
evidence: mixed
description: LayerNorm 一行算一组均值和方差；分组归一化（GroupNorm）把一行切成几段，每段各算一组。一段交给一队线程，队里合完接着把这一段写完。在真卡上写一个 kernel，和分两趟算的 F.group_norm 比。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import SegmentNorm from './scenes/SegmentNorm.vue'
import {
  EXERCISE_ID, NOTEBOOK_COLS, NOTEBOOK_GROUPS, NOTEBOOK_ROWS, SEGMENT, leastBytes, torchGroupNormBytes,
} from './segments.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = exerciseById(ID).lab.stars.map((star) => star.text)
const GOAL = `$x$ 有 ${NOTEBOOK_ROWS} 行、${NOTEBOOK_COLS} 列，每 ${SEGMENT} 列一段：一个 kernel 做完分组的 LayerNorm，七种形状都算对，比 F.group_norm 快。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const REDUCTION = stageById('forge-reduction-practice')
const NORM = stageById('forge-norm')
const NORM_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/norm_f32.hip')
// 实验档案馆的参考记录在这张卡上测（R-03），卡名从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']

// 字节按算法数（segments.ts）。
const MIB = (bytes) => (bytes / 2 ** 20).toFixed(0)
const X_MIB = (NOTEBOOK_ROWS * NOTEBOOK_COLS * 4) / 2 ** 20
const TORCH = torchGroupNormBytes()
const LEAST = leastBytes()
const RATIO = (TORCH.total / LEAST).toFixed(2)

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '统计量只在本段里合。HIP 版：一段交给一队，每个 lane 手里只有这一段的几个数，和、方差都要在队里合成整段的，再拿去用。Triton 版：一行看成 $G \\times 128$ 的二维块，每段一个均值、一个方差，不是整行一个。',
  location: 'HIP 版：sum 加完自己那几个数以后、算 mean 之前，照 2-8 的 wave 内归约在队里合一次；var 加完以后、算 r 之前再合一次。Triton 版：`tl.sum` 要沿 `axis=1` 求和、除以 128，得到 $G$ 个；减均值、乘 r 时写成 `mean[:, None]`、`r[:, None]`，竖着摆才能和 $G \\times 128$ 的块对上。',
  answer: 'HIP 版：在 `float mean = sum / 128;` 前面加一行 `for (int d = warpSize / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);`，在 `float r = ...` 前面加一行 `for (int d = warpSize / 2; d > 0; d /= 2) var += __shfl_xor(var, d);`。Triton 版：`mean = tl.sum(v, axis=1) / 128`，`d = tl.where(mask, v - mean[:, None], 0.0)`，`r = tl.rsqrt(tl.sum(d * d, axis=1) / 128 + 1e-5)`，`y = d * r[:, None] * w + b`（w、b 照原样按 c 读）。',
}
</script>

# LayerNorm 变体

LayerNorm 对一行算一个均值 $\mu$、一个方差 $\sigma^2$，把这一行的每个数换成 $\frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}$，再乘每列的 $w$、加每列的 $b$（{{ NORM.code }} 关）。哪些数共用一组 $\mu$、$\sigma^2$，可以换：

- RMSNorm 不减均值，只用一个统计量，{{ NORM.code }} 关的「动手」里写过。
- 分组归一化（GroupNorm）把一行切成 $G$ 段，每段各算一组 $\mu$、$\sigma^2$；$w$、$b$ 还是每列一个。$G = 1$ 就是 LayerNorm。

GroupNorm 是 Wu 和 He 在 2018 年提出的，原本用在图像上：$C$ 个通道分成 $G$ 组（[GroupNorm 论文](https://arxiv.org/abs/1803.08494)）。这道题做每行 $C$ 个数、没有图像宽和高的情形。同一行，切法不同，结果就不同：

<SegmentNorm />

题目在实验室 Notebook 里：$x$ 有 {{ NOTEBOOK_ROWS }} 行、{{ NOTEBOOK_COLS }} 列（同 {{ NORM.code }}，{{ X_MIB }} MiB），每 {{ SEGMENT }} 列一段，一行 {{ NOTEBOOK_GROUPS }} 段。写一个 kernel：一组管一行，一段交给组里的一队（wave），队里合出这一段的均值、方差，接着把这一段写完。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：几种 Norm 在 torch 里怎么对上；`F.group_norm` 启动几个 kernel，比同样大的 `F.layer_norm` 慢多少。然后补全 `group_norm`：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '打败 F.group_norm', '追上 F.layer_norm']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍，输入每三行依次加 1000、0、-1000，同 {{ NORM.code }}。列数都是 128 的整数倍：有的只有一段，有的段数比一组里的队数多，也有的少。参考答案按 FP64 算，误差放宽到 $5 \times 10^{-3}$；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK_ROWS }} × {{ NOTEBOOK_COLS }}、每段 {{ SEGMENT }} 列上，`hg.compare` 和 `F.group_norm`、`F.layer_norm` 比。
- **看哪里**：「相对 torch」不小于 1 就拿到，也就是比 `F.group_norm` 快。

</template>
<template #star3>

- **看哪里**：有效带宽达到 `F.layer_norm` 的 90% 就拿到。

</template>
</StarGoals>

<LabCard :hints="HINTS" />

## 题解

<Solution>

一组管一行，一段交给一队。一段 {{ SEGMENT }} 个数，队里的 lane 分着读，读进来留在寄存器里。先在队里合出总和，得到 $\mu$；再在寄存器里走一遍 $(x - \mu)^2$，队里再合一次，得到 $\sigma^2$；最后把这一段写出去。数据只在一队里交换，不经过 LDS，也不用 `__syncthreads()`。

<RouteBlock route="hip">

```cpp
__global__ void group_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    int lane = threadIdx.x % warpSize, waves = blockDim.x / warpSize;  // 一段 128 列交给一队（wave）
    for (int s = threadIdx.x / warpSize; s < cols / 128; s += waves) {  // 第 q 队管第 q、q + 队数、……段
        const float* seg = x + blockIdx.x * cols + s * 128;  // 这一段的 128 个数
        float v[4], sum = 0.0f, var = 0.0f;  // 一队 32 个 lane 每人拿 4 个；64 个 lane 时只用前 2 个
        for (int k = 0; k * warpSize < 128; ++k) { v[k] = seg[lane + k * warpSize]; sum += v[k]; }
        for (int d = warpSize / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);  // 队里合：每个 lane 都拿到整段的和
        float mean = sum / 128;
        for (int k = 0; k * warpSize < 128; ++k) var += (v[k] - mean) * (v[k] - mean);  // 在寄存器里再走一遍
        for (int d = warpSize / 2; d > 0; d /= 2) var += __shfl_xor(var, d);
        float r = rsqrtf(var / 128 + 1e-5f);
        for (int k = 0, c = s * 128 + lane; k * warpSize < 128; ++k, c += warpSize)
            out[blockIdx.x * cols + c] = (v[k] - mean) * r * w[c] + b[c];  // w、b 还是每列一个
    }
}
```

用 `norm_f32` 写法（<a :href="NORM_TEMPLATE">norm_f32.hip</a>），同 {{ NORM.code }}：派「行数」组，第 $g$ 组管第 $g$ 行；$w$、$b$ 每列一个。各队管各的段，做完一段接着做下一段，队和队之间不用等。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def group_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, cols, G: tl.constexpr):
    c = tl.arange(0, G)[:, None] * 128 + tl.arange(0, 128)[None, :]  # 一行看成 G × 128：第 s 行是第 s 段
    mask = c < cols  # G 取不小于段数的 2 的幂：多出来的段没有数
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=mask, other=0.0)
    mean = tl.sum(v, axis=1) / 128  # 沿 axis=1 求和：每段一个均值，一共 G 个
    d = tl.where(mask, v - mean[:, None], 0.0)  # mean[:, None] 竖着摆：每段减自己的均值
    r = tl.rsqrt(tl.sum(d * d, axis=1) / 128 + 1e-5)
    y = d * r[:, None] * tl.load(w_ptr + c, mask=mask) + tl.load(b_ptr + c, mask=mask)
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=mask)
```

一个 program 管一行，派「行数」个；整行一次读进来，留在寄存器里。

</RouteBlock>

为什么这样写：

- **统计量只在本段里合。** 合成整行的均值、方差，算出来的是 LayerNorm：只有一段时两者一样，别的形状都不对。Triton 版的 TODO 原样就是这样，所以只有一段的两种形状碰巧对。
- **一段交给一队。** 一段只有 {{ SEGMENT }} 个数：一队 32 个 lane 每人 4 个，64 个 lane 每人 2 个。队里两两交换寄存器，几步就合完，同 {{ REDUCTION.code }} 的 wave 内归约，用不着整组经 LDS 合。
- **队里合只用 `__shfl_xor`。** 各队做的段数可能不一样：一行 9 段、一组 8 队时，第 0 队做两段，别的队做一段。{{ NORM.code }} 的 `block_sum` 要组里每个线程都调用（里面有 `__syncthreads()`），放进这个循环里，有的队调用两次、有的一次，就不对了。
- **只读一遍。** 一段读进寄存器，$\mu$、$\sigma^2$ 和输出都从寄存器里算。方差先减均值再平方，整行偏 1000 也不丢有效位（{{ NORM.code }} 的挑战）。
- **$w$、$b$ 每列一个。** 段只管统计量，乘 $w$、加 $b$ 还按列号算，同 LayerNorm。

`F.group_norm` 在 GPU 上分两趟：第一个 kernel 读 $x$，算出每段的均值和 $\frac{1}{\sqrt{\sigma^2 + \varepsilon}}$，写回显存；第二个 kernel 再把 $x$ 读一遍，写出结果。按算法数，两趟一共约 {{ MIB(TORCH.total) }} MiB，是最少要搬的（约 {{ MIB(LEAST) }} MiB）的 {{ RATIO }} 倍：归带宽管时，一个 kernel 最多快这么多。`F.layer_norm` 在这个形状上只有一个 kernel，最少要搬的字节和你的一样多，所以 ★3 拿它作参照。

实验档案馆的参考记录（{{ REF.name }}）里，`hg.trace` 也数出两个 kernel，`F.layer_norm` 只有一个。参考解比 `F.group_norm` 快 1.47 倍（HIP）、1.44 倍（Triton），离 {{ RATIO }} 倍不远；有效带宽分别是 `F.layer_norm` 的 101%、99%，三颗星都拿得到。

<DeepDive title="出处：GroupNorm、torch 分两趟">

- GroupNorm 把通道分成 $G$ 组，每组各算均值和方差；$G = 1$ 时就是 LayerNorm，每组只有一个通道时就是 InstanceNorm（Wu、He：Group Normalization，[arXiv:1803.08494](https://arxiv.org/abs/1803.08494)）。PyTorch 的 GroupNorm 接受 $(N, C, *)$ 的输入，$w$、$b$ 每个通道一个（[PyTorch 文档：torch.nn.GroupNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.GroupNorm.html)）。
- PyTorch 2.9.0 的 `group_norm_kernel.cu`：第一个 kernel `RowwiseMomentsCUDAKernel` 派 $N \times G$ 组，每组算一段的均值和 rstd；一段不到 512 个数时，一组只有一个 wave。没有宽高时，第二步是一个逐元素的 kernel，读 $x$、均值、rstd、$w$、$b$，写 $y$（[group_norm_kernel.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/group_norm_kernel.cu)）。
- 同一个版本的 `layer_norm_kernel.cu`：FP32、列数是向量宽度的整数倍、地址对齐时，`F.layer_norm` 走只有一个 kernel 的路径（[layer_norm_kernel.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu)）。
- 示意里一队 4 个 lane。
- 参考记录 HIP 那次，`hg.trace` 记下 `F.group_norm` 的两个 kernel：`RowwiseMomentsCUDAKernel` 538.4 µs，`elementwise_kernel_manual_unroll` 847.5 µs。`F.layer_norm` 只有 `vectorized_layer_norm_kernel` 一个，913.7 µs。
- 同一次的挑战里，`hg.compare` 的带宽按 $x$、$w$、$b$ 各读一遍、结果写一遍算：`F.group_norm` 1.359 ms、395.0 GB/s，`F.layer_norm` 0.9317 ms、576.3 GB/s，参考解 0.9267 ms、579.3 GB/s。Triton 那次参考解 0.9415 ms、570.3 GB/s，torch 两行几乎一样。

</DeepDive>

</Solution>

## 再练一道

另一种 Norm 变体：残差加法和 RMSNorm 合在一个 kernel 里。题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-fused-residual-add-rms-norm" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-layernorm-variants/hip-rx-9070-xt-2026-12-23">那一行的均值、方差按公式算，一队 4 个 lane 是示意；「两趟约 {{ MIB(TORCH.total) }} MiB、最少约 {{ MIB(LEAST) }} MiB」按 PyTorch 2.9.0 的源码数，不是硬件计数器的读数。题解里 <code>F.group_norm</code> 启动几个 kernel、各多久，它和 <code>F.layer_norm</code>、参考解的耗时、带宽，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了换配置的对比和练习 1、3。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-layernorm-variants/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

---
layout: dungeon
dungeon: dungeon-gelu-silu-fusion
evidence: mixed
description: 门控激活 y = act(g) · u：torch 分两步算，act(g) 先写回显存再读回来。g、u 拼在一个 Tensor 里，SwiGLU、GeGLU 各写一个融合 kernel，一个线程算一个数，在真卡上和 torch 比。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import GateHalves from './scenes/GateHalves.vue'
import {
  EXERCISE_ID, NOTEBOOK_COLS, NOTEBOOK_HALF, NOTEBOOK_H_BYTES, NOTEBOOK_PART_BYTES, NOTEBOOK_ROWS, partsOf,
} from './gates.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = exerciseById(ID).lab.stars.map((star) => star.text)
const GOAL = `$h$ 有 ${NOTEBOOK_ROWS} 行、${NOTEBOOK_COLS} 列，前一半列是门 $g$、后一半是 $u$：SwiGLU、GeGLU 各写一个融合 kernel，七种形状都算对，比 torch 分两步快。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const FUSION = stageById('forge-fusion')
const ROOF = stageById('forge-roofline')
const THREAD_OUT = githubUrl('notebooks/common/src/hello_gpu/templates/thread_out_f32.hip')
// 实验档案馆的参考记录在这张卡上测（R-03），卡名从 hardware.json 读。
const REF = HARDWARE_DEVICES['rx-9070-xt']

// 字节按 2-7 的算法数（gates.ts）：一份是 y 那么大。
const H_MIB = NOTEBOOK_H_BYTES / 2 ** 20
const PART_MIB = NOTEBOOK_PART_BYTES / 2 ** 20
const STEPS = partsOf('steps')
const FUSED = partsOf('fused')
const RATIO = (STEPS / FUSED).toFixed(2)

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '$y$ 的第 $i$ 个数要的是同一行、同一列的 $g$ 和 $u$。$h$ 每行比 $y$ 多出半行：先把 $i$ 拆成第几行、第几列，再算 $g$、$u$ 在 $h$ 里排第几个。',
  location: 'HIP 版：`r = i / half`，`c = i % half`；$g$ 在 $x$ 的第 $r \\times \\mathrm{cols} + c$ 个，$u$ 在第 $r \\times \\mathrm{cols} + \\mathrm{half} + c$ 个（`cols` 是 $h$ 的列数，等于 $2 \\times \\mathrm{half}$）。Triton 版一样拆：`r, c = i // half, i % half`，地址是 `h_ptr + r * 2 * half + c` 和再往后 `half` 个。`geglu` 照 `swiglu` 写，只换算 act 的那一处。',
  answer: 'HIP 版：`swiglu` 里读 $g$、$u$ 的那一行换成 `int r = i / half, c = i % half; float g = x[r * cols + c], u = x[r * cols + half + c];`，`geglu` 照抄 `swiglu`，最后一行写 `out[i] = 0.5f * g * (1.0f + erff(g * 0.70710678f)) * u;`。Triton 版：`swiglu_kernel` 先写 `r, c = i // half, i % half`，两次 `tl.load` 的地址换成 `h_ptr + r * 2 * half + c` 和 `h_ptr + r * 2 * half + half + c`；`geglu_kernel` 照抄，存的值写 `0.5 * g * (1 + tl.erf(g * 0.7071067811865476)) * u`。',
}
</script>

# GELU / SiLU 融合

门控激活（gated activation）有两个一样大的输入：门 $g$ 和值 $u$，输出 $y = \operatorname{act}(g) \cdot u$，逐个相乘。$\operatorname{act}$ 用 SiLU 叫 SwiGLU，用 GELU 叫 GeGLU。LLaMA 的前馈层用的就是 SwiGLU（[LLaMA 论文](https://arxiv.org/abs/2302.13971)）。

两种 $\operatorname{act}$ 都是逐个算：

$$\operatorname{SiLU}(g) = \frac{g}{1 + e^{-g}} \qquad \operatorname{GELU}(g) = \frac{g}{2} \left(1 + \operatorname{erf}\left(\frac{g}{\sqrt{2}}\right)\right)$$

torch 照公式写成两步，`F.silu(g) * u`：第一步把 $\operatorname{act}(g)$ 写回显存，第二步读回来再和 $u$ 相乘。$\operatorname{act}(g)$ 就是 {{ FUSION.code }} 关说的[中间结果](/handbook/#intermediate)，[融合](/handbook/#fusion)成一个 kernel，它就留在寄存器里。

$g$、$u$ 可以由同一个矩阵乘一起算出来，拼在一个 Tensor $h$ 里：每行前一半列是 $g$，后一半是 $u$。torch 自带的 `F.glu` 也这样切。kernel 拿到的是 $h$ 的一维数组：$y$ 的第 $i$ 个数，该读 $h$ 的哪两格？

<GateHalves />

题目在实验室 Notebook 里：$h$ 有 {{ NOTEBOOK_ROWS }} 行、{{ NOTEBOOK_COLS }} 列，一共 {{ H_MIB }} MiB，每行前 {{ NOTEBOOK_HALF }} 列是 $g$。SwiGLU、GeGLU 各写一个 kernel，一个线程算 $y$ 的一个数。按 {{ FUSION.code }} 的方法数，一份是 $y$ 那么大（{{ PART_MIB }} MiB）：torch 分两步一共搬 {{ STEPS }} 份，一个 kernel 只搬 {{ FUSED }} 份。归带宽管时，一个 kernel 最多快 {{ RATIO }} 倍。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：$g$、$u$ 在 $h$ 里怎么排；torch 分两步、torch 自带的 `F.glu` 各有多快。然后补全两个 kernel：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '比分两步快', '追上 F.glu']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍，SwiGLU、GeGLU 两份一共 14 个都要对。包括只有一个 $g$ 的、只有一行的、半行是奇数的、三维的、行很多的。参考答案是 torch 分两步算的结果；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK_ROWS }} × {{ NOTEBOOK_COLS }} 的 $h$ 上，`hg.compare` 比两张表。
- **看哪里**：SwiGLU 那张，比 torch 分两步快 1.25 倍就拿到。

</template>
<template #star3>

- **看哪里**：GeGLU 那张，有效带宽达到 `F.glu` 的 90% 就拿到。
- **和谁比**：`F.glu` 是 torch 自带的门控，门用 sigmoid，一个 kernel 读一遍 $h$、写一遍 $y$，搬的和你的一样多。

</template>
</StarGoals>

<LabCard :hints="HINTS" />

## 题解

<Solution>

一个线程算 $y$ 的一个数：先把 $i$ 拆成第几行、第几列，再读 $h$ 里同一行、同一列的 $g$ 和 $u$，算完写出去。$\operatorname{act}(g)$ 留在寄存器里，不回显存。

<RouteBlock route="hip">

```cpp
__global__ void swiglu(const float* x, float* out, int rows, int cols) {
    int half = cols / 2;  // 每行前一半列是门 g，后一半列是 u
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 第 i 个线程算 y 的第 i 个数
    if (i >= rows * half) return;  // 多出来的线程没有数可算
    int r = i / half, c = i % half;  // y 的第 i 个数在第 r 行第 c 列
    float g = x[r * cols + c], u = x[r * cols + half + c];  // 同一行同一列的 g、u：隔着半行
    out[i] = g / (1.0f + expf(-g)) * u;  // SiLU(g) · u
}

__global__ void geglu(const float* x, float* out, int rows, int cols) {
    int half = cols / 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * half) return;
    int r = i / half, c = i % half;
    float g = x[r * cols + c], u = x[r * cols + half + c];
    out[i] = 0.5f * g * (1.0f + erff(g * 0.70710678f)) * u;  // GELU(g) · u：常数都带 f，按 float 算
}
```

两个 kernel 都用 `thread_out_f32` 写法（<a :href="THREAD_OUT">thread_out_f32.hip</a>）：$x$ 就是 $h$，rows、cols 是 $h$ 的行数和列数；out 是 $y$，它有几个数就派几个线程。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def swiglu_kernel(h_ptr, out_ptr, n, half, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # 第 i 个位置算 y 的第 i 个数
    mask = i < n
    r, c = i // half, i % half  # y 的第 i 个数在第 r 行第 c 列
    g = tl.load(h_ptr + r * 2 * half + c, mask=mask)  # 同一行同一列的 g、u：隔着半行
    u = tl.load(h_ptr + r * 2 * half + half + c, mask=mask)
    tl.store(out_ptr + i, g * tl.sigmoid(g) * u, mask=mask)  # SiLU(g) · u

@triton.jit
def geglu_kernel(h_ptr, out_ptr, n, half, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    r, c = i // half, i % half
    g = tl.load(h_ptr + r * 2 * half + c, mask=mask)
    u = tl.load(h_ptr + r * 2 * half + half + c, mask=mask)
    tl.store(out_ptr + i, 0.5 * g * (1 + tl.erf(g * 0.7071067811865476)) * u, mask=mask)  # GELU(g) · u
```

一个 program 管 `BLOCK` 个输出，派 $\lceil y \text{ 的元素个数} / \mathrm{BLOCK} \rceil$ 个。

</RouteBlock>

为什么这样写：

- **下标先拆成行和列。** $y$ 每行 `half` 个数，$h$ 每行 `2 * half` 个。只有一行时，$y$ 的第 $i$ 个数正好对着 $h$ 的第 $i$ 格；从第二行起，$h$ 每行比 $y$ 多出半行，只看 $i$ 就错位了。
- **一个线程管一个输出。** 逐元素的每一步只用自己那一对数，线程之间不用合。相邻的线程算同一行相邻的数，读的 $g$ 挨着，读的 $u$ 也挨着。
- **SiLU、GELU 算的次数不一样，耗时差不多。** $y$ 的每个数读 8 字节、写 4 字节；SiLU 算一次 $e$ 的幂、一次除法，GELU 算一次 erf，都只是几十次运算，在 {{ ROOF.code }} 屋顶线拐点的左边，归带宽管。所以 ★3 拿 GeGLU 和门用 sigmoid 的 `F.glu` 比。
- **SiLU 写成 $\frac{g}{1 + e^{-g}}$。** $g$ 很大时 $e^{-g}$ 趋于 0，结果是 $g$；$g$ 是很大的负数时 $e^{-g}$ 溢出成无穷大，结果是 0，都不出 NaN。写成 $\frac{g \cdot e^g}{1 + e^g}$，$g$ 超过 88 左右，$e^g$ 在 FP32 里就溢出了，无穷大除以无穷大得 NaN。

<DeepDive title="出处：门控激活、F.glu、torch 怎么算 SiLU">

- 几种门控：GLU 的门用 sigmoid，GEGLU 用 GELU，SwiGLU 用 Swish（$\beta = 1$ 时就是 SiLU），见 Shazeer 的 GLU Variants Improve Transformer（[arXiv:2002.05202](https://arxiv.org/abs/2002.05202)）。论文写作 GEGLU，本站写作 GeGLU。LLaMA 把前馈层的 ReLU 换成了 SwiGLU（[arXiv:2302.13971](https://arxiv.org/abs/2302.13971)）。
- `F.glu(h)` 把 $h$ 沿最后一维切成两半 $a$、$b$，输出 $a \cdot \operatorname{sigmoid}(b)$，门在后一半（[PyTorch 文档：torch.nn.functional.glu](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.glu.html)）。PyTorch 2.9.0 里它是一个逐元素的 kernel，两个输入就是 $h$ 的两半（[GatedLinearUnit.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/GatedLinearUnit.cpp)、[ActivationGluKernel.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/ActivationGluKernel.cu)）。
- torch 的 SiLU 在 GPU 上按 $\frac{x}{1 + e^{-x}}$ 算（[ActivationSiluKernel.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/ActivationSiluKernel.cu)）；`F.gelu` 默认按 erf 算（[PyTorch 文档：torch.nn.functional.gelu](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gelu.html)）。
- 小 $h$ 每行 8 列是示意。
- Notebook 那张 $h$ 上的耗时出自实验档案馆的参考记录（{{ REF.name }}），带宽按 $h$ 读一遍、$y$ 写一遍算。HIP 那次「动手」一节里，torch 分两步的 SwiGLU 1.124 ms、358.2 GB/s，GeGLU 1.121 ms、359.3 GB/s；`F.glu` 0.6707 ms、600.4 GB/s，占峰值带宽 105.8%。Triton 那次这三项几乎一样。
- 峰值是 {{ ROOF.code }} 关的 `hg.peak()` 拷贝测出来的，读写各一半。这里读的字节是写的两倍，读多写少的 kernel 能比它高。
- 参考解：HIP 版 SwiGLU 0.6687 ms，比分两步快 1.68 倍，和按字节估的 {{ RATIO }} 倍几乎一样；GeGLU 0.6691 ms，有效带宽是 `F.glu` 的 100%。Triton 版 SwiGLU 0.6746 ms、快 1.67 倍，GeGLU 0.6741 ms、到 `F.glu` 的 99.5%。两条路线都拿到三颗星。

</DeepDive>

</Solution>

## 再练一道

门控激活的另一道题。题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-swish-gated-linear-unit" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-gelu-silu-fusion/hip-rx-9070-xt-2026-12-23">小 <RichText text="$h$" /> 的读法按下标算；「{{ STEPS }} 份、{{ FUSED }} 份」按 {{ FUSION.code }} 关的方法数出来，不是硬件计数器的读数。题解里 torch 分两步、<code>F.glu</code> 和参考解的耗时、带宽，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了换配置的对比和三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-gelu-silu-fusion/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

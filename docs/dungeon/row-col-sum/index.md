---
layout: dungeon
dungeon: dungeon-row-col-sum
evidence: mixed
description: 同一张表，按行加、按列加，读的字节一样多：一队线程同一步读的数要在显存里挨着。在真卡上写行求和与列求和，两个方向都和 torch 比有效带宽。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import WaveReads from './scenes/WaveReads.vue'
import { EXERCISE_ID, NOTEBOOK_BYTES, NOTEBOOK_COLS, NOTEBOOK_ROWS, NOTEBOOK_ROW_BYTES, spanBytes } from './sums.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = exerciseById(ID).lab.stars.map((star) => star.text)
const GOAL = `在 ${NOTEBOOK_ROWS} × ${NOTEBOOK_COLS} 的表上写行求和、列求和：七种形状都算对，两个方向的有效带宽都达到 torch 的 80%。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const COALESCING = stageById('novice-coalescing')
const REDUCTION = stageById('forge-reduction-practice')
const SOFTMAX = stageById('forge-softmax')
const NORM = stageById('forge-norm')
// 实验档案馆的参考记录在这张卡上测（R-03），卡的名字从 hardware.json 读，正文不手写。
const REF = HARDWARE_DEVICES['rx-9070-xt']

// Notebook 那张表的几个数（sums.ts）：一队 32 个线程同一步读的数散在多少字节里。
const MIB = NOTEBOOK_BYTES / 2 ** 20
const ROW_KIB = NOTEBOOK_ROW_BYTES / 1024
const ALONG = spanBytes('row', 32)
const DOWN = spanBytes('col', 32)
const DOWN_MIB = (DOWN / 2 ** 20).toFixed(2)

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '两个方向都要让一队线程同一步读的数挨在一起：同一行里左右相邻的数，在显存里也挨着；同一列上下相邻的数，隔着一整行。',
  location: '行求和：组里的线程分着读这一行，线程 `t` 从第 `t` 列读起，每次往后跳一整组；Triton 版一次读一段 `BLOCK` 个，一段一段往后读。列求和：第 `r` 行第 `c` 列在 `x` 里排第 $r \\times \\mathrm{cols} + c$ 个，不是 $c \\times \\mathrm{rows} + r$ 个。',
  answer: 'HIP 版：`row_sum` 里只读一个数的那一行，换成 `for (int c = threadIdx.x; c < cols; c += blockDim.x) v += row[c];`，`col_sum` 的下标写成 `x[r * cols + c]`。Triton 版：`row_sum_kernel` 先写 `acc = tl.zeros([BLOCK], tl.float32)`，再用 `for start in tl.range(0, cols, BLOCK)` 一段段把 `tl.load(row + start + c, mask=start + c < cols, other=0.0)` 加进 `acc`；`col_sum_kernel` 的地址写成 `x_ptr + r * cols + c`。',
}
</script>

# 行求和与列求和

一张表 `x` 有 $R$ 行 $C$ 列，存成 FP32。行求和把每一行的 $C$ 个数加起来，得到 $R$ 个和；列求和把每一列的 $R$ 个数加起来，得到 $C$ 个和。

两样都常见。全连接层 $y = xW + b$ 反向传播时，$b$ 的梯度就是 $y$ 的梯度按列加起来；{{ SOFTMAX.code }}、{{ NORM.code }} 关里，每一行都要先求和。

两个方向都只把 `x` 读一遍，读的字节一样多。可 `x` 在显存里一行接一行排着：同一行左右相邻的数挨着，同一列上下相邻的数隔着一整行。一队线程同一步读的数挨不挨着，决定了这一次读取能不能并成少数几次搬运，也就是 {{ COALESCING.code }} 关的[合并访存](/handbook/#coalescing)。下面这张小表，换几种排法看看。

<WaveReads />

题目在实验室 Notebook 里：`x` 有 {{ NOTEBOOK_ROWS }} 行、{{ NOTEBOOK_COLS }} 列，都是 -8 到 8 的整数，一共 {{ MIB }} MiB。写 `row_sum`、`col_sum` 两个 kernel，Notebook 给好了架子：行求和一组管一行，列求和一个线程管一列，标了 TODO 的地方要改。在这张表上，一队 32 个线程沿着一行读，32 个数挨在 {{ ALONG }} 字节里；顺着一列读，散在 {{ DOWN }} 字节（约 {{ DOWN_MIB }} MiB）里。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：torch 两个方向各有多快；照 {{ REDUCTION.code }} 的写法让一组管一列，列求和会慢在哪。然后补全两个 kernel：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '行求和够快', '列求和也够快']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍，行、列两份一共 14 个都要对。包括只有一个数的、只有一行的、只有一列的、列数比一组线程多一个的。数都是整数，怎么加都精确，结果要逐位相同；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK_ROWS }} × {{ NOTEBOOK_COLS }} 上，`hg.compare` 分别和 `x.sum(dim=1)`、`x.sum(dim=0)` 比。
- **看哪里**：行求和那张表，「相对 torch」不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：列求和那张表，「相对 torch」不小于 0.8 就拿到。

</template>
</StarGoals>

<LabCard :hints="HINTS" />

## 题解

<Solution>

两个方向守同一条规矩：一队线程同一步读的数，在显存里要挨着。

- **行求和，一组管一行。** 线程 `t` 先读第 `t` 列，再往后跳一整组。每一步，组里的线程正好读这一行里挨着的一段。读完，每个线程手里是这一行的一部分，最后在组里合起来，同 {{ REDUCTION.code }} 的 wave 内归约加 LDS。
- **列求和，一个线程管一列。** 相邻的线程管相邻的列，大家一起从上往下走。每一步读的，是同一行里挨着的一段。每个线程加完自己这一列就是答案，不用合。

<RouteBlock route="hip">

```cpp
__global__ void row_sum(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float v = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) v += row[c];  // 线程 t 读第 t 列，每次往后跳一整组
    v = block_sum(v);  // 组里合起来
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

__global__ void col_sum(const float* x, float* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;  // 第 c 个线程管第 c 列
    if (c >= cols) return;
    float v = 0.0f;
    for (int r = 0; r < rows; ++r) v += x[r * cols + c];  // 第 r 行第 c 列：前面有 r 整行
    out[c] = v;
}
```

`row_sum` 用 `group_out_f32` 写法，out 有几个数就派几组；`col_sum` 用 `thread_out_f32`，out 有几个数就派几个线程，多出来的线程什么也不写。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def row_sum_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = x_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 一段 BLOCK 个，一段一段往后读
        acc += tl.load(row + start + c, mask=start + c < cols, other=0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))

@triton.jit
def col_sum_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # 第 g 个 program 管 BLOCK 列
    acc = tl.zeros([BLOCK], tl.float32)
    for r in tl.range(0, rows):  # 从上往下一行一行加
        acc += tl.load(x_ptr + r * cols + c, mask=c < cols, other=0.0)  # 第 r 行第 c 列：前面有 r 整行
    tl.store(out_ptr + c, acc, mask=c < cols)
```

`row_sum` 派「行数」个 program；`col_sum` 一个 program 管 `BLOCK` 列，派 $\lceil \text{列数} / \mathrm{BLOCK} \rceil$ 个。一个 program 里 `tl.arange` 挨着的位置读挨着的地址，谁读哪个数由编译器排。

</RouteBlock>

为什么这样分工：

- **不让一个线程管一行。** 一个线程从左往右加完一行，看着最直接。可一队里相邻的线程管的是相邻的行，同一步读的数上下隔着一整行，在 Notebook 那张表上是 {{ ROW_KIB }} KiB。
- **不让一组管一列。** 这就是「动手」里的 `col_by_group`：照搬行求和的写法，组里的线程顺着一列往下分着读，同一步读的数又隔着一整行。
- **两个方向，两种分工。** 行和要加的数挨着，交给一组线程一起读，读完再合；列和要加的数隔着行，交给一个线程自己往下加，相邻的线程正好读同一行里挨着的数。读的字节一样多，变的是一队线程同一步读的数离得多远。

实验档案馆的参考记录（{{ REF.name }}）里，torch 两个方向一样快：HIP 那次 `x.sum(dim=1)` 0.4315 ms、622.1 GB/s，`x.sum(dim=0)` 0.436 ms、615.7 GB/s。两个都超过了开跑前 `hg.peak()` 测的峰值 567.3 GB/s：峰值是拷贝测出来的，又读又写；求和差不多只读，能比它快。

`col_by_group` 和 `x.sum(dim=0)` 逐位相同，耗时却是它的近 13 倍（5.63 ms 对 0.4381 ms）；Triton 版 5.558 ms，12 倍多。参考解两个方向都和 torch 差不多快：「相对 torch」HIP 版行求和 0.99、列求和 1.00，Triton 版 1.00、1.02，都过了 ★2、★3 要的 0.8。

### 列少的时候

一个线程管一列，一共只有 $C$ 个线程在干活。Notebook 那张表有 {{ NOTEBOOK_COLS }} 列，线程够多。表要是只有一千多列、几万行，线程就少了：把行切成几段，每段各求一遍列和，再把几份加起来，同 {{ REDUCTION.code }} 的两阶段归约。Notebook 的练习 1 做的就是这个。

<DeepDive title="出处：一队线程怎么读才合并">

- HIP 文档的 Performance guidelines：一个 wave 里相邻的线程读相邻的地址，硬件把它们并成一次宽的读写；隔着步长读，就要好几次，有效带宽下降。二维数组按行存时，相邻的线程读同一行，读写才能合并（[HIP 文档：Performance guidelines](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html)）。
- AMD ROCm Programming Guide 的转置教程用的是同一个道理：相邻线程按行读，地址挨着，能并成少数几次搬运；按列写，地址隔着一整列的步长，并不起来（[Tiling and coalescing: matrix transpose](https://rocm-handbook.amd.com/projects/amd-rocm-programming-guide/en/latest/tutorial/hip-performance-optimization/tiling-matrix-transpose.html)）。
- 小表上一队 4 个线程是示意，真卡上一队 32 或 64 个；一次能并成多宽、隔一整行时要拆成几次，和卡有关。

</DeepDive>

</Solution>

## 再练一道

一维的情形：一长串数加成一个，只有一行。题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-reduction" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-row-col-sum/hip-rx-9070-xt-2026-12-23">小表每步读哪些格是按代码数出来的，一队 4 个线程是示意；Notebook 那张表上「散在多少字节里」按下标算。torch 两个方向各有多快、<code>col_by_group</code> 的耗时是 torch 的几倍、参考解到 torch 的几成，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-row-col-sum/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

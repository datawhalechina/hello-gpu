---
layout: dungeon
dungeon: dungeon-top-k
evidence: mixed
description: 每一行找出最大的 K 个数和它们的位置：做 K 轮「求最大值，带上位置」，每轮敲掉一个。归约合的不再是一个数，而是（数，列号）一对。在真卡上和 torch.topk 比。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import KRounds from './scenes/KRounds.vue'
import { EXERCISE_ID, HIP_BLOCK, HIP_PER_THREAD, NOTEBOOK_COLS, NOTEBOOK_K, NOTEBOOK_ROWS } from './rounds.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const STARS = exerciseById(ID).lab.stars.map((star) => star.text)
const GOAL = `每行 ${NOTEBOOK_COLS} 个数，找出最大的 ${NOTEBOOK_K} 个和它们的位置：七种形状都找对，在 ${NOTEBOOK_ROWS} × ${NOTEBOOK_COLS} 上比 torch.topk 快 3 倍以上。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const REDUCTION = stageById('forge-reduction-practice')
const SOFTMAX = stageById('forge-softmax')
const WAVE_COOP = stageById('trial-wave-cooperation')
const ARGMAX_HELPER = githubUrl('notebooks/common/src/hello_gpu/templates/topk_f32_helpers.hip')
const MIB = (NOTEBOOK_ROWS * NOTEBOOK_COLS * 4) / 2 ** 20
// 实验档案馆的参考记录在这张卡上测（R-03），卡的名字从 hardware.json 读，正文不手写。
const REF = HARDWARE_DEVICES['rx-9070-xt']

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: 'Top-$K$ 就是做 $K$ 轮「求最大值，带上位置」。每一轮找到的那个数，下一轮之前要敲掉，不然每一轮找到的都是同一个。',
  location: 'HIP 版：每一轮先在自己手里的 16 个数里找最大的，记下它的列号（第 $j$ 个数在第 `threadIdx.x + j * blockDim.x` 列），再交给 `block_argmax`；写完以后，管那一列的线程把它换成 `-INFINITY`。Triton 版：`tl.max(x, axis=0, return_indices=True)` 一起给出最大的数和它的位置，存完再用 `tl.where` 把那个位置换成 `float("-inf")`。',
  answer: 'HIP 版：`best` 先设为 `-INFINITY`、`at` 先设为 `cols`，`for (int j = 0, c = threadIdx.x; j < 16; ++j, c += blockDim.x) if (v[j] > best) { best = v[j]; at = c; }`；写完以后照同样的循环走一遍，`if (c == at) v[j] = -INFINITY;`。Triton 版：`best, at = tl.max(x, axis=0, return_indices=True)`，两次 `tl.store` 之后写 `x = tl.where(c == at, float("-inf"), x)`。',
}
</script>

# Top-K

$x$ 有 $R$ 行 $C$ 列。对每一行，找出最大的 $K$ 个数，从大到小排好，再给出它们各在第几列，同 `torch.topk(x, K, dim=-1)`。

生成文字时的 top-$k$ 采样，只在分数最高的 $K$ 个词里挑下一个词；混合专家模型给每个 token 挑分数最高的 $K$ 个专家。都是在一行打分里挑最大的 $K$ 个，要的正是位置：第几个词，第几个专家。

$K = 1$ 就是求最大值，再带上它的位置。这还是 {{ REDUCTION.code }} 的[归约](/handbook/#reduction)，只是合的东西变了：合的是（数，列号）一对，数大的赢，一样大时列号小的赢。找 $K$ 个就做 $K$ 轮，每一轮找到一个，再把它敲掉。

<KRounds />

题目在实验室 Notebook 里：$x$ 有 {{ NOTEBOOK_ROWS }} 行，每行 {{ NOTEBOOK_COLS }} 个随机数，一共 {{ MIB }} MiB，$K = {{ NOTEBOOK_K }}$。Notebook 给好了一组管一行的架子：一行读进来就留在寄存器里，{{ NOTEBOOK_K }} 轮都在寄存器里找；每一轮自己手里找最大的、敲掉找到的那个，这两处要你写。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里写一轮：每行的最大值带上位置，和 `torch.argmax` 对一对，再和 `torch.max`、`torch.topk` 比一比快慢。然后补全找 {{ NOTEBOOK_K }} 轮的 `topk`：

<StarGoals :stage="ID" :stars="STARS" :heads="['找对', '达到 torch 的八成', '快 3 倍以上']" note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍，查两样。一是交上来的 {{ NOTEBOOK_K }} 个数有没有从大到小排好、是不是最大的那 {{ NOTEBOOK_K }} 个；二是按交上来的位置去 $x$ 里取，取到的是不是同样的数。
- **数一样大时**：一行里两个数一样大，交哪一个的位置都算对。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK_ROWS }} × {{ NOTEBOOK_COLS }}、$K = {{ NOTEBOOK_K }}$ 上，用 `hg.compare` 和 `torch.topk` 比。
- **看哪里**：「相对 torch」不小于 0.8 就拿到。

</template>
<template #star3>

- **看哪里**：还是「相对 torch」那一列，不小于 3 就拿到。

</template>
</StarGoals>

★3 要快 3 倍，是因为 `torch.topk` 慢：只要求「比它快」，一行读上好几遍也拿得到。实验档案馆的参考记录（{{ REF.name }}）里，HIP 那次 `torch.topk(x, 8)` 要 3.06 ms，是 `torch.max` 只读一遍 $x$（0.4478 ms）的 7 倍上下。一行只读一遍、{{ NOTEBOOK_K }} 轮都在寄存器里找，参考解的「相对 torch」HIP 版是 5.26，Triton 版是 6.90。

<LabCard :hints="HINTS" />

## 题解

<Solution>

每一轮三件事：自己手里找最大的，带上列号；组里两两合；敲掉找到的那一个。一行只从显存读一遍，$K$ 轮都在寄存器里找。

<RouteBlock route="hip">

```cpp
__global__ void topk(const float* x, float* values, int64_t* indices, int rows, int cols, int k) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float v[16];  // 每个线程拿 16 个数，只读这一遍，都留在寄存器里
    for (int j = 0, c = threadIdx.x; j < 16; ++j, c += blockDim.x) v[j] = c < cols ? row[c] : -INFINITY;
    for (int t = 0; t < k; ++t) {  // 第 t 轮找第 t + 1 大的数
        float best = -INFINITY;
        int at = cols;  // 这一轮自己手里最大的数和它的列号
        for (int j = 0, c = threadIdx.x; j < 16; ++j, c += blockDim.x)
            if (v[j] > best) { best = v[j]; at = c; }  // 只在更大时换：一样大时留下列号小的
        block_argmax(best, at);  // 组里合：每个线程都拿到这一轮整行最大的数和它的列号
        if (threadIdx.x == 0) { values[blockIdx.x * k + t] = best; indices[blockIdx.x * k + t] = at; }
        for (int j = 0, c = threadIdx.x; j < 16; ++j, c += blockDim.x)
            if (c == at) v[j] = -INFINITY;  // 管那一列的线程把它敲掉
    }
}
```

`block_argmax(v, i)` 是 `topk_f32` 自带的，写法同 {{ SOFTMAX.code }} 的 `block_max`：先在 wave 内两两交换，再经 LDS 合几个 wave，合的是一对（<a :href="ARGMAX_HELPER">topk_f32_helpers.hip</a>）。一组 {{ HIP_BLOCK }} 个线程、每个线程 {{ HIP_PER_THREAD }} 个数，一行最多 {{ HIP_BLOCK * HIP_PER_THREAD }} 个。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def topk_kernel(x_ptr, values_ptr, indices_ptr, cols, K: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    x = tl.load(x_ptr + g * cols + c, mask=c < cols, other=float("-inf"))
    for t in tl.static_range(K):  # 第 t 轮找第 t + 1 大的数
        best, at = tl.max(x, axis=0, return_indices=True)  # 最大的数和它的位置；一样大时取位置小的
        tl.store(values_ptr + g * K + t, best)
        tl.store(indices_ptr + g * K + t, at)
        x = tl.where(c == at, float("-inf"), x)  # 敲掉它：下一轮找到的就是下一个
```

`tl.max` 加上 `return_indices=True`，合的就是一对：一样大时默认取位置最小的那个。`tl.static_range` 让编译器把 $K$ 轮展开。

</RouteBlock>

为什么这样写：

- **只读一遍。** 每一轮都要看整行。一行读进寄存器，$K$ 轮都在寄存器里找；要是每一轮回显存读一遍，就要读 $K$ 遍。
- **合的规矩要定死。** 数大的赢，一样大时列号小的赢。这条规矩和谁先跟谁比无关，所以 wave 内两两交换也好，跨 wave 经 LDS 也好，组里每个线程拿到的是同一对。要是只比数，两个一样大的数，不同的线程可能各拿到一个，敲掉的时候就敲错了。
- **只敲掉那一个位置。** 敲的是这一轮找到的那一列，不是所有等于它的数。同一个数出现两次，要算两次：上面那一行的两个 9，都在最大的 3 个里。
- **每一轮都要等。** 每一轮在组里合一次，HIP 版里有两次 `__syncthreads()`；$K$ 越大，轮数越多。$K$ 大了要换办法，在 Notebook 的练习 1 里量一量。

<DeepDive title="出处：tl.max 的位置、torch.topk 怎么找">

- Triton 的 `tl.max(input, axis, return_indices=True)` 同时返回最大值和它的位置；`return_indices_tie_break_left` 默认是 True，一样大时取最左边的那个（[Triton 文档：triton.language.max](https://triton-lang.org/main/python-api/generated/triton.language.max.html)）。
- PyTorch 2.9.0 的 `torch.topk` 在 GPU 上不是一轮轮求最大值：多行的时候，先用基数选择（radix select）找出第 $K$ 大的数，按数的二进制位一段一段地定下来，每定一段都要把这一行数一遍；再把不比它小的数挑出来；最后按需要给这 $K$ 个排顺序（[TensorTopK.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/TensorTopK.cpp)、[TensorTopK.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/TensorTopK.cu)、[SortingRadixSelect.cuh](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/SortingRadixSelect.cuh)）。只有一行、数又很多时，ROCm 版直接把整行排序。
- $K$ 很小的时候，一轮轮找省掉了基数选择那几遍数数和最后的排序；$K$ 大了，轮数跟着涨。参考记录里（HIP 那次），$K$ 从 1 涨到 64，`torch.topk` 只从 2.971 ms 涨到 3.199 ms；从 $K = 16$ 往上，$K$ 每翻一倍，一轮轮找的耗时也差不多翻一倍。$K \le 32$ 时两条路线都比 `torch.topk` 快；到 $K = 64$，HIP 版 4.232 ms，被它反超，Triton 版 3.081 ms，和同一次的 `torch.topk`（3.199 ms）差不多。
- 一轮轮找、每轮敲掉一个，就是选择排序只做 $K$ 步。$K$ 再大，要换成排序，或者把一行分成几段，各找各的前 $K$ 个再合起来；试炼场 {{ WAVE_COOP.code }}「{{ WAVE_COOP.title }}」讲 wave 里的跨 lane 操作。

</DeepDive>

</Solution>

## 再练一道

$K = 1$ 的情形：每一行只要最大值的位置。题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-row-wise-argmax" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-top-k/hip-rx-9070-xt-2026-12-23">上面那一行的 3 轮按代码一步步算出来，一组 4 个线程是示意。<code>torch.max</code>、<code>torch.topk</code> 和参考解在 {{ NOTEBOOK_ROWS }} × {{ NOTEBOOK_COLS }} 上各要多久、<RichText text="$K$" /> 从 1 到 64 时谁快，来自实验档案馆的参考记录：在 {{ REF.name }} 上照 Notebook 从头跑了一遍，挑战填的是参考解，末尾接了挑战换配置的对比和三道练习。这张卡记的是 HIP 路线，下一张是 Triton 路线。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-top-k/triton-rx-9070-xt-2026-12-23">Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍。</EvidenceCard>

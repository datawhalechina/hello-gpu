---
layout: dungeon
dungeon: dungeon-sort
evidence: mixed
description: 排序：把每一行从小到大排好。双调排序的每一步都是「第 e 个和第 e ^ j 个比」，步数固定，和数据无关；一行 256 个数放进一个 wave 的寄存器里排完，另一个数在别的 lane 上时，用 wave 内的跨 lane 指令换过来。在真卡上和 torch.sort、拷贝同样多的数据比快慢。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import BitonicSteps from './scenes/BitonicSteps.vue'
import { EXERCISE_ID, HERE, NOTEBOOK, TORCH_BYTES_PER_VALUE, crossCount, speedText, stepsOf } from './bitonic.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = exerciseById(ID).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR3 = Math.round(LAB.stars[2].rule.gte * 100)  // ★3：copy 速度的百分之几
const GOAL = `$x$ 有 ${NOTEBOOK.rows} 行，每行 ${NOTEBOOK.cols} 个数：一个 wave 排一行，七种形状都排对，比 torch.sort 快，有拷贝同样多数据八成的速度。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const WAVE = stageById('trial-wave-cooperation')
const MEM = stageById('trial-memory-advanced')
const OCC = stageById('trial-occupancy')
const SOFTMAX = stageById('forge-softmax')
const ROWS_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/rows_f32.hip')

// 一行 256 个数、一个 wave 32 个 lane、每个 lane 8 个（bitonic.ts）。
const STEPS = stepsOf(NOTEBOOK.cols).length
const PER_LANE = NOTEBOOK.cols / NOTEBOOK.lanes
const STRIDED = crossCount(NOTEBOOK.cols, 1, NOTEBOOK.lanes)
const BLOCKED = crossCount(NOTEBOOK.cols, NOTEBOOK.perLane, NOTEBOOK.lanes)
const GATHER = STEPS * PER_LANE
const MIB = (NOTEBOOK.rows * NOTEBOOK.cols * 4) / 2 ** 20

// 实测：这道题的参考记录（bitonic.ts 的 HERE，实验档案馆里这道题的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const slower = (b) => ((b.mine / b.copy - 1) * 100).toFixed(1)
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '双调排序的每一步都是第 $e$ 个数和第 $e \\oplus j$ 个比，比完一个留小的、一个留大的。现在 TODO 那一行，other 拿的是自己：HIP 版 $j < 32$ 的几步、Triton 版每一步都等于没比，所以只有一行一个数的那种碰巧对。另一个数不在手边，要先拿过来。',
  location: `HIP 版：other 那一行，$j < 32$ 时第 $e \\oplus j$ 个数在 $\\text{lane} \\oplus j$ 的同一个寄存器 v[r] 里，用 ${WAVE.code} 的 __shfl_xor 拿；$j \\ge 32$ 的那一半已经写好了。Triton 版：other = v 那一行，按下标 i ^ (1 << t) 去 v 里取，用 tl.gather。`,
  answer: 'HIP 版：`float other = j < 32 ? __shfl_xor(v[r], j) : v[r ^ (j / 32)];`。Triton 版：`other = tl.gather(v, i ^ (1 << t), 0)`。',
}
</script>

# 排序

把 $x$ 的每一行从小到大排好，同 `torch.sort(x, dim=1).values`。一行最多 {{ NOTEBOOK.cols }} 个数。

双调排序（bitonic sort）把「两两比较、交换」排成固定的几步，和数据无关：每一步，第 $e$ 个数和第 $e \oplus j$ 个比，比完一个留小的、一个留大的。$k$ 从 2 翻倍到一行的长度：先排好 2 个一段，再合成 4 个一段……每个 $k$ 里，$j$ 从 $k / 2$ 减半到 1；`e & k` 是 0 的那几段从小到大，别的段从大到小，两段合起来先升后降，下一个 $k$ 正好接着排。$2^p$ 个数要 $\frac{p(p+1)}{2}$ 步（[Batcher 1968](https://doi.org/10.1145/1468075.1468121)），{{ NOTEBOOK.cols }} 个数是 {{ STEPS }} 步。

步数固定，正好交给一个 wave：一行 {{ NOTEBOOK.cols }} 个数放进 {{ NOTEBOOK.lanes }} 个 lane 的寄存器，每个 lane {{ PER_LANE }} 个，{{ STEPS }} 步都在寄存器里做，不经过 [LDS](/handbook/#lds)，也不用 `__syncthreads()`。每一步的另一个数，要么在同一个 lane 的另一个寄存器里，要么在别的 lane 上：后者要用 {{ WAVE.code }} 的[跨 lane 操作](/handbook/#cross-lane)换过来。数怎么放，决定了哪几步要跨 lane：

<BitonicSteps />

题目在实验室 Notebook 里：$x$ 有 {{ NOTEBOOK.rows }} 行，每行 {{ NOTEBOOK.cols }} 个随机数，{{ MIB }} MiB。写一个排序 kernel，和 `torch.sort`、拷贝同样多的数据（`copy_`）比快慢。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里用 torch 把双调排序一步一步做一遍，和 `torch.sort` 对一对；再看 `torch.sort` 在这批数据上比拷贝慢几倍、启动了哪几个 kernel。然后补全 `sort_rows`：

<StarGoals :stage="ID" :stars="STARS" :heads="['排对', '比 torch.sort 快', '追上拷贝的八成']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍。排序只挪动数，结果要和 `torch.sort` 逐位相同；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK.rows }} × {{ NOTEBOOK.cols }} 上，`hg.compare` 和 `torch.sort`、`copy_` 比。
- **看哪里**：比 `torch.sort` 快就拿到。

</template>
<template #star3>

- **看哪里**：有 copy {{ STAR3 }}% 的速度就拿到。

</template>
</StarGoals>

`torch.sort` 搬的字节比你多：它总要返回每个数原来在第几列。按 PyTorch 2.9.0 的源码（出处在题解后面），一行不超过 4096 个时，它先把 $x$ 拷进 values，再给 indices 填上 0、1、2……，然后连 values 带 indices 原地排，一个数至少搬 {{ TORCH_BYTES_PER_VALUE }} 字节；你的只排数，读写各一次，8 字节。所以 ★2 不难，★3 才是目标：排序的那几步藏进读写显存的时间里。

TODO 保持原样时，只有一行一个数的那种碰巧对：跨 lane 的那几步（Triton 版是每一步）拿的是自己，等于没比。改对以后，跨 lane 的换数用的是 `ds_bpermute_b32`：参考机器上两条路线都有 ★2，没有 ★3。

<LabCard :hints="HINTS" />

## 题解

<Solution>

HIP 版换一种放法，跨 lane 的换数换成不碰 LDS 的指令；Triton 版直接用 `tl.sort`。

<RouteBlock route="hip">

```cpp
template <int M> __device__ float from_lane(float v) {  // 拿 lane ^ M 手里的 v：不经过 LDS
    if constexpr (M < 16) return __builtin_amdgcn_update_dpp(v, v, 0x160 + M, 0xf, 0xf, false);  // DPP row_xmask:M：一行 16 个 lane 里换
    int bits = __float_as_int(v);  // M = 16：另一行的同一个位置；permlanex16 只收整数，按位传
    return __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xfedcba98, false, false));
}

template <int K, int J> __device__ void step(float (&v)[8], int lane) {  // 第 e 个和第 e ^ J 个比，每 K 个一段；接着 J / 2、J / 4……
    float w[8];
    for (int r = 0; r < 8; ++r) {
        int e = 8 * lane + r;  // 一个 lane 拿 8 个挨着的数：第 r 个寄存器是这一行的第 8 · lane + r 个
        float other;
        if constexpr (J < 8) other = v[r ^ J];  // 另一个数在同一个 lane 里
        else other = from_lane<J / 8>(v[r]);  // 另一个数在 lane ^ (J / 8) 的第 r 个寄存器里
        w[r] = ((e & K) == 0) == ((e & J) == 0) ? fminf(v[r], other) : fmaxf(v[r], other);  // 这一对里留小的还是大的
    }
    for (int r = 0; r < 8; ++r) v[r] = w[r];
    if constexpr (J > 1) step<K, J / 2>(v, lane);
}

template <int K> __device__ void bitonic(float (&v)[8], int lane) {  // 先排好 K / 2 个一段，再合成 K 个一段
    if constexpr (K > 2) bitonic<K / 2>(v, lane);
    step<K, K / 2>(v, lane);
}

__global__ void sort_rows(const float* x, float* out, int rows, int cols) {  // 一组一个 wave 排一行：最多 256 个数
    int lane = threadIdx.x, base = blockIdx.x * cols;
    float v[8];
    if (cols == 256) {  // 一行正好 256 个：一个 lane 读 8 个挨着的，两条 16 字节的读
        float4 a = *(const float4*)(x + base + 8 * lane), b = *(const float4*)(x + base + 8 * lane + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        for (int r = 0; r < 8; ++r) v[r] = 8 * lane + r < cols ? x[base + 8 * lane + r] : INFINITY;  // 补的放 +∞，排完在最后
    }
    bitonic<256>(v, lane);
    if (cols == 256) {
        *(float4*)(out + base + 8 * lane) = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(out + base + 8 * lane + 4) = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        for (int r = 0; r < 8; ++r) if (8 * lane + r < cols) out[base + 8 * lane + r] = v[r];
    }
}
```

用 {{ SOFTMAX.code }} 的 `rows_f32` 写法（<a :href="ROWS_TEMPLATE">rows_f32.hip</a>）：派 rows 组，一组一个 wave 排一行，`config` 写 `{"block": 32}`。`step<K, J>` 和 `bitonic<K>` 是模板，K、J 在编译时就定了：{{ STEPS }} 步全展开，`v[r ^ J]` 的下标是常数，8 个数一直留在寄存器里。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def sort_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr, LOG: tl.constexpr):  # 一个 program 排一行
    i = tl.arange(0, BLOCK)
    base = tl.program_id(0) * cols
    v = tl.load(x_ptr + base + i, mask=i < cols, other=float("inf"))  # 补的放 +∞，排完都在最后
    tl.store(out_ptr + base + i, tl.sort(v), mask=i < cols)  # tl.sort 也是双调排序
```

`sort_rows` 同 Notebook，`config` 写 `{"num_warps": 1}`：一行 {{ NOTEBOOK.cols }} 个数在一个 wave 里排完。

</RouteBlock>

为什么这样写：

- **一个 lane 拿 8 个挨着的数。** 第 $e$ 个数和第 $e \oplus j$ 个只差在 $j$ 对应的那一位上。挨着放时，第 0～2 位是寄存器号，$j = 1$、2、4 的几步都在同一个 lane 里；第 3～7 位是 lane 号，只有 $j = 8$～128 的几步要跨 lane：{{ STEPS }} 步里 {{ BLOCKED.steps }} 步，隔着放是 {{ STRIDED.steps }} 步。读一行时，一个 lane 正好 32 字节挨着，两条 16 字节的读取指令（{{ MEM.code }} 的[向量化加载](/handbook/#vector-load)）。
- **跨 lane 不用 `__shfl_xor`。** 两个 lane 的号差 1、2、4、8 时在同一行 16 个 lane 里，[DPP](/handbook/#dpp) 的 `row_xmask` 一条指令取过来；差 16 时，`v_permlanex16_b32` 到另一行取同一个位置（{{ WAVE.code }}）。`__shfl_xor` 编成 `ds_bpermute_b32`，要等 LDS 的硬件把数送回来；DPP 和 permlanex16 都不碰 LDS。参考记录里，`hg.exchanges` 在参考解的汇编里数出 {{ H.exchanges.dpp }} 条 `v_mov_b32_dpp`、{{ H.exchanges.permlane }} 条 `v_permlanex16_b32`，正好是 ${{ BLOCKED.steps }} \text{ 步} \times \text{每个 lane } {{ PER_LANE }} \text{ 个数}$；没有一条读写 LDS 的指令。
- **`tl.sort` 不按下标取。** Triton 3.9.0 的 `tl.sort` 也是双调排序：把 {{ NOTEBOOK.cols }} 个数排成 8 维、每维 2 个的方块，每一步沿一维把一对的两个数异或在一起（`xor_sum`），自己再异或一次，就拿到了另一个数：$a \oplus (a \oplus b) = b$。沿 lane 排开的那几维，编出来是 DPP 的 `row_xmask` 和 `v_permlanex16_b32`：参考记录里，`hg.exchanges` 在一个 wave 的版本里数出 {{ T.exchanges.dpp }} 条 DPP、{{ T.exchanges.permlane }} 条 permlanex16，没有 `ds_bpermute_b32`。改好 TODO 后的 `tl.gather` 版有 {{ GATHER }} 条 `ds_bpermute_b32`：{{ STEPS }} 步，每一步每个数一条，它不知道另一个数是不是就在同一个 lane 里。
- **补的放 $+\infty$。** 双调排序只对 2 的幂个数成立。一行不满 {{ NOTEBOOK.cols }} 个时补到 {{ NOTEBOOK.cols }} 个，补的数排完都在最后，不写回去。

HIP 版参考解编出来一千四百多条指令，大多是 `v_min`、`v_max` 和挑一个的 `v_cndmask`：每一步每个数都要算一遍。一行的读写只有 2 KB，这些运算能不能藏进读写显存的时间里，要看一条 SIMD 上同时住几个 wave（{{ OCC.code }}）。

<RouteBlock route="hip">

**这道题的参考记录**：交成绩那张表里，参考解 {{ H.board.mine }} ms，copy {{ H.board.copy }} ms，差不到 1%：排序的运算几乎全藏进了读写显存的时间里，三颗星。`torch.sort` 要 {{ H.board.torch }} ms，速度只有 copy 的 {{ vs(H.board, 'torch', 'copy') }}，参考解的速度是它的 {{ vs(H.board, 'mine') }} 倍。「动手」里的 `hg.trace` 记下 `torch.sort` 启动了 {{ H.radix.kernels }} 个 kernel，最后的基数排序 `radixSortKVInPlace` 一个就要 {{ H.radix.us }} µs，占 GPU 时间的 {{ H.radix.share }}。

</RouteBlock>
<RouteBlock route="triton">

**这道题的参考记录**：交成绩那张表里，`tl.sort` 的参考解 {{ T.board.mine }} ms，copy {{ T.board.copy }} ms，慢 {{ slower(T.board) }}%，三颗星。`torch.sort` 要 {{ T.board.torch }} ms，速度只有 copy 的 {{ vs(T.board, 'torch', 'copy') }}，参考解的速度是它的 {{ vs(T.board, 'mine') }} 倍。「动手」里的 `hg.trace` 记下 `torch.sort` 启动了 {{ T.radix.kernels }} 个 kernel，最后的基数排序 `radixSortKVInPlace` 一个就要 {{ T.radix.us }} µs，占 GPU 时间的 {{ T.radix.share }}。

</RouteBlock>

<DeepDive title="出处：双调排序、torch.sort 怎么排、tl.sort 怎么拿到另一个数">

- Batcher（AFIPS 1968，[Sorting networks and their applications](https://doi.org/10.1145/1468075.1468121)）：先升后降（或先降后升）的序列叫双调序列；把它的前一半和后一半一一比较、交换，两半各自还是双调的，前一半都不比后一半大，再各自往下分。排 $2^p$ 个数要 $\frac{p(p+1)}{2}$ 层，每层 $2^{p-1}$ 次比较。
- PyTorch 2.9.0 的 [Sort.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/Sort.cpp)、[Sort.h](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/Sort.h)、[Sort.cu](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/Sort.cu)：一行不超过 4096 个时，先给 indices 填上位置、把 $x$ 拷进 values，再原地连 values 带 indices 一起排。不超过 32 个、不要求稳定时用双调排序；在 ROCm 上，33～4096 个用块内的基数排序（MediumRadixSort），256、512 个都补成 1024 个一起排，每个线程 8 个。
- Triton 3.9.0 的 [standard.py](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/language/standard.py)：`sort` 调 `sort_impl`，先 `reshape` 成每维 2 个的方块，`_compare_and_swap` 用 `xor_sum` 拿到另一个数，`_bitonic_merge_hypercube` 一维一维地比。
- DPP 的 `row_xmask`、`v_permlanex16_b32` 在 RDNA4 指令集手册 7.9.1 节和 16.12 节，用法同 {{ WAVE.code }}。
- 小例子是 16 个数，示意的 wave 只有 4 个 lane。

</DeepDive>

</Solution>

## 再练一道

把一整个数组排好：题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-sorting" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-sort/hip-rx-9070-xt-2026-12-23">16 个数的小例子是示意；「{{ STEPS }} 步」「{{ BLOCKED.steps }} 步要跨 lane」按双调排序的步骤数出来。题解后面 <code>torch.sort</code>、<code>copy_</code> 和参考解的耗时，<code>torch.sort</code> 的 <code>hg.trace</code>，参考解的 DPP、permlanex16 各几条（<code>hg.exchanges</code> 数的），来自这道题 HIP 路线的参考记录：在参考机器上照 Notebook 从头跑了一遍，挑战填的是参考解。「一千四百多条指令」和 <code>tl.gather</code> 版的 {{ GATHER }} 条，是在别处为 gfx1201 编的汇编里数的（hipcc 是 HIP 7.13，Triton 3.9.0），不同版本的编译器可能不一样。照第三级提示改对 TODO 拿几颗星，是验证星级时在参考机器上另跑的一遍，没有存进档案馆，页面上只写星级。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-sort/triton-rx-9070-xt-2026-12-23">这道题 Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战填的是参考解（<code>tl.sort</code>）；DPP、permlanex16 的条数也是这一次 <code>hg.exchanges</code> 数的。</EvidenceCard>

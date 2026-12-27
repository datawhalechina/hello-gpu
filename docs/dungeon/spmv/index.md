---
layout: dungeon
dungeon: dungeon-spmv
evidence: mixed
description: 稀疏矩阵向量乘：A 按 CSR 只存不是 0 的数，y 的一个数是 A 这一行的几个数各乘上 x 里对应的那个，再加起来。读 x 的地址由列号决定，每行的长短也不一样：一个 lane 一行，长行拖住整个 wave；一个 wave 一行，短行用不满 32 个 lane。在真卡上写一个，和拷贝同样多字节比快慢。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import { data as REAL } from '@course/realCard.data.ts'
import CsrLanes from './scenes/CsrLanes.vue'
import { EXERCISE_ID, HERE, NOTEBOOK, bytesOf, skewExpect, speedText, stencilSize } from './csr.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = exerciseById(ID).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte
const GOAL = '$A$ 存成 CSR：写一个稀疏矩阵向量乘，七种形状都算对；规整的矩阵、行长悬殊的矩阵上，都追上拷贝同样多字节的速度的一大截。'

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const MEM = stageById('trial-memory-advanced')
const WAVE = stageById('trial-wave-cooperation')
const BEHIND = stageById('forge-behind-pytorch')
const SOFTMAX = stageById('forge-softmax')
const SPMV_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/spmv_f32.hip')

// RX 9070 XT 的 L2（hardware.json）。
const L2 = formatParam(HARDWARE_DEVICES['rx-9070-xt'].params.l2Cache)

// 两个矩阵的数（csr.ts）：行数、个数、最少要搬的字节；行长悬殊的按幂律的期望算。
const STENCIL = stencilSize()
const SKEW = skewExpect()
const WAN = (n) => (n / 1e4).toFixed(0)
const MB = (bytes) => (bytes / 1e6).toFixed(0)
const STENCIL_BYTES = bytesOf(STENCIL.rows, STENCIL.nnz)
const SKEW_BYTES = bytesOf(NOTEBOOK.skewRows, SKEW.nnz)
const LONG_ROWS = Math.round(SKEW.longRows / 100) * 100
const X_MIB = (NOTEBOOK.skewRows * 4) / 2 ** 20

// 实测：这道题的参考记录（csr.ts 的 HERE，实验档案馆里这道题的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'copy') => speedText(table[base], table[name])
// hg.trace 的 kernel 表最后一行是算的那个 kernel（csrmvn_adaptive_kernel），前面是几次拷贝和填充。
const HA = H.trace.rows.at(-1)
const TA = T.trace.rows.at(-1)

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '$y$ 的一个数要把这一行的数全加起来。HIP 版把一行分给了 $g$ 个 lane，每个 lane 只攒了一部分和，写进 $y$ 的只是 lane 0 那一份，所以只有一行一个数的那种碰巧对。Triton 版一行只读了前 $G$ 个，比 $G$ 长的行都算错了。',
  location: `HIP 版：TODO 那一行，写 $y$ 之前，这一行的 $g$ 个 lane 要把部分和合成一个：同 ${WAVE.code} 的蝶形，用 \`__shfl_xor\`，距离从 $g / 2$ 减半到 1，异或的距离小于 $g$，出不了这一小队。Triton 版：\`for t in range(0, G, G)\` 那一行只走了一圈，要一直走到这 $\\mathrm{BM}$ 行里最长的那一行，也就是 \`end - start\` 最大的那个。`,
  answer: 'HIP 版：把 TODO 那一行换成 `for (int d = g / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);`。Triton 版：循环那一行改成 `for t in range(0, tl.max(end - start), G):`。',
}
</script>

# 稀疏矩阵向量乘

$y = A x$，$A$ 的格子大多是 0。CSR（Compressed Sparse Row）只存不是 0 的那些，一行接一行，用三个数组：

- `val`：不是 0 的数；
- `col`：它们各在第几列；
- `row_ptr`：`rows + 1` 个数，第 $i$ 行是 `val`、`col` 的第 `row_ptr[i]` 到 `row_ptr[i + 1] − 1` 个。

$y$ 的第 $i$ 个数是这一行的几个数各乘上 $x$ 里对应的那个，再加起来：

$$y_i = \sum_{k \in \text{第 } i \text{ 行}} \mathrm{val}[k] \cdot x[\mathrm{col}[k]]$$

难在两处：读 $x$ 的地址由 `col` 决定，同一步里相邻 lane 读的 $x$ 不一定挨着，这是不规则访存；每行有几个数也不一样，有的行是空的，有的行几万个。

一个 lane 算一行（[Bell 和 Garland](https://doi.org/10.1145/1654059.1654078) 叫它 CSR scalar）：同一步里 32 个 lane 读的 `val` 散在 32 行里，读不成一块；最长的那一行没算完，整个 wave 都得陪着。一个 wave 算一行（CSR vector）：32 个 lane 读的挨在一起，可一行只有 5 个数时，27 个 lane 没事干。夹在中间的是几个 lane 一行。下面的小矩阵，一行派几个 lane，自己试：

<CsrLanes />

题目在实验室 Notebook 里，两个方阵，$x$、$y$ 一样长：

- 规整的：{{ NOTEBOOK.grid }} × {{ NOTEBOOK.grid }} 网格上的五点差分，每个点和上下左右相连。{{ WAN(STENCIL.rows) }} 万行，每行最多 5 个数，列号都挨着对角线。最少要搬约 {{ MB(STENCIL_BYTES) }} MB。
- 行长悬殊的：{{ WAN(NOTEBOOK.skewRows) }} 万行，每行的长度按幂律抽：长度不小于 $t$ 的行占 $(8 / t)^{1.5}$。平均每行约 {{ SKEW.meanLength.toFixed(0) }} 个，超过 {{ NOTEBOOK.long }} 个的约 {{ LONG_ROWS }} 行，最长的一行可到 {{ NOTEBOOK.longest }} 个。列号随机，$x$ 只有 {{ X_MIB }} MiB，放得进 {{ L2 }} 的 L2。最少要搬约 {{ MB(SKEW_BYTES) }} MB。

「最少要搬」是 `val`、`col`、`row_ptr`、$x$ 各读一遍，$y$ 写一遍。写一个 `spmv`，两个矩阵上各和拷贝同样多的字节比快慢。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：CSR 的三个数组怎样算出 $y$；两个大矩阵的行长差多少，torch 在上面有拷贝速度的几成、启动了哪个 kernel（{{ BEHIND.code }} 的 `hg.trace`）。然后补全 `spmv`：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '规整的够快', '行长悬殊的也够快']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍。参考答案按 FP64 乘，误差放宽到 `atol = 1e-3`、`rtol = 1e-4`，同 {{ WAVE.code }} 的前缀和；还查有没有写到 $y$ 外面。

</template>
<template #star2>

- **怎么比**：两个矩阵各一张表，`hg.compare` 和拷贝同样多的字节比。
- **看哪里**：规整的那张，「相对 copy」不小于 {{ STAR2 }} 就拿到。

</template>
<template #star3>

- **看哪里**：行长悬殊的那张，「相对 copy」不小于 {{ STAR3 }} 就拿到。

</template>
</StarGoals>

TODO 还没改时，HIP 版只有一行一个数的那种碰巧对：一行派 $g$ 个 lane，部分和没合起来。Triton 版一行只读了前 $G$ 个，每行都不超过 $G$ 个数的那几种也对。

改对以后，HIP 版离 ★2 还远：骨架一个 wave 算一行，规整的矩阵一行最多 5 个数。Triton 版的骨架一个 program 算 64 行、一行 8 格，规整的矩阵一圈就走完：参考机器上把 TODO 改对就有 ★2。到了行长悬殊的矩阵，两条路线都还要对付最长的那几行。

<LabCard :hints="HINTS" />

## 题解

<Solution>

短行几个 lane 一行，长行整组一起算。

<RouteBlock route="hip">

```cpp
constexpr int BM = 64;  // 一组算 y 的 64 行：每行 blockDim.x / 64 个 lane，block 是 256 时一行 4 个
__global__ void spmv(const int* row_ptr, const int* col, const float* val, const float* x, float* y, int rows, int cols) {
    __shared__ int longs[BM], count;  // 这一组里的长行：比整组的线程还长的行
    int t = threadIdx.x, g = blockDim.x / BM, row = blockIdx.x * BM + t / g, lane = t % g;
    if (t == 0) count = 0;
    __syncthreads();
    int start = row < rows ? row_ptr[row] : 0, end = row < rows ? row_ptr[row + 1] : 0;
    bool longrow = end - start > (int)blockDim.x;
    float sum = 0.0f;
    if (!longrow)
        for (int k = start + lane; k < end; k += g) sum += val[k] * x[col[k]];  // 短行：g 个 lane 隔着 g 个读
    else if (lane == 0)
        longs[atomicAdd(&count, 1)] = row;  // 长行先记下来
    for (int d = g / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d);  // g 个 lane 合：异或的距离小于 g，出不了这一小队
    if (lane == 0 && row < rows && !longrow) y[row] = sum;
    __syncthreads();  // 这一组的长行都记下了
    for (int i = 0; i < count; ++i) {  // 长行一行一行来：整组一起读，再合一次
        int r = longs[i];
        float s = 0.0f;
        for (int k = row_ptr[r] + t; k < row_ptr[r + 1]; k += blockDim.x) s += val[k] * x[col[k]];
        s = block_sum(s);
        if (t == 0) y[r] = s;
    }
}
```

用 `spmv_f32` 写法（<a :href="SPMV_TEMPLATE">spmv_f32.hip</a>）：组数是 ceil(rows / 64)，`config` 写 `{"block": 256}`，一行 4 个 lane：规整的矩阵每行不到 5 个，同 rocSPARSE「不到 8 个派 4 个」。比一组线程数还长的行记进 LDS 里的 `longs`，等短行都写完，整组一行一行地读，再用 `block_sum` 合：这种写法带着 {{ SOFTMAX.code }} 的那个，先在 wave 内交换，再经 LDS 合几个 wave。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def spmv_kernel(row_ptr, col, val, x, y, rows, BM: tl.constexpr, G: tl.constexpr, LONG: tl.constexpr = 128):
    r = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 y 的 BM 行
    start = tl.load(row_ptr + r, mask=r < rows, other=0)
    end = tl.load(row_ptr + r + 1, mask=r < rows, other=0)
    short = end - start <= LONG  # 长行另算：这一块不陪它走
    acc = tl.zeros((BM, G), dtype=tl.float32)
    for t in range(0, tl.max(tl.where(short, end - start, 0)), G):  # 走到短行里最长的那一行
        k = start[:, None] + t + tl.arange(0, G)[None, :]
        inside = (k < end[:, None]) & short[:, None]
        c = tl.load(col + k, mask=inside, other=0)
        acc += tl.load(val + k, mask=inside, other=0.0) * tl.load(x + c, mask=inside, other=0.0)
    tl.store(y + r, tl.sum(acc, axis=1), mask=(r < rows) & short)
    if tl.max(end - start) > LONG:  # 这一块里有长行，才一行一行地找；没有长行的块到这里就结束了
        for i in range(BM):  # 这 BM 行里的长行：一行一行来，整个 program 一次读 LONG 个
            row = tl.program_id(0) * BM + i
            s = tl.load(row_ptr + row, mask=row < rows, other=0)
            e = tl.load(row_ptr + row + 1, mask=row < rows, other=0)
            if e - s > LONG:
                part = tl.zeros((LONG,), dtype=tl.float32)
                for k0 in range(s, e, LONG):
                    k = k0 + tl.arange(0, LONG)
                    c = tl.load(col + k, mask=k < e, other=0)
                    part += tl.load(val + k, mask=k < e, other=0.0) * tl.load(x + c, mask=k < e, other=0.0)
                tl.store(y + row, tl.sum(part, axis=0))
```

`spmv` 同 Notebook，LONG 用默认的 128。`config` 从 `BM = 64`、`G = 8`、`num_warps = 4` 试起。

</RouteBlock>

为什么这样写：

- **几个 lane 一行，按行长挑。** 一组 $g$ 个 lane 隔着 $g$ 个读一行，同一步读的 `val`、`col` 挨在一起，并成很少几次访存（{{ MEM.code }}）；$g$ 个部分和用 `__shfl_xor` 蝶形合，距离从 $g / 2$ 减半到 1，异或的距离小于 $g$，出不了这一小队（{{ WAVE.code }}）。Triton 的 `tl.sum(acc, axis=1)` 合 $G$ 格，编出来也是 DPP 的 `row_xmask`。$g$ 太小，长一点的行要走很多步；$g$ 太大，短行用不满。rocSPARSE 6.4 的源码里有一种算法也按平均每行几个数挑：不到 4 个，一行派 2 个 lane；不到 8 个派 4 个；不到 16 个派 8 个；不到 32 个派 16 个；再多派 32 个（出处在下面）。
- **长行另算。** 行长悬殊时，最长的几行有上万个数。派给它的 $g$ 个 lane 要走上千步，这一组别的行早就算完了，还得陪着：这是负载不均。比一组线程数还长的行，整组一起读，每一步读 256 个，最后合一次。AMD 的 CSR-Adaptive 也是这个思路：短行几行一块，长行单独交给一个工作组。Triton 版先看这一块有没有长行，有才一行一行地找：规整的矩阵没有长行，每个 program 少走 $\mathrm{BM}$ 圈。
- **x 的读取由数据决定。** 列号随机时，同一步 32 个 lane 读的 $x$ 多半落在不同的缓存行里，读一个数要搬一整行。$x$ 放得进 L2，搬的是 L2 到计算单元的那一段；真卡上，一个线程从 L2 读一个数约 {{ REAL.ns.l2 }}～{{ REAL.ns.l2Far }} ns，从 L0 读约 {{ REAL.ns.l0 }} ns（{{ REAL.where }}，<a :href="REAL.href">原始数据</a>）。同一份代码，$2^{20}$ 行、每行 8 个数，列号挨着对角线要 {{ REAL.spmv.alu.near }}～{{ REAL.spmv.memory.near }} ms，随机要 {{ REAL.spmv.alu.random }}～{{ REAL.spmv.memory.random }} ms。Notebook 的练习 3 把列号换成挨着对角线的比一比。
- **空行也要写。** 空行一步也不用走，$y$ 照样要写 0。`guard=True` 查的就是有没有漏写。

<RouteBlock route="hip">

**这道题的参考记录**：交成绩那两张表里，规整的矩阵上 copy 要 {{ H.regular.copy }} ms，参考解 {{ H.regular.mine }} ms，「相对 copy」{{ vs(H.regular, 'mine') }}；行长悬殊的矩阵上 copy {{ H.skew.copy }} ms，参考解 {{ H.skew.mine }} ms，「相对 copy」{{ vs(H.skew, 'mine') }}。两张都过了线（★2 要 {{ STAR2 }}，★3 要 {{ STAR3 }}），三颗星。torch 在两个矩阵上只有 {{ vs(H.regular, 'torch') }} 和 {{ vs(H.skew, 'torch') }}（{{ H.regular.torch }} ms、{{ H.skew.torch }} ms）。

动手里的 `hg.trace` 记的是行长悬殊的矩阵：torch 这一行从开始到算完 {{ H.trace.span }}，GPU 忙的时间只占 {{ H.trace.busy }}。算的 kernel 是 `csrmvn_adaptive_kernel`，{{ HA.us }} µs，占 GPU 时间的 {{ HA.share }}；它前面还有 Memcpy DtoH、Memcpy HtoD、`__amd_rocclr_fillBufferUnAligned.kd`、Memcpy HtoD。

</RouteBlock>
<RouteBlock route="triton">

**这道题的参考记录**：交成绩那两张表里，规整的矩阵上 copy 要 {{ T.regular.copy }} ms，参考解 {{ T.regular.mine }} ms，「相对 copy」{{ vs(T.regular, 'mine') }}，和拷贝一样快。行长悬殊的矩阵上 copy {{ T.skew.copy }} ms，参考解 {{ T.skew.mine }} ms，「相对 copy」{{ vs(T.skew, 'mine') }}；两张都过了线（★2 要 {{ STAR2 }}，★3 要 {{ STAR3 }}），三颗星。torch 在两个矩阵上只有 {{ vs(T.regular, 'torch') }} 和 {{ vs(T.skew, 'torch') }}（{{ T.regular.torch }} ms、{{ T.skew.torch }} ms）。

动手里的 `hg.trace` 记的是行长悬殊的矩阵：torch 这一行从开始到算完 {{ T.trace.span }}，GPU 忙的时间只占 {{ T.trace.busy }}。算的 kernel 是 `csrmvn_adaptive_kernel`，{{ TA.us }} µs，占 GPU 时间的 {{ TA.share }}；它前面还有 Memcpy DtoH、Memcpy HtoD、`__amd_rocclr_fillBufferUnAligned.kd`、Memcpy HtoD。

</RouteBlock>

还能更快：短行的 $g$ 是按平均行长挑的，行长差得多时，一组里的几行还是长短不齐。CSR-Adaptive 先把行按长短分好块，短行的数整块读进 LDS 再一行行加，读得最整齐；分块要先把整个矩阵扫一遍，只在矩阵不变、要反复乘的时候划算。

<DeepDive title="出处：CSR scalar 和 CSR vector、rocSPARSE 怎么派 lane、CSR-Adaptive">

- Bell、Garland（SC'09，[Implementing sparse matrix-vector multiplication on throughput-oriented processors](https://doi.org/10.1145/1654059.1654078)）3.3 节：一个线程一行（scalar kernel），同一个 warp 的线程各读各的行，读不连续；行长是幂律分布时，一个 warp 的线程多半闲着，等最长的那一行。一个 warp 一行（vector kernel）读得连续，但一行的数要比 warp 的线程多，才用得满。
- rocSPARSE 的 [rocsparse_csrmv_template_stream.cpp](https://github.com/ROCm/rocSPARSE/blob/rocm-6.4.0/library/src/level2/rocsparse_csrmv_template_stream.cpp)（rocm-6.4.0）：按平均每行几个数（$\text{总数} / \text{行数}$）挑 2、4、8、16、32 或 64 个 lane 一行，wave32 的卡最多 32 个；[csrmv_device.h](https://github.com/ROCm/rocSPARSE/blob/rocm-6.4.0/library/src/level2/csrmv_device.h) 的 `csrmvn_general_device`：一组 lane 隔着组的大小读一行，再在组里合，组里最后一个 lane 写 $y$。
- PyTorch 2.9.0 在 ROCm 上算 `A @ x`，走 hipSPARSE 的 SpMV（[SparseBlasImpl.cpp](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp) 的 `addmv_out_sparse_csr`），算法用默认的，每次调用都新建矩阵的描述符，先问缓冲区多大，再直接算。按 rocSPARSE 6.4 的源码：默认算法是 CSR-Adaptive，要先分析一遍矩阵（[rocsparse_spmv.cpp](https://github.com/ROCm/rocSPARSE/blob/rocm-6.4.0/library/src/level2/rocsparse_spmv.cpp)）；hipSPARSE 6.4 的 `hipsparseSpMV` 只调计算那一步，没分析过的矩阵，rocSPARSE 退回上面那种按平均行长派 lane 的算法（[rocsparse_csrmv.cpp](https://github.com/ROCm/rocSPARSE/blob/rocm-6.4.0/library/src/level2/rocsparse_csrmv.cpp)：If csrmv info is not available, call csrmv general），kernel 是 `csrmvn_general_kernel`，尖括号里第二个数是一行派几个 lane。参考机器（PyTorch 2.13.0+rocm10.0.0）上不是这样：`hg.trace` 印出的是 `csrmvn_adaptive_kernel`，前面还有 Memcpy DtoH、Memcpy HtoD、`__amd_rocclr_fillBufferUnAligned.kd`、Memcpy HtoD（具体数值在上面的参考记录里）。你的卡上以 `hg.trace` 印出的名字为准。
- Greathouse、Daga（SC14，[Efficient Sparse Matrix-Vector Multiplication on GPUs using the CSR Storage Format](https://doi.org/10.1109/SC.2014.68)）：AMD 的 CSR-Adaptive。在 CPU 上先把行分块，一块的数放得进一个工作组的 LDS：短行几行一块，整块读进 LDS 再一行行加（CSR-Stream），读得连续；一行放不下的长行单独一块，交给 CSR-Vector。
- 小矩阵是 8 行 16 列的示意，wave 只画了 8 个 lane。

</DeepDive>

</Solution>

## 再练一道

另一道稀疏矩阵向量乘：题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-sparse-matrix-vector-multiplication" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-spmv/hip-rx-9070-xt-2026-12-23">小矩阵是示意；两个大矩阵的行数、「最少要搬约 {{ MB(STENCIL_BYTES) }} MB、{{ MB(SKEW_BYTES) }} MB」按 Notebook 的造法算，行长悬殊的那个按幂律的期望算，Notebook 里印出的是这一次抽到的。题解后面 copy、torch 和参考解在两个矩阵上的耗时，torch 的 <code>hg.trace</code>，来自这道题 HIP 路线的参考记录：在参考机器上照 Notebook 从头跑了一遍，挑战填的是参考解。照第三级提示改对 TODO 拿几颗星，是验证星级时在参考机器上另跑的一遍，没有存进档案馆，页面上只写星级。读 <RichText text="$x$" /> 在 L2 那一段要多少时间，参考记录里没有：正文里写的来自一次单独的测量，链接了原始数据。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-spmv/triton-rx-9070-xt-2026-12-23">这道题 Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战填的是参考解。</EvidenceCard>

---
layout: dungeon
dungeon: dungeon-quantized-matmul
evidence: mixed
description: 量化矩阵乘：x 和 w 每行一个 scale，量化成 INT8；INT8 乘、INT32 加，最后乘一次 scale。RDNA4 有 INT8 的 WMMA，一条和 FP16 的一样算 16 × 16 × 16，峰值却是两倍。在真卡上写一个，和不量化的 torch.mm（FP16）比。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { githubUrl } from '@course/lab.ts'
import ScaleRows from './scenes/ScaleRows.vue'
import { EXERCISE_ID, HERE, NOTEBOOK, QMAX, QUANT_ERRORS, bytesOf, largestSum, speedText } from './quant.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = exerciseById(ID).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR2 = LAB.stars[1].rule.gte
const STAR3 = LAB.stars[2].rule.gte
const GOAL = `$x$、$w$ 都是 ${NOTEBOOK.M} × ${NOTEBOOK.K}，每行一个 scale 量化成 INT8：INT8 乘、INT32 加，最后乘回 scale，七种形状都算对，比不量化的 torch.mm 快。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const MATRIX = stageById('trial-gemm-matrix-cores')
const TILING = stageById('trial-gemm-tiling')
const READ_ISA = stageById('trial-read-isa')
const ROOF = stageById('forge-roofline')
const QMM_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/qmatmul_i8.hip')

// 产品页的峰值（hardware.json）。
const RX = HARDWARE_DEVICES['rx-9070-xt']
const FP16_PEAK = formatParam(RX.params.peakFp16Matrix)
const INT8_PEAK = formatParam(RX.params.peakInt8Matrix)

// 字节按 Notebook 的矩阵算（quant.ts）。
const BYTES = bytesOf()
const MIB = (bytes) => (bytes / 2 ** 20).toFixed(0)
const LARGEST = (largestSum() / 1e4).toFixed(0)

// 实测：这道题的参考记录（quant.ts 的 HERE、QUANT_ERRORS，实验档案馆里这道题的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])
const ERR = QUANT_ERRORS

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '两件事都在 INT8 上。一是有没有符号：IU8 的 WMMA 同一条指令算有符号和无符号，要你说（HIP 版）；当成无符号读，−1 就成了 255。二是 INT32 的和只是 $\\sum q \\cdot r$，还要乘回这一行的 `sa` 和这一列的 `sb`，才是 $y$。',
  location: 'HIP 版：WMMA 那一行的第一个、第三个参数说 $A$、$B$ 有没有符号；写 `c` 的那一行，转成 `_Float16` 之前先乘 `sa[r]`、`sb[col]`。Triton 版：`c = acc.to(tl.float32)` 那一行，`torch.int8` 本来就有符号，只差 scale：`sa` 按行读（`rows`），`sb` 按列读（`cols`）。',
  answer: 'HIP 版：WMMA 写成 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf, acc, false)`，写 `c` 的那一行改成 `c[r * N + col] = (_Float16)((float)acc[e] * sa[r] * sb[col]);`。Triton 版：`sa = tl.load(sa_ptr + rows, mask=rows < M, other=0.0)`，`sb = tl.load(sb_ptr + cols, mask=cols < N, other=0.0)`，`c = acc.to(tl.float32) * sa[:, None] * sb[None, :]`。',
}
</script>

# 量化矩阵乘

量化（quantization）把一行数存成 INT8：scale 取 $\frac{\text{这一行最大的绝对值}}{ {{ QMAX }} }$，每个数除以 scale、四舍五入成 −{{ QMAX }}～{{ QMAX }} 的整数。$y$ 的一个数是 $x$ 的一行和 $w$ 的一行的点积，两边的 scale 在这一项里都是常数，可以提到求和外面：

$$y = s_x \cdot s_w \cdot \sum q \cdot r$$

$q$、$r$ 是两边存下来的整数。INT8 乘、INT32 加，整数运算没有舍入；最后乘一次 scale，写成 FP16。scale 只能沿行变：LLM.int8() 论文给 $x$ 的每一行、$w$ 的每一个输出各一个 scale，算完按两个 scale 的外积还原（[LLM.int8() 论文](https://arxiv.org/abs/2208.07339) 3.1 节）。整个矩阵只用一个 scale 时，大的那一行把 scale 撑大，别的行就分不到几个整数：

<ScaleRows />

INT8 换来的是速度。RDNA4 的 IU8 WMMA（`v_wmma_i32_16x16x16_iu8`）一条和 FP16 的一样算 16 × 16 × 16（ISA 7.12 节表 41），RX 9070 XT 产品页的 INT8 矩阵峰值是 {{ INT8_PEAK }}，FP16 是 {{ FP16_PEAK }}。

题目在实验室 Notebook 里：$x$ 是 {{ NOTEBOOK.M }} 个 token、每个 {{ NOTEBOOK.K }} 维，$w$ 同 `nn.Linear` 的 weight，{{ NOTEBOOK.N }} × {{ NOTEBOOK.K }}，都每行一个 scale。量化以后两个矩阵一共 {{ MIB(BYTES.int8) }} MiB，是 FP16 的一半。写一个 kernel：INT8 乘、INT32 加，最后乘回 scale，和不量化的 `torch.mm`（FP16）比。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：每行一个 scale 和整个矩阵一个 scale 各差多少；scale 提到求和外面以后，整数和有多大、量化带来多少误差。然后补全 `qmm`：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '达到 torch 的六成', '比 torch 快']" note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍：一个 token 的、$K$ 只有 16 的、正好整块的、$M$、$N$ 都不是块的整数倍的、$K$ 有 4096 的都有。
- **和谁比**：`hg.check` 的随机数先量化再交给 `qmm`；参考答案用同样的整数按 FP64 乘，再乘两个 scale，误差同 {{ MATRIX.code }}；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 {{ NOTEBOOK.M }} × {{ NOTEBOOK.K }} 乘 {{ NOTEBOOK.K }} × {{ NOTEBOOK.N }} 上，`hg.compare` 和不量化的 `torch.mm`（FP16）比。
- **看哪里**：「相对 torch」不小于 {{ STAR2 }} 就拿到。

</template>
<template #star3>

- **看哪里**：还是「相对 torch」那一列，不小于 1 就拿到。

</template>
</StarGoals>

TODO 原样不改，七种形状都 ✗：HIP 版两处，WMMA 把 $A$、$B$ 当无符号读，写回时也没乘 scale；Triton 版一处，没乘 scale。改对以后，HIP 版离 ★2 还远：骨架一个 wave 只算 16 × 16，要照 {{ MATRIX.code }} 的办法分块。Triton 版的骨架是 64 × 64 的块、`tl.dot`：参考机器上把 TODO 改对就有 ★2，★3 还要试 `config` 里块的大小、`num_warps` 和 `num_stages`。

<LabCard :hints="HINTS" />

## 题解

<Solution>

INT8 乘、INT32 加，最后乘一次 scale；分块同 {{ MATRIX.code }}：一组算 $C$ 的 128 × 128，读进 LDS 的每一份能给好几条 WMMA 用。

<RouteBlock route="hip">

```cpp
constexpr int BM = 128; constexpr int BN = 128;  // 一组 8 个 wave 算 C 的 128 × 128：每个 wave 32 × 64，2 × 4 条 WMMA
__global__ void qmm(const int8_t* a, const int8_t* b, const float* sa, const float* sb, _Float16* c, int M, int N, int K) {
    typedef int i8x16 __attribute__((vector_size(16)));  // 16 个 INT8：一次读 16 字节
    __shared__ i8x8 as[128][4], bs[128][4];  // K 一圈走 32：A 的 128 行、b 的 128 行，各 32 个 INT8，分 4 份 8 个
    int t = threadIdx.x, i = t % 16, h = t / 16 % 2, w = t / 32, wm = w / 2 * 32, wn = w % 2 * 64;  // 第 w 个 wave 算哪一块
    int row = t / 2, part = t % 2, ra = blockIdx.y * 128 + row, nb = blockIdx.x * 128 + row;  // 搬 A、b 第 row 行的一半
    i32x8 acc[8] = {};
    for (int k0 = 0; k0 < K; k0 += 32) {
        int k = k0 + 16 * part;  // K 是 16 的倍数：这 16 个要么都在界内，要么都出界
        i8x16 va = ra < M && k < K ? *(const i8x16*)(a + ra * K + k) : i8x16{};
        i8x16 vb = nb < N && k < K ? *(const i8x16*)(b + nb * K + k) : i8x16{};
        as[row][2 * part] = i8x8{va[0], va[1]}; as[row][2 * part + 1] = i8x8{va[2], va[3]};  // 前 8 个、后 8 个各一份
        bs[row][2 * part] = i8x8{vb[0], vb[1]}; bs[row][2 * part + 1] = i8x8{vb[2], vb[3]};
        __syncthreads();  // 整组都放好了才能读
        for (int s = 0; s < 2; ++s) {  // 一圈 32 个数：两步，每步 16 个
            i8x8 af[2], bf[4];  // 读 A 的 2 份、B 的 4 份，做 2 × 4 条 WMMA；A、B 都是有符号的
            for (int x = 0; x < 2; ++x) af[x] = as[wm + 16 * x + i][2 * s + h];
            for (int y = 0; y < 4; ++y) bf[y] = bs[wn + 16 * y + i][2 * s + h];
            for (int x = 0; x < 2; ++x) for (int y = 0; y < 4; ++y)
                acc[4 * x + y] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af[x], true, bf[y], acc[4 * x + y], false);
        }
        __syncthreads();  // 整组都算完了，下一圈才能覆盖
    }
    for (int x = 0; x < 2; ++x) for (int y = 0; y < 4; ++y) for (int e = 0; e < 8; ++e) {  // 乘回两个 scale
        int r = blockIdx.y * 128 + wm + 16 * x + 8 * h + e, cc = blockIdx.x * 128 + wn + 16 * y + i;
        if (r < M && cc < N) c[r * N + cc] = (_Float16)((float)acc[4 * x + y][e] * sa[r] * sb[cc]);
    }
}
```

用 `qmatmul_i8` 写法（<a :href="QMM_TEMPLATE">qmatmul_i8.hip</a>）：组数排成 $\lceil N / 128 \rceil \times \lceil M / 128 \rceil$，一组 256 个线程，`config` 写 `{"block": 256}`。$B$ 不用像 {{ MATRIX.code }} 的 `wmma_lds` 那样转过来放：b 本来就是一行一个输出，$B$ 的一列在显存里挨着。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def qmm_kernel(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 C 的 BM 行、BN 列
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.int32)  # INT32 累加：整数相加没有舍入
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(b_ptr + cols[None, :] * K + ks[:, None], mask=(ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc += tl.dot(a, b)  # A、B 是 INT8：编成 IU8 的 WMMA
    sa = tl.load(sa_ptr + rows, mask=rows < M, other=0.0)  # 这一行的 scale
    sb = tl.load(sb_ptr + cols, mask=cols < N, other=0.0)  # 这一列的 scale
    c = acc.to(tl.float32) * sa[:, None] * sb[None, :]  # 最后乘一次
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], c.to(tl.float16), mask=mask)
```

`qmm` 同 Notebook。`config` 从 `BM = BN = 128`、`BK = 64`、`num_warps = 8`、`num_stages = 2` 试起：块大了，读进来的每一份能给更多 WMMA 用。

</RouteBlock>

为什么这样写：

- **有没有符号要说出来。** IU8 的 WMMA 同一条指令算有符号和无符号的 8 位整数：ISA 7.12 节，IU8 借 NEG 位说 $A$、$B$ 有没有符号，0 是无符号。两个 `true` 编出来是 `neg_lo:[1,1,0]`（{{ READ_ISA.code }} 关读汇编的办法）。Triton 的 `torch.int8` 本来就有符号，编出来的 WMMA 自己带着这个标志。
- **scale 在最后乘一次。** 一个和里 $s_x$、$s_w$ 都不变，提到求和外面：循环里只有整数乘加，写回前每个数乘一次。要是 scale 沿 $k$ 变（比如每 128 个数一组），就提不到整个和外面，只能每组合一次（Notebook 的练习 3）。
- **一次读 16 个 INT8。** ISA 7.12.2 节 8 位的排法：$A$ 的第 $i$ 行，lane $i$ 拿第 0～7 个，lane $i + 16$ 拿第 8～15 个，按字节挨着放在 2 个 VGPR 里（`i8x8`）。$K$ 一圈走 32，每个线程一次读一行上连着的 16 个 INT8（16 字节），拆成两份 `i8x8` 放进 LDS，读出来就是 WMMA 要的排法；b 按 $N \times K$ 放（同 `nn.Linear` 的 weight），$B$ 的一列也是这样。$K$ 是 16 的倍数，每一行的开头都是 16 字节的倍数。
- **INT32 装得下。** $K = {{ NOTEBOOK.K }}$ 时，一个和最多 {{ NOTEBOOK.K }} × {{ QMAX }} × {{ QMAX }}，约 {{ LARGEST }} 万；INT32 最大约 21.5 亿，$K$ 超过 13 万多才可能溢出。
- **块大一些。** 同 {{ MATRIX.code }} 的分块：$A$ 的每份给 4 条 WMMA 用，$B$ 的每份给 2 条。同样大的块，INT8 读的字节是 FP16 的一半；一条 IU8 的 WMMA 算的和 FP16 的一样多，峰值是两倍。

量化的代价是误差，换来的是速度。每行一个 scale 时，还原回来最多差这一行最大值的 0.5 / {{ QMAX }}（约 0.39%）：参考记录的动手里，第 0 行、第 7 行都差 {{ ERR.row[0] }}。整个矩阵一个 scale 时，第 0 行差到 {{ ERR.whole[0] }}，第 7 行（整行大 20 倍的那一行）还是 {{ ERR.whole[1] }}；4096 × 4096 的随机矩阵乘出来，量化带来的相对误差是 {{ ERR.relative }}。

<RouteBlock route="hip">

**这道题的参考记录**：动手里，不量化的 `torch.mm`（FP16）要 {{ H.intMm.torch }} ms，`torch._int_mm` {{ H.intMm.int_mm }} ms，速度是它的 {{ vs(H.intMm, 'int_mm') }} 倍。交成绩那张表里，`torch.mm` {{ H.board.torch }} ms，参考解 {{ H.board.mine }} ms，「相对 torch」只有 {{ vs(H.board, 'mine') }}：过了 ★2 要的 {{ STAR2 }}，没到 ★3 要的 {{ STAR3 }}，两颗星。

要拿 ★3，还得更快。参考解 $K$ 一圈走 32 个数，`hg.isa` 数出 WMMA 那一行编成 {{ H.wmma }} 条 `v_wmma_i32_16x16x16_iu8`，可每圈还是两次 `__syncthreads()`：整组读完、放进 LDS 才开始算，算完才读下一圈，读和算没有重叠。用两份 LDS 轮流装（{{ TILING.code }} 的双缓冲），算这一圈的时候下一圈已经在读，每圈只同步一次。

</RouteBlock>
<RouteBlock route="triton">

**这道题的参考记录**：动手里，不量化的 `torch.mm`（FP16）要 {{ T.intMm.torch }} ms，`torch._int_mm` {{ T.intMm.int_mm }} ms，速度是它的 {{ vs(T.intMm, 'int_mm') }} 倍。交成绩那张表里，`torch.mm` {{ T.board.torch }} ms，参考解 {{ T.board.mine }} ms，速度是它的 {{ vs(T.board, 'mine') }} 倍，三颗星；比动手里的 `torch._int_mm` 还慢一些。

</RouteBlock>

两张表的「占峰值算力」都超过 100%，不是算错：峰值是 {{ ROOF.code }} 关的 `hg.peak()` 用 FP32 的 FMA 测的，WMMA 不在里面。$x$ 每一批都要现量化，`quantize` 那几步的时间也要算进去（练习 2）。

<DeepDive title="出处：absmax 量化、按行的 scale、IU8 的 WMMA">

- LLM.int8()（Dettmers 等，[arXiv:2208.07339](https://arxiv.org/abs/2208.07339)）2.1 节：absmax 量化把输入乘上 $\frac{127}{\text{最大绝对值}}$，四舍五入到 [−127, 127]；3.1 节：矩阵乘是一个个独立的内积，给 $X$ 的每一行、$W$ 的每一列各一个 scale，算完按两个 scale 的外积还原。论文还发现大模型的隐状态里会冒出大很多的离群特征，3.2 节把这几维拿出来用 16 位算。
- SmoothQuant（Xiao 等，[arXiv:2211.10438](https://arxiv.org/abs/2211.10438)）第 4 节：把 $x$ 的第 $j$ 个输入通道除以 $s_j$、权重对应的通道乘回 $s_j$，乘积不变；$s_j = \frac{\max(\lvert X_j \rvert)^{\alpha}}{\max(\lvert W_j \rvert)^{1 - \alpha}}$，$\alpha = 0.5$ 对多数模型合适。Notebook 的练习 1 用的就是它。
- RDNA4 指令集手册 7.12 节表 41：`V_WMMA_I32_16X16X16_IU8`，$A$、$B$ 是 16 × 16 的 IU8，$C$、$D$ 是 INT32；IU8、IU4 借 NEG[1:0] 说 $A$、$B$ 有没有符号（0 无符号，1 有符号）。7.12.2 节：8 位的 $A$ 在 wave32 里，第 $k$ 列在 lane `{k[3], 行号}`、第 `k[2]` 个 VGPR 的第 `k[1:0]` 个字节；32 位的 $C$、$D$ 同 FP32。
- 峰值：RX 9070 XT 产品页，INT8 矩阵 {{ INT8_PEAK }}，FP16 矩阵 {{ FP16_PEAK }}。
- 示意的小 $x$ 是 3 行、每行 6 个数。

</DeepDive>

</Solution>

## 再练一道

另一道 INT8 矩阵乘：题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-int8-quantized-matmul" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-quantized-matmul/hip-rx-9070-xt-2026-12-23">小 <RichText text="$x$" /> 是示意；「两个矩阵 {{ MIB(BYTES.int8) }} MiB」「一个和最多约 {{ LARGEST }} 万」按 Notebook 的矩阵算，峰值抄自产品页。题解后面的误差，<code>torch.mm</code>、<code>torch._int_mm</code> 和参考解的耗时，WMMA 那一行编出几条，来自这道题 HIP 路线的参考记录：在参考机器上照 Notebook 从头跑了一遍，挑战填的是参考解。照第三级提示改对 TODO 拿几颗星，是验证星级时在参考机器上另跑的一遍，没有存进档案馆，页面上只写星级。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-quantized-matmul/triton-rx-9070-xt-2026-12-23">这道题 Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战填的是参考解。</EvidenceCard>

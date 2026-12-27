---
layout: dungeon
dungeon: dungeon-implicit-gemm-conv
evidence: mixed
description: 3 × 3 卷积就是一个矩阵乘：输出像素是行，输出通道是列，3 × 3 窗口里的 9 格乘输入通道是求和的那一维。先展开再乘（im2col）要把输入抄 9 遍；implicit GEMM 不展开，搬 A 的一块时按下标现算地址。在真卡上用 WMMA 写一个，和先展开再乘、F.conv2d 比。
---

<script setup>
import { exerciseById, stageById } from '@course/outline.ts'
import { githubUrl } from '@course/lab.ts'
import Im2colWindow from './scenes/Im2colWindow.vue'
import { EXERCISE_ID, HERE, NOTEBOOK, bytesOf, flopsOf, gemmShape, speedText } from './im2col.ts'

const ID = EXERCISE_ID
// 星级标准从大纲的 lab.stars 读：任务卡、LabCard 判星和 Notebook 用的是同一份规则。
const LAB = exerciseById(ID).lab
const STARS = LAB.stars.map((star) => star.text)
const STAR3 = LAB.stars[2].rule.gte
const GOAL = `$x$ 是 ${NOTEBOOK.N} × ${NOTEBOOK.H} × ${NOTEBOOK.W} × ${NOTEBOOK.C}（NHWC），${NOTEBOOK.K} 个 3 × 3 卷积核：不展开，用 WMMA 写一个 3 × 3 卷积，七种形状都算对，比先展开再乘快。`

// 关卡编号由大纲生成（04 第 1 节），正文里提到别的关卡时从大纲取。
const TILING = stageById('trial-gemm-tiling')
const MATRIX = stageById('trial-gemm-matrix-cores')
const BEHIND = stageById('forge-behind-pytorch')
const COUNTERS = stageById('trial-counters-trace')
const CONV_TEMPLATE = githubUrl('notebooks/common/src/hello_gpu/templates/conv3x3_f16.hip')

// 形状和字节按 Notebook 的数据算（im2col.ts）。
const SHAPE = gemmShape()
const BYTES = bytesOf()
const MIB = (bytes) => (bytes / 2 ** 20).toFixed(1)
const GFLOP = (flopsOf() / 1e9).toFixed(1)

// 实测：这道题的参考记录（im2col.ts 的 HERE，实验档案馆里这道题的两条条目）。正文写的倍数都是基线的耗时 ÷ 这一行的。
const H = HERE.hip
const T = HERE.triton
const vs = (table, name, base = 'torch') => speedText(table[base], table[name])
// hg.trace 的 kernel 表按打印的顺序：F.conv2d 先是两个 elementwise，再是 MIOpen 的卷积；先展开再乘是补 0 的两个、抄出 A、矩阵乘。
const kernelsOf = ({ trace }) => {
  const [first, second, miopen] = trace.torch.rows
  const [, , copy, mm] = trace.im2col.rows
  return { first, second, miopen, copy, mm }
}
const HK = kernelsOf(H)
const TK = kernelsOf(T)

// 三级提示：导入的成绩没拿到 ★1 算一次没过（LabCard 下面的提示阶梯）。两条路线的写法都写上，提示里不写行号。
const HINTS = {
  direction: '$A$ 的第 $m$ 行第 $k$ 列，是第 $m$ 个输出像素 $(n, p, q)$ 的 3 × 3 窗口里、第 $(r, s)$ 格的第 $c$ 个通道，也就是输入里的 $x_{n,\\,p+r-1,\\,q+s-1,\\,c}$。现在只认中间那一格（$r = s = 1$），等于 1 × 1 卷积，所以只有 1 × 1 的图碰巧对。别的 8 格也要读，出了图像的放 0。',
  location: 'HIP 版：`af[e]` 那一行。先把 $m$ 拆成 $n = \\lfloor m / (HW) \\rfloor$、$p = \\lfloor m / W \\rfloor \\bmod H$、$q = m \\bmod W$，再算 $\\mathrm{ih} = p + r - 1$、$\\mathrm{iw} = q + s - 1$；`ih`、`iw` 出了图像，或者 $k$ 不小于 $9C$（最后一圈多出来的），都放 0。Triton 版：`inside` 和 `a = tl.load` 那两行，同样的下标，$m$ 的那一份写成 `[:, None]`，$r$、$s$、$c$ 的那一份写成 `[None, :]`，摆成 BM × BK。',
  answer: 'HIP 版：把 `af[e]` 那一行换成三行：`int n = m / (H * W), ih = m / W % H + r - 1, iw = m % W + s - 1;` `bool inside = m < N * H * W && k < 9 * C && ih >= 0 && ih < H && iw >= 0 && iw < W;` `af[e] = inside ? x[((n * H + ih) * W + iw) * C + c] : (_Float16)0;`。Triton 版：`ih = (m // W % H)[:, None] + r[None, :] - 1`，`iw = (m % W)[:, None] + s[None, :] - 1`，`inside = (m[:, None] < N * H * W) & (k[None, :] < 9 * C) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)`，`a = tl.load(x_ptr + (((m // (H * W))[:, None] * H + ih) * W + iw) * C + c[None, :], mask=inside, other=0.0)`。',
}
</script>

# 卷积（implicit GEMM）

3 × 3 卷积是一个矩阵乘。数据按 NHWC 放，同一个像素的 $C$ 个通道在显存里挨着；stride 1，四周补一圈 0，输出和输入一样大：

$$y_{n,p,q,k} = \sum_{r=0}^{2} \sum_{s=0}^{2} \sum_{c=0}^{C-1} x_{n,\,p+r-1,\,q+s-1,\,c} \cdot w_{k,r,s,c}$$

出了图像的 $x$ 当 0。按矩阵乘看，输出像素 $(n, p, q)$ 是行，输出通道 $k$ 是列，$(r, s, c)$ 是求和的那一维，一共 $9C$ 个数。

- 先展开再乘（im2col）：把每个输出像素的 3 × 3 窗口抄成矩阵 $A$ 的一行，再调矩阵库。一个像素落在 9 个窗口里，就被抄 9 遍：$A$ 是 $x$ 的 9 倍大，写一遍、矩阵乘再读一遍。
- implicit GEMM：分块照矩阵乘的来，搬 $A$ 的一块进 [LDS](/handbook/#lds) 时，按下标现算它在 $x$ 里的地址，出了图像的放 0。$A$ 一个数也不写进显存。

cuDNN 的论文写的就是后一种：不在显存里展开，只在片上按需摆出 $A$ 的块（[cuDNN 论文](https://arxiv.org/abs/1410.0759) 3.1 节）。同一张小图，两种取法：

<Im2colWindow />

题目在实验室 Notebook 里：$x$ 是 {{ NOTEBOOK.N }} × {{ NOTEBOOK.H }} × {{ NOTEBOOK.W }} × {{ NOTEBOOK.C }}（FP16，{{ MIB(BYTES.x) }} MiB），{{ NOTEBOOK.K }} 个 3 × 3 × {{ NOTEBOOK.C }} 的卷积核，大小取 ResNet-50 第一组的 3 × 3 卷积（[ResNet 论文](https://arxiv.org/abs/1512.03385) 表 1）。按矩阵乘看，$M = {{ SHAPE.M }}$，$N = {{ SHAPE.N }}$，$K = {{ SHAPE.K }}$，一共约 {{ GFLOP }} GFLOP；展开的 $A$ 有 {{ MIB(BYTES.a) }} MiB。写一个不展开的卷积：[分块](/handbook/#tiling)同 {{ MATRIX.code }} 的矩阵乘，用 [WMMA](/handbook/#wmma) 算 FP16。

<Mission :stage="ID" :goal="GOAL" :stars="STARS" />

## 挑战

挑战在实验室 Notebook 里做。先在「动手」里看两件事：先展开再乘和 `F.conv2d` 算的一样；展开那一步启动了哪几个 kernel（{{ BEHIND.code }} 的 `hg.trace`），多花了多少时间。然后补全 `conv`：

<StarGoals :stage="ID" :stars="STARS" :heads="['算对', '比先展开再乘快', '有 torch 一半的速度']" unordered note="没过不扣分：导入的成绩没拿到第 1 颗星算一次没过，没过 2 次给方向，4 次给位置，6 次可以看答案。">
<template #star1>

- **怎么查**：七种形状各校验一遍：1 × 1 的图、只有 3 个通道的（第一层的 RGB）、只有一行的、正好整块的、哪一维都不是块的整数倍的、通道多的都有。参考答案是 `F.conv2d` 按 FP64 算，误差放宽到 `atol = 1e-2`、`rtol = 2e-3`，同 {{ MATRIX.code }}；还查有没有写到输出外面。

</template>
<template #star2>

- **怎么比**：在 Notebook 那批数据上，`hg.compare` 和先展开再乘（im2col + `torch.mm`）、`F.conv2d` 比。
- **看哪里**：比 im2col 快就拿到。

</template>
<template #star3>

- **看哪里**：「相对 torch」不小于 {{ STAR3 }} 就拿到。

</template>
</StarGoals>

原本的 TODO 只读窗口中间那一格，等于 1 × 1 卷积，只有 1 × 1 的两种图碰巧对。改对以后，HIP 版离 ★2 还远：骨架一个 wave 只算 16 × 16，要照 {{ MATRIX.code }} 的办法分块。Triton 版的骨架本来就是 64 × 64 的块、4 个 wave，`tl.dot` 编成 WMMA：参考机器上把 TODO 改对，就有 ★2、★3。

<LabCard :hints="HINTS" />

## 题解

<Solution>

搬 $A$ 的一块进 LDS 时现算地址，别的同 {{ MATRIX.code }} 的分块矩阵乘：一组 4 个 wave 算 64 个输出像素 × 64 个输出通道，每个 wave 算 32 × 32，也就是 2 × 2 条 WMMA。

<RouteBlock route="hip">

```cpp
constexpr int BM = 64; constexpr int BN = 64;  // 一组 4 个 wave：64 个输出像素 × 64 个输出通道，每个 wave 算 32 × 32
__global__ void conv(const _Float16* x, const _Float16* w, _Float16* y, int N, int H, int W, int C, int K) {
    __shared__ half8 as[64][2], bs[64][2];  // 一圈：A 的 64 行、B 的 64 列（转过来放），各 16 个通道
    int t = threadIdx.x, i = t % 16, h = t / 16 % 2, wm = t / 64 * 32, wn = t / 32 % 2 * 32;
    int m = blockIdx.y * 64 + t / 2, n = m / (H * W), p = m / W % H, q = m % W;  // 这个线程搬第 m 个输出像素：只拆一次
    int ko = blockIdx.x * 64 + t % 64, ca = 8 * (t % 2), cb = 8 * (t / 64);  // 和第 ko 个卷积核
    bool vec = C % 8 == 0;  // 8 个通道一次读 16 字节：地址要是 16 字节的倍数
    float8 acc[4] = {};
    for (int r = 0; r < 3; ++r)
        for (int s = 0; s < 3; ++s) {  // 9 格放在外层：一格里的 C 个通道在 x 里挨着，循环里没有除法
            int ih = p + r - 1, iw = q + s - 1;
            bool inside = m < N * H * W && ih >= 0 && ih < H && iw >= 0 && iw < W;  // 出了图像的补 0
            const _Float16* xa = x + (inside ? ((n * H + ih) * W + iw) * C : 0);  // 这一格的像素
            const _Float16* wb = w + (ko < K ? (ko * 9 + r * 3 + s) * C : 0);  // 第 ko 个卷积核的第 (r, s) 格
            for (int c0 = 0; c0 < C; c0 += 16) {  // 一圈走 16 个通道
                half8 va = {}, vb = {};
                if (vec) {
                    if (inside && c0 + ca < C) va = *(const half8*)(xa + c0 + ca);
                    if (ko < K && c0 + cb < C) vb = *(const half8*)(wb + c0 + cb);
                } else {
                    for (int e = 0; e < 8; ++e) {
                        if (inside && c0 + ca + e < C) va[e] = xa[c0 + ca + e];
                        if (ko < K && c0 + cb + e < C) vb[e] = wb[c0 + cb + e];
                    }
                }
                as[t / 2][t % 2] = va; bs[t % 64][t / 64] = vb;
                __syncthreads();  // 整组都放好了才能读
                for (int j = 0; j < 4; ++j)  // 读 A 的 2 份、B 的 2 份，做 2 × 2 条 WMMA：每份用 2 次
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as[wm + j / 2 * 16 + i][h], bs[wn + j % 2 * 16 + i][h], acc[j]);
                __syncthreads();  // 整组都算完了，下一圈才能覆盖
            }
        }
    for (int e = 0; e < 32; ++e) {  // D 的一列上 8 个数：第 e / 8 块的第 e % 8 个
        int mm = blockIdx.y * 64 + wm + e / 16 * 16 + 8 * h + e % 8, kk = blockIdx.x * 64 + wn + e / 8 % 2 * 16 + i;
        if (mm < N * H * W && kk < K) y[mm * K + kk] = acc[e / 8][e % 8];
    }
}
```

用 `conv3x3_f16` 写法（<a :href="CONV_TEMPLATE">conv3x3_f16.hip</a>）：组数排成 $\lceil K / 64 \rceil \times \lceil N H W / 64 \rceil$，一组 128 个线程，`config` 写 `{"block": 128}`。每个线程搬 $A$ 的一行（一个输出像素）的 8 个通道、$B$ 的一列（一个卷积核）的 8 个通道，同 {{ MATRIX.code }} 的 `wmma_lds`。

</RouteBlock>
<RouteBlock route="triton">

```python
@triton.jit
def conv_kernel(x_ptr, w_ptr, y_ptr, N, H, W, C, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 BM 个输出像素
    ko = tl.program_id(1) * BN + tl.arange(0, BN)  # 和 BN 个输出通道
    n, p, q = m // (H * W), m // W % H, m % W  # 输出像素只拆一次
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for r in tl.static_range(3):
        for s in tl.static_range(3):  # 9 格在编译时展开：一格里的 C 个通道在 x 里挨着
            ih, iw = p + r - 1, q + s - 1
            inside = (m < N * H * W) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)  # 出了图像的补 0
            pixel = ((n * H + ih) * W + iw) * C  # 这一格的像素从 x 的哪里开始
            for c0 in range(0, C, BK):
                c = c0 + tl.arange(0, BK)
                a = tl.load(x_ptr + pixel[:, None] + c[None, :], mask=inside[:, None] & (c[None, :] < C), other=0.0)
                b = tl.load(w_ptr + (ko[None, :] * 9 + r * 3 + s) * C + c[:, None],
                            mask=(c[:, None] < C) & (ko[None, :] < K), other=0.0)
                acc += tl.dot(a, b)
    mask = (m[:, None] < N * H * W) & (ko[None, :] < K)
    tl.store(y_ptr + m[:, None] * K + ko[None, :], acc.to(tl.float16), mask=mask)
```

`conv` 同 Notebook，一个 program 算 $\mathrm{BM} \times \mathrm{BN}$。`config` 先从 `BM = 128`、`BN = 64`、`BK = 32`、`num_warps = 4`、`num_stages = 2` 试起：9 格在编译时展开，每一格的通道走一个循环。

</RouteBlock>

为什么这样写：

- **下标只拆一次。** 一个线程在整个循环里搬的都是同一个输出像素：$m$ 拆成 $n$、$p$、$q$ 放在循环外面。9 格放外层、通道放内层，循环里就没有除法和取余。原本的 TODO 每读一个数都要算 $\lfloor k / (3C) \rfloor$、$\lfloor k / C \rfloor \bmod 3$、$k \bmod C$；RDNA4 没有整数除法指令，hipcc 为 gfx1201 编一次除以变量的除法，是一条浮点倒数再加十几条整数指令。cuDNN 论文专门写了这件事：除以启动时就定下的数，换成乘法和移位。
- **一格里的通道在 $x$ 里挨着。** NHWC 下，一个像素的 $C$ 个通道连在一起：同一格的 8 个通道一次读 16 字节，同 {{ MATRIX.code }} 读 $A$ 的一行。只有 $C$ 是 8 的倍数时才这样读，地址要是 16 字节的倍数；CUTLASS 的文档也推荐 NHWC、通道数是 32 的倍数，为的就是这种 128 位的读。
- **补的 0 不读。** 出了图像的格子直接放 0，不碰 $x$。WMMA 要整个 wave 一起做（ISA 16.10 节先把 EXEC 设成全 1），出界的 lane 不能提前 `return`，同 {{ MATRIX.code }} 的挑战。
- **每份数据进好几条 WMMA。** 同 {{ MATRIX.code }}：读进 LDS 的一份 $A$、一份 $B$ 各给 2 个 wave 用，每个 wave 读 2 份 $A$、2 份 $B$ 做 4 条 WMMA。卷积还多一层复用：一个像素落在 9 个输出像素的窗口里，相邻的窗口重叠，这些重复的读多半落在缓存里，不用再从显存搬；落了多少还没有量到：参考机器在 auto 功耗模式下，L2 命中、未命中的计数器（`GL2C_HIT`、`GL2C_MISS`）读出来都是 0（2026-12-23 试过），要有管理员权限切到 profile_standard 才行，做法见 {{ COUNTERS.code }}。

先展开再乘慢在哪：按算法数，im2col 要把 $A$（{{ MIB(BYTES.a) }} MiB）写一遍、矩阵乘再读一遍，$x$、$w$、$y$ 加起来才 {{ MIB(BYTES.x + BYTES.w + BYTES.y) }} MiB。`F.conv2d` 交给 MIOpen 挑算法。

<RouteBlock route="hip">

**这道题的参考记录**：交成绩那张表里，`F.conv2d` 要 {{ H.board.torch }} ms，先展开再乘 {{ H.board.im2col }} ms，参考解 {{ H.board.mine }} ms。参考解的速度是先展开再乘的 {{ vs(H.board, 'mine', 'im2col') }} 倍，「相对 torch」{{ vs(H.board, 'mine') }}，过了 ★3 要的 {{ STAR3 }}，三颗星。

「动手」里的 `hg.trace`：先展开再乘启动了 {{ H.trace.im2col.rows.length }} 个 kernel，抄出 $A$ 的那一个（`aten::reshape`）就要 {{ HK.copy.us }} µs，占这一行 GPU 时间的 {{ HK.copy.share }}，比矩阵乘（{{ HK.mm.us }} µs，{{ HK.mm.share }}）还久。`F.conv2d` 启动了 {{ H.trace.torch.rows.length }} 个：MIOpen 的卷积 `miopenSp3AsmConvFury_v4_6_0_gfx12_1536v…` {{ HK.miopen.us }} µs，占 {{ HK.miopen.share }}；它前面还有两个 `elementwise_kernel_manual_unroll`，{{ HK.first.us }} µs（{{ HK.first.share }}）和 {{ HK.second.us }} µs（{{ HK.second.share }}）。

</RouteBlock>
<RouteBlock route="triton">

**这道题的参考记录**：交成绩那张表里，`F.conv2d` 要 {{ T.board.torch }} ms，先展开再乘 {{ T.board.im2col }} ms，参考解 {{ T.board.mine }} ms。参考解的速度是 `F.conv2d` 的 {{ vs(T.board, 'mine') }} 倍，先展开再乘的 {{ vs(T.board, 'mine', 'im2col') }} 倍，三颗星。

「动手」里的 `hg.trace`：先展开再乘启动了 {{ T.trace.im2col.rows.length }} 个 kernel，抄出 $A$ 的那一个（`aten::reshape`）就要 {{ TK.copy.us }} µs，占这一行 GPU 时间的 {{ TK.copy.share }}，比矩阵乘（{{ TK.mm.us }} µs，{{ TK.mm.share }}）还久。`F.conv2d` 启动了 {{ T.trace.torch.rows.length }} 个：MIOpen 的卷积 `miopenSp3AsmConvFury_v4_6_0_gfx12_1536v…` {{ TK.miopen.us }} µs，占 {{ TK.miopen.share }}；它前面还有两个 `elementwise_kernel_manual_unroll`，{{ TK.first.us }} µs（{{ TK.first.share }}）和 {{ TK.second.us }} µs（{{ TK.second.share }}）。

</RouteBlock>

`hg.trace` 的 kernel 表只是记下的其中一遍（从开始到算完用时排在中间的那一遍）：这一遍 `F.conv2d` 的 GPU 时间比同一个单元里 `hg.compare` 的中位数长。快慢以 `hg.compare` 为准，trace 只用来看每个 kernel 占多少。

HIP 版还能更快：一圈只走 16 个通道，每圈两次 `__syncthreads()`，一个 wave 只做 4 条 WMMA。一圈走 32 或 64 个通道，或者用两份 LDS 轮流装（{{ TILING.code }} 的双缓冲），同步的次数就少了。

<DeepDive title="出处：im2col、implicit GEMM、MIOpen 接收 NHWC">

- cuDNN 论文（Chetlur 等，[arXiv:1410.0759](https://arxiv.org/abs/1410.0759)）第 3 节：卷积可以展开成矩阵乘，展开的矩阵最多把输入抄 $RS$ 遍，要写一遍、读一遍，算术强度也跟着降了；3.1 节：cuDNN 不在显存里展开，只在片上按需摆出矩阵的块，多出来的是下标运算，除以启动时定下的数用乘法和移位代替。
- CUTLASS 的文档（[Implicit GEMM Convolution](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md)）：$x$ 按 NHWC、$w$ 按 KRSC 放；从显存搬进 shared memory 时现算指针和掩码；照公式现算的取模太费，要预先算好指针的增量；推荐张量 128 位对齐、通道数是 32 的倍数。
- PyTorch 2.9.0 的 `ConvUtils.h`（[miopen_conv_suggest_memory_format](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/ConvUtils.h)）：MIOpen 3.5（ROCm 7.0）以上，channels_last 的输入默认按 NHWC 交给 MIOpen，环境变量 `PYTORCH_MIOPEN_SUGGEST_NHWC` 可以改；同一个版本的 `Convolution.cpp` 只把 FP32、FP16、BF16 交给 MIOpen，FP64 的参考答案走 PyTorch 自己的实现。参考机器（PyTorch 2.13.0+rocm10.0.0）的 `hg.trace` 里，MIOpen 的卷积前面还有两个 `elementwise_kernel_manual_unroll`（数在上面的参考记录里）；它们做的是哪一步、换没换放法，没有查。
- ResNet 论文（He 等，[arXiv:1512.03385](https://arxiv.org/abs/1512.03385)）表 1：50 层的 conv2_x 里，3 × 3 卷积 64 个通道进、64 个通道出，输出 56 × 56。
- 小图是一张 4 × 4、一个通道的示意。

</DeepDive>

</Solution>

## 再练一道

另一道卷积：题面在原站看，这里只放链接。

<ExternalProblem id="leetgpu-2d-convolution" />

<EvidenceCard kind="mixed" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-implicit-gemm-conv/hip-rx-9070-xt-2026-12-23">小图是示意；<RichText text="「$A$" /> 有 {{ MIB(BYTES.a) }} MiB，是 <RichText text="$x$" /> 的 9 倍」「约 {{ GFLOP }} GFLOP」按 Notebook 的形状算，不是硬件计数器的读数。题解后面的耗时（<code>F.conv2d</code>、先展开再乘、参考解）和 <code>hg.trace</code> 的 kernel 表，来自这道题 HIP 路线的参考记录：在参考机器上照 Notebook 从头跑了一遍，挑战填的是参考解。照第三级提示改对 TODO 拿几颗星，是验证星级时在参考机器上另跑的一遍，没有存进档案馆，页面上只写星级。重复的读落在缓存里多少，参考记录没有量。</EvidenceCard>

<EvidenceCard kind="measured" hardware="AMD Radeon RX 9070 XT" software="ROCm 10.0.0 · PyTorch 2.13.0+rocm10.0.0 · Triton 3.8.0+git4cff872c.rocm10.0.0" date="2026-12-23" entry="dungeon-implicit-gemm-conv/triton-rx-9070-xt-2026-12-23">这道题 Triton 路线的参考记录：同一台机器、同一天，照 Triton 版 Notebook 从头跑了一遍，挑战填的是参考解。</EvidenceCard>

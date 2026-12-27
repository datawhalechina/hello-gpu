# 副本：卷积（implicit GEMM）（实验室）

<!-- lab:header -->

## 准备

两条路线都用矩阵指令 WMMA 算 FP16，同 3-8：HIP 版用 intrinsic，Triton 版写 `tl.dot`。先跑一键检查，再打一张 GPU 卡片。

```python
import torch
import torch.nn.functional as F
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
card = hg.device_card()
```

```python route=triton
import triton
import triton.language as tl
```

看输出里两处。前三项都是 ✓ 才能做实验；再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的架构要是 gfx12 开头（RX 9070 XT 是 gfx1201），wave 大小是 32：HIP 版的 WMMA 写法同 3-8，只有 gfx12 有。

## 动手

3 × 3 卷积，stride 1，四周补一圈 0：输出和输入一样大。两段：先在 torch 里把卷积写成「先展开、再乘」，核对它和 `F.conv2d` 算的一样；再看展开那一步多花了多少时间。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/implicit-gemm-conv/)。

### 卷积就是矩阵乘

数据按 NHWC 放：`x[n][h][w][c]`，同一个像素的 $C$ 个通道在显存里挨着；卷积核 `w[k][r][s][c]` 也把通道放在最后。大小取 ResNet-50 第一组的 3 × 3 卷积：56 × 56 的图，64 个通道进、64 个通道出，一批 64 张。`F.conv2d` 认的维度顺序是 $(N, C, H, W)$：`permute` 只换维度的顺序，数不动（PyTorch 叫 channels_last）。

```python
x = torch.randn(64, 56, 56, 64, device="cuda").half()  # NHWC：64 张图，56 × 56，64 个通道
w = torch.randn(64, 3, 3, 64, device="cuda").half()  # 64 个卷积核，每个 3 × 3 × 64：w[k][r][s][c]
xc, wc = x.permute(0, 3, 1, 2), w.permute(0, 3, 1, 2)  # 同样的数，换成 F.conv2d 认的维度顺序
y = F.conv2d(xc, wc, padding=1).permute(0, 2, 3, 1)  # 结果也按 NHWC 看：64 × 56 × 56 × 64
```

先展开：$A$ 的第 $m$ 行是第 $m$ 个输出像素的 3 × 3 窗口，按 $(r, s, c)$ 排，一行 $9C$ 个数；$B$ 的第 $k$ 列是第 $k$ 个卷积核。

```python
def im2col(x):  # 先展开：返回 (N·H·W) × 9C 的 A
    n, h, wd, c = x.shape
    win = F.pad(x, (0, 0, 1, 1, 1, 1)).unfold(1, 3, 1).unfold(2, 3, 1)  # 补一圈 0 再取窗口：(N, H, W, C, 3, 3) 的视图
    return win.permute(0, 1, 2, 4, 5, 3).reshape(n * h * wd, 9 * c)  # 换成 (r, s, c) 的顺序：这一步才真的抄出来

A = im2col(x)
B = w.reshape(64, -1).t()  # w 的第 k 行（3 × 3 × 64 个数）就是 B 的第 k 列
print("A：", tuple(A.shape), "，是 x 的", A.numel() // x.numel(), "倍")
print("A @ B 和 F.conv2d 最多差：", (A @ B - y.reshape(-1, 64)).abs().max().item(), "，结果最大到", y.abs().max().item())
```

看输出：$A$ 是 $x$ 的 9 倍，每个像素被抄进了 9 个窗口（图边上的像素少几个）。和结果的大小比，两种算法差得很少：算的是同一件事，只是算法和加的顺序不同。

### 展开要多搬多少

$A$ 有 220.5 MiB，$x$ 只有 24.5 MiB。先展开再乘，要多写一遍 $A$、矩阵乘再读一遍 $A$。先用 2-5 的 `hg.trace` 看两种算法各启动了哪些 kernel，再计时。

```python
im2col_mm = lambda: im2col(x) @ B  # 先展开、再乘
seen = hg.trace({"torch": lambda: F.conv2d(xc, wc, padding=1), "im2col": im2col_mm}, plot=False)
flops = 2 * A.shape[0] * 64 * A.shape[1]  # 按矩阵乘数：M × N × K 次乘加，每次 2 个浮点运算
board = hg.compare({"torch": lambda: F.conv2d(xc, wc, padding=1), "im2col": im2col_mm}, flops=flops)
```

看两处。trace 里 im2col 那一行有好几个 kernel：补 0（`aten::pad`），把窗口抄成 $A$（`aten::reshape`），最后一个才是矩阵乘；对一对每个 kernel 在 GPU 上跑了多久，抄的那几个占了多少。torch 那一行，名字以 miopen 开头的那个是 MIOpen 的卷积；参考机器上它前面还有两个 PyTorch 的 elementwise kernel，看看它们占了多少时间。再看表里「相对 torch」那一列：先展开再乘，比 torch 慢了多少？

## 挑战

不展开 $A$，写一个 3 × 3 卷积：分块和 3-8 的矩阵乘一样，搬 $A$ 的时候按下标现算地址。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/implicit-gemm-conv/)的任务卡上。

### 不展开，现算地址

按矩阵乘看：输出像素 $m$ 是行，按 $n$、$p$、$q$ 的顺序数（同 NHWC）；输出通道 $k$ 是列；求和的下标是 $(r, s, c)$，一共 $9C$ 个。$A$ 的第 $m$ 行第 $(r, s, c)$ 列就是输入里的 `x[n][p + r - 1][q + s - 1][c]`，出了图像的是补的 0。$B$ 的第 $k$ 列就是 `w` 的第 $k$ 行。

HIP 版用 `--preset conv3x3_f16`：同 3-8 的 `matmul_f16`，只是两个输入换成 $x$、$w$，kernel 是 `kernel(x, w, y, N, H, W, C, K)`，组数按 `BM`（一组几个输出像素）、`BN`（几个输出通道）排成 $\lceil K / \mathrm{BN} \rceil \times \lceil N H W / \mathrm{BM} \rceil$。骨架是一个 wave 算 16 个输出像素 × 16 个输出通道，每个数都查越界，同 3-8 挑战的骨架。Triton 版一个 program 算一块 $\mathrm{BM} \times \mathrm{BN}$，`tl.dot` 编成 WMMA。

改标了 TODO 的地方：现在只读中间那一格（$r = s = 1$），等于 1 × 1 卷积。要读 3 × 3 窗口里的每一格，出了图像的放 0。

```hip route=hip conv --preset conv3x3_f16 --entry conv
constexpr int BM = 16; constexpr int BN = 16;  // 一组一个 wave：16 个输出像素 × 16 个输出通道
__global__ void conv(const _Float16* x, const _Float16* w, _Float16* y, int N, int H, int W, int C, int K) {
    int lane = threadIdx.x, i = lane % 16, h = lane / 16, m = blockIdx.y * 16 + i, ko = blockIdx.x * 16 + i; float8 acc = {};
    for (int k0 = 0; k0 < 9 * C; k0 += 16) {  // 求和的下标 k = (r * 3 + s) * C + c：9 格、每格 C 个通道
        half8 af, bf;
        for (int e = 0, k = k0 + 8 * h; e < 8; ++e, ++k) {
            int r = k / (3 * C), s = k / C % 3, c = k % C;  // A 的第 m 行第 k 列：第 (r, s) 格的第 c 个通道
            af[e] = m < N * H * W && r == 1 && s == 1 ? x[m * C + c] : (_Float16)0;  // TODO：现在只读中间那一格
            bf[e] = ko < K && k < 9 * C ? w[ko * 9 * C + k] : (_Float16)0;  // w 的第 ko 行就是 B 的第 ko 列
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
    }
    for (int e = 0, mm = blockIdx.y * 16 + 8 * h; e < 8; ++e, ++mm) if (mm < N * H * W && ko < K) y[mm * K + ko] = acc[e];
}
```

```python route=hip
config = {"block": 32}  # 一组几个线程：kernel 改成一组几个 wave，这里跟着改；校验和比较都用它
```

```python route=triton
@triton.jit
def conv_kernel(x_ptr, w_ptr, y_ptr, N, H, W, C, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 BM 个输出像素（按 n、p、q 的顺序数）
    ko = tl.program_id(1) * BN + tl.arange(0, BN)  # 和 BN 个输出通道
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, 9 * C, BK):  # 求和的下标 k = (r * 3 + s) * C + c：9 格、每格 C 个通道
        k = k0 + tl.arange(0, BK)
        r, s, c = k // (3 * C), k // C % 3, k % C  # A 的第 m 行第 k 列：第 (r, s) 格的第 c 个通道
        inside = (m[:, None] < N * H * W) & (r[None, :] == 1) & (s[None, :] == 1)  # TODO：现在只读中间那一格
        a = tl.load(x_ptr + m[:, None] * C + c[None, :], mask=inside, other=0.0)
        b = tl.load(w_ptr + ko[None, :] * 9 * C + k[:, None], mask=(k[:, None] < 9 * C) & (ko[None, :] < K), other=0.0)
        acc += tl.dot(a, b)  # w 的第 ko 行就是 B 的第 ko 列
    mask = (m[:, None] < N * H * W) & (ko[None, :] < K)
    tl.store(y_ptr + m[:, None] * K + ko[None, :], acc.to(tl.float16), mask=mask)
```

```python route=triton
def conv(x, w, out=None, BM=64, BN=64, BK=32, num_warps=4, num_stages=1):  # 调用方式同 HIP 版：conv(x, w, out=out)
    N, H, W, C = x.shape
    K = w.shape[0]
    out = torch.empty(N, H, W, K, device=x.device, dtype=torch.float16) if out is None else out
    grid = (triton.cdiv(N * H * W, BM), triton.cdiv(K, BN))  # 一个 program 一块：BM 个输出像素 × BN 个输出通道
    conv_kernel[grid](x, w, out, N, H, W, C, K, BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
    return out

config = {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4}  # 换配置就改这里：块的边都要是 2 的幂，至少 16
```

两个版本的调用一样：`conv(x, w, out=out)`。用七种形状校验：图只有 1 × 1 的、通道只有 3 个的（第一层的 RGB）、图只有一行的、正好整块的、哪一维都不是块的整数倍的、通道多的都有。参考答案是 `F.conv2d` 按 FP64 算，再存成 FP16；误差同 3-8，`atol = 1e-2`、`rtol = 2e-3`。`guard=True` 还查有没有写到输出外面。

```python
shapes = [[(1, 1, 1, 1), (1, 3, 3, 1)], [(2, 1, 1, 70), (33, 3, 3, 70)], [(1, 5, 7, 3), (8, 3, 3, 3)],
          [(1, 1, 300, 32), (64, 3, 3, 32)], [(2, 8, 8, 16), (16, 3, 3, 16)], [(3, 17, 13, 24), (40, 3, 3, 24)],
          [(4, 28, 28, 128), (96, 3, 3, 128)]]  # 每一种：x（N, H, W, C）、w（K, 3, 3, C）的形状

def reference(x, w):  # 参考答案：F.conv2d 按 FP64 算，换回 NHWC，存成 FP16
    out = F.conv2d(x.permute(0, 3, 1, 2).double(), w.permute(0, 3, 1, 2).double(), padding=1)
    return out.permute(0, 2, 3, 1).contiguous().half()

checks = hg.check(lambda x, w, out: conv(x, w, out=out, **config), reference, shapes, dtype=torch.float16,
                  atol=1e-2, rtol=2e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时只有前两种是 ✓：图只有 1 × 1，周围 8 格全是补的 0，只读中间那一格碰巧就对。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 用动手里的 $x$、$w$：和先展开再乘（`im2col`）比，和 `F.conv2d` 比。三行做的乘加一样多，算力都按 `flops` 算。

```python route=hip
out = torch.empty(64, 56, 56, 64, device="cuda", dtype=torch.float16)  # 结果按 NHWC：64 个输出通道
board = hg.compare({"torch": lambda: F.conv2d(xc, wc, padding=1), "im2col": im2col_mm,
                    "mine": conv.prepare(x, w, out=out, **config)}, flops=flops)
metrics = board.metrics("mine")
```

```python route=triton
out = torch.empty(64, 56, 56, 64, device="cuda", dtype=torch.float16)  # 结果按 NHWC：64 个输出通道
board = hg.compare({"torch": lambda: F.conv2d(xc, wc, padding=1), "im2col": im2col_mm,
                    "mine": lambda: conv(x, w, out=out, **config)}, flops=flops)
metrics = board.metrics("mine")
```

看 mine 那一行：耗时比 im2col 短，才有 ★2；「相对 torch」不小于 0.5，才有 ★3。HIP 版 TODO 改好的骨架离这两颗星还远：一个 wave 只算 16 × 16，每读一个数都要做几次整数除法。照 3-8 的办法改：一组几个 wave、经过 LDS，让读进来的每一份进好几条 WMMA；把 9 格放在外层循环，格里的通道放在内层，除法就挪出了循环；通道数是 8 的倍数时，一次读 16 字节；改了一组的线程数，把 `config` 的 block 跟着改。Triton 版的骨架本来就是 64 × 64 的块、`tl.dot` 编成 WMMA，参考机器上把 TODO 改对就有这两颗星；还想更快，先试 `config` 里块的大小和 `num_warps`。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 1 × 1 卷积就是矩阵乘：TODO 原样的 kernel 只读中间那一格，算的正是一个 1 × 1 卷积（卷积核取 `w[:, 1, 1, :]`）。和 `x.reshape(-1, 64) @ w[:, 1, 1, :].t()` 比一比结果和速度：1 × 1 卷积不用展开，$x$ 本身就是 $A$。
2. 第一层只有 3 个通道（RGB）：取一批 64 张 224 × 224 × 3 的图、64 个卷积核。9 格放在外层时，每格只有 3 个通道，一圈 16 个数里 13 个是补的 0；骨架那样把 $k = (r, s, c)$ 摊平，27 个数只要两圈。两种循环各做多少条 WMMA？各量一次。
3. 换成 NCHW：`F.conv2d(x.permute(0, 3, 1, 2).contiguous(), w.permute(0, 3, 1, 2).contiguous(), padding=1)`，数一样，只是在显存里按 $(N, C, H, W)$ 放。照 PyTorch 2.9 的源码，channels_last 的输入在 MIOpen 3.5（ROCm 7.0）以上按 NHWC 交给 MIOpen。用 `hg.trace` 看两种放法启动的 kernel 一样吗，再比耗时。

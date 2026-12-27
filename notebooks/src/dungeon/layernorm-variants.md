# 副本：LayerNorm 变体（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查，再打一张 GPU 卡片：后面要用到 wave 大小。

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

看输出里两处。前三项都是 ✓ 才能做实验；再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 wave 大小，是一起行动的一队有几个线程。

## 动手

LayerNorm 一行算一组均值和方差。分组归一化（GroupNorm）把一行切成几段，每段各算一组，再乘每列的 $w$、加每列的 $b$。两段：先用 torch 看几种 Norm 怎么对上，再看 `F.group_norm` 在 GPU 上分几趟算。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/layernorm-variants/)。

### 一行切成几段

数据同 2-10：16384 行，每行 4096 个数。每 128 列一段，一行 32 段。

```python
x = torch.randn(16384, 4096, device="cuda")  # 同 2-10：2²⁶ 个 FP32 数，256 MiB
w, b = torch.randn(4096, device="cuda"), torch.randn(4096, device="cuda")  # 每列一个 w、一个 b
eps = 1e-5
y = F.group_norm(x, 32, w, b, eps)  # 切成 32 段：每段 128 个数各算一组均值和方差
by_seg = F.layer_norm(x.view(16384, 32, 128), (128,), eps=eps).view_as(x) * w + b  # 每段做一次 LayerNorm
print(torch.allclose(y, by_seg, atol=1e-4))
print(torch.allclose(F.group_norm(x, 1, w, b, eps), F.layer_norm(x, (4096,), w, b, eps), atol=1e-4))  # 只切一段
```

看输出：两个 True。GroupNorm 就是每段各做一次不带 $w$、$b$ 的 LayerNorm，再按列乘 $w$、加 $b$；只切一段，它就是 LayerNorm。

### torch 分几趟算

`F.group_norm` 和 `F.layer_norm` 最少要搬的字节一样多：$x$、$w$、$b$ 各读一遍，结果写一遍。先用 2-5 的 `hg.trace` 看各启动几个 kernel，再比耗时。

```python
seen = hg.trace({"group_norm": lambda: F.group_norm(x, 32, w, b, eps),
                 "layer_norm": lambda: F.layer_norm(x, (4096,), w, b, eps)}, plot=False)
least = 4 * (2 * x.numel() + 2 * 4096)  # 最少要搬：x、w、b 各读一遍，结果写一遍
hg.compare({"layer_norm": lambda: F.layer_norm(x, (4096,), w, b, eps),
            "group_norm": lambda: F.group_norm(x, 32, w, b, eps)}, bytes_moved=least)
```

看输出。照 PyTorch 2.9 的源码，`F.group_norm` 在 GPU 上是两个 kernel：第一个读 $x$，算出每段的均值和 rstd（$1 / \sqrt{\sigma^2 + \varepsilon}$）；第二个再把 $x$ 读一遍，写出结果。`F.layer_norm` 只有一个。对一对 trace 打印的 kernel 数，再看比较表：group_norm 慢了多少？

## 挑战

两件事：写一个 kernel 做完分组的 LayerNorm，算对；再在 16384 × 4096、每段 128 列上和 `F.group_norm`、`F.layer_norm` 比。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/layernorm-variants/)的任务卡上。

### 每段各算各的

一组管一行，同 2-10。一段只有 128 个数，交给组里的一队：一队 32 个 lane 每人拿 4 个，64 个 lane 每人拿 2 个，读进来留在寄存器里。

HIP 版用 `%%hip` 的 `norm_f32` 写法，同 2-10：kernel 是 `kernel(const float* x, const float* w, const float* b, float* out, int rows, int cols)`，派 rows 组，第 $g$ 组管第 $g$ 行，$w$、$b$ 每列一个。一行里的段由组里的几队分：第 $q$ 队管第 $q$、$q + \text{队数}$、……段，各队做完一段接着做下一段。Triton 版一个 program 管一行，把这一行看成 $G \times 128$ 的二维块，第 $s$ 行就是第 $s$ 段。

改标了 TODO 的地方。HIP 版：sum、var 现在只是每个 lane 自己那几个数的，要在队里合成整段的，同 2-8 的 wave 内归约；各队做的段数可能不一样，不能用 `block_sum`（它要组里每个线程都调用）。Triton 版：现在算的是整行的均值和方差（这是 LayerNorm），要改成每段一个。

```hip route=hip group_norm --preset norm_f32 --entry group_norm
__global__ void group_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    int lane = threadIdx.x % warpSize, waves = blockDim.x / warpSize;  // 一段 128 列交给一队（wave）
    for (int s = threadIdx.x / warpSize; s < cols / 128; s += waves) {  // 第 q 队管第 q、q + 队数、……段
        const float* seg = x + blockIdx.x * cols + s * 128;  // 这一段的 128 个数
        float v[4], sum = 0.0f, var = 0.0f;  // 一队 32 个 lane 每人拿 4 个；64 个 lane 时只用前 2 个
        for (int k = 0; k * warpSize < 128; ++k) { v[k] = seg[lane + k * warpSize]; sum += v[k]; }
        float mean = sum / 128;  // TODO：sum 只是这个 lane 自己那几个数的和，先在队里合成整段的
        for (int k = 0; k * warpSize < 128; ++k) var += (v[k] - mean) * (v[k] - mean);  // 在寄存器里再走一遍
        float r = rsqrtf(var / 128 + 1e-5f);  // TODO：var 也一样，先在队里合
        for (int k = 0, c = s * 128 + lane; k * warpSize < 128; ++k, c += warpSize)
            out[blockIdx.x * cols + c] = (v[k] - mean) * r * w[c] + b[c];  // w、b 还是每列一个
    }
}
```

```python route=hip
config = {"block": 256}  # 换配置就改这里，校验和比较都用它；block 要是 wave 大小的整数倍
```

```python route=triton
@triton.jit
def group_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, cols, G: tl.constexpr):
    c = tl.arange(0, G)[:, None] * 128 + tl.arange(0, 128)[None, :]  # 一行看成 G × 128：第 s 行是第 s 段
    mask = c < cols  # G 取不小于段数的 2 的幂：多出来的段没有数
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=mask, other=0.0)
    mean = tl.sum(v) / cols  # TODO：这是整行的均值。每段一个：沿 axis=1 求和、除以 128，下一行用 mean[:, None]
    d = tl.where(mask, v - mean, 0.0)
    r = tl.rsqrt(tl.sum(d * d) / cols + 1e-5)  # TODO：方差也每段一个，下一行用 r[:, None]
    y = d * r * tl.load(w_ptr + c, mask=mask) + tl.load(b_ptr + c, mask=mask)  # w、b 还是每列一个
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=mask)
```

```python route=triton
def group_norm(x, w, b, out=None, num_warps=4):  # 调用方式同 HIP 版；一个 program 管一行，派「行数」个
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    G = triton.next_power_of_2(cols // 128)  # 段数向上取到 2 的幂
    group_norm_kernel[(x.numel() // cols,)](x, w, b, out, cols, G=G, num_warps=num_warps)
    return out

config = {"num_warps": 4}  # 换配置就改这里，校验和比较都用它
```

两个版本的调用一样：`group_norm(x, w, b, out=out)`。用七种形状校验，列数都是 128 的整数倍：只有一段的、段数比一组里的队数多的、少的、正好 4096 列的、行很多的。输入都先过 `shifted`，同 2-10：每三行依次加 1000、0、-1000。参考答案按 FP64 算，误差同 2-10 放宽到 $5 \times 10^{-3}$；`guard=True` 还查有没有写到输出外面、有没有没写到的位置。

```python
def shifted(v):  # 同 2-10：第 0、1、2 行分别加 1000、0、-1000，往下每三行一轮
    return v + 1000.0 * (1 - torch.arange(v.shape[0], device=v.device) % 3)[:, None]

sizes = [(1, 128), (3, 256), (5, 1152), (7, 640), (64, 4096), (300, 384), (1000, 128)]  # 列数都是 128 的整数倍
checks = hg.check(lambda v, g, h, out: group_norm(shifted(v), g, h, out=out, **config),
                  lambda v, g, h: F.group_norm(shifted(v).double(), v.shape[-1] // 128, g.double(), h.double(),
                                               eps).float(),
                  [[(r, c), (c,), (c,)] for r, c in sizes],  # 每项是 x、w、b 的形状
                  rtol=5e-3, atol=5e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时，HIP 版七种都 ✗：每个 lane 只拿自己那几个数当整段；Triton 版只有一段的 1 × 128、1000 × 128 是 ✓：只有一段时，整行就是这一段。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 用动手里的 $x$，和 `F.group_norm`、`F.layer_norm` 比。三行最少要搬的字节一样多，带宽都按 `least` 算。

```python
out = torch.empty_like(x)
result = hg.compare({"torch": lambda: F.group_norm(x, 32, w, b, eps),
                     "layer_norm": lambda: F.layer_norm(x, (4096,), w, b, eps),
                     "mine": lambda: group_norm(x, w, b, out=out, **config)}, bytes_moved=least)
metrics = result.metrics("mine")
```

看「相对 torch」那一列：mine 那一行不小于 1 才有 ★2，也就是比 `F.group_norm` 快。再看「带宽 GB/s」那一列：mine 至少是 layer_norm 的 90% 才有 ★3。不够快就换配置：HIP 版把 `config` 的 block 改成 128 或 512，Triton 版把 `num_warps` 改成 8 或 16。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 每段只做 RMSNorm：不减均值，没有 $b$，$w$ 照样每列一个。照 `group_norm` 写一个 `group_rms(x, w)`：HIP 版 `norm_f32` 不给 $b$ 时 kernel 拿到空指针，不能读；Triton 版少传一个 $b$。参考答案是 `F.rms_norm(x.view(16384, 32, 128), (128,), eps=eps).view_as(x) * w`。少一个统计量、少合一次，耗时少了多少？
2. 段长换成 512：一行 8 段。kernel 里的 128 都改成 512，HIP 版的 `float v[4]` 改成 `float v[16]`（一队 32 个 lane 每人拿 16 个）。参考答案换成 `F.group_norm(x, 8, w, b, eps)`，校验的形状换成列数是 512 的整数倍。一组 256 个线程时，一行 8 段正好每队一段（一队 64 个 lane 时每队两段）。和 `F.group_norm(x, 8, ...)` 比，快慢变了吗？
3. 段很长时：照 PyTorch 2.9 的源码，`F.group_norm` 算均值和 rstd 的那个 kernel，一段不到 512 个数时一段派一个 wave，不然一段派一组 512 个线程。用 `hg.compare` 比 `F.group_norm(x, G, w, b, eps)` 在 $G = 128$、32、8、1 时的耗时（每段 32、128、512、4096 个数，最少要搬的一样多）。段长到哪里 torch 换了分工？你的 kernel 一段只交给一队，段长到 4096 时组里只有一队在干活，一个 lane 还得拿 128 个数：这时该让一整组管一段，同 2-10 的 `layer_one`。

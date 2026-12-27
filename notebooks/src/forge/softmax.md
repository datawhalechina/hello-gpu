# 2-9 Softmax：数值稳定与行内协作（实验室）

<!-- lab:header -->

## 准备

这一关两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

```python
import math
import torch
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
```

```python route=triton
import triton
import triton.language as tl
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 版看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

三段：先看照公式直接算为什么会溢出，再让一组管一行、分三遍算，最后用在线算法把前两遍合成一遍。为什么这样改，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/softmax/)。

### 指数会溢出

softmax 把一行数变成一行概率：每个数取指数，再除以整行的指数和。照这个公式直接算，数太大、太小都出错。

```python
print(torch.finfo(torch.float32).max, math.log(torch.finfo(torch.float32).max))  # FP32 最大的数，和它的自然对数
for row in ([1000.0, 1001.0, 1002.0], [-1002.0, -1001.0, -1000.0]):
    x = torch.tensor(row, device="cuda")
    naive = torch.exp(x) / torch.exp(x).sum()  # 照公式直接算
    y = x - x.max()  # 先减最大值
    print(torch.exp(x), naive, torch.exp(y) / torch.exp(y).sum(), torch.softmax(x, dim=0), sep="\n", end="\n\n")
```

看输出。FP32 最大约 $3.4 \times 10^{38}$，指数超过约 88.7 就成了 inf。每组数打印四个结果：直接取指数、照公式直接算、先减最大值再算、`torch.softmax`。第一组 $e^{1000}$ 是 inf，$\text{inf} / \text{inf}$ 得 nan；第二组 $e^{-1000}$ 太小，存成 0，$0 / 0$ 也是 nan。先减最大值的两组都对，和 `torch.softmax` 一样。

每个数都减去同一个数，分子分母同乘一个数，结果不变。减的是最大值时，最大的那一项是 $e^0 = 1$，其余都在 0 和 1 之间：不会溢出，分母至少是 1。

这一关的数据：16384 行，每行 4096 个数，同 2-7 的 $x$（$2^{26}$ 个 FP32 数，268 MB，这本书那张卡的 L2 和 Infinity Cache 都装不下）。每三行一轮：第一行整体加 1000，第二行不变，第三行整体减 1000。直接取指数，第一行溢出，第三行全成 0。

```python
def shifted(v):  # 第 0、1、2 行分别加 1000、0、-1000，往下每三行一轮
    return v + 1000.0 * (1 - torch.arange(v.shape[0], device=v.device) % 3)[:, None]

x = shifted(torch.randn(16384, 4096, device="cuda"))
rounds = hg.rounds(torch.softmax(x, dim=-1), bytes_moved=8 * x.numel(),  # 带宽按读一遍 x、写一遍结果算
                   rtol=1.3e-6, atol=1e-5)  # 误差同 hg.check 对 FP32 的默认值
```

`hg.rounds` 同 2-8 的记录本：每记一轮，先算两遍，都和参考答案 `torch.softmax(x, dim=-1)` 对得上才计时。换个顺序加，FP32 的舍入就不一样，所以这里不要求逐位相同。

### 一行交给一组

一行的最大值和指数和，要看完整行才知道；每个输出又都要用到这两个数。所以第 $g$ 组管第 $g$ 行：组里每个线程管几列，先各自看自己那几列，再在组里合起来；合好的数，组里每个线程都要拿到一份。分三遍：最大值、指数和、写输出，每一遍都把这一行读一遍。

HIP 版用 `%%hip` 的 `rows_f32` 写法：kernel 是 `kernel(const float* x, float* out, int rows, int cols)`，派 rows 组，第 $g$ 组管第 $g$ 行；`out` 和 $x$ 一样大，不给就新建一个。组里合起来用 rows_f32 自带的 `block_max`、`block_sum`，写法同 2-8 的 `block_sum`：先在 wave 内交换，再经 LDS 合几个 wave。多一步：合好的数，组里每个线程都拿到一份。它们按整个 wave 合，所以 block 要是 wave 大小的整数倍。源码在 [rows_f32_helpers.hip](../../common/src/hello_gpu/templates/rows_f32_helpers.hip)。

Triton 版：第 $g$ 个 program 管第 $g$ 行，一次读 `BLOCK` 个数，循环读完整行。`tl.max`、`tl.sum` 合好的数，program 里每个线程都有。

```hip route=hip three_pass --preset rows_f32 --entry three_pass
__global__ void three_pass(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float m = -INFINITY, s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);  // 第一遍：每个线程先看自己那几列
    m = block_max(m);  // 组里合成整行的最大值，每个线程都拿到一份
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(row[c] - m);  // 第二遍：指数和
    s = block_sum(s);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - m) / s;  // 第三遍：写
}
```

```python route=triton
@triton.jit
def three_pass_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # 一次读 BLOCK 个数：从 start 起的第 c 个
    m = tl.full([BLOCK], float("-inf"), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：每个位置记下见过的最大值
        m = tl.maximum(m, tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")))
    m = tl.max(m, axis=0)  # 合成整行的最大值
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：指数和
        s += tl.exp(tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf")) - m)
    s = tl.sum(s, axis=0)
    for start in tl.range(0, cols, BLOCK):  # 第三遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
```

```python route=triton
def three_pass(x, out=None, BLOCK=1024):  # 一个 program 管一行：派「行数」个
    out = torch.empty_like(x) if out is None else out
    three_pass_kernel[(x.numel() // x.shape[-1],)](x, out, x.shape[-1], BLOCK=BLOCK)
    return out
```

两个版本的调用一样：`three_pass(x)` 返回结果，结果写进 `out`（不给就新建一个）。

```python
rounds.add({"three_pass": lambda: three_pass(x)})
```

看表里 three_pass 那一行的「带宽 GB/s」：它按读一遍、写一遍算，这个 kernel 却把每一行读了三遍。后两遍读的是这一组刚读过的那一行：还在缓存里就快，被挤出缓存就要回显存再读。和 2-4 测的峰值带宽比，差多少？

### 少读一遍：在线算法

前两遍能合成一遍。边读边记两个数：见过的最大值 $m$，以 $m$ 为基准的指数和 $s = \sum e^{x - m}$。新来一个数 $x$，最大值变成 $m' = \max(m, x)$；旧的 $s$ 乘上 $e^{m - m'}$，换到新的基准上，再加上 $e^{x - m'}$。读完，$m$ 是读过的这些数的最大值，$s$ 是以它为基准的指数和。这叫在线 softmax（online softmax），出自 Milakov 和 Gimelshein 的论文 [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。

组里合的时候也要换基准：先合出整行的最大值，每份 $s$ 换到这个基准上，再加起来。HIP 版每个线程记一份，最后在组里合；Triton 版每读一段，先用 `tl.max`、`tl.sum` 合出这一段的，再并进整个 program 的那一份。第二遍写输出，一共读两遍。

```hip route=hip online --preset rows_f32 --entry online
__global__ void online(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float m = -INFINITY, s = 0.0f;  // 见过的最大值 m，以 m 为基准的指数和 s
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {  // 第一遍同时求 m 和 s
        float v = row[c], bigger = fmaxf(m, v);
        s = s * expf(m - bigger) + expf(v - bigger);  // 最大值变了，旧的 s 先换到新的基准上
        m = bigger;
    }
    float row_max = block_max(m);
    s = block_sum(s * expf(m - row_max));  // 每个线程的 s 先换到整行的基准上，再合起来
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = expf(row[c] - row_max) / s;  // 第二遍
}
```

```python route=triton
@triton.jit
def online_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols
    c = tl.arange(0, BLOCK)
    m = tl.full((), float("-inf"), tl.float32)  # 见过的最大值 m，以 m 为基准的指数和 s
    s = tl.zeros((), tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍同时求 m 和 s
        x = tl.load(x_row + start + c, mask=start + c < cols, other=float("-inf"))
        bigger = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - bigger) + tl.sum(tl.exp(x - bigger), axis=0)  # 旧的 s 先换到新的基准上，再加上这一段
        m = bigger
    for start in tl.range(0, cols, BLOCK):  # 第二遍：写输出
        x = tl.load(x_row + start + c, mask=start + c < cols)
        tl.store(out_row + start + c, tl.exp(x - m) / s, mask=start + c < cols)
```

```python route=triton
def online(x, out=None, BLOCK=1024):  # 调用方式同 three_pass
    out = torch.empty_like(x) if out is None else out
    online_kernel[(x.numel() // x.shape[-1],)](x, out, x.shape[-1], BLOCK=BLOCK)
    return out
```

记两轮：在线算法，再加 torch 的 `torch.softmax` 作参照。

```python
rounds.add({"online": lambda: online(x), "torch": lambda: torch.softmax(x, dim=-1)})
```

看表和图（图的横轴是对数）：online 比 three_pass 快了吗？它少读一遍，换基准却要多算指数：HIP 版每个数多算一次，Triton 版每一段多算一次。再看 torch 那一行：还差多少？

## 挑战

两件事：先写一个只读一遍的 softmax，再在 16384 × 4096 上和 `torch.softmax` 比。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/softmax/)的任务卡上。

### 只读一遍

一行 4096 个数，HIP 版一组 256 个线程，每个线程拿 16 个；Triton 版 `BLOCK` 取 4096，一个 program 一次读完整行。这些数读进来就留在寄存器里，最大值、指数和、输出都从寄存器里算，不再回显存读。只读一遍、写一遍，就是最少要搬的字节。

`one_read` 改标了 TODO 的地方：一是先减最大值；二是一行里没有数的位置填 $-\infty$，取最大值时不算它，取指数是 0。HIP 版一行不到 $16 \times \mathrm{block}$ 个数时有空位，$-\infty$ 写成 `-INFINITY`；Triton 版 `BLOCK` 是不小于列数的 2 的幂，列数不是 2 的幂时有空位，$-\infty$ 写成 `float("-inf")`。

```hip route=hip one_read --preset rows_f32 --entry one_read
__global__ void one_read(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], m = -INFINITY, s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：第 k 个数在第 c 列
        v[k] = c < cols ? row[c] : 0.0f;  // TODO：没有数的位置填 -INFINITY
        m = fmaxf(m, v[k]);
    }
    m = block_max(m);
    for (int k = 0; k < 16; ++k) s += expf(v[k]);  // TODO：先减最大值：expf(v[k] - m)
    s = block_sum(s);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = expf(v[k]) / s;  // TODO：同上
}
```

```python route=hip
config = {"block": 256}  # 换配置就改这里，校验和比较都用它；16 × block 要装得下一行
```

```python route=triton
@triton.jit
def one_read_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # TODO：没有数的位置填 float("-inf")
    m = tl.max(x, axis=0)
    e = tl.exp(x)  # TODO：先减最大值：tl.exp(x - m)
    tl.store(out_ptr + tl.program_id(0) * cols + c, e / tl.sum(e, axis=0), mask=c < cols)

def one_read(x, out=None, num_warps=4):  # 调用方式同 three_pass；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    one_read_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out

config = {"num_warps": 4}  # 换配置就改这里，校验和比较都用它
```

用七种形状校验，参考答案是 `torch.softmax`：只有一个数的、不到一个 wave 的、列数不是 2 的幂的、正好 4096 列的、行很多的。输入都先过 `shifted`，有加 1000 的行，也有减 1000 的行。`guard=True` 同 2-2，还查有没有写到输出外面、有没有没写到的位置。

```python
shapes = [(1, 1), (3, 31), (3, 1000), (5, 333), (6, 4095), (64, 4096), (300, 777)]
checks = hg.check(lambda v, out: one_read(shifted(v), out=out, **config),
                  lambda v: torch.softmax(shifted(v), dim=-1), shapes, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时，第一行加了 1000，$e^{1000}$ 是 inf，七种都 ✗。只减了最大值、空位还填 0 时也有好几种 ✗：减 1000 的那一行，填进去的 0 成了最大值。改好以后，重新运行 `one_read` 那个单元和这个单元。

### 和 torch 比

★2、★3 在 16384 × 4096 上和 `torch.softmax` 比。带宽都按读一遍 $x$、写一遍结果算，两边字节数一样，耗时之比就是有效带宽之比。

```python
out = torch.empty_like(x)
result = hg.compare({"torch": lambda: torch.softmax(x, dim=-1), "mine": lambda: one_read(x, out=out, **config)},
                    bytes_moved=8 * x.numel())  # 读一遍 x、写一遍结果
metrics = result.metrics("mine")
```

看「相对 torch」那一列：mine 那一行不小于 0.8 才有 ★2，不小于 1 才有 ★3，也就是比 torch 快。不够快就换配置：HIP 版把 `config` 的 block 改成 512 或 1024（这时每个线程只用得上 8 个或 4 个位置，可以把 kernel 里的 16 改小再编译）；Triton 版把 `num_warps` 改成 8 或 16。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 行短的时候，一行交给一个 wave：`y = shifted(torch.randn(262144, 256, device="cuda"))`，一样是 $2^{26}$ 个数，每行 256 个。`wave = hg.device_card()["wave"]`，再新开一个记录本 `short = hg.rounds(torch.softmax(y, dim=-1), bytes_moved=8 * y.numel(), rtol=1.3e-6, atol=1e-5)`。HIP 版记 `short.add({"block": lambda: one_read(y), "wave": lambda: one_read(y, block=wave)})`：一组 256 个线程时，每个线程只分到 1 个数，一组一个 wave（32 个线程）时分到 8 个；一组只有一个 wave，`block_max`、`block_sum` 只剩 wave 内交换，不用等别的 wave。Triton 版第二轮写 `one_read(y, num_warps=1)`，一个 program 只派一个 wave。哪个快？
2. 行太长，寄存器放不下：`z = shifted(torch.randn(256, 262144, device="cuda"))`，每行 26 万个数，一行 1 MiB。HIP 版的 `one_read` 一行最多 16 × 1024 个数；Triton 版的 `BLOCK` 要取 262144，寄存器装不下，不要试。`three_pass`、`online` 多长的行都能算：新开一个记录本，记 three_pass、online 和 torch 三轮（写法同上一题）。online 比 three_pass 快多少？和 16384 × 4096 时比，差距变大了吗？这时一组一行，一行是 1 MiB，几百行同时在读，后两遍还能在缓存里找到吗？
3. 换个结尾：$\ln \operatorname{softmax}(x) = x - m - \ln s$，$m$、$s$ 还是那两个数，只换最后一步。照 `one_read` 写一个 `one_read_log`（HIP 版最后一步写 `v[k] - m - logf(s)`，Triton 版写 `x - m - tl.log(tl.sum(e, axis=0))`），用 `hg.check` 和 `torch.log_softmax(shifted(v), dim=-1)` 比。再算一下先 softmax 再取对数：`t = torch.tensor([0.0, -200.0])`，`torch.log(torch.softmax(t, dim=0))` 和 `torch.log_softmax(t, dim=0)` 的第二个数各是多少？为什么不一样？

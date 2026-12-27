# 2-10 Norm 与融合：LayerNorm 与 RMSNorm（实验室）

<!-- lab:header -->

## 准备

这一关两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

```python
import torch
import torch.nn.functional as F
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

三段：先数一数分步写的 Norm 搬了多少字节，再把 RMSNorm 写成一个 kernel、一组管一行，最后让整行留在寄存器里，$x$ 只读一遍。为什么这样改，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/norm/)。

### 数一数分步写法搬了多少

Norm 对每一行做两步：先把整行归约成一两个统计量，再拿它们逐个处理这一行的数。$w$、$b$ 每列一个数。

- RMSNorm：$y = \dfrac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \cdot w$
- LayerNorm：$y = \dfrac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot w + b$，$\mu$ 和 $\sigma^2$ 是这一行的均值和方差

数据同 2-9：16384 行，每行 4096 个数。照公式一步一步写，每一步是一个 PyTorch 算子。

```python
x = torch.randn(16384, 4096, device="cuda")  # 同 2-9：2²⁶ 个 FP32 数，268 MB
w, b = torch.randn(4096, device="cuda"), torch.randn(4096, device="cuda")  # 每列一个 w、一个 b
eps = 1e-5  # ε：同 F.layer_norm 的默认值

def rms_steps(v):  # 分步写的 RMSNorm
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * w

def layer_steps(v):  # 分步写的 LayerNorm：先减均值，再求方差
    d = v - v.mean(-1, keepdim=True)
    return d * torch.rsqrt(d.pow(2).mean(-1, keepdim=True) + eps) * w + b
```

用 2-7 的读写字节计数器 `hg.traffic` 数一数，再和 PyTorch 自带的 `F.rms_norm`、`F.layer_norm` 比。

```python
lines = hg.traffic({
    "rms_steps": lambda: rms_steps(x),
    "rms_norm": lambda: F.rms_norm(x, (4096,), w, eps),
    "layer_steps": lambda: layer_steps(x),
    "layer_norm": lambda: F.layer_norm(x, (4096,), w, b, eps),
})
```

看汇总表的「一共 ÷ 最少」那一列。分步写的两行，中间结果一遍遍写回显存、再读回来：rms_steps 是 6 个算子，layer_steps 是 9 个，各搬了最少的几倍？自带的两行在 GPU 上各是一个算子（PyTorch 2.9 起，`F.rms_norm` 在 GPU 上调用 `_fused_rms_norm`），$x$ 读一遍、结果写一遍，多写的只有每行一两个统计量。再看图：耗时是不是跟着字节走？

### 一行交给一组

先写 RMSNorm。平方和要看完整行才知道，每个输出又都要用到它，所以同 2-9，第 $g$ 组管第 $g$ 行：组里每个线程先算自己那几列的平方和，再在组里合起来，组里每个线程都拿到一份。这一版把 $x$ 读两遍：第一遍求平方和，第二遍乘上 $1 / \sqrt{\operatorname{mean}(x^2) + \varepsilon}$ 和 $w$，写输出。

HIP 版用 `%%hip` 的 `norm_f32` 写法：kernel 是 `kernel(const float* x, const float* w, const float* b, float* out, int rows, int cols)`。派组同 2-9 的 `rows_f32`：派 rows 组，第 $g$ 组管第 $g$ 行，`block_max`、`block_sum` 照样能用，block 也要是 wave 大小的整数倍。多了每列一个数的 $w$ 和 $b$，hello_gpu 先查它们的长度等于列数。$b$ 可以不给：RMSNorm 没有 $b$，这时 kernel 拿到的 $b$ 是空指针，不能读。

Triton 版：第 $g$ 个 program 管第 $g$ 行，一次读 `BLOCK` 个数，循环读完整行，同 2-9 的 `three_pass`。

```hip route=hip rms_two --preset norm_f32 --entry rms_two
__global__ void rms_two(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b，不读它
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += row[c] * row[c];  // 第一遍：每个线程先算自己那几列
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);  // 组里合成整行的平方和：r = 1 / √(mean(x²) + ε)
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[blockIdx.x * cols + c] = row[c] * r * w[c];  // 第二遍：写
}
```

```python route=triton
@triton.jit
def rms_two_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    x_row, out_row = x_ptr + tl.program_id(0) * cols, out_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # 一次读 BLOCK 个数：从 start 起的第 c 个
    s = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, cols, BLOCK):  # 第一遍：每个位置先各加各的平方
        v = tl.load(x_row + start + c, mask=start + c < cols, other=0.0)
        s += v * v
    r = tl.rsqrt(tl.sum(s, axis=0) / cols + 1e-5)  # 合成整行的平方和：r = 1 / √(mean(x²) + ε)
    for start in tl.range(0, cols, BLOCK):  # 第二遍：再读一遍 x，乘上 r 和 w，写输出
        mask = start + c < cols
        v = tl.load(x_row + start + c, mask=mask)
        tl.store(out_row + start + c, v * r * tl.load(w_ptr + start + c, mask=mask), mask=mask)
```

```python route=triton
def rms_two(x, w, out=None, BLOCK=1024):  # 一个 program 管一行：派「行数」个
    out = torch.empty_like(x) if out is None else out
    rms_two_kernel[(x.numel() // x.shape[-1],)](x, w, out, x.shape[-1], BLOCK=BLOCK)
    return out
```

两个版本的调用一样：`rms_two(x, w)` 返回结果，结果写进 `out`（不给就新建一个）。用 2-8 的记录本 `hg.rounds` 记两轮：分步写法和 two_pass。参考答案是 `F.rms_norm`；带宽按计数器数出的最少要搬算，$x$、$w$ 各读一遍，结果写一遍。

```python
rounds = hg.rounds(F.rms_norm(x, (4096,), w, eps), bytes_moved=lines.least["rms_norm"],
                   rtol=1.3e-6, atol=1e-5)  # 误差同 hg.check 对 FP32 的默认值
rounds.add({"steps": lambda: rms_steps(x), "two_pass": lambda: rms_two(x, w)})
```

看「比上一轮快」那一列：6 个算子合成一个 kernel，two_pass 比 steps 快了几倍？和计数器数出的 rms_steps「一共 ÷ 最少」比一比。

### 整行留在寄存器里

two_pass 第二遍读的是这一组刚读过的那一行：还在缓存里就快，被挤出缓存就要回显存再读。同 2-9 挑战里的 `one_read`，把整行读进寄存器，第二遍从寄存器里拿。HIP 版每个线程拿 16 个数，一组 256 个线程正好装下 4096 列；Triton 版 `BLOCK` 取不小于列数的 2 的幂，一次读完整行。没有数的位置填 0，加进平方和不改变它。

```hip route=hip rms_one --preset norm_f32 --entry rms_one
__global__ void rms_one(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：第 k 个数在第 c 列
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：平方和不变
        s += v[k] * v[k];
    }
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)  // 从寄存器里拿，不再读显存
        if (c < cols) out[blockIdx.x * cols + c] = v[k] * r * w[c];
}
```

```python route=triton
@triton.jit
def rms_one_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：平方和不变
    r = tl.rsqrt(tl.sum(v * v, axis=0) / cols + 1e-5)
    tl.store(out_ptr + tl.program_id(0) * cols + c, v * r * tl.load(w_ptr + c, mask=c < cols), mask=c < cols)

def rms_one(x, w, out=None, num_warps=4):  # 调用方式同 rms_two；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_one_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

记两轮：只读一遍的 RMSNorm，再加 torch 的 `F.rms_norm` 作参照。

```python
rounds.add({"one_read": lambda: rms_one(x, w), "torch": lambda: F.rms_norm(x, (4096,), w, eps)})
```

看表和图（图的横轴是对数）：one_read 比 two_pass 快了吗？离 torch 还差多少？

## 挑战

两件事：先写一个只读一遍的 LayerNorm，再在 16384 × 4096 上和 `F.layer_norm` 比。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/norm/)的任务卡上。

### 一次读完的 LayerNorm

LayerNorm 要两个统计量：均值 $\mu$ 和方差 $\sigma^2$。方差有两种算法，数学上相等：

- 平方的均值减均值的平方：$\sigma^2 = \operatorname{mean}(x^2) - \mu^2$。和、平方和能在同一遍里求。
- 先减均值再平方：$\sigma^2 = \operatorname{mean}((x - \mu)^2)$。要先有 $\mu$，得再走一遍。

FP32 里它们不一样。一行整体偏到 1000 时，$\operatorname{mean}(x^2)$ 和 $\mu^2$ 都在 $10^6$ 上下，方差只有 1 左右。FP32 在 $10^6$ 附近相邻两个数差 0.0625，两个大数一减，前面的有效位都抵消了，剩下的多半是舍入误差，方差会差出百分之几甚至更多。先减均值，$x - \mu$ 回到 1 上下，再平方就没有这个问题。

整行都在寄存器里，再走一遍不用再读显存。`layer_one` 改标了 TODO 的地方：方差换成先减均值再平方。还有一处要小心：没有数的位置填的是 0，减完均值就不是 0 了，不能算进方差。HIP 版照写输出的那个循环，在寄存器里再走一遍 `v[k]`，只累加 `c < cols` 的位置；Triton 版用 `tl.where(c < cols, v - mean, 0.0)` 把没有数的位置换成 0。

```hip route=hip layer_one --preset norm_f32 --entry layer_one
__global__ void layer_one(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;
    float v[16], s = 0.0f, q = 0.0f;  // 每个线程拿 16 个数，留在寄存器里
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读这一遍：同时求和、求平方和
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：和、平方和都不变
        s += v[k];
        q += v[k] * v[k];  // TODO：删掉这一行
    }
    float mean = block_sum(s) / cols;
    float var = block_sum(q) / cols - mean * mean;  // TODO：改成在寄存器里再走一遍，先减均值再平方
    float r = rsqrtf(var + 1e-5f);
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = (v[k] - mean) * r * w[c] + b[c];
}
```

```python route=hip
config = {"block": 256}  # 换配置就改这里，校验和比较都用它；16 × block 要装得下一行
```

```python route=triton
@triton.jit
def layer_one_kernel(x_ptr, w_ptr, b_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：和、平方和都不变
    mean = tl.sum(v, axis=0) / cols
    var = tl.sum(v * v, axis=0) / cols - mean * mean  # TODO：改成先减均值再平方，没有数的位置不算
    y = (v - mean) * tl.rsqrt(var + 1e-5)
    y = y * tl.load(w_ptr + c, mask=c < cols) + tl.load(b_ptr + c, mask=c < cols)
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)
```

```python route=triton
def layer_one(x, w, b, out=None, num_warps=4):  # 调用方式同 rms_one，多一个 b；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    layer_one_kernel[(x.numel() // cols,)](x, w, b, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out

config = {"num_warps": 4}  # 换配置就改这里，校验和比较都用它
```

用七种形状校验，形状同 2-9。输入都先过 `shifted`：第 0、1、2 行分别加 1000、0、-1000，往下每三行一轮。参考答案按 FP64 算。整行偏 1000 时，算对了也有舍入误差：FP32 在 1000 附近相邻两个数差 $6 \times 10^{-5}$，一行 4096 个数加起来在 $4 \times 10^6$ 上下，那里相邻两个数差 0.25，均值本身就带着误差，输出的误差在 $10^{-4}$ 上下。所以误差放宽到 $5 \times 10^{-3}$。`guard=True` 同 2-2，还查有没有写到输出外面、有没有没写到的位置。

```python
def shifted(v):  # 同 2-9：第 0、1、2 行分别加 1000、0、-1000，往下每三行一轮
    return v + 1000.0 * (1 - torch.arange(v.shape[0], device=v.device) % 3)[:, None]

sizes = [(1, 1), (3, 31), (3, 1000), (5, 333), (6, 4095), (64, 4096), (300, 777)]  # 同 2-9
checks = hg.check(lambda v, g, h, out: layer_one(shifted(v), g, h, out=out, **config),
                  lambda v, g, h: F.layer_norm(shifted(v).double(), v.shape[-1:], g.double(), h.double(), eps).float(),
                  [[(r, c), (c,), (c,)] for r, c in sizes],  # 每项是 x、w、b 的形状
                  rtol=5e-3, atol=5e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时七种都 ✗，连 1 × 1 也是：一行只有一个数，按公式方差是 0；可 GPU 上编译器把「平方的均值减均值的平方」合成一条乘加（FMA）指令，均值的平方不先舍入，减出来的是 $x^2$ 的舍入误差。它可能是负数，开方得 NaN。只改了先减均值、没有数的位置还算进方差时，1 × 1 和 64 × 4096 是 ✓：64 × 4096 一行正好装满，没有空位。✗ 后面的最大绝对误差比 $5 \times 10^{-3}$ 大得多。改好以后，重新运行 `layer_one` 那个单元和这个单元。

### 和 torch 比

★2、★3 在 16384 × 4096 上和 `F.layer_norm` 比，用的是动手里的 $x$。分步写的 `layer_steps` 也放进来，看融合前后差多少。有效带宽都按计数器数出的 layer_norm「最少要搬」算：$x$、$w$、$b$ 各读一遍，结果写一遍。

```python
out = torch.empty_like(x)
result = hg.compare(
    {"steps": lambda: layer_steps(x),  # 分步写法：9 个算子，中间结果进出显存
     "torch": lambda: F.layer_norm(x, (4096,), w, b, eps),
     "mine": lambda: layer_one(x, w, b, out=out, **config)},
    bytes_moved=lines.least["layer_norm"],  # x、w、b 各读一遍，结果写一遍
)
metrics = result.metrics("mine")
```

看「相对 torch」那一列：mine 那一行不小于 0.8 才有 ★2，不小于 1.02 才有 ★3，也就是比 torch 至少快 2%。`F.layer_norm` 已经贴着峰值带宽跑，和它一样快只差在噪声里，所以 ★3 要快出 2%。steps 那一行慢了几倍？不够快就换配置：HIP 版把 `config` 的 block 改成 512 或 1024（这时每个线程只用得上 8 个或 4 个位置，可以把 kernel 里的 16 改小再编译）；Triton 版把 `num_warps` 改成 8 或 16。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 残差加法也放进来。Transformer 里 Norm 的输入常是上一层的输出加上残差：$h = x + r$，$h$ 后面还要用，也得写回显存。`r = torch.randn_like(x)`，`h = x + r`，再数两步：`hg.traffic({"add": lambda: x + r, "norm": lambda: F.rms_norm(h, (4096,), w, eps)})`。两步一共搬了多少？一个 kernel 读 $x$、$r$、$w$，写 $h$ 和 $y$，最少要搬多少，省了几成？
2. 行太长，寄存器放不下：`z = torch.randn(256, 262144, device="cuda")`，一行 1 MiB。`layer_one` 装不下（HIP 版一行最多 16 × 1024 个数；Triton 版的 `BLOCK` 要取 262144，寄存器装不下，不要试）。读两遍也能做：第一遍同时求均值和方差，第二遍写输出。每个线程按 Welford 的递推一个数一个数地加：$n$ 加 1，$\delta = x - \mu$，$\mu$ 加上 $\delta / n$，$M_2$ 加上 $\delta (x - \mu)$，$M_2$ 是先减均值再平方的和。两组统计量 $(n_a, \mu_a, M_{2,a})$、$(n_b, \mu_b, M_{2,b})$ 合起来用 Chan 等人的公式：$n = n_a + n_b$，$\delta = \mu_b - \mu_a$，$\mu = \mu_a + \delta \cdot \dfrac{n_b}{n}$，$M_2 = M_{2,a} + M_{2,b} + \delta^2 \cdot \dfrac{n_a n_b}{n}$（[维基百科上的推导](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm)）。HIP 版每个线程先得到自己的 $(n, \mu, M_2)$，组里用两次 `block_sum` 合：整行的均值是各线程的 $n \mu$ 加起来除以 `cols`，整行的 $M_2$ 是各线程的 $M_2 + n (\mu - \text{整行的均值})^2$ 加起来。Triton 版每读一段，先算出这一段的均值和 $M_2$，再按公式并进来。写好以后，在形状 (6, 262144) 上照挑战那样校验，再和 `F.layer_norm` 比耗时。
3. 让编译器替你融合：`compiled = torch.compile(layer_steps)`，第一次调用要先编译。torch.compile 生成的是 Triton kernel，[PyTorch 的博客](https://pytorch.org/blog/sota-normalization-performance-with-torch-compile/)画了它给 LayerNorm 生成的 kernel：每行先累加，再算均值和方差，再逐元素算完写出去。用 2-5 的 `hg.trace({"steps": lambda: layer_steps(x), "compiled": lambda: compiled(x)})` 看两行各启动了几个 kernel，再用 `hg.compare({"torch": lambda: F.layer_norm(x, (4096,), w, b, eps), "compiled": lambda: compiled(x)}, bytes_moved=lines.least["layer_norm"])` 比耗时。HIP 版也要装好 Triton：一键检查里「Triton」那一行是 ✓ 才能做。

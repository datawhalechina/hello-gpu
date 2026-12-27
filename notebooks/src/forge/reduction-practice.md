# 2-8 归约实战：求和与求最大值（实验室）

<!-- lab:header -->

## 准备

这一关两条路线都要编译 kernel，还要用到这张卡的 CU 数。先跑一键检查，再打一张 GPU 卡片。

```python
import torch
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
card = hg.device_card()
```

```python route=triton
import triton
import triton.language as tl
```

看输出里两处。一键检查看你这条路线的工具：HIP 版看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 CU 数后面用来定组数；wave 大小是 wave 内归约一次能合几个数。

## 动手

求和要把 $n$ 个数合成一个。三段，一段改一处：先让所有线程把数原子加到同一个地址，再让每组先在组里合成一个数，最后每组只交一个数，由第二个 kernel 合起来。为什么这样一步步改，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/reduction-practice/)。

### 抢同一个地址

最直接的写法：每个线程把自己的数加到同一个 `out[0]` 上。几个线程同时读、加、写同一个地址，会把别人刚写的盖掉。所以要用原子加：读、加、写一次做完，别的线程插不进来。

HIP 版用 `%%hip` 的 `reduce_f32` 写法：kernel 只有一个输入 `x`，派 $\lceil n / \text{block} \rceil$ 组，`out` 每组一格（第 $g$ 组写 `out[g]`），不给 `out` 就新建一个全 0 的。这一版只用到 `out[0]`。Triton 版自己建一个全 0 的 `out`。

```hip route=hip atomic_sum --preset reduce_f32 --entry atomic_sum
__global__ void atomic_sum(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);  // 读 out[0]、加上 x[i]、写回，一次做完
}
```

```python route=triton
@triton.jit
def atomic_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    # 每个元素一次原子加，都加到 out[0]。只要最后的和，不要求和别的读写排先后：sem="relaxed"
    tl.atomic_add(out_ptr + tl.zeros_like(offsets), x, mask=mask, sem="relaxed")

def atomic_sum(x, BLOCK=1024):
    out = torch.zeros(1, device=x.device)  # 原子加从 0 加起
    atomic_kernel[(triton.cdiv(x.numel(), BLOCK),)](x, out, x.numel(), BLOCK=BLOCK)
    return out
```

数据是 $2^{26}$ 个 -8 到 8 的整数，存成 FP32，一共 256 MiB，这本书那张卡的 L2 和 Infinity Cache 都装不下。这些数有正有负，加到哪一步，和都远小于 $2^{24}$，FP32 能精确表示。所以不管按什么顺序加，结果都逐位相同。

```python
n = 1 << 26
x = torch.randint(-8, 9, (n,), device="cuda", dtype=torch.float32)
rounds = hg.rounds(x.sum(), bytes_moved=4 * n)  # 参考答案是 torch 的 x.sum()；每一轮都只读一遍 x
```

`hg.rounds` 是这一关的记录本：每记一轮，先算两遍，两遍都和参考答案逐位相同才计时，再把耗时和有效带宽加进表里。两个版本的调用一样：`atomic_sum(x)` 返回 `out`，`[0]` 是和。

```python
rounds.add({"atomic": lambda: atomic_sum(x)[0]})
```

看表里 atomic 那一行的「带宽 GB/s」：和 2-4 测的峰值带宽差了几个数量级？同一个地址上的原子加只能一个接一个地做，时间花在排队上，不在读显存上。

### 先在组里合起来

第二轮让每组先把自己的数合成一个，再原子加：源码里的原子加从每个元素一次，变成每组一次。组里分两步合。一个 wave 里的 lane 直接交换寄存器里的数，不占 LDS，也不用 `__syncthreads()`；几个 wave 的和要放进 LDS，等这一组的 wave 都放好，再由一个线程加起来。

HIP 版这两步自己写：`__shfl_down(v, d)` 取往后第 `d` 个 lane 的 `v`，`d` 从 wave 大小的一半开始，每步减半。Triton 版只写 `tl.sum`：Triton 3.8.0 把它编译成同样的几步，每个线程先合自己手里的几个数，再在 wave 内交换，跨 wave 时经过 LDS（[ReduceOpToLLVM.cpp](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Conversion/TritonGPUToLLVM/ReduceOpToLLVM.cpp)）。

```hip route=hip block_sum --preset reduce_f32 --entry block_sum
__global__ void block_sum(const float* x, float* out, int n) {
    extern __shared__ float lds[];  // reduce_f32 给每组 blockDim.x 个 float 的 LDS
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.0f;  // 没有数的线程拿 0：加 0 不改变和
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);  // wave 内：加上往后第 d 个 lane 的 v
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;  // 每个 wave 的和在它的 lane 0，放进 LDS
    __syncthreads();  // 等这一组的 wave 都放好
    if (threadIdx.x == 0) {  // 线程 0 手里是第 0 个 wave 的和，再加上别的 wave 的
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];
        atomicAdd(out, v);  // 每组只原子加一次
    }
}
```

```python route=triton
@triton.jit
def block_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)  # 没有数的位置拿 0：加 0 不改变和
    tl.atomic_add(out_ptr, tl.sum(x, axis=0), sem="relaxed")  # 先在组里合成一个数，每组只原子加一次

def block_sum(x, BLOCK=1024):
    out = torch.zeros(1, device=x.device)
    block_kernel[(triton.cdiv(x.numel(), BLOCK),)](x, out, x.numel(), BLOCK=BLOCK)
    return out
```

```python
rounds.add({"block": lambda: block_sum(x)[0]})
```

看「比上一轮快」那一列：原子加少了，快了几倍？带宽离峰值还差多少？原子加还剩 $\lceil n / 256 \rceil$ 次（Triton 版 $\lceil n / 1024 \rceil$ 次），一样排在同一个地址上。

### 每组只交一个数

第三轮不再原子加：每组把自己的和写进 `out` 里自己的那一格，叫 `partial`；第二个 kernel 再把 `partial` 合成一个。这就是两阶段归约。

第二阶段只派一组，用的还是同一个 kernel，要合的数就是第一阶段的 `partial`。所以 kernel 里加了 [2-6](https://datawhalechina.github.io/hello-gpu/forge/route-advanced/) 的循环：组数比 $\lceil n / 256 \rceil$ 少时（Triton 版 $\lceil n / 1024 \rceil$），一个线程隔一轮取一个数，先在寄存器里加起来。

```hip route=hip partial_sum --preset reduce_f32 --entry partial_sum
__global__ void partial_sum(const float* x, float* out, int n) {
    extern __shared__ float lds[];
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += x[i];  // 组数少时，一个线程隔一轮（全部线程数）取一个数，先在寄存器里加起来
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);  // 组里怎么合，同 block_sum
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];
        out[blockIdx.x] = v;  // 每组写自己的那一格：不用原子加
    }
}
```

```python route=triton
@triton.jit
def partial_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)  # 块里每个位置先各加各的
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):  # 组数少时，一组读好几块
        offsets = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))  # 每组写自己的那一格：不用原子加

def partial_sum(x, groups=None, BLOCK=1024):  # groups 不写就派满；写多了也只派满（同 HIP 的 grid_limit）
    full = triton.cdiv(x.numel(), BLOCK)
    out = torch.empty(min(groups or full, full), device=x.device)  # 每组一格
    partial_kernel[(out.numel(),)](x, out, x.numel(), BLOCK=BLOCK)
    return out
```

两个阶段连起来：

```python route=hip
def two_stage(x, groups=None, stage=partial_sum):  # groups 不写就派满 ⌈n / 256⌉ 组
    partials = stage(x, grid_limit=groups)  # 第一阶段：每组写一格 partial
    return stage(partials, grid_limit=1)[0]  # 第二阶段：只派一组，同一个 kernel 把 partial 合成一个
```

```python route=triton
def two_stage(x, groups=None, stage=partial_sum):  # groups 不写就派满 ⌈n / 1024⌉ 组
    partials = stage(x, groups)  # 第一阶段：每组写一格 partial
    return stage(partials, 1)[0]  # 第二阶段：只派一组，同一个 kernel 把 partial 合成一个
```

记三轮：派满组的两阶段，组数定死在每个 CU 4 组的两阶段，再加 torch 的 `x.sum()` 作参照。

```python
cus = card["cus"]
rounds.add({
    "two_stage": lambda: two_stage(x),  # 派满组：一个线程只读一个数
    "fixed": lambda: two_stage(x, groups=4 * cus),  # 组数定死：一个线程读好多个数
    "torch": lambda: x.sum(),
})
```

看表和图（图的横轴是对数）：fixed 比 two_stage 快了几倍？离 torch 还差多少？派满组时，`partial` 和组数一样多，第二阶段一组要合这么多个；组数定死以后，`partial` 只剩 $4 \times \text{CU 数}$ 个，每个线程先在寄存器里加好多个数。

## 挑战

两件事：先把两阶段的求和改成求最大值，再和 torch 的 `torch.amax` 比有效带宽。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/reduction-practice/)的任务卡上。

### 换成求最大值

求最大值和求和用同一套两阶段，只换两样：两个数怎么合成一个，从相加换成取大的那个；没有数的位置拿什么，求和拿 0，求最大值拿 $-\infty$。加上 0 和不变，$-\infty$ 和谁比都赢不了，这样的数叫单位元。

`partial_max` 照着 `partial_sum` 写，改标了 TODO 的地方。HIP 版取大的那个用 `fmaxf`，$-\infty$ 写成 `-INFINITY`；Triton 版用 `tl.maximum` 和 `tl.max`，$-\infty$ 写成 `float("-inf")`。

```hip route=hip partial_max --preset reduce_f32 --entry partial_max
__global__ void partial_max(const float* x, float* out, int n) {
    extern __shared__ float lds[];
    float v = 0.0f;  // TODO：起点换成单位元 -INFINITY
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += x[i];  // TODO：换成取大的那个：v = fmaxf(v, x[i]);
    for (int d = warpSize / 2; d > 0; d /= 2) v += __shfl_down(v, d);  // TODO：同上
    if (threadIdx.x % warpSize == 0) lds[threadIdx.x / warpSize] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < blockDim.x / warpSize; ++w) v += lds[w];  // TODO：同上
        out[blockIdx.x] = v;
    }
}
```

```python route=triton
@triton.jit
def partial_max_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)  # TODO：起点换成单位元：tl.full([BLOCK], float("-inf"), tl.float32)
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offsets, mask=offsets < n, other=0.0)  # TODO：没有数的位置也拿单位元
        acc += x  # TODO：换成取大的那个：acc = tl.maximum(acc, x)
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))  # TODO：tl.sum 换成 tl.max

def partial_max(x, groups=None, BLOCK=1024):  # 调用方式同 partial_sum
    full = triton.cdiv(x.numel(), BLOCK)
    out = torch.empty(min(groups or full, full), device=x.device)
    partial_max_kernel[(out.numel(),)](x, out, x.numel(), BLOCK=BLOCK)
    return out
```

用七个长度校验，参考答案是 `torch.amax`：有只有一个数的、不到一个 wave 的、比一轮多一个的（HIP 一轮是 256 × 组数个数，Triton 是 1024 × 组数个），也有要读好多轮的。数都先减去 10，全成了负数：没有数的位置要是拿 0 顶上，0 就成了最大值。

```python
groups = 4 * cus
lengths = [1, 31, 1000, 256 * groups + 1, 1024 * groups + 1, 1 << 20, (1 << 22) + 3]
checks = hg.check(lambda v: two_stage(v - 10, groups, stage=partial_max),  # 数都先减去 10，全是负数
                  lambda v: torch.amax(v - 10), lengths)
```

看输出里的 ✓ 和 ✗：七个长度全 ✓，才拿得到 ★1。TODO 原样时 `partial_max` 算的还是和：只有一个数时和就是最大值，其余六个都 ✗。改好以后，重新运行 `partial_max` 那个单元和这个单元。

### 和 torch 比

★2、★3 和 torch 的 `torch.amax` 比。两边都只读一遍 `x`，读的字节一样多，耗时之比就是有效带宽之比。

```python
result = hg.compare(
    {"torch": lambda: torch.amax(x), "mine": lambda: two_stage(x, groups, stage=partial_max)},
    bytes_moved=4 * n,  # 读一遍 x
)
metrics = result.metrics("mine")
```

看「相对 torch」那一列：mine 那一行不小于 0.8 才有 ★2，不小于 0.95 才有 ★3。不够就换组数：把 `groups` 改成 CU 数的 2、8 或 16 倍，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 原子加每次算得都一样吗？换成随机数 `y = torch.randn(n, device="cuda")`，`atomic_sum(y)[0]` 和 `two_stage(y, 4 * cus)` 各算三遍，再和按 FP64 算的 `y.double().sum()` 比。哪一种每遍都逐位相同？哪一种离 FP64 的答案近？提示：原子加谁先谁后，每次可能不一样；FP32 换个顺序加，舍入就可能不一样。
2. 组数怎么定：`rounds.add({f"fixed_{g}": (lambda g=g: two_stage(x, groups=g * cus)) for g in (1, 2, 8, 16)})` 一次记四轮。哪个组数最快？那时一个线程要加多少个数？和 2-6 里组数只等于 CU 数的那一版比一比。
3. 组里换个合并的办法：HIP 版把 `partial_sum` 里 wave 内交换的那两步换成 LDS 半距树：每个线程先把 `v` 放进 `lds[threadIdx.x]`，每轮前一半的线程加上后一半的数，每轮之后 `__syncthreads()`，最后 `lds[0]` 是这一组的和。Triton 版启动 `partial_kernel` 时多传一个 `num_warps=8`（不写是 4），一个 program 里的 wave 多了，跨 wave 合的活也多了。重做 fixed 那一轮：耗时变了多少？组里怎么合，占这一轮的多少？

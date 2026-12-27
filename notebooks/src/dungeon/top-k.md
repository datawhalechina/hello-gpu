# 副本：Top-K（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

```python
import torch
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
```

```python route=triton
import triton
import triton.language as tl
```

看输出：前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

Top-$K$ 要找出每一行最大的 $K$ 个数，从大到小排好，还要给出它们在第几列，同 `torch.topk(x, K, dim=-1)`。做法是找 $K$ 轮：每一轮求一次最大值，带上它的位置，再把它敲掉。先写一轮。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/top-k/)。

### 最大值带上位置

求最大值是 2-8 的归约。带上位置，合的就是（数，列号）一对，两对里挑一对：数大的赢，一样大时列号小的赢。这条规矩和谁先跟谁比无关，组里怎么合，结果都一样。

HIP 版用 `%%hip` 的 `topk_f32` 写法：kernel 是 `kernel(const float* x, float* values, int64_t* indices, int rows, int cols, int k)`，派 rows 组，第 $g$ 组管第 $g$ 行，这一行的 `k` 个结果写进 `values`、`indices` 的第 $g$ 行；调用写 `kernel(x, k)`，返回 `(values, indices)`。组里合用自带的 `block_argmax(v, i)`，写法同 2-9 的 `block_max`，合的是一对，组里每个线程都拿到结果。Triton 版：`tl.max(x, axis=0, return_indices=True)` 同时给出最大的数和它的位置，一样大时取位置小的。

```hip route=hip row_argmax --preset topk_f32 --entry row_argmax
__global__ void row_argmax(const float* x, float* values, int64_t* indices, int rows, int cols, int k) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；只找最大的一个，k 是 1
    float best = -INFINITY;
    int at = cols;  // 这个线程见过的最大的数，和它在第几列
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        if (row[c] > best) { best = row[c]; at = c; }  // 只在更大时换：一样大时留下列号小的
    block_argmax(best, at);  // 组里合：每个线程都拿到整行最大的数和它的列号
    if (threadIdx.x == 0) { values[blockIdx.x * k] = best; indices[blockIdx.x * k] = at; }
}
```

```python route=triton
@triton.jit
def argmax_kernel(x_ptr, values_ptr, indices_ptr, cols, BLOCK: tl.constexpr):
    g = tl.program_id(0)  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来
    x = tl.load(x_ptr + g * cols + c, mask=c < cols, other=float("-inf"))
    best, at = tl.max(x, axis=0, return_indices=True)  # 最大的数和它的位置；一样大时取位置小的
    tl.store(values_ptr + g, best)
    tl.store(indices_ptr + g, at)

def row_argmax(x, k=1):  # 调用方式同 HIP 版：返回 (values, indices)，每行 k 个；这里只找一个
    values = torch.empty(x.shape[0], k, device=x.device)
    indices = torch.empty(x.shape[0], k, device=x.device, dtype=torch.int64)
    argmax_kernel[(x.shape[0],)](x, values, indices, x.shape[1], BLOCK=triton.next_power_of_2(x.shape[1]))
    return values, indices
```

这一关的数据：16384 行，每行 4096 个数，同 2-9 的大小（$2^{26}$ 个 FP32 数，256 MiB）。先看找到的位置对不对，再和 torch 比：`torch.max(x, dim=-1)` 也是一轮，`torch.topk(x, 8)` 找 8 个。

```python
x = torch.randn(16384, 4096, device="cuda")
values, indices = row_argmax(x, 1)
print(torch.equal(indices[:, 0], torch.argmax(x, dim=-1)))  # 和 torch.argmax 找到的位置一样吗
hg.compare({"torch_max": lambda: torch.max(x, dim=-1), "row_argmax": lambda: row_argmax(x, 1),
            "torch_topk": lambda: torch.topk(x, 8)}, bytes_moved=4 * x.numel())  # 带宽都按读一遍 x 算
```

看输出：True 说明每一行的位置都对。再看「带宽 GB/s」：找一个最大的，你的 row_argmax 和 torch.max 差多少？torch.topk 找 8 个，又慢了几倍？

## 挑战

两件事：先写找 $K$ 轮的 Top-K，再在 16384 × 4096、$K = 8$ 上和 `torch.topk` 比。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/top-k/)的任务卡上。

### 找 K 轮

每一轮都要看整行。一行只从显存读一遍：读进来的数留在寄存器里，$K$ 轮都从寄存器里找。HIP 版一组 256 个线程，每个线程拿 16 个数；Triton 版 `BLOCK` 不小于列数，一个 program 一次读完整行。

改标了 TODO 的地方，一共两处：一是每一轮先在自己手里找最大的，带上它的位置；二是这一轮找到的那个数，要敲掉（换成 $-\infty$），下一轮才找得到下一个。HIP 版第 $j$ 个数在第 `threadIdx.x + j * blockDim.x` 列，管那一列的线程负责敲掉它；Triton 版用 `tl.where`。

```hip route=hip topk --preset topk_f32 --entry topk
__global__ void topk(const float* x, float* values, int64_t* indices, int rows, int cols, int k) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float v[16];  // 每个线程拿 16 个数，只读这一遍，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int j = 0, c = threadIdx.x; j < 16; ++j, c += blockDim.x) v[j] = c < cols ? row[c] : -INFINITY;
    for (int t = 0; t < k; ++t) {  // 第 t 轮找第 t + 1 大的数
        float best = v[0];
        int at = threadIdx.x;  // TODO：这一轮自己手里最大的数和它的列号，现在只看了第一个（16 个都要比）
        block_argmax(best, at);  // 组里合：每个线程都拿到这一轮整行最大的数和它的列号
        if (threadIdx.x == 0) { values[blockIdx.x * k + t] = best; indices[blockIdx.x * k + t] = at; }
        // TODO：把这一轮找到的数敲掉（换成 -INFINITY），下一轮才找得到下一个
    }
}
```

```python route=hip
config = {"block": 256}  # 换配置就改这里，校验和比较都用它；16 × block 要装得下一行
```

```python route=triton
@triton.jit
def topk_kernel(x_ptr, values_ptr, indices_ptr, cols, K: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：整行一次读进来，留在寄存器里
    x = tl.load(x_ptr + g * cols + c, mask=c < cols, other=float("-inf"))
    for t in tl.static_range(K):  # 第 t 轮找第 t + 1 大的数
        best, at = tl.max(x, axis=0), 0  # TODO：位置也要，现在写死成 0（tl.max 加上 return_indices=True）
        tl.store(values_ptr + g * K + t, best)
        tl.store(indices_ptr + g * K + t, at)
        # TODO：把这一轮找到的数敲掉（换成 float("-inf")），下一轮才找得到下一个
```

```python route=triton
def topk(x, k, num_warps=4):  # 调用方式同 HIP 版：返回 (values, indices)，每行 k 个
    values = torch.empty(x.shape[0], k, device=x.device)
    indices = torch.empty(x.shape[0], k, device=x.device, dtype=torch.int64)
    topk_kernel[(x.shape[0],)](x, values, indices, x.shape[1], K=k, BLOCK=triton.next_power_of_2(x.shape[1]),
                               num_warps=num_warps)
    return values, indices

config = {"num_warps": 4}  # 换配置就改这里，校验和比较都用它
```

用七种形状校验，参考答案是 `torch.topk`：列数正好是 8 的、不到一队的、列数不是 2 的幂的、正好 4096 列的、行很多的。查两样：交上来的 8 个数从大到小是不是那 8 个最大的；按交上来的位置去 $x$ 里取，取到的是不是同样 8 个数。一行里两个数一样大时，取哪一个都算对。

```python
K = 8

def picked(v):  # 交上来的数，和按交上来的位置从 v 里取出来的数
    values, indices = topk(v, K, **config)
    return values, v.gather(-1, indices)

checks = hg.check(picked, lambda v: (torch.topk(v, K, dim=-1).values,) * 2,
                  [(1, 8), (3, 31), (5, 1000), (7, 2049), (64, 4096), (300, 777), (1000, 333)])
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时，每一轮找到的都是同一个数，七种都 ✗。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 在 16384 × 4096、$K = 8$ 上和 `torch.topk` 比。带宽都按读一遍 $x$、写出每行 8 个数和 8 个位置算，两边字节数一样，耗时之比就是有效带宽之比。

```python
result = hg.compare({"torch": lambda: torch.topk(x, K, dim=-1), "mine": lambda: topk(x, K, **config)},
                    bytes_moved=4 * x.numel() + 12 * K * x.shape[0])  # 读 x；写 K 个 FP32 数和 K 个 int64 位置
metrics = result.metrics("mine")
```

看「相对 torch」那一列：mine 那一行不小于 0.8 才有 ★2，不小于 3 才有 ★3，也就是比 torch.topk 快 3 倍以上。torch.topk 要把整行过好几遍；一行只读一遍、$K$ 轮都在寄存器里找，才快得了这么多。不够快先查这一点，再换配置：HIP 版把 `config` 的 block 改成 512 或 1024（这时每个线程只用得上 8 个或 4 个位置，可以把 kernel 里的 16 改小再编译）；Triton 版把 `num_warps` 改成 8 或 16。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. $K$ 变大：`topk(x, 32, **config)` 和 `torch.topk(x, 32)` 比，再试 $K = 64$。每多一轮，你的 kernel 多花多少时间？torch.topk 呢？在哪个 $K$ 上被追上？
2. 不要求顺序：`torch.topk(x, 8, sorted=False)` 只保证是最大的 8 个，不排顺序。它比排好顺序的快多少？你的写法按轮次找，天生就是排好的。
3. 只要第 $K$ 大的数：生成文字时的 top-k 采样，把每行比第 $K$ 大的数还小的都换成 $-\infty$，再做 softmax。照 `topk` 写一个 `kth_value`，只写出每行第 8 大的数，用 `hg.check` 和 `torch.topk(v, 8).values[:, -1:]` 比。和 `topk` 比，它省下了什么？

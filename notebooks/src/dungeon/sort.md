# 副本：排序（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。前三项都是 ✓ 才能做实验；再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。这道题的 kernel 按一个 wave 32 个 lane 写，卡片上的 wave 大小应该是 32。

## 动手

把 $x$ 的每一行从小到大排好，同 `torch.sort(x, dim=1).values`。两段：先在 torch 里把双调排序一步一步做一遍，再看 `torch.sort` 在这一关的数据上有多快、启动了哪几个 kernel。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/sort/)。

### 双调排序：一步一步比

双调排序（bitonic sort）每一步都是同一个动作：第 $i$ 个数和第 $i \oplus j$ 个比，比完一个留小的、一个留大的。$k$ 从 2 翻倍到一行的长度，每个 $k$ 里 $j$ 从 $k / 2$ 减半到 1；`i & k` 是 0 的那几段从小到大排，别的段从大到小。这些步是固定的，和数据无关。

```python
def bitonic(v):  # v 的每一行有 2 的幂个数：照双调排序一步一步比，返回排好的 v 和走了几步
    i = torch.arange(v.shape[1], device=v.device)
    k, steps = 2, 0
    while k <= v.shape[1]:
        j = k // 2
        while j > 0:
            other = v[:, i ^ j]  # 第 i 个和第 i ^ j 个比
            keep_min = ((i & k) == 0) == ((i & j) == 0)  # 这一对里，该留小的那个
            v = torch.where(keep_min, torch.minimum(v, other), torch.maximum(v, other))
            j, steps = j // 2, steps + 1
        k *= 2
    return v, steps
```

```python
v = torch.randn(4, 256, device="cuda")
y, steps = bitonic(v)
print(f"一行 256 个数，{steps} 步；和 torch.sort 排的一样吗：{torch.equal(y, torch.sort(v, dim=1).values)}")
```

看输出：256 个数走 36 步，是 8 × 9 / 2（256 是 2 的 8 次方）。结果和 `torch.sort` 逐位相同：排序只挪动数，不改它们。

### torch.sort 有多快

这一关的数据：131072 行，每行 256 个随机数，128 MiB。读一遍、写一遍，和拷贝一样多的字节；拿 `copy_` 作对照。

```python
x = torch.randn(131072, 256, device="cuda")
out, copied = torch.empty_like(x), torch.empty_like(x)
board = hg.compare({"torch": lambda: torch.sort(x, dim=1), "copy": lambda: copied.copy_(x)},
                   bytes_moved=8 * x.numel())  # 带宽都按读一遍 x、写一遍算
trace = hg.trace({"torch.sort": lambda: torch.sort(x, dim=1)}, plot=False)
```

看两处。表里 torch 那一行比 copy 慢几倍？trace 里 `torch.sort` 启动了几个 kernel：按 PyTorch 2.9.0 的源码，它先把 $x$ 拷进 values，再给 indices 填上 0、1、2……，然后连 values 带 indices 原地排。它总要交出每个数原来的位置（int64），一个数至少搬 40 字节；你的 kernel 只排数，一个数 8 字节。

## 挑战

一个 wave 排一行：一行最多 256 个数，32 个 lane 每个拿 8 个，全程在寄存器里排，不经过 LDS。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/sort/)的任务卡上。

### 一个 wave 排一行

HIP 版用 2-9 的 `rows_f32` 写法：派 rows 组，第 $g$ 组排第 $g$ 行，`out` 和 $x$ 一样大；一组一个 wave，`config` 的 block 是 32。第 $r$ 个寄存器放这一行的第 $32r + \text{lane}$ 个数，一行不满 256 个时，补的位置放 $+\infty$，排完都在最后，不写回去。$j \ge 32$ 的几步，另一个数就在这个 lane 的第 $r \oplus (j / 32)$ 个寄存器里；$j < 32$ 的几步，它在 `lane ^ j` 的同一个寄存器里。

Triton 版一个 program 排一行：一行读进来补到 `BLOCK = 256` 个（补的放 $+\infty$），`tl.static_range` 让编译器把每一步都展开；第 $i$ 个数的另一个是第 $i \oplus 2^t$ 个。

改标了 TODO 的那一行：现在 `other` 拿的是自己，跨 lane 的那几步（HIP 版）、每一步（Triton 版）都等于没比。

```hip route=hip sort_rows --preset rows_f32 --entry sort_rows
__global__ void sort_rows(const float* x, float* out, int rows, int cols) {  // 一组一个 wave 排一行：最多 256 个数
    int lane = threadIdx.x, base = blockIdx.x * cols;
    float v[8], w[8];  // 第 r 个寄存器是这一行的第 32r + lane 个数
    for (int r = 0; r < 8; ++r) v[r] = 32 * r + lane < cols ? x[base + 32 * r + lane] : INFINITY;  // 补的放 +∞，排完在最后
    for (int k = 2; k <= 256; k *= 2)  // 双调排序：先排好 2 个一段，再 4 个一段……最后整行
        for (int j = k / 2; j > 0; j /= 2) {  // 这一步，第 e 个数和第 e ^ j 个比
            for (int r = 0, e = lane; r < 8; ++r, e += 32) {
                float other = j < 32 ? v[r] : v[r ^ (j / 32)];  // TODO：j < 32 时，另一个数在 lane ^ j 的同一个寄存器里
                w[r] = ((e & k) == 0) == ((e & j) == 0) ? fminf(v[r], other) : fmaxf(v[r], other);  // 这一对里留小的还是大的
            }
            for (int r = 0; r < 8; ++r) v[r] = w[r];
        }
    for (int r = 0; r < 8; ++r) if (32 * r + lane < cols) out[base + 32 * r + lane] = v[r];
}
```

```python route=hip
config = {"block": 32}  # 一组一个 wave；校验和比较都用它
```

```python route=triton
@triton.jit
def sort_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr, LOG: tl.constexpr):  # 一个 program 排一行，BLOCK = 2^LOG
    i = tl.arange(0, BLOCK)
    base = tl.program_id(0) * cols
    v = tl.load(x_ptr + base + i, mask=i < cols, other=float("inf"))  # 补的放 +∞，排完都在最后
    for s in tl.static_range(1, LOG + 1):  # k = 2^s：先排好 2 个一段，再 4 个一段……最后整行
        for t in tl.static_range(s - 1, -1, -1):  # j = 2^t：k / 2、k / 4……1
            other = v  # TODO：第 i 个数要和第 i ^ 2^t 个比：用 tl.gather 把它拿过来
            keep_min = ((i >> s) & 1) == ((i >> t) & 1)  # 这一对里，该留小的那个
            v = tl.where(keep_min, tl.minimum(v, other), tl.maximum(v, other))
    tl.store(out_ptr + base + i, v, mask=i < cols)
```

```python route=triton
def sort_rows(x, out=None, num_warps=1):  # 调用方式同 HIP 版：一个 program 排一行，最多 256 个数
    out = torch.empty_like(x) if out is None else out
    sort_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=256, LOG=8, num_warps=num_warps)
    return out

config = {"num_warps": 1}  # 一个 program 几个 wave；校验和比较都用它
```

用七种形状校验：一行只有一个数的、不满一个 wave 的（3 个、31 个）、正好 32 个的、不是 2 的幂的（100 个、255 个）、正好 256 个的都有。排序只挪动数，参考答案 `torch.sort` 的结果要逐位相同，`atol`、`rtol` 都是 0；`guard=True` 还查有没有写到输出外面。

```python
shapes = [(1, 1), (1000, 3), (7, 31), (33, 32), (64, 100), (300, 255), (2049, 256)]
checks = hg.check(lambda x, out: sort_rows(x, out=out, **config), lambda x: torch.sort(x, dim=1).values, shapes,
                  atol=0, rtol=0, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时只有一行一个数的那种碰巧对。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 用动手里的 $x$：131072 × 256。

```python route=hip
board = hg.compare({"torch": lambda: torch.sort(x, dim=1), "copy": lambda: copied.copy_(x),
                    "mine": sort_rows.prepare(x, out=out, **config)}, bytes_moved=8 * x.numel())
metrics = board.metrics("mine")
moves = hg.exchanges(sort_rows)  # 跨 lane 换数的指令（3-6）
```

```python route=triton
board = hg.compare({"torch": lambda: torch.sort(x, dim=1), "copy": lambda: copied.copy_(x),
                    "mine": lambda: sort_rows(x, out=out, **config)}, bytes_moved=8 * x.numel())
metrics = board.metrics("mine")
compiled = sort_kernel[(1,)](x, out, x.shape[1], BLOCK=256, LOG=8, num_warps=config["num_warps"])  # 编好的 kernel
moves = hg.exchanges(compiled)  # 跨 lane 换数的指令（3-6）
```

看 mine 那一行：「相对 torch」不小于 1，才有 ★2；「带宽 GB/s」不小于 copy 那一行的八成，才有 ★3。再看换数的指令：

- HIP 版：TODO 改好以后是 `__shfl_xor`，编出来是 `ds_bpermute_b32`，每条都要等 LDS 的硬件送回来。$k$、$j$ 两层循环编译器没有展开，汇编里只写了一份，36 步里跨 lane 的 30 步各走一遍。
- Triton 版：`tl.gather` 不知道另一个数在不在同一个 lane 里，每一步每个数都是一条 `ds_bpermute_b32`。

两个方向，可以只做一个，也可以都做：跨 lane 那一步换成 DPP 和 `v_permlanex16_b32`（3-6 的 `row_xmask`）；换一种放法，让一个 lane 拿几个挨着的数，跨 lane 的步数就少了（副本页的图）。Triton 版先看 `tl.sort`：它也是双调排序，换数用的是哪几条指令？改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 一行 1024 个数：一组 4 个 wave，每个 lane 还是 8 个。$j < 256$ 的几步都在一个 wave 里；$j \ge 256$ 的两步，另一个数在别的 wave 上，要放进 LDS、`__syncthreads()` 以后再读。HIP 版的 `config` 改成 block 128；Triton 版 `BLOCK = 1024`、`LOG = 10`，再试 `num_warps` 1 和 4。和 `torch.sort` 比，差距变了吗？
2. 带上位置：`torch.sort` 还交出每个数原来在第几列。照 `torch.sort(x, dim=1).indices` 写一个 `argsort`：每个数带着它的列号一起换、一起比（列号用 FP32 存，256 以内的整数 FP32 存得下），`out` 里写列号。一对里两个数一样大时，留哪个列号都算对。换数的指令多了几条？
3. 一共几步要跨 lane：HIP 版改成一个 lane 拿 8 个挨着的数（第 $r$ 个寄存器是第 $8 \times \text{lane} + r$ 个），哪几步不用跨 lane 了？先照副本页的图数一数，再用 `hg.exchanges` 对一对。Triton 版把 `tl.sort` 用的 `num_warps` 从 1 改成 2、4，读写 LDS 和 barrier 从哪一步开始出现？

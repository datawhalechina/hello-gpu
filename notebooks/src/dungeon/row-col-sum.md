# 副本：行求和与列求和（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查，再打一张 GPU 卡片：后面要用到 wave 大小。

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

看输出里两处。前三项都是 ✓ 才能做实验；再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 wave 大小，是一起行动的一队有几个线程。

## 动手

同一张表，按行加得到每一行的和，按列加得到每一列的和。两个方向都只把表读一遍，读的字节一样多。两段：先看表在显存里怎么排，再照着行求和的写法做一次列求和，看它慢在哪。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/row-col-sum/)。

### 表在显存里怎么排

这一关的 `x` 有 1024 行、65536 列，一共 $2^{26}$ 个 -8 到 8 的整数，存成 FP32，256 MiB。数都是小整数：加到哪一步都远小于 $2^{24}$，FP32 能精确表示，按什么顺序加，结果都逐位相同。

PyTorch 按行存：一行接一行排成一长串，第 $r$ 行第 $c$ 列是第 $r \times 65536 + c$ 个数。一队线程同时读一次，读到的数在显存里离得多远，取决于它们沿着哪个方向排开。

```python
x = torch.randint(-8, 9, (1024, 65536), device="cuda", dtype=torch.float32)
print(x.stride())  # 往下一行隔几个数，往右一列隔几个数
lane = torch.arange(card["wave"])  # 一队线程的编号
for how, at in (("一队读同一行相邻的列", 0 * 65536 + lane), ("一队读同一列相邻的行", lane * 65536 + 0)):
    print(f"{how}：{card['wave']} 个数散在 {4 * int(at.max() - at.min() + 1)} 字节里")
```

看输出。沿着一行读，一队的数挨在一起，正好是连续的一小段；顺着一列读，相邻两个数隔着一整行，256 KiB。

再看 torch 的两个方向。`hg.compare` 把两次求和都按读一遍 `x` 算带宽：

```python
hg.compare({"torch_rows": lambda: x.sum(dim=1), "torch_cols": lambda: x.sum(dim=0)}, bytes_moved=4 * x.numel())
```

看「带宽 GB/s」那一列：两个方向的带宽差得多吗？和 2-4 测的峰值带宽比一比。

### 一组管一列

照 2-8、2-9 的写法：一个输出交给一组线程，组里的线程分着读，再在组里合起来。用在列求和上，就是第 $g$ 组管第 $g$ 列，组里的线程从上往下分着读这一列。

HIP 版用 `%%hip` 的 `group_out_f32` 写法：kernel 是 `kernel(const float* x, float* out, int rows, int cols)`，`out` 由调用的人给，它有几个数就派几组，第 $g$ 组写 `out[g]`；组里合用自带的 `block_sum`，同 2-9。还有一种写法 `thread_out_f32`：`out` 有几个数就派几个线程，第 $i$ 个线程写 `out[i]`，挑战里要用到。Triton 版：第 $g$ 个 program 管第 $g$ 列，一次往下读 `BLOCK` 行。

```hip route=hip col_by_group --preset group_out_f32 --entry col_by_group
__global__ void col_by_group(const float* x, float* out, int rows, int cols) {
    int c = blockIdx.x;  // 第 g 组管第 g 列
    float v = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) v += x[r * cols + c];  // 组里的线程分着往下读这一列
    v = block_sum(v);  // 组里合起来，每个线程都拿到这一列的和
    if (threadIdx.x == 0) out[c] = v;
}
```

```python route=triton
@triton.jit
def col_by_group_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    c = tl.program_id(0)  # 第 g 个 program 管第 g 列
    acc = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(0, rows, BLOCK):  # 一次往下读 BLOCK 行
        r = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + r * cols + c, mask=r < rows, other=0.0)
    tl.store(out_ptr + c, tl.sum(acc, axis=0))

def col_by_group(x, out, BLOCK=1024):  # 调用方式同 HIP 版：一个 program 管一列，派「列数」个
    col_by_group_kernel[(x.shape[1],)](x, out, x.shape[0], x.shape[1], BLOCK=BLOCK)
    return out
```

两个版本的调用一样：`col_by_group(x, out=out)`，结果写进 `out`。先看算得对不对，再和 torch 比：

```python
col_out = torch.empty(x.shape[1], device="cuda")
print(torch.equal(col_by_group(x, out=col_out), x.sum(dim=0)))  # 整数怎么加都精确：要逐位相同
hg.compare({"torch": lambda: x.sum(dim=0), "col_by_group": lambda: col_by_group(x, out=col_out)},
           bytes_moved=4 * x.numel())
```

看输出：True 说明算对了。再看「相对 torch」那一列：读的字节一样多，慢了几倍？一组的线程往下读同一列，同一时刻读到的数相隔一整行。

## 挑战

两件事：写一个行求和、一个列求和，都要算对；再在这张 1024 × 65536 的表上和 torch 比有效带宽。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/row-col-sum/)的任务卡上。

### 两个方向都写对

行求和一组管一行，列求和一个线程管一列。HIP 版的行求和用 `group_out_f32`，列求和用 `thread_out_f32`：第 $i$ 个线程写 `out[i]`，派 $\lceil \text{out 的个数} \,/\, \text{block} \rceil$ 组，多出来的线程什么也不写。Triton 版的列求和，一个 program 管 `BLOCK` 列，一个位置管一列。

改标了 TODO 的地方：行求和现在每个线程只读一个数，列求和的下标还没写对。

```hip route=hip row_sum --preset group_out_f32 --entry row_sum
__global__ void row_sum(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行
    float v = 0.0f;
    if (threadIdx.x < cols) v = row[threadIdx.x];  // TODO：现在每个线程只读一个数。改成循环，组里的线程分着把这一行读完
    v = block_sum(v);  // 组里合起来，每个线程都拿到这一行的和
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}
```

```hip route=hip col_sum --preset thread_out_f32 --entry col_sum
__global__ void col_sum(const float* x, float* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;  // 第 c 个线程管第 c 列：相邻的线程管相邻的列
    if (c >= cols) return;  // 多出来的线程没有列可管
    float v = 0.0f;
    for (int r = 0; r < rows; ++r) v += x[c * rows + r];  // TODO：第 r 行第 c 列在 x 里排第几个？
    out[c] = v;
}
```

```python route=triton
@triton.jit
def row_sum_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = x_ptr + tl.program_id(0) * cols  # 第 g 个 program 管第 g 行
    c = tl.arange(0, BLOCK)  # 一次读 BLOCK 个挨着的数
    acc = tl.load(row + c, mask=c < cols, other=0.0)  # TODO：现在只读了前 BLOCK 列。改成循环，一段一段读完这一行
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, axis=0))

@triton.jit
def col_sum_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # 第 g 个 program 管 BLOCK 列：相邻的位置管相邻的列
    acc = tl.zeros([BLOCK], tl.float32)
    for r in tl.range(0, rows):  # 从上往下一行一行加
        acc += tl.load(x_ptr + c * rows + r, mask=c < cols, other=0.0)  # TODO：第 r 行第 c 列在 x 里排第几个？
    tl.store(out_ptr + c, acc, mask=c < cols)
```

```python route=triton
def row_sum(x, out, BLOCK=1024):  # 调用方式同 HIP 版：一个 program 管一行，派「行数」个
    row_sum_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=BLOCK)
    return out

def col_sum(x, out, BLOCK=256):  # 一个 program 管 BLOCK 列，派 ⌈列数 / BLOCK⌉ 个
    col_sum_kernel[(triton.cdiv(x.shape[1], BLOCK),)](x, out, x.shape[0], x.shape[1], BLOCK=BLOCK)
    return out
```

用七种形状校验，参考答案是 torch 的 `sum`：只有一个数的、只有一行的、只有一列的、不到一队的、列数比一组线程多一个的、列数比 1024 多的、行很多列很少的。`hg.check` 给的是随机小数，先乘 4 取整，换成整数：怎么加都精确，结果要逐位相同。`guard=True` 同 2-2，还查有没有写到输出外面、有没有没写到的位置。

```python
def whole(v):  # 随机小数乘 4 取整：小整数怎么加都精确
    return torch.round(4 * v)

shapes = [(1, 1), (1, 5000), (1000, 1), (3, 31), (64, 4097), (300, 1777), (2000, 65)]
by_row = hg.check(lambda v, out: row_sum(whole(v), out=out), lambda v: whole(v).sum(dim=1), shapes,
                  guard=True, rtol=0, atol=0)
by_col = hg.check(lambda v, out: col_sum(whole(v), out=out), lambda v: whole(v).sum(dim=0), shapes,
                  guard=True, rtol=0, atol=0)
checks = by_row + by_col  # 两份合成一份交上去：14 个都 ✓ 才拿得到 ★1
```

看输出里的 ✓ 和 ✗：两份各七个形状，全 ✓ 才拿得到 ★1。TODO 原样时 14 个里碰巧对 7 个：行求和每个线程只读一个数，列数不超过一次读的个数（HIP 版一组 256 个线程，Triton 版 `BLOCK` 是 1024）的四种形状碰巧对；列求和下标反了，只有一行、只有一列的三种形状碰巧对。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 在这张 1024 × 65536 的表上，分别和 torch 的 `x.sum(dim=1)`、`x.sum(dim=0)` 比。两边都只读一遍 `x`，耗时之比就是有效带宽之比。

```python
row_out, col_out = torch.empty(x.shape[0], device="cuda"), torch.empty(x.shape[1], device="cuda")
row_cmp = hg.compare({"torch": lambda: x.sum(dim=1), "mine": lambda: row_sum(x, out=row_out)}, bytes_moved=4 * x.numel())
col_cmp = hg.compare({"torch": lambda: x.sum(dim=0), "mine": lambda: col_sum(x, out=col_out)}, bytes_moved=4 * x.numel())
metrics = row_cmp.metrics("mine", prefix="row_") | col_cmp.metrics("mine", prefix="col_")  # 行的数加 row_，列的加 col_
```

看两张表的「相对 torch」：行求和那张不小于 0.8 才有 ★2，列求和那张也不小于 0.8 才有 ★3。哪一张不够，就回头看那个方向：一队线程同一时刻读的数，在显存里挨着吗？

## 交成绩

<!-- lab:submit -->

## 练习

换一张表：`y = torch.randint(-8, 9, (65536, 1024), device="cuda", dtype=torch.float32)`，一样是 $2^{26}$ 个数，65536 行、1024 列。

1. 列少行多：`col_sum(y, out=...)` 一共只有 1024 个线程在干活，和 `y.sum(dim=0)` 比慢多少？改法同 2-8 的两阶段：把行切成 `S` 段，每段各自求一遍列和，再把 `S` 份加起来。HIP 版还用 `thread_out_f32`：`out` 开成 `(S, 1024)`，kernel 里写死 `S`（比如 `const int S = 64;`），第 `i` 个线程管第 `i / cols` 段的第 `i % cols` 列，最后 `out.sum(dim=0)`；Triton 版派 `(⌈1024 / BLOCK⌉, S)` 个 program，`tl.program_id(1)` 是第几段。
2. 行求和也排反一次：一个线程管一行，自己从左往右加完这一行。HIP 版用 `thread_out_f32`，第 $r$ 个线程加 `x[r * cols + c]`；Triton 版一个 program 管 `BLOCK` 行，一个位置管一行，每次往右读一列。在 `y` 上和你的 `row_sum` 比：两种都有 65536 份活可分，差的只是一队线程同一时刻读的数离得多远。
3. 换配置：HIP 版给 `row_sum`、`col_sum` 传 `block=128`、`512` 或 `1024`；Triton 版改 `BLOCK`，或者给 kernel 多传一个 `num_warps=8`。记下两个方向各自最快的配置，和 torch 差多少。

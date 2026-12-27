# 副本：稀疏矩阵向量乘（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查，再打一张 GPU 卡片。

```python
import warnings

import torch
import hello_gpu as hg

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")  # torch 的稀疏张量还标着 beta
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

稀疏矩阵向量乘（SpMV）：$y = Ax$，$A$ 的格子大多是 0，只存不是 0 的那些。两段：先看 CSR 怎样存一个稀疏矩阵、$y$ 怎样从三个数组算出来；再造两个大矩阵，看行长差多少，torch 在上面有多快。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/spmv/)。

### CSR：三个数组

CSR 按行存：`val` 是不为 0 的数，一行接一行；`col` 是它们各在第几列；第 $i$ 行是 `val`、`col` 的第 `row_ptr[i]` 到 `row_ptr[i + 1] - 1` 个。

```python
a = torch.tensor([[0, 5, 0, 0], [0, 0, 0, 0], [2, 0, 7, 1], [0, 0, 4, 0.0]])  # 4 × 4，第 1 行是空的
s = a.to_sparse_csr()
row_ptr, col, val = s.crow_indices().int(), s.col_indices().int(), s.values()
print("row_ptr", row_ptr.tolist(), "  col", col.tolist(), "  val", val.tolist())
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
row = torch.repeat_interleave(torch.arange(4), (row_ptr[1:] - row_ptr[:-1]).long())  # 每个数在第几行
y = torch.zeros(4).index_add_(0, row, val * x[col.long()])  # 第 i 行：这一段的 val 乘上 x 的对应几个，加起来
print("按 CSR 算", y.tolist(), "  稠密的 a @ x", (a @ x).tolist())
```

看输出。`row_ptr` 是 [0, 1, 1, 4, 5]：第 1 行从 1 到 1，是空的；第 2 行从 1 到 4，有 3 个数。`x[col]` 按列号去 $x$ 里取，取哪几个由数据决定，这就是不规则访存。两种算法算出的 $y$ 一样。

### 两种矩阵

两个大矩阵都是方阵，$x$ 和 $y$ 一样长。规整的：2048 × 2048 的网格上的五点差分，每个点和上下左右相连，419 万行，每行最多 5 个数，列号都挨着对角线。

```python
def stencil(n):  # n × n 网格上的五点差分：第 p 行是点 p 和它上下左右的点
    p = torch.arange(n * n, device="cuda")
    i, j = p // n, p % n
    cand = torch.stack([p - n, p - 1, p, p + 1, p + n], 1)  # 每行最多 5 个列号，从小到大
    keep = torch.stack([i > 0, j > 0, torch.ones_like(i, dtype=torch.bool), j < n - 1, i < n - 1], 1)  # 出了网格的不要
    row_ptr = torch.cat([p.new_zeros(1), keep.sum(1).cumsum(0)]).int()
    col = cand[keep]
    val = torch.where(col == p.repeat_interleave(keep.sum(1)), 4.0, -1.0)  # 对角线上是 4，邻居是 -1
    return row_ptr, col.int(), val, torch.randn(n * n, device="cuda")  # 最后一个是 x
```

行长悬殊的：105 万行，每行的长度按幂律抽，长度不小于 $t$ 的行占 $(8 / t)^{1.5}$，最长 65536 个。多数行十来个，超过 512 个的约 2000 行；列号随机，行内从小到大。

```python
def skewed(rows, longest):  # 行长按幂律抽：长度不小于 t 的占 (8 / t)^1.5，最长 longest 个
    lengths = (8 * (1 - torch.rand(rows, device="cuda")) ** (-2 / 3)).long().clamp(max=longest)
    row = torch.repeat_interleave(torch.arange(rows, device="cuda"), lengths)  # 每个数在第几行
    key = row * rows + torch.randint(0, rows, row.shape, device="cuda")  # 列号随机；按 key 排，行内从小到大
    row_ptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).int()
    col = (key.sort().values % rows).int()
    return row_ptr, col, torch.randn(col.numel(), device="cuda"), torch.randn(rows, device="cuda")
```

```python
regular = stencil(2048)  # 419 万行
skew = skewed(1 << 20, 1 << 16)  # 105 万行，最长的一行最多 65536 个
for name, (row_ptr, col, val, x) in (("规整的", regular), ("行长悬殊的", skew)):
    lengths = (row_ptr[1:] - row_ptr[:-1]).float()
    print(f"{name}：{lengths.numel()} 行，{col.numel()} 个数；每行平均 {lengths.mean():.1f} 个，"
          f"最长 {int(lengths.max())} 个，超过 512 个的有 {int((lengths > 512).sum())} 行")
```

看输出。规整的矩阵每行 3～5 个，平均不到 5 个；行长悬殊的矩阵平均二十来个，可最长的一行有好几万个。

SpMV 至少要把 `val`、`col`、`row_ptr`、$x$ 各读一遍，$y$ 写一遍。比快慢时拿拷贝同样多的字节作对照：拷贝是这张卡搬数据的速度。torch 也会算：$A$ 存成 torch 的 CSR 张量，`A @ x`。

```python
def bytes_of(row_ptr, col):  # 最少要搬的字节：val、col、row_ptr、x 各读一遍，y 写一遍（方阵：x、y 都和行数一样长）
    rows = row_ptr.numel() - 1
    return 8 * col.numel() + 4 * (rows + 1) + 8 * rows
```

```python
def board(row_ptr, col, val, x, lines):  # 一张表：copy、torch（这版 PyTorch 走得通时）和 lines 里的几行
    n = bytes_of(row_ptr, col)
    src, dst = torch.empty(n // 8, device="cuda"), torch.empty(n // 8, device="cuda")  # 读、写各 n / 2 字节
    table = {"copy": lambda: dst.copy_(src)}
    try:
        A = torch.sparse_csr_tensor(row_ptr, col, val, (x.numel(), x.numel()))
        A @ x  # 先试一次
        table["torch"] = lambda: A @ x
    except RuntimeError as error:
        print("这版 PyTorch 在这张卡上走不通稀疏矩阵乘向量：", str(error).strip().splitlines()[0])
    return hg.compare(table | lines, bytes_moved=n, baseline="copy")

regular_board, skew_board = board(*regular, {}), board(*skew, {})
```

看两张表的「相对 copy」：torch 在规整的矩阵上有拷贝的几成？在行长悬殊的矩阵上呢？要是印着「走不通」，表里只有 copy，后面照样能做。

torch 启动了哪个 kernel？用 2-5 的 `hg.trace` 看一眼名字。

```python
if "torch" in skew_board.timings:  # torch 走得通时才看
    A = torch.sparse_csr_tensor(*skew[:3], (skew[3].numel(),) * 2)
    trace = hg.trace({"torch": lambda: A @ skew[3]}, plot=False)
```

看 kernel 的名字。参考机器上（ROCm 10.0.0）印出来的是 `csrmvn_adaptive_kernel`，前面还有几次拷贝：名字里写着 adaptive，走的是 rocSPARSE 的 CSR-Adaptive（副本页的出处里有）。在 rocSPARSE 6.4 的源码里，PyTorch 这样调用时走的是 `csrmvn_general_kernel`：按平均每行几个数，给一行派 2、4、8、16 或 32 个 lane，派几个写在完整名字的尖括号里，第二个数就是。表里印的是去掉尖括号的短名字，完整的名字在 `trace.lines["torch"]["gpu"]` 每个事件的 `name` 里。一行派几个 lane，正是挑战要你定的事。你的 ROCm 版本可能不一样，以印出来的名字为准。

## 挑战

写 `spmv`：$y = Ax$，$A$ 存成 CSR。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/spmv/)的任务卡上。

### 几个 lane 算一行

HIP 版用 `--preset spmv_f32`：kernel 是 `kernel(row_ptr, col, val, x, y, rows, cols)`，源码里写 `constexpr int BM`（一组算 $y$ 的几行），组数是 $\lceil \text{rows} / \mathrm{BM} \rceil$；调用写 `spmv(row_ptr, col, val, x)`，返回 $y$。`row_ptr`、`col` 是 int32，`val`、`x` 是 FP32。每行派 `g = blockDim.x / BM` 个 lane，隔着 `g` 个读这一行，各攒一部分和：$\mathrm{BM}$ 是 4、`config` 的 block 是 128 时，一个 wave 算一行。block 要是 32 的倍数；这种写法也带着 2-9 的 `block_sum`。

Triton 版一个 program 算 $y$ 的 $\mathrm{BM}$ 行，每行 $G$ 格，`acc` 是 $\mathrm{BM} \times G$：每一圈读每行接着的 $G$ 个，最后 `tl.sum(acc, axis=1)` 把一行的 $G$ 格加起来。

改标了 TODO 的地方。HIP 版：$g$ 个 lane 的部分和还没合，写进 $y$ 的只是 lane 0 自己那一份。Triton 版：循环只走了一圈，一行只读了前 $G$ 个。

```hip route=hip spmv --preset spmv_f32 --entry spmv
constexpr int BM = 4;  // 一组算 y 的 BM 行：每行 blockDim.x / BM 个 lane（2 的幂，不超过 32）
__global__ void spmv(const int* row_ptr, const int* col, const float* val, const float* x, float* y, int rows, int cols) {
    int g = blockDim.x / BM, row = blockIdx.x * BM + threadIdx.x / g, lane = threadIdx.x % g;  // 第 row 行的第 lane 个
    float sum = 0.0f;
    if (row < rows)
        for (int k = row_ptr[row] + lane; k < row_ptr[row + 1]; k += g) sum += val[k] * x[col[k]];  // g 个 lane 隔着 g 个读
    // TODO：这一行的 g 个 lane 各有一部分和，要合成一个
    if (lane == 0 && row < rows) y[row] = sum;
}
```

```python route=hip
config = {"block": 128}  # 一组几个线程：每行的 lane 数是 block / BM；校验和比较都用它
```

```python route=triton
@triton.jit
def spmv_kernel(row_ptr, col, val, x, y, rows, BM: tl.constexpr, G: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 y 的 BM 行
    start = tl.load(row_ptr + r, mask=r < rows, other=0)
    end = tl.load(row_ptr + r + 1, mask=r < rows, other=0)  # 第 r 行是 val、col 的第 start 到 end - 1 个
    acc = tl.zeros((BM, G), dtype=tl.float32)  # 一行 G 格，每格攒一部分和
    for t in range(0, G, G):  # TODO：一行可能比 G 长，要一直走到这 BM 行里最长的那一行
        k = start[:, None] + t + tl.arange(0, G)[None, :]
        inside = k < end[:, None]
        c = tl.load(col + k, mask=inside, other=0)
        acc += tl.load(val + k, mask=inside, other=0.0) * tl.load(x + c, mask=inside, other=0.0)
    tl.store(y + r, tl.sum(acc, axis=1), mask=r < rows)
```

```python route=triton
def spmv(row_ptr, col, val, x, out=None, BM=64, G=8, num_warps=4):  # 调用方式同 HIP 版
    rows = row_ptr.numel() - 1
    out = torch.empty(rows, device=x.device) if out is None else out
    spmv_kernel[(triton.cdiv(rows, BM),)](row_ptr, col, val, x, out, rows, BM=BM, G=G, num_warps=num_warps)
    return out

config = {"BM": 64, "G": 8, "num_warps": 4}  # 换配置就改这里：BM、G 都要是 2 的幂；校验和比较都用它
```

用七种形状校验：`hg.check` 给的随机矩阵 `a` 里，绝对值大于 2 的留下，第 0、64、128……行整行留下，再存成 CSR 交给 `spmv`。这样空行、只有一个数的行、十万个数的一行、上万行都很短的都有。参考答案按 FP64 乘再转回 FP32；一行几千、几万个数，换个顺序加，舍入就不一样，误差放到 `atol = 1e-3`、`rtol = 1e-4`，同 3-6。`guard=True` 还查有没有写到 $y$ 外面。

```python
def kept(a):  # 绝对值大于 2 的留下；第 0、64、128……行整行留下（长行）
    keep = (a.abs() > 2) | (torch.arange(a.shape[0], device=a.device) % 64 == 0)[:, None]
    return torch.where(keep, a, 0.0)

def run(a, x, out):  # 先把 a 存成 CSR，再交给你的 spmv
    s = kept(a).to_sparse_csr()
    return spmv(s.crow_indices().int(), s.col_indices().int(), s.values(), x, out=out, **config)

shapes = [[(1, 1), 1], [(1, 100000), 100000], [(1000, 3), 3], [(33, 65), 65], [(777, 1000), 1000],
          [(2049, 4097), 4097], [(100000, 7), 7]]  # 每一种：a 的形状、x 的长度
checks = hg.check(run, lambda a, x: (kept(a).double() @ x.double()).float(), shapes, atol=1e-3, rtol=1e-4,
                  guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时，HIP 版只有一行一个数的那种碰巧对；Triton 版一行只读前 $G = 8$ 个，1 列、3 列、7 列的三种也对。改好以后，重新运行改过的单元和这个单元。

### 和拷贝比

★2、★3 用动手里的两个矩阵，各一张表：copy、torch（走得通时）和你的 mine。

```python route=hip
def mine(row_ptr, col, val, x):  # 准备好的无参函数：计时只算 kernel
    out = torch.empty(row_ptr.numel() - 1, device="cuda")
    return {"mine": spmv.prepare(row_ptr, col, val, x, out=out, **config)}
```

```python route=triton
def mine(row_ptr, col, val, x):  # 无参函数：每次调用启动一次 kernel
    out = torch.empty(row_ptr.numel() - 1, device="cuda")
    return {"mine": lambda: spmv(row_ptr, col, val, x, out=out, **config)}
```

```python
regular_board = board(*regular, mine(*regular))
skew_board = board(*skew, mine(*skew))
metrics = regular_board.metrics("mine") | skew_board.metrics("mine", prefix="skew_")  # 行长悬殊的表，名字前加 skew_
```

看两张表里 mine 那一行的「相对 copy」：规整的不小于 0.6，才有 ★2；行长悬殊的不小于 0.4，才有 ★3。

- 规整的矩阵每行最多 5 个：一个 wave 算一行，32 个 lane 里只有 5 个有事干。HIP 版把 $\mathrm{BM}$ 改大，让一行的 lane 少一些（例如 block 256、$\mathrm{BM}$ 64，一行 4 个）；Triton 版先试 $G$ 和 $\mathrm{BM}$。
- 行长悬殊的矩阵：最长的几行有上万个数，派给它的那几个 lane 要走上千步，别的 wave 早就做完了。比一组线程还长的行，可以让整组一起读，再用 `block_sum` 合（HIP 版）；Triton 版可以把这几行挑出来，整个 program 一次读一大段。

改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 一个 lane 一行：HIP 版把 $\mathrm{BM}$ 改成和 block 一样大（$g = 1$），Triton 版把 $G$ 改成 1，再比两张表。行长悬殊的矩阵上慢了多少倍？最长的那一行，一个 lane 要独自走 65536 步。
2. torch 走的哪种算法：动手里 `hg.trace` 印出的名字是 `csrmvn_general_kernel` 时，完整名字（`trace.lines["torch"]["gpu"]` 里的 `name`）尖括号里的第二个数就是 rocSPARSE 给一行派的 lane 数。按副本页的表，用两个矩阵每行平均几个数算一算它该派几个，和名字对得上吗？把你的 kernel 也改成一样的 lane 数，在行长悬殊的矩阵上，和 torch 差多少？名字是 `csrmvn_adaptive_kernel` 时（参考机器上就是），看 `hg.trace` 那张表：这个 kernel 的耗时占这一行从开始到算完的几成？只拿它的耗时和 mine 比，差多少？
3. $x$ 的读：把 `skewed` 里的列号换成离对角线不远的，例如 `(row + torch.randint(-1000, 1001, row.shape, device="cuda")) % rows`，行长不变。mine 快了多少？$x$ 有 4 MiB，放得进 L2；列号随机时，相邻两个数读的 $x$ 多半不在同一个缓存行里。

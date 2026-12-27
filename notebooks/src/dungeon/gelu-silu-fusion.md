# 副本：GELU / SiLU 融合（实验室）

<!-- lab:header -->

## 准备

两条路线都要写 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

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

看输出：前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

门控激活：门 $g$ 和值 $u$ 一样大，输出 $y = \operatorname{act}(g) \cdot u$。$\operatorname{act}$ 是 SiLU 时叫 SwiGLU，是 GELU 时叫 GeGLU。$g$、$u$ 拼在一个 Tensor $h$ 里，每行前一半列是 $g$，后一半是 $u$。两段：先看 $g$、$u$ 在 $h$ 里怎么排，再看 torch 怎么算、花多久。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/gelu-silu-fusion/)。

### 门和值拼在一起

这一关的 $h$ 有 16384 行、4096 列，一共 $2^{26}$ 个 FP32 数，256 MiB：每行前 2048 列是 $g$，后 2048 列是 $u$。`chunk` 切出来的两半都是 $h$ 的视图，不搬数据。

```python
h = torch.randn(16384, 4096, device="cuda")
g, u = h.chunk(2, dim=-1)  # 每行前一半是 g，后一半是 u：都是 h 的视图
print(g.shape, g.stride(), g.is_contiguous())  # 往下一行隔几个数，往右一列隔几个数
print((u.data_ptr() - h.data_ptr()) // 4)  # u 的第一个数是 h 的第几个
r, c = 5, 7
print(bool(h.flatten()[r * 4096 + c] == g[r, c]), bool(h.flatten()[r * 4096 + 2048 + c] == u[r, c]))
```

看输出。$g$ 的步长是 (4096, 1)：往下一行要跨过整整一行 $h$，上一行的 $u$ 夹在中间，所以 $g$ 不连续。第 $r$ 行第 $c$ 列的 $g$ 是 $h$ 的第 $r \times 4096 + c$ 个，$u$ 再往后 2048 个：两个 True。

### torch 分两步

照公式写，SwiGLU、GeGLU 都是两个算子：先把 $\operatorname{act}(g)$ 写回显存，乘法再把它读回来，和 $u$ 相乘。

```python
def swiglu_steps(v):  # torch 分两步：F.silu 写出 SiLU(g)，乘法再读回来
    a, b = v.chunk(2, dim=-1)
    return F.silu(a) * b

def geglu_steps(v):  # GELU 换掉 SiLU，也是两步
    a, b = v.chunk(2, dim=-1)
    return F.gelu(a) * b
```

torch 自带的 `F.glu` 也是门控：门用 sigmoid，在后一半。它只有一个 kernel，读一遍 $h$、写一遍 $y$。三行的带宽都按最少要搬的字节算：$h$ 读一遍，$y$ 写一遍。

```python
y = torch.empty(16384, 2048, device="cuda")
least = 4 * (h.numel() + y.numel())  # 最少要搬：h 读一遍（256 MiB），y 写一遍（128 MiB）
hg.compare({"swiglu_steps": lambda: swiglu_steps(h), "geglu_steps": lambda: geglu_steps(h),
            "glu": lambda: F.glu(h)}, bytes_moved=least)
```

看「带宽 GB/s」那一列。分两步多搬了 $\operatorname{act}(g)$ 的一写一读：一份是 $y$ 那么大，一共搬 5 份，最少只要 3 份。SiLU、GELU 那两行差多少？glu 那一行，就是只搬 3 份时的样子。

## 挑战

两件事：写 SwiGLU、GeGLU 两个融合 kernel，都要算对；再在这张 16384 × 4096 的 $h$ 上和 torch 比。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/gelu-silu-fusion/)的任务卡上。

### 两种门控都写对

一个线程算 $y$ 的一个数。$y$ 有 `rows` 行、`half` 列（`half` 是 $h$ 的列数的一半），第 `i` 个数在第 `i / half` 行、第 `i % half` 列，要的是 $h$ 里同一行、同一列的 $g$ 和 $u$。

HIP 版用 `%%hip` 的 `thread_out_f32` 写法：kernel 是 `kernel(const float* x, float* out, int rows, int cols)`，`x` 就是 $h$，`rows`、`cols` 是 $h$ 的行数和列数；`out` 由调用的人给，它有几个数就派几个线程，第 `i` 个线程写 `out[i]`，多出来的线程什么也不写。Triton 版一个 program 管 `BLOCK` 个输出。

改标了 TODO 的地方：swiglu 读 $g$、$u$ 的下标现在只在只有一行时对；geglu 还是空的，照 swiglu 写，把 SiLU 换成 GELU。

```hip route=hip swiglu --preset thread_out_f32 --entry swiglu
__global__ void swiglu(const float* x, float* out, int rows, int cols) {
    int half = cols / 2;  // 每行前一半列是门 g，后一半列是 u
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 第 i 个线程算 y 的第 i 个数
    if (i >= rows * half) return;  // 多出来的线程没有数可算
    float g = x[i], u = x[i + half];  // TODO：只有一行时对。y 的第 i 个数在第几行第几列？g、u 在 x 里排第几个？
    out[i] = g / (1.0f + expf(-g)) * u;  // SiLU(g) · u，SiLU(g) = g / (1 + e^(-g))
}
```

```hip route=hip geglu --preset thread_out_f32 --entry geglu
__global__ void geglu(const float* x, float* out, int rows, int cols) {
    // TODO：照 swiglu 写，把 SiLU(g) 换成 GELU(g) = 0.5 · g · (1 + erf(g / √2))。erf 用 float 版的 erff，常数都带 f
}
```

```python route=hip
config = {"block": 256}  # 换配置就改这里，校验和比较都用它
```

```python route=triton
@triton.jit
def swiglu_kernel(h_ptr, out_ptr, n, half, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # 第 i 个位置算 y 的第 i 个数
    mask = i < n
    g = tl.load(h_ptr + i, mask=mask)  # TODO：只有一行时对。y 的第 i 个数在第几行第几列？g、u 在 h 里排第几个？
    u = tl.load(h_ptr + i + half, mask=mask)
    tl.store(out_ptr + i, g * tl.sigmoid(g) * u, mask=mask)  # SiLU(g) · u，SiLU(g) = g · sigmoid(g)

@triton.jit
def geglu_kernel(h_ptr, out_ptr, n, half, BLOCK: tl.constexpr):
    pass  # TODO：照 swiglu_kernel 写，把 SiLU(g) 换成 GELU(g) = 0.5 · g · (1 + erf(g / √2))。erf 是 tl.erf
```

```python route=triton
def launch(kernel, h, out, BLOCK=1024):  # 一个 program 管 BLOCK 个输出：派 ⌈y 的个数 / BLOCK⌉ 个
    kernel[(triton.cdiv(out.numel(), BLOCK),)](h, out, out.numel(), h.shape[-1] // 2, BLOCK=BLOCK)
    return out

def swiglu(h, out, BLOCK=1024):  # 调用方式同 HIP 版：swiglu(h, out=y)，结果写进 y
    return launch(swiglu_kernel, h, out, BLOCK)

def geglu(h, out, BLOCK=1024):
    return launch(geglu_kernel, h, out, BLOCK)

config = {"BLOCK": 1024}  # 换配置就改这里，校验和比较都用它
```

两个版本的调用一样：`swiglu(h, out=y)`，结果写进 $y$。用七种形状校验 $h$，参考答案是 torch 分两步算的：只有一个 $g$ 的、只有一行的、半行是奇数的、正好 4096 列的、行很多的、三维的、半行只有一个数的。`guard=True` 同 2-2，还查有没有写到输出外面、有没有没写到的位置。

```python
shapes = [(1, 2), (1, 8192), (3, 62), (64, 4096), (300, 1554), (4, 16, 1536), (1000, 2)]  # h 的形状：最后一维是偶数
by_silu = hg.check(lambda v, out: swiglu(v, out=out, **config), swiglu_steps, shapes, guard=True)
by_gelu = hg.check(lambda v, out: geglu(v, out=out, **config), geglu_steps, shapes, guard=True)
checks = by_silu + by_gelu  # 两份合成一份交上去：14 个都 ✓ 才拿得到 ★1
```

看输出里的 ✓ 和 ✗：两份各七个形状，全 ✓ 才拿得到 ★1。TODO 原样时 14 个里只对 2 个：只有一行的两种形状，只看 `i` 读的正好是对的两格；geglu 还没写，七种都是「没写到」。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 在动手里那张 $h$ 上比两张表。SwiGLU 那张和 torch 分两步比；GeGLU 那张也放进 `F.glu`：它搬的和你的一样多，只是门用 sigmoid。

```python
swiglu_cmp = hg.compare({"steps": lambda: swiglu_steps(h), "glu": lambda: F.glu(h),
                         "mine": lambda: swiglu(h, out=y, **config)}, bytes_moved=least)
geglu_cmp = hg.compare({"steps": lambda: geglu_steps(h), "glu": lambda: F.glu(h),
                        "mine": lambda: geglu(h, out=y, **config)}, bytes_moved=least)
metrics = swiglu_cmp.metrics("mine", prefix="swiglu_") | geglu_cmp.metrics("mine", prefix="geglu_")  # 两张表的数各加前缀
```

看 SwiGLU 那张的「相对 steps」：mine 那一行不小于 1.25 才有 ★2。再看 GeGLU 那张的「带宽 GB/s」：mine 至少是 glu 的 90% 才有 ★3。HIP 版不够快时，先看 geglu 里有没有 double：不带 `f` 的常数（`0.5`、`0.7071`）是 double，float 和它一乘就按 double 算。还不够就换配置：HIP 版把 `config` 的 block 改成 128 或 512，Triton 版把 `BLOCK` 改成 512 或 2048。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. $g$、$u$ 分开放：两个矩阵乘各算一份，`g2, u2 = torch.randn(16384, 2048, device="cuda"), torch.randn_like(g2)`。照 swiglu 写一个 `swiglu2(g2, u2)`：HIP 版用默认的 `binary_f32` 写法，kernel 是 `kernel(const float* a, const float* b, float* out, int n)`，第 `i` 个数就读 `a[i]`、`b[i]`；Triton 版两次 `tl.load` 都按 `i` 读。和 `swiglu(h, out=y)` 比耗时：搬的一样多，省掉一次除法和取余，快了吗？
2. GELU 换成 tanh 近似：`F.gelu(a, approximate="tanh")` 照 2-5 那个 tanh 公式算。照 geglu 写一个 `geglu_tanh`，用 `hg.check` 和 `F.gelu(a, approximate="tanh") * b` 比，再和 geglu 比耗时：少算一次 erf、多算一次 tanh，耗时变了吗？
3. SiLU 换一种写法：把 swiglu 的最后一步写成 $\dfrac{g \cdot e^g}{1 + e^g}$（HIP 版 `g * expf(g) / (1.0f + expf(g)) * u`，Triton 版 `g * tl.exp(g) / (1 + tl.exp(g)) * u`），重新编译。算一行 `torch.tensor([[100.0, -100.0, 1.0, 1.0]], device="cuda")`：$g$ 是 100、-100，$u$ 都是 1。哪个数出了 NaN？torch 的 `F.silu` 呢？

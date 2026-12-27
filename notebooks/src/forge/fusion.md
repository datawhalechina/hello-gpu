# 2-7 少搬一次数据：逐元素融合（实验室）

<!-- lab:header -->

## 准备

这一关先用 PyTorch 自带的算子数字节、计时，再自己写一个融合 kernel：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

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

三段：先数一数 PyTorch 分两步算 bias + GELU 搬了多少字节，再看耗时是不是跟着字节走，最后把加偏置写成自己的 kernel。为什么少搬就快，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/fusion/)。

### 数一数搬了多少

神经网络里常见的一步：矩阵乘的结果加上偏置，再过 GELU，[2-5](https://datawhalechina.github.io/hello-gpu/forge/behind-pytorch/) 见过。偏置每列一个数，加到每一行上。

```python
x = torch.randn(16384, 4096, device="cuda")  # 2²⁶ 个 FP32 数，4 字节一个，一共 268 MB
b = torch.randn(4096, device="cuda")  # 偏置：每列一个数
```

`hg.traffic` 是读写字节计数器：把一行代码运行一遍，记下每个 PyTorch 算子读了哪些 Tensor、写了哪些 Tensor，各多少字节，再计时。

```python
one = hg.traffic({"bias_gelu": lambda: F.gelu(x + b)}, plot=False)
```

看表里「写中间结果」「读中间结果」两列：`x + b` 的结果先写回显存，`gelu` 再把它读回来。「最少要搬」是 $x$、$b$ 各读一遍、结果写一遍，一个 kernel 一次算完只搬这么多。这一行搬了最少的 2 倍。

### 耗时跟着字节走

再数四行，这次画出来：拷贝一遍 $x$、只做 GELU、bias + GELU、照 tanh 近似公式一步一步写的 GELU（2-5 的 `gelu_steps`，前面先加偏置）。拷贝不做计算，GELU 每个数要算一次 erf，分步写法每一步是一个算子。

```python
def gelu_steps(v):  # 2-5 里照 tanh 近似公式一步一步写的 GELU：8 个算子
    return 0.5 * v * (1 + torch.tanh(0.7978845608 * (v + 0.044715 * v**3)))

lines = hg.traffic({
    "copy": lambda: x.clone(),
    "gelu": lambda: F.gelu(x),
    "bias_gelu": lambda: F.gelu(x + b),
    "steps": lambda: gelu_steps(x + b),
})
```

看汇总表和图。横轴是一共搬的字节，纵轴是中位数：四个点是不是差不多落在一条过原点的直线上？copy 和 gelu 搬的字节一样多，耗时差多少？

这些逐元素的算子都在 2-4 屋顶线拐点的左边，归带宽管：算几次 erf 不要紧，搬几遍才要紧。

### 自己加偏置

挑战要写一个融合 kernel，先把加偏置这一步写成自己的 kernel。$x$ 在显存里一行接一行排：第 `i` 个元素在第 `i % cols` 列（`cols = 4096`），加的是 `bias[i % cols]`。HIP 版用 `%%hip` 的 `bias_f32` 写法，kernel 多一个参数 `cols`，hello_gpu 先查偏置的长度等于 $x$ 的列数；Triton 版启动时多传一个 `cols`。

```hip route=hip bias_add --preset bias_f32 --entry bias_add
__global__ void bias_add(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    if (i < n) out[i] = x[i] + bias[i % cols];      // 第 i 个元素在第 i % cols 列
}
```

```python route=triton
@triton.jit
def bias_add_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    bias = tl.load(b_ptr + offsets % cols, mask=mask)  # 第 i 个元素在第 i % cols 列
    tl.store(out_ptr + offsets, x + bias, mask=mask)

def bias_add(x, b, out=None, BLOCK=1024):
    out = torch.empty_like(x) if out is None else out
    grid = (triton.cdiv(x.numel(), BLOCK),)
    bias_add_kernel[grid](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK)
    return out
```

两个版本的调用一样：`bias_add(x, b)`，结果写进 `out`（不给就新建一个）。

```python
torch.equal(bias_add(x, b), x + b)
```

看输出里的 True：和 `x + b` 逐位相同。这个 kernel 读 $x$、读偏置、写 `out` 各一遍，搬的字节和 torch 的 `x + b` 一样多。

## 挑战

两件事：先把 GELU 也放进加偏置的 kernel，再和 torch 的分步写法、拷贝一遍比耗时。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/fusion/)的任务卡上。

### 把 GELU 也放进来

`bias_gelu` 照着 `bias_add` 写，改标了 TODO 的那一行：加完偏置的 `v` 不写回显存，接着算 GELU，再写 `out`。`F.gelu` 默认的公式是 $\operatorname{GELU}(v) = \frac{v}{2} \left(1 + \operatorname{erf}\left(\frac{v}{\sqrt{2}}\right)\right)$。

```hip route=hip bias_gelu --preset bias_f32 --entry bias_gelu
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] + bias[i % cols];  // 加完偏置，v 留在寄存器里
        out[i] = v;  // TODO：改成 GELU(v)。erf 用 float 版的 erff，常数带 f：0.5f、1.0f、0.70710678f（1/√2）
    }
}
```

```python route=triton
@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    v = tl.load(x_ptr + offsets, mask=mask) + tl.load(b_ptr + offsets % cols, mask=mask)  # 留在寄存器里
    y = v  # TODO：改成 GELU(v)。erf 是 tl.erf，1/√2 ≈ 0.7071067811865476
    tl.store(out_ptr + offsets, y, mask=mask)

def bias_gelu(x, b, out=None, BLOCK=1024):
    out = torch.empty_like(x) if out is None else out
    grid = (triton.cdiv(x.numel(), BLOCK),)
    bias_gelu_kernel[grid](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK)
    return out
```

用七种形状校验，参考答案是分步写法 `F.gelu(x + b)`：一行的、好几行的、列数不是 2 的幂的、三维的、只有一列的、一维的。`guard=True` 同 2-2，还查有没有写到输出外面。

```python
shapes = [[(1, 4096), (4096,)], [(3, 1000), (1000,)], [(7, 333), (333,)], [(64, 4096), (4096,)],
          [(4, 16, 768), (768,)], [(5, 1), (1,)], [(1000,), (1000,)]]  # 每项是 x 的形状、偏置的形状
checks = hg.check(bias_gelu, lambda x, b: F.gelu(x + b), shapes, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时 kernel 只加了偏置，七种都 ✗。改好以后，重新运行 `bias_gelu` 那个单元和这个单元。

### 和分步写法比

★2 和 torch 的分步写法比耗时；★3 和拷贝一遍 $x$ 比。拷贝读一遍、写一遍，搬的字节和融合 kernel 差不多，又不做计算，是融合 kernel 能追的参照。有效带宽都按计数器数出的「最少要搬」算。

```python
out = torch.empty_like(x)
result = hg.compare(
    {"steps": lambda: F.gelu(x + b),  # torch 分步：两个 kernel，中间结果进出显存
     "copy": lambda: out.copy_(x),  # 只拷贝一遍
     "mine": lambda: bias_gelu(x, b, out=out)},
    bytes_moved=lines.least["bias_gelu"],  # 读 x、读 b、写结果各一遍
)
metrics = result.metrics("mine")
```

看「相对 steps」那一列：mine 那一行不小于 1.5 才有 ★2。再看「带宽 GB/s」那一列：mine 至少是 copy 的 80% 才有 ★3。HIP 版不够快时，先看 TODO 那一行有没有 double：不带 `f` 的常数（`0.5`、`0.7071`）是 double，float 和它一乘就变成 double，拿它当参数的 erf 也按 double 算。

## 交成绩

<!-- lab:submit -->

## 练习

1. 把自己的 `bias_add` 换进分步写法：`hg.traffic({"own_add": lambda: F.gelu(bias_add(x, b)), "steps": lambda: F.gelu(x + b)})`。计数器看不见自己写的 kernel，会把 own_add 标出来。照 `bias_add` 的代码数一数它搬了多少字节，加上 gelu 那一步，和 steps 比一共搬的一样吗？耗时呢？只换成自己写的 kernel，这一行会变快吗？
2. 让 GELU 按 double 算：HIP 版把 TODO 那一行写成 `out[i] = 0.5 * v * (1.0 + erf(v * 0.7071067811865476));`，常数都不带 `f`；Triton 版在算 GELU 之前加一行 `v = v.to(tl.float64)`。重新运行改过的单元和比一比的单元：mine 的耗时变了吗？按 2-4 的屋顶线，它还归带宽管吗？
3. 原地运算能少搬吗：`hg.traffic({"new": lambda: (x + b) * 2, "inplace": lambda: (x + b).mul_(2)})`。`mul_` 直接改写 `x + b` 的结果，少占一块显存。两行各搬了多少字节？要少搬，靠的是什么？

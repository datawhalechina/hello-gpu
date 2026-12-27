# 2-11 把算子接回 PyTorch：自定义算子（实验室）

<!-- lab:header -->

## 准备

这一关把 2-10 写的 RMSNorm kernel 注册成 PyTorch 的算子，再换进一个小模型：HIP 版要编译，Triton 版要 Triton。先跑一键检查。

```python
import copy
import torch
import torch.nn as nn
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

三段：先直接调用 2-10 的 kernel，看 PyTorch 看见了什么；再把它注册成算子，看还缺哪一块；最后把它换进一个小模型。为什么要注册、PyTorch 拿注册的信息做什么，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/torch-integration/)。

### 直接调用：PyTorch 看不见

拿 2-10 动手里只读一遍的 RMSNorm：$y = \dfrac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \cdot w$，$\varepsilon = 10^{-5}$ 写死在 kernel 里。HIP 版同 2-10 的 `rms_one`，`%%hip` 把它编译成一个 C++/HIP 扩展，交给 Python 调用；Triton 版同 2-10 的 `rms_one_kernel` 和启动函数。两个版本的调用一样：`rms_one(x, w)` 返回结果。

```hip route=hip rms_one --preset norm_f32 --entry rms_one
__global__ void rms_one(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 同 2-10：第 g 组管第 g 行；RMSNorm 没有 b，不读它
    float v[16], s = 0.0f;  // 每个线程拿 16 个数，都留在寄存器里：一行最多 16 × blockDim.x 个
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {
        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：平方和不变
        s += v[k] * v[k];
    }
    float r = rsqrtf(block_sum(s) / cols + 1e-5f);  // r = 1 / √(mean(x²) + ε)
    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)
        if (c < cols) out[blockIdx.x * cols + c] = v[k] * r * w[c];
}
```

```python route=triton
@triton.jit
def rms_one_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # 同 2-10：BLOCK 不小于列数，整行一次读进来，留在寄存器里
    v = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)  # 没有数的位置填 0：平方和不变
    r = tl.rsqrt(tl.sum(v * v, axis=0) / cols + 1e-5)  # r = 1 / √(mean(x²) + ε)
    tl.store(out_ptr + tl.program_id(0) * cols + c, v * r * tl.load(w_ptr + c, mask=c < cols), mask=c < cols)

def rms_one(x, w, out=None):  # 一个 program 管一行，派「行数」个；BLOCK 取不小于列数的 2 的幂
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_one_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols))
    return out
```

数据和下面模型里一层的激活一样大。先和 PyTorch 自带的 `F.rms_norm` 对一下结果，再用 2-5 的 `hg.trace` 看两者在 profiler 里的样子。

```python
x = torch.randn(16384, 1024, device="cuda")  # 16384 个 token，每个 1024 维：同下面模型里一层的激活
w = torch.randn(1024, device="cuda")  # 每列一个 w
eps = 1e-5  # 同 kernel 里写死的 ε
print((rms_one(x, w) - F.rms_norm(x, (1024,), w, eps)).abs().max())
seen = hg.trace({"torch": lambda: F.rms_norm(x, (1024,), w, eps), "direct": lambda: rms_one(x, w)})
```

看两处。第一行是和 `F.rms_norm` 的最大差，很小。再看两张表的「算子」一列：torch 那一行，kernel 是 aten::rms_norm 启动的；direct 那一行是「—」，PyTorch 只看见一次 kernel 启动，不知道它属于哪个算子。

profiler 按算子记账，PyTorch 的别的功能也按算子工作：torch.compile、torch.export 按算子搭计算图，autograd 按算子求梯度。绕过算子、直接把 Tensor 交给 kernel，这些功能未必接得上（[PyTorch 关于自定义算子的说明](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html)）。

### 注册成算子

`torch.library.custom_op` 把一个 Python 函数注册成算子。名字写成「命名空间::算子名」，注册以后用 `torch.ops.hello.rms_norm` 调用；函数的类型注解就是算子的签名；`mutates_args=()` 声明它不改写任何输入，结果放在新的 Tensor 里。函数里面照旧调用 `rms_one`，两条路线这一步写法一样。

```python
@torch.library.custom_op("hello::rms_norm", mutates_args=())  # 命名空间::算子名；不改写任何输入
def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:  # 类型注解就是算子的签名
    return rms_one(x, w)  # 里面照旧调用 rms_one

seen = hg.trace({"op": lambda: torch.ops.hello.rms_norm(x, w)})
```

看「算子」那一列：kernel 现在挂在 hello::rms_norm 下面。注册以后，它和 aten 的算子一样经过 PyTorch 的分发：profiler 记得下它，2-7 的读写字节计数器 `hg.traffic` 也数得到它。

注册得全不全，PyTorch 有现成的体检 `torch.library.opcheck`。它查注册的约定，不查算得对不对，一共四项：签名和实现对得上，比如声明了不改写输入，就真的没改写（test_schema）；要支持求梯度的话，反向是按规矩注册的（test_autograd_registration）；假 Tensor 走得通（test_faketensor）；torch.compile 那条路走得通，结果和直接运行一样（test_aot_dispatch_dynamic）。`hg.check_op` 先做这四项，再和参考答案比；参考答案按 FP64 算。

```python
def ref(x, w):  # 参考答案：F.rms_norm 按 FP64 算
    return F.rms_norm(x.double(), x.shape[-1:], w.double(), eps).float()

early = hg.check_op(torch.ops.hello.rms_norm.default, ref, [[(64, 1024), (1024,)]])  # 每项是 x、w 的形状
```

看 ✗ 后面的原因：test_faketensor 没过。torch.compile、torch.export 运行模型之前，先拿假 Tensor（FakeTensor：只有形状、类型、设备，没有数据）把模型走一遍，搭出计算图；走到这个算子，PyTorch 得知道结果长什么样，又不能真的运行 kernel，现在它不知道。

挑战的第一件事就是补上这一块。不用 torch.compile 时，算子照常能用，下面先把它换进模型。

### 换进小模型

模型只有 MLP 块（没有注意力），够看清替换的流程：每块先过 RMSNorm，再过 MLP，最后加回残差；4 块之后再 Norm 一次。RMSNorm 照公式写，同 2-10 的 `rms_steps`，每次调用 6 个算子。

不少模型的代码就这样写 RMSNorm，例如 Llama 2 的参考实现（[model.py](https://github.com/meta-llama/llama/blob/main/llama/model.py) 里的 RMSNorm）。它的 $\varepsilon$ 默认是 $10^{-6}$；这个模型取 $10^{-5}$，和 kernel 里写死的一样：换算子时，这类常数要和模型对上。

```python
class RMSNorm(nn.Module):  # 照公式写的 RMSNorm：同 2-10 的 rms_steps，每次调用 6 个算子
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(1 + 0.1 * torch.randn(dim))  # 当成训练过的权重：不全是 1
    def forward(self, v):
        return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight  # ε 同 kernel

class Block(nn.Module):  # 先 Norm，再 MLP，最后加回残差：Transformer 里 MLP 那半层
    def __init__(self, dim, hidden):
        super().__init__()
        self.norm, self.up, self.down = RMSNorm(dim), nn.Linear(dim, hidden), nn.Linear(hidden, dim)
    def forward(self, h):
        return h + self.down(F.gelu(self.up(self.norm(h))))
```

每个 token 1024 维，MLP 中间层 2048 维。中间层越宽，矩阵乘占得越多，Norm 换得再快也越不显眼。

```python
model = nn.Sequential(*[Block(1024, 2048) for _ in range(4)], RMSNorm(1024))  # 4 块，最后再 Norm 一次
model = model.cuda().requires_grad_(False)  # 只算前向：参数不要梯度，注册的算子也只有前向
h = torch.randn(16, 1024, 1024, device="cuda")  # 16 条序列，每条 1024 个 token，每个 1024 维
model
```

换的时候，新的 Norm 沿用原来那个的权重，计算交给注册好的算子。`swap` 复制一份模型，把里面每个 RMSNorm 换掉；原模型不动，留着比。

```python
class MyRMSNorm(nn.Module):  # 换上去的 Norm：权重沿用原来那个的，计算交给注册好的算子
    def __init__(self, old):
        super().__init__()
        self.weight = old.weight
    def forward(self, v):
        return torch.ops.hello.rms_norm(v, self.weight)

def swap(model, make):  # 复制一份模型，把每个 RMSNorm 换成 make(原来那个)；原模型不动
    model = copy.deepcopy(model)
    for parent in list(model.modules()):
        for name, child in parent.named_children():
            if isinstance(child, RMSNorm):
                setattr(parent, name, make(child))
    return model
```

```python
mine = swap(model, MyRMSNorm)
print(mine[0])  # 第一块：norm 换成了 MyRMSNorm
(mine(h) - model(h)).abs().max()
```

看两处：第一块的 norm 换成了 MyRMSNorm，up、down 没动；两个模型输出的最大差很小，只差在求平方和的先后顺序。

## 挑战

两件事：先补上假 Tensor 那一块，让 opcheck 全过；再校验换好的模型，测一次前向。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/torch-integration/)的任务卡上。

### 让假 Tensor 走得通

HIP 版：`%%hip` 编出来的扩展是机器码，PyTorch 看不进去，得你告诉它。`register_fake` 注册一个函数：拿到假的 `x`、`w`，返回一个形状、类型、设备、步长都和真结果一样的空 Tensor；它不能读数，也不运行 kernel。

Triton 版：PyTorch 看得懂 Triton kernel，不用另写 fake。下面的单元把 `rms_one` 的内容搬进注册的函数，注册换成 `torch.library.triton_op`；启动 kernel 的那一行还要套上 `torch.library.wrap_triton`。这样 PyTorch 拿同一个函数走假 Tensor，走到 kernel 只记下这次启动，不真的运行；torch.compile 还能看进 kernel 里面。

两个版本都改标了 TODO 的那一行。

```python route=hip
@rms_norm.register_fake
def _(x, w):  # 拿到的是假 Tensor：只有形状、类型、设备，没有数据
    return ...  # TODO：返回一个形状、类型、设备都和真结果一样的空 Tensor
```

```python route=triton
@torch.library.triton_op("hello::rms_norm", mutates_args=())  # 同一个名字重新注册，换成 triton_op
def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:  # 内容同 rms_one
    out = torch.empty_like(x)
    cols = x.shape[-1]
    rms_one_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols))  # TODO：套上 torch.library.wrap_triton
    return out
```

用五种形状校验：一行一列的、列数不是 2 的幂的、和模型一样宽的；最后一个是三维的，模型传给 Norm 的就是三维。

```python
sizes = [(1, 1), (3, 1000), (64, 1024), (300, 777), (2, 77, 1024)]
op_checks = hg.check_op(torch.ops.hello.rms_norm.default, ref, [[s, s[-1:]] for s in sizes])  # 每项是 x、w 的形状
```

看输出里的 ✓ 和 ✗：五种形状全 ✓ 才算注册完整。TODO 原样时，五种都是 test_faketensor 没过：HIP 版是 fake 返回的不是 Tensor；Triton 版是假 Tensor 一路走到了启动 kernel 的那一行，拿不出数据地址。改好以后，重新运行改过的单元和这个单元。

### 换进模型，测一次前向

先校验换好的模型：三种输入，参考答案是原模型按 FP64 算。矩阵乘会把舍入误差放大一点，误差放宽到 $10^{-4}$。

```python
model64 = copy.deepcopy(model).double()  # 参考答案：原模型按 FP64 算
model_checks = hg.check(mine, lambda v: model64(v.double()).float(),
                        [(1, 1, 1024), (2, 77, 1024), (8, 512, 1024)], rtol=1e-4, atol=1e-4)
checks = op_checks + model_checks  # 交成绩时一起算：一共 8 项，全 ✓ 才有 ★1
```

再测一次前向，原模型和换好的各测两种数据。数据大（就是 `h`）时 GPU 一直有活干，比的是读写显存：原来每个 Norm 6 个算子，中间结果一遍遍进出显存。

数据小（1 条序列、16 个 token）时 kernel 一下就算完，比的是 CPU 交活：原来每个 Norm 启动 6 个 kernel；你的算子只启动 1 个，可每次调用要多走一段 Python（PyTorch 分发到注册的函数，再调用 rms_one）。

`none` 是把 Norm 全拿掉的模型：结果不对，只为看 Norm 不花时间时前向有多快。

```python
none = swap(model, lambda old: nn.Identity())  # Norm 全拿掉：结果不对，只为计时
big = hg.compare({"torch": lambda: model(h), "mine": lambda: mine(h), "none": lambda: none(h)})
hs = torch.randn(1, 16, 1024, device="cuda")  # 数据小：1 条序列、16 个 token
small = hg.compare({"torch": lambda: model(hs), "mine": lambda: mine(hs)})
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

看两张表「相对 torch」那一列：大的那张里 mine 不小于 1 才有 ★2，小的那张里 mine 不小于 1 才有 ★3。

再看大的那张里 none 那一行：Norm 全拿掉，前向快了多少？这是换掉 Norm 的上限，kernel 再快，前向也快不过 none。mine 离 none 还差多少？

## 交成绩

<!-- lab:submit -->

## 练习

1. 导出计算图：`ep = torch.export.export(mine, (hs,))`，再 `print(ep.graph)`。每个 Norm 在图里是一个节点，它的名字是什么？把 `mine` 换成 `model` 再导出一次，同一个 Norm 变成了几个节点？torch.export 也先拿假 Tensor 走一遍：挑战第一段没改好时，这一步会报错。
2. 换上 PyTorch 自带的 RMSNorm。`nn.RMSNorm` 是 PyTorch 2.4 加的，2.9 起在 GPU 上是一个融合的 kernel（2-10 动手第一段）。`fused = swap(model, lambda old: nn.RMSNorm(1024, eps=1e-5, device="cuda")).requires_grad_(False)`，再 `fused.load_state_dict(model.state_dict())`：两种 RMSNorm 的权重都叫 weight，整个模型的权重一次拷过去。然后 `hg.compare({"torch": lambda: model(h), "mine": lambda: mine(h), "fused": lambda: fused(h)})`，数据小时也比一次。自带的够快，就不必自己写 kernel。
3. 让编译器来融合：`compiled = torch.compile(model)`，第一次调用要编译，要等一会儿（HIP 版也要装好 Triton：一键检查里「Triton」那一行是 ✓）。先看 `(compiled(h) - model(h)).abs().max()`，再用 `hg.trace({"compiled": lambda: compiled(hs)})` 数一数照公式写的 Norm 还剩几个 kernel，最后 `hg.compare({"torch": lambda: model(h), "compiled": lambda: compiled(h), "mine": lambda: mine(h)})`。再编译换好的模型 `torch.compile(mine)` 比一次：HIP 版的算子对编译器是黑盒，原样调用；Triton 版的 triton_op，编译器看得进 kernel 里面。

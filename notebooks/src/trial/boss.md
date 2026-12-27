# Boss 试炼场毕业考：综合（实验室）

<!-- lab:header -->

## 准备

毕业考把试炼场串起来：一个照 Llama 2 参考实现缩小的模型，前向里哪一处值得自己写 kernel？先用 profiler 和屋顶线找出来，再用硬件计数器作证；然后自己写一版，交给 3-11 的团队接着往屋顶推；最后换进模型，用前向 A/B 证明收益，交一份谁都能复核的报告。先跑一键检查。

```python
import torch
import hello_gpu as hg
from hello_gpu import trialboss as boss

torch.manual_seed(0)
env = hg.check_env()
```

```python route=hip
ROUTE = "hip"  # 这本是 HIP 版：你写的、团队改的都是 HIP kernel
```

```python route=triton
import triton
import triton.language as tl

ROUTE = "triton"  # 这本是 Triton 版：你写的、团队改的都是 Triton kernel
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 版看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。读硬件计数器还要 rocprofv3（3-3）：没装的话，读计数器的两个单元只打印原因，别的照样能做。

## 动手

三段：先找出前向的时间花在哪、哪一处离屋顶最远；再用硬件计数器给这一处作证；最后把一版对、但不一定够快的 kernel 换进模型，看前向 A/B 测不测得出来。为什么这样考，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/boss/)。

### 前向的时间花在哪

模型照 Llama 2 的参考实现（[model.py](https://github.com/meta-llama/llama/blob/main/llama/model.py)）缩小：每层先 RMSNorm、注意力、加回残差，再 RMSNorm、SwiGLU 的 MLP、加回残差，最后再 RMSNorm 一次。RMSNorm 和 SwiGLU 的门控照 model.py 一步一步写；注意力换成 3-9 的 `F.scaled_dot_product_attention`，省掉了 RoPE。权重和输入都由种子生成，FP32。

```python
net, h = boss.model()  # 4 层，每个 token 1024 维；一批 16 条序列 × 1024 个 token
prof = boss.profile(net, h)  # torch.profiler 记 5 遍前向，按模块归到几处，再和这张卡的屋顶比
```

`boss.profile` 给每个模块套一个 `record_function` 标注（2-5 的 profiler），每个 kernel 归到离它最近的标注；屋顶用 2-4 测的峰值（`hg.peak()`，没测过就现场测）。看表里三列：「占前向」是这一处的时间占比；「到屋顶」是按最少要搬的字节和要算的次数，这一处的实测离最快还差多少；「前向最多快」是只把这一处做到屋顶，整个前向最多快几倍。

矩阵乘占得最多，可它是库的 kernel：3-7、3-8 自己写的 GEMM，星级门槛只是追上 torch 的一半上下，在它身上省时间要换精度（3-8 的低精度格式）。照公式写的几处，每一步是一个 PyTorch 算子，各自把整块数据读一遍、写一遍（2-5、2-7）。看最后一句：哪一处最多能省？本关的挑战就做它，模型里的 RMSNorm。

### 计数器作证

任务卡上是要做的事：在模型里的形状上写一个 RMSNorm，对手是模型里照公式写的 6 个算子。

```python
task = boss.task(ROUTE, net, h)
task
```

看任务卡：七种形状怎么校验；计时用模型里一层的激活（16384 × 1024）；你这条路线的 kernel 照哪个约定写；三颗星的标准。

profiler 说时间花在 RMSNorm 上，计数器回答它慢在哪。`task.evidence()` 让 rocprofv3 运行模型里的写法和 torch 的融合版 `F.rms_norm`，读每次调用启动几个 kernel、发出几个 wave、从显存读写多少字节（3-3）：

```python
ev = task.evidence()  # 每个实现另起一个进程，热身 1 次、再调用 3 次
```

看「每次调用的 kernel」和「wave 数」两列。模型里的写法每次调用启动 6 个 kernel，中间结果（$x^2$、均值、$x \cdot r$）写回显存、再读回来；torch 的融合版只有一个 kernel。读字节的两个计数器这时多半帮不上忙：FETCH_SIZE 在 auto 功耗模式下读到 0，标「没测到」（3-3 动手第一段）；gfx1201（RX 9070 XT 就是）上没有 WRITE_SIZE 这个计数器，标「没读出来」。读写的字节没测到，「读写 ÷ 最少」那一列就空着：证据只剩 kernel 数和 wave 数，字节那一半看下一段的计时。

### 先换一版进模型

先评一版对、但不一定够快的：一个 kernel 算完一行，可它读两遍 $x$（2-10 动手里的 rms_two，也是铸造城 Boss 里 Agent 的起点）。先过七种形状，再在模型里的形状上和模型的写法、torch 的融合版、拷贝一遍 $x$ 比：

```python
start = task.version(task.start, name="start")  # HIP 版这一步要编译，要等一会儿
task.check(start)
result = task.compare(start)
```

看对比表：「相对 model」那一列是比模型的写法快几倍；带宽那一列和 copy 那一行比，就是离屋顶还有多远。再把它换进模型：模型里 9 个 RMSNorm 都换成它，权重沿用原来的。

```python
ab = task.ab(start)  # 先核对前向的输出，再和原模型轮流测 30 轮
```

先看核对：三种输入，换好的模型和按 FP64 算的原模型比。再看 A/B 表：每一轮原模型跑两次（自己和自己比，量噪声）、换好的跑一次，谁先谁后每轮换一次（2-13 的配对计时）。「比原模型」那一列是前向配对改进的中位数，不小于噪声带才算快。前向快的比例比 kernel 快的倍数小得多：RMSNorm 只占前向的一部分，看第一段的「占前向」。

## 挑战

四件事：写你的版本；交给团队接着往屋顶推；换进模型做前向 A/B；交一份可复现的报告。三颗星的标准在任务卡上，也在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/boss/)。

### 写你的版本

起手代码只把 $x$ 乘上了 $w$。补上标了 TODO 的那一行，再往屋顶推：读几遍 $x$、每个线程拿几个数、一次读几个字节（3-5）、组里怎么合（3-6）、寄存器够不够（3-4），你定。TODO 原样时校验全 ✗。

```hip route=hip rms_norm --preset norm_f32 --entry rms_norm
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行，每组 256 个线程；RMSNorm 没有 b（空指针），不能读
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c] * w[c];  // TODO：再乘 1 / √(mean(x²) + ε)，ε 写成 1e-5f；组里合用 block_sum（2-10）
}
```

```python route=triton
@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    y = x * tl.load(w_ptr + c, mask=c < cols)  # TODO：再乘 1 / √(mean(x²) + ε)，ε 取 1e-5（2-10）
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)

def rms_norm(x, w, out=None, num_warps=4):  # 一个 program 管一行；配置写在默认参数里
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_norm_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

包成一版，先校验，再比：

```python
mine = task.version(rms_norm)  # 记下源码：团队、报告都在新进程里按它重新编译
task.check(mine)
result = task.compare(mine)
```

看 ✓ 和 ✗：七种形状全 ✓ 才算对。再看 mine 那一行的带宽，和 copy 那一行比：$\text{拷贝的耗时} \,/\, \text{它的耗时}$ 不小于 0.8 才算贴近屋顶。改了 kernel，重新运行改过的单元和这个单元。配置写在源码里：HIP 每组 256 个线程（约定），Triton 写在启动函数的默认参数里；团队和报告只认源码。

### 和团队一起往屋顶推

3-11 的团队从你的版本开始：技术负责人看测量定方向，工程师照方向写源码，验证和编排器是代码。每个方向都要先过七种形状，再和这一轮开始时的当前版本配对比，改进超出噪声带才换上。这里回放录好的角色输出，不调用大模型。

```python
team = task.team(mine)  # 起点是你的版本
team.run(task.recorded())  # 录好的输出不绑起点：计划和源码照录，量起点和每次验证都在你的卡上重新做
team.table()
```

看台账的「结论」列。录好的工程师交的是完整源码，不是在你的版本上改的：你的版本已经只读一遍 $x$、写一遍 out 的话，团队的候选多半落在噪声带里，换不上。换上了，当前版本就是团队的；没换上，就还是你的。

```python
joint = task.joint(team)  # 联合版本：团队最后的当前版本
ab = task.ab(joint)
```

看 A/B 表的结论：联合版本换进模型以后，前向比原模型快，而且快过噪声带，才有 ★3。

### 交一份可复现的报告

报告把你的版本和联合版本放进一个新进程：各编译一次、各过一遍七种形状，换进按同一个种子造的模型核对前向；你的版本都过了，才在模型里的形状上和模型的写法、torch 的融合版轮流测 30 轮，最后做前向 A/B。交报告之前再读一遍计数器，这回联合版本也在里面：

```python
ev = task.evidence(joint)  # 换上以后：kernel 少了几个，读写的字节少了没有
report = task.report(mine, joint=team, evidence=ev, profile=prof)
checks, metrics = report.checks, report.metrics()
```

看报告。校验那两行是两版各对了几项（七种形状加换进模型）。kernel 表里「拷贝 ÷ 它」是离屋顶多远，联合版本那一格不小于 0.8 才有 ★2；前向 A/B 表里联合版本「比原模型」不小于噪声带才有 ★3。交成绩用的就是这份报告：checks 是两版的校验；metrics 是联合版本的耗时、拷贝的耗时、前向的配对改进和噪声带，前向不快时没有 forward_gain。你的版本没过校验时，报告不计时，交上去只有校验的结果。

报告是一个 JSON：源码和指纹、模型的设置和种子、这张卡和软件版本、每一轮的耗时，还有计数器和 profile 的读数。交成绩之前，自己复核一遍：

```python
boss.verify(report.path)
```

看每一行：指纹对得上，校验和快不快的结论都一样，才算复核通过。倍数每次都会差一点，换一张卡差得更多，所以只比结论。计数器是采集时的读数，复核不重读。

## 交成绩

<!-- lab:submit -->

## 练习

1. 用你自己的大模型当团队：`from hello_gpu import multiagent`，再 `online = multiagent.run_team(task.team(mine), base_url="https://<服务商>/v1", model="<模型名>")`，地址和模型名照服务商的文档填，接口要兼容 OpenAI 的 chat completions。Key 用 getpass 现场输入，只发给 base_url，不保存；最多请求 12 次，费用按服务商算。这回工程师照你的版本改：它派了哪些方向，换上了没有？再交一份报告 `task.report(mine, joint=online, evidence=ev, profile=prof)`。
2. 第二个热点：SwiGLU 的门控 `F.silu(a) * b` 是两个 kernel，中间结果写回显存再读回来。写一个融合的 kernel 一次算完（HIP 用 `%%hip` 的默认写法 `kernel(a, b, out, n)`，同 2-2），照 2-11 的写法做一个换掉 FeedForward 的模块：沿用原来的 w1、w2、w3，只把中间那一步换成你的 kernel。再 `boss.ab(net, h, boss.swap(net, 你的模块, kind=boss.FeedForward), name="swiglu")`。它省下的比 RMSNorm 多还是少？和 profile 表里的「前向最多快」对得上吗？
3. 推理时一次只来几个 token：`small, hs = boss.model(batch=1, seq=16)`，再 `boss.profile(small, hs)`。热点还在 RMSNorm 吗？比一比表上面那一行的 GPU 时间和「从开始到算完」：数据小的时候，时间花在启动 kernel 上（2-5），融合省下的是启动的次数。

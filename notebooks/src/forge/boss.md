# Boss 铸造城毕业考：综合（实验室）

<!-- lab:header -->

## 准备

毕业考把铸造城串起来：选一个 torch 算子，用你这条路线写一个比它快的 kernel；再让 Agent 在同一个任务上复现；最后交一份谁都能复核的报告。先跑一键检查。

```python
import torch
import torch.nn.functional as F
import hello_gpu as hg
from hello_gpu import boss

torch.manual_seed(0)
env = hg.check_env()
```

```python route=hip
ROUTE = "hip"  # 这本是 HIP 版：你写的、Agent 改的都是 HIP kernel
```

```python route=triton
import triton
import triton.language as tl

ROUTE = "triton"  # 这本是 Triton 版：你写的、Agent 改的都是 Triton kernel
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 版看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

三段：先侦察三个对手，选一个；再看同一套评分标准查得出什么；最后评一版对、但还不够快的 kernel，它也是 Agent 的起点。为什么这样考，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/boss/)。

### 侦察三个对手

三个候选都在 $2^{26}$ 个 FP32 数上算（16384 × 4096，同 2-7、2-9、2-10）：2-7 的 bias + GELU（torch 分两步算）、2-9 的 softmax、2-10 的 RMSNorm。用 2-7 的读写字节计数器数一数 torch 各搬了多少字节，再和拷贝一遍 $x$ 比耗时。拷贝只读一遍、写一遍，是这三个算子能追的屋顶。

```python
x = torch.randn(16384, 4096, device="cuda")  # 2²⁶ 个 FP32 数，268 MB
b, w = torch.randn(4096, device="cuda"), torch.randn(4096, device="cuda")  # 偏置、RMSNorm 的 w：每列一个数
scout = hg.traffic({
    "copy": lambda: x.clone(),  # 屋顶：读一遍、写一遍
    "bias_gelu": lambda: F.gelu(x + b),
    "softmax": lambda: torch.softmax(x, dim=-1),
    "rms_norm": lambda: F.rms_norm(x, (4096,), w, 1e-5),
})
```

看汇总表。「一共 ÷ 最少」是 torch 搬了最少的几倍：bias_gelu 那一行中间结果写回显存、再读回来，是 2 倍，另外两行是几倍？再拿每一行的「中位数 ms」和 copy 比：差得越多，torch 离屋顶越远，越好打。选好一个，写进 OP：

```python
OP = "softmax"  # 选一个："bias_gelu"、"softmax" 或 "rms_norm"
task = boss.task(OP, ROUTE)
task
```

看任务卡：参考答案就是你要打败的那个 torch 写法；七种形状怎么造（softmax 有整行加减 1000 的行）；计时用的数据；你这条路线的 kernel 照哪个约定写；三颗星的标准。

### 评分标准查得出什么

评分标准对两条路线一样，对你和 Agent 也一样：七种形状，每种换两组随机数各比一次；输出前后留护栏，查有没有写到外面、有没有没写到的位置（同 2-2 的 `guard=True`）。每个算子都有一个常见的错，`task.trap` 用 PyTorch 把它写了出来，交给同一套校验：

```python
task.check(task.trap)
```

看 ✓ 和 ✗。bias_gelu 用了 tanh 近似公式（2-5 里分步写的就是它），每个数只差一点，也超出了误差；softmax 没先减最大值，每种形状里都有整行加了 1000 的行，算出 nan；rms_norm 把列数写死成 4096，只有 64 × 4096 那一种 ✓。只在计时用的那种形状上核对，这个错就漏过去了（2-13）。

### 先评一版对但不够快的

同一套评测分两步：先过七种形状，再在 16384 × 4096 上和 torch、拷贝一起计时；没过校验的不计时（同 2-12 的守门）。先评一版对、但还不够快的：bias_gelu 是 GELU 按 double 算的那一版（2-13 闭环的起点），softmax 是 2-9 动手里读三遍的那一版，rms_norm 是 2-10 动手里读两遍的那一版。它也是挑战里 Agent 的起点。

```python
print(task.start)
start = task.version(task.start, name="start")  # HIP 版这一步要编译，要等一会儿
task.check(start)
result = task.compare(start)
```

看对比表的「相对 torch」那一列：start 那一行比 1 大还是小？copy 那一行是屋顶。挑战里你的版本要比 torch 快：这一列不小于 1 只是起码，报告还要看快的幅度够不够大。

## 挑战

三件事：写你的版本，打败 torch；让 Agent 在同一个任务上复现；交一份可复核的报告。三颗星的标准在任务卡上，也在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/boss/)的任务卡上。

### 写你的版本

下面三个单元是三个算子的起手代码，签名和调用方式照任务卡上的约定。只改你选的那一个，三个都运行也没关系。怎么写由你定：读几遍 $x$、每个线程拿几个数、每组多大。TODO 原样时 kernel 算的不是这个算子，校验全 ✗。

```hip route=hip bias_gelu --preset bias_f32 --entry bias_gelu
__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标；第 i 个元素在第 i % cols 列
    if (i < n) out[i] = x[i] + bias[i % cols];  // TODO：写 GELU(x + bias)，整行按 float 算（2-7）
}
```

```hip route=hip softmax --preset rows_f32 --entry softmax
__global__ void softmax(const float* x, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；组里合用 block_max、block_sum（2-9）
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c];  // TODO：写这一行的 softmax，先减这一行的最大值
}
```

```hip route=hip rms_norm --preset norm_f32 --entry rms_norm
__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {
    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b（空指针），不能读
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        out[blockIdx.x * cols + c] = row[c] * w[c];  // TODO：再乘 1 / √(mean(x²) + ε)，ε 写成 1e-5f（2-10）
}
```

```python route=hip
config = {"block": 256}  # 每组几个线程，softmax、rms_norm 要是 wave 大小的整数倍；校验、比较、报告都用它
```

```python route=triton
@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    v = tl.load(x_ptr + offsets, mask=mask) + tl.load(b_ptr + offsets % cols, mask=mask)
    tl.store(out_ptr + offsets, v, mask=mask)  # TODO：存 GELU(v)，不是 v（2-7）

def bias_gelu(x, b, out=None, BLOCK=1024, num_warps=4):
    out = torch.empty_like(x) if out is None else out
    bias_gelu_kernel[(triton.cdiv(x.numel(), BLOCK),)](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK, num_warps=num_warps)
    return out
```

```python route=triton
@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    tl.store(out_ptr + tl.program_id(0) * cols + c, x, mask=c < cols)  # TODO：存这一行的 softmax（2-9：先减最大值，空位别填 0）

def softmax(x, out=None, num_warps=4):  # 一个 program 管一行
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    softmax_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

```python route=triton
@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行
    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=0.0)
    y = x * tl.load(w_ptr + c, mask=c < cols)  # TODO：再乘 1 / √(mean(x²) + ε)，ε 取 1e-5（2-10）
    tl.store(out_ptr + tl.program_id(0) * cols + c, y, mask=c < cols)

def rms_norm(x, w, out=None, num_warps=4):  # 一个 program 管一行
    out = torch.empty_like(x) if out is None else out
    cols = x.shape[-1]
    rms_norm_kernel[(x.numel() // cols,)](x, w, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)
    return out
```

```python route=triton
config = {"num_warps": 4}  # 换配置就改这里；校验、比较、报告都用它
```

包成一版，先校验。`task.version` 记下源码和配置（HIP 是 `%%hip` 单元里的 kernel，Triton 是定义启动函数的那个单元，kernel 要和启动函数写在一起）：报告要在新进程里按它重新编译。

```python
mine = task.version({"bias_gelu": bias_gelu, "softmax": softmax, "rms_norm": rms_norm}[OP], **config)
task.check(mine)
```

看 ✓ 和 ✗：七种形状全 ✓ 才算对。改好以后，重新运行你改的那个单元和这个单元。再和 torch 比：

```python
result = task.compare(mine)
```

看 mine 那一行的「相对 torch」：不小于 1 才可能打败 torch。交成绩看的是报告：快的幅度（配对改进的中位数）还要不小于噪声带，快得太少不算。没过校验时这里不计时 mine。不够快就回头看 2-6、2-9、2-10：读几遍 $x$、每个线程拿几个数、block（Triton 是 `num_warps`）多大。改了配置，校验和这个单元都重新运行。

### 让 Agent 复现

Agent 拿到同一个任务：同样的约定、七种形状、计时的数据。它从动手第三段那一版开始，在 2-13 的闭环里交候选：先过七种形状，再和当前版本配对计时，配对改进的中位数超出噪声带才收。这里回放录好的候选，不调用大模型；每个候选都在一个新进程里裁决，HIP 版每份新源码要编译一次。

```python
loop = task.loop()  # 2-13 的闭环，同一个任务；起点是 task.start
loop.run(task.recorded())  # 录好的 Agent 候选：思考、改了什么、源码
loop.table()
```

看台账：哪个候选没过校验，哪个落在噪声带里，哪个收下了。每个算子的第一个候选都是一处「省事」，只在一部分数据上对。闭环最后的当前版本，就是 Agent 交的版本。

### 交一份可复核的报告

报告把你的版本和 Agent 的版本放进一个新进程：先各编译一次、各过一遍七种形状；你的版本过了，才在 16384 × 4096 上和 torch 轮流测 30 轮。每轮 torch 跑两次（量噪声）、每一版各跑一次，谁先谁后每轮换一次；每次调用之前先换掉缓存（2-3 的冷缓存），免得排在谁后面就沾谁的光；最后量拷贝一遍 $x$。两版的源码和指纹、配置、任务、这张卡和软件版本、每一轮的耗时都写进一个 JSON。

```python
report = task.report(mine, agent=loop)  # agent 也可以是 run_loop 交回的结果，或者一段源码
checks, metrics = report.checks, report.metrics()
```

看报告。校验那两行是你的版本、Agent 的版本各对了几种。计时表里「比 torch」那一列是配对改进的中位数，和 torch 那一行的噪声带比：不小于噪声带，结论才是「比 torch 快」。交成绩用的就是这份报告：checks 是两版的校验；metrics 里 gain、agent_gain 是你的版本、Agent 的版本的配对改进（不快时没有），noise 是噪声带，还有各版的耗时。★2 看 `gain / noise`，★3 看 `agent_gain / noise`，都要不小于 1。你的版本没过校验时，报告不计时，交上去只有校验结果。

报告不是截图：谁拿到这个 JSON，都能在自己的卡上重跑一遍。交成绩之前，先自己复核：

```python
boss.verify(report.path)
```

看每一行：指纹对得上，校验结果一样，比 torch 快还是慢也一样，才算复核通过。倍数每次都会差一点，换一张卡差得更多，所以只比结论。快的幅度贴着噪声带时，重跑一遍结论就可能翻过来：这样的「加速」不能当证据。

## 交成绩

<!-- lab:submit -->

## 练习

1. 用你自己的大模型当 Agent：`from hello_gpu import agentlab`，再 `online = agentlab.run_loop(task.loop(), base_url="https://<服务商>/v1", model="<模型名>")`，地址和模型名照服务商的文档填，接口要兼容 OpenAI 的 chat completions 和工具调用。Key 用 getpass 现场输入，只发给 base_url，不保存；最多请求 12 次，费用按服务商算。它交了几个候选、收下几个？再交一份报告 `task.report(mine, agent=online)`：它的版本比录好的那一版快吗？`online.save("my-boss.json")` 存下来，以后 `task.loop().run(agentlab.recorded(ROUTE, "my-boss.json", op=OP))` 不请求大模型也能回放。
2. 换一个算子再考一遍：OP 改成另一个，从任务卡那个单元往下重新运行（侦察那个单元不用再跑）。三个算子里，哪个最难打败 torch？对照侦察那一段：torch 离屋顶越近，越难打。
3. 复核查得出什么：`import hashlib, json, pathlib`，`data = json.loads(pathlib.Path(report.path).read_text())`，把 `data["versions"]["mine"]["source"]` 里的一个常数改掉、sha256 不动，存成 `bad.json`（`pathlib.Path("bad.json").write_text(json.dumps(data, ensure_ascii=False))`），再 `boss.verify("bad.json")`：它停在哪一步？把 sha256 也换成改过的源码的指纹（`hashlib.sha256(源码.encode()).hexdigest()`）再复核一遍呢？指纹管的是什么，重跑管的是什么？

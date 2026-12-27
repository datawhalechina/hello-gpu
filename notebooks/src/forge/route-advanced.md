# 2-6 路线进阶：写法与配置（实验室）

<!-- lab:header -->

## 准备

这一关两条路线都要编译 kernel，还要用到这张卡的 CU 数和 wave 大小。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 CU 数和 wave 大小，后面数组数、数 wave 都要用。

## 动手

三段：先看启动时交给 GPU 的配置，再换每组的大小，最后把组数定死。每组多大、每个线程算几个、一共派出几个 wave，怎样决定硬件用不用得满，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/route-advanced/)。

### 启动配置

kernel 只写一个线程（Triton 版：一个 program）做什么；派几组、每组多大，是启动时交给 GPU 的配置。下面接着用 [2-2](https://datawhalechina.github.io/hello-gpu/forge/first-real-kernel/) 改好的 vector add。HIP 版每组几个线程由 `block` 定；Triton 版每块几个元素由 `BLOCK` 定（Triton 的教程里常写作 `BLOCK_SIZE`），一个 program 有几个 wave 由 `num_warps` 定。

```hip route=hip
__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标
    if (i < n) out[i] = a[i] + b[i];                // 多出来的线程什么也不做
}
```

```python route=triton
@triton.jit
def add_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n  # 最后一块伸到数组外面的部分不读不写
    x = tl.load(a_ptr + offsets, mask=mask)
    y = tl.load(b_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

def vector_add(a, b, out, BLOCK=1024, num_warps=4, programs=None):
    grid = (programs or triton.cdiv(a.numel(), BLOCK),)  # 不写 programs 就派满：块数向上取整
    add_kernel[grid](a, b, out, a.numel(), BLOCK=BLOCK, num_warps=num_warps)
    return out
```

后面都用这一组数据：$2^{26}$ 个元素，四个数组各 256 MiB。`expected` 是参考答案：每个配置都先和它比，算对了才计时。

```python
n = 1 << 26
x = torch.randn(n, device="cuda")
y = torch.randn_like(x)
out = torch.empty_like(x)
expected = x + y
```

按默认配置启动一次。HIP 版这次排进另开的一个 stream；Triton 版第一次用这组 `BLOCK`、`num_warps`，先编译再启动。

```python route=hip
side = torch.cuda.Stream()                     # 另开一个 stream（HIP 里用 hipStreamCreate 建）
side.wait_stream(torch.cuda.current_stream())  # side 先等默认 stream 上生成 x、y 的活做完
with torch.cuda.stream(side):                  # 这一段里启动的 kernel 都排进 side
    vector_add(x, y, out=out, block=256)       # 相当于 vector_add<<<⌈n / 256⌉, 256, 0, side>>>
torch.cuda.current_stream().wait_stream(side)  # 默认 stream 再等 side 算完，下一行才读得到结果
torch.equal(out, expected)
```

```python route=triton
vector_add(x, y, out, BLOCK=1024, num_warps=4)
torch.equal(out, expected)
```

看输出里的 True：算对了。HIP 版的启动由 hello_gpu 替你写：按 $\lceil n / \text{block} \rceil$ 算出组数，用 `hipLaunchKernelGGL` 把 kernel 排进当前的 stream。三尖括号里依次是组数、每组线程数、动态 LDS 的字节数和 stream。

同一个 stream 里的活按排队的顺序做；不同 stream 之间不保证先后，所以要用 `wait_stream` 说清谁等谁（HIP 里是 `hipStreamWaitEvent`）。Triton 版也排进 PyTorch 当前的 stream；`BLOCK`、`num_warps` 在编译时就定死了，换一组就另编一份 kernel。

配置写错了，在哪一步报错？

```python route=hip
try:
    vector_add(x, y, out=out, block=2048)  # 每组 2048 个线程
except RuntimeError as error:
    print(str(error).splitlines()[0])
```

```python route=triton
try:
    vector_add(x, y, out, BLOCK=1000)  # 每块 1000 个元素
except Exception as error:
    print(error)
```

看输出里的报错。HIP 版：hello_gpu 启动前用 `hipDeviceGetAttribute` 查出这张卡一组最多几个线程，超了就不启动；启动后马上调用 `hipGetLastError`，查启动本身有没有出错。Triton 版：`tl.arange` 的长度要是 2 的幂，编译时就报错，还指出是 kernel 的哪一行。

kernel 跑起来以后出的错，启动这一行查不出来：HIP 文档的例子要等到 `hipDeviceSynchronize` 同步时才查。所以报错的那一行，不一定是出错的那一行。

### 每组多大

一组几个线程，定下一组有几个 wave；组数乘每组的 wave 数，就是这次一共派出去的 wave。`hg.sweep` 把每个配置先算一遍、和 `expected` 比，算对了才计时，最后列表、画柱状图。HIP 版换 `block`，一个线程还是算一个元素；Triton 版 `BLOCK` 和 `num_warps` 各换三个。

```python route=hip
sizes = hg.sweep(
    lambda block: vector_add(x, y, out=out, block=block),
    [{"block": b} for b in (32, 64, 128, 256, 512, 1024)],
    expect=expected, bytes_moved=12 * n,  # 每个元素读 4 + 4 字节，写 4 字节
)
```

```python route=triton
sizes = hg.sweep(
    lambda BLOCK, num_warps: vector_add(x, y, out, BLOCK=BLOCK, num_warps=num_warps),
    [{"BLOCK": b, "num_warps": w} for b in (256, 1024, 4096) for w in (1, 4, 16)],
    expect=expected, bytes_moved=12 * n,  # 每个元素读 4 + 4 字节，写 4 字节
)
```

看表里的「每组 wave」「每个线程算几个」和「带宽 GB/s」：哪几行明显慢？「每个 CU 分到的 wave」是整个 kernel 平均每个 CU 要接的 wave 数。一个 CU 同时住不下这么多，后来的组排队，等前面的做完再进去。

### 组数定死以后

组数也可以不跟着 $n$ 走，按这张卡来定：比如每个 CU 派 4 组，数据再多也是这么多组。这样一来，每个线程就得多算几个元素。先看看组数定死、每个线程还只算一个，会怎样。

```python route=hip
cus = card["cus"]
fixed = hg.sweep(
    lambda block, groups=None: vector_add(x, y, out=out, block=block, grid_limit=groups),
    [{"block": 256, "groups": g * cus} for g in (1, 4, 16, 64)] + [{"block": 256}],  # 最后一个不定组数
    expect=expected, bytes_moved=12 * n,
)
```

```python route=triton
cus = card["cus"]
fixed = hg.sweep(
    lambda BLOCK, num_warps, programs=None: vector_add(x, y, out, BLOCK, num_warps, programs),
    [{"BLOCK": 1024, "num_warps": 4, "programs": g * cus} for g in (1, 4, 16, 64)]
    + [{"BLOCK": 1024, "num_warps": 4}],  # 最后一个不定组数
    expect=expected, bytes_moved=12 * n,
)
```

看输出：定了组数的四行都算错了。没写到的元素，正好是 $n$ 减去组数乘每组管的元素（HIP 版是每组的线程数，Triton 版是 `BLOCK`）：kernel 里一个线程只算一个，后面的没人算。算错的配置 `hg.sweep` 不计时：只算了一小部分当然快，这种快是假的。

## 挑战

两件事：先补上循环，让定死的组数算完任意长度；再让组数只等于 CU 数，把每组的配置调到用得满这张卡。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/route-advanced/)的任务卡上。

### 补上循环

`add_loop` 照着 vector add 写，组数在启动时定死。改标了 TODO 的地方：算完这一个（Triton 版：这一块），往后跳过整个网格一轮算的元素，接着算，直到超出 $n$。

```hip route=hip
__global__ void add_loop(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];  // TODO：改成循环：算完 i，i 加上一轮的线程数 gridDim.x * blockDim.x，直到 i ≥ n
}
```

```python route=triton
@triton.jit
def add_loop_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK  # TODO：改成 for start in tl.range(这一块的开头, n, 步长):
    offsets = start + tl.arange(0, BLOCK)  # 下面五行缩进进循环；步长是一轮的元素数 tl.num_programs(0) * BLOCK
    mask = offsets < n
    x = tl.load(a_ptr + offsets, mask=mask)
    y = tl.load(b_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

def add_loop(a, b, out, programs, BLOCK=1024, num_warps=4):
    add_loop_kernel[(programs,)](a, b, out, a.numel(), BLOCK=BLOCK, num_warps=num_warps)  # 组数定死：programs 个
    return out
```

用七个长度校验，组数等于 CU 数：有比一轮还短的，有比一轮少一个、多一个的，也有要算很多轮的。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
lengths = [1, 1000, 256 * cus - 1, 256 * cus + 1, 1 << 20, (1 << 22) + 3, 1 << 24]  # 一轮是 256 × CU 数个元素
checks = hg.check(lambda a, b, out: add_loop(a, b, out=out, grid_limit=cus),
                  torch.add, lengths, inputs=2, guard=True)
```

```python route=triton
lengths = [1, 1000, 1024 * cus - 1, 1024 * cus + 1, 1 << 20, (1 << 22) + 3, 1 << 24]  # 一轮是 1024 × CU 数个元素
checks = hg.check(lambda a, b, out: add_loop(a, b, out, programs=cus),
                  torch.add, lengths, inputs=2, guard=True)
```

看输出里的 ✓ 和 ✗：七个长度全 ✓，才拿得到 ★1。没改的时候，比一轮长的四个长度都 ✗：有元素没写到。改好以后，重新运行 `add_loop` 那个单元和这个单元。

循环补好了，把「组数定死以后」那一遍再扫一次，换成 `add_loop`：

```python route=hip
looped = hg.sweep(
    lambda block, groups=None: add_loop(x, y, out=out, block=block, grid_limit=groups),
    [{"block": 256, "groups": g * cus} for g in (1, 4, 16, 64)] + [{"block": 256}],
    expect=expected, bytes_moved=12 * n,
)
```

```python route=triton
looped = hg.sweep(
    lambda BLOCK, num_warps, programs: add_loop(x, y, out, programs, BLOCK, num_warps),
    [{"BLOCK": 1024, "num_warps": 4, "programs": g * cus} for g in (1, 4, 16, 64)]
    + [{"BLOCK": 1024, "num_warps": 4, "programs": triton.cdiv(n, 1024)}],  # 最后一个派满：每个 program 只算一块
    expect=expected, bytes_moved=12 * n,
)
```

看输出：这回每一行都算对了。带宽随组数怎么变？最慢的那一行，每个 CU 分到几个 wave？

### 组数只等于 CU 数

★2、★3 拿 `add_loop` 和派满组的 vector add（下面叫 full）比有效带宽：★2 每个 CU 派 4 组，★3 组数只等于 CU 数，都要达到 full 的 90%。组数少了，每组就得大一些，wave 才够用；wave 少了为什么慢，见新手村的[藏起等待](https://datawhalechina.github.io/hello-gpu/novice/latency-hiding/)。

HIP 版多试几个 `block`，挑最快的；Triton 版写几个候选配置，让 autotune 挑。起始的候选都偏小：HIP 版只有每组 64、128 个线程两种，Triton 版是 `BLOCK = 128`、`num_warps = 4`，一个线程一轮只算一个元素。

```python route=hip
one = hg.sweep(
    lambda block, groups: add_loop(x, y, out=out, block=block, grid_limit=groups),
    [{"block": b, "groups": cus} for b in (64, 128)],  # TODO：再加几个更大的 block，最大 1024
    expect=expected, bytes_moved=12 * n,
)
best = one.best or {"block": 256}  # 算对了的配置里最快的那个；一个都没算对时先用 256
```

```python route=triton
tuned_kernel = triton.autotune(
    configs=[triton.Config({"BLOCK": 128}, num_warps=4)],  # TODO：再写几个候选，BLOCK 和 num_warps 都换一换
    key=["n"],  # n 变了才重新挑
)(add_loop_kernel)

def add_tuned(a, b, out, programs):
    tuned_kernel[(programs,)](a, b, out, a.numel())  # BLOCK、num_warps 用 autotune 挑出来的
    return out

add_tuned(x, y, out, programs=cus)  # 第一次调用：每个候选都编译、计时，挑最快的
print(tuned_kernel.best_config)
```

看输出：HIP 版看表里哪个 `block` 最快、每个 CU 分到几个 wave；Triton 版看 autotune 挑出的 `BLOCK` 和 `num_warps`。只有一个候选时 autotune 不计时，直接用它。

```python route=hip
result = hg.compare(
    {"torch": lambda: torch.add(x, y, out=out),
     "full": lambda: vector_add(x, y, out=out),
     "four": lambda: add_loop(x, y, out=out, grid_limit=4 * cus),
     "one": lambda: add_loop(x, y, out=out, block=best["block"], grid_limit=cus)},
    bytes_moved=12 * n,
    baseline="full",
)
metrics = result.metrics("one")
```

```python route=triton
result = hg.compare(
    {"torch": lambda: torch.add(x, y, out=out),
     "full": lambda: vector_add(x, y, out),
     "four": lambda: add_loop(x, y, out, programs=4 * cus),
     "one": lambda: add_tuned(x, y, out, programs=cus)},
    bytes_moved=12 * n,
    baseline="full",
)
metrics = result.metrics("one")
```

看「相对 full」那一列：four 那一行不小于 0.9 才有 ★2，one 那一行不小于 0.9 才有 ★3。one 不够，就回到上一个单元多试几个配置，再运行这个单元。

## 交成绩

<!-- lab:submit -->

## 练习

1. 把挑战里的组数换成 CU 数的 2 倍、8 倍，各扫一遍每组的配置（HIP 版扫 `block`，Triton 版用 `hg.sweep` 扫 `add_loop` 的 `BLOCK` 和 `num_warps`）。每种组数下，带宽够得上 full 九成的配置里（full 的带宽在上面的对比表里），最小的那个每个 CU 分到几个 wave？三种组数比一比。
2. HIP 版：组数只有 CU 数 1/4 的 `add_loop` 占不满这张卡。把数据切成 4 段，每段排进自己的 stream，和 4 段都排在默认 stream 上比一比总时间（记得两头都用 `wait_stream`，再用 `hg.bench` 计时）。Triton 版：运行 `add_tuned(x, y, out, programs=4 * cus)`，再看 `tuned_kernel.best_config`：组数变了，它重新挑了吗？autotune 只在 `key` 里的参数变了时重新挑。
3. 让一个线程一轮算两个元素：HIP 版在循环里先读出 $i$ 和 $i + \text{一轮的线程数}$ 两处，再一起写，步长翻倍；Triton 版把 `BLOCK` 翻倍、`num_warps` 不变。组数只等于 CU 数时，同样的每组线程数，有效带宽怎么变？每个线程同时等着的读多了，wave 少一些也能把显存用满吗？

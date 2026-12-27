# 3-3 硬件计数器与指令追踪：rocprofv3（实验室）

<!-- lab:header -->

## 准备

这一关用 ROCm 自带的 rocprofv3 看 kernel 在真卡上做了什么。被看的 kernel 都用 HIP 写：rocprofv3 看的是编好的机器指令，两条路线编出来的是同一种指令（3-2），所以 Triton 路线也一样，一键检查里「HIP 编译工具」那一行要是 ✓。

```python
import torch
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
card = hg.device_card()
prof = hg.check_profiler()
```

`hg.check_profiler()` 查这一关的工具，看它的四行。rocprofv3：在哪、哪一版。硬件计数器：rocprofv3 在这张卡上列出了多少个，名字在 `prof.counters` 里，例如 `[name for name in prof.counters if name.startswith("SQ_")]`。指令追踪：AMD 的支持表里有没有这个架构，解码用的库在哪。功耗模式：RDNA3、RDNA4 在 auto 模式下关掉了一部分硬件模块的计数器时钟，那些计数器读出来是 0（[rocprofv3 文档](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html#gpu-performance-level)）。云平台上一般改不了功耗模式，这一关照样能做：动手第一段会教你认出这种 0。

## 动手

三段：先用计数器数一数 vector add 做了多少事，核对每个读数靠不靠得住；再用指令追踪看一个 wave 的周期花在哪几条指令上；最后换一个算得多的 kernel，看两样证据怎样一起变。两样工具各自怎么采数据、看得到什么、看不到什么，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/counters-trace/)。

### 计数器：先核对，再相信

还是 [2-2](https://datawhalechina.github.io/hello-gpu/forge/first-real-kernel/) 的 vector add。这一关计时、校验都用这组数据：$2^{24}$ 个 0 到 1 之间的随机数。

```hip
__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
```

```python
n = 1 << 24
x = torch.rand(n, device="cuda")
y = torch.rand_like(x)
out = torch.empty_like(x)
```

`hg.counters` 另起一个进程，让 rocprofv3 运行这个 kernel 并读硬件计数器：一组 256 个线程，组数跟着 $n$ 走；先启动 1 次热身，再启动 3 次，读数取中位数。读计数器时 rocprofv3 让 kernel 一个接一个地跑，这时测出的时间不能当成绩，计时还是用 `hg.compare`。

```python
add = hg.counters(vector_add, n=n)
```

看表里的四个计数器，每个都有一个能算出来的数可以对照。

- `SQ_WAVES_sum` 是发出了几个 wave。对照按启动配置算：$2^{24}$ 个线程，每 32 个一个 wave（卡片上的 wave 大小）。✓ 说明这台机器上读计数器这条路是通的。
- `SQ_INSTS_VALU` 是执行了几条 `v_` 指令。「每个 wave」那一列除以了 wave 数，对照是 `hg.isa` 在汇编里数的向量运算条数（[3-2](https://datawhalechina.github.io/hello-gpu/trial/read-isa/)）。vector add 没有循环，每个 wave 把每条 `v_` 指令执行一遍，两个数应该一样；不一样，就说明这个计数器数的不是我们以为的那样，也先别用。
- `TCP_REQ` 是 L0 向量缓存收到的缓存行访问；`FETCH_SIZE` 是从显存读进来多少 KB，对照是 `a`、`b` 各读一遍的量。

标「0：没测到」的计数器不能用：kernel 确实读了 128 MiB，读数却是 0，是这张卡在当前功耗模式下没给那个模块的计数器开时钟（准备里 `hg.check_profiler()` 的最后一行）。哪些对得上、哪些是 0，以你这张卡的输出为准，后面只拿对得上的计数器下结论。

### 指令追踪：一个 wave 的周期花在哪

计数器加的是一整次启动。指令追踪（thread trace）记的是一部分 wave 的每一条指令：什么时候开始、做了多久、中间空了多久。rocprofv3 一次只追踪一个着色器引擎（SE）里一个 WGP 上的 wave；`hg.thread_trace` 只看其中一条 SIMD（SIMD 0），启动 2 次，追踪第 2 次。

```python
add_trace = hg.thread_trace(vector_add, n=n)
```

先看第一行：这次启动有 52 万多个 wave，追踪到的只有几千个，都在那一条 SIMD 上。表里的数都是每个 wave 的平均。「周期」是 Latency 加 Idle：Latency 从这条指令开始算到做完，含发不出去、卡住的 Stall；Idle 是上一条做完到这一条开始之间空着的时间（[AMD 的说明](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-thread-trace.html#stats-csv)）。一个 wave 每条指令的周期加起来，近似它从开始到结束。

再找周期最多的那一条：`s_wait_loadcnt`。3-2 讲过，它等两条读回来。「按类别」里等访存占了大头，一个 wave 的大部分时间在等数据：这就是「慢在访存」在指令追踪里的样子。程序控制那一份几乎都在最后的 `s_endpgm` 上：它先隐含一条 `s_wait_idle`，等这个 wave 的读写全部做完才结束（[RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) 16.5 节），记的是最后那条写的时间。

### 算得多的 kernel

把 vector add 换成 poly：一样读两个数、写一个数，中间多了 1024 次乘加，每一次都要用上一次的结果。照 [2-4](https://datawhalechina.github.io/hello-gpu/forge/roofline/) 的屋顶线，它每个字节要算的次数在拐点右边。

```hip
__global__ void poly(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = a[i], y = b[i];
        for (int k = 0; k < 1024; ++k) y = y * x + 0.5f;  // 1024 次乘加，后一次要用前一次的 y
        out[i] = y;
    }
}
```

先读计数器，再追踪。poly 每个 wave 要执行一千多条指令，追踪的数据多、解码慢，所以追踪时 $n$ 取小一点：要看的是一个 wave 怎样花周期，用不着整个数组。

```python
poly_counts = hg.counters(poly, n=n)
poly_trace = hg.thread_trace(poly, n=1 << 20)
```

计数器（动手第一段核对过 `SQ_INSTS_VALU` 的话）：每个 wave 执行了一千多条 `v_` 指令，汇编里只有几十条。汇编数的是写了几条，计数器数的是执行了几条，循环每转一圈都要再执行一遍。追踪：「按类别」里，周期挪到了向量运算上。每条乘加（`v_fma` 开头）的 Idle 不小：它要等上一条乘加的结果，发射的机会还要和同一条 SIMD 上别的 wave 轮着用（[3-1](https://datawhalechina.github.io/hello-gpu/trial/rdna4-microarch/) 的发射）。

最后比一比耗时：

```python
heavy = hg.compare({"vector_add": lambda: vector_add(x, y, out=out), "poly": lambda: poly(x, y, out=out)},
                   bytes_moved=12 * n)
```

看「相对 vector_add」那一列：poly 那一行比 1 小得多，读写的字节一样多，它却慢得多，时间不在搬数据上。三样证据指向同一处：计数器说执行的运算指令多了，追踪说周期花在运算上，计时说字节一样、耗时长了。poly 慢在算。

## 挑战

`chunks` 也是 vector add：每 32 个线程（一个 wave）管连续 1024 个数，每个线程转 32 圈、一圈算一个。它比 vector_add 慢得多。先用这一关的工具给它定罪，再改一行，用同样的证据证明改对了。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/counters-trace/)的任务卡上。

### 给 chunks 定罪

```hip
__global__ void chunks(const float* a, const float* b, float* out, int n) {
    int lane = threadIdx.x % 32, wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    #pragma unroll 1  // 不展开循环：一圈就是一圈
    for (int r = 0; r < 32; ++r) {  // 第 r 圈
        int i = wave * 1024 + lane * 32 + r;  // lane 0 管第 0–31 个，lane 1 管第 32–63 个……
        if (i < n) out[i] = a[i] + b[i];
    }
}
```

一组 256 个线程、每个线程算 32 个数，一组管 8192 个数。组数照这个算，用 `grid_limit` 定下来。

```python
def groups(m):  # m 个数要几组
    return (m + 8191) // 8192

blocks = groups(n)
slow = hg.compare({"add": lambda: vector_add(x, y, out=out),
                   "chunks": lambda: chunks(x, y, out=out, grid_limit=blocks)}, bytes_moved=12 * n)
```

看「相对 add」那一列：读写的字节一样多，chunks 慢得多。是多干了活，还是等得久？追踪它：

```python
suspect = hg.thread_trace(chunks, n=n, grid_limits=blocks)
```

看「执行」那一列：循环里的指令，每个 wave 执行 32 次。再看「按类别」：周期的大头在访存上（向量访存、等访存），每一圈都在读、在等数据。同样的字节等得久，嫌疑落在怎么读上。同一圈里，lane 0 读第 $1024w + r$ 个数，lane 1 读第 $1024w + 32 + r$ 个……相邻两个 lane 隔 32 个 float，也就是 128 字节：一条读指令的 32 个 lane 散在 32 处。vector_add 的一条读，32 个 lane 读的是挨着的 128 字节（[1-8 排好队一起取](https://datawhalechina.github.io/hello-gpu/novice/coalescing/)）。

### 改一行，再拿证据

改 `mine` 里标了 TODO 的那一行。每个 wave 还管那 1024 个数，每个线程还转 32 圈，只换第 $r$ 圈谁读哪个数：让同一圈里 32 个 lane 读挨着的 32 个数。

```hip
__global__ void mine(const float* a, const float* b, float* out, int n) {
    int lane = threadIdx.x % 32, wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    #pragma unroll 1
    for (int r = 0; r < 32; ++r) {
        int i = wave * 1024 + lane * 32 + r;  // TODO：改成同一圈里 32 个 lane 读挨着的 32 个数
        if (i < n) out[i] = a[i] + b[i];
    }
}
```

用七个长度校验，组数照长度算：有比一组还短的，有凑不满一组的，也有很长的。`guard=True` 同 2-2，还查有没有写到输出外面。

```python
lengths = [1, 1000, 8191, 8193, 1 << 20, (1 << 22) + 3, 1 << 24]
checks = hg.check(lambda a, b, out: mine(a, b, out=out, grid_limit=groups(a.numel())),
                  torch.add, lengths, inputs=2, guard=True)
```

看输出里的 ✓ 和 ✗：七个长度全 ✓ 才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

接下来拿证据，都是 chunks 和 mine 比：两个 kernel 的组数、每组线程数一样，每个 wave 干的活也一样多，只差同一圈里谁读哪个数。先看计数器，做了多少：

```python
same = hg.counters({"chunks": chunks, "mine": mine}, n=n, grid_limits=blocks)
```

`SQ_WAVES_sum`、`SQ_INSTS_VALU` 两边几乎一样：活没变。`TCP_REQ` 不是 0 的话，chunks 每个 wave 要的缓存行比 mine 多好多倍：同一条读的 32 个 lane 落在 32 处。再看指令追踪，时间花在哪：

```python
evidence = hg.thread_trace({"chunks": chunks, "mine": mine}, n=n, grid_limits=blocks)
```

看最后那张对照表：每个 wave 花在访存上的周期（发读写、等数据、等写完），mine 不到 chunks 的三分之一，才有 ★2。最后计时：

```python
result = hg.compare(
    {"add": lambda: vector_add(x, y, out=out),
     "chunks": lambda: chunks(x, y, out=out, grid_limit=blocks),
     "mine": lambda: mine(x, y, out=out, grid_limit=blocks)},
    bytes_moved=12 * n,
)
metrics = result.metrics("mine") | evidence.metrics("mine", base="chunks")
```

看「相对 add」那一列：mine 那一行不小于 0.8（耗时不超过 vector_add 的 1.25 倍），才有 ★3。三样证据都指向同一处，才算证明了 chunks 慢在哪：计数器说活一样多，追踪说周期花在访存上、改了以后少了，计时说快了。

## 交成绩

<!-- lab:submit -->

## 练习

1. 换一个功耗模式（只在自己的机器上做，要 sudo）：照 [rocprofv3 文档](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html#gpu-performance-level)在终端里把功耗模式切到 `profile_standard`（`amd-smi` 里叫 `STABLE_STD`），重新运行准备里的 `hg.check_profiler()` 和挑战里的 `hg.counters`。哪些计数器从 0 变成了有意义的数？chunks 和 mine 从显存读进来的（`FETCH_SIZE`）一样多吗？L0 收到的访问（`TCP_REQ`）差几倍？做完照文档切回 `auto`。
2. 跨度和耗时：在 chunks 那个单元的 kernel 前面加一行 `constexpr int S = 4;`，再把算 `i` 的那一行换成 `int i = wave * 1024 + (r / S) * 32 * S + lane * S + r % S;`。$S$ 是同一圈里相邻两个 lane 隔几个数：$S = 1$ 就是改好的 mine，$S = 32$ 就是原来的 chunks。$S$ 依次取 2、4、8、16，每次重新运行 chunks 那个单元，再运行「给 chunks 定罪」的计时和追踪两个单元。跨度到多少开始明显变慢？每个 wave 的访存周期跟着怎么变？
3. 追踪的只是一条 SIMD 上的 wave：`hg.thread_trace(chunks, n=n, grid_limits=blocks, simd=2)`，换 SIMD 2 再追踪一次。每个 wave 的周期和 SIMD 0 那次差多少？拿追踪的数比两个 kernel 时，为什么要比同一种数（都是每个 wave 平均、都在同一条 SIMD 上、组数和每组线程数都一样）？

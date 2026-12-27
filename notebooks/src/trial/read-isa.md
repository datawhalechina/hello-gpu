# 3-2 读懂 ISA：源码与机器指令（实验室）

<!-- lab:header -->

## 准备

这一关把自己写的 kernel 编成汇编来读：HIP 版用 hipcc，Triton 版用 Triton 自带的编译器。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 gfx 架构就是汇编的目标：RX 9070 XT 是 gfx1201（RDNA4），这一关的指令名按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）写。别的架构指令名有出入，例如 RDNA3（gfx11）上等待向量读写作 `s_waitcnt vmcnt(N)`。

## 动手

三段：先把 vector add 编成汇编，对着源码一行一行看；再分清 `s_` 和 `v_` 两种指令；最后看 kernel 在哪里等数据，一个 wave 同时有多少读在路上。每类指令管什么、出处在 ISA 哪一节，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/read-isa/)。

### 一行源码变成几条指令

还是 [2-2](https://datawhalechina.github.io/hello-gpu/forge/first-real-kernel/) 的 vector add。`hg.isa` 取出它编成的汇编，按源码一行一行列。

- HIP 版：`%%hip` 先编译。`hg.isa` 再让 hipcc 把单元里的源码单独编一遍：只编 GPU 那一半，输出汇编，并记下每条指令来自源码哪一行。
- Triton 版：启动 kernel 时，Triton 先编译、再启动，然后返回编好的 kernel。从中间表示到汇编，每一步的结果都存在它的 `asm` 里。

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
```

这一关都用这组数据：$2^{24}$ 个元素，三个数组各 64 MiB。

```python
n = 1 << 24
x = torch.randn(n, device="cuda")
y = torch.randn_like(x)
out = torch.empty_like(x)
```

```python route=hip
isa = hg.isa(vector_add)
```

```python route=triton
compiled = add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)  # 启动一次，返回编好的 kernel
isa = hg.isa(compiled)
```

看输出的三段。第一段：kernel 一共几条指令，用了几个 VGPR、几个 SGPR，每类指令各几条；最后一行是完整汇编的位置，HIP 版是 hipcc 输出的 .s 文件，Triton 版在 `compiled.asm["amdgcn"]`。第二段按源码一行一行列，「条数」是这一行编出几条指令。第三段是全部指令，按程序顺序排，「行」是它来自源码哪一行。编译器会把几行的指令交错排开，同一行的指令不一定挨着；写 – 的，编译器没把它记在哪一行上。

放大一行。HIP 版看 `if` 那一行编出的指令。Triton 版看 `x = tl.load(...)` 这一行在 Triton 的四步里各变成了什么：TTIR 是不管硬件的块级程序；TTGIR 给数据挂上布局，定下每个线程拿哪几个数；LLIR 是一个线程自己的 LLVM IR；AMDGCN 是汇编。

```python route=hip
isa.line("if (i < n)")
```

```python route=triton
isa.stages("x = tl.load")
```

看输出。HIP 版：这一行编出比较（`v_cmpx`）、整段跳过（`s_cbranch_execz`）、读两个数、算 `out` 的地址、等、加、写，对着「类别」一列一条条找出来；`a[i]`、`b[i]` 的地址是从 `i` 算出来的，编译器把那几条记在了第 2 行。Triton 版：TTIR 里这一行是对整块 1024 个数的 `tt.load`；TTGIR 把它换成了 buffer 读 `amdg.buffer_load`，布局 `#blocked` 里的 `sizePerThread` 是每个线程拿几个连续的数。它是 4 时，LLIR 里是返回 `<4 x float>` 的 buffer 读，AMDGCN 里是 `buffer_load_b128`：一条指令给每个 lane 读 16 字节。

### 标量和向量

`hg.isa` 表里的「类别」按指令开头分。`s_` 开头的标量指令，一个 wave 只算一份，数放在 SGPR；`v_` 开头的向量指令，每个 lane 算一份，数放在 VGPR。读数据也分两种：`s_load` 经标量缓存把全组一样的数读进 SGPR，例如 kernel 参数；`global_load` 每个 lane 读自己的地址，读进 VGPR。

看算下标的那一行：哪些数全组一样，哪些每个线程不一样？

```python route=hip
index = isa.line("int i =")
```

```python route=triton
index = isa.line("offsets =")
```

看输出。组的编号（HIP 版 `blockIdx.x`，Triton 版 `tl.program_id(0)`）全组一样，wave 开始时就放在 SGPR 里，RDNA4 上是 `ttmp9`（ISA 3.5.3.4 节表 12）。线程在组里的编号每个 lane 不一样，放在 VGPR 的 `v0`。一条运算只要有一个数在 VGPR，就是 `v_` 指令，结果也在 VGPR。

再回到上一段放大的那一行（Triton 版：`mask = offsets < n` 和 `x = tl.load(...)` 两行，在第三段的列表里找）。比较是 `v_cmp` 开头的向量指令，结果是每个 lane 一位的掩码，存在 SGPR 里（`vcc`），或者直接写进 `exec`（`v_cmpx` 开头的）。`exec` 是这个 wave 的执行掩码，位是 0 的 lane 不干活。写 `exec` 的指令（`v_cmpx`，或者 `s_and_saveexec` 这类 `s_` 指令），常常还跟着一条 `s_cbranch_execz`（一个 lane 都不干活，就整段跳过），这就是 [1-6](https://datawhalechina.github.io/hello-gpu/novice/divergence/) 讲的分支：整个 wave 走同一条路，不满足条件的 lane 跟着走、不干活。

### 等数据

读显存的指令发出去，wave 接着往下发，不等数据回来。要用读回来的数之前，编译器插一条等待：RDNA4 上等向量读的是 `s_wait_loadcnt N`，等到这个 wave 还在路上的读不超过 `N` 条；读按发出的顺序回来（ISA 5.7.1 节）。等标量读的是 `s_wait_kmcnt`。第一段的「同时在路上的读」按程序顺序数：一个 lane 最多同时等着多少字节的读。

下面换成 [2-6](https://datawhalechina.github.io/hello-gpu/forge/route-advanced/) 的 `add_loop`：组数定死，每个线程（Triton 版：每个 program）循环算完自己那一份。这一段把 wave 压到最少：一组只有一个 wave，组数等于 SIMD 数（每个 CU 两条 SIMD，见 [3-1](https://datawhalechina.github.io/hello-gpu/trial/rdna4-microarch/) 的剖面图）。一个 wave 等数据时，它那条 SIMD 上没有别的 wave 来填空。

```hip route=hip
__global__ void add_loop(const float* a, const float* b, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = a[i] + b[i];  // 一圈算一个：读 a[i]、b[i]，等它们回来，加，写
}
```

```python route=triton
@triton.jit
def add_loop_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):  # 一圈算一块
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(a_ptr + offsets, mask=mask)
        y = tl.load(b_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

def add_loop(a, b, out, programs, BLOCK=32):  # 派 programs 个，一个 program 只有一个 wave；返回编好的 kernel
    return add_loop_kernel[(programs,)](a, b, out, a.numel(), BLOCK=BLOCK, num_warps=1)
```

```python
simds = 2 * card["cus"]  # 这张卡的 SIMD 数：每个 CU 两条
```

```python route=hip
loop = hg.isa(add_loop)
```

```python route=triton
loop = hg.isa(add_loop(x, y, out, programs=simds))
```

看程序顺序那一段里的循环：读两条（`a`、`b` 各一条），加之前有一条 `s_wait_loadcnt 0x0`：两条都回来才往下加、写，再跳回去读下一圈。第一段写着同时在路上的读：每个 lane 最多 8 字节，就是这两条 4 字节的读。

这样等，代价多大？同一个 kernel 计时两次：full 派满，组数跟着 $n$ 走；few 只派 SIMD 数个 wave。

```python route=hip
waits = hg.compare(
    {"full": lambda: add_loop(x, y, out=out),  # 派满：一个线程只算一个
     "few": lambda: add_loop(x, y, out=out, block=card["wave"], grid_limit=simds)},  # 一组一个 wave
    bytes_moved=12 * n,  # 每个元素读 4 + 4 字节，写 4 字节
)
```

```python route=triton
waits = hg.compare(
    {"full": lambda: add_loop(x, y, out, programs=triton.cdiv(n, 32)),  # 派满：一个 program 只算一块
     "few": lambda: add_loop(x, y, out, programs=simds)},  # 一个 program 一个 wave
    bytes_moved=12 * n,  # 每个元素读 4 + 4 字节，写 4 字节
)
```

看「相对 full」那一列（$\text{full 的耗时} \,/\, \text{这一行的耗时}$）：few 那一行小于 1，比 full 慢。两行的 kernel 一样，差在 wave 的多少：full 的 wave 多，一个 wave 等的时候，同一条 SIMD 上别的 wave 接着发读；few 的每个 wave 一圈只有 8 字节在路上，等的时间全露在外面。

## 挑战

wave 一样少，让每个 wave 同时在路上的读多起来：一圈先把好几个数都读进来，再一起等。[3-1](https://datawhalechina.github.io/hello-gpu/trial/rdna4-microarch/) 的挑战在示意模型里排指令，这一关在真卡上改源码，用汇编验收。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/read-isa/)的任务卡上。

### 一圈多读几个

HIP 版改 `add_more` 里标了 TODO 的地方：在原来的循环前面加一个一圈算 4 个的循环，下标是 `i`、`i + step`、`i + 2 * step`、`i + 3 * step`。先把这 8 个数都读进寄存器，再加、再写；凑不满 4 个的尾巴，留给后面那个一圈算一个的循环。只把循环展开、读和写交错着写，汇编里多半还是读两条等一次：编译器不知道 `out` 和 `a`、`b` 不重叠，写 `out` 可能改掉后面要读的数，后面的读就不能提到前面的写之前。

Triton 版改 `add_more` 的 `BLOCK`：一个 program 只有一个 wave，`BLOCK` 越大，每个线程一圈读的数越多。

```hip route=hip
__global__ void add_more(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, step = gridDim.x * blockDim.x;  // step：一轮的线程数
    // TODO：这里加一个一圈算 4 个的循环：for (; i + 3 * step < n; i += 4 * step) { 先读 8 个数，再写 4 个 }
    for (; i < n; i += step) out[i] = a[i] + b[i];  // 剩下的一圈算一个
}
```

```python route=triton
def add_more(a, b, out, programs):  # 同 add_loop：一个 program 一个 wave，返回编好的 kernel
    return add_loop_kernel[(programs,)](a, b, out, a.numel(), BLOCK=32, num_warps=1)  # TODO：BLOCK 改大
```

用七个长度校验，组数等于 SIMD 数：有比一轮还短的，有凑不满整圈的，也有要转很多圈的。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
step = simds * card["wave"]  # 一轮的线程数
lengths = [1, 1000, 4 * step - 1, 4 * step + 1, 1 << 20, (1 << 22) + 3, 1 << 24]
checks = hg.check(lambda a, b, out: add_more(a, b, out=out, block=card["wave"], grid_limit=simds),
                  torch.add, lengths, inputs=2, guard=True)
```

```python route=triton
step = simds * 32  # BLOCK = 32 时一轮的元素数
lengths = [1, 1000, 4 * step - 1, 4 * step + 1, 1 << 20, (1 << 22) + 3, 1 << 24]
checks = hg.check(lambda a, b, out: add_more(a, b, out, programs=simds),
                  torch.add, lengths, inputs=2, guard=True)
```

看输出里的 ✓ 和 ✗：七个长度全 ✓，才拿得到 ★1。改完 `add_more`，重新运行它和这个单元。

### 用汇编验收

★2 看汇编：`add_more` 每个 lane 同时在路上的读，要到 `add_loop` 的 4 倍。★3 看计时：wave 和 few 一样少，耗时不到 `add_loop` 的一半。

```python route=hip
base, mine = hg.isa(add_loop, listing=False), hg.isa(add_more, listing=False)
result = hg.compare(
    {"base": lambda: add_loop(x, y, out=out, block=card["wave"], grid_limit=simds),
     "mine": lambda: add_more(x, y, out=out, block=card["wave"], grid_limit=simds)},
    bytes_moved=12 * n,
)
metrics = result.metrics("mine") | {"inflight": mine.inflight, "base_inflight": base.inflight}
```

```python route=triton
base = hg.isa(add_loop(x, y, out, programs=simds), listing=False)
mine = hg.isa(add_more(x, y, out, programs=simds), listing=False)
result = hg.compare(
    {"base": lambda: add_loop(x, y, out, programs=simds), "mine": lambda: add_more(x, y, out, programs=simds)},
    bytes_moved=12 * n,
)
metrics = result.metrics("mine") | {"inflight": mine.inflight, "base_inflight": base.inflight}
```

看输出。两段汇编摘要里的「同时在路上的读」：mine 至少是 base 的 4 倍，才有 ★2。对比表里「相对 base」那一列：mine 那一行不小于 2，才有 ★3。读多了却没快多少，就去掉 `listing=False` 把 mine 整段列出来，看 `s_wait_loadcnt` 等在哪里。

## 交成绩

<!-- lab:submit -->

## 练习

1. 把 vector add 的加法换成乘加：HIP 版写 `a[i] * b[i] + 1.0f`，Triton 版写 `x * y + 1.0`，重新运行 kernel 那个单元和 `hg.isa`。乘和加还是两条 `v_` 指令吗？编译器把它们合成一条时，用的是哪条指令？
2. 不改写法，只给编译器多一点信息。HIP 版：在 `add_loop` 的三个指针参数前面加上 `__restrict__`（告诉编译器它们互不重叠），再用 `hg.isa` 看循环、看同时在路上的读。Triton 版：`BLOCK` 留在 32，给 `tl.range` 加上 `num_stages=3`，让后面几圈的读提前发出去，再看汇编。两条路线都用「用汇编验收」那个单元计时。
3. 一圈读得越多越好吗？HIP 版把一圈算 4 个改成 8 个、16 个，Triton 版把 `BLOCK` 改成 512、2048。每次记下第一段的 VGPR 个数、同时在路上的读和耗时。读得太多、寄存器不够用时会怎样，[3-4](https://datawhalechina.github.io/hello-gpu/trial/occupancy/) 关细讲。

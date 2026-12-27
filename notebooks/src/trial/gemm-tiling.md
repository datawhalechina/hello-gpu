# 3-7 GEMM 一：分块与复用（实验室）

<!-- lab:header -->

## 准备

这一关写 FP32 矩阵乘 $C = A B$，看分块（tiling）为什么能省访存、tile 选多大：先比不分块和分块，再把 tile 换几种大小，最后加双缓冲；挑战是一个任意形状都算对、又够快的矩阵乘。HIP 版自己写 LDS 分块、寄存器分块和双缓冲；Triton 版写 `tl.dot`，改块的大小、`num_warps`、`num_stages`，再到汇编和中间表示里看编译器怎么分。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 CU 数后面算组数要用（RX 9070 XT 是 64 个），wave 大小应该是 32。指令名按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）。

## 动手

三段：一个数读一次、用很多次（分块为什么省访存）；tile 选多大（复用、LDS、寄存器、组数四笔账）；双缓冲（读下一块的时候算这一块）。tile 选择游戏和原理看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/gemm-tiling/)。

### 一个数读一次，用很多次

$C = A B$：$A$ 是 $M \times K$，$B$ 是 $K \times N$，$C$ 的第 $i$ 行第 $j$ 列是 $A$ 的第 $i$ 行和 $B$ 的第 $j$ 列逐个相乘再相加，$K$ 次乘加。这一关的矩阵都是 FP32、按行存。一共 $MNK$ 次乘加，$2MNK$ 次浮点运算（[2-4](https://datawhalechina.github.io/hello-gpu/forge/roofline/) 数过）。

- 不分块：一个线程算 $C$ 的一个数。每做一次乘加，读 $A$、$B$ 各一个数（8 字节），做 2 次浮点运算：算术强度 0.25 FLOP/字节。$A$ 的每个数被算同一行的 $N$ 个线程各读一遍，$B$ 的每个数被 $M$ 个线程各读一遍。
- 分块：一组线程算 $C$ 的一块（tile）$\mathrm{BM} \times \mathrm{BN}$，$K$ 方向一圈走 $\mathrm{BK}$ 个数。整组先把 $A$ 的 $\mathrm{BM} \times \mathrm{BK}$ 一块、$B$ 的 $\mathrm{BK} \times \mathrm{BN}$ 一块读进 LDS，`__syncthreads()` 以后，每个线程从 LDS 里取数做乘加；算完再同步一次，下一圈才能覆盖。读进来的 $A$ 的每个数用 $\mathrm{BN}$ 次，$B$ 的每个数用 $\mathrm{BM}$ 次：一圈读 $4 \cdot \mathrm{BK} \cdot (\mathrm{BM} + \mathrm{BN})$ 字节、做 $2 \cdot \mathrm{BM} \cdot \mathrm{BN} \cdot \mathrm{BK}$ 次浮点运算，算术强度 $\mathrm{BM} \cdot \mathrm{BN} / (2 \cdot (\mathrm{BM} + \mathrm{BN}))$ FLOP/字节，和 $\mathrm{BK}$ 无关。16 × 16 的块是 4，64 × 64 的是 16。

HIP 版两个 kernel 都用 `--preset matmul_f32`：调用写成 `naive(a, b, out=c, block=256)`，`a` 是 $M \times K$，`b` 是 $K \times N$，`c` 是 $M \times N$，kernel 拿到 `(a, b, c, M, N, K)`。源码里的 `BM`、`BN` 是一组算 $C$ 的几行几列，组数按它们排：$\lceil N / \mathrm{BN} \rceil \times \lceil M / \mathrm{BM} \rceil$，`blockIdx.x` 管列，`blockIdx.y` 管行；一组几个线程由 `block=` 定，都排成一维。

- `naive`：一组 256 个线程算 $C$ 的 16 × 16 一块，一个线程算一个数，不用 LDS。
- `tiled`：一组 256 个线程排成 16 × 16，$K$ 一圈走 16。`T` 是每个线程算几行几列：这一段 $T = 1$，一个线程还是算一个数；一组算 $16T \times 16T$ 一块。$A$ 那一块转过来放进 LDS（`as[k][i]` 是第 $i$ 行第 $k$ 列），一个线程要的 $T$ 个数在 LDS 里挨着。`tiled` 不查越界：动手的 $M$、$N$ 是 $16T$ 的整数倍，$K$ 是 16 的整数倍；挑战的 kernel 才要查。

Triton 版：`matmul_kernel` 一个 program 算 $C$ 的一块 $\mathrm{BM} \times \mathrm{BN}$，$K$ 一圈走 $\mathrm{BK}$，`tl.dot` 做这一圈的乘加；读的时候用 mask 把出界的换成 0，任意形状都对。`input_precision="ieee"` 写明按 FP32 乘加。Triton 还能把 FP32 截短，或者拆成几个低精度的数，交给矩阵指令算（[`tl.dot` 文档](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)的 `tf32`、`bf16x3`），那是 [3-8](https://datawhalechina.github.io/hello-gpu/trial/gemm-matrix-cores/) 的事；RDNA4 的矩阵指令（WMMA）不直接收 FP32 的输入（ISA 7.12 节）。这一段比 16 × 16 和 64 × 64 两种块。

```hip route=hip naive --preset matmul_f32 --entry naive
constexpr int BM = 16; constexpr int BN = 16;  // 一组 256 个线程，算 C 的 16 × 16 一块
__global__ void naive(const float* a, const float* b, float* c, int M, int N, int K) {  // 一个线程算 C 的一个数
    int row = blockIdx.y * BM + threadIdx.x / BN, col = blockIdx.x * BN + threadIdx.x % BN;
    if (row >= M || col >= N) return;  // 最后一块不满：出界的线程不算
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];  // 每做一次乘加，读 A、B 各一个数
    c[row * N + col] = acc;
}
```

```hip route=hip tiled --preset matmul_f32 --entry tiled
constexpr int T = 1; constexpr int BM = 16 * T; constexpr int BN = 16 * T;  // 每个线程算 T × T 个数，一组算 BM × BN
__global__ void tiled(const float* a, const float* b, float* c, int M, int N, int K) {  // 不查越界
    __shared__ float as[16][BM], bs[16][BN];  // K 一圈走 16：as[k][i] 是 A 这一块第 i 行、第 k 列（转过来放）
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16; float acc[T][T] = {};  // 256 个线程排成 16 × 16
    a += blockIdx.y * BM * K; b += blockIdx.x * BN; c += blockIdx.y * BM * N + blockIdx.x * BN;  // 这一块的起点
    for (int k0 = 0; k0 < K; k0 += 16, a += 16, b += 16 * N) {
        for (int i = 0; i < T; ++i) { as[tx][ty * T + i] = a[(ty * T + i) * K + tx]; bs[ty][tx + 16 * i] = b[ty * N + tx + 16 * i]; }
        __syncthreads();  // 整组都放好了，才能读
        for (int k = 0; k < 16; ++k) for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j)
            acc[i][j] += as[k][ty * T + i] * bs[k][tx * T + j];  // 从 LDS 读 T 个 A、T 个 B，做 T × T 次乘加
        __syncthreads();  // 整组都算完了，下一圈才能覆盖
    }
    for (int i = 0; i < T * T; ++i) c[(ty * T + i / T) * N + tx * T + i % T] = acc[i / T][i % T];
}
```

```python route=triton
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 C 的 BM 行、BN 列
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):  # K 一圈走 BK
        ks = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :], mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")  # 这一圈的 BM × BN × BK 次乘加
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], acc, mask=(rows[:, None] < M) & (cols[None, :] < N))
```

```python route=triton
def matmul(a, b, c, BM, BN, BK, num_warps=4, num_stages=1):  # c = a @ b；返回编好的 kernel
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))  # 一个 program 一块
    return matmul_kernel[grid](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
```

数据是 -4 到 4 的整数，存成 FP32。乘积不超过 16，2048 个加起来不超过 32768，远小于 $2^{24}$，每一步都没有舍入：几种写法、按什么顺序加，结果都逐位相同。记录本还是 [2-8](https://datawhalechina.github.io/hello-gpu/forge/reduction-practice/) 的 `hg.rounds`：每一轮先算两遍，都和参考答案逐位相同才计时。

```python
n = 2048  # 动手的矩阵都是 n × n：n 是 128 的整数倍，动手的 kernel 不查越界
a = torch.randint(-4, 5, (n, n), device="cuda", dtype=torch.float32)
b = torch.randint(-4, 5, (n, n), device="cuda", dtype=torch.float32)
expect = a @ b  # 参考答案
```

```python route=hip
def fresh():  # 每种写法一份新的输出，先填 NaN：漏写的格子不会碰巧留着别的写法算对的数
    return torch.full((n, n), float("nan"), device="cuda")

rounds = hg.rounds(expect)
rounds.add({"naive": naive.prepare(a, b, out=fresh(), block=256),
            "tiled T=1": tiled.prepare(a, b, out=fresh(), block=256)})
```

```python route=triton
def ready(**config):  # 返回无参函数：启动一次，返回结果。每种配置一份新的输出，先填 NaN
    out = torch.full((n, n), float("nan"), device="cuda")
    def run():
        matmul(a, b, out, **config)
        return out
    return run

rounds = hg.rounds(expect)
rounds.add({"16 × 16": ready(BM=16, BN=16, BK=16, num_warps=1), "64 × 64": ready(BM=64, BN=64, BK=16, num_warps=4)})
```

看「比第一轮快」那一列：分块快了几倍？HIP 版两种写法的算术强度差 16 倍（0.25 和 4），Triton 版差 4 倍（4 和 16），量出来的倍数比这个小。$A$、$B$ 各 16 MiB，加起来放得进 RX 9070 XT 的 64 MB Infinity Cache：不分块时重复读的数，不一定每次都到显存去拿。

- HIP 版：`naive` 每做一次乘加，发两条读显存的指令，再等它们回来。`tiled` 每一圈每个线程只从显存读 2 个数，可是每次乘加还要从 LDS 读两个数（$T = 1$）。下一段让一个线程算好几个数，从 LDS 读出来的数也能用好几次。
- Triton 版：两种块都经过 LDS，64 × 64 的一个线程算 32 个数，16 × 16 的算 8 个：块的大小和一组几个 wave 一起，定了每个线程算几个数。下一段多换几种。

### tile 选多大

块越大，读进来的数用得越多；可块大了也有代价。一种分块有四笔账，`hg.tiles` 替你算：

- 复用：算术强度 $\mathrm{BM} \cdot \mathrm{BN} / (2 \cdot (\mathrm{BM} + \mathrm{BN}))$，块越大越高。算完整个矩阵乘，$A$ 一共读 $\lceil N / \mathrm{BN} \rceil$ 遍，$B$ 读 $\lceil M / \mathrm{BM} \rceil$ 遍，最少是各读一遍。
- LDS：$A$、$B$ 各一块，$4 \cdot \mathrm{BK} \cdot (\mathrm{BM} + \mathrm{BN})$ 字节。一组最多 64 KB，一个 WGP 一共 128 KB（ISA 1.2.2.1、2.3 节）：一组要得越多，一个 WGP 住的组越少（[3-4](https://datawhalechina.github.io/hello-gpu/trial/occupancy/)）。
- 寄存器：一个线程算 $T \times T$ 个数，光是累加的 `acc` 就占 $T^2$ 个 VGPR，再加上每个 $k$ 从 LDS 读来的 $2T$ 个。VGPR 多了，一条 SIMD 住的 wave 就少；放不下就存进 scratch（3-4）。
- 组数：$C$ 一共 $\lceil M / \mathrm{BM} \rceil \times \lceil N / \mathrm{BN} \rceil$ 块，一组一块。块太大，组数就少：有的 CU 分不到活，或者每个 CU 只有一两组，大家都在 barrier 上等的时候，没有别的组能顶上。

一个线程算好几个数，叫寄存器分块（register tiling）：HIP 版 `tiled` 的 $T$，每个 $k$ 从 LDS 读 $T$ 个 $A$、$T$ 个 $B$，做 $T^2$ 次乘加，读出来的每个数用 $T$ 次。$T$ 从 1 换到 8，一组算的块从 16 × 16 变成 128 × 128，一组还是 256 个线程。Triton 版的寄存器分块由编译器做：一个 program 的 $\mathrm{BM} \times \mathrm{BN}$ 个数分给 `num_warps` × 32 个线程，块的大小和 `num_warps` 定了每个线程算几个。

先算账，再量：

```python route=hip
plans = {f"T={t}": dict(BM=16 * t, BN=16 * t, BK=16, threads=256) for t in (1, 2, 4, 8)}  # 一组 256 个线程，每个算 T × T 个
board = hg.tiles(plans, M=n, N=n, K=n)
```

```python route=triton
plans = {"32×32 · 1 个 wave": dict(BM=32, BN=32, BK=8, num_warps=1),
         "64×64 · 4 个 wave": dict(BM=64, BN=64, BK=8, num_warps=4),
         "128×128 · 8 个 wave": dict(BM=128, BN=128, BK=8, num_warps=8),
         "128×128 · 4 个 wave": dict(BM=128, BN=128, BK=8, num_warps=4)}  # 同上一种块，每个线程多算一倍
board = hg.tiles(plans, M=n, N=n, K=n)
```

看表。HIP 版 $T$ 每翻一倍，算术强度和「读一次用几次」跟着翻倍，一共读的减半，LDS 翻倍，组数变成四分之一；$T = 8$ 时一共 256 组，64 个 CU 每个只分到 4 组。Triton 版后两种块一样大，一共读的、LDS 都一样，差在每个线程算几个数。

再看寄存器和占用率：`hg.occupancy` 读编出来的汇编（同 3-4）。

```python route=hip
occ = hg.occupancy(tiled, T=[1, 2, 4, 8])  # 同一个 tiled 换 T，只编汇编
```

```python route=triton
built = {name: matmul(a, b, torch.empty_like(expect), **config) for name, config in plans.items()}  # 每种先启动一次
occ = hg.occupancy(built)
```

- HIP 版：$T$ 越大，VGPR 越多；$T = 8$ 时一条 SIMD 住的 wave 开始变少。
- Triton 版：128 × 128 只派 4 个 wave 时，每个线程算 128 个数，寄存器放不下：scratch 那一列不是 0。

一个线程每个 $k$ 读几次 LDS、做几次乘加，在汇编里数得出来。HIP 版看 $T = 4$ 的 `acc[i][j] +=` 那一行；Triton 版看 `a = tl.load` 和 `tl.dot` 两行：

```python route=hip
kernels = {f"T={t}": hg.variant(tiled, T=t) for t in (1, 2, 4, 8)}  # 同一个 tiled，换 T 再编一份能调用的
compute = hg.isa(kernels["T=4"], listing=False).line("acc[i][j] +=")
```

```python route=triton
isa = hg.isa(built["64×64 · 4 个 wave"], listing=False)
loads, compute = isa.line("a = tl.load"), isa.line("tl.dot")
```

读 LDS 的是 `ds_load_b128`：一条给每个 lane 读 16 字节，正好 4 个 float。乘加是 `v_dual_fmac_f32`：一条指令装两个互不相关的乘加（VOPD，ISA 7.8 节），只有 wave32 能用。

- HIP 版：数一数一条 `ds_load_b128` 对着几条 `v_dual_fmac_f32`。$T = 4$ 时一个 $k$ 读 2 条（$A$、$B$ 各 4 个数），做 16 次乘加，也就是 8 条 `v_dual_fmac_f32`；编译器可能把 16 个 $k$ 展开，条数是展开以后的。
- Triton 版：`ds_load_b128` 记在 `tl.load` 那一行。`buffer_load_b128`（也可能是 `global_load_b128`）读显存，`ds_store_b128` 放进 LDS，`ds_load_b128` 再按 `tl.dot` 要的排法读出来；`tl.dot` 那一行只剩乘加。64 × 64、4 个 wave 时一个线程算 32 个数，$K$ 一圈走 8，做 256 次乘加，大都两两装进一条 `v_dual_fmac_f32`。

量一遍：

```python route=hip
rounds = hg.rounds(expect)
rounds.add({name: kernel.prepare(a, b, out=fresh(), block=256) for name, kernel in kernels.items()})
```

```python route=triton
rounds = hg.rounds(expect)
rounds.add({name: ready(**config) for name, config in plans.items()})
```

把账、寄存器和实测并成一张表，再画「算力—算术强度」图：

```python
board = hg.tiles(plans, M=n, N=n, K=n, measured=rounds, occupancy=occ)
```

看最后两列和图：算力跟着算术强度往上走，走到哪一种就不涨了，或者掉下来了？对着表里同一行的 VGPR、住几个 wave、组数想一想是哪一笔账。图上的横虚线是 2-4 测的这张卡 FP32 乘加的峰值（`hg.peak()`），没测过就没有这条线。

同一套块放到 1024 × 1024 上再算一遍账，挑战的小矩阵就是这么大：

```python
small = hg.tiles(plans, M=1024, N=1024, K=1024)
```

HIP 版 $T = 8$ 只有 64 组，一个 CU 一组；Triton 版 128 × 128 的也是。块大，每一块复用得多，组却少了，tile 选多大要看矩阵多大。

### 双缓冲

`tiled` 的一圈是：读显存、等读回来、放进 LDS、同步、算、再同步。等读回来的时候，这个 wave 没有乘加可做，只能靠同一条 SIMD 上的别的 wave 顶上（[1-12](https://datawhalechina.github.io/hello-gpu/novice/latency-hiding/) 的延迟隐藏）。

双缓冲（double buffering）：LDS 里放两份。第 $t$ 圈先把读回来的第 $t$ 块放进第 $t \bmod 2$ 份，同步一次，就发出第 $t + 1$ 块的读，不等它回来，接着算第 $t$ 块；到第 $t + 1$ 圈开头才用到读回来的数。读在路上的时候，这个 wave 在做乘加。每圈也只同步一次：放进去的那份和别人还在算的那份不是同一份。代价是 LDS 多一份，在路上的下一块还要在寄存器里放 $2T$ 个数。

- HIP 版：`double_buf` 就是这么写的。`ra`、`rb` 放在路上的下一块；第 -1 圈只读不算，最后一圈只算不读。和 `tiled` 一样不查越界。
- Triton 版：改 `num_stages`。按参考机器上的 Triton 3.8.0 编出来的看：`num_stages=1` 不流水，一圈读完才算；`num_stages=2` 先发出下一圈的读，再从 LDS 读这一圈的、做乘加，最后把读回来的放进 LDS，LDS 里还是一份；`num_stages=3` 时 LDS 放两份，读提前两圈发出。

```hip route=hip double_buf --preset matmul_f32 --entry double_buf
constexpr int T = 4; constexpr int BM = 16 * T; constexpr int BN = 16 * T;  // 同 tiled
__global__ void double_buf(const float* a, const float* b, float* c, int M, int N, int K) {
    __shared__ float as[2][16][BM], bs[2][16][BN];  // LDS 放两份：第 t 块放进第 t % 2 份
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16; float acc[T][T] = {}, ra[T], rb[T];  // ra、rb：在路上的下一块
    a += blockIdx.y * BM * K + tx; b += blockIdx.x * BN + ty * N + tx; c += blockIdx.y * BM * N + blockIdx.x * BN;
    for (int t = -1; t < K / 16; ++t) {  // 第 t 圈：第 t 块放进 LDS，发出第 t + 1 块的读，再算第 t 块
        for (int i = 0; i < T && t >= 0; ++i) { as[t % 2][tx][ty * T + i] = ra[i]; bs[t % 2][ty][tx + 16 * i] = rb[i]; }
        __syncthreads();  // 一圈只同步一次：LDS 有两份，别人还在算另一份也不要紧
        for (int i = 0; i < T && t + 1 < K / 16; ++i) { ra[i] = a[(ty * T + i) * K + 16 * (t + 1)]; rb[i] = b[16 * (t + 1) * N + 16 * i]; }
        for (int k = 0; k < 16 && t >= 0; ++k) for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j)  // 读在路上，先算
            acc[i][j] += as[t % 2][k][ty * T + i] * bs[t % 2][k][tx * T + j];
    }
    for (int i = 0; i < T * T; ++i) c[(ty * T + i / T) * N + tx * T + i % T] = acc[i / T][i % T];
}
```

```python route=hip
pair = {"tiled T=4": kernels["T=4"], "double_buf T=4": double_buf,
        "tiled T=8": kernels["T=8"], "double_buf T=8": hg.variant(double_buf, T=8)}
occ = hg.occupancy(pair)
rounds = hg.rounds(expect)
rounds.add({name: kernel.prepare(a, b, out=fresh(), block=256) for name, kernel in pair.items()})
```

```python route=triton
stages = {f"num_stages={s}": dict(BM=64, BN=64, BK=16, num_warps=4, num_stages=s) for s in (1, 2, 3)}
built = {name: matmul(a, b, torch.empty_like(expect), **config) for name, config in stages.items()}
occ = hg.occupancy(built)
rounds = hg.rounds(expect)
rounds.add({name: ready(**config) for name, config in stages.items()})
```

先看 LDS 那一列：HIP 版双缓冲的是 `tiled` 的两倍。Triton 版 `num_stages` 是 1 和 2 时一样，3 时翻倍。再看「比第一轮快」：双缓冲快了吗？VGPR、住几个 wave 变了没有？

读在哪儿发出、在哪儿等，汇编里看得到。

```python route=hip
single = hg.isa(kernels["T=4"], listing=False)
loaded = single.line("as[tx][ty * T + i] = a")  # tiled：读显存、等它回来、放进 LDS，都在这一行
double = hg.isa(double_buf, listing=False)
issued, waited = double.line("ra[i] = a"), double.line("= ra[i]")  # double_buf：这一行发出读，下一圈开头那一行才等
```

```python route=triton
pipelined = hg.isa(built["num_stages=3"], listing=False)
load = pipelined.stages("a = tl.load")  # 这一行在 TTIR、TTGIR、LLIR、AMDGCN 里各变成了什么
```

- HIP 版：`tiled` 读进 LDS 的那一行，先是几条 `global_load_b32`（读显存），接着 `s_wait_loadcnt`（等读回来，ISA 5.7 节），再 `ds_store`（放进 LDS）：读发出去就等。`double_buf` 的 `ra[i] = a…` 那一行发出 `global_load_b32`，没有等；等它的 `s_wait_loadcnt` 记在 `… = ra[i]` 那一行，也就是下一圈开头。中间隔着这一圈的全部乘加。
- Triton 版：TTGIR 里 `ttg.local_alloc` 的形状是 `2x64x16xf32`：$A$ 那一块在 LDS 里放两份。`amdg.buffer_load`（也可能是 `tt.load`）是读显存，`ttg.local_store` 放进 LDS，`ttg.memdesc_index` 挑这一圈用哪一份。把 `"num_stages=3"` 换成 `"num_stages=2"` 再看一遍：形状变成 `1x64x16xf32`。

## 挑战

一个任意形状都算对、又够快的 FP32 矩阵乘：`mine` 算 $C = A B$，同 `torch.mm`。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/gemm-tiling/)的任务卡上，比的是同一张卡上 `torch.mm`（FP32）的速度：一个大矩阵，一个小矩阵。

### 直接算

两组矩阵。大的 4096 × 4096 乘 4096 × 4096，一次 $2 \cdot 4096^3$，约 1374 亿次浮点运算；小的 1024 × 1024 乘 1024 × 1024，组数少：64 × 64 的块只有 256 组，128 × 128 的只有 64 组。数据是标准正态分布。

```python
big_a, big_b = torch.randn(4096, 4096, device="cuda"), torch.randn(4096, 4096, device="cuda")
small_a, small_b = torch.randn(1024, 1024, device="cuda"), torch.randn(1024, 1024, device="cuda")
big_c, small_c = torch.empty(4096, 4096, device="cuda"), torch.empty(1024, 1024, device="cuda")
```

`torch` 那一行是 `torch.mm`：PyTorch 调用 AMD 的矩阵库来算。HIP 版的 `naive` 就是动手第一段那个，它查越界；Triton 版的 `naive` 用 `matmul_kernel` 最小的块：16 × 16，一个 wave。

```python route=triton
def naive(a, b, c):  # 最小的块：16 × 16，一个 wave
    return matmul(a, b, c, BM=16, BN=16, BK=16, num_warps=1)
```

```python route=hip
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "naive": naive.prepare(big_a, big_b, out=big_c, block=256)}, flops=2 * 4096**3)
small = hg.compare({"torch": lambda: torch.mm(small_a, small_b, out=small_c),
                    "naive": naive.prepare(small_a, small_b, out=small_c, block=256)}, flops=2 * 1024**3)
```

```python route=triton
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "naive": lambda: naive(big_a, big_b, big_c)}, flops=2 * 4096**3)
small = hg.compare({"torch": lambda: torch.mm(small_a, small_b, out=small_c),
                    "naive": lambda: naive(small_a, small_b, small_c)}, flops=2 * 1024**3)
```

看两张表的「相对 torch」那一列（$\text{torch 的耗时} \,/\, \text{这一行的耗时}$）：naive 有 torch 的几分之一？「算力 TFLOPS」是 $2MNK \,/\, \text{耗时}$；2-4 测过峰值（`hg.peak()`）的，还有「占峰值算力」那一列。

### 改 mine

HIP 版改 `mine` 里标了 TODO 的地方。动手三段的写法都能用：LDS 分块、每个线程算 $T \times T$ 个数、双缓冲。它们都不查越界，挑战要查：

- 读 $A$、$B$ 时出界的放 0：$K$ 不是 16 的倍数时，最后一圈 $K$ 方向有出界的；$M$、$N$ 不是块的整数倍时，最后一行、最后一列的块有出界的。
- 写 $C$ 时出界的不写。
- 有 `__syncthreads()` 的 kernel，出界的线程不能先 `return`：它们也要帮着搬数，也要走到同步点。
- `BM`、`BN` 跟着你的块改；一组几个线程改了，就把下面的 `mine_block` 改成一样的数。

Triton 版改 `mine` 里的配置：块的大小（$\mathrm{BM}$、$\mathrm{BN}$、$\mathrm{BK}$，都要是 2 的幂）、`num_warps`、`num_stages`。大矩阵和小矩阵可以用不同的配置：在 `mine` 里按 $M$、$N$ 选。

```hip route=hip mine --preset matmul_f32 --entry mine
constexpr int BM = 16; constexpr int BN = 16;  // TODO：一组算 C 的几行几列，跟着你的块改
__global__ void mine(const float* a, const float* b, float* c, int M, int N, int K) {
    // TODO：照动手三段改：LDS 分块、每个线程算 T × T 个数、双缓冲。动手的 kernel 不查越界，这里要查：
    // 读 A、B 出界的放 0，写 C 出界的不写；有 __syncthreads() 时，出界的线程不能先 return
    int row = blockIdx.y * BM + threadIdx.x / BN, col = blockIdx.x * BN + threadIdx.x % BN;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += a[row * K + k] * b[k * N + col];
    c[row * N + col] = acc;
}
```

```python route=triton
def mine(a, b, c):  # TODO：挑块的大小（BM、BN、BK）、num_warps、num_stages；大矩阵、小矩阵可以按 M、N 用不同的配置
    return matmul(a, b, c, BM=16, BN=16, BK=16, num_warps=1)
```

用七种形状校验：一行乘一列的（点积）、$K$ 只有 1 的、正好一块的、$M$、$N$、$K$ 都不是块的整数倍的、$K$ 很长的都有。参考答案按 FP64 算再转回 FP32。$K$ 有几千时，FP32 换个顺序加，舍入就不一样，所以误差放到 `atol = 1e-3`、`rtol = 1e-4`。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
mine_block = 256  # mine 一组几个线程：kernel 的线程数改了，这里跟着改
shapes = [[(1, 1), (1, 1)], [(1, 1000), (1000, 1)], [(1000, 1), (1, 1000)], [(64, 64), (64, 64)], [(33, 65), (65, 17)],
          [(129, 4097), (4097, 31)], [(1031, 515), (515, 2049)]]  # 每一种：A 的形状、B 的形状
checks = hg.check(lambda a, b, out: mine(a, b, out=out, block=mine_block), lambda a, b: (a.double() @ b.double()).float(),
                  shapes, atol=1e-3, rtol=1e-4, guard=True)
```

```python route=triton
shapes = [[(1, 1), (1, 1)], [(1, 1000), (1000, 1)], [(1000, 1), (1, 1000)], [(64, 64), (64, 64)], [(33, 65), (65, 17)],
          [(129, 4097), (4097, 31)], [(1031, 515), (515, 2049)]]  # 每一种：A 的形状、B 的形状
checks = hg.check(lambda a, b, out: mine(a, b, out), lambda a, b: (a.double() @ b.double()).float(), shapes,
                  atol=1e-3, rtol=1e-4, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

### 拿证据

★2 看大矩阵：mine 至少有 `torch.mm` 一半的速度。★3 看小矩阵：也至少有 `torch.mm` 一半的速度。

```python route=hip
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "mine": mine.prepare(big_a, big_b, out=big_c, block=mine_block)}, flops=2 * 4096**3)
small = hg.compare({"torch": lambda: torch.mm(small_a, small_b, out=small_c),
                    "mine": mine.prepare(small_a, small_b, out=small_c, block=mine_block)}, flops=2 * 1024**3)
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

```python route=triton
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "mine": lambda: mine(big_a, big_b, big_c)}, flops=2 * 4096**3)
small = hg.compare({"torch": lambda: torch.mm(small_a, small_b, out=small_c),
                    "mine": lambda: mine(small_a, small_b, small_c)}, flops=2 * 1024**3)
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

看两张表里 mine 那一行的「相对 torch」：大矩阵的不小于 0.5，才有 ★2；小矩阵的也不小于 0.5，才有 ★3。不够时，用 `hg.tiles` 算一遍你那种块的账（大、小矩阵各一遍），用 `hg.occupancy(mine)` 看 VGPR、LDS 和一条 SIMD 住几个 wave，用 `hg.isa(mine)` 看读显存的那一行在哪儿等。HIP 版的 `hg.occupancy` 要写 `block=mine_block`；Triton 版把 `mine(small_a, small_b, small_c)` 的返回值传给它们。

## 交成绩

<!-- lab:submit -->

## 练习

1. 长方形的块：HIP 版把 `tiled` 改成每个线程算 $T_M \times T_N$ 个数（例如 8 × 4），一组算 $16T_M \times 16T_N$ 一块；Triton 版试 128 × 64、64 × 128。先用 `hg.tiles` 算账：$\mathrm{BM}$ 和 $\mathrm{BN}$ 不一样时，$A$、$B$ 读一次用的次数也不一样。再用动手第二段的 `hg.rounds` 量。哪种长方形最好？换成 $M$、$N$ 不一样大的矩阵还是它吗？
2. 搬进 LDS 的那一步：HIP 版 `tiled` 把 $A$ 转过来放进 LDS 时（`as[tx][…]`），同一步 lane 0 到 15 写的字隔 $\mathrm{BM}$ 个；$\mathrm{BM}$ 是 64 的倍数（$T = 4$、8）时，它们落在同一个 bank 上（[3-5](https://datawhalechina.github.io/hello-gpu/trial/memory-advanced/) 的 bank 冲突）。每行多留几个字：`as[16][BM + 4]` 还按 16 字节对齐，读的时候还能用 `ds_load_b128`；留 1 个、2 个，bank 错得更开，对齐就没了。各编一份，用 3-5 的 `hg.widths` 看读 LDS 的指令一条读几个字节，再用 `hg.rounds` 量。读显存那一步也能改成一次读 4 个数（`float4`）。Triton 版用 `stages("a = tl.load")` 看 TTGIR 里 LDS 的排布（`#shared` 那一行的 `swizzled_shared`）。
3. 块的顺序：同时在算的那些组读的 $A$、$B$ 的块重合得越多，缓存里的数越用得上。[Triton 的矩阵乘教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)讲了一种排法（`GROUP_SIZE_M`）：把组号重新排，让相邻的组算 $C$ 上挨在一小片里的块。Triton 版改 `matmul_kernel` 里算 `rows`、`cols` 的两行；HIP 版在 `mine` 开头把 (blockIdx.x, blockIdx.y) 换算成新的块号。在大矩阵上量：快了吗？

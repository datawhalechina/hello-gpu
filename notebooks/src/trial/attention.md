# 3-9 Attention：在线 Softmax 与分块（实验室）

<!-- lab:header -->

## 准备

这一关把 attention 的三步（算分数、softmax、乘 $V$）放进一个 kernel：先在 CPU 上一块一块地推在线 softmax 的三样状态，再看照公式算时中间矩阵有多大、库实现省掉了什么，最后写一个分块的 attention，分数和权重都留在寄存器里；挑战是一个任意长度都算对、比照公式算快的 attention。HIP 版用 3-8 的 WMMA 自己排数；Triton 版写两个 `tl.dot`，到汇编里看编译器怎么排。先跑一键检查，再打一张 GPU 卡片。

```python
import math
import torch
import torch.nn.functional as F
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
card = hg.device_card()
```

```python route=triton
import triton
import triton.language as tl
```

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的架构要是 gfx12 开头（RX 9070 XT 是 gfx1201），wave 大小是 32：HIP 版的分块 kernel 用 3-8 的 WMMA，按 wave32 写。指令名和节号按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）。

## 动手

三段：在线 softmax 一块一块地推；照公式算时中间矩阵要搬多少，融合成一个 kernel 省掉了什么；分块：一组 query 一起读 $K$、$V$，用矩阵指令算。状态推进器和原理看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/attention/)。

### 在线 softmax：一块一块地推

一个 query $q$ 对 $L$ 个 key 的 attention：分数 $s_j = q \cdot k_j / \sqrt{d}$，权重是 $s$ 的 softmax，输出 $o = \sum_j \operatorname{softmax}(s)_j \, v_j$，$d$ 是每个 head 的维数。[2-9](https://datawhalechina.github.io/hello-gpu/forge/softmax/) 的在线 softmax 边读边记两个数：见过的最大分数 $m$，以 $m$ 为基准的指数和 $l = \sum e^{s_j - m}$。attention 再记第三样：$\mathrm{acc} = \sum e^{s_j - m} v_j$，$d$ 个数。

$K$、$V$ 一块一块地读。新读进一块，$m$ 变成 $m' = \max(m, \text{这一块的最大分数})$；旧的 $l$、`acc` 都乘上 $\alpha = e^{m - m'}$，换到新的基准上，再加上这一块的。读完，$o = \mathrm{acc} / l$。这就是 FlashAttention（[Dao 等，2022](https://arxiv.org/abs/2205.14135)）3.1 节的 $m$、$\ell$，加上输出。

下面的 `step` 读进一块。`hg.online` 按块调用它，打印每一块读完的状态，再按定义核对：$m$ 是不是读过的最大分数，$l$、`acc` 按你的 $m$ 当基准对不对。

```python
def step(m, l, acc, s, v):  # 读进一块 key：s 是这一块的分数（已经乘过 1/√d），v 是这一块的 V
    m_new = torch.maximum(m, s.max())  # 见过的最大分数
    alpha = torch.exp(m - m_new)  # 旧的 l、acc 换到新的基准上要乘的数；第一块 m = -∞，α = 0
    p = torch.exp(s - m_new)  # 这一块每个 key 的权重，以 m_new 为基准
    return m_new, l * alpha + p.sum(), acc * alpha + p @ v
```

```python
q = torch.randn(8, dtype=torch.float64)  # 一个 query，d = 8；在 CPU 上用 FP64 算，只看算法
k = torch.randn(16, 8, dtype=torch.float64) + torch.arange(16)[:, None] / 4 * q  # 16 个 key：越往后分数越大
v = torch.randn(16, 8, dtype=torch.float64)
walk = hg.online(step, q, k, v, block=4)  # 一块 4 个 key，每读一块调用一次 step
```

看表：key 越往后分数越大，每读一块 $m$ 都变大，$\alpha$ 小于 1，旧的 $l$、`acc` 跟着缩小。表下面写着 $o = \mathrm{acc} / l$ 和照定义算的差多少，FP64 下是 1e-16 这个量级。改一改再运行：`block=1` 是 2-9 的写法，一个一个地读；`block=16` 一次读完，就是普通的 softmax；$o$ 都一样。把 `step` 里的 `acc * alpha` 改成 `acc`，`hg.online` 会指出第 2 块读完 `acc` 就不对了。

一个 query 要记的只有这三样：$m$、$l$ 两个数，`acc` 是 $d$ 个数。不管有多少个 key，读完一块就可以丢掉，不用存下 $L$ 个分数。

### 中间矩阵：照公式算要搬多少

一个 head 有 $N$ 个 query、$L$ 个 key，$S = Q K^{\top} / \sqrt{d}$ 是 $N \times L$，$P = \operatorname{softmax}(S)$ 也是 $N \times L$。照公式一步一步算，$S$、$P$ 都要写进显存再读回来。这一段的数据：batch 1、16 个 head，$N = L = 4096$，$d = 64$，FP16。$Q$、$K$、$V$、$O$ 各是 $16 \times 4096 \times 64 \times 2$ 字节，约 8.4 MB；$S$ 是 $16 \times 4096 \times 4096 \times 2$ 字节，约 537 MB，$P$ 一样大。

库实现是 [`F.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)（下文简称 SDPA）。它有几个后端，PyTorch 按输入挑：FLASH_ATTENTION 和 EFFICIENT_ATTENTION 把三步放进一个 kernel，FLASH_ATTENTION 在 ROCm 上默认用 AMD 的 [AOTriton](https://github.com/ROCm/aotriton)（预先用 Triton 编好的 attention kernel，见 `torch.backends.cuda.preferred_rocm_fa_library` 的说明）；MATH 照公式一步一步算。FLASH_ATTENTION、EFFICIENT_ATTENTION 在 GPU 上只收四维的输入 $(\text{batch}, \text{head}, N, d)$，三维的只能走 MATH（PyTorch 源码 `sdp_utils_cpp.h` 的 `check_tensor_shapes`），所以数据多写了一维 batch。`hg.sdpa` 用 [`sdpa_kernel`](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html) 把每个后端指定一遍：能不能用、和 FP32 照公式算的差多少、不指定时默认挑哪个。两条路线这一步一样。

```python
q, k, v = (torch.randn(1, 16, 4096, 64, device="cuda", dtype=torch.float16) for _ in range(3))  # batch 1、16 个 head，N = L = 4096，d = 64

def naive(q, k, v):  # 照公式一步一步算：S、P 都是 16 × 4096 × 4096，写进显存再读回来
    return torch.softmax(q @ k.mT / math.sqrt(q.shape[-1]), dim=-1) @ v

libs = hg.sdpa(q, k, v)  # 返回 {名字: 无参函数}：torch 是不指定后端的，flash、efficient、math 是指定的
```

看输出：默认挑的是哪个后端？用不了的后端，表下面写着 PyTorch 给的原因。原因要是「… attention on Current AMD GPU is still experimental」（FLASH_ATTENTION 那条开头是 Flash Efficient，EFFICIENT_ATTENTION 那条是 Mem Efficient），是这版 PyTorch 带的 AOTriton 把这张卡算作实验性的支持：照它说的设环境变量 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`，重启内核再从头运行，或者就用默认挑的那个比。再用 [2-7](https://datawhalechina.github.io/hello-gpu/forge/fusion/) 的 `hg.traffic` 数一数 naive 和 SDPA 各经过几个算子、读写多少字节：

```python
seen = hg.traffic({"naive": lambda: naive(q, k, v), "sdpa": libs["torch"]})
```

naive 那一行是四个算子：`q @ k.mT` 写 $S$，除以 $\sqrt{d}$ 读 $S$、写一份新的，softmax 读它、写 $P$，`@ v` 读 $P$。「其中中间结果」那一列是 $S$、$P$ 这些 $N \times L$ 的矩阵读写的字节，「最少要搬」只有 $Q$、$K$、$V$ 读一遍、$O$ 写一遍。sdpa 那一行：默认后端是 FLASH_ATTENTION 或 EFFICIENT_ATTENTION 时只有一个算子，一共搬的和最少要搬的差不多；是 MATH 时和 naive 一样，有中间矩阵。

再自己写一个融合的：一个线程（HIP 版）或一个 program（Triton 版）管一个 query，$K$、$V$ 一个一个（一块一块）地读，第一段的三样状态都在寄存器里，$S$、$P$ 一个数也不写进显存。

HIP 版用 `--preset attention_f16`：`q`、`k`、`v`、`out` 都是 FP16，`q` 和 `out` 是 $(\ldots, N, d)$，`k`、`v` 是 $(\ldots, L, d)$，前面的维（这里是 batch 1 和 16 个 head）一样，合起来算作 head 数。kernel 拿到 `(q, k, v, o, N, L, scale)`，`scale` 是 $1 / \sqrt{d}$。源码里写 `constexpr int BM`（一组管几个 query）和 `constexpr int D`（$d$，要和输入的最后一维一样）：第 blockIdx.y 个 head、第 blockIdx.x 组，组数是 $\lceil N / \mathrm{BM} \rceil \times \text{head 数}$，第 $h$ 个 head 从 `q + h * N * D`、`k + h * L * D` 开始。`row` 一组 64 个线程，一个线程管一个 query。

Triton 版：`row_kernel` 一个 program 管一个 query，$K$、$V$ 一圈读 $\mathrm{BN}$ 个 key，分数用乘加再求和算（`tl.sum`），没有 `tl.dot`。

```hip route=hip row --preset attention_f16 --entry row
constexpr int BM = 64; constexpr int D = 64;  // 一组 64 个线程，一个线程管一个 query；d = 64
__global__ void row(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, int N, int L, float scale) {
    int n = blockIdx.x * BM + threadIdx.x;  // 这个线程管第 blockIdx.y 个 head 的第 n 个 query
    if (n >= N) return;
    q += (blockIdx.y * N + n) * D; o += (blockIdx.y * N + n) * D; k += blockIdx.y * L * D; v += blockIdx.y * L * D;
    float acc[D] = {}, m = -INFINITY, l = 0;  // 第一段的三样状态，都在寄存器里
    for (int j = 0; j < L; ++j) {  // 一个 key 一个 key 地读：第 j 行 K、V
        float s = 0; for (int d = 0; d < D; ++d) s += (float)q[d] * (float)k[j * D + d];
        float mx = fmaxf(m, s * scale), alpha = expf(m - mx), p = expf(s * scale - mx);  // 同第一段的 step
        for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * (float)v[j * D + d];
        l = l * alpha + p; m = mx;
    }
    for (int d = 0; d < D; ++d) o[d] = acc[d] / l;  // 读完才除以 l，写一次
}
```

```python route=triton
@triton.jit
def row_kernel(q_ptr, k_ptr, v_ptr, o_ptr, N, L, scale, D: tl.constexpr, BN: tl.constexpr):
    n, head = tl.program_id(0), tl.program_id(1)  # 一个 program 管一个 query
    dims, keys = tl.arange(0, D), tl.arange(0, BN)
    q = tl.load(q_ptr + (head * N + n) * D + dims).to(tl.float32)
    m, l, acc = tl.full((), float("-inf"), tl.float32), tl.zeros((), tl.float32), tl.zeros((D,), tl.float32)
    for j in range(0, L, BN):  # 一圈 BN 个 key
        rows = (head * L + j + keys)[:, None] * D + dims[None, :]
        k = tl.load(k_ptr + rows, mask=(j + keys < L)[:, None], other=0.0).to(tl.float32)
        s = tl.where(j + keys < L, tl.sum(k * q[None, :], 1) * scale, float("-inf"))  # BN 个分数：乘加再求和，没有 tl.dot
        mx = tl.maximum(m, tl.max(s, 0))
        alpha, p = tl.exp(m - mx), tl.exp(s - mx)  # 同第一段的 step
        v = tl.load(v_ptr + rows, mask=(j + keys < L)[:, None], other=0.0).to(tl.float32)
        l, acc, m = l * alpha + tl.sum(p, 0), acc * alpha + tl.sum(p[:, None] * v, 0), mx
    tl.store(o_ptr + (head * N + n) * D + dims, (acc / l).to(o_ptr.dtype.element_ty))
```

```python route=triton
def row(q, k, v, out, BN=64, num_warps=1):  # 一个 program 一个 query：派 N × head 数个；返回编好的 kernel
    N, L, D = q.shape[-2], k.shape[-2], q.shape[-1]
    return row_kernel[(N, q.numel() // (N * D))](q, k, v, out, N, L, D**-0.5, D=D, BN=BN, num_warps=num_warps)

def ready(fn, q, k, v, **config):  # 返回无参函数：启动一次，返回结果
    out = torch.empty_like(q)
    def run():
        fn(q, k, v, out, **config)
        return out
    return run
```

用 [2-8](https://datawhalechina.github.io/hello-gpu/forge/reduction-practice/) 的 `hg.rounds` 记下每种写法：先和参考答案比，对了再计时。参考答案是同一个 naive 换成 FP32 算、再存成 FP16。FP16 的输出最后一位约是千分之一，权重存成 FP16 再乘 $V$ 也有舍入，误差放到 `atol = rtol = 2e-3`。

```python
expect = naive(q.float(), k.float(), v.float()).half()  # 参考答案：照公式用 FP32 算，再存成 FP16
rounds = hg.rounds(expect, rtol=2e-3, atol=2e-3)
rounds.add({"naive": lambda: naive(q, k, v), **libs})  # 照公式算的，和 SDPA 能用的几个后端
```

```python route=hip
rounds.add({"row": row.prepare(q, k, v, block=64)})  # 一组 64 个线程
```

```python route=triton
rounds.add({"row": ready(row, q, k, v)})
```

看表里 row 那一行：$S$、$P$ 一个数也没写进显存，却未必比 naive 快。每个 query 自己把整个 $K$、$V$ 读一遍，一个 head 的 4096 个 query 各读一遍；分数和输出都用一个一个的乘加算，用不上 3-8 的矩阵指令。naive 的两次矩阵乘交给矩阵库（3-8 比过的 rocBLAS、hipBLASLt）。

### 分块：一组 query 一起读 K、V

一组管一块 query（$\mathrm{BM}$ 个），$K$、$V$ 一圈读一块 key（$\mathrm{BN}$ 个）：$S$ 的一块 $\mathrm{BM} \times \mathrm{BN}$ 用矩阵指令算，读进来的每个 key 给 $\mathrm{BM}$ 个 query 用。$m$、$l$ 每个 query 各一份，`acc` 是 $\mathrm{BM} \times d$；$S$、$P$ 那一块算完就丢，不出寄存器。外层循环管 query、内层循环读 $K$、$V$，每一组只在最后写一次 $O$：这是 FlashAttention-2（[Dao，2023](https://arxiv.org/abs/2307.08691)）3.2 节的分工。

HIP 版 `tile16`：一组一个 wave，管 16 个 query，一圈读 16 个 key。$d = 64$ 分成 4 份，每份 16 维。

- 分数这一步算 $S^{\top} = K Q^{\top}$，不算 $S = Q K^{\top}$：$A$ 是 $K$ 的 16 行（16 个 key × 16 维），$B$ 是 $Q^{\top}$（16 维 × 16 个 query），4 份各一条 WMMA 累加。照 3-8 的排法，$D = S^{\top}$ 的第 $i$ 列在 lane $i$ 和 lane $i + 16$：lane $i$ 拿着第 $i$ 个 query 对前 8 个 key 的分数，lane $i + 16$ 拿着后 8 个。
- 于是一个 query 的 $m$、$l$ 只在两个 lane 上：每个 lane 在自己的 8 个分数里取最大值，再用一次 `__shfl_xor(x, 16)`（[3-6](https://datawhalechina.github.io/hello-gpu/trial/wave-cooperation/)）和对面合起来；指数和也一样。
- 权重 $P$ 不用换 lane：乘 $V$ 这一步算 $O^{\top} = V^{\top} P^{\top}$，$B$ 是 $P^{\top}$（16 个 key × 16 个 query），它的第 $i$ 列也在 lane $i$ 和 $i + 16$，排法和刚算出的 $S^{\top}$ 一样。每个 lane 把自己的 8 个权重换成 FP16，就是 $B$。
- $A$ 是 $V^{\top}$ 的 16 行（16 维 × 16 个 key）：lane $i$ 要第 $16c + i$ 维上 8 个 key 的数，在 $V$ 里隔 $d$ 个一个，读 8 次。`acc` 是 4 份 float8，每份一条 WMMA。
- `wmma(a, b, c)` 是这种写法自带的，就是 3-8 的 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)`；`half8`、`float8` 同 3-8。`tile16` 不查越界：$N$、$L$ 要是 16 的倍数。

Triton 版 `tile_kernel`：一个 program 管 $\mathrm{BM}$ 个 query，一圈读 $\mathrm{BN}$ 个 key。`tl.dot(q, tl.trans(k))` 算 $S$ 的一块 $\mathrm{BM} \times \mathrm{BN}$，出界的 key 记 $-\infty$；`p.to(v.dtype)` 把权重换成 FP16，再和 $V$ 做 `tl.dot`。两个 `tl.dot` 的输入都是 FP16，编成 WMMA。读的时候用 mask，任意长度都对。

```hip route=hip tile16 --preset attention_f16 --entry tile16
constexpr int BM = 16; constexpr int D = 64;  // 一组一个 wave，管 16 个 query；d = 64
__global__ void tile16(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, int N, int L, float scale) {  // 不查越界
    int lane = threadIdx.x, i = lane % 16, h = lane / 16, n = blockIdx.y * N + blockIdx.x * 16 + i;  // lane i 和 i + 16 管第 n 个 query
    k += blockIdx.y * L * D; v += blockIdx.y * L * D; half8 qf[4]; float8 acc[4] = {}; float m = -INFINITY, l = 0;
    for (int c = 0; c < 4; ++c) qf[c] = *(const half8*)(q + n * D + 16 * c + 8 * h);  // 64 维分 4 份：lane i 拿每份的前 8 维
    for (int j = 0; j < L; j += 16) {  // 一圈 16 个 key
        float8 s = {}; for (int c = 0; c < 4; ++c) s = wmma(*(const half8*)(k + (j + i) * D + 16 * c + 8 * h), qf[c], s);  // Sᵀ = K·Qᵀ
        float mx = m; for (int e = 0; e < 8; ++e) mx = fmaxf(mx, s[e] *= scale);  // s[e]：对第 j + 8h + e 个 key 的分数
        mx = fmaxf(mx, __shfl_xor(mx, 16)); float alpha = expf(m - mx), sum = 0; half8 p;  // 另外 8 个 key 在 lane i ± 16
        for (int e = 0; e < 8; ++e) { p[e] = expf(s[e] - mx); sum += p[e]; } l = l * alpha + sum + __shfl_xor(sum, 16); m = mx;
        for (int c = 0; c < 4; ++c) { half8 vt; for (int e = 0; e < 8; ++e) vt[e] = v[(j + 8 * h + e) * D + 16 * c + i]; acc[c] = wmma(vt, p, acc[c] * alpha); }  // Oᵀ += Vᵀ·Pᵀ
    }
    for (int c = 0; c < 4; ++c) for (int e = 0; e < 8; ++e) o[n * D + 16 * c + 8 * h + e] = acc[c][e] / l;  // O 第 n 行的第 16c + 8h + e 维
}
```

```python route=triton
@triton.jit
def tile_kernel(q_ptr, k_ptr, v_ptr, o_ptr, N, L, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows, head = tl.program_id(0) * BM + tl.arange(0, BM), tl.program_id(1)  # 一个 program 管 BM 个 query
    dims, keys = tl.arange(0, D), tl.arange(0, BN)
    q = tl.load(q_ptr + (head * N + rows)[:, None] * D + dims[None, :], mask=(rows < N)[:, None], other=0.0)
    m, l, acc = tl.full((BM,), float("-inf"), tl.float32), tl.zeros((BM,), tl.float32), tl.zeros((BM, D), tl.float32)
    for j in range(0, L, BN):  # 一圈 BN 个 key
        cols = (head * L + j + keys)[:, None] * D + dims[None, :]
        k = tl.load(k_ptr + cols, mask=(j + keys < L)[:, None], other=0.0)
        s = tl.where((j + keys < L)[None, :], tl.dot(q, tl.trans(k)) * scale, float("-inf"))  # S 的一块 BM × BN
        mx = tl.maximum(m, tl.max(s, 1))
        p, alpha = tl.exp(s - mx[:, None]), tl.exp(m - mx)
        v = tl.load(v_ptr + cols, mask=(j + keys < L)[:, None], other=0.0)
        l, m, acc = l * alpha + tl.sum(p, 1), mx, acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)  # O += P·V
    tl.store(o_ptr + (head * N + rows)[:, None] * D + dims[None, :], (acc / l[:, None]).to(o_ptr.dtype.element_ty), mask=(rows < N)[:, None])
```

```python route=triton
def tile(q, k, v, out, BM=64, BN=64, num_warps=4, num_stages=1):  # 一个 program 管 BM 个 query；返回编好的 kernel
    N, L, D = q.shape[-2], k.shape[-2], q.shape[-1]
    grid = (triton.cdiv(N, BM), q.numel() // (N * D))
    return tile_kernel[grid](q, k, v, out, N, L, D**-0.5, D=D, BM=BM, BN=BN, num_warps=num_warps, num_stages=num_stages)
```

```python route=hip
rounds.add({"tile16": tile16.prepare(q, k, v, block=32)})  # 一组一个 wave
```

```python route=triton
configs = {"16×16 · 1 个 wave": dict(BM=16, BN=16, num_warps=1), "64×64 · 4 个 wave": dict(BM=64, BN=64, num_warps=4)}
rounds.add({name: ready(tile, q, k, v, **config) for name, config in configs.items()})
```

看表：分块的比 row 快了多少？到 naive、到 SDPA 的几分之一？再看寄存器和汇编：

```python route=hip
occ = {"row": hg.occupancy(row, block=64), "tile16": hg.occupancy(tile16, block=32)}
isa = hg.isa(tile16, listing=False)
scores, weights, values = isa.line("float8 s = {}"), isa.line("p[e] = expf"), isa.line("half8 vt")
```

```python route=triton
built = {name: tile(q, k, v, torch.empty_like(q), **config) for name, config in configs.items()}
occ = hg.occupancy({"row": row(q, k, v, torch.empty_like(q)), **built})
isa = hg.isa(built["64×64 · 4 个 wave"], listing=False)
scores, values = isa.line("tl.dot(q, tl.trans(k))"), isa.line("l, m, acc")
```

- HIP 版（按参考机器上的 hipcc（HIP 7.15）为 gfx1201 编出来的看）：分数那一行是 4 条 `global_load_b128`（$K$ 的一行上 64 维，每条 8 维）和 4 条 `v_wmma_f32_16x16x16_f16`。乘 $V$ 那一行是 32 条 2 字节的读（`global_load_d16_b16`、`global_load_d16_hi_b16` 各 16 条：$V$ 的一列上的数隔 $d$ 个一个）、`acc` 换基准的乘法（`v_mul_f32`，大多两个装进一条 `v_dual_mul_f32`）和 4 条 WMMA。权重那一行有 8 个 `expf`，每个编成十几条指令（`v_exp_f32` 算 2 的幂，前后还要拆指数、查范围），还有一条 `ds_bpermute_b32`，就是 `__shfl_xor`。整个循环里没有一条往显存写的指令，$S$、$P$ 都在寄存器里。
- Triton 版（按参考机器上的 Triton 3.8.0 编出来的看）：64 × 64、4 个 wave，一圈 $(64 / 16) \cdot (64 / 16) \cdot (64 / 16) = 64$ 条 WMMA 算分数，一个 wave 16 条；乘 $V$ 也是 16 条。$K$、$V$ 都先放进 LDS（`ds_store_*`），再按 WMMA 要的排法读出来（`ds_load_b128`），同 3-8 的 $B$。合一行的最大值和指数和时，Triton 用 `v_permlanex16_b32` 在两半个 wave 之间换数（3-6）。
- 占用率：row 每个 lane 要放一个 query 的 `acc`，64 个数；分块的 `acc` 分给几个 lane 一起放：tile16 是 16 个 query × 64 维、32 个 lane，每个 lane 32 个，Triton 的 64 × 64、4 个 wave 也是每个 lane 32 个。看 `occ` 打印的 VGPR 和一条 SIMD 住几个 wave。

## 挑战

一个任意长度都算对、又够快的 attention：`mine` 算 $O = \operatorname{softmax}(Q K^{\top} / \sqrt{d}) \, V$，$Q$、$K$、$V$、$O$ 都是 FP16，$d = 64$，不带 mask，同 `F.scaled_dot_product_attention(q, k, v)`。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/attention/)的任务卡上：在一组长序列上，比照公式算的 naive 快多少，到 SDPA（PyTorch 默认挑的后端）的几成。

### 直接算

长序列：batch 1、8 个 head，$N = L = 8192$。$S$ 有 $8 \times 8192 \times 8192 \times 2$ 字节，约 1.07 GB，naive 要写进显存再读回来好几遍。两次矩阵乘各 $2NLd$ 次浮点运算，8 个 head 一共 $4 \times 8 \times 8192^2 \times 64 \approx 137$ GFLOP（softmax 的指数不算）。

```python
lq, lk, lv = (torch.randn(1, 8, 8192, 64, device="cuda", dtype=torch.float16) for _ in range(3))  # 长序列：batch 1、8 个 head
flops = 4 * 8 * 8192**2 * 64  # Q·Kᵀ、P·V 两次矩阵乘
```

`torch` 那一行是 SDPA（不指定后端），naive 照公式算，后两行是动手的写法。

```python route=hip
board = hg.compare({"torch": lambda: F.scaled_dot_product_attention(lq, lk, lv), "naive": lambda: naive(lq, lk, lv),
                    "row": row.prepare(lq, lk, lv, block=64), "tile16": tile16.prepare(lq, lk, lv, block=32)}, flops=flops)
```

```python route=triton
board = hg.compare({"torch": lambda: F.scaled_dot_product_attention(lq, lk, lv), "naive": lambda: naive(lq, lk, lv),
                    "row": ready(row, lq, lk, lv), "tile": ready(tile, lq, lk, lv)}, flops=flops)
```

看「相对 torch」那一列（$\text{torch 的耗时} \,/\, \text{这一行的耗时}$）：naive 有 SDPA 的几分之一？动手的两种写法呢？

### 改 mine

`mine` 的骨架是动手第二段的 `row`：任意长度都对，只是慢。HIP 版改 `mine` 里标了 TODO 的地方，照动手第三段改成分块的；动手的 `tile16` 不查越界，挑战要查：

- 出界的 query（最后一组不满）读 0、不写 $O$。WMMA 要整个 wave 一起做（ISA 16.10 节的伪代码先把 EXEC 设成全 1），出界的 lane 不能先 `return`；有 `__syncthreads()` 时也要走到同步点。
- 出界的 key（$L$ 不是一圈的整数倍时，最后一圈）分数记 $-\infty$，权重就是 0；$V$ 那几行读 0，不要读到别的 head 去。每一圈至少有一个 key 没出界，$m$ 读完第一圈就是有限的数，$\alpha = e^{-\infty} = 0$。
- 再往快里改：一组几个 wave，各管 16 个 query，共用 LDS 里的一块 $K$、$V$，读一次给几个 wave 用（FlashAttention-2 的 3.3 节）；$V$ 转过来放进 LDS，每个 lane 要的 8 个数挨着，一条 `ds_load_b128` 读完；一圈多读几个 key，少换几次基准。
- `BM` 跟着你的写法改，`D` 不要改；一组几个线程改了，就把下面的 `mine_block` 改成一样的数。

Triton 版改 `mine`：换成动手第三段的 `tile`，挑 $\mathrm{BM}$、$\mathrm{BN}$（2 的幂，至少 16）、`num_warps`、`num_stages`。

```hip route=hip mine --preset attention_f16 --entry mine
constexpr int BM = 64; constexpr int D = 64;  // TODO：BM 跟着你的写法改（一组管几个 query）；D 不要改
__global__ void mine(const _Float16* q, const _Float16* k, const _Float16* v, _Float16* o, int N, int L, float scale) {
    // TODO：照动手第三段改成分块的：WMMA 算 Sᵀ、Oᵀ；出界的 query 读 0、不写，出界的 key 分数记 -∞、V 读 0
    int n = blockIdx.x * BM + threadIdx.x; if (n >= N) return;  // 现在一个线程管一个 query，同动手第二段的 row
    q += (blockIdx.y * N + n) * D; o += (blockIdx.y * N + n) * D; k += blockIdx.y * L * D; v += blockIdx.y * L * D;
    float acc[D] = {}, m = -INFINITY, l = 0;
    for (int j = 0; j < L; ++j) {
        float s = 0; for (int d = 0; d < D; ++d) s += (float)q[d] * (float)k[j * D + d];
        float mx = fmaxf(m, s * scale), alpha = expf(m - mx), p = expf(s * scale - mx);
        for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * (float)v[j * D + d];
        l = l * alpha + p; m = mx;
    }
    for (int d = 0; d < D; ++d) o[d] = acc[d] / l;
}
```

```python route=triton
def mine(q, k, v, out):  # TODO：换成 tile，挑 BM、BN、num_warps、num_stages；现在同动手第二段的 row
    return row(q, k, v, out)
```

用七种形状校验，每种是 head 数、$N$、$L$：一个 query 一个 key 的、一个 query 一千个 key 的、一千个 query 一个 key 的、正好整块的、$N$ 和 $L$ 都不是 16 的倍数的、key 有 4097 个的、$N$ 比 $L$ 大的都有。参考答案是 SDPA 按 FP64 算、再存成 FP16。`guard=True` 同 2-2，还查有没有写到输出外面。

```python
mine_block = 64  # mine 一组几个线程（HIP 版）：kernel 的线程数改了，这里跟着改
cases = [(1, 1, 1), (1, 1, 1000), (1, 1000, 1), (2, 64, 64), (3, 33, 65), (4, 17, 4097), (5, 515, 333)]
shapes = [[(1, h, n, 64), (1, h, l, 64), (1, h, l, 64)] for h, n, l in cases]  # 每一种：q、k、v 的形状 (batch, head, N 或 L, d)
reference = lambda q, k, v: F.scaled_dot_product_attention(q.double(), k.double(), v.double()).half()
```

```python route=hip
checks = hg.check(lambda q, k, v, out: mine(q, k, v, out=out, block=mine_block), reference, shapes,
                  dtype=torch.float16, atol=2e-3, rtol=2e-3, guard=True)
```

```python route=triton
checks = hg.check(lambda q, k, v, out: mine(q, k, v, out), reference, shapes, dtype=torch.float16, atol=2e-3,
                  rtol=2e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

### 拿证据

★2 看 mine 比 naive 快多少：至少快一倍。★3 看 mine 到 SDPA 的几成：至少一半的速度。都在长序列上比。

```python route=hip
board = hg.compare({"torch": lambda: F.scaled_dot_product_attention(lq, lk, lv), "naive": lambda: naive(lq, lk, lv),
                    "mine": mine.prepare(lq, lk, lv, block=mine_block)}, flops=flops)
metrics = board.metrics("mine")  # 带上 torch_ms、naive_ms
```

```python route=triton
lo = torch.empty_like(lq)
board = hg.compare({"torch": lambda: F.scaled_dot_product_attention(lq, lk, lv), "naive": lambda: naive(lq, lk, lv),
                    "mine": lambda: mine(lq, lk, lv, lo)}, flops=flops)
metrics = board.metrics("mine")  # 带上 torch_ms、naive_ms
```

看 mine 那一行：$\text{naive 的耗时} \,/\, \text{mine 的耗时}$ 不小于 2，才有 ★2；「相对 torch」不小于 0.5，才有 ★3。不够快时，用 `hg.occupancy(mine)` 看 VGPR、LDS 和一条 SIMD 住几个 wave，用 `hg.isa(mine)` 数一圈读几次 $K$、$V$、做几条 WMMA、算几个指数。HIP 版的 `hg.occupancy` 要写 `block=mine_block`；Triton 版把 `mine(lq, lk, lv, lo)` 的返回值传给它们。

## 交成绩

<!-- lab:submit -->

## 练习

1. 因果 mask：语言模型里第 $i$ 个 query 只看前 $i$ 个 key，SDPA 写 `is_causal=True`。在 `mine` 里把 key 的序号大于 query 的分数记 $-\infty$；整块都在对角线上方的 key 可以不读，省下差不多一半的计算。用 `hg.check` 和 `F.scaled_dot_product_attention(..., is_causal=True)` 比，再用 `hg.compare` 量。想一想：要是一行的 key 全被遮住，$m$ 一直是 $-\infty$，$e^{m - m}$ 会是什么？
2. 用 2 当底数：HIP 版的 `expf` 每个编成十几条指令（`hg.isa(tile16).line("p[e] = expf")`）。$e^x = 2^{x \log_2 e}$：把 `scale` 和 $\log_2 e$ 先乘在一起，$m$ 也按乘过的分数记，再用 `exp2f`（HIP）或 `tl.exp2`（Triton），[Triton 的 fused attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)就是这样写的。用 `hg.isa` 数一圈的指令，用 `hg.compare` 量快了多少，`hg.check` 看误差变了没有。
3. 只有一个 query：生成文本时每一步只有一个新的 query（$N = 1$），对着很长的 $K$、$V$（例如 $L = 32768$）。一组只管一个 query，16 个 head 只有 16 组，GPU 的大部分 CU 闲着。把 $L$ 分成几段，每段一组，各算一份 $(m, l, \mathrm{acc})$，最后合起来：$m = \max(m_1, m_2)$，$l = l_1 e^{m_1 - m} + l_2 e^{m_2 - m}$，$\mathrm{acc}$ 同 $l$，$o = \mathrm{acc} / l$。先在 CPU 上验证这个合法：照动手第一段再造一组 `q`、`k`、`v`（$d = 8$，16 个 key，第一段的变量后面换成了 GPU 上的大张量），前 8 个 key 和后 8 个 key 各用 `hg.online` 走一遍（`table` 的最后一行有 $m$、$l$，`out` 是 $\mathrm{acc} / l$），合起来，和走一遍全部 16 个 key 的 `out` 比。

# 3-8 GEMM 二：矩阵核心（实验室）

<!-- lab:header -->

## 准备

这一关用 RDNA4 的矩阵指令 WMMA 算 FP16 矩阵乘：先看一条 WMMA 怎样把 16 × 16 × 16 分给一个 wave 的 32 个 lane，再看低精度换来多少速度、丢掉多少精度，最后把一条指令扩成整个矩阵乘，和 rocBLAS、hipBLASLt 比；挑战是一个任意形状都算对、又够快的 FP16 矩阵乘。HIP 版用 intrinsic 直接调 WMMA；Triton 版写 `tl.dot`，到汇编和中间表示里看编译器怎样排数、用了哪条 WMMA。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的架构要是 gfx12 开头（RX 9070 XT 是 gfx1201），wave 大小是 32：这一关的 WMMA 写法只有 gfx12 有，按 wave32 写。指令名和节号按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）。

## 动手

三段：一条 WMMA 里谁拿着哪个数；低精度换来了什么；从一块到整个矩阵，和 rocBLAS、hipBLASLt 比。数据布局的图和原理看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/gemm-matrix-cores/)。

### 一条 WMMA：谁拿着哪个数

`v_wmma_f32_16x16x16_f16`（ISA 7.12 节）一条指令算 $D = A B + C$：$A$、$B$ 是 16 × 16 的 FP16，$C$、$D$ 是 16 × 16 的 FP32，一共 4096 次乘加。它不是每个 lane 各算各的：一个 wave 的 32 个 lane 一起算这一块，四个矩阵都分散在 32 个 lane 的寄存器里（ISA 7.12.2 节）。

- $A$ 的第 $i$ 行在 lane $i$ 和 lane $i + 16$：lane $i$ 拿这一行的前 8 个数，lane $i + 16$ 拿后 8 个。8 个 FP16 是 16 字节，占 4 个 VGPR。
- $B$ 的第 $i$ 列也在 lane $i$ 和 lane $i + 16$，各拿 8 个。
- $C$、$D$：lane $i$ 拿第 $i$ 列的上 8 行，lane $i + 16$ 拿下 8 行。8 个 FP32 占 8 个 VGPR。

ISA 7.12.2 节的表给 $K$ 编号的顺序不一样：$A$、$B$ 的 lane 0–15 拿第 0–3、8–11 个。$K$ 是求和的下标，$A$、$B$ 按同一种顺序放，$D$ 就一样；这一关照 [GPUOpen 的写法](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)，lane 0–15 拿前 8 个。

HIP 版用 `--preset matmul_f16`：同 3-7 的 `matmul_f32`，只是 `a`、`b`、`out` 都是 FP16（torch.float16），kernel 拿到 `_Float16*`。组数按源码里的 `BM`、`BN` 排成 $\lceil N / \mathrm{BN} \rceil \times \lceil M / \mathrm{BM} \rceil$。这种写法自带两个向量类型：`half8` 是 8 个 FP16，`float8` 是 8 个 FP32，正好是一个 lane 的那一份。WMMA 的 intrinsic 是 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)`：`_gfx12` 结尾，`w32` 是 wave32。

先让 $D$ 的每个数说出自己在哪：$A$ 是单位矩阵，$B$ 的第 $r$ 行第 $c$ 列是 $16r + c$（都是 0 到 255 的整数，FP16 存得下），$C$ 是 0，于是 $D = B$。kernel 不把 $D$ 写回它的位置，每个 lane 把手里的 8 个数原样写出来：看到几，就知道这个 lane 的这个 VGPR 拿着 $D$ 的哪个数。

Triton 版看不到寄存器。`tl.dot` 的 $A$、$B$ 是 FP16 时，编译器替你排数、调 WMMA：先在 16 × 16 × 16 上算一次、和 `torch.mm` 比，再到 TTGIR 和汇编里看它怎么排。`matmul_kernel` 同 3-7，只是没写 `input_precision="ieee"`：FP16 的 `tl.dot` 就交给矩阵指令；累加用 FP32，写回时换成 $C$ 的类型。

```hip route=hip one_wmma --preset matmul_f16 --entry one_wmma
constexpr int BM = 16; constexpr int BN = 16;  // 一组一个 wave，算 C 的一块 16 × 16
__global__ void one_wmma(const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {  // 这里 M = N = K = 16
    int lane = threadIdx.x, i = lane % 16, h = lane / 16;  // lane i 和 lane i + 16 分着拿 A 的第 i 行、B 的第 i 列
    half8 af, bf;  // A、B 各 8 个 FP16，占 4 个 VGPR
    float8 acc = {};  // C、D 各 8 个 FP32，占 8 个 VGPR
    for (int e = 0; e < 8; ++e) {
        af[e] = a[i * K + 8 * h + e];  // A 的第 i 行、第 8h + e 列：lane 0–15 拿前 8 列，lane 16–31 拿后 8 列
        bf[e] = b[(8 * h + e) * N + i];  // B 的第 8h + e 行、第 i 列
    }
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);  // 32 个 lane 一起算 D = A·B + C
    for (int e = 0; e < 8; ++e) c[lane * 8 + e] = acc[e];  // 不按位置写：每个 lane 把手里的 8 个数原样写出来
}
```

```python route=hip
a = torch.eye(16, device="cuda", dtype=torch.float16)  # A 是单位矩阵：D = A·B = B
b = torch.arange(256, device="cuda").view(16, 16).half()  # B 的第 r 行第 c 列是 16r + c：看到几，就知道是 D 的哪个数
held = one_wmma(a, b, block=32)  # 一组 32 个线程，正好一个 wave；out 的 256 个数是 32 个 lane 各 8 个
layout = hg.fragments(held.view(32, 8))
```

```python route=triton
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 C 的 BM 行、BN 列
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)  # 累加用 FP32
    for k0 in range(0, K, BK):  # K 一圈走 BK
        ks = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ks[:, None] * N + cols[None, :], mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b)  # A、B 是 FP16 时编成 WMMA
    c = acc.to(c_ptr.dtype.element_ty)  # 写回时换成 C 的类型
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], c, mask=(rows[:, None] < M) & (cols[None, :] < N))
```

```python route=triton
def matmul(a, b, c, BM, BN, BK, num_warps=4, num_stages=1):  # c = a @ b；返回编好的 kernel
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))  # 一个 program 一块
    return matmul_kernel[grid](a, b, c, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
```

```python route=triton
a, b = torch.randn(16, 16, device="cuda").half(), torch.randn(16, 16, device="cuda").half()
c = torch.empty(16, 16, device="cuda", dtype=torch.float16)
one = matmul(a, b, c, BM=16, BN=16, BK=16, num_warps=1)  # 一个 program 一个 wave，算 16 × 16 × 16
print("和 torch.mm 最多差：", (c.float() - torch.mm(a, b).float()).abs().max().item())
isa = hg.isa(one, listing=False)
dot = isa.stages("tl.dot")  # 这一行在 TTIR、TTGIR、LLIR、AMDGCN 里各变成了什么
```

- HIP 版：看两张表。lane 0–15 拿着 $D$ 的上 8 行，lane 16–31 拿着下 8 行；一个 lane 的 8 个数在同一列上，第 $e$ 个 VGPR 是第 $e$ 行（或第 $8 + e$ 行）。最后一行写着和 ISA 7.12.2 节的表对不对得上。
- Triton 版：「和 torch.mm 最多差」是 0，或者是 FP16 最后一位的差：两边都用 FP32 累加，只是加的顺序可能不同。AMDGCN 那一步，`tl.dot` 就是一条 `v_wmma_f32_16x16x16_f16`：第一个寄存器范围是 $D$（8 个 VGPR，像 `v[0:7]`），后面是两个 4 个 VGPR 的源和 $C$。TTGIR 那一步写着布局：`#ttg.amd_wmma<{version = 2, …}>` 是 RDNA4 的 WMMA（为 RDNA3 的 gfx1100 编，这里是 `version = 1`），`kWidth = 8` 是每个 lane 拿 $K$ 方向连着的 8 个数。

再看数是怎么进到这些寄存器里的。

```python route=hip
isa = hg.isa(one_wmma, listing=False)
row_a, col_b, wmma = isa.line("af[e] = a"), isa.line("bf[e] = b"), isa.line("acc = __builtin")
```

```python route=triton
row_a, col_b = isa.line("a = tl.load"), isa.line("b = tl.load")
```

- HIP 版：$A$ 的一行上 8 个数在显存里挨着，编译器用一条 `global_load_b128` 读完（16 字节）。$B$ 的一列上 8 个数隔 $N$ 个一个，要 8 条 2 字节的读：`global_load_d16_b16` 写进一个 VGPR 的低 16 位，`global_load_d16_hi_b16` 写进高 16 位，两个 FP16 一个 VGPR。WMMA 那一行是一条 `v_wmma_f32_16x16x16_f16`，$C$ 写成了 `0`：`acc` 一开始全是 0，编译器直接写成常数。
- Triton 版（按参考机器上的 Triton 3.8.0 编出来的看）：`a = tl.load` 那一行一条 `buffer_load_b128` 读 $A$ 的 8 个数，再用几条 `ds_bpermute_b32` 在 lane 之间换一换（[3-6](https://datawhalechina.github.io/hello-gpu/trial/wave-cooperation/) 的换数指令）：读的时候相邻两个 lane 分一行，WMMA 要的是 lane $i$ 和 $i + 16$ 分一行。`b = tl.load` 那一行先用 `ds_store_b128` 把读进来的 $B$ 放进 LDS，再用 8 条 2 字节的读（`ds_load_u16_d16`、`ds_load_u16_d16_hi`）按列读出来。TTGIR 的布局里还有 `isTranspose = true`：Triton 把 $A$、$B$ 对调，算的是 $D^{\top} = B^{\top} A^{\top}$，每个 lane 拿到 $C$ 一行上连着的 8 个数，写回去用一条 `buffer_store_b128`。对一对：`v_wmma` 的第一个源（$A$ 的位置）正是从 LDS 读回来的 $B$。

### 低精度换来了什么

RDNA4 的 WMMA 收好几种格式（ISA 7.12 节表 41）：$A$、$B$ 可以是 FP16、BF16、FP8、BF8、8 位或 4 位整数（IU8、IU4），累加和结果是 FP32、FP16、BF16 或 32 位整数。数越短，一个时钟算得越多：[GPUOpen 的表](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)写 RX 9070 XT 每个 CU 每个时钟 FP16、BF16 各 1024 次浮点运算，INT8 2048 次；RX 7900 XTX（RDNA3）三种都是 512 次。按 64 个 CU、2.97 GHz 算，FP16 是 195 TFLOPS，正是[产品页](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html)写的 FP16 矩阵峰值；同一页写的 FP32 向量峰值是 48.7 TFLOPS。代价是精度和范围：

- FP16：1 位符号、5 位指数、10 位尾数，最大 65504。
- BF16：指数和 FP32 一样宽（8 位），范围也一样；尾数只有 7 位。
- FP8（E4M3）最大 448，BF8（E5M2）最大 57344（ISA 7.5 节）；INT8 是 −128 到 127 的整数。范围这么小，乘之前要先缩放。

同一对 4096 × 4096 的 FP32 矩阵，换成几种格式，让 PyTorch 调矩阵库各乘一遍。`hg.formats` 先和 FP64 的参考答案比误差，再计时；FP8、BF8、INT8 按每个矩阵绝对值最大的数缩放，乘完再乘回去（`torch._scaled_mm`、`torch._int_mm`）。两条路线这一步一样。

```python
n = 4096
x, y = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
low = hg.formats(x, y)  # FP32、FP16、BF16、FP8、BF8、INT8 各乘一遍：先比误差，再计时
```

看表：每短一档，误差大多少、快多少？FP8、BF8、INT8 那几行要是写着「不支持」，是这版 PyTorch 在这张卡上没走通这条路，不是 WMMA 没有这种格式：报错的第一行印在表下面。可用的范围以你这张卡上的这张表为准。

低精度不只是误差大一点，FP16 的范围也小。每个数放大 300 倍，乘积的和大约有几百万：

```python
for dtype in (torch.float16, torch.bfloat16):
    big = torch.mm((300 * x).to(dtype), (300 * y).to(dtype))
    print(dtype, "结果里 inf 的比例：", big.isinf().float().mean().item())
```

FP16 最大 65504，超了就是 inf；BF16 用尾数换范围，装得下。

HIP 版换格式就是换 intrinsic，都是 `_gfx12` 结尾：`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`（$A$、$B$ 各 8 个 `__bf16`）、`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`（$A$、$B$ 各 8 个 FP8，装在 2 个 32 位整数里）、`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`（多两个参数说 $A$、$B$ 有没有符号）。这一关的 `matmul_f16` 写法只收 FP16，别的格式留给练习。Triton 版换格式就是换输入的类型，下面直接编三种看看：

```python route=triton
for dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):  # BF16、FP8（E4M3）、BF8（E5M2）
    x8, y8 = torch.randn(64, 64, device="cuda").to(dtype), torch.randn(64, 64, device="cuda").to(dtype)
    built = matmul(x8, y8, torch.empty(64, 64, device="cuda"), BM=64, BN=64, BK=32, num_warps=4)
    hg.isa(built, listing=False).line("tl.dot")
```

三种各是一条 WMMA：BF16 是 `v_wmma_f32_16x16x16_bf16`，FP8（Triton 叫 fp8e4nv）是 `v_wmma_f32_16x16x16_fp8_fp8`，BF8（fp8e5）是 `v_wmma_f32_16x16x16_bf8_bf8`。FP32 的 `tl.dot` 呢？3-7 写的 `input_precision="ieee"` 编成 `v_dual_fmac_f32`：RDNA4 的 WMMA 不收 FP32。

### 从一块到整个矩阵

$C$ 的每一块 16 × 16 要 $K / 16$ 条 WMMA：$K$ 一圈走 16，$A$ 的这 16 行、$B$ 的这 16 列各取 16 个数，做一条。一条 WMMA 做 4096 次乘加，怎样把数喂进来就成了要紧事。[3-7](https://datawhalechina.github.io/hello-gpu/trial/gemm-tiling/) 的四笔账还在，只是每个数只有 2 个字节：同样的块，读的字节减半，算术强度翻倍。

- HIP 版 `wmma_naive`：一组一个 wave，算 $C$ 的一块 16 × 16。$A$ 的一行上 8 个数挨着，一次读 16 字节（`*(const half8*)`：地址要是 16 字节的倍数，$K$ 是 8 的倍数时成立）；$B$ 的一列上 8 个数隔 $N$ 个一个，读 8 次。读进来的一份 $A$、$B$ 只进一条 WMMA。
- HIP 版 `wmma_lds`：一组 4 个 wave（128 个线程）算 64 × 64。每圈整组先把 $A$ 的 64 行、$B$ 的 64 列各 16 个数搬进 LDS，$B$ 转过来放（`bs[n]` 是第 $n$ 列），这样每个 lane 要的 8 个数在 LDS 里都挨着，一条 `ds_load_b128` 读完。每个 wave 算 32 × 32，也就是 2 × 2 块：读 $A$ 的 2 份、$B$ 的 2 份，做 4 条 WMMA，每份用 2 次。
- 两个都不查越界：$M$、$N$ 要是块的整数倍，$K$ 要是 16 的倍数。
- Triton 版：同一个 `matmul_kernel` 换块的大小和 `num_warps`。块和 wave 怎样对到一条条 WMMA 上，由编译器排。

```hip route=hip wmma_naive --preset matmul_f16 --entry wmma_naive
constexpr int BM = 16; constexpr int BN = 16;  // 一组一个 wave，算 C 的一块 16 × 16
__global__ void wmma_naive(const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {  // 不查越界
    int lane = threadIdx.x, i = lane % 16, h = lane / 16;
    a += (blockIdx.y * 16 + i) * K + 8 * h; b += 8 * h * N + blockIdx.x * 16 + i;  // 这个 lane 要的 A 的一行、B 的一列
    float8 acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {  // K 一圈走 16，一圈一条 WMMA
        half8 af = *(const half8*)(a + k0), bf;  // A 的一行上连着的 8 个数：一次读 16 字节
        for (int e = 0; e < 8; ++e) bf[e] = b[(k0 + e) * N];  // B 的一列上的 8 个数，隔 N 个一个：读 8 次，每次 2 字节
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
    }
    for (int e = 0; e < 8; ++e) c[(blockIdx.y * 16 + 8 * h + e) * N + blockIdx.x * 16 + i] = acc[e];  // D 的一列上 8 个数
}
```

```hip route=hip wmma_lds --preset matmul_f16 --entry wmma_lds
constexpr int BM = 64; constexpr int BN = 64;  // 一组 4 个 wave，算 C 的一块 64 × 64：每个 wave 算 32 × 32，2 × 2 块 WMMA
__global__ void wmma_lds(const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {  // 不查越界
    __shared__ half8 as[64][2], bs[64][2];  // K 一圈走 16：A 的 64 行、B 的 64 列（转过来放），各 16 个数，分两份 8 个
    int t = threadIdx.x, i = t % 16, h = t / 16 % 2, wm = t / 64 * 32, wn = t / 32 % 2 * 32;  // 这个 wave 算哪 32 × 32
    a += blockIdx.y * 64 * K; b += blockIdx.x * 64; c += blockIdx.y * 64 * N + blockIdx.x * 64; float8 acc[4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        as[t / 2][t % 2] = *(const half8*)(a + t / 2 * K + k0 + 8 * (t % 2));  // 128 个线程各搬 A 的一行上 8 个数
        for (int e = 0; e < 8; ++e) bs[t % 64][t / 64][e] = b[(k0 + 8 * (t / 64) + e) * N + t % 64];  // 各搬 B 的一列上 8 个
        __syncthreads();  // 整组都放好了才能读。下面读 A 的 2 份、B 的 2 份，做 2 × 2 条 WMMA：每份用 2 次
        for (int x = 0; x < 4; ++x) acc[x] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(as[wm + x / 2 * 16 + i][h], bs[wn + x % 2 * 16 + i][h], acc[x]);
        __syncthreads();  // 整组都算完了，下一圈才能覆盖
    }
    for (int x = 0; x < 32; ++x) c[(wm + x / 16 * 16 + 8 * h + x % 8) * N + wn + x / 8 % 2 * 16 + i] = acc[x / 8][x % 8];
}
```

数据是 −4 到 4 的整数，存成 FP16。乘积不超过 16，2048 个加起来不超过 32768：用 FP32 累加，每一步都没有舍入；最后存成 FP16 时，超过 2048 的整数要舍入，可舍入只有这一步、结果唯一。几种写法、按什么顺序加，结果都逐位相同，记录本还是 [2-8](https://datawhalechina.github.io/hello-gpu/forge/reduction-practice/) 的 `hg.rounds`。

```python
n = 2048  # 矩阵都是 n × n：n 是 64 的整数倍，动手的 kernel 不查越界
a = torch.randint(-4, 5, (n, n), device="cuda").half()
b = torch.randint(-4, 5, (n, n), device="cuda").half()
expect = (a.float() @ b.float()).half()  # 参考答案：FP32 算准，再存成 FP16
```

```python route=hip
def fresh():  # 每种写法一份新的输出，先填 NaN：漏写的格子不会碰巧留着别的写法算对的数
    return torch.full((n, n), float("nan"), device="cuda", dtype=torch.float16)

rounds = hg.rounds(expect)
rounds.add({"wmma_naive": wmma_naive.prepare(a, b, out=fresh(), block=32),
            "wmma_lds": wmma_lds.prepare(a, b, out=fresh(), block=128)})
```

```python route=triton
def ready(**config):  # 返回无参函数：启动一次，返回结果。每种配置一份新的输出，先填 NaN
    out = torch.full((n, n), float("nan"), device="cuda", dtype=torch.float16)
    def run():
        matmul(a, b, out, **config)
        return out
    return run

configs = {"16×16 · 1 个 wave": dict(BM=16, BN=16, BK=16, num_warps=1),
           "64×64 · 4 个 wave": dict(BM=64, BN=64, BK=32, num_warps=4),
           "128×128 · 8 个 wave": dict(BM=128, BN=128, BK=32, num_warps=8, num_stages=2)}
rounds = hg.rounds(expect)
rounds.add({name: ready(**config) for name, config in configs.items()})
```

再让 `torch.mm` 分别用 rocBLAS 和 hipBLASLt 算同一道题。`hg.blas` 换的是 PyTorch 的设置 [`torch.backends.cuda.preferred_blas_library`](https://docs.pytorch.org/docs/stable/backends.html#torch.backends.cuda.preferred_blas_library)，进去时打印用的是哪个库、哪一版（库自己报的版本和加载的文件），出来时换回原来的。两条路线这一步一样。

```python
c = torch.empty(n, n, device="cuda", dtype=torch.float16)
with hg.blas("rocblas"):
    rocblas = hg.bench(lambda: torch.mm(a, b, out=c), label="rocBLAS")
with hg.blas("hipblaslt"):
    hipblaslt = hg.bench(lambda: torch.mm(a, b, out=c), label="hipBLASLt")
board = hg.compare({"rocBLAS": rocblas, "hipBLASLt": hipblaslt, **rounds.timings}, flops=2 * n**3)
```

看「算力 TFLOPS」那一列：两个库差多少？你的写法到库的几分之一？要是打印的是「PyTorch 在这张卡上退回了 rocBLAS」，这版 PyTorch 认为这张卡用不了 hipBLASLt，两行比的是同一个库。

把账、寄存器和实测并成一张表：

```python route=hip
plans = {"wmma_naive": dict(BM=16, BN=16, BK=16, threads=32), "wmma_lds": dict(BM=64, BN=64, BK=16, threads=128)}
occ = {"wmma_naive": hg.occupancy(wmma_naive, block=32), "wmma_lds": hg.occupancy(wmma_lds, block=128)}
board = hg.tiles(plans, M=n, N=n, K=n, dtype=torch.float16, measured=rounds, occupancy=occ)
```

```python route=triton
built = {name: matmul(a, b, torch.empty_like(expect), **config) for name, config in configs.items()}
occ = hg.occupancy(built)
board = hg.tiles(configs, M=n, N=n, K=n, dtype=torch.float16, measured=rounds, occupancy=occ)
```

`dtype=torch.float16` 让 `hg.tiles` 按每个数 2 字节算账：16 × 16 的块算术强度是 8 FLOP/字节，64 × 64 的是 32，都是同样大的 FP32 块的两倍。图上的横虚线是 2-4 测的 FP32 乘加峰值（`hg.peak()`），WMMA 的点可以比它高。

一圈里一个 wave 读几次、做几条 WMMA，汇编里数得出来：

```python route=hip
isa = hg.isa(wmma_lds, listing=False)
stored, wmma = isa.line("bs[t % 64]"), isa.line("acc[x] = __builtin")
```

```python route=triton
isa = hg.isa(built["64×64 · 4 个 wave"], listing=False)
dot = isa.line("tl.dot")
```

- HIP 版：$B$ 搬进 LDS 那一行是 8 条 2 字节的读，凑齐 8 个数再用一条 `ds_store_b128` 放进去。WMMA 那一行是 4 条 `ds_load_b128`（$A$、$B$ 各 2 份）、4 条 `v_wmma_f32_16x16x16_f16`：对一对寄存器，每份 $A$、$B$ 各用了 2 次。
- Triton 版：64 × 64、$K$ 一圈走 32、4 个 wave：一圈 $(64 / 16) \cdot (64 / 16) \cdot (32 / 16) = 32$ 条 WMMA，一个 wave 做 8 条，都在 `tl.dot` 那一行；从 LDS 读 $A$、$B$ 的 `ds_load_b128` 记在两个 `tl.load` 那一行（同 3-7）。对一对寄存器：每份 $A$、$B$ 各用了几次？

## 挑战

一个任意形状都算对、又够快的 FP16 矩阵乘：`mine` 算 $C = A B$，$A$、$B$、$C$ 都是 FP16，同 `torch.mm`。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/gemm-matrix-cores/)的任务卡上，比的是同一张卡上 `torch.mm`（FP16，PyTorch 默认挑的库）的速度：一个大矩阵，一个 $K$ 很长、输出不大的矩阵。

### 直接算

两组矩阵。大的 4096 × 4096 乘 4096 × 4096；长的是 1024 × 8192 乘 8192 × 1024：输出只有 1024 × 1024，64 × 64 的块只有 256 组，128 × 128 的只有 64 组，$K$ 一圈走 16 时每组却要走 $8192 / 16 = 512$ 圈。数据是标准正态分布。

```python
big_a, big_b = torch.randn(4096, 4096, device="cuda").half(), torch.randn(4096, 4096, device="cuda").half()
long_a, long_b = torch.randn(1024, 8192, device="cuda").half(), torch.randn(8192, 1024, device="cuda").half()
big_c, long_c = torch.empty(4096, 4096, device="cuda").half(), torch.empty(1024, 1024, device="cuda").half()
```

`torch` 那一行是 `torch.mm`。HIP 版的 `naive` 是动手第三段的 `wmma_naive`：两组矩阵的边都是 16 的倍数，它算得对。Triton 版的 `naive` 用 `matmul_kernel` 最小的块：16 × 16，一个 wave。

```python route=triton
def naive(a, b, c):  # 最小的块：16 × 16，一个 wave
    return matmul(a, b, c, BM=16, BN=16, BK=16, num_warps=1)
```

```python route=hip
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "naive": wmma_naive.prepare(big_a, big_b, out=big_c, block=32)}, flops=2 * 4096**3)
long = hg.compare({"torch": lambda: torch.mm(long_a, long_b, out=long_c),
                   "naive": wmma_naive.prepare(long_a, long_b, out=long_c, block=32)}, flops=2 * 1024 * 1024 * 8192)
```

```python route=triton
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "naive": lambda: naive(big_a, big_b, big_c)}, flops=2 * 4096**3)
long = hg.compare({"torch": lambda: torch.mm(long_a, long_b, out=long_c),
                   "naive": lambda: naive(long_a, long_b, long_c)}, flops=2 * 1024 * 1024 * 8192)
```

看两张表的「相对 torch」那一列（$\text{torch 的耗时} \,/\, \text{这一行的耗时}$）：naive 有 torch 的几分之一？

### 改 mine

HIP 版改 `mine` 里标了 TODO 的地方。骨架是一个 wave 算一块 16 × 16、每个数都查越界的 WMMA，任意形状都对，只是慢。动手第三段的写法都能用：LDS、每个 wave 算几块、一次读 16 字节。动手的 kernel 不查越界，挑战要查：

- 读 $A$、$B$ 时出界的放 0：$K$ 不是 16 的倍数时，最后一圈有出界的；$M$、$N$ 不是块的整数倍时，最后一行、最后一列的块有出界的。
- 一次读 16 字节要地址是 16 字节的倍数：$K$ 或 $N$ 不是 8 的倍数时，一行的开头就对不齐，要换成一个一个地读。
- 写 $C$ 时出界的不写。
- WMMA 要整个 wave 一起做：ISA 16.10 节 `V_WMMA_F32_16X16X16_F16` 的伪代码先把 EXEC 设成全 1，用的是 32 个 lane 的寄存器。出界的 lane 不能先 `return`，读不到的放 0；有 `__syncthreads()` 时也要走到同步点。
- `BM`、`BN` 跟着你的块改；一组几个线程改了，就把下面的 `mine_block` 改成一样的数。

Triton 版改 `mine` 里的配置：块的大小（$\mathrm{BM}$、$\mathrm{BN}$、$\mathrm{BK}$，都要是 2 的幂，至少 16）、`num_warps`、`num_stages`。大矩阵和长矩阵可以用不同的配置：在 `mine` 里按 $M$、$N$、$K$ 选。

```hip route=hip mine --preset matmul_f16 --entry mine
constexpr int BM = 16; constexpr int BN = 16;  // TODO：一组算 C 的几行几列，跟着你的块改
__global__ void mine(const _Float16* a, const _Float16* b, _Float16* c, int M, int N, int K) {
    // TODO：照动手第三段改：LDS、每个 wave 算几块、一次读 16 字节。出界的读放 0、出界的不写；WMMA 要整个 wave 一起做
    int lane = threadIdx.x, i = lane % 16, h = lane / 16, row = blockIdx.y * 16 + i, col = blockIdx.x * 16 + i; float8 acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        half8 af, bf;
        for (int e = 0, k = k0 + 8 * h; e < 8; ++e, ++k) {
            af[e] = row < M && k < K ? a[row * K + k] : (_Float16)0;  // A 的第 row 行、第 k 列；出界的放 0
            bf[e] = col < N && k < K ? b[k * N + col] : (_Float16)0;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
    }
    for (int e = 0, r = blockIdx.y * 16 + 8 * h; e < 8; ++e, ++r) if (r < M && col < N) c[r * N + col] = acc[e];  // 出界的不写
}
```

```python route=triton
def mine(a, b, c):  # TODO：挑块的大小（BM、BN、BK）、num_warps、num_stages；大矩阵、长矩阵可以按 M、N、K 用不同的配置
    return matmul(a, b, c, BM=16, BN=16, BK=16, num_warps=1)
```

用七种形状校验：一行乘一列的（点积）、$K$ 只有 1 的、正好一块的、$M$、$N$、$K$ 都不是块的整数倍的、$K$ 很长的都有。参考答案按 FP64 算再存成 FP16。`mine` 用 FP32 累加：$K$ 有几千时换个顺序加，舍入就不一样，存成 FP16 时可能差最后一位（相对差不到 $2^{-10}$，约 0.1%），所以误差放到 `atol = 1e-2`、`rtol = 2e-3`。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
mine_block = 32  # mine 一组几个线程：kernel 的线程数改了，这里跟着改
shapes = [[(1, 1), (1, 1)], [(1, 1000), (1000, 1)], [(1000, 1), (1, 1000)], [(64, 64), (64, 64)], [(33, 65), (65, 17)],
          [(129, 4097), (4097, 31)], [(1031, 515), (515, 2049)]]  # 每一种：A 的形状、B 的形状
checks = hg.check(lambda a, b, out: mine(a, b, out=out, block=mine_block), lambda a, b: (a.double() @ b.double()).half(),
                  shapes, dtype=torch.float16, atol=1e-2, rtol=2e-3, guard=True)
```

```python route=triton
shapes = [[(1, 1), (1, 1)], [(1, 1000), (1000, 1)], [(1000, 1), (1, 1000)], [(64, 64), (64, 64)], [(33, 65), (65, 17)],
          [(129, 4097), (4097, 31)], [(1031, 515), (515, 2049)]]  # 每一种：A 的形状、B 的形状
checks = hg.check(lambda a, b, out: mine(a, b, out), lambda a, b: (a.double() @ b.double()).half(), shapes,
                  dtype=torch.float16, atol=1e-2, rtol=2e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

### 拿证据

★2 看大矩阵：mine 至少有 `torch.mm` 四成的速度。★3 看长矩阵：至少有 `torch.mm` 四分之一的速度。

```python route=hip
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "mine": mine.prepare(big_a, big_b, out=big_c, block=mine_block)}, flops=2 * 4096**3)
long = hg.compare({"torch": lambda: torch.mm(long_a, long_b, out=long_c),
                   "mine": mine.prepare(long_a, long_b, out=long_c, block=mine_block)}, flops=2 * 1024 * 1024 * 8192)
metrics = big.metrics("mine") | long.metrics("mine", prefix="long_")  # 长的那张表，名字前面加 long_
```

```python route=triton
big = hg.compare({"torch": lambda: torch.mm(big_a, big_b, out=big_c),
                  "mine": lambda: mine(big_a, big_b, big_c)}, flops=2 * 4096**3)
long = hg.compare({"torch": lambda: torch.mm(long_a, long_b, out=long_c),
                   "mine": lambda: mine(long_a, long_b, long_c)}, flops=2 * 1024 * 1024 * 8192)
metrics = big.metrics("mine") | long.metrics("mine", prefix="long_")  # 长的那张表，名字前面加 long_
```

看两张表里 mine 那一行的「相对 torch」：大矩阵的不小于 0.4，才有 ★2；长矩阵的不小于 0.25，才有 ★3。不够时，用 `hg.tiles(..., dtype=torch.float16)` 算一遍你那种块的账（两组矩阵各一遍：长矩阵的组数够不够分给 64 个 CU），用 `hg.occupancy(mine)` 看 VGPR、LDS 和一条 SIMD 住几个 wave，用 `hg.isa(mine)` 数一圈读几次、做几条 WMMA。HIP 版的 `hg.occupancy` 要写 `block=mine_block`；Triton 版把 `mine(big_a, big_b, big_c)` 的返回值传给它们。

## 交成绩

<!-- lab:submit -->

## 练习

1. 累加也用 FP16：HIP 版把 WMMA 换成 `__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12`，$C$、$D$ 也是 FP16（`half8`），两个结果装一个 VGPR（ISA 7.12.2 节）。在大矩阵上比误差和速度：$K$ 是 4096 时，FP16 的累加丢掉多少？Triton 版写 `tl.dot(a, b, out_dtype=tl.float16)`，用 `hg.isa` 看它编成哪条 WMMA：参考机器上的 Triton 3.8.0 编出来的还是 `v_wmma_f32_16x16x16_f16`。
2. FP32 也借矩阵核心：把一个 FP32 拆成两个 BF16（高的那部分和剩下的），$ab \approx a_{\text{高}} b_{\text{高}} + a_{\text{高}} b_{\text{低}} + a_{\text{低}} b_{\text{高}}$，三条 BF16 的 WMMA。Triton 版就是 `tl.dot(a, b, input_precision="bf16x3")`（[`tl.dot` 文档](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)；`"bf16x6"` 拆成三份、做 6 条；`"tf32"` 在 gfx1201 上编不过，RDNA4 的 WMMA 没有 TF32）。HIP 版用 3-7 的 `--preset matmul_f32` 写，$A$、$B$ 各 8 个 `__bf16` 调 `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`。和 3-7 的 FP32 写法、`torch.mm`（FP32）比误差和速度。
3. 读进来就转好：`wmma_lds` 把 $B$ 转过来放进 LDS 时，每个线程读 8 次、每次 2 字节。RDNA4 有一条读进来就转好的指令 `global_load_tr_b128`（ISA 11.6 节），clang 写作 `__builtin_amdgcn_global_load_tr_b128_v8f16`，参数是全局地址空间（`__attribute__((address_space(1)))`）的 8 个 `__fp16` 的向量指针。读 ISA 11.6.2 节的图，弄清 32 个 lane 各给哪个地址，用它把 $B$ 直接读成 WMMA 要的排法，再用 `hg.rounds` 量。Triton 版看 `b = tl.load` 那一行：编译器用它了吗？

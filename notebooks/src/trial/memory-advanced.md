# 3-5 访存进阶：向量化与 bank 冲突（实验室）

<!-- lab:header -->

## 准备

这一关量三件事：一条指令读几个字节，LDS 的 bank 冲突，怎样用 padding 和 swizzle 去掉冲突；挑战是矩阵转置。HIP 版自己写向量类型和 LDS 的排布，Triton 版看编译器替你做了哪些。先跑一键检查，再打一张 GPU 卡片。

```python
import torch
import hello_gpu as hg

torch.manual_seed(0)
env = hg.check_env()
card = hg.device_card()
simds = 2 * card["cus"]  # 这张卡的 SIMD 数：每个 CU 两条
```

```python route=triton
import triton
import triton.language as tl
```

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 gfx 架构决定汇编里的指令名：RX 9070 XT 是 gfx1201（RDNA4），这一关按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）写。

## 动手

三段：先看一条指令读几个字节、地址不对齐时会怎样；再看 LDS 的 bank 冲突，先用模型算，HIP 版再在真卡上量；最后用 padding 和 swizzle 把冲突去掉。bank 冲突为什么会把一次访问排成好几轮、各种排布长什么样，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/memory-advanced/)。

### 一次读几个数

还是 vector add。读显存的指令名里写着宽度：`global_load_b32`（Triton 版多是 `buffer_load_b32`）一条给每个 lane 读 4 字节，`_b128` 一条读 16 字节。[3-2](https://datawhalechina.github.io/hello-gpu/trial/read-isa/) 数过「同时在路上的读」：派的 wave 少时，每个 lane 一圈读得越多，等数据的时间藏得越好。

- HIP 版：`add_loop` 一圈读一个 float；`add4` 用向量类型 `float4`，一圈读 4 个 float，一条指令 16 字节，凑不满 4 个的尾巴一个一个算。
- Triton 版：`add_loop` 一个 program 只有一个 wave，一圈算 `BLOCK` 个数；`BLOCK` 是 128 时每个 lane 一圈拿 4 个挨着的数。一条指令读几个字节，由编译器定。

```hip route=hip
__global__ void add_loop(const float* a, const float* b, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = a[i] + b[i];  // 一圈一个 float
}
```

```hip route=hip
__global__ void add4(const float* a, const float* b, float* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; 4 * i < n; i += gridDim.x * blockDim.x) {
        if (4 * i + 3 < n) {  // 第 i 个 float4：元素 4i 到 4i + 3
            float4 x = reinterpret_cast<const float4*>(a)[i], y = reinterpret_cast<const float4*>(b)[i];
            reinterpret_cast<float4*>(out)[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        } else {
            for (int k = 4 * i; k < n; ++k) out[k] = a[k] + b[k];  // 最后凑不满 4 个的，一个一个算
        }
    }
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

def add_loop(a, b, out, programs, BLOCK=128):  # 一个 program 一个 wave；返回编好的 kernel
    return add_loop_kernel[(programs,)](a, b, out, a.numel(), BLOCK=BLOCK, num_warps=1)
```

这一段用这组数据：$2^{24}$ 个元素。`shifted` 把同样的数搬到错开 4 字节的地址上：PyTorch 分配的显存起点是 16 的倍数，后移一个 float，地址除以 16 余 4。

```python
n = 1 << 24
x = torch.randn(n, device="cuda")
y = torch.randn_like(x)
out = torch.empty_like(x)

def shifted(t):  # 同样的数，放在比 16 的倍数多 4 字节的地址上
    return torch.empty(t.numel() + 1, device=t.device)[1:].copy_(t)

xs, ys, outs = shifted(x), shifted(y), shifted(out)
print("地址除以 16 的余数：", x.data_ptr() % 16, xs.data_ptr() % 16)
```

`hg.widths` 读 kernel 编成的汇编（同 3-2 的 `hg.isa`），列出读写显存、读写 LDS 的指令：每条给每个 lane 几个字节、汇编里写了几条，最后一列是每个 lane 同时在路上的读。

```python route=hip
widths = hg.widths({"add_loop": add_loop, "add4": add4})
```

```python route=triton
cases = {"对齐": (x, y, out), "地址错开 4 字节": (xs, ys, outs), "长度不是 16 的倍数": (x[:-1], y[:-1], out[:-1])}
widths = hg.widths({name: add_loop(*args, programs=simds) for name, args in cases.items()})
```

看表。

- HIP 版：`add_loop` 读两条、写一条，每条 4 字节。`add4` 的「16 字节 ×2」是一圈读 `a`、`b` 各一个 `float4`，「4 字节 ×2」是尾巴上的；表里数的是汇编里写了几条，尾巴那几条只在最后凑不满 4 个时才执行。在路上的读：`add4` 每个 lane 32 字节，是 `add_loop` 的 4 倍。
- Triton 版：对齐的那一行一条读 16 字节。地址错开 4 字节，或者长度不是 16 的倍数，同一个 kernel 编出来都是 4 字节一条，条数是对齐时的 4 倍。Triton 启动 kernel 时先看实参：张量的地址是 16 的倍数、整数是 16 的倍数，就把这一点记下来再编（Triton 源码 `triton/backends/compiler.py` 里的 `get_tensor_specialization`、`get_int_specialization`）。记下了，编译器才敢一次读 16 字节；长度不是 16 的倍数时，最后一块的掩码可能截在 4 个数中间，只好一个一个读。每个 lane 一圈还是读 16 字节，三行在路上的读一样多。

HIP 版的 `float4` 一次读写 16 字节，地址要是 16 的倍数：C++ 里 `float4` 按 16 字节对齐，把不对齐的地址当 `float4` 读写是未定义行为，编译器照对齐来编。所以调用前先查地址：三个都是 16 的倍数才用 `add4`，否则退回 `add_loop`。PyTorch 自己的向量化 kernel 也是启动前先查对齐（ATen 的 `can_vectorize_up_to`）。

```python route=hip
def add(a, b, out, **launch):  # 三个地址都是 16 的倍数，才能当 float4 读写
    aligned = all(t.data_ptr() % 16 == 0 for t in (a, b, out))
    return (add4 if aligned else add_loop)(a, b, out=out, **launch)
```

计时。前三行每条 SIMD 只派一个 wave（同 3-2 的 few）：一个 wave 等数据时，那条 SIMD 上没有别的 wave 来填空；后两行派满。

```python route=hip
few = {"block": card["wave"], "grid_limit": simds}  # 一组一个 wave，组数等于 SIMD 数
reads = hg.compare({"add_loop": lambda: add_loop(x, y, out=out, **few),
                    "add4": lambda: add4(x, y, out=out, **few),
                    "add（错开 4 字节）": lambda: add(xs, ys, outs, **few),
                    "add_loop（派满）": lambda: add_loop(x, y, out=out),
                    "add4（派满）": lambda: add4(x, y, out=out, grid_limit=n // 4 // 256)},  # 一个线程一个 float4
                   bytes_moved=12 * n)  # 每个元素读 4 + 4 字节，写 4 字节
```

```python route=triton
full = triton.cdiv(n, 128)  # 派满：一个 program 只算一圈
reads = hg.compare({"对齐": lambda: add_loop(*cases["对齐"], simds),
                    "地址错开 4 字节": lambda: add_loop(*cases["地址错开 4 字节"], simds),
                    "长度不是 16 的倍数": lambda: add_loop(*cases["长度不是 16 的倍数"], simds),
                    "对齐（派满）": lambda: add_loop(*cases["对齐"], full),
                    "地址错开（派满）": lambda: add_loop(*cases["地址错开 4 字节"], full)},
                   bytes_moved=12 * n)  # 每个元素读 4 + 4 字节，写 4 字节
```

看「相对」那一列：基线是第一行，倍数是 $\text{基线的耗时} \,/\, \text{这一行的耗时}$，大于 1 是比基线快。

- HIP 版：每条 SIMD 一个 wave 时，`add4` 比 `add_loop` 快：一圈读 4 个，在路上的读是 4 倍（[3-2](https://datawhalechina.github.io/hello-gpu/trial/read-isa/) 的挑战就是这么做的）。错开 4 字节的退回了 `add_loop`，和它一样慢。派满的两行差多少？wave 多了，一个 wave 等数据时别的 wave 接着发读，一条读几个字节就没那么要紧。
- Triton 版：错开 4 字节、长度不是 16 的倍数的两行，在路上的读和对齐的一样多，差的只是指令条数。慢了多少，就是多发的读写指令的代价；差不多一样快，说明这里卡在等数据上。派满的两行同理。

### bank 冲突

LDS 按 bank 组织。RDNA4 一个 WGP 的 LDS 有 64 个 bank，每个 bank 一次读写一个 4 字节的字（ISA 1.2.2.1 节）；第 $w$ 个字放在第 $w \bmod 64$ 个 bank，64 个 bank 又分成两组，每组 32 个归一个 CU（ISA 12.1 节）。一个 wave 的一条 LDS 指令里，几个 lane 要同一个 bank 的不同字，硬件就把它们排成先后几轮，这就是 bank 冲突（ISA 第 12 章开头、12.5 节）。

一个 wave 的一条指令一次能用几个 bank，手册没写。AMD 的 [RDNA 性能指南](https://gpuopen.com/learn/rdna-performance-guide/)按 32 个讲；AMD 的性能分析工具 rocprof-compute 给 gfx1201 写的也是每个 CU 32 个（[`soc_gfx1201.py`](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-compute/src/rocprof_compute_soc/soc_gfx1201.py) 里的 `lds_banks_per_cu`）。`hg.banks` 两种都算：一个 wave 的 32 个 lane 同一步各要一个字，按 32 个和 64 个 bank 各排几轮。下面每种访问方式写一个步长：相邻两个 lane 要的字隔几个。

```python
model = hg.banks({f"隔 {p} 个": p for p in (1, 2, 32, 33)})
```

看表和图。图上一行是一种访问方式，一格是一个 bank（按 32 个算），颜色是这一步有几个 lane 要它：绿的一个，越红越多。隔 1 个：32 个 lane 落在 32 个 bank，一轮。隔 32 个：按 32 个 bank 算，32 个 lane 全落在第 0 个 bank，排 32 轮；按 64 个算，落在第 0 和第 32 个，16 轮。隔 33 个又是一轮。隔 2 个时两个模型不一样：按 32 个 bank，lane 0 和 lane 16 撞在一起，2 轮；按 64 个 bank，一轮。

HIP 版在真卡上量。`columns` 先把一块 32 行的 tile 原样放进 LDS（`x` 是 32 × cols 的一块，一行 cols 个数），再让每个 lane 读一行：同一步 32 个 lane 读同一列、32 个不同的行，相邻两行隔 cols 个数。每个 lane 读 256 次 LDS，耗时主要看一次读要排几轮。一组 128 个线程，4 个 wave 各放一份 tile。

Triton 版不能直接读写 LDS：`tl.load`、`tl.store` 读写的是显存，要不要经过 LDS、怎么排，由编译器定。这一段只用模型算，下面看编译器什么时候用 LDS。

```hip route=hip columns --entry columns --preset thread_out_f32
constexpr int SWIZZLE = 0;  // 1：第 r 行第 col 列改到 col ^ r 去读（下一段用）
__global__ void columns(const float* x, float* out, int rows, int cols) {  // x：32 行的一块，一行 cols 个数
    __shared__ float tile[4][32 * 64];  // 一组 4 个 wave，各放一份（cols 不超过 64）
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int k = lane; k < rows * cols; k += 32) tile[w][k] = x[k];  // 原样放：第 r 行从 r * cols 开始
    __syncthreads();
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j)
        for (int c = 0; c < 32; ++c) {  // 同一步：32 个 lane 读同一列的 32 个不同的行
            int r = (lane + j) % 32, col = (c + blockIdx.x) % 32;  // 起点跟着组号转，见下文
            sum += tile[w][r * cols + (SWIZZLE ? col ^ r : col)];
        }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
```

有两处写法是为了量得准。行号从 `lane + j` 开始转，每个 lane 每次读的都是没读过的格子，编译器省不掉哪一次读；列号的起点跟着组号转，编译器不知道相邻两次读的地址挨着，就不会把它们并成一条 `ds_load_2addr_b32`（一条读两个字）。`hg.widths(columns)` 能看到读 LDS 的指令都是 4 字节一条。

```python route=hip
pitches = {f"隔 {p} 个": p for p in (32, 33, 34, 36, 40, 48, 64)}  # 一行几个数，就是同一步相邻两个 lane 隔几个
tiles = {name: torch.randn(32, p, device="cuda") for name, p in pitches.items()}
reads = hg.compare({name: columns.prepare(tile, out=out, block=128) for name, tile in tiles.items()})
sweep = hg.banks(pitches, measured=reads)
```

```python route=triton
@triton.jit
def transpose_kernel(x_ptr, out_ptr, rows, cols, BM: tl.constexpr, BN: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)  # 这一块的 BM 行
    c = tl.program_id(1) * BN + tl.arange(0, BN)  # 这一块的 BN 列
    mask = (r[:, None] < rows) & (c[None, :] < cols)
    tile = tl.load(x_ptr + r[:, None] * cols + c[None, :], mask=mask)  # x 的一行在显存里挨着
    tl.store(out_ptr + c[None, :] * rows + r[:, None], tile, mask=mask)  # out 的一行是 x 的一列

def transpose(x, out, BM=32, BN=32, num_warps=4):  # out = x 的转置；返回编好的 kernel
    rows, cols = x.shape
    grid = (triton.cdiv(rows, BM), triton.cdiv(cols, BN))
    return transpose_kernel[grid](x, out, rows, cols, BM=BM, BN=BN, num_warps=num_warps)
```

```python route=triton
m = torch.randn(1024, 1024, device="cuda")
mt = torch.empty_like(m)
uses = hg.widths({"add_loop": add_loop(x, y, out, simds), "转置 32 × 32": transpose(m, mt)})
```

HIP 版看表和右边的图：模型的倍数（两种 bank 数）和实测比最快的慢几倍并排。实测的倍数比轮数小：除了读 LDS，还有发指令、算地址的时间。看几行的先后：隔 33 个最快，隔 32 个、64 个最慢。隔 34 个那一行最要紧：它和隔 33 个一样快，说明一个 wave 一次能用 64 个 bank；慢一截，就是 32 个。

Triton 版看表：`add_loop` 不用 LDS。转置那一行多了读写 LDS 的指令，每组 4096 字节，正好 32 × 32 个 float。`tl.load` 按 `x` 的行读进来，每个线程拿一行里挨着的几个数；`tl.store` 要按 `out` 的行写，每个线程得拿 `x` 一列里挨着的几个数。两种拿法不一样，编译器就借 LDS 换一遍（TTGIR 里的 `ttg.convert_layout`，`isa.stages` 能看到两种布局）。换过以后，读写显存都是 16 字节一条。

### padding 与 swizzle

去掉冲突的两种办法，改的都是 tile 在 LDS 里怎么放。padding：每行后面空一个字，一行占 33 个字，按列读时相邻两行错开一个 bank；代价是多用一点 LDS。swizzle：一行还是 32 个字，第 $r$ 行第 $c$ 列放到第 $c \oplus r$ 列（异或），同一列的 32 个数换到了 32 个不同的 bank，不多用 LDS。AMD 的 Composable Kernel 文档讲了这两种做法（[LDS bank conflicts](https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/lds_bank_conflicts.html)，它把 swizzle 叫作 XOR preshuffle）。

`hg.banks(tile=...)` 看一块 32 × 32 的 tile：每种排布写成 `lambda r, c: 第几个字`，算两行：按行写（同一步 32 个 lane 写一行的 32 列）和按列读（同一步 32 个 lane 读一列的 32 行）。

```python
layouts = {"不留空": lambda r, c: 32 * r + c, "每行多留一个": lambda r, c: 33 * r + c,
           "swizzle": lambda r, c: 32 * r + (c ^ r)}  # 第 r 行第 c 列放在第几个字
plan = hg.banks(tile=layouts)
```

看表。不留空：按行写一轮，按列读 32 轮（按 64 个 bank 算 16 轮）。每行多留一个、swizzle：两个方向都是一轮。最后一列是用到的 LDS：每行多留一个多用 3%，swizzle 不多用。

HIP 版量一遍：每行多留一个就是动手第二段「隔 33 个」的那块 tile；swizzle 用 `hg.variant` 把 `SWIZZLE` 换成 1，再编一份（[3-4](https://datawhalechina.github.io/hello-gpu/trial/occupancy/) 用过）。

```python route=hip
xor = hg.variant(columns, SWIZZLE=1)  # 同一个 kernel，第 col 列改到 col ^ r 去读
fixes = hg.compare({"不留空 · 按列读": columns.prepare(tiles["隔 32 个"], out=out, block=128),
                    "每行多留一个 · 按列读": columns.prepare(tiles["隔 33 个"], out=out, block=128),
                    "swizzle · 按列读": xor.prepare(tiles["隔 32 个"], out=out, block=128)})
plan = hg.banks(tile=layouts, measured=fixes)
```

```python route=triton
swizzled = hg.isa(transpose(m, mt), listing=False)
store = swizzled.line("tl.store")
```

HIP 版看「比最快的慢」那一列：每行多留一个和 swizzle 应该差不多快，不留空慢得多。`columns` 只按列读，tile 原样放：把第 `col` 列改到第 `col ^ r` 列去读，和把第 $r$ 行第 $c$ 列存到第 $c \oplus r$ 列、再照着读是一回事，这一行的 32 个数还是全读一遍。挑战的转置要写也要读，两边得按同一个规则换。

Triton 版看 `tl.store` 那一行编出的指令：先 `ds_store` 把读进来的数写进 LDS，`s_barrier_signal`、`s_barrier_wait` 等整组写完，再 `ds_load` 按写出去要的拿法读回来，最后 `buffer_store` 写显存。算 LDS 地址的指令里有 `v_xor_b32`（异或），LDS 又正好 4096 字节、一个字都没多用：编译器排的是 swizzle。这个排布 Triton 不让你改；你能改的是块的形状和 `num_warps`，挑战里试。

## 挑战

矩阵转置：`out` 的第 $j$ 行第 $i$ 列等于 `x` 的第 $i$ 行第 $j$ 列。读一遍、写一遍，搬的数据和拷贝一样多；难在读和写只有一边挨着：按 `x` 的行读，写到 `out` 里就隔着一整行。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/memory-advanced/)的任务卡上，比的是同一张卡上拷贝同样多数据（`copy_`）的速度：一个大矩阵，一个小矩阵。

### 直接转置

两个方阵，转置以后形状不变。大的 8192 × 8192，读写一共 512 MiB；小的 2048 × 2048，读写一共 32 MiB，比 RX 9070 XT 的 Infinity Cache（64 MB）小。反复计时时，小矩阵可能一直留在缓存里，显存不再是瓶颈，这时 LDS 的冲突就藏不住了。

```python
big_x, small_x = torch.randn(8192, 8192, device="cuda"), torch.randn(2048, 2048, device="cuda")
big_out, small_out = torch.empty_like(big_x), torch.empty_like(small_x)  # 转置的结果
big_copy, small_copy = torch.empty_like(big_x), torch.empty_like(small_x)  # 拷贝的目的地
```

HIP 版的 `naive` 一组 256 个线程搬一块 32 × 32：8 行 × 32 列的线程，每个线程搬 4 个数，转着圈搬完所有的块。读 `x` 时，同一步 32 个 lane 读一行里挨着的 32 个数；写 `out` 时，它们写在 `out` 的 32 行上，隔着 rows 个数。`tiles` 算一共几块，一组一块，组数就是块数。

Triton 版的 `naive` 用上面的 `transpose`，块是 1 × 1024：一个 program 读 `x` 一行里挨着的 1024 个数，写到 `out` 的 1024 行上。

```hip route=hip naive --entry naive --preset thread_out_f32
__global__ void naive(const float* x, float* out, int rows, int cols) {  // out = x 的转置：cols 行、rows 列
    int tiles_c = (cols + 31) / 32, tiles = tiles_c * ((rows + 31) / 32);
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {  // 一组 256 个线程搬一块 32 × 32
        int r0 = t / tiles_c * 32, c0 = t % tiles_c * 32;  // 这一块从 x 的第 r0 行、第 c0 列开始
        int tx = threadIdx.x % 32, ty = threadIdx.x / 32;  // 8 行 × 32 列的线程，每个线程搬 4 个数
        for (int k = ty; k < 32; k += 8)
            if (r0 + k < rows && c0 + tx < cols)  // 读 x 的一行是挨着的，写 out 却隔着 rows 个数
                out[(c0 + tx) * rows + r0 + k] = x[(r0 + k) * cols + c0 + tx];
    }
}
```

```python route=hip
def tiles(m):  # m 一共几块 32 × 32：一组搬一块
    return ((m.shape[0] + 31) // 32) * ((m.shape[1] + 31) // 32)

big = hg.compare({"copy": lambda: big_copy.copy_(big_x),
                  "naive": lambda: naive(big_x, out=big_out, grid_limit=tiles(big_x))}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x),
                    "naive": lambda: naive(small_x, out=small_out, grid_limit=tiles(small_x))},
                   bytes_moved=8 * small_x.numel())
```

```python route=triton
def naive(x, out):  # 一块是 1 × 1024：读挨着，写隔着 rows 个数
    return transpose(x, out, BM=1, BN=1024)

big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "naive": lambda: naive(big_x, big_out)},
                 bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x), "naive": lambda: naive(small_x, small_out)},
                   bytes_moved=8 * small_x.numel())
```

看两张表的「相对 copy」那一列（$\text{copy 的耗时} \,/\, \text{这一行的耗时}$）：naive 比 1 小得多。读写的字节和 copy 一样多，慢在写：一条写指令的 32 个 lane 写到 32 个隔得很远的地方，显存按整块搬，这一条在每一块里只写 4 个字节（[1-8](https://datawhalechina.github.io/hello-gpu/novice/coalescing/) 的合并访存）。再比两张表里 copy 的带宽：小矩阵的高得多，就说明它的数据在缓存里。

### 改 mine

HIP 版改 `mine` 里标了 TODO 的地方：经过 LDS 转置。加一块 `__shared__` 的 tile；先让同一步的 32 个 lane 按行把 `x` 的一块读进 tile，`__syncthreads()` 等整组放好；再按列从 tile 里读、按行写进 `out`：同一步的 32 个 lane 写 `out` 一行里挨着的 32 个数；写完再 `__syncthreads()`，下一圈才能覆盖 tile。按列读 tile 就是动手第二段的「隔 32 个」，用动手第三段的 padding 或 swizzle 排。大矩阵还不够快时，再改块的顺序，见下面「拿证据」。

Triton 版改 `mine` 的块形状（BM、BN）和 `num_warps`，让读和写都挨着；LDS 怎么排，编译器替你定。BM、BN 都要是 2 的幂，可以不一样大。

```hip route=hip mine --entry mine --preset thread_out_f32
__global__ void mine(const float* x, float* out, int rows, int cols) {
    // TODO：经过 LDS 转置。加一块 __shared__ 的 tile（排布避开 bank 冲突），先按行把这一块读进 tile，
    // __syncthreads()，再按列从 tile 读、按行写进 out（同一步相邻的 lane 写 out 里相邻的数），写完再同步一次
    int tiles_c = (cols + 31) / 32, tiles = tiles_c * ((rows + 31) / 32);
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        int r0 = t / tiles_c * 32, c0 = t % tiles_c * 32;
        int tx = threadIdx.x % 32, ty = threadIdx.x / 32;
        for (int k = ty; k < 32; k += 8)
            if (r0 + k < rows && c0 + tx < cols)
                out[(c0 + tx) * rows + r0 + k] = x[(r0 + k) * cols + c0 + tx];
    }
}
```

```python route=triton
def mine(x, out):  # TODO：改块形状（BM、BN）和 num_warps，让读和写都挨着
    return transpose(x, out, BM=1, BN=1024, num_warps=4)
```

用七种形状校验：一行的、一列的、比一块还小的、行列都不是 32 的倍数的都有。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
shapes = [(1, 1), (1, 1000), (1000, 3), (33, 65), (999, 1000), (1024, 2048), (2049, 1031)]
checks = hg.check(lambda x, out: mine(x, out=out, grid_limit=tiles(x)), lambda x: x.t().contiguous(), shapes,
                  guard=True)
```

```python route=triton
shapes = [(1, 1), (1, 1000), (1000, 3), (33, 65), (999, 1000), (1024, 2048), (2049, 1031)]
checks = hg.check(lambda x, out: mine(x, out), lambda x: x.t().contiguous(), shapes, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

### 拿证据

★2 看大矩阵：mine 至少有 copy 八成的速度。★3 看小矩阵：至少有 copy 七成的速度。

```python route=hip
big = hg.compare({"copy": lambda: big_copy.copy_(big_x),
                  "naive": lambda: naive(big_x, out=big_out, grid_limit=tiles(big_x)),
                  "mine": lambda: mine(big_x, out=big_out, grid_limit=tiles(big_x))}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x),
                    "naive": lambda: naive(small_x, out=small_out, grid_limit=tiles(small_x)),
                    "mine": lambda: mine(small_x, out=small_out, grid_limit=tiles(small_x))},
                   bytes_moved=8 * small_x.numel())
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

```python route=triton
big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "naive": lambda: naive(big_x, big_out),
                  "mine": lambda: mine(big_x, big_out)}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x), "naive": lambda: naive(small_x, small_out),
                    "mine": lambda: mine(small_x, small_out)}, bytes_moved=8 * small_x.numel())
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

看两张表里 mine 那一行的「相对 copy」：大矩阵的不小于 0.8，才有 ★2；小矩阵的不小于 0.7，才有 ★3。

大矩阵够了、小矩阵不够，多半是 LDS 里还有冲突：数据在显存里时，冲突的那几轮藏在等显存的时间里；数据在缓存里，就藏不住了。HIP 版用 `hg.widths(mine)` 看一组用了多少 LDS（每行多留一个是 4224 字节，swizzle 是 4096），再对着 `hg.banks` 想想按列读的那一步排了几轮。Triton 版多换几种块形状和 `num_warps`，用 `hg.widths(mine(small_x, small_out))` 看读写显存是不是都 16 字节一条。

小矩阵够了、大矩阵不够，看同时在跑的那些组。块一行一行地排时，挨着的几组搬的是 `x` 的同一个块行，写的是 `out` 里同样的 32 列：这些地址每个隔 32 KiB（一行 8192 个数），低位都一样。显存分成几个通道，地址按一小段一小段轮流放进各个通道，低位一样的地址可能挤在同几个通道上；参考机器上的实测看关卡页的挑战。

HIP 版把块斜着排（对角顺序）：第 `t` 块放在第 `t % tiles_r` 个块行、第 `(t / tiles_r + t % tiles_r) % tiles_c` 个块列（`tiles_r` 是一共几个块行），挨着的几组就写在 `out` 不同的列上。Triton 版改不了块的顺序：program_id(0) 挨着的几个 program 读的是 `x` 里同样的几列。把块改得又扁又宽（`BM` 小、`BN` 大，例如 32 × 512），每个 program 每行读的一段更长，再比一比。

## 交成绩

<!-- lab:submit -->

## 练习

1. 地址不对齐时，能不能救回 16 字节一条？HIP 版：`xs`、`ys`、`outs` 三个地址错开得一样多，先用 `add_loop` 算前 3 个元素，剩下的地址就都是 16 的倍数了，交给 `add4`。改一改 `add`，按动手第一段的写法计时。Triton 版：长度不是 16 的倍数时，前 `n // 16 * 16` 个元素启动一次，剩下不到 16 个再启动一次，先用 `hg.widths` 看前一次是不是又 16 字节一条了，再计时。
2. padding 留几个才够？用 `hg.banks` 算一行 33、34、36、40、48 个字时按列读要几轮（32 个 bank）。找找规律：隔 $p$ 个字时的轮数，和 $p$、32 的最大公约数有什么关系？HIP 版再对照动手第二段的实测。swizzle 也有别的写法，例如第 $r$ 行第 $c$ 列放到第 $c \oplus (r \bmod 8)$ 列：用 `hg.banks(tile=...)` 算它按列读几轮。
3. LDS 用多了，一个 WGP 住的组就少了（[3-4](https://datawhalechina.github.io/hello-gpu/trial/occupancy/)）。HIP 版：`hg.occupancy(mine)` 看 LDS 那一项卡不卡占用率；tile 换成 64 × 65 再看。Triton 版：`hg.occupancy(transpose(small_x, small_out, BM=128, BN=128, num_warps=8))`，这样一组要多少 LDS、一条 SIMD 住几个 wave？再用拿证据那个单元比一比 32 × 32、64 × 64、128 × 128 的速度。

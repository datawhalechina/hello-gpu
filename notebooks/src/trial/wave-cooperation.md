# 3-6 wave 内协作：跨 lane 操作（实验室）

<!-- lab:header -->

## 准备

这一关看一个 wave 里的 lane 怎样不经过 LDS 直接换数：先看几种换法各编成哪条指令，再量 LDS 归约和 wave 内归约差多少，最后写前缀和；挑战是一行很长的前缀和。HIP 版自己调用 shuffle 和 DPP，Triton 版写 `tl.reduce`、`tl.associative_scan`，再到汇编里找编译器用了哪条跨 lane 的指令。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。这一关的 kernel 都按一个 wave 32 个 lane 写，卡片上的 wave 大小应该是 32。指令名按 [RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)（下文简称 ISA）。

## 动手

三段：先看一个 lane 怎样拿到别的 lane 的数，各种换法编成哪条指令；再把同一组数分别经 LDS 和在 wave 内合成一个，量差多少；最后写前缀和。lane 之间怎样换数、DPP 为什么只在 16 个 lane 里取，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/wave-cooperation/)。

### 谁拿到谁的数

一个 wave 的 32 个 lane 各有各的 VGPR。要拿别的 lane 的数，有这几种指令（ISA 7.9 节有一张总表）：

- `ds_bpermute_b32`：借 LDS 的硬件按下标换，哪两个 lane 都行。它不往 LDS 里存，也不占 LDS；可它是 LDS 指令，要用 `s_wait_dscnt` 等结果回来（ISA 12.5.2 节）。
- DPP：加在运算指令上的修饰，第一个源操作数从别的 lane 取，取数和运算是同一条指令。它只在一行 16 个 lane 里取，lane 0–15、16–31 各是一行：`row_shr:k` 取同一行往前第 $k$ 个，`row_xmask:k` 取同一行的 `lane ^ k`（ISA 7.9.1 节）。
- `v_permlanex16_b32`：到另一行去取（ISA 7.9 节）。
- `v_readlane_b32`：把一个 lane 的数读进 SGPR，整个 wave 共用这一份（ISA 7.2 节）。

HIP 版：`__shfl_xor`、`__shfl_up`、`__shfl` 编出来都是 `ds_bpermute_b32`（ROCm 的 `hip/amd_detail/amd_warp_functions.h`）。DPP 用 `__builtin_amdgcn_update_dpp(old, src, dpp_ctrl, row_mask, bank_mask, bound_ctrl)`，`dpp_ctrl` 按 ISA 7.9.1 节的编码写：`row_shr:k` 是 0x110 + $k$，`row_xmask:k` 是 0x160 + $k$。取不到的 lane 在 `bound_ctrl` 是 false 时不写，结果是 `old`。`__builtin_amdgcn_permlanex16`、`__builtin_amdgcn_readlane` 只收整数：传 float 会先把值转成整数（1.5 变成 1），不是按位搬。

Triton 版没有直接的 shuffle。`tl.gather(v, index, 0)` 按下标取：一个 program 只有一个 wave 时，编译器在 wave 里换。

每个 lane 先拿出自己的编号（`x` 是 0 到 31），换完拿到几，就是从哪个 lane 来的。HIP 版派 7 组，第 $g$ 组用第 $g$ 种换法；Triton 版一个 program 四种都做。

```hip route=hip exchange --entry exchange --preset thread_out_f32
__global__ void exchange(const float* x, float* out, int rows, int cols) {  // 一组一个 wave，第 g 组用第 g 种换法
    int lane = threadIdx.x, v = x[lane];  // x 是 0 到 31：每个 lane 拿出自己的编号
    int got[] = {__shfl_xor(v, 1),  // 拿 lane ^ 1 的
                 __shfl_up(v, 1),  // 拿 lane - 1 的；lane 0 往前没有，拿自己的
                 __shfl(v, 0),  // 都拿 lane 0 的
                 __builtin_amdgcn_update_dpp(-1, v, 0x111, 0xf, 0xf, false),  // DPP row_shr:1；取不到的留下 -1
                 __builtin_amdgcn_update_dpp(-1, v, 0x161, 0xf, 0xf, false),  // DPP row_xmask:1：同一行的 lane ^ 1
                 int(__builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false)),  // 另一行的同一位置
                 __builtin_amdgcn_readlane(v, 15)};  // 都拿 lane 15 的：先读进 SGPR
    out[blockIdx.x * 32 + lane] = got[blockIdx.x];
}
```

```python route=hip
names = ["__shfl_xor(v, 1)", "__shfl_up(v, 1)", "__shfl(v, 0)", "DPP row_shr:1", "DPP row_xmask:1", "permlanex16",
         "readlane(v, 15)"]
x = torch.arange(32.0, device="cuda")  # 每个 lane 的编号
got = exchange(x, out=torch.empty(len(names), 32, device="cuda"), block=32)  # out 有几行就派几组
lanes = hg.lanes(dict(zip(names, got)))
```

```python route=triton
@triton.jit
def exchange_kernel(x_ptr, out_ptr):  # 一个 program 一个 wave（num_warps=1）
    lane = tl.arange(0, 32)
    v = tl.load(x_ptr + lane)  # x 是 0 到 31：每个 lane 拿出自己的编号
    tl.store(out_ptr + lane, tl.gather(v, lane ^ 1, 0))  # 拿 lane ^ 1 的
    tl.store(out_ptr + 32 + lane, tl.gather(v, tl.maximum(lane - 1, 0), 0))  # 拿 lane - 1 的；lane 0 拿自己的
    tl.store(out_ptr + 64 + lane, tl.gather(v, lane * 0, 0))  # 都拿 lane 0 的
    tl.store(out_ptr + 96 + lane, tl.gather(v, lane ^ 16, 0))  # 另一行（隔 16 个 lane）的同一位置

def exchange(x, out):  # 返回编好的 kernel
    return exchange_kernel[(1,)](x, out, num_warps=1)
```

```python route=triton
names = ["lane ^ 1", "lane - 1", "lane 0", "lane ^ 16"]
x = torch.arange(32.0, device="cuda")  # 每个 lane 的编号
got = torch.empty(len(names), 32, device="cuda")
compiled = exchange(x, got)
lanes = hg.lanes(dict(zip(names, got)))
```

看表和图：一种换法一行，格子里写拿到的是哪个 lane 的数；表下面那行字写着每种换法有几个 lane 从另一行拿到数。

- HIP 版：三种 `__shfl` 哪个 lane 都拿得到，也能跨行：`__shfl_up` 的 lane 16 拿到 lane 15 的，`__shfl(v, 0)` 的第二行拿到 lane 0 的。DPP `row_shr:1` 的 lane 0 和 lane 16 是 –：它们是一行的开头，往前第 1 个不在这一行里；DPP 不跨行，这两个 lane 不写，留着 `old` 的 -1。`row_xmask:1` 和 `__shfl_xor(v, 1)` 拿到的一样。`permlanex16` 的 32 个 lane 全从另一行拿。
- Triton 版：四种都拿到了；lane ^ 16 那一种，32 个 lane 全从另一行拿。

再看它们各编成了哪条指令。`hg.exchanges` 读 kernel 编成的汇编（同 [3-2](https://datawhalechina.github.io/hello-gpu/trial/read-isa/) 的 `hg.isa`），数 lane 之间换数的几类指令，再按源码一行一行列出来。

```python route=hip
moves = hg.exchanges(exchange)
```

```python route=triton
moves = hg.exchanges(compiled)
```

看按源码一行一行的那张表。

- HIP 版：三个 `__shfl` 各编成一条 `ds_bpermute_b32`，最后写回 `out` 那一行有一条 `s_wait_dscnt`，一起等它们回来；两个 DPP 是 `v_mov_b32_dpp`，后面写着 `row_shr:1`、`row_xmask:1`；最后两行是 `v_permlanex16_b32` 和 `v_readlane_b32`，都不用等 LDS。
- Triton 版：按下标取的 lane ^ 1、lane - 1、lane ^ 16 各是一条 `ds_bpermute_b32`。都拿 lane 0 的那一种，编译器换成了 `v_readlane_b32`：下标在整个 wave 里都一样，读一个 lane 就够。Triton 3.8.0 的 AMD 后端里，按下标取、往前取都用 `ds_bpermute`（[`Utility.cpp`](https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp) 的 `shuffleCommonImpl`）。

### 归约：LDS 还是 wave 内

把一组数合成一个，2-8 用过两种办法：数放进 LDS，半距树每轮 `__syncthreads()`（2-8 的练习 3）；wave 内直接换寄存器（2-8 的 `block_sum`）。2-8 的归约每组先从显存读数，合的那几步夹在等显存的时间里，看不清它本身多慢。这一段让数留在寄存器里：每组只读一次，再合 64 次，每次先给每个数加上 `r`（第几次），编译器就不能把 64 次并成一次。

- HIP 版：一组一个 wave，三种写法。`lds_tree`：数放进 LDS，半距树 5 轮，每轮 `__syncthreads()`。`wave_shfl`：`__shfl_xor` 蝶形交换 5 步，每个 lane 都拿到 32 个数的和。`wave_dpp`：前 4 步换成 DPP 的 `row_xmask:8、4、2、1`，在一行 16 个 lane 里换；最后一步跨行，用 `v_permlanex16_b32` 拿另一行的和。
- Triton 版：一个 program 合 256 个数，用 `tl.reduce` 配上自己写的 `add`（和 `tl.sum` 一样），派 1、2、4、8 个 wave。1 个 wave 时每个 lane 先在寄存器里加 8 个数，再在 wave 里合；8 个 wave 时每个 lane 一个数，每个 wave 合完，8 个和经过 LDS 再合。

```hip route=hip lds_tree --preset reduce_f32 --entry lds_tree
__global__ void lds_tree(const float* x, float* out, int n) {  // n 是 32 的整数倍：每个线程正好一个数，不查越界
    extern __shared__ float lds[];  // reduce_f32：每组 blockDim.x 个 float
    float v = x[blockIdx.x * blockDim.x + threadIdx.x], total = 0.0f;
    for (int r = 0; r < 64; ++r) {  // 同一组数，每次加上 r 再合一遍：合 64 次
        lds[threadIdx.x] = v + r;
        for (int s = 16; s > 0; s /= 2) {  // 半距树：前一半加上后一半，5 轮
            __syncthreads();  // 等上一轮都写好
            if (threadIdx.x < s) lds[threadIdx.x] += lds[threadIdx.x + s];
        }
        __syncthreads();
        if (threadIdx.x == 0) total += lds[0];  // 只有线程 0 读：下一次先改写 lds[0] 的也是它自己
    }
    if (threadIdx.x == 0) out[blockIdx.x] = total;
}
```

```hip route=hip wave_shfl --preset reduce_f32 --entry wave_shfl
__global__ void wave_shfl(const float* x, float* out, int n) {  // n 是 32 的整数倍
    float v = x[blockIdx.x * blockDim.x + threadIdx.x], total = 0.0f;
    for (int r = 0; r < 64; ++r) {
        float s = v + r;
        for (int d = 16; d > 0; d /= 2) s += __shfl_xor(s, d);  // 蝶形：和 lane ^ d 交换，5 步后每个 lane 都是 32 个数的和
        total += s;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = total;
}
```

```hip route=hip wave_dpp --preset reduce_f32 --entry wave_dpp
constexpr int ROW_XMASK = 0x160;  // DPP 的 row_xmask:k 写作 0x160 + k：拿同一行（16 个 lane）里 lane ^ k 的
__global__ void wave_dpp(const float* x, float* out, int n) {  // n 是 32 的整数倍
    float v = x[blockIdx.x * blockDim.x + threadIdx.x], total = 0.0f;
    for (int r = 0; r < 64; ++r) {
        float s = v + r;
        s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_XMASK + 8, 0xf, 0xf, false);  // 取数和加法是同一条指令
        s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_XMASK + 4, 0xf, 0xf, false);
        s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_XMASK + 2, 0xf, 0xf, false);
        s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_XMASK + 1, 0xf, 0xf, false);  // 一行 16 个 lane 都是这一行的和
        int bits = __float_as_int(s);  // permlanex16 只收整数：按位传过去，再按位变回 float
        total += s + __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xfedcba98, false, false));
    }
    if (threadIdx.x == 0) out[blockIdx.x] = total;
}
```

```python route=triton
@triton.jit
def add(a, b):  # 两个数怎么合成一个：tl.reduce、tl.associative_scan 都按它合
    return a + b

@triton.jit
def sums_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):  # 一个 program 合 BLOCK 个数，合 64 次
    v = tl.load(x_ptr + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK))
    total = 0.0
    for r in range(64):  # 每次先加上 r：编译器不能把 64 次并成一次
        total += tl.reduce(v + r, 0, add)  # 同 tl.sum(v + r)
    tl.store(out_ptr + tl.program_id(0), total)

def sums(x, out, num_warps):  # 一个 program 256 个数；返回编好的 kernel
    return sums_kernel[(x.numel() // 256,)](x, out, BLOCK=256, num_warps=num_warps)
```

数据是 $2^{22}$ 个 -8 到 8 的整数，存成 FP32；个数是 32 和 256 的整数倍，kernel 里不查越界。加到哪一步，和都远小于 $2^{24}$，每一步都没有舍入：几种写法、按什么顺序加，结果都逐位相同。记录本还是 2-8 的 `hg.rounds`：每一轮先算两遍，都和参考答案逐位相同才计时。

```python
n = 1 << 22
x = torch.randint(-8, 9, (n,), device="cuda", dtype=torch.float32)
```

```python route=hip
def fresh():  # 每种写法一份新的输出，先填 NaN：漏写的格子不会碰巧留着别的写法算对的数
    return torch.full((n // 32,), float("nan"), device="cuda")

rounds = hg.rounds(64 * x.view(-1, 32).sum(1) + 32 * sum(range(64)))  # 每组 32 个数：和的 64 倍，加上 32 × (0 + 1 + … + 63)
rounds.add({"LDS 树": lds_tree.prepare(x, out=fresh(), block=32),
            "__shfl_xor": wave_shfl.prepare(x, out=fresh(), block=32),
            "DPP": wave_dpp.prepare(x, out=fresh(), block=32)})
```

```python route=triton
def summed(num_warps):  # 返回无参函数：启动一次，返回结果。每种派法一份新的输出，先填 NaN
    out = torch.full((n // 256,), float("nan"), device="cuda")
    def run():
        sums(x, out, num_warps)
        return out
    return run

rounds = hg.rounds(64 * x.view(-1, 256).sum(1) + 256 * sum(range(64)))  # 每个 program 256 个数
rounds.add({f"{w} 个 wave": summed(w) for w in (1, 2, 4, 8)})
```

看「比第一轮快」那一列：$\text{第一轮的耗时} \,/\, \text{这一轮的耗时}$，大于 1 是比第一轮快。哪种写法最快？下面看它们各编成了什么。

```python route=hip
moves = hg.exchanges({"LDS 树": lds_tree, "__shfl_xor": wave_shfl, "DPP": wave_dpp})
```

```python route=triton
moves = hg.exchanges({f"{w} 个 wave": sums(x, torch.empty(n // 256, device="cuda"), w) for w in (1, 2, 4, 8)})
```

表里的条数是汇编里写了几条。编译器把 64 次的循环展开几份，同一条就写几遍：按源码一行一行的那张表里，指令后面的 ×4 这类数就是这么来的。

- HIP 版：LDS 树每轮都是 写 LDS → `__syncthreads()`（`s_barrier_signal`、`s_barrier_wait`）→ 读 LDS → 加 → 写 LDS，一轮也省不掉。`__shfl_xor` 每步一条 `ds_bpermute_b32`，不用 barrier，可每步都要等它从 LDS 的硬件回来。DPP 一步就是一条 `v_add_f32_dpp`，跨行那一步是 `v_permlanex16_b32`，都不碰 LDS。对着上面的耗时看：快慢的先后和这个对得上吗？
- Triton 版：1 个 wave 时没有读写 LDS 和 barrier，只有 `v_add_f32_dpp`（`row_shr:8、4、2、1`）、`v_permlanex16_b32` 和 `v_readlane_b32`：一行 16 个 lane 往后加，lane 15、31 拿到一行的和；`v_permlanex16_b32` 把另一行的和拿过来，`v_readlane_b32` 读出 lane 31 的（Triton 3.8.0 的 [`TargetInfo::warpReduce`](https://github.com/triton-lang/triton/blob/v3.8.0/third_party/amd/lib/TritonAMDGPUToLLVM/TargetInfo.cpp)）。`v_add_f32_dpp` 记在 `add` 的 `return a + b` 那一行：`tl.reduce` 每一步都按 `add` 合，DPP 取来的数直接进了这条加法。2 个 wave 以上多了读写 LDS 和 barrier：每个 wave 合完，把和放进 LDS，等齐了读回来，几个 wave 的和再用 DPP 的 `row_xmask` 合。派的 wave 越多，每个 lane 在寄存器里先加的数越少，wave 之间要合的越多。

### 前缀和

前缀和（扫描，scan）：第 $i$ 个位置是前 $i + 1$ 个数的和，`torch.cumsum` 算的就是它。一个 wave 里扫 32 个数，常用 Hillis–Steele 的办法：第 $d$ 步（$d = 1$、2、4、8、16）每个 lane 加上往前第 $d$ 个 lane 手里的数，往前没有第 $d$ 个的不加；5 步以后，lane $i$ 手里就是前 $i + 1$ 个数的和。

- HIP 版：`scan_shfl` 用 `__shfl_up` 取往前第 $d$ 个，编出来是 `ds_bpermute_b32`。`scan_dpp` 前 4 步用 DPP 的 `row_shr:1、2、4、8`，两行各扫各的：一行开头往前没有的 lane 取不到，`old` 是 0，加 0。第 5 步跨行：第二行的 16 个 lane 都加上第一行的和，也就是 lane 15 手里的数，用 `v_readlane_b32` 读进 SGPR。
- Triton 版：`tl.associative_scan(v, 0, add)`，和 `tl.cumsum(v, 0)` 一样。一行 128 个数，派 1 个 wave 时每个 lane 拿 4 个挨着的数，先在寄存器里扫，再在 lane 之间扫；派 4 个 wave 时每个 lane 一个数，4 个 wave 各扫各的，再经过 LDS 加上前面几个 wave 的和。

```hip route=hip scan_shfl --preset rows_f32 --entry scan_shfl
__global__ void scan_shfl(const float* x, float* out, int rows, int cols) {  // 一组一个 wave，扫 x 的第 g 行（32 个数）
    int lane = threadIdx.x, i = blockIdx.x * cols + lane;
    float s = lane < cols ? x[i] : 0.0f;
    for (int d = 1; d < 32; d *= 2) {  // 每步加上往前第 d 个 lane 的，5 步
        float t = __shfl_up(s, d);  // lane < d 往前没有，拿到的是自己的，不能加
        if (lane >= d) s += t;
    }
    if (lane < cols) out[i] = s;
}
```

```hip route=hip scan_dpp --preset rows_f32 --entry scan_dpp
constexpr int ROW_SHR = 0x110;  // DPP 的 row_shr:k 写作 0x110 + k：拿同一行往前第 k 个 lane 的
__global__ void scan_dpp(const float* x, float* out, int rows, int cols) {
    int lane = threadIdx.x, i = blockIdx.x * cols + lane;
    float s = lane < cols ? x[i] : 0.0f;
    s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_SHR + 1, 0xf, 0xf, false);  // 一行开头的 lane 往前没有：加 0
    s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_SHR + 2, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_SHR + 4, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0.0f, s, ROW_SHR + 8, 0xf, 0xf, false);  // 两行各扫完了自己的 16 个数
    float first = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(s), 15));  // 第一行的和（lane 15 的），按位读
    if (lane >= 16) s += first;  // 第二行再加上第一行的和
    if (lane < cols) out[i] = s;
}
```

```python route=triton
@triton.jit
def scan_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):  # 一个 program 扫一行：BLOCK 个数
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offsets)
    tl.store(out_ptr + offsets, tl.associative_scan(v, 0, add))  # 同 tl.cumsum(v, 0)

def scan(rows, out, num_warps):  # rows 的每一行扫一遍，一行几个数就是 BLOCK；返回编好的 kernel
    return scan_kernel[(rows.shape[0],)](rows, out, BLOCK=rows.shape[1], num_warps=num_warps)
```

还是那组整数，前 $2^{20}$ 个排成一行一行的；参考答案是 torch 的 `cumsum`，也拿来计时对照。

```python route=hip
rows = x[: 1 << 20].view(-1, 32)  # 32768 行，一行 32 个数：一组（一个 wave）扫一行
rounds = hg.rounds(rows.cumsum(1))
rounds.add({"torch.cumsum": lambda: rows.cumsum(1),
            "__shfl_up": scan_shfl.prepare(rows, out=torch.full_like(rows, float("nan")), block=32),
            "DPP": scan_dpp.prepare(rows, out=torch.full_like(rows, float("nan")), block=32)})
```

```python route=triton
rows = x[: 1 << 20].view(-1, 128)  # 8192 行，一行 128 个数：一个 program 扫一行

def scanned(num_warps):  # 同上一段的 summed：启动一次，返回结果
    out = torch.full_like(rows, float("nan"))
    def run():
        scan(rows, out, num_warps)
        return out
    return run

rounds = hg.rounds(rows.cumsum(1))
rounds.add({"torch.cumsum": lambda: rows.cumsum(1), "1 个 wave": scanned(1), "4 个 wave": scanned(4)})
```

```python route=hip
moves = hg.exchanges({"__shfl_up": scan_shfl, "DPP": scan_dpp})
```

```python route=triton
moves = hg.exchanges({f"{w} 个 wave": scan(rows, torch.empty_like(rows), w) for w in (1, 4)})
```

先看有没有 ✗：没有，就是每一轮都和 torch 的结果逐位相同。再看表。

- HIP 版：`__shfl_up` 编出 5 条 `ds_bpermute_b32`，每条都要等；DPP 编出 4 条 `v_add_f32_dpp`（`row_shr:1、2、4、8`）和 1 条 `v_readlane_b32`。一行只有 32 个数，每组读写显存各一次，扫的那几步只占一部分：看「比第一轮快」，两种写法比 `torch.cumsum` 快还是慢，DPP 比 `__shfl_up` 快多少。
- Triton 版：扫描里往前取用的是 `ds_bpermute_b32`，不是归约那样的 DPP（同第一段说的 `shuffleCommonImpl`）。1 个 wave 时有 6 条：5 条在 lane 之间扫，最后 1 条取前一个 lane 扫到的和，加到自己的 4 个数上；没有读写 LDS。4 个 wave 时少了最后那条，多了读写 LDS 和 barrier。

## 挑战

一行很长的前缀和：`out` 的每一行是 `x` 那一行的前缀和，同 `torch.cumsum(x, dim=1)`。读一遍、写一遍，搬的数据和拷贝一样多；难在后面的数要等前面的和。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/wave-cooperation/)的任务卡上，比的是同一张卡上拷贝同样多数据（`copy_`）的速度：一个大矩阵，一个小矩阵。

### 一段一段地扫

两个矩阵。大的 4096 × 8192，读写一共 256 MiB；小的 1024 × 4096，读写一共 32 MiB，比 RX 9070 XT 的 Infinity Cache（64 MB）小。反复计时时，小矩阵可能一直留在缓存里，显存不再是瓶颈，扫的那几步就藏不住了。

```python
big_x, small_x = torch.randn(4096, 8192, device="cuda"), torch.randn(1024, 4096, device="cuda")
big_out, small_out = torch.empty_like(big_x), torch.empty_like(small_x)  # 前缀和
big_copy, small_copy = torch.empty_like(big_x), torch.empty_like(small_x)  # 拷贝的目的地
```

`naive` 是动手第三段的扫描接成一整行：一组一个 wave，一段 32 个数地往后走；每段扫完加上前面几段的和 `carry`，再把这一段的和（lane 31 扫到的）加进 `carry`。HIP 版用 2-9 的 `rows_f32` 写法：派 rows 组，第 $g$ 组算第 $g$ 行，`out` 和 `x` 一样大。Triton 版一个 program 算一行，`BLOCK` 是一段几个数；这一段的和用 `tl.sum` 再合一遍。

```hip route=hip naive --preset rows_f32 --entry naive
__global__ void naive(const float* x, float* out, int rows, int cols) {  // 第 g 组扫 x 的第 g 行；一组一个 wave
    int lane = threadIdx.x;
    float carry = 0.0f;  // 这一行前面几段的和
    for (int c = lane; c - lane < cols; c += 32) {  // 一段 32 个数，整个 wave 一起往后走
        float s = c < cols ? x[blockIdx.x * cols + c] : 0.0f;  // 最后一段不满 32 个：没有数的 lane 拿 0
        for (int d = 1; d < 32; d *= 2) {  // 同动手第三段的 scan_shfl
            float t = __shfl_up(s, d);
            if (lane >= d) s += t;
        }
        if (c < cols) out[blockIdx.x * cols + c] = carry + s;
        carry += __shfl(s, 31);  // lane 31 扫到的就是这一段 32 个数的和
    }
}
```

```python route=triton
@triton.jit
def rows_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):  # 一个 program 扫一行，一段 BLOCK 个数地往后走
    row = tl.program_id(0)
    carry = 0.0  # 这一行前面几段的和
    for start in tl.range(0, cols, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * cols + offsets, mask=offsets < cols, other=0.0)
        tl.store(out_ptr + row * cols + offsets, carry + tl.associative_scan(v, 0, add), mask=offsets < cols)
        carry += tl.sum(v, 0)

def naive(x, out):  # 一段 32 个数，一个 wave（同 HIP 版的 naive）；返回编好的 kernel
    return rows_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=32, num_warps=1)
```

```python route=hip
big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "cumsum": lambda: torch.cumsum(big_x, 1, out=big_out),
                  "naive": naive.prepare(big_x, out=big_out, block=32)}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x), "cumsum": lambda: torch.cumsum(small_x, 1, out=small_out),
                    "naive": naive.prepare(small_x, out=small_out, block=32)}, bytes_moved=8 * small_x.numel())
```

```python route=triton
big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "cumsum": lambda: torch.cumsum(big_x, 1, out=big_out),
                  "naive": lambda: naive(big_x, big_out)}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x), "cumsum": lambda: torch.cumsum(small_x, 1, out=small_out),
                    "naive": lambda: naive(small_x, small_out)}, bytes_moved=8 * small_x.numel())
```

看两张表的「相对 copy」那一列（$\text{copy 的耗时} \,/\, \text{这一行的耗时}$）：naive 比 1 小多少？一组只有一个 wave，每个 lane 一段只读 4 个字节；读回来、扫 5 步、写出去，才轮到下一段。`cumsum` 是 PyTorch 自己的扫描，拿来对照。

### 改 mine

改 `mine` 里标了 TODO 的地方。三个方向，可以只做一个，也可以都做：

- 每个 lane 一次拿几个挨着的数（例如 4 个），先在寄存器里扫，lane 之间只扫每个 lane 的和，再把前面几个 lane 的和加回来：动手第三段 Triton 版 1 个 wave 就是这么做的。一段多读几倍的数，lane 之间扫的步数不变。
- lane 之间那 5 步换成 DPP（动手第三段的 `scan_dpp`），`carry` 用 `v_readlane_b32` 读 lane 31 的。
- 一组派几个 wave，一段分给它们：每个 wave 扫完，把自己的和放进 LDS，`__syncthreads()` 以后加上前面几个 wave 的和。

Triton 版改 `mine` 的 `BLOCK` 和 `num_warps`：`BLOCK` 越大，每个 lane 拿的数越多；`num_warps` 多了，一段分给几个 wave，wave 之间经过 LDS。`BLOCK` 要是 2 的幂。

```hip route=hip mine --preset rows_f32 --entry mine
__global__ void mine(const float* x, float* out, int rows, int cols) {
    // TODO：照上面三个方向改：每个 lane 一次拿几个挨着的数；lane 之间换成 DPP；一组派几个 wave，和经过 LDS 往后传
    int lane = threadIdx.x;
    float carry = 0.0f;
    for (int c = lane; c - lane < cols; c += 32) {
        float s = c < cols ? x[blockIdx.x * cols + c] : 0.0f;
        for (int d = 1; d < 32; d *= 2) {
            float t = __shfl_up(s, d);
            if (lane >= d) s += t;
        }
        if (c < cols) out[blockIdx.x * cols + c] = carry + s;
        carry += __shfl(s, 31);
    }
}
```

```python route=triton
def mine(x, out):  # TODO：改 BLOCK 和 num_warps：一段多拿几个数，多派几个 wave
    return rows_kernel[(x.shape[0],)](x, out, x.shape[1], BLOCK=32, num_warps=1)
```

用七种形状校验：一行一个数的、一行只有 3 个数的、比一段还短的、一行 4097 个数的都有。参考答案按 FP64 扫再转回 FP32；一行几千个数加下来，换个顺序加，舍入就不一样，所以误差放到 `atol = 1e-3`、`rtol = 1e-4`。`guard=True` 同 2-2，还查有没有写到输出外面。HIP 版改了一组几个线程，就把 `mine_block` 改成一样的数。

```python route=hip
mine_block = 32  # mine 一组几个线程：一组派几个 wave 时改这里
shapes = [(1, 1), (1, 1000), (1000, 3), (33, 65), (999, 1000), (64, 4097), (2049, 1031)]
checks = hg.check(lambda x, out: mine(x, out=out, block=mine_block), lambda x: x.double().cumsum(1).float(), shapes,
                  atol=1e-3, rtol=1e-4, guard=True)
```

```python route=triton
shapes = [(1, 1), (1, 1000), (1000, 3), (33, 65), (999, 1000), (64, 4097), (2049, 1031)]
checks = hg.check(lambda x, out: mine(x, out), lambda x: x.double().cumsum(1).float(), shapes, atol=1e-3, rtol=1e-4,
                  guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。改完 `mine`，重新运行它和这个单元。

### 拿证据

★2 看大矩阵：mine 至少有 copy 八成的速度。★3 看小矩阵：至少有 copy 七成的速度。

```python route=hip
big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "cumsum": lambda: torch.cumsum(big_x, 1, out=big_out),
                  "naive": naive.prepare(big_x, out=big_out, block=32),
                  "mine": mine.prepare(big_x, out=big_out, block=mine_block)}, bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x),
                    "cumsum": lambda: torch.cumsum(small_x, 1, out=small_out),
                    "naive": naive.prepare(small_x, out=small_out, block=32),
                    "mine": mine.prepare(small_x, out=small_out, block=mine_block)}, bytes_moved=8 * small_x.numel())
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

```python route=triton
big = hg.compare({"copy": lambda: big_copy.copy_(big_x), "cumsum": lambda: torch.cumsum(big_x, 1, out=big_out),
                  "naive": lambda: naive(big_x, big_out), "mine": lambda: mine(big_x, big_out)},
                 bytes_moved=8 * big_x.numel())
small = hg.compare({"copy": lambda: small_copy.copy_(small_x),
                    "cumsum": lambda: torch.cumsum(small_x, 1, out=small_out),
                    "naive": lambda: naive(small_x, small_out), "mine": lambda: mine(small_x, small_out)},
                   bytes_moved=8 * small_x.numel())
metrics = big.metrics("mine") | small.metrics("mine", prefix="small_")  # 小的那张表，名字前面加 small_
```

看两张表里 mine 那一行的「相对 copy」：大矩阵的不小于 0.8，才有 ★2；小矩阵的不小于 0.7，才有 ★3。不够时，用 `hg.exchanges(mine)` 看 lane 之间还剩几条 `ds_bpermute_b32`、有没有多余的 barrier，用 [3-5](https://datawhalechina.github.io/hello-gpu/trial/memory-advanced/) 的 `hg.widths(mine)` 看一条读几个字节、每个 lane 同时在路上的读有多少。Triton 版把 `mine(small_x, small_out)` 的返回值传给它们。

## 交成绩

<!-- lab:submit -->

## 练习

1. 一组 8 个 wave 时差多少？2-8 的 `block_sum` 一组 256 个线程：先在 wave 内合，8 个 wave 的和再经过 LDS。HIP 版：`lds_tree` 的半距树改成从 `blockDim.x / 2` 开始；`wave_dpp` 合完以后，lane 0 把这个 wave 的和放进 LDS，`__syncthreads()` 以后线程 0 再加 8 个数。都用 `block=256` 运行，参考答案换成每 256 个数一组，再记一本 `hg.rounds`。Triton 版：`sums` 里的 256 换成 1024，再派 1、4、8、16 个 wave，看看一个 lane 在寄存器里先加几个数时最快。
2. DPP 还有别的取法。HIP 版在 `exchange` 里再加几种（`names` 跟着加）：`row_mirror`（0x140）、`row_half_mirror`（0x141）、`row_ror:4`（0x124）、`quad_perm:[3,2,1,0]`（0x1B）；`permlanex16` 的两个选择数都写成 -1。先猜每个 lane 拿到谁的，再用 `hg.lanes` 对。Triton 版：`tl.gather(v, 31 - lane, 0)`、`tl.gather(v, lane // 2, 0)` 拿到的是谁的，用 `hg.exchanges` 看编成了什么。
3. 前缀最大值：第 $i$ 个位置是前 $i + 1$ 个数里最大的，参考答案是 `torch.cummax(x, 1).values`。HIP 版把 `scan_dpp` 的加法换成 `fmaxf`，取不到时的 `old` 写成 `-INFINITY`；Triton 版写一个 `maximum(a, b)` 交给 `tl.associative_scan`。用 `hg.check` 校验，再用 `hg.exchanges` 看：求最大值时，DPP 还和运算并成一条指令吗？

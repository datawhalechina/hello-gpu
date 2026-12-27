# 副本：量化矩阵乘（实验室）

<!-- lab:header -->

## 准备

两条路线都用 INT8 的矩阵指令：HIP 版用 intrinsic 调 IU8 的 WMMA，Triton 版的 `tl.dot` 收 INT8 时编成它。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。前三项都是 ✓ 才能做实验；再看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行，有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的架构要是 gfx12 开头（RX 9070 XT 是 gfx1201），wave 大小是 32：HIP 版的 WMMA 写法同 3-8，只有 gfx12 有。

## 动手

量化（quantization）：每行找一个 `scale`，把这一行的数除以它、四舍五入成 −127 到 127 的整数，存成 INT8。两段：先看 `scale` 为什么每行一个，再看 `scale` 怎样提到求和外面。题目和思路在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/quantized-matmul/)。

### 每行一个 scale

这一行绝对值最大的数对到 127，`scale` 就是它除以 127。数据取 4096 个 token、每个 4096 维；第 7 个 token 整行大 20 倍。对照一下：整个矩阵只用一个 `scale`。

```python
def quantize(v):  # 每行一个 scale：这一行绝对值最大的数对到 127，四舍五入成 INT8
    v = v.float()
    scale = v.abs().amax(dim=1).clamp(min=1e-8) / 127
    return torch.round(v / scale[:, None]).clamp(-127, 127).to(torch.int8), scale

x = torch.randn(4096, 4096, device="cuda").half()  # 4096 个 token，每个 4096 维
x[7] *= 20  # 第 7 个 token 整行大 20 倍
q, s = quantize(x)
whole = x.float().abs().max() / 127  # 对照：整个矩阵只用一个 scale
for name, back in (("每行一个 scale", q.float() * s[:, None]), ("整个一个 scale", torch.round(x.float() / whole) * whole)):
    e0, e7 = ((back - x.float()).abs().amax(dim=1) / x.float().abs().amax(dim=1))[[0, 7]].tolist()
    print(f"{name}：还原回来最多差这一行最大值的 {e0:.2%}（第 0 行）、{e7:.2%}（第 7 行）")
```

看输出。每行一个 `scale` 时，两行都不超过 0.39%：四舍五入最多差半格，一格是这一行最大值的 1/127。整个矩阵一个 `scale` 时，第 7 行没事，第 0 行差到了百分之几：一格被第 7 行撑大了 20 倍，第 0 行的数只用上了十来个整数。

### scale 提到求和外面

$w$ 的形状同 `nn.Linear` 的 weight：第 $j$ 行是第 $j$ 个输出的 4096 个权重，也每行一个 `scale`。$y$ 的一个数是 $x$ 的一行和 $w$ 的一行的点积：两边各自的 `scale` 在这一项里都是常数，提到求和外面，乘一次就够。

```python
w = torch.randn(4096, 4096, device="cuda").half()  # 同 nn.Linear 的 weight：第 j 行是第 j 个输出的权重
(xq, sx), (wq, sw) = quantize(x), quantize(w)
dots = xq.double() @ wq.double().t()  # 整数乘、整数加（按 FP64 算，没有舍入）
y = dots * sx.double()[:, None] * sw.double()[None, :]  # 最后才乘 scale：每个和只乘一次
exact = x.double() @ w.double().t()  # 不量化，按 FP64 算准
print("最大的 |整数和|：", int(dots.abs().max()), "；INT32 最大", 2**31 - 1)
print("量化带来的相对误差：", f"{((y - exact).norm() / exact.norm()).item():.2%}")
```

看输出。整数和离 INT32 的上限还远：$K = 4096$ 时，最多也就 $4096 \times 127 \times 127$，约 6600 万。相对误差在 1% 上下，这是量化的代价；后面 kernel 里的整数乘加没有舍入，不再添误差。

PyTorch 自己也有 INT8 的矩阵乘 `torch._int_mm`：只算整数和（INT32），不乘 `scale`。和不量化的 FP16 `torch.mm` 比一比：

```python
try:  # 这版 PyTorch 在这张卡上不一定走得通
    board = hg.compare({"torch": lambda: torch.mm(x, w.t()), "int_mm": lambda: torch._int_mm(xq, wq.t())},
                       flops=2 * 4096**3)
except RuntimeError as error:
    print("这版 PyTorch 在这张卡上走不通 torch._int_mm：", str(error).strip().splitlines()[0])
```

看「相对 torch」那一列：同一张卡上，INT8 的矩阵乘比 FP16 快多少？要是印着「走不通」，是这版 PyTorch 在这张卡上没有这条路（3-8 的 `hg.formats` 也可能遇到），不是硬件没有 INT8 的 WMMA。

## 挑战

写一个量化矩阵乘：INT8 乘、INT32 加，最后乘回 `scale`，写成 FP16。三颗星的标准在[副本页](https://datawhalechina.github.io/hello-gpu/dungeon/quantized-matmul/)的任务卡上。

### INT8 乘、INT32 加

`qmm(a, b, sa, sb)` 算 `(a @ b.mT) * sa[:, None] * sb[None, :]`：`a` 是 $M \times K$ 的 INT8，`b` 是 $N \times K$ 的 INT8（同 $w$），`sa`、`sb` 是两边的 `scale`，结果是 $M \times N$ 的 FP16。$K$ 要是 16 的倍数。

HIP 版用 `--preset qmatmul_i8`：组数同 3-8 的 `matmul_f16`，按 `BM`、`BN` 排成 $\lceil N / \mathrm{BN} \rceil \times \lceil M / \mathrm{BM} \rceil$。这种写法自带两个向量类型：`i8x8` 是 8 个 INT8，按字节顺序装在 2 个 32 位整数里；`i32x8` 是 8 个 INT32。正好是一个 lane 在一条 IU8 WMMA 里的那一份（ISA 7.12.2 节）：8 位的 $A$，lane $i$ 拿第 $i$ 行的前 8 个，lane $i + 16$ 拿后 8 个；$B$ 的第 $j$ 列同样。`b` 的第 $j$ 行就是 $B$ 的第 $j$ 列，在显存里挨着：一行上连着的 8 个 INT8 一次读 8 字节，读进来就是 WMMA 要的排法。intrinsic 是 `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A 有没有符号, A, B 有没有符号, B, C, clamp)`。骨架同 3-8 挑战：一个 wave 算一块 16 × 16，出界的放 0。

Triton 版的 $A$、$B$ 是 `torch.int8` 时，`tl.dot` 编成 IU8 的 WMMA，累加用 INT32。

改标了 TODO 的地方。HIP 版两处：WMMA 现在把 $A$、$B$ 当无符号读；INT32 的和还没乘回 `scale`。Triton 版一处：乘回 `scale`。

```hip route=hip qmm --preset qmatmul_i8 --entry qmm
constexpr int BM = 16; constexpr int BN = 16;  // 一组一个 wave，算 C 的一块 16 × 16
__global__ void qmm(const int8_t* a, const int8_t* b, const float* sa, const float* sb, _Float16* c, int M, int N, int K) {
    int lane = threadIdx.x, i = lane % 16, h = lane / 16, row = blockIdx.y * 16 + i, col = blockIdx.x * 16 + i;
    i32x8 acc = {};  // 8 个 INT32：整数相加没有舍入
    for (int k0 = 0; k0 < K; k0 += 16) {  // K 是 16 的倍数：一个 lane 的 8 个 INT8 正好一次读 8 字节
        i8x8 af = row < M ? *(const i8x8*)(a + row * K + k0 + 8 * h) : i8x8{};  // A 的第 row 行；出界的放 0
        i8x8 bf = col < N ? *(const i8x8*)(b + col * K + k0 + 8 * h) : i8x8{};  // b 的第 col 行就是 B 的第 col 列
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, af, false, bf, acc, false);  // TODO：A、B 有没有符号
    }
    for (int e = 0, r = blockIdx.y * 16 + 8 * h; e < 8; ++e, ++r)
        if (r < M && col < N) c[r * N + col] = (_Float16)acc[e];  // TODO：INT32 的和还没乘回 scale
}
```

```python route=hip
config = {"block": 32}  # 一组几个线程：kernel 改成一组几个 wave，这里跟着改；校验和比较都用它
isa = hg.isa(qmm, listing=False)
wmma = isa.line("__builtin_amdgcn_wmma")  # WMMA 那一行编成了什么（kernel 换成题解的写法也找得到）
```

```python route=triton
@triton.jit
def qmm_kernel(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)  # 这个 program 算 C 的 BM 行、BN 列
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.int32)  # INT32 累加：整数相加没有舍入
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rows[:, None] * K + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(b_ptr + cols[None, :] * K + ks[:, None], mask=(ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc += tl.dot(a, b)  # A、B 是 INT8：编成 IU8 的 WMMA
    c = acc.to(tl.float32)  # TODO：INT32 的和还没乘回 scale
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(c_ptr + rows[:, None] * N + cols[None, :], c.to(tl.float16), mask=mask)
```

```python route=triton
def qmm(a, b, sa, sb, out=None, BM=64, BN=64, BK=32, num_warps=4, num_stages=1):  # 调用方式同 HIP 版
    M, K = a.shape
    N = b.shape[0]
    out = torch.empty(M, N, device=a.device, dtype=torch.float16) if out is None else out
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))  # 一个 program 算 C 的一块 BM × BN
    qmm_kernel[grid](a, b, sa, sb, out, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=num_warps, num_stages=num_stages)
    return out

config = {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4}  # 换配置就改这里：块的边都要是 2 的幂，至少 16
```

- HIP 版：看 `wmma` 那一行，一条 `v_wmma_i32_16x16x16_iu8`，后面没有 `neg_lo`。ISA 7.12 节：IU8 的 WMMA 借 NEG 位说 $A$、$B$ 有没有符号，0 是无符号，−1 就被读成了 255。改成 `true` 再运行这两个单元，多出来的 `neg_lo:[1,1,0]` 就是这两个 `true`。
- Triton 版：`torch.int8` 本来就有符号，编出来的 WMMA 自己带着 `neg_lo:[1,1,0]`。

两个版本的调用一样：`qmm(a, b, sa, sb, out=out)`。校验用七种形状：一个 token 的、$K$ 只有 16 的、正好整块的、$M$、$N$ 都不是块的整数倍的、$K$ 有 4096 的都有。`hg.check` 给的随机数先过 `quantize`，再交给 `qmm`；参考答案用同样量化好的整数按 FP64 乘，再乘两个 `scale`，存成 FP16。整数乘加没有舍入，误差只在最后那次 FP16 的舍入上，`atol`、`rtol` 同 3-8。

```python
def run(x, w, out):  # 校验用：先量化，再交给你的 qmm
    (xq, sx), (wq, sw) = quantize(x), quantize(w)
    return qmm(xq, wq, sx, sw, out=out, **config)

def reference(x, w):  # 参考答案：同样量化好的整数按 FP64 乘，再乘两个 scale，存成 FP16
    (xq, sx), (wq, sw) = quantize(x), quantize(w)
    return ((xq.double() @ wq.double().t()) * sx.double()[:, None] * sw.double()[None, :]).half()

shapes = [[(1, 16), (1, 16)], [(1, 4096), (1000, 4096)], [(1000, 16), (1, 16)], [(64, 64), (64, 64)],
          [(33, 80), (17, 80)], [(129, 4096), (31, 4096)], [(1031, 512), (2049, 512)]]  # 每一种：x、w 的形状
checks = hg.check(run, reference, shapes, dtype=torch.float16, atol=1e-2, rtol=2e-3, guard=True)
```

看输出里的 ✓ 和 ✗：七种形状全 ✓，才拿得到 ★1。TODO 原样时七种都 ✗：没乘 `scale`，写出去的是整数和，比该有的大几千倍。改好以后，重新运行改过的单元和这个单元。

### 和 torch 比

★2、★3 用动手里的 $x$、$w$：mine 拿量化好的 xq、wq、sx、sw，torch 那一行是不量化的 `torch.mm`（FP16）。量化不计时：$w$ 可以提前量化好存起来；$x$ 每一批都要现量化，练习 2 再算这笔账。

```python route=hip
out = torch.empty(4096, 4096, device="cuda", dtype=torch.float16)
board = hg.compare({"torch": lambda: torch.mm(x, w.t()), "mine": qmm.prepare(xq, wq, sx, sw, out=out, **config)},
                   flops=2 * 4096**3)
metrics = board.metrics("mine")
```

```python route=triton
out = torch.empty(4096, 4096, device="cuda", dtype=torch.float16)
board = hg.compare({"torch": lambda: torch.mm(x, w.t()), "mine": lambda: qmm(xq, wq, sx, sw, out=out, **config)},
                   flops=2 * 4096**3)
metrics = board.metrics("mine")
```

看 mine 那一行的「相对 torch」：不小于 0.6，才有 ★2；不小于 1，也就是比不量化的 `torch.mm` 快，才有 ★3。HIP 版 TODO 改好的骨架一个 wave 只算 16 × 16，离 ★2 还远：照 3-8 的办法分块，一组几个 wave、经过 LDS，让读进来的每一份进好几条 WMMA；改了一组的线程数，把 `config` 的 block 跟着改。Triton 版先试 `config` 里块的大小、`num_warps` 和 `num_stages`。INT8 让分块更划算：同样大的块，读的字节是 FP16 的一半；一条 IU8 的 WMMA 和 FP16 的一样算 16 × 16 × 16，产品页的峰值却是两倍。改完，校验和这个单元都重新运行。

## 交成绩

<!-- lab:submit -->

## 练习

1. 离群的是一列：把 $x$ 换成第 7 列（每个 token 的第 7 维）大 20 倍。每一行的最大值都落在这一列上，每行一个 `scale` 也救不了别的列，误差会大好几倍。SmoothQuant 把 $x$ 的第 $j$ 列除以 $s_j$、$w$ 的第 $j$ 列乘回 $s_j$（乘积不变），取 $s_j = \sqrt{\dfrac{x \text{ 第 } j \text{ 列的最大绝对值}}{w \text{ 第 } j \text{ 列的最大绝对值}}}$，两边就都好量化了（论文的 $\alpha = 0.5$）。照「`scale` 提到求和外面」那一段，比一比三种情形的误差：没有离群、离群一列、离群一列再平滑。
2. $x$ 每次都要现量化：$w$ 可以离线量化一次，$x$ 是上一层刚算出来的，每一批都要量化。用 `hg.bench` 量 `quantize(x)`，加上 mine 的耗时，还比 `torch.mm` 快吗？`quantize` 在 torch 里走了好几遍 $x$（求每行的最大值、除、四舍五入、转类型）；写一个 kernel 一遍做完，能省多少？
3. 每组一个 `scale`：权重量化常把 $w$ 的一行每 128 个数分一组，每组一个 `scale`。在 torch 里算一遍这样量化 $w$ 的误差，和每行一个比。这时 `scale` 沿 $k$ 变，提不到整个和外面：kernel 要怎么改？（每 128 个数合一次 INT32、转成 FP32、乘这一组的 `scale`，再加进 FP32 的累加里。）

# 3-4 占用率与寄存器压力：定量分析（实验室）

<!-- lab:header -->

## 准备

这一关算一条 SIMD 上住得下几个 wave（占用率），看寄存器用多了、放不下了各会怎样，再在真卡上量每条 SIMD 派几个 wave 才够。HIP 版让 hipcc 把 kernel 编成汇编看资源，Triton 版看 Triton 编好的 kernel 的汇编。先跑一键检查，再打一张 GPU 卡片。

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

看输出里两处。一键检查看你这条路线的工具：HIP 版看「HIP 编译工具」那一行，Triton 版看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。卡片上的 gfx 架构决定这一关的几个数：RX 9070 XT 是 gfx1201（RDNA4），每条 SIMD 有 192 KB 的 VGPR（[3-1](https://datawhalechina.github.io/hello-gpu/trial/rdna4-microarch/) 的剖面图），wave32 下一个 VGPR 是 32 个 lane × 4 字节，192 KB 就是 1536 个。别的卡看 [ROCm 的 GPU 规格表](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)里 VGPR File 那一列：RX 9070 XT 那一行写的 768 KiB，正好是一个 WGP 4 条 SIMD 合起来的。

## 动手

三段：先算一条 SIMD 住得下几个 wave；再让每个线程一圈读的数变多，看寄存器、占用率怎么变，放不下时编译器怎么办；最后改每条 SIMD 派的 wave 数，量耗时。这一关说的占用率是理论值：按资源算，一条 SIMD 最多住几个 wave（AMD 的 [GPUOpen 文章](https://gpuopen.com/learn/occupancy-explained/)叫它 theoretical occupancy）；真住几个，还要看派了多少。为什么要住很多 wave、各样资源怎么分，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/occupancy/)。

### 一条 SIMD 住得下几个 wave

这一关的 kernel 是 [2-6](https://datawhalechina.github.io/hello-gpu/forge/route-advanced/) 的 add_loop 加上开关。HIP 版的开关是常数 $C$：一圈每个线程先把 $C$ 个 `a`、$C$ 个 `b` 都读进寄存器，再一起加、写；$C = 1$ 就是 add_loop。Triton 版的开关是 `BLOCK`、`num_warps`、`num_stages`：一个 program 一圈算 `BLOCK` 个数，`num_warps` 个 wave 分着算；`num_stages` 是这个循环提前几圈把读发出去（[3-2](https://datawhalechina.github.io/hello-gpu/trial/read-isa/) 的练习 2）。

```hip route=hip
constexpr int C = 1;  // 一圈每个线程先读 C 个 a、C 个 b，再一起加、写
__global__ void add_batch(const float* a, const float* b, float* out, int n) {
    int step = gridDim.x * blockDim.x;  // 一轮的线程数
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += C * step) {
        float x[C], y[C];  // C 是常数，下面三个循环都全部展开：x、y 放在寄存器里
        for (int c = 0; c < C; ++c) x[c] = i + c * step < n ? a[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c) y[c] = i + c * step < n ? b[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c)
            if (i + c * step < n) out[i + c * step] = x[c] + y[c];
    }
}
```

```python route=triton
@triton.jit
def add_batch_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    for start in tl.range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK, num_stages=STAGES):
        offsets = start + tl.arange(0, BLOCK)  # 一圈算 BLOCK 个数
        mask = offsets < n
        x = tl.load(a_ptr + offsets, mask=mask)
        y = tl.load(b_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

def add_batch(a, b, out, programs, BLOCK=32, num_warps=1, num_stages=1):  # 返回编好的 kernel
    return add_batch_kernel[(programs,)](a, b, out, a.numel(), BLOCK=BLOCK, STAGES=num_stages,
                                         num_warps=num_warps)
```

这一关都用这组数据：$2^{24}$ 个元素。

```python
n = 1 << 24
x = torch.rand(n, device="cuda")
y = torch.rand_like(x)
out = torch.empty_like(x)
```

`hg.occupancy` 读 kernel 编成的汇编：每个 wave 用了几个 VGPR、每组要多少 LDS，再按这张卡的资源算一条 SIMD 最多住几个 wave。HIP 版的汇编同 3-2 的 `hg.isa`：用 `%%hip` 的编译选项，把单元里的源码单独再编一份；按每组 256 个线程算（`%%hip` kernel 不写 `block=` 时就是 256）。Triton 版一个 program 就是一组，有 `num_warps` 个 wave。

```python route=hip
kernel = add_batch  # %%hip 编好的 kernel
```

```python route=triton
kernel = add_batch(x, y, out, simds)  # 启动一次，返回编好的 kernel
```

```python
light = hg.occupancy(kernel)
```

看输出的前三行，各是一样资源让一条 SIMD 住几个 wave。VGPR：每个 wave 按块分，RX 9070 XT 这样每条 SIMD 有 1536 个的芯片，24 个一块（[RDNA4 指令集手册](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) 3.3.2.1 节，下文简称 ISA）。LDS：一组的 wave 都住在同一个 WGP 上，WGP 的 128 KB 放得下几组，就住几组的 wave（ISA 1.2.2.1、2.3 节）。wave 槽：一条 SIMD 最多 16 个，编译器按这个数算（GPUOpen 那篇文章写 RDNA 2、RDNA 3 是 16 个）。三个数里最小的就是占用率，「卡在」写着是哪一样；编译器在汇编里也算了一遍（`; Occupancy` 那一行），两边应该一样。$C = 1$（Triton 版 `BLOCK = 32`）用的 VGPR 不多，也不用 LDS，卡在 wave 槽。

LDS 也会卡住占用率。`lds=` 假装每组再要这么多 LDS（像启动时给的动态 LDS），看占用率怎么变：

```python
what_if = hg.occupancy(kernel, lds=[0, 16 * 1024, 32 * 1024, 48 * 1024])
```

看「住几个 wave」那一列。LDS 限的是一个 WGP 住几组：每组 48 KB，128 KB 只放得下 2 组。一组的 wave 越少，同样的 LDS 让一条 SIMD 住的 wave 越少：HIP 版这里一组 8 个 wave，Triton 版一组只有 1 个。「编译器」那一列不变：启动时给的 LDS 它看不到。

### 寄存器多了会怎样

$C$ 加大（Triton 版 `BLOCK` 加大），每个线程一圈要放进寄存器的数就多。HIP 版：`hg.occupancy` 把源码里 `constexpr int C` 那一行换成几个值，各编一份汇编（只编 GPU 那一半，几秒钟一份）。Triton 版：每个配置启动一次，拿编好的 kernel；`num_warps` 是 1，每个 lane 一圈读 $\mathrm{BLOCK} / 32$ 个 `a`，`b` 也一样多。

```python route=hip
wider = hg.occupancy(add_batch, C=[1, 4, 8, 16, 24, 32])
```

```python route=triton
wider = hg.occupancy({f"BLOCK={block}": add_batch(x, y, out, simds, BLOCK=block)
                      for block in (32, 256, 512, 1024, 2048, 4096)})
```

看表。VGPR 跟着涨；在 RX 9070 XT 上用到 96 个以上，一条 SIMD 就住不满 16 个 wave（$1536 / 96 = 16$）。最后两列是在路上的读（3-2 的 `hg.isa` 数的）：每个 lane 同时等着多少字节的读，乘上一个 wave 的 32 个 lane、再乘上住着的 wave 数，就是一条 SIMD 同时在路上的读。wave 少了，每个 wave 在路上的读多了：两样相乘，一条 SIMD 在路上的读不一定少。

寄存器还能用得更多吗？一个 wave 最多 256 个 VGPR（ISA 3.3.2.1 节），编译器给的预算往往更少。要的比预算多，编译器不报错，把放不下的值存进 scratch：每个 lane 私有的一块显存（ISA 3.3.6 节），用的时候再读回来，汇编里多出 `scratch_store`、`scratch_load`。

- HIP 版：hipcc 不知道每组会派多少个线程，按最多 1024 个算（[HIP 文档 `__launch_bounds__` 一节](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html#launch-bounds)）。1024 个线程是 32 个 wave，一组的 wave 住在同一个 WGP 的 4 条 SIMD 上，每条 SIMD 要住得下 8 个，每个 wave 最多 $1536 / 8 = 192$ 个。写上 `__launch_bounds__(256)`，告诉编译器一组最多 256 个线程（8 个 wave，每条 SIMD 2 个），预算就是 256 个。第二个数是每条 SIMD 至少要住几个 wave：`__launch_bounds__(256, 12)` 要 12 个，预算是 $1536 / 12 = 128$ 个，按 24 个一块取整是 120 个。下面用 `bounds=` 换 launch bounds，`None` 是不写。
- Triton 版：一个 program 就是一组，Triton 的 AMD 后端照 `num_warps` 告诉编译器一组几个线程（汇编元数据的 `max_flat_workgroup_size`）；`num_warps` 不超过 8 时，每条 SIMD 最多分到一组的 2 个 wave，预算是 256 个。`BLOCK` 和 `num_warps` 一起定每个 lane 一圈读几个数；`num_stages` 提前几圈发读，先读回来的数也要放在寄存器里。

```python route=hip
budget = hg.occupancy(add_batch, C=[48, 64, 80], bounds=[None, 256, (256, 12)])
```

```python route=triton
configs = {"BLOCK=8192": {"BLOCK": 8192}, "BLOCK=8192, num_warps=2": {"BLOCK": 8192, "num_warps": 2},
           "BLOCK=8192, num_warps=4": {"BLOCK": 8192, "num_warps": 4},
           "BLOCK=1024, num_stages=2": {"BLOCK": 1024, "num_stages": 2},
           "BLOCK=1024, num_stages=4": {"BLOCK": 1024, "num_stages": 4}}
budget = hg.occupancy({name: add_batch(x, y, out, simds, **config) for name, config in configs.items()})
```

看「scratch」那一列。HIP 版：不写 launch bounds 的几行，VGPR 最多 192 个，要的更多就用 scratch；写上 `__launch_bounds__(256)`，同一个 $C$ 可能就放得下了，代价是每个 wave 占的 VGPR 多，住的 wave 少；`(256, 12)` 那几行住得下 12 个，scratch 也最多。Triton 版：`BLOCK = 8192` 只有一个 wave，每个 lane 一圈读 256 个 `a`、256 个 `b`；`num_warps` 改成 2、4，同样 8192 个数分给更多的 wave，每个 lane 读的就少了；`num_stages` 越多，VGPR 越多。再看在路上的读：用了 scratch 的行常常更少，编译器要先把读回来的数存进 scratch，读和等只好分批。

### 派几个 wave 才够

占用率是最多住几个，真住几个还要看派了多少。每组只有一个 wave（HIP 版 `block=32`，Triton 版 `num_warps = 1`），组数是 SIMD 数的 $k$ 倍，平均每条 SIMD 就派到 $k$ 个 wave；$k$ 不超过占用率时，派的 wave 都住得下，一起跑。`hg.residency` 让 $k$ 取 1、2、4、8、16，每一档先校验、再计时。比两个 kernel：一圈读 1 + 1 个数的，和一圈读 16 + 16 个数的；上一段的表里，两个都住得满 16 个。

```python route=hip
wide = hg.variant(add_batch, C=16)  # 同一个 kernel，C 换成 16，编一份能调用的
launches = {"C=1": lambda k: add_batch(x, y, out=out, block=32, grid_limit=k * simds),
            "C=16": lambda k: wide(x, y, out=out, block=32, grid_limit=k * simds)}
```

```python route=triton
launches = {"BLOCK=32": lambda k: add_batch(x, y, out, k * simds),
            "BLOCK=512": lambda k: add_batch(x, y, out, k * simds, BLOCK=512)}
```

```python
curve = hg.residency(launches, out=out, expect=x + y, bytes_moved=12 * n)  # 每个元素读 8 字节、写 4 字节
```

看表和图：每一行是每条 SIMD 派几个 wave，每个 kernel 两列，耗时和有效带宽；表下面写着每个 kernel 派到几个，带宽就到了它最快那一档的九成。每个 wave 在路上的读多，派得少也能把显存喂饱。拿上一段表里「在路上 · 每个 lane」那一列算一算：两个 kernel 带宽到九成的那一档，一条 SIMD 同时在路上的读（$\text{派的 wave 数} \times 32 \times \text{每个 lane 的字节}$）差得多吗？

## 挑战

heavy 想学 3-2 的挑战，让每个 wave 一圈读得更多：HIP 版把 $C$ 开到 64；Triton 版把 `BLOCK` 开到 8192，一个 program 只有一个 wave，每个 lane 一圈读 256 + 256 个数。寄存器放不下了。先看它的资源和耗时，再改配置给它松绑。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/occupancy/)的任务卡上。

### heavy 放不下

```python route=hip
heavy = hg.variant(add_batch, C=64)
heavy_occupancy = hg.occupancy(heavy)
```

```python route=triton
def heavy(a, b, out):  # 一个 program 一圈算 8192 个数，只有一个 wave
    return add_batch(a, b, out, 16 * simds, BLOCK=8192)

heavy_occupancy = hg.occupancy(heavy(x, y, out))
```

看 scratch 那一行：每个 lane 存了多少字节，汇编里多了多少条 scratch 指令。再和 $C = 1$（Triton 版 `BLOCK = 32`）比耗时，两边派的 wave 一样多，平均每条 SIMD 16 个：HIP 版每组 256 个线程，组数是 SIMD 数的 2 倍；Triton 版一个 program 一个 wave，program 数是 SIMD 数的 16 倍。

```python route=hip
groups = 2 * simds  # 每组 256 个线程（8 个 wave）：平均每条 SIMD 派 16 个 wave
slow = hg.compare({"add": lambda: add_batch(x, y, out=out, grid_limit=groups),
                   "heavy": lambda: heavy(x, y, out=out, grid_limit=groups)}, bytes_moved=12 * n)
```

```python route=triton
slow = hg.compare({"add": lambda: add_batch(x, y, out, 16 * simds), "heavy": lambda: heavy(x, y, out)},
                  bytes_moved=12 * n)
```

看「相对 add」那一列：heavy 那一行小于 1，少的那一截就是寄存器放不下的代价：scratch 要多读多写，住的 wave 也少了。

### 给 heavy 松绑

改 mine 里标了 TODO 的地方，让寄存器放得下，速度也回来。

- HIP 版有两个办法，用一个、两个都用都行：把 $C$ 改小，每个线程一圈放进寄存器的数少了；或者给 kernel 写上 `__launch_bounds__(256)`（写在 `void` 和 `mine` 中间），预算从 192 个涨到 256 个。挑战按每组 256 个线程启动，launch bounds 的第一个数不能比 256 小，不然启动会出错。
- Triton 版改 mine 的 `BLOCK`、`num_warps`、`num_stages`，program 数不用改。

```hip route=hip
constexpr int C = 64;  // TODO：改小 C，或者给下面的 kernel 写上 __launch_bounds__(256)，或者两样都改
__global__ void mine(const float* a, const float* b, float* out, int n) {
    int step = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += C * step) {
        float x[C], y[C];
        for (int c = 0; c < C; ++c) x[c] = i + c * step < n ? a[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c) y[c] = i + c * step < n ? b[i + c * step] : 0.0f;
        for (int c = 0; c < C; ++c)
            if (i + c * step < n) out[i + c * step] = x[c] + y[c];
    }
}
```

```python route=triton
def mine(a, b, out):  # TODO：改 BLOCK、num_warps、num_stages，让寄存器放得下（program 数不用改）
    return add_batch(a, b, out, 16 * simds, BLOCK=8192, num_warps=1, num_stages=1)
```

用七个长度校验：有比一圈还短的，有凑不满一圈的，也有要转好几圈的。`guard=True` 同 2-2，还查有没有写到输出外面。

```python route=hip
lengths = [1, 1000, 8191, 65537, (1 << 20) + 3, (1 << 22) + 5, (1 << 24) + 7]
checks = hg.check(lambda a, b, out: mine(a, b, out=out, grid_limit=groups),
                  torch.add, lengths, inputs=2, guard=True)
```

```python route=triton
lengths = [1, 1000, 8191, 65537, (1 << 20) + 3, (1 << 22) + 5, (1 << 24) + 7]
checks = hg.check(lambda a, b, out: mine(a, b, out), torch.add, lengths, inputs=2, guard=True)
```

看输出里的 ✓ 和 ✗：七个长度全 ✓，才拿得到 ★1。改完 mine，重新运行它和这个单元。

### 拿证据

★2 看汇编：mine 不用 scratch，`hg.occupancy` 数的 VGPR 和要的 VGPR 一样多。★3 看计时：和 add 差不多快，速度至少是 add 的九成。

```python route=hip
mine_occupancy = hg.occupancy(mine)
result = hg.compare({"add": lambda: add_batch(x, y, out=out, grid_limit=groups),
                     "heavy": lambda: heavy(x, y, out=out, grid_limit=groups),
                     "mine": lambda: mine(x, y, out=out, grid_limit=groups)}, bytes_moved=12 * n)
metrics = result.metrics("mine") | mine_occupancy.metrics()
```

```python route=triton
mine_occupancy = hg.occupancy(mine(x, y, out))
result = hg.compare({"add": lambda: add_batch(x, y, out, 16 * simds), "heavy": lambda: heavy(x, y, out),
                     "mine": lambda: mine(x, y, out)}, bytes_moved=12 * n)
metrics = result.metrics("mine") | mine_occupancy.metrics()
```

看输出。mine 的 scratch 那一行写着「没有」，才有 ★2。对比表里「相对 add」那一列：mine 那一行不小于 0.9，才有 ★3。放得下了却还慢，看 mine 住几个 wave、每个 lane 在路上的读：两样都少，一条 SIMD 在路上的读就不够；派几个才够，回去看动手第三段的表。

## 交成绩

<!-- lab:submit -->

## 练习

1. 一组的 wave 越少，LDS 越卡占用率。HIP 版：`hg.occupancy(add_batch, block=64, lds=[16 * 1024, 32 * 1024])`，再把 64 换成 256、1024。Triton 版：`hg.occupancy(add_batch(x, y, out, simds, num_warps=w), lds=[16 * 1024, 32 * 1024])`，`w` 取 1、4、8。先按 $\text{128 KB 放得下几组} \times \text{一组几个 wave} \,/\, \text{4 条 SIMD}$ 自己算，再看输出对不对。kernel 真要用一大块 LDS 时，每组的线程该多还是少？
2. 为了占用率压寄存器，值不值？HIP 版：`hg.occupancy(add_batch, C=[16, 32], bounds=[None, (256, 16)])`，要每条 SIMD 住满 16 个 wave，编译器只能给 96 个 VGPR；再用 `hg.variant(add_batch, C=32, bounds=(256, 16))` 和 `hg.variant(add_batch, C=32)` 各编一份，照挑战的启动方法（`grid_limit=groups`）比耗时。Triton 版：AMD 后端有个启动参数 `waves_per_eu`，作用同 HIP 的第二个数；`add_batch_kernel[(16 * simds,)](x, y, out, n, BLOCK=4096, STAGES=1, num_warps=1, waves_per_eu=16)` 返回的 kernel 交给 `hg.occupancy`，再和不写 `waves_per_eu` 的比耗时。
3. 派得比住得下的多会怎样？用 `hg.residency` 量 heavy 和 mine：HIP 版照动手第三段写 `launches`，heavy、mine 也用 `block=32`；Triton 版照动手第三段，一个用 `BLOCK = 8192` 的 add_batch，一个用 mine 的配置，program 数是 `k * simds // num_warps`（一个 program 有 `num_warps` 个 wave）。heavy 每条 SIMD 最多住几个？$k$ 超过它以后，多派的 wave 要等前面的走了才住得进去，曲线怎么走？

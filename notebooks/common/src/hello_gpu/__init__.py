"""Small reusable teaching API; import once in each notebook, as with d2l."""
from importlib import import_module
from .environment import environment
from .config import settings
from .hip import HIPKernel, compile_kernel, load_ipython_extension
from .paths import artifact_root
from .measurement import Measurement, benchmark, benchmark_batch, summary, plot_times, plot_samples, launch_overhead
from .records import save_record
from .lab import (bench, check, check_card, check_env, check_mm_cost, check_op, check_timer, compare, device_card, peak,
                  race, roofline, rounds, submit, sweep, trace, traffic, warm_cold)
from .assembly import isa
from .rocprof import check_profiler, counters, thread_trace
from .registers import occupancy, residency, variant
from .memory import banks, widths
from .waves import exchanges, lanes
from .gemm import tiles
from .matrix import blas, formats, fragments
from .attention import online, sdpa
from . import stars

__version__ = "0.1.0"
__all__ = ["HIPKernel", "compile_kernel", "load_ipython_extension", "environment",
           "settings", "artifact_root", "Measurement", "benchmark", "benchmark_batch", "summary",
           "plot_times", "plot_samples", "launch_overhead", "save_record",
           # v2 实验室接口（课程规则）
           "device_card", "check", "bench", "peak", "compare", "submit", "stars",
           # 2-1 开工准备：一键检查环境、核对读出的三个数、矩阵乘 CPU 和 GPU 比快慢
           "check_env", "check_card", "race",
           # 2-3 测得准：核对读者写的计时函数、热缓存和冷缓存轮流测
           "check_timer", "warm_cold",
           # 2-4 性能的天花板：用实测峰值画屋顶线、核对读者写的矩阵乘工作量
           "roofline", "check_mm_cost",
           # 2-5 一行 PyTorch 背后：用 torch.profiler 记下一行代码启动的 kernel，存成档案馆收录的 trace
           "trace",
           # 2-6 路线进阶：扫一遍启动配置，先校验再计时，列出组数、wave 数和每个线程算几个
           "sweep",
           # 2-7 少搬一次数据：读写字节计数器，数几行 PyTorch 代码读写了多少字节，再看耗时是不是跟着字节走
           "traffic",
           # 2-8 归约实战：逐轮实验的记录本，每轮先和参考答案比、对了再计时，记下耗时和带宽
           "rounds",
           # 2-11 把算子接回 PyTorch：校验注册好的算子，先过 torch.library.opcheck，再和参考答案比
           "check_op",
           # 3-2 读懂 ISA：把 kernel 编成的汇编按源码一行一行列出来，数一个 wave 同时在路上的读
           "isa",
           # 3-3 硬件计数器与指令追踪：查 rocprofv3，读硬件计数器并和能算出来的数对照，追踪一部分 wave 的每条指令
           "check_profiler", "counters", "thread_trace",
           # 3-4 占用率与寄存器压力：算一条 SIMD 住得下几个 wave、卡在哪样资源，换常数和 launch bounds 再编，量派几个 wave 才够
           "occupancy", "variant", "residency",
           # 3-5 访存进阶：列出一条指令给每个 lane 读写几个字节，按 32 个、64 个 bank 算一个 wave 读写 LDS 要几轮
           "widths", "banks",
           # 3-6 wave 内协作：看每个 lane 拿到的是哪个 lane 的数，数 kernel 里 lane 之间换数的指令（DPP、ds_bpermute……）
           "lanes", "exchanges",
           # 3-7 GEMM 一：每种分块算一笔账（读进来的数用几次、算术强度、LDS、组数），并上实测和占用率
           "tiles",
           # 3-8 GEMM 二：一条 WMMA 算完每个 lane 拿着 D 的哪几个数，几种低精度格式的误差和速度，torch.mm 换用 rocBLAS、hipBLASLt
           "fragments", "formats", "blas",
           # 3-9 Attention：一个 query 的在线 softmax 一块一块地推、核对每一步，F.scaled_dot_product_attention 的几个后端
           "online", "sdpa"]


def __getattr__(name):
    # Optional teaching modules load only when a chapter asks for them. Keeping
    # their APIs under module names also avoids one large, collision-prone facade.
    if name in {"profiling", "learning", "agentlab", "boss", "multiagent", "geak", "trialboss"}:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

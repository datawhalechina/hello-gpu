# Hello GPU · Notebook 动手学习

在云环境中打开一章，读一段解释，看图理解线程与数据，修改 kernel，再运行并观察结果。这套 Notebook 参考 d2l 的组织方式：当前学习的算法留在章节中，重复的编译、计时、画图和记录放在公共包 `hello_gpu` 中。

当前提供 **第 0–8 章和 Part 3 的第 14–17 章，共 13 章**。每章沿用对应教程的标题和小节顺序，按「解释 → 图 → 短代码 → 观察 → 练习」展开，每个章节目录只放一个 Notebook。

## 在已准备好的云环境中学习

选择平台提供的 **Python 3** 内核，打开下面的章节，从上到下运行即可。环境应已提供 ROCm 版 PyTorch、HIP 编译工具、Triton 及公共包的 Python 依赖；学习过程中无需重新安装环境或修改 GPU 架构。

第一段代码中的 `%run ../../common/bootstrap.py` 会加载仓库自带的 `hello_gpu` 源码。它不安装依赖，也不改变显卡或 SDK 配置。请保留 `notebooks/common/` 与章节的相对目录关系；单独下载一个 `.ipynb` 不包含这些公共工具。

修改代码后，可以用 **Restart Kernel and Run All Cells** 检查结果是否依赖此前留下的变量。首次运行 HIP 单元会编译，后续相同源码可以复用缓存。第 0 章的基础单元不要求 GPU，后续 GPU 实验要求当前 Python 内核能够访问 ROCm GPU。

## 新版实验室：关卡对应哪本 Notebook

目录和文件名带关卡编号，按关卡顺序排：`2-forge/` 是铸造城，`3-trial/` 是试炼场，`dungeon/` 是真卡副本。新手村（1-1 到 1-14 和 Boss）在浏览器里做，没有 Notebook，所以没有 `1-` 开头的目录；试炼场的 3-1、3-10 也没有，3-12 还没上线。

| 铸造城 | Notebook |
| --- | --- |
| 2-1 开工准备 | [两条路线共用](2-forge/2-01-your-gpu/2-01-your-gpu.ipynb) |
| 2-2 第一个真 kernel | [HIP](2-forge/2-02-first-real-kernel/2-02-first-real-kernel-hip.ipynb) · [Triton](2-forge/2-02-first-real-kernel/2-02-first-real-kernel-triton.ipynb) |
| 2-3 测得准 | [两条路线共用](2-forge/2-03-trusted-timing/2-03-trusted-timing.ipynb) |
| 2-4 性能的天花板 | [两条路线共用](2-forge/2-04-roofline/2-04-roofline.ipynb) |
| 2-5 一行 PyTorch 背后 | [两条路线共用](2-forge/2-05-behind-pytorch/2-05-behind-pytorch.ipynb) |
| 2-6 路线进阶 | [HIP](2-forge/2-06-route-advanced/2-06-route-advanced-hip.ipynb) · [Triton](2-forge/2-06-route-advanced/2-06-route-advanced-triton.ipynb) |
| 2-7 少搬一次数据 | [HIP](2-forge/2-07-fusion/2-07-fusion-hip.ipynb) · [Triton](2-forge/2-07-fusion/2-07-fusion-triton.ipynb) |
| 2-8 归约实战 | [HIP](2-forge/2-08-reduction-practice/2-08-reduction-practice-hip.ipynb) · [Triton](2-forge/2-08-reduction-practice/2-08-reduction-practice-triton.ipynb) |
| 2-9 Softmax | [HIP](2-forge/2-09-softmax/2-09-softmax-hip.ipynb) · [Triton](2-forge/2-09-softmax/2-09-softmax-triton.ipynb) |
| 2-10 Norm 与融合 | [HIP](2-forge/2-10-norm/2-10-norm-hip.ipynb) · [Triton](2-forge/2-10-norm/2-10-norm-triton.ipynb) |
| 2-11 把算子接回 PyTorch | [HIP](2-forge/2-11-torch-integration/2-11-torch-integration-hip.ipynb) · [Triton](2-forge/2-11-torch-integration/2-11-torch-integration-triton.ipynb) |
| 2-12 Agent 的工具箱 | [两条路线共用](2-forge/2-12-agent-tools/2-12-agent-tools.ipynb) |
| 2-13 可靠的优化闭环 | [两条路线共用](2-forge/2-13-reliable-loop/2-13-reliable-loop.ipynb) |
| Boss 铸造城毕业考 | [HIP](2-forge/2-boss/2-boss-hip.ipynb) · [Triton](2-forge/2-boss/2-boss-triton.ipynb) |

| 试炼场 | Notebook |
| --- | --- |
| 3-2 读懂 ISA | [HIP](3-trial/3-02-read-isa/3-02-read-isa-hip.ipynb) · [Triton](3-trial/3-02-read-isa/3-02-read-isa-triton.ipynb) |
| 3-3 硬件计数器与指令追踪 | [两条路线共用](3-trial/3-03-counters-trace/3-03-counters-trace.ipynb) |
| 3-4 占用率与寄存器压力 | [HIP](3-trial/3-04-occupancy/3-04-occupancy-hip.ipynb) · [Triton](3-trial/3-04-occupancy/3-04-occupancy-triton.ipynb) |
| 3-5 访存进阶 | [HIP](3-trial/3-05-memory-advanced/3-05-memory-advanced-hip.ipynb) · [Triton](3-trial/3-05-memory-advanced/3-05-memory-advanced-triton.ipynb) |
| 3-6 wave 内协作 | [HIP](3-trial/3-06-wave-cooperation/3-06-wave-cooperation-hip.ipynb) · [Triton](3-trial/3-06-wave-cooperation/3-06-wave-cooperation-triton.ipynb) |
| 3-7 GEMM 一 | [HIP](3-trial/3-07-gemm-tiling/3-07-gemm-tiling-hip.ipynb) · [Triton](3-trial/3-07-gemm-tiling/3-07-gemm-tiling-triton.ipynb) |
| 3-8 GEMM 二 | [HIP](3-trial/3-08-gemm-matrix-cores/3-08-gemm-matrix-cores-hip.ipynb) · [Triton](3-trial/3-08-gemm-matrix-cores/3-08-gemm-matrix-cores-triton.ipynb) |
| 3-9 Attention | [HIP](3-trial/3-09-attention/3-09-attention-hip.ipynb) · [Triton](3-trial/3-09-attention/3-09-attention-triton.ipynb) |
| 3-11 多 Agent | [两条路线共用](3-trial/3-11-multi-agent/3-11-multi-agent.ipynb) |
| Boss 试炼场毕业考 | [HIP](3-trial/3-boss/3-boss-hip.ipynb) · [Triton](3-trial/3-boss/3-boss-triton.ipynb) |

| 真卡副本 | Notebook |
| --- | --- |
| 行求和与列求和 | [HIP](dungeon/row-col-sum/row-col-sum-hip.ipynb) · [Triton](dungeon/row-col-sum/row-col-sum-triton.ipynb) |
| Top-K | [HIP](dungeon/top-k/top-k-hip.ipynb) · [Triton](dungeon/top-k/top-k-triton.ipynb) |
| GELU / SiLU 融合 | [HIP](dungeon/gelu-silu-fusion/gelu-silu-fusion-hip.ipynb) · [Triton](dungeon/gelu-silu-fusion/gelu-silu-fusion-triton.ipynb) |
| LayerNorm 变体 | [HIP](dungeon/layernorm-variants/layernorm-variants-hip.ipynb) · [Triton](dungeon/layernorm-variants/layernorm-variants-triton.ipynb) |
| 卷积（implicit GEMM） | [HIP](dungeon/implicit-gemm-conv/implicit-gemm-conv-hip.ipynb) · [Triton](dungeon/implicit-gemm-conv/implicit-gemm-conv-triton.ipynb) |
| 量化矩阵乘 | [HIP](dungeon/quantized-matmul/quantized-matmul-hip.ipynb) · [Triton](dungeon/quantized-matmul/quantized-matmul-triton.ipynb) |
| 稀疏矩阵向量乘 | [HIP](dungeon/spmv/spmv-hip.ipynb) · [Triton](dungeon/spmv/spmv-triton.ipynb) |
| 排序 | [HIP](dungeon/sort/sort-hip.ipynb) · [Triton](dungeon/sort/sort-triton.ipynb) |

这些 Notebook 由 `src/<区域>/<slug>.md` 生成（`npm run nb:build`），要改就改源文件；格式见 [07 实验室规范](../docs/lab/index.md)。在哪个平台跑、怎样从零准备到跑通第一个环境检查，见[实验环境指南](../docs/handbook/setup/index.md)。

## 章节入口

| 篇 | Notebook | 动手内容 |
| --- | --- | --- |
| Part 0：入门与硬件速通 | [第 0 章 写给读者的话](part0-intro/chapter0/chapter0.ipynb) | 认识学习路线、环境与实验记录 |
| Part 0：入门与硬件速通 | [第 1 章 环境准备](part0-intro/chapter1/chapter1.ipynb) | 检查当前 Python、GPU、PyTorch 与最小 HIP 计算 |
| Part 0：入门与硬件速通 | [第 2 章 编程模型与 wavefront 执行](part0-intro/chapter2/chapter2.ipynb) | 手算线程下标，用 kernel 检查边界与条件分支 |
| Part 0：入门与硬件速通 | [第 3 章 数据存储与访问](part0-intro/chapter3/chapter3.ipynb) | 跟踪地址、访问与 block 内共享同步 |
| Part 0：入门与硬件速通 | [第 4 章 第一个程序 + 性能分析](part0-intro/chapter4/chapter4.ipynb) | 写 HIP Vector Add，用 Tensor 调用、校验和测量 |
| Part 1：Profiling 实战 | [第 5 章 benchmark 与可信计时](part1-profiling/chapter5/chapter5.ipynb) | 比较单次 event 与批平均，保留计时样本 |
| Part 1：Profiling 实战 | [第 6 章 用 rocprof 找到慢在哪里](part1-profiling/chapter6/chapter6.ipynb) | 比较线程分工、采集 trace、扫描每线程工作量 |
| Part 1：Profiling 实战 | [第 7 章 读懂 Roofline 图](part1-profiling/chapter7/chapter7.ipynb) | 计算算法工作量，画当前测量与参考线 |
| Part 2：经典算子与 Kernel 实战 | [第 8 章 Element-Wise：逐元素算子](part2-kernels/chapter8/chapter8.ipynb) | 比较 HIP 与 Triton 的受控修改，记录负结果 |
| Part 3：算子优化 Agent | [第 14 章 Agent 入门](part3-agent/chapter14/chapter14.ipynb) | 手动注册工具、构造调用、处理错误与反馈 |
| Part 3：算子优化 Agent | [第 15 章 工具封装](part3-agent/chapter15/chapter15.ipynb) | 修改可见 Triton kernel，检查答案、计时与配对裁决 |
| Part 3：算子优化 Agent | [第 16 章 Agent 设计](part3-agent/chapter16/chapter16.ipynb) | 逐步执行候选闭环，观察状态与接受判定 |
| Part 3：算子优化 Agent | [第 17 章 多轮优化实战](part3-agent/chapter17/chapter17.ipynb) | 自动尝试、选择一轮查看证据、独立复测与在线模型选读 |

章节与正文的映射保存在 [chapters.json](chapters.json)。想先体验完整流程，可以从第 4 章开始，再回到前面的线程与数据章节。

## 在 Notebook 中写 HIP

初始化公共工具后，HIP 单元只保留当前学习的函数：

```cpp
%%hip vector_add --entry vector_add
__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
```

随后直接传入 PyTorch Tensor：

```python
a = torch.randn(4097, device="cuda", dtype=torch.float32)
b = torch.randn_like(a)
c = vector_add(a, b, block=256)
torch.testing.assert_close(c, a + b)
```

`cuda` 是 ROCm 版 PyTorch 沿用的接口名称。公共包编译 HIP 源码，取得 Tensor 管理的显存地址，并在当前 PyTorch 设备和 stream 上启动 kernel。编译目标默认从当前 GPU 读取，不在章节源码中固定某个 `gfx` 架构。

当前调用约定是 `binary_f32`：两个同形状、连续的 FP32 GPU 输入，一个同形状输出，以及元素个数 `int n`。它负责前向计算，不自动推断任意 kernel 的输出形状，也没有提供 autograd 或 `torch.compile` 规则。

## Part 3 的学习方式

四章使用同一个向量加法任务，先手动调用工具，再搭建循环，最后观察多轮尝试。kernel 源码、工具注册和最小循环留在章节中；`hello_gpu.agentlab` 负责结果卡、真实样本图和记录浏览，评测与接受规则复用 `code/part3-agent/`。请保留仓库中的这个后端目录；仅复制 `notebooks/` 不包含完整的 Part 3 运行代码。

第 14 章的工具调用例子不要求 GPU。第 15–17 章使用 ROCm PyTorch 与 Triton，结果来自当前设备，不预设提速。任务使用 FP16 的三 Tensor 输入/输出约定，与前面 HIP `binary_f32` 入口分别定义。

默认运行全部单元使用手写动作和教学策略，不调用在线模型。第 17 章 17.7 节将在线实验分成配置、检查和运行三步，逐项说明 `KERNEL_AGENT_MODEL`、`KERNEL_AGENT_API_BASE`、`KERNEL_AGENT_API_KEY` 和服务扩展参数的填写方法，并提供 OpenAI 兼容接口与 DeepSeek 的配置示例。密钥通过隐藏输入框填入当前 Python 内核，重启内核后重新配置，不写进 Notebook。在线入口默认关闭，启用前需提供 LiteLLM；Part 3 的环境声明包含这项依赖，第 17 章也给出了缺少依赖时的安装方法。

结果记录在 `notebooks/.artifacts/agent/` 下，每次创建实验使用独立目录。失败候选、每次评测输入和完整返回都保留；学习页面先展示正确性、时间、裁决和原因，详情可展开。公开 Notebook 保持空输出，真实执行副本由维护入口单独保存。

## 调整实验参数

输入规模、block 大小、预热次数和重复次数集中在 [config.toml](config.toml)。章节用 `gpu.settings()` 读取配置；修改后重新运行相关单元，让输入、正确性检查与测量使用同一组条件。

性能结果应结合当前硬件、软件版本与计时范围阅读。当前真实实验基线是 Radeon RX 9070 XT、ROCm 10.0、原生 Ubuntu 24.04；其他设备以自己的计算和测量结果为准。Roofline 微基准参考不等于硬件峰值，算法有效带宽也不等于物理显存流量。Profiler 是否可用需要单独检查，云环境提供 GPU 不自动保证开放性能计数器。

## 文件组织

```text
notebooks/
├── common/
│   ├── bootstrap.py                # 加载仓库中的公共包
│   ├── src/hello_gpu/              # HIP 编译、测量、图表与记录
│   └── tests/
├── part0-intro/chapter0–chapter4/   # 每章一个 Notebook
├── part1-profiling/chapter5–chapter7/
├── part2-kernels/chapter8/
├── part3-agent/chapter14–chapter17/
├── assets/                         # 可编辑图源与 PNG 转换缓存
├── config.toml
├── chapters.json
└── tools/                          # 生成与维护入口
```

图片使用 PNG/JPEG 附件嵌入 Notebook。SVG 作为可编辑源文件保留，生成时转成 PNG；学习者打开 Notebook 不需要图片转换工具。图源变更后重新生成，需要作者安装 librsvg 提供的 `rsvg-convert`。

## 维护者入口

已预装依赖的学习环境无需执行本节。维护者需要自行准备 GPU 环境时，可以参考[正文第 1 章](../docs/part0-intro/chapter1/index.md)与[附录 B](../docs/appendix/appendix-b-switch-gpu/index.md)。现有环境配置工具支持按实际 GPU 架构安装 Part 0–2 的依赖；配置完成后可用 `tools/serve.sh` 启动 Jupyter，或用 `tools/connect.py` 建立连接。

生成源位于 `tools/build_part0.py`、`build_part1.py`、`build_part2.py`、`build_part3.py`。修改这些文件后重新生成，避免下一次生成覆盖仅编辑过的输出文件。静态检查入口为：

```bash
python3 notebooks/tools/check_notebooks.py
```

真实 GPU 执行可以在已激活的对应环境中用 `tools/execute.py` 逐章完成。运行数据写入被 Git 忽略的 `.artifacts/`，不会写回公开 Notebook。静态 CI 不能替代 GPU 计算、计时与 profiler 的真实验证。

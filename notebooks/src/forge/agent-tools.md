# 2-12 Agent 的工具箱：工具封装与守门（实验室）

<!-- lab:header -->

## 准备

这一关给 Agent 造一套工具：编译、校验、计时、分析。工具在真卡上运行，Agent 改的是你这条路线的源码。先选路线，再跑一键检查。

```python
import hello_gpu as hg
from hello_gpu import agentlab

ROUTE = "hip"  # Agent 改哪条路线的源码；你走 Triton 路线就改成 "triton"
env = hg.check_env()
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 路线看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 路线看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

三段：先把工具逐个调用一遍，看 Agent 拿到的是什么；再交三份各有一处毛病的源码，看失败时的反馈；最后回放一段录好的 Agent 轨迹，看它怎样照着反馈改源码。工具为什么这样封装，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/agent-tools/)。

### 逐个调用工具

工具箱把任务定死：2-7 的融合 bias + GELU，七种形状校验，16384×4096 计时。Agent 只能交源码，形状、次数、误差都不归它改。打印出来的说明，就是 Agent 拿到的工具说明书。

```python
tools = agentlab.Toolbox(ROUTE)  # 每次调用工具，都在一个新进程里运行候选
tools
```

Agent 的起点是 2-7 动手里的加偏置 kernel：名字改成了本任务的入口 `bias_gelu`，还没有 GELU。先编译它。

```python
print(tools.start)
tools.compile(tools.start)
```

看最后那段 JSON：这就是 Agent 读到的观察。`ok` 是 true，`compile_s` 是编译用了几秒（Triton 版是第一次启动、触发编译的那一下）；HIP 版还有 `cached`：这份源码以前编译过没有。HIP 第一次编译要编一个 PyTorch 扩展，要等一会儿。

再校验：

```python
tools.check(tools.start)
```

看 `reason`、`shape`、`index`、`expected`、`got`。reason 是 wrong_value：第一个形状 1×4096 的第 0 个元素就不对，参考答案是 `GELU(x + bias)`，算出来的是 `x + bias`。

再计时：

```python
tools.bench(tools.start)
```

bench 先过校验：没过就不计时，交回的还是校验的失败，没有耗时。这道门挡住的是「先测出一个很快的数，后来才发现它算错了」。

### 失败时拿到什么

三份源码各有一处毛病：编译不过；没有边界检查；偏置没取模（2-7 讲过的那个错）。逐个交给 check：

```python
seen = {name: tools.check(source) for name, source in tools.faults.items()}
agentlab.table(seen)
```

看每一行停在哪一步、reason 是什么。编译不过的停在编译，给出源码里的行号；没有边界检查的是 out_of_bounds，写到了 out 后面；偏置没取模的是 wrong_value，第一行对，从第 1 行第 0 列开始错。

同一个编译错误，原始的报错长这样：

```python
tools.raw(seen["编译不过"])  # 编译器、Python 的报错原文
seen["编译不过"]  # 交给 Agent 的观察
```

原始输出里有编译器的全部报错和调用栈。交给 Agent 的观察只挑出第一条错、它在源码里的行号和那一行代码：大模型按 token 计费，上下文有长度上限，几十行日志也容易把它带偏。

### 让 Agent 来改

Agent 的「思考」要调用大模型。这里不调用：读一段录好的轨迹，每一步照录的思考给出行动，工具在你的卡上重新调用一遍。现在这份是示意轨迹，思考是教程作者照工具的观察写的，以后会换成大模型在真卡上的录制。

```python
run = agentlab.replay(tools)
```

看每一步的「思考 → 行动 → 观察」，Agent 只看得到观察里的字段。它从 wrong_value 知道要补 GELU，从 compile_error 的行号找到写错的那一行，从 out_of_bounds 的 `"after": 72` 想到边界检查丢了。哪一步你的卡上和录制时不一样，会标出来。

`run.final` 是它交上来的源码：

```python
print(run.final)
```

## 挑战

两件事：先写分析工具，把测量出的数变成 Agent 照着做的结论；再用它量一量 Agent 交的 kernel。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/agent-tools/)的任务卡上。

### 写分析工具

bench 只给耗时，Agent 不知道这个数算快还是慢。要和 torch 的分步写法 `F.gelu(x + bias)` 比，也要和能追的上限比：拷贝一遍 `x` 读一遍、写一遍，搬的字节和这个算子差不多，又不做计算，就是上限（2-7 的 ★3 也拿它比）。

`tools.measure(source)` 先过校验，再在同一个进程里量这三个：观察里的 `median_ms` 是这一版的耗时中位数，`torch_ms` 是分步写法的，`copy_ms` 是拷贝的，都是毫秒。没过校验时，它和 bench 一样交回校验的失败。

`analyze(m)` 拿到测量的观察 `m`，交回分析的观察。改标了 TODO 的两处：没量出数时把 `m` 原样交回（守门：失败不分析，Agent 才看得到原因）；`vs_copy` 是拷贝的耗时除以这一版的耗时。

```python
def analyze(m):  # m：tools.measure 交回的观察
    if not m["ok"]:
        return ...  # TODO：没量出数，把 m 原样交回，不做分析
    vs_copy = ...  # TODO：拷贝的耗时 m["copy_ms"] ÷ 这一版的耗时 m["median_ms"]
    return {"ok": True, "tool": "analyze", "median_ms": m["median_ms"],
            "vs_torch": m["torch_ms"] / m["median_ms"],  # 大于 1：比 torch 的分步写法快
            "vs_copy": vs_copy, "near_roof": vs_copy >= 0.8}  # 到 0.8 算贴近屋顶

checks = agentlab.check_analyze(analyze)
```

`check_analyze` 拿六个样例核对它：两个没量出数的观察要原样交回，四个量出数的，vs_torch、vs_copy、near_roof 要和工具箱自带的分析一致。样例的数是编的，只看算得对不对。六个全 ✓ 才拿得到 ★1；TODO 原样时六个都 ✗。

### 量一量 Agent 交的 kernel

`tools.use(analyze)` 把你的函数封装进工具箱：Agent 调用 `analyze(source)` 时，工具箱先测量，再把测量的观察交给它。你的函数出错，Agent 拿到的也是一个说明原因的观察，不会让它停下。

```python
tools.use(analyze)
tools.analyze(run.final)
```

看 vs_torch 和 vs_copy：vs_torch 不小于 1.5 才有 ★2，vs_copy 不小于 0.8 才有 ★3。TODO 原样时这里交回的是分析函数出错的观察（reason 是 exception），测量照样做了。交成绩用的是这次测量的数：

```python
metrics = tools.metrics()  # median_ms、p10_ms、p90_ms、gbps、torch_ms、copy_ms
metrics
```

## 交成绩

<!-- lab:submit -->

## 练习

1. 用你自己的大模型当 Agent：`mine = agentlab.run_agent(tools, base_url="https://<服务商>/v1", model="<模型名>")`，地址和模型名照服务商的文档填，接口要兼容 OpenAI 的 chat completions 和工具调用。Key 用 getpass 现场输入，只发给 base_url，不保存；最多请求 12 次，费用按服务商算。它会调用你写的 analyze：拿到 near_roof 以后，它怎么收尾？和回放比，它在哪一步摔跤、一共调用了几次工具？`mine.save("my-run.json")` 存下来，以后 `agentlab.replay(tools, "my-run.json")` 不请求大模型也能再看一遍。
2. 只在大数据上出错的候选：HIP 路线运行 `tools.bench(run.final.replace("if (i < n)", "if (i < n && i < (1 << 20))"))`，Triton 路线运行 `tools.bench(run.final.replace("mask = offsets < n", "mask = (offsets < n) & (offsets < (1 << 20))"))`。七种形状最大的才 26 万个元素，校验全过；它停在哪一步，reason 是什么，第一个出错的是第几个元素？bench 计时以后为什么还要再算一遍、再对一遍？
3. 工具的成本：`[(o["tool"], o.get("seconds")) for o in tools.calls]` 列出这一关每次调用用了几秒。哪几次最慢，慢在编译、校验还是计时？一个 Agent 改一版源码要调用两三次工具，给它 20 版的预算，大概要等多久？

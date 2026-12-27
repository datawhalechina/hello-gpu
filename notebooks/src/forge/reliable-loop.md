# 2-13 可靠的优化闭环：候选、裁决与停止（实验室）

<!-- lab:header -->

## 准备

这一关接着用 2-12 的工具箱，在它外面套一个闭环：Agent 只管交候选，收不收、停不停由闭环按真卡上的证据决定。先选路线，再跑一键检查。

```python
import statistics

import hello_gpu as hg
from hello_gpu import agentlab

ROUTE = "hip"  # Agent 改哪条路线的源码；你走 Triton 路线就改成 "triton"
env = hg.check_env()
tools = agentlab.Toolbox(ROUTE)  # 2-12 的工具箱：任务还是融合的 bias + GELU
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 路线看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 路线看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

三段：先量噪声，看同一份源码自己和自己比能差多少；再看只测了一种形状的「正确」；最后一步一步执行候选闭环。为什么这样裁决，看[关卡页](https://datawhalechina.github.io/hello-gpu/forge/reliable-loop/)。

### 噪声有多大

闭环的起点是 Agent 的第一版：七种形状都对，GELU 那一行却按 double 算（2-7 练习 2 量过它慢多少）。

```python
loop = agentlab.Loop(tools)  # 当前版本是起点，台账是空的
print(loop.start)
```

先像 Agent 那样，用 bench 把它测三次，每次都在一个新进程里。HIP 路线第一次要编译，要等一会儿。

```python
runs = [tools.bench(loop.start)["median_ms"] for _ in range(3)]
runs
```

看三个中位数。源码一个字没改，拿其中两次一比，就能「测出」快慢。

再在一个进程里让它和自己比：连着调用两次算一对，每次调用之后等 GPU 空下来，一共 30 对。

```python
loop.noise()
```

看 p10、p90 和噪声带。每一对的「改进」是 $(\text{前} - \text{后}) \,/\, \text{前}$；同一份源码，八成配对的「改进」都在 $\pm \text{噪声带}$ 以内。候选比当前版本快的幅度超出它，才不像噪声。

### 只测了一个形状的「正确」

Agent 交的第一个候选，把取模 `i % cols` 换成了位与 `i & (cols - 1)`：`cols` 是 2 的幂时两者相等，位与只要一条指令。它说在计时用的 16384 × 4096 上核对过。

```python
plan = agentlab.recorded(ROUTE)  # 录好的 Agent 候选：思考、改了什么、源码，不调用大模型
fast = plan.candidates[0]["source"]
one = tools.only([16384, 4096])  # 只在这一种形状上校验：Agent 就是这么核对的
one.check(fast)
```

看 passed 和 total：1/1，在这种形状上它确实对。再用七种形状校验：

```python
tools.check(fast)
```

看 shape 和 index：1×4096 也过了，3×1000 上第 8 个元素开始不对。$1000 - 1 = 999$，二进制是 1111100111，第 3 位是 0：`8 & 999` 得 0，第 8 列读成了第 0 列的偏置。

### 逐步执行候选闭环

一个候选进闭环，要走四步：在七种形状上校验；和当前版本在一个进程里配对测 30 对，谁先谁后每轮换一次；配对改进的中位数超出噪声带才收；记进台账，再看停不停。一次交一个：

```python
loop.step(plan)  # 第 1 个候选：取模换成位与
```

看裁决：没过校验就不计时，当前版本不变。最后那段 JSON 是交回给 Agent 的观察。

```python
loop.step(plan)  # 第 2 个：给编译器加提示（HIP 是 __restrict__，Triton 是对齐和连续的提示）
```

看 Agent 的思考：它 bench 了一次，觉得快了一点。再看配对改进的中位数、噪声带和「候选快的有几对」：这一处改动碰不到这个算子要搬的字节，多半落在噪声带里。

```python
loop.step(plan)  # 第 3 个：GELU 按 float 算
```

看配对改进的中位数和「候选快的有几对」：超出噪声带就收下，当前版本换成这一版，后面的候选都和它比。

```python
loop.run(plan)  # 接着交，直到闭环说停，或者录好的候选交完
loop.table()
```

看停下的理由。$\text{拷贝一遍 x 的耗时} \,/\, \text{当前版本的耗时}$ 到了 0.8，闭环就停：这个算子归带宽管，再改也快不了多少。没到 0.8，第 4 个候选还会交上来。

## 挑战

两件事：先写裁决函数，再用它跑一遍闭环、复测。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/forge/reliable-loop/)的任务卡上。

### 写裁决

闭环把一个候选的证据 `e` 交给裁决函数。`e["pairs"]` 是 30 对 (当前版本 ms, 候选 ms)，一个进程里轮流测的；`e["noise"]` 是同一轮里当前版本自己和自己比的噪声带。改标了 TODO 的两处：每一对的改进是 $(\text{当前版本} - \text{候选}) \,/\, \text{当前版本}$；改进的中位数超出噪声带才收。

```python
def decide(e):  # e["pairs"]：[(当前版本 ms, 候选 ms), …]；e["noise"]：噪声带
    gains = ...  # TODO：每一对的改进：(当前版本 − 候选) ÷ 当前版本
    middle = statistics.median(gains)
    return ...  # TODO：middle 超出噪声带 e["noise"] 才收，交回 True 或 False

checks = agentlab.check_decide(decide)
```

`check_decide` 拿七个样例核对它：自己和自己比、噪声带里的「加速」、真加速、更慢、偶尔一次很慢、测着测着降频、改进差一点到噪声带。耗时是编的，只看收不收。七个全 ✓ 才拿得到 ★1；TODO 原样时七个都 ✗。

### 用你的裁决跑一遍闭环

新建一个闭环，收不收交给你写的函数，把录好的候选从头交一遍：

```python
mine = agentlab.Loop(tools)
mine.use(decide)
mine.run(agentlab.recorded(ROUTE))
```

看台账和停下的理由，和动手里的闭环比一比。停下以后复测：新进程里，最终版本和起点配对测 30 对，最终版本再过一遍七种形状，再量拷贝一遍 `x`。

```python
mine.finish()
metrics = mine.metrics()  # start_ms、median_ms、p10_ms、p90_ms、gbps、copy_ms
```

看「起点 ÷ 最终」和「拷贝 ÷ 最终版本」：$\text{起点} \,/\, \text{最终}$ 不小于 1.2 才有 ★2，$\text{拷贝} \,/\, \text{最终版本}$ 不小于 0.8 才有 ★3。TODO 原样时，裁决函数每次都出错，一个候选也收不下，复测是起点自己和自己比。

## 交成绩

<!-- lab:submit -->

## 练习

1. 用你自己的大模型当 Agent：`online = agentlab.run_loop(agentlab.Loop(tools), base_url="https://<服务商>/v1", model="<模型名>")`，地址和模型名照服务商的文档填，接口要兼容 OpenAI 的 chat completions 和工具调用。它能用 compile、check、bench 自己试，用 propose 把候选交给闭环；Key 用 getpass 现场输入，只发给 base_url，不保存；最多请求 12 次，费用按服务商算。它交了几个候选、各是什么裁决？有没有拿一次 bench 的数说「快了」？闭环停在哪条规则上？`online.save("my-loop.json")` 存下来，以后 `agentlab.Loop(tools).run(agentlab.recorded(ROUTE, "my-loop.json"))` 不请求大模型也能回放。
2. 耐心给小了：`agentlab.Loop(tools, patience=2).run(agentlab.recorded(ROUTE))`。第 3 个候选还轮得到吗？耐心和预算（`budget`）各该给多少，看什么定？
3. 不要噪声带：`lazy = agentlab.Loop(tools)`，`lazy.use(lambda e: statistics.median([(a - b) / a for a, b in e["pairs"]]) > 0)`，再 `lazy.run(agentlab.recorded(ROUTE))`。新建闭环再跑一遍。第 2 个候选两遍都收没收？收下一个假加速以后，后面的候选和谁比？

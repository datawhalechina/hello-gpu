# 3-12 GEAK 剖析与复现：工业级算子优化 Agent（实验室）

<!-- lab:header -->

## 准备

这一关拆开 AMD 的 GEAK（[仓库](https://github.com/AMD-AGI/GEAK)，Apache-2.0），只看它的单 kernel 流程 kernel_workflow；面向推理服务的端到端流程 e2e_workflow 不在本书范围。版本钉在 v4.3.0（2026-11-16 发布），任务是它的官方示例 knn。GEAK 的 README 要求以 `IS_SANDBOX=1 claude --dangerously-skip-permissions` 启动 Claude Code，大模型能在机器上执行任何命令，所以这本 Notebook 只在容器里启动它。

```python
import hello_gpu as hg
from hello_gpu import geak

env = hg.check_env()  # 交成绩时要读这张卡
box = geak.sandbox()  # GEAK 在哪儿跑：docker 新开的容器，或者本来就是容器的实例
```

看输出里两处。前三项都是 ✓ 才能交成绩；HIP、Triton 那几行不要紧，GEAK 和它要的编译工具都在容器里。再看最后一行的「→」：有 docker 就新开容器；没有 docker、这里本身是容器（云平台的实例）时，后面建 `Run` 要写 `engine="here"`；两样都没有就不启动 GEAK，动手第一段和挑战的收尾照样能做。

## 动手

三段：先拆开 kernel_workflow 的一轮，看每个环节在源码的哪一行、和 3-11 的团队差在哪；再在容器里用小预算跑官方示例；最后读这次运行，和你的团队并排比。为什么这样设计，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/geak/)。

### 拆开一轮

GEAK v4 把流程交给代码：预算循环、派活、验证、停止条件写在 JavaScript 里（kernel_workflow/kernel_lane.js），大模型只在要做判断的地方被调用，交回结构化的 JSON（[GEAK v4 的介绍](https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html)）。3-11 的团队就是照这个分工缩小的。

```python
geak.anatomy()  # 每个环节：GEAK 怎么做、在 v4.3.0 源码的哪一行、3-11 的团队怎么做
```

看「验证」「哪些算数」「换不换」三行。GEAK 的工程师自己也测，可它自报的加速比不算数：只认 verify_engineer 在干净的工作区重放补丁、和真起点比出来的几何平均；换上的门槛是比累计最优快 2%，不是噪声带。最后一行说的是这张卡：RX 9070 XT 和 GEAK 验证过的 Radeon AI PRO R9700 同是 gfx1201，可 GEAK 按型号名认卡（scripts/gpu_identity.py），认不出的 gfx1201 屋顶线记为未知，提到峰值的方向会被代码滤掉。RX 9070 XT 不在 GEAK 的验证名单里，一次运行能不能跑完 [待实测]。

### 在容器里跑官方示例

官方示例 examples/tasks/knn 是 HIP 写的 k 近邻（Python 包装来自 OpenMMLab 的 mmcv）：每个线程拿一个查询点，扫一遍所有点，用一个开了 100 格的堆留下最近的 k 个。它的任务脚本在 5 个形状上校验，计时 15 个用例（每个形状 3 种用法）。预算给 2 个方向（GEAK 默认 6），够跑一到两轮。

```python
run = geak.Run(budget=2)  # 准备工作目录和容器里的启动脚本 run.sh；同一个预算再建一次还是这一次运行
run
```

看「容器里依次做」那一行：取 GEAK 的源码、装它的依赖、装 Claude Code、开跑，全在容器里；docker 只挂工作目录，只交 GPU 的两个设备节点。Key 只经过环境变量交给容器，不写进文件和命令行。也可以把打印出的 docker 命令贴到终端里自己跑。

```python
run.start()  # 在容器里启动，马上返回；Key 现场输入，直接回车就不启动
```

启动以后不用守着。GEAK 每一轮都要启动好几个子 Agent：定方向、每个方向的工程师和 verify、写记忆各一个，两个以上通过验证时还有 Integrator；每个子 Agent 都是一段会用工具的 Claude Code 会话。一次运行要多久、花多少钱 [待实测]。最长跑 `hours` 小时（默认 3），到时间就停；要提前停，运行 `run.stop()`。

```python
run.status()  # 做到哪一步了
```

看「最近一步」和「GEAK：第几轮」。状态变成「跑完了」以后，从下一段接着往下运行。

### 读这次运行，和你的团队比

GEAK 一边跑，一边把每个子 Agent 交回工作流的结果记进运行轨迹（GEAK/exp/geak_trace_<runId>.json）；Director 的最终验证另外写在评测目录的 director_validation.json 里。

```python
result = geak.load(run)  # 每轮的方向、工程师自报、verify 重测、合并、换没换、Director 的结论
result.table()
```

看「工程师自报」和「verify 重测」两列差多少，再看最后两列：「结论（按规则推）」是照 kernel_lane.js 的规则从 verify 的数推出来的，「TechLead 写进台账的」是大模型自己写的 confirmed、partial、dead_end。3-11 的团队里，台账的结论由编排器写。

```python
result.notes()  # TechLead 最后一轮写的洞察黑板
geak.compare(result)  # 和 3-11 的团队并排比
```

看「谁量、和谁比」「换上的门槛」「最后一关」三行。两边的骨架一样：大模型出主意，代码按测量定去留。差别在量法和门槛：你的团队在一个进程里配对比、过噪声带才收；GEAK 让另一个 Agent 按任务的计时脚本重测，比累计最优快 2% 才换，最后再由 Director 从头验一遍。

## 挑战

两件事：先照源码写出 GEAK 一轮的收尾，再在容器里复测 GEAK 交出的版本。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/geak/)的任务卡上。

### 写 GEAK 一轮的收尾

一轮的工程师和 verify 都跑完以后，kernel_lane.js 第 3157–3234 行决定这一轮的结果：哪些候选算数、谁是赢家、换不换。`results` 里每条候选有 `claimed`（工程师自报）、`status` 和 `correctness`（verify 的结论）、`verified`（verify 和真起点比的几何平均）；Integrator 合并出更快的版本时，里面多一条 `integrated`。`best` 是这一轮之前的累计最优，起点是 1.0。改标了 TODO 的三处：

```python
def settle(results, best, min_improve=0.02):  # GEAK 一轮的收尾，照 kernel_lane.js 第 3157–3234 行
    counted = [r for r in results if ...]  # TODO：status 是 "verified"、correctness 是 "pass"、verified 大于 1.0
    winner = ...  # TODO：counted 里 r["verified"] 最大的那条；counted 是空的就是 None
    commit = ...  # TODO：有赢家，并且 winner["verified"] 大于 best * (1 + min_improve)
    return winner, commit

checks = geak.check_settle(settle)
```

`check_settle` 用八个样例核对它：自报和重测对不上、最快的那个算错了、都不比起点快、补丁打不上、没超过累计最优、只快了 1.25%、两个都算数、Integrator 合并得更快。候选和累计最优都是编的，不调用大模型、不用 GPU。八个全 ✓ 才拿得到 ★1；TODO 原样时八个都 ✗，因为换不换交回的是 `...`。

```python
result.replay(settle)  # 拿这次运行的每一轮核对：你的收尾和 GEAK 实际换没换、换上的是谁
```

看每一轮的 ✓、✗。这一步核对的是真数据：verify 交回的数、GEAK 实际的提交。还没跑 GEAK 时，它只打印没有可核对的轮。

### 在容器里复测 GEAK 的交付

Director 已经重测过一次，可它是在打上补丁的任务目录里跑任务自己的计时脚本：补丁要是连计时脚本也改了，GEAK 默认不拦（roles/director.md 里的 GEAK_FREEZE_HARNESS 默认关）。这一步换成你的协议：起点和 GEAK 的最终版本在同一个进程里，先和 CPU 的参考答案比，再交替配对计时。GEAK 改过的源码和 Python 包装也是大模型写的，所以复测也在容器里跑。

```python
rep = geak.reproduce(result)  # 新开容器：15 个用例，每个配对测 30 对
metrics = rep.metrics()  # start_ms、median_ms、speedup、geak_speedup
rep.table()
```

看「你复测的加速比」和「Director 报的」两列。起点 ÷ 最终不小于 1.2 才有 ★2；你复测的加速比不低于 Director 报的 90% 才有 ★3，Director 判 TechLead 报的数也用这条线。没跑 GEAK、或者复测时有用例算错，`metrics` 是空的，交上去只算 ★1。

## 交成绩

<!-- lab:submit -->

## 练习

1. 预算翻倍：`run4 = geak.Run(budget=4)`（新的工作目录），`run4.start()`，跑完以后 `geak.compare(geak.load(run4))`。多出来的两个方向派去了哪？第 2 轮的 TechLead 读到的黑板里有什么？换上的次数、复测的加速比跟着预算涨了吗？GEAK v4 的介绍里有一张预算和加速比的曲线，那是 MI300X 一类的机器上一组 head kernel 的数，不是 knn。
2. 把 3-11 的团队也放进表里：`from hello_gpu import agentlab, multiagent`，`team = multiagent.Team(agentlab.Toolbox("hip"))`，`team.run(multiagent.recorded("hip"))`，再 `geak.compare(result, team)`。两边每请求一次大模型都带了什么？你的团队每次是一段新对话、没有工具；GEAK 的每个子 Agent 是一段带工具的 Claude Code 会话，自己读文件、编译、测量。哪一种更省、哪一种更不容易被骗？
3. 加一个 GEAK 的校验没覆盖到的形状：官方示例只校验 5 个形状，k 最大是 10，可原来的 kernel 支持 k 到 100。`geak.reproduce(result, extra=[(2, 2048, 128, 32)])` 再复测一次，加的形状只校验、不计时、不进成绩。GEAK 交出的版本在 k = 32 上还对吗？如果它把 k 的上限写死成一个小数，这一步就会露出来。

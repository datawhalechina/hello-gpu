# 3-11 多 Agent：分工、编排与记忆（实验室）

<!-- lab:header -->

## 准备

这一关把 2-13 的单 Agent 拆成一个小团队：技术负责人定方向、工程师写源码，这两个是大模型；验证和编排器是代码。分工照 AMD GEAK v4 的单 kernel 流程（kernel_workflow）：确定性的工作流掌管预算循环、派活、验证和停止条件，大模型只在要做技术判断的地方被调用，交回结构化的结果（[GEAK v4 的介绍](https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html)）。这里换成 Python，缩到一张卡，一次验证一个候选。先选路线，再跑一键检查。

```python
import hello_gpu as hg
from hello_gpu import agentlab, multiagent

ROUTE = "hip"  # 工程师改哪条路线的源码；你走 Triton 路线就改成 "triton"
env = hg.check_env()
tools = agentlab.Toolbox(ROUTE)  # 2-12 的工具箱：任务还是融合的 bias + GELU
```

看输出里两处。前三项都是 ✓ 才能做实验。再看你这条路线的工具：HIP 路线看「ROCm 和 PyTorch 版本一致」「HIP 编译工具」两行，Triton 路线看「Triton」那一行；有 ⚠ 先按提示改好，再重启内核从头运行。

## 动手

三段：先跑一轮，看哪一步是大模型的判断、哪一步是代码；再数一数每次请求大模型带了多少字，和 2-13 的单 Agent 比；最后看假设台账和洞察黑板怎样把经验带进下一轮、下一个任务。为什么这样分工，看[关卡页](https://datawhalechina.github.io/hello-gpu/trial/multi-agent/)。

### 一轮里谁定、谁写、谁裁

2-13 的单 Agent 一个人做完所有事：什么时候 bench、交哪个候选，都是它自己定，闭环只管收不收、停不停。拆开以后，每个大模型角色只回答一个问题，交回固定格式的 JSON；问谁、按什么顺序、派几个方向、换不换当前版本，写在编排器的 Python 里。

```python
team = multiagent.Team(tools)  # 起点同 2-13：七种形状都对，GELU 却按 double 算
team
```

看角色表。技术负责人只拿测量、黑板、台账和经验卡片，不写源码；工程师只拿约定、当前版本的源码和一个方向，没有工具；验证就是 2-13 的裁决。预算按派给工程师的方向数算，验证不花预算，同 GEAK kernel_workflow 的算法（[README 的 Budget 一节](https://github.com/AMD-AGI/GEAK/tree/v4.0.0/kernel_workflow)）。

这里回放录好的角色输出，不调用大模型：计划、源码、教训和黑板照录，量起点和每次验证都在你的卡上重新做。HIP 路线每份新源码第一次要编译，要等一会儿。

```python
script = multiagent.recorded(ROUTE)  # 录好的角色输出：不调用大模型，不需要 Key
team.round(script)  # 第 1 轮：先量起点，再问技术负责人、派工程师、验证、换不换、写记忆
```

看每一行开头是谁。技术负责人派了两个方向：GELU 按 float 算；计时的数据每行 4096 列，取模换成位与。位与那一版在 3×1000 上算错了，验证不收，它在计时的 16384×4096 上倒是对的（2-13 动手第二段）。换不换当前版本，是编排器按验证的配对改进定的，技术负责人写的「预期」不算数。

```python
team.run(script)  # 接着跑：技术负责人说停、预算用完，或者连续两轮没换上当前版本，编排器就停
```

看第 2 轮的两个方向：都不碰要搬的字节，配对改进超没超出噪声带？再看停下的理由。停不停分两层：预算和「连续两轮没换上」是编排器的硬规则；还在预算里时值不值得再试，由技术负责人判断。

### 一段对话，还是几个角色

单 Agent 的上下文就是那一段对话：系统提示、工具说明、起点，加上之前每个候选的源码和观察，每请求一次都整个发过去。拆成角色以后，每次请求是一段新对话，只带这个角色要的东西。

```python
team.context()  # 团队每次请求带了多少字；同样这几个候选交给 2-13 的单 Agent 时呢
```

看打印的两段：团队每个角色的请求在多少字之间；单 Agent 从第 1 次到最后一次长了多少，每多一个候选多多少。字数按请求正文里 messages 的 JSON 数，单 Agent 还带着工具说明。按 token 计费时，token 数也跟着字数涨，一个字算几个 token 看模型的分词器。GEAK 的 README 把这一点写在专职工程师那一条：每个工程师只加载自己那一类的知识，上下文更集中。

```python
team.brief("plan")  # 技术负责人最后一次拿到的全部输入
```

看它拿到了什么：任务、当前版本的源码、编排器量的数、预算、黑板和台账。前几个候选的源码全文不在里面。

### 黑板与台账

记忆有两样，照 GEAK v4 kernel_workflow 的写法（[技术负责人的角色说明](https://github.com/AMD-AGI/GEAK/blob/v4.0.0/kernel_workflow/roles/tech_lead.md)）：假设台账每个试过的方向一行，预期、实测、结论和一句教训；洞察黑板放能带到下一轮的结论。这里分得更严：台账的结论由编排器按验证的数写，教训和黑板由技术负责人写；黑板上每条都要指向台账里的行，指不到的编排器不留。

```python
team.table()  # 假设台账：每个验证过的方向一行
```

看「结论」和「教训」两列。结论只有五种：换上了、快了没换上、没快、算错了、没测成。回放时，录制时的结论和你的卡上不一样的那一行，照录的教训不写。

```python
team.notes()  # 洞察黑板：每条下面是它在台账里的证据
```

看每条下面的证据。技术负责人下一轮定方向时读的是这几条，不是前几轮的对话。

换一个任务：按行的 RMSNorm（2-10，铸造城 Boss 的三个算子之一），起点是读两遍 `x` 的那一版。黑板存成经验卡片带过去。GEAK v4 给跨运行的记忆定了一条规矩：学到的卡片可以给以后的搜索添候选，不能剪掉搜索，也不能推翻测量。这里也一样：卡片只交给技术负责人参考，编排器照样验证派出去的每个方向。

```python
cards = team.cards()  # 黑板上的结论连同它在台账里的证据
rms = multiagent.Team(agentlab.Toolbox(ROUTE, op="rms_norm"), cards=cards)  # 下一个任务
rms.run(multiagent.recorded(ROUTE, op="rms_norm"))
rms.table()
```

看技术负责人第 1 轮的思路用了哪几张卡片，台账有几行。铸造城 Boss 里，单 Agent 在同一个任务上交了三个候选：除以列数换成乘 1/4096（1×1 上就错了）、整行留在寄存器里，再加一个不碰要搬的字节的小改动；`agentlab.recorded(ROUTE, op="rms_norm")` 能列出来。两份都是示意轨迹，差别是作者照卡片写出来的，不是大模型的实测表现；练习 3 换成你自己的大模型试一试。

## 挑战

两件事：先写编排器的一轮，再用它跑一遍、复测。三颗星的标准在[关卡页](https://datawhalechina.github.io/hello-gpu/trial/multi-agent/)的任务卡上。

### 写编排器的一轮

团队给编排器五个动作。`team.plan()` 问技术负责人；`team.implement(direction)` 把一个方向派给工程师，花 1 个预算，交回源码；`team.verify(direction, source)` 验证，交回的 `v` 里 `v["accepted"]` 是收没收下，`v["gain"]` 是配对改进的中位数；`team.commit(v)` 换当前版本，只收这一轮验证收下的，一轮一次；`team.remember(tried)` 写记忆。改标了 TODO 的两处：派方向之前看预算；换上收下的里面配对改进最大的那个。

```python
def one_round(team):  # 编排器的一轮：问谁、按什么顺序、派几个方向、换不换当前版本，都写在这里
    plan = team.plan()  # 技术负责人（大模型）：这一轮的方向，或者说停
    if plan["stop"]:
        return False  # 不再开新的一轮
    tried = []
    for direction in plan["directions"]:  # TODO：预算只剩 team.budget_left 个方向，多出来的不派
        source = team.implement(direction)  # 工程师（大模型）：照这个方向写出完整源码，花 1 个预算
        tried.append(team.verify(direction, source))  # 验证（代码）：七种形状，再和这一轮开始时的当前版本配对比
    winner = ...  # TODO：收下的（v["accepted"] 是 True）里，配对改进 v["gain"] 最大的那个；一个都没收下是 None
    if winner is not None:
        team.commit(winner)  # 编排器：当前版本换成它
    team.remember(tried)  # 不管换没换都写：结论由编排器按验证的数写，教训和黑板由技术负责人写
    return True

checks = multiagent.check_round(one_round)
```

`check_round` 拿六个样例核对它：算错了的不换、两个都收下时挑配对改进大的、改进最大的那个没超出它的噪声带、一轮都没收下、预算只剩两个、换上以后下一轮说停。计划和验证的结果是编的，不调用大模型、不用 GPU。六个全 ✓ 才拿得到 ★1；TODO 原样时六个都 ✗：五个出错在 `team.commit` 不收 `...`，「预算只剩两个」那一个更早，派第三个方向时就超了预算。`team.remember(tried)` 每一轮都要调用，没换上的那几轮也写：GEAK 的 kernel_workflow.js 里，更新记忆那一步排在换不换当前版本之后，每一轮都跑。

### 用你的编排器跑一遍

新建一个团队，编排器的一轮换成你写的，把录好的角色输出从头回放一遍：

```python
mine = multiagent.Team(tools)
mine.use(one_round)
mine.run(multiagent.recorded(ROUTE))
```

看停下的理由和台账。TODO 原样时，第 1 轮换当前版本那一步就出错，团队停下，一次也没换上。停下以后复测：新进程里，最终版本和起点配对测 30 对，两边再过一遍七种形状，再量拷贝一遍 `x`。

```python
mine.finish()
metrics = mine.metrics()  # start_ms、median_ms、p10_ms、p90_ms、gbps、copy_ms
```

看「起点 ÷ 最终」和「拷贝 ÷ 最终版本」：$\text{起点} \,/\, \text{最终}$ 不小于 1.2 才有 ★2，$\text{拷贝} \,/\, \text{最终版本}$ 不小于 0.8 才有 ★3（同 2-13 的两条，比的是团队交出的最终版本）。

## 交成绩

<!-- lab:submit -->

## 练习

1. 用你自己的大模型当技术负责人和工程师：`online = multiagent.run_team(multiagent.Team(tools), base_url="https://<服务商>/v1", model="<模型名>")`，地址和模型名照服务商的文档填，接口要兼容 OpenAI 的 chat completions。每次请求是一段新对话，回复要是一个 JSON 对象；Key 用 getpass 现场输入，只发给 base_url，不保存；最多请求 12 次，费用按服务商算。它派了哪些方向？有没有又派了位与这种只在计时的形状上成立的写法？台账的结论和它写的教训对得上吗？`online.save("my-team.json")` 存下来，以后 `multiagent.Team(tools).run(multiagent.recorded(ROUTE, "my-team.json"))` 不请求大模型也能回放。
2. 每轮只派一个方向：`narrow = multiagent.Team(tools, width=1)`，再 `narrow.run(multiagent.recorded(ROUTE))`。技术负责人每轮的第二个方向去哪了？台账少了哪几行，跑了几轮？GEAK 一轮派 2–3 个互不重叠的方向，卡多时可以并行；只有一张卡时，一轮派几个方向、都和同一个当前版本比，图的是什么？
3. 不带卡片做 RMSNorm：`bare = multiagent.Team(agentlab.Toolbox(ROUTE, op="rms_norm"))`，`bare.run(multiagent.recorded(ROUTE, op="rms_norm"))`，再拿 `bare.brief("plan")` 和 `rms.brief("plan")` 比：技术负责人少看到了什么？回放照录的计划走，结果一样；换成练习 1 的在线大模型（新建一个团队交给 `multiagent.run_team`），它会不会去试「乘 1/4096」？

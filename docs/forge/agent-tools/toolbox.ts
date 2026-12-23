/**
 * 2-12 Agent 的工具箱：三段探索里的源码、工具和观察（纯数据加两个纯函数，单测在 scripts/tests/forge-agent-tools.test.mjs）。
 * 解读的句子写在各个场景里，这里只放数据，再算「调用一次工具会怎样」。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：逐个调用工具（ToolCall）、失败时拿到什么（FaultReport）、
 * 让 Agent 来改（AgentReplay，用 AgentConsole 回放示意轨迹）；挑战对应「写分析工具」「量一量 Agent 交的 kernel」。
 * - 源码同 hello_gpu.agentlab 的 _SOURCES：起点是 2-7 动手里的加偏置 kernel（入口改名 bias_gelu），DONE 是融合好的
 *   bias + GELU，三份各有一处毛病的源码从 DONE 改出来（同样的替换）。单测拿它们和示意轨迹的起点、最后一版对照。
 * - 观察照工具箱在真卡上跑出来的抄：参考记录（R-04，AMD Radeon RX 9070 XT，ROCm 10.0.0、PyTorch 2.13.0、Triton 3.8.0，
 *   config.toml 的随机种子）里两条路线交回的观察，和 FG-LAB-12 在没有 GPU 的机器上跑出来的（CPU 版 PyTorch 2.15.0，Triton
 *   用解释器）逐字一样。HIP 路线校验的那几步和 Triton 一样：数据、参考答案一样，两条路线派出的位置都是 256 和 1024 的整数倍，
 *   3×1000 上都多出 72 个，落在护栏里，进程没有崩。HIP 编译不过的那一份是真卡上 hipcc 的原文，路径和编译命令缩短了。
 *   耗时、编译用了几秒这类每张卡都不一样的数，一个都不写。
 */
import hipTrace from '../../course/agent/trajectories/forge-agent-tools-hip.json' with { type: 'json' }
import tritonTrace from '../../course/agent/trajectories/forge-agent-tools-triton.json' with { type: 'json' }
import { changedLines, type TraceObservation, type TraceRoute, type Trajectory } from '../../course/agent/trajectory.ts'

export const STAGE_ID = 'forge-agent-tools'

/** 两条路线的示意轨迹（FG-LAB-12 录的格式，Notebook 的 agentlab.replay 读同一份）。 */
export const TRACES: Readonly<Record<TraceRoute, Trajectory>> = {
  hip: hipTrace as Trajectory,
  triton: tritonTrace as Trajectory,
}

// ── 任务（同 agentlab.op_task("bias_gelu") 的默认值）──────────────────────

/** 校验的七种形状（x 的形状，bias 是它的最后一维），同 2-7 的挑战。 */
export const CHECK_SHAPES = ['1×4096', '3×1000', '7×333', '64×4096', '4×16×768', '5×1', '1000'] as const
/** 计时用的数据：x 是 16384×4096，2²⁶ 个 FP32。 */
export const TIMING_SHAPE = '16384×4096'
export const TIMING_ELEMENTS = 16384 * 4096
/** 一组派多少个位置：HIP 每组 256 个线程（bias_f32 写法），Triton 每个 program 管 BLOCK = 1024 个元素。 */
export const GROUP: Readonly<Record<TraceRoute, number>> = { hip: 256, triton: 1024 }
/** 输出前后各留多少个元素的护栏（同 hello_gpu.lab.GUARD_ELEMENTS = 1 << 16）。 */
export const GUARD_ELEMENTS = 1 << 16
/** 每一步最多等几秒，超过就结束进程、交回 timeout（同 agentlab 的 _TIMEOUTS）。 */
export const STEP_TIMEOUTS = { compile: 600, check: 120, bench: 300, measure: 300 } as const
/** 分析的门槛：vs_copy 不小于 0.8 算贴近屋顶（同 agentlab.NEAR_ROOF，也同 2-7 的 ★3）。 */
export const NEAR_ROOF = 0.8

// ── 源码（同 agentlab 的 _SOURCES）──────────────────────────────────────────

const HIP_HEAD = '__global__ void bias_gelu(const float* x, const float* bias, float* out, int n, int cols) {\n'
  + '    int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局下标\n'
const TRITON_HEAD = `import torch
import triton
import triton.language as tl

@triton.jit
def bias_gelu_kernel(x_ptr, b_ptr, out_ptr, n, cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    bias = tl.load(b_ptr + offsets % cols, mask=mask)  # 第 i 个元素在第 i % cols 列
`
const TRITON_LAUNCH = `
def bias_gelu(x, b, out=None, BLOCK=1024):
    out = torch.empty_like(x) if out is None else out
    grid = (triton.cdiv(x.numel(), BLOCK),)
    bias_gelu_kernel[grid](x, b, out, x.numel(), b.numel(), BLOCK=BLOCK)
    return out
`

/** Agent 的起点：还没有 GELU，只加了偏置。 */
export const START: Readonly<Record<TraceRoute, string>> = {
  hip: `${HIP_HEAD}    if (i < n) out[i] = x[i] + bias[i % cols];      // 第 i 个元素在第 i % cols 列\n}\n`,
  triton: `${TRITON_HEAD}    tl.store(out_ptr + offsets, x + bias, mask=mask)\n${TRITON_LAUNCH}`,
}

/** 融合好的 bias + GELU：七种形状都对（示意轨迹里 Agent 最后交的就是它）。 */
export const DONE: Readonly<Record<TraceRoute, string>> = {
  hip: `${HIP_HEAD}    if (i < n) {
        float v = x[i] + bias[i % cols];                       // 第 i 个元素在第 i % cols 列
        out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))
    }
}
`,
  triton: `${TRITON_HEAD}    v = x + bias
    y = 0.5 * v * (1 + tl.erf(v * 0.7071067811865476))  # GELU(v) = 0.5·v·(1 + erf(v/√2))
    tl.store(out_ptr + offsets, y, mask=mask)
${TRITON_LAUNCH}`,
}

const HIP_NO_GUARD = `${HIP_HEAD}    float v = x[i] + bias[i % cols];                       // 第 i 个元素在第 i % cols 列
    out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))
}
`

export type FaultKey = 'compile' | 'guard' | 'bias'

export const FAULT_KEYS: readonly FaultKey[] = ['compile', 'guard', 'bias']

/** Notebook 里 tools.faults 的名字。 */
export const FAULT_LABELS: Readonly<Record<FaultKey, string>> = { compile: '编译不过', guard: '没有边界检查', bias: '偏置没取模' }

/** 三份各有一处毛病的源码：毛病都改在 DONE 上（同 agentlab 的 _SOURCES）。 */
export const FAULTS: Readonly<Record<TraceRoute, Readonly<Record<FaultKey, string>>>> = {
  hip: {
    compile: DONE.hip.replace('erff(', 'erf_f('),
    guard: HIP_NO_GUARD,
    bias: DONE.hip.replace('bias[i % cols]', 'bias[i]'),
  },
  triton: {
    compile: DONE.triton.replace('mask=mask)  # 第 i 个', 'mask=mask  # 第 i 个'),
    guard: DONE.triton.replace('tl.store(out_ptr + offsets, y, mask=mask)', 'tl.store(out_ptr + offsets, y)'),
    bias: DONE.triton.replace('b_ptr + offsets % cols', 'b_ptr + offsets'),
  },
}

/** 有毛病的是哪几行：和 DONE 比，这一份新写的行（行号从 1 开始）。 */
export function faultLines(route: TraceRoute, fault: FaultKey): number[] {
  return changedLines(DONE[route], FAULTS[route][fault]).filter((d) => d.sign === '+').map((d) => d.line)
}

// ── 工具交回的观察 ─────────────────────────────────────────────────────────

/** 起点在第一种形状上就算错（同示意轨迹第 1 步）：算出的是 x + bias，参考答案是 GELU(x + bias)。 */
export const START_WRONG: TraceObservation = {
  ok: false,
  stage: 'check',
  reason: 'wrong_value',
  message: '1×4096 上第 0 个元素（第 0 行第 0 列）开始不对：应为 0.6528，算出 0.8218；4096 个里有 4094 个不对',
  shape: '1×4096',
  passed: 0,
  total: 7,
  index: 0,
  row: 0,
  col: 0,
  expected: 0.6528,
  got: 0.8218,
  bad: 4094,
  of: 4096,
}

/** 参数里多了别的：工具一步也不跑（Toolbox.call 的原文）。 */
export const BAD_ARGUMENTS: TraceObservation = {
  ok: false,
  stage: 'call',
  reason: 'bad_arguments',
  message: '参数只能是 {"source": 完整源码}：形状、次数、误差都定在任务里，工具不收',
}

/** 没有边界检查：3×1000 上多出来的 72 个位置写进了输出后面的护栏（两条路线一样）。 */
const GUARD_FAULT: TraceObservation = {
  ok: false,
  stage: 'check',
  reason: 'out_of_bounds',
  message: '3×1000 上写到了输出外面：out 后面 72 个位置被改写（out[3000] 到 out[3071]，out 一共 3000 个元素）',
  shape: '3×1000',
  passed: 1,
  total: 7,
  before: 0,
  after: 72,
  first: 3000,
  last: 3071,
  of: 3000,
}

/** 偏置没取模：第 0 行对，从第 1 行开始读到 bias 后面的 0（两条路线一样）。 */
const BIAS_FAULT: TraceObservation = {
  ok: false,
  stage: 'check',
  reason: 'wrong_value',
  message: '3×1000 上第 1000 个元素（第 1 行第 0 列）开始不对：应为 -0.1345，算出 -0.1648；3000 个里有 2000 个不对',
  shape: '3×1000',
  passed: 1,
  total: 7,
  index: 1000,
  row: 1,
  col: 0,
  expected: -0.1345,
  got: -0.1648,
  bad: 2000,
  of: 3000,
}

/** 三份有毛病的源码交给 check：编译错两条路线不一样，校验错一样。 */
export const FAULT_OBSERVATIONS: Readonly<Record<TraceRoute, Readonly<Record<FaultKey, TraceObservation>>>> = {
  hip: {
    compile: {
      ok: false,
      stage: 'compile',
      reason: 'compile_error',
      message: "第 5 行编译出错：use of undeclared identifier 'erf_f'",
      line: 5,
      column: 37,
      error: "use of undeclared identifier 'erf_f'",
      code: 'out[i] = 0.5f * v * (1.0f + erf_f(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))',
      errors: 1,
    },
    guard: GUARD_FAULT,
    bias: BIAS_FAULT,
  },
  triton: {
    compile: {
      ok: false,
      stage: 'compile',
      reason: 'syntax',
      message: "第 10 行有语法错误：'(' was never closed",
      line: 10,
      column: 19,
      error: "'(' was never closed",
      code: 'bias = tl.load(b_ptr + offsets % cols, mask=mask  # 第 i 个元素在第 i % cols 列',
    },
    guard: GUARD_FAULT,
    bias: BIAS_FAULT,
  },
}

/**
 * 编译不过时的原始输出（tools.raw 打印的），都是参考记录（RX 9070 XT）里的原文，路径缩短了。HIP 是 hipcc 构建 PyTorch 扩展的
 * 日志：编译命令很长，只留开头；同一段日志打印了两遍（构建失败的异常又带了一遍），这里只留一遍。Triton 是 Python 的报错。
 * 两份校验错的源码没有原始输出：kernel 照样跑完，什么也不报。
 */
export const RAW_COMPILE: Readonly<Record<TraceRoute, string>> = {
  hip: `Error building extension 'hello_gpu_2ca6ccdd76f88f1595df': [1/3] …/_rocm_sdk_devel/bin/hipcc  -DWITH_HIP …
FAILED: [code=1] kernel.cuda.o
…/_rocm_sdk_devel/bin/hipcc  -DWITH_HIP -DTORCH_EXTENSION_NAME=hello_gpu_2ca6ccdd76f88f1595df …
notebook_kernel.hip:5:37: error: use of undeclared identifier 'erf_f'
    5 |         out[i] = 0.5f * v * (1.0f + erf_f(v * 0.70710678f));  // GELU(v) = 0.5·v·(1 + erf(v/√2))
      |                                     ^~~~~
1 error generated when compiling for gfx1201.
failed to execute:…/_rocm_sdk_devel/lib/llvm/bin/clang++  --offload-arch=gfx1201  -DWITH_HIP …
[2/3] c++ -MMD -MF binding.o.d -DTORCH_EXTENSION_NAME=hello_gpu_2ca6ccdd76f88f1595df …
ninja: build stopped: subcommand failed.

HIP compilation failed. Kernel lines are labelled notebook_kernel.hip. Full output: …/build/2ca6ccdd76f88f1595df/build.log`,
  triton: `Traceback (most recent call last):
  File "…/hello_gpu/agentlab.py", line 1403, in _build_triton
    code = compile(source, str(path), "exec")
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "…/candidate.py", line 10
    bias = tl.load(b_ptr + offsets % cols, mask=mask  # 第 i 个元素在第 i % cols 列
                  ^
SyntaxError: '(' was never closed`,
}

// ── 调用一次工具 ───────────────────────────────────────────────────────────

export type ToolName = 'compile' | 'check' | 'bench' | 'analyze'
export type StepName = 'compile' | 'check' | 'bench' | 'measure' | 'analyze'
export type ArgKey = 'start' | 'done' | 'extra'
export type StepStatus = 'pass' | 'fail' | 'skip'

export const TOOL_NAMES: readonly ToolName[] = ['compile', 'check', 'bench', 'analyze']

/** 每个工具跑哪几步：后面的工具先跑前面的步骤（同 agentlab 的 _worker_run、Toolbox._analyze）。 */
export const TOOL_STEPS: Readonly<Record<ToolName, readonly StepName[]>> = {
  compile: ['compile'],
  check: ['compile', 'check'],
  bench: ['compile', 'check', 'bench'],
  analyze: ['compile', 'check', 'measure', 'analyze'],
}

/** 过了的时候观察长什么样：只写每张卡都一样的字段；measured 是还有、但要在卡上量出来的字段。 */
const PASSED: Readonly<Record<ToolName, { observation: Omit<TraceObservation, 'tool'>; measured: readonly string[] }>> = {
  compile: { observation: { ok: true, stage: 'compile' }, measured: ['compile_s'] },
  check: { observation: { ok: true, stage: 'check', passed: 7, total: 7 }, measured: ['max_abs_error'] },
  bench: {
    observation: { ok: true, stage: 'bench', passed: 7, total: 7, shape: TIMING_SHAPE },
    measured: ['median_ms', 'p10_ms', 'p90_ms', 'gbps'],
  },
  // 工具箱自带的分析只交回这几项（agentlab.analyze），没有 stage
  analyze: { observation: { ok: true }, measured: ['median_ms', 'vs_torch', 'vs_copy', 'near_roof', 'next'] },
}

export interface ToolRun {
  steps: { name: StepName; status: StepStatus }[]
  /** 交给 Agent 的观察，tool 写在最前面（同 Toolbox 交回的） */
  observation: TraceObservation
  /** 观察里还有、这里不写数的字段：在你的卡上量出来，每张卡不一样 */
  measured: readonly string[]
  /** 停在哪一步；参数不对时是 call，一步也没跑；都过了是 null */
  stoppedAt: StepName | 'call' | null
}

/** 用一份参数调用一次工具：工具箱跑了哪几步、停在哪、交回什么。 */
export function callTool(tool: ToolName, arg: ArgKey): ToolRun {
  const names = TOOL_STEPS[tool]
  if (arg === 'extra') {
    return {
      steps: names.map((name) => ({ name, status: 'skip' })),
      observation: { tool, ...BAD_ARGUMENTS },
      measured: [],
      stoppedAt: 'call',
    }
  }
  // 起点编译得过，在第一种形状上就算错：校验以后的步骤都不跑，交回校验的失败
  const failsAt: StepName | null = arg === 'start' ? 'check' : null
  const stop = failsAt === null ? -1 : names.indexOf(failsAt)
  const steps = names.map((name, index) => ({
    name,
    status: (stop < 0 || index < stop ? 'pass' : index === stop ? 'fail' : 'skip') as StepStatus,
  }))
  if (stop < 0) return { steps, observation: { tool, ...PASSED[tool].observation }, measured: PASSED[tool].measured, stoppedAt: null }
  return { steps, observation: { tool, ...START_WRONG }, measured: [], stoppedAt: failsAt }
}

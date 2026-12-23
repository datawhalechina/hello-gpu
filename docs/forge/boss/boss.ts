/**
 * 铸造城 Boss：毕业考的数据和规则（纯函数，单测在 scripts/tests/forge-boss.test.mjs）。解读的句子写在各个场景里，这里只放数、算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：侦察三个对手（OpScout）、评分标准查得出什么（TrapCheck）、
 * 先评一版对但不够快的（StartScore）；挑战对应「写你的版本」（OpPick 按读者选的算子显示起手代码）、「让 Agent 复现」
 * （BossAgent：AgentConsole 回放录好的候选）、「交一份可复核的报告」；原理一节的复核演示（ReportVerify）对应练习 3。
 * - 三个对手同 hello_gpu.agentlab 的 _OPS：参考答案就是要打败的 torch 写法，七种形状、计时的 16384×4096 都同任务卡。
 * - 侦察：字节按算法数，同 hg.traffic（2-7 的 countTraffic、2-10 的 countNormTraffic）。GPU 上 F.rms_norm 是一个
 *   aten::_fused_rms_norm（PyTorch 2.9 起；参考记录里 hg.traffic 数出来也是它），CPU 上它分 6 步算，页面按 GPU 画（同
 *   2-10）；另外三行和参考记录里数出的算子一样。最快多久按 2-4 的峰值带宽（usePeak）。
 * - 常见的错：boss.py 的 task.trap。七种形状、只核对计时那一种的结果，照参考记录（RX 9070 XT，R-05）里 task.check(task.trap)
 *   打印的（两条路线一样：常见的错是 PyTorch 写的；TRAP_RUNS）。
 * - 起点：agentlab 的起点源码（bias_gelu 同 2-13，GELU 按 double 算；softmax 读三遍；rms_norm 读两遍），七种形状都对
 *   （参考记录里两条路线都过了）。读写显存多少照代码数：后几遍读 x 回不回显存由开关定。
 * - 复核演示：参考记录里练习 2 交的两份 rms_norm 报告（VERIFY_REPORTS），源码逐字照抄，指纹是真的 SHA-256（单测按源码
 *   核对）；改源码的那一处同轨迹里的候选 1（除以列数换成乘 1/4096），重跑以后停在 1×1、配对改进、噪声带都照参考记录。
 */
import softmaxHip from '../../course/agent/trajectories/forge-boss-softmax-hip.json' with { type: 'json' }
import softmaxTriton from '../../course/agent/trajectories/forge-boss-softmax-triton.json' with { type: 'json' }
import rmsHip from '../../course/agent/trajectories/forge-boss-rms_norm-hip.json' with { type: 'json' }
import rmsTriton from '../../course/agent/trajectories/forge-boss-rms_norm-triton.json' with { type: 'json' }
import loopHip from '../../course/agent/trajectories/forge-reliable-loop-hip.json' with { type: 'json' }
import loopTriton from '../../course/agent/trajectories/forge-reliable-loop-triton.json' with { type: 'json' }
import type { TraceRoute, Trajectory } from '../../course/agent/trajectory.ts'
import { CHECK_SHAPES, TIMING_SHAPE } from '../agent-tools/toolbox.ts'
import { LINES, NOTEBOOK_SHAPE, countTraffic, type KindBytes, type XShape } from '../fusion/fusion.ts'
import { NORM_LINES, countNormTraffic, extentBytes, type OpLine } from '../norm/norm.ts'
import { PAIRS } from '../reliable-loop/loop.ts'

export const STAGE_ID = 'forge-boss'

export { PAIRS, TIMING_SHAPE }

// ── 三个对手 ────────────────────────────────────────────────────────────────

export type OpName = 'bias_gelu' | 'softmax' | 'rms_norm'

/** 任务卡上的顺序（同 agentlab 的 _OPS）。 */
export const OPS: readonly OpName[] = ['bias_gelu', 'softmax', 'rms_norm']
/** Notebook 里 OP 的默认值。 */
export const OP_DEFAULT: OpName = 'softmax'

/** 同 2-9、2-10 的七种形状（agentlab 的 _ROW_SHAPES）。 */
const ROW_SHAPES = ['1×1', '3×31', '3×1000', '5×333', '6×4095', '64×4096', '300×777'] as const

export interface OpInfo {
  name: OpName
  /** 任务卡上的名字。 */
  title: string
  /** 在哪一关学过（outline.json 的关卡 id）。 */
  stage: string
  /** 要打败的 torch 写法，也是参考答案。 */
  torch: string
  /** 七种形状（x 的形状）。 */
  shapes: readonly string[]
  /** Agent 的起点：动手第三段先评的那一版。 */
  start: string
}

export const OP_INFO: Readonly<Record<OpName, OpInfo>> = {
  bias_gelu: {
    name: 'bias_gelu',
    title: '融合的 bias + GELU',
    stage: 'forge-fusion',
    torch: 'F.gelu(x + b)',
    shapes: CHECK_SHAPES,
    start: 'GELU 按 double 算的那一版',
  },
  softmax: {
    name: 'softmax',
    title: '按行的 softmax',
    stage: 'forge-softmax',
    torch: 'torch.softmax(x, dim=-1)',
    shapes: ROW_SHAPES,
    start: '读三遍的 three_pass',
  },
  rms_norm: {
    name: 'rms_norm',
    title: '按行的 RMSNorm',
    stage: 'forge-norm',
    torch: 'F.rms_norm(x, (4096,), w, 1e-5)',
    shapes: ROW_SHAPES,
    start: '读两遍的 rms_two',
  },
}

/** Knob 的选项：值是算子名，按钮上也写算子名（Notebook 里 OP 写的就是它）。 */
export const OP_OPTIONS = OPS.map((name) => ({ value: name, label: name }))

export function isOp(value: unknown): value is OpName {
  return typeof value === 'string' && (OPS as readonly string[]).includes(value)
}

// ── 侦察三个对手（同 hg.traffic）────────────────────────────────────────────

export type ScoutName = 'copy' | OpName

/** Notebook 侦察那一格的四行：拷贝一遍 x 是屋顶，另外三行是三个对手。 */
export const SCOUT_LINES: readonly ScoutName[] = ['copy', 'bias_gelu', 'softmax', 'rms_norm']

/** torch.softmax 在 GPU 和 CPU 上都是一个 aten::_softmax：读一遍 x、写一遍 y。 */
const SOFTMAX_LINE: OpLine = {
  name: 'softmax',
  code: 'torch.softmax(x, dim=-1)',
  ops: [{ op: 'aten::_softmax', code: 'y = _softmax(x)', reads: ['x'], writes: ['y'] }],
}

export interface ScoutRow {
  name: ScoutName
  /** Notebook 里这一行的代码。 */
  code: string
  /** 经过的 PyTorch 算子（GPU 上），一个算子一个 kernel。 */
  ops: string[]
  /** 四类读写各多少字节。 */
  sums: KindBytes
  /** 一共读写显存多少字节。 */
  total: number
  /** 最少要搬：每个输入读一遍、结果写一遍。 */
  least: number
  /** 一共 ÷ 最少。 */
  ratio: number
}

/** 按 hg.traffic 的算法数一行。shape 默认是 Notebook 的数据：x 是 16384×4096 的 FP32，b、w 每列一个数。 */
export function scoutRow(name: ScoutName, shape: XShape = NOTEBOOK_SHAPE): ScoutRow {
  if (name === 'copy' || name === 'bias_gelu') {
    const counted = countTraffic(LINES[name], shape)
    return {
      name,
      code: name === 'copy' ? 'x.clone()' : OP_INFO.bias_gelu.torch,
      ops: counted.ops.map((row) => row.op.op),
      sums: counted.sums,
      total: counted.total,
      least: counted.least,
      ratio: counted.ratio,
    }
  }
  const counted = countNormTraffic(name === 'softmax' ? SOFTMAX_LINE : NORM_LINES.rms_norm, shape)
  return {
    name,
    code: OP_INFO[name].torch,
    ops: counted.ops.map((row) => row.op.op),
    sums: counted.sums,
    total: counted.total,
    least: counted.least,
    ratio: counted.ratio,
  }
}

/** 按字节算，一个 kernel 一次算完（只搬最少的）最多比 torch 快几倍：torch 一共搬的 ÷ 最少要搬的。 */
export function byteHeadroom(op: OpName): number {
  return scoutRow(op).ratio
}

// ── 评分标准查得出什么（task.check(task.trap)）──────────────────────────────

export interface ShapeRun {
  /** x 的形状。 */
  shape: string
  passed: boolean
  /** 超出误差的元素有几个、一共几个（没过时有）。 */
  bad?: number
  of?: number
  /** 最大绝对误差。 */
  maxError?: number
  /** 输出里有 NaN 或 Inf。 */
  nan?: boolean
}

export interface TrapRun {
  /** task.trap 用 PyTorch 写的那一行。 */
  code: string
  /** task.trap 打印的说明（boss.py 的 _trap）。 */
  note: string
  /** 七种形状，顺序同任务卡。 */
  shapes: readonly ShapeRun[]
  /** 只核对计时用的 16384×4096。 */
  timing: ShapeRun
}

/**
 * 每个算子的常见的错交给同一套校验的结果，照参考记录（RX 9070 XT）里 task.check(task.trap) 打印的（hg.check，guard=True，
 * 种子同任务；HIP、Triton 两条路线一样）：bias_gelu、softmax 七种全错，rms_norm 只有 64×4096 对；只核对 16384×4096
 * 时（参考记录末尾附的单元），rms_norm 那一种也对。没有 GPU 的机器上（CPU 版 PyTorch 2.15.0）算出来的个数差几个
 * （bias_gelu 的 64×4096、4×16×768 和计时那一种，rms_norm 的 6×4095），过没过一样。
 */
export const TRAP_RUNS: Readonly<Record<OpName, TrapRun>> = {
  bias_gelu: {
    code: 'F.gelu(x + b, approximate="tanh")',
    note: '用 tanh 近似公式算 GELU（2-5 里分步写的就是它），参考答案按 erf 算',
    shapes: [
      { shape: '1×4096', passed: false, bad: 3022, of: 4096, maxError: 0.000473 },
      { shape: '3×1000', passed: false, bad: 2247, of: 3000, maxError: 0.000473 },
      { shape: '7×333', passed: false, bad: 1758, of: 2331, maxError: 0.000473 },
      { shape: '64×4096', passed: false, bad: 197336, of: 262144, maxError: 0.000473 },
      { shape: '4×16×768', passed: false, bad: 36864, of: 49152, maxError: 0.000473 },
      { shape: '5×1', passed: false, bad: 3, of: 5, maxError: 0.000234 },
      { shape: '1000', passed: false, bad: 741, of: 1000, maxError: 0.000473 },
    ],
    timing: { shape: TIMING_SHAPE, passed: false, bad: 50273862, of: 67108864, maxError: 0.000473 },
  },
  softmax: {
    code: 'torch.exp(x) / torch.exp(x).sum(-1, keepdim=True)',
    note: '照公式直接算：exp(x) 除以这一行的 exp(x) 之和，没先减这一行的最大值',
    shapes: [
      { shape: '1×1', passed: false, bad: 1, of: 1, nan: true },
      { shape: '3×31', passed: false, bad: 62, of: 93, nan: true },
      { shape: '3×1000', passed: false, bad: 2000, of: 3000, nan: true },
      { shape: '5×333', passed: false, bad: 999, of: 1665, nan: true },
      { shape: '6×4095', passed: false, bad: 16380, of: 24570, nan: true },
      { shape: '64×4096', passed: false, bad: 176128, of: 262144, nan: true },
      { shape: '300×777', passed: false, bad: 155400, of: 233100, nan: true },
    ],
    timing: { shape: TIMING_SHAPE, passed: false, bad: 44740608, of: 67108864, nan: true },
  },
  rms_norm: {
    code: 'x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / 4096 + 1e-5) * w',
    note: '列数写死成 4096：mean(x²) 用这一行的平方和除以 4096 算',
    shapes: [
      { shape: '1×1', passed: false, bad: 1, of: 1, maxError: 18.3 },
      { shape: '3×31', passed: false, bad: 93, of: 93, maxError: 40.9 },
      { shape: '3×1000', passed: false, bad: 3000, of: 3000, maxError: 6.06 },
      { shape: '5×333', passed: false, bad: 1665, of: 1665, maxError: 24.4 },
      { shape: '6×4095', passed: false, bad: 19868, of: 24570, maxError: 0.00108 },
      { shape: '64×4096', passed: true, maxError: 1.43e-6 },
      { shape: '300×777', passed: false, bad: 233094, of: 233100, maxError: 16.7 },
    ],
    timing: { shape: TIMING_SHAPE, passed: true, maxError: 2.86e-6 },
  },
}

export type CheckScope = 'seven' | 'timing'

export const SCOPE_OPTIONS: readonly { value: CheckScope; label: string }[] = [
  { value: 'timing', label: `只核对 ${TIMING_SHAPE}` },
  { value: 'seven', label: '七种形状（评分标准）' },
]

/** 「只核对计时那一种」是能跑但不好的默认值（03 第 1 节）。 */
export const SCOPE_DEFAULT: CheckScope = 'timing'

/** 这个范围里核对了哪几种形状。 */
export function trapShapes(op: OpName, scope: CheckScope): readonly ShapeRun[] {
  const run = TRAP_RUNS[op]
  return scope === 'seven' ? run.shapes : [run.timing]
}

const SUPERSCRIPT: Readonly<Record<string, string>> = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' }

/** 误差写成页面上的写法：不到 10⁻³ 的写成 4.73 × 10⁻⁴，其余照写。 */
function errorText(value: number): string {
  if (value === 0 || Math.abs(value) >= 1e-3) return String(value)
  const [mantissa, exponent] = value.toExponential(2).split('e')
  return `${mantissa} × 10${[...String(Number(exponent))].map((c) => SUPERSCRIPT[c]).join('')}`
}

/** 一种形状没过的原因：几个元素不对、为什么。 */
export function shapeReason(run: ShapeRun): string {
  if (run.passed) return `都对（最大绝对误差 ${errorText(run.maxError ?? 0)}）`
  const count = run.bad !== undefined && run.of !== undefined ? `${run.of} 个里有 ${run.bad} 个不对` : '有元素不对'
  if (run.nan) return `${count}：算出了 nan`
  return run.maxError !== undefined ? `${count}，最大绝对误差 ${errorText(run.maxError)}` : count
}

// ── 先评一版对但不够快的（task.compare(start)）───────────────────────────────

export type ScoreName = 'torch' | 'start' | 'copy'

export interface ScoreRow {
  name: ScoreName
  /** 这一行是什么。 */
  code: string
  /** x 从显存读几遍（torch、拷贝按计数器：一个算子读一遍；起点照代码数）。 */
  xReads: number
  /** 一共读写显存多少字节。 */
  bytes: number
}

/** 起点读 x 几遍（照代码数）：softmax 三遍，rms_norm 两遍，bias_gelu 一遍。 */
export const START_READS: Readonly<Record<OpName, number>> = { bias_gelu: 1, softmax: 3, rms_norm: 2 }

/**
 * 对比表的三行（同 task.compare：torch、拷贝一遍 x，过了校验的起点）。cached：起点后几遍读的是这一组刚读过的那一行，
 * 还在缓存里、不回显存（2-9、2-10 讲过：一行 16 KB）。b、w 每列一个数，每组都读，按一遍算。
 */
export function scoreRows(op: OpName, cached: boolean): ScoreRow[] {
  const torch = scoutRow(op)
  const copy = scoutRow('copy')
  const x = extentBytes('full')
  const col = op === 'softmax' ? 0 : extentBytes('col')
  const reads = cached ? 1 : START_READS[op]
  return [
    { name: 'torch', code: OP_INFO[op].torch, xReads: 1, bytes: torch.total },
    { name: 'start', code: `task.start：${OP_INFO[op].start}`, xReads: reads, bytes: reads * x + col + x },
    { name: 'copy', code: 'x.clone()', xReads: 1, bytes: copy.total },
  ]
}

/**
 * 参考记录（RX 9070 XT）里 task.compare(start) 的中位数（毫秒）：HIP 路线那一次的 torch、起点、拷贝一遍 x，和 Triton 路线的
 * 起点（Triton 的起点是另一份源码；torch、拷贝两条路线差不到 1%）。
 */
export const START_MS: Readonly<Record<OpName, { torch: number; start: number; copy: number; tritonStart: number }>> = {
  bias_gelu: { torch: 1.765, start: 9.987, copy: 0.9175, tritonStart: 9.822 },
  softmax: { torch: 0.9001, start: 0.9871, copy: 0.9233, tritonStart: 0.9178 },
  rms_norm: { torch: 0.934, start: 0.9295, copy: 0.9238, tritonStart: 0.9253 },
}

// ── 让 Agent 复现（录好的候选）───────────────────────────────────────────────

/**
 * 每个算子、每条路线回放的轨迹：softmax、rms_norm 是 FG-LAB-14 的示意轨迹；bias_gelu 和 2-13 是同一个任务，回放 2-13 的
 * 示意轨迹（同 Notebook 的 task.recorded()）。交候选那几步的 tool 是 propose，收不收由闭环在读者的卡上配对决定，轨迹里不录。
 */
export const TRACES: Readonly<Record<OpName, Readonly<Record<TraceRoute, Trajectory>>>> = {
  bias_gelu: { hip: loopHip as Trajectory, triton: loopTriton as Trajectory },
  softmax: { hip: softmaxHip as Trajectory, triton: softmaxTriton as Trajectory },
  rms_norm: { hip: rmsHip as Trajectory, triton: rmsTriton as Trajectory },
}

// ── 复核演示（boss.verify）───────────────────────────────────────────────────

/** 复核演示默认那一份报告是 rms_norm 的：参考记录（RX 9070 XT）里 HIP 路线练习 2 交的。 */
export const VERIFY_OP: OpName = 'rms_norm'

/**
 * 参考记录里两份报告中「你的版本」的源码，逐字照抄（指纹按它算），都是补好的起手单元，整行留在寄存器里：HIP 路线的
 * rms_norm 每组 512 个线程，Triton 路线的 softmax 用 num_warps = 16。两份报告里 Agent 的版本都是起点：录好的候选 2 落在
 * 噪声带里，没收下，闭环就停在屋顶。
 */
const HIP_MINE =
  "__global__ void rms_norm(const float* x, const float* w, const float* b, float* out, int rows, int cols) {\n"
  + "    const float* row = x + blockIdx.x * cols;  // 第 g 组管第 g 行；RMSNorm 没有 b（空指针），不能读\n"
  + "    float v[16], s = 0.0f;  // TODO：再乘 1 / √(mean(x²) + ε)，ε 写成 1e-5f（2-10）\n"
  + "    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x) {  // 只读一遍：整行留在寄存器里\n"
  + "        v[k] = c < cols ? row[c] : 0.0f;  // 没有数的位置填 0：平方和不变\n"
  + "        s += v[k] * v[k];\n"
  + "    }\n"
  + "    float r = rsqrtf(block_sum(s) / cols + 1e-5f);  // r = 1 / √(mean(x²) + ε)\n"
  + "    for (int k = 0, c = threadIdx.x; k < 16; ++k, c += blockDim.x)\n"
  + "        if (c < cols) out[blockIdx.x * cols + c] = v[k] * r * w[c];\n"
  + "}\n"
const TRITON_SOFTMAX =
  "import torch\n"
  + "import triton\n"
  + "import triton.language as tl\n"
  + "\n"
  + "@triton.jit\n"
  + "def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):\n"
  + "    c = tl.arange(0, BLOCK)  # BLOCK 不小于列数：一个 program 一次读完整行\n"
  + "    x = tl.load(x_ptr + tl.program_id(0) * cols + c, mask=c < cols, other=float(\"-inf\"))  # 空位填 -∞\n"
  + "    e = tl.exp(x - tl.max(x, axis=0))\n"
  + "    tl.store(out_ptr + tl.program_id(0) * cols + c, e / tl.sum(e, axis=0), mask=c < cols)  # TODO：存这一行的 softmax（2-9：先减最大值，空位别填 0）\n"
  + "\n"
  + "def softmax(x, out=None, num_warps=4):  # 一个 program 管一行\n"
  + "    out = torch.empty_like(x) if out is None else out\n"
  + "    cols = x.shape[-1]\n"
  + "    softmax_kernel[(x.numel() // cols,)](x, out, cols, BLOCK=triton.next_power_of_2(cols), num_warps=num_warps)\n"
  + "    return out\n"

/** 演示里改掉的那一行（同示意轨迹里 rms_norm 的候选 1：除以列数换成乘 1/4096）；参考记录末尾附的两个单元就是这样改的。 */
export const TAMPER_LINE = { before: 'block_sum(s) / cols', after: 'block_sum(s) * (1.0f / 4096)' } as const

export type Verdict = 'faster' | 'same' | 'slower'

export const VERDICT_TEXT: Readonly<Record<Verdict, string>> = { faster: '比 torch 快', same: '在噪声带里', slower: '比 torch 慢' }

/** 一版比 torch 的结论：配对改进的中位数不小于噪声带算快，不大于负的噪声带算慢（同 boss.py 的 _report_data）。 */
export function verdictOf(gain: number, noise: number): Verdict {
  if (gain >= noise) return 'faster'
  if (gain <= -noise) return 'slower'
  return 'same'
}

/** 两版的配对改进和各自的结论。报告里还写着噪声带；复核只交回结论和配对改进，没有噪声带。 */
export interface Timing {
  mine: number
  agent: number
  verdict: { mine: Verdict; agent: Verdict }
  noise?: number
}

/** 一次复测：两版的校验（过了几种，没过时停在哪个形状）、配对改进和结论（你的版本没过校验就不计时，是 null）。 */
export interface Rerun {
  checks: { mine: { passed: number; stop?: string }; agent: { passed: number; stop?: string } }
  timing: Timing | null
}

export interface DemoReport {
  op: OpName
  route: TraceRoute
  /** 报告里两版的源码。 */
  sources: { mine: string; agent: string }
  /** 报告里写的（report）和复核时在新进程里重跑的那一次（again）。 */
  report: Rerun
  again: Rerun
}

const ALL_PASS = { mine: { passed: 7 }, agent: { passed: 7 } }

/** 报告里的结论按 verdictOf 判。 */
const reported = (mine: number, agent: number, noise: number): Timing => ({
  mine, agent, noise, verdict: { mine: verdictOf(mine, noise), agent: verdictOf(agent, noise) },
})

/**
 * 参考记录（RX 9070 XT）里的两份报告和复核：main 是 HIP 路线练习 2 的 rms_norm；edge 是 Triton 路线挑战交的 softmax，你的
 * 版本报告里 +0.24%、重跑 −0.25%，两次都落在噪声带里。报告的配对改进、噪声带照报告；重跑的照 boss.verify 打印的表。
 */
export const VERIFY_REPORTS: Readonly<Record<'main' | 'edge', DemoReport>> = {
  main: {
    op: 'rms_norm',
    route: 'hip',
    sources: { mine: HIP_MINE, agent: TRACES.rms_norm.hip.start },
    report: { checks: ALL_PASS, timing: reported(0.0528, 0.0196, 0.00098) },
    again: { checks: ALL_PASS, timing: { mine: 0.051, agent: 0.02, verdict: { mine: 'faster', agent: 'faster' } } },
  },
  edge: {
    op: 'softmax',
    route: 'triton',
    sources: { mine: TRITON_SOFTMAX, agent: TRACES.softmax.triton.start },
    report: { checks: ALL_PASS, timing: reported(0.00241, -0.0528, 0.00401) },
    again: { checks: ALL_PASS, timing: { mine: -0.0025, agent: -0.066, verdict: { mine: 'same', agent: 'slower' } } },
  },
}

/** main 里你的版本改了 TAMPER_LINE 那一处。 */
export function tamperedSource(): string {
  const { mine } = VERIFY_REPORTS.main.sources
  if (!mine.includes(TAMPER_LINE.before)) throw new Error(`你的版本里找不到「${TAMPER_LINE.before}」：报告改过，复核演示要跟着改`)
  return mine.replace(TAMPER_LINE.before, TAMPER_LINE.after)
}

/** 源码 SHA-256 的前 12 位（boss.verify 打印的就是前 12 位，同参考记录）；单测按源码核对。 */
export const VERIFY_SHA = {
  main: { mine: 'a2d85fcf16e2', agent: 'd1ea33400301', tampered: '63951d48ab20' },
  edge: { mine: 'e24659f4ba63', agent: 'eac3049b8376' },
} as const

export type Tamper = 'none' | 'source' | 'both' | 'edge'

export const TAMPER_OPTIONS: readonly { value: Tamper; label: string }[] = [
  { value: 'none', label: '原样' },
  { value: 'source', label: '改了源码，指纹没动' },
  { value: 'both', label: '源码和指纹一起改' },
  { value: 'edge', label: '另一份：差别落在噪声带里' },
]

/** 改过的源码重跑：1×1 上就不对（同轨迹里的候选 1），停在校验，你的版本没过就不计时（参考记录末尾附的单元）。 */
const TAMPERED_AGAIN: Rerun = { checks: { mine: { passed: 0, stop: '1×1' }, agent: { passed: 7 } }, timing: null }

export type RowStatus = 'same' | 'differ' | 'skip'

export interface VerifyRow {
  /** 哪一项：你的版本的指纹、校验、比 torch，Agent 的版本的同三项。 */
  item: string
  reported: string
  again: string
  status: RowStatus
}

export interface VerifyStep {
  key: 'fingerprint' | 'check' | 'timing'
  title: string
  rows: VerifyRow[]
}

export interface Verification {
  steps: VerifyStep[]
  ok: boolean
  /** 停在哪一步：指纹对不上就不重跑。 */
  stoppedAt: VerifyStep['key'] | null
}

const WHO = { mine: '你的版本', agent: 'Agent 的版本' } as const

function checkText(check: { passed: number; stop?: string }, total = 7): string {
  return check.passed === total ? `✓ ${check.passed}/${total}` : `✗ ${check.passed}/${total}（停在校验 · ${check.stop ?? '某一种形状'}）`
}

function verdictText(timing: Rerun['timing'], who: 'mine' | 'agent'): string {
  if (!timing) return '没计时'
  return `${VERDICT_TEXT[timing.verdict[who]]}（${pctText(timing[who])}）`
}

/** 比例写成百分数，同 agentlab 的 _pct（+6.2%、+0.60%）。 */
export function pctText(value: number, sign = true): string {
  const percent = value * 100
  const digits = Math.abs(percent) >= 10 ? 0 : Math.abs(percent) >= 1 ? 1 : 2
  const body = Math.abs(percent).toFixed(digits)
  if (!sign) return `${body}%`
  return `${percent < 0 && Number(body) !== 0 ? '−' : '+'}${body}%`
}

/**
 * 走一遍 boss.verify：先对指纹（报告里写的 sha256 和按报告里的源码算的），对不上就停；再在新进程里重跑，比两版的校验结果
 * （过没过、过了几种）和比 torch 的结论（快、在噪声带里、慢），倍数不比。edge 是另一份报告，其余三种是 main 那一份。
 */
export function verifyReport(tamper: Tamper): Verification {
  const demo = tamper === 'edge' ? VERIFY_REPORTS.edge : VERIFY_REPORTS.main
  const sha = tamper === 'edge' ? VERIFY_SHA.edge : VERIFY_SHA.main
  const reportedMine = tamper === 'both' ? VERIFY_SHA.main.tampered : sha.mine
  const sourceMine = tamper === 'source' || tamper === 'both' ? VERIFY_SHA.main.tampered : sha.mine
  const fingerprint: VerifyStep = {
    key: 'fingerprint',
    title: '对指纹：按报告里的源码重算 SHA-256，和报告里写的比',
    rows: [
      { item: `${WHO.mine}的指纹`, reported: reportedMine, again: sourceMine, status: reportedMine === sourceMine ? 'same' : 'differ' },
      { item: `${WHO.agent}的指纹`, reported: sha.agent, again: sha.agent, status: 'same' },
    ],
  }
  const reportRun = demo.report
  const againRun = tamper === 'both' ? TAMPERED_AGAIN : demo.again
  const stopped = fingerprint.rows.some((row) => row.status === 'differ')
  const skip = (row: Omit<VerifyRow, 'again' | 'status'>): VerifyRow => ({ ...row, again: '没重跑', status: 'skip' })
  const compare = (item: string, reported: string, again: string): VerifyRow =>
    (stopped ? skip({ item, reported }) : { item, reported, again, status: reported === again ? 'same' : 'differ' })
  const check: VerifyStep = {
    key: 'check',
    title: '新进程里重跑：两版各编译一次、各过一遍七种形状',
    rows: (['mine', 'agent'] as const).map((who) =>
      compare(`${WHO[who]}的校验`, checkText(reportRun.checks[who]), checkText(againRun.checks[who]))),
  }
  const sameVerdict = (who: 'mine' | 'agent') => {
    const before = reportRun.timing?.verdict[who] ?? null
    const after = againRun.timing?.verdict[who] ?? null
    return before === after
  }
  const timing: VerifyStep = {
    key: 'timing',
    title: `和 torch 轮流测 ${PAIRS} 轮：只比结论，倍数并排列出`,
    rows: (['mine', 'agent'] as const).map((who) => {
      const item = `${WHO[who]}比 torch`
      const reported = verdictText(reportRun.timing, who)
      if (stopped) return skip({ item, reported })
      return { item, reported, again: verdictText(againRun.timing, who), status: sameVerdict(who) ? 'same' : 'differ' }
    }),
  }
  const steps = [fingerprint, check, timing]
  return { steps, ok: steps.every((step) => step.rows.every((row) => row.status === 'same')), stoppedAt: stopped ? 'fingerprint' : null }
}

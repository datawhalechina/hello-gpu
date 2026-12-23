/**
 * 2-11 把算子接回 PyTorch：三段探索、原理和挑战里的数（纯函数，单测在 scripts/tests/forge-torch-integration.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数，再列出几种写法各自会怎样（报错原文）。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：直接调用：PyTorch 看不见、注册成算子、换进小模型；
 * 挑战对应「让假 Tensor 走得通」「换进模型，测一次前向」。
 * - PyTorch 看见了什么（OpLens）：三种调用。kernel 表「算子」一列同 hg.trace（lab.py 的 _trace_runs）：从启动 kernel 的
 *   运行时调用往外找，第一个包着它的算子，再找到它的顶层算子；一个也没有就写「—」。直接调用时 CPU 上只有分配 out 的
 *   aten::empty_like，它在启动之前就结束了。读写字节同 hg.traffic，用 2-10 的 countNormTraffic 数：F.rms_norm 在 GPU 上
 *   （PyTorch 2.9 起）是一个 aten::_fused_rms_norm，读 x、w，写 y 和每行一个 rstd；注册的 hello::rms_norm 读 x、w，写结果；
 *   直接调用的 kernel 计数器看不见。F.rms_norm 的 kernel 名按 PyTorch v2.9.0 的 aten/src/ATen/native/cuda/layer_norm_kernel.cu：
 *   FP32、地址对齐、列数是 4 的倍数时走 vectorized_layer_norm_kernel。
 * - ε 要对上（EpsCheck）：kernel 写死 ε = 10⁻⁵。一行的均方根是 rms 时，换上的 Norm 和原来那个的输出之比是
 *   √((rms² + ε模型) ÷ (rms² + εkernel))，和 1 差多少就是相对差。门槛同 Notebook 换进模型那一步的 hg.check：
 *   rtol = atol = 10⁻⁴（同 torch.allclose：|y − ref| ≤ atol + rtol · |ref|），|ref| 取 1（归一化以后的均方根）。
 * - 假 Tensor 走一遍（FakeWalk）：Notebook 的 h（16 × 1024 × 1024）过一遍模型的第一块，每一步只算形状（fakeWalk）。
 *   Norm 那一步看注册怎么写。HIP 的五种写法、Triton 的 custom_op：hg.check_op 打印的第一项没过的原因和走到哪一步报错，
 *   在 CPU 上用 torch 2.15.0 跑过，原文抄在 HIP_FAKES、TRITON_FAKES 里。Triton 的 kernel 不套 wrap_triton 时，假 Tensor
 *   走到启动那一行取不出数据地址：那一条的原文是参考记录（R-04，RX 9070 XT、torch 2.13.0、Triton 3.8.0）里 hg.check_op 打印的。
 * - 一次前向的账（ForwardBill）：数据大时按 2-4 的屋顶线估每个 kernel 最快多久（矩阵乘看峰值算力和带宽，别的看峰值带宽，
 *   每个 kernel 至少 KERNEL_MIN_US），GPU 上一个接一个算；数据小时 CPU 交活更慢：每个算子 OP_CPU_US（2-5 的示意开销），
 *   注册的算子每次调用再多走一段 Python（旋钮，示意）。从开始到算完取 GPU 忙的时间和 CPU 交完的时间里大的那个。
 */
import { SAMPLE_COST } from '../behind-pytorch/trace.ts'
import { NORM_LINES, countNormTraffic, type NormShape, type NormTraffic, type OpLine } from '../norm/norm.ts'
import { balance, mmWork, type Peak } from '../roofline/roofline.ts'
import type { Route } from '../route-advanced/launch.ts'

export const STAGE_ID = 'forge-torch-integration'

/** FP32 一个数 4 字节。 */
export const ELEMENT_BYTES = 4

// ── Notebook 的模型和数据 ──────────────────────────────────────────────────

/** Notebook 的小模型：4 块，每块 RMSNorm → MLP（1024 → 2048 → 1024）→ 加回残差；4 块之后再 Norm 一次。 */
export const MODEL = { dim: 1024, hidden: 2048, blocks: 4 } as const
/** 一次前向里的 RMSNorm：每块一个，最后一个。 */
export const NORMS = MODEL.blocks + 1
/** 照公式写的 RMSNorm 一次调用几个算子（同 2-10 的 rms_steps）。 */
export const STEP_OPS = NORM_LINES.rms_steps.ops.length
/** 每块除了 Norm 还有几个算子：up、GELU、down、加回残差（Linear 在 Python 里是一次 F.linear）。 */
export const BLOCK_OTHER_OPS = 4

export type DataSize = 'big' | 'small'
export const DATA_SIZES: readonly DataSize[] = ['big', 'small']
/** 挑战的两种数据：数据大是 h（16 条序列，每条 1024 个 token），数据小是 hs（1 条、16 个 token）。 */
export const DATA: Readonly<Record<DataSize, { batch: number; seq: number }>> = {
  big: { batch: 16, seq: 1024 },
  small: { batch: 1, seq: 16 },
}

export function tokensOf(size: DataSize): number {
  return DATA[size].batch * DATA[size].seq
}

/** 动手前两段的 x：16384 个 token，每个 1024 维（同模型里一层的激活），w 每列一个数。 */
export const X_SHAPE: NormShape = { rows: tokensOf('big'), cols: MODEL.dim }

// ── 探索一、二：PyTorch 看见了什么 ──────────────────────────────────────────

export type CallMode = 'torch' | 'direct' | 'op'
export const CALL_MODES: readonly CallMode[] = ['torch', 'direct', 'op']

/** 注册好的算子：读 x、w，写结果（计数器按它数，同 hg.traffic 数注册的算子）。 */
export const OP_LINE: OpLine = {
  name: 'op',
  code: 'torch.ops.hello.rms_norm(x, w)',
  ops: [{ op: 'hello::rms_norm', code: 'y = hello::rms_norm(x, w)', reads: ['x', 'w'], writes: ['y'] }],
}

export interface CallInfo {
  mode: CallMode
  /** Notebook 里 hg.trace 的那一行。 */
  code: string
  /** CPU 上记下的顶层算子（这一行直接调用的那些）。 */
  topOps: readonly string[]
  /** 启动 kernel 的顶层算子，就是 kernel 表「算子」一列；不在任何算子里是 null（表里写「—」）。 */
  owner: string | null
  /** 算子分派以后，真正干活的是谁。 */
  impl: string
  /** GPU 上的 kernel 名（hg.trace 缩写过的），两条路线。 */
  kernel: Readonly<Record<Route, string>>
  /** hg.traffic 数得到的读写；看不见 kernel 的读写时是 null。 */
  traffic: NormTraffic<OpLine> | null
}

/** F.rms_norm 在 GPU 上的 kernel（按 PyTorch v2.9.0 源码，真卡上的名字以实测为准）。 */
export const TORCH_RMS_KERNEL = 'vectorized_layer_norm_kernel'
/** 自己写的 kernel：HIP 版 %%hip 的入口 rms_one，Triton 版 rms_one_kernel（同 Notebook）。 */
export const MY_KERNEL: Readonly<Record<Route, string>> = { hip: 'rms_one', triton: 'rms_one_kernel' }

export function callInfo(mode: CallMode, shape: NormShape = X_SHAPE): CallInfo {
  switch (mode) {
    case 'torch':
      return {
        mode,
        code: `F.rms_norm(x, (${shape.cols},), w, eps)`,
        topOps: ['aten::rms_norm'],
        owner: 'aten::rms_norm',
        impl: 'aten::_fused_rms_norm',
        kernel: { hip: TORCH_RMS_KERNEL, triton: TORCH_RMS_KERNEL },
        traffic: countNormTraffic(NORM_LINES.rms_norm, shape),
      }
    case 'direct':
      return { mode, code: 'rms_one(x, w)', topOps: ['aten::empty_like'], owner: null, impl: 'rms_one', kernel: MY_KERNEL, traffic: null }
    case 'op':
      return {
        mode,
        code: 'torch.ops.hello.rms_norm(x, w)',
        topOps: ['hello::rms_norm'],
        owner: 'hello::rms_norm',
        impl: 'rms_norm → rms_one',
        kernel: MY_KERNEL,
        traffic: countNormTraffic(OP_LINE, shape),
      }
  }
}

/** 算子的签名：custom_op 照函数的类型注解推出来（torch 2.15 上打印的 _schema）。 */
export const OP_SCHEMA = 'hello::rms_norm(Tensor x, Tensor w) -> Tensor'

// ── 探索三：ε 要对上 ──────────────────────────────────────────────────────

/** kernel 里写死的 ε（同 2-10，1e-5f）。 */
export const KERNEL_EPS = 1e-5
/** 原模型的 ε：这个模型取 10⁻⁵；10⁻⁶ 是 Llama 2 参考实现里 RMSNorm 这个类的默认值。 */
export const MODEL_EPS_OPTIONS = [1e-5, 1e-6] as const
/** 默认：模型是 10⁻⁶、和 kernel 对不上，一行的均方根是 1，校验照样过（看着对，其实没对上）。 */
export const MODEL_EPS_DEFAULT = 1e-6
/** 一行的均方根：1 同 Notebook 校验用的 randn，往下是越来越小的激活。 */
export const RMS_OPTIONS = [1, 0.1, 0.01, 0.001] as const
export const RMS_DEFAULT = 1
/** Notebook 换进模型那一步的误差（hg.check 的 rtol、atol）。 */
export const CHECK_TOL = { rtol: 1e-4, atol: 1e-4 } as const
/** FP32 在 1 附近相邻两个数的相对差（2⁻²³）：ε 对上时只差舍入，在这个量级。 */
export const FP32_STEP = 2 ** -23

/** 换上的 Norm 和原来那个的输出差多少（相对差）：一行的均方根是 rms，两个 ε 不同。 */
export function epsGap(rms: number, modelEps: number, kernelEps: number = KERNEL_EPS): number {
  const m = rms * rms
  return Math.abs(Math.sqrt((m + modelEps) / (m + kernelEps)) - 1)
}

/** hg.check 判不判过（同 torch.allclose）：|y − ref| = gap · |ref| ≤ atol + rtol · |ref|；|ref| 取 1。 */
export function passesCheck(gap: number, ref = 1): boolean {
  return gap * ref <= CHECK_TOL.atol + CHECK_TOL.rtol * ref
}

/**
 * ε 对不上时，均方根小于多少的行校验才查得出来（|ref| 取 1）；两个 ε 一样时是 0（哪一行都查不出来，本来也没错）。
 * 相对差随均方根变大单调变小，令它正好等于门槛 T = atol + rtol，解出 m = rms²。
 */
export function caughtBelow(modelEps: number, kernelEps: number = KERNEL_EPS): number {
  if (modelEps === kernelEps) return 0
  const t = CHECK_TOL.atol + CHECK_TOL.rtol
  const r = modelEps < kernelEps ? (1 - t) ** 2 : (1 + t) ** 2
  const m = (r * kernelEps - modelEps) / (1 - r)
  return m > 0 ? Math.sqrt(m) : 0
}

// ── 原理、挑战：假 Tensor 走一遍 ────────────────────────────────────────────

export type Shape = readonly number[]

/** torch.Size 的写法：[16, 1024, 1024]。 */
export function shapeText(shape: Shape): string {
  return `(${shape.join(', ')})`
}

/** 连续存放时的步长（同 torch.empty_like 给的）：最后一维是 1，往前乘。 */
export function contiguousStride(shape: Shape): number[] {
  const stride = new Array<number>(shape.length)
  let step = 1
  for (let i = shape.length - 1; i >= 0; i--) {
    stride[i] = step
    step *= shape[i]
  }
  return stride
}

/** 假 Tensor 走一遍的输入：Notebook 的 h，16 条序列 × 1024 个 token × 1024 维。 */
export const WALK_INPUT: Shape = [DATA.big.batch, DATA.big.seq, MODEL.dim]

export type WalkStep = 'norm' | 'up' | 'gelu' | 'down' | 'add'

/** 第一块里的五步，同 Block.forward：h + down(gelu(up(norm(h))))。 */
export const WALK_STEPS: readonly { step: WalkStep; op: string; code: string }[] = [
  { step: 'norm', op: 'hello::rms_norm', code: 'self.norm(h)' },
  { step: 'up', op: 'aten::linear', code: 'self.up(…)' },
  { step: 'gelu', op: 'aten::gelu', code: 'F.gelu(…)' },
  { step: 'down', op: 'aten::linear', code: 'self.down(…)' },
  { step: 'add', op: 'aten::add', code: 'h + …' },
]

/** Norm 那一步：假结果的形状和它是不是输入本身，或者报错。 */
export type NormFake = { shape: Shape; alias: boolean } | { error: string; verbatim: boolean }

export interface WalkRow {
  step: WalkStep
  /** 这一步的假结果；走不下去时是 null。 */
  shape: Shape | null
  error: string | null
  /** 报错是不是原文（false 时是转述）。 */
  verbatim: boolean
}

export interface Walk {
  rows: WalkRow[]
  /** 停在哪一步；走完是 null。 */
  stoppedAt: WalkStep | null
  /** 第一块走完的形状；停下了是 null。 */
  out: Shape | null
  /** Norm 的假结果是输入本身（形状对，别名不对）。 */
  alias: boolean
}

/** 广播的报错原文（torch 2.15，Norm 的假结果少一维时，走到加回残差那一步）。 */
export function broadcastError(target: Shape, other: Shape, at: number, length: number): string {
  return `RuntimeError: Attempting to broadcast a dimension of length ${length} at ${at}! Mismatching argument at index 1 had `
    + `torch.Size([${other.join(', ')}]); but expected shape should be broadcastable to [${target.join(', ')}]`
}

/** nn.Linear 的形状：最后一维要等于 in，换成 out（报错原文同 torch 2.15 的 meta_mm）。 */
function linearShape(input: Shape, inFeatures: number, outFeatures: number): Shape | string {
  const last = input[input.length - 1]
  if (last !== inFeatures) {
    const rows = input.slice(0, -1).reduce((a, b) => a * b, 1)
    return `RuntimeError: a and b must have same reduction dim, but got [${rows}, ${last}] X [${inFeatures}, ${outFeatures}].`
  }
  return [...input.slice(0, -1), outFeatures]
}

/** h + 残差：other 要能广播成 h 的形状（只往前补维，不改 h）；对不上时给出报错。 */
function residualShape(h: Shape, other: Shape): Shape | string {
  if (other.length > h.length) return `RuntimeError: other 比 h 多了维度：${shapeText(other)}`
  for (let k = 1; k <= other.length; k++) {
    const a = h[h.length - k]
    const b = other[other.length - k]
    if (a !== b && b !== 1) return broadcastError(h, other, -k, b)
  }
  return h
}

/** 假 Tensor 过一遍第一块：Norm 的假结果由 norm 给，后面几步按形状算。 */
export function fakeWalk(norm: NormFake, input: Shape = WALK_INPUT): Walk {
  const rows: WalkRow[] = []
  const stop = (step: WalkStep, error: string, verbatim = true): Walk => {
    rows.push({ step, shape: null, error, verbatim })
    return { rows, stoppedAt: step, out: null, alias: false }
  }
  if ('error' in norm) return stop('norm', norm.error, norm.verbatim)
  rows.push({ step: 'norm', shape: norm.shape, error: null, verbatim: true })
  const up = linearShape(norm.shape, MODEL.dim, MODEL.hidden)
  if (typeof up === 'string') return stop('up', up)
  rows.push({ step: 'up', shape: up, error: null, verbatim: true })
  rows.push({ step: 'gelu', shape: up, error: null, verbatim: true })
  const down = linearShape(up, MODEL.hidden, MODEL.dim)
  if (typeof down === 'string') return stop('down', down)
  rows.push({ step: 'down', shape: down, error: null, verbatim: true })
  const added = residualShape(input, down)
  if (typeof added === 'string') return stop('add', added)
  rows.push({ step: 'add', shape: added, error: null, verbatim: true })
  return { rows, stoppedAt: null, out: added, alias: norm.alias }
}

/** torch.library.opcheck 查的四项（同它的 test_utils 默认值的顺序）。 */
export type OpcheckTest = 'test_schema' | 'test_autograd_registration' | 'test_faketensor' | 'test_aot_dispatch_dynamic'
export const OPCHECK_TESTS: readonly OpcheckTest[] = ['test_schema', 'test_autograd_registration', 'test_faketensor', 'test_aot_dispatch_dynamic']

/** 一种注册写法：Norm 那一步假 Tensor 拿到什么，hg.check_op 打印的第一项没过的原因（全过是 null）。 */
export interface FakeCase<K extends string = string> {
  key: K
  /** 旋钮上的字。 */
  label: string
  /** 写法：HIP 是 fake 里 return 的那个，Triton 是注册和启动的写法。 */
  code: string
  norm: NormFake
  /** hg.check_op 的第一项没过的：哪一项、报错（verbatim 为 true 时是原文第一行，否则是转述）。 */
  failed: { test: OpcheckTest; message: string; verbatim: boolean } | null
}

/** 没注册 fake 时的报错原文（torch 2.15，算子 hello::rms_norm，函数名 rms_norm）。 */
export const NO_FAKE = 'RuntimeError: There was no fake impl registered for <CustomOpDef(hello::rms_norm)>. This is necessary for '
  + 'torch.compile/export/fx tracing to work. Please use `rms_norm.register_fake` to add an fake impl.'

/**
 * Triton 的 kernel 不套 wrap_triton、假 Tensor 走到启动那一行时的报错原文：参考记录（R-04，AMD Radeon RX 9070 XT、
 * torch 2.13.0+rocm10.0.0、Triton 3.8.0）里 hg.check_op 打印的第一行。
 */
export const NO_DATA_PTR = 'RuntimeError: Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor). If you\'re '
  + 'using torch.compile/export/fx, it is likely that we are erroneously tracing into a custom kernel. To fix this, please wrap '
  + 'the custom kernel into an opaque custom op. Please see the following for details: '
  + 'https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html'

/** Notebook 探索二 hg.check_op 用的形状：x 是 64 × 1024（报错原文里的形状就是它）。 */
export const EARLY_SHAPE: Shape = [64, 1024]

export type HipFake = 'none' | 'ellipsis' | 'alias' | 'drop-dim' | 'empty-like'

/** HIP：register_fake 里返回什么。默认是探索二的样子：还没注册 fake。 */
export const HIP_FAKES: readonly FakeCase<HipFake>[] = [
  {
    key: 'none',
    label: '还没注册',
    code: '（没有 register_fake）',
    norm: { error: NO_FAKE, verbatim: true },
    failed: { test: 'test_faketensor', message: NO_FAKE, verbatim: true },
  },
  {
    key: 'ellipsis',
    label: '...（TODO 原样）',
    code: 'return ...',
    norm: { error: 'RuntimeError: Unable to cast Ellipsis to Tensor', verbatim: true },
    failed: { test: 'test_faketensor', message: 'RuntimeError: Unable to cast Ellipsis to Tensor', verbatim: true },
  },
  {
    key: 'alias',
    label: 'x',
    code: 'return x',
    norm: { shape: WALK_INPUT, alias: true },
    failed: {
      test: 'test_faketensor',
      message: 'MetadataMismatchError: When comparing the output of hello.rms_norm.default on FakeTensor and concrete '
        + 'Tensors, found mismatch in outputs_alias_inputs check True != False',
      verbatim: true,
    },
  },
  {
    key: 'drop-dim',
    label: '少一维',
    code: 'return torch.empty(x.shape[:-1], dtype=x.dtype, device=x.device)',
    norm: { shape: WALK_INPUT.slice(0, -1), alias: false },
    failed: {
      test: 'test_faketensor',
      message: 'MetadataMismatchError: When comparing the output of hello.rms_norm.default on FakeTensor and concrete '
        + `Tensors, found mismatched tensor metadata: Shapes torch.Size([${EARLY_SHAPE.join(', ')}]) and `
        + `torch.Size([${EARLY_SHAPE.slice(0, -1).join(', ')}]) are not equal!`,
      verbatim: true,
    },
  },
  {
    key: 'empty-like',
    label: 'empty_like(x)',
    code: 'return torch.empty_like(x)',
    norm: { shape: WALK_INPUT, alias: false },
    failed: null,
  },
]

export type TritonFake = 'custom' | 'raw' | 'wrapped'

/** Triton：怎么注册、kernel 怎么启动。默认是探索二的样子：custom_op，没写 fake。 */
export const TRITON_FAKES: readonly FakeCase<TritonFake>[] = [
  {
    key: 'custom',
    label: 'custom_op',
    code: '@torch.library.custom_op(…)，没写 fake',
    norm: { error: NO_FAKE, verbatim: true },
    failed: { test: 'test_faketensor', message: NO_FAKE, verbatim: true },
  },
  {
    key: 'raw',
    label: 'triton_op（TODO 原样）',
    code: 'rms_one_kernel[grid](x, w, out, …)',
    norm: { error: NO_DATA_PTR, verbatim: true },
    failed: { test: 'test_faketensor', message: NO_DATA_PTR, verbatim: true },
  },
  {
    key: 'wrapped',
    label: 'triton_op + wrap_triton',
    code: 'torch.library.wrap_triton(rms_one_kernel)[grid](x, w, out, …)',
    norm: { shape: WALK_INPUT, alias: false },
    failed: null,
  },
]

// ── 挑战：一次前向的账（示意）───────────────────────────────────────────────

export type NormImpl = 'torch' | 'mine' | 'none'
/** 两张表比哪几个：数据大时 torch、mine 和 Norm 全拿掉的 none，数据小时 torch、mine（同 Notebook）。 */
export const TABLE_ROWS: Readonly<Record<DataSize, readonly NormImpl[]>> = { big: ['torch', 'mine', 'none'], small: ['torch', 'mine'] }

/** 示意：CPU 上交一个算子多久（µs）：2-5 示意数据里一个算子在 CPU 上走的时间，加上两个算子之间的间隔。 */
export const OP_CPU_US = SAMPLE_COST.op + SAMPLE_COST.gap
/** 示意：GPU 上一个 kernel 最短多久（µs），同 2-5。 */
export const KERNEL_MIN_US = SAMPLE_COST.kernelMin
/** 旋钮：注册的算子每次调用多走的那段 Python（µs，示意），范围和默认值。 */
export const EXTRA_US = { min: 0, max: 100, step: 10, initial: 20 } as const

/** 一次前向分三块：矩阵乘（8 个 Linear）、Norm（5 个）、其余（GELU、加回残差各 4 个）。 */
export type BillPart = 'matmul' | 'norm' | 'other'
export const BILL_PARTS: readonly BillPart[] = ['matmul', 'norm', 'other']

export interface PartCost {
  /** GPU 上的 kernel 个数（矩阵乘按一个 Linear 一个算，真卡上以实测为准）。 */
  kernels: number
  /** GPU 上算完要多久（µs，按峰值估的下限）。 */
  gpuUs: number
  /** CPU 交完这些算子要多久（µs，示意）。 */
  cpuUs: number
}

export interface ForwardBill {
  size: DataSize
  norm: NormImpl
  parts: Readonly<Record<BillPart, PartCost>>
  /** GPU 忙的时间：kernel 一个接一个算。 */
  gpuUs: number
  /** CPU 交完这一次前向。 */
  cpuUs: number
  /** 从开始到算完：GPU 忙的时间和 CPU 交完的时间里大的那个。 */
  spanUs: number
  /** 谁说了算：gpu 是 GPU 一直在算，cpu 是 GPU 在等 CPU 交活。 */
  bound: 'gpu' | 'cpu'
}

/** 一个 kernel 最快多久（µs）：按峰值带宽搬 bytes 字节、按峰值算力算 flops 次，慢的那件，至少 KERNEL_MIN_US。 */
export function kernelUs(peak: Peak, bytes: number, flops = 0): number {
  return Math.max(balance(peak, { flops, bytes }).ms * 1000, KERNEL_MIN_US)
}

function normCost(norm: NormImpl, rows: number, peak: Peak, extraUs: number): PartCost {
  const shape = { rows, cols: MODEL.dim }
  if (norm === 'none') return { kernels: 0, gpuUs: 0, cpuUs: 0 }
  if (norm === 'mine') {
    const once = kernelUs(peak, countNormTraffic(OP_LINE, shape).total)
    return { kernels: NORMS, gpuUs: NORMS * once, cpuUs: NORMS * (OP_CPU_US + extraUs) }
  }
  const steps = countNormTraffic(NORM_LINES.rms_steps, shape)
  const once = steps.ops.reduce((sum, op) => sum + kernelUs(peak, op.read_input + op.read_temp + op.write_temp + op.write_output), 0)
  return { kernels: NORMS * STEP_OPS, gpuUs: NORMS * once, cpuUs: NORMS * STEP_OPS * OP_CPU_US }
}

/** 一次前向的账：size 是哪种数据，norm 是哪种 Norm，extraUs 是注册的算子每次调用多走的 Python（只算在 mine 上）。 */
export function forwardBill(size: DataSize, norm: NormImpl, peak: Peak, extraUs: number = EXTRA_US.initial): ForwardBill {
  const n = tokensOf(size)
  const { dim, hidden, blocks } = MODEL
  const linear = balance(peak, mmWork(n, dim, hidden))
  const linearUs = Math.max(linear.ms * 1000, KERNEL_MIN_US)
  const geluUs = kernelUs(peak, 2 * ELEMENT_BYTES * n * hidden)
  const addUs = kernelUs(peak, 3 * ELEMENT_BYTES * n * dim)
  const parts: Record<BillPart, PartCost> = {
    matmul: { kernels: 2 * blocks, gpuUs: 2 * blocks * linearUs, cpuUs: 2 * blocks * OP_CPU_US },
    norm: normCost(norm, n, peak, extraUs),
    other: { kernels: 2 * blocks, gpuUs: blocks * (geluUs + addUs), cpuUs: 2 * blocks * OP_CPU_US },
  }
  const gpuUs = BILL_PARTS.reduce((sum, p) => sum + parts[p].gpuUs, 0)
  const cpuUs = BILL_PARTS.reduce((sum, p) => sum + parts[p].cpuUs, 0)
  return { size, norm, parts, gpuUs, cpuUs, spanUs: Math.max(gpuUs, cpuUs), bound: gpuUs >= cpuUs ? 'gpu' : 'cpu' }
}

/** 「相对 torch」：torch 的耗时 ÷ 这一行的耗时，同 hg.compare 的那一列。 */
export function speedup(size: DataSize, norm: NormImpl, peak: Peak, extraUs: number = EXTRA_US.initial): number {
  return forwardBill(size, 'torch', peak, extraUs).spanUs / forwardBill(size, norm, peak, extraUs).spanUs
}

/**
 * 数据小时，注册的算子每次调用多走的 Python 不超过多少 µs，mine 才不比原模型慢（★3 的分界）。
 * 那时 GPU 在等 CPU 交活：mine 的 CPU 时间是 base + NORMS · extra，令它等于原模型从开始到算完的时间。
 */
export function breakEvenExtraUs(peak: Peak): number {
  const torch = forwardBill('small', 'torch', peak, 0)
  const base = forwardBill('small', 'mine', peak, 0)
  return Math.max(0, (torch.spanUs - base.cpuUs) / NORMS)
}

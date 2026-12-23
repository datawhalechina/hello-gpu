/**
 * 2-10 Norm 与融合：三段探索和原理一节里的数（纯函数，单测在 scripts/tests/forge-norm.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：数一数分步写法搬了多少、一行交给一组、整行留在寄存器里；
 * 挑战对应「一次读完的 LayerNorm」「和 torch 比」。
 * - 数一数分步写法搬了多少（NormTraffic）：字节按算法数，同 hello_gpu 的 hg.traffic（lab.py 的 _TrafficCounter、
 *   _count_traffic）：每个算子把读的 Tensor 各读一遍、写的各写一遍，分四类（同 2-7 的 TRAFFIC_KINDS）。Tensor 有三种大小：
 *   和 x 一样大；每行一个数（mean、rsqrt 这些统计量，4 × rows 字节）；每列一个数（w、b，4 × cols 字节）。分步写的两行按
 *   Python 求值的先后拆成 6 个、9 个算子；F.layer_norm 是一个 aten::native_layer_norm，另外写出每行的 mean 和 rstd。
 *   这三行和 CPU 上 hg.traffic 数出来的逐个算子一样（torch 2.15，单测里抄了那组数）。F.rms_norm 在 GPU 上（PyTorch 2.9 起）
 *   是一个 aten::_fused_rms_norm，返回 (y, rstd)；CPU 上它还是分步算，页面按 GPU 画。
 * - 一行交给一组（NormRounds）：Notebook 用 hg.rounds 记的四轮。steps、torch 按计数器数；自己写的 kernel 照代码数：
 *   w 只有一行、每组都读，按一遍算；two_pass 读两遍 x，第二遍回不回显存由开关定。最快多久按 2-4 的峰值带宽（usePeak）。
 * - 整行留在寄存器里（RowSlots）：HIP 每个线程 float v[16]，第 k 个位置是第 t + k · block 列，一组装得下 16 × block 列；
 *   Triton 的 BLOCK 取不小于列数的 2 的幂（triton.next_power_of_2），一个 program 的 num_warps × wave 个线程平分。
 * - 原理（VarianceLab）：方差的三种写法按 FP32 一步一步算（每一步 Math.fround，从左往右加），参考答案按双精度算，
 *   门槛同 Notebook 挑战的 rtol = atol = 5 × 10⁻³（同 torch.allclose：|y − ref| ≤ atol + rtol · |ref|）。
 */
import { BOOK_WAVE } from '../first-real-kernel/kernel.ts'
import { TRAFFIC_KINDS, type KindBytes } from '../fusion/fusion.ts'
import { BOOK_DEVICE, HIP_BLOCK_DEFAULT, SLOTS_PER_CU } from '../route-advanced/launch.ts'
import { SIM_PARAMS } from '../../sim/params.ts'

export const STAGE_ID = 'forge-norm'

// ── Notebook 的数据 ───────────────────────────────────────────────────────

export interface NormShape {
  rows: number
  cols: number
}

/** Notebook 的 x：16384 行 × 4096 列的 FP32（同 2-9，2²⁶ 个数）；w、b 每列一个数。 */
export const NOTEBOOK_SHAPE: NormShape = { rows: 16384, cols: 4096 }
export const ELEMENT_BYTES = 4
/** ε：同 F.layer_norm 的默认值，也是 Notebook 的 eps 和 kernel 里写死的 1e-5f。 */
export const EPS = 1e-5

// ── 数一数分步写法搬了多少（同 hg.traffic）──────────────────────────────────

/** 一个 Tensor 多大：full 和 x 一样大；row 每行一个数（统计量）；col 每列一个数（w、b）。 */
export type Extent = 'full' | 'row' | 'col'

export function extentBytes(extent: Extent, shape: NormShape = NOTEBOOK_SHAPE): number {
  const count = extent === 'full' ? shape.rows * shape.cols : extent === 'row' ? shape.rows : shape.cols
  return ELEMENT_BYTES * count
}

/** 代码里每个名字多大。x、y 和 p、t、d、q、u 和 x 一样大；m、a、r、mu、var、mean、rstd 每行一个数；w、b 每列一个数。 */
export const EXTENTS: Readonly<Record<string, Extent>> = {
  x: 'full', y: 'full', w: 'col', b: 'col',
  p: 'full', t: 'full', d: 'full', q: 'full', u: 'full',
  m: 'row', a: 'row', r: 'row', mu: 'row', var: 'row', mean: 'row', rstd: 'row',
}

/** 这一行开始之前就有的 Tensor。 */
export const NORM_INPUTS: readonly string[] = ['x', 'w', 'b']
/** 这一行返回的结果。 */
export const NORM_OUTPUT = 'y'

/** 一个算子：读哪些 Tensor、写出哪些（native_layer_norm 一次写出三个）。 */
export interface NormOp {
  /** PyTorch 算子名，同 hg.traffic 表里的「算子」一列。 */
  op: string
  /** 这一步算的是什么（按 Python 求值的先后拆开）。 */
  code: string
  reads: readonly string[]
  writes: readonly string[]
}

export type NormKind = 'rms' | 'layer'
export type NormLineName = 'rms_steps' | 'rms_norm' | 'layer_steps' | 'layer_norm'

/** 一行代码：几个算子按顺序执行，计数器按它数。 */
export interface OpLine {
  name: string
  code: string
  ops: readonly NormOp[]
}

/** Notebook「数一数分步写法搬了多少」那四行。 */
export interface NormLine extends OpLine {
  name: NormLineName
  norm: NormKind
  /** PyTorch 自带的一个算子（true），还是照公式一步一个算子（false）。 */
  fused: boolean
}

export const NORM_LINES: Readonly<Record<NormLineName, NormLine>> = {
  rms_steps: {
    name: 'rms_steps',
    norm: 'rms',
    fused: false,
    code: 'y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w',
    ops: [
      { op: 'aten::pow', code: 'p = x.pow(2)', reads: ['x'], writes: ['p'] },
      { op: 'aten::mean', code: 'm = p.mean(-1, keepdim=True)', reads: ['p'], writes: ['m'] },
      { op: 'aten::add', code: 'a = m + eps', reads: ['m'], writes: ['a'] },
      { op: 'aten::rsqrt', code: 'r = torch.rsqrt(a)', reads: ['a'], writes: ['r'] },
      { op: 'aten::mul', code: 't = x * r', reads: ['x', 'r'], writes: ['t'] },
      { op: 'aten::mul', code: 'y = t * w', reads: ['t', 'w'], writes: ['y'] },
    ],
  },
  rms_norm: {
    name: 'rms_norm',
    norm: 'rms',
    fused: true,
    code: 'F.rms_norm(x, (4096,), w, eps)',
    ops: [{ op: 'aten::_fused_rms_norm', code: 'y, rstd = _fused_rms_norm(x, w)', reads: ['x', 'w'], writes: ['y', 'rstd'] }],
  },
  layer_steps: {
    name: 'layer_steps',
    norm: 'layer',
    fused: false,
    code: 'd = x - x.mean(-1, keepdim=True); y = d * torch.rsqrt(d.pow(2).mean(-1, keepdim=True) + eps) * w + b',
    ops: [
      { op: 'aten::mean', code: 'mu = x.mean(-1, keepdim=True)', reads: ['x'], writes: ['mu'] },
      { op: 'aten::sub', code: 'd = x - mu', reads: ['x', 'mu'], writes: ['d'] },
      { op: 'aten::pow', code: 'q = d.pow(2)', reads: ['d'], writes: ['q'] },
      { op: 'aten::mean', code: 'var = q.mean(-1, keepdim=True)', reads: ['q'], writes: ['var'] },
      { op: 'aten::add', code: 'a = var + eps', reads: ['var'], writes: ['a'] },
      { op: 'aten::rsqrt', code: 'r = torch.rsqrt(a)', reads: ['a'], writes: ['r'] },
      { op: 'aten::mul', code: 't = d * r', reads: ['d', 'r'], writes: ['t'] },
      { op: 'aten::mul', code: 'u = t * w', reads: ['t', 'w'], writes: ['u'] },
      { op: 'aten::add', code: 'y = u + b', reads: ['u', 'b'], writes: ['y'] },
    ],
  },
  layer_norm: {
    name: 'layer_norm',
    norm: 'layer',
    fused: true,
    code: 'F.layer_norm(x, (4096,), w, b, eps)',
    ops: [{
      op: 'aten::native_layer_norm',
      code: 'y, mean, rstd = native_layer_norm(x, w, b)',
      reads: ['x', 'w', 'b'],
      writes: ['y', 'mean', 'rstd'],
    }],
  },
}

/** 检查点第 3 题：每行除以这一行绝对值的和，照公式写成一行，3 个算子。 */
export const L1_LINE: OpLine = {
  name: 'l1_steps',
  code: 'x / x.abs().sum(-1, keepdim=True)',
  ops: [
    { op: 'aten::abs', code: 'p = x.abs()', reads: ['x'], writes: ['p'] },
    { op: 'aten::sum', code: 'm = p.sum(-1, keepdim=True)', reads: ['p'], writes: ['m'] },
    { op: 'aten::div', code: 'y = x / m', reads: ['x', 'm'], writes: ['y'] },
  ],
}

/** 旋钮的两项（哪种 Norm、哪种写法）对应 Notebook 里的哪一行。 */
export function lineOf(norm: NormKind, fused: boolean): NormLine {
  const name: NormLineName = norm === 'rms' ? (fused ? 'rms_norm' : 'rms_steps') : fused ? 'layer_norm' : 'layer_steps'
  return NORM_LINES[name]
}

export function tensorBytes(name: string, shape: NormShape = NOTEBOOK_SHAPE): number {
  const extent = EXTENTS[name]
  if (!extent) throw new Error(`norm.ts 不认识 ${name} 这个 Tensor：先在 EXTENTS 里写它多大`)
  return extentBytes(extent, shape)
}

/** 一个算子的四类读写（字节）。 */
export interface NormOpTraffic extends KindBytes {
  op: NormOp
}

export interface NormTraffic<L extends OpLine = NormLine> {
  line: L
  shape: NormShape
  ops: NormOpTraffic[]
  /** 四类读写各一共多少。 */
  sums: KindBytes
  /** 一共读写的字节。 */
  total: number
  /** 最少要搬：读到的每个输入读一遍，返回的结果写一遍。 */
  least: number
  /** 一共 ÷ 最少。 */
  ratio: number
  /** 中间结果进出显存的字节：读中间结果 + 写中间结果。 */
  temp: number
  /** 写回显存的中间结果里，和 x 一样大的那几个（按写出的先后）。 */
  fullTemps: string[]
  /** 写回显存的中间结果里，每行一个数的那几个。 */
  rowTemps: string[]
}

/** 按 hg.traffic 的算法数一行：每个算子读的每个 Tensor 读一遍、写的每个写一遍，分四类。 */
export function countNormTraffic<L extends OpLine>(line: L, shape: NormShape = NOTEBOOK_SHAPE): NormTraffic<L> {
  const ops: NormOpTraffic[] = []
  const sums: KindBytes = { read_input: 0, read_temp: 0, write_temp: 0, write_output: 0 }
  const inputsRead = new Set<string>()
  const fullTemps: string[] = []
  const rowTemps: string[] = []
  for (const op of line.ops) {
    const row: NormOpTraffic = { op, read_input: 0, read_temp: 0, write_temp: 0, write_output: 0 }
    for (const name of op.reads) {
      const input = NORM_INPUTS.includes(name)
      if (input) inputsRead.add(name)
      row[input ? 'read_input' : 'read_temp'] += tensorBytes(name, shape)
    }
    for (const name of op.writes) {
      const output = name === NORM_OUTPUT
      row[output ? 'write_output' : 'write_temp'] += tensorBytes(name, shape)
      if (!output) (EXTENTS[name] === 'full' ? fullTemps : rowTemps).push(name)
    }
    for (const { key } of TRAFFIC_KINDS) sums[key] += row[key]
    ops.push(row)
  }
  const total = TRAFFIC_KINDS.reduce((sum, { key }) => sum + sums[key], 0)
  const least = [...inputsRead].reduce((sum, name) => sum + tensorBytes(name, shape), 0) + tensorBytes(NORM_OUTPUT, shape)
  return {
    line, shape, ops, sums, total, least,
    ratio: total / least,
    temp: sums.read_temp + sums.write_temp,
    fullTemps,
    rowTemps,
  }
}

/** 一个中间结果被后面几个算子读了几遍。 */
export function readsOf(line: OpLine, name: string): number {
  return line.ops.reduce((count, op) => count + op.reads.filter((n) => n === name).length, 0)
}

// ── 一行交给一组（hg.rounds 的四轮）──────────────────────────────────────────

export type RoundName = 'steps' | 'two_pass' | 'one_read' | 'torch'

/** Notebook 用 hg.rounds 记的四轮：「一行交给一组」记 steps、two_pass，「整行留在寄存器里」记 one_read、torch。 */
export const ROUNDS: readonly RoundName[] = ['steps', 'two_pass', 'one_read', 'torch']
/** 默认记到 two_pass：合成一个 kernel，x 还读两遍（能跑但不好，03 第 1 节）。 */
export const ROUND_DEFAULT: RoundName = 'two_pass'

export interface RoundPlan {
  name: RoundName
  /** Notebook 里 rounds.add 的那一项。 */
  code: string
  /** 启动几个 kernel（steps 一个算子一个）。 */
  kernels: number
  /** x 从显存读几遍。 */
  xReads: number
  /** 按算法读写显存的字节。 */
  bytes: number
  /** 自己写的 kernel：计数器看不见，照代码数。 */
  own: boolean
}

/** 一轮读写显存多少。cached：two_pass 第二遍读 x 时，这一行还在缓存里，不回显存。 */
export function roundPlan(name: RoundName, cached: boolean, shape: NormShape = NOTEBOOK_SHAPE): RoundPlan {
  const x = extentBytes('full', shape)
  const w = extentBytes('col', shape)
  if (name === 'steps') {
    const line = NORM_LINES.rms_steps
    return { name, code: 'rms_steps(x)', kernels: line.ops.length, xReads: readsOf(line, 'x'), bytes: countNormTraffic(line, shape).total, own: false }
  }
  if (name === 'torch') {
    const line = NORM_LINES.rms_norm
    return { name, code: 'F.rms_norm(x, (4096,), w, eps)', kernels: line.ops.length, xReads: readsOf(line, 'x'), bytes: countNormTraffic(line, shape).total, own: false }
  }
  const xReads = name === 'two_pass' && !cached ? 2 : 1
  const code = name === 'two_pass' ? 'rms_two(x, w)' : 'rms_one(x, w)'
  return { name, code, kernels: 1, xReads, bytes: xReads * x + w + x, own: true }
}

/** hg.rounds 算带宽用的字节：计数器数出的 rms_norm「最少要搬」，x、w 各读一遍，结果写一遍。 */
export function roundsBytesMoved(shape: NormShape = NOTEBOOK_SHAPE): number {
  return countNormTraffic(NORM_LINES.rms_norm, shape).least
}

/** 读写显存的字节按峰值带宽（GB/s）搬完要多久（毫秒）。 */
export function fastestMs(bytes: number, gbps: number): number {
  return bytes / gbps / 1e6
}

/** HIP 一组的线程数（Notebook 的 config，同 %%hip 的默认值）。 */
export const GROUP_THREADS = HIP_BLOCK_DEFAULT
/** 一组几个 wave（本书的卡 wave 32）。 */
export const GROUP_WAVES = GROUP_THREADS / BOOK_WAVE

/**
 * 整张卡同时在算几行：按 2-6 的算法，一个 CU 最多住 SLOTS_PER_CU 个 wave，一组 GROUP_WAVES 个（只看 wave 的名额，示意）。
 * 同 2-9 原理一节的估法。
 */
export const LIVE_ROWS = (SLOTS_PER_CU / GROUP_WAVES) * BOOK_DEVICE.cus

// ── 整行留在寄存器里 ──────────────────────────────────────────────────────

/** HIP 的 rms_one、layer_one 每个线程留在寄存器里几个数：float v[16]。 */
export const SLOTS = 16
/** 场景比的行长：挑战里的 1000 列、Notebook 的 4096 列、两倍长的 8192 列、练习 2 的 262144 列。 */
export const SLOT_COLS = [1000, 4096, 8192, 262144] as const
export const SLOT_COLS_DEFAULT = 4096
/** HIP 的 block：Notebook 默认 256，挑战里说不够快可以改成 512、1024。 */
export const SLOT_BLOCKS = [256, 512, 1024] as const
/** Triton 的 num_warps：Notebook 默认 4，挑战里说可以改成 8、16。 */
export const SLOT_WARPS = [4, 8, 16] as const
/** 一个线程最多用几个 VGPR（RDNA 4 ISA，同模拟器的 maxVgprs）。 */
export const MAX_VGPRS = SIM_PARAMS.maxVgprs

export interface HipSlots {
  cols: number
  block: number
  /** 一组一共多少个位置：16 × block。 */
  capacity: number
  /** 线程 0 用上了几个位置（别的线程最多也是这么多）。 */
  perThread: number
  /** 空位：没有数、填 0 的位置。 */
  empty: number
  /** 装不下、没人读也没人写的列。 */
  missed: number
  fits: boolean
}

/** HIP 的一组装一行：第 t 个线程的第 k 个位置是第 t + k · block 列（同 rms_one 的循环）。 */
export function hipSlots(cols: number, block: number): HipSlots {
  const capacity = SLOTS * block
  return {
    cols,
    block,
    capacity,
    perThread: Math.min(SLOTS, Math.ceil(cols / block)),
    empty: Math.max(capacity - cols, 0),
    missed: Math.max(cols - capacity, 0),
    fits: cols <= capacity,
  }
}

/** 第 t 个线程的 16 个位置各是第几列；没有数的位置是 null（填 0）。 */
export function hipThreadSlots(t: number, cols: number, block: number): (number | null)[] {
  return Array.from({ length: SLOTS }, (_, k) => {
    const c = t + k * block
    return c < cols ? c : null
  })
}

/** 不小于 n 的 2 的幂，同 triton.next_power_of_2。 */
export function nextPow2(n: number): number {
  let p = 1
  while (p < n) p *= 2
  return p
}

export interface TritonSlots {
  cols: number
  numWarps: number
  wave: number
  /** BLOCK：不小于列数的 2 的幂。 */
  block: number
  /** 一个 program 几个线程：num_warps × wave。 */
  threads: number
  /** 平均每个线程拿几个数（BLOCK ÷ 线程数，至少 1 个）。 */
  perThread: number
  /** 空位：BLOCK 里 mask 掉、填 0 的位置。 */
  empty: number
  /** 每个线程拿的数放得进一个线程最多的 VGPR 吗（还没算别的变量）。 */
  fits: boolean
}

export function tritonSlots(cols: number, numWarps: number, wave: number = BOOK_WAVE): TritonSlots {
  const block = nextPow2(cols)
  const threads = numWarps * wave
  const perThread = Math.max(1, block / threads)
  return { cols, numWarps, wave, block, threads, perThread, empty: block - cols, fits: perThread <= MAX_VGPRS }
}

// ── 原理：方差的三种算法（FP32）─────────────────────────────────────────────

/** 一行 6 个数（示意），装进 8 个位置，后 2 个是空位（同 one_read 的寄存器位置，没有数的填 0）。 */
export const VAR_ROW: readonly number[] = [1.2, 0.4, -0.6, 2.1, 0.0, 1.7]
export const VAR_SLOTS = 8
/** 整行加的数：同 Notebook 挑战的 shifted，加 1000、不变、减 1000。 */
export const VAR_SHIFTS = [1000, 0, -1000] as const
/** 默认整行加 1000、用平方的均值减均值的平方：挑战起手代码原样，整行偏了就错（03 第 1 节「能跑但不好」）。 */
export const VAR_SHIFT_DEFAULT = 1000

/**
 * 方差的三种写法：square 是平方的均值减均值的平方（挑战起手代码）；center-all 是先减均值再平方、空位也算进去；
 * center 是先减均值再平方、只算有数的位置（改好的写法）。
 */
export type VarMethod = 'square' | 'center-all' | 'center'
export const VAR_METHODS: readonly VarMethod[] = ['square', 'center-all', 'center']
export const VAR_METHOD_DEFAULT: VarMethod = 'square'
/** Notebook 挑战的误差：rtol = atol = 5 × 10⁻³。 */
export const VAR_TOL = 5e-3

export interface VarTrace {
  method: VarMethod
  shift: number
  /** 有数的位置有几个（就是 cols）。 */
  n: number
  /** 每个位置的 FP32 输入，空位是 0。 */
  x: number[]
  /** 和（FP32，从左往右加；空位的 0 加进去不改变它）。 */
  sum: number
  /** 均值 μ = 和 ÷ n（FP32）。 */
  mean: number
  /** square：每个位置的 x²（FP32）；别的写法是 null。 */
  squares: number[] | null
  /** square：平方和、mean(x²)、μ²（FP32）。 */
  sumSquares: number | null
  meanSquares: number | null
  meanSquared: number | null
  /** center、center-all：每个位置的 x − μ 和 (x − μ)²（FP32）；没算进方差的位置是 null。 */
  diffs: (number | null)[] | null
  devSquares: (number | null)[] | null
  /** 算出来的方差（FP32）。 */
  variance: number
  /** 按同一组 FP32 输入、用双精度算的均值和方差。 */
  exactMean: number
  exactVariance: number
  /** r = 1 / √(σ² + ε)（FP32）；σ² + ε 不是正数时是 nan，同 rsqrtf。 */
  r: number
  /** n 个输出：(x − μ) · r（w = 1、b = 0，示意）。 */
  y: number[]
  /** 参考答案：按双精度算的 LayerNorm（同 Notebook 用 F.layer_norm 在 FP64 上算）。 */
  ref: number[]
  errors: number[]
  ok: boolean[]
  maxError: number
  passed: boolean
}

/** 一行 LayerNorm 的方差，按这种写法、每一步按 FP32 舍入算。 */
export function varianceTrace(
  method: VarMethod,
  shift: number,
  row: readonly number[] = VAR_ROW,
  slots: number = VAR_SLOTS,
): VarTrace {
  const n = row.length
  const x = Array.from({ length: slots }, (_, i) => (i < n ? Math.fround(row[i] + shift) : 0))
  let sum = 0
  for (const v of x) sum = Math.fround(sum + v)
  const mean = Math.fround(sum / n)

  let variance: number
  let squares: number[] | null = null
  let sumSquares: number | null = null
  let meanSquares: number | null = null
  let meanSquared: number | null = null
  let diffs: (number | null)[] | null = null
  let devSquares: (number | null)[] | null = null
  if (method === 'square') {
    squares = x.map((v) => Math.fround(v * v))
    let q = 0
    for (const s of squares) q = Math.fround(q + s)
    sumSquares = q
    meanSquares = Math.fround(q / n)
    meanSquared = Math.fround(mean * mean)
    variance = Math.fround(meanSquares - meanSquared)
  } else {
    // center-all 把空位也减去均值、平方、加进去；center 只算有数的位置。
    diffs = x.map((v, i) => (method === 'center-all' || i < n ? Math.fround(v - mean) : null))
    devSquares = diffs.map((d) => (d === null ? null : Math.fround(d * d)))
    let q = 0
    for (const s of devSquares) if (s !== null) q = Math.fround(q + s)
    variance = Math.fround(q / n)
  }

  const varEps = Math.fround(variance + Math.fround(EPS))
  const r = varEps > 0 ? Math.fround(1 / Math.sqrt(varEps)) : NaN
  const values = x.slice(0, n)
  const y = values.map((v) => Math.fround(Math.fround(v - mean) * r))
  const exactMean = values.reduce((s, v) => s + v, 0) / n
  const exactVariance = values.reduce((s, v) => s + (v - exactMean) ** 2, 0) / n
  const ref = values.map((v) => (v - exactMean) / Math.sqrt(exactVariance + EPS))
  const errors = y.map((v, i) => Math.abs(v - ref[i]))
  const ok = errors.map((e, i) => e <= VAR_TOL + VAR_TOL * Math.abs(ref[i]))
  const maxError = errors.some(Number.isNaN) ? NaN : Math.max(...errors)
  return {
    method, shift, n, x, sum, mean, squares, sumSquares, meanSquares, meanSquared, diffs, devSquares,
    variance, exactMean, exactVariance, r, y, ref, errors, ok, maxError, passed: ok.every(Boolean),
  }
}

/** FP32 在 value 附近相邻两个数差多少（value 的 ulp）。 */
export function ulpOf(value: number): number {
  const abs = Math.abs(value)
  if (abs === 0) return 2 ** -149
  return 2 ** (Math.floor(Math.log2(abs)) - 23)
}

/**
 * FP32 的数照原样写出来：FP32 的数都是有限位的二进制小数，最多写 digits 位小数，去掉末尾的 0。
 * 1001601.5625 照写，1001.2000122 写成 1001.2；负号用减号，nan 照 PyTorch 打印的写。
 */
export function fp32Text(value: number, digits = 4): string {
  if (Number.isNaN(value)) return 'nan'
  const text = Math.abs(value).toFixed(digits).replace(/\.?0+$/, '')
  if (text === '0') return '0'
  return value < 0 ? `−${text}` : text
}

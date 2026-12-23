/**
 * 2-7 少搬一次数据：三段探索和挑战里的数（纯函数，单测在 scripts/tests/forge-fusion.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：数一数搬了多少、耗时跟着字节走、自己加偏置；挑战对应「把 GELU 也放进来」
 * 「和分步写法比」。
 * - 数一数搬了多少（TrafficCounter）：字节按算法数，同 hello_gpu 的 hg.traffic（lab.py 的 _TrafficCounter、_count_traffic）。
 *   每个算子把它读的 Tensor 各读一遍、把结果写一遍；偏置 b 广播到每一行，只算一份（4 × cols 字节）。读写分四类：读输入
 *   （这一行开始之前就有的 x、b）、读中间结果、写中间结果（这一行里算出来、没有返回的）、写输出（返回的结果）。
 *   最少要搬 = 读到的每个输入读一遍 + 返回的结果写一遍。数出来的和 notebooks/common/tests/test_lab.py 的 test_traffic_* 一样。
 *   自己写的 kernel（mine：Notebook 挑战里的 bias_gelu）计数器看不见，照代码数：读 x、读偏置、写 out 各一遍。
 * - 耗时跟着字节走（BytesTime）：按 2-4 的屋顶线算最快多久（roofline.ts 的 balance）：搬数据按峰值带宽，运算按峰值算力，
 *   慢的那件说了算。torch 的四行按搬数据的时间画；融合 kernel 每个数算几次由旋钮定。峰值从哪来同 2-4（usePeak）。
 * - 自己加偏置（BiasIndex）：x 一行接一行排，第 i 个元素在第 ⌊i / cols⌋ 行、第 i % cols 列，加 bias[i % cols]。
 * - 挑战：★2 比 steps（torch 分步写法 F.gelu(x + b)）、★3 比 copy（out.copy_(x)）。归带宽管时，耗时之比就是字节之比。
 */
import { balance, ridgeOf, type Balance, type Peak } from '../roofline/roofline.ts'

export const STAGE_ID = 'forge-fusion'

/** FP32 一个数 4 字节。 */
export const ELEMENT_BYTES = 4

/** x 的形状：rows 行、cols 列（一维的 x 当成 1 行）；偏置 b 每列一个数。 */
export interface XShape {
  rows: number
  cols: number
}

/** Notebook 的数据：x 是 16384×4096 的 FP32（2²⁶ 个数），偏置 4096 个。 */
export const NOTEBOOK_SHAPE: XShape = { rows: 16384, cols: 4096 }

export function elementsOf(shape: XShape): number {
  return shape.rows * shape.cols
}

// ── 写法（同 hello_gpu 打印的）──────────────────────────────────────────────

/** 三四位有效数字、不用科学记数法，同 lab.py 的 _plain：3355.44 → 3355，21.47 → 21.5，6.5536 → 6.55。 */
export function plainNumber(value: number): string {
  const decimals = value > 0 ? Math.max(0, 2 - Math.floor(Math.log10(value))) : 0
  return value.toFixed(decimals)
}

/** 字节数写成十进制单位，同 lab.py 的 _bytes（hg.traffic 打印的就是这个）：268 MB、1.07 GB、16.4 KB。 */
export function trafficBytes(amount: number): string {
  for (const [unit, size] of [['GB', 1e9], ['MB', 1e6], ['KB', 1e3]] as const) {
    if (amount >= size) return `${plainNumber(amount / size)} ${unit}`
  }
  return `${amount.toFixed(0)} 字节`
}

/** 倍数写两位小数，同 hg.traffic 汇总表的「一共 ÷ 最少」：2.00、10.00、1.67。 */
export function ratioText(value: number): string {
  return value.toFixed(2)
}

// ── 数一数搬了多少（同 hg.traffic）──────────────────────────────────────────

/** hg.traffic 数的四类读写：键和表头同 lab.py 的 _TRAFFIC_KINDS。 */
export const TRAFFIC_KINDS = [
  { key: 'read_input', label: '读输入' },
  { key: 'read_temp', label: '读中间结果' },
  { key: 'write_temp', label: '写中间结果' },
  { key: 'write_output', label: '写输出' },
] as const

export type TrafficKind = (typeof TRAFFIC_KINDS)[number]['key']

/** 这一行开始之前就有的 Tensor：x 和偏置 b。 */
export const INPUTS: readonly string[] = ['x', 'b']
/** 偏置：每列一个数，广播到每一行。 */
export const BIAS = 'b'
/** 这一行返回的结果。 */
export const OUTPUT = 'y'

/** 一个算子：读哪些 Tensor、写出哪一个。 */
export interface TrafficOp {
  /** PyTorch 算子名（同 hg.traffic 表里的「算子」一列）；自己写的 kernel 写函数名。 */
  op: string
  /** 这一步算的是什么（按 Python 求值的先后拆开）。 */
  code: string
  reads: readonly string[]
  out: string
}

/** 一行代码：几个算子按顺序执行。 */
export interface TrafficLine {
  /** Notebook 里这一行的名字（hg.traffic、hg.compare 的键）。 */
  name: string
  /** 这一行的代码。 */
  code: string
  ops: readonly TrafficOp[]
  /** 自己写的 kernel：不经过 PyTorch 的算子，hg.traffic 看不见，照代码数。 */
  own: boolean
}

export type LineName = 'copy' | 'gelu' | 'bias_gelu' | 'steps' | 'mine'

/** 2-5 的 gelu_steps：照 tanh 近似公式一步一步写，前面先加偏置；按 Python 求值的先后拆成 9 个算子（同 2-5 的 GELU_STEPS）。 */
const STEPS_OPS: readonly TrafficOp[] = [
  { op: 'aten::add', code: 'v = x + b', reads: ['x', 'b'], out: 'v' },
  { op: 'aten::mul', code: 'a = 0.5 * v', reads: ['v'], out: 'a' },
  { op: 'aten::pow', code: 'p = v ** 3', reads: ['v'], out: 'p' },
  { op: 'aten::mul', code: 'q = 0.044715 * p', reads: ['p'], out: 'q' },
  { op: 'aten::add', code: 'r = v + q', reads: ['v', 'q'], out: 'r' },
  { op: 'aten::mul', code: 's = 0.7978845608 * r', reads: ['r'], out: 's' },
  { op: 'aten::tanh', code: 't = tanh(s)', reads: ['s'], out: 't' },
  { op: 'aten::add', code: 'u = 1 + t', reads: ['t'], out: 'u' },
  { op: 'aten::mul', code: 'y = a * u', reads: ['a', 'u'], out: 'y' },
]

/**
 * Notebook 里数过、比过的几行。copy、gelu、bias_gelu、steps 是「耗时跟着字节走」那四行（bias_gelu 也是「数一数搬了多少」
 * 那一行）；mine 是挑战里自己写的融合 kernel bias_gelu(x, b)。
 */
export const LINES: Readonly<Record<LineName, TrafficLine>> = {
  copy: { name: 'copy', code: 'x.clone()', own: false, ops: [{ op: 'aten::clone', code: 'y = x.clone()', reads: ['x'], out: 'y' }] },
  gelu: { name: 'gelu', code: 'F.gelu(x)', own: false, ops: [{ op: 'aten::gelu', code: 'y = gelu(x)', reads: ['x'], out: 'y' }] },
  bias_gelu: {
    name: 'bias_gelu',
    code: 'F.gelu(x + b)',
    own: false,
    ops: [
      { op: 'aten::add', code: 'v = x + b', reads: ['x', 'b'], out: 'v' },
      { op: 'aten::gelu', code: 'y = gelu(v)', reads: ['v'], out: 'y' },
    ],
  },
  steps: { name: 'steps', code: 'gelu_steps(x + b)', own: false, ops: STEPS_OPS },
  mine: {
    name: 'mine',
    code: 'bias_gelu(x, b)',
    own: true,
    ops: [{ op: 'bias_gelu', code: 'v = x[i] + b[i % cols]，y[i] = GELU(v)', reads: ['x', 'b'], out: 'y' }],
  },
}

/** 一个 Tensor 盖住多少字节：偏置一行（广播出来的维只算一份），别的都和 x 一样大。 */
export function tensorBytes(name: string, shape: XShape): number {
  return ELEMENT_BYTES * (name === BIAS ? shape.cols : elementsOf(shape))
}

export type KindBytes = Record<TrafficKind, number>

/** 一个算子的四类读写（字节）。 */
export interface OpTraffic extends KindBytes {
  op: TrafficOp
}

export interface LineTraffic {
  line: TrafficLine
  shape: XShape
  ops: OpTraffic[]
  /** 四类读写各一共多少。 */
  sums: KindBytes
  /** 一共读写的字节。 */
  total: number
  /** 最少要搬：读到的每个输入读一遍，返回的结果写一遍（一个 kernel 一次算完要搬的）。 */
  least: number
  /** 一共 ÷ 最少。 */
  ratio: number
  /** 中间结果进出显存的字节：写中间结果 + 读中间结果。 */
  temp: number
}

function zeroKinds(): KindBytes {
  return { read_input: 0, read_temp: 0, write_temp: 0, write_output: 0 }
}

/** 按 hg.traffic 的算法数一行：每个算子读的每个 Tensor 读一遍、结果写一遍，分四类。 */
export function countTraffic(line: TrafficLine, shape: XShape = NOTEBOOK_SHAPE): LineTraffic {
  const ops: OpTraffic[] = []
  const sums = zeroKinds()
  const inputsRead = new Set<string>()
  for (const op of line.ops) {
    const row: OpTraffic = { op, ...zeroKinds() }
    for (const name of op.reads) {
      const input = INPUTS.includes(name)
      if (input) inputsRead.add(name)
      row[input ? 'read_input' : 'read_temp'] += tensorBytes(name, shape)
    }
    row[op.out === OUTPUT ? 'write_output' : 'write_temp'] += tensorBytes(op.out, shape)
    for (const { key } of TRAFFIC_KINDS) sums[key] += row[key]
    ops.push(row)
  }
  const total = TRAFFIC_KINDS.reduce((sum, { key }) => sum + sums[key], 0)
  const least = [...inputsRead].reduce((sum, name) => sum + tensorBytes(name, shape), 0) + tensorBytes(OUTPUT, shape)
  return { line, shape, ops, sums, total, least, ratio: total / least, temp: sums.read_temp + sums.write_temp }
}

/** 选项：数一数搬了多少的旋钮。默认 F.gelu(x + b)（能跑但不好），最后一个是一个 kernel 算完的融合版。 */
export const COUNTER_LINES: readonly LineName[] = ['bias_gelu', 'steps', 'mine']

// ── 耗时跟着字节走（2-4 的屋顶线）──────────────────────────────────────────

/** 字节—耗时图里 torch 的四行（Notebook「耗时跟着字节走」的顺序），和挑战里的融合 kernel。 */
export const TIME_LINES: readonly LineName[] = ['copy', 'gelu', 'bias_gelu', 'steps', 'mine']

/** 旋钮：融合 kernel 每个数一共做几次浮点运算。加偏置 + GELU 在第一档附近（见页面「深入一点」）。 */
export const FUSED_FLOPS = [10, 100, 1000, 10000] as const
export const FUSED_FLOPS_DEFAULT = 10

/** 一行在屋顶线的假设下最快多久：torch 的四行只按搬数据算；融合 kernel 每个数做 flopsPerElement 次运算。 */
export function lineBalance(name: LineName, peak: Peak, flopsPerElement = 0, shape: XShape = NOTEBOOK_SHAPE): Balance {
  const flops = name === 'mine' ? flopsPerElement * elementsOf(shape) : 0
  return balance(peak, { flops, bytes: countTraffic(LINES[name], shape).total })
}

/** 融合 kernel 每个数要算到几次，运算的时间才赶上搬数据：拐点（FLOP/字节）× 每个数搬的字节。 */
export function breakEvenFlops(peak: Peak, shape: XShape = NOTEBOOK_SHAPE): number {
  return ridgeOf(peak) * (countTraffic(LINES.mine, shape).total / elementsOf(shape))
}

/** 两行一共搬的字节之比：归带宽管时，耗时之比就是它。 */
export function byteRatio(a: LineName, b: LineName, shape: XShape = NOTEBOOK_SHAPE): number {
  return countTraffic(LINES[a], shape).total / countTraffic(LINES[b], shape).total
}

// ── 自己加偏置 ──────────────────────────────────────────────────────────────

/** 场景里的小 x：3 行 5 列（列数不是 2 的幂，同挑战里 3×1000、7×333 那几种形状）。 */
export const BIAS_DEMO: XShape = { rows: 3, cols: 5 }

/** 偏置下标的三种写法：对的是 i % cols；另外两种是常见的错。 */
export type BiasIndexer = 'col' | 'row' | 'mod-rows'

export const BIAS_INDEXERS: readonly { key: BiasIndexer; code: string }[] = [
  { key: 'col', code: 'i % cols' },
  { key: 'row', code: 'i / cols' },
  { key: 'mod-rows', code: 'i % rows' },
]

/** 第 i 个元素在第几行、第几列（x 一行接一行排）。 */
export function cellOf(i: number, shape: XShape): { row: number; col: number } {
  return { row: Math.floor(i / shape.cols), col: i % shape.cols }
}

/** 按这种写法，第 i 个元素加的是第几个偏置（整数除法同 C 和 Triton：非负数向下取整）。 */
export function biasIndexOf(i: number, shape: XShape, indexer: BiasIndexer): number {
  if (indexer === 'row') return Math.floor(i / shape.cols)
  if (indexer === 'mod-rows') return i % shape.rows
  return i % shape.cols
}

export interface BiasCell {
  i: number
  row: number
  col: number
  /** 加的是第几个偏置。 */
  uses: number
  /** 加对了没有：该加的是这一列的那个。 */
  ok: boolean
}

/** x 的每个元素按这种写法加了哪个偏置，对不对。 */
export function biasCells(shape: XShape, indexer: BiasIndexer): BiasCell[] {
  return Array.from({ length: elementsOf(shape) }, (_, i) => {
    const { row, col } = cellOf(i, shape)
    const uses = biasIndexOf(i, shape, indexer)
    return { i, row, col, uses, ok: uses === col }
  })
}

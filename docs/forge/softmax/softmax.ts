/**
 * 2-9 Softmax：三段探索和原理一节里的数（纯函数，单测在 scripts/tests/forge-softmax.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：指数会溢出、一行交给一组、少读一遍：在线算法；
 * 挑战对应「只读一遍」「和 torch 比」。
 * - 指数会溢出（OverflowLab）：一行 [0, 1, 2] 整行加上 c（c = 1000 就是 Notebook 的第一行），照公式直接算或先减最大值。
 *   每一步都按 FP32 舍入（Math.fround）：超过 FP32 最大的数成了 inf，小到存不下成了 0，inf ÷ inf、0 ÷ 0 是 nan。
 *   e^x 先按双精度算再舍入，和 GPU 上 expf 的最后一位可能不一样，页面只显示三位有效数字。
 * - 一行交给一组（RowTeam）：一行 16 个数交给 4 个线程（示意；Notebook 里一组 256 个线程、一行 4096 个数）。
 *   线程 t 管第 t、t + 4、t + 8、t + 12 列：同 Notebook 的 three_pass，c 从 threadIdx.x 起、每次加 blockDim.x；
 *   Triton 的 three_pass_kernel 里第 c 个位置同样隔 BLOCK 列取一个。三遍：最大值、指数和、写输出。
 * - 少读一遍（OnlineSweep）：一个线程边读边记 m、s，同 Notebook 的 online：最大值变了，旧的 s 先乘 e^(m − m′)。
 *   这里按双精度算（示意），和两遍的算法比。
 * - 原理：一行多长、谁管一行（一组 256 个线程或一个 wave），每个线程拿几个数，one_read 的 v[16] 装不装得下；
 *   三种写法各读几遍 x，都回显存时一共搬多少字节（hg.rounds、hg.compare 的带宽都按读一遍、写一遍算）。
 */
import { BOOK_WAVE } from '../first-real-kernel/kernel.ts'
import { HIP_BLOCK_DEFAULT, TRITON_BLOCK_DEFAULT } from '../route-advanced/launch.ts'

export const STAGE_ID = 'forge-softmax'

// ── FP32 ──────────────────────────────────────────────────────────────────

/** FP32 最大的有限数：(2 − 2⁻²³) × 2¹²⁷ ≈ 3.40 × 10³⁸。 */
export const FP32_MAX = (2 - 2 ** -23) * 2 ** 127
/** e^x 超过 FP32 最大的数时 x 的界：ln(FP32 最大的数) ≈ 88.7。 */
export const EXP_LIMIT = Math.log(FP32_MAX)

export interface SoftmaxTrace {
  /** 每个数减去的数：先减最大值时是整行的最大值，照公式直接算时是 0。 */
  base: number
  /** x − base（FP32）。 */
  shifted: number[]
  /** e^(x − base)（FP32）。 */
  exps: number[]
  /** 指数和，按下标顺序加（FP32）。 */
  sum: number
  /** 每个指数除以指数和（FP32）。 */
  out: number[]
}

/** 一行 softmax，每一步都按 FP32 舍入：stable 是先减最大值，否则照公式直接算。 */
export function softmaxRow(x: readonly number[], stable: boolean): SoftmaxTrace {
  const values = x.map((v) => Math.fround(v))
  const base = stable ? Math.max(...values) : 0
  const shifted = values.map((v) => Math.fround(v - base))
  const exps = shifted.map((v) => Math.fround(Math.exp(v))) // 先按双精度算，再舍入到 FP32：太大是 inf，太小是 0
  let sum = 0
  for (const e of exps) sum = Math.fround(sum + e)
  const out = exps.map((e) => Math.fround(e / sum))
  return { base, shifted, exps, sum, out }
}

/**
 * 算出来的是哪种情况。ok：指数和是有限的正数，结果都对；overflow：每个指数都成了 inf；partial：有的指数成了 inf；
 * sum：每个指数都存得下，加起来成了 inf；underflow：每个指数都成了 0。
 */
export type RowOutcome = 'ok' | 'overflow' | 'partial' | 'sum' | 'underflow'

export function rowOutcome(trace: Pick<SoftmaxTrace, 'exps' | 'sum'>): RowOutcome {
  const inf = trace.exps.filter((e) => e === Infinity).length
  if (inf === trace.exps.length) return 'overflow'
  if (inf > 0) return 'partial'
  if (trace.sum === Infinity) return 'sum'
  if (trace.sum === 0) return 'underflow'
  return 'ok'
}

// ── 写法 ──────────────────────────────────────────────────────────────────

const SUP: Readonly<Record<string, string>> = {
  '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻',
}

/** 数字写成上标：38 → ³⁸，−998 → ⁻⁹⁹⁸。页面写 10 和 e 的几次方都用它。 */
export function superscript(value: number): string {
  return String(value).split('').map((c) => SUP[c] ?? c).join('')
}

/**
 * 一个 FP32 结果怎样显示：inf、nan 照 PyTorch 打印的写；0.001 到 1000 之间写三位有效数字（0.0900、1.00）；
 * 更大、更小的写成 a × 10ⁿ（6.08 × 10³⁷）。
 */
export function valueText(value: number): string {
  if (Number.isNaN(value)) return 'nan'
  if (value === Infinity) return 'inf'
  if (value === -Infinity) return '-inf'
  if (value === 0) return '0'
  const abs = Math.abs(value)
  if (abs >= 1e-3 && abs < 1e3) return value.toPrecision(3)
  let exponent = Math.floor(Math.log10(abs))
  let mantissa = Number((value / 10 ** exponent).toPrecision(3))
  if (Math.abs(mantissa) >= 10) {
    mantissa /= 10
    exponent += 1
  }
  return `${mantissa.toFixed(2)} × 10${superscript(exponent)}`
}

/** 整行加的数写成带符号的：+80、0、−1000（负号用减号）。 */
export function shiftText(shift: number): string {
  if (shift > 0) return `+${shift}`
  if (shift < 0) return `−${-shift}`
  return '0'
}

// ── 指数会溢出 ────────────────────────────────────────────────────────────

/** 一行三个数：Notebook 第一段的 [1000, 1001, 1002] 是它整行加 1000。 */
export const OVERFLOW_BASE: readonly number[] = [0, 1, 2]
/** 整行加多少：−1000 全部下溢；0、80 照公式也算得对；87 只有 e⁸⁹ 溢出；1000 全部溢出。 */
export const OVERFLOW_SHIFTS = [-1000, 0, 80, 87, 1000] as const
/** 默认是 Notebook 的第一行，照公式直接算（03 第 1 节「能跑但不好」）。 */
export const OVERFLOW_SHIFT_DEFAULT = 1000

// ── 一行交给一组 ──────────────────────────────────────────────────────────

/** 探索二的一行：16 个数（示意），最大的 3.0 在第 6 列。 */
export const TEAM_ROW: readonly number[] = [1.2, 0.4, -0.6, 2.1, 0.0, 1.7, 3.0, -1.1, 2.4, -0.3, 0.9, 1.0, -0.8, 2.6, 0.5, 1.4]
/** 一组 4 个线程（示意）。 */
export const TEAM_SIZE = 4
/** 步进器走几步：第一遍、合最大值、第二遍、合指数和、第三遍。 */
export const TEAM_STEPS = 5

export interface TeamWorker {
  id: number
  /** 管哪几列：第 id、id + size……列。 */
  cols: number[]
  /** 第一遍：自己那几列的最大值。 */
  max: number
  /** 第二遍：自己那几列的 e^(x − m) 之和（m 是整行的最大值）。 */
  sum: number
}

export interface TeamPlan {
  workers: TeamWorker[]
  /** 整行的最大值（block_max / tl.max 合出来的）。 */
  max: number
  /** 整行的指数和（block_sum / tl.sum 合出来的）。 */
  sum: number
  /** 每一列的 e^(x − m)。 */
  exps: number[]
  /** 每一列的结果 e^(x − m) ÷ s。 */
  out: number[]
}

/** 第 t 个线程管的列：t、t + size、t + 2·size……（每次隔一组的线程数，相邻的线程读相邻的数）。 */
export function teamCols(id: number, cols: number, size: number = TEAM_SIZE): number[] {
  const mine: number[] = []
  for (let c = id; c < cols; c += size) mine.push(c)
  return mine
}

/** 一行交给一组（同 Notebook 的 three_pass）：各自求最大值，合成整行的；各自求指数和，合成整行的；再各写各的。 */
export function teamPlan(row: readonly number[] = TEAM_ROW, size: number = TEAM_SIZE): TeamPlan {
  const ids = Array.from({ length: size }, (_, id) => id)
  const partMax = ids.map((id) => Math.max(...teamCols(id, row.length, size).map((c) => row[c])))
  const max = Math.max(...partMax)
  const exps = row.map((v) => Math.exp(v - max))
  const workers = ids.map((id) => {
    const cols = teamCols(id, row.length, size)
    return { id, cols, max: partMax[id], sum: cols.reduce((s, c) => s + exps[c], 0) }
  })
  const sum = workers.reduce((s, w) => s + w.sum, 0)
  return { workers, max, sum, exps, out: exps.map((e) => e / sum) }
}

/** 第 step 步（0 到 TEAM_STEPS）以后，这一行读了几遍、写了几遍，组里合了几次。 */
export function teamLedger(step: number): { reads: number; writes: number; merges: number } {
  const k = Math.max(0, Math.min(step, TEAM_STEPS))
  return {
    reads: k === 0 ? 0 : k <= 2 ? 1 : k <= 4 ? 2 : 3,
    writes: k === TEAM_STEPS ? 1 : 0,
    merges: k >= 4 ? 2 : k >= 2 ? 1 : 0,
  }
}

// ── 少读一遍：在线算法 ─────────────────────────────────────────────────────

/** 探索三的一串数（示意）：0 到 7 打乱了顺序。 */
export const ONLINE_ROW: readonly number[] = [2, 1, 4, 3, 6, 0, 5, 7]

export type OnlineOrder = 'given' | 'up' | 'down'

export const ONLINE_ORDERS: readonly { key: OnlineOrder; label: string }[] = [
  { key: 'given', label: '原样' },
  { key: 'up', label: '从小到大' },
  { key: 'down', label: '从大到小' },
]

export function orderedRow(order: OnlineOrder, row: readonly number[] = ONLINE_ROW): number[] {
  if (order === 'up') return [...row].sort((a, b) => a - b)
  if (order === 'down') return [...row].sort((a, b) => b - a)
  return [...row]
}

export interface OnlineStep {
  /** 读了几个数；第 0 步还没读，m 是 −∞，s 是 0。 */
  k: number
  /** 这一步读到的数。 */
  x: number | null
  /** 读完这个数以后：见过的最大值 m，以 m 为基准的指数和 s。 */
  m: number
  s: number
  /** 读之前的 m、s。 */
  prevM: number
  prevS: number
  /** 旧的 s 乘的数 e^(prevM − m)：最大值没变是 1，第一个数（m 从 −∞ 起）是 0。 */
  scale: number | null
  /** 最大值变了、旧的 s 要换基准（第一个数不算）。 */
  rebased: boolean
}

/** 边读边记 m 和 s（同 Notebook 的 online：s = s · e^(m − m′) + e^(x − m′)）。 */
export function onlineSteps(row: readonly number[]): OnlineStep[] {
  const steps: OnlineStep[] = [{ k: 0, x: null, m: -Infinity, s: 0, prevM: -Infinity, prevS: 0, scale: null, rebased: false }]
  let m = -Infinity
  let s = 0
  row.forEach((x, i) => {
    const bigger = Math.max(m, x)
    const scale = Math.exp(m - bigger)
    const next = s * scale + Math.exp(x - bigger)
    steps.push({ k: i + 1, x, m: bigger, s: next, prevM: m, prevS: s, scale, rebased: i > 0 && bigger > m })
    m = bigger
    s = next
  })
  return steps
}

/** 两遍的算法：先读一遍求 m，再读一遍求 Σ e^(x − m)。 */
export function twoPass(row: readonly number[]): { m: number; s: number } {
  const m = Math.max(...row)
  return { m, s: row.reduce((sum, x) => sum + Math.exp(x - m), 0) }
}

// ── 原理：一行交给谁、读几遍 ───────────────────────────────────────────────

/** Notebook 的数据：16384 行 × 4096 列的 FP32（同 2-7 的 x，2²⁶ 个数）。 */
export const NOTEBOOK_ROWS = 16384
export const NOTEBOOK_COLS = 4096
export const ELEMENTS = NOTEBOOK_ROWS * NOTEBOOK_COLS
export const ELEMENT_BYTES = 4
export const X_BYTES = ELEMENTS * ELEMENT_BYTES

/** HIP 的 one_read 每个线程留在寄存器里的数：float v[16]。 */
export const ONE_READ_SLOTS = 16
/** Notebook 里 HIP 一组的线程数（config 的 block，同 %%hip 的默认值）。 */
export const ROW_GROUP_THREADS = HIP_BLOCK_DEFAULT
/** Triton 的 three_pass、online 一次读几个数（Notebook 的 BLOCK）。 */
export const ROW_BLOCK = TRITON_BLOCK_DEFAULT
/** wave 大小：本书的卡默认 wave 32（同 2-2）。 */
export const WAVE = BOOK_WAVE

/** 原理一节比的三种行长：练习 1 的 256 列、正文的 4096 列、练习 2 的 262144 列，都是 2²⁶ 个数。 */
export const ROW_LENGTHS = [256, NOTEBOOK_COLS, 262144] as const

export interface RowFit {
  /** 2²⁶ 个数一共几行：一组管一行，也就是派几组。 */
  rows: number
  /** 每个线程拿几个数。 */
  perThread: number
  /** HIP 的 one_read（每个线程 float v[16]）装不装得下一行。 */
  fits: boolean
  /** 一共派出几个 wave。 */
  waves: number
}

/** 一行 cols 个数交给 threads 个线程（一组 256 个或一个 wave 32 个）：几行、每个线程几个、one_read 装不装得下、派几个 wave。 */
export function rowFit(cols: number, threads: number, elements: number = ELEMENTS): RowFit {
  const rows = elements / cols
  return {
    rows,
    perThread: Math.ceil(cols / threads),
    fits: cols <= ONE_READ_SLOTS * threads,
    waves: rows * Math.ceil(threads / WAVE),
  }
}

export type PassName = 'three_pass' | 'online' | 'one_read'

/** 三种写法，按 Notebook 记的先后。 */
export const PASSES: readonly PassName[] = ['three_pass', 'online', 'one_read']

/** 每种写法把 x 读几遍；都只写一遍结果。每次读都回显存时，一共搬 (读的遍数 + 1) × X_BYTES 字节。 */
export const PASS_READS: Readonly<Record<PassName, number>> = { three_pass: 3, online: 2, one_read: 1 }

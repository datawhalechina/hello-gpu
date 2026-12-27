/**
 * 3-9 Attention：在线 Softmax 与分块：关卡页四个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-attention.test.mjs）。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：在线 softmax：一块一块地推、中间矩阵：照公式算要搬多少、分块：一组
 * query 一起读 K、V；挑战对应「直接算」「改 mine」「拿证据」。
 * - 在线 softmax（OnlineStepper）：同 hello_gpu 的 hg.online（attention.py）。数据是 Notebook 动手第一段的 q、k、v（samples.json
 *   的 online：CPU 上 torch.manual_seed(0) 以后生成，FP64），step 同 Notebook，判对照 _step_problem，话也照它写。
 * - 中间矩阵（MiddleMatrix）：字节照 hg.traffic 数 Notebook 的 naive：四个算子 bmm、div、_softmax、bmm，每个算子把读的 Tensor
 *   读一遍、结果写一遍（2-7 的 fusion.ts，test_attention.py 的 test_traffic_sees_the_intermediate_matrices_of_naive）；融合成
 *   一个 kernel 时只剩最少要搬的。时间是推算的下限：搬数据按 2-4 参考记录的峰值带宽（ROOF），两次矩阵乘按同一条记录里
 *   FP16 torch.mm 的算力（3-8 的 MM16）。
 * - 分块（TileLayout）：S 的一块 16 × 16 怎样放在一个 wave 的 32 个 lane 上（ISA 7.12.2 节，3-8 的 dSlot、gpuopenSlot）。
 *   两条路线都算 Sᵀ = K·Qᵀ：HIP 照这样写，Triton 的 TTGIR 写 isTranspose = true。lane i、i + 16 拿第 i 个 query 的 16 个分数，
 *   换成 FP16 的权重以后原地就是乘 V 那条 WMMA 要的输入（HIP 的 B = Pᵀ，Triton 的 A = P）。
 * - 实测并排（AttentionBench）：Notebook 里 hg.rounds 那张表的每一行：账（S、P 进不进显存、K、V 一共读几遍、乘法用什么）和
 *   耗时，耗时默认画这一关的参考记录（HERE）。读者可以贴自己的表（3-6 的 parseRoundsTable，挑战的 hg.compare 表用 3-8 的
 *   parseCompareTable）。
 * - 编译样例：samples.json。scripts/course/attention-samples.py 在参考机器上把 Notebook 里的 kernel 编成 gfx1201 的汇编（编译器
 *   同这一关参考运行里的 hg.occupancy、hg.isa），用 hello_gpu.registers（hg.occupancy 的同一份代码）读 VGPR、scratch、LDS，用
 *   hg.isa 的代码列几行的指令。
 * - 实测：2-4 关的参考记录（ROOF、MM16，推算下限用）；这一关的参考记录里 hg.sdpa、hg.traffic、hg.rounds 和挑战 hg.compare
 *   打印的数（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */
import data from './samples.json' with { type: 'json' }
import { HARDWARE_DEVICES } from '../../course/hardware.ts'
import { texNumber } from '../../course/richText.ts'
import { TRAFFIC_KINDS, trafficBytes, type TrafficKind } from '../../forge/fusion/fusion.ts'
import { BOOK } from '../rdna4-microarch/microarch.ts'
import { ROOF, readMsOf } from '../gemm-tiling/gemm.ts'
import {
  MM16, dSlot, gpuopenSlot, opCount, opsStarting, parseCompareTable, type SampleOps as LineOps, type Slot, type Slot32,
} from '../gemm-matrix-cores/matrix.ts'
import { TableError, parseRoundsTable, speedText, timesText, type PastedRound } from '../wave-cooperation/waves.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-attention'

export type Route = 'hip' | 'triton'

export { BOOK, MM16, ROOF, TRAFFIC_KINDS, TableError, opCount, opsStarting, readMsOf, speedText, timesText, trafficBytes }
export type { PastedRound, TrafficKind }

// ── 写法（同 hello_gpu 打印的） ────────────────────────────────────────────

/** 同 hg.online 的 _number（Python 的 .4g）：4 位有效数字、去掉末尾的 0；指数小于 -4 或不小于 4 时写成 1.234e+04。 */
export function g4(value: number): string {
  if (Number.isNaN(value)) return 'nan'
  if (!Number.isFinite(value)) return value < 0 ? '-∞' : '∞'
  if (value === 0) return '0'
  const [mantissa, power] = value.toExponential(3).split('e')
  const exponent = Number(power)
  const trim = (text: string) => (text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text)
  if (exponent < -4 || exponent >= 4) {
    return `${trim(mantissa)}e${exponent < 0 ? '-' : '+'}${String(Math.abs(exponent)).padStart(2, '0')}`
  }
  return trim(value.toFixed(3 - exponent))
}

/** 很小的误差写进公式：两位有效数字，2.2 \times 10^{-16}；0 写「0」。 */
export const tinyTex = (value: number) => (value === 0 ? '0' : texNumber(value.toExponential(1)))

// ── 探索一：在线 softmax，一块一块地推（同 hg.online） ───────────────────────

interface SampleRow {
  keys: string
  block_max: number
  m: number
  alpha: number | null
  l: number
  acc: number[]
  ok: boolean
}

/** hg.online 在 CPU 上走出来的一遍（samples.json）：单测拿它核对 walkOnline。 */
export interface SampleWalk {
  rows: SampleRow[]
  out: number[]
  error: number
  problem: string | null
}

/** Notebook 动手第一段的数据和 hg.online 的表（samples.json，CPU、FP64）。 */
export const ONLINE = data.online as {
  q: number[]
  k: number[][]
  v: number[][]
  walks: Record<string, SampleWalk>
  bugs: Record<'acc' | 'l', SampleWalk & { block: number }>
  sources: { step: string[]; data: string[] }
}

/** 一个 query 的维数（Notebook 第一段 d = 8）和 key 的个数（16）。 */
export const ONLINE_D = ONLINE.q.length
export const ONLINE_KEYS = ONLINE.k.length
/** 一块几个 key：1 是 2-9 的写法，一个一个地读；16 一次读完，就是普通的 softmax。Notebook 用 4。 */
export const BLOCKS = [1, 2, 4, 8, 16] as const
export const BLOCK_DEFAULT = 4
/** hg.online 判对的相对误差：step 收到的是 FP64。 */
export const RTOL = 1e-9

/** step 的三种写法：Notebook 的写法，和两种忘了换基准的（Notebook 正文让读者试的就是第一种）。 */
export type StepKind = 'right' | 'acc' | 'l'
export const STEP_KINDS: readonly { key: StepKind; label: string; line: string }[] = [
  { key: 'right', label: '照 Notebook 写', line: 'return m_new, l * alpha + p.sum(), acc * alpha + p @ v' },
  { key: 'acc', label: '$\\mathrm{acc}$ 不乘 $\\alpha$', line: 'return m_new, l * alpha + p.sum(), acc + p @ v' },
  { key: 'l', label: '$l$ 不乘 $\\alpha$', line: 'return m_new, l + p.sum(), acc * alpha + p @ v' },
]

/** 一个 query 读到某一步的三样状态：m、l 各一个数，acc 是 d 个数。 */
export interface OnlineState {
  m: number
  l: number
  acc: number[]
}

/** 读进一块以后：同 hg.online 表里的一行，再加上这一块的分数、权重和读之前的状态。 */
export interface WalkRow {
  /** 第几块，从 1 起。 */
  index: number
  /** 这一块的 key：第 start 个到第 end − 1 个。 */
  start: number
  end: number
  /** hg.online 表里的写法：「4–7」，只有一个 key 时「3」。 */
  keys: string
  /** 这一块每个 key 的分数 s = q·k·scale。 */
  scores: number[]
  blockMax: number
  /** step 算的权重 e^(s − m′)，以新的 m 为基准。 */
  weights: number[]
  /** α = e^(m − m′)；hg.online 在 m′ 不是有限的数、或者 m 变小了时写 —（这里是 null）。 */
  alpha: number | null
  before: OnlineState
  after: OnlineState
  /** 读完这一块第一处不对的地方（同 hg.online 的 _step_problem）；对是 null。 */
  problem: string | null
}

export interface Walk {
  block: number
  kind: StepKind
  rows: WalkRow[]
  /** 读完：O = acc / l。 */
  out: number[]
  /** 照定义算的 softmax(q·Kᵀ·scale)·V。 */
  expect: number[]
  /** out 和 expect 最多差多少。 */
  error: number
  /** 第一处不对的地方（哪一块、哪一样）；都对是 null。 */
  problem: string | null
}

/** 每个 key 的分数 s_j = (Σ q[d]·k[j][d]) · scale，scale 不写时是 1/√d（同 F.scaled_dot_product_attention）。 */
export function scoresOf(q: readonly number[], k: readonly (readonly number[])[], scale = 1 / Math.sqrt(q.length)): number[] {
  return k.map((row) => row.reduce((sum, x, d) => sum + x * q[d], 0) * scale)
}

/**
 * hg.online 的 _step_problem：读完第 t 块（scores、values 是读过的全部 key）以后，(m, l, acc) 对不对。
 * 公式写成 `$…$`，换成纯文字（plainText）和 hg.online 打印的一字不差。
 */
export function stepProblem(t: number, state: OnlineState, scores: readonly number[], values: readonly (readonly number[])[],
  rtol = RTOL): string | null {
  const { m, l, acc } = state
  if (![m, l, ...acc].every(Number.isFinite)) {
    return `第 ${t} 块读完，$m$、$l$、$\\mathrm{acc}$ 里出现了 inf 或 nan：$e$ 的指数要先减去最大值，$m$ 一开始是 $-\\infty$ 时也是`
  }
  const biggest = Math.max(...scores)
  if (Math.abs(m - biggest) > rtol * Math.max(1, Math.abs(biggest))) {
    return `第 ${t} 块读完，$m$ 是 ${g4(m)}，读过的分数里最大的是 ${g4(biggest)}：$m$ 要记见过的最大分数，新的一块来了取 $\\max(m, \\text{这一块的最大分数})$`
  }
  const weights = scores.map((s) => Math.exp(s - m))
  const wantL = weights.reduce((a, b) => a + b, 0)
  if (Math.abs(l - wantL) > rtol * wantL) {
    return `第 ${t} 块读完，$l$ 是 ${g4(l)}，按 $m = ${texNumber(g4(m))}$ 当基准应该是 $\\sum e^{s-m} = ${texNumber(g4(wantL))}$：旧的 $l$ 换到新的基准上了吗（乘 $e^{m-m'}$）？`
  }
  for (let i = 0; i < acc.length; i++) {
    const want = weights.reduce((sum, w, j) => sum + w * values[j][i], 0)
    const scale = weights.reduce((sum, w, j) => sum + w * Math.abs(values[j][i]), 0)
    if (Math.abs(acc[i] - want) > rtol * scale + 1e-300) {
      return `第 ${t} 块读完，acc[${i}] 是 ${g4(acc[i])}，按 $m = ${texNumber(g4(m))}$ 当基准应该是 $\\sum e^{s-m} \\cdot v[:, ${i}] = ${texNumber(g4(want))}$：旧的 $\\mathrm{acc}$ 也要换到新的基准上（乘 $e^{m-m'}$），再加上这一块的 $e^{s-m'} \\cdot v$`
    }
  }
  return null
}

/**
 * 一个 query 的在线 softmax，一块一块地推（同 hg.online(step, q, k, v, block=…)）：m 从 −∞、l 从 0、acc 从全 0 起，每读一块
 * 照 kind 那种 step 更新：m′ = max(m, 这一块的最大分数)，α = e^(m − m′)，p = e^(s − m′)，l′ = l·α + Σp，acc′ = acc·α + p·V。
 * 每块读完按定义核对；读完 O = acc / l，和 softmax(q·Kᵀ·scale)·V 比。
 */
export function walkOnline(block: number, kind: StepKind = 'right', q: readonly number[] = ONLINE.q,
  k: readonly (readonly number[])[] = ONLINE.k, v: readonly (readonly number[])[] = ONLINE.v): Walk {
  if (!Number.isInteger(block) || block < 1) throw new RangeError(`一块几个 key 必须是正整数，现在是 ${block}`)
  const d = q.length
  const scores = scoresOf(q, k)
  let state: OnlineState = { m: -Infinity, l: 0, acc: Array(d).fill(0) }
  const rows: WalkRow[] = []
  let problem: string | null = null
  for (let start = 0, index = 1; start < k.length; start += block, index++) {
    const end = Math.min(start + block, k.length)
    const s = scores.slice(start, end)
    const blockMax = Math.max(...s)
    const m = Math.max(state.m, blockMax)
    const alpha = Math.exp(state.m - m)
    const weights = s.map((x) => Math.exp(x - m))
    const sum = weights.reduce((a, b) => a + b, 0)
    const acc = state.acc.map((old, i) => (kind === 'acc' ? old : old * alpha) + weights.reduce((t, w, j) => t + w * v[start + j][i], 0))
    const after: OnlineState = { m, l: (kind === 'l' ? state.l : state.l * alpha) + sum, acc }
    const found = stepProblem(index, after, scores.slice(0, end), v.slice(0, end))
    problem = problem ?? found
    rows.push({
      index, start, end, keys: end - start > 1 ? `${start}–${end - 1}` : String(start), scores: s, blockMax, weights,
      alpha: Number.isFinite(m) && state.m <= m ? Math.exp(state.m - m) : null, before: state, after, problem: found,
    })
    state = after
  }
  const out = state.acc.map((x) => x / state.l)
  const top = Math.max(...scores)
  const w = scores.map((s) => Math.exp(s - top))
  const total = w.reduce((a, b) => a + b, 0)
  const expect = Array.from({ length: d }, (_, i) => w.reduce((t, x, j) => t + (x / total) * v[j][i], 0))
  const error = Math.max(...out.map((x, i) => Math.abs(x - expect[i])))
  return { block, kind, rows, out, expect, error, problem }
}

// ── 探索二：中间矩阵，照公式算要搬多少（同 hg.traffic） ─────────────────────

/** attention 的尺寸：head 数（batch 是 1，合起来算作 head）、N 个 query、L 个 key、每个 head d 维。 */
export interface Shape {
  heads: number
  N: number
  L: number
  d: number
}

/** Notebook 动手第二、三段的数据：16 个 head，N = L = 4096，d = 64；挑战的长序列：8 个 head，N = L = 8192。 */
export const HANDS_ON: Shape = { heads: 16, N: 4096, L: 4096, d: 64 }
export const LONG: Shape = { heads: 8, N: 8192, L: 8192, d: 64 }
/** 探索二的两个旋钮：N = L 取几、几个 head（d 都是 64）。 */
export const LENGTHS = [1024, 2048, 4096, 8192, 16384] as const
export const HEAD_CHOICES = [8, 16] as const
/** FP16 一个数 2 字节。 */
export const HALF = 2

/** Q（或 O）一共几个字节：head 数 × N × d × 2。 */
export function queryBytes(s: Shape): number {
  return s.heads * s.N * s.d * HALF
}

/** K（或 V）一共几个字节：head 数 × L × d × 2。 */
export function keyBytes(s: Shape): number {
  return s.heads * s.L * s.d * HALF
}

/** 一个中间矩阵（S、除以 √d 以后的那份、P）几个字节：head 数 × N × L × 2。 */
export function matrixBytes(s: Shape): number {
  return s.heads * s.N * s.L * HALF
}

/** 最少要搬的：Q、K、V 读一遍，O 写一遍（同 hg.traffic 的「最少要搬」）。 */
export function leastBytes(s: Shape): number {
  return 2 * queryBytes(s) + 2 * keyBytes(s)
}

/** 一个算子读写的字节，按 hg.traffic 的四类分。 */
export type OpBytes = { op: string; code: string } & Record<TrafficKind, number>

const op = (name: string, code: string, bytes: Partial<Record<TrafficKind, number>>): OpBytes =>
  ({ op: name, code, read_input: 0, read_temp: 0, write_temp: 0, write_output: 0, ...bytes })

/**
 * Notebook 的 naive（torch.softmax(q @ k.mT / math.sqrt(d), dim=-1) @ v）经过的四个算子：q @ k.mT 读 Q、K，写 S；除以 √d
 * 读 S、写一份新的；softmax 读它、写 P；@ v 读 P、V，写 O。中间结果一共读写 6 次 N × L（同 test_attention.py）。
 */
export function naiveOps(s: Shape): OpBytes[] {
  const S = matrixBytes(s)
  return [
    op('aten::bmm', 'q @ k.mT', { read_input: queryBytes(s) + keyBytes(s), write_temp: S }),
    op('aten::div', '/ math.sqrt(d)', { read_temp: S, write_temp: S }),
    op('aten::_softmax', 'torch.softmax(…, dim=-1)', { read_temp: S, write_temp: S }),
    op('aten::bmm', '@ v', { read_input: keyBytes(s), read_temp: S, write_output: queryBytes(s) }),
  ]
}

/** 融合成一个 kernel（SDPA 的融合后端、动手的 row 和分块）：Q、K、V 读一遍，O 写一遍，S、P 不进显存。 */
export function fusedOps(s: Shape): OpBytes[] {
  return [op('一个 kernel', 'F.scaled_dot_product_attention', { read_input: queryBytes(s) + 2 * keyBytes(s), write_output: queryBytes(s) })]
}

/** 几个算子一共读写多少字节。 */
export function totalBytes(ops: readonly OpBytes[]): number {
  return ops.reduce((sum, o) => sum + o.read_input + o.read_temp + o.write_temp + o.write_output, 0)
}

/** 两次矩阵乘的浮点运算次数：Q·Kᵀ、P·V 各 2·N·L·d 次，每个 head 一份（softmax 的指数不算）。 */
export function attentionFlops(s: Shape): number {
  return 4 * s.heads * s.N * s.L * s.d
}

/** 照 2-4 参考记录里 FP16 torch.mm（4096³）的算力，做完这么多浮点运算要几毫秒（推算的下限）。 */
export function matrixMsOf(flops: number): number {
  return (flops / (MM16.tflops * 1e12)) * 1e3
}

/** 推算的毫秒数，页面正文和 MiddleMatrix 用同一种写法：1 ms 以上两位小数，0.1 ms 以上三位，再小写两位有效数字。 */
export function msText(ms: number): string {
  return ms >= 1 ? ms.toFixed(2) : ms >= 0.1 ? ms.toFixed(3) : ms.toPrecision(2)
}

/** 本书那张卡（RX 9070 XT）的显存容量（产品页，GB）。 */
export const VRAM_GB = HARDWARE_DEVICES['rx-9070-xt'].params.vramSize.value as number

/** 一种尺寸的账：naive 和融合的各搬多少、推算的下限各多少毫秒、一个中间矩阵占显存的几成。 */
export interface TrafficAccount {
  naive: OpBytes[]
  fused: OpBytes[]
  naiveBytes: number
  fusedBytes: number
  /** 中间结果的读写（naive 里 6 次 N × L）。 */
  tempBytes: number
  matrix: number
  flops: number
  /** naive：光搬数据就要这么久（按峰值带宽）。 */
  naiveMs: number
  /** 融合：搬数据的下限、两次矩阵乘的下限，慢的那件说了算。 */
  fusedReadMs: number
  computeMs: number
  fusedMs: number
  /** 一个中间矩阵占显存的比例（RX 9070 XT 的 16 GB）。 */
  ofVram: number
}

export function trafficOf(s: Shape): TrafficAccount {
  const naive = naiveOps(s)
  const fused = fusedOps(s)
  const naiveBytes = totalBytes(naive)
  const fusedBytes = totalBytes(fused)
  const flops = attentionFlops(s)
  const computeMs = matrixMsOf(flops)
  const fusedReadMs = readMsOf(fusedBytes)
  return {
    naive, fused, naiveBytes, fusedBytes, tempBytes: naive.reduce((t, o) => t + o.read_temp + o.write_temp, 0),
    matrix: matrixBytes(s), flops, naiveMs: readMsOf(naiveBytes), fusedReadMs, computeMs,
    fusedMs: Math.max(fusedReadMs, computeMs), ofVram: matrixBytes(s) / (VRAM_GB * 1e9),
  }
}

// ── 探索三：分块，S 的一块放在哪 ─────────────────────────────────────────────

/** 一条 WMMA 的块是 16 × 16（wave32，ISA 7.12.2 节）。 */
export const TILE = 16

/**
 * S 的一块（16 个 query × 16 个 key）里第 query 行、第 key 列的分数放在哪（FP32 的累加）。两条路线算的都是 Sᵀ = K·Qᵀ：
 * D = Sᵀ 的第 key 行、第 query 列，在 lane {key[3], query[3:0]} = query + 16·⌊key / 8⌋ 的第 key % 8 个 VGPR（3-8 的 dSlot）。
 */
export function scoreSlot(query: number, key: number): Slot32 {
  return dSlot(key, query)
}

/**
 * 同一个数换成 FP16 的权重以后，当乘 V 那条 WMMA 的输入：HIP 是 Oᵀ = Vᵀ·Pᵀ 的 B（K 是 key，列是 query），Triton 是 O = P·V 的
 * A（行是 query，K 是 key）。照 GPUOpen 的写法都在 lane query + 16·⌊key / 8⌋ 的第 key % 8 个 FP16，也就是第 ⌊(key % 8) / 2⌋
 * 个 VGPR 的低（0）或高（1）16 位（3-8 的 gpuopenSlot）。
 */
export function weightSlot(query: number, key: number): Slot {
  return gpuopenSlot(query, key)
}

// ── 编译样例（samples.json，参考机器上编的） ────────────────────────────────

export interface Built {
  /** 一组几个线程（HIP）。 */
  block?: number
  /** 汇编里写了几条 WMMA。 */
  wmma: number
  vgpr: number
  scratch: number
  lds: number
  /** hg.occupancy：一条 SIMD 住几个 wave。 */
  waves: number
}

/** 一行源码编出的指令（同 3-8），再加上这一行一共几条。 */
export interface SampleOps extends LineOps {
  total: number
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as { hip: Record<'row' | 'tile16' | 'mine', string[]>; triton: Record<'row_kernel' | 'tile_kernel', string[]> }
export const HIP_ROWS = data.hip.rows as Record<'row' | 'tile16' | 'mine', Built>
export const HIP_LINES = data.hip.lines as {
  row: Record<'scores' | 'weights' | 'values', SampleOps>
  tile16: Record<'scores' | 'max' | 'weights' | 'values' | 'store', SampleOps>
}
/** 往显存写的指令：整个 kernel 几条、写 O 的那一行几条（一样多，循环里就不写显存）。 */
export const HIP_STORES = data.hip.stores as Record<'row' | 'tile16', { all: number; line: number }>
export type TritonName = 'row' | '16×16 · 1 个 wave' | '64×64 · 4 个 wave'
export const TRITON_TILES = ['16×16 · 1 个 wave', '64×64 · 4 个 wave'] as const
export const TRITON_ROWS = data.triton.rows as Record<TritonName, Built & { kernel: string; BN: number; BM?: number; warps: number }>
export const TRITON_LINES = data.triton.lines as {
  row: Record<'scores' | 'max' | 'weights' | 'values', SampleOps>
} & Record<(typeof TRITON_TILES)[number], Record<'scores' | 'max' | 'weights' | 'values' | 'store', SampleOps>>
/** TTGIR 里 tl.dot 的 WMMA 布局，和权重进第二个 tl.dot 之前的 convert_layout（累加的布局 → 第几个操作数的布局）。 */
export const TRITON_LAYOUT = data.triton.layout as {
  text: string
  version: number
  isTranspose: boolean
  convert: { type: string; opIdx: number; kWidth: number } | null
}

/** 在 lane 之间换数的指令（3-6）：ds_bpermute、v_permlane、DPP。 */
export function exchanges(sample: SampleOps): number {
  return sample.ops.filter((o) => /^(ds_bpermute|ds_permute|v_permlane)|_dpp$/.test(o.op)).reduce((sum, o) => sum + o.count, 0)
}

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆）。数从条目的单元输出（hg.sdpa、hg.traffic、hg.rounds、hg.compare 打印的）照抄，
 * 单测逐个核对档案原文；耗时都是中位数（ms）。
 * - sdpa：动手第二段 hg.sdpa 打印的「不指定后端时默认挑」，和三个后端（都能用）同 FP32 照公式算的最多差多少。
 * - traffic：hg.traffic 那张汇总表的 naive、sdpa 两行：一共搬多少、中位数。
 * - rounds：动手 hg.rounds 最后打印的那张表（16 个 head，N = L = 4096），名字同 Notebook（AttentionBench 默认画它）。
 * - direct、board：挑战「直接算」「拿证据」两张 hg.compare 表（8 个 head，N = L = 8192）；board 的 mine 是参考解（HIP：一组
 *   4 个 wave、各管 16 个 query，K、V 的一块放进 LDS 共用，查越界，mine_block = 128；Triton：tile，BM = BN = 64、4 个 wave）。
 * - ways：参考运行末尾附加的单元，几种写法和 torch、naive 在同一张表里计时（HIP：动手的 tile16 加上查越界、参考解；
 *   Triton：几种块）。
 */
export const HERE = {
  hip: {
    entry: 'trial-attention/hip-rx-9070-xt-2026-12-23',
    sdpa: { default: 'FLASH_ATTENTION', errors: { FLASH_ATTENTION: 4.6e-5, EFFICIENT_ATTENTION: 4.6e-5, MATH: 3.1e-5 } },
    traffic: { naive: { bytes: '3.25 GB', ms: 5.928 }, sdpa: { bytes: '33.8 MB', ms: 1.051 } },
    rounds: { naive: 5.922, torch: 1.029, flash: 1.034, efficient: 1.054, math: 30.57, row: 30.59, tile16: 1.182 },
    direct: { torch: 2.013, naive: 11.11, row: 60.88, tile16: 2.326 },
    board: { torch: 2.032, naive: 11.11, mine: 3.806 },
    ways: { torch: 2.018, naive: 11.11, 'tile16 · 查越界': 3.958, 'mine（参考解）': 3.794 },
  },
  triton: {
    entry: 'trial-attention/triton-rx-9070-xt-2026-12-23',
    sdpa: { default: 'FLASH_ATTENTION', errors: { FLASH_ATTENTION: 4.6e-5, EFFICIENT_ATTENTION: 4.6e-5, MATH: 3.0e-5 } },
    traffic: { naive: { bytes: '3.25 GB', ms: 5.904 }, sdpa: { bytes: '33.8 MB', ms: 1.052 } },
    rounds: {
      naive: 5.918, torch: 1.031, flash: 1.037, efficient: 1.056, math: 17.84, row: 9.892, '16×16 · 1 个 wave': 1.321,
      '64×64 · 4 个 wave': 0.866,
    },
    direct: { torch: 2.031, naive: 11.12, row: 19.9, tile: 1.737 },
    board: { torch: 2.062, naive: 11.11, mine: 1.739 },
    ways: {
      torch: 2.068, naive: 11.12, '16×16 · 1 个 wave': 2.672, '64×64 · 4 个 wave': 1.737, '64×64 · 4 个 wave · 2 级': 3.05,
      '128×64 · 8 个 wave': 1.723,
    },
  },
} as const

// ── 实测并排：Notebook 里 hg.rounds 的那张表 ─────────────────────────────────

/** 一种写法的账。 */
export interface BenchLine {
  /** Notebook 里 hg.rounds 的名字。 */
  name: string
  /** S、P 写不写进显存：true 写、false 不写、null 看 PyTorch 挑的后端。 */
  writes: boolean | null
  /** 乘法用什么：矩阵库、WMMA、一个一个的乘加；null 是库里自己定的。 */
  multiply: string | null
  /** 一句话的账。 */
  note: string
}

/** 一组（一个 program）管 bm 个 query 时，每个 head 的 K、V 各从显存读几遍（每组读一遍整个 K、V）。 */
export function kvPasses(bm: number, s: Shape = HANDS_ON): number {
  return Math.ceil(s.N / bm)
}

/** Notebook 动手的 hg.rounds 表：naive、SDPA 的几个后端，再加这条路线的 row 和分块（名字同 Notebook）。 */
export function benchLines(route: Route, s: Shape = HANDS_ON): BenchLine[] {
  const S = trafficBytes(matrixBytes(s))
  const own = route === 'hip'
    ? { row: '一个线程管一个 query', tiles: [{ name: 'tile16', who: '一组管 16 个 query', bm: 16 }] }
    : {
        row: '一个 program 管一个 query',
        tiles: TRITON_TILES.map((name) => {
          const bm = TRITON_ROWS[name].BM as number
          return { name, who: `一个 program 管 ${bm} 个 query`, bm }
        }),
      }
  return [
    { name: 'naive', writes: true, multiply: '矩阵库', note: `照公式一步一步算：中间矩阵读写 6 次，每次 ${S}` },
    { name: 'torch', writes: null, multiply: null, note: '不指定后端：PyTorch 挑的那个（hg.sdpa 打印的「默认挑」）' },
    { name: 'flash', writes: false, multiply: null, note: 'FLASH_ATTENTION：三步融合进一个 kernel，ROCm 上默认用 AOTriton' },
    { name: 'efficient', writes: false, multiply: null, note: 'EFFICIENT_ATTENTION：也融合进一个 kernel' },
    { name: 'math', writes: true, multiply: '矩阵库', note: 'MATH：照公式一步一步算；FP16 的输入默认先换成 FP32 再算' },
    { name: 'row', writes: false, multiply: '一个一个的乘加', note: `${own.row}：$K$、$V$ 每个 head 读 ${kvPasses(1, s)} 遍` },
    ...own.tiles.map(({ name, who, bm }) => ({
      name, writes: false, multiply: 'WMMA', note: `${who}：$K$、$V$ 每个 head 读 ${kvPasses(bm, s)} 遍`,
    })),
  ]
}

/** 挑战「直接算」那张 hg.compare 表里多出来的名字（Triton 版的 tile 用默认配置），和挑战的 mine。 */
export const OTHER_NOTES: Readonly<Record<string, string>> = {
  tile: '挑战「直接算」那张表：tile 的默认配置，64 × 64、4 个 wave',
  mine: '你的 mine',
}

/**
 * 读者贴进来的表：动手的 hg.rounds 表（表头有「中位数 ms」「比上一轮快」），或者挑战「直接算」的 hg.compare 表（表头有
 * 「中位数 ms」「相对 torch」）。返回每一行的名字和中位数（没计时是 null）；读不了时抛 TableError。
 */
export function parsePastedTable(text: string): PastedRound[] {
  if (/相对\s*\S+/.test(text) && !text.includes('比上一轮快')) {
    return parseCompareTable(text).map((row) => ({ name: row.name, ms: row.ms }))
  }
  return parseRoundsTable(text)
}

/**
 * 3-6 wave 内协作：关卡页几个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-wave-cooperation.test.mjs）。
 *
 * - 谁拿到谁的数（LaneExchange）：每种换法里第 lane 个 lane 拿到的是哪个 lane 的数，同 Notebook 动手第一段 exchange 的几种。
 *   __shfl、__shfl_xor、__shfl_up 照 ROCm 的 hip/amd_detail/amd_warp_functions.h（width 是 32）；DPP16 的 row_shr、row_xmask
 *   照 ISA 7.9.1 节（一行 16 个 lane；bound_ctrl = 0 时取不到的 lane 不写，留着 old）；v_permlanex16_b32、v_readlane_b32 照
 *   ISA 16.12 节的伪代码；Triton 的 tl.gather 按下标取。
 * - 归约（ReduceSteps）：一个 wave 合 32 个数的四种做法，一步一步：经过 LDS 的半距树（Notebook 的 lds_tree）、__shfl_xor
 *   蝶形（wave_shfl）、DPP row_xmask 加 permlanex16（wave_dpp）、DPP row_shr 加 permlanex16 和 readlane（Triton 一个 wave 时
 *   tl.reduce 的做法，Triton v3.8.0 的 TargetInfo::warpReduce）。每一步列出要的指令，按 hg.exchanges 的类别数。
 * - 前缀和（ScanSteps）：Hillis–Steele，两种换法（__shfl_up，即 ds_bpermute；DPP row_shr 加 readlane），每个 lane 1 个或
 *   4 个数（4 个是 Triton 一个 wave 扫 128 个数的排法，也是挑战的第一个方向）。
 * - 贴进来的 hg.rounds 表（RoundsBench）：parseRoundsTable。
 * - 编译样例：samples.json。scripts/course/wave-samples.py 在参考机器上把 Notebook 里的 kernel 编成 gfx1201 的汇编（编译器
 *   同这一关参考运行里的 hg.exchanges），用 hg.exchanges（Notebook 的同一份代码）数出每类指令几条、按源码一行一行列出。
 * - 实测：2-8 关的参考记录（实验档案馆），练习 3 里组内用 wave 内交换（fixed）和用 LDS 半距树（fixed_lds）的两行；这一关的
 *   参考记录里动手二、三段 hg.rounds 和挑战 hg.compare 的耗时（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 *
 * 步进器里的数是示意：-8 到 8 的整数，按下标算出来，每次一样（同 Notebook 的数据范围）。
 */
import data from './samples.json' with { type: 'json' }
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '../../course/hardware.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-wave-cooperation'

export type Route = 'hip' | 'triton'

/** 本书那张卡（RX 9070 XT）。 */
export const BOOK = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]

function param(key: string): number {
  const value = BOOK.params[key]?.value
  if (typeof value !== 'number') throw new Error(`hardware.json 里 ${BOOK.name} 缺少 ${key}`)
  return value
}

/** 一个 wave 32 个 lane（这一关的 kernel 都按 wave32 编）。 */
export const LANES = param('lanesPerSimd')
/** 一行 16 个 lane：DPP16 只在一行里取数（ISA 7.9.1 节），v_permlanex16_b32 到另一行去取。 */
export const ROW = 16

/** lane 所在的行：0 是 lane 0–15，1 是 lane 16–31。 */
export const rowOf = (lane: number) => Math.floor(lane / ROW)

/** 挑战的两个矩阵（同 Notebook 挑战的 big_x、small_x）：行数 × 列数，FP32。 */
export const BIG = [4096, 8192] as const
export const SMALL = [1024, 4096] as const
/** 读一遍、写一遍：一共几 MiB（同 Notebook 的 bytes_moved = 8 * numel）。 */
export const mibOf = (shape: readonly [number, number]) => (8 * shape[0] * shape[1]) / 2 ** 20
/** 小矩阵能不能留在缓存里，看这一样（hardware.json）。 */
export const INFINITY_CACHE_MB = param('infinityCache')

// ── 谁拿到谁的数 ────────────────────────────────────────────────────────────

/** hg.exchanges 数的几类指令（waves.py 的 CLASSES）。 */
export type ExchangeClass = 'dpp' | 'permlane' | 'readlane' | 'crossbar' | 'lds' | 'wait' | 'barrier'

export const CLASS_NAMES: Record<ExchangeClass, string> = {
  dpp: 'DPP', permlane: 'permlane', readlane: 'readlane', crossbar: 'ds_bpermute 等', lds: '读写 LDS', wait: '等 LDS',
  barrier: 'barrier',
}

export interface Exchange {
  id: string
  /** 旋钮上的名字。 */
  label: string
  /** 可调的那个数：名字、范围、Notebook 里用的值；没有就是 null。 */
  k: { name: string; min: number; max: number; notebook: number } | null
  /** 这种换法写成代码（k 换成当前的值）。 */
  code: (k: number) => string
  /** 第 lane 个 lane 拿到的是哪个 lane 的数；-1 是没拿到（DPP 取不到、这个 lane 不写）。 */
  source: (lane: number, k: number) => number
  /** Notebook 里这一行源码独有的一段：从编译样例里找它编成了哪条指令。 */
  marker: string
}

/** HIP 版 exchange 的七种（Notebook 动手第一段），k 默认是 Notebook 里写的数。 */
const HIP_EXCHANGES: readonly Exchange[] = [
  {
    id: 'shfl_xor', label: '__shfl_xor', k: { name: '和 `lane ^ k` 换', min: 1, max: 31, notebook: 1 },
    code: (k) => `__shfl_xor(v, ${k})`, source: (lane, k) => lane ^ k, marker: '__shfl_xor(v, 1)',
  },
  {
    id: 'shfl_up', label: '__shfl_up', k: { name: '取往前第 $k$ 个', min: 1, max: 31, notebook: 1 },
    // amd_warp_functions.h：index = self - delta，越过这一段（width = 32）的开头就拿自己的
    code: (k) => `__shfl_up(v, ${k})`, source: (lane, k) => (lane >= k ? lane - k : lane), marker: '__shfl_up(v, 1)',
  },
  {
    id: 'shfl', label: '__shfl', k: { name: '都取 lane $k$', min: 0, max: 31, notebook: 0 },
    code: (k) => `__shfl(v, ${k})`, source: (_lane, k) => k, marker: '__shfl(v, 0)',
  },
  {
    id: 'row_shr', label: 'DPP row_shr', k: { name: '同一行往前第 $k$ 个', min: 1, max: 15, notebook: 1 },
    code: (k) => `__builtin_amdgcn_update_dpp(-1, v, 0x${(0x110 + k).toString(16)}, 0xf, 0xf, false)`,
    source: (lane, k) => (lane % ROW >= k ? lane - k : -1), marker: '0x111',
  },
  {
    id: 'row_xmask', label: 'DPP row_xmask', k: { name: '同一行的 `lane ^ k`', min: 1, max: 15, notebook: 1 },
    code: (k) => `__builtin_amdgcn_update_dpp(-1, v, 0x${(0x160 + k).toString(16)}, 0xf, 0xf, false)`,
    source: (lane, k) => lane - (lane % ROW) + ((lane % ROW) ^ k), marker: '0x161',
  },
  {
    id: 'permlanex16', label: 'permlanex16', k: null,
    code: () => '__builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false)',
    // ISA 16.12 节：第 row 行第 i 个 lane 取另一行的第 lanesel[i] 个；这两个选择数让 lanesel[i] = i
    source: (lane) => lane ^ ROW, marker: 'permlanex16',
  },
  {
    id: 'readlane', label: 'readlane', k: { name: '都读 lane $k$', min: 0, max: 31, notebook: 15 },
    code: (k) => `__builtin_amdgcn_readlane(v, ${k})`, source: (_lane, k) => k, marker: 'readlane',
  },
]

/** Triton 版 exchange_kernel 的四种 tl.gather（Notebook 动手第一段）。 */
const TRITON_EXCHANGES: readonly Exchange[] = [
  {
    id: 'gather_xor', label: '`lane ^ k`', k: { name: '取 `lane ^ k`', min: 1, max: 31, notebook: 1 },
    code: (k) => `tl.gather(v, lane ^ ${k}, 0)`, source: (lane, k) => lane ^ k, marker: 'lane ^ 1,',
  },
  {
    id: 'gather_prev', label: '`lane - k`', k: { name: '取往前第 $k$ 个', min: 1, max: 31, notebook: 1 },
    code: (k) => `tl.gather(v, tl.maximum(lane - ${k}, 0), 0)`, source: (lane, k) => Math.max(lane - k, 0),
    marker: 'tl.maximum(lane - 1, 0)',
  },
  {
    id: 'gather_one', label: '`lane k`', k: { name: '都取 lane $k$', min: 0, max: 31, notebook: 0 },
    code: (k) => (k === 0 ? 'tl.gather(v, lane * 0, 0)' : `tl.gather(v, lane * 0 + ${k}, 0)`), source: (_lane, k) => k,
    marker: 'lane * 0',
  },
  {
    id: 'gather_row', label: 'lane ^ 16', k: null,
    code: () => 'tl.gather(v, lane ^ 16, 0)', source: (lane) => lane ^ ROW, marker: 'lane ^ 16',
  },
]

export const EXCHANGES: Record<Route, readonly Exchange[]> = { hip: HIP_EXCHANGES, triton: TRITON_EXCHANGES }

/** 一种换法下每个 lane 拿到的是哪个 lane 的数（-1 是没拿到）。 */
export function exchangeSources(exchange: Exchange, k: number): number[] {
  return Array.from({ length: LANES }, (_, lane) => exchange.source(lane, k))
}

export type SourceKind = 'none' | 'self' | 'row' | 'other'

/** 同 hg.lanes 的图：没拿到、自己的、同一行别的 lane 的、另一行的。 */
export function sourceKind(lane: number, source: number): SourceKind {
  if (source < 0) return 'none'
  if (source === lane) return 'self'
  return rowOf(source) === rowOf(lane) ? 'row' : 'other'
}

/** 每种来源有几个 lane。 */
export function sourceCounts(sources: readonly number[]): Record<SourceKind, number> {
  const counts: Record<SourceKind, number> = { none: 0, self: 0, row: 0, other: 0 }
  sources.forEach((source, lane) => { counts[sourceKind(lane, source)] += 1 })
  return counts
}

// ── 编译样例（samples.json，参考机器上编的） ──────────────────────────────────

export interface SampleOp {
  class: ExchangeClass
  op: string
  /** DPP 的取数方式，例如 row_shr:1；别的指令是空字符串。 */
  control: string
  count: number
}

export interface SampleLine {
  /** 源码第几行；0 是编译器没把它们记在哪一行上。 */
  line: number
  source: string
  ops: SampleOp[]
}

export interface Sample {
  /** Notebook 里交给 hg.exchanges 的名字。 */
  name: string
  counts: Record<ExchangeClass, number>
  lines: SampleLine[]
  /** 汇编里一共几条指令。 */
  instructions: number
  /** Triton 版：一个 program 派几个 wave。 */
  warps?: number
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as { hip: Record<string, string[]>; triton: string[][] }
export const HIP_SAMPLES = data.hip as Record<'exchange' | 'lds_tree' | 'wave_shfl' | 'wave_dpp' | 'scan_shfl' | 'scan_dpp' | 'naive', Sample>
export const TRITON_SAMPLES = data.triton as Record<'exchange' | 'sums_1' | 'sums_2' | 'sums_4' | 'sums_8' | 'scan_1' | 'scan_4' | 'naive', Sample>

/** 源码含有 marker 的那一行编出的指令，不算等 LDS（等待按编译器排的位置记，不一定在这一行）。 */
export function lineOps(sample: Sample, marker: string): SampleOp[] {
  const line = sample.lines.find((l) => l.source.includes(marker))
  return line ? line.ops.filter((op) => op.class !== 'wait') : []
}

/** 一条指令的写法：「v_mov_b32_dpp row_shr:1」，几条时加「×4」。 */
export function opText(op: SampleOp): string {
  return `${op.op}${op.control ? ` ${op.control}` : ''}${op.count > 1 ? ` ×${op.count}` : ''}`
}

/** 一个 kernel 里这几类指令各几条：「ds_bpermute 等 20 · 等 LDS 15」，没有的不写。 */
export function countsText(sample: Sample, classes: readonly ExchangeClass[] = Object.keys(CLASS_NAMES) as ExchangeClass[]): string {
  const parts = classes.filter((c) => sample.counts[c] > 0).map((c) => `${CLASS_NAMES[c]} ${sample.counts[c]}`)
  return parts.length ? parts.join(' · ') : '一条也没有'
}

// ── 步进器的数据（示意） ──────────────────────────────────────────────────────

/** 第 i 个数：-8 到 8 的整数，按下标算（同 Notebook 的数据范围）。 */
export const valueAt = (i: number) => ((i * 7 + 5) % 17) - 8
export const VALUES: readonly number[] = Array.from({ length: LANES }, (_, i) => valueAt(i))

// ── 一步要的指令 ─────────────────────────────────────────────────────────────

export interface StepOp {
  op: string
  /** 按 hg.exchanges 的类别；普通的向量运算（v_add_f32 这些）是 null。 */
  class: ExchangeClass | null
}

const op = (name: string, cls: ExchangeClass | null = null): StepOp => ({ op: name, class: cls })
const BARRIER = [op('s_barrier_signal'), op('s_barrier_wait', 'barrier')]
const ADD = op('v_add_f32')

/** 一串步骤里这几类指令各几条（等 LDS 不数：编译器排等待的方式不一定和模型一样）。 */
export function stepCounts(steps: readonly { ops: readonly StepOp[] }[]): Record<ExchangeClass, number> {
  const counts = { dpp: 0, permlane: 0, readlane: 0, crossbar: 0, lds: 0, wait: 0, barrier: 0 }
  for (const step of steps) for (const o of step.ops) if (o.class && o.class !== 'wait') counts[o.class] += 1
  return counts
}

// ── 归约：一个 wave 合 32 个数 ────────────────────────────────────────────────

export type ReduceId = 'lds' | 'shfl' | 'dpp_xmask' | 'dpp_shr'

export interface ReduceStep {
  /** 这一步在做什么（一句话）。 */
  title: string
  ops: StepOp[]
  /** 做完这一步每个 lane 手里的数（VGPR）；null 是这一步以后不再用。 */
  lanes: (number | null)[]
  /** 做完这一步 LDS 里的 32 个格子（只有经过 LDS 的那种有）；null 是没写过。 */
  lds: (number | null)[] | null
  /** 这一步每个 lane 从哪个 lane（或 LDS 的哪一格）取数；-1 是这一步不取。 */
  from: number[]
  /** 取的是 lane 还是 LDS 的格子。 */
  via: 'lane' | 'lds' | null
  /** 读进 SGPR 的数（readlane 那一步），整个 wave 共用。 */
  scalar: number | null
}

export interface ReduceMethod {
  id: ReduceId
  label: string
  /** Notebook 里的哪一个。 */
  origin: string
  steps: ReduceStep[]
}

const none = () => Array.from({ length: LANES }, () => -1)

function ldsTree(values: readonly number[]): ReduceStep[] {
  const lanes: (number | null)[] = [...values]
  const lds: (number | null)[] = Array.from({ length: LANES }, () => null)
  const steps: ReduceStep[] = []
  values.forEach((v, t) => { lds[t] = v })
  steps.push({ title: '每个 lane 把自己的数写进 LDS 里自己编号的那一格', ops: [op('ds_store_b32', 'lds')], lanes: [...lanes],
    lds: [...lds], from: none(), via: null, scalar: null })
  for (let s = LANES / 2; s >= 1; s /= 2) {
    const from = none()
    const next = [...lds]
    for (let t = 0; t < s; t++) {
      next[t] = (lds[t] as number) + (lds[t + s] as number)
      from[t] = t + s
      lanes[t] = next[t]
    }
    for (let t = s; t < LANES; t++) lanes[t] = null
    lds.splice(0, LANES, ...next)
    steps.push({
      title: `__syncthreads() 等整组写好，前 ${s} 个 lane（记编号为 $t$）各读两格（第 $t$ 格和第 $t + ${s}$ 格），加起来写回第 $t$ 格`,
      ops: [...BARRIER, op('ds_load_2addr_b32', 'lds'), op('s_wait_dscnt', 'wait'), ADD, op('ds_store_b32', 'lds')],
      lanes: [...lanes], lds: [...lds], from, via: 'lds', scalar: null,
    })
  }
  const from = none()
  from[0] = 0
  lanes[0] = lds[0]
  steps.push({ title: '再 __syncthreads() 一次，lane 0 读出第 0 格：32 个数的和', ops: [...BARRIER, op('ds_load_b32', 'lds'), op('s_wait_dscnt', 'wait')],
    lanes: [...lanes], lds: [...lds], from, via: 'lds', scalar: null })
  return steps
}

function laneSteps(values: readonly number[], plan: readonly { title: string; ops: StepOp[]; from: (lane: number) => number }[]): ReduceStep[] {
  let lanes = [...values]
  return plan.map(({ title, ops, from: pick }) => {
    const from = lanes.map((_, lane) => pick(lane))
    lanes = lanes.map((v, lane) => (from[lane] >= 0 ? v + lanes[from[lane]] : v))
    return { title, ops, lanes: [...lanes], lds: null, from, via: 'lane' as const, scalar: null }
  })
}

function butterfly(values: readonly number[]): ReduceStep[] {
  return laneSteps(values, [16, 8, 4, 2, 1].map((d) => ({
    title: `每个 lane 加上 lane ^ ${d} 的数（__shfl_xor(s, ${d})）`,
    ops: [op('ds_bpermute_b32', 'crossbar'), op('s_wait_dscnt', 'wait'), ADD],
    from: (lane: number) => lane ^ d,
  })))
}

function dppXmask(values: readonly number[]): ReduceStep[] {
  return laneSteps(values, [
    ...[8, 4, 2, 1].map((k) => ({
      title: `每个 lane 加上同一行 lane ^ ${k} 的数：取数和加法是一条指令`,
      ops: [op(`v_add_f32_dpp row_xmask:${k}`, 'dpp')],
      from: (lane: number) => lane - (lane % ROW) + ((lane % ROW) ^ k),
    })),
    {
      title: '一行的 16 个 lane 都是这一行的和；再加上另一行同一位置的（v_permlanex16_b32）',
      ops: [op('v_permlanex16_b32', 'permlane'), ADD],
      from: (lane: number) => lane ^ ROW,
    },
  ])
}

function dppShr(values: readonly number[]): ReduceStep[] {
  const steps = laneSteps(values, [
    ...[8, 4, 2, 1].map((k) => ({
      title: `每个 lane 加上同一行往前第 ${k} 个的数；一行开头取不到的加 0`,
      ops: [op(`v_add_f32_dpp row_shr:${k}`, 'dpp')],
      from: (lane: number) => (lane % ROW >= k ? lane - k : -1),
    })),
    {
      // Triton v3.8.0 TargetInfo::warpReduce：选择数都是 -1，lane 0–15 读 lane 31，lane 16–31 读 lane 15
      title: 'lane 15、31 手里是一行的和；每个 lane 加上另一行 lane 15 或 31 的（v_permlanex16_b32）',
      ops: [op('v_permlanex16_b32', 'permlane'), ADD],
      from: (lane: number) => (rowOf(lane) === 0 ? LANES - 1 : ROW - 1),
    },
  ])
  const last = steps[steps.length - 1].lanes
  const scalar = last[LANES - 1] as number
  steps.push({ title: `v_readlane_b32 读出 lane ${LANES - 1} 的数，放进 SGPR：整个 wave 共用这一份`,
    ops: [op('v_readlane_b32', 'readlane')], lanes: [...last], lds: null,
    from: Array.from({ length: LANES }, () => LANES - 1), via: 'lane', scalar })
  return steps
}

export const REDUCE_METHODS: readonly ReduceMethod[] = [
  { id: 'lds', label: 'LDS 树', origin: 'HIP 版 lds_tree', steps: ldsTree(VALUES) },
  { id: 'shfl', label: '__shfl_xor', origin: 'HIP 版 wave_shfl', steps: butterfly(VALUES) },
  { id: 'dpp_xmask', label: 'DPP · row_xmask', origin: 'HIP 版 wave_dpp', steps: dppXmask(VALUES) },
  { id: 'dpp_shr', label: 'DPP · row_shr', origin: 'Triton 1 个 wave 的 tl.reduce', steps: dppShr(VALUES) },
]

export function reduceMethod(id: ReduceId): ReduceMethod {
  const found = REDUCE_METHODS.find((m) => m.id === id)
  if (!found) throw new Error(`没有这种归约：${id}`)
  return found
}

/** 32 个数的和（每种做法最后都要得到它）。 */
export const TOTAL = VALUES.reduce((a, b) => a + b, 0)

// ── 前缀和：Hillis–Steele ────────────────────────────────────────────────────

export type ScanId = 'shfl' | 'dpp'

export interface ScanStep {
  title: string
  ops: StepOp[]
  /** 做完这一步每个 lane 手里的数（每个 lane 4 个数时，是这个 lane 正在扫的那一个：自己的和、扫到的和）。 */
  lanes: number[]
  /** 这一步每个 lane 从哪个 lane 取数并加上；-1 是这一步不加。 */
  from: number[]
  /** 每个 lane 4 个数时，做完这一步每个 lane 的 4 个数；1 个数时是 null。 */
  quads: number[][] | null
}

export interface ScanPlan {
  method: ScanId
  /** 每个 lane 几个挨着的数：1 或 4。 */
  perLane: number
  /** 一个 wave 扫几个数。 */
  count: number
  values: number[]
  steps: ScanStep[]
  /** 扫完以后第 i 个位置的数（和 torch.cumsum 逐个比）。 */
  result: number[]
}

export const SCAN_METHODS: readonly { id: ScanId; label: string }[] = [
  { id: 'shfl', label: '__shfl_up（ds_bpermute）' },
  { id: 'dpp', label: 'DPP row_shr + readlane' },
]
export const PER_LANE_OPTIONS = [1, 4] as const
/** Notebook 动手第三段一行几个数（一组或一个 program 扫一行）：HIP 版 32 个，Triton 版 128 个。 */
export const SCAN_ROW: Record<Route, number> = { hip: 32, triton: 128 }

/** 按 Hillis–Steele 扫 lanes（每个 lane 一个数）：返回每一步。 */
function laneScan(start: readonly number[], method: ScanId): { title: string; ops: StepOp[]; lanes: number[]; from: number[] }[] {
  let lanes = [...start]
  const steps: { title: string; ops: StepOp[]; lanes: number[]; from: number[] }[] = []
  const apply = (title: string, ops: StepOp[], pick: (lane: number) => number) => {
    const from = lanes.map((_, lane) => pick(lane))
    lanes = lanes.map((v, lane) => (from[lane] >= 0 ? v + lanes[from[lane]] : v))
    steps.push({ title, ops, lanes: [...lanes], from })
  }
  if (method === 'shfl') {
    for (let d = 1; d < LANES; d *= 2) {
      apply(`每个 lane 加上往前第 ${d} 个 lane 的；lane 0–${d - 1} 往前没有，不加`,
        [op('ds_bpermute_b32', 'crossbar'), op('s_wait_dscnt', 'wait'), ADD], (lane) => (lane >= d ? lane - d : -1))
    }
  } else {
    for (let k = 1; k < ROW; k *= 2) {
      apply(`每个 lane 加上同一行往前第 ${k} 个的；一行开头取不到的加 0`,
        [op(`v_add_f32_dpp row_shr:${k}`, 'dpp')], (lane) => (lane % ROW >= k ? lane - k : -1))
    }
    apply(`两行各扫完了；第二行的 16 个 lane 再加上第一行的和（lane ${ROW - 1} 的，v_readlane_b32 读进 SGPR）`,
      [op('v_readlane_b32', 'readlane'), ADD], (lane) => (lane >= ROW ? ROW - 1 : -1))
  }
  return steps
}

/** 一个 wave 扫 perLane × 32 个数的每一步。 */
export function scanPlan(method: ScanId, perLane: number): ScanPlan {
  const count = perLane * LANES
  const values = Array.from({ length: count }, (_, i) => valueAt(i))
  if (perLane === 1) {
    const steps = laneScan(values, method).map((s) => ({ ...s, quads: null }))
    return { method, perLane, count, values, steps, result: steps[steps.length - 1].lanes }
  }
  // 先在寄存器里扫自己的 perLane 个数
  const quads = Array.from({ length: LANES }, (_, lane) => {
    const own = values.slice(lane * perLane, (lane + 1) * perLane)
    let sum = 0
    return own.map((v) => (sum += v))
  })
  const totals = quads.map((q) => q[perLane - 1])
  const steps: ScanStep[] = [{
    title: `每个 lane 先在寄存器里扫自己的 ${perLane} 个数：最后一个就是这 ${perLane} 个的和`,
    ops: Array.from({ length: perLane - 1 }, () => ADD), lanes: [...totals], from: Array.from({ length: LANES }, () => -1),
    quads: quads.map((q) => [...q]),
  }]
  // lane 之间只扫每个 lane 的和
  for (const s of laneScan(totals, method)) steps.push({ ...s, quads: quads.map((q) => [...q]) })
  const scanned = steps[steps.length - 1].lanes
  // 再把前面几个 lane 的和加回自己的 perLane 个数上
  const before = scanned.map((s, lane) => s - totals[lane])
  const final = quads.map((q, lane) => q.map((v) => v + before[lane]))
  steps.push(method === 'shfl'
    ? {
        title: `再取前一个 lane 扫到的（前面几个 lane 的和，lane 0 是 0），加到自己的 ${perLane} 个数上`,
        ops: [op('ds_bpermute_b32', 'crossbar'), op('s_wait_dscnt', 'wait'), ...Array.from({ length: perLane }, () => ADD)],
        lanes: final.map((q) => q[perLane - 1]), from: scanned.map((_, lane) => lane - 1), quads: final,
      }
    : {
        title: `前面几个 lane 的和 = 扫到的 − 自己的和，不用再换；加到自己的 ${perLane} 个数上`,
        ops: [op('v_sub_f32'), ...Array.from({ length: perLane }, () => ADD)],
        lanes: final.map((q) => q[perLane - 1]), from: Array.from({ length: LANES }, () => -1), quads: final,
      })
  return { method, perLane, count, values, steps, result: final.flat() }
}

/** 参考答案：torch.cumsum 算的就是它。 */
export function cumsum(values: readonly number[]): number[] {
  let sum = 0
  return values.map((v) => (sum += v))
}

/** 一个 wave 用 Hillis–Steele 扫 32 个数，一共做几次加法：第 d 步有 32 − d 个 lane 加（一个接一个往后加只要 31 次）。 */
export const SCAN_ADDS = scanPlan('shfl', 1).steps.reduce((n, s) => n + s.from.filter((f) => f >= 0).length, 0)

// ── 实测：2-8 的参考记录 ─────────────────────────────────────────────────────

export interface RoundRow {
  name: string
  ms: number
  gbps: number
}

/**
 * 2-8 参考运行（HIP 版，AMD Radeon RX 9070 XT；n = 2²⁶ 个 FP32，每轮读一遍 x）里组数定死（CU 数的 4 倍）的两行：
 * fixed 组内先在 wave 内用 __shfl_down 合，8 个 wave 的和再经过 LDS；fixed_lds 是练习 3，组内全用 LDS 半距树、每轮
 * __syncthreads()。两行都是 hg.rounds 打印的中位数和有效带宽。
 */
export const LDS_VS_WAVE: { entry: string; wave: RoundRow; lds: RoundRow } = {
  entry: 'forge-reduction-practice/hip-rx-9070-xt-2026-12-23',
  wave: { name: 'fixed', ms: 0.4437, gbps: 605.0 },
  lds: { name: 'fixed_lds', ms: 0.4441, gbps: 604.5 },
}

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆）。数从条目的单元输出（hg.rounds、hg.compare 打印的表）里照抄，单测逐个核对
 * 档案原文；耗时都是中位数（ms）。
 * - rounds：动手第二段的归约（每组 32 个或一个 program 256 个数，合 64 次）和第三段的前缀和（一行 32 个或 128 个数），
 *   名字同 Notebook 里交给 hg.rounds 的名字（RoundsBench 默认画它们）。
 * - big、small：挑战「拿证据」的两张表（4096 × 8192、1024 × 4096）；mine 是参考解（HIP：每个 lane 一次拿 4 个数、lane
 *   之间用 DPP、一组 8 个 wave；Triton：BLOCK = 1024、num_warps = 8）。
 * - ways：参考运行末尾附加的一个单元，几种写法和 copy 在同一张表里计时。
 */
export const HERE = {
  hip: {
    entry: 'trial-wave-cooperation/hip-rx-9070-xt-2026-12-23',
    rounds: {
      reduce: { 'LDS 树': 1.7, __shfl_xor: 0.6182, DPP: 0.2594 },
      scan: { 'torch.cumsum': 0.3617, __shfl_up: 0.01596, DPP: 0.01444 },
    },
    big: { copy: 0.451, cumsum: 0.5672, naive: 0.5876, mine: 0.4782 },
    small: { copy: 0.02828, cumsum: 0.07764, naive: 0.05288, mine: 0.03218 },
    ways: {
      big: {
        copy: 0.4511, naive: 0.5912, DPP: 0.604, 'DPP · 4 个数': 0.6138, 'DPP · 8 个 wave': 0.4997,
        'DPP · 4 个数 · 8 个 wave': 0.4778,
      },
      small: {
        copy: 0.02824, naive: 0.053, DPP: 0.06606, 'DPP · 4 个数': 0.0481, 'DPP · 8 个 wave': 0.04672,
        'DPP · 4 个数 · 8 个 wave': 0.03228,
      },
    },
  },
  triton: {
    entry: 'trial-wave-cooperation/triton-rx-9070-xt-2026-12-23',
    rounds: {
      reduce: { '1 个 wave': 0.06496, '2 个 wave': 0.1253, '4 个 wave': 0.2292, '8 个 wave': 0.4709 },
      scan: { 'torch.cumsum': 0.02658, '1 个 wave': 0.01196, '4 个 wave': 0.0162 },
    },
    big: { copy: 0.4514, cumsum: 0.5697, naive: 0.7422, mine: 0.48 },
    small: { copy: 0.02824, cumsum: 0.07784, naive: 0.05322, mine: 0.02864 },
    ways: {
      big: {
        copy: 0.4513, 'BLOCK=32，1 个 wave': 0.757, 'BLOCK=128，1 个 wave': 0.5959, 'BLOCK=256，8 个 wave': 0.4836,
        'BLOCK=1024，4 个 wave': 0.4891, 'BLOCK=1024，8 个 wave': 0.4804, 'BLOCK=4096，8 个 wave': 0.4665,
      },
      small: {
        copy: 0.02832, 'BLOCK=32，1 个 wave': 0.0538, 'BLOCK=128，1 个 wave': 0.0434, 'BLOCK=256，8 个 wave': 0.04748,
        'BLOCK=1024，4 个 wave': 0.03378, 'BLOCK=1024，8 个 wave': 0.02864, 'BLOCK=4096，8 个 wave': 0.02668,
      },
    },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

// ── 读者贴进来的 hg.rounds 表 ────────────────────────────────────────────────

/** 读不了时的「现象 + 原因 + 怎么改」（03 第 4 节）。 */
export class TableError extends Error {
  reason: string
  fix: string
  constructor(message: string, reason: string, fix: string) {
    super(message)
    this.name = 'TableError'
    this.reason = reason
    this.fix = fix
  }
}

/** hg.rounds 表头里可能有的几列（hello_gpu 的 _ROUND_HEADERS），按打印的顺序。 */
const ROUND_HEADERS = ['中位数 ms', '带宽 GB/s', '占峰值带宽', '比上一轮快', '比第一轮快'] as const

export interface PastedRound {
  name: string
  /** 中位数；没计时（算错了、出错了）是 null。 */
  ms: number | null
}

/**
 * 读 hg.rounds 打印的表：表头一行写着「中位数 ms」等几列，下面每轮一行（名字在前，几列数在后，没有的数是 —）；
 * 表下面「✗ 名字：原因；没计时」的几行记下没计时的轮。返回每一轮的名字和中位数；读不了时抛 TableError。
 */
export function parseRoundsTable(text: string): PastedRound[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const head = lines.findIndex((line) => line.includes(ROUND_HEADERS[0]))
  if (head < 0) {
    throw new TableError('没找到表头。', '要的是 hg.rounds 打印的那张表，表头一行写着「中位数 ms」。',
      '从 Notebook 里 rounds.add(…) 那个单元的输出里，连表头一起复制整张表。')
  }
  const columns = ROUND_HEADERS.filter((h) => lines[head].includes(h)).length
  const rows: PastedRound[] = []
  for (const raw of lines.slice(head + 1)) {
    const line = raw.trim()
    if (!line) continue
    // 表下面「✗ 名字：原因；没计时」、「（还没有这张卡的实测峰值……）」这几行是说明，不是表里的轮
    if (line.startsWith('✗') || line.startsWith('（')) continue
    const tokens = line.split(/\s+/)
    if (tokens.length <= columns) {
      throw new TableError(`这一行读不懂：「${line}」。`, `表头有 ${columns} 列，这一行连名字在内只有 ${tokens.length} 段。`,
        '照原样复制，不要删掉中间的列。')
    }
    const name = tokens.slice(0, tokens.length - columns).join(' ')
    const cell = tokens[tokens.length - columns]
    let ms: number | null = null
    if (cell !== '—') {
      ms = Number(cell)
      if (!Number.isFinite(ms) || ms <= 0) {
        throw new TableError(`${name} 的中位数读不懂：「${cell}」。`, '中位数要是正数（毫秒），没计时的轮写 —。',
          '照原样复制 hg.rounds 打印的表，不要改里面的数。')
      }
    }
    if (rows.some((r) => r.name === name)) {
      throw new TableError(`${name} 出现了两次。`, 'hg.rounds 的一张表里每轮只有一行。', '只贴最后打印的那一张表。')
    }
    rows.push({ name, ms })
  }
  if (!rows.length) {
    throw new TableError('表头下面没有数。', '至少要有一轮。', '从表头一直复制到最后一轮。')
  }
  if (rows.every((r) => r.ms === null)) {
    throw new TableError('这张表里一轮也没计时。', '每一轮都没算对或者出错了，没有耗时可比。', '先在 Notebook 里看 ✗ 后面写的原因，改好再运行。')
  }
  return rows
}

// ── 写法 ───────────────────────────────────────────────────────────────────

/** 倍数：「4×」「1.13×」。 */
export function timesText(x: number): string {
  return `${Number(x.toFixed(2))}×`
}

/** 带符号的整数：负数用真正的减号，读起来不和连字符混。 */
export function signed(n: number): string {
  return n < 0 ? `−${-n}` : String(n)
}

/**
 * 3-5 访存进阶：关卡页几个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-memory-advanced.test.mjs）。
 *
 * - bank 冲突的模型，同 Notebook 的 hg.banks：一个 wave 的 32 个 lane 同一步各要一个 4 字节的字，第 w 个字在第
 *   w % bank 数 个 bank；同一个字只算一次（模型的假设，ISA 没写），一轮里每个 bank 送一个字。轮数和理想轮数用新手村模拟器的
 *   analyzeLdsBanks 算（docs/sim/memory.ts，规则相同），按 32 个 bank（一个 CU 的，ISA 12.1 节）和 64 个 bank（整个 WGP
 *   的，ISA 1.2.2.1 节）各算一遍：一个 wave 的一条指令一次能用几个，手册没写，两种都给。
 * - tile 的三种排布：不留空、每行多留一个（padding）、swizzle（第 r 行第 c 列放到第 c ^ r 列），按行写、按列读各要几轮，
 *   名字同 Notebook 动手第三段的 layouts。
 * - 编译样例：samples.json。scripts/course/memory-samples.py 在参考机器上把 Notebook 里的 kernel 编成 gfx1201 的汇编
 *   （编译器同这一关参考运行里的 hg.widths），用 hg.widths（Notebook 的同一份代码）数出读写显存、LDS 的指令几个字节、几条。
 * - 实测：2-6 关的参考记录（实验档案馆）里 Triton 版 add_loop 的两种配置，借 3-4 的 RESIDENCY（那里的单测核对档案原文）；
 *   这一关的参考记录里动手三段和挑战的耗时（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 * - 读者贴进来的 hg.banks 输出：parseBanksTable。
 */
import data from './samples.json' with { type: 'json' }
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '../../course/hardware.ts'
import type { SimEvent } from '../../sim/lockstep.ts'
import { analyzeLdsBanks } from '../../sim/memory.ts'
import { RESIDENCY, type ResidencyPoint } from '../occupancy/occupancy.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-memory-advanced'

export type Route = 'hip' | 'triton'

// ── 本书那张卡的参数（hardware.json） ─────────────────────────────────────────

/** 本书那张卡（RX 9070 XT）。 */
export const BOOK = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]

function param(key: string): number {
  const value = BOOK.params[key]?.value
  if (typeof value !== 'number') throw new Error(`hardware.json 里 ${BOOK.name} 缺少 ${key}`)
  return value
}

/** 一个 wave 32 个 lane（这一关的 kernel 都按 wave32 编）。 */
export const LANES = param('lanesPerSimd')
/** 一个 WGP 的 LDS：128 KB，64 个 bank，每个 bank 512 个 4 字节的格子（ISA 1.2.2.1 节）。 */
export const LDS_KB = param('ldsPerWgp')
export const WGP_BANKS = param('ldsBanks')
/** 64 个 bank 分成两组，每组 32 个归一对 SIMD32，也就是一个 CU（ISA 12.1 节）。 */
export const CU_BANKS = WGP_BANKS / param('cusPerWgp')
/** 按几个 bank 算：先一个 CU 的，再整个 WGP 的（同 hg.banks 的 BANK_MODELS）。 */
export const BANK_MODELS = [CU_BANKS, WGP_BANKS] as const
/** 一个 bank 一次读写一个 4 字节的字（DWORD，ISA 12.1 节）。 */
export const WORD_BYTES = 4
/** 动手第三段和挑战的 tile：32 行 32 列。 */
export const TILE = 32
/** 挑战里小矩阵能不能留在缓存里，看这两样（hardware.json）。 */
export const INFINITY_CACHE_MB = param('infinityCache')
export const L2_MIB = param('l2Cache')

// ── bank 冲突的模型 ─────────────────────────────────────────────────────────

export interface StepResult {
  banks: number
  /** 这一步要几个不同的字（同一个字只算一次） */
  words: number
  /** 几轮：要的字最多的那个 bank 要几个 */
  rounds: number
  /** 理想几轮：字数 ÷ bank 数，向上取整 */
  ideal: number
  /** 每个 bank 要几个字 */
  perBank: number[]
}

/**
 * 一步：第 lane 个 lane 要第 words[lane] 个字，按 banks 个 bank 算。轮数、理想轮数用模拟器的 analyzeLdsBanks（读：同一个字只
 * 请求一次）；每个 bank 要几个字是画图用的，按同一个规则数。
 */
export function bankStep(words: readonly number[], banks: number): StepResult {
  const event: SimEvent = {
    step: 0, block: 0, wave: 0, line: 0, op: 'load', mask: '1'.repeat(words.length), space: 'lds', array: 'tile', addrs: [...words],
  }
  const [access] = analyzeLdsBanks([event], { banks, bankBytes: WORD_BYTES, elemBytes: WORD_BYTES }).accesses
  const perBank = new Array<number>(banks).fill(0)
  for (const word of new Set(words)) perBank[word % banks]++
  return { banks, words: access.requests, rounds: access.passes, ideal: access.ideal, perBank }
}

/** 步长 p：第 lane 个 lane 要第 lane × p 个字（相邻两个 lane 隔 p 个字；hg.banks 里写一个整数就是这个）。 */
export function strideWords(p: number): number[] {
  return Array.from({ length: LANES }, (_, lane) => lane * p)
}

/** 动手第二段 HIP 版实测的几种 tile 宽度（一行几个数，就是同一步相邻两个 lane 隔几个字），同 Notebook 的 pitches。 */
export const PITCHES = [32, 33, 34, 36, 40, 48, 64] as const

export const pitchName = (p: number) => `隔 ${p} 个`

// ── tile 的三种排布 ─────────────────────────────────────────────────────────

export type LayoutId = 'plain' | 'padded' | 'swizzled'

export interface Layout {
  id: LayoutId
  /** 名字同 Notebook 动手第三段的 layouts */
  name: string
  /** 第 r 行第 c 列放在第几个字，写成代码 */
  code: string
  word: (r: number, c: number) => number
}

export const LAYOUTS: readonly Layout[] = [
  { id: 'plain', name: '不留空', code: '32 * r + c', word: (r, c) => TILE * r + c },
  { id: 'padded', name: '每行多留一个', code: '33 * r + c', word: (r, c) => (TILE + 1) * r + c },
  { id: 'swizzled', name: 'swizzle', code: '32 * r + (c ^ r)', word: (r, c) => TILE * r + (c ^ r) },
]

export function layoutById(id: LayoutId): Layout {
  const found = LAYOUTS.find((l) => l.id === id)
  if (!found) throw new RangeError(`没有排布 ${id}`)
  return found
}

export type Direction = 'write' | 'read'

/** 按行写：同一步 32 个 lane 写一行的 32 列；按列读：同一步 32 个 lane 读一列的 32 行（同 hg.banks 的 tile=）。 */
export const DIRECTION_NAMES: Record<Direction, string> = { write: '按行写', read: '按列读' }

/** 第 k 步 32 个 lane 要的字：按行写第 k 行（lane 是列号），按列读第 k 列（lane 是行号）。 */
export function tileStep(layout: Layout, direction: Direction, k: number): number[] {
  return Array.from({ length: TILE }, (_, lane) => (direction === 'write' ? layout.word(k, lane) : layout.word(lane, k)))
}

/** 32 步平均几轮、理想几轮。 */
export function tileRounds(layout: Layout, direction: Direction, banks: number): { rounds: number; ideal: number } {
  let rounds = 0
  let ideal = 0
  for (let k = 0; k < TILE; k++) {
    const step = bankStep(tileStep(layout, direction, k), banks)
    rounds += step.rounds
    ideal += step.ideal
  }
  return { rounds: rounds / TILE, ideal: ideal / TILE }
}

/** 这种排布用到的 LDS：用到的最后一个字 + 1，乘 4 字节（同 hg.banks）。 */
export function ldsBytesOf(layout: Layout): number {
  let last = 0
  for (let r = 0; r < TILE; r++) for (let c = 0; c < TILE; c++) last = Math.max(last, layout.word(r, c))
  return (last + 1) * WORD_BYTES
}

/** 按列读那一行在 Notebook 表里的名字：「不留空 · 按列读」。 */
export const readName = (layout: Layout) => `${layout.name} · ${DIRECTION_NAMES.read}`

// ── 模型和实测并排（BankBench） ────────────────────────────────────────────

export type BenchGroup = 'layouts' | 'pitches'

export interface BenchRow {
  name: string
  rounds32: number
  ideal32: number
  rounds64: number
  ideal64: number
  /** 实测的中位数和比最快的慢几倍；没有实测是 null */
  ms: number | null
  slowdown: number | null
}

const modelRow = (name: string, at: (banks: number) => { rounds: number; ideal: number }): BenchRow => {
  const [a, b] = BANK_MODELS.map(at)
  return { name, rounds32: a.rounds, ideal32: a.ideal, rounds64: b.rounds, ideal64: b.ideal, ms: null, slowdown: null }
}

/** 一组访问方式的模型（还没有实测）：动手第三段三种排布按列读，或者动手第二段的几种 tile 宽度。 */
export function modelRows(group: BenchGroup): BenchRow[] {
  if (group === 'layouts') return LAYOUTS.map((layout) => modelRow(readName(layout), (banks) => tileRounds(layout, 'read', banks)))
  return PITCHES.map((p) => modelRow(pitchName(p), (banks) => bankStep(strideWords(p), banks)))
}

// ── 读者贴进来的 hg.banks 输出 ──────────────────────────────────────────────

/** 读不了时的「现象 + 原因 + 怎么改」（03 第 4 节）。 */
export class TableError extends Error {
  readonly reason: string
  readonly fix: string
  constructor(symptom: string, reason: string, fix: string) {
    super(symptom)
    this.name = 'TableError'
    this.reason = reason
    this.fix = fix
  }
}

/** 「32 轮」或「4 轮（理想 2）」（hg.banks 的 _ways_text）。 */
function parseRounds(cell: string, where: string): { rounds: number; ideal: number } {
  const m = /^(\d+(?:\.\d+)?) 轮(?:（理想 (\d+(?:\.\d+)?)）)?$/.exec(cell)
  if (!m) throw new TableError(`${where}那一格读不懂。`, `这一格是「${cell}」，应该像「32 轮」或者「4 轮（理想 2）」。`, '照原样复制 hg.banks 打印的表，不要改动。')
  return { rounds: Number(m[1]), ideal: m[2] === undefined ? 1 : Number(m[2]) }
}

function parseMeasured(cell: string, unit: string): number | null {
  if (cell === '–' || cell === '-') return null
  const value = Number(unit ? cell.replace(unit, '') : cell)
  return Number.isFinite(value) && value > 0 ? value : Number.NaN
}

/**
 * 读 hg.banks 打印的表（传了 measured= 的那种）：表头一行有「访问方式」「32 个 bank」，下面每行一种访问方式，各列之间至少隔
 * 两个空格（hello_gpu 的 _aligned）。返回每一行的模型和实测；读不了时抛 TableError。
 */
export function parseBanksTable(text: string): BenchRow[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const headAt = lines.findIndex((line) => line.includes('访问方式') && line.includes('32 个 bank'))
  if (headAt < 0) {
    throw new TableError('找不到表头。', '贴的这段里没有「访问方式」「32 个 bank」那一行。', '从 hg.banks 打印的「一个 wave 的 32 个 lane……」那一行起，整段复制到表的最后一行。')
  }
  const head = lines[headAt].trim().split(/\s{2,}/)
  const at = (name: string) => head.indexOf(name)
  const [name, r32, r64, ms, slow] = [at('访问方式'), at('32 个 bank'), at('64 个 bank'), at('实测 ms'), at('比最快的慢')]
  if (name < 0 || r32 < 0 || r64 < 0) {
    throw new TableError('表头读不懂。', `表头是「${head.join(' | ')}」。`, '照原样复制 hg.banks 打印的表，不要改动。')
  }
  if (ms < 0 || slow < 0) {
    throw new TableError('这张表没有实测。', '表头里没有「实测 ms」「比最快的慢」两列：调用 hg.banks 时没有传 measured=。', '贴动手第二段 sweep、第三段 plan 那两个单元打印的表：它们传了 hg.compare 的结果。')
  }
  const rows: BenchRow[] = []
  for (const raw of lines.slice(headAt + 1)) {
    const line = raw.trim()
    if (!line) continue
    const cells = line.split(/\s{2,}/)
    if (!/^\d+$/.test(cells[0])) break
    if (cells.length !== head.length) {
      throw new TableError(`「${cells[0]}」这一行读不懂。`, `表头有 ${head.length} 列，这一行分出了 ${cells.length} 列。`, '照原样复制，列之间的空格不要删。')
    }
    const a = parseRounds(cells[r32], `「${cells[0]}」这一行的「32 个 bank」`)
    const b = parseRounds(cells[r64], `「${cells[0]}」这一行的「64 个 bank」`)
    const measured = parseMeasured(cells[ms], '')
    const slowdown = parseMeasured(cells[slow], '×')
    if (Number.isNaN(measured) || Number.isNaN(slowdown)) {
      throw new TableError(`「${cells[0]}」这一行的实测读不懂。`, `「实测 ms」是「${cells[ms]}」，「比最快的慢」是「${cells[slow]}」，应该是正数（或者 –）。`, '照原样复制 hg.banks 打印的表，不要改动。')
    }
    rows.push({ name: cells[name], rounds32: a.rounds, ideal32: a.ideal, rounds64: b.rounds, ideal64: b.ideal, ms: measured, slowdown })
  }
  if (!rows.length) throw new TableError('表里没有数据。', '表头下面一行访问方式也没有。', '整张表一起复制，别只复制表头。')
  if (!rows.some((row) => row.slowdown !== null)) {
    throw new TableError('这张表没有实测的数。', '每一行的「实测 ms」都是 –：hg.compare 里没有和访问方式同名的实现。', '贴动手第二段 sweep、第三段 plan 那两个单元打印的表。')
  }
  return rows
}

// ── 编译样例（samples.json，参考机器上编的） ──────────────────────────────────

export interface WidthInstruction {
  op: string
  space: '显存' | 'LDS'
  direction: '读' | '写'
  /** 每个 lane 几个字节 */
  bytes: number
  /** 汇编里写了几条（不是执行了几次） */
  count: number
}

export interface WidthRow {
  /** hg.widths 打印的四格：读显存、写显存、读 LDS、写 LDS */
  cells: Record<'读显存' | '写显存' | '读 LDS' | '写 LDS', string>
  instructions: WidthInstruction[]
  /** 一组用的 LDS（字节） */
  ldsBytes: number
  /** 每个 lane 同时在路上的读（字节） */
  inflight: number
}

export interface TritonWidthRow extends WidthRow {
  label: string
  warps: number
  constexprs: Record<string, number>
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as { hip: Record<string, string[]>; triton: Record<string, string[]> }
export const HIP_WIDTHS = data.hip as Record<'add_loop' | 'add4' | 'columns' | 'columns_swizzle' | 'naive', WidthRow>
export const TRITON_WIDTHS = data.triton as Record<'aligned' | 'shifted' | 'ragged' | 'four_warps' | 'naive' | 'tile32' | 'tile64', TritonWidthRow>
/** Triton 转置（块 32 × 32）tl.store 那一行编出的指令。 */
export const STORE = data.store as { line: string; ops: string[]; text: string[] }

/** 一格：从宽到窄，「16 字节 ×2 · 4 字节 ×2」；没有就是 –（同 hg.widths 的 _cell）。 */
export function widthCell(row: WidthRow, space: WidthInstruction['space'], direction: WidthInstruction['direction']): string {
  const counts = new Map<number, number>()
  for (const i of row.instructions) {
    if (i.space === space && i.direction === direction) counts.set(i.bytes, (counts.get(i.bytes) ?? 0) + i.count)
  }
  if (!counts.size) return '–'
  return [...counts].sort((a, b) => b[0] - a[0]).map(([size, count]) => `${size} 字节 ×${count}`).join(' · ')
}

// ── 探索一：一次读几个数 ─────────────────────────────────────────────────────

export interface WidthCase {
  id: string
  /** 旋钮上的名字 */
  label: string
  /** 汇编样例 */
  row: WidthRow
  /** 数组起点比 16 的倍数多几个字节 */
  offset: number
  /** 一圈里每个 lane 从 a 读几个挨着的 float */
  perLane: number
  /** 这几个数用几条读指令读进来 */
  pieces: number
  /** 一句说明 */
  note: string
}

/**
 * 动手第一段的几种情况。HIP：add_loop 一圈一个 float；add4 一圈一个 float4；地址错开 4 字节时 add 退回 add_loop。
 * Triton：add_loop（BLOCK = 128、num_warps = 1，每个 lane 一圈 4 个挨着的数）在三种实参下编出的样子。
 */
export const WIDTH_CASES: Record<Route, WidthCase[]> = {
  hip: [
    { id: 'add_loop', label: 'add_loop', row: HIP_WIDTHS.add_loop, offset: 0, perLane: 1, pieces: 1, note: '一圈每个 lane 读 `a`、`b` 各一个 float：一条 global_load_b32 给每个 lane 4 字节。' },
    { id: 'add4', label: 'add4', row: HIP_WIDTHS.add4, offset: 0, perLane: 4, pieces: 1, note: '一圈每个 lane 读 `a`、`b` 各一个 float4：一条 global_load_b128 给每个 lane 16 字节。表里 4 字节的几条在尾巴上，只在最后凑不满 4 个时执行。' },
    { id: 'shifted', label: 'add（地址错开 4 字节）', row: HIP_WIDTHS.add_loop, offset: 4, perLane: 1, pieces: 1, note: '地址除以 16 余 4，当 float4 读写是未定义行为：add 查过地址，退回 add_loop，4 字节一条。' },
  ],
  triton: [
    { id: 'aligned', label: TRITON_WIDTHS.aligned.label, row: TRITON_WIDTHS.aligned, offset: 0, perLane: 4, pieces: 1, note: '地址和 $n$ 都是 16 的倍数，编译器知道一个 lane 的 4 个数在同一块 16 字节里：一条 buffer_load_b128。' },
    { id: 'shifted', label: TRITON_WIDTHS.shifted.label, row: TRITON_WIDTHS.shifted, offset: 4, perLane: 4, pieces: 4, note: '地址不是 16 的倍数，编译器不知道 4 个数在不在同一块 16 字节里：拆成 4 条 buffer_load_b32。' },
    { id: 'ragged', label: TRITON_WIDTHS.ragged.label, row: TRITON_WIDTHS.ragged, offset: 0, perLane: 4, pieces: 4, note: '地址对齐，可 $n$ 不是 16 的倍数，最后一块的掩码可能截在 4 个数中间：也拆成 4 条 buffer_load_b32。' },
  ],
}

// ── 实测：2-6 的参考记录 ─────────────────────────────────────────────────────

function residencyPoint(id: string, config: string): ResidencyPoint {
  const point = RESIDENCY.triton.series.find((s) => s.id === id)?.points.find((p) => p.config === config)
  if (!point) throw new Error(`3-4 的 RESIDENCY 里没有 ${id} 的 ${config}`)
  return point
}

/**
 * 2-6 参考运行（Triton 版，AMD Radeon RX 9070 XT，FP32，n = 2²⁶）里 program 数都是 64 的两行：BLOCK = 128，
 * num_warps = 4 时每个 lane 一圈读 1 + 1 个（4 字节一条），num_warps = 1 时读 4 + 4 个（16 字节一条）。
 */
export const WIDE_RUN = {
  entry: RESIDENCY.triton.entry,
  narrow: residencyPoint('128/4', 'BLOCK=128, num_warps=4, programs=64'),
  wide: residencyPoint('128/1', 'BLOCK=128, num_warps=1, programs=64'),
}

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/** hg.banks(…, measured=…) 表里一行的实测：中位数（ms）和比最快的那一行慢几倍。 */
export interface BankMeasure {
  ms: number
  slowdown: number
}

/**
 * 这一关在参考机器上的参考记录（实验档案馆）。数从条目的单元输出（hg.compare、hg.banks 打印的表）里照抄，单测逐个核对
 * 档案原文；耗时都是中位数（ms）。
 * - reads：动手第一段的 vector add（n = 2²⁴）。前三行每条 SIMD 只派一个 wave，后两行派满。
 * - pitches、layouts（HIP）：动手第二段 sweep、第三段 plan 两张 hg.banks 表里的实测（BankBench 默认画它们）。
 * - big、small：挑战「拿证据」的两张表（8192 × 8192、2048 × 2048）；mine 是参考解（HIP：每行多留一个、块按对角顺序排；
 *   Triton：块 32 × 512、num_warps = 8）。
 * - ways（HIP）、shapes（Triton）：参考运行末尾附加的一个单元，几种写法和 copy 在同一张表里计时。
 */
export const HERE = {
  hip: {
    entry: 'trial-memory-advanced/hip-rx-9070-xt-2026-12-23',
    reads: { add_loop: 1.086, add4: 0.3716, 'add（错开 4 字节）': 1.067, 'add_loop（派满）': 0.3343, 'add4（派满）': 0.3356 },
    pitches: {
      '隔 32 个': { ms: 38.16, slowdown: 8.73 }, '隔 33 个': { ms: 4.371, slowdown: 1.0 }, '隔 34 个': { ms: 5.12, slowdown: 1.17 },
      '隔 36 个': { ms: 7.425, slowdown: 1.70 }, '隔 40 个': { ms: 12.1, slowdown: 2.77 }, '隔 48 个': { ms: 21.52, slowdown: 4.92 },
      '隔 64 个': { ms: 40.09, slowdown: 9.17 },
    },
    layouts: {
      '不留空 · 按列读': { ms: 38.13, slowdown: 8.72 }, '每行多留一个 · 按列读': { ms: 4.372, slowdown: 1.0 },
      'swizzle · 按列读': { ms: 4.385, slowdown: 1.0 },
    },
    big: { copy: 0.9206, naive: 71.24, mine: 0.9228 },
    small: { copy: 0.02824, naive: 0.2464, mine: 0.03112 },
    ways: {
      big: {
        copy: 0.9231, naive: 70.86, '不留空 · 一行一行': 2.874, '每行多留一个 · 一行一行': 2.836, '不留空 · 对角': 0.9242,
        '每行多留一个 · 对角': 0.9223,
      },
      small: {
        copy: 0.0282, naive: 0.2462, '不留空 · 一行一行': 0.04922, '每行多留一个 · 一行一行': 0.03856, '不留空 · 对角': 0.0488,
        '每行多留一个 · 对角': 0.03116,
      },
    },
  },
  triton: {
    entry: 'trial-memory-advanced/triton-rx-9070-xt-2026-12-23',
    reads: { 对齐: 0.3616, '地址错开 4 字节': 0.3707, '长度不是 16 的倍数': 0.3668, '对齐（派满）': 0.3366, '地址错开（派满）': 0.3368 },
    big: { copy: 0.9246, naive: 9.179, mine: 1.052 },
    small: { copy: 0.02824, naive: 0.2045, mine: 0.02762 },
    shapes: {
      big: {
        copy: 0.9232, '1 × 1024，4 个 wave': 9.212, '32 × 32，4 个 wave': 4.745, '64 × 64，8 个 wave': 3.437,
        '128 × 128，8 个 wave': 2.188, '16 × 512，8 个 wave': 1.175, '32 × 512，8 个 wave': 1.053,
      },
      small: {
        copy: 0.0282, '1 × 1024，4 个 wave': 0.2005, '32 × 32，4 个 wave': 0.03872, '64 × 64，8 个 wave': 0.0339,
        '128 × 128，8 个 wave': 0.03192, '16 × 512，8 个 wave': 0.02722, '32 × 512，8 个 wave': 0.02764,
      },
    },
  },
} as const

/** 模型并排的默认数据：动手第二段的几种 tile 宽度、第三段三种排布按列读的模型，配上参考记录里的实测（HIP 版）。 */
export function referenceRows(group: BenchGroup): BenchRow[] {
  const measured: Record<string, BankMeasure> = group === 'layouts' ? HERE.hip.layouts : HERE.hip.pitches
  return modelRows(group).map((row) => (row.name in measured ? { ...row, ...measured[row.name] } : row))
}

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

// ── 写法 ───────────────────────────────────────────────────────────────────

/** 「32 轮」；理想不是 1 轮时写上理想：「4 轮（理想 2）」（同 hg.banks）。轮数是平均数时最多两位小数。 */
export function roundsText(rounds: number, ideal = 1): string {
  const n = (x: number) => String(Number(x.toFixed(2)))
  return ideal === 1 ? `${n(rounds)} 轮` : `${n(rounds)} 轮（理想 ${n(ideal)}）`
}

/** 倍数：「4×」「1.08×」。 */
export function timesText(x: number): string {
  return `${Number(x.toFixed(2))}×`
}

/** 热力图的档位 0–7：一个 bank 要 0、1、2、3–4、5–8、9–16、17–32、33 个以上的字（同 hg.banks 的颜色分界）。 */
export function heatLevel(count: number): number {
  if (count <= 2) return Math.max(0, count)
  return Math.min(7, Math.ceil(Math.log2(count)) + 1)
}

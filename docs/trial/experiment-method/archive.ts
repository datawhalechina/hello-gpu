/**
 * 3-10 从实验档案馆里挑数（构建时和单测用；页面和 scenes 不 import 这个文件，只拿 evidence.data.ts 挑好的 Evidence）。
 *
 * - 跨形状的表：几个关卡参考运行末尾「几种写法比一比」的单元（TABLE_SOURCES）。一个单元里有两张 hg.compare 表（一个形状
 *   一张，先大后小）和一张图；图告诉我们系列的名字（大矩阵、小矩阵……）和写法的顺序，表给出中位数（ms）。每一格都核对：
 *   表里「基线 ÷ 这一行」和图上的数差不到 0.001，对不上就报错，不会把两张表的形状弄反。
 * - 自动调参：2-6 Triton 参考运行里 autotune 真挑的两次（key、几个候选、挑了谁），练习 1 的扫表（图里的有效带宽），
 *   以及 3-5、3-7、3-8 Triton 的配置表。
 * - 负结果：2-13 参考运行「屋顶调到 2」那一遍（四个候选都交了）的台账，加上几张表里没起作用的几行。
 * 档案里找不到要的单元、表或者写法时直接报错：构建停下（evidence.data.ts），单测也会指出是哪一条。
 */
import type { ArchiveCell, ArchiveEntry, ChartOutput } from '../../course/labArchive.ts'
import { stageById } from '../../course/outline.ts'
import { parseCompareTable } from '../gemm-matrix-cores/matrix.ts'
import {
  carryOver, changeText, speedOf, speedText, stepOf, verdictOf, wayIndex,
  type AutotuneRun, type Evidence, type LoopRow, type NegativeRecord, type Repeat, type Route, type ShapeTable, type TableSource,
  type TuneCase,
} from './method.ts'

const BIG_SQUARE = { name: '大矩阵', note: '8192 × 8192' }
const SMALL_SQUARE = { name: '小矩阵', note: '2048 × 2048' }
const BIG_SCAN = { name: '大矩阵', note: '4096 × 8192' }
const SMALL_SCAN = { name: '小矩阵', note: '1024 × 4096' }
const BIG_MM = { name: '大矩阵', note: '4096 × 4096 乘 4096 × 4096' }
const SMALL_MM = { name: '小矩阵', note: '1024 × 1024 乘 1024 × 1024' }
const LONG_MM = { name: '长矩阵', note: '1024 × 8192 乘 8192 × 1024' }

/** 档案里的几张表。3-9 只有长序列一个形状，负结果里用。 */
export const TABLE_SOURCES: readonly TableSource[] = [
  {
    id: 'memory-advanced-hip', stage: 'trial-memory-advanced', route: 'hip',
    entry: 'trial-memory-advanced/hip-rx-9070-xt-2026-12-23', cell: '附：块的顺序、每行多不多留一个，四种比一比',
    about: '矩阵转置：LDS 的 tile 每行多不多留一个，块按一行一行还是对角顺序排', shapes: [BIG_SQUARE, SMALL_SQUARE],
  },
  {
    id: 'memory-advanced-triton', stage: 'trial-memory-advanced', route: 'triton',
    entry: 'trial-memory-advanced/triton-rx-9070-xt-2026-12-23', cell: '附：几种块形状比一比',
    about: '矩阵转置：块的形状和 num_warps', shapes: [BIG_SQUARE, SMALL_SQUARE],
  },
  {
    id: 'wave-cooperation-hip', stage: 'trial-wave-cooperation', route: 'hip',
    entry: 'trial-wave-cooperation/hip-rx-9070-xt-2026-12-23', cell: '附：三个方向分开比（同一个 mine，换 K 和一组几个线程）',
    about: '每一行的前缀和：lane 之间用 DPP、每个 lane 一次拿几个数、一组派几个 wave', shapes: [BIG_SCAN, SMALL_SCAN],
  },
  {
    id: 'wave-cooperation-triton', stage: 'trial-wave-cooperation', route: 'triton',
    entry: 'trial-wave-cooperation/triton-rx-9070-xt-2026-12-23', cell: '附：几组 BLOCK 和 num_warps 比一比',
    about: '每一行的前缀和：BLOCK 和 num_warps', shapes: [BIG_SCAN, SMALL_SCAN],
  },
  {
    id: 'gemm-tiling-hip', stage: 'trial-gemm-tiling', route: 'hip',
    entry: 'trial-gemm-tiling/hip-rx-9070-xt-2026-12-23', cell: '附：同一个 mine 换 T，和 torch.mm 比',
    about: 'FP32 矩阵乘：每个线程算 $T \\times T$ 个输出', shapes: [BIG_MM, SMALL_MM],
  },
  {
    id: 'gemm-tiling-triton', stage: 'trial-gemm-tiling', route: 'triton',
    entry: 'trial-gemm-tiling/triton-rx-9070-xt-2026-12-23', cell: '附：几种配置比一比',
    about: 'FP32 矩阵乘：块多大、几个 wave、流水几级', shapes: [BIG_MM, SMALL_MM],
  },
  {
    id: 'gemm-matrix-cores-hip', stage: 'trial-gemm-matrix-cores', route: 'hip',
    entry: 'trial-gemm-matrix-cores/hip-rx-9070-xt-2026-12-23', cell: '附：几种写法和 torch.mm 比',
    about: 'FP16 矩阵乘（WMMA）：块多大、A 一次读几个字节', shapes: [BIG_MM, LONG_MM],
  },
  {
    id: 'gemm-matrix-cores-triton', stage: 'trial-gemm-matrix-cores', route: 'triton',
    entry: 'trial-gemm-matrix-cores/triton-rx-9070-xt-2026-12-23', cell: '附：几种配置比一比',
    about: 'FP16 矩阵乘：块多大、几个 wave、流水几级', shapes: [BIG_MM, LONG_MM],
  },
  {
    id: 'attention-triton', stage: 'trial-attention', route: 'triton',
    entry: 'trial-attention/triton-rx-9070-xt-2026-12-23', cell: '附：几种块比一比',
    about: 'FP16 attention：块多大、几个 wave、流水几级', shapes: [{ name: '长序列', note: '8 个 head，$N = L = 8192$，$d = 64$' }],
  },
]

// ── 单元、图、表 ────────────────────────────────────────────────────────────

/** 条目里说明是 title 的那个单元；没有或者不止一个就报错。 */
export function cellIn(entry: ArchiveEntry, id: string, title: string): ArchiveCell {
  const found = entry.cells.filter((c) => c.title === title)
  if (found.length !== 1) throw new Error(`档案条目 ${id} 里说明是「${title}」的单元有 ${found.length} 个，要正好 1 个`)
  return found[0]
}

/** 单元里的第一张图。 */
export function chartIn(cell: ArchiveCell, id: string): ChartOutput {
  const chart = cell.outputs.find((o): o is ChartOutput => o.kind === 'chart')
  if (!chart) throw new Error(`档案条目 ${id} 的「${cell.title}」里没有图`)
  return chart
}

/** 单元打印的文字（几段输出接在一起）。 */
export function textOf(cell: ArchiveCell): string {
  return cell.outputs.flatMap((o) => (o.kind === 'text' ? [o.text] : [])).join('\n')
}

/** 单元打印的文字，按 hg.compare 的表头切开：一张表一段（表头那一行起，到下一张表的表头之前）。 */
export function compareTablesIn(cell: ArchiveCell): string[] {
  const lines = textOf(cell).split('\n')
  const heads = lines.flatMap((line, i) => (line.includes('中位数 ms') && line.includes('相对 ') ? [i] : []))
  return heads.map((at, k) => lines.slice(at, heads[k + 1] ?? lines.length).join('\n'))
}

/** 读一张表：图给形状和写法的顺序，两张 hg.compare 表给中位数；每一格的「基线 ÷ 这一行」都要和图上的数对得上。 */
export function shapeTableOf(source: TableSource, entry: ArchiveEntry): ShapeTable {
  const cell = cellIn(entry, source.entry, source.cell)
  const chart = chartIn(cell, source.entry)
  const baseline = /^相对 (\S+)$/.exec(chart.y.label)?.[1]
  if (!baseline) throw new Error(`${source.entry} 的图，纵轴是「${chart.y.label}」，要写成「相对 X」`)
  const ways = chart.x.values.map(String)
  const tables = compareTablesIn(cell)
  if (tables.length !== source.shapes.length) {
    throw new Error(`${source.entry} 的「${source.cell}」里有 ${tables.length} 张 hg.compare 表，要和形状一样多（${source.shapes.length} 个）`)
  }
  const baseMs: number[] = []
  const ms = source.shapes.map((shape, s) => {
    const series = chart.series.find((x) => x.name === shape.name)
    if (!series) throw new Error(`${source.entry} 的图里没有「${shape.name}」这个系列`)
    const rows = parseCompareTable(tables[s])
    const base = rows.find((r) => r.name === baseline)
    if (!base) throw new Error(`${source.entry} 的第 ${s + 1} 张表里没有基线 ${baseline}`)
    baseMs.push(base.ms)
    return ways.map((way, w) => {
      const row = rows.find((r) => r.name === way)
      if (!row) throw new Error(`${source.entry} 的第 ${s + 1} 张表里没有「${way}」`)
      const plotted = series.values[w]
      if (typeof plotted !== 'number' || Math.abs(base.ms / row.ms - plotted) > 0.001) {
        throw new Error(`${source.entry}：${shape.name}的「${way}」，表里 ${baseline} ÷ 这一行是 ${(base.ms / row.ms).toFixed(4)}，图上是 ${plotted}`)
      }
      return row.ms
    })
  })
  return { ...source, baseline, ways, baseMs, ms }
}

/** 3-9 两条路线的参考记录：挑战的几张 hg.compare 表都在长序列上测，每张都有 SDPA（torch）和 naive。 */
export const REPEAT_ENTRIES: readonly { entry: string; route: Route }[] = [
  { entry: 'trial-attention/hip-rx-9070-xt-2026-12-23', route: 'hip' },
  { entry: 'trial-attention/triton-rx-9070-xt-2026-12-23', route: 'triton' },
]

/** 同一个实现在一条记录的几张 hg.compare 表里各测的中位数：torch、naive 各一组。少于两张表就报错。 */
export function repeatsOf(id: string, route: Route, entry: ArchiveEntry): Repeat[] {
  const tables = entry.cells.flatMap((cell) => compareTablesIn(cell)).map(parseCompareTable)
  return ['torch', 'naive'].map((name) => {
    const ms = tables.flatMap((rows) => rows.filter((r) => r.name === name).map((r) => r.ms))
    if (ms.length < 2) throw new Error(`${id} 里「${name}」只出现在 ${ms.length} 张 hg.compare 表里，要至少两张`)
    return { entry: id, route, name, ms }
  })
}

// ── 自动调参 ────────────────────────────────────────────────────────────────

const ROUTE_ADVANCED_ENTRY = 'forge-route-advanced/triton-rx-9070-xt-2026-12-23'
const SWEEP_CELL = '练习 1：program 数是 CU 数的 1、2、8 倍，各扫一遍 BLOCK 和 num_warps'
const TUNE_CELL = 'program 数只等于 CU 数：写几个候选，让 autotune 挑最快的'
const RETUNE_CELL = '练习 2：组数换成 CU 数的 4 倍，autotune 没有重新挑'

/** autotune 打印的 best_config，写成「BLOCK 1024 · num_warps 16」。 */
function configText(text: string, id: string): string {
  const m = /BLOCK: (\d+), num_warps: (\d+)/.exec(text)
  if (!m) throw new Error(`${id} 里没找到 autotune 挑出的 BLOCK 和 num_warps`)
  return `BLOCK ${m[1]} · num_warps ${m[2]}`
}

/** 2-6 参考运行里真跑的 autotune：key、候选的个数，组数等于 CU 数和 4 倍时各挑了什么。 */
export function autotuneRunOf(entry: ArchiveEntry): AutotuneRun {
  const tune = cellIn(entry, ROUTE_ADVANCED_ENTRY, TUNE_CELL)
  const code = tune.code ?? ''
  const key = /key=\[([^\]]*)\]/.exec(code)?.[1]
  const loops = /for b in \(([^)]*)\) for w in \(([^)]*)\)/.exec(code)
  if (key === undefined || !loops) throw new Error(`${ROUTE_ADVANCED_ENTRY} 的「${TUNE_CELL}」里没找到 key 和候选`)
  const [blocks, warps] = [loops[1], loops[2]].map((list) => list.split(',').filter((x) => x.trim()).length)
  return {
    stage: 'forge-route-advanced',
    entry: ROUTE_ADVANCED_ENTRY,
    key: key.split(',').map((k) => k.trim().replace(/^["']|["']$/g, '')).filter(Boolean),
    candidates: blocks * warps,
    picks: [
      { programs: 'CU 数', config: configText(textOf(tune), ROUTE_ADVANCED_ENTRY) },
      { programs: 'CU 数的 4 倍', config: configText(textOf(cellIn(entry, ROUTE_ADVANCED_ENTRY, RETUNE_CELL)), ROUTE_ADVANCED_ENTRY) },
    ],
  }
}

/** 2-6 练习 1 的扫表：图里一条线是「每个 CU 几组 × num_warps」，横轴是 BLOCK。拆成三种组数 × 八个候选。 */
export function sweepCaseOf(entry: ArchiveEntry): TuneCase {
  const chart = chartIn(cellIn(entry, ROUTE_ADVANCED_ENTRY, SWEEP_CELL), ROUTE_ADVANCED_ENTRY)
  const parsed = chart.series.map((s) => {
    const m = /^每个 CU (\d+) 组，num_warps (\d+)$/.exec(s.name)
    if (!m) throw new Error(`${ROUTE_ADVANCED_ENTRY} 的扫表里有一条线叫「${s.name}」，读不懂`)
    return { groups: Number(m[1]), warps: Number(m[2]), values: s.values }
  })
  const groups = [...new Set(parsed.map((p) => p.groups))]
  const warps = [...new Set(parsed.map((p) => p.warps))]
  const blocks = chart.x.values.map(Number)
  const configs = blocks.flatMap((b) => warps.map((w) => `BLOCK ${b} · num_warps ${w}`))
  const values = groups.map((g) => blocks.flatMap((_, i) => warps.map((w) => {
    const v = parsed.find((p) => p.groups === g && p.warps === w)?.values[i]
    if (typeof v !== 'number') throw new Error(`${ROUTE_ADVANCED_ENTRY} 的扫表缺了每个 CU ${g} 组、num_warps ${w}、BLOCK ${blocks[i]}`)
    return v
  })))
  return {
    id: 'route-advanced-triton', stage: 'forge-route-advanced', route: 'triton', entry: ROUTE_ADVANCED_ENTRY,
    title: '组数（向量加法）', condition: '组数', conditions: groups.map((g) => `每个 CU ${g} 组`), configs, values, unit: 'GB/s',
    keyOnce: "key=['n']：n 没变，只在第一次调用时挑", keyEach: "key=['n', 'programs']：组数也当参数传进去，每种组数各挑一次",
  }
}

/** 一张跨形状的表当成自动调参的例子：候选是表里的写法，条件是形状。 */
export function shapeCaseOf(t: ShapeTable, title: string, keyOnce: string, keyEach: string): TuneCase {
  return {
    id: t.id, stage: t.stage, route: t.route, entry: t.entry, title, condition: '形状',
    conditions: t.shapes.map((s) => `${s.name}（${s.note}）`), configs: t.ways,
    values: t.shapes.map((_, s) => t.ways.map((__, w) => speedOf(t, s, w))), unit: `相对 ${t.baseline}`, keyOnce, keyEach,
  }
}

// ── 负结果 ──────────────────────────────────────────────────────────────────

const LOOP_ENTRY = 'forge-reliable-loop/shared-rx-9070-xt-2026-12-23'
const LOOP_CELL = '附：屋顶调到 2，闭环不停在屋顶，第 4 个候选（少一次乘法）也交上去'

/**
 * 读 loop.table() 打印的台账：表头「改了什么 校验 配对改进（中位数） 噪声带 候选快的对数 裁决」，下面一个候选一行：
 * 编号、改了什么（可以有空格）、校验（两段：✓ 7/7 或 ✗ 3×1000）、配对改进、噪声带、候选快的对数、裁决。
 */
export function parseLedger(text: string): LoopRow[] {
  const lines = text.split('\n')
  const head = lines.findLastIndex((l) => l.includes('改了什么') && l.includes('裁决'))
  if (head < 0) throw new Error('没找到台账的表头')
  const rows: LoopRow[] = []
  for (const raw of lines.slice(head + 1)) {
    const tokens = raw.trim().split(/\s+/)
    if (!/^\d+$/.test(tokens[0] ?? '')) continue
    if (tokens.length < 8) throw new Error(`台账的这一行读不懂：${raw.trim()}`)
    const tail = tokens.slice(-6)
    rows.push({
      no: Number(tokens[0]), change: tokens.slice(1, -6).join(' '), check: `${tail[0]} ${tail[1]}`,
      gain: tail[2], noise: tail[3], wins: tail[4], accepted: tail[5] === '收下',
    })
  }
  if (!rows.length) throw new Error('台账里一行也没有')
  return rows
}

/** 「—— 候选 n：……」那一段的文字。 */
function candidateBlock(text: string, no: number): string {
  const start = text.indexOf(`—— 候选 ${no}：`)
  if (start < 0) throw new Error(`${LOOP_ENTRY} 里没有候选 ${no}`)
  const end = text.indexOf('—— 候选 ', start + 1)
  return text.slice(start, end < 0 ? undefined : end)
}

function match(text: string, pattern: RegExp, what: string): RegExpExecArray {
  const m = pattern.exec(text)
  if (!m) throw new Error(`${LOOP_ENTRY} 里没找到${what}`)
  return m
}

const code = (stage: string) => stageById(stage)?.code ?? stage

/** 两种写法在某个形状上的数：「0.32 → 0.32（+0.9%）」。 */
function step(t: ShapeTable, s: number, from: string, to: string): string {
  const a = wayIndex(t, from)
  const b = wayIndex(t, to)
  return `${speedText(speedOf(t, s, a))} → ${speedText(speedOf(t, s, b))}（${changeText(stepOf(t, s, a, b))}）`
}

/** 每个形状上的变化都要是 want（分不出、更慢……），不是就报错：档案换了数，负结果的说法要跟着改。 */
function expect(t: ShapeTable, from: string, to: string, want: (string | null)[]): void {
  t.shapes.forEach((shape, s) => {
    const got = verdictOf(stepOf(t, s, wayIndex(t, from), wayIndex(t, to)))
    if (want[s] !== null && got !== want[s]) throw new Error(`${t.id}：${shape.name}上从「${from}」换到「${to}」是 ${got}，负结果按 ${want[s]} 写的`)
  })
}

/**
 * 档案里的负结果，写成台账的样子。2-13 的三条出自「屋顶调到 2」那一遍（四个候选都交了）；别的几条出自几张跨形状的表，
 * 先核对每一条的说法（分不出、更慢）还成立，再写数。
 */
export function negativeRecordsOf(loopText: string, rows: LoopRow[], tables: ShapeTable[]): NegativeRecord[] {
  const t = (id: string) => {
    const found = tables.find((x) => x.id === id)
    if (!found) throw new Error(`负结果要用的表 ${id} 没挑出来`)
    return found
  }
  const row = (no: number) => {
    const found = rows.find((r) => r.no === no)
    if (!found) throw new Error(`${LOOP_ENTRY} 的台账里没有候选 ${no}`)
    return found
  }
  const loop = code('forge-reliable-loop')
  const c1 = candidateBlock(loopText, 1)
  // 档案原文写 16384×4096，正文的形状两边都留空格
  const spaced = (shape: string) => shape.replace(/×/g, ' × ')
  const checked = spaced(match(c1, /在计时用的 (\S+?) 上核对过/, '候选 1 核对过的形状')[1])
  const wrong = match(c1, /(\d+×\d+) 上第 (\d+) 个元素.*?(\d+) 个里有 (\d+) 个不对/, '候选 1 在哪个形状上算错')
  const c4 = candidateBlock(loopText, 4)
  const roof = match(c4, /拷贝 ÷ 当前版本 = ([\d.]+)/, '候选 4 那一轮的拷贝 ÷ 当前版本')[1]
  const r2 = row(2)
  const r4 = row(4)
  if (row(1).accepted || r2.accepted || r4.accepted) throw new Error(`${LOOP_ENTRY} 的台账里，候选 1、2、4 应该都没收下`)

  const mem = t('memory-advanced-hip')
  expect(mem, '不留空 · 一行一行', '每行多留一个 · 一行一行', ['same', 'faster'])
  expect(mem, '不留空 · 一行一行', '不留空 · 对角', ['faster', 'same'])
  const mm = t('gemm-matrix-cores-triton')
  expect(mm, '128×128×64 · 8 个 wave · 2 级', '128×256×32 · 8 个 wave · 2 级', ['same', 'slower'])
  const gemm = t('gemm-tiling-triton')
  expect(gemm, '64×64×16 · 4 个 wave', '128×128×16 · 8 个 wave', ['slower', 'slower'])
  expect(gemm, '128×128×16 · 8 个 wave', '128×128×16 · 8 个 wave · 2 级', ['faster', 'faster'])
  const att = t('attention-triton')
  expect(att, '64×64 · 4 个 wave', '64×64 · 4 个 wave · 2 级', ['slower'])
  const scan = t('wave-cooperation-hip')
  expect(scan, 'naive', 'DPP', ['same', 'slower'])
  const carry = carryOver(mm, 0, 1)

  return [
    {
      id: 'loop-bitand', kind: 'wrong', stage: 'forge-reliable-loop', route: 'shared', entry: LOOP_ENTRY,
      change: row(1).change, against: '当前版本（GELU 按 double 算）',
      where: `${loop} 的闭环，HIP 路线；Agent 只在 ${checked} 上核对过`,
      measured: `七种形状里 ${spaced(wrong[1])} 不对：从第 ${wrong[2]} 个元素起，${wrong[3]} 个里错 ${wrong[4]} 个`,
      verdict: '不收：算错了，不计时',
      boundary: `只有列数是 2 的幂时，位与才等于取模；${checked} 的 4096 列正好是。要用它，先保证列数是 2 的幂`,
    },
    {
      id: 'loop-restrict', kind: 'noise', stage: 'forge-reliable-loop', route: 'shared', entry: LOOP_ENTRY,
      change: r2.change, against: '当前版本，同一个进程里配对比 30 对',
      where: `${loop} 的闭环，HIP 路线，${checked}`,
      measured: `配对改进的中位数 ${r2.gain}，噪声带 ${r2.noise}，候选更快 ${r2.wins}`,
      verdict: '不收：落在噪声带里',
      boundary: '分不出不等于没用：只量了这一个 kernel。别的 kernel 里，编译器拿到这个提示也许能重排读写，没量过',
    },
    {
      id: 'loop-fma', kind: 'noise', stage: 'forge-reliable-loop', route: 'shared', entry: LOOP_ENTRY,
      change: r4.change, against: '当前版本（GELU 已经按 float 算）',
      where: `${loop} 的闭环，HIP 路线，${checked}，屋顶调到 2 才轮到交它`,
      measured: `配对改进的中位数 ${r4.gain}，噪声带 ${r4.noise}，候选更快 ${r4.wins}`,
      verdict: '不收：落在噪声带里',
      boundary: `$\\frac{\\text{拷贝一遍 x 的耗时}}{\\text{当前版本的耗时}} = ${roof}$，已经贴近屋顶，归带宽管：少一次乘法，一个字节也没少搬。算得多、搬得少的 kernel 上没量过`,
    },
    {
      id: 'attention-stages', kind: 'slower', stage: 'trial-attention', route: 'triton', entry: att.entry,
      change: 'num_stages 从 1 改成 2（64 × 64 的块、4 个 wave）', against: '同样的块，num_stages = 1',
      where: `${code(att.stage)} 关 Triton 路线，${att.shapes[0].note}，FP16`,
      measured: `相对 SDPA ${step(att, 0, '64×64 · 4 个 wave', '64×64 · 4 个 wave · 2 级')}`,
      verdict: '更慢：多一级流水，速度掉了将近一半',
      boundary: `只在这个 attention、Triton 3.8.0 上量过。同一个开关在 ${code(gemm.stage)} 关的矩阵乘里有用：128 × 128 的块加上两级流水，大矩阵 ${step(gemm, 0, '128×128×16 · 8 个 wave', '128×128×16 · 8 个 wave · 2 级')}`,
    },
    {
      id: 'gemm-big-tile', kind: 'slower', stage: 'trial-gemm-tiling', route: 'triton', entry: gemm.entry,
      change: '块从 64 × 64（4 个 wave）放大到 128 × 128（8 个 wave），不开流水线', against: '64 × 64、4 个 wave',
      where: `${code(gemm.stage)} 关 Triton 路线，FP32，大矩阵、小矩阵`,
      measured: `相对 torch.mm：大矩阵 ${step(gemm, 0, '64×64×16 · 4 个 wave', '128×128×16 · 8 个 wave')}，小矩阵 ${step(gemm, 1, '64×64×16 · 4 个 wave', '128×128×16 · 8 个 wave')}`,
      verdict: '更慢：两个形状都慢',
      boundary: `只说明「不开流水线的 128 × 128」慢。加上两级流水，同一个块是两张表里第二快的：大矩阵 ${speedText(speedOf(gemm, 0, wayIndex(gemm, '128×128×16 · 8 个 wave · 2 级')))}，小矩阵 ${speedText(speedOf(gemm, 1, wayIndex(gemm, '128×128×16 · 8 个 wave · 2 级')))}`,
    },
    {
      id: 'scan-dpp', kind: 'slower', stage: 'trial-wave-cooperation', route: 'hip', entry: scan.entry,
      change: '「DPP」那一行：同一个 mine，每个 lane 一个数、一组一个 wave', against: 'naive（lane 之间用 __shfl）',
      where: `${code(scan.stage)} 关 HIP 路线，大矩阵、小矩阵`,
      measured: `相对 copy：大矩阵 ${step(scan, 0, 'naive', 'DPP')}，小矩阵 ${step(scan, 1, 'naive', 'DPP')}`,
      verdict: '更慢：小矩阵上慢得超过门槛，大矩阵上分不出',
      boundary: `对照不干净：这一行和 naive 差的不止 DPP，参考解拆出来的这一行还做着经过 LDS 传各 wave 总和的那几步（${code(scan.stage)} 关挑战的说明）。只能记「这一版比 naive 慢」，不能记「DPP 比 __shfl 慢」`,
    },
    {
      id: 'transpose-pad', kind: 'partial', stage: 'trial-memory-advanced', route: 'hip', entry: mem.entry,
      change: 'LDS 的 tile 每行多留一个', against: '不留空，块一行一行排',
      where: `${code(mem.stage)} 关 HIP 路线，矩阵转置`,
      measured: `相对 copy：大矩阵 ${step(mem, 0, '不留空 · 一行一行', '每行多留一个 · 一行一行')}，小矩阵 ${step(mem, 1, '不留空 · 一行一行', '每行多留一个 · 一行一行')}`,
      verdict: `大矩阵（${mem.shapes[0].note}）上分不出；小矩阵上快`,
      boundary: '只在大矩阵上是负结果。只量大矩阵，会把它记成「没用」',
    },
    {
      id: 'transpose-diagonal', kind: 'partial', stage: 'trial-memory-advanced', route: 'hip', entry: mem.entry,
      change: '块按对角顺序排', against: '不留空，块一行一行排',
      where: `${code(mem.stage)} 关 HIP 路线，矩阵转置`,
      measured: `相对 copy：大矩阵 ${step(mem, 0, '不留空 · 一行一行', '不留空 · 对角')}，小矩阵 ${step(mem, 1, '不留空 · 一行一行', '不留空 · 对角')}`,
      verdict: `小矩阵（${mem.shapes[1].note}）上分不出；大矩阵上快`,
      boundary: '只在小矩阵上是负结果，而且只在不留空的时候：每行多留一个以后再换对角顺序，小矩阵也快了',
    },
    {
      id: 'matmul-wide-tile', kind: 'partial', stage: 'trial-gemm-matrix-cores', route: 'triton', entry: mm.entry,
      change: '128 × 128 × 64 的块换成 128 × 256 × 32', against: '128 × 128 × 64、8 个 wave、两级流水',
      where: `${code(mm.stage)} 关 Triton 路线，FP16`,
      measured: `相对 torch.mm：大矩阵 ${step(mm, 0, '128×128×64 · 8 个 wave · 2 级', '128×256×32 · 8 个 wave · 2 级')}，长矩阵 ${step(mm, 1, '128×128×64 · 8 个 wave · 2 级', '128×256×32 · 8 个 wave · 2 级')}`,
      verdict: '大矩阵上分不出；长矩阵上慢',
      boundary: `大矩阵上它在五种块里最快，但差距小得分不出；只在大矩阵上挑块，长矩阵上就${changeText(carry.change)}`,
    },
  ]
}

// ── 全部 ────────────────────────────────────────────────────────────────────

/** 从档案的全部条目里挑出这一关要的数；缺了哪一样就报错。 */
export function buildEvidence(entries: readonly { id: string; entry: ArchiveEntry }[]): Evidence {
  const byId = new Map(entries.map((e) => [e.id, e.entry]))
  const get = (id: string) => {
    const entry = byId.get(id)
    if (!entry) throw new Error(`实验档案馆里没有 ${id}`)
    return entry
  }
  const tables = TABLE_SOURCES.map((source) => shapeTableOf(source, get(source.entry)))
  const t = (id: string) => tables.find((x) => x.id === id) as ShapeTable
  const loopText = textOf(cellIn(get(LOOP_ENTRY), LOOP_ENTRY, LOOP_CELL))
  const rows = parseLedger(loopText)
  return {
    tables,
    repeats: REPEAT_ENTRIES.flatMap(({ entry, route }) => repeatsOf(entry, route, get(entry))),
    tune: [
      sweepCaseOf(get(ROUTE_ADVANCED_ENTRY)),
      shapeCaseOf(t('memory-advanced-triton'), '形状（矩阵转置）', "key=[]：只按 dtype 挑一次", "key=['M', 'N']：每个形状各挑一次"),
      shapeCaseOf(t('gemm-tiling-triton'), '形状（FP32 矩阵乘）', "key=[]：只按 dtype 挑一次", "key=['M', 'N', 'K']：每个形状各挑一次"),
      shapeCaseOf(t('gemm-matrix-cores-triton'), '形状（FP16 矩阵乘）', "key=[]：只按 dtype 挑一次", "key=['M', 'N', 'K']：每个形状各挑一次"),
    ],
    autotune: autotuneRunOf(get(ROUTE_ADVANCED_ENTRY)),
    loop: { entry: LOOP_ENTRY, cell: LOOP_CELL, rows },
    negatives: negativeRecordsOf(loopText, rows, tables),
  }
}

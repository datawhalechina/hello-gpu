/**
 * 3-10 实验方法：负结果与适用边界：三段探索、挑战和正文用的数（纯数据和纯函数，单测在
 * scripts/tests/trial-experiment-method.test.mjs）。
 *
 * 这一关没有实验室，数全部出自实验档案馆：evidence.data.ts 在构建时读档案，用 archive.ts 的 buildEvidence 挑出要用的输出，
 * 页面和 scenes 只拿挑好的数（Evidence），再用这里的函数读。这个文件不 import 档案和别的关卡的模块，进页面的 JS 很小。
 * - 跨形状（ShapeFlip）：3-5 到 3-8 两条路线的参考运行末尾「几种写法比一比」：同一个单元里两张 hg.compare 表、一张图，
 *   几种写法在两个形状上各测一遍，基线是 copy 或 torch.mm。速度用「基线的耗时 ÷ 这一行的」（档案里「相对 X」那一列），
 *   两种写法之间的变化用两行的中位数算。
 * - 自动调参（TuneKey）：2-6 Triton 参考运行里 autotune 真挑的两次，和练习 1 的扫表（组数是 CU 数的 1、2、8 倍）；
 *   再加 3-5、3-7、3-8 Triton 的配置表，按形状挑。
 * - 负结果（NegativeLedger）：2-13 参考运行「屋顶调到 2」那一遍的台账，和上面几张表里没起作用的几行。
 */

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-experiment-method'

export type Route = 'hip' | 'triton'

// ── 门槛 ──────────────────────────────────────────────────────────────────────

/**
 * 两行的耗时差不到这么多，算分不出快慢。hg.compare 不是配对比的：测完一行再测下一行。同一个 SDPA 在 3-9 Triton 参考运行的
 * 三张表里差了 5.7%（正文有数），所以默认取 5%；浏览器里还能换成 2%、10%，看结论怎样跟着变。
 */
export const THRESHOLD = 0.05
export const THRESHOLD_OPTIONS = [0.02, 0.05, 0.1] as const

/**
 * 从 from 换到 to 的变化：大小是慢的那一个的耗时比快的多出几成，正数是 to 快、负数是 to 慢。两个方向对称：
 * 从 to 换回 from 只变号，「快 5.2%」和「慢 5.2%」说的是同一对数。
 */
export function changeOf(fromMs: number, toMs: number): number {
  return fromMs >= toMs ? fromMs / toMs - 1 : -(toMs / fromMs - 1)
}

/** 变化的大小取到显示的精度：不到 10% 取到 0.1%，再大取到 1%。判快慢也用它，页面上写的数和结论对得上。 */
function shown(change: number): number {
  const pct = Math.abs(change) * 100
  return pct < 9.95 ? Math.round(pct * 10) / 10 : Math.round(pct)
}

/** 「快 25%」「慢 0.9%」：慢的那一个的耗时比快的多几成。 */
export function changeText(change: number): string {
  const pct = shown(change)
  if (pct === 0) return '差不到 0.1%'
  return `${change > 0 ? '快' : '慢'} ${pct < 10 ? pct.toFixed(1) : pct}%`
}

/** 速度（基线的耗时 ÷ 这一行的）：两位小数，同档案里 hg.compare 打印的「相对 X」那一列。 */
export function speedText(speed: number): string {
  return speed.toFixed(2)
}

/** 门槛写成百分数：5%。 */
export function thresholdText(threshold: number = THRESHOLD): string {
  return `${Number((threshold * 100).toFixed(1))}%`
}

export type Verdict = 'faster' | 'same' | 'slower'

/** 快出门槛算快、慢出门槛算慢，其余分不出。按显示的精度比，页面上写着「快 5.0%」的就算过了 5% 的门槛。 */
export function verdictOf(change: number, threshold: number = THRESHOLD): Verdict {
  if (shown(change) < Math.round(threshold * 1000) / 10) return 'same'
  return change > 0 ? 'faster' : 'slower'
}

export const VERDICT_TEXT: Readonly<Record<Verdict, string>> = { faster: '快', same: '分不出', slower: '慢' }

/** 几个正数的几何平均：先取对数平均，再取指数。 */
export function geomean(values: readonly number[]): number {
  if (!values.length) throw new Error('几何平均至少要一个数')
  if (values.some((v) => !(v > 0))) throw new Error('几何平均只能算正数')
  return Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length)
}

// ── 跨形状：一张「几种写法 × 几个形状」的表 ────────────────────────────────

/** 一个形状：图里系列的名字（大矩阵、小矩阵……）和它的尺寸。 */
export interface Shape {
  name: string
  note: string
}

/** 一张表在档案里的位置和读法。 */
export interface TableSource {
  id: string
  /** 关卡 id：正文和浏览器里的关卡编号从大纲取。 */
  stage: string
  route: Route
  /** 实验档案馆的条目 id。 */
  entry: string
  /** 单元的说明（档案里 cells[].title），表和图都在这个单元里。 */
  cell: string
  /** 这张表比的是哪几样，一句话。 */
  about: string
  shapes: Shape[]
}

/** 档案里读出来的一张表。 */
export interface ShapeTable extends TableSource {
  /** 基线的名字：图的纵轴写「相对 copy」就是 copy。 */
  baseline: string
  /** 几种写法，按档案里的顺序。 */
  ways: string[]
  /** baseMs[s]：第 s 个形状上基线的中位数（ms）。 */
  baseMs: number[]
  /** ms[s][w]：第 s 个形状上第 w 种写法的中位数（ms）。 */
  ms: number[][]
}

/** 第 s 个形状上第 w 种写法的速度：基线的耗时 ÷ 这一行的，越大越快。 */
export function speedOf(t: ShapeTable, s: number, w: number): number {
  return t.baseMs[s] / t.ms[s][w]
}

/** 写法的序号；没有这一种就报错（页面写错了名字，构建时就停下）。 */
export function wayIndex(t: ShapeTable, way: string): number {
  const at = t.ways.indexOf(way)
  if (at < 0) throw new Error(`${t.id} 里没有「${way}」这一种写法：有 ${t.ways.join('、')}`)
  return at
}

/** 第 s 个形状上，从写法 from 换到 to，速度变了多少。 */
export function stepOf(t: ShapeTable, s: number, from: number, to: number): number {
  return changeOf(t.ms[s][from], t.ms[s][to])
}

/** 第 s 个形状上最快的写法。 */
export function winnerOf(t: ShapeTable, s: number): number {
  return t.ms[s].reduce((best, ms, w) => (ms < t.ms[s][best] ? w : best), 0)
}

/** 第 s 个形状上第 w 种写法排第几（1 是最快）。 */
export function rankOf(t: ShapeTable, s: number, w: number): number {
  return t.ms[s].filter((ms) => ms < t.ms[s][w]).length + 1
}

/** 每种写法在几个形状上的速度合成一个数：几何平均。 */
export function geomeanOf(t: ShapeTable, w: number): number {
  return geomean(t.shapes.map((_, s) => speedOf(t, s, w)))
}

/** 每个形状上都和那个形状最快的写法分不出（或者就是它）的写法：几个形状都要用时，交这几种不吃亏。 */
export function safeWaysOf(t: ShapeTable, threshold: number = THRESHOLD): number[] {
  return t.ways.flatMap((_, w) => (
    t.shapes.every((__, s) => verdictOf(stepOf(t, s, winnerOf(t, s), w), threshold) !== 'slower') ? [w] : []
  ))
}

/** 排名翻过来的一对：first 在第 0 个形状上快出门槛，在第 1 个形状上慢出门槛（两个形状的表才有）。 */
export interface Flip {
  /** 在第 0 个形状上快的那一种。 */
  first: number
  /** 在第 1 个形状上快的那一种。 */
  second: number
  /** 两个形状上，second 换成 first 的变化。 */
  changes: [number, number]
}

/** 换了形状、排名翻过来、两边又都差出门槛的几对。差不到门槛的交叉不算：再测一遍可能就没了。 */
export function flipsOf(t: ShapeTable, threshold: number = THRESHOLD): Flip[] {
  if (t.shapes.length !== 2) return []
  const flips: Flip[] = []
  for (let a = 0; a < t.ways.length; a++) {
    for (let b = 0; b < t.ways.length; b++) {
      if (a === b) continue
      const changes: [number, number] = [stepOf(t, 0, b, a), stepOf(t, 1, b, a)]
      if (verdictOf(changes[0], threshold) === 'faster' && verdictOf(changes[1], threshold) === 'slower') {
        flips.push({ first: a, second: b, changes })
      }
    }
  }
  return flips
}

/** 只在形状 on 上挑一次（autotune 的 key 里没有形状），拿去跑形状 use：用的是哪一种、比 use 上最快的那种差多少。 */
export function carryOver(t: ShapeTable, on: number, use: number): { pick: number; best: number; change: number } {
  const pick = winnerOf(t, on)
  const best = winnerOf(t, use)
  return { pick, best, change: stepOf(t, use, best, pick) }
}

// ── 自动调参：一份候选清单，在几种条件下各测一遍 ─────────────────────────────

/** 自动调参的一个例子：几种条件（组数、形状）× 一份候选清单，数是测出来的，越大越快。 */
export interface TuneCase {
  id: string
  stage: string
  route: Route
  entry: string
  /** 浏览器里这个例子的名字。 */
  title: string
  /** 变的是什么：组数、形状。 */
  condition: string
  conditions: string[]
  configs: string[]
  /** values[c][k]：第 c 种条件下第 k 个候选的速度，越大越快。 */
  values: number[][]
  /** 数的单位：GB/s，或者「相对 torch」。 */
  unit: string
  /** 「只挑一次」时 key 是怎么写的。 */
  keyOnce: string
  /** 「每种条件各挑一次」时 key 怎么写。 */
  keyEach: string
}

/** 一次调用：在哪种条件下、用的哪个候选、是不是这次现挑的、比这种条件下最快的慢多少（changeOf 的写法，0 或负数）。 */
export interface TuneStep {
  condition: number
  config: number
  tuned: boolean
  value: number
  best: number
  bestValue: number
  change: number
}

/** 第 c 种条件下最快的候选。 */
export function tuneBest(c: TuneCase, condition: number): number {
  return c.values[condition].reduce((best, v, k) => (v > c.values[condition][best] ? k : best), 0)
}

/**
 * 照 Triton 的 autotune 推一遍（3.8.0 的 autotuner.py：key 里那几个参数的值查缓存，查不到才把候选都测一遍、挑最快的）。
 * 先调用 first 那种条件，再按顺序调用别的。each 为 true 时每种条件的 key 都不一样，各挑一次；为 false 时 key 不变，
 * 只在第一次调用时挑，后面都用缓存里那一个。挑的时候按这份表里测出的数挑：真跑的 autotune 会自己再测一遍。
 */
export function tunePlan(c: TuneCase, { each, first }: { each: boolean; first: number }): TuneStep[] {
  const order = [first, ...c.conditions.map((_, i) => i).filter((i) => i !== first)]
  let cached: number | null = null
  return order.map((condition) => {
    const tuned = each || cached === null
    const config = tuned ? tuneBest(c, condition) : (cached as number)
    if (cached === null) cached = config
    const best = tuneBest(c, condition)
    const value = c.values[condition][config]
    const bestValue = c.values[condition][best]
    // 数越大越快，耗时和它成反比
    return { condition, config, tuned, value, best, bestValue, change: changeOf(1 / bestValue, 1 / value) }
  })
}

/** 2-6 参考运行里真跑的 autotune：key、候选几个、两次调用各挑了什么。 */
export interface AutotuneRun {
  stage: string
  entry: string
  key: string[]
  candidates: number
  picks: { programs: string; config: string }[]
}

// ── 负结果 ────────────────────────────────────────────────────────────────────

/** 2-13 闭环台账的一行（agentlab 的 loop.table() 打印的）。 */
export interface LoopRow {
  no: number
  change: string
  check: string
  gain: string
  noise: string
  wins: string
  accepted: boolean
}

export type NegativeKind = 'wrong' | 'noise' | 'slower' | 'partial'

export const NEGATIVE_KINDS: readonly { value: NegativeKind; label: string }[] = [
  { value: 'wrong', label: '算错了' },
  { value: 'noise', label: '分不出' },
  { value: 'slower', label: '更慢' },
  { value: 'partial', label: '只在一个形状上' },
]

/** 一条负结果，写成台账里的一行：改了什么、和谁比、在哪量的、量到多少、结论、别推广到哪。 */
export interface NegativeRecord {
  id: string
  kind: NegativeKind
  stage: string
  route: Route | 'shared'
  entry: string
  change: string
  against: string
  where: string
  measured: string
  verdict: string
  boundary: string
}

// ── 构建时挑好的全部数 ──────────────────────────────────────────────────────

/** 同一个实现在一次参考运行的几张 hg.compare 表里各测了一遍（3-9 挑战的几张表都有 SDPA 和 naive）：每张表的中位数。 */
export interface Repeat {
  entry: string
  route: Route
  name: string
  ms: number[]
}

/** 几次测量里最慢的比最快的多用几成时间。 */
export function spreadOf(ms: readonly number[]): number {
  return Math.max(...ms) / Math.min(...ms) - 1
}

export interface Evidence {
  tables: ShapeTable[]
  repeats: Repeat[]
  tune: TuneCase[]
  autotune: AutotuneRun
  loop: { entry: string; cell: string; rows: LoopRow[] }
  negatives: NegativeRecord[]
}

/** 按 id 找一张表；没有就报错。 */
export function tableById(e: Pick<Evidence, 'tables'>, id: string): ShapeTable {
  const found = e.tables.find((t) => t.id === id)
  if (!found) throw new Error(`档案里没挑出 ${id} 这张表`)
  return found
}

/** 两个形状的表：跨形状浏览器只放这几张。 */
export function twoShapeTables(e: Pick<Evidence, 'tables'>): ShapeTable[] {
  return e.tables.filter((t) => t.shapes.length === 2)
}

/**
 * 试炼场 Boss 从实验档案馆里挑数（构建时和单测用；页面和 scenes 只拿 reference.data.ts 挑好的 Reference）。
 *
 * 这一关的参考记录（STAGE_ENTRIES）：两条路线的参考解在 RX 9070 XT 上各「Restart & Run All」一遍（你的版本只读一遍 x，团队回放
 * 录好的输出，验证都在这张卡上做），末尾接练习 2、练习 3 和两个「附：」单元。这里读：
 * - 动手「前向的时间花在哪」：boss.profile 打印的表（每一处的 kernel 数、GPU 毫秒数）、一共多少毫秒、算屋顶用的峰值；附的单元
 *   里每一处启动了哪些 kernel，hg.sdpa 不指定后端时挑哪个。两条路线跑的是同一个模型、同样的 PyTorch 算子，探索一读 HIP 那一条
 *   （PROFILE_ROUTE）；
 * - 动手「计数器作证」：task.evidence() 的表（每个实现每次调用的 kernel 数、wave 数，两个读字节的计数器读没读出来）；
 * - 动手「先换一版进模型」：换上起点的前向 A/B，拿条目里的原始样本（ab_model、ab_again、ab_start）照 _paired_stats 现算；
 * - 挑战：团队每个方向的验证（同 3-11 的 parseVerifies），报告交成绩的数（凭证）。
 * 档案里找不到要的单元、表或者行时直接报错：构建停下（reference.data.ts），单测也会指出是哪一条。
 */
import type { ArchiveCell, ArchiveEntry } from '../../course/labArchive.ts'
import { textOf } from '../experiment-method/archive.ts'
import { parseVerifies, type PairRef } from '../multi-agent/reference.ts'
import { ROUTES, SITES, SITE_INFO, abStats, type ABStats, type Route, type Site } from './boss.ts'

export const STAGE_ENTRIES: Readonly<Record<Route, string>> = {
  hip: 'trial-boss/hip-rx-9070-xt-2026-12-23',
  triton: 'trial-boss/triton-rx-9070-xt-2026-12-23',
}
/** 探索一读哪条路线的 profile：两条路线前向里跑的是同样的 PyTorch 算子。 */
export const PROFILE_ROUTE: Route = 'hip'

/** 要读的单元按代码的开头认（代码同 Notebook 的源文件；附的两个单元是参考运行末尾接的）。 */
const CODE = {
  profile: 'net, h = boss.model()',
  evidence: 'ev = task.evidence()',
  team: 'team = task.team(mine)',
  names: 'for row in prof.data["sites"]:',
  sdpa: 'q = torch.randn(16, 8, 1024, 128',
} as const

/** 计数器表里的实现（task.evidence() 打印的标签）。 */
const IMPL_LABELS = { model: '模型里的写法（照公式的 6 个算子）', torch: 'torch 的融合版（F.rms_norm）' } as const
export type CounterImpl = keyof typeof IMPL_LABELS

export interface MeasuredSite {
  site: Site
  /** 一次前向启动几个 kernel。 */
  kernels: number
  /** GPU 上一共多少毫秒（表里留 4 位有效数字）。 */
  ms: number
  /** 启动的 kernel（短名 × 一次前向里的个数），附的单元打印的。 */
  names: string[]
}

export interface MeasuredProfile {
  /** 按表的顺序：GPU 毫秒数从多到少。 */
  sites: MeasuredSite[]
  /** 一次前向 GPU 上一共多少毫秒、从开始到算完多少毫秒（记 5 遍，取 GPU 时间排在中间的一遍）。 */
  gpuMs: number
  spanMs: number
  /** 算屋顶用的峰值：这次运行开跑前 hg.peak() 测的。 */
  peak: { gbps: number; tflops: number }
  /** 3-9 的 hg.sdpa：同样形状的 q、k、v（FP32），不指定后端时 PyTorch 挑哪个。 */
  sdpaDefault: string
}

/** 一个计数器读没读出来：读出数（text 是表里那一格）、读出 0（没测到）、输出里没有（没读出来）。 */
export type CounterCell = { status: 'read'; text: string } | { status: 'zero' } | { status: 'missing' }

export interface CounterReading {
  kernels: number
  waves: number
  fetch: CounterCell
  write: CounterCell
}

export interface RouteReference {
  id: string
  /** 动手里换上起点的前向 A/B（照 _paired_stats 用原始样本现算）。 */
  startAB: Pick<ABStats, 'gain' | 'noise' | 'verdict'>
  /** 团队每个方向的验证：方向的 key → 配对改进、噪声带、候选快的对数、收没收下。 */
  team: Record<string, PairRef>
  /** 报告交成绩的数（凭证的 metrics）。 */
  metrics: Readonly<Record<string, number>>
  /** 凭证里的校验：两版各七种形状加换进模型。 */
  checks: { passed: number; total: number }
}

export interface Reference {
  entries: Readonly<Record<Route, string>>
  profileRoute: Route
  profile: MeasuredProfile
  /** 动手里 task.evidence() 读的（PROFILE_ROUTE 那一条）：模型的写法、torch 的融合版。 */
  counters: Record<CounterImpl, CounterReading>
  routes: Record<Route, RouteReference>
}

function match(text: string, pattern: RegExp, what: string): RegExpExecArray {
  const m = pattern.exec(text)
  if (!m) throw new Error(`没找到${what}`)
  return m
}

/** 代码以 code 开头的那个单元；没有或者不止一个就报错。 */
function cellWith(entry: ArchiveEntry, id: string, code: string): ArchiveCell {
  const found = entry.cells.filter((c) => (c.code ?? '').startsWith(code))
  if (found.length !== 1) throw new Error(`档案条目 ${id} 里代码以「${code}」开头的单元有 ${found.length} 个，要正好 1 个`)
  return found[0]
}

/** 对齐的表里的一行：列之间至少隔两个空格（lab._aligned），一格里可以有一个空格（「5.37 GB」）。 */
function columns(line: string): string[] {
  return line.trim().split(/\s{2,}/)
}

/** boss.profile 打印的表：每一处一行，「位置」一列同 trialboss.SITES 的名字。 */
export function parseProfile(text: string, names: string, sdpa: string, where: string): MeasuredProfile {
  const total = match(text, /GPU 上 \d+ 个 kernel，一共 ([\d.]+) ms；从开始到算完 ([\d.]+) ms/, `${where} 里 profile 的总耗时`)
  const peak = match(text, /带宽 ([\d.]+) GB\/s、算力 ([\d.]+) TFLOPS/, `${where} 里算屋顶用的峰值`)
  const lines = text.split('\n')
  const head = lines.findIndex((l) => l.startsWith('位置') && l.includes('前向最多快'))
  if (head < 0) throw new Error(`${where} 里没找到 profile 的表头`)
  const rows = lines.slice(head + 1, head + 1 + SITES.length).map(columns)
  const sites = rows.map((cells) => {
    const site = SITES.find((s) => SITE_INFO[s].label === cells[0])
    if (!site || cells.length !== 11) throw new Error(`${where} 里 profile 的这一行读不懂：${cells.join(' | ')}`)
    const line = names.split('\n').find((l) => l.startsWith(`${SITE_INFO[site].label}：`))
    if (!line) throw new Error(`${where} 附的 kernel 名里没有${SITE_INFO[site].short}`)
    return { site, kernels: Number(cells[2]), ms: Number(cells[3]), names: line.slice(SITE_INFO[site].label.length + 1).split('、') }
  })
  if (new Set(sites.map((s) => s.site)).size !== SITES.length) throw new Error(`${where} 里 profile 的五处不全`)
  const backend = match(sdpa, /不指定后端时默认挑：(\w+)/, `${where} 里 hg.sdpa 默认挑的后端`)
  return {
    sites, gpuMs: Number(total[1]), spanMs: Number(total[2]),
    peak: { gbps: Number(peak[1]), tflops: Number(peak[2]) }, sdpaDefault: backend[1],
  }
}

function counterCell(text: string): CounterCell {
  if (text === '没读出来') return { status: 'missing' }
  if (text.startsWith('0：')) return { status: 'zero' }
  return { status: 'read', text }
}

/** task.evidence() 打印的表：每个实现一行，每次调用的 kernel 数、wave 数、从显存读进来、写回显存、读写 ÷ 最少。 */
export function parseCounters(text: string, where: string): Record<CounterImpl, CounterReading> {
  const lines = text.split('\n').map((l) => l.trim())
  const read = (impl: CounterImpl): CounterReading => {
    const cells = lines.filter((l) => l.startsWith(IMPL_LABELS[impl])).map(columns)
    if (cells.length !== 1 || cells[0].length !== 6) throw new Error(`${where} 的计数器表里${IMPL_LABELS[impl]}那一行要正好一行、六列`)
    const [, kernels, waves, fetch, write] = cells[0]
    return { kernels: Number(kernels), waves: Number(waves), fetch: counterCell(fetch), write: counterCell(write) }
  }
  return { model: read('model'), torch: read('torch') }
}

export function routeReference(route: Route, entry: ArchiveEntry): RouteReference {
  const id = STAGE_ENTRIES[route]
  const samples = (label: string) => {
    const found = entry.samples.find((s) => s.label === label)
    if (!found) throw new Error(`${id} 里没有 ${label} 那组样本`)
    return found.ms
  }
  const { gain, noise, verdict } = abStats({ model: samples('ab_model'), again: samples('ab_again'), swapped: samples('ab_start') })
  const team = parseVerifies(textOf(cellWith(entry, id, CODE.team)))
  if (!Object.keys(team).length) throw new Error(`${id} 里没找到团队的验证`)
  const { checks, metrics } = entry.credential
  return { id, startAB: { gain, noise, verdict }, team, metrics, checks: { ...checks } }
}

/** 从档案的全部条目里挑出这一关要的数；缺了哪一样就报错。 */
export function buildReference(entries: readonly { id: string; entry: ArchiveEntry }[]): Reference {
  const byId = new Map(entries.map((e) => [e.id, e.entry]))
  const get = (route: Route) => {
    const entry = byId.get(STAGE_ENTRIES[route])
    if (!entry) throw new Error(`实验档案馆里没有 ${STAGE_ENTRIES[route]}`)
    return entry
  }
  const id = STAGE_ENTRIES[PROFILE_ROUTE]
  const main = get(PROFILE_ROUTE)
  const profile = parseProfile(textOf(cellWith(main, id, CODE.profile)), textOf(cellWith(main, id, CODE.names)),
    textOf(cellWith(main, id, CODE.sdpa)), id)
  return {
    entries: STAGE_ENTRIES,
    profileRoute: PROFILE_ROUTE,
    profile,
    counters: parseCounters(textOf(cellWith(main, id, CODE.evidence)), id),
    routes: Object.fromEntries(ROUTES.map((route) => [route, routeReference(route, get(route))])) as Record<Route, RouteReference>,
  }
}

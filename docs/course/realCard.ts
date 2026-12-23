/**
 * 没有实验室 Notebook 的页面用的真卡数据：从 real-card.json 挑出正文要写的数（纯函数，单测在 scripts/tests/real-card.test.mjs）。
 * 数据由 scripts/course/real-card-samples.py 在真卡上测；每个数是各次运行中位数的中位数。缺了哪一项就报错，构建停下。
 */
import { LAB_BRANCH, LAB_REPO } from './lab.ts'

export interface RealSeries {
  group: string
  name: string
  runs: number[][]
  [key: string]: unknown
}

export interface RealCardFile {
  date: string
  environment: { device: string, rocm: string }
  driver: { max_waves_per_simd: number, caches: { level: number, kb: number, line_bytes: number }[] }
  series: RealSeries[]
}

export function median(values: readonly number[]): number {
  if (!values.length) throw new Error('没有样本')
  const v = [...values].sort((a, b) => a - b)
  const mid = v.length >> 1
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2
}

/** 留三位有效数字。 */
export function short(value: number): number {
  return Number(value.toPrecision(3))
}

/** 挑出一组里符合条件的几条，取各次运行中位数的中位数（毫秒）。 */
export function pick(file: RealCardFile, group: string, name: string, where: Record<string, unknown> = {}): number {
  const found = file.series.filter((s) => s.group === group && s.name === name && Object.entries(where).every(([k, v]) => s[k] === v))
  if (!found.length) throw new Error(`real-card.json 里没有 ${group} / ${name} ${JSON.stringify(where)}`)
  return median(found.flatMap((s) => s.runs.map(median)))
}

const BIG = 1 << 24

export function buildRealCard(file: RealCardFile) {
  const ms = (group: string, name: string, where?: Record<string, unknown>) => pick(file, group, name, where)
  const hop = (name: string, where?: Record<string, unknown>) => {
    const s = file.series.find((x) => x.name === name && x.hops !== undefined && Object.entries(where ?? {}).every(([k, v]) => x[k] === v))
    if (!s) throw new Error(`real-card.json 里没有 ${name} ${JSON.stringify(where)}`)
    return (pick(file, s.group, name, where) * 1e6) / Number(s.hops)
  }
  const first = (name: string, at: number) => {
    const s = file.series.find((x) => x.group === 'first' && x.name === name)
    if (!s) throw new Error(`real-card.json 里没有 first / ${name}`)
    return median(s.runs.map((r) => r[at]))
  }
  const line = (level: number, kb: number) => {
    const c = file.driver.caches.find((x) => x.level === level && x.kb === kb && (level !== 1 || x.line_bytes === 128))
    if (!c) throw new Error(`real-card.json 里没有第 ${level} 级 ${kb} KB 的缓存`)
    return c.line_bytes
  }
  const flip = (rows: number, cols: number, before: string) => ({
    a: short(ms('transpose', 'along_a', { rows, cols, before })), b: short(ms('transpose', 'along_b', { rows, cols, before })),
  })
  const scan = (name: string, block: number) => ms('scan', name, { block, grid: 1 })
  // 一次前缀和（64 个线程、6 轮）多等 6 次，做了 reps 遍
  const reps = Number(file.series.find((s) => s.group === 'scan' && s.name === 'after')?.reps)
  const wrong = file.series.find((s) => s.group === 'scan' && s.name === 'before_only' && s.block === 64)
  const tune = file.series.filter((s) => s.group === 'agent').map((s) => ({ n: s.n, block: s.block, stride: s.stride as number, ms: median(s.runs.map(median)) }))
  const spread = (n: number, keep: (stride: number) => boolean) => {
    const v = tune.filter((t) => t.n === n && keep(t.stride)).map((t) => t.ms)
    return { min: short(Math.min(...v)), max: short(Math.max(...v)) }
  }
  const small = file.series.filter((s) => s.group === 'boss' && Number(s.n) < 1000).map((s) => median(s.runs.map(median)) * 1000)
  const memory = (kb: number) => short(hop('memory', { kb }))
  return {
    where: `${file.environment.device.replace(/^AMD Radeon /, '')}、ROCm ${file.environment.rocm}，${file.date} 实测`,
    href: `${LAB_REPO}/blob/${LAB_BRANCH}/docs/course/real-card.json`,
    waveSlots: file.driver.max_waves_per_simd,
    line: { l0: line(1, 32), l2: line(2, 8192), infinity: line(3, 65536) },
    /** 一个线程顺着链一步一步读，每步多少 ns。 */
    ns: { fma: short(hop('fma')), lds: short(hop('lds')), l0: memory(16), l2: memory(512), l2Far: memory(6144), infinity: memory(32768), vram: memory(524288) },
    /** 在 L2 里隔 64、128 字节读一个，每步多少 ns。 */
    step: { s32: short(hop('in_l2', { stride: 32 })), s64: short(hop('in_l2', { stride: 64 })), s128: short(hop('in_l2', { stride: 128 })) },
    launch: {
      callUs: short(ms('launch', 'add1024_call') * 1000), roundTripUs: short(ms('launch', 'add1024_round_trip') * 1000),
      firstMs: short(first('round_trip', 0)), firstCallMs: short(first('call', 0)),
      addMs: short(ms('launch', 'add_2^24')), gbps: Math.round((12 * BIG) / ms('launch', 'add_2^24') / 1e6),
    },
    hist: Object.fromEntries(['random', 'two_levels'].map((data) => [data, {
      direct: short(ms('hist', 'direct', { data })), all: short(ms('hist', 'merge_all', { data })), some: short(ms('hist', 'merge_some', { data })),
    }])) as Record<'random' | 'two_levels', { direct: number, all: number, some: number }>,
    scan: {
      afterUs: short((scan('after', 64) / reps) * 1000), bothUs: short((scan('both', 64) / reps) * 1000),
      waitNs: Math.round(((scan('both', 64) - scan('after', 64)) / reps / 6) * 1e6),
      groups: Number(wrong?.groups) * (wrong?.wrong_groups as number[]).length, wrong: (wrong?.wrong_groups as number[]).reduce((a, b) => a + b, 0),
    },
    transpose: Object.fromEntries((['memory', 'alu'] as const).map((before) => [before, {
      flat: flip(9, 1 << 20, before), square: flip(4000, 4000, before), power: flip(4096, 4096, before), tall: flip(1 << 20, 9, before),
    }])) as Record<'memory' | 'alu', Record<'flat' | 'square' | 'power' | 'tall', { a: number, b: number }>>,
    agent: { smallUs: { min: short(spread(1000, () => true).min * 1000), max: short(spread(1000, () => true).max * 1000) }, big: spread(BIG, (s) => s < 8), big8: spread(BIG, (s) => s === 8) },
    boss: {
      smallUs: short(median(small)),
      oob: { before: short(ms('boss', 'oob_before', { n: BIG - 1 })), after: short(ms('boss', 'oob_after', { n: BIG - 1 })) },
      fork: { before: short(ms('boss', 'fork_before', { n: BIG })), after: short(ms('boss', 'fork_after', { n: BIG })) },
      heavy: { before: short(ms('boss', 'heavy_before')), after: short(ms('boss', 'heavy_after')) },
      stride: { before: short(ms('boss', 'stride_before', { n: BIG })), after: short(ms('boss', 'stride_after', { n: BIG })) },
    },
    spmv: Object.fromEntries((['memory', 'alu'] as const).map((before) => [before, {
      near: short(ms('spmv', 'near', { before })), random: short(ms('spmv', 'random', { before })),
    }])) as Record<'memory' | 'alu', { near: number, random: number }>,
  }
}

export type RealCard = ReturnType<typeof buildRealCard>

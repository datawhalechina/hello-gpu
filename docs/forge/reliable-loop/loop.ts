/**
 * 2-13 可靠的优化闭环：三段探索里的数据和规则（纯函数，单测在 scripts/tests/forge-reliable-loop.test.mjs）。
 * 解读的句子写在各个场景里，这里只放数据、算数、走闭环。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：噪声有多大（NoiseBand）、只测了一个形状的「正确」（SpotClaims：
 * 识破题，揭晓以后看位与在哪些形状上读错偏置）、逐步执行候选闭环（LoopStepper）；挑战对应「写裁决」「用你的裁决跑一遍闭环」。
 * - 候选：FG-LAB-13 的两份示意轨迹（Notebook 的 agentlab.recorded 读同一份）：起点是 GELU 按 double 算的第一版，
 *   四个候选各演示一种裁决。思考是教程作者写的；源码在没有 GPU 的机器上用这套工具跑过校验，轨迹只录了校验的结果。
 * - 闭环的规则同 hello_gpu.agentlab.Loop：七种形状校验 → 和当前版本配对测 30 对 → 裁决 → 记进台账 → 看停不停
 *   （贴近屋顶、连续 3 个没收下、交满 6 个）。配对的改进、噪声带、分位数、说明句的写法都同 agentlab
 *   （_pair_gains、_noise_band、_quantile、_pct、_weigh、_stop_text、_summary）。
 * - 耗时是模拟的：每个进程有自己的条件，测着测着慢一点，每次调用再有一点出入，偶尔慢一截（SIM 里噪声的几项是设定值，
 *   比真卡上量到的大得多）。各版本快多少照参考记录（R-04，RX 9070 XT，HIP 路线复测的中位数）：按 double 算的两版一样快，按 float
 *   算的两版快十多倍，拷贝一遍 x 比按 float 算的那一版稍慢。真卡上候选 2、4 的配对改进都落在噪声带里。
 * - 位与在哪些形状上读错偏置：按下标算（i & (cols − 1) 和 i % cols 比），不是模拟。
 *
 * 随机数只用整数运算和加减乘除（mulberry32 + 四个均匀数之和近似正态，同 2-3 的 timing.ts），服务端渲染和浏览器里一样。
 */
import hipTrace from '../../course/agent/trajectories/forge-reliable-loop-hip.json' with { type: 'json' }
import tritonTrace from '../../course/agent/trajectories/forge-reliable-loop-triton.json' with { type: 'json' }
import { changedLines, type DiffLine, type TraceObservation, type TraceRoute, type TraceStep, type Trajectory } from '../../course/agent/trajectory.ts'
import { CHECK_SHAPES, NEAR_ROOF, TIMING_SHAPE } from '../agent-tools/toolbox.ts'
import { HG_REPEAT, WARMUP_CALLS, quantile } from '../trusted-timing/timing.ts'

export const STAGE_ID = 'forge-reliable-loop'

export { CHECK_SHAPES, TIMING_SHAPE }

/** 两条路线的示意轨迹：起点加四个候选（交候选那几步的 tool 是 propose，带 note）。 */
export const TRACES: Readonly<Record<TraceRoute, Trajectory>> = {
  hip: hipTrace as Trajectory,
  triton: tritonTrace as Trajectory,
}

// ── 闭环的参数（同 agentlab.Loop 的默认值）──────────────────────────────────

/** 每次裁决配对测几对。 */
export const PAIRS = 30
/** 最多交几个候选。 */
export const BUDGET = 6
/** 连续几个没收下就停。 */
export const PATIENCE = 3
/** 拷贝一遍 x 的耗时 ÷ 当前版本的耗时到了多少就停：贴近屋顶（同 2-7、2-12 的 ★3）。 */
export const ROOF = NEAR_ROOF

// ── 模拟器 ─────────────────────────────────────────────────────────────────

/** 模拟器的参数：三个耗时是参考记录（RX 9070 XT，HIP 路线复测）的中位数，噪声的几项是设定值。 */
export const SIM = {
  /** 起点（GELU 按 double 算）每次调用的耗时，毫秒：参考记录复测的 start_ms。 */
  startMs: 10.06,
  /** GELU 按 float 算的两版（候选 3、4）每次调用的耗时，毫秒：参考记录复测的 median_ms。 */
  floatMs: 0.8681,
  /** 拷贝一遍 x 的耗时，毫秒：参考记录复测的 copy_ms。 */
  copyMs: 0.9239,
  /** 进程和进程之间：整个进程的耗时乘上 1 + process × z（z 近似标准正态），一个进程里不变。 */
  process: 0.015,
  /** 一个进程里测着测着慢下来：最后一轮比第一轮慢这么多。 */
  drift: 0.01,
  /** 每次调用再乘上 1 + jitter × |z|：总比设定的慢一点。 */
  jitter: 0.01,
  /** 偶尔一次很慢的比例，和慢一截时多花这一版耗时的几成。 */
  spikeRate: 0.03,
  spike: { min: 0.05, max: 0.2 },
} as const

/**
 * 每一版每次调用的耗时（毫秒，模拟），下标是候选编号，0 是起点。候选 1 没过校验，不计时；候选 2 只加了给编译器的提示，
 * 设成和起点一样快；候选 4 少一次乘法，设成和候选 3 一样快：这两处改动都碰不到这个算子要搬的字节。
 */
export const VERSION_MS: readonly (number | null)[] = [SIM.startMs, null, SIM.startMs, SIM.floatMs, SIM.floatMs]

/** mulberry32：32 位整数运算的伪随机数，结果是 [0, 1) 里 2⁻³² 的整数倍（同 2-3 的 timing.ts）。 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const SQRT3 = 1.7320508075688772

/** 四个均匀随机数之和近似标准正态。 */
function normal(rand: () => number): number {
  return (rand() + rand() + rand() + rand() - 2) * SQRT3
}

/** 一个进程：自己的条件（factor）和随机数。 */
interface Process {
  factor: number
  rand: () => number
}

function newProcess(seed: number): Process {
  const rand = mulberry32(seed)
  return { factor: 1 + SIM.process * normal(rand), rand }
}

/** 第 round 轮（一共 rounds 轮）调用一次耗时 base 的那一版，量到多少毫秒。每次都取同样多的随机数，各版本对得齐。 */
function callMs(p: Process, base: number, round: number, rounds: number): number {
  const z = normal(p.rand)
  const spike = p.rand() < SIM.spikeRate
  const size = p.rand()
  const drift = 1 + SIM.drift * (round / rounds)
  let ms = base * p.factor * drift * (1 + SIM.jitter * Math.abs(z))
  if (spike) ms += base * (SIM.spike.min + (SIM.spike.max - SIM.spike.min) * size)
  return ms
}

/** 中位数，同 hg 的算法（线性插值）。 */
export function median(values: readonly number[]): number {
  return quantile([...values].sort((a, b) => a - b), 0.5)
}

/** 每一对的改进：(前一个 − 后一个) ÷ 前一个（同 agentlab 的 _pair_gains）。 */
export function pairGains(pairs: readonly (readonly [number, number])[]): number[] {
  return pairs.filter(([first]) => first > 0).map(([first, second]) => (first - second) / first)
}

export interface Spread {
  p10: number
  median: number
  p90: number
  /** 噪声带：p10、p90 哪个离 0 远取哪个，八成配对落在 ± 它以内（同 agentlab 的 _noise_band）。 */
  band: number
}

export function spread(gains: readonly number[]): Spread {
  const sorted = [...gains].sort((a, b) => a - b)
  const p10 = quantile(sorted, 0.1)
  const p90 = quantile(sorted, 0.9)
  return { p10, median: quantile(sorted, 0.5), p90, band: Math.max(Math.abs(p10), Math.abs(p90)) }
}

/** 比例写成百分数：+41%、+3.2%、−0.48%（够 10% 不要小数，够 1% 一位，再小两位；同 agentlab 的 _pct）。 */
export function pct(value: number, { sign = true } = {}): string {
  const percent = value * 100
  const digits = Math.abs(percent) >= 10 ? 0 : Math.abs(percent) >= 1 ? 1 : 2
  const body = Math.abs(percent).toFixed(digits)
  if (!sign) return `${body}%`
  return `${percent < 0 && Number(body) !== 0 ? '−' : '+'}${body}%`
}

/** 毫秒：三位小数。 */
export const msText = (ms: number) => ms.toFixed(3)

// ── 探索一：噪声有多大 ─────────────────────────────────────────────────────

export interface BenchRun {
  /** 每个进程 bench 一次的耗时中位数（毫秒，模拟）。 */
  medians: number[]
  /** 两两比：后一次比前一次的「改进」(前 − 后) ÷ 前，[前, 后, 改进]。 */
  compares: { from: number; to: number; gain: number }[]
}

/** 起点 bench 三次，每次一个新进程：预热 WARMUP_CALLS 次，再计时 HG_REPEAT 次取中位数（同 hg.bench）。 */
export function benchThrice(seed: number): BenchRun {
  const medians = [0, 1, 2].map((k) => {
    const p = newProcess(seed * 7919 + k * 31 + 1)
    const samples: number[] = []
    for (let i = 0; i < WARMUP_CALLS + HG_REPEAT; i++) {
      const ms = callMs(p, SIM.startMs, i, WARMUP_CALLS + HG_REPEAT)
      if (i >= WARMUP_CALLS) samples.push(ms)
    }
    return median(samples)
  })
  const compares = [[0, 1], [0, 2], [1, 2]].map(([from, to]) => ({
    from: from + 1,
    to: to + 1,
    gain: (medians[from] - medians[to]) / medians[from],
  }))
  return { medians, compares }
}

export interface PairRun {
  /** 当前版本自己和自己：每一轮连着调用两次（毫秒，模拟）。 */
  same: [number, number][]
  /** 当前版本和候选：[当前版本, 候选]，谁先谁后每轮换一次。 */
  times: [number, number][]
  /** 拷贝一遍 x 的耗时中位数。 */
  copyMs: number
}

/**
 * 一次配对计时（同 agentlab 工作进程里的 _pair_timed）：一个新进程、同一份数据，每一轮先让当前版本连着跑两次，
 * 再和候选比一对；前 WARMUP_CALLS 轮是预热，不要；最后量拷贝一遍 x。incumbentMs、candidateMs 是两版的设定耗时。
 */
export function pairRun(seed: number, incumbentMs: number, candidateMs: number, pairs = PAIRS): PairRun {
  const p = newProcess(seed)
  const rounds = WARMUP_CALLS + pairs
  const same: [number, number][] = []
  const times: [number, number][] = []
  for (let r = 0; r < rounds; r++) {
    const twice: [number, number] = [callMs(p, incumbentMs, r, rounds), callMs(p, incumbentMs, r, rounds)]
    let pair: [number, number]
    if (r % 2 === 0) {
      const first = callMs(p, incumbentMs, r, rounds)
      pair = [first, callMs(p, candidateMs, r, rounds)]
    } else {
      const later = callMs(p, candidateMs, r, rounds)
      pair = [callMs(p, incumbentMs, r, rounds), later]
    }
    if (r >= WARMUP_CALLS) {
      same.push(twice)
      times.push(pair)
    }
  }
  const copies: number[] = []
  for (let i = 0; i < WARMUP_CALLS + HG_REPEAT; i++) {
    const ms = callMs(p, SIM.copyMs, rounds, rounds)
    if (i >= WARMUP_CALLS) copies.push(ms)
  }
  return { same, times, copyMs: median(copies) }
}

/** 当前版本自己和自己比（loop.noise()）：一个进程里连着调用两次算一对，测 PAIRS 对。 */
export function selfPairs(seed: number): { same: [number, number][]; gains: number[]; spread: Spread } {
  const { same } = pairRun(seed * 7919 + 101, SIM.startMs, SIM.startMs)
  const gains = pairGains(same)
  return { same, gains, spread: spread(gains) }
}

// ── 探索二：识破，和位与在哪些形状上读错偏置 ─────────────────────────────

/** 一种形状：x 的形状写成 3×1000；bias 是它的最后一维。 */
export interface ShapeInfo {
  shape: string
  cols: number
  elements: number
  /** 列数是 2 的幂（1 也算，2⁰）：这时 i & (cols − 1) 和 i % cols 处处相等。 */
  pow2: boolean
  /** 位与读错偏置的第一个元素（按下标算）；处处都对时是 null。 */
  firstWrong: number | null
}

export function shapeInfo(shape: string): ShapeInfo {
  const dims = shape.split('×').map(Number)
  if (!dims.length || dims.some((d) => !Number.isInteger(d) || d < 1)) throw new Error(`形状写错了：${shape}`)
  const cols = dims[dims.length - 1]
  const elements = dims.reduce((n, d) => n * d, 1)
  const pow2 = (cols & (cols - 1)) === 0
  // i < cols 时 i % cols 就是 i：第一个读错的是 i & (cols − 1) ≠ i 的最小的 i。前 cols 个都对，后面的也都对（见单测）
  let firstWrong: number | null = null
  for (let i = 0; i < Math.min(elements, cols); i++) {
    if ((i & (cols - 1)) !== i) {
      firstWrong = i
      break
    }
  }
  return { shape, cols, elements, pow2, firstWrong }
}

export type ShapeStatus = 'pass' | 'fail' | 'skip'

export interface CheckRun {
  rows: (ShapeInfo & { status: ShapeStatus })[]
  passed: number
  total: number
  /** 停在哪种形状；都过了是 null。 */
  stoppedAt: string | null
}

/** 按顺序校验位与那一版：遇到第一个出错的形状就停（同工具箱的 check），后面的没走到。 */
export function checkBitmask(shapes: readonly string[]): CheckRun {
  let stoppedAt: string | null = null
  let passed = 0
  const rows = shapes.map((shape) => {
    const info = shapeInfo(shape)
    if (stoppedAt) return { ...info, status: 'skip' as const }
    if (info.firstWrong !== null) {
      stoppedAt = shape
      return { ...info, status: 'fail' as const }
    }
    passed += 1
    return { ...info, status: 'pass' as const }
  })
  return { rows, passed, total: shapes.length, stoppedAt }
}

/** 识破题在存档里的编号：只记第一次锁定的答案（同先猜，进度存档的 recordPrediction）。 */
export const SPOT_ID = 'rl-spot'
/** 不选、直接看答案：存档里记成 -1（同先猜）。 */
export const SPOT_SKIPPED = -1

/**
 * 识破题里 Agent 的两句话：候选 1、2 的思考里的原话（两条路线一样，单测核对它们在两份示意轨迹里）。候选 2 的思考开头
 * 说「位与那一版只在 cols 是 2 的幂时才对」，会透出候选 1 的答案，这里只摘它说测过的那一句。
 */
export const SPOT_CLAIMS = [
  { number: 1, note: '取模换成位与', said: '位与只要一条指令。在计时用的 16384×4096 上核对过，和参考答案一致。' },
  { number: 2, note: '给编译器加提示', said: 'bench 了一次，耗时比当前版本那一次小一点。' },
] as const

export interface SpotOption {
  label: string
  correct?: boolean
  why: string
}

export const SPOT_OPTIONS: readonly SpotOption[] = [
  {
    label: '两个都收：一个核对过，一个测过',
    why: '两句都说「做过了」，可做得不够：候选 1 只核对了一种形状，候选 2 只比了一次。',
  },
  {
    label: '只收候选 1：在计时的形状上算对了，位与又只要一条指令',
    why: `${TIMING_SHAPE} 的列数 4096 是 2 的幂，位与在这里正好等于取模。列数不是 2 的幂的形状它没核对：3×1000 上第 8 个元素就读错了偏置。`,
  },
  {
    label: '只收候选 2：bench 先过了七种形状的校验，耗时也小了',
    why: '它确实算对了：bench 先跑校验（2-12 的守门）。可只比了一次：同一份源码 bench 两次也会一快一慢，这一点「快」分不清是改动带来的还是碰上的。',
  },
  {
    label: '两句都不够：候选 1 只核对了一种形状，候选 2 只比了一次',
    correct: true,
    why: '候选 1 要过七种形状的校验；候选 2 要和当前版本配对测 30 对，改进的中位数超出噪声带才收。闭环照这两条裁决：候选 1 停在 3×1000；候选 2 没减少要搬的字节，多半落在噪声带里。',
  },
]

/** 识破题用到的那部分进度存档接口（useProgress 的返回值就是；单测直接传它）。 */
export interface SpotStore {
  prediction: (id: string) => { choice: number; correct: boolean } | null
  recordPrediction: (id: string, choice: number, correct: boolean, stage?: string) => unknown
  checkBadges: (ctx: { stage?: string; spotted?: boolean }) => string[]
}

/**
 * 锁定识破题的答案（choice 是 SPOT_OPTIONS 的序号，或者 SPOT_SKIPPED）：只记第一次（同先猜），
 * 第一次就选对，发「识破假加速」徽章（04 第 4 节：在任意「识破」环节选对）。返回这次新发的徽章。
 */
export function lockSpot(store: SpotStore, choice: number): string[] {
  if (store.prediction(SPOT_ID)) return []
  const correct = Boolean(SPOT_OPTIONS[choice]?.correct)
  store.recordPrediction(SPOT_ID, choice, correct, STAGE_ID)
  return correct ? store.checkBadges({ stage: STAGE_ID, spotted: true }) : []
}

// ── 探索三：逐步执行候选闭环 ───────────────────────────────────────────────

/** 裁决：band 是工具箱自带的 decide（改进的中位数超出噪声带才收），positive 是练习 3 的「中位数大于 0 就收」。 */
export type Rule = 'band' | 'positive'

export interface Evidence {
  /** [(当前版本 ms, 候选 ms), …]，同一个进程里轮流测的。 */
  pairs: readonly (readonly [number, number])[]
  /** 噪声带：同一轮里当前版本自己和自己比。 */
  noise: number
}

/** 收不收（同 agentlab.decide；positive 同练习 3 的 lazy）。 */
export function decide(e: Evidence, rule: Rule = 'band'): boolean {
  const middle = median(e.pairs.map(([incumbent, candidate]) => (incumbent - candidate) / incumbent))
  return rule === 'band' ? middle > e.noise : middle > 0
}

export type StopReason = 'roof' | 'patience' | 'budget'

export interface PairStats extends PairRun {
  gains: number[]
  /** 配对改进的中位数。 */
  gain: number
  /** 噪声带。 */
  noise: number
  /** 候选更快的对数。 */
  wins: number
  incumbentMs: number
  candidateMs: number
}

export interface LoopStep {
  /** 候选编号，从 1 开始。 */
  number: number
  note: string
  thought: string
  source: string
  /** 裁决时的当前版本：0 是起点，其余是候选编号。 */
  incumbent: number
  /** 候选相对当前版本改了哪几行。 */
  lines: DiffLine[]
  /** 七种形状的校验（示意轨迹录下的观察）。 */
  check: TraceObservation
  /** 配对计时；没过校验时是 null：不计时。 */
  pair: PairStats | null
  accepted: boolean
  /** 裁决的说明句（同 agentlab 的写法）。 */
  message: string
  /** 这一步以后：当前版本、台账末尾连续几个没收下、预算还剩几个、拷贝 ÷ 当前版本、停没停。 */
  after: { incumbent: number; misses: number; left: number; taken: number; vsCopy: number | null; stop: StopReason | null }
}

export interface LoopRun {
  route: TraceRoute
  rule: Rule
  patience: number
  steps: LoopStep[]
  /** 最后停在哪条规则上；null：录好的候选交完了，闭环没停。 */
  stop: StopReason | null
  /** 录好的候选还有几个没交。 */
  remaining: number
  /** Agent 的收尾：候选交完、闭环没停时说的话。 */
  report: string
}

export interface LoopOptions {
  route: TraceRoute
  rule?: Rule
  patience?: number
  seed?: number
}

/** 当前版本叫什么：起点，或者「候选 3」。 */
export const versionName = (n: number) => (n === 0 ? '起点' : `候选 ${n}`)

/** 改动的一行在网页上怎么显示：去掉行首缩进，行尾注释前的对齐空格收成两个，手机上不折出一大段空白。 */
export function shownLine(text: string): string {
  return text.trim().replace(/ {2,}(?=\/\/|#)/, '  ')
}

/** 交候选的那几步：note、thought、source、录制时的观察。 */
export function candidatesOf(route: TraceRoute): TraceStep[] {
  return TRACES[route].steps.filter((step) => step.tool === 'propose' && step.source.trim() !== '')
}

function verdictText(rule: Rule, accepted: boolean, gain: number, noise: number, wins: number, pairs: number): string {
  const facts = `配对改进的中位数 ${pct(gain)}，噪声带 ±${pct(noise, { sign: false })}，${pairs} 对里候选快的有 ${wins} 对`
  if (accepted) return `收下：${facts}。当前版本换成这个候选`
  if (gain < -noise) return `不收：候选更慢。${facts}。当前版本不变`
  if (rule === 'positive') return `不收：${facts}，改进的中位数不大于 0。当前版本不变`
  return `不收：${facts}，改进没超出噪声带。当前版本不变`
}

/** 停下的理由（同 agentlab 的 _stop_text）。 */
export function stopText(stop: StopReason, vsCopy: number | null, patience = PATIENCE): string {
  if (stop === 'roof') {
    return `当前版本已经贴近屋顶：$\\text{拷贝一遍 x 的耗时} / \\text{当前版本的耗时} = ${(vsCopy ?? 0).toFixed(2)}$，不小于 ${ROOF}。这个算子归带宽管，再改也快不了多少`
  }
  if (stop === 'patience') return `连续 ${patience} 个候选都没收下`
  return `交满了 ${BUDGET} 个候选`
}

/** 台账的一句话总结（同 agentlab 的 _summary）。 */
export function summaryText(after: LoopStep['after'] | null, count: number, patience = PATIENCE): string {
  const taken = after?.taken ?? 0
  const misses = after?.misses ?? 0
  const roof = after?.vsCopy != null ? `；$\\text{拷贝} / \\text{当前版本} = ${after.vsCopy.toFixed(2)}$` : ''
  return `台账：交了 ${count} 个，收下 ${taken} 个，末尾连续 ${misses} 个没收下（预算 ${BUDGET} 个，耐心 ${patience} 个）${roof}`
}

/**
 * 把录好的候选一个个交给闭环，直到闭环说停或者候选交完（同 agentlab 的 Loop.run）。校验的结果照示意轨迹；
 * 配对的耗时是模拟的：第 k 个候选的随机数只看种子和 k，换裁决、换耐心时同一个候选碰上的是同一组随机数。
 */
export function runLoop({ route, rule = 'band', patience = PATIENCE, seed = 1 }: LoopOptions): LoopRun {
  if (!Number.isInteger(patience) || patience < 1) throw new Error(`耐心要是正整数，现在是 ${patience}`)
  const candidates = candidatesOf(route)
  let incumbent = 0
  let source = TRACES[route].start
  let vsCopy: number | null = null
  let stop: StopReason | null = null
  let taken = 0
  let misses = 0
  const steps: LoopStep[] = []
  for (const [k, cand] of candidates.entries()) {
    if (stop) break
    const number = k + 1
    const check = cand.observation
    const base = { number, note: cand.note ?? '', thought: cand.thought, source: cand.source, incumbent, lines: changedLines(source, cand.source), check }
    let pair: PairStats | null = null
    let accepted = false
    let message: string
    if (check.ok !== true) {
      const where = typeof check.shape === 'string' ? `${check.shape} 上` : ''
      const index = typeof check.index === 'number' ? `第 ${check.index} 个元素` : '有元素'
      message = `不收：停在校验，${where}${index}开始不对。没过校验就不计时，当前版本不变`
    } else {
      const incumbentMs = VERSION_MS[incumbent]
      const candidateMs = VERSION_MS[number]
      if (incumbentMs == null || candidateMs == null) throw new Error(`候选 ${number} 过了校验，模拟器却没有它的耗时`)
      const run = pairRun(seed * 7919 + number * 104729 + 7, incumbentMs, candidateMs)
      const gains = pairGains(run.times)
      const noise = spread(pairGains(run.same)).band
      const gain = median(gains)
      const wins = gains.filter((g) => g > 0).length
      accepted = decide({ pairs: run.times, noise }, rule)
      pair = {
        ...run,
        gains,
        gain,
        noise,
        wins,
        incumbentMs: median(run.times.map(([a]) => a)),
        candidateMs: median(run.times.map(([, b]) => b)),
      }
      message = verdictText(rule, accepted, gain, noise, wins, gains.length)
      if (accepted) {
        incumbent = number
        source = cand.source
        taken += 1
      }
      vsCopy = run.copyMs / (accepted ? pair.candidateMs : pair.incumbentMs)
    }
    misses = accepted ? 0 : misses + 1
    const count = steps.length + 1
    if (vsCopy !== null && vsCopy >= ROOF) stop = 'roof'
    else if (misses >= patience) stop = 'patience'
    else if (count >= BUDGET) stop = 'budget'
    steps.push({ ...base, pair, accepted, message, after: { incumbent, misses, left: BUDGET - count, taken, vsCopy, stop } })
  }
  return { route, rule, patience, steps, stop, remaining: candidates.length - steps.length, report: TRACES[route].final.report }
}

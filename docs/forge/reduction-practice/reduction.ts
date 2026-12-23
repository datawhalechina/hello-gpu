/**
 * 2-8 归约实战：三段探索里的数（纯函数，单测在 scripts/tests/forge-reduction-practice.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：抢同一个地址、先在组里合起来、每组只交一个数。
 * - 抢同一个地址（SameAddress）：8 个线程把 3、1、7、0、4、1、6、2（旧版第 9 章 9.1 的例子，和是 24）加到同一个 out[0]。
 *   普通加分三步：大家都读到 0，各加各的，再一起写回，只留下一个（留下谁的不一定，场景画成最后一个，示意）。
 *   原子加把读、加、写一次做完；同一个地址上的原子操作按不定的先后一个接一个做（HIP 文档 Atomic functions），
 *   场景一步做一个，按线程号排队（示意）。
 * - 先在组里合起来（WaveSum）：一组 256 个线程（%%hip 的默认 block）是 8 个 wave（wave 32）。wave 0 的 32 个 lane 照
 *   Notebook 的 block_sum 做 v += __shfl_down(v, d)，d = 16、8、4、2、1：5 步以后 lane 0 是这个 wave 的和。lane d 往后的
 *   结果以后没人用，只算前 d 个。8 个 wave 的 lane 0 把和放进 LDS，__syncthreads() 等齐，线程 0 再加上另外 7 个。
 *   数据是 -8 到 8 的整数（同 Notebook），按下标算出来，每次一样。
 * - 每组只交一个数（RoundBook）：Notebook 记的五轮，按代码数第一阶段派几组、一组读几个数、源码里 out[0] 上的原子加、
 *   partial 有几个（第二阶段那一组要合几个）。HIP 一组 256 个线程、一个线程一次读一个数；Triton 一个 program 一块
 *   1024 个（Notebook 的 BLOCK）。组数定死时是 CU 数的几倍（Notebook 是 4 倍），写多了也只派满（同 %%hip 的 grid_limit）。
 *   torch 的 x.sum() 是 PyTorch 自己的写法，这几项不数。
 */
import { BOOK_WAVE } from '../first-real-kernel/kernel.ts'
import { HIP_BLOCK_DEFAULT, TRITON_BLOCK_DEFAULT, type Route } from '../route-advanced/launch.ts'
import { countText } from '../roofline/roofline.ts'

export const STAGE_ID = 'forge-reduction-practice'

// ── 写法 ──────────────────────────────────────────────────────────────────

/** 个数带单位（数字的写法同 2-4 的 countText）：一万以下数字和单位之间空一格（256 组）；写成万、亿时紧跟单位（26.2 万组）。 */
export function countUnit(value: number, unit: string): string {
  const text = countText(value)
  return /[万亿]$/.test(text) ? `${text}${unit}` : `${text} ${unit}`
}

// ── Notebook 的数据 ───────────────────────────────────────────────────────

/** 2²⁶ 个 -8 到 8 的整数，存成 FP32（同 Notebook）。 */
export const N_EXPONENT = 26
export const N = 2 ** N_EXPONENT
/** FP32 一个数 4 字节。每一轮都只读一遍 x：hg.rounds 的 bytes_moved = 4 * n。 */
export const ELEMENT_BYTES = 4
export const X_BYTES = ELEMENT_BYTES * N
/** 数据的范围（同 Notebook 的 torch.randint(-8, 9, ...)）。 */
export const VALUE_MIN = -8
export const VALUE_MAX = 8

// ── 抢同一个地址 ──────────────────────────────────────────────────────────

/** 8 个线程各加一个数（旧版第 9 章 9.1 的例子）。 */
export const QUEUE_X: readonly number[] = [3, 1, 7, 0, 4, 1, 6, 2]

export type AddMode = 'plain' | 'atomic'

/** 旋钮的两种写法。默认是能跑但不对的普通加（03 第 1 节「能跑但不好」）。 */
export const ADD_MODES: readonly { key: AddMode; code: string }[] = [
  { key: 'plain', code: 'out[0] += x[i]' },
  { key: 'atomic', code: 'atomicAdd(out, x[i])' },
]

/**
 * 一个线程这一步的样子。wait：还没动（原子加：在排队）；read：读到了 out[0]；added：手里是读到的数加上 x[i]；
 * kept：写回了，留下了；lost：写回了，被别人盖掉；done：原子加做完了。
 */
export type LaneState = 'wait' | 'read' | 'added' | 'kept' | 'lost' | 'done'

export interface QueueLane {
  i: number
  x: number
  /** 手里的数（寄存器里的 v）；还没读、原子加不经过它的是 null。 */
  v: number | null
  state: LaneState
}

export interface QueueFrame {
  /** 第几步：0 是开始之前。 */
  step: number
  out: number
  lanes: QueueLane[]
}

export function sumOf(values: readonly number[]): number {
  return values.reduce((sum, v) => sum + v, 0)
}

/**
 * 每一步之后的样子。普通加三步：读、加、写回；大家同时写，只留下最后一个（示意）。
 * 原子加一步做一个线程，第 k 步做完的是线程 k − 1；out 是前 k 个数的和。
 */
export function queueFrames(mode: AddMode, xs: readonly number[] = QUEUE_X): QueueFrame[] {
  const start: QueueFrame = { step: 0, out: 0, lanes: xs.map((x, i) => ({ i, x, v: null, state: 'wait' })) }
  if (mode === 'plain') {
    const last = xs.length - 1
    return [
      start,
      { step: 1, out: 0, lanes: xs.map((x, i) => ({ i, x, v: 0, state: 'read' })) },
      { step: 2, out: 0, lanes: xs.map((x, i) => ({ i, x, v: x, state: 'added' })) },
      { step: 3, out: xs[last], lanes: xs.map((x, i) => ({ i, x, v: x, state: i === last ? 'kept' : 'lost' })) },
    ]
  }
  const frames = [start]
  let out = 0
  xs.forEach((x, k) => {
    out += x
    frames.push({
      step: k + 1,
      out,
      lanes: xs.map((xi, i) => ({ i, x: xi, v: null, state: i <= k ? 'done' : 'wait' })),
    })
  })
  return frames
}

// ── 先在组里合起来 ────────────────────────────────────────────────────────

/** wave 大小：本书的卡默认 wave 32（同 2-2）。 */
export const WAVE = BOOK_WAVE
/** 一组的线程数：%%hip 的默认 block。 */
export const GROUP_THREADS = HIP_BLOCK_DEFAULT
/** 一组几个 wave：256 ÷ 32 = 8。 */
export const GROUP_WAVES = GROUP_THREADS / WAVE

/** 这一组的 256 个数：-8 到 8 的整数，按下标算出来（第 i 个是 (5i + 3) mod 17 − 8），每次一样。 */
export function groupValues(threads: number = GROUP_THREADS): number[] {
  const span = VALUE_MAX - VALUE_MIN + 1
  return Array.from({ length: threads }, (_, i) => ((i * 5 + 3) % span) + VALUE_MIN)
}

/** 一步 v += __shfl_down(v, d)：d 是往后第几个 lane（第 0 步是刚读进寄存器，d 是 null）。v 里以后没人用的 lane 是 null。 */
export interface ShuffleStep {
  d: number | null
  v: (number | null)[]
}

/**
 * 一个 wave 里的 lane 互相交换寄存器（同 Notebook 的 block_sum）：d 从 wave 的一半开始，每步减半到 1。
 * lane < d 的加上往后第 d 个 lane 的 v；别的 lane 照样做，结果以后没人用，记成 null。最后一步之后 lane 0 是这个 wave 的和。
 */
export function shuffleSteps(values: readonly number[]): ShuffleStep[] {
  const size = values.length
  if (size < 1 || (size & (size - 1)) !== 0) throw new Error(`一个 wave 的 lane 数要是 2 的幂，现在是 ${size}`)
  const steps: ShuffleStep[] = [{ d: null, v: [...values] }]
  let v: (number | null)[] = [...values]
  for (let d = size / 2; d >= 1; d /= 2) {
    const prev = v
    v = prev.map((own, lane) => (lane < d ? (own as number) + (prev[lane + d] as number) : null))
    steps.push({ d, v })
  }
  return steps
}

/** 几步合完：log₂(wave 大小)，wave 32 是 5 步，wave 64 是 6 步。 */
export function shuffleCount(wave: number): number {
  return Math.log2(wave)
}

/** 一组里每个 wave 的和：第 w 个 wave 是第 32w 到 32w + 31 个数。 */
export function waveSums(values: readonly number[], wave: number = WAVE): number[] {
  return Array.from({ length: Math.ceil(values.length / wave) }, (_, w) => sumOf(values.slice(w * wave, (w + 1) * wave)))
}

// ── 每组只交一个数：五轮 ────────────────────────────────────────────────

export type RoundName = 'atomic' | 'block' | 'two_stage' | 'fixed' | 'torch'

/** Notebook 记的五轮，按记的先后。 */
export const ROUNDS: readonly RoundName[] = ['atomic', 'block', 'two_stage', 'fixed', 'torch']

/** 一组管几个数：HIP 一组 256 个线程、一个线程一个数；Triton 一个 program 一块 1024 个（同 Notebook）。 */
export const GROUP_ELEMENTS: Readonly<Record<Route, number>> = { hip: HIP_BLOCK_DEFAULT, triton: TRITON_BLOCK_DEFAULT }

/** fixed 那一轮的组数是 CU 数的几倍：Notebook 是 4，旋钮再给 1 和 16（练习 2 量 1、2、8、16）。 */
export const FIXED_MULTIPLES = [1, 4, 16] as const
export const FIXED_MULTIPLE_DEFAULT = 4

export interface RoundPlan {
  name: RoundName
  /** 第一阶段派几组（Triton：program 数）；torch 是 null。 */
  groups: number | null
  /** 平均一组读几个数。 */
  perGroup: number | null
  /** 源码里 out[0] 上的原子加次数。 */
  atomics: number | null
  /** 第一阶段写几格 partial，也是第二阶段那一组要合的数；不写 partial 是 0。 */
  partials: number | null
}

/** 派满组：⌈n ÷ 一组管的数⌉。 */
export function fullGroups(route: Route, n: number = N): number {
  return Math.ceil(n / GROUP_ELEMENTS[route])
}

/** 这一轮按代码数出来的样子。cus 是 CU 数，multiple 是 fixed 那一轮的组数是 CU 数的几倍。 */
export function roundPlan(name: RoundName, route: Route, cus: number, multiple: number = FIXED_MULTIPLE_DEFAULT, n: number = N): RoundPlan {
  if (name === 'torch') return { name, groups: null, perGroup: null, atomics: null, partials: null }
  const full = fullGroups(route, n)
  const groups = name === 'fixed' ? Math.min(multiple * cus, full) : full
  const perGroup = n / groups
  if (name === 'atomic') return { name, groups, perGroup, atomics: n, partials: 0 }
  if (name === 'block') return { name, groups, perGroup, atomics: groups, partials: 0 }
  return { name, groups, perGroup, atomics: 0, partials: groups }
}

/** partial 写一遍、第二阶段读一遍的字节。 */
export function partialBytes(plan: Pick<RoundPlan, 'partials'>): number {
  return 2 * ELEMENT_BYTES * (plan.partials ?? 0)
}

/** 第二阶段只派一组：HIP 一个线程读几个 partial（一组 256 个线程），Triton 那个 program 读几块（一块 1024 个）。 */
export function secondStageShare(route: Route, partials: number): number {
  return Math.ceil(partials / GROUP_ELEMENTS[route])
}

/** 第一阶段 HIP 一个线程读几个数；Triton 一个 program 读几块。 */
export function firstStageShare(route: Route, plan: Pick<RoundPlan, 'perGroup'>): number | null {
  return plan.perGroup === null ? null : Math.ceil(plan.perGroup / GROUP_ELEMENTS[route])
}

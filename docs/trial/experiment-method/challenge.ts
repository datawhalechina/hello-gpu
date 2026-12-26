/**
 * 3-10 挑战「写一份站得住的结论」：题目、规则和星级判定（纯函数，单测在 scripts/tests/trial-experiment-method.test.mjs，
 * 06 第 7 节）。
 *
 * 数据是 3-6 关 HIP 路线参考运行末尾那张表（evidence.data.ts 挑好的 wave-cooperation-hip）：同一个前缀和的 mine，「DPP」
 * 那一行是每个 lane 一个数、一组一个 wave，另外三行各改一样或两样都改，大矩阵、小矩阵各测一遍，数是 copy 的耗时 ÷ 这一行的。
 * 读者交一份报告：三行各写一句结论（和「DPP」那一行比，在哪个形状上快出门槛），只做了「8 个 wave」那一版时下一步做什么，
 * 一条只在大矩阵上量过的负结果怎么记。标准答案不写死，按档案里的数和门槛（method.ts 的 THRESHOLD）现算：档案换了数，
 * 答案跟着变，单测核对现在的答案。
 */
import { stageById } from '../../course/outline.ts'
import {
  THRESHOLD, changeText, speedOf, speedText, stepOf, thresholdText, verdictOf, wayIndex, type ShapeTable,
} from './method.ts'

/** 挑战用哪张表（archive.ts 的 TABLE_SOURCES）。 */
export const CHALLENGE_TABLE = 'wave-cooperation-hip'
/** 三行都和这一行比。 */
export const BASE_WAY = 'DPP'

/**
 * 3-6 关的 ★2、★3：大矩阵、小矩阵各要到 copy 的几成（outline.json 里 trial-wave-cooperation 的 lab.stars）。
 * 「下一步」那一问按它判还差哪个形状。
 */
export const TARGETS: readonly number[] = (stageById('trial-wave-cooperation')?.lab?.stars ?? [])
  .flatMap((star) => ('gte' in star.rule ? [star.rule.gte] : []))

export type RoundId = 'lanes' | 'waves' | 'both'

export interface Round {
  id: RoundId
  /** 改了什么。 */
  change: string
  /** 改完是表里的哪一行。 */
  to: string
}

export const ROUNDS: readonly Round[] = [
  { id: 'lanes', change: '每个 lane 一次拿 4 个数', to: 'DPP · 4 个数' },
  { id: 'waves', change: '一组派 8 个 wave', to: 'DPP · 8 个 wave' },
  { id: 'both', change: '两样都做', to: 'DPP · 4 个数 · 8 个 wave' },
]

/** 一行的结论：两个形状都快、只在第一个（大矩阵）上快、只在第二个（小矩阵）上快、两个都分不出或更慢。 */
export type Call = 'both' | 'first' | 'second' | 'none'
export const CALLS: readonly Call[] = ['both', 'first', 'second', 'none']

/** 结论的说法，形状的名字从表里取。 */
export function callText(t: ShapeTable, call: Call): string {
  const [a, b] = t.shapes.map((s) => s.name)
  return { both: '两个形状都快', first: `只在${a}上快`, second: `只在${b}上快`, none: '分不出或更慢' }[call]
}

/** 一行和「DPP」那一行比，每个形状上的变化。 */
export function roundChanges(t: ShapeTable, round: Round): number[] {
  const from = wayIndex(t, BASE_WAY)
  const to = wayIndex(t, round.to)
  return t.shapes.map((_, s) => stepOf(t, s, from, to))
}

/** 按门槛现算的结论。 */
export function callOf(t: ShapeTable, round: Round): Call {
  const fast = roundChanges(t, round).map((c) => verdictOf(c, THRESHOLD) === 'faster')
  if (fast[0] && fast[1]) return 'both'
  if (fast[0]) return 'first'
  if (fast[1]) return 'second'
  return 'none'
}

/** 「下一步」那一问的四个选项。 */
export type NextStep = 'stop' | 'lanes' | 'shfl' | 'more-waves'
export const NEXT_STEPS: readonly NextStep[] = ['stop', 'lanes', 'shfl', 'more-waves']

/** 只做了「一组派 8 个 wave」的那一版：每个形状的速度。 */
export function wavesSpeeds(t: ShapeTable): number[] {
  const w = wayIndex(t, 'DPP · 8 个 wave')
  return t.shapes.map((_, s) => speedOf(t, s, w))
}

export function nextText(t: ShapeTable, step: NextStep): string {
  const [a, b] = t.shapes.map((s) => s.name)
  const speeds = wavesSpeeds(t)
  return {
    stop: `停：${a}到了 ${TARGETS[0]}（${speedText(speeds[0])}）`,
    lanes: `接着改${b}：试「每个 lane 一次拿 4 个数」`,
    shfl: '接着改：lane 之间换回 __shfl，「DPP」那一行比 naive 慢',
    'more-waves': `接着改${a}：一组派 16 个 wave`,
  }[step]
}

/** 按目标和三行的结论现算的下一步：两个形状都到了就停；没到的形状，找一行只管它的改动（还没做的那一样）。 */
export function nextOf(t: ShapeTable): NextStep {
  const short = wavesSpeeds(t).map((v, s) => v < TARGETS[s])
  if (!short.includes(true)) return 'stop'
  const lanes = callOf(t, ROUNDS[0])
  const covers = lanes === 'both' ? [true, true] : [lanes === 'first', lanes === 'second']
  if (short.every((isShort, s) => !isShort || covers[s])) return 'lanes'
  throw new Error('档案里的数变了：只做了 8 个 wave 的那一版，差的形状没有一行证据能补，挑战的「下一步」要重写')
}

/** 负结果那一问的四个选项。 */
export type RecordStyle = 'useless' | 'scoped' | 'slower' | 'drop'
export const RECORD_STYLES: readonly RecordStyle[] = ['useless', 'scoped', 'slower', 'drop']

export function recordText(t: ShapeTable, style: RecordStyle): string {
  const s = t.shapes[0]
  const lanes = wayIndex(t, ROUNDS[0].to)
  const base = wayIndex(t, BASE_WAY)
  return {
    useless: '没用：没超过门槛，以后别试',
    scoped: `${s.name}（${s.note}）上和 DPP 分不出（${changeText(stepOf(t, 0, base, lanes))}）；${t.shapes[1].name}没量，不下结论`,
    slower: `更慢：${speedText(speedOf(t, 0, lanes))} 比 ${speedText(speedOf(t, 0, base))} 小`,
    drop: '不写：没收下的不进台账',
  }[style]
}

/** 「每个 lane 拿 4 个数」只在第一个形状上量过时，台账里该怎么记：在那个形状上的结论，写明范围。 */
export function recordOf(t: ShapeTable): RecordStyle {
  const v = verdictOf(roundChanges(t, ROUNDS[0])[0], THRESHOLD)
  if (v === 'same') return 'scoped'
  throw new Error('档案里的数变了：「每个 lane 拿 4 个数」在大矩阵上不再是分不出，挑战的负结果那一问要重写')
}

// ── 报告和判定 ──────────────────────────────────────────────────────────────

export interface Report {
  calls: Record<RoundId, Call | null>
  next: NextStep | null
  record: RecordStyle | null
}

export function emptyReport(): Report {
  return { calls: { lanes: null, waves: null, both: null }, next: null, record: null }
}

/** 草稿槽里读出来的报告可能是旧版本或被手改坏：认得的项留下，别的回到空白。 */
export function normalizeReport(raw: unknown): Report {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<Record<keyof Report, unknown>>
  const calls = (r.calls && typeof r.calls === 'object' ? r.calls : {}) as Record<string, unknown>
  const pick = <T extends string>(value: unknown, allowed: readonly T[]): T | null =>
    (allowed as readonly unknown[]).includes(value) ? (value as T) : null
  return {
    calls: { lanes: pick(calls.lanes, CALLS), waves: pick(calls.waves, CALLS), both: pick(calls.both, CALLS) },
    next: pick(r.next, NEXT_STEPS),
    record: pick(r.record, RECORD_STYLES),
  }
}

/** 03 第 4 节：没过时写成「现象 + 原因 + 怎么改」。 */
export interface Problem {
  symptom: string
  cause: string
  fix: string
}

export interface Verdict {
  earned: [boolean, boolean, boolean]
  /** 下一颗星还差什么；三颗都拿到时是一句收尾的话。 */
  next: string
  error?: Problem
}

export const STAR_LABELS = [
  `三行都判对：每一行和「DPP」那一行比，在哪个形状上快得超过门槛（${thresholdText()}）`,
  '下一步定对了：只做了「8 个 wave」的那一版还差哪个形状，拿哪一行的证据补',
  '负结果写对了：只在一个形状上量过的那一行，写清在哪量的、量到多少，不写成「没用」',
] as const

/** 一行的证据：「大矩阵 0.746 → 0.742（慢 0.5%，分不出）」。 */
export function evidenceText(t: ShapeTable, round: Round): string {
  const from = wayIndex(t, BASE_WAY)
  const to = wayIndex(t, round.to)
  return t.shapes.map((shape, s) => {
    const c = stepOf(t, s, from, to)
    const v = verdictOf(c, THRESHOLD)
    return `${shape.name} ${speedOf(t, s, from).toFixed(3)} → ${speedOf(t, s, to).toFixed(3)}（${changeText(c)}${v === 'same' ? '，分不出' : ''}）`
  }).join('，')
}

/**
 * 星级判定（06 第 7 节）：★1 三行的结论都对；★2 下一步对；★3 负结果的记法对。★1 不成立时一颗都不发，指出第一处不对的行。
 * 有没写的项时也不发星，说清还差哪几项。
 */
export function judge(report: Report, t: ShapeTable): Verdict {
  const r = normalizeReport(report)
  const blank = [
    ...ROUNDS.filter((round) => r.calls[round.id] === null).map((round) => `「${round.change}」那一行`),
    ...(r.next === null ? ['下一步'] : []),
    ...(r.record === null ? ['负结果的记法'] : []),
  ]
  if (blank.length) {
    const error = {
      symptom: `报告还没写完：${blank.join('、')}还空着。`,
      cause: '三行的结论、下一步、负结果的记法都要写，才判得了星。',
      fix: `把${blank[0]}选上，再交一次。`,
    }
    return { earned: [false, false, false], next: error.fix, error }
  }

  const wrong = ROUNDS.find((round) => r.calls[round.id] !== callOf(t, round))
  if (wrong) {
    const want = callOf(t, wrong)
    const error = {
      symptom: `「${wrong.change}」那一行写成了「${callText(t, r.calls[wrong.id] as Call)}」。`,
      cause: `和「DPP」那一行比：${evidenceText(t, wrong)}。慢的那一行的耗时比快的多不到 ${thresholdText()}，算分不出。`,
      fix: `改成「${callText(t, want)}」。`,
    }
    return { earned: [false, false, false], next: error.fix, error }
  }

  const nextRight = r.next === nextOf(t)
  const recordRight = r.record === recordOf(t)
  const earned: [boolean, boolean, boolean] = [true, nextRight, recordRight]
  const speeds = wavesSpeeds(t)
  const [a, b] = t.shapes.map((s) => s.name)
  const notes: string[] = []
  if (!nextRight) {
    notes.push(`下一步：只做了 8 个 wave 的那一版，${a} ${speedText(speeds[0])}、${b} ${speedText(speeds[1])}，目标是 ${TARGETS[0]}、${TARGETS[1]}，差的是${b}。三行里只管${b}的是「${ROUNDS[0].change}」。`)
  }
  if (!recordRight) {
    notes.push(`负结果：只在${a}上量过，就只能写${a}上的结论（分不出），${b}没量，不能写成「没用」，也不能不记。`)
  }
  return {
    earned,
    next: notes.length
      ? notes.join('')
      : `三行都判对了；${b}还差的时候，补它的是那一行只在${b}上快的改动；只在${a}上量过的，只写${a}上的结论。`,
  }
}

/** 看答案时给的报告。 */
export function answerReport(t: ShapeTable): Report {
  return {
    calls: { lanes: callOf(t, ROUNDS[0]), waves: callOf(t, ROUNDS[1]), both: callOf(t, ROUNDS[2]) },
    next: nextOf(t),
    record: recordOf(t),
  }
}

/** 报告写成几行字：浏览器里的预览、看答案时给的都是它。 */
export function reportLines(t: ShapeTable, report: Report): string[] {
  const r = normalizeReport(report)
  return [
    ...ROUNDS.map((round, i) => `第 ${i + 1} 行 ${round.change}：${r.calls[round.id] ? callText(t, r.calls[round.id] as Call) : '（还没写）'}`),
    `只做了 8 个 wave 以后：${r.next ? nextText(t, r.next) : '（还没写）'}`,
    `只在${t.shapes[0].name}上量过「${ROUNDS[0].change}」：${r.record ? recordText(t, r.record) : '（还没写）'}`,
  ]
}

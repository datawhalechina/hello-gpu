/**
 * 3-11 多 Agent：三段探索里的数据和规则（纯函数，单测在 scripts/tests/trial-multi-agent.test.mjs）。
 *
 * 团队的轨迹是仓库里录好的角色输出（docs/course/agent/teams/，TR-LAB-11 写的示意轨迹）：技术负责人每一轮的计划和记忆、
 * 工程师每个方向的源码，和录制时验证的结果。replay 照 hello_gpu.multiagent 的 Team.run 加参考答案 one_round 把它走一遍：
 * 编排器先量起点；每一轮问技术负责人，预算够的方向派给工程师、交给验证；换上验证收下的里面配对改进最大的那个；不管换没换
 * 都写记忆（台账的结论由编排器按验证的结果写，教训和黑板照录）；技术负责人说停、预算用完、连续两轮没换上就停。
 *
 * 验证的结果默认照录制时的；也可以换成这一关参考记录里那一步验证量出来的（reference.ts，RX 9070 XT 上回放同一份轨迹），这时和
 * 录制时不一样的方向照 Notebook 的规矩处理：照录的教训不写，指向它的黑板条目不留。探索一的「换不换由谁定」另有一个假设：
 * 交给技术负责人按它写的预期挑（commit: 'expected'），看换上的是什么。
 *
 * 探索二的字数在 samples.json：scripts/course/multi-agent-samples.py 从这一关的参考运行里记下的请求数出来的（测量是
 * 真卡上的数，角色的回复照录）。
 */
import hipTeam from '../../course/agent/teams/trial-multi-agent-bias_gelu-hip.json' with { type: 'json' }
import tritonTeam from '../../course/agent/teams/trial-multi-agent-bias_gelu-triton.json' with { type: 'json' }
import hipRms from '../../course/agent/teams/trial-multi-agent-rms_norm-hip.json' with { type: 'json' }
import tritonRms from '../../course/agent/teams/trial-multi-agent-rms_norm-triton.json' with { type: 'json' }
import samples from './samples.json' with { type: 'json' }
import { changedLines, type DiffLine, type TraceRoute } from '../../course/agent/trajectory.ts'
import type { RouteReference } from './reference.ts'

export const STAGE_ID = 'trial-multi-agent'
export type { TraceRoute }

// ── 团队的参数（同 multiagent.Team 的默认值）────────────────────────────────

/** 一共能派几个方向给工程师（验证、换版本、写记忆都不花预算）。 */
export const BUDGET = 6
/** 每轮最多派几个方向。 */
export const WIDTH = 2
/** 连续几轮没换上当前版本就停。 */
export const PATIENCE = 2
/** 每次验证配对测几对。 */
export const PAIRS = 30
/** 洞察黑板最多几条。 */
export const BOARD_LIMIT = 8

// ── 录好的角色输出 ──────────────────────────────────────────────────────────

export interface Direction {
  key: string
  title: string
  /** 技术负责人预计的配对改进：0.5 是快 50%；没写是 null */
  expected: number | null
  prompt: string
}

export interface Plan {
  stop: boolean
  reasoning: string
  directions?: Direction[]
}

/** 录制时验证的结果（只录了校验的那几样：收不收，看读者的卡）。 */
export interface Observed {
  ok: boolean
  stage?: string
  reason?: string
  shape?: string
  passed?: number
  total?: number
  index?: number
}

export type Verdict = 'confirmed' | 'partial' | 'no_gain' | 'wrong' | 'untested'

export interface Insight {
  text: string
  keys: string[]
}

export type TeamCall =
  | { role: 'plan'; round: number; output: Plan }
  | { role: 'implement'; round: number; key: string; output: { source: string; note: string }; observation?: Observed }
  | { role: 'remember'; round: number; output: { lessons: Record<string, string>; insights?: Insight[] }; seen?: Record<string, Verdict> }

export interface TeamRecording {
  version: number
  stage: string
  task: string
  route: TraceRoute
  illustrative: boolean
  note: string
  model: string | null
  start: string | null
  cards_seen: string[]
  calls: TeamCall[]
}

/** 3-11 的两个任务：bias_gelu（2-13 的任务）和带着它的经验卡片做的 rms_norm。 */
export type Task = 'bias_gelu' | 'rms_norm'

export const TEAMS: Readonly<Record<Task, Readonly<Record<TraceRoute, TeamRecording>>>> = {
  bias_gelu: { hip: hipTeam as unknown as TeamRecording, triton: tritonTeam as unknown as TeamRecording },
  rms_norm: { hip: hipRms as unknown as TeamRecording, triton: tritonRms as unknown as TeamRecording },
}

/** 台账「结论」列（同 multiagent.VERDICTS），编排器按验证的结果写。 */
export const VERDICTS: Readonly<Record<Verdict, string>> = {
  confirmed: '换上了', partial: '快了，没换上', no_gain: '没快', wrong: '算错了', untested: '没测成',
}

/** 校验没过的这几种原因算「算错了」，别的失败算「没测成」（同 multiagent._WRONG）。 */
const WRONG_REASONS: Readonly<Record<string, true>> = { wrong_value: true, not_finite: true, out_of_bounds: true, unwritten: true }

/** 编排器写的结论（同 multiagent._verdict_code）。 */
export function verdictCode(o: { ok: boolean; accepted: boolean; reason?: string }, committed: boolean): Verdict {
  if (o.ok) return committed ? 'confirmed' : o.accepted ? 'partial' : 'no_gain'
  return o.reason !== undefined && Object.hasOwn(WRONG_REASONS, o.reason) ? 'wrong' : 'untested'
}

/** 比例写成百分数：+41%、+3.2%、−0.48%（同 agentlab 的 _pct）。 */
export function pct(value: number): string {
  const percent = value * 100
  const digits = Math.abs(percent) >= 10 ? 0 : Math.abs(percent) >= 1 ? 1 : 2
  const body = Math.abs(percent).toFixed(digits)
  return `${percent < 0 && Number(body) !== 0 ? '−' : '+'}${body}%`
}

/** 预期写成一句：「预期 +50%」，没写时「预期没写」（同 multiagent._expected_text）。 */
export const expectedText = (expected: number | null) => (expected === null ? '预期没写' : `预期 ${pct(expected)}`)

function planOf(rec: TeamRecording, round: number): Plan | null {
  const call = rec.calls.find((c) => c.role === 'plan' && c.round === round)
  return call?.role === 'plan' ? call.output : null
}

function draftOf(rec: TeamRecording, round: number, key: string) {
  const call = rec.calls.find((c) => c.role === 'implement' && c.round === round && c.key === key)
  return call?.role === 'implement' ? call : null
}

function memoryOf(rec: TeamRecording, round: number) {
  const call = rec.calls.find((c) => c.role === 'remember' && c.round === round)
  return call?.role === 'remember' ? call : null
}

// ── 回放 ────────────────────────────────────────────────────────────────────

export type Actor = 'lead' | 'engineer' | 'verify' | 'orchestrator'

/** 四个角色：两个大模型、两段代码。 */
export const ACTORS: readonly { id: Actor; name: string; who: string; does: string }[] = [
  { id: 'lead', name: '技术负责人', who: '大模型', does: '定方向，写教训、整理黑板' },
  { id: 'engineer', name: '工程师', who: '大模型', does: '照一个方向写完整源码' },
  { id: 'verify', name: '验证', who: '代码', does: '七种形状校验，再配对测' },
  { id: 'orchestrator', name: '编排器', who: '代码', does: '先后、预算、换不换、停不停' },
]

/** 换不换当前版本：gain 是编排器按验证的配对改进（one_round）；expected 是假如交给技术负责人按它写的预期挑。 */
export type CommitRule = 'gain' | 'expected'

export interface ReplayOptions {
  commit?: CommitRule
  /**
   * 验证收没收下，换成别的结果：key → true（收下）或 false（没收下）。只改过了校验的方向；写了的就和录制时比，
   * 不一样的照 Notebook 的规矩：照录的教训不写，指向它的黑板条目不留（check 是 false 时不比）。
   */
  accepted?: Readonly<Record<string, boolean>>
  /** 收下的有几个时按它挑最大的（key → 配对改进）；不写时一样大，挑先验证的那个（同 Python 的 max）。 */
  gains?: Readonly<Record<string, number>>
  /** 和录制时的结论比不比（回放的规矩）。探索一的「交给技术负责人」是假设，不比。 */
  check?: boolean
}

export interface Outcome {
  round: number
  key: string
  title: string
  expected: number | null
  ok: boolean
  accepted: boolean
  stage?: string
  reason?: string
  shape?: string
  passed?: number
  total?: number
  /** 收没收下换成了 options.accepted 给的（不是照录的） */
  replaced: boolean
}

export interface LedgerRow {
  round: number
  key: string
  title: string
  expected: number | null
  ok: boolean
  accepted: boolean
  reason?: string
  shape?: string
  verdict: Verdict
  /** 录制时的结论 */
  recorded: Verdict | null
  /** 和录制时不一样：照录的教训不写 */
  mismatched: boolean
  /** 换上了，可验证没收下（只有「交给技术负责人」会这样） */
  fake: boolean
  lesson: string
}

export interface BoardItem extends Insight {
  /** 没留：no-evidence（keys 指不到台账里的行）、mismatch（证据和录制时不一样） */
  dropped?: 'no-evidence' | 'mismatch'
}

export type StopReason = 'lead' | 'budget' | 'patience'

export interface TeamState {
  /** 当前版本：start 或换上的那个方向的 key */
  incumbent: string
  incumbentTitle: string
  spent: number
  budgetLeft: number
  ledger: number
  board: number
  /** 连续几轮没换上当前版本 */
  misses: number
}

export type Step =
  | { kind: 'baseline'; actor: 'orchestrator'; round: 0; state: TeamState }
  | { kind: 'plan'; actor: 'lead'; round: number; plan: Plan; sent: Direction[]; cut: Direction[]; state: TeamState }
  | { kind: 'implement'; actor: 'engineer'; round: number; direction: Direction; note: string; diff: DiffLine[]; state: TeamState }
  | { kind: 'verify'; actor: 'verify'; round: number; outcome: Outcome; state: TeamState }
  | { kind: 'commit'; actor: 'orchestrator' | 'lead'; round: number; winner: Outcome | null; tried: Outcome[]; rule: CommitRule; state: TeamState }
  | { kind: 'remember'; actor: 'lead'; round: number; rows: LedgerRow[]; board: BoardItem[]; dropped: BoardItem[]; state: TeamState }
  | { kind: 'stop'; actor: 'orchestrator'; round: number; stop: StopReason; state: TeamState }

export interface Replay {
  recording: TeamRecording
  steps: Step[]
  ledger: LedgerRow[]
  board: BoardItem[]
  /** 编排器没留的黑板条目（每条只记一次） */
  dropped: BoardItem[]
  stop: StopReason
  rounds: number
  spent: number
  commits: number
  /** 最后的当前版本：start 或方向的 key */
  incumbent: string
}

/**
 * 回放一份录好的角色输出（同 Team.run(recorded(ROUTE))，编排器的一轮用参考答案 one_round）。计划、源码、教训、黑板照录；
 * 收没收下默认照录制时的结论（seen），options.accepted 可以换掉。
 */
export function replay(rec: TeamRecording, options: ReplayOptions = {}): Replay {
  const { commit: rule = 'gain', accepted: override = {}, gains = {}, check = true } = options
  if (rec.start === null) throw new Error('3-11 的录好的输出都绑着起点')
  const sources = new Map<string, { source: string; title: string }>([['start', { source: rec.start, title: '起点' }]])
  const steps: Step[] = []
  const ledger: LedgerRow[] = []
  let board: BoardItem[] = []
  const dropped: BoardItem[] = []
  const mismatched = new Set<string>()
  let incumbent = 'start'
  let spent = 0
  let misses = 0
  let commits = 0
  let stop: StopReason | null = null
  const state = (): TeamState => ({
    incumbent, incumbentTitle: sources.get(incumbent)?.title ?? incumbent, spent, budgetLeft: BUDGET - spent,
    ledger: ledger.length, board: board.length, misses,
  })

  steps.push({ kind: 'baseline', actor: 'orchestrator', round: 0, state: state() })
  let round = 0
  while (stop === null) {
    round += 1
    const plan = planOf(rec, round) ?? { stop: true, reasoning: '（没交回计划，按停处理）' }
    // 编排器只派 WIDTH 个以内（_clean_plan），one_round 再按预算截
    const planned = plan.stop ? [] : (plan.directions ?? []).slice(0, WIDTH)
    const sent = planned.slice(0, BUDGET - spent)
    steps.push({ kind: 'plan', actor: 'lead', round, plan, sent, cut: planned.slice(sent.length), state: state() })
    if (plan.stop) {
      misses += 1
      stop = 'lead'
      steps.push({ kind: 'stop', actor: 'orchestrator', round, stop, state: state() })
      break
    }
    const memory = memoryOf(rec, round)
    const recordedSeen = memory?.seen ?? {}
    const base = sources.get(incumbent)?.source ?? rec.start
    const tried: Outcome[] = []
    for (const direction of sent) {
      const draft = draftOf(rec, round, direction.key)
      if (!draft) throw new Error(`${rec.task}-${rec.route}：第 ${round} 轮的 ${direction.key} 没有录好的源码`)
      spent += 1
      sources.set(direction.key, { source: draft.output.source, title: direction.title })
      steps.push({
        kind: 'implement', actor: 'engineer', round, direction, note: draft.output.note,
        diff: changedLines(base, draft.output.source), state: state(),
      })
      const seen = draft.observation ?? { ok: false, stage: 'implement', reason: 'no_source' }
      const replaced = seen.ok && Object.hasOwn(override, direction.key)
      const recordedAccepted = recordedSeen[direction.key] === 'confirmed' || recordedSeen[direction.key] === 'partial'
      const outcome: Outcome = {
        round, key: direction.key, title: direction.title, expected: direction.expected, ok: seen.ok,
        accepted: seen.ok && (replaced ? Boolean(override[direction.key]) : recordedAccepted), replaced,
        stage: seen.stage, reason: seen.reason, shape: seen.shape, passed: seen.passed, total: seen.total,
      }
      tried.push(outcome)
      steps.push({ kind: 'verify', actor: 'verify', round, outcome, state: state() })
    }

    let winner: Outcome | null = null
    for (const o of tried) {
      const eligible = rule === 'gain' ? o.accepted : o.ok
      if (!eligible) continue
      const score = rule === 'gain' ? gains[o.key] ?? 0 : o.expected ?? -Infinity
      const best = winner === null ? -Infinity : rule === 'gain' ? gains[winner.key] ?? 0 : winner.expected ?? -Infinity
      if (winner === null || score > best) winner = o
    }
    if (winner) {
      incumbent = winner.key
      commits += 1
    }
    misses = winner ? 0 : misses + 1
    const decider = rule === 'gain' ? 'orchestrator' : 'lead'
    steps.push({ kind: 'commit', actor: decider, round, winner, tried, rule, state: state() })

    // 写记忆：结论由编排器写；和录制时不一样的方向，照录的教训不写，指向它的黑板条目不留
    const rows: LedgerRow[] = tried.map((o) => {
      const verdict = verdictCode(o, o === winner)
      const recorded = recordedSeen[o.key] ?? null
      const differs = check && recorded !== null && recorded !== verdict
      if (differs) mismatched.add(o.key)
      return {
        round, key: o.key, title: o.title, expected: o.expected, ok: o.ok, accepted: o.accepted, reason: o.reason, shape: o.shape,
        verdict, recorded, mismatched: differs, fake: o === winner && !o.accepted, lesson: '',
      }
    })
    ledger.push(...rows)
    const lessons = memory?.output.lessons ?? {}
    for (const row of rows) {
      if (Object.hasOwn(lessons, row.key) && !mismatched.has(row.key)) row.lesson = lessons[row.key]
    }
    const insights = memory?.output.insights
    const fresh: BoardItem[] = []
    if (insights) {
      const known = new Set(ledger.map((r) => r.key))
      const kept: BoardItem[] = []
      for (const item of insights.slice(0, BOARD_LIMIT)) {
        const why = !item.keys.length || !item.keys.every((k) => known.has(k)) ? 'no-evidence'
          : item.keys.some((k) => mismatched.has(k)) ? 'mismatch' : null
        if (why === null) {
          kept.push({ text: item.text, keys: [...item.keys] })
        } else if (!dropped.some((d) => d.text === item.text)) {
          const gone = { text: item.text, keys: [...item.keys], dropped: why }
          dropped.push(gone)
          fresh.push(gone)
        }
      }
      board = kept
    }
    steps.push({ kind: 'remember', actor: 'lead', round, rows, board: [...board], dropped: fresh, state: state() })
    if (BUDGET - spent <= 0) stop = 'budget'
    else if (misses >= PATIENCE) stop = 'patience'
    if (stop) steps.push({ kind: 'stop', actor: 'orchestrator', round, stop, state: state() })
  }
  return { recording: rec, steps, ledger, board, dropped, stop: stop as StopReason, rounds: round, spent, commits, incumbent }
}

/** 停下的理由（同 multiagent 的 _stop_text）。 */
export function stopText(stop: StopReason): string {
  return {
    lead: '技术负责人说停',
    budget: `预算用完了：${BUDGET} 个方向都派出去了`,
    patience: `连续 ${PATIENCE} 轮没换上当前版本`,
  }[stop]
}

/** 一次回放的总结（同 multiagent 的 _summary，不带测量）。 */
export function summaryText(r: Replay): string {
  return `跑了 ${r.rounds} 轮：派了 ${r.spent} 个方向（预算 ${BUDGET} 个），换上当前版本 ${r.commits} 次；台账 ${r.ledger.length} 行，黑板 ${r.board.length} 条`
}

/** 一步的一句话：谁做了什么（探索一的推进器、单测都用它）。 */
export function stepTitle(step: Step): string {
  switch (step.kind) {
    case 'baseline':
      return `编排器（代码）先量起点：七种形状校验；自己和自己配对测 ${PAIRS} 对，量出噪声带；再量拷贝一遍 \`x\`。`
    case 'plan': {
      if (step.plan.stop) return '技术负责人（大模型）说停：这一轮不派方向。'
      const cut = step.cut.length ? `；预算只剩 ${step.sent.length} 个，编排器只派前 ${step.sent.length} 个` : ''
      return `技术负责人（大模型）定方向：这一轮派 ${step.sent.length + step.cut.length} 个，各带一个预期${cut}。`
    }
    case 'implement':
      return `工程师（大模型）照 ${step.direction.key}「${step.direction.title}」改当前版本，交回完整源码：花 1 个预算，还剩 ${step.state.budgetLeft} 个。`
    case 'verify': {
      const o = step.outcome
      if (!o.ok) return `验证（代码）${o.key}：校验停在 ${o.shape ?? '某个形状'}（${o.passed ?? 0}/${o.total ?? 7}），算错了，不计时，不收。`
      const judged = o.accepted ? '配对改进的中位数超出噪声带：收下' : '配对改进的中位数没超出噪声带：不收'
      return `验证（代码）${o.key}：七种形状 ✓ ${o.passed ?? 7}/${o.total ?? 7}；和这一轮开始时的当前版本配对测 ${PAIRS} 对，${judged}。`
    }
    case 'commit': {
      const w = step.winner
      if (step.rule === 'expected') {
        if (!w) return '技术负责人（大模型）按预期挑：这一轮没有过了校验的方向，不换。'
        const why = w.accepted ? '验证也收下了' : '验证没收下：配对改进落在噪声带里，当前版本照样换成它'
        return `技术负责人（大模型）按预期挑：${w.key}（${expectedText(w.expected)}）。${why}。`
      }
      if (!w) return `编排器（代码）不换：这一轮一个都没收下，连续 ${step.state.misses} 轮没换上（到 ${PATIENCE} 轮就停）。`
      const others = step.tried.filter((o) => o !== w && o.accepted).length
      return `编排器（代码）换上 ${w.key}：${others ? '验证收下的里面配对改进最大' : '这一轮验证收下的只有它'}，当前版本换成它。`
    }
    case 'remember': {
      const dropped = step.dropped.length ? `；编排器没留 ${step.dropped.length} 条` : ''
      return `技术负责人（大模型）写记忆：台账 +${step.rows.length} 行（结论是编排器按验证写的），教训和黑板是它写的；黑板 ${step.board.length} 条${dropped}。`
    }
    case 'stop':
      return `编排器（代码）：团队停了，${stopText(step.stop)}。`
  }
}

export interface ReferenceNote {
  /** 参考机器上收没收下 */
  accepted: boolean
  text: string
}

/** 「30/30」写成「30 对里候选快的有 30 对」。 */
function winsText(wins: string): string {
  const [won, of] = wins.split('/')
  return `${of} 对里候选快的有 ${won} 对`
}

/** 一个方向在这一关参考记录里的那一步验证，写成一句。参考记录里没有这个方向的，交回 null。 */
export function referenceNote(key: string, ref: RouteReference): ReferenceNote | null {
  if (key === 'mod-to-and') {
    return { accepted: false, text: `参考记录：${ref.wrong.shape} 上 ${ref.wrong.of} 个里有 ${ref.wrong.bad} 个不对，不计时。` }
  }
  const pair = ref.pairs[key]
  if (!pair) return null
  return { accepted: pair.accepted, text: `参考记录里这一步验证：配对改进 ${pair.gain}，噪声带 ${pair.noise}，${winsText(pair.wins)}；${pair.accepted ? '收下' : '不收'}。` }
}

/** 收没收下照参考机器上量的：参考记录里验证过的方向交回它的结论，没有的不写（照录制时）。 */
export function referenceAccepted(rec: TeamRecording, ref: RouteReference): Record<string, boolean> {
  const out: Record<string, boolean> = {}
  for (const call of rec.calls) {
    if (call.role !== 'implement') continue
    const pair = ref.pairs[call.key]
    if (pair) out[call.key] = pair.accepted
  }
  return out
}

// ── 经验卡片 ────────────────────────────────────────────────────────────────

export interface Card {
  text: string
  /** 它在台账里的证据：每个 key 最后那一行 */
  evidence: LedgerRow[]
}

/** 黑板上留下的结论连同它在台账里的证据（同 team.cards()）。 */
export function cardsOf(r: Replay): Card[] {
  return r.board.map((item) => ({
    text: item.text,
    evidence: item.keys.map((key) => {
      const row = r.ledger.findLast((x) => x.key === key)
      if (!row) throw new Error(`黑板「${item.text}」指向的 ${key} 不在台账里`)
      return row
    }),
  }))
}

/**
 * 带着卡片回放下一个任务时，和录制时比卡片（同 Team._bind 打印的那句）：录制时技术负责人看到的卡片文字和这一次给的一样吗。
 * 不一样时计划照录：它是照录制时那几张卡片写的。
 */
export function cardsNote(rec: TeamRecording, cards: readonly Card[]): string | null {
  const mine = cards.map((c) => c.text)
  if (mine.length === rec.cards_seen.length && mine.every((t, i) => t === rec.cards_seen[i])) return null
  const had = rec.cards_seen.length ? `带着 ${rec.cards_seen.length} 张经验卡片` : '没带经验卡片'
  const got = mine.length ? `给了 ${mine.length} 张` : '一张也没给'
  return `录制时技术负责人${had}；这一次${got}：它的计划照录，是照录制时那几张卡片写的。`
}

// ── 探索二：每次请求带多少字（samples.json，这一关的参考运行）──────────────────

export type PartKind = 'fixed' | 'source' | 'measure' | 'memory' | 'other'

export interface ContextPart {
  kind: PartKind
  label: string
  chars: number
}

export type Role = 'plan' | 'implement' | 'remember'

export interface TeamRequest {
  role: Role
  round: number
  /** 工程师的请求：派的哪个方向 */
  key: string | null
  /** 这次请求之前验证过几个候选 */
  verified: number
  chars: number
  parts: ContextPart[]
}

export interface SoloRequest {
  /** 对话里已经有几个候选 */
  candidates: number
  chars: number
  parts: ContextPart[]
}

export interface ContextRun {
  team: TeamRequest[]
  solo: SoloRequest[]
}

export const CONTEXT: Readonly<Record<TraceRoute, ContextRun>> = samples.routes as unknown as Record<TraceRoute, ContextRun>
export const CONTEXT_NOTE: string = samples.note

/** 三个角色的名字（同 multiagent._ROLE_NAMES）。 */
export const ROLE_NAMES: Readonly<Record<Role, string>> = { plan: '技术负责人 · 定方向', implement: '工程师 · 写源码', remember: '技术负责人 · 写记忆' }

/** 段的种类在图例里叫什么。 */
export const PART_KINDS: readonly { kind: PartKind; label: string }[] = [
  { kind: 'fixed', label: '固定的说明' },
  { kind: 'source', label: '源码' },
  { kind: 'measure', label: '测量和观察' },
  { kind: 'memory', label: '计划和记忆' },
  { kind: 'other', label: 'JSON 格式' },
]

/** 一份请求里某一种段加起来多少字。 */
export function kindChars(parts: readonly ContextPart[], kind: PartKind): number {
  return parts.filter((p) => p.kind === kind).reduce((sum, p) => sum + p.chars, 0)
}

export interface ContextStats {
  /** 团队每个角色的请求在多少字之间 */
  roles: Record<Role, { count: number; min: number; max: number }>
  teamMax: number
  /** 单 Agent 第 1 次、最后一次请求的字数，每多一个候选平均多几个字 */
  soloFirst: number
  soloLast: number
  soloStep: number
  candidates: number
}

export function contextStats(run: ContextRun): ContextStats {
  const roles = {} as ContextStats['roles']
  for (const role of Object.keys(ROLE_NAMES) as Role[]) {
    const sizes = run.team.filter((r) => r.role === role).map((r) => r.chars)
    roles[role] = { count: sizes.length, min: Math.min(...sizes), max: Math.max(...sizes) }
  }
  const first = run.solo[0].chars
  const last = run.solo[run.solo.length - 1].chars
  const candidates = run.solo.length - 1
  return {
    roles, teamMax: Math.max(...run.team.map((r) => r.chars)), soloFirst: first, soloLast: last,
    soloStep: candidates ? (last - first) / candidates : 0, candidates,
  }
}

/** 字数写成「1,583 字」「1.6k」两种。 */
export const charsText = (n: number) => `${n.toLocaleString('en-US')} 字`

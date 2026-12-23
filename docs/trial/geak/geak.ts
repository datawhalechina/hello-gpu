/**
 * 3-12 GEAK 剖析与复现：三段探索里的数据和规则（纯函数，单测在 scripts/tests/trial-geak.test.mjs）。
 *
 * 一手资料是 GEAK v4.3.0（https://github.com/AMD-AGI/GEAK/tree/v4.3.0，Apache-2.0）的单 kernel 流程 kernel_workflow：
 * 编排脚本 kernel_lane.js、入口 kernel_workflow.js 和 roles/ 下的角色说明。行号、默认值都按这一版，同 Notebook 的
 * hello_gpu.geak（TR-LAB-12）；单测逐条核对两边引的是同一行、同一段原文。
 *
 * - 探索一 ANATOMY：kernel_workflow 的一轮拆成 11 个环节（同 geak.anatomy()），每个环节另记谁来做：大模型子 Agent，还是
 *   Workflow 的代码；3-11 的团队同一个环节谁来做。
 * - 探索二 simulate：照 kernel_lane.js 的主循环把一次运行走一遍。读者选预算、TechLead 每轮计划几个方向、每一轮的结果，
 *   这里推出每一轮派几个方向、启动哪些子 Agent（标签同 GEAK 的运行轨迹）、什么时候停。计划和结果是读者选的假设。
 * - 探索三 judgeChain：一个候选从工程师自报到你的复测，每一道关按什么规则判；数是读者选的示意值，★2、★3 用 LabCard
 *   同一个求值器（lab.ts 的 judgeStars）和大纲里的 lab.stars。
 */
import { judgeStars, type LabStar, type StarVerdict } from '../../course/lab.ts'

export const STAGE_ID = 'trial-geak'

// ── 钉的版本（同 hello_gpu.geak）──────────────────────────────────────────

export const GEAK_REPO = 'https://github.com/AMD-AGI/GEAK'
/** GitHub 上的 v4.3.0 release（2026-11-16 发布）。 */
export const GEAK_REF = 'v4.3.0'
/** Notebook 在容器里装的 Claude Code（GEAK 要 2.1.177 或更新）。 */
export const CLAUDE_VERSION = '2.1.310'
/** Notebook 用的容器镜像（Docker Hub 上的 rocm/pytorch）。 */
export const IMAGE = 'rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0'
/** 官方示例任务：examples/tasks/knn。 */
export const TASK = 'knn'

/** v4.3.0 源码里某个文件（某一行）的 GitHub 地址。 */
export function geakUrl(file: string, line?: number): string {
  return `${GEAK_REPO}/blob/${GEAK_REF}/${file}${line ? `#L${line}` : ''}`
}

/** v4.3.0 源码里某个目录的 GitHub 地址。 */
export function geakTree(path: string): string {
  return `${GEAK_REPO}/tree/${GEAK_REF}/${path}`
}

export const LANE = 'kernel_workflow/kernel_lane.js'

/**
 * kernel_lane.js 的默认值：预算 6 个方向（第 78 行）；赢家比累计最优快 2% 以上才换上（第 84 行）；候选要比起点快
 * （第 92–95 行，1.0）；连续 2 轮没进展就停（第 442 行）；deep_explore 一个方向算 2（第 115 行）；Director 的结果比
 * TechLead 报的低 10% 以上标 flagged（roles/director.md 第 346 行）。
 */
export const DEFAULTS = {
  budget: 6,
  minImprove: 0.02,
  candidateFloor: 1.0,
  maxNoImprove: 2,
  deepCost: 2,
  directorTolerance: 0.1,
} as const

/** Notebook 给的小预算：geak.Run(budget=2)。 */
export const NOTEBOOK_BUDGET = 2

/** 3-11 团队的参数（同 multiagent.Team 的默认值；单测和 3-11 的 team.ts 核对）。 */
export const TEAM = { budget: 6, width: 2, patience: 2, pairs: 30 } as const

/** 官方示例 knn 的任务脚本 scripts/task_runner.py：5 个形状校验；每个形状 3 种用法计时，一共 15 个用例。 */
export const KNN = {
  /** (B, N, M, k)：批数、点数、查询点数、留几个最近的。 */
  shapes: [[2, 64, 16, 3], [4, 256, 64, 5], [8, 1024, 128, 5], [2, 2048, 256, 10], [4, 512, 512, 3]],
  layouts: ['standard', 'transposed', 'self_query'],
  /** 每个用例先空跑 10 次，再连跑 100 次取平均（GPU 事件计时）。 */
  warmup: 10,
  iters: 100,
  /** kernel 里每个线程的堆开了 100 格：k 最大到 100。 */
  heap: 100,
} as const

export const KNN_CASES = KNN.shapes.length * KNN.layouts.length

// ── 探索一：kernel_workflow 的一轮 ──────────────────────────────────────────

/** 一个环节由谁来做：大模型（子 Agent 或角色）、代码、两样都有、没有这一环。 */
export type Doer = 'agent' | 'code' | 'both' | 'none'

export const DOER_NAMES: Readonly<Record<Doer, string>> = {
  agent: '大模型',
  code: '代码',
  both: '代码 + 大模型',
  none: '没有这一环',
}

/** 引的一行源码：文件、行号、这一行里的一段原文（同 hello_gpu.geak 的 _Step.where）。 */
export interface Cite {
  file: string
  line: number
  quote: string
}

export interface AnatomyStep {
  /** 环节名，同 geak.anatomy() 的「环节」列。 */
  name: string
  /** GEAK 怎么做。 */
  geak: string
  where: readonly Cite[]
  geakBy: Doer
  /** GEAK 里做这一环的是谁。 */
  geakWho: string
  /** 3-11 的团队怎么做。 */
  team: string
  teamBy: Doer
  teamWho: string
}

const TECH_LEAD_MD = 'kernel_workflow/roles/tech_lead.md'
const DIRECTOR_MD = 'kernel_workflow/roles/director.md'

export const ANATOMY: readonly AnatomyStep[] = [
  {
    name: '定方向',
    geak: 'TechLead 读测量、洞察黑板和假设台账，定这一轮互不重叠的方向（角色说明要它每轮约 2–3 个），或者说停。',
    where: [
      { file: LANE, line: 2934, quote: "roleAgent('tech_lead', 'plan_round'" },
      { file: TECH_LEAD_MD, line: 209, quote: '~2–3 directions' },
    ],
    geakBy: 'agent',
    geakWho: 'TechLead（子 Agent）',
    team: `技术负责人每轮最多 ${TEAM.width} 个方向，或者说停。`,
    teamBy: 'agent',
    teamWho: '技术负责人（大模型）',
  },
  {
    name: '派活、扣预算',
    geak: '代码把方向截到剩余的预算；一个方向算 1，deep_explore 算 2，并且那一轮只派它。',
    where: [
      { file: LANE, line: 2987, quote: 'plan.directions.slice(0, remaining)' },
      { file: LANE, line: 2999, quote: 'DEEP_COST : 1' },
    ],
    geakBy: 'code',
    geakWho: 'Workflow（kernel_lane.js）',
    team: '编排器只派预算够的方向，一个算 1。',
    teamBy: 'code',
    teamWho: '编排器（Python）',
  },
  {
    name: '改源码',
    geak: '专职工程师（algorithm、memory、compute、host_runtime，或 deep_explore）在自己的工作区里改、编译、测，交回自报的加速比和补丁。',
    where: [{ file: LANE, line: 3079, quote: "${isDeep ? 'deep' : 'eng'} ${d.id}:${d.specialty}" }],
    geakBy: 'agent',
    geakWho: '专职工程师（子 Agent，带工具）',
    team: '工程师只交一份完整源码，自己不编译、不测。',
    teamBy: 'agent',
    teamWho: '工程师（大模型，没有工具）',
  },
  {
    name: '验证',
    geak: 'verify_engineer 在干净的工作区重放补丁，照 COMMANDMENT 跑校验和全部计时用例，和真起点比几何平均。工程师自报的数不算。',
    where: [{ file: LANE, line: 3118, quote: "roleAgent('verify_engineer', 'verify'" }],
    geakBy: 'agent',
    geakWho: 'verify_engineer（子 Agent，带工具）',
    team: '七种形状校验，再和这一轮开始时的当前版本在一个进程里配对测。',
    teamBy: 'code',
    teamWho: '验证（hello_gpu 的代码）',
  },
  {
    name: '哪些算数',
    geak: 'verify 说 verified、校验 pass、加速比大于 1.0（比起点快）。',
    where: [
      { file: LANE, line: 3157, quote: "says(r.ver.status, 'verified')" },
      { file: LANE, line: 3158, quote: "says(r.ver.correctness, 'pass')" },
    ],
    geakBy: 'code',
    geakWho: 'Workflow（kernel_lane.js）',
    team: '配对改进的中位数超出噪声带才收下。',
    teamBy: 'code',
    teamWho: '编排器（Python）',
  },
  {
    name: '合并',
    geak: '两个以上算数时，Integrator 试着把它们合成一版；比单个最好的还快，才进候选。',
    where: [
      { file: LANE, line: 3202, quote: 'if (verified.length >= 2)' },
      { file: LANE, line: 3221, quote: 'integPrim > Math.max(' },
    ],
    geakBy: 'agent',
    geakWho: 'Integrator（子 Agent，带工具）',
    team: '没有：一轮只换上一个。要合两处改动，下一轮派一个方向。',
    teamBy: 'none',
    teamWho: '—',
  },
  {
    name: '换不换',
    geak: '候选按重测的加速比排序，最快的比累计最优快 2%（min_improve）以上才换上；提交进标准工作区那一下，另派一个子 Agent 跑 git。',
    where: [
      { file: LANE, line: 3232, quote: 'candidates.sort((a, b) => b.geomean - a.geomean)' },
      { file: LANE, line: 3234, quote: 'winner.geomean > cumulative * (1 + MIN_IMPROVE)' },
      { file: LANE, line: 84, quote: ': 0.02' },
    ],
    geakBy: 'code',
    geakWho: 'Workflow（kernel_lane.js）',
    team: '收下的里配对改进最大的那个，收下就换。',
    teamBy: 'code',
    teamWho: '编排器（Python）',
  },
  {
    name: '停',
    geak: '预算用完、连续 2 轮没进展，就不再开新的一轮；还在预算里时，TechLead 也可以说停。',
    where: [
      { file: LANE, line: 2862, quote: 'dispatched < BUDGET && noImprove < MAX_NO_IMPROVE' },
      { file: LANE, line: 442, quote: ': 2, 10)' },
      { file: LANE, line: 2978, quote: 'plan.stop' },
    ],
    geakBy: 'code',
    geakWho: 'Workflow（kernel_lane.js）',
    team: `预算用完、连续 ${TEAM.patience} 轮没换上，就停；还在预算里时，技术负责人也可以说停。`,
    teamBy: 'code',
    teamWho: '编排器（Python）',
  },
  {
    name: '记忆',
    geak: '每轮 TechLead 重写洞察黑板、往假设台账追加几行，结论（confirmed、partial、dead_end）也是它写。',
    where: [
      { file: LANE, line: 3577, quote: "roleAgent('tech_lead', 'update_memory'" },
      { file: LANE, line: 3591, quote: 'history.insights = mem.insights' },
      { file: LANE, line: 3592, quote: 'history.ledger.concat(mem.ledger)' },
    ],
    geakBy: 'agent',
    geakWho: 'TechLead（子 Agent）',
    team: '台账的结论由编排器按验证的数写；教训和黑板由技术负责人写，黑板每条要指向台账。',
    teamBy: 'both',
    teamWho: '编排器写结论，技术负责人写教训和黑板',
  },
  {
    name: '最后一关',
    geak: 'Director 从原始任务新建工作区，重放 final_patch，和真起点比；比 TechLead 报的低 10% 以上，标 flagged。',
    where: [
      { file: LANE, line: 3699, quote: "roleAgent('director', 'validate'" },
      { file: DIRECTOR_MD, line: 346, quote: 'Director LOWER than claim by >10%' },
    ],
    geakBy: 'agent',
    geakWho: 'Director（子 Agent，带工具）',
    team: '复测：新进程里，最终版本和起点配对测。',
    teamBy: 'code',
    teamWho: 'team.finish()（hello_gpu 的代码）',
  },
  {
    name: '在 RX 9070 XT 上',
    geak: 'GEAK 按型号名认卡。RX 9070 XT 是 gfx1201，却不是 R9700：屋顶线记为 unknown-device-not-r9700，提到峰值、屋顶的方向被代码滤掉；整个 gfx1201 一族都不读专家技能和学到的卡片。',
    where: [
      { file: LANE, line: 2351, quote: "'unknown-device-not-r9700'" },
      { file: LANE, line: 2961, quote: "ROOFLINE_STATUS.startsWith('unknown')" },
      { file: LANE, line: 2360, quote: 'USE_LEARNED_READ = false' },
    ],
    geakBy: 'code',
    geakWho: 'Workflow（kernel_lane.js）',
    team: '没有这一环：团队不认型号，屋顶是在你的卡上现量的拷贝一遍 x。',
    teamBy: 'none',
    teamWho: '—',
  },
]

export type Side = 'geak' | 'team'

/** 一方的 11 个环节里，大模型、代码、两样都有、没有各几处。 */
export function doerCounts(side: Side): Record<Doer, number> {
  const counts: Record<Doer, number> = { agent: 0, code: 0, both: 0, none: 0 }
  for (const step of ANATOMY) counts[side === 'geak' ? step.geakBy : step.teamBy] += 1
  return counts
}

/** 引文的短写法：kernel_lane.js:2934。 */
export function citeLabel(cite: Cite): string {
  return `${cite.file.split('/').pop()}:${cite.line}`
}

// ── 探索二：一次运行的预算循环 ──────────────────────────────────────────────

/** TechLead 每轮计划几个方向：1–3 个专职方向，或者一个 deep_explore。 */
export type PlanChoice = 1 | 2 | 3 | 'deep'
/** 每一轮的结果：换上了；算数，但没比累计最优快 2%；verify 一个都没算数。 */
export type RoundOutcome = 'commit' | 'flat' | 'fail'
export type StopBy = 'budget' | 'no_improve'

export interface LoopOptions {
  budget: number
  plan: PlanChoice
  outcome: RoundOutcome
}

/** 一段子 Agent 会话（标签同 GEAK 的运行轨迹）；cost 是它花掉的预算，只有工程师那几段不是 0。 */
export interface Session {
  label: string
  who: string
  cost: number
}

/** 时间线上的一项：一段子 Agent 会话，或者 Workflow 的代码做的一个决定。 */
export type LoopEvent = ({ kind: 'agent' } & Session) | { kind: 'code'; text: string }

export interface LoopRound {
  round: number
  /** TechLead 计划了几个方向、代码派出去几个。 */
  planned: number
  sent: number
  /** 这一轮花的预算，派完以后一共花了多少。 */
  cost: number
  spent: number
  committed: boolean
  /** 这一轮结束时，连续没进展的轮数。 */
  noImprove: number
  events: LoopEvent[]
}

export interface LoopRun {
  start: Session[]
  rounds: LoopRound[]
  end: Session[]
  /** 只在 Director 收下、确实变快时才有的一段：写一张经验卡片。 */
  maybe: Session | null
  stop: StopBy
  /** 一定会启动的子 Agent 会话数（不算 maybe）。 */
  sessions: number
  /** 花预算的会话（工程师）数。 */
  paid: number
  spent: number
}

/** 专职工程师的专长按这个顺序填：TechLead 实际挑哪几个是它的判断，这里只是示意。 */
export const SPECIALTIES = ['algorithm', 'memory', 'compute'] as const

/**
 * 开头的四段（kernel_lane.js 第 2295、2438、2458、2476 行）：Director 建评测环境、TechLead 分析、benchmark_engineer
 * 写 COMMANDMENT 并量起点、profile_engineer 看起点的瓶颈。默认不开的 Research，和在 gfx1201 上不做的 warm start 不算。
 */
export const START: readonly Session[] = [
  { label: 'director:setup', who: 'Director 建评测环境、认卡', cost: 0 },
  { label: 'tech_lead:analyze', who: 'TechLead 读 kernel、写路线图', cost: 0 },
  { label: 'benchmark_engineer', who: '写 COMMANDMENT，量起点', cost: 0 },
  { label: 'profile_engineer:baseline', who: '看起点的瓶颈', cost: 0 },
]

/**
 * 收尾的三段：TechLead 写报告和最终补丁（kernel_lane.js 第 3687 行），Director 验收（第 3699 行），入口脚本再派一个
 * 子 Agent 把用量写成文件（kernel_workflow.js 第 111 行）。
 */
export const END: readonly Session[] = [
  { label: 'tech_lead:report', who: 'TechLead 写报告和 final_patch', cost: 0 },
  { label: 'director:validate', who: 'Director 从原始任务重放、和真起点比', cost: 0 },
  { label: 'file_writer:persist_llm_stats', who: '把这次的用量写成文件', cost: 0 },
]

/** Director 收下、最终加速比大于 1 时（kernel_lane.js 第 3742 行）：写一张经验卡片。 */
export const LEARN: Session = { label: 'update_experience', who: '写一张经验卡片（Director 收下、确实变快才有）', cost: 0 }

/**
 * 照 kernel_lane.js 的主循环（第 2862 行起）走一遍：预算还有、连续没进展不到 2 轮，就开新的一轮；TechLead 计划的方向
 * 截到剩余预算（deep_explore 只派它一个，算 2）；每个方向一段工程师、一段 verify；两个以上算数派 Integrator；赢家
 * 比累计最优快 2% 以上派一段提交、一段重新看瓶颈；每轮写一次记忆、清一次磁盘。停下以后先判预算，再判连续没进展
 * （同第 3933–3934 行）。TechLead 说停不在这里：它只会让运行更早停。
 */
export function simulate({ budget, plan, outcome }: LoopOptions): LoopRun {
  if (!Number.isInteger(budget) || budget < 1) throw new Error(`预算要是正整数，现在是 ${budget}`)
  const rounds: LoopRound[] = []
  let spent = 0
  let noImprove = 0
  while (spent < budget && noImprove < DEFAULTS.maxNoImprove) {
    const round = rounds.length + 1
    const remaining = budget - spent
    const events: LoopEvent[] = [{ kind: 'agent', label: `tech_lead:plan r${round}`, who: 'TechLead 定方向', cost: 0 }]
    const deep = plan === 'deep'
    const planned = deep ? 1 : plan
    const sent = Math.min(planned, remaining)
    const cost = deep ? DEFAULTS.deepCost : sent
    events.push({
      kind: 'code',
      text: deep
        ? `deep_explore 这一轮只派它一个，花 ${DEFAULTS.deepCost} 个预算`
        : sent < planned
          ? `计划了 ${planned} 个，预算只剩 ${remaining} 个，截成 ${sent} 个`
          : `派 ${sent} 个，预算还剩 ${remaining - sent} 个`,
    })
    for (let i = 0; i < sent; i++) {
      const id = `r${round}_d${i}`
      const specialty = deep ? 'deep_explore' : SPECIALTIES[i % SPECIALTIES.length]
      events.push({ kind: 'agent', label: `${deep ? 'deep' : 'eng'} ${id}:${specialty}`, who: deep ? '深挖工程师改源码' : '专职工程师改源码', cost: deep ? DEFAULTS.deepCost : 1 })
      events.push({ kind: 'agent', label: `verify ${id}`, who: 'verify 重测', cost: 0 })
    }
    const counted = outcome === 'fail' ? 0 : sent
    if (counted >= 2) {
      events.push({ kind: 'code', text: `${counted} 个算数，派 Integrator 试着合并` })
      events.push({ kind: 'agent', label: `integrate r${round}`, who: 'Integrator 合并', cost: 0 })
    }
    const committed = outcome === 'commit'
    if (committed) {
      events.push({ kind: 'code', text: `最快的比累计最优快 ${pct(DEFAULTS.minImprove)} 以上，换上` })
      events.push({ kind: 'agent', label: `commit r${round}`, who: '把赢家的补丁提交进标准工作区', cost: 0 })
      events.push({ kind: 'agent', label: `reprofile r${round}`, who: '重新看换上以后的瓶颈', cost: 0 })
      noImprove = 0
    } else {
      noImprove += 1
      events.push({
        kind: 'code',
        text: outcome === 'flat'
          ? `最快的没比累计最优快 ${pct(DEFAULTS.minImprove)}，不换；连续没进展 ${noImprove} 轮`
          : `一个都不算数，不换；连续没进展 ${noImprove} 轮`,
      })
    }
    events.push({ kind: 'agent', label: `tech_lead:memory r${round}`, who: 'TechLead 写黑板和台账', cost: 0 })
    events.push({ kind: 'agent', label: `storage:reclaim r${round}`, who: '清掉用不着的副本，腾磁盘', cost: 0 })
    spent += cost
    rounds.push({ round, planned, sent, cost, spent, committed, noImprove, events })
  }
  const stop: StopBy = spent >= budget ? 'budget' : 'no_improve'
  const agents = rounds.flatMap((r) => r.events.filter((e): e is Extract<LoopEvent, { kind: 'agent' }> => e.kind === 'agent'))
  return {
    start: [...START],
    rounds,
    end: [...END],
    maybe: rounds.some((r) => r.committed) ? LEARN : null,
    stop,
    sessions: START.length + agents.length + END.length,
    paid: agents.filter((a) => a.cost > 0).length,
    spent,
  }
}

export const STOP_NAMES: Readonly<Record<StopBy, string>> = {
  budget: '预算用完',
  no_improve: `连续 ${DEFAULTS.maxNoImprove} 轮没进展`,
}

/** 0.02 → 2%。 */
export function pct(value: number): string {
  return `${Number((value * 100).toFixed(1))}%`
}

// ── 一轮的收尾（热身和探索三用；同 hello_gpu.geak.settle，也是挑战的参考答案）───────────

/** 一轮里的一条候选：工程师自报 claimed，verify 的 status、correctness 和重测 verified（和真起点比的几何平均）。 */
export interface Candidate {
  id: string
  claimed: number
  status: string
  correctness: string
  verified: number
}

/** 算不算数：verify 说 verified、校验 pass、比起点快（kernel_lane.js 第 3157–3158 行；它的 says 不分大小写，包含这个词就算）。 */
export function counts(c: Candidate): boolean {
  return c.status.toLowerCase().includes('verified') && c.correctness.toLowerCase().includes('pass') && c.verified > DEFAULTS.candidateFloor
}

/**
 * GEAK 一轮的收尾（kernel_lane.js 第 3157–3234 行）：只算 verify 重测过、算对了、比起点快的；挑重测最快的当赢家，
 * 不看工程师自报；赢家比累计最优 best 快 minImprove 以上才换上。
 */
export function settle(results: readonly Candidate[], best: number, minImprove: number = DEFAULTS.minImprove): { winner: Candidate | null; commit: boolean } {
  const counted = results.filter(counts)
  const winner = counted.reduce<Candidate | null>((top, c) => (top === null || c.verified > top.verified ? c : top), null)
  return { winner, commit: winner !== null && winner.verified > best * (1 + minImprove) }
}

/** 热身的一轮：同 Notebook 挑战里 check_settle 的第一个样例（数是编的；单测核对两边一样）。 */
export const WARMUP: { best: number; results: readonly Candidate[] } = {
  best: 1.0,
  results: [
    { id: 'd0', claimed: 3.0, status: 'verified', correctness: 'pass', verified: 1.2 },
    { id: 'd1', claimed: 1.5, status: 'verified', correctness: 'pass', verified: 1.4 },
  ],
}

// ── 探索三：四个数，谁说了算 ──────────────────────────────────────────────

/** 一个候选从计划到你的复测的几个数（加速比，相对真起点）。 */
export interface Chain {
  /** TechLead 计划里写的预期。 */
  expected: number
  /** 工程师自报。 */
  claimed: number
  /** verify 重测。 */
  verified: number
  /** Director 复核。 */
  director: number
  /** 你在容器里的复测（起点 ÷ GEAK 的最终版本）。 */
  yours: number
}

export interface ChainVerdict {
  /** verify 的数算不算：比起点快（大于 1.0）。 */
  counts: boolean
  /** 换不换：第 1 轮的累计最优是起点 1.0，要快 2% 以上。 */
  committed: boolean
  /** TechLead 的最终报告：照最后换上的那一版的重测写；没换上就是起点 1.0。 */
  reported: number
  /** Director 收下（accepted）还是标出来（flagged）；没换上时没有可验的补丁，是 null。 */
  director: 'accepted' | 'flagged' | null
  /** Director 的门槛：报的 × 0.9。 */
  directorLine: number
  /** ★2、★3 的判定（LabCard 的求值器）；没换上时是空的。 */
  stars: StarVerdict[]
}

/**
 * 每一道关的规则：verify 的数照 settle 判（大于 1.0 才算，比累计最优快 2% 以上才换；第 1 轮的累计最优是起点 1.0）；
 * Director 比 TechLead 报的低 10% 以上标 flagged（director.md 第 346 行）；★2、★3 按大纲的 lab.stars 判你的复测。
 * stars 传大纲里 trial-geak 的 lab.stars（三条）；这里只判后两条，★1 看的是挑战里写的收尾，和这几个数无关。
 */
export function judgeChain(chain: Chain, stars: readonly LabStar[]): ChainVerdict {
  const candidate: Candidate = { id: 'd0', claimed: chain.claimed, status: 'verified', correctness: 'pass', verified: chain.verified }
  const { winner, commit: committed } = settle([candidate], DEFAULTS.candidateFloor)
  const reported = committed ? chain.verified : DEFAULTS.candidateFloor
  const directorLine = reported * (1 - DEFAULTS.directorTolerance)
  if (!committed) return { counts: winner !== null, committed, reported, director: null, directorLine, stars: [] }
  const credential = { metrics: { start_ms: chain.yours, median_ms: 1, speedup: chain.yours, geak_speedup: chain.director } }
  return {
    counts,
    committed,
    reported,
    director: chain.director >= directorLine ? 'accepted' : 'flagged',
    directorLine,
    stars: judgeStars(stars.slice(1), credential),
  }
}

/** 1.3 → 1.30×。 */
export function times(value: number): string {
  return `${value.toFixed(2)}×`
}

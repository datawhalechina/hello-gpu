/**
 * 录好的 Agent 轨迹（version 1）：hello_gpu.agentlab 定的格式（FG-LAB-12）。AgentRun.save() 存、agentlab.replay() 读，
 * 两份示意轨迹放在 docs/course/agent/trajectories/<关卡 id>-<路线>.json。AgentConsole 的回放模式（AgentTrace.vue）照它
 * 一步一步放「思考 → 行动 → 观察」。
 *
 * - trajectoryProblems：格式检查，同 agentlab.load_trajectory 的通用部分；各关自己的约定（例如 2-13 交候选要写 note）
 *   由 Python 那边查，这里只认出 note 是不是字符串。
 * - observationText：观察的说明句。观察里有 message 就用它（在线运行存下的观察都有）；示意轨迹只留了和平台无关的字段，
 *   没有 message，就照 agentlab 的写法（_check_failure、_hip_compile_failure、_build_triton）由字段拼出来，缺的字段不写。
 * - changedLines：这一步的源码比上一步改了哪几行，同 agentlab 回放时打印的 difflib.unified_diff（n=0）：
 *   每一处改动先列删掉的行，再列加上的行。
 *
 * 纯 TS，不碰 Vue 和浏览器，node --test 直接 import（scripts/tests/course-agent-trajectory.test.mjs）。
 */

export type TraceRoute = 'hip' | 'triton'

export const TRACE_ROUTES: readonly TraceRoute[] = ['hip', 'triton']

export const ROUTE_LABELS: Readonly<Record<TraceRoute, string>> = { hip: 'HIP 路线', triton: 'Triton 路线' }

/** 工具交回的观察：一个 JSON 对象。ok 一定有；失败时 stage、reason 说停在哪一步、为什么，其余字段指出位置。 */
export interface TraceObservation {
  ok: boolean
  [field: string]: unknown
}

export interface TraceStep {
  /** Agent 这一步的思考（示意轨迹是人照观察写的） */
  thought: string
  /** 调用的工具 */
  tool: string
  /** 这一步交的完整源码；在线运行时大模型的参数不合规，这一步照样记下来，source 是空串 */
  source: string
  observation: TraceObservation
  /** 2-13 交候选（propose）的那几步：一句话说明改了什么 */
  note?: string
}

export interface Trajectory {
  version: 1
  /** 哪一关的轨迹（outline.json 的关卡 id） */
  stage: string
  task: string
  route: TraceRoute
  /** true：示意轨迹，思考是人照工具的观察写的；false：大模型在真卡上录的 */
  illustrative: boolean
  note?: string
  model?: string | null
  recorded_at?: string | null
  /** 交给 Agent 的任务说明 */
  goal?: string
  /** 起点的源码 */
  start: string
  steps: TraceStep[]
  /** Agent 交上来的源码（没交出通过校验的源码时是 null）和它最后说的话 */
  final: { source: string | null; report: string }
}

/** 步骤的中文名，同 agentlab 的 _STAGE_NAMES。 */
export const STAGE_NAMES: Readonly<Record<string, string>> = {
  call: '调用',
  start: '启动',
  compile: '编译',
  check: '校验',
  bench: '计时',
  measure: '测量',
  analyze: '分析',
  pair: '配对计时',
  report: '复测',
}

/** 轨迹的格式哪里不对，一条一句；格式对时是空数组。 */
export function trajectoryProblems(data: unknown): string[] {
  // JSON 读进来的，什么都可能是：只按名字取字段再查类型，数组、null 取出来都是 undefined
  const t = data as Partial<Record<keyof Trajectory, unknown>> | null
  if (typeof t !== 'object' || t === null || t.version !== 1) return ['不是 version 1 的轨迹']
  const problems: string[] = []
  if (typeof t.stage !== 'string' || !t.stage) problems.push('stage 要写关卡 id')
  if (!TRACE_ROUTES.includes(t.route as TraceRoute)) problems.push('route 要是 "hip" 或 "triton"')
  if (typeof t.illustrative !== 'boolean') problems.push('illustrative 要写 true 或 false')
  if (typeof t.start !== 'string' || !t.start.trim()) problems.push('start 要是起点的源码')
  const steps: unknown[] = Array.isArray(t.steps) ? t.steps : []
  if (!steps.length) problems.push('steps 至少要有一步')
  steps.forEach((raw, index) => {
    const step = raw as Partial<Record<keyof TraceStep, unknown>> | null
    const observation = step?.observation as { ok?: unknown } | null | undefined
    if (typeof step?.thought !== 'string' || typeof step.tool !== 'string' || !step.tool || typeof step.source !== 'string'
      || typeof observation !== 'object' || observation === null || typeof observation.ok !== 'boolean') {
      problems.push(`第 ${index + 1} 步要有 thought、tool、source（字符串）和带 ok 的 observation`)
    } else if (step.note !== undefined && typeof step.note !== 'string') {
      problems.push(`第 ${index + 1} 步的 note 要是字符串`)
    }
  })
  const final = t.final as { source?: unknown; report?: unknown } | null | undefined
  if (typeof final?.report !== 'string' || !(final.source === null || typeof final.source === 'string')) {
    problems.push('final 要写 source（源码或 null）和 report')
  }
  return problems
}

export function stageName(stage: unknown): string {
  if (typeof stage !== 'string' || !stage) return '某一步'
  return STAGE_NAMES[stage] ?? stage
}

const isNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const isText = (value: unknown): value is string => typeof value === 'string' && value !== ''

/** 第一个出错的元素在哪：「第 i 个元素（第 r 行第 c 列）」，缺哪个字段就少写哪一段。 */
function elementText(o: TraceObservation): string {
  if (!isNumber(o.index)) return '有元素'
  const cell = isNumber(o.row) && isNumber(o.col) ? `（第 ${o.row} 行第 ${o.col} 列）` : ''
  return `第 ${o.index} 个元素${cell}`
}

/** 失败的观察说了什么。照 agentlab 的写法；观察里有 message 就直接用它。 */
function failureMessage(o: TraceObservation): string {
  if (isText(o.message)) return o.message
  const where = isText(o.shape) ? `${o.shape} 上` : ''
  const said = isText(o.error) ? `：${o.error}` : ''
  switch (o.reason) {
    case 'wrong_value':
    case 'not_finite': {
      let text = `${where}${elementText(o)}开始不对`
      if (o.expected !== undefined && o.got !== undefined) text += `：应为 ${String(o.expected)}，算出 ${String(o.got)}`
      if (isNumber(o.bad) && isNumber(o.of)) text += `；${o.of} 个里有 ${o.bad} 个不对`
      return text
    }
    case 'out_of_bounds': {
      const sides = ([['前面', o.before], ['后面', o.after]] as const)
        .filter(([, count]) => isNumber(count) && count > 0)
        .map(([side, count]) => `${side} ${count as number} 个`)
        .join('、')
      let text = `${where}写到了输出外面`
      if (sides) text += `：out ${sides}位置被改写`
      if (isNumber(o.first) && isNumber(o.last)) {
        text += `（out[${o.first}] 到 out[${o.last}]${isNumber(o.of) ? `，out 一共 ${o.of} 个元素` : ''}）`
      }
      return text
    }
    case 'unwritten': {
      const count = isNumber(o.missing) ? `${o.missing} 个元素` : '元素'
      const first = isNumber(o.index) ? `（第一个是第 ${o.index} 个）` : ''
      return `${where}有 ${count}没写到${first}`
    }
    case 'compile_error':
      return isNumber(o.line) ? `第 ${o.line} 行编译出错${said}` : `编译出错${said}`
    case 'syntax':
      return isNumber(o.line) ? `第 ${o.line} 行有语法错误${said}` : `有语法错误${said}`
    case 'signature':
      return `入口的名字或参数和约定的不一样${said}`
    case 'load_error':
      return `运行源码的顶层代码时出错${said}`
    case 'missing_entry':
      return '源码里没有约定的入口'
    case 'exception':
      return `${where}${isNumber(o.line) ? `第 ${o.line} 行` : ''}运行出错${said}`
    case 'crashed':
      return `进程退出了${isNumber(o.exit_code) ? `（退出码 ${o.exit_code}）` : ''}，没有交回结果`
    case 'timeout':
      return `${isNumber(o.limit_s) ? `超过 ${o.limit_s} 秒` : '太久'}没有结束，进程被结束了`
    case 'environment':
      return '工具没能运行，不是源码的错'
    case 'bad_arguments':
      return '参数只能是 {"source": 完整源码}'
    case 'unknown_tool':
      return '没有这个工具'
    default:
      return isText(o.reason) ? `reason 是 ${o.reason}` : '没有写原因'
  }
}

/** 成功的观察说了什么：过了几种形状、在哪个形状上计了时、分析的结论。 */
function successMessage(o: TraceObservation): string {
  const shapes = isNumber(o.passed) && isNumber(o.total) ? `${o.passed}/${o.total} 种形状都对` : ''
  if (o.stage === 'compile') return '编译通过'
  if (o.stage === 'check') return shapes || '校验通过'
  if (o.stage === 'bench' || o.stage === 'measure') {
    const timed = isText(o.shape) ? `在 ${o.shape} 上计了时` : '计了时'
    const median = isNumber(o.median_ms) ? `，耗时中位数 ${o.median_ms} ms` : ''
    return [shapes, timed].filter(Boolean).join('，') + median
  }
  if (o.stage === 'pair') return isNumber(o.pairs) ? `配对计时做完了：${o.pairs} 对` : '配对计时做完了'
  if (isNumber(o.vs_torch) || isNumber(o.vs_copy)) {
    const parts = [
      isNumber(o.vs_torch) ? `vs_torch 是 ${o.vs_torch}` : '',
      isNumber(o.vs_copy) ? `vs_copy 是 ${o.vs_copy}` : '',
      o.near_roof === true ? '贴近屋顶' : '',
    ].filter(Boolean)
    return `分析：${parts.join('，')}`
  }
  return `${stageName(o.stage ?? o.tool)}通过`
}

/** 一份观察的说明句：成功时说过了什么，失败时说「停在哪一步：为什么、在哪」。 */
export function observationText(o: TraceObservation): string {
  const text = o.ok === true
    ? (isText(o.message) ? o.message : successMessage(o))
    : `停在${stageName(o.stage)}：${failureMessage(o)}`
  // 说明句以句号收尾；message 自己带了标点就不再加
  return /[。！？.!?]$/.test(text) ? text : `${text}。`
}

export interface DiffLine {
  sign: '-' | '+'
  /** 删掉的行是上一版的第几行，加上的行是这一版的第几行 */
  line: number
  text: string
}

/** 按行切开；结尾的换行不算一行（同 Python 的 str.splitlines）。 */
function splitLines(text: string): string[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  if (lines.length && lines[lines.length - 1] === '') lines.pop()
  return lines
}

/** 这一版比上一版改了哪几行：按最长公共子序列对齐，每一处改动先列删掉的行，再列加上的行。 */
export function changedLines(before: string, after: string): DiffLine[] {
  const a = splitLines(before)
  const b = splitLines(after)
  const n = a.length
  const m = b.length
  // keep[i][j]：a 从第 i 行、b 从第 j 行往后，最多能对上几行
  const keep = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      keep[i][j] = a[i] === b[j] ? keep[i + 1][j + 1] + 1 : Math.max(keep[i + 1][j], keep[i][j + 1])
    }
  }
  const out: DiffLine[] = []
  let removed: DiffLine[] = []
  let added: DiffLine[] = []
  const flush = () => {
    out.push(...removed, ...added)
    removed = []
    added = []
  }
  let i = 0
  let j = 0
  while (i < n || j < m) {
    if (i < n && j < m && a[i] === b[j]) {
      flush()
      i++
      j++
    } else if (i < n && (j === m || keep[i + 1][j] >= keep[i][j + 1])) {
      removed.push({ sign: '-', line: i + 1, text: a[i] })
      i++
    } else {
      added.push({ sign: '+', line: j + 1, text: b[j] })
      j++
    }
  }
  flush()
  return out
}

export interface ActionView {
  /** 写成调用的样子，例如 check(source) */
  call: string
  /** 源码怎么样：就是起点、和上一步一样、改了哪几行，或者没交源码 */
  summary: string
  lines: DiffLine[]
}

/** 行动那一条怎么写，同 agentlab 回放时打印的：调用了哪个工具，源码相对起点或上一步改了哪几行。 */
export function actionView(step: Pick<TraceStep, 'tool' | 'source'>, previous: string, first: boolean): ActionView {
  if (!step.source) return { call: `${step.tool}(…)`, summary: '参数不合规，没有交源码', lines: [] }
  const call = `${step.tool}(source)`
  if (step.source === previous) return { call, summary: first ? '源码就是起点' : '源码和上一步一样', lines: [] }
  const lines = changedLines(previous, step.source)
  return { call, summary: `源码相对${first ? '起点' : '上一步'}改了这几行`, lines }
}

/**
 * 3-3 硬件计数器与指令追踪：关卡页三个交互（计数器核对表、指令追踪浏览器、写了几条与执行了几条）用的数据和规则
 * （单测在 scripts/tests/trial-counters-trace.test.mjs）。
 *
 * 数据是 samples.json（scripts/course/trace-samples.py 生成），都来自实验档案馆里这一关的参考运行（RUN.entry）：
 * - counters、trace：动手第一、二段 hg.counters(vector_add, n=n)、hg.thread_trace(vector_add, n=n) 那两次 rocprofv3 的
 *   原始输出（n = 2²⁴，一组 256 个线程）；trace 的 source 是和 hg.isa 的汇编对齐出的单元行号（同 hg.thread_trace）；
 * - asm：Notebook 里的 vector_add、poly、chunks 用参考机器的 hipcc 照 hg.isa 的做法编出的汇编，每条指令一个 wave 执行
 *   几次（runs）。
 *
 * 读 stats CSV、算每个 wave 的周期的办法照 hello_gpu.rocprof（Notebook 里的 hg.thread_trace）：读者把自己卡上的
 * stats_*.csv 贴进浏览器，看到的数和 Notebook 打印的一样。指令的类别照 hello_gpu.assembly 的 _kind（3-2 的 hg.isa）。
 */
import data from './samples.json' with { type: 'json' }

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-counters-trace'

// ── 指令的类别（同 hello_gpu.assembly）──────────────────────────────────────

/** 指令的类别，顺序同 hello_gpu.assembly 的 KINDS（3-2 读懂 ISA 的 isa.ts 也是这一份）。 */
export const KINDS = ['标量运算', '标量访存', '向量运算', '向量访存', 'LDS', '等访存', '调度', '程序控制', '其他'] as const
export type Kind = (typeof KINDS)[number]

const VMEM = ['global_', 'buffer_', 'flat_', 'scratch_', 'image_', 'tbuffer_']
const SMEM = /^(?:s_(?:buffer_)?(?:load|store|atomic|prefetch)|s_(?:dcache|scratch)_|s_atc_probe$|s_mem(?:real)?time$|s_gl1_inv$)/
const SCHEDULE = /^s_(?:delay_alu|wait_alu|waitcnt_depctr|clause|nop|set_inst_prefetch_distance|inst_prefetch|singleuse_vdst|wait_event)$/
const WAIT = /^(?:s_waitcnt(?:_(?:vm|vs|lgkm|exp)cnt)?$|s_wait_\w*cnt$|s_wait_idle$)/
const CONTROL = /^s_(?:branch|cbranch_\w+|endpgm\w*|barrier\w*|setpc_\w+|getpc_\w+|swappc_\w+|call_\w+|rfe_\w+|trap|sendmsg\w*|sleep\w*|setprio|sethalt|icache_inv|code_end|wakeup\w*)$/

/** 指令属于哪一类，按助记符认（同 hello_gpu.assembly._kind）。 */
export function kindOf(op: string): Kind {
  if (VMEM.some((prefix) => op.startsWith(prefix))) return '向量访存'
  if (op.startsWith('ds_')) return 'LDS'
  if (op.startsWith('v_')) return '向量运算'
  if (!op.startsWith('s_')) return '其他'
  if (SCHEDULE.test(op)) return '调度'
  if (WAIT.test(op)) return '等访存'
  if (CONTROL.test(op)) return '程序控制'
  if (SMEM.test(op)) return '标量访存'
  return '标量运算'
}

/**
 * 访存的几类（同 hello_gpu.rocprof 的 MEMORY_KINDS）：发读写、等它们回来。s_endpgm 也算访存：它先隐含一条
 * s_wait_idle，等这个 wave 的读写都做完再结束（RDNA4 指令集手册 16.5 节）。
 */
export const MEMORY_KINDS: readonly Kind[] = ['标量访存', '向量访存', 'LDS', '等访存']

export function isMemory(row: { kind: Kind; op: string }): boolean {
  return MEMORY_KINDS.includes(row.kind) || row.op.startsWith('s_endpgm')
}

// ── stats CSV（rocprofv3 --att 解出的每条指令一行）────────────────────────────

/** stats CSV 的一行：Hitcount、Latency、Stall、Idle 都是追踪到的 wave 加起来的总数，单位是周期（AMD 文档的 Stats CSV）。 */
export interface TraceRow {
  codeobj: number
  vaddr: number
  text: string
  op: string
  kind: Kind
  hitcount: number
  latency: number
  stall: number
  idle: number
  source: string
}

/** 读不了的 stats CSV：message 是现象，reason 是原因，fix 是怎么改（03 第 4 节）。 */
export class StatsError extends Error {
  readonly reason: string
  readonly fix: string
  constructor(symptom: string, reason: string, fix: string) {
    super(symptom)
    this.name = 'StatsError'
    this.reason = reason
    this.fix = fix
  }
}

/** 把 CSV 拆成一行行的格子：双引号里的逗号、换行和 "" 照 RFC 4180；空行不要。 */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  const endRow = () => {
    row.push(field)
    if (row.length > 1 || row[0] !== '') rows.push(row)
    row = []
    field = ''
  }
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"'
        i++
      } else if (ch === '"') {
        quoted = false
      } else {
        field += ch
      }
    } else if (ch === '"') {
      quoted = true
    } else if (ch === ',') {
      row.push(field)
      field = ''
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++
      endRow()
    } else {
      field += ch
    }
  }
  if (field !== '' || row.length) endRow()
  return rows
}

/** 同 hello_gpu.rocprof._int：先当浮点数读再取整，读不出来是 0。 */
function int(text: string): number {
  const value = Number(text)
  return text !== '' && Number.isFinite(value) ? Math.trunc(value) : 0
}

/** 必须有的列（同 hello_gpu.rocprof._STATS_COLUMNS），列名不分大小写；Codeobj、Source 可以没有。 */
export const STATS_COLUMNS = ['vaddr', 'instruction', 'hitcount', 'latency', 'stall', 'idle'] as const

/**
 * 读 stats CSV（同 hello_gpu.rocprof._stats_frame）：注释行（; 开头，例如 kernel 的名字）和标签（: 结尾）不要；
 * 按 code object 和地址排好，就是程序顺序。读不了时抛 StatsError。
 */
export function parseStats(text: string): TraceRow[] {
  const table = parseCsv(text.replace(/^\uFEFF/, ''))
  if (!table.length) {
    throw new StatsError('贴进来的是空的。', '没有读到任何一行。', '在 Notebook 里打印 stats_*.csv 的全文，整段复制过来，第一行是表头。')
  }
  const header = table[0].map((name) => name.trim().toLowerCase())
  const missing = STATS_COLUMNS.filter((name) => !header.includes(name))
  if (missing.length) {
    throw new StatsError(
      '这不像指令追踪解出的 stats CSV。',
      `表头缺少这几列：${missing.join('、')}。`,
      '要贴的是 rocprofv3 --att 解出的 stats_*.csv（第一行是 Codeobj,Vaddr,Instruction,Hitcount,Latency,Stall,Idle,Source），不是计数器的 *_counter_collection.csv。',
    )
  }
  /** 这一行的某一列，空白并成一个空格（同 hello_gpu 的 " ".join(text.split())）；没有这一列是空串。 */
  const at = (cells: string[], name: string) => {
    const index = header.indexOf(name)
    return index < 0 ? '' : (cells[index] ?? '').split(/\s+/).filter(Boolean).join(' ')
  }
  const rows: TraceRow[] = []
  for (const cells of table.slice(1)) {
    const instruction = at(cells, 'instruction')
    if (!instruction || instruction.startsWith(';') || instruction.endsWith(':')) continue
    const op = instruction.split(' ')[0]
    rows.push({
      codeobj: int(at(cells, 'codeobj')), vaddr: int(at(cells, 'vaddr')), text: instruction, op, kind: kindOf(op),
      hitcount: int(at(cells, 'hitcount')), latency: int(at(cells, 'latency')), stall: int(at(cells, 'stall')),
      idle: int(at(cells, 'idle')), source: at(cells, 'source'),
    })
  }
  return rows
    .map((row, index) => ({ row, index }))
    .sort((a, b) => a.row.codeobj - b.row.codeobj || a.row.vaddr - b.row.vaddr || a.index - b.index)
    .map(({ row }) => row)
}

/** 一条指令，数都是每个 wave 的平均：runs 执行几次；cycles 是 Latency + Idle，其中 stall 卡住、run 在做、idle 空着。 */
export interface WaveRow {
  index: number
  text: string
  op: string
  kind: Kind
  runs: number
  cycles: number
  stall: number
  run: number
  idle: number
  /** 占这个 kernel 每个 wave 周期的比例（0–1）。 */
  share: number
  /** 源码哪一行：Source 列最后一段的文件名和行号（内联进来的写成 a -> b，取 b），没有是空串。 */
  line: string
}

export interface TraceSummary {
  /** 追踪到的 wave 数：入口那条指令的 Hitcount。 */
  waves: number
  /** 每个 wave 平均的周期（每条指令的 Latency + Idle 加起来）。 */
  cycles: number
  /** 其中花在访存上的（发读写、等数据、s_endpgm 等读写做完）：hg.thread_trace 的 mem_cycles。 */
  memory: number
  /** 每类指令每个 wave 平均的周期，按 KINDS 的顺序，没有的不列。 */
  byKind: [Kind, number][]
  rows: WaveRow[]
}

/** Source 列：内联进来的写成 a -> b -> c，取最后一段；只留文件名和行号（vector_add_hip.hip:42）。 */
export function sourceLabel(source: string): string {
  const last = source.split('->').pop()?.trim() ?? ''
  return last.split('/').pop() ?? ''
}

/** 同 hello_gpu.rocprof 的 _traced、TracedKernel：一条指令也没执行（追踪的那条 SIMD 上没有 wave）时抛 StatsError。 */
export function summarize(rows: readonly TraceRow[]): TraceSummary {
  const entry = rows.find((row) => row.hitcount > 0)
  if (!entry) {
    throw new StatsError(
      '追踪到的 wave 一条指令也没执行。',
      '这次启动可能没有 wave 落在追踪的那条 SIMD 上（AMD 文档的 Troubleshooting：wave 太少时可能一个也分不到）。',
      '多派一些组再追踪，或者换一条 SIMD（hg.thread_trace 的 simd=）。',
    )
  }
  const waves = entry.hitcount
  const cyclesOf = (row: TraceRow) => row.latency + row.idle
  const total = rows.reduce((sum, row) => sum + cyclesOf(row), 0)
  const sums = new Map<Kind, number>()
  for (const row of rows) sums.set(row.kind, (sums.get(row.kind) ?? 0) + cyclesOf(row))
  const memory = rows.filter(isMemory).reduce((sum, row) => sum + cyclesOf(row), 0)
  return {
    waves,
    cycles: total / waves,
    memory: memory / waves,
    byKind: KINDS.filter((kind) => (sums.get(kind) ?? 0) > 0).map((kind) => [kind, (sums.get(kind) ?? 0) / waves]),
    rows: rows.map((row, index) => ({
      index, text: row.text, op: row.op, kind: row.kind, runs: row.hitcount / waves, cycles: cyclesOf(row) / waves,
      stall: row.stall / waves, run: (row.latency - row.stall) / waves, idle: row.idle / waves,
      share: total ? cyclesOf(row) / total : 0, line: sourceLabel(row.source),
    })),
  }
}

/** 周期数的写法（同 hello_gpu.rocprof._cycles_text）：100 以上取整，小的留一位小数，整数不带小数点。 */
export function cyclesText(value: number): string {
  if (Math.abs(value) >= 100) return value.toFixed(0)
  const rounded = Math.round(value * 10) / 10
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(1)
}

/** 比例写成百分数，留一位小数。 */
export const percent = (share: number): string => `${(share * 100).toFixed(1)}%`

// ── 参考运行 ──────────────────────────────────────────────────────────────

/** 参考运行：档案条目、设备、软件、日期、功耗模式、kernel、启动配置，计数器读几次，指令追踪追踪的是第几次启动、哪条 SIMD。 */
export const RUN = data.run
export const SAMPLE_DATE = data.date

/** %%hip 单元在汇编、Source 列里记作这个文件（同 hello_gpu.assembly.HIP_FILE），行号就是单元里的行号。 */
export const HIP_FILE = 'notebook_kernel.hip'

/** 追踪的那个 kernel（Notebook 里的 vector add）单元里的第 line 行，浏览器里「源码哪一行」对着它看；没有是空串。 */
export function sourceLine(line: number): string {
  return data.asm.kernels.vector_add.source[line - 1] ?? ''
}

/** 参考运行的那次追踪：每条指令一行（同 stats CSV），和 hello_gpu.rocprof 读同一个文件算出的汇总（单测拿它核对 summarize）。 */
export const TRACE = {
  rows: data.trace.rows.map((row) => ({ ...row, op: row.text.split(' ')[0], kind: row.kind as Kind })) as TraceRow[],
  hello: data.trace.summary,
}

/**
 * 正文引用的实测：这一关的参考记录（实验档案馆 RUN.entry；FP32，n = 2²⁴）。数从条目的单元输出（hg.thread_trace、
 * hg.compare、附加单元打印的）里照抄，单测逐个核对档案原文。
 * - poly：动手第三段的指令追踪（n = 2²⁰）：追踪到几个 wave、每个 wave 的周期、按类别的两项、周期最多的那一条。
 * - heavy：动手第三段的计时，poly 和 vector_add。
 * - challenge：挑战的计时（add、chunks、mine）和指令追踪里每个 wave 花在访存上的周期（chunks、mine 那张对照表）。
 * - avail：附加单元里 rocprofv3-avail 在这张卡上列出了几个名字。
 */
export const HERE = {
  poly: { waves: 256, cycles: 15795, valu: '90.4%', wait: '4.9%', top: { op: 'v_mad_co_u64_u32', cycles: 5251, share: '33.2%' } },
  heavy: { vector_add: 0.3346, poly: 1.442 },
  challenge: { add: 0.3344, chunks: 2.492, mine: 0.3642, chunksMem: 668337, mineMem: 162777 },
  avail: 145,
} as const

// ── 计数器：先核对，再相信 ──────────────────────────────────────────────────

export interface CounterReading {
  counter: string
  dispatches: number[]
  values: number[]
}

/** 参考运行读的计数器：每个计数器每次启动的读数（热身那次不在里面）。 */
export const COUNTERS: CounterReading[] = data.counters

export function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = sorted.length >> 1
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/** 核对的结论，同 hg.counters 表里「核对」那一列：对得上、对不上、0（没测到）、没有能直接对照的数。 */
export type Verdict = 'ok' | 'off' | 'zero' | 'none'

export const VERDICTS: { value: Verdict; label: string }[] = [
  { value: 'ok', label: '对得上：能用' },
  { value: 'off', label: '对不上：先查配置' },
  { value: 'zero', label: '读到 0：没测到' },
  { value: 'none', label: '没有能算的对照：先别下结论' },
]

/** 发出的 wave 数（同 hello_gpu.rocprof 的 _WAVE_COUNTERS）。 */
const WAVE_COUNTERS = ['SQ_WAVES', 'SQ_WAVES_sum']
const FETCH = ['FETCH_SIZE', 'FetchSize']
const L2 = ['GL2C_HIT_sum', 'GL2C_MISS_sum']
/** 只要 kernel 跑了、读了显存，就不可能是 0 的计数器（同 hello_gpu.rocprof 的 _MUST_COUNT）：读到 0 是没测到。 */
const MUST_COUNT = ['SQ_WAVES', 'SQ_WAVES_sum', 'SQ_INSTS_VALU', 'TCP_REQ', 'FETCH_SIZE', 'FetchSize', 'GRBM_GUI_ACTIVE', 'GRBM_COUNT']

export interface Launch {
  n: number
  block: number
  wave: number
}

/** 计数器在数什么（ROCm 10.0 的计数器定义 config.yaml 里的 description，译成中文）。 */
export const COUNTER_INFO: Record<string, string> = {
  SQ_WAVES_sum: '发出的 wave 数（各个 SE 加起来）',
  GRBM_GUI_ACTIVE: 'GPU 忙着的周期',
  GL2C_HIT_sum: 'L2 命中的次数（各个 L2 通道加起来）',
  GL2C_MISS_sum: 'L2 没命中的次数（各个 L2 通道加起来）',
  FetchSize: '从显存读进来的 KB；gfx1201 上它就是 FETCH_SIZE',
  FETCH_SIZE: '从显存读进来的 KB',
  SQ_INSTS_VALU: '发出的向量运算指令（v_ 开头）',
  TCP_REQ: 'L0 向量缓存收到的缓存行访问',
}

/**
 * 能拿来对照的数怎么算，一句话；没有就是空串。valu 是汇编里每个 wave 的向量运算条数（hg.isa 数的，同 hg.counters 的
 * 对照）：没有循环的 kernel，每个 wave 执行几条就是写了几条。
 */
export function referenceOf(counter: string, launch: Launch, valu?: number): string {
  if (WAVE_COUNTERS.includes(counter)) {
    return `按启动配置算：$${launch.n} \\text{ 个线程} / \\text{每个 wave } ${launch.wave} \\text{ 个} = ${launch.n / launch.wave} \\text{ 个 wave}$`
  }
  if (FETCH.includes(counter)) {
    return `a、b 各读一遍：${(8 * launch.n) / 1024} KB（${(8 * launch.n) / 2 ** 20} MiB）`
  }
  if (L2.includes(counter)) return '命中加没命中，就是 L2 收到的访问：两个输入都要经过 L2，一次也没有是不可能的'
  if (counter === 'SQ_INSTS_VALU' && valu !== undefined) {
    const waves = launch.n / launch.wave
    return `汇编里每个 wave ${valu} 条向量运算：$${valu} \\times ${waves} \\text{ 个 wave} = ${valu * waves}$ 条`
  }
  return ''
}

/**
 * 核对一个计数器（同 hg.counters 的 _counter_row）：wave 数和启动配置比；不可能是 0 的读到 0 是没测到；
 * L2 命中和没命中都是 0，也是没测到；别的没有能直接对照的数。all 是同一次采集的全部读数（看 L2 那一对）。
 */
export function verdictOf(counter: string, value: number, launch: Launch, all: Record<string, number> = {}): Verdict {
  if (WAVE_COUNTERS.includes(counter) && value !== 0) return value === launch.n / launch.wave ? 'ok' : 'off'
  if (value === 0 && MUST_COUNT.includes(counter)) return 'zero'
  if (value === 0 && L2.includes(counter) && L2.every((name) => all[name] === 0)) return 'zero'
  return 'none'
}

// ── 写了几条，执行了几条 ────────────────────────────────────────────────────

export type AsmName = 'vector_add' | 'poly' | 'chunks'

export interface AsmRow {
  line: number
  kind: Kind
  op: string
  text: string
  /** 一个 wave（32 个 lane 都满足 if）把这条执行几次：循环里的是循环的圈数。 */
  runs: number
}

export interface AsmSample {
  title: string
  command: string
  source: string[]
  trips: number
  rows: AsmRow[]
}

export const ASM_ARCH = data.asm.arch
export const ASM_TOOL = data.asm.tool
export const ASM_NAMES = Object.keys(data.asm.kernels) as AsmName[]

export function asmOf(name: AsmName): AsmSample {
  const sample = (data.asm.kernels as Record<string, AsmSample>)[name]
  if (!sample) throw new Error(`samples.json 里没有 ${name} 的汇编`)
  return sample
}

/** 循环在表里的第一条、最后一条（下标）；没有循环是 null。 */
export function loopSpan(rows: readonly AsmRow[]): { first: number; last: number } | null {
  const first = rows.findIndex((row) => row.runs > 1)
  if (first < 0) return null
  let last = first
  while (last + 1 < rows.length && rows[last + 1].runs > 1) last++
  return { first, last }
}

/**
 * 一个 wave 转了 round 圈时，每条指令执行了几次：循环前的各 1 次，循环里的各 round 次，循环后的转满了才执行。
 * 没有循环的 kernel，每条都执行 1 次。
 */
export function runsAt(rows: readonly AsmRow[], round: number): number[] {
  const span = loopSpan(rows)
  if (!span) return rows.map(() => 1)
  const trips = rows[span.first].runs
  const r = Math.max(0, Math.min(trips, Math.round(round)))
  return rows.map((_, i) => (i < span.first ? 1 : i <= span.last ? r : r === trips ? 1 : 0))
}

/** 某一类指令：汇编里写了几条，和按 runs 执行了几条。 */
export function countKind(rows: readonly AsmRow[], runs: readonly number[], kind: Kind): { written: number; executed: number } {
  let written = 0
  let executed = 0
  rows.forEach((row, i) => {
    if (row.kind !== kind) return
    written++
    executed += runs[i]
  })
  return { written, executed }
}

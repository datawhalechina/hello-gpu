/**
 * 3-2 读懂 ISA：关卡页两个交互（源码与汇编对照、等数据）用的数据和规则（单测在 scripts/tests/trial-read-isa.test.mjs）。
 *
 * 数据是 samples.json：scripts/course/isa-samples.py 把实验室 Notebook 里的 vector add（2-2）和 add_loop（2-6）
 * 编成 gfx1201 的汇编，用 hello_gpu.assembly（Notebook 里 hg.isa 的同一份代码）读出每条指令的行号、类别、
 * 给每个 lane 读几个字节、s_wait_loadcnt 等到还剩几条。这一页不再自己认指令，只按这几列画图、走一遍。
 * 样例在参考机器上编，用的是这一关参考运行里 hg.isa 用的同一个编译器（HIP 是 hipcc，Triton 是 Triton 自己的编译器）。
 */
import data from './samples.json' with { type: 'json' }

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-read-isa'

export type Route = 'hip' | 'triton'
/** 一条路线用到的两段 kernel：vector add（2-2）和 add_loop（2-6）。 */
export type Which = 'add' | 'loop'

/** 指令的类别，顺序同 hello_gpu.assembly 的 KINDS（hg.isa 打印的顺序）。 */
export const KINDS = ['标量运算', '标量访存', '向量运算', '向量访存', 'LDS', '等访存', '调度', '程序控制', '其他'] as const
export type Kind = (typeof KINDS)[number]

/** 每类指令管什么、出处在 RDNA4 指令集手册（ISA）哪一节；说法同 hello_gpu/assembly.py 的模块说明。 */
export const KIND_INFO: Record<Kind, { prefix: string; what: string; isa: string }> = {
  标量运算: { prefix: 's_ 开头的运算', what: '一个 wave 只算一份，读写 SGPR；改 exec、vcc 这些掩码的也算这一类', isa: '第 6 章' },
  标量访存: { prefix: 's_load 等', what: '经标量缓存把全组一样的数（例如 kernel 参数）读进 SGPR，用 s_wait_kmcnt 等待', isa: '第 8 章' },
  向量运算: { prefix: 'v_ 开头', what: '每个 lane 算一份，读写 VGPR，也能直接读 SGPR；v_dual_ 开头的一条装两个运算', isa: '第 7 章' },
  向量访存: { prefix: 'global_、buffer_ 等', what: '每个 lane 读写自己的地址；读数据用 s_wait_loadcnt 等待', isa: '第 9、11 章' },
  LDS: { prefix: 'ds_ 开头', what: '读写 LDS，用 s_wait_dscnt 等待', isa: '第 12 章' },
  等访存: { prefix: 's_wait_*cnt', what: '等到这类访存还在路上的不超过 $N$ 条', isa: '5.7 节' },
  调度: { prefix: 's_delay_alu、s_wait_alu、s_clause', what: '不做运算也不访存：告诉硬件依赖哪一条、等运算写好 SGPR、几条访存连着发', isa: '5.3、5.7、5.8 节' },
  程序控制: { prefix: 's_branch、s_cbranch_*、s_endpgm', what: '跳转、结束、同步', isa: '5.1 节' },
  其他: { prefix: '—', what: '认不出来的指令（计算 kernel 里一般没有）', isa: '—' },
}

/** 表里的一条指令，按程序顺序。line 是它来自源码第几行（0：编译器没把它记在哪一行上）。 */
export interface Row {
  line: number
  kind: Kind
  op: string
  text: string
  /** 向量读给每个 lane 读进几个字节；不是向量读是 0。 */
  reads: number
  /** s_wait_loadcnt N 这类等待：等到还在路上的向量读不超过几条；不等向量读是 null。 */
  keep: number | null
}

/** Triton 版：一行源码在 TTIR、TTGIR、LLIR 里各是什么，TTGIR 用到的布局。 */
export interface StageLines {
  ttir: string[]
  ttgir: string[]
  llir: string[]
  layouts: Record<string, string>
}

export interface Sample {
  route: Route
  kernel: string
  title: string
  /** 编译命令（HIP 是 hipcc 的选项，Triton 是 triton.compile 的特化）。 */
  command: string
  /** 单元里的源码，一行一项；行号从 1 开始，和 Notebook 里 hg.isa 打印的一样。 */
  source: string[]
  info: { vgpr: number | null; sgpr: number | null; wave: number | null; lds: number | null; scratch: number | null }
  /** hg.isa 算出的同时在路上的读：一个 lane 最多同时等着多少字节。 */
  inflight: number
  rows: Row[]
  stages?: Record<string, StageLines>
}

interface SampleFile {
  arch: string
  date: string
  tools: { hip: string; triton: string }
  samples: Record<string, Sample>
}

const FILE = data as SampleFile
export const ARCH = FILE.arch
export const SAMPLE_DATE = FILE.date
export const TOOLS = FILE.tools

const IDS: Record<Route, Record<Which, string>> = {
  hip: { add: 'hip-vector-add', loop: 'hip-add-loop' },
  triton: { add: 'triton-vector-add', loop: 'triton-add-loop' },
}

export function sampleOf(route: Route, which: Which): Sample {
  const sample = FILE.samples[IDS[route][which]]
  if (!sample) throw new Error(`samples.json 里没有 ${IDS[route][which]}：重新运行 scripts/course/isa-samples.py`)
  return sample
}

/** 编出这份样例用的工具：HIP 是 hipcc 的版本，Triton 是 Triton 的版本。 */
export function toolOf(route: Route): string {
  return TOOLS[route]
}

/** 源码里第一个含有 text 的行号（同 hg.isa 的 isa.line("…")）；找不到报错，页面不会指着不存在的行。 */
export function lineOf(sample: Sample, text: string): number {
  const at = sample.source.findIndex((line) => line.includes(text))
  if (at < 0) throw new Error(`${sample.kernel} 的源码里没有哪一行含有「${text}」`)
  return at + 1
}

/** 这一行编出的指令在表里的下标（程序顺序）。 */
export function rowsAt(sample: Sample, line: number): number[] {
  const at: number[] = []
  sample.rows.forEach((row, i) => {
    if (row.line === line) at.push(i)
  })
  return at
}

/** 每类几条，按 KINDS 的顺序；只列有的。 */
export function kindCounts(rows: readonly Row[]): [Kind, number][] {
  const counts = new Map<Kind, number>()
  for (const row of rows) counts.set(row.kind, (counts.get(row.kind) ?? 0) + 1)
  return KINDS.filter((kind) => counts.has(kind)).map((kind) => [kind, counts.get(kind) ?? 0])
}

/** 「标量运算 2、向量运算 4」：同 hg.isa 表里「其中」那一列。 */
export function kindText(rows: readonly Row[]): string {
  return kindCounts(rows).map(([kind, n]) => `${kind} ${n}`).join('、')
}

/** 按源码一行一行：行号、这一行的源码、编出几条（同 hg.isa 打印的第二段）。 */
export function lineSummaries(sample: Sample): { number: number; text: string; count: number }[] {
  return sample.source.map((text, i) => ({ number: i + 1, text, count: rowsAt(sample, i + 1).length }))
}

// ── 等数据：一个 wave 同时在路上的读 ──────────────────────────────────────

/** 一条还在路上的读：表里第几条、给每个 lane 读几个字节。 */
export interface Pending {
  at: number
  bytes: number
}

/** 走到某一条指令之后的状态。 */
export interface LoadStep {
  /** 还在路上的读，先发的在前（同类的读按发出的顺序回来，ISA 5.7.1 节）。 */
  queue: Pending[]
  /** 这一条是向量读：它加进了队尾。 */
  issued: boolean
  /** 这一条是等待：等到还剩 keep 条，landed 是这时回来的那几条（表里的下标）。 */
  wait: { keep: number; landed: number[] } | null
}

export interface LoadWalk {
  steps: LoadStep[]
  /** 走的过程中，在路上的读最多是多少字节、那时有几条，第一次到最多是在表里第几条。 */
  best: { bytes: number; loads: number; at: number }
}

export const bytesOf = (queue: readonly Pending[]): number => queue.reduce((sum, p) => sum + p.bytes, 0)

/**
 * 按程序顺序走一遍（同 hello_gpu.assembly 的 _inflight）：向量读加进队尾；s_wait_loadcnt N 只留最后发的 N 条。
 * 不跟着跳转走，循环只按写下的顺序数一遍；标量读、LDS、写都不算。best.bytes 就是 hg.isa 的 inflight。
 */
export function walkLoads(rows: readonly Row[]): LoadWalk {
  let queue: Pending[] = []
  let best = { bytes: 0, loads: 0, at: -1 }
  const steps = rows.map((row, at): LoadStep => {
    if (row.reads > 0) {
      queue = [...queue, { at, bytes: row.reads }]
      const bytes = bytesOf(queue)
      if (bytes > best.bytes) best = { bytes, loads: queue.length, at }
      return { queue, issued: true, wait: null }
    }
    if (row.keep !== null) {
      const landed = queue.slice(0, Math.max(0, queue.length - row.keep)).map((p) => p.at)
      if (row.keep < queue.length) queue = row.keep > 0 ? queue.slice(queue.length - row.keep) : []
      return { queue, issued: false, wait: { keep: row.keep, landed } }
    }
    return { queue, issued: false, wait: null }
  })
  return { steps, best }
}

/** 表里第 from 条之后、下一条向量读或等待的下标；后面没有就是 -1。 */
export function nextEvent(rows: readonly Row[], from: number): number {
  for (let i = from + 1; i < rows.length; i++) if (rows[i].reads > 0 || rows[i].keep !== null) return i
  return -1
}

/** 第 from 条之前、上一条向量读或等待的下标；前面没有就是 -1。 */
export function previousEvent(rows: readonly Row[], from: number): number {
  for (let i = Math.min(from, rows.length) - 1; i >= 0; i--) if (rows[i].reads > 0 || rows[i].keep !== null) return i
  return -1
}

// ── 标量和向量：指令里的操作数 ──────────────────────────────────────────────

/** 操作数的种类：vector 是 VGPR（每个 lane 一份），scalar 是 SGPR 和 exec、vcc 这些全组一份的寄存器。 */
export type TokenClass = 'op' | 'vector' | 'scalar' | 'const' | 'label' | 'plain'

export interface Token {
  text: string
  cls: TokenClass
}

const TOKEN = /(\s+)|(::)|([a-z]+\[\d+:\d+\])|([a-z_.][\w.]*(?:\([^)]*\))?(?::-?\w+)?)|(-?0x[0-9a-f]+|-?\d+(?:\.\d+)?)|([^\s])/gi
const VECTOR = /^v(?:\d+|\[\d+:\d+\])$/
/** SGPR（s0、s[0:1]）、陷阱临时寄存器（ttmp9）、全组一份的特殊寄存器（exec、vcc、m0、scc）。 */
const SCALAR = /^(?:s(?:\d+|\[\d+:\d+\])|ttmp(?:\d+|\[\d+:\d+\])|exec(?:_lo|_hi)?|vcc(?:_lo|_hi)?|m0|scc)$/

/** 把一条指令拆成助记符和操作数，标出每个操作数在 VGPR、SGPR 还是常数。VOPD 的「::」后面是第二个助记符。 */
export function tokensOf(text: string): Token[] {
  const tokens: Token[] = []
  let expectOp = true
  for (const m of text.matchAll(TOKEN)) {
    const [whole, space, dual, range, word, number] = m
    if (space) tokens.push({ text: whole, cls: 'plain' })
    else if (dual) {
      tokens.push({ text: whole, cls: 'plain' })
      expectOp = true
    } else if (range ?? word) {
      const name = whole.toLowerCase()
      let cls: TokenClass = 'plain'
      if (expectOp) cls = 'op'
      else if (VECTOR.test(name)) cls = 'vector'
      else if (SCALAR.test(name)) cls = 'scalar'
      else if (name.startsWith('.l')) cls = 'label'
      tokens.push({ text: whole, cls })
      expectOp = false
    } else if (number) {
      tokens.push({ text: whole, cls: 'const' })
    } else {
      tokens.push({ text: whole, cls: 'plain' })
    }
  }
  return tokens
}

/** 几条指令用到的寄存器，按第一次出现的顺序：scalar 是全组一份的，vector 是每个 lane 一份的。 */
export function registersOf(rows: readonly Row[]): { scalar: string[]; vector: string[] } {
  const scalar = new Set<string>()
  const vector = new Set<string>()
  for (const row of rows) {
    for (const token of tokensOf(row.text)) {
      if (token.cls === 'scalar') scalar.add(token.text)
      if (token.cls === 'vector') vector.add(token.text)
    }
  }
  return { scalar: [...scalar], vector: [...vector] }
}

// ── 实测：2-6 的参考记录 ──────────────────────────────────────────────────

/**
 * 探索三引用的实测耗时：实验档案馆里 2-6 路线进阶的参考记录（AMD Radeon RX 9070 XT，64 个 CU；FP32，n = 2²⁶）。
 * 数从条目的单元输出（hg.sweep、hg.compare 打印的表）里照抄，单测逐个核对档案原文。
 * HIP：组数 64、每组 64 个线程（一共 128 个 wave，和这张卡的 SIMD 一样多）时，一圈算一个的 add_loop 和
 * 练习 3 一圈先读两处的 add_pair；full 是派满组的 vector add。
 * Triton：program 数 64、num_warps = 1（一共 64 个 wave）时，BLOCK = 128 和 1024 的 add_loop；full 同上。
 */
export const MEASURED = {
  hip: {
    entry: 'forge-route-advanced/hip-rx-9070-xt-2026-12-23',
    loop: { config: 'block=64, groups=64', ms: 4.303 },
    pair: { config: 'block=64, groups=64', ms: 2.428 },
    full: { config: 'full', ms: 1.316 },
  },
  triton: {
    entry: 'forge-route-advanced/triton-rx-9070-xt-2026-12-23',
    small: { config: 'BLOCK=128, num_warps=1, programs=64', ms: 2.259 },
    large: { config: 'BLOCK=1024, num_warps=1, programs=64', ms: 1.337 },
    full: { config: 'full', ms: 1.336 },
  },
} as const

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆；FP32，n = 2²⁴）。数从条目的单元输出（hg.compare、hg.isa 打印的）里照抄，
 * 单测逐个核对档案原文。waits：动手第三段 full（派满）和 few（只派 SIMD 数个 wave）的耗时。challenge：挑战「用汇编
 * 验收」那一段，参考解（HIP 一圈先读 8 个数再写 4 个，Triton BLOCK = 128）和 add_loop（base）的耗时、每个 lane 同时
 * 在路上的读（字节）。
 */
export const HERE = {
  hip: {
    entry: 'trial-read-isa/hip-rx-9070-xt-2026-12-23',
    waits: { full: 0.3345, few: 1.088 },
    challenge: { base: 1.108, mine: 0.3782, baseInflight: 8, inflight: 32 },
  },
  triton: {
    entry: 'trial-read-isa/triton-rx-9070-xt-2026-12-23',
    waits: { full: 0.334, few: 1.028 },
    challenge: { base: 1.028, mine: 0.3584, baseInflight: 8, inflight: 32 },
  },
} as const

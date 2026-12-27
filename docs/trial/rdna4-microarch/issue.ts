/**
 * 3-1 RDNA4 微架构深入：指令发射的示意模型（纯函数，单测在 scripts/tests/trial-rdna4-microarch.test.mjs）。
 * 探索二的发射时间线和挑战「重排一个 wave」共用它。
 *
 * 规则照 RDNA4 指令集手册（下称 ISA）写；简化和示意值也写在这里，页面「模拟里简化了什么」照这里说：
 * - 一个 wave 按程序顺序发射：前一条没发出去，后面的都不发（ISA 3.2.1 节：PC 指向下一条要发的指令，前面的都已发出）。
 * - 每条 SIMD 有自己的调度器，每个周期从准备好的 wave 里挑一个。优先级一样时看年龄，先住进来的先发
 *   （ISA 5.2 节表 18 的 S_SETPRIO：优先级 = {MIN(3, SysPrio + UserPrio), WaveAge}；这里所有 wave 优先级相同）。
 *   示意：每个周期最多发一条。真卡一个周期能发几条、哪几类能同时发，手册没有写。
 * - wave64 的向量运算和向量访存发两遍（低 32 个 lane 一遍、高 32 个一遍），标量运算、标量访存、跳转和消息只发一遍
 *   （ISA 2.1 节）。示意：两遍连着发，中间不插别的 wave。
 * - 访存指令发出去以后，wave 不等结果，接着发后面的指令；数据要过一段时间才回来（LATENCY，示意值）。
 *   计数器记着还没回来的访存（LOADcnt、KMcnt……，ISA 5.7 节），计的是指令条数，不是线程数；s_wait_*cnt 等到
 *   计数器降到给定值，等的时候 wave 睡着，不发指令。向量读按发出的顺序回来，标量读乱序回来，所以 KMcnt 只能
 *   等到 0（ISA 5.7.1.1 节）。示意：等待指令本身不占发射周期，条件满足的那个周期，下一条就能发。
 * - 硬件不替程序等访存的结果（ISA 5.7 节：memory and export dependencies require explicit handling）：
 *   读一个还没等回来的寄存器，读到的是旧值。hazardsOf 按这条查程序对不对。
 * - 不模拟：运算的延迟（向量运算的结果下一个周期就能用）、带宽、缓存命中与否（每次读都走同样的示意延迟）。
 */

/** 指令送去哪个执行单元；wait 是等待指令，不进执行单元。 */
export type Unit = 'salu' | 'smem' | 'valu' | 'vmem' | 'flow' | 'wait'
/** 访存计数器：标量读（KMcnt）、向量读（LOADcnt）、向量写（STOREcnt）。 */
export type Counter = 'km' | 'load' | 'store'
export type WaveSize = 32 | 64

export interface Instr {
  /** 程序里的编号，草稿、单测按它认指令。 */
  id: string
  /** 助记符，例如 global_load_b32。 */
  op: string
  /** 操作数，照汇编的写法。 */
  args: string
  unit: Unit
  /** 一句中文注释。 */
  note: string
  reads: readonly string[]
  writes: readonly string[]
  /** 访存指令：发出去时记到哪个计数器上，数据回来才减掉。 */
  counter?: Counter
  /** 等待指令：等哪个计数器降到几。 */
  wait?: { counter: Counter; count: number }
}

/** 执行单元的中文名和图上的小标签。 */
export const UNITS: Readonly<Record<Unit, { name: string; tag: string }>> = {
  salu: { name: '标量运算', tag: 'SALU' },
  smem: { name: '标量访存', tag: 'SMEM' },
  valu: { name: '向量运算', tag: 'VALU' },
  vmem: { name: '向量访存', tag: 'VMEM' },
  flow: { name: '程序控制', tag: 'CTRL' },
  wait: { name: '等待', tag: 'WAIT' },
}

/** 计数器在手册里的名字和等它的指令。 */
export const COUNTERS: Readonly<Record<Counter, { name: string; op: string }>> = {
  km: { name: 'KMcnt', op: 's_wait_kmcnt' },
  load: { name: 'LOADcnt', op: 's_wait_loadcnt' },
  store: { name: 'STOREcnt', op: 's_wait_storecnt' },
}

/** 示意的访存延迟：发出去以后过几个周期数据回来。不是实测，手册也没有给（R-06 核对）。 */
export const LATENCY: Readonly<Record<Counter, number>> = { km: 20, load: 80, store: 80 }

/** 启动时就有的寄存器：s[0:1] 是 kernel 参数所在的地址，v0 是这个 lane 的下标（示意：省掉了算全局下标的几条）。 */
export const INPUTS: readonly string[] = ['s0', 's1', 'v0']

const waitFor = (id: string, counter: Counter, note: string): Instr => ({
  id, op: COUNTERS[counter].op, args: '0x0', unit: 'wait', note, reads: [], writes: [], wait: { counter, count: 0 },
})

/**
 * 示意程序 z[i] = x[i] + y[i] 用到的指令（助记符和写法照 ISA 第 16 章）。编号：p 取参数，w 等待，a 算地址，
 * l 读，ad 加，st 写。两条 s_wait_loadcnt 一模一样，编号不同，读者挪的时候分得清。
 */
export const INSTRS: Readonly<Record<string, Instr>> = {
  p0: {
    id: 'p0', op: 's_load_b128', args: 's[4:7], s[0:1], 0x0', unit: 'smem', note: '取参数：`x`、`y` 的地址',
    reads: ['s0', 's1'], writes: ['s4', 's5', 's6', 's7'], counter: 'km',
  },
  p1: {
    id: 'p1', op: 's_load_b64', args: 's[8:9], s[0:1], 0x10', unit: 'smem', note: '取参数：`z` 的地址',
    reads: ['s0', 's1'], writes: ['s8', 's9'], counter: 'km',
  },
  wk: waitFor('wk', 'km', '等标量读全部回来'),
  a0: {
    id: 'a0', op: 'v_lshlrev_b32', args: 'v1, 2, v0', unit: 'valu', note: '$\\text{字节偏移} = \\text{下标} \\times 4$',
    reads: ['v0'], writes: ['v1'],
  },
  lx: {
    id: 'lx', op: 'global_load_b32', args: 'v2, v1, s[4:5]', unit: 'vmem', note: '读 `x[i]`',
    reads: ['v1', 's4', 's5'], writes: ['v2'], counter: 'load',
  },
  w1: waitFor('w1', 'load', '等向量读全部回来'),
  ly: {
    id: 'ly', op: 'global_load_b32', args: 'v3, v1, s[6:7]', unit: 'vmem', note: '读 `y[i]`',
    reads: ['v1', 's6', 's7'], writes: ['v3'], counter: 'load',
  },
  w2: waitFor('w2', 'load', '等向量读全部回来'),
  ad: {
    id: 'ad', op: 'v_add_f32', args: 'v4, v2, v3', unit: 'valu', note: 'x[i] + y[i]',
    reads: ['v2', 'v3'], writes: ['v4'],
  },
  st: {
    id: 'st', op: 'global_store_b32', args: 'v1, v4, s[8:9]', unit: 'vmem', note: '写 `z[i]`',
    reads: ['v1', 'v4', 's8', 's9'], writes: [], counter: 'store',
  },
  end: { id: 'end', op: 's_endpgm', args: '', unit: 'flow', note: '结束这个 wave', reads: [], writes: [] },
}

/** 一种能跑、但每次读完马上就等的顺序：探索二的时间线跑它，也是挑战的起点。 */
export const NAIVE_ORDER: readonly string[] = ['p0', 'p1', 'wk', 'a0', 'lx', 'w1', 'ly', 'w2', 'ad', 'st', 'end']

export function programOf(ids: readonly string[]): Instr[] {
  return ids.map((id) => {
    const instr = INSTRS[id]
    if (!instr) throw new Error(`示意程序里没有编号为 ${id} 的指令`)
    return instr
  })
}

/** 一条指令占几个发射周期：等待 0；wave64 的向量运算、向量访存 2；其余 1（ISA 2.1 节）。 */
export function passesOf(instr: Instr, waveSize: WaveSize): 0 | 1 | 2 {
  if (instr.unit === 'wait') return 0
  return waveSize === 64 && (instr.unit === 'valu' || instr.unit === 'vmem') ? 2 : 1
}

/** 程序写成汇编：一行一条，操作数和助记符之间空一格。 */
export function asmLine(instr: Instr): string {
  return instr.args ? `${instr.op} ${instr.args}` : instr.op
}

// ── 程序对不对 ────────────────────────────────────────────────────────────

/**
 * 一处读错：late 是写这个寄存器的指令排在读它的后面（读到旧值）；unwaited 是写它的访存还没等回来就读
 * （中间缺一条够用的 s_wait_*cnt）。at、writer 是在程序里的位置，writer 找不到时是 -1。
 */
export interface Hazard {
  at: number
  reg: string
  kind: 'late' | 'unwaited'
  writer: number
}

/**
 * w 发出的访存，在 i 之前有没有一条等待保证它已经回来。向量读按发出的顺序回来：等到计数器不超过 n，
 * 只有最后发出的 n 条可能还在路上，所以 w 之后又发出的同类访存不少于 n 条，w 就回来了（ISA 5.7 节的例子：
 * 两条 GLOBAL_LOAD 之后 S_WAIT_LOADcnt <= 1，等的是第一条）。标量读乱序回来，只认等到 0（ISA 5.7.1.1 节）。
 */
function waitedBetween(program: readonly Instr[], w: number, i: number, counter: Counter): boolean {
  let later = 0
  for (let k = w + 1; k < i; k++) {
    const wait = program[k].wait
    if (wait && wait.counter === counter && (counter === 'km' ? wait.count === 0 : later >= wait.count)) return true
    if (program[k].counter === counter) later++
  }
  return false
}

/** 按程序顺序查每条指令读的寄存器：值从哪来、来得及不来得及。返回全部读错的地方，按位置排好。 */
export function hazardsOf(program: readonly Instr[]): Hazard[] {
  const out: Hazard[] = []
  program.forEach((instr, i) => {
    for (const reg of instr.reads) {
      if (INPUTS.includes(reg)) continue
      let writer = -1
      for (let j = i - 1; j >= 0; j--) {
        if (program[j].writes.includes(reg)) {
          writer = j
          break
        }
      }
      if (writer < 0) {
        out.push({ at: i, reg, kind: 'late', writer: program.findIndex((p, j) => j > i && p.writes.includes(reg)) })
        continue
      }
      const counter = program[writer].counter
      if (counter && !waitedBetween(program, writer, i, counter)) out.push({ at: i, reg, kind: 'unwaited', writer })
    }
  })
  return out
}

// ── 一个周期一个周期地发 ──────────────────────────────────────────────────

/** 一个 wave 在某个周期的样子：发了一条（第几遍）、睡着等计数器、准备好了却没轮到、已经结束。 */
export type Cell =
  | { kind: 'issue'; at: number; pass: number; passes: number }
  | { kind: 'sleep'; counter: Counter }
  | { kind: 'ready' }
  | { kind: 'done' }

export interface WaveRun {
  /** cells[c - 1] 是第 c 个周期。 */
  cells: Cell[]
  /** 发出 s_endpgm 的那个周期。 */
  finish: number
  /** 每条指令在第几个周期发出（wave64 记第一遍）；等待指令记放行的那个周期。 */
  issuedAt: number[]
}

export type IssueUnit = Exclude<Unit, 'wait'>

export interface Run {
  /** 全部 wave 跑完用的周期数。 */
  cycles: number
  waves: WaveRun[]
  /** 每个周期 SIMD 发了哪个 wave 的指令（序号），没发是 -1。 */
  simd: number[]
  /** 发了指令的周期数。 */
  busy: number
  /** 每类执行单元发了几次（wave64 的两遍算两次）。 */
  slots: Record<IssueUnit, number>
}

export interface RunOptions {
  waveSize: WaveSize
  /** 这条 SIMD 上同时住几个 wave，一开始就都在，跑同一段程序。 */
  waves: number
  latency?: Readonly<Record<Counter, number>>
}

/** 安全阀：示意程序几百个周期就跑完，超过它说明程序写错了（比如没有 s_endpgm）。 */
export const MAX_CYCLES = 20000

interface WaveState {
  pc: number
  /** 当前这条已经发了几遍（wave64 的两遍之间是 1）。 */
  pass: number
  /** 还没回来的访存：每个计数器一串「回来的周期」。 */
  pending: Record<Counter, number[]>
  done: boolean
  run: WaveRun
}

/**
 * 按上面的规则，让 waves 个 wave 在一条 SIMD 上把 program 跑完。纯函数：同样的输入，同样的结果。
 * program 要以 s_endpgm 结尾；中间有 s_endpgm 时，后面的指令不再执行。
 */
export function simulate(program: readonly Instr[], options: RunOptions): Run {
  const { waveSize } = options
  const latency = options.latency ?? LATENCY
  const count = Math.max(1, Math.floor(Number.isFinite(options.waves) ? options.waves : 1))
  if (!program.some((p) => p.op === INSTRS.end.op)) throw new Error('程序要以 s_endpgm 结束')

  const waves: WaveState[] = Array.from({ length: count }, () => ({
    pc: 0,
    pass: 0,
    pending: { km: [], load: [], store: [] },
    done: false,
    run: { cells: [], finish: 0, issuedAt: program.map(() => 0) },
  }))
  const simd: number[] = []
  const slots: Record<IssueUnit, number> = { salu: 0, smem: 0, valu: 0, vmem: 0, flow: 0 }

  const blockedOn = (w: WaveState): Counter | null => {
    const wait = program[w.pc]?.wait
    return wait && w.pending[wait.counter].length > wait.count ? wait.counter : null
  }

  let cycle = 0
  while (waves.some((w) => !w.done)) {
    cycle += 1
    if (cycle > MAX_CYCLES) throw new Error(`跑了 ${MAX_CYCLES} 个周期还没结束，检查程序`)

    // 这个周期开始时：回来的访存从计数器里减掉，满足了的等待直接放行（不占发射周期）。
    for (const w of waves) {
      if (w.done) continue
      for (const counter of Object.keys(w.pending) as Counter[]) {
        w.pending[counter] = w.pending[counter].filter((at) => at > cycle)
      }
      if (w.pass > 0) continue
      while (program[w.pc]?.wait && !blockedOn(w)) {
        w.run.issuedAt[w.pc] = cycle
        w.pc += 1
      }
    }

    // 挑一个 wave：两遍还没发完的接着发；否则挑准备好的里面最老的（序号小的先住进来）。
    let pick = waves.findIndex((w) => !w.done && w.pass > 0)
    if (pick < 0) pick = waves.findIndex((w) => !w.done && !blockedOn(w))

    waves.forEach((w, i) => {
      if (w.done) w.run.cells.push({ kind: 'done' })
      else if (i === pick) return
      else {
        const counter = blockedOn(w)
        w.run.cells.push(counter ? { kind: 'sleep', counter } : { kind: 'ready' })
      }
    })
    simd.push(pick)
    if (pick < 0) continue

    const w = waves[pick]
    const instr = program[w.pc]
    const passes = passesOf(instr, waveSize)
    w.pass += 1
    if (w.pass === 1) w.run.issuedAt[w.pc] = cycle
    w.run.cells.push({ kind: 'issue', at: w.pc, pass: w.pass, passes })
    slots[instr.unit as IssueUnit] += 1
    if (w.pass < passes) continue

    // 最后一遍发完：访存记上计数器（按条数记，wave64 也只记一次），s_endpgm 结束这个 wave。
    if (instr.counter) w.pending[instr.counter].push(cycle + latency[instr.counter])
    w.pass = 0
    w.pc += 1
    if (instr.op === INSTRS.end.op) {
      w.done = true
      w.run.finish = cycle
    }
  }

  return {
    cycles: cycle,
    waves: waves.map((w) => w.run),
    simd,
    busy: simd.filter((i) => i >= 0).length,
    slots,
  }
}

/** 一个 wave 睡着等计数器的周期数。 */
export function sleepCycles(wave: WaveRun): number {
  return wave.cells.filter((c) => c.kind === 'sleep').length
}

/** 一个 wave 准备好了、却因为别的 wave 在发而没轮到的周期数。 */
export function readyCycles(wave: WaveRun): number {
  return wave.cells.filter((c) => c.kind === 'ready').length
}

/** SIMD 发了指令的周期占几成（0–100，四舍五入）。 */
export function busyPercent(run: Run): number {
  return Math.round((run.busy / run.cycles) * 100)
}

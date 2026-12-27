/**
 * 3-1 RDNA4 微架构深入：挑战「重排一个 wave」的规则和星级判定（纯函数，单测在
 * scripts/tests/trial-rdna4-microarch.test.mjs，06 第 7 节）。
 *
 * 示意程序 z[i] = x[i] + y[i]（issue.ts 的 INSTRS）在一条 SIMD 上只跑一个 wave（wave32）。头两条取参数的
 * s_load 和最后的 s_endpgm 不动，读者只调中间八条的顺序；判定用 issue.ts 的两样东西：hazardsOf 查结果对不对，
 * simulate 数周期（示意延迟）。
 *
 * 起点是探索二的那种顺序：每次读完马上等，能跑但不好。全部 8! 种顺序里，结果对的有 56 种，周期数只有四档
 * （单测穷举核对）：两次读分开等（184、185）、两次读一起等（105、106）；每一档里少的那个，是把不用参数的
 * v_lshlrev_b32 挪到了 s_wait_kmcnt 前面。★2、★3 的标准就是这两档的分界。
 */
import {
  COUNTERS, INSTRS, NAIVE_ORDER, asmLine, hazardsOf, programOf, simulate,
  type Hazard, type Instr, type Run, type WaveSize,
} from './issue.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-rdna4-microarch'

/** 挑战按 wave32 算，一条 SIMD 上只住这一个 wave：等待全都露在外面。 */
export const WAVE_SIZE: WaveSize = 32
export const WAVES = 1

/** 固定在开头和结尾、不能挪的行。 */
export const HEAD: readonly string[] = ['p0', 'p1']
export const TAIL: readonly string[] = ['end']
/** 读者能挪的八行，起点的顺序（同探索二）。 */
export const START_ORDER: readonly string[] = NAIVE_ORDER.filter((id) => !HEAD.includes(id) && !TAIL.includes(id))

/** 两次读一起等、但等参数时什么也没做的顺序：★2 的标准取它的周期数。 */
export const MERGED_ORDER: readonly string[] = ['wk', 'a0', 'lx', 'ly', 'w1', 'w2', 'ad', 'st']
/** 周期最少的一种顺序（看答案给的就是它；周期数一样的还有 23 种，单测穷举核对）。 */
export const BEST_ORDER: readonly string[] = ['a0', 'wk', 'lx', 'ly', 'w1', 'w2', 'ad', 'st']

/** 中间八行按 order 排，前后补上固定的行。 */
export function fullProgram(order: readonly string[]): Instr[] {
  return programOf([...HEAD, ...order, ...TAIL])
}

/** 按挑战的条件（wave32、一个 wave）跑一遍。 */
export function runOrder(order: readonly string[]): Run {
  return simulate(fullProgram(order), { waveSize: WAVE_SIZE, waves: WAVES })
}

/** ★2：不超过这么多周期（示意）。 */
export const TARGET_CYCLES = runOrder(MERGED_ORDER).cycles
/** ★3：最少的周期数（示意）。 */
export const BEST_CYCLES = runOrder(BEST_ORDER).cycles

export const STAR_LABELS = [
  '结果对：每条指令读的数，都等到了再读',
  `只等一趟显存：一个 wave 不超过 ${TARGET_CYCLES} 个周期（示意）`,
  `周期最少：${BEST_CYCLES} 个周期（示意）`,
] as const

/** 草稿槽里读出来的顺序可能是旧版本或被手改坏：不是那八行的一种排列，就回到起点。 */
export function normalizeOrder(raw: unknown): string[] {
  if (!Array.isArray(raw) || raw.length !== START_ORDER.length) return [...START_ORDER]
  const ids = raw.filter((id): id is string => typeof id === 'string' && START_ORDER.includes(id))
  return new Set(ids).size === START_ORDER.length ? ids : [...START_ORDER]
}

/** 第 index 行（中间八行里的序号）往上或往下挪一行；挪不动时原样返回一份拷贝。 */
export function moveLine(order: readonly string[], index: number, dir: -1 | 1): string[] {
  const next = [...order]
  const to = index + dir
  if (index < 0 || index >= next.length || to < 0 || to >= next.length) return next
  ;[next[index], next[to]] = [next[to], next[index]]
  return next
}

/** 程序里第 at 条（含固定的头两行）在页面上是第几行。 */
export const lineNo = (at: number) => at + 1

// ── 星级判定 ─────────────────────────────────────────────────────────────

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
  /** 这一次的周期数（示意），结果不对时也照样数。 */
  cycles: number
}

/** 一处读错写成「现象 + 原因 + 怎么改」：只说第一处，改完再运行会接着指出下一处。 */
export function explainHazard(program: readonly Instr[], h: Hazard): Problem {
  const reader = program[h.at]
  const line = lineNo(h.at)
  const name = `第 ${line} 行的 ${reader.op}`
  if (h.kind === 'late') {
    // 挑战里的寄存器要么启动时就有，要么程序里有一条写它：late 的 writer 一定找得到。
    const writer = program[h.writer]
    return {
      symptom: `\`z[i]\` 算错了：${name} 读 ${h.reg} 的时候，${h.reg} 还没人写过。`,
      cause: `写 ${h.reg} 的是第 ${lineNo(h.writer)} 行的 ${writer.op}，排在它后面。一个 wave 按程序顺序发指令，读到的是 ${h.reg} 原来的值。`,
      fix: `把 ${writer.op}（${writer.note}）挪到第 ${line} 行前面。`,
    }
  }
  const writer = program[h.writer]
  const counter = writer.counter!
  const { name: cnt, op } = COUNTERS[counter]
  const order = counter === 'km' ? '（标量读乱序回来，只能等到 0）' : ''
  return {
    symptom: `\`z[i]\` 可能算错：${name} 读 ${h.reg} 的时候，第 ${lineNo(h.writer)} 行 ${writer.op}（${writer.note}）的数可能还在路上。`,
    cause: `访存发出去以后，wave 不等结果，接着发后面的指令；硬件不替程序等访存的结果（ISA 5.7 节）。这两行中间没有一条 ${op} 等 ${cnt} 归零${order}，读到的可能是 ${h.reg} 原来的值。`,
    fix: `把一条 ${op} 挪到第 ${lineNo(h.writer)} 行和第 ${line} 行之间。`,
  }
}

/** order 里两次 global_load 中间夹着一条等向量读的 s_wait：第二次读要等第一次回来才发出去。 */
export function loadsSplit(order: readonly string[]): boolean {
  const [first, second] = [order.indexOf('lx'), order.indexOf('ly')].sort((a, b) => a - b)
  return order.slice(first + 1, second).some((id) => INSTRS[id].wait?.counter === 'load')
}

/**
 * 星级判定（06 第 7 节）：输入中间八行的顺序，输出三颗星各自成立没有和下一步的一句话。
 * ★1 hazardsOf 查不出读错；★2 一个 wave 不超过 TARGET_CYCLES 个周期；★3 等于 BEST_CYCLES。★1 不成立时一颗都不发。
 */
export function judge(order: readonly string[]): Verdict {
  const o = normalizeOrder(order)
  const program = fullProgram(o)
  const cycles = runOrder(o).cycles
  const hazards = hazardsOf(program)
  if (hazards.length) {
    const error = explainHazard(program, hazards[0])
    return { earned: [false, false, false], next: error.fix, error, cycles }
  }

  const total = `一个 wave 跑了 ${cycles} 个周期（示意）`
  if (cycles > TARGET_CYCLES) {
    const why = loadsSplit(o)
      ? '两次 global_load_b32 中间夹着一条 s_wait_loadcnt：读 `y[i]` 要等 `x[i]` 回来才发出去，wave 等了两趟显存。'
      : ''
    return { earned: [true, false, false], next: `${total}，目标是不超过 ${TARGET_CYCLES}。${why}`, cycles }
  }

  if (cycles > BEST_CYCLES) {
    const why = o.indexOf('a0') > o.indexOf('wk')
      ? `等参数的那段时间，wave 什么也没做：${INSTRS.a0.op} 不用参数，却排在 ${INSTRS.wk.op} 后面。`
      : ''
    return { earned: [true, true, false], next: `${total}，还能少 ${cycles - BEST_CYCLES} 个。${why}`, cycles }
  }

  return {
    earned: [true, true, true],
    next: `${total}：等参数的时候先把地址算好，两次读一起在路上，只等一趟显存。`,
    cycles,
  }
}

/** 看答案时给的代码：周期最少的那种顺序，完整的程序，一行一条。 */
export const ANSWER_CODE = fullProgram(BEST_ORDER).map(asmLine).join('\n')

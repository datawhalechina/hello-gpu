/**
 * 1-10 单步显微镜模型：把任意单步拍（并行拍或逐小队步）或同步段精确还原成：
 * - 当前每个 block 的执行阶段、循环跨度 s（含翻倍前后）、while 真假、if 筛人结果；
 * - 本组两支 32 线程小队（t=0..31、t=32..63）每个工位的实时状态；
 * - 组内 __syncthreads() 闸门的实时状态（逐小队时 1/2 等待、到齐时 2/2 放行、漏写同步时红色抢跑）；
 * - 显存 a -> 货架 box 的搬运明细、货架两两配对的动态弧线（含 if 拍的虚线预告与相加拍的流光实线）、
 *   每一格写入前后的具体算式（如 box[0](528) + box[32](1552) => 2080），以及写回 out[0] 的排队明细。
 *
 * 纯 TypeScript，只用可擦除语法，带 .ts 后缀，node --test 可直接导入。
 */
import { stepGroups, type Launch, type SandboxStep, type StepGroup } from '../../components/kit/sandbox/run.ts'
import type { TimelineEpoch } from '../../components/kit/wave-view/swimlane.ts'
import type { Arg, OobRead, Race, RunResult, SimEvent } from '../../sim/lockstep.ts'
import { SHELF, WAVE, roundsOf, unputReads } from './challenge.ts'

export type StepPhaseKind =
  | 'idle'
  | 'init-t'
  | 'load-a'
  | 'barrier-wait'
  | 'barrier-release'
  | 'init-s'
  | 'loop-check'
  | 'if-filter'
  | 'pair-add'
  | 'double-s'
  | 'merge-if'
  | 'merge-out'
  | 'done'

export type LaneState = 'active' | 'selected' | 'masked' | 'waiting' | 'empty'

export interface StepLoadItem {
  thread: number
  wave: number
  aIdx: number
  aVal: number
  boxIdx: number
}

export interface StepPairItem {
  thread: number
  wave: number
  readIdx: number
  writeIdx: number
  lhsBefore: number | null
  rhsVal: number | null
  sumAfter: number | null
  crossWave: boolean
  early: boolean
  unput: boolean
  oob: boolean
  /** true 表示当前处于 if 条件筛选拍，预告下一拍即将配对相加的两格 */
  preview: boolean
}

export interface StepSlotDelta {
  index: number
  before: number | null
  rhs: number | null
  after: number | null
  fromBox: number | null
  fromA: number | null
}

export interface StepOutAction {
  op: 'store' | 'atomic'
  threads: number[]
  boxIndices: number[]
  before: number
  after: number
  seen: number | null
  kept: number | null
  race: boolean
}

export interface SquadLiveDetail {
  wave: number
  firstThread: number
  lastThread: number
  threads: number
  status: 'working' | 'checking' | 'skipped' | 'waiting-gate' | 'released-gate' | 'lagging' | 'ahead-done' | 'idle'
  line: number | null
  activeCount: number
  lanes: LaneState[]
  caption: string
}

export interface GateLiveDetail {
  state: 'idle' | 'waiting' | 'released' | 'broken-race'
  line: number | null
  arrived: number
  total: number
  arrivedWaves: boolean[]
  text: string
}

export interface BlockStepDetail {
  block: number
  started: boolean
  finished: boolean
  activeNow: boolean
  currentLines: number[]
  phaseKind: StepPhaseKind
  phaseLabel: string
  stride: number | null
  prevStride: number | null
  round: number | null
  totalRounds: number
  loopCheck: { expr: string; sVal: number | null; passed: boolean } | null
  ifFilter: { expr: string; passed: number; checked: number; isMergeIf: boolean } | null
  squads: SquadLiveDetail[]
  gate: GateLiveDetail
  aSlice: { start: number; end: number; firstVals: number[]; secondVals: number[] }
  globalLoads: StepLoadItem[]
  pairs: StepPairItem[]
  slotDeltas: Map<number, StepSlotDelta>
  outAction: StepOutAction | null
  formulas: string[]
  narration: string
}

export interface OutTickItem {
  /** 在本拍写 out[0] 序列中的序号（1..N） */
  order: number
  block: number
  wave: number
  /** block 内线程号 threadIdx.x */
  thread: number
  /** 读取的货架格子下标（若直接加常数则为 null） */
  boxIdx: number | null
  /** 线程手上要加进去（或写进去）的数值 */
  addVal: number
  /** 本线程进闸前 out[0] 的值 */
  before: number
  /** 本线程写完后 out[0] 的值 */
  after: number
  op: 'atomic' | 'store'
  /** 普通加撞车时是否最终保留下来（原子加全为 true） */
  survived: boolean
}

export interface ReductionInspection {
  mode: 'step' | 'epoch' | 'overview'
  isParallelStep: boolean
  exact: boolean
  blocks: BlockStepDetail[]
  outBefore: number
  outAfter: number
  outQueue: number
  /** 本拍（或本段）往 out[0] 写入的逐线程排队序列，供「一个一个加」动画逐笔回放 */
  outTicks: OutTickItem[]
}

export interface StepJumpAnchor {
  key: string
  label: string
  beatIndex: number
  endBeatIndex: number
  hasRace: boolean
}

interface SourceLines {
  initTLine: number
  initSLine: number
  whileLine: number
  stopExpr: string
  ifModLine: number
  doubleSLine: number
  barrierLines: Set<number>
}

function stripComment(line: string): string {
  const cpp = line.indexOf('//')
  const py = line.indexOf('#')
  let cut = line.length
  if (cpp >= 0) cut = Math.min(cut, cpp)
  if (py >= 0) cut = Math.min(cut, py)
  return line.slice(0, cut).trim()
}

export function parseReductionLines(source: string): SourceLines {
  let initTLine = -1
  let initSLine = -1
  let whileLine = -1
  let stopExpr = 'blockDim.x'
  let ifModLine = -1
  let doubleSLine = -1
  const barrierLines = new Set<number>()

  const rows = (source || '').split('\n')
  rows.forEach((raw, idx) => {
    const ln = idx + 1
    const clean = stripComment(raw)
    if (!clean) return
    if (initTLine < 0 && /\bt\s*=\s*threadIdx\.x\b/.test(clean)) initTLine = ln
    if (initSLine < 0 && /\bs\s*=\s*1\b/.test(clean)) initSLine = ln
    if (whileLine < 0 && /^while\b/.test(clean)) {
      whileLine = ln
      const m = clean.match(/^while\s*(?:\(\s*(.+?)\s*\)\s*\{?|\s+(.+?)\s*:)\s*$/)
      const expr = (m?.[1] ?? m?.[2] ?? '').trim()
      if (expr) stopExpr = expr
    }
    if (ifModLine < 0 && /\bif\b.*%.*==\s*0/.test(clean)) ifModLine = ln
    if (doubleSLine < 0 && (/\bs\s*=\s*s\s*\*\s*2\b/.test(clean) || /\bs\s*\*=\s*2\b/.test(clean))) doubleSLine = ln
    if (/\b__syncthreads\s*\(|\bsyncthreads\s*\(/.test(clean)) barrierLines.add(ln)
  })

  return { initTLine, initSLine, whileLine, stopExpr, ifModLine, doubleSLine, barrierLines }
}

function activeLanesOf(mask: string): number[] {
  const out: number[] = []
  for (let i = 0; i < mask.length; i++) if (mask.charCodeAt(i) === 49) out.push(i)
  return out
}

function hasOp(events: readonly SimEvent[], g: StepGroup, op: SimEvent['op'], space?: SimEvent['space'], array?: string): boolean {
  for (let i = g.from; i < g.to; i++) {
    const e = events[i]
    if (e.op !== op) continue
    if (space && e.space !== space) continue
    if (array && e.array !== array) continue
    return true
  }
  return false
}

interface MaskedReplay {
  shelves: Map<number, (number | null)[]>
  out: number
  queue: number
  lastSeenOut: number | null
  lastKeptThread: number | null
  nowOutTicks: OutTickItem[]
}

function replayByMask(
  result: RunResult,
  args: Readonly<Record<string, Arg>>,
  mask: Uint8Array,
  nowMask?: Uint8Array,
): MaskedReplay {
  const arrays: Record<string, number[]> = {}
  for (const [name, arg] of Object.entries(args)) {
    if ('data' in arg) arrays[name] = Array.from(arg.data)
  }
  const shelves = new Map<number, (number | null)[]>()
  const getShelf = (b: number) => {
    let s = shelves.get(b)
    if (!s) shelves.set(b, (s = new Array<number | null>(SHELF).fill(null)))
    return s
  }
  const readVal = (e: SimEvent, idx: number): number => {
    if (e.space === 'lds') return getShelf(e.block)[idx] ?? 0
    return arrays[e.array ?? '']?.[idx] ?? 0
  }

  let queue = 0
  let lastSeenOut: number | null = null
  let lastKeptThread: number | null = null
  const nowOutTicks: OutTickItem[] = []
  const waveSize = result.wave || WAVE
  const allGroups = stepGroups(result.events)

  for (const g of allGroups) {
    let included = false
    for (let i = g.from; i < g.to; i++) {
      if (mask[i] === 1) {
        included = true
        break
      }
    }
    if (!included) continue

    const sums = new Map<number, number>()
    const ldsValByLane = new Map<number, { idx: number; val: number }>()
    let seen: number | null = null
    for (let i = g.from; i < g.to; i++) {
      if (mask[i] !== 1) continue
      const e = result.events[i]
      if (e.op !== 'load') continue
      const lanes = activeLanesOf(e.mask)
      const addrs = e.addrs ?? []
      for (let k = 0; k < addrs.length; k++) {
        const v = readVal(e, addrs[k])
        sums.set(lanes[k], (sums.get(lanes[k]) ?? 0) + v)
        if (e.space === 'lds' && e.array === 'box') {
          ldsValByLane.set(lanes[k], { idx: addrs[k], val: v })
        }
        if (e.space === 'global' && e.array === 'out') seen = v
      }
    }

    for (let i = g.from; i < g.to; i++) {
      if (mask[i] !== 1) continue
      const e = result.events[i]
      if (e.op !== 'store' && e.op !== 'atomic') continue
      const lanes = activeLanesOf(e.mask)
      const addrs = e.addrs ?? []
      if (e.space === 'lds' && e.array === 'box') {
        const s = getShelf(e.block)
        for (let k = 0; k < addrs.length; k++) {
          const idx = addrs[k]
          if (idx < 0 || idx >= SHELF) continue
          const v = sums.get(lanes[k]) ?? 0
          s[idx] = e.op === 'atomic' ? (s[idx] ?? 0) + v : v
        }
      } else if (e.space === 'global' && e.array) {
        const data = arrays[e.array]
        if (!data) continue
        if (e.array === 'out' && e.op === 'atomic') queue += addrs.length
        const isNow = Boolean(nowMask && nowMask[i] === 1)
        const waveOldOut = data[0] ?? 0
        for (let k = 0; k < addrs.length; k++) {
          const idx = addrs[k]
          if (idx < 0 || idx >= data.length) continue
          const v = sums.get(lanes[k]) ?? 0
          const beforeVal = e.op === 'atomic' ? data[idx] : (seen ?? waveOldOut)
          data[idx] = e.op === 'atomic' ? data[idx] + v : v
          if (e.array === 'out' && idx === 0) {
            const th = e.wave * waveSize + lanes[k]
            lastSeenOut = seen
            lastKeptThread = e.op === 'store' ? th : null
            if (isNow) {
              const ldsItem = ldsValByLane.get(lanes[k])
              const addVal = ldsItem ? ldsItem.val : (e.op === 'atomic' ? v : v - (seen ?? 0))
              nowOutTicks.push({
                order: nowOutTicks.length + 1,
                block: e.block,
                wave: e.wave,
                thread: th,
                boxIdx: ldsItem ? ldsItem.idx : null,
                addVal,
                before: beforeVal,
                after: data[idx],
                op: e.op === 'atomic' ? 'atomic' : 'store',
                survived: e.op === 'atomic',
              })
            }
          }
        }
      }
    }
  }

  // 若本拍是普通写（store），只有最后一个写到 out[0] 的线程真正留了下来，前面的全被覆盖
  if (nowOutTicks.length > 0 && nowOutTicks.some((t) => t.op === 'store')) {
    for (let i = 0; i < nowOutTicks.length; i++) {
      nowOutTicks[i].survived = i === nowOutTicks.length - 1
    }
  }

  return {
    shelves,
    out: arrays.out?.[0] ?? 0,
    queue,
    lastSeenOut,
    lastKeptThread,
    nowOutTicks,
  }
}

function extractPairsFromGroup(
  g: StepGroup,
  events: readonly SimEvent[],
  waveSize: number,
  beforeShelf: readonly (number | null)[],
  afterShelf: readonly (number | null)[],
  earlyIndices: ReadonlySet<number>,
  unputIndices: ReadonlySet<number>,
  oobIndices: ReadonlySet<number>,
  preview: boolean,
): StepPairItem[] {
  const own = events.slice(g.from, g.to)
  const ldsLoads = own.filter((e) => e.op === 'load' && e.space === 'lds' && e.array === 'box')
  const ldsStores = own.filter((e) => (e.op === 'store' || e.op === 'atomic') && e.space === 'lds' && e.array === 'box')
  if (ldsStores.length !== 1 || ldsLoads.length < 1) return []

  const storeEv = ldsStores[0]
  const storeLanes = activeLanesOf(storeEv.mask)
  const storeAddrs = storeEv.addrs ?? []
  const partnerEv = ldsLoads.find((le) => {
    const a = le.addrs ?? []
    return a.some((v, idx) => v !== storeAddrs[idx])
  })
  if (!partnerEv) return []

  const pAddrs = partnerEv.addrs ?? []
  const firstThread = g.wave * waveSize
  const items: StepPairItem[] = []

  for (let k = 0; k < storeAddrs.length; k++) {
    const readIdx = pAddrs[k]
    const writeIdx = storeAddrs[k]
    if (readIdx === undefined || writeIdx === undefined) continue
    const thread = firstThread + storeLanes[k]
    const oob = readIdx < 0 || readIdx >= SHELF
    const lhsBefore = writeIdx >= 0 && writeIdx < SHELF ? beforeShelf[writeIdx] : null
    const rhsVal = !oob ? beforeShelf[readIdx] : 0
    const sumAfter = preview
      ? (lhsBefore !== null ? lhsBefore + (rhsVal ?? 0) : null)
      : (writeIdx >= 0 && writeIdx < SHELF ? afterShelf[writeIdx] : null)
    const srcWave = Math.floor(readIdx / waveSize)
    items.push({
      thread,
      wave: g.wave,
      readIdx,
      writeIdx,
      lhsBefore,
      rhsVal,
      sumAfter,
      crossWave: !oob && srcWave !== g.wave,
      early: earlyIndices.has(readIdx),
      unput: !oob && (unputIndices.has(readIdx) || beforeShelf[readIdx] === null),
      oob,
      preview,
    })
  }
  return items
}

export function inspectReductionState(params: {
  result: RunResult | null
  launch: Launch
  args: Readonly<Record<string, Arg>>
  source?: string | null
  step?: SandboxStep | null
  epoch?: TimelineEpoch | null
}): ReductionInspection | null {
  const { result, launch, args, step, epoch } = params
  if (!result || !result.ok) return null
  const { events } = result
  const nEvents = events.length
  const waveSize = result.wave || WAVE
  const wavesPerBlock = Math.max(1, Math.ceil(launch.block / waveSize))
  const lines = parseReductionLines(params.source ?? '')
  const allGroups = stepGroups(events)
  const totalRounds = roundsOf(result)

  let mode: ReductionInspection['mode'] = 'overview'
  let isParallelStep = false
  const doneMask = new Uint8Array(nEvents)
  const nowMask = new Uint8Array(nEvents)

  if (step) {
    mode = 'step'
    if (step.doneEvents && step.nowEvents) {
      isParallelStep = true
      doneMask.set(step.doneEvents)
      nowMask.set(step.nowEvents)
    } else {
      isParallelStep = false
      for (let i = 0; i < Math.min(step.group.to, nEvents); i++) doneMask[i] = 1
      for (let i = Math.max(0, step.group.from); i < Math.min(step.group.to, nEvents); i++) nowMask[i] = 1
    }
  } else if (epoch) {
    mode = 'epoch'
    isParallelStep = true
    for (let i = 0; i < Math.min(epoch.to, nEvents); i++) doneMask[i] = 1
    for (let i = Math.max(0, epoch.from); i < Math.min(epoch.to, nEvents); i++) nowMask[i] = 1
  } else {
    mode = 'overview'
    isParallelStep = true
    doneMask.fill(1)
  }

  const beforeMask = new Uint8Array(nEvents)
  for (let i = 0; i < nEvents; i++) {
    if (doneMask[i] === 1 && nowMask[i] === 0) beforeMask[i] = 1
  }
  const fullMask = new Uint8Array(nEvents)
  fullMask.fill(1)

  const beforeRep = replayByMask(result, args, beforeMask)
  const afterRep = replayByMask(result, args, doneMask, nowMask)
  const fullRep = mode === 'overview' ? afterRep : replayByMask(result, args, fullMask)
  const exact = fullRep.out === (result.arrays.out?.[0] ?? 0)

  // 到当前已执行事件为止的最大 step 号（用于判定哪些数据竞争/越界在此时已经发生）
  const doneSteps = new Set<number>()
  for (let i = 0; i < nEvents; i++) if (doneMask[i] === 1) doneSteps.add(events[i].step)

  const aData = 'a' in args && 'data' in args.a ? Array.from(args.a.data) : []
  const unputsAll = unputReads(result)

  // 按 (block, wave) 归档全部 StepGroup，便于查找 nextGroup（预告 if 筛人结果与 while 去向）
  const waveGroupMap = new Map<string, StepGroup[]>()
  for (const g of allGroups) {
    const key = `${g.block}:${g.wave}`
    let arr = waveGroupMap.get(key)
    if (!arr) waveGroupMap.set(key, (arr = []))
    arr.push(g)
  }

  const groupHasMask = (g: StepGroup, m: Uint8Array): boolean => {
    for (let i = g.from; i < g.to; i++) if (m[i] === 1) return true
    return false
  }

  const blocks: BlockStepDetail[] = Array.from({ length: launch.grid }, (_, block): BlockStepDetail => {
    const bShelfBefore = exact
      ? (beforeRep.shelves.get(block) ?? new Array<number | null>(SHELF).fill(null))
      : new Array<number | null>(SHELF).fill(null)
    const bShelfAfter = exact
      ? (afterRep.shelves.get(block) ?? new Array<number | null>(SHELF).fill(null))
      : new Array<number | null>(SHELF).fill(null)

    const earlyIndices = new Set<number>()
    for (const d of result.diagnostics) {
      if (d.kind === 'race' && d.space === 'lds' && d.first.block === block && d.first.op === 'read' && doneSteps.has(d.first.step)) {
        earlyIndices.add(d.index)
      }
    }
    const unputIndices = new Set<number>()
    for (const u of unputsAll) {
      if (u.block === block && doneSteps.has(u.step)) unputIndices.add(u.index)
    }
    const oobIndices = new Set<number>()
    for (const d of result.diagnostics) {
      if (d.kind === 'oob-read' && d.space === 'lds' && d.block === block && doneSteps.has(d.step)) {
        oobIndices.add(d.index)
      }
    }

    const bAllGroups = allGroups.filter((g) => g.block === block)
    const bDoneGroups = bAllGroups.filter((g) => groupHasMask(g, doneMask))
    const bNowGroups = bAllGroups.filter((g) => groupHasMask(g, nowMask))
    const started = bDoneGroups.length > 0
    const finished = bAllGroups.length > 0 && bDoneGroups.length === bAllGroups.length && bNowGroups.length === 0
    const activeNow = bNowGroups.length > 0

    // 每支小队的进度与栅栏计数
    const barriersDone: number[] = []
    const barrierLineAtCount: (number | null)[] = []
    const nowBarrierByWave: boolean[] = []
    const strideByWave: (number | null)[] = []
    const prevStrideByWave: (number | null)[] = []
    const doublingsByWave: number[] = []

    for (let w = 0; w < wavesPerBlock; w++) {
      const wAll = waveGroupMap.get(`${block}:${w}`) ?? []
      const wBefore = wAll.filter((g) => groupHasMask(g, beforeMask))
      const wDone = wAll.filter((g) => groupHasMask(g, doneMask))
      const wNow = wAll.filter((g) => groupHasMask(g, nowMask))

      const bGroups = wDone.filter((g) => hasOp(events, g, 'barrier'))
      barriersDone.push(bGroups.length)
      barrierLineAtCount.push(bGroups.length ? bGroups[bGroups.length - 1].line : null)
      nowBarrierByWave.push(wNow.some((g) => hasOp(events, g, 'barrier')))

      const inited = lines.initSLine > 0 && wDone.some((g) => g.line === lines.initSLine)
      if (!inited) {
        strideByWave.push(null)
        prevStrideByWave.push(null)
        doublingsByWave.push(0)
      } else {
        const dblBefore = lines.doubleSLine > 0 ? wBefore.filter((g) => g.line === lines.doubleSLine).length : 0
        const dblDone = lines.doubleSLine > 0 ? wDone.filter((g) => g.line === lines.doubleSLine).length : 0
        doublingsByWave.push(dblDone)
        strideByWave.push(2 ** dblDone)
        prevStrideByWave.push(dblDone > dblBefore ? 2 ** dblBefore : null)
      }
    }

    // 组内同步闸门状态判定
    const maxBar = Math.max(0, ...barriersDone)
    const minBar = Math.min(...barriersDone)
    const blockHasLdsRace = result.diagnostics.some(
      (d) => d.kind === 'race' && d.space === 'lds' && d.first.block === block,
    )
    const maxDbl = Math.max(0, ...doublingsByWave)
    const minDbl = Math.min(...doublingsByWave)
    const wavesDivergedUnsynced = wavesPerBlock > 1 && blockHasLdsRace && (
      maxDbl !== minDbl
      || (bNowGroups.length === 1 && bDoneGroups.some((g) => g.line === lines.whileLine) && maxBar === minBar && !nowBarrierByWave.some(Boolean))
    )

    let gate: GateLiveDetail
    if (wavesPerBlock > 1 && maxBar > minBar) {
      const waitWaveIdx = barriersDone.findIndex((c) => c === maxBar)
      const waitLine = barrierLineAtCount[waitWaveIdx] ?? null
      const arrivedWaves = barriersDone.map((c) => c >= maxBar)
      const arrived = arrivedWaves.filter(Boolean).length
      const arrivedNames = arrivedWaves.map((ok, idx) => (ok ? `小队 ${idx}` : null)).filter(Boolean).join('、')
      const pendingNames = arrivedWaves.map((ok, idx) => (!ok ? `小队 ${idx}` : null)).filter(Boolean).join('、')
      gate = {
        state: 'waiting',
        line: waitLine,
        arrived,
        total: wavesPerBlock,
        arrivedWaves,
        text: `‖ 第 ${waitLine} 行 __syncthreads() 拦截等待（${arrived}/${wavesPerBlock} 到站）：${arrivedNames} 已停在闸门前，必须等 ${pendingNames} 也执行到这里才放行！`,
      }
    } else if (nowBarrierByWave.some(Boolean) && maxBar > 0 && maxBar === minBar) {
      const barLine = bNowGroups.find((g) => hasOp(events, g, 'barrier'))?.line ?? barrierLineAtCount[0]
      gate = {
        state: 'released',
        line: barLine ?? null,
        arrived: wavesPerBlock,
        total: wavesPerBlock,
        arrivedWaves: new Array<boolean>(wavesPerBlock).fill(true),
        text: wavesPerBlock > 1
          ? `✓ 第 ${barLine} 行 __syncthreads() 同步放行：本组 ${wavesPerBlock}/${wavesPerBlock} 支小队（${launch.block} 个线程）全部到齐，货架数据就绪，整组一起往下走！`
          : `✓ 第 ${barLine} 行 __syncthreads() 通过：本组 1/1 支小队（${launch.block} 个线程）到齐放行。`,
      }
    } else if (wavesDivergedUnsynced && mode !== 'overview') {
      gate = {
        state: 'broken-race',
        line: null,
        arrived: 0,
        total: wavesPerBlock,
        arrivedWaves: new Array<boolean>(wavesPerBlock).fill(false),
        text: '✕ 此处未写 __syncthreads()：没有同步闸门拦住，小队 0 不等小队 1 直接独自往下抢跑！',
      }
    } else {
      gate = {
        state: 'idle',
        line: null,
        arrived: 0,
        total: wavesPerBlock,
        arrivedWaves: new Array<boolean>(wavesPerBlock).fill(false),
        text: wavesPerBlock > 1
          ? `组内同步轨道（__syncthreads 只等 block ${block} 自己的 ${wavesPerBlock} 支小队，不管其他 block）`
          : `组内单小队轨道（本组 ${launch.block} 线程锁步同行）`,
      }
    }

    // 收集本拍的访存、配对、条件筛选与小队状态
    const globalLoads: StepLoadItem[] = []
    const pairs: StepPairItem[] = []
    const slotDeltas = new Map<number, StepSlotDelta>()
    let outAction: StepOutAction | null = null
    let loopCheck: BlockStepDetail['loopCheck'] = null
    let ifFilter: BlockStepDetail['ifFilter'] = null

    const squads: SquadLiveDetail[] = []

    for (let w = 0; w < 2; w++) {
      const firstThread = w * waveSize
      const threads = Math.max(0, Math.min(waveSize, launch.block - firstThread))
      const lastThread = firstThread + Math.max(0, threads - 1)

      if (threads <= 0) {
        squads.push({
          wave: w,
          firstThread,
          lastThread: firstThread + waveSize - 1,
          threads: 0,
          status: 'idle',
          line: null,
          activeCount: 0,
          lanes: new Array<LaneState>(waveSize).fill('empty'),
          caption: '本组无此小队（仅 32 线程）',
        })
        continue
      }

      const wAll = waveGroupMap.get(`${block}:${w}`) ?? []
      const wDone = wAll.filter((g) => groupHasMask(g, doneMask))
      const wNow = wAll.filter((g) => groupHasMask(g, nowMask))
      const lanes: LaneState[] = Array.from({ length: waveSize }, (_, l) => (l < threads ? 'masked' : 'empty'))

      // 若本小队已超前停在闸门上等另一支小队（逐小队模式）
      if (!wNow.length && gate.state === 'waiting' && gate.arrivedWaves[w]) {
        for (let l = 0; l < threads; l++) lanes[l] = 'waiting'
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: 'waiting-gate',
          line: gate.line,
          activeCount: threads,
          lanes,
          caption: `L${gate.line} · 已停在闸门等另一队`,
        })
        continue
      }

      // 若本小队在本拍没有动作（例如 s=32 相加拍时小队 1 已跳过 if，或漏写同步时小队 1 滞后 / 小队 0 已跑完）
      if (!wNow.length) {
        if (mode === 'overview' || (wDone.length === wAll.length && wAll.length > 0)) {
          const doneStatus = wavesDivergedUnsynced && mode !== 'overview' ? 'ahead-done' : 'idle'
          squads.push({
            wave: w,
            firstThread,
            lastThread,
            threads,
            status: doneStatus,
            line: wDone.length ? wDone[wDone.length - 1].line : null,
            activeCount: 0,
            lanes,
            caption: doneStatus === 'ahead-done' ? '已独自跑完收工（未等小队 1）' : (started ? '本组已走完' : '待命'),
          })
        } else if (!wDone.length) {
          squads.push({
            wave: w,
            firstThread,
            lastThread,
            threads,
            status: 'idle',
            line: null,
            activeCount: 0,
            lanes,
            caption: '尚未执行',
          })
        } else if (wavesDivergedUnsynced) {
          const lastLn = wDone[wDone.length - 1].line
          squads.push({
            wave: w,
            firstThread,
            lastThread,
            threads,
            status: 'lagging',
            line: lastLn,
            activeCount: 0,
            lanes,
            caption: `滞后在 L${lastLn}（小队 0 没等它！）`,
          })
        } else {
          const lastLn = wDone[wDone.length - 1].line
          squads.push({
            wave: w,
            firstThread,
            lastThread,
            threads,
            status: 'skipped',
            line: lastLn,
            activeCount: 0,
            lanes,
            caption: '0/32 满足 if · 全队空转待命',
          })
        }
        continue
      }

      // 在 epoch 模式下 wNow 有多步，挑核心访存步；在 step 模式下 wNow 只有 1 步
      const primaryG = wNow.length === 1
        ? wNow[0]
        : ([...wNow].reverse().find((g) =>
            hasOp(events, g, 'store') || hasOp(events, g, 'atomic') || hasOp(events, g, 'load', 'lds'),
          ) ?? wNow[wNow.length - 1])

      // 逐个处理本小队在 wNow 中的访存与配对
      for (const g of wNow) {
        const own = events.slice(g.from, g.to)
        const gLoads = own.filter((e) => e.op === 'load' && e.space === 'global' && e.array === 'a')
        const ldsStores = own.filter((e) => (e.op === 'store' || e.op === 'atomic') && e.space === 'lds' && e.array === 'box')
        if (gLoads.length === 1 && ldsStores.length === 1) {
          const lLanes = activeLanesOf(ldsStores[0].mask)
          const aAddrs = gLoads[0].addrs ?? []
          const bAddrs = ldsStores[0].addrs ?? []
          for (let k = 0; k < bAddrs.length; k++) {
            const aIdx = aAddrs[k] ?? 0
            const boxIdx = bAddrs[k] ?? 0
            const aVal = aData[aIdx] ?? 0
            globalLoads.push({ thread: firstThread + lLanes[k], wave: w, aIdx, aVal, boxIdx })
            if (exact && boxIdx >= 0 && boxIdx < SHELF) {
              slotDeltas.set(boxIdx, { index: boxIdx, before: null, rhs: aVal, after: bShelfAfter[boxIdx], fromBox: null, fromA: aIdx })
            }
          }
        }

        const hopList = extractPairsFromGroup(
          g, events, waveSize, bShelfBefore, bShelfAfter, earlyIndices, unputIndices, oobIndices, false,
        )
        for (const p of hopList) {
          pairs.push(p)
          if (exact && p.writeIdx >= 0 && p.writeIdx < SHELF) {
            slotDeltas.set(p.writeIdx, {
              index: p.writeIdx,
              before: p.lhsBefore,
              rhs: p.rhsVal,
              after: p.sumAfter,
              fromBox: p.readIdx,
              fromA: null,
            })
          }
        }

        const outWritesEv = own.filter((e) => (e.op === 'store' || e.op === 'atomic') && e.space === 'global' && e.array === 'out')
        if (outWritesEv.length) {
          const ev = outWritesEv[0]
          const oLanes = activeLanesOf(ev.mask)
          const ldsReadEv = own.find((e) => e.op === 'load' && e.space === 'lds' && e.array === 'box')
          const boxAddrs = ldsReadEv?.addrs ?? []
          const ths = oLanes.map((l) => firstThread + l)
          const hasGlobalRace = result.diagnostics.some(
            (d): d is Race => d.kind === 'race' && d.space === 'global' && d.array === 'out',
          )
          if (!outAction) {
            outAction = {
              op: ev.op === 'atomic' ? 'atomic' : 'store',
              threads: [...ths],
              boxIndices: [...boxAddrs],
              before: beforeRep.out,
              after: afterRep.out,
              seen: afterRep.lastSeenOut,
              kept: afterRep.lastKeptThread,
              race: hasGlobalRace,
            }
          } else {
            outAction.threads.push(...ths)
            outAction.boxIndices.push(...boxAddrs)
            outAction.after = afterRep.out
          }
        }
      }

      // 单步模式下：专门解析纯 branch 步（while 判断 / if 筛人 + 预告下一拍配对弧线）
      const isPureBranch = wNow.length === 1 && events[primaryG.from]?.op === 'branch' && primaryG.to - primaryG.from === 1
      const gIdxInWave = wAll.indexOf(primaryG)
      const nextWaveG = gIdxInWave >= 0 ? wAll[gIdxInWave + 1] : undefined

      if (isPureBranch && primaryG.line === lines.whileLine) {
        const enters = Boolean(
          nextWaveG
          && nextWaveG.line > lines.whileLine
          && (lines.doubleSLine < 0 || nextWaveG.line <= lines.doubleSLine),
        )
        const sVal = strideByWave[w]
        loopCheck = { expr: lines.stopExpr, sVal, passed: enters }
        const checkLanes = activeLanesOf(events[primaryG.from].mask)
        for (const l of checkLanes) if (l < threads) lanes[l] = enters ? 'selected' : 'masked'
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: 'checking',
          line: primaryG.line,
          activeCount: enters ? checkLanes.length : 0,
          lanes,
          caption: enters
            ? `L${primaryG.line} · s=${sVal} 满足条件，进入本轮`
            : `L${primaryG.line} · s=${sVal} 不满足，退出循环`,
        })
        continue
      }

      if (isPureBranch && primaryG.line === lines.ifModLine) {
        const sVal = strideByWave[w] ?? 1
        const modVal = 2 * sVal
        const nextIsPairBody = Boolean(
          nextWaveG
          && hasOp(events, nextWaveG, 'load', 'lds', 'box')
          && (hasOp(events, nextWaveG, 'store', 'lds', 'box') || hasOp(events, nextWaveG, 'atomic', 'lds', 'box')),
        )
        const passLanes = nextIsPairBody && nextWaveG
          ? activeLanesOf(
              events.slice(nextWaveG.from, nextWaveG.to).find((e) => e.op === 'store' || e.op === 'atomic')?.mask ?? '',
            )
          : []
        for (const l of passLanes) if (l < threads) lanes[l] = 'selected'
        if (nextIsPairBody && nextWaveG) {
          const previewPairs = extractPairsFromGroup(
            nextWaveG, events, waveSize, bShelfAfter, bShelfAfter, earlyIndices, unputIndices, oobIndices, true,
          )
          pairs.push(...previewPairs)
        }
        const checked = activeLanesOf(events[primaryG.from].mask).length
        if (!ifFilter) {
          ifFilter = { expr: `t % ${modVal} == 0`, passed: passLanes.length, checked, isMergeIf: false }
        } else {
          ifFilter.passed += passLanes.length
          ifFilter.checked += checked
        }
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: passLanes.length ? 'checking' : 'skipped',
          line: primaryG.line,
          activeCount: passLanes.length,
          lanes,
          caption: passLanes.length
            ? `L${primaryG.line} · 选中 ${passLanes.length}/${threads} 人（t%${modVal}==0）`
            : `L${primaryG.line} · 0/${threads} 满足，本轮跳过`,
        })
        continue
      }

      if (isPureBranch && primaryG.line !== lines.whileLine && primaryG.line !== lines.ifModLine) {
        // 末尾写回的 if (t == 0)
        const nextIsOut = Boolean(
          nextWaveG && (hasOp(events, nextWaveG, 'store', 'global', 'out') || hasOp(events, nextWaveG, 'atomic', 'global', 'out')),
        )
        const passLanes = nextIsOut && nextWaveG
          ? activeLanesOf(
              events.slice(nextWaveG.from, nextWaveG.to).find((e) => e.op === 'store' || e.op === 'atomic')?.mask ?? '',
            )
          : []
        for (const l of passLanes) if (l < threads) lanes[l] = 'selected'
        const checked = activeLanesOf(events[primaryG.from].mask).length
        if (!ifFilter) {
          ifFilter = { expr: 't == 0', passed: passLanes.length, checked, isMergeIf: true }
        } else {
          ifFilter.passed += passLanes.length
          ifFilter.checked += checked
        }
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: passLanes.length ? 'checking' : 'skipped',
          line: primaryG.line,
          activeCount: passLanes.length,
          lanes,
          caption: passLanes.length
            ? `L${primaryG.line} · 仅选中线程 ${firstThread + passLanes[0]} 负责写回`
            : `L${primaryG.line} · 0/${threads} 选中，无需写回`,
        })
        continue
      }

      // 常规执行步或栅栏步
      if (wNow.length === 1 && hasOp(events, primaryG, 'barrier')) {
        const bLanes = activeLanesOf(events[primaryG.from].mask)
        const st: LaneState = gate.state === 'waiting' ? 'waiting' : 'selected'
        for (const l of bLanes) if (l < threads) lanes[l] = st
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: gate.state === 'waiting' ? 'waiting-gate' : 'released-gate',
          line: primaryG.line,
          activeCount: bLanes.length,
          lanes,
          caption: gate.state === 'waiting'
            ? `L${primaryG.line} · 到达闸门，等待另一队 (${gate.arrived}/${gate.total})`
            : `L${primaryG.line} · ${bLanes.length}/${threads} 人在闸门到齐放行`,
        })
        continue
      }

      // 在 epoch 模式下若本段包含 while 但本队没有任何访存，标成空转跳过
      const epochHasLoopNoWork = wNow.length > 1
        && !hasOp(events, primaryG, 'store')
        && !hasOp(events, primaryG, 'atomic')
        && wNow.some((g) => g.line === lines.whileLine)

      if (epochHasLoopNoWork) {
        squads.push({
          wave: w,
          firstThread,
          lastThread,
          threads,
          status: 'skipped',
          line: primaryG.line,
          activeCount: 0,
          lanes,
          caption: '本段无满足条件的线程 · 空转过闸门',
        })
        continue
      }

      const memEv = events.slice(primaryG.from, primaryG.to).find((e) => e.op === 'store' || e.op === 'atomic')
        ?? events[primaryG.from]
      const actLanes = activeLanesOf(memEv?.mask ?? '')
      for (const l of actLanes) if (l < threads) lanes[l] = 'active'

      let cap = `L${primaryG.line} · ${actLanes.length}/${threads} 线程执行`
      if (globalLoads.some((x) => x.wave === w)) {
        cap = `L${primaryG.line} · ${actLanes.length} 人把 a[${firstThread + block * launch.block}..${lastThread + block * launch.block}] 放上货架`
      } else if (pairs.some((x) => x.wave === w && !x.preview)) {
        const wPairs = pairs.filter((x) => x.wave === w && !x.preview)
        const cross = wPairs.some((x) => x.crossWave)
        cap = cross
          ? `L${primaryG.line} · t=${wPairs[0].thread} 跨中线取 box[${wPairs[0].readIdx}] 合拢`
          : `L${primaryG.line} · ${actLanes.length} 人各加右边隔 ${wPairs[0].readIdx - wPairs[0].writeIdx} 格`
      } else if (outAction && outAction.threads.some((t) => t >= firstThread && t <= lastThread)) {
        const cnt = outAction.threads.filter((t) => t >= firstThread && t <= lastThread).length
        cap = outAction.op === 'atomic'
          ? `L${primaryG.line} · ${cnt} 人原子加写 out[0]`
          : `L${primaryG.line} · ${cnt} 人普通写 out[0]`
      } else if (primaryG.line === lines.initTLine) {
        cap = `L${primaryG.line} · 领组内工位号 t = ${firstThread}..${lastThread}`
      } else if (primaryG.line === lines.initSLine) {
        cap = `L${primaryG.line} · 设初始配对跨度 s = 1`
      } else if (primaryG.line === lines.doubleSLine) {
        cap = `L${primaryG.line} · 跨度翻倍 s = ${prevStrideByWave[w] ?? '?'} × 2 → ${strideByWave[w] ?? '?'}`
      }

      squads.push({
        wave: w,
        firstThread,
        lastThread,
        threads,
        status: 'working',
        line: primaryG.line,
        activeCount: actLanes.length,
        lanes,
        caption: cap,
      })
    }

    // 汇总本 block 当前的主阶段、跨度 s、轮次与具体算式
    const currentLines = [...new Set(bNowGroups.map((g) => g.line))].sort((a, b) => a - b)
    const activeWaveIndices = Array.from({ length: wavesPerBlock }, (_, w) => w).filter((w) =>
      (waveGroupMap.get(`${block}:${w}`) ?? []).some((g) => groupHasMask(g, nowMask)),
    )
    const refWave = activeWaveIndices[0] ?? 0
    let stride = strideByWave[refWave] ?? strideByWave.find((v) => v !== null) ?? null
    const prevStride = prevStrideByWave[refWave] ?? null
    if (pairs.length > 0 && pairs[0].readIdx > pairs[0].writeIdx) {
      stride = pairs[0].readIdx - pairs[0].writeIdx
    }

    const realPairs = pairs.filter((p) => !p.preview)
    const previewPairs = pairs.filter((p) => p.preview)
    let round: number | null = null
    if (stride !== null && stride >= 1) {
      const r = Math.round(Math.log2(stride)) + 1
      if (r >= 1 && r <= Math.max(totalRounds, 6) && (realPairs.length > 0 || previewPairs.length > 0 || loopCheck?.passed || gate.state !== 'idle')) {
        round = r
      }
    }

    let phaseKind: StepPhaseKind = 'idle'
    let phaseLabel = '待命'
    if (mode === 'overview' || finished) {
      phaseKind = 'done'
      phaseLabel = '本组已跑完'
    } else if (!started) {
      phaseKind = 'idle'
      phaseLabel = '待调度'
    } else if (globalLoads.length > 0) {
      phaseKind = 'load-a'
      phaseLabel = '显存 a → 货架 box'
    } else if (realPairs.length > 0) {
      phaseKind = 'pair-add'
      phaseLabel = realPairs.some((p) => p.crossWave) ? `第 ${round ?? ''} 轮 · 跨小队合拢` : `第 ${round ?? ''} 轮 · 货架两两相加`
    } else if (outAction) {
      phaseKind = 'merge-out'
      phaseLabel = outAction.op === 'atomic' ? '原子加汇总 out[0]' : '写回显存 out[0]'
    } else if (gate.state === 'waiting' && bNowGroups.some((g) => hasOp(events, g, 'barrier'))) {
      phaseKind = 'barrier-wait'
      phaseLabel = `闸门拦截等待 (${gate.arrived}/${gate.total})`
    } else if (gate.state === 'released') {
      phaseKind = 'barrier-release'
      phaseLabel = `闸门到齐放行 (${gate.arrived}/${gate.total})`
    } else if (loopCheck) {
      phaseKind = 'loop-check'
      phaseLabel = loopCheck.passed ? 'while 成立 · 进本轮' : 'while 结束 · 出循环'
    } else if (ifFilter) {
      phaseKind = ifFilter.isMergeIf ? 'merge-if' : 'if-filter'
      phaseLabel = ifFilter.isMergeIf ? 'if 筛选写回线程' : `if 筛出 ${ifFilter.passed} 人`
    } else if (currentLines.includes(lines.doubleSLine)) {
      phaseKind = 'double-s'
      phaseLabel = `跨度翻倍 s=${prevStride ?? '?'}→${stride ?? '?'}`
    } else if (currentLines.includes(lines.initSLine)) {
      phaseKind = 'init-s'
      phaseLabel = '设初始跨度 s = 1'
    } else if (currentLines.includes(lines.initTLine)) {
      phaseKind = 'init-t'
      phaseLabel = '领线程号 t'
    }

    // 生成具体算式条（用真实数值展示发生了什么）
    const formulas: string[] = []
    if (globalLoads.length > 0 && exact) {
      const sorted = [...globalLoads].sort((a, b) => a.boxIdx - b.boxIdx)
      if (sorted.length <= 4) {
        for (const item of sorted) formulas.push(`t${item.thread}: a[${item.aIdx}](${item.aVal}) → box[${item.boxIdx}]`)
      } else {
        const first = sorted[0]
        const second = sorted[1]
        const mid = sorted.find((x) => x.wave === 1) ?? sorted[Math.floor(sorted.length / 2)]
        const last = sorted[sorted.length - 1]
        formulas.push(`t${first.thread}: a[${first.aIdx}](${first.aVal}) → box[${first.boxIdx}]`)
        formulas.push(`t${second.thread}: a[${second.aIdx}](${second.aVal}) → box[${second.boxIdx}]`)
        formulas.push(`… 共 ${sorted.length} 格齐搬 …`)
        if (mid && mid !== second && mid !== last) {
          formulas.push(`t${mid.thread}: a[${mid.aIdx}](${mid.aVal}) → box[${mid.boxIdx}]`)
        }
        formulas.push(`t${last.thread}: a[${last.aIdx}](${last.aVal}) → box[${last.boxIdx}]`)
      }
    } else if (realPairs.length > 0 && exact) {
      const sorted = [...realPairs].sort((a, b) => a.writeIdx - b.writeIdx)
      const fmtPair = (p: StepPairItem) => {
        const badTag = p.early ? '!旧值' : p.unput ? '?空' : p.oob ? '!越界' : ''
        return `t${p.thread}: box[${p.writeIdx}](${p.lhsBefore ?? '?'}) + box[${p.readIdx}](${p.rhsVal ?? 0}${badTag}) ⇒ ${p.sumAfter ?? '?'}`
      }
      if (sorted.length <= 4) {
        for (const p of sorted) formulas.push(fmtPair(p))
      } else {
        formulas.push(fmtPair(sorted[0]))
        formulas.push(fmtPair(sorted[1]))
        formulas.push(`… 共 ${sorted.length} 对同时算 …`)
        const w1First = sorted.find((p) => p.wave === 1)
        if (w1First) formulas.push(fmtPair(w1First))
        formulas.push(fmtPair(sorted[sorted.length - 1]))
      }
    } else if (previewPairs.length > 0 && exact) {
      const sorted = [...previewPairs].sort((a, b) => a.writeIdx - b.writeIdx)
      const p0 = sorted[0]
      const pLast = sorted[sorted.length - 1]
      formulas.push(`即将相加预告：t${p0.thread} 准备算 box[${p0.writeIdx}](${p0.lhsBefore ?? '?'}) + box[${p0.readIdx}](${p0.rhsVal ?? 0})`)
      if (sorted.length > 1) {
        formulas.push(`… 共 ${sorted.length} 对已锁定，点「下一拍」执行相加 …`)
        formulas.push(`t${pLast.thread} 准备算 box[${pLast.writeIdx}](${pLast.lhsBefore ?? '?'}) + box[${pLast.readIdx}](${pLast.rhsVal ?? 0})`)
      }
    } else if (outAction && exact) {
      if (outAction.op === 'atomic') {
        if (outAction.threads.length === 1) {
          const t = outAction.threads[0]
          const bIdx = outAction.boxIndices[0] ?? 0
          const val = bShelfAfter[bIdx] ?? 0
          formulas.push(`b${block}·t${t}: atomicAdd(out[0], box[${bIdx}]=${val}) ⇒ out[0] = ${outAction.after}`)
        } else {
          formulas.push(`b${block}: ${outAction.threads.length} 个线程排队向 out[0] 做原子加 ⇒ out[0] = ${outAction.after}`)
        }
      } else {
        formulas.push(
          outAction.race
            ? `! 数据竞争：${outAction.threads.length} 线程同读旧值 ${outAction.seen ?? outAction.before} 互相覆盖 ⇒ out[0] = ${outAction.after}`
            : `b${block}·t${outAction.threads[0] ?? 0}: out[0] 写入 ${outAction.after}`,
        )
      }
    }

    // 一句话显微镜解说
    let narration = ''
    if (phaseKind === 'init-t') {
      narration = `本组 ${launch.block} 个线程各自领下组内编号 \`t\` = 0..${launch.block - 1}（左半小队 0 领 0..31${wavesPerBlock > 1 ? '，右半小队 1 领 32..63' : ''}）。`
    } else if (phaseKind === 'load-a') {
      const base = block * launch.block
      narration = `整队从显存搬入车间货架：把 \`a[${base}..${base + globalLoads.length - 1}]\` 对号放进 \`box[0..${globalLoads.length - 1}]\`。`
    } else if (phaseKind === 'barrier-wait') {
      narration = gate.text
    } else if (phaseKind === 'barrier-release') {
      narration = gate.text
    } else if (phaseKind === 'init-s') {
      narration = '初始化配对跨度寄存器 `s = 1`：第 1 轮从相邻隔 1 格的两格开始配对相加。'
    } else if (phaseKind === 'loop-check' && loopCheck) {
      narration = loopCheck.passed
        ? `判断 \`while (${loopCheck.expr})\`：当前 \`s = ${loopCheck.sVal}\`，条件成立 ✓，进入 \`s = ${loopCheck.sVal}\` 这一轮！`
        : `判断 \`while (${loopCheck.expr})\`：当前 \`s = ${loopCheck.sVal}\`，条件不成立 ✗，跳过循环体，准备汇总写回 \`out[0]\`！`
    } else if (phaseKind === 'if-filter' && ifFilter) {
      narration = `按 \`${ifFilter.expr}\` 筛选干活线程：本拍共 ${ifFilter.passed}/${ifFilter.checked} 个线程满足条件（亮起），其余线程本轮空转休息；虚线弧预告下一拍即将配对的格子。`
    } else if (phaseKind === 'pair-add') {
      const badEarly = realPairs.find((p) => p.early)
      const badUnput = realPairs.find((p) => p.unput)
      const badOob = realPairs.find((p) => p.oob)
      if (badEarly) {
        narration = `! 取早了（先取后写）：小队 0 的 \`t = ${badEarly.thread}\` 跨过中线取 \`box[${badEarly.readIdx}] = ${badEarly.rhsVal}\`，可因为没加同步闸门，小队 1 还没算这一格！`
      } else if (badUnput) {
        narration = `? 空读：\`t = ${badUnput.thread}\` 去取右半区 \`box[${badUnput.readIdx}]\`，可本组只有 ${launch.block} 个线程，那一格从没人放过数！`
      } else if (badOob) {
        narration = `! 越界读：\`t = ${badOob.thread}\` 想取 \`box[${badOob.readIdx}]\`，超出了 64 格货架边界！`
      } else if (realPairs.some((p) => p.crossWave)) {
        const p = realPairs[0]
        narration = `跨小队合拢：仅小队 0 的 \`t = ${p.thread}\` 出手，跨过中线把小队 1 算好的子树和 \`box[${p.readIdx}]\`（${p.rhsVal}）加进 \`box[${p.writeIdx}]\`（${p.lhsBefore}），得到整组总和 ${p.sumAfter}！`
      } else {
        narration = `${realPairs.length} 个活跃线程同时从右边隔 ${stride} 格取数加到自己格子里，被取走的右格完成使命（变灰）。`
      }
    } else if (phaseKind === 'double-s') {
      narration = `本轮相加并同步完毕，配对跨度翻倍：\`s\` 从 ${prevStride ?? '?'} 乘 2 变成 ${stride ?? '?'}，回到 while 行检查还要不要搭下一轮。`
    } else if (phaseKind === 'merge-if' && ifFilter) {
      narration = `循环结束，检查写回条件 \`${ifFilter.expr}\`：只留下 ${ifFilter.passed} 个代表线程去把本组总和写进显存 \`out[0]\`。`
    } else if (phaseKind === 'merge-out' && outAction) {
      narration = outAction.op === 'atomic'
        ? `代表线程把货架结果通过硬件原子加（排队不丢数）合入显存 \`out[0]\`，\`out[0]\` 更新为 ${afterRep.out}。`
        : (outAction.race
            ? `! 普通写往同一个 \`out[0]\` 硬塞，发生数据竞争（互相覆盖丢数），\`out[0]\` 变成 ${afterRep.out}。`
            : `把本组总和 \`box[0]\` 写入显存 \`out[0] = ${afterRep.out}\`。`)
    } else if (phaseKind === 'idle') {
      narration = '当前在「逐小队」视角下尚未轮到本车间执行；切到「并行齐步」可看所有车间同拍推进。'
    } else {
      narration = `本组全部指令已执行完毕，货架第 0 格为 ${bShelfAfter[0] ?? '—'}。`
    }

    const baseA = block * launch.block
    const firstVals = Array.from({ length: Math.min(32, launch.block) }, (_, i) => aData[baseA + i] ?? 0)
    const secondVals = launch.block > 32
      ? Array.from({ length: Math.min(32, launch.block - 32) }, (_, i) => aData[baseA + 32 + i] ?? 0)
      : []

    return {
      block,
      started,
      finished,
      activeNow,
      currentLines,
      phaseKind,
      phaseLabel,
      stride,
      prevStride,
      round,
      totalRounds,
      loopCheck,
      ifFilter,
      squads,
      gate,
      aSlice: { start: baseA, end: baseA + launch.block - 1, firstVals, secondVals },
      globalLoads,
      pairs,
      slotDeltas,
      outAction,
      formulas,
      narration,
    }
  })

  return {
    mode,
    isParallelStep,
    exact,
    blocks,
    outBefore: beforeRep.out,
    outAfter: afterRep.out,
    outQueue: afterRep.queue,
    outTicks: exact ? afterRep.nowOutTicks : [],
  }
}

/**
 * 为单步拍序列生成「一键跳到某阶段」锚点（[放货架] -> [s=1] -> [s=2] ... -> [汇总 out]），
 * 让读者在 28 拍单步中既能逐拍细看，也能一键空降到关心的那一轮（如 s=32 跨区合拢或抢跑现场）。
 */
export function buildStepJumpAnchors(
  result: RunResult | null,
  source: string,
  steps: readonly { groups?: readonly StepGroup[]; group: StepGroup }[],
): StepJumpAnchor[] {
  if (!result || !result.ok || !steps.length) return []
  const { events } = result
  const lines = parseReductionLines(source)
  const raceSteps = new Set<number>()
  for (const d of result.diagnostics) {
    if (d.kind === 'race') {
      raceSteps.add(d.first.step)
      raceSteps.add(d.second.step)
    } else {
      raceSteps.add((d as OobRead).step)
    }
  }

  interface RawBucket {
    key: string
    label: string
    beatIndex: number
    endBeatIndex: number
    hasRace: boolean
  }
  const allGroups = stepGroups(events)
  const waveGroupMap = new Map<string, StepGroup[]>()
  for (const g of allGroups) {
    const k = `${g.block}:${g.wave}`
    let arr = waveGroupMap.get(k)
    if (!arr) waveGroupMap.set(k, (arr = []))
    arr.push(g)
  }

  const buckets: RawBucket[] = []
  const roundByBW = new Map<string, number>()
  const exitedBW = new Set<string>()
  const seenLoadByBlock = new Set<number>()
  const hasLdsRace = result.diagnostics.some((d) => d.kind === 'race' && d.space === 'lds')
  const isSerialList = steps.every((s) => !s.groups)

  steps.forEach((st, beatIdx) => {
    const gs = st.groups ?? [st.group]
    const b0Groups = gs.filter((g) => g.block === 0)
    const sample = b0Groups.length ? b0Groups : gs
    const lead = sample[0]
    const bwKey = `${lead.block}:${lead.wave}`
    const soloWave = hasLdsRace && !isSerialList && sample.length === 1 ? lead.wave : null
    const beatHasRace = gs.some((g) => raceSteps.has(g.step))

    // 在逐小队串行模式下，block >= 1 的步骤归成独立的「block b」锚点，避免与 block 0 混在一起产生重复轮次
    if (isSerialList && lead.block > 0) {
      const bKey = `blk-${lead.block}`
      const last = buckets[buckets.length - 1]
      if (last && last.key === bKey) {
        last.endBeatIndex = beatIdx
        if (beatHasRace) last.hasRace = true
      } else {
        buckets.push({ key: bKey, label: `block ${lead.block}`, beatIndex: beatIdx, endBeatIndex: beatIdx, hasRace: beatHasRace })
      }
      return
    }

    const isInitS = lines.initSLine > 0 && sample.some((g) => g.line === lines.initSLine)
    const isDoubleS = lines.doubleSLine > 0 && sample.some((g) => g.line === lines.doubleSLine)
    const isLoadA = sample.some((g) => hasOp(events, g, 'load', 'global', 'a') && hasOp(events, g, 'store', 'lds', 'box'))
    const isWhile = lines.whileLine > 0 && sample.some((g) => g.line === lines.whileLine)
    const isPairAdd = sample.some((g) => hasOp(events, g, 'load', 'lds', 'box') && hasOp(events, g, 'store', 'lds', 'box'))
    const isOut = sample.some((g) => hasOp(events, g, 'store', 'global', 'out') || hasOp(events, g, 'atomic', 'global', 'out'))

    const checkWhileEnters = (whileGroup: StepGroup): boolean => {
      const wSeq = waveGroupMap.get(`${whileGroup.block}:${whileGroup.wave}`) ?? []
      const idxInWave = wSeq.findIndex((g) => g.step === whileGroup.step)
      const nextWaveG = idxInWave >= 0 ? wSeq[idxInWave + 1] : undefined
      return Boolean(
        nextWaveG
        && nextWaveG.line > lines.whileLine
        && (lines.doubleSLine < 0 || nextWaveG.line <= lines.doubleSLine),
      )
    }

    // 在 initS（int s = 1）或 doubleS（s = s * 2）处向前看紧邻的 while，使它与同一同步段内的本轮归在一起
    const lookaheadWhileFrom = (curGroup: StepGroup): StepGroup | null => {
      if (lines.whileLine <= 0) return null
      const wSeq = waveGroupMap.get(`${curGroup.block}:${curGroup.wave}`) ?? []
      const idxInWave = wSeq.findIndex((g) => g.step === curGroup.step)
      const nextWaveG = idxInWave >= 0 ? wSeq[idxInWave + 1] : undefined
      return nextWaveG && nextWaveG.line === lines.whileLine ? nextWaveG : null
    }

    let key = ''
    let label = ''

    if (soloWave !== null && soloWave > 0 && seenLoadByBlock.has(lead.block)) {
      key = `lag-w${soloWave}`
      label = `小队${soloWave}补跑`
    } else if (exitedBW.has(bwKey) || isOut) {
      exitedBW.add(bwKey)
      key = soloWave !== null ? `w${soloWave}-out` : 'out'
      label = '汇总 out'
    } else if (isInitS || isDoubleS) {
      const nextWh = lookaheadWhileFrom(lead)
      if (nextWh && checkWhileEnters(nextWh)) {
        const nextRound = (roundByBW.get(bwKey) ?? 0) + 1
        const stride = 2 ** (nextRound - 1)
        key = soloWave !== null ? `w${soloWave}-r-${nextRound}` : `r-${nextRound}`
        label = soloWave !== null ? `W${soloWave}:s=${stride}` : `s=${stride}`
      } else if (nextWh) {
        exitedBW.add(bwKey)
        key = soloWave !== null ? `w${soloWave}-out` : 'out'
        label = '汇总 out'
      } else {
        key = 'prep'
        label = '放货架'
      }
    } else if (!seenLoadByBlock.has(lead.block) && !isWhile && (roundByBW.get(bwKey) ?? 0) === 0) {
      key = 'prep'
      label = '放货架'
      if (isLoadA) seenLoadByBlock.add(lead.block)
    } else if (seenLoadByBlock.has(lead.block) && !isWhile && !isPairAdd && (roundByBW.get(bwKey) ?? 0) === 0) {
      key = 'prep'
      label = '放货架'
    } else {
      let rSeq = roundByBW.get(bwKey) ?? 0
      if (isWhile) {
        if (checkWhileEnters(lead)) {
          rSeq++
          roundByBW.set(bwKey, rSeq)
        } else {
          exitedBW.add(bwKey)
          key = soloWave !== null ? `w${soloWave}-out` : 'out'
          label = '汇总 out'
        }
      }
      if (!key) {
        if (rSeq === 0 && isPairAdd) {
          rSeq = 1
          roundByBW.set(bwKey, 1)
        }
        if (rSeq > 0) {
          const stride = 2 ** (rSeq - 1)
          key = soloWave !== null ? `w${soloWave}-r-${rSeq}` : `r-${rSeq}`
          label = soloWave !== null ? `W${soloWave}:s=${stride}` : `s=${stride}`
        } else {
          key = 'out'
          label = '汇总 out'
        }
      }
    }

    const last = buckets[buckets.length - 1]
    if (last && last.key === key) {
      last.endBeatIndex = beatIdx
      if (beatHasRace) last.hasRace = true
    } else {
      buckets.push({ key, label, beatIndex: beatIdx, endBeatIndex: beatIdx, hasRace: beatHasRace })
    }
  })

  return buckets
}

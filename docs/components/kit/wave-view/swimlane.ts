/**
 * 并排小队泳道与同步闸门模型：把一个 block 里的事件流按 __syncthreads() 切成「同步段（TimelineEpoch）」。
 *
 * - 同一同步段内，本组所有小队（wave）左右并排同时呈现，破除「轮流干活」的错觉；
 * - 遇到 __syncthreads() 画成横跨整组的同步闸门（M/M 小队到齐才放行），消除「跳过同步直接走到 s *= 2」的误解；
 * - 删掉同步导致组内数据竞争时，自动切换为「缺失同步闸门 + 小队 0 抢跑脱节」视图，并精确定位「先取后写」的格子与配对连线。
 *
 * 纯 TypeScript，不依赖具体关卡，只用可擦除语法，单测可直接导入。
 */
import type { RunResult, SimEvent } from '../../../sim/lockstep.ts'
import { stepGroups, type Launch } from '../sandbox/run.ts'
import { prepareWave, waveThreads, type WaveStep } from './model.ts'

export interface PairHop {
  readIdx: number
  writeIdx: number
  thread: number
  wave: number
  crossWave: boolean
  early: boolean
  unput: boolean
}

export interface SubStepInfo {
  step: number
  line: number
  kind: WaveStep['kind']
  active: number
  mask: string
  summary: string
}

export interface WaveEpochCell {
  wave: number
  firstThread: number
  lastThread: number
  threads: number
  present: boolean
  ghostNote?: string
  workMask: string
  workActive: number
  headline: string
  detail: string
  readsLds: number[]
  writesLds: number[]
  writesGlobal: number[]
  atomicGlobal: number
  pairs: PairHop[]
  subSteps: SubStepInfo[]
  from: number
  to: number
}

export interface TimelineEpoch {
  index: number
  block: number
  kind: 'parallel' | 'unsynced'
  shortLabel: string
  title: string
  round: number | null
  stride: number | null
  from: number
  to: number
  cells: WaveEpochCell[]
  barrier: { line: number; total: number } | null
  missingSyncBefore: boolean
  raceNote: string | null
  narration: string
}

function activeLanesOf(mask: string): number[] {
  const out: number[] = []
  for (let i = 0; i < mask.length; i++) if (mask.charCodeAt(i) === 49) out.push(i)
  return out
}

/** 把有序整数列表格式化成紧凑范围，例如「0～31」「0、2、4……30」。 */
export function compactSpan(list: readonly number[]): string {
  if (!list.length) return ''
  if (list.length === 1) return String(list[0])
  if (list.length === 2) return `${list[0]}、${list[1]}`
  const gap = list[1] - list[0]
  let arithmetic = gap !== 0
  for (let i = 2; i < list.length; i++) {
    if (list[i] - list[i - 1] !== gap) {
      arithmetic = false
      break
    }
  }
  if (arithmetic) {
    if (gap === 1) return `${list[0]}～${list[list.length - 1]}`
    if (list.length === 3) return `${list[0]}、${list[1]}、${list[2]}`
    return `${list[0]}、${list[1]}、${list[2]}……${list[list.length - 1]}`
  }
  if (list.length <= 4) return list.join('、')
  return `${list[0]}、${list[1]}……${list[list.length - 1]}`
}

export function findLoopLine(source: string): number {
  if (!source) return -1
  const idx = source.split('\n').findIndex((row) => {
    const t = row.trimStart()
    return t.startsWith('while ') || t.startsWith('while(') || t.startsWith('for ') || t.startsWith('for(')
  })
  return idx >= 0 ? idx + 1 : -1
}

function summarizeSubStep(st: WaveStep, nextSt: WaveStep | undefined, events: readonly SimEvent[], loopLine: number): string {
  const own = events.slice(st.from, st.to)
  if (st.kind === 'barrier') return `走到同步闸门（${st.active} 人到齐）`
  if (st.kind === 'branch') {
    if (st.line === loopLine) {
      const enters = Boolean(nextSt && nextSt.line > loopLine)
      return enters ? '判断循环条件（成立，进入本轮）' : '判断循环条件（不成立，退出循环）'
    }
    const passed = nextSt && nextSt.kind === 'stmt' && nextSt.line >= st.line && nextSt.line <= st.line + 1 ? nextSt.active : 0
    return `判断 if 条件（${passed}/${st.active} 人满足）`
  }
  const ldsLoad = own.some((e) => e.op === 'load' && e.space === 'lds')
  const ldsStore = own.some((e) => e.op === 'store' && e.space === 'lds')
  const gLoad = own.some((e) => e.op === 'load' && e.space === 'global')
  const gStore = own.some((e) => e.op === 'store' && e.space === 'global')
  const gAtomic = own.some((e) => e.op === 'atomic' && e.space === 'global')
  if (ldsLoad && ldsStore) return `${st.active} 人读货架并加回货架`
  if (gLoad && ldsStore) return `${st.active} 人从显存放上货架`
  if (ldsLoad && gStore) return `${st.active} 人从货架取数写回显存`
  if (gAtomic) return `${st.active} 人做原子加汇总`
  if (gStore) return `${st.active} 人写回显存`
  return '计算 / 更新变量（如 t、s）'
}

function buildWaveCell(
  result: RunResult,
  waveSize: number,
  blockDim: number,
  block: number,
  wave: number,
  steps: WaveStep[],
  loopLine: number,
  shelfSize: number,
  earlySet: Set<string>,
  unputSet: Set<string>,
): WaveEpochCell {
  const threads = waveThreads(waveSize, blockDim, wave)
  const firstThread = wave * waveSize
  const lastThread = firstThread + Math.max(0, threads - 1)
  const nonBarrier = steps.filter((s) => s.kind !== 'barrier')
  const from = steps.length ? steps[0].from : 0
  const to = steps.length ? steps[steps.length - 1].to : 0

  const readsLds: number[] = []
  const writesLds: number[] = []
  const writesGlobal: number[] = []
  let atomicGlobal = 0
  const pairs: PairHop[] = []

  let primary: WaveStep | null = null
  for (const st of nonBarrier) {
    const own = result.events.slice(st.from, st.to)
    if (own.some((e) => e.op === 'store' || e.op === 'atomic' || (e.op === 'load' && e.space === 'lds'))) {
      primary = st
    }
  }
  const hasLoopCheck = loopLine > 0 && nonBarrier.some((s) => s.line === loopLine && s.kind === 'branch')
  const skippedStep = nonBarrier[nonBarrier.length - 1] ?? steps[0] ?? null

  for (const st of nonBarrier) {
    const own = result.events.slice(st.from, st.to)
    const ldsLoads = own.filter((e) => e.op === 'load' && e.space === 'lds')
    const ldsStores = own.filter((e) => (e.op === 'store' || e.op === 'atomic') && e.space === 'lds')
    const gStores = own.filter((e) => (e.op === 'store' || e.op === 'atomic') && e.space === 'global')

    for (const e of ldsLoads) for (const idx of e.addrs ?? []) readsLds.push(idx)
    for (const e of ldsStores) for (const idx of e.addrs ?? []) writesLds.push(idx)
    for (const e of gStores) {
      for (const idx of e.addrs ?? []) writesGlobal.push(idx)
      if (e.op === 'atomic') atomicGlobal += e.addrs?.length ?? 0
    }

    if (ldsStores.length === 1 && ldsLoads.length >= 1) {
      const storeEv = ldsStores[0]
      const storeLanes = activeLanesOf(storeEv.mask)
      const storeAddrs = storeEv.addrs ?? []
      const partnerEv = ldsLoads.find((le) => {
        const a = le.addrs ?? []
        return a.some((v, idx) => v !== storeAddrs[idx])
      })
      if (partnerEv) {
        const pAddrs = partnerEv.addrs ?? []
        for (let k = 0; k < storeAddrs.length; k++) {
          const readIdx = pAddrs[k]
          const writeIdx = storeAddrs[k]
          if (readIdx === undefined || writeIdx === undefined) continue
          const th = firstThread + storeLanes[k]
          const srcWave = Math.floor(readIdx / waveSize)
          pairs.push({
            readIdx,
            writeIdx,
            thread: th,
            wave,
            crossWave: srcWave !== wave && readIdx >= 0 && readIdx < shelfSize,
            early: earlySet.has(`${block}:${readIdx}`),
            unput: unputSet.has(`${block}:${readIdx}`),
          })
        }
      }
    } else if (ldsLoads.length === 1 && gStores.length === 1 && ldsStores.length === 0) {
      const loadEv = ldsLoads[0]
      const lanes = activeLanesOf(loadEv.mask)
      const lAddrs = loadEv.addrs ?? []
      if (lAddrs.length > 1) {
        for (let k = 0; k < lAddrs.length; k++) {
          const readIdx = lAddrs[k]
          const th = firstThread + lanes[k]
          const srcWave = Math.floor(readIdx / waveSize)
          pairs.push({
            readIdx,
            writeIdx: th,
            thread: th,
            wave,
            crossWave: srcWave !== wave && readIdx >= 0 && readIdx < shelfSize,
            early: earlySet.has(`${block}:${readIdx}`),
            unput: unputSet.has(`${block}:${readIdx}`),
          })
        }
      }
    }
  }

  let workMask = '0'.repeat(waveSize)
  let workActive = 0
  let headline = '待命'
  let detail = ''

  const uniq = (arr: number[]) => [...new Set(arr)].sort((a, b) => a - b)
  const rUniq = uniq(readsLds)
  const wUniq = uniq(writesLds)
  const hasLoopBodyBranch = loopLine > 0 && nonBarrier.some((s) => s.line > loopLine && s.kind === 'branch')
  // 是否在同一段里分两步「先放进 LDS，又立刻从 LDS 取出去写显存」（典型如 1-9 删掉同步）
  const putThenReadOut = wUniq.length > 0 && writesGlobal.length > 0 && rUniq.length > 1 && !pairs.some((p) => wUniq.includes(p.writeIdx) && !writesGlobal.length)

  if (putThenReadOut && !hasLoopCheck) {
    workMask = primary!.mask
    workActive = primary!.active
    headline = `${workActive} 个线程放完立刻取对面`
    detail = `放第 ${compactSpan(wUniq)} 格 → 不等同步立刻取第 ${compactSpan(rUniq)} 格写 out`
  } else if (wUniq.length && rUniq.length) {
    workMask = primary!.mask
    workActive = primary!.active
    const stride = pairs[0] ? pairs[0].readIdx - pairs[0].writeIdx : 0
    headline = `${workActive} 个线程相加写货架`
    detail = stride > 0
      ? `写第 ${compactSpan(wUniq)} 格 ← 加右边隔 ${stride} 格（第 ${compactSpan(rUniq)} 格）`
      : `读写货架第 ${compactSpan(wUniq)} 格`
  } else if (wUniq.length && !rUniq.length) {
    workMask = primary!.mask
    workActive = primary!.active
    headline = `${workActive} 个线程把数放上货架`
    detail = `把显存数据放进货架第 ${compactSpan(wUniq)} 格`
  } else if (writesGlobal.length) {
    workMask = primary!.mask
    workActive = primary!.active
    if (atomicGlobal > 0) {
      headline = `${workActive} 个线程原子加汇总`
      detail = workActive === 1
        ? `线程 ${firstThread + activeLanesOf(workMask)[0]} 把本组的总和原子加到 out[0]`
        : `${workActive} 个线程排队向 out[0] 做原子加`
    } else if (rUniq.length > 1) {
      headline = `${workActive} 个线程取货架写 out`
      detail = `取货架第 ${compactSpan(rUniq)} 格 → 写回显存 out`
    } else {
      headline = `${workActive} 个线程写显存 out`
      detail = `把结果写进显存 out[${uniq(writesGlobal).join(', ')}]`
    }
  } else if (hasLoopCheck) {
    const hasBarrierEnd = steps.some((s) => s.kind === 'barrier')
    workMask = '0'.repeat(waveSize)
    workActive = 0
    if (hasBarrierEnd || hasLoopBodyBranch) {
      headline = '0 个线程做加法（if 跳过）'
      detail = hasBarrierEnd
        ? '本队没有满足条件的 t，全员空转跳过 if，但仍锁步走到同步闸门！'
        : '本队没有满足条件的 t，全员空转跳过 if，更新 s 进入下一轮'
    } else {
      headline = '退出循环，无写回任务'
      detail = '循环结束，本队没有负责写回 out 的线程，直接收工'
    }
  } else if (steps.length === 1 && steps[0].kind === 'barrier') {
    workMask = steps[0].mask
    workActive = steps[0].active
    headline = '直接走到同步点'
    detail = '放数之前没有任何操作，白等一次'
  } else {
    const ref = primary ?? skippedStep
    workMask = ref ? ref.mask : '0'.repeat(waveSize)
    workActive = ref ? ref.active : 0
    headline = workActive ? `${workActive} 个线程执行` : '空转跳过'
    detail = nonBarrier.length ? `执行第 ${uniq(nonBarrier.map((s) => s.line)).join('、')} 行` : '等待'
  }

  const subSteps: SubStepInfo[] = steps.map((st, idx) => ({
    step: st.index,
    line: st.line,
    kind: st.kind,
    active: st.active,
    mask: st.mask,
    summary: summarizeSubStep(st, steps[idx + 1], result.events, loopLine),
  }))

  return {
    wave,
    firstThread,
    lastThread,
    threads,
    present: true,
    workMask,
    workActive,
    headline,
    detail,
    readsLds: rUniq,
    writesLds: wUniq,
    writesGlobal: uniq(writesGlobal),
    atomicGlobal,
    pairs,
    subSteps,
    from,
    to,
  }
}

export interface SwimlaneOptions {
  source?: string
  shelfSize?: number
  mode?: 'reduction' | 'flip' | 'auto'
}

export function buildBlockTimeline(
  result: RunResult,
  launch: Launch,
  block: number,
  options: SwimlaneOptions = {},
): TimelineEpoch[] {
  if (!result.ok) return []
  const src = prepareWave(result, launch)
  const W = src.waves
  const source = options.source ?? ''
  const shelfSize = options.shelfSize ?? 64
  const loopLine = findLoopLine(source)
  const isFlip = options.mode === 'flip' || (options.mode !== 'reduction' && loopLine < 0)

  const earlyAll = new Set<string>()
  for (const d of result.diagnostics) {
    if (d.kind === 'race' && d.space === 'lds' && d.first.op === 'read' && d.first.block === block) {
      earlyAll.add(`${block}:${d.index}`)
    }
  }
  const writtenSoFar = new Set<number>()
  const unputAll = new Set<string>()
  for (const e of result.events) {
    if (e.block !== block || e.space !== 'lds') continue
    if (e.op === 'load') {
      for (const idx of e.addrs ?? []) if (idx >= 0 && idx < shelfSize && !writtenSoFar.has(idx)) unputAll.add(`${block}:${idx}`)
    } else {
      for (const idx of e.addrs ?? []) writtenSoFar.add(idx)
    }
  }

  interface RawChunk {
    steps: WaveStep[]
    barrier: WaveStep | null
  }
  const byWaveChunks: RawChunk[][] = []
  for (let w = 0; w < W; w++) {
    const indices = src.byWave[block * W + w] ?? []
    const steps = indices.map((i) => src.steps[i])
    const chunks: RawChunk[] = []
    let cur: WaveStep[] = []
    for (const st of steps) {
      cur.push(st)
      if (st.kind === 'barrier') {
        chunks.push({ steps: cur, barrier: st })
        cur = []
      }
    }
    if (cur.length) chunks.push({ steps: cur, barrier: null })
    byWaveChunks.push(chunks)
  }

  const maxChunks = Math.max(0, ...byWaveChunks.map((c) => c.length))
  const epochs: TimelineEpoch[] = []
  let roundCounter = 0
  const groups = stepGroups(result.events)

  for (let c = 0; c < maxChunks; c++) {
    const slice = byWaveChunks.map((cw) => cw[c] ?? null)
    const activeSlice = slice.filter((x): x is RawChunk => x !== null)
    if (!activeSlice.length) continue

    const allHaveBarrier = slice.length === W && slice.every((x) => x?.barrier != null)
    const chunkFrom = Math.min(...activeSlice.map((x) => x.steps[0].from))
    const chunkTo = Math.max(...activeSlice.map((x) => x.steps[x.steps.length - 1].to))

    const maxLoopChecks = loopLine > 0
      ? Math.max(0, ...activeSlice.map((x) => x.steps.filter((s) => s.line === loopLine && s.kind === 'branch').length))
      : 0

    const stepInChunk = (stepNo: number) => {
      const g = groups.find((gr) => gr.step === stepNo)
      return g ? g.from >= chunkFrom && g.to <= chunkTo : false
    }
    const ldsRacesHere = result.diagnostics.filter(
      (d) => d.kind === 'race' && d.space === 'lds' && d.first.block === block && (stepInChunk(d.first.step) || stepInChunk(d.second.step)),
    )

    const isParallel = allHaveBarrier || (W === 1 && maxLoopChecks <= 1) || (!ldsRacesHere.length && maxLoopChecks <= 1)

    if (isParallel && maxLoopChecks <= 1) {
      const cells = Array.from({ length: W }, (_, w) => {
        const raw = slice[w]
        if (!raw) {
          return {
            wave: w,
            firstThread: w * src.size,
            lastThread: w * src.size + waveThreads(src.size, launch.block, w) - 1,
            threads: waveThreads(src.size, launch.block, w),
            present: false,
            ghostNote: '已结束',
            workMask: '0'.repeat(src.size),
            workActive: 0,
            headline: '已结束',
            detail: '',
            readsLds: [],
            writesLds: [],
            writesGlobal: [],
            atomicGlobal: 0,
            pairs: [],
            subSteps: [],
            from: chunkFrom,
            to: chunkFrom,
          }
        }
        return buildWaveCell(result, src.size, launch.block, block, w, raw.steps, loopLine, shelfSize, earlyAll, unputAll)
      })

      const anyPairs = cells.flatMap((ce) => ce.pairs)
      const anyLdsWrite = cells.some((ce) => ce.writesLds.length > 0)
      const anyLdsRead = cells.some((ce) => ce.readsLds.length > 0)
      const anyGlobalWrite = cells.some((ce) => ce.writesGlobal.length > 0)
      const barrierInfo = allHaveBarrier ? { line: slice[0]!.barrier!.line, total: W } : null

      let shortLabel = `段 ${epochs.length + 1}`
      let title = `第 ${epochs.length + 1} 段`
      let round: number | null = null
      let stride: number | null = null

      if (isFlip) {
        if (!anyLdsWrite && !anyGlobalWrite && barrierInfo) {
          shortLabel = '放前同步'
          title = '放数前同步：货架还是空的，白等一次'
        } else if (anyLdsWrite && !anyGlobalWrite) {
          shortLabel = '放货架'
          title = `并排第 1 段：${W > 1 ? `${W} 支小队同时` : '整队'}把数据放上货架`
        } else {
          shortLabel = '取对面'
          title = `并排第 2 段：过闸门后，${W > 1 ? `${W} 支小队同时` : '整队'}取对面格子写回 out`
        }
      } else {
        if (anyLdsWrite && !anyLdsRead) {
          shortLabel = '放货架'
          title = `初始段：${W > 1 ? `${W} 支小队同时` : '整队'}把数放上货架`
        } else if (anyLdsWrite && anyLdsRead) {
          roundCounter++
          round = roundCounter
          stride = anyPairs[0] ? anyPairs[0].readIdx - anyPairs[0].writeIdx : 2 ** (round - 1)
          shortLabel = `s=${stride}`
          title = `第 ${round} 轮（s = ${stride}，隔 ${stride} 格配对相加）`
        } else {
          shortLabel = '汇总 out'
          title = '收尾段：退出循环，汇总写回显存 out'
        }
      }

      const activeTotal = cells.reduce((n, ce) => n + ce.workActive, 0)
      let narration = ''
      if (round !== null && stride !== null) {
        const cross = anyPairs.some((p) => p.crossWave)
        const idleWaves = cells.filter((ce) => ce.workActive === 0)
        narration = cross
          ? `第 ${round} 轮（s = ${stride}）：小队 0 跨过中线取走右半区第 ${anyPairs[0].readIdx} 格（小队 1 在上一道同步闸门前已经算好！）；`
            + (idleWaves.length ? `小队 ${idleWaves.map((x) => x.wave).join('、')} 没有满足 if 的线程，全员空转跳过，但照样一起走到第 ${barrierInfo?.line} 行同步闸门。` : '')
          : `第 ${round} 轮（s = ${stride}）：${W > 1 ? `${W} 支小队并排同时做，` : ''}共 ${activeTotal} 个线程各把右边隔 ${stride} 格的数加到自己格子里`
            + (barrierInfo ? `，随后在第 ${barrierInfo.line} 行同步闸门等齐（${W}/${W}）才放行下一轮。` : '。')
      } else if (shortLabel === '放货架') {
        narration = `${W > 1 ? `${W} 支小队同时开工：` : ''}${cells.map((ce) => `小队 ${ce.wave} 放第 ${compactSpan(ce.writesLds)} 格`).join('，')}`
          + (barrierInfo ? `；在第 ${barrierInfo.line} 行同步闸门撞线到齐（${W}/${W}），保证全部放好再往下走。` : '。')
      } else if (isFlip && shortLabel === '取对面') {
        narration = '上一道同步闸门已让整组等齐，此时两支小队交叉去取对面半区时，每一格都已放好，零数据竞争！'
      } else {
        narration = `上一道同步闸门放行后，${W > 1 ? '各支小队一起' : '整队'}更新 s 并退出循环；${anyGlobalWrite ? '把本组结果汇总写回显存 out。' : '没有线程写显存。'}`
      }

      epochs.push({
        index: epochs.length,
        block,
        kind: 'parallel',
        shortLabel,
        title,
        round,
        stride,
        from: chunkFrom,
        to: chunkTo,
        cells,
        barrier: barrierInfo,
        missingSyncBefore: false,
        raceNote: null,
        narration,
      })
    } else {
      interface SubMove {
        wave: number
        steps: WaveStep[]
        from: number
        to: number
        subRound: number | null
      }
      const subMoves: SubMove[] = []
      for (let w = 0; w < W; w++) {
        const raw = slice[w]
        if (!raw) continue
        if (loopLine > 0) {
          let cur: WaveStep[] = []
          let checkCount = 0
          const totalChecks = raw.steps.filter((s) => s.line === loopLine && s.kind === 'branch').length
          for (const st of raw.steps) {
            if (st.line === loopLine && st.kind === 'branch' && cur.some((x) => x.line === loopLine && x.kind === 'branch')) {
              subMoves.push({
                wave: w,
                steps: cur,
                from: cur[0].from,
                to: cur[cur.length - 1].to,
                subRound: checkCount < totalChecks ? checkCount : null,
              })
              cur = []
            }
            if (st.line === loopLine && st.kind === 'branch') checkCount++
            cur.push(st)
          }
          if (cur.length) {
            subMoves.push({
              wave: w,
              steps: cur,
              from: cur[0].from,
              to: cur[cur.length - 1].to,
              subRound: checkCount < totalChecks ? checkCount : null,
            })
          }
        } else {
          subMoves.push({
            wave: w,
            steps: raw.steps,
            from: raw.steps[0].from,
            to: raw.steps[raw.steps.length - 1].to,
            subRound: null,
          })
        }
      }
      subMoves.sort((a, b) => a.from - b.from)

      subMoves.forEach((mv, idx) => {
        const activeCell = buildWaveCell(result, src.size, launch.block, block, mv.wave, mv.steps, loopLine, shelfSize, earlyAll, unputAll)
        const cells: WaveEpochCell[] = Array.from({ length: W }, (_, w) => {
          if (w === mv.wave) return activeCell
          const otherHasRun = subMoves.some((other, oIdx) => oIdx < idx && other.wave === w)
          return {
            wave: w,
            firstThread: w * src.size,
            lastThread: w * src.size + waveThreads(src.size, launch.block, w) - 1,
            threads: waveThreads(src.size, launch.block, w),
            present: false,
            ghostNote: otherHasRun
              ? `小队 ${w} 早已跑完收工（无同步闸门对齐）`
              : `小队 ${w} 滞后未跟上（还没跑到这里！）`,
            workMask: '0'.repeat(src.size),
            workActive: 0,
            headline: otherHasRun ? '早已跑完' : '滞后未执行',
            detail: otherHasRun ? '缺少同步，两队脱节' : '缺少同步闸门，小队 0 没等它就冲下去了',
            readsLds: [],
            writesLds: [],
            writesGlobal: [],
            atomicGlobal: 0,
            pairs: [],
            subSteps: [],
            from: mv.from,
            to: mv.from,
          }
        })

        const earlyHop = activeCell.pairs.find((p) => p.crossWave && p.early)
        let raceNote: string | null = null
        if (isFlip && mv.wave === 0 && ldsRacesHere.length > 0) {
          raceNote = '数据竞争（先取后写）：小队 0 放完左半区立刻去取右半区第 32～63 格，可小队 1 还没开始放数，取出一串空的 0！'
        } else if (earlyHop) {
          raceNote = `数据竞争（先取后写）：小队 ${mv.wave} 的线程 ${earlyHop.thread} 去取右半区第 ${earlyHop.readIdx} 格时，小队 ${Math.floor(earlyHop.readIdx / src.size)} 一轮都还没加（仍是旧值）！`
        }

        const stride = activeCell.pairs[0] && mv.subRound ? activeCell.pairs[0].readIdx - activeCell.pairs[0].writeIdx : mv.subRound ? 2 ** (mv.subRound - 1) : null
        const shortLabel = mv.subRound
          ? `W${mv.wave}:s=${stride}`
          : isFlip
            ? `W${mv.wave}抢跑`
            : `W${mv.wave}:收尾`
        const title = mv.subRound
          ? `未同步抢跑 · 小队 ${mv.wave} 独自走第 ${mv.subRound} 轮（s = ${stride}）`
          : isFlip
            ? `未同步 · 小队 ${mv.wave} 独自放货架并立刻取对面`
            : `未同步 · 小队 ${mv.wave} 退出循环`

        const narration = raceNote
          ?? (mv.wave === 0
            ? `因为没有 __syncthreads() 闸门拦住，小队 0 不等小队 1，独自往下冲（${activeCell.headline}）。`
            : `小队 0 早就跑完把错误结果写进 out 了，小队 ${mv.wave} 这时才姗姗来迟补做自己的轮次，已经晚了！`)

        epochs.push({
          index: epochs.length,
          block,
          kind: 'unsynced',
          shortLabel,
          title,
          round: mv.subRound,
          stride,
          from: mv.from,
          to: mv.to,
          cells,
          barrier: null,
          missingSyncBefore: idx === 0,
          raceNote,
          narration,
        })
      })
    }
  }

  return epochs
}

/**
 * 把一个事件流按「已执行的事件掩码」过滤成子 RunResult，供货架板在跨 block 并行拍下精确重放。
 */
export function filterRunByMask(result: RunResult, doneEvents: Uint8Array): RunResult {
  const events = result.events.filter((_, i) => doneEvents[i] === 1)
  return { ...result, events }
}

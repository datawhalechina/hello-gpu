/**
 * 并行步进模型：把模拟器确定性的「逐 block、逐 wave」事件流重组成真正体现 GPU 并行性的「并行拍（ParallelStep）」。
 *
 * - 底层 lockstep.ts 的事件顺序保持不变（保证数据竞争稳定复现、判星与单测不改）；
 * - 没有数据竞争时，所有 block、同一个同步段内的所有 wave 在同一拍同时推进；
 * - 遇到 __syncthreads() 时，同一同步段的最后一步对齐在同步闸门上，整组一起撞线放行；
 * - 缺少同步引发 LDS 数据竞争时，保留同一 block 内小队 0 抢跑、小队 1 滞后的错位拍，让「取早了」依然一眼可见。
 *
 * 纯 TypeScript，只用可擦除语法，带 .ts 后缀，node --test 可直接导入。
 */
import type { RunResult, SimEvent } from '../../../sim/lockstep.ts'
import { stepGroups, stepMask, type Launch, type StepGroup } from './run.ts'

export interface ParallelStep {
  /** 第几拍（0 起） */
  index: number
  /** 一共几拍 */
  count: number
  /** 这一拍同时执行的全部 StepGroup（跨 block / 跨 wave） */
  groups: StepGroup[]
  /** 兼容旧单步接口的代表 StepGroup（取 groups[0]） */
  primary: StepGroup
  /** 这一拍涉及的代码行（升序去重） */
  lines: number[]
  /** 这一拍是不是整组在 __syncthreads() 处等齐 */
  barrier: boolean
  /** 长度 = events.length：到这一拍为止（含这一拍）已经执行过的事件标 1 */
  doneEvents: Uint8Array
  /** 长度 = events.length：正在这一拍里执行的事件标 1 */
  nowEvents: Uint8Array
  /** 一句话说明：几组、几支小队、共多少线程在同时做什么 */
  summary: string
}

function countOnes(mask: string): number {
  let n = 0
  for (let i = 0; i < mask.length; i++) if (mask.charCodeAt(i) === 49) n++
  return n
}

function hasBarrierOp(events: readonly SimEvent[], g: StepGroup): boolean {
  for (let i = g.from; i < g.to; i++) if (events[i].op === 'barrier') return true
  return false
}

export function describeParallelGroups(
  groups: readonly StepGroup[],
  events: readonly SimEvent[],
  launch: Launch,
  index: number,
  count: number,
): string {
  const blocks = new Set<number>()
  const squads = new Set<string>()
  const lineSet = new Set<number>()
  let activeThreads = 0
  let isBranch = false
  let isBarrier = false
  const reads = new Set<string>()
  const writes = new Set<string>()
  const atomics = new Set<string>()

  for (const g of groups) {
    blocks.add(g.block)
    squads.add(`${g.block}:${g.wave}`)
    lineSet.add(g.line)
    activeThreads += countOnes(stepMask(events, g))
    for (let i = g.from; i < g.to; i++) {
      const e = events[i]
      if (e.op === 'branch') isBranch = true
      else if (e.op === 'barrier') isBarrier = true
      else if (e.op === 'load' && e.array) reads.add(e.array)
      else if (e.op === 'store' && e.array) writes.add(e.array)
      else if (e.op === 'atomic' && e.array) atomics.add(e.array)
    }
  }

  const lines = [...lineSet].sort((a, b) => a - b)
  const lineText = lines.length === 1 ? `第 ${lines[0]} 行` : `第 ${lines.join('、')} 行`

  const did: string[] = []
  if (isBarrier) did.push('在同步闸门等齐放行')
  else {
    if (isBranch) did.push('判断条件')
    if (reads.size) did.push(`读 ${[...reads].join('、')}`)
    if (atomics.size) did.push(`原子加 ${[...atomics].join('、')}`)
    if (writes.size) did.push(`写 ${[...writes].join('、')}`)
  }
  const action = did.length ? did.join('，') : '并行计算'

  const wavesPerBlock = Math.ceil(launch.block / 32)
  let who = `${activeThreads} 个线程一起`
  if (blocks.size > 1) {
    who = squads.size > blocks.size
      ? `${blocks.size} 组（${squads.size} 支小队，共 ${activeThreads} 个活跃线程）同时`
      : `${blocks.size} 组（共 ${activeThreads} 个活跃线程）同时`
  } else if (squads.size > 1) {
    const b = [...blocks][0]
    const prefix = launch.grid > 1 ? `block ${b} 的 ` : ''
    who = `${prefix}${squads.size} 支小队（共 ${activeThreads} 个活跃线程）并排同时`
  } else if (groups.length === 1) {
    const g = groups[0]
    const bPrefix = launch.grid > 1 ? `block ${g.block}` : ''
    const wPrefix = wavesPerBlock > 1 ? `${bPrefix ? ' 的 ' : ''}小队 ${g.wave}` : ''
    const scope = bPrefix || wPrefix ? `${bPrefix}${wPrefix}，` : ''
    return `第 ${index + 1} / ${count} 拍：${scope}${lineText}，${activeThreads} 个线程一起${action}。`
  }

  return `并行第 ${index + 1} / ${count} 拍：${who}执行${lineText}（${action}）。`
}

/**
 * 把一次模拟器运行的事件流编排成并行拍序列。
 */
export function parallelSteps(result: RunResult, launch: Launch): ParallelStep[] {
  if (!result.events.length) return []
  const { events } = result
  const allGroups = stepGroups(events)
  if (!allGroups.length) return []

  const waveSize = result.wave || (launch.wave ?? 32)
  const wavesPerBlock = Math.max(1, Math.ceil(launch.block / waveSize))

  // 按 block -> wave 收集各自的 StepGroup 序列，并按 barrier 切成同步段
  const blockWaveEpochs: StepGroup[][][][] = Array.from({ length: launch.grid }, () =>
    Array.from({ length: wavesPerBlock }, () => []),
  )

  for (const g of allGroups) {
    if (g.block < 0 || g.block >= launch.grid || g.wave < 0 || g.wave >= wavesPerBlock) continue
    const epochs = blockWaveEpochs[g.block][g.wave]
    if (!epochs.length) epochs.push([])
    epochs[epochs.length - 1].push(g)
    if (hasBarrierOp(events, g)) {
      epochs.push([])
    }
  }
  // 去掉末尾因最后一个是 barrier 而多出来的空段
  for (let b = 0; b < launch.grid; b++) {
    for (let w = 0; w < wavesPerBlock; w++) {
      const epochs = blockWaveEpochs[b][w]
      while (epochs.length && epochs[epochs.length - 1].length === 0) epochs.pop()
    }
  }

  // 检查哪些 block 存在组内 LDS 数据竞争：有竞争且未同步的段需要保留小队抢跑顺序以演示出错
  const blocksWithLdsRace = new Set<number>()
  for (const d of result.diagnostics) {
    if (d.kind === 'race' && d.space === 'lds') blocksWithLdsRace.add(d.first.block)
  }

  // 对每个 block 生成该 block 自己的「拍」序列，然后再把所有 block 的同序号拍并在一起（跨 block 永远并行！）
  const perBlockBeats: StepGroup[][][] = []

  for (let b = 0; b < launch.grid; b++) {
    const waveEpochs = blockWaveEpochs[b]
    const maxEp = Math.max(0, ...waveEpochs.map((ep) => ep.length))
    const beats: StepGroup[][] = []

    for (let ep = 0; ep < maxEp; ep++) {
      const slices = waveEpochs.map((we) => we[ep] ?? [])
      const nonEmpty = slices.filter((s) => s.length > 0)
      if (!nonEmpty.length) continue

      const allEndWithBarrier = nonEmpty.length === wavesPerBlock && nonEmpty.every((s) => hasBarrierOp(events, s[s.length - 1]))
      const shouldSkew = !allEndWithBarrier && blocksWithLdsRace.has(b) && nonEmpty.length > 1

      if (shouldSkew) {
        // 缺少同步且发生 LDS 数据竞争：小队 0 先独自冲完，再轮到小队 1，真实呈现抢跑出错
        for (const s of slices) {
          for (const g of s) beats.push([g])
        }
      } else {
        // 正常并行段：非同步步按拍并排齐走，最后的 barrier 步整组对齐在同一拍放行
        const nonBar = slices.map((s) => (s.length && hasBarrierOp(events, s[s.length - 1]) ? s.slice(0, -1) : s))
        const bar = slices.map((s) => (s.length && hasBarrierOp(events, s[s.length - 1]) ? s[s.length - 1] : null))
        const maxK = Math.max(0, ...nonBar.map((s) => s.length))
        for (let k = 0; k < maxK; k++) {
          const beat = nonBar.map((s) => s[k]).filter((g): g is StepGroup => g !== undefined)
          if (beat.length) beats.push(beat)
        }
        const barBeat = bar.filter((g): g is StepGroup => g !== null)
        if (barBeat.length) beats.push(barBeat)
      }
    }

    if (beats.length) perBlockBeats.push(beats)
  }

  const totalBeats = Math.max(0, ...perBlockBeats.map((b) => b.length))
  if (!totalBeats) return []

  const rawBeats: StepGroup[][] = []
  for (let k = 0; k < totalBeats; k++) {
    const merged: StepGroup[] = []
    for (const bBeats of perBlockBeats) {
      if (k < bBeats.length) merged.push(...bBeats[k])
    }
    if (merged.length) rawBeats.push(merged)
  }

  const cumulative = new Uint8Array(events.length)
  const count = rawBeats.length

  return rawBeats.map((groups, index): ParallelStep => {
    const nowEvents = new Uint8Array(events.length)
    const lineSet = new Set<number>()
    let barrier = true
    for (const g of groups) {
      lineSet.add(g.line)
      if (!hasBarrierOp(events, g)) barrier = false
      for (let e = g.from; e < g.to; e++) {
        cumulative[e] = 1
        nowEvents[e] = 1
      }
    }
    const doneEvents = new Uint8Array(cumulative)
    const lines = [...lineSet].sort((a, b) => a - b)
    return {
      index,
      count,
      groups,
      primary: groups[0],
      lines,
      barrier,
      doneEvents,
      nowEvents,
      summary: describeParallelGroups(groups, events, launch, index, count),
    }
  })
}

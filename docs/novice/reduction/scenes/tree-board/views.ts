/**
 * 货架板各层的显示数据（纯函数）：输入这一拍的检查结果和动画进度，输出模板直接用的数据。
 * TreeBoard.vue 用 computed 包一层，交给 tree-board/ 下面的各层组件去画。
 */
import type { Launch, SandboxStep } from '@kit/sandbox/run.ts'
import type { TimelineEpoch } from '@kit/wave-view/swimlane.ts'
import type { Arg, RunResult } from '@sim/lockstep.ts'
import { treeBoard, type OutView, type TreeBoardData, type TreeSlot } from '../../challenge.ts'
import {
  inspectReductionState,
  type BlockStepDetail,
  type GateLiveDetail,
  type LaneState,
  type OutTickItem,
  type ReductionInspection,
  type SquadLiveDetail,
  type StepPairItem,
  type StepSlotDelta,
} from '../../stepDetail.ts'

/** 第 b 组的颜色（CSS 变量 --blk、--blk-soft），子元素继承。 */
export function groupVars(b: number) {
  return {
    '--blk': `var(--hg-group-${b % 6})`,
    '--blk-soft': `var(--hg-group-${b % 6}-soft)`,
  }
}

export interface SquadView extends SquadLiveDetail {
  /** 进度条的百分比；0 表示不画 */
  pacePct: number
  paceLabel: string
  /** 正在追赶（进度条用追赶色） */
  isChasing: boolean
}

/**
 * 两支小队的展示数据，融合「快等慢」实时动画：
 * syncProg 是同步闸门「快队先到干等 → 慢线程追赶 → 闸门拉开」的进度，workProg 是工作拍「快小队先算完、慢小队稍后」的进度（都是 0..1）。
 */
export function squadsView(det: BlockStepDetail | null, syncProg: number, workProg: number, waves: number): SquadView[] {
  if (!det) return []
  const isAnimSync = det.phaseKind === 'barrier-release' && waves > 1 && syncProg < 0.72
  const isAnimWork = (det.phaseKind === 'load-a' || det.phaseKind === 'pair-add') && waves > 1 && det.gate.state !== 'broken-race'

  return det.squads.map((sq) => {
    if (!sq.threads) return { ...sq, pacePct: 0, paceLabel: '', isChasing: false }

    if (isAnimSync) {
      if (sq.wave === 0) {
        const lanes: LaneState[] = sq.lanes.map((st) => (st === 'empty' ? 'empty' : 'waiting'))
        return {
          ...sq,
          status: 'waiting-gate' as const,
          lanes,
          pacePct: 100,
          paceLabel: '较快做完 · 被闸门拦住干等中…',
          caption: `L${det.gate.line} · 已先到站，正在等慢线程赶来…`,
          isChasing: false,
        }
      }
      const ratio = Math.min(1, syncProg / 0.72)
      const pct = Math.max(24, Math.round(24 + ratio * 76))
      const arrivedN = Math.min(sq.threads, Math.floor(ratio * sq.threads))
      const lanes: LaneState[] = sq.lanes.map((st, idx) => {
        if (st === 'empty') return 'empty'
        return idx < arrivedN ? 'waiting' : 'active'
      })
      return {
        ...sq,
        status: 'working' as const,
        activeCount: sq.threads - arrivedN,
        lanes,
        pacePct: pct,
        paceLabel: `做得慢 · 追赶中 ${pct}%（还差 ${sq.threads - arrivedN} 人）`,
        caption: `正在收尾赶往第 ${det.gate.line} 行闸门（已到 ${arrivedN}/${sq.threads} 人）…`,
        isChasing: true,
      }
    }

    if (det.phaseKind === 'barrier-release' && waves > 1) {
      return {
        ...sq,
        pacePct: 100,
        paceLabel: sq.wave === 0 ? '100% 等齐放行 ✓' : '100% 已赶上放行 ✓',
        isChasing: false,
      }
    }

    if (det.phaseKind === 'barrier-wait') {
      const arrived = det.gate.arrivedWaves[sq.wave]
      return {
        ...sq,
        pacePct: arrived ? 100 : 18,
        paceLabel: arrived ? '已先到站 · 干等慢队中…' : '做得慢 · 还没跑到闸门…',
        isChasing: !arrived,
      }
    }

    if (det.gate.state === 'broken-race') {
      return {
        ...sq,
        pacePct: sq.wave === 0 ? 100 : 20,
        paceLabel: sq.wave === 0 ? '动作快 · 没等直接冲走！' : '做得慢 · 还落在后面！',
        isChasing: sq.wave > 0,
      }
    }

    if (isAnimWork && sq.activeCount > 0) {
      const fastPct = Math.min(100, Math.round((workProg / 0.48) * 100))
      const slowPct = Math.min(100, Math.round(Math.max(0, (workProg - 0.12) / 0.88) * 100))
      const pct = sq.wave === 0 ? fastPct : slowPct
      const lbl = sq.wave === 0
        ? (pct >= 100 ? '较快：已先算完 ✓' : `较快执行中 ${pct}%`)
        : (pct >= 100 ? '稍慢：刚算完 ✓' : `稍慢追赶中 ${pct}%…`)
      return { ...sq, pacePct: pct, paceLabel: lbl, isChasing: pct < 100 }
    }

    return { ...sq, pacePct: sq.activeCount > 0 ? 100 : 0, paceLabel: '', isChasing: false }
  })
}

export interface GateView {
  visualState: 'waiting' | 'released' | 'broken-race' | 'idle'
  /** 两扇门的横向缩放：1 是关着，越小开得越大 */
  doorScale: number
  /** 显示「重播快等慢」按钮 */
  canReplay: boolean
  badge: string
  text: string
}

/** 同步闸门的展示数据，融合双扇闸门开合动画（syncProg 同上；blockDim 是这一组的线程数）。 */
export function gateView(det: BlockStepDetail | null, syncProg: number, waves: number, blockDim: number): GateView | null {
  if (!det) return null
  const g = det.gate
  if (det.phaseKind === 'barrier-release' && waves > 1) {
    if (syncProg < 0.72) {
      const ratio = Math.min(1, syncProg / 0.72)
      const slowArrived = Math.min(32, Math.floor(ratio * 32))
      const totalArrived = 32 + slowArrived
      return {
        visualState: 'waiting',
        doorScale: 1,
        canReplay: true,
        badge: `拦人等待 ${totalArrived}/${blockDim}`,
        text: `‖ 第 ${g.line} 行 __syncthreads() 闸门紧闭：小队 0 做得快已先到，被拦在门前干等；小队 1 还有 ${32 - slowArrived} 个慢线程正在赶来，没到齐绝不开门！`,
      }
    }
    const openP = Math.min(1, (syncProg - 0.72) / 0.28)
    return {
      visualState: 'released',
      doorScale: Math.max(0.14, 1 - openP * 0.86),
      canReplay: true,
      badge: `全员到齐 ${blockDim}/${blockDim} · 开门`,
      text: `✓ 第 ${g.line} 行 __syncthreads()：最慢的线程也赶到了（${g.total}/${g.total} 小队到齐），双扇闸门向两侧拉开，整组齐步进入下一行！`,
    }
  }
  if (g.state === 'waiting') {
    return { visualState: 'waiting', doorScale: 1, canReplay: false, badge: `闸门关闭 (${g.arrived}/${g.total} 小队)`, text: g.text }
  }
  if (g.state === 'released') {
    return { visualState: 'released', doorScale: 0.14, canReplay: waves > 1, badge: '闸门放行', text: g.text }
  }
  if (g.state === 'broken-race') {
    return { visualState: 'broken-race', doorScale: 0, canReplay: false, badge: '缺失闸门', text: g.text }
  }
  return { visualState: 'idle', doorScale: 0.22, canReplay: false, badge: '组内闸门', text: g.text }
}

export interface TurnstileView {
  /** 这一拍有线程往 out[0] 写 */
  active: boolean
  isAtomic: boolean
  total: number
  /** 原子加时已经加到第几个（1..total）；普通加就是 total */
  cursor: number
  current: OutTickItem | null
  chips: { item: OutTickItem; state: 'done' | 'now' | 'wait' | 'lost' }[]
  /** 队列窗口外还有几个人 */
  moreWaiting: number
  liveValue: number
}

/** 第 4 层 out[0]「一个一个排队加」的展示数据（cursor 是排队回放进行到第几个人）。 */
export function turnstileView(ticks: readonly OutTickItem[], out: OutView | null, cursor: number): TurnstileView {
  if (!out || !out.now || !ticks.length) {
    return { active: false, isAtomic: false, total: 0, cursor: 0, current: null, chips: [], moreWaiting: 0, liveValue: out?.value ?? 0 }
  }
  const isAtomic = ticks[0].op === 'atomic'
  const c = isAtomic ? Math.max(1, Math.min(ticks.length, cursor || ticks.length)) : ticks.length
  const current = ticks[c - 1] ?? null

  if (!isAtomic) {
    const sample = ticks.length <= 8 ? ticks : [...ticks.slice(0, 5), ticks[ticks.length - 1]]
    return {
      active: true,
      isAtomic: false,
      total: ticks.length,
      cursor: ticks.length,
      current,
      chips: sample.map((item) => ({ item, state: item.survived ? 'now' : 'lost' })),
      moreWaiting: Math.max(0, ticks.length - sample.length),
      liveValue: out.value,
    }
  }

  // 原子加：<=8 人全部摆出；>8 人（如 128 人）展示滑动队列窗口（刚加完 1 人 + 正在进闸 1 人 + 后面紧排 4 人）
  let windowItems: OutTickItem[] = []
  let moreWaiting = 0
  if (ticks.length <= 8) {
    windowItems = [...ticks]
  } else {
    const startIdx = Math.max(0, Math.min(c - 2, ticks.length - 6))
    windowItems = ticks.slice(startIdx, startIdx + 6)
    moreWaiting = Math.max(0, ticks.length - (startIdx + windowItems.length))
  }

  return {
    active: true,
    isAtomic: true,
    total: ticks.length,
    cursor: c,
    current,
    chips: windowItems.map((item) => ({
      item,
      state: item.order < c ? 'done' : (item.order === c ? 'now' : 'wait'),
    })),
    moreWaiting,
    liveValue: current ? current.after : out.value,
  }
}

export interface DualBlock {
  block: number
  /** 单步中（两个车间跟着同一拍走）；否则各自按同步段前后翻 */
  stepping: boolean
  tl: TimelineEpoch[]
  idx: number
  subtitle: string
  narration: string
  gate: GateLiveDetail | null
  squads: SquadLiveDetail[]
  pairs: StepPairItem[]
  slotDeltas: Map<number, StepSlotDelta>
  formulas: string[]
  halves: { squad: number; title: string; slots: TreeSlot[] }[]
}

/** 双组同屏视角的数据：单步调试时两个车间跟着同一拍联动；运行完后各自按同步段演示（epochs 是每个车间看到第几段）。 */
export function dualBlocksView(p: {
  result: RunResult | null
  launch: Launch
  args: Record<string, Arg>
  expected: number
  source: string | null
  step: SandboxStep | null
  inspection: ReductionInspection | null
  data: TreeBoardData | null
  timelines: TimelineEpoch[][]
  epochs: readonly number[]
  waves: number
}): DualBlock[] {
  const r = p.result
  if (!r || !r.ok || !(p.launch.grid > 1)) return []
  const count = Math.min(2, p.launch.grid)
  const halvesOf = (slots: TreeSlot[]) => [
    { squad: 0, title: '左 0..31 (小队0)', slots: slots.slice(0, 32) },
    { squad: 1, title: p.waves > 1 ? '右 32..63 (小队1)' : '右 32..63 (未用)', slots: slots.slice(32, 64) },
  ]

  if (p.step && p.inspection && p.data) {
    const { inspection, data } = p
    return Array.from({ length: count }, (_, b) => {
      const det = inspection.blocks[b]
      const sh = data.shelves[b]
      return {
        block: b,
        stepping: true,
        tl: [] as TimelineEpoch[],
        idx: 0,
        subtitle: det ? `${det.phaseLabel}${det.stride !== null ? ` · s=${det.stride}` : ''}` : '',
        narration: det?.narration ?? '',
        gate: det?.gate ?? null,
        squads: det?.squads ?? [],
        pairs: det?.pairs ?? [],
        slotDeltas: det?.slotDeltas ?? new Map(),
        formulas: det?.formulas ?? [],
        halves: sh ? halvesOf(sh.slots) : [],
      }
    })
  }

  return Array.from({ length: count }, (_, b) => {
    const tl = p.timelines[b] ?? []
    const idx = Math.min(p.epochs[b] ?? 0, Math.max(0, tl.length - 1))
    const ep = tl[idx] ?? null
    const board = ep
      ? treeBoard(r, p.args, p.launch, p.expected, ep.to, ep.from)
      : treeBoard(r, p.args, p.launch, p.expected)
    const sh = board.shelves[b]
    const bInsp = inspectReductionState({ result: r, launch: p.launch, args: p.args, source: p.source, epoch: ep })
    const det = bInsp?.blocks[b] ?? null
    return {
      block: b,
      stepping: false,
      tl,
      idx,
      subtitle: ep?.title ?? '',
      narration: det?.narration ?? '',
      gate: det?.gate ?? null,
      squads: det?.squads ?? [],
      pairs: det?.pairs ?? [],
      slotDeltas: det?.slotDeltas ?? new Map(),
      formulas: det?.formulas ?? [],
      halves: sh ? halvesOf(sh.slots) : [],
    }
  })
}

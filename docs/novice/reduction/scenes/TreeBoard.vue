<script setup lang="ts">
/**
 * 1-10 的四层联动显微镜与货架板（探索二 TreeLab 与挑战 SumSandbox 共用）。
 *
 * 这个文件只管数据和调度：从模拟结果算出这一拍（或这一段）每一组的状态，维护选中的组、单组 / 双组视角和各种动画计时，
 * 再交给 tree-board/ 下面的几层去画：
 * - StepScrubber：单步时的阶段跳转条；BlockBar：多组时选组、切换「单组显微镜 / 双组同屏并行」；
 * - DualWorkshops：双组同屏并行，两个车间并排，最后在 out[0] 汇合；
 * - 单组四层：BeatHud（本拍状态）→ InputSlice（显存 a）→ SquadLanes（两支小队 + 同步闸门）
 *   → ShelfLayer（64 格货架 + 配对弧线 + 本拍算式）→ OutLayer（out[0] 与原子加排队）；
 * - 不在单步时，最下面是 ParallelSwimlane 泳道总览；单步时最下面是 StepDock（手机上滚过顶上的控制以后吸在屏幕底部）。
 * 各层的显示数据在 tree-board/views.ts，配对弧线在 tree-board/arcs.ts，动画计时在 tree-board/useBeatAnims.ts。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import ParallelSwimlane from '@kit/ParallelSwimlane.vue'
import type { Launch, SandboxStep, StepGroup } from '@kit/sandbox/run.ts'
import { buildBlockTimeline, type TimelineEpoch } from '@kit/wave-view/swimlane.ts'
import RichText from '@kit/RichText.vue'
import type { Arg, RunResult } from '@sim/lockstep.ts'
import { useProgress } from '@course/useProgress.ts'
import { SHELF, WAVE, treeBoard } from '../challenge.ts'
import { buildStepJumpAnchors, inspectReductionState, type BlockStepDetail } from '../stepDetail.ts'
import BeatHud from './tree-board/BeatHud.vue'
import BlockBar from './tree-board/BlockBar.vue'
import DualWorkshops from './tree-board/DualWorkshops.vue'
import InputSlice from './tree-board/InputSlice.vue'
import OutLayer from './tree-board/OutLayer.vue'
import ShelfLayer from './tree-board/ShelfLayer.vue'
import SquadLanes from './tree-board/SquadLanes.vue'
import StepDock from './tree-board/StepDock.vue'
import StepScrubber from './tree-board/StepScrubber.vue'
import { drawPairArcs } from './tree-board/arcs.ts'
import { useOutTicks, usePaceAnims } from './tree-board/useBeatAnims.ts'
import { dualBlocksView, gateView, groupVars, squadsView, turnstileView } from './tree-board/views.ts'

const props = withDefaults(defineProps<{
  result: RunResult | null
  launch: Launch
  args: Record<string, Arg>
  expected: number
  source?: string | null
  /** 单步调试拍状态（来自 Sandbox 或 TreeLab 的逐拍器） */
  step?: SandboxStep | null
  /** 单步拍列表（用于生成「放货架 / s=1 / ... / 汇总 out」一键跳拍胶囊） */
  stepList?: readonly { groups?: readonly StepGroup[]; group: StepGroup }[] | null
  /** 一键跳到第几拍 */
  jumpStep?: ((index: number) => void) | null
  /** 外部（如 TreeLab 按轮模式）受控的同步段下标；不传则内部自己维护 */
  epoch?: number | null
  /** 是否在非单步时显示底部的 ParallelSwimlane */
  swimlane?: boolean
  swimlaneControls?: boolean
  emptyText?: string
}>(), {
  source: null,
  step: null,
  stepList: null,
  jumpStep: null,
  epoch: null,
  swimlane: true,
  swimlaneControls: true,
  emptyText: '还没运行。',
})

const emit = defineEmits<{
  'update:epoch': [value: number]
}>()

const progress = useProgress()
const root = ref<HTMLElement | null>(null)
const pickedBlock = ref(0)
const multiMode = ref<'single' | 'dual'>('single')
const innerEpoch = ref(-1)
const dualEpochs = ref<number[]>([2, 0])
const dualPlaying = ref(false)
const hoveredSlot = ref<number | null>(null)
const pulseKey = ref(0)

let dualTimer: ReturnType<typeof setTimeout> | null = null
let resizeObs: ResizeObserver | null = null

function isReducedMotion(): boolean {
  if (progress.state.prefs.reducedMotion || progress.state.prefs.plain) return true
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

const many = computed(() => props.launch.grid > 1)
const wavesInBlock = computed(() => Math.max(1, Math.ceil(props.launch.block / (props.result?.wave ?? WAVE))))
/** 读屏标签和标题的前缀：多组时是「block N 的」 */
const scopeLabel = computed(() => (many.value ? `block ${activeBlock.value} 的` : ''))

/** 同步闸门「快等慢」和工作拍快慢进度 */
const pace = usePaceAnims({ reduced: isReducedMotion, multiWave: () => wavesInBlock.value > 1 })
/** 原子加「一个一个排队进闸」的回放 */
const outTicks = useOutTicks({ ticks: () => inspection.value?.outTicks ?? [], reduced: isReducedMotion })

const timelines = computed<TimelineEpoch[][]>(() => {
  const r = props.result
  if (!r || !r.ok) return []
  return Array.from({ length: props.launch.grid }, (_, b) =>
    buildBlockTimeline(r, props.launch, b, { source: props.source ?? '', shelfSize: SHELF, mode: 'reduction' }),
  )
})

const activeBlock = computed(() => {
  if (props.step && !props.step.groups) return Math.min(props.step.group.block, props.launch.grid - 1)
  return Math.min(pickedBlock.value, Math.max(0, props.launch.grid - 1))
})

const curEpochs = computed(() => timelines.value[activeBlock.value] ?? [])

const effectiveEpoch = computed<number>({
  get() {
    if (props.epoch !== null && props.epoch !== undefined) return props.epoch
    return innerEpoch.value
  },
  set(v: number) {
    innerEpoch.value = v
    emit('update:epoch', v)
  },
})

const curEpochObj = computed<TimelineEpoch | null>(() => {
  if (props.step) return null
  const idx = effectiveEpoch.value
  return idx >= 0 && idx < curEpochs.value.length ? curEpochs.value[idx] ?? null : null
})

const inspection = computed(() => inspectReductionState({
  result: props.result,
  launch: props.launch,
  args: props.args,
  source: props.source,
  step: props.step,
  epoch: curEpochObj.value,
}))

const activeDetail = computed<BlockStepDetail | null>(() => inspection.value?.blocks[activeBlock.value] ?? null)

const jumpAnchors = computed(() => {
  if (!props.step || !props.stepList?.length || !props.jumpStep) return []
  return buildStepJumpAnchors(props.result, props.source ?? '', props.stepList)
})

const activeAnchor = computed(() => {
  const s = props.step
  if (!s || !jumpAnchors.value.length) return null
  return jumpAnchors.value.find((a) => s.index >= a.beatIndex && s.index <= a.endBeatIndex) ?? null
})

const data = computed(() => {
  const r = props.result
  if (!r) return null
  if (props.step) {
    if (props.step.doneEvents && props.step.nowEvents) {
      const dm = props.step.doneEvents
      const nm = props.step.nowEvents
      const beforeList = r.events.filter((_, i) => dm[i] === 1 && nm[i] === 0)
      const nowList = r.events.filter((_, i) => nm[i] === 1)
      const ordered = [...beforeList, ...nowList]
      const partialArrays = inspection.value?.exact
        ? { ...r.arrays, out: [inspection.value.outAfter] }
        : r.arrays
      return treeBoard(
        { ...r, events: ordered, arrays: partialArrays },
        props.args,
        props.launch,
        props.expected,
        ordered.length,
        beforeList.length,
      )
    }
    return treeBoard(r, props.args, props.launch, props.expected, props.step.group.to, props.step.group.from)
  }
  const ep = curEpochObj.value
  if (ep) return treeBoard(r, props.args, props.launch, props.expected, ep.to, ep.from)
  return treeBoard(r, props.args, props.launch, props.expected)
})

const shelf = computed(() => data.value?.shelves[activeBlock.value] ?? null)

/** 多组顶部栏每组旁边的「这一拍在做什么」（看全貌时不显示） */
const phaseLabels = computed(() => {
  const insp = inspection.value
  return (data.value?.shelves ?? []).map((_, b) => (insp?.blocks[b] && insp.mode !== 'overview' ? insp.blocks[b].phaseLabel : null))
})

const renderedSquads = computed(() => squadsView(activeDetail.value, pace.syncProg.value, pace.workProg.value, wavesInBlock.value))
const renderedGate = computed(() => gateView(activeDetail.value, pace.syncProg.value, wavesInBlock.value, props.launch.block))
const outTurnstile = computed(() => turnstileView(inspection.value?.outTicks ?? [], data.value?.out ?? null, outTicks.cursor.value))

const outStat = computed(() => {
  const o = data.value?.out
  const insp = inspection.value
  const ts = outTurnstile.value
  if (!o) return ''
  if (o.state === 'blank') return `还没写（目标和是 ${o.expected}）。`
  if (ts.active && ts.isAtomic && ts.cursor < ts.total) {
    return `正在一个接一个排队累加：当前 \`out[0] = ${ts.liveValue}\`（已加 ${ts.cursor}/${ts.total} 人，门外还有 ${ts.total - ts.cursor} 人干等）。`
  }
  const verdict = o.state === 'right' ? '对了' : `目标是 ${o.expected}`
  const queue = o.queue ? `，原子加累计排了 ${o.queue} 次队` : ''
  const change = o.now && insp ? `（本拍从 ${insp.outBefore} 更新为 ${insp.outAfter}）` : ''
  return `out[0] = ${o.value}${change}，${verdict}${queue}。`
})

const dualBlocksData = computed(() => dualBlocksView({
  result: props.result,
  launch: props.launch,
  args: props.args,
  expected: props.expected,
  source: props.source,
  step: props.step,
  inspection: inspection.value,
  data: data.value,
  timelines: timelines.value,
  epochs: dualEpochs.value,
  waves: wavesInBlock.value,
}))

function stopDual() {
  if (dualTimer !== null) clearTimeout(dualTimer)
  dualTimer = null
  dualPlaying.value = false
}

/** 双组同屏：演示两组一快一慢异步推进（block 0 先走，block 1 晚一拍才动） */
function toggleDualPlay() {
  if (dualPlaying.value) {
    stopDual()
    return
  }
  stopDual()
  dualPlaying.value = true
  dualEpochs.value = [0, 0]
  let tick = 0
  const step = () => {
    if (!dualPlaying.value) return
    tick++
    const next = [...dualEpochs.value]
    let moved = false
    const tl0 = timelines.value[0] ?? []
    const tl1 = timelines.value[1] ?? []
    if (next[0] < tl0.length - 1) {
      next[0]++
      moved = true
    }
    if (tick >= 2 && next[1] < tl1.length - 1) {
      next[1]++
      moved = true
    }
    dualEpochs.value = next
    if (moved) dualTimer = setTimeout(step, 880)
    else dualPlaying.value = false
  }
  dualTimer = setTimeout(step, 800)
}

function stepDualBlock(b: number, dir: -1 | 1) {
  stopDual()
  const tl = timelines.value[b] ?? []
  if (!tl.length) return
  const next = [...dualEpochs.value]
  next[b] = Math.max(0, Math.min(tl.length - 1, (next[b] ?? 0) + dir))
  dualEpochs.value = next
}

/** 换拍、换段、换组时重放本拍的小动画（减弱动效时直接到结束状态） */
function syncMicroAnimsForBeat() {
  pace.stop()
  outTicks.stop()
  const det = activeDetail.value
  const insp = inspection.value
  if (!det || !insp || insp.mode === 'overview') {
    pace.syncProg.value = 1
    pace.workProg.value = 1
    outTicks.cursor.value = 0
    return
  }
  if (det.phaseKind === 'barrier-release' && wavesInBlock.value > 1) {
    pace.workProg.value = 1
    pace.replaySyncWait()
  } else {
    pace.syncProg.value = 1
    if ((det.phaseKind === 'load-a' || det.phaseKind === 'pair-add') && wavesInBlock.value > 1) {
      pace.triggerWorkPace()
    } else {
      pace.workProg.value = 1
    }
  }
  if (insp.outTicks.length > 0) {
    outTicks.replay()
  } else {
    outTicks.cursor.value = 0
  }
}

/** 等 DOM 更新完，按格子的位置重画配对弧线 */
function refreshArcs() {
  nextTick(() => {
    const host = root.value
    if (!host) return
    const animate = !isReducedMotion()
    if (many.value && multiMode.value === 'dual') {
      dualBlocksData.value.forEach((d) => drawPairArcs(host, `dual-${d.block}`, d.pairs, d.block, animate))
    } else {
      drawPairArcs(host, 'single', activeDetail.value?.pairs ?? [], activeBlock.value, animate)
    }
  })
}

watch(() => props.result, (r) => {
  stopDual()
  pace.stop()
  outTicks.stop()
  pickedBlock.value = 0
  hoveredSlot.value = null
  if (!r || !r.ok) {
    innerEpoch.value = -1
    return
  }
  const tl = timelines.value[0] ?? []
  const raceIdx = tl.findIndex((ep) => ep.raceNote)
  innerEpoch.value = raceIdx >= 0 ? raceIdx : -1
  dualEpochs.value = [Math.min(2, Math.max(0, tl.length - 1)), 0]
  syncMicroAnimsForBeat()
  refreshArcs()
})

watch(() => props.step?.index, () => {
  pulseKey.value++
  hoveredSlot.value = null
  syncMicroAnimsForBeat()
})

watch([effectiveEpoch, activeBlock], () => {
  syncMicroAnimsForBeat()
})

watch([effectiveEpoch, activeBlock, multiMode, dualEpochs, () => props.step], refreshArcs, { deep: true })

onMounted(() => {
  syncMicroAnimsForBeat()
  refreshArcs()
  if (typeof ResizeObserver !== 'undefined' && root.value) {
    resizeObs = new ResizeObserver(() => refreshArcs())
    resizeObs.observe(root.value)
  }
})

onBeforeUnmount(() => {
  stopDual()
  pace.stop()
  outTicks.stop()
  resizeObs?.disconnect()
})
</script>

<template>
  <div ref="root" class="tb" :style="groupVars(activeBlock)">
    <p v-if="!data" class="tb__empty"><RichText :text="emptyText" /></p>

    <template v-else>
      <StepScrubber
        v-if="step && jumpAnchors.length > 1 && jumpStep"
        :anchors="jumpAnchors"
        :current-key="activeAnchor?.key ?? null"
        :index="step.index"
        :count="step.count"
        @jump="(i) => jumpStep?.(i)"
      />

      <BlockBar
        v-if="many"
        :shelves="data.shelves"
        :active-block="activeBlock"
        :multi-mode="multiMode"
        :grid="launch.grid"
        :phase-labels="phaseLabels"
        @pick="(b) => (pickedBlock = b)"
        @mode="(m) => (multiMode = m)"
      />

      <DualWorkshops
        v-if="many && multiMode === 'dual'"
        :blocks="dualBlocksData"
        :stepping="!!step"
        :playing="dualPlaying"
        :out="data.out"
        :out-stat="outStat"
        @toggle-play="toggleDualPlay"
        @step-block="stepDualBlock"
      />

      <template v-else-if="shelf && activeDetail">
        <BeatHud
          v-if="inspection && inspection.mode !== 'overview'"
          :key="`hud-${pulseKey}`"
          :detail="activeDetail"
          :gate="renderedGate"
        />
        <InputSlice
          v-if="inspection && inspection.mode !== 'overview'"
          :detail="activeDetail"
          :block-dim="launch.block"
          :waves="wavesInBlock"
        />
        <SquadLanes
          v-if="inspection && inspection.mode !== 'overview'"
          :squads="renderedSquads"
          :gate="renderedGate"
          :scope="scopeLabel"
          @replay-sync="pace.replaySyncWait"
        />
        <ShelfLayer
          :shelf="shelf"
          :detail="activeDetail"
          :scope="scopeLabel"
          :waves="wavesInBlock"
          :pulse-key="pulseKey"
          :hovered="hoveredSlot"
          :overview="inspection?.mode === 'overview'"
          :stepping="!!step"
          :exact="data.exact"
          @hover="(i) => (hoveredSlot = i)"
        />
        <OutLayer
          :out="data.out"
          :turnstile="outTurnstile"
          :playing="outTicks.playing.value"
          :pulse-key="pulseKey"
          :out-before="inspection ? inspection.outBefore : null"
          :out-stat="outStat"
          @replay="outTicks.replay"
          @toggle="outTicks.toggle"
          @step-once="outTicks.stepOnce"
          @finish="outTicks.finishNow"
        />

        <!-- 非单步模式下保留整段并排泳道总览，点任意一轮同样联动上方四层视图 -->
        <ParallelSwimlane
          v-if="swimlane && !step && curEpochs.length"
          v-model="effectiveEpoch"
          :epochs="curEpochs"
          :block="activeBlock"
          :block-dim="launch.block"
          :wave-size="result?.wave ?? WAVE"
          :controls="swimlaneControls"
        />
      </template>

      <StepDock
        v-if="step && jumpAnchors.length > 1 && jumpStep"
        :index="step.index"
        :count="step.count"
        :label="activeDetail?.phaseLabel ?? ''"
        @jump="(i) => jumpStep?.(i)"
      />
    </template>
  </div>
</template>

<style scoped>
.tb {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 16px 18px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 14px;
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-variant-numeric: tabular-nums;
}

.tb__empty {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 14px;
}
</style>

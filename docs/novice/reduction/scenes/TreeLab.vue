<script setup lang="ts">
/**
 * 1-10 探索二「树搬上货架」（关卡自己的 scenes，不用登记组件）：tree_sum 工作单写死，派 1 组 64 个线程（两支小队），
 * 在货架上搭树：第 1 轮隔 1 格配对，之后每轮翻倍，6 轮把 64 个数加成一个，线程 0 存进 out[0]。
 *
 * 支持两种观察粒度：
 * - 「逐拍细看每行」（默认）：一步一拍走过每一条语句（取显存、过闸门、while 判断、if 筛人、配对相加、s 翻倍、写 out[0]），
 *   也可切换「并行齐步 / 逐小队」或点「自动连播」；
 * - 「按轮泳道总览」：按同步闸门切段，在并排泳道里纵览整棵求和树的 6 轮推进。
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import { lazy } from '@kit/lazy.ts'
import { parallelSteps, type ParallelStep } from '@kit/sandbox/parallel.ts'
import { buildRequest, describeStep, stepGroups, type SandboxStep, type StepGroup } from '@kit/sandbox/run.ts'
import { codeLines } from '@kit/sandbox/template.ts'
import { buildBlockTimeline } from '@kit/wave-view/swimlane.ts'
import RichText from '@kit/RichText.vue'
import { createSimClient, type SimClient } from '@sim/client.ts'
import type { RunResult } from '@sim/lockstep.ts'
import type { Lang } from '@sim/syntax/ast.ts'
import { useProgress } from '@course/useProgress.ts'
import {
  DEFAULT_ROUND_WAIT, LAB_ARGS, LAB_LAUNCH, LAB_TOTAL, ROUND_WAITS, SHELF, WAVE, labText, launchLine, treeCode,
  type RoundWait,
} from '../challenge.ts'
import { inspectReductionState } from '../stepDetail.ts'

// 货架板（连同逐拍细看、同步泳道）有几千行，单独打包，不放进首屏要等的 JS（09 第 6 节）：
// 页面先显示服务端渲染好的货架板，脚本在后台下载，滚到它附近才接管点击。
const TreeBoard = lazy(() => import('./TreeBoard.vue'))

const progress = useProgress()
const titleId = `${useId()}-title`
const WAIT_OPTIONS = [...ROUND_WAITS]
const EXT: Record<Lang, string> = { hip: 'hip', python: 'py' }

const wait = ref<RoundWait>(DEFAULT_ROUND_WAIT)
const mounted = ref(false)
const lang = computed<Lang>(() => (mounted.value ? progress.state.prefs.lang : 'hip'))

const run = shallowRef<{ wait: RoundWait; lang: Lang; result: RunResult } | null>(null)
const problem = ref('')

/** 观察粒度：默认逐拍细看每行（beat），也可切到按轮泳道总览（epoch） */
const viewMode = ref<'beat' | 'epoch'>('beat')
/** 逐拍模式下的推进方式：并行齐步（默认） vs 逐小队 */
const beatFlow = ref<'parallel' | 'serial'>('parallel')
/** 逐拍模式下的当前拍下标；-1 表示看跑完终态 */
const beatIndex = ref(0)
/** 按轮模式下的当前同步段下标；-1 表示看全貌 */
const epoch = ref(1)

const autoPlaying = ref(false)
const playSpeed = ref<'slow' | 'normal' | 'fast'>('normal')
const SPEED_MS: Record<'slow' | 'normal' | 'fast', number> = { slow: 1100, normal: 680, fast: 360 }
let autoTimer: ReturnType<typeof setTimeout> | null = null
let client: SimClient | null = null

function stopAuto() {
  if (autoTimer !== null) clearTimeout(autoTimer)
  autoTimer = null
  autoPlaying.value = false
}

const result = computed(() => {
  const r = run.value
  return r && r.wait === wait.value && r.lang === lang.value && r.result.ok ? r.result : null
})
const source = computed(() => treeCode(wait.value, lang.value))

const pBeats = computed<ParallelStep[]>(() => (result.value ? parallelSteps(result.value, LAB_LAUNCH) : []))
const sGroups = computed<StepGroup[]>(() => (result.value ? stepGroups(result.value.events) : []))
const totalBeats = computed(() => (beatFlow.value === 'parallel' ? pBeats.value.length : sGroups.value.length))

const stepList = computed(() => {
  if (beatFlow.value === 'parallel') return pBeats.value.map((p) => ({ groups: p.groups, group: p.primary }))
  return sGroups.value.map((g) => ({ group: g }))
})

const activeStep = computed<SandboxStep | null>(() => {
  const r = result.value
  if (!r || viewMode.value !== 'beat' || beatIndex.value < 0 || totalBeats.value <= 0) return null
  const idx = Math.min(beatIndex.value, totalBeats.value - 1)
  if (beatFlow.value === 'parallel') {
    const p = pBeats.value[idx]
    if (!p) return null
    return {
      index: p.index,
      count: p.count,
      group: p.primary,
      groups: p.groups,
      doneEvents: p.doneEvents,
      nowEvents: p.nowEvents,
      lines: p.lines,
      summary: p.summary,
      result: r,
    }
  }
  const g = sGroups.value[idx]
  if (!g) return null
  return {
    index: idx,
    count: sGroups.value.length,
    group: g,
    lines: [g.line],
    summary: `第 ${idx + 1} / ${sGroups.value.length} 步：${describeStep(g, r.events, LAB_LAUNCH)}`,
    result: r,
  }
})

const epochs = computed(() => (result.value
  ? buildBlockTimeline(result.value, LAB_LAUNCH, 0, { source: source.value, shelfSize: SHELF, mode: 'reduction' })
  : []))
const curEpoch = computed(() => (viewMode.value === 'epoch' && epoch.value >= 0 ? epochs.value[epoch.value] ?? null : null))

/** 找出第 1 轮配对相加或发生数据竞争的那一拍，供初始化与拨旋钮时精准定位 */
function findInitialBeat(res: RunResult, mode: 'start' | 'knob'): number {
  const beats = beatFlow.value === 'parallel'
    ? parallelSteps(res, LAB_LAUNCH).map((p) => p.groups)
    : stepGroups(res.events).map((g) => [g])
  if (!beats.length) return 0

  if (mode === 'knob') {
    const raceSteps = new Set<number>()
    for (const d of res.diagnostics) {
      if (d.kind === 'race' && d.space === 'lds' && d.first.op === 'read') raceSteps.add(d.first.step)
    }
    if (raceSteps.size) {
      const rIdx = beats.findIndex((gs) => gs.some((g) => raceSteps.has(g.step)))
      if (rIdx >= 0) return rIdx
    }
  }

  // 默认停在第 1 轮两两相加那一拍（一打开就能看见 32 条配对弧线和 32 个活跃线程；点「从头」可从第 1 拍看起）
  const firstPairIdx = beats.findIndex((gs) =>
    gs.some((g) => {
      const own = res.events.slice(g.from, g.to)
      return own.some((e) => e.op === 'load' && e.space === 'lds') && own.some((e) => e.op === 'store' && e.space === 'lds')
    }),
  )
  return firstPairIdx >= 0 ? firstPairIdx : 0
}

async function simulate(reason: 'start' | 'knob' | 'keep') {
  if (!client) return
  stopAuto()
  const l = lang.value
  const w = wait.value
  try {
    const res = await client.run(buildRequest(treeCode(w, l), l, LAB_LAUNCH, LAB_ARGS))
    run.value = { wait: w, lang: l, result: res }
    const tl = buildBlockTimeline(res, LAB_LAUNCH, 0, { source: treeCode(w, l), shelfSize: SHELF, mode: 'reduction' })
    if (reason === 'start') {
      beatIndex.value = findInitialBeat(res, 'start')
      epoch.value = Math.min(1, Math.max(0, tl.length - 1))
    } else if (reason === 'knob') {
      beatIndex.value = findInitialBeat(res, 'knob')
      const raceIdx = tl.findIndex((ep) => ep.raceNote)
      epoch.value = raceIdx >= 0 ? raceIdx : Math.min(1, Math.max(0, tl.length - 1))
    } else {
      if (beatIndex.value >= totalBeats.value) beatIndex.value = Math.max(0, totalBeats.value - 1)
      if (epoch.value >= tl.length) epoch.value = Math.max(0, tl.length - 1)
    }
    problem.value = ''
  } catch (err) {
    if ((err as Error).name !== 'AbortError') problem.value = `实验没跑起来：${(err as Error).message}。刷新页面再试一次。`
  }
}

function currentBeatDwellMs(): number {
  const base = SPEED_MS[playSpeed.value]
  const st = activeStep.value
  const evs = result.value?.events ?? []
  if (!st) return base
  const gs = st.groups ?? [st.group]
  const hasBar = gs.some((g) => evs.slice(g.from, g.to).some((e) => e.op === 'barrier'))
  return hasBar ? Math.max(base, 1720) : base
}

function scheduleAuto() {
  if (!autoPlaying.value) return
  autoTimer = setTimeout(() => {
    if (!autoPlaying.value || viewMode.value !== 'beat') {
      stopAuto()
      return
    }
    const total = totalBeats.value
    if (beatIndex.value >= 0 && beatIndex.value + 1 < total) {
      beatIndex.value++
      if (beatIndex.value + 1 < total) scheduleAuto()
      else stopAuto()
    } else {
      stopAuto()
    }
  }, currentBeatDwellMs())
}

function toggleAuto() {
  if (autoPlaying.value) {
    stopAuto()
    return
  }
  if (viewMode.value !== 'beat') viewMode.value = 'beat'
  if (totalBeats.value <= 1) return
  if (beatIndex.value < 0 || beatIndex.value >= totalBeats.value - 1) beatIndex.value = 0
  autoPlaying.value = true
  scheduleAuto()
}

function stepBy(delta: -1 | 1) {
  stopAuto()
  if (!totalBeats.value) return
  if (beatIndex.value < 0) {
    beatIndex.value = delta > 0 ? 0 : totalBeats.value - 1
    return
  }
  beatIndex.value = Math.max(0, Math.min(totalBeats.value - 1, beatIndex.value + delta))
}

function jumpBeat(idx: number) {
  stopAuto()
  if (idx < 0) {
    beatIndex.value = -1
    return
  }
  beatIndex.value = Math.max(0, Math.min(Math.max(0, totalBeats.value - 1), idx))
}

function setFlow(flow: 'parallel' | 'serial') {
  if (beatFlow.value === flow) return
  stopAuto()
  beatFlow.value = flow
  beatIndex.value = 0
}

watch(wait, () => simulate('knob'))
watch(lang, () => simulate('keep'))

function onVis() {
  if (document.hidden) stopAuto()
}

onMounted(() => {
  mounted.value = true
  document.addEventListener('visibilitychange', onVis)
  client = createSimClient()
  simulate('start')
})

onBeforeUnmount(() => {
  stopAuto()
  document.removeEventListener('visibilitychange', onVis)
  client?.dispose()
})

const lines = computed(() => codeLines({ source: source.value, ranges: [] }, lang.value, false)
  .map((segs, k) => ({
    n: k + 1,
    segs: segs.map((seg) => ({ text: seg.text, tone: seg.kind === 'text' ? seg.tone : null })),
  })))
const fileName = computed(() => `tree_sum.${EXT[lang.value]}`)
const launchText = computed(() => launchLine('tree_sum', LAB_LAUNCH, lang.value))

const liveInsp = computed(() => inspectReductionState({
  result: result.value,
  launch: LAB_LAUNCH,
  args: LAB_ARGS,
  source: source.value,
  step: activeStep.value,
  epoch: curEpoch.value,
}))

/** 代码行右侧实时芯片标签：跟着逐拍或按轮实时刷新 */
const lineInfo = computed(() => {
  const active = new Set<number>()
  const badges = new Map<number, { text: string; kind: 'wave' | 'idle' | 'sync' | 'bad' }[]>()
  const push = (ln: number, text: string, kind: 'wave' | 'idle' | 'sync' | 'bad') => {
    const list = badges.get(ln) ?? []
    list.push({ text, kind })
    badges.set(ln, list)
  }

  if (viewMode.value === 'beat') {
    const st = activeStep.value
    const det = liveInsp.value?.blocks[0] ?? null
    if (!st || !det) return { active, barrier: null as number | null, race: false, badges }
    for (const ln of st.lines ?? [st.group.line]) active.add(ln)

    const isBar = det.phaseKind === 'barrier-wait' || det.phaseKind === 'barrier-release'
    const barLn = isBar ? (det.gate.line ?? st.group.line) : null
    const hasRace = det.pairs.some((p) => !p.preview && p.early)

    const primaryLn = st.group.line
    if (isBar && barLn !== null) {
      push(barLn, det.gate.state === 'waiting' ? `‖ ${det.gate.arrived}/${det.gate.total} 等待` : `✓ ${det.gate.arrived}/${det.gate.total} 到齐放行`, 'sync')
    } else {
      for (const sq of det.squads) {
        if (!sq.threads || sq.line !== primaryLn) continue
        push(primaryLn, `小队${sq.wave}:${sq.activeCount}/${sq.threads}`, sq.activeCount === 0 ? 'idle' : 'wave')
      }
      if (det.prevStride !== null) {
        push(primaryLn, `s: ${det.prevStride}→${det.stride}`, 'wave')
      } else if (det.loopCheck) {
        push(primaryLn, `s=${det.loopCheck.sVal} ${det.loopCheck.passed ? '✓真' : '✗假'}`, det.loopCheck.passed ? 'sync' : 'idle')
      } else if (hasRace) {
        push(primaryLn, '! 取早了', 'bad')
      }
    }
    return { active, barrier: barLn, race: hasRace, badges }
  }

  const ep = curEpoch.value
  if (!ep) return { active, barrier: null as number | null, race: false, badges }
  for (const c of ep.cells) {
    if (!c.present) continue
    for (const st of c.subSteps) active.add(st.line)
    const nonBar = c.subSteps.filter((s) => s.kind !== 'barrier')
    const keyStep = c.workActive === 0
      ? nonBar[nonBar.length - 1]
      : ([...nonBar].reverse().find((s) => s.kind === 'stmt') ?? nonBar[nonBar.length - 1])
    if (keyStep) push(keyStep.line, `小队${c.wave}:${c.workActive}`, c.workActive === 0 ? 'idle' : 'wave')
  }
  const barrier = ep.barrier?.line ?? null
  if (barrier !== null) {
    active.add(barrier)
    push(barrier, `‖ ${ep.barrier!.total}/${ep.barrier!.total} 到齐`, 'sync')
  }
  return { active, barrier, race: Boolean(ep.raceNote), badges }
})

const showReadout = computed(() => {
  if (!result.value) return false
  if (viewMode.value === 'beat') {
    const det = liveInsp.value?.blocks[0]
    return beatIndex.value < 0 || beatIndex.value >= totalBeats.value - 1 || Boolean(det?.pairs.some((p) => !p.preview && p.early))
  }
  return epoch.value < 0 || epoch.value >= epochs.value.length - 1 || Boolean(curEpoch.value?.raceNote)
})
const readout = computed(() => (showReadout.value && result.value ? labText(result.value) : ''))
const wrong = computed(() => (result.value?.arrays.out?.[0] ?? LAB_TOTAL) !== LAB_TOTAL)
</script>

<template>
  <section class="tl" :aria-labelledby="titleId">
    <header class="tl__head">
      <span class="tl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tl__title">单步细看：树搬上货架与同步闸门</strong>
      <span class="tl__tag">模拟</span>
    </header>
    <p class="tl__rules">派 1 组 {{ LAB_LAUNCH.block }} 个线程，排成两支并行小队：线程 0～{{ WAVE - 1 }} 是小队 0（管货架左半区），{{ WAVE }}～{{ 2 * WAVE - 1 }} 是小队 1（管货架右半区）。点「下一拍」逐行看条件筛人、配对相加与同步闸门。</p>

    <div class="tl__knobs">
      <Knob label="每一轮之后" :code="lang === 'hip' ? '__syncthreads()' : 'syncthreads()'" :options="WAIT_OPTIONS" v-model="wait" />

      <div class="tl__granularity" role="group" aria-label="调试观察模式">
        <button type="button" class="tl__mode-btn" :aria-pressed="viewMode === 'beat'" @click="stopAuto(); viewMode = 'beat'">逐拍细看每行</button>
        <button type="button" class="tl__mode-btn" :aria-pressed="viewMode === 'epoch'" @click="stopAuto(); viewMode = 'epoch'">按轮总览</button>
      </div>
    </div>

    <div class="tl__code" data-hg-theme="dark" role="group" :aria-label="`${fileName} 的代码`">
      <p class="tl__file">
        <span>{{ fileName }}</span>
        <span class="tl__file-launch">{{ launchText }}</span>
      </p>
      <div class="tl__listing" translate="no">
        <div class="tl__lines">
          <div
            v-for="row in lines"
            :key="row.n"
            class="tl__line"
            :class="{
              'is-wait': lineInfo.barrier === row.n,
              'is-race': lineInfo.race && lineInfo.active.has(row.n) && lineInfo.barrier !== row.n,
              'is-current': lineInfo.active.has(row.n) && lineInfo.barrier !== row.n,
            }"
          >
            <span class="tl__ln" aria-hidden="true">{{ row.n }}</span>
            <span class="tl__lc"><span
              v-for="(seg, k) in row.segs"
              :key="k"
              :class="seg.tone ? `is-${seg.tone}` : undefined"
            >{{ seg.text }}</span></span>
            <span v-if="lineInfo.badges.get(row.n)?.length" class="tl__chips" aria-hidden="true">
              <span
                v-for="(b, idx) in lineInfo.badges.get(row.n)"
                :key="idx"
                class="tl__chip"
                :class="`is-${b.kind}`"
              >{{ b.text }}</span>
            </span>
          </div>
        </div>
      </div>
    </div>

    <!-- 逐拍调试控制栏 -->
    <div v-if="viewMode === 'beat' && totalBeats > 0" class="tl__stepper" role="group" aria-label="逐拍单步控制器">
      <div class="tl__step-btns">
        <button type="button" class="tl__btn is-primary" :aria-pressed="autoPlaying" @click="toggleAuto">
          {{ autoPlaying ? '暂停连播' : '自动连播' }}
        </button>
        <button type="button" class="tl__btn" :disabled="beatIndex === 0" @click="jumpBeat(0)">从第 1 拍</button>
        <button type="button" class="tl__btn" :disabled="beatIndex === 0" @click="stepBy(-1)">← 上一拍</button>
        <button type="button" class="tl__btn" :disabled="beatIndex >= totalBeats - 1 && beatIndex >= 0" @click="stepBy(1)">下一拍 →</button>
        <button type="button" class="tl__btn" :aria-pressed="beatIndex < 0" @click="jumpBeat(-1)">看终态</button>
      </div>

      <div class="tl__step-opts">
        <div class="tl__seg" role="group" aria-label="自动连播速度">
          <button type="button" class="tl__seg-btn" :aria-pressed="playSpeed === 'slow'" @click="playSpeed = 'slow'">慢</button>
          <button type="button" class="tl__seg-btn" :aria-pressed="playSpeed === 'normal'" @click="playSpeed = 'normal'">标准</button>
          <button type="button" class="tl__seg-btn" :aria-pressed="playSpeed === 'fast'" @click="playSpeed = 'fast'">快</button>
        </div>
        <div class="tl__seg" role="group" aria-label="小队推进方式">
          <button type="button" class="tl__seg-btn" :aria-pressed="beatFlow === 'parallel'" @click="setFlow('parallel')">并行齐步</button>
          <button type="button" class="tl__seg-btn" :aria-pressed="beatFlow === 'serial'" @click="setFlow('serial')">逐小队</button>
        </div>
      </div>
    </div>

    <p v-if="problem" class="tl__problem" role="alert">{{ problem }}</p>

    <TreeBoard
      v-model:epoch="epoch"
      :result="result"
      :launch="LAB_LAUNCH"
      :args="LAB_ARGS"
      :expected="LAB_TOTAL"
      :source="source"
      :step="activeStep"
      :step-list="viewMode === 'beat' ? stepList : null"
      :jump-step="viewMode === 'beat' ? jumpBeat : null"
      :swimlane="viewMode === 'epoch'"
      empty-text="模拟器准备中……"
    />

    <p v-if="readout" class="tl__readout" :class="{ 'is-wrong': wrong }"><RichText :text="readout" /></p>
    <p v-if="readout && wrong" class="tl__note">模拟器为了稳定复现问题，在缺少同步时让小队 0 先走到底；真卡上两支小队同时交错往前跑，谁快谁慢每次都可能不同，只要没同步就随时会取早。</p>
  </section>
</template>

<style scoped>
.tl {
  display: flex;
  flex-direction: column;
  gap: 14px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.tl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tl__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.tl__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px 20px;
  padding: 12px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tl__granularity {
  display: inline-flex;
  padding: 3px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  gap: 2px;
}

.tl__mode-btn {
  min-height: 30px;
  padding: 0 11px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-tag);
  background: transparent;
  color: var(--hg-ink-2);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.tl__mode-btn[aria-pressed='true'] {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
}

.tl__code {
  min-width: 0;
  overflow: hidden;
  border: var(--hg-border-width) solid var(--hg-code-dot);
  border-radius: 12px;
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.tl__file {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin: 0;
  padding: 8px 14px;
  border-bottom: var(--hg-border-width) solid var(--hg-code-dot);
  color: var(--hg-code-file);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
}

.tl__file-launch {
  color: var(--hg-code-safe);
}

.tl__listing {
  overflow-x: auto;
  padding: 8px 0;
}

.tl__lines {
  min-width: max-content;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  line-height: 1.75;
}

.tl__line {
  position: relative;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 0 14px 0 0;
  border-left: 2px solid transparent;
}

.tl__line.is-current {
  border-left-color: var(--hg-code-highlight);
  background: color-mix(in srgb, var(--hg-code-highlight) 13%, transparent);
}

.tl__line.is-wait {
  border-left-color: var(--hg-code-safe);
  background: color-mix(in srgb, var(--hg-code-safe) 15%, transparent);
}

.tl__line.is-race {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 18%, transparent);
}

.tl__line.is-current .tl__ln::before,
.tl__line.is-wait .tl__ln::before {
  content: '▶';
  position: absolute;
  left: 3px;
  font-size: 9px;
  color: var(--hg-code-highlight);
}

.tl__line.is-wait .tl__ln::before {
  color: var(--hg-code-safe);
}

.tl__ln {
  width: 34px;
  padding-right: 4px;
  color: var(--hg-code-line-number);
  font-size: 11.5px;
  text-align: right;
  user-select: none;
}

.tl__lc {
  white-space: pre;
  flex: 1;
}

.tl__lc .is-keyword {
  color: var(--hg-code-keyword);
}

.tl__lc .is-comment {
  color: var(--hg-code-file);
}

.tl__chips {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: auto;
}

.tl__chip {
  padding: 0 6px;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-group-0) 45%, transparent);
  border-radius: var(--hg-radius-pill);
  background: color-mix(in srgb, var(--hg-group-0) 18%, transparent);
  color: var(--hg-sky-ink);
  font-size: 10.5px;
  font-weight: 700;
  line-height: 1.5;
}

.tl__chip.is-idle {
  border-style: dashed;
  border-color: var(--hg-code-line-number);
  background: transparent;
  color: var(--hg-code-file);
}

.tl__chip.is-sync {
  border-color: color-mix(in srgb, var(--hg-code-safe) 50%, transparent);
  background: color-mix(in srgb, var(--hg-code-safe) 18%, transparent);
  color: var(--hg-code-safe);
}

.tl__chip.is-bad {
  border-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 24%, transparent);
  color: #FCA5A5;
}

/* ── 逐拍单步条 ── */
.tl__stepper {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tl__step-btns {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.tl__btn {
  min-height: 34px;
  padding: 0 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.tl__btn.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.tl__btn[aria-pressed='true']:not(.is-primary) {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tl__btn:not(:disabled):hover {
  border-color: var(--hg-accent);
}

.tl__btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.tl__step-opts {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.tl__seg {
  display: inline-flex;
  padding: 2px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  gap: 2px;
}

.tl__seg-btn {
  min-height: 28px;
  padding: 0 9px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-tag);
  background: transparent;
  color: var(--hg-ink-2);
  font: inherit;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.tl__seg-btn[aria-pressed='true'] {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
}

.tl__problem {
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-error);
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 14px;
}

.tl__readout {
  margin: 0;
  padding: 10px 14px;
  border: var(--hg-border-width) solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-size: 14px;
  font-weight: 600;
}

.tl__readout.is-wrong {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.tl__note {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

@media (max-width: 640px) {
  .tl {
    padding: 16px;
  }
}
</style>

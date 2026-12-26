<script setup lang="ts">
/**
 * 并排小队泳道 + 横向同步闸门视图（供 1-9、1-10 等涉及多 wave 协作与 __syncthreads() 的场景共用）。
 *
 * - 同一同步段（TimelineEpoch）内，本 block 的所有 wave 左右并排同时推进；
 * - 遇到 __syncthreads() 画成横跨整个 block 的同步闸门：先到的小队显示 1/W 等待，到齐后变青色 W/W 放行；
 * - 删掉同步引发数据竞争时，显示红色缺失闸门与小队 0 独自抢跑的错位轨迹；
 * - 可展开「本段内部逐行锁步」，看清过闸门后各支小队一起执行 s = s * 2 等语句。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useProgress } from '@course/useProgress.ts'
import type { TimelineEpoch } from './wave-view/swimlane.ts'

const props = withDefaults(defineProps<{
  epochs: readonly TimelineEpoch[]
  /** 当前所在的同步段下标；-1 表示看跑完的整段 */
  modelValue: number
  block: number
  blockDim: number
  waveSize?: number
  controls?: boolean
  subSteps?: boolean
}>(), {
  waveSize: 32,
  controls: true,
  subSteps: true,
})

const emit = defineEmits<{
  'update:modelValue': [value: number]
}>()

const progress = useProgress()
const root = ref<HTMLElement | null>(null)
const bodyBox = ref<HTMLElement | null>(null)

const animProgress = ref(1)
const playing = ref(false)
const showSub = ref(false)
let rafId: number | null = null
let playTimer: ReturnType<typeof setTimeout> | null = null
let observer: IntersectionObserver | null = null

const wavesCount = computed(() => Math.max(1, Math.ceil(props.blockDim / props.waveSize)))
const isWhole = computed(() => props.modelValue < 0)
const curIdx = computed(() => (props.modelValue >= 0 && props.modelValue < props.epochs.length ? props.modelValue : -1))
const curEpoch = computed<TimelineEpoch | null>(() => (curIdx.value >= 0 ? props.epochs[curIdx.value] ?? null : null))

const groupStyle = computed(() => ({
  '--blk': `var(--hg-group-${props.block % 6})`,
  '--blk-soft': `var(--hg-group-${props.block % 6}-soft)`,
  '--waves': String(wavesCount.value),
}))

function reducedMotion(): boolean {
  if (progress.state.prefs.reducedMotion || progress.state.prefs.plain) return true
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

function stopAnim() {
  if (rafId !== null) cancelAnimationFrame(rafId)
  rafId = null
  if (playTimer !== null) clearTimeout(playTimer)
  playTimer = null
  playing.value = false
}

function scrollRowIntoView() {
  nextTick(() => {
    const box = bodyBox.value
    const row = box?.querySelector<HTMLElement>('.psl__row.is-current')
    if (!box || !row) return
    const bRect = box.getBoundingClientRect()
    const rRect = row.getBoundingClientRect()
    if (rRect.top < bRect.top + 12 || rRect.bottom > bRect.bottom - 16) {
      row.scrollIntoView({ block: 'nearest', behavior: reducedMotion() ? 'auto' : 'smooth' })
    }
  })
}

function runEpochAnim(onDone?: () => void) {
  if (rafId !== null) cancelAnimationFrame(rafId)
  if (reducedMotion()) {
    animProgress.value = 1
    onDone?.()
    return
  }
  const duration = 1280
  const start = performance.now()
  animProgress.value = 0.04

  const tick = (now: number) => {
    const p = Math.min(1, (now - start) / duration)
    animProgress.value = p
    if (p < 1) {
      rafId = requestAnimationFrame(tick)
    } else {
      rafId = null
      onDone?.()
    }
  }
  rafId = requestAnimationFrame(tick)
}

function jumpTo(idx: number, animate = true) {
  stopAnim()
  if (idx < 0 || !props.epochs.length) {
    animProgress.value = 1
    emit('update:modelValue', -1)
    return
  }
  const clamped = Math.max(0, Math.min(idx, props.epochs.length - 1))
  emit('update:modelValue', clamped)
  if (animate) runEpochAnim()
  else animProgress.value = 1
  scrollRowIntoView()
}

function togglePlay() {
  if (playing.value) {
    stopAnim()
    animProgress.value = 1
    return
  }
  if (!props.epochs.length) return
  stopAnim()
  playing.value = true
  const startIdx = curIdx.value < 0 || curIdx.value >= props.epochs.length - 1 ? 0 : curIdx.value
  emit('update:modelValue', startIdx)

  const stepBeat = (idx: number) => {
    if (!playing.value) return
    scrollRowIntoView()
    runEpochAnim(() => {
      if (!playing.value) return
      if (idx + 1 < props.epochs.length) {
        playTimer = setTimeout(() => {
          if (!playing.value) return
          const next = idx + 1
          emit('update:modelValue', next)
          stepBeat(next)
        }, 340)
      } else {
        playing.value = false
      }
    })
  }
  stepBeat(startIdx)
}

function runnerWidth(epIdx: number, waveIdx: number, kind: TimelineEpoch['kind']): string {
  if (isWhole.value || epIdx < curIdx.value) return '100%'
  if (epIdx > curIdx.value) return '0%'
  const p = animProgress.value
  const target = kind === 'parallel' && wavesCount.value > 1 ? (waveIdx === 0 ? 0.34 : 0.85) : 0.80
  return `${Math.round(Math.min(1, p / target) * 100)}%`
}

function gateState(ep: TimelineEpoch, epIdx: number): { cls: string; text: string } {
  if (!ep.barrier) return { cls: '', text: '' }
  const total = ep.barrier.total
  const line = ep.barrier.line
  if (isWhole.value || epIdx < curIdx.value || (epIdx === curIdx.value && animProgress.value >= 0.85)) {
    return {
      cls: 'is-released',
      text: `✓ 第 ${line} 行同步闸门：慢的小队也赶到了（${total}/${total} 到齐），闸门打开放行下一段！`,
    }
  }
  if (epIdx === curIdx.value && total > 1 && animProgress.value >= 0.34) {
    const slowPct = Math.min(99, Math.round((animProgress.value / 0.85) * 100))
    return {
      cls: 'is-waiting',
      text: `‖ 第 ${line} 行闸门拦人等待（1/${total}）：小队 0 做得快已先到干等，小队 1 做得慢正在追赶（${slowPct}%）……`,
    }
  }
  return {
    cls: '',
    text: `‖ 第 ${line} 行 __syncthreads() · 须等本组 ${total}/${total} 支小队全部到齐`,
  }
}

function onKey(e: KeyboardEvent) {
  if (!props.controls || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || !props.epochs.length) return
  if ((e.target as HTMLElement)?.closest('button, input, select')) {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return
  }
  if (e.key === 'ArrowRight') {
    e.preventDefault()
    jumpTo(isWhole.value ? 0 : Math.min(curIdx.value + 1, props.epochs.length - 1), true)
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault()
    jumpTo(isWhole.value ? props.epochs.length - 1 : Math.max(0, curIdx.value - 1), false)
  } else if (e.key === 'Home') {
    e.preventDefault()
    jumpTo(0, false)
  } else if (e.key === 'End') {
    e.preventDefault()
    jumpTo(-1, false)
  }
}

watch(() => props.epochs, () => {
  stopAnim()
  animProgress.value = 1
})

watch(() => props.modelValue, () => {
  if (!playing.value) scrollRowIntoView()
})

const onVisibility = () => {
  if (document.hidden) stopAnim()
}

onMounted(() => {
  document.addEventListener('visibilitychange', onVisibility)
  if (typeof IntersectionObserver !== 'undefined' && root.value) {
    observer = new IntersectionObserver((entries) => {
      if (entries.every((e) => !e.isIntersecting)) stopAnim()
    })
    observer.observe(root.value)
  }
})

onBeforeUnmount(() => {
  stopAnim()
  document.removeEventListener('visibilitychange', onVisibility)
  observer?.disconnect()
})
</script>

<template>
  <div ref="root" class="psl" :style="groupStyle" @keydown="onKey">
    <div v-if="controls && epochs.length" class="psl__player">
      <div class="psl__bar">
        <div class="psl__btns" role="group" aria-label="按同步段并排播放">
          <button type="button" class="psl__btn is-primary" @click="togglePlay">
            {{ playing ? '暂停' : '自动播放并行段' }}
          </button>
          <button type="button" class="psl__btn" :disabled="!isWhole && curIdx <= 0" @click="jumpTo(0, false)">从头</button>
          <button type="button" class="psl__btn" :disabled="!isWhole && curIdx <= 0" @click="jumpTo(isWhole ? epochs.length - 1 : curIdx - 1, false)">← 上一段</button>
          <button type="button" class="psl__btn" :disabled="!isWhole && curIdx >= epochs.length - 1" @click="jumpTo(isWhole ? 0 : curIdx + 1, true)">下一段（齐步）→</button>
          <button type="button" class="psl__btn" :aria-pressed="isWhole" @click="jumpTo(-1, false)">看全貌</button>
        </div>

        <div class="psl__track" role="group" aria-label="同步段进度条">
          <template v-for="(ep, idx) in epochs" :key="ep.index">
            <button
              type="button"
              class="psl__pill"
              :class="{
                'is-current': !isWhole && idx === curIdx,
                'is-past': isWhole || idx < curIdx,
                'is-race': Boolean(ep.raceNote),
              }"
              @click="jumpTo(idx, true)"
            >{{ ep.shortLabel }}</button>
            <span
              v-if="ep.barrier"
              class="psl__gate-dot"
              :class="{ 'is-passed': isWhole || idx < curIdx || (idx === curIdx && animProgress >= 0.85) }"
              :title="`第 ${ep.barrier.line} 行同步闸门`"
            >‖</span>
            <span v-else-if="epochs[idx + 1]?.missingSyncBefore" class="psl__gate-dot is-broken" title="此处缺少同步">✕</span>
          </template>
        </div>
      </div>

      <p v-if="curEpoch" class="psl__narrator" :class="{ 'is-race': Boolean(curEpoch.raceNote) }" role="status" aria-live="polite">
        <span><strong>{{ curEpoch.title }}：</strong>{{ curEpoch.narration }}</span>
        <span class="psl__badge">{{ curEpoch.kind === 'parallel' ? `同步段 ${curIdx + 1}/${epochs.length}` : '缺少同步 · 抢跑' }}</span>
      </p>
      <p v-else class="psl__narrator" role="status">
        <span><strong>整段全貌：</strong>一共 {{ epochs.length }} 段。点任意一段或「自动播放并行段」，看同组小队怎样并排推进、在同步闸门等齐放行。</span>
        <span class="psl__badge">全部完成</span>
      </p>
    </div>

    <div v-if="epochs.length" class="psl__board">
      <div class="psl__head">
        <span class="psl__time-tag">时间 ↓</span>
        <div class="psl__col-hdrs">
          <div v-for="w in wavesCount" :key="w - 1" class="psl__col-hdr">
            <span class="psl__col-name">
              <span class="psl__dot" />
              <span>小队 {{ w - 1 }}</span>
            </span>
            <span class="psl__col-range">t = {{ (w - 1) * waveSize }}–{{ Math.min(blockDim - 1, w * waveSize - 1) }}</span>
          </div>
        </div>
      </div>

      <div ref="bodyBox" class="psl__body">
        <div v-for="(ep, idx) in epochs" :key="ep.index" class="psl__epoch">
          <div v-if="ep.missingSyncBefore" class="psl__gate is-broken">
            <span class="psl__gate-tag">缺失同步</span>
            <div class="psl__gate-bar">✕ 此处未写 __syncthreads()：没有同步闸门拦住，小队 0 不等小队 1 直接独自往下冲！</div>
          </div>

          <div
            class="psl__row"
            :class="{
              'is-current': !isWhole && idx === curIdx,
              'is-past': isWhole || idx < curIdx,
              'is-future': !isWhole && idx > curIdx,
              'is-race': Boolean(ep.raceNote),
            }"
            @click="jumpTo(idx, true)"
          >
            <div class="psl__row-label">
              <span class="psl__row-tag">{{ ep.shortLabel }}</span>
              <span class="psl__row-sub">{{ ep.kind === 'parallel' ? (wavesCount > 1 ? '并排同行' : '整队锁步') : '脱节抢跑' }}</span>
            </div>

            <div class="psl__waves">
              <div
                v-for="(c, w) in ep.cells"
                :key="w"
                class="psl__card"
                :class="c.present ? 'is-present' : 'is-ghost'"
              >
                <div class="psl__card-top">
                  <span class="psl__card-title">{{ c.headline }}</span>
                  <span class="psl__card-count" :class="{ 'is-zero': !c.present || c.workActive === 0 }">
                    {{ c.present ? `${c.workActive}/${waveSize}` : '未同步' }}
                  </span>
                </div>
                <div v-if="c.present" class="psl__lanes" aria-hidden="true">
                  <span
                    v-for="l in waveSize"
                    :key="l"
                    class="psl__lane"
                    :class="l - 1 >= c.threads ? 'is-empty' : (c.workMask[l - 1] === '1' ? 'is-on' : '')"
                  />
                </div>
                <p class="psl__card-detail">{{ c.present ? c.detail : (c.ghostNote || c.detail) }}</p>
                <div v-if="c.present" class="psl__runner" aria-hidden="true">
                  <div class="psl__runner-fill" :style="{ width: runnerWidth(idx, w, ep.kind) }" />
                </div>
              </div>
            </div>
          </div>

          <p v-if="ep.raceNote && (isWhole || idx <= curIdx)" class="psl__race-alert">! {{ ep.raceNote }}</p>

          <div v-if="ep.barrier" class="psl__gate" :class="gateState(ep, idx).cls">
            <span class="psl__gate-tag">同步闸门</span>
            <div class="psl__gate-bar">{{ gateState(ep, idx).text }}</div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="subSteps && curEpoch" class="psl__sub">
      <button type="button" class="psl__sub-toggle" :aria-expanded="showSub" @click="showSub = !showSub">
        <span>细看本段内部各支小队的逐行锁步轨迹</span>
        <span class="psl__sub-arrow">{{ showSub ? '收起 ▴' : '展开 ▾' }}</span>
      </button>
      <div v-if="showSub" class="psl__sub-cols">
        <div v-for="cell in curEpoch.cells" :key="cell.wave" class="psl__sub-col">
          <p class="psl__sub-hdr">小队 {{ cell.wave }}（t = {{ cell.firstThread }}–{{ cell.lastThread }}）</p>
          <template v-if="cell.present">
            <div
              v-for="(st, k) in cell.subSteps"
              :key="k"
              class="psl__sub-item"
              :class="{ 'is-barrier': st.kind === 'barrier' }"
            >
              <span class="psl__sub-ln">L{{ st.line }}</span>
              <span>{{ st.summary }}</span>
            </div>
          </template>
          <p v-else class="psl__sub-ghost">{{ cell.ghostNote || '本段未执行' }}</p>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.psl {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}

.psl__player {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.psl__bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.psl__btns {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.psl__btn {
  min-height: 34px;
  padding: 0 11px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: border-color var(--motion-fast) var(--motion-ease-out);
}

.psl__btn.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.psl__btn[aria-pressed='true'] {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.psl__btn:not(:disabled):hover {
  border-color: var(--hg-accent);
}

.psl__btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.psl__track {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 3px;
}

.psl__pill {
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}

.psl__pill.is-past {
  border-color: color-mix(in srgb, var(--hg-accent) 45%, var(--hg-border));
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.psl__pill.is-current {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.psl__pill.is-race {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.psl__gate-dot {
  padding: 0 1px;
  color: var(--hg-idle);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
  user-select: none;
}

.psl__gate-dot.is-passed {
  color: var(--hg-accent);
}

.psl__gate-dot.is-broken {
  color: var(--hg-error);
}

.psl__narrator {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-size: 13px;
  line-height: 1.55;
}

.psl__narrator.is-race {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.psl__badge {
  flex-shrink: 0;
  padding: 1px 8px;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-accent) 40%, var(--hg-border));
  border-radius: var(--hg-radius-pill);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.psl__narrator.is-race .psl__badge {
  border-color: var(--hg-error);
  background: var(--hg-surface);
  color: var(--hg-error-ink);
}

.psl__board {
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 12px;
  background: var(--hg-surface);
  overflow: hidden;
}

.psl__head {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr);
  gap: 10px;
  align-items: center;
  padding: 8px 12px;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  background: var(--hg-surface-2);
}

.psl__time-tag {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.psl__col-hdrs {
  display: grid;
  grid-template-columns: repeat(var(--waves, 2), minmax(0, 1fr));
  gap: 12px;
}

.psl__col-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 4px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

.psl__col-name {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 700;
}

.psl__dot {
  width: 8px;
  height: 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--blk);
  flex-shrink: 0;
}

.psl__col-range {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.psl__body {
  max-height: 410px;
  overflow-y: auto;
  padding: 10px 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.psl__epoch {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.psl__row {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr);
  gap: 10px;
  align-items: stretch;
  padding: 7px;
  border: var(--hg-border-width) solid transparent;
  border-radius: 10px;
  cursor: pointer;
  transition: background-color var(--motion-fast) var(--motion-ease-out);
}

.psl__row:hover {
  background: var(--hg-surface-2);
}

.psl__row.is-current {
  border-color: var(--blk);
  background: color-mix(in srgb, var(--blk-soft) 50%, var(--hg-surface));
}

.psl__row.is-future {
  opacity: 0.45;
}

.psl__row.is-race.is-current,
.psl__row.is-race.is-past {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.psl__row-label {
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 2px;
}

.psl__row-tag {
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.psl__row-sub {
  color: var(--hg-ink-3);
  font-size: 11px;
}

.psl__waves {
  display: grid;
  grid-template-columns: repeat(var(--waves, 2), minmax(0, 1fr));
  gap: 12px;
}

.psl__card {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: 8px;
  background: var(--hg-surface);
}

.psl__row.is-current .psl__card.is-present {
  border-color: var(--blk);
}

.psl__card.is-ghost {
  border-style: dashed;
  background: transparent;
  justify-content: center;
  color: var(--hg-ink-3);
}

.psl__card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.psl__card-title {
  font-size: 12.5px;
  font-weight: 700;
}

.psl__card.is-ghost .psl__card-title {
  color: var(--hg-ink-3);
  font-weight: 600;
}

.psl__card-count {
  padding: 1px 6px;
  border-radius: var(--hg-radius-pill);
  background: var(--blk-soft);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.psl__card-count.is-zero {
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
}

.psl__lanes {
  display: grid;
  grid-template-columns: repeat(32, minmax(0, 1fr));
  gap: 1.5px;
  height: 9px;
  padding: 1px;
  border-radius: 3px;
  background: var(--hg-surface-2);
}

.psl__lane {
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: 1.5px;
}

.psl__lane.is-on {
  border: 0;
  background: var(--blk);
}

.psl__lane.is-empty {
  border: 0;
  background: repeating-linear-gradient(45deg, transparent 0 2px, var(--hg-border) 2px 3px);
}

.psl__card-detail {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 11.5px;
  line-height: 1.4;
}

.psl__runner {
  height: 3px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.psl__runner-fill {
  height: 100%;
  border-radius: var(--hg-radius-pill);
  background: var(--blk);
  transition: width 60ms linear;
}

.psl__gate {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr);
  gap: 10px;
  align-items: center;
  padding: 0 7px;
}

.psl__gate-tag {
  padding-right: 4px;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  text-align: right;
}

.psl__gate-bar {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 3px 10px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 600;
  text-align: center;
}

.psl__gate.is-waiting .psl__gate-bar {
  border-style: solid;
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.psl__gate.is-released .psl__gate-bar {
  border-style: solid;
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.psl__gate.is-broken .psl__gate-bar {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.psl__race-alert {
  margin: 0 7px 2px 78px;
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-error);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 12px;
  font-weight: 600;
}

.psl__sub {
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  padding: 8px 12px;
}

.psl__sub-toggle {
  display: flex;
  width: 100%;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 0;
  border: 0;
  background: transparent;
  color: var(--hg-ink-2);
  font: inherit;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
}

.psl__sub-arrow {
  flex-shrink: 0;
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.psl__sub-cols {
  display: grid;
  grid-template-columns: repeat(var(--waves, 2), minmax(0, 1fr));
  gap: 10px;
  margin-top: 8px;
  padding-top: 8px;
  border-top: var(--hg-border-width) solid var(--hg-border);
}

.psl__sub-col {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.psl__sub-hdr {
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.psl__sub-item {
  display: flex;
  align-items: baseline;
  gap: 6px;
  padding: 3px 6px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  font-size: 11.5px;
}

.psl__sub-item.is-barrier {
  border-color: color-mix(in srgb, var(--hg-accent) 45%, var(--hg-border));
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.psl__sub-ln {
  flex-shrink: 0;
  font-family: var(--hg-font-mono);
  font-weight: 700;
}

.psl__sub-ghost {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 11.5px;
}

@media (max-width: 680px) {
  .psl__head,
  .psl__row,
  .psl__gate {
    grid-template-columns: 1fr;
  }

  .psl__gate-tag {
    display: none;
  }

  .psl__col-hdrs,
  .psl__waves,
  .psl__sub-cols {
    grid-template-columns: 1fr;
    gap: 8px;
  }

  .psl__race-alert {
    margin-left: 7px;
  }
}
</style>

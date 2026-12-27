<script setup lang="ts">
/**
 * 1-9 的货架与并行泳道板（两段实验台和挑战沙盒共用）。
 *
 * - 64 格 LDS 拆成「左半区 s[0..31]（小队 0 管辖）｜ 右半区 s[32..63]（小队 1 管辖）」，
 *   上方叠一层 SVG 跨半区取数弧线：同步时两队过完闸门交叉取对面，未同步时红色虚线标出小队 0 提前取走空右半区；
 * - 下方紧接并排小队泳道（ParallelSwimlane），两列与货架左右半区对齐；
 * - 多组启动（如挑战的 2 组 × 64 线程）时，标明组间无同步、各自独立货架。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import ParallelSwimlane from '@kit/ParallelSwimlane.vue'
import type { Launch, SandboxStep } from '@kit/sandbox/run.ts'
import { buildBlockTimeline, type TimelineEpoch } from '@kit/wave-view/swimlane.ts'
import RichText from '@kit/RichText.vue'
import type { RunResult } from '@sim/lockstep.ts'
import { SHELF, WAVE, shelfBoard, spanText } from '../challenge.ts'

const props = withDefaults(defineProps<{
  result: RunResult | null
  launch: Launch
  source?: string | null
  /** 沙盒并行单步传进来的拍状态 */
  step?: SandboxStep | null
  /** 外部（如 ShelfLab）受控的同步段下标；不传则内部自己维护 */
  epoch?: number | null
  swimlane?: boolean
  swimlaneControls?: boolean
  emptyText?: string
}>(), {
  source: null,
  step: null,
  epoch: null,
  swimlane: true,
  swimlaneControls: true,
  emptyText: '还没运行。',
})

const emit = defineEmits<{
  'update:epoch': [value: number]
}>()

const root = ref<HTMLElement | null>(null)
const picked = ref(0)
const innerEpoch = ref(-1)
let resizeObs: ResizeObserver | null = null

const many = computed(() => props.launch.grid > 1)
const wide = computed(() => (props.launch.grid * props.launch.block) > 99)
const wavesInBlock = computed(() => Math.max(1, Math.ceil(props.launch.block / (props.result?.wave ?? WAVE))))

const timelines = computed<TimelineEpoch[][]>(() => {
  const r = props.result
  if (!r || !r.ok) return []
  return Array.from({ length: props.launch.grid }, (_, b) =>
    buildBlockTimeline(r, props.launch, b, { source: props.source ?? '', shelfSize: SHELF, mode: 'flip' }),
  )
})

const shown = computed(() => {
  if (props.step && !props.step.groups) return Math.min(props.step.group.block, props.launch.grid - 1)
  return Math.min(picked.value, Math.max(0, props.launch.grid - 1))
})

const curEpochs = computed(() => timelines.value[shown.value] ?? [])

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
  if (props.step) {
    const gs = props.step.groups ? props.step.groups.filter((g) => g.block === shown.value) : [props.step.group]
    const g = gs[0]
    if (!g) return null
    const r = props.result
    if (!r) return null
    const hasLdsLoad = r.events.slice(g.from, g.to).some((e) => e.op === 'load' && e.space === 'lds')
    if (!hasLdsLoad) return null
    return curEpochs.value.find((ep) => g.from >= ep.from && g.to <= ep.to) ?? null
  }
  const idx = effectiveEpoch.value
  return idx >= 0 && idx < curEpochs.value.length ? curEpochs.value[idx] ?? null : null
})

const stepGateBanner = computed<{ tone: 'wait' | 'ok' | 'info'; text: string } | null>(() => {
  const s = props.step
  const r = props.result
  if (!s || !r) return null
  const gs = (s.groups ?? [s.group]).filter((g) => g.block === shown.value)
  if (!gs.length) return { tone: 'info', text: `当前拍未轮到 block ${shown.value}（切到「并行齐步」可看所有车间同时走）。` }
  const isBar = gs.some((g) => r.events.slice(g.from, g.to).some((e) => e.op === 'barrier'))
  if (isBar) {
    if (gs.length < wavesInBlock.value) {
      return {
        tone: 'wait',
        text: `‖ 第 ${gs[0].line} 行 __syncthreads() 拦截等待 (${gs.length}/${wavesInBlock.value})：小队 ${gs[0].wave} 已停在闸门前，等本组另一支小队把数放上货架才放行！`,
      }
    }
    return {
      tone: 'ok',
      text: `✓ 第 ${gs[0].line} 行 __syncthreads() 同步放行 (${wavesInBlock.value}/${wavesInBlock.value})：本组所有小队都已把数放上货架，允许交叉取数！`,
    }
  }
  return null
})

const boards = computed(() => {
  const r = props.result
  if (!r) return []
  if (props.step) {
    if (props.step.doneEvents && props.step.nowEvents) {
      const dm = props.step.doneEvents
      const nm = props.step.nowEvents
      const beforeList = r.events.filter((_, i) => dm[i] === 1 && nm[i] === 0)
      const nowList = r.events.filter((_, i) => nm[i] === 1)
      const ordered = [...beforeList, ...nowList]
      return shelfBoard({ ...r, events: ordered }, props.launch, ordered.length, beforeList.length)
    }
    return shelfBoard(r, props.launch, props.step.group.to, props.step.group.from)
  }
  const ep = curEpochObj.value
  if (ep) return shelfBoard(r, props.launch, ep.to, ep.from)
  return shelfBoard(r, props.launch)
})

const board = computed(() => boards.value[shown.value] ?? null)

const halves = computed(() => {
  const slots = board.value?.slots ?? []
  if (!slots.length) return []
  return [
    { squad: 0, title: '左半区 `s[0..31]`（小队 0 放）', slots: slots.slice(0, 32) },
    { squad: 1, title: wavesInBlock.value > 1 ? '右半区 `s[32..63]`（小队 1 放）' : '右半区 `s[32..63]`（本组仅 32 线程，未用）', slots: slots.slice(32, 64) },
  ]
})

const outHalves = computed(() => {
  const out = board.value?.out ?? []
  const res: { label: string; cells: typeof out }[] = []
  for (let k = 0; k < out.length; k += WAVE) {
    const slice = out.slice(k, k + WAVE)
    res.push({ label: `\`out[${slice[0].index}..${slice[slice.length - 1].index}]\`（小队 ${k / WAVE} 写）`, cells: slice })
  }
  return res
})

const shelfStat = computed(() => {
  const b = board.value
  if (!b) return ''
  const filled = b.slots.filter((s) => s.filled).map((s) => s.index)
  const early = b.slots.filter((s) => s.early).map((s) => s.index)
  const put = b.slots.filter((s) => s.put).map((s) => s.index)
  const taken = b.slots.filter((s) => s.taken).map((s) => s.index)
  const parts = [filled.length ? `放好了 ${filled.length} 格（第 ${spanText(filled)} 格）` : '还是空的']
  if (put.length) parts.push(`本段放了第 ${spanText(put)} 格`)
  if (taken.length) parts.push(`本段取了第 ${spanText(taken)} 格`)
  if (early.length) parts.push(`第 ${spanText(early)} 格还没放好就被提前取走`)
  return `${parts.join('；')}。`
})

const outStat = computed(() => {
  const b = board.value
  if (!b) return ''
  const written = b.out.filter((c) => c.state !== 'blank')
  if (!written.length) return '还一格都没存。'
  const wrong = b.out.filter((c) => c.state === 'wrong').map((c) => c.index)
  const now = b.out.filter((c) => c.now).map((c) => c.index)
  const parts = [`存了 ${written.length} 格`, wrong.length ? `${wrong.length} 格不对（${spanText(wrong, (v) => `out[${v}]`)}）` : '全部正确']
  if (now.length) parts.push(`本段存了 ${spanText(now, (v) => `out[${v}]`)}`)
  return `${parts.join('，')}。`
})

const groupStyle = computed(() => ({
  '--blk': `var(--hg-group-${shown.value % 6})`,
  '--blk-soft': `var(--hg-group-${shown.value % 6}-soft)`,
}))

function drawArcs() {
  nextTick(() => {
    const host = root.value
    const stage = host?.querySelector<HTMLElement>('[data-sb-stage]')
    const svg = host?.querySelector<SVGSVGElement>('[data-sb-svg]')
    const ep = curEpochObj.value
    if (!stage || !svg || !ep) {
      if (svg) svg.innerHTML = ''
      return
    }
    const sRect = stage.getBoundingClientRect()
    if (!sRect.width) return

    const allPairs = ep.cells.flatMap((c) => (c.present ? c.pairs : []))
    if (!allPairs.length) {
      svg.innerHTML = ''
      return
    }

    const sample = allPairs.filter((p) => p.thread === 0 || p.thread === 7 || p.thread === 32 || p.thread === 39)
    const list = sample.length ? sample : allPairs.slice(0, 4)

    const centerOf = (idx: number) => {
      const el = stage.querySelector<HTMLElement>(`[data-slot="${idx}"]`)
      if (!el) return null
      const r = el.getBoundingClientRect()
      return {
        x: r.left - sRect.left + r.width / 2,
        top: r.top - sRect.top,
      }
    }

    const hasBad = list.some((p) => p.early || p.unput)
    const defs = `<defs>
      <marker id="sb-ok" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--hg-accent)" />
      </marker>
      <marker id="sb-err" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--hg-error)" />
      </marker>
    </defs>`

    const paths: string[] = []
    for (const p of list) {
      const fromPt = centerOf(p.readIdx)
      const toPt = centerOf(p.writeIdx)
      if (!fromPt || !toPt) continue
      const bad = p.early || p.unput
      const stroke = bad ? 'var(--hg-error)' : 'var(--hg-accent)'
      const marker = bad ? 'url(#sb-err)' : 'url(#sb-ok)'
      const dash = bad ? 'stroke-dasharray="5 3"' : ''
      const midX = (fromPt.x + toPt.x) / 2
      const archY = Math.min(fromPt.top, toPt.top) - 16
      paths.push(`<path d="M ${fromPt.x.toFixed(1)} ${(fromPt.top + 3).toFixed(1)} Q ${midX.toFixed(1)} ${archY.toFixed(1)} ${toPt.x.toFixed(1)} ${(toPt.top + 3).toFixed(1)}" fill="none" stroke="${stroke}" stroke-width="2" ${dash} marker-end="${marker}" opacity="0.9" />`)
    }

    const bg = hasBad ? 'var(--hg-error)' : 'var(--hg-accent-ink)'
    const txt = hasBad ? '! 未同步：小队 0 跨区取到了空的右半区' : '过闸门后：两支小队同时交叉取对面半区'
    const badge = `<g transform="translate(${(sRect.width / 2).toFixed(1)}, 10)">
      <rect x="-132" y="-10" width="264" height="19" rx="9.5" fill="${bg}" />
      <text x="0" y="3.5" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700" font-family="var(--hg-font-mono)">${txt}</text>
    </g>`

    svg.innerHTML = defs + paths.join('') + badge
  })
}

watch(() => props.result, (r) => {
  if (!r || !r.ok) {
    picked.value = 0
    innerEpoch.value = -1
    return
  }
  const all = shelfBoard(r, props.launch)
  picked.value = Math.max(0, all.findIndex((b) => b.wrong > 0))
  const tl = timelines.value[picked.value] ?? []
  const raceIdx = tl.findIndex((ep) => ep.raceNote)
  innerEpoch.value = raceIdx >= 0 ? raceIdx : -1
  drawArcs()
}, { immediate: true })

watch([effectiveEpoch, shown, () => props.step], drawArcs)

onMounted(() => {
  drawArcs()
  if (typeof ResizeObserver !== 'undefined' && root.value) {
    resizeObs = new ResizeObserver(() => drawArcs())
    resizeObs.observe(root.value)
  }
})

onBeforeUnmount(() => resizeObs?.disconnect())
</script>

<template>
  <div ref="root" class="sb" :style="groupStyle">
    <p v-if="!result" class="sb__empty"><RichText :text="emptyText" /></p>

    <template v-else-if="board">
      <div v-if="many" class="sb__pick" role="group" aria-label="看哪一组的货架">
        <template v-for="(b, idx) in boards" :key="b.block">
          <span v-if="idx > 0" class="sb__sep" title="不同 block 之间没有 __syncthreads()">┆ 组间无同步 · 各自独立货架 ┆</span>
          <button
            type="button"
            class="sb__pick-button"
            :aria-pressed="b.block === shown"
            @click="picked = b.block"
          >
            <span>block {{ b.block }} 车间</span>
            <span v-if="b.wrong" class="sb__pick-bad">：{{ b.wrong }} 格不对</span>
          </button>
        </template>
      </div>

      <section class="sb__part" :aria-label="`${many ? `block ${shown} 的` : ''}货架（LDS）`">
        <div class="sb__part-head">
          <p class="sb__title">{{ many ? `block ${shown} 的` : '' }}车间货架（LDS）：{{ SHELF }} 格（左右半区与下方小队对齐）</p>
          <ul class="sb__legend" aria-label="图例">
            <li><span class="sb__sw is-empty" aria-hidden="true" />空着</li>
            <li><span class="sb__sw is-filled" aria-hidden="true" />已放好</li>
            <li><span class="sb__sw is-early" aria-hidden="true">!</span>没放就被取走</li>
            <li><span class="sb__sw is-now" aria-hidden="true" />本段读写</li>
          </ul>
        </div>
        <p class="sb__stat">{{ shelfStat }}</p>

        <div class="sb__half-hdrs">
          <span v-for="h in halves" :key="h.squad" class="sb__half-lbl"><RichText :text="h.title" /></span>
        </div>

        <div class="sb__stage" data-sb-stage>
          <svg class="sb__arcs" data-sb-svg aria-hidden="true" />
          <div class="sb__halves" aria-hidden="true">
            <div v-for="h in halves" :key="h.squad" class="sb__cells" :class="{ 'is-wide': wide }">
              <span
                v-for="s in h.slots"
                :key="s.index"
                class="sb__cell"
                :class="{ 'is-filled': s.filled, 'is-empty': !s.filled, 'is-early': s.early, 'is-put': s.put, 'is-taken': s.taken }"
                :data-slot="s.index"
              >
                <small class="sb__idx">{{ s.index }}</small>
                <span>{{ s.filled ? s.value ?? '?' : '' }}</span>
              </span>
            </div>
          </div>
        </div>
      </section>

      <p v-if="stepGateBanner" class="sb__gate-live" :class="`is-${stepGateBanner.tone}`" role="status">
        {{ stepGateBanner.text }}
      </p>

      <ParallelSwimlane
        v-if="swimlane && !step && curEpochs.length"
        v-model="effectiveEpoch"
        :epochs="curEpochs"
        :block="shown"
        :block-dim="launch.block"
        :wave-size="result?.wave ?? WAVE"
        :controls="swimlaneControls"
      />

      <section class="sb__part" :aria-label="`${many ? `block ${shown} 的` : ''} out`">
        <p class="sb__title">{{ many ? `block ${shown} 存的 ` : '' }}显存 out：out[{{ board.out[0].index }}]～out[{{ board.out[board.out.length - 1].index }}]</p>
        <p class="sb__stat">{{ outStat }}</p>
        <div class="sb__out-halves" :style="{ '--out-cols': outHalves.length }" aria-hidden="true">
          <div v-for="(part, k) in outHalves" :key="k" class="sb__out-col">
            <span class="sb__half-lbl"><RichText :text="part.label" /></span>
            <div class="sb__cells" :class="{ 'is-wide': wide }">
              <span v-for="c in part.cells" :key="c.index" class="sb__cell" :class="[`is-${c.state}`, { 'is-now': c.now }]">{{ c.value ?? '' }}</span>
            </div>
          </div>
        </div>
      </section>
    </template>
  </div>
</template>

<style scoped>
.sb {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
  padding: 16px 18px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 14px;
  background: var(--hg-surface-2);
  color: var(--hg-ink);
}

.sb__empty {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 14px;
}

.sb__pick {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
}

.sb__sep {
  padding: 2px 8px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-3);
  font-size: 11px;
}

.sb__pick-button {
  min-height: 32px;
  padding: 0 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}

.sb__pick-button[aria-pressed='true'] {
  border-color: var(--blk);
  background: var(--blk-soft);
}

.sb__pick-bad {
  color: var(--hg-error-ink);
}

.sb__part {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 12px;
  background: var(--hg-surface);
}

.sb__part-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.sb__title {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 700;
}

.sb__stat {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sb__half-hdrs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}

.sb__half-lbl {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.sb__stage {
  position: relative;
  padding-top: 24px;
}

.sb__arcs {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  overflow: visible;
  z-index: 3;
}

.sb__halves {
  position: relative;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}

.sb__halves::after {
  content: '';
  position: absolute;
  top: 0;
  bottom: 0;
  left: 50%;
  border-left: var(--hg-border-width) dashed var(--hg-border-strong);
  pointer-events: none;
}

.sb__out-halves {
  display: grid;
  grid-template-columns: repeat(var(--out-cols, 2), minmax(0, 1fr));
  gap: 16px;
}

.sb__out-col {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.sb__cells {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 4px;
}

.sb__cell {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  height: 32px;
  padding-top: 4px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.sb__cells.is-wide .sb__cell {
  font-size: 10px;
}

.sb__idx {
  position: absolute;
  top: 1px;
  left: 3px;
  color: var(--hg-ink-3);
  font-size: 8px;
  font-weight: 500;
  line-height: 1;
  opacity: 0.65;
}

.sb__cell.is-empty,
.sb__cell.is-blank {
  border-style: dashed;
  border-color: var(--hg-idle);
  color: var(--hg-ink-3);
}

.sb__cell.is-filled,
.sb__cell.is-right {
  border-color: var(--blk);
  background: var(--blk-soft);
}

.sb__cell.is-early,
.sb__cell.is-wrong {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.sb__cell.is-early::after {
  content: '!';
  position: absolute;
  top: -5px;
  right: -4px;
  width: 13px;
  height: 13px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-error);
  color: #fff;
  font-size: 9px;
  font-weight: 700;
  line-height: 13px;
  text-align: center;
}

.sb__cell.is-put,
.sb__cell.is-now {
  outline: 2px solid var(--hg-ink);
  outline-offset: -1px;
  z-index: 2;
}

.sb__cell.is-taken:not(.is-put) {
  outline: 2px dashed var(--hg-ink-2);
  outline-offset: -1px;
}

.sb__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-3);
  font-size: 11.5px;
  list-style: none;
}

.sb__legend li {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin: 0;
}

.sb__sw {
  display: inline-grid;
  place-items: center;
  width: 13px;
  height: 13px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 3px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 9px;
  font-weight: 700;
  line-height: 1;
}

.sb__sw.is-empty { border-style: dashed; border-color: var(--hg-idle); }
.sb__sw.is-filled { border-color: var(--blk); background: var(--blk-soft); }
.sb__sw.is-early { border-color: var(--hg-error); background: var(--hg-error-soft); color: var(--hg-error-ink); }
.sb__sw.is-now { outline: 2px solid var(--hg-ink); outline-offset: -1px; }

.sb__gate-live {
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: 10px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  font-weight: 600;
}

.sb__gate-live.is-wait {
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.sb__gate-live.is-ok {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

@media (max-width: 680px) {
  .sb__half-hdrs {
    display: none;
  }

  .sb__halves,
  .sb__out-halves {
    grid-template-columns: 1fr;
    gap: 10px;
  }

  .sb__halves::after {
    display: none;
  }
}
</style>

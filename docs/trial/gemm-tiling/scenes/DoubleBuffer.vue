<script setup lang="ts">
/**
 * 3-7 探索三「双缓冲」的时间线（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：读回来要多久（按一圈乘加的几倍算）、一条 SIMD 上同时住几组。上下两张时间线用同一把尺：tiled（一圈读完才算）
 * 和 double_buf（下一圈的读在路上时算这一圈），每组一行，细条是读在路上，粗条是这一组在做什么；最下面一行是 SIMD 给了
 * 哪一组。模型是 gemm.ts 的 pipeline（示意：时间按「格」算，一圈乘加 8 格，放进 LDS 并同步 1 格）。图只是画面
 * （aria-hidden），每张图下面有一句话写同样的数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import {
  COMPUTE_SLOTS, GROUP_OPTIONS, LATENCY_RATIOS, ROUNDS, STORE_SLOTS, numText, percentText, pipeline, type Lane, type Mode,
  type Phase,
} from '../gemm.ts'

const uid = useId()
const titleId = `${uid}-title`

const LATENCY_OPTIONS = LATENCY_RATIOS.map((x) => ({ value: x, label: `${x} 圈` }))
const GROUP_KNOB = GROUP_OPTIONS.map((g) => ({ value: g, label: `${g} 组` }))

const ratio = ref<number>(1)
const groups = ref<number>(1)

const MODES: { mode: Mode; name: string; how: string }[] = [
  { mode: 'tiled', name: 'tiled', how: '读完、放进 LDS、同步，才算' },
  { mode: 'double', name: 'double_buf', how: '放好这一块就发出下一块的读请求，数据在路上时算这一块' },
]

const runs = computed(() => MODES.map((m) => ({ ...m, p: pipeline(m.mode, ratio.value * COMPUTE_SLOTS, groups.value) })))
const width = computed(() => Math.max(...runs.value.map((r) => r.p.slots)))

/** 一行里连着的同一种状态合成一段。 */
function segments(lane: Lane): { phase: Phase; start: number; end: number }[] {
  const out: { phase: Phase; start: number; end: number }[] = []
  lane.phases.forEach((phase, i) => {
    const last = out[out.length - 1]
    if (last && last.phase === phase) last.end = i + 1
    else out.push({ phase, start: i, end: i + 1 })
  })
  return out.filter((s) => s.phase !== 'done')
}

/** SIMD 那一行：连着给同一组的合成一段；空着的也画出来。 */
function simdSegments(simd: (number | null)[]): { group: number | null; start: number; end: number }[] {
  const out: { group: number | null; start: number; end: number }[] = []
  simd.forEach((group, i) => {
    const last = out[out.length - 1]
    if (last && last.group === group) last.end = i + 1
    else out.push({ group, start: i, end: i + 1 })
  })
  return out
}

const LANE_H = 14
const FLIGHT_H = 4
const ROW_GAP = 6

function heightOf(groupCount: number): number {
  return (groupCount + 1) * (LANE_H + FLIGHT_H + ROW_GAP)
}

function summary(r: { name: string; p: ReturnType<typeof pipeline> }): string {
  const idle = r.p.simd.filter((g) => g === null).length
  return `${r.name}：${ROUNDS} 圈一共 ${r.p.slots} 格，SIMD 有 ${percentText(r.p.share)} 的时间在乘加，空着 ${idle} 格。`
}

const readout = computed(() => {
  const [tiled, double] = runs.value.map((r) => r.p)
  const saved = tiled.slots - double.slots
  if (saved <= Math.round(tiled.slots * 0.03)) {
    return `差不多：tiled ${tiled.slots} 格，double_buf ${double.slots} 格。等读回来的时候，别的组已经把 SIMD 填上了，双缓冲省不出多少。`
  }
  return `双缓冲省了 ${saved} 格（快 ${numText(Math.round((tiled.slots / double.slots - 1) * 100))}%）：数据在路上的时候，这一组自己就在做乘加。`
})
</script>

<template>
  <section class="db" :aria-labelledby="titleId">
    <header class="db__head">
      <span class="db__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="db__title">数据在路上的时候算什么</strong>
      <span class="db__tag">示意模型</span>
    </header>
    <p class="db__rules">一条 SIMD 上住着几组，每组做 {{ ROUNDS }} 圈。一圈的乘加占 {{ COMPUTE_SLOTS }} 格，放进 LDS 并同步占 {{ STORE_SLOTS }} 格；读显存要等的时间按一圈乘加的几倍算。SIMD 同一格只给一组，数回来得早的先用。</p>

    <div class="db__knobs">
      <Knob label="读回来要多久（一圈乘加的几倍）" :options="LATENCY_OPTIONS" v-model="ratio" />
      <Knob label="一条 SIMD 上住几组" :options="GROUP_KNOB" v-model="groups" />
    </div>

    <div v-for="r in runs" :key="r.mode" class="db__run">
      <p class="db__run-head"><strong>{{ r.name }}</strong>：{{ r.how }}</p>
      <svg
        class="db__svg"
        :viewBox="`0 0 ${width} ${heightOf(r.p.groups)}`"
        preserveAspectRatio="none"
        :style="{ height: `${heightOf(r.p.groups)}px` }"
        aria-hidden="true"
      >
        <g v-for="(lane, g) in r.p.lanes" :key="g" :transform="`translate(0 ${g * (LANE_H + FLIGHT_H + ROW_GAP)})`">
          <rect v-for="(f, i) in lane.flights" :key="`f${i}`" :x="f[0]" :y="0" :width="f[1] - f[0]" :height="FLIGHT_H - 1" class="db__flight" />
          <rect
            v-for="s in segments(lane)"
            :key="`s${s.start}`"
            :x="s.start"
            :y="FLIGHT_H"
            :width="s.end - s.start"
            :height="LANE_H"
            :class="`db__seg is-${s.phase}`"
          />
        </g>
        <g :transform="`translate(0 ${r.p.groups * (LANE_H + FLIGHT_H + ROW_GAP) + FLIGHT_H})`">
          <rect
            v-for="s in simdSegments(r.p.simd)"
            :key="`m${s.start}`"
            :x="s.start"
            :y="0"
            :width="s.end - s.start"
            :height="LANE_H"
            :class="s.group === null ? 'db__seg is-idle' : `db__seg is-simd g${s.group % 4}`"
          />
        </g>
      </svg>
      <p class="db__axis">每组一行（细条：数据在路上），最下面一行是 SIMD 给了哪一组；横轴是时间，两张图同一把尺。</p>
      <p class="db__summary">{{ summary(r) }}</p>
    </div>

    <ul class="db__legend" aria-label="图例">
      <li><span class="db__swatch is-compute" aria-hidden="true" />乘加</li>
      <li><span class="db__swatch is-store" aria-hidden="true" />放进 LDS、同步</li>
      <li><span class="db__swatch is-wait" aria-hidden="true" />等读回来</li>
      <li><span class="db__swatch is-queue" aria-hidden="true" />数到了，等 SIMD</li>
      <li><span class="db__swatch is-flight" aria-hidden="true" />数据在路上</li>
      <li><span class="db__swatch is-idle" aria-hidden="true" />SIMD 空着</li>
    </ul>

    <p class="db__readout" aria-live="polite">{{ readout }}</p>
    <p class="db__note">示意：一组当成一个整体，它的几个 wave 一起走；读回来的时间固定，不管带宽、缓存和 LDS 够不够多住一组。时间按格算，不是周期。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4、3-6 的场景。乘加用组色，等待用浅色斜纹，SIMD 空着是灰的。 */
.db {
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

.db__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.db__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.db__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.db__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.db__rules,
.db__note,
.db__summary,
.db__run-head {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.db__run-head strong {
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
}

.db__axis,
.db__note {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 12px;
  line-height: 1.5;
}

.db__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.db__run {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.db__svg {
  display: block;
  width: 100%;
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.db__flight,
.db__swatch.is-flight {
  fill: var(--hg-amber);
  background: var(--hg-amber);
}

.db__seg.is-compute,
.db__swatch.is-compute {
  fill: var(--hg-group-1);
  background: var(--hg-group-1);
}

.db__seg.is-store,
.db__swatch.is-store {
  fill: var(--hg-violet);
  background: var(--hg-violet);
}

.db__seg.is-wait,
.db__swatch.is-wait {
  fill: var(--hg-border);
  background: var(--hg-border);
}

.db__seg.is-queue,
.db__swatch.is-queue {
  fill: var(--hg-group-1-soft);
  background: var(--hg-group-1-soft);
}

.db__seg.is-idle,
.db__swatch.is-idle {
  fill: var(--hg-idle);
  background: var(--hg-idle);
}

.db__seg.is-simd.g0 {
  fill: var(--hg-group-1);
}

.db__seg.is-simd.g1 {
  fill: var(--hg-group-3);
}

.db__seg.is-simd.g2 {
  fill: var(--hg-group-0);
}

.db__seg.is-simd.g3 {
  fill: var(--hg-group-5);
}

.db__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 16px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  list-style: none;
}

.db__legend li {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.db__swatch {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px var(--hg-border-strong);
}

.db__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

<script setup lang="ts">
/**
 * 3-4 探索三「派几个 wave 才够」（关卡自己的 scenes，不用登记组件）。
 *
 * 2-6 关参考记录里的实测带宽（RESIDENCY，RX 9070 XT，实验档案馆）：组数定死，每组的 wave 数变，平均每条 SIMD 派 0.5 到 16 个
 * wave。旋钮换横轴：按「每条 SIMD 派几个 wave」排，几条线分得很开；按「一条 SIMD 同时在路上的读」（派的 wave × 32 ×
 * 每个 lane 在路上的读）排，几条线叠在一起。每个 lane 在路上的读是在参考机器上编出的汇编数的（samples.json）。
 * 图按容器的实际宽度画（ResizeObserver，同 2-4 的屋顶线），刻度的字号就是像素；图本身 role="img"，下面每一点都有按钮，
 * 点一下（或 Tab 到它按回车）在读数里看这一点的配置、耗时和带宽，图上也圈出来。不只靠颜色：每条线的点形状不同。
 */
import { computed, onBeforeUnmount, onMounted, ref, useId, watch } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import {
  ENOUGH, LANES, RESIDENCY, bytesText, enoughOf, percentText, simdInflight, wavesText,
  type ResidencyPoint, type ResidencySeries, type Route,
} from '../occupancy.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`

type Axis = 'waves' | 'bytes'
const AXES = [{ value: 'waves', label: '每条 SIMD 派几个 wave' }, { value: 'bytes', label: '一条 SIMD 在路上的读' }]
const axis = ref<Axis>('waves')

const data = computed(() => RESIDENCY[props.route])
const href = computed(() => withBase(archiveHref(data.value.entry)))
const SHAPES = ['circle', 'square', 'diamond'] as const

/** 选中的点：第几条线、第几个点。一开始选第一条线带宽到九成的那一点。 */
const pick = ref({ s: 0, p: 0 })
function resetPick() {
  const first = data.value.series[0]
  pick.value = { s: 0, p: first.points.indexOf(enoughOf(first)) }
}
resetPick()
watch(() => props.route, resetPick)

const selected = computed(() => {
  const series = data.value.series[pick.value.s]
  return { series, point: series.points[pick.value.p] }
})

const xOf = (series: ResidencySeries, point: ResidencyPoint) => (axis.value === 'waves' ? point.waves : simdInflight(series, point))

/** 横轴的刻度标签：wave 数照写，字节写短（B、KB）。 */
function tickLabel(value: number): string {
  if (axis.value === 'waves') return wavesText(value)
  return value < 1024 ? `${value} B` : `${value / 1024} KB`
}

// ── 画布 ──────────────────────────────────────────────────────────────────

const box = ref<HTMLElement | null>(null)
const size = ref({ width: 0, height: 0 })
let observer: ResizeObserver | null = null
onMounted(() => {
  if (!box.value) return
  size.value = { width: Math.floor(box.value.clientWidth), height: Math.floor(box.value.clientHeight) }
  observer = new ResizeObserver(([entry]) => {
    size.value = { width: Math.floor(entry.contentRect.width), height: Math.floor(entry.contentRect.height) }
  })
  observer.observe(box.value)
})
onBeforeUnmount(() => observer?.disconnect())

/** 绘图区四周留的位置（像素）：左边写纵轴刻度，下边写横轴刻度。 */
const PAD = { left: 40, right: 14, top: 12, bottom: 26 }
/** 一个刻度标签大约多宽（像素）：挤不下时隔一个写一个。 */
const TICK_WIDTH = 40

const chart = computed(() => {
  const { width, height } = size.value
  if (width <= PAD.left + PAD.right || height <= PAD.top + PAD.bottom) return null
  const all = data.value.series.flatMap((s) => s.points.map((p) => xOf(s, p)))
  const lo = Math.floor(Math.log2(Math.min(...all)))
  const hi = Math.ceil(Math.log2(Math.max(...all)))
  const yMax = Math.ceil(Math.max(...data.value.series.flatMap((s) => s.points.map((p) => p.gbps))) / 100) * 100
  const left = PAD.left
  const right = width - PAD.right
  const top = PAD.top
  const bottom = height - PAD.bottom
  const sx = (v: number) => left + ((Math.log2(v) - lo) / Math.max(1, hi - lo)) * (right - left)
  const sy = (v: number) => bottom - (v / yMax) * (bottom - top)
  const exps = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)
  const every = Math.ceil(TICK_WIDTH / ((right - left) / Math.max(1, hi - lo)))
  const lines = data.value.series.map((s, si) => {
    const pts = s.points.map((p, pi) => ({ x: sx(xOf(s, p)), y: sy(p.gbps), pi }))
    return { si, shape: SHAPES[si % SHAPES.length], points: pts, path: pts.map((q) => `${q.x.toFixed(1)},${q.y.toFixed(1)}`).join(' ') }
  })
  const best = Math.max(...selected.value.series.points.map((p) => p.gbps))
  return {
    left, right, top, bottom, lines,
    xTicks: exps.filter((_, i) => i % every === 0).map((e) => ({ at: sx(2 ** e), label: tickLabel(2 ** e) })),
    xGrid: exps.map((e) => sx(2 ** e)),
    yTicks: Array.from({ length: yMax / 200 + 1 }, (_, i) => ({ at: sy(i * 200), label: String(i * 200) })),
    enoughY: sy(ENOUGH * best),
    picked: { x: sx(xOf(selected.value.series, selected.value.point)), y: sy(selected.value.point.gbps) },
  }
})

/** 点的形状：圆、方、菱形（中心在 x、y，半径 r）。 */
function shapePath(shape: (typeof SHAPES)[number], x: number, y: number, r: number): string {
  if (shape === 'square') return `M${x - r} ${y - r}h${2 * r}v${2 * r}h${-2 * r}Z`
  if (shape === 'diamond') return `M${x} ${y - r - 1}l${r + 1} ${r + 1}l${-r - 1} ${r + 1}l${-r - 1} ${-r - 1}Z`
  return `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`
}

// ── 文字 ──────────────────────────────────────────────────────────────────

/** 每条线带宽到九成的那一点：派几个 wave，一条 SIMD 在路上多少。 */
const enough = computed(() => data.value.series.map((s) => {
  const p = enoughOf(s)
  return { name: s.name, waves: p.waves, bytes: simdInflight(s, p), first: p === s.points[0] }
}))

const summary = computed(() => {
  if (axis.value === 'waves') {
    const parts = enough.value.map((e) => (e.first
      ? `${e.name} 派得最少的那一档（${wavesText(e.waves)} 个）就到了`
      : `${e.name} 要派 ${wavesText(e.waves)} 个`))
    return `按派的 wave 数排，几条线分得很开。带宽到它最快那一档的九成：${parts.join('，')}。`
  }
  const reached = enough.value.filter((e) => !e.first).map((e) => bytesText(e.bytes))
  const where = reached.every((b) => b === reached[0])
    ? `一条 SIMD 都是 ${reached[0]} 左右在路上`
    : `一条 SIMD 在路上的读是 ${reached.join('、')}`
  return `按一条 SIMD 在路上的读排，几条线叠在了一起：带宽到九成时，${where}。每个 wave 读得多，少派几个也够。`
})

/** 带宽照 hg.sweep 表里的写法，保留一位小数。 */
const gbpsText = (gbps: number) => gbps.toFixed(1)

const readout = computed(() => {
  const { series, point } = selected.value
  const best = Math.max(...series.points.map((p) => p.gbps))
  const inflight = simdInflight(series, point)
  return `${series.name}（${series.note}），${point.config}：平均每条 SIMD 派 ${wavesText(point.waves)} 个 wave，`
    + `一条 SIMD 同时在路上 ${wavesText(point.waves)} × ${LANES} × ${series.perLane} 字节 = ${bytesText(inflight)}；`
    + `耗时 ${point.ms} ms，有效带宽 ${gbpsText(point.gbps)} GB/s，是这条线最快那一档的 ${percentText(point.gbps / best)}。`
})

const figureLabel = computed(() => `${data.value.series.map((s) => `${s.name}：${s.points.map((p) => `${tickLabel(xOf(s, p))} 时 ${gbpsText(p.gbps)} GB/s`).join('，')}`).join('；')}`)
</script>

<template>
  <section class="rc" :aria-labelledby="titleId">
    <header class="rc__head">
      <span class="rc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rc__title">派几个 wave 才够</strong>
      <span class="rc__tag">实测</span>
    </header>
    <p class="rc__rules">2-6 关的<a :href="href">参考记录</a>（AMD Radeon RX 9070 XT，FP32，<RichText text="$n = 2^{26}$）：" />{{ data.launch }}。每个 kernel 都循环着算完全部元素，派得少也算得对。</p>

    <div class="rc__knobs">
      <Knob label="横轴" :options="AXES" v-model="axis" />
    </div>

    <figure class="rc__figure">
      <p class="rc__axis">纵轴：有效带宽（GB/s）</p>
      <div ref="box" class="rc__plot">
        <svg v-if="chart" class="rc__svg" :width="size.width" :height="size.height" :viewBox="`0 0 ${size.width} ${size.height}`" role="img" :aria-label="figureLabel">
          <line v-for="(at, i) in chart.xGrid" :key="`gx${i}`" class="rc__grid" :x1="at" :x2="at" :y1="chart.top" :y2="chart.bottom" />
          <line v-for="(t, i) in chart.yTicks" :key="`gy${i}`" class="rc__grid" :x1="chart.left" :x2="chart.right" :y1="t.at" :y2="t.at" />
          <line class="rc__base" :x1="chart.left" :x2="chart.right" :y1="chart.bottom" :y2="chart.bottom" />
          <text v-for="(t, i) in chart.yTicks" :key="`ty${i}`" class="rc__tick" :x="chart.left - 6" :y="t.at" text-anchor="end" dominant-baseline="middle">{{ t.label }}</text>
          <text
            v-for="(t, i) in chart.xTicks"
            :key="`tx${i}`"
            class="rc__tick"
            :x="t.at"
            :y="chart.bottom + 17"
            :text-anchor="t.at > chart.right - 20 ? 'end' : t.at < chart.left + 20 ? 'start' : 'middle'"
          >{{ t.label }}</text>
          <line class="rc__enough" :x1="chart.left" :x2="chart.right" :y1="chart.enoughY" :y2="chart.enoughY" />
          <text class="rc__enough-label" :x="chart.right" :y="chart.enoughY + 14" text-anchor="end">{{ selected.series.name }} 最快的九成</text>
          <g v-for="line in chart.lines" :key="line.si" :class="`rc__series s${line.si}`">
            <polyline class="rc__line" :points="line.path" />
            <path v-for="q in line.points" :key="q.pi" class="rc__dot" :d="shapePath(line.shape, q.x, q.y, 4.5)" />
          </g>
          <circle class="rc__ring" :cx="chart.picked.x" :cy="chart.picked.y" r="11" />
        </svg>
      </div>
      <p class="rc__axis is-x">横轴：{{ axis === 'waves' ? '平均每条 SIMD 派几个 wave' : '一条 SIMD 同时在路上的读（派的 wave × 32 × 每个 lane 在路上的读）' }}，对数刻度</p>
    </figure>

    <ul class="rc__legend">
      <li v-for="(s, si) in data.series" :key="s.id" :class="`s${si}`">
        <div class="rc__legend-head">
          <svg class="rc__icon" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
            <path class="rc__dot" :d="shapePath(SHAPES[si % SHAPES.length], 7, 7, 4.5)" />
          </svg>
          <strong>{{ s.name }}</strong>
          <span class="rc__legend-note">{{ s.note }}，每个 lane 在路上 {{ s.perLane }} 字节</span>
        </div>
        <div class="rc__points" role="group" :aria-label="`${s.name} 的每一点`">
          <button
            v-for="(p, pi) in s.points"
            :key="pi"
            type="button"
            class="rc__point"
            :aria-pressed="pick.s === si && pick.p === pi"
            @click="pick = { s: si, p: pi }"
          >{{ axis === 'waves' ? `${wavesText(p.waves)} 个` : bytesText(simdInflight(s, p)) }} · {{ gbpsText(p.gbps) }}</button>
        </div>
      </li>
    </ul>

    <p class="rc__readout" aria-live="polite">{{ readout }}</p>
    <p class="rc__summary">{{ summary }}</p>
    <p class="rc__note">耗时和带宽是实测（每个配置一行，hg.sweep 的中位数）；派几个 wave 按 <RichText text="$\frac{\text{组数} \times \text{每组 wave}}{128 \text{ 条 SIMD}}$" /> 算，假定平均分到每条 SIMD；每个 lane 在路上的读是从参考机器上编出的汇编里数的。</p>
  </section>
</template>

<style scoped>
.rc {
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

.rc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rc__rules,
.rc__note,
.rc__summary {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.rc__summary {
  color: var(--hg-ink);
}

.rc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.rc__figure {
  margin: 0;
}

.rc__axis {
  margin: 0 0 4px;
  color: var(--hg-ink-3);
  font-size: 12px;
}

.rc__axis.is-x {
  margin: 4px 0 0;
}

.rc__plot {
  height: 260px;
}

@media (max-width: 560px) {
  .rc__plot {
    height: 220px;
  }
}

.rc__svg {
  display: block;
  overflow: visible;
}

.rc__grid {
  stroke: var(--hg-border);
  stroke-width: 1;
}

.rc__base {
  stroke: var(--hg-border-strong);
  stroke-width: 1;
}

.rc__tick {
  fill: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.rc__enough {
  stroke: var(--hg-ink-3);
  stroke-dasharray: 4 4;
  stroke-width: 1;
}

.rc__enough-label {
  fill: var(--hg-ink-3);
  font-size: 11px;
}

.rc__series {
  --k: var(--hg-group-3);
}

.s1 {
  --k: var(--hg-group-0);
}

.s2 {
  --k: var(--hg-group-4);
}

.rc__line {
  fill: none;
  stroke: var(--k);
  stroke-width: 2;
}

.rc__dot {
  fill: var(--k);
  stroke: var(--hg-surface);
  stroke-width: 1.5;
}

.rc__ring {
  fill: none;
  stroke: var(--hg-ink);
  stroke-width: 2;
}

.rc__legend {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rc__legend li {
  --k: var(--hg-group-3);
  margin: 0;
}

.rc__legend li.s1 {
  --k: var(--hg-group-0);
}

.rc__legend li.s2 {
  --k: var(--hg-group-4);
}

.rc__legend-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 8px;
  font-size: 14px;
}

.rc__legend-note {
  color: var(--hg-ink-2);
}

.rc__points {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.rc__point {
  padding: 3px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  cursor: pointer;
}

.rc__point[aria-pressed='true'] {
  border-color: var(--k);
  box-shadow: inset 0 0 0 1px var(--k);
  font-weight: 700;
}

.rc__point:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.rc__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

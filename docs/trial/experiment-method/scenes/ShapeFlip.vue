<script setup lang="ts">
/**
 * 3-10 探索一「换个形状，排名还在吗」（关卡自己的 scenes，不用登记组件）：核心交互里的跨形状泛化。
 *
 * 档案馆里 8 张「几种写法 × 两个形状」的表（3-5 到 3-8，两条路线各一张，evidence.data.ts 构建时挑好）。选一张表，画成
 * 斜线图：左右两列各是一个形状，一条线是一种写法，越高越快（基线的耗时 ÷ 这一行的，对数刻度）；线交叉就是排名换了。
 * 门槛（2%、5%、10%）决定哪些交叉算数：两边都差出门槛才算翻了，差不到门槛的再测一遍可能就没了（method.ts 的 flipsOf）。
 * 下面的列表一行一种写法，选中一行，图里那条线加粗，旁边写它在每个形状上和最快的差多少、和谁翻过来。
 * 图按容器的实际宽度画（同 kit/lab/ArchiveOutput.vue），字号就是像素；图帮着看，数都在列表里，读屏读列表。
 */
import { computed, onBeforeUnmount, onMounted, ref, useId, watch } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { data } from '../evidence.data.ts'
import {
  THRESHOLD, THRESHOLD_OPTIONS, changeText, flipsOf, geomeanOf, rankOf, safeWaysOf, speedOf, speedText, stepOf,
  thresholdText, twoShapeTables, verdictOf, winnerOf, type ShapeTable,
} from '../method.ts'

const props = withDefaults(defineProps<{ initial?: string }>(), { initial: 'gemm-matrix-cores-triton' })

const uid = useId()
const titleId = `${uid}-title`
const tables = twoShapeTables(data)

const tableName = (t: ShapeTable) => `${stageById(t.stage)?.code ?? t.stage} ${t.route === 'hip' ? 'HIP' : 'Triton'}`
const TABLE_OPTIONS = tables.map((t) => ({ value: t.id, label: tableName(t) }))
const THRESHOLD_CHOICES = THRESHOLD_OPTIONS.map((v) => ({ value: v, label: thresholdText(v) }))

const pick = ref(tables.some((t) => t.id === props.initial) ? props.initial : tables[0].id)
const threshold = ref<number>(THRESHOLD)
const table = computed(() => tables.find((t) => t.id === pick.value) ?? tables[0])
const focus = ref(winnerOf(table.value, 0))
watch(pick, () => {
  focus.value = winnerOf(table.value, 0)
})

const href = computed(() => withBase(archiveHref(table.value.entry)))
const winners = computed(() => table.value.shapes.map((_, s) => winnerOf(table.value, s)))
const flips = computed(() => flipsOf(table.value, threshold.value))
const safe = computed(() => safeWaysOf(table.value, threshold.value))

// ── 图 ────────────────────────────────────────────────────────────────────

const box = ref<HTMLElement | null>(null)
const width = ref(0)
let observer: ResizeObserver | null = null
onMounted(() => {
  if (!box.value) return
  width.value = Math.floor(box.value.clientWidth)
  observer = new ResizeObserver(([entry]) => {
    width.value = Math.floor(entry.contentRect.width)
  })
  observer.observe(box.value)
})
onBeforeUnmount(() => observer?.disconnect())

const LABEL_GAP = 15

/** 一列标签按 y 排开，挨得太近的往下挪，到底了再整体往上推。 */
function spread(ys: number[], top: number, bottom: number): number[] {
  const order = ys.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y)
  const placed = order.map((o) => o.y)
  for (let k = 1; k < placed.length; k++) placed[k] = Math.max(placed[k], placed[k - 1] + LABEL_GAP)
  placed[placed.length - 1] = Math.min(placed[placed.length - 1], bottom)
  for (let k = placed.length - 2; k >= 0; k--) placed[k] = Math.min(placed[k], placed[k + 1] - LABEL_GAP)
  placed[0] = Math.max(placed[0], top)
  const out = new Array<number>(ys.length)
  order.forEach((o, k) => {
    out[o.i] = placed[k]
  })
  return out
}

const chart = computed(() => {
  const t = table.value
  const w = width.value
  const h = w < 480 ? 250 : 280
  const side = w < 480 ? 52 : 78
  const top = 16
  const bottom = 36
  const xs = [side, w - side]
  const all = t.shapes.flatMap((_, s) => t.ways.map((__, k) => speedOf(t, s, k)))
  const hi = Math.log10(Math.max(...all) * 1.12)
  const lo = Math.log10(Math.min(...all) / 1.12)
  const y = (v: number) => top + ((hi - Math.log10(v)) / (hi - lo)) * (h - top - bottom)
  const ends = t.shapes.map((_, s) => t.ways.map((__, k) => y(speedOf(t, s, k))))
  const labels = ends.map((ys) => spread(ys, top + 4, h - bottom))
  return {
    w, h, xs, top, bottom,
    base: lo < 0 && hi > 0 ? y(1) : null,
    lines: t.ways.map((_, k) => ({ k, y0: ends[0][k], y1: ends[1][k], l0: labels[0][k], l1: labels[1][k] })),
  }
})

// ── 列表和读数 ──────────────────────────────────────────────────────────────

const rows = computed(() => {
  const t = table.value
  return t.ways.map((way, k) => ({
    k,
    way,
    cells: t.shapes.map((shape, s) => ({
      shape: shape.name,
      speed: speedText(speedOf(t, s, k)),
      rank: rankOf(t, s, k),
    })),
  }))
})

const detail = computed(() => {
  const t = table.value
  const k = focus.value
  const vsBest = t.shapes.map((shape, s) => {
    const best = winners.value[s]
    if (best === k) return `${shape.name}上它就是最快的`
    const c = stepOf(t, s, best, k)
    const v = verdictOf(c, threshold.value)
    return `${shape.name}上比 ${t.ways[best]} ${changeText(c)}${v === 'same' ? '，分不出' : ''}`
  })
  const mine = flips.value.filter((f) => f.first === k || f.second === k).map((f) => {
    const other = f.first === k ? f.second : f.first
    const sign = f.first === k ? 1 : -1
    return `${t.ways[other]}：${t.shapes[0].name}上它${changeText(sign * f.changes[0])}，${t.shapes[1].name}上${changeText(sign * f.changes[1])}`
  })
  return {
    vsBest: `${vsBest.join('；')}。`,
    geo: speedText(geomeanOf(t, k)),
    flips: mine,
    safe: safe.value.includes(k),
  }
})

const readout = computed(() => {
  const t = table.value
  const [a, b] = t.shapes
  const [wa, wb] = winners.value
  const lead = wa === wb
    ? `${a.name}、${b.name}上最快的都是 ${t.ways[wa]}。`
    : `${a.name}上最快的是 ${t.ways[wa]}（${speedText(speedOf(t, 0, wa))}），${b.name}上是 ${t.ways[wb]}（${speedText(speedOf(t, 1, wb))}）。`
  const crossed = flipsOf(t, 0).length
  const counted = flips.value.length
  const flipText = counted
    ? `门槛 ${thresholdText(threshold.value)} 下，排名翻过来的有 ${counted} 对${crossed > counted ? `；另外 ${crossed - counted} 处交叉差不到门槛，不算` : ''}。`
    : `门槛 ${thresholdText(threshold.value)} 下没有翻过来的${crossed ? `：${crossed} 处交叉都差不到门槛` : ''}。`
  const safeText = safe.value.length
    ? `两个形状上都和最快的分不出的：${safe.value.map((k) => t.ways[k]).join('、')}。`
    : '没有一种写法在两个形状上都和最快的分不出。'
  return lead + flipText + safeText
})
</script>

<template>
  <section class="sf" :aria-labelledby="titleId">
    <header class="sf__head">
      <span class="sf__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sf__title">换个形状，排名还在吗</strong>
      <span class="sf__tag">参考机器上测的 · 实验档案馆</span>
    </header>
    <p class="sf__rules">
      每张表是一关参考运行的末尾：几种写法在两个形状上各测一遍，数是 <RichText text="$\text{基线的耗时} / \text{这一行的耗时}$，" />越大越快。斜线图左右两列各是一个形状，一条线是一种写法（纵轴是对数刻度，虚线是 1，和基线一样快）；线交叉，排名就换了。
    </p>

    <div class="sf__controls">
      <Knob label="哪一张表" :options="TABLE_OPTIONS" v-model="pick" />
      <Knob label="门槛：慢的比快的多用多少时间才算分得出" :options="THRESHOLD_CHOICES" v-model="threshold" />
    </div>

    <p class="sf__about">
      <strong>{{ tableName(table) }}</strong>：<RichText :text="table.about" />。{{ table.shapes[0].name }} <RichText :text="table.shapes[0].note" />，{{ table.shapes[1].name }} <RichText :text="table.shapes[1].note" />；基线是 <code translate="no">{{ table.baseline }}</code>。
      <a :href="href">档案原文</a>
    </p>

    <div ref="box" class="sf__chart" :style="{ height: `${chart.h}px` }">
      <svg v-if="chart.w > 0" :width="chart.w" :height="chart.h" aria-hidden="true">
        <line v-if="chart.base !== null" class="sf__base" :x1="chart.xs[0]" :x2="chart.xs[1]" :y1="chart.base" :y2="chart.base" />
        <line v-for="x in chart.xs" :key="x" class="sf__axis" :x1="x" :x2="x" :y1="chart.top" :y2="chart.h - chart.bottom" />
        <g v-for="l in chart.lines" :key="l.k" class="sf__line" :class="{ 'is-focus': l.k === focus }">
          <line :x1="chart.xs[0]" :x2="chart.xs[1]" :y1="l.y0" :y2="l.y1" />
          <circle :cx="chart.xs[0]" :cy="l.y0" r="3.5" />
          <circle :cx="chart.xs[1]" :cy="l.y1" r="3.5" />
          <text :x="chart.xs[0] - 8" :y="l.l0 + 4" text-anchor="end"><tspan class="sf__no">{{ l.k + 1 }}</tspan> {{ speedText(speedOf(table, 0, l.k)) }}</text>
          <text :x="chart.xs[1] + 8" :y="l.l1 + 4">{{ speedText(speedOf(table, 1, l.k)) }} <tspan class="sf__no">{{ l.k + 1 }}</tspan></text>
        </g>
        <text class="sf__shape" :x="chart.xs[0]" :y="chart.h - 12" text-anchor="middle">{{ table.shapes[0].name }}</text>
        <text class="sf__shape" :x="chart.xs[1]" :y="chart.h - 12" text-anchor="middle">{{ table.shapes[1].name }}</text>
      </svg>
    </div>

    <ol class="sf__rows" :aria-label="`${tableName(table)}：每种写法一行`">
      <li v-for="r in rows" :key="r.way">
        <button
          type="button"
          class="sf__row"
          :class="{ 'is-focus': r.k === focus }"
          :aria-pressed="r.k === focus"
          @click="focus = r.k"
        >
          <span class="sf__badge" aria-hidden="true">{{ r.k + 1 }}</span>
          <span class="sf__way" translate="no">{{ r.way }}</span>
          <span class="sf__cells">
            <span v-for="c in r.cells" :key="c.shape" class="sf__cell">{{ c.shape }} {{ c.speed }}（第 {{ c.rank }}）</span>
          </span>
        </button>
      </li>
    </ol>

    <div class="sf__detail" aria-live="polite">
      <p><strong translate="no">{{ table.ways[focus] }}</strong>：{{ detail.vsBest }}两个形状的几何平均 {{ detail.geo }}{{ detail.safe ? '；两个形状都和最快的分不出' : '' }}。</p>
      <p v-if="detail.flips.length">和它排名翻过来的：{{ detail.flips.join('；') }}。</p>
    </div>

    <p class="sf__readout" aria-live="polite">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-9 的 AttentionBench。 */
.sf {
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

.sf__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sf__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sf__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sf__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sf__rules,
.sf__about {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.sf__about a {
  margin-left: 4px;
  white-space: nowrap;
}

.sf__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.sf__chart {
  width: 100%;
  min-width: 0;
}

.sf__chart svg {
  display: block;
  overflow: visible;
}

.sf__axis {
  stroke: var(--hg-border-strong);
  stroke-width: 1;
}

.sf__base {
  stroke: var(--hg-border-strong);
  stroke-dasharray: 4 4;
}

.sf__line line {
  stroke: var(--hg-ink-3);
  stroke-width: 1.5;
}

.sf__line circle {
  fill: var(--hg-surface);
  stroke: var(--hg-ink-3);
  stroke-width: 1.5;
}

.sf__line text {
  fill: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.sf__line.is-focus line {
  stroke: var(--hg-accent-ink);
  stroke-width: 3.5;
}

.sf__line.is-focus circle {
  fill: var(--hg-accent-ink);
  stroke: var(--hg-accent-ink);
}

.sf__line.is-focus text {
  fill: var(--hg-ink);
  font-weight: 700;
}

.sf__no {
  font-weight: 700;
}

.sf__shape {
  fill: var(--hg-ink);
  font-size: 13px;
  font-weight: 600;
}

.sf__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.sf__rows li {
  margin: 0;
}

.sf__row {
  display: grid;
  grid-template-columns: 1.8em minmax(0, 1fr);
  gap: 2px 8px;
  width: 100%;
  padding: 7px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
}

.sf__row:hover {
  border-color: var(--hg-border-strong);
}

.sf__row.is-focus {
  border-color: var(--hg-accent-ink);
  box-shadow: inset 3px 0 0 var(--hg-accent-ink);
}

.sf__row:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.sf__badge {
  grid-row: span 2;
  align-self: start;
  width: 1.6em;
  height: 1.6em;
  border-radius: 50%;
  background: var(--hg-border);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  font-weight: 700;
  line-height: 1.6em;
  text-align: center;
}

.sf__row.is-focus .sf__badge {
  background: var(--hg-accent-ink);
  color: var(--hg-surface);
}

.sf__way {
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.sf__cells {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 14px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sf__detail p {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.sf__detail {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 10px 12px;
  border-left: 3px solid var(--hg-accent-ink);
  background: var(--hg-surface-2);
}

.sf__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 640px) {
  .sf {
    padding: 16px;
  }
}
</style>

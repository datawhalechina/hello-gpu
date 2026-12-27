<script setup lang="ts">
/**
 * 副本「LayerNorm 变体」题目里的一行（副本自己的 scenes，不用登记组件；按 segments.ts 算，不跑模拟器）。
 *
 * 一行 16 个数。旋钮选切成几段：每格上面是 x，下面是这样切以后的输出（w = 1、b = 0），每段下面写它的 μ、σ²。
 * 步进器选看第几段：下面列出这一段交给一队 4 个 lane 时，每个 lane 拿哪几个数、先各加各的、再两两交换相加的每一步。
 * 状态不只靠颜色：每格写着第几段，句子里写和、均值、方差。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { GROUPS, LANES, NOTEBOOK_COLS, SEGMENT, ROW, laneValues, segmentsOf, waveSum } from '../segments.ts'

const titleId = `${useId()}-title`
const groups = ref(1)
const pick = ref(1)

// 换切法时从第 1 段看起。
watch(groups, () => { pick.value = 1 })

/** 最多两位小数，去掉末尾的 0；-0 写成 0。 */
const num = (v: number) => String(Math.round(v * 100) / 100 || 0)
const out = (v: number) => (Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2))

const segments = computed(() => segmentsOf(ROW, groups.value))
const length = computed(() => ROW.length / groups.value)

const cells = computed(() => segments.value.flatMap((s) => s.values.map((value, k) => ({
  col: s.start + k,
  value,
  out: out(s.out[k]),
  segment: s.index,
  first: k === 0,
  picked: s.index === pick.value - 1,
}))))

const current = computed(() => segments.value[pick.value - 1])
const merge = computed(() => waveSum(current.value.values))
const lanes = computed(() => laneValues(current.value.values).map((held, lane) => ({
  lane,
  held: held.join('、'),
  partial: merge.value.partial[lane],
})))
const total = computed(() => merge.value.steps.at(-1)?.values[0] ?? merge.value.partial[0])

const readout = computed(() => {
  const s = current.value
  const each = length.value / LANES
  return `第 ${s.index} 段有 ${length.value} 个数（第 ${s.start}～${s.start + length.value - 1} 列），一队 ${LANES} 个 lane 每人拿 ${each} 个。`
    + `先各加各的，再隔 2 个、隔 1 个两两相加，${LANES} 个 lane 都拿到这一段的和 ${num(total.value)}，$\\mu = ${num(s.mean)}$。`
    + `再在寄存器里走一遍，把 $(x - \\mu)^2$ 照样合一次，$\\sigma^2 = ${num(s.variance)}$。`
})

const rowLabel = computed(() => {
  const parts = segments.value.map((s) => `第 ${s.index} 段均值 ${num(s.mean)}、方差 ${num(s.variance)}`).join('；')
  return `这一行：${ROW.join('、')}。切成 ${groups.value} 段：${parts}。输出依次是 ${cells.value.map((c) => c.out).join('、')}。`
})
</script>

<template>
  <section class="sn" :aria-labelledby="titleId">
    <header class="sn__head">
      <span class="sn__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sn__title">一行切成几段，各算各的</strong>
      <span class="sn__tag">示意</span>
    </header>
    <p class="sn__rules">这一行 {{ ROW.length }} 个数，前 8 个在 2 上下，后 8 个在 10 上下。每段各算均值 <RichText text="$\mu$、" />方差 <RichText text="$\sigma^2$，" />再把每个数换成 <RichText text="$\frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}$；" />示意里 <RichText text="$w$" /> 取 1、<RichText text="$b$" /> 取 0。格里上面是 <RichText text="$x$，" />下面是输出。</p>

    <div class="sn__knobs">
      <Knob label="切成几段" :options="GROUPS" v-model="groups" />
      <Knob label="看第几段" :min="1" :max="groups" unit="段" v-model="pick" />
    </div>

    <ol class="sn__row" role="img" :aria-label="rowLabel">
      <li
        v-for="cell in cells"
        :key="cell.col"
        class="sn__cell"
        :class="{ 'is-odd': cell.segment % 2 === 1, 'is-first': cell.first, 'is-picked': cell.picked }"
        aria-hidden="true"
      >
        <span class="sn__seg">段{{ cell.segment }}</span>
        <span class="sn__value">{{ cell.value }}</span>
        <span class="sn__out">{{ cell.out }}</span>
      </li>
    </ol>

    <ul class="sn__stats" aria-hidden="true">
      <li v-for="s in segments" :key="s.index" :class="{ 'is-picked': s.index === pick - 1 }">
        第 {{ s.index }} 段：<RichText :text="`$\\mu = ${num(s.mean)}$，`" /><RichText :text="`$\\sigma^2 = ${num(s.variance)}$`" />
      </li>
    </ul>

    <div class="sn__wave">
      <p class="sn__step">第 {{ pick - 1 }} 段交给一队 {{ LANES }} 个 lane：lane <RichText text="$l$" /> 拿这一段的第 <RichText text="$l$、" /><RichText :text="`$l + ${LANES}$、`" />……个数</p>
      <ul class="sn__list">
        <li v-for="l in lanes" :key="l.lane">lane {{ l.lane }}：手里 <code>{{ l.held }}</code>，先加起来 {{ num(l.partial) }}</li>
      </ul>
      <template v-for="step in merge.steps" :key="step.d">
        <p class="sn__step">隔 {{ step.d }} 个 lane 两两相加</p>
        <p class="sn__lanes"><code v-for="(v, lane) in step.values" :key="lane">lane {{ lane }}：{{ num(v) }}</code></p>
      </template>
    </div>

    <p class="sn__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="sn__note">示意：一行 {{ ROW.length }} 个数，一队 {{ LANES }} 个 lane。Notebook 里一行 {{ NOTEBOOK_COLS }} 个数，每 {{ SEGMENT }} 个一段；一队 32 个 lane 时每人拿 {{ SEGMENT / 32 }} 个，64 个 lane 时每人拿 {{ SEGMENT / 64 }} 个。切成 1 段就是 LayerNorm：整行一起减均值，前一半全变成负的，后一半全是正的。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同行求和与列求和的小表（WaveReads）。 */
.sn {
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

.sn__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sn__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sn__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sn__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sn__rules,
.sn__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.sn__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.sn__row {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
  max-width: 760px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.sn__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  min-width: 0;
  padding: 4px 1px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  line-height: 1.15;
  text-align: center;
}

/* 相邻两段用底色分开；每段第一格加粗左边框，格里另写段号，不只靠颜色。 */
.sn__cell.is-odd {
  background: var(--hg-surface-2);
}

.sn__cell.is-first {
  border-left-width: 3px;
  border-left-color: var(--hg-border-strong);
}

.sn__cell.is-picked {
  border-color: var(--hg-accent);
}

.sn__cell.is-picked.is-first {
  border-left-color: var(--hg-accent);
}

.sn__seg {
  color: var(--hg-ink-3);
  font-size: 10px;
}

.sn__value {
  font-size: 15px;
  font-weight: 700;
}

.sn__out {
  color: var(--hg-ink-2);
  font-size: 11px;
}

.sn__stats {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 18px;
  margin: 0;
  padding: 0;
  list-style: none;
  font-size: 14px;
}

.sn__stats .is-picked {
  font-weight: 700;
}

.sn__wave {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.sn__step {
  margin: 6px 0 0;
  font-weight: 700;
}

.sn__list {
  margin: 0;
  padding-left: 20px;
  font-size: 15px;
}

.sn__lanes {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin: 0;
  font-size: 14px;
}

.sn__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .sn {
    padding: 14px 12px;
  }

  .sn__row {
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: 2px;
  }

  .sn__value {
    font-size: 13px;
  }

  .sn__out {
    font-size: 10px;
  }
}
</style>

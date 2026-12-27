<script setup lang="ts">
/**
 * 2-9 探索一「指数会溢出」（关卡自己的 scenes，不用登记组件）：一行 [0, 1, 2] 整行加上 c，照公式直接算或先减最大值。
 * 旋钮一选 c（1000 就是 Notebook 的第一行 [1000, 1001, 1002]），开关二选先不先减最大值。表里一个数一行：x、减过以后的 x、
 * 指数、结果，最后一行是指数和；inf、nan 和存成 0 的指数带文字标记（不只靠颜色）。错的时候按「现象 / 原因 / 怎么改」解释。
 * 每一步都按 FP32 舍入，数在 softmax.ts（softmaxRow、rowOutcome）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  EXP_LIMIT, FP32_MAX, OVERFLOW_BASE, OVERFLOW_SHIFTS, OVERFLOW_SHIFT_DEFAULT, rowOutcome, shiftText, softmaxRow, valueTex, valueText,
} from '../softmax.ts'

const titleId = `${useId()}-title`
const LIMIT = EXP_LIMIT.toFixed(1)
const RULES = `$x$ 是 [${OVERFLOW_BASE.join(', ')}] 整行加上 $c$。每个数取指数，再除以指数和；每一步都存成 FP32。FP32 最大的数约 $${valueTex(FP32_MAX)}$，也就是 $e^{${LIMIT}}$。`

const OPTIONS = OVERFLOW_SHIFTS.map((c) => ({ value: c, label: shiftText(c) }))
// 默认是 Notebook 的第一行，照公式直接算：能跑但不对（03 第 1 节）。
const shift = ref<number>(OVERFLOW_SHIFT_DEFAULT)
const stable = ref(false)

const x = computed(() => OVERFLOW_BASE.map((v) => v + shift.value))
const trace = computed(() => softmaxRow(x.value, stable.value))
const outcome = computed(() => rowOutcome(trace.value))
const REFERENCE = `[${softmaxRow(OVERFLOW_BASE, true).out.map(valueText).join(', ')}]`
const xText = computed(() => `[${x.value.join(', ')}]`)
const outText = computed(() => `[${trace.value.out.map(valueText).join(', ')}]`)
const top = computed(() => Math.max(...x.value))

interface Cell {
  text: string
  /** inf、nan、存成 0 的指数要标出来。 */
  flag: 'inf' | 'nan' | 'zero' | null
}

function cellOf(value: number, isExp = false): Cell {
  if (Number.isNaN(value)) return { text: 'nan', flag: 'nan' }
  if (value === Infinity) return { text: 'inf', flag: 'inf' }
  if (isExp && value === 0) return { text: '0', flag: 'zero' }
  return { text: valueText(value), flag: null }
}

const FLAG_TEXT = { inf: '溢出', nan: '不是数', zero: '存成 0' } as const

const rows = computed(() => x.value.map((v, i) => ({
  x: String(v),
  shifted: String(trace.value.shifted[i]),
  exp: cellOf(trace.value.exps[i], true),
  out: cellOf(trace.value.out[i]),
})))
const sumCell = computed(() => cellOf(trace.value.sum, true))
const expHead = computed(() => (stable.value ? '$e^{x-m}$' : '$e^x$'))

const readout = computed(() => {
  const t = trace.value
  if (stable.value) {
    return `先减最大值 $m = ${top.value}$：$x - m$ 是 [${t.shifted.join(', ')}]，最大的一项是 $e^0 = 1$，其余在 0 和 1 之间；指数和 ${valueText(t.sum)}，至少是 1。整行加多少，减完都是这三个数。`
  }
  const [low, mid] = x.value
  switch (outcome.value) {
    case 'ok':
      return `照公式直接算：最大的指数 $e^{${top.value}}$ 约 ${valueText(t.exps[t.exps.length - 1])}，还在 FP32 的范围里。`
    case 'overflow':
      return '照公式直接算：三个指数都超过了 FP32 的上限，成了 inf；指数和也是 inf。'
    case 'partial':
      return `照公式直接算：$e^{${low}}$、$e^{${mid}}$ 还存得下，$e^{${top.value}}$ 超过了上限，成了 inf；指数和跟着成了 inf。`
    case 'sum':
      return '照公式直接算：每个指数都存得下，加起来超过了上限，指数和成了 inf。'
    case 'underflow':
      return '照公式直接算：三个指数都小得存不下，成了 0；指数和也是 0。'
  }
})

const verdict = computed(() => {
  if (outcome.value === 'ok') return { ok: true, text: `结果 ${outText.value}，加起来是 1。` }
  const why = {
    overflow: `原因：$e^{${LIMIT}}$ 就到了 FP32 的上限，$e^{${x.value[0]}}$ 存不下，成了 inf；$\\text{inf} / \\text{inf}$ 是 nan。`,
    partial: '原因：$\\text{有限的数} / \\text{inf}$ 是 0，$\\text{inf} / \\text{inf}$ 是 nan：一个数溢出，整行都错。',
    sum: '原因：$\\text{有限的数} / \\text{inf}$ 是 0。',
    underflow: `原因：连最大的 $e^{${top.value}}$ 也比 FP32 能存的最小正数还小，存成了 0；$0 / 0$ 是 nan。`,
  }[outcome.value]
  return { ok: false, text: `现象：结果是 ${outText.value}，应该是 ${REFERENCE}。${why}怎么改：先减最大值。` }
})
</script>

<template>
  <section class="ol" :aria-labelledby="titleId">
    <header class="ol__head">
      <span class="ol__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ol__title">一行三个数的 softmax</strong>
      <span class="ol__tag">按 FP32 舍入</span>
    </header>
    <p class="ol__rules">
      <RichText :text="RULES" />
    </p>

    <div class="ol__knobs">
      <Knob label="整行加上 $c$" :options="OPTIONS" v-model="shift" />
      <Knob label="先减最大值" code="x - x.max()" mode="switch" on="减了" off="没减" v-model="stable" />
    </div>

    <table class="ol__table">
      <caption class="ol__caption">
        <RichText :text="`$x$ = ${xText}`" /><RichText v-if="stable" :text="`，$m = ${top}$`" />
      </caption>
      <thead>
        <tr>
          <th scope="col"><RichText text="$x$" /></th>
          <th v-if="stable" scope="col"><RichText text="$x - m$" /></th>
          <th scope="col" translate="no"><RichText :text="expHead" /></th>
          <th scope="col">结果</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(row, i) in rows" :key="i">
          <td>{{ row.x }}</td>
          <td v-if="stable">{{ row.shifted }}</td>
          <td :class="row.exp.flag && `is-${row.exp.flag}`">
            <RichText :text="row.exp.text" /><small v-if="row.exp.flag">{{ FLAG_TEXT[row.exp.flag] }}</small>
          </td>
          <td :class="row.out.flag && `is-${row.out.flag}`">
            <RichText :text="row.out.text" /><small v-if="row.out.flag">{{ FLAG_TEXT[row.out.flag] }}</small>
          </td>
        </tr>
      </tbody>
      <tfoot>
        <tr>
          <th scope="row" :colspan="stable ? 2 : 1">指数和</th>
          <td :class="sumCell.flag && `is-${sumCell.flag}`">
            <RichText :text="sumCell.text" /><small v-if="sumCell.flag">{{ FLAG_TEXT[sumCell.flag] }}</small>
          </td>
          <td />
        </tr>
      </tfoot>
    </table>

    <p class="ol__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="ol__verdict" :class="verdict.ok ? 'is-ok' : 'is-wrong'"><RichText :text="verdict.text" /></p>
    <p class="ol__note"><RichText text="$e^x$" /> 先按双精度算再舍入到 FP32，和 GPU 上 expf 算的最后一位可能不同；表里只写三位有效数字。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7、2-8 的场景。 */
.ol {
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

.ol__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ol__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ol__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ol__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ol__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ol__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 一个数一行 ---------- */

.ol__table {
  display: table;
  width: 100%;
  margin: 0;
  table-layout: fixed;
  border-collapse: collapse;
  /* 数字用等宽数位对齐。 */
  font-family: var(--hg-font-body);
  font-size: 15px;
  font-variant-numeric: tabular-nums;
}

.ol__caption {
  padding-bottom: 6px;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-body);
  font-size: 13px;
  text-align: left;
  overflow-wrap: anywhere;
}


.ol__table th,
.ol__table td {
  padding: 6px 8px;
  border: 0;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  background: none;
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
}

.ol__table thead th {
  color: var(--hg-ink-3);
  font-size: 14px;
  font-weight: 600;
}

.ol__table tbody tr:nth-child(odd) td {
  background: var(--hg-surface-2);
}

.ol__table tfoot th {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-body);
  font-size: 13px;
  font-weight: 600;
}

.ol__table small {
  display: block;
  font-family: var(--hg-font-body);
  font-size: 11px;
  font-weight: 600;
}

.ol__table td.is-inf,
.ol__table td.is-nan {
  color: var(--hg-error-ink);
  font-weight: 700;
}

.ol__table td.is-zero {
  color: var(--hg-ink-2);
  font-style: italic;
}

.ol__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

.ol__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.ol__verdict.is-wrong {
  color: var(--hg-error-ink);
}

.ol__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .ol {
    padding: 16px;
  }

  .ol__table {
    font-size: 13px;
  }

  .ol__table th,
  .ol__table td {
    padding: 5px 4px;
  }
}
</style>

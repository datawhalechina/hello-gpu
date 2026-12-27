<script setup lang="ts">
/**
 * 2-10 原理「方差怎么算」（关卡自己的 scenes，不用登记组件）：一行 6 个数装进 8 个位置（后 2 个是空位，填 0），
 * 整行加上 c，再换方差的算法：平方的均值减均值的平方（挑战起手代码）、先减均值再平方但空位也算、先减均值再平方只算有数的。
 * 三种写法正好是 Notebook 挑战的三个阶段：TODO 原样、只减了均值、改好。每一步按 FP32 舍入（norm.ts 的 varianceTrace），
 * 参考答案按双精度算；一个数一行，结果按 Notebook 的门槛 rtol = atol = 5 × 10⁻³ 判对错，错了按「现象 / 原因 / 怎么改」解释。
 * 不只靠颜色：对错都写成文字，空位和不算进方差的位置写明。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { shiftText, valueText } from '../../softmax/softmax.ts'
import {
  VAR_METHODS, VAR_METHOD_DEFAULT, VAR_ROW, VAR_SHIFTS, VAR_SHIFT_DEFAULT, VAR_SLOTS, VAR_TOL, fp32Text, ulpOf, varianceTrace,
  type VarMethod,
} from '../norm.ts'

const titleId = `${useId()}-title`

const METHOD_TEXT: Readonly<Record<VarMethod, string>> = {
  square: '平方的均值减均值的平方',
  'center-all': '先减均值再平方，空位也算',
  center: '先减均值再平方，只算有数的',
}
const SHIFT_OPTIONS = VAR_SHIFTS.map((c) => ({ value: c, label: shiftText(c) }))
const METHOD_OPTIONS = VAR_METHODS.map((m) => ({ value: m, label: METHOD_TEXT[m] }))
// 默认是挑战起手代码，整行加 1000：能跑但不对（03 第 1 节）。
const shift = ref<number>(VAR_SHIFT_DEFAULT)
const method = ref<VarMethod>(VAR_METHOD_DEFAULT)

const N = VAR_ROW.length
const EMPTY = VAR_SLOTS - N
const TOL = '$5 \\times 10^{-3}$'
const ROW_TEXT = `[${VAR_ROW.map((v) => fp32Text(v)).join(', ')}]`

const trace = computed(() => varianceTrace(method.value, shift.value))
const square = computed(() => method.value === 'square')
const okCount = computed(() => trace.value.ok.filter(Boolean).length)

const rows = computed(() => trace.value.x.map((x, i) => {
  const t = trace.value
  const filled = i < N
  const diff = t.diffs?.[i] ?? null
  const dev = t.devSquares?.[i] ?? null
  return {
    i,
    filled,
    x: fp32Text(x),
    square: t.squares ? fp32Text(t.squares[i]) : '',
    diff: diff === null ? '不算' : fp32Text(diff),
    dev: dev === null ? '不算' : fp32Text(dev),
    y: filled ? fp32Text(t.y[i]) : '',
    ref: filled ? fp32Text(t.ref[i]) : '',
    ok: filled ? t.ok[i] : null,
  }
}))

/** 方差那一行算式。 */
const formula = computed(() => {
  const t = trace.value
  const exact = fp32Text(t.exactVariance)
  if (t.method === 'square') {
    return `$\\operatorname{mean}(x^2) = ${fp32Text(t.meanSquares as number)}$，$\\mu^2 = ${fp32Text(t.meanSquared as number)}$，相减得 $\\sigma^2 = ${fp32Text(t.variance)}$（准确值 ${exact}）`
  }
  const which = t.method === 'center' ? `${N} 个有数的位置` : `全部 ${VAR_SLOTS} 个位置`
  return `$\\mu = ${fp32Text(t.mean)}$；${which}的 $(x - \\mu)^2$ 加起来除以 ${N}，$\\sigma^2 = ${fp32Text(t.variance)}$（准确值 ${exact}）`
})

const verdict = computed(() => {
  const t = trace.value
  const head = `${N} 个结果对了 ${okCount.value} 个，最大误差 ${valueText(t.maxError)}，门槛 ${TOL}。`
  if (t.passed) {
    if (t.method === 'square') {
      return { ok: true, text: `${head}整行不偏移时，$\\operatorname{mean}(x^2)$ 和 $\\mu^2$ 都只有 1 上下，相减不吃有效位。整行加 1000 再看。` }
    }
    return { ok: true, text: `${head}$x - \\mu$ 回到 1 上下再平方，整行偏移多少都一样稳。` }
  }
  if (t.method === 'square') {
    const ulp = fp32Text(ulpOf(t.meanSquares as number))
    return {
      ok: false,
      text: `现象：$\\sigma^2$ 算成 ${fp32Text(t.variance)}，准确值 ${fp32Text(t.exactVariance)}。${head}`
        + `原因：$\\operatorname{mean}(x^2)$ 和 $\\mu^2$ 都在 $10^6$ 上下，FP32 在那里相邻两个数差 ${ulp}，一减，前面的有效位都抵消了，剩下的多半是舍入误差。`
        + '怎么改：先减均值再平方。',
    }
  }
  return {
    ok: false,
    text: `现象：$\\sigma^2$ 算成 ${fp32Text(t.variance)}，准确值 ${fp32Text(t.exactVariance)}。${head}`
      + `原因：${EMPTY} 个空位填的是 0，减完均值成了 ${fp32Text(-t.mean)}，平方以后也加进了方差。`
      + '怎么改：只累加有数的位置。',
  }
})
</script>

<template>
  <section class="vl" :aria-labelledby="titleId">
    <header class="vl__head">
      <span class="vl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="vl__title">一行的方差：三种算法</strong>
      <span class="vl__tag">按 FP32 舍入</span>
    </header>
    <p class="vl__rules">
      一行 {{ ROW_TEXT }} 整行加上 <RichText text="$c$，" />装进 {{ VAR_SLOTS }} 个位置，后 {{ EMPTY }} 个是空位，填 0。每一步都存成 FP32，结果 <RichText text="$(x - \mu) / \sqrt{\sigma^2 + \varepsilon}$" /> 和双精度算的参考答案比。
    </p>

    <div class="vl__knobs">
      <Knob label="整行加上 $c$" :options="SHIFT_OPTIONS" v-model="shift" />
      <Knob label="方差的算法" :options="METHOD_OPTIONS" v-model="method" />
    </div>

    <table class="vl__table">
      <caption class="vl__caption">{{ METHOD_TEXT[method] }}：<RichText :text="`$\\mu = ${fp32Text(trace.mean)}$`" /></caption>
      <thead>
        <tr>
          <th scope="col">位置</th>
          <th scope="col"><RichText text="$x$" /></th>
          <th v-if="square" scope="col"><RichText text="$x^2$" /></th>
          <th v-if="!square" scope="col"><RichText text="$x - \mu$" /></th>
          <th v-if="!square" scope="col"><RichText text="$(x - \mu)^2$" /></th>
          <th scope="col">结果</th>
          <th scope="col">参考</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.i" :class="{ 'is-empty': !row.filled }">
          <th scope="row">{{ row.i }}</th>
          <td>{{ row.x }}<small v-if="!row.filled">空位</small></td>
          <td v-if="square">{{ row.square }}</td>
          <td v-if="!square" :class="{ 'is-skip': row.diff === '不算' }">{{ row.diff }}</td>
          <td v-if="!square" :class="{ 'is-skip': row.dev === '不算' }">{{ row.dev }}</td>
          <td :class="row.ok === null ? '' : row.ok ? 'is-ok' : 'is-wrong'">
            {{ row.y }}<small v-if="row.ok !== null">{{ row.ok ? '对' : '错' }}</small>
          </td>
          <td>{{ row.ref }}</td>
        </tr>
      </tbody>
    </table>

    <p class="vl__formula" aria-live="polite"><RichText :text="formula" /></p>
    <p class="vl__verdict" :class="verdict.ok ? 'is-ok' : 'is-wrong'"><RichText :text="verdict.text" /></p>
    <p class="vl__note">按 FP32 一步一步算、从左往右加（示意），<RichText text="$w = 1$、$b = 0$。" />GPU 上先各个线程加、再在组里合，舍入的位置不同，误差的大小会变，量级一样。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-9 的 OverflowLab：一个数一行的表、文字标出对错。 */
.vl {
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

.vl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.vl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.vl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.vl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.vl__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.vl__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 一个位置一行 ---------- */

.vl__table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  /* 数字用等宽数位对齐。 */
  font-family: var(--hg-font-body);
  font-size: 15px;
  font-variant-numeric: tabular-nums;
}

.vl__caption {
  padding-bottom: 6px;
  color: var(--hg-ink-3);
  font-size: 13px;
  text-align: left;
  overflow-wrap: anywhere;
}

.vl__table th,
.vl__table td {
  padding: 6px 8px;
  border: 0;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  background: none;
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
}

.vl__table thead th {
  color: var(--hg-ink-3);
  font-size: 14px;
  font-weight: 600;
}

.vl__table tbody th {
  color: var(--hg-ink-3);
  font-weight: 400;
}

.vl__table tbody tr:nth-child(odd) td,
.vl__table tbody tr:nth-child(odd) th {
  background: var(--hg-surface-2);
}

.vl__table tbody tr.is-empty td,
.vl__table tbody tr.is-empty th {
  color: var(--hg-ink-2);
  font-style: italic;
}

.vl__table small {
  display: block;
  font-size: 11px;
  font-style: normal;
  font-weight: 600;
}

.vl__table td.is-skip {
  color: var(--hg-ink-3);
}

.vl__table td.is-ok small {
  color: var(--hg-accent-ink);
}

.vl__table td.is-wrong {
  color: var(--hg-error-ink);
  font-weight: 700;
}

.vl__formula {
  margin: 0;
  font-size: 15px;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}

.vl__verdict {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.vl__verdict.is-wrong {
  color: var(--hg-error-ink);
}

.vl__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .vl {
    padding: 16px;
  }

  .vl__table {
    font-size: 12px;
  }

  .vl__table th,
  .vl__table td {
    padding: 5px 3px;
  }
}
</style>

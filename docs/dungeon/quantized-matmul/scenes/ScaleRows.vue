<script setup lang="ts">
/**
 * 副本「量化矩阵乘」题目里的小 x（副本自己的 scenes，不用登记组件；按 quant.ts 算，不跑模拟器）。
 *
 * x 三行、每行 6 个数，第 2 行整行大 20 倍。旋钮选 scale 怎么取（每行一个 / 整个 x 一个）：每格上面是 x，下面是量化成的
 * INT8，每行后面写这一行的 scale、还原回来最多差多少。步进器选看第几行：下面列出它和 w 那一行的点积，
 * 先是 6 对整数相乘、加成一个 INT32 的和，最后乘一次 sx · sw，再和不量化的结果比。
 * 状态不只靠颜色：选中的那一行有粗边框，句子里写 scale、整数和误差。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { MODES, NOTEBOOK, QMAX, W_ROW, X, dotOf, largestSum, quantizeRows, type Mode } from '../quant.ts'

const titleId = `${useId()}-title`
const mode = ref<Mode>('whole')
const pick = ref(0)

/** 最多三位小数，去掉末尾的 0。 */
const num = (v: number) => String(Number(v.toFixed(3))).replace('-', '−')
/** scale 写 4 位有效数字：小于 0.01 的也看得出来，乘出来和句子里的结果对得上。 */
const sig = (v: number) => String(Number(v.toPrecision(4)))

const rows = computed(() => quantizeRows(X, mode.value).map((row, i) => ({
  i,
  picked: i === pick.value,
  scale: sig(row.scale),
  error: `${(row.error * 100).toFixed(2)}%`,
  low: Math.min(...row.q),
  high: Math.max(...row.q),
  cells: row.values.map((value, k) => ({ k, value: num(value), q: num(row.q[k]) })),
})))

const dot = computed(() => dotOf(pick.value, mode.value))
const signed = (v: number) => (v < 0 ? `(${v})` : `${v}`)
/** 点积的两步：整数相乘再相加，最后乘一次两边的 scale。 */
const sumTex = computed(() => `$\\sum q \\cdot r = ${dot.value.q.map((q, k) => `${signed(q)} \\times ${signed(dot.value.r[k])}`).join(' + ')} = ${dot.value.sum}$`)
const scaledTex = computed(() => `$${dot.value.sum} \\times ${sig(dot.value.sx)} \\times ${sig(dot.value.sw)} = ${num(dot.value.scaled).replace('−', '-')}$`)
const drift = computed(() => Math.abs(dot.value.scaled - dot.value.exact) / Math.abs(dot.value.exact))

const readout = computed(() => {
  const row = rows.value[pick.value]
  const how = mode.value === 'row'
    ? `$\\text{第 ${pick.value} 行自己的最大绝对值} / ${QMAX}$`
    : `$\\text{整个 } x \\text{ 的最大绝对值} / ${QMAX}$，被第 2 行撑大了`
  return `第 ${pick.value} 行的 scale 是 ${row.scale}（${how}），量化成的整数在 ${num(row.low)}～${num(row.high)} 之间，还原回来最多差这一行最大值的 ${row.error}。`
    + `和 $w$ 的点积：6 对整数相乘再相加，INT32 的和是 ${dot.value.sum}，没有舍入；最后乘一次 $s_x \\cdot s_w$，得 ${num(dot.value.scaled)}。`
    + `不量化是 ${num(dot.value.exact)}，差 ${(drift.value * 100).toFixed(2)}%。`
})

const tableLabel = computed(() => rows.value.map((row) => `第 ${row.i} 行，scale ${row.scale}，量化成 ${row.cells.map((c) => c.q).join('、')}，最多差 ${row.error}`).join('；'))
</script>

<template>
  <section class="sr" :aria-labelledby="titleId">
    <header class="sr__head">
      <span class="sr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sr__title">每行一个 scale</strong>
      <span class="sr__tag">示意</span>
    </header>
    <p class="sr__rules"><RichText text="$x$" /> 有 3 行（3 个 token），每行 6 个数，第 2 行整行大 20 倍。量化：scale 取 <RichText :text="`$\\frac{\\text{最大的绝对值}}{${QMAX}}$，`" />每个数除以 scale、四舍五入成 −{{ QMAX }}～{{ QMAX }} 的整数。格里上面是 <RichText text="$x$，" />下面是存下来的 INT8。</p>

    <div class="sr__knobs">
      <Knob label="scale 怎么取" :options="MODES" v-model="mode" />
      <Knob label="看第几行" :min="0" :max="X.length - 1" unit="行" v-model="pick" />
    </div>

    <div class="sr__table" role="img" :aria-label="tableLabel">
      <div v-for="row in rows" :key="row.i" class="sr__row" :class="{ 'is-picked': row.picked }" aria-hidden="true">
        <span class="sr__label">第 {{ row.i }} 行</span>
        <span v-for="cell in row.cells" :key="cell.k" class="sr__cell">
          <span class="sr__x">{{ cell.value }}</span>
          <span class="sr__q">{{ cell.q }}</span>
        </span>
        <span class="sr__stat">scale {{ row.scale }}<br>最多差 {{ row.error }}</span>
      </div>
    </div>

    <div class="sr__dot">
      <p class="sr__step"><RichText text="$w$" /> 的那一行 {{ W_ROW.map(num).join('、') }}，也量化成 {{ dot.r.map(num).join('、') }}（scale {{ sig(dot.sw) }}）</p>
      <p class="sr__sum"><RichText :text="sumTex" /></p>
      <p class="sr__sum"><RichText :text="scaledTex" />（不量化：{{ num(dot.exact) }}）</p>
    </div>

    <p class="sr__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="sr__note">示意：一行 6 个数。Notebook 里 <RichText text="$x$、" /><RichText text="$w$" /> 都是 {{ NOTEBOOK.M }} × {{ NOTEBOOK.K }}，一个和要加 {{ NOTEBOOK.K }} 项：整数和最多 <RichText :text="`$${NOTEBOOK.K} \\times ${QMAX} \\times ${QMAX} = ${largestSum()}$，`" />INT32 装得下（最大约 21.5 亿）。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 LayerNorm 变体的那一行（SegmentNorm）。 */
.sr {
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

.sr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sr__rules,
.sr__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.sr__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.sr__table {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sr__row {
  display: grid;
  grid-template-columns: 52px repeat(6, minmax(0, 1fr)) 120px;
  gap: 3px;
  align-items: center;
  max-width: 720px;
  padding: 4px;
  border: var(--hg-border-width) solid transparent;
  border-radius: 6px;
}

.sr__row.is-picked {
  border: 2px solid var(--hg-accent);
}

.sr__label,
.sr__stat {
  color: var(--hg-ink-2);
  font-size: 12px;
  line-height: 1.3;
}

.sr__cell {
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
}

.sr__x {
  font-size: 14px;
  font-weight: 700;
}

.sr__q {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sr__dot {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.sr__step {
  margin: 0;
  font-weight: 700;
}

.sr__sum {
  margin: 0;
  overflow-wrap: anywhere;
  font-size: 14px;
}

.sr__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .sr {
    padding: 14px 12px;
  }

  .sr__row {
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }

  .sr__label,
  .sr__stat {
    grid-column: 1 / -1;
  }

  .sr__x {
    font-size: 12px;
  }

  .sr__q {
    font-size: 11px;
  }
}
</style>

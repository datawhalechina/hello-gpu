<script setup lang="ts">
/**
 * 副本「GELU / SiLU 融合」题目里的小 h（副本自己的 scenes，不用登记组件；按 gates.ts 算，不跑模拟器）。
 *
 * h 有 3 行 8 列，每行前 4 列是门 g、后 4 列是 u，格里写着它在一维数组里是第几格。旋钮选下标写法，步进器选 y 的第几个数：
 * 描出这一种写法读的两格；读错时再描出本该读的两格。下面的 y 描出这个数在第几行第几列。
 * 状态不只靠颜色：格里写「读 g」「读 u」「该读 g」「该读 u」，句子里写下标和行列。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { plainText } from '@course/richText.ts'
import { COLS, HALF, INDEXINGS, NOTEBOOK_COLS, NOTEBOOK_HALF, ROWS, cellAt, outputAt, readsOf, readsRight, type Indexing } from '../gates.ts'

const titleId = `${useId()}-title`
const indexing = ref<Indexing>('flat')
const i = ref(5)

const reads = computed(() => readsOf(i.value, indexing.value))
const wanted = computed(() => readsOf(i.value, 'row'))
const right = computed(() => readsRight(i.value, indexing.value))
const at = computed(() => outputAt(i.value))

/** 每格写几个标记：这种写法读它当 g 还是当 u；读错时，本该读的那两格写「该读 g」「该读 u」。一格可能两样都有。 */
const hCells = computed(() => Array.from({ length: ROWS * COLS }, (_, index) => {
  const cell = cellAt(index)
  const read = index === reads.value.g ? '读 g' : index === reads.value.u ? '读 u' : null
  const want = right.value ? null : index === wanted.value.g ? '该读 g' : index === wanted.value.u ? '该读 u' : null
  return { ...cell, name: `${cell.part}${cell.k}`, read, want, marks: [read, want].filter(Boolean) }
}))

const yCells = computed(() => Array.from({ length: ROWS * HALF }, (_, index) => ({ index, now: index === i.value })))

const cellText = (index: number) => {
  const c = cellAt(index)
  return `第 ${index} 格是第 ${c.row} 行的 ${c.part}（第 ${c.k} 列）`
}

const readout = computed(() => {
  const { row, col } = at.value
  const want = `要第 ${row} 行第 ${col} 列的 $g$ 和 $u$：$h$ 的第 ${wanted.value.g} 格和第 ${wanted.value.u} 格`
  const how = indexing.value === 'flat' ? '只看 $i$' : '按行算'
  const got = `「${how}」读的是第 ${reads.value.g} 格和第 ${reads.value.u} 格`
  const verdict = right.value
    ? '，正是这两格。'
    : `：${cellText(reads.value.g)}，${cellText(reads.value.u)}，读错了。`
  return `$y$ 的第 ${i.value} 个数在第 ${row} 行第 ${col} 列，${want}。${got}${verdict}`
})

const gridLabel = computed(() => `h 有 ${ROWS} 行 ${COLS} 列，每行前 ${HALF} 列是 g，后 ${HALF} 列是 u，按行存。${plainText(readout.value)}`)
</script>

<template>
  <section class="gh" :aria-labelledby="titleId">
    <header class="gh__head">
      <span class="gh__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="gh__title"><RichText text="$y$" /> 的一个数，读 <RichText text="$h$" /> 的哪两格</strong>
      <span class="gh__tag">示意</span>
    </header>
    <p class="gh__rules"><RichText text="$h$" /> 一行接一行存，每行前 {{ HALF }} 列是门 <RichText text="$g$，" />后 {{ HALF }} 列是 <RichText text="$u$，" />格里写的是它在一维数组里是第几格。线程 <RichText text="$i$" /> 算 <RichText text="$y$" /> 的第 <RichText text="$i$" /> 个数：同一行、同一列的 <RichText text="$g$" /> 和 <RichText text="$u$" /> 各读一个，算完写一个。</p>

    <div class="gh__knobs">
      <Knob label="下标写法" :options="INDEXINGS" v-model="indexing" />
      <Knob label="$y$ 的第几个数" :min="0" :max="ROWS * HALF - 1" v-model="i" />
    </div>

    <p class="gh__label" aria-hidden="true"><RichText text="$h$：" />{{ ROWS }} 行 {{ COLS }} 列</p>
    <div class="gh__grid gh__grid--h" :style="{ '--cols': COLS }" role="img" :aria-label="gridLabel">
      <span
        v-for="cell in hCells"
        :key="cell.index"
        class="gh__cell"
        :class="[`is-${cell.part}`, { 'is-read': cell.read, 'is-wrong': cell.read && !right, 'is-want': cell.want }]"
        aria-hidden="true"
      >
        <span class="gh__index">{{ cell.index }}</span>
        <span class="gh__name">{{ cell.name }}</span>
        <span v-for="mark in cell.marks" :key="mark" class="gh__mark" :class="{ 'is-hint': mark === cell.want }">{{ mark }}</span>
      </span>
    </div>

    <p class="gh__label" aria-hidden="true"><RichText text="$y$：" />{{ ROWS }} 行 {{ HALF }} 列</p>
    <div class="gh__grid gh__grid--y" :style="{ '--cols': HALF }" aria-hidden="true">
      <span v-for="cell in yCells" :key="cell.index" class="gh__cell" :class="{ 'is-now': cell.now }">
        <span class="gh__index">{{ cell.index }}</span>
        <span v-if="cell.now" class="gh__mark">第 {{ i }} 个</span>
      </span>
    </div>

    <p class="gh__readout" :class="right ? 'is-good' : 'is-bad'" aria-live="polite">
      <span class="gh__verdict">{{ right ? '读对了' : '读错了' }}</span>
      <RichText :text="readout" />
    </p>

    <p class="gh__note">示意：小 <RichText text="$h$" /> 每行 {{ COLS }} 列。Notebook 里的 <RichText text="$h$" /> 每行 {{ NOTEBOOK_COLS }} 列，前 {{ NOTEBOOK_HALF }} 列是 <RichText text="$g$。" />「只看 <RichText text="$i$」" />把 <RichText text="$h$" /> 当成只有一行：第 0 行的数都读对，从第 1 行起就错位了，所以只有一行的形状碰巧算对。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同行求和与列求和的小表（WaveReads）。 */
.gh {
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

.gh__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.gh__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.gh__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.gh__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.gh__rules,
.gh__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.gh__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.gh__label {
  margin: 0 0 -8px;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.gh__grid {
  display: grid;
  grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
  gap: 3px;
}

.gh__grid--h {
  max-width: 640px;
}

.gh__grid--y {
  max-width: 320px;
}

.gh__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 1px;
  min-width: 0;
  min-height: 52px;
  padding: 4px 2px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  line-height: 1.1;
  text-align: center;
}

/* g、u 两半用底色分开：u 那一半铺浅底，格里另写 g0、u0，不只靠颜色。 */
.gh__cell.is-u {
  background: var(--hg-surface-2);
}

.gh__index {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.gh__name {
  font-size: 13px;
  font-weight: 700;
}

.gh__mark {
  color: var(--hg-accent-ink);
  font-size: 11px;
  font-weight: 700;
}

.gh__cell.is-read,
.gh__cell.is-now {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.gh__cell.is-wrong {
  border-color: var(--hg-error);
  border-width: 2px;
}

.gh__cell.is-wrong .gh__mark {
  color: var(--hg-error);
}

/* 本该读、却没读的格子描虚线；读错了又正好是该读的那格（读 u、该读 g），保留读错的实线红框，只多一行「该读」。 */
.gh__cell.is-want:not(.is-read) {
  border-style: dashed;
  border-color: var(--hg-accent);
}

.gh__cell .gh__mark.is-hint {
  color: var(--hg-accent-ink);
}

.gh__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.gh__readout.is-good {
  border-left-color: var(--hg-accent);
}

.gh__readout.is-bad {
  border-left-color: var(--hg-error);
}

.gh__verdict {
  margin-right: 6px;
  font-weight: 700;
}

@media (max-width: 639px) {
  .gh {
    padding: 14px 12px;
  }

  .gh__grid {
    gap: 2px;
  }

  .gh__cell {
    min-height: 46px;
    border-radius: 3px;
  }

  .gh__index,
  .gh__mark {
    font-size: 9px;
  }

  .gh__name {
    font-size: 11px;
  }
}
</style>

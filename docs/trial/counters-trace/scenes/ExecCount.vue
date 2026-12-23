<script setup lang="ts">
/**
 * 3-3 探索三：写了几条，执行了几条（关卡自己的 scenes，不用登记组件）。
 *
 * Notebook 里的 vector_add、poly、chunks 在参考机器上编出的汇编（数据见 ../trace.ts 和 samples.json）。循环里的指令标着
 * 「×圈数」：一个 wave 每转一圈，它们都再执行一遍。滑块让一个 wave 转几圈，下面数出每类指令写了几条、执行了几条；
 * 向量运算执行了几条，就是 hg.counters 表里 SQ_INSTS_VALU「每个 wave」那一列该读到的数（32 个 lane 都满足 if 时）。
 * 键盘：旋钮同 Knob；滑块用方向键一圈，PageUp / PageDown 一大段，Home / End 到两头。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import { ASM_NAMES, KINDS, asmOf, countKind, loopSpan, runsAt, type AsmName, type Kind } from '../trace.ts'

const props = withDefaults(defineProps<{
  /** 一开始看哪段 kernel。 */
  kernel?: AsmName
}>(), { kernel: 'poly' })

const uid = useId()
const titleId = `${uid}-title`
const roundId = `${uid}-round`
const KIND_CLASS = Object.fromEntries(KINDS.map((kind, i) => [kind, `k${i}`])) as Record<Kind, string>
const OPTIONS = ASM_NAMES.map((value) => ({ value, label: asmOf(value).title }))

const name = ref<AsmName>(props.kernel)
const sample = computed(() => asmOf(name.value))
const span = computed(() => loopSpan(sample.value.rows))
const round = ref(1)
watch(name, () => {
  round.value = 1
})

const runs = computed(() => runsAt(sample.value.rows, round.value))
const table = computed(() => KINDS
  .filter((kind) => sample.value.rows.some((row) => row.kind === kind))
  .map((kind) => ({ kind, ...countKind(sample.value.rows, runs.value, kind) })))
const valu = computed(() => countKind(sample.value.rows, runs.value, '向量运算'))
const totals = computed(() => ({
  written: sample.value.rows.length,
  executed: runs.value.reduce((sum, n) => sum + n, 0),
}))

const headline = computed(() => {
  const { written, executed } = valu.value
  if (!span.value) return `没有循环：${sample.value.rows.length} 条指令各执行一次。每个 wave 执行 ${executed} 条 v_，和汇编里写的 ${written} 条一样多。`
  const trips = sample.value.trips
  if (round.value < trips) {
    return `转了 ${round.value} 圈（一共 ${trips} 圈）：循环里的指令各执行了 ${round.value} 次，循环后面的还没轮到。到这里，向量运算执行了 ${executed} 条，汇编里写的是 ${written} 条。`
  }
  return `转满 ${trips} 圈：每个 wave 执行 ${executed} 条 v_，汇编里只写了 ${written} 条。hg.counters 里 SQ_INSTS_VALU「每个 wave」那一列，读到的该是 ${executed}。`
})
</script>

<template>
  <section class="ec" :aria-labelledby="titleId">
    <header class="ec__head">
      <span class="ec__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ec__title">写了几条，执行了几条</strong>
      <span class="ec__tag">参考机器上编的 · 执行几条按循环算</span>
    </header>

    <Knob label="看哪段 kernel" :options="OPTIONS" v-model="name" />

    <div class="ec__body">
      <ol class="ec__list" :aria-label="`${sample.title} 的汇编，按程序顺序；循环里的指令标着执行几次`">
        <li
          v-for="(row, i) in sample.rows"
          :key="`${name}-${i}`"
          :class="{ 'is-loop': row.runs > 1, 'is-later': runs[i] === 0 }"
        >
          <span class="ec__idx">{{ i }}</span>
          <span class="ec__ins">
            <span class="ec__kind" :class="KIND_CLASS[row.kind]">{{ row.kind }}</span>
            <code>{{ row.text }}</code>
          </span>
          <span class="ec__runs">{{ row.runs > 1 ? `×${runs[i]}` : '' }}</span>
        </li>
      </ol>

      <div class="ec__side">
        <table class="ec__table">
          <caption>每个 wave：写了几条，执行了几条</caption>
          <thead>
            <tr><th scope="col">类别</th><th scope="col">写了</th><th scope="col">执行了</th></tr>
          </thead>
          <tbody>
            <tr v-for="t in table" :key="t.kind" :class="{ 'is-valu': t.kind === '向量运算' }">
              <th scope="row"><span class="ec__kind" :class="KIND_CLASS[t.kind]">{{ t.kind }}</span></th>
              <td>{{ t.written }}</td>
              <td>{{ t.executed }}</td>
            </tr>
          </tbody>
          <tfoot>
            <tr><th scope="row">一共</th><td>{{ totals.written }}</td><td>{{ totals.executed }}</td></tr>
          </tfoot>
        </table>
        <p class="ec__headline" aria-live="polite">{{ headline }}</p>
      </div>
    </div>

    <div class="ec__controls">
      <label class="ec__label" :for="roundId">一个 wave 转了几圈</label>
      <input
        :id="roundId"
        v-model.number="round"
        class="ec__range"
        type="range"
        min="0"
        :max="span ? sample.trips : 1"
        step="1"
        :disabled="!span"
        :aria-valuetext="span ? `转了 ${round} 圈，一共 ${sample.trips} 圈` : '没有循环'"
      >
      <span class="ec__value">{{ span ? `${round} / ${sample.trips} 圈` : '没有循环' }}</span>
    </div>
  </section>
</template>

<style scoped>
.ec {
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

.ec__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ec__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ec__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ec__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ec__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 14px;
}

@media (min-width: 900px) {
  .ec__body {
    grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
  }
}

.ec__list {
  max-height: 20rem;
  margin: 0;
  padding: 6px;
  overflow-y: auto;
  overscroll-behavior: contain;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.ec__list li {
  display: grid;
  grid-template-columns: 1.8em minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 0 8px;
  margin: 0;
  padding: 2px 6px;
  border-radius: 4px;
  color: var(--hg-code-ink);
}

.ec__list li.is-loop {
  background: color-mix(in srgb, var(--hg-code-highlight) 10%, transparent);
  box-shadow: inset 3px 0 0 color-mix(in srgb, var(--hg-code-highlight) 70%, transparent);
}

.ec__list li.is-later {
  color: color-mix(in srgb, var(--hg-code-ink) 45%, transparent);
}

.ec__idx {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.ec__ins {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  min-width: 0;
}

.ec__ins code {
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ec__runs {
  color: var(--hg-code-highlight);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.ec__kind {
  flex: none;
  padding: 0 6px;
  border-radius: var(--hg-radius-tag);
  background: color-mix(in srgb, var(--k) 22%, transparent);
  font-family: var(--hg-font-body);
  font-size: 11px;
  white-space: nowrap;
}

.k0 { --k: var(--hg-group-2); }
.k1 { --k: var(--hg-group-4); }
.k2 { --k: var(--hg-group-0); }
.k3 { --k: var(--hg-group-3); }
.k4 { --k: var(--hg-group-1); }
.k5 { --k: var(--hg-amber); }
.k6 { --k: var(--hg-idle); }
.k7 { --k: var(--hg-group-5); }
.k8 { --k: var(--hg-ink-3); }

.ec__side {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}

.ec__table {
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 14px;
}

.ec__table caption {
  margin-bottom: 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
  text-align: left;
}

.ec__table th,
.ec__table td {
  padding: 4px 8px;
  border: 0;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  background: none;
  text-align: right;
}

.ec__table th:first-child {
  text-align: left;
}

.ec__table thead th {
  color: var(--hg-ink-3);
  font-weight: 400;
}

.ec__table tr.is-valu td {
  font-weight: 700;
}

.ec__table .ec__kind {
  font-size: 12px;
}

.ec__table tfoot th,
.ec__table tfoot td {
  border-bottom: 0;
  color: var(--hg-ink-2);
}

.ec__headline {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.ec__controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}

.ec__label {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.ec__range {
  flex: 1 1 10em;
  min-width: 0;
  accent-color: var(--hg-accent);
}

.ec__range:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ec__value {
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: nowrap;
}
</style>

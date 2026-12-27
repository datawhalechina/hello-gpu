<script setup lang="ts">
/**
 * 3-9 探索一「在线 softmax：一块一块地推」（关卡自己的 scenes，不用登记组件）。
 *
 * 一个 query、16 个 key，数据和 step 同 Notebook 动手第一段（attention.ts 的 ONLINE：CPU 上 torch.manual_seed(0) 以后生成，
 * FP64）。读者按「读下一块」一块一块地推：上面是 16 个 key 的分数（读过的、这一块、还没读的，格子里写着状态，不只靠颜色），
 * 中间是 m、α、l 和 acc 的 8 个数（读这一块之前 → 之后）和这一步的算式，下面是 hg.online 那张表到现在为止的几行。
 * 旋钮一换一块几个 key（1 是 2-9 的写法，16 一次读完），旋钮二换 step 的写法：照 Notebook 写，或者忘了给 acc、l 乘 α；
 * 每块读完照 hg.online 的规则核对，不对时说是哪一块、哪一样、怎么改（话同 hg.online）。读完写 O = acc / l 和照定义算的差多少。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { texNumber } from '@course/richText.ts'
import {
  BLOCKS, BLOCK_DEFAULT, ONLINE_D, ONLINE_KEYS, STEP_KINDS, g4, tinyTex, walkOnline, type StepKind,
} from '../attention.ts'

const uid = useId()
const titleId = `${uid}-title`
const readoutId = `${uid}-readout`

const block = ref<number>(BLOCK_DEFAULT)
const kind = ref<StepKind>('right')
/** 读了几块（0 是还没开始）。 */
const read = ref(0)

const BLOCK_OPTIONS = BLOCKS.map((b) => ({ value: b, label: String(b) }))
const KIND_OPTIONS = STEP_KINDS.map((k) => ({ value: k.key, label: k.label }))

const walk = computed(() => walkOnline(block.value, kind.value))
const total = computed(() => walk.value.rows.length)
const row = computed(() => (read.value > 0 ? walk.value.rows[read.value - 1] : null))
const done = computed(() => read.value === total.value)
const stepLine = computed(() => STEP_KINDS.find((k) => k.key === kind.value)?.line ?? '')

// 换一块几个 key 时，读过的 key 数尽量不变：读到第几块按 key 数折算。
watch(block, (now, before) => {
  const keys = Math.min(read.value * before, ONLINE_KEYS)
  read.value = Math.min(Math.ceil(keys / now), Math.ceil(ONLINE_KEYS / now))
})

const cells = computed(() => {
  const now = row.value
  const scores = walk.value.rows.flatMap((r) => r.scores)
  return scores.map((s, j) => {
    const at = Math.floor(j / block.value)
    const state = now && j >= now.start && j < now.end ? 'now' : at < read.value ? 'read' : 'wait'
    return { j, s: g4(s), state, text: { read: '读过', now: '这一块', wait: '没读' }[state], odd: at % 2 === 1 }
  })
})

const before = computed(() => row.value?.before ?? { m: -Infinity, l: 0, acc: Array(ONLINE_D).fill(0) })
const after = computed(() => row.value?.after ?? before.value)
const accCells = computed(() => after.value.acc.map((x, i) => ({ i, now: g4(x), was: g4(before.value.acc[i]) })))

const alphaText = computed(() => (row.value?.alpha == null ? '—' : g4(row.value.alpha)))
const alphaTex = computed(() => (row.value?.alpha == null ? '\\text{—}' : tex(row.value.alpha)))
/** 四位有效数字的数，写进公式。 */
const tex = (value: number) => texNumber(g4(value))

/** 这一步的算式（照 step 的写法）：m′、α、l′ 各一行；acc 的式子写在 acc 那一格。 */
const formulas = computed(() => {
  const r = row.value
  if (!r) return ['$m = -\\infty$，$l = 0$，$\\mathrm{acc} = 0$（8 个数）']
  const sum = tex(r.weights.reduce((a, b) => a + b, 0))
  return [
    `$m' = \\max(${tex(r.before.m)},\\ ${tex(r.blockMax)}) = ${tex(r.after.m)}$`,
    `$\\alpha = e^{m-m'} = ${alphaTex.value}$`,
    kind.value === 'l'
      ? `$l' = l + \\sum p = ${tex(r.before.l)} + ${sum} = ${tex(r.after.l)}$（没乘 $\\alpha$）`
      : `$l' = l\\alpha + \\sum p = ${tex(r.before.l)} \\times ${alphaTex.value} + ${sum} = ${tex(r.after.l)}$`,
  ]
})
const accFormula = computed(() => (kind.value === 'acc' ? "$\\mathrm{acc}' = \\mathrm{acc} + pV$（没乘 $\\alpha$）" : "$\\mathrm{acc}' = \\mathrm{acc}\\,\\alpha + pV$"))

const tableRows = computed(() => walk.value.rows.slice(0, read.value).map((r) => ({
  index: r.index, keys: r.keys, max: g4(r.blockMax), m: g4(r.after.m), alpha: r.alpha == null ? '—' : g4(r.alpha),
  l: g4(r.after.l), ok: r.problem === null,
})))

/** 照定义一次算完。 */
const DIRECT = '$\\operatorname{softmax}(qK^\\top/\\sqrt{d})\\,V$'
const readout = computed(() => {
  const r = row.value
  if (!r) {
    return `$m$ 从 $-\\infty$ 起，$l$ 从 0 起，$\\mathrm{acc}$ 是 ${ONLINE_D} 个 0。按「读下一块」读进第 1 块（key ${walk.value.rows[0].keys}）。`
  }
  let text: string
  if (r.index === 1) {
    text = `第 1 块的最大分数是 ${g4(r.blockMax)}，$m$ 从 $-\\infty$ 换成它；$\\alpha = e^{-\\infty} = 0$，旧的 $l$、$\\mathrm{acc}$ 本来就是 0。`
  } else if (r.after.m > r.before.m) {
    const should = kind.value === 'right' ? '都要乘' : '本该都乘'
    text = `第 ${r.index} 块的最大分数 ${g4(r.blockMax)} 比 $m = ${tex(r.before.m)}$ 大：$m$ 换成 ${g4(r.after.m)}，旧的 $l$、$\\mathrm{acc}$ 是按 ${g4(r.before.m)} 算的，${should} $\\alpha = ${alphaTex.value}$ 换到新的基准上，再加上这一块的。`
  } else {
    text = `第 ${r.index} 块的最大分数 ${g4(r.blockMax)} 不比 $m = ${tex(r.before.m)}$ 大：基准不变，$\\alpha = 1$，$l$、$\\mathrm{acc}$ 直接加上这一块的。`
  }
  text += r.problem ? ` ✗ ${r.problem}。` : ' ✓ $m$ 是见过的最大分数，$l$、$\\mathrm{acc}$ 和按这个 $m$ 照定义算的一样。'
  if (done.value) {
    const w = walk.value
    text += w.problem
      ? ` 读完了，$o = \\mathrm{acc}/l$ 和 ${DIRECT} 差 ${g4(w.error)}：从第一处 ✗ 开始就错了。`
      : ` 读完了：$o = \\mathrm{acc}/l$，和 ${DIRECT} 最多差 $${tinyTex(w.error)}$。一直只记着 $m$、$l$ 两个数和 $\\mathrm{acc}$ 的 ${ONLINE_D} 个数；先算出整行分数再 softmax，要先存下 ${ONLINE_KEYS} 个分数。`
  }
  return text
})

function next() {
  if (read.value < total.value) read.value++
}

function back() {
  if (read.value > 0) read.value--
}
</script>

<template>
  <section class="ol" :aria-labelledby="titleId">
    <header class="ol__head">
      <span class="ol__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ol__title">一个 query，一块一块地推</strong>
      <span class="ol__tag">数据同 Notebook 动手第一段 · FP64</span>
    </header>
    <p class="ol__rules">
      <RichText :text="`一个 query 对 ${ONLINE_KEYS} 个 key，$d = ${ONLINE_D}$，分数 $s = q \\cdot k / \\sqrt{d}$。每读一块，\`step\` 先更新 $m$，再把旧的 $l$、$\\mathrm{acc}$ 换到新的基准上，加上这一块的。`" />
    </p>

    <div class="ol__knobs">
      <Knob label="一块几个 key" code="block" :options="BLOCK_OPTIONS" unit=" 个" v-model="block" />
      <Knob label="step 的最后一行" :options="KIND_OPTIONS" v-model="kind" />
    </div>
    <p class="ol__code" translate="no"><code>{{ stepLine }}</code></p>

    <div class="ol__controls">
      <button type="button" class="ol__btn" :disabled="read === 0" @click="back">← 退回一块</button>
      <button type="button" class="ol__btn is-main" :disabled="done" :aria-describedby="readoutId" @click="next">读下一块 →</button>
      <button type="button" class="ol__btn" :disabled="read === 0" @click="read = 0">从头来</button>
      <span class="ol__count">读了 {{ read }} / {{ total }} 块</span>
    </div>

    <ol class="ol__strip" :aria-label="`${ONLINE_KEYS} 个 key 的分数：读了 ${read} 块`">
      <li v-for="cell in cells" :key="cell.j" class="ol__cell" :class="[`is-${cell.state}`, { 'is-odd': cell.odd }]">
        <small>key {{ cell.j }}</small>
        <b>{{ cell.s }}</b>
        <span>{{ cell.text }}</span>
      </li>
    </ol>

    <div class="ol__state">
      <p class="ol__box">
        <span><RichText text="$m$：见过的最大分数" /></span>
        <b>{{ g4(after.m) }}</b>
        <small v-if="row">读这一块之前 {{ g4(before.m) }}</small>
      </p>
      <p class="ol__box">
        <span><RichText text="$\alpha = e^{m-m'}$" /></span>
        <b>{{ row ? alphaText : '—' }}</b>
        <small><RichText text="旧的 $l$、$\mathrm{acc}$ 乘它" /></small>
      </p>
      <p class="ol__box">
        <span><RichText text="$l = \sum e^{s-m}$" /></span>
        <b>{{ g4(after.l) }}</b>
        <small v-if="row">读这一块之前 {{ g4(before.l) }}</small>
      </p>
    </div>
    <div class="ol__acc">
      <span class="ol__acc-name"><span><RichText :text="`$\\mathrm{acc} = \\sum e^{s-m}\\,v$（${ONLINE_D} 个数）`" /></span><i><RichText :text="accFormula" /></i></span>
      <ol class="ol__acc-list" aria-label="acc 的每个数">
        <li v-for="c in accCells" :key="c.i"><small>[{{ c.i }}]</small><b>{{ c.now }}</b></li>
      </ol>
    </div>
    <p class="ol__formula" translate="no"><span v-for="(f, i) in formulas" :key="i"><RichText :text="f" /></span></p>

    <p :id="readoutId" class="ol__readout" aria-live="polite"><RichText :text="readout" /></p>

    <table v-if="tableRows.length" class="ol__table">
      <caption>到目前为止 hg.online 打印的表</caption>
      <thead>
        <tr><th scope="col">块</th><th scope="col">key</th><th scope="col">这块最大</th><th scope="col"><RichText text="$m$" /></th><th scope="col"><RichText text="$\alpha$" /></th><th scope="col"><RichText text="$l$" /></th><th scope="col"><span class="ol__sr">对不对</span></th></tr>
      </thead>
      <tbody>
        <tr v-for="r in tableRows" :key="r.index" :class="{ 'is-bad': !r.ok }">
          <td>{{ r.index }}</td><td>{{ r.keys }}</td><td>{{ r.max }}</td><td>{{ r.m }}</td><td>{{ r.alpha }}</td><td>{{ r.l }}</td>
          <td>{{ r.ok ? '✓' : '✗' }}</td>
        </tr>
      </tbody>
    </table>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-9 的 OnlineSweep 和 3-x 的场景。 */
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
  font-size: 14px;
  line-height: 1.6;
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

.ol__code {
  margin: 0;
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ol__controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 10px;
}

.ol__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}

.ol__btn.is-main {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-weight: 700;
}

.ol__btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.ol__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ol__count {
  color: var(--hg-ink-2);
  font-size: 13px;
}

/* ---------- 16 个 key ---------- */

.ol__strip {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ol__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1px;
  min-width: 0;
  margin: 0;
  padding: 5px 2px;
  border: 2px solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

/* 相邻的两块用不同的底边，看得出一块到哪里。 */
.ol__cell.is-odd {
  border-bottom-color: var(--hg-group-2);
}

.ol__cell:not(.is-odd) {
  border-bottom-color: var(--hg-group-1);
}

.ol__cell small {
  color: var(--hg-ink-3);
  font-size: 10px;
}

.ol__cell b {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.ol__cell span {
  color: var(--hg-ink-3);
  font-size: 11px;
  white-space: nowrap;
}

.ol__cell.is-read {
  background: var(--hg-group-1-soft);
}

.ol__cell.is-now {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.ol__cell.is-now span {
  color: var(--hg-accent-ink);
  font-weight: 600;
}

.ol__cell.is-wait {
  border-style: dashed;
  background: var(--hg-surface-2);
}

.ol__cell.is-wait b {
  color: var(--hg-ink-3);
}

/* ---------- m、α、l、acc ---------- */

.ol__state {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.ol__box {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  margin: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.ol__box span {
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ol__box small {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.ol__box b {
  font-family: var(--hg-font-mono);
  font-size: 20px;
}

.ol__acc {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 12px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.ol__acc-name {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 18px;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ol__acc-name i {
  font-style: normal;
}

.ol__acc-list {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ol__acc-list li {
  display: flex;
  flex-direction: column;
  align-items: center;
  min-width: 0;
  margin: 0;
}

.ol__acc-list small {
  color: var(--hg-ink-3);
  font-size: 10px;
}

.ol__acc-list b {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

/* 这一步的算式：一行一个式子。 */
.ol__formula {
  display: grid;
  gap: 4px;
  margin: 0;
  padding: 10px 14px;
  border-left: 3px solid var(--hg-accent);
  background: var(--hg-surface-2);
  font-size: 16px;
}

.ol__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
  line-height: 1.6;
}

.ol__table {
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 13px;
}

.ol__table caption {
  margin-bottom: 4px;
  color: var(--hg-ink-3);
  font-size: 12px;
  text-align: left;
}

.ol__table th,
.ol__table td {
  padding: 3px 6px;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  font-family: var(--hg-font-mono);
  text-align: right;
}

.ol__table th {
  color: var(--hg-ink-2);
  font-family: inherit;
  font-weight: 600;
}

.ol__table tr.is-bad td {
  color: var(--hg-error-ink);
  font-weight: 700;
}

.ol__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

@media (max-width: 640px) {
  .ol {
    padding: 16px;
  }

  .ol__strip,
  .ol__acc-list {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }

  .ol__state {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .ol__table th,
  .ol__table td {
    padding: 3px 3px;
    font-size: 12px;
  }
}
</style>

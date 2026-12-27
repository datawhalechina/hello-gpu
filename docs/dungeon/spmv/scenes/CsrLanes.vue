<script setup lang="ts">
/**
 * 副本「稀疏矩阵向量乘」题目里的小矩阵（副本自己的 scenes，不用登记组件；按 csr.ts 算，不跑模拟器）。
 *
 * 上面是 8 行 16 列的小矩阵按 CSR 存成的 row_ptr 和 col（val 和 col 一一对应，不画）：col 按行分段，每段写第几行。
 * 旋钮选一行派几个 lane（1、2、4、8，示意的 wave 只有 8 个 lane）：下面每个 wave 一块，一行是一步、一格是一个 lane，
 * 格里写这一步读 val 的第几个，· 是这个 lane 没事干。同一行的格子底色相同，组和组之间有竖线。
 * 状态不只靠颜色：格里写数，空格写 ·，每个 wave 写它管第几行、走几步，句子里写步数、占比和地址。
 */
import { computed, ref, useId } from 'vue'
import { plainText } from '@course/richText.ts'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { COLS, GROUPS, LANES, NOTEBOOK, ROWS, csrOf, skewExpect, spanOf, stencilSize, summaryOf, wavesOf } from '../csr.ts'

const titleId = `${useId()}-title`
const g = ref<number>(1)
const OPTIONS = GROUPS.map((value) => ({ value, label: `${value} 个` }))

const csr = csrOf()
const LONG_ROW = ROWS.reduce((best, row, r) => (row.length > ROWS[best].length ? r : best), 0)
const EMPTY_ROW = ROWS.findIndex((row) => row.length === 0)
const segments = ROWS.map((row, r) => ({ r, cols: row, first: csr.rowPtr[r] }))
const stencil = stencilSize()
const skew = skewExpect()
/** 超过 512 个的行数（期望），取到百位。 */
const LONG_ROWS = Math.round(skew.longRows / 100) * 100

const waves = computed(() => wavesOf(g.value).map((wave) => ({
  ...wave,
  label: wave.rows.length === 1 ? `第 ${wave.rows[0]} 行` : `第 ${wave.rows[0]}–${wave.rows[wave.rows.length - 1]} 行`,
  lines: wave.cells.map((step, t) => ({
    t,
    cells: step.map((k, lane) => ({ lane, k, row: wave.rows[Math.floor(lane / g.value)] })),
  })),
})))
const summary = computed(() => summaryOf(g.value))

const readout = computed(() => {
  const s = summary.value
  const wave = wavesOf(g.value).find((w) => w.rows.includes(LONG_ROW))!
  const span = spanOf(wave.cells[0])!
  const head = `一行 ${g.value} 个 lane：一个 wave 算 ${LANES / g.value} 行，派 ${s.waves} 个 wave。`
    + `最慢的要走 ${s.slowest} 步：第 ${LONG_ROW} 行有 ${ROWS[LONG_ROW].length} 个数，${g.value} 个 lane 一起读。`
    + `格子一共 ${s.slots} 个，有事干的 ${s.busy} 个，占 ${(s.share * 100).toFixed(1)}%。`
  const where = span.reads === span.width
    ? `第 0 步，管第 ${LONG_ROW} 行的 wave 读 \`val\` 的第 ${span.first}～${span.last} 个，${span.reads} 个挨在一起。`
    : `第 0 步，这个 wave 的 ${span.reads} 个 lane 读的散在 \`val\` 的第 ${span.first}～${span.last} 个里，跨了 ${span.width} 格。`
  return head + where
})

const csrLabel = `CSR：row_ptr 是 ${csr.rowPtr.join('、')}；\`col\` 按行分段，`
  + segments.map((s) => (s.cols.length ? `第 ${s.r} 行 ${s.cols.join('、')}` : `第 ${s.r} 行是空的`)).join('；')
const waveLabel = (wave: { index: number; label: string; steps: number; cells: (number | null)[][] }) =>
  `wave ${wave.index}，${wave.label}，走 ${wave.steps} 步。`
  + wave.cells.map((step, t) => `第 ${t} 步读 ${step.map((k) => (k === null ? '空' : k)).join('、')}`).join('；')
</script>

<template>
  <section class="cl" :aria-labelledby="titleId">
    <header class="cl__head">
      <span class="cl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="cl__title">一行派几个 lane</strong>
      <span class="cl__tag">示意</span>
    </header>
    <p class="cl__rules">一个 {{ ROWS.length }} 行 {{ COLS }} 列的小矩阵，{{ csr.col.length }} 个数不是 0：第 {{ EMPTY_ROW }} 行是空的，第 {{ LONG_ROW }} 行有 {{ ROWS[LONG_ROW].length }} 个。下面每个 wave 一块：一行格子是一步，一格是一个 lane，格里写这一步读 <code>val</code> 的第几个，· 是这个 lane 没事干。示意的 wave 只画 {{ LANES }} 个 lane。</p>

    <div class="cl__csr" role="img" :aria-label="plainText(csrLabel)">
      <p class="cl__array" aria-hidden="true"><code>row_ptr</code><span v-for="(p, i) in csr.rowPtr" :key="i" class="cl__ptr">{{ p }}</span></p>
      <div class="cl__array" aria-hidden="true">
        <code>col</code>
        <span v-for="s in segments" :key="s.r" class="cl__seg" :class="`is-row${s.r % 6}`">
          <span class="cl__seg-label">第 {{ s.r }} 行</span>
          <span class="cl__seg-cols">{{ s.cols.length ? s.cols.join(' ') : '空' }}</span>
        </span>
      </div>
    </div>

    <div class="cl__knobs">
      <Knob label="一行几个 lane" code="g" :options="OPTIONS" v-model="g" />
    </div>

    <div class="cl__waves">
      <figure v-for="wave in waves" :key="wave.index" class="cl__wave" :aria-label="waveLabel(wave)">
        <figcaption class="cl__caption">wave {{ wave.index }} · {{ wave.label }} · {{ wave.steps }} 步</figcaption>
        <div v-if="wave.steps" class="cl__grid" aria-hidden="true" :style="{ '--lanes': LANES }">
          <template v-for="line in wave.lines" :key="line.t">
            <span v-for="cell in line.cells" :key="cell.lane" class="cl__cell"
              :class="[cell.k === null ? 'is-idle' : `is-row${cell.row % 6}`, { 'is-group': cell.lane % g === 0 && cell.lane > 0 }]"
            >{{ cell.k === null ? '·' : cell.k }}</span>
          </template>
        </div>
        <p v-else class="cl__empty">空行：一步也不用走，写个 0 就行</p>
      </figure>
    </div>

    <p class="cl__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="cl__note">示意：真卡上一个 wave 32 个 lane。Notebook 里规整的矩阵是 {{ NOTEBOOK.grid }} × {{ NOTEBOOK.grid }} 网格上的五点差分，{{ (stencil.rows / 1e4).toFixed(0) }} 万行，每行最多 5 个数；行长悬殊的矩阵 {{ (NOTEBOOK.skewRows / 1e4).toFixed(0) }} 万行，平均每行约 {{ skew.meanLength.toFixed(0) }} 个，超过 {{ NOTEBOOK.long }} 个的约 {{ LONG_ROWS }} 行，最长的一行可到 {{ NOTEBOOK.longest }} 个。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同量化矩阵乘的小 x（ScaleRows）。 */
.cl {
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

.cl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.cl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.cl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.cl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.cl__rules,
.cl__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.cl__csr {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.cl__array {
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 4px;
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.cl__array > code {
  align-self: center;
  min-width: 60px;
}

.cl__ptr {
  min-width: 28px;
  padding: 2px 4px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
  text-align: center;
}

.cl__seg {
  display: flex;
  flex-direction: column;
  gap: 1px;
  padding: 2px 6px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
}

.cl__seg-label {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-body);
  font-size: 11px;
}

.cl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.cl__waves {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 18px;
  align-items: flex-start;
}

.cl__wave {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
}

.cl__caption {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.cl__grid {
  display: grid;
  grid-template-columns: repeat(var(--lanes), 30px);
  gap: 2px;
}

.cl__cell {
  padding: 3px 0;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 4px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.2;
  text-align: center;
}

.cl__cell.is-idle {
  border-style: dashed;
  color: var(--hg-ink-3);
}

.cl__cell.is-group {
  box-shadow: -3px 0 0 var(--hg-ink-2);
}

.cl__empty {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
}

.is-row0 { background: var(--hg-group-0-soft); }
.is-row1 { background: var(--hg-group-1-soft); }
.is-row2 { background: var(--hg-group-2-soft); }
.is-row3 { background: var(--hg-group-3-soft); }
.is-row4 { background: var(--hg-group-4-soft); }
.is-row5 { background: var(--hg-group-5-soft); }

.cl__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .cl {
    padding: 14px 12px;
  }

  .cl__grid {
    grid-template-columns: repeat(var(--lanes), 28px);
  }
}
</style>

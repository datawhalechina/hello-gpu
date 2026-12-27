<script setup lang="ts">
/**
 * 3-5 探索三「padding 与 swizzle」（关卡自己的 scenes，不用登记组件）。
 *
 * 三个旋钮：排布（不留空、每行多留一个、swizzle）、这一步按行写还是按列读、第几行 / 第几列。LDS 画成 32 列的格子：
 * 一列是一个 bank（按 32 个算），一行是 32 个挨着的字；tile 的每个数放在它那个字上，浅深两种底色分出 tile 的行，斜线是
 * 空着的字（padding）。这一步 32 个 lane 要的字描成高亮，下面一排是每个 bank 这一步要送几个字，颜色同探索二。轮数按
 * memory.ts 的 tileStep、bankStep（同 hg.banks 的 tile=）。最后的表是三种排布按行写、按列读 32 步平均几轮和用到的 LDS，
 * 同 Notebook 动手第三段的 plan。画面 aria-hidden，读数和表写同样的数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  BANK_MODELS, DIRECTION_NAMES, LAYOUTS, TILE, WORD_BYTES, bankStep, heatLevel, layoutById, ldsBytesOf, roundsText, tileRounds,
  tileStep, type Direction, type LayoutId,
} from '../memory.ts'

const uid = useId()
const titleId = `${uid}-title`
const tableId = `${uid}-table`

const LAYOUT_OPTIONS = LAYOUTS.map((l) => ({ value: l.id, label: l.name }))
const DIRECTION_OPTIONS = (Object.keys(DIRECTION_NAMES) as Direction[]).map((d) => ({ value: d, label: DIRECTION_NAMES[d] }))
const [BANKS] = BANK_MODELS

const layoutId = ref<LayoutId>('plain')
const direction = ref<Direction>('read')
const k = ref(0)

const layout = computed(() => layoutById(layoutId.value))
const words = computed(() => tileStep(layout.value, direction.value, k.value))
const step = computed(() => bankStep(words.value, BANKS))
const wide = computed(() => bankStep(words.value, BANK_MODELS[1]))

/** LDS 的格子：第 w 个字放的是 tile 的哪个数（没有就是 padding），这一步要不要它。 */
const cells = computed(() => {
  const owner = new Map<number, number>()
  for (let r = 0; r < TILE; r++) for (let c = 0; c < TILE; c++) owner.set(layout.value.word(r, c), r)
  const used = ldsBytesOf(layout.value) / WORD_BYTES
  const total = Math.ceil(used / BANKS) * BANKS
  const hit = new Set(words.value)
  return Array.from({ length: total }, (_, w) => {
    const r = owner.get(w)
    if (r === undefined) return 'is-pad'
    return hit.has(w) ? 'is-hit' : r % 2 ? 'is-odd' : 'is-even'
  })
})
const bankCells = computed(() => step.value.perBank.map((count, bank) => ({ bank, count, level: heatLevel(count) })))
const BANK_TICKS = [0, 8, 16, 24, BANKS - 1]

const summary = computed(() => LAYOUTS.map((l) => ({
  layout: l,
  write: BANK_MODELS.map((b) => tileRounds(l, 'write', b)),
  read: BANK_MODELS.map((b) => tileRounds(l, 'read', b)),
  bytes: ldsBytesOf(l),
})))

const readout = computed(() => {
  const what = direction.value === 'write' ? `按行写第 ${k.value} 行` : `按列读第 ${k.value} 列`
  const hit = step.value.perBank.filter((n) => n > 0).length
  const head = `${layout.value.name} · ${what}：${TILE} 个数落在 ${hit} 个 bank 上`
  const rounds = `排 ${roundsText(step.value.rounds, step.value.ideal)}（按 ${BANK_MODELS[1]} 个 bank 算 ${roundsText(wide.value.rounds, wide.value.ideal)}）`
  return `${head}，${rounds}。这种排布用到 ${ldsBytesOf(layout.value)} 字节 LDS。`
})
</script>

<template>
  <section class="tl" :aria-labelledby="titleId">
    <header class="tl__head">
      <span class="tl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tl__title">一块 32 × 32 的 tile 在 LDS 里怎么放</strong>
      <span class="tl__tag">按模型算</span>
    </header>
    <p class="tl__rules">tile 的第 <RichText text="$r$" /> 行第 <RichText text="$c$" /> 列放在第 <code>{{ layout.code }}</code> 个字。按行写：同一步 {{ TILE }} 个 lane 写一行的 {{ TILE }} 列；按列读：同一步 {{ TILE }} 个 lane 读一列的 {{ TILE }} 行。</p>

    <div class="tl__knobs">
      <Knob label="排布" :options="LAYOUT_OPTIONS" v-model="layoutId" />
      <Knob label="这一步" :options="DIRECTION_OPTIONS" v-model="direction" />
      <Knob :label="direction === 'write' ? '写第几行' : '读第几列'" :min="0" :max="TILE - 1" v-model="k" />
    </div>

    <div class="tl__body">
      <figure class="tl__figure">
        <div class="tl__ticks" aria-hidden="true">
          <span v-for="t in BANK_TICKS" :key="t" :style="{ left: `${((t + 0.5) / BANKS) * 100}%` }">{{ t }}</span>
        </div>
        <div class="tl__map" aria-hidden="true">
          <span v-for="(c, w) in cells" :key="w" class="tl__cell" :class="c" />
        </div>
        <div class="tl__banks" aria-hidden="true">
          <span v-for="b in bankCells" :key="b.bank" class="tl__bank" :class="`is-h${b.level}`" :title="`bank ${b.bank}：${b.count} 个字`" />
        </div>
        <figcaption class="tl__caption">一列是一个 bank（按 {{ BANKS }} 个算），一行是 {{ BANKS }} 个挨着的字；浅深两种底色是 tile 的行，斜线是空着的字，高亮是这一步要的字。最下面一排：每个 bank 这一步要送几个字，绿色表示 1 个，越多越红。</figcaption>
      </figure>

      <div class="tl__side">
        <p class="tl__readout" aria-live="polite">{{ readout }}</p>
        <table class="tl__table" :aria-labelledby="tableId">
          <caption :id="tableId">三种排布：{{ TILE }} 步平均几轮（按 {{ BANK_MODELS[0] }} 个 / {{ BANK_MODELS[1] }} 个 bank 算）和用到的 LDS</caption>
          <thead>
            <tr>
              <th scope="col">排布</th>
              <th scope="col">按行写</th>
              <th scope="col">按列读</th>
              <th scope="col">LDS（字节）</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="s in summary" :key="s.layout.id" :class="{ 'is-on': s.layout.id === layoutId }">
              <th scope="row">{{ s.layout.name }}</th>
              <td>{{ s.write.map((x) => Number(x.rounds.toFixed(2))).join(' / ') }} 轮</td>
              <td>{{ s.read.map((x) => Number(x.rounds.toFixed(2))).join(' / ') }} 轮</td>
              <td>{{ s.bytes }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-4 的场景。 */
.tl {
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

.tl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tl__rules,
.tl__caption {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

/* 格子在左、读数和表在右；放不下时上下排。LDS 的格子最宽 416px（一格 12px 左右），窄屏跟着缩。 */
.tl__body {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 16px 24px;
}

.tl__figure {
  display: flex;
  flex: 1 1 300px;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  max-width: 416px;
  margin: 0;
}

.tl__side {
  display: flex;
  flex: 1 1 260px;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.tl__ticks {
  position: relative;
  height: 14px;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.tl__ticks span {
  position: absolute;
  transform: translateX(-50%);
}

.tl__map,
.tl__banks {
  display: grid;
  grid-template-columns: repeat(32, minmax(0, 1fr));
  gap: 1px;
}

.tl__cell {
  aspect-ratio: 1;
  border-radius: 1px;
}

/* tile 的行轮流两种底色，padding 的空字看得出是夹在行和行之间。 */
.tl__cell.is-even {
  background: color-mix(in srgb, var(--hg-ink-3) 22%, transparent);
}

.tl__cell.is-odd {
  background: color-mix(in srgb, var(--hg-ink-3) 45%, transparent);
}

.tl__cell.is-pad {
  background: repeating-linear-gradient(135deg, var(--hg-border-strong) 0 1px, transparent 1px 3px);
}

.tl__cell.is-hit {
  background: var(--hg-accent);
  box-shadow: 0 0 0 1px var(--hg-accent-ink);
}

.tl__banks {
  margin-top: 6px;
}

.tl__bank {
  height: 12px;
  border-radius: 2px;
  background: var(--hg-surface-2);
  box-shadow: inset 0 0 0 1px var(--hg-border);
}

/* 热力：同探索二。 */
.tl__bank.is-h1 {
  background: var(--hg-group-1);
}

.tl__bank.is-h2 {
  background: var(--hg-amber);
}

.tl__bank.is-h3 {
  background: var(--hg-group-3);
}

.tl__bank.is-h4 {
  background: color-mix(in srgb, var(--hg-group-3) 50%, var(--hg-error));
}

.tl__bank.is-h5 {
  background: var(--hg-error);
}

.tl__bank.is-h6,
.tl__bank.is-h7 {
  background: color-mix(in srgb, var(--hg-error) 70%, var(--hg-ink));
}

.tl__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

/* 主题给正文表格写了 display: block，这里换回表格，宽度才铺得满。 */
.tl__table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 14px;
}

.tl__table caption {
  margin-bottom: 6px;
  color: var(--hg-ink-2);
  text-align: left;
}

.tl__table th,
.tl__table td {
  padding: 6px 8px;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  text-align: left;
}

.tl__table td {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tl__table tr.is-on {
  background: var(--hg-accent-soft);
}
</style>

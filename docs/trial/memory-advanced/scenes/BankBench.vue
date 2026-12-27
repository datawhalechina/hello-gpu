<script setup lang="ts">
/**
 * 3-5 探索三末尾「模型和实测并排」（关卡自己的 scenes，不用登记组件）。
 *
 * 每种访问方式一行，三根条：按 32 个 bank、按 64 个 bank 的模型倍数（几轮 ÷ 理想几轮），和实测比最快的慢几倍；横轴是
 * 对数刻度，1× 到 32×。两组：padding 与 swizzle（动手第三段，三种排布按列读）和隔几个字（动手第二段的几种 tile 宽度）。
 * 实测那根条默认画这一关的参考记录（HIP 版，memory.ts 的 HERE）。读者可以把 HIP 版 Notebook 里 hg.banks(…, measured=…)
 * 打印的表贴进来（memory.ts 的 parseBanksTable），画的就是自己卡上的数；只在这一页的内存里，不存、不上传。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  BANK_MODELS, TableError, parseBanksTable, pitchName, referenceRows, roundsText, timesText, type BenchGroup, type BenchRow,
} from '../memory.ts'

const uid = useId()
const titleId = `${uid}-title`
const pasteId = `${uid}-paste`

const GROUP_OPTIONS = [
  { value: 'layouts', label: 'padding 与 swizzle' },
  { value: 'pitches', label: '隔几个字' },
]
const group = ref<BenchGroup>('layouts')
const pasted = ref('')
const mine = ref<BenchRow[] | null>(null)
const problem = ref<{ symptom: string; reason: string; fix: string } | null>(null)

const rows = computed(() => mine.value ?? referenceRows(group.value))

/** 条长：对数刻度，1× 是 0，32× 是满格。 */
const MAX_TIMES = 32
const width = (x: number) => `${(Math.log2(Math.min(MAX_TIMES, Math.max(1, x))) / Math.log2(MAX_TIMES)) * 100}%`
/** 刻度：窄屏上只写 1×、4×、32×（is-minor 的几个收起来，免得挤在一起）。 */
const TICKS = [1, 2, 4, 8, 16, 32].map((t) => ({ t, minor: ![1, 4, 32].includes(t) }))

const bars = computed(() => rows.value.map((row) => ({
  row,
  model: [
    { label: `按 ${BANK_MODELS[0]} 个`, times: row.rounds32 / row.ideal32, text: roundsText(row.rounds32, row.ideal32) },
    { label: `按 ${BANK_MODELS[1]} 个`, times: row.rounds64 / row.ideal64, text: roundsText(row.rounds64, row.ideal64) },
  ],
})))

const byName = (name: string) => rows.value.find((row) => row.name === name && row.ms !== null)

/** 要紧的那一组比较：隔 34 个对隔 33 个，或者三种排布按列读（参考记录和贴进来的表都这么读）。 */
const verdict = computed(() => {
  const a = byName(pitchName(33))
  const b = byName(pitchName(34))
  if (a?.ms && b?.ms) {
    return `隔 34 个是隔 33 个的 ${timesText(b.ms / a.ms)}：按 ${BANK_MODELS[0]} 个 bank 的模型它要 2 轮，慢一倍；按 ${BANK_MODELS[1]} 个，一样快。实测的倍数比轮数小（还有发指令、算地址的时间），看它更像哪一边，再对照隔 32 个、隔 64 个那两行。`
  }
  const [plain, padded, swizzled] = ['不留空', '每行多留一个', 'swizzle'].map((name) => byName(`${name} · 按列读`))
  if (plain?.ms && padded?.ms && swizzled?.ms) {
    return `按列读：不留空是每行多留一个的 ${timesText(plain.ms / padded.ms)}，是 swizzle 的 ${timesText(plain.ms / swizzled.ms)}；swizzle 是每行多留一个的 ${timesText(swizzled.ms / padded.ms)}。`
  }
  const timed = rows.value.filter((row) => row.ms !== null).length
  return `读到 ${rows.value.length} 行，其中 ${timed} 行有实测。`
})

const readout = computed(() => (mine.value ? verdict.value : `参考机器上（这一关的参考记录，HIP 版）：${verdict.value}`))

function load() {
  try {
    mine.value = parseBanksTable(pasted.value)
    problem.value = null
  } catch (error) {
    problem.value = error instanceof TableError
      ? { symptom: error.message, reason: error.reason, fix: error.fix }
      : { symptom: '读不了这份数据。', reason: `${(error as Error).message}。`, fix: '照原样复制 hg.banks 打印的整张表，再试一次。' }
  }
}

function reset() {
  mine.value = null
  problem.value = null
}
</script>

<template>
  <section class="bb" :aria-labelledby="titleId">
    <header class="bb__head">
      <span class="bb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bb__title">模型和实测并排</strong>
      <span class="bb__tag">{{ mine ? '你的实测' : '模型 · 参考机器上的实测' }}</span>
    </header>
    <p class="bb__rules">每种访问方式三根条：按 {{ BANK_MODELS[0] }} 个、按 {{ BANK_MODELS[1] }} 个 bank 的模型倍数<RichText text="（$\text{几轮} / \text{理想几轮}$），" />和实测（HIP 版 Notebook 里 columns 的耗时比最快的那一行慢几倍；默认是参考机器上的）。对数刻度，1× 到 {{ MAX_TIMES }}×。</p>

    <div v-if="!mine" class="bb__knobs">
      <Knob label="哪一组" :options="GROUP_OPTIONS" v-model="group" />
    </div>

    <ul class="bb__rows" :aria-label="mine ? '你贴的表，每种访问方式一行' : '每种访问方式一行'">
      <li v-for="b in bars" :key="b.row.name" class="bb__row">
        <strong class="bb__name">{{ b.row.name }}</strong>
        <div v-for="(m, i) in b.model" :key="m.label" class="bb__line">
          <span class="bb__label">{{ m.label }}</span>
          <span class="bb__track" aria-hidden="true"><span class="bb__fill" :class="`is-m${i}`" :style="{ width: width(m.times) }" /></span>
          <span class="bb__num">{{ m.text }}</span>
        </div>
        <div class="bb__line">
          <span class="bb__label">实测</span>
          <span class="bb__track" aria-hidden="true">
            <span v-if="b.row.slowdown !== null" class="bb__fill is-measured" :style="{ width: width(b.row.slowdown) }" />
          </span>
          <span class="bb__num">{{ b.row.slowdown !== null ? `慢 ${timesText(b.row.slowdown)}` : '没有' }}</span>
        </div>
      </li>
    </ul>
    <div class="bb__scale" aria-hidden="true">
      <span v-for="{ t, minor } in TICKS" :key="t" :class="{ 'is-minor': minor }" :style="{ left: width(t) }">{{ t }}×</span>
    </div>

    <p class="bb__readout" aria-live="polite">{{ readout }}</p>

    <details class="bb__mine">
      <summary>换成你自己卡上的数据</summary>
      <p class="bb__how">
        HIP 版 Notebook 动手第二段的 <code>sweep = hg.banks(pitches, measured=reads)</code>、第三段的
        <code>plan = hg.banks(tile=layouts, measured=fixes)</code> 各打印一张表。把一整张表（从「一个 wave 的 32 个 lane……」那一行起）
        复制到下面。只在这一页里读，不存、不上传。
      </p>
      <label :for="pasteId" class="bb__paste-label">hg.banks 打印的表</label>
      <textarea :id="pasteId" v-model="pasted" class="bb__paste" rows="5" spellcheck="false" />
      <div class="bb__actions">
        <button type="button" class="bb__btn" :disabled="!pasted.trim()" @click="load">读这份</button>
        <button v-if="mine" type="button" class="bb__btn" @click="reset">换回参考记录</button>
      </div>
      <p v-if="problem" class="bb__error" role="alert">
        <strong>{{ problem.symptom }}</strong>{{ problem.reason }}{{ problem.fix }}
      </p>
    </details>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-4 的场景；贴数据的那一块同 3-3 的指令追踪浏览器。
   每行三列：标签、条、数；下面的刻度要和条那一列对齐，所以几样宽度写成变量。 */
.bb {
  --bb-label: 64px;
  --bb-num: 96px;
  --bb-gap: 8px;
  --bb-pad: 12px;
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

.bb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bb__rules,
.bb__how {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.bb__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.bb__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bb__row {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 0;
  padding: 8px var(--bb-pad);
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.bb__name {
  font-size: 14px;
}

.bb__line {
  display: grid;
  grid-template-columns: var(--bb-label) minmax(0, 1fr) var(--bb-num);
  align-items: center;
  gap: var(--bb-gap);
  font-size: 13px;
}

.bb__label {
  color: var(--hg-ink-2);
}

.bb__track {
  height: 10px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.bb__fill {
  display: block;
  height: 100%;
  min-width: 3px;
  border-radius: var(--hg-radius-pill);
}

.bb__fill.is-m0 {
  background: var(--hg-group-3);
}

.bb__fill.is-m1 {
  background: color-mix(in srgb, var(--hg-group-3) 50%, var(--hg-surface));
}

.bb__fill.is-measured {
  background: var(--hg-sky-ink);
}

.bb__num {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

/* 刻度对齐条的那一列：左边让出行的内边距、描边和标签列，右边让出数的那一列。 */
.bb__scale {
  position: relative;
  height: 16px;
  margin: -8px calc(var(--bb-num) + var(--bb-gap) + var(--bb-pad) + 1px) 0 calc(var(--bb-label) + var(--bb-gap) + var(--bb-pad) + 1px);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.bb__scale span {
  position: absolute;
  transform: translateX(-50%);
}

@media (max-width: 480px) {
  .bb__scale span.is-minor {
    display: none;
  }
}

.bb__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.bb__mine summary {
  cursor: pointer;
  font-size: 14px;
  font-weight: 600;
}

.bb__mine summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.bb__mine[open] {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.bb__paste-label {
  font-size: 13px;
  font-weight: 600;
}

.bb__paste {
  width: 100%;
  box-sizing: border-box;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  resize: vertical;
}

.bb__paste:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 1px;
}

.bb__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.bb__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 14px;
  cursor: pointer;
}

.bb__btn:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.bb__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.bb__error {
  margin: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 14px;
  line-height: 1.6;
}
</style>

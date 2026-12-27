<script setup lang="ts">
/**
 * 3-9 探索三末尾「naive、库和自己写的，并排」（关卡自己的 scenes，不用登记组件）：核心交互的实测部分，和朴素实现、库实现对比。
 *
 * Notebook 动手第二、三段的 hg.rounds 表，每种写法一行（名字同 Notebook，attention.ts 的 benchLines）：上面是账，S、P 写不写进
 * 显存、乘法用什么、K、V 每个 head 读几遍；下面是实测的中位数，横条按最慢的那一行画满，写比最快的慢几倍。耗时默认是这一关的
 * 参考记录（attention.ts 的 HERE）；读者可以把 Notebook 里 hg.rounds 打印的表（或者挑战「直接算」那张 hg.compare 表）贴进来，
 * 画的就是自己卡上的数，名字对得上的行接着写账。只在这一页的内存里，不存、不上传。
 */
import { computed, ref, useId } from 'vue'
import RichText from '@kit/RichText.vue'
import {
  HANDS_ON, HERE, OTHER_NOTES, TableError, benchLines, parsePastedTable, speedText, timesText, type PastedRound, type Route,
} from '../attention.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`
const pasteId = `${uid}-paste`

const lines = computed(() => benchLines(props.route))
const pasted = ref('')
const mine = ref<PastedRound[] | null>(null)
const problem = ref<{ symptom: string; reason: string; fix: string } | null>(null)

const WRITES: Record<string, string> = { true: '中间矩阵进显存', false: '中间矩阵不进显存', null: '看 PyTorch 挑的后端' }

const rows = computed(() => {
  const reference = HERE[props.route].rounds as Record<string, number>
  const list: PastedRound[] = mine.value ?? lines.value.map((l) => ({ name: l.name, ms: reference[l.name] ?? null }))
  const timed = list.flatMap((r) => (r.ms === null ? [] : [r.ms]))
  const slowest = timed.length ? Math.max(...timed) : 0
  const fastest = timed.length ? Math.min(...timed) : 0
  return list.map((r) => {
    const line = lines.value.find((l) => l.name === r.name)
    const tags = line ? [WRITES[String(line.writes)], line.multiply && `乘法：${line.multiply}`].filter(Boolean) as string[] : []
    return {
      ...r,
      tags,
      writes: line?.writes,
      note: line?.note ?? OTHER_NOTES[r.name] ?? '',
      width: r.ms === null ? '0%' : `${(r.ms / slowest) * 100}%`,
      text: r.ms === null ? '没计时' : `${Number(r.ms.toPrecision(4))} ms`,
      vs: r.ms === null ? '' : r.ms === fastest ? '最快' : `慢 ${timesText(r.ms / fastest)}`,
    }
  })
})

/** 自己写的分块：HIP 的 tile16，Triton 的两种块和挑战「直接算」那张表里的 tile。 */
const isTile = (name: string) => name === 'tile16' || name === 'tile' || name.includes('wave')
const fastestOf = <T extends { ms: number }>(list: T[]): T => list.reduce((a, b) => (b.ms < a.ms ? b : a))

const readout = computed(() => {
  const timed = rows.value.filter((r) => r.ms !== null) as { name: string; ms: number }[]
  const by = (name: string) => timed.find((r) => r.name === name)
  const fast = fastestOf(timed)
  const lead = mine.value ? '' : '参考机器上（这一关的参考记录）：'
  const parts = [`${lead}最快的是 ${fast.name}（${Number(fast.ms.toPrecision(4))} ms）。`]
  const naive = by('naive')
  const row = by('row')
  const tiles = timed.filter((r) => isTile(r.name))
  const tile = tiles.length ? fastestOf(tiles) : undefined
  const torch = by('torch')
  if (naive && row) {
    parts.push(row.ms < naive.ms
      ? `row 比 naive 快 ${timesText(naive.ms / row.ms)}：省下中间矩阵的读写，盖过了每个 query 各读一遍 $K$、$V$ 的代价。`
      : `row 是 naive 的 ${timesText(row.ms / naive.ms)}：中间矩阵一个数也没进显存，还是更慢。每个 query 各读一遍 $K$、$V$，乘加也用不上矩阵指令。`)
  }
  if (tile && row) parts.push(`${tile.name} 比 row 快 ${timesText(row.ms / tile.ms)}：读进来的每个 key 给一组 query 用，乘法换成了 WMMA。`)
  if (tile && torch) parts.push(`${tile.name} 的速度是 torch 的 ${speedText(torch.ms, tile.ms)} 倍（$\\text{torch 的耗时} / \\text{它的耗时}$）。`)
  return parts.join('')
})

function load() {
  try {
    mine.value = parsePastedTable(pasted.value)
    problem.value = null
  } catch (error) {
    problem.value = error instanceof TableError
      ? { symptom: error.message, reason: error.reason, fix: error.fix }
      : { symptom: '读不了这份数据。', reason: `${(error as Error).message}。`, fix: '照原样复制 hg.rounds 打印的整张表，再试一次。' }
  }
}

function reset() {
  mine.value = null
  problem.value = null
}
</script>

<template>
  <section class="ab" :aria-labelledby="titleId">
    <header class="ab__head">
      <span class="ab__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ab__title">naive、库和自己写的，并排对比</strong>
      <span class="ab__tag">{{ mine ? '你的实测' : '账是算的 · 参考机器上测的' }}</span>
    </header>
    <p class="ab__rules">
      Notebook 动手第二、三段的 hg.rounds 表：{{ HANDS_ON.heads }} 个 head，<RichText :text="`$N = L = ${HANDS_ON.N}$，$d = ${HANDS_ON.d}$，`" />FP16，每一行先和参考答案比，对了再计时。上面是这一行的账，下面是中位数，横条按最慢的那一行画满。
    </p>

    <ul class="ab__rows" :aria-label="mine ? '你贴的表，每种写法一行' : '每种写法一行'">
      <li v-for="r in rows" :key="r.name" class="ab__row" :class="{ 'is-writes': r.writes === true }">
        <div class="ab__top">
          <strong class="ab__name" translate="no">{{ r.name }}</strong>
          <span v-for="tag in r.tags" :key="tag" class="ab__chip">{{ tag }}</span>
        </div>
        <span v-if="r.note" class="ab__note"><RichText :text="r.note" /></span>
        <div class="ab__line">
          <span class="ab__track" aria-hidden="true"><span v-if="r.ms !== null" class="ab__fill" :style="{ width: r.width }" /></span>
          <span class="ab__num">{{ r.text }}</span>
          <span class="ab__vs">{{ r.vs }}</span>
        </div>
      </li>
    </ul>

    <p class="ab__readout" aria-live="polite"><RichText :text="readout" /></p>

    <details class="ab__mine">
      <summary>换成你自己卡上的数据</summary>
      <p class="ab__how">{{ route === 'hip' ? 'HIP' : 'Triton' }} 版 Notebook 动手第三段 <code translate="no">rounds.add(…)</code> 打印的最后一张表（从「中位数 ms」那一行起），或者挑战「直接算」那张 <code translate="no">hg.compare</code> 的表，整张复制到下面。只在这一页里读，不存、不上传。</p>
      <label :for="pasteId" class="ab__paste-label">hg.rounds 或 hg.compare 打印的表</label>
      <textarea :id="pasteId" v-model="pasted" class="ab__paste" rows="6" spellcheck="false" />
      <div class="ab__actions">
        <button type="button" class="ab__btn" :disabled="!pasted.trim()" @click="load">读这份</button>
        <button v-if="mine" type="button" class="ab__btn" @click="reset">换回参考记录</button>
      </div>
      <p v-if="problem" class="ab__error" role="alert">
        <strong>{{ problem.symptom }}</strong>{{ problem.reason }}{{ problem.fix }}
      </p>
    </details>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签和贴数据的那一块同 3-6 的 RoundsBench。 */
.ab {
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

.ab__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ab__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ab__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ab__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ab__rules,
.ab__how {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.ab__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ab__row {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ab__row.is-writes {
  border-left: 3px solid var(--hg-error);
}

.ab__top {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 8px;
}

.ab__name {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.ab__chip {
  padding: 0 7px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ab__note {
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ab__line {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 6.5em 5.5em;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.ab__track {
  height: 10px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.ab__fill {
  display: block;
  height: 100%;
  min-width: 3px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-sky-ink);
}

.ab__num,
.ab__vs {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.ab__vs {
  color: var(--hg-ink-2);
}

.ab__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.ab__mine summary {
  cursor: pointer;
  font-size: 14px;
  font-weight: 600;
}

.ab__mine summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ab__mine[open] {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ab__paste-label {
  font-size: 13px;
  font-weight: 600;
}

.ab__paste {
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

.ab__paste:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 1px;
}

.ab__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.ab__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 14px;
  cursor: pointer;
}

.ab__btn:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.ab__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ab__error {
  margin: 0;
  padding: 8px 12px;
  border-left: 3px solid var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 13px;
}

.ab__error strong {
  margin-right: 4px;
}

@media (max-width: 640px) {
  .ab {
    padding: 16px;
  }

  .ab__line {
    grid-template-columns: minmax(0, 1fr) 6em 4.5em;
  }
}
</style>

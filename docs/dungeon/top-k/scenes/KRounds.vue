<script setup lang="ts">
/**
 * 副本「Top-K」题目里的一行（副本自己的 scenes，不用登记组件；按 rounds.ts 算，不跑模拟器）。
 *
 * 一行 12 个数、一组 4 个线程，找最大的 3 个。步进器选第几轮：上面这一行描出这一轮找到的数，之前敲掉的格子打叉；
 * 中间是每个线程手里的数和它自己最大的那一对，再往下是两两合的两步（隔 2 个、隔 1 个），一样大的时候写明列号小的赢；
 * 最后是到这一轮为止找到的数和列号。状态不只靠颜色：格子里写「敲掉」「这一轮」，句子里写数和列号。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { K, LANES, ROW, roundsOf, type Pair } from '../rounds.ts'

const titleId = `${useId()}-title`
const ROUNDS = roundsOf()
const round = ref(1)
const current = computed(() => ROUNDS[round.value - 1])

const pairText = (p: Pair) => (p.value === -Infinity ? '（-∞，没有数）' : `（${p.value}，第 ${p.col} 列）`)

const cells = computed(() => ROW.map((value, col) => ({
  value,
  col,
  lane: col % LANES,
  knocked: current.value.knocked.includes(col),
  winner: current.value.winner.col === col,
})))

const lanes = computed(() => current.value.lanes.map((s) => ({
  lane: s.lane,
  held: s.cols.map((c, i) => ({ col: c, text: s.values[i] === -Infinity ? '-∞' : String(s.values[i]) })),
  best: pairText(s.best),
})))

/** 两两合的每一步：哪两个线程合，合出哪一对；数一样大时注明列号小的赢。 */
const merges = computed(() => {
  const r = current.value
  let before = r.lanes.map((s) => s.best)
  return r.merges.map((m) => {
    const lines = m.pairs.map(([a, b]) => {
      const left = before[a]
      const right = before[b]
      const tie = left.value === right.value && left.value !== -Infinity
      return {
        key: `${a}-${b}`,
        text: `线程 ${a} 和 ${b}：${pairText(left)} 对 ${pairText(right)} → ${pairText(m.results[a])}`,
        tie,
      }
    })
    before = m.results
    return { d: m.d, lines }
  })
})

const found = computed(() => ROUNDS.slice(0, round.value).map((r) => r.winner))
const readout = computed(() => {
  const w = current.value.winner
  const list = found.value.map((p) => `${p.value}（第 ${p.col} 列）`).join('、')
  return `第 ${round.value} 轮找到 ${w.value}，在第 ${w.col} 列，管这一列的线程 ${w.col % LANES} 把它敲掉。到这一轮为止：${list}。`
})
const rowLabel = computed(() => `这一行：${ROW.map((v, c) => `第 ${c} 列 ${v}`).join('，')}。${readout.value}`)
</script>

<template>
  <section class="kr" :aria-labelledby="titleId">
    <header class="kr__head">
      <span class="kr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="kr__title">一行找 {{ K }} 轮</strong>
      <span class="kr__tag">示意</span>
    </header>
    <p class="kr__rules">一组 {{ LANES }} 个线程，线程 <RichText text="$t$" /> 手里是第 <RichText :text="`$t$、$t + ${LANES}$、$t + ${2 * LANES}$`" /> 列。每一轮先在自己手里找最大的，带上列号；再两两合，数大的赢，一样大时列号小的赢；最后敲掉找到的那一个。</p>

    <div class="kr__knobs">
      <Knob label="第几轮" :min="1" :max="K" unit="轮" v-model="round" />
    </div>

    <ol class="kr__row" role="img" :aria-label="rowLabel">
      <li
        v-for="cell in cells"
        :key="cell.col"
        class="kr__cell"
        :class="{ 'is-knocked': cell.knocked, 'is-winner': cell.winner }"
        aria-hidden="true"
      >
        <span class="kr__value">{{ cell.value }}</span>
        <span class="kr__col">第 {{ cell.col }} 列</span>
        <span class="kr__col">t{{ cell.lane }}</span>
        <span v-if="cell.knocked" class="kr__mark">敲掉</span>
        <span v-else-if="cell.winner" class="kr__mark">这一轮</span>
      </li>
    </ol>

    <div class="kr__lanes">
      <p class="kr__step">1. 每个线程先在自己手里找</p>
      <ul class="kr__list">
        <li v-for="l in lanes" :key="l.lane">
          线程 {{ l.lane }}：手里
          <template v-for="(h, i) in l.held" :key="h.col"><template v-if="i">、</template><code>{{ h.text }}</code></template>
          → 自己最大的 {{ l.best }}
        </li>
      </ul>
      <template v-for="(m, i) in merges" :key="m.d">
        <p class="kr__step">{{ i + 2 }}. 编号差 {{ m.d }} 的线程两两合</p>
        <ul class="kr__list">
          <li v-for="line in m.lines" :key="line.key">
            {{ line.text }}<span v-if="line.tie" class="kr__tie">一样大，列号小的赢</span>
          </li>
        </ul>
      </template>
    </div>

    <p class="kr__readout" aria-live="polite">{{ readout }}</p>
    <p class="kr__note">示意：一行 {{ ROW.length }} 个数、一组 {{ LANES }} 个线程。合完以后 {{ LANES }} 个线程手里是同一对，所以谁去敲掉都一样，这里由管那一列的线程敲。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同行求和与列求和的小表（WaveReads）。 */
.kr {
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

.kr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.kr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.kr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.kr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.kr__rules,
.kr__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.kr__row {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 4px;
  max-width: 720px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.kr__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  min-width: 0;
  padding: 6px 2px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: 6px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  text-align: center;
}

.kr__value {
  font-size: 17px;
  font-weight: 700;
}

.kr__col,
.kr__mark {
  color: var(--hg-ink-3);
  font-size: 11px;
  line-height: 1.2;
}

.kr__cell.is-knocked {
  border-style: dashed;
  background: var(--hg-surface-2);
}

.kr__cell.is-knocked .kr__value {
  color: var(--hg-ink-3);
  text-decoration: line-through;
}

.kr__cell.is-winner {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.kr__cell.is-winner .kr__mark {
  color: var(--hg-accent-ink);
  font-weight: 700;
}

.kr__lanes {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.kr__step {
  margin: 6px 0 0;
  font-weight: 700;
}

.kr__list {
  margin: 0;
  padding-left: 20px;
  font-size: 15px;
}

.kr__tie {
  margin-left: 8px;
  padding: 0 6px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-size: 12px;
  font-weight: 700;
}

.kr__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .kr {
    padding: 14px 12px;
  }

  .kr__row {
    grid-template-columns: repeat(6, minmax(0, 1fr));
  }
}
</style>

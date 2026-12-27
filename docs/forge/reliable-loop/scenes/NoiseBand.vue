<script setup lang="ts">
/**
 * 2-13 探索一「噪声有多大」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第一段：起点 bench 三次，每次一个新进程；
 * 再 loop.noise()，一个进程里让它和自己配对比 30 对。
 *
 * 一个旋钮「怎么比」：默认是 bench 三次两两比（能跑但不好），换成配对比 30 对；「换一组随机数」把种子加 1，「恢复默认」放回去。
 * 横轴都是「改进」(前 − 后) ÷ 前，正的是后一次「快了」；固定 −6% 到 +6%，超出两头的贴在头上、画成 ‹ ›。
 * bench 那一档一行一个比较；配对那一档一个点一对，点的上下位置只按先后错开，浅底是 ± 噪声带，实线是中位数。
 * 数全是模拟的（loop.ts 的 benchThrice、selfPairs）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { PAIRS, SIM, benchThrice, msText, pct, selfPairs } from '../loop.ts'

const titleId = `${useId()}-title`

type Mode = 'bench' | 'pair'
const MODE_OPTIONS = [
  { value: 'bench', label: 'bench 三次，各开一个新进程' },
  { value: 'pair', label: `一个进程里配对测 ${PAIRS} 对` },
]
/** 默认值「能跑但不好」（03 第 1 节）：分开 bench 三次两两比；默认的种子挑了一组三次有快有慢的随机数。 */
const DEFAULT = { mode: 'bench' as Mode, seed: 6 }
const mode = ref<Mode>(DEFAULT.mode)
const seed = ref(DEFAULT.seed)

const bench = computed(() => benchThrice(seed.value))
const self = computed(() => selfPairs(seed.value))

function reroll() {
  seed.value += 1
}

function reset() {
  mode.value = DEFAULT.mode
  seed.value = DEFAULT.seed
}

// ── 横轴 ──
/** 横轴两头：±6%。 */
const AXIS = 0.06
/** 一个改进在横轴上的位置（0 到 100），超出两头的贴在头上。 */
const pos = (gain: number) => Math.min(Math.max((gain + AXIS) / (2 * AXIS), 0), 1) * 100
const TICKS = ([[-0.06, '−6%'], [-0.03, '−3%'], [0, '0'], [0.03, '+3%'], [0.06, '+6%']] as const).map(([g, text]) => ({
  text,
  left: `${pos(g)}%`,
  edge: g === -AXIS ? 'start' : g === AXIS ? 'end' : '',
}))
const ZERO = { left: `${pos(0)}%` }

/** 超出横轴的点：贴在头上，写成 ‹ 或 ›。 */
function dot(gain: number) {
  const off = gain < -AXIS ? '‹' : gain > AXIS ? '›' : ''
  return { off, left: `${pos(gain)}%` }
}

const benchRows = computed(() => bench.value.compares.map((c) => ({
  key: `${c.from}-${c.to}`,
  label: `第 ${c.to} 次比第 ${c.from} 次`,
  text: `${pct(c.gain)}${c.gain > 0 ? '「快了」' : '「慢了」'}`,
  ...dot(c.gain),
})))

const pairDots = computed(() => self.value.gains.map((g, i) => ({ ...dot(g), top: `${6 + ((i * 37) % 29)}px` })))
const bandStyle = computed(() => {
  const band = self.value.spread.band
  return { left: `${pos(-band)}%`, width: `${pos(band) - pos(-band)}%` }
})
const medianStyle = computed(() => ({ left: `${pos(self.value.spread.median)}%` }))

const pairLabel = computed(() => {
  const s = self.value.spread
  return `同一份源码在一个进程里配对测 ${PAIRS} 对，每一对的改进：p10 ${pct(s.p10)}，中位数 ${pct(s.median)}，p90 ${pct(s.p90)}，噪声带 ±${pct(s.band, { sign: false })}（模拟）。`
})

// ── 解读 ──
/** 三次 bench 两两比，差得最多的那一对。 */
const widest = computed(() => bench.value.compares.reduce((a, b) => (Math.abs(b.gain) > Math.abs(a.gain) ? b : a)))

const readout = computed(() => {
  const w = widest.value
  const gap = pct(Math.abs(w.gain), { sign: false })
  if (mode.value === 'bench') {
    return [
      `源码一个字没改，三次 bench 两两一比，最大差了 ${gap}：第 ${w.to} 次比第 ${w.from} 次${w.gain > 0 ? '「快了」' : '「慢了」'}。`,
      '拿其中两次一比，就能「测出」快慢。三个进程碰上的条件不一样，每次 bench 的中位数跟着变。',
    ]
  }
  const s = self.value.spread
  const compare = Math.abs(w.gain) > s.band
    ? `同一组随机数里，三次 bench 两两比最大差了 ${gap}，比噪声带宽。`
    : '这组随机数里，三次 bench 碰巧挨得近。多换几组随机数再看：bench 两两的差跳得比噪声带厉害。'
  return [
    `配对测 ${PAIRS} 对：p10 ${pct(s.p10)}，p90 ${pct(s.p90)}，噪声带 ±${pct(s.band, { sign: false })}。八成配对的「改进」落在这个范围以内。`,
    `两次调用挨着跑，碰上的条件几乎一样，进程之间的差抵掉了，留下每次调用自己的出入。${compare}`,
  ]
})
</script>

<template>
  <section class="nb" :aria-labelledby="titleId">
    <header class="nb__head">
      <span class="nb__eyebrow" aria-hidden="true">NOISE</span>
      <strong :id="titleId" class="nb__title">同一份源码，自己和自己比</strong>
      <span class="nb__tag">模拟</span>
    </header>
    <p class="nb__rules">
      起点一个字不改。这是模拟：起点每次调用设成 {{ SIM.startMs }} ms 上下，进程和进程之间、调用和调用之间都有随机的出入。横轴是「改进」<RichText text="$\frac{\text{前} - \text{后}}{\text{前}}$，" />正的是后一次「快了」。
    </p>

    <div class="nb__knobs">
      <Knob label="怎么比" :options="MODE_OPTIONS" v-model="mode" />
    </div>
    <div class="nb__actions">
      <button type="button" class="nb__button" @click="reroll">换一组随机数</button>
      <button type="button" class="nb__button" @click="reset">恢复默认</button>
    </div>

    <div class="nb__plot">
      <template v-if="mode === 'bench'">
        <div v-for="row in benchRows" :key="row.key" class="nb__row">
          <span class="nb__name">{{ row.label }}</span>
          <div class="nb__track is-thin" role="img" :aria-label="`${row.label}：改进 ${row.text}（模拟）`">
            <span class="nb__zero" :style="ZERO" />
            <span class="nb__dot is-big" :class="{ 'is-off': row.off }" :style="{ left: row.left }">{{ row.off }}</span>
          </div>
          <span class="nb__value">{{ row.text }}</span>
        </div>
      </template>
      <div v-else class="nb__row">
        <span class="nb__name">{{ PAIRS }} 对</span>
        <div class="nb__track" role="img" :aria-label="pairLabel">
          <span class="nb__band" :style="bandStyle" />
          <span class="nb__zero" :style="ZERO" />
          <span
            v-for="(d, i) in pairDots"
            :key="i"
            class="nb__dot"
            :class="{ 'is-off': d.off }"
            :style="{ left: d.left, top: d.top }"
          >{{ d.off }}</span>
          <span class="nb__median" :style="medianStyle" />
        </div>
        <span class="nb__value">±{{ pct(self.spread.band, { sign: false }) }}</span>
      </div>
      <div class="nb__axis" aria-hidden="true">
        <span />
        <div class="nb__ticks">
          <span v-for="t in TICKS" :key="t.text" class="nb__tick" :class="t.edge && `is-${t.edge}`" :style="{ left: t.left }">{{ t.text }}</span>
        </div>
        <span />
      </div>
    </div>

    <table v-if="mode === 'bench'" class="nb__table">
      <caption>三次 bench 的耗时中位数（毫秒，模拟）</caption>
      <thead>
        <tr>
          <th v-for="(m, i) in bench.medians" :key="i" scope="col">第 {{ i + 1 }} 次</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td v-for="(m, i) in bench.medians" :key="i">{{ msText(m) }}</td>
        </tr>
      </tbody>
    </table>
    <table v-else class="nb__table">
      <caption>{{ PAIRS }} 对的「改进」（模拟）</caption>
      <thead>
        <tr>
          <th scope="col">p10</th>
          <th scope="col">中位数</th>
          <th scope="col">p90</th>
          <th scope="col">噪声带</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>{{ pct(self.spread.p10) }}</td>
          <td>{{ pct(self.spread.median) }}</td>
          <td>{{ pct(self.spread.p90) }}</td>
          <td class="is-band">±{{ pct(self.spread.band, { sign: false }) }}</td>
        </tr>
      </tbody>
    </table>

    <p class="nb__readout" aria-live="polite">
      <span v-for="(line, i) in readout" :key="i">{{ line }}</span>
    </p>

    <ul v-if="mode === 'pair'" class="nb__legend" aria-label="图例">
      <li><span class="nb__sw is-dot" aria-hidden="true" />一对的改进</li>
      <li><span class="nb__sw is-median" aria-hidden="true" />中位数</li>
      <li><span class="nb__sw is-band" aria-hidden="true" />± 噪声带：p10、p90 里离 0 远的那个</li>
      <li><span class="nb__sw is-zero" aria-hidden="true" />0：一样快</li>
    </ul>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「模拟」标签、旋钮区、次要按钮同 2-3 的噪声模拟器。 */
.nb {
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

.nb p {
  margin: 0;
}

.nb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.nb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.nb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.nb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.nb__rules {
  color: var(--hg-ink-2);
  font-size: 15px;
}

.nb__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.nb__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 10px;
}

.nb__button {
  min-height: 34px;
  padding: 0 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  transition: border-color var(--motion-instant) var(--motion-ease-out);
}

.nb__button:hover {
  border-color: var(--hg-accent);
}

.nb__button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* ---------- 横轴：左边一列写比的是谁，中间画点，右边写数；刻度行用同一套列宽 ---------- */

.nb__plot {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 13px;
}

.nb__row,
.nb__axis {
  display: grid;
  grid-template-columns: 8em minmax(0, 1fr) 8em;
  gap: 8px;
}

.nb__row {
  align-items: center;
}

.nb__name {
  color: var(--hg-ink-2);
  font-weight: 700;
}

.nb__value {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.nb__track {
  position: relative;
  isolation: isolate;
  height: 48px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.nb__track.is-thin {
  height: 26px;
}

/* ± 噪声带：浅底加两条边线。 */
.nb__band {
  position: absolute;
  top: 0;
  bottom: 0;
  box-sizing: border-box;
  border-right: 1px solid var(--hg-accent-ink);
  border-left: 1px solid var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

/* 0：一样快。虚线，和中位数的实线分开。 */
.nb__zero {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 1px dashed var(--hg-ink-3);
}

.nb__median {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 2px solid var(--hg-ink);
  transform: translateX(-50%);
}

/* 一个点：画在 ::before 上（半透明）；超出横轴的写成 ‹ ›，不画点。 */
.nb__dot {
  position: absolute;
  width: 7px;
  height: 7px;
  transform: translateX(-50%);
}

.nb__dot::before {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: 50%;
  background: var(--hg-ink-3);
  opacity: 0.7;
}

/* bench 那一档：一行一个比较，点大一些、实心，琥珀色。 */
.nb__dot.is-big {
  top: 50%;
  width: 12px;
  height: 12px;
  transform: translate(-50%, -50%);
}

.nb__dot.is-big::before {
  background: var(--hg-amber-ink);
  opacity: 1;
}

.nb__dot.is-off {
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--hg-amber-ink);
  font-size: 14px;
  font-weight: 700;
  line-height: 1;
}

.nb__dot.is-off::before {
  content: none;
}

.nb__axis {
  align-items: start;
  margin-top: -6px;
  color: var(--hg-ink-3);
}

.nb__ticks {
  position: relative;
  height: 22px;
}

.nb__tick {
  position: absolute;
  top: 0;
  padding-top: 5px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 16px;
  white-space: nowrap;
  transform: translateX(-50%);
}

.nb__tick::before {
  content: '';
  position: absolute;
  top: 0;
  left: 50%;
  width: 1px;
  height: 4px;
  background: var(--hg-border-strong);
}

/* 两头的刻度往里对齐，不伸出横轴。 */
.nb__tick.is-start {
  transform: none;
}

.nb__tick.is-start::before {
  left: 0;
}

.nb__tick.is-end {
  transform: translateX(-100%);
}

.nb__tick.is-end::before {
  right: 0;
  left: auto;
}

@media (max-width: 560px) {
  .nb {
    padding: 16px;
  }

  /* 手机上比的是谁写在横轴上面，数写在右边。 */
  .nb__row,
  .nb__axis {
    grid-template-columns: minmax(0, 1fr) 7.5em;
  }

  .nb__name {
    grid-column: 1 / -1;
  }

  .nb__axis > span:first-child {
    display: none;
  }
}

/* ---------- 表、解读、图例 ---------- */

.nb__table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 13px;
}

.nb__table caption {
  margin-bottom: 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
  text-align: left;
}

.nb__table th,
.nb__table td {
  padding: 4px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  background: transparent;
  text-align: right;
  white-space: nowrap;
}

.nb__table td {
  font-family: var(--hg-font-mono);
}

.nb__table td.is-band {
  font-weight: 700;
}

.nb__readout {
  font-size: 15px;
}

.nb__readout span {
  display: block;
}

.nb__readout span:first-child {
  font-weight: 600;
}

.nb__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
  list-style: none;
}

.nb__legend li {
  display: flex;
  align-items: center;
  gap: 6px;
}

.nb__sw {
  display: inline-block;
  flex: none;
  box-sizing: border-box;
}

.nb__sw.is-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--hg-ink-3);
}

.nb__sw.is-median {
  width: 2px;
  height: 16px;
  border-left: 2px solid var(--hg-ink);
}

.nb__sw.is-zero {
  width: 1px;
  height: 16px;
  border-left: 1px dashed var(--hg-ink-3);
}

.nb__sw.is-band {
  width: 14px;
  height: 10px;
  border-right: 1px solid var(--hg-accent-ink);
  border-left: 1px solid var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

@media (prefers-reduced-motion: reduce) {
  .nb__button {
    transition: none;
  }
}
</style>

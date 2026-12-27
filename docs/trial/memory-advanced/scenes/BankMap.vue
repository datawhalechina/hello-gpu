<script setup lang="ts">
/**
 * 3-5 探索二「bank 冲突」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：步长（相邻两个 lane 要的字隔几个，0–64）和按几个 bank 算（32 / 64）。一个 wave 的 32 个 lane 同一步各要一个
 * 4 字节的字：上面一排是 lane，下面一排是 bank，连线是第 lane 个 lane 要的字落在哪个 bank；bank 下面的柱子是它这一步要送
 * 几个字，颜色同 Notebook 里 hg.banks 的图（绿的一个，越多越红）。轮数、理想轮数用 memory.ts 的 bankStep（新手村模拟器的
 * analyzeLdsBanks，同 hg.banks 的模型）。默认隔 32 个：一列 32 个数的 tile 按列读就是这样。画面 aria-hidden，读数写同样的数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { BANK_MODELS, LANES, bankStep, heatLevel, roundsText, strideWords } from '../memory.ts'

const uid = useId()
const titleId = `${uid}-title`

const BANK_OPTIONS = BANK_MODELS.map((b) => ({ value: b, label: `${b} 个` }))
const stride = ref(32)
const banks = ref<number>(BANK_MODELS[0])

const words = computed(() => strideWords(stride.value))
const step = computed(() => bankStep(words.value, banks.value))
const otherBanks = computed(() => BANK_MODELS.find((b) => b !== banks.value) ?? banks.value)
const other = computed(() => bankStep(words.value, otherBanks.value))

/** 连线：从第 lane 个 lane 到它要的字所在的 bank（横坐标按 0–1 算，画在 1000 × 100 的框里）。 */
const links = computed(() => words.value.map((word, lane) => {
  const bank = word % banks.value
  return { lane, x1: ((lane + 0.5) / LANES) * 1000, x2: ((bank + 0.5) / banks.value) * 1000, level: heatLevel(step.value.perBank[bank]) }
}))
const bars = computed(() => step.value.perBank.map((count, bank) => ({ bank, count, level: heatLevel(count) })))
const bankTicks = computed(() => Array.from({ length: banks.value / 8 }, (_, i) => i * 8))

const readout = computed(() => {
  const { words: distinct, rounds, ideal, perBank } = step.value
  const tail = `按 ${otherBanks.value} 个 bank 算是 ${roundsText(other.value.rounds, other.value.ideal)}。`
  if (distinct === 1) {
    return `隔 0 个：${LANES} 个 lane 要同一个字。模型里同一个字只算一次，${roundsText(rounds, ideal)}（手册没写同一个字算不算冲突，这是模型的假设）。${tail}`
  }
  const hit = perBank.filter((n) => n > 0).length
  const worst = perBank.indexOf(rounds)
  const head = `隔 ${stride.value} 个字：${LANES} 个 lane 要 ${distinct} 个不同的字，落在 ${hit} 个 bank 上`
  if (rounds === 1) return `${head}，一个 bank 一个，${roundsText(rounds, ideal)}送完。${tail}`
  return `${head}；最挤的第 ${worst} 个 bank 要送 ${rounds} 个字，排 ${roundsText(rounds, ideal)}。${tail}`
})
</script>

<template>
  <section class="bm" :aria-labelledby="titleId">
    <header class="bm__head">
      <span class="bm__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bm__title">32 个 lane 落在哪些 bank</strong>
      <span class="bm__tag">按模型算</span>
    </header>
    <p class="bm__rules">一个 wave 的一条 LDS 指令：lane <RichText text="$i$" /> 要第 <RichText text="$i \times \text{步长}$" /> 个 4 字节的字，第 <RichText text="$w$" /> 个字在第 <RichText text="$w \bmod \text{bank 数}$" /> 个 bank。一轮里每个 bank 送一个字，同一个字几个 lane 一起要只算一次。</p>

    <div class="bm__knobs">
      <Knob label="步长：相邻两个 lane 隔几个字" :min="0" :max="64" unit="个" v-model="stride" />
      <Knob label="按几个 bank 算" :options="BANK_OPTIONS" v-model="banks" />
    </div>

    <figure class="bm__figure">
      <div class="bm__axis" aria-hidden="true"><span>lane 0</span><span>lane {{ LANES - 1 }}</span></div>
      <svg class="bm__svg" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
        <line
          v-for="l in links"
          :key="l.lane"
          class="bm__link"
          :class="`is-h${l.level}`"
          :x1="l.x1"
          :x2="l.x2"
          y1="0"
          y2="100"
        />
      </svg>
      <div class="bm__bars" aria-hidden="true" :style="{ gridTemplateColumns: `repeat(${banks}, minmax(0, 1fr))` }">
        <span v-for="b in bars" :key="b.bank" class="bm__bar" :title="`bank ${b.bank}：${b.count} 个字`">
          <span class="bm__fill" :class="`is-h${b.level}`" :style="{ height: `${(b.count / LANES) * 100}%` }" />
        </span>
      </div>
      <div class="bm__ticks" aria-hidden="true">
        <span v-for="t in bankTicks" :key="t" :style="{ left: `${(t / banks) * 100}%` }">{{ t }}</span>
      </div>
      <figcaption class="bm__caption">上：{{ LANES }} 个 lane；下：{{ banks }} 个 bank，柱子是这一步要送几个字（满格 {{ LANES }} 个）。绿色表示 1 个，越多越红。</figcaption>
    </figure>

    <p class="bm__readout" aria-live="polite">{{ readout }}</p>
    <p class="bm__note">一个 wave 的一条指令一次能用 {{ BANK_MODELS[0] }} 个还是 {{ BANK_MODELS[1] }} 个 bank，手册没写，所以两种都算；哪种对得上你的卡，看 Notebook 里的实测。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-4 的场景。 */
.bm {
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

.bm__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bm__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bm__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bm__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bm__rules,
.bm__note,
.bm__caption {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.bm__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.bm__figure {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin: 0;
}

.bm__axis {
  display: flex;
  justify-content: space-between;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.bm__svg {
  display: block;
  width: 100%;
  height: 96px;
  border-top: 3px solid var(--hg-border-strong);
}

.bm__link {
  stroke-width: 1.5;
  vector-effect: non-scaling-stroke;
}

.bm__bars {
  display: grid;
  gap: 1px;
  height: 64px;
  border-top: 3px solid var(--hg-border-strong);
}

.bm__bar {
  display: flex;
  align-items: flex-start;
  min-width: 0;
  background: var(--hg-surface-2);
}

.bm__fill {
  width: 100%;
  min-height: 0;
}

.bm__fill.is-h1,
.bm__fill.is-h2,
.bm__fill.is-h3,
.bm__fill.is-h4,
.bm__fill.is-h5,
.bm__fill.is-h6,
.bm__fill.is-h7 {
  min-height: 4px;
}

.bm__ticks {
  position: relative;
  height: 16px;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.bm__ticks span {
  position: absolute;
}

/* 热力：绿的一个，越多越红（同 hg.banks 的图，颜色走主题）。 */
.is-h1 {
  stroke: var(--hg-group-1);
  background: var(--hg-group-1);
}

.is-h2 {
  stroke: var(--hg-amber);
  background: var(--hg-amber);
}

.is-h3 {
  stroke: var(--hg-group-3);
  background: var(--hg-group-3);
}

.is-h4 {
  stroke: color-mix(in srgb, var(--hg-group-3) 50%, var(--hg-error));
  background: color-mix(in srgb, var(--hg-group-3) 50%, var(--hg-error));
}

.is-h5 {
  stroke: var(--hg-error);
  background: var(--hg-error);
}

.is-h6,
.is-h7 {
  stroke: color-mix(in srgb, var(--hg-error) 70%, var(--hg-ink));
  background: color-mix(in srgb, var(--hg-error) 70%, var(--hg-ink));
}

.bm__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

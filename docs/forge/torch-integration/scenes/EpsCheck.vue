<script setup lang="ts">
/**
 * 2-11 探索三「换进小模型」（关卡自己的 scenes，不用登记组件）：kernel 写死 ε = 1e-5，换进去的模型要是用别的 ε，
 * 同一行的输出差多少，Notebook 换进模型那一步的校验（rtol = atol = 1e-4）查不查得出来。
 *
 * 旋钮一选原模型的 ε，旋钮二选这一行的均方根。相对差按 integration.ts 的 epsGap 用公式算，不是模拟；画在对数刻度上，
 * 标出 FP32 舍入的量级和校验的门槛（|y| 取 1 时是 atol + rtol）。默认 ε 对不上、均方根 1（同 randn）：
 * 校验照样过，看着对，其实没对上（03 第 1 节「能跑但不好」）。
 */
import { computed, ref, useId } from 'vue'
import { plainText } from '@course/richText.ts'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { sig } from '../../roofline/roofline.ts'
import {
  CHECK_TOL, FP32_STEP, KERNEL_EPS, MODEL_EPS_DEFAULT, MODEL_EPS_OPTIONS, RMS_DEFAULT, RMS_OPTIONS, caughtBelow, epsGap,
  passesCheck,
} from '../integration.ts'

const titleId = `${useId()}-title`

/** 10 的整数次幂，写进公式里：1e-5 → 10^{-5}。 */
function powerTex(value: number): string {
  return `10^{${Math.round(Math.log10(value))}}`
}

/** 相对差：1% 以上写百分数，更小的写成 a × 10ⁿ 的公式。 */
function gapText(value: number): string {
  if (value >= 0.01) return `${sig(value * 100, 2)}%`
  const power = 10 ** Math.floor(Math.log10(value))
  return `$${sig(value / power, 2)} \\times ${powerTex(power)}$`
}

const TOL = CHECK_TOL.atol + CHECK_TOL.rtol
const EDGE = sig(caughtBelow(MODEL_EPS_OPTIONS[1]), 2)

const epsOptions = MODEL_EPS_OPTIONS.map((value) => ({
  value,
  label: value === KERNEL_EPS ? `$${powerTex(value)}$（同 kernel）` : `$${powerTex(value)}$（RMSNorm 类的默认值）`,
}))
const rmsOptions = RMS_OPTIONS.map((value) => ({ value, label: value === 1 ? '1（同 randn）' : String(value) }))
const modelEps = ref<number>(MODEL_EPS_DEFAULT)
const rms = ref<number>(RMS_DEFAULT)

const gap = computed(() => epsGap(rms.value, modelEps.value))
const same = computed(() => modelEps.value === KERNEL_EPS)
const passed = computed(() => passesCheck(gap.value))
const meanSquare = computed(() => {
  const m = rms.value * rms.value
  return m === 1 ? '1' : powerTex(m)
})

// 对数刻度：1e-8 到 1。ε 一样时差的只是舍入，点画在 FP32 舍入那里。
const AXIS = { from: -8, to: 0 }
const TICKS = [-8, -6, -4, -2, 0].map((e) => ({ e, text: e === 0 ? '$1$' : `$10^{${e}}$` }))
function at(value: number): string {
  const x = (Math.log10(value) - AXIS.from) / (AXIS.to - AXIS.from)
  return `${(Math.min(Math.max(x, 0), 1) * 100).toFixed(2)}%`
}
const dot = computed(() => at(same.value ? FP32_STEP : gap.value))

const readout = computed(() => {
  if (same.value) {
    return '两边的 $\\varepsilon$ 一样，算的是同一个公式，只差求平方和的先后：舍入的量级在 $10^{-7}$ 上下。校验 ✓，这一次是真对上了。'
  }
  if (passed.value) {
    return `$\\varepsilon$ 差了十倍，这一行只差 ${gapText(gap.value)}，比门槛 ${gapText(TOL)} 小得多，校验 ✓。`
      + `可常数确实没对上：均方根比 ${EDGE} 小的行才查得出来，randn 的均方根在 1 上下。`
  }
  return `这一行的 $\\operatorname{mean}(x^2)$ 是 $${meanSquare.value}$，$\\varepsilon$ 在它面前不再可以忽略：$\\varepsilon$ 差十倍，输出差 ${gapText(gap.value)}，校验 ✗。`
    + '激活越小，$\\varepsilon$ 越要紧。'
})
</script>

<template>
  <section class="ec" :aria-labelledby="titleId">
    <header class="ec__head">
      <span class="ec__eyebrow" aria-hidden="true">CHECK</span>
      <strong :id="titleId" class="ec__title"><RichText text="$\varepsilon$ 对不上，校验查得出来吗" /></strong>
      <span class="ec__tag">按公式算</span>
    </header>
    <p class="ec__rules">
      <RichText :text="`kernel 里写死 $\\varepsilon = ${powerTex(KERNEL_EPS)}$。换进去的模型要是用别的 $\\varepsilon$，同一行的输出差多少？门槛同 Notebook 换进模型那一步：rtol 和 atol 都是 $${powerTex(CHECK_TOL.rtol)}$。`" />
    </p>

    <div class="ec__knobs">
      <Knob label="原模型的 $\varepsilon$" code="eps" :options="epsOptions" v-model="modelEps" />
      <Knob label="这一行的均方根 $\sqrt{\operatorname{mean}(x^2)}$" :options="rmsOptions" v-model="rms" />
    </div>

    <dl class="ec__formula">
      <div>
        <dt>换上的 Norm</dt>
        <dd><RichText :text="`$\\dfrac{x}{\\sqrt{m + ${powerTex(KERNEL_EPS)}}} \\cdot w$`" /></dd>
      </div>
      <div>
        <dt>原来的 Norm</dt>
        <dd><RichText :text="`$\\dfrac{x}{\\sqrt{m + ${powerTex(modelEps)}}} \\cdot w$`" /></dd>
      </div>
      <div>
        <dt>这一行</dt>
        <dd><RichText :text="`$m = \\operatorname{mean}(x^2) = ${meanSquare}$`" /></dd>
      </div>
    </dl>

    <figure class="ec__gauge" :aria-label="plainText(`两个输出的相对差：${same ? '只差舍入' : gapText(gap)}；校验的门槛 ${gapText(TOL)}`)">
      <div class="ec__track" aria-hidden="true">
        <span class="ec__zone" :style="{ left: at(TOL) }" />
        <span class="ec__mark is-round" :style="{ left: at(FP32_STEP) }"><span>舍入</span></span>
        <span class="ec__mark is-tol" :style="{ left: at(TOL) }"><span>门槛</span></span>
        <span class="ec__dot" :class="{ 'is-caught': !passed }" :style="{ left: dot }" />
      </div>
      <div class="ec__ticks" aria-hidden="true">
        <span v-for="t in TICKS" :key="t.e" :style="{ left: at(10 ** t.e) }"><RichText :text="t.text" /></span>
      </div>
      <figcaption class="ec__caption">两个输出的相对差（对数刻度）。门槛右边是校验查得出来的。</figcaption>
    </figure>

    <p class="ec__result" :class="passed ? 'is-pass' : 'is-fail'">
      <span aria-hidden="true">{{ passed ? '✓' : '✗' }}</span>
      <span><RichText :text="`相对差 ${same ? '只差舍入' : gapText(gap)}：${passed ? '校验过了' : '校验查得出来'}`" /></span>
    </p>
    <p class="ec__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="ec__verdict"><RichText text="Notebook 的校验用 randn，均方根在 1 上下：$\varepsilon$ 差十倍也全是 ✓。换算子时，$\varepsilon$ 这类常数照模型的配置对上，别指望校验替你查。" /></p>
    <p class="ec__note">只看一个 Norm 的一行，<RichText text="$y$" /> 的大小取 1；换进整个模型以后，差别还要经过后面几层。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-7 到 2-10 的场景。 */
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

.ec__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ec__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ec__formula {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
}

@media (max-width: 640px) {
  .ec__formula {
    grid-template-columns: minmax(0, 1fr);
  }
}

.ec__formula div {
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ec__formula dt {
  color: var(--hg-ink-3);
  font-size: 12px;
  font-weight: 700;
}

.ec__formula dd {
  margin: 4px 0 0;
  font-size: 16px;
}

/* ---------- 对数刻度：门槛右边的一段是「查得出来」 ---------- */

.ec__gauge {
  margin: 0;
  padding: 26px 14px 0;
}

.ec__track {
  position: relative;
  height: 14px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  box-shadow: inset 0 0 0 var(--hg-border-width) var(--hg-border);
}

.ec__zone {
  position: absolute;
  top: 0;
  right: 0;
  bottom: 0;
  border-radius: 0 var(--hg-radius-tag) var(--hg-radius-tag) 0;
  background: repeating-linear-gradient(45deg, var(--hg-error-soft) 0 4px, transparent 4px 8px);
}

.ec__mark {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 0;
  border-left: 2px solid var(--hg-ink-3);
}

.ec__mark.is-tol {
  border-left-color: var(--hg-error);
}

.ec__mark span {
  position: absolute;
  bottom: calc(100% + 2px);
  left: 0;
  transform: translateX(-50%);
  color: var(--hg-ink-2);
  font-size: 12px;
  white-space: nowrap;
}

.ec__dot {
  position: absolute;
  top: 50%;
  width: 16px;
  height: 16px;
  border: 2px solid var(--hg-surface);
  border-radius: 50%;
  background: var(--hg-accent-ink);
  transform: translate(-50%, -50%);
  transition: left 120ms ease;
}

.ec__dot.is-caught {
  border-radius: 3px;
  background: var(--hg-error);
}

@media (prefers-reduced-motion: reduce) {
  .ec__dot {
    transition: none;
  }
}

.ec__ticks {
  position: relative;
  height: 20px;
  margin-top: 4px;
}

.ec__ticks span {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  color: var(--hg-ink-3);
  font-size: 13px;
  white-space: nowrap;
}

.ec__caption {
  margin-top: 4px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.ec__result {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
}

.ec__result.is-pass {
  color: var(--hg-accent-ink);
}

.ec__result.is-fail {
  color: var(--hg-error-ink);
}

.ec__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

.ec__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.ec__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .ec {
    padding: 16px;
  }
}
</style>

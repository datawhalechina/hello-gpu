<script setup lang="ts">
/**
 * 3-8 探索二「低精度换来了什么」（关卡自己的 scenes，不用登记组件）。
 *
 * 六种格式一行一个：位数（符号、指数、尾数）、最大的数、1 附近的间隔，选一个数存进去再读出来是几（matrix.ts 的 roundTo，
 * 同 PyTorch 的 .to()），参考机器上两个标准正态矩阵相乘的相对误差和耗时（这一关 HIP 版参考记录里 hg.formats 打印的，
 * matrix.ts 的 HERE；Triton 版跑的是同一段代码），RX 9070 XT 产品页的峰值（BF16 产品页没写，按 GPUOpen 的每时钟吞吐推算）。
 * 一个旋钮：存哪个数。峰值的横条只是画面（aria-hidden），旁边写了数。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import {
  FORMATS, HERE, PER_CLOCK, STORE_CHOICES, errorText, formatById, maxOf, minSubnormalOf, numText, peakOf, errorTex, roundTo,
  spacingAtOne, speedText, storedText, type Format,
} from '../matrix.ts'

const uid = useId()
const titleId = `${uid}-title`

/** 矩阵乘的误差和耗时：这一关 HIP 版的参考记录（两条路线这一段跑的是同一段 hg.formats）。 */
const RUN = HERE.hip
const RUN_HREF = withBase(archiveHref(RUN.entry))
const REF_NAME = HARDWARE_DEVICES['rx-9070-xt'].name
const N = RUN.formats.n
const FP32_MS = RUN.formats.rows.FP32.ms

const LABELS: Record<number, string> = { 3_000_000: '300 万' }
const VALUE_OPTIONS = STORE_CHOICES.map((v) => ({ value: v, label: LABELS[v] ?? String(v) }))
const value = ref<number>(70000)

/** BF16：产品页没写；GPUOpen 的表里 RX 9070 XT 每个 CU 每个时钟 BF16 和 FP16 一样多，按 CU 数和加速频率推算。 */
const RDNA4 = PER_CLOCK[PER_CLOCK.length - 1]
const BF16_PEAK = peakOf(RDNA4.bf16)

const peakValue = (f: Format) => (f.peak ? (f.peak.value as number) : f.id === 'BF16' ? BF16_PEAK : 0)
const PEAK_MAX = Math.max(...FORMATS.map(peakValue))

const FP16 = formatById('FP16')
const BF16 = formatById('BF16')

const rows = computed(() => FORMATS.map((f) => {
  const stored = f.bits ? roundTo(f, value.value) : null
  const max = f.bits ? storedText(maxOf(f)) : '127'
  let storedLine: string
  if (!stored) storedLine = '要先缩放：`hg.formats` 按绝对值最大的数缩放到 127 再取整'
  else if (stored.value === null) storedLine = `存不下：超出最大的 ${max}（没有 inf）`
  else if (stored.overflow) storedLine = `inf：超出最大的 ${max}`
  else if (stored.underflow) storedLine = `0：比最小的次正规数（${storedText(minSubnormalOf(f))}）的一半还小`
  else {
    const error = Math.abs(stored.value - value.value) / Math.abs(value.value)
    storedLine = `${storedText(stored.value)}（${error === 0 ? '一点不差' : `差 ${errorText(error)}`}）`
  }
  const peak = peakValue(f)
  const run = RUN.formats.rows[f.id]
  return {
    format: f,
    bits: f.bits,
    max,
    // 1 和比它大的下一个数差 2 的「负尾数位数」次方
    spacing: f.bits ? `$2^{${-f.bits.man}} \\approx ${spacingAtOne(f) < 0.001 ? errorTex(spacingAtOne(f)) : numText(spacingAtOne(f))}$` : '1',
    storedLine,
    error: errorText(run.error),
    time: f.id === 'FP32' ? `${run.ms} ms` : `${run.ms} ms（速度是 FP32 的 ${speedText(FP32_MS, run.ms)} 倍）`,
    peakText: f.peak ? formatParam(f.peak) : `≈ ${Math.round(peak)} TFLOPS（推算）`,
    peakWidth: `${(peak / PEAK_MAX) * 100}%`,
  }
}))

const readout = computed(() => {
  const v = value.value
  const name = LABELS[v] ?? String(v)
  const fp16 = roundTo(FP16, v)
  const bf16 = roundTo(BF16, v)
  if (fp16.overflow && bf16.value !== null && !bf16.overflow) {
    return `${name}：FP16 装不下（最大 65504），BF16 装得下，存成 ${storedText(bf16.value)}。两种都是 16 位：BF16 把 FP16 的 3 位尾数换成了指数。`
  }
  if (fp16.value !== null && bf16.value !== null && fp16.value !== bf16.value) {
    return `${name}：FP16 存成 ${storedText(fp16.value)}，BF16 存成 ${storedText(bf16.value)}。尾数 10 位对 7 位：BF16 在 1 附近的间隔是 FP16 的 8 倍。`
  }
  return `${name}：两种 16 位的格式存得一样；FP8、BF8 的尾数只有 3 位和 2 位，差得多。`
})
</script>

<template>
  <section class="fl" :aria-labelledby="titleId">
    <header class="fl__head">
      <span class="fl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="fl__title">六种格式：位数、范围、误差和速度</strong>
      <span class="fl__tag">存数是算的 · 峰值出自产品页 · 误差和耗时是参考机器上测的</span>
    </header>
    <p class="fl__rules">每一行一种格式：<RichText text="$A$、" /><RichText text="$B$" /> 用它存，一个数存进去再读出来是几；参考机器上矩阵乘的误差、耗时和产品页的峰值写在后面。WMMA 的累加都用 FP32（INT8 用 32 位整数）。</p>

    <div class="fl__knobs">
      <Knob label="存哪个数" :options="VALUE_OPTIONS" v-model="value" />
    </div>

    <ul class="fl__rows" aria-label="六种格式，一种一行">
      <li v-for="r in rows" :key="r.format.id" class="fl__row" :class="{ 'is-vector': !r.format.wmma }">
        <div class="fl__name">
          <strong>{{ r.format.name }}</strong>
          <small>{{ r.format.wmma ? 'WMMA 支持' : 'WMMA 不支持，只有向量运算' }}</small>
        </div>
        <div v-if="r.bits" class="fl__bits" :aria-label="`1 位符号、${r.bits.exp} 位指数、${r.bits.man} 位尾数`">
          <span class="fl__seg is-sign" :style="{ flexGrow: 1 }" aria-hidden="true">1</span>
          <span class="fl__seg is-exp" :style="{ flexGrow: r.bits.exp }" aria-hidden="true">{{ r.bits.exp }}</span>
          <span class="fl__seg is-man" :style="{ flexGrow: r.bits.man }" aria-hidden="true">{{ r.bits.man }}</span>
        </div>
        <div v-else class="fl__bits" aria-label="8 位整数">
          <span class="fl__seg is-int" :style="{ flexGrow: 8 }" aria-hidden="true">8 位整数</span>
        </div>
        <dl class="fl__facts">
          <div><dt>最大</dt><dd><RichText :text="r.max" /></dd></div>
          <div><dt>1 附近的间隔</dt><dd><RichText :text="r.spacing" /></dd></div>
          <div class="is-wide"><dt>存 {{ value }}</dt><dd><RichText :text="r.storedLine" /></dd></div>
          <div><dt>矩阵乘的误差</dt><dd><RichText :text="r.error" /></dd></div>
          <div class="is-wide"><dt><RichText :text="`$${N}^3$`" /> 的耗时</dt><dd>{{ r.time }}</dd></div>
          <div class="is-wide">
            <dt>峰值</dt>
            <dd class="fl__peak">
              <span class="fl__track" aria-hidden="true"><span class="fl__fill" :style="{ width: r.peakWidth }" /></span>
              <span>{{ r.peakText }}<small>（{{ r.format.peakNote }}）</small></span>
            </dd>
          </div>
        </dl>
      </li>
    </ul>

    <p class="fl__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="fl__note">
      位数和范围按 ISA 7.5 节和 IEEE 754；存数先存成 FP32，再就近舍入（一样近取偶数），同 PyTorch 的 .to()。「矩阵乘的误差」和耗时出自这一关的<a :href="RUN_HREF">参考记录</a>（{{ REF_NAME }}，HIP 版；Triton 版跑的是同一段 hg.formats）：两个 {{ N }} × {{ N }} 的标准正态矩阵，误差和按 FP64 乘的结果比，FP8、BF8、INT8 先按绝对值最大的数缩放；你的卡上以 Notebook 打印的为准。峰值是 RX 9070 XT 产品页的标称值，BF16 按 GPUOpen 的每时钟吞吐（和 FP16 一样）推算。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4 到 3-7 的场景。 */
.fl {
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

.fl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.fl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.fl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.fl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fl__rules,
.fl__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.fl__note {
  font-size: 12px;
}

.fl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.fl__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.fl__row {
  display: grid;
  grid-template-columns: 9em minmax(0, 1fr);
  gap: 8px 16px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fl__name {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 14px;
}

.fl__name small {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fl__bits {
  display: flex;
  align-self: center;
  min-width: 0;
  height: 22px;
  overflow: hidden;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.fl__seg {
  display: flex;
  flex-basis: 0;
  align-items: center;
  justify-content: center;
  min-width: 14px;
  color: #fff;
  font-weight: 700;
}

.fl__seg.is-sign {
  background: var(--hg-ink-2);
}

.fl__seg.is-exp {
  background: var(--hg-group-4);
}

.fl__seg.is-man {
  background: var(--hg-group-1);
}

.fl__seg.is-int {
  background: var(--hg-group-3);
}

.fl__facts {
  display: grid;
  grid-column: 1 / -1;
  grid-template-columns: repeat(auto-fit, minmax(9em, 1fr));
  gap: 4px 16px;
  margin: 0;
  font-size: 13px;
}

.fl__facts > div {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.fl__facts > div.is-wide {
  grid-column: span 2;
}

.fl__facts dt {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fl__facts dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  overflow-wrap: anywhere;
}

.fl__peak {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.fl__peak small {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-body);
}

.fl__track {
  display: block;
  height: 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.fl__fill {
  display: block;
  height: 100%;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-sky-ink);
}

.fl__row.is-vector .fl__fill {
  background: var(--hg-ink-3);
}

.fl__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 560px) {
  .fl__row {
    grid-template-columns: minmax(0, 1fr);
  }

  .fl__facts > div.is-wide {
    grid-column: 1 / -1;
  }
}
</style>

<script setup lang="ts">
/**
 * 试炼场 Boss 探索三「先换一版进模型」（关卡自己的 scenes，不用登记组件）：对应 Notebook 动手第三段的 task.ab(start)。
 *
 * 旋钮一是换进去的 RMSNorm 比模型的写法快几倍（两档按字节算：boss.ts 的 bytesSpeedup），旋钮二是 RMSNorm 占前向多少
 * （这一关参考记录里 profile 的读数、2-11 参考记录里的小模型），旋钮三是每次前向的抖动（模拟的设定值）。前向的改进按阿姆达尔定律算
 * （forwardGain），再模拟 30 轮前向 A/B（abRounds），噪声带、配对改进的中位数和结论同 trialboss._paired_stats（abStats）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { data as archive } from '@course/labArchive.data.ts'
import { stageById } from '@course/outline.ts'
import { sig } from '../../../forge/roofline/roofline.ts'
import {
  PAIRS, VERDICT_TEXT, abRounds, abStats, amdahl, anchorsFrom, bytesSpeedup, forwardGain, integrationShares, pct, profileFrom, rowOf,
} from '../boss.ts'
import { data as REF } from '../reference.data.ts'

const titleId = `${useId()}-title`
const INTEGRATION = stageById('forge-torch-integration')

const anchors = anchorsFrom(archive.entries)
const MEASURED_SHARE = rowOf(profileFrom(REF.profile.sites, REF.profile.peak), 'rms_norm').share
const REAL_SHARE = integrationShares(anchors).share
const START_K = bytesSpeedup('start')
const ONE_K = bytesSpeedup('one')

const SPEEDUPS: Readonly<Record<string, number>> = { slight: 1.2, start: START_K, one: ONE_K, none: Infinity }
const SPEEDUP_OPTIONS = [
  { value: 'slight', label: '1.2×' },
  { value: 'start', label: `${START_K.toFixed(2)}×` },
  { value: 'one', label: `${ONE_K.toFixed(2)}×` },
  { value: 'none', label: '拿掉' },
]
const SHARES: Readonly<Record<string, number>> = { small: 0.02, measured: MEASURED_SHARE, real: REAL_SHARE }
const SHARE_OPTIONS = [
  { value: 'small', label: pct(0.02, { sign: false }) },
  { value: 'measured', label: pct(MEASURED_SHARE, { sign: false }) },
  { value: 'real', label: pct(REAL_SHARE, { sign: false }) },
]
const JITTERS = [0.002, 0.01, 0.03]
const JITTER_OPTIONS = JITTERS.map((j) => ({ value: j, label: `±${Number((j * 100).toPrecision(2))}%` }))

// 默认：换上读两遍 x 的起点，RMSNorm 占参考记录量的那么多，机器抖得厉害：改进是真的，可测不出来（能跑但不好）。
const speedup = ref('start')
const share = ref('measured')
const jitter = ref(0.03)

const k = computed(() => SPEEDUPS[speedup.value])
const s = computed(() => SHARES[share.value])
const gain = computed(() => forwardGain(s.value, k.value))
const stats = computed(() => abStats(abRounds(gain.value, jitter.value)))

const formula = computed(() => {
  const times = `前向快 ${sig(amdahl(s.value, k.value), 4)} 倍`
  if (!Number.isFinite(k.value)) return `RMSNorm 整个拿掉：前向的改进最多就是它占的 ${pct(s.value, { sign: false })}（${times}）`
  return `$\\text{前向的改进} = ${pct(s.value, { sign: false })} \\times \\left(1 - \\frac{1}{${sig(k.value)}}\\right) = ${pct(gain.value, { sign: false })}$（${times}）`
})

// ── 散点：上一条原模型自己和自己比，下一条换上的比原模型；阴影是噪声带。横轴两头是 ±range，用百分比定位，点的大小不随宽度缩放 ──
const range = computed(() => {
  const all = [...stats.value.noiseGains, ...stats.value.gains, stats.value.noise].map(Math.abs)
  return Math.max(0.01, ...all) * 1.1
})
/** 一个改进在横轴上的位置（百分数）：两头各留 3%，点不贴边。 */
const at = (value: number) => 3 + ((value + range.value) / (2 * range.value)) * 94
const strips = computed(() => [
  { key: 'noise', name: '原模型自己和自己比', dots: stats.value.noiseGains.map(at), median: null },
  { key: 'swap', name: '换上的和原模型比', dots: stats.value.gains.map(at), median: at(stats.value.gain) },
])
const band = computed(() => ({ left: `${at(-stats.value.noise)}%`, width: `${at(stats.value.noise) - at(-stats.value.noise)}%` }))
const ticks = computed(() => [-range.value, 0, range.value].map((v) => (v === 0 ? '0' : pct(v))))
const plotLabel = computed(() => `${PAIRS} 轮的配对改进：原模型自己和自己比的落在 ±${pct(stats.value.noise, { sign: false })} 里；换上的和原模型比，中位数 ${pct(stats.value.gain)}，${VERDICT_TEXT[stats.value.verdict]}`)

const readout = computed(() => {
  const st = stats.value
  const head = `配对改进的中位数 ${pct(st.gain)}，噪声带 ±${pct(st.noise, { sign: false })}：判「${VERDICT_TEXT[st.verdict]}」。`
  if (st.verdict === 'faster') {
    const what = Number.isFinite(k.value)
      ? `kernel 快了 ${sig(k.value)} 倍，前向只快 ${pct(gain.value, { sign: false })}`
      : `RMSNorm 整个拿掉，前向也只快 ${pct(gain.value, { sign: false })}`
    return `${head}★3 看的就是这一句。${what}：RMSNorm 只占前向的 ${pct(s.value, { sign: false })}。`
  }
  if (st.verdict === 'same') {
    return `${head}改进是真的（模拟里设的是 ${pct(gain.value, { sign: false })}），可每次前向抖得比它还大，${PAIRS} 轮分不出来。让 kernel 再快一截，或者先让机器安静下来（关掉卡上别的程序），噪声带才会比改进小。`
  }
  return `${head}模拟里设的改进是 ${pct(gain.value)}，${PAIRS} 轮碰巧测成了变慢：噪声带太宽时，结论会跟着抖。`
})
</script>

<template>
  <section class="ab" :aria-labelledby="titleId">
    <header class="ab__head">
      <span class="ab__eyebrow" aria-hidden="true">A/B</span>
      <strong :id="titleId" class="ab__title">换进模型，前向快了多少</strong>
      <span class="ab__tag">模拟 · {{ PAIRS }} 轮</span>
    </header>
    <p class="ab__rules">
      kernel 快 <RichText text="$k$" /> 倍，前向快多少还看它占前向多少<RichText text="（$s$）。" /><RichText text="$k$" /> 的两档按字节算：{{ START_K.toFixed(2) }}× 是读两遍 <code>x</code>、第二遍仍从显存读的起点，{{ ONE_K.toFixed(2) }}× 是只读一遍的版本。<RichText text="$s$" /> 的两档：{{ pct(MEASURED_SHARE, { sign: false }) }} 是这一关参考记录的 profile 里 RMSNorm 占的，{{ pct(REAL_SHARE, { sign: false }) }} 是 {{ INTEGRATION.code }} 关参考记录里那个小模型拿掉 Norm 后变快的比例。抖动是模拟的设定值。
    </p>

    <div class="ab__knobs">
      <Knob label="换进去的 RMSNorm 快几倍（$k$）" :options="SPEEDUP_OPTIONS" v-model="speedup" />
      <Knob label="RMSNorm 占前向（$s$）" :options="SHARE_OPTIONS" v-model="share" />
      <Knob label="每次前向的抖动" :options="JITTER_OPTIONS" v-model="jitter" />
    </div>

    <p class="ab__formula"><RichText :text="formula" /></p>

    <figure class="ab__plot">
      <div class="ab__strips" role="img" :aria-label="plotLabel">
        <div v-for="strip in strips" :key="strip.key" class="ab__strip">
          <span class="ab__strip-name" aria-hidden="true">{{ strip.name }}</span>
          <span class="ab__track" aria-hidden="true">
            <span class="ab__band" :style="band" />
            <span class="ab__zero" :style="{ left: `${at(0)}%` }" />
            <span v-for="(x, i) in strip.dots" :key="i" class="ab__dot" :class="`is-${strip.key}`" :style="{ left: `${x}%`, top: `${50 + ((i % 3) - 1) * 22}%` }" />
            <span v-if="strip.median !== null" class="ab__median" :style="{ left: `${strip.median}%` }" />
          </span>
        </div>
        <p class="ab__ticks" aria-hidden="true"><span v-for="t in ticks" :key="t">{{ t }}</span></p>
      </div>
      <figcaption class="ab__caption">每个点是一轮的配对改进 <RichText text="$\frac{\text{原} - \text{换上}}{\text{原}}$；" />阴影是噪声带，竖线是中位数。</figcaption>
    </figure>

    <dl class="ab__stats" aria-live="polite">
      <div><dt>设定的前向改进</dt><dd>{{ pct(gain) }}</dd></div>
      <div><dt>配对改进的中位数</dt><dd>{{ pct(stats.gain) }}</dd></div>
      <div><dt>噪声带</dt><dd>±{{ pct(stats.noise, { sign: false }) }}</dd></div>
      <div><dt>结论</dt><dd :class="`is-${stats.verdict}`">{{ VERDICT_TEXT[stats.verdict] }}</dd></div>
    </dl>

    <p class="ab__readout" aria-live="polite">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同探索一、二；散点图只用阴影、线和点，颜色走 tokens。 */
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

.ab__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.ab__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ab__formula {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  overflow-wrap: anywhere;
}

.ab__plot {
  margin: 0;
}

/* 两条横轴：位置按百分比，点和线是固定大小的小块，窄屏上也看得清。 */
.ab__strips {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.ab__strip {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.ab__strip-name {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.ab__track {
  position: relative;
  display: block;
  height: 40px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.ab__band,
.ab__zero,
.ab__median {
  position: absolute;
  top: 0;
  bottom: 0;
}

.ab__band {
  box-sizing: border-box;
  border-right: 1px dashed var(--hg-border-strong);
  border-left: 1px dashed var(--hg-border-strong);
  background: var(--hg-accent-soft);
}

.ab__zero {
  border-left: 1px dashed var(--hg-ink-3);
}

.ab__dot {
  position: absolute;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  transform: translate(-50%, -50%);
}

.ab__dot.is-noise {
  background: var(--hg-idle);
}

.ab__dot.is-swap {
  background: var(--hg-amber-ink);
}

.ab__median {
  top: 4px;
  bottom: 4px;
  width: 3px;
  margin-left: -1.5px;
  border-radius: 2px;
  background: var(--hg-ink);
}

.ab__ticks {
  display: flex;
  justify-content: space-between;
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.ab__caption {
  margin-top: 4px;
  color: var(--hg-ink-3);
  font-size: 12.5px;
}

.ab__stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 4px 12px;
  margin: 0;
}

.ab__stats dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.ab__stats dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

.ab__stats dd.is-faster {
  color: var(--hg-accent-ink);
}

.ab__stats dd.is-slower {
  color: var(--hg-error-ink);
}

.ab__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}

@media (max-width: 520px) {
  .ab {
    padding: 16px;
  }
}
</style>

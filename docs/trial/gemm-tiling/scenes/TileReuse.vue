<script setup lang="ts">
/**
 * 3-7 探索一「一个数读一次，用很多次」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：块多大（BM = BN，不分块相当于 1 × 1）、矩阵多大（M = N = K）。左边是示意图：C 里一组算的那一块，它要读的 A 的
 * 那几行、B 的那几列（不按比例，块再小也画得出来）；右边是这种分块的账（同 hg.tiles）：读一次用几次、算术强度、一共读多少。
 * 下面三根横条（对数刻度）比时间：一共读的字节全从显存读一遍要多久、做完 2·n³ 次浮点运算要多久，都按 2-4 参考记录里实测的
 * 峰值推算；n = 4096 时再加一根参考记录里 torch.mm 的实测。图只是画面（aria-hidden），每一样都有一句话写同样的数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  BIG, HANDS_ON, ROOF, SMALL, bytesText, computeMsOf, flopsOf, intensityOf, minReadBytesOf, msText, numText, readBytesOf,
  readMsOf,
} from '../gemm.ts'
import { stageById } from '@course/outline.ts'

const uid = useId()
const titleId = `${uid}-title`
/** 峰值出自哪一关的参考记录（编号由大纲生成）。 */
const ROOF_CODE = stageById('forge-roofline').code

const BLOCKS = [1, 16, 32, 64, 128]
const BLOCK_OPTIONS = BLOCKS.map((b) => ({ value: b, label: b === 1 ? '不分块' : `${b} × ${b}` }))
const SIZE_OPTIONS = [SMALL, HANDS_ON, BIG].map((n) => ({ value: n, label: String(n) }))

const block = ref(1)
const n = ref(BIG)

const r = computed(() => {
  const b = block.value
  const size = n.value
  const read = readBytesOf(b, b, size, size, size)
  const min = minReadBytesOf(size, size, size)
  const flops = flopsOf(size, size, size)
  return {
    b, size, read, min,
    times: read / min,
    intensity: intensityOf(b, b),
    groups: Math.ceil(size / b) ** 2,
    readMs: readMsOf(read),
    computeMs: computeMsOf(flops),
  }
})

// ── 示意图：A 在左、B 在上、C 在右下；高亮 C 里的一块和它要读的 A 的那几行、B 的那几列 ──
const SIDE = 120
const GAP = 10
const THIN = 40
const fig = computed(() => {
  const f = Math.max(r.value.b / r.value.size, 0.03)
  const size = f * SIDE
  // 这一块放在 C 的偏中间：第 1/3 行、第 1/2 列附近
  const row = SIDE * 0.34
  const col = SIDE * 0.5
  const c0x = THIN + GAP
  const c0y = THIN + GAP
  return {
    a: { x: 0, y: c0y, width: THIN, height: SIDE },
    b: { x: c0x, y: 0, width: SIDE, height: THIN },
    c: { x: c0x, y: c0y, width: SIDE, height: SIDE },
    aStrip: { x: 0, y: c0y + row, width: THIN, height: size },
    bStrip: { x: c0x + col, y: 0, width: size, height: THIN },
    tile: { x: c0x + col, y: c0y + row, width: size, height: size },
    view: `0 0 ${c0x + SIDE} ${c0y + SIDE}`,
  }
})

// ── 时间：对数刻度，0.01 ms 到 1000 ms ──
const LOG_MIN = -2
const LOG_MAX = 3
const widthOf = (ms: number) => `${Math.max(2, ((Math.log10(ms) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 100)}%`
const bars = computed(() => {
  const list = [
    { key: 'read', label: '一共读的全从显存读一遍', ms: r.value.readMs, how: `按 ${ROOF.gbps} GB/s 推算` },
    { key: 'compute', label: `做完 $2 \\cdot ${r.value.size}^3$ 次浮点运算`, ms: r.value.computeMs, how: `按 ${ROOF.tflops} TFLOPS 推算` },
  ]
  if (r.value.size === ROOF.mm.n) list.push({ key: 'torch', label: 'torch.mm', ms: ROOF.mm.ms, how: '参考记录里实测' })
  return list.map((bar) => ({ ...bar, width: widthOf(bar.ms) }))
})

const blockText = computed(() => (r.value.b === 1 ? '不分块（一个线程算一个数）' : `一组算 ${r.value.b} × ${r.value.b} 一块`))

const reuseText = computed(() => {
  const { b, size } = r.value
  if (b === 1) return `每做一次乘加读 $A$、$B$ 各一个数，读进来的数只用一次。$A$ 的每个数被同一行的 ${size} 个线程各读一遍。`
  return `一组把 $A$ 的 ${b} 行、$B$ 的 ${b} 列一圈一圈读进 LDS：读进来的 $A$ 的每个数和这一块的 ${b} 列各乘一次，用 ${b} 次；$B$ 的也用 ${b} 次。$A$ 的每一行被同一行的 ${size / b} 组各读一遍。`
})

const readout = computed(() => {
  const { read, min, times, readMs, computeMs, b } = r.value
  const head = b === 1 ? '不分块' : `${b} × ${b} 的块`
  const vs = readMs > computeMs
    ? `比算完的 ${msText(computeMs)} 长：重复读的要是都到显存去拿，就卡在读数据上`
    : `已经比算完的 ${msText(computeMs)} 短`
  return `${head}：一共读 ${bytesText(read)}，是最少的 ${bytesText(min)} 的 ${numText(times)} 倍。全从显存读要 ${msText(readMs)}，${vs}。`
})
</script>

<template>
  <section class="tr" :aria-labelledby="titleId">
    <header class="tr__head">
      <span class="tr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tr__title">一个数读一次，用几次</strong>
      <span class="tr__tag">账是算的 · 时间按实测峰值推算</span>
    </header>
    <p class="tr__rules"><RichText text="$C = A B$，" />三个矩阵都是 {{ r.size }} × {{ r.size }}、FP32。一组算 <RichText text="$C$" /> 的一块；块越大，读进来的数用的次数越多。</p>

    <div class="tr__knobs">
      <Knob label="块多大 $\mathrm{BM} \times \mathrm{BN}$" :options="BLOCK_OPTIONS" v-model="block" />
      <Knob label="矩阵多大 $M = N = K$" :options="SIZE_OPTIONS" v-model="n" />
    </div>

    <div class="tr__body">
      <figure class="tr__fig">
        <svg :viewBox="fig.view" class="tr__svg" aria-hidden="true">
          <rect v-bind="fig.a" class="tr__mat" />
          <rect v-bind="fig.b" class="tr__mat" />
          <rect v-bind="fig.c" class="tr__mat" />
          <rect v-bind="fig.aStrip" class="tr__strip" />
          <rect v-bind="fig.bStrip" class="tr__strip" />
          <rect v-bind="fig.tile" class="tr__tile" />
          <text :x="fig.a.width / 2" :y="fig.a.y - 3" class="tr__label hg-tex-letter">A</text>
          <text :x="fig.b.x - 4" :y="fig.b.height / 2 + 4" class="tr__label is-end hg-tex-letter">B</text>
          <text :x="fig.c.x + fig.c.width - 4" :y="fig.c.y + fig.c.height - 6" class="tr__label is-end hg-tex-letter">C</text>
        </svg>
        <figcaption class="tr__caption">示意，不按比例：深色是一组算的那一块，浅色是它要读的 <RichText text="$A$" /> 的几行、<RichText text="$B$" /> 的几列。</figcaption>
      </figure>

      <dl class="tr__facts">
        <div class="tr__fact">
          <dt>分块</dt>
          <dd>{{ blockText }}，一共 {{ r.groups.toLocaleString('en-US') }} 组</dd>
        </div>
        <div class="tr__fact">
          <dt>读一次用几次</dt>
          <dd><RichText :text="reuseText" /></dd>
        </div>
        <div class="tr__fact">
          <dt>算术强度</dt>
          <dd><strong>{{ numText(r.intensity) }}</strong> FLOP/字节：<RichText text="$\frac{\mathrm{BM} \cdot \mathrm{BN}}{2\,(\mathrm{BM} + \mathrm{BN})}$" /></dd>
        </div>
        <div class="tr__fact">
          <dt>一共读</dt>
          <dd><strong>{{ bytesText(r.read) }}</strong>，最少的 {{ numText(r.times) }} 倍（最少是 <RichText text="$A$、" /><RichText text="$B$" /> 各读一遍，{{ bytesText(r.min) }}）</dd>
        </div>
      </dl>
    </div>

    <ul class="tr__bars" aria-label="三样时间，对数刻度">
      <li v-for="bar in bars" :key="bar.key" class="tr__bar" :class="`is-${bar.key}`">
        <span class="tr__bar-label"><RichText :text="bar.label" /><small>{{ bar.how }}</small></span>
        <span class="tr__track" aria-hidden="true"><span class="tr__fill" :style="{ width: bar.width }" /></span>
        <span class="tr__num">{{ msText(bar.ms) }}</span>
      </li>
    </ul>
    <p class="tr__scale">横条按对数刻度画，0.01 ms 到 1 s。</p>

    <p class="tr__readout" aria-live="polite">{{ readout }}</p>
    <p class="tr__note">「全从显存读」是最坏的情况：重复读的数可能还在 L2、Infinity Cache 里。两个推算都按 {{ ROOF_CODE }} 关参考记录（{{ ROOF.tflops }} TFLOPS、{{ ROOF.gbps }} GB/s，AMD Radeon RX 9070 XT）的实测峰值。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4、3-6 的场景。 */
.tr {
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

.tr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tr__rules,
.tr__note,
.tr__scale,
.tr__caption {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tr__scale,
.tr__caption {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tr__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tr__body {
  display: flex;
  flex-wrap: wrap;
  gap: 16px 24px;
  align-items: flex-start;
}

.tr__fig {
  display: flex;
  flex: 0 1 220px;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  margin: 0;
}

.tr__svg {
  width: 100%;
  max-width: 220px;
  height: auto;
}

.tr__mat {
  fill: var(--hg-surface-2);
  stroke: var(--hg-border-strong);
  stroke-width: 1;
}

.tr__strip {
  fill: var(--hg-group-1-soft);
  stroke: var(--hg-group-1);
  stroke-width: 0.6;
}

.tr__tile {
  fill: var(--hg-group-1);
}

.tr__label {
  fill: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
  text-anchor: middle;
}

.tr__label.is-end {
  text-anchor: end;
}

.tr__facts {
  display: flex;
  flex: 1 1 18em;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
  margin: 0;
}

.tr__fact {
  display: grid;
  grid-template-columns: 7em minmax(0, 1fr);
  gap: 8px;
  font-size: 14px;
  line-height: 1.6;
}

.tr__fact dt {
  color: var(--hg-ink-2);
  font-weight: 600;
}

.tr__fact dd {
  margin: 0;
}

.tr__bars {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tr__bar {
  display: grid;
  grid-template-columns: minmax(0, 13em) minmax(0, 1fr) 5.5em;
  align-items: center;
  gap: 4px 10px;
  font-size: 14px;
}

.tr__bar-label {
  display: flex;
  flex-direction: column;
  line-height: 1.4;
}

.tr__bar-label small {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tr__track {
  height: 12px;
  overflow: hidden;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  box-shadow: inset 0 0 0 1px var(--hg-border);
}

.tr__fill {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--hg-group-1);
  transition: width 0.2s ease;
}

.tr__bar.is-compute .tr__fill {
  background: var(--hg-group-3);
}

.tr__bar.is-torch .tr__fill {
  background: var(--hg-ink-3);
}

.tr__num {
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
  text-align: right;
}

.tr__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 520px) {
  .tr__bar {
    grid-template-columns: minmax(0, 1fr) 5.5em;
  }

  .tr__bar-label {
    grid-column: 1 / -1;
  }

  .tr__fact {
    grid-template-columns: minmax(0, 1fr);
    gap: 2px;
  }
}

@media (prefers-reduced-motion: reduce) {
  .tr__fill {
    transition: none;
  }
}
</style>

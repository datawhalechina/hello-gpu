<script setup lang="ts">
/**
 * 3-7 探索一「一个数读一次，用很多次」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：块多大（BM = BN，不分块相当于 1 × 1）、矩阵多大（M = N = K）。左边是立体图（TileCube）：一圈的乘加是一个方块，
 * 影子是要读的数。右边是这种分块的账（同 hg.tiles）：读一次用几次、算术强度、一共读多少；再用三根横条（对数刻度）比时间：
 * 一共读的字节全从显存读一遍要多久、做完 2·n³ 次浮点运算要多久，都按 2-4 参考记录里实测的峰值推算；n = 4096 时再加一根
 * 参考记录里 torch.mm 的实测。图只是画面（aria-hidden），每一样都有字写同样的数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  BIG, HANDS_ON, ROOF, SMALL, bytesText, computeMsOf, flopsOf, intensityOf, minReadBytesOf, msText, numText, readBytesOf,
  readMsOf,
} from '../gemm.ts'
import { stageById } from '@course/outline.ts'
import { BK, roundOf } from '../cube.ts'
import TileCube from './TileCube.vue'

const uid = useId()
const titleId = `${uid}-title`
/** 峰值出自哪一关的参考记录（编号由大纲生成）。 */
const ROOF_CODE = stageById('forge-roofline').code

const BLOCKS = [1, 16, 32, 64, 128]
const BLOCK_OPTIONS = BLOCKS.map((b) => ({ value: b, label: b === 1 ? '不分块' : `${b} × ${b}` }))
const SIZE_OPTIONS = [SMALL, HANDS_ON, BIG].map((n) => ({ value: n, label: String(n) }))

const block = ref(16)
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

const count = (value: number) => value.toLocaleString('en-US')

const blockText = computed(() => (r.value.b === 1
  ? `一个线程算一个数，一共 ${count(r.value.groups)} 个线程（1 × 1 太细，图里画粗了）`
  : `一组算 ${r.value.b} × ${r.value.b} 一块，一共 ${count(r.value.groups)} 组`))

/** 读一次用几次：一圈的乘加（方块）÷ 一圈读的 A（影子）。 */
const reuseText = computed(() => {
  const { b } = r.value
  const { a, macs } = roundOf(b)
  const how = b === 1
    ? '每做一次乘加，读 $A$、$B$ 各一个数'
    : `$A$ 的每个数和 ${b} 列各乘一次，$B$ 的和 ${b} 行各乘一次`
  return `（$${macs} \\div ${a}$）：${how}`
})

const readText = computed(() => {
  const { b, size, times } = r.value
  const who = b === 1 ? `${size} 个线程` : `${size / b} 组`
  return `，最少的 ${numText(times)} 倍：$C$ 一行有 ${who}，$A$ 的那几行就读 ${size / b} 遍，$B$ 同理`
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
    <p class="tr__rules"><RichText text="$C = A B$，" />三个矩阵都是 {{ r.size }} × {{ r.size }}、FP32。方块是一组一圈要做的乘加，<RichText text="$K$" /> 一圈走 {{ BK }}；它在 <RichText text="$A$、" /><RichText text="$B$" /> 上的影子是这一圈要读的数，浅色长条是走完 <RichText text="$K$" /> 要读的；在 <RichText text="$C$" /> 上的影子是正在算的那一块，走完 <RichText text="$K$" /> 才算好。图按比例，只画了矩阵的一小块。</p>

    <div class="tr__knobs">
      <Knob label="块多大 $\mathrm{BM} \times \mathrm{BN}$" :options="BLOCK_OPTIONS" v-model="block" />
      <Knob label="矩阵多大 $M = N = K$" :options="SIZE_OPTIONS" v-model="n" />
    </div>

    <div class="tr__body">
      <TileCube :b="block" />

      <div class="tr__side">
        <dl class="tr__facts">
          <div class="tr__fact">
            <dt>分块</dt>
            <dd>{{ blockText }}</dd>
          </div>
          <div class="tr__fact">
            <dt>读一次用几次</dt>
            <dd><strong>{{ r.b }}</strong> 次<RichText :text="reuseText" /></dd>
          </div>
          <div class="tr__fact">
            <dt>算术强度</dt>
            <dd><strong>{{ numText(r.intensity) }}</strong> FLOP/字节：<RichText text="$\frac{\mathrm{BM} \cdot \mathrm{BN}}{2\,(\mathrm{BM} + \mathrm{BN})}$" /></dd>
          </div>
          <div class="tr__fact">
            <dt>一共读</dt>
            <dd><strong>{{ bytesText(r.read) }}</strong><RichText :text="readText" /></dd>
          </div>
        </dl>

        <div>
          <ul class="tr__bars" aria-label="三样时间，对数刻度">
            <li v-for="bar in bars" :key="bar.key" class="tr__bar" :class="`is-${bar.key}`">
              <span class="tr__bar-label"><RichText :text="bar.label" /><small>{{ bar.how }}</small></span>
              <span class="tr__num">{{ msText(bar.ms) }}</span>
              <span class="tr__track" aria-hidden="true"><span class="tr__fill" :style="{ width: bar.width }" /></span>
            </li>
          </ul>
          <p class="tr__scale">横条按对数刻度画，0.01 ms 到 1 s。</p>
        </div>
        <p class="tr__readout" aria-live="polite">{{ readout }}</p>
      </div>
    </div>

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
.tr__scale {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tr__scale {
  margin-top: 8px;
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tr__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tr__body {
  display: grid;
  grid-template-columns: minmax(0, 1.08fr) minmax(0, 1fr);
  gap: 20px 28px;
}

/* 三组上下撑满，和左边的图对齐。 */
.tr__side {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 16px;
  min-width: 0;
}

.tr__facts {
  display: flex;
  flex-direction: column;
  gap: 8px;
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
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tr__bar {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: end;
  gap: 4px 10px;
  margin: 0;
  font-size: 14px;
}

.tr__bar-label {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0 8px;
  line-height: 1.4;
}

.tr__bar-label small {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tr__track {
  grid-column: 1 / -1;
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

/* 和立体图里的方块一个颜色：都是乘加。 */
.tr__bar.is-compute .tr__fill {
  background: color-mix(in srgb, var(--hg-group-1) 58%, #0F172A);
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

@media (max-width: 759px) {
  .tr__body {
    grid-template-columns: minmax(0, 1fr);
  }
}

@media (max-width: 520px) {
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

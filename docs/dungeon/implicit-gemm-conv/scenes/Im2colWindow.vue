<script setup lang="ts">
/**
 * 副本「卷积（implicit GEMM）」题目里的小图（副本自己的 scenes，不用登记组件；按 im2col.ts 算，不跑模拟器）。
 *
 * 左边是 4 × 4 的图（一个通道，像素的值就是编号 1～16），四周补的一圈 0 画成虚线格；右边是展开成的矩阵 A，
 * 16 行（输出像素）× 9 列（3 × 3 窗口的 9 格）。步进器选看第几个输出像素：图上描出它的窗口，A 上描出它那一行。
 * 旋钮选 A 的这一行怎么来：先展开时整个 A 都写进显存；现算地址时 A 不存，只列出这一行 9 格各读 x 的哪个地址、哪几格补 0。
 * 状态不只靠颜色：补的 0 是虚线格，窗口和这一行另有粗边框，句子里写坐标和地址。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { plainText } from '@course/richText.ts'
import { H, IMAGE, MODES, NOTEBOOK, TAPS, W, bytesOf, copiesOf, im2col, im2colCounts, pixelOf, windowOf, type Mode } from '../im2col.ts'

const titleId = `${useId()}-title`
const pick = ref(0)
const mode = ref<Mode>('im2col')

const MIB = 2 ** 20
const counts = im2colCounts()
const matrix = im2col()
/** A 的每一格是不是补的 0（画成虚线格）。 */
const pads = matrix.map((_, m) => windowOf(m).map((tap) => !tap.inside))
const busiest = IMAGE.findIndex((_, pixel) => copiesOf(pixel) === TAPS)
const nb = bytesOf()

const center = computed(() => pixelOf(pick.value))
/** 负数用减号（−1），同正文的 p + r − 1。 */
const signed = (v: number) => String(v).replace('-', '−')
const taps = computed(() => windowOf(pick.value))
const zeros = computed(() => taps.value.filter((tap) => !tap.inside).length)

/** 6 × 6 的格：图本身，加上四周补的一圈 0。 */
const cells = computed(() => {
  const { p, q } = center.value
  return Array.from({ length: (H + 2) * (W + 2) }, (_, i) => {
    const row = Math.floor(i / (W + 2)) - 1
    const col = (i % (W + 2)) - 1
    const pad = row < 0 || row >= H || col < 0 || col >= W
    return {
      key: i,
      pad,
      text: pad ? '0' : String(IMAGE[row * W + col]),
      window: Math.abs(row - p) <= 1 && Math.abs(col - q) <= 1,
      center: row === p && col === q,
    }
  })
})

const rows = computed(() => matrix.map((values, m) => ({
  m,
  picked: m === pick.value,
  stored: mode.value === 'im2col' || m === pick.value,
  values: values.map((value, k) => ({ k, value, pad: pads[m][k] })),
})))

/** 现算地址时，这一行 9 格各读 x 的哪个地址。 */
const addresses = computed(() => taps.value.map((tap) => ({
  k: tap.k,
  pad: !tap.inside,
  text: tap.inside
    ? `(${tap.r}, ${tap.s})：输入的 (${tap.row}, ${tap.col})，地址 $${tap.row} \\times ${W} + ${tap.col} = ${tap.address}$，读到 ${tap.value}`
    : `(${tap.r}, ${tap.s})：输入的 (${signed(tap.row)}, ${signed(tap.col)}) 出了图像，放 0`,
})))

const readout = computed(() => {
  const { p, q } = center.value
  const head = `第 ${pick.value} 个输出像素在 (${p}, ${q})，它的窗口是输入的第 ${signed(p - 1)}～${p + 1} 行、第 ${signed(q - 1)}～${q + 1} 列。`
  if (mode.value === 'im2col') {
    return `${head}先展开：整个 $A$ 写进显存，$${matrix.length} \\text{ 行} \\times ${TAPS} \\text{ 列} = ${counts.cells}$ 个数，其中 ${counts.zeros} 个是补的 0；这一行${zeros.value ? `有 ${zeros.value} 个` : '一个也没有'}。`
      + `图内部的像素被抄 ${TAPS} 遍（例如 ${IMAGE[busiest]}），$A$ 写一遍，矩阵乘再读一遍。`
  }
  return `${head}现算地址：$A$ 不进显存。搬 $A$ 的这一行时，第 $(r, s)$ 格算出输入里的 $(p + r - 1, q + s - 1)$：`
    + (zeros.value
      ? `${TAPS - zeros.value} 格在图里，按地址读 $x$；${zeros.value} 格出了图像，直接放 0。`
      : `${TAPS} 格都在图里，按地址读 $x$。`)
    + '多出来的是每个数几次整数运算。'
})

const imageLabel = computed(() => {
  const { p, q } = center.value
  return `4 × 4 的图，像素依次是 1 到 16，四周补一圈 0。第 ${pick.value} 个输出像素在 (${p}, ${q})，窗口里的 9 格依次是 ${taps.value.map((tap) => tap.value).join('、')}。`
})
const matrixLabel = computed(() => (mode.value === 'im2col'
  ? `展开的矩阵 $A$，${matrix.length} 行 ${TAPS} 列，全部写进显存。第 ${pick.value} 行是 ${matrix[pick.value].join('、')}。`
  : `现算地址时 $A$ 不存，只有第 ${pick.value} 行在搬的时候算出来：${matrix[pick.value].join('、')}。`))
</script>

<template>
  <section class="iw" :aria-labelledby="titleId">
    <header class="iw__head">
      <span class="iw__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="iw__title">3 × 3 窗口展开成 <RichText text="$A$" /> 的一行</strong>
      <span class="iw__tag">示意</span>
    </header>
    <p class="iw__rules">一张 {{ H }} × {{ W }} 的图、一个通道，像素的值就是它的编号 1～{{ H * W }}；四周补的一圈 0 画成虚线格。3 × 3 卷积，stride 1：输出也是 {{ H }} × {{ W }}，第 <RichText text="$m$" /> 个输出像素是 <RichText text="$A$" /> 的第 <RichText text="$m$" /> 行，窗口的第 <RichText text="$(r, s)$" /> 格是第 <RichText text="$r \times 3 + s$" /> 列。</p>

    <div class="iw__knobs">
      <Knob label="看第几个输出像素" :min="0" :max="H * W - 1" unit="号" v-model="pick" />
      <Knob label="$A$ 的这一行怎么来" :options="MODES" v-model="mode" />
    </div>

    <div class="iw__body">
      <figure class="iw__figure">
        <figcaption class="iw__caption">输入 <RichText text="$x$" />（补了一圈 0）</figcaption>
        <ol class="iw__image" role="img" :aria-label="imageLabel">
          <li
            v-for="cell in cells"
            :key="cell.key"
            class="iw__pixel"
            :class="{ 'is-pad': cell.pad, 'is-window': cell.window, 'is-center': cell.center }"
            aria-hidden="true"
          >{{ cell.text }}</li>
        </ol>
      </figure>

      <figure class="iw__figure">
        <figcaption class="iw__caption"><RichText :text="mode === 'im2col' ? '展开的 $A$：整个写进显存' : '$A$：不存，用到哪一行算哪一行'" /></figcaption>
        <div class="iw__matrix" role="img" :aria-label="plainText(matrixLabel)">
          <span class="iw__corner" aria-hidden="true"><RichText text="$m$＼$k$" /></span>
          <span v-for="k in TAPS" :key="`k${k}`" class="iw__k" aria-hidden="true">{{ k - 1 }}</span>
          <template v-for="row in rows" :key="row.m">
            <span class="iw__m" :class="{ 'is-picked': row.picked }" aria-hidden="true">{{ row.m }}</span>
            <span
              v-for="cell in row.values"
              :key="cell.k"
              class="iw__a"
              :class="{ 'is-picked': row.picked, 'is-pad': cell.pad, 'is-empty': !row.stored }"
              aria-hidden="true"
            >{{ row.stored ? cell.value : '' }}</span>
          </template>
        </div>
      </figure>
    </div>

    <ul v-if="mode === 'implicit'" class="iw__list">
      <li v-for="line in addresses" :key="line.k" :class="{ 'is-pad': line.pad }"><RichText :text="line.text" /></li>
    </ul>

    <p class="iw__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="iw__note">示意：一张图、一个通道。Notebook 里 <RichText text="$x$" /> 是 {{ NOTEBOOK.N }} × {{ NOTEBOOK.H }} × {{ NOTEBOOK.W }} × {{ NOTEBOOK.C }}（NHWC），<RichText text="$A$" /> 的一行是 <RichText :text="`$9 \\times ${NOTEBOOK.C} = ${9 * NOTEBOOK.C}$`" /> 个数，按 <RichText text="$(r, s, c)$" /> 排；展开的 <RichText text="$A$" /> 有 {{ (nb.a / MIB).toFixed(1) }} MiB，是 <RichText text="$x$" />（{{ (nb.x / MIB).toFixed(1) }} MiB）的 {{ nb.a / nb.x }} 倍。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 LayerNorm 变体的那一行（SegmentNorm）。 */
.iw {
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

.iw__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.iw__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.iw__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.iw__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.iw__rules,
.iw__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.iw__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.iw__body {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  gap: 16px 28px;
}

.iw__figure {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
}

.iw__caption {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.iw__image {
  display: grid;
  grid-template-columns: repeat(6, 34px);
  gap: 3px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.iw__pixel {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 34px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}

/* 补的 0：虚线格、浅字，不只靠颜色。 */
.iw__pixel.is-pad {
  border-style: dashed;
  background: transparent;
  color: var(--hg-ink-3);
  font-weight: 400;
}

.iw__pixel.is-window {
  border-width: 2px;
  border-color: var(--hg-accent);
}

.iw__pixel.is-center {
  background: var(--hg-surface-2);
}

.iw__matrix {
  display: grid;
  grid-template-columns: 34px repeat(9, 26px);
  gap: 2px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1;
}

.iw__corner,
.iw__k,
.iw__m {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 20px;
  color: var(--hg-ink-3);
  font-size: 11px;
}

.iw__m.is-picked {
  color: var(--hg-ink);
  font-weight: 700;
}

.iw__a {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 20px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 3px;
  background: var(--hg-surface);
}

.iw__a.is-pad {
  border-style: dashed;
  color: var(--hg-ink-3);
}

.iw__a.is-empty {
  border-style: dotted;
  background: transparent;
}

.iw__a.is-picked {
  border-width: 2px;
  border-color: var(--hg-accent);
  font-weight: 700;
}

.iw__list {
  margin: 0;
  padding-left: 20px;
  font-size: 14px;
}

.iw__list .is-pad {
  color: var(--hg-ink-2);
}

.iw__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .iw {
    padding: 14px 12px;
  }

  .iw__image {
    grid-template-columns: repeat(6, 30px);
  }

  .iw__pixel {
    height: 30px;
    font-size: 13px;
  }

  .iw__matrix {
    grid-template-columns: 30px repeat(9, 24px);
  }
}
</style>

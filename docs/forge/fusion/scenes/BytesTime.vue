<script setup lang="ts">
/**
 * 2-7 探索二「耗时跟着字节走」（关卡自己的 scenes，不用登记组件）：按 2-4 的屋顶线算 Notebook 里那几行最快多久。
 * 搬数据按峰值带宽、运算按峰值算力，慢的那件说了算（fusion.ts 的 lineBalance）。torch 的四行每个数只算几次到几十次，
 * 按搬数据的时间画；mine 是挑战里的融合 kernel，旋钮改它每个数一共算几次，看它什么时候不再跟着字节走。
 * 峰值同 2-4（usePeak）：导入了带峰值的 GPU 卡片就按你的卡，没有就用档案馆里 2-4 的记录，再没有就用本书那张卡的标称峰值（示意）。
 * 横条按 steps 那一行的最快多久定长短，超出的画到头再加箭头。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import { stageById } from '@course/outline.ts'
import { countText, msText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import {
  FUSED_FLOPS, FUSED_FLOPS_DEFAULT, LINES, NOTEBOOK_SHAPE, TIME_LINES, breakEvenFlops, byteRatio, countTraffic, elementsOf,
  lineBalance, trafficBytes, type LineName,
} from '../fusion.ts'

const titleId = `${useId()}-title`
const { mine: hasMine, peak, showReference } = usePeak()
// 「我的 GPU 卡片」在 2-4 关：导入带 hg.peak() 峰值的卡片以后，这里按你的卡算。
const ROOF = stageById('forge-roofline')
const CARD_HREF = withBase(`/forge/${ROOF.slug}/#gpu-card`)

const OPTIONS = FUSED_FLOPS.map((k) => ({ value: k, label: k >= 10000 ? `${k / 10000} 万次` : `${k} 次` }))
const flops = ref<number>(FUSED_FLOPS_DEFAULT)
const N = elementsOf(NOTEBOOK_SHAPE)

const rows = computed(() => TIME_LINES.map((name: LineName) => {
  const line = LINES[name]
  const traffic = countTraffic(line)
  const b = lineBalance(name, peak.value, name === 'mine' ? flops.value : 0)
  return { name, code: line.code, own: line.own, bytes: traffic.total, b }
}))

/** 横条的满格：torch 那几行里最慢的（steps）。 */
const scaleMs = computed(() => Math.max(...rows.value.filter((r) => !r.own).map((r) => r.b.ms)))

function width(ms: number): string {
  return `${(Math.min(ms / scaleMs.value, 1) * 100).toFixed(2)}%`
}

const source = computed(() => {
  const p = peak.value
  const numbers = `${sig(p.gbps)} GB/s、${sig(p.tflops)} TFLOPS`
  if (p.source === 'card') return `按你的卡算：${p.device}，hg.peak() 测的 ${numbers}`
  if (p.source === 'archive') return `按实验档案馆里 ${ROOF.code} 关的记录算：${p.device}，${numbers}`
  return `按 ${p.device} 的标称峰值算（示意）：${numbers}`
})

const breakEven = computed(() => sig(breakEvenFlops(peak.value)))

const readout = computed(() => {
  const mine = rows.value.find((r) => r.name === 'mine')!
  const b = mine.b
  const work = `${countText(flops.value * N)}次浮点运算`
  if (b.bound === 'bandwidth') {
    return `mine 每个数算 ${flops.value} 次：搬 ${trafficBytes(mine.bytes)} 最快 ${msText(b.memoryMs)}，算 ${work}最快 ${msText(b.computeMs)}。`
      + `搬数据慢 ${sig(b.memoryMs / b.computeMs)} 倍，归带宽管：耗时跟着字节走，和 copy 差不多快。`
  }
  return `mine 每个数算 ${flops.value} 次：算 ${work}最快 ${msText(b.computeMs)}，比搬数据（${msText(b.memoryMs)}）还慢，归算力管：`
    + `耗时不再跟着字节走。按这组峰值，每个数算到约 ${breakEven.value} 次，运算的时间就赶上搬数据了。`
})

const GELU_TIMES = sig(byteRatio('bias_gelu', 'copy'))
const STEPS_TIMES = sig(byteRatio('steps', 'copy'))
</script>

<template>
  <section class="bt" :aria-labelledby="titleId">
    <header class="bt__head">
      <span class="bt__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bt__title">按字节算最快多久</strong>
      <span class="bt__tag">{{ peak.source === 'spec' ? '示意' : '按峰值算' }}</span>
    </header>
    <p class="bt__rules">
      搬数据按峰值带宽算，运算按峰值算力算，慢的那件说了算。torch 的四行每个数只算几次到几十次，按搬数据的时间画；mine 是你要写的融合 kernel，用下面的选项改它每个数一共算几次。
    </p>

    <div class="bt__knobs">
      <Knob label="mine 每个数算几次" code="FLOP" :options="OPTIONS" v-model="flops" />
      <p class="bt__source">
        <span>{{ source }}</span>
        <button v-if="hasMine" type="button" class="bt__switch" @click="showReference = !showReference">
          {{ peak.source === 'card' ? '看参考值' : '换回我的卡' }}
        </button>
        <a v-else :href="CARD_HREF">在 {{ ROOF.code }} 关导入带峰值的 GPU 卡片，就按你的卡算</a>
      </p>
    </div>

    <ul class="bt__rows">
      <li v-for="row in rows" :key="row.name" class="bt__row" :class="{ 'is-mine': row.own, 'is-compute': row.b.bound === 'compute' }">
        <span class="bt__name">
          <strong translate="no">{{ row.name }}</strong>
          <code translate="no">{{ row.code }}</code>
        </span>
        <span class="bt__track" aria-hidden="true">
          <span class="bt__fill" :style="{ width: width(Math.min(row.b.memoryMs, row.b.ms)) }" />
          <span
            v-if="row.b.computeMs > row.b.memoryMs"
            class="bt__extra"
            :style="{ width: `calc(${width(row.b.ms)} - ${width(row.b.memoryMs)})` }"
          />
          <span v-if="row.b.ms > scaleMs" class="bt__more">→</span>
        </span>
        <span class="bt__nums">
          {{ trafficBytes(row.bytes) }} · <b>{{ msText(row.b.ms) }}</b>
          <template v-if="row.b.bound === 'compute'"> · 归算力管</template>
        </span>
      </li>
    </ul>

    <p class="bt__readout" aria-live="polite">{{ readout }}</p>
    <p class="bt__verdict">归带宽管时，耗时之比就是字节之比：bias_gelu 搬的是 copy 的 {{ GELU_TIMES }} 倍，steps 是 {{ STEPS_TIMES }} 倍，最快耗时也差这么多。</p>
    <p class="bt__note">实色是搬数据的时间，斜线是运算比搬数据多出来的时间。这些是最快耗时，不是实测：Notebook 里量到的都会慢一些，看四个点是不是还排在一条过原点的直线上。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同本关和 2-4 的场景。 */
.bt {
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

.bt__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bt__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bt__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bt__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bt__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.bt__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.bt__source {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  overflow-wrap: anywhere;
}

.bt__switch {
  padding: 2px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-body);
  font-size: 13px;
  cursor: pointer;
}

.bt__switch:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* ---------- 一行一条：名字和代码、横条、字节和最快多久 ---------- */

.bt__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bt__row {
  display: grid;
  grid-template-columns: minmax(130px, 190px) minmax(0, 1fr) auto;
  align-items: center;
  gap: 4px 12px;
  margin: 0;
}

.bt__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0 8px;
  min-width: 0;
}

.bt__name strong {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.bt__name code {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

.bt__track {
  position: relative;
  display: flex;
  height: 16px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.bt__fill {
  display: block;
  flex: none;
  height: 100%;
  background: var(--hg-accent);
}

.bt__row.is-mine .bt__fill {
  background: var(--hg-violet);
}

.bt__extra {
  display: block;
  flex: none;
  height: 100%;
  background: repeating-linear-gradient(45deg, var(--hg-error) 0 4px, var(--hg-error-soft) 4px 8px);
}

.bt__more {
  position: absolute;
  top: 50%;
  right: 4px;
  transform: translateY(-50%);
  color: var(--hg-surface);
  font-size: 12px;
  font-weight: 700;
  line-height: 1;
}

.bt__nums {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: nowrap;
}

.bt__nums b {
  color: var(--hg-ink);
}

.bt__row.is-compute .bt__nums {
  color: var(--hg-error-ink);
}

.bt__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

.bt__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.bt__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .bt {
    padding: 16px;
  }

  .bt__row {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      'name name'
      'track nums';
  }

  .bt__name {
    grid-area: name;
  }

  .bt__track {
    grid-area: track;
  }

  .bt__nums {
    grid-area: nums;
  }
}
</style>

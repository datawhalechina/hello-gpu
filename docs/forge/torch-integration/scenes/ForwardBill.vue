<script setup lang="ts">
/**
 * 2-11 挑战「换进模型，测一次前向」（关卡自己的 scenes，不用登记组件）：一次前向的账，按 Notebook 的两张表排：
 * 数据大比 torch、mine、none，数据小比 torch、mine。
 *
 * 旋钮一选数据，旋钮二是注册的算子每次调用多走的 Python（示意，只算在 mine 上）。每行一根横条，按从开始到算完的时间定长短：
 * GPU 一直在算时按 GPU 上的三块分段（矩阵乘、Norm、其余），GPU 在等 CPU 时按 CPU 交活的三块分段。
 * 数在 integration.ts 的 forwardBill：GPU 上按 2-4 的屋顶线估最快多久，峰值同 2-4（usePeak：你的卡 → 档案馆 → 标称，
 * 标称时标「示意」）；CPU 上每个算子的开销是 2-5 的示意值。耗时要在 Notebook 里量，这里只看时间花在哪、换掉 Norm 能省多少。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import { stageById } from '@course/outline.ts'
import { msText, percentText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import {
  BILL_PARTS, DATA, EXTRA_US, NORMS, OP_CPU_US, STEP_OPS, TABLE_ROWS, breakEvenExtraUs, forwardBill,
  type BillPart, type DataSize, type NormImpl,
} from '../integration.ts'

const titleId = `${useId()}-title`
const ROOF = stageById('forge-roofline')
const BEHIND = stageById('forge-behind-pytorch')
const CARD_HREF = withBase(`/forge/${ROOF.slug}/#gpu-card`)
const { mine: hasMine, peak, showReference } = usePeak()

const SIZE_OPTIONS = [
  { value: 'big', label: `数据大：${DATA.big.batch} × ${DATA.big.seq} 个 token` },
  { value: 'small', label: `数据小：${DATA.small.batch} × ${DATA.small.seq} 个 token` },
]
const size = ref<DataSize>('big')
const extra = ref<number>(EXTRA_US.initial)

const ROW_TEXT: Readonly<Record<NormImpl, string>> = {
  torch: `原模型：每个 Norm 照公式 ${STEP_OPS} 个算子`,
  mine: '换上你的算子：每个 Norm 一次调用',
  none: 'Norm 全拿掉：结果不对，只看上限',
}
const PART_TEXT: Readonly<Record<BillPart, string>> = { matmul: '矩阵乘', norm: 'Norm', other: 'GELU、加回残差' }

const bills = computed(() => TABLE_ROWS[size.value].map((norm) => forwardBill(size.value, norm, peak.value, extra.value)))
const longest = computed(() => Math.max(...bills.value.map((b) => b.spanUs)))
const usText = (us: number) => msText(us / 1000)

const rows = computed(() => {
  const torch = bills.value[0]
  return bills.value.map((bill) => {
    const side = bill.bound === 'gpu' ? 'gpuUs' : 'cpuUs'
    return {
      bill,
      text: ROW_TEXT[bill.norm],
      span: usText(bill.spanUs),
      speedup: `${sig(torch.spanUs / bill.spanUs)}×`,
      width: `${((bill.spanUs / longest.value) * 100).toFixed(2)}%`,
      segments: BILL_PARTS.map((part) => ({
        part,
        share: `${((bill.parts[part][side] / bill.spanUs) * 100).toFixed(2)}%`,
      })),
      gpu: usText(bill.gpuUs),
      cpu: usText(bill.cpuUs),
    }
  })
})

const edge = computed(() => breakEvenExtraUs(peak.value))

const source = computed(() => {
  const p = peak.value
  if (p.source === 'card') return `GPU 上按你的卡算：hg.peak() 测的 ${sig(p.gbps)} GB/s、${sig(p.tflops)} TFLOPS`
  if (p.source === 'archive') return `GPU 上按实验档案馆里 ${ROOF.code} 关的记录算：${p.device}，${sig(p.gbps)} GB/s、${sig(p.tflops)} TFLOPS`
  return `GPU 上按 ${p.device} 的标称峰值算（示意）：${sig(p.gbps)} GB/s、${sig(p.tflops)} TFLOPS`
})

const readout = computed(() => {
  const [torch, mine, none] = bills.value
  if (size.value === 'big') {
    const share = percentText(torch.parts.norm.gpuUs / torch.spanUs)
    return `数据大：CPU 早就交完了，GPU 一直在算。torch 一次前向最快 ${usText(torch.spanUs)}，5 个 Norm 占 ${share}。`
      + `换上你的算子，每个 Norm 只读一遍 x、写一遍，mine 的速度是 torch 的 ${sig(torch.spanUs / mine.spanUs)} 倍；`
      + `Norm 全拿掉的 none 是 ${sig(torch.spanUs / none.spanUs)} 倍，这是换掉 Norm 的上限。多走的 Python 藏在 GPU 的时间里，调上面第二个参数也改不动这张表。`
  }
  const verdict = mine.spanUs <= torch.spanUs ? `mine 的速度是 torch 的 ${sig(torch.spanUs / mine.spanUs)} 倍` : `mine 反而慢了，速度只有 torch 的 ${sig(torch.spanUs / mine.spanUs)} 倍`
  return `数据小：kernel 一下就算完，GPU 大多在等 CPU 交活。原来 ${NORMS} 个 Norm 交 ${NORMS * STEP_OPS} 个算子；`
    + `换上以后交 ${NORMS} 次，每次多走 ${extra.value} µs 的 Python。${verdict}。按示意的开销，多走的不超过 ${sig(edge.value)} µs 才划算。`
})
</script>

<template>
  <section class="fb" :aria-labelledby="titleId">
    <header class="fb__head">
      <span class="fb__eyebrow" aria-hidden="true">MODEL</span>
      <strong :id="titleId" class="fb__title">一次前向的账</strong>
      <span class="fb__tag">示意</span>
    </header>
    <p class="fb__rules">
      一次前向是 8 个矩阵乘、{{ NORMS }} 个 Norm，GELU 和加回残差各 4 个。GPU 上每个 kernel 按峰值估最快多久，一个接一个算；CPU 一个算子一个算子地交活，每个按 {{ BEHIND.code }} 关的示意开销算 {{ OP_CPU_US }} µs。从开始到算完，看两边谁慢。
    </p>

    <div class="fb__knobs">
      <Knob label="数据" :options="SIZE_OPTIONS" v-model="size" />
      <Knob label="注册的算子每次多走的 Python" :min="EXTRA_US.min" :max="EXTRA_US.max" :step="EXTRA_US.step" unit=" µs" v-model="extra" />
      <p class="fb__source">
        <span>{{ source }}</span>
        <button v-if="hasMine" type="button" class="fb__switch" @click="showReference = !showReference">
          {{ peak.source === 'card' ? '看参考值' : '换回我的卡' }}
        </button>
        <a v-else :href="CARD_HREF">在 {{ ROOF.code }} 关导入带峰值的 GPU 卡片，就按你的卡算</a>
      </p>
    </div>

    <ol class="fb__rows">
      <li v-for="row in rows" :key="row.bill.norm" class="fb__row" :class="`is-${row.bill.norm}`">
        <span class="fb__name">
          <strong translate="no">{{ row.bill.norm }}</strong>
          <span>{{ row.text }}</span>
        </span>
        <span class="fb__track" aria-hidden="true">
          <span class="fb__bar" :style="{ width: row.width }">
            <span v-for="seg in row.segments" :key="seg.part" class="fb__seg" :class="`is-${seg.part}`" :style="{ width: seg.share }" />
          </span>
        </span>
        <dl class="fb__nums">
          <div><dt>从开始到算完</dt><dd>{{ row.span }}</dd></div>
          <div><dt>相对 torch</dt><dd>{{ row.speedup }}</dd></div>
          <div><dt>Norm 的 kernel</dt><dd>{{ row.bill.parts.norm.kernels }} 个</dd></div>
          <div><dt>{{ row.bill.bound === 'gpu' ? 'CPU 交完' : 'GPU 忙' }}</dt><dd>{{ row.bill.bound === 'gpu' ? row.cpu : row.gpu }}</dd></div>
        </dl>
      </li>
    </ol>

    <ul class="fb__legend" aria-label="横条的三段">
      <li v-for="part in BILL_PARTS" :key="part"><span class="fb__swatch" :class="`is-${part}`" aria-hidden="true" />{{ PART_TEXT[part] }}</li>
      <li class="fb__legend-note">{{ size === 'big' ? '按 GPU 上的时间分段' : '按 CPU 交活的时间分段' }}</li>
    </ul>

    <p class="fb__readout" aria-live="polite">{{ readout }}</p>
    <p class="fb__verdict">
      {{ size === 'big' ? '★2 看的就是这张表里 mine 的「相对 torch」：参考记录（RX 9070 XT）里是 1.07 倍（HIP）、1.07 倍（Triton）。' : '★3 看这张表：比的是省下的启动和多走的 Python 谁大。参考记录（RX 9070 XT）里 mine 的速度是原模型的 1.12 倍（HIP）、1.09 倍（Triton），省下的多一点。' }}
    </p>
    <p class="fb__note">
      GPU 上的时间是按峰值算的下限，矩阵乘多半到不了峰值算力，真卡上 Norm 占得更少。CPU 上没算模块调用本身的 Python，三行一样多；每个 kernel 至少按 2 µs 算。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区、峰值来源同 2-10 的 NormRounds；一行一根横条的版式同 2-8 的 RoundBook。 */
.fb {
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

.fb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.fb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.fb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.fb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fb__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.fb__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fb__source {
  display: flex;
  flex: 1 1 100%;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 12px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.fb__switch {
  padding: 2px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-body);
  font-size: 13px;
  cursor: pointer;
}

.fb__switch:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* ---------- 一行一根横条：名字、横条、几列数 ---------- */

.fb__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.fb__row {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fb__row.is-mine {
  border-color: var(--hg-accent-ink);
}

.fb__row.is-none {
  border-style: dashed;
}

.fb__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  min-width: 0;
  font-size: 14px;
}

.fb__name strong {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.fb__track {
  display: flex;
  height: 14px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

.fb__bar {
  display: flex;
  flex: none;
  height: 100%;
}

.fb__seg {
  display: block;
  flex: none;
  height: 100%;
}

/* 三段：实心、斜线、点，不只靠颜色区分。 */
.fb__seg.is-matmul,
.fb__swatch.is-matmul {
  background: var(--hg-group-0);
}

.fb__seg.is-norm,
.fb__swatch.is-norm {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.fb__seg.is-other,
.fb__swatch.is-other {
  background: radial-gradient(circle, var(--hg-violet-ink) 1.5px, var(--hg-violet) 1.6px) 0 0 / 6px 6px;
}

.fb__nums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(96px, 1fr));
  gap: 4px 10px;
  margin: 0;
}

.fb__nums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.fb__nums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}

.fb__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  list-style: none;
}

.fb__legend li {
  display: flex;
  align-items: center;
  gap: 6px;
}

.fb__swatch {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 2px;
}

.fb__legend-note {
  color: var(--hg-ink-3);
}

.fb__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.fb__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.fb__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .fb {
    padding: 16px;
  }
}
</style>

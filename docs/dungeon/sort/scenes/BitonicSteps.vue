<script setup lang="ts">
/**
 * 副本「排序」题目里的 16 个数（副本自己的 scenes，不用登记组件；按 bitonic.ts 算，不跑模拟器）。
 *
 * 16 个数（1～16 打乱）放在一个示意的 wave 里：4 个 lane，每个 lane 4 个数。旋钮选怎么放（隔着放 / 挨着放），
 * 步进器选看第几步（0 是原样，双调排序一共 10 步）。每格写这一步做完以后的数、它是第几个、在哪个 lane；
 * 这一步要跨 lane 换数的格子画虚线框。句子里写这一步的 k、j，谁和谁比，跨不跨 lane，这种放法一共几步要跨。
 * 状态不只靠颜色：lane 号写在格里，跨 lane 是虚线框，句子里写清楚。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  LANES, LAYOUTS, NOTEBOOK, PER_LANE, VALUES, chunkOf, crossCount, crosses, laneOf, stateAfter, stepsOf, type Layout,
} from '../bitonic.ts'

const titleId = `${useId()}-title`
const layout = ref<Layout>('strided')
const step = ref(0)

const STEPS = stepsOf(VALUES.length)
const chunk = computed(() => chunkOf(layout.value))
const current = computed(() => (step.value > 0 ? STEPS[step.value - 1] : null))
const crossing = computed(() => current.value !== null && crosses(current.value.j, chunk.value))
const total = computed(() => crossCount(VALUES.length, chunk.value))
const big = { strided: crossCount(NOTEBOOK.cols, 1, NOTEBOOK.lanes), blocked: crossCount(NOTEBOOK.cols, NOTEBOOK.perLane, NOTEBOOK.lanes) }

const cells = computed(() => stateAfter(step.value).map((value, e) => ({
  e,
  value,
  lane: laneOf(e, chunk.value),
  cross: crossing.value,
})))

const placement = computed(() => (layout.value === 'strided'
  ? `隔着放：lane $l$ 拿第 $l$、$l + ${LANES}$、$l + ${2 * LANES}$、$l + ${3 * LANES}$ 个`
  : `挨着放：lane $l$ 拿第 $${PER_LANE}l$～$${PER_LANE}l + ${PER_LANE - 1}$ 个`))

const readout = computed(() => {
  const tail = `这种放法 ${STEPS.length} 步里有 ${total.value.steps} 步要跨 lane。`
  if (current.value === null) return `原样：${VALUES.length} 个数打乱放着，${placement.value}。${tail}`
  const { k, j } = current.value
  const head = `第 ${step.value} 步，$k = ${k}$、$j = ${j}$：第 $e$ 个和第 $e \\oplus ${j}$ 个比，每 ${k} 个一段，`
    + (k === VALUES.length ? '整行从小到大。' : `第 0、2……段从小到大，第 1、3……段从大到小。`)
  const how = crossing.value
    ? `每一对都差在 lane 号上，lane $l$ 要和 lane $l \\oplus ${j / chunk.value}$ 换数。`
    : '每一对都在同一个 lane 里，换个寄存器就行，不用跨 lane。'
  return head + how + (step.value === STEPS.length ? '排好了。' : '') + tail
})

const stripLabel = computed(() => `第 ${step.value} 步做完以后：`
  + cells.value.map((cell) => `第 ${cell.e} 个是 ${cell.value}，在 lane ${cell.lane}`).join('；')
  + (crossing.value ? '。这一步每一对都要跨 lane 换数。' : '。'))
</script>

<template>
  <section class="bs" :aria-labelledby="titleId">
    <header class="bs__head">
      <span class="bs__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bs__title">双调排序一步一步比</strong>
      <span class="bs__tag">示意</span>
    </header>
    <p class="bs__rules">{{ VALUES.length }} 个数放在一个示意的 wave 里：{{ LANES }} 个 lane，每个 lane {{ PER_LANE }} 个。每一步，第 <RichText text="$e$" /> 个数和第 <RichText text="$e \oplus j$" /> 个比，比完一个留小的、一个留大的。格子里写这一步做完以后的数，下面是它是第几个、在哪个 lane；虚线框表示这一步要跨 lane 换数。</p>

    <div class="bs__knobs">
      <Knob label="怎么放" :options="LAYOUTS" v-model="layout" />
      <Knob label="看第几步" :min="0" :max="STEPS.length" unit="步" v-model="step" />
    </div>

    <ol class="bs__strip" role="img" :aria-label="stripLabel">
      <li v-for="cell in cells" :key="cell.e" class="bs__cell" :class="[`is-lane${cell.lane}`, { 'is-cross': cell.cross }]" aria-hidden="true">
        <span class="bs__value">{{ cell.value }}</span>
        <span class="bs__meta">#{{ cell.e }}</span>
        <span class="bs__meta">L{{ cell.lane }}</span>
      </li>
    </ol>

    <p class="bs__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="bs__note">示意：真卡上一个 wave 32 个 lane。Notebook 里一行 {{ NOTEBOOK.cols }} 个数、每个 lane {{ NOTEBOOK.perLane }} 个，一共 {{ stepsOf(NOTEBOOK.cols).length }} 步：隔着放有 {{ big.strided.steps }} 步要跨 lane（一个 lane 换 {{ big.strided.exchanges }} 次），挨着放只有 {{ big.blocked.steps }} 步（{{ big.blocked.exchanges }} 次）。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同稀疏矩阵向量乘的小矩阵（CsrLanes）。 */
.bs {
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

.bs__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bs__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bs__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bs__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bs__rules,
.bs__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.bs__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.bs__strip {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
  max-width: 760px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bs__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  min-width: 0;
  padding: 5px 1px;
  border: 2px solid var(--hg-border);
  border-radius: 5px;
  font-family: var(--hg-font-mono);
  line-height: 1.15;
}

.bs__cell.is-cross {
  border-style: dashed;
  border-color: var(--hg-ink-2);
}

.bs__value {
  font-size: 15px;
  font-weight: 700;
}

.bs__meta {
  color: var(--hg-ink-2);
  font-size: 10px;
  white-space: nowrap;
}

.is-lane0 { background: var(--hg-group-0-soft); }
.is-lane1 { background: var(--hg-group-1-soft); }
.is-lane2 { background: var(--hg-group-2-soft); }
.is-lane3 { background: var(--hg-group-3-soft); }

.bs__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-accent);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

@media (max-width: 639px) {
  .bs {
    padding: 14px 12px;
  }

  .bs__strip {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
}
</style>

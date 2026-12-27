<script setup lang="ts">
/**
 * 3-6 探索二「归约：LDS 还是 wave 内」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：做法（LDS 树、__shfl_xor 蝶形、DPP row_xmask、DPP row_shr）和第几步。一个 wave 的 32 个 lane 各有一个数（示意），
 * 一步一步合成一个：两行格子是每个 lane 手里的数（VGPR），经过 LDS 的那种下面多一排 LDS 的 32 格；这一步取数的格子写出从哪取
 * （「+12」是加上 lane 12 的，「+格12」是加上 LDS 第 12 格的）。旁边是这一步要的指令，下面是整次归约按类别数的指令（按
 * Notebook 的源码数，同 hg.exchanges 的类别）。规则在 waves.ts 的 REDUCE_METHODS。画面 aria-hidden，读数写同样的事。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  CLASS_NAMES, LANES, REDUCE_METHODS, ROW, TOTAL, VALUES, reduceMethod, signed, stepCounts, type ExchangeClass,
  type ReduceId,
} from '../waves.ts'

const uid = useId()
const titleId = `${uid}-title`

const METHOD_OPTIONS = REDUCE_METHODS.map((m) => ({ value: m.id, label: m.label }))
const id = ref<ReduceId>('lds')
const step = ref(0)
const method = computed(() => reduceMethod(id.value))
// 换一种做法，从头看
watch(id, () => { step.value = 0 })

const frame = computed(() => (step.value === 0 ? null : method.value.steps[step.value - 1]))
const previous = computed(() => (step.value <= 1 ? null : method.value.steps[step.value - 2]))

const lanes = computed(() => frame.value?.lanes ?? [...VALUES])
const rows = computed(() => [0, 1].map((row) => Array.from({ length: ROW }, (_, i) => {
  const lane = row * ROW + i
  const from = frame.value?.scalar === null ? frame.value?.from[lane] ?? -1 : -1
  const value = lanes.value[lane]
  return {
    lane,
    value: value === null ? '·' : signed(value),
    from: from < 0 ? '' : frame.value?.via === 'lds' ? `+格${from}` : `+${from}`,
    active: from >= 0,
    idle: value === null,
  }
})))

const lds = computed(() => {
  if (id.value !== 'lds') return null
  const now = frame.value?.lds ?? Array.from({ length: LANES }, () => null)
  const before = previous.value?.lds ?? Array.from({ length: LANES }, () => null)
  return now.map((value, slot) => ({ slot, value: value === null ? '' : signed(value), changed: value !== before[slot] }))
})

const counts = computed(() => stepCounts(method.value.steps))
const waits = computed(() => method.value.steps.filter((s) => s.ops.some((o) => o.class === 'wait')).length)
const ORDER: readonly ExchangeClass[] = ['lds', 'barrier', 'crossbar', 'dpp', 'permlane', 'readlane']
const summary = computed(() => {
  const parts = ORDER.filter((c) => counts.value[c] > 0).map((c) => `${CLASS_NAMES[c]} ${counts.value[c]} 条`)
  parts.push(waits.value ? `要等 LDS 的 ${waits.value} 步` : '一步也不用等 LDS')
  return parts.join(' · ')
})

const readout = computed(() => {
  if (!frame.value) {
    return `开始：${LANES} 个 lane 各有一个数（示意，-8 到 8 的整数），加起来是 ${signed(TOTAL)}。一共 ${method.value.steps.length} 步，一步一步往后看。`
  }
  const head = `第 ${step.value} 步：${frame.value.title}。`
  if (step.value < method.value.steps.length) return head
  const tail: Record<ReduceId, string> = {
    lds: `lane 0 读到 ${signed(TOTAL)}，就是 ${LANES} 个数的和；别的 lane 手里的数不再用。`,
    shfl: `${LANES} 个 lane 手里都是 ${signed(TOTAL)}：蝶形每一步两两交换，人人都拿到全部的和。`,
    dpp_xmask: `${LANES} 个 lane 手里都是 ${signed(TOTAL)}，一条读写 LDS 的指令也没有。`,
    dpp_shr: `SGPR 里是 ${signed(TOTAL)}，整个 wave 都用这一份；别的 lane 的 VGPR 里是中间结果，不再用。`,
  }
  return head + tail[id.value]
})
</script>

<template>
  <section class="rs" :aria-labelledby="titleId">
    <header class="rs__head">
      <span class="rs__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rs__title">一个 wave 合 {{ LANES }} 个数</strong>
      <span class="rs__tag">数是示意 · 指令照 Notebook 的源码</span>
    </header>
    <p class="rs__rules">{{ method.label }}：{{ method.origin }}。格子是每个 lane 手里的数，这一步取了数的格子标出加的是谁（「+12」是 lane 12 的，「+格12」是 LDS 第 12 格的）。</p>

    <div class="rs__knobs">
      <Knob label="做法" :options="METHOD_OPTIONS" v-model="id" />
      <Knob label="第几步" :min="0" :max="method.steps.length" unit="步" v-model="step" />
    </div>

    <div class="rs__body">
      <figure class="rs__figure" aria-hidden="true">
        <div v-for="(row, r) in rows" :key="r" class="rs__row">
          <span class="rs__row-name">第 {{ r + 1 }} 行</span>
          <ol class="rs__cells">
            <li v-for="c in row" :key="c.lane" class="rs__cell" :class="{ 'is-active': c.active, 'is-idle': c.idle }">
              <span class="rs__value">{{ c.value }}</span>
              <span class="rs__from">{{ c.from || c.lane }}</span>
            </li>
          </ol>
        </div>
        <div v-if="lds" class="rs__row">
          <span class="rs__row-name">LDS</span>
          <ol class="rs__cells is-lds">
            <li v-for="s in lds" :key="s.slot" class="rs__slot" :class="{ 'is-changed': s.changed && s.value }">
              {{ s.value }}
            </li>
          </ol>
        </div>
        <p v-if="frame && frame.scalar !== null" class="rs__sgpr">SGPR：{{ signed(frame.scalar) }}</p>
      </figure>

      <div class="rs__ops">
        <strong class="rs__ops-title">这一步的指令</strong>
        <ol v-if="frame" class="rs__chips">
          <li v-for="(o, i) in frame.ops" :key="i" class="rs__chip" :class="o.class ? `is-${o.class}` : ''">{{ o.op }}</li>
        </ol>
        <p v-else class="rs__ops-none">还没开始。</p>
      </div>
    </div>

    <p class="rs__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="rs__summary">合一次一共：{{ summary }}。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-5 的场景。 */
.rs {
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

.rs__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rs__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rs__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rs__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rs__rules,
.rs__summary {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.rs__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.rs__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 13em;
  gap: 16px;
  align-items: start;
}

.rs__figure {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
}

.rs__row {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  align-items: center;
  gap: 8px;
}

.rs__row-name {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rs__cells {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rs__cell,
.rs__slot {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 2.6em;
  margin: 0;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 6px;
  background: var(--hg-surface-2);
  font-family: var(--hg-font-mono);
  line-height: 1.2;
}

.rs__value {
  font-size: 13px;
  font-weight: 700;
}

.rs__from {
  color: var(--hg-ink-3);
  font-size: 10px;
  white-space: nowrap;
}

.rs__cell.is-active {
  border-color: var(--hg-group-0);
  background: var(--hg-group-0-soft);
}

.rs__cell.is-active .rs__from {
  color: var(--hg-sky-ink);
  font-weight: 700;
}

.rs__cell.is-idle {
  border-style: dashed;
  background: var(--hg-surface);
  color: var(--hg-ink-3);
}

.rs__slot {
  min-height: 2em;
  border-style: dashed;
  font-size: 12px;
}

.rs__slot.is-changed {
  border-style: solid;
  border-color: var(--hg-group-3);
  background: var(--hg-group-3-soft);
}

.rs__sgpr {
  align-self: flex-start;
  margin: 0;
  padding: 2px 10px;
  border: var(--hg-border-width) solid var(--hg-group-2);
  border-radius: 6px;
  background: var(--hg-group-2-soft);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 700;
}

.rs__ops {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.rs__ops-title {
  font-size: 13px;
}

.rs__ops-none {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.rs__chips {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rs__chip {
  margin: 0;
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left-width: 4px;
  border-radius: 6px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

/* 指令按类别上色：读写 LDS 和 barrier 橙、借 LDS 硬件换数的天蓝、DPP 青、permlane 紫、readlane 粉；普通运算不上色。 */
.rs__chip.is-lds,
.rs__chip.is-barrier {
  border-left-color: var(--hg-group-3);
}

.rs__chip.is-wait {
  border-left-color: var(--hg-error);
}

.rs__chip.is-crossbar {
  border-left-color: var(--hg-group-0);
}

.rs__chip.is-dpp {
  border-left-color: var(--hg-group-1);
}

.rs__chip.is-permlane {
  border-left-color: var(--hg-group-2);
}

.rs__chip.is-readlane {
  border-left-color: var(--hg-group-4);
}

@media (max-width: 720px) {
  .rs__body {
    grid-template-columns: minmax(0, 1fr);
  }

  .rs__chips {
    flex-direction: row;
    flex-wrap: wrap;
  }
}

/* 一行 16 个 lane 在窄屏上折成两排，每排 8 个。 */
@media (max-width: 560px) {
  .rs__row {
    grid-template-columns: minmax(0, 1fr);
    gap: 4px;
  }

  .rs__cells {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
}

.rs__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

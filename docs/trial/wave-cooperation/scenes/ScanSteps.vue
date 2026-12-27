<script setup lang="ts">
/**
 * 3-6 探索三「前缀和」（关卡自己的 scenes，不用登记组件）。
 *
 * 三个旋钮：换法（__shfl_up，编出来是 ds_bpermute；DPP row_shr 加 readlane）、每个 lane 几个数（1 个；4 个是 Triton 一个
 * wave 扫 128 个数的排法，也是挑战的第一个方向）和第几步。Hillis–Steele：第 d 步每个 lane 加上往前第 d 个 lane 的，往前没有
 * 的不加。格子是每个 lane 手里的数（每个 lane 4 个数时，是它正在扫的那个和），这一步加了数的格子标出加的是谁。旁边是这一步的
 * 指令，下面是 lane 之间一共要的换数指令、平均每个数几条。规则在 waves.ts 的 scanPlan；数是示意。画面 aria-hidden，读数写
 * 同样的事。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  CLASS_NAMES, LANES, PER_LANE_OPTIONS, ROW, SCAN_METHODS, cumsum, scanPlan, signed, stepCounts, type ExchangeClass,
  type ScanId,
} from '../waves.ts'

const uid = useId()
const titleId = `${uid}-title`

const METHOD_OPTIONS = SCAN_METHODS.map((m) => ({ value: m.id, label: m.label }))
const PER_LANE = PER_LANE_OPTIONS.map((n) => ({ value: n, label: `${n} 个` }))
const id = ref<ScanId>('shfl')
const perLane = ref<number>(1)
const step = ref(0)
const plan = computed(() => scanPlan(id.value, perLane.value))
// 换了换法或者每个 lane 的个数，从头看
watch([id, perLane], () => { step.value = 0 })

const frame = computed(() => (step.value === 0 ? null : plan.value.steps[step.value - 1]))
/** 开始时每个 lane 手里的数：1 个数时是它自己的，4 个数时还没扫，先写第一个。 */
const start = computed(() => Array.from({ length: LANES }, (_, lane) => plan.value.values[lane * plan.value.perLane]))
const rows = computed(() => [0, 1].map((row) => Array.from({ length: ROW }, (_, i) => {
  const lane = row * ROW + i
  const from = frame.value ? frame.value.from[lane] : -1
  return { lane, value: signed(frame.value ? frame.value.lanes[lane] : start.value[lane]), from: from >= 0 ? `+${from}` : '' }
})))

const counts = computed(() => stepCounts(plan.value.steps))
const ORDER: readonly ExchangeClass[] = ['crossbar', 'dpp', 'permlane', 'readlane']
const exchanges = computed(() => ORDER.reduce((sum, c) => sum + counts.value[c], 0))
const waits = computed(() => plan.value.steps.filter((s) => s.ops.some((o) => o.class === 'wait')).length)
const laneSteps = computed(() => plan.value.steps.filter((s) => s.from.some((f) => f >= 0)).length)
const summary = computed(() => {
  const parts = ORDER.filter((c) => counts.value[c] > 0).map((c) => `${CLASS_NAMES[c]} ${counts.value[c]} 条`)
  parts.push(waits.value ? `要等 LDS 的 ${waits.value} 步` : '一步也不用等 LDS')
  const each = exchanges.value / plan.value.count
  return `一个 wave 扫 ${plan.value.count} 个数，lane 之间换了 ${laneSteps.value} 次数：${parts.join(' · ')}；平均每个数 ${Number(each.toFixed(3))} 条换数的指令。`
})

const readout = computed(() => {
  const { perLane: n, count, steps, result, values } = plan.value
  if (!frame.value) {
    return n === 1
      ? `开始：${LANES} 个 lane 各有一个数（示意）。扫完以后，lane $i$ 手里要是前 $i + 1$ 个数的和。一共 ${steps.length} 步。`
      : `开始：每个 lane 拿 ${n} 个挨着的数（lane $i$ 拿第 $${n}i$ 到 $${n}i + ${n - 1}$ 个），一个 wave ${count} 个。格子里先写每个 lane 的第一个数。一共 ${steps.length} 步。`
  }
  const head = `第 ${step.value} 步：${frame.value.title}。`
  if (step.value < steps.length) return head
  const right = result.every((v, i) => v === cumsum(values)[i])
  const check = right ? `${count} 个位置和 torch.cumsum 逐个相同` : '和 torch.cumsum 对不上'
  if (n === 1) return `${head}扫完：lane $i$ 手里是前 $i + 1$ 个数的和，${check}。`
  const last = frame.value.quads?.[LANES - 1] ?? []
  return `${head}扫完：lane ${LANES - 1} 的 ${n} 个数是 ${last.map(signed).join('、')}，${check}。`
})
</script>

<template>
  <section class="ss" :aria-labelledby="titleId">
    <header class="ss__head">
      <span class="ss__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ss__title">一个 wave 里的前缀和</strong>
      <span class="ss__tag">数是示意 · 指令照 Notebook 的源码</span>
    </header>
    <p class="ss__rules">Hillis–Steele：按跨度 <RichText text="$d = 1$、" />2、4、8、16 走 5 步，每步每个 lane 加上往前第 <RichText text="$d$" /> 个 lane 手里的数，往前没有的不加。格子是每个 lane 手里的数，加了数的格子标出加的是谁（「+12」是 lane 12 的）。</p>

    <div class="ss__knobs">
      <Knob label="换法" :options="METHOD_OPTIONS" v-model="id" />
      <Knob label="每个 lane 几个数" :options="PER_LANE" v-model="perLane" />
      <Knob label="第几步" :min="0" :max="plan.steps.length" unit="步" v-model="step" />
    </div>

    <div class="ss__body">
      <figure class="ss__figure" aria-hidden="true">
        <div v-for="(row, r) in rows" :key="r" class="ss__row">
          <span class="ss__row-name">第 {{ r + 1 }} 行</span>
          <ol class="ss__cells">
            <li v-for="c in row" :key="c.lane" class="ss__cell" :class="{ 'is-active': c.from }">
              <span class="ss__value">{{ c.value }}</span>
              <span class="ss__from">{{ c.from || c.lane }}</span>
            </li>
          </ol>
        </div>
      </figure>

      <div class="ss__ops">
        <strong class="ss__ops-title">这一步的指令</strong>
        <ol v-if="frame" class="ss__chips">
          <li v-for="(o, i) in frame.ops" :key="i" class="ss__chip" :class="o.class ? `is-${o.class}` : ''">{{ o.op }}</li>
        </ol>
        <p v-else class="ss__ops-none">还没开始。</p>
      </div>
    </div>

    <p class="ss__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="ss__summary">{{ summary }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-5 的场景；格子和指令列同探索二的 ReduceSteps。 */
.ss {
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

.ss__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ss__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ss__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ss__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ss__rules,
.ss__summary {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.ss__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.ss__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 13em;
  gap: 16px;
  align-items: start;
}

.ss__figure {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
}

.ss__row {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  align-items: center;
  gap: 8px;
}

.ss__row-name {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ss__cells {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ss__cell {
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

.ss__value {
  font-size: 13px;
  font-weight: 700;
}

.ss__from {
  color: var(--hg-ink-3);
  font-size: 10px;
  white-space: nowrap;
}

.ss__cell.is-active {
  border-color: var(--hg-group-0);
  background: var(--hg-group-0-soft);
}

.ss__cell.is-active .ss__from {
  color: var(--hg-sky-ink);
  font-weight: 700;
}

.ss__ops {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ss__ops-title {
  font-size: 13px;
}

.ss__ops-none {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.ss__chips {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ss__chip {
  margin: 0;
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left-width: 4px;
  border-radius: 6px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

/* 指令按类别上色，同 ReduceSteps。 */
.ss__chip.is-wait {
  border-left-color: var(--hg-error);
}

.ss__chip.is-crossbar {
  border-left-color: var(--hg-group-0);
}

.ss__chip.is-dpp {
  border-left-color: var(--hg-group-1);
}

.ss__chip.is-readlane {
  border-left-color: var(--hg-group-4);
}

@media (max-width: 720px) {
  .ss__body {
    grid-template-columns: minmax(0, 1fr);
  }

  .ss__chips {
    flex-direction: row;
    flex-wrap: wrap;
  }
}

/* 一行 16 个 lane 在窄屏上折成两排，每排 8 个。 */
@media (max-width: 560px) {
  .ss__row {
    grid-template-columns: minmax(0, 1fr);
    gap: 4px;
  }

  .ss__cells {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
}

.ss__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

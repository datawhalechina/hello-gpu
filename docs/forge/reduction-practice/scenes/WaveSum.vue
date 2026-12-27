<script setup lang="ts">
/**
 * 2-8 探索二「先在组里合起来」（关卡自己的 scenes，不用登记组件）：一组 256 个线程把各自的数合成一个。
 * 步进器一步一步走 Notebook 的 block_sum：第 1–5 步是 wave 0 的 32 个 lane 做 v += __shfl_down(v, d)，d = 16、8、4、2、1；
 * 第 6 步 8 个 wave 的 lane 0 把和放进 LDS，__syncthreads() 等齐；第 7 步线程 0 加上另外 7 个，得到这一组的和。
 * lane 摆成 4 行 8 列：第 r 行第 c 列是 lane 8r + c。这一步加上了别人的数的 lane 实色，交出数的 lane 虚线框，
 * 以后没人用的 lane 变灰（不只靠颜色：格子里写着「交出」或「·」）。数在 reduction.ts（groupValues、shuffleSteps、waveSums）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { GROUP_THREADS, GROUP_WAVES, VALUE_MAX, VALUE_MIN, WAVE, groupValues, shuffleCount, shuffleSteps, sumOf, waveSums } from '../reduction.ts'

const titleId = `${useId()}-title`
const VALUES = groupValues()
const WAVE0 = VALUES.slice(0, WAVE)
const STEPS = shuffleSteps(WAVE0)
const SHUFFLES = shuffleCount(WAVE)
const SUMS = waveSums(VALUES)
const GROUP_SUM = sumOf(VALUES)
const LDS_STEP = SHUFFLES + 1
const LAST = SHUFFLES + 2
const COLS = 8

const step = ref(0)

interface LaneCell {
  lane: number
  text: string
  kind: 'live' | 'added' | 'given' | 'idle'
  label: string
}

/** 这一步每个 lane 的样子：shuffle 做完以后，只有 lane 0 手里的数还要用。 */
const lanes = computed<LaneCell[]>(() => {
  const k = Math.min(step.value, SHUFFLES)
  const now = STEPS[k]
  const prev = k > 0 ? STEPS[k - 1] : null
  const d = now.d
  const after = step.value > SHUFFLES
  return now.v.map((v, lane) => {
    if (v !== null) {
      if (after) return { lane, text: String(v), kind: 'live', label: `lane ${lane}：这个 wave 的和 ${v}` }
      const added = d !== null
      return { lane, text: String(v), kind: added ? 'added' : 'live', label: `lane ${lane}：v = ${v}${added ? `，加上了 lane ${lane + d} 的数` : ''}` }
    }
    if (!after && d !== null && prev && lane < 2 * d && prev.v[lane] !== null) {
      return { lane, text: `交出 ${prev.v[lane]}`, kind: 'given', label: `lane ${lane}：把 ${prev.v[lane]} 交给 lane ${lane - d}` }
    }
    return { lane, text: '·', kind: 'idle', label: `lane ${lane}：结果以后没人用` }
  })
})
const rows = computed(() => Array.from({ length: WAVE / COLS }, (_, r) => lanes.value.slice(r * COLS, (r + 1) * COLS)))

const slots = computed(() => SUMS.map((sum) => (step.value >= LDS_STEP ? String(sum) : '空')))

/** 线程 0 那一行加法，写法同代码：-9 + 11 - 3 + 0……（负数写成减号）。 */
const SUM_TEXT = SUMS.map((v, w) => (w === 0 ? String(v) : `${v < 0 ? '-' : '+'} ${Math.abs(v)}`)).join(' ')

const caption = computed(() => {
  if (step.value > SHUFFLES) return `${SHUFFLES} 步做完：lane 0 手里是这个 wave 的和`
  const d = STEPS[step.value].d
  if (d === null) return '刚读进寄存器：一个线程一个 v'
  if (d === 1) return 'v += __shfl_down(v, 1)：lane 0 加上 lane 1 的 v'
  return `v += __shfl_down(v, ${d})：lane 0–${d - 1} 加上 lane ${d}–${2 * d - 1} 的 v`
})

const readout = computed(() => {
  const k = step.value
  if (k === 0) return `每个线程读进一个数，放在寄存器 \`v\` 里。wave 0 是第 0 到 ${WAVE - 1} 个线程。按 → 走一步。`
  if (k < SHUFFLES) {
    const d = STEPS[k].d as number
    return `第 ${k} 步：lane 0 到 ${d - 1} 各加上往后第 ${d} 个 lane 的 \`v\`。${2 * d} 个数合成了 ${d} 个，后面的 lane 照样做，结果没人用。`
  }
  if (k === SHUFFLES) {
    return `第 ${k} 步：lane 0 加上 lane 1 的 \`v\`，手里是这个 wave ${WAVE} 个数的和 ${STEPS[SHUFFLES].v[0]}。${SHUFFLES} 步，没碰 LDS，也没等谁：一个 wave 的 lane 本来就一起走。`
  }
  if (k === LDS_STEP) {
    return `第 ${k} 步：${GROUP_WAVES} 个 wave 各自走完这 ${SHUFFLES} 步，lane 0 把和放进 LDS 的 \`lds[0]\` 到 \`lds[${GROUP_WAVES - 1}]\`。\`__syncthreads()\` 等这一组的 wave 都放好。`
  }
  return `第 ${k} 步：线程 0 把 \`lds[1]\` 到 \`lds[${GROUP_WAVES - 1}]\` 加到自己的 \`v\` 上，这一组 ${GROUP_THREADS} 个数合成一个：${GROUP_SUM}。block 那一轮拿它原子加一次；两阶段把它写进 \`out[blockIdx.x]\`。`
})

const ledger = computed(() => {
  const k = step.value
  return [
    { name: 'wave 内交换', value: `${Math.min(k, SHUFFLES)} / ${SHUFFLES} 步` },
    { name: 'LDS', value: k < LDS_STEP ? '没用' : k === LDS_STEP ? `写 ${GROUP_WAVES} 个` : `写 ${GROUP_WAVES} 个，读 ${GROUP_WAVES - 1} 个` },
    { name: '__syncthreads()', value: k < LDS_STEP ? '0 次' : '1 次' },
    { name: '这一组交出去', value: k < LAST ? '—' : `1 个数（${GROUP_SUM}）` },
  ]
})
</script>

<template>
  <section class="ws" :aria-labelledby="titleId">
    <header class="ws__head">
      <span class="ws__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ws__title">一组 {{ GROUP_THREADS }} 个数合成一个</strong>
      <span class="ws__tag">示意图</span>
    </header>
    <p class="ws__rules">
      一组 {{ GROUP_THREADS }} 个线程是 {{ GROUP_WAVES }} 个 wave（wave {{ WAVE }}），每个线程读进一个 {{ VALUE_MIN }} 到 {{ VALUE_MAX }} 的整数。上面画 wave 0 的 {{ WAVE }} 个 lane，下面画 {{ GROUP_WAVES }} 个 wave 的和怎样经过 LDS 合起来。
    </p>

    <div class="ws__knobs">
      <Knob label="走到第几步" mode="step" :min="0" :max="LAST" unit="步" v-model="step" />
    </div>

    <div class="ws__wave">
      <p class="ws__caption">wave 0 · <code translate="no">{{ caption }}</code></p>
      <table class="ws__grid">
        <caption class="ws__sr">wave 0 的 {{ WAVE }} 个 lane，第 r 行第 c 列是 lane 8r + c</caption>
        <tbody>
          <tr v-for="(row, r) in rows" :key="r">
            <td
              v-for="cell in row"
              :key="cell.lane"
              class="ws__lane"
              :class="`is-${cell.kind}`"
              :aria-label="cell.label"
            >
              <span class="ws__no">{{ cell.lane }}</span>
              <span class="ws__v">{{ cell.text }}</span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="ws__lds">
      <p class="ws__caption">LDS · 每个 wave 的和放一格<template v-if="step >= LDS_STEP"> · <code translate="no">__syncthreads()</code> 等齐了</template></p>
      <ol class="ws__slots" :aria-label="`LDS 里的 ${GROUP_WAVES} 格`">
        <li
          v-for="(slot, w) in slots"
          :key="w"
          class="ws__slot"
          :class="{ 'is-full': step >= LDS_STEP, 'is-mine': w === 0 }"
          :aria-label="`lds[${w}]：${slot === '空' ? '空' : `wave ${w} 的和 ${slot}`}`"
        >
          <span class="ws__no">lds[{{ w }}]</span>
          <span class="ws__v">{{ slot }}</span>
        </li>
      </ol>
      <p v-if="step >= LAST" class="ws__total">
        线程 0：<code translate="no">{{ SUM_TEXT }} = {{ GROUP_SUM }}</code>
      </p>
    </div>

    <dl class="ws__ledger">
      <div v-for="item in ledger" :key="item.name" class="ws__stat">
        <dt>{{ item.name }}</dt>
        <dd>{{ item.value }}</dd>
      </div>
    </dl>

    <p class="ws__readout" aria-live="polite"><RichText :text="readout" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 的场景。 */
.ws {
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

.ws__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ws__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ws__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ws__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ws__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ws__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ws__caption {
  margin: 0 0 6px;
  color: var(--hg-ink-3);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ws__caption code {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.ws__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

/* ---------- wave 0 的 32 个 lane：4 行 8 列 ---------- */

.ws__grid {
  display: table;
  width: 100%;
  margin: 0;
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 4px;
}

.ws__grid td {
  padding: 0;
  border: 0;
  background: none;
}

.ws__lane,
.ws__slot {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 0;
  margin: 0;
  padding: 3px 2px;
  border: 2px solid transparent;
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  line-height: 1.2;
  text-align: center;
}

.ws__grid td.ws__lane {
  display: table-cell;
  vertical-align: middle;
}

.ws__grid td .ws__no,
.ws__grid td .ws__v {
  display: block;
}

.ws__no {
  color: var(--hg-ink-3);
  font-size: 11px;
}

.ws__v {
  font-size: 13px;
  font-weight: 700;
  white-space: nowrap;
}

.ws__lane.is-live {
  background: var(--hg-group-1-soft);
}

.ws__lane.is-added {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.ws__lane.is-given {
  border: 2px dashed var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.ws__lane.is-given .ws__v {
  color: var(--hg-ink-2);
  font-size: 11px;
  font-weight: 400;
}

.ws__lane.is-idle {
  background: var(--hg-surface-2);
}

.ws__lane.is-idle .ws__v {
  color: var(--hg-ink-3);
}

/* ---------- LDS：8 格，一个 wave 一格 ---------- */

.ws__slots {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ws__slot {
  border: 2px dashed var(--hg-border);
  background: var(--hg-surface);
}

.ws__slot .ws__v {
  color: var(--hg-ink-3);
  font-weight: 400;
}

.ws__slot.is-full {
  border-style: solid;
  border-color: var(--hg-border-strong);
  background: var(--hg-group-2-soft);
}

.ws__slot.is-full .ws__v {
  color: var(--hg-ink);
  font-weight: 700;
}

.ws__slot.is-full.is-mine {
  border-color: var(--hg-accent);
}

.ws__total {
  margin: 8px 0 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

.ws__total code {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

/* ---------- 这一组用了什么 ---------- */

.ws__ledger {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
}

.ws__stat {
  min-width: 0;
  padding: 6px 10px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.ws__stat dt {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.ws__stat dd {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.ws__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

@media (max-width: 640px) {
  .ws {
    padding: 16px;
  }

  .ws__grid {
    border-spacing: 2px;
  }

  .ws__v {
    font-size: 12px;
  }

  .ws__lane.is-given .ws__v {
    font-size: 10px;
    white-space: normal;
  }

  .ws__slots {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }

  .ws__ledger {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>

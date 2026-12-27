<script setup lang="ts">
/**
 * 2-9 探索二「一行交给一组」（关卡自己的 scenes，不用登记组件）：一行 16 个数交给 4 个线程，分三遍算 softmax。
 * route 定哪条路线，放在对应的 RouteBlock 里：HIP 是一组 4 个线程（blockDim.x = 4），合并用 rows_f32 的 block_max、
 * block_sum；Triton 是一个 program 一次读 BLOCK = 4 个数，第 c 个位置各记各的，合并用 tl.max、tl.sum。
 * 表把这一行折成 4 列：一竖排归一个线程（位置），一横排是循环的一圈（相邻的线程读相邻的数）。步进器走三遍和两次合并：
 * 第一遍各自求最大值 → 合成整行的 → 第二遍各自求指数和 → 合成整行的 → 第三遍写输出；旁边记这一行读了几遍、写了几遍。
 * 第一遍以后，每一竖排里最大的数加下划线；合成以后，整行最大的那个加框，格子里写着「最大」（不只靠颜色）。
 * 数在 softmax.ts（teamPlan、teamLedger）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import type { Route } from '../../route-advanced/launch.ts'
import { NOTEBOOK_COLS, ROW_BLOCK, ROW_GROUP_THREADS, TEAM_ROW, TEAM_SIZE, TEAM_STEPS, teamLedger, teamPlan, valueText } from '../softmax.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const PLAN = teamPlan()
const COLS = TEAM_ROW.length
const LAPS = COLS / TEAM_SIZE
const ROW_MAX = PLAN.max.toFixed(1)
const ROW_SUM = valueText(PLAN.sum)
const TOP_COL = TEAM_ROW.indexOf(PLAN.max)
const TOP_WORKER = TOP_COL % TEAM_SIZE

const step = ref(0)
const ledger = computed(() => teamLedger(step.value))

const names = computed(() => (props.route === 'hip'
  ? {
      who: '线程',
      group: `一组 ${TEAM_SIZE} 个线程`,
      stride: 'blockDim.x',
      max: 'block_max(m)',
      sum: 'block_sum(s)',
      real: `Notebook 里一组 ${ROW_GROUP_THREADS} 个线程管一行 ${NOTEBOOK_COLS} 个数，每个线程管 ${NOTEBOOK_COLS / ROW_GROUP_THREADS} 列`,
    }
  : {
      who: '位置',
      group: `一个 program，BLOCK = ${TEAM_SIZE}`,
      stride: 'BLOCK',
      max: 'tl.max(m, axis=0)',
      sum: 'tl.sum(s, axis=0)',
      real: `Notebook 里 \`BLOCK = ${ROW_BLOCK}\`，一个 program 管一行 ${NOTEBOOK_COLS} 个数，每个位置管 ${NOTEBOOK_COLS / ROW_BLOCK} 列`,
    }))

/** 每一横排是循环的一圈：第 lap 圈读第 4·lap 到 4·lap + 3 列。 */
const laps = computed(() => Array.from({ length: LAPS }, (_, lap) => ({
  label: `第 ${lap * TEAM_SIZE}–${lap * TEAM_SIZE + TEAM_SIZE - 1} 列`,
  cells: Array.from({ length: TEAM_SIZE }, (_, t) => {
    const c = lap * TEAM_SIZE + t
    const worker = PLAN.workers[t]
    const read = step.value >= 1
    return {
      c,
      x: TEAM_ROW[c].toFixed(1),
      /** 第二遍算过 e^(x − m)，第三遍写出了结果。 */
      extra: step.value >= TEAM_STEPS ? `→ ${valueText(PLAN.out[c])}` : step.value >= 3 ? `e = ${valueText(PLAN.exps[c])}` : '',
      mine: read && TEAM_ROW[c] === worker.max,
      top: step.value >= 2 && c === TOP_COL,
    }
  }),
})))

const workerM = computed(() => PLAN.workers.map((w) => (step.value === 0 ? '$-\\infty$' : step.value === 1 ? w.max.toFixed(1) : ROW_MAX)))
const workerS = computed(() => PLAN.workers.map((w) => (step.value < 3 ? '0' : step.value === 3 ? valueText(w.sum) : ROW_SUM)))

const merged = computed(() => ({
  m: step.value >= 2 ? ROW_MAX : '—',
  s: step.value >= 4 ? ROW_SUM : '—',
}))

const caption = computed(() => {
  const n = names.value
  return [
    `还没开始：每个${n.who}的 $m = -\\infty$，$s = 0$`,
    '第一遍：各自求最大值',
    `${n.max}：合成整行的最大值`,
    '第二遍：各自求 $\\sum e^{x-m}$',
    `${n.sum}：合成整行的指数和`,
    '第三遍：写 $e^{x-m} / s$',
  ][step.value]
})

const readout = computed(() => {
  const n = names.value
  switch (step.value) {
    case 0:
      return `一行 ${COLS} 个数交给${n.group}（示意）。${n.who} $t$ 从第 $t$ 列起，每次隔 ${n.stride} = ${TEAM_SIZE} 列取一个：表里一竖排归一个${n.who}，一横排是循环的一圈，相邻的${n.who}读相邻的数。按 → 走一步。`
    case 1:
      return `第一遍：每个${n.who}把自己那一竖排读一遍，记下最大值。${n.who} ${TOP_WORKER} 手里是 ${ROW_MAX}，别的${n.who}还不知道。`
    case 2:
      return `\`${n.max}\`：${TEAM_SIZE} 个 $m$ 合成整行的最大值 ${ROW_MAX}，每个${n.who}都拿到一份。第二遍每个数都要减它，所以谁都不能少。`
    case 3:
      return `第二遍：每个${n.who}把自己那一竖排再读一遍，算 $e^{x-${ROW_MAX}}$ 加起来。每个${n.who}只有自己那一份。`
    case 4:
      return `\`${n.sum}\`：合成整行的指数和 ${ROW_SUM}，每个${n.who}都拿到一份。`
    default:
      return `第三遍：每个${n.who}把自己那一竖排读第三遍，写出 $e^{x-m} / s$，这一行的结果加起来是 1。三遍各把这一行读一遍，写一遍；最少只要读一遍、写一遍。`
  }
})
</script>

<template>
  <section class="rt" :aria-labelledby="titleId">
    <header class="rt__head">
      <span class="rt__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rt__title">一行 {{ COLS }} 个数，{{ names.group }}</strong>
      <span class="rt__tag">示意</span>
    </header>
    <p class="rt__rules">
      表把这一行折成 {{ TEAM_SIZE }} 列：一竖排归一个{{ names.who }}，一横排是循环的一圈。<RichText :text="names.real" />，分工一样。
    </p>

    <div class="rt__knobs">
      <Knob label="走到第几步" mode="step" :min="0" :max="TEAM_STEPS" unit="步" v-model="step" />
    </div>

    <table class="rt__table">
      <caption class="rt__caption"><RichText :text="caption" /></caption>
      <colgroup>
        <col class="rt__lapcol" />
        <col v-for="w in PLAN.workers" :key="w.id" />
      </colgroup>
      <thead>
        <tr>
          <td />
          <th v-for="w in PLAN.workers" :key="w.id" scope="col">{{ names.who }} {{ w.id }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="lap in laps" :key="lap.label">
          <th scope="row">{{ lap.label }}</th>
          <td
            v-for="cell in lap.cells"
            :key="cell.c"
            :class="{ 'is-read': step >= 1, 'is-mine': cell.mine, 'is-top': cell.top }"
          >
            <span class="rt__c">第 {{ cell.c }} 列<template v-if="cell.top"> · 最大</template></span>
            <b>{{ cell.x }}</b>
            <span v-if="cell.extra" class="rt__extra">{{ cell.extra }}</span>
          </td>
        </tr>
      </tbody>
      <tfoot>
        <tr>
          <th scope="row"><RichText text="$m$" /></th>
          <td v-for="(v, t) in workerM" :key="t" :class="{ 'is-merged': step >= 2 }"><RichText :text="v" /></td>
        </tr>
        <tr>
          <th scope="row"><RichText text="$s$" /></th>
          <td v-for="(v, t) in workerS" :key="t" :class="{ 'is-merged': step >= 4 }">{{ v }}</td>
        </tr>
      </tfoot>
    </table>

    <dl class="rt__ledger">
      <div class="rt__stat">
        <dt><RichText text="整行的 $m$" /></dt>
        <dd>{{ merged.m }}</dd>
      </div>
      <div class="rt__stat">
        <dt><RichText text="整行的 $s$" /></dt>
        <dd>{{ merged.s }}</dd>
      </div>
      <div class="rt__stat">
        <dt>读这一行</dt>
        <dd>{{ ledger.reads }} 遍</dd>
      </div>
      <div class="rt__stat">
        <dt>写结果</dt>
        <dd>{{ ledger.writes }} 遍</dd>
      </div>
    </dl>

    <p class="rt__readout" aria-live="polite"><RichText :text="readout" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7、2-8 的场景。 */
.rt {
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

.rt__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rt__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rt__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rt__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rt__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.rt__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 一行折成 4 列：一竖排一个线程 ---------- */

.rt__table {
  display: table;
  width: 100%;
  margin: 0;
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 4px;
  font-size: 13px;
}

.rt__caption {
  padding-bottom: 4px;
  color: var(--hg-ink-3);
  font-size: 13px;
  text-align: left;
}

.rt__table th,
.rt__table td {
  padding: 4px 6px;
  border: 0;
  background: none;
  text-align: center;
  vertical-align: middle;
  overflow-wrap: anywhere;
}

.rt__table thead th {
  color: var(--hg-ink-2);
  font-size: 12px;
  font-weight: 600;
}

.rt__lapcol {
  width: 22%;
}

.rt__table tbody th,
.rt__table tfoot th {
  color: var(--hg-ink-3);
  font-size: 12px;
  font-weight: 500;
  text-align: right;
}

.rt__table tbody td {
  border: 2px solid transparent;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  font-family: var(--hg-font-mono);
  line-height: 1.25;
}

.rt__table tbody td.is-read {
  background: var(--hg-group-1-soft);
}

.rt__table tbody td.is-mine b {
  text-decoration: underline;
  text-underline-offset: 3px;
}

.rt__table tbody td.is-top {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.rt__c,
.rt__extra {
  display: block;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-body);
  font-size: 11px;
}

.rt__extra {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
}

.rt__table b {
  display: block;
  font-size: 14px;
}

.rt__table tfoot td {
  border-top: var(--hg-border-width) solid var(--hg-border);
  font-family: var(--hg-font-mono);
  font-weight: 700;
}

.rt__table tfoot td.is-merged {
  color: var(--hg-accent-ink);
}

.rt__ledger {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
}

.rt__stat {
  min-width: 0;
  padding: 6px 10px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.rt__stat dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.rt__stat dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.rt__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

@media (max-width: 640px) {
  .rt {
    padding: 16px;
  }

  .rt__table {
    border-spacing: 2px;
  }

  .rt__table th,
  .rt__table td {
    padding: 3px 2px;
  }

  .rt__lapcol {
    width: 18%;
  }

  .rt__table tbody th,
  .rt__table tfoot th {
    font-size: 11px;
  }

  .rt__ledger {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>

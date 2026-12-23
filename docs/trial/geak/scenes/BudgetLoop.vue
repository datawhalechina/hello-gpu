<script setup lang="ts">
/**
 * 3-12 探索二「小预算跑一次，花在哪」（关卡自己的 scenes，不用登记组件）：对应 Notebook 动手第二段的 geak.Run(budget=2)、
 * run.start()、run.status()。
 *
 * 照 v4.3.0 kernel_lane.js 的主循环把一次运行走一遍（geak.ts 的 simulate）：三个旋钮是读者的假设——预算、TechLead 每轮
 * 计划几个方向、每一轮的结果；下面是代码定的事——每一轮派几个方向、启动哪些子 Agent（标签同 GEAK 的运行轨迹，也是
 * run.status() 里「最近交回的」那一栏）、什么时候停。每一段子 Agent 都是一段带工具的 Claude Code 会话。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import { DEFAULTS, NOTEBOOK_BUDGET, STOP_NAMES, simulate, type LoopEvent, type PlanChoice, type RoundOutcome } from '../geak.ts'

const uid = useId()
const titleId = `${uid}-title`

const budget = ref(NOTEBOOK_BUDGET)
const plan = ref<PlanChoice>(2)
const outcome = ref<RoundOutcome>('commit')

const BUDGETS = [
  { value: 2, label: '2（Notebook）' },
  { value: 4, label: '4' },
  { value: 6, label: '6（GEAK 默认）' },
]
const PLANS = [
  { value: 1, label: '1 个' },
  { value: 2, label: '2 个' },
  { value: 3, label: '3 个' },
  { value: 'deep', label: '1 个 deep_explore' },
]
const OUTCOMES = [
  { value: 'commit', label: '换上了' },
  { value: 'flat', label: '算数，没快过 2%' },
  { value: 'fail', label: '都没过 verify' },
]

/** 标签的前缀是谁：同 GEAK 运行轨迹里的 label。 */
const LEGEND: readonly { prefix: string; who: string }[] = [
  { prefix: 'tech_lead:plan', who: 'TechLead 定方向' },
  { prefix: 'eng / deep', who: '工程师改源码（花预算）' },
  { prefix: 'verify', who: 'verify_engineer 重测' },
  { prefix: 'integrate', who: 'Integrator 合并' },
  { prefix: 'commit', who: '把赢家提交进标准工作区' },
  { prefix: 'reprofile', who: '重新看瓶颈' },
  { prefix: 'tech_lead:memory', who: 'TechLead 写黑板和台账' },
  { prefix: 'storage:reclaim', who: '清掉用不着的副本' },
]

const run = computed(() => simulate({ budget: budget.value, plan: plan.value, outcome: outcome.value }))

type AgentEvent = Extract<LoopEvent, { kind: 'agent' }>
/** 每一轮拆成两样：子 Agent 的标签（一排小块），和代码做的决定（一句话）。 */
const rounds = computed(() => run.value.rounds.map((r) => ({
  ...r,
  agents: r.events.filter((e): e is AgentEvent => e.kind === 'agent'),
  notes: r.events.flatMap((e) => (e.kind === 'code' ? [e.text] : [])),
})))

const planText = computed(() => (plan.value === 'deep' ? `一个 deep_explore（算 ${DEFAULTS.deepCost}）` : ` ${plan.value} 个方向`))

const stopText = computed(() => {
  const r = run.value
  const n = r.rounds.length
  if (r.stop === 'budget') return `第 ${n} 轮派完，预算 ${r.spent}/${budget.value} 用完，不再开新的一轮`
  return `连续 ${DEFAULTS.maxNoImprove} 轮没进展，预算还剩 ${budget.value - r.spent} 个也停`
})

const readout = computed(() => {
  const r = run.value
  return `预算 ${budget.value}、TechLead 每轮计划${planText.value}：GEAK 跑 ${r.rounds.length} 轮，${stopText.value}。花预算的只有 ${r.paid} 段工程师，Workflow 却一共启动了 ${r.sessions} 段 Claude Code 会话${r.maybe ? '，Director 收下、确实变快时再加 1 段写经验卡片' : ''}。每一段都能在机器上执行命令。`
})
</script>

<template>
  <section class="bl" :aria-labelledby="titleId">
    <header class="bl__head">
      <span class="bl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bl__title">预算花在哪</strong>
      <span class="bl__tag">照 kernel_lane.js 推</span>
    </header>
    <p class="bl__rules">
      照 v4.3.0 的 kernel_lane.js 把一次运行走一遍。三个旋钮是你的假设：预算、TechLead 每轮计划几个方向、每一轮的结果。派几个、启动哪些子 Agent、什么时候停，是代码定的。专长的名字是示意，TechLead 自己挑。
    </p>

    <div class="bl__controls">
      <Knob label="预算（方向数）" code="budget" :options="BUDGETS" v-model="budget" />
      <Knob label="TechLead 每轮计划" :options="PLANS" v-model="plan" />
      <Knob label="每一轮的结果" :options="OUTCOMES" v-model="outcome" />
    </div>

    <dl class="bl__legend" aria-label="子 Agent 的标签">
      <div v-for="item in LEGEND" :key="item.prefix">
        <dt><code translate="no">{{ item.prefix }}</code></dt>
        <dd>{{ item.who }}</dd>
      </div>
    </dl>

    <ol class="bl__timeline" aria-live="polite">
      <li class="bl__phase">
        <p class="bl__phase-head">开始之前 · {{ run.start.length }} 段</p>
        <ul class="bl__chips">
          <li v-for="s in run.start" :key="s.label" class="bl__chip"><code translate="no">{{ s.label }}</code></li>
        </ul>
        <p class="bl__note">Director 建评测环境、认卡；TechLead 读 kernel；benchmark_engineer 写 COMMANDMENT、量起点；profile_engineer 看起点的瓶颈。</p>
      </li>
      <li v-for="r in rounds" :key="r.round" class="bl__phase" :class="{ 'is-commit': r.committed }">
        <p class="bl__phase-head">
          第 {{ r.round }} 轮 · 派 {{ r.sent }} 个方向 · 预算 {{ r.spent }}/{{ budget }} · {{ r.agents.length }} 段
          <span class="bl__mark">{{ r.committed ? '换上了' : '没换' }}</span>
        </p>
        <ul class="bl__chips">
          <li v-for="s in r.agents" :key="s.label" class="bl__chip" :class="{ 'is-paid': s.cost > 0 }">
            <code translate="no">{{ s.label }}</code><span v-if="s.cost > 0" class="bl__cost">花 {{ s.cost }}</span>
          </li>
        </ul>
        <p class="bl__note">代码：{{ r.notes.join('；') }}。</p>
      </li>
      <li class="bl__phase is-end">
        <p class="bl__phase-head">停：{{ STOP_NAMES[run.stop] }} · 收尾 {{ run.end.length }} 段</p>
        <ul class="bl__chips">
          <li v-for="s in run.end" :key="s.label" class="bl__chip"><code translate="no">{{ s.label }}</code></li>
          <li v-if="run.maybe" class="bl__chip is-maybe"><code translate="no">{{ run.maybe.label }}</code><span class="bl__cost">看 Director</span></li>
        </ul>
        <p class="bl__note">TechLead 写报告和最终补丁；Director 从原始任务重放、和真起点比；入口脚本再派一段把用量写成文件。</p>
      </li>
    </ol>

    <dl class="bl__totals">
      <div><dt>跑了</dt><dd>{{ run.rounds.length }} 轮</dd></div>
      <div><dt>预算</dt><dd>{{ run.spent }} / {{ budget }}</dd></div>
      <div><dt>子 Agent 会话</dt><dd>{{ run.sessions }} 段{{ run.maybe ? ' + 1' : '' }}</dd></div>
      <div><dt>花预算的</dt><dd>{{ run.paid }} 段</dd></div>
    </dl>

    <p class="bl__readout">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10、3-11 的几个场景；花预算的工程师用强调色的边。 */
.bl {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.bl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bl__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.bl__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.bl__legend {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 2px 14px;
  margin: 0;
  font-size: 13px;
}

.bl__legend div {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0 6px;
}

.bl__legend dd {
  margin: 0;
  color: var(--hg-ink-2);
}

.bl__timeline {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bl__phase {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 3px solid var(--hg-idle);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.bl__phase.is-commit {
  border-left-color: var(--hg-accent-ink);
}

.bl__phase.is-end {
  border-left-color: var(--hg-violet);
}

.bl__phase-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.bl__mark {
  margin-left: auto;
  padding: 0 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  font-size: 12px;
}

.bl__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bl__chip {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  max-width: 100%;
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
}

.bl__chip code {
  padding: 0;
  background: none;
  font-size: 12.5px;
  overflow-wrap: anywhere;
}

.bl__chip.is-paid {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

.bl__chip.is-maybe {
  border-style: dashed;
}

.bl__cost {
  color: var(--hg-ink-2);
  font-size: 12px;
  white-space: nowrap;
}

.bl__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13.5px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.bl__totals {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  margin: 0;
  font-size: 14px;
}

.bl__totals div {
  display: flex;
  gap: 6px;
}

.bl__totals dt {
  color: var(--hg-ink-2);
}

.bl__totals dd {
  margin: 0;
  font-weight: 600;
}

.bl__readout {
  margin: 0;
  font-size: 15px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

@media (max-width: 640px) {
  .bl {
    padding: 16px;
  }
}
</style>

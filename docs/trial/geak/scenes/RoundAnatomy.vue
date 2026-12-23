<script setup lang="ts">
/**
 * 3-12 探索一「拆开一轮」（关卡自己的 scenes，不用登记组件）：kernel_workflow 的一轮拆成 11 个环节，对应 Notebook 动手
 * 第一段的 geak.anatomy()。
 *
 * 上面是 11 个环节，按谁来做上色：大模型、代码、两样都有、没有这一环。旋钮「看谁的一轮」在 GEAK v4.3.0 和 3-11 的团队之间
 * 换，上色和下面的计数跟着换。选中一个环节，下面并排写 GEAK 怎么做（引 v4.3.0 源码的行号和原文，链接到 GitHub）、
 * 你的团队怎么做。数据在 geak.ts 的 ANATOMY，引的行和 Notebook 的 hello_gpu.geak 是同一行（单测核对）。
 * 键盘：环节是一组单选，← → ↑ ↓ 换、Home / End 跳到两头（同 Knob 的分段）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import { stageById } from '@course/outline.ts'
import { ANATOMY, DOER_NAMES, GEAK_REF, citeLabel, doerCounts, geakUrl, type Doer, type Side } from '../geak.ts'

const uid = useId()
const titleId = `${uid}-title`
const detailId = `${uid}-detail`

/** 3-11 的编号由大纲生成（04 第 1 节）。 */
const TEAM_CODE = stageById('trial-multi-agent').code

const side = ref<Side>('geak')
const SIDE_OPTIONS = [
  { value: 'geak', label: `GEAK ${GEAK_REF}` },
  { value: 'team', label: `你的团队（${TEAM_CODE}）` },
]
const LEGEND: readonly Doer[] = ['agent', 'code', 'both', 'none']

const at = ref(0)
const step = computed(() => ANATOMY[at.value])
/** 11 个环节，各带上当前这一方由谁来做（上色和标签用）。 */
const steps = computed(() => ANATOMY.map((s) => ({ ...s, by: side.value === 'geak' ? s.geakBy : s.teamBy })))

const countText = computed(() => {
  const c = doerCounts(side.value)
  const parts = [`大模型 ${c.agent} 处`, `代码 ${c.code} 处`]
  if (c.both) parts.push(`两样都有 ${c.both} 处`)
  if (c.none) parts.push(`没有这一环 ${c.none} 处`)
  return `${side.value === 'geak' ? 'GEAK 的' : '你的团队的'} ${ANATOMY.length} 个环节：${parts.join('，')}。`
})

const readout = computed(() => {
  const g = doerCounts('geak')
  const t = doerCounts('team')
  return side.value === 'geak'
    ? `大模型做的 ${g.agent} 处：定方向、改、量、合、写记忆、最后验收，每一处都是一段带工具的 Claude Code 会话。代码定的 ${g.code} 处：派活、算不算数、换不换、停不停、认卡，写在 kernel_lane.js 里。量也是 Agent 量的，所以重测和最后的验收各派一个没参与优化的 Agent。`
    : `你的团队只让大模型定方向、写源码、写教训和黑板（${t.agent} 处，加上记忆的一半）；量和判都是 Python：一个进程里配对测，用不着另派一个 Agent 去重测。合并、认卡这两环没有。`
})

/** 环节的按钮：换值时把焦点跟过去（WAI-ARIA 的 radiogroup，同 Knob 的分段）。 */
const stepEls = ref<(HTMLButtonElement | null)[]>([])

function select(index: number, focus = false) {
  at.value = index
  if (focus) stepEls.value[index]?.focus()
}

function onKey(event: KeyboardEvent) {
  if (event.altKey || event.ctrlKey || event.metaKey) return
  const total = ANATOMY.length
  const next = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? (at.value + 1) % total
    : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? (at.value - 1 + total) % total
      : event.key === 'Home' ? 0
        : event.key === 'End' ? total - 1
          : null
  if (next === null) return
  event.preventDefault()
  select(next, true)
}
</script>

<template>
  <section class="ra" :aria-labelledby="titleId">
    <header class="ra__head">
      <span class="ra__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ra__title">一轮里谁做什么</strong>
      <span class="ra__tag">v4.3.0 源码</span>
    </header>
    <p class="ra__rules">
      kernel_workflow 的一轮拆成 {{ ANATOMY.length }} 个环节，同 Notebook 的 <code translate="no">geak.anatomy()</code>。选一个环节，看 GEAK 怎么做、写在源码的哪一行；旋钮换成你的团队，看同样的环节在 {{ TEAM_CODE }} 里归谁。
    </p>

    <div class="ra__controls">
      <Knob label="看谁的一轮" :options="SIDE_OPTIONS" v-model="side" />
    </div>

    <ul class="ra__legend" aria-label="颜色">
      <li v-for="d in LEGEND" :key="d" :class="`is-${d}`">{{ DOER_NAMES[d] }}</li>
    </ul>

    <ol class="ra__steps" role="radiogroup" :aria-label="`kernel_workflow 的一轮：${ANATOMY.length} 个环节`" @keydown="onKey">
      <li v-for="(s, i) in steps" :key="s.name">
        <button
          :ref="(el) => (stepEls[i] = el as HTMLButtonElement | null)"
          type="button"
          role="radio"
          class="ra__step"
          :class="[`is-${s.by}`, { 'is-on': i === at }]"
          :aria-checked="i === at"
          :aria-controls="detailId"
          :tabindex="i === at ? 0 : -1"
          @click="select(i)"
        >
          <span class="ra__no">{{ i + 1 }}</span>
          <span class="ra__name">{{ s.name }}</span>
          <span class="ra__by">{{ DOER_NAMES[s.by] }}</span>
        </button>
      </li>
    </ol>

    <p class="ra__count" aria-live="polite">{{ countText }}</p>

    <div :id="detailId" class="ra__detail" aria-live="polite">
      <p class="ra__headline">{{ at + 1 }}. {{ step.name }}</p>
      <div class="ra__cols">
        <div class="ra__col" :class="{ 'is-on': side === 'geak' }">
          <p class="ra__col-head">GEAK {{ GEAK_REF }} · <span class="ra__who" :class="`is-${step.geakBy}`">{{ step.geakWho }}</span></p>
          <p class="ra__text">{{ step.geak }}</p>
          <ul class="ra__cites" aria-label="源码出处">
            <li v-for="c in step.where" :key="`${c.file}:${c.line}`">
              <a :href="geakUrl(c.file, c.line)" target="_blank" rel="noopener" translate="no">{{ citeLabel(c) }}</a>
              <code translate="no">{{ c.quote }}</code>
            </li>
          </ul>
        </div>
        <div class="ra__col" :class="{ 'is-on': side === 'team' }">
          <p class="ra__col-head">你的团队（{{ TEAM_CODE }}） · <span class="ra__who" :class="`is-${step.teamBy}`">{{ step.teamWho }}</span></p>
          <p class="ra__text">{{ step.team }}</p>
        </div>
      </div>
    </div>

    <p class="ra__readout">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10、3-11 的几个场景。大模型用紫、代码用天蓝（同 3-11 的四个角色），两样都有是两色的边。 */
.ra {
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

.ra__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ra__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ra__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ra__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ra__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.ra__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.ra__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  margin: 0;
  padding: 0;
  list-style: none;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.ra__legend li {
  display: flex;
  align-items: center;
  gap: 6px;
}

.ra__legend li::before {
  content: '';
  width: 12px;
  height: 12px;
  border-radius: 3px;
  border: 2px solid var(--ra-color);
  background: var(--ra-fill, transparent);
}

.is-agent {
  --ra-color: var(--hg-violet);
  --ra-fill: var(--hg-violet);
}

.is-code {
  --ra-color: var(--hg-sky-ink);
  --ra-fill: var(--hg-sky-ink);
}

.is-both {
  --ra-color: var(--hg-violet);
  --ra-fill: var(--hg-sky-ink);
}

.is-none {
  --ra-color: var(--hg-idle);
}

.ra__steps {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ra__step {
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: baseline;
  gap: 0 8px;
  width: 100%;
  height: 100%;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 4px solid var(--ra-color);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
}

.ra__step.is-none {
  border-left-style: dashed;
  color: var(--hg-ink-2);
}

.ra__step.is-on {
  border-color: var(--hg-accent-ink);
  border-left-color: var(--ra-color);
  background: var(--hg-accent-soft);
  box-shadow: 0 0 0 1px var(--hg-accent-ink);
}

.ra__step:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ra__no {
  grid-row: span 2;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.ra__name {
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.ra__by {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ra__count {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.ra__detail {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ra__headline {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.ra__cols {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

.ra__col {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
}

.ra__col.is-on {
  border-color: var(--hg-accent-ink);
}

.ra__col-head {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ra__who {
  padding-left: 6px;
  border-left: 3px solid var(--ra-color);
  color: var(--hg-ink);
  font-weight: 600;
}

.ra__text {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.ra__cites {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
  font-size: 13px;
}

.ra__cites li {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
}

.ra__cites a {
  font-family: var(--hg-font-mono);
}

.ra__cites code {
  font-size: 12.5px;
  overflow-wrap: anywhere;
}

.ra__readout {
  margin: 0;
  font-size: 15px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

@media (max-width: 640px) {
  .ra {
    padding: 16px;
  }

  .ra__steps {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .ra__cols {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>

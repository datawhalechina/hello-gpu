<script setup lang="ts">
/**
 * 3-11 探索二「一段对话，还是几个角色」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第二段的 team.context()。
 *
 * 同样这几个候选，团队每次请求大模型带了多少字，交给 2-13 的单 Agent 时又带多少字。数在 samples.json：这一关的参考运行
 * （RX 9070 XT 上回放 bias_gelu 团队）里编排器真拼出的请求，测量是真卡上的数，角色的回复照录；scripts/course/multi-agent-samples.py 数的。
 * 一次请求一行，按「固定的说明、源码、测量和观察、计划和记忆、JSON 格式」分段上色；旋钮「突出哪一样」把别的段调暗；
 * 点一行（按钮）在下面列出这次请求每一段多少字。两条路线各放一份，显示哪一份由 <html data-hg-route> 上的 CSS 决定。
 */
import { computed, reactive, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import { stageById } from '@course/outline.ts'
import RouteSwitch from '../../../forge/agent-tools/scenes/RouteSwitch.vue'
import {
  CONTEXT, PART_KINDS, ROLE_NAMES, charsText, contextStats, kindChars,
  type ContextPart, type PartKind, type TraceRoute,
} from '../team.ts'

const uid = useId()
const titleId = `${uid}-title`
const LOOP = stageById('forge-reliable-loop')
const ROUTES: readonly TraceRoute[] = ['hip', 'triton']
const ROUTE_NAMES: Record<TraceRoute, string> = { hip: 'HIP', triton: 'Triton' }

const focus = ref<PartKind | 'all'>('all')
const FOCUS_OPTIONS = [
  { value: 'all', label: '全部' },
  ...PART_KINDS.filter((k) => k.kind !== 'other').map((k) => ({ value: k.kind, label: k.label })),
]
const KIND_LABEL = Object.fromEntries(PART_KINDS.map((k) => [k.kind, k.label])) as Record<PartKind, string>

interface Row {
  id: string
  group: 'team' | 'solo'
  label: string
  chars: number
  parts: ContextPart[]
}

/** 每条路线的行：团队的请求按先后，单 Agent 的请求按对话里有几个候选。 */
const rowsOf = (route: TraceRoute): Row[] => {
  const run = CONTEXT[route]
  return [
    ...run.team.map((r, i) => ({
      id: `team-${i}`, group: 'team' as const, chars: r.chars, parts: r.parts,
      label: `第 ${r.round} 轮 · ${r.key ? `工程师 · ${r.key}` : ROLE_NAMES[r.role]}`,
    })),
    ...run.solo.map((r, i) => ({
      id: `solo-${i}`, group: 'solo' as const, chars: r.chars, parts: r.parts,
      label: `第 ${i + 1} 次请求 · 带着 ${r.candidates} 个候选`,
    })),
  ]
}
const ROWS = Object.fromEntries(ROUTES.map((route) => [route, rowsOf(route)])) as Record<TraceRoute, Row[]>
const SCALE = Object.fromEntries(ROUTES.map((route) => [route, Math.max(...ROWS[route].map((r) => r.chars))])) as Record<TraceRoute, number>

/** 每条路线选中的那一行：默认是单 Agent 最后一次请求（最长的）。 */
const picked = reactive<Record<TraceRoute, string>>(
  Object.fromEntries(ROUTES.map((route) => [route, `solo-${CONTEXT[route].solo.length - 1}`])) as Record<TraceRoute, string>,
)

const width = (route: TraceRoute, chars: number) => `${(chars / SCALE[route]) * 100}%`
const shown = (row: Row) => (focus.value === 'all' ? row.chars : kindChars(row.parts, focus.value))

/** 选中那一行按种类分组：每一种加起来多少字，里面有哪几段。 */
function detailOf(route: TraceRoute) {
  const row = ROWS[route].find((r) => r.id === picked[route]) ?? ROWS[route][0]
  return {
    row,
    groups: PART_KINDS.map((k) => ({
      kind: k.kind, label: k.label, chars: kindChars(row.parts, k.kind),
      parts: row.parts.filter((p) => p.kind === k.kind),
    })).filter((g) => g.chars > 0),
  }
}

/** 下面那句：按旋钮突出的那一样，说团队和单 Agent 差在哪儿。 */
function readoutOf(route: TraceRoute): string {
  const run = CONTEXT[route]
  const s = contextStats(run)
  const n = s.candidates
  const last = run.solo[run.solo.length - 1]
  const lastPlan = [...run.team].reverse().find((r) => r.role === 'plan')
  const range = (a: number, b: number) => (a === b ? charsText(a) : `${a.toLocaleString('en-US')}–${charsText(b)}`)
  const teamKind = (kind: PartKind) => run.team.map((r) => kindChars(r.parts, kind))
  switch (focus.value) {
    case 'source': {
      const t = teamKind('source').filter((x) => x > 0)
      return `源码：团队每次最多带当前版本这一份（${range(Math.min(...t), Math.max(...t))}），写记忆时一份也不带；单 Agent 第 ${n + 1} 次请求带着起点和前 ${n} 个候选的源码，一共 ${charsText(kindChars(last.parts, 'source'))}。`
    }
    case 'measure': {
      const t = teamKind('measure').filter((x) => x > 0)
      return `测量：技术负责人定方向时拿到编排器量好的几个数，写记忆时拿到这一轮的结果（每次 ${range(Math.min(...t), Math.max(...t))}）；单 Agent 每个候选都留着一整份观察的 JSON，第 ${n + 1} 次请求一共 ${charsText(kindChars(last.parts, 'measure'))}。`
    }
    case 'memory':
      return `记忆：团队的记忆是台账和黑板，每个验证过的方向一行：技术负责人第 ${lastPlan?.round ?? 1} 轮带着它们一共 ${charsText(lastPlan ? kindChars(lastPlan.parts, 'memory') : 0)}。单 Agent 没有台账，靠对话里前几个候选的思路记得试过什么。`
    case 'fixed':
      return `固定的说明：单 Agent 每次都带着 ${LOOP.code} 闭环的四个工具说明（${charsText(last.parts.find((p) => p.label === '工具说明')?.chars ?? 0)}）；团队的角色没有工具，技术负责人的系统提示和任务说明每次 ${charsText(Math.max(...teamKind('fixed')))} 以内。`
    default:
      return `团队请求了 ${run.team.length} 次，每次是一段新对话：${(['plan', 'implement', 'remember'] as const).map((role) => `${ROLE_NAMES[role]} ${range(s.roles[role].min, s.roles[role].max)}`).join('，')}。单 Agent 是同一段对话：第 1 次 ${charsText(s.soloFirst)}，第 ${n + 1} 次 ${charsText(s.soloLast)}，每多一个候选多约 ${charsText(Math.round(s.soloStep))}。`
  }
}

const readouts = computed(() => Object.fromEntries(ROUTES.map((route) => [route, readoutOf(route)])) as Record<TraceRoute, string>)
const details = computed(() => Object.fromEntries(ROUTES.map((route) => [route, detailOf(route)])) as Record<TraceRoute, ReturnType<typeof detailOf>>)
</script>

<template>
  <section class="cs" :aria-labelledby="titleId">
    <header class="cs__head">
      <span class="cs__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="cs__title">每次请求带了多少字</strong>
      <span class="cs__tag">参考记录 · 编排器拼出的请求</span>
    </header>
    <p class="cs__rules">
      同样这 4 个候选：上面一组是团队的每一次请求，下面一组是交给 {{ LOOP.code }} 关的单 Agent 时它的每一次请求。字数按请求正文里 messages（单 Agent 还有工具说明）的 JSON 字符数算，同 Notebook 的 <code translate="no">team.context()</code>。点一行，看这次请求每一段多少字。
    </p>

    <RouteSwitch />
    <div class="cs__controls">
      <Knob label="突出哪一样" :options="FOCUS_OPTIONS" v-model="focus" />
    </div>
    <ul class="cs__legend" aria-label="颜色">
      <li v-for="k in PART_KINDS" :key="k.kind" :class="`is-${k.kind}`"><span class="cs__swatch" aria-hidden="true" />{{ k.label }}</li>
    </ul>

    <div v-for="route in ROUTES" :key="route" class="cs__route" :data-route="route">
      <template v-for="group in (['team', 'solo'] as const)" :key="group">
        <p class="cs__group">
          <template v-if="group === 'team'">团队（{{ ROUTE_NAMES[route] }} 路线）：每次请求是一段新对话</template>
          <template v-else>{{ LOOP.code }} 关的单 Agent：同一段对话，候选一个个接在后面</template>
        </p>
        <ul class="cs__rows">
          <li v-for="row in ROWS[route].filter((r) => r.group === group)" :key="row.id">
            <button
              type="button"
              class="cs__row"
              :class="{ 'is-picked': picked[route] === row.id }"
              :aria-pressed="picked[route] === row.id"
              @click="picked[route] = row.id"
            >
              <span class="cs__label">{{ row.label }}</span>
              <span class="cs__bar" aria-hidden="true">
                <span
                  v-for="(part, i) in row.parts"
                  :key="i"
                  class="cs__seg"
                  :class="[`is-${part.kind}`, { 'is-dim': focus !== 'all' && focus !== part.kind }]"
                  :style="{ width: width(route, part.chars) }"
                />
              </span>
              <span class="cs__num">{{ shown(row).toLocaleString('en-US') }}<template v-if="focus !== 'all'"> / {{ row.chars.toLocaleString('en-US') }}</template> 字</span>
            </button>
          </li>
        </ul>
      </template>

      <div class="cs__detail" aria-live="polite">
        <p class="cs__detail-head">{{ details[route].row.group === 'team' ? '团队' : '单 Agent' }} · {{ details[route].row.label }}：一共 {{ charsText(details[route].row.chars) }}</p>
        <ul class="cs__parts">
          <li v-for="g in details[route].groups" :key="g.kind" :class="`is-${g.kind}`">
            <span class="cs__swatch" aria-hidden="true" /><strong>{{ g.label }} {{ charsText(g.chars) }}</strong>：{{ g.parts.map((p) => `${p.label} ${p.chars.toLocaleString('en-US')}`).join('，') }}
          </li>
        </ul>
      </div>

      <p class="cs__readout">{{ readouts[route] }}</p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10 的几个场景。 */
.cs {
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
  --cs-fixed: var(--hg-idle);
  --cs-source: var(--hg-sky-ink);
  --cs-measure: var(--hg-amber);
  --cs-memory: var(--hg-violet);
  --cs-other: var(--hg-border-strong);
}

.cs__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.cs__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.cs__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.cs__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.cs__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.cs__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.cs__legend,
.cs__parts {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin: 0;
  padding: 0;
  list-style: none;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.cs__swatch {
  display: inline-block;
  width: 10px;
  height: 10px;
  margin-right: 5px;
  border-radius: 2px;
  vertical-align: baseline;
}

.is-fixed > .cs__swatch,
.cs__seg.is-fixed {
  background: var(--cs-fixed);
}

.is-source > .cs__swatch,
.cs__seg.is-source {
  background: var(--cs-source);
}

.is-measure > .cs__swatch,
.cs__seg.is-measure {
  background: var(--cs-measure);
}

.is-memory > .cs__swatch,
.cs__seg.is-memory {
  background: var(--cs-memory);
}

.is-other > .cs__swatch,
.cs__seg.is-other {
  background: var(--cs-other);
}

/* 默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 那一份；属性是 triton 时反过来（同 RouteBlock）。 */
.cs__route {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cs__route[data-route='triton'],
html[data-hg-route='triton'] .cs__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .cs__route[data-route='triton'] {
  display: flex;
}

.cs__group {
  margin: 6px 0 0;
  font-size: 14px;
  font-weight: 600;
}

.cs__rows {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.cs__row {
  display: grid;
  grid-template-columns: minmax(0, 15em) minmax(0, 1fr) auto;
  align-items: center;
  gap: 4px 10px;
  width: 100%;
  min-height: 32px;
  padding: 4px 8px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-control);
  background: none;
  color: var(--hg-ink);
  font: inherit;
  font-size: 13px;
  text-align: left;
  cursor: pointer;
}

.cs__row:hover {
  background: var(--hg-surface-2);
}

.cs__row.is-picked {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

.cs__row:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.cs__label {
  overflow-wrap: anywhere;
}

.cs__bar {
  display: flex;
  height: 12px;
  overflow: hidden;
  border-radius: 3px;
  background: var(--hg-surface-2);
}

.cs__seg {
  flex: none;
  height: 100%;
}

.cs__seg.is-dim {
  opacity: 0.18;
}

.cs__num {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.cs__detail {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.cs__detail-head {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
}

.cs__parts {
  flex-direction: column;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.cs__parts strong {
  color: var(--hg-ink);
}

.cs__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

@media (max-width: 640px) {
  .cs {
    padding: 16px;
  }

  .cs__row {
    grid-template-columns: minmax(0, 1fr) auto;
  }

  .cs__bar {
    grid-column: 1 / -1;
    grid-row: 2;
  }
}
</style>

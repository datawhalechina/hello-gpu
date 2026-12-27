<script setup lang="ts">
/**
 * 3-11 探索一「一轮里谁定、谁写、谁裁」（关卡自己的 scenes，不用登记组件）：核心交互里的分工和编排，对应 Notebook
 * 动手第一段的 team.round(script)、team.run(script)。
 *
 * 一步一步回放 bias_gelu 团队的示意轨迹（team.ts 的 replay，同 multiagent.Team.run 加参考答案 one_round）：上面四个角色，
 * 正在做事的那个亮起来；中间是这一步拿到什么、交回什么；下面是编排器记着的状态。验证那几步另写这一关参考记录里那一步验证
 * 量出来的数（reference.data.ts：RX 9070 XT 上回放同一份轨迹）。
 * 旋钮「换不换当前版本由谁定」：默认是编排器按验证的配对改进（Notebook 的做法）；换成「技术负责人按它写的预期」是一个假设，
 * 看第 2 轮换上的是什么。两条路线各放一份，显示哪一份由 <html data-hg-route> 上的 CSS 决定（同 2-12 的 AgentReplay），
 * 首屏不跳；两份各记各的走到第几步。
 */
import { computed, reactive, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { stageById } from '@course/outline.ts'
import RouteSwitch from '../../../forge/agent-tools/scenes/RouteSwitch.vue'
import { data } from '../reference.data.ts'
import {
  ACTORS, BUDGET, PATIENCE, TEAMS, VERDICTS, expectedText, referenceNote, replay, stepTitle, summaryText,
  type CommitRule, type Outcome, type Replay, type Step, type TraceRoute,
} from '../team.ts'

const uid = useId()
const titleId = `${uid}-title`
const LOOP = stageById('forge-reliable-loop')
const ROUTES: readonly TraceRoute[] = ['hip', 'triton']
const ROUTE_NAMES: Record<TraceRoute, string> = { hip: 'HIP', triton: 'Triton' }

const rule = ref<CommitRule>('gain')
const RULE_OPTIONS = [
  { value: 'gain', label: '编排器：按验证的配对改进' },
  { value: 'expected', label: '假如交给技术负责人：按它写的预期' },
]

const runs = computed(() => Object.fromEntries(ROUTES.map((route) => [
  route, replay(TEAMS.bias_gelu[route], { commit: rule.value, check: rule.value === 'gain' }),
])) as Record<TraceRoute, Replay>)

/** 两条路线各走到第几步（换旋钮时不回到开头：两种做法的步数一样）。 */
const at = reactive<Record<TraceRoute, number>>({ hip: 0, triton: 0 })
const countOf = (route: TraceRoute) => runs.value[route].steps.length

function go(route: TraceRoute, delta: number) {
  at[route] = Math.max(0, Math.min(countOf(route) - 1, at[route] + delta))
}

/** 改动的一行：去掉行首缩进，行尾注释前的对齐空格收成两个（同 2-13 的推进器），手机上不折出一大段空白。 */
const shown = (text: string) => text.trim().replace(/ {2,}(?=\/\/|#)/, '  ')

/** 一个方向在换不换这一步的样子：收下、没收下、算错了；假设模式下另写预期。 */
function triedText(o: Outcome): string {
  const judged = !o.ok ? `算错了（${o.shape ?? '校验没过'}）` : o.accepted ? '验证收下' : '验证没收下'
  return rule.value === 'expected' ? `${judged} · ${expectedText(o.expected)}` : judged
}

/** 下面那句：编排器的做法是什么；假设模式下换上了验证没收下的版本，写出后果。 */
function consequence(run: Replay): string {
  if (rule.value === 'gain') {
    return `换不换只看验证：收下的里面挑配对改进最大的，一个都没收下就不换；技术负责人写的预期只进台账，和实测对照。这一份轨迹${summaryText(run)}。`
  }
  const fake = run.steps.find((s): s is Extract<Step, { kind: 'commit' }> => s.kind === 'commit' && s.winner !== null && !s.winner.accepted)
  if (!fake?.winner) return '按预期挑，这一份轨迹换上的碰巧都是验证收下的。'
  const w = fake.winner
  return `假设换不换交给技术负责人：第 ${fake.round} 轮它按预期挑了 ${w.key}（${expectedText(w.expected)}），验证量出来的结果落在噪声带里，没收下。当前版本照样换成了它：一份和上一版分不出快慢的源码。台账里多了一行「换上了」，「连续没换上」也清零了。Notebook 里的 team.commit 不收没过验证的版本，防的就是这一步。`
}

/** 每条路线这一步要显示的东西：按步骤的种类分开，模板里不用做类型判断。 */
const views = computed(() => Object.fromEntries(ROUTES.map((route) => {
  const run = runs.value[route]
  const step = run.steps[Math.min(at[route], run.steps.length - 1)]
  return [route, {
    step,
    count: run.steps.length,
    where: step.round === 0 ? '开始之前' : `第 ${step.round} 轮`,
    title: stepTitle(step),
    plan: step.kind === 'plan' ? step : null,
    implement: step.kind === 'implement' ? step : null,
    verify: step.kind === 'verify' ? referenceNote(step.outcome.key, data.routes[route]) : null,
    commit: step.kind === 'commit' ? step : null,
    remember: step.kind === 'remember' ? step : null,
    summary: step.kind === 'stop' ? summaryText(run) : '',
    readout: consequence(run),
  }]
})) as Record<TraceRoute, {
  step: Step
  count: number
  where: string
  title: string
  plan: Extract<Step, { kind: 'plan' }> | null
  implement: Extract<Step, { kind: 'implement' }> | null
  verify: ReturnType<typeof referenceNote>
  commit: Extract<Step, { kind: 'commit' }> | null
  remember: Extract<Step, { kind: 'remember' }> | null
  summary: string
  readout: string
}>)
</script>

<template>
  <section class="tr" :aria-labelledby="titleId">
    <header class="tr__head">
      <span class="tr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tr__title">一轮里谁定、谁写、谁裁</strong>
      <span class="tr__tag">示意轨迹 · 回放</span>
    </header>
    <p class="tr__rules">
      照录好的角色输出把 bias_gelu 的团队走一遍（同 Notebook 的 <code translate="no">team.run(script)</code>）：计划、源码、教训和黑板是录好的，验证收没收下照录制时的结论。四个角色里，正在做事的那个亮起来。
    </p>

    <RouteSwitch />
    <div class="tr__controls">
      <Knob label="换不换当前版本由谁定" :options="RULE_OPTIONS" v-model="rule" />
    </div>

    <div v-for="route in ROUTES" :key="route" class="tr__route" :data-route="route">
      <ol class="tr__lanes" :aria-label="`四个角色（${ROUTE_NAMES[route]} 路线）`">
        <li
          v-for="a in ACTORS"
          :key="a.id"
          class="tr__lane"
          :class="{ 'is-on': views[route].step.actor === a.id, 'is-llm': a.who === '大模型' }"
          :aria-current="views[route].step.actor === a.id ? 'step' : undefined"
        >
          <span class="tr__lane-name"><strong>{{ a.name }}</strong><span class="tr__who">{{ a.who }}</span></span>
          <span class="tr__does">{{ a.does }}</span>
        </li>
      </ol>

      <div class="tr__step">
        <p class="tr__where">{{ views[route].where }} · 第 {{ at[route] + 1 }} / {{ views[route].count }} 步</p>
        <p class="tr__headline" aria-live="polite"><RichText :text="views[route].title" /></p>

        <p v-if="views[route].step.kind === 'baseline'" class="tr__detail">
          起点同 {{ LOOP.code }} 关：七种形状都对，GELU 那一行却按 double 算。量起点不花预算；量出的当前版本耗时、<RichText text="$\text{拷贝} / \text{当前版本}$、" />噪声带，交给技术负责人。
        </p>

        <template v-if="views[route].plan">
          <blockquote class="tr__quote">思路：{{ views[route].plan!.plan.reasoning }}</blockquote>
          <ul v-if="views[route].plan!.sent.length" class="tr__list">
            <li v-for="d in views[route].plan!.sent" :key="d.key">
              <code translate="no">{{ d.key }}</code>「{{ d.title }}」：{{ expectedText(d.expected) }}
            </li>
          </ul>
          <p class="tr__detail">技术负责人只拿到测量、预算、洞察黑板和假设台账，不写源码。它交回的 JSON，编排器只读 stop、reasoning 和每个方向的 key、title、expected、prompt。</p>
        </template>

        <template v-if="views[route].implement">
          <p class="tr__detail">说明：{{ views[route].implement!.note }}。工程师只拿到这个方向、源码的约定和当前版本的源码，没有工具；它说快了也不算数。</p>
          <div class="tr__diff" role="group" aria-label="源码相对当前版本改了这几行">
            <code
              v-for="(line, i) in views[route].implement!.diff"
              :key="i"
              class="tr__line"
              :class="line.sign === '+' ? 'is-add' : 'is-del'"
              translate="no"
            >{{ line.sign }} {{ shown(line.text) }}</code>
          </div>
        </template>

        <template v-if="views[route].step.kind === 'verify'">
          <p v-if="views[route].verify" class="tr__ref"><RichText :text="views[route].verify!.text" /></p>
          <p class="tr__detail">收没收下照录制时的结论；Notebook 里这一步在你的卡上重新校验、重新配对测。</p>
        </template>

        <ul v-if="views[route].commit" class="tr__list">
          <li
            v-for="o in views[route].commit!.tried"
            :key="o.key"
            :class="{ 'is-win': o === views[route].commit!.winner, 'is-fake': o === views[route].commit!.winner && !o.accepted }"
          >
            <code translate="no">{{ o.key }}</code>：{{ triedText(o) }}<template v-if="o === views[route].commit!.winner">（换上）</template>
          </li>
        </ul>

        <template v-if="views[route].remember">
          <p class="tr__sub">台账：这一轮的 {{ views[route].remember!.rows.length }} 行</p>
          <ul class="tr__list">
            <li v-for="r in views[route].remember!.rows" :key="r.key" :class="{ 'is-fake': r.fake }">
              <code translate="no">{{ r.key }}</code>：{{ VERDICTS[r.verdict] }}<template v-if="r.fake">（验证没收下）</template>。教训：{{ r.lesson || '—' }}
            </li>
          </ul>
          <p class="tr__sub">洞察黑板：{{ views[route].remember!.board.length }} 条</p>
          <ul class="tr__list">
            <li v-for="item in views[route].remember!.board" :key="item.text">
              {{ item.text }}<span class="tr__keys">证据：{{ item.keys.join('、') }}</span>
            </li>
          </ul>
        </template>

        <p v-if="views[route].summary" class="tr__detail">
          {{ views[route].summary }}。停不停分两层：预算用完、连续 {{ PATIENCE }} 轮没换上，是编排器的硬规则；还在预算里时值不值得再试，由技术负责人判断。
        </p>
      </div>

      <dl class="tr__state" :aria-label="`编排器记着的状态（${ROUTE_NAMES[route]} 路线）`">
        <div><dt>当前版本</dt><dd>{{ views[route].step.state.incumbentTitle }}</dd></div>
        <div><dt>预算还剩</dt><dd>{{ views[route].step.state.budgetLeft }} / {{ BUDGET }} 个方向</dd></div>
        <div><dt>台账</dt><dd>{{ views[route].step.state.ledger }} 行</dd></div>
        <div><dt>黑板</dt><dd>{{ views[route].step.state.board }} 条</dd></div>
        <div><dt>连续没换上</dt><dd>{{ views[route].step.state.misses }} / {{ PATIENCE }} 轮</dd></div>
      </dl>

      <div class="tr__nav">
        <button type="button" class="tr__btn" :disabled="at[route] === 0" @click="go(route, -1)">上一步</button>
        <button type="button" class="tr__btn is-main" :disabled="at[route] >= countOf(route) - 1" @click="go(route, 1)">下一步</button>
        <button type="button" class="tr__btn" :disabled="at[route] === 0" @click="at[route] = 0">从头再来</button>
      </div>

      <p class="tr__readout" :class="{ 'is-warn': rule === 'expected' }"><RichText :text="views[route].readout" /></p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10 的几个场景。 */
.tr {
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

.tr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tr__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

/* 默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 那一份；属性是 triton 时反过来（同 RouteBlock）。 */
.tr__route {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.tr__route[data-route='triton'],
html[data-hg-route='triton'] .tr__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .tr__route[data-route='triton'] {
  display: flex;
}

.tr__lanes {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tr__lane {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin: 0;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-top: 3px solid var(--hg-sky-ink);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-size: 13px;
  line-height: 1.4;
}

.tr__lane.is-llm {
  border-top-color: var(--hg-violet);
}

.tr__lane.is-on {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-soft);
  color: var(--hg-ink);
  box-shadow: 0 0 0 1px var(--hg-accent-ink);
}

.tr__lane-name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 6px;
  color: var(--hg-ink);
}

.tr__who {
  color: var(--hg-sky-ink);
  font-size: 12px;
}

.tr__lane.is-llm .tr__who {
  color: var(--hg-violet-ink);
}

.tr__step {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tr__where {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tr__headline {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__detail,
.tr__sub {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__sub {
  color: var(--hg-ink);
  font-weight: 600;
}

.tr__quote {
  margin: 0;
  padding: 6px 12px;
  border-left: 3px solid var(--hg-violet);
  color: var(--hg-ink);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding-left: 18px;
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__list li.is-win {
  font-weight: 600;
}

.tr__list li.is-fake {
  color: var(--hg-error-ink);
}

.tr__keys {
  margin-left: 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tr__diff {
  display: flex;
  flex-direction: column;
  padding: 8px 10px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
}

.tr__line {
  padding: 0;
  background: none;
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12.5px;
  line-height: 1.55;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.tr__line.is-del {
  opacity: 0.7;
}

.tr__line.is-add {
  color: var(--hg-code-safe);
}

.tr__ref {
  margin: 0;
  padding: 8px 12px;
  border-left: 3px solid var(--hg-sky-ink);
  background: var(--hg-surface);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__state {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  margin: 0;
  font-size: 13px;
}

.tr__state div {
  display: flex;
  gap: 6px;
}

.tr__state dt {
  color: var(--hg-ink-2);
}

.tr__state dd {
  margin: 0;
  font-weight: 600;
}

.tr__nav {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.tr__btn {
  min-height: 36px;
  padding: 0 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}

.tr__btn.is-main {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

.tr__btn:disabled {
  opacity: 0.5;
  cursor: default;
}

.tr__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.tr__readout {
  margin: 0;
  font-size: 15px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tr__readout.is-warn {
  padding: 8px 12px;
  border-left: 3px solid var(--hg-error);
  background: var(--hg-error-soft);
}

@media (max-width: 640px) {
  .tr {
    padding: 16px;
  }

  .tr__lanes {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>

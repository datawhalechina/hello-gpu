<script setup lang="ts">
/**
 * 2-13 探索三「逐步执行候选闭环」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第三段的 loop.step(plan)、
 * loop.run(plan)、loop.table()。
 *
 * 两个旋钮：裁决（工具箱自带的「超出噪声带才收」，或者练习 3 的「中位数大于 0 就收」）、耐心（连续几个没收下就停，练习 2）。
 * 「交下一个候选」一次交一个，「一直交到停」交到闭环说停，「从头再来」回到空台账，「换一组随机数」换配对计时的随机数。
 * 换旋钮、换随机数时闭环从头重算，交到第几个不变（超出新的步数就停在最后一步），前后比的是同一串候选。
 * 最新一个候选列出四步：校验、配对计时、裁决、停不停；配对的 30 对画在「改进」的横轴上，浅底是 ± 噪声带。下面是台账。
 * 候选、思考、校验结果来自示意轨迹，按读者的路线显示（两条路线各渲染一份，<html data-hg-route> 上的 CSS 决定显示哪个，
 * 同 2-12 的 AgentReplay；路线开关用 2-12 的 RouteSwitch）。配对的耗时是模拟的（loop.ts 的 runLoop），两条路线一样。
 * 旋钮不存草稿，刷新回到默认（同前几关只有旋钮的探索）。
 */
import { computed, nextTick, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { observationText, type TraceRoute } from '@course/agent/trajectory.ts'
import RouteSwitch from '../../agent-tools/scenes/RouteSwitch.vue'
import {
  BUDGET, CHECK_SHAPES, PAIRS, PATIENCE, ROOF, VERSION_MS, msText, pct, runLoop, shownLine, stopText, summaryText, versionName,
  type LoopRun, type LoopStep, type PairStats, type Rule,
} from '../loop.ts'

const titleId = `${useId()}-title`
const ROUTES: readonly TraceRoute[] = ['hip', 'triton']

const RULE_OPTIONS = [
  { value: 'band', label: '超出噪声带才收' },
  { value: 'positive', label: '中位数大于 0 就收' },
]
/** 默认同 agentlab.Loop：工具箱自带的裁决、耐心 3。默认的种子挑了一组换成「中位数大于 0 就收」时会收下候选 2 的随机数。 */
const DEFAULT = { rule: 'band' as Rule, patience: PATIENCE, seed: 4 }
const rule = ref<Rule>(DEFAULT.rule)
const patience = ref(DEFAULT.patience)
const seed = ref(DEFAULT.seed)
/** 交到第几个了：0 是台账还空着。 */
const position = ref(0)

const runs = computed(() => Object.fromEntries(ROUTES.map((route) => [
  route,
  runLoop({ route, rule: rule.value, patience: patience.value, seed: seed.value }),
])) as Record<TraceRoute, LoopRun>)
/** 两条路线收不收、停不停都一样（校验的结果、模拟的耗时一样），步数按 HIP 那一份算。 */
const total = computed(() => runs.value.hip.steps.length)
const shown = computed(() => Math.min(position.value, total.value))
const finished = computed(() => shown.value === total.value)

const nextButton = ref<HTMLButtonElement | null>(null)
const restartButton = ref<HTMLButtonElement | null>(null)

/** 交完了，「交下一个候选」会变灰、丢掉焦点：焦点挪到「从头再来」上，键盘读者不丢位置。 */
function moved() {
  if (finished.value) nextTick(() => restartButton.value?.focus())
}

function step() {
  position.value = shown.value + 1
  moved()
}

function runAll() {
  position.value = total.value
  moved()
}

function restart() {
  position.value = 0
  nextTick(() => nextButton.value?.focus())
}

function reroll() {
  seed.value += 1
}

// ── 一步的四个阶段 ─────────────────────────────────────────────────────────

type PhaseStatus = 'pass' | 'fail' | 'skip' | 'hold' | 'stop'

interface Phase {
  key: string
  label: string
  does: string
  state: string
  status: PhaseStatus
  detail: string
}

const RULE_TEXT: Record<Rule, string> = {
  band: '配对改进的中位数超出噪声带才收',
  positive: '配对改进的中位数大于 0 就收',
}

function phasesOf(s: LoopStep, run: LoopRun): Phase[] {
  const passed = s.check.ok === true
  const pair = s.pair
  const after = s.after
  const vs = after.vsCopy === null ? '还没量' : after.vsCopy.toFixed(2)
  return [
    {
      key: 'check',
      label: '校验',
      does: `${CHECK_SHAPES.length} 种形状和 F.gelu(x + bias) 比，遇到第一个出错的形状就停`,
      state: passed ? `✓ ${s.check.passed}/${s.check.total}` : '✗ 停在这里',
      status: passed ? 'pass' : 'fail',
      detail: passed ? '' : observationText(s.check),
    },
    {
      key: 'pair',
      label: '配对计时',
      does: `和当前版本在一个进程里轮流测 ${PAIRS} 对，谁先谁后每轮换一次`,
      state: pair ? `✓ ${pair.gains.length} 对` : '没走到',
      status: pair ? 'pass' : 'skip',
      detail: pair ? `当前版本 ${msText(pair.incumbentMs)} ms，候选 ${msText(pair.candidateMs)} ms（中位数，模拟）` : '没过校验就不计时。',
    },
    {
      key: 'judge',
      label: '裁决',
      does: RULE_TEXT[run.rule],
      state: s.accepted ? '收下' : '不收',
      status: s.accepted ? 'pass' : 'hold',
      detail: `${s.message}。`,
    },
    {
      key: 'stop',
      label: '停不停',
      does: `贴近屋顶（$\\text{拷贝} / \\text{当前版本} \\ge ${ROOF}$）、连续 ${run.patience} 个没收下、交满 ${BUDGET} 个`,
      state: after.stop ? '停' : '接着交',
      status: after.stop ? 'stop' : 'pass',
      detail: after.stop
        ? `${stopText(after.stop, after.vsCopy, run.patience)}。`
        : `$\\text{拷贝} / \\text{当前版本}$：${vs}；末尾连续 ${after.misses} 个没收下；预算还剩 ${after.left} 个。`,
    },
  ]
}

// ── 30 对的改进：一个点一对，浅底是 ± 噪声带 ─────────────────────────────

/** 横轴：改进小的看 ±5%，快出一截（或慢出一截）的看 −10% 到 +50%。 */
function axisOf(pair: PairStats) {
  if (pair.gain >= 0.1) return { min: -0.1, max: 0.5, ticks: [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5] }
  if (pair.gain <= -0.1) return { min: -0.5, max: 0.1, ticks: [-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.1] }
  return { min: -0.05, max: 0.05, ticks: [-0.05, -0.025, 0, 0.025, 0.05] }
}

function stripOf(pair: PairStats) {
  const axis = axisOf(pair)
  const pos = (g: number) => Math.min(Math.max((g - axis.min) / (axis.max - axis.min), 0), 1) * 100
  const percent = (g: number) => Math.round(Math.abs(g) * 1000) / 10
  return {
    dots: pair.gains.map((g, i) => ({
      off: g < axis.min ? '‹' : g > axis.max ? '›' : '',
      style: { left: `${pos(g)}%`, top: `${6 + ((i * 37) % 29)}px` },
    })),
    band: { left: `${pos(-pair.noise)}%`, width: `${pos(pair.noise) - pos(-pair.noise)}%` },
    median: { left: `${pos(pair.gain)}%` },
    zero: { left: `${pos(0)}%` },
    ticks: axis.ticks.map((g, i) => ({
      text: g === 0 ? '0' : `${g > 0 ? '+' : '−'}${percent(g)}%`,
      left: `${pos(g)}%`,
      edge: i === 0 ? 'start' : i === axis.ticks.length - 1 ? 'end' : '',
    })),
    label: `${pair.gains.length} 对的改进（模拟）：中位数 ${pct(pair.gain)}，噪声带 ±${pct(pair.noise, { sign: false })}，候选快的有 ${pair.wins} 对。`,
  }
}

// ── 解读 ───────────────────────────────────────────────────────────────────

/** 最新一步的解读：这一步为什么收、为什么不收，停了的话停在哪条规则上。 */
function readoutOf(run: LoopRun, count: number): string {
  if (count === 0) return '点「交下一个候选」，Agent 交第一个。'
  const s = run.steps[count - 1]
  const n = s.number
  const parts: string[] = []
  if (s.incumbent !== 0) parts.push(`候选 ${n} 和${versionName(s.incumbent)} 比，不和起点比。`)
  if (!s.pair) {
    parts.push(`候选 ${n} 没过校验：${String(s.check.shape)} 上第 ${String(s.check.index)} 个元素开始不对。没过校验就不计时，Agent 说的「核对过」不算数。`)
  } else {
    const gain = pct(s.pair.gain)
    const band = `±${pct(s.pair.noise, { sign: false })}`
    if (s.accepted && s.pair.gain > s.pair.noise) {
      parts.push(`候选 ${n} 的改进 ${gain} 远远超出噪声带 ${band}：收下，当前版本换成它，后面的候选都和它比。`)
    } else if (s.accepted) {
      parts.push(`候选 ${n} 的改进 ${gain} 还在噪声带 ${band} 里，「中位数大于 0 就收」把它收下了。换一组随机数，它可能就不收：收不收全凭运气。`)
    } else if (s.pair.gain < -s.pair.noise) {
      parts.push(`候选 ${n} 更慢，不收。`)
    } else if (run.rule === 'positive') {
      parts.push(`候选 ${n} 的改进 ${gain} 不大于 0，这次没收。换一组随机数，它可能就收了：收不收全凭运气。`)
    } else {
      parts.push(`候选 ${n} 的改进 ${gain} 没超出噪声带 ${band}：分不清是改动带来的还是碰上的，不收。`)
    }
  }
  const stop = s.after.stop
  if (stop === 'roof') parts.push(`$\\text{拷贝} / \\text{当前版本}$ 到了 ${(s.after.vsCopy ?? 0).toFixed(2)}，闭环停在屋顶。`)
  if (stop === 'budget') parts.push(`交满 ${BUDGET} 个，闭环停了。`)
  if (stop === 'patience') {
    const current = VERSION_MS[s.after.incumbent] ?? Infinity
    const missed = VERSION_MS.map((ms, k) => ({ ms, k })).filter(({ ms, k }) => k > n && ms !== null && ms < current).map(({ k }) => k)
    parts.push(`连续 ${run.patience} 个没收下，闭环停了。`)
    if (missed.length) parts.push(`没交的候选 ${missed.join('、')} 在模拟器里都比当前版本快三成：耐心给小了，真加速轮不到。`)
  }
  return parts.join('')
}

// ── 一条路线的全部显示 ─────────────────────────────────────────────────────

const views = computed(() => ROUTES.map((route) => {
  const run = runs.value[route]
  const count = shown.value
  const last = count ? run.steps[count - 1] : null
  const name = (n: number) => (n === 0 ? '起点（GELU 按 double 算）' : `${versionName(n)}（${run.steps[n - 1].note}）`)
  let end = ''
  if (count === run.steps.length) {
    end = run.stop
      ? `闭环停了：${stopText(run.stop, last?.after.vsCopy ?? null, run.patience)}。${run.remaining ? `录好的候选还有 ${run.remaining} 个没交。` : '录好的候选都交完了。'}`
      : `Agent 不再交候选：${run.report}`
  }
  return {
    route,
    current: name(last?.after.incumbent ?? 0),
    summary: count ? summaryText(last?.after ?? null, count, run.patience) : `台账是空的（预算 ${BUDGET} 个，耐心 ${run.patience} 个）。`,
    step: last && {
      ...last,
      before: name(last.incumbent),
      phases: phasesOf(last, run),
      strip: last.pair ? stripOf(last.pair) : null,
    },
    ledger: run.steps.slice(0, count).map((s) => ({
      number: s.number,
      note: s.note,
      check: s.check.ok === true ? `✓ ${s.check.passed}/${s.check.total}` : `✗ ${String(s.check.shape)}`,
      gain: s.pair ? pct(s.pair.gain) : '—',
      noise: s.pair ? `±${pct(s.pair.noise, { sign: false })}` : '—',
      wins: s.pair ? `${s.pair.wins}/${s.pair.gains.length}` : '—',
      accepted: s.accepted,
    })),
    end,
    readout: readoutOf(run, count),
  }
}))
</script>

<template>
  <section class="ls" :aria-labelledby="titleId">
    <header class="ls__head">
      <span class="ls__eyebrow" aria-hidden="true">LOOP</span>
      <strong :id="titleId" class="ls__title">逐步执行候选闭环</strong>
      <span class="ls__tag">耗时是模拟的</span>
    </header>
    <p class="ls__rules">
      一次交一个候选。闭环先在 {{ CHECK_SHAPES.length }} 种形状上校验；过了，再和当前版本在一个进程里配对测 {{ PAIRS }} 对；裁决以后记进台账，再看停不停：贴近屋顶<RichText :text="`（$\\text{拷贝} / \\text{当前版本} \\ge ${ROOF}$）、`" />连续 {{ patience }} 个没收下、交满 {{ BUDGET }} 个。候选、思考和校验结果来自示意轨迹。
    </p>
    <RouteSwitch />

    <div class="ls__knobs">
      <Knob v-model="rule" label="裁决" :options="RULE_OPTIONS" />
      <Knob v-model="patience" label="耐心" :options="[1, 2, 3]" unit=" 个" />
    </div>
    <div class="ls__actions">
      <button ref="nextButton" type="button" class="ls__button is-primary" :disabled="finished" @click="step">交下一个候选</button>
      <button type="button" class="ls__button" :disabled="finished" @click="runAll">一直交到停</button>
      <button ref="restartButton" type="button" class="ls__button" :disabled="shown === 0" @click="restart">从头再来</button>
      <button type="button" class="ls__button" @click="reroll">换一组随机数</button>
    </div>

    <div v-for="view in views" :key="view.route" class="ls__route" :data-route="view.route">
      <p class="ls__status"><strong>当前版本：{{ view.current }}</strong><span><RichText :text="view.summary" /></span></p>

      <article v-if="view.step" class="ls__step">
        <p class="ls__step-title">候选 {{ view.step.number }}：{{ view.step.note }}</p>
        <p class="ls__thought"><span class="ls__who">Agent</span>{{ view.step.thought }}</p>
        <p class="ls__diff-head">源码相对当前版本（{{ view.step.before }}）改了这几行：</p>
        <ul class="ls__diff" translate="no">
          <li v-for="(line, k) in view.step.lines" :key="k" :class="line.sign === '+' ? 'is-add' : 'is-del'">
            <span class="ls__sign" aria-hidden="true">{{ line.sign === '+' ? '+' : '−' }}{{ line.line }}</span>
            <span class="ls__sr">{{ line.sign === '+' ? '加上' : '删掉' }}第 {{ line.line }} 行：</span>
            <span class="ls__code">{{ shownLine(line.text) }}</span>
          </li>
        </ul>
        <details class="ls__fold">
          <summary>这个候选的完整源码</summary>
          <pre translate="no"><code>{{ view.step.source }}</code></pre>
        </details>

        <ol class="ls__phases" :aria-label="`候选 ${view.step.number} 走过的四步`">
          <li v-for="(p, i) in view.step.phases" :key="p.key" class="ls__phase" :class="`is-${p.status}`">
            <span class="ls__num" aria-hidden="true">{{ i + 1 }}</span>
            <span class="ls__name"><strong>{{ p.label }}</strong><span class="ls__does"><RichText :text="p.does" /></span></span>
            <span class="ls__state">{{ p.state }}</span>
            <span v-if="p.detail" class="ls__detail"><RichText :text="p.detail" /></span>
          </li>
        </ol>

        <div v-if="view.step.strip" class="ls__strip">
          <div class="ls__track" role="img" :aria-label="view.step.strip.label">
            <span class="ls__band" :style="view.step.strip.band" />
            <span class="ls__zero" :style="view.step.strip.zero" />
            <span
              v-for="(d, i) in view.step.strip.dots"
              :key="i"
              class="ls__dot"
              :class="{ 'is-off': d.off }"
              :style="d.style"
            >{{ d.off }}</span>
            <span class="ls__median" :style="view.step.strip.median" />
          </div>
          <div class="ls__ticks" aria-hidden="true">
            <span v-for="t in view.step.strip.ticks" :key="t.text" class="ls__tick" :class="t.edge && `is-${t.edge}`" :style="{ left: t.left }">{{ t.text }}</span>
          </div>
          <p class="ls__strip-note">一个点一对的「改进」<RichText text="$\frac{\text{当前版本} - \text{候选}}{\text{当前版本}}$；" />实线是中位数，浅底是 ± 噪声带，虚线是 0。</p>
        </div>
      </article>

      <table v-if="view.ledger.length" class="ls__ledger">
        <caption>台账（配对的数是模拟的）</caption>
        <thead>
          <tr>
            <th scope="col">候选</th>
            <th scope="col">改了什么</th>
            <th scope="col">校验</th>
            <th scope="col">配对改进（中位数）</th>
            <th scope="col">噪声带</th>
            <th scope="col">候选快的对数</th>
            <th scope="col">裁决</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in view.ledger" :key="row.number" :class="{ 'is-taken': row.accepted }">
            <th scope="row">{{ row.number }}</th>
            <td data-label="改了什么">{{ row.note }}</td>
            <td data-label="校验">{{ row.check }}</td>
            <td data-label="配对改进">{{ row.gain }}</td>
            <td data-label="噪声带">{{ row.noise }}</td>
            <td data-label="候选快的">{{ row.wins }}</td>
            <td data-label="裁决" class="is-verdict">{{ row.accepted ? '收下' : '不收' }}</td>
          </tr>
        </tbody>
      </table>

      <p v-if="view.end" class="ls__end"><RichText :text="view.end" /></p>
      <p class="ls__readout" aria-live="polite"><RichText :text="view.readout" /></p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-3 到 2-12 的场景；四步一行一步同 2-12 的 ToolCall；改动的行同 AgentConsole 的回放。 */
.ls {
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

.ls p {
  margin: 0;
}

.ls__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ls__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ls__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ls__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ls__rules {
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ls__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ls__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 10px;
}

.ls__button {
  min-height: 38px;
  padding: 0 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  transition: border-color var(--motion-instant) var(--motion-ease-out);
}

/* 主按钮用深墨底配反色文字，强调色只留给进度和焦点（01 第 2.2 节，同先猜）。 */
.ls__button.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.ls__button:not(:disabled):hover {
  border-color: var(--hg-accent);
}

.ls__button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.ls__button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* 两条路线各一份：默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 那份，属性是 triton 时反过来（同 RouteBlock）。 */
.ls__route {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.ls__route[data-route='triton'],
html[data-hg-route='triton'] .ls__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .ls__route[data-route='triton'] {
  display: flex;
}

.ls__status {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 12px;
  font-size: 14px;
}

.ls__status span {
  color: var(--hg-ink-2);
}

/* ---------- 最新一个候选 ---------- */

.ls__step {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.ls__step-title {
  font-family: var(--hg-font-display);
  font-size: 16px;
  font-weight: 700;
}

/* Agent 的标签跟在行首，思考接着往下排。 */
.ls__thought {
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.ls__who {
  display: inline-block;
  margin-right: 8px;
  padding: 1px 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
}

.ls__diff-head {
  font-size: 13px;
}

.ls__diff {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 6px 0;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  list-style: none;
}

.ls__diff li {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  gap: 6px;
  padding: 0 10px 0 6px;
  border-left: 3px solid transparent;
}

/* 代码底色在亮暗两种主题下都是深色：两种底色往代码底色里混，浅色的字照样看得清（同 AgentConsole 的回放）。 */
.ls__diff li.is-add {
  border-left-color: var(--hg-accent);
  background: color-mix(in srgb, var(--hg-accent) 24%, var(--hg-code-bg));
}

.ls__diff li.is-del {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 26%, var(--hg-code-bg));
}

.ls__sign {
  opacity: 0.8;
  font-weight: 700;
}

.ls__code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.ls__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

.ls__fold {
  font-size: 13px;
}

.ls__fold summary {
  color: var(--hg-ink-2);
  cursor: pointer;
}

.ls__fold summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* 字号、行高写在 pre 上：行框按 pre 的行高排，只写在 code 上压不紧（同 2-12）。 */
.ls__fold pre {
  margin: 8px 0 0;
  padding: 10px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.ls__fold pre code {
  font: inherit;
}

/* 四步：一行一步，同 2-12 ToolCall；说明句另起一行。 */
.ls__phases {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ls__phase {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 4px 10px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ls__num {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.ls__name {
  display: flex;
  flex-direction: column;
  min-width: 0;
  font-size: 14px;
}

.ls__does {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.ls__state {
  font-size: 14px;
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
}

.ls__detail {
  grid-column: 2 / -1;
  font-size: 13px;
}

.ls__phase.is-pass .ls__state {
  color: var(--hg-accent-ink);
}

.ls__phase.is-fail {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.ls__phase.is-fail .ls__state {
  color: var(--hg-error-ink);
}

.ls__phase.is-skip {
  border-style: dashed;
  background: transparent;
}

.ls__phase.is-skip .ls__name,
.ls__phase.is-skip .ls__state {
  color: var(--hg-ink-3);
  font-weight: 400;
}

/* 停：琥珀色的边，和过了、出错分开。 */
.ls__phase.is-stop {
  border-color: var(--hg-amber);
}

.ls__phase.is-stop .ls__state {
  color: var(--hg-amber-ink);
}

/* ---------- 30 对的改进 ---------- */

.ls__strip {
  display: flex;
  flex-direction: column;
  gap: 0;
  font-size: 13px;
}

.ls__track {
  position: relative;
  isolation: isolate;
  height: 48px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.ls__band {
  position: absolute;
  top: 0;
  bottom: 0;
  box-sizing: border-box;
  border-right: 1px solid var(--hg-accent-ink);
  border-left: 1px solid var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

.ls__zero {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 1px dashed var(--hg-ink-3);
}

.ls__median {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 2px solid var(--hg-ink);
  transform: translateX(-50%);
}

.ls__dot {
  position: absolute;
  width: 7px;
  height: 7px;
  transform: translateX(-50%);
}

.ls__dot::before {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: 50%;
  background: var(--hg-ink-3);
  opacity: 0.7;
}

.ls__dot.is-off {
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--hg-amber-ink);
  font-size: 14px;
  font-weight: 700;
  line-height: 1;
}

.ls__dot.is-off::before {
  content: none;
}

.ls__ticks {
  position: relative;
  height: 22px;
  color: var(--hg-ink-3);
}

.ls__tick {
  position: absolute;
  top: 0;
  padding-top: 5px;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 16px;
  white-space: nowrap;
  transform: translateX(-50%);
}

.ls__tick::before {
  content: '';
  position: absolute;
  top: 0;
  left: 50%;
  width: 1px;
  height: 4px;
  background: var(--hg-border-strong);
}

.ls__tick.is-start {
  transform: none;
}

.ls__tick.is-start::before {
  left: 0;
}

.ls__tick.is-end {
  transform: translateX(-100%);
}

.ls__tick.is-end::before {
  right: 0;
  left: auto;
}

.ls__strip-note {
  color: var(--hg-ink-3);
  font-size: 12px;
}

/* ---------- 台账 ---------- */

.ls__ledger {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 13px;
}

.ls__ledger caption {
  margin-bottom: 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
  text-align: left;
}

.ls__ledger th,
.ls__ledger td {
  padding: 4px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  background: transparent;
  text-align: left;
}

.ls__ledger tbody th {
  font-family: var(--hg-font-mono);
}

.ls__ledger td.is-verdict {
  font-weight: 700;
}

.ls__ledger tr.is-taken td.is-verdict {
  color: var(--hg-accent-ink);
}

.ls__end {
  padding: 10px 14px;
  border-left: 3px solid var(--hg-amber);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
  font-weight: 600;
}

.ls__readout {
  min-height: 1.6em;
  font-size: 15px;
  font-weight: 600;
}

@media (max-width: 640px) {
  .ls {
    padding: 16px 14px;
  }

  .ls__phase {
    grid-template-columns: 22px minmax(0, 1fr);
  }

  .ls__state {
    grid-column: 2;
    text-align: left;
  }

  /* 台账在手机上一行拆成一张小卡：候选编号在上，每格前面写上它是哪一列。 */
  .ls__ledger,
  .ls__ledger tbody,
  .ls__ledger tr,
  .ls__ledger th,
  .ls__ledger td {
    display: block;
  }

  .ls__ledger caption {
    display: block;
  }

  .ls__ledger thead {
    display: none;
  }

  .ls__ledger tr {
    margin-top: 8px;
    padding: 6px 10px;
    border: var(--hg-border-width) solid var(--hg-border);
    border-radius: var(--hg-radius-control);
  }

  .ls__ledger th,
  .ls__ledger td {
    padding: 2px 0;
    border: 0;
  }

  .ls__ledger tbody th::before {
    content: '候选 ';
  }

  .ls__ledger td::before {
    content: attr(data-label) '：';
    color: var(--hg-ink-3);
  }
}

@media (prefers-reduced-motion: reduce) {
  .ls__button {
    transition: none;
  }
}
</style>

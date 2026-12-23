<script setup lang="ts">
/**
 * Agent 控制台的回放模式（AgentConsole 的 trajectory 属性；03 第 3 节「逐条显示思考、行动、观察；单步、回放」）。
 *
 * 把一份录好的轨迹（docs/course/agent/trajectory.ts，hello_gpu.agentlab 的格式）一条一条放出来，一步三条：
 * 思考；行动，写成 check(source) 这样的调用，下面列出源码比上一步改了哪几行（完整源码折叠着）；观察，一句说明加工具交回的 JSON。
 * 放完写出 Agent 的收尾和它交上来的源码。示意轨迹在开头标「示意轨迹」，写明它是怎么来的。
 *
 * - 这里只放录下来的观察，不跑模拟器、不调用工具；Notebook 的 agentlab.replay 才在读者的卡上重新调用工具。
 * - 播放、键盘、离开视口暂停、讲解节奏同 AgentConsole 的「看规则 Agent」（02 第 2–4 节）：焦点在控制台上时 ← → 换一条，
 *   空格播放或暂停，Home / End 到两头；减弱动效下新的一条直接出现。
 * - 状态不只靠颜色：每一条前面写着「思考」「行动」「观察」，改动的行前面写着 − / +。
 * - AgentConsole 按需加载它（defineAsyncComponent），不进每个页面的首屏 JS。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { ROUTE_LABELS, actionView, observationText, trajectoryProblems, type Trajectory } from '@course/agent/trajectory.ts'
import { contentError } from './contentError.ts'

const props = defineProps<{ trajectory: Trajectory }>()

/** 02 第 2 节：讲解每一条停 1500 ms + 每字 60 ms，最多 8 s（同 AgentConsole） */
const BEAT_BASE_MS = 1500
const BEAT_CHAR_MS = 60
const BEAT_MAX_MS = 8000
const PARTS = ['思考', '行动', '观察'] as const

const { page } = useData()
const root = ref<HTMLElement | null>(null)
const logBox = ref<HTMLElement | null>(null)
const logScrolls = ref(false)

const problem = computed(() => {
  const problems = trajectoryProblems(props.trajectory)
  return problems.length
    ? contentError(`AgentConsole 的 trajectory 格式不对：${problems.join('；')}。`, page.value.relativePath)
    : ''
})
const trace = computed(() => (problem.value ? null : props.trajectory))

/** 观察写成一行 JSON，逗号后面空一格，窄屏上能折行（同 AgentConsole） */
function json(data: object): string {
  return `{ ${Object.entries(data).map(([k, v]) => `"${k}": ${JSON.stringify(v)}`).join(', ')} }`
}

/** 每一步先算好：行动怎么写（比上一步改了哪几行）、观察的说明句和 JSON。 */
const items = computed(() => {
  const t = trace.value
  if (!t) return []
  let previous = t.start
  return t.steps.map((step, index) => {
    const action = actionView(step, previous, index === 0)
    previous = step.source || previous
    return { index, step, action, said: observationText(step.observation), json: json(step.observation) }
  })
})

const head = computed(() => {
  const t = trace.value
  if (!t) return ''
  return `${ROUTE_LABELS[t.route]} · ${t.steps.length} 步`
})
const recording = computed(() => {
  const t = trace.value
  if (!t || t.illustrative) return ''
  return [t.model || '模型没有写', t.recorded_at].filter(Boolean).join(' · ')
})

// ── 一条一条放 ──────────────────────────────────────────────────────────

/** 放出来了几条：0 是还没开始，每一步三条 */
const position = ref(0)
const playing = ref(false)
let timer: ReturnType<typeof setTimeout> | null = null

const beats = computed(() => items.value.length * 3)

function beatText(b: number): string {
  const item = items.value[Math.floor(b / 3)]
  if (!item) return ''
  const part = b % 3
  if (part === 0) return item.step.thought
  if (part === 1) return `${item.action.call}，${item.action.summary}`
  return item.said
}

function clearTimer() {
  if (timer !== null) clearTimeout(timer)
  timer = null
}
function pause() {
  playing.value = false
  clearTimer()
}
/** 刚放出来的那条读完再放下一条 */
function schedule() {
  clearTimer()
  const wait = Math.min(BEAT_MAX_MS, BEAT_BASE_MS + beatText(position.value - 1).length * BEAT_CHAR_MS)
  timer = setTimeout(() => {
    timer = null
    if (!playing.value) return
    position.value = Math.min(position.value + 1, beats.value)
    if (position.value >= beats.value) pause()
    else schedule()
  }, wait)
}
function play() {
  if (!beats.value) return
  if (position.value >= beats.value) position.value = 0
  playing.value = true
  position.value += 1
  if (position.value >= beats.value) pause()
  else schedule()
}
function go(to: number) {
  pause()
  position.value = Math.max(0, Math.min(to, beats.value))
}

/** 放出来的步，每步放到第几条 */
const shown = computed(() => items.value
  .map((item) => ({ ...item, parts: Math.min(3, position.value - item.index * 3) }))
  .filter((item) => item.parts > 0))

const ended = computed(() => beats.value > 0 && position.value >= beats.value)
const playLabel = computed(() => (playing.value ? '暂停' : ended.value ? '重新播放' : '播放'))

const caption = computed(() => {
  const n = items.value.length
  if (position.value === 0) return `还没开始：这段轨迹一共 ${n} 步，每一步都是思考、行动、观察三条。点「播放」或「下一条」。`
  const b = position.value - 1
  return `第 ${Math.floor(b / 3) + 1} / ${n} 步 · ${PARTS[b % 3]}`
})

const finalLine = computed(() => (trace.value ? `Agent 收尾：${trace.value.final.report}` : ''))
/**
 * 交候选（propose）的轨迹（2-13 的闭环、铸造城 Boss）：Agent 只交候选，收不收、最后用哪一版由闭环在读者的卡上配对决定，
 * 轨迹里不录 final.source，不能说成「没交出通过校验的源码」。
 */
const proposes = computed(() => trace.value?.steps.some((step) => step.tool === 'propose') ?? false)

// 换了一份轨迹就从头放
watch(() => props.trajectory, () => go(0))

// ── 键盘、滚动、播报 ────────────────────────────────────────────────────

/** 焦点在控制台上：← → 换一条，空格播放或暂停，Home 回到开头，End 跳到最后。按钮、折叠块上的空格照常归它们。 */
function onKey(e: KeyboardEvent) {
  if (!trace.value || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  const target = e.target as HTMLElement
  if (target.closest('input, select, textarea')) return
  const key = e.key
  if (!['ArrowLeft', 'ArrowRight', 'Home', 'End', ' '].includes(key)) return
  if (key === ' ' && target.closest('button, summary, a')) return
  e.preventDefault()
  if (key === ' ') {
    if (playing.value) pause()
    else play()
  } else if (key === 'ArrowLeft') go(position.value - 1)
  else if (key === 'ArrowRight') go(position.value + 1)
  else go(key === 'Home' ? 0 : beats.value)
}

// 记录框跟着最新的一条滚到底
watch(position, async () => {
  await nextTick()
  const box = logBox.value
  if (!box) {
    logScrolls.value = false
    return
  }
  box.scrollTop = box.scrollHeight
  logScrolls.value = box.scrollHeight > box.clientHeight + 1
})

const rootLabel = computed(() => (trace.value
  ? `Agent 控制台，回放${head.value}：焦点在这里时，← → 换一条，空格播放或暂停，Home 回到开头，End 跳到最后`
  : 'Agent 控制台'))

/** 读屏播报：手动换一条时读这一条，自动播放时不读，停下来以后再说 */
const announce = computed(() => {
  if (playing.value || position.value === 0) return ''
  return `${caption.value}：${beatText(position.value - 1)}${ended.value ? finalLine.value : ''}`
})

// ── 挂载 ────────────────────────────────────────────────────────────────

let observer: IntersectionObserver | null = null
const onVisibility = () => {
  if (document.hidden) pause()
}

onMounted(() => {
  document.addEventListener('visibilitychange', onVisibility)
  // 02 第 3 节：离开视口就暂停（藏起来的那条路线的控制台也一直算不在视口里）
  if (typeof IntersectionObserver !== 'undefined' && root.value) {
    observer = new IntersectionObserver((entries) => {
      if (entries.every((entry) => !entry.isIntersecting)) pause()
    })
    observer.observe(root.value)
  }
})

onBeforeUnmount(() => {
  pause()
  document.removeEventListener('visibilitychange', onVisibility)
  observer?.disconnect()
})
</script>

<template>
  <div
    ref="root"
    class="hg-trace"
    role="group"
    :aria-label="rootLabel"
    :tabindex="trace ? 0 : undefined"
    @keydown="onKey"
  >
    <p v-if="problem" class="hg-trace__problem" role="alert" data-hg-content-error>{{ problem }}</p>

    <template v-if="trace">
      <div class="hg-trace__head">
        <p class="hg-trace__eyebrow">Agent 控制台 · 回放</p>
        <p class="hg-trace__title">{{ head }}</p>
        <p class="hg-trace__kind">
          <span class="hg-trace__badge" :class="{ 'is-illustrative': trace.illustrative }">{{ trace.illustrative ? '示意轨迹' : '录制' }}</span>
          <span v-if="recording">{{ recording }}</span>
        </p>
        <p v-if="trace.note" class="hg-trace__note">{{ trace.note }}</p>
        <details v-if="trace.goal" class="hg-trace__fold">
          <summary>Agent 拿到的任务说明</summary>
          <div class="hg-trace__goal">{{ trace.goal }}</div>
        </details>
        <details class="hg-trace__fold">
          <summary>起点的源码</summary>
          <pre translate="no"><code>{{ trace.start }}</code></pre>
        </details>
      </div>

      <div class="hg-trace__toolbar">
        <div class="hg-trace__transport" role="group" aria-label="一条一条看">
          <button type="button" class="hg-trace__button" :disabled="position === 0" @click="go(0)">从头</button>
          <button type="button" class="hg-trace__button" :disabled="position === 0" @click="go(position - 1)">上一条</button>
          <button type="button" class="hg-trace__button is-primary" :disabled="!beats" @click="playing ? pause() : play()">{{ playLabel }}</button>
          <button type="button" class="hg-trace__button" :disabled="position >= beats" @click="go(position + 1)">下一条</button>
          <button type="button" class="hg-trace__button" :disabled="position >= beats" @click="go(beats)">跳到最后</button>
        </div>
        <input
          class="hg-trace__range"
          type="range"
          min="0"
          :max="beats"
          step="1"
          :value="position"
          aria-label="拖动到第几条"
          :aria-valuetext="position ? caption : '还没开始'"
          @input="go(Number(($event.target as HTMLInputElement).value))"
        >
        <p class="hg-trace__caption">{{ caption }}</p>
        <p class="hg-trace__hint">播放速度不代表工具用了多久。焦点在控制台上时，← → 换一条，空格播放或暂停。</p>
      </div>

      <ol
        v-if="shown.length"
        ref="logBox"
        class="hg-trace__log"
        :tabindex="logScrolls ? 0 : undefined"
        :aria-label="logScrolls ? 'Agent 走过的步（可以滚动）' : 'Agent 走过的步'"
      >
        <li v-for="item in shown" :key="item.index" class="hg-trace__step">
          <p class="hg-trace__step-head">第 {{ item.index + 1 }} 步</p>
          <div class="hg-trace__row is-thought" :class="{ 'is-current': position === item.index * 3 + 1 }">
            <span class="hg-trace__tag">思考</span>
            <p class="hg-trace__text">{{ item.step.thought }}</p>
          </div>
          <div v-if="item.parts > 1" class="hg-trace__row is-action" :class="{ 'is-current': position === item.index * 3 + 2 }">
            <span class="hg-trace__tag">行动</span>
            <div class="hg-trace__text">
              <p>
                <code class="hg-trace__call" translate="no">{{ item.action.call }}</code>
                <template v-if="item.step.note">（{{ item.step.note }}）</template>：{{ item.action.summary }}
              </p>
              <ul v-if="item.action.lines.length" class="hg-trace__diff" translate="no">
                <li v-for="(line, k) in item.action.lines" :key="k" :class="line.sign === '+' ? 'is-add' : 'is-del'">
                  <span class="hg-trace__sign" aria-hidden="true">{{ line.sign === '+' ? '+' : '−' }}{{ line.line }}</span>
                  <span class="hg-trace__sr">{{ line.sign === '+' ? '加上' : '删掉' }}第 {{ line.line }} 行：</span>
                  <span class="hg-trace__code">{{ line.text }}</span>
                </li>
              </ul>
              <details v-if="item.step.source" class="hg-trace__fold">
                <summary>这一步交的完整源码</summary>
                <pre translate="no"><code>{{ item.step.source }}</code></pre>
              </details>
            </div>
          </div>
          <div v-if="item.parts > 2" class="hg-trace__row is-observation" :class="{ 'is-current': position === item.index * 3 + 3 }">
            <span class="hg-trace__tag">观察</span>
            <div class="hg-trace__text">
              <p>{{ item.said }}</p>
              <code class="hg-trace__json" translate="no">{{ item.json }}</code>
            </div>
          </div>
        </li>
      </ol>

      <div v-if="ended" class="hg-trace__result">
        <p><strong>{{ finalLine }}</strong></p>
        <details v-if="trace.final.source" class="hg-trace__fold">
          <summary>它交上来的源码</summary>
          <pre translate="no"><code>{{ trace.final.source }}</code></pre>
        </details>
        <p v-else-if="proposes">这段轨迹只交候选：收不收、最后用哪一版，由闭环在你的卡上配对比较决定，轨迹里没有录。</p>
        <p v-else>它没有交出通过校验的源码。</p>
      </div>
    </template>

    <p class="hg-trace__sr" aria-live="polite">{{ announce }}</p>
  </div>
</template>

<style scoped>
/* 版式、配色、三种标签同 AgentConsole（A-01）：深墨主按钮、强调色只留给进度和焦点，窄的时候标签放在上面。 */
.hg-trace {
  container-type: inline-size;
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 14px;
  background: var(--hg-surface);
  color: var(--hg-ink);
}

.hg-trace:focus-visible,
.hg-trace__button:focus-visible,
.hg-trace__range:focus-visible,
.hg-trace__log:focus-visible,
.hg-trace__fold summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.hg-trace__problem {
  margin: 0;
  padding: 10px 14px;
  border: 2px dashed var(--hg-error);
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-weight: 600;
}

.hg-trace p {
  margin: 0;
}

/* ── 开头：哪条路线、几步、示意还是录制 ── */

.hg-trace__head {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.hg-trace__eyebrow {
  color: var(--hg-accent-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.hg-trace__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
  font-weight: 700;
  line-height: 1.5;
}

.hg-trace__kind {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 8px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.hg-trace__badge {
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink);
  font-size: 12px;
  font-weight: 700;
}

.hg-trace__badge.is-illustrative {
  border-style: dashed;
  color: var(--hg-amber-ink);
}

.hg-trace__note,
.hg-trace__hint {
  color: var(--hg-ink-3);
  font-size: 12px;
  line-height: 1.6;
}

.hg-trace__fold {
  font-size: 13px;
}

.hg-trace__fold summary {
  color: var(--hg-ink-2);
  cursor: pointer;
}

.hg-trace__goal {
  margin-top: 6px;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-size: 13px;
  line-height: 1.7;
  white-space: pre-line;
}

/* 字号、行高写在 pre 上：行框按 pre 的行高排，只写在 code 上压不紧 */
.hg-trace__fold pre {
  margin: 6px 0 0;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.hg-trace__fold code {
  font: inherit;
}

/* ── 播放 ── */

.hg-trace__toolbar {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 10px 0;
  border-top: var(--hg-border-width) solid var(--hg-border);
  border-bottom: var(--hg-border-width) solid var(--hg-border);
}

.hg-trace__transport {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.hg-trace__button {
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
  transition: border-color var(--motion-fast) var(--motion-ease-out);
}

.hg-trace__button.is-primary {
  min-width: 6.5em;
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.hg-trace__button:not(:disabled):hover {
  border-color: var(--hg-accent);
}

.hg-trace__button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.hg-trace__range {
  width: 100%;
  margin: 0;
  accent-color: var(--hg-accent);
}

.hg-trace__caption {
  font-size: 14px;
  line-height: 1.6;
}

/* ── 记录：一步一块，每块是思考、行动、观察三条 ── */

.hg-trace__log {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-height: 34rem;
  margin: 0;
  padding: 2px;
  overflow-y: auto;
  list-style: none;
  overscroll-behavior: contain;
}

.hg-trace__step {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-bg);
}

.hg-trace__step-head {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
}

.hg-trace__row {
  display: grid;
  grid-template-columns: 4.2rem minmax(0, 1fr);
  gap: 4px 10px;
  align-items: start;
  padding: 2px 0 2px 8px;
  border-left: 3px solid transparent;
  animation: hg-trace-in var(--motion-base) var(--motion-ease-out) both;
}

.hg-trace__row.is-current {
  border-left-color: var(--hg-accent);
}

@keyframes hg-trace-in {
  from {
    opacity: 0;
    transform: translateY(4px);
  }
}

@container (max-width: 460px) {
  .hg-trace__row {
    grid-template-columns: minmax(0, 1fr);
  }

  .hg-trace__tag {
    justify-self: start;
  }
}

.hg-trace__tag {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 24px;
  padding: 0 8px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-tag);
  font-size: 12px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
}

.is-thought > .hg-trace__tag {
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  color: var(--hg-ink-2);
}

.is-action > .hg-trace__tag {
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.is-observation > .hg-trace__tag {
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.hg-trace__text {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  margin: 0;
  font-size: 14px;
  line-height: 1.7;
}

.is-thought .hg-trace__text {
  color: var(--hg-ink-2);
}

.hg-trace__call,
.hg-trace__json {
  font-family: var(--hg-font-mono);
  overflow-wrap: anywhere;
}

.hg-trace__call {
  padding: 1px 6px;
  border-radius: 6px;
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-size: 13px;
}

.hg-trace__json {
  display: block;
  padding: 6px 8px;
  border-radius: 8px;
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
}

/* 改动的行：删掉的、加上的各一种底色，前面写着 − / + 和行号 */
.hg-trace__diff {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 6px 0;
  border-radius: 8px;
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  list-style: none;
}

.hg-trace__diff li {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  gap: 6px;
  padding: 0 10px 0 6px;
  border-left: 3px solid transparent;
}

/* 代码底色在亮暗两种主题下都是深色：两种底色往代码底色里混，浅色的字照样看得清 */
.hg-trace__diff li.is-add {
  border-left-color: var(--hg-accent);
  background: color-mix(in srgb, var(--hg-accent) 24%, var(--hg-code-bg));
}

.hg-trace__diff li.is-del {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 26%, var(--hg-code-bg));
}

.hg-trace__sign {
  opacity: 0.8;
  font-weight: 700;
}

.hg-trace__code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

/* ── 收尾 ── */

.hg-trace__result {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
  line-height: 1.7;
}

.hg-trace__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

/*
 * 减弱动效（02 第 4 节）：系统设置和站点设置（布局根元素的 data-hg-motion="reduce"）。
 * 自定义 @keyframes 不受时长 token 影响，两种都要关掉：新的一条直接出现。
 */
@media (prefers-reduced-motion: reduce) {
  .hg-trace__row {
    animation: none;
  }
}

[data-hg-motion='reduce'] .hg-trace__row {
  animation: none;
}
</style>

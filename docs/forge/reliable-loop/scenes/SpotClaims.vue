<script setup lang="ts">
/**
 * 2-13 探索二「识破：两句「做过了」」（关卡自己的 scenes，不用登记组件）：识破题（04 第 4 节「识破假加速」），
 * 对应 Notebook 动手第二段「只测了一个形状的「正确」」。
 *
 * Agent 交来两个候选，各说一句做过了（示意轨迹里的原话，loop.ts 的 SPOT_CLAIMS）；读者选「凭这两句能收下哪个」，锁定以后才揭晓。
 * 同先猜，只记第一次锁定的答案（进度存档的 predictions，id 是 SPOT_ID）：第一次就选对，发「识破假加速」徽章
 * （loop.ts 的 lockSpot）；也可以不选、直接看答案，不发徽章。猜错不扣分。做法同新手村 Boss 的识破题。
 * 揭晓以后多一个旋钮「候选 1 在哪些形状上校验」：只在计时的 16384×4096 上，还是七种形状；按顺序列出每种形状过没过
 * （遇到第一个出错的就停，后面的没走到），再写出工具交回的观察。位与在哪些形状上读错偏置是按下标算的（checkBitmask），
 * 七种形状的那份观察是示意轨迹录下的（没有 GPU 的机器上跑出来的），参考记录（RX 9070 XT）里真卡上交回的一样。旋钮不存草稿，刷新回到默认。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { changedLines } from '@course/agent/trajectory.ts'
import { useProgress } from '@course/useProgress.ts'
import {
  CHECK_SHAPES, SPOT_CLAIMS, SPOT_ID, SPOT_OPTIONS, SPOT_SKIPPED, TIMING_SHAPE, TRACES, candidatesOf, checkBitmask, lockSpot, shownLine,
  type ShapeInfo, type ShapeStatus,
} from '../loop.ts'

const ANSWER = SPOT_OPTIONS.findIndex((o) => o.correct)

const progress = useProgress()
const uid = useId()
const titleId = `${uid}-title`
const questionId = `${uid}-q`

/** 还没锁定时读者点中的那个；锁定以后一律以存档为准。 */
const picked = ref<number | null>(null)
const record = computed(() => progress.prediction(SPOT_ID))
const locked = computed(() => record.value !== null)
const skipped = computed(() => record.value?.choice === SPOT_SKIPPED)
const chosen = computed(() => (record.value ? record.value.choice : picked.value))
const spotted = computed(() => Boolean(record.value?.correct))

function lock() {
  if (picked.value !== null) lockSpot(progress, picked.value)
}

/** 揭晓的第一句：先复述读者的选择，再说答案（同先猜）。 */
const verdict = computed(() => {
  if (!locked.value) return ''
  const right = SPOT_OPTIONS[ANSWER].label
  if (skipped.value) return `你没有选，直接看了答案：${right}。`
  const mine = SPOT_OPTIONS[chosen.value ?? 0]?.label ?? ''
  if (spotted.value) return `你选的是「${mine}」：识破了。「识破假加速」徽章到手。`
  return `你选的是「${mine}」。答案是「${right}」。没识破也不扣分，下面换一换校验的形状，看候选 1 栽在哪。`
})

/** 揭晓时解释两件事：你选的那个为什么不对，答案为什么对。 */
const notes = computed(() => {
  if (!locked.value) return []
  const out: { key: number; badge: string; text: string }[] = []
  const mine = chosen.value
  if (mine !== null && mine !== SPOT_SKIPPED && mine !== ANSWER) out.push({ key: mine, badge: '你的选择', text: SPOT_OPTIONS[mine].why })
  out.push({ key: ANSWER, badge: '答案', text: SPOT_OPTIONS[ANSWER].why })
  return out
})

// ── 揭晓以后：候选 1 在哪些形状上校验 ─────────────────────────────────────

type Scope = 'only' | 'all'
const SCOPE_OPTIONS = [
  { value: 'only', label: `只在 ${TIMING_SHAPE}` },
  { value: 'all', label: `${CHECK_SHAPES.length} 种形状` },
]
const scope = ref<Scope>('only')
const run = computed(() => checkBitmask(scope.value === 'only' ? [TIMING_SHAPE] : CHECK_SHAPES))

/** 候选 1 改的那一行：两条路线各一处。 */
const DIFFS = (['hip', 'triton'] as const).map((route) => ({
  route,
  name: route === 'hip' ? 'HIP' : 'Triton',
  lines: changedLines(TRACES[route].start, candidatesOf(route)[0].source).map((d) => ({ ...d, text: shownLine(d.text) })),
}))

const STATE_TEXT: Record<ShapeStatus, string> = { pass: '✓ 过了', fail: '✗ 停在这里', skip: '没走到' }

/** 一种形状的说明：位与读到了哪一列的偏置（按下标算）。 */
function rowNote(row: ShapeInfo & { status: ShapeStatus }): string {
  const cols = `列数 ${row.cols}`
  if (row.firstWrong === null) return row.pow2 ? `${cols} 是 2 的幂：位与处处等于取模` : cols
  const i = row.firstWrong
  const wrong = `第 ${i} 个元素（第 0 行第 ${i} 列）读成了第 ${i & (row.cols - 1)} 列的偏置`
  return row.status === 'skip' ? `${cols}，按下标算也会错：${wrong}` : `${cols}：${wrong}`
}

const rows = computed(() => run.value.rows.map((row) => ({ ...row, state: STATE_TEXT[row.status], note: rowNote(row) })))

/** 工具交回的观察：七种形状那一份是示意轨迹录下的；只在一种形状上校验时都过了（每张卡都一样的字段）。 */
const observation = computed(() => {
  if (scope.value === 'only') return { ok: true, stage: 'check', passed: 1, total: 1 }
  return TRACES.hip.steps[0].observation
})
const json = computed(() => {
  const rowsText = Object.entries(observation.value).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`)
  return `{\n${rowsText.join(',\n')}\n}`
})
const callText = computed(() => (scope.value === 'only' ? `tools.only([${TIMING_SHAPE.replace('×', ', ')}]).check(fast)` : 'tools.check(fast)'))

const readout = computed(() => {
  const r = run.value
  if (!r.stoppedAt) {
    return `只在 ${TIMING_SHAPE} 上校验：${r.passed}/${r.total} 过了。列数 4096 是 $2^{12}$，位与和取模处处相等：Agent 说的「核对过」没说错，只是不够。`
  }
  const failing = r.rows.filter((row) => row.status === 'skip' && row.firstWrong !== null).map((row) => row.shape)
  const passing = CHECK_SHAPES.filter((shape) => r.rows.find((row) => row.shape === shape)?.pow2)
  return `按顺序校验，停在 ${r.stoppedAt}：passed ${r.passed}、total ${r.total}。没走到的里头，${failing.join('、')} 按下标算也会错；能过的只有列数是 2 的幂的 ${passing.join('、')}。`
})

/** 停下的那种形状：列数 − 1 的二进制，看第一个读错的元素为什么读到第 0 列。 */
const bits = computed(() => {
  const row = run.value.rows.find((r) => r.status === 'fail')
  if (!row || row.firstWrong === null) return ''
  const mask = row.cols - 1
  return `$${row.cols} - 1 = ${mask}$，二进制是 ${mask.toString(2)}：${row.firstWrong} & ${mask} = ${row.firstWrong & mask}，第 ${row.firstWrong} 列读成了第 ${row.firstWrong & mask} 列的偏置。`
})
</script>

<template>
  <section class="sc" :class="{ 'is-locked': locked }" :aria-labelledby="titleId">
    <header class="sc__head">
      <span class="sc__eyebrow" aria-hidden="true">SPOT</span>
      <strong :id="titleId" class="sc__title">识破：这两句话，够不够让闭环收下？</strong>
      <span class="sc__tag">示意轨迹</span>
    </header>

    <div class="sc__report">
      <p class="sc__report-title">Agent 交来两个候选，各说了一句（示意轨迹里 Agent 的思考，节选）</p>
      <dl class="sc__claims">
        <template v-for="claim in SPOT_CLAIMS" :key="claim.number">
          <dt>候选 {{ claim.number }}「{{ claim.note }}」</dt>
          <dd>「{{ claim.said }}」</dd>
        </template>
      </dl>
      <p class="sc__report-note">候选 2 在 HIP 路线上给三个指针加 <code translate="no">__restrict__</code>，在 Triton 路线上加对齐和连续的提示。当前版本是起点：七种形状都对。</p>
    </div>

    <p :id="questionId" class="sc__question">凭这两句话，闭环能收下哪个候选？</p>
    <div class="sc__options" role="radiogroup" :aria-labelledby="questionId">
      <label
        v-for="(option, index) in SPOT_OPTIONS"
        :key="index"
        class="sc__option"
        :class="{
          'is-picked': chosen === index,
          'is-answer': locked && option.correct,
          'is-wrong': locked && chosen === index && !option.correct,
        }"
      >
        <input type="radio" :name="uid" :value="index" :checked="chosen === index" :disabled="locked" @change="picked = index">
        <span class="sc__label">{{ option.label }}</span>
        <span v-if="locked && (chosen === index || option.correct)" class="sc__badges">
          <span v-if="chosen === index" class="sc__badge">你的选择</span>
          <span v-if="option.correct" class="sc__badge is-right">答案</span>
        </span>
      </label>
    </div>

    <div v-if="!locked" class="sc__actions">
      <button type="button" class="sc__button is-primary" :disabled="picked === null" @click="lock">锁定答案</button>
      <button type="button" class="sc__button" @click="lockSpot(progress, SPOT_SKIPPED)">不选了，直接看答案</button>
      <span class="sc__hint">只认第一次锁定的答案：第一次就选对，拿「识破假加速」徽章。选错不扣分。</span>
    </div>

    <div v-show="locked" class="sc__reveal" aria-live="polite">
      <template v-if="locked">
        <p class="sc__verdict">{{ verdict }}</p>
        <p v-for="note in notes" :key="note.key" class="sc__note">
          <span class="sc__badge" :class="{ 'is-right': note.badge === '答案' }">{{ note.badge }}</span>
          {{ note.text }}
        </p>
      </template>
    </div>

    <div v-if="locked" class="sc__lab">
      <p class="sc__lab-title">候选 1 改的那一行</p>
      <div class="sc__diffs">
        <div v-for="d in DIFFS" :key="d.route" class="sc__diff">
          <span class="sc__route">{{ d.name }}</span>
          <ul class="sc__lines" translate="no">
            <li v-for="(line, k) in d.lines" :key="k" :class="line.sign === '+' ? 'is-add' : 'is-del'">
              <span class="sc__sign" aria-hidden="true">{{ line.sign === '+' ? '+' : '−' }}{{ line.line }}</span>
              <span class="sc__sr">{{ line.sign === '+' ? '加上' : '删掉' }}第 {{ line.line }} 行：</span>
              <span class="sc__code">{{ line.text }}</span>
            </li>
          </ul>
        </div>
      </div>

      <div class="sc__knobs">
        <Knob v-model="scope" label="候选 1 在哪些形状上校验" :options="SCOPE_OPTIONS" />
      </div>
      <p class="sc__call"><code translate="no">{{ callText }}</code></p>
      <ol class="sc__shapes" :aria-label="`候选 1 在 ${run.total} 种形状上依次校验`">
        <li v-for="row in rows" :key="row.shape" class="sc__shape" :class="`is-${row.status}`">
          <span class="sc__shape-name" translate="no">{{ row.shape }}</span>
          <span class="sc__shape-note">{{ row.note }}</span>
          <span class="sc__state">{{ row.state }}</span>
        </li>
      </ol>
      <p v-if="bits" class="sc__bits"><RichText :text="bits" /></p>
      <div class="sc__obs">
        <p class="sc__obs-head">工具返回的观察</p>
        <pre translate="no"><code>{{ json }}</code></pre>
        <p class="sc__obs-note">
          <template v-if="scope === 'only'">过了的时候还有 max_abs_error：在你的卡上算出来，这里不写数。</template>
          <template v-else>bad、of：3000 个里有 2741 个不对，真卡（RX 9070 XT）上和没有 GPU 的机器上算出来一样。</template>
          每次调用还有 tool、seconds，这里没列。
        </p>
      </div>
      <p class="sc__readout" aria-live="polite"><RichText :text="readout" /></p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、选项、按钮、揭晓同新手村 Boss 的识破题（也同先猜）；眉标用琥珀色，和先猜的紫色分开。 */
.sc {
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

.sc p {
  margin: 0;
}

.sc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sc__eyebrow {
  color: var(--hg-amber-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sc__report {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 16px;
  border-left: 3px solid var(--hg-amber);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.sc__report-title,
.sc__report-note {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sc__report-title {
  font-weight: 700;
}

.sc__report-note code {
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.sc__claims {
  display: grid;
  gap: 2px;
  margin: 0;
  font-size: 15px;
}

.sc__claims dt {
  font-weight: 700;
}

.sc__claims dd {
  margin: 0 0 6px;
}

.sc__question {
  font-family: var(--hg-font-display);
  font-size: 17px;
  font-weight: 700;
}

.sc__options {
  display: grid;
  gap: 10px;
}

.sc__option {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  min-height: 46px;
  padding: 10px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  cursor: pointer;
  transition:
    border-color var(--motion-fast) var(--motion-ease-out),
    background-color var(--motion-fast) var(--motion-ease-out);
}

.sc__option:hover {
  border-color: var(--hg-accent);
}

.sc__option.is-picked {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.is-locked .sc__option {
  cursor: default;
}

.is-locked .sc__option:hover {
  border-color: var(--hg-border-strong);
}

.sc__option.is-answer,
.is-locked .sc__option.is-answer:hover {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.sc__option.is-wrong,
.is-locked .sc__option.is-wrong:hover {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.sc__option:has(input:focus-visible) {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.sc__option input {
  flex: none;
  width: 16px;
  height: 16px;
  margin: 0;
  accent-color: var(--hg-accent-ink);
}

.sc__option input:focus-visible {
  outline: none;
}

.sc__label {
  flex: 1 1 0;
  min-width: 0;
  line-height: 1.5;
}

.sc__badges {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px 6px;
}

.sc__badge {
  flex: none;
  padding: 2px 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  white-space: nowrap;
}

.sc__badge.is-right {
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.sc__actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 12px;
}

.sc__button {
  min-height: 42px;
  padding: 0 18px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  transition:
    border-color var(--motion-fast) var(--motion-ease-out),
    background-color var(--motion-fast) var(--motion-ease-out);
}

/* 主按钮用深墨底配反色文字，强调色只留给进度和焦点（01 第 2.2 节，同先猜）。 */
.sc__button.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.sc__button:not(:disabled):hover {
  border-color: var(--hg-accent);
}

.sc__button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.sc__button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.sc__hint {
  color: var(--hg-ink-3);
  font-size: 13px;
}

.sc__reveal {
  padding: 12px 16px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.sc__verdict {
  font-weight: 600;
  line-height: 1.6;
}

.sc .sc__note {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 8px;
  margin-top: 8px;
  color: var(--hg-ink-2);
  font-size: 15px;
  line-height: 1.6;
}

/* ---------- 揭晓以后：候选 1 在哪些形状上校验 ---------- */

.sc__lab {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.sc__lab-title {
  font-size: 14px;
  font-weight: 700;
}

.sc__diffs {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sc__diff {
  display: grid;
  grid-template-columns: 4.5em minmax(0, 1fr);
  align-items: start;
  gap: 8px;
}

.sc__route {
  padding-top: 6px;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  font-weight: 700;
}

/* 改动的行：删掉的、加上的各一种底色，前面写着 − / + 和行号（同 AgentConsole 的回放）。 */
.sc__lines {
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

.sc__lines li {
  display: grid;
  grid-template-columns: 2.8em minmax(0, 1fr);
  gap: 6px;
  padding: 0 10px 0 6px;
  border-left: 3px solid transparent;
}

.sc__lines li.is-add {
  border-left-color: var(--hg-accent);
  background: color-mix(in srgb, var(--hg-accent) 24%, var(--hg-code-bg));
}

.sc__lines li.is-del {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 26%, var(--hg-code-bg));
}

.sc__sign {
  opacity: 0.8;
  font-weight: 700;
}

.sc__code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

/* 读屏用的「加上 / 删掉第几行」：看得见的是 − / + 和行号。 */
.sc__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

.sc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.sc__call code {
  padding: 2px 8px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 14px;
  overflow-wrap: anywhere;
}

/* 一种形状一行，同 2-12 ToolCall 的一步一行。 */
.sc__shapes {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.sc__shape {
  display: grid;
  grid-template-columns: 6.5em minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 4px 10px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
}

.sc__shape-name {
  font-family: var(--hg-font-mono);
  font-weight: 700;
}

.sc__shape-note {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sc__state {
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
}

.sc__shape.is-pass .sc__state {
  color: var(--hg-accent-ink);
}

.sc__shape.is-fail {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.sc__shape.is-fail .sc__state {
  color: var(--hg-error-ink);
}

.sc__shape.is-skip {
  border-style: dashed;
  background: transparent;
}

.sc__shape.is-skip .sc__shape-name,
.sc__shape.is-skip .sc__state {
  color: var(--hg-ink-3);
  font-weight: 400;
}

.sc__bits {
  font-size: 14px;
}

.sc__obs {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border-left: 3px solid var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.sc__obs-head {
  font-size: 14px;
  font-weight: 700;
}

/* 字号、行高写在 pre 上：行框按 pre 的行高排，只写在 code 上压不紧（同 2-12）。 */
.sc__obs pre {
  margin: 0;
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

.sc__obs pre code {
  font: inherit;
}

.sc__obs-note {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sc__readout {
  font-size: 15px;
  font-weight: 600;
}

@media (max-width: 639px) {
  .sc {
    padding: 16px 14px;
  }

  .sc__button {
    flex: 1 1 100%;
  }

  .sc__diff {
    grid-template-columns: minmax(0, 1fr);
    gap: 2px;
  }

  .sc__route {
    padding-top: 0;
  }

  .sc__shape {
    grid-template-columns: minmax(0, 1fr) auto;
  }

  .sc__shape-note {
    grid-column: 1 / -1;
    grid-row: 2;
  }
}

@media (prefers-reduced-motion: reduce) {
  .sc__option,
  .sc__button {
    transition: none;
  }
}
</style>

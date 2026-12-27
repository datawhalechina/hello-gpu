<script setup lang="ts">
/**
 * 3-1 的挑战「重排一个 wave」（关卡自己的 scenes，不用登记组件）。
 *
 * 程序一行一条：头两条取参数的 s_load 和最后的 s_endpgm 固定，中间八条每行有「上移」「下移」两个按钮
 * （键盘：Tab 到按钮，回车或空格；挪完焦点留在同一行的按钮上）。顺序一变，下面的时间线和周期数马上跟着变
 * （03 第 1 节第 4 条，示意）；结果对不对、拿几颗星，点「运行」按 challenge.ts 的 judge 判，没过时 HintLadder
 * 给出「现象 / 原因 / 怎么改」，没过 2 / 4 / 6 次依次解锁提示（F-12）。顺序存进这一关的草稿槽，刷新不丢。
 */
import { computed, nextTick, onMounted, ref, useId, watch } from 'vue'
import HintLadder from '@kit/HintLadder.vue'
import RichText from '@kit/RichText.vue'
import { useChallenge } from '@course/useChallenge.ts'
import { useProgress } from '@course/useProgress.ts'
import IssueGantt from './IssueGantt.vue'
import { INSTRS, LATENCY, UNITS, asmLine } from '../issue.ts'
import {
  ANSWER_CODE, HEAD, STAGE_ID, START_ORDER, WAVE_SIZE, fullProgram, judge, moveLine, normalizeOrder, runOrder,
} from '../challenge.ts'

const progress = useProgress()
const uid = useId()
const titleId = `${uid}-title`
const list = ref<HTMLElement | null>(null)

const challenge = useChallenge({
  stage: STAGE_ID,
  id: 'reorder',
  hints: {
    direction: '数一数这个 wave 睡了几回：每条 s_wait 都让它睡到数据回来。两次读能不能一起在路上？',
    location: `看读 \`y[i]\` 的那条 global_load_b32：它前面那条 s_wait_loadcnt 让它等 \`x[i]\` 回来才发出去。再看 ${INSTRS.a0.op}：它要等参数吗？`,
    answer: `${INSTRS.a0.op} 挪到 s_wait_kmcnt 前面；两条 global_load_b32 连着发，再接两条 s_wait_loadcnt；最后 v_add_f32、global_store_b32。`,
    answerCode: ANSWER_CODE,
  },
})

const order = ref<string[]>([...START_ORDER])
/** 运行过以后再改顺序，提示读者重新运行（星按运行那一刻的顺序判）。 */
const ran = ref(false)
const message = ref('')

watch(order, (value) => {
  challenge.draft.value = { order: [...value] }
  if (ran.value) {
    ran.value = false
    message.value = '顺序改了，点「运行」重新判星。'
  }
}, { deep: true })

// 草稿槽在 useChallenge 挂载时读出来，这里接着把上次的顺序放回去。
onMounted(() => {
  const draft = challenge.draft.value as { order?: unknown } | null
  order.value = normalizeOrder(draft?.order)
})

const program = computed(() => fullProgram(order.value))
const run = computed(() => runOrder(order.value))
const lines = computed(() => program.value.map((instr, at) => {
  const slot = at - HEAD.length
  // slot：在中间八行里的序号；固定的行是 -1。
  return { instr, at, slot: slot >= 0 && slot < order.value.length ? slot : -1 }
}))

const stars = computed(() => progress.stars(STAGE_ID))
const status = computed(() => message.value || `还没运行。现在已经拿到 ${stars.value} / 3 颗星。`)
const preview = computed(() => `这样排，一个 wave 要跑 ${run.value.cycles} 个周期（示意）。结果对不对，点「运行」检查。`)

/** 挪一行；挪完把焦点放回同一行的同一个按钮（到顶或到底时那个按钮变灰，就放到另一个上）。 */
function move(slot: number, dir: -1 | 1) {
  const id = order.value[slot]
  order.value = moveLine(order.value, slot, dir)
  nextTick(() => {
    const row = list.value?.querySelector<HTMLElement>(`[data-line="${id}"]`)
    const buttons = row ? [...row.querySelectorAll<HTMLButtonElement>('button')] : []
    const want = buttons[dir < 0 ? 0 : 1]
    ;(want && !want.disabled ? want : buttons.find((b) => !b.disabled))?.focus()
  })
}

function runIt() {
  const result = judge(order.value)
  const outcome = challenge.attempt(result)
  ran.value = true
  const capped = outcome.stars.length > challenge.cap.value ? `（看过答案，这一关最多记 ${challenge.cap.value} 颗星）` : ''
  message.value = outcome.passed
    ? `结果对，达到 ${outcome.stars.length} 条星级标准。${result.next}${capped}`
    : '结果不对：看下面的「这次的问题」。没过不扣经验值，可以一直试。'
}

/** 03 第 1 节第 3 条：随时可以重置。 */
function reset() {
  order.value = [...START_ORDER]
  ran.value = false
  message.value = ''
}

const chartLabel = computed(() => `一个 wave 按现在的顺序跑：${run.value.cycles} 个周期（示意）`)
</script>

<template>
  <section class="ic" :aria-labelledby="titleId">
    <header class="ic__head">
      <span class="ic__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ic__title">重排一个 wave</strong>
      <span class="ic__tag">模拟</span>
    </header>
    <p class="ic__rules">
      还是 <code>z[i] = x[i] + y[i]</code>。一个 wave{{ WAVE_SIZE }} 独占一条 SIMD，没有别的 wave 来填空。示意的延迟：标量读 {{ LATENCY.km }} 个周期，向量读 {{ LATENCY.load }} 个周期。头两行和最后一行固定；中间八行只能换顺序，不能加、删。
    </p>

    <ol ref="list" class="ic__lines">
      <li v-for="line in lines" :key="line.instr.id" :data-line="line.instr.id" :class="{ 'is-fixed': line.slot < 0 }">
        <span class="ic__no">{{ line.at + 1 }}</span>
        <span class="ic__text">
          <code class="ic__asm">{{ asmLine(line.instr) }}</code>
          <span class="ic__note">{{ UNITS[line.instr.unit].tag }} · <RichText :text="line.instr.note" /></span>
        </span>
        <span v-if="line.slot < 0" class="ic__fixed">固定</span>
        <span v-else class="ic__moves">
          <button
            type="button"
            class="ic__move"
            :disabled="line.slot === 0"
            :aria-label="`上移第 ${line.at + 1} 行 ${line.instr.op}`"
            @click="move(line.slot, -1)"
          >↑</button>
          <button
            type="button"
            class="ic__move"
            :disabled="line.slot === order.length - 1"
            :aria-label="`下移第 ${line.at + 1} 行 ${line.instr.op}`"
            @click="move(line.slot, 1)"
          >↓</button>
        </span>
      </li>
    </ol>

    <p class="ic__preview">{{ preview }}</p>
    <IssueGantt :run="run" :program="program" :label="chartLabel" />

    <div class="ic__actions">
      <button type="button" class="ic-button is-primary" @click="runIt">运行</button>
      <button type="button" class="ic-button" @click="reset">恢复起点的顺序</button>
    </div>
    <p class="ic__status" role="status"><RichText :text="status" /></p>

    <HintLadder :challenge="challenge" />
  </section>
</template>

<style scoped>
.ic {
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

.ic__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ic__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ic__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ic__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ic__rules,
.ic__preview,
.ic__status {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.ic__status {
  color: var(--hg-ink);
}

.ic__lines {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin: 0;
  padding: 8px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.ic__lines li {
  display: grid;
  grid-template-columns: 1.6em minmax(0, 1fr) auto;
  align-items: center;
  gap: 0 10px;
  margin: 0;
  padding: 4px 6px;
  border-radius: 6px;
  color: var(--hg-code-ink);
}

.ic__lines li:not(.is-fixed):hover {
  background: color-mix(in srgb, var(--hg-code-ink) 6%, transparent);
}

.ic__no {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  text-align: right;
}

.ic__text {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.ic__asm {
  padding: 0;
  border: 0;
  border-radius: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ic__note {
  color: var(--hg-code-file);
  font-size: 12px;
}

.ic__fixed {
  color: var(--hg-code-line-number);
  font-size: 12px;
}

.ic__moves {
  display: flex;
  gap: 4px;
}

.ic__move {
  width: 32px;
  height: 32px;
  border: var(--hg-border-width) solid var(--hg-code-line-number);
  border-radius: 8px;
  background: none;
  color: var(--hg-code-ink);
  font: inherit;
  font-size: 15px;
  cursor: pointer;
}

.ic__move:not(:disabled):hover {
  border-color: var(--hg-code-highlight);
}

.ic__move:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.ic__move:focus-visible,
.ic-button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.ic__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.ic-button {
  min-height: 38px;
  padding: 0 16px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}

.ic-button.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}
</style>

<script setup lang="ts">
/**
 * 3-10 的挑战「写一份站得住的结论」（关卡自己的 scenes，不用登记组件）。
 *
 * 上面是 3-6 关 HIP 参考运行末尾那张表（evidence.data.ts 从档案读出），下面一份报告：三行各写一句结论、只做了「8 个 wave」
 * 那一版时的下一步、一条只在大矩阵上量过的负结果怎么记。每一项是一组单选（原生 radio：Tab 进组、方向键换选项），选了就
 * 写进下面的报告预览，自动存进这一关的草稿槽。点「交报告」按 challenge.ts 的 judge 判星；没过时 HintLadder 给出
 * 「现象 / 原因 / 怎么改」，没过 2 / 4 / 6 次依次解锁提示（F-12）。
 */
import { computed, onMounted, ref, useId, watch } from 'vue'
import { withBase } from 'vitepress'
import HintLadder from '@kit/HintLadder.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { useChallenge } from '@course/useChallenge.ts'
import { useProgress } from '@course/useProgress.ts'
import { data } from '../evidence.data.ts'
import { STAGE_ID, speedOf, tableById, thresholdText } from '../method.ts'
import {
  BASE_WAY, CALLS, CHALLENGE_TABLE, NEXT_STEPS, RECORD_STYLES, ROUNDS, TARGETS,
  answerReport, callText, emptyReport, evidenceText, judge, nextText, normalizeReport, recordText, reportLines, wavesSpeeds,
  type Report,
} from '../challenge.ts'

const uid = useId()
const titleId = `${uid}-title`
const progress = useProgress()
const table = tableById(data, CHALLENGE_TABLE)
const scan = stageById(table.stage)
const href = withBase(archiveHref(table.entry))
const [big, small] = table.shapes
const waves = wavesSpeeds(table)

const challenge = useChallenge({
  stage: STAGE_ID,
  id: 'report',
  hints: {
    direction: `每一行都和「${BASE_WAY}」那一行比，两个形状各比一次：慢的那一行的耗时比快的多出 ${thresholdText()} 以上才算快，差不到算分不出。`,
    location: `看第 1 行：${evidenceText(table, ROUNDS[0])}。再看只做了 8 个 wave 的那一版，哪个形状还没到目标。`,
    answer: reportLines(table, answerReport(table)).join('；'),
  },
})

const report = ref<Report>(emptyReport())
/** 交过以后再改报告，提示读者重新交（星按交的那一刻判）。 */
const submitted = ref(false)
const message = ref('')

// 草稿槽在 useChallenge 挂载时读出来，这里接着把上次的报告放回去。
onMounted(() => {
  report.value = normalizeReport(challenge.draft.value)
})

watch(report, (value) => {
  challenge.draft.value = JSON.parse(JSON.stringify(value))
  if (submitted.value) {
    submitted.value = false
    message.value = '报告改了，点「交报告」重新判星。'
  }
}, { deep: true })

const rows = table.ways.map((way, k) => ({
  way,
  base: way === BASE_WAY,
  values: table.shapes.map((_, s) => speedOf(table, s, k).toFixed(3)),
}))

const preview = computed(() => reportLines(table, report.value))
const stars = computed(() => progress.stars(STAGE_ID))
const status = computed(() => message.value || `还没交。现在已经拿到 ${stars.value} / 3 颗星。`)

function submit() {
  const result = judge(report.value, table)
  const outcome = challenge.attempt(result)
  submitted.value = true
  const capped = outcome.stars.length > challenge.cap.value ? `（看过答案，这一关最多记 ${challenge.cap.value} 颗星）` : ''
  message.value = outcome.passed
    ? `三行都判对了，达到 ${outcome.stars.length} 条星级标准。${result.next}${capped}`
    : '报告还有不对的地方：看下面的「这次的问题」。没过不扣经验值，可以一直改。'
}

/** 03 第 1 节第 3 条：随时可以重来。 */
function reset() {
  report.value = emptyReport()
  submitted.value = false
  message.value = ''
}
</script>

<template>
  <section class="rc" :aria-labelledby="titleId">
    <header class="rc__head">
      <span class="rc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rc__title">写一份站得住的结论</strong>
      <span class="rc__tag">参考机器上测的 · 网页判星</span>
    </header>
    <p class="rc__rules">
      {{ scan?.code }} 关 HIP 参考运行的末尾，同一个前缀和的 mine 拆开来比：「{{ BASE_WAY }}」那一行每个 lane 一个数、一组一个 wave，另外三行各改一样或两样都改。数是 <RichText text="$\text{copy 的耗时} / \text{这一行的耗时}$，" />越大越快。三行都和「{{ BASE_WAY }}」那一行比，门槛 {{ thresholdText() }}。
      <a :href="href">档案原文</a>
    </p>

    <table class="rc__table">
      <caption>相对 copy（参考机器上测的）</caption>
      <thead>
        <tr>
          <th scope="col">写法</th>
          <th v-for="s in table.shapes" :key="s.name" scope="col">{{ s.name }}<span class="rc__note"><RichText :text="s.note" /></span></th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in rows" :key="r.way" :class="{ 'is-base': r.base }">
          <th scope="row" translate="no">{{ r.way }}</th>
          <td v-for="(v, i) in r.values" :key="i">{{ v }}</td>
        </tr>
      </tbody>
    </table>

    <fieldset v-for="(round, i) in ROUNDS" :key="round.id" class="rc__q">
      <legend>第 {{ i + 1 }} 行：{{ round.change }}（「{{ BASE_WAY }}」→「{{ round.to }}」）</legend>
      <div class="rc__opts">
        <label v-for="c in CALLS" :key="c" class="rc__opt" :class="{ 'is-on': report.calls[round.id] === c }">
          <input v-model="report.calls[round.id]" type="radio" :name="`${uid}-${round.id}`" :value="c">
          <span>{{ callText(table, c) }}</span>
        </label>
      </div>
    </fieldset>

    <fieldset class="rc__q">
      <legend>只做了「一组派 8 个 wave」的那一版：{{ big.name }} {{ waves[0].toFixed(3) }}，{{ small.name }} {{ waves[1].toFixed(3) }}。目标是{{ big.name }} {{ TARGETS[0] }}、{{ small.name }} {{ TARGETS[1] }}（{{ scan?.code }} 关的 ★2、★3）。下一步？</legend>
      <div class="rc__opts">
        <label v-for="step in NEXT_STEPS" :key="step" class="rc__opt" :class="{ 'is-on': report.next === step }">
          <input v-model="report.next" type="radio" :name="`${uid}-next`" :value="step">
          <span>{{ nextText(table, step) }}</span>
        </label>
      </div>
    </fieldset>

    <fieldset class="rc__q">
      <legend>要是「{{ ROUNDS[0].change }}」只在{{ big.name }}上量过，台账里怎么写？</legend>
      <div class="rc__opts">
        <label v-for="style in RECORD_STYLES" :key="style" class="rc__opt" :class="{ 'is-on': report.record === style }">
          <input v-model="report.record" type="radio" :name="`${uid}-record`" :value="style">
          <span>{{ recordText(table, style) }}</span>
        </label>
      </div>
    </fieldset>

    <div class="rc__preview">
      <p class="rc__preview-title">你的报告</p>
      <ol aria-live="polite">
        <li v-for="line in preview" :key="line">{{ line }}</li>
      </ol>
    </div>

    <div class="rc__actions">
      <button type="button" class="rc-button is-primary" @click="submit">交报告</button>
      <button type="button" class="rc-button" @click="reset">清空重写</button>
    </div>
    <p class="rc__status" role="status">{{ status }}</p>

    <HintLadder :challenge="challenge" />
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、按钮同 3-1 的 IssueChallenge。 */
.rc {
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

.rc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rc__rules,
.rc__status {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.rc__rules a {
  margin-left: 4px;
  white-space: nowrap;
}

.rc__status {
  color: var(--hg-ink);
}

.rc__table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 13px;
}

.rc__table caption {
  margin-bottom: 4px;
  color: var(--hg-ink-2);
  font-size: 12px;
  text-align: left;
}

.rc__table th,
.rc__table td {
  padding: 5px 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  text-align: left;
  vertical-align: top;
}

.rc__table td {
  font-family: var(--hg-font-mono);
  text-align: right;
}

.rc__table tbody th {
  font-family: var(--hg-font-mono);
  font-weight: 600;
  overflow-wrap: anywhere;
}

.rc__table tr.is-base {
  background: var(--hg-surface-2);
}

.rc__note {
  display: block;
  color: var(--hg-ink-2);
  font-size: 11px;
  font-weight: 400;
}

.rc__q {
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.rc__q legend {
  padding: 0 4px;
  font-size: 14px;
  font-weight: 600;
  line-height: 1.5;
}

.rc__opts {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.rc__opt {
  display: flex;
  align-items: baseline;
  gap: 6px;
  padding: 5px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  font-size: 14px;
  line-height: 1.45;
  cursor: pointer;
}

.rc__opt.is-on {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-soft);
}

.rc__opt:focus-within {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.rc__opt input {
  margin: 0;
  accent-color: var(--hg-accent-ink);
}

.rc__preview {
  padding: 10px 14px;
  border-left: 3px solid var(--hg-sky-ink);
  background: var(--hg-surface-2);
}

.rc__preview-title {
  margin: 0 0 4px;
  font-size: 13px;
  font-weight: 700;
}

.rc__preview ol {
  margin: 0;
  padding-left: 1.4em;
  font-size: 14px;
  line-height: 1.6;
}

.rc__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.rc-button {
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

.rc-button.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.rc-button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

@media (max-width: 640px) {
  .rc {
    padding: 16px;
  }

  .rc__table th,
  .rc__table td {
    padding: 4px 6px;
  }
}
</style>

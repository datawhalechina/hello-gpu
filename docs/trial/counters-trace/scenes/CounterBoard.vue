<script setup lang="ts">
/**
 * 3-3 探索一：计数器核对表（关卡自己的 scenes，不用登记组件）。
 *
 * 这一关参考运行里 hg.counters(vector_add, n=n) 读到的（数据见 ../trace.ts 和 samples.json，实验档案馆有这次运行）：
 * 每个计数器每次启动的读数、它在数什么、能拿来对照的数。读者给每一行选一个核对结论（同 hg.counters 表里「核对」那一列），
 * 选了就写出该选哪个、为什么。只练判断：不计分、不存档，随时可以改选。
 * 键盘：每一行是一组单选按钮（方向键换选项，Tab 到下一行）。
 */
import { computed, reactive, useId } from 'vue'
import RichText from '@kit/RichText.vue'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { COUNTERS, COUNTER_INFO, RUN, VERDICTS, asmOf, countKind, median, referenceOf, runsAt, verdictOf, type Verdict } from '../trace.ts'

const uid = useId()
const titleId = `${uid}-title`
const REF = HARDWARE_DEVICES['rx-9070-xt'].params  // 参考运行的那张卡
const launch = RUN.launch
const inputMiB = (8 * launch.n) / 2 ** 20
const medians = Object.fromEntries(COUNTERS.map((c) => [c.counter, median(c.values)]))
// SQ_INSTS_VALU 的对照：hg.isa 数的、每个 wave 的向量运算条数（vector add 没有循环，写了几条就执行几条）
const addAsm = asmOf('vector_add')
const VALU = countKind(addAsm.rows, runsAt(addAsm.rows, 1), '向量运算').executed

/** 该选这一项的理由：读数、对照和能下的结论，一两句话。 */
function reasonFor(counter: string, answer: Verdict, info: string, spread: number, launches: number): string {
  switch (answer) {
    case 'ok':
      return '读数和按启动配置算的一样：读计数器这条路是通的。它只说明 wave 都发出去了，不说明快慢。'
    case 'off':
      return '读数和按启动配置算的不一样：先查启动配置、wave 大小是不是你以为的那样，查清以前别拿它下结论。'
    case 'zero':
      if (counter.startsWith('GL2C')) {
        return `命中和没命中都是 0，等于 L2 一次访问也没收到。a、b 一共 ${inputMiB} MiB，每个数都要经过 L2：这不可能，是没测到。`
      }
      if (counter.startsWith('FETCH') || counter === 'FetchSize') {
        return `a、b 一共 ${inputMiB} MiB，比 L2（${formatParam(REF.l2Cache)}）和 Infinity Cache（${formatParam(REF.infinityCache)}）加起来还大，至少一大半要从显存读。读数却是 0：是没测到。`
      }
      return 'kernel 跑了，这个数就不可能是 0：是没测到。'
    default: {
      const uneven = spread > 0 ? `；${launches} 次的读数也不齐，最大的比中位数多 ${Math.round(spread * 100)}%` : ''
      return `它数的是${info || '这一项'}，没有能直接算出来的数和它比${uneven}。先放着，别拿它算频率、算耗时。`
    }
  }
}

const rows = COUNTERS.map((c) => {
  const value = medians[c.counter]
  const low = Math.min(...c.values)
  const high = Math.max(...c.values)
  const info = COUNTER_INFO[c.counter] ?? ''
  const answer = verdictOf(c.counter, value, launch, medians)
  return {
    counter: c.counter, info, answer,
    reading: low === high
      ? `${value}（${c.values.length} 次启动都是这个数）`
      : `中位数 ${value}（${c.values.length} 次在 ${low} 到 ${high} 之间）`,
    reference: referenceOf(c.counter, launch, VALU) || '没有能直接算出来的数',
    answerLabel: VERDICTS.find((v) => v.value === answer)?.label ?? answer,
    why: reasonFor(c.counter, answer, info, value ? high / value - 1 : 0, c.values.length),
  }
})

const picks = reactive<Record<string, Verdict | null>>(Object.fromEntries(rows.map((r) => [r.counter, null])))

const answered = computed(() => rows.filter((r) => picks[r.counter] !== null).length)
const right = computed(() => rows.filter((r) => picks[r.counter] === r.answer).length)
const usable = rows.filter((r) => r.answer === 'ok').map((r) => r.counter)

const tally = computed(() => {
  if (answered.value < rows.length) return `已经判了 ${answered.value} / ${rows.length} 行。`
  if (right.value < rows.length) return `判对 ${right.value} / ${rows.length} 行。没判对的那几行，看下面写的理由，换一个选项。`
  return `${rows.length} 行都判对了：这次采集里，能拿来下结论的只有 ${usable.join('、') || '一个也没有'}。`
})
</script>

<template>
  <section class="cb" :aria-labelledby="titleId">
    <header class="cb__head">
      <span class="cb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="cb__title">计数器核对表：{{ RUN.kernel }}</strong>
      <span class="cb__tag">参考记录（RX 9070 XT）</span>
    </header>
    <p class="cb__meta">
      这一关的参考运行在 {{ RUN.device }}（{{ RUN.software }}，{{ RUN.date }}，功耗模式 {{ RUN.perfLevel }}）上读的，就是 Notebook 里的 <code>hg.counters(vector_add, n=n)</code>：<RichText :text="`$n = ${launch.n}$，`" />一组 {{ launch.block }} 个线程，wave{{ launch.wave }}；
      每组计数器先热身 {{ RUN.calls.warmup }} 次，再读 {{ RUN.calls.repeat }} 次。给每一行选一个核对结论。
    </p>

    <ol class="cb__rows">
      <li v-for="row in rows" :key="row.counter" class="cb__row">
        <fieldset class="cb__set">
          <legend class="cb__name"><code>{{ row.counter }}</code><span class="cb__info">{{ row.info }}</span></legend>
          <dl class="cb__facts">
            <div><dt>每次启动</dt><dd>{{ row.reading }}</dd></div>
            <div><dt>对照</dt><dd><RichText :text="row.reference" /></dd></div>
          </dl>
          <div class="cb__choices">
            <label v-for="v in VERDICTS" :key="v.value" class="cb__choice" :class="{ 'is-on': picks[row.counter] === v.value }">
              <input v-model="picks[row.counter]" type="radio" :name="`${uid}-${row.counter}`" :value="v.value">
              <span>{{ v.label }}</span>
            </label>
          </div>
          <p class="cb__verdict" aria-live="polite">
            <template v-if="picks[row.counter] === row.answer"><strong class="cb__mark is-right">✓ 对。</strong><RichText :text="row.why" /></template>
            <template v-else-if="picks[row.counter]"><strong class="cb__mark is-wrong">这一行该选「{{ row.answerLabel }}」。</strong><RichText :text="row.why" /></template>
          </p>
        </fieldset>
      </li>
    </ol>

    <p class="cb__tally" aria-live="polite">{{ tally }}</p>
  </section>
</template>

<style scoped>
.cb {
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

.cb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.cb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.cb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.cb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.cb__meta {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.cb__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.cb__row {
  margin: 0;
}

.cb__set {
  min-width: 0;
  margin: 0;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* 图例浮起来就画在框里，不压在边框上：窄屏上名字和说明折成两行也整齐。 */
.cb__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  float: left;
  gap: 2px 10px;
  width: 100%;
  padding: 0;
  font-weight: 600;
}

.cb__name code {
  overflow-wrap: anywhere;
}

.cb__info {
  color: var(--hg-ink-2);
  font-size: 14px;
  font-weight: 400;
}

.cb__facts {
  display: grid;
  clear: both;
  gap: 2px;
  margin: 0 0 8px;
  padding-top: 8px;
  font-size: 14px;
}

.cb__facts div {
  display: grid;
  grid-template-columns: 4.5em minmax(0, 1fr);
  gap: 8px;
}

.cb__facts dt {
  color: var(--hg-ink-3);
}

.cb__facts dd {
  margin: 0;
  overflow-wrap: anywhere;
}

.cb__choices {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.cb__choice {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  font-size: 14px;
  cursor: pointer;
}

.cb__choice.is-on {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.cb__choice input {
  margin: 0;
  accent-color: var(--hg-accent);
}

.cb__choice:focus-within {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.cb__verdict {
  min-height: 0;
  margin: 8px 0 0;
  font-size: 14px;
  line-height: 1.6;
}

.cb__verdict:empty {
  display: none;
}

.cb__mark {
  margin-right: 4px;
}

.cb__mark.is-right {
  color: var(--hg-accent-ink);
}

.cb__mark.is-wrong {
  color: var(--hg-amber-ink);
}

.cb__tally {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}
</style>

<script setup lang="ts">
/**
 * 2-12 探索二「失败时拿到什么」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第二段。
 *
 * 旋钮选三份各有一处毛病的源码（tools.faults：编译不过、没有边界检查、偏置没取模），再选工具交回给 Agent 什么：
 * 只有 ok、原始输出、结构化的观察。上面是这份源码（按读者的路线，毛病所在的行标出来），中间是 Agent 拿到的东西，
 * 下面按「现象 + 原因 + 怎么改」解释它够不够 Agent 找到毛病（03 第 4 节）。
 * 观察和原始输出都是参考记录（RX 9070 XT）里工具箱在真卡上跑出来的（toolbox.ts 的 FAULT_OBSERVATIONS、RAW_COMPILE）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import type { TraceRoute } from '@course/agent/trajectory.ts'
import RouteSwitch from './RouteSwitch.vue'
import { FAULT_KEYS, FAULT_LABELS, FAULT_OBSERVATIONS, FAULTS, RAW_COMPILE, faultLines, type FaultKey } from '../toolbox.ts'

type Mode = 'ok' | 'raw' | 'observation'

interface Explain {
  seen: string
  why: string
  fix: string
}

const titleId = `${useId()}-title`
const ROUTES: readonly TraceRoute[] = ['hip', 'triton']

const fault = ref<FaultKey>('compile')
const mode = ref<Mode>('raw')

const FAULT_OPTIONS = FAULT_KEYS.map((value) => ({ value, label: FAULT_LABELS[value] }))
const MODE_OPTIONS: { value: Mode; label: string }[] = [
  { value: 'ok', label: '只有 ok' },
  { value: 'raw', label: '原始输出' },
  { value: 'observation', label: '结构化的观察' },
]

/** 每条路线这份源码一行一项，毛病所在的行标出来。 */
const listings = computed(() => ROUTES.map((route) => {
  const marked = new Set(faultLines(route, fault.value))
  const lines = FAULTS[route][fault.value].replace(/\n$/, '').split('\n')
  return { route, lines: lines.map((text, i) => ({ no: i + 1, text, marked: marked.has(i + 1) })) }
}))

/** 一个键一行，同 Notebook 里 Observation 的样子；tool 写在最前面（交给 check 的）。 */
function jsonLines(o: object): string {
  const rows = Object.entries(o).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`)
  return `{\n${rows.join(',\n')}\n}`
}

const received = computed(() => ROUTES.map((route) => {
  if (mode.value === 'ok') return { route, text: '{\n  "ok": false\n}', empty: false }
  if (mode.value === 'observation') return { route, text: jsonLines({ tool: 'check', ...FAULT_OBSERVATIONS[route][fault.value] }), empty: false }
  if (fault.value === 'compile') return { route, text: RAW_COMPILE[route], empty: false }
  return { route, text: '', empty: true }
}))

const ASK_AGAIN: Explain = {
  seen: 'Agent 只读到 "ok": false。三份源码交回的都是这一项。',
  why: '它不知道停在编译还是校验，也不知道错在哪一行、哪个元素：只能把整份源码重读一遍去猜，或者乱改一处再试。',
  fix: '交回停在哪一步（stage）、为什么（reason）、在哪（行号，或者出错的形状和元素）。换成「结构化的观察」看看。',
}

const PICK_FOR_IT = '工具挑出第一条错、它在源码里的行号和那一行代码，写进观察：大模型按 token 计费，上下文有长度上限，几十行日志也容易把它带偏。'

const EXPLAIN: Record<Exclude<Mode, 'ok'>, Record<FaultKey, Explain | Record<TraceRoute, Explain>>> = {
  raw: {
    compile: {
      hip: {
        seen: '编译器的原文里有 Agent 要的行号：notebook_kernel.hip 第 5 行，写成了 erf_f。',
        why: '也夹着它用不着的：几条很长的编译命令、构建工具的日志，真卡上这一整段还打印了两遍。Agent 要的只有第 5 行那一条。',
        fix: PICK_FOR_IT,
      },
      triton: {
        seen: 'Python 的报错先指到工具箱自己的代码（agentlab.py），第二段才是候选源码的第 10 行。',
        why: '挑错了段，Agent 会以为毛病在工具箱里，去改它改不了的东西。',
        fix: PICK_FOR_IT,
      },
    },
    guard: {
      seen: '原始输出是空的：kernel 照样跑完，什么也没报。',
      why: '多出来的 72 个位置写进了输出后面的护栏。那块显存是工具箱分配的，GPU 不会报错。',
      fix: '越界写只有工具主动查才查得出来：输出前后放护栏，跑完看护栏变没变，再写进观察。',
    },
    bias: {
      seen: '原始输出是空的：kernel 照样跑完，什么也没报。',
      why: '读到的偏置是 bias 后面的 0：数照样算得出来，只是不对。',
      fix: '算错只有工具主动查才查得出来：和参考答案逐个比，写出第一个错的元素和一共错了几个。',
    },
  },
  observation: {
    compile: {
      hip: {
        seen: 'stage 是 compile，reason 是 compile_error：line 5 和 code 指到写成 erf_f 的那一行。',
        why: 'error 是编译器的第一条错：没有叫 erf_f 的函数。',
        fix: 'Agent 照 line 改那一行，换回 erff。',
      },
      triton: {
        seen: 'stage 是 compile，reason 是 syntax：line 10、column 19 指到 tl.load( 的左括号。',
        why: "error 是 Python 的原话 '(' was never closed：括号没合上。",
        fix: 'Agent 照 line 改那一行，补上右括号。',
      },
    },
    guard: {
      seen: 'stage 是 check，reason 是 out_of_bounds：3×1000 上，out 后面 72 个位置被改写。passed 是 1：1×4096 过了。',
      why: '3000 个元素凑成整组要派 3072 个位置，多出来的正好 72 个；1×4096 正好是整组，查不出来。',
      fix: 'Agent 去找写 out 的那一行，补上边界检查：HIP 是 if (i < n)，Triton 是 tl.store 的 mask。',
    },
    bias: {
      seen: 'stage 是 check，reason 是 wrong_value：3×1000 上第 1000 个元素（第 1 行第 0 列）开始不对，3000 个里错了 2000 个。',
      why: '第 0 行全对，从第 1 行起整行都错：错跟着行走，要查按行变化的下标。',
      fix: 'Agent 去看取偏置的那一行：偏置按列取，下标要对列数取模（i % cols）。',
    },
  },
}

/** 这一格的解释：只有 ok 时三份一样；编译不过的两条路线各一份。 */
const explains = computed(() => {
  if (mode.value === 'ok') return [{ route: null, ...ASK_AGAIN }]
  const entry = EXPLAIN[mode.value][fault.value]
  return 'seen' in entry ? [{ route: null, ...entry }] : ROUTES.map((route) => ({ route, ...entry[route] }))
})

const callText = computed(() => `tools.check(tools.faults["${FAULT_LABELS[fault.value]}"])`)
const receivedTitle = computed(() => MODE_OPTIONS.find((o) => o.value === mode.value)?.label ?? '')

/** 一句话：Agent 靠它找不找得到毛病。编译不过时两条路线的行号不一样，各写一句，CSS 按路线显示。 */
const VERDICT: Record<Mode, Record<FaultKey, string | Record<TraceRoute, string>>> = {
  ok: { compile: '找不到：只知道没过。', guard: '找不到：只知道没过。', bias: '找不到：只知道没过。' },
  raw: { compile: '要 Agent 自己从原文里挑出行号。', guard: '找不到：kernel 什么也没报。', bias: '找不到：kernel 什么也没报。' },
  observation: {
    compile: { hip: '找得到：第 5 行。', triton: '找得到：第 10 行。' },
    guard: '找得到方向：3×1000 上写到了 out 后面。',
    bias: '找得到方向：从第 1 行第 0 列开始错。',
  },
}

const verdict = computed(() => {
  const entry = VERDICT[mode.value][fault.value]
  return typeof entry === 'string' ? [{ route: null, text: entry }] : ROUTES.map((route) => ({ route, text: entry[route] }))
})
</script>

<template>
  <section class="fr" :aria-labelledby="titleId">
    <header class="fr__head">
      <span class="fr__eyebrow" aria-hidden="true">FAULTS</span>
      <strong :id="titleId" class="fr__title">失败时 Agent 拿到什么</strong>
      <span class="fr__tag">观察在真卡（RX 9070 XT）上跑出来</span>
    </header>
    <p class="fr__rules">
      三份源码各有一处毛病，都交给 check。换一种返回方式，看 Agent 能不能靠它找到毛病：它看不到源码旁边的标记，只读得到中间那一块。
    </p>

    <div class="fr__knobs">
      <Knob label="哪一份源码" :options="FAULT_OPTIONS" v-model="fault" />
      <Knob label="交回给 Agent" :options="MODE_OPTIONS" v-model="mode" />
    </div>

    <RouteSwitch />
    <p class="fr__call"><code translate="no">{{ callText }}</code></p>

    <div v-for="item in listings" :key="item.route" class="fr__route" :data-route="item.route">
      <ol class="fr__source" :aria-label="`${FAULT_LABELS[fault]}的源码，毛病所在的行标着「毛病」`" translate="no">
        <li v-for="line in item.lines" :key="line.no" :class="{ 'is-marked': line.marked }">
          <span class="fr__no" aria-hidden="true">{{ line.no }}</span>
          <span class="fr__code">{{ line.text }}</span>
          <span v-if="line.marked" class="fr__mark">毛病</span>
        </li>
      </ol>
    </div>

    <div class="fr__got">
      <p class="fr__got-head">Agent 拿到的：{{ receivedTitle }}</p>
      <template v-for="item in received" :key="item.route">
        <div class="fr__route" :data-route="item.route">
          <p v-if="item.empty" class="fr__empty">（空的：kernel 照样跑完，什么也没报）</p>
          <pre v-else translate="no"><code>{{ item.text }}</code></pre>
        </div>
      </template>
      <p v-if="mode === 'raw' && fault === 'compile'" class="fr__note">
        <span class="fr__inline" data-route="hip">真卡（RX 9070 XT）上 hipcc 构建扩展的原文：编译命令只留开头，路径缩短了，重复打印的那一遍去掉了。</span>
        <span class="fr__inline" data-route="triton">真卡（RX 9070 XT）上跑出来的原文，路径缩短了。</span>
      </p>
    </div>

    <p class="fr__readout" aria-live="polite">
      {{ FAULT_LABELS[fault] }} · {{ receivedTitle }}：<template v-for="v in verdict" :key="v.route ?? 'all'"><span v-if="v.route" class="fr__inline" :data-route="v.route">{{ v.text }}</span><template v-else>{{ v.text }}</template></template>
    </p>

    <template v-for="ex in explains" :key="ex.route ?? 'all'">
      <dl class="fr__explain" :class="{ fr__route: ex.route }" :data-route="ex.route ?? undefined">
        <div>
          <dt>现象</dt>
          <dd>{{ ex.seen }}</dd>
        </div>
        <div>
          <dt>原因</dt>
          <dd>{{ ex.why }}</dd>
        </div>
        <div>
          <dt>怎么改</dt>
          <dd>{{ ex.fix }}</dd>
        </div>
      </dl>
    </template>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-7 到 2-11 的场景；「现象 + 原因 + 怎么改」同 2-6 的 LaunchCheck、2-11 的 FakeWalk。 */
.fr {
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

.fr p {
  margin: 0;
}

.fr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.fr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.fr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.fr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fr__rules {
  color: var(--hg-ink-2);
  font-size: 15px;
}

.fr__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fr__call code {
  padding: 2px 8px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 14px;
  overflow-wrap: anywhere;
}

/* 按读者的路线显示：默认 HIP，属性是 triton 时反过来（同 RouteBlock）。dl 是块，其余的里面自己排 */
.fr__route[data-route='triton'],
html[data-hg-route='triton'] .fr__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .fr__route[data-route='triton'] {
  display: block;
}

html[data-hg-route='triton'] .fr__explain.fr__route[data-route='triton'] {
  display: flex;
}

/* ---------- 源码：一行一项，毛病所在的行标出来 ---------- */

.fr__source {
  margin: 0;
  padding: 8px 0;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  list-style: none;
}

.fr__source li {
  display: grid;
  grid-template-columns: 2.2em minmax(0, 1fr) auto;
  gap: 8px;
  padding: 0 10px 0 6px;
  border-left: 3px solid transparent;
}

/* 代码底色在亮暗两种主题下都是深色：标记色往代码底色里混，浅色的字照样看得清 */
.fr__source li.is-marked {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 30%, var(--hg-code-bg));
}

.fr__no {
  color: var(--hg-ink-3);
  text-align: right;
}

.fr__code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.fr__mark {
  align-self: start;
  padding: 0 6px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-error);
  color: var(--hg-surface);
  font-family: var(--hg-font-body, inherit);
  font-size: 11px;
  font-weight: 700;
}

/* ---------- Agent 拿到的 ---------- */

.fr__got {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fr__got-head {
  font-size: 14px;
  font-weight: 700;
}

/* 字号、行高写在 pre 上：行框按 pre 的行高排，只写在 code 上压不紧 */
.fr__got pre {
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

.fr__got code {
  font: inherit;
}

.fr__empty {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.fr__note {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.fr__inline[data-route='triton'],
html[data-hg-route='triton'] .fr__inline[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .fr__inline[data-route='triton'] {
  display: inline;
}

.fr__readout {
  font-size: 15px;
  font-weight: 600;
}

/* ---------- 现象 + 原因 + 怎么改 ---------- */

.fr__explain {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 12px 14px;
  border-left: 3px solid var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.fr__explain div {
  display: grid;
  grid-template-columns: 4.5em minmax(0, 1fr);
  gap: 8px;
}

.fr__explain dt {
  color: var(--hg-ink-2);
  font-size: 14px;
  font-weight: 700;
}

.fr__explain dd {
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

@media (max-width: 520px) {
  .fr {
    padding: 16px;
  }
}
</style>

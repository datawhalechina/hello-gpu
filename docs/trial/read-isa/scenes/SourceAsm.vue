<script setup lang="ts">
/**
 * 3-2 的核心交互：源码与汇编对照（关卡自己的 scenes，不用登记组件）。
 *
 * 左边是 Notebook 单元里的源码，右边是它编成的汇编（按程序顺序，数据见 ../isa.ts 和 samples.json，参考机器上编的）。
 * 点一行源码，右边高亮它编出的指令，下面一句话写出条数和类别；点一条指令，左边跳到它来自的那一行。
 * 「上色」换两种看法：按类别（同 hg.isa 的「类别」一列），按寄存器（SGPR 等全组一份的、VGPR 每个 lane 一份的、常数）。
 * Triton 版多一块「这一行在 Triton 的哪一步」：同一行在 TTIR、TTGIR、LLIR、AMDGCN 里各是什么（同 isa.stages）。
 * 键盘：源码是单选组（只有选中的一行在 Tab 顺序里，方向键换行，Home / End 跳到两端）；汇编也只有一条在 Tab
 * 顺序里，方向键挪，回车或空格选它来自的那一行。
 */
import { computed, nextTick, ref, useId, watch } from 'vue'
import RichText from '@kit/RichText.vue'
import Knob from '@kit/Knob.vue'
import {
  ARCH, KIND_INFO, KINDS, kindText, lineOf, lineSummaries, registersOf, rowsAt, sampleOf, toolOf, tokensOf,
  type Kind, type Route, type Row, type Which,
} from '../isa.ts'
import { onLaidOut } from './laidOut.ts'

const props = withDefaults(defineProps<{
  route: Route
  /** 看哪段 kernel：vector add（2-2）或 add_loop（2-6）。 */
  which?: Which
  /** 一开始选中的行：这一行里的一段文字（同 isa.line("…")）。 */
  focus?: string
  /** 一开始的上色方式。 */
  lens?: 'kind' | 'reg'
}>(), { which: 'add', focus: '', lens: 'kind' })

const uid = useId()
const titleId = `${uid}-title`
const srcId = `${uid}-src`
const asmId = `${uid}-asm`
const root = ref<HTMLElement | null>(null)
const asmList = ref<HTMLElement | null>(null)

const sample = sampleOf(props.route, props.which)
const KIND_CLASS = Object.fromEntries(KINDS.map((kind, i) => [kind, `k${i}`])) as Record<Kind, string>
const LENSES = [{ value: 'kind', label: '按类别' }, { value: 'reg', label: '按寄存器' }]
const STAGES = [
  { value: 'ttir', label: 'TTIR' }, { value: 'ttgir', label: 'TTGIR' }, { value: 'llir', label: 'LLIR' }, { value: 'amdgcn', label: 'AMDGCN' },
]

const unmapped = rowsAt(sample, 0)
/** 源码的行，加上一行「没记在哪一行上」（汇编里有这样的指令时）。 */
const lines = [
  ...lineSummaries(sample),
  ...(unmapped.length ? [{ number: 0, text: '（编译器没把它们记在哪一行上）', count: unmapped.length }] : []),
]
const firstWithRows = lines.find((l) => l.count > 0)?.number ?? 1

const line = ref(props.focus ? lineOf(sample, props.focus) : firstWithRows)
const lens = ref<'kind' | 'reg'>(props.lens)
const stage = ref<'ttir' | 'ttgir' | 'llir' | 'amdgcn'>('ttir')

const picked = computed(() => rowsAt(sample, line.value))
const pickedRows = computed<Row[]>(() => picked.value.map((i) => sample.rows[i]))
/** 汇编里在 Tab 顺序上的那一条：默认是选中这一行的第一条。 */
const cursor = ref(picked.value[0] ?? 0)

/** 选中的这一行的源码，去掉行尾的注释（HIP 的 //、Python 的 #），放在那句解读前面。 */
const sourceText = computed(() => {
  const text = lines.find((l) => l.number === line.value)?.text ?? ''
  return text.replace(/\s+(?:\/\/|#)\s.*$/, '').trim()
})
const regs = computed(() => registersOf(pickedRows.value))

const summary = computed(() => {
  const where = line.value ? `第 ${line.value} 行` : '没记在哪一行上的'
  if (!pickedRows.value.length) return `${where}没有编出指令：它的活合进了别的行，或者编译器把它算掉了。`
  return `${where}编出 ${pickedRows.value.length} 条：${kindText(pickedRows.value)}。`
})

const regText = computed(() => {
  const { scalar, vector } = regs.value
  const list = (names: string[]) => (names.length ? names.join('、') : '没有')
  return { scalar: list(scalar), vector: list(vector) }
})

const stageInfo = computed(() => {
  if (props.route !== 'triton' || !sample.stages) return null
  if (stage.value === 'amdgcn') return { items: pickedRows.value.map((r) => r.text), layouts: [] as [string, string][] }
  const found = sample.stages[String(line.value)]
  if (!found) return { items: [], layouts: [] as [string, string][] }
  return { items: found[stage.value], layouts: stage.value === 'ttgir' ? Object.entries(found.layouts) : [] }
})

const resources = [
  sample.info.wave ? `wave${sample.info.wave}` : '',
  `${sample.rows.length} 条指令`,
  sample.info.vgpr !== null ? `VGPR ${sample.info.vgpr} 个` : '',
  sample.info.sgpr !== null ? `SGPR ${sample.info.sgpr} 个` : '',
  `同时在路上的读：每个 lane 最多 ${sample.inflight} 字节`,
].filter(Boolean).join(' · ')

const kindsUsed = KINDS.filter((kind) => sample.rows.some((r) => r.kind === kind))

function rowLabel(row: Row, i: number): string {
  const from = row.line ? `来自第 ${row.line} 行` : '没记在哪一行上'
  return `第 ${i} 条，${row.kind}，${from}${row.line === line.value ? '（选中的这一行）' : ''}：${row.text}`
}

// ── 选行、挪光标 ──────────────────────────────────────────────────────────

function pickLine(number: number) {
  line.value = number
}

/** 选中的行变了：汇编的光标挪到这一行的第一条，汇编列表滚到它（只滚列表自己，不滚整页）。 */
watch(line, () => {
  const first = picked.value[0]
  if (first === undefined) return
  cursor.value = first
  nextTick(() => reveal(first, true))
})

/** 一开始选中的行可能在列表下面：列表排好版以后直接滚过去，不做动画。 */
onLaidOut(asmList, () => reveal(cursor.value, false))

function reveal(i: number, animate: boolean) {
  const list = asmList.value
  const item = list?.querySelector<HTMLElement>(`[data-row="${i}"]`)?.parentElement
  if (!list || !item) return
  const top = item.offsetTop
  if (top >= list.scrollTop && top + item.offsetHeight <= list.scrollTop + list.clientHeight) return
  const smooth = animate && !window.matchMedia('(prefers-reduced-motion: reduce)').matches
  list.scrollTo({ top: Math.max(0, top - 8), behavior: smooth ? 'smooth' : 'auto' })
}

function onLineKey(event: KeyboardEvent) {
  const at = lines.findIndex((l) => l.number === line.value)
  const last = lines.length - 1
  const to = {
    ArrowDown: Math.min(last, at + 1), ArrowRight: Math.min(last, at + 1),
    ArrowUp: Math.max(0, at - 1), ArrowLeft: Math.max(0, at - 1), Home: 0, End: last,
  }[event.key]
  if (to === undefined) return
  event.preventDefault()
  line.value = lines[to].number
  nextTick(() => root.value?.querySelector<HTMLElement>(`[data-line="${line.value}"]`)?.focus())
}

function pickRow(i: number) {
  cursor.value = i
  line.value = sample.rows[i].line
}

function onRowKey(event: KeyboardEvent) {
  const last = sample.rows.length - 1
  const to = {
    ArrowDown: Math.min(last, cursor.value + 1), ArrowUp: Math.max(0, cursor.value - 1), Home: 0, End: last,
  }[event.key]
  if (to === undefined) return
  event.preventDefault()
  cursor.value = to
  nextTick(() => asmList.value?.querySelector<HTMLElement>(`[data-row="${to}"]`)?.focus())
}
</script>

<template>
  <section ref="root" class="sa" :aria-labelledby="titleId">
    <header class="sa__head">
      <span class="sa__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sa__title">源码与汇编对照：{{ sample.title }}</strong>
      <span class="sa__tag">参考机器上编的</span>
    </header>

    <Knob label="上色" :options="LENSES" v-model="lens" />

    <div class="sa__panes" :class="`is-${lens}`">
      <div class="sa__pane">
        <p :id="srcId" class="sa__pane-title">源码：点一行</p>
        <ol class="sa__src" role="radiogroup" :aria-labelledby="srcId" @keydown="onLineKey">
          <li v-for="l in lines" :key="l.number">
            <button
              type="button"
              role="radio"
              class="sa__line"
              :class="{ 'is-on': l.number === line, 'is-empty': !l.count }"
              :aria-checked="l.number === line ? 'true' : 'false'"
              :tabindex="l.number === line ? 0 : -1"
              :data-line="l.number"
              @click="pickLine(l.number)"
            >
              <span class="sa__no">{{ l.number || '–' }}</span>
              <code class="sa__code">{{ l.text || ' ' }}</code>
              <span class="sa__count">{{ l.count ? `${l.count} 条` : '' }}</span>
            </button>
          </li>
        </ol>
      </div>

      <div class="sa__pane">
        <p :id="asmId" class="sa__pane-title">汇编：按程序顺序（# 第几条，行：来自源码第几行）</p>
        <ol ref="asmList" class="sa__asm" :aria-labelledby="asmId" @keydown="onRowKey">
          <li v-for="(row, i) in sample.rows" :key="i" :class="{ 'is-on': row.line === line }">
            <button
              type="button"
              class="sa__row"
              :tabindex="i === cursor ? 0 : -1"
              :data-row="i"
              :aria-label="rowLabel(row, i)"
              @click="pickRow(i)"
            >
              <span class="sa__idx" aria-hidden="true">{{ i }}</span>
              <span class="sa__from" aria-hidden="true">{{ row.line || '–' }}</span>
              <span class="sa__text" aria-hidden="true">
                <span class="sa__kind" :class="KIND_CLASS[row.kind]">{{ row.kind }}</span>
                <code class="sa__ins"><span v-for="(t, j) in tokensOf(row.text)" :key="j" :class="`t-${t.cls}`">{{ t.text }}</span></code>
              </span>
            </button>
          </li>
        </ol>
      </div>
    </div>

    <div class="sa__readout">
      <p class="sa__summary" aria-live="polite">
        <code v-if="sourceText" class="sa__quote">{{ sourceText }}</code>{{ summary }}
      </p>
      <p v-if="lens === 'reg'" class="sa__regs">
        <span class="sa__reg t-scalar">全组一份（SGPR、ttmp、exec、vcc）：{{ regText.scalar }}</span>
        <span class="sa__reg t-vector">每个 lane 一份（VGPR）：{{ regText.vector }}</span>
      </p>
      <ul v-else class="sa__legend" aria-label="这段汇编里的指令类别">
        <li v-for="kind in kindsUsed" :key="kind">
          <span class="sa__kind" :class="KIND_CLASS[kind]">{{ kind }}</span><RichText :text="KIND_INFO[kind].what" />
        </li>
      </ul>
    </div>

    <div v-if="stageInfo" class="sa__stages">
      <Knob label="这一行在 Triton 的哪一步" :options="STAGES" v-model="stage" />
      <ol v-if="stageInfo.items.length" class="sa__ir">
        <li v-for="(item, i) in stageInfo.items" :key="i"><code>{{ item }}</code></li>
      </ol>
      <p v-else class="sa__note">这一行在这一步里没有对应的操作。</p>
      <p v-for="[name, value] in stageInfo.layouts" :key="name" class="sa__layout">
        布局 <code>#{{ name }}</code> = <code>{{ value }}</code>
      </p>
    </div>

    <p class="sa__meta">{{ resources }}</p>
    <details class="sa__how">
      <summary>这份汇编怎么编出来的</summary>
      <p>{{ toolOf(route) }}，目标 {{ ARCH }}：<code>{{ sample.command }}</code>。在参考机器上编，和这一关参考记录里 hg.isa 用的是同一个编译器；你的编译器版本不同，指令可能不一样。</p>
    </details>
  </section>
</template>

<style scoped>
.sa {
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

.sa__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sa__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sa__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sa__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sa__panes {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 14px;
}

@media (min-width: 900px) {
  .sa__panes {
    grid-template-columns: minmax(0, 5fr) minmax(0, 6fr);
  }
}

.sa__pane {
  min-width: 0;
}

.sa__pane-title {
  margin: 0 0 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sa__src,
.sa__asm {
  margin: 0;
  padding: 6px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.sa__asm {
  position: relative;
  max-height: min(34rem, 70vh);
  overflow-y: auto;
  overscroll-behavior: contain;
}

.sa__src li,
.sa__asm li {
  margin: 0;
}

.sa__line,
.sa__row {
  display: grid;
  width: 100%;
  align-items: baseline;
  gap: 0 8px;
  margin: 0;
  padding: 3px 6px;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--hg-code-ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
}

.sa__line {
  grid-template-columns: 1.4em minmax(0, 1fr) auto;
}

.sa__row {
  grid-template-columns: 1.6em 1.4em minmax(0, 1fr);
}

.sa__line:hover,
.sa__row:hover {
  background: color-mix(in srgb, var(--hg-code-ink) 8%, transparent);
}

.sa__line:focus-visible,
.sa__row:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: -2px;
}

.sa__line.is-on,
.sa__asm li.is-on .sa__row {
  background: color-mix(in srgb, var(--hg-code-highlight) 18%, transparent);
}

.sa__line.is-on {
  box-shadow: inset 3px 0 0 var(--hg-code-highlight);
}

.sa__asm li.is-on .sa__row {
  box-shadow: inset 3px 0 0 var(--hg-code-highlight);
}

.sa__line.is-empty .sa__code {
  color: color-mix(in srgb, var(--hg-code-ink) 60%, transparent);
}

.sa__no,
.sa__idx,
.sa__from {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.sa__code,
.sa__ins {
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.sa__count {
  color: var(--hg-code-keyword);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.sa__text {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  min-width: 0;
}

.sa__ins {
  flex: 1 1 14em;
  min-width: 0;
}

.sa__kind {
  --k: var(--hg-ink-3);
  display: inline-block;
  padding: 0 6px;
  border-left: 3px solid var(--k);
  border-radius: 3px;
  background: color-mix(in srgb, var(--k) 16%, transparent);
  color: var(--hg-code-ink);
  font-size: 12px;
  white-space: nowrap;
}

.sa__legend .sa__kind {
  color: var(--hg-ink);
  margin-right: 6px;
}

.k0 { --k: var(--hg-group-2); }
.k1 { --k: var(--hg-group-4); }
.k2 { --k: var(--hg-group-0); }
.k3 { --k: var(--hg-group-3); }
.k4 { --k: var(--hg-group-1); }
.k5 { --k: var(--hg-amber); }
.k6 { --k: var(--hg-idle); }
.k7 { --k: var(--hg-group-5); }
.k8 { --k: var(--hg-ink-3); }

/* 按寄存器上色：全组一份的（标量）紫，每个 lane 一份的（向量）蓝，常数琥珀；按类别时只给助记符着色。 */
.is-reg .t-scalar {
  color: var(--hg-group-2);
}

/* 代码区外面的说明跟着亮暗切换，用同色系里能当文字的那一档。 */
.sa__reg.t-scalar {
  color: var(--hg-violet-ink);
}

.is-reg .t-vector {
  color: var(--hg-group-0);
}

.sa__reg.t-vector {
  color: var(--hg-sky-ink);
}

.is-reg .t-const {
  color: var(--hg-amber);
}

.is-reg .t-scalar,
.is-reg .t-vector {
  font-weight: 700;
}

.is-kind .t-op {
  color: var(--hg-code-keyword);
}

.sa__readout {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sa__summary {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.sa__quote {
  margin-right: 8px;
  font-size: 13px;
  font-weight: 400;
  overflow-wrap: anywhere;
}

.sa__regs {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.sa__legend {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(18em, 1fr));
  gap: 4px 16px;
  margin: 0;
  padding: 0;
  list-style: none;
  color: var(--hg-ink-2);
  font-size: 13px;
  line-height: 1.6;
}

.sa__legend li {
  margin: 0;
}

.sa__stages {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding-top: 12px;
  border-top: var(--hg-border-width) dashed var(--hg-border);
}

.sa__ir {
  margin: 0;
  padding: 8px 10px 8px 2.2em;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.sa__ir li {
  margin: 0;
  font-size: 12px;
}

.sa__ir code,
.sa__layout code {
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.sa__layout {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.sa__note,
.sa__meta {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sa__how {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sa__how summary {
  cursor: pointer;
}

.sa__how p {
  margin: 6px 0 0;
  overflow-wrap: anywhere;
}
</style>

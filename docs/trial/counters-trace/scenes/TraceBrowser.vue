<script setup lang="ts">
/**
 * 3-3 探索二：指令追踪浏览器（关卡自己的 scenes，不用登记组件）。
 *
 * 默认是这一关参考运行里 hg.thread_trace(vector_add, n=n) 的追踪（数据见 ../trace.ts 和 samples.json，实验档案馆有这次
 * 运行）。读者可以贴上自己卡上 hg.thread_trace 留下的 stats_*.csv，换成自己的数据：只在这一页的内存里读，不存、不上传。
 * 两种看法：按指令（程序顺序或周期从多到少，每条一根条：卡住、在做、空着）、按类别（同 hg.thread_trace 的「按类别」）。
 * 选中一条指令，下面写出它每个 wave 平均执行几次、周期怎么分。数的算法和 Notebook 里的 hg.thread_trace 一样
 * （trace.ts 的 summarize）。
 * 键盘：指令列表只有选中的一条在 Tab 顺序里，方向键换一条，Home / End 到两头。
 */
import { computed, nextTick, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import {
  HIP_FILE, KINDS, RUN, StatsError, TRACE, cyclesText, parseStats, percent, sourceLine, summarize,
  type Kind, type TraceRow,
} from '../trace.ts'

const uid = useId()
const titleId = `${uid}-title`
const pasteId = `${uid}-paste`
const listRef = ref<HTMLElement | null>(null)

const KIND_CLASS = Object.fromEntries(KINDS.map((kind, i) => [kind, `k${i}`])) as Record<Kind, string>
const VIEWS = [{ value: 'ins', label: '按指令' }, { value: 'kind', label: '按类别' }]
const ORDERS = [{ value: 'program', label: '程序顺序' }, { value: 'cycles', label: '周期从多到少' }]

/** 读者贴进来的数据：只在这一页的内存里，不存、不上传。 */
const mine = ref<{ name: string; rows: TraceRow[] } | null>(null)
const summary = computed(() => summarize(mine.value?.rows ?? TRACE.rows))
const view = ref<'ins' | 'kind'>('ins')
const order = ref<'program' | 'cycles'>('program')

/** 列表里的每一条，按选的顺序排：读屏念的那一句，条上三段（卡住、在做、空着）占最长那条的百分比。 */
const items = computed(() => {
  const all = summary.value.rows
  const longest = Math.max(1, ...all.map((r) => r.cycles))
  const width = (value: number) => `${(Math.max(0, value) / longest) * 100}%`
  const rows = order.value === 'program' ? all : [...all].sort((a, b) => b.cycles - a.cycles || a.index - b.index)
  return rows.map((r) => ({
    ...r,
    label: `第 ${r.index} 条，${r.kind}：${r.text}。每个 wave 执行 ${Number(r.runs.toFixed(2))} 次，${cyclesText(r.cycles)} 个周期，占 ${percent(r.share)}`,
    bar: { stall: width(r.stall), run: width(r.run), idle: width(r.idle) },
  }))
})

/** 选中的那一条：summary.rows 的下标。 */
const cursor = ref(0)
const picked = computed(() => summary.value.rows[cursor.value] ?? summary.value.rows[0])

const head = computed(() => {
  const s = summary.value
  const tail = `每个 wave 平均 ${cyclesText(s.cycles)} 个周期，其中访存 ${cyclesText(s.memory)}（${percent(s.memory / s.cycles)}）。`
  if (mine.value) return `你贴的 ${mine.value.name}：追踪到 ${s.waves} 个 wave，${tail}`
  const { n, wave } = RUN.launch
  return `${RUN.kernel}（参考运行，${RUN.device}）：追踪到 ${s.waves} 个 wave（这次启动一共 ${n / wave} 个，只追踪 SE 0 里一个 WGP 的 SIMD ${RUN.trace.simd}），${tail}`
})

/** 选中的这一条来自源码哪一行：参考运行再写出 Notebook 里 vector add 的那一行。 */
const pickedSource = computed(() => {
  const label = picked.value.line
  if (!label) return '没有对上'
  const [file, line] = label.split(':')
  const text = !mine.value && file === HIP_FILE ? sourceLine(Number(line)).trim() : ''
  return text ? `第 ${line} 行：${text}` : label
})

/** 选中的这一条在做什么，一两句；只给追踪里常见、读法有讲究的几种。 */
const pickedNote = computed(() => {
  const r = picked.value
  if (r.runs === 0) return '追踪里这条执行 0 次、0 个周期。s_delay_alu 可以和前一条一起执行、不占周期（ISA 5.8 节），这类调度提示没有单独记。'
  if (r.op.startsWith('s_endpgm')) return 'wave 结束前，硬件先隐含执行一条 s_wait_idle，等这个 wave 的读写全部做完（ISA 16.5 节）：最后那几条写什么时候做完，记在它头上。'
  if (r.kind === '等访存') return 'wave 停在这里，等前面发出去的访存回来（3-2 的访存计数器）。等的周期记在「卡住」（Stall）里。'
  if (/_store/.test(r.op)) return '发起写：发出去就往下走。写什么时候做完，记在等写的 s_wait_storecnt 或最后的 s_endpgm 上。'
  if (r.kind === '向量访存' || r.kind === '标量访存') return '发起读：发出去就往下走，不等数据回来。这里只记发出去花的周期，等数据的周期记在后面的 s_wait_*cnt 上。'
  return ''
})

// ── 键盘：方向键换一条，列表跟着滚 ─────────────────────────────────────────

function onKey(event: KeyboardEvent) {
  const list = items.value
  const at = list.findIndex((r) => r.index === cursor.value)
  const last = list.length - 1
  const to = { ArrowDown: Math.min(last, at + 1), ArrowUp: Math.max(0, at - 1), Home: 0, End: last }[event.key]
  if (to === undefined) return
  event.preventDefault()
  cursor.value = list[to].index
  nextTick(() => listRef.value?.querySelector<HTMLElement>(`[data-row="${cursor.value}"]`)?.focus())
}

/** 选中的那一条滚进列表的可见范围（只滚列表自己，不滚整页）。 */
function reveal() {
  const list = listRef.value
  const item = list?.querySelector<HTMLElement>(`[data-row="${cursor.value}"]`)?.parentElement
  if (!list || !item) return
  const top = item.offsetTop
  if (top >= list.scrollTop && top + item.offsetHeight <= list.scrollTop + list.clientHeight) return
  list.scrollTo({ top: Math.max(0, top - list.clientHeight / 3) })
}

watch([cursor, order, view], () => nextTick(reveal))

// ── 换成读者自己的数据 ──────────────────────────────────────────────────────

const pasted = ref('')
const problem = ref<{ symptom: string; reason: string; fix: string } | null>(null)

function load(text: string, name: string) {
  try {
    const rows = parseStats(text)
    if (!rows.length) throw new StatsError('表里没有指令。', '表头下面一行指令也没有。', '整段复制 stats_*.csv，别只复制第一行。')
    summarize(rows)
    mine.value = { name, rows }
    problem.value = null
    cursor.value = 0
  } catch (error) {
    problem.value = error instanceof StatsError
      ? { symptom: error.message, reason: error.reason, fix: error.fix }
      : { symptom: '读不了这份数据。', reason: `${(error as Error).message}。`, fix: '确认贴的是 stats_*.csv 的全文，再试一次。' }
  }
}

async function readFile(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) load(await file.text(), file.name)
  input.value = ''
}

function reset() {
  mine.value = null
  problem.value = null
  cursor.value = 0
}
</script>

<template>
  <section class="tb" :aria-labelledby="titleId">
    <header class="tb__head">
      <span class="tb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tb__title">指令追踪查看器</strong>
      <span class="tb__tag">{{ mine ? '你的数据' : '参考记录（RX 9070 XT）' }}</span>
    </header>
    <p class="tb__meta" aria-live="polite">{{ head }}</p>

    <div class="tb__knobs">
      <Knob label="看法" :options="VIEWS" v-model="view" />
      <Knob v-if="view === 'ins'" label="排序" :options="ORDERS" v-model="order" />
    </div>

    <template v-if="view === 'ins'">
      <p class="tb__legend" aria-hidden="true">
        <span><i class="tb__swatch is-stall" />卡住（Stall）</span>
        <span><i class="tb__swatch is-run" />在做（Latency 减去 Stall）</span>
        <span><i class="tb__swatch is-idle" />空着（Idle）</span>
      </p>
      <p class="tb__hint">横条的长度按周期最多的那一条算。往下滚，或者把排序换成「周期从多到少」，就看得见最长的那一条。</p>
      <ol ref="listRef" class="tb__list" aria-label="每条指令每个 wave 平均的周期" @keydown="onKey">
        <li v-for="r in items" :key="r.index" :class="{ 'is-on': r.index === cursor }">
          <button
            type="button"
            class="tb__row"
            :tabindex="r.index === cursor ? 0 : -1"
            :data-row="r.index"
            :aria-current="r.index === cursor ? 'true' : undefined"
            :aria-label="r.label"
            @click="cursor = r.index"
          >
            <span class="tb__idx" aria-hidden="true">{{ r.index }}</span>
            <span class="tb__ins" aria-hidden="true">
              <span class="tb__kind" :class="KIND_CLASS[r.kind]">{{ r.kind }}</span>
              <code>{{ r.text }}</code>
            </span>
            <span class="tb__num" aria-hidden="true">{{ cyclesText(r.cycles) }}</span>
            <span class="tb__bar" aria-hidden="true">
              <i class="is-stall" :style="{ width: r.bar.stall }" />
              <i class="is-run" :style="{ width: r.bar.run }" />
              <i class="is-idle" :style="{ width: r.bar.idle }" />
            </span>
          </button>
        </li>
      </ol>
      <div class="tb__detail" aria-live="polite">
        <p class="tb__pick"><code>{{ picked.text }}</code><span class="tb__kind" :class="KIND_CLASS[picked.kind]">{{ picked.kind }}</span></p>
        <p class="tb__facts">
          每个 wave 平均执行 {{ Number(picked.runs.toFixed(2)) }} 次，{{ cyclesText(picked.cycles) }} 个周期（卡住 {{ cyclesText(picked.stall) }}，在做 {{ cyclesText(picked.run) }}，空着 {{ cyclesText(picked.idle) }}），占 {{ percent(picked.share) }}。源码：{{ pickedSource }}
        </p>
        <p v-if="pickedNote" class="tb__note">{{ pickedNote }}</p>
      </div>
    </template>

    <ul v-else class="tb__kinds" aria-label="每类指令每个 wave 平均的周期">
      <li v-for="[kind, cycles] in summary.byKind" :key="kind">
        <span class="tb__kind" :class="KIND_CLASS[kind]">{{ kind }}</span>
        <span class="tb__kbar" aria-hidden="true"><i :class="KIND_CLASS[kind]" :style="{ width: `${(cycles / summary.cycles) * 100}%` }" /></span>
        <span class="tb__knum">{{ cyclesText(cycles) }} 周期 · {{ percent(cycles / summary.cycles) }}</span>
      </li>
      <li class="tb__memory">
        <span>访存（发起读写、等数据、等写完）</span>
        <span class="tb__knum">{{ cyclesText(summary.memory) }} 周期 · {{ percent(summary.memory / summary.cycles) }}</span>
      </li>
    </ul>

    <details class="tb__mine">
      <summary>换成你自己卡上的数据</summary>
      <p class="tb__how">
        在 Notebook 里运行 <code>print(add_trace.kernels["vector_add"].stats.read_text())</code>（换成你要看的那次追踪和 kernel 名），
        把打印出来的整段复制到下面；也可以直接选 <code>stats_*.csv</code> 文件。只在这一页里读，不存、不上传。
      </p>
      <label :for="pasteId" class="tb__paste-label">stats CSV 的全文</label>
      <textarea :id="pasteId" v-model="pasted" class="tb__paste" rows="4" spellcheck="false" />
      <div class="tb__actions">
        <button type="button" class="tb__btn" :disabled="!pasted.trim()" @click="load(pasted, '贴进来的数据')">读这份</button>
        <label class="tb__btn tb__file">选文件<input type="file" accept=".csv,text/csv" @change="readFile"></label>
        <button v-if="mine" type="button" class="tb__btn" @click="reset">换回参考记录</button>
      </div>
      <p v-if="problem" class="tb__error" role="alert">
        <strong>{{ problem.symptom }}</strong>{{ problem.reason }}{{ problem.fix }}
      </p>
    </details>
  </section>
</template>

<style scoped>
.tb {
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

.tb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tb__meta {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tb__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
}

.tb__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tb__hint {
  margin: -4px 0 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.tb__legend span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.tb__swatch {
  display: inline-block;
  width: 14px;
  height: 8px;
  border-radius: 2px;
}

.is-stall {
  background: var(--hg-amber);
}

.is-run {
  background: var(--hg-group-0);
}

.is-idle {
  background: var(--hg-idle);
}

.tb__list {
  max-height: 22rem;
  margin: 0;
  padding: 6px;
  overflow-y: auto;
  overscroll-behavior: contain;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.tb__list li {
  margin: 0;
}

.tb__row {
  display: grid;
  grid-template-columns: 1.8em minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 2px 8px;
  width: 100%;
  padding: 4px 6px;
  border: 0;
  border-radius: 4px;
  background: none;
  color: var(--hg-code-ink);
  font: inherit;
  text-align: left;
  cursor: pointer;
}

.tb__list li.is-on .tb__row {
  background: color-mix(in srgb, var(--hg-code-highlight) 18%, transparent);
  box-shadow: inset 3px 0 0 var(--hg-code-highlight);
}

.tb__row:focus-visible {
  outline: 2px solid var(--hg-code-highlight);
  outline-offset: -2px;
}

.tb__idx {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.tb__ins {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  min-width: 0;
}

.tb__ins code {
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.tb__num {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.tb__bar {
  display: flex;
  grid-column: 2 / -1;
  height: 6px;
  margin-top: 2px;
  overflow: hidden;
  border-radius: 3px;
}

.tb__bar i {
  display: block;
  flex: none;
  height: 100%;
}

.tb__kind {
  flex: none;
  padding: 0 6px;
  border-radius: var(--hg-radius-tag);
  background: color-mix(in srgb, var(--k) 22%, transparent);
  font-family: var(--hg-font-body);
  font-size: 11px;
  white-space: nowrap;
}

.tb__list .tb__kind {
  color: var(--hg-code-ink);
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

.tb__detail {
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tb__detail p {
  margin: 0;
  font-size: 14px;
  line-height: 1.6;
}

.tb__detail p + p {
  margin-top: 6px;
}

.tb__pick {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
  font-weight: 600;
}

.tb__pick code {
  overflow-wrap: anywhere;
}

.tb__facts {
  overflow-wrap: anywhere;
}

.tb__note {
  color: var(--hg-ink-2);
}

.tb__kinds {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tb__kinds li {
  display: grid;
  grid-template-columns: 5.5em minmax(0, 1fr);
  align-items: center;
  gap: 4px 10px;
  margin: 0;
}

.tb__kinds .tb__kind {
  justify-self: start;
  font-size: 13px;
}

.tb__kbar {
  height: 10px;
  overflow: hidden;
  border-radius: 5px;
  background: var(--hg-surface-2);
}

.tb__kbar i {
  display: block;
  height: 100%;
  background: var(--k);
}

.tb__knum {
  grid-column: 2;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tb__memory {
  padding-top: 8px;
  border-top: var(--hg-border-width) solid var(--hg-border);
  font-size: 14px;
  font-weight: 600;
}

.tb__memory span:first-child {
  grid-column: 1 / -1;
}

@media (min-width: 640px) {
  .tb__kinds li {
    grid-template-columns: 5.5em minmax(0, 1fr) 11em;
  }

  .tb__knum {
    grid-column: auto;
    text-align: right;
  }

  .tb__memory span:first-child {
    grid-column: 1 / 3;
  }
}

.tb__mine {
  padding: 10px 14px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
}

.tb__mine summary {
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}

.tb__mine summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.tb__how {
  margin: 8px 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tb__paste-label {
  display: block;
  margin-bottom: 4px;
  font-size: 13px;
}

.tb__paste {
  box-sizing: border-box;
  width: 100%;
  padding: 6px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  resize: vertical;
}

.tb__paste:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.tb__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 8px;
}

.tb__btn {
  display: inline-flex;
  align-items: center;
  padding: 5px 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}

.tb__btn:disabled {
  color: var(--hg-ink-3);
  cursor: default;
}

.tb__btn:focus-visible,
.tb__file:focus-within {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* 文件框本身藏起来（读屏和键盘还能用），外面那个 label 当按钮。 */
.tb__file input {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

.tb__error {
  margin: 8px 0 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-ink);
  font-size: 14px;
  line-height: 1.6;
}

.tb__error strong {
  margin-right: 4px;
  color: var(--hg-error-ink);
}
</style>

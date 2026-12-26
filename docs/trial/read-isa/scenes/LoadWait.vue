<script setup lang="ts">
/**
 * 3-2 探索三：等数据（关卡自己的 scenes，不用登记组件）。
 *
 * 把一段 kernel 的汇编按程序顺序走一遍（数据见 ../isa.ts 和 samples.json，参考机器上编的）：向量读一发出去就加进「在路上」的
 * 队尾，wave 接着往下发；走到 s_wait_loadcnt N，等到在路上的读只剩 N 条，先发的先回来（ISA 5.7.1 节）。
 * 走法和 hg.isa 数「同时在路上的读」是同一套（isa.ts 的 walkLoads），不跟着跳转走，循环只数一遍。
 * 一个旋钮选看哪段 kernel；滑块一条条走（键盘：方向键一条，PageUp / PageDown 一大段），两个按钮跳到上一条、
 * 下一条读或等待。
 */
import { computed, nextTick, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import {
  bytesOf, nextEvent, previousEvent, sampleOf, walkLoads, type Route, type Which,
} from '../isa.ts'
import { onLaidOut } from './laidOut.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`
const listRef = ref<HTMLElement | null>(null)

const WHICH = [{ value: 'loop', label: 'add_loop（2-6）' }, { value: 'add', label: 'vector add（2-2）' }]
const which = ref<Which>('loop')
const sample = computed(() => sampleOf(props.route, which.value))
const rows = computed(() => sample.value.rows)
const walk = computed(() => walkLoads(rows.value))

/** 走到了第几条（表里的下标）：一开始停在第一条读上。 */
const at = ref(nextEvent(rows.value, -1))
watch(which, () => {
  at.value = nextEvent(rows.value, -1)
})

const row = computed(() => rows.value[at.value])
const step = computed(() => walk.value.steps[at.value])
const queue = computed(() => step.value.queue)
const inFlight = computed(() => bytesOf(queue.value))

/** 这一条做了什么，一句话；读屏软件跟着滑块念。 */
const headline = computed(() => {
  const r = row.value
  const s = step.value
  const head = `第 ${at.value} 条 ${r.op}`
  if (s.issued) {
    return `${head}：发出去，wave 接着发下一条，不等它回来。在路上的读变成 ${queue.value.length} 条，每个 lane ${inFlight.value} 字节。`
  }
  if (s.wait) {
    const { keep, landed } = s.wait
    if (!landed.length) return `${head}：在路上的读本来就不超过 ${keep} 条，不用等。`
    return `${head}：等到在路上的读不超过 ${keep} 条。先发的 ${landed.length} 条（第 ${landed.join('、')} 条）回来了，wave 才往下发。`
  }
  if (r.kind === '向量访存') return `${head}：这是写指令，记在另一个计数器（STOREcnt）上，这里不算。`
  return `${head}（${r.kind}）：在路上的读不变。`
})

const bestText = computed(() => {
  const { bytes, loads, at: where } = walk.value.best
  if (!loads) return '这段汇编里没有向量读。'
  return `走完一遍，在路上的读最多 ${loads} 条、每个 lane ${bytes} 字节（第 ${where} 条发出以后）。hg.isa 第一段的「同时在路上的读」就是这个数。`
})

function mark(i: number): string {
  const r = rows.value[i]
  if (r.reads > 0) return `+${r.reads} B`
  if (r.keep !== null) return `等到 ≤ ${r.keep}`
  return ''
}

function jump(to: number) {
  if (to >= 0) at.value = to
}

/** 走到的那一条滚进列表的可见范围（只滚列表自己）：一开始、换一段 kernel、往前往后走，都跟着滚。 */
function reveal() {
  const list = listRef.value
  const item = list?.querySelector<HTMLElement>(`[data-step="${at.value}"]`)
  if (!list || !item) return
  const top = item.offsetTop
  if (top >= list.scrollTop && top + item.offsetHeight <= list.scrollTop + list.clientHeight) return
  list.scrollTo({ top: Math.max(0, top - list.clientHeight / 3) })
}

watch([which, at], () => nextTick(reveal))
onLaidOut(listRef, reveal)
</script>

<template>
  <section class="lw" :aria-labelledby="titleId">
    <header class="lw__head">
      <span class="lw__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="lw__title">一个 wave 在路上的读</strong>
      <span class="lw__tag">参考机器上编的</span>
    </header>

    <Knob label="看哪段 kernel" :options="WHICH" v-model="which" />

    <div class="lw__body">
      <ol ref="listRef" class="lw__list" :aria-label="`${sample.title} 的汇编，按程序顺序`">
        <li
          v-for="(r, i) in rows"
          :key="i"
          :data-step="i"
          :class="{ 'is-now': i === at, 'is-read': r.reads > 0, 'is-wait': r.keep !== null, 'is-done': i < at }"
        >
          <span class="lw__idx">{{ i }}</span>
          <code class="lw__ins">{{ r.text }}</code>
          <span class="lw__mark">{{ mark(i) }}</span>
        </li>
      </ol>

      <div class="lw__side">
        <div class="lw__queue" role="img" :aria-label="`在路上的读 ${queue.length} 条，每个 lane ${inFlight} 字节`">
          <p class="lw__queue-title">在路上的读：{{ queue.length }} 条 · 每个 lane {{ inFlight }} 字节</p>
          <div class="lw__slots">
            <span v-for="p in queue" :key="p.at" class="lw__slot" :style="{ flexGrow: p.bytes }">#{{ p.at }} · {{ p.bytes }} B</span>
            <span v-if="!queue.length" class="lw__empty">（没有）</span>
          </div>
        </div>
        <p class="lw__headline" aria-live="polite">{{ headline }}</p>
      </div>
    </div>

    <div class="lw__controls">
      <button type="button" class="lw__btn" :disabled="previousEvent(rows, at) < 0" @click="jump(previousEvent(rows, at))">上一条读或等待</button>
      <label class="lw__scrub-label" :for="`${titleId}-at`">走到第几条</label>
      <input
        :id="`${titleId}-at`"
        v-model.number="at"
        class="lw__range"
        type="range"
        min="0"
        :max="rows.length - 1"
        step="1"
        :aria-valuetext="`第 ${at} 条：${row.text}`"
      >
      <button type="button" class="lw__btn" :disabled="nextEvent(rows, at) < 0" @click="jump(nextEvent(rows, at))">下一条读或等待</button>
    </div>

    <p class="lw__summary">{{ bestText }}</p>
  </section>
</template>

<style scoped>
.lw {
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

.lw__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.lw__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.lw__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.lw__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.lw__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 14px;
}

@media (min-width: 900px) {
  .lw__body {
    grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
  }
}

.lw__list {
  position: relative;
  max-height: 20rem;
  margin: 0;
  padding: 6px;
  overflow-y: auto;
  overscroll-behavior: contain;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.lw__list li {
  display: grid;
  grid-template-columns: 1.6em minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 0 8px;
  margin: 0;
  padding: 2px 6px;
  border-radius: 4px;
  color: var(--hg-code-ink);
}

.lw__list li.is-done {
  color: color-mix(in srgb, var(--hg-code-ink) 55%, transparent);
}

.lw__list li.is-now {
  background: color-mix(in srgb, var(--hg-code-highlight) 18%, transparent);
  box-shadow: inset 3px 0 0 var(--hg-code-highlight);
  color: var(--hg-code-ink);
}

.lw__idx {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.lw__ins {
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.lw__mark {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.lw__list li.is-read .lw__mark {
  color: var(--hg-group-3);
}

.lw__list li.is-wait .lw__mark {
  color: var(--hg-amber);
}

.lw__side {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}

.lw__queue {
  padding: 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.lw__queue-title {
  margin: 0 0 8px;
  font-size: 14px;
  font-weight: 600;
}

.lw__slots {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  min-height: 2.2em;
}

.lw__slot {
  flex-basis: 4.5em;
  padding: 4px 6px;
  border-left: 3px solid var(--hg-group-3);
  border-radius: 4px;
  background: color-mix(in srgb, var(--hg-group-3) 18%, transparent);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.lw__empty {
  color: var(--hg-ink-3);
  font-size: 13px;
}

.lw__headline {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.lw__controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
}

.lw__scrub-label {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.lw__range {
  flex: 1 1 10em;
  min-width: 0;
  accent-color: var(--hg-accent);
}

.lw__range:focus-visible,
.lw__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.lw__btn {
  padding: 5px 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}

.lw__btn:disabled {
  color: var(--hg-ink-3);
  cursor: default;
}

.lw__summary {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}
</style>

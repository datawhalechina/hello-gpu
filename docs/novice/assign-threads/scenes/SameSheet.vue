<script setup lang="ts">
/**
 * 1-3 探索一「人人都做一整张」（关卡自己的 scenes，不用登记组件）。
 *
 * 1-1 的逐个相加原样写进 kernel（challenge.ts 的 LOOP_CODE，正文里这一段的上面就是这段代码），
 * 旋钮定派几个线程（2 / 4 / 8）。挂载后在 Web Worker 里跑模拟器（docs/sim/client.ts），画成一张表：
 * 一行是一个线程，一列是 c 的一格，循环走一圈算一步。每一步所有线程同时点亮同一列；走完以后，
 * 横着看每个线程都做了一整排，竖着看每一格都被算了「派出的人数」遍。
 * 谁在哪一步写了哪一格，都从模拟器的事件里读（loopRounds）。换人数、换写法都重新跑。
 * 播放：能暂停、一步一步走；离开视口就暂停；减弱动效、简洁模式直接给结果（02 第 3、4 节）。
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import ThreadBot from '@kit/ThreadBot.vue'
import { buildRequest, type Launch } from '@kit/sandbox/run.ts'
import RichText from '@kit/RichText.vue'
import { createSimClient, type SimClient } from '@sim/client.ts'
import { useProgress } from '@course/useProgress.ts'
import { LOOP_CODE, LOOP_N, LOOP_THREADS, addArgs, loopRounds, loopTotals, type LoopRound } from '../challenge.ts'

/** 一步停多久（毫秒）：够看清这一列一起亮，再看一眼下面的「× 几」。 */
const STEP_MS = 1100

const progress = useProgress()
const titleId = `${useId()}-title`
const ARGS = addArgs(LOOP_N)

const threads = ref<number>(LOOP_THREADS[LOOP_THREADS.length - 1])
const launch = computed<Launch>(() => ({ grid: 1, block: threads.value }))
const rounds = shallowRef<LoopRound[]>([])
const problem = ref('')
let client: SimClient | null = null

async function simulate() {
  if (!client) return
  const lang = progress.state.prefs.lang
  const count = threads.value
  try {
    const result = await client.run(buildRequest(LOOP_CODE[lang], lang, { ...launch.value }, ARGS))
    rounds.value = loopRounds(result, count)
    problem.value = ''
  } catch (err) {
    // 一个 client 同时只跑一次：连着换人数时，上一次以 AbortError 结束，不算出错
    if ((err as Error).name !== 'AbortError') problem.value = `演示没跑起来：${(err as Error).message}。刷新页面再试一次。`
  }
}

// ── 播放 ────────────────────────────────────────────────────────────────

/** 走到第几步：0 是还没开始，第 k 步里 i = k − 1，最后多一步看总数（end）。 */
const step = ref(0)
const playing = ref(false)
const count = computed(() => rounds.value.length)
const end = computed(() => (count.value ? count.value + 1 : 0))
const over = computed(() => end.value > 0 && step.value >= end.value)
let timer: ReturnType<typeof setTimeout> | undefined

function pause() {
  playing.value = false
  clearTimeout(timer)
}

function go(to: number) {
  pause()
  step.value = Math.min(end.value, Math.max(0, to))
}

function tick() {
  step.value++
  if (over.value) playing.value = false
  else timer = setTimeout(tick, STEP_MS)
}

function play() {
  if (!count.value) return
  const prefs = progress.state.prefs
  if (prefs.reducedMotion || prefs.plain || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return go(end.value)
  if (over.value) step.value = 0
  playing.value = true
  tick()
}

watch([threads, () => progress.state.prefs.lang], () => {
  go(0)
  rounds.value = []
  simulate()
})

const playLabel = computed(() => (playing.value ? '暂停' : over.value ? '重新播放' : step.value ? '继续' : '开工'))

// ── 表格 ────────────────────────────────────────────────────────────────

const totals = computed(() => loopTotals(rounds.value, step.value, threads.value, LOOP_N))
/** 第 t 个线程到现在写过哪几格，这一步正在写哪一格。 */
const rows = computed(() => Array.from({ length: threads.value }, (_, t) => {
  const seen = rounds.value.slice(0, step.value).map((r) => r.cells[t])
  const now = step.value && !over.value ? seen[step.value - 1] : null
  return {
    thread: t,
    cells: Array.from({ length: LOOP_N }, (_, i) => (i === now ? 'now' : seen.includes(i) ? 'done' : 'todo')),
  }
}))
/** 这一步大家写的那一列（这张工作单里人人相同）。 */
const column = computed(() => (step.value ? rounds.value[step.value - 1]?.cells[0] ?? null : null))

const CELL_TEXT = { now: '正在算', done: '算过了', todo: '还没算' } as const

const caption = computed(() => {
  if (!count.value) return '模拟器准备中……'
  if (!step.value) return `${threads.value} 个线程都拿到了工作单，都从 \`i = 0\` 开始。点「开工」。`
  if (over.value) {
    return `做完了：${threads.value} 个线程，每个都做了 ${LOOP_N} 格，一共算了 ${totals.value.total} 次。其实只要算 ${LOOP_N} 次。`
  }
  const i = column.value
  return `\`i = ${i}\`：${threads.value} 个线程同时算 \`c[${i}] = a[${i}] + b[${i}]\`，\`c[${i}]\` 被算了 ${totals.value.byCell[i ?? 0]} 遍。`
})

const root = ref<HTMLElement | null>(null)
let observer: IntersectionObserver | null = null
const onVisibility = () => {
  if (document.hidden) pause()
}

onMounted(() => {
  client = createSimClient()
  simulate()
  document.addEventListener('visibilitychange', onVisibility)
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
  client?.dispose()
})
</script>

<template>
  <section ref="root" class="ss" :aria-labelledby="titleId">
    <header class="ss__head">
      <span class="ss__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="ss__title">{{ threads }} 个线程，同一张工作单</strong>
      <span class="ss__tag">模拟</span>
    </header>

    <div class="ss__knobs">
      <Knob label="派几个线程" :options="LOOP_THREADS" unit=" 个" v-model="threads" />
    </div>

    <p v-if="problem" class="ss__problem" role="alert">{{ problem }}</p>

    <div class="ss__controls" role="group" aria-label="播放">
      <button type="button" class="ss__button is-primary" :disabled="!count" @click="playing ? pause() : play()">{{ playLabel }}</button>
      <button type="button" class="ss__button" :disabled="!step" @click="go(step - 1)">上一步</button>
      <button type="button" class="ss__button" :disabled="!count || over" @click="go(step + 1)">下一步</button>
      <button type="button" class="ss__button" :disabled="!count || over" @click="go(end)">看结果</button>
    </div>

    <p class="ss__caption" :aria-live="playing ? 'off' : 'polite'"><RichText :text="caption" /></p>

    <table class="ss__table">
      <thead>
        <tr>
          <th scope="col" class="ss__who">线程</th>
          <th v-for="i in LOOP_N" :key="i" scope="col" :class="{ 'is-now': column === i - 1 }">c[{{ i - 1 }}]</th>
          <th scope="col" class="ss__sum">做了</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in rows" :key="row.thread">
          <th scope="row" class="ss__who" :aria-label="`${row.thread} 号线程`">
            <span class="ss__bot" aria-hidden="true">{{ row.thread }}<ThreadBot :label="row.thread" :size="28" /></span>
          </th>
          <td v-for="(cell, i) in row.cells" :key="i">
            <span class="ss__cell" :class="`is-${cell}`" role="img" :aria-label="CELL_TEXT[cell]">{{ cell === 'todo' ? '' : '✓' }}</span>
          </td>
          <td class="ss__sum">{{ totals.byThread[row.thread] }} 格</td>
        </tr>
      </tbody>
      <tfoot>
        <tr>
          <th scope="row" class="ss__who">每格</th>
          <td v-for="(times, i) in totals.byCell" :key="i">
            <span class="ss__times" :class="{ 'is-dup': times > 1 }">{{ times }} 遍</span>
          </td>
          <td class="ss__sum">{{ totals.total }} 次</td>
        </tr>
      </tfoot>
    </table>

    <p class="ss__note">播放速度不代表 GPU 耗时。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「模拟」标签同 1-2 的挑战卡片（JourneyPlan）。 */
.ss {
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

.ss__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ss__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ss__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ss__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ss__knobs {
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ss__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.ss__button {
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
}

.ss__button.is-primary {
  min-width: 6.5em;
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.ss__button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.ss__button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* 留两行的高度：说明变长变短时，下面的表不上下跳。 */
.ss__caption {
  min-height: 3.2em;
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  line-height: 1.6;
}

/* 主题给正文表格加了边框、底色和横向滚动，这里全部去掉。 */
.ss__table {
  display: table;
  width: 100%;
  margin: 0;
  border-collapse: separate;
  border-spacing: 5px;
  table-layout: fixed;
}

.ss__table tr,
.ss__table th,
.ss__table td {
  padding: 0;
  border: 0;
  background: none;
  text-align: center;
  vertical-align: middle;
}

.ss__table th,
.ss__sum,
.ss__times {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
}

.ss__table thead th.is-now {
  color: var(--hg-accent-ink);
}

.ss__table .ss__who {
  width: 52px;
}

/* 机器人画得小，屏幕上的编号看不清：旁边再写一遍。 */
.ss__bot {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  color: var(--hg-ink);
  font-size: 15px;
}

.ss__bot :deep(svg) {
  flex: none;
}

.ss__table .ss__sum {
  width: 56px;
}

.ss__cell {
  display: grid;
  place-items: center;
  height: 32px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 6px;
  color: var(--hg-accent-ink);
  font-size: 14px;
  transition: background-color var(--motion-fast) var(--motion-ease-out);
}

.ss__cell.is-done {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

/* 正在算的那一列：实心，和算过的浅底分得开。 */
.ss__cell.is-now {
  border-color: var(--hg-accent-ink);
  background: var(--hg-accent-ink);
  color: var(--hg-surface);
  font-weight: 700;
}

.ss__times.is-dup {
  color: var(--hg-amber-ink);
  font-weight: 800;
}

.ss__note {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 12px;
}

.ss__problem {
  margin: 0;
  color: var(--hg-error-ink);
  font-size: 15px;
}

@media (max-width: 639px) {
  .ss {
    padding: 16px 14px;
  }

  .ss__knobs {
    padding: 12px 10px;
  }

  .ss__table {
    border-spacing: 2px 4px;
  }

  .ss__table th,
  .ss__sum,
  .ss__times {
    font-size: 11px;
    letter-spacing: -0.04em;
  }

  .ss__table .ss__who {
    width: 36px;
  }

  .ss__bot {
    gap: 1px;
    font-size: 13px;
  }

  .ss__bot :deep(svg) {
    width: 24px;
    height: auto;
  }

  .ss__table .ss__sum {
    width: 38px;
  }
}
</style>

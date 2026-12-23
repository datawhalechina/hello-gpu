<script setup lang="ts">
/**
 * 3-6 探索二、三末尾「条数和实测并排」（关卡自己的 scenes，不用登记组件）。
 *
 * 每种写法一行：编译样例（参考机器上编的）里 hg.exchanges 数的几类指令，和实测的耗时（横条按最慢的那一行画满，写比最快的
 * 慢几倍）。route、kind 选 Notebook 里的哪一张表：动手第二段的归约（HIP 版 LDS 树、__shfl_xor、DPP；Triton 版 1、2、4、8 个
 * wave），第三段的前缀和（torch.cumsum 和两种写法；Triton 版 1、4 个 wave）。耗时默认是这一关的参考记录（waves.ts 的
 * HERE）；读者可以把 Notebook 里 hg.rounds 打印的表贴进来（waves.ts 的 parseRoundsTable），画的就是自己卡上的数，名字
 * 对得上的行接着写样例里的条数。只在这一页的内存里，不存、不上传。
 */
import { computed, ref, useId } from 'vue'
import {
  HERE, HIP_SAMPLES, SCAN_ROW, TRITON_SAMPLES, TableError, countsText, parseRoundsTable, reduceMethod, stepCounts, timesText,
  type PastedRound, type Route, type Sample,
} from '../waves.ts'

const props = defineProps<{ route: Route; kind: 'reduce' | 'scan' }>()

const uid = useId()
const titleId = `${uid}-title`
const pasteId = `${uid}-paste`

/** Notebook 里这一张表的几行（名字同 Notebook）和样例；torch.cumsum 是 PyTorch 自己的写法，没有样例。 */
const KNOWN: Record<Route, Record<'reduce' | 'scan', (Sample | string)[]>> = {
  hip: {
    reduce: [HIP_SAMPLES.lds_tree, HIP_SAMPLES.wave_shfl, HIP_SAMPLES.wave_dpp],
    scan: ['torch.cumsum', HIP_SAMPLES.scan_shfl, HIP_SAMPLES.scan_dpp],
  },
  triton: {
    reduce: [TRITON_SAMPLES.sums_1, TRITON_SAMPLES.sums_2, TRITON_SAMPLES.sums_4, TRITON_SAMPLES.sums_8],
    scan: ['torch.cumsum', TRITON_SAMPLES.scan_1, TRITON_SAMPLES.scan_4],
  },
}
const known = computed(() => KNOWN[props.route][props.kind])
const nameOf = (k: Sample | string) => (typeof k === 'string' ? k : k.name)
const noteOf = (name: string) => {
  const found = known.value.find((k) => nameOf(k) === name)
  if (found === undefined) return ''
  return typeof found === 'string' ? 'PyTorch 自己的扫描，不数' : countsText(found)
}

const pasted = ref('')
const mine = ref<PastedRound[] | null>(null)
const problem = ref<{ symptom: string; reason: string; fix: string } | null>(null)

const rows = computed(() => {
  const reference = HERE[props.route].rounds[props.kind] as Record<string, number>
  const list: PastedRound[] = mine.value ?? known.value.map((k) => ({ name: nameOf(k), ms: reference[nameOf(k)] ?? null }))
  const timed = list.flatMap((r) => (r.ms === null ? [] : [r.ms]))
  const slowest = timed.length ? Math.max(...timed) : 0
  const fastest = timed.length ? Math.min(...timed) : 0
  return list.map((r) => ({
    ...r,
    note: noteOf(r.name),
    width: r.ms === null ? '0%' : `${(r.ms / slowest) * 100}%`,
    text: r.ms === null ? '没计时' : `${Number(r.ms.toPrecision(4))} ms`,
    vs: r.ms === null ? '' : r.ms === fastest ? '最快' : `慢 ${timesText(r.ms / fastest)}`,
  }))
})

const TABLE: Record<Route, Record<'reduce' | 'scan', string>> = {
  hip: { reduce: '动手第二段 rounds.add({"LDS 树": …}) 打印的表', scan: '动手第三段 rounds.add({"torch.cumsum": …}) 打印的表' },
  triton: { reduce: '动手第二段 rounds.add({f"{w} 个 wave": …}) 打印的表', scan: '动手第三段 rounds.add({"torch.cumsum": …}) 打印的表' },
}

const readout = computed(() => {
  const timed = rows.value.filter((r) => r.ms !== null) as { name: string; ms: number }[]
  const fast = timed.reduce((a, b) => (b.ms < a.ms ? b : a))
  const slow = timed.reduce((a, b) => (b.ms > a.ms ? b : a))
  const lead = mine.value ? '' : '参考机器上（这一关的参考记录）：'
  const head = timed.length > 1
    ? `${lead}最快的是 ${fast.name}（${Number(fast.ms.toPrecision(4))} ms），最慢的 ${slow.name} 是它的 ${timesText(slow.ms / fast.ms)}。`
    : `${lead}只有 ${fast.name} 一行计了时。`
  const by = (name: string) => timed.find((r) => r.name === name)
  if (props.kind === 'reduce' && props.route === 'hip' && by('LDS 树') && by('DPP')) {
    const tree = stepCounts(reduceMethod('lds').steps)
    return `${head}LDS 树每合一次要 ${tree.barrier} 次 barrier、${tree.lds} 条读写 LDS；DPP 一条也不要。快慢的先后和条数对得上吗？`
  }
  if (props.kind === 'scan' && by('torch.cumsum')) {
    return `${head}一行只有 ${SCAN_ROW[props.route]} 个数，读写显存各一次，扫的那几步只占一部分。`
  }
  return head
})

function load() {
  try {
    mine.value = parseRoundsTable(pasted.value)
    problem.value = null
  } catch (error) {
    problem.value = error instanceof TableError
      ? { symptom: error.message, reason: error.reason, fix: error.fix }
      : { symptom: '读不了这份数据。', reason: `${(error as Error).message}。`, fix: '照原样复制 hg.rounds 打印的整张表，再试一次。' }
  }
}

function reset() {
  mine.value = null
  problem.value = null
}
</script>

<template>
  <section class="rb" :aria-labelledby="titleId">
    <header class="rb__head">
      <span class="rb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rb__title">条数和实测并排</strong>
      <span class="rb__tag">{{ mine ? '你的实测' : '参考机器上编的、测的' }}</span>
    </header>
    <p class="rb__rules">每种写法一行：上面是样例里 lane 之间换数、读写 LDS、等 LDS、barrier 各写了几条（hg.exchanges 的表），下面是实测的中位数，横条按最慢的那一行画满。</p>

    <ul class="rb__rows" :aria-label="mine ? '你贴的表，每种写法一行' : '每种写法一行'">
      <li v-for="r in rows" :key="r.name" class="rb__row">
        <strong class="rb__name">{{ r.name }}</strong>
        <span v-if="r.note" class="rb__note">{{ r.note }}</span>
        <div class="rb__line">
          <span class="rb__track" aria-hidden="true"><span v-if="r.ms !== null" class="rb__fill" :style="{ width: r.width }" /></span>
          <span class="rb__num">{{ r.text }}</span>
          <span class="rb__vs">{{ r.vs }}</span>
        </div>
      </li>
    </ul>

    <p class="rb__readout" aria-live="polite">{{ readout }}</p>

    <details class="rb__mine">
      <summary>换成你自己卡上的数据</summary>
      <p class="rb__how">{{ route === 'hip' ? 'HIP' : 'Triton' }} 版 Notebook {{ TABLE[route][kind] }}：把一整张表（从「中位数 ms」那一行起）复制到下面。只在这一页里读，不存、不上传。</p>
      <label :for="pasteId" class="rb__paste-label">hg.rounds 打印的表</label>
      <textarea :id="pasteId" v-model="pasted" class="rb__paste" rows="5" spellcheck="false" />
      <div class="rb__actions">
        <button type="button" class="rb__btn" :disabled="!pasted.trim()" @click="load">读这份</button>
        <button v-if="mine" type="button" class="rb__btn" @click="reset">换回参考记录</button>
      </div>
      <p v-if="problem" class="rb__error" role="alert">
        <strong>{{ problem.symptom }}</strong>{{ problem.reason }}{{ problem.fix }}
      </p>
    </details>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-5 的场景；贴数据的那一块同 3-5 的 BankBench。 */
.rb {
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

.rb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rb__rules,
.rb__how {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.rb__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rb__row {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.rb__name {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.rb__note {
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.rb__line {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 6.5em 5.5em;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.rb__track {
  height: 10px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.rb__fill {
  display: block;
  height: 100%;
  min-width: 3px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-sky-ink);
}

.rb__num,
.rb__vs {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.rb__vs {
  color: var(--hg-ink-2);
}

.rb__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.rb__mine summary {
  cursor: pointer;
  font-size: 14px;
  font-weight: 600;
}

.rb__mine summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.rb__mine[open] {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.rb__paste-label {
  font-size: 13px;
  font-weight: 600;
}

.rb__paste {
  width: 100%;
  box-sizing: border-box;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  resize: vertical;
}

.rb__paste:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 1px;
}

.rb__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.rb__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 14px;
  cursor: pointer;
}

.rb__btn:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

.rb__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.rb__error {
  margin: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 14px;
  line-height: 1.6;
}
</style>

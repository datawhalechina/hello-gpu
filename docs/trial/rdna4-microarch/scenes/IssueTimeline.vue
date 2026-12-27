<script setup lang="ts">
/**
 * 3-1 探索二：一条 SIMD 上的发射时间线（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮（Knob）：wave 大小（32 / 64）、这条 SIMD 上住几个 wave（1 / 2 / 4 / 8）。每个 wave 跑同一段示意程序
 * （issue.ts 的 NAIVE_ORDER：每次读完马上就等），时间线（IssueGantt）一行一个 wave。滑块选一个周期（键盘：方向键
 * 一格，PageUp / PageDown 一大格），下面写清这个周期每个 wave 在干什么，程序清单里标出刚发出去的那一条。
 * 换旋钮立刻重画（03 第 1 节第 4 条）。周期数都是示意模型算的，标「模拟」。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import IssueGantt from './IssueGantt.vue'
import {
  COUNTERS, NAIVE_ORDER, UNITS, asmLine, busyPercent, passesOf, programOf, simulate, sleepCycles,
  type Cell, type WaveSize,
} from '../issue.ts'

const titleId = `${useId()}-title`
const program = programOf(NAIVE_ORDER)
const SIZES = [{ value: 32, label: 'wave32' }, { value: 64, label: 'wave64' }]
const COUNTS = [1, 2, 4, 8]

const waveSize = ref<WaveSize>(32)
const waves = ref(1)
const run = computed(() => simulate(program, { waveSize: waveSize.value, waves: waves.value }))
const cursor = ref(1)
watch(run, (r) => {
  cursor.value = Math.min(cursor.value, r.cycles)
})

function cellText(cell: Cell): string {
  if (cell.kind === 'issue') {
    const instr = program[cell.at]
    const pass = cell.passes > 1 ? `，第 ${cell.pass} 遍` : ''
    return `发 ${instr.op}（${UNITS[instr.unit].name}${pass}）`
  }
  if (cell.kind === 'sleep') return `睡着，等 ${COUNTERS[cell.counter].name} 降下来`
  if (cell.kind === 'ready') return '准备好了，没轮到'
  return '已经结束'
}

const states = computed(() => run.value.waves.map((wave, w) => ({ name: `W${w}`, text: cellText(wave.cells[cursor.value - 1]) })))

/** 选中的周期里 SIMD 发了谁的哪一条：一句话，读屏软件跟着滑块读。 */
const headline = computed(() => {
  const w = run.value.simd[cursor.value - 1]
  if (w < 0) return `第 ${cursor.value} 个周期：SIMD 闲着，没有 wave 能发。`
  const cell = run.value.waves[w].cells[cursor.value - 1]
  return `第 ${cursor.value} 个周期：SIMD 发了 W${w} 的指令，${cellText(cell)}。`
})

/** 选中的周期里发出去的那一条在程序里的位置，清单里标出来；没发是 -1。 */
const issued = computed(() => {
  const w = run.value.simd[cursor.value - 1]
  const cell = w < 0 ? null : run.value.waves[w].cells[cursor.value - 1]
  return cell?.kind === 'issue' ? { at: cell.at, wave: w } : null
})

const summary = computed(() => {
  const r = run.value
  const { slots } = r
  return {
    total: `一共 ${r.cycles} 个周期。SIMD 发了 ${r.busy} 次指令，只占 ${busyPercent(r)}% 的周期；W0 睡着等数据 ${sleepCycles(r.waves[0])} 个周期。`,
    slots: `${UNITS.valu.name} ${slots.valu} 次、${UNITS.vmem.name} ${slots.vmem} 次、${UNITS.smem.name} ${slots.smem} 次、${UNITS.flow.name} ${slots.flow} 次（wave64 的两遍算两次）。`,
  }
})

const chartLabel = computed(() => `${waves.value} 个 wave、wave${waveSize.value} 的发射时间线：${summary.value.total}`)
</script>

<template>
  <section class="it" :aria-labelledby="titleId">
    <header class="it__head">
      <span class="it__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="it__title">一条 SIMD 的发射时间线</strong>
      <span class="it__tag">模拟</span>
    </header>

    <div class="it__knobs">
      <Knob label="wave 大小" :options="SIZES" v-model="waveSize" />
      <Knob label="这条 SIMD 上的 wave" :options="COUNTS" unit="个" v-model="waves" />
    </div>

    <IssueGantt :run="run" :program="program" :cursor="cursor" :label="chartLabel" />

    <div class="it__scrub">
      <label class="it__scrub-label" :for="`${titleId}-cycle`">看第几个周期</label>
      <input
        :id="`${titleId}-cycle`"
        v-model.number="cursor"
        class="it__range"
        type="range"
        min="1"
        :max="run.cycles"
        step="1"
        :aria-valuetext="`第 ${cursor} 个周期`"
      >
    </div>
    <p class="it__headline" aria-live="polite">{{ headline }}</p>
    <ul v-if="states.length > 1" class="it__states">
      <li v-for="s in states" :key="s.name"><span class="it__wave">{{ s.name }}</span><RichText :text="s.text" /></li>
    </ul>

    <div class="it__program">
      <p class="it__program-title">每个 wave 跑的程序（示意；右边是每条指令去哪个单元，wave{{ waveSize }} 时发几遍）</p>
      <ol class="it__lines">
        <li v-for="(instr, i) in program" :key="instr.id" :class="{ 'is-now': issued?.at === i }">
          <span class="it__no">{{ i + 1 }}</span>
          <code class="it__asm">{{ asmLine(instr) }}</code>
          <span class="it__unit">{{ UNITS[instr.unit].tag }}<template v-if="passesOf(instr, waveSize)"> ×{{ passesOf(instr, waveSize) }}</template></span>
          <span class="it__note"><RichText :text="instr.note" /><template v-if="issued?.at === i">（W{{ issued.wave }} 正在发）</template></span>
        </li>
      </ol>
    </div>

    <p class="it__summary">{{ summary.total }}{{ summary.slots }}</p>
  </section>
</template>

<style scoped>
.it {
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

.it__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.it__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.it__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.it__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.it__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.it__scrub {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 12px;
}

.it__scrub-label {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.it__range {
  flex: 1 1 12em;
  min-width: 0;
  accent-color: var(--hg-accent);
}

.it__range:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.it__headline {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.it__states {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(15em, 1fr));
  gap: 2px 16px;
  margin: 0;
  padding: 0;
  list-style: none;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.it__states li {
  margin: 0;
}

.it__wave {
  display: inline-block;
  min-width: 2.4em;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
}

.it__program-title {
  margin: 0 0 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.it__lines {
  margin: 0;
  padding: 8px 10px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  list-style: none;
}

.it__lines li {
  display: grid;
  grid-template-columns: 1.6em minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 0 10px;
  margin: 0;
  padding: 2px 4px;
  border-radius: 4px;
  color: var(--hg-code-ink);
  font-size: 13px;
}

.it__lines li.is-now {
  background: color-mix(in srgb, var(--hg-code-highlight) 16%, transparent);
}

.it__no {
  color: var(--hg-code-line-number);
  font-family: var(--hg-font-mono);
  text-align: right;
}

.it__asm {
  padding: 0;
  border: 0;
  border-radius: 0;
  background: none;
  color: inherit;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.it__lines li.is-now .it__asm {
  color: var(--hg-code-highlight);
}

.it__unit {
  color: var(--hg-code-keyword);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  white-space: nowrap;
}

.it__note {
  grid-column: 2 / -1;
  color: var(--hg-code-file);
  font-size: 12px;
}

.it__summary {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}
</style>

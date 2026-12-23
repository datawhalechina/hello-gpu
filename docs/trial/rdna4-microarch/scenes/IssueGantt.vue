<script setup lang="ts">
/**
 * 发射时间线（3-1 的探索二和挑战共用，关卡自己的 scenes，不用登记组件）。
 *
 * 一行一个 wave，横轴是周期（第 1 个周期在最左边）。发了指令的周期按执行单元上色，睡着等计数器的画斜纹，
 * 准备好了却没轮到的画虚线框；颜色不单独表达意思，图例写着名字，每个周期的细节由外面的文字说清（01 第 7 节）。
 * 条块按百分比排，宽度跟着容器走，375px 下也不横向滚动。cursor 是读者选中的那个周期，画一条竖线。
 * 多个 wave 时最上面多一行「SIMD」：每个周期发的是哪类指令，空着的就是 SIMD 闲着。
 */
import { computed } from 'vue'
import { UNITS, type Instr, type IssueUnit, type Run } from '../issue.ts'

const props = defineProps<{
  run: Run
  program: readonly Instr[]
  /** 选中的周期（从 1 开始），不写就不画竖线。 */
  cursor?: number
  /** 整张图的一句话说明，读屏软件读它。 */
  label: string
}>()

type SegKind = IssueUnit | 'sleep' | 'ready'

interface Segment {
  kind: SegKind
  start: number
  length: number
}

interface Row {
  name: string
  segments: Segment[]
}

/** 相邻、同一类的格子合成一段，少画很多块。 */
function merge(kinds: readonly (SegKind | null)[]): Segment[] {
  const out: Segment[] = []
  kinds.forEach((kind, i) => {
    if (!kind) return
    const last = out[out.length - 1]
    if (last && last.kind === kind && last.start + last.length === i) last.length += 1
    else out.push({ kind, start: i, length: 1 })
  })
  return out
}

const rows = computed<Row[]>(() => {
  const { run, program } = props
  const waveRows = run.waves.map((wave, w) => ({
    name: `W${w}`,
    segments: merge(wave.cells.map((cell) => {
      if (cell.kind === 'issue') return program[cell.at].unit as IssueUnit
      return cell.kind === 'done' ? null : cell.kind
    })),
  }))
  if (run.waves.length < 2) return waveRows
  const simd = merge(run.simd.map((w, c) => {
    if (w < 0) return null
    const cell = run.waves[w].cells[c]
    return cell.kind === 'issue' ? (program[cell.at].unit as IssueUnit) : null
  }))
  return [{ name: 'SIMD', segments: simd }, ...waveRows]
})

const pct = (cycles: number) => `${(cycles / props.run.cycles) * 100}%`

/** 横轴刻度：周期少时 20 一格，多时 50 一格；离最右边的总周期数太近的不写，免得两个数叠在一起。 */
const ticks = computed(() => {
  const total = props.run.cycles
  const step = total <= 120 ? 20 : 50
  return Array.from({ length: Math.floor(total / step) }, (_, i) => (i + 1) * step).filter((t) => total - t >= step / 2)
})

const LEGEND: readonly { kind: SegKind; text: string }[] = [
  { kind: 'smem', text: UNITS.smem.name },
  { kind: 'valu', text: UNITS.valu.name },
  { kind: 'vmem', text: UNITS.vmem.name },
  { kind: 'flow', text: UNITS.flow.name },
  { kind: 'sleep', text: '睡着：等计数器' },
  { kind: 'ready', text: '准备好了，没轮到' },
]

const legend = computed(() => {
  const seen = new Set(rows.value.flatMap((r) => r.segments.map((s) => s.kind)))
  return LEGEND.filter((item) => seen.has(item.kind))
})
</script>

<template>
  <figure class="ig">
    <div class="ig__chart" role="img" :aria-label="label">
      <div v-for="row in rows" :key="row.name" class="ig__row">
        <span class="ig__name" :class="{ 'is-simd': row.name === 'SIMD' }">{{ row.name }}</span>
        <span class="ig__track">
          <span
            v-for="seg in row.segments"
            :key="seg.start"
            class="ig__seg"
            :class="`is-${seg.kind}`"
            :style="{ left: pct(seg.start), width: pct(seg.length) }"
          />
          <span v-if="cursor" class="ig__cursor" :style="{ left: pct(cursor - 0.5) }" />
        </span>
      </div>
      <div class="ig__row ig__axis" aria-hidden="true">
        <span class="ig__name">周期</span>
        <span class="ig__track">
          <span class="ig__tick is-start">1</span>
          <span v-for="t in ticks" :key="t" class="ig__tick" :style="{ left: pct(t - 0.5) }">{{ t }}</span>
          <span class="ig__tick is-end">{{ run.cycles }}</span>
        </span>
      </div>
    </div>
    <figcaption class="ig__legend">
      <span v-for="item in legend" :key="item.kind" class="ig__key">
        <span class="ig__swatch" :class="`is-${item.kind}`" aria-hidden="true" />{{ item.text }}
      </span>
    </figcaption>
  </figure>
</template>

<style scoped>
.ig {
  margin: 0;
}

.ig__chart {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.ig__row {
  display: grid;
  grid-template-columns: 3.4em minmax(0, 1fr);
  align-items: center;
  gap: 8px;
}

.ig__name {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.ig__name.is-simd {
  color: var(--hg-accent-ink);
  font-weight: 700;
}

.ig__track {
  position: relative;
  height: 18px;
  border-radius: 4px;
  background: var(--hg-surface-2);
  overflow: hidden;
}

.ig__seg {
  position: absolute;
  top: 2px;
  bottom: 2px;
  min-width: 2px;
  border-radius: 2px;
}

/* 执行单元的颜色只在这张图里用，图例写着名字。 */
.is-valu {
  background: var(--hg-accent);
}

.is-vmem {
  background: var(--hg-ink-2);
}

.is-smem,
.is-salu {
  background: var(--hg-violet);
}

.is-flow {
  background: var(--hg-ink-3);
}

.is-sleep {
  background: repeating-linear-gradient(135deg, var(--hg-idle) 0 2px, transparent 2px 6px);
}

.is-ready {
  border: var(--hg-border-width) dashed var(--hg-ink-3);
  background: transparent;
}

.ig__cursor {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  margin-left: -1px;
  background: var(--hg-ink);
}

.ig__axis .ig__track {
  height: 16px;
  background: none;
  overflow: visible;
}

.ig__tick {
  position: absolute;
  top: 0;
  transform: translateX(-50%);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  white-space: nowrap;
}

.ig__tick.is-start {
  left: 0;
  transform: none;
}

.ig__tick.is-end {
  right: 0;
  transform: none;
}

.ig__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin-top: 10px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.ig__key {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.ig__swatch {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 2px;
}
</style>

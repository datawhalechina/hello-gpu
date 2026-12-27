<script setup lang="ts">
/**
 * 副本「行求和与列求和」题目里的小表（副本自己的 scenes，不用登记组件；按 sums.ts 算，不跑模拟器）。
 *
 * 4 行 16 列的表，每格写着它在一维数组里是第几格。两个旋钮选「求行和还是列和」「一组管一个和还是一个线程管一个和」，
 * 步进器选第几步：描出第一队 4 个线程这一步同时读的 4 格（格里写着是哪个线程读的），读过的格子铺浅底。
 * 下面一句话写这 4 格在一维数组里挨不挨着，隔着几格；读完要不要在组里合。状态不只靠颜色：格里写线程号，句子里写下标。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { plainText } from '@course/richText.ts'
import {
  COLS, DIRECTIONS, LANES, NOTEBOOK_COLS, NOTEBOOK_ROW_BYTES, OWNERS, ROWS, gapOf, lengthOf, needsCombine, stepsOf,
  waveReads, type Direction, type Owner,
} from '../sums.ts'

const titleId = `${useId()}-title`
const direction = ref<Direction>('row')
const owner = ref<Owner>('thread')
const step = ref(1)

const steps = computed(() => stepsOf(direction.value, owner.value))
// 换排法时从第 1 步看起。
watch([direction, owner], () => { step.value = 1 })

const reads = computed(() => waveReads(direction.value, owner.value, step.value - 1))
/** 前面几步已经读过的格：下标 → 哪个线程读的。 */
const done = computed(() => {
  const seen = new Map<number, number>()
  for (let s = 0; s < step.value - 1; s++) {
    for (const r of waveReads(direction.value, owner.value, s)) seen.set(r.index, r.lane)
  }
  return seen
})
const now = computed(() => new Map(reads.value.map((r) => [r.index, r.lane])))

const cells = computed(() => Array.from({ length: ROWS * COLS }, (_, index) => ({
  index,
  lane: now.value.get(index) ?? null,
  done: done.value.has(index),
})))

const gap = computed(() => gapOf(reads.value))
const directionText = computed(() => (direction.value === 'row' ? '行' : '列'))

/** 谁管哪个和：一句话。 */
const ownerText = computed(() => {
  const what = directionText.value
  return owner.value === 'group'
    ? `第 0 组管第 0 ${what}的和，组里的线程分着读这一${what}`
    : `线程 \`t\` 管第 \`t\` ${what}的和，自己读完这一${what}`
})

const readout = computed(() => {
  const list = reads.value.map((r) => `x[${r.index}]`).join('、')
  const where = gap.value <= 1
    ? '在一维数组里挨着'
    : `在一维数组里隔着 ${gap.value} 格，正好一整行`
  const finish = needsCombine(owner.value)
    ? `读完要 ${steps.value} 步，最后组里再把 ${LANES} 份合起来。`
    : `每个线程读完自己那一${directionText.value}就是答案，不用合；一共 ${steps.value} 步。`
  return `${ownerText.value}。第 ${step.value} 步，${LANES} 个线程读 ${list}，${where}。${finish}`
})

const gridLabel = computed(() => `${ROWS} 行 ${COLS} 列的表，按行存。${readout.value}`)
</script>

<template>
  <section class="wr" :aria-labelledby="titleId">
    <header class="wr__head">
      <span class="wr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="wr__title">一队线程同时读的 4 个数</strong>
      <span class="wr__tag">示意</span>
    </header>
    <p class="wr__rules">表按行存：第 <code>r</code> 行第 <code>c</code> 列是第 <RichText :text="`$r \\times ${COLS} + c$`" /> 格，格里写的就是这个编号。切换「求什么」和「谁管一个和」，看一队 {{ LANES }} 个线程同一步读的格子挨不挨着。</p>

    <div class="wr__knobs">
      <Knob label="求什么" :options="DIRECTIONS" v-model="direction" />
      <Knob label="谁管一个和" :options="OWNERS" v-model="owner" />
      <Knob label="第几步" :min="1" :max="steps" unit="步" v-model="step" />
    </div>

    <div class="wr__grid" :style="{ '--cols': COLS }" role="img" :aria-label="plainText(gridLabel)">
      <span
        v-for="cell in cells"
        :key="cell.index"
        class="wr__cell"
        :class="{ 'is-now': cell.lane !== null, 'is-done': cell.done && cell.lane === null }"
        aria-hidden="true"
      >
        <span class="wr__index">{{ cell.index }}</span>
        <span v-if="cell.lane !== null" class="wr__lane">t{{ cell.lane }}</span>
      </span>
    </div>

    <p class="wr__readout" :class="gap <= 1 ? 'is-good' : 'is-bad'" aria-live="polite">
      <span class="wr__verdict">{{ gap <= 1 ? '挨着' : `隔 ${gap} 格` }}</span>
      <RichText :text="readout" />
    </p>

    <p class="wr__note">示意：一队 {{ LANES }} 个线程，真卡上一队 32 或 64 个；这张表一行 {{ COLS }} 个数。Notebook 里的表一行 {{ NOTEBOOK_COLS }} 个数，顺着一列读时，相邻两个数隔着一整行，{{ NOTEBOOK_ROW_BYTES / 1024 }} KiB。一个和要加的数：行和 {{ lengthOf('row') }} 个，列和 {{ lengthOf('col') }} 个。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同矩阵转置的对比（TransposeCompare）。 */
.wr {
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

.wr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.wr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.wr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.wr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.wr__rules,
.wr__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.wr__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
}

.wr__grid {
  display: grid;
  grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
  gap: 3px;
  max-width: 640px;
}

.wr__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 0;
  height: 40px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 5px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  line-height: 1.1;
}

.wr__index {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.wr__cell.is-done {
  border-style: dashed;
  background: var(--hg-surface-2);
}

.wr__cell.is-now {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.wr__cell.is-now .wr__index {
  color: var(--hg-ink);
  font-weight: 700;
}

.wr__lane {
  color: var(--hg-accent-ink);
  font-size: 11px;
  font-weight: 700;
}

.wr__readout {
  margin: 0;
  padding: 10px 14px;
  border-left: 4px solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.wr__readout.is-good {
  border-left-color: var(--hg-accent);
}

.wr__readout.is-bad {
  border-left-color: var(--hg-error);
}

.wr__verdict {
  margin-right: 6px;
  font-weight: 700;
}

@media (max-width: 639px) {
  .wr {
    padding: 14px 12px;
  }

  .wr__grid {
    gap: 2px;
  }

  .wr__cell {
    height: 34px;
    border-radius: 3px;
  }

  .wr__index {
    font-size: 9px;
  }

  .wr__lane {
    font-size: 9px;
  }
}
</style>

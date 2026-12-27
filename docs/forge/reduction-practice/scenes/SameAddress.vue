<script setup lang="ts">
/**
 * 2-8 探索一「抢同一个地址」（关卡自己的 scenes，不用登记组件）：8 个线程把自己的数加到同一个 out[0]。
 * 旋钮选写法：普通加 out[0] += x[i]（读、加、写回三步，大家同时写，只留下一个），或原子加 atomicAdd（读、加、写一次做完，
 * 同一个地址上一次只做一个，排队）；步进器一步一步走。每个线程一格，写着它的数和这一步的状态；被盖掉的带 ✗，
 * 加上了的带 ✓（不只靠颜色）。数在 reduction.ts（queueFrames）。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { countText, powerText } from '../../roofline/roofline.ts'
import { ADD_MODES, N, N_EXPONENT, QUEUE_X, queueFrames, sumOf, type AddMode, type QueueLane } from '../reduction.ts'

const titleId = `${useId()}-title`
const TOTAL = sumOf(QUEUE_X)
const COUNT = QUEUE_X.length
const XS = QUEUE_X.join('、')
const BIG = powerText(N_EXPONENT)
const BIG_COUNT = countText(N)

const OPTIONS = ADD_MODES.map((m) => ({ value: m.key, label: m.code }))
// 默认是能跑但不对的普通加（03 第 1 节「能跑但不好」）。
const mode = ref<AddMode>('plain')
const step = ref(0)

const frames = computed(() => queueFrames(mode.value))
const last = computed(() => frames.value.length - 1)
// 换写法时步数留在原处，超出新写法的步数就停在最后一步。
watch(last, (max) => {
  if (step.value > max) step.value = max
})
const frame = computed(() => frames.value[Math.min(step.value, last.value)])
const done = computed(() => step.value >= last.value)
const wrong = computed(() => done.value && frame.value.out !== TOTAL)

function laneText(lane: QueueLane): string {
  switch (lane.state) {
    case 'wait': return mode.value === 'atomic' ? `排第 ${lane.i + 1} 个` : '还没动'
    case 'read': return `读到 ${lane.v}`
    case 'added': return `手里 ${lane.v}`
    case 'kept': return `写回 ${lane.v} ✓ 留下`
    case 'lost': return `写回 ${lane.v} ✗ 被盖掉`
    case 'done': return `+${lane.x} ✓ 加上了`
  }
}

function laneLabel(lane: QueueLane): string {
  return `线程 ${lane.i}，x = ${lane.x}：${laneText(lane)}`
}

const readout = computed(() => {
  const k = Math.min(step.value, last.value)
  if (mode.value === 'plain') {
    if (k === 0) return `${COUNT} 个线程同时执行 \`out[0] += x[i]\`。这一行分三步：读 \`out[0]\`，加上 \`x[i]\`，写回去。按 → 走一步。`
    if (k === 1) return `第 1 步：${COUNT} 个线程同时读 \`out[0]\`，读到的都是 0。`
    if (k === 2) return '第 2 步：各加各的，手里是 `0 + x[i]`。谁也没看到别人的数。'
    return `第 3 步：${COUNT} 个线程一起写回同一个地址，只留下一个。\`out[0]\` 是 ${frame.value.out}，应该是 ${TOTAL}。`
  }
  if (k === 0) return `${COUNT} 个原子加排成一队。原子加把读、加、写一次做完，同一个地址上一次只做一个。按 → 走一步。`
  if (k < last.value) return `第 ${k} 步：线程 ${k - 1} 把 ${QUEUE_X[k - 1]} 加上去，\`out[0]\` 是 ${frame.value.out}。后面还有 ${COUNT - k} 个在排队。`
  return `第 ${k} 步：最后一个加完，\`out[0]\` 是 ${TOTAL}，一个数都没丢。${COUNT} 个数排了 ${COUNT} 步：原子加有几次，就排几步。`
})

const verdict = computed(() => {
  if (!done.value) return null
  if (wrong.value) {
    return {
      ok: false,
      text: `现象：和是 ${frame.value.out}，不是 ${TOTAL}，丢了 ${COUNT - 1} 个数。原因：大家都先读到 0，再各写各的，后写的盖掉先写的。怎么改：换成原子加。`,
    }
  }
  return {
    ok: true,
    text: `和对了，代价是排队。Notebook 里有 ${BIG} 个数：源码里有 ${BIG_COUNT}次原子加，都排在 \`out[0]\` 上。`,
  }
})
</script>

<template>
  <section class="sa" :aria-labelledby="titleId">
    <header class="sa__head">
      <span class="sa__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sa__title">{{ COUNT }} 个线程加到同一个 <code>out[0]</code></strong>
      <span class="sa__tag">示意</span>
    </header>
    <p class="sa__rules">
      <code>x</code> 是 {{ XS }}，和是 {{ TOTAL }}。{{ COUNT }} 个线程各拿一个数，都加到 <code>out[0]</code> 上；<code>out[0]</code> 从 0 开始。
    </p>

    <div class="sa__knobs">
      <Knob label="写法" :options="OPTIONS" v-model="mode" />
      <Knob label="走到第几步" mode="step" :min="0" :max="last" unit="步" v-model="step" />
    </div>

    <div class="sa__stage">
      <p class="sa__out" :class="{ 'is-wrong': wrong, 'is-right': done && !wrong }">
        <code translate="no">out[0]</code>
        <b>{{ frame.out }}</b>
        <span>应该是 {{ TOTAL }}</span>
      </p>
      <ol class="sa__lanes" :aria-label="`${COUNT} 个线程这一步的样子`">
        <li
          v-for="lane in frame.lanes"
          :key="lane.i"
          class="sa__lane"
          :class="`is-${lane.state}`"
          :aria-label="laneLabel(lane)"
        >
          <span class="sa__who">线程 {{ lane.i }}</span>
          <span class="sa__x"><RichText :text="`$x = ${lane.x}$`" /></span>
          <span class="sa__state">{{ laneText(lane) }}</span>
        </li>
      </ol>
    </div>

    <p class="sa__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p v-if="verdict" class="sa__verdict" :class="verdict.ok ? 'is-ok' : 'is-wrong'"><RichText :text="verdict.text" /></p>
    <p class="sa__note">
      示意：普通加最后留下谁的数不一定，这里画成最后一个；原子加谁先谁后也不一定，这里按线程号排。一步只表示先后，不是真卡上的时间。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 的场景。 */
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

.sa__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.sa__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- out[0] 和 8 个线程 ---------- */

.sa__stage {
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 12px;
}

.sa__out {
  display: flex;
  flex: 0 0 auto;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 2px;
  min-width: 112px;
  margin: 0;
  padding: 10px 14px;
  border: 2px solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-family: var(--hg-font-mono);
}

.sa__out code {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sa__out b {
  font-size: 28px;
  line-height: 1.1;
}

.sa__out span {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-body);
  font-size: 12px;
}

.sa__out.is-wrong {
  border-color: var(--hg-error);
  border-style: dashed;
}

.sa__out.is-wrong b {
  color: var(--hg-error-ink);
}

.sa__out.is-right {
  border-color: var(--hg-accent);
}

.sa__out.is-right b {
  color: var(--hg-accent-ink);
}

.sa__lanes {
  display: grid;
  flex: 1 1 320px;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 6px;
  min-width: 0;
  margin: 0;
  padding: 0;
  list-style: none;
}

.sa__lane {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
  margin: 0;
  padding: 6px 8px;
  border: 2px solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  font-size: 13px;
  line-height: 1.35;
}

.sa__who {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.sa__x {
  font-family: var(--hg-font-mono);
  font-weight: 700;
}

.sa__state {
  color: var(--hg-ink-2);
  overflow-wrap: anywhere;
}

.sa__lane.is-read,
.sa__lane.is-added {
  background: var(--hg-group-1-soft);
}

.sa__lane.is-kept,
.sa__lane.is-done {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.sa__lane.is-lost {
  border: 2px dashed var(--hg-error);
  background: var(--hg-error-soft);
}

.sa__lane.is-lost .sa__state {
  color: var(--hg-error-ink);
}

.sa__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

.sa__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.sa__verdict.is-wrong {
  color: var(--hg-error-ink);
}

.sa__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .sa {
    padding: 16px;
  }

  .sa__out {
    flex: 1 1 100%;
    flex-direction: row;
    gap: 10px;
  }

  .sa__lanes {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>

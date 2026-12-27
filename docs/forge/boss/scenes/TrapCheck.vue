<script setup lang="ts">
/**
 * 铸造城 Boss 探索二「评分标准查得出什么」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第二段的
 * task.check(task.trap)。
 *
 * 每个算子一个常见的错（boss.py 的 task.trap，用 PyTorch 写），交给同一套校验：旋钮一选算子（v-model，整页共用），
 * 旋钮二选核对的范围：只核对计时用的 16384×4096（能跑但不好的默认值），或者评分标准的七种形状。每种形状一行：过没过、
 * 几个元素不对、为什么。数照参考记录（RX 9070 XT）里打印的（boss.ts 的 TRAP_RUNS）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { OP_OPTIONS, SCOPE_DEFAULT, SCOPE_OPTIONS, TIMING_SHAPE, TRAP_RUNS, shapeReason, trapShapes, type CheckScope, type OpName } from '../boss.ts'

const props = defineProps<{ modelValue: OpName }>()
const emit = defineEmits<{ 'update:modelValue': [value: OpName] }>()
const op = computed({ get: () => props.modelValue, set: (value: OpName) => emit('update:modelValue', value) })

const titleId = `${useId()}-title`
const scope = ref<CheckScope>(SCOPE_DEFAULT)

const trap = computed(() => TRAP_RUNS[op.value])
const shapes = computed(() => trapShapes(op.value, scope.value).map((run) => ({ ...run, reason: shapeReason(run) })))
const passed = computed(() => shapes.value.filter((run) => run.passed).length)
const caught = computed(() => passed.value < shapes.value.length)

const summary = computed(() => {
  const total = shapes.value.length
  const score = `（${passed.value}/${total}）`
  if (!caught.value) return `漏过去了：${TIMING_SHAPE} 上它算得对${score}，接下来就会被计时、拿去和 torch 比。`
  const where = scope.value === 'seven' ? `七种形状里 ${total - passed.value} 种没过` : `${TIMING_SHAPE} 上就没过`
  return `查出来了：${where}${score}。没过校验的版本，task.compare 不给它计时。`
})

const readout = computed(() => {
  const seven = scope.value === 'seven'
  switch (op.value) {
    case 'bias_gelu':
      return seven
        ? 'tanh 近似和 erf 每个数只差一点，最大 $4.7 \\times 10^{-4}$，可 FP32 的默认误差是 $10^{-5}$ 上下：七种形状里大半的数都超了。'
        : 'tanh 近似公式每个数都差一点，计时那一种形状就查得出来：这个错不挑形状。'
    case 'softmax':
      return seven
        ? '每三行一轮，第一行整体加 1000、第三行减 1000（同 2-9），每种形状至少有一行加了 1000：不先减最大值，指数上溢、下溢，算出 nan。只有不加不减的那几行是对的。'
        : '计时的数据也是每三行整行加减 1000，照公式直接算，三行里有两行是 nan：这一种形状就查得出来。'
    case 'rms_norm':
      return seven
        ? '列数写死成 4096，七种形状里只有 64×4096 正好 4096 列：别的都除错了数。6×4095 差得最少，也有八成的数超出误差。'
        : `计时用的 ${TIMING_SHAPE} 正好 4096 列，写死的 4096 碰巧对：只在这一种形状上核对，这个错就漏过去了（2-13）。`
  }
  return ''
})
</script>

<template>
  <section class="fb" :aria-labelledby="titleId">
    <header class="fb__head">
      <span class="fb__eyebrow" aria-hidden="true">CHECK</span>
      <strong :id="titleId" class="fb__title">评分标准：常见的错，查得出来吗</strong>
      <span class="fb__tag">参考记录（RX 9070 XT）</span>
    </header>
    <p class="fb__rules">
      同 Notebook 的 <code translate="no">task.check(task.trap)</code>：每种形状换两组随机数各比一次，FP32 的默认误差，输出前后留护栏。两条路线、你和 Agent 都用这一套。
    </p>

    <div class="fb__knobs">
      <Knob label="算子" code="OP" :options="OP_OPTIONS" v-model="op" />
      <Knob label="核对哪些形状" :options="SCOPE_OPTIONS" v-model="scope" />
    </div>

    <div class="tc__trap">
      <p class="tc__label">常见的错（task.trap）：<RichText :text="trap.note" /></p>
      <code class="tc__code" translate="no">{{ trap.code }}</code>
    </div>

    <ul class="tc__shapes">
      <li v-for="run in shapes" :key="run.shape" class="tc__shape" :class="run.passed ? 'is-pass' : 'is-fail'">
        <span class="fb__state">{{ run.passed ? '✓' : '✗' }}</span>
        <strong class="tc__shape-name" translate="no">{{ run.shape }}</strong>
        <span class="tc__reason"><RichText :text="run.reason" /></span>
      </li>
    </ul>

    <p class="fb__verdict" aria-live="polite">{{ summary }}</p>
    <p class="fb__readout"><RichText :text="readout" /></p>
    <p class="fb__note">
      数照参考记录（RX 9070 XT）里 <code translate="no">task.check(task.trap)</code> 打印的，两条路线一样；只核对 {{ TIMING_SHAPE }} 那一种来自参考记录末尾附的单元。没有 GPU 的机器上算出来的不对的个数差几个，过没过一样。
    </p>
  </section>
</template>

<style scoped src="./scene.css"></style>

<style scoped>
.tc__trap {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tc__label {
  margin: 0;
  font-size: 14px;
}

.tc__code {
  display: block;
  padding: 6px 10px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.tc__shapes {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tc__shape {
  display: grid;
  grid-template-columns: 1.4em minmax(5.5em, auto) minmax(0, 1fr);
  align-items: baseline;
  gap: 4px 10px;
  margin: 0;
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
}

.tc__shape-name {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__reason {
  min-width: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .tc__shape {
    grid-template-columns: 1.4em minmax(0, 1fr);
  }

  .tc__reason {
    grid-column: 2;
  }
}
</style>

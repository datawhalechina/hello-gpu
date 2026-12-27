<script setup lang="ts">
/**
 * 2-9 探索三「少读一遍：在线算法」（关卡自己的 scenes，不用登记组件）：一个线程边读边记 m 和 s，同 Notebook 的 online。
 * 旋钮一换这一串数的顺序（原样、从小到大、从大到小），步进器一次读一个数。上面是这一串数（读过的、正在读的、还没读的，
 * 格子里写着状态，不只靠颜色），中间是 m、s 和这一步的算式：最大值变了，旧的 s 先乘 e^(m − m′) 换到新基准。
 * 读完以后和两遍的算法（先求 m，再求 Σ e^(x − m)）比。按双精度算（示意），数在 softmax.ts（onlineSteps、twoPass）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { ONLINE_ORDERS, ONLINE_ROW, onlineSteps, orderedRow, twoPass, valueTex, valueText, type OnlineOrder } from '../softmax.ts'

const titleId = `${useId()}-title`
const COUNT = ONLINE_ROW.length
const OPTIONS = ONLINE_ORDERS.map((o) => ({ value: o.key, label: o.label }))

const order = ref<OnlineOrder>('given')
const step = ref(0)

const row = computed(() => orderedRow(order.value))
const steps = computed(() => onlineSteps(row.value))
const now = computed(() => steps.value[step.value])
const rebases = computed(() => steps.value.slice(1, step.value + 1).filter((s) => s.rebased).length)
const reference = computed(() => twoPass(row.value))

const cells = computed(() => row.value.map((x, i) => {
  const state = i < step.value - 1 ? 'read' : i === step.value - 1 ? 'now' : 'wait'
  return { i, x, state, text: { read: '读过', now: '正在读', wait: '没读' }[state] }
}))

const mText = computed(() => (now.value.k === 0 ? '$-\\infty$' : String(now.value.m)))
const sText = computed(() => valueText(now.value.s))

/** 这一步的算式，写法同 Notebook：s = s · e^(m − m′) + e^(x − m′)。 */
const formula = computed(() => {
  const st = now.value
  if (st.x === null) return '$m = -\\infty$，$s = 0$'
  const [fresh, old, sum] = [Math.exp(st.x - st.m), st.prevS, st.s].map(valueTex)
  if (st.k === 1) return `$m = ${st.m}$，$s = e^{${st.x}-${st.m}} = ${fresh}$`
  if (!st.rebased) return `$s = ${old} + e^{${st.x}-${st.m}} = ${old} + ${fresh} = ${sum}$`
  return `$s = ${old} \\times e^{${st.prevM}-${st.m}} + e^{${st.x}-${st.m}} = ${old} \\times ${valueTex(st.scale as number)} + ${fresh} = ${sum}$`
})

const readout = computed(() => {
  const st = now.value
  if (st.x === null) {
    return '一个线程边读边记两个数：见过的最大值 $m$，从 $-\\infty$ 起；以 $m$ 为基准的指数和 $s$，从 0 起。按 → 读一个数。'
  }
  let text: string
  if (st.k === 1) text = `第一个数 ${st.x}：$m = ${st.x}$，$s = e^0 = 1$。`
  else if (st.rebased) {
    text = `${st.x} 比 $m = ${st.prevM}$ 大，$m$ 换成 ${st.x}。旧的 $s = ${valueTex(st.prevS)}$ 是按 ${st.prevM} 算的，先乘 $e^{${st.prevM}-${st.x}} = ${valueTex(st.scale as number)}$ 换到新基准，再加上 $e^0 = 1$。`
  } else {
    text = `${st.x} 不比 $m = ${st.m}$ 大：基准不变，$s$ 加上 $e^{${st.x}-${st.m}} = ${valueTex(Math.exp(st.x - st.m))}$。`
  }
  if (st.k === COUNT) {
    text += `读完了，一共换了 ${rebases.value} 次基准。两遍的算法先读一遍求 $m = ${reference.value.m}$，再读一遍求 $\\sum e^{x-m} = ${valueTex(reference.value.s)}$；在线算法读一遍就得到同样的两个数。`
  }
  return text
})
</script>

<template>
  <section class="os" :aria-labelledby="titleId">
    <header class="os__head">
      <span class="os__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="os__title"><RichText text="边读边记 $m$ 和 $s$" /></strong>
      <span class="os__tag">示意</span>
    </header>
    <p class="os__rules">
      一个线程要读 {{ COUNT }} 个数，只许读一遍。HIP 版的 online 一次读一个数，就是这样；Triton 版一次读一段，用这一段的最大值和指数和来并，规则一样。
    </p>

    <div class="os__knobs">
      <Knob label="这一串数的顺序" :options="OPTIONS" v-model="order" />
      <Knob label="读到第几个" mode="step" :min="0" :max="COUNT" unit="个" v-model="step" />
    </div>

    <ol class="os__strip" :aria-label="`这一串数：读了 ${step} 个`">
      <li v-for="cell in cells" :key="cell.i" class="os__cell" :class="`is-${cell.state}`">
        <b>{{ cell.x }}</b>
        <span>{{ cell.text }}</span>
      </li>
    </ol>

    <div class="os__state">
      <p class="os__box">
        <span><RichText text="见过的最大值 $m$" /></span>
        <b><RichText :text="mText" /></b>
      </p>
      <p class="os__box">
        <span><RichText text="以 $m$ 为基准的指数和 $s$" /></span>
        <b><RichText :text="sText" /></b>
      </p>
      <p class="os__box">
        <span>换过几次基准</span>
        <b>{{ rebases }} 次</b>
      </p>
    </div>
    <p class="os__formula" translate="no"><RichText :text="formula" /></p>

    <p class="os__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="os__note">
      HIP 版的代码每读一个数都乘一次 <RichText text="$e^{m-m'}$，" />最大值没变时乘的是 <RichText text="$e^0 = 1$：" />每个数多算一次指数。Triton 版每读一段才乘一次。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7、2-8 的场景。 */
.os {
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

.os__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.os__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.os__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.os__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.os__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.os__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 这一串数 ---------- */

.os__strip {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.os__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  min-width: 0;
  margin: 0;
  padding: 6px 2px;
  border: 2px solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

.os__cell b {
  font-family: var(--hg-font-mono);
  font-size: 18px;
}

.os__cell span {
  color: var(--hg-ink-3);
  font-size: 11px;
  white-space: nowrap;
}

.os__cell.is-read {
  background: var(--hg-group-1-soft);
}

.os__cell.is-now {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.os__cell.is-now span {
  color: var(--hg-accent-ink);
  font-weight: 600;
}

.os__cell.is-wait {
  border-style: dashed;
  background: var(--hg-surface-2);
}

.os__cell.is-wait b {
  color: var(--hg-ink-3);
}

/* ---------- m、s ---------- */

.os__state {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.os__box {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  margin: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.os__box span {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.os__box b {
  font-family: var(--hg-font-mono);
  font-size: 20px;
}

/* 这一步的算式 */
.os__formula {
  margin: 0;
  padding: 10px 14px;
  border-left: 3px solid var(--hg-accent);
  background: var(--hg-surface-2);
  font-size: 16px;
}

.os__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.os__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 640px) {
  .os {
    padding: 16px;
  }

  .os__strip {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }

  .os__state {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>

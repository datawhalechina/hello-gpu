<script setup lang="ts">
/**
 * 铸造城 Boss 原理一节的复核演示（关卡自己的 scenes，不用登记组件），对应 Notebook 交报告以后的 boss.verify(report.path)
 * 和练习 3（改报告里的源码，看复核停在哪）。
 *
 * 两份报告都照参考记录（RX 9070 XT，boss.ts 的 VERIFY_REPORTS）。旋钮选报告怎么了：原样；改了源码、指纹没动；源码和指纹
 * 一起改（这三种是 HIP 路线练习 2 的 rms_norm）；另一份（Triton 路线的 softmax，你的版本落在噪声带里）。复核的三步
 * 同 boss.verify（boss.ts 的 verifyReport）：先对指纹，对不上就停；再在新进程里重跑，比两版的校验结果和比 torch 的结论，
 * 倍数不比。指纹是按源码真算的 SHA-256 前 12 位，和参考记录里打印的一样。
 */
import { computed, ref, useId } from 'vue'
import RichText from '@kit/RichText.vue'
import Knob from '@kit/Knob.vue'
import {
  PAIRS, TAMPER_LINE, TAMPER_OPTIONS, VERIFY_REPORTS, pctText, tamperedSource, verifyReport, type RowStatus, type Tamper,
} from '../boss.ts'

const titleId = `${useId()}-title`
const tamper = ref<Tamper>('none')

const STATUS: Readonly<Record<RowStatus, { mark: string; cls: string }>> = {
  same: { mark: '✓ 一样', cls: 'is-pass' },
  differ: { mark: '✗ 不一样', cls: 'is-fail' },
  skip: { mark: '没走到', cls: 'is-skip' },
}

/** HIP 路线那一份报告里，你的版本改的那一行（原样和改过的）。 */
const pick = (source: string, needle: string) => source.split('\n').find((line) => line.includes(needle))?.trim() ?? needle
const LINE = { before: pick(VERIFY_REPORTS.main.sources.mine, TAMPER_LINE.before), after: pick(tamperedSource(), TAMPER_LINE.after) }

const changed = computed(() => tamper.value === 'source' || tamper.value === 'both')
/** 这一次看的是哪一份报告：「另一份」是 Triton 路线的 softmax，其余三种是 HIP 路线的 rms_norm。 */
const which = computed(() => (tamper.value === 'edge'
  ? '挑战交的 softmax 报告（Triton 路线）'
  : '练习 2 交的 rms_norm 报告（HIP 路线）'))
const result = computed(() => verifyReport(tamper.value))
const steps = computed(() => result.value.steps.map((step) => ({
  ...step,
  rows: step.rows.map((row) => ({ ...row, status: STATUS[row.status] })),
})))

const verdict = computed(() => {
  if (result.value.ok) return '复核通过：校验结果和比 torch 的结论都重现了。'
  if (result.value.stoppedAt === 'fingerprint') return '复核没通过：指纹对不上，报告里的源码被改过，没有重跑。'
  return '复核没通过：有结论没有重现（见标 ✗ 的那几行）。报告里的结论不能当证据。'
})

const readout = computed(() => {
  const main = { report: VERIFY_REPORTS.main.report.timing!, again: VERIFY_REPORTS.main.again.timing! }
  const edge = { report: VERIFY_REPORTS.edge.report.timing!, again: VERIFY_REPORTS.edge.again.timing! }
  switch (tamper.value) {
    case 'none':
      return `指纹对得上；新进程里重跑，两版的校验一样，比 torch 都还是「快」：你的版本 ${pctText(main.report.mine)}、重跑 ${pctText(main.again.mine)}，`
        + `Agent 的版本 ${pctText(main.report.agent)}、重跑 ${pctText(main.again.agent)}。倍数每次复测、每张卡都会变，所以只比结论。`
    case 'source':
      return '报告里你的版本被改了一处，指纹还是原来的：按报告里的源码重算，对不上。boss.verify 到这里就停，不重跑：这份报告不能当证据。'
    case 'both':
      return '指纹也按改过的源码重算了，第一步就过了：指纹只证明报告里的源码就是算指纹的那一份。重跑才查出来：除数写死成 4096，1×1 上就不对。'
        + '你的版本没过校验，复测不计时，两版「比 torch」都成了「没计时」。'
    case 'edge':
      return `这一份是 Triton 路线交的 softmax。报告里你的版本 ${pctText(edge.report.mine)}，噪声带 ±${pctText(edge.report.noise!, false)}：没超出去，结论是「在噪声带里」。`
        + `重跑一次变成 ${pctText(edge.again.mine)}，正负号都反了，结论没变，所以复核照样通过。落在噪声带里的 ${pctText(edge.report.mine)} 说明不了快慢，不能写成「比 torch 快」。`
  }
  return ''
})
</script>

<template>
  <section class="fb" :aria-labelledby="titleId">
    <header class="fb__head">
      <span class="fb__eyebrow" aria-hidden="true">VERIFY</span>
      <strong :id="titleId" class="fb__title">复核一份报告：boss.verify</strong>
      <span class="fb__tag">参考记录（RX 9070 XT）</span>
    </header>
    <p class="fb__rules">
      参考记录里{{ which }}：你的版本整行留在寄存器里，Agent 的版本是起点。复核同 <code translate="no">boss.verify(path)</code>：先对指纹，再在这张卡上、新进程里重跑（七种形状，和 torch 轮流测 {{ PAIRS }} 轮），比校验结果和「比 torch」的结论。
    </p>

    <div class="fb__knobs">
      <Knob label="这份报告" :options="TAMPER_OPTIONS" v-model="tamper" />
    </div>

    <div v-if="tamper !== 'edge'" class="rv__source">
      <p class="rv__label">报告里你的版本，算 <RichText text="$r$" /> 的那一行{{ changed ? '：被改过' : '' }}</p>
      <code v-if="!changed" class="rv__line" translate="no">{{ LINE.before }}</code>
      <template v-else>
        <code class="rv__line is-del" translate="no"><span aria-hidden="true">− </span><span class="rv__sr">删掉：</span>{{ LINE.before }}</code>
        <code class="rv__line is-add" translate="no"><span aria-hidden="true">+ </span><span class="rv__sr">换成：</span>{{ LINE.after }}</code>
      </template>
    </div>

    <ol class="rv__steps">
      <li v-for="(step, s) in steps" :key="step.key" class="rv__step">
        <p class="rv__step-title"><span class="rv__num">{{ s + 1 }}</span>{{ step.title }}</p>
        <ul class="rv__rows">
          <li v-for="row in step.rows" :key="row.item" class="rv__row" :class="row.status.cls">
            <span class="rv__item">{{ row.item }}</span>
            <span class="rv__cell">
              <span class="rv__key">报告里</span>
              <code v-if="step.key === 'fingerprint'" translate="no">{{ row.reported }}</code>
              <span v-else>{{ row.reported }}</span>
            </span>
            <span class="rv__cell">
              <span class="rv__key">这一次</span>
              <code v-if="step.key === 'fingerprint'" translate="no">{{ row.again }}</code>
              <span v-else>{{ row.again }}</span>
            </span>
            <span class="fb__state rv__mark">{{ row.status.mark }}</span>
          </li>
        </ul>
      </li>
    </ol>

    <p class="fb__verdict" aria-live="polite">{{ verdict }}</p>
    <p class="fb__readout">{{ readout }}</p>
    <p class="fb__note">
      报告、指纹和重跑的结果都照参考记录（RX 9070 XT）：前三种是 HIP 路线的 rms_norm，参考记录末尾附的两个单元就是这样改的（改法同示意轨迹里 rms_norm 的候选 1）；「另一份」是 Triton 路线的 softmax。指纹只写前 12 位，同 boss.verify 打印的。
    </p>
  </section>
</template>

<style scoped src="./scene.css"></style>

<style scoped>
.rv__source {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.rv__label {
  margin: 0;
  font-size: 14px;
}

.rv__line {
  display: block;
  padding: 4px 10px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.rv__line.is-del {
  text-decoration: line-through;
  opacity: 0.75;
}

.rv__line.is-add {
  margin-top: 4px;
  outline: 2px solid var(--hg-error);
  outline-offset: -2px;
}

.rv__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

.rv__steps {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rv__step-title {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin: 0 0 6px;
  font-size: 14px;
  font-weight: 600;
}

.rv__num {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.rv__rows {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rv__row {
  display: grid;
  grid-template-columns: minmax(7em, 1fr) minmax(0, 1.3fr) minmax(0, 1.3fr) auto;
  align-items: baseline;
  gap: 4px 12px;
  margin: 0;
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
}

.rv__item {
  font-weight: 600;
}

.rv__cell {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 6px;
  min-width: 0;
}

.rv__key {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.rv__mark {
  font-size: 13px;
  white-space: nowrap;
}

@media (max-width: 640px) {
  .rv__row {
    grid-template-columns: minmax(0, 1fr) auto;
  }

  .rv__cell {
    grid-column: 1 / -1;
  }

  .rv__mark {
    grid-column: 2;
    grid-row: 1;
  }
}
</style>

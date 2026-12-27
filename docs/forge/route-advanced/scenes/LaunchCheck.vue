<script setup lang="ts">
/**
 * 2-6 探索一「启动配置」（关卡自己的 scenes，不用登记组件）：配置写错了，在哪一步报出来。
 *
 * route 定哪条路线，放在对应的 RouteBlock 里。旋钮选一种情况（默认配置对），下面五步排成一行（窄屏一步一行）：
 * 过 ✓、用缓存 ↺、在这里报错 ✗、出错也不报 ⚠、没走到 —。最后按「现象 + 原因 + 怎么改」写一段（03 第 4 节）。
 * 每种情况的样子按 HIP 文档、hello_gpu 和 Triton 3.8.0 的源码排出来；报错的原文，和两条路线「读到没分配的地址」那一种，
 * R-02 在参考机器上实测过（出处见 launch.ts 文件头）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { LAUNCH_CASES, LAUNCH_STEPS, caseMarks, type Route, type StepStatus } from '../launch.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const NUMS = '①②③④⑤'
const MARKS: Readonly<Record<StepStatus, { icon: string; text: string }>> = {
  ok: { icon: '✓', text: '过' },
  cached: { icon: '↺', text: '用缓存' },
  error: { icon: '✗', text: '在这里报错' },
  fault: { icon: '⚠', text: '出错也不报' },
  skip: { icon: '—', text: '没走到' },
}

const cases = computed(() => LAUNCH_CASES[props.route])
const steps = computed(() => LAUNCH_STEPS[props.route])
const options = computed(() => cases.value.map((c) => ({ value: c.id, label: c.label })))
const caseId = ref<string>(LAUNCH_CASES[props.route][0].id)
const current = computed(() => cases.value.find((c) => c.id === caseId.value) ?? cases.value[0])

function stepName(index: number): string {
  return `${NUMS[index]}「${steps.value[index].label}」`
}

const summary = computed(() => {
  const { reported, fault } = caseMarks(current.value)
  if (reported >= 0 && fault >= 0) return `错出在${stepName(fault)}，到${stepName(reported)}才报出来。`
  if (reported >= 0) return `在${stepName(reported)}就报错，后面几步都没走到。`
  if (fault >= 0) return `${stepName(fault)}可能出错，可哪一步都不报。`
  return '五步都过了。'
})
</script>

<template>
  <section class="lc" :aria-labelledby="titleId">
    <header class="lc__head">
      <span class="lc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="lc__title">配置写错了，在哪一步报出来</strong>
      <span class="lc__tag">示意</span>
    </header>
    <p class="lc__rules">一次启动从编译到同步要过五步。换一种情况，看错出在哪一步、报在哪一步。</p>

    <div class="lc__knobs">
      <Knob label="情况" :options="options" v-model="caseId" />
    </div>

    <p class="lc__code"><code>{{ current.code }}</code></p>

    <ol class="lc__steps">
      <li v-for="(step, i) in steps" :key="step.label" class="lc__step" :class="`is-${current.steps[i]}`">
        <span class="lc__num" aria-hidden="true">{{ NUMS[i] }}</span>
        <strong class="lc__name">{{ step.label }}</strong>
        <span class="lc__what">{{ step.what }}</span>
        <span class="lc__mark">
          <span aria-hidden="true">{{ MARKS[current.steps[i]].icon }}</span>
          {{ MARKS[current.steps[i]].text }}
        </span>
      </li>
    </ol>

    <p class="lc__readout" aria-live="polite">{{ summary }}</p>

    <dl class="lc__explain">
      <div>
        <dt>现象</dt>
        <dd><RichText :text="current.seen" /></dd>
      </div>
      <div>
        <dt>原因</dt>
        <dd>{{ current.why }}</dd>
      </div>
      <div v-if="current.fix">
        <dt>怎么改</dt>
        <dd>{{ current.fix }}</dd>
      </div>
    </dl>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「示意」标签同 2-1、2-2 的场景。 */
.lc {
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

.lc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.lc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.lc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.lc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.lc__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.lc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.lc__code {
  margin: 0;
  overflow-wrap: anywhere;
}

.lc__code code {
  padding: 2px 8px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

/* ---------- 五步：宽屏一排五格，窄屏一步一行 ---------- */

.lc__steps {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.lc__step {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  margin: 0;
  padding: 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.lc__num {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.lc__name {
  font-size: 15px;
}

.lc__what {
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.lc__mark {
  margin-top: auto;
  padding-top: 4px;
  font-size: 13px;
  font-weight: 700;
}

.lc__step.is-ok .lc__mark,
.lc__step.is-cached .lc__mark {
  color: var(--hg-accent-ink);
}

.lc__step.is-cached {
  border-style: dashed;
}

.lc__step.is-error {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.lc__step.is-error .lc__mark {
  color: var(--hg-error-ink);
}

.lc__step.is-fault {
  border-color: var(--hg-amber);
  border-style: dashed;
}

.lc__step.is-fault .lc__mark {
  color: var(--hg-amber-ink);
}

.lc__step.is-skip {
  border-style: dashed;
  background: transparent;
}

.lc__step.is-skip .lc__name,
.lc__step.is-skip .lc__what,
.lc__step.is-skip .lc__mark {
  color: var(--hg-ink-3);
}

@media (max-width: 640px) {
  .lc__steps {
    grid-template-columns: minmax(0, 1fr);
  }

  .lc__step {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: baseline;
    gap: 2px 8px;
  }

  .lc__what {
    grid-column: 2 / 4;
    grid-row: 2;
  }

  .lc__mark {
    grid-column: 3;
    grid-row: 1;
    margin-top: 0;
    padding-top: 0;
  }
}

.lc__readout {
  min-height: 1.6em;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.lc__explain {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 12px 14px;
  border-left: 3px solid var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.lc__explain div {
  display: grid;
  grid-template-columns: 4.5em minmax(0, 1fr);
  gap: 8px;
}

.lc__explain dt {
  color: var(--hg-ink-2);
  font-size: 14px;
  font-weight: 700;
}

.lc__explain dd {
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}
</style>

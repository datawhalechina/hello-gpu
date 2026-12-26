<script setup lang="ts">
/**
 * 3-10 探索二「自动调参挑的是谁」（关卡自己的 scenes，不用登记组件）：核心交互里的自动调参（autotune）。
 *
 * 四个例子，数都是档案里测出来的（evidence.data.ts）：2-6 Triton 练习 1 的扫表（组数是 CU 数的 1、2、8 倍，八个候选），
 * 和 3-5、3-7、3-8 Triton 的配置表（两个形状）。读者定两样：key 里写没写上会变的那个参数、先在哪种条件下调用；下面一次
 * 调用一行，写用的是哪个候选（现挑的还是缓存里的）、比这种条件下最快的慢多少（method.ts 的 tunePlan，照 Triton 3.8.0
 * autotuner.py 的查缓存规则）。挑的时候按表里测出的数挑：真跑的 autotune 会自己再测一遍，差不到噪声的几个候选，挑哪个是碰上的。
 * 2-6 那个例子上面另写参考运行里真跑的那一次：key、几个候选、两次各挑了谁。
 */
import { computed, ref, useId, watch } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { data } from '../evidence.data.ts'
import { THRESHOLD, changeText, thresholdText, tunePlan, verdictOf, type TuneCase } from '../method.ts'

const uid = useId()
const titleId = `${uid}-title`

const CASE_OPTIONS = data.tune.map((c) => ({ value: c.id, label: `${stageById(c.stage)?.code ?? c.stage} · ${c.title}` }))
const pick = ref(data.tune[0].id)
const each = ref(false)
const first = ref<number>(0)
const tuneCase = computed<TuneCase>(() => data.tune.find((c) => c.id === pick.value) ?? data.tune[0])
watch(pick, () => {
  first.value = 0
  each.value = false
})

const FIRST_OPTIONS = computed(() => tuneCase.value.conditions.map((label, value) => ({ value, label })))
const run = data.autotune
const runHref = withBase(archiveHref(run.entry))
const href = computed(() => withBase(archiveHref(tuneCase.value.entry)))

/** 数写成表里的样子：GB/s 留一位小数，「相对 X」两位。 */
function valueText(c: TuneCase, v: number): string {
  return c.unit === 'GB/s' ? `${v.toFixed(1)} GB/s` : `${v.toFixed(2)}（${c.unit}）`
}

const steps = computed(() => {
  const c = tuneCase.value
  return tunePlan(c, { each: each.value, first: first.value }).map((s, i) => ({
    ...s,
    no: i + 1,
    label: c.conditions[s.condition],
    used: c.configs[s.config],
    usedText: valueText(c, s.value),
    bestName: c.configs[s.best],
    bestText: valueText(c, s.bestValue),
    width: `${(s.value / s.bestValue) * 100}%`,
    loss: s.config === s.best ? '就是这种条件下最快的' : `比最快的 ${c.configs[s.best]} ${changeText(s.change)}`,
    noise: s.config !== s.best && verdictOf(s.change, THRESHOLD) === 'same',
  }))
})

const readout = computed(() => {
  const c = tuneCase.value
  const worst = steps.value.reduce((a, b) => (b.change < a.change ? b : a))
  if (each.value) {
    return `${c.keyEach}：挑出来的都是这种${c.condition}下最快的（按表里测出的数）。`
  }
  if (worst.config === worst.best) {
    return `${c.keyOnce}。在「${c.conditions[first.value]}」下挑出的那一个，换了${c.condition}也还是最快的：这份表里只挑一次不吃亏。`
  }
  const noise = verdictOf(worst.change, THRESHOLD) === 'same'
  return `${c.keyOnce}。在「${c.conditions[first.value]}」下挑出的 ${steps.value[0].used}，到「${worst.label}」${changeText(worst.change)}${noise ? `：差不到 ${thresholdText()}，这一回不吃亏` : ''}。先在哪种${c.condition}下调用，缓存里就是哪一个。`
})
</script>

<template>
  <section class="tk" :aria-labelledby="titleId">
    <header class="tk__head">
      <span class="tk__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tk__title">自动调参挑的是谁</strong>
      <span class="tk__tag">按档案里测出的数推算一遍</span>
    </header>
    <p class="tk__rules">
      Triton 的 autotune 拿 key 里那几个参数的值（再加上张量的 dtype）查缓存：查不到，把候选都测一遍，挑最快的记下来；查到了，直接用。下面一次调用一行，看用的是哪个候选、比这种条件下最快的慢多少。
    </p>

    <div class="tk__controls">
      <Knob label="哪个例子" :options="CASE_OPTIONS" v-model="pick" />
      <Knob :label="`key 里写上${tuneCase.condition}`" mode="switch" on="写上了：每种各挑一次" off="没写：只挑一次" v-model="each" />
      <Knob label="先在哪种条件下调用" :options="FIRST_OPTIONS" v-model="first" />
    </div>

    <p v-if="tuneCase.id === 'route-advanced-triton'" class="tk__real">
      参考运行里真跑的那一次（{{ stageById(run.stage)?.code }} 关 Triton 路线）：<code translate="no">key={{ JSON.stringify(run.key) }}</code>，{{ run.candidates }} 个候选。组数等于 {{ run.picks[0].programs }}时挑了 {{ run.picks[0].config }}；组数换成 {{ run.picks[1].programs }}，n 没变，没有重新挑，还是 {{ run.picks[1].config }}。<a :href="runHref">档案原文</a>
    </p>
    <p class="tk__about">
      候选 {{ tuneCase.configs.length }} 个，每种{{ tuneCase.condition }}下各测过一遍（{{ tuneCase.unit === 'GB/s' ? '有效带宽' : tuneCase.unit }}，越大越快）。<a :href="href">档案原文</a>
    </p>

    <ol class="tk__steps" aria-label="按调用的先后，每次一行">
      <li v-for="s in steps" :key="s.condition" class="tk__step" :class="{ 'is-loss': s.config !== s.best && !s.noise }">
        <p class="tk__call">
          <span class="tk__no">第 {{ s.no }} 次</span>
          <strong>{{ s.label }}</strong>
          <span class="tk__chip">{{ s.tuned ? '现挑' : '用缓存里的' }}</span>
        </p>
        <p class="tk__used"><span translate="no">{{ s.used }}</span>：{{ s.usedText }}</p>
        <div class="tk__bar" aria-hidden="true"><span :style="{ width: s.width }" /></div>
        <p class="tk__loss">{{ s.loss }}<template v-if="s.config !== s.best">（{{ s.bestText }}）</template>{{ s.noise ? `，差不到 ${thresholdText()}` : '' }}</p>
      </li>
    </ol>

    <p class="tk__readout" aria-live="polite">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 ShapeFlip。 */
.tk {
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

.tk__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tk__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tk__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tk__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tk__rules,
.tk__about,
.tk__real {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tk__real {
  padding: 8px 12px;
  border-left: 3px solid var(--hg-sky-ink);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
}

.tk__about a,
.tk__real a {
  margin-left: 4px;
  white-space: nowrap;
}

.tk__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tk__steps {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tk__step {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tk__step.is-loss {
  border-left: 3px solid var(--hg-error);
}

.tk__call,
.tk__used,
.tk__loss {
  margin: 0;
  font-size: 14px;
  line-height: 1.5;
  overflow-wrap: anywhere;
}

.tk__call {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
}

.tk__no {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tk__chip {
  padding: 0 7px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tk__used {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tk__bar {
  height: 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.tk__bar span {
  display: block;
  height: 100%;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-sky-ink);
}

.tk__step.is-loss .tk__bar span {
  background: var(--hg-error);
}

.tk__loss {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.tk__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 640px) {
  .tk {
    padding: 16px;
  }
}
</style>

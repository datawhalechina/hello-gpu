<script setup lang="ts">
/**
 * 3-12 探索三「四个数，谁说了算」（关卡自己的 scenes，不用登记组件）：对应 Notebook 动手第三段的 geak.load(run)、
 * result.table()、geak.compare(result)，和挑战第二段的复测。
 *
 * 一个候选从计划到你的复测，被量了好几遍：TechLead 的预期、工程师自报、verify 重测、TechLead 报的最终数、Director 复核、
 * 你在容器里的复测。前两个是编的示意值，后三个由读者选（也都是示意值，不是 GEAK 在 knn 上的结果）；每一道关的规则照
 * v4.3.0 的源码（geak.ts 的 judgeChain），★2、★3 用 LabCard 同一个求值器和大纲里的 lab.stars。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import { stageById } from '@course/outline.ts'
import { DEFAULTS, KNN_CASES, STAGE_ID, judgeChain, pct, times } from '../geak.ts'

const uid = useId()
const titleId = `${uid}-title`
const STARS = stageById(STAGE_ID).lab.stars

/** 编的示意值：计划里的预期和工程师自报。 */
const EXPECTED = 1.5
const CLAIMED = 1.8

const verified = ref(1.3)
const director = ref(1.25)
const yours = ref(1.1)

const option = (value: number) => ({ value, label: times(value) })
const VERIFIED = [0.97, 1.01, 1.15, 1.3].map(option)
const DIRECTORS = [1.35, 1.25, 1.15, 1.05, 0.95].map(option)
const YOURS = [1.3, 1.2, 1.1, 1.0].map(option)

const v = computed(() => judgeChain(
  { expected: EXPECTED, claimed: CLAIMED, verified: verified.value, director: director.value, yours: yours.value },
  STARS,
))

const verifyText = computed(() => {
  if (!v.value.counts) return `不算数：没比起点快（要大于 ${times(DEFAULTS.candidateFloor)}）`
  if (!v.value.committed) return `算数，可是没比累计最优（起点 ${times(DEFAULTS.candidateFloor)}）快 ${pct(DEFAULTS.minImprove)}，不换`
  return `算数，比累计最优快 ${pct(DEFAULTS.minImprove)} 以上，换上`
})

const directorText = computed(() => {
  if (v.value.director === null) return '没有换上的版本：最终补丁是空的'
  const line = `门槛是报的 × ${1 - DEFAULTS.directorTolerance} = ${times(v.value.directorLine)}`
  return v.value.director === 'accepted' ? `${line}，收下（accepted）` : `${line}，标出来（flagged），官方结果改用 Director 的数`
})

const readout = computed(() => {
  if (!v.value.committed) {
    return `${verifyText.value}。工程师自报的 ${times(CLAIMED)} 不起作用：kernel_lane.js 只拿 verify 的数排序。只跑这一轮的话，GEAK 交回的就是起点，复测没有可比的版本，交成绩只算 ★1。`
  }
  const [s2, s3] = v.value.stars
  const stars = `★2 ${s2.earned ? '✓' : '✗'}（${s2.detail}）；★3 ${s3.earned ? '✓' : '✗'}（${s3.detail}）`
  return `Director ${v.value.director === 'accepted' ? '收下了' : '标出来了'}。你的复测：${stars}。每一道关只认自己量的数，再拿上一道关报的数来比：verify 不看工程师自报，Director 查 TechLead 报的，★3 查 Director 报的。`
})
</script>

<template>
  <section class="tc" :aria-labelledby="titleId">
    <header class="tc__head">
      <span class="tc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tc__title">四个数，谁说了算</strong>
      <span class="tc__tag">示意 · 数是编的</span>
    </header>
    <p class="tc__rules">
      一个候选从计划到你的复测，会被量好几遍。前两个数固定，后三个由你选；规则照 v4.3.0 的源码和本关的星级。这些数都是编的，不是 GEAK 在 knn 上的结果。
    </p>

    <div class="tc__controls">
      <Knob label="verify 重测" :options="VERIFIED" v-model="verified" />
      <Knob label="Director 复核" :options="DIRECTORS" v-model="director" :disabled="!v.committed" />
      <Knob label="你的复测" :options="YOURS" v-model="yours" :disabled="!v.committed" />
    </div>

    <ol class="tc__chain" aria-live="polite">
      <li class="tc__station is-ignored">
        <p class="tc__station-head"><span>TechLead 的预期</span><strong>{{ times(EXPECTED) }}</strong></p>
        <p class="tc__line">plan_round 里每个方向写的 expected_speedup。只进台账，不进任何一道关。</p>
      </li>
      <li class="tc__station is-ignored">
        <p class="tc__station-head"><span>工程师自报</span><strong>{{ times(CLAIMED) }}</strong></p>
        <p class="tc__line">工程师在自己的工作区里量的。kernel_lane.js 不拿它排序：只在工程师如实报了不比起点快时，省掉这一段 verify；另外交给 TechLead 写记忆时参考。</p>
      </li>
      <li class="tc__station" :class="v.committed ? 'is-pass' : 'is-fail'">
        <p class="tc__station-head"><span>verify 重测</span><strong>{{ times(verified) }}</strong></p>
        <p class="tc__line">verify_engineer 在干净的工作区重放补丁，{{ KNN_CASES }} 个用例都量，和真起点比几何平均。{{ verifyText }}。</p>
      </li>
      <li class="tc__station" :class="{ 'is-off': !v.committed }">
        <p class="tc__station-head"><span>TechLead 报的</span><strong>{{ times(v.reported) }}</strong></p>
        <p class="tc__line">最终报告照最后换上的那一版的重测写；没换上就是起点。</p>
      </li>
      <li class="tc__station" :class="v.director === null ? 'is-off' : v.director === 'accepted' ? 'is-pass' : 'is-fail'">
        <p class="tc__station-head"><span>Director 复核</span><strong>{{ v.committed ? times(director) : '—' }}</strong></p>
        <p class="tc__line">从原始任务新建工作区，重放 final_patch，跑任务自己的计时脚本，和真起点比。{{ directorText }}。</p>
      </li>
      <li class="tc__station" :class="!v.committed ? 'is-off' : v.stars.every((s) => s.earned) ? 'is-pass' : 'is-fail'">
        <p class="tc__station-head"><span>你的复测</span><strong>{{ v.committed ? times(yours) : '—' }}</strong></p>
        <p class="tc__line">
          容器里另开进程，起点和最终版本在一个进程里交替配对计时，计时是 hello_gpu 自己的。
          <template v-if="v.committed">
            <span v-for="(s, i) in v.stars" :key="i" class="tc__star" :class="{ 'is-earned': s.earned }">★{{ i + 2 }} {{ s.earned ? '✓' : '✗' }} {{ s.detail }}</span>
          </template>
        </p>
      </li>
    </ol>

    <p class="tc__readout" :class="{ 'is-warn': !v.committed || v.director === 'flagged' }">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10、3-11 的几个场景。不进规则的两个数用虚线，过了的关用强调色，没过的用错误色。 */
.tc {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.tc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tc__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tc__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tc__chain {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
  counter-reset: station;
}

.tc__station {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 3px solid var(--hg-idle);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tc__station.is-ignored {
  border-style: dashed;
  border-left-style: dashed;
}

.tc__station.is-pass {
  border-left-color: var(--hg-accent-ink);
}

.tc__station.is-fail {
  border-left-color: var(--hg-error);
}

.tc__station.is-off {
  opacity: 0.6;
}

.tc__station-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  margin: 0;
  font-size: 14px;
  font-weight: 600;
}

.tc__station-head strong {
  margin-left: auto;
  font-family: var(--hg-font-mono);
}

.tc__line {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13.5px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tc__star {
  display: block;
  color: var(--hg-error-ink);
}

.tc__star.is-earned {
  color: var(--hg-ink);
}

.tc__readout {
  margin: 0;
  font-size: 15px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.tc__readout.is-warn {
  padding: 8px 12px;
  border-left: 3px solid var(--hg-error);
  background: var(--hg-error-soft);
}

@media (max-width: 640px) {
  .tc {
    padding: 16px;
  }
}
</style>

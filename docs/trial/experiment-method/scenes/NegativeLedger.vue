<script setup lang="ts">
/**
 * 3-10 探索三「没收下的几轮」（关卡自己的 scenes，不用登记组件）：核心交互里的负结果记录。
 *
 * 上半是 2-13 参考运行「屋顶调到 2」那一遍的真台账（四个候选都交了，evidence.data.ts 从档案原样读出）；开关「只留收下的」
 * 把没收下的三行藏起来，下面那句报告跟着变：负结果一删，报告只剩好看的那一行。
 * 下半是档案里别的几关的负结果，写成台账里的一行：改了什么、和谁比、在哪量的、量到多少、结论、别推广到哪（archive.ts 的
 * negativeRecordsOf，数都从表里现算）。按「为什么没收」筛。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { data } from '../evidence.data.ts'
import { NEGATIVE_KINDS, type NegativeKind } from '../method.ts'

const uid = useId()
const titleId = `${uid}-title`

const loop = data.loop
const loopStage = stageById('forge-reliable-loop')
const loopHref = withBase(archiveHref(loop.entry))
const onlyAccepted = ref(false)
const ledger = computed(() => (onlyAccepted.value ? loop.rows.filter((r) => r.accepted) : loop.rows))

const report = computed(() => {
  const kept = loop.rows.filter((r) => r.accepted)
  const dropped = loop.rows.filter((r) => !r.accepted)
  const gains = kept.map((r) => `「${r.change}」（${r.gain}）`).join('、')
  if (onlyAccepted.value) {
    return `报告会写成：试了 ${kept.length} 个方向，${gains}。没写的是另外 ${dropped.length} 个方向都试过、没用：下一个人，或者下一轮的 Agent，还会再试一遍。`
  }
  const reasons = dropped.map((r) => (r.gain === '—' ? `「${r.change}」没过校验（${r.check.replace(/^✗ /, '')} 上算错）` : `「${r.change}」落在噪声带里（${r.gain}，${r.noise}）`))
  return `报告会写成：交了 ${loop.rows.length} 个，收下 ${kept.length} 个：${gains}；${reasons.join('，')}。`
})

const KIND_OPTIONS = [{ value: 'all', label: '全部' }, ...NEGATIVE_KINDS]
const kind = ref<NegativeKind | 'all'>('all')
const records = computed(() => data.negatives
  .filter((r) => kind.value === 'all' || r.kind === kind.value)
  .map((r) => ({
    ...r,
    kindText: NEGATIVE_KINDS.find((o) => o.value === r.kind)?.label ?? r.kind,
    source: `${stageById(r.stage)?.code ?? r.stage}${r.route === 'hip' ? ' HIP' : r.route === 'triton' ? ' Triton' : ''}`,
    href: withBase(archiveHref(r.entry)),
  })))
</script>

<template>
  <section class="nl" :aria-labelledby="titleId">
    <header class="nl__head">
      <span class="nl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="nl__title">没收下的几轮</strong>
      <span class="nl__tag">参考机器上测的 · 实验档案馆</span>
    </header>

    <p class="nl__rules">
      {{ loopStage?.code }} 关的闭环在参考运行里又跑了一遍，屋顶调到 2，四个候选都交了上去。下面是它打印的台账，原样照录。
      <a :href="loopHref">档案原文</a>
    </p>
    <Knob label="台账里留哪些" mode="switch" on="只留收下的" off="全留着" v-model="onlyAccepted" />
    <ol class="nl__ledger" aria-label="闭环的台账，一个候选一行">
      <li v-for="r in ledger" :key="r.no" :class="{ 'is-kept': r.accepted }">
        <span class="nl__no">候选 {{ r.no }}</span>
        <strong class="nl__change" translate="no">{{ r.change }}</strong>
        <span class="nl__facts">校验 {{ r.check }}<template v-if="r.gain !== '—'"> · 配对改进 {{ r.gain }} · 噪声带 {{ r.noise }} · 候选更快 {{ r.wins }}</template></span>
        <span class="nl__chip" :class="{ 'is-kept': r.accepted }">{{ r.accepted ? '收下' : '不收' }}</span>
      </li>
    </ol>
    <p class="nl__report" aria-live="polite">{{ report }}</p>

    <div class="nl__split" aria-hidden="true" />

    <p class="nl__rules">
      别的几关里，也有试过、没用的几行。每条写成台账的样子；最后一项「别推广到」写的是它没量过的地方。
    </p>
    <Knob label="为什么没收" :options="KIND_OPTIONS" v-model="kind" />
    <p class="nl__count">{{ records.length }} 条</p>
    <ul class="nl__records" aria-label="负结果，一条一张卡">
      <li v-for="r in records" :key="r.id" class="nl__record">
        <p class="nl__record-head">
          <span class="nl__chip">{{ r.kindText }}</span>
          <span class="nl__source">{{ r.source }}</span>
          <a :href="r.href">档案原文</a>
        </p>
        <p class="nl__record-title" translate="no">{{ r.change }}</p>
        <dl class="nl__fields">
          <dt>和谁比</dt>
          <dd>{{ r.against }}</dd>
          <dt>在哪量的</dt>
          <dd><RichText :text="r.where" /></dd>
          <dt>量到</dt>
          <dd>{{ r.measured }}</dd>
          <dt>结论</dt>
          <dd><RichText :text="r.verdict" /></dd>
          <dt>别推广到</dt>
          <dd><RichText :text="r.boundary" /></dd>
        </dl>
      </li>
    </ul>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 ShapeFlip。 */
.nl {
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

.nl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.nl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.nl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.nl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.nl__rules,
.nl__count {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.nl__rules a {
  margin-left: 4px;
  white-space: nowrap;
}

.nl__ledger,
.nl__records {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.nl__ledger li {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 14px;
}

.nl__ledger li.is-kept {
  border-left: 3px solid var(--hg-sky-ink);
}

.nl__no {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.nl__change {
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.nl__facts {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

.nl__chip {
  padding: 0 7px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
  white-space: nowrap;
}

.nl__chip.is-kept {
  border-color: var(--hg-sky-ink);
  color: var(--hg-sky-ink);
}

.nl__ledger .nl__chip {
  margin-left: auto;
}

.nl__report {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.nl__split {
  height: 0;
  border-top: var(--hg-border-width) dashed var(--hg-border-strong);
}

.nl__record {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.nl__record-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
  margin: 0;
  font-size: 13px;
}

.nl__record-head a {
  margin-left: auto;
}

.nl__source {
  color: var(--hg-ink-2);
}

.nl__record-title {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.nl__fields {
  display: grid;
  grid-template-columns: 5em minmax(0, 1fr);
  gap: 4px 10px;
  margin: 0;
  font-size: 14px;
  line-height: 1.55;
}

.nl__fields dt {
  color: var(--hg-ink-2);
}

.nl__fields dd {
  margin: 0;
  overflow-wrap: anywhere;
}

@media (max-width: 640px) {
  .nl {
    padding: 16px;
  }

  .nl__fields {
    grid-template-columns: minmax(0, 1fr);
  }

  .nl__fields dd {
    margin-bottom: 4px;
  }
}
</style>

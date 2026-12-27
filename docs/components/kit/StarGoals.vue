<script setup lang="ts">
/**
 * 三颗星怎么拿：放在挑战开头，一颗星一张小卡（星星 + 小标题 + 标准）。
 *
 *   <StarGoals :stage="S" :stars="STAR_LABELS" :heads="['算对', '不浪费', '换一批数也对']" />
 *
 * stars 和任务卡（Mission）用同一份标准，不另写一遍；heads 是每颗星的小标题，几个字说清考什么。
 * 默认按顺序拿星：画成 ★☆☆、★★☆、★★★。三颗星各算各的关加 unordered，改写「第 1 颗、第 2 颗、第 3 颗」，
 * 免得读者以为要先拿到前一颗。
 *
 * 不管哪一关，第 1 颗没拿到时另外两颗都不发（useChallenge.ts 的 recordAttempt），unordered 时把这条也写出来。
 *
 * 真卡关卡每颗星还要说明在 Notebook 里怎么做：写进插槽 star1、star2、star3，卡片改成上下排。
 *
 * 已经拿到的星从进度存档里读，读存档只在浏览器里发生，服务端渲染时是「一颗都没拿」。
 */
import { computed, useSlots } from 'vue'
import { MAX_STARS_AFTER_ANSWER } from '@course/progress.ts'
import { exerciseById } from '@course/outline.ts'
import { plainText } from '@course/richText.ts'
import { useProgress } from '@course/useProgress.ts'
import RichText from './RichText.vue'

const props = withDefaults(defineProps<{
  /** 关卡或副本 id，和任务卡写的一样。 */
  stage: string
  /** 星级标准，从 ★1 到 ★3。 */
  stars: readonly string[]
  /** 每颗星的小标题。 */
  heads: readonly string[]
  /** 三颗星各算各的，不用按顺序拿。 */
  unordered?: boolean
  /** 卡片下面的一行规则；写空字符串就不显示。 */
  note?: string
}>(), { unordered: false, note: '没过不扣分，可以一直试；没过两次以后会出现提示。' })

const slots = useSlots()
/** 有做法说明，或者哪条标准太长：三张并排会变成细长条，改成上下排。 */
const detailed = computed(() => props.stars.some((text, i) => plainText(text).length > 52 || Boolean(slots[`star${i + 1}`])))

const progress = useProgress()
const exercise = computed(() => Boolean(exerciseById(props.stage)))
const record = computed(() => (exercise.value ? progress.exercise(props.stage) : progress.stage(props.stage)))
/** 看过答案、已经到了上限：剩下的星拿不到了，不再标「下一颗」。 */
const full = computed(() => record.value.answerViewed && record.value.stars.length >= MAX_STARS_AFTER_ANSWER)

const rules = computed(() => (props.unordered ? '先拿到第 1 颗，另外两颗才算数；第 2、3 颗不分先后。' : '') + props.note)

const cards = computed(() => {
  const earned = record.value.stars
  const next = props.unordered || full.value ? -1 : props.stars.findIndex((_, i) => !earned.includes(i))
  return props.stars.map((text, i) => ({
    text,
    head: props.heads[i] ?? '',
    slot: `star${i + 1}`,
    earned: earned.includes(i),
    next: i === next,
  }))
})
</script>

<template>
  <section class="hg-goals" :class="{ 'is-detailed': detailed }" aria-label="三颗星怎么拿">
    <p class="hg-goals__title">三颗星怎么拿</p>
    <ol class="hg-goals__list">
      <li v-for="(card, i) in cards" :key="i" class="hg-goals__card" :class="{ 'is-earned': card.earned, 'is-next': card.next }">
        <p class="hg-goals__top">
          <span v-if="unordered" class="hg-goals__stars"><span aria-hidden="true">★</span><span class="hg-goals__nth">第 {{ i + 1 }} 颗</span></span>
          <span v-else class="hg-goals__stars" role="img" :aria-label="`第 ${i + 1} 颗星`"><span v-for="k in cards.length" :key="k" :class="{ 'is-off': k > i + 1 }">{{ k > i + 1 ? '☆' : '★' }}</span></span>
          <span v-if="card.earned" class="hg-goals__state">✓ 已拿到</span>
          <span v-else-if="card.next" class="hg-goals__state">下一颗</span>
        </p>
        <p class="hg-goals__head"><RichText :text="card.head" /></p>
        <p class="hg-goals__text"><RichText :text="card.text" /></p>
        <div v-if="$slots[card.slot]" class="hg-goals__detail"><slot :name="card.slot" /></div>
      </li>
    </ol>
    <p v-if="rules" class="hg-goals__note"><RichText :text="rules" /></p>
  </section>
</template>

<style scoped>
.hg-goals {
  container-type: inline-size;
  margin: 20px 0;
}

.hg-goals p {
  margin: 0;
}

.hg-goals .hg-goals__title {
  margin-bottom: 10px;
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: var(--hg-text-card-title);
  font-weight: 700;
}

.hg-goals__list {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.is-detailed .hg-goals__list {
  grid-template-columns: minmax(0, 1fr);
}

/* 只用底色和很浅的影子分出卡片，不画边框和分隔线 */
.hg-goals__card {
  margin: 0;
  padding: 16px 18px 18px;
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: 0 1px 2px rgb(15 23 42 / 6%), 0 6px 18px rgb(15 23 42 / 6%);
  color: var(--hg-ink-2);
}

.hg-goals__card.is-next {
  background: var(--hg-accent-soft);
}

.hg-goals__card.is-earned {
  background: color-mix(in srgb, var(--hg-amber) 12%, var(--hg-surface));
}

.hg-goals__top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: 28px;
}

.hg-goals__stars {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  color: var(--hg-amber);
  font-size: 20px;
  line-height: 1.4;
}

.hg-goals__stars .is-off {
  color: var(--hg-idle);
}

.hg-goals__nth {
  margin-left: 4px;
  color: var(--hg-amber-ink);
  font-size: 14px;
  font-weight: 700;
}

.hg-goals__state {
  flex: none;
  color: var(--hg-accent-ink);
  font-size: 13px;
  font-weight: 700;
}

.is-earned .hg-goals__state {
  color: var(--hg-amber-ink);
}

.hg-goals .hg-goals__head {
  margin-top: 6px;
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: 17px;
  font-weight: 700;
  line-height: 1.5;
}

.hg-goals .hg-goals__text {
  margin-top: 4px;
  font-size: 15px;
  line-height: 1.7;
}

.hg-goals__detail {
  margin-top: 10px;
  font-size: 15px;
  line-height: 1.7;
}

.hg-goals__detail :deep(p),
.hg-goals__detail :deep(ul) {
  margin: 6px 0 0;
}

.hg-goals .hg-goals__note {
  margin-top: 10px;
  color: var(--hg-ink-3);
  font-size: 14px;
}

@container (max-width: 600px) {
  .hg-goals__list {
    grid-template-columns: minmax(0, 1fr);
    gap: 10px;
  }
  .hg-goals__card {
    padding: 14px 16px 16px;
  }
}
</style>

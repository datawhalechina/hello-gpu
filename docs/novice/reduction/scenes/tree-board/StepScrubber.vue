<script setup lang="ts">
/** 货架板单步时的阶段跳转条：[放货架] → [s=1] → … → [汇总 out]，点一下跳到那一段的第一拍。 */
import type { StepJumpAnchor } from '../../stepDetail.ts'

defineProps<{
  anchors: readonly StepJumpAnchor[]
  /** 当前所在那一段的 key */
  currentKey: string | null
  /** 当前第几拍（0 起）和一共几拍 */
  index: number
  count: number
}>()

const emit = defineEmits<{ jump: [beatIndex: number] }>()
</script>

<template>
  <div class="tb__scrubber" role="group" aria-label="单步阶段快速跳转">
    <span class="tb__scrub-lbl">跳到阶段：</span>
    <div class="tb__scrub-pills">
      <template v-for="(anc, idx) in anchors" :key="anc.key">
        <span v-if="idx > 0" class="tb__scrub-arrow" aria-hidden="true">→</span>
        <button
          type="button"
          class="tb__scrub-pill"
          :class="{
            'is-current': currentKey === anc.key,
            'is-past': index > anc.endBeatIndex,
            'is-race': anc.hasRace,
          }"
          @click="emit('jump', anc.beatIndex)"
        >{{ anc.label }}</button>
      </template>
    </div>
    <span class="tb__scrub-pos">第 {{ index + 1 }} / {{ count }} 拍</span>
  </div>
</template>

<style scoped>
.tb__scrubber {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
}

.tb__scrub-lbl {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.tb__scrub-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 3px;
}

.tb__scrub-arrow {
  color: var(--hg-idle);
  font-family: var(--hg-font-mono);
  font-size: 10px;
}

.tb__scrub-pill {
  padding: 2px 9px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
  cursor: pointer;
}

.tb__scrub-pill:hover { border-color: var(--hg-accent); }

.tb__scrub-pill.is-past {
  border-color: color-mix(in srgb, var(--hg-accent) 45%, var(--hg-border));
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__scrub-pill.is-current {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.tb__scrub-pill.is-race {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.tb__scrub-pos {
  margin-left: auto;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 600;
}
</style>

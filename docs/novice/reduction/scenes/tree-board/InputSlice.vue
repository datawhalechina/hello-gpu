<script setup lang="ts">
/** 第 1 层：这一组从显存 a 里读的那一片（放货架那一拍亮起，标出两支小队各搬哪一半）。 */
import type { BlockStepDetail } from '../../stepDetail.ts'

defineProps<{
  detail: BlockStepDetail
  /** 这一组的线程数 */
  blockDim: number
  /** 这一组有几支小队 */
  waves: number
}>()
</script>

<template>
  <section
    class="tb__global-a"
    :class="{ 'is-loading': detail.phaseKind === 'load-a' }"
    aria-label="显存输入数组 a"
  >
    <div class="tb__a-half">
      <span class="tb__a-tag">显存 a[{{ detail.aSlice.start }}..{{ detail.aSlice.start + Math.min(31, blockDim - 1) }}]</span>
      <span class="tb__a-vals">
        {{ detail.aSlice.firstVals[0] }}, {{ detail.aSlice.firstVals[1] }} … {{ detail.aSlice.firstVals[detail.aSlice.firstVals.length - 1] }}
      </span>
      <span v-if="detail.phaseKind === 'load-a'" class="tb__a-drop">↓ 小队 0 整队搬入左半区 ↓</span>
    </div>
    <div class="tb__a-half" :class="{ 'is-unused': waves <= 1 }">
      <template v-if="waves > 1">
        <span class="tb__a-tag">显存 a[{{ detail.aSlice.start + 32 }}..{{ detail.aSlice.end }}]</span>
        <span class="tb__a-vals">
          {{ detail.aSlice.secondVals[0] }}, {{ detail.aSlice.secondVals[1] }} … {{ detail.aSlice.secondVals[detail.aSlice.secondVals.length - 1] }}
        </span>
        <span v-if="detail.phaseKind === 'load-a'" class="tb__a-drop">↓ 小队 1 整队搬入右半区 ↓</span>
      </template>
      <span v-else class="tb__a-tag">本组仅 32 线程（无第 2 小队）</span>
    </div>
  </section>
</template>

<style scoped>
.tb__global-a {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  padding: 8px 12px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: 10px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.tb__global-a.is-loading {
  border-style: solid;
  border-color: var(--blk);
  background: color-mix(in srgb, var(--blk-soft) 45%, var(--hg-surface));
}

.tb__a-half {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 4px 8px;
}

.tb__a-half.is-unused { color: var(--hg-ink-3); }

.tb__a-tag {
  color: var(--hg-ink-2);
  font-weight: 700;
}

.tb__a-vals { color: var(--hg-ink-3); }

.tb__a-drop {
  width: 100%;
  color: var(--hg-accent-ink);
  font-weight: 700;
  text-align: center;
  animation: tb-drop-pulse 700ms ease-in-out infinite alternate;
}

@keyframes tb-drop-pulse {
  from { opacity: 0.72; transform: translateY(-1px); }
  to { opacity: 1; transform: translateY(2px); }
}

@media (prefers-reduced-motion: reduce) {
  .tb__a-drop { animation: none; }
}

@media (max-width: 680px) {
  .tb__global-a {
    grid-template-columns: 1fr;
    gap: 10px;
  }
}
</style>

<script setup lang="ts">
/** 多组启动时货架板顶上的一栏：选看哪一组（block），切换「单组显微镜 / 双组同屏并行」。 */
import type { ShelfView } from '../../challenge.ts'
import { groupVars } from './views.ts'

defineProps<{
  shelves: readonly ShelfView[]
  activeBlock: number
  multiMode: 'single' | 'dual'
  /** 一共派了几组 */
  grid: number
  /** 每一组这一拍在做什么（单步或按段看时才有；null 表示不显示） */
  phaseLabels: readonly (string | null)[]
}>()

const emit = defineEmits<{
  pick: [block: number]
  mode: [mode: 'single' | 'dual']
}>()
</script>

<template>
  <div class="tb__top">
    <div class="tb__blocks" role="group" aria-label="选择或对比不同的线程组">
      <template v-for="(s, b) in shelves" :key="s.block">
        <span v-if="b > 0" class="tb__sep" title="不同 block 之间没有 __syncthreads()">┆ 组间无同步 ┆</span>
        <button
          type="button"
          class="tb__pick-btn"
          :style="groupVars(s.block)"
          :aria-pressed="multiMode === 'single' && s.block === activeBlock"
          :disabled="multiMode === 'dual'"
          @click="emit('pick', s.block)"
        >
          <span class="tb__dot" />
          <span>block {{ s.block }} 车间</span>
          <span v-if="phaseLabels[b] != null" class="tb__pick-live">
            {{ phaseLabels[b] }}
          </span>
        </button>
      </template>
    </div>

    <div v-if="grid >= 2" class="tb__view-switch" role="group" aria-label="多组观察视角">
      <button type="button" class="tb__mode-btn" :aria-pressed="multiMode === 'single'" @click="emit('mode', 'single')">单组显微镜</button>
      <button type="button" class="tb__mode-btn" :aria-pressed="multiMode === 'dual'" @click="emit('mode', 'dual')">双组同屏并行</button>
    </div>
  </div>
</template>

<style scoped src="./common.css"></style>

<style scoped>
.tb__top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.tb__blocks {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.tb__sep {
  padding: 2px 7px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-3);
  font-size: 11px;
}

.tb__pick-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 32px;
  padding: 0 11px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.tb__pick-btn[aria-pressed='true'] {
  border-color: var(--blk);
  background: var(--blk-soft);
  color: var(--hg-ink);
}

.tb__pick-btn:disabled {
  opacity: 0.65;
  cursor: default;
}

.tb__pick-live {
  padding: 1px 6px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-size: 10.5px;
}

.tb__view-switch {
  display: inline-flex;
  padding: 3px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  gap: 2px;
}

.tb__mode-btn {
  min-height: 28px;
  padding: 0 10px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-tag);
  background: transparent;
  color: var(--hg-ink-2);
  font: inherit;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}

.tb__mode-btn[aria-pressed='true'] {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
}
</style>

<script setup lang="ts">
/**
 * 手机上的逐拍浮动控制条（只在窄屏出现）：单步时，上面的控制条和阶段跳转条滚出屏幕以后，
 * 「← 上一拍 / 第几拍 / 下一拍 →」吸在屏幕底部，读者看着货架和算式也能往下走，不用来回滑。
 * 它在货架板里占一行位置（放在最后），只是没滚到时看不见，所以出现、消失都不会让页面跳。
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'

defineProps<{
  /** 当前第几拍（0 起）和一共几拍 */
  index: number
  count: number
  /** 这一拍在做什么（例如「第 1 轮 · 货架两两相加」） */
  label: string
}>()

const emit = defineEmits<{ jump: [index: number] }>()

const el = ref<HTMLElement | null>(null)
const shown = ref(false)
let raf = 0

/** 页面顶上吸住的那一栏（关卡状态栏）的下边缘；没有就是 0 */
function topEdge(): number {
  for (const node of document.elementsFromPoint(window.innerWidth / 2, 1)) {
    const pos = getComputedStyle(node).position
    if (pos === 'sticky' || pos === 'fixed') return node.getBoundingClientRect().bottom
  }
  return 0
}

/** 货架板顶上的控制（阶段跳转条）已经滚到状态栏下面、货架板还在屏幕上时才显示 */
function update() {
  raf = 0
  const board = el.value?.closest<HTMLElement>('.tb')
  const head = board?.querySelector<HTMLElement>('.tb__scrubber')
  if (!board || !head) {
    shown.value = false
    return
  }
  const edge = topEdge()
  shown.value = head.getBoundingClientRect().bottom < edge && board.getBoundingClientRect().bottom > edge + 80
}

function schedule() {
  if (!raf) raf = requestAnimationFrame(update)
}

onMounted(() => {
  window.addEventListener('scroll', schedule, { passive: true })
  window.addEventListener('resize', schedule)
  schedule()
})

onBeforeUnmount(() => {
  window.removeEventListener('scroll', schedule)
  window.removeEventListener('resize', schedule)
  if (raf) cancelAnimationFrame(raf)
})
</script>

<template>
  <div ref="el" class="tb__dock" :class="{ 'is-shown': shown }" role="group" aria-label="逐拍单步（浮动控制条）">
    <button type="button" class="tb__dock-btn" :disabled="index <= 0" @click="emit('jump', index - 1)">← 上一拍</button>
    <span class="tb__dock-pos">
      <strong class="tb__dock-num">第 {{ index + 1 }}/{{ count }} 拍</strong>
      <span v-if="label" class="tb__dock-label">{{ label }}</span>
    </span>
    <button type="button" class="tb__dock-btn is-primary" :disabled="index >= count - 1" @click="emit('jump', index + 1)">下一拍 →</button>
  </div>
</template>

<style scoped>
/* 桌面不出现：上面的控制条和货架离得近 */
.tb__dock {
  display: none;
}

@media (max-width: 680px) {
  .tb__dock {
    position: sticky;
    bottom: 8px;
    z-index: 6;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px;
    border: var(--hg-border-width) solid var(--hg-border-strong);
    border-radius: var(--hg-radius-control);
    background: var(--hg-surface);
    box-shadow: 0 6px 18px rgb(0 0 0 / 0.18);
    visibility: hidden;
    opacity: 0;
    transition: opacity 150ms ease-out, visibility 150ms;
  }

  .tb__dock.is-shown {
    visibility: visible;
    opacity: 1;
  }
}

@media (max-width: 680px) and (prefers-reduced-motion: reduce) {
  .tb__dock {
    transition: none;
  }
}

.tb__dock-btn {
  flex: none;
  min-height: 40px;
  padding: 0 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.tb__dock-btn.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.tb__dock-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.tb__dock-pos {
  display: flex;
  flex: 1;
  flex-direction: column;
  align-items: center;
  min-width: 0;
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  line-height: 1.35;
  text-align: center;
}

.tb__dock-num {
  white-space: nowrap;
}

.tb__dock-label {
  max-width: 100%;
  overflow: hidden;
  color: var(--hg-ink-3);
  font-size: 10.5px;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>

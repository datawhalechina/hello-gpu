<script setup lang="ts">
/** 自己会动的画面旁边的圆按钮：暂停和继续。label 说的是画面在做什么，例如「滚动」「播放」。 */
defineProps<{ label: string }>()
const paused = defineModel<boolean>({ required: true })
</script>

<template>
  <button type="button" class="hg-pause" :aria-label="(paused ? '继续' : '暂停') + label" @click="paused = !paused">
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
      <path :d="paused ? 'M8 5.5v13l10.5-6.5z' : 'M7.5 5.5h3v13h-3zM13.5 5.5h3v13h-3z'" />
    </svg>
  </button>
</template>

<style scoped>
.hg-pause {
  display: grid;
  flex: none;
  place-items: center;
  width: 44px;
  height: 44px;
  padding: 0;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-ink) 18%, transparent);
  border-radius: 50%;
  background: color-mix(in srgb, var(--hg-surface) 62%, transparent);
  color: var(--hg-ink);
  cursor: pointer;
  transition: border-color var(--motion-fast) var(--motion-ease-out);
}

.hg-pause:hover {
  border-color: color-mix(in srgb, var(--hg-ink) 42%, transparent);
}

.hg-pause:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 3px;
}

.hg-pause svg {
  fill: currentColor;
}
</style>

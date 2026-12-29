<script setup lang="ts">
/** 陪学小窗里的小图标，线条粗细一致，颜色跟着文字。 */
defineProps<{ name: keyof typeof PATHS; size?: number }>()
</script>

<script lang="ts">
export const PATHS = {
  point: 'M9 14V5.8a1.6 1.6 0 0 1 3.2 0V11m0-1.2a1.6 1.6 0 0 1 3.2 0V12m0-.8a1.6 1.6 0 0 1 3.2 0v4.1c0 3.2-2.4 5.7-5.6 5.7h-.9c-1.8 0-3.2-.8-4.2-2.2l-2.6-3.7a1.5 1.5 0 0 1 2.4-1.8L9 14.8',
  knob: 'M12 20.5a8.5 8.5 0 1 0 0-17 8.5 8.5 0 0 0 0 17zM12 12l3.6-4.6',
  read: 'M12 6.6C10 5.2 7 4.7 4 5.1v13c3-.4 6 .1 8 1.5 2-1.4 5-1.9 8-1.5v-13c-3-.4-6 .1-8 1.5zm0 0v13',
  search: 'M10.5 17a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13zm5-1.5L20 20',
  close: 'm6.5 6.5 11 11m0-11-11 11',
  mini: 'M6 12h12',
  open: 'M14 4.5h5.5V10M10 19.5H4.5V14M19 5l-6 6M5 19l6-6',
  settings: 'M4 8h8m5 0h3M4 16h3m5 0h8M14.5 5.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zm-5 8a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z',
  plus: 'M12 5.5v13M5.5 12h13',
  send: 'M12 19V5.5m-5.5 5.3L12 5.3l5.5 5.5',
  stop: 'M8.5 8.5h7v7h-7z',
  walk: 'M6 21V4m0 1h11.5l-2.2 3.8 2.2 3.8H6',
  quiz: 'M9.2 9.2a2.9 2.9 0 1 1 4.3 2.5c-.9.5-1.5 1.1-1.5 2.2m0 3.1v.1M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z',
  stuck: 'M9 18h6m-5 3h4M12 3a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.3 1.1 2.2h5c0-.9.4-1.6 1.1-2.2A6 6 0 0 0 12 3z',
  here: 'M2.8 12S6.2 5.8 12 5.8 21.2 12 21.2 12 17.8 18.2 12 18.2 2.8 12 2.8 12zm9.2 2.6a2.6 2.6 0 1 0 0-5.2 2.6 2.6 0 0 0 0 5.2z',
  out: 'M9 6H5.5v12.5H18V15M13 5h6v6m0-6-8 8',
  play: 'M8 5.5v13l10.5-6.5z',
  past: 'M4.2 12.8A8 8 0 1 0 6 6.8L4 9m0-4.5V9h4.5M12 8v4.4l3 1.8',
  chat: 'M20 11.5c0 3.9-3.6 7-8 7-1 0-2-.2-2.9-.5L4.5 19.5l1.3-3.4A6.5 6.5 0 0 1 4 11.5c0-3.9 3.6-7 8-7s8 3.1 8 7z',
  back: 'M9.5 6.5 4.5 11.5l5 5M5 11.5h9a5.5 5.5 0 0 1 5.5 5.5v1',
} as const
</script>

<template>
  <svg :width="size ?? 18" :height="size ?? 18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path :d="PATHS[name]" :fill="name === 'stop' || name === 'play' ? 'currentColor' : 'none'" />
  </svg>
</template>

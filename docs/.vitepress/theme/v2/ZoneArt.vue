<script setup lang="ts">
/**
 * 三个区域的立体小插画：浏览器开不了 WebGL 时，代替 3D 浮岛（home/ZoneIsland.vue）。
 * 都由同一种方块搭成：新手村是矮房子，铸造城是高低的烟囱和厂房，
 * 试炼场是一层层往上的山，山顶插旗。亮着的方块轮流闪，减弱动效下停住。
 * 颜色跟着最近的 [data-zone]，亮暗都从 token 混出来；纯装饰，读屏不念。
 */
import { computed } from 'vue'

const props = defineProps<{ zone: string }>()

/** 每格的高度（单位是方块的半个宽）；0 是一块平地。 */
const HEIGHTS: Record<string, number[][]> = {
  novice: [
    [0, 1.3, 0, 0, 1.3, 0],
    [0, 1.3, 0, 0, 0, 0],
    [0, 0, 0, 2, 2, 0],
    [1.3, 0, 0, 2, 2, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 1.3, 1.3, 0, 1.3, 0],
  ],
  forge: [
    [3.6, 0, 3, 0, 2.4, 0],
    [1.2, 1.2, 1.2, 1.2, 1.2, 0],
    [1.2, 1.2, 1.2, 1.2, 1.2, 0],
    [0, 0, 0, 0, 0, 0],
    [0.9, 0.9, 0, 0.9, 0.9, 0],
    [0, 0, 0, 0, 0, 0],
  ],
  trial: [
    [0.6, 1.4, 1.4, 1.4, 0.6, 0],
    [1.4, 3, 3, 3, 1.4, 0.6],
    [1.4, 3, 5, 3, 1.4, 0.6],
    [1.4, 3, 3, 2.2, 1.4, 0],
    [0.6, 1.4, 1.4, 1.4, 0.6, 0],
    [0, 0.6, 0.6, 0, 0, 0],
  ],
}
/** 亮着的方块：[行, 列]。 */
const LIT: Record<string, [number, number][]> = {
  novice: [[0, 1], [3, 0], [3, 4], [5, 2], [0, 4]],
  forge: [[0, 0], [0, 2], [0, 4], [4, 1], [4, 3]],
  trial: [[2, 2], [3, 3], [4, 3], [5, 2]],
}

const W = 15
const H = 8
const BASE = 0.35
const pts = (list: [number, number][]) => list.map(([x, y]) => `${x},${Math.round(y * 10) / 10}`).join(' ')

const boxes = computed(() => {
  const heights = HEIGHTS[props.zone] ?? HEIGHTS.novice
  const lit = LIT[props.zone] ?? []
  return heights.flatMap((row, i) => row.map((h, j) => {
    const x = 100 + (j - i) * W
    const y = 48 + (i + j) * H
    const up = (h + BASE) * W * 0.8
    const top = y - up
    const order = lit.findIndex(([a, b]) => a === i && b === j)
    return {
      key: `${i}-${j}`,
      depth: i + j,
      flat: h === 0,
      order,
      top: pts([[x, top - H], [x + W, top], [x, top + H], [x - W, top]]),
      left: pts([[x - W, top], [x, top + H], [x, y + H], [x - W, y]]),
      right: pts([[x + W, top], [x, top + H], [x, y + H], [x + W, y]]),
      x,
      topY: top,
    }
  })).sort((a, b) => a.depth - b.depth)
})
const flag = computed(() => (props.zone === 'trial' ? boxes.value.find((b) => b.key === '2-2') : undefined))
</script>

<template>
  <svg class="hg-zart" viewBox="4 -6 192 148" aria-hidden="true">
    <g
      v-for="b in boxes"
      :key="b.key"
      :class="{ 'is-flat': b.flat, 'is-lit': b.order >= 0 }"
      :style="b.order >= 0 ? { '--i': b.order } : undefined"
    >
      <polygon class="z-left" :points="b.left" />
      <polygon class="z-right" :points="b.right" />
      <polygon class="z-top" :points="b.top" />
    </g>
    <g v-if="flag" class="z-flag">
      <path :d="`M${flag.x} ${flag.topY}V${flag.topY - 26}`" />
      <path class="z-cloth" :d="`M${flag.x} ${flag.topY - 26}l17 5.5-17 5.5z`" />
    </g>
  </svg>
</template>

<style scoped>
.hg-zart {
  --z: var(--hg-accent-2);
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}

.hg-zart polygon {
  stroke-width: 0.6;
  stroke-linejoin: round;
  stroke: color-mix(in srgb, var(--z) 34%, var(--hg-surface));
}

.z-top { fill: color-mix(in srgb, var(--z) 16%, var(--hg-surface)); }
.z-left { fill: color-mix(in srgb, var(--z) 34%, var(--hg-surface)); }
.z-right { fill: color-mix(in srgb, var(--z) 52%, var(--hg-surface)); }

.is-flat .z-top { fill: color-mix(in srgb, var(--z) 7%, var(--hg-surface)); }
.is-flat .z-left { fill: color-mix(in srgb, var(--z) 18%, var(--hg-surface)); }
.is-flat .z-right { fill: color-mix(in srgb, var(--z) 26%, var(--hg-surface)); }

.is-lit .z-top {
  fill: var(--z);
  animation: hg-zart-lit 4.8s var(--motion-ease-in-out) calc(var(--i) * 0.9s) infinite;
}

.z-flag path {
  fill: none;
  stroke: var(--hg-ink-2);
  stroke-width: 1.6;
  stroke-linecap: round;
}

.z-flag .z-cloth {
  fill: var(--hg-amber);
  stroke: none;
}

@keyframes hg-zart-lit {
  0%, 55%, 100% { fill-opacity: 1; }
  78% { fill-opacity: 0.4; }
}

@media (prefers-reduced-motion: reduce) {
  .is-lit .z-top { animation: none; }
}

[data-hg-motion='reduce'] .is-lit .z-top { animation: none; }
</style>

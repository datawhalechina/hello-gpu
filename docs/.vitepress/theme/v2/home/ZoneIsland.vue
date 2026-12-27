<script setup lang="ts">
/**
 * 一个区域的 3D 浮岛（画法在 islands.ts）。首页的三个区域用，世界地图的区域标题也用。
 *
 * 鼠标在最近的 [data-island-host]（没有就是岛自己）上移动时，岛会转过来、浮高一点，光走得快一些。
 * 浏览器开不了 WebGL 时换成 ZoneArt 的等距插画；减弱动效时只画一张静止的图。纯装饰，读屏不念。
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'
import ZoneArt from '../ZoneArt.vue'
import { useScene } from './useScene.ts'
import type { IslandHandle, ZoneId } from './islands.ts'

const props = defineProps<{ zone: string }>()

const root = ref<HTMLElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
const off = ref(false)

let island: IslandHandle | null = null
let look: (() => Parameters<IslandHandle['setLook']>[0]) | null = null
let gone = false
let still = false
let visible = false

useScene(root, {
  async start() {
    const [{ addIsland }, { readLook }] = await Promise.all([import('./islands.ts'), import('./engine.ts')])
    const el = root.value
    if (gone || !el || !canvas.value) return
    look = () => readLook(el)
    island = addIsland(canvas.value, props.zone as ZoneId, look())
    if (!island) {
      off.value = true
      return
    }
    island.setStill(still)
    island.setVisible(visible)
  },
  visible(on) {
    visible = on
    island?.setVisible(on)
  },
  still(on) {
    still = on
    island?.setStill(on)
  },
  relook() {
    if (look) island?.setLook(look())
  },
})

let host: HTMLElement | null = null
function move(event: PointerEvent) {
  if (event.pointerType === 'touch' || !root.value) return
  const box = root.value.getBoundingClientRect()
  island?.point({
    x: Math.max(-1, Math.min(1, ((event.clientX - box.left) / box.width) * 2 - 1)),
    y: Math.max(-1, Math.min(1, ((event.clientY - box.top) / box.height) * 2 - 1)),
  })
}
const leave = () => island?.point(null)

onMounted(() => {
  host = root.value?.closest<HTMLElement>('[data-island-host]') ?? root.value
  host?.addEventListener('pointermove', move)
  host?.addEventListener('pointerleave', leave)
})

onBeforeUnmount(() => {
  gone = true
  host?.removeEventListener('pointermove', move)
  host?.removeEventListener('pointerleave', leave)
  island?.destroy()
})
</script>

<template>
  <div ref="root" class="hg-island" aria-hidden="true">
    <ZoneArt v-if="off" class="hg-island__art" :zone="zone" />
    <canvas v-else ref="canvas" />
  </div>
</template>

<style scoped>
.hg-island {
  position: relative;
  display: grid;
  place-items: center;
}

.hg-island canvas {
  position: absolute;
  inset: 0;
  display: block;
  width: 100%;
  height: 100%;
  /* 岛下面的影子在画布底边前散掉，不留一条切边。 */
  -webkit-mask-image: linear-gradient(#000 86%, transparent);
  mask-image: linear-gradient(#000 86%, transparent);
}

.hg-island__art {
  width: 72%;
}
</style>

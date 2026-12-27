<script setup lang="ts">
/**
 * 首页首屏的背景：3D 的「线程之海」（画法在 sea.ts 和 engine.ts）。
 *
 * 铺满首屏，伸到透明的顶栏下面，底边化进页面的底色。画面是装饰，读屏不念；鼠标和点击由首屏那一节转进来，
 * 因为画布垫在标题和按钮下面。3D 的代码单独打包，页面打开以后才下载；下载之前、或者浏览器开不了 WebGL 时，
 * 露出来的是同一组颜色的 CSS 柔光。减弱动效时只画一张静止的图；简洁模式整个收起来。
 */
import { onBeforeUnmount, ref } from 'vue'
import Mascot from '@kit/Mascot.vue'
import { useScene } from './useScene.ts'
import type { Sea } from './sea.ts'

/** text、foot：画面上面的标题和按钮、下面的图例；画面排在它们中间，不压到字。 */
const props = defineProps<{ text: HTMLElement | null; foot: HTMLElement | null }>()

const root = ref<HTMLElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
/** wait：还没画出来；live：在动；still：一张静止的图；off：开不了 WebGL，或者浏览器中途把显卡资源收回去了。 */
const state = ref<'wait' | 'live' | 'still' | 'off'>('wait')

let sea: Sea | null = null
let look: (() => Parameters<Sea['setLook']>[0]) | null = null
let gone = false
let still = false
let visible = false
let size: ResizeObserver | null = null

/** 手机和高分屏上，画布最多按 2 倍、总共不超过六百万个像素画。 */
function resize() {
  const el = root.value
  if (!sea || !el) return
  const w = el.clientWidth
  const h = el.clientHeight
  if (!w || !h) return
  const { top } = el.getBoundingClientRect()
  const from = props.text ? (props.text.getBoundingClientRect().bottom - top) / h : 0.4
  const to = props.foot ? (props.foot.getBoundingClientRect().top - top) / h : 0.93
  sea.resize(w, h, Math.min(2, window.devicePixelRatio || 1, Math.sqrt(6e6 / (w * h))), [from, to])
  if (still) sea.still()
}

function run() {
  if (!sea) return
  if (still) sea.still()
  else if (visible) sea.play()
  else sea.pause()
  state.value = still ? 'still' : 'live'
}

useScene(root, {
  async start() {
    const [{ createSea }, { readLook }] = await Promise.all([import('./sea.ts'), import('./engine.ts')])
    const el = root.value
    if (gone || !el || !canvas.value) return
    look = () => readLook(el)
    const off = () => {
      sea = null
      state.value = 'off'
    }
    sea = createSea(canvas.value, look(), off)
    if (!sea) return off()
    size = new ResizeObserver(resize)
    size.observe(el)
    if (props.text) size.observe(props.text)
    if (props.foot) size.observe(props.foot)
    resize()
    run()
  },
  visible(on) {
    visible = on
    run()
  },
  still(on) {
    still = on
    run()
  },
  relook() {
    if (!sea || !look) return
    sea.setLook(look())
    if (still) sea.still()
  },
})

onBeforeUnmount(() => {
  gone = true
  size?.disconnect()
  sea?.destroy()
})

const place = (event: MouseEvent) => {
  const box = root.value!.getBoundingClientRect()
  return { x: event.clientX - box.left, y: event.clientY - box.top }
}

defineExpose({
  state,
  /** 鼠标移到哪；离开时传 null。 */
  point: (event: MouseEvent | null) => sea?.point(event ? place(event) : null),
  /** 从点的地方派一批活；不传就从小核脚下开始。 */
  dispatch: (event?: MouseEvent) => sea?.dispatch(event ? place(event) : undefined),
  scroll: (at: number) => sea?.scroll(at),
})
</script>

<template>
  <div ref="root" class="hg-sea" :class="`is-${state}`" aria-hidden="true">
    <canvas ref="canvas" class="hg-sea__canvas" />
    <Mascot v-if="state === 'off'" class="hg-sea__bot" :size="132" />
  </div>
</template>

<style scoped>
.hg-sea {
  overflow: hidden;
  pointer-events: none;
  background:
    radial-gradient(46% 42% at 4% 57%, color-mix(in srgb, var(--hg-scene-glow-1) 62%, transparent), color-mix(in srgb, var(--hg-scene-glow-1) 32%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-1) 9%, transparent) 70%, transparent),
    radial-gradient(40% 32% at 54% 57%, color-mix(in srgb, var(--hg-scene-glow-2) 62%, transparent), color-mix(in srgb, var(--hg-scene-glow-2) 32%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-2) 9%, transparent) 70%, transparent),
    radial-gradient(46% 42% at 97% 57%, color-mix(in srgb, var(--hg-scene-glow-3) 62%, transparent), color-mix(in srgb, var(--hg-scene-glow-3) 32%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-3) 9%, transparent) 70%, transparent);
}

.hg-sea__canvas {
  position: absolute;
  inset: 0;
  display: block;
  width: 100%;
  height: 100%;
  opacity: 0;
  transition: opacity 900ms var(--motion-ease-out);
}

.is-live .hg-sea__canvas,
.is-still .hg-sea__canvas {
  opacity: 1;
}

.is-still .hg-sea__canvas {
  transition: none;
}

.is-off .hg-sea__canvas {
  display: none;
}

.hg-sea__bot {
  position: absolute;
  top: 60%;
  left: 50%;
  transform: translateX(-50%);
}
</style>

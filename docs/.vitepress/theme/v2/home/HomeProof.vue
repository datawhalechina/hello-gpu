<script setup lang="ts">
/**
 * 首页「真卡上跑出来的数字」（画面在 lanes.ts）。标题由首页从插槽放进来。
 *
 * 大数字立在天边，三条 3D 跑道从它脚下铺到跟前，一条是一种写法。光跑到跟前就是算完一次，快慢按真卡上测的耗时等比放慢；
 * 最慢的跑完一遍时，参考解正好跑了大数字那么多遍。耗时全部来自档案条目，不手写。
 *
 * 跑道的代码快滚到时才下载。下载之前、开不了 WebGL、简洁模式时，同一个位置是三根普通的柱子；减弱动效时跑道停在
 * 参考解刚跑完一遍的样子。
 */
import { computed, onBeforeUnmount, ref } from 'vue'
import { withBase } from 'vitepress'
import PauseButton from './PauseButton.vue'
import { useScene } from './useScene.ts'
import type { Lanes } from './lanes.ts'
import type { RecordTimings } from '@course/labArchive.ts'

const props = defineProps<{ proof: RecordTimings; links: { text: string; href: string }[] }>()

/** 最慢的一种跑完一遍用几秒。 */
const RUN = 9

/** 从左到右；参考解在正中。名字拆成两截，窄屏上从中间折行。 */
const ways = [
  { key: 'naive', name: ['照公式', '直接算'], ms: props.proof.naive, hue: 1 },
  { key: 'mine', name: ['这一关的', '参考解'], ms: props.proof.mine, hue: 0 },
  { key: 'torch', name: ['PyTorch ', '自带的 SDPA'], ms: props.proof.torch, hue: 2 },
]
const slowest = Math.max(...ways.map((w) => w.ms))
/** 画面比真卡慢多少倍，取两位有效数字。 */
const slower = Number(((RUN * 1000) / slowest).toPrecision(2))

const stage = ref<HTMLElement | null>(null)
const number = ref<HTMLElement | null>(null)
const list = ref<HTMLElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
/** wait 还没画出来，live 在动，still 一张静止的图，off 不用跑道（开不了 WebGL、简洁模式）。 */
const state = ref<'wait' | 'live' | 'still' | 'off'>('wait')
const drawn = computed(() => state.value === 'live' || state.value === 'still')
const hint = computed(() => ({
  wait: '柱子越矮，算得越快。',
  off: '柱子越矮，算得越快。',
  live: `光跑到跟前，就是算完一遍。快慢按实测耗时画，放慢了约 ${slower} 倍。`,
  still: '同时开跑，参考解的光刚到跟前时，另外两种才跑到这里。',
})[state.value])
const paused = ref(false)
const counts: HTMLElement[] = []

let lanes: Lanes | null = null
let look: (() => Parameters<Lanes['setLook']>[0]) | null = null
let size: ResizeObserver | null = null
let gone = false
let near = false
let still = false
let plain = false
let visible = false

function onFrame(laps: number[], bangs: number[]) {
  // 还在跑的时候不进位，没到就不说跑完 1.0 遍；停住以后和大数字一样四舍五入。
  const stopped = still || Math.min(...laps) >= 1
  counts.forEach((el, i) => {
    const text = (stopped ? laps[i] : Math.floor(laps[i] * 10) / 10).toFixed(1)
    if (el.textContent !== text) el.textContent = text
    const scale = `scale(${(1 + bangs[i] * 0.28).toFixed(2)})`
    if (el.style.transform !== scale) el.style.transform = scale
  })
}

/** 镜头照着页面摆：天边在数字脚下，跑道最近的一头和三栏字对齐。 */
function resize() {
  const el = canvas.value
  if (!lanes || !el || !list.value || !number.value) return
  const w = el.clientWidth
  const h = el.clientHeight
  if (!w || !h) return
  const { top } = el.getBoundingClientRect()
  const row = list.value.getBoundingClientRect()
  const digits = number.value.getBoundingClientRect()
  // 高分屏上最多按 2 倍、总共不超过三百五十万个像素画。
  lanes.resize(w, h, Math.min(2, window.devicePixelRatio || 1, Math.sqrt(3.5e6 / (w * h))), {
    inner: row.width,
    gap: parseFloat(getComputedStyle(list.value).columnGap),
    // 天边藏在数字的下半截后面：跑道最远的一头化在雾里，看起来就是从数字脚下出来的。
    horizon: digits.bottom - top - digits.height * 0.4,
    near: row.top - top - 52,
  })
  if (still) lanes.still()
}

function run() {
  if (!lanes) return
  if (still) lanes.still()
  else if (visible && !paused.value) lanes.play()
  else lanes.pause()
  state.value = plain ? 'off' : still ? 'still' : 'live'
}

async function open() {
  if (!near || plain || lanes) return
  const [{ createLanes }, { readLook }] = await Promise.all([import('./lanes.ts'), import('./engine.ts')])
  const el = stage.value
  if (gone || lanes || !el || !canvas.value) return
  look = () => readLook(el)
  const lost = () => {
    lanes = null
    state.value = 'off'
  }
  lanes = createLanes(canvas.value, { look: look(), times: ways.map((w) => w.ms), hues: ways.map((w) => w.hue), run: RUN, onFrame, lost })
  if (!lanes) return lost()
  size = new ResizeObserver(resize)
  size.observe(el)
  resize()
  run()
}

useScene(stage, {
  start() {
    near = true
    void open()
  },
  visible(on) {
    visible = on
    run()
  },
  still(on) {
    still = on
    plain = !!stage.value?.closest('.is-plain')
    if (plain) state.value = 'off'
    void open()
    run()
  },
  relook() {
    if (!lanes || !look) return
    lanes.setLook(look())
    if (still) lanes.still()
  },
})

onBeforeUnmount(() => {
  gone = true
  size?.disconnect()
  lanes?.destroy()
})

function onPoint(e: PointerEvent) {
  if (e.pointerType === 'touch') return
  const box = stage.value!.getBoundingClientRect()
  const on = e.type !== 'pointerleave'
  lanes?.point(on ? ((e.clientX - box.left) / box.width) * 2 - 1 : 0, on ? ((e.clientY - box.top) / box.height) * 2 - 1 : 0)
}
function toggle(on: boolean) {
  paused.value = on
  run()
}
</script>

<template>
  <div class="hg-proof" :class="[`is-${state}`, { 'is-drawn': drawn }]">
    <div ref="stage" class="hg-proof__stage" @pointermove="onPoint" @pointerleave="onPoint">
      <canvas ref="canvas" class="hg-proof__canvas" aria-hidden="true" />
      <header class="hg-proof__head">
        <slot />
      </header>
      <p ref="number" class="hg-proof__times">{{ (proof.naive / proof.mine).toFixed(1) }}<i>×</i></p>
      <ul ref="list" class="hg-proof__ways">
        <li v-for="(w, i) in ways" :key="w.key" :class="`is-${w.key}`" :style="{ '--w': w.ms / slowest }">
          <span class="hg-proof__bar" aria-hidden="true"><i /></span>
          <span class="hg-proof__name"><span v-for="part in w.name" :key="part">{{ part }}</span></span>
          <strong class="hg-proof__ms">{{ w.ms.toFixed(2) }} <small>ms</small></strong>
          <span class="hg-proof__laps" aria-hidden="true">跑完 <b :ref="(el) => { if (el) counts[i] = el as HTMLElement }">{{ (slowest / w.ms).toFixed(1) }}</b> 遍</span>
        </li>
      </ul>
    </div>

    <div class="hg-proof__foot">
      <p class="hg-proof__cond">
        <span class="hg-proof__key">
          {{ hint }}
        </span>
        <span class="hg-proof__facts">
          <span>GPU 耗时的中位数 · </span><span>{{ proof.device }} · </span><span>ROCm {{ proof.rocm }} · </span><span>{{ proof.date }} 实测</span>
        </span>
      </p>
      <p class="hg-proof__links">
        <a v-for="l in links" :key="l.text" :href="withBase(l.href)">
          {{ l.text }}
          <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
        </a>
      </p>
      <!-- 画面还没出来时先占住位置，免得按钮出来时把链接推开。 -->
      <PauseButton v-if="state === 'live' || state === 'wait'" :class="{ 'is-waiting': state === 'wait' }" :model-value="paused" label="播放" @update:model-value="toggle" />
    </div>
  </div>
</template>

<style scoped>
/* ---------- 舞台：铺满屏幕宽；标题在上，数字立在天边，跑道从它脚下铺到三栏字跟前 ---------- */

.hg-proof__stage {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  margin: 0 calc(50% - 50vw);
  padding: 0 calc(50vw - 50%);
}

.hg-proof__canvas {
  position: absolute;
  z-index: -1;
  top: -60px;
  left: 0;
  width: 100%;
  height: calc(100% + 60px);
  opacity: 0;
  pointer-events: none;
  transition: opacity 700ms var(--motion-ease-out);
}

.is-drawn .hg-proof__canvas {
  opacity: 1;
}

.hg-proof__head {
  text-align: center;
}

.hg-proof__head :deep(p) {
  margin-inline: auto;
  text-wrap: balance;
}

.hg-proof__times {
  margin: 26px 0 0;
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: clamp(96px, 11vw, 156px);
  font-weight: 700;
  line-height: 0.86;
  letter-spacing: -0.05em;
}

.hg-proof__times i {
  margin-left: 0.06em;
  font-size: 0.62em;
  font-style: normal;
  vertical-align: 0.06em;
}

.hg-proof__ways {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 2px 72px;
  width: 100%;
  /* 跑道占的地方；屏幕矮就短一点。 */
  margin: clamp(220px, 34svh, 330px) 0 0;
  padding: 0;
  list-style: none;
}

/* 名字、耗时、遍数三行，三栏各行对齐；名字折成两行时另外两栏跟着让位。 */
.hg-proof__ways li {
  position: relative;
  display: grid;
  grid-row: span 3;
  grid-template-rows: subgrid;
  justify-items: center;
  align-items: end;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
  text-align: center;
}

.hg-proof__name span,
.hg-proof__facts span {
  display: inline-block;
  white-space: pre;
}

.hg-proof__ways .is-mine .hg-proof__name {
  color: var(--hg-ink);
  font-weight: 600;
}

.hg-proof__ms {
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: 30px;
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  line-height: 1.3;
}

.hg-proof__ms small {
  font-size: 0.6em;
  font-weight: 600;
}

.hg-proof__laps b {
  display: inline-block;
  color: var(--hg-ink);
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  /* 每遍跑完会跳一下，单独一层，不用重画旁边的字。 */
  will-change: transform;
}

/* 没有跑道时不说跑了几遍；还在下载时先占住这一行。 */
.is-wait .hg-proof__laps {
  visibility: hidden;
}

.is-off .hg-proof__laps {
  display: none;
}

/* 没有跑道时，三栏字上面各站一根柱子，占的就是跑道的位置。 */
.hg-proof__bar {
  position: absolute;
  bottom: calc(100% + 18px);
  width: min(100%, 128px);
  height: clamp(170px, 27svh, 270px);
}

.is-drawn .hg-proof__bar {
  display: none;
}

.hg-proof__bar i {
  position: absolute;
  inset: auto 0 0;
  height: calc(var(--w) * 100%);
  border-radius: 8px 8px 0 0;
  background: linear-gradient(color-mix(in srgb, var(--hg-ink) 22%, transparent), color-mix(in srgb, var(--hg-ink) 9%, transparent));
}

.is-mine .hg-proof__bar i {
  background: linear-gradient(var(--hg-accent-2), color-mix(in srgb, var(--hg-accent-2) 45%, transparent));
}

/* ---------- 下面一行：怎么看、测的条件，右边是链接和暂停 ---------- */

.hg-proof__foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px 28px;
  margin-top: 34px;
}

.hg-proof__cond {
  display: grid;
  flex: 1 1 420px;
  gap: 4px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.hg-proof__key {
  color: var(--hg-ink);
  font-size: 15px;
}

.hg-proof__links {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 28px;
  margin: 0;
}

.hg-proof__links a {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border-radius: var(--hg-radius-control);
  color: var(--hg-ink);
  font-size: 16px;
  font-weight: 600;
  text-decoration: none;
}

.hg-proof__links a:hover {
  text-decoration: underline;
  text-underline-offset: 4px;
}

.hg-proof__links a:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 3px;
}

.hg-proof__links svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: transform var(--motion-fast) var(--motion-ease-out);
}

.hg-proof__links a:hover svg {
  transform: translateX(3px);
}

.is-waiting {
  visibility: hidden;
}

/* 窄一点就分两行：说明占满一行，下面左边是链接、右边是暂停。 */
@media (max-width: 1023px) {
  .hg-proof__cond {
    flex-basis: 100%;
  }

  .hg-proof__links {
    flex: 1;
  }
}

@media (max-width: 767px) {
  .hg-proof__ways {
    column-gap: 14px;
    margin-top: 250px;
  }

  .hg-proof__ways li {
    font-size: 14px;
  }

  .hg-proof__bar {
    height: 200px;
  }

  .hg-proof__ms {
    font-size: 24px;
  }
}
</style>

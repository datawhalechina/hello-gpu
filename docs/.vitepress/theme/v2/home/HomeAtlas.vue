<script setup lang="ts">
/**
 * 首页「GPU 图谱」：往下滚，一张显卡从整卡一路拆到一个 WGP。标题由首页从插槽放进来。
 * 滚到哪里画到哪里在 atlasPath.ts；画面在 atlas.ts，快滚到时才下载。
 *
 * 平时这一节钉在屏幕上走完六层。减弱动效、简洁模式、省流量、屏幕太矮、没有脚本、图片下载不了时，同样的六段话排成
 * 一格一格的图文。用哪一种由下面的 CSS 决定（舞台是不是 sticky），脚本照着读，两边不会对不上。
 *
 * 参数来自 hardware.json（homeAtlas.data.ts），相关的关卡来自 outline.json，都不手写。
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import PauseButton from './PauseButton.vue'
import { useScene } from './useScene.ts'
import { layerAt, LENGTH, stopAt } from './atlasPath.ts'
import type { Atlas, Box } from './atlas.ts'
import { data as f } from '@course/homeAtlas.data.ts'
import { isPublished, stageById, stageHref } from '@course/outline.ts'

/** 标注写在哪里：横竖都以画面的宽为 1，画面正中是原点，y 朝上；最后一项是字在这个点的哪一边。 */
type Spot = readonly [number, number, 'left' | 'right' | 'up' | 'down']
interface Mark {
  /** 指着模型上的哪一点（scripts/gpu-card/card.py 的 ANCHORS）。 */
  at: string
  name: string
  value?: string
  wide: Spot
  /** 画面窄的时候只标要紧的，没写的不出现。 */
  narrow?: Spot
}
interface Layer {
  /** 图文版里用的小图。 */
  shot: string
  name: string
  title: string
  text: string
  /** 哪一关讲这个。 */
  stage?: string
  marks: Mark[]
}

const layers: Layer[] = [
  {
    shot: 'card', name: '整卡', title: `一张 ${f.device}`,
    text: '教程里的 GPU 耗时，都是在这款卡上测的。',
    marks: [],
  },
  {
    shot: 'open', name: '散热', title: '先掀开散热器',
    text: '芯片发的热顺着铜管传到鳍片，再由风扇吹走。',
    marks: [
      { at: 'shroud', name: '风扇', wide: [0.385, 0.216, 'right'], narrow: [0.3, 0.28, 'up'] },
      { at: 'sink', name: '鳍片和铜管', wide: [0.385, 0.05, 'right'], narrow: [0.31, -0.045, 'down'] },
      { at: 'board', name: '电路板', wide: [0.385, -0.083, 'right'] },
      { at: 'back', name: '背板', wide: [0.385, -0.17, 'right'] },
    ],
  },
  {
    shot: 'board', name: '电路板', title: '芯片和显存', stage: 'forge-roofline',
    text: `${f.vramSize} 显存围着芯片，每秒最多搬 ${f.memoryBandwidth.replace('/s', '')}。`,
    marks: [
      { at: 'chip', name: 'GPU 芯片', wide: [-0.16, 0.2, 'up'], narrow: [-0.2, 0.17, 'up'] },
      { at: 'memory', name: '显存', value: `${f.vramSize} ${f.vramType}`, wide: [0.0, 0.25, 'up'], narrow: [0.09, 0.235, 'up'] },
      { at: 'power', name: '供电', wide: [0.13, 0.29, 'up'] },
      { at: 'pcie', name: '插槽接口', value: f.bus, wide: [-0.06, -0.24, 'down'] },
      { at: 'ports', name: '视频接口', wide: [-0.36, 0.16, 'up'] },
    ],
  },
  {
    shot: 'chip', name: '封装', title: '硅片在正中间',
    text: '真正的 GPU 只有这一小块，下面的基板把它接到电路板上。',
    marks: [
      { at: 'die', name: '硅片', wide: [0.25, 0.25, 'right'], narrow: [0.25, 0.25, 'right'] },
      { at: 'substrate', name: '基板', wide: [0.4, -0.01, 'right'], narrow: [0.38, -0.17, 'right'] },
    ],
  },
  {
    shot: 'die', name: '芯片', title: `${f.streamProcessors} lane`, stage: 'novice-gpu-panorama',
    text: `分在 ${f.shaderEngines}着色器引擎、${f.wgps} 个 WGP 里。一个小方块就是一个 lane。`,
    marks: [
      { at: 'engine', name: '着色器引擎', value: f.shaderEngines, wide: [-0.27, 0.28, 'up'] },
      { at: 'command', name: '命令处理器', wide: [-0.35, 0.0, 'left'] },
      { at: 'l2', name: 'L2 缓存', value: f.l2Cache, wide: [0.37, 0.12, 'right'], narrow: [0.16, -0.27, 'down'] },
      { at: 'l3', name: 'Infinity Cache', value: f.infinityCache, wide: [0.3, 0.25, 'right'], narrow: [0.24, 0.29, 'right'] },
      { at: 'phy', name: '显存控制器', wide: [0.38, 0.0, 'right'] },
    ],
  },
  {
    shot: 'unit', name: 'WGP', title: '放大一个 WGP', stage: 'novice-wavefront',
    text: `${f.cusPerWgp} CU，${f.simds} 条 SIMD。一条 SIMD 上的 ${f.lanesPerSimd} lane 一起亮、一起灭：它们同时执行同一条指令。`,
    marks: [
      { at: 'simd', name: 'SIMD', value: `${f.lanesPerSimd} lane`, wide: [-0.35, 0.09, 'left'], narrow: [-0.36, 0.13, 'left'] },
      { at: 'vgpr', name: '向量寄存器', value: f.vgprPerSimd, wide: [0.2, 0.27, 'right'] },
      { at: 'l0', name: 'L0 缓存', value: f.l0PerCu, wide: [0.37, 0.14, 'right'] },
      { at: 'lds', name: 'LDS', value: f.ldsPerWgp, wide: [-0.13, 0.27, 'left'], narrow: [0.16, 0.27, 'right'] },
      { at: 'scalar', name: '标量缓存', value: f.scalarCache, wide: [0.37, -0.02, 'right'] },
      { at: 'fetch', name: '指令缓存', value: f.instructionCache, wide: [0.32, -0.19, 'right'] },
    ],
  },
]
/** 空格不许换行，正文就只在标点后面断开。 */
const lines = layers.map((l) => l.text.replaceAll(' ', '\u00a0'))
const links = layers.map(({ stage }) => {
  const s = stage && stageById(stage)
  return s && isPublished(s) ? { text: `${s.code} ${s.title}`, href: withBase(stageHref(s)) } : null
})

const root = ref<HTMLElement | null>(null)
const stage = ref<HTMLElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
const head = ref<HTMLElement | null>(null)
const list = ref<HTMLElement | null>(null)
const foot = ref<HTMLElement | null>(null)
const nav = ref<HTMLElement | null>(null)

/** 可以钉住；真的钉没钉住还要看 CSS 里的条件。 */
const pin = ref(true)
const paused = ref(false)
/** 画面走到了哪里（见 atlasPath.ts）；current 是最近的一层，rest 是停住的那一层，路上是 -1。 */
const current = ref(0)
const rest = ref(0)
/** 每一层标注的位置和引线，版面变了才重算。 */
const spots = ref<{ left: string; top: string; side: string; line: string; dot: readonly [number, number] }[][]>([])

let atlas: Atlas | null = null
let kit: typeof import('./atlas.ts') | null = null
let size: ResizeObserver | null = null
let near = false
let visible = false
let gone = false
let failed = false
let live = false

const pinned = () => pin.value && !!stage.value && getComputedStyle(stage.value).position === 'sticky'

function move(x: number) {
  nav.value?.style.setProperty('--x', x.toFixed(3))
  current.value = Math.round(x)
  rest.value = Math.abs(x - current.value) < 0.01 ? current.value : -1
}

/** 这一节滚过去了几屏。 */
function scrolled() {
  const bar = parseFloat(getComputedStyle(stage.value!).top) || 0
  return (bar - root.value!.getBoundingClientRect().top) / stage.value!.clientHeight
}
function onScroll() {
  if (!visible || !pinned()) return
  const x = layerAt(scrolled())
  atlas?.go(x)
  // 图还没到的时候，字先跟着滚。
  if (!live) move(x)
}
function jump(i: number) {
  const top = window.scrollY + (stopAt(i) - scrolled()) * stage.value!.clientHeight
  window.scrollTo({ top, behavior: 'smooth' })
}

/** 画面放在哪里：宽屏上文字在左边一栏，画面占右边剩下的地方；窄屏上夹在标题和文字中间，推近以后再大一圈。 */
function frames(w: number, h: number): [Box, Box] {
  const box = (cx: number, cy: number, width: number): Box => ({ x: cx - width / 2, y: cy - (width * 3) / 8, w: width })
  const text = head.value!
  if (w >= 900) {
    const left = text.offsetLeft + text.offsetWidth - 14
    const one = box((left + w) / 2, h * 0.468, Math.min(h * 1.3, (w - left) * 1.03))
    return [one, one]
  }
  const top = text.offsetTop + text.offsetHeight
  const tall = list.value!.offsetTop - top
  const cy = top + tall / 2
  // 显卡在整幅画面里偏左一点，往右挪回正中。
  const far = Math.min(w * 1.08, tall * 1.7)
  return [box(w / 2 + far * 0.026, cy, far), box(w / 2, cy, Math.min(w * 1.12, tall * 1.5))]
}

function resize() {
  const el = stage.value
  if (!atlas || !kit || !el || !pinned()) return
  const w = el.clientWidth
  const h = el.clientHeight
  const [far, close] = frames(w, h)
  // 高分屏上最多按 2 倍、总共不超过四百万个像素画。
  atlas.resize(w, h, Math.min(2, window.devicePixelRatio || 1, Math.sqrt(4e6 / (w * h))), far, close)
  // 标注不出屏幕，左右至少留 12 像素；窄屏上还要让开上面的标题和下面的正文。
  const room = w >= 900
    ? { left: 12, right: w - 12, top: 12, bottom: foot.value!.offsetTop - 8 }
    : { left: 12, right: w - 12, top: head.value!.offsetTop + head.value!.offsetHeight + 6, bottom: list.value!.offsetTop - 6 }
  const off = { left: '', top: '', side: '', line: '', dot: [0, 0] as const }
  spots.value = layers.map((l, i) => {
    const labels = list.value!.children[i].querySelectorAll<HTMLElement>('.hg-atlas__marks li')
    return l.marks.map((m, k) => {
      // 画面小到标注会互相压住时，一个都不标。
      const to = far.w >= 700 ? m.wide : far.w >= 320 ? m.narrow : undefined
      if (!to) return off
      const box = i < 3 ? far : close
      const dot = kit!.markAt(i, m.at, box)
      const [u, v, side] = to
      // 字框从这个点往左、往上各伸出多少。
      const { offsetWidth: wide, offsetHeight: tall } = labels[k]
      const before = side === 'left' ? wide : side === 'right' ? 0 : wide / 2
      const above = side === 'up' ? tall : side === 'down' ? 0 : tall / 2
      const at = [
        Math.min(room.right - wide + before, Math.max(room.left + before, box.x + box.w * (0.5 + u))),
        Math.min(room.bottom - tall + above, Math.max(room.top + above, box.y + box.w * (0.375 - v))),
      ]
      // 屏幕太小，字被挤到自己要指的那一点上面了，就不标。
      const [dx, dy] = [dot[0] - at[0] + before, dot[1] - at[1] + above]
      if (dx > -6 && dx < wide + 6 && dy > -6 && dy < tall + 6) return off
      return { left: `${at[0]}px`, top: `${at[1]}px`, side, line: leader(at, dot, side), dot }
    })
  })
}

/** 引线从字那边先走直的，再斜 45 度到模型上。 */
function leader([x, y]: readonly number[], [ax, ay]: readonly number[], side: Spot[2]) {
  const d = Math.min(Math.abs(ax - x), Math.abs(ay - y))
  const [bx, by] = side === 'left' || side === 'right' ? [ax - Math.sign(ax - x) * d, y] : [x, ay - Math.sign(ay - y) * d]
  return `M${[x, y, bx, by, ax, ay].map((v) => v.toFixed(1)).join(' ')}`
}

async function sync() {
  if (!near || gone) return
  if (!pinned()) return atlas?.pause()
  if (!atlas) {
    kit = await import('./atlas.ts')
    if (gone || atlas || !canvas.value) return
    atlas = kit.createAtlas(canvas.value, {
      base: withBase('/home/atlas/'),
      onMove(x) {
        live = true
        move(x)
      },
      lost() {
        failed = true
        pin.value = false
      },
    })
    if (!atlas) {
      failed = true
      pin.value = false
      return
    }
    atlas.go(layerAt(scrolled()), true)
  }
  resize()
  if (visible && !paused.value) atlas.play()
  else atlas.pause()
  onScroll()
}

useScene(root, {
  start() {
    near = true
    // 舞台大小一变就重排；手机横过来再竖回去、从图文换回钉住的版本，也从这里开始画。
    size = new ResizeObserver(() => void sync())
    size.observe(stage.value!)
  },
  visible(on) {
    visible = on
    void sync()
  },
  still(on) {
    const { connection } = navigator as Navigator & { connection?: { saveData?: boolean } }
    pin.value = !on && !failed && !connection?.saveData
    void sync()
  },
  relook() {},
}, '1200px')

onMounted(() => window.addEventListener('scroll', onScroll, { passive: true }))
onBeforeUnmount(() => {
  gone = true
  window.removeEventListener('scroll', onScroll)
  size?.disconnect()
  atlas?.destroy()
})

function toggle(on: boolean) {
  paused.value = on
  void sync()
}
</script>

<template>
  <div ref="root" class="hg-atlas" :class="{ 'is-pin': pin }" :style="{ '--screens': LENGTH + 1 }">
    <div ref="stage" class="hg-atlas__stage">
      <canvas ref="canvas" class="hg-atlas__canvas" aria-hidden="true" />
      <svg class="hg-atlas__lines" aria-hidden="true">
        <g v-for="(group, i) in spots" :key="i" :class="{ 'is-on': i === rest }">
          <template v-for="(s, k) in group" :key="k">
            <template v-if="s.side">
              <path class="is-halo" :d="s.line" pathLength="1" />
              <path :d="s.line" pathLength="1" />
              <circle :cx="s.dot[0]" :cy="s.dot[1]" r="4" />
            </template>
          </template>
        </g>
      </svg>
      <header ref="head" class="hg-atlas__head">
        <slot />
      </header>
      <ol ref="list" class="hg-atlas__layers">
        <li v-for="(l, i) in layers" :key="l.shot" class="hg-atlas__layer" :class="{ 'is-on': i === current, 'is-rest': i === rest }">
          <img class="hg-atlas__shot" :src="withBase(`/home/atlas/${l.shot}.webp`)" width="720" height="540" alt="" loading="lazy" decoding="async">
          <h3 class="hg-atlas__title">{{ l.title }}</h3>
          <p class="hg-atlas__text">{{ lines[i] }}</p>
          <ul v-if="l.marks.length" class="hg-atlas__marks">
            <li v-for="(m, k) in l.marks" :key="m.at" :class="spots[i]?.[k].side ? `is-${spots[i][k].side}` : 'is-off'" :style="spots[i] && { left: spots[i][k].left, top: spots[i][k].top }">
              <span>{{ m.name }}</span><b v-if="m.value">{{ m.value }}</b>
            </li>
          </ul>
          <a v-if="links[i]" class="hg-atlas__link" :href="links[i]!.href">
            {{ links[i]!.text }}
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
          </a>
        </li>
      </ol>
      <div ref="foot" class="hg-atlas__foot">
        <nav ref="nav" class="hg-atlas__nav" aria-label="拆到哪一层">
          <button v-for="(l, i) in layers" :key="l.shot" type="button" :style="{ '--i': i }" :aria-current="i === current ? 'step' : undefined" @click="jump(i)">
            {{ l.name }}
          </button>
        </nav>
        <PauseButton :model-value="paused" label="播放" @update:model-value="toggle" />
      </div>
    </div>
  </div>
</template>

<style scoped>
/* ---------- 图文版：六格，图、标题、一句话、参数 ---------- */

.hg-atlas__canvas,
.hg-atlas__lines,
.hg-atlas__foot {
  display: none;
}

.hg-atlas__layers {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 48px 36px;
  margin: 44px 0 0;
  padding: 0;
  list-style: none;
}

.hg-atlas__layer {
  margin: 0;
}

.hg-atlas__shot {
  display: block;
  width: 100%;
  height: auto;
  margin-bottom: 16px;
  border-radius: 20px;
}

.hg-shell.is-plain .hg-atlas__shot {
  display: none;
}

.hg-atlas__title {
  margin: 0;
  color: var(--hg-ink);
  font-size: 24px;
  letter-spacing: -0.01em;
  line-height: 1.3;
}

.hg-atlas__text {
  margin: 8px 0 0;
  color: var(--hg-ink-2);
  font-size: 16px;
  line-height: 1.7;
  /* 只在标点后面换行，不把一个词拆到两行；实在放不下才拆。 */
  word-break: keep-all;
  overflow-wrap: anywhere;
  text-wrap: balance;
}

.hg-atlas__marks {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  margin: 10px 0 0;
  padding: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  list-style: none;
}

.hg-atlas__marks li {
  display: flex;
  gap: 0.4em;
  margin: 0;
}

.hg-atlas__marks b {
  color: var(--hg-ink);
  font-weight: 600;
}

.hg-atlas__link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 44px;
  color: var(--hg-ink);
  font-size: 15px;
  font-weight: 600;
  text-decoration: none;
}

.hg-atlas__link svg {
  fill: none;
  stroke: currentColor;
  stroke-linecap: round;
  stroke-linejoin: round;
  stroke-width: 2;
  transition: translate var(--motion-fast) var(--motion-ease-out);
}

.hg-atlas__link:hover svg {
  translate: 3px 0;
}

@media (max-width: 899px) {
  .hg-atlas__layers {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 40px 24px;
  }
}

@media (max-width: 599px) {
  .hg-atlas__layers {
    grid-template-columns: minmax(0, 1fr);
    margin-top: 28px;
  }
}

/* ---------- 钉住的版本：文字在左边一栏，画面占右边（窄屏上夹在标题和文字中间），进度在最下面 ---------- */

@media (scripting: enabled) and (prefers-reduced-motion: no-preference) and ((min-height: 600px) or ((max-width: 899px) and (min-height: 480px))) {
  .hg-atlas.is-pin {
    --bar: 55px;
    height: calc(var(--screens) * (100svh - var(--bar)));
  }

  .is-pin .hg-atlas__stage {
    position: sticky;
    top: var(--bar);
    display: flex;
    flex-direction: column;
    height: calc(100svh - var(--bar));
    margin: 0 calc(50% - 50vw);
    padding: 40px calc(50vw - 50%) 24px;
    box-sizing: border-box;
  }

  /* 画面背后的光，颜色和别的几节是一套。框比舞台上下各多出两成，光在框里散完，滚进来、滚出去时看不到一条直边。 */
  .is-pin .hg-atlas__stage::before {
    content: '';
    position: absolute;
    z-index: -2;
    inset: -20% 0;
    pointer-events: none;
    background:
      radial-gradient(46% 42% at 66% 47%, color-mix(in srgb, var(--hg-scene-glow-1) 70%, transparent), color-mix(in srgb, var(--hg-scene-glow-1) 34%, transparent) 42%, color-mix(in srgb, var(--hg-scene-glow-1) 9%, transparent) 74%, transparent),
      radial-gradient(34% 30% at 88% 69%, color-mix(in srgb, var(--hg-scene-glow-3) 32%, transparent), color-mix(in srgb, var(--hg-scene-glow-3) 15%, transparent) 42%, color-mix(in srgb, var(--hg-scene-glow-3) 4%, transparent) 74%, transparent);
  }

  .is-pin .hg-atlas__canvas,
  .is-pin .hg-atlas__lines {
    position: absolute;
    z-index: -1;
    inset: 0;
    display: block;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }

  .is-pin .hg-atlas__head {
    width: min(100%, 340px);
  }

  .is-pin .hg-atlas__shot {
    display: none;
  }

  /*
   * 六段叠在同一个位置，只显示正在看的那一段；别的几段只是看不见，读屏照样能一口气读完。
   * 滚得快的时候前一段要先走干净，两段字才不会叠在一起。标注相对舞台定位，所以这里不能给 li 加 position 和 transform。
   */
  .is-pin .hg-atlas__layers {
    grid-template-columns: minmax(0, 1fr);
    align-items: start;
    gap: 0;
    width: min(100%, 340px);
    margin: auto 0 20px;
  }

  .is-pin .hg-atlas__layer {
    grid-area: 1 / 1;
    opacity: 0;
    pointer-events: none;
    transition: opacity 90ms linear;
  }

  .is-pin .hg-atlas__layer.is-on {
    opacity: 1;
    pointer-events: auto;
    transition: opacity 240ms 90ms var(--motion-ease-out);
  }

  .is-pin .hg-atlas__layer:not(.is-on) .hg-atlas__link {
    visibility: hidden;
  }

  .is-pin .hg-atlas__title {
    font-size: clamp(26px, 2.6vw, 34px);
    letter-spacing: -0.02em;
  }

  .is-pin .hg-atlas__marks {
    margin: 0;
  }

  .is-pin .hg-atlas__marks li {
    position: absolute;
    flex-direction: column;
    gap: 0;
    padding: 6px 12px;
    border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-ink) 12%, transparent);
    border-radius: 10px;
    background: color-mix(in srgb, var(--hg-surface) 88%, transparent);
    color: var(--hg-ink);
    font-size: 14px;
    line-height: 1.35;
    white-space: nowrap;
    opacity: 0;
    transition: opacity 160ms var(--motion-ease-out);
  }

  .is-pin .hg-atlas__marks b {
    font-size: 15px;
  }

  .is-pin .hg-atlas__marks span:not(:last-child) {
    color: var(--hg-ink-2);
    font-size: 13px;
  }

  /* 只是看不见，宽度还量得到：窗口变宽、它要出现时才知道会不会伸出屏幕。 */
  .is-pin .hg-atlas__marks li.is-off {
    visibility: hidden;
  }

  .is-pin .is-rest .hg-atlas__marks li {
    opacity: 1;
    transition: opacity 320ms 160ms var(--motion-ease-out);
  }

  .is-pin .hg-atlas__marks .is-left { transform: translate(-100%, -50%); }
  .is-pin .hg-atlas__marks .is-right { transform: translate(0, -50%); }
  .is-pin .hg-atlas__marks .is-up { transform: translate(-50%, -100%); }
  .is-pin .hg-atlas__marks .is-down { transform: translate(-50%, 0); }

  .is-pin .hg-atlas__lines {
    z-index: 0;
    overflow: hidden;
  }

  .hg-atlas__lines path {
    fill: none;
    stroke: var(--hg-ink);
    stroke-dasharray: 1;
    stroke-dashoffset: 1;
    stroke-width: 1.25;
    transition: stroke-dashoffset 160ms var(--motion-ease-out);
  }

  .hg-atlas__lines .is-halo {
    stroke: color-mix(in srgb, var(--hg-surface) 60%, transparent);
    stroke-width: 3.5;
  }

  .hg-atlas__lines circle {
    fill: var(--hg-ink);
    stroke: var(--hg-surface);
    stroke-width: 2;
    opacity: 0;
    transition: opacity 160ms var(--motion-ease-out);
  }

  .hg-atlas__lines .is-on path {
    stroke-dashoffset: 0;
    transition: stroke-dashoffset 420ms 200ms var(--motion-ease-out);
  }

  .hg-atlas__lines .is-on circle {
    opacity: 1;
    transition-delay: 460ms;
  }

  .is-pin .hg-atlas__foot {
    display: flex;
    align-items: center;
    gap: clamp(12px, 2vw, 20px);
  }

  .hg-atlas__nav {
    display: grid;
    flex: 1;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: clamp(5px, 0.8vw, 8px);
  }

  .hg-atlas__nav button {
    position: relative;
    min-height: 44px;
    padding: 12px 0 0;
    border: 0;
    background: none;
    color: var(--hg-ink-2);
    font: inherit;
    font-size: 14px;
    text-align: left;
    cursor: pointer;
    transition: color var(--motion-fast) var(--motion-ease-out);
  }

  .hg-atlas__nav button::before,
  .hg-atlas__nav button::after {
    content: '';
    position: absolute;
    top: 8px;
    right: 0;
    left: 0;
    height: 3px;
    border-radius: 2px;
    background: color-mix(in srgb, var(--hg-ink) 14%, transparent);
  }

  .hg-atlas__nav button::after {
    background: var(--hg-ink);
    transform: scaleX(clamp(0, var(--x, 0) - var(--i) + 1, 1));
    transform-origin: left;
  }

  .hg-atlas__nav button:hover,
  .hg-atlas__nav button[aria-current] {
    color: var(--hg-ink);
  }

  .hg-atlas__nav button[aria-current] {
    font-weight: 600;
  }

  .hg-atlas__nav button:focus-visible {
    outline: 2px solid var(--hg-accent-ink);
    outline-offset: 4px;
    border-radius: 6px;
  }

  @media (max-width: 899px) {
    .is-pin .hg-atlas__stage {
      padding-top: 24px;
      padding-bottom: 14px;
    }

    /* 标题和按钮排一行，省下的高度给画面：手机浏览器的地址栏已经占掉一截了。 */
    .is-pin .hg-atlas__head {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
      width: 100%;
    }

    .hg-atlas.is-pin :slotted(.hg-home__sub) {
      grid-area: 2 / 1 / auto / -1;
    }

    .hg-atlas.is-pin :slotted(.hg-home__actions) {
      grid-area: 1 / 2;
      margin: 0;
    }

    .is-pin .hg-atlas__stage::before {
      background: radial-gradient(74vw 62vw at 50% 50%, color-mix(in srgb, var(--hg-scene-glow-1) 70%, transparent), color-mix(in srgb, var(--hg-scene-glow-1) 34%, transparent) 42%, color-mix(in srgb, var(--hg-scene-glow-1) 9%, transparent) 74%, transparent);
    }

    .is-pin .hg-atlas__layers {
      width: min(100%, 460px);
    }

    .is-pin .hg-atlas__marks li {
      padding: 4px 9px;
      font-size: 13px;
    }

    .is-pin .hg-atlas__marks b {
      font-size: 14px;
    }

    .hg-atlas__nav button {
      font-size: 13px;
      white-space: nowrap;
    }
  }

  /* 手机上关卡链接也挪到小标题右边。 */
  @media (max-width: 599px) {
    .is-pin .hg-atlas__stage {
      padding-top: 16px;
      padding-bottom: 8px;
    }

    .hg-atlas.is-pin :slotted(.hg-home__sub) {
      margin-top: 4px;
      font-size: 15px;
      line-height: 1.6;
    }

    .is-pin .hg-atlas__layers {
      width: 100%;
      margin-bottom: 10px;
    }

    .is-pin .hg-atlas__layer {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: center;
      column-gap: 12px;
    }

    .is-pin .hg-atlas__title {
      font-size: 24px;
    }

    .is-pin .hg-atlas__text {
      grid-area: 2 / 1 / auto / -1;
      margin-top: 4px;
      font-size: 15px;
      line-height: 1.6;
    }

    .is-pin .hg-atlas__link {
      grid-area: 1 / 2;
      margin-block: -6px;
      font-size: 14px;
    }
  }
}
</style>

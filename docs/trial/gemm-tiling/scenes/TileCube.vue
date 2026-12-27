<script setup lang="ts">
/**
 * 3-7 探索一左边的立体图（TileReuse 用；关卡自己的 scenes，不用登记组件）。
 *
 * 一组一圈要做的乘加是中间的方块，它落在 A、B 上的影子是这一圈要读的数，落在 C 上的影子是正在算的那一块（cube.ts）。细格是
 * 16 个数一格：块的边长换成 4 倍，影子多到 4 格，方块多到 16 块，数得出来。四角的字写这一圈的账；图窄了，角上放不下，就排到图下面。
 * 下面的滑块沿 K 一圈一圈走：能播放、暂停、拖，也能用方向键一圈一圈挪；影子跟着方块走，C 的那一块不动，颜色越加越深。
 * 颜色：青色是读的数，深青色是乘加（右边那根「算」的横条也是），橙色是 C。
 * 换块、走一圈时数字先变，图形再滑过去（02 第 3 节）；减弱动效、简洁模式直接到位。图只是画面（aria-hidden），数都在字里。
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import RichText from '@kit/RichText.vue'
import { useProgress } from '@course/useProgress.ts'
import { easeInOutCubic } from '../../../components/animation/easing.ts'
import { BK, ROOM, ROUNDS, VIEW, WINDOW, boxOf, drawBox, mixBox, project, roundOf } from '../cube.ts'

const props = defineProps<{
  /** 块的边长（BM = BN）。 */
  b: number
}>()

/** 走一圈、换一种块时图形滑多久；播放时每圈停多久（毫秒）。 */
const GLIDE_MS = 320
const ROUND_MS = 520

const progress = useProgress()
const uid = useId()
const rangeId = `${uid}-k`
/** 墙和地面往墙角越来越暗，看得出进深。 */
const shadeId = (face: string) => `${uid.replace(/[^\w-]/g, '')}-${face}`

/** 第几圈，从 0 数。一开始停在离 C 远一点的地方，方块不挡住 C 上的那一块。 */
const round = ref(3)
const last = ROUNDS - 1

// ── 图形滑到新的位置 ──
const target = computed(() => boxOf(props.b, round.value))
const shown = shallowRef(target.value)
let raf = 0

function still(): boolean {
  const prefs = progress.state.prefs
  return prefs.reducedMotion || prefs.plain || window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

watch(target, (to) => {
  cancelAnimationFrame(raf)
  if (still()) {
    shown.value = to
    return
  }
  const from = shown.value
  const start = performance.now()
  const frame = (now: number) => {
    const t = Math.min(1, Math.max(0, (now - start) / GLIDE_MS))
    shown.value = t < 1 ? mixBox(from, to, easeInOutCubic(t)) : to
    if (t < 1) raf = requestAnimationFrame(frame)
  }
  raf = requestAnimationFrame(frame)
})

const draw = computed(() => drawBox(shown.value))
/** C 的那一块加到多少了：颜色从浅到深。 */
const filled = computed(() => 0.6 + 0.4 * (shown.value.k1 / WINDOW))

// ── 播放 ──
const playing = ref(false)
/** 读者自己动过：第一次按播放从头走。 */
let moved = false
let timer: ReturnType<typeof setTimeout> | undefined

function pause() {
  playing.value = false
  clearTimeout(timer)
}

function tick() {
  if (round.value >= last) return pause()
  round.value++
  timer = setTimeout(tick, ROUND_MS)
}

function play() {
  if (still()) {
    round.value = last
    return
  }
  if (!moved || round.value >= last) round.value = 0
  moved = true
  playing.value = true
  timer = setTimeout(tick, ROUND_MS)
}

function drag(event: Event) {
  pause()
  moved = true
  round.value = Number((event.target as HTMLInputElement).value)
}

const root = ref<HTMLElement | null>(null)
let observer: IntersectionObserver | null = null
const onVisibility = () => {
  if (document.hidden) pause()
}

onMounted(() => {
  document.addEventListener('visibilitychange', onVisibility)
  if (typeof IntersectionObserver !== 'undefined' && root.value) {
    observer = new IntersectionObserver((entries) => {
      if (entries.every((entry) => !entry.isIntersecting)) pause()
    })
    observer.observe(root.value)
  }
})

onBeforeUnmount(() => {
  pause()
  cancelAnimationFrame(raf)
  document.removeEventListener('visibilitychange', onVisibility)
  observer?.disconnect()
})

// ── 字 ──
const count = (value: number) => value.toLocaleString('en-US')
const tags = computed(() => {
  const { b } = props
  const r = roundOf(b)
  return [
    { key: 'a', name: '读 $A$', size: `${b} 行 × ${BK}`, amount: `${count(r.a)} 个数` },
    { key: 'c', name: '加到 $C$', size: `${b} 行 × ${b} 列`, amount: `${count(r.c)} 个数` },
    { key: 'b', name: '读 $B$', size: `${BK} × ${b} 列`, amount: `${count(r.b)} 个数` },
    { key: 'box', name: '乘加', size: `${b} × ${b} × ${BK}`, amount: `${count(r.macs)} 次` },
  ]
})
const kRange = computed(() => [round.value * BK, (round.value + 1) * BK - 1])

/** 每一面的字母写在色块到不了的地方；K 写在箭头旁边。 */
const letters = [
  { name: 'A', at: project([150, 0, 12]) },
  { name: 'B', at: project([WINDOW, 24, 12]) },
  { name: 'C', at: project([150, WINDOW - 12, WINDOW]) },
  { name: 'K', at: project([WINDOW, WINDOW + 27, 42]) },
]
</script>

<template>
  <div ref="root" class="tc">
    <figure class="tc__fig">
      <svg :viewBox="`0 0 ${VIEW.width.toFixed(1)} ${VIEW.height}`" class="tc__svg" aria-hidden="true">
        <defs>
          <linearGradient :id="shadeId('a')" x1="0" x2="1"><stop class="tc__stop" offset="0.35" /><stop class="tc__stop is-deep" offset="1" /></linearGradient>
          <linearGradient :id="shadeId('c')" x1="1" x2="0"><stop class="tc__stop" offset="0.35" /><stop class="tc__stop is-deep" offset="1" /></linearGradient>
          <linearGradient :id="shadeId('b')" x1="0" y1="1" x2="0" y2="0"><stop class="tc__stop" offset="0.3" /><stop class="tc__stop is-deep" offset="1" /></linearGradient>
        </defs>
        <template v-for="face in (['a', 'c', 'b'] as const)" :key="face">
          <path :d="ROOM[face]" class="tc__wall" :class="`is-${face}`" />
          <path :d="ROOM[face]" :fill="`url(#${shadeId(face)})`" />
        </template>
        <path :d="ROOM.grid" class="tc__grid" />
        <path :d="ROOM.k" class="tc__axis" />
        <path :d="draw.bandA" class="tc__band is-a" />
        <path :d="draw.bandB" class="tc__band is-b" />
        <path :d="draw.doneA" class="tc__done is-a" />
        <path :d="draw.doneB" class="tc__done is-b" />
        <path :d="draw.a" class="tc__shade is-a" />
        <path :d="draw.b" class="tc__shade is-b" />
        <path :d="draw.c" class="tc__shade is-c" :style="{ fillOpacity: filled }" />
        <path :d="draw.shadeGrid" class="tc__cuts" />
        <path :d="draw.rays" class="tc__rays" />
        <path :d="draw.front" class="tc__face is-front" />
        <path :d="draw.side" class="tc__face is-side" />
        <path :d="draw.top" class="tc__face is-top" />
        <path :d="draw.boxGrid" class="tc__cuts is-box" />
        <text v-for="l in letters" :key="l.name" :x="l.at[0]" :y="l.at[1] + 6" class="tc__letter hg-tex-letter">{{ l.name }}</text>
      </svg>
      <ul class="tc__tags">
        <li v-for="tag in tags" :key="tag.key" class="tc__tag" :class="`is-${tag.key}`">
          <span class="tc__name"><i class="tc__chip" aria-hidden="true" /><RichText :text="tag.name" /></span>
          <span class="tc__size">{{ tag.size }}</span>
          <strong class="tc__amount">{{ tag.amount }}</strong>
        </li>
      </ul>
    </figure>

    <div class="tc__walk">
      <button type="button" class="tc__play" @click="playing ? pause() : play()">{{ playing ? '暂停' : '播放' }}</button>
      <label class="tc__label" :for="rangeId">沿 <RichText text="$K$" /> 走</label>
      <input :id="rangeId" class="tc__range" type="range" min="0" :max="last" step="1" :value="round" :aria-valuetext="`k = ${kRange[0]}–${kRange[1]}`" @input="drag">
      <span class="tc__now"><RichText :text="`$k = ${kRange[0]}$–$${kRange[1]}$`" /></span>
    </div>
  </div>
</template>

<style scoped>
.tc {
  container-type: inline-size;
  display: flex;
  flex-direction: column;
  gap: 10px;
  width: 100%;
  min-width: 0;
  max-width: 440px;
  margin-inline: auto;
}

.tc__fig {
  position: relative;
  margin: 0;
}

.tc__svg {
  display: block;
  width: 100%;
  height: auto;
}

.tc__svg path {
  vector-effect: non-scaling-stroke;
  stroke-linejoin: round;
}

.tc__wall {
  stroke: var(--hg-border-strong);
  stroke-width: 1;
}

.tc__wall.is-a {
  fill: color-mix(in srgb, var(--hg-border) 42%, var(--hg-surface));
}

.tc__wall.is-c {
  fill: color-mix(in srgb, var(--hg-border) 16%, var(--hg-surface));
}

.tc__wall.is-b {
  fill: color-mix(in srgb, var(--hg-border) 70%, var(--hg-surface));
}

.tc__stop {
  stop-color: var(--hg-ink-3);
  stop-opacity: 0;
}

.tc__stop.is-deep {
  stop-opacity: 0.12;
}

.tc__grid {
  fill: none;
  stroke: var(--hg-border);
  stroke-width: 0.7;
}

.tc__axis {
  fill: none;
  stroke: var(--hg-ink-3);
  stroke-linecap: round;
  stroke-width: 1.2;
}

.tc__band {
  fill: var(--hg-group-1);
  fill-opacity: 0.16;
}

.tc__done {
  fill: var(--hg-group-1);
  fill-opacity: 0.2;
}

.tc__shade {
  fill: var(--hg-group-1);
  stroke: color-mix(in srgb, var(--hg-group-1) 62%, #0F172A);
  stroke-width: 1.2;
}

.tc__shade.is-c {
  fill: var(--hg-group-3);
  stroke: color-mix(in srgb, var(--hg-group-3) 70%, #0F172A);
}

.tc__cuts {
  fill: none;
  stroke: #0F172A;
  stroke-opacity: 0.22;
  stroke-width: 0.8;
}

.tc__cuts.is-box {
  stroke: #FFFFFF;
  stroke-opacity: 0.4;
}

.tc__rays {
  fill: none;
  stroke: var(--hg-ink-3);
  stroke-dasharray: 2 4;
  stroke-opacity: 0.75;
  stroke-width: 1;
}

.tc__face {
  stroke: color-mix(in srgb, var(--hg-group-1) 48%, #0F172A);
  stroke-width: 1.2;
}

.tc__face.is-top {
  fill: color-mix(in srgb, var(--hg-group-1) 72%, #FFFFFF);
}

.tc__face.is-front {
  fill: color-mix(in srgb, var(--hg-group-1) 86%, #0F172A);
}

.tc__face.is-side {
  fill: color-mix(in srgb, var(--hg-group-1) 58%, #0F172A);
}

.tc__letter {
  fill: var(--hg-ink-2);
  font-size: 17px;
  text-anchor: middle;
}

.tc__tags {
  margin: 0;
  padding: 0;
  list-style: none;
}

.tc__tag {
  position: absolute;
  display: flex;
  flex-direction: column;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  line-height: 1.45;
}

.tc__tag.is-a,
.tc__tag.is-b {
  left: 0;
}

.tc__tag.is-c,
.tc__tag.is-box {
  right: 0;
  align-items: flex-end;
}

.tc__tag.is-a,
.tc__tag.is-c {
  top: 0;
}

.tc__tag.is-b,
.tc__tag.is-box {
  bottom: 0;
}

.tc__name {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.tc__chip {
  width: 9px;
  height: 9px;
  border-radius: 2px;
  background: var(--hg-group-1);
}

.tc__tag.is-c .tc__chip {
  background: var(--hg-group-3);
}

.tc__tag.is-box .tc__chip {
  background: color-mix(in srgb, var(--hg-group-1) 58%, #0F172A);
}

.tc__size {
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.tc__amount {
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__walk {
  display: flex;
  align-items: center;
  gap: 8px 12px;
}

.tc__play {
  min-height: 36px;
  padding: 0 14px;
  border: var(--hg-border-width) solid var(--hg-ink);
  border-radius: var(--hg-radius-control);
  background: var(--hg-ink);
  color: var(--hg-surface);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
}

.tc__label {
  color: var(--hg-ink-2);
  font-size: 14px;
  white-space: nowrap;
}

.tc__range {
  flex: 1 1 6em;
  min-width: 0;
  margin: 0;
  accent-color: var(--hg-accent);
}

.tc__play:focus-visible,
.tc__range:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.tc__now {
  min-width: 7em;
  color: var(--hg-ink-2);
  font-size: 14px;
  text-align: right;
  white-space: nowrap;
}

/* 图不到 380 像素宽，角上放不下最长的「128 行 × 128 列」：四样排到图下面，滑块自己占一行。 */
@container (max-width: 379px) {
  .tc__tags {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 12px;
    margin-top: 10px;
  }

  .tc__tag.is-a,
  .tc__tag.is-b,
  .tc__tag.is-c,
  .tc__tag.is-box {
    position: static;
    align-items: flex-start;
  }

  .tc__walk {
    flex-wrap: wrap;
  }

  .tc__now {
    margin-left: auto;
  }

  .tc__range {
    order: 1;
    flex-basis: 100%;
  }
}
</style>

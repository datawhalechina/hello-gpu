<script setup lang="ts">
/**
 * 首页最后一节的贡献者墙（../../contributors.ts）。标题由首页从插槽放进来。
 *
 * 三行小卡片从屏幕左边铺到右边，像一群人站成三排：后排小一点、走得慢，前排大一点、走得快，相邻两排方向相反。首尾
 * 相接，人少的时候也是满的。鼠标移上去、键盘焦点进来就慢慢停下；每一行都能横着拖（鼠标、触屏、触控板都行），松手带一点惯性；页面滚动时被带着快一点；右下角的按钮能一直
 * 停住；滚出屏幕就不再走。
 *
 * 人够多的时候三行分着放，每个人只出现一次；不够就每行都放所有人，每行换一种顺序。给键盘和读屏用的始终只有一份名单，
 * 为了铺满、接上而多出来的卡片都对读屏藏起来。减弱动效时（简洁模式也是）只留这一份，折成几行，不走；这一段全在样式里，
 * 不等脚本。没有脚本时每行可以自己横着滚。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import PauseButton from './PauseButton.vue'
import { useScene } from './useScene.ts'
import { contributors, contributorsUrl, contributeUrl, type Contributor } from '../../contributors.ts'

/** 标题的 id，名单用它当名字。 */
defineProps<{ title: string }>()

const LINKS = [
  { text: '参与贡献', href: contributeUrl },
  { text: '全部贡献记录', href: contributorsUrl },
]

/** 三排从后往前：每秒走多少像素（正的往左、负的往右），卡片多大。 */
const TIERS = [
  { pace: 18, size: 0.84 },
  { pace: -25, size: 0.92 },
  { pace: 36, size: 1 },
]
/** 分到每行还有这么多位，才分着放；再少，一行里会接连看到同一个人。 */
const ENOUGH = 10
/** 松手、滚动给的速度最多多快（像素每秒）；要多久回到平时的速度（秒）。 */
const FASTEST = 1400
const SETTLE = 0.4

const apart = contributors.length >= TIERS.length * ENOUGH

/**
 * 第 r 排的人。分着放时每三个人里取一个；不分时所有人都在，最前排按名单的顺序，后面两排隔几位取一个、换一种顺序，
 * 免得同一个人上下对成一列。
 */
function lineUp(r: number) {
  const n = contributors.length
  if (apart) return contributors.filter((_, i) => i % TIERS.length === r)
  const behind = TIERS.length - 1 - r
  if (!behind) return contributors
  // 隔几位取一个要能把所有人都取到，所以和人数不能有公约数。
  const divisor = (a: number, b: number): number => (b ? divisor(b, a % b) : a)
  let skip = Math.max(1, Math.round(n * (0.52 - behind * 0.12)))
  while (divisor(skip, n) > 1) skip += 1
  return contributors.map((_, i) => contributors[(behind * 2 + i * skip) % n])
}

const rows = TIERS.map((tier, r) => ({
  ...tier,
  people: lineUp(r),
  /** 这一排的人最前排都有，只是为了铺满。 */
  copy: !apart && r < TIERS.length - 1,
  width: 0, // 一份名单多宽
  x: 0, // 往左走了多少，到 width 就回到 0
  speed: 0, // 现在的速度，像素每秒，往左是正的
}))
type Row = (typeof rows)[number]

const wall = ref<HTMLElement | null>(null)
const tracks: (HTMLElement | null)[] = rows.map(() => null)
const still = ref(false)
const started = ref(false)
const paused = ref(false)
const dragging = ref(-1)
const moving = computed(() => started.value && !still.value)

/** 每一行要首尾相接，前后各补几份。真的那一份编号是 0，前面补的是负数，后面补的是正数。 */
const extra = ref(rows.map(() => ({ before: 0, after: 0 })))
const sets = computed(() => extra.value.map(({ before, after }) => (moving.value ? Array.from({ length: before + 1 + after }, (_, i) => i - before) : [0])))

let hover = false
let focus = false
let seen = false
let frame = 0
let last = 0
let hold: { row: number; id: number; from: number; at: number; time: number; speed: number } | null = null

const cruise = (row: Row) => (paused.value || hover || focus || hold ? 0 : row.pace)
const limit = (v: number) => Math.max(-FASTEST, Math.min(FASTEST, v))

function place(r: number) {
  const track = tracks[r]
  if (track) track.style.transform = moving.value ? `translate3d(${-extra.value[r].before * rows[r].width - rows[r].x}px, 0, 0)` : ''
}
function shift(r: number, d: number) {
  const row = rows[r]
  if (row.width) row.x = (((row.x + d) % row.width) + row.width) % row.width
  place(r)
}

function step(now: number) {
  const dt = Math.min(now - last, 50) / 1000
  last = now
  let busy = false
  rows.forEach((row, r) => {
    if (r === dragging.value) return
    row.speed += (cruise(row) - row.speed) * (1 - Math.exp(-dt / SETTLE))
    shift(r, row.speed * dt)
    busy ||= cruise(row) !== 0 || Math.abs(row.speed) > 1
  })
  // 都停稳了就不再占着每一帧。
  frame = busy && seen && moving.value ? requestAnimationFrame(step) : 0
}
function run() {
  if (frame || !seen || !moving.value) return
  last = performance.now()
  frame = requestAnimationFrame(step)
}

/** 量每一行的一份名单有多宽，算前后各要补几份才能盖满屏幕。 */
async function measure() {
  if (!wall.value) return
  const screen = wall.value.clientWidth
  extra.value = rows.map((row, r) => {
    const track = tracks[r]
    const width = track?.children[0]?.getBoundingClientRect().width
    if (!track || !width) return extra.value[r]
    // 第一次量的时候让几行错开，免得卡片左边对齐成一条线。
    row.x = row.width ? (row.x * width) / row.width : (r * 92) % width
    row.width = width
    const lead = parseFloat(getComputedStyle(track).paddingLeft)
    return { before: Math.ceil(lead / width), after: Math.max(1, Math.ceil((screen - lead) / width)) }
  })
  await nextTick()
  rows.forEach((_, r) => place(r))
  run()
}

let resize: ResizeObserver | undefined
useScene(wall, {
  start() {
    started.value = true
    resize = new ResizeObserver(() => void measure())
    if (wall.value) resize.observe(wall.value)
    void document.fonts?.ready.then(measure)
  },
  visible(on) {
    seen = on
    run()
  },
  still(on) {
    still.value = on
    void nextTick(measure)
  },
  relook() {},
})

// ── 横着拖一行 ─────────────────────────────────────────────────────────

let dragged = false

function onDown(row: number, e: PointerEvent) {
  dragged = false
  if (!moving.value || e.button !== 0) return
  hold = { row, id: e.pointerId, from: e.clientX, at: e.clientX, time: e.timeStamp, speed: 0 }
}
function onMove(e: PointerEvent) {
  if (hold?.id !== e.pointerId) return
  if (dragging.value < 0) {
    if (Math.abs(e.clientX - hold.from) < 6) return
    dragged = true
    dragging.value = hold.row
    ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
  }
  const d = hold.at - e.clientX
  const dt = Math.max(e.timeStamp - hold.time, 1) / 1000
  hold.speed += (d / dt - hold.speed) * 0.4
  hold.at = e.clientX
  hold.time = e.timeStamp
  shift(hold.row, d)
}
function onUp(e: PointerEvent) {
  if (hold?.id !== e.pointerId) return
  // 停住再松手，就不带惯性。
  if (dragging.value >= 0) rows[hold.row].speed = e.timeStamp - hold.time > 90 ? 0 : limit(hold.speed)
  dragging.value = -1
  hold = null
  run()
}
/** 拖完松手的那一下不算点链接。 */
function onClick(e: MouseEvent) {
  if (!dragged) return
  e.preventDefault()
  e.stopPropagation()
  dragged = false
}
function onWheel(r: number, e: WheelEvent) {
  if (!moving.value || Math.abs(e.deltaX) <= Math.abs(e.deltaY)) return
  e.preventDefault()
  rows[r].speed = 0
  shift(r, e.deltaX * (e.deltaMode === 1 ? 16 : 1))
  run()
}

// ── 停下来看 ────────────────────────────────────────────────────────────

function onHover(e: PointerEvent) {
  if (e.pointerType === 'touch') return
  hover = e.type === 'pointerenter'
  run()
}
/** 键盘走到哪张卡片，就把它挪到版心的左边。 */
function onFocus(r: number, e: FocusEvent) {
  const link = e.target as HTMLElement
  if (!moving.value || !link.matches(':focus-visible')) return
  focus = true
  rows[r].speed = 0
  rows[r].x = link.closest('li')?.offsetLeft ?? 0
  place(r)
}
function onBlur() {
  focus = false
  run()
}
function toggle(on: boolean) {
  paused.value = on
  run()
}

let lastY = 0
function onScroll() {
  const d = window.scrollY - lastY
  lastY = window.scrollY
  if (!seen || !moving.value) return
  for (const row of rows) if (cruise(row)) row.speed = limit(row.speed + d * Math.sign(row.pace) * 1.2)
  run()
}
onMounted(() => {
  lastY = window.scrollY
  window.addEventListener('scroll', onScroll, { passive: true })
})
onBeforeUnmount(() => {
  window.removeEventListener('scroll', onScroll)
  cancelAnimationFrame(frame)
  resize?.disconnect()
})

/** 名字下面的小字：写了身份的写身份，其他人写 GitHub 账号。 */
const aside = (p: Contributor) => (p.role === '贡献者' ? `@${p.login}` : [p.role, p.affiliation].filter(Boolean).join(' · '))
</script>

<template>
  <div class="hg-people">
    <slot />

    <div ref="wall" class="hg-people__wall" :class="{ 'is-moving': moving }" @pointerenter="onHover" @pointerleave="onHover" @click.capture="onClick">
      <div
        v-for="(row, r) in rows"
        :key="r"
        class="hg-people__row"
        :class="{ 'is-copy': row.copy, 'is-dragging': dragging === r }"
        :style="{ '--tier': row.size }"
        :aria-hidden="row.copy || undefined"
        @pointerdown="onDown(r, $event)"
        @pointermove="onMove"
        @pointerup="onUp"
        @pointercancel="onUp"
        @wheel="onWheel(r, $event)"
        @focusin="onFocus(r, $event)"
        @focusout="onBlur"
      >
        <div :ref="(el) => (tracks[r] = el as HTMLElement | null)" class="hg-people__track">
          <ul v-for="n in sets[r]" :key="n" class="hg-people__set" :aria-labelledby="title" :aria-hidden="n ? true : undefined">
            <li v-for="p in row.people" :key="p.login">
              <a
                class="hg-people__card"
                :href="p.url"
                target="_blank"
                rel="noreferrer"
                draggable="false"
                :tabindex="n || row.copy ? -1 : undefined"
                :aria-label="`${p.name}，${p.role}，GitHub 主页（新窗口）`"
              >
                <span class="hg-people__face">
                  <img v-if="p.avatar" :src="withBase(p.avatar)" alt="" width="320" height="320" loading="lazy" decoding="async" draggable="false" />
                  <template v-else>{{ [...p.name][0] }}</template>
                </span>
                <span class="hg-people__who">
                  <strong>{{ p.name }}</strong>
                  <span>{{ aside(p) }}</span>
                </span>
              </a>
            </li>
          </ul>
        </div>
      </div>
    </div>

    <div class="hg-people__foot">
      <a v-for="l in LINKS" :key="l.text" class="hg-people__link" :href="l.href" target="_blank" rel="noreferrer">
        {{ l.text }}
        <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M7 17 17 7M9 7h8v8" /></svg>
      </a>
      <PauseButton class="hg-people__pause" :class="{ 'is-ready': moving }" :model-value="paused" label="滚动" @update:model-value="toggle" />
    </div>
  </div>
</template>

<style scoped>
/* ---------- 名单：平时折成几行；允许动效时是铺到屏幕两边的三行，两头慢慢隐去 ---------- */

.hg-people__wall {
  --card: 18px;
  --gap: 14px;
  display: flex;
  flex-wrap: wrap;
  gap: var(--gap);
  margin: 36px 0 32px;
}

.hg-people__row,
.hg-people__track,
.hg-people__set {
  display: contents;
}

.hg-people__row.is-copy {
  display: none;
}

.hg-people__set li {
  flex: none;
  margin: 0;
  list-style: none;
}

@media (prefers-reduced-motion: no-preference) {
  .hg-shell:not([data-hg-motion='reduce']) .hg-people__wall {
    /* 版心左边离屏幕左边多远；没有脚本时卡片从这里开始排。 */
    --pad: max(var(--home-pad), calc(50vw - var(--hg-shell-max) / 2 + var(--home-pad)));
    --fade: clamp(28px, 11vw, 190px);
    display: grid;
    /* 上下多留一点放卡片的影子，再用外边距收回来。 */
    margin: 16px calc(50% - 50vw) 12px;
    padding: 20px 0;
    overflow: hidden;
    overflow: clip;
    mask-image: linear-gradient(90deg, transparent, #000 var(--fade), #000 calc(100% - var(--fade)), transparent);
  }

  .hg-shell:not([data-hg-motion='reduce']) .hg-people__row {
    --size: var(--tier);
    display: block;
    min-width: 0;
    overflow: auto hidden;
    scrollbar-width: none;
  }

  .hg-shell:not([data-hg-motion='reduce']) .is-moving .hg-people__row {
    overflow: visible;
    cursor: grab;
    touch-action: pan-y pinch-zoom;
    user-select: none;
  }

  .hg-shell:not([data-hg-motion='reduce']) .hg-people__track {
    display: flex;
    width: max-content;
    padding-left: var(--pad);
  }

  .hg-shell:not([data-hg-motion='reduce']) .is-moving .hg-people__track {
    will-change: transform;
  }

  .hg-shell:not([data-hg-motion='reduce']) .hg-people__set {
    position: relative;
    display: flex;
    flex: none;
    margin: 0;
    padding: 0;
  }

  .hg-shell:not([data-hg-motion='reduce']) .hg-people__set li {
    padding-right: var(--gap);
  }

  .hg-people__wall .hg-people__row.is-dragging,
  .hg-people__wall .hg-people__row.is-dragging a {
    cursor: grabbing;
  }
}

/* ---------- 一张卡片：左边头像，右边名字和账号 ---------- */

.hg-people__card {
  display: flex;
  align-items: center;
  gap: 0.76em;
  padding: 0.65em 1.3em 0.65em 0.65em;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-ink) 9%, transparent);
  border-radius: 1.2em;
  background: color-mix(in srgb, var(--hg-surface) 74%, transparent);
  box-shadow: 0 10px 24px -18px color-mix(in srgb, #0F172A 50%, transparent);
  color: var(--hg-ink);
  font-size: calc(var(--card) * var(--size, 1));
  text-decoration: none;
  white-space: nowrap;
  transition: opacity var(--motion-base) var(--motion-ease-out), transform var(--motion-fast) var(--motion-ease-out),
    border-color var(--motion-fast) var(--motion-ease-out), background-color var(--motion-fast) var(--motion-ease-out);
}

/* 暗色下是一层淡淡的玻璃，上沿有一道光。 */
.dark .hg-people__card {
  background: linear-gradient(180deg, color-mix(in srgb, var(--hg-ink) 9%, transparent), color-mix(in srgb, var(--hg-ink) 4%, transparent));
  box-shadow: inset 0 1px 0 color-mix(in srgb, var(--hg-ink) 8%, transparent);
}

.hg-people__card:hover {
  border-color: color-mix(in srgb, var(--hg-ink) 26%, transparent);
  text-decoration: none;
  transform: translateY(-3px);
}

.hg-people__card:hover {
  background: var(--hg-surface);
}

/* 看哪一位，其他人就淡一点。 */
.hg-people__wall:has(.hg-people__card:hover) .hg-people__card:not(:hover) {
  opacity: 0.5;
}

.hg-people__face {
  position: relative;
  display: grid;
  flex: none;
  place-items: center;
  width: 2.8em;
  height: 2.8em;
  border-radius: 0.78em;
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-weight: 700;
}

.hg-people__face img {
  display: block;
  width: 100%;
  height: 100%;
  border-radius: inherit;
  object-fit: cover;
}

/* 头像的底色各种各样，描一圈细边，浅的也看得出边界。 */
.hg-people__face::after {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: inherit;
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--hg-ink) 12%, transparent);
}

.hg-people__who {
  display: grid;
  gap: 1px;
}

.hg-people__who strong {
  font-family: var(--hg-font-display);
  font-size: 1em;
  font-weight: 700;
  line-height: 1.35;
}

.hg-people__who span {
  color: var(--hg-ink-2);
  font-size: max(12px, 0.76em);
  line-height: 1.4;
}

/* ---------- 下面一行：两个链接，右边是暂停 ---------- */

.hg-people__foot {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px 28px;
}

.hg-people__link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border-radius: var(--hg-radius-control);
  color: var(--hg-ink);
  font-size: 16px;
  font-weight: 600;
  text-decoration: none;
}

.hg-people__link:hover {
  text-decoration: underline;
  text-underline-offset: 4px;
}

.hg-people__link svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: transform var(--motion-fast) var(--motion-ease-out);
}

.hg-people__link:hover svg {
  transform: translateX(3px);
}

.hg-people__foot .hg-people__pause {
  display: none;
  margin-left: auto;
  visibility: hidden;
}

@media (prefers-reduced-motion: no-preference) {
  .hg-shell:not([data-hg-motion='reduce']) .hg-people__foot .hg-people__pause {
    display: grid;
  }
}

.hg-people__foot .hg-people__pause.is-ready {
  visibility: visible;
}

.hg-people__card:focus-visible,
.hg-people__link:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 3px;
}

@media (max-width: 767px) {
  .hg-people__wall {
    --card: 16px;
    --gap: 10px;
  }
}
</style>

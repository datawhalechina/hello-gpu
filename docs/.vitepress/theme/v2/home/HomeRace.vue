<script setup lang="ts">
/**
 * 首页「一关怎么走」：拿第一关（1-1 一千道加法）的题真的玩一遍。左边四步跟着读者走到哪亮到哪。
 *
 * 先猜 1000 道加法谁先交卷，猜完两边开赛；比完可以换个题目数量再比，最后请读者去关卡里拿星。
 * 规则、拍数、快慢放和解读全部是那一关 challenge.ts 里的纯函数，和关卡里一样，都是模拟，画面上写明。
 * 这里不记进度、不发星：猜的结果只在这一节里用。
 *
 * 1000 格用 SVG 图案铺满，做完的、在算的各盖一层，整张图只有几个元素（同关卡里的 AdditionRace）。
 * 离开视口就暂停；减弱动效时直接给结果。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, useId, watch } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import { isPublished, stageById, stageHref } from '@course/outline.ts'
import { useProgress } from '@course/useProgress.ts'
import {
  crewAt, crewLap, CREW_BEATS, CREW_SIZE, describeRace, paceAt, profAt, profLap, PROF_BEATS, racePace, STAGE_ID, type Race,
} from '../../../../novice/thousand-additions/challenge.ts'

type Side = 'prof' | 'crew'

const STEPS = [
  { key: 'mission', name: '任务', text: ['一句话说清这一关要做成什么。'] },
  { key: 'predict', name: '先猜', text: ['动手之前先猜结果，', '猜错不扣分。'] },
  { key: 'lab', name: '动手', text: ['拖一拖、改一改，', '看 GPU 怎么反应。'] },
  { key: 'star', name: '星级', text: ['完成挑战，', '最多拿三颗星。'] },
]
const COUNTS = [1, 10, 100, 1000]
const COLS = 40
const CELL = 10

const uid = useId()
const stage = stageById(STAGE_ID)!
const href = withBase(isPublished(stage) ? stageHref(stage) : '/preface/')

const n = ref(1000)
const pick = ref<Side | null>(null)
/** 比完了几场。 */
const runs = ref(0)
const ms = ref(0)
const playing = ref(false)

const race = computed<Race>(() => ({ n: n.value, kind: 'add' }))
const pace = computed(() => racePace(race.value))
const now = computed(() => paceAt(pace.value, ms.value))
const over = computed(() => ms.value >= pace.value.total)
const beat = computed(() => Math.floor(now.value.beat))
const prof = computed(() => profAt(n.value, now.value.beat))
const crew = computed(() => crewAt(race.value, now.value.beat))
const laps = computed(() => ({ prof: profLap(n.value).beats, crew: crewLap(race.value).beats }))
const winner = computed<Side>(() => (laps.value.prof < laps.value.crew ? 'prof' : 'crew'))

/** 走到第几步：猜之前和第一场比赛是「先猜」，比完一场是「动手」，自己换过数量再比完一场是「星级」。 */
const step = computed(() => (runs.value === 0 ? 1 : runs.value === 1 ? 2 : 3))

/** 前 count 格：先盖满整行，再盖最后一行的前几格。 */
function cells(from: number, to: number) {
  const list = []
  for (let k = from; k < to;) {
    const row = Math.floor(k / COLS)
    const col = k % COLS
    const full = col === 0 ? Math.floor((to - k) / COLS) : 0
    const width = full ? COLS : Math.min(COLS - col, to - k)
    list.push({ x: col * CELL, y: row * CELL, width: width * CELL, height: (full || 1) * CELL })
    k += full ? full * COLS : width
  }
  return list
}

const lanes = computed(() => [
  {
    key: 'prof' as Side,
    name: '1 位教授',
    rule: `${PROF_BEATS} 拍算完一道，一道接一道`,
    ask: '教授先交卷',
    unit: '一格是一道题',
    done: cells(0, prof.value.done),
    busy: pick.value && !prof.value.finished ? cells(prof.value.done, prof.value.done + 1) : [],
    status: prof.value.finished ? `交卷：${laps.value.prof} 拍` : `做完 ${prof.value.done} / ${n.value} 道`,
    finished: prof.value.finished,
  },
  {
    key: 'crew' as Side,
    name: `${CREW_SIZE} 个学徒`,
    rule: `${CREW_BEATS} 拍才算完一道，但能同时动笔`,
    ask: '学徒先交卷',
    unit: '一格是一个学徒',
    done: cells(0, crew.value.finished ? crew.value.worked : 0),
    busy: pick.value && !crew.value.finished ? cells(0, crew.value.busy) : [],
    status: crew.value.finished ? `交卷：${laps.value.crew} 拍` : `${crew.value.busy} 人在算`,
    finished: crew.value.finished,
  },
])

const line = computed(() => {
  if (!pick.value) return ''
  if (over.value) {
    const said = runs.value === 1 ? (pick.value === winner.value ? '猜对了。' : '没猜对也不扣分。') : ''
    return said + describeRace(race.value)
  }
  if (now.value.phase === 'slow') return '慢放中：看学徒同时动笔。'
  if (now.value.phase === 'hold') return `学徒交卷了！这时教授才做完 ${prof.value.done} 道。`
  if (now.value.phase === 'fast') return `快进中：教授还有 ${n.value - prof.value.done} 道，一道接一道做。`
  return '比赛开始。'
})

// ── 播放 ────────────────────────────────────────────────────────────────

const { state } = useProgress()
const result = ref<HTMLElement | null>(null)
let raf = 0
let last = 0

function finish() {
  playing.value = false
  cancelAnimationFrame(raf)
  ms.value = pace.value.total
  runs.value += 1
}

function frame(time: number) {
  if (!playing.value) return
  ms.value = Math.min(pace.value.total, ms.value + Math.max(0, time - last))
  last = time
  if (over.value) return finish()
  raf = requestAnimationFrame(frame)
}

function resume() {
  if (playing.value || !pick.value || over.value) return
  playing.value = true
  last = performance.now()
  raf = requestAnimationFrame(frame)
}

function start() {
  playing.value = false
  cancelAnimationFrame(raf)
  ms.value = 0
  if (state.prefs.reducedMotion || state.prefs.plain || matchMedia('(prefers-reduced-motion: reduce)').matches) return finish()
  resume()
}

async function choose(side: Side) {
  pick.value = side
  start()
  // 按钮收起来了，键盘焦点交给下面那句话。
  await nextTick()
  result.value?.focus({ preventScroll: true })
}

watch(n, start)

const root = ref<HTMLElement | null>(null)
let observer: IntersectionObserver | null = null
onMounted(() => {
  if (typeof IntersectionObserver === 'undefined' || !root.value) return
  observer = new IntersectionObserver((entries) => {
    if (entries[entries.length - 1].isIntersecting) return resume()
    playing.value = false
    cancelAnimationFrame(raf)
  })
  observer.observe(root.value)
})
onBeforeUnmount(() => {
  cancelAnimationFrame(raf)
  observer?.disconnect()
})
</script>

<template>
  <div ref="root" class="hg-race">
    <ol class="hg-race__steps">
      <li
        v-for="(s, i) in STEPS"
        :key="s.key"
        class="hg-race__step"
        :class="[`is-${s.key}`, { 'is-now': i === step, 'is-past': i < step }]"
        :aria-current="i === step ? 'step' : undefined"
      >
        <span class="hg-race__key" aria-hidden="true">
          <svg v-if="i < step" viewBox="0 0 16 16" width="14" height="14"><path d="m4 8.5 2.7 2.7L12 5.4" /></svg>
        </span>
        <strong>{{ s.name }}</strong>
        <span class="hg-race__what"><span v-for="part in s.text" :key="part">{{ part }}</span></span>
      </li>
    </ol>

    <div class="hg-race__play" role="group" :aria-labelledby="`${uid}-q`">
      <p class="hg-race__meta">
        <span>{{ stage.code }} {{ stage.title }}</span>
        <span class="hg-race__sim">模拟</span>
      </p>
      <h3 :id="`${uid}-q`" class="hg-race__q">{{ n }} 道加法，谁先交卷？</h3>

      <div class="hg-race__lanes">
        <div
          v-for="l in lanes"
          :key="l.key"
          class="hg-race__lane"
          :class="{ 'is-won': over && pick && l.key === winner, 'is-picked': pick === l.key }"
        >
          <p class="hg-race__who">
            <strong>{{ l.name }}</strong>
            <span v-if="pick === l.key && runs < 2" class="hg-race__mine">你猜的</span>
          </p>
          <p class="hg-race__rule">{{ l.rule }}</p>
          <svg class="hg-race__grid" :viewBox="`0 0 ${COLS * CELL} ${(1000 / COLS) * CELL}`" aria-hidden="true">
            <defs>
              <pattern
                v-for="kind in ['idle', 'done', 'busy']"
                :id="`${uid}-${l.key}-${kind}`"
                :key="kind"
                :width="CELL"
                :height="CELL"
                patternUnits="userSpaceOnUse"
              >
                <rect x="1.2" y="1.2" width="7.6" height="7.6" rx="2.2" :class="`c-${kind}`" />
              </pattern>
            </defs>
            <rect :width="COLS * CELL" height="250" :fill="`url(#${uid}-${l.key}-idle)`" />
            <rect v-for="(c, i) in l.done" :key="`d${i}`" v-bind="c" :fill="`url(#${uid}-${l.key}-done)`" />
            <rect v-for="(c, i) in l.busy" :key="`b${i}`" v-bind="c" :fill="`url(#${uid}-${l.key}-busy)`" />
          </svg>
          <p class="hg-race__foot">
            <button v-if="!pick" type="button" class="hg-race__pick" @click="choose(l.key)">{{ l.ask }}</button>
            <template v-else>
              <strong class="hg-race__status">{{ l.status }}</strong>
              <span class="hg-race__unit">{{ l.unit }}</span>
            </template>
          </p>
        </div>
      </div>

      <div v-if="pick" class="hg-race__after">
        <p ref="result" class="hg-race__line" tabindex="-1">
          <span v-if="!over" class="hg-race__beat">第 {{ beat }} 拍</span>
          <span :role="over ? 'status' : undefined">{{ line }}</span>
        </p>
        <div v-if="runs > 0" class="hg-race__more">
          <Knob v-model="n" label="换个数量再比一场" :options="COUNTS" unit=" 道" />
          <a class="hg-race__go" :href="href">
            去这一关拿星
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
          </a>
        </div>
      </div>
      <p v-else class="hg-race__line">选一边，马上开赛。</p>
    </div>
  </div>
</template>

<style scoped>
.hg-race {
  display: grid;
  grid-template-columns: minmax(200px, 0.36fr) minmax(0, 1fr);
  gap: 20px 56px;
}

.hg-race p {
  margin: 0;
}

/* ---------- 左边四步：一条竖线串起来，走到哪亮到哪；颜色和关卡里一致 ---------- */

.hg-race__steps {
  display: flex;
  flex-direction: column;
  margin: 0;
  padding: 26px 0 0;
  list-style: none;
}

.hg-race__step {
  --step: var(--hg-accent-ink);
  position: relative;
  display: grid;
  grid-template-columns: 26px minmax(0, 1fr);
  gap: 2px 16px;
  align-items: center;
  margin: 0;
  padding: 0 0 34px;
}

.hg-race__step.is-predict { --step: var(--hg-violet-ink); }
.hg-race__step.is-lab { --step: var(--hg-sky-ink); }
.hg-race__step.is-star { --step: var(--hg-amber-ink); }

.hg-race__step:not(:last-child)::after {
  content: '';
  position: absolute;
  top: 32px;
  bottom: 6px;
  left: 12px;
  width: 2px;
  border-radius: 1px;
  background: var(--hg-border-strong);
}

.hg-race__step.is-past:not(:last-child)::after {
  background: var(--step);
}

.hg-race__key {
  display: grid;
  place-items: center;
  width: 26px;
  height: 26px;
  border: 2px solid var(--hg-border-strong);
  border-radius: 8px;
  background: var(--hg-surface);
  transition: background-color var(--motion-base) var(--motion-ease-out), border-color var(--motion-base) var(--motion-ease-out),
    box-shadow var(--motion-base) var(--motion-ease-out);
}

.hg-race__key svg {
  fill: none;
  stroke: var(--hg-surface);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.is-past .hg-race__key {
  border-color: var(--step);
  background: var(--step);
}

.is-now .hg-race__key {
  border-color: var(--step);
  box-shadow: 0 0 0 5px color-mix(in srgb, var(--step) 16%, transparent), inset 0 0 0 4px var(--hg-surface);
  background: var(--step);
}

.hg-race__step strong {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-display);
  font-size: 20px;
  line-height: 1.3;
  transition: color var(--motion-base) var(--motion-ease-out);
}

.is-now strong,
.is-past strong {
  color: var(--hg-ink);
}

.hg-race__what {
  grid-column: 2;
  color: var(--hg-ink-2);
  font-size: 15px;
}

/* 折行时在逗号后面折，不拆开词。 */
.hg-race__what > span {
  display: inline-block;
}

/* ---------- 右边：第一关的题 ---------- */

.hg-race__play {
  padding: 30px 34px 32px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 28px;
  background: var(--hg-surface);
  box-shadow: 0 30px 70px -30px rgba(15, 23, 42, 0.24);
}

.dark .hg-race__play {
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.05) inset, 0 40px 80px -30px rgba(0, 0, 0, 0.6);
}

.hg-race__meta {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.hg-race__sim {
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  font-size: 12px;
}

.hg-race__q {
  margin: 4px 0 22px;
  font-size: 28px;
  letter-spacing: -0.01em;
}

.hg-race__lanes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 28px;
}

.hg-race__who {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 18px;
}

.hg-race__mine {
  padding: 0 8px;
  border-radius: var(--hg-radius-pill);
  background: color-mix(in srgb, var(--hg-violet) 14%, transparent);
  color: var(--hg-violet-ink);
  font-size: 12px;
  font-weight: 600;
  line-height: 20px;
}

.hg-race__rule {
  color: var(--hg-ink-2);
  font-size: 14px;
}

.hg-race__grid {
  display: block;
  width: 100%;
  height: auto;
  margin: 12px 0 14px;
}

.c-idle { fill: color-mix(in srgb, var(--hg-border-strong) 55%, var(--hg-surface)); }
.c-done { fill: var(--hg-accent); }
.c-busy { fill: var(--hg-amber); }

.hg-race__foot {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 2px 12px;
  min-height: 44px;
}

.hg-race__status {
  font-family: var(--hg-font-display);
  font-size: 18px;
  font-variant-numeric: tabular-nums;
}

.is-won .hg-race__status {
  color: var(--hg-accent-ink);
}

.hg-race__unit {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.hg-race__pick {
  width: 100%;
  min-height: 44px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 15px;
  font-weight: 600;
  cursor: pointer;
  transition: background-color var(--motion-fast) var(--motion-ease-out), color var(--motion-fast) var(--motion-ease-out),
    border-color var(--motion-fast) var(--motion-ease-out);
}

.hg-race__pick:hover {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.hg-race__line {
  min-height: 3.2em;
  margin-top: 16px !important;
  color: var(--hg-ink-2);
  font-size: 15px;
  text-wrap: pretty;
}

.hg-race__line:focus {
  outline: none;
}

.hg-race__beat {
  display: inline-block;
  min-width: 5.4em;
  color: var(--hg-ink);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.hg-race__more {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px 20px;
  margin-top: 8px;
}

.hg-race__more :deep(.hg-knob__caption) {
  display: none;
}

.hg-race__go {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  min-height: 48px;
  padding: 0 22px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-ink);
  color: var(--hg-surface);
  font-weight: 600;
  text-decoration: none;
}

.hg-race__go:hover {
  text-decoration: none;
}

.hg-race__go svg {
  fill: none;
  stroke: currentColor;
  stroke-width: 1.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: transform var(--motion-fast) var(--motion-ease-out);
}

.hg-race__go:hover svg {
  transform: translateX(3px);
}

.hg-race__pick:focus-visible,
.hg-race__go:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 3px;
}

@media (max-width: 899px) {
  .hg-race {
    grid-template-columns: minmax(0, 1fr);
  }

  /* 四步横过来：只留名字，走到的那一步下面写一句话。 */
  .hg-race__steps {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    padding: 0;
  }

  .hg-race__step {
    grid-template-columns: minmax(0, 1fr);
    align-content: start;
    gap: 8px;
    padding: 0 12px 0 0;
  }

  .hg-race__step:not(:last-child)::after {
    top: 12px;
    right: 6px;
    bottom: auto;
    left: 34px;
    width: auto;
    height: 2px;
  }

  .hg-race__what {
    grid-column: 1;
    font-size: 14px;
  }
}

@media (max-width: 639px) {
  .hg-race__what {
    display: none;
  }

  .hg-race__play {
    padding: 22px 18px 24px;
    border-radius: 22px;
  }

  .hg-race__q {
    margin-bottom: 16px;
    font-size: 23px;
  }

  .hg-race__lanes {
    grid-template-columns: minmax(0, 1fr);
    gap: 18px;
  }

  .hg-race__grid {
    margin: 10px 0;
  }

  .hg-race__go {
    flex: 1;
    justify-content: center;
  }
}
</style>

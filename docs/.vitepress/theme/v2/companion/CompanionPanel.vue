<script setup lang="ts">
/**
 * 陪学小窗：浮在页面右下角，不推动正文。话少时窗也小，跟着内容长高；能拖着走、拉大拉小、缩成一条、收回角落。
 * 小核坐在小窗的左上角；它走到页面上指东西时，这里的位子空着。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import Mascot from '@kit/Mascot.vue'
import RichText from '@kit/RichText.vue'
import { plainText } from '@course/richText.ts'
import { shortTitle } from '@course/companion/page.ts'
import { SAMPLE_PATH } from '@course/companion/sample.ts'
import { TASKS } from '@course/companion/prompt.ts'
import { activeChallenge } from '@course/useChallenge.ts'
import ChatRow from './ChatRow.vue'
import CompanionTurn from './CompanionTurn.vue'
import CpIcon from './CpIcon.vue'
import { spot } from './guide.ts'
import {
  answer, awake, busy, came, chat, chatOnly, close, dropWeak, goOn, guess, hereNow, home, look, mood, newChat, nextStep, openChat, past, prefs, quote, remember,
  removeChats, sample, send, startSample, startTour, stop, teach, thinking, toSetup, tour, turns, view, want,
} from './store.ts'

const props = defineProps<{ code: string; title: string; path: string; plain: boolean }>()

const panel = ref<HTMLElement | null>(null)
const seat = ref<HTMLElement | null>(null)
const body = ref<HTMLElement | null>(null)
const inner = ref<HTMLElement | null>(null)
const box = ref<HTMLTextAreaElement | null>(null)
const words = ref('')

/** 看到哪一节：小窗打开时、滚动停下时更新。 */
const here = ref('')
const away = computed(() => !!spot.at)
const status = computed(() => (sample.value ? '示例对话，台词是写好的'
  : thinking.value ? '在想……'
    : !awake.value ? '还睡着'
      : here.value ? `在看：${here.value}` : props.title))

/** 缩成一条时露出来的话：小核没地方站时替它说那一句，不然是刚说的最后一两句。 */
const latest = computed(() => {
  if (spot.line && !spot.at) return spot.line
  const turn = turns.value.findLast((t) => t.role === 'agent')
  const text = turn?.role === 'agent' ? turn.blocks.findLast((b) => b.kind === 'text') : undefined
  if (thinking.value || text?.kind !== 'text') return busy.value ? '在想……' : '我在这儿，点一下接着聊。'
  const said = plainText(text.text.replace(/\*\*/g, '')).replace(/\s+/g, ' ').trim()
  const parts = said.match(/[^。！？]+[。！？]?/g) ?? [said]
  let out = ''
  for (const p of parts.reverse()) {
    if (out && out.length + p.length > 64) break
    out = p + out
  }
  return out.slice(-90).trim()
})

// ── 位置和大小（手机上是底部的一张，不能拖） ──────────────────────────────
const EDGE = 20
const MAX_TALL = 600
/** 读者拖到的位置；真正放的位置看 seated，浏览器窗口缩小了也留在屏幕里 */
const place = reactive({ right: EDGE, bottom: EDGE })
const vw = ref(innerWidth)
const vh = ref(innerHeight)
const between = (v: number, low: number, high: number) => Math.min(Math.max(v, low), Math.max(low, high))
/** 正文的字排到屏幕正中往右 304px 为止：窗口够宽就不压着字。 */
const autoWidth = computed(() => between(vw.value / 2 - 304 - EDGE * 2, 332, 392))
const width = computed(() => between(prefs.size?.w ?? autoWidth.value, 320, vw.value - 16))
/** 照现在的内容，窗口该多高 */
const tall = ref(300)
const dragging = ref(false)
const height = computed(() => prefs.size?.h ?? between(tall.value, 220, MAX_TALL))
const seated = computed(() => {
  const right = between(place.right, 8, vw.value - width.value - 8)
  const bottom = between(place.bottom, 8, vh.value - Math.min(height.value, 360) - 44)
  return { right: `${right}px`, bottom: `${bottom}px`, width: `${width.value}px`, '--low': `${bottom}px` }
})
const style = computed(() => ({ ...seated.value, '--tall': `${height.value}px`, '--kb': `${keyboard.value}px` }))

function drag(event: PointerEvent, kind: 'move' | 'size') {
  if (event.button || innerWidth < 768 || (event.target as HTMLElement).closest('button, a, input')) return
  event.preventDefault()
  const handle = event.currentTarget as HTMLElement
  const box = panel.value!.getBoundingClientRect()
  const from = { x: event.clientX, y: event.clientY, right: innerWidth - box.right, bottom: innerHeight - box.bottom, w: box.width, h: box.height }
  handle.setPointerCapture(event.pointerId)
  dragging.value = true
  const move = (e: PointerEvent) => {
    const [dx, dy] = [e.clientX - from.x, e.clientY - from.y]
    if (kind === 'move') {
      place.right = between(from.right - dx, 8, innerWidth - from.w - 8)
      place.bottom = between(from.bottom - dy, 8, innerHeight - from.h - 40)
    } else {
      prefs.size = { w: between(from.w - dx, 320, Math.min(640, innerWidth - from.right - 16)), h: between(from.h - dy, 320, innerHeight - from.bottom - 44) }
    }
  }
  handle.addEventListener('pointermove', move)
  handle.addEventListener('lostpointercapture', () => {
    handle.removeEventListener('pointermove', move)
    dragging.value = false
    if (kind === 'size') remember()
  }, { once: true })
}

/** 双击那个角：大小还给它自己定。 */
function autoSize() {
  prefs.size = null
  remember()
}

// ── 窗口跟着内容长高；聊天跟着往下滚，读者自己往上翻了就不动 ─────────────────
let stick = true
let was = 0
/** 只有真的往上滚了才算读者在翻：题目一下子长出两百多像素时，离底部远不等于在往上翻。 */
function onScroll() {
  const el = body.value
  if (!el) return
  if (el.scrollHeight - el.scrollTop - el.clientHeight < 48) stick = true
  else if (el.scrollTop < was) stick = false
  was = el.scrollTop
}
const grow = new ResizeObserver(() => {
  const [p, b, i] = [panel.value, body.value, inner.value]
  if (!p || !b || !i) return
  const pad = getComputedStyle(b)
  tall.value = Math.ceil(p.offsetHeight - b.offsetHeight + i.offsetHeight + parseFloat(pad.paddingTop) + parseFloat(pad.paddingBottom))
  if (stick && view.value === 'chat') b.scrollTop = b.scrollHeight
})
watch([inner, body], (els) => {
  grow.disconnect()
  stick = true
  for (const el of els) if (el) grow.observe(el)
}, { flush: 'post' })
watch(() => turns.value.length, () => { stick = true })

// ── 手机键盘弹出来时，把小窗抬到键盘上面 ─────────────────────────────────
const keyboard = ref(0)
const onViewport = () => {
  const v = window.visualViewport
  keyboard.value = v ? Math.max(0, innerHeight - v.height - v.offsetTop) : 0
}

function fit() {
  const el = box.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 132)}px`
}

function submit() {
  if (busy.value && !words.value.trim()) return stop()
  if (!words.value.trim() && !quote.value) return
  void send(words.value)
  words.value = ''
  void nextTick(fit)
}

function onEnter(event: KeyboardEvent) {
  // 输入法选字时按的回车不算（Safari 选完字那一下 isComposing 已经是 false，靠 229 认）
  if (event.isComposing || event.keyCode === 229 || event.shiftKey) return
  event.preventDefault()
  submit()
}

/** 打开以后焦点进小窗：能打字就在输入框，不然在窗口上，按 Tab 往下走、按 Esc 收起。手机上不自动弹键盘。 */
function focus() {
  if (look.value !== 'open') return
  const target = innerWidth >= 768 ? box.value ?? panel.value : panel.value
  target?.focus({ preventScroll: true })
}

function fresh() {
  newChat()
  void nextTick(focus)
}

const lookAround = () => { here.value = hereNow()?.title ?? '' }
let timer: ReturnType<typeof setTimeout> | undefined
function onPageScroll() {
  clearTimeout(timer)
  timer = setTimeout(lookAround, 160)
}
const onResize = () => {
  vw.value = innerWidth
  vh.value = innerHeight
}

onMounted(() => {
  window.visualViewport?.addEventListener('resize', onViewport)
  addEventListener('scroll', onPageScroll, { passive: true })
  addEventListener('resize', onResize)
  lookAround()
  focus()
})
onBeforeUnmount(() => {
  window.visualViewport?.removeEventListener('resize', onViewport)
  removeEventListener('scroll', onPageScroll)
  removeEventListener('resize', onResize)
  clearTimeout(timer)
  grow.disconnect()
  home.avatar = null
  home.panel = null
})
watch([seat, panel], () => {
  home.avatar = seat.value
  home.panel = panel.value
}, { flush: 'post', immediate: true })
watch([quote, view], () => void nextTick(focus))
watch(() => props.path, () => setTimeout(lookAround, 300))
watch([() => tour.value?.at, () => spot.ring], lookAround)

// ── 这会儿能做的事 ───────────────────────────────────────────────────────
const stuck = computed(() => {
  const c = activeChallenge.value
  return !!c && c.kind !== 'explore' ? c : null
})
const weak = computed(() => prefs.weak.slice(-2).reverse())

const askStuck = () => send('我卡住了', { task: TASKS.stuck })
const askAgain = () => send('没懂，换个说法', { task: TASKS.again })
const starters = computed(() => [
  ...(props.code ? [{ icon: 'walk' as const, name: '带我学这一关', note: '一节一节走，边看边动手', go: startTour }] : []),
  /^挑战/.test(here.value)
    ? { icon: 'here' as const, name: '题目在问什么', note: '要做到什么，已经给了什么', go: () => send('这道题在问什么？', { task: TASKS.goal }) }
    : { icon: 'here' as const, name: '讲讲这一节', note: here.value || '你正在看的地方', go: () => teach() },
  { icon: 'quiz' as const, name: '考考我', note: '就这一节，出一道题', go: () => send('考考我', { task: TASKS.quiz }) },
  ...(stuck.value ? [{ icon: 'stuck' as const, name: '我卡住了', note: '往前推一步，不报答案', go: askStuck }] : []),
])

interface Chip {
  name: string
  main?: boolean
  go: () => unknown
}
const chips = computed<Chip[]>(() => {
  if (busy.value) return sample.value ? [{ name: '不看了', go: newChat }] : []
  const end = turns.value.at(-1)
  if (end?.role === 'agent' && end.blocks.at(-1)?.kind === 'problem') return []
  if (sample.value) return [{ name: '再看一遍', go: () => startSample() }, ...(awake.value ? [{ name: '开始真的聊', main: true, go: newChat }] : [])]
  if (!awake.value) return []
  // 问完还没等到回答，页面就关了
  if (end?.role === 'user') return [{ name: '接着回答', main: true, go: answer }]
  const next = tour.value?.steps[tour.value.at + 1]
  const forward = next ? { name: `下一节：${shortTitle(next.title)}`, go: nextStep } : { name: '走完了', go: nextStep }
  // 还没猜的时候，该做的事在页面上，这里不亮
  if (guess.value) return [{ name: guess.value.words, main: guess.value.words !== '先不猜，直接看', go: goOn }, tour.value ? forward : { name: '没懂，换个说法', go: askAgain }]
  if (tour.value) return [{ ...forward, main: true }, { name: '没懂，换个说法', go: askAgain }]
  return [
    { name: '没懂，换个说法', go: askAgain },
    stuck.value?.record.failures ? { name: '我卡住了', go: askStuck } : { name: '考考我', go: () => send('考考我', { task: TASKS.quiz }) },
  ]
})

function onEsc() {
  if (busy.value) stop()
  else if (view.value === 'past') view.value = 'chat'
  else close()
}
</script>

<template>
  <!-- 缩成一条 -->
  <div v-if="look === 'mini'" ref="panel" class="hg-cp__mini" role="status" :style="seated">
    <button type="button" class="hg-cp__minitext" title="展开" @click="look = 'open'">
      <span v-if="!plain" v-show="!away" ref="seat" class="hg-cp__miniseat"><Mascot :mood="mood" :size="46" /></span>
      <span class="hg-cp__latest"><RichText :text="latest" /></span>
    </button>
    <button v-if="busy" type="button" class="hg-cp__icon" aria-label="停下" title="停下" @click="stop"><CpIcon name="stop" /></button>
    <button type="button" class="hg-cp__icon" aria-label="展开" title="展开" @click="look = 'open'"><CpIcon name="open" :size="16" /></button>
    <button type="button" class="hg-cp__icon" aria-label="收起" title="收起" @click="close"><CpIcon name="close" :size="16" /></button>
  </div>

  <!-- 展开 -->
  <aside v-else ref="panel" class="hg-cp__panel" :class="{ 'is-dragging': dragging }" :style="style" tabindex="-1" aria-label="小核陪学" @keydown.esc.stop="onEsc">
    <span class="hg-cp__grip" aria-hidden="true" title="拉大拉小，双击还原" @pointerdown="drag($event, 'size')" @dblclick="autoSize" />
    <header class="hg-cp__head" :class="{ 'is-away': away }" @pointerdown="drag($event, 'move')">
      <span v-if="!plain" ref="seat" class="hg-cp__seat"><Mascot v-if="!away" :mood="mood" :size="64" /></span>
      <p class="hg-cp__name"><strong>小核</strong><span>{{ status }}</span></p>
      <button v-if="turns.length && awake" type="button" class="hg-cp__icon" aria-label="新对话" title="新对话，这一段会留着" @click="fresh"><CpIcon name="plus" /></button>
      <a v-if="awake && !turns.length" class="hg-cp__icon" :href="withBase('/me/#companion')" aria-label="设置" title="换大模型，看 Key 存在哪" @click="toSetup()"><CpIcon name="settings" /></a>
      <button v-if="past.length" type="button" class="hg-cp__icon" :aria-pressed="view === 'past'" aria-label="聊过的" title="聊过的" @click="view = view === 'past' ? 'chat' : 'past'"><CpIcon name="past" /></button>
      <button v-if="turns.length" type="button" class="hg-cp__icon" aria-label="缩成一条" title="缩成一条" @click="look = 'mini'"><CpIcon name="mini" /></button>
      <button type="button" class="hg-cp__icon" aria-label="收起" title="收起" @click="close"><CpIcon name="close" /></button>
    </header>

    <div v-if="tour && view === 'chat'" class="hg-cp__rail" role="progressbar" :aria-valuenow="tour.at + 1" :aria-valuemax="tour.steps.length" aria-label="带学进度">
      <i v-for="(step, i) in tour.steps" :key="step.slug" :class="{ 'is-past': i < tour.at, 'is-now': i === tour.at }" :title="step.title" />
      <span>{{ tour.at + 1 }} / {{ tour.steps.length }}</span>
    </div>

    <div v-if="view === 'past'" ref="body" class="hg-cp__body">
      <div ref="inner" class="hg-cp__inner hg-cp__past">
        <h3>{{ code ? `在 ${code} 聊过的` : '在这一页聊过的' }}</h3>
        <ChatRow v-for="c in past" :key="c.id" :chat="c" :on="c.id === chat.meta?.id" drop @open="openChat(c.id)" @drop="removeChats(c.id).then(focus)" />
        <p v-if="!past.length" class="hg-cp__fine">都删掉了。</p>
        <a class="hg-cp__more" :href="withBase('/me/#companion')" @click="toSetup()">别的关聊过的</a>
      </div>
    </div>

    <template v-else>
      <div ref="body" class="hg-cp__body" role="log" aria-live="polite" :aria-busy="busy" @scroll.passive="onScroll">
        <div ref="inner" class="hg-cp__inner">
          <div v-if="!turns.length && !awake" class="hg-cp__hello">
            <h3>先给我接上一个大模型</h3>
            <p>用你自己的 API Key，在「我的成长」里填一次，以后每一关都能问我。</p>
            <a class="hg-cp__main" :href="withBase('/me/#companion')" @click="toSetup()">去接上</a>
            <component
              :is="path === SAMPLE_PATH ? 'button' : 'a'" class="hg-cp__demo"
              :type="path === SAMPLE_PATH ? 'button' : undefined" :href="path === SAMPLE_PATH ? undefined : withBase(SAMPLE_PATH)"
              @click="path === SAMPLE_PATH ? startSample() : want('sample')"
            >
              <CpIcon name="play" :size="16" /><span><strong>先看一段示例</strong>不用 Key，看我怎么陪你学{{ path === SAMPLE_PATH ? '' : '（去 1-4 关放）' }}</span>
            </component>
          </div>
          <div v-else-if="!turns.length" class="hg-cp__hello">
            <h3>{{ code ? '这一关我陪你' : '这一页我陪你' }}</h3>
            <div class="hg-cp__starters">
              <button v-for="s in starters" :key="s.name" type="button" @click="s.go()">
                <CpIcon :name="s.icon" /><strong>{{ s.name }}</strong><span>{{ s.note }}</span>
              </button>
            </div>
            <template v-if="came || past.length">
              <h4>接着聊<button v-if="past.length > 2" type="button" @click="view = 'past'">全部 {{ past.length }} 段</button></h4>
              <ChatRow v-if="came" :chat="{ ...came, name: `${came.code ? `回到 ${came.code}` : `回到「${came.place}」`}：${came.name}` }" icon="back" :href="withBase(came.page)" @open="want(came.id)" />
              <ChatRow v-for="c in past.slice(0, 2)" :key="c.id" :chat="c" icon="chat" @open="openChat(c.id).then(focus)" />
            </template>
            <template v-if="weak.length">
              <h4>上次没答对的</h4>
              <p v-for="w in weak" :key="w.question" class="hg-cp__weak">
                <button type="button" title="再考我一次" @click="send('再考我一次', { task: `${TASKS.recheck}\n${w.code}「${w.section}」：${w.question}` })"><span><RichText :text="w.question" /></span><b>{{ w.code }}</b></button>
                <button type="button" class="hg-cp__icon" aria-label="不用再考这道了" title="不用再考这道了" @click="dropWeak(w)"><CpIcon name="close" :size="14" /></button>
              </p>
            </template>
          </div>
          <CompanionTurn v-for="(turn, i) in turns" :key="turn.id" :turn="turn" :last="i === turns.length - 1" />
          <p v-if="thinking" class="hg-cp__dots" aria-label="在想"><i /><i /><i /></p>
          <p v-if="chatOnly && turns.length" class="hg-cp__fine">这个模型不会用页面上的工具，只能聊天。想看它指图、拨旋钮，换一个会用工具的模型。</p>
        </div>
      </div>

      <footer v-if="awake || turns.length" class="hg-cp__foot">
        <p v-if="chips.length && turns.length" class="hg-cp__chips">
          <button v-for="chip in chips" :key="chip.name" type="button" class="hg-cp__chip" :class="{ 'is-main': chip.main }" @click="chip.go()">{{ chip.name }}</button>
        </p>
        <a v-if="!awake" class="hg-cp__main" :href="withBase('/me/#companion')" @click="toSetup()">接上大模型，{{ sample ? '真的聊' : '接着聊' }}</a>
        <div v-else-if="!sample" class="hg-cp__box">
          <blockquote v-if="quote" class="hg-cp__quote"><RichText :text="quote.text" /><button type="button" class="hg-cp__icon" aria-label="不引用了" @click="quote = null"><CpIcon name="close" :size="14" /></button></blockquote>
          <textarea ref="box" v-model="words" rows="1" :placeholder="quote ? '这段哪里没懂？' : '问点什么，或者先选中一段'" aria-label="问小核" @input="fit" @keydown.enter="onEnter" />
          <button type="button" class="hg-cp__send" :disabled="!busy && !words.trim() && !quote" :aria-label="busy && !words.trim() ? '停下' : '发送'" @click="submit"><CpIcon :name="busy && !words.trim() ? 'stop' : 'send'" /></button>
        </div>
      </footer>
    </template>
  </aside>
</template>

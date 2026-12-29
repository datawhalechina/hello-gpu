<script setup lang="ts">
/**
 * 陪学的小核（导学 Agent）：平时站在页面右下角，点开是一个浮着的小窗；讲到图时自己走到图旁边。
 *
 * 接的是读者自己的大模型 API（docs/course/companion/），没有后端。没填 Key 时它睡着：可以先看一段示例，
 * 或者去「我的成长」里接上大模型（CompanionHome.vue）。关卡页、副本页和手册页上有它，聊的每一段绑在那一页上。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, Teleport, watch } from 'vue'
import { useData } from 'vitepress'
import Mascot from '@kit/Mascot.vue'
import RichText from '@kit/RichText.vue'
import { exerciseById, stageById, zoneById } from '@course/outline.ts'
import { activeChallenge } from '@course/useChallenge.ts'
import { useProgress } from '@course/useProgress.ts'
import AskPill from './AskPill.vue'
import CompanionPanel from './CompanionPanel.vue'
import { leave, spot } from './guide.ts'
import { awake, busy, enterPage, home, look, mood, nudge, ready, warm } from './store.ts'
import './companion.css'

const { frontmatter, page } = useData()
const { state } = useProgress()

const plain = computed(() => state.prefs.plain)
const motion = computed(() => (state.prefs.reducedMotion || plain.value ? 'reduce' : undefined))

const path = computed(() => `/${page.value.relativePath.replace(/index\.md$/, '').replace(/\.md$/, '')}`)
const stage = computed(() => stageById(String(frontmatter.value.stage ?? '')) ?? null)
const dungeon = computed(() => exerciseById(String(frontmatter.value.dungeon ?? '')) ?? null)
const zone = computed(() => zoneById(stage.value?.zone ?? dungeon.value?.zone ?? String(frontmatter.value.zone ?? '')) ?? null)
const title = computed(() => stage.value?.title ?? dungeon.value?.title ?? page.value.title)
/** 这一页有没有小核 */
const own = computed(() => !!stage.value || !!dungeon.value || path.value.startsWith('/handbook/'))

watch(path, () => enterPage({ path: path.value, code: stage.value?.code ?? '', title: title.value, zone: zone.value, own: own.value }), { immediate: true })

// ── 角落里的小核 ─────────────────────────────────────────────────────────
const corner = ref<HTMLElement | null>(null)
watch([corner, look], () => {
  if (look.value === 'closed') home.avatar = corner.value
}, { flush: 'post', immediate: true })

function open() {
  nudge.value = ''
  warm()
  look.value = 'open'
}

watch(look, (now, was) => {
  if (now === 'closed' && was !== 'closed') void nextTick(() => corner.value?.focus({ preventScroll: true }))
})

/** 挑战没过两次、小窗又没开着：说一句，不自己弹开。一页只说一次。 */
let nudged = ''
let quiet: ReturnType<typeof setTimeout> | undefined
watch(() => activeChallenge.value?.record.failures ?? 0, (now, was) => {
  if (now <= was || now < 2 || !awake.value || look.value !== 'closed' || nudged === path.value) return
  nudged = path.value
  nudge.value = '卡住了？我陪你看看'
  clearTimeout(quiet)
  quiet = setTimeout(() => { nudge.value = '' }, 12_000)
})

// 话说完了，小核在图旁边再站一会儿就回去
let back: ReturnType<typeof setTimeout> | undefined
watch([busy, () => spot.ring], () => {
  clearTimeout(back)
  if (!busy.value && spot.ring) back = setTimeout(leave, 9000)
})

// ── 小核走路：从小窗（或角落）沿一条弧线走到图旁边 ─────────────────────────
const walker = ref<HTMLElement | null>(null)
watch(() => spot.at, async (now, was) => {
  if (!now) return
  await nextTick()
  const from = was ?? spot.from
  const el = walker.value
  if (!from || !el || motion.value || matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const [dx, dy] = [from.x - now.x, from.y - now.y]
  if (Math.hypot(dx, dy) < 4) return
  el.animate([
    { transform: `translate(${dx}px, ${dy}px)`, offset: 0 },
    { transform: `translate(${dx * 0.45}px, ${dy * 0.45 - 46}px)`, offset: 0.5 },
    { transform: 'translate(0, 0)', offset: 1 },
  ], { duration: 520, easing: 'cubic-bezier(0.65, 0, 0.35, 1)' })
})

const onVisible = () => { if (document.hidden) nudge.value = '' }
onMounted(() => document.addEventListener('visibilitychange', onVisible))
onBeforeUnmount(() => {
  document.removeEventListener('visibilitychange', onVisible)
  clearTimeout(quiet)
  clearTimeout(back)
  leave()
})
</script>

<template>
  <div class="hg-cp" :class="{ 'is-plain': plain }" :data-zone="zone?.id" :data-hg-motion="motion">
    <!-- 圈和走过去的小核画在页面外壳里：压在正文上、顶栏下 -->
    <Teleport v-if="spot.ring" to=".hg-shell">
      <div class="hg-cp" aria-hidden="true" :data-hg-motion="motion">
        <div class="hg-cp__ring" :style="{ left: `${spot.ring.x}px`, top: `${spot.ring.y}px`, width: `${spot.ring.w}px`, height: `${spot.ring.h}px` }">
          <span v-if="spot.line && look !== 'mini' && (!spot.at || plain)" class="hg-cp__tag"><RichText :text="spot.line" /></span>
        </div>
        <div v-if="spot.at && !plain" ref="walker" class="hg-cp__walker" :style="{ left: `${spot.at.x}px`, top: `${spot.at.y}px` }">
          <p v-if="spot.line" class="hg-cp__bubble"><RichText :text="spot.line" /></p>
          <Mascot :mood="mood" :size="72" />
        </div>
      </div>
    </Teleport>

    <AskPill v-if="own" :plain="plain" @open="open" />

    <CompanionPanel v-if="look !== 'closed'" :code="stage?.code ?? ''" :title="title" :path="path" :plain="plain" />
    <button v-else-if="own && ready" ref="corner" type="button" class="hg-cp__corner" :class="{ 'is-asleep': !awake, 'is-calling': nudge }" :aria-label="nudge || (awake ? '问小核' : '叫醒小核：接上大模型，让它陪你学')" @click="open">
      <span v-if="nudge" class="hg-cp__bubble">{{ nudge }}</span>
      <Mascot v-if="!plain" :mood="mood" :size="66" />
      <span class="hg-cp__label">{{ awake ? '问小核' : '叫醒小核' }}</span>
    </button>
  </div>
</template>

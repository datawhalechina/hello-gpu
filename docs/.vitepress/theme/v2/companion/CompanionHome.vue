<script setup lang="ts">
/**
 * 「我的成长」里小核的那张卡片：接上大模型，翻以前聊过的。
 * 没接上时直接摆着表单；接上以后收成几行，要换再打开。从小窗过来的，接好了点一下就回到刚才那一节。
 * 只在浏览器里画：MePage.vue 挂载以后才下载它，卡片的框和标题在那边。
 */
import { computed, nextTick, ref, shallowRef, watch } from 'vue'
import { withBase } from 'vitepress'
import Mascot from '@kit/Mascot.vue'
import { byPage, listChats, type ChatMeta } from '@course/companion/chats.ts'
import { vendorOf } from '@course/companion/vendors.ts'
import { whereAmI } from '@course/journey.ts'
import { isPublished, stageHref } from '@course/outline.ts'
import { useProgress } from '@course/useProgress.ts'
import ChatRow from './ChatRow.vue'
import CompanionSetup from './CompanionSetup.vue'
import ProblemCard from './ProblemCard.vue'
import { awake, back, changes, editing, greet, greeting, kept, mood, ready, removeChats, settings, sleep, want } from './store.ts'
import './companion.css'

const { state } = useProgress()
const plain = computed(() => state.prefs.plain)
const motion = computed(() => (state.prefs.reducedMotion || plain.value ? 'reduce' : undefined))

const face = computed(() => (greeting.value && !greeting.value.done ? 'think' : mood.value))
const vendor = computed(() => vendorOf(settings.value?.vendor ?? '')?.name ?? settings.value?.name)

/** 接下来去哪：从哪一节来的就回哪一节，不然去正在学的那一关。 */
const next = computed(() => {
  if (back.value) {
    const { page, slug } = back.value
    return { href: `${page.path}${slug ? `#${slug}` : ''}`, name: `回到${page.code ? ` ${page.code}` : `「${page.title}」`}，接着问` }
  }
  const stage = whereAmI(state)?.stage
  return stage && isPublished(stage) ? { href: stageHref(stage), name: `去 ${stage.code} 问小核` } : null
})
const nextLink = ref<HTMLElement | null>(null)
const onward = () => nextTick(() => nextLink.value?.focus({ preventScroll: true }))

// ── 聊过的 ───────────────────────────────────────────────────────────────
/** 先列最近的几页，每页最近的几段 */
const PAGES = 6
const EACH = 3
const chats = shallowRef<ChatMeta[]>([])
watch(changes, async () => { chats.value = await listChats() }, { immediate: true })
const pages = computed(() => byPage(chats.value))
const allPages = ref(false)
/** 哪几页摊开了全部 */
const spread = ref<string[]>([])
const sure = ref(false)

const tokens = (n: number) => (n < 1000 ? `${n}` : n < 1e6 ? `${(n / 1000).toFixed(1)}k` : `${(n / 1e6).toFixed(2)}M`)
const spent = computed(() => {
  const [sent, got] = (['input', 'output'] as const).map((key) => chats.value.reduce((sum, c) => sum + c.used[key], 0))
  return sent ? `，发出 ${tokens(sent)}、收到 ${tokens(got)} 词元` : ''
})

function clear() {
  sure.value = false
  void removeChats()
}
</script>

<template>
  <div class="hg-cp hg-cp__home" :class="{ 'is-plain': plain }" :data-hg-motion="motion">
    <div v-if="ready" class="hg-cp__desk">
      <Mascot v-if="!plain" :mood="face" :size="112" />

      <CompanionSetup v-if="!awake || editing" @done="onward" />
      <div v-else-if="settings" class="hg-cp__on">
        <p class="hg-cp__hi" role="status">
          <template v-if="greeting && !greeting.done && !greeting.text"><span class="hg-cp__dots" aria-label="在想"><i /><i /><i /></span></template>
          <template v-else>{{ greeting?.problem ? '我好像没连上……' : greeting?.text || '在呢。哪一关没懂，就到那一关喊我。' }}</template>
        </p>
        <ProblemCard v-if="greeting?.problem" :problem="greeting.problem">
          <button type="button" class="hg-cp__chip" @click="editing = true">改一改</button>
          <button type="button" class="hg-cp__chip" @click="greet()">再试一次</button>
          <button type="button" class="hg-cp__chip" @click="sleep()">忘掉 Key</button>
        </ProblemCard>
        <p class="hg-cp__plug"><strong>{{ vendor }}</strong><code>{{ settings.model }}</code><span>Key …{{ settings.key.slice(-4) }}，{{ kept ? '加密存在这台设备上' : '只在这个标签页，关掉就没了' }}</span></p>
        <p v-if="!greeting?.problem" class="hg-cp__go">
          <a v-if="next" ref="nextLink" class="hg-cp__main" :href="withBase(next.href)">{{ next.name }}</a>
          <button type="button" class="hg-cp__chip" @click="editing = true">换一个</button>
          <button type="button" class="hg-cp__chip" @click="sleep()">忘掉 Key</button>
        </p>
      </div>
    </div>

    <section v-if="chats.length" class="hg-cp__shelf" aria-label="聊过的">
      <h3>
        聊过的<small>{{ chats.length }} 段{{ spent }}</small>
        <template v-if="sure"><button type="button" class="hg-cp__sure" @click="clear">{{ chats.length }} 段全删掉</button><button type="button" @click="sure = false">留着</button></template>
        <button v-else type="button" @click="sure = true">全部清空</button>
      </h3>
      <div class="hg-cp__pages">
        <section v-for="g in allPages ? pages : pages.slice(0, PAGES)" :key="g.page" class="hg-cp__page">
          <h4><a :href="withBase(g.page)"><b v-if="g.code">{{ g.code }}</b>{{ g.place }}</a></h4>
          <ChatRow v-for="c in spread.includes(g.page) ? g.chats : g.chats.slice(0, EACH)" :key="c.id" :chat="c" :href="withBase(g.page)" drop @open="want(c.id)" @drop="removeChats(c.id)" />
          <button v-if="g.chats.length > EACH && !spread.includes(g.page)" type="button" class="hg-cp__more" @click="spread.push(g.page)">还有 {{ g.chats.length - EACH }} 段</button>
        </section>
      </div>
      <button v-if="pages.length > PAGES && !allPages" type="button" class="hg-cp__more" @click="allPages = true">还有 {{ pages.length - PAGES }} 页</button>
    </section>
  </div>
</template>

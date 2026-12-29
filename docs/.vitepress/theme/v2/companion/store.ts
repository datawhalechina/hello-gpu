/**
 * 陪学的状态和动作，全站一份（只在浏览器里）。界面都读这里：小窗、角落里的小核、走到页面上的小核、选中文字时的「问小核」、
 * 「我的成长」里的那张卡片。
 *
 * 一轮对话是一串事件（AskEvent）：真对话来自大模型（client.ts 的 ask），示例来自写好的台词（sample.ts），后面的处理一样。
 * 一段对话（Chat）绑在一页上：换页就换成那一页自己的；聊过的都存在这台设备上（chats.ts），翻出来能接着聊。
 */
import { computed, markRaw, reactive, ref, shallowRef } from 'vue'
import { inBrowser, withBase } from 'vitepress'
import { knobs } from '@kit/knobs.ts'
import {
  ASK_QUOTE, chatName, dropChats, listChats, newId, pack, portable, readChat, trim, unpack, writeChat,
  type ChatMeta, type Quote, type Tour, type Turn, type TurnBlock, type Used,
} from '@course/companion/chats.ts'
import { ask, prepare, type AskEvent, type ModelMessage, type Problem } from '@course/companion/client.ts'
import { sayNames } from '@course/companion/markdown.ts'
import { PageReader, shortTitle, type PageItem } from '@course/companion/page.ts'
import { GREETING, guessedTask, instructionsFor, stateText, TASKS, tourTask, userText, type PageInfo } from '@course/companion/prompt.ts'
import { playSample, SAMPLE_QUESTION, SAMPLE_QUOTE } from '@course/companion/sample.ts'
import { vendorOf } from '@course/companion/vendors.ts'
import { emptyPrefs, forgetKey, loadKey, loadPrefs, MAX_CUSTOMS, MAX_WEAK, saveKey, savePrefs, type CompanionSettings, type WeakSpot } from '@course/companion/settings.ts'
import { companionTools, type ToolHost } from '@course/companion/tools.ts'
import { dropKey, keepKey, recallKey } from '@course/companion/vault.ts'
import { stageHref } from '@course/outline.ts'
import { activeChallenge } from '@course/useChallenge.ts'
import { useProgress } from '@course/useProgress.ts'
import { goTo, hidden, leave, pointedAt, watchChange } from './guide.ts'

export type { Quote, Turn, TurnBlock }
type AgentTurn = Extract<Turn, { role: 'agent' }>
type QuizBlock = Extract<TurnBlock, { kind: 'quiz' }>

/** 一页。own：这一页有没有小核（关卡、副本、手册有） */
export type Place = PageInfo & { path: string; own: boolean }

/** 一段对话 */
export interface Chat {
  page: Place
  /** 问过第一句才有 */
  meta: ChatMeta | null
  turns: Turn[]
  /** 发给大模型的历史 */
  history: ModelMessage[]
  /** 历史是跟哪个模型聊出来的；换了模型，或者是重新打开的，发出去之前先洗一遍（portable） */
  by: string
  tour: Tour | null
  used: Used
  /** 正在放示例，或者刚放完：不存 */
  sample: boolean
  /** 读者把它删了：正在说的那半句也不再存 */
  gone: boolean
}

const blank = (page: Place, sample = false): Chat => reactive({
  page: markRaw(page), meta: null, turns: [], history: markRaw([]), by: '', tour: null, used: { input: 0, output: 0, cached: 0 }, sample, gone: false,
}) as Chat

/** closed 缩成角落里的小核；mini 只剩一条，看得见它在说什么；open 展开 */
export const look = ref<'closed' | 'mini' | 'open'>('closed')
/** past：翻看这一页聊过的 */
export const view = ref<'chat' | 'past'>('chat')
/** 存着的 Key 读出来了没有；读出来之前不知道小核是醒是睡 */
export const ready = ref(false)
export const settings = shallowRef<CompanionSettings | null>(null)
/** Key 记在这台设备上了，不是只在这个标签页 */
export const kept = ref(false)
export const prefs = reactive(emptyPrefs())
export const busy = ref(false)
export const thinking = ref(false)
export const quote = ref<Quote | null>(null)
/** 这个模型不会用工具，只能聊天 */
export const chatOnly = ref(false)
/** 小核请读者先猜，停在这里。words：接着讲的按钮上写什么，点了也是说这句；task：接着怎么讲 */
export const guess = shallowRef<{ words: string; task: () => string } | null>(null)
/** 角落里的小核主动说的一句，读者没点就过一会儿收起来 */
export const nudge = ref('')
const flash = ref<'' | 'cheer' | 'hint' | 'oops'>('')

let info: Place = { path: '', code: '', title: '', zone: null, own: false }
export const chat = shallowRef(blank(info))
export const turns = computed(() => chat.value.turns)
export const tour = computed(() => chat.value.tour)
export const sample = computed(() => chat.value.sample)
/** 这一页聊过的，最近的在前 */
export const past = shallowRef<ChatMeta[]>([])
/** 名单每变一次加一 */
export const changes = ref(0)

export const awake = computed(() => !!settings.value)
export const mood = computed(() => {
  if (flash.value) return flash.value
  if (thinking.value) return 'think' as const
  if (busy.value) return 'talk' as const
  if (nudge.value) return 'hint' as const
  return awake.value || sample.value ? 'default' as const : 'sleep' as const
})

let control: AbortController | null = null
/** 正在说的这一轮，说完或停下以后才算结束 */
let running: Promise<void> = Promise.resolve()
let current: AgentTurn | null = null
let pending: { block: QuizBlock; resolve: (said: string) => void } | null = null
let serial = 0
let flashTimer: ReturnType<typeof setTimeout> | undefined
/** 小窗、角落里的小核现在画在哪，走到页面上时从那里出发 */
export const home = { avatar: null as HTMLElement | null, panel: null as HTMLElement | null }

/** 别的标签页里改了 Key、聊了天，这边跟着更新 */
const air = inBrowser && 'BroadcastChannel' in window ? new BroadcastChannel('hg-companion') : null

/** 读 Key 要等一会儿；这中间读者已经填了新的、忘掉了旧的，读出来的就不算数了 */
let keyRound = 0
async function readKey() {
  const mine = ++keyRound
  const found = await recallKey()
  if (mine !== keyRound) return
  kept.value = !!found
  settings.value = found ?? loadKey()
  if (settings.value) keepCustom(settings.value)
}

if (inBrowser) {
  Object.assign(prefs, loadPrefs())
  // 存储卡住了也不让小核一直不出来
  const slow = setTimeout(() => { ready.value = true }, 1500)
  void readKey().finally(() => {
    clearTimeout(slow)
    ready.value = true
  })
  air?.addEventListener('message', ({ data }) => {
    if (data === 'chats') return void changed(false)
    Object.assign(prefs, loadPrefs())
    void readKey()
  })
}

export const remember = () => savePrefs({ ...prefs })

function show(kind: 'cheer' | 'hint' | 'oops') {
  flash.value = kind
  clearTimeout(flashTimer)
  flashTimer = setTimeout(() => { flash.value = '' }, kind === 'cheer' ? 2600 : 4000)
}

// ── 这一页，和它的那一段对话 ─────────────────────────────────────────────

let reader: PageReader | null = null
let readerKey = ''

/** 离开没多久就回来，接着上次的聊；隔得久了先打个招呼，上次的列在下面 */
const FRESH = 6 * 3600_000

/** 要去别的页上看哪一段：到了就打开它；sample 是放一段示例 */
let wanted = ''
export const want = (id: string) => { wanted = id }

/** 去「我的成长」之前在哪一节、选着哪一段；接好大模型以后从这里接着来 */
export const back = shallowRef<{ page: Place; slug: string; quote: Quote | null } | null>(null)
/** 聊着聊着翻到了别的页：刚才那一段 */
export const came = shallowRef<ChatMeta | null>(null)

/** 换成另一段对话。正在说的停下，说了一半的话写进它自己那一段。 */
function turnTo(next: Chat) {
  control?.abort()
  rest()
  leave()
  lockWatch?.disconnect()
  guess.value = null
  chat.value = next
}

/** 换页时由界面调用：旧页面上的事都停下，换成这一页自己的那一段。 */
export async function enterPage(next: Place) {
  if (next.path === info.path) return
  const left = chat.value
  came.value = look.value !== 'closed' && !left.sample && left.page.own ? left.meta : null
  turnTo(blank(next))
  info = next
  reader = null
  quote.value = null
  nudge.value = ''
  view.value = 'chat'
  past.value = []
  // 示例只属于那一页；没有小核的页面上，小窗也收起来
  if (left.sample || !next.own) look.value = 'closed'
  if (!next.own) return
  const returning = back.value?.page.path === next.path
  if (returning) quote.value = back.value!.quote
  back.value = null
  const id = wanted
  wanted = ''
  if (id === 'sample') startSample(SETTLE)
  await settled()
  const list = await listChats(next.path)
  if (info !== next) return
  past.value = list
  // 换页的那一下，页面上可能还是旧的内容：在那之前编过的号不要了
  if (!chat.value.turns.length) reader = null
  const again = list.find((c) => c.id === id) ?? (list[0]?.seen > Date.now() - FRESH ? list[0] : undefined)
  if (again && !chat.value.turns.length) await openChat(again.id)
  if (id === 'sample' || (!id && !returning)) return
  setTimeout(() => { if (info === next) look.value = 'open' }, SETTLE)
}

/** 换页以后等这么久，页面才滚到那一节。VitePress 会把焦点放到标题上，之后再打开小窗，输入框才拿得到焦点。 */
const SETTLE = 500

/** 「我的成长」里填 Key 的表单摊开着 */
export const editing = ref(false)

/** 去「我的成长」：记住从哪来的，接好了一点就回到这一节。edit：大模型的设置有问题，直接去改。 */
export function toSetup(edit = false) {
  editing.value = edit
  back.value = info.own ? { page: info, slug: hereNow()?.slug ?? '', quote: quote.value } : null
  close()
}

/** 存和删排着队来，先后才不会乱。 */
let saving: Promise<unknown> = Promise.resolve()

/** 刚停下的那一轮存好了再去读，读到的才是最新的。 */
const settled = () => Promise.race([running.then(() => saving), new Promise((resolve) => setTimeout(resolve, 1000))])

function store(talk: Chat) {
  const asked = talk.turns.filter((t) => t.role === 'user' && !t.aside) as Extract<Turn, { role: 'user' }>[]
  if (talk.sample || !asked.length) return
  const { path, code, title } = talk.page
  talk.meta ??= { id: newId(), page: path, code, place: title, name: chatName(asked[0].text, asked[0].quote), at: Date.now(), seen: Date.now(), asks: 0, used: talk.used, rev: 0 }
  const now = { seen: Date.now(), asks: asked.length, used: { ...talk.used } }
  const body = pack(talk.turns, talk.history, talk.tour)
  saving = saving.then(async () => {
    if (talk.gone) return
    talk.meta = await writeChat({ ...talk.meta!, ...now }, body)
    await changed()
  })
}

/** 名单变了：这一页的重新读一遍，也告诉别的标签页。 */
async function changed(tell = true) {
  if (tell) air?.postMessage('chats')
  changes.value++
  const at = info
  const list = at.own ? await listChats(at.path) : []
  if (info === at) past.value = list
}

/** 新开一段；旧的已经存好了。 */
export function newChat() {
  turnTo(blank(info))
  view.value = 'chat'
}

/** 打开旧的一段，接着聊。 */
export async function openChat(id: string) {
  view.value = 'chat'
  const was = chat.value
  const said = was.turns.length
  if (was.meta?.id === id) return
  await settled()
  const found = await readChat(id)
  // 读出来之前，读者已经换了页，或者开始说别的了
  if (!found || chat.value !== was || was.turns.length !== said) return
  const next = blank(was.page)
  Object.assign(next, { meta: found.meta, turns: unpack(found.talk, () => ++serial), history: markRaw(found.talk.history), tour: found.talk.tour, used: found.meta.used })
  turnTo(next)
}

/** 删掉一段；不写就全删。 */
export async function removeChats(id?: string) {
  const { meta } = chat.value
  if (meta && (!id || meta.id === id)) {
    chat.value.gone = true
    turnTo(blank(info))
  }
  await (saving = saving.then(() => dropChats(id ? [id] : undefined)))
  if (!id || came.value?.id === id) came.value = null
  await changed()
}

export function pageReader(): PageReader {
  const { lang, route } = useProgress().state.prefs
  const key = `${info.path} ${lang} ${route}`
  const main = document.getElementById('hg-main') ?? document.body
  if (reader?.root !== main || key !== readerKey) {
    reader = new PageReader(main, { lang, route }, knobs)
    readerKey = key
  }
  return reader
}

/** 读者在看哪一节：带学正走到的那一节、小核正指着的那一节，还在屏幕上就算它；不然看滚到了哪里。 */
export function hereNow(): PageItem | undefined {
  const page = pageReader()
  const slug = tour.value?.steps[tour.value.at].slug
  const step = slug ? page.items().find((i) => i.slug === slug) : undefined
  const top = step?.el.getBoundingClientRect().top ?? -1
  if (top >= 0 && top < innerHeight) return step
  const el = pointedAt()
  return (el && page.sectionAt(el.getBoundingClientRect().top + 1)) ?? page.current()
}

const others = new Map<string, PageReader>()

// ── 工具要页面配合的事 ───────────────────────────────────────────────────

const aborted = () => new DOMException('stopped', 'AbortError')

/** 小窗挡住了要看的地方，就先缩成一条。 */
function dodge() {
  if (look.value === 'open' && hidden(home.panel?.getBoundingClientRect())) look.value = 'mini'
}

function hostFor(signal: AbortSignal): ToolHost {
  const check = () => {
    if (signal.aborted) throw aborted()
  }
  return {
    reader: pageReader,
    pause: (ms) => new Promise((resolve, reject) => {
      if (signal.aborted) return reject(aborted())
      const timer = setTimeout(resolve, ms)
      signal.addEventListener('abort', () => {
        clearTimeout(timer)
        reject(aborted())
      }, { once: true })
    }),
    step(id, icon, text, el) {
      check()
      const old = current?.blocks.find((b) => b.kind === 'step' && b.id === id)
      if (old?.kind === 'step') Object.assign(old, { text, done: true })
      else current?.blocks.push({ kind: 'step', id, icon, text, el: el && markRaw(el), mark: el && pageReader().markOf(el), done: icon !== 'knob' })
    },
    async point(el, line, within) {
      check()
      await goTo(el, line, home.avatar?.getBoundingClientRect() ?? null, within)
      dodge()
      check()
    },
    watch(figure) {
      const showChange = watchChange(figure)
      return async () => {
        await showChange()
        dodge()
        check()
      }
    },
    quiz(id, spec) {
      check()
      const block = reactive<QuizBlock>({ kind: 'quiz', id, spec, picked: null, open: true })
      current?.blocks.push(block)
      if (look.value === 'mini') look.value = 'open'
      return new Promise((resolve, reject) => {
        pending = { block, resolve }
        signal.addEventListener('abort', () => {
          block.open = false
          reject(aborted())
        }, { once: true })
      })
    },
    async open(stage) {
      const path = withBase(stageHref(stage))
      const { lang, route } = useProgress().state.prefs
      const key = `${path} ${lang} ${route}`
      let page = others.get(key)
      if (!page) {
        const html = await (await fetch(path, { signal })).text()
        const main = new DOMParser().parseFromString(html, 'text/html').getElementById('hg-main')
        if (!main) throw new Error(`${path} 打不开`)
        page = new PageReader(main, { lang, route })
        others.set(key, page)
      }
      return page
    },
  }
}

// ── 一轮对话 ─────────────────────────────────────────────────────────────

function say(text: string) {
  if (!current) return
  if (current.blocks.at(-1)?.kind !== 'text') current.blocks.push({ kind: 'text', raw: '', text: '' })
  const block = current.blocks.at(-1) as Extract<TurnBlock, { kind: 'text' }>
  block.raw = (block.raw + text).trimStart()
  block.text = sayNames(block.raw, current.names)
}

function newAgentTurn(): AgentTurn {
  if (current) current.live = false
  turns.value.push({ id: ++serial, role: 'agent', blocks: [], live: true, names: pageReader().names() })
  return turns.value.at(-1) as AgentTurn
}

const SILENT: Problem = { where: 'later', symptom: '它什么也没说。', cause: '有的模型想完就停了，没写出回答。', fix: '再试一次；总是这样就换一个模型。', raw: '' }

async function run(events: (signal: AbortSignal) => AsyncGenerator<AskEvent>, message: ModelMessage | null) {
  const mine = new AbortController()
  const talk = chat.value
  /** 读者还在看这一段；已经换到别的一段了，就只把话记下来，不动界面 */
  const here = () => control === mine
  control = mine
  busy.value = true
  nudge.value = ''
  current = null
  current = newAgentTurn()
  let partial = ''
  try {
    for await (const event of events(mine.signal)) {
      if (event.type === 'end') {
        if (!message) continue
        const added = [...event.messages]
        // 读者点了停下：已经说出来的半句也留在历史里，接着聊才对得上
        if (mine.signal.aborted) added.push({ role: 'assistant', content: partial.trim() || '（读者让我停下了）' })
        if (added.length) talk.history.push(message, ...added)
        if (!here()) continue
        if (event.cut) say('……（这次的回答太长，被截断了）')
        else if (!mine.signal.aborted && !current?.blocks.length) current?.blocks.push({ kind: 'problem', problem: SILENT })
      } else if (event.type === 'usage') {
        for (const key of ['input', 'output', 'cached'] as const) talk.used[key] += event[key]
      } else if (!here()) {
        continue
      } else if (event.type === 'thinking') {
        thinking.value = true
        partial = ''
      } else if (event.type === 'text') {
        thinking.value = false
        partial += event.text
        say(event.text)
      } else if (event.type === 'tool') {
        thinking.value = false
      } else if (event.type === 'no-tools') {
        chatOnly.value = true
      } else {
        current?.blocks.push({ kind: 'problem', problem: event.problem })
        show('oops')
      }
    }
  } catch (error) {
    if ((error as Error)?.name !== 'AbortError' && here()) {
      current?.blocks.push({ kind: 'problem', problem: { where: 'later', symptom: '小核这边出错了。', cause: '页面上的程序没跑完。', fix: '再问一次；还是不行就刷新页面。', raw: String((error as Error)?.message ?? error).slice(0, 300) } })
      show('oops')
    }
  } finally {
    if (here()) rest()
    store(talk)
  }
}

function rest() {
  if (current) current.live = false
  control = null
  current = null
  pending = null
  busy.value = false
  thinking.value = false
}

function takeQuote(): Quote | undefined {
  const picked = quote.value ?? undefined
  quote.value = null
  return picked
}

export async function send(text: string, o: { task?: string } = {}) {
  const asked = text.trim() || (quote.value ? ASK_QUOTE : '')
  if (!asked) return
  if (pending) return interject(asked)
  if (busy.value) {
    // 说到一半被打断：等这一轮收好尾，已经说出来的半句留在历史里
    const talk = chat.value
    stop()
    await running
    if (chat.value !== talk) return
  }
  if (!settings.value) return
  if (sample.value) turnTo(blank(info))
  turns.value.push({ id: ++serial, role: 'user', text: asked, quote: takeQuote(), task: o.task })
  answer()
  store(chat.value)
}

/** 回答读者最后问的那一句；没答成、答了一半时再叫一次，就是重新回答。 */
export function answer() {
  const s = settings.value
  const talk = chat.value
  const at = talk.turns.findLastIndex((t) => t.role === 'user' && !t.aside)
  const asked = talk.turns[at]
  if (!s || busy.value || asked?.role !== 'user') return
  talk.turns.splice(at + 1)
  const by = `${s.vendor} ${s.model}`
  talk.history = markRaw(trim(talk.by === by ? talk.history : portable(talk.history)))
  talk.by = by
  const page = pageReader()
  const message: ModelMessage = { role: 'user', content: userText({ state: stateText(page, activeChallenge.value, hereNow()), task: asked.task, quote: asked.quote, text: asked.text }) }
  running = run((signal) => ask({
    settings: s,
    instructions: instructionsFor(info, page.text()),
    messages: [...talk.history, message],
    tools: companionTools(hostFor(signal)),
    withTools: !chatOnly.value,
    signal,
  }), message)
}

/** 出着题的时候读者没选、直接说话：把话当成回答交回去，小核接着往下说。 */
function interject(text: string) {
  if (!pending) return
  const { block, resolve } = pending
  pending = null
  block.open = false
  const picked = takeQuote()
  turns.value.push({ id: ++serial, role: 'user', text, quote: picked, aside: true })
  current = newAgentTurn()
  resolve(`读者没有选，直接说：「${text}」${picked ? `，说的是页面上这一段：\n${picked.text}` : ''}`)
}

export function pick(block: QuizBlock, index: number) {
  if (!block.open || pending?.block.id !== block.id) return
  const { resolve } = pending
  pending = null
  block.picked = index
  block.open = false
  const { question, options, answer } = block.spec
  const right = index === answer
  show(right ? 'cheer' : 'hint')
  if (!sample.value) note(question, right)
  resolve(right ? `读者选了「${options[index].text}」，对了。解释已经显示给读者。`
    : `读者选了「${options[index].text}」，不对，正确的是「${options[answer].text}」。两条解释都已经显示给读者。`)
}

/** 答错的题记下来，以后答对了同一题就划掉。只存在这台设备上。 */
function note(question: string, right: boolean) {
  const here = hereNow()
  prefs.weak = prefs.weak.filter((w) => w.question !== question)
  if (!right && info.code) {
    const spot: WeakSpot = { code: info.code, path: info.path, slug: here?.slug ?? '', section: here?.title ?? info.title, question, at: Date.now() }
    prefs.weak = [...prefs.weak, spot].slice(-MAX_WEAK)
  }
  remember()
}

export function dropWeak(spot: WeakSpot) {
  prefs.weak = prefs.weak.filter((w) => w !== spot)
  remember()
}

export function stop() {
  control?.abort()
  leave()
}

// ── 几件常做的事 ─────────────────────────────────────────────────────────

/** 自己加的厂商记进名单；已经在里面就换成新填的。 */
function keepCustom(s: CompanionSettings) {
  if (vendorOf(s.vendor)) return
  const mine = { id: s.vendor, name: s.name ?? '', wire: s.wire, baseUrl: s.baseUrl }
  prefs.customs = prefs.customs.some((c) => c.id === mine.id) ? prefs.customs.map((c) => (c.id === mine.id ? mine : c)) : [...prefs.customs, mine].slice(-MAX_CUSTOMS)
}

/** 接上大模型，马上能用。keep：记在这台设备上，下次不用再填。 */
export async function wake(s: CompanionSettings, keep: boolean) {
  keyRound++
  settings.value = s
  chatOnly.value = editing.value = false
  prefs.vendor = s.vendor
  prefs.models = { ...prefs.models, [s.vendor]: s.model }
  prefs.keep = keep
  keepCustom(s)
  remember()
  warm()
  if (sample.value) newChat()
  show('cheer')
  kept.value = keep && await keepKey(s)
  if (kept.value) forgetKey()
  else {
    saveKey(s)
    await dropKey()
  }
  air?.postMessage('key')
}

/** 刚接上时问一句，看通不通；通了，它回的话就当打招呼。 */
export const greeting = shallowRef<{ text: string; problem?: Problem; done: boolean } | null>(null)
let greeter: AbortController | null = null
const SLOW: Problem = { where: 'later', symptom: '等了 40 秒，它还没回话。', cause: '可能是网络慢，也可能是这个模型要想很久。', fix: '再试一次；总是这样就换一个模型。', raw: '' }
export async function greet() {
  const s = settings.value
  greeter?.abort()
  greeting.value = null
  if (!s) return
  const mine = greeter = new AbortController()
  const timer = setTimeout(() => mine.abort(), 40_000)
  let text = ''
  let problem: Problem | undefined
  greeting.value = { text, done: false }
  for await (const event of ask({ settings: s, instructions: GREETING, messages: [{ role: 'user', content: '醒了吗？' }], tools: [], withTools: false, signal: mine.signal })) {
    if (greeter !== mine) return
    if (event.type === 'problem') problem = event.problem
    if (event.type !== 'text') continue
    text = (text + event.text).trimStart()
    greeting.value = { text: text.slice(0, 40), done: false }
    if (text.length > 40) break
  }
  clearTimeout(timer)
  if (greeter !== mine) return
  // 到点自己停的
  if (mine.signal.aborted && !text) problem ??= SLOW
  mine.abort()
  greeting.value = { text: text.slice(0, 40), problem, done: true }
  if (problem) show('oops')
}

/** 删掉自己加的一家；正用着它，就连 Key 一起忘掉。 */
export function dropCustom(id: string) {
  prefs.customs = prefs.customs.filter((c) => c.id !== id)
  prefs.models = Object.fromEntries(Object.entries(prefs.models).filter(([vendor]) => vendor !== id))
  if (prefs.vendor === id) prefs.vendor = ''
  remember()
  if (settings.value?.vendor === id) void sleep()
}

/** 接上 Key 以后先把调大模型的包下载下来，第一次提问不用等。 */
export const warm = () => { if (settings.value) void prepare(settings.value.wire).catch(() => { /* 真要用时再试一次 */ }) }

/** 收起：正说着就停下，不在后台接着花读者的钱。缩成一条（mini）不停。 */
export function close() {
  if (busy.value) stop()
  leave()
  look.value = 'closed'
}

/** 忘掉 Key；聊过的留着。 */
export async function sleep() {
  keyRound++
  stop()
  greeter?.abort()
  settings.value = greeting.value = null
  kept.value = false
  forgetKey()
  await dropKey()
  air?.postMessage('key')
}

/** wait：刚从别的页过来，先把问题摆出来，等页面换好了再讲。 */
export function startSample(wait = 0) {
  turnTo(blank(info, true))
  view.value = 'chat'
  look.value = 'open'
  turns.value.push({ id: ++serial, role: 'user', text: SAMPLE_QUESTION, quote: { text: SAMPLE_QUOTE, section: '探索一：每个线程只知道两件事' } })
  running = run(async function* (signal) {
    const host = hostFor(signal)
    if (wait) {
      yield { type: 'thinking' }
      await host.pause(wait)
      reader = null
    }
    yield* playSample(companionTools(host), pageReader(), host.pause)
  }, null)
}

/**
 * 讲到有「先猜」的一节：还没猜，就只请读者猜（返回 true），停在那里；读者猜好了，或者不想猜，点一下再接着讲。
 * next：接着怎么讲，result 是读者猜了什么。
 */
function guessFirst(section: string, next: (result: string) => string): boolean {
  lockWatch?.disconnect()
  guess.value = null
  const page = pageReader()
  const waiting = page.unguessed(section)
  // 热身里只有一道题，没有图可以接着看：猜完直接去下一节
  if (!waiting?.more) return !!waiting
  const { el } = waiting
  const asked = guess.value = { words: '先不猜，直接看', task: () => next('读者说先不猜，答案可以直接揭晓') }
  lockWatch = new MutationObserver(() => {
    if (!el.classList.contains('is-locked')) return
    lockWatch?.disconnect()
    if (guess.value !== asked) return
    guess.value = { words: el.querySelector('.hg-predict__option.is-picked') ? '猜好了，接着看' : '接着看', task: () => next(page.guessText(el)) }
  })
  lockWatch.observe(el, { attributeFilter: ['class'] })
  return true
}
let lockWatch: MutationObserver | undefined

/** 猜好了，或者不想猜：接着讲。 */
export function goOn() {
  const waiting = guess.value
  guess.value = null
  if (waiting) void send(waiting.words, { task: waiting.task() })
}

/** 讲读者正在看的这一节。 */
export function teach() {
  const here = hereNow()
  const ask = !!here && guessFirst(here.id, guessedTask)
  void send(here ? `讲讲「${shortTitle(here.title)}」这一节` : '讲讲这一页', { task: ask ? TASKS.guess : TASKS.section })
}

export function startTour() {
  const steps = pageReader().items().filter((i) => i.kind === 'section').map((i) => ({ slug: i.slug, title: i.title }))
  if (!steps.length) return
  chat.value.tour = { steps, at: 0 }
  tourStep()
}

function tourStep() {
  const t = tour.value
  const step = t?.steps[t.at]
  if (!t || !step) return
  const id = pageReader().items().find((i) => i.slug === step.slug)?.id ?? ''
  const task = (guess?: 'ask' | { result: string }) => tourTask(step.title, id, t.at, t.steps.length, guess)
  const ask = guessFirst(id, (result) => task({ result }))
  void send(t.at ? `下一节：${step.title}` : '带我学这一关', { task: task(ask ? 'ask' : undefined) })
}

export function nextStep() {
  if (!tour.value) return
  if (tour.value.at + 1 >= tour.value.steps.length) {
    chat.value.tour = null
    store(chat.value)
  } else {
    tour.value.at++
    tourStep()
  }
}

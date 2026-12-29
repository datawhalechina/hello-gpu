/**
 * 和小核聊过的，一段一段存在这台设备上，每一段绑在一页上（一关、一个副本、一页手册）。
 *
 * 一段分两半存：chats 里是名字和时间，列名单只读它；talks 里是说过的话和发给大模型的历史，打开这一段时才读。
 * 聊天不进导出的存档，也不发到别处；在「我的成长」里能清空。浏览器不让存时先放在内存里，关掉标签页就没了。
 */
import { plainText } from '../richText.ts'
import type { ModelMessage, Problem } from './client.ts'
import { inDb } from './db.ts'
import type { Names } from './page.ts'
import type { QuizSpec, StepIcon } from './tools.ts'

export interface Quote {
  text: string
  /** 哪一节里选的 */
  section: string
}

export type TurnBlock =
  /** raw：大模型的原话；text：编号换成名字以后给读者看的 */
  | { kind: 'text'; raw: string; text: string }
  /** el：点这一行要回去看的地方；mark：重新打开页面以后靠它再找到那里 */
  | { kind: 'step'; id: string; icon: StepIcon; text: string; el?: HTMLElement; mark?: string; done: boolean }
  | { kind: 'quiz'; id: string; spec: QuizSpec; picked: number | null; open: boolean }
  | { kind: 'problem'; problem: Problem }

export type Turn =
  /** task：跟着快捷按钮一起发的安排；aside：小核出着题时说的，算在那一轮里，不另外算一问 */
  | { id: number; role: 'user'; text: string; quote?: Quote; task?: string; aside?: true }
  /** live：正在往外蹦字；names：这一页的编号各是什么 */
  | { id: number; role: 'agent'; blocks: TurnBlock[]; live: boolean; names: Names }

export interface Tour {
  steps: { slug: string; title: string }[]
  at: number
}

export interface Used {
  input: number
  output: number
  cached: number
}

export interface ChatMeta {
  id: string
  /** 绑在哪一页，例如 /novice/thread-groups/ */
  page: string
  /** 关卡编号和标题；手册页没有编号 */
  code: string
  place: string
  /** 第一个问题，当这一段的名字 */
  name: string
  at: number
  /** 最后一次说话的时间 */
  seen: number
  /** 读者问了几次 */
  asks: number
  used: Used
  /** 存过几次。两个标签页都在聊同一段时，靠它看出来 */
  rev: number
}

type SavedBlock =
  | { kind: 'text'; text: string }
  | { kind: 'step'; icon: StepIcon; text: string; mark?: string }
  | { kind: 'quiz'; spec: QuizSpec; picked: number | null }
type SavedTurn = { role: 'user'; text: string; quote?: Quote; task?: string; aside?: true } | { role: 'agent'; blocks: SavedBlock[] }

export interface Talk {
  turns: SavedTurn[]
  history: ModelMessage[]
  tour: Tour | null
}

// ── 存之前、取出来以后 ───────────────────────────────────────────────────

const plain = <T>(value: T): T => JSON.parse(JSON.stringify(value))

/** 报错不存：下次打开时早就过去了。 */
export function pack(turns: Turn[], history: ModelMessage[], tour: Tour | null): Talk {
  const saved = turns.flatMap((t): SavedTurn[] => {
    if (t.role === 'user') return [{ role: 'user', text: t.text, quote: t.quote, task: t.task, aside: t.aside }]
    const blocks = t.blocks.flatMap((b): SavedBlock[] => (b.kind === 'text' ? [{ kind: 'text', text: b.text }]
      : b.kind === 'step' ? [{ kind: 'step', icon: b.icon, text: b.text, mark: b.mark }]
        : b.kind === 'quiz' ? [{ kind: 'quiz', spec: b.spec, picked: b.picked }] : []))
    return blocks.length ? [{ role: 'agent', blocks }] : []
  })
  return plain({ turns: saved, history, tour })
}

export function unpack(talk: Talk, nextId: () => number): Turn[] {
  return talk.turns.map((t): Turn => {
    const id = nextId()
    if (t.role === 'user') return { id, ...t }
    return {
      id, role: 'agent', live: false, names: {},
      blocks: t.blocks.map((b, i): TurnBlock => (b.kind === 'text' ? { kind: 'text', raw: b.text, text: b.text }
        : b.kind === 'step' ? { ...b, id: `${id}-${i}`, done: true } : { ...b, id: `${id}-${i}`, open: false })),
    }
  })
}

/**
 * 换了模型，或者重新打开旧的一段：思考过程和厂商自己的记号只有当时那次认得，去掉；说过的话、用过的工具留着。
 */
export function portable(messages: ModelMessage[]): ModelMessage[] {
  const bare = (x: object) => {
    const { providerOptions, providerMetadata, ...rest } = x as Record<string, unknown>
    return rest
  }
  return messages.map((m) => {
    if (typeof m.content === 'string') return bare(m) as unknown as ModelMessage
    const content = m.content.filter((p) => p.type !== 'reasoning').map(bare)
    return { ...bare(m), content: content.length ? content : '（没有回答）' } as unknown as ModelMessage
  })
}

/**
 * 聊得太长时只带最近的一段。从读者的某一次提问切开，工具的一来一回才不会剩半截；
 * 一次切掉一半，不每次都切一点：开头不变，厂商的缓存才接得上。
 */
export function trim(messages: ModelMessage[], limit = 40_000): ModelMessage[] {
  const sizes = messages.map((m) => JSON.stringify(m).length)
  if (sizes.reduce((a, b) => a + b, 0) <= limit) return messages
  let from = messages.findLastIndex((m) => m.role === 'user')
  for (let i = messages.length - 1, size = 0; i >= 0; i--) {
    size += sizes[i]
    if (size > limit / 2) break
    if (messages[i].role === 'user') from = Math.min(from, i)
  }
  return messages.slice(Math.max(from, 0))
}

/** 只选了一段、没写问题时，替读者说的那句 */
export const ASK_QUOTE = '这是什么意思？'

export function chatName(text: string, quote?: Quote): string {
  const said = plainText(quote && text === ASK_QUOTE ? quote.text : text).replace(/\s+/g, ' ').trim()
  return said.length > 48 ? `${said.slice(0, 47)}…` : said
}

const two = (n: number) => String(n).padStart(2, '0')

export function whenText(at: number, now = Date.now()): string {
  const [d, today] = [new Date(at), new Date(now)]
  const days = Math.round((new Date(today.getFullYear(), today.getMonth(), today.getDate()).getTime() - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) / 864e5)
  const time = `${two(d.getHours())}:${two(d.getMinutes())}`
  if (days <= 0) return `今天 ${time}`
  if (days === 1) return `昨天 ${time}`
  return `${d.getFullYear() === today.getFullYear() ? '' : `${d.getFullYear()} 年 `}${d.getMonth() + 1} 月 ${d.getDate()} 日`
}

/** 名单按页归到一起，最近聊过的在前。 */
export function byPage(list: ChatMeta[]): { page: string; code: string; place: string; chats: ChatMeta[] }[] {
  const out = new Map<string, ChatMeta[]>()
  for (const c of list) out.set(c.page, [...(out.get(c.page) ?? []), c])
  return [...out.values()].map((chats) => ({ page: chats[0].page, code: chats[0].code, place: chats[0].place, chats }))
}

// ── 存取 ─────────────────────────────────────────────────────────────────

export const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`

/** 存不进浏览器的先放在这里 */
const spare = new Map<string, { meta: ChatMeta; talk: Talk }>()

/** 名单，最近聊过的在前；page 不写就是全部。 */
export async function listChats(page?: string): Promise<ChatMeta[]> {
  let kept: ChatMeta[] = []
  try {
    kept = await inDb<ChatMeta[]>(['chats'], 'readonly', (store, done) => {
      const request = store('chats').getAll()
      request.onsuccess = () => done(request.result)
    })
  } catch { /* 只有内存里的 */ }
  // 后来才存不进去的，数据库里还有一份旧的：以内存里的为准
  return [...kept.filter((c) => !spare.has(c.id)), ...[...spare.values()].map((s) => s.meta)].filter((c) => !page || c.page === page).sort((a, b) => b.seen - a.seen)
}

export async function readChat(id: string): Promise<{ meta: ChatMeta; talk: Talk } | null> {
  if (spare.has(id)) return plain(spare.get(id)!)
  try {
    return await inDb<{ meta: ChatMeta; talk: Talk } | null>(['chats', 'talks'], 'readonly', (store, done) => {
      const [meta, talk] = [store('chats').get(id), store('talks').get(id)]
      talk.onsuccess = () => done(meta.result && talk.result ? { meta: meta.result, talk: talk.result } : null)
    })
  } catch {
    return null
  }
}

/** 存一段，返回存成了什么样。别的标签页也接着聊过这一段时，另存成新的一段，谁也不盖掉谁。 */
export async function writeChat(from: ChatMeta, talk: Talk): Promise<ChatMeta> {
  const meta = plain(from)
  try {
    const saved = await inDb<ChatMeta>(['chats', 'talks'], 'readwrite', (store, done) => {
      const had = store('chats').get(meta.id)
      had.onsuccess = () => {
        const old = had.result as ChatMeta | undefined
        const next = old && old.rev !== meta.rev ? { ...meta, id: newId(), rev: 1 } : { ...meta, rev: meta.rev + 1 }
        store('chats').put(next)
        store('talks').put(talk, next.id)
        done(next)
      }
    })
    spare.delete(meta.id)
    return saved
  } catch {
    spare.set(meta.id, { meta, talk })
    return meta
  }
}

/** 删掉几段；不写就全删。 */
export async function dropChats(ids?: string[]) {
  if (!ids) spare.clear()
  else for (const id of ids) spare.delete(id)
  try {
    await inDb(['chats', 'talks'], 'readwrite', (store) => {
      for (const name of ['chats', 'talks'] as const) {
        if (!ids) store(name).clear()
        else for (const id of ids) store(name).delete(id)
      }
    })
  } catch { /* 只有内存里的 */ }
}

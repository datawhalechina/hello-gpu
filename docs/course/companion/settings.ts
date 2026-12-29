/**
 * 陪学的设置：哪家厂商、什么模型、读者自己的 Key。
 *
 * Key 只放进请求头发给厂商，不进 localStorage、网址、日志和导出的存档。存在哪由读者定：
 * - 记住（默认）：加密以后存在这台设备上（vault.ts），下次打开不用再填。
 * - 不记住：只在这个标签页的 sessionStorage 里，关掉标签页就没了。浏览器不给加密时（不是 https 的网址）也只能这样。
 * 厂商、模型名、自己加的厂商的地址不是秘密，记在 localStorage 里，下次不用重选。
 * 这一页所在的网址（*.github.io）上，同一个组织的别的项目页面和本站算同一个来源，它们的代码也能请浏览器解开这里存的 Key；
 * 换成自己的域名就没有这个问题。
 */
import { checkBase, checkKey } from '../llmShared.ts'
import { basesOf, vendorOf, wireOf, type CustomVendor, type Wire } from './vendors.ts'

export interface CompanionSettings {
  vendor: string
  /** 自己加的厂商叫什么；内置的不写 */
  name?: string
  wire: Wire
  /** 不带结尾的斜杠 */
  baseUrl: string
  model: string
  key: string
}

const KEY_SLOT = 'hg-companion-key-v1'
const PREFS_SLOT = 'hg-companion-prefs-v1'

/** 记在 localStorage 里、不是秘密的那些。 */
export interface CompanionPrefs {
  vendor: string
  /** 自己加的厂商 */
  customs: CustomVendor[]
  /** 每家上次用的模型 */
  models: Record<string, string>
  /** 小窗的大小 */
  size: { w: number; h: number } | null
  /** 答错过、还没弄清的题 */
  weak: WeakSpot[]
  /** 记住 Key，下次不用再填 */
  keep: boolean
}

export interface WeakSpot {
  /** 关卡编号，例如 1-4 */
  code: string
  path: string
  /** 小节的锚点和标题 */
  slug: string
  section: string
  question: string
  at: number
}

export const MAX_WEAK = 20
export const MAX_CUSTOMS = 8

export const emptyPrefs = (): CompanionPrefs => ({ vendor: '', customs: [], models: {}, size: null, weak: [], keep: true })

type Slot = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>

/** 无痕模式、关了存储时，取 storage 本身就会报错。 */
function slotOf(name: 'sessionStorage' | 'localStorage'): Slot | null {
  try {
    return globalThis[name] ?? null
  } catch {
    return null
  }
}

function read(slot: Slot | null, key: string): Record<string, unknown> | null {
  try {
    const value = JSON.parse(slot?.getItem(key) ?? 'null')
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null
  } catch {
    return null
  }
}

const text = (v: unknown) => (typeof v === 'string' ? v : '')

/** 存着的一份 → 能用的设置；缺了什么就当没有。 */
export function settingsOf(value: unknown): CompanionSettings | null {
  if (!value || typeof value !== 'object') return null
  const raw = value as Record<string, unknown>
  const s: CompanionSettings = { vendor: text(raw.vendor), wire: wireOf(raw.wire), baseUrl: text(raw.baseUrl), model: text(raw.model), key: text(raw.key) }
  if (text(raw.name)) s.name = text(raw.name)
  return problemsOf(s).length ? null : s
}

/** 下面三个管「不记住」的那份，只在这个标签页里。 */
export const loadKey = (slot = slotOf('sessionStorage')) => settingsOf(read(slot, KEY_SLOT))

/** 存不住（无痕模式、存储满了）返回 false：这一页照样能用，刷新以后要重新填。 */
export function saveKey(s: CompanionSettings, slot = slotOf('sessionStorage')): boolean {
  try {
    if (!slot) return false
    slot.setItem(KEY_SLOT, JSON.stringify(s))
    return true
  } catch {
    return false
  }
}

export function forgetKey(slot = slotOf('sessionStorage')) {
  try {
    slot?.removeItem(KEY_SLOT)
  } catch { /* 本来就存不了 */ }
}

export function loadPrefs(slot = slotOf('localStorage')): CompanionPrefs {
  const raw = read(slot, PREFS_SLOT)
  const prefs = emptyPrefs()
  if (!raw) return prefs
  prefs.vendor = text(raw.vendor)
  prefs.keep = raw.keep !== false
  if (Array.isArray(raw.customs)) {
    prefs.customs = (raw.customs as Partial<CustomVendor>[])
      .filter((c) => c && [c.id, c.name, c.baseUrl].every((v) => typeof v === 'string' && v) && !vendorOf(c.id!))
      .slice(-MAX_CUSTOMS)
      .map((c) => ({ id: c.id!, name: c.name!, wire: wireOf(c.wire), baseUrl: c.baseUrl! }))
  }
  for (const [id, model] of Object.entries((raw.models ?? {}) as object)) if (text(model)) prefs.models[id] = model
  const size = raw.size as { w?: unknown; h?: unknown } | null
  if (typeof size?.w === 'number' && typeof size.h === 'number') prefs.size = { w: size.w, h: size.h }
  if (Array.isArray(raw.weak)) {
    prefs.weak = (raw.weak as Partial<WeakSpot>[])
      .filter((w) => w && [w.code, w.path, w.slug, w.section, w.question].every((v) => typeof v === 'string'))
      .slice(-MAX_WEAK) as WeakSpot[]
  }
  return prefs
}

export function savePrefs(prefs: CompanionPrefs, slot = slotOf('localStorage')) {
  try {
    slot?.setItem(PREFS_SLOT, JSON.stringify(prefs))
  } catch { /* 存不住就只在这一页有效 */ }
}

export interface FieldProblem {
  field: 'baseUrl' | 'key' | 'model'
  message: string
}

/** 每个框的问题写成一句话；model 可以晚一点再填（needModel = false）。 */
export function problemsOf(s: CompanionSettings, needModel = true): FieldProblem[] {
  const out: FieldProblem[] = []
  const key = s.key.trim()
  const base = checkBase(s.baseUrl, key)
  if (base.message) out.push({ field: 'baseUrl', message: base.message })
  const keyMessage = checkKey(key)
  if (keyMessage) out.push({ field: 'key', message: keyMessage })
  if (needModel) {
    const model = s.model.trim()
    if (!model) out.push({ field: 'model', message: '写上模型名，或者点「获取模型」挑一个。' })
    else if (key && model.includes(key)) out.push({ field: 'model', message: '模型名里出现了 Key：Key 只填在 Key 框里。' })
    else if (/\s/.test(model) || model.length > 200) out.push({ field: 'model', message: '模型名里不能有空格，照厂商的文档原样填。' })
  }
  return out
}

export interface CompanionForm {
  vendor: string
  /** 下面三个只有自己加的厂商才用 */
  name: string
  wire: Wire
  baseUrl: string
  model: string
  key: string
}

/** 没起名字的，用域名当名字。 */
function hostOf(base: string): string {
  try {
    return new URL(base).host
  } catch {
    return ''
  }
}

/** 表单里填的 → 一份整理好的设置：内置的厂商用它的地址和协议，自己加的用读者填的（地址少了版本号就补上）。 */
export function settingsFrom(form: CompanionForm): CompanionSettings {
  const [model, key] = [form.model.trim(), form.key.trim()]
  const vendor = vendorOf(form.vendor)
  if (vendor) return { vendor: vendor.id, wire: vendor.wire, baseUrl: vendor.baseUrl, model, key }
  const baseUrl = basesOf(form.baseUrl, form.wire)[0]
  return { vendor: form.vendor, name: form.name.trim() || hostOf(baseUrl), wire: form.wire, baseUrl, model, key }
}

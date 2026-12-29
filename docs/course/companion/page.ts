/**
 * 读读者正在看的这一页，讲给大模型听：正文按小节分开，图、先猜、沙盒、检查点、旋钮各有编号（s2、f3、k1），
 * 大模型用编号说「看这里」「拨这个」，页面照着编号找到元素。
 *
 * 读的是页面上真正显示出来的东西：没选的那种写法、没揭晓的答案都不在里面，不会替读者漏底。
 * 别的关（read_page 工具）读的是构建好的 HTML，走同一套规则。
 */
import { plainText } from '../richText.ts'
import type { KnobEntry, KnobValue } from '../../components/kit/knobs.ts'
import { mathToTex, type XmlNode } from './mathml.ts'

export interface ReadPrefs {
  lang: string
  route: string
}

/** 编号 → 读者在页面上看得见的名字 */
export type Names = Record<string, string>

export type ItemKind = 'section' | 'figure' | 'predict' | 'sandbox' | 'check'

export interface PageItem {
  id: string
  kind: ItemKind
  title: string
  el: HTMLElement
  /** 在哪一节（小节自己就是自己） */
  section: string
  /** 小节的锚点 */
  slug: string
}

export interface PageKnob {
  id: string
  el: HTMLElement
  entry: KnobEntry
  /** 所在的图，找不到就是小节 */
  owner: string
  /** 在挑战里：要读者自己拨 */
  locked: boolean
}

const KIND_NAME: Record<ItemKind, string> = { section: '小节', figure: '图', predict: '先猜', sandbox: '代码沙盒', check: '检查点' }

// ── 元素 → 文字 ───────────────────────────────────────────────────────────

const SKIP = [
  'script', 'style', 'template', 'noscript', 'input', 'select', 'textarea', '[hidden]', '[aria-hidden="true"]', '.header-anchor', '.lang', '.copy',
  '.hg-mascot', '.hg-langcode__bar', '.hg-predict__actions', '.hg-stagehead', '.hg-stagenav',
  // 手册首页：比喻后面有一整张表；哪一关讲这个词，用工具查得到（tools.ts）
  '.hb-section__tool', '.hb-code__bar', '.hb-letters', '.hb-term__analogy', '.hb-term .hb-line',
].join(',')

const BLOCKS = new Set(('P DIV SECTION ARTICLE HEADER FOOTER FIGURE FIGCAPTION H1 H2 H3 H4 H5 H6 UL OL LI TABLE TR DETAILS SUMMARY BLOCKQUOTE ASIDE DL DT DD LABEL '
  + 'NAV MAIN FORM FIELDSET').split(' '))
/** 排版上分开、HTML 里却没有空格的行内元素，读的时候补一个空格。 */
const APART = new Set('SPAN I B SMALL OUTPUT EM TIME BUTTON'.split(' '))
const GAP = '\u0001'

/** 代码区的文字：正文里的代码块、沙盒的填空和编辑器。没填的空写成 ____。 */
function codeOf(el: HTMLElement): string {
  if (el.tagName === 'PRE') return (el.textContent ?? '').replace(/\s+$/, '')
  if (el.tagName === 'TEXTAREA') return (el as HTMLTextAreaElement).value
  const lines = [...el.querySelectorAll<HTMLElement>('.cm-line, .hg-sandbox__line')]
  const part = (node: Node): string => {
    if (node.nodeType === 3) return node.textContent ?? ''
    if (node.nodeType !== 1 || (node as Element).getAttribute('aria-hidden') === 'true') return ''
    if (node instanceof HTMLInputElement || node instanceof HTMLSelectElement) return node.value || '____'
    return Array.from(node.childNodes, part).join('')
  }
  return lines.map(part).join('\n').replace(/\s+$/, '')
}

const clip = (text: string, max: number) => (text.length > max ? `${text.slice(0, max - 1)}…` : text)
const oneLine = (text: string) => text.replace(/\s+/g, ' ').trim()
/** 截短，但不从代码和公式中间截断。 */
function whole(text: string, max: number): string {
  if (text.length <= max) return text
  const cut = text.slice(0, max - 1)
  const open = [...cut.matchAll(/[`$]/g)]
  return `${(open.length % 2 ? cut.slice(0, open.at(-1)!.index) : cut).trimEnd()}…`
}
/** 「探索一：每个线程只知道两件事」→「探索一」 */
export const shortTitle = (title: string) => title.replace(/^([^：:]{2,6})[：:].*$/, '$1')

export class PageReader {
  readonly root: HTMLElement
  readonly prefs: ReadPrefs
  /** null：读的是别的关。那边的编号在这一页指不到东西，不写出来 */
  private readonly knobs: ReadonlyMap<Element, KnobEntry> | null
  private readonly ids = new Map<Element, string>()
  private readonly count: Record<string, number> = {}
  private cached: string | null = null

  constructor(root: HTMLElement, prefs: ReadPrefs, knobs: ReadonlyMap<Element, KnobEntry> | null = null) {
    this.root = root
    this.prefs = prefs
    this.knobs = knobs
  }

  /** 同一个元素的编号从头到尾不变，前面聊过的 f3 后面还是 f3。 */
  private idOf(el: Element, prefix: string): string {
    let id = this.ids.get(el)
    if (!id) {
      this.count[prefix] = (this.count[prefix] ?? 0) + 1
      id = `${prefix}${this.count[prefix]}`
      this.ids.set(el, id)
    }
    return id
  }

  /** 读者没选的那种写法、那条路线：CSS 藏着，这里也不读。 */
  private unchosen(el: HTMLElement): boolean {
    if (el.style?.display === 'none') return true
    const { lang, route } = el.dataset ?? {}
    if (lang && el.matches('.hg-langcode__pane, .hg-sandbox__pane, .hb-code__pane')) return lang !== this.prefs.lang
    return !!route && el.matches('.hg-route') && route !== this.prefs.route
  }

  private walk(node: Node, out: string[], buttons: boolean) {
    if (node.nodeType === 3) {
      out.push((node.textContent ?? '').replace(/\s+/g, ' '))
      return
    }
    if (node.nodeType !== 1) return
    const el = node as HTMLElement
    if (el.classList.contains('katex') || el.classList.contains('katex-display')) {
      const mark = el.classList.contains('katex-display') ? '$$' : '$'
      const math = el.querySelector('math')
      // 紧挨着公式的中文标点和公式画在一块（richText.ts 的 withMarks），读的时候放回外面
      const [, before, tex, after] = /^([（「『《【]*)(.*?)([，。、；：！？）」』》】]*)$/s.exec(math ? mathToTex(math as unknown as XmlNode).replace(/ {2,}/g, ' ').trim() : '')!
      if (tex) out.push(`${before}${mark}${tex}${mark}${after}`)
      return
    }
    const tag = el.tagName.toUpperCase()
    if (el.matches('pre, .cm-content, .hg-sandbox__static, .hg-sandbox__textarea') && !this.unchosen(el)) {
      const lang = /language-(\w+)/.exec(el.parentElement?.className ?? '')?.[1] ?? ''
      out.push(`\n\`\`\`${lang}\n`, codeOf(el).replace(/ /g, '\u00a0').replace(/\n/g, '\u0002'), '\n```\n')
      return
    }
    if (el.matches(SKIP) || this.unchosen(el)) return
    if (el.classList.contains('hg-knob')) {
      out.push('\n', this.knobLine(el), '\n')
      return
    }
    if (tag === 'SVG') {
      const label = el.getAttribute('aria-label')
      if (label) out.push('\n', `（画面：${clip(oneLine(label), 200)}）`, '\n')
      return
    }
    if (tag === 'CODE') {
      out.push(`\`${oneLine(el.textContent ?? '')}\``)
      return
    }
    if (tag === 'BUTTON' && !buttons && !el.closest('.hg-check')) return
    if (tag === 'BR') {
      out.push('\n')
      return
    }
    const block = BLOCKS.has(tag) || (tag === 'BUTTON' && !!el.closest('.hg-check'))
    const apart = !block && (APART.has(tag) || el.matches('.hb-chip'))
    if (block) out.push('\n')
    if (apart) out.push(GAP)
    if (tag === 'LI') out.push('- ')
    if (/^H[1-6]$/.test(tag)) out.push('**')
    for (const child of el.childNodes) this.walk(child, out, buttons)
    if (/^H[1-6]$/.test(tag)) out.push('**')
    if (tag === 'TD' || tag === 'TH') out.push(' | ')
    if (apart) out.push(GAP)
    if (block) out.push('\n')
  }

  /** 一块内容的文字：段落各占一行，公式是 $TeX$，代码在反引号里。 */
  textOf(el: Node, buttons = false): string {
    const out: string[] = []
    this.walk(el, out, buttons)
    return out.join('')
      .replace(/\u0001+(?=[\s，。、；：！？）」』》)\],.;:]|$)|(^|[\s（「『《(\[])\u0001+/g, '$1')
      .replace(/\u0001+/g, ' ')
      .replace(/[ \t]*\n[ \t]*/g, '\n')
      .replace(/[ \t]{2,}/g, ' ')
      .replace(/^- \n/gm, '- ')
      .replace(/\n{2,}/g, '\n')
      .replace(/\u0002/g, '\n').replace(/\u00a0/g, ' ')
      .trim()
  }

  /** 图里的话，一句一行：去掉空行、重复的话和只有几个字的图例，代码照原样留着。 */
  linesOf(el: Node): string[] {
    const out: string[] = []
    let fence = false
    for (const line of this.textOf(el).replace(/\*\*/g, '').split('\n')) {
      if (line.startsWith('```')) fence = !fence
      else if (!fence && !line.startsWith('旋钮 ') && (line.trim().length < 9 || out.includes(line.trim()))) continue
      out.push(fence ? line : line.trim())
    }
    return out
  }

  // ── 这一页有什么 ─────────────────────────────────────────────────────────

  /** 正文那一层：h2 和各个组件并排放着的地方。手册首页每一节各包着一层，就是装着这几节的那个。 */
  private holder(): HTMLElement | null {
    const heads = [...this.root.querySelectorAll('h2')]
    let box = (heads[0] ?? this.root.querySelector('h1'))?.parentElement ?? null
    while (box && box !== this.root && (box.matches('.hg-route') || heads.some((h) => !box!.contains(h)))) box = box.parentElement
    return box
  }

  /** 一块一块往下读；包着标题的拆开读。 */
  private* blocks(from: Element | null): Generator<HTMLElement> {
    for (const child of (from?.children ?? []) as Iterable<HTMLElement>) {
      if (this.unchosen(child)) continue
      if (child.matches('.hg-route') || child.querySelector('h2')) yield* this.blocks(child)
      else yield child
    }
  }

  private kindOf(el: HTMLElement): ItemKind | null {
    if (el.matches('.hg-predict')) return 'predict'
    if (el.matches('.hg-check')) return 'check'
    if (el.matches('.hg-sandbox') || el.querySelector('.hg-sandbox')) return 'sandbox'
    if (!el.matches('section, figure, div') || el.matches('.hg-mission, .hg-goals, .hg-concept, .hg-langcode, .hg-lab, .hb-section__tool, [class*="language-"], [class$="-hello"]')) return null
    // 公式的根号、大括号也是 svg，不算图
    return [...el.querySelectorAll('.hg-knob, svg, canvas, button, input')].some((x) => !x.closest('.katex')) ? 'figure' : null
  }

  private titleOf(el: HTMLElement, kind: ItemKind): string {
    if (kind === 'predict') return clip(oneLine(this.textOf(el.querySelector('.hg-predict__question') ?? el)), 60)
    const by = el.getAttribute('aria-labelledby') ?? el.querySelector('[aria-labelledby]')?.getAttribute('aria-labelledby')
    const named = by?.split(/\s+/).map((id) => el.ownerDocument.getElementById(id)).filter((n) => n !== null) ?? []
    const text = named.length ? named.map((n) => this.textOf(n!)).join(' ')
      : el.querySelector('figcaption, .hg-sandbox__title, strong, h3, h4') ? this.textOf(el.querySelector('figcaption, .hg-sandbox__title, strong, h3, h4')!)
        : (el.getAttribute('aria-label') ?? el.querySelector('[aria-label]')?.getAttribute('aria-label') ?? '')
    return clip(oneLine(text.replace(/\*\*/g, '')), 40)
  }

  items(): PageItem[] {
    const out: PageItem[] = []
    let section = ''
    let slug = ''
    for (const el of this.blocks(this.holder())) {
      if (el.matches('h2')) {
        section = this.idOf(el, 's')
        // 手册首页的锚点在包着标题的那一层
        slug = el.closest<HTMLElement>('section[aria-labelledby]')?.id || el.id
        out.push({ id: section, kind: 'section', title: oneLine(this.textOf(el).replace(/\*\*/g, '')), el, section, slug })
        continue
      }
      const kind = this.kindOf(el)
      if (kind) out.push({ id: this.idOf(el, 'f'), kind, title: this.titleOf(el, kind), el, section, slug })
    }
    return out
  }

  knobList(items = this.items()): PageKnob[] {
    const out: PageKnob[] = []
    for (const el of this.root.querySelectorAll<HTMLElement>('.hg-knob')) {
      const entry = this.knobs?.get(el)
      const owner = items.find((i) => i.kind !== 'section' && i.el.contains(el))
      if (!entry || !owner) continue
      const section = items.find((i) => i.id === owner.section)
      out.push({ id: this.idOf(el, 'k'), el, entry, owner: owner.id, locked: /^挑战/.test(section?.title ?? '') })
    }
    return out
  }

  /** 按编号找元素；模型把标题当编号写也认。 */
  find(id: string): PageItem | PageKnob | undefined {
    const items = this.items()
    const key = id.trim().replace(/^[[【(（]|[\]】)）]$/g, '')
    return items.find((i) => i.id === key) ?? this.knobList(items).find((k) => k.id === key) ?? items.find((i) => i.title === key)
  }

  /** 每个能指的地方一个记号，重新打开页面以后还找得到：小节用锚点，图和旋钮用名字，重名的再写上第几个。 */
  private marks(): Map<string, HTMLElement> {
    const items = this.items()
    const out = new Map<string, HTMLElement>()
    const add = (name: string, el: HTMLElement) => {
      let mark = name
      for (let n = 2; out.has(mark); n++) mark = `${name} (${n})`
      out.set(mark, el)
    }
    for (const i of items) add(i.kind === 'section' ? `#${i.slug}` : `${i.kind} ${i.title}`, i.el)
    for (const k of this.knobList(items)) add(`knob ${items.find((i) => i.id === k.owner)?.title} / ${knobName(k.entry)}`, k.el)
    return out
  }

  markOf = (el: HTMLElement): string | undefined => [...this.marks()].find(([, place]) => place === el)?.[0]
  locate = (mark = ''): HTMLElement | undefined => this.marks().get(mark)

  /**
   * 编号对应的名字。大模型说漏了嘴（「把 k2 拨到 8」）时，换成名字再给读者看（markdown.ts 的 sayNames）。
   * 页面自己的字里就有的（读懂 ISA 那一关的 s4 是寄存器）不算编号。
   */
  names(): Names {
    const items = this.items()
    const own = this.root.textContent ?? ''
    const out: Names = {}
    const add = (id: string, name: string) => {
      if (name && !new RegExp(`(?<![A-Za-z\\d])${id}(?![A-Za-z\\d])`).test(own)) out[id] = name
    }
    for (const i of items) add(i.id, i.kind === 'predict' ? KIND_NAME.predict : i.kind === 'check' ? KIND_NAME.check : i.kind === 'section' ? shortTitle(i.title) : whole(i.title, 24))
    for (const k of this.knobList(items)) add(k.id, knobName(k.entry))
    return out
  }

  /** 这一节还没猜的「先猜」。more：除了它，这一节还有图可以接着看。 */
  unguessed(section: string): { el: HTMLElement; more: boolean } | undefined {
    const near = this.items().filter((i) => i.section === section)
    const el = near.find((i) => i.kind === 'predict' && !i.el.classList.contains('is-locked'))?.el
    return el && { el, more: near.some((i) => i.kind === 'figure' || i.kind === 'sandbox') }
  }

  /** 「先猜」现在怎样：还没猜，还是猜了哪个、对不对。 */
  guessText(el: HTMLElement): string {
    if (!el.classList.contains('is-locked')) return '读者还没猜'
    const label = (state: string) => {
      const found = el.querySelector(`.hg-predict__option.${state} .hg-predict__label`)
      return found ? oneLine(this.textOf(found)) : ''
    }
    const [mine, right] = [label('is-picked'), label('is-answer')]
    if (!mine) return `读者没猜，直接看了答案${right ? `：「${right}」` : ''}`
    return `读者猜的是「${mine}」${!right ? '' : mine === right ? '，猜对了' : `，没猜中，正确的是「${right}」`}`
  }

  /** 读者现在看到哪一节：最后一个标题已经滚到屏幕上半截的小节。 */
  current(): PageItem | undefined {
    return this.sectionAt(innerHeight * 0.45) ?? this.items().find((i) => i.kind === 'section')
  }

  /** 屏幕上这个高度是哪一节。 */
  sectionAt(y: number): PageItem | undefined {
    return this.items().filter((i) => i.kind === 'section' && i.el.getBoundingClientRect().top <= y).at(-1)
  }

  /** 沙盒里读者现在写成什么样的代码（带代码块的围栏）。 */
  codeIn(el: HTMLElement): string {
    return [...this.textOf(el).matchAll(/^```[\s\S]*?\n```/gm)].map((m) => m[0]).join('\n')
  }

  // ── 讲给大模型听 ─────────────────────────────────────────────────────────

  private knobLine(el: HTMLElement): string {
    const entry = this.knobs?.get(el)
    if (!entry) return `旋钮「${oneLine(el.querySelector('.hg-knob__label')?.textContent ?? '')}」`
    return `旋钮 ${this.idOf(el, 'k')}${describeKnob(entry)}`
  }

  private itemText(item: PageItem): string {
    const state = item.kind === 'predict' && !item.el.classList.contains('is-locked') ? '，读者还没猜' : ''
    const head = `【${this.knobs ? `${item.id} ` : ''}${KIND_NAME[item.kind]}${item.kind === 'predict' ? '' : `「${item.title}」`}${state}】`
    // 题目和检查点照原样；图里零碎的字很多，留前面几句说明、旋钮和代码
    if (item.kind === 'predict' || item.kind === 'check') return `${head}\n${this.textOf(item.el)}`
    const kept: string[] = []
    let size = 0
    let fence = false
    for (const line of this.linesOf(item.el)) {
      if (line.startsWith('```')) fence = !fence
      if (size > 480 && !fence && !line.startsWith('旋钮 ') && !line.startsWith('```')) continue
      if (!fence) size += line.length
      kept.push(line)
    }
    return `${head}\n${kept.join('\n')}`
  }

  private parts(): { id: string; title: string; text: string }[] {
    const items = new Map(this.items().map((i) => [i.el as Element, i]))
    const out = [{ id: '', title: '开头', text: '' }]
    for (const el of this.blocks(this.holder())) {
      const item = items.get(el)
      if (item?.kind === 'section') out.push({ id: item.id, title: item.title, text: '' })
      else if (!el.matches('h1')) out.at(-1)!.text += `${item ? this.itemText(item) : this.textOf(el)}\n`
    }
    return out
  }

  /** 整页的文字。同一页只读一次：每次提问发出去的开头一样，厂商的缓存才用得上。 */
  text(limit = 24_000): string {
    this.cached ??= this.parts().filter((p) => p.text.trim())
      .map((p) => `## ${p.id && this.knobs ? `${p.id} ` : ''}${p.title}\n${p.text.trim()}`).join('\n\n')
    return clip(this.cached, limit)
  }

  /** 一节的文字；按标题里的几个字或编号找。 */
  sectionText(name: string): string | null {
    const part = this.parts().find((p) => p.id === name) ?? this.parts().find((p) => p.title.includes(name))
    return part ? `## ${part.title}\n${part.text.trim()}` : null
  }

  titles(): string[] {
    return this.parts().slice(1).map((p) => p.title)
  }
}

// ── 旋钮 ─────────────────────────────────────────────────────────────────

const say = (value: KnobValue, entry: KnobEntry) => {
  if (entry.mode.value === 'switch') return value ? entry.props.on : entry.props.off
  const option = entry.items.value.find((o) => o.value === value)
  return `${plainText(`${option?.label ?? value}`)}${entry.props.unit}`
}

export const knobName = (entry: KnobEntry) => plainText(entry.props.label)
export const knobValue = (entry: KnobEntry) => say(entry.props.modelValue, entry)

export function describeKnob(entry: KnobEntry): string {
  const { code, min, max, step, unit, on, off } = entry.props
  const range = entry.mode.value === 'seg' ? `可选 ${entry.items.value.map((o) => plainText(`${o.label ?? o.value}`)).join(' / ')}${unit}`
    : entry.mode.value === 'switch' ? `${on} / ${off}` : `${min ?? '不限'} 到 ${max ?? '不限'}${unit}，每次 ${step}`
  return `「${knobName(entry)}」${code ? `（\`${code}\`）` : ''}：${range}`
}

/** 大模型写的值 → 旋钮认的值；不行时说明为什么。 */
export function knobTarget(entry: KnobEntry, raw: unknown): { ok: true; value: KnobValue } | { ok: false; why: string } {
  const text = String(raw ?? '').trim()
  const mode = entry.mode.value
  if (mode === 'switch') {
    if (raw === true || /^(true|on|开|打开|是|1)$/i.test(text) || text === entry.props.on) return { ok: true, value: true }
    if (raw === false || /^(false|off|关|关上|否|0)$/i.test(text) || text === entry.props.off) return { ok: true, value: false }
    return { ok: false, why: `这个开关只有两种：${entry.props.on}（true）、${entry.props.off}（false）` }
  }
  if (mode === 'seg') {
    const option = entry.items.value.find((o) => String(o.value) === text || plainText(`${o.label ?? ''}`) === text || `${o.label ?? o.value}${entry.props.unit}`.trim() === text)
    return option ? { ok: true, value: option.value } : { ok: false, why: `只能选 ${entry.items.value.map((o) => o.value).join('、')}` }
  }
  const n = Number(text.replace(/[^\d.-]/g, ''))
  const { min = -Infinity, max = Infinity, step } = entry.props
  if (!text || !Number.isFinite(n)) return { ok: false, why: '要给一个数' }
  if (n < min || n > max) return { ok: false, why: `只能在 ${min} 到 ${max} 之间` }
  const from = Number.isFinite(min) ? min : Number(entry.props.modelValue) || 0
  if (Math.abs(Math.round((n - from) / step) * step - (n - from)) > 1e-9) return { ok: false, why: `每次只能变 ${step}` }
  return { ok: true, value: n }
}

/** 从现在的值走到目标值要经过哪几步：步进旋钮一格一格拨，读者看得清（格子太多就分几大步）。 */
export function knobPath(entry: KnobEntry, target: KnobValue): KnobValue[] {
  const from = entry.props.modelValue
  if (entry.mode.value !== 'step' || typeof from !== 'number' || typeof target !== 'number') return [target]
  const count = Math.round(Math.abs(target - from) / entry.props.step)
  if (count <= 1) return [target]
  const hops = Math.min(count, 5)
  return Array.from({ length: hops }, (_, i) => from + Math.sign(target - from) * Math.round((count * (i + 1)) / hops) * entry.props.step)
}

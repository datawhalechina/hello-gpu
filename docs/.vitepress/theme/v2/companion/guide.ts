/**
 * 小核走到页面上指东西：先把要看的地方滚进屏幕，圈起来，再走过去站在旁边说一句。
 *
 * 圈和小核画在 .hg-shell 里（Companion.vue 用 Teleport 放进去）：压在正文上面、吸顶的顶栏下面，读者自己滚动时跟着页面走。
 * 不改被指的元素，也不推动正文。小核站在正文左边的空白里；空不下时（手机、窄窗口）只画圈，
 * 那句话写在圈的角上，小窗缩成一条时由小窗来说。
 */
import { reactive } from 'vue'

interface Box {
  left: number
  top: number
  right: number
  bottom: number
}

export const spot = reactive({
  /** 圈出来的地方，坐标从 .hg-shell 的左上角算 */
  ring: null as null | { x: number; y: number; w: number; h: number },
  /** 小核站的位置（脚下正中）；空不下时是 null */
  at: null as null | { x: number; y: number },
  /** 说的那句话 */
  line: '',
  /** 从哪里走过来 */
  from: null as null | { x: number; y: number },
})

const PAD = 6
/** 小核和它头顶的气泡要占的宽度 */
const ROOM = 188

let targets: Element[] = []
/** 小核的脚离目标上边多远 */
let feet = 0
let watching: ResizeObserver | null = null

const shell = () => document.querySelector('.hg-shell')
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches || !!document.querySelector('.hg-shell[data-hg-motion="reduce"]')
const between = (v: number, low: number, high: number) => Math.min(Math.max(v, low), Math.max(low, high))
const rest = (ms: number) => new Promise((resolve) => setTimeout(resolve, calm() ? 0 : ms))

/** 屏幕上看得清的那一段：上面有吸顶的顶栏，手机下面有缩成一条的小窗。 */
const clear = () => ({ top: (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 80) - 4, bottom: innerHeight - (innerWidth < 768 ? 104 : 36) })

const grow = (a: Box | null, b: Box): Box => (a
  ? { left: Math.min(a.left, b.left), top: Math.min(a.top, b.top), right: Math.max(a.right, b.right), bottom: Math.max(a.bottom, b.bottom) }
  : { left: b.left, top: b.top, right: b.right, bottom: b.bottom })

/** 标题占着一整行，只圈有字的那一段。 */
function rectOf(el: Element): DOMRect {
  if (!/^H[1-6]$/.test(el.tagName)) return el.getBoundingClientRect()
  const words = document.createRange()
  words.selectNodeContents(el)
  const anchor = el.querySelector('.header-anchor')
  if (anchor) words.setEndBefore(anchor)
  return words.getBoundingClientRect()
}

const boxOf = (els: Element[]) => els.filter((el) => el.isConnected).map(rectOf)
  .filter((r) => r.width > 0 && r.height > 0).reduce<Box | null>(grow, null)

function measure() {
  const box = boxOf(targets)
  const base = shell()?.getBoundingClientRect()
  if (!box || !base) {
    leave()
    return
  }
  const [x, y] = [box.left - base.left, box.top - base.top]
  spot.ring = { x: x - PAD, y: y - PAD, w: box.right - box.left + PAD * 2, h: box.bottom - box.top + PAD * 2 }
  const main = document.getElementById('hg-main')
  const edge = main ? main.getBoundingClientRect().left + parseFloat(getComputedStyle(main).paddingLeft) : 0
  spot.at = edge >= ROOM ? { x: edge - base.left - 50, y: y + feet } : null
}

/** 盯住这几个元素：图变高、上面的内容变多时，圈和小核跟着挪。 */
function hold(els: Element[]) {
  targets = els
  const box = boxOf(els)
  if (box) {
    const height = box.bottom - box.top
    const y = height < 120 ? box.top + height / 2 + 34 : box.top + Math.min(height * 0.4, 190)
    const { top, bottom } = clear()
    feet = between(y, top + 128, bottom) - box.top
  }
  measure()
  watching?.disconnect()
  watching = new ResizeObserver(measure)
  for (const el of [...els, document.body]) watching.observe(el)
}

async function scrollBy(by: number) {
  const goal = between(scrollY + by, 0, document.documentElement.scrollHeight - innerHeight)
  if (Math.abs(goal - scrollY) < 8) return
  const settled = new Promise<void>((resolve) => {
    addEventListener('scrollend', () => resolve(), { once: true })
    setTimeout(resolve, 1000)
  })
  scrollTo({ top: goal, behavior: calm() ? 'instant' : 'smooth' })
  await settled
}

/** 滚到看得清 el；el 是图里的旋钮时（within 是那张图），下面会变的地方也尽量露出来。 */
async function bring(el: Element, within?: Element) {
  const { top, bottom } = clear()
  const r = el.getBoundingClientRect()
  const all = (within ?? el).getBoundingClientRect()
  if (el.matches('h2')) {
    // 走到一节：标题放在上面，让这一节的内容占住屏幕。72 是小核和它头顶的气泡要的高度
    if (r.top < top || r.top > top + (bottom - top) * 0.32) await scrollBy(r.top - top - 72)
  } else if (all.height <= bottom - top) {
    if (all.top < top || all.bottom > bottom) await scrollBy(all.top - top - (bottom - top - all.height) / 2)
  } else if (r.top < top) {
    await scrollBy(r.top - top)
  } else if (all.bottom > bottom) {
    // 比屏幕还高：把 el 挪到最上面，底下多露一些
    await scrollBy(Math.min(r.top - top, all.bottom - bottom))
  }
}

/** 走到 el 旁边说 line；from 是出发的地方（小窗或角落里的小核）。 */
export async function goTo(el: Element, line: string, from: DOMRect | null, within?: Element) {
  await bring(el, within)
  const base = shell()?.getBoundingClientRect()
  if (!el.isConnected || !base) return
  if (!spot.at) spot.from = from ? { x: from.left + from.width / 2 - base.left, y: from.bottom - base.top } : null
  spot.line = line
  hold([el])
  await rest(520)
}

/** 变了的常常只是一个角标、一个数：圈住它所在的那一整行。 */
function rowOf(el: Element, figure: Element): Element {
  let row = el
  for (let up = el.parentElement; up && up !== figure && figure.contains(up) && up.getBoundingClientRect().height <= 96; up = up.parentElement) row = up
  return row
}

/**
 * 拨旋钮之前叫一次，开始盯着这张图；拨完再叫返回的函数，圈就从旋钮滑到变了的地方。
 * 旋钮自己和代码不算；变的地方太多、一屏放不下时，从下往上留：这里的图都是控制在上、结果在下。
 */
export function watchChange(figure: Element): () => Promise<void> {
  const seen = new Set<Element>()
  const note = (records: MutationRecord[]) => {
    for (const { target } of records) {
      const el = target.nodeType === 1 ? target as Element : target.parentElement
      if (el) seen.add(el)
    }
  }
  const watcher = new MutationObserver(note)
  watcher.observe(figure, {
    subtree: true, childList: true, characterData: true, attributes: true,
    attributeFilter: ['class', 'style', 'fill', 'd', 'points', 'transform', 'x', 'y', 'cx', 'cy', 'width', 'height'],
  })
  return async () => {
    note(watcher.takeRecords())
    watcher.disconnect()
    const { top, bottom } = clear()
    const own = (el: Element) => el !== figure && figure.contains(el) && !el.closest('.hg-knob, pre, .hg-langcode') && !el.querySelector('.hg-knob, pre')
    const changed = [...new Set([...seen].filter(own).map((el) => rowOf(el, figure)).filter(own))]
      .map((el) => ({ el, r: el.getBoundingClientRect() }))
      .filter(({ r }) => r.width > 4 && r.height > 4)
      .sort((a, b) => b.r.bottom - a.r.bottom)
    let box: Box | null = null
    const kept: Element[] = []
    for (const { el, r } of changed) {
      const next: Box = grow(box, r)
      if (box && next.bottom - next.top > (bottom - top) * 0.8) continue
      box = next
      kept.push(el)
    }
    if (!box) return
    if (box.bottom > bottom) await scrollBy(box.bottom - bottom)
    else if (box.top < top) await scrollBy(box.top - top)
    spot.line = ''
    hold(kept)
    await rest(420)
  }
}

/** 正指着的地方；已经滚出屏幕的不算。 */
export function pointedAt(): Element | undefined {
  const box = boxOf(targets.slice(0, 1))
  return box && box.bottom > 0 && box.top < innerHeight ? targets[0] : undefined
}

/** 小核回小窗，圈也收掉。 */
export function leave() {
  watching?.disconnect()
  watching = null
  targets = []
  spot.ring = null
  spot.at = null
  spot.line = ''
}

/** 圈出来的地方被 box（小窗）盖住了不少。 */
export function hidden(box: DOMRect | undefined): boolean {
  const r = boxOf(targets)
  if (!box || !r || r.bottom < box.top || r.top > box.bottom) return false
  const width = r.right - r.left
  return Math.min(r.right, box.right) - Math.max(r.left, box.left) > width * (width < 400 ? 0.05 : 0.34)
}

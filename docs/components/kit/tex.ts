/**
 * 组件里的公式（RichText.vue）怎么画。
 *
 * 构建时服务端直接用 KaTeX（主题入口先等它加载好），所以打开页面时公式已经在 HTML 里了。
 * 浏览器里要画新的公式（点开答案、单步演示、换到下一页）才用得到 KaTeX：约 76 KB，不占首屏，
 * 页面打开、空下来以后先下载好。要画的时候还没下载完，就先显示纯文字写法，下载好了自动换成公式。
 */
import { computed, getCurrentInstance, h, onMounted, shallowRef, watch, type VNode } from 'vue'
import { escapeHtml, renderTex, richParts, texToPlain, withMarks } from '../../course/richText.ts'

const engine = shallowRef<typeof import('katex').default | null>(null)
let loading: Promise<void> | undefined

/** 没下载成（断网、服务器出错）不算页面出错，下一次要画公式时再试；构建时要停下来。 */
export const loadTex = () => (loading ??= import('katex').then(
  (m) => { engine.value = m.default },
  (error) => {
    loading = undefined
    if (typeof window === 'undefined') throw error
  },
))

/** 页面打开、空下来以后先下载好；开了省流量的，等要画的时候再下载。 */
export function prepareTex() {
  const { connection } = navigator as Navigator & { connection?: { saveData?: boolean } }
  if (connection?.saveData) return
  const start = () => ('requestIdleCallback' in window ? requestIdleCallback(() => void loadTex()) : setTimeout(loadTex, 1000))
  if (document.readyState === 'complete') start()
  else addEventListener('load', start, { once: true })
}

/** 一个公式的 HTML；before、after 是紧挨着它的标点（richText.ts 的 withMarks）。 */
function texHtml(tex: string, displayMode: boolean, before = '', after = '') {
  if (engine.value) return renderTex(engine.value, tex, displayMode, before, after)
  void loadTex()
  return `<span class="hg-math-plain">${before}${escapeHtml(texToPlain(tex))}${after}</span>`
}

/**
 * RichText 的 setup，返回渲染函数。
 *
 * 服务端画好的公式，文字没变就原样留着：不重画，也不用等 KaTeX。
 * 所以不写成 v-html：Vue 接管页面时会把 v-html 再设一遍，那时 KaTeX 还没下载，画好的公式会先变回纯文字。
 */
export function useRichText(props: { text: string }) {
  const self = getCurrentInstance()
  const parts = computed(() => withMarks(richParts(props.text)))
  const served = shallowRef(!!self?.vnode.el)
  watch(() => props.text, () => { served.value = false })
  // 页面被浏览器插件改过，Vue 对不上时会换成新建的空元素，这时还是要画
  onMounted(() => {
    if (served.value && (self!.subTree.children as VNode[]).some((v) => v.type === 'span' && !v.el!.firstChild)) served.value = false
  })
  return () => parts.value.map((part) => {
    if (part.kind === 'code') return h('code', part.text)
    if (part.kind === 'text') return part.text
    return h('span', served.value ? null : { innerHTML: texHtml(part.text, part.display, part.before, part.after) })
  })
}

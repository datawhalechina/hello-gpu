/**
 * 组件里的公式用的 KaTeX。构建时服务端渲染直接用（主题入口先等它加载好），所以打开页面时公式已经在 HTML 里了；
 * 浏览器里要画新的公式（换页、点开答案、单步演示）才下载，约 76 KB，不占首屏。下载好之前先显示纯文字写法。
 */
import { shallowRef } from 'vue'
import { escapeHtml, renderTex, texToPlain } from '@course/richText.ts'

const engine = shallowRef<typeof import('katex').default | null>(null)
let loading: Promise<void> | undefined

export const loadTex = () => (loading ??= import('katex').then((m) => {
  engine.value = m.default
}))

/** 一个公式的 HTML；before、after 是紧挨着它的标点（richText.ts 的 withMarks）。 */
export const texHtml = (tex: string, displayMode = false, before = '', after = '') =>
  engine.value ? renderTex(engine.value, tex, displayMode, before, after) : `<span class="hg-math-plain">${before}${escapeHtml(texToPlain(tex))}${after}</span>`

// 打开页面时，服务端画好的公式不能被脚本换成纯文字（docs/components/kit/tex.ts）。
// 用真的 Vue 接管一段假页面：接管时重设哪些内容由 Vue 决定，升级以后变了，在这里就能发现。
import assert from 'node:assert/strict'
import test from 'node:test'

// 网站用的是正式版 Vue；开发版接管时会多查一些，要真的浏览器才跑得起来
process.env.NODE_ENV = 'production'
const { createHydrationRenderer, h, nextTick } = await import('vue')
const { loadTex, useRichText } = await import('../../docs/components/kit/tex.ts')

const RichText = { props: ['text'], setup: useRichText }

function node(nodeType, props) {
  return {
    nodeType, parentNode: null, childNodes: [], innerHTML: '', namespaceURI: 'http://www.w3.org/1999/xhtml', ...props,
    get firstChild() { return this.childNodes[0] ?? (this.innerHTML || null) },
    get nextSibling() { const all = this.parentNode?.childNodes ?? []; return all[all.indexOf(this) + 1] ?? null },
    hasChildNodes() { return !!this.firstChild },
    getAttribute: () => null,
    hasAttribute: () => false,
  }
}
const text = (data) => node(3, { data })
const comment = (data) => node(8, { data })
const element = (tag, innerHTML = '') => node(1, { tagName: tag.toUpperCase(), innerHTML })
const detach = (n) => { if (n.parentNode) n.parentNode.childNodes = n.parentNode.childNodes.filter((x) => x !== n); n.parentNode = null }
const insert = (n, parent, before = null) => {
  detach(n)
  parent.childNodes.splice(before ? parent.childNodes.indexOf(before) : parent.childNodes.length, 0, n)
  n.parentNode = parent
}
const { hydrate, render } = createHydrationRenderer({
  insert, remove: detach, createElement: (tag) => element(tag), createText: text, createComment: comment,
  setText: (n, data) => { n.data = data }, setElementText: (n, data) => { n.innerHTML = data },
  parentNode: (n) => n.parentNode, nextSibling: (n) => n.nextSibling,
  patchProp: (n, key, _old, value) => { n[key] = value },
})
/** 服务端发来的页面：RichText 是一串挨着的节点，前后各有一个注释。 */
function served(...nodes) {
  const root = element('p')
  for (const n of [comment('['), ...nodes, comment(']')]) insert(n, root)
  return root
}
const spans = (root) => root.childNodes.filter((n) => n.tagName === 'SPAN')

test('接管服务端画好的页面：公式原样留着；文字变了才重画，KaTeX 没下载好时先用纯文字', async () => {
  const formula = element('span', '服务端画好的 m')
  const root = served(text('最大值 '), formula, text(' 写进显存'))
  hydrate(h(RichText, { text: '最大值 $m$ 写进显存' }), root)
  await nextTick()
  assert.equal(spans(root)[0], formula)
  assert.equal(formula.innerHTML, '服务端画好的 m')

  render(h(RichText, { text: '最大值 $2^{4}$ 写进显存' }), root)
  assert.equal(spans(root)[0].innerHTML, '<span class="hg-math-plain">2⁴</span>')
  await loadTex()
  await nextTick()
  assert.match(spans(root)[0].innerHTML, /class="katex"/)

  // 换回原来的文字也要画，不能当成服务端那份还在
  render(h(RichText, { text: '最大值 $m$ 写进显存' }), root)
  assert.match(spans(root)[0].innerHTML, /class="katex"/)
})

test('页面和脚本对不上、Vue 换成新元素时，公式照样画出来', async (t) => {
  t.mock.method(console, 'warn', () => {})
  t.mock.method(console, 'error', () => {})
  const root = served(text('最大值 '), element('b', '插件改过'), text(' 写进显存'))
  hydrate(h(RichText, { text: '最大值 $m$ 写进显存' }), root)
  await loadTex()
  await nextTick()
  assert.equal(spans(root).length, 1)
  assert.match(spans(root)[0].innerHTML, /class="katex"/)
})

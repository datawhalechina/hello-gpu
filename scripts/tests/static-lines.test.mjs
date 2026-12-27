import assert from 'node:assert/strict'
import { test } from 'node:test'
import { breakAfterStatic } from '../../docs/.vitepress/static-lines.ts'

/** VitePress 2.0.0-alpha.18 做精简脚本的两步：给静态内容加记号，再把记号之间的内容去掉。 */
const lean = (code) => code
  .replace(/\bcreateStaticVNode\((?:(".*")|('.*')), (\d+)\)/g, (_, a, b, n) => {
    const s = a || b
    return `createStaticVNode(${s[0]}__VP_STATIC_START__${s.slice(1, -1)}__VP_STATIC_END__${s[0]}, ${n})`
  })
  .replace(/['"`]__VP_STATIC_START__[^]*?__VP_STATIC_END__['"`]/g, '""')

const HALF = 'createTextVNode("。一行最多 " + toDisplayString(N.cols) + " 个数。", 1)'
const LINE = `[_cache[0] || (_cache[0] = createStaticVNode("把 <span class=\\"katex\\">x</span> 排好", 2)), ${HALF}]`

test('公式后面跟着会变的数：精简脚本只去掉公式，后半句还在', () => {
  assert.ok(!lean(LINE).includes('一行最多'), '不换行时 VitePress 会把后半句也去掉；哪天它修好了，这个插件就可以删')
  assert.equal(lean(breakAfterStatic(LINE)).replace(/\n/g, ''), `[_cache[0] || (_cache[0] = createStaticVNode("", 2)), ${HALF}]`)
})

test('一行里有几处静态内容时各管各的；引号和反斜杠写在内容里也认得出边界', () => {
  const two = `f(createStaticVNode("a\\\\", 1), n, createStaticVNode('b", 9)', 3), "c", 5)`
  assert.equal(lean(breakAfterStatic(two)).replace(/\n/g, ''), 'f(createStaticVNode("", 1), n, createStaticVNode("", 3), "c", 5)')
  assert.equal(breakAfterStatic('const a = createTextVNode("x", 1)'), 'const a = createTextVNode("x", 1)')
})

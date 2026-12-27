import assert from 'node:assert/strict'
import { test } from 'node:test'
import katex from 'katex'
import { closeMath, plainText, renderTex, richParts, texNumber, texToPlain, withMarks } from '../../docs/course/richText.ts'
import mathPlugin from '../../docs/.vitepress/markdown-math.ts'
import { unrendered, visibleText } from '../check-math.mjs'
import { handwritten, sourceFiles } from '../course/math-check.mjs'

const math = (text, display = false) => ({ kind: 'math', text, display })
const code = (text) => ({ kind: 'code', text })
const words = (text) => ({ kind: 'text', text })

test('一句话拆成文字、公式、代码；反引号里的 $ 是代码，\\$ 是普通的美元符号', () => {
  assert.deepEqual(richParts('最大值 $m$ 写进 `out[g]`。'), [words('最大值 '), math('m'), words(' 写进 '), code('out[g]'), words('。')])
  assert.deepEqual(richParts('$$\\frac{a}{b}$$'), [math('\\frac{a}{b}', true)])
  assert.deepEqual(richParts('`$HOME` 和 \\$5'), [code('$HOME'), words(' 和 $5')])
  assert.deepEqual(richParts('没有标记'), [words('没有标记')])
  assert.deepEqual(richParts(''), [])
})

test('认 $ 的规则：里侧不能是空格，结尾后面不能紧跟数字，不成对就当普通字', () => {
  assert.equal(closeMath('$x$', 0), 2)
  assert.equal(closeMath('$ x$', 0), -1)
  assert.equal(closeMath('$x $', 0), -1)
  assert.equal(closeMath('$5 和 $6', 0), -1)
  assert.equal(closeMath('$\\$$', 0), 3)
  assert.deepEqual(richParts('一共 $5，找回 $3'), [words('一共 $5，找回 $3')])
  assert.deepEqual(richParts('只有一个 $ 号'), [words('只有一个 $ 号')])
})

test('渲染公式：写对的画出来，不带 TeX 原文；写错的留下记号，构建会停', () => {
  const html = renderTex(katex, '\\sqrt{d}', false)
  assert.match(html, /class="katex"/)
  assert.doesNotMatch(html, /annotation|hg-math-error/)
  assert.match(renderTex(katex, '\\sum_j e^{x_j}', true), /katex-display/)
  assert.match(renderTex(katex, '80%', false), /class="katex"/, '% 当百分号，不当注释')
  const spaced = (tex) => renderTex(katex, tex, false).includes('mbin')
  assert.ok(spaced('\\text{拷贝} / \\text{最终版本}') && spaced('\\text{列数} / 32'), '除号挨着汉字时两边空一点')
  assert.ok(!spaced('n / \\text{block}') && !spaced('QK^{\\top} / \\sqrt{d}'))
  for (const bad of ['\\frac{1}', '拷贝 / 最终', '\\nosuch{x}']) assert.match(renderTex(katex, bad, false), /data-hg-content-error/, bad)
})

test('紧挨着公式的标点和公式排在一块里，换行时不会掉到下一行开头', () => {
  assert.deepEqual(withMarks(richParts('一块（$K$、$V$）进寄存器，$x$ 不进。')), [
    words('一块'), { ...math('K'), before: '（', after: '、' }, { ...math('V'), before: '', after: '）' },
    words('进寄存器，'), { ...math('x'), before: '', after: '' }, words(' 不进。'),
  ])
  assert.deepEqual(withMarks(richParts('`$x$`，$$y$$。')), [code('$x$'), words('，'), math('y', true), words('。')])
  const html = renderTex(katex, 'a = b', false, '（', '，')
  const [first, last] = html.split('class="base"').slice(1)
  assert.ok(first.includes('（') && !first.includes('，') && last.includes('，'), '前标点在第一块里，后标点在最后一块里')
  assert.ok(!renderTex(katex, '-\\infty', false, '（', '）').includes('mbin'), '开头的负号还是负号，不当减号')
  assert.match(renderTex(katex, '\\frac{1}', false, '（', '）'), /公式写错了：\$\\frac&#123;1}\$/, '报错里是原来写的公式')
})

test('算出来的数写进公式：科学计数法、无穷大、nan', () => {
  assert.equal(texNumber(1.5), '1.5')
  assert.equal(texNumber('−3'), '-3')
  assert.equal(texNumber('1.2e+04'), '1.2 \\times 10^{4}')
  assert.equal(texNumber('6e-05'), '6 \\times 10^{-5}')
  assert.equal(texNumber('-∞'), '-\\infty')
  assert.equal(texNumber('nan'), '\\text{nan}')
})

test('公式的纯文字写法：给读屏标签和下拉选项用', () => {
  const cases = {
    '2^{26}': '2²⁶',
    'x_{ij}': 'x_ij',
    'x_{i + 1}': 'x_(i + 1)',
    '\\frac{x}{\\sqrt{d}}': 'x / √d',
    '\\frac{a + b}{c}': '(a + b) / c',
    '\\lceil n / \\text{block} \\rceil': '⌈n / block⌉',
    '\\sum e^{s - m} \\cdot v': 'Σ e^(s − m)·v',
    'QK^{\\top} / \\sqrt{d}': 'QKᵀ / √d',
    '\\text{拷贝} / \\text{最终 版本}': '拷贝 / 最终 版本',
    '16 \\times 32 = 512': '16 × 32 = 512',
    'w \\bmod 64': 'w mod 64',
    "m' = \\max(m, x)": 'm′ = max(m, x)',
    '80\\%': '80%',
    '-\\infty': '−∞',
  }
  for (const [tex, plain] of Object.entries(cases)) assert.equal(texToPlain(tex), plain, tex)
  assert.equal(plainText('最大值 $m$ 写进 `out[g]`，共 $2^{4}$ 个'), '最大值 m 写进 out[g]，共 2⁴ 个')
})

/** 只记下插件往 markdown-it 里登记了什么，够测渲染规则和行内规则。 */
function fakeMarkdown() {
  const rules = {}
  const md = {
    inline: { ruler: { after: (_, name, fn) => (rules[name] = fn) } },
    block: { ruler: { after: (_, name, fn) => (rules[name] = fn) } },
    core: { ruler: { push: (name, fn) => (rules[name] = fn) } },
    renderer: { rules: {} },
  }
  mathPlugin(md)
  const show = (token, env = {}) => md.renderer.rules.math_inline([token], 0, {}, env)
  return { inline: rules.math_inline, marks: rules.math_marks, show, render: (content, markup = '$', env = {}) => show({ content, markup }, env) }
}

test('Markdown 正文：公式直接渲染；公式里有插值时交给 RichText，搜索索引里只留文字', () => {
  const { inline, render } = fakeMarkdown()
  assert.match(render('x^2'), /class="katex"/)
  assert.equal(render('n = {{ N }}'), '<RichText :text="`$n = ${N}$`" />')
  assert.equal(render('\\text{ {{ X }} } / 2'), '<RichText :text="`$\\\\text{${X}} / 2$`" />')
  assert.equal(render('\\sqrt{d}', '$', { plainMath: true }), '√d')
  const pushed = []
  const state = { src: '见 $m$ 后', pos: 2, pending: '', push: (type) => (pushed.push({ type }), pushed.at(-1)) }
  assert.equal(inline(state, false), true)
  assert.deepEqual(pushed, [{ type: 'math_inline', markup: '$', content: 'm' }])
  assert.equal(state.pos, 5)
})

test('查源文件：用字符拼的公式报出来；代码、注释、公式、description、报错不算', () => {
  const lines = (source, file) => handwritten(source, file).map((h) => h.line)
  assert.deepEqual(lines('一共 2²⁶ 个\n是 $2^{26}$ 个\n`2²⁶`\n√d 和 e^(x − m)\n', 'a.md'), [1, 4])
  assert.deepEqual(lines('---\ntitle: 甲\ndescription: 把 2²⁶ 个数合成一个\n---\n\n```python\n# 2²⁶\n```\n⌈n / 32⌉ 组\n', 'a.md'), [9])
  assert.deepEqual(lines("// Σ 注释\nconst a = 'Σ x'\n/* √d */\nthrow new Error('不超过 2³¹')\nconst b = `$\\\\sum x$ 和 ${n}`\n", 'a.ts'), [2])
  assert.deepEqual(lines('<!-- √d -->\n<code>Kᵀ</code>\n<p>Kᵀ</p>\n', 'a.vue'), [3])
  assert.deepEqual(lines("const url = 'https://a.b/c' // Σ\nconst s = 'https://a.b/²'\n", 'a.ts'), [2])
})

test('查的范围：新版页面、课程数据和 Notebook 源文件都在里面，旧版内容和 richText.ts 自己不在', () => {
  const files = sourceFiles().map((p) => p.replace(/^.*?\/(?=docs\/|notebooks\/src\/)/, ''))
  for (const want of ['docs/forge/softmax/index.md', 'docs/course/outline.json', 'notebooks/src/forge/softmax.md', 'docs/components/kit/ConceptCard.vue']) {
    assert.ok(files.includes(want), `应该查 ${want}`)
  }
  assert.ok(!files.some((f) => /^docs\/(part\d|appendix|v1)\/|richText\.ts$|node_modules/.test(f)))
})

test('查构建出来的页面：看得见的 TeX 源码和反引号报出来；代码、公式、SVG 里的不算', () => {
  const page = (body) => `<!DOCTYPE html><html><head><title>$x$ 的页面</title></head><body>${body}</body></html>`
  const fine = page(`<p>最大值 ${renderTex(katex, 'm', false)} 写进 <code>$HOME</code><br>价格 $5</p><svg><text>$a$</text></svg><pre>\\frac{1}{2}</pre><ul><li>一<li>二</ul>`)
  assert.deepEqual(unrendered(fine), [])
  assert.equal(visibleText(fine).replace(/\s+/g, ' ').trim(), '最大值 写进 价格 $5 一 二')
  assert.deepEqual(unrendered(page('<p>最大值 $m$ 写进</p>')), ['最大值 $m$ 写进'])
  assert.deepEqual(unrendered(page('<p>一<b title="a > b">\\text{拷贝}</b></p>')), ['一\\text{拷贝}'])
  assert.deepEqual(unrendered(page('<table><tr><td>误差</td><td>$</td></tr></table>')), ['$'], '表格里的公式带竖线，被切断了')
  assert.deepEqual(unrendered(page('<p>一次 $0.02</p>')), [], '价钱不算')
  assert.deepEqual(unrendered(page('<h2>`x @ w` 的 trace</h2>')), ['`x @ w` 的 trace'])
  assert.deepEqual(unrendered(page('<p>旧版有 `没成对` 的</p>'), { legacy: true }), [])
  assert.equal(unrendered(page('<span class="hg-math-error">公式写错了</span>')).length, 1)
  assert.equal(unrendered(page('<span class="hg-math-plain">2⁴</span>')).length, 1, '构建时 KaTeX 没加载好')
})

test('Markdown 正文：标点从前后的文字里挪到公式上，表格、列表里的也一样', () => {
  const { marks, show } = fakeMarkdown()
  const token = (content) => ({ type: 'math_inline', markup: '$', content })
  const children = [{ type: 'text', content: '读（' }, token('K'), { type: 'text', content: '、' }, token('n = {{ N }}'), { type: 'text', content: '）。再写' }]
  marks({ tokens: [{ type: 'paragraph_open', children: null }, { type: 'inline', children }] })
  assert.deepEqual(children.filter((t) => t.type === 'text').map((t) => t.content), ['读', '', '再写'])
  assert.match(show(children[1]), /（.*K.*、/s)
  assert.equal(show(children[3]), '<RichText :text="`$n = ${N}$）。`" />')
  assert.equal(show(children[1], { plainMath: true }), '（K、')
})

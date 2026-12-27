#!/usr/bin/env node
// 查构建出来的页面里有没有没渲染的公式。npm run docs:build 构建完以后调用，有就失败。
// 用法：node scripts/check-math.mjs [构建输出目录]（默认 docs/.vitepress/dist）
//
// 正文里还看得见 $…$、\frac、\text{…} 这类 TeX 源码，多半是组件用 {{ text }} 显示了带公式的文字，
// 换成 <RichText :text="text" />（docs/components/kit/RichText.vue）。
// 看得见反引号，是组件里的代码标记没有渲染，改法一样。
// 代码、SVG 里的字、公式自己不查。
import { readFileSync, readdirSync } from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const TAG = /<!--[\s\S]*?-->|<![^>]*>|<(\/?)([a-zA-Z][^\s/>]*)((?:"[^"]*"|'[^']*'|[^'">])*)>/g
const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr'])
const HIDDEN = new Set(['script', 'style', 'template', 'head', 'pre', 'code', 'svg', 'math', 'textarea'])
/** 成对的 $；落单的 $（表格里的公式带竖线会被切断，只剩一个 $），后面跟数字的当价钱；TeX 命令。 */
const SOURCE = /\$[^\s$](?:[^$\n]*[^\s$])?\$|\$(?!\d)|\\(?:[dt]?frac|sqrt|text|mathrm|operatorname|times|cdot|sum|lceil|lfloor|varepsilon)\b/
/** 旧版的 Markdown 里有反引号没成对的，不改旧版内容，所以只在新版页面查。 */
const LEGACY = /^(part\d|appendix\/|v1\/)/
const ENTITIES = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'", '&#123;': '{' }

/** 页面上看得见的文字，一个元素一行；代码、公式这些换成一个空格。 */
export function visibleText(html) {
  const stack = []
  let hidden = 0
  let out = ''
  let at = 0
  for (const m of html.matchAll(TAG)) {
    if (!hidden) out += html.slice(at, m.index)
    at = m.index + m[0].length
    const [, close, name, attrs] = m
    if (!name) continue
    const tag = name.toLowerCase()
    if (close) {
      // 有的结束标签可以省略（</li>、</p>），往回找到同名的那一层
      const from = stack.findLastIndex((s) => s.tag === tag)
      if (from >= 0) for (const s of stack.splice(from)) hidden -= s.hides
    } else if (!VOID.has(tag) && !attrs.trimEnd().endsWith('/')) {
      const hides = HIDDEN.has(tag) || /\bclass="[^"]*\bkatex\b/.test(attrs) ? 1 : 0
      stack.push({ tag, hides })
      hidden += hides
    }
    if (!hidden) out += /^(span|a|b|i|em|strong|small|sub|sup|mark)$/.test(tag) ? '' : hiddenTail(tag) ? ' ' : '\n'
  }
  return (out + html.slice(at)).replace(/&(?:amp|lt|gt|quot|#39|#123);/g, (e) => ENTITIES[e])
}
const hiddenTail = (tag) => HIDDEN.has(tag)

/** 一页里没渲染的公式和代码标记，最多列 5 处。 */
export function unrendered(html, { legacy = false } = {}) {
  const found = []
  if (html.includes('hg-math-error') || html.includes('katex-error')) found.push('有公式写错了，KaTeX 画不出来')
  if (html.includes('hg-math-plain')) found.push('有公式只剩纯文字：构建时 KaTeX 没有先加载好（docs/.vitepress/theme/index.ts）')
  for (const line of visibleText(html).split('\n')) {
    const hit = SOURCE.exec(line) ?? (legacy ? null : /`[^`]+`/.exec(line))
    if (hit) found.push(line.slice(Math.max(0, hit.index - 30), hit.index + hit[0].length + 30).trim())
  }
  return found.slice(0, 5)
}

function* pages(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name)
    if (entry.isDirectory()) yield* pages(path)
    else if (entry.name.endsWith('.html')) yield path
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const dist = resolve(process.argv[2] ?? fileURLToPath(new URL('../docs/.vitepress/dist', import.meta.url)))
  let count = 0
  const problems = []
  for (const path of pages(dist)) {
    const page = relative(dist, path)
    count++
    for (const text of unrendered(readFileSync(path, 'utf8'), { legacy: LEGACY.test(page) })) problems.push(`${page}：${text}`)
  }
  if (problems.length) {
    console.error(`这些公式没有渲染出来，${problems.length} 处：\n${problems.map((p) => `  ${p}`).join('\n')}`)
    process.exit(1)
  }
  console.log(`公式都渲染出来了：查了 ${count} 个页面`)
}

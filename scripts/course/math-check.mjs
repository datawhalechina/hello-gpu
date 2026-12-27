#!/usr/bin/env node
// 查源文件里用字符拼出来的公式：2²⁶、√d、Σ e^(x − m)、⌈n / 32⌉、Kᵀ 要写成 $…$，由 KaTeX 渲染。
// 用法：node scripts/course/math-check.mjs（npm run course:check 会调用）
//
// 查 docs/ 下新版页面的 .md、.vue、.ts，大纲、术语表、定级题库这些课程数据，和 notebooks/src 的 Markdown。
// 代码、注释、抛出的报错、页面的 description（只能放纯文字）不查；旧版内容、Agent 的轨迹和真卡样本照原样，也不查。
// 有没有哪个公式没渲染出来，由 scripts/check-math.mjs 查构建出来的页面。
import { readFileSync, readdirSync } from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { closeMath } from '../../docs/course/richText.ts'

const root = fileURLToPath(new URL('../../', import.meta.url))

/** 上下标、根号、求和求积、取整、转置，和 e^( 这种写法。 */
const HANDWRITTEN = /[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿᵀ₀-₉√∑Σ∏⌈⌉⌊⌋]|\be\^\(/
const DATA = ['outline.json', 'glossary.json', 'placement.json', 'badges.json', 'external-problems.json']
/** 旧版内容、构建产物，和 richText.ts 自己（它负责把公式换成这些字符，给读屏软件用）。 */
const SKIP = /^docs\/(part\d|appendix\/|v1\/|public\/|\.vitepress\/|course\/richText\.ts$)|(^|\/)(node_modules|data)\/|^notebooks\/src\/.*\/_/

const blank = (s) => s.replace(/[^\n]/g, ' ')

/** 把一段文字里的公式盖掉，规则同正文：`$` 要成对，开头的后面、结尾的前面不能是空格。 */
function hideMath(text) {
  let out = ''
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '$' && text[i + 1] !== '{') {
      const mark = text[i + 1] === '$' ? '$$' : '$'
      const end = closeMath(text, i, mark)
      const inner = end > 0 ? text.slice(i, end + mark.length) : ''
      if (inner && (mark === '$$' || !inner.includes('\n'))) {
        out += blank(inner)
        i = end + mark.length - 1
        continue
      }
    }
    out += text[i]
  }
  return out
}

/** 一个源文件里用字符拼公式的行：[{ line, text }]。 */
export function handwritten(source, file) {
  let s = source
  if (file.endsWith('.md')) {
    s = s.replace(/^---\n[\s\S]*?\n---$/m, (front) => front.replace(/^description:.*$/m, blank))
      .replace(/^([ >]*)(`{3,}|~{3,})[\s\S]*?^\1\2\s*$/gm, blank)
      .replace(/(?<!`)`[^`\n]+`(?!`)/g, blank)
  }
  s = s.replace(/<!--[\s\S]*?-->|\/\*[\s\S]*?\*\/|<code\b[^>]*>[^\n]*?<\/code>|\\`[^`\n]*?\\`/g, blank)
    // 行尾注释；网址里的 // 前面是冒号
    .replace(/(^|[^:\w])\/\/.*$/gm, blank)
    // 字符串里的 Python 代码带的注释
    .replace(/\S {2,}# .*$/gm, blank)
    .replace(/^.*\bthrow new \w*Error\(.*$/gm, blank)
  const shown = source.split('\n')
  return hideMath(s).split('\n').flatMap((text, i) => (HANDWRITTEN.test(text) ? [{ line: i + 1, text: shown[i].trim() }] : []))
}

function* walk(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name)
    if (SKIP.test(relative(root, path) + (entry.isDirectory() ? '/' : ''))) continue
    if (entry.isDirectory()) yield* walk(path)
    else yield path
  }
}

export function sourceFiles() {
  const pages = [...walk(resolve(root, 'docs'))].filter((p) => /\.(md|vue|ts)$/.test(p))
  const notebooks = [...walk(resolve(root, 'notebooks/src'))].filter((p) => p.endsWith('.md'))
  return [...pages, ...DATA.map((name) => resolve(root, 'docs/course', name)), ...notebooks]
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const files = sourceFiles()
  const problems = files.flatMap((path) => handwritten(readFileSync(path, 'utf8'), path)
    .map(({ line, text }) => `${relative(root, path)}:${line} ${text.slice(0, 160)}`))
  if (problems.length) {
    console.error(`公式要写成 $…$，不要用字符拼（例如 2²⁶ 写成 $2^{26}$），有 ${problems.length} 行：\n${problems.map((p) => `  ${p}`).join('\n')}`)
    process.exit(1)
  }
  console.log(`公式检查通过：${files.length} 个源文件，没有用字符拼的公式`)
}

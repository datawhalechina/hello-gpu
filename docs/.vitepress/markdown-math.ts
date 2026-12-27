/**
 * Markdown 正文里的公式：行内 `$…$`，单独一段 `$$…$$`，构建时用 KaTeX 渲染成 HTML，页面不用再下载公式引擎。
 * 认 `$` 的规则和组件里的文字（docs/course/richText.ts）是同一套；公式写错时预览里显示一行红字，构建会停下来。
 *
 * 公式里要用页面脚本里的数时照常写 `{{ N }}`：`$n = {{ N }}$` 会变成 <RichText>，在渲染页面时才算出来。
 */
import katex from 'katex'
import { closeMath, escapeHtml, renderTex, takeClosing, takeOpening, texToPlain } from '../course/richText.ts'

/** `\text{ {{ X }} }` 里外层花括号和插值之间的空格只是为了把两种花括号隔开，去掉。 */
const INTERPOLATION = /(?<=\{) ?\{\{\s(.+?)\s\}\} ?(?=\})|\{\{\s(.+?)\s\}\}/g

function render(tex: string, displayMode: boolean, env: { plainMath?: boolean } = {}, { before = '', after = '' } = {}) {
  // 站内搜索的索引（config.mts 的 search）只要文字。
  if (env.plainMath) return before + escapeHtml(texToPlain(tex.replace(INTERPOLATION, '…'))) + after
  if (tex.search(INTERPOLATION) < 0) return renderTex(katex, tex, displayMode, before, after)
  const mark = displayMode ? '$$' : '$'
  const literal = (mark + tex + mark)
    .split(INTERPOLATION)
    .map((part, i) => (i % 3 ? part && '${' + part + '}' : part.replace(/[\\`]|\$(?=\{)/g, '\\$&')))
    .join('')
  return `<RichText :text="\`${before}${literal.replace(/&/g, '&amp;').replace(/"/g, '&quot;')}${after}\`" />`
}

// markdown-it 没有带类型，这里只列用到的几样。
/* eslint-disable @typescript-eslint/no-explicit-any */
export default function mathPlugin(md: any) {
  md.inline.ruler.after('escape', 'math_inline', (state: any, silent: boolean) => {
    if (state.src[state.pos] !== '$') return false
    const mark = state.src[state.pos + 1] === '$' ? '$$' : '$'
    const end = closeMath(state.src, state.pos, mark)
    if (end < 0) {
      if (!silent) state.pending += mark
      state.pos += mark.length
      return true
    }
    if (!silent) {
      const token = state.push('math_inline', 'math', 0)
      token.markup = mark
      token.content = state.src.slice(state.pos + mark.length, end).trim()
    }
    state.pos = end + mark.length
    return true
  })

  md.block.ruler.after('blockquote', 'math_block', (state: any, start: number, end: number, silent: boolean) => {
    const line = (n: number) => state.src.slice(state.bMarks[n] + state.tShift[n], state.eMarks[n])
    if (!line(start).startsWith('$$')) return false
    // 收尾的 $$ 可以在同一行，也可以在后面某一行的末尾；中间不能断开列表的缩进。
    let last = start
    let body = line(start).slice(2)
    while (!body.trimEnd().endsWith('$$')) {
      last++
      if (last >= end || (line(last) && state.sCount[last] < state.blkIndent)) return false
      body += `\n${line(last)}`
    }
    if (silent) return true
    const token = state.push('math_block', 'math', 0)
    token.block = true
    token.markup = '$$'
    token.content = body.trimEnd().slice(0, -2).trim()
    token.map = [start, last + 1]
    state.line = last + 1
    return true
  }, { alt: ['paragraph', 'reference', 'blockquote', 'list'] })

  // 紧挨着公式的标点和公式排在一块里，不会掉到下一行开头（richText.ts 的 takeClosing）。
  md.core.ruler.push('math_marks', (state: any) => {
    for (const { children } of state.tokens) {
      children?.forEach((token: any, i: number) => {
        if (token.type !== 'math_inline' || token.markup === '$$') return
        const [prev, next] = [children[i - 1], children[i + 1]]
        token.meta = {}
        if (next?.type === 'text') [next.content, token.meta.after] = takeClosing(next.content)
        if (prev?.type === 'text') [prev.content, token.meta.before] = takeOpening(prev.content)
      })
    }
  })

  md.renderer.rules.math_inline = (tokens: any[], i: number, _options: unknown, env: any) =>
    render(tokens[i].content, tokens[i].markup === '$$', env, tokens[i].meta ?? {})
  md.renderer.rules.math_block = (tokens: any[], i: number, _options: unknown, env: any) => `<p class="hg-math-block">${render(tokens[i].content, true, env)}</p>\n`
}

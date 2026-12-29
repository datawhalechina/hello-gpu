/**
 * 一句话里的公式和代码（05 第 8 节）：组件的 props、数据文件里的文字都是字符串，公式照样写成 `$…$`，单独占一行的写 `$$…$$`，
 * 代码写在反引号里。RichText.vue 按这里拆出来的几段显示；正文 Markdown 里的公式由 docs/.vitepress/markdown-math.ts 在构建时渲染，
 * 两边认 `$` 的规则一样。
 *
 * 读屏标签、下拉选项这些只能放纯文字的地方用 plainText()。
 */

export type RichPart =
  | { kind: 'text' | 'code'; text: string }
  | { kind: 'math'; text: string; display: boolean; before?: string; after?: string }

/**
 * 从 at 处的 `$` 往后找成对的那个，规则同 Markdown 正文：开头的 `$` 后面、结尾的 `$` 前面不能是空格，结尾的 `$` 后面不能紧跟数字。
 * 返回结尾 `$` 的位置，不是公式就返回 -1。
 */
export function closeMath(text: string, at: number, mark: '$' | '$$' = '$') {
  const start = at + mark.length
  if (mark === '$' && /\s/.test(text[start] ?? ' ')) return -1
  for (let i = start; i < text.length; i++) {
    if (text[i] === '\\') i++
    else if (text.startsWith(mark, i) && i > start) {
      if (mark === '$$') return i
      return /\s/.test(text[i - 1]) || /\d/.test(text[i + 1] ?? '') ? -1 : i
    }
  }
  return -1
}

export function richParts(text: string): RichPart[] {
  const parts: RichPart[] = []
  let plain = ''
  const push = (part: RichPart) => {
    if (plain) parts.push({ kind: 'text', text: plain })
    plain = ''
    parts.push(part)
  }
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '`') {
      const end = text.indexOf('`', i + 1)
      if (end > i + 1) {
        push({ kind: 'code', text: text.slice(i + 1, end) })
        i = end
        continue
      }
    } else if (text[i] === '\\' && text[i + 1] === '$') {
      plain += '$'
      i++
      continue
    } else if (text[i] === '$') {
      const mark = text[i + 1] === '$' ? '$$' : '$'
      const end = closeMath(text, i, mark)
      if (end > 0) {
        push({ kind: 'math', text: text.slice(i + mark.length, end).trim(), display: mark === '$$' })
        i = end + mark.length - 1
        continue
      }
    }
    plain += text[i]
  }
  if (plain) parts.push({ kind: 'text', text: plain })
  return parts
}

// ── 紧挨着公式的标点 ──────────────────────────────────────────────────────
// 公式在浏览器眼里是一整块，前后都能断行：正好排到行尾时，后面的「、」会掉到下一行开头，前面的「（」会留在上一行末尾。
// 所以这些标点从文字里拿出来，和公式画在同一块里（renderTex 的 before、after）。
const CLOSING = /^[，。、；：！？）」』》】]+/
const OPENING = /[（「『《【]+$/

/** 公式后面的文字，拆成 [剩下的文字, 跟着公式走的标点]。 */
export function takeClosing(text: string): [string, string] {
  const marks = CLOSING.exec(text)?.[0] ?? ''
  return [text.slice(marks.length), marks]
}

/** 公式前面的文字，拆法同上。 */
export function takeOpening(text: string): [string, string] {
  const marks = OPENING.exec(text)?.[0] ?? ''
  return [text.slice(0, text.length - marks.length), marks]
}

/** 把标点分给挨着的公式，给显示用；单独一行的公式不管。 */
export function withMarks(parts: RichPart[]): RichPart[] {
  const out = parts.map((part) => ({ ...part }))
  out.forEach((part, i) => {
    if (part.kind !== 'math' || part.display) return
    const [prev, next] = [out[i - 1], out[i + 1]]
    if (next?.kind === 'text') [next.text, part.after] = takeClosing(next.text)
    if (prev?.kind === 'text') [prev.text, part.before] = takeOpening(prev.text)
  })
  return out.filter((part) => part.text)
}

// ── 画公式 ────────────────────────────────────────────────────────────

const ESCAPES: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '{': '&#123;' }
export const escapeHtml = (s: string) => s.replace(/[&<>{]/g, (c) => ESCAPES[c])

/** 除号挨着汉字时两边空一点，`\text{拷贝} / \text{最终版本}` 才不会挤成一团。 */
const WORDY_SLASH = /(\\text\{[^{}]*\p{Script=Han}[^{}]*\}) \/ | \/ (?=\\text\{[^{}]*\p{Script=Han}[^{}]*\})/gu

/**
 * 一个公式的 HTML（正文和组件共用）。汉字要放进 \text{…}，别的写法不标准时也算写错。写错的公式画成一行红字，
 * 带 data-hg-content-error：构建时 config.mts 的内容检查会拦下来，报出是哪一页。公式里的 % 都当百分号，不当 TeX 的注释。
 * before、after 是紧挨着公式的中文标点，和公式排在一块里，不会被换行拆开。
 */
export function renderTex(katex: { renderToString(tex: string, options?: object): string }, tex: string, displayMode: boolean, before = '', after = '') {
  try {
    // 每个公式里都带一份 TeX 原文，给复制用的；页面上用不到，去掉省一点体积。
    const source = tex.replace(/(?<!\\)%/g, '\\%').replace(WORDY_SLASH, (_, left = '') => `${left} \\mathbin{/} `)
    const whole = (before && `\\mathopen{\\text{${before}}}`) + source + (after && `\\mathclose{\\text{${after}}}`)
    return katex.renderToString(whole, { displayMode, throwOnError: true, strict: 'error' }).replace(/<annotation\b.*?<\/annotation>/gs, '')
  } catch (error) {
    return `<span class="hg-math-error" data-hg-content-error>公式写错了：$${escapeHtml(tex)}$（${escapeHtml((error as Error).message)}）</span>`
  }
}

/** 算出来的数写进公式：`-∞` → `-\infty`，`1.2e+04` → `1.2 \times 10^{4}`，`nan` → `\text{nan}`；普通的数不变。 */
export function texNumber(value: number | string) {
  const text = String(value).replace('−', '-')
  const [, mantissa, power] = /^(-?[\d.]+)e([+-]?\d+)$/i.exec(text) ?? []
  if (mantissa) return `${mantissa} \\times 10^{${Number(power)}}`
  return text.replace(/∞|inf(inity)?$/i, '\\infty').replace(/^nan$/i, '\\text{nan}')
}

// ── 公式的纯文字写法 ──────────────────────────────────────────────────

/** TeX 命令 → 字符；companion/mathml.ts 反过来用。 */
export const SYMBOLS: Record<string, string> = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε', eta: 'η', theta: 'θ', lambda: 'λ', mu: 'μ', pi: 'π',
  sigma: 'σ', tau: 'τ', phi: 'φ', omega: 'ω', Delta: 'Δ', Sigma: 'Σ', Omega: 'Ω',
  times: ' × ', cdot: '·', div: ' ÷ ', pm: ' ± ', le: ' ≤ ', leq: ' ≤ ', ge: ' ≥ ', geq: ' ≥ ', ne: ' ≠ ', neq: ' ≠ ', approx: ' ≈ ',
  ll: ' ≪ ', gg: ' ≫ ', to: ' → ', gets: ' ← ', in: ' ∈ ', mid: ' | ', oplus: ' ⊕ ', bmod: ' mod ', lor: ' ∨ ', land: ' ∧ ',
  infty: '∞', partial: '∂', nabla: '∇', top: 'ᵀ', odot: ' ⊙ ', circ: '∘', prime: '′',
  lceil: '⌈', rceil: '⌉', lfloor: '⌊', rfloor: '⌋', lvert: '|', rvert: '|', lVert: '‖', rVert: '‖', ldots: '…', cdots: '…', dots: '…',
  quad: ' ', qquad: ' ', ',': '', ':': '', ';': ' ', ' ': ' ', '!': '', '{': '{', '}': '}', '%': '%', '#': '#', '&': '&', _: '_', $: '$', '|': '‖',
}
/** 只管排版、没有读音的命令。 */
const SILENT = new Set(['left', 'right', 'bigl', 'bigr', 'Bigl', 'Bigr', 'big', 'Big', 'displaystyle', 'textstyle', 'limits', 'nolimits', 'mathstrut', 'allowbreak'])
/** 带上下限的大符号：上下限写完再空一格，`\sum_i x` 是「Σ_i x」。 */
const BIG: Record<string, string> = { sum: 'Σ', prod: '∏' }
/** 参数原样留下的命令。 */
const WRAP = new Set(['text', 'mathrm', 'mathbf', 'mathit', 'mathsf', 'mathtt', 'texttt', 'operatorname', 'boldsymbol', 'mathbin', 'mathrel', 'textbf', 'underline', 'overline'])
const RAISED: Record<string, string> = {
  0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '+': '⁺', '−': '⁻', 'ᵀ': 'ᵀ', '′': '′', n: 'ⁿ',
}
const LOWERED: Record<string, string> = { 0: '₀', 1: '₁', 2: '₂', 3: '₃', 4: '₄', 5: '₅', 6: '₆', 7: '₇', 8: '₈', 9: '₉' }

/** 只有一个字母、数字或一个函数调用时不用加括号。 */
const bare = (s: string) => /^√?[\p{L}\p{N}.′∞%²³ᵀ]+$/u.test(s) || /^[\p{L}\p{N}]*\([^()]*\)$/u.test(s)
const wrap = (s: string) => (bare(s) ? s : `(${s})`)

/** `\frac{x}{\sqrt{d}}` → `x / √d`。常用的写法都认；不认识的命令留下名字，不会露出反斜杠。 */
export function texToPlain(tex: string): string {
  let i = 0
  const group = (words = false): string => {
    while (tex[i] === ' ') i++
    if (tex[i] === '{') {
      i++
      return run('}', words)
    }
    if (tex[i] === '\\') return command()
    return tex[i] === undefined ? '' : letter(tex[i++])
  }
  const letter = (c: string) => (c === '-' ? '−' : c === "'" ? '′' : c === '*' ? '∗' : c === '~' ? ' ' : c)
  const command = (): string => {
    const name = /^\\([a-zA-Z]+|.)/s.exec(tex.slice(i))?.[1] ?? ''
    i += name.length + 1
    if (/^[a-zA-Z]/.test(name)) while (tex[i] === ' ') i++
    if (name === 'frac' || name === 'tfrac' || name === 'dfrac') {
      const top = group().trim()
      return `${wrap(top)} / ${wrap(group().trim())}`
    }
    if (name === 'sqrt') return `√${wrap(group().trim())}`
    if (WRAP.has(name)) return group(name.startsWith('text'))
    if (BIG[name]) return `${BIG[name]}${scripts()} `
    if (SILENT.has(name)) {
      // \left. 和 \right. 是看不见的括号
      if ((name === 'left' || name === 'right') && tex[i] === '.') i++
      return ''
    }
    return SYMBOLS[name] ?? name
  }
  const script = (table: Record<string, string>, mark: string) => {
    const s = group().trim()
    if (s && [...s].every((c) => table[c])) return [...s].map((c) => table[c]).join('')
    return `${mark}${wrap(s)}`
  }
  /** 紧跟在后面的上标、下标。 */
  const scripts = (): string => {
    let out = ''
    for (;;) {
      let at = i
      while (tex[at] === ' ' || tex.startsWith('\\limits', at)) at += tex[at] === ' ' ? 1 : 7
      if (tex[at] !== '^' && tex[at] !== '_') return out
      i = at + 1
      out += tex[at] === '^' ? script(RAISED, '^') : script(LOWERED, '_')
    }
  }
  /** 公式里的空格不算数，运算符两边自己空一格；\text 里的空格照留（words）。 */
  const run = (end = '', words = false): string => {
    let out = ''
    while (i < tex.length) {
      const c = tex[i]
      if (c === end) {
        i++
        break
      }
      if (c === '\\') out += command()
      else if (c === '{') out += group()
      else if (c === '^') {
        i++
        out += script(RAISED, '^')
      } else if (c === '_') {
        i++
        out += script(LOWERED, '_')
      } else {
        i++
        if (words) out += c
        else if (c === ' ') continue
        else if (/[=<>+/]/.test(c)) out += ` ${c} `
        else if (c === ',') out += end && tex[i] === end && !out ? ',' : ', '
        else out += c === '-' && /[\p{L}\p{N})\]′ⁿᵀ⁰¹²³⁴-⁹₀-₉]\s*$/u.test(out) ? ' − ' : letter(c)
      }
    }
    return out
  }
  return run().replace(/\s+/g, ' ').replace(/([([⌈⌊]) | ([)\]⌉⌋,])/g, '$1$2').trim()
}

/** 整句话的纯文字写法：去掉反引号，公式换成普通字符。 */
export const plainText = (text: string) =>
  richParts(text).map((p) => (p.kind === 'math' ? texToPlain(p.text) : p.text)).join('')

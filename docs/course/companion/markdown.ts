/**
 * 大模型的回答怎么排版：只认陪学用得到的几种写法——段落、列表、代码块、粗体、行内代码、公式、关卡编号。
 * 别的都当普通文字：没有原始 HTML、图片和外部链接，模型编出来的网址点不进去。
 * 正在往外蹦字的时候，写了一半的公式、代码先不显示（steady），免得闪一下源码。
 */

import type { Names } from './page.ts'

export type Inline =
  /** 普通文字、行内代码、公式，交给 RichText 画 */
  | { kind: 'rich'; text: string }
  | { kind: 'strong'; text: string }
  /** 提到一关：点了能过去 */
  | { kind: 'stage'; code: string; text: string }

export type Block =
  | { kind: 'p'; parts: Inline[] }
  | { kind: 'list'; ordered: boolean; items: Inline[][] }
  | { kind: 'code'; lang: string; text: string }

/** `\(x\)`、`\[x\]`、`$ x $` 都写成 `$x$`、`$$x$$`。 */
const dollars = (text: string) => text
  .replace(/\\\(\s*([\s\S]+?)\s*\\\)/g, (_, tex) => `$${tex}$`)
  .replace(/\\\[\s*([\s\S]+?)\s*\\\]/g, (_, tex) => `$$${tex.replace(/\s*\n\s*/g, ' ')}$$`)
  .replace(/(?<![$\\\w])\$[ \t]+([^$\n]+?)[ \t]+\$(?!\$)/g, (_, tex) => `$${tex}$`)

/** 代码和公式原样留着，只在外面的文字里找粗体、关卡编号。 */
const TOKEN = /(`[^`\n]+`|\$\$[^$]+\$\$|\$[^$\n]+\$)|\*\*(.+?)\*\*|(第 ?([1-3]-\d{1,2}) ?关)/g

export function inline(text: string): Inline[] {
  const out: Inline[] = []
  let rich = ''
  const flush = () => {
    if (rich) out.push({ kind: 'rich', text: rich })
    rich = ''
  }
  let at = 0
  for (const m of text.matchAll(TOKEN)) {
    rich += text.slice(at, m.index)
    at = m.index + m[0].length
    if (m[1]) rich += m[1]
    else {
      flush()
      out.push(m[2] !== undefined ? { kind: 'strong', text: m[2] } : { kind: 'stage', code: m[4], text: m[3] })
    }
  }
  rich += text.slice(at)
  flush()
  return out
}

/** 给工具用的编号：s2、f3、k1，前后各带一个空格，或者「第 s2 节」 */
const ID = / ?(?:第 ?)?(?<![A-Za-z\d_.[-])([sfk]\d{1,2})(?![A-Za-z\d_])( ?节)? ?/

function named(text: string, names: Names): string {
  let out = ''
  let rest = text
  for (let m = ID.exec(rest); m; m = ID.exec(rest)) {
    const name = names[m[1]]
    out += rest.slice(0, m.index)
    rest = rest.slice(m.index + m[0].length)
    if (!name) out += m[0]
    // 「f2 那道先猜」：本来就说清楚了，编号去掉就行
    else if (!/^[那这][道个]?「?先猜/.test(rest) || name !== '先猜') {
      out += `「${name}」${m[2] ? '那一节' : ''}`
      // 「k7 每组几个线程」：后面紧跟着就是名字，不说两遍
      const again = ['「', '“', ''].map((q) => q + name).find((s) => rest.startsWith(s))
      if (again) rest = rest.slice(again.length).replace(/^[」”]/, '')
    }
  }
  return out + rest
}

/** 大模型说漏了嘴，把给工具用的编号写进了回答：读者看不到编号，换成那里的名字。代码和公式里的不动。 */
export function sayNames(text: string, names: Names): string {
  return text.split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$)/).map((part, i) => (i % 2 ? part : named(part, names))).join('')
}

const FENCE = /^\s*```\s*([\w+#-]*)\s*$/
const ITEM = /^\s*(?:([-*•])|(\d+)[.)、])\s+(.*)$/

export function blocks(source: string): Block[] {
  const out: Block[] = []
  let para: string[] = []
  const flush = () => {
    const text = para.join('\n').trim()
    if (text) out.push({ kind: 'p', parts: inline(text) })
    para = []
  }
  const lines = source.replace(/\r/g, '').split('\n')
  for (let i = 0; i < lines.length; i++) {
    const fence = FENCE.exec(lines[i])
    if (fence) {
      flush()
      const code: string[] = []
      while (++i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i])
      out.push({ kind: 'code', lang: fence[1], text: code.join('\n') })
      continue
    }
    const text = dollars(lines[i])
    const item = ITEM.exec(text)
    if (item) {
      flush()
      const ordered = item[2] !== undefined
      const last = out.at(-1)
      const parts = inline(item[3])
      if (last?.kind === 'list' && last.ordered === ordered) last.items.push(parts)
      else out.push({ kind: 'list', ordered, items: [parts] })
    } else if (!text.trim()) {
      flush()
    } else {
      // 标题当成一行粗体，引用去掉前面的 >
      para.push(text.replace(/^\s*#{1,6}\s+(.*)$/, '**$1**').replace(/^\s*>\s?/, ''))
    }
  }
  flush()
  return out
}

/** 往外蹦字时能放心显示到哪里：没写完的公式、行内代码、粗体先扣着；太长了就不等了，多半是单独一个符号。 */
export function steady(text: string): string {
  const start = Math.max(text.lastIndexOf('\n'), 0)
  if ((text.match(/^\s*```/gm)?.length ?? 0) % 2) return text
  const tail = text.slice(start)
  let open = -1
  let mark = ''
  for (let i = 0; i < tail.length; i++) {
    const at = tail.startsWith('$$', i) ? '$$' : tail.startsWith('**', i) ? '**' : /[$`]/.test(tail[i]) ? tail[i] : ''
    if (!at) continue
    if (!mark) [open, mark] = [i, at]
    else if (mark === at) [open, mark] = [-1, '']
    i += at.length - 1
  }
  // 刚蹦出一个 k，后面多半是编号（sayNames），等一下再显示
  return open >= 0 && tail.length - open < 120 ? text.slice(0, start + open) : text.replace(/(?<![A-Za-z\d])[sfk]$/, '')
}

/**
 * 页面上画好的公式 → TeX。页面里只留了 MathML（richText.ts 的 renderTex 去掉了 TeX 原文），
 * 陪学要把公式讲给大模型听，读者选中的公式也要能原样引用，所以从 MathML 反推回来。
 */

import { SYMBOLS } from '../richText.ts'

/** 用得到的那部分 DOM：单测可以传普通对象。 */
export interface XmlNode {
  nodeName: string
  textContent: string | null
  childNodes: ArrayLike<XmlNode>
}

/** 字符 → TeX：richText.ts 那张表反过来，再补上 KaTeX 画公式时换过的字符（乘点、求和号、减号、ε 和 φ 的两种写法等）。 */
const MARKS: Record<string, string> = {
  ...Object.fromEntries(Object.entries(SYMBOLS).reverse().map(([name, mark]) => [mark.trim(), `\\${name}`])),
  '\u2212': '-', '\u2217': '*', '\u2032': "'", '\u22c5': '\\cdot', '\u22ef': '\\cdots', '\u223c': '\\sim', '\u2223': '\\mid', '\u2225': '\\|',
  '\u2211': '\\sum', '\u220f': '\\prod', '\u22a4': '\\top', '\u03b5': '\\varepsilon', '\u03f5': '\\epsilon', '\u03c6': '\\varphi', '\u03d5': '\\phi',
}

/** 看不见的运算符（函数作用、隐藏的乘号）。 */
const INVISIBLE = /[\u2061-\u2064\u200b]/g

const leaf = (text: string) => [...text.replace(INVISIBLE, '')].map((c) => (MARKS[c] ? (MARKS[c].length > 1 && /[a-z]$/i.test(MARKS[c]) ? `${MARKS[c]} ` : MARKS[c]) : c)).join('')
const group = (tex: string) => (/^(\\[a-zA-Z]+|.)$/s.test(tex.trim()) ? tex.trim() : `{${tex.trim()}}`)

export function mathToTex(node: XmlNode): string {
  const name = node.nodeName.toLowerCase()
  const kids = Array.from(node.childNodes).filter((n) => n.nodeName !== '#text' || n.textContent?.trim())
  const all = () => kids.map(mathToTex).join('')
  const at = (i: number) => (kids[i] ? mathToTex(kids[i]) : '')
  switch (name) {
    case '#text': case 'mn': return leaf(node.textContent ?? '')
    case 'mi': {
      const text = (node.textContent ?? '').replace(INVISIBLE, '')
      return text.length > 1 && /^[a-z]+$/i.test(text) ? `\\mathrm{${text}}` : leaf(text)
    }
    case 'mo': return leaf(node.textContent ?? '')
    case 'mtext': {
      const text = (node.textContent ?? '').replace(/\u00a0/g, ' ')
      return text.trim() ? `\\text{${text}}` : ' '
    }
    case 'mspace': return ' '
    case 'annotation': case 'annotation-xml': case 'mphantom': return ''
    case 'mfrac': return `\\frac{${at(0).trim()}}{${at(1).trim()}}`
    case 'msqrt': return `\\sqrt{${all().trim()}}`
    case 'mroot': return `\\sqrt[${at(1).trim()}]{${at(0).trim()}}`
    case 'msup': case 'mover': return at(1).trim() === "'" ? `${at(0).trim()}'` : `${at(0).trim()}^${group(at(1))}`
    case 'msub': case 'munder': return `${at(0).trim()}_${group(at(1))}`
    case 'msubsup': case 'munderover': return `${at(0).trim()}_${group(at(1))}^${group(at(2))}`
    case 'mtable': return `\\begin{matrix}${kids.map(mathToTex).join(' \\\\ ')}\\end{matrix}`
    case 'mtr': return kids.map(mathToTex).join(' & ')
    default: return all()
  }
}

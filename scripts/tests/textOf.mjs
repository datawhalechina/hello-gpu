import { plainText } from '../../docs/course/richText.ts'

/**
 * 页面上的文字带 `代码` 和 $公式$ 标记（docs/course/richText.ts）。测试比的是内容，先去掉标记：
 * 字符串直接转，数组、对象里的字符串逐个转，别的值原样留下。
 */
export function textOf(value) {
  if (typeof value === 'string') return plainText(value)
  if (Array.isArray(value)) return value.map(textOf)
  if (value && Object.getPrototypeOf(value) === Object.prototype) return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, textOf(v)]))
  return value
}

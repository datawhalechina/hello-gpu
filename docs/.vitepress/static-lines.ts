/**
 * VitePress（2.0.0-alpha.18）给每页另做一份首屏用的精简脚本（*.lean.js）：不会变的内容已经在 HTML 里，就从脚本里去掉。
 * 它用一条只在一行里匹配的正则找 `createStaticVNode("…", 4)`；同一行后面还有别的字符串时，会一直匹配到最后那个，
 * 把中间的内容也去掉。「把 $x$ 排好，一行最多 {{ N }} 个数」这样的段落，页面一接管，公式和后半句就没了。
 * 公式的 HTML 都是不会变的内容，几乎每段都碰得到。
 *
 * 所以在它处理之前，让每个 `createStaticVNode("…", 4)` 后面换一行：不影响程序，正则也过不去。
 */
const STATIC_CALL = /\bcreateStaticVNode\((?:"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'), \d+\)/g

export const breakAfterStatic = (code: string) => code.replace(STATIC_CALL, '$&\n')

export function staticLines() {
  return {
    name: 'hello-gpu:static-lines',
    renderChunk: {
      order: 'pre' as const,
      handler: (code: string) => (code.includes('createStaticVNode(') ? breakAfterStatic(code) : null),
    },
  }
}

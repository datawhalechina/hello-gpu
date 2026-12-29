/**
 * 读者用自己的 API Key 从浏览器直接调大模型时，两处共用的小工具：1-14 的「大模型当 Agent」（agent/llm.ts）和陪学的小核（companion/）。
 * 检查读者填的地址和 Key，把服务商的报错整理成能给读者看的话，给人看之前先抹掉 Key。
 */

/** 原话最多留多少字，太长的页面上放不下 */
const MAX_RAW_CHARS = 2000

/** 本机的地址（localhost、127.x.x.x、[::1]）：只有它们可以用 http://（本地代理、本地模型）。 */
export function isLoopback(url: URL): boolean {
  const host = url.hostname
  return host === 'localhost' || host.endsWith('.localhost') || host === '[::1]' || /^127(\.\d{1,3}){3}$/.test(host)
}

export function checkBase(baseUrl: string, key: string): { url: URL | null; message: string } {
  const text = baseUrl.trim()
  if (!text) return { url: null, message: '还没填地址（base URL）：照服务商的文档填。' }
  if (key && text.includes(key)) return { url: null, message: '地址里出现了 Key：Key 只填在下面的 Key 框里，地址会出现在浏览器的网络记录里。' }
  let url: URL
  try {
    url = new URL(text)
  } catch {
    return { url: null, message: '地址要写成完整的网址，以 https:// 开头。' }
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') return { url: null, message: '地址要以 https:// 开头。' }
  if (url.protocol === 'http:' && !isLoopback(url)) {
    return { url: null, message: '只有本机的地址（localhost、127.0.0.1）可以用 http://；别的地址要用 https://，不然 Key 会不加密地经过网络。' }
  }
  if (url.username || url.password) return { url: null, message: '地址里不要写用户名和密码。' }
  if (text.includes('?') || text.includes('#')) return { url: null, message: '地址不要带 ? 或 # 后面的部分。' }
  return { url, message: '' }
}

/** Key 的问题写成一句话；没问题是空字符串。 */
export function checkKey(key: string): string {
  if (!key) return '还没填 Key：本站不提供 Key，要用你自己在服务商那里申请的。'
  if (/^bearer\s/i.test(key)) return 'Key 前面不用写 Bearer，只填 Key 本身。'
  if (!/^[\x21-\x7e]+$/.test(key)) return 'Key 里有空格、换行或者中文字符，多半是复制时多带了东西：重新复制一次。'
  return ''
}

/**
 * 给读者看的原文：先抹掉 Key（整段 Key、服务商回显的半截 Key，例如 sk-abc*****wxyz、****wxyz，还有 sk- 开头的长串），
 * 再截到 max 个字。
 */
export function shown(text: string, key: string, max = MAX_RAW_CHARS): string {
  let out = text
  const k = key.trim()
  if (k.length >= 4) out = out.split(k).join('***')
  // 半截 Key 里的点只算夹在字母数字中间的，句末的句号留着
  out = out.replace(/[\w-]*(?:\.[\w-]+)*\*{3,}[\w-]*(?:\.[\w-]+)*/g, '***').replace(/\bsk-[\w-]{8,}/g, 'sk-***')
  return out.length > max ? `${out.slice(0, max)}……` : out
}

/** 服务商报错里的那句话：各家的 JSON 不一样（error.message、message、detail、数组……），找不到就用原文。 */
export function providerMessage(body: string): string {
  const find = (v: unknown, depth: number): string | null => {
    if (depth > 4 || v === null || v === undefined) return null
    if (typeof v === 'string') return v
    if (Array.isArray(v)) return v.length ? find(v[0], depth + 1) : null
    if (typeof v === 'object') {
      const o = v as Record<string, unknown>
      for (const k of ['message', 'detail', 'error', 'msg', 'response']) {
        const m = Object.hasOwn(o, k) ? find(o[k], depth + 1) : null
        if (m) return m
      }
    }
    return null
  }
  const t = body.trim()
  try {
    return find(JSON.parse(t), 0) ?? t
  } catch {
    return t
  }
}

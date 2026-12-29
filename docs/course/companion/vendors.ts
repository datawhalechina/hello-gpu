/**
 * 陪学能接哪些大模型：读者用自己的 Key，浏览器直接请求厂商，不经过中转。
 *
 * 只列能从网页直接调的。2026-12-27 用一个不相干的来源（https://example.com）和假 Key 逐家试过聊天和 /models 两个接口：
 * 预检、报错都带允许跨域的响应头，浏览器读得到。例外写在 quiet、list 里。
 * 智谱和 Z.ai：文档里最常见的那个聊天接口（/api/paas/v4）网页调不了，新出的 Responses 接口（/api/v1）可以，走它。
 *   2026-12-28 各试了 14 次预检：老接口智谱一次都不放行，Z.ai 只放行 2 次；新接口两家次次放行。
 * NVIDIA NIM 的聊天接口不回允许跨域的响应头，网页调不了，没有列；要用它上面的模型，可以走聚合平台（OpenRouter、硅基流动）。
 * 这里不写模型名：模型换得快，填好 Key 以后从厂商的 /models 现取。
 * 名单里没有的，读者自己加一家（CustomVendor）：名字、地址、协议。
 */

/** 协议：请求发到哪个路径、消息怎么写。绝大多数厂商和网关都认第一种。 */
export type Wire = 'openai' | 'responses' | 'anthropic' | 'gemini'

export interface WireSpec {
  id: Wire
  name: string
  /** 聊天的请求发到地址后面的哪里 */
  path: string
  /** 地址里一般带的版本号，读者没写就补上 */
  version: string
}

export const WIRES: readonly WireSpec[] = [
  { id: 'openai', name: 'OpenAI 兼容', path: '/chat/completions', version: '/v1' },
  { id: 'responses', name: 'Responses', path: '/responses', version: '/v1' },
  { id: 'anthropic', name: 'Claude', path: '/messages', version: '/v1' },
  { id: 'gemini', name: 'Gemini', path: '/models/{模型}:streamGenerateContent', version: '/v1beta' },
]

export const wireOf = (id: unknown): Wire => WIRES.find((w) => w.id === id)?.id ?? 'openai'

export interface Vendor {
  id: string
  name: string
  /** 平台名和模型名不一样时补一句，例如通义千问在阿里云百炼上开通 */
  by?: string
  wire: Wire
  baseUrl: string
  /** 去哪里申请 Key */
  keyUrl: string
  group: 'cn' | 'intl'
  /** 常用的几家直接摆出来，别的收在「更多」里 */
  common?: boolean
  /** Key 不对时，聊天接口的回复浏览器读不到，只能看到「请求失败」 */
  quiet?: boolean
  /** /models：ok 能用，也会查 Key；open 谁都能读，查不出 Key 对不对；no 网页读不到，要手填模型名 */
  list: 'ok' | 'open' | 'no'
  /** 模型列表在哪几个地址后面找，前面的先试；不写就是 baseUrl */
  lists?: readonly string[]
  /** 不是哪种 Key 都行的，在 Key 框里先说一句 */
  keyHint?: string
  /** 智谱家的：写法和 OpenAI 的有几处不一样（glm.ts 补平），而且只有 baseUrl 这个地址网页能调 */
  glm?: true
}

/** 智谱规定编程套餐（GLM Coding Plan）只能在它列出的编程工具里用，拿来接别的会限流，多次会封号：docs.bigmodel.cn 的「使用须知」「适用工具」。 */
const GLM_KEY = '标准 API Key，编程套餐的不能用'

export const VENDORS: readonly Vendor[] = [
  { id: 'deepseek', name: 'DeepSeek', wire: 'openai', baseUrl: 'https://api.deepseek.com', keyUrl: 'https://platform.deepseek.com/api_keys', group: 'cn', common: true, list: 'ok' },
  { id: 'qwen', name: '通义千问', by: '阿里云百炼', wire: 'openai', baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1', keyUrl: 'https://bailian.console.aliyun.com/', group: 'cn', common: true, list: 'ok' },
  { id: 'kimi', name: 'Kimi', by: '月之暗面', wire: 'openai', baseUrl: 'https://api.moonshot.cn/v1', keyUrl: 'https://platform.moonshot.cn/console/api-keys', group: 'cn', common: true, list: 'ok' },
  { id: 'glm', name: '智谱 GLM', wire: 'responses', baseUrl: 'https://open.bigmodel.cn/api/v1', keyUrl: 'https://bigmodel.cn/usercenter/proj-mgmt/apikeys', group: 'cn', common: true, list: 'ok', lists: ['https://open.bigmodel.cn/api/v1', 'https://open.bigmodel.cn/api/paas/v4'], keyHint: GLM_KEY, glm: true },
  { id: 'doubao', name: '豆包', by: '火山方舟', wire: 'openai', baseUrl: 'https://ark.cn-beijing.volces.com/api/v3', keyUrl: 'https://console.volcengine.com/ark', group: 'cn', common: true, quiet: true, list: 'no' },
  { id: 'siliconflow', name: '硅基流动', wire: 'openai', baseUrl: 'https://api.siliconflow.cn/v1', keyUrl: 'https://cloud.siliconflow.cn/account/ak', group: 'cn', common: true, list: 'ok' },
  { id: 'claude', name: 'Claude', by: 'Anthropic', wire: 'anthropic', baseUrl: 'https://api.anthropic.com/v1', keyUrl: 'https://platform.claude.com/settings/keys', group: 'intl', common: true, list: 'ok' },
  { id: 'gemini', name: 'Gemini', by: 'Google', wire: 'openai', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', keyUrl: 'https://aistudio.google.com/apikey', group: 'intl', common: true, list: 'ok' },
  { id: 'openai', name: 'OpenAI', wire: 'openai', baseUrl: 'https://api.openai.com/v1', keyUrl: 'https://platform.openai.com/api-keys', group: 'intl', common: true, quiet: true, list: 'ok' },
  { id: 'minimax', name: 'MiniMax', wire: 'openai', baseUrl: 'https://api.minimaxi.com/v1', keyUrl: 'https://platform.minimax.cn/console/keys', group: 'cn', list: 'ok' },
  { id: 'stepfun', name: '阶跃星辰', wire: 'openai', baseUrl: 'https://api.stepfun.com/v1', keyUrl: 'https://platform.stepfun.com/interface-key', group: 'cn', list: 'ok' },
  { id: 'qianfan', name: '百度千帆', wire: 'openai', baseUrl: 'https://qianfan.baidubce.com/v2', keyUrl: 'https://console.bce.baidu.com/iam/#/iam/apikey/list', group: 'cn', list: 'ok' },
  { id: 'mimo', name: '小米 MiMo', wire: 'openai', baseUrl: 'https://api.xiaomimimo.com/v1', keyUrl: 'https://platform.xiaomimimo.com/', group: 'cn', list: 'ok' },
  { id: 'modelscope', name: '魔搭 ModelScope', wire: 'openai', baseUrl: 'https://api-inference.modelscope.cn/v1', keyUrl: 'https://modelscope.cn/my/myaccesstoken', group: 'cn', list: 'open' },
  { id: 'openrouter', name: 'OpenRouter', wire: 'openai', baseUrl: 'https://openrouter.ai/api/v1', keyUrl: 'https://openrouter.ai/settings/keys', group: 'intl', list: 'open' },
  { id: 'zai', name: 'Z.ai', by: '智谱国际版', wire: 'responses', baseUrl: 'https://api.z.ai/api/v1', keyUrl: 'https://z.ai/manage-apikey/apikey-list', group: 'intl', list: 'ok', lists: ['https://api.z.ai/api/v1', 'https://api.z.ai/api/paas/v4'], keyHint: GLM_KEY, glm: true },
  { id: 'xai', name: 'Grok', by: 'xAI', wire: 'openai', baseUrl: 'https://api.x.ai/v1', keyUrl: 'https://console.x.ai/', group: 'intl', list: 'ok' },
  { id: 'groq', name: 'Groq', wire: 'openai', baseUrl: 'https://api.groq.com/openai/v1', keyUrl: 'https://console.groq.com/keys', group: 'intl', list: 'ok' },
  { id: 'mistral', name: 'Mistral', wire: 'openai', baseUrl: 'https://api.mistral.ai/v1', keyUrl: 'https://console.mistral.ai/api-keys', group: 'intl', list: 'ok' },
  { id: 'together', name: 'Together', wire: 'openai', baseUrl: 'https://api.together.xyz/v1', keyUrl: 'https://api.together.ai/settings/api-keys', group: 'intl', list: 'ok' },
  { id: 'fireworks', name: 'Fireworks', wire: 'openai', baseUrl: 'https://api.fireworks.ai/inference/v1', keyUrl: 'https://app.fireworks.ai/settings/users/api-keys', group: 'intl', list: 'ok' },
  { id: 'cerebras', name: 'Cerebras', wire: 'openai', baseUrl: 'https://api.cerebras.ai/v1', keyUrl: 'https://cloud.cerebras.ai/', group: 'intl', quiet: true, list: 'ok' },
]

export const vendorOf = (id: string): Vendor | undefined => VENDORS.find((v) => v.id === id)

/** 自己填的是智谱家的地址：照它的文档填，多半是网页调不了的那个，换成名单里的这一家。 */
export function glmAt(typed: string): Vendor | undefined {
  try {
    const { host } = new URL(typed.trim())
    return VENDORS.find((v) => v.glm && new URL(v.baseUrl).host === host)
  } catch {
    return undefined
  }
}

/** 读者自己加的一家：公司的网关、中转站、本机的代理。 */
export interface CustomVendor {
  id: string
  name: string
  wire: Wire
  baseUrl: string
}

/** 自己填的地址，去掉首尾空格、结尾的斜杠，和从文档里连着复制来的接口路径。 */
export const trimBase = (typed: string) => typed.trim().replace(/\/+$/, '').replace(/\/(chat\/completions|responses|messages|models(\/[^/]*)?)$/, '').replace(/\/+$/, '')

/**
 * 自己填的地址可能指哪里，先试前面的。路径里没有版本号的，多半是漏写了：先试补上的，再试原样的。
 * 只看路径：域名里的 v2 不算。
 */
export function basesOf(typed: string, wire: Wire): string[] {
  const base = trimBase(typed)
  let path = ''
  try {
    path = new URL(base).pathname
  } catch {
    return [base]
  }
  if (/\/v\d[\w.]*(\/|$)/.test(path)) return [base]
  return [`${base}${WIRES.find((w) => w.id === wire)!.version}`, base]
}

/** 名字里带这些词的不是聊天模型，不列出来。 */
const NOT_CHAT = /embed|rerank|bge-|bce-|tts|asr|whisper|speech|audio|voice|transcri|translat|moderation|image|dall-|imagen|flux|diffusion|kolors|sora|veo|video|wan\d|wanx|paraformer|sambert|realtime|-ocr|aqa|clip|robotics|computer-use|:batch$/i

interface ModelRow {
  id?: unknown
  /** Gemini 自己的接口：名字在这里，会做什么写在 supportedGenerationMethods */
  name?: unknown
  supportedGenerationMethods?: unknown
  created?: unknown
  created_at?: unknown
  type?: unknown
  supports_chat?: unknown
  supports_tools?: unknown
  supported_parameters?: unknown
  capabilities?: { completion_chat?: unknown; function_calling?: unknown } | null
}

/** 有的厂商写明了模型会不会聊天、会不会用工具（OpenRouter 的 supported_parameters 等），写了不会的不列；没写的都列。 */
function fits(row: ModelRow): boolean {
  if (typeof row.type === 'string' && /image|embed|moderation|rerank|audio|video|transcri/i.test(row.type)) return false
  if (row.supports_chat === false || row.supports_tools === false) return false
  if (row.capabilities?.completion_chat === false || row.capabilities?.function_calling === false) return false
  if (Array.isArray(row.supportedGenerationMethods) && !row.supportedGenerationMethods.includes('generateContent')) return false
  return !Array.isArray(row.supported_parameters) || row.supported_parameters.includes('tools')
}

/** Gemini 的名字前面多一段 models/ */
const idOf = (row: ModelRow) => (typeof row.id === 'string' ? row.id : typeof row.name === 'string' ? row.name : '').replace(/^models\//, '')
const timeOf = (row: ModelRow) => (typeof row.created === 'number' ? row.created : typeof row.created_at === 'string' ? Date.parse(row.created_at) / 1000 : 0) || 0

/**
 * /models 的回复 → 能聊天的模型名，新的在前（厂商给了时间才排）。
 * 名单一般放在 data 里；Together 直接回一个数组，Gemini 自己的接口放在 models 里。
 * 一个像聊天模型的都没有时原样全列：自己搭的网关，模型想叫什么都行。
 */
export function chatModels(json: unknown): string[] {
  const body = json as { data?: unknown; models?: unknown } | null
  const list = Array.isArray(json) ? json : body?.data ?? body?.models
  if (!Array.isArray(list)) return []
  const rows = (list as (ModelRow | null)[]).filter((row): row is ModelRow => !!row && !!idOf(row)).sort((a, b) => timeOf(b) - timeOf(a))
  const chat = rows.filter((row) => fits(row) && !NOT_CHAT.test(idOf(row)))
  return [...new Set((chat.length ? chat : rows).map(idOf))]
}

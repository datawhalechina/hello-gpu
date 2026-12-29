/**
 * 问大模型：发请求、收流式回复、按它的要求用页面上的工具，出错了写成「现象 + 原因 + 怎么改」。
 *
 * 真正和厂商打交道的是 Vercel AI SDK（engine.ts，用到时才下载）；这里把它的事件收成陪学用得到的几种（AskEvent）。
 * - Key 只在请求头里。请求不带 cookie、不带来源页面，多余的请求头（例如 user-agent）去掉，免得厂商的跨域检查不让过。
 * - 模型不会用工具、接口不认 stream_options 时，自动去掉再问一次。
 * - 有的厂商出了错也回 200（智谱：{"code":401,"msg":…}），照它写的错误码算。
 * - 还没开口就断了网，自己再试一次，不行才告诉读者。
 */
import type { ModelMessage } from 'ai'
import { isLoopback, providerMessage, shown } from '../llmShared.ts'
import type { CompanionSettings } from './settings.ts'
import { chatModels, vendorOf, type Wire } from './vendors.ts'

export type { ModelMessage }

/** 给大模型用的一个工具；run 返回一句话，告诉它做成了什么、页面上看到了什么。 */
export interface ToolSpec {
  name: string
  description: string
  /** JSON Schema */
  parameters: Record<string, unknown>
  run(args: Record<string, unknown>, callId: string): Promise<string>
}

export interface Problem {
  /** 设置里能改的（Key、地址、模型）给一个「去设置」的按钮 */
  where: 'settings' | 'later'
  symptom: string
  cause: string
  fix: string
  /** 厂商或浏览器的原话，Key 已经抹掉 */
  raw: string
}

export type AskEvent =
  /** 还没开口，在想 */
  | { type: 'thinking' }
  | { type: 'text'; text: string }
  /** 要用工具了；run 会等到这个事件被处理过才开始 */
  | { type: 'tool'; id: string; name: string; args: Record<string, unknown> }
  /** 这个模型不会用工具，改成只聊天 */
  | { type: 'no-tools' }
  | { type: 'usage'; input: number; output: number; cached: number }
  | { type: 'problem'; problem: Problem }
  /** 说完了；messages 是这一轮新增的对话，接在历史后面 */
  | { type: 'end'; messages: ModelMessage[]; cut: boolean }

export interface AskOptions {
  settings: CompanionSettings
  instructions: string
  messages: ModelMessage[]
  tools: ToolSpec[]
  signal: AbortSignal
  /** 一轮最多请求几次：用一次工具就要再请求一次 */
  maxSteps?: number
  fetch?: typeof fetch
}

export const MAX_STEPS = 7

// ── 请求 ─────────────────────────────────────────────────────────────────

const KEEP_HEADERS = ['content-type', 'accept', 'authorization', 'x-api-key', 'x-goog-api-key', 'anthropic-version', 'anthropic-beta', 'anthropic-dangerous-direct-browser-access']

/** Claude 的接口要这个头才允许网页直接调（官方 SDK 的 dangerouslyAllowBrowser 加的就是它）。 */
const CLAUDE_HEADERS = { 'anthropic-dangerous-direct-browser-access': 'true' }

/** 回的是 200，里面写的却是出错了：真正的状态码；没出错是 0。 */
function hiddenError(body: string): number {
  try {
    const { success, error, code } = JSON.parse(body) as { success?: unknown; error?: { code?: unknown } | string | null; code?: unknown }
    if (success !== false && !error) return 0
    const status = Number((typeof error === 'object' && error?.code) || code)
    if (status >= 400 && status < 600) return status
    // 智谱自己的错误码：10xx 是 Key 不对，1301 是内容不合适，后面的 13xx 都是超了限额
    return status >= 1000 && status < 1100 ? 401 : status > 1301 && status < 1400 ? 429 : 400
  } catch {
    return 0
  }
}

function careful(send: typeof fetch): typeof fetch {
  return async (input, init) => {
    const from = new Headers(init?.headers)
    const headers: Record<string, string> = {}
    for (const name of KEEP_HEADERS) {
      const value = from.get(name)
      if (value) headers[name] = value
    }
    const url = new URL(String(input instanceof Request ? input.url : input))
    const local = url.protocol === 'http:' && isLoopback(url) ? { targetAddressSpace: 'loopback' } : {}
    const response = await send(url.href, { ...init, headers, credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store', ...local } as RequestInit)
    if (!response.ok || !response.headers.get('content-type')?.includes('json')) return response
    const body = await response.text()
    return new Response(body, { status: hiddenError(body) || response.status, headers: { 'content-type': 'application/json' } })
  }
}

/** 各协议的模型列表怎么要：Key 放在哪个请求头，一次多要几个。 */
const LISTING: Record<Wire, { headers: (key: string) => Record<string, string>; query: string }> = {
  openai: { headers: (key) => ({ authorization: `Bearer ${key}` }), query: '' },
  responses: { headers: (key) => ({ authorization: `Bearer ${key}` }), query: '' },
  anthropic: { headers: (key) => ({ 'x-api-key': key, 'anthropic-version': '2023-06-01', ...CLAUDE_HEADERS }), query: '?limit=200' },
  gemini: { headers: (key) => ({ 'x-goog-api-key': key }), query: '?pageSize=200' },
}

/** baseUrl：哪个地址给出的列表；models 空着表示这个接口没有列表。 */
export type ModelList = { ok: true; models: string[]; baseUrl: string }
  /** status：401 就是 Key 不对，不管厂商原来回的是几；0 是没连上 */
  | { ok: false; status: number; problem: Problem }

/** 问厂商有哪些模型，顺便查一下 Key 对不对。 */
async function listAt(s: CompanionSettings, signal?: AbortSignal, send: typeof fetch = fetch): Promise<ModelList> {
  const { headers, query } = LISTING[s.wire]
  try {
    const timeout = AbortSignal.timeout(30_000)
    const response = await careful(send)(`${s.baseUrl}/models${query}`, { headers: headers(s.key), signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
    const body = await response.text()
    if (!response.ok) return { ok: false, status: wrongKey(response.status, body) ? 401 : response.status, problem: httpProblem(response.status, body, s) }
    try {
      return { ok: true, models: chatModels(JSON.parse(body)), baseUrl: s.baseUrl }
    } catch {
      // 回了一个网页：这个地址不是接口，或者接口没有列表
      return { ok: true, models: [], baseUrl: s.baseUrl }
    }
  } catch (error) {
    return { ok: false, status: 0, problem: networkProblem(error, s) }
  }
}

/** bases：自己填的地址可能指哪里（basesOf），一个个试，拿到列表的算数；都没有就报第一个的结果。 */
export async function listModels(s: CompanionSettings, signal?: AbortSignal, send: typeof fetch = fetch, bases: readonly string[] = [s.baseUrl]): Promise<ModelList> {
  let first: ModelList | undefined
  for (const baseUrl of bases) {
    const result = await listAt({ ...s, baseUrl }, signal, send)
    // 说 Key 不对，也说明地址找对了
    if (result.ok ? result.models.length : [401, 403].includes(result.status)) return result
    first ??= result
    if (signal?.aborted) break
  }
  return first!
}

// ── 出了问题 ─────────────────────────────────────────────────────────────

const nameOf = (s: CompanionSettings) => vendorOf(s.vendor)?.name ?? (s.name || '这个接口')

/** 厂商名有中有英：中文和英文挨着时空一格。 */
const spaced = (text: string) => text.replace(/\p{Script=Han}(?=[a-z\d])|[a-z\d](?=\p{Script=Han})/giu, '$& ')
const tidy = (p: Problem): Problem => ({ ...p, symptom: spaced(p.symptom), cause: spaced(p.cause), fix: spaced(p.fix) })

export const httpProblem = (status: number, body: string, s: CompanionSettings): Problem => tidy(httpReason(status, body, s))
export const networkProblem = (error: unknown, s: CompanionSettings): Problem => tidy(networkReason(error, s))

/** Gemini、xAI 遇到错的 Key 回 400，靠原话认。403 不算：可能只是这个 Key 不许看名单。 */
function wrongKey(status: number, body: string): boolean {
  const said = providerMessage(body)
  return status === 401 || (/api.?key/i.test(said) && /valid|incorrect|wrong|expired/i.test(said))
}

function httpReason(status: number, body: string, s: CompanionSettings): Problem {
  const said = shown(providerMessage(body), s.key, 300)
  const raw = `HTTP ${status}${said ? `：${said}` : ''}`
  const name = nameOf(s)
  if (status === 403 || wrongKey(status, body)) {
    return { where: 'settings', raw, symptom: `${name}不认这个 Key。`, cause: '抄漏了、过期了，或者这个 Key 没开通这个模型。', fix: '到控制台核对一下，重新粘贴一次。' }
  }
  if (status === 402 || /insufficient.{0,10}(balance|quota|credit)|余额|欠费/i.test(said)) {
    return { where: 'later', raw, symptom: '账户里的余额或者额度不够了。', cause: '这个 Key 的额度用完了。', fix: `到${name}的控制台看看余额。` }
  }
  if (/(编程|订阅)套餐|coding plan/i.test(said)) {
    return { where: 'settings', raw, symptom: '这个 Key 是编程套餐的，这里用不了。', cause: `${name}规定它只能在指定的编程工具里用。`, fix: '到控制台新建一个标准 API Key。' }
  }
  if (status === 429) {
    return { where: 'later', raw, symptom: '问得太快，或者额度用完了。', cause: `${name}限制了一段时间里能问多少次。`, fix: '等一会儿再问；总是这样就去控制台看看额度。' }
  }
  if (/context.{0,20}(length|window|limit)|too (long|many tokens)|maximum.{0,20}tokens/i.test(said)) {
    return { where: 'later', raw, symptom: '聊得太长，这个模型一次读不下了。', cause: '每问一次，这一页的内容和前面聊过的都要一起发。', fix: '点「新对话」重新开始，或者换一个能读更长的模型。' }
  }
  if (status === 404 || /模型不存在|model.{0,60}(not found|not exist)/i.test(said)) {
    return vendorOf(s.vendor)
      ? { where: 'settings', raw, symptom: `${name}说找不到这个模型。`, cause: '模型名不对，或者这个 Key 用不了它。', fix: '在设置里换一个模型。' }
      : { where: 'settings', raw, symptom: `${name}说没有这个接口或者模型。`, cause: '地址、协议、模型名有一个对不上。', fix: '在设置里核对这三样。' }
  }
  if (status >= 500) {
    return { where: 'later', raw, symptom: `${name}那边出错了。`, cause: '厂商暂时不可用，或者太忙。', fix: '等一会儿再问一次。' }
  }
  return { where: 'settings', raw, symptom: `${name}说这次请求有问题（HTTP ${status}）。`, cause: '多半是这个模型不支持这样用。下面是厂商的原话。', fix: '换一个模型试试。' }
}

function networkReason(error: unknown, s: CompanionSettings): Problem {
  const vendor = vendorOf(s.vendor)
  const raw = shown(String((error as Error)?.message ?? error), s.key, 300)
  if ((error as Error)?.name === 'TimeoutError') {
    return { where: 'later', raw, symptom: '等了很久没有回音，先停下了。', cause: '厂商太忙，或者这个模型想得太久。', fix: '再问一次；总是这样就换一个回得快的模型。' }
  }
  const cause = !vendor ? '地址写错了、网络不通，或者这个接口不允许网页直接调用（浏览器的跨域限制）。'
    : vendor.quiet ? `Key 不对时，${vendor.name}的回复网页读不到，看起来和断网一样；也可能是网络不通。`
      : '网络不通，或者被浏览器插件、公司网络拦住了。'
  const fix = !vendor ? '先核对地址；地址没错，就要请管这个接口的人允许网页跨域调用（CORS）。' : vendor.quiet ? '先核对 Key，再看看网络。' : '看看网络，再试一次。'
  return { where: 'settings', raw, symptom: `没连上${nameOf(s)}。`, cause, fix }
}

function problemOf(error: unknown, s: CompanionSettings): Problem {
  const e = error as { lastError?: unknown; statusCode?: number; responseBody?: string; message?: string; cause?: unknown; name?: string } | null
  if (e?.lastError) return problemOf(e.lastError, s)
  if (typeof e?.statusCode === 'number') return httpProblem(e.statusCode, e.responseBody || e.message || '', s)
  if (e?.name === 'AI_APICallError' || e instanceof TypeError || e?.name === 'TimeoutError') return networkProblem(e.cause ?? e, s)
  // 有的厂商先回 200，再在流里报错：错误可能是一个对象，也可能是一句话
  const said = typeof error === 'string' ? error : e?.message ?? JSON.stringify(error)
  return httpProblem(/overload|busy|繁忙/i.test(said) ? 503 : 400, said, s)
}

/** 先把这种协议要用的包下载下来。 */
export async function prepare(wire: Wire) {
  await Promise.all([import('./engine.ts'), wire === 'anthropic' ? import('./engineClaude.ts') : wire === 'gemini' ? import('./engineGemini.ts') : wire === 'responses' ? import('./engineOpenai.ts') : null])
}

// ── 问一轮 ───────────────────────────────────────────────────────────────

/** 有的模型把思考过程写在正文开头的 <think>…</think> 里：不给读者看。 */
export function thinkFilter() {
  let held = ''
  let state: 'start' | 'inside' | 'open' = 'start'
  return (chunk: string): string => {
    if (state === 'open') return chunk
    held += chunk
    if (state === 'start') {
      const t = held.trimStart()
      if ('<think>'.startsWith(t.slice(0, 7)) && t.length < 7) return ''
      if (!t.startsWith('<think>')) {
        state = 'open'
        return held
      }
      state = 'inside'
    }
    const end = held.indexOf('</think>')
    if (end < 0) return ''
    state = 'open'
    return held.slice(end + 8).trimStart()
  }
}

type Attempt = AskOptions & { withTools: boolean; withUsage: boolean; again: boolean }

async function* attempt(o: Attempt): AsyncGenerator<AskEvent & { retry?: 'tools' | 'usage' | 'network' }> {
  const { settings: s, signal } = o
  const engine = await import('./engine.ts')
  const access = { baseURL: s.baseUrl, apiKey: s.key, fetch: careful(o.fetch ?? fetch) }
  const responses = s.wire === 'responses' ? await import('./engineOpenai.ts') : null
  const model = s.wire === 'anthropic' ? (await import('./engineClaude.ts')).createAnthropic({ ...access, headers: CLAUDE_HEADERS })(s.model)
    : s.wire === 'gemini' ? (await import('./engineGemini.ts')).createGoogle(access)(s.model)
      : responses ? responses.createOpenAI(vendorOf(s.vendor)?.glm ? { ...access, fetch: responses.glmFetch(access.fetch) } : access).responses(s.model)
        : engine.createOpenAICompatible({ ...access, name: s.vendor, includeUsage: o.withUsage })(s.model)

  // 工具由 AI SDK 调用，和这里读事件是两条线：等读者面前已经画出「在用什么工具」，再真的动手，先后才不会乱
  const ready = new Map<string, () => void>()
  const waitFor = (id: string) => new Promise<void>((resolve) => ready.set(id, resolve))
  const waits = new Map<string, Promise<void>>()
  const gate = (id: string) => waits.get(id) ?? waits.set(id, waitFor(id)).get(id)!
  const maxSteps = o.maxSteps ?? MAX_STEPS
  const tools = Object.fromEntries((o.withTools ? o.tools : []).map((spec) => [spec.name, engine.tool({
    description: spec.description,
    inputSchema: engine.jsonSchema<Record<string, unknown>>(spec.parameters),
    execute: async (args, { toolCallId }) => {
      await gate(toolCallId)
      return spec.run(args ?? {}, toolCallId)
    },
  })]))

  const messages: ModelMessage[] = []
  let spoke = false
  let cut = false
  const result = engine.streamText({
    model,
    // 开头这一大段（怎么陪学、这一页的正文）每次都一样。Claude 要标出来才按缓存价算，别家自动缓存
    instructions: s.wire === 'anthropic'
      ? { role: 'system', content: o.instructions, providerOptions: { anthropic: { cacheControl: { type: 'ephemeral' } } } }
      : o.instructions,
    messages: o.messages,
    tools,
    toolCallConcurrency: 1,
    // Claude 必须写输出上限，SDK 默认写到 128000；陪学几句话用不了那么多（想的过程也算在里面，留够）
    maxOutputTokens: s.wire === 'anthropic' ? 16_000 : undefined,
    // Responses 默认把对话存在 OpenAI 那边，这里不让它存；要接着想的内容由 SDK 加密带着走
    providerOptions: s.wire === 'responses' ? { openai: { store: false } } : undefined,
    stopWhen: engine.isStepCount(maxSteps),
    // 最后一次不许再用工具，留给它把话说完
    prepareStep: ({ stepNumber }) => (o.withTools && stepNumber === maxSteps - 1 ? { toolChoice: 'none' as const } : undefined),
    abortSignal: signal,
    maxRetries: 1,
    timeout: { firstChunkMs: 180_000, chunkMs: 120_000 },
    onError() { /* 默认会把错误连同请求一起打进控制台，这里不要 */ },
    onStepEnd: (step) => { messages.push(...step.response.messages) },
  })

  let think = thinkFilter()
  for await (const part of result.stream) {
    if (part.type === 'start-step') {
      think = thinkFilter()
      yield { type: 'thinking' }
    } else if (part.type === 'text-delta') {
      const text = think(part.text)
      if (text) {
        spoke = true
        yield { type: 'text', text }
      }
    } else if (part.type === 'tool-call') {
      spoke = true
      yield { type: 'tool', id: part.toolCallId, name: part.toolName, args: (part.input ?? {}) as Record<string, unknown> }
      void gate(part.toolCallId)
      ready.get(part.toolCallId)?.()
    } else if (part.type === 'finish') {
      cut = part.finishReason === 'length'
      const u = part.totalUsage
      yield { type: 'usage', input: u.inputTokens ?? 0, output: u.outputTokens ?? 0, cached: u.inputTokenDetails?.cacheReadTokens ?? 0 }
    } else if (part.type === 'error') {
      if (signal.aborted) break
      const problem = problemOf(part.error, s)
      const fixable = !spoke && !/HTTP (401|403|429)/.test(problem.raw)
      const dropped = !problem.raw.startsWith('HTTP ') && (part.error as Error)?.name !== 'TimeoutError'
      const retry = !spoke && !o.again && dropped ? 'network' as const
        : fixable && o.withUsage && /stream_options|include_usage/i.test(problem.raw) ? 'usage' as const
          : fixable && o.withTools && /\btools?\b|tool_|function.?call/i.test(problem.raw) ? 'tools' as const : undefined
      yield { type: 'problem', problem, retry }
      return
    } else if (part.type === 'abort') {
      if (!signal.aborted) yield { type: 'problem', problem: networkProblem(Object.assign(new Error('timeout'), { name: 'TimeoutError' }), s) }
      break
    }
  }
  yield { type: 'end', messages, cut }
}

/** 问一轮：边收边给。读者点了停下（signal）就安静地结束，已经说出来的留着。 */
export async function* ask(o: AskOptions & { withTools?: boolean }): AsyncGenerator<AskEvent> {
  let withTools = o.withTools ?? true
  let withUsage = true
  let again = false
  for (;;) {
    let retry: 'tools' | 'usage' | 'network' | undefined
    try {
      for await (const event of attempt({ ...o, withTools, withUsage, again })) {
        retry = event.type === 'problem' ? event.retry : undefined
        if (retry) break
        yield event
      }
    } catch (error) {
      if (!o.signal.aborted) yield { type: 'problem', problem: problemOf(error, o.settings) }
      return
    }
    if (!retry) return
    if (retry === 'usage') withUsage = false
    else if (retry === 'network') {
      again = true
      await new Promise((resolve) => setTimeout(resolve, 600))
      if (o.signal.aborted) return
    } else {
      withTools = false
      yield { type: 'no-tools' }
    }
  }
}

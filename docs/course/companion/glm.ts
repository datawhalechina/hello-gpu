/**
 * 智谱（和国际版 Z.ai）的 Responses 接口，跟 OpenAI 的有几处不一样，在请求发出去之前、回复读进来之前补平：
 * - 每条消息要写明 type: "message"，SDK 不写。
 * - 思考强度不写就是最高的 max，陪学等不了那么久：写 low，智谱按 high 算，是还肯思考的里面最低的一档。
 * - 用了工具，前面的思考内容要原样带回去。它的思考是明文，SDK 只会带 OpenAI 那种加密的，所以把明文放在加密内容的位置上带着走，发之前再拆出来。
 * 出处：docs.bigmodel.cn 的「Response API 兼容」「创建 Response」「思考模式」（2026-12-28 查）。
 */

interface Item {
  type?: string
  role?: string
  content?: unknown
  encrypted_content?: string | null
}

/** 发给智谱的请求：SDK 写好的那份，补上它要的。 */
export function toGlm(body: string): string {
  const request = JSON.parse(body) as { input: Item[]; tools?: { strict?: unknown }[] }
  const input = request.input.map((item) => (
    item.type === 'reasoning' ? { type: 'reasoning', content: JSON.parse(item.encrypted_content!) }
      : item.role ? { type: 'message', ...item }
        : item))
  // 工具的 strict 是 OpenAI 自己的开关，智谱的文档里没有
  const tools = request.tools?.map(({ strict, ...tool }) => tool)
  return JSON.stringify({ ...request, input, tools, reasoning: { effort: 'low' } })
}

/** 流里的一行：是一段想完的思考，就把内容放到 SDK 会带着走的位置上。 */
export function keepThought(line: string): string {
  if (!line.startsWith('data:') || !line.includes('"response.output_item.done"')) return line
  try {
    const event = JSON.parse(line.slice(5)) as { item?: Item }
    if (event.item?.type !== 'reasoning' || !event.item.content) return line
    event.item.encrypted_content = JSON.stringify(event.item.content)
    return `data: ${JSON.stringify(event)}`
  } catch {
    return line
  }
}

/** 一行可能分几段到，凑齐了再看。 */
function byLine(each: (line: string) => string) {
  let held = ''
  return new TransformStream<string, string>({
    transform(chunk, out) {
      const lines = (held + chunk).split('\n')
      held = lines.pop()!
      if (lines.length) out.enqueue(lines.map((line) => `${each(line)}\n`).join(''))
    },
    flush(out) {
      if (held) out.enqueue(each(held))
    },
  })
}

export const glmFetch = (send: typeof fetch): typeof fetch => async (input, init) => {
  const response = await send(input, { ...init, body: toGlm(init!.body as string) })
  if (!response.ok || !response.body) return response
  const body = response.body.pipeThrough(new TextDecoderStream()).pipeThrough(byLine(keepThought)).pipeThrough(new TextEncoderStream())
  return new Response(body, { status: response.status, headers: response.headers })
}

import assert from 'node:assert/strict'
import test from 'node:test'
import { byPage, chatName, dropChats, listChats, pack, portable, readChat, trim, unpack, whenText, writeChat } from '../../docs/course/companion/chats.ts'
import { ask, httpProblem, listModels, networkProblem, thinkFilter } from '../../docs/course/companion/client.ts'
import { keepThought, toGlm } from '../../docs/course/companion/glm.ts'
import { blocks, inline, sayNames, steady } from '../../docs/course/companion/markdown.ts'
import { mathToTex } from '../../docs/course/companion/mathml.ts'
import { knobPath, knobTarget } from '../../docs/course/companion/page.ts'
import { challengeText, guessedTask, instructionsFor, RULES, tourTask, userText } from '../../docs/course/companion/prompt.ts'
import { forgetKey, loadKey, loadPrefs, MAX_WEAK, problemsOf, saveKey, savePrefs, settingsFrom } from '../../docs/course/companion/settings.ts'
import { companionTools, searchCourse, stageOf } from '../../docs/course/companion/tools.ts'
import { canKeep, keepKey, recallKey, seal, unseal } from '../../docs/course/companion/vault.ts'
import { basesOf, chatModels, glmAt, VENDORS, vendorOf, WIRES } from '../../docs/course/companion/vendors.ts'

/**
 * 陪学的小核里不用浏览器就能查的部分：厂商和模型列表、Key 存哪、怎么加密、聊过的怎么存、报错里没有 Key、回答怎么排版、
 * 公式反推、旋钮拨不拨得动、工具遇到乱写的参数、挑战的提示和答案不会提前说给大模型听。
 */

const KEY = 'sk-test-0123456789abcdefWXYZ'
/** 表单里填的；没写的用空的 */
const typed = (form) => settingsFrom({ vendor: 'custom-1', name: '', wire: 'openai', baseUrl: '', model: 'm', key: KEY, ...form })
const slot = () => {
  const map = new Map()
  return { map, getItem: (k) => map.get(k) ?? null, setItem: (k, v) => map.set(k, String(v)), removeItem: (k) => map.delete(k) }
}

test('厂商：地址都是 https、没有结尾斜杠，编号不重复；认得出厂商', () => {
  assert.equal(new Set(VENDORS.map((v) => v.id)).size, VENDORS.length)
  for (const v of VENDORS) {
    assert.match(v.baseUrl, /^https:\/\/[^\s]+[^/]$/, v.id)
    assert.match(v.keyUrl, /^https:\/\//, v.id)
    assert.deepEqual(problemsOf({ vendor: v.id, wire: v.wire, baseUrl: v.baseUrl, model: 'm', key: KEY }), [], v.id)
  }
  assert.equal(vendorOf('claude').wire, 'anthropic')
  assert.equal(vendorOf('nope'), undefined)
})

test('模型列表：只留能聊天、会用工具的，新的在前，去掉 Gemini 的前缀；乱七八糟的回复给空表', () => {
  const data = [
    { id: 'old-chat', created: 1 }, { id: 'models/new-chat', created: 9 }, { id: 'text-embedding-3', created: 99 }, { id: 'new-chat', created: 9 },
    { id: 'claude-x', created_at: '2026-01-01T00:00:00Z' }, { id: 'pic', type: 'image', created: 50 }, { id: 'big:batch', created: 60 },
    { id: 'no-tools', supported_parameters: ['temperature'] }, { id: 'with-tools', created: 5, supported_parameters: ['tools', 'temperature'] },
    { id: 'fill-in', capabilities: { completion_chat: false } }, { id: 'mute', supports_tools: false }, null, { nope: 1 },
  ]
  assert.deepEqual(chatModels({ data }), ['claude-x', 'new-chat', 'with-tools', 'old-chat'])
  assert.deepEqual(chatModels([{ id: 'a', type: 'chat' }]), ['a'], 'Together 直接回数组')
  assert.deepEqual(chatModels({ models: [{ name: 'models/gemini-x', supportedGenerationMethods: ['generateContent'] }, { name: 'models/other', supportedGenerationMethods: ['embedContent'] }] }), ['gemini-x'], 'Gemini 自己的格式')
  assert.deepEqual(chatModels({ data: [{ id: 'team-voice' }, { id: 'team-image' }] }), ['team-voice', 'team-image'], '一个像聊天模型的都没有，就原样全列')
  for (const bad of [null, {}, { data: 'x' }, 'text', 3]) assert.deepEqual(chatModels(bad), [])
})

test('不记住的 Key 只进 sessionStorage，厂商和模型进 localStorage；读回来不完整的不用', () => {
  const [session, local] = [slot(), slot()]
  const s = typed({ vendor: 'deepseek', name: '不用', baseUrl: '不用', model: ' chat ', key: ` ${KEY} ` })
  assert.deepEqual(s, { vendor: 'deepseek', wire: 'openai', baseUrl: 'https://api.deepseek.com', model: 'chat', key: KEY })
  assert.equal(saveKey(s, session), true)
  assert.deepEqual(loadKey(session), s)
  const customs = [{ id: 'custom-1', name: '公司网关', wire: 'gemini', baseUrl: 'https://gw.example.com/v1beta' }]
  savePrefs({ vendor: s.vendor, customs, models: { deepseek: 'chat' }, size: { w: 400, h: 500 }, weak: [], keep: false }, local)
  assert.ok(![...local.map.values()].join().includes(KEY))
  assert.equal(loadPrefs(local).keep, false, '上次选了不记住，下次还是不勾')
  assert.deepEqual(loadPrefs(local).models, { deepseek: 'chat' })
  assert.deepEqual(loadPrefs(local).customs, customs)
  const own = typed({ name: '公司网关', wire: 'responses', baseUrl: 'https://gw.example.com' })
  saveKey(own, session)
  assert.deepEqual(loadKey(session), own, '自己加的厂商，名字和协议也读得回来')
  session.map.set('hg-companion-key-v1', JSON.stringify({ ...s, model: '' }))
  assert.equal(loadKey(session), null)
  forgetKey(session)
  assert.equal(session.map.size, 0)
  assert.equal(saveKey(s, null), false, '存不了时说得出来')
  const many = Array.from({ length: MAX_WEAK + 5 }, (_, i) => ({ code: '1-4', path: '/', slug: '', section: '', question: `q${i}`, at: i }))
  local.map.set('hg-companion-prefs-v1', JSON.stringify({ weak: [...many, { question: 3 }], size: { w: 'x' }, models: { a: 1 }, customs: [{ id: 'custom-2' }, null, { id: 'openai', name: '冒充', baseUrl: 'https://x.example' }, { id: 'custom-3', name: 'n', baseUrl: 'https://x.example', wire: 'nope' }] }))
  const prefs = loadPrefs(local)
  assert.equal(prefs.keep, true)
  assert.equal(prefs.weak.length, MAX_WEAK)
  assert.equal(prefs.size, null)
  assert.deepEqual(prefs.models, {})
  assert.deepEqual(prefs.customs, [{ id: 'custom-3', name: 'n', baseUrl: 'https://x.example', wire: 'openai' }], '缺东西的、冒充内置厂商的都不要')
})

test('记住的 Key：存着的那份看不出来，锁导不出去，改过一个字节就打不开；浏览器不让存时说得出来', async () => {
  const s = typed({ vendor: 'deepseek' })
  const sealed = await seal(s)
  assert.ok(!Buffer.from(sealed.data).includes(KEY))
  assert.equal(sealed.key.extractable, false)
  await assert.rejects(crypto.subtle.exportKey('raw', sealed.key))
  assert.deepEqual(await unseal(sealed), s)
  const other = await seal(s)
  assert.notDeepEqual(other.iv, sealed.iv, '每次换一把锁')
  await assert.rejects(unseal({ ...other, key: sealed.key }))
  const broken = new Uint8Array(sealed.data.slice(0))
  broken[3] ^= 1
  await assert.rejects(unseal({ ...sealed, data: broken.buffer }))
  assert.deepEqual([canKeep(), await keepKey(s), await recallKey()], [false, false, null])
})

const said = (id, text, more) => ({ id, role: 'user', text, ...more })
const told = (id, ...blocks) => ({ id, role: 'agent', blocks, live: true, names: { s1: '热身' } })

test('聊过的一段：存下来再打开，话、题、做过的事都在；报错不存，说到一半的算说完', () => {
  const spec = { question: '等于几？', options: [{ text: '1' }, { text: '2', why: '数一数' }], answer: 1 }
  const problem = { where: 'later', symptom: '断了', cause: '', fix: '', raw: '' }
  const turns = [
    said(1, '这是什么意思？', { quote: { text: '`threadIdx.x`', section: '探索一' }, task: '讲一讲' }),
    told(2, { kind: 'text', raw: '看 s1。', text: '看「热身」。' }, { kind: 'step', id: 'c1', icon: 'point', text: '指给你看', el: { big: 1n }, mark: '#热身', done: false }, { kind: 'quiz', id: 'q', spec, picked: 0, open: true }, { kind: 'problem', problem }),
    said(3, '再来'), told(4, { kind: 'problem', problem }),
  ]
  const history = [{ role: 'user', content: '问' }, { role: 'assistant', content: '答' }]
  const talk = pack(turns, history, { steps: [{ slug: 'a', title: '一' }], at: 0 })
  assert.deepEqual(JSON.parse(JSON.stringify(talk)), talk)
  assert.deepEqual(talk.history, history)
  assert.equal(talk.tour.at, 0)
  let n = 10
  const back = unpack(talk, () => ++n)
  assert.deepEqual(back.map((t) => [t.id, t.role]), [[11, 'user'], [12, 'agent'], [13, 'user']], '只有报错的那一轮不留')
  assert.deepEqual({ ...back[0], id: 1 }, turns[0])
  assert.deepEqual(back[1].blocks, [
    { kind: 'text', raw: '看「热身」。', text: '看「热身」。' },
    { kind: 'step', icon: 'point', text: '指给你看', mark: '#热身', id: '12-1', done: true },
    { kind: 'quiz', spec, picked: 0, id: '12-2', open: false },
  ])
  assert.equal(back[1].live, false)
})

test('换了模型、重新打开旧的一段：思考过程和厂商的记号去掉，工具的一来一回留着', () => {
  const call = { type: 'tool-call', toolCallId: 'c1', toolName: 'point_at', input: { target: 's1' } }
  const result = { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'c1', toolName: 'point_at', output: { type: 'text', value: '好了' } }] }
  const mark = { anthropic: { signature: 'xyz' } }
  assert.deepEqual(portable([
    { role: 'user', content: '问' },
    { role: 'assistant', content: [{ type: 'reasoning', text: '想一想', providerOptions: mark }, { type: 'text', text: '看', providerOptions: mark }, { ...call, providerOptions: mark }], providerOptions: mark },
    result,
    { role: 'assistant', content: [{ type: 'reasoning', text: '只想没说' }] },
  ]), [{ role: 'user', content: '问' }, { role: 'assistant', content: [{ type: 'text', text: '看' }, call] }, result, { role: 'assistant', content: '（没有回答）' }])
})

test('聊得太长：从读者的一次提问切开，最近的留着；一句就超了也留着这一句', () => {
  const round = (i) => [{ role: 'user', content: `问${i}` + '。'.repeat(100) }, { role: 'assistant', content: [{ type: 'tool-call', toolCallId: `c${i}` }] }, { role: 'tool', content: [{ type: 'tool-result', toolCallId: `c${i}` }] }, { role: 'assistant', content: `答${i}` }]
  const long = Array.from({ length: 20 }, (_, i) => round(i)).flat()
  assert.equal(trim(long, 1e6), long)
  const kept = trim(long, 3000)
  assert.equal(kept[0].role, 'user')
  assert.deepEqual(kept.at(-1), long.at(-1))
  assert.ok(JSON.stringify(kept).length <= 1600 && kept.length >= 8, `${kept.length} 条`)
  const huge = [...round(1), { role: 'user', content: '长'.repeat(5000) }, { role: 'assistant', content: '好' }]
  assert.deepEqual(trim(huge, 3000), huge.slice(4))
  assert.deepEqual(trim([], 10), [])
})

test('一段叫什么、什么时候聊的、按页归在一起', () => {
  assert.equal(chatName('  为什么要\n向上取整？ '), '为什么要 向上取整？')
  assert.equal(chatName('这是什么意思？', { text: '`threadIdx.x` 是 $i$', section: '' }), 'threadIdx.x 是 i', '只选了一段没写问题，就用选的那段')
  assert.equal(chatName('长'.repeat(90)).length, 48)
  const now = new Date(2026, 11, 28, 15, 30).getTime()
  const when = (...at) => whenText(new Date(...at).getTime(), now)
  assert.deepEqual([when(2026, 11, 28, 9, 5), when(2026, 11, 27, 23, 59), when(2026, 10, 3, 1), when(2025, 2, 4), when(2026, 11, 28, 15, 31)], ['今天 09:05', '昨天 23:59', '11 月 3 日', '2025 年 3 月 4 日', '今天 15:31'])
  const list = ['/a/', '/b/', '/a/'].map((page, i) => ({ id: i, page, code: page[1], place: page }))
  assert.deepEqual(byPage(list).map((g) => [g.page, g.chats.map((c) => c.id)]), [['/a/', [0, 2]], ['/b/', [1]]])
})

test('浏览器不让存：聊过的先放在内存里，照样能列、能打开、能删', async () => {
  const meta = (id, page, seen) => ({ id, page, code: '', place: '', name: id, at: 1, seen, asks: 1, used: { input: 0, output: 0, cached: 0 }, rev: 0 })
  const talk = { turns: [{ role: 'user', text: '问' }], history: [], tour: null }
  for (const m of [meta('one', '/a/', 1), meta('two', '/a/', 3), meta('three', '/b/', 2)]) assert.equal((await writeChat(m, talk)).id, m.id)
  assert.deepEqual((await listChats()).map((c) => c.id), ['two', 'three', 'one'], '最近的在前')
  assert.deepEqual((await listChats('/a/')).map((c) => c.id), ['two', 'one'])
  assert.deepEqual((await readChat('one')).talk, talk)
  await dropChats(['one'])
  assert.equal(await readChat('one'), null)
  await dropChats()
  assert.deepEqual(await listChats(), [])
})

test('自己填的地址：去掉多写的接口路径，少写的版本号补上；不加密的只许本机；Key 写进地址或模型名会拦下', () => {
  assert.equal(typed({ baseUrl: 'https://gw.example.com/v1/chat/completions/' }).baseUrl, 'https://gw.example.com/v1')
  assert.equal(typed({ baseUrl: 'https://gw.example.com/v1' }).name, 'gw.example.com', '没起名字的用域名')
  assert.deepEqual(basesOf('https://gw.example.com/', 'openai'), ['https://gw.example.com/v1', 'https://gw.example.com'])
  assert.deepEqual(basesOf('https://v2.example.com', 'responses'), ['https://v2.example.com/v1', 'https://v2.example.com'], '域名里的 v2 不算版本号')
  assert.deepEqual(basesOf('https://gw.example.com', 'gemini')[0], 'https://gw.example.com/v1beta')
  assert.deepEqual(basesOf('https://api.example.com/anthropic/v1/messages', 'anthropic'), ['https://api.example.com/anthropic/v1'])
  for (const has of ['https://a.example/api/paas/v4', 'https://a.example/v1beta/openai', 'https://a.example/v2']) assert.deepEqual(basesOf(has, 'openai'), [has])
  const at = (baseUrl, model = 'm') => problemsOf(typed({ baseUrl, model })).map((p) => p.field)
  assert.deepEqual(at('http://127.0.0.1:8000/v1'), [])
  assert.deepEqual(at('http://gw.example.com/v1'), ['baseUrl'])
  assert.deepEqual(at(`https://gw.example.com/${KEY}`), ['baseUrl'])
  assert.deepEqual(at('https://gw.example.com/v1', KEY), ['model'])
  assert.deepEqual(at('https://gw.example.com/v1', 'a b'), ['model'])
})

test('获取模型：Key 放在各协议自己的请求头里；地址少了版本号就两个都试，拿到列表的算数', async () => {
  const seen = []
  const web = (pages) => async (url, init) => {
    seen.push({ url, headers: init.headers })
    const page = pages[url]
    if (!page) throw new TypeError('Failed to fetch')
    return new Response(page.body, { status: page.status ?? 200 })
  }
  const list = { body: JSON.stringify({ data: [{ id: 'chat-a' }] }) }
  const s = typed({ baseUrl: 'https://gw.example.com', model: '' })
  const bases = basesOf('https://gw.example.com', 'openai')
  const got = await listModels(s, undefined, web({ 'https://gw.example.com/v1/models': { body: '<!doctype html>' }, 'https://gw.example.com/models': list }), bases)
  assert.deepEqual(got, { ok: true, models: ['chat-a'], baseUrl: 'https://gw.example.com' })
  assert.deepEqual(seen.map((x) => x.url), ['https://gw.example.com/v1/models', 'https://gw.example.com/models'])
  assert.equal(seen[0].headers.authorization, `Bearer ${KEY}`)
  seen.length = 0
  const denied = await listModels(s, undefined, web({ 'https://gw.example.com/v1/models': { status: 401, body: `{"error":"bad key ${KEY}"}` } }), bases)
  assert.equal(denied.status, 401)
  assert.ok(!JSON.stringify(denied).includes(KEY))
  assert.equal(seen.length, 1, '说 Key 不对，地址就找对了，不用再试')
  const gemini = await listModels(s, undefined, web({ 'https://gw.example.com/v1/models': { status: 400, body: '{"error":{"message":"API key not valid. Please pass a valid API key."}}' } }), bases)
  assert.deepEqual([gemini.status, gemini.problem.raw.slice(0, 8)], [401, 'HTTP 400'], 'Gemini 遇到错的 Key 回 400，也算 Key 不对')
  const closed = await listModels(s, undefined, web({ 'https://gw.example.com/v1/models': { status: 403, body: '{"error":{"message":"Missing scopes: api.model.read"}}' } }), bases)
  assert.equal(closed.status, 403, '不许看名单，不等于 Key 不对')
  const none = await listModels(s, undefined, web({ 'https://gw.example.com/v1/models': { status: 404, body: '' } }), bases)
  assert.equal(none.status, 404, '都没有，报第一个的结果')
  const where = { responses: 'authorization', anthropic: 'x-api-key', gemini: 'x-goog-api-key' }
  for (const [wire, header] of Object.entries(where)) {
    seen.length = 0
    await listModels(typed({ wire, baseUrl: 'https://gw.example.com/v1' }), undefined, web({}))
    assert.deepEqual(Object.keys(seen[0].headers).filter((h) => seen[0].headers[h].includes(KEY)), [header], wire)
    assert.ok(!seen[0].url.includes(KEY))
  }
  assert.deepEqual(WIRES.map((w) => w.id), ['openai', ...Object.keys(where)])
})

test('回的是 200、里面写着出错了，照里面的错误码算；正常的列表不受影响', async () => {
  const web = (body) => async () => new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } })
  const s = settingsFrom({ vendor: 'glm', model: '', key: KEY })
  const denied = await listModels(s, undefined, web({ code: 401, msg: `令牌不正确 ${KEY}`, success: false }))
  assert.equal(denied.status, 401)
  assert.equal(denied.problem.symptom, '智谱 GLM 不认这个 Key。')
  assert.ok(!JSON.stringify(denied).includes(KEY))
  for (const [code, status] of [[500, 500], [1000, 401], [1301, 400], [1308, 429]]) assert.equal((await listModels(s, undefined, web({ code, msg: '出错了', success: false }))).status, status, String(code))
  for (const extra of [{}, { success: true, code: 200 }, { error: null }]) assert.deepEqual((await listModels(s, undefined, web({ ...extra, data: [{ id: 'glm-x' }] }))).models, ['glm-x'])
})

test('智谱：请求补成它要的写法，思考内容原样带回去；照它的文档填别的地址，认成名单里的这家', () => {
  const thought = { type: 'reasoning_text', text: '先看图。\n"7 / 4" 是组号' }
  const done = (item) => `data: ${JSON.stringify({ type: 'response.output_item.done', output_index: 0, item })}`
  const kept = JSON.parse(keepThought(done({ type: 'reasoning', id: 'r1', content: thought })).slice(5)).item.encrypted_content
  const input = [{ role: 'user', content: '问' }, { type: 'reasoning', id: 'r1', encrypted_content: kept, summary: [] }, { type: 'function_call', call_id: 'c1', name: 'look', arguments: '{}' }]
  assert.deepEqual(JSON.parse(toGlm(JSON.stringify({ model: 'm', store: false, input, tools: [{ type: 'function', name: 'look', strict: false }] }))), {
    model: 'm', store: false, reasoning: { effort: 'low' }, tools: [{ type: 'function', name: 'look' }],
    input: [{ type: 'message', role: 'user', content: '问' }, { type: 'reasoning', content: thought }, input[2]],
  })
  for (const line of ['', 'event: response.output_item.done', done({ type: 'message', id: 'm1' }), 'data: {"type":"response.output_item.done"']) assert.equal(keepThought(line), line)
  assert.equal(glmAt('https://open.bigmodel.cn/api/paas/v4').id, 'glm')
  assert.equal(glmAt(' https://api.z.ai/api/anthropic ').id, 'zai')
  for (const other of ['', 'open.bigmodel.cn', 'https://open.bigmodel.cn.example.com/v1']) assert.equal(glmAt(other), undefined, other)
})

test('报错写成现象、原因、怎么改，厂商原话里的 Key 抹掉', () => {
  const s = { vendor: 'deepseek', wire: 'openai', baseUrl: 'https://api.deepseek.com', model: 'm', key: KEY }
  const body = JSON.stringify({ error: { message: `Incorrect API key provided: ${KEY}` } })
  for (const status of [400, 401, 402, 403, 404, 429, 500, 503]) {
    const p = httpProblem(status, body, s)
    assert.ok(p.symptom && p.cause && p.fix, String(status))
    assert.ok(!JSON.stringify(p).includes(KEY), String(status))
  }
  assert.equal(httpProblem(401, body, s).where, 'settings')
  assert.equal(httpProblem(429, '', s).where, 'later')
  assert.equal(httpProblem(400, '{"error":{"message":"API key not valid. Please pass a valid API key."}}', { ...s, vendor: 'gemini' }).symptom, 'Gemini 不认这个 Key。', 'Gemini 用 400 报 Key 不对')
  assert.equal(httpProblem(401, body, { ...s, vendor: 'qwen' }).symptom, '通义千问不认这个 Key。')
  assert.match(httpProblem(400, '{"error":{"message":"maximum context length is 8192 tokens"}}', s).symptom, /太长/)
  assert.match(httpProblem(429, '{"error":{"code":"1315","message":"该 API Key 仅限企业编程套餐场景使用"}}', { ...s, vendor: 'glm' }).fix, /标准 API Key/)
  assert.match(httpProblem(400, '{"error":{"message":"模型不存在，请检查模型代码"}}', { ...s, vendor: 'glm' }).symptom, /找不到这个模型/)
  assert.ok(!JSON.stringify(networkProblem(new TypeError(`fetch ${KEY} failed`), s)).includes(KEY))
  assert.match(networkProblem(new TypeError('x'), { ...s, vendor: 'openai' }).cause, /网页读不到/)
})

test('还没开口就断了网，自己再试一次；又断了才告诉读者', async () => {
  const piece = (delta, finish_reason = null) => `data: ${JSON.stringify({ id: '1', object: 'chat.completion.chunk', created: 1, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`
  const good = () => new Response(`${piece({ role: 'assistant', content: '你好' })}${piece({}, 'stop')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
  /** 每个数是一次请求：0 断网，1 正常 */
  const run = async (...net) => {
    let sent = 0
    const send = async () => {
      if (!net[sent++]) throw new TypeError('Failed to fetch')
      return good()
    }
    const events = []
    for await (const e of ask({ settings: typed({ baseUrl: 'https://gw.example.com/v1' }), instructions: 'S', messages: [{ role: 'user', content: '问' }], tools: [], signal: new AbortController().signal, fetch: send })) events.push(e)
    return { sent, said: events.filter((e) => e.type === 'text').map((e) => e.text).join(''), problems: events.filter((e) => e.type === 'problem').length }
  }
  assert.deepEqual(await run(0, 1), { sent: 2, said: '你好', problems: 0 })
  assert.deepEqual(await run(0, 0, 1), { sent: 2, said: '', problems: 1 })
})

test('写在正文里的思考过程不给读者看，拆成几段来也认得', () => {
  const run = (...parts) => {
    const f = thinkFilter()
    return parts.map(f).join('')
  }
  assert.equal(run('<thi', 'nk>秘密', '还在想</th', 'ink>\n你好', '，世界'), '你好，世界')
  assert.equal(run('你好', '<think>'), '你好<think>')
  assert.equal(run('<', 'b'), '<b')
})

test('回答的排版：段落、列表、代码、粗体、公式、关卡编号；HTML 和网址都当普通文字', () => {
  assert.deepEqual(blocks('先看 `i`。\n\n- 组号\n- **组内号**\n\n```cpp\nint i = 0; // $x$\n```'), [
    { kind: 'p', parts: [{ kind: 'rich', text: '先看 `i`。' }] },
    { kind: 'list', ordered: false, items: [[{ kind: 'rich', text: '组号' }], [{ kind: 'strong', text: '组内号' }]] },
    { kind: 'code', lang: 'cpp', text: 'int i = 0; // $x$' },
  ])
  assert.deepEqual(inline('去看第 1-3 关，`第 1-3 关` 不算'), [
    { kind: 'rich', text: '去看' }, { kind: 'stage', code: '1-3', text: '第 1-3 关' }, { kind: 'rich', text: '，`第 1-3 关` 不算' },
  ])
  assert.deepEqual(blocks('\\(a+b\\) 和 $ c $')[0].parts, [{ kind: 'rich', text: '$a+b$ 和 $c$' }])
  assert.deepEqual(blocks('<img src=x onerror=alert(1)> [点我](https://x.com)')[0].parts, [{ kind: 'rich', text: '<img src=x onerror=alert(1)> [点我](https://x.com)' }])
})

test('正在往外蹦字：没写完的公式和代码先扣着，写完就显示', () => {
  assert.equal(steady('结果是 $\\frac{1'), '结果是 ')
  assert.equal(steady('结果是 $\\frac{1}{2}$ 吧'), '结果是 $\\frac{1}{2}$ 吧')
  assert.equal(steady('用 `threadId'), '用 ')
  assert.equal(steady('**重'), '')
  assert.equal(steady(`花了 $5 ${'很长的一句话'.repeat(30)}`).includes('$5'), true, '单独一个 $ 不会一直扣着')
  assert.equal(steady('我把 k'), '我把 ', '后面多半是编号')
  assert.equal(steady('这叫 mask'), '这叫 mask')
  assert.equal(steady('```cpp\nint a = $x'), '```cpp\nint a = $x')
})

test('说漏了嘴的编号换成读者看得见的名字；代码、公式、不认识的编号不动', () => {
  const names = { k7: '每组几个线程', k8: '派几组', s5: '原理', f1: '先猜', f3: '拿数' }
  const said = (text) => sayNames(text, names)
  assert.equal(said('你有两样可以定：k7 每组几个线程、k8 派几组。'), '你有两样可以定：「每组几个线程」、「派几组」。', '后面跟着名字的，不说两遍')
  assert.equal(said('k8「派几组」现在是 2'), '「派几组」现在是 2')
  assert.equal(said('把 k8 拨到 4，看 f3'), '把「派几组」拨到 4，看「拿数」')
  assert.equal(said('第 s5 节里有'), '「原理」那一节里有')
  assert.equal(said('上面的 f1 那道先猜题'), '上面的那道先猜题')
  assert.equal(said('`k8`、$k8$、k9、task8、s5x 都不动'), '`k8`、$k8$、k9、task8、s5x 都不动')
  assert.equal(said('```cpp\nint k8 = 3;\n```'), '```cpp\nint k8 = 3;\n```')
})

test('MathML 反推 TeX', () => {
  const el = (nodeName, ...childNodes) => ({ nodeName, childNodes: childNodes.map((c) => (typeof c === 'string' ? { nodeName: '#text', textContent: c, childNodes: [] } : c)), get textContent() { return this.childNodes.map((c) => c.textContent).join('') } })
  const math = el('math', el('semantics', el('mrow', el('mi', 'y'), el('mo', '='), el('mfrac', el('mn', '1'), el('msqrt', el('mi', 'n'))), el('mo', '×'), el('msub', el('mi', 'x'), el('mi', 'i')))))
  assert.equal(mathToTex(math), 'y=\\frac{1}{\\sqrt{n}}\\times x_i')
  assert.equal(mathToTex(el('mi', 'softmax')), '\\mathrm{softmax}')
  assert.equal(mathToTex(el('msup', el('mi', 'm'), el('mo', '\u2032'))), "m'")
  assert.equal(mathToTex(el('msup', el('mi', 'ε'), el('mn', '10'))), '\\varepsilon^{10}')
})

const knob = (props, mode, items = []) => ({ props: { label: '派几组', step: 1, unit: ' 组', on: '开', off: '关', disabled: false, ...props }, mode: { value: mode }, items: { value: items }, set() {} })

test('旋钮：超出范围、对不上步长、没有这个选项时说为什么；远的分几步拨', () => {
  const step = knob({ modelValue: 3, min: 1, max: 6 }, 'step')
  assert.deepEqual(knobTarget(step, '5 组'), { ok: true, value: 5 })
  for (const bad of [0, 7, 2.5, '', '很多']) assert.equal(knobTarget(step, bad).ok, false, String(bad))
  assert.deepEqual(knobPath(step, 6), [4, 5, 6])
  assert.deepEqual(knobPath(knob({ modelValue: 0, min: 0, max: 100 }, 'step'), 100), [20, 40, 60, 80, 100])
  const seg = knob({ modelValue: 4, unit: '' }, 'seg', [{ value: 2, label: '2 个' }, { value: 4, label: '4 个' }])
  assert.deepEqual(knobTarget(seg, '2 个'), { ok: true, value: 2 })
  assert.equal(knobTarget(seg, 3).ok, false)
  const flip = knob({ modelValue: false }, 'switch')
  assert.deepEqual([knobTarget(flip, 'true'), knobTarget(flip, '关')], [{ ok: true, value: true }, { ok: true, value: false }])
})

/** 假的页面：一张图、两个旋钮，第二个在挑战里 */
function stage() {
  const log = []
  const free = knob({ modelValue: 3, min: 1, max: 6 }, 'step')
  free.set = (v) => { free.props.modelValue = v }
  const figure = { id: 'f1', kind: 'figure', title: '拿数', el: 'FIG', section: 's1', slug: 'a' }
  const list = [{ id: 'k1', el: 'K1', entry: free, owner: 'f1', locked: false }, { id: 'k2', el: 'K2', entry: knob({ modelValue: 1 }, 'step'), owner: 'f1', locked: true }]
  const reader = { names: () => ({ k1: '派几组' }), find: (id) => [figure, ...list].find((x) => x.id === id), items: () => [figure], knobList: () => list, linesOf: () => [`c 写了 ${free.props.modelValue * 4} 个`] }
  const host = {
    reader: () => reader, pause: async () => {}, step: (id, icon, text) => log.push(`${icon} ${text}`), point: async (el, line) => { log.push(`去 ${el}：${line}`) },
    watch: () => async () => { log.push('圈出变化') }, quiz: async (id, spec) => `选了 ${spec.options[spec.answer].text}`, open: async () => assert.fail('不该翻页'),
  }
  const tools = companionTools(host)
  return { log, free, use: (name, args) => tools.find((t) => t.name === name).run(args, 'id1') }
}

test('工具：拨旋钮回报图里变了什么；挑战里的不拨；编号、数值乱写时说明白，不报错', async () => {
  const p = stage()
  const said = await p.use('turn_knob', { knob: 'k1', value: 5, line: '看' })
  assert.equal(p.free.props.modelValue, 5)
  assert.match(said, /从 3 组 变成 5 组。图里变了的话：\nc 写了 20 个/)
  assert.equal(p.log.at(-1), '圈出变化')
  assert.match(await p.use('turn_knob', { knob: 'k2', value: 5, line: '' }), /在挑战里，留给读者自己拨/)
  assert.match(await p.use('turn_knob', { knob: 'k1', value: 99, line: '' }), /拨不到.*1 到 6/)
  assert.match(await p.use('turn_knob', {}), /没有 这个 旋钮/)
  assert.match(await p.use('point_at', { target: 'f9', line: '' }), /没有 f9。有这些：f1/)
  assert.match(await p.use('point_at', { target: 'f1', line: '很'.repeat(60) }), /已经走到「拿数」旁边/)
  assert.ok(p.log.at(-1).length <= 30 + '去 FIG：'.length, '站在旁边说的话最多 30 个字')
  await p.use('point_at', { target: 'f1', line: '先看 k1' })
  assert.match(p.log.at(-1), /先看「派几组」$/, '站在旁边说的话里也没有编号')
})

test('工具：题目没出好就让它重出，出好了序号从 1 数起；翻不存在的关说没有', async () => {
  const { use } = stage()
  assert.match(await use('ask_reader', { question: '几个？', options: [{ text: '4' }], answer: 1 }), /题目没出好/)
  assert.match(await use('ask_reader', { question: '几个？', options: [{ text: '4', why: '' }, { text: '8', why: '' }], answer: 3 }), /题目没出好/)
  assert.equal(await use('ask_reader', { question: '几个？', options: [{ text: '4', why: '对' }, { text: '8', why: '错' }], answer: 2 }), '选了 8')
  assert.match(await use('read_page', { stage: '9-9', section: '' }), /没有 9-9 这一关/)
})

test('全书里能找到关卡和术语；关卡编号怎么写都认', () => {
  assert.equal(stageOf('第 1-4 关').code, '1-4')
  assert.equal(stageOf('线程分组').code, '1-4')
  assert.equal(stageOf('不存在'), undefined)
  assert.ok(searchCourse('wavefront').some((l) => l.includes('1-5')))
  assert.ok(searchCourse('线程怎么分组').some((l) => l.includes('1-4')))
  assert.deepEqual(searchCourse('  '), [])
  assert.equal(searchCourse('Work-group 是什么')[0], '「Work-group」在这套教程里叫「线程块 block」')
  for (const [said, ours] of [['workgroup', '线程块'], ['warp', 'wavefront'], ['work-item', '线程（thread）'], ['NDRange', '网格']]) assert.ok(searchCourse(said, 2).some((l) => l.includes(ours)), said)
})

const challenge = (level, failures, revealed) => ({
  kind: 'challenge', level: { value: level }, lastError: { value: null },
  record: { attempts: failures, failures, revealed }, hints: { direction: '方向-秘密', location: '位置-秘密', answer: '答案-秘密' },
})

test('挑战的提示解锁到哪一级，大模型才听得到哪一级；答案要读者自己打开过', () => {
  const heard = (...a) => ['方向', '位置', '答案'].filter((k) => challengeText(challenge(...a)).includes(`${k}-秘密`))
  assert.deepEqual(heard(0, 0, false), [])
  assert.deepEqual(heard(1, 2, false), ['方向'])
  assert.deepEqual(heard(2, 4, false), ['方向', '位置'])
  assert.deepEqual(heard(3, 6, false), ['方向', '位置'], '能看答案了，但读者还没打开')
  assert.deepEqual(heard(3, 6, true), ['方向', '位置', '答案'])
  assert.equal(challengeText(null), '')
  assert.match(challengeText(challenge(0, 0, false)), /提示还没解锁：.*不说错在哪一行/)
  assert.match(challengeText(challenge(3, 6, false)), /答案还没打开：.*不说该改成什么/)
})

test('发给大模型的话：不变的在前，读者的情况跟着提问走；带学的挑战和检查点不讲答案', () => {
  const zone = { id: 'novice', name: '新手村', readers: '零基础' }
  const text = instructionsFor({ code: '1-4', title: '线程分组', zone }, '正文')
  assert.ok(text.startsWith(RULES) && text.endsWith('<page code="1-4" title="线程分组">\n正文\n</page>'))
  assert.equal(userText({ state: 'S', text: '问' }), '<state>\nS\n</state>\n问')
  assert.match(userText({ state: 'S', task: 'T', quote: { text: 'Q', section: '甲' }, text: '问' }), /<task>\nT\n<\/task>\n<selected section="甲">\nQ\n<\/selected>\n问$/)
  assert.match(tourTask('挑战：13 对数', 's5', 4, 9), /不讲解法/)
  assert.match(tourTask('检查点', 's6', 5, 9), /不要提前说答案/)
  assert.match(tourTask('探索一', 's2', 1, 9), /第 2 步，一共 9 步.*出一道题/)
  assert.match(tourTask('探索一', 's2', 1, 9, 'ask'), /请读者选一个.*说到这里就停.*不拨旋钮，不出题/, '还没猜：只请读者猜，不揭晓')
  assert.match(tourTask('探索一', 's2', 1, 9, { result: '读者猜的是「3 组」，猜对了' }), /过去了：读者猜的是「3 组」，猜对了。.*出一道题/)
  assert.match(guessedTask('读者说先不猜'), /过去了：读者说先不猜。.*不出题/)
})

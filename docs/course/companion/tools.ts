/**
 * 小核能在页面上做的五件事。大模型只会说话，看图、拨旋钮、出题都要靠它们。
 *
 * - point_at：走到一节、一张图、一个旋钮旁边，指着说一句。
 * - turn_knob：替读者拨旋钮，回来报告图里哪些话变了。挑战里的不拨。
 * - ask_reader：出一道选择题，等读者点了再往下说。
 * - search_course：在全书的关卡和术语里找。read_page：翻开别的关看一节。
 *
 * 大模型给的参数不一定对：编号不存在、数值超范围都不报错，回一句话说明，让它自己改。
 */
import { GLOSSARY, termName } from '../glossary.ts'
import { isPublished, STAGES, type StageMeta } from '../outline.ts'
import type { ToolSpec } from './client.ts'
import { sayNames } from './markdown.ts'
import { knobName, knobPath, knobTarget, knobValue, type PageItem, type PageKnob, type PageReader } from './page.ts'
import { stageLabel } from './prompt.ts'

/** 小核站在图旁边时说的话，不超过 30 个字（04 第 5 节）。 */
export const MAX_LINE = 30

export interface QuizOption {
  text: string
  why: string
}

export interface QuizSpec {
  question: string
  options: QuizOption[]
  answer: number
}

export type StepIcon = 'point' | 'knob' | 'read' | 'search'

/** 工具动手时要页面配合的事，由界面实现。 */
export interface ToolHost {
  reader(): PageReader
  /** 聊天里记一行「做了什么」；el 是点这一行要回去看的地方 */
  step(callId: string, icon: StepIcon, text: string, el?: HTMLElement): void
  /** 滚过去、圈出来、小核走到旁边说一句；within 是 el 所在的图 */
  point(el: HTMLElement, line: string, within?: HTMLElement): Promise<void>
  /** 拨旋钮之前叫：盯着这张图；拨完再叫返回的函数，圈滑到变了的地方 */
  watch(figure: HTMLElement): () => Promise<void>
  quiz(callId: string, spec: QuizSpec): Promise<string>
  /** 打开别的关，返回读好的页面 */
  open(stage: StageMeta): Promise<PageReader>
  pause(ms: number): Promise<void>
}

const str = (v: unknown) => (typeof v === 'string' ? v.trim() : typeof v === 'number' ? String(v) : '')
const line30 = (v: unknown, reader: PageReader) => {
  const text = sayNames(str(v), reader.names()).replace(/\s+/g, ' ')
  return text.length > MAX_LINE ? `${text.slice(0, MAX_LINE - 1)}…` : text
}
const obj = (properties: Record<string, unknown>, required = Object.keys(properties)) => ({ type: 'object', properties, required, additionalProperties: false })

const isKnob = (t: PageItem | PageKnob): t is PageKnob => 'entry' in t

/** 拨旋钮以后等图画完：里面的话连着三次没变就算好了，最多等 3 秒。 */
async function settle(reader: PageReader, el: HTMLElement, host: ToolHost): Promise<string[]> {
  let last = ''
  let same = 0
  let lines: string[] = []
  for (let i = 0; i < 20 && same < 3; i++) {
    await host.pause(150)
    lines = reader.linesOf(el)
    const now = lines.join('\n')
    same = now === last ? same + 1 : 0
    last = now
  }
  return lines
}

/** 别处的叫法 → 教程里的叫法：用过 CUDA、OpenCL 的读者会这样问。 */
const ALSO: readonly (readonly [RegExp, string])[] = [
  [/work-?group|工作组(?!处理器)|thread block/i, '线程块 block'],
  [/warp/i, 'wavefront'],
  [/work-?item/i, '线程 thread'],
  [/nd-?range/i, '网格 grid'],
  [/shared memory|local memory|共享内存|片上内存/i, 'LDS'],
  [/streaming multiprocessor|(?<![a-z])sm(?![a-z])/i, '计算单元 CU'],
]

/** 查全书：关卡的编号、标题、要回答的问题，还有术语表。 */
export function searchCourse(query: string, limit = 6): string[] {
  const also = ALSO.flatMap(([said, ours]) => {
    const word = said.exec(query)?.[0]
    return word ? [{ word, ours }] : []
  })
  const text = [query, ...also.map((a) => a.ours)].join(' ').toLowerCase().trim()
  if (!text) return []
  const words = [...new Set([text, ...text.split(/[\s,，、。？?！!「」]+/)])].filter((w) => w.length > 1 || /[a-z\d]/i.test(w))
  // 中文没有空格：整句对不上时，拆成两个字一组再找
  const pairs = [...text.matchAll(/(?=(\p{Script=Han}{2}))/gu)].map((m) => m[1])
  const score = (hay: string, strong: string) => {
    const [h, s] = [hay.toLowerCase(), strong.toLowerCase()]
    return words.reduce((n, w) => n + (s.includes(w) ? 6 : h.includes(w) ? 3 : 0), 0) + pairs.reduce((n, p) => n + (s.includes(p) ? 2 : h.includes(p) ? 1 : 0), 0)
  }
  const codes = (ids: readonly string[]) => ids.map((id) => STAGES.find((s) => s.id === id)?.code).filter(Boolean).join('、')
  const rows = [
    ...STAGES.filter(isPublished).map((s) => ({ n: score(`${s.title} ${s.subtitle} ${s.question}`, `${s.code} ${s.title}`), text: `关卡 ${stageLabel(s)}：${s.question}` })),
    ...Object.entries(GLOSSARY).map(([key, g]) => ({ n: score(`${g.term} ${g.en} ${g.short}`, `${g.term} ${g.en}`), text: `术语 ${termName(key)}：${g.short}${g.links.length ? `（在 ${codes(g.links)} 讲）` : ''}` })),
  ]
  return [
    ...also.map((a) => `「${a.word}」在这套教程里叫「${a.ours}」`),
    ...rows.filter((r) => r.n > 1).sort((a, b) => b.n - a.n).slice(0, limit).map((r) => r.text),
  ]
}

/** 「1-3」「第 1-3 关」「给线程派活」都认。 */
export function stageOf(name: string): StageMeta | undefined {
  const code = /\d-\d+/.exec(name)?.[0]
  return STAGES.find((s) => s.code === code) ?? STAGES.find((s) => s.title === name.trim() || s.id === name.trim())
}

export function companionTools(host: ToolHost): ToolSpec[] {
  return [
    {
      name: 'point_at',
      description: '走到这一页的一个小节、一张图或一个旋钮旁边，指给读者看，同时说一句话。返回那张图里现在写着什么。',
      parameters: obj({
        target: { type: 'string', description: '编号，例如 s2、f3、k1' },
        line: { type: 'string', description: `小核站在旁边说的一句话，不超过 ${MAX_LINE} 个字，告诉读者看哪里；不写编号` },
      }),
      async run(args, id) {
        const reader = host.reader()
        const target = reader.find(str(args.target))
        if (!target) return `这一页没有 ${str(args.target) || '这个编号'}。有这些：${reader.items().map((i) => i.id).join('、')}`
        host.step(id, 'point', isKnob(target) ? `指着「${knobName(target.entry)}」` : `指着「${target.title}」`, target.el)
        await host.point(target.el, line30(args.line, reader))
        if (isKnob(target)) return `已经走到旋钮旁边，它现在是 ${knobValue(target.entry)}。`
        if (target.kind === 'section') return `已经走到「${target.title}」。这一节写了什么，<page> 里有，接着讲。`
        return `已经走到「${target.title}」旁边。上面现在写着：\n${reader.linesOf(target.el).join('\n').slice(0, 900)}`
      },
    },
    {
      name: 'turn_knob',
      description: '替读者把一个旋钮拨到某个值，看图怎么变。返回图里哪些话变了。挑战里的旋钮不能拨。',
      parameters: obj({
        knob: { type: 'string', description: '旋钮的编号，例如 k1' },
        value: { type: ['number', 'string', 'boolean'], description: '要拨到的值；开关用 true / false' },
        line: { type: 'string', description: `拨的时候说的一句话，不超过 ${MAX_LINE} 个字` },
      }),
      async run(args, id) {
        const reader = host.reader()
        const knob = reader.find(str(args.knob))
        const list = reader.knobList()
        if (!knob || !isKnob(knob)) return `没有 ${str(args.knob) || '这个'} 旋钮。${list.length ? `这一页有：${list.map((k) => `${k.id}「${knobName(k.entry)}」`).join('、')}` : '这一页没有旋钮。'}`
        if (knob.locked) return '这个旋钮在挑战里，留给读者自己拨。可以用 point_at 指给读者看。'
        if (knob.entry.props.disabled) return '这个旋钮现在拨不动，图还在跑。'
        const to = knobTarget(knob.entry, args.value)
        if (!to.ok) return `拨不到这个值：${to.why}。`
        const was = knobValue(knob.entry)
        const figure = reader.items().find((i) => i.id === knob.owner)?.el ?? knob.el
        host.step(id, 'knob', `把「${knobName(knob.entry)}」拨到这里`, knob.el)
        await host.point(knob.el, line30(args.line, reader), figure)
        if (to.value === knob.entry.props.modelValue) return `它本来就是 ${was}，没有拨。图里现在写着：\n${reader.linesOf(figure).join('\n').slice(0, 700)}`
        const before = new Set(reader.linesOf(figure))
        // 停一下，等读者的眼睛跟到旋钮上再拨
        await host.pause(800)
        const show = host.watch(figure)
        for (const value of knobPath(knob.entry, to.value)) {
          knob.entry.set(value)
          await host.pause(460)
        }
        const now = knobValue(knob.entry)
        host.step(id, 'knob', `把「${knobName(knob.entry)}」从 ${was} 拨到 ${now}`, knob.el)
        await show()
        // 再停一下，看清变了什么；手机上接着出题的话，小窗会盖住图
        await host.pause(900)
        const changed = (await settle(reader, figure, host)).filter((l) => !before.has(l) && !l.startsWith('```'))
        return `「${knobName(knob.entry)}」从 ${was} 变成 ${now}。${changed.length ? `图里变了的话：\n${changed.join('\n').slice(0, 900)}` : '图里的话没有变。'}`
      },
    },
    {
      name: 'ask_reader',
      description: '出一道选择题，等读者选。只在读者说要考、或者带学走完一节时用。读者选完，对错和解释会自动显示；返回读者选了哪个、对不对。',
      parameters: obj({
        question: { type: 'string', description: '题目，一两句话' },
        options: {
          type: 'array',
          minItems: 2,
          maxItems: 4,
          items: obj({
            text: { type: 'string', description: '选项，尽量短' },
            why: { type: 'string', description: '选了它以后显示的一句解释：对在哪里，或者错在哪里' },
          }),
        },
        answer: { type: 'integer', description: '正确选项是第几个，从 1 数起' },
      }),
      async run(args, id) {
        const raw = Array.isArray(args.options) ? args.options as Record<string, unknown>[] : []
        const names = host.reader().names()
        const words = (v: unknown) => sayNames(str(v), names)
        const options = raw.map((o) => ({ text: words(o?.text ?? o), why: words(o?.why) })).filter((o) => o.text).slice(0, 4)
        const answer = Math.round(Number(args.answer)) - 1
        const question = words(args.question)
        if (!question || options.length < 2 || !(answer >= 0 && answer < options.length)) return '题目没出好：要有题目、2 到 4 个选项，answer 是正确选项的序号（从 1 数起）。'
        return host.quiz(id, { question, options, answer })
      },
    },
    {
      name: 'search_course',
      description: '在全书的关卡和术语表里找一个词或一个问题，返回最相关的几条和在哪一关。',
      parameters: obj({ query: { type: 'string', description: '要找的词，例如「wave」「显存带宽」' } }),
      async run(args, id) {
        const query = str(args.query)
        host.step(id, 'search', `在全书里找「${query.slice(0, 16)}」`)
        const found = searchCourse(query)
        return found.length ? found.join('\n') : '没找到。教程里可能没写这个。'
      },
    },
    {
      name: 'read_page',
      description: '翻开教程的另一关，读其中一节。不知道有哪些小节时先不写 section，会返回小节列表和开头。',
      parameters: obj({
        stage: { type: 'string', description: '关卡编号，例如 1-3' },
        section: { type: 'string', description: '小节标题里的几个字；不确定就写空字符串' },
      }),
      async run(args, id) {
        const stage = stageOf(str(args.stage))
        if (!stage) return `没有 ${str(args.stage)} 这一关。可以先用 search_course 找。`
        if (!isPublished(stage)) return `${stageLabel(stage)} 还没上线。`
        host.step(id, 'read', `翻开 ${stageLabel(stage)}`)
        const page = await host.open(stage)
        const section = str(args.section)
        const text = section ? page.sectionText(section) : null
        if (text) return `<page code="${stage.code}" title="${stage.title}">\n${text.slice(0, 6000)}\n</page>`
        return `${section ? `没有叫「${section}」的小节。` : ''}${stageLabel(stage)} 的小节：${page.titles().join('、')}\n${page.text(2500)}`
      },
    },
  ]
}

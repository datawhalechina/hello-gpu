/**
 * 示例对话：没有 Key 的读者也能看到小核怎么陪学。只在 1-4 线程分组，台词是事先写好的，不请求任何大模型；
 * 走过去、拨旋钮、出题用的是真工具，图里的结果也是模拟器当场跑出来的。
 */
import type { AskEvent, ToolSpec } from './client.ts'
import { knobName, type PageReader } from './page.ts'

export const SAMPLE_PATH = '/novice/thread-groups/'
export const SAMPLE_QUESTION = '为什么每组都去抢同一对数？'
export const SAMPLE_QUOTE = '`i = threadIdx.x`'

/** 这段示例要用到的图和旋钮，页面改了找不到时就不演。 */
export function sampleProps(reader: PageReader) {
  const items = reader.items()
  const figure = items.find((i) => i.kind === 'figure' && i.title.includes('threadIdx.x'))
  const next = items.find((i) => i.kind === 'sandbox' && /规则/.test(i.title))
  const knobs = reader.knobList(items).filter((k) => k.owner === figure?.id)
  const size = knobs.find((k) => /每组/.test(knobName(k.entry)))
  const groups = knobs.find((k) => /派几组/.test(knobName(k.entry)))
  return figure && next && size && groups ? { figure, next, size, groups } : null
}

export async function* playSample(tools: ToolSpec[], reader: PageReader, pause: (ms: number) => Promise<void>): AsyncGenerator<AskEvent> {
  const props = sampleProps(reader)
  if (!props) return
  let n = 0
  let heard = ''
  async function* say(text: string): AsyncGenerator<AskEvent> {
    yield { type: 'thinking' }
    await pause(500)
    for (let i = 0; i < text.length; i += 2) {
      yield { type: 'text', text: text.slice(i, i + 2) }
      await pause(/[，。？：]/.test(text.slice(i, i + 2)) ? 110 : 40)
    }
    // 留出读完这一句的时间，再动手
    await pause(500 + text.length * 32)
  }
  async function* use(name: string, args: Record<string, unknown>): AsyncGenerator<AskEvent> {
    const id = `sample-${++n}`
    yield { type: 'tool', id, name, args }
    heard = await tools.find((t) => t.name === name)!.run(args, id)
    await pause(700)
  }

  yield* say('因为每组的 `threadIdx.x` 都从 0 数起。第 0 组的 0 号和第 1 组的 0 号，算出来的 `i` 都是 0，拿的就是同一对数。')
  yield* use('point_at', { target: props.figure.id, line: '看这里：每组都从 0 数起' })
  if (props.size.entry.props.modelValue !== 4) yield* use('turn_knob', { knob: props.size.id, value: 4, line: '先摆成每组 4 个' })
  yield* say('光说不够，拨给你看。先只派 1 组，盯着下面 `c` 的格子。')
  yield* use('turn_knob', { knob: props.groups.id, value: 1, line: '只派 1 组' })
  yield* say('写到了 4 格。再多派一组，按理说该写到 8 格。')
  yield* use('turn_knob', { knob: props.groups.id, value: 2, line: '再派一组' })
  yield* say('还是那 4 格，只是每格被算了两遍。人多了，活没多干。')
  yield* say('所以线程得先知道一件事：我前面一共站了几个线程？')
  yield* use('ask_reader', {
    question: '每组 4 个线程。第 1 组的 0 号，前面一共有几个线程？',
    options: [
      { text: '0 个', why: '它在自己组里排第 0，可是第 0 组的线程都排在它前面。' },
      { text: '1 个', why: '前面是 1 个组，不是 1 个线程：一组有 4 个。' },
      { text: '4 个', why: '第 0 组整组 4 个都在它前面，所以它该拿第 4 格。' },
    ],
    answer: 3,
  })
  const right = heard.includes('对了')
  yield* say(right ? '对。把「前面有几个」写成代码，就是探索二要你填的那一行。先自己写，写不出来再叫我。'
    : '再看一眼图：第 0 组有 4 个线程，全都排在第 1 组前面。把「前面有几个」写成代码，就是探索二要你填的那一行，你来试试。')
  yield* use('point_at', { target: props.next.id, line: '这一行你来写' })
}

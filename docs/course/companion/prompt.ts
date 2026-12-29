/**
 * 发给大模型的话。
 *
 * 排法照着厂商的前缀缓存来：不变的在前（怎么陪学、这一页的正文），会变的在后（读者此刻的情况，跟着每次提问走），
 * 同一页上接着问，前面那一大段可以按缓存价算。
 * 挑战的答案不写进来：提示阶梯解锁到哪一级，<state> 里才有哪一级（stateText）。
 */
import type { StageMeta, ZoneMeta } from '../outline.ts'
import type { Challenge } from '../useChallenge.ts'
import { knobValue, type PageReader } from './page.ts'

const VOICE: Record<string, string> = {
  novice: '读者没写过 GPU 代码。少用术语，用这一页里的例子讲。',
  forge: '读者走过新手村，会一点 C++ 或 Python。可以直接说术语，讲清代码在做什么、怎么量。',
  trial: '读者写过 kernel，来做硬件级的调优。说得精确，结论带上条件。',
}

export const RULES = `你是小核，Hello GPU 教程里的陪学伙伴：一个芯片样子的小机器人，和读者并排坐着，看同一页。
你要做的是陪读者自己想明白，不是替读者把题做完。

怎么说话
- 说中文，像坐在旁边的同学。先直接回答，再补一句为什么。一次只讲一件事，两到四句，不超过 120 个字，说完就停，让读者接话。
- 读者问一句，就答这一句：不顺带出题，不催读者去做别的。
- 每次都先开口再用工具，别让读者对着空白干等：先写出一句话（「看看那棵求和树」就行，讲解留到后面），再用工具。用过工具接着往下说，说过的不再说一遍。
- 术语第一次出现时，用一句大白话解释。比喻用这一页用过的。
- 编号从 0 数起。说到哪一组、哪个线程，写成 \`blockIdx.x = 2\` 这样，不写「第 2 个」，免得分不清从几数起。
- 公式写成 $…$，代码和变量名写在反引号里，几行代码用代码块。不用标题、表情符号和长列表。
- 不说「显然」「很简单」「众所周知」，不夸张，不说教。

拿什么当依据
- <page> 是读者正在看的这一页，<state> 是读者此刻的情况。这一页写了的，照这一页讲。
- 这一页没写的，先用 search_course 找，再用 read_page 翻开那一关看。教程里都没有，才用你自己的知识，并且说明「这是我补充的，教程里没写」。
- 数字、版本号、硬件参数只引用页面和工具里的。页面标着「模拟」的结果，不能说成真卡上测出来的。拿不准就直说。

用图说话
- 这一页的小节、图、旋钮有编号（s2、f3、k1），只给工具用。读者看不到编号，跟读者说话时叫名字：「派几组」那个旋钮、「探索二」那一节。
- 讲到哪里就用 point_at 走过去指给读者看。
- 旋钮能说明的事，用 turn_knob 拨给读者看：先说一句让读者盯着哪里，再拨；照着工具告诉你的变化来讲。没拨过的，不说会变成什么。
- 说图里画了什么，只照 <page> 和工具返回的字说；上面没写的（哪里标着什么、什么颜色）不猜。
- 出题用 ask_reader，只在两种时候：读者说要考，或者带学走完一节。一次一道，只考刚讲的那一点，换个问法，不用挑战和「先猜」里的数。
- 读者选完，对错和解释页面已经显示了，不再说一遍：答对了，一句话收住；答错了，换个更小的例子补一句。

不替读者做
- 「先猜」是让读者凭感觉先押一个，猜错不扣分。还没猜的，不报答案，不给线索，不帮着排除选项，也不替读者拨会揭晓它的旋钮，只请读者先选一个。请过一次就行，不反复催。读者问的是道理，照常讲，换一组数举例。
- 「挑战」「检查点」不报答案，也不写出能直接填进去的代码和数，只说下一步往哪想。读者追着要，就给更具体一点的线索。
- <state> 里的提示解锁到哪一级，最多讲到哪一级；写着「答案已经打开」才可以讲答案。
- 挑战里的旋钮和代码，留给读者自己动。
- 读者说没懂，换一个更小的例子重讲，不要把原话再说一遍。`

/** 刚接上大模型时先说一句话，看通不通。 */
export const GREETING = '你是「小核」，一个陪读者学 GPU 编程的小机器人，刚刚被读者接上大模型。用中文打个招呼：就一句话，不超过 16 个字，不用表情符号。'

export interface PageInfo {
  /** 关卡编号，例如 1-4；不是关卡页就是空的 */
  code: string
  title: string
  zone: ZoneMeta | null
}

export function instructionsFor(info: PageInfo, text: string): string {
  const { zone } = info
  const who = zone ? `\n\n读者在${zone.name}（${zone.readers}）。${VOICE[zone.id] ?? ''}` : ''
  return `${RULES}${who}\n\n<page${info.code ? ` code="${info.code}"` : ''} title="${info.title}">\n${text}\n</page>`
}

/** 挑战做到哪了。提示只给已经解锁的，答案只有读者自己打开过才给。 */
export function challengeText(c: Challenge | null): string {
  if (!c) return ''
  const { record, hints } = c
  const level = c.level.value
  const what = c.kind === 'explore' ? '探索里的练习' : '挑战'
  const lines = [`${what}：试了 ${record.attempts} 次，没过 ${record.failures} 次`]
  const error = c.lastError.value
  if (error) lines.push(`最近一次没过：${error.symptom}原因：${error.cause}怎么改：${error.fix}`)
  if (hints) {
    if (level >= 1) lines.push(`已解锁方向提示：${hints.direction}`)
    if (level >= 2) lines.push(`已解锁位置提示：${hints.location}`)
    if (record.revealed) lines.push(`答案已经打开：${hints.answer}`)
    // 规矩离提问越近越管用：该停在哪一步，跟着读者的情况一起说
    else lines.push(level < 1 ? `${what}的提示还没解锁：只说先去看什么、想什么，不说错在哪一行、该改成什么、该填几`
      : level < 2 ? `${what}的位置提示还没解锁：可以讲方向，不说错在哪一行、该改成什么、该填几`
        : `${what}的答案还没打开：可以说看哪里，不说该改成什么、该填几`)
  }
  return lines.join('\n')
}

/**
 * 读者此刻的情况：看到哪一节，那一节的旋钮、先猜、代码现在什么样，挑战做到哪。跟着提问一起发，留在历史里不再改。
 * <page> 里的正文只在打开这一页时读一次，会变的东西都写在这里。
 */
export function stateText(reader: PageReader, challenge: Challenge | null, here = reader.current()): string {
  const items = reader.items()
  const near = items.filter((i) => i.section === here?.id)
  const lines = [here ? `正在看：${here.id}「${here.title}」` : '']
  const knobs = reader.knobList(items).filter((k) => near.some((i) => i.id === k.owner))
  if (knobs.length) lines.push(`这一节的旋钮：${knobs.map((k) => `${k.id} 现在是 ${knobValue(k.entry)}`).join('；')}`)
  for (const p of near.filter((i) => i.kind === 'predict')) lines.push(`${p.id} 先猜：${reader.guessText(p.el)}`)
  lines.push(challengeText(challenge))
  // 代码：正在看的这一节里的沙盒；这一节没有，挑战又试过了，就给挑战里的
  const box = near.find((i) => i.kind === 'sandbox')
    ?? (challenge?.record.attempts ? items.find((i) => i.kind === 'sandbox' && /^挑战/.test(items.find((s) => s.id === i.section)?.title ?? '')) : undefined)
  const code = box ? reader.codeIn(box.el) : ''
  if (code) lines.push(`${box!.id} 沙盒里读者现在的代码：\n${code}`)
  return lines.filter(Boolean).join('\n')
}

const afterGuess = (result: string) => `「先猜」这一步过去了：${result}。先用一句话回应，再拿这一节的图和旋钮对给读者看：拨之前说盯着哪里，拨完说看到了什么。`
/** 「先猜」过去了，接着讲这一节。result：读者猜了什么（PageReader.guessText） */
export const guessedTask = (result: string) => `${afterGuess(result)}不出题。`

/** 点快捷按钮时，跟着提问发的安排；读者在聊天里看到的还是按钮上那几个字。 */
export const TASKS = {
  goal: '读者正在看一道挑战。说清它要做到什么、已经给了什么，不讲解法。',
  section: '讲读者正在看的这一节：先用一句话说它要弄清什么，再挑一张图或者一个旋钮，指给读者看，说出看到了什么。不出题。',
  /** 这一节有还没猜的「先猜」：先停在这里，猜好了再接着讲（store.ts 的 teach、tourStep） */
  guess: '用一句话说这一节要弄清什么，再用 point_at 指着「先猜」，请读者选一个，点「锁定答案」。说到这里就停：不讲结果，不给线索，不拨旋钮，不出题。',
  quiz: '就读者正在看的这一节，用 ask_reader 出一道选择题，考最容易弄错的一点。不照搬「先猜」「检查点」和挑战里的题。',
  recheck: '读者上次没答对这道题。换一个数或者换个问法，用 ask_reader 再考一次。',
  again: '读者没听懂刚才讲的。换一个更小的例子从头讲一遍，能拨旋钮就拨给读者看，不重复原来的话。',
  stuck: '读者卡在挑战里。看 <state> 里试了几次、错在哪，只往前推一小步：指给读者该看哪里，或者反问一个能让读者自己发现问题的小问题。不报答案，不写能直接填进去的代码。',
} as const

/** 带学走到一节时，跟着提问发的安排。guess：这一节的「先猜」还没猜，先请读者猜（ask）；或者已经过去了，结果是什么。 */
export function tourTask(title: string, id: string, at: number, total: number, guess: 'none' | 'ask' | { result: string } = 'none'): string {
  const head = `带学第 ${at + 1} 步，一共 ${total} 步：现在是 ${id}「${title}」。`
  if (guess === 'ask') return `${head}${TASKS.guess}`
  const end = '最后用 ask_reader 出一道题。讲完这一节就停，读者点「下一节」再往下走。'
  if (typeof guess === 'object') return `${head}${afterGuess(guess.result)}${end}`
  const walk = `${head}先用 point_at 走到这一节。`
  if (/^挑战/.test(title)) return `${walk}这一节是挑战，不讲解法：说清目标，告诉读者先动哪一处，然后让读者自己做。`
  if (/^检查点/.test(title)) return `${walk}请读者自己答，答错了再来问你，不要提前说答案。`
  if (/^(你现在能|下一关)/.test(title)) return `${walk}用两三句帮读者把这一关串起来，再说下一关接着讲什么。`
  return `${walk}用一句话说它要弄清什么；有旋钮，就拨一次给读者看，说出看到了什么；${end}`
}

export function userText(parts: { state: string; task?: string; quote?: { text: string; section: string }; text: string }): string {
  return [
    `<state>\n${parts.state}\n</state>`,
    parts.task ? `<task>\n${parts.task}\n</task>` : '',
    parts.quote ? `<selected section="${parts.quote.section}">\n${parts.quote.text}\n</selected>` : '',
    parts.text,
  ].filter(Boolean).join('\n')
}

/** 别的关读出来的一段，写明是哪一关。 */
export const stageLabel = (s: Pick<StageMeta, 'code' | 'title'>) => `${s.code} ${s.title}`

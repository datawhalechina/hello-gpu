/**
 * 3-11 从实验档案馆里挑数（构建时和单测用；页面和 scenes 只拿 reference.data.ts 挑好的 Reference）。
 *
 * 这一关的参考记录（STAGE_ENTRY）：Notebook 在 RX 9070 XT 上回放 bias_gelu、rms_norm 两个团队的示意轨迹（HIP 是 Notebook 本身，
 * Triton 在同一个内核里换路线再走一遍，单元的说明以「附：」开头），计划、源码、教训和黑板照录，量起点、每一步验证和挑战的
 * 复测都是这张卡上做的。这里读：
 * - 每一步验证的结论和数（验证那一行：收下 / 不收、配对改进的中位数、噪声带、候选快的对数；mod-to-and 停在校验，算错几个）；
 * - 挑战的复测（起点、最终版本、起点 ÷ 最终、拷贝 ÷ 最终版本）；
 * - rms_norm 的起点量出来的拷贝 ÷ 当前版本。
 * 另读铸造城 Boss 的参考记录（BOSS_ENTRIES，2026-11-24）里同一对版本的那一次：rms_norm 的 one-pass 是它练习 2 的候选 2，
 * 和同一个起点配对比，两次运行的结论可以并排看。正文按这些结论写：档案里找不到要的单元、验证的那一行，或者结论变了，
 * 直接报错：构建停下，单测也会指出是哪一条。
 */
import type { ArchiveEntry } from '../../course/labArchive.ts'
import type { TraceRoute } from '../../course/agent/trajectory.ts'
import { cellIn, parseLedger, textOf } from '../experiment-method/archive.ts'

export const STAGE_ENTRY = 'trial-multi-agent/shared-rx-9070-xt-2026-12-23'
export const BOSS_ENTRIES: Readonly<Record<TraceRoute, string>> = {
  hip: 'forge-boss/hip-rx-9070-xt-2026-12-23',
  triton: 'forge-boss/triton-rx-9070-xt-2026-12-23',
}

/** 这一关的参考运行里要读的单元：bias_gelu 团队回放（HIP 分两个单元），带着卡片的 rms_norm 团队，挑战的复测。 */
const STAGE_CELLS: Readonly<Record<TraceRoute, { runs: readonly string[]; rms: string; finish: string }>> = {
  hip: {
    runs: [
      '第 1 轮：先量起点，派 fp32-gelu、mod-to-and；位与在 3×1000 上算错，float 版收下、换上',
      '第 2、3 轮：加在 float 版上的 __restrict__、少一次乘法都落在噪声带里；技术负责人说停',
    ],
    rms: '存成经验卡片，交给 rms_norm 的团队：one-pass 收下、换上',
    finish: '复测：起点和最终版本配对测 30 对；起点 ÷ 最终 ≥ 1.2 有 ★2，拷贝 ÷ 最终 ≥ 0.8 有 ★3',
  },
  triton: {
    runs: ['附：换成 Triton 路线，团队从头回放一遍'],
    rms: '附：Triton 路线的洞察黑板，带着卡片做 rms_norm：one-pass 没收下',
    finish: '附：Triton 路线，用你的编排器跑一遍、复测',
  },
}
/** 铸造城 Boss 参考运行（两条路线各一本）里 Agent 复现 rms_norm 的单元：候选 2 是 one-pass。 */
const BOSS_CELL = '练习 2：Agent 复现 rms_norm'

/** 一个配对比较：配对改进的中位数、噪声带、候选快的对数，和收没收下（照档案的写法：+91%、±0.09%、30/30）。 */
export interface PairRef {
  gain: string
  noise: string
  wins: string
  accepted: boolean
}

export interface RouteReference {
  /** 团队每一步验证在参考机器上量的：方向的 key → 数（fp32-gelu、restrict 或 hints、fewer-mul、one-pass） */
  pairs: Record<string, PairRef>
  /** mod-to-and 在哪个形状上算错：形状、错了几个、一共几个 */
  wrong: { shape: string; bad: number; of: number }
  /** 挑战的复测：起点和最终版本 */
  finish: { startMs: string; finalMs: string; speedup: string; copyRatio: string }
  /** rms_norm 的起点：拷贝一遍 x 的耗时 ÷ 它的耗时 */
  rmsRoof: string
  /** 铸造城 Boss 的参考记录里，one-pass 和同一个起点配对比的那一次 */
  bossOnePass: PairRef
}

export interface Reference {
  entry: string
  bossEntries: Readonly<Record<TraceRoute, string>>
  routes: Record<TraceRoute, RouteReference>
}

function match(text: string, pattern: RegExp, what: string): RegExpExecArray {
  const m = pattern.exec(text)
  if (!m) throw new Error(`没找到${what}`)
  return m
}

/** 正文按这些结论写：位与算错，float 版收下，两个不碰字节的小改动没收下；rms_norm 的 one-pass HIP 收下、Triton 没收下。 */
function expect(ok: boolean, what: string): void {
  if (!ok) throw new Error(`档案里的结论变了：${what}。正文和三段探索是按原来的结论写的，先改它们`)
}

/** 验证那一行（multiagent.Team 打印的）：「验证（代码）key：七种形状 ✓ 7/7；…配对测 30 对：收下：配对改进的中位数 +91%，噪声带 ±0.09%，30 对里候选快的有 30 对」。 */
const VERIFY = /^验证（代码）([a-z0-9-]+)：七种形状 ✓ \d+\/\d+；和这一轮开始时的当前版本配对测 \d+ 对：(收下|不收)：(?:候选更慢。)?配对改进的中位数 ([+−][\d.]+%)，噪声带 (±[\d.]+%)，(\d+) 对里候选快的有 (\d+) 对/

export function parseVerifies(text: string): Record<string, PairRef> {
  const out: Record<string, PairRef> = {}
  for (const line of text.split('\n')) {
    const m = VERIFY.exec(line.trim())
    if (!m) continue
    if (Object.hasOwn(out, m[1])) throw new Error(`同一个单元里 ${m[1]} 验证了两次`)
    out[m[1]] = { gain: m[3], noise: m[4], wins: `${m[6]}/${m[5]}`, accepted: m[2] === '收下' }
  }
  return out
}

export function routeReference(route: TraceRoute, stage: ArchiveEntry, boss: ArchiveEntry): RouteReference {
  const cells = STAGE_CELLS[route]
  const where = `${STAGE_ENTRY}（${route}）`
  const runText = cells.runs.map((title) => textOf(cellIn(stage, STAGE_ENTRY, title))).join('\n')
  const bias = parseVerifies(runText)
  const hint = route === 'hip' ? 'restrict' : 'hints'
  for (const key of ['fp32-gelu', hint, 'fewer-mul']) {
    if (!bias[key]) throw new Error(`${where} 里没找到 ${key} 的验证`)
  }
  expect(bias['fp32-gelu'].accepted && !bias[hint].accepted && !bias['fewer-mul'].accepted,
    `${where} 应该只收下 fp32-gelu（GELU 按 float 算）`)
  const wrong = match(runText, /验证（代码）mod-to-and：不收：停在校验。(\d+×\d+) 上第 \d+ 个元素.*?(\d+) 个里有 (\d+) 个不对/,
    `${where} 里位与在哪个形状上算错`)

  const rmsText = textOf(cellIn(stage, STAGE_ENTRY, cells.rms))
  const onePass = parseVerifies(rmsText)['one-pass']
  if (!onePass) throw new Error(`${where} 里没找到 rms_norm 团队 one-pass 的验证`)
  expect(onePass.accepted === (route === 'hip'), `${where} 里 rms_norm 的 one-pass 应该${route === 'hip' ? '收下' : '没收下'}`)
  const roof = match(rmsText, /起点 [\d.]+ ms（中位数）；拷贝一遍 x [\d.]+ ms，拷贝 ÷ 当前版本 = ([\d.]+)/, `${where} 里 rms_norm 起点的拷贝 ÷ 当前版本`)

  const finishText = textOf(cellIn(stage, STAGE_ENTRY, cells.finish))
  const times = match(finishText, /起点 ([\d.]+) ms → 最终 ([\d.]+) ms（中位数），起点 ÷ 最终 = ([\d.]+)/, `${where} 的复测`)
  const copy = match(finishText, /拷贝 ÷ 最终版本 = ([\d.]+)/, `${where} 复测里的拷贝 ÷ 最终版本`)

  const bossId = BOSS_ENTRIES[route]
  const bossRow = parseLedger(textOf(cellIn(boss, bossId, BOSS_CELL))).find((r) => r.no === 2)
  if (!bossRow) throw new Error(`${bossId} 的台账里没有候选 2`)
  expect(!bossRow.accepted, `${bossId} 里 rms_norm 的候选 2（整行留在寄存器里）应该没收下`)

  return {
    pairs: { ...bias, 'one-pass': onePass },
    wrong: { shape: wrong[1], bad: Number(wrong[3]), of: Number(wrong[2]) },
    finish: { startMs: times[1], finalMs: times[2], speedup: times[3], copyRatio: copy[1] },
    rmsRoof: roof[1],
    bossOnePass: { gain: bossRow.gain, noise: bossRow.noise, wins: bossRow.wins, accepted: bossRow.accepted },
  }
}

/** 从档案的全部条目里挑出这一关要的数；缺了哪一样就报错。 */
export function buildReference(entries: readonly { id: string; entry: ArchiveEntry }[]): Reference {
  const byId = new Map(entries.map((e) => [e.id, e.entry]))
  const get = (id: string) => {
    const entry = byId.get(id)
    if (!entry) throw new Error(`实验档案馆里没有 ${id}`)
    return entry
  }
  const stage = get(STAGE_ENTRY)
  return {
    entry: STAGE_ENTRY,
    bossEntries: BOSS_ENTRIES,
    routes: {
      hip: routeReference('hip', stage, get(BOSS_ENTRIES.hip)),
      triton: routeReference('triton', stage, get(BOSS_ENTRIES.triton)),
    },
  }
}

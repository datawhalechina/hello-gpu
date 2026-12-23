import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { evaluateStars } from '../../docs/course/lab.ts'
import { exerciseById } from '../../docs/course/outline.ts'
import {
  EXERCISE_ID, HERE, LANES, NOTEBOOK, PER_LANE, TORCH_BYTES_PER_VALUE, VALUES, applyStep, bytesOf, chunkOf, crossCount, crosses,
  exchangeKinds, laneOf, speedText, stateAfter, stepsOf,
} from '../../docs/dungeon/sort/bitonic.ts'

/**
 * 副本「排序」题目里的 16 个数（scenes/BitonicSteps.vue 按 bitonic.ts 画）：双调排序一步一步怎么比，两种放法各有几步要跨 lane。
 * 页面上「36 步」「15 步要跨 lane」也从这里算；算错了，句子和题解的数会跟着错。这道题参考记录里的数（HERE，耗时、torch.sort
 * 的 kernel 表、hg.exchanges 数的 112 条 DPP、8 条 permlanex16）逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

/** 和双调排序无关的检查：每一行都排好了吗。 */
const sorted = (values) => values.every((v, i) => i === 0 || values[i - 1] <= v)

test('16 个数 10 步排好；第 6 步做完，前 8 个从小到大、后 8 个从大到小（双调），正好接上最后一个 k', () => {
  assert.equal(stepsOf(16).length, 10)
  assert.deepEqual(stepsOf(16).slice(-4), [{ k: 16, j: 8 }, { k: 16, j: 4 }, { k: 16, j: 2 }, { k: 16, j: 1 }])
  assert.deepEqual(stateAfter(10), Array.from({ length: 16 }, (_, i) => i + 1))
  const half = stateAfter(6)
  assert.equal(sorted(half.slice(0, 8)), true)
  assert.equal(sorted([...half.slice(8)].reverse()), true)
  assert.deepEqual(stateAfter(0), [...VALUES])
  assert.throws(() => stateAfter(11), /没有第 11 步/)
  assert.throws(() => stepsOf(12), /不是 2 的幂/)
})

test('步数和数据无关：2^p 个数 p(p + 1) / 2 步；随便哪组数（有重复的也行）都排对', () => {
  for (let p = 1; p <= 8; p++) assert.equal(stepsOf(2 ** p).length, (p * (p + 1)) / 2)
  let seed = 7
  const random = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) % 50
  for (const n of [2, 4, 32, 256]) {
    for (let trial = 0; trial < 5; trial++) {
      const values = Array.from({ length: n }, random)
      const done = stepsOf(n).reduce((state, { k, j }) => applyStep(state, k, j), values)
      assert.deepEqual(done, [...values].sort((a, b) => a - b), `n = ${n}`)
    }
  }
})

test('放法：隔着放时第 e 个在 lane e % 4，挨着放时在 lane ⌊e / 4⌋；16 个数 10 步，隔着放 7 步要跨 lane，挨着放 3 步', () => {
  assert.deepEqual(Array.from({ length: 8 }, (_, e) => laneOf(e, chunkOf('strided'))), [0, 1, 2, 3, 0, 1, 2, 3])
  assert.deepEqual(Array.from({ length: 8 }, (_, e) => laneOf(e, chunkOf('blocked'))), [0, 0, 0, 0, 1, 1, 1, 1])
  assert.equal(crosses(1, 1), true)
  assert.equal(crosses(4, 1), false, '隔着放时差 4 是同一个 lane 的下一个寄存器')
  assert.equal(crosses(2, 4), false)
  assert.equal(crosses(8, 4), true)
  assert.deepEqual(crossCount(16, chunkOf('strided')), { steps: 7, exchanges: 28 })
  assert.deepEqual(crossCount(16, chunkOf('blocked')), { steps: 3, exchanges: 12 })
  assert.equal(LANES * PER_LANE, VALUES.length)
})

test('Notebook 的数：一行 256 个 36 步；隔着放 30 步要跨 lane，一个 lane 8 个挨着放只有 15 步：112 条 DPP、8 条 permlanex16', () => {
  assert.equal(stepsOf(NOTEBOOK.cols).length, 36)
  assert.deepEqual(crossCount(NOTEBOOK.cols, 1, NOTEBOOK.lanes), { steps: 30, exchanges: 240 })
  assert.deepEqual(crossCount(NOTEBOOK.cols, NOTEBOOK.perLane, NOTEBOOK.lanes), { steps: 15, exchanges: 120 })
  // 挨着放：lane 号差 1、2、4、8 的 14 步用 DPP，差 16 的 1 步（j = 128）用 permlanex16
  assert.deepEqual(exchangeKinds(NOTEBOOK.cols, NOTEBOOK.perLane), { dpp: 112, permlane: 8 })
  assert.deepEqual(exchangeKinds(NOTEBOOK.cols, 1), { dpp: 208, permlane: 32 })
  assert.equal(bytesOf(), 2 ** 28, '131072 × 256 个 FP32，读一遍、写一遍：256 MiB')
  assert.equal(TORCH_BYTES_PER_VALUE, 5 * 8, 'torch.sort 一个数至少搬 40 字节，是只排数的 5 倍')
})

// ── 实测：这道题的参考记录 ────────────────────────────────────────────────

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  // 倍数是用表里 4 位有效数字的耗时算的，和全精度算的最后一位可以差 1
  const same = (cell, v) => cell === v || (v.endsWith('×') && cell.endsWith('×') && Math.abs(parseFloat(cell) - parseFloat(v)) < 0.0101)
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).some((cell) => same(cell, v))))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

/** hg.trace 打印的「label：启动了 ……」下面那张 kernel 表（列之间至少两个空格）：[{ op, kernel, us, share }]。 */
function traceRows(lines, label) {
  const start = lines.findIndex((l) => l.startsWith(`${label}：启动了`))
  assert.ok(start >= 0, `找不到 ${label} 的 trace`)
  const rows = []
  for (const line of lines.slice(start + 1)) {
    if (!line.trim()) break
    const cols = line.trim().split(/\s{2,}/)
    if (cols.length === 6 && /^\d+$/.test(cols[0])) rows.push({ op: cols[1], kernel: cols[2], us: cols[4], share: cols[5] })
  }
  return rows
}

test('这道题参考记录里的耗时、torch.sort 的 kernel 表和换数的指令，和档案条目里打印的逐个对得上', () => {
  for (const [route, kernel] of [['hip', 'sort_rows'], ['triton', 'sort_kernel']]) {
    const { entry, board, radix, exchanges } = HERE[route]
    // 交成绩那张表，「相对 torch」那一列也对得上；凭证里的测量项（全精度）取 4 位有效数字，同表里打印的
    const lines = outputLines(entry, 'board = hg.compare(')
    for (const [name, ms] of Object.entries(board)) hasRow(lines, name, [String(ms), `${speedText(board.torch, ms)}×`], entry)
    const { metrics } = archive(entry).credential
    assert.deepEqual(['torch_ms', 'copy_ms', 'median_ms'].map((k) => Number(metrics[k].toPrecision(4))), [board.torch, board.copy, board.mine])
    // 动手里 torch.sort 的 trace：最后一个 kernel 是基数排序
    const rows = traceRows(outputLines(entry, 'x = torch.randn(131072, 256'), 'torch.sort')
    const last = rows.at(-1)
    assert.deepEqual({ kernels: rows.length, us: last.us, share: last.share }, radix, `${entry} 的 trace`)
    assert.equal(last.kernel, 'radixSortKVInPlace')
    // hg.exchanges 那张表：参考解那一行，DPP、permlane 之后（readlane、ds_bpermute 等、读写 LDS、等 LDS、barrier）都是 –
    const row = lines.map((l) => l.trim().split(/\s+/)).find((cols) => cols[0] === kernel && cols.length === 8)
    assert.deepEqual(row.slice(1), [String(exchanges.dpp), String(exchanges.permlane), '–', '–', '–', '–', '–'], entry)
  }
})

test('正文按参考记录写的说法：参考解两条路线都三颗星，HIP 版和 copy 差不到 1%，Triton 版慢不到 5%；torch.sort 不到 copy 的一成，基数排序占大半', () => {
  const { stars } = exerciseById(EXERCISE_ID).lab
  const [, star2, star3] = stars.map((star) => star.rule.gte)
  for (const { entry, board, radix } of [HERE.hip, HERE.triton]) {
    assert.deepEqual(evaluateStars(stars, archive(entry).credential), [true, true, true], entry)
    assert.ok(board.torch / board.mine >= star2 && board.copy / board.mine >= star3, entry)
    assert.ok(Math.abs(board.mine / board.copy - 1) < (entry === HERE.hip.entry ? 0.01 : 0.05), entry)
    assert.ok(board.copy / board.torch < 0.1 && parseFloat(radix.share) > 50, entry)
  }
  // hg.exchanges 数的和按放法算的一样：挨着放 15 步要跨 lane，差 1、2、4、8 的用 DPP，差 16 的用 permlanex16
  const blocked = crossCount(NOTEBOOK.cols, NOTEBOOK.perLane, NOTEBOOK.lanes)
  assert.deepEqual(HERE.hip.exchanges, exchangeKinds(NOTEBOOK.cols, NOTEBOOK.perLane))
  assert.equal(HERE.hip.exchanges.dpp + HERE.hip.exchanges.permlane, blocked.steps * NOTEBOOK.perLane)
})

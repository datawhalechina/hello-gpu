import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import {
  ELEMENTS, EXP_LIMIT, FP32_MAX, NOTEBOOK_COLS, ONE_READ_SLOTS, ONLINE_ORDERS, ONLINE_ROW, OVERFLOW_BASE, OVERFLOW_SHIFTS,
  PASS_READS, ROW_GROUP_THREADS, ROW_LENGTHS, STAGE_ID, TEAM_ROW, TEAM_SIZE, TEAM_STEPS, WAVE, X_BYTES, onlineSteps,
  orderedRow, rowFit, rowOutcome, softmaxRow, teamCols, teamLedger, teamPlan, twoPass, valueText,
} from '../../docs/forge/softmax/softmax.ts'
import { textOf } from './textOf.mjs'

/** 2-9 Softmax：FP32 下的溢出、一组分一行的三遍、边读边换基准、一行交给谁。 */

const close = (a, b, tol = 1e-12) => Math.abs(a - b) <= tol * Math.max(1, Math.abs(b))

// ── 指数会溢出 ────────────────────────────────────────────────────────────

test('FP32 的上限：e⁸⁸ 存得下、e⁸⁹ 是 inf，界约 88.7（同 Notebook 打印的 ln(finfo.max)）', () => {
  assert.equal(FP32_MAX, Math.fround(3.4028234663852886e38))
  assert.ok(EXP_LIMIT > 88.7 && EXP_LIMIT < 88.73)
  assert.ok(Number.isFinite(softmaxRow([88], false).exps[0]))
  assert.equal(softmaxRow([89], false).exps[0], Infinity)
})

test('Notebook 的两行：照公式直接算都是 nan（inf ÷ inf、0 ÷ 0），先减最大值和 [0, 1, 2] 的结果一样', () => {
  const reference = softmaxRow(OVERFLOW_BASE, true).out
  const big = softmaxRow([1000, 1001, 1002], false)
  assert.equal(rowOutcome(big), 'overflow')
  assert.ok(big.out.every(Number.isNaN))
  const small = softmaxRow([-1002, -1001, -1000], false)
  assert.equal(rowOutcome(small), 'underflow')
  assert.ok(small.out.every(Number.isNaN))
  for (const row of [[1000, 1001, 1002], [-1002, -1001, -1000]]) {
    const stable = softmaxRow(row, true)
    assert.equal(rowOutcome(stable), 'ok')
    assert.deepEqual(stable.out, reference)
    assert.equal(Math.max(...stable.exps), 1) // 最大的一项是 e⁰
    assert.ok(stable.sum >= 1)
  }
  assert.ok(close(reference.reduce((a, b) => a + b, 0), 1, 1e-6))
})

test('场景的五个旋钮档：−1000 全下溢，0 和 80 照算也对，87 只有 e⁸⁹ 溢出（结果 0、0、nan），1000 全溢出；先减最大值都对', () => {
  const expected = { [-1000]: 'underflow', 0: 'ok', 80: 'ok', 87: 'partial', 1000: 'overflow' }
  for (const shift of OVERFLOW_SHIFTS) {
    const row = OVERFLOW_BASE.map((v) => v + shift)
    assert.equal(rowOutcome(softmaxRow(row, false)), expected[shift], `整行加 ${shift}`)
    assert.equal(rowOutcome(softmaxRow(row, true)), 'ok', `整行加 ${shift}，先减最大值`)
  }
  const partial = softmaxRow(OVERFLOW_BASE.map((v) => v + 87), false)
  assert.deepEqual(partial.out.map(valueText), ['0', '0', 'nan'])
})

test('检查点第 1 题：[88, 88, 88, 88] 每个指数都存得下，指数和溢出，结果全是 0', () => {
  const t = softmaxRow([88, 88, 88, 88], false)
  assert.ok(t.exps.every(Number.isFinite))
  assert.equal(t.sum, Infinity)
  assert.equal(rowOutcome(t), 'sum')
  assert.deepEqual(t.out, [0, 0, 0, 0])
})

test('数的写法：inf、nan 照 PyTorch 打印；很大、很小的写成 a × 10ⁿ，进位到 10 时指数加一', () => {
  assert.equal(valueText(Infinity), 'inf')
  assert.equal(valueText(Number.NaN), 'nan')
  assert.equal(valueText(0), '0')
  assert.equal(valueText(0.09003057), '0.0900')
  assert.equal(textOf(valueText(6.076e37)), '6.08 × 10³⁷')
  assert.equal(textOf(valueText(9.996e37)), '1.00 × 10³⁸')
  assert.equal(textOf(valueText(1e-4)), '1.00 × 10⁻⁴')
  assert.equal(textOf(valueText(FP32_MAX)), '3.40 × 10³⁸')
})

// ── 一行交给一组 ──────────────────────────────────────────────────────────

test('一组分一行：线程 t 管第 t、t + 4……列，各列只归一个线程；合好的 m、s 和整行直接算的一样，结果加起来是 1', () => {
  const plan = teamPlan()
  const owned = plan.workers.flatMap((w) => w.cols).sort((a, b) => a - b)
  assert.deepEqual(owned, TEAM_ROW.map((_, c) => c))
  plan.workers.forEach((w) => assert.deepEqual(w.cols, teamCols(w.id, TEAM_ROW.length)))
  assert.equal(plan.max, Math.max(...TEAM_ROW))
  const direct = TEAM_ROW.map((v) => Math.exp(v - plan.max))
  assert.ok(close(plan.sum, direct.reduce((a, b) => a + b, 0)))
  assert.ok(close(plan.out.reduce((a, b) => a + b, 0), 1))
  // 整行最大的数不在线程 0：不合并，别的线程拿不到它
  assert.notEqual(TEAM_ROW.indexOf(plan.max) % TEAM_SIZE, 0)
})

test('三遍的账：走完读了这一行 3 遍、写 1 遍，组里合 2 次；Notebook 的一组 256 个线程每个管 16 列', () => {
  assert.deepEqual(teamLedger(0), { reads: 0, writes: 0, merges: 0 })
  assert.deepEqual(teamLedger(2), { reads: 1, writes: 0, merges: 1 })
  assert.deepEqual(teamLedger(TEAM_STEPS), { reads: 3, writes: 1, merges: 2 })
  assert.equal(teamCols(0, NOTEBOOK_COLS, ROW_GROUP_THREADS).length, ONE_READ_SLOTS)
  assert.equal(teamCols(ROW_GROUP_THREADS - 1, NOTEBOOK_COLS, ROW_GROUP_THREADS).at(-1), NOTEBOOK_COLS - 1)
})

// ── 少读一遍：在线算法 ─────────────────────────────────────────────────────

test('边读边换基准：三种顺序读完都和两遍的算法一样；原样换 3 次基准，从小到大 7 次，从大到小 0 次', () => {
  const rebases = { given: 3, up: 7, down: 0 }
  const reference = twoPass(ONLINE_ROW)
  for (const { key } of ONLINE_ORDERS) {
    const steps = onlineSteps(orderedRow(key))
    const last = steps.at(-1)
    assert.equal(last.m, reference.m, key)
    assert.ok(close(last.s, reference.s), key)
    assert.equal(steps.filter((s) => s.rebased).length, rebases[key], key)
    for (const s of steps.slice(2)) {
      // 最大值没变乘的是 e⁰ = 1；变了乘 e^(旧 m − 新 m)
      assert.ok(close(s.scale, s.rebased ? Math.exp(s.prevM - s.m) : 1), `${key} 第 ${s.k} 个`)
    }
  }
  assert.equal(onlineSteps(ONLINE_ROW)[1].scale, 0) // 第一个数：m 从 −∞ 起，s 是 0
})

test('组里合的时候也换基准（同 Notebook 的 online）：每个线程各记一份 (m, s)，换到整行的 m 再加，等于整行的指数和', () => {
  for (const size of [1, 2, 3, TEAM_SIZE, ONLINE_ROW.length]) {
    const parts = Array.from({ length: size }, (_, t) => onlineSteps(teamCols(t, ONLINE_ROW.length, size).map((c) => ONLINE_ROW[c])).at(-1))
    const rowMax = Math.max(...parts.map((p) => p.m))
    const s = parts.reduce((sum, p) => sum + (p.k === 0 ? 0 : p.s * Math.exp(p.m - rowMax)), 0)
    assert.equal(rowMax, twoPass(ONLINE_ROW).m, `${size} 个线程`)
    assert.ok(close(s, twoPass(ONLINE_ROW).s), `${size} 个线程`)
  }
})

// ── 原理：一行交给谁、读几遍 ───────────────────────────────────────────────

test('一行交给谁：256 列一组每个线程 1 个、一个 wave 8 个；4096 列一组正好 16 个装得下；26 万列只有 256 行，一行一个 wave 只派 256 个', () => {
  const [short, mid, long] = ROW_LENGTHS.map((cols) => [rowFit(cols, ROW_GROUP_THREADS), rowFit(cols, WAVE)])
  assert.deepEqual(short.map((f) => [f.perThread, f.fits]), [[1, true], [8, true]])
  assert.deepEqual(mid.map((f) => [f.perThread, f.fits]), [[16, true], [128, false]])
  assert.deepEqual(long.map((f) => [f.perThread, f.fits]), [[1024, false], [8192, false]])
  assert.equal(mid[0].rows, 16384)
  assert.equal(long[1].rows, 256)
  assert.equal(long[1].waves, 256)
  assert.equal(long[0].waves, 256 * (ROW_GROUP_THREADS / WAVE))
  for (const cols of ROW_LENGTHS) assert.equal(rowFit(cols, WAVE).rows * cols, ELEMENTS)
})

test('读几遍：只读一遍搬的正好是 hg.compare 的 bytes_moved = 8 × numel；三遍是它的 2 倍', () => {
  assert.equal((PASS_READS.one_read + 1) * X_BYTES, 8 * ELEMENTS)
  assert.equal((PASS_READS.three_pass + 1) / (PASS_READS.one_read + 1), 2)
  assert.ok(PASS_READS.three_pass > PASS_READS.online && PASS_READS.online > PASS_READS.one_read)
})

test('星级规则够得着：★1 校验全对；★2、★3 都只比 torch.softmax 的耗时，打败它就是比值不小于 1', () => {
  const outline = JSON.parse(readFileSync(new URL('../../docs/course/outline.json', import.meta.url), 'utf8'))
  const [one, two, three] = outline.stages.find((s) => s.id === STAGE_ID).lab.stars.map((star) => star.rule)
  assert.equal(one.checksAll, true)
  for (const rule of [two, three]) assert.deepEqual(rule.ratio, ['torch_ms', 'median_ms'])
  assert.ok(two.gte > 0 && two.gte < three.gte)
  assert.equal(three.gte, 1)
})

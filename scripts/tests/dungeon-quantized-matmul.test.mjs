import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { evaluateStars } from '../../docs/course/lab.ts'
import { exerciseById } from '../../docs/course/outline.ts'
import {
  EXERCISE_ID, HERE, QMAX, QUANT_ERRORS, W_ROW, X, bytesOf, dotOf, largestSum, quantize, quantizeRows, scalesOf, speedText,
} from '../../docs/dungeon/quantized-matmul/quant.ts'

/**
 * 副本「量化矩阵乘」题目里的小 x（scenes/ScaleRows.vue 按 quant.ts 画）：每行一个 scale 和整个一个 scale 各量化成什么、
 * 还原回来差多少，点积怎样先整数乘加、最后乘一次 scale。算错了，小场景的整数、误差和句子会跟着错。
 * 这道题参考记录里的数（HERE、QUANT_ERRORS）逐个核对档案原文，正文按这些数写的说法也查一遍（星级规则在 outline.json 的 lab.stars）。
 */

const absMax = (values) => Math.max(...values.map(Math.abs))

test('每行一个 scale：每行最大的数正好对到 ±127，还原回来最多差半格（这一行最大值的 0.5 / 127）', () => {
  const rows = quantizeRows(X, 'row')
  for (const [i, row] of rows.entries()) {
    assert.equal(row.scale, absMax(X[i]) / QMAX)
    assert.equal(Math.max(...row.q.map(Math.abs)), QMAX)
    assert.equal(row.q.every((v) => Number.isInteger(v) && Math.abs(v) <= QMAX), true)
    assert.equal(row.back.every((b, k) => Math.abs(b - X[i][k]) <= row.scale / 2 + 1e-12), true)
    assert.equal(row.error <= 0.5 / QMAX + 1e-12, true, `第 ${i} 行差 ${row.error}`)
  }
})

test('整个 x 一个 scale：被第 2 行撑大 20 多倍，第 0、1 行只剩几个整数，差到 8% 以上；第 2 行和每行一个时一样', () => {
  const [whole] = new Set(scalesOf(X, 'whole'))
  assert.equal(whole, absMax(X.flat()) / QMAX)
  assert.equal(whole / scalesOf(X, 'row')[0] > 20, true)
  const rows = quantizeRows(X, 'whole')
  assert.deepEqual(rows[0].q, [5, -3, 2, -1, 1, -1])
  assert.equal(rows[0].error > 0.08 && rows[1].error > 0.08, true)
  assert.deepEqual(rows[2].q, quantizeRows(X, 'row')[2].q)
})

test('点积：先整数乘、整数加，最后乘一次 sx · sw，和先还原再乘一样（scale 提到求和外面）', () => {
  for (const mode of ['row', 'whole']) {
    for (let i = 0; i < X.length; i++) {
      const dot = dotOf(i, mode)
      assert.equal(Number.isInteger(dot.sum), true)
      assert.equal(dot.sum, dot.q.reduce((sum, q, k) => sum + q * dot.r[k], 0))
      const dequantized = dot.q.reduce((sum, q, k) => sum + (q * dot.sx) * (dot.r[k] * dot.sw), 0)
      assert.equal(Math.abs(dot.scaled - dequantized) < 1e-12, true)
      assert.equal(dot.exact, X[i].reduce((sum, v, k) => sum + v * W_ROW[k], 0))
    }
  }
  assert.deepEqual(quantize(W_ROW, absMax(W_ROW) / QMAX), dotOf(0).r)
  assert.throws(() => dotOf(3), /没有第 3 行/)
})

test('每行一个 scale 时三行的点积都差不到 1%；整个一个 scale 时第 0、1 行差到 5% 以上', () => {
  const drift = (dot) => Math.abs(dot.scaled - dot.exact) / Math.abs(dot.exact)
  for (let i = 0; i < X.length; i++) assert.equal(drift(dotOf(i, 'row')) < 0.01, true, `第 ${i} 行`)
  assert.equal(drift(dotOf(0, 'whole')) > 0.05 && drift(dotOf(1, 'whole')) > 0.05, true)
})

test('Notebook 的数：K = 4096 时整数和最多 4096 × 127 × 127，INT32 装得下；INT8 的 x、w 是 FP16 的一半', () => {
  assert.equal(largestSum(), 4096 * 127 * 127)
  assert.equal(largestSum() < 2 ** 31 - 1, true)
  // K 要超过 133144（2³¹ ÷ 127²）才可能装不下
  assert.equal(largestSum(133144) <= 2 ** 31 - 1 && largestSum(133145) > 2 ** 31 - 1, true)
  const bytes = bytesOf()
  assert.equal(bytes.int8 * 2, bytes.fp16)
  assert.equal(bytes.int8, 32 * 2 ** 20)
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

test('这道题参考记录里的耗时、误差和 WMMA 的条数，和档案条目里打印的逐个对得上', () => {
  const { row, whole, relative } = QUANT_ERRORS
  for (const route of ['hip', 'triton']) {
    const { entry, intMm, board } = HERE[route]
    // 动手第一、二段的误差：两条路线打印的一样
    const errors = [...outputLines(entry, 'def quantize(v):'), ...outputLines(entry, 'w = torch.randn(4096')]
    for (const line of [
      `每行一个 scale：还原回来最多差这一行最大值的 ${row[0]}（第 0 行）、${row[1]}（第 7 行）`,
      `整个一个 scale：还原回来最多差这一行最大值的 ${whole[0]}（第 0 行）、${whole[1]}（第 7 行）`,
      `量化带来的相对误差： ${relative}`,
    ]) assert.ok(errors.includes(line), `${entry}：${line}`)
    // 动手里 torch._int_mm 那张表、交成绩那张表，「相对 torch」那一列也对得上
    const handsOn = outputLines(entry, 'try:  # 这版 PyTorch')
    for (const [name, ms] of Object.entries(intMm)) hasRow(handsOn, name, [String(ms), `${speedText(intMm.torch, ms)}×`], `${entry} 的动手`)
    const lines = outputLines(entry, 'out = torch.empty(4096, 4096')
    for (const [name, ms] of Object.entries(board)) hasRow(lines, name, [String(ms), `${speedText(board.torch, ms)}×`], entry)
    // 凭证里的测量项（全精度）取 4 位有效数字，同表里打印的
    const { metrics } = archive(entry).credential
    assert.deepEqual(['torch_ms', 'median_ms'].map((k) => Number(metrics[k].toPrecision(4))), [board.torch, board.mine])
    // 两张表每一行的「占峰值算力」（倒数第二列）都超过 100%
    const rows = [...handsOn, ...lines].map((l) => l.split(/\s+/)).filter((cols) => cols.length === 7 && cols[6].endsWith('×'))
    assert.equal(rows.length, 4, entry)
    for (const cols of rows) assert.ok(parseFloat(cols[5]) > 100, `${entry} 的 ${cols[0]}：${cols[5]}`)
  }
  // HIP 版 hg.isa 读 WMMA 那一行：编出的 v_wmma_i32_16x16x16_iu8 都带 neg_lo:[1,1,0]（A、B 有符号，正文「两个 true」那一句）
  const wmma = outputLines(HERE.hip.entry, 'config = {"block": 256}').filter((l) => l.includes('v_wmma_i32_16x16x16_iu8'))
  assert.equal(wmma.length, HERE.hip.wmma)
  assert.ok(wmma.every((l) => l.includes('neg_lo:[1,1,0]')))
})

test('正文按参考记录写的说法：torch._int_mm 比 torch.mm 快；HIP 版参考解两颗星，Triton 版三颗星；HIP 版一圈 16 条 WMMA', () => {
  const { stars } = exerciseById(EXERCISE_ID).lab
  const [, star2, star3] = stars.map((star) => star.rule.gte)
  const ratio = (table, name) => table.torch / table[name]
  const { hip, triton } = HERE
  for (const { intMm } of [hip, triton]) assert.ok(intMm.int_mm < intMm.torch)
  assert.ok(ratio(hip.board, 'mine') >= star2 && ratio(hip.board, 'mine') < star3, 'HIP 版过了 ★2，没到 ★3')
  assert.deepEqual(evaluateStars(stars, archive(hip.entry).credential), [true, true, false])
  assert.ok(ratio(triton.board, 'mine') >= star3)
  assert.deepEqual(evaluateStars(stars, archive(triton.entry).credential), [true, true, true])
  assert.ok(triton.intMm.int_mm < triton.board.mine, 'Triton 版的参考解比动手里的 torch._int_mm 慢一些')
  assert.equal(hip.wmma, 2 * 2 * 4, 'K 一圈走 32：两步，每步读 A 的 2 份、B 的 4 份')
  // 每行一个 scale：第 0、7 行都差 0.5 / 127；整个一个 scale：第 7 行（最大的那一行）和每行一个时一样
  const { row, whole } = QUANT_ERRORS
  assert.deepEqual(row, [`${(50 / QMAX).toFixed(2)}%`, `${(50 / QMAX).toFixed(2)}%`])
  assert.ok(whole[1] === row[1] && parseFloat(whole[0]) > parseFloat(row[0]))
})

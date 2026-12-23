import assert from 'node:assert/strict'
import test from 'node:test'
import { checkArchive, loadArchive } from '../course/lab-data-check.mjs'
import { stageById } from '../../docs/course/outline.ts'
import {
  TABLE_SOURCES, autotuneRunOf, buildEvidence, cellIn, compareTablesIn, parseLedger, shapeTableOf,
} from '../../docs/trial/experiment-method/archive.ts'
import {
  THRESHOLD, changeOf, changeText, flipsOf, geomean, rankOf, safeWaysOf, speedOf, spreadOf, stepOf, tableById, tuneBest,
  tunePlan, twoShapeTables, verdictOf, wayIndex, winnerOf,
} from '../../docs/trial/experiment-method/method.ts'
import {
  CALLS, CHALLENGE_TABLE, NEXT_STEPS, RECORD_STYLES, ROUNDS, STAR_LABELS, TARGETS,
  answerReport, callOf, emptyReport, judge, nextOf, normalizeReport, recordOf, reportLines,
} from '../../docs/trial/experiment-method/challenge.ts'

/**
 * 3-10 实验方法：负结果与适用边界。这一关的数全部在构建时从实验档案馆读（archive.ts 的 buildEvidence），这里拿同一份档案
 * 核对：读出来的数和档案原文对得上，表的形状没有弄反；门槛、翻转、自动调参的推演照规则算；正文和挑战按这些数写的说法
 * 仍然成立（档案换了数、说法不成立时，单测先报出来，改正文）；挑战的每颗星都有成立和不成立的样例。
 */

const { errors, entries } = checkArchive(loadArchive())
const evidence = buildEvidence(entries)
const entryById = (id) => entries.find((e) => e.id === id).entry
const T8 = tableById(evidence, 'gemm-matrix-cores-triton')
const T5 = tableById(evidence, 'memory-advanced-hip')
const T5T = tableById(evidence, 'memory-advanced-triton')
const T6 = tableById(evidence, CHALLENGE_TABLE)
const way = (t, name) => wayIndex(t, name)

/** 档案原文里，说明是 cell 的单元打印的第 nth 张 hg.compare 表里，名字是 name 的那一行的中位数。 */
function archivedMs(entry, cell, nth, name) {
  const text = compareTablesIn(cellIn(entryById(entry), entry, cell))[nth]
  const line = text.split('\n').find((l) => l.startsWith(`${name} `))
  assert.ok(line, `${entry} 的第 ${nth + 1} 张表里没有 ${name}`)
  return Number(line.slice(name.length).trim().split(/\s+/)[0])
}

// ── 从档案里读 ────────────────────────────────────────────────────────────

test('档案通过检查；九张表、四个自动调参的例子、台账和负结果都读得出来', () => {
  assert.deepEqual(errors, [])
  assert.equal(evidence.tables.length, TABLE_SOURCES.length)
  assert.equal(twoShapeTables(evidence).length, 8)
  assert.deepEqual(evidence.tune.map((c) => c.id), ['route-advanced-triton', 'memory-advanced-triton', 'gemm-tiling-triton', 'gemm-matrix-cores-triton'])
  assert.equal(evidence.loop.rows.length, 4)
  for (const r of evidence.negatives) {
    assert.ok(entries.some((e) => e.id === r.entry), `${r.id} 指向的 ${r.entry} 不在档案里`)
    for (const [key, value] of Object.entries(r)) assert.doesNotMatch(String(value), /undefined|NaN|Infinity/, `${r.id}.${key}`)
  }
  assert.equal(new Set(evidence.negatives.map((r) => r.id)).size, evidence.negatives.length)
  assert.deepEqual([...new Set(evidence.negatives.map((r) => r.kind))].sort(), ['noise', 'partial', 'slower', 'wrong'])
})

test('表里的中位数照抄档案原文：两张 hg.compare 表按形状的先后对上，基线也是那一行', () => {
  for (const t of evidence.tables) {
    t.shapes.forEach((_, s) => {
      assert.equal(t.baseMs[s], archivedMs(t.entry, t.cell, s, t.baseline), `${t.id} 第 ${s + 1} 个形状的基线`)
      t.ways.forEach((name, w) => assert.equal(t.ms[s][w], archivedMs(t.entry, t.cell, s, name), `${t.id}：${name}`))
    })
  }
  // 抽几格和档案原文的数对一对，防止整张表读串
  assert.equal(T8.ms[0][way(T8, '128×256×32 · 8 个 wave · 2 级')], 1.279)
  assert.equal(T8.ms[1][way(T8, '128×128×64 · 8 个 wave · 2 级')], 0.183)
  assert.equal(T6.ms[1][way(T6, 'DPP · 4 个数')], 0.0481)
})

test('两张表的先后弄反了、图上的数对不上，就报错，不会悄悄把形状弄反', () => {
  const source = TABLE_SOURCES.find((s) => s.id === 'gemm-matrix-cores-triton')
  const entry = structuredClone(entryById(source.entry))
  const cell = entry.cells.find((c) => c.title === source.cell)
  const texts = cell.outputs.filter((o) => o.kind === 'text')
  const [head, ...rest] = compareTablesIn(cell)
  texts[0].text = [...rest, head].join('\n')
  for (const o of texts.slice(1)) o.text = ' '
  assert.throws(() => shapeTableOf(source, entry), /图上是/)
  assert.throws(() => shapeTableOf({ ...source, cell: '没有这个单元' }, entry), /要正好 1 个/)
})

test('2-6 参考运行里真跑的 autotune：key 只有 n，12 个候选，组数换成 4 倍也没重新挑', () => {
  const run = autotuneRunOf(entryById('forge-route-advanced/triton-rx-9070-xt-2026-12-23'))
  assert.deepEqual(run.key, ['n'])
  assert.equal(run.candidates, 12)
  assert.deepEqual(run.picks.map((p) => p.config), ['BLOCK 1024 · num_warps 4', 'BLOCK 1024 · num_warps 4'])
})

test('2-13 的台账照原文读：四个候选只收下第 3 个，没收下的有校验失败和落在噪声带里两种', () => {
  const rows = evidence.loop.rows
  assert.deepEqual(rows.map((r) => [r.no, r.accepted]), [[1, false], [2, false], [3, true], [4, false]])
  assert.deepEqual(rows[0], { no: 1, change: '取模换成位与', check: '✗ 3×1000', gain: '—', noise: '—', wins: '—', accepted: false })
  assert.deepEqual([rows[1].change, rows[1].gain, rows[1].noise, rows[1].wins], ['三个指针加 __restrict__', '+0.00%', '±0.06%', '13/30'])
  assert.deepEqual([rows[3].change, rows[3].gain, rows[3].noise], ['少一次乘法', '+0.05%', '±0.14%'])
  assert.throws(() => parseLedger('没有表'), /表头/)
})

test('门槛的依据：同一个 SDPA 在 3-9 Triton 参考运行的三张表里差了将近 2%，HIP 那次不到 1%，naive 都很稳；门槛比它们都宽', () => {
  const find = (route, name) => evidence.repeats.find((r) => r.route === route && r.name === name)
  assert.deepEqual(find('triton', 'torch').ms, [2.031, 2.062, 2.068])
  const widest = spreadOf(find('triton', 'torch').ms)
  assert.ok(widest > 0.015 && widest < THRESHOLD / 2)
  assert.ok(spreadOf(find('hip', 'torch').ms) < 0.01)
  assert.ok(Math.max(spreadOf(find('triton', 'naive').ms), spreadOf(find('hip', 'naive').ms)) < 0.005)
})

// ── 门槛、翻转、几何平均 ──────────────────────────────────────────────────

test('变化对称：换过来只变号；快出、慢出门槛按显示的精度判，写成「快 x%」「慢 x%」', () => {
  assert.equal(changeOf(1.25, 1), 0.25)
  assert.equal(changeOf(1, 1.25), -0.25)
  assert.equal(verdictOf(0.0495), 'faster') // 写出来是「快 5.0%」，就算过了 5%
  assert.equal(verdictOf(0.0494), 'same')
  assert.equal(verdictOf(-0.06), 'slower')
  assert.equal(verdictOf(0.03, 0.02), 'faster')
  assert.equal(verdictOf(0.09, 0.1), 'same')
  assert.equal(changeText(0.0094), '快 0.9%')
  assert.equal(changeText(-0.254), '慢 25%')
  assert.equal(changeText(2.1), '快 210%')
  assert.equal(changeText(0), '差不到 0.1%')
})

test('几何平均：2 倍和 0.5 倍合起来是 1 倍；不是正数就报错', () => {
  assert.ok(Math.abs(geomean([2, 0.5, 1]) - 1) < 1e-12)
  assert.ok(Math.abs(geomean([4, 1]) - 2) < 1e-12)
  assert.throws(() => geomean([1, 0]), /正数/)
  assert.throws(() => geomean([]), /至少/)
})

test('排名翻转要两边都差出门槛：3-8 Triton 有一处，门槛 10% 时还在，3-6 Triton 的就不算了；3-5 Triton 赢家不同却不算', () => {
  const wide = way(T8, '128×256×32 · 8 个 wave · 2 级')
  assert.deepEqual(flipsOf(T8).map((f) => [f.first, T8.ways[f.second]]).sort(),
    [[wide, '128×128×32 · 8 个 wave · 2 级']])
  const at10 = twoShapeTables(evidence).filter((t) => flipsOf(t, 0.1).length).map((t) => t.id)
  assert.deepEqual(at10, ['memory-advanced-hip', 'gemm-matrix-cores-hip', 'gemm-matrix-cores-triton'])
  // 每一处翻转：在第一个形状上 first 快出门槛，在第二个形状上慢出门槛
  for (const t of twoShapeTables(evidence)) {
    for (const f of flipsOf(t)) {
      assert.equal(verdictOf(stepOf(t, 0, f.second, f.first)), 'faster')
      assert.equal(verdictOf(stepOf(t, 1, f.second, f.first)), 'slower')
    }
  }
  assert.notEqual(winnerOf(T5T, 0), winnerOf(T5T, 1))
  assert.equal(flipsOf(T5T).length, 0)
  assert.equal(twoShapeTables(evidence).filter((t) => flipsOf(t).length).length, 4)
})

test('每张两个形状的表都有一种写法两边都不输；3-8 Triton 是 128 × 128 × 64，不是大矩阵上最快的那一个', () => {
  for (const t of twoShapeTables(evidence)) assert.ok(safeWaysOf(t).length >= 1, t.id)
  assert.deepEqual(safeWaysOf(T8).map((w) => T8.ways[w]), ['128×128×64 · 8 个 wave · 2 级'])
  assert.equal(T8.ways[winnerOf(T8, 0)], '128×256×32 · 8 个 wave · 2 级')
})

// ── 自动调参的推演 ────────────────────────────────────────────────────────

test('autotune 只挑一次：第一次调用现挑，后面都用缓存；每种各挑一次时都是那种条件下最快的', () => {
  const sweep = evidence.tune[0]
  const once = tunePlan(sweep, { each: false, first: 0 })
  assert.deepEqual(once.map((s) => [s.condition, s.tuned]), [[0, true], [1, false], [2, false]])
  assert.ok(once.every((s) => s.config === once[0].config))
  const each = tunePlan(sweep, { each: true, first: 2 })
  assert.deepEqual(each.map((s) => s.condition), [2, 0, 1])
  assert.ok(each.every((s) => s.tuned && s.config === s.best && s.change === 0))
  // 用的不是最快的那个时，change 是负数：慢了多少
  assert.ok(once.slice(1).every((s) => s.change < 0))
})

test('正文的说法：最快的配置跟着组数变；先在每个 CU 8 组时挑，回到 1 组时慢得最多；8 组时最快的两个差不到门槛', () => {
  const sweep = evidence.tune[0]
  const best = sweep.conditions.map((_, c) => sweep.configs[tuneBest(sweep, c)])
  assert.equal(new Set(best).size, sweep.conditions.length, `每种组数的最快配置应该都不一样：${best.join('、')}`)
  const fromLast = tunePlan(sweep, { each: false, first: sweep.conditions.length - 1 })
  const toFirst = fromLast.find((s) => s.condition === 0).change
  const fromFirst = tunePlan(sweep, { each: false, first: 0 }).at(-1).change
  assert.ok(toFirst < fromFirst && verdictOf(toFirst) === 'slower', `${changeText(toFirst)}、${changeText(fromFirst)}`)
  const top = [...sweep.values.at(-1)].sort((a, b) => b - a)
  assert.ok(top[0] / top[1] - 1 < THRESHOLD)
})

test('正文的说法：3-8 Triton 只在大矩阵上挑，K 长的矩阵慢出门槛；反过来只差一点', () => {
  const c = evidence.tune.find((x) => x.id === T8.id)
  assert.equal(verdictOf(tunePlan(c, { each: false, first: 0 }).at(-1).change), 'slower')
  assert.equal(verdictOf(tunePlan(c, { each: false, first: 1 }).at(-1).change), 'same')
  // 3-7 Triton：两个形状最快的是同一种，只挑一次不吃亏
  const gemm = evidence.tune.find((x) => x.id === 'gemm-tiling-triton')
  assert.ok(tunePlan(gemm, { each: false, first: 0 }).every((s) => s.config === s.best))
})

// ── 热身和探索一的说法 ────────────────────────────────────────────────────

test('热身：128 × 256 × 32 大矩阵上最快，K 长的矩阵上排第 3，两种 128 × 128 都比它快；大矩阵上和 128 × 128 × 64 分不出', () => {
  const wide = way(T8, '128×256×32 · 8 个 wave · 2 级')
  const square = way(T8, '128×128×64 · 8 个 wave · 2 级')
  assert.equal(rankOf(T8, 0, wide), 1)
  assert.equal(rankOf(T8, 1, wide), 3)
  assert.ok(speedOf(T8, 1, way(T8, '128×128×32 · 8 个 wave · 2 级')) > speedOf(T8, 1, wide))
  assert.equal(winnerOf(T8, 1), square)
  assert.equal(verdictOf(stepOf(T8, 0, wide, square)), 'same')
  assert.equal(verdictOf(stepOf(T8, 1, square, wide)), 'slower')
})

test('3-5 HIP：每行多留一个只管小矩阵，对角顺序只管大矩阵；两样都做，两个形状都过了那一关的目标', () => {
  const base = way(T5, '不留空 · 一行一行')
  const pad = way(T5, '每行多留一个 · 一行一行')
  const diag = way(T5, '不留空 · 对角')
  const both = way(T5, '每行多留一个 · 对角')
  assert.deepEqual([0, 1].map((s) => verdictOf(stepOf(T5, s, base, pad))), ['same', 'faster'])
  assert.deepEqual([0, 1].map((s) => verdictOf(stepOf(T5, s, base, diag))), ['faster', 'same'])
  const goals = stageById('trial-memory-advanced').lab.stars.slice(1).map((star) => star.rule.gte)
  assert.ok(speedOf(T5, 0, both) >= goals[0] && speedOf(T5, 1, both) >= goals[1])
})

// ── 挑战 ──────────────────────────────────────────────────────────────────

test('挑战的目标就是 3-6 关的 ★2、★3；三行的答案、下一步、负结果的记法按档案的数现算', () => {
  assert.deepEqual(TARGETS, [0.8, 0.7])
  assert.deepEqual(ROUNDS.map((r) => callOf(T6, r)), ['second', 'both', 'both'])
  assert.equal(nextOf(T6), 'lanes')
  assert.equal(recordOf(T6), 'scoped')
  // 「下一步」那一问的前提：只做了 8 个 wave 的那一版，大矩阵到了、小矩阵没到
  const w = way(T6, 'DPP · 8 个 wave')
  assert.ok(speedOf(T6, 0, w) >= TARGETS[0] && speedOf(T6, 1, w) < TARGETS[1])
  assert.equal(STAR_LABELS.length, 3)
})

test('判星：全对三颗；下一步错了没有 ★2，负结果记错了没有 ★3', () => {
  const right = answerReport(T6)
  assert.deepEqual(judge(right, T6).earned, [true, true, true])
  for (const next of NEXT_STEPS.filter((x) => x !== right.next)) {
    assert.deepEqual(judge({ ...right, next }, T6).earned, [true, false, true], next)
  }
  for (const record of RECORD_STYLES.filter((x) => x !== right.record)) {
    assert.deepEqual(judge({ ...right, record }, T6).earned, [true, true, false], record)
  }
})

test('判星：哪一行判错了一颗都不发，错误写成「现象 + 原因 + 怎么改」，指出正确的说法；没写完也说清还差什么', () => {
  const right = answerReport(T6)
  for (const round of ROUNDS) {
    for (const call of CALLS.filter((c) => c !== right.calls[round.id])) {
      const verdict = judge({ ...right, calls: { ...right.calls, [round.id]: call } }, T6)
      assert.deepEqual(verdict.earned, [false, false, false])
      assert.ok(verdict.error.symptom.includes(round.change) && verdict.error.cause && verdict.error.fix.startsWith('改成'), `${round.id}=${call}`)
    }
  }
  const blank = judge(emptyReport(), T6)
  assert.deepEqual(blank.earned, [false, false, false])
  assert.match(blank.error.symptom, /还空着/)
  assert.deepEqual(judge({ ...right, record: null }, T6).earned, [false, false, false])
})

test('草稿坏了只留认得的项；报告预览每一项一行，没写的写「还没写」', () => {
  assert.deepEqual(normalizeReport(null), emptyReport())
  assert.deepEqual(normalizeReport({ calls: { lanes: 'both', waves: 'nope' }, next: 'stop', record: 42 }),
    { calls: { lanes: 'both', waves: null, both: null }, next: 'stop', record: null })
  const lines = reportLines(T6, emptyReport())
  assert.equal(lines.length, ROUNDS.length + 2)
  assert.ok(lines.every((l) => l.includes('还没写')))
  assert.ok(reportLines(T6, answerReport(T6)).every((l) => !l.includes('还没写') && !/undefined|NaN/.test(l)))
})

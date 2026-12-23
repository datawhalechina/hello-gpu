import assert from 'node:assert/strict'
import test from 'node:test'
import { K, LANES, ROW, better, laneCols, roundsOf, topK } from '../../docs/dungeon/top-k/rounds.ts'

/**
 * 副本「Top-K」题目里的一行（scenes/KRounds.vue 按 rounds.ts 画）：12 个数、一组 4 个线程，找最大的 3 个。
 * 每一轮先在自己手里找，再两两合（隔 2 个、隔 1 个，同 block_argmax 的 __shfl_xor），最后敲掉找到的那一个。
 */

test('合的规矩：数大的赢，一样大时列号小的赢；谁先谁后都一样', () => {
  const nine1 = { value: 9, col: 1 }
  const nine4 = { value: 9, col: 4 }
  const eight = { value: 8, col: 7 }
  assert.deepEqual(better(nine4, nine1), nine1)
  assert.deepEqual(better(nine1, nine4), nine1)
  assert.deepEqual(better(eight, nine4), nine4)
  assert.deepEqual(better({ value: -Infinity, col: 12 }, eight), eight)
  // 换顺序合四对，结果都一样：组里每个线程拿到的是同一对。
  const pairs = [nine4, eight, nine1, { value: 6, col: 10 }]
  const orders = [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]]
  for (const order of orders) assert.deepEqual(order.map((i) => pairs[i]).reduce(better), nine1)
})

test('三轮找到的就是参考答案：两个 9 都要，先第 1 列、后第 4 列，再是第 7 列的 8', () => {
  const rounds = roundsOf()
  assert.equal(rounds.length, K)
  assert.deepEqual(rounds.map((r) => r.winner), topK())
  assert.deepEqual(topK(), [{ value: 9, col: 1 }, { value: 9, col: 4 }, { value: 8, col: 7 }])
  // 每一轮开始前，前面找到的列都敲掉了，敲掉的数不会再被选中。
  assert.deepEqual(rounds.map((r) => r.knocked), [[], [1], [1, 4]])
  for (const r of rounds) {
    for (const lane of r.lanes) {
      lane.cols.forEach((c, i) => assert.equal(lane.values[i], r.knocked.includes(c) ? -Infinity : ROW[c]))
    }
  }
})

test('每一轮：线程 t 手里是第 t、t + 4、t + 8 列，自己先挑出最大的一对；两步合完，人人手里是同一对', () => {
  const [first, second] = roundsOf()
  assert.deepEqual(first.lanes.map((l) => l.cols), [0, 1, 2, 3].map((t) => laneCols(t)))
  assert.deepEqual(first.lanes.map((l) => l.best), [
    { value: 9, col: 4 }, { value: 9, col: 1 }, { value: 6, col: 10 }, { value: 8, col: 7 },
  ])
  // 隔 2 个：线程 0 和 2、1 和 3；隔 1 个：0 和 1、2 和 3。第一轮最后一步是两个 9 相遇，列号小的赢。
  assert.deepEqual(first.merges.map((m) => [m.d, m.pairs]), [[2, [[0, 2], [1, 3]]], [1, [[0, 1], [2, 3]]]])
  assert.deepEqual(first.merges[0].results.map((p) => p.col), [4, 1, 4, 1])
  for (const r of roundsOf()) assert.deepEqual(r.merges.at(-1).results, Array(LANES).fill(r.winner))
  // 第二轮：线程 1 的 9 已经敲掉，它手里最大的换成第 5 列的 4。
  assert.deepEqual(second.lanes[1].best, { value: 4, col: 5 })
})

test('换一行、换 K、换线程数也和参考答案一样（K 等于列数时一个不漏）', () => {
  const row = [5, 5, 5, 1, -2, 5, 0, 3]
  for (const lanes of [1, 2, 4, 8]) {
    for (const k of [1, 4, row.length]) assert.deepEqual(roundsOf(row, k, lanes).map((r) => r.winner), topK(row, k))
  }
})

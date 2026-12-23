import assert from 'node:assert/strict'
import test from 'node:test'
import {
  COLS, DIRECTIONS, LANES, NOTEBOOK_COLS, NOTEBOOK_ROW_BYTES, OWNERS, ROWS, gapOf, lengthOf, needsCombine,
  readsTogether, spanBytes, stepsOf, waveReads,
} from '../../docs/dungeon/row-col-sum/sums.ts'

/**
 * 副本「行求和与列求和」题目里的小表（scenes/WaveReads.vue 按 sums.ts 画）：4 行 16 列、一队 4 个线程，
 * 四种排法下第一队线程每一步同时读哪几格。读法错了，小表就会把「挨着」画成「隔一整行」，题解的结论也跟着反了。
 */

const ALL = DIRECTIONS.flatMap((d) => OWNERS.map((o) => [d.value, o.value]))

test('小表：行和列各一个方向，只有「一组管一行」「一个线程管一列」两种排法每一步都读挨着的格子', () => {
  const together = Object.fromEntries(ALL.map(([d, o]) => [`${d}/${o}`, readsTogether(d, o)]))
  assert.deepEqual(together, { 'row/group': true, 'row/thread': false, 'col/group': false, 'col/thread': true })
  // 读反了的两种，同一步的 4 个数上下隔着一整行。
  assert.equal(gapOf(waveReads('row', 'thread', 0)), COLS)
  assert.equal(gapOf(waveReads('col', 'group', 0)), COLS)
})

test('小表：每种排法第一队线程读完它负责的和，每一格正好读一次，不多不少', () => {
  for (const [direction, owner] of ALL) {
    const seen = []
    for (let s = 0; s < stepsOf(direction, owner); s++) {
      for (const r of waveReads(direction, owner, s)) {
        assert.equal(r.index, r.row * COLS + r.col, '按行存：第 r 行第 c 列是第 r × 16 + c 格')
        seen.push(r.index)
      }
    }
    // 一组管一个和：这一队读完第 0 个和的全部格子；一个线程管一个和：这一队读完 4 个和的全部格子。
    const sums = owner === 'group' ? 1 : LANES
    const want = []
    for (let k = 0; k < sums; k++) {
      for (let i = 0; i < lengthOf(direction); i++) want.push(direction === 'row' ? k * COLS + i : i * COLS + k)
    }
    assert.deepEqual([...seen].sort((a, b) => a - b), want.sort((a, b) => a - b), `${direction}/${owner}`)
  }
})

test('小表：几步读完、读完要不要在组里合，和题解说的一样', () => {
  assert.deepEqual(ALL.map(([d, o]) => stepsOf(d, o)), [COLS / LANES, COLS, ROWS / LANES, ROWS])
  assert.equal(needsCombine('group'), true)
  assert.equal(needsCombine('thread'), false)
  // 一组管一行：线程 t 第 s 步读第 t + 4s 列，同一步的 4 个线程读同一行挨着的 4 格。
  assert.deepEqual(waveReads('row', 'group', 2).map((r) => [r.row, r.col]), [[0, 8], [0, 9], [0, 10], [0, 11]])
  // 一个线程管一列：线程 t 第 s 步读第 s 行第 t 列。
  assert.deepEqual(waveReads('col', 'thread', 3).map((r) => [r.row, r.col]), [[3, 0], [3, 1], [3, 2], [3, 3]])
})

test('Notebook 那张表：一队 32 个线程沿着一行读挨在 128 字节里，顺着一列读散在 31 整行外加 4 字节里（同 Notebook 的输出）', () => {
  assert.equal(spanBytes('row', 32), 128)
  assert.equal(spanBytes('col', 32), 31 * NOTEBOOK_COLS * 4 + 4)
  assert.equal(spanBytes('col', 32), 8126468)
  assert.equal(NOTEBOOK_ROW_BYTES, 256 * 1024)
})

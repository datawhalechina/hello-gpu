import assert from 'node:assert/strict'
import test from 'node:test'
import {
  COLS, HALF, NOTEBOOK_COLS, NOTEBOOK_HALF, NOTEBOOK_H_BYTES, NOTEBOOK_PART_BYTES, NOTEBOOK_ROWS, ROWS, cellAt,
  outputAt, partsOf, readsOf, readsRight,
} from '../../docs/dungeon/gelu-silu-fusion/gates.ts'

/**
 * 副本「GELU / SiLU 融合」题目里的小 h（scenes/GateHalves.vue 按 gates.ts 画）：每行前一半列是门 g、后一半是 u，
 * y 的第 i 个数读 h 的哪两格。下标算错了，小表会把读错的画成读对的，Notebook 里「TODO 原样只有一行的形状对」也就对不上了。
 */

/** 照 torch.chunk(h, 2, dim=-1) 拆：h 第 r 行的前 half 个是 g 的第 r 行，后 half 个是 u 的第 r 行（按一维下标）。 */
function chunk(rows, half) {
  const g = []
  const u = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < half; c++) {
      g.push(r * 2 * half + c)
      u.push(r * 2 * half + half + c)
    }
  }
  return { g, u }
}

test('按行算：y 的每个数读的正是同一行同一列的 g 和 u，换几种行数、半行长度都和 torch.chunk 拆出来的一样', () => {
  for (const [rows, half] of [[ROWS, HALF], [1, 1], [1000, 1], [3, 31], [64, 2048], [5, 7]]) {
    const { g, u } = chunk(rows, half)
    for (let i = 0; i < rows * half; i++) {
      assert.deepEqual(readsOf(i, 'row', half), { g: g[i], u: u[i] }, `rows ${rows}, half ${half}, i ${i}`)
      assert.equal(readsRight(i, 'row', half), true)
    }
  }
})

test('只看 i（TODO 原样）：第 0 行的数都读对，从第 1 行起每个数都读错；所以只有一行的形状碰巧对', () => {
  const right = Array.from({ length: ROWS * HALF }, (_, i) => readsRight(i, 'flat'))
  assert.deepEqual(right, Array.from({ length: ROWS * HALF }, (_, i) => i < HALF))
  // 小表默认看的第 5 个数（第 1 行第 1 列）：只看 i 读了第 0 行的 u、第 1 行的 g，本该读第 9、13 格。
  assert.deepEqual(outputAt(5), { row: 1, col: 1 })
  assert.deepEqual(readsOf(5, 'flat'), { g: 5, u: 9 })
  assert.deepEqual([cellAt(5), cellAt(9)].map((c) => [c.row, c.part, c.k]), [[0, 'u', 1], [1, 'g', 1]])
  assert.deepEqual(readsOf(5, 'row'), { g: 9, u: 13 })
  // Notebook 校验的七种形状里，只有一行的 (1, 2)、(1, 8192) 只看 i 也全对。
  const allRight = (rows, half) => Array.from({ length: rows * half }, (_, i) => i).every((i) => readsRight(i, 'flat', half))
  const shapes = [[1, 1], [1, 4096], [3, 31], [64, 2048], [300, 777], [64, 768], [1000, 1]]
  assert.deepEqual(shapes.map(([rows, half]) => allRight(rows, half)), [true, true, false, false, false, false, false])
})

test('h 的每一格：前一半是 g、后一半是 u，行列和一维下标对得上', () => {
  for (let index = 0; index < ROWS * COLS; index++) {
    const cell = cellAt(index)
    assert.equal(cell.row * COLS + cell.col, index)
    assert.equal(cell.part, cell.col < HALF ? 'g' : 'u')
    assert.equal(cell.k, cell.col % HALF)
  }
})

test('按 2-7 的算法数：torch 分两步搬 5 份，一个 kernel 搬 3 份；Notebook 里一份 128 MiB，h 256 MiB（同 Notebook 的 least）', () => {
  assert.equal(partsOf('steps'), 5)
  assert.equal(partsOf('fused'), 3)
  assert.equal(NOTEBOOK_HALF, NOTEBOOK_COLS / 2)
  assert.equal(NOTEBOOK_PART_BYTES, 128 * 2 ** 20)
  assert.equal(NOTEBOOK_H_BYTES, 256 * 2 ** 20)
  // Notebook 的 least = 4 * (h.numel() + y.numel())：h 读一遍、y 写一遍，就是 3 份。
  assert.equal(4 * (NOTEBOOK_ROWS * NOTEBOOK_COLS + NOTEBOOK_ROWS * NOTEBOOK_HALF), partsOf('fused') * NOTEBOOK_PART_BYTES)
})

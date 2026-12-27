import assert from 'node:assert/strict'
import test from 'node:test'
import { intensityOf } from '../../docs/trial/gemm-tiling/gemm.ts'
import { BK, ROOM, ROUNDS, THIN, VIEW, WINDOW, boxOf, drawBox, mixBox, project, roundOf } from '../../docs/trial/gemm-tiling/cube.ts'

/** 3-7 探索一的立体图（cube.ts）：方块和影子的大小对得上账，画在哪也对。 */

const BLOCKS = [16, 32, 64, 128]
/** 一条路径里的点。 */
const points = (d) => [...d.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])])
const area = (d) => {
  const p = points(d)
  return Math.abs(p.reduce((sum, [x, y], i) => sum + x * p[(i + 1) % p.length][1] - y * p[(i + 1) % p.length][0], 0)) / 2
}
const near = (a, b, tolerance = 0.02) => assert.ok(Math.abs(a - b) <= tolerance, `${a} ≠ ${b}`)
/** 面积只差路径里的坐标取两位小数那一点。 */
const sameArea = (d, value) => near(area(d), value, value * 0.002)
/** 等轴测里，三个面上一个数占的面积一样大。 */
const UNIT = Math.sqrt(3) / 2

test('一圈的账和算术强度对得上：乘加 × 2 ÷（读的数 × 4 字节），不分块也是', () => {
  for (const b of [1, ...BLOCKS]) {
    const { a, b: fromB, c, macs } = roundOf(b)
    assert.equal((2 * macs) / (4 * (a + fromB)), intensityOf(b, b))
    // 读一次用几次 = 方块 ÷ 影子
    assert.equal(macs / a, b)
    assert.equal(macs / fromB, b)
    assert.equal(macs / c, BK)
  }
  assert.deepEqual(roundOf(16), { a: 256, b: 256, c: 256, macs: 4096 })
  assert.deepEqual(roundOf(64), { a: 1024, b: 1024, c: 4096, macs: 65536 })
})

test('图按比例：影子占的面积就是它的数的个数，边长换成 4 倍，A、B 的影子到 4 倍，C 的到 16 倍', () => {
  for (const b of BLOCKS) {
    const draw = drawBox(boxOf(b, 3))
    const r = roundOf(b)
    // 方块看得见的三面和三个影子一样大
    for (const d of [draw.a, draw.side]) sameArea(d, r.a * UNIT)
    for (const d of [draw.b, draw.top]) sameArea(d, r.b * UNIT)
    for (const d of [draw.c, draw.front]) sameArea(d, r.c * UNIT)
  }
})

test('每一圈方块都在画的这一小块里，沿 K 接着走，块对得齐', () => {
  assert.equal(ROUNDS, WINDOW / BK)
  for (const b of [1, ...BLOCKS]) {
    for (let round = 0; round < ROUNDS; round++) {
      const box = boxOf(b, round)
      assert.equal(box.k0, round * BK)
      assert.equal(box.k1 - box.k0, BK)
      assert.equal(box.i1 - box.i0, Math.max(b, THIN))
      assert.equal(box.j1 - box.j0, box.i1 - box.i0)
      assert.ok(box.i0 >= 0 && box.i1 <= WINDOW && box.j0 >= 0 && box.j1 <= WINDOW && box.k1 <= WINDOW)
      // C 的块从第 0 行切起；列这边，画的一小块从第 64 列开始
      assert.equal(box.i0 % b, 0)
      assert.equal((box.j0 + 64) % b, 0)
      // 离左墙和地面都有一段，影子露得出来
      assert.ok(box.j0 >= 64 && WINDOW - box.i1 >= 64)
    }
  }
})

test('影子落在墙和地面上：C 的影子不随圈数动，A、B 的跟着方块沿 K 走', () => {
  const [first, next] = [drawBox(boxOf(64, 3)), drawBox(boxOf(64, 4))]
  assert.equal(first.c, next.c)
  const [dx, dy] = [0, 1].map((axis) => project([0, 0, BK])[axis] - project([0, 0, 0])[axis])
  assert.ok(dx > 0 && dy < 0, '沿 K 走是往右上，往墙角去')
  for (const key of ['a', 'b', 'top', 'front', 'side']) {
    points(first[key]).forEach(([x, y], i) => {
      near(points(next[key])[i][0] - x, dx)
      near(points(next[key])[i][1] - y, dy)
    })
  }
  // 读过的和还没读的合起来是整条，已经读过的到方块为止
  sameArea(first.doneA, 3 * roundOf(64).a * UNIT)
  sameArea(first.bandA, ROUNDS * roundOf(64).a * UNIT)
  sameArea(first.bandB, ROUNDS * roundOf(64).b * UNIT)
})

test('细格是 16 个数一格：64 × 64 的块每面切成 4 格，16 × 16 的不用切', () => {
  const lines = (d) => (d.match(/M/g) ?? []).length
  assert.equal(drawBox(boxOf(16, 0)).boxGrid, '')
  // 朝上的 4 × 1 格有 3 条线，朝右前的也是；朝左前的 4 × 4 格有 6 条
  assert.equal(lines(drawBox(boxOf(64, 0)).boxGrid), 3 + 6 + 3)
  assert.equal(lines(ROOM.grid), 3 * 2 * (WINDOW / BK - 1))
})

test('画出来的都在画面里，换块、走一圈的中间状态也是', () => {
  const inside = (d) => points(d).every(([x, y]) => x >= 0 && x <= VIEW.width && y >= 0 && y <= VIEW.height)
  assert.ok(Object.values(ROOM).every(inside))
  const from = boxOf(16, 0)
  const to = boxOf(128, ROUNDS - 1)
  assert.deepEqual(mixBox(from, to, 0), from)
  assert.deepEqual(mixBox(from, to, 1), to)
  for (const t of [0, 0.3, 0.5, 0.9, 1]) assert.ok(Object.values(drawBox(mixBox(from, to, t))).every(inside), String(t))
})

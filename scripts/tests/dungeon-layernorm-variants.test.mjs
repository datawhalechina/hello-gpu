import assert from 'node:assert/strict'
import test from 'node:test'
import {
  EPS, GROUPS, LANES, NOTEBOOK_COLS, NOTEBOOK_GROUPS, NOTEBOOK_ROWS, ROW, SEGMENT, laneValues, leastBytes, normalized,
  segmentsOf, torchGroupNormBytes, waveSum,
} from '../../docs/dungeon/layernorm-variants/segments.ts'

/**
 * 副本「LayerNorm 变体」题目里的一行（scenes/SegmentNorm.vue 按 segments.ts 画）：16 个数切成 1、2、4 段各算各的，
 * 一段交给一队 4 个 lane 时队里怎么合。统计量算错了，小场景的输出、句子里的 μ、σ² 都会跟着错。
 */

const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps

test('切成 1 段就是 LayerNorm：整行 μ = 6、σ² = 17.5，前 8 个数全变成负的，后 8 个全是正的', () => {
  const [whole] = segmentsOf(ROW, 1)
  assert.equal(whole.mean, 6)
  assert.equal(whole.variance, 17.5)
  const out = normalized(ROW, 1)
  assert.equal(out.slice(0, 8).every((v) => v < 0), true)
  assert.equal(out.slice(8).every((v) => v > 0), true)
  assert.equal(GROUPS[0].value, 1)
})

test('切成 2 段：两段各减各的均值（2 和 10），方差都是 1.5，输出一模一样；4 段时每段 σ² = 1.25', () => {
  const two = segmentsOf(ROW, 2)
  assert.deepEqual(two.map((s) => [s.start, s.mean, s.variance]), [[0, 2, 1.5], [8, 10, 1.5]])
  assert.deepEqual(two[0].out, two[1].out)
  const four = segmentsOf(ROW, 4)
  assert.deepEqual(four.map((s) => s.mean), [2.5, 1.5, 10.5, 9.5])
  assert.deepEqual(four.map((s) => s.variance), [1.25, 1.25, 1.25, 1.25])
})

test('每种切法，每段的输出均值是 0、方差差不多是 1（ε 让它略小于 1）；切不开的段数报错', () => {
  for (const { value: groups } of GROUPS) {
    for (const s of segmentsOf(ROW, groups)) {
      const n = s.out.length
      const mean = s.out.reduce((a, v) => a + v, 0) / n
      const variance = s.out.reduce((a, v) => a + (v - mean) ** 2, 0) / n
      assert.equal(close(mean, 0), true, `${groups} 段，第 ${s.index} 段的均值 ${mean}`)
      assert.equal(close(variance, s.variance / (s.variance + EPS)), true)
    }
  }
  assert.throws(() => segmentsOf(ROW, 3), /切不成 3 段/)
})

test('一段交给一队：lane l 拿第 l、l + 4、……个数，先各加各的，隔 2 个、隔 1 个两两相加后人人都是整段的和', () => {
  const [whole] = segmentsOf(ROW, 1)
  assert.deepEqual(laneValues(whole.values), [[1, 0, 9, 8], [3, 2, 11, 10], [2, 3, 10, 11], [4, 1, 12, 9]])
  const merge = waveSum(whole.values)
  assert.deepEqual(merge.partial, [18, 26, 26, 26])
  assert.deepEqual(merge.steps, [{ d: 2, values: [44, 52, 44, 52] }, { d: 1, values: [96, 96, 96, 96] }])
  // 每种切法、每一段，每种队的大小：合完人人手里都是这一段的和。
  for (const { value: groups } of GROUPS) {
    for (const s of segmentsOf(ROW, groups)) {
      for (const lanes of [1, 2, LANES, 8]) {
        const { steps, partial } = waveSum(s.values, lanes)
        const last = steps.length ? steps.at(-1).values : partial
        assert.deepEqual(last, Array(lanes).fill(s.mean * s.values.length), `${groups} 段，${lanes} 个 lane`)
      }
    }
  }
})

test('Notebook 的数：每 128 列一段，一行 32 段；F.group_norm 两趟约 776 MiB，是最少要搬的 1.52 倍（同副本页）', () => {
  assert.equal(SEGMENT * NOTEBOOK_GROUPS, NOTEBOOK_COLS)
  assert.equal(NOTEBOOK_GROUPS, 32)
  const MiB = 2 ** 20
  // Notebook 的 least = 4 * (2 * x.numel() + 2 * 4096)。
  assert.equal(leastBytes(), 4 * (2 * NOTEBOOK_ROWS * NOTEBOOK_COLS + 2 * 4096))
  assert.equal(Math.round(leastBytes() / MiB), 512)
  const torch = torchGroupNormBytes()
  // 第一趟读 x，写每段的均值和 rstd；第二趟再读一遍 x、均值、rstd、w、b，写结果。
  assert.equal(torch.moments, 256 * MiB + 4 * MiB)
  assert.equal(torch.forward, 512 * MiB + 4 * MiB + 32 * 1024)
  assert.equal(Math.round(torch.total / MiB), 776)
  assert.equal((torch.total / leastBytes()).toFixed(2), '1.52')
})

import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import {
  L1_LINE, LIVE_ROWS, MAX_VGPRS, NORM_LINES, NOTEBOOK_SHAPE, ROUNDS, SLOTS, STAGE_ID, VAR_ROW, VAR_SHIFTS, VAR_SLOTS,
  countNormTraffic, extentBytes, hipSlots, hipThreadSlots, lineOf, nextPow2, roundPlan, roundsBytesMoved, tritonSlots, ulpOf,
  varianceTrace,
} from '../../docs/forge/norm/norm.ts'

/** 2-10 Norm 与融合：计数器数的字节、四轮的字节、寄存器装不装得下、FP32 里方差的三种算法。 */

const KINDS = ['read_input', 'read_temp', 'write_temp', 'write_output']
const rowsOf = (traffic) => traffic.ops.map((row) => [row.op.op, ...KINDS.map((k) => row[k])])
const SMALL = { rows: 128, cols: 4096 }

// ── 数一数分步写法搬了多少 ────────────────────────────────────────────────

// 同一组数由 notebooks/common 的 hg.traffic 在 CPU 上数出来（lab.py 的 _count_traffic，torch 2.15，16384 × 4096）。
const HG_TRAFFIC = {
  rms_steps: {
    least: 536887296,
    ops: [
      ['aten::pow', 268435456, 0, 268435456, 0],
      ['aten::mean', 0, 268435456, 65536, 0],
      ['aten::add', 0, 65536, 65536, 0],
      ['aten::rsqrt', 0, 65536, 65536, 0],
      ['aten::mul', 268435456, 65536, 268435456, 0],
      ['aten::mul', 16384, 268435456, 0, 268435456],
    ],
  },
  layer_steps: {
    least: 536903680,
    ops: [
      ['aten::mean', 268435456, 0, 65536, 0],
      ['aten::sub', 268435456, 65536, 268435456, 0],
      ['aten::pow', 0, 268435456, 268435456, 0],
      ['aten::mean', 0, 268435456, 65536, 0],
      ['aten::add', 0, 65536, 65536, 0],
      ['aten::rsqrt', 0, 65536, 65536, 0],
      ['aten::mul', 0, 268500992, 268435456, 0],
      ['aten::mul', 16384, 268435456, 268435456, 0],
      ['aten::add', 16384, 268435456, 0, 268435456],
    ],
  },
  layer_norm: { least: 536903680, ops: [['aten::native_layer_norm', 268468224, 0, 131072, 268435456]] },
}

test('计数器：分步写的两行和 F.layer_norm 逐个算子都和 hg.traffic 数的一样，分步写的是最少要搬的 3.50 倍、6.00 倍', () => {
  for (const [name, want] of Object.entries(HG_TRAFFIC)) {
    const t = countNormTraffic(NORM_LINES[name])
    assert.deepEqual(rowsOf(t), want.ops, name)
    assert.equal(t.least, want.least, name)
    assert.equal(t.total, want.ops.reduce((sum, row) => sum + row.slice(1).reduce((a, b) => a + b, 0), 0), name)
  }
  assert.equal(countNormTraffic(NORM_LINES.rms_steps).ratio.toFixed(2), '3.50')
  assert.equal(countNormTraffic(NORM_LINES.layer_steps).ratio.toFixed(2), '6.00')
  assert.equal(countNormTraffic(NORM_LINES.layer_norm).ratio.toFixed(2), '1.00')
})

test('计数器：换成 128 × 4096，每行一个数的统计量占得多了，分步写的倍数和 hg.traffic 数的一样（3.49、5.96）', () => {
  assert.deepEqual(
    [countNormTraffic(NORM_LINES.rms_steps, SMALL).total, countNormTraffic(NORM_LINES.rms_steps, SMALL).least],
    [14699520, 4210688],
  )
  assert.deepEqual(
    [countNormTraffic(NORM_LINES.layer_steps, SMALL).total, countNormTraffic(NORM_LINES.layer_steps, SMALL).least],
    [25202688, 4227072],
  )
  assert.equal(countNormTraffic(NORM_LINES.layer_norm, SMALL).total, 4228096)
})

test('计数器：多搬的是整块的中间结果进出显存，再加 x 多读的一遍；统计量每行一个数，只占零头', () => {
  const rms = countNormTraffic(NORM_LINES.rms_steps)
  const layer = countNormTraffic(NORM_LINES.layer_steps)
  assert.deepEqual(rms.fullTemps, ['p', 't'])
  assert.deepEqual(layer.fullTemps, ['d', 'q', 't', 'u'])
  const x = extentBytes('full')
  const row = extentBytes('row')
  // RMSNorm：p、t 各写一遍、读一遍；LayerNorm：d 写一遍、读两遍，q、t、u 各写一遍、读一遍。每行一个数的各写一遍、读一遍。
  assert.equal(rms.temp, 2 * 2 * x + 2 * 3 * row)
  assert.equal(layer.temp, (3 + 3 * 2) * x + 2 * 4 * row)
  for (const t of [rms, layer]) assert.equal(t.total - t.least - t.temp, x)
})

test('计数器：F.rms_norm 在 GPU 上是一个 _fused_rms_norm，只比最少要搬多写每行一个 rstd；旋钮的四种组合各对一行', () => {
  const t = countNormTraffic(NORM_LINES.rms_norm)
  assert.deepEqual(rowsOf(t), [['aten::_fused_rms_norm', 268451840, 0, 65536, 268435456]])
  assert.equal(t.total - t.least, 4 * NOTEBOOK_SHAPE.rows)
  assert.deepEqual(
    [lineOf('rms', false), lineOf('rms', true), lineOf('layer', false), lineOf('layer', true)].map((l) => l.name),
    ['rms_steps', 'rms_norm', 'layer_steps', 'layer_norm'],
  )
})

test('检查点第 3 题：每行除以绝对值的和是 3 个算子，和 hg.traffic 数的一样，最少要搬的 2.50 倍', () => {
  const t = countNormTraffic(L1_LINE)
  assert.deepEqual(rowsOf(t), [
    ['aten::abs', 268435456, 0, 268435456, 0],
    ['aten::sum', 0, 268435456, 65536, 0],
    ['aten::div', 268435456, 65536, 0, 268435456],
  ])
  assert.equal(t.least, 536870912)
  assert.equal(t.ratio.toFixed(2), '2.50')
})

// ── 一行交给一组：四轮 ────────────────────────────────────────────────────

test('四轮的字节：two_pass 第二遍回显存时读三份、写一份，按字节比 steps 快 2.33 倍；在缓存里时同 one_read，快 3.50 倍', () => {
  const x = extentBytes('full')
  const w = extentBytes('col')
  const miss = roundPlan('two_pass', false)
  const hit = roundPlan('two_pass', true)
  const steps = roundPlan('steps', false)
  assert.equal(miss.bytes, 3 * x + w)
  assert.equal(hit.bytes, roundPlan('one_read', false).bytes)
  assert.equal((steps.bytes / miss.bytes).toFixed(2), '2.33')
  assert.equal((steps.bytes / hit.bytes).toFixed(2), '3.50')
  assert.equal((miss.bytes / hit.bytes).toFixed(2), '1.50')
  // hg.rounds 的带宽按 rms_norm 的最少要搬算：正好是只读一遍 x 的那一轮。
  assert.equal(roundsBytesMoved(), hit.bytes)
  assert.deepEqual(ROUNDS.map((name) => roundPlan(name, false).kernels), [6, 1, 1, 1])
})

test('同时在算几行：一组 8 个 wave，一个 CU 住 4 组，64 个 CU 一共 256 行，4 MiB 比 L2 小（同 2-9 的估法）', () => {
  assert.equal(LIVE_ROWS, 256)
  assert.equal(LIVE_ROWS * NOTEBOOK_SHAPE.cols * 4, 4 * 2 ** 20)
})

// ── 整行留在寄存器里 ──────────────────────────────────────────────────────

test('HIP 的 v[16]：一组每一列只归一个线程的一个位置；4096 列 block 256 正好装满，8192 列有一半没人读', () => {
  for (const [cols, block] of [[1000, 256], [4096, 256], [8192, 512], [4096, 1024]]) {
    const seen = new Map()
    for (let t = 0; t < block; t++) {
      for (const c of hipThreadSlots(t, cols, block)) if (c !== null) seen.set(c, (seen.get(c) ?? 0) + 1)
    }
    assert.equal(seen.size, cols, `${cols} 列、block ${block}`)
    assert.ok([...seen.values()].every((n) => n === 1))
    assert.equal(hipSlots(cols, block).empty, SLOTS * block - cols)
  }
  assert.deepEqual(hipSlots(4096, 256), { cols: 4096, block: 256, capacity: 4096, perThread: 16, empty: 0, missed: 0, fits: true })
  const long = hipSlots(8192, 256)
  assert.equal(long.missed, 4096)
  assert.equal(long.fits, false)
  // 线程 0 只碰得到第 0、256……3840 列：后半行没人读（检查点第 1 题）。
  assert.equal(Math.max(...hipThreadSlots(255, 8192, 256)), 4095)
})

test('Triton 的 BLOCK：取不小于列数的 2 的幂；4096 列 num_warps 4 每个线程 32 个，262144 列装不下一个线程的 VGPR', () => {
  assert.deepEqual([1, 31, 1000, 4095, 4096, 4097].map(nextPow2), [1, 32, 1024, 4096, 4096, 8192])
  const main = tritonSlots(4096, 4)
  assert.deepEqual([main.block, main.threads, main.perThread, main.empty, main.fits], [4096, 128, 32, 0, true])
  assert.equal(tritonSlots(1000, 4).empty, 24)
  const huge = tritonSlots(262144, 16)
  assert.ok(huge.perThread > MAX_VGPRS)
  assert.equal(huge.fits, false)
})

// ── 原理：方差的三种算法（FP32）──────────────────────────────────────────

test('平方的均值减均值的平方：整行不偏时对，整行加减 1000 时 6 个结果全错，方差只剩 10⁶ 附近相邻两个数之差的整数倍', () => {
  assert.equal(varianceTrace('square', 0).passed, true)
  for (const shift of [1000, -1000]) {
    const t = varianceTrace('square', shift)
    assert.equal(t.ok.filter(Boolean).length, 0, `整行加 ${shift}`)
    const ulp = ulpOf(t.meanSquares)
    assert.equal(ulp, 0.0625)
    assert.equal(t.variance % ulp, 0)
    assert.ok(Math.abs(t.variance - t.exactVariance) > 0.02)
  }
})

test('先减均值再平方：空位也算时整行不偏也错（空位成了 −μ）；只算有数的位置，三种偏移都对', () => {
  for (const shift of VAR_SHIFTS) {
    assert.equal(varianceTrace('center-all', shift).passed, false, `空位也算，整行加 ${shift}`)
    const t = varianceTrace('center', shift)
    assert.equal(t.passed, true, `只算有数的，整行加 ${shift}`)
    assert.ok(t.maxError < 1e-4)
  }
  // 空位多出来的正好是每个空位一份 μ²（按 FP32 舍入，差得很小）。
  const all = varianceTrace('center-all', 0)
  const good = varianceTrace('center', 0)
  const extra = ((VAR_SLOTS - VAR_ROW.length) * all.mean ** 2) / VAR_ROW.length
  assert.ok(Math.abs(all.variance - good.variance - extra) < 1e-5)
})

test('每步分开舍入（不合成 FMA）时，一行只有一个数，起手代码的方差正好是 0；一行正好装满、没有空位时，只减了均值也对（同 Notebook 挑战的 2/7）', () => {
  assert.equal(varianceTrace('square', 1000, [0.3], 1).passed, true)
  assert.equal(varianceTrace('center-all', 1000, VAR_ROW, VAR_ROW.length).passed, true)
  assert.equal(varianceTrace('center-all', 1000, VAR_ROW, VAR_SLOTS).passed, false)
})

test('检查点第 2 题：[10000, 10001] 用平方的均值减均值的平方，方差是 0，输出放大成 ±158；先减均值得 0.25', () => {
  const pair = varianceTrace('square', 0, [10000, 10001], 2)
  assert.equal(pair.variance, 0)
  assert.equal(pair.meanSquares, pair.meanSquared)
  assert.equal(Math.fround(10001 ** 2), 100020000)
  assert.equal(Math.round(pair.r), 316)
  assert.equal(Math.round(pair.y[1]), 158)
  assert.equal(varianceTrace('center', 0, [10000, 10001], 2).variance, 0.25)
})

test('星级规则够得着：★1 校验全对；★2、★3 都只比 F.layer_norm 的耗时；它贴着峰值带宽跑，★3 要快 2%（比值不小于 1.02）', () => {
  const outline = JSON.parse(readFileSync(new URL('../../docs/course/outline.json', import.meta.url), 'utf8'))
  const [one, two, three] = outline.stages.find((s) => s.id === STAGE_ID).lab.stars.map((star) => star.rule)
  assert.equal(one.checksAll, true)
  for (const rule of [two, three]) assert.deepEqual(rule.ratio, ['torch_ms', 'median_ms'])
  assert.ok(two.gte > 0 && two.gte < three.gte)
  assert.equal(three.gte, 1.02)
})

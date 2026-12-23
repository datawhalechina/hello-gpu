import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { SPEC_PEAK, ridgeOf } from '../../docs/forge/roofline/roofline.ts'
import { GELU_OUTPUT, GELU_STEPS } from '../../docs/forge/behind-pytorch/trace.ts'
import {
  BIAS_DEMO, BIAS_INDEXERS, FUSED_FLOPS, FUSED_FLOPS_DEFAULT, LINES, NOTEBOOK_SHAPE, STAGE_ID, biasCells, biasIndexOf,
  breakEvenFlops, byteRatio, cellOf, countTraffic, elementsOf, lineBalance, plainNumber, ratioText, tensorBytes, trafficBytes,
} from '../../docs/forge/fusion/fusion.ts'

/** 2-7 少搬一次数据：读写字节计数器、按字节算最快多久、偏置的下标。 */

// 同 notebooks/common/tests/test_lab.py 的 test_traffic_*：x 是 16384×4096 的 FP32，偏置 4096 个。
const X = 4 * 16384 * 4096
const B = 4 * 4096

const kinds = (row) => [row.op.op, row.read_input, row.read_temp, row.write_temp, row.write_output]

// ── 数一数搬了多少（同 hg.traffic）────────────────────────────────────────

test('F.gelu(x + b)：add 读输入、写中间结果，gelu 读中间结果、写输出；一共是最少的 2 倍（同 test_lab.py）', () => {
  assert.equal(tensorBytes('x', NOTEBOOK_SHAPE), X)
  assert.equal(tensorBytes('b', NOTEBOOK_SHAPE), B)
  const t = countTraffic(LINES.bias_gelu)
  assert.deepEqual(t.ops.map(kinds), [['aten::add', X + B, 0, X, 0], ['aten::gelu', 0, X, 0, X]])
  assert.equal(t.total, 4 * X + B)
  assert.equal(t.least, 2 * X + B) // 一个 kernel 算完：读 x、读 b、写结果各一遍
  assert.equal(t.temp, 2 * X)
  assert.equal(ratioText(t.ratio), '2.00')
})

test('gelu_steps(x + b)：9 个算子，读 1 遍输入、10 遍中间结果，写 8 遍中间结果，只有最后一个写输出（同 test_lab.py）', () => {
  const t = countTraffic(LINES.steps)
  assert.equal(t.ops.length, 9)
  assert.deepEqual([t.sums.read_input, t.sums.read_temp, t.sums.write_temp, t.sums.write_output], [X + B, 10 * X, 8 * X, X])
  assert.deepEqual(t.ops.map((row) => row.write_output), [0, 0, 0, 0, 0, 0, 0, 0, X])
  assert.equal(t.least, 2 * X + B)
  assert.equal(ratioText(t.ratio), '10.00')
})

test('gelu_steps 的 8 步和 2-5 的 GELU_STEPS 是同一串算子、同样的读写关系，只是前面多一步加偏置', () => {
  const [add, ...rest] = LINES.steps.ops
  assert.deepEqual([add.op, add.reads, add.out], ['aten::add', ['x', 'b'], 'v'])
  assert.equal(rest.length, GELU_STEPS.length)
  // 2-5 的 x 是这里的 v；别的名字一一对应
  const rename = new Map([['x', 'v']])
  GELU_STEPS.forEach((step, k) => rename.set(step.out, rest[k].out))
  assert.equal(rename.get(GELU_OUTPUT), 'y')
  GELU_STEPS.forEach((step, k) => {
    assert.equal(rest[k].op, step.op, `第 ${k + 1} 步`)
    assert.deepEqual(rest[k].reads, step.reads.map((name) => rename.get(name)), `第 ${k + 1} 步读的`)
  })
})

test('拷贝、只做 GELU、自己写的融合 kernel 都只搬最少的；融合 kernel 标成计数器看不见、照代码数', () => {
  for (const name of ['copy', 'gelu']) {
    const t = countTraffic(LINES[name])
    assert.equal(t.total, 2 * X, name)
    assert.equal(t.least, t.total, name)
    assert.equal(LINES[name].own, false)
  }
  const mine = countTraffic(LINES.mine)
  assert.equal(LINES.mine.own, true)
  assert.deepEqual([mine.sums.read_input, mine.sums.read_temp, mine.sums.write_temp, mine.sums.write_output], [X + B, 0, 0, X])
  assert.equal(mine.total, mine.least)
  assert.equal(mine.least, countTraffic(LINES.bias_gelu).least) // 和分步写法要算的是同一件事
})

test('检查点的两道算术题：只有一行时一共是最少的 5/3；sigmoid(x) * x 读写 20n 字节，合起来 8n', () => {
  const one = countTraffic(LINES.bias_gelu, { rows: 1, cols: 4096 })
  assert.equal(one.total, 5 * B)
  assert.equal(one.least, 3 * B)
  assert.equal(ratioText(one.ratio), '1.67')
  const silu = {
    name: 'silu', code: 'torch.sigmoid(x) * x', own: false,
    ops: [{ op: 'aten::sigmoid', code: 's = sigmoid(x)', reads: ['x'], out: 's' }, { op: 'aten::mul', code: 'y = s * x', reads: ['s', 'x'], out: 'y' }],
  }
  const shape = { rows: 1, cols: 1000 }
  const n = elementsOf(shape)
  const t = countTraffic(silu, shape)
  assert.equal(t.total, 20 * n)
  assert.equal(t.least, 8 * n)
})

test('字节的写法同 lab.py 的 _bytes 和 _plain：十进制单位、三四位有效数字', () => {
  assert.equal(trafficBytes(X), '268 MB')
  assert.equal(trafficBytes(4 * X + B), '1.07 GB')
  assert.equal(trafficBytes(2 * X + B), '537 MB')
  assert.equal(trafficBytes(20 * X + B), '5.37 GB')
  assert.equal(trafficBytes(B), '16.4 KB')
  assert.equal(trafficBytes(999), '999 字节')
  // lab.py 文档串里的例子
  assert.equal(plainNumber(3355.44), '3355')
  assert.equal(plainNumber(21.47), '21.5')
  assert.equal(plainNumber(6.5536), '6.55')
})

// ── 耗时跟着字节走（2-4 的屋顶线）─────────────────────────────────────────

test('torch 的几行按搬数据算：最快多久 = 一共的字节 ÷ 峰值带宽，耗时之比就是字节之比', () => {
  const copy = lineBalance('copy', SPEC_PEAK)
  for (const name of ['copy', 'gelu', 'bias_gelu', 'steps']) {
    const b = lineBalance(name, SPEC_PEAK)
    assert.equal(b.bound, 'bandwidth', name)
    assert.ok(Math.abs(b.ms - countTraffic(LINES[name]).total / SPEC_PEAK.gbps / 1e6) < 1e-12, name)
    assert.ok(Math.abs(b.ms / copy.ms - byteRatio(name, 'copy')) < 1e-9, name)
  }
})

test('融合 kernel：每个数算得少时跟着字节走，算到拐点 × 每个数的字节以后归算力管；旋钮两种都有，默认那档归带宽管', () => {
  const k = breakEvenFlops(SPEC_PEAK)
  assert.ok(Math.abs(k - ridgeOf(SPEC_PEAK) * (2 * X + B) / elementsOf(NOTEBOOK_SHAPE)) < 1e-9)
  assert.equal(lineBalance('mine', SPEC_PEAK, Math.floor(k)).bound, 'bandwidth')
  assert.equal(lineBalance('mine', SPEC_PEAK, Math.ceil(k)).bound, 'compute')
  const atDefault = lineBalance('mine', SPEC_PEAK, FUSED_FLOPS_DEFAULT)
  assert.equal(atDefault.bound, 'bandwidth')
  assert.equal(atDefault.ms, atDefault.memoryMs)
  assert.ok(FUSED_FLOPS.includes(FUSED_FLOPS_DEFAULT))
  assert.ok(FUSED_FLOPS.some((f) => f > k) && FUSED_FLOPS.some((f) => f < k))
  // 页面「深入一点」照 ROCm 7.0.0 的 erff 数出加偏置 + GELU 每个数 18 次：离归算力管差一个数量级还多
  assert.ok(k / 18 > 10)
  // torch 的几行不管旋钮拨到哪都按搬数据算
  assert.equal(lineBalance('steps', SPEC_PEAK, 10000).ms, lineBalance('steps', SPEC_PEAK).ms)
})

test('星级规则够得着：归带宽管时融合版比分步写法最多快 2 倍、和拷贝差不多，★2、★3 的门槛都在这以下', () => {
  const outline = JSON.parse(readFileSync(new URL('../../docs/course/outline.json', import.meta.url), 'utf8'))
  const stage = outline.stages.find((s) => s.id === STAGE_ID)
  const [, two, three] = stage.lab.stars.map((star) => star.rule)
  assert.deepEqual(two.ratio, ['steps_ms', 'median_ms'])
  assert.deepEqual(three.ratio, ['copy_ms', 'median_ms'])
  // 挑战里的 steps 是 F.gelu(x + b)，copy 读一遍、写一遍 x
  assert.ok(byteRatio('bias_gelu', 'mine') >= two.gte)
  assert.ok(byteRatio('copy', 'mine') >= three.gte)
  assert.equal(ratioText(byteRatio('bias_gelu', 'mine')), '2.00')
  assert.equal(ratioText(byteRatio('copy', 'mine')), '1.00')
})

// ── 自己加偏置 ──────────────────────────────────────────────────────────────

test('第 i 个元素在第 i / cols 行、第 i % cols 列；只有 i % cols 每个都加对，两种常见的错各错 12 个', () => {
  assert.deepEqual(cellOf(7, BIAS_DEMO), { row: 1, col: 2 })
  assert.deepEqual(cellOf(14, BIAS_DEMO), { row: 2, col: 4 })
  assert.deepEqual(BIAS_INDEXERS.map((ix) => ix.code), ['i % cols', 'i / cols', 'i % rows'])
  assert.equal(biasCells(BIAS_DEMO, 'col').every((c) => c.ok), true)
  assert.equal(biasCells(BIAS_DEMO, 'row').filter((c) => !c.ok).length, 12)
  assert.equal(biasCells(BIAS_DEMO, 'mod-rows').filter((c) => !c.ok).length, 12)
  // i / cols 是行号：同一行加的都是同一个偏置
  for (const c of biasCells(BIAS_DEMO, 'row')) assert.equal(c.uses, c.row)
  // i % rows 只用到前 rows 个偏置
  assert.deepEqual([...new Set(biasCells(BIAS_DEMO, 'mod-rows').map((c) => c.uses))].sort(), [0, 1, 2])
})

test('i % cols 对挑战里那几种列数都成立：列数不是 2 的幂、只有一列也一样', () => {
  for (const shape of [{ rows: 3, cols: 1000 }, { rows: 7, cols: 333 }, { rows: 5, cols: 1 }, { rows: 1, cols: 4096 }]) {
    const n = elementsOf(shape)
    for (const i of [0, 1, shape.cols - 1, shape.cols, n - 1]) {
      if (i < 0 || i >= n) continue
      assert.equal(biasIndexOf(i, shape, 'col'), cellOf(i, shape).col, `${shape.rows}×${shape.cols} 的第 ${i} 个`)
    }
  }
})

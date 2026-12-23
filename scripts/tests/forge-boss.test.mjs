import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  OPS, OP_INFO, SCOUT_LINES, TAMPER_LINE, TIMING_SHAPE, TRACES, TRAP_RUNS, VERIFY_REPORTS, VERIFY_SHA, byteHeadroom, scoreRows,
  scoutRow, tamperedSource, trapShapes, verdictOf, verifyReport,
} from '../../docs/forge/boss/boss.ts'
import { changedLines, trajectoryProblems } from '../../docs/course/agent/trajectory.ts'

/**
 * 铸造城 Boss：侦察的字节和 hg.traffic 数的一样；常见的错的校验结果和 Notebook 的规则（七种形状、整行加减 1000）对得上；
 * 起点按代码数的字节；回放的轨迹和页面说的第一个候选对得上；复核演示的报告照参考记录（指纹是真的 SHA-256，配对改进、
 * 噪声带按档案里的每一轮算得出来），三步复核照 boss.verify 走。
 */

const ROUTES = ['hip', 'triton']
const sha12 = (text) => createHash('sha256').update(text, 'utf8').digest('hex').slice(0, 12)

// ── 侦察三个对手 ─────────────────────────────────────────────────────────

test('侦察：copy、bias_gelu、softmax 和没有 GPU 的机器上 hg.traffic 数出的一样（64×4096，torch 2.15）；rms_norm 按 GPU 上的一个算子', () => {
  const small = { rows: 64, cols: 4096 }
  const seen = Object.fromEntries(SCOUT_LINES.map((name) => [name, scoutRow(name, small)]))
  // lab._count_traffic 在 CPU 上数出来的：算子名、一共、最少
  assert.deepEqual([seen.copy.ops, seen.copy.total, seen.copy.least], [['aten::clone'], 2097152, 2097152])
  assert.deepEqual([seen.bias_gelu.ops, seen.bias_gelu.total, seen.bias_gelu.least], [['aten::add', 'aten::gelu'], 4210688, 2113536])
  assert.deepEqual([seen.softmax.ops, seen.softmax.total, seen.softmax.least], [['aten::_softmax'], 2097152, 2097152])
  // GPU 上 F.rms_norm 是一个 _fused_rms_norm：比最少要搬的只多写每行一个 rstd
  assert.deepEqual(seen.rms_norm.ops, ['aten::_fused_rms_norm'])
  assert.equal(seen.rms_norm.total - seen.rms_norm.least, 4 * small.rows)
  // Notebook 的数据上，按字节只有 bias_gelu 有可省的（热身的答案、探索一的解读都靠它）
  assert.equal(byteHeadroom('bias_gelu').toFixed(2), '2.00')
  for (const op of ['softmax', 'rms_norm']) assert.equal(byteHeadroom(op).toFixed(2), '1.00', op)
})

// ── 评分标准查得出什么 ──────────────────────────────────────────────────

test('常见的错：形状同任务卡；bias_gelu、softmax 七种全错，rms_norm 只有 64×4096 对；只核对 16384×4096 时只漏掉 rms_norm', () => {
  for (const op of OPS) {
    const run = TRAP_RUNS[op]
    assert.deepEqual(run.shapes.map((s) => s.shape), [...OP_INFO[op].shapes], op)
    assert.equal(trapShapes(op, 'seven').length, 7)
    assert.deepEqual(trapShapes(op, 'timing').map((s) => s.shape), [TIMING_SHAPE])
    for (const s of [...run.shapes, run.timing]) {
      if (!s.passed) assert.ok(s.bad > 0 && s.bad <= s.of, `${op} ${s.shape}：不对的个数要在 1 到总数之间`)
    }
  }
  // 同 test_boss.py：0/7、0/7、1/7，rms_norm 对的是第 6 种（64×4096）
  assert.deepEqual(OPS.map((op) => TRAP_RUNS[op].shapes.filter((s) => s.passed).length), [0, 0, 1])
  assert.equal(TRAP_RUNS.rms_norm.shapes.findIndex((s) => s.passed), 5)
  assert.deepEqual(OPS.map((op) => TRAP_RUNS[op].timing.passed), [false, false, true])
})

test('常见的错：softmax 不对的正好是整行加了或减了 1000 的那几行（每三行一轮：加 1000、不变、减 1000），算出 nan', () => {
  const shifted = (rows) => Array.from({ length: rows }, (_, r) => r % 3 !== 1).filter(Boolean).length
  for (const s of [...TRAP_RUNS.softmax.shapes, TRAP_RUNS.softmax.timing]) {
    const [rows, cols] = s.shape.split('×').map(Number)
    assert.equal(s.bad, shifted(rows) * cols, s.shape)
    assert.equal(s.of, rows * cols, s.shape)
    assert.equal(s.nan, true, s.shape)
  }
})

// ── 先评一版对但不够快的 ────────────────────────────────────────────────

test('起点的字节照代码数：softmax 读三遍、rms_norm 读两遍；后几遍在缓存里时和 torch 一样多；bias_gelu 的起点只搬最少的', () => {
  const x = 16384 * 4096 * 4
  const w = 4096 * 4
  const byName = (op, cached) => Object.fromEntries(scoreRows(op, cached).map((row) => [row.name, row]))
  assert.equal(byName('softmax', false).start.bytes, 4 * x)
  assert.equal(byName('softmax', false).torch.bytes / byName('softmax', false).start.bytes, 0.5)
  assert.equal(byName('softmax', true).start.bytes, byName('softmax', true).torch.bytes)
  assert.equal(byName('rms_norm', false).start.bytes, 3 * x + w)
  assert.equal(byName('rms_norm', true).start.bytes, scoutRow('rms_norm').least)
  for (const cached of [false, true]) {
    const rows = byName('bias_gelu', cached)
    assert.equal(rows.start.bytes, scoutRow('bias_gelu').least, '起点读 x、b，写 out 各一遍')
    assert.equal(rows.copy.bytes, 2 * x)
  }
})

// ── 让 Agent 复现 ───────────────────────────────────────────────────────

test('回放的轨迹：每个算子、每条路线都合格式；第一个候选的校验停在页面说的形状，其余候选都过了七种形状', () => {
  const firstStop = { bias_gelu: '3×1000', softmax: '1×1', rms_norm: '1×1' }
  for (const op of OPS) {
    for (const route of ROUTES) {
      const trace = TRACES[op][route]
      assert.deepEqual(trajectoryProblems(trace), [], `${op} ${route}`)
      assert.equal(trace.route, route)
      assert.equal(trace.final.source, null, '交候选的轨迹不录最终版本：由闭环在读者的卡上定')
      const [first, ...rest] = trace.steps
      assert.ok(trace.steps.every((step) => step.tool === 'propose'))
      assert.deepEqual([first.observation.ok, first.observation.stage, first.observation.shape], [false, 'check', firstStop[op]], `${op} ${route}`)
      for (const step of rest) assert.deepEqual([step.observation.passed, step.observation.total], [7, 7], `${op} ${route} ${step.note}`)
    }
  }
})

// ── 复核演示 ───────────────────────────────────────────────────────────

test('复核演示：指纹是报告里源码真算的 SHA-256 前 12 位；改过的源码只换了算 r 的那一行', () => {
  const { main, edge } = VERIFY_REPORTS
  assert.equal(VERIFY_SHA.main.mine, sha12(main.sources.mine))
  assert.equal(VERIFY_SHA.main.agent, sha12(main.sources.agent))
  assert.equal(VERIFY_SHA.main.tampered, sha12(tamperedSource()))
  assert.equal(VERIFY_SHA.edge.mine, sha12(edge.sources.mine))
  assert.equal(VERIFY_SHA.edge.agent, sha12(edge.sources.agent))
  const lines = changedLines(main.sources.mine, tamperedSource())
  assert.deepEqual(lines.map((d) => d.sign), ['-', '+'])
  assert.ok(lines[1].text.includes(TAMPER_LINE.after))
})

test('复核演示：报告里的配对改进、噪声带，照参考记录里那份报告每一轮的耗时算出来（同 boss.py 的 _report_data）', () => {
  const quantile = (values, q) => {
    const o = [...values].sort((a, b) => a - b)
    const p = (o.length - 1) * q
    const lo = Math.floor(p)
    const hi = Math.min(lo + 1, o.length - 1)
    return o[lo] + (o[hi] - o[lo]) * (p - lo)
  }
  const r3 = (x) => Number(x.toPrecision(3))
  for (const key of ['main', 'edge']) {
    const demo = VERIFY_REPORTS[key]
    const prefix = demo.op === 'softmax' ? '' : `${demo.op}_` // 挑战交的那一份不带前缀，练习 2 的带
    const file = new URL(`../../docs/lab/data/forge-boss/${demo.route}-rx-9070-xt-2026-12-23.json`, import.meta.url)
    const entry = JSON.parse(readFileSync(file, 'utf8'))
    const [torch, again, mine, agent] = ['torch', 'again', 'mine', 'agent']
      .map((name) => entry.samples.find((s) => s.label === `${prefix}${name}`).ms)
    const gains = (other) => torch.map((t, i) => (t - other[i]) / t)
    const noise = r3(Math.max(Math.abs(quantile(gains(again), 0.1)), Math.abs(quantile(gains(again), 0.9)), 1e-4))
    const expected = { mine: r3(quantile(gains(mine), 0.5)), agent: r3(quantile(gains(agent), 0.5)), noise }
    const { verdict, ...timing } = demo.report.timing
    assert.deepEqual(timing, expected, key)
    assert.deepEqual(verdict, { mine: verdictOf(expected.mine, noise), agent: verdictOf(expected.agent, noise) }, key)
  }
})

test('复核演示：照 boss.verify 走：指纹对不上就停；源码和指纹一起改，重跑查出校验不一样；落在噪声带里的差别重跑会变号，结论不变', () => {
  const status = (v) => v.steps.map((step) => step.rows.map((row) => row.status))
  assert.equal(verifyReport('none').ok, true)
  const source = verifyReport('source')
  assert.deepEqual([source.ok, source.stoppedAt], [false, 'fingerprint'])
  assert.deepEqual(status(source), [['differ', 'same'], ['skip', 'skip'], ['skip', 'skip']])
  const both = verifyReport('both')
  assert.deepEqual(status(both), [['same', 'same'], ['differ', 'same'], ['differ', 'differ']])
  assert.equal(both.steps[2].rows[0].again, '没计时', '你的版本没过校验，复测不计时')
  // 参考记录里 Triton 路线的 softmax：你的版本报告里快一点、重跑慢一点，两次都没超出噪声带，结论重现
  const edge = verifyReport('edge')
  assert.equal(edge.ok, true)
  assert.deepEqual(status(edge), [['same', 'same'], ['same', 'same'], ['same', 'same']])
  assert.equal(edge.steps[2].rows[0].reported, '在噪声带里（+0.24%）')
  assert.equal(edge.steps[2].rows[0].again, '在噪声带里（−0.25%）')
  // 重跑那一列就是 boss.verify 打印的表
  const printed = JSON.parse(readFileSync(new URL('../../docs/lab/data/forge-boss/triton-rx-9070-xt-2026-12-23.json', import.meta.url), 'utf8'))
    .cells[14].outputs.map((o) => o.text ?? '').join('')
  for (const row of edge.steps[2].rows) assert.ok(printed.includes(row.again), row.again)
  // 结论同 boss.py：配对改进的中位数不小于噪声带算快，不大于负的噪声带算慢
  assert.deepEqual([verdictOf(0.008, 0.008), verdictOf(0.0079, 0.008), verdictOf(-0.008, 0.008)], ['faster', 'same', 'slower'])
})

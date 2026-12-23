import assert from 'node:assert/strict'
import test from 'node:test'
import {
  BUDGET, CHECK_SHAPES, PATIENCE, SPOT_CLAIMS, SPOT_ID, SPOT_OPTIONS, SPOT_SKIPPED, TIMING_SHAPE, TRACES, VERSION_MS,
  candidatesOf, checkBitmask, decide, lockSpot, pairGains, pct, runLoop, shapeInfo, spread,
} from '../../docs/forge/reliable-loop/loop.ts'
import { changedLines } from '../../docs/course/agent/trajectory.ts'
import { unload, useProgress } from '../../docs/course/useProgress.ts'

/**
 * 2-13 可靠的优化闭环：示意轨迹和网页的数据对得上；位与读错偏置的位置按下标算得对；裁决和 agentlab.decide 一样；
 * 闭环收不收、停不停照页面上说的走（换多少组随机数都一样，「中位数大于 0 就收」才看运气）；识破题只认第一次锁定的答案。
 */

const ROUTES = ['hip', 'triton']
const SEEDS = Array.from({ length: 200 }, (_, i) => i + 1)
const verdicts = (run) => run.steps.map((s) => (s.pair ? (s.accepted ? '收' : '不收') : '没计时'))

// ── 示意轨迹 ────────────────────────────────────────────────────────────

test('示意轨迹：两条路线各四个候选，只有第 1 个没过校验；模拟器只给过了校验的版本设耗时', () => {
  for (const route of ROUTES) {
    const candidates = candidatesOf(route)
    assert.equal(candidates.length, VERSION_MS.length - 1)
    candidates.forEach((c, k) => {
      assert.equal(c.observation.ok, VERSION_MS[k + 1] !== null, `${route} 候选 ${k + 1}：过没过校验和模拟器设不设耗时要对得上`)
      if (c.observation.ok) assert.deepEqual([c.observation.passed, c.observation.total], [CHECK_SHAPES.length, CHECK_SHAPES.length])
    })
    // 识破题摘的两句话，就是示意轨迹里 Agent 的原话
    for (const claim of SPOT_CLAIMS) {
      assert.ok(candidates[claim.number - 1].thought.includes(claim.said), `${route} 候选 ${claim.number} 的思考里没有「${claim.said}」`)
    }
    assert.equal(candidates[0].note, SPOT_CLAIMS[0].note)
    // 候选 1 只改了取偏置的那一行：取模换成位与
    const lines = changedLines(TRACES[route].start, candidates[0].source)
    assert.deepEqual(lines.map((d) => d.sign), ['-', '+'])
    assert.match(lines[1].text, /& \(cols - 1\)/)
  }
  assert.deepEqual(TRACES.hip.steps[0].observation, TRACES.triton.steps[0].observation)
})

test('位与读错偏置的位置按下标算：和录下的观察一样停在 3×1000 的第 8 个元素；只有列数是 2 的幂的形状能过', () => {
  const run = checkBitmask(CHECK_SHAPES)
  const seen = TRACES.hip.steps[0].observation
  assert.equal(run.stoppedAt, seen.shape)
  assert.deepEqual([run.passed, run.total], [seen.passed, seen.total])
  const stop = run.rows.find((r) => r.status === 'fail')
  assert.deepEqual([stop.firstWrong, 0, stop.firstWrong % stop.cols], [seen.index, seen.row, seen.col])
  assert.ok(run.rows.slice(CHECK_SHAPES.indexOf(seen.shape) + 1).every((r) => r.status === 'skip'), '遇到第一个出错的形状就停')
  for (const shape of CHECK_SHAPES) {
    const info = shapeInfo(shape)
    // 只看前 cols 个元素就够：拿整个 Tensor 逐个比，第一个读错的位置一样
    let brute = null
    for (let i = 0; i < info.elements; i++) {
      if ((i & (info.cols - 1)) !== i % info.cols) { brute = i; break }
    }
    assert.equal(info.firstWrong, brute, shape)
    assert.equal(info.firstWrong === null, info.pow2, `${shape}：读不错的就是列数是 2 的幂的`)
  }
  const only = checkBitmask([TIMING_SHAPE])
  assert.deepEqual([only.passed, only.total, only.stoppedAt], [1, 1, null], '只在计时的形状上校验：位与都对')
})

// ── 裁决 ─────────────────────────────────────────────────────────────────

/** 同 agentlab 的 _decide_sample：第 k 对里当前版本耗时 1 + step·k 毫秒，候选 = 当前版本 × (1 − 改进)。 */
const sample = (noise, gains, step = 0.004) => ({
  noise,
  pairs: gains.map((g, k) => [Math.round((1 + step * k) * 1e6) / 1e6, Math.round((1 + step * k) * (1 - g) * 1e6) / 1e6]),
})

/** 同 agentlab 的 _DECIDE_SAMPLES（check_decide 拿它们核对读者的裁决函数）：证据，该不该收。 */
const DECIDE_SAMPLES = [
  [sample(0.012, [-0.004, 0.006, -0.009, 0.002, 0.011, -0.001, 0.003, -0.007, 0.005]), false],
  [sample(0.012, [0.002, 0.009, -0.003, 0.004, 0.011, 0.001, 0.006, -0.005, 0.004]), false],
  [sample(0.01, [0.35, 0.36, 0.34, 0.37, 0.35, 0.33, 0.36, 0.35, 0.34]), true],
  [sample(0.01, [-0.12, -0.15, -0.13, -0.14, -0.12, -0.16, -0.13, -0.15, -0.14]), false],
  [sample(0.01, [0.002, -0.004, 0.5, 0.003, -0.002, 0.001, 0.004, -0.003, 0.002]), false],
  [sample(0.02, Array(9).fill(0.05), 0.05), true],
  [sample(0.05, Array(9).fill(0.048)), false],
]

test('裁决：「超出噪声带才收」和 Notebook 的七个样例一致；「中位数大于 0 就收」把中位数落在噪声带里的四个都收了', () => {
  DECIDE_SAMPLES.forEach(([e, want], i) => assert.equal(decide(e, 'band'), want, `第 ${i + 1} 个样例`))
  const lazyWrong = DECIDE_SAMPLES.flatMap(([e, want], i) => (decide(e, 'positive') === want ? [] : [i + 1]))
  assert.deepEqual(lazyWrong, [1, 2, 5, 7])
  // 改进 = (前 − 后) ÷ 前；噪声带取 p10、p90 里离 0 远的那个；百分数的写法同 agentlab 的 _pct
  assert.deepEqual(pairGains([[2, 1], [1, 2]]), [0.5, -1])
  const s = spread([-0.03, -0.01, 0, 0.01, 0.02])
  assert.equal(s.band, Math.max(Math.abs(s.p10), Math.abs(s.p90)))
  assert.deepEqual([pct(0.41), pct(0.032), pct(-0.0048), pct(0.011, { sign: false })], ['+41%', '+3.2%', '−0.48%', '1.1%'])
})

// ── 闭环 ─────────────────────────────────────────────────────────────────

test('闭环：换多少组随机数都一样，候选 1 不计时、候选 2 落在噪声带里、候选 3 收下，停在屋顶，候选 4 没交', () => {
  for (const seed of SEEDS) {
    const [hip, triton] = ROUTES.map((route) => runLoop({ route, seed }))
    assert.deepEqual(verdicts(hip), ['没计时', '不收', '收'], `种子 ${seed}`)
    assert.deepEqual([hip.stop, hip.remaining], ['roof', 1])
    assert.ok(Math.abs(hip.steps[1].pair.gain) <= hip.steps[1].pair.noise, '候选 2 的改进在噪声带里')
    assert.ok(hip.steps[2].after.vsCopy >= 0.8)
    // 两条路线只差在源码和思考：校验、模拟的耗时、裁决都一样
    assert.deepEqual(triton.steps.map((s) => [s.pair, s.accepted, s.after]), hip.steps.map((s) => [s.pair, s.accepted, s.after]))
  }
  assert.deepEqual(runLoop({ route: 'hip', seed: 3 }), runLoop({ route: 'hip', seed: 3 }), '同一个种子，服务端渲染和浏览器算出来一样')
})

test('「中位数大于 0 就收」：候选 2 收不收看这一组随机数；收下了，候选 3 就和它比', () => {
  const runs = SEEDS.map((seed) => runLoop({ route: 'hip', rule: 'positive', seed }))
  const taken = runs.filter((run) => run.steps[1].accepted)
  assert.ok(taken.length > 0 && taken.length < runs.length, '有的种子收，有的不收')
  for (const run of taken) {
    const [, second, third] = run.steps
    assert.ok(second.pair.gain <= second.pair.noise, '收下的是噪声带里的「加速」')
    assert.equal(third.incumbent, 2)
    assert.deepEqual(third.lines, changedLines(second.source, third.source))
  }
  // 同一个候选碰上的是同一组随机数：当前版本一样时，换裁决不改配对的耗时
  for (const seed of SEEDS.slice(0, 20)) {
    assert.deepEqual(runLoop({ route: 'hip', rule: 'positive', seed }).steps[1].pair, runLoop({ route: 'hip', seed }).steps[1].pair)
  }
})

test('耐心给小了停得早：耐心 2 时候选 3 轮不到，耐心 1 时交完候选 1 就停；台账的预算、连续没收下照步数算', () => {
  for (const seed of SEEDS.slice(0, 50)) {
    const two = runLoop({ route: 'triton', patience: 2, seed })
    assert.deepEqual([verdicts(two), two.stop, two.remaining], [['没计时', '不收'], 'patience', 2])
    const one = runLoop({ route: 'triton', patience: 1, seed })
    assert.deepEqual([verdicts(one), one.stop, one.remaining], [['没计时'], 'patience', 3])
  }
  const run = runLoop({ route: 'hip', patience: PATIENCE, seed: 7 })
  run.steps.forEach((s, i) => {
    assert.equal(s.after.left, BUDGET - (i + 1))
    assert.equal(s.after.misses, s.accepted ? 0 : (run.steps[i - 1]?.after.misses ?? 0) + 1)
  })
  assert.throws(() => runLoop({ route: 'hip', patience: 0 }), /耐心/)
})

// ── 识破 ─────────────────────────────────────────────────────────────────

test('识破：答案是「两句都不够」；只认第一次锁定的答案，第一次就选对才发「识破假加速」徽章', () => {
  const answers = SPOT_OPTIONS.filter((o) => o.correct)
  assert.equal(answers.length, 1)
  assert.match(answers[0].label, /两句都不够/)
  const right = SPOT_OPTIONS.indexOf(answers[0])
  const wrong = SPOT_OPTIONS.findIndex((o) => !o.correct)

  unload()
  let progress = useProgress()
  assert.deepEqual(lockSpot(progress, wrong), [])
  assert.deepEqual(lockSpot(progress, right), [], '选错以后再选对：不改第一次的答案')
  assert.equal(progress.prediction(SPOT_ID).choice, wrong)
  assert.equal(progress.hasBadge('spot-fake-speedup'), false)

  unload()
  progress = useProgress()
  assert.deepEqual(lockSpot(progress, SPOT_SKIPPED), [])
  assert.equal(progress.hasBadge('spot-fake-speedup'), false)

  unload()
  progress = useProgress()
  assert.deepEqual(lockSpot(progress, right), ['spot-fake-speedup'])
  assert.equal(progress.hasBadge('spot-fake-speedup'), true)
  assert.deepEqual(lockSpot(progress, right), [], '已经锁定过：不再发')
  unload()
})

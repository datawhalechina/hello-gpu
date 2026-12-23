import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import {
  GROUP_THREADS, GROUP_WAVES, N, QUEUE_X, ROUNDS, STAGE_ID, VALUE_MAX, VALUE_MIN, WAVE, countUnit, firstStageShare,
  fullGroups, groupValues, partialBytes, queueFrames, roundPlan, secondStageShare, shuffleCount, shuffleSteps, sumOf,
  waveSums,
} from '../../docs/forge/reduction-practice/reduction.ts'

/** 2-8 归约实战：抢同一个地址、wave 内交换、五轮各派几组、读几个数、排几次原子加。 */

// ── 抢同一个地址 ────────────────────────────────────────────────────────────

test('普通加：8 个线程都读到 0、各加各的、一起写回，只留下一个数，丢了另外 7 个', () => {
  const frames = queueFrames('plain')
  assert.equal(frames.length, 4) // 开始之前 + 读、加、写回三步
  assert.ok(frames[1].lanes.every((lane) => lane.v === 0))
  const last = frames.at(-1)
  assert.equal(last.out, QUEUE_X.at(-1))
  assert.notEqual(last.out, sumOf(QUEUE_X))
  assert.equal(last.lanes.filter((lane) => lane.state === 'lost').length, QUEUE_X.length - 1)
  assert.equal(last.lanes.filter((lane) => lane.state === 'kept').length, 1)
})

test('原子加：一步做完一个线程，out[0] 是前 k 个数的和，8 步以后正好是 24', () => {
  const frames = queueFrames('atomic')
  assert.equal(frames.length, QUEUE_X.length + 1)
  frames.forEach((frame, k) => {
    assert.equal(frame.out, sumOf(QUEUE_X.slice(0, k)), `第 ${k} 步`)
    assert.equal(frame.lanes.filter((lane) => lane.state === 'done').length, k, `第 ${k} 步`)
  })
  assert.equal(frames.at(-1).out, 24)
})

// ── 先在组里合起来 ──────────────────────────────────────────────────────────

/** HIP 文档里 __shfl_down 的定义：读第 lane + d 个 lane 的 v，超出 wave 的拿自己的。 */
function shflDownSum(values, d) {
  return values.map((v, lane) => v + (lane + d < values.length ? values[lane + d] : v))
}

test('wave 内交换和 __shfl_down 的定义对得上：前 d 个 lane 的数一样，log₂(wave 大小) 步以后 lane 0 是和', () => {
  for (const size of [WAVE, 64]) {
    const values = groupValues(size)
    const steps = shuffleSteps(values)
    assert.equal(steps.length - 1, shuffleCount(size), `wave ${size}`)
    assert.deepEqual(steps.map((s) => s.d), [null, ...Array.from({ length: shuffleCount(size) }, (_, k) => size / 2 ** (k + 1))])
    let reference = [...values]
    for (const step of steps.slice(1)) {
      reference = shflDownSum(reference, step.d)
      // 只有前 d 个 lane 的结果下一步还有人用；场景把别的记成 null
      assert.deepEqual(step.v.slice(0, step.d), reference.slice(0, step.d), `wave ${size}，d = ${step.d}`)
      assert.ok(step.v.slice(step.d).every((v) => v === null), `wave ${size}，d = ${step.d}`)
    }
    assert.equal(steps.at(-1).v[0], sumOf(values), `wave ${size}`)
  }
  // 检查点第 2 题：wave 64 是 6 步，一组 256 个线程是 4 个 wave
  assert.equal(shuffleCount(64), 6)
  assert.equal(GROUP_THREADS / 64, 4)
})

test('一组 256 个线程是 8 个 wave：数在 -8 到 8 之间，每次一样；8 个 wave 的和加起来是这一组的和', () => {
  const values = groupValues()
  assert.equal(values.length, GROUP_THREADS)
  assert.deepEqual(groupValues(), values)
  assert.ok(values.every((v) => Number.isInteger(v) && v >= VALUE_MIN && v <= VALUE_MAX))
  const sums = waveSums(values)
  assert.equal(sums.length, GROUP_WAVES)
  assert.equal(GROUP_WAVES, 8)
  assert.equal(sumOf(sums), sumOf(values))
})

// ── 每组只交一个数：五轮 ────────────────────────────────────────────────────

const CUS = 64 // 本书的卡

test('源码里 out[0] 上的原子加：每个元素一次是 n 次；先在组里合，HIP 剩 ⌈n / 256⌉ 次，Triton 剩 ⌈n / 1024⌉ 次（同 Notebook）', () => {
  assert.equal(roundPlan('atomic', 'hip', CUS).atomics, N)
  assert.equal(roundPlan('atomic', 'triton', CUS).atomics, N)
  assert.equal(roundPlan('block', 'hip', CUS).atomics, Math.ceil(N / 256))
  assert.equal(roundPlan('block', 'triton', CUS).atomics, Math.ceil(N / 1024))
  for (const name of ['atomic', 'block']) assert.equal(roundPlan(name, 'hip', CUS).partials, 0, name)
  for (const name of ['two_stage', 'fixed']) assert.equal(roundPlan(name, 'triton', CUS).atomics, 0, name)
})

test('两阶段派满组：partial 和组数一样多，第二阶段那一组 HIP 一个线程读 1024 个，Triton 读 64 块；partial 写一遍读一遍 2 MiB', () => {
  const hip = roundPlan('two_stage', 'hip', CUS)
  assert.deepEqual([hip.groups, hip.perGroup, hip.partials], [fullGroups('hip'), 256, 2 ** 18])
  assert.equal(secondStageShare('hip', hip.partials), 1024)
  assert.equal(partialBytes(hip), 2 * 2 ** 20)
  const triton = roundPlan('two_stage', 'triton', CUS)
  assert.deepEqual([triton.groups, triton.perGroup, triton.partials], [fullGroups('triton'), 1024, 2 ** 16])
  assert.equal(secondStageShare('triton', triton.partials), 64)
})

test('组数定死在 CU 数的 4 倍：256 组，一个线程先加 1024 个数（Triton 一组读 256 块），partial 只剩 256 个；写多了只派满', () => {
  const hip = roundPlan('fixed', 'hip', CUS)
  assert.deepEqual([hip.groups, hip.perGroup, hip.partials], [256, N / 256, 256])
  assert.equal(firstStageShare('hip', hip), 1024)
  assert.equal(secondStageShare('hip', hip.partials), 1)
  const triton = roundPlan('fixed', 'triton', CUS)
  assert.equal(firstStageShare('triton', triton), 256)
  // 同 %%hip 的 grid_limit：组数只往少里限
  assert.equal(roundPlan('fixed', 'hip', CUS, 1e6).groups, fullGroups('hip'))
  // 别的卡按它的 CU 数：96 个 CU × 4 = 384 组
  assert.equal(roundPlan('fixed', 'hip', 96).groups, 384)
})

test('torch 那一轮是 PyTorch 自己的写法，这几项都不数；五轮的先后同 Notebook', () => {
  assert.deepEqual(ROUNDS, ['atomic', 'block', 'two_stage', 'fixed', 'torch'])
  const torch = roundPlan('torch', 'hip', CUS)
  assert.deepEqual([torch.groups, torch.perGroup, torch.atomics, torch.partials], [null, null, null, null])
  assert.equal(firstStageShare('hip', torch), null)
})

test('个数带单位：一万以下空一格，写成万、亿时紧跟单位', () => {
  assert.equal(countUnit(256, '组'), '256 组')
  assert.equal(countUnit(2 ** 18, '组'), '26.2 万组')
  assert.equal(countUnit(N, '次'), '6711 万次')
  assert.equal(countUnit(2 ** 16, '个 program'), '6.55 万个 program')
  assert.equal(countUnit(3e8, '次'), '3 亿次')
})

test('星级规则够得着：两边都只读一遍 x，★2、★3 的门槛都不超过追平 torch.amax', () => {
  const outline = JSON.parse(readFileSync(new URL('../../docs/course/outline.json', import.meta.url), 'utf8'))
  const [one, two, three] = outline.stages.find((s) => s.id === STAGE_ID).lab.stars.map((star) => star.rule)
  assert.equal(one.checksAll, true)
  for (const rule of [two, three]) {
    assert.deepEqual(rule.ratio, ['torch_ms', 'median_ms'])
    assert.ok(rule.gte > 0 && rule.gte <= 1)
  }
  assert.ok(two.gte < three.gte)
})

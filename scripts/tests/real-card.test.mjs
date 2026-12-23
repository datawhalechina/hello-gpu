// 没有实验室 Notebook 的页面用的真卡数据（docs/course/real-card.json）：数挑得对，页面上写的结论和数据对得上。
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { buildRealCard, median, pick } from '../../docs/course/realCard.ts'

const file = JSON.parse(readFileSync(new URL('../../docs/course/real-card.json', import.meta.url), 'utf8'))
const card = buildRealCard(file)

test('每一组都有原始样本，首次启动量了 20 个新进程', () => {
  for (const s of file.series) {
    if (s.name === 'before_only') continue
    assert.ok(s.runs.length >= 2 && s.runs.every((r) => r.length >= 7 && r.every((x) => x > 0)), `${s.group} / ${s.name}`)
  }
  assert.equal(file.series.find((s) => s.group === 'first' && s.name === 'call').runs.length, 20)
  assert.equal(median([3, 1, 2]), 2)
  assert.throws(() => pick(file, 'hist', '没有这一条'), /没有/)
})

test('两个新进程量到的中位数相差不到两成', () => {
  for (const s of file.series) {
    if (s.group === 'first' || s.name === 'before_only') continue
    const m = s.runs.map(median)
    assert.ok(Math.max(...m) / Math.min(...m) < 1.2, `${s.group} / ${s.name} ${m}`)
  }
})

test('页面写的结论和数据对得上', () => {
  const { ns, step, hist, transpose, boss, agent, scan, spmv, launch } = card
  // 1-7、3-1：越远越慢，最近的缓存和 LDS 差不多
  assert.ok(ns.fma < ns.l0 && ns.l0 < ns.l2 && ns.l2 < ns.l2Far && ns.l2Far < ns.infinity && ns.infinity < ns.vram)
  assert.ok(Math.abs(ns.l0 / ns.lds - 1) < 0.15)
  // 1-6：隔到 64 字节就不再变慢
  assert.ok(step.s64 > step.s32 * 1.3 && step.s128 < step.s64 * 1.05)
  // 直方图：先在货架上数快十倍上下，少合并几档看不出差别
  assert.ok(hist.random.direct / hist.random.all > 9 && hist.two_levels.direct > hist.random.direct * 2)
  assert.ok(Math.abs(hist.random.all / hist.random.some - 1) < 0.03 && Math.abs(hist.two_levels.all / hist.two_levels.some - 1) < 0.03)
  // 前缀和：多等要花时间；没等对地方的那种碰巧没错
  assert.ok(scan.bothUs > scan.afterUs && scan.wrong === 0)
  // 转置：两种预热下，谁快谁慢都一样
  for (const before of ['memory', 'alu']) {
    const t = transpose[before]
    assert.ok(t.flat.b < t.flat.a && t.power.b < t.power.a && t.tall.a < t.tall.b && t.square.a < t.square.b, before)
    assert.ok(t.power.b > t.square.a * 10)
    assert.ok(spmv[before].random > spmv[before].near)
  }
  // 1-15：越界看不出；第二张只在算得多时变快；第三张变快
  assert.equal(boss.oob.before, boss.oob.after)
  assert.ok(boss.fork.after > boss.fork.before && boss.heavy.before / boss.heavy.after > 1.8 && boss.stride.before / boss.stride.after > 3)
  // 1-13、1-14：1000 个数时只有启动的开销；2²⁴ 个数时步长 8 最慢的慢一成多
  assert.ok(agent.smallUs.max / agent.smallUs.min < 1.12 && agent.big.max / agent.big.min < 1.05)
  assert.ok(agent.big8.max / agent.big.min > 1.1 && agent.big8.max / agent.big.min < 1.2)
  // 1-11：第一次的准备都在启动那一行里
  assert.ok(launch.firstCallMs / launch.firstMs > 0.98 && launch.callUs < launch.roundTripUs / 10)
})

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import { BUDGET, PAIRS, PATIENCE, WIDTH } from '../../docs/trial/multi-agent/team.ts'
import {
  ANATOMY, CLAUDE_VERSION, DEFAULTS, END, GEAK_REF, IMAGE, KNN, KNN_CASES, START, TASK, TEAM, WARMUP, judgeChain, settle,
  simulate,
} from '../../docs/trial/geak/geak.ts'

/**
 * 3-12 GEAK 剖析与复现。页面引的 GEAK v4.3.0 和 Notebook 的 hello_gpu.geak 是同一份：版本、默认值、每个环节引的行和原文、
 * 一轮收尾的规矩和样例、官方示例的用例。推演一次运行的规矩同 kernel_lane.js 的主循环，子 Agent 的标签是 geak.load 读运行
 * 轨迹时认得的写法；「四个数」的每道关和星级同大纲的 lab.stars。设了 HG_TEST_GEAK_CHECKOUT（一份 v4.3.0 的源码）时，
 * 再逐行核对引的原文还在那一行。
 */

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8')
const GEAK_PY = read('notebooks/common/src/hello_gpu/geak.py')
const MEASURE_PY = read('notebooks/common/src/hello_gpu/geak_measure.py')
const STAGE = stageById('trial-geak')

/** geak.py 里一个模块级常量的值（字符串或数）。 */
function pyConst(name) {
  const m = GEAK_PY.match(new RegExp(`^${name} = (.+)$`, 'm'))
  assert.ok(m, `geak.py 里找不到 ${name}`)
  return JSON.parse(m[1])
}

/** geak.py 里读运行轨迹用的正则（re.compile(r"…")），按 Python 的 fullmatch 包一层。 */
function pyLabel(name) {
  const m = GEAK_PY.match(new RegExp(`^${name} = re\\.compile\\(r"(.+)"\\)$`, 'm'))
  assert.ok(m, `geak.py 里找不到 ${name}`)
  return new RegExp(`^(?:${m[1]})$`)
}

/** geak.py 的 _ANATOMY：每个环节的名字，和它引的（文件，行号，原文）。 */
function pyAnatomy() {
  const lane = GEAK_PY.match(/^_LANE = "([^"]+)"$/m)[1]
  const block = GEAK_PY.slice(GEAK_PY.indexOf('_ANATOMY = ('), GEAK_PY.indexOf('def anatomy('))
  return block.split('_Step(').slice(1).map((chunk) => ({
    name: chunk.match(/^"([^"]+)"/)[1],
    where: [...chunk.matchAll(/\((_LANE|"[^"]+"),\s*(\d+),\s*"([^"]*)"\)/g)].map((m) => ({
      file: m[1] === '_LANE' ? lane : m[1].slice(1, -1),
      line: Number(m[2]),
      quote: m[3],
    })),
  }))
}

/** geak.py 的 _SETTLE_SAMPLES：八个编的样例，每个有累计最优、候选和期望的（赢家，换不换）。 */
function pySettleSamples() {
  const block = GEAK_PY.slice(GEAK_PY.indexOf('_SETTLE_SAMPLES = ('), GEAK_PY.indexOf('def check_settle('))
  const sample = /\("([^"]+)", ([\d.]+),\s*\[([^\]]*)\],\s*\((None|"[^"]+"), (True|False)\)\)/g
  const candidate = /_r\("([^"]+)", ([\d.]+), ([\d.]+)(?:, "([^"]*)")?(?:, "([^"]*)")?\)/g
  return [...block.matchAll(sample)].map((m) => ({
    label: m[1],
    best: Number(m[2]),
    results: [...m[3].matchAll(candidate)].map((r) => ({
      id: r[1],
      claimed: Number(r[2]),
      status: r[4] ?? 'verified',
      correctness: r[5] ?? 'pass',
      verified: Number(r[3]),
    })),
    want: { winner: m[4] === 'None' ? null : m[4].slice(1, -1), commit: m[5] === 'True' },
  }))
}

const agentsOf = (round) => round.events.filter((e) => e.kind === 'agent')
const labelsOf = (round) => agentsOf(round).map((e) => e.label)

// ── 和 Notebook 的 hello_gpu.geak 是同一份 ──────────────────────────────────

test('钉的版本、镜像、任务和三个默认值同 hello_gpu.geak', () => {
  assert.equal(GEAK_REF, pyConst('GEAK_REF'))
  assert.equal(CLAUDE_VERSION, pyConst('CLAUDE_VERSION'))
  assert.equal(IMAGE, pyConst('IMAGE'))
  assert.equal(TASK, pyConst('TASK'))
  assert.equal(DEFAULTS.minImprove, pyConst('MIN_IMPROVE'))
  assert.equal(DEFAULTS.candidateFloor, pyConst('CANDIDATE_FLOOR'))
  assert.equal(DEFAULTS.directorTolerance, pyConst('DIRECTOR_TOLERANCE'))
})

test('拆开一轮：11 个环节和 geak.anatomy() 同名同序，引的是同一行、同一段原文', () => {
  const py = pyAnatomy()
  assert.equal(py.length, 11)
  assert.deepEqual(ANATOMY.map((s) => s.name), py.map((s) => s.name))
  for (const [i, step] of ANATOMY.entries()) {
    assert.deepEqual(step.where.map((c) => ({ ...c })), py[i].where, `「${step.name}」引的行和 Notebook 不一样`)
  }
})

test('拆开一轮的说法：动手的环节是 GEAK 的子 Agent，算不算数、换不换、停不停是代码；你的团队连量也是代码', () => {
  const by = Object.fromEntries(ANATOMY.map((s) => [s.name, s]))
  for (const name of ['定方向', '改源码', '验证', '合并', '记忆', '最后一关']) assert.equal(by[name].geakBy, 'agent', name)
  for (const name of ['派活、扣预算', '哪些算数', '换不换', '停']) assert.equal(by[name].geakBy, 'code', name)
  for (const name of ['验证', '哪些算数', '换不换', '停', '最后一关']) assert.equal(by[name].teamBy, 'code', name)
  assert.equal(by['合并'].teamBy, 'none')
})

test('一轮的收尾：settle 和 Notebook 的参考答案在八个样例上交回同一个赢家、同一个换不换；热身就是第一个样例', () => {
  const samples = pySettleSamples()
  assert.equal(samples.length, 8)
  for (const s of samples) {
    const { winner, commit } = settle(s.results, s.best)
    assert.equal(winner?.id ?? null, s.want.winner, s.label)
    assert.equal(commit, s.want.commit, s.label)
  }
  assert.deepEqual({ best: WARMUP.best, results: WARMUP.results.map((c) => ({ ...c })) }, { best: samples[0].best, results: samples[0].results })
  const { winner, commit } = settle(WARMUP.results, WARMUP.best)
  assert.equal(winner.id, 'd1')
  assert.ok(commit)
  assert.ok(WARMUP.results[0].claimed > WARMUP.results[1].claimed, '热身讲的是：自报最大的那个不是赢家')
})

test('官方示例：形状和用法同复测脚本 geak_measure.py，15 个用例', () => {
  const shapes = MEASURE_PY.match(/^SHAPES = \((.+)\)$/m)[1]
  assert.deepEqual(KNN.shapes, [...shapes.matchAll(/\((\d+), (\d+), (\d+), (\d+)\)/g)].map((m) => m.slice(1).map(Number)))
  const layouts = MEASURE_PY.match(/^LAYOUTS = \((.+)\)$/m)[1]
  assert.deepEqual(KNN.layouts, [...layouts.matchAll(/"([^"]+)"/g)].map((m) => m[1]))
  assert.equal(KNN_CASES, 15)
})

test('你的团队的参数同 3-11（multiagent.Team 的默认值）', () => {
  assert.deepEqual({ ...TEAM }, { budget: BUDGET, width: WIDTH, patience: PATIENCE, pairs: PAIRS })
})

// ── 推演一次运行：同 kernel_lane.js 的主循环 ─────────────────────────────────

test('Notebook 的小预算：派 2 个、换上一个，只跑 1 轮；花预算的 2 段，子 Agent 一共十几段', () => {
  const run = simulate({ budget: 2, plan: 2, outcome: 'commit' })
  assert.equal(run.rounds.length, 1)
  assert.equal(run.stop, 'budget')
  assert.equal(run.paid, 2)
  const round = labelsOf(run.rounds[0])
  assert.deepEqual(round, [
    'tech_lead:plan r1', 'eng r1_d0:algorithm', 'verify r1_d0', 'eng r1_d1:memory', 'verify r1_d1', 'integrate r1',
    'commit r1', 'reprofile r1', 'tech_lead:memory r1', 'storage:reclaim r1',
  ])
  assert.equal(run.sessions, START.length + round.length + END.length)
  assert.ok(run.sessions >= 10 && run.sessions < 20, `先猜说的是「十几段」，现在是 ${run.sessions}`)
  assert.ok(run.maybe, 'Director 收下、确实变快时还有一段写经验卡片')
})

test('派活：计划多了截到剩余预算；预算 4、每轮 3 个，第 2 轮只剩 1 个；每轮只派 1 个时预算 2 跑 2 轮', () => {
  const cut = simulate({ budget: 2, plan: 3, outcome: 'commit' })
  assert.deepEqual(cut.rounds.map((r) => [r.planned, r.sent]), [[3, 2]])
  assert.deepEqual(simulate({ budget: 4, plan: 3, outcome: 'commit' }).rounds.map((r) => r.sent), [3, 1])
  const single = simulate({ budget: 2, plan: 1, outcome: 'commit' })
  assert.equal(single.rounds.length, 2)
  assert.equal(single.stop, 'budget')
  assert.ok(single.rounds.every((r) => !labelsOf(r).some((l) => l.startsWith('integrate'))), '一个方向不派 Integrator')
})

test('deep_explore：一次花 2 个预算，那一轮只派它；预算 6 跑 3 轮', () => {
  const run = simulate({ budget: 6, plan: 'deep', outcome: 'commit' })
  assert.equal(run.rounds.length, 3)
  for (const r of run.rounds) {
    assert.equal(r.cost, DEFAULTS.deepCost)
    assert.deepEqual(agentsOf(r).filter((a) => a.cost > 0).map((a) => a.label), [`deep r${r.round}_d0:deep_explore`])
  }
  assert.equal(simulate({ budget: 2, plan: 'deep', outcome: 'commit' }).rounds.length, 1)
})

test('停：连续 2 轮没进展先停，预算还剩也停；没换上的轮照样写记忆、清磁盘；算数但没快过 2% 时照样派 Integrator', () => {
  for (const outcome of ['flat', 'fail']) {
    const run = simulate({ budget: 6, plan: 2, outcome })
    assert.equal(run.rounds.length, DEFAULTS.maxNoImprove)
    assert.equal(run.stop, 'no_improve')
    assert.equal(run.spent, 4)
    assert.equal(run.maybe, null)
    for (const r of run.rounds) {
      const labels = labelsOf(r)
      assert.ok(!labels.some((l) => l.startsWith('commit') || l.startsWith('reprofile')), outcome)
      assert.equal(labels.some((l) => l.startsWith('integrate')), outcome === 'flat', outcome)
      assert.deepEqual(labels.slice(-2), [`tech_lead:memory r${r.round}`, `storage:reclaim r${r.round}`])
    }
  }
  // 预算和连续没进展同时到头时，记的是预算（同 kernel_lane.js 的 stopped_by）
  assert.equal(simulate({ budget: 2, plan: 1, outcome: 'fail' }).stop, 'budget')
})

test('子 Agent 的标签是 geak.load 读运行轨迹时认得的写法', () => {
  const PLAN = pyLabel('_PLAN')
  const ENGINEER = pyLabel('_ENGINEER')
  const VERIFY = pyLabel('_VERIFY')
  const ROUNDED = pyLabel('_ROUNDED')
  const runs = [simulate({ budget: 6, plan: 3, outcome: 'commit' }), simulate({ budget: 6, plan: 'deep', outcome: 'flat' })]
  for (const r of runs.flatMap((run) => run.rounds)) {
    for (const label of labelsOf(r)) {
      if (label.startsWith('tech_lead:plan')) assert.ok(PLAN.test(label), label)
      else if (/^(eng|deep) /.test(label)) assert.ok(ENGINEER.test(label), label)
      else if (label.startsWith('verify')) assert.ok(VERIFY.test(label), label)
      else if (/^(integrate|commit|tech_lead:memory) /.test(label)) assert.ok(ROUNDED.test(label), label)
    }
  }
  for (const label of ['director:setup', 'benchmark_engineer', 'tech_lead:report', 'director:validate']) {
    assert.ok([...START, ...END].some((s) => s.label === label), label)
    assert.ok(GEAK_PY.includes(`"${label}"`), `geak.py 不认 ${label}`)
  }
})

// ── 四个数，谁说了算 ──────────────────────────────────────────────────────

test('四个数：verify 判算不算、换不换；Director 低于报的 90% 标 flagged；★2、★3 照大纲的 lab.stars', () => {
  const stars = STAGE.lab.stars
  const chain = { expected: 1.5, claimed: 1.8, verified: 1.3, director: 1.25, yours: 1.1 }
  const v = judgeChain(chain, stars)
  assert.ok(v.counts && v.committed)
  assert.equal(v.reported, 1.3)
  assert.equal(v.director, 'accepted')
  assert.deepEqual(v.stars.map((s) => s.earned), [false, false])
  assert.match(v.stars[1].detail, /speedup ÷ geak_speedup = 0\.88/)

  assert.equal(judgeChain({ ...chain, director: 1.15 }, stars).director, 'flagged')
  assert.equal(judgeChain({ ...chain, verified: 1.15, director: 1.05 }, stars).director, 'accepted')
  assert.deepEqual(judgeChain({ ...chain, yours: 1.2 }, stars).stars.map((s) => s.earned), [true, true])

  const flat = judgeChain({ ...chain, verified: 1.01 }, stars)
  assert.ok(flat.counts && !flat.committed)
  assert.equal(flat.director, null)
  assert.deepEqual(flat.stars, [])
  assert.ok(!judgeChain({ ...chain, verified: 0.97 }, stars).counts)
})

test('关卡上线了（draft 或 ready）；★2 比起点和最终版本，★3 用的就是 Director 判 TechLead 的那条线', () => {
  assert.ok(['draft', 'ready'].includes(STAGE.status))
  const [s1, s2, s3] = STAGE.lab.stars
  assert.ok(s1.rule.checksAll)
  assert.deepEqual(s2.rule.ratio, ['start_ms', 'median_ms'])
  assert.deepEqual(s3.rule.ratio, ['speedup', 'geak_speedup'])
  assert.equal(s3.rule.gte, 1 - DEFAULTS.directorTolerance)
})

// ── 可选：拿一份 v4.3.0 的源码逐行核对 ─────────────────────────────────────

const CHECKOUT = process.env.HG_TEST_GEAK_CHECKOUT
test('设了 HG_TEST_GEAK_CHECKOUT：每个环节引的原文都还在 v4.3.0 源码的那一行', { skip: !CHECKOUT && '没设 HG_TEST_GEAK_CHECKOUT（指向一份 GEAK v4.3.0 的源码）' }, () => {
  for (const step of ANATOMY) {
    for (const c of step.where) {
      const lines = readFileSync(join(CHECKOUT, c.file), 'utf8').split('\n')
      assert.ok(lines[c.line - 1]?.includes(c.quote), `「${step.name}」：${c.file} 第 ${c.line} 行里没有 ${c.quote}`)
    }
  }
})

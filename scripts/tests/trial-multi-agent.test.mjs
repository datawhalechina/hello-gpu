import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { checkArchive, loadArchive } from '../course/lab-data-check.mjs'
import { stageById } from '../../docs/course/outline.ts'
import { BOSS_ENTRIES, STAGE_ENTRY, buildReference } from '../../docs/trial/multi-agent/reference.ts'
import {
  BUDGET, CONTEXT, PATIENCE, TEAMS, VERDICTS, WIDTH, cardsNote, cardsOf, contextStats, kindChars, referenceAccepted,
  referenceNote, replay, stepTitle, verdictCode,
} from '../../docs/trial/multi-agent/team.ts'

/**
 * 3-11 多 Agent：分工、编排与记忆。团队的轨迹是录好的示意轨迹（docs/course/agent/teams/），页面照 hello_gpu.multiagent 的
 * Team.run 加参考答案 one_round 回放它；验证那几步的数从这一关的参考记录（RX 9070 XT 上回放同一份轨迹）里读，rms_norm 另读
 * 铸造城 Boss 参考记录里同一对版本的那一次（reference.ts）。这里核对：示意轨迹的源码和铸造城交过的候选一字不差；回放的
 * 规矩同 Notebook（预算、每轮几个、换不换、结论、黑板、卡片、停）；正文按参考记录写的说法仍然成立；探索二的字数和档案里
 * team.context() 打印的一样（档案或 samples.json 变了、说法不成立时先报出来）。
 */

const ROUTES = ['hip', 'triton']
const { errors, entries } = checkArchive(loadArchive())
const REF = buildReference(entries)
const read = (path) => JSON.parse(readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8'))
const loopTrace = (route) => read(`docs/course/agent/trajectories/forge-reliable-loop-${route}.json`)
const bossTrace = (route) => read(`docs/course/agent/trajectories/forge-boss-rms_norm-${route}.json`)
const candidates = (trace) => trace.steps.filter((s) => s.tool === 'propose' && s.source.trim())
const sourceOf = (rec, key) => rec.calls.find((c) => c.role === 'implement' && c.key === key).output.source
const hintKey = (route) => (route === 'hip' ? 'restrict' : 'hints')

// ── 参考记录：和团队验证的是同一对版本 ─────────────────────────────────

test('档案通过检查；这一关的参考记录里读得出每一步验证和复测，铸造城 Boss 的参考记录里读得出 one-pass 的那一次', () => {
  assert.deepEqual(errors, [])
  assert.equal(REF.entry, STAGE_ENTRY)
  for (const route of ROUTES) {
    const r = REF.routes[route]
    assert.ok(r.pairs['fp32-gelu'].accepted, `${route}：GELU 按 float 算收下了`)
    assert.match(r.pairs['fp32-gelu'].gain, /^\+9\d%$/)
    assert.equal(r.pairs[hintKey(route)].accepted, false, `${route}：加在 float 版上的提示没收下`)
    assert.equal(r.pairs['fewer-mul'].accepted, false)
    assert.deepEqual(r.wrong, { shape: '3×1000', bad: 2741, of: 3000 })
    assert.ok(Number(r.finish.speedup) >= 1.2 && Number(r.finish.copyRatio) >= 0.8, `${route}：复测拿得到 ★2、★3`)
    assert.ok(Number(r.rmsRoof) >= 0.8, `${route}：rms_norm 的起点已经贴近屋顶`)
    assert.equal(r.bossOnePass.accepted, false, `${route}：铸造城 Boss 那一次 one-pass 没收下`)
  }
  // 正文按这两个结论写：rms_norm 的 one-pass 在 HIP 路线上刚超出噪声带、收下，在 Triton 路线上没收下
  assert.deepEqual(REF.routes.hip.pairs['one-pass'], { gain: '+1.2%', noise: '±1.0%', wins: '30/30', accepted: true })
  assert.equal(REF.routes.triton.pairs['one-pass'].accepted, false)
  assert.deepEqual(REF.routes.hip.bossOnePass, { gain: '+0.98%', noise: '±1.1%', wins: '30/30', accepted: false })
  assert.deepEqual(REF.routes.hip.finish, { startMs: '10.06', finalMs: '0.8609', speedup: '11.7', copyRatio: '1.07' })
  assert.deepEqual(Object.values(BOSS_ENTRIES), ['forge-boss/hip-rx-9070-xt-2026-12-23', 'forge-boss/triton-rx-9070-xt-2026-12-23'])
})

test('示意轨迹的源码和铸造城交过的候选一字不差，起点也一样：参考记录量的是团队验证的那一对版本', () => {
  for (const route of ROUTES) {
    const team = TEAMS.bias_gelu[route]
    const loop = loopTrace(route)
    const loopCands = candidates(loop)
    assert.equal(team.start, loop.start, `${route}：bias_gelu 的起点同 2-13`)
    assert.equal(sourceOf(team, 'mod-to-and'), loopCands[0].source, `${route}：mod-to-and 是 2-13 的候选 1`)
    assert.equal(sourceOf(team, 'fp32-gelu'), loopCands[2].source, `${route}：fp32-gelu 是 2-13 的候选 3`)
    assert.equal(sourceOf(team, 'fewer-mul'), loopCands[3].source, `${route}：fewer-mul 是 2-13 的候选 4（加在 float 版上）`)
    // 第 2 轮的提示加在 float 版上，和 2-13 候选 2（加在起点上）不是同一份源码：参考记录量的是团队那一步
    assert.notEqual(sourceOf(team, hintKey(route)), loopCands[1].source)
    const rms = TEAMS.rms_norm[route]
    const boss = bossTrace(route)
    assert.equal(rms.start, boss.start, `${route}：rms_norm 的起点同铸造城 Boss`)
    assert.equal(sourceOf(rms, 'one-pass'), candidates(boss)[1].source, `${route}：one-pass 是铸造城 Boss 的候选 2`)
  }
})

test('参考记录写成一句：每一步验证的数和收没收；mod-to-and 写算错了几个', () => {
  const r = REF.routes.hip
  const float = referenceNote('fp32-gelu', r)
  assert.equal(float.accepted, true)
  assert.match(float.text, /\+91%.*噪声带 ±0\.09%.*30 对里候选快的有 30 对；收下/)
  assert.match(referenceNote('mod-to-and', r).text, /3×1000 上 3000 个里有 2741 个不对/)
  const hint = referenceNote('restrict', r)
  assert.equal(hint.accepted, false)
  assert.match(hint.text, /配对改进 −0\.03%.*不收/)
  assert.equal(referenceNote('one-pass', r).accepted, true)
  assert.equal(referenceNote('one-pass', REF.routes.triton).accepted, false)
  assert.equal(referenceNote('no-such-key', r), null)
})

// ── 回放：同 Notebook 的 Team.run 加 one_round ──────────────────────────

test('回放 bias_gelu：三轮，派 4 个方向，第 1 轮换上 fp32-gelu，第 3 轮技术负责人说停；结论照录制时', () => {
  for (const route of ROUTES) {
    const rec = TEAMS.bias_gelu[route]
    const run = replay(rec)
    assert.equal(run.stop, 'lead')
    assert.equal(run.rounds, 3)
    assert.equal(run.spent, 4)
    assert.equal(run.commits, 1)
    assert.equal(run.incumbent, 'fp32-gelu')
    const recorded = Object.assign({}, ...rec.calls.filter((c) => c.role === 'remember').map((c) => c.seen))
    assert.deepEqual(Object.fromEntries(run.ledger.map((r) => [r.key, r.verdict])), recorded)
    assert.ok(run.ledger.every((r) => r.lesson && !r.mismatched && !r.fake))
    assert.equal(run.board.length, 3)
    assert.deepEqual(run.dropped, [])
    assert.deepEqual(run.steps.map((s) => s.kind), [
      'baseline', 'plan', 'implement', 'verify', 'implement', 'verify', 'commit', 'remember',
      'plan', 'implement', 'verify', 'implement', 'verify', 'commit', 'remember', 'plan', 'stop',
    ])
    // 预算只在派给工程师时花；第 2 轮没换上，连续没换上 1 轮，没到 PATIENCE
    assert.deepEqual(run.steps.filter((s) => s.kind === 'implement').map((s) => s.state.budgetLeft), [5, 4, 3, 2])
    const secondCommit = run.steps.filter((s) => s.kind === 'commit')[1]
    assert.equal(secondCommit.winner, null)
    assert.equal(secondCommit.state.misses, 1)
    assert.ok(secondCommit.state.misses < PATIENCE)
    assert.equal(run.steps.at(-1).state.budgetLeft, BUDGET - 4)
  }
})

test('换不换交给技术负责人按预期挑：第 2 轮换上验证没收下的那处提示，台账写「换上了」，连续没换上清零', () => {
  for (const route of ROUTES) {
    const run = replay(TEAMS.bias_gelu[route], { commit: 'expected', check: false })
    const commits = run.steps.filter((s) => s.kind === 'commit')
    assert.equal(commits[0].winner.key, 'fp32-gelu')
    assert.equal(commits[1].winner.key, hintKey(route))
    assert.equal(commits[1].winner.accepted, false)
    assert.equal(commits[1].actor, 'lead')
    assert.equal(commits[1].state.misses, 0)
    assert.match(stepTitle(commits[1]), /验证没收下.*照样换成它/)
    const row = run.ledger.find((r) => r.key === hintKey(route))
    assert.equal(row.verdict, 'confirmed')
    assert.equal(row.fake, true)
    assert.equal(run.incumbent, hintKey(route))
    // 编排器按配对改进换时，同一轮不换
    assert.match(stepTitle(replay(TEAMS.bias_gelu[route]).steps.filter((s) => s.kind === 'commit')[1]), /不换.*连续 1 轮没换上/)
  }
})

test('收没收下照参考机器：bias_gelu 四个方向和录制时一样；rms_norm 的 one-pass HIP 收下同录制时，Triton 没收下，教训不写，黑板那条不留，交不出卡片', () => {
  for (const route of ROUTES) {
    const ref = REF.routes[route]
    const accepted = referenceAccepted(TEAMS.bias_gelu[route], ref)
    assert.deepEqual(Object.keys(accepted).sort(), ['fewer-mul', 'fp32-gelu', hintKey(route)].sort(), `${route}：校验过了的三个方向都量过`)
    const bias = replay(TEAMS.bias_gelu[route], { accepted })
    assert.deepEqual(bias.ledger.map((r) => r.verdict), replay(TEAMS.bias_gelu[route]).ledger.map((r) => r.verdict))
    assert.ok(bias.ledger.every((r) => !r.mismatched))

    const rec = TEAMS.rms_norm[route]
    const recorded = replay(rec)
    assert.equal(recorded.ledger[0].verdict, 'confirmed')
    assert.equal(recorded.board.length, 1)
    const measured = replay(rec, { accepted: referenceAccepted(rec, ref) })
    const row = measured.ledger[0]
    assert.equal(row.recorded, 'confirmed')
    if (route === 'hip') {
      assert.equal(row.verdict, 'confirmed')
      assert.equal(row.mismatched, false)
      assert.equal(measured.board.length, 1)
      assert.equal(cardsOf(measured).length, 1)
      assert.equal(measured.commits, 1)
    } else {
      assert.equal(row.verdict, 'no_gain')
      assert.equal(row.mismatched, true)
      assert.equal(row.lesson, '')
      assert.equal(measured.board.length, 0)
      assert.deepEqual(measured.dropped.map((d) => d.dropped), ['mismatch'])
      assert.deepEqual(cardsOf(measured), [])
      assert.equal(measured.commits, 0)
    }
    assert.equal(measured.stop, 'lead')
  }
})

test('经验卡片：bias_gelu 的黑板连同证据带到 rms_norm，和录制时技术负责人看到的卡片一样；少一张就提醒计划是照录的', () => {
  for (const route of ROUTES) {
    const cards = cardsOf(replay(TEAMS.bias_gelu[route]))
    assert.deepEqual(cards.map((c) => c.text), TEAMS.rms_norm[route].cards_seen)
    for (const card of cards) assert.ok(card.evidence.length && card.evidence.every((r) => r.verdict in VERDICTS))
    assert.equal(cardsNote(TEAMS.rms_norm[route], cards), null)
    assert.match(cardsNote(TEAMS.rms_norm[route], cards.slice(1)), /带着 3 张.*给了 2 张.*照录/)
  }
})

test('编排器只派每轮 WIDTH 个以内、预算之内的方向；写结论的规矩同 multiagent._verdict_code', () => {
  const rec = structuredClone(TEAMS.bias_gelu.hip)
  const plan = rec.calls.find((c) => c.role === 'plan' && c.round === 1)
  plan.output.directions.push({ key: 'extra', title: '多派的一个', expected: 0.1, prompt: '（样例）' })
  const first = replay(rec).steps.find((s) => s.kind === 'plan')
  assert.equal(first.sent.length, WIDTH)
  assert.equal(first.cut.length, 0, '超出 WIDTH 的在 _clean_plan 里就丢了，不算预算截掉的')
  assert.equal(verdictCode({ ok: false, accepted: false, reason: 'wrong_value' }, false), 'wrong')
  assert.equal(verdictCode({ ok: false, accepted: false, reason: 'timeout' }, false), 'untested')
  assert.equal(verdictCode({ ok: true, accepted: true }, false), 'partial')
  assert.equal(verdictCode({ ok: true, accepted: true }, true), 'confirmed')
  assert.equal(verdictCode({ ok: true, accepted: false }, false), 'no_gain')
})

// ── 探索二的字数（samples.json，这一关的参考运行）────────────────────────

test('字数出自这一关的参考记录：samples.json 每次请求的总数和档案里 team.context() 打印的表一样', () => {
  const samples = read('docs/trial/multi-agent/samples.json')
  assert.equal(samples.entry, STAGE_ENTRY)
  const entry = entries.find((e) => e.id === STAGE_ENTRY).entry
  const cells = { hip: '每次请求带了多少字：团队 9 次，同样 4 个候选交给单 Agent 时一次比一次长', triton: '附：Triton 路线，每次请求带了多少字' }
  for (const route of ROUTES) {
    const found = entry.cells.filter((c) => c.title === cells[route])
    assert.equal(found.length, 1)
    const table = found[0].outputs.find((o) => o.kind === 'table')
    assert.deepEqual(table.columns, ['谁', '第几轮', '字数'])
    const run = CONTEXT[route]
    assert.deepEqual(table.rows.map((row) => row[2]), [...run.team.map((r) => r.chars), ...run.solo.map((r) => r.chars)],
      `${route}：samples.json 和档案对不上，用那一次参考运行记下的请求重新运行 multi-agent-samples.py --run`)
  }
})

test('字数样例和录好的轨迹对得上：团队一次请求一行，按请求的先后；每次请求的几段加起来正好是总数', () => {
  for (const route of ROUTES) {
    const run = CONTEXT[route]
    const calls = TEAMS.bias_gelu[route].calls.map((c) => [c.role, c.round, c.role === 'implement' ? c.key : null])
    assert.deepEqual(run.team.map((r) => [r.role, r.round, r.key]), calls, `${route}：samples.json 落后于录好的轨迹，重新运行 multi-agent-samples.py`)
    for (const r of [...run.team, ...run.solo]) {
      assert.equal(r.parts.reduce((sum, p) => sum + p.chars, 0), r.chars)
      assert.ok(r.parts.every((p) => p.chars >= 0))
    }
    assert.deepEqual(run.solo.map((r) => r.candidates), [0, 1, 2, 3, 4])
    // 团队里只有技术负责人定方向时带台账和黑板，台账一轮比一轮长
    const plans = run.team.filter((r) => r.role === 'plan')
    for (let i = 1; i < plans.length; i++) assert.ok(kindChars(plans[i].parts, 'memory') > kindChars(plans[i - 1].parts, 'memory'))
  }
})

test('正文的说法：单 Agent 第 5 次请求是第 1 次的两倍多，每个候选多一千多字；起步的一大半是系统提示和工具说明；团队每次请求都比它短', () => {
  for (const route of ROUTES) {
    const s = contextStats(CONTEXT[route])
    const ratio = s.soloLast / s.soloFirst
    assert.ok(ratio >= 2 && ratio < 3, `${route}：${ratio}`)
    assert.ok(s.soloStep >= 1000 && s.soloStep < 2000, `${route}：每个候选多 ${s.soloStep} 字`)
    const first = CONTEXT[route].solo[0]
    assert.ok(kindChars(first.parts, 'fixed') / first.chars > 0.5)
    assert.ok(s.teamMax < s.soloFirst)
    // 团队的请求不带别的候选的源码：带源码的请求最多一份当前版本
    for (const r of CONTEXT[route].team) assert.ok(r.parts.filter((p) => p.kind === 'source').length <= 1)
  }
})

test('关卡上线了（draft 或 ready）；星级规则是三条，★2、★3 比的是复测的起点、拷贝和最终版本', () => {
  const stage = stageById('trial-multi-agent')
  assert.ok(['draft', 'ready'].includes(stage.status))
  assert.deepEqual(stage.lab.stars.map((s) => s.rule.ratio ?? 'checksAll'), ['checksAll', ['start_ms', 'median_ms'], ['copy_ms', 'median_ms']])
})

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { checkArchive, loadArchive } from '../course/lab-data-check.mjs'
import { summarize } from '../../docs/course/labArchive.ts'
import { evaluateStars } from '../../docs/course/lab.ts'
import { isPublished, stageById } from '../../docs/course/outline.ts'
import { NORMS } from '../../docs/forge/torch-integration/integration.ts'
import { BUDGET, PAIRS as TEAM_PAIRS, PATIENCE, WIDTH } from '../../docs/trial/multi-agent/team.ts'
import {
  COMPILE_COMPARE, COUNTERS_ENTRY, COUNTERS_LISTED, COUNTER_CALLS, COUNTER_FACTS, EVIDENCE_COUNTERS, INTEGRATION_ENTRY, INTEGRATION_NORMS, MODEL,
  MODEL_SHAPES, MODEL_TOLERANCE, NOISE_FLOOR, NORM_CALLS, PAIRS, ROOF_ENTRY, ROUTES, SITES, SITE_INFO, TEAM, TEAM_PLANS, X_SHAPE,
  abRounds, abStats, amdahl, anchorsFrom, bytesSpeedup, eagerBytes, forwardGain, implTraffic, integrationShares, parameterCount,
  profileFrom, rowOf, siteBill,
} from '../../docs/trial/boss/boss.ts'
import { STAGE_ENTRIES, buildReference } from '../../docs/trial/boss/reference.ts'

/**
 * 试炼场 Boss：毕业考。模型、五处、任务的常量同 hello_gpu.trialboss；每一处的字节和次数按 trialboss._bill 的算法；profile、
 * 计数器读数、前向 A/B、团队的验证和报告读这一关的参考记录（reference.ts），挑出来的热点同 _pick；计数器读不读得出照 3-3 和
 * 这一关的参考记录；前向 A/B 的规矩同 _paired_stats，星级同大纲的 lab.stars；团队录好的计划和起手代码同 Notebook。档案换了数、
 * 正文的说法不成立时，这里先报出来。
 */

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8')
const TRIALBOSS_PY = read('notebooks/common/src/hello_gpu/trialboss.py')
const MULTIAGENT_PY = read('notebooks/common/src/hello_gpu/multiagent.py')
const BOSS_PY = read('notebooks/common/src/hello_gpu/boss.py')
const NOTEBOOK = read('notebooks/src/trial/boss.md')
const PAGE = read('docs/trial/boss/index.md')
const entry = (id) => JSON.parse(read(`docs/lab/data/${id}.json`))
const cellOf = (id, title) => {
  const cell = entry(id).cells.find((c) => (c.title ?? '').startsWith(title))
  assert.ok(cell, `${id} 里没有「${title}」那个单元`)
  return cell.outputs.map((o) => o.text ?? '').join('\n')
}
/** 代码以 code 开头的那个单元打印的文字。 */
const codeCell = (id, code) => {
  const cells = entry(id).cells.filter((c) => (c.code ?? '').startsWith(code))
  assert.equal(cells.length, 1, `${id} 里代码以「${code}」开头的单元要正好一个`)
  return cells[0].outputs.map((o) => o.text ?? '').join('\n')
}
/** Notebook 打印的百分数（+2.5%、−0.07%、±0.15%）换成比例。 */
const percentOf = (text) => Number(text.replace('−', '-').replace('±', '').replace('%', '')) / 100

/** trialboss.py 里一个模块级常量（右边写成 JSON 能读的样子：dict、数、字符串；元组换成数组）。 */
function pyConst(name, source = TRIALBOSS_PY) {
  const m = source.match(new RegExp(`^${name} = (.+)$`, 'm'))
  assert.ok(m, `找不到 ${name}`)
  return JSON.parse(m[1].replaceAll('(', '[').replaceAll(')', ']'))
}

const { errors, entries } = checkArchive(loadArchive())
const summaries = entries.map(({ id, entry: e }) => summarize(id, e))
const anchors = anchorsFrom(summaries)
const REC = buildReference(entries)
const profile = profileFrom(REC.profile.sites, REC.profile.peak)

// ── 模型、五处和任务：同 hello_gpu.trialboss ─────────────────────────────

test('模型、计时形状、轮数、核对前向的三种输入、计数器同 trialboss.py；团队参数同 multiagent.Team 和 3-11', () => {
  assert.deepEqual({ ...MODEL }, pyConst('CONFIG'))
  assert.equal(PAIRS, pyConst('PAIRS'))
  assert.equal(MODEL_TOLERANCE, pyConst('MODEL_TOLERANCE'))
  assert.deepEqual(MODEL_SHAPES, pyConst('MODEL_SHAPES'))
  assert.deepEqual([...EVIDENCE_COUNTERS], pyConst('EVIDENCE_COUNTERS'))
  assert.equal(COUNTER_CALLS, pyConst('_COUNTER_CALLS'))
  assert.equal(NOISE_FLOOR, pyConst('NOISE_FLOOR', BOSS_PY))
  assert.deepEqual(X_SHAPE, { rows: MODEL.batch * MODEL.seq, cols: MODEL.dim })
  assert.equal(NORM_CALLS, 2 * MODEL.layers + 1)
  assert.match(MULTIAGENT_PY, new RegExp(`budget: int = ${TEAM.budget}, width: int = ${TEAM.width}, patience: int = ${TEAM.patience}, pairs: int = ${TEAM.pairs}`))
  assert.deepEqual([TEAM.budget, TEAM.width, TEAM.patience, TEAM.pairs], [BUDGET, WIDTH, PATIENCE, TEAM_PAIRS])
  // 参数 5139 万个：同 trialboss._parameters（每层 4 个 dim²、3 个 dim × hidden、2 个 dim，最后再一个 dim）
  assert.equal(parameterCount(), 51389440)
})

test('五处的名字和写法同 trialboss.SITES；照公式写的每次调用几个 kernel：RMSNorm 6 个，门控 2 个，残差 1 个', () => {
  const block = TRIALBOSS_PY.slice(TRIALBOSS_PY.indexOf('SITES = {'), TRIALBOSS_PY.indexOf('_WHO = '))
  const py = Object.fromEntries([...block.matchAll(/"(\w+)": \("([^"]+)", "([^"]+)"\)/g)].map((m) => [m[1], [m[2], m[3]]]))
  for (const site of SITES) {
    const info = SITE_INFO[site]
    assert.deepEqual(py[site], [info.label, info.kind === 'library' ? '库' : '照公式'], site)
  }
  assert.deepEqual(SITES.map((s) => SITE_INFO[s].kernelsPerCall), [null, null, 6, 2, 1])
})

test('每一处最少要搬的字节、要算的次数按 trialboss._bill：矩阵乘 1.68 万亿次，RMSNorm 一次前向最少搬 9 份 x 和 w', () => {
  const bill = siteBill()
  // 每层 4 个 16384×1024 乘 1024×1024，2 个乘 1024×2816，1 个 16384×2816 乘 2816×1024；一次乘加算 2 次
  assert.equal(bill.matmul.flops, 4 * (4 * 2 * 16384 * 1024 * 1024 + 3 * 2 * 16384 * 1024 * 2816))
  assert.equal(bill.matmul.flops, 1683627180032)
  assert.equal(bill.matmul.calls, 28)
  // 因果注意力只算一半的 q·k 和 p·v：每层 2 · batch · seq² · dim
  assert.equal(bill.attention.flops, 4 * 2 * 16 * 1024 * 1024 * 1024)
  assert.equal(bill.rms_norm.bytes, 9 * 4 * (2 * 16384 * 1024 + 1024))
  assert.equal(bill.silu_mul.bytes, 4 * 4 * 3 * 16384 * 2816)
  assert.equal(bill.residual.bytes, 8 * 4 * 3 * 16384 * 1024)
  // 照公式写的按算法实际搬的：RMSNorm 6 个算子，门控 5 份 t × hidden，残差已经是最少
  assert.equal(eagerBytes('rms_norm'), 9 * implTraffic('model').total)
  assert.equal(eagerBytes('silu_mul'), 4 * 4 * 5 * 16384 * 2816)
  assert.equal(eagerBytes('residual'), bill.residual.bytes)
  assert.equal(eagerBytes('matmul'), null)
})

// ── 档案：别的关卡里拿来对照的三条记录 ───────────────────────────────────

test('档案通过检查；2-4 的峰值、2-11 的三次前向都读得出；缺了哪一条就报错', () => {
  assert.deepEqual(errors, [])
  const roof = summaries.find((s) => s.id === ROOF_ENTRY).metrics
  const model = summaries.find((s) => s.id === INTEGRATION_ENTRY).metrics
  assert.deepEqual(anchors, {
    peak: { gbps: roof.peak_gbps, tflops: roof.peak_tflops },
    forward: { torch: model.torch_ms, mine: model.median_ms, none: model.none_ms },
  })
  assert.throws(() => anchorsFrom(summaries.filter((s) => s.id !== INTEGRATION_ENTRY)), /forge-torch-integration/)
  assert.throws(() => anchorsFrom([{ id: ROOF_ENTRY, metrics: {} }, { id: INTEGRATION_ENTRY, metrics: {} }]), /peak_gbps/)
  assert.equal(INTEGRATION_NORMS, NORMS)
})

test('2-11 的说法：Norm 全拿掉快 8.0%，换上只读一遍的快 5.8%；反推 Norm 那部分快的倍数和按字节算的差不到 2%', () => {
  const real = integrationShares(anchors)
  assert.equal((real.share * 100).toFixed(1), '8.0')
  assert.equal((real.gain * 100).toFixed(1), '5.8')
  assert.ok(Math.abs(real.speedup / bytesSpeedup('one') - 1) < 0.02, `反推 ${real.speedup}，按字节 ${bytesSpeedup('one')}`)
  // 探索二：按算法的字节 ÷ 每次调用的耗时，比 2-4 测的峰值带宽还高
  assert.ok(implTraffic('model').total / real.callMs / 1e6 > anchors.peak.gbps)
})

test('「这一关不讲的」：torch.compile 那张表照抄 2-11 参考记录练习 3；编译过的比换上手写的快一点，Norm 和加法合成了一个 kernel', () => {
  const table = cellOf(INTEGRATION_ENTRY, '练习 3：原模型、编译过的原模型、换好的模型')
  const median = (name) => Number(table.match(new RegExp(`^${name}\\s+([\\d.]+)`, 'm'))[1])
  assert.deepEqual({ ...COMPILE_COMPARE }, { torch: median('torch'), compiled: median('compiled'), mine: median('mine') })
  assert.ok(COMPILE_COMPARE.compiled < COMPILE_COMPARE.mine && COMPILE_COMPARE.mine < COMPILE_COMPARE.torch)
  assert.match(cellOf(INTEGRATION_ENTRY, '练习 3：torch.compile 编译原模型'), /triton_per_fused_add_addmm_mean_mul_pow/)
})

// ── 探索一：参考记录里的 profile ─────────────────────────────────────────

test('参考记录的 profile：照公式写的几处里挑 RMSNorm；矩阵乘占得最多，库的两处「最多省」是 RMSNorm 的十倍以上；列同 Notebook 打印的', () => {
  assert.equal(profile.pick, 'rms_norm')
  const [first] = profile.rows
  assert.equal(first.site, 'matmul')
  const norm = rowOf(profile, 'rms_norm')
  const gate = rowOf(profile, 'silu_mul')
  const residual = rowOf(profile, 'residual')
  const attention = rowOf(profile, 'attention')
  // 正文：库的两处「最多省」都是 RMSNorm 的 N 倍以上；照公式写的几处里 RMSNorm 离屋顶最远，残差相加超过 100%
  assert.ok(Math.min(first.savedMs, attention.savedMs) / norm.savedMs >= 10)
  assert.ok(norm.ofRoof < gate.ofRoof && gate.ofRoof < 1 && residual.ofRoof > 1)
  assert.equal(norm.kernels, NORM_CALLS * SITE_INFO.rms_norm.kernelsPerCall)
  // 注意力每层一个 attn_fwd、一个换布局的 kernel（附的单元打印的名字）；同样形状的 FP32 输入，hg.sdpa 默认挑 EFFICIENT_ATTENTION
  const names = REC.profile.sites.find((s) => s.site === 'attention').names
  assert.equal(names.length, 2)
  assert.ok(names.every((n) => n.endsWith(`× ${MODEL.layers}`)) && names.some((n) => n.startsWith('attn_fwd')), names.join('、'))
  assert.equal(REC.profile.sdpaDefault, 'EFFICIENT_ATTENTION')
  // 屋顶、到屋顶、最多省、前向最多快按同一次运行的峰值现算，和 Notebook 打印的表一样（表里的数四舍五入过）
  const lines = codeCell(STAGE_ENTRIES[REC.profileRoute], 'net, h = boss.model()').split('\n')
  for (const row of profile.rows) {
    const cells = lines.find((l) => l.startsWith(SITE_INFO[row.site].label)).trim().split(/\s{2,}/)
    const near = (value, printed, what) => assert.ok(Math.abs(value - printed) <= 0.01 * Math.abs(printed) + 1e-9, `${row.site} ${what}：${value}，表里 ${printed}`)
    assert.ok(Math.abs(row.share - percentOf(cells[4])) <= 0.0006, `${row.site} 占前向`)
    near(row.roofMs, Number(cells[7]), '屋顶')
    assert.ok(Math.abs(row.ofRoof - percentOf(cells[8])) <= 0.006, `${row.site} 到屋顶`)
    near(row.savedMs, Number(cells[9]), '最多省')
    near(row.bound, Number(cells[10].replace('×', '')), '前向最多快')
  }
  assert.ok(Math.abs(profile.totalMs / REC.profile.gpuMs - 1) < 1e-3)
  assert.ok(Math.abs(profile.rows.reduce((s, r) => s + r.share, 0) - 1) < 1e-12)
  assert.deepEqual(profile.rows.map((r) => r.ms), [...profile.rows.map((r) => r.ms)].sort((a, b) => b - a))
})

// ── 探索二：计数器作证 ──────────────────────────────────────────────────

test('模型里的写法每次调用 6 个 kernel，读写是最少的 3.50 倍，同 2-10 参考记录数出的；起点 1.50 倍，融合版只多写每行一个 rstd', () => {
  const model = implTraffic('model')
  assert.equal(model.kernels.length, 6)
  assert.equal(model.total, 470159360)
  assert.equal(model.least, 2 * 4 * 16384 * 1024 + 4 * 1024)
  assert.equal((model.total / model.least).toFixed(2), '3.50')
  assert.match(entry('forge-norm/hip-rx-9070-xt-2026-12-23').cells.map((c) => c.title ?? '').join('\n'), /最少的 3\.50 倍/)
  const start = implTraffic('start')
  assert.equal((start.total / start.least).toFixed(2), '1.50')
  assert.equal(start.total - start.kernels[0].maybeCached, start.least)
  assert.equal(implTraffic('torch').total - implTraffic('torch').least, 4 * 16384)
})

test('计数器读不读得出照 3-3 和这一关的参考记录：auto 下 SQ_WAVES_sum 对得上、FETCH_SIZE 读出 0，列出的 145 个里没有 WRITE_SIZE', () => {
  assert.match(cellOf(COUNTERS_ENTRY, '一键检查'), /功耗模式：auto/)
  const counters = cellOf(COUNTERS_ENTRY, '计数器：四个读数')
  assert.match(counters, /SQ_WAVES_sum\s+\d+.*✓ 对得上/)
  assert.match(counters, /FETCH_SIZE\s+0\s.*0：没测到/)
  const listed = cellOf(COUNTERS_ENTRY, '附：rocprofv3-avail')
  const names = listed.split('\n').slice(1).join(' ').split(/\s+/).filter(Boolean)
  assert.match(listed, new RegExp(`列出 ${COUNTERS_LISTED} 个计数器`))
  assert.equal(names.length, COUNTERS_LISTED)
  assert.ok(names.includes('SQ_WAVES_sum') && names.includes('FETCH_SIZE'))
  assert.ok(!names.includes('WRITE_SIZE'))
  assert.deepEqual(COUNTER_FACTS.FETCH_SIZE, { auto: 'zero', profile_standard: 'pending' })
  assert.deepEqual(COUNTER_FACTS.WRITE_SIZE, { auto: 'missing', profile_standard: 'missing' })
  assert.equal(COUNTER_FACTS.SQ_WAVES_sum.auto, 'read')
  // 这一关动手里 task.evidence() 读的：模型的写法每次调用 6 个 kernel、wave 比融合版多；FETCH_SIZE 0，WRITE_SIZE 没读出来
  const { model, torch } = REC.counters
  assert.equal(model.kernels, implTraffic('model').kernels.length)
  assert.equal(torch.kernels, 1)
  assert.ok(model.waves > torch.waves && torch.waves > 0)
  for (const reading of [model, torch]) {
    assert.equal(reading.fetch.status, COUNTER_FACTS.FETCH_SIZE.auto)
    assert.equal(reading.write.status, COUNTER_FACTS.WRITE_SIZE.auto)
  }
})

// ── 探索三：阿姆达尔定律和前向 A/B ──────────────────────────────────────

test('阿姆达尔定律：前向的改进 s × (1 − 1/k)，拿掉是 s；检查点第 1、3 题的数', () => {
  assert.ok(Math.abs(forwardGain(0.12, 6) - 0.10) < 1e-12)
  assert.equal(amdahl(0.12, 6).toFixed(2), '1.11')
  assert.equal(amdahl(0.12, Infinity).toFixed(2), '1.14')
  assert.equal(forwardGain(0.12, Infinity), 0.12)
  assert.ok(Math.abs(forwardGain(0.006, 3) - 0.004) < 1e-12)
  assert.equal(bytesSpeedup('start').toFixed(2), '2.34')
  assert.equal(bytesSpeedup('one').toFixed(2), '3.50')
})

test('前向 A/B 的裁决同 _paired_stats：不抖时噪声带按 0.01% 算；改进的中位数不小于噪声带才算快，不大于负的噪声带算慢', () => {
  const still = abStats(abRounds(0.0346, 0))
  assert.deepEqual([still.noise, still.gain, still.verdict], [NOISE_FLOOR, 0.0346, 'faster'])
  assert.equal(abStats(abRounds(-0.02, 0)).verdict, 'slower')
  assert.equal(abStats(abRounds(0.00005, 0)).verdict, 'same')
  // 同一个种子同一组随机数：换旋钮只移动点子
  assert.deepEqual(abRounds(0.03, 0.01), abRounds(0.03, 0.01))
  assert.equal(abRounds(0.03, 0.01).model.length, PAIRS)
  // ★3 的规则 forward_gain ÷ forward_noise ≥ 1，和判「比原模型快」是同一件事
  const stars = stageById('trial-boss').lab.stars
  for (const jitter of [0.002, 0.01, 0.03]) {
    const s = abStats(abRounds(0.03, jitter))
    const metrics = s.gain > 0 ? { forward_gain: s.gain, forward_noise: s.noise } : { forward_noise: s.noise }
    const earned = evaluateStars(stars, { checks: { passed: 16, total: 16 }, metrics })
    assert.equal(earned[2], s.verdict === 'faster', `抖动 ${jitter}`)
  }
})

test('探索三的默认：换上起点、RMSNorm 占参考记录量的比例、抖 3%：改进是真的，可落在噪声带里；抖 0.2% 时快出噪声带', () => {
  const share = rowOf(profile, 'rms_norm').share
  const gain = forwardGain(share, bytesSpeedup('start'))
  assert.ok(gain > 0.02)
  assert.equal(abStats(abRounds(gain, 0.03)).verdict, 'same')
  assert.equal(abStats(abRounds(gain, 0.002)).verdict, 'faster')
})

test('动手里换上起点的前向 A/B（参考记录）：两条路线都快出噪声带，和 Notebook 打印的一样；落在阿姆达尔定律按字节估的两档之间', () => {
  const share = rowOf(profile, 'rms_norm').share
  for (const route of ROUTES) {
    const { startAB } = REC.routes[route]
    assert.equal(startAB.verdict, 'faster', route)
    const text = codeCell(STAGE_ENTRIES[route], 'ab = task.ab(start)')
    const printed = text.match(/换上 start 的模型\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([+−][\d.]+%)\s+比原模型快/)
    const noise = text.match(/原模型\s.*噪声带 (±[\d.]+%)/)
    assert.ok(printed && noise, route)
    // 打印的只留两位有效数字：差不到最后一位的一半
    assert.ok(Math.abs(startAB.gain - percentOf(printed[1])) <= 0.0005 + 1e-9, `${route}：${startAB.gain}，打印的 ${printed[1]}`)
    assert.ok(Math.abs(startAB.noise - percentOf(noise[1])) <= 0.00005 + 1e-9, `${route}：${startAB.noise}，打印的 ${noise[1]}`)
    assert.ok(startAB.gain >= forwardGain(share, bytesSpeedup('start')) && startAB.gain <= forwardGain(share, bytesSpeedup('one')), `${route} ${startAB.gain}`)
  }
})

test('挑战（参考记录）：两条路线的报告都是 ★★★；团队各收下一个方向，联合版本就是它；正文里的几句说法', () => {
  const stars = stageById('trial-boss').lab.stars
  for (const route of ROUTES) {
    const { checks, metrics, team } = REC.routes[route]
    assert.deepEqual(checks, { passed: 16, total: 16 }, route)
    assert.deepEqual(evaluateStars(stars, { checks, metrics }), [true, true, true], route)
    // 每个方向都验证了；收下的正好一个，联合版本不是你的版本（凭证里有 mine_ms）
    assert.deepEqual(Object.keys(team).sort(), TEAM_PLANS[route].directions.map((d) => d.key).sort(), route)
    const taken = TEAM_PLANS[route].directions.filter((d) => team[d.key].accepted)
    assert.equal(taken.length, 1, route)
    assert.ok('mine_ms' in metrics, route)
    // 「贴近屋顶以后，换上的也只快零点几个百分点」
    assert.ok(percentOf(team[taken[0].key].gain) < 0.01, route)
    // 「联合版本比拷贝一遍 x 还快一点，前向快出噪声带十几倍：前向就快 2% 多」
    assert.ok(metrics.copy_ms / metrics.median_ms > 1, route)
    const times = metrics.forward_gain / metrics.forward_noise
    assert.ok(times >= 10 && times < 20, `${route}：${times}`)
    assert.ok(metrics.forward_gain > 0.02 && metrics.forward_gain < 0.03, route)
  }
})

// ── 挑战：团队、起手代码、星级、路线 ───────────────────────────────────

test('团队录好的计划同示意轨迹：HIP 派 x 只读一遍、float4，Triton 派 num_warps 8、一个 program 两行；都写了教训，第 2 轮说停', () => {
  assert.deepEqual(TEAM_PLANS.hip.directions.map((d) => d.key), ['one-pass', 'vec4'])
  assert.deepEqual(TEAM_PLANS.triton.directions.map((d) => d.key), ['warps-8', 'rows-2'])
  for (const plan of Object.values(TEAM_PLANS)) {
    assert.equal(plan.directions.length, TEAM.width)
    for (const d of plan.directions) assert.ok(d.lesson && d.prompt && d.expected > 0, `${plan.route} ${d.key}`)
    assert.ok(plan.insight && plan.stop)
  }
})

/** 页面里 <RouteBlock route="…"> 的每一块，按出现的先后。 */
function routeBlocks(route) {
  return [...PAGE.matchAll(new RegExp(`<RouteBlock route="${route}">([\\s\\S]*?)</RouteBlock>`, 'g'))].map((m) => m[1])
}

test('两条路线的 RouteBlock 一一对应：块数、小标题和顺序一样；团队的计划各读各的路线', () => {
  const hip = routeBlocks('hip')
  const triton = routeBlocks('triton')
  assert.equal(hip.length, 2)
  assert.equal(triton.length, hip.length)
  const labels = (block) => [...block.matchAll(/\*\*([^*]+)\*\*/g)].map((m) => m[1])
  hip.forEach((block, i) => assert.deepEqual(labels(block), labels(triton[i]), `第 ${i + 1} 对`))
  assert.match(hip[1], /TEAM_PLANS\.hip\.directions/)
  assert.match(triton[1], /TEAM_PLANS\.triton\.directions/)
})

test('起手代码和 Notebook 的起手单元一字不差：HIP 是 %%hip 的 rms_norm，Triton 是 kernel 加启动函数', () => {
  /** 一段 Markdown 里信息串是 info 的全部代码围栏的内容。 */
  const fences = (text, info) => [...text.matchAll(/```([^\n]*)\n([\s\S]*?)```/g)].filter((m) => m[1] === info).map((m) => m[2])
  const [hipBlock, tritonBlock] = [routeBlocks('hip')[0], routeBlocks('triton')[0]]
  assert.deepEqual(fences(hipBlock, 'cpp'), fences(NOTEBOOK, 'hip route=hip rms_norm --preset norm_f32 --entry rms_norm'))
  const kernel = fences(NOTEBOOK, 'python route=triton').filter((code) => code.startsWith('@triton.jit'))
  assert.equal(kernel.length, 1)
  assert.deepEqual(fences(tritonBlock, 'python'), kernel)
})

test('关卡上线了（draft 或 ready）；三颗星：两版都对，联合版本贴近屋顶，前向快出噪声带', () => {
  const stage = stageById('trial-boss')
  assert.ok(isPublished(stage))
  assert.equal(stage.kind, 'boss')
  const [s1, s2, s3] = stage.lab.stars
  assert.deepEqual(s1.rule, { checksAll: true })
  assert.deepEqual(s2.rule, { ratio: ['copy_ms', 'median_ms'], gte: 0.8 })
  assert.deepEqual(s3.rule, { ratio: ['forward_gain', 'forward_noise'], gte: 1 })
})

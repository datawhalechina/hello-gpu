import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import {
  HERE, KINDS, MEASURED, STAGE_ID, bytesOf, kindText, lineOf, lineSummaries, nextEvent, previousEvent, registersOf, rowsAt,
  sampleOf, tokensOf, walkLoads,
} from '../../docs/trial/read-isa/isa.ts'

/**
 * 3-2 读懂 ISA：对照视图和「等数据」用的样例、走法和操作数分类（06 第 7 节；星级规则在 outline.json 的 lab.stars，
 * 求值器的样例在 docs/course/lab-rules.fixtures.json）。样例由 scripts/course/isa-samples.py 在参考机器上生成：
 * 「正文说的……」几条查的是页面上写死的说法在样例里还成立，样例换了、说法不成立时，改正文。
 */

const ROUTES = ['hip', 'triton']
const WHICH = ['add', 'loop']
const ALL = ROUTES.flatMap((route) => WHICH.map((which) => ({ route, which, sample: sampleOf(route, which) })))

/** Notebook 源文件里这条路线、含有 marker 的代码块（同 isa-samples.py 的取法）。 */
function notebookCell(route, marker) {
  const text = readFileSync(new URL('../../notebooks/src/trial/read-isa.md', import.meta.url), 'utf8')
  for (const m of text.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '').split('\n')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的代码块`)
}

const rowsOn = (sample, text) => rowsAt(sample, lineOf(sample, text)).map((i) => sample.rows[i])
const ops = (rows) => rows.map((r) => r.op)
const row = (op, { reads = 0, keep = null, kind = '标量运算', line = 1 } = {}) => ({ line, kind, op, text: op, reads, keep })

// ── 样例本身 ──────────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差：Notebook 改了 kernel，就要重新生成 samples.json', () => {
  const markers = {
    'hip/add': '__global__ void vector_add(', 'hip/loop': '__global__ void add_loop(',
    'triton/add': 'def add_kernel(', 'triton/loop': 'def add_loop_kernel(',
  }
  for (const { route, which, sample } of ALL) {
    assert.deepEqual(sample.source, notebookCell(route, markers[`${route}/${which}`]), `${route} ${which}`)
  }
})

test('每条指令的行号都指向源码里的一行（或 0），类别都是 hg.isa 的八类之一', () => {
  for (const { route, which, sample } of ALL) {
    assert.ok(sample.rows.length > 0, `${route} ${which} 没有指令`)
    for (const r of sample.rows) {
      assert.ok(r.line >= 0 && r.line <= sample.source.length, `${route} ${which}：${r.text} 的行号 ${r.line}`)
      assert.ok(KINDS.includes(r.kind), `${r.text} 的类别 ${r.kind}`)
      assert.ok(r.text.startsWith(r.op), r.text)
    }
    // 按行列出来的条数加起来，就是全部指令（没记在哪一行上的另算）
    const counted = lineSummaries(sample).reduce((sum, l) => sum + l.count, 0)
    assert.equal(counted + rowsAt(sample, 0).length, sample.rows.length)
  }
})

test('页面上走一遍数出的同时在路上的读，和 hg.isa 算的一样（样例里存着 hg.isa 的结果）', () => {
  for (const { route, which, sample } of ALL) {
    assert.equal(walkLoads(sample.rows).best.bytes, sample.inflight, `${route} ${which}`)
  }
})

// ── 等数据：走法 ──────────────────────────────────────────────────────────

test('等待只留最后发的 N 条：先发的先回来，回来的是哪几条写得清楚', () => {
  const rows = [
    row('global_load_b32', { reads: 4 }), row('global_load_b32', { reads: 4 }), row('global_load_b128', { reads: 16 }),
    row('s_wait_loadcnt', { keep: 1 }), row('v_add_f32'), row('s_wait_loadcnt', { keep: 0 }),
  ]
  const { steps, best } = walkLoads(rows)
  assert.deepEqual(steps[2].queue.map((p) => p.at), [0, 1, 2])
  assert.equal(bytesOf(steps[2].queue), 24)
  assert.deepEqual(steps[3].wait, { keep: 1, landed: [0, 1] })
  assert.deepEqual(steps[3].queue.map((p) => p.at), [2], '还在路上的是最后发的那一条')
  assert.deepEqual(steps[4].queue, steps[3].queue, '运算不改在路上的读')
  assert.deepEqual(steps[5].wait, { keep: 0, landed: [2] })
  assert.deepEqual(steps[5].queue, [])
  assert.deepEqual(best, { bytes: 24, loads: 3, at: 2 })
})

test('在路上的读本来就不多时，等待什么也不用等；写不算读', () => {
  const rows = [row('buffer_load_b32', { reads: 4 }), row('s_wait_loadcnt', { keep: 3 }), row('global_store_b32', { kind: '向量访存' })]
  const { steps, best } = walkLoads(rows)
  assert.deepEqual(steps[1].wait, { keep: 3, landed: [] })
  assert.equal(steps[1].queue.length, 1)
  assert.equal(steps[2].issued, false)
  assert.equal(steps[2].queue.length, 1)
  assert.deepEqual(best, { bytes: 4, loads: 1, at: 0 })
})

test('最多的时候记第一次到达的那一条：后面再到一样多不改', () => {
  const rows = [row('global_load_b32', { reads: 4 }), row('s_wait_loadcnt', { keep: 0 }), row('global_load_b32', { reads: 4 })]
  assert.equal(walkLoads(rows).best.at, 0)
})

test('跳到上一条、下一条读或等待：两头没有就是 -1', () => {
  const rows = [row('s_load_b32'), row('global_load_b32', { reads: 4 }), row('v_add_f32'), row('s_wait_loadcnt', { keep: 0 }), row('s_endpgm')]
  assert.equal(nextEvent(rows, -1), 1)
  assert.equal(nextEvent(rows, 1), 3)
  assert.equal(nextEvent(rows, 3), -1)
  assert.equal(previousEvent(rows, 3), 1)
  assert.equal(previousEvent(rows, 1), -1)
  assert.equal(previousEvent(rows, rows.length), 3)
})

// ── 标量和向量：操作数 ────────────────────────────────────────────────────

test('操作数按寄存器分：SGPR、ttmp、exec、vcc 是全组一份，VGPR 是每个 lane 一份，常数单算', () => {
  const pick = (text, cls) => tokensOf(text).filter((t) => t.cls === cls).map((t) => t.text)
  const mad = 'v_mad_co_u64_u32 v[0:1], null, ttmp9, s2, v[0:1]'
  assert.deepEqual(pick(mad, 'op'), ['v_mad_co_u64_u32'])
  assert.deepEqual(pick(mad, 'scalar'), ['ttmp9', 's2'])
  assert.deepEqual(pick(mad, 'vector'), ['v[0:1]', 'v[0:1]'])
  assert.deepEqual(pick('v_cndmask_b32_e32 v16, 0x80000000, v2, vcc_lo', 'const'), ['0x80000000'])
  assert.deepEqual(pick('s_and_not1_b32 exec_lo, exec_lo, s9', 'scalar'), ['exec_lo', 'exec_lo', 's9'])
  assert.deepEqual(pick('buffer_load_b128 v[0:3], v16, s[8:11], null offen', 'scalar'), ['s[8:11]'])
  // VOPD 一条装两个运算，「::」后面是第二个助记符
  assert.deepEqual(pick('v_dual_add_f32 v0, v0, v8 :: v_dual_add_f32 v1, v1, v9', 'op'), ['v_dual_add_f32', 'v_dual_add_f32'])
  // 修饰符里带着 vcc、偏移带着数字的，不算寄存器、也不算常数；跳转的目标是标签
  assert.deepEqual(tokensOf('s_wait_alu depctr_va_vcc(0)').filter((t) => t.cls === 'scalar'), [])
  assert.deepEqual(pick('global_load_b128 v[0:3], v[8:9], off offset:2048', 'const'), [])
  assert.deepEqual(pick('s_cbranch_execz .LBB0_2', 'label'), ['.LBB0_2'])
  // 拆开再拼回去，一个字也不少
  for (const { sample } of ALL) for (const r of sample.rows) assert.equal(tokensOf(r.text).map((t) => t.text).join(''), r.text)
})

test('一行用到的寄存器按第一次出现的顺序列，不重复', () => {
  const rows = [row('v_mad_co_u64_u32 v[0:1], null, ttmp9, s2, v[0:1]'), row('v_cmpx_gt_i32_e64 s3, v0')]
  rows.forEach((r) => { r.text = r.op })
  assert.deepEqual(registersOf(rows), { scalar: ['ttmp9', 's2', 's3'], vector: ['v[0:1]', 'v0'] })
})

test('lineOf 找不到这段文字就报错：页面不会指着不存在的行', () => {
  assert.equal(lineOf(sampleOf('hip', 'add'), 'if (i < n)'), 3)
  assert.throws(() => lineOf(sampleOf('hip', 'add'), 'tl.load'), /没有哪一行/)
})

// ── 正文说的，在样例里成立 ────────────────────────────────────────────────

test('正文说的 HIP vector add：算下标是一条 v_mad（ttmp9 × s2 + v0），组大小从 0x2c 读进来只留低 16 位', () => {
  const index = rowsOn(sampleOf('hip', 'add'), 'int i =')
  assert.ok(index.some((r) => r.op === 'v_mad_co_u64_u32' && /ttmp9, s2, v\[0:1\]/.test(r.text)))
  assert.ok(index.some((r) => r.text === 's_load_b32 s2, s[0:1], 0x2c'))
  assert.ok(index.some((r) => r.op === 's_and_b32' && r.text.endsWith('0xffff')))
  // 探索一的最后一段：a[i]、b[i] 的地址记在了算 i 的第 2 行
  assert.ok(index.some((r) => /^v_add_co_u32 v\d+, vcc_lo, s4, /.test(r.text)), 'a 的地址不在第 2 行了')
})

test('正文说的 HIP vector add：if 那一行是 v_cmpx、s_cbranch_execz、两条 global_load_b32、等、加、写', () => {
  const line = ops(rowsOn(sampleOf('hip', 'add'), 'if (i < n)'))
  assert.ok(line.some((op) => op.startsWith('v_cmpx_gt_i32')))
  for (const op of ['s_cbranch_execz', 's_wait_loadcnt', 'global_store_b32']) assert.ok(line.includes(op), op)
  assert.ok(line.some((op) => op.startsWith('v_add_f32')))
  assert.equal(line.filter((op) => op === 'global_load_b32').length, 2)
})

test('正文说的 Triton vector add：x = tl.load 在四步里是 tt.load、amdg.buffer_load（sizePerThread = [4]）、<4 x float> 的 buffer 读、两条 buffer_load_b128', () => {
  const sample = sampleOf('triton', 'add')
  const at = lineOf(sample, 'x = tl.load')
  const stages = sample.stages[String(at)]
  assert.ok(stages.ttir.some((op) => op.includes('tt.load') && op.includes('tensor<1024x')))
  assert.ok(stages.ttgir.some((op) => op.includes('amdg.buffer_load') && op.includes('#blocked')))
  assert.match(stages.layouts.blocked, /sizePerThread = \[4\]/)
  assert.ok(stages.llir.some((op) => /<4 x float> @llvm\.amdgcn\.raw\.ptr\.buffer\.load/.test(op)))
  const line = rowsOn(sample, 'x = tl.load')
  assert.equal(line.filter((r) => r.op === 'buffer_load_b128').length, 2)
  assert.ok(line.some((r) => r.op.startsWith('v_cndmask_b32') && r.text.includes('0x80000000')), '越界的 lane 换成 0x80000000 的偏移')
})

test('正文说的 Triton vector add：算下标的几条、mask 写进 vcc、四条读一起在路上、s_wait_loadcnt 0x1', () => {
  const sample = sampleOf('triton', 'add')
  const index = rowsOn(sample, 'offsets =').map((r) => r.text)
  for (const text of ['v_and_b32_e32 v0, 31, v0', 's_bfe_u32 s2, ttmp8, 0x50019']) assert.ok(index.includes(text), text)
  assert.ok(index.some((t) => /^s_lshl_b32 s\d+, ttmp9, 10$/.test(t)))
  assert.ok(index.some((t) => t.startsWith('v_and_or_b32')) && index.some((t) => t.startsWith('v_lshl_or_b32')))
  assert.ok(rowsOn(sample, 'mask =').some((r) => r.op.startsWith('v_cmp_gt_i32') && r.text.includes('vcc_lo')))
  assert.ok(!sample.rows.some((r) => r.text.includes('exec')), 'buffer 指令的读写不改 exec')
  const { best } = walkLoads(sample.rows)
  assert.deepEqual([best.bytes, best.loads], [64, 4])
  assert.ok(sample.rows.some((r) => r.op === 's_wait_loadcnt' && r.keep === 1))
  // 探索三：s_wait_loadcnt 0x1 回来的是 x 的两条和 y 的第一条
  const walk = walkLoads(sample.rows)
  const partial = walk.steps.find((s) => s.wait?.keep === 1)
  const lines = partial.wait.landed.map((at) => sample.rows[at].line)
  assert.deepEqual(lines, [lineOf(sample, 'x = tl.load'), lineOf(sample, 'x = tl.load'), lineOf(sample, 'y = tl.load')])
})

test('正文说的 HIP vector add：从头到尾两条 global_load_b32 一起在路上，8 字节', () => {
  const sample = sampleOf('hip', 'add')
  assert.deepEqual(sample.rows.filter((r) => r.reads > 0).map((r) => r.op), ['global_load_b32', 'global_load_b32'])
  const { best } = walkLoads(sample.rows)
  assert.deepEqual([best.bytes, best.loads], [8, 2])
})

test('正文说的 add_loop：两条路线一圈都是两条 4 字节的读，一起等；HIP 靠 exec 关 lane 退出循环，Triton 用 SCC 跳', () => {
  for (const route of ROUTES) {
    const { best } = walkLoads(sampleOf(route, 'loop').rows)
    assert.deepEqual([best.bytes, best.loads], [8, 2], route)
  }
  const hip = ops(sampleOf('hip', 'loop').rows)
  for (const op of ['v_cmp_le_i32_e32', 's_or_b32', 's_and_not1_b32', 's_cbranch_execnz']) assert.ok(hip.includes(op), op)
  const triton = ops(sampleOf('triton', 'loop').rows)
  for (const op of ['s_add_co_i32', 's_cmp_lt_i32', 's_cbranch_scc1']) assert.ok(triton.includes(op), op)
})

test('正文的类别说明和 hg.isa 打印的「其中」一列同一个写法', () => {
  const rows = [row('s_add_u32'), row('v_add_f32', { kind: '向量运算' }), row('v_mul_f32', { kind: '向量运算' })]
  assert.equal(kindText(rows), '标量运算 1、向量运算 2')
})

// ── 实测：2-6 的参考记录 ──────────────────────────────────────────────────

test('探索三引用的耗时，和档案条目里的输出逐个对得上（扫配置的表写着 n = 2²⁶）', () => {
  const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))
  /** 条目里代码含有 code 的单元，输出里以 config 开头的那一行，第一个耗时（ms）是 ms。 */
  const check = (entry, code, { config, ms }) => {
    const lines = archive(entry).cells
      .filter((c) => c.code.includes(code))
      .flatMap((c) => (c.outputs ?? []).flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : [])))
    const hit = lines.find((l) => l.startsWith(`${config} `) && l.split(/\s+/).includes(String(ms)))
    assert.ok(hit, `${entry} 里找不到 ${config} 的 ${ms} ms`)
    const sweeps = lines.filter((l) => l.startsWith('扫 '))
    assert.ok(sweeps.every((l) => l.includes(`n = ${2 ** 26}`)), `${entry} 的 ${code} 不是 n = 2²⁶`)
  }
  check(MEASURED.hip.entry, 'one = hg.sweep(', MEASURED.hip.loop)
  check(MEASURED.hip.entry, 'add_pair(x, y', MEASURED.hip.pair)
  check(MEASURED.hip.entry, 'result = hg.compare(', MEASURED.hip.full)
  check(MEASURED.triton.entry, 'once = hg.sweep(', MEASURED.triton.small)
  check(MEASURED.triton.entry, 'once = hg.sweep(', MEASURED.triton.large)
  check(MEASURED.triton.entry, 'result = hg.compare(', MEASURED.triton.full)
})

test('这一关参考记录里的耗时和在路上的读，和档案条目里打印的逐个对得上（n = 2²⁴）', () => {
  const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))
  const lines = (entry, code) => archive(entry).cells
    .filter((c) => c.code.startsWith(code))
    .flatMap((c) => (c.outputs ?? []).flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : [])))
  const row = (found, name, ms) => assert.ok(found.some((l) => l.startsWith(`${name} `) && l.split(/\s+/)[1] === String(ms)), `${name} ${ms}`)
  for (const [route, check] of [['hip', 'base, mine = hg.isa('], ['triton', 'base = hg.isa(']]) {
    const { entry, waits, challenge } = HERE[route]
    const wait = lines(entry, 'waits = hg.compare(')
    row(wait, 'full', waits.full)
    row(wait, 'few', waits.few)
    const accept = lines(entry, check)
    row(accept, 'base', challenge.base)
    row(accept, 'mine', challenge.mine)
    const inflight = accept.filter((l) => l.includes('同时在路上的读')).map((l) => Number(/最多 (\d+) 字节/.exec(l)[1]))
    assert.deepEqual(inflight, [challenge.baseInflight, challenge.inflight], `${entry} 的在路上的读`)
  }
})

test('这一关在大纲里是分路线的真卡关卡，三条星级规则都在', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.equal(stage.gpu, true)
  assert.equal(stage.lab.stars.length, 3)
})

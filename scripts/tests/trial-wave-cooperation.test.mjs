import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import {
  BIG, EXCHANGES, HERE, HIP_SAMPLES, LANES, LDS_VS_WAVE, REDUCE_METHODS, ROW, SCAN_ADDS, SCAN_ROW, SMALL, SOURCES, STAGE_ID,
  TOTAL, TRITON_SAMPLES, TableError, VALUES, cumsum, exchangeSources, lineOps, mibOf, parseRoundsTable, reduceMethod,
  scanPlan, sourceCounts, speedText, stepCounts,
} from '../../docs/trial/wave-cooperation/waves.ts'

/**
 * 3-6 wave 内协作：每种换法谁拿到谁的数、归约和前缀和的步进模型、贴进来的 hg.rounds 表、编译样例和实测数据的取法
 * （06 第 7 节；星级规则在 outline.json 的 lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。换法的规则逐个核对
 * Notebook 正文写的结果和 notebooks/common/tests/test_waves.py 在 Triton 解释器里跑出的结果。样例由
 * scripts/course/wave-samples.py 在参考机器上生成：「正文说的……」几条查的是页面上写的说法在样例里还成立，样例换了、说法
 * 不成立时，改正文。这一关参考记录里的数（HERE）逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

const NOTEBOOK = readFileSync(new URL('../../notebooks/src/trial/wave-cooperation.md', import.meta.url), 'utf8')
const PAGE = readFileSync(new URL('../../docs/trial/wave-cooperation/index.md', import.meta.url), 'utf8')
const GLOSSARY = JSON.parse(readFileSync(new URL('../../docs/course/glossary.json', import.meta.url), 'utf8'))

/** Notebook 源文件里 lang、这条路线、含有 marker 的代码块（同 wave-samples.py 的取法）。 */
function notebookCell(lang, route, marker) {
  for (const m of NOTEBOOK.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[1] === lang && m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的 ${lang} 代码块`)
}

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))
const lanes = Array.from({ length: LANES }, (_, lane) => lane)
const byId = (route, id) => EXCHANGES[route].find((e) => e.id === id)
const atNotebook = (exchange) => exchangeSources(exchange, exchange.k?.notebook ?? 0)

/** hello_gpu 的 hg.rounds 原样打印的表（耗时是编的，只为格式；用 notebooks/common/src 里的 _print_rounds 生成）。 */
const PRINTED = {
  hipReduce: '           中位数 ms 比上一轮快 比第一轮快\nLDS 树         1.234          —          —\n__shfl_xor    0.5678      2.17×      2.17×\nDPP           0.3125      1.82×      3.95×\n',
  tritonReduce: '          中位数 ms 比上一轮快 比第一轮快\n1 个 wave      0.25          —          —\n2 个 wave       0.3      0.83×      0.83×\n4 个 wave      0.41      0.73×      0.61×\n8 个 wave      0.62      0.66×      0.40×\n',
  hipScanFailed: '             中位数 ms 比上一轮快 比第一轮快\ntorch.cumsum     0.051          —          —\n__shfl_up       0.0432      1.18×      1.18×\nDPP                  —          —          —\n  ✗ DPP：算错了：第 3 行和参考答案差 4；没计时\n',
}

// ── 谁拿到谁的数 ────────────────────────────────────────────────────────────

test('HIP 版七种换法拿到的和 Notebook 正文写的一样：DPP row_shr:1 的 lane 0、16 没拿到，permlanex16 全从另一行拿', () => {
  assert.deepEqual(atNotebook(byId('hip', 'shfl_xor')), lanes.map((l) => l ^ 1))
  const up = atNotebook(byId('hip', 'shfl_up'))
  assert.equal(up[0], 0) // lane 0 往前没有，拿自己的
  assert.equal(up[ROW], ROW - 1) // __shfl_up 跨行：lane 16 拿到 lane 15 的
  assert.deepEqual(atNotebook(byId('hip', 'shfl')), lanes.map(() => 0))
  const shr = atNotebook(byId('hip', 'row_shr'))
  assert.deepEqual(lanes.filter((l) => shr[l] < 0), [0, ROW])
  assert.equal(sourceCounts(shr).other, 0) // DPP 不跨行
  assert.deepEqual(atNotebook(byId('hip', 'row_xmask')), atNotebook(byId('hip', 'shfl_xor'))) // row_xmask:1 和 __shfl_xor(v, 1) 一样
  assert.equal(sourceCounts(atNotebook(byId('hip', 'permlanex16'))).other, LANES)
  assert.deepEqual(atNotebook(byId('hip', 'readlane')), lanes.map(() => 15))
})

test('DPP 换 k 也不跨行：row_shr:k 每一行前 k 个 lane 取不到，row_xmask:k 取的都在同一行', () => {
  for (let k = 1; k < ROW; k++) {
    const shr = exchangeSources(byId('hip', 'row_shr'), k)
    assert.deepEqual(lanes.filter((l) => shr[l] < 0), lanes.filter((l) => l % ROW < k), `row_shr:${k}`)
    const xmask = exchangeSources(byId('hip', 'row_xmask'), k)
    assert.ok(xmask.every((s, l) => Math.floor(s / ROW) === Math.floor(l / ROW) && s === (l ^ k)), `row_xmask:${k}`)
  }
})

test('Triton 版四种 tl.gather 拿到的和 test_waves.py 在 Triton 解释器里跑出的一样', () => {
  assert.deepEqual(EXCHANGES.triton.map(atNotebook), [lanes.map((l) => l ^ 1), lanes.map((l) => Math.max(l - 1, 0)),
    lanes.map(() => 0), lanes.map((l) => l ^ 16)])
})

test('每种换法在 Notebook 里的 k 写出来的代码，就是 Notebook 源码里的那一句', () => {
  const hip = notebookCell('hip', 'hip', '__global__ void exchange(')
  for (const e of EXCHANGES.hip) assert.ok(hip.includes(e.code(e.k?.notebook ?? 0)), e.id)
  const triton = notebookCell('python', 'triton', 'def exchange_kernel(')
  for (const e of EXCHANGES.triton) assert.ok(triton.includes(e.code(e.k?.notebook ?? 0)), e.id)
})

test('正文说的探索一：三个 __shfl 是 ds_bpermute、一起等一次，两个 DPP 是 v_mov_b32_dpp；Triton 都取 lane 0 的那种是 v_readlane', () => {
  const kind = { shfl_xor: 'crossbar', shfl_up: 'crossbar', shfl: 'crossbar', row_shr: 'dpp', row_xmask: 'dpp', permlanex16: 'permlane', readlane: 'readlane' }
  for (const e of EXCHANGES.hip) {
    const ops = lineOps(HIP_SAMPLES.exchange, e.marker)
    assert.equal(ops.length, 1, e.id)
    assert.equal(ops[0].class, kind[e.id], e.id)
  }
  assert.deepEqual(['0x111', '0x161'].map((m) => lineOps(HIP_SAMPLES.exchange, m)[0]).map((o) => `${o.op} ${o.control}`),
    ['v_mov_b32_dpp row_shr:1', 'v_mov_b32_dpp row_xmask:1'])
  assert.equal(HIP_SAMPLES.exchange.counts.crossbar, 3)
  assert.equal(HIP_SAMPLES.exchange.counts.wait, 1)
  for (const e of EXCHANGES.triton) {
    const [op] = lineOps(TRITON_SAMPLES.exchange, e.marker)
    assert.equal(op.op, e.id === 'gather_one' ? 'v_readlane_b32' : 'ds_bpermute_b32', e.id)
  }
  assert.equal(TRITON_SAMPLES.exchange.counts.crossbar, 3)
})

// ── 归约 ───────────────────────────────────────────────────────────────────

test('四种归约最后都得到 32 个数的和：LDS 树在 lane 0 和第 0 格，蝶形和 row_xmask 人人都有，row_shr 读进 SGPR', () => {
  assert.equal(TOTAL, VALUES.reduce((a, b) => a + b, 0))
  const last = (id) => reduceMethod(id).steps.at(-1)
  assert.equal(last('lds').lanes[0], TOTAL)
  assert.equal(last('lds').lds[0], TOTAL)
  assert.ok(last('shfl').lanes.every((v) => v === TOTAL))
  assert.ok(last('dpp_xmask').lanes.every((v) => v === TOTAL))
  assert.equal(last('dpp_shr').scalar, TOTAL)
  assert.equal(last('dpp_shr').lanes[LANES - 1], TOTAL)
  // DPP 的几步都不跨行，跨行的只有 permlanex16 那一步
  for (const id of ['dpp_xmask', 'dpp_shr']) {
    for (const step of reduceMethod(id).steps.filter((s) => s.ops.some((o) => o.class === 'dpp'))) {
      assert.ok(step.from.every((f, l) => f < 0 || Math.floor(f / ROW) === Math.floor(l / ROW)), `${id} ${step.title}`)
    }
  }
})

test('步进模型按类别数出的条数，乘上编译器展开的份数，就是样例里 hg.exchanges 数的（先猜三：LDS 树 6 次 barrier）', () => {
  const tree = stepCounts(reduceMethod('lds').steps)
  assert.equal(tree.barrier, 6)
  assert.deepEqual([HIP_SAMPLES.lds_tree.counts.lds, HIP_SAMPLES.lds_tree.counts.barrier], [tree.lds, tree.barrier]) // 外层循环没展开
  const shfl = stepCounts(reduceMethod('shfl').steps)
  const unroll = HIP_SAMPLES.wave_shfl.counts.crossbar / shfl.crossbar
  assert.ok(Number.isInteger(unroll) && unroll > 1)
  const xmask = stepCounts(reduceMethod('dpp_xmask').steps)
  assert.deepEqual([HIP_SAMPLES.wave_dpp.counts.dpp, HIP_SAMPLES.wave_dpp.counts.permlane], [xmask.dpp * unroll, xmask.permlane * unroll])
  const shr = stepCounts(reduceMethod('dpp_shr').steps)
  const one = TRITON_SAMPLES.sums_1.counts
  assert.deepEqual([one.dpp / shr.dpp, one.permlane / shr.permlane, one.readlane / shr.readlane], [unroll, unroll, unroll])
  for (const s of [HIP_SAMPLES.wave_shfl, HIP_SAMPLES.wave_dpp, TRITON_SAMPLES.sums_1]) {
    assert.equal(s.counts.lds + s.counts.barrier, 0, s.name) // wave 内的几种不碰 LDS
  }
  // row_shr 的 DPP 控制写法和 Triton 编出来的一样
  const controls = new Set(TRITON_SAMPLES.sums_1.lines.flatMap((l) => l.ops.filter((o) => o.class === 'dpp').map((o) => o.control)))
  assert.deepEqual([...controls].sort(), ['row_shr:1', 'row_shr:2', 'row_shr:4', 'row_shr:8'])
})

test('正文说的 Triton 探索二：派 2 个 wave 以上多了读写 LDS 和 barrier，几个 wave 的和用 row_xmask 合', () => {
  for (const [key, xmasks] of [['sums_2', ['row_xmask:1']], ['sums_4', ['row_xmask:1', 'row_xmask:2']], ['sums_8', ['row_xmask:1', 'row_xmask:2', 'row_xmask:4']]]) {
    const s = TRITON_SAMPLES[key]
    assert.ok(s.counts.lds > 0 && s.counts.barrier > 0, key)
    const found = new Set(s.lines.flatMap((l) => l.ops.map((o) => o.control)).filter((c) => c.startsWith('row_xmask')))
    assert.deepEqual([...found].sort(), xmasks, key)
  }
})

// ── 前缀和 ─────────────────────────────────────────────────────────────────

test('两种换法、每个 lane 1 个或 4 个数都扫对：和 cumsum 逐个相同', () => {
  for (const method of ['shfl', 'dpp']) {
    for (const perLane of [1, 4]) {
      const plan = scanPlan(method, perLane)
      assert.equal(plan.count, perLane * LANES)
      assert.deepEqual(plan.result, cumsum(plan.values), `${method} ${perLane}`)
    }
  }
})

test('正文说的探索三：__shfl_up 5 条 ds_bpermute，DPP 4 条加 1 条 readlane；每个 lane 4 个数时 6 条（Triton 1 个 wave）', () => {
  const count = (method, perLane) => stepCounts(scanPlan(method, perLane).steps)
  assert.equal(count('shfl', 1).crossbar, HIP_SAMPLES.scan_shfl.counts.crossbar)
  assert.equal(HIP_SAMPLES.scan_shfl.counts.crossbar, 5)
  assert.deepEqual([count('dpp', 1).dpp, count('dpp', 1).readlane], [HIP_SAMPLES.scan_dpp.counts.dpp, HIP_SAMPLES.scan_dpp.counts.readlane])
  assert.equal(HIP_SAMPLES.scan_dpp.counts.lds + HIP_SAMPLES.scan_dpp.counts.crossbar, 0)
  assert.equal(count('shfl', 4).crossbar, TRITON_SAMPLES.scan_1.counts.crossbar)
  assert.equal(TRITON_SAMPLES.scan_1.counts.crossbar, 6)
  assert.equal(TRITON_SAMPLES.scan_1.counts.dpp + TRITON_SAMPLES.scan_1.counts.lds, 0) // 扫描往前取不用 DPP
  const four = TRITON_SAMPLES.scan_4.counts
  assert.ok(four.crossbar === 5 && four.lds > 0 && four.barrier > 0)
  // 概念卡：32 个数一共 129 次加法
  assert.equal(SCAN_ADDS, [1, 2, 4, 8, 16].reduce((n, d) => n + LANES - d, 0))
})

test('挑战：HIP 的 naive 6 条 ds_bpermute（扫 5 条、取 lane 31 一条），Triton 的 naive 扫 5 条、tl.sum 用 DPP', () => {
  assert.equal(HIP_SAMPLES.naive.counts.crossbar, 6)
  assert.equal(HIP_SAMPLES.naive.counts.wait, 6)
  const naive = TRITON_SAMPLES.naive.counts
  assert.ok(naive.crossbar === 5 && naive.dpp > 0 && naive.lds === 0)
  assert.equal(SCAN_ROW.hip, 32)
  assert.equal(SCAN_ROW.triton, 128)
  assert.ok(notebookCell('python', 'hip', 'rows = x[: 1 << 20]').includes(`view(-1, ${SCAN_ROW.hip})`))
  assert.ok(notebookCell('python', 'triton', 'rows = x[: 1 << 20]').includes(`view(-1, ${SCAN_ROW.triton})`))
  assert.ok(NOTEBOOK.includes(`torch.randn(${BIG[0]}, ${BIG[1]}, device="cuda"), torch.randn(${SMALL[0]}, ${SMALL[1]}`))
  assert.deepEqual([mibOf(BIG), mibOf(SMALL)], [256, 32])
})

// ── 贴进来的 hg.rounds 表 ──────────────────────────────────────────────────

test('读得懂 hg.rounds 打印的表：名字里有空格也行，没计时的轮是 null', () => {
  assert.deepEqual(parseRoundsTable(PRINTED.hipReduce), [
    { name: 'LDS 树', ms: 1.234 }, { name: '__shfl_xor', ms: 0.5678 }, { name: 'DPP', ms: 0.3125 }])
  assert.deepEqual(parseRoundsTable(PRINTED.tritonReduce).map((r) => r.name), ['1 个 wave', '2 个 wave', '4 个 wave', '8 个 wave'])
  assert.deepEqual(parseRoundsTable(PRINTED.hipScanFailed), [
    { name: 'torch.cumsum', ms: 0.051 }, { name: '__shfl_up', ms: 0.0432 }, { name: 'DPP', ms: null }])
})

test('读不了时说现象、原因和怎么改：没有表头、格子被改坏、一轮也没计时', () => {
  assert.throws(() => parseRoundsTable('LDS 树 1.2'), (e) => e instanceof TableError && e.message.includes('表头'))
  assert.throws(() => parseRoundsTable(PRINTED.hipReduce.replace('0.5678', 'abc')), (e) => e instanceof TableError && e.reason.length > 0)
  const none = '  中位数 ms 比上一轮快 比第一轮快\nDPP  —  —  —\n'
  assert.throws(() => parseRoundsTable(none), (e) => e instanceof TableError && e.fix.length > 0)
})

// ── 实测：2-8 的参考记录 ─────────────────────────────────────────────────────

test('热身的两个耗时和档案条目里 hg.rounds 打印的一样：fixed 和 fixed_lds（练习 3）', () => {
  const cell = archive(LDS_VS_WAVE.entry).cells.find((c) => (c.code ?? '').includes('"fixed_lds"'))
  const text = cell.outputs.find((o) => o.kind === 'text').text
  const rows = parseRoundsTable(text)
  for (const run of [LDS_VS_WAVE.wave, LDS_VS_WAVE.lds]) {
    assert.equal(rows.find((r) => r.name === run.name)?.ms, run.ms, run.name)
    const line = text.split('\n').find((l) => l.startsWith(`${run.name} `))
    assert.ok(line.split(/\s+/).includes(run.gbps.toFixed(1)), run.name)
  }
  // 两行用的是同一个 two_stage、同样的组数，只换了组内合并的那一个 kernel
  assert.ok(cell.code.includes('groups=4 * cus') && cell.code.includes('stage=partial_lds'))
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.rounds、hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).includes(v)))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

test('这一关参考记录里的耗时，和档案条目里 hg.rounds、hg.compare 打印的表逐个对得上', () => {
  const cells = { hip: ['def fresh():', 'rows = x[: 1 << 20]', 'k1 = hg.variant('], triton: ['def summed(', 'rows = x[: 1 << 20]', 'configs = {'] }
  for (const route of ['hip', 'triton']) {
    const { entry, rounds, big, small, ways } = HERE[route]
    const [reduceCode, scanCode, waysCode] = cells[route]
    for (const [kind, code] of [['reduce', reduceCode], ['scan', scanCode]]) {
      const rows = parseRoundsTable(outputLines(entry, code).join('\n'))
      assert.deepEqual(Object.fromEntries(rows.map((r) => [r.name, r.ms])), rounds[kind], `${entry} 的 ${kind}`)
    }
    // 拿证据：第二个以 big = hg.compare 开头的单元（第一个是「一段一段地扫」）；相对 copy 那一列也对得上
    const evidence = outputLines(entry, 'big = hg.compare(', 1)
    for (const table of [big, small]) {
      for (const [name, ms] of Object.entries(table)) hasRow(evidence, name, [String(ms), `${speedText(table.copy, ms)}×`], entry)
    }
    const extra = outputLines(entry, waysCode)
    for (const table of [ways.big, ways.small]) {
      for (const [name, ms] of Object.entries(table)) hasRow(extra, name, [String(ms), `${speedText(table.copy, ms)}×`], `${entry} 的附加单元`)
    }
  }
})

test('正文按参考记录写的说法：DPP 最快、一个 wave 最快；三个方向都做才三颗星，只派 8 个 wave 时大矩阵够、小矩阵不够', () => {
  const vs = (table, name) => table.copy / table[name]
  const { hip, triton } = HERE
  const reduce = hip.rounds.reduce
  assert.ok(reduce['LDS 树'] > reduce.__shfl_xor && reduce.__shfl_xor > reduce.DPP)
  assert.ok(hip.rounds.scan['torch.cumsum'] > hip.rounds.scan.__shfl_up && hip.rounds.scan.__shfl_up > hip.rounds.scan.DPP)
  const waves = Object.values(triton.rounds.reduce)
  assert.ok(waves.every((ms, i) => i === 0 || ms > waves[i - 1]), 'Triton 派得越多越慢')
  assert.ok(triton.rounds.scan['1 个 wave'] < triton.rounds.scan['4 个 wave'] && triton.rounds.scan['4 个 wave'] < triton.rounds.scan['torch.cumsum'])
  for (const { big, small } of [hip, triton]) assert.ok(vs(big, 'mine') >= 0.8 && vs(small, 'mine') >= 0.7)
  for (const name of ['naive', 'DPP', 'DPP · 4 个数']) assert.ok(vs(hip.ways.big, name) < 0.8, name)
  assert.ok(vs(hip.ways.big, 'DPP · 8 个 wave') >= 0.8 && vs(hip.ways.small, 'DPP · 8 个 wave') < 0.7)
  assert.ok(vs(hip.ways.big, 'DPP · 4 个数 · 8 个 wave') >= 0.8 && vs(hip.ways.small, 'DPP · 4 个数 · 8 个 wave') >= 0.7)
  for (const name of ['BLOCK=32，1 个 wave', 'BLOCK=128，1 个 wave']) assert.ok(vs(triton.ways.big, name) < 0.8, name)
  assert.ok(vs(triton.ways.big, 'BLOCK=256，8 个 wave') >= 0.8 && vs(triton.ways.small, 'BLOCK=256，8 个 wave') < 0.7)
  for (const name of ['BLOCK=1024，4 个 wave', 'BLOCK=1024，8 个 wave', 'BLOCK=4096，8 个 wave']) {
    assert.ok(vs(triton.ways.big, name) >= 0.8 && vs(triton.ways.small, name) >= 0.7, name)
  }
})

// ── 样例、大纲和术语 ────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差：Notebook 改了这几个 kernel，就要重新生成 samples.json', () => {
  for (const [entry, lines] of Object.entries(SOURCES.hip)) {
    assert.deepEqual(lines, notebookCell('hip', 'hip', `__global__ void ${entry}(`).split('\n'), entry)
  }
  for (const [i, marker] of ['def exchange_kernel(', 'def add(', 'def scan_kernel(', 'def rows_kernel('].entries()) {
    assert.deepEqual(SOURCES.triton[i], notebookCell('python', 'triton', marker).split('\n'), marker)
  }
})

test('这一关在大纲里是分路线的真卡关卡，已经上线；三个新术语首次出现在这一关，页面上都有概念卡', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  assert.equal(stage.lab.stars.length, 3)
  for (const term of ['cross-lane', 'dpp', 'scan']) {
    assert.equal(GLOSSARY[term].links[0], STAGE_ID, term)
    assert.ok(PAGE.includes(`<ConceptCard term="${term}"`), term)
  }
  assert.deepEqual(REDUCE_METHODS.map((m) => m.id), ['lds', 'shfl', 'dpp_xmask', 'dpp_shr'])
})

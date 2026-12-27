import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import { dSlot, gpuopenSlot } from '../../docs/trial/gemm-matrix-cores/matrix.ts'
import {
  BLOCKS, HANDS_ON, HERE, HIP_LINES, HIP_ROWS, HIP_STORES, LONG, ONLINE, ONLINE_D, ONLINE_KEYS, SOURCES, STAGE_ID, STEP_KINDS,
  TILE, TRITON_LAYOUT, TRITON_LINES, TRITON_ROWS, TRITON_TILES, TableError, attentionFlops, benchLines, exchanges, g4,
  keyBytes, kvPasses, leastBytes, matrixBytes, naiveOps, opCount, opsStarting, parsePastedTable, queryBytes, readMsOf,
  scoreSlot, speedText, totalBytes, trafficBytes, trafficOf, walkOnline, weightSlot,
} from '../../docs/trial/attention/attention.ts'
import { textOf } from './textOf.mjs'

/**
 * 3-9 Attention：在线 softmax 的推进器和 hg.online 逐块一致（数据、step、判对的话），中间矩阵的账同 hg.traffic，S 的一块
 * 在 lane 上的排法（两次 WMMA 原地接上），Notebook 里 hg.rounds 的名字和读者贴进来的表，编译样例和实测数据的取法和「正文
 * 说的……」（06 第 7 节；星级规则在 outline.json 的 lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。样例由
 * scripts/course/attention-samples.py 在参考机器上生成：「正文说的……」几条查的是页面上写的说法在样例里还成立，样例换了、
 * 说法不成立时，改正文。这一关参考记录里的数（HERE）逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

const NOTEBOOK = readFileSync(new URL('../../notebooks/src/trial/attention.md', import.meta.url), 'utf8')
const PAGE = readFileSync(new URL('../../docs/trial/attention/index.md', import.meta.url), 'utf8')
const GLOSSARY = JSON.parse(readFileSync(new URL('../../docs/course/glossary.json', import.meta.url), 'utf8'))
const ATTENTION_PY = readFileSync(new URL('../../notebooks/common/src/hello_gpu/attention.py', import.meta.url), 'utf8')

/** Notebook 源文件里 lang、这条路线（null：两版共用）、含有 marker 的代码块（同 attention-samples.py 的取法）。 */
function notebookCell(lang, route, marker) {
  for (const m of NOTEBOOK.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    const shared = !m[2].includes('route=')
    if (m[1] === lang && (route === null ? shared : m[2].includes(`route=${route}`)) && m[3].includes(marker)) {
      return m[3].replace(/\n$/, '')
    }
  }
  throw new Error(`Notebook 里没有 ${route ?? '共用'} 的、含有「${marker}」的 ${lang} 代码块`)
}

const close = (a, b, rel = 1e-12) => Math.abs(a - b) <= rel * Math.max(1e-300, Math.abs(b))

// ── 探索一：在线 softmax ─────────────────────────────────────────────────

test('推进器的数据和 step 就是 Notebook 动手第一段的（样例里记着生成它们的那几行）', () => {
  assert.equal(ONLINE.sources.step.join('\n'), notebookCell('python', null, 'def step('))
  const data = notebookCell('python', null, 'walk = hg.online(').split('\n').filter((line) => !line.startsWith('walk = '))
  assert.deepEqual(ONLINE.sources.data, data)
  assert.match(NOTEBOOK, /torch\.manual_seed\(0\)/)
  assert.equal(ONLINE.q.length, 8)
  assert.equal(ONLINE.k.length, 16)
  assert.ok(ONLINE.k.every((row) => row.length === 8) && ONLINE.v.every((row) => row.length === 8))
  assert.deepEqual([ONLINE_D, ONLINE_KEYS], [8, 16])
  // 第三行的 step 和推进器的「照 Notebook 写」是同一行
  assert.ok(ONLINE.sources.step.at(-1).trim() === STEP_KINDS[0].line)
})

test('每种块的大小，每块读完的 m、α、l、acc 都和 hg.online 打印的表一样；读完的 O 也一样', () => {
  for (const block of BLOCKS) {
    const walk = walkOnline(block)
    const sample = ONLINE.walks[String(block)]
    assert.equal(walk.rows.length, sample.rows.length, `block ${block}`)
    walk.rows.forEach((row, i) => {
      const want = sample.rows[i]
      assert.equal(row.keys, want.keys)
      assert.ok(close(row.blockMax, want.block_max) && close(row.after.m, want.m) && close(row.after.l, want.l), `block ${block} 第 ${i + 1} 块`)
      assert.equal(row.alpha === null, want.alpha === null)
      if (want.alpha !== null) assert.ok(want.alpha === 0 ? row.alpha === 0 : close(row.alpha, want.alpha))
      want.acc.forEach((x, d) => assert.ok(close(row.after.acc[d], x, 1e-11), `block ${block} 第 ${i + 1} 块 acc[${d}]`))
      assert.equal(row.problem === null, want.ok)
    })
    sample.out.forEach((x, d) => assert.ok(Math.abs(walk.out[d] - x) < 1e-14, `block ${block} O[${d}]`))
    assert.equal(walk.problem, null)
    assert.ok(walk.error < 1e-14)
  }
})

test('正文说的探索一：key 越往后分数越大，一块 4 个时每读一块 m 都变大、α 小于 1；第一块 α = 0', () => {
  const walk = walkOnline(4)
  assert.equal(walk.rows[0].alpha, 0)
  for (const row of walk.rows.slice(1)) {
    assert.ok(row.after.m > row.before.m)
    assert.ok(row.alpha > 0 && row.alpha < 1)
  }
})

test('step 忘了给 acc 或 l 乘 α：第 2 块读完就不对，话和 hg.online 一字不差；照 Notebook 写的哪一块都对', () => {
  for (const kind of ['acc', 'l']) {
    const want = ONLINE.bugs[kind]
    const walk = walkOnline(want.block, kind)
    assert.equal(textOf(walk.problem), want.problem, kind)
    assert.ok(walk.rows[0].problem === null && walk.rows[1].problem !== null, kind)
    assert.deepEqual(walk.rows.map((r) => r.problem === null), want.rows.map((r) => r.ok), kind)
  }
  assert.match(ONLINE.bugs.acc.problem, /^第 2 块读完，acc\[0\]/)
  assert.match(ONLINE.bugs.l.problem, /^第 2 块读完，l 是/)
  // 只有一块时没有「旧的」可换，忘了乘 α 也看不出来
  assert.equal(walkOnline(16, 'acc').problem, null)
})

test('数字写法同 hg.online 的 _number（Python 的 .4g）', () => {
  assert.deepEqual([0.15507584723249687, 16.897, 4.0894, -0.32432, 1, 0, 0.00001234, 123456].map(g4),
    ['0.1551', '16.9', '4.089', '-0.3243', '1', '0', '1.234e-05', '1.235e+05'])
  assert.equal(g4(-Infinity), '-∞')
})

// ── 探索二：中间矩阵 ─────────────────────────────────────────────────────

test('naive 的账同 hg.traffic（test_attention.py）：四个算子，中间结果读写 6 次 N × L，最少要搬是 Q、K、V、O 各一遍', () => {
  const shape = { heads: 2, N: 48, L: 80, d: 64 }
  const ops = naiveOps(shape)
  assert.deepEqual(ops.map((o) => o.op), ['aten::bmm', 'aten::div', 'aten::_softmax', 'aten::bmm'])
  const matrix = shape.heads * shape.N * shape.L * 2
  assert.equal(ops.reduce((t, o) => t + o.read_temp + o.write_temp, 0), 6 * matrix)
  assert.equal(leastBytes(shape), 2 * shape.heads * shape.N * shape.d * 2 + 2 * shape.heads * shape.L * shape.d * 2)
  assert.equal(totalBytes(ops), leastBytes(shape) + 6 * matrix)
  const account = trafficOf(shape)
  assert.equal(account.fusedBytes, leastBytes(shape))
  assert.equal(account.tempBytes, 6 * matrix)
})

test('正文说的探索二和挑战：尺寸同 Notebook，Q 约 8.4 MB、S 约 537 MB，长序列的 S 约 1.07 GB、约 137 GFLOP', () => {
  assert.match(NOTEBOOK, /torch\.randn\(1, 16, 4096, 64, device="cuda", dtype=torch\.float16\)/)
  assert.match(NOTEBOOK, /torch\.randn\(1, 8, 8192, 64, device="cuda", dtype=torch\.float16\)/)
  assert.deepEqual(HANDS_ON, { heads: 16, N: 4096, L: 4096, d: 64 })
  assert.deepEqual(LONG, { heads: 8, N: 8192, L: 8192, d: 64 })
  assert.equal(trafficBytes(queryBytes(HANDS_ON)), '8.39 MB')
  assert.equal(trafficBytes(matrixBytes(HANDS_ON)), '537 MB')
  assert.equal(trafficBytes(matrixBytes(LONG)), '1.07 GB')
  assert.equal(Math.round(attentionFlops(LONG) / 1e9), 137)
  assert.match(NOTEBOOK, /flops = 4 \* 8 \* 8192\*\*2 \* 64/)
  // 融合以后瓶颈换成了算：推算的下限里，naive 搬数据的时间比融合的两次矩阵乘长得多
  const a = trafficOf(HANDS_ON)
  assert.ok(a.naiveMs > 5 * a.computeMs && a.computeMs > a.fusedReadMs)
  // N 翻一倍：中间矩阵大 4 倍，最少要搬的大 2 倍（MiddleMatrix 的读数）
  const twice = { ...HANDS_ON, N: 8192, L: 8192 }
  assert.equal(matrixBytes(twice) / matrixBytes(HANDS_ON), 4)
  assert.equal(leastBytes(twice) / leastBytes(HANDS_ON), 2)
  assert.equal(keyBytes(HANDS_ON) * 2 / HANDS_ON.heads, 2 ** 20)
})

// ── 探索三：S 的一块放在哪 ───────────────────────────────────────────────

test('S 的一块：每个 lane 的每个 VGPR 正好一个分数，第 i 个 query 的 16 个分数只在 lane i 和 i + 16', () => {
  const seen = new Set()
  for (let q = 0; q < TILE; q++) {
    const lanes = new Set()
    for (let k = 0; k < TILE; k++) {
      const s = scoreSlot(q, k)
      seen.add(`${s.lane}/${s.vgpr}`)
      lanes.add(s.lane)
      assert.deepEqual(s, { lane: q + 16 * Math.floor(k / 8), vgpr: k % 8 })
    }
    assert.deepEqual([...lanes].sort((a, b) => a - b), [q, q + 16])
  }
  assert.equal(seen.size, 32 * 8)
})

test('两次 WMMA 原地接上：Sᵀ = K·Qᵀ 的 D 片段，换成 FP16 就是 Oᵀ = Vᵀ·Pᵀ 的 B 片段（同一个 lane、同一个位置）', () => {
  // D = Sᵀ：第 key 行、第 query 列（3-8 的 dSlot）；B = Pᵀ：K 是 key、列是 query（GPUOpen 的写法，3-8 的 gpuopenSlot）
  for (let lane = 0; lane < 32; lane++) {
    for (let e = 0; e < 8; e++) {
      const key = 8 * Math.floor(lane / 16) + e
      const query = lane % 16
      assert.deepEqual(dSlot(key, query), { lane, vgpr: e })
      const b = gpuopenSlot(query, key)
      assert.equal(b.lane, lane)
      assert.equal(2 * b.vgpr + b.half, e) // 第 e 个 FP32 换成第 e 个 FP16
      assert.deepEqual(weightSlot(query, key), b)
    }
  }
})

// ── 编译样例 ─────────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差', () => {
  for (const entry of ['row', 'tile16', 'mine']) {
    assert.equal(SOURCES.hip[entry].join('\n'), notebookCell('hip', 'hip', `__global__ void ${entry}(`), entry)
  }
  for (const name of ['row_kernel', 'tile_kernel']) {
    assert.equal(SOURCES.triton[name].join('\n'), notebookCell('python', 'triton', `def ${name}(`), name)
  }
})

test('页面上的写法和 Notebook 对得上：一组几个线程、Triton 的两种块、hg.rounds 里的名字', () => {
  assert.deepEqual(Object.fromEntries(Object.entries(HIP_ROWS).map(([k, v]) => [k, v.block])), { row: 64, tile16: 32, mine: 64 })
  assert.match(NOTEBOOK, /rounds\.add\(\{"row": row\.prepare\(q, k, v, block=64\)\}\)/)
  assert.match(NOTEBOOK, /rounds\.add\(\{"tile16": tile16\.prepare\(q, k, v, block=32\)\}\)/)
  assert.match(NOTEBOOK, /mine_block = 64/)
  const configs = notebookCell('python', 'triton', 'configs = {')
  const found = [...configs.matchAll(/"([^"]+)": dict\(BM=(\d+), BN=(\d+), num_warps=(\d+)\)/g)]
  assert.deepEqual(found.map((m) => m[1]), [...TRITON_TILES])
  for (const [, name, bm, bn, warps] of found) {
    const row = TRITON_ROWS[name]
    assert.deepEqual([row.BM, row.BN, row.warps], [bm, bn, warps].map(Number), name)
  }
  assert.match(notebookCell('python', 'triton', 'def row('), /BN=64, num_warps=1/)
  assert.deepEqual([TRITON_ROWS.row.BN, TRITON_ROWS.row.warps], [64, 1])
  // hg.rounds 的名字：naive，hg.sdpa 返回的 torch 和三个后端，row，再加这条路线的分块
  assert.match(NOTEBOOK, /rounds\.add\(\{"naive": lambda: naive\(q, k, v\), \*\*libs\}\)/)
  for (const [backend, name] of [['FLASH_ATTENTION', 'flash'], ['EFFICIENT_ATTENTION', 'efficient'], ['MATH', 'math']]) {
    assert.match(ATTENTION_PY, new RegExp(`\\("${backend}", "${name}"`))
  }
  assert.match(ATTENTION_PY, /runs: dict\[str, Callable\[\[\], torch\.Tensor\]\] = \{"torch":/)
  const lib = ['naive', 'torch', 'flash', 'efficient', 'math', 'row']
  assert.deepEqual(benchLines('hip').map((l) => l.name), [...lib, 'tile16'])
  assert.deepEqual(benchLines('triton').map((l) => l.name), [...lib, ...TRITON_TILES])
  assert.deepEqual([kvPasses(1), kvPasses(16), kvPasses(64)], [4096, 256, 64])
})

test('正文说的探索二：row 没有 WMMA，分数和乘 V 用 v_fma_mix_f32，循环里不写显存；Triton 的 row 合最大值要换 lane', () => {
  assert.equal(HIP_ROWS.row.wmma, 0)
  assert.equal(TRITON_ROWS.row.wmma, 0)
  assert.ok(opCount(HIP_LINES.row.scores, 'v_fma_mix_f32') > 0)
  assert.equal(opCount(HIP_LINES.row.values, 'v_fma_mix_f32'), 64)
  assert.equal(HIP_STORES.row.all, HIP_STORES.row.line)
  assert.ok(opCount(TRITON_LINES.row.scores, 'v_fma_mix_f32') > 0)
  assert.ok(opCount(TRITON_LINES.row.max, 'v_permlanex16_b32') > 0)
})

test('正文说的探索三（HIP）：分数 4 条 b128 + 4 条 WMMA，乘 V 32 条 2 字节的读、v_mul 和 v_dual_mul、4 条 WMMA，权重不换 lane，循环里不写', () => {
  const t = HIP_LINES.tile16
  assert.equal(opCount(t.scores, 'global_load_b128'), 4)
  assert.equal(opsStarting(t.scores, 'v_wmma'), 4)
  assert.equal(opCount(t.values, 'global_load_d16_b16') + opCount(t.values, 'global_load_d16_hi_b16'), 32)
  assert.equal(opsStarting(t.values, 'global_load_d16'), 32)
  assert.equal(opsStarting(t.values, 'global_load'), 32)
  // acc 换基准的乘法：这一行的乘法只有 v_mul_f32 和 v_dual_mul_f32 两种
  assert.deepEqual(t.values.ops.filter((o) => o.op.includes('mul')).map((o) => o.op).sort(), ['v_dual_mul_f32', 'v_mul_f32_e32'])
  assert.equal(opsStarting(t.values, 'v_wmma'), 4)
  assert.equal(HIP_ROWS.tile16.wmma, 8)
  // 合一行的最大值：一次 __shfl_xor(x, 16)，就是一条 ds_bpermute_b32；权重那一行 8 个指数，换成 8 个 FP16
  assert.equal(exchanges(t.max), 1)
  assert.equal(opCount(t.max, 'ds_bpermute_b32'), 1)
  assert.equal(opCount(t.weights, 'v_exp_f32_e32'), 8)
  assert.equal(opCount(t.weights, 'v_cvt_f16_f32_e32'), 8)
  assert.equal(exchanges(t.weights), 1) // 指数和的那一次 __shfl_xor
  assert.ok(t.weights.total > 8 * 10)
  assert.equal(exchanges(t.values), 0) // 乘 V 不换 lane
  assert.equal(HIP_STORES.tile16.all, HIP_STORES.tile16.line)
  assert.ok(HIP_ROWS.tile16.vgpr < HIP_ROWS.row.vgpr)
  for (const row of [...Object.values(HIP_ROWS), ...Object.values(TRITON_ROWS)]) assert.equal(row.scratch, 0)
})

test('正文说的探索三（Triton）：isTranspose、P 原地换布局；64 × 64 两个 tl.dot 各 16 条 WMMA，K、V 经过 LDS，合一行换一次', () => {
  assert.equal(TRITON_LAYOUT.isTranspose, true)
  assert.match(TRITON_LAYOUT.text, /^#ttg\.amd_wmma<\{version = 2, isTranspose = true/)
  assert.deepEqual(TRITON_LAYOUT.convert, { type: '64x64xf16', opIdx: 0, kWidth: 8 })
  const t64 = TRITON_LINES['64×64 · 4 个 wave']
  assert.equal(opsStarting(t64.scores, 'v_wmma'), (64 / 16) ** 3 / 4)
  assert.equal(opsStarting(t64.values, 'v_wmma'), 16)
  assert.ok(opCount(t64.scores, 'ds_store_b128') > 0 && opCount(t64.scores, 'ds_load_b128') > 0)
  assert.ok(opsStarting(t64.values, 'ds_load_b128') === 0 && opsStarting(TRITON_LINES['64×64 · 4 个 wave'].scores, 'ds_load_b128') > 0)
  const t16 = TRITON_LINES['16×16 · 1 个 wave']
  assert.equal(opsStarting(t16.scores, 'v_wmma'), 4)
  assert.equal(opCount(t16.scores, 'ds_load_b128'), opCount(t16.scores, 'ds_store_b128'))
  assert.equal(opCount(t16.max, 'v_permlanex16_b32'), 1)
  // 乘 V 那一行：8 个 FP32 换成 FP16，在 lane 之间换数的只有 tl.sum(p, 1) 那一条
  assert.equal(opCount(t16.values, 'v_cvt_f16_f32_e32'), 8)
  assert.equal(exchanges(t16.values), 1)
  assert.equal(opCount(t16.values, 'v_permlanex16_b32'), 1)
  assert.equal(opCount(t16.weights, 'v_exp_f32_e32'), 9)
  assert.equal(TRITON_ROWS['64×64 · 4 个 wave'].lds, 8192)
})

// ── 读者贴进来的表 ───────────────────────────────────────────────────────

/** 照 hg.rounds 的打印方式拼一张表（没给 bytes_moved：中位数、比上一轮快、比第一轮快；没计时的是 —）。 */
function roundsTable(rows) {
  const lines = [`${' '.repeat(20)}中位数 ms  比上一轮快  比第一轮快`]
  for (const [name, ms] of rows) lines.push(`${name.padEnd(20)}${ms === null ? '—' : ms.toPrecision(4)}  —  —`)
  return lines.join('\n')
}

test('贴进来的 hg.rounds 表读得出名字（可以有空格）和中位数，没计时的是 null；hg.compare 的表也读得了', () => {
  const rows = [['naive', 12.5], ['torch', 1.2], ['flash', 1.19], ['row', 30.1], ['16×16 · 1 个 wave', 4.2], ['64×64 · 4 个 wave', null]]
  const parsed = parsePastedTable(`${roundsTable(rows)}\n  ✗ 64×64 · 4 个 wave：算错了；没计时`)
  assert.deepEqual(parsed.map((r) => r.name), rows.map((r) => r[0]))
  assert.deepEqual(parsed.map((r) => r.ms), rows.map((r) => (r[1] === null ? null : Number(r[1].toPrecision(4)))))
  const compare = [`${' '.repeat(10)}中位数 ms  p10 ms  p90 ms  算力 TFLOPS  相对 torch`,
    `torch     2.000  1.990  2.010  68.70  1.00×`, `naive     9.000  8.900  9.100  15.27  0.22×`,
    `tile16    4.000  3.900  4.100  34.35  0.50×`].join('\n')
  assert.deepEqual(parsePastedTable(compare), [{ name: 'torch', ms: 2 }, { name: 'naive', ms: 9 }, { name: 'tile16', ms: 4 }])
  assert.throws(() => parsePastedTable('naive 1.2'), (error) => error instanceof TableError && Boolean(error.reason && error.fix))
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** 档案条目里第 nth 个以 code 开头的单元。 */
const archiveCell = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth]

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archiveCell(entry, code, nth).outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.rounds、hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  // 倍数是用表里 4 位有效数字的耗时算的，和全精度算的最后一位可以差 1
  const same = (cell, v) => cell === v || (v.endsWith('×') && cell.endsWith('×') && Math.abs(parseFloat(cell) - parseFloat(v)) < 0.0101)
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).some((cell) => same(cell, v))))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

/** hg.sdpa 打印误差的写法（Python 的 .2g）：4.6e-05，整数不带小数点：3e-05。 */
const g2 = (x) => x.toExponential(1).replace(/\.0(?=e)/, '').replace(/e([+-])(\d)$/, 'e$10$2')

test('这一关参考记录里的数，和档案条目里 hg.sdpa、hg.traffic、hg.rounds、hg.compare 打印的逐个对得上', () => {
  const cells = {
    hip: { rounds: 'rounds.add({"tile16"', direct: ['board = hg.compare(', 0], board: ['board = hg.compare(', 1], ways: 'ways_long = hg.compare(' },
    triton: { rounds: 'configs = {', direct: ['board = hg.compare(', 0], board: ['lo = torch.empty_like(lq)', 0], ways: 'tiles = {' },
  }
  for (const route of ['hip', 'triton']) {
    const { entry, sdpa, traffic, rounds, direct, board, ways } = HERE[route]
    const at = cells[route]
    // hg.sdpa：默认挑哪个；三个后端都能用（✓），和 FP32 照公式算的最多差多少
    const libs = outputLines(entry, 'q, k, v = (torch.randn(1, 16, 4096')
    assert.ok(libs.includes(`  不指定后端时默认挑：${sdpa.default}`), entry)
    const backends = libs.map((l) => l.trim().split(/\s+/)).filter((t) => t[1] === '✓' || t[1] === '✗')
    assert.deepEqual(backends.map((t) => [t[0], t[1], t[2].replace(/（.*$/, '')]),
      Object.entries(sdpa.errors).map(([backend, error]) => [backend, '✓', g2(error)]), `${entry} 的 hg.sdpa`)
    // hg.traffic 那张汇总表：一共搬多少、中位数
    const seen = outputLines(entry, 'seen = hg.traffic(')
    for (const [name, { bytes, ms }] of Object.entries(traffic)) {
      const row = seen.find((l) => l.startsWith(`${name} `) && l.includes(` ${bytes} `))
      assert.ok(row && row.split(/\s+/).includes(String(ms)), `${entry} 的 hg.traffic：${name}`)
    }
    // 动手 hg.rounds 最后打印的那张表
    const timed = parsePastedTable(outputLines(entry, at.rounds).join('\n'))
    assert.deepEqual(Object.fromEntries(timed.map((r) => [r.name, r.ms])), rounds, `${entry} 的 hg.rounds`)
    // 挑战的三张 hg.compare 表：「相对 torch」那一列也对得上
    for (const [table, lines, what] of [[direct, outputLines(entry, ...at.direct), '直接算'], [board, outputLines(entry, ...at.board), '拿证据'],
      [ways, outputLines(entry, at.ways), '附加单元']]) {
      for (const [name, ms] of Object.entries(table)) hasRow(lines, name, [String(ms), `${speedText(table.torch, ms)}×`], `${entry} 的${what}`)
    }
  }
})

test('参考记录里的写法同正文：HIP 参考解一组 4 个 wave、K、V 放进 LDS，附加的是 tile16 查越界；Triton 参考解是 tile 的默认块，附加的几种块同正文的表', () => {
  const { hip, triton } = HERE
  assert.match(archiveCell(hip.entry, '%%hip mine ').code, /constexpr int BM = 64;[^\n]*一组 4 个 wave[\s\S]*__shared__ half8 ks\[16\]\[8\], vs\[64\]\[2\]/)
  assert.match(archiveCell(hip.entry, 'mine_block = ').code, /^mine_block = 128 /)
  assert.match(archiveCell(hip.entry, '%%hip tile_checked ').code, /constexpr int BM = 16;/)
  const extra = archiveCell(hip.entry, 'ways_long = hg.compare(').code
  assert.ok(extra.includes('"tile16 · 查越界": tile_checked.prepare(lq, lk, lv, block=32)'))
  assert.ok(extra.includes('"mine（参考解）": mine.prepare(lq, lk, lv, block=mine_block)'))
  assert.match(archiveCell(triton.entry, 'def mine(').code, /return tile\(q, k, v, out, BM=64, BN=64, num_warps=4\)$/m)
  assert.match(archiveCell(triton.entry, 'def tile(').code, /^def tile\(q, k, v, out, BM=64, BN=64, num_warps=4, num_stages=1\)/)
  assert.ok(archiveCell(triton.entry, 'board = hg.compare(').code.includes('"tile": ready(tile, lq, lk, lv)'))
  const configs = [...archiveCell(triton.entry, 'tiles = {').code
    .matchAll(/"([^"]+)": dict\(BM=(\d+), BN=(\d+), num_warps=(\d+)(?:, num_stages=(\d+))?\)/g)]
  // 正文那张表：BM × BN、num_warps、num_stages（不写时是 tile 的默认值 1）
  assert.deepEqual(Object.fromEntries(configs.map((m) => [m[1], [m[2], m[3], m[4], m[5] ?? '1'].map(Number)])), {
    '16×16 · 1 个 wave': [16, 16, 1, 1], '64×64 · 4 个 wave': [64, 64, 4, 1], '64×64 · 4 个 wave · 2 级': [64, 64, 4, 2],
    '128×64 · 8 个 wave': [128, 64, 8, 1],
  })
  // 编译样例和参考运行用的是同一个编译器：寄存器、占用率和几行汇编的条数，和参考记录里 hg.occupancy、hg.isa 打印的一样
  const occ = outputLines(hip.entry, 'occ = {"row": hg.occupancy(')
  for (const name of ['row', 'tile16']) {
    const at = occ.findIndex((l) => l.startsWith(`${name} · gfx1201`))
    const block = occ.slice(at, at + 7).join('\n')
    assert.ok(block.includes(`每个 lane 用 ${HIP_ROWS[name].vgpr} 个`) && block.includes(`最多住 ${HIP_ROWS[name].waves} 个 wave`), name)
  }
  const tritonOcc = outputLines(triton.entry, 'built = {name: tile(')
  for (const [name, row] of Object.entries(TRITON_ROWS)) {
    const line = tritonOcc.find((l) => l.trim().startsWith(`${name} `))
    assert.ok(line && line.includes(` ${row.vgpr} → `) && line.trim().slice(name.length).split(/\s+/).includes(String(row.waves)), name)
  }
  for (const [entry, code, sample] of [[hip.entry, 'occ = {"row"', HIP_LINES.tile16], [triton.entry, 'built = {name', TRITON_LINES['64×64 · 4 个 wave']]]) {
    const lines = outputLines(entry, code)
    for (const part of ['scores', 'values'].map((k) => sample[k])) {
      const at = lines.findIndex((l) => /^第 \d+ 行：/.test(l) && l.endsWith(`行：${part.source}`))
      assert.ok(at >= 0 && lines[at + 1].startsWith(`编出 ${part.total} 条指令`), `${entry}：${part.source}`)
    }
  }
})

test('正文按参考记录写的说法：默认挑 FLASH_ATTENTION；naive 卡在搬数据，row、MATH 比 naive 慢；分块的 K、V 大都没到显存；HIP 做对一半也过线、查越界最费；Triton 几种块都过线', () => {
  const { hip, triton } = HERE
  const stars = stageById(STAGE_ID).lab.stars
  const [star2, star3] = [stars[1].rule.gte, stars[2].rule.gte]
  const ratio = (table, name, base = 'torch') => table[base] / table[name]
  const three = (table, name) => ratio(table, name, 'naive') >= star2 && ratio(table, name) >= star3
  // hg.sdpa：两条路线都默认挑融合的 FLASH_ATTENTION；两个融合的后端误差一样，MATH 的小一些
  for (const { sdpa } of [hip, triton]) {
    assert.equal(sdpa.default, 'FLASH_ATTENTION')
    assert.equal(sdpa.errors.FLASH_ATTENTION, sdpa.errors.EFFICIENT_ATTENTION)
    assert.ok(sdpa.errors.MATH < sdpa.errors.FLASH_ATTENTION)
  }
  const hands = trafficOf(HANDS_ON)
  for (const { traffic, rounds } of [hip, triton]) {
    // hg.traffic：naive 搬的和账一样，只比推算的下限多一点；SDPA 搬得少，却比两次矩阵乘的下限还长
    assert.equal(traffic.naive.bytes, trafficBytes(hands.naiveBytes))
    assert.ok(traffic.naive.ms > hands.naiveMs && traffic.naive.ms < 1.1 * hands.naiveMs)
    assert.ok(traffic.sdpa.ms > hands.computeMs)
    // hg.rounds：row、MATH 都比 naive 慢
    assert.ok(rounds.row > rounds.naive && rounds.math > rounds.naive)
  }
  // 一组管 16 个 query：K、V 全从显存读的下限，比整个 kernel 的实测长得多
  const kv16 = kvPasses(16) * 2 * keyBytes(HANDS_ON)
  assert.equal(trafficBytes(kv16), '4.29 GB')
  for (const ms of [hip.rounds.tile16, triton.rounds['16×16 · 1 个 wave']]) assert.ok(readMsOf(kv16) > 5 * ms)
  // Triton：64 × 64 是动手那张表里最快的，比 SDPA 快
  assert.equal(Math.min(...Object.values(triton.rounds)), triton.rounds['64×64 · 4 个 wave'])
  assert.ok(ratio(triton.rounds, '64×64 · 4 个 wave') > 1)
  // 挑战（HIP）：参考解三颗星；只做前两条也过线，相对 torch 刚过 ★3 的线；4 个 wave 只快一点；不查越界的 tile16 快得多
  assert.ok(three(hip.board, 'mine'))
  assert.ok(three(hip.ways, 'tile16 · 查越界') && ratio(hip.ways, 'tile16 · 查越界') < star3 + 0.05)
  assert.ok(hip.ways['mine（参考解）'] < hip.ways['tile16 · 查越界'] && hip.ways['mine（参考解）'] > 0.9 * hip.ways['tile16 · 查越界'])
  assert.ok(hip.direct.tile16 < 0.6 * hip.ways['tile16 · 查越界'])
  // 挑战（Triton）：动手的 tile 和参考解都比 SDPA 快，参考解三颗星；附加的四种块都过线；num_stages = 2 慢了将近一倍
  assert.ok(ratio(triton.direct, 'tile') > 1 && ratio(triton.board, 'mine') > 1 && three(triton.board, 'mine'))
  const tiles = Object.keys(triton.ways).filter((name) => name.includes('wave'))
  assert.equal(tiles.length, 4)
  for (const name of tiles) assert.ok(three(triton.ways, name), name)
  const staged = triton.ways['64×64 · 4 个 wave · 2 级'] / triton.ways['64×64 · 4 个 wave']
  assert.ok(staged > 1.7 && staged < 2)
})

// ── 关卡 ─────────────────────────────────────────────────────────────────

test('这一关是分路线的真卡关卡，已经上线；任务卡的星级从 lab.stars 读，三个新术语首次出现在这一关、页面上都有概念卡', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  const stars = stage.lab.stars
  assert.equal(stars.length, 3)
  assert.deepEqual(stars[1].rule.ratio, ['naive_ms', 'median_ms'])
  assert.deepEqual(stars[2].rule.ratio, ['torch_ms', 'median_ms'])
  assert.match(PAGE, /^newTerms: \[attention, flash-attention, sdpa-backend\]$/m)
  for (const term of ['attention', 'flash-attention', 'sdpa-backend']) {
    assert.equal(GLOSSARY[term].links[0], STAGE_ID, term)
    assert.ok(PAGE.includes(`<ConceptCard term="${term}"`), term)
  }
  // 页面上链到的已有术语，都把这一关登记进了 links
  for (const term of ['online-softmax', 'fusion', 'intermediate', 'cross-lane', 'lds']) {
    assert.ok(PAGE.includes(`(/handbook/#${term})`), term)
    assert.ok(GLOSSARY[term].links.includes(STAGE_ID), term)
  }
  // 两条路线的交互：S 的排法和实测并排各放一份；在线 softmax、中间矩阵两条路线共用
  for (const scene of ['TileLayout', 'AttentionBench']) {
    assert.ok(PAGE.includes(`<${scene} route="hip" />`) && PAGE.includes(`<${scene} route="triton" />`), scene)
  }
  assert.ok(PAGE.includes('<OnlineStepper />') && PAGE.includes('<MiddleMatrix />'))
})

test('两条路线的 RouteBlock 成对出现，小标题（加粗的那几个）和顺序一样', () => {
  const blocks = [...PAGE.matchAll(/<RouteBlock route="(hip|triton)">([\s\S]*?)<\/RouteBlock>/g)]
  assert.equal(blocks.length % 2, 0)
  for (let i = 0; i < blocks.length; i += 2) {
    assert.deepEqual([blocks[i][1], blocks[i + 1][1]], ['hip', 'triton'])
    const heads = (text) => [...text.matchAll(/^\*\*([^*]+)\*\*：/gm)].map((m) => m[1])
    assert.ok(heads(blocks[i][2]).length > 0)
    assert.deepEqual(heads(blocks[i][2]), heads(blocks[i + 1][2]), `第 ${i / 2 + 1} 对`)
  }
})

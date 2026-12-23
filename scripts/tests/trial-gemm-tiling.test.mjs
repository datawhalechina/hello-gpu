import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import {
  BIG, CHOICES, COMPUTE_SLOTS, GROUP_OPTIONS, HANDS_ON, HERE, HIP_LINES, HIP_LISTED_T, HIP_ORDER, HIP_ROWS, LATENCY_RATIOS,
  LDS_PER_GROUP, MAX_VGPRS, ROOF, ROUNDS, SIMDS, SIZES, SMALL, SOURCES, STAGES, STAGES_PLAN, STAGE_ID, STORE_SLOTS, TINY, TOOLS,
  TRITON_BK, TRITON_LINES, TRITON_LISTED, TRITON_ROWS, WAVE_MIN, bestOf, bytesText, computeMsOf, flopsOf, groupsOf,
  hipChoiceOf, intensityOf, judge, kibText, ldsOf, minReadBytesOf, msText, opCount, opsStarting, perThreadOf, pipeline,
  readBytesOf, readMsOf, speedText, tritonChoiceOf,
} from '../../docs/trial/gemm-tiling/gemm.ts'

/**
 * 3-7 GEMM 一：分块的账（同 hg.tiles）、tile 选择游戏的规则、双缓冲的时间线、编译样例和实测数据的取法
 * （06 第 7 节；星级规则在 outline.json 的 lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。账的数核对
 * notebooks/common/tests/test_gemm.py 里 hg.tiles 的同一组例子。样例由 scripts/course/gemm-samples.py 在参考机器上生成：
 * 「正文说的……」几条查的是页面上写的说法在样例里还成立，样例换了、说法不成立时，改正文。这一关参考记录里的数（HERE）
 * 逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

const NOTEBOOK = readFileSync(new URL('../../notebooks/src/trial/gemm-tiling.md', import.meta.url), 'utf8')
const PAGE = readFileSync(new URL('../../docs/trial/gemm-tiling/index.md', import.meta.url), 'utf8')
const GLOSSARY = JSON.parse(readFileSync(new URL('../../docs/course/glossary.json', import.meta.url), 'utf8'))
const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** Notebook 源文件里 lang、这条路线、含有 marker 的代码块（同 gemm-samples.py 的取法）。 */
function notebookCell(lang, route, marker) {
  for (const m of NOTEBOOK.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[1] === lang && m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的 ${lang} 代码块`)
}

const hipPlan = (t, buffers = 1) => ({ BM: 16 * t, BN: 16 * t, BK: 16, threads: 256, buffers })

// ── 分块的账 ─────────────────────────────────────────────────────────────

test('分块的账和 hg.tiles 一样：2048³ 上 T = 1、2、4、8 的复用、一共读、LDS、组数（同 test_gemm.py）', () => {
  const ts = [1, 2, 4, 8]
  assert.deepEqual(ts.map((t) => perThreadOf(hipPlan(t))), [1, 4, 16, 64])
  assert.deepEqual(ts.map((t) => intensityOf(16 * t, 16 * t)), [4, 8, 16, 32])
  assert.equal(readBytesOf(16, 16, 2048, 2048, 2048), 4 * 2048 * (2048 * 128 + 2048 * 128))
  assert.deepEqual(ts.map((t) => readBytesOf(16 * t, 16 * t, 2048, 2048, 2048) / minReadBytesOf(2048, 2048, 2048)), [128, 64, 32, 16])
  assert.deepEqual(ts.map((t) => ldsOf(hipPlan(t))), [2048, 4096, 8192, 16384])
  assert.deepEqual(ts.map((t) => groupsOf(16 * t, 16 * t, 2048, 2048)), [16384, 4096, 1024, 256])
  // 不满的块照样算一组，A、B 按 ceil 算遍数（test_gemm.py 的 64 × 32、1000 × 100 × 3）
  assert.equal(groupsOf(64, 32, 1000, 100), 16 * 4)
  assert.equal(readBytesOf(64, 32, 1000, 100, 3), 4 * 3 * (1000 * 4 + 100 * 16))
  // 不分块是 1 × 1 的块：0.25 FLOP/字节；hg.tiles 打印的「4.29 GB」和这里一样写
  assert.equal(intensityOf(1, 1), 0.25)
  assert.equal(bytesText(readBytesOf(16, 16, 2048, 2048, 2048)), '4.29 GB')
  assert.equal(kibText(16384), '16 KB')
})

test('热身和探索一的数：照公式读 2·4096³ 次、550 GB，按 2-4 的带宽要约 1 秒，是 torch.mm 的一百多倍', () => {
  const naive = readBytesOf(1, 1, BIG, BIG, BIG)
  assert.equal(naive, 2 * 4 * BIG ** 3)
  assert.equal(bytesText(naive), '550 GB')
  const ms = readMsOf(naive)
  assert.ok(ms > 900 && ms < 1000, String(ms))
  assert.ok(ms / ROOF.mm.ms > 100)
  assert.equal(bytesText(minReadBytesOf(BIG, BIG, BIG)), '134 MB')
  // 128 × 128 的块还要读 4.29 GB，全从显存读比算完还慢（正文：剩下的要靠缓存）
  const tile = readBytesOf(128, 128, BIG, BIG, BIG)
  assert.equal(bytesText(tile), '4.29 GB')
  assert.ok(readMsOf(tile) > computeMsOf(flopsOf(BIG, BIG, BIG)))
  assert.equal(msText(readMsOf(tile)), '7.59 ms')
})

test('2-4 参考记录的三个数和档案原文对得上：峰值带宽、FMA 峰值、4096³ 的 torch.mm', () => {
  const entry = archive(ROOF.entry)
  assert.equal(Number(entry.environment.peak.gbps.toFixed(1)), ROOF.gbps)
  assert.equal(Number(entry.environment.peak.tflops.toFixed(2)), ROOF.tflops)
  const roof = entry.cells.find((c) => c.code.includes('torch.mm(a, b, out=c)')).outputs.map((o) => o.text).join('\n')
  assert.match(roof, new RegExp(`^mm\\s+683\\s+${ROOF.mm.ms}\\s+${ROOF.mm.tflops.toFixed(1)}\\s`, 'm'))
  assert.equal(entry.cells.find((c) => c.code.includes('torch.mm(a, b, out=c)')).code.includes(`${ROOF.mm.n}, ${ROOF.mm.n}`), true)
})

// ── 编译样例 ─────────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差', () => {
  for (const entry of ['naive', 'tiled', 'double_buf']) {
    assert.equal(SOURCES.hip[entry].join('\n'), notebookCell('hip', 'hip', `__global__ void ${entry}(`), entry)
  }
  assert.equal(SOURCES.triton.join('\n'), notebookCell('python', 'triton', 'def matmul_kernel('))
})

test('游戏的选项里有 Notebook 动手第二、三段的每一种配置', () => {
  // HIP：tiled 换 T = 1、2、4、8，double_buf 有 T = 4（源码里写的）和 T = 8（hg.variant）
  for (const t of [1, 2, 4, 8]) assert.ok(hipChoiceOf('tiled', t), `tiled T=${t}`)
  assert.match(notebookCell('hip', 'hip', '__global__ void double_buf('), new RegExp(`constexpr int T = ${HIP_LISTED_T};`))
  assert.ok(hipChoiceOf('double_buf', 4) && hipChoiceOf('double_buf', 8))
  // Triton：动手第二段的 plans，BK 都是游戏用的那个
  const plans = notebookCell('python', 'triton', 'plans = {"32×32')
  const found = [...plans.matchAll(/"([^"]+)": dict\(BM=(\d+), BN=(\d+), BK=(\d+), num_warps=(\d+)\)/g)]
  assert.equal(found.length, 4)
  for (const [, name, bm, bn, bk, warps] of found) {
    assert.equal(Number(bk), TRITON_BK, name)
    const choice = tritonChoiceOf(Number(bm), Number(bn), Number(warps))
    assert.ok(choice?.built, name)
    assert.equal(choice.label.replace(/ /g, ''), name.replace(/ /g, ''))
  }
})

test('正文说的探索一：naive 每次乘加两条读显存、再等；Triton 的块经过 LDS，tl.dot 那一行只剩乘加', () => {
  const naive = HIP_LINES.naive
  const fmas = naive.ops.filter((o) => o.op.includes('fma')).reduce((n, o) => n + o.count, 0)
  assert.equal(opCount(naive, 'global_load_b32'), 2 * fmas)
  assert.ok(opCount(naive, 's_wait_loadcnt') >= 1)
  assert.ok(opCount(naive, 'v_dual_fmac_f32') >= 1)
  const { load, dot } = TRITON_LINES
  for (const op of ['buffer_load_b128', 'ds_store_b128', 'ds_load_b128']) assert.ok(opCount(load, op) > 0, op)
  assert.ok(dot.ops.every((o) => !o.op.startsWith('ds_')))
  assert.ok(opCount(dot, 'v_dual_fmac_f32') > 0)
  // 一个线程算 32 个数，一圈 256 次乘加，大都两两装进一条 v_dual_fmac_f32（正文写的是这一行有几条 v_dual_fmac_f32）
  const perThread = (TRITON_LISTED.BM * TRITON_LISTED.BN) / (TRITON_LISTED.warps * 32)
  assert.equal(perThread, 32)
  assert.ok(2 * opCount(dot, 'v_dual_fmac_f32') >= 0.9 * perThread * TRITON_LISTED.BK)
})

test('正文说的探索二：T = 4 一个 k 读 2 条 ds_load_b128、做 8 条 v_dual_fmac_f32；T = 16 溢出，T 到 8 都不溢出', () => {
  assert.equal(HIP_LISTED_T, 4)
  assert.equal(opCount(HIP_LINES.tiledCompute, 'ds_load_b128'), 2 * 16)
  assert.equal(opCount(HIP_LINES.tiledCompute, 'v_dual_fmac_f32'), 8 * 16)
  for (const kernel of ['tiled', 'double_buf']) {
    for (const row of HIP_ROWS[kernel]) assert.equal(row.scratch > 0, row.T === 16, `${kernel} T=${row.T}`)
  }
  // T = 8 时一条 SIMD 住的 wave 开始变少（同 Notebook）；double_buf 的 LDS 是 tiled 的两倍
  const tiled = (t) => judge(hipChoiceOf('tiled', t), BIG)
  assert.ok(tiled(8).resident < tiled(4).resident)
  for (const t of [1, 2, 4, 8, 16]) assert.equal(hipChoiceOf('double_buf', t).built.lds, 2 * hipChoiceOf('tiled', t).built.lds)
  // Triton：128 × 128 只派 4 个 wave 溢出，8 个不溢出；64 × 64、8 个 wave 编出来的 LDS 比账上的多
  assert.ok(judge(tritonChoiceOf(128, 128, 4), BIG).scratch > 0)
  assert.equal(judge(tritonChoiceOf(128, 128, 8), BIG).scratch, 0)
  const tr64 = judge(tritonChoiceOf(64, 64, 8), BIG)
  assert.ok(tr64.lds > tr64.ldsPlan)
})

test('正文说的探索三：tiled 读完就等，double_buf 一圈里先乘加、再等和放进 LDS、同步，最后发出下一块的读', () => {
  const load = HIP_LINES.tiledLoad
  assert.ok(opCount(load, 'global_load_b32') > 0 && opCount(load, 's_wait_loadcnt') > 0 && opsStarting(load, 'ds_store') > 0)
  assert.equal(opCount(HIP_LINES.doubleIssue, 's_wait_loadcnt'), 0)
  assert.ok(opCount(HIP_LINES.doubleWait, 's_wait_loadcnt') > 0 && opsStarting(HIP_LINES.doubleWait, 'ds_store') > 0)
  // 循环里的顺序：最后一段乘加、最后一段等和放进 LDS、最后一段同步、最后一段发出读，按程序顺序排
  const last = (name) => HIP_ORDER.double_buf.filter((s) => s.name === name).at(-1)
  const [compute, store, sync, issue] = ['compute', 'store', 'sync', 'issue'].map(last)
  assert.ok(compute.last < store.first && store.last < sync.first && sync.last < issue.first)
  assert.ok(compute.ops.v_dual_fmac_f32 > 0 && store.ops.s_wait_loadcnt > 0 && issue.ops.global_load_b32 > 0)
  assert.equal(issue.ops.s_wait_loadcnt ?? 0, 0)
  // tiled 的一圈：读显存、等、放进 LDS 都在乘加前面
  const tiledLoads = HIP_ORDER.tiled.filter((s) => s.name === 'load')
  const tiledCompute = HIP_ORDER.tiled.find((s) => s.name === 'compute')
  assert.ok(tiledLoads.every((s) => s.last < tiledCompute.first))
  // Triton：num_stages 1、2 的 LDS 一样，3 时翻倍；TTGIR 里 2 时一份、3 时两份
  const at = (s) => STAGES.find((x) => x.stages === s)
  assert.equal(at(1).lds, at(2).lds)
  assert.equal(at(3).lds, 2 * at(2).lds)
  assert.match(at(2).shapes[0], /^1x/)
  assert.match(at(3).shapes[0], /^2x/)
  assert.deepEqual(STAGES_PLAN, { BM: 64, BN: 64, BK: 16, warps: 4 })
})

// ── tile 选择游戏 ───────────────────────────────────────────────────────

test('三条规则各自不过的时候：LDS 超过 64 KB、溢出或没编、住得不够', () => {
  const base = hipChoiceOf('tiled', 4)
  const huge = { ...base, built: { ...base.built, lds: LDS_PER_GROUP + 1024 } }
  assert.equal(judge(huge, BIG).pass.lds, false)
  assert.equal(judge(huge, BIG).live, null)
  assert.equal(judge(hipChoiceOf('tiled', 16), BIG).pass.regs, false)
  const unbuilt = tritonChoiceOf(256, 128, 1)
  assert.equal(unbuilt.built, null)
  assert.ok(perThreadOf(unbuilt.plan) > MAX_VGPRS)
  assert.equal(judge(unbuilt, BIG).pass.regs, false)
  // 512³ 上 T = 8：16 组 × 8 个 wave ÷ 128 条 SIMD = 1 个，不到 4 个
  const tiny = judge(hipChoiceOf('tiled', 8), TINY)
  assert.equal(tiny.work, (16 * 8) / SIMDS)
  assert.equal(tiny.pass.waves, false)
  assert.equal(tiny.ok, false)
})

test('每种配置都判得出来，没编的只有一个线程算的数比 256 个 VGPR 还多的', () => {
  for (const route of ['hip', 'triton']) {
    for (const choice of CHOICES[route]) {
      if (!choice.built) assert.ok(perThreadOf(choice.plan) > MAX_VGPRS, choice.label)
      for (const n of SIZES) {
        const v = judge(choice, n)
        assert.equal(v.ok, v.pass.lds && v.pass.regs && v.pass.waves)
        if (v.live !== null) assert.equal(v.live, Math.min(v.resident, v.work))
      }
    }
  }
})

test('正文说的游戏结论：大矩阵块加大到寄存器放不下为止，1024³ 上 128 × 128 正好压线，512³ 就得换小一号', () => {
  for (const route of ['hip', 'triton']) {
    for (const n of [BIG, HANDS_ON, SMALL]) assert.equal(bestOf(route, n).intensity, intensityOf(128, 128), `${route} ${n}`)
    assert.equal(bestOf(route, TINY).intensity, intensityOf(64, 64), route)
  }
  // 大矩阵上更大的块都溢出：HIP 的 T = 16、Triton 的 256 × 128
  assert.ok(['tiled', 'double_buf'].every((k) => !judge(hipChoiceOf(k, 16), BIG).pass.regs))
  assert.ok([1, 2, 4, 8].every((w) => !judge(tritonChoiceOf(256, 128, w), BIG).pass.regs))
  // 1024³ 上 128 × 128：64 组，平均每条 SIMD 正好 WAVE_MIN 个（先猜的答案），资源本来住得下更多
  const small = judge(hipChoiceOf('tiled', 8), SMALL)
  assert.equal(small.groups, 64)
  assert.equal(small.work, WAVE_MIN)
  assert.ok(small.resident > small.work && small.ok)
  // 探索三的数：double_buf T = 8 卡在 LDS，住的比 tiled T = 8 少
  const double8 = judge(hipChoiceOf('double_buf', 8), BIG)
  const tiled8 = judge(hipChoiceOf('tiled', 8), BIG)
  assert.ok(double8.resident < tiled8.resident)
  assert.deepEqual(double8.limiter, ['lds'])
  assert.equal(kibText(double8.lds), '32 KB')
})

// ── 双缓冲的时间线 ───────────────────────────────────────────────────────

test('时间线守恒：每组做满每一圈，SIMD 一格只给一组，读的趟数等于圈数', () => {
  for (const mode of ['tiled', 'double']) {
    for (const ratio of LATENCY_RATIOS) {
      for (const groups of GROUP_OPTIONS) {
        const p = pipeline(mode, ratio * COMPUTE_SLOTS, groups)
        assert.equal(p.simd.length, p.slots)
        p.lanes.forEach((lane, g) => {
          assert.equal(lane.phases.length, p.slots)
          assert.equal(lane.phases.filter((x) => x === 'compute').length, ROUNDS * COMPUTE_SLOTS)
          assert.equal(lane.phases.filter((x) => x === 'store').length, ROUNDS * STORE_SLOTS)
          assert.equal(lane.flights.length, ROUNDS)
          assert.ok(lane.flights.every(([a, b]) => b - a === ratio * COMPUTE_SLOTS))
          lane.phases.forEach((x, t) => assert.equal(x === 'store' || x === 'compute', p.simd[t] === g))
        })
      }
    }
  }
})

test('tiled 读在路上时这一组不算；double_buf 读在路上时这一组在乘加', () => {
  const tiled = pipeline('tiled', COMPUTE_SLOTS, 1)
  const double = pipeline('double', COMPUTE_SLOTS, 1)
  const busyInFlight = (p) => p.lanes[0].flights.some(([a, b]) => p.lanes[0].phases.slice(a, b).includes('compute'))
  assert.equal(busyInFlight(tiled), false)
  assert.equal(busyInFlight(double), true)
})

test('正文说的探索三：一组时双缓冲快得多；两组、读回来不比一圈乘加长时两种一样（先猜的答案）', () => {
  const one = (mode, ratio) => pipeline(mode, ratio * COMPUTE_SLOTS, 1)
  for (const ratio of [0.5, 1, 2]) assert.ok(one('double', ratio).slots < one('tiled', ratio).slots, `${ratio}`)
  for (const ratio of [0.5, 1]) {
    assert.equal(pipeline('double', ratio * COMPUTE_SLOTS, 2).slots, pipeline('tiled', ratio * COMPUTE_SLOTS, 2).slots, `${ratio}`)
  }
  // 组越多，tiled 的 SIMD 越忙
  for (const ratio of LATENCY_RATIOS) {
    const shares = GROUP_OPTIONS.map((g) => pipeline('tiled', ratio * COMPUTE_SLOTS, g).share)
    assert.ok(shares.every((s, i) => i === 0 || s >= shares[i - 1]), `${ratio}`)
  }
  assert.throws(() => pipeline('tiled', 0, 1), RangeError)
  assert.throws(() => pipeline('double', 8, 0), RangeError)
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.rounds、hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  // 倍数是用表里 4 位有效数字的耗时算的，和全精度算的最后一位可以差 1
  const same = (cell, v) => cell === v || (v.endsWith('×') && cell.endsWith('×') && Math.abs(parseFloat(cell) - parseFloat(v)) < 0.0101)
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).some((cell) => same(cell, v))))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

/** 这几行里的每张表（表头是写着「中位数 ms」的那一行）：表头下面顶格写的各行的名字，名字和第一个数之间至少两个空格。 */
const tableNames = (lines) => {
  const tables = []
  for (const line of lines) {
    if (line.includes('中位数 ms')) tables.push([])
    else if (tables.length && /^\S/.test(line)) tables.at(-1).push(line.split(/\s{2,}/)[0])
  }
  return tables
}

test('这一关参考记录里的耗时，和档案条目里 hg.rounds、hg.compare 打印的表逐个对得上', () => {
  const roundsCells = {
    hip: { reuse: 'def fresh():', tiles: 'rounds = hg.rounds(expect)', double: 'pair = {' },
    triton: { reuse: 'def ready(', tiles: 'rounds = hg.rounds(expect)', stages: 'stages = {' },
  }
  const waysCell = { hip: 'ways = {f"T=', triton: 'configs = {' }
  for (const route of ['hip', 'triton']) {
    const { entry, rounds, direct, big, small, ways } = HERE[route]
    // 动手三段的 hg.rounds：一段一张表；「比上一轮快」「比第一轮快」两列也对得上
    assert.deepEqual(Object.keys(rounds), Object.keys(roundsCells[route]))
    for (const [kind, table] of Object.entries(rounds)) {
      const lines = outputLines(entry, roundsCells[route][kind])
      assert.deepEqual(tableNames(lines), [Object.keys(table)], `${entry} 的 ${kind}`)
      const ms = Object.values(table)
      Object.keys(table).forEach((name, i) => {
        const ratios = i === 0 ? [] : [`${speedText(ms[i - 1], ms[i])}×`, `${speedText(ms[0], ms[i])}×`]
        hasRow(lines, name, [String(ms[i]), ...ratios], `${entry} 的 ${kind}`)
      })
    }
    // 挑战：「直接算」是第一个以 big = hg.compare 开头的单元，「拿证据」是第二个，附加单元把几种写法和 torch.mm 放在一起；
    // 每个单元两张表（大矩阵、小矩阵），「相对 torch」那一列也对得上
    for (const [what, lines, pair] of [
      ['直接算', outputLines(entry, 'big = hg.compare(', 0), direct],
      ['拿证据', outputLines(entry, 'big = hg.compare(', 1), { big, small }],
      ['附加单元', outputLines(entry, waysCell[route]), ways],
    ]) {
      assert.deepEqual(tableNames(lines), [Object.keys(pair.big), Object.keys(pair.small)], `${entry} 的${what}`)
      for (const table of [pair.big, pair.small]) {
        for (const [name, ms] of Object.entries(table)) hasRow(lines, name, [String(ms), `${speedText(table.torch, ms)}×`], `${entry} 的${what}`)
      }
    }
    // 编译样例和这一次参考运行用的是同一个编译器（正文「这一页的数从哪来」）
    const { software } = archive(entry).environment
    assert.ok(TOOLS.hip.includes(`HIP ${software.hip}`) && TOOLS.triton === `Triton ${software.triton.split('+')[0]}`, entry)
  }
})

test('正文按参考记录写的说法：分块、T 加大、双缓冲各快多少；参考解三颗星，哪几种写法过得了 ★2、★3 的线', () => {
  const [, star2, star3] = stageById(STAGE_ID).lab.stars.map((s) => s.rule.gte)
  // 页面写的阈值同大纲：★2、★3 都是 torch.mm 的一半（「也至少一半」）
  assert.ok(star2 === 0.5 && star3 === 0.5)
  assert.equal(PAGE.match(new RegExp(`「相对 torch」不小于 ${star2} 是 ★2，小矩阵的也不小于 ${star3} 是 ★3`, 'g'))?.length, 2)
  const ratio = (table, name, base = 'torch') => table[base] / table[name]
  const stars = (table, name) => [ratio(table.big, name) >= star2, ratio(table.small, name) >= star3]
  const { hip, triton } = HERE
  const hipCell = (code) => archive(hip.entry).cells.find((c) => c.code.startsWith(code)).code
  const tritonCell = (code) => archive(triton.entry).cells.find((c) => c.code.startsWith(code)).code

  // 探索一：分块快了，可倍数比算术强度差的倍数小（HIP 0.25 对 4，Triton 4 对 16）
  const reuseHip = ratio(hip.rounds.reuse, 'tiled T=1', 'naive')
  assert.ok(reuseHip > 1 && reuseHip < intensityOf(16, 16) / intensityOf(1, 1), String(reuseHip))
  const reuseTriton = ratio(triton.rounds.reuse, '64 × 64', '16 × 16')
  assert.ok(reuseTriton > 1 && reuseTriton < intensityOf(64, 64) / intensityOf(16, 16), String(reuseTriton))
  assert.ok(tritonCell('def ready(').includes('"16 × 16": ready(BM=16, BN=16, BK=16, num_warps=1), "64 × 64": ready(BM=64, BN=64, BK=16, num_warps=4)'))

  // 探索二（HIP）：T 每翻一倍都更快；T = 8 住的 wave 比 T = 4 少，照样最快，它是寄存器放得下的最大一种
  const tiles = Object.values(hip.rounds.tiles)
  assert.ok(tiles.every((ms, i) => i === 0 || ms < tiles[i - 1]))
  assert.ok(judge(hipChoiceOf('tiled', 8), BIG).resident < judge(hipChoiceOf('tiled', 4), BIG).resident)
  assert.ok(judge(hipChoiceOf('tiled', 8), HANDS_ON).pass.regs && !judge(hipChoiceOf('tiled', 16), HANDS_ON).pass.regs)
  // 探索二（Triton）：64 × 64 和 128 × 128（8 个 wave）差不多快，块大的没有更快；只派 4 个 wave 时溢出，慢四倍多；游戏挑 128 × 128
  const tt = triton.rounds.tiles
  assert.ok(tt['128×128 · 8 个 wave'] >= tt['64×64 · 4 个 wave'] && tt['128×128 · 8 个 wave'] < 1.05 * tt['64×64 · 4 个 wave'])
  assert.ok(judge(tritonChoiceOf(128, 128, 4), HANDS_ON).scratch > 0)
  assert.ok(ratio(tt, '128×128 · 8 个 wave', '128×128 · 4 个 wave') > 4)
  assert.ok(bestOf('triton', HANDS_ON).choices.includes(tritonChoiceOf(128, 128, 8)))

  // 探索三（HIP）：双缓冲只快几个百分点；四个 kernel 每条 SIMD 都住了至少 double_buf T = 8 那么多个 wave
  for (const t of [4, 8]) {
    const r = ratio(hip.rounds.double, `double_buf T=${t}`, `tiled T=${t}`)
    assert.ok(r > 1 && r < 1.1, `T=${t}：${r}`)
  }
  const double8 = judge(hipChoiceOf('double_buf', 8), BIG).resident
  const lives = ['tiled', 'double_buf'].flatMap((k) => [4, 8].map((t) => judge(hipChoiceOf(k, t), HANDS_ON).live))
  assert.equal(Math.min(...lives), double8)
  // 探索三（Triton）：num_stages 2、3 都比 1 快几个百分点，LDS 放两份（3）没有比 2 更快；2 的 VGPR 最少、住的 wave 最多
  const st = triton.rounds.stages
  assert.ok(st['num_stages=2'] < st['num_stages=1'] && st['num_stages=3'] < st['num_stages=1'] && st['num_stages=3'] >= st['num_stages=2'])
  assert.ok(tritonCell('stages = {').includes(`dict(BM=${STAGES_PLAN.BM}, BN=${STAGES_PLAN.BN}, BK=${STAGES_PLAN.BK}, num_warps=${STAGES_PLAN.warps}, num_stages=s)`))
  const at = (s) => STAGES.find((x) => x.stages === s)
  assert.ok(at(2).vgpr < at(1).vgpr && at(2).vgpr < at(3).vgpr)
  assert.ok(at(2).waves > at(1).waves && at(1).waves === at(3).waves)

  // 挑战：参考解两条路线都是三颗星（七种形状都对、两张表都过线）；直接算的 naive 两张表都不到线
  for (const { entry, big, small, direct } of [hip, triton]) {
    const { checks } = archive(entry).credential
    assert.equal(checks.passed, checks.total, entry)
    assert.deepEqual(stars({ big, small }, 'mine'), [true, true], entry)
    assert.deepEqual(stars(direct, 'naive'), [false, false], entry)
  }
  assert.ok(hipCell('%%hip mine').includes('constexpr int T = 8;') && hipCell('%%hip mine').includes('__shared__ float as[2][16][BM], bs[2][16][BN];'))
  assert.ok(tritonCell('def mine(').includes('matmul(a, b, c, BM=64, BN=128, BK=16, num_warps=4, num_stages=2)'))
  // HIP 附加单元：同一个 mine 换 T。T = 1、2 大矩阵不到一半，T = 4、8 两张表都过线；小矩阵上 T = 8（64 组）也比 T = 4 快
  assert.ok(hipCell('ways = {f"T=').startsWith('ways = {f"T={t}": hg.variant(mine, T=t) for t in (1, 2, 4)} | {"T=8（参考解）": mine}'))
  for (const name of ['T=1', 'T=2']) assert.deepEqual(stars(hip.ways, name), [false, false], name)
  for (const name of ['T=4', 'T=8（参考解）']) assert.deepEqual(stars(hip.ways, name), [true, true], name)
  assert.ok(hip.ways.small['T=8（参考解）'] < hip.ways.small['T=4'])
  const small8 = judge(hipChoiceOf('double_buf', 8), SMALL)
  assert.ok(small8.groups === 64 && small8.live === WAVE_MIN && small8.ok)
  // Triton 附加单元：16 × 16 两张表都不到一半；128 × 128 不流水只过小矩阵，num_stages = 2 才过大矩阵；别的都过；
  // 大矩阵上比 torch.mm 快的只有 num_stages = 2 的两种
  const configs = Object.keys(triton.ways.big).filter((name) => name !== 'torch')
  assert.deepEqual(stars(triton.ways, '16×16×16 · 1 个 wave'), [false, false])
  assert.deepEqual(stars(triton.ways, '128×128×16 · 8 个 wave'), [false, true])
  for (const name of configs.filter((n) => !['16×16×16 · 1 个 wave', '128×128×16 · 8 个 wave'].includes(n))) {
    assert.deepEqual(stars(triton.ways, name), [true, true], name)
  }
  assert.deepEqual(configs.filter((name) => ratio(triton.ways.big, name) > 1), configs.filter((name) => name.endsWith('· 2 级')))

  // 两张表的前几列（T 和块、块和 num_warps、num_stages）照档案里的代码写：每一行都在页面的表里
  for (const name of Object.keys(hip.ways.big).filter((n) => n !== 'torch')) {
    const t = Number(/^T=(\d+)/.exec(name)[1])
    const line = PAGE.split('\n').find((l) => l.includes(`vs(H.ways.big, '${name}')`))
    assert.ok(line?.startsWith(`| ${t}`) && line.includes(`| ${16 * t} × ${16 * t} |`), name)
  }
  const matmulCell = tritonCell('def matmul(')
  assert.ok(matmulCell.startsWith('def matmul(a, b, c, BM, BN, BK, num_warps=4, num_stages=1):'))
  const found = [...tritonCell('configs = {').matchAll(/"([^"]+)": dict\(BM=(\d+), BN=(\d+), BK=(\d+), num_warps=(\d+)(?:, num_stages=(\d+))?\)/g)]
  assert.deepEqual(found.map((m) => m[1]), configs)
  for (const [, name, bm, bn, bk, warps, stages = '1'] of found) {
    const line = PAGE.split('\n').find((l) => l.includes(`vs(T.ways.big, '${name}')`))
    assert.ok(line?.startsWith(`| ${bm} × ${bn} × ${bk}`) && line.includes(`| ${warps} | ${stages} |`), name)
  }
})

// ── 关卡 ─────────────────────────────────────────────────────────────────

test('这一关是分路线的真卡关卡，已经上线；任务卡的星级从 lab.stars 读，三个新术语首次出现在这一关、页面上都有概念卡', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  const stars = stage.lab.stars
  assert.equal(stars.length, 3)
  assert.deepEqual(stars[1].rule.ratio, ['torch_ms', 'median_ms'])
  assert.deepEqual(stars[2].rule.ratio, ['small_torch_ms', 'small_median_ms'])
  assert.match(PAGE, /^newTerms: \[tiling, register-tiling, double-buffering\]$/m)
  for (const term of ['tiling', 'register-tiling', 'double-buffering']) {
    assert.equal(GLOSSARY[term].links[0], STAGE_ID, term)
    assert.ok(PAGE.includes(`<ConceptCard term="${term}"`), term)
  }
  // 页面上链到的已有术语，都把这一关登记进了 links
  for (const term of ['lds', 'barrier', 'occupancy', 'tile', 'arithmetic-intensity', 'roofline', 'vgpr', 'register-spill']) {
    assert.ok(PAGE.includes(`(/handbook/#${term})`), term)
    assert.ok(GLOSSARY[term].links.includes(STAGE_ID), term)
  }
})

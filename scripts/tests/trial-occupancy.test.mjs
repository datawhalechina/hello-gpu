import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import {
  HERE, HIP_ROWS, HIP_WAVES_PER_GROUP, LANES, RESIDENCY, REF_SIMDS, ROCMINFO, SOURCES, SPILL_LINES, STAGE_ID, TRITON_ROWS,
  VGPRS_PER_SIMD, WAVE_SLOTS, allocOf, enoughOf, enoughWaves, hipBudget, hipRow, neededOf, occupancyOf, simdInflight,
  speedText, tritonBudget, tritonRow,
} from '../../docs/trial/occupancy/occupancy.ts'

/**
 * 3-4 占用率与寄存器压力：占用率的算法、编译器的预算、编译样例和实测数据的照抄（06 第 7 节；星级规则在 outline.json 的
 * lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。样例由 scripts/course/occupancy-samples.py 在参考机器上
 * 生成：「正文说的……」几条查的是页面上写死的说法在样例里还成立，样例换了、说法不成立时，改正文。
 */

/** Notebook 源文件里这条路线、含有 marker 的代码块（同 occupancy-samples.py 的取法）。 */
function notebookCell(route, marker) {
  const text = readFileSync(new URL('../../notebooks/src/trial/occupancy.md', import.meta.url), 'utf8')
  for (const m of text.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的代码块`)
}

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** 档案条目里代码含有 code 的单元的输出，按行。 */
function outputLines(entry, code) {
  return archive(entry).cells
    .filter((c) => c.code.includes(code))
    .flatMap((c) => (c.outputs ?? []).flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : [])))
}

// ── 样例本身 ──────────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差：Notebook 改了 add_batch，就要重新生成 samples.json', () => {
  assert.deepEqual(SOURCES.hip, notebookCell('hip', '__global__ void add_batch(').split('\n'))
  const triton = notebookCell('triton', 'def add_batch_kernel(')
  assert.deepEqual(SOURCES.triton, triton.slice(0, triton.indexOf('\ndef add_batch(')).trimEnd().split('\n'))
})

test('每一份样例按块分到的 VGPR、一条 SIMD 放得下几个，和 hg.occupancy 算的一样（同一张卡的参数）', () => {
  for (const row of [...HIP_ROWS, ...TRITON_ROWS]) {
    const o = occupancyOf({ vgpr: row.vgpr, wavesPerGroup: 1, lds: row.lds })
    assert.equal(o.alloc, row.alloc, `VGPR ${row.vgpr}`)
    assert.equal(o.vgprWaves, row.limits.VGPR, `VGPR ${row.vgpr}`)
    // 一组只有一个 wave 时不用凑整组，和 hg.occupancy 取的占用率（这里是编译器的数）一样
    assert.equal(o.waves, row.waves, `VGPR ${row.vgpr}`)
    assert.equal(row.waves, row.compiler, '这一关的 kernel 不要 LDS，hg.occupancy 取的就是编译器的数')
  }
})

test('预算：样例里用的 VGPR 都不超过算出的预算，用了 scratch 的都正好用满（正文「预算怎么来的」）', () => {
  const rows = [
    ...HIP_ROWS.map((row) => ({ row, budget: hipBudget(row.bounds) })),
    ...TRITON_ROWS.map((row) => ({ row, budget: tritonBudget(row.warps) })),
  ]
  for (const { row, budget } of rows) {
    assert.ok(row.vgpr <= budget, `VGPR ${row.vgpr} 超过预算 ${budget}`)
    if (row.scratch > 0) assert.equal(row.vgpr, budget, '用了 scratch，VGPR 就该正好用满预算')
    assert.equal(neededOf(row) === row.vgpr, row.scratch === 0)
  }
  assert.ok(rows.some(({ row }) => row.scratch > 0), '样例里要有溢出的')
})

test('预算的算法：HIP 不写 launch bounds 192 个，(256) 256 个，(256, 12) 120 个，(256, 16) 96 个；Triton num_warps 不超过 8 时 256 个', () => {
  assert.deepEqual([null, [256], [256, 12], [256, 16], [64], [1024]].map(hipBudget), [192, 256, 120, 96, 256, 192])
  assert.deepEqual([1, 2, 4, 8].map(tritonBudget), [256, 256, 256, 256])
  // 每组样例的 kernel 允许的最大一组线程数，和算预算时用的一致
  for (const row of HIP_ROWS) assert.equal(row.maxBlock, row.bounds ? row.bounds[0] : 1024)
  for (const row of TRITON_ROWS) assert.equal(row.maxBlock, row.warps * LANES)
})

// ── 占用率的算法 ──────────────────────────────────────────────────────────

test('占用率：三样里最少的那样，资源按整组分（先猜、计算器和检查点里的数）', () => {
  // 先猜二：每个 lane 100 个 VGPR，按 24 个一块分到 120 个，1536 ÷ 120 = 12.8
  const hundred = occupancyOf({ vgpr: 100, wavesPerGroup: 8, lds: 0 })
  assert.deepEqual([hundred.alloc, hundred.waves, hundred.limiter], [120, 12, ['vgpr']])
  assert.equal(occupancyOf({ vgpr: VGPRS_PER_SIMD / WAVE_SLOTS, wavesPerGroup: 8, lds: 0 }).waves, WAVE_SLOTS, '96 个正好住满')
  // 不卡 VGPR、不要 LDS 时卡在 wave 槽
  assert.deepEqual(occupancyOf({ vgpr: 8, wavesPerGroup: 8, lds: 0 }).limiter, ['slots'])
  // LDS：每组 48 KB，一个 WGP 放 2 组；一组 8 个 wave 是每条 SIMD 4 个，一组 1 个 wave 只有 0.5 个
  assert.equal(occupancyOf({ vgpr: 8, wavesPerGroup: 8, lds: 48 * 1024 }).waves, 4)
  assert.equal(occupancyOf({ vgpr: 8, wavesPerGroup: 1, lds: 48 * 1024 }).waves, 0.5)
  // LDS 按 1 KB 一块分：检查点一，每组 40 KB、4 个 wave，一个 WGP 3 组，每条 SIMD 3 个
  const lds = occupancyOf({ vgpr: 32, wavesPerGroup: 4, lds: 40 * 1024 })
  assert.deepEqual([lds.groups.lds, lds.waves, lds.limiter], [3, 3, ['lds']])
  assert.equal(occupancyOf({ vgpr: 8, wavesPerGroup: 4, lds: 40 * 1024 + 1 }).groups.lds, 3, '多 1 字节也占一整块')
  assert.equal(occupancyOf({ vgpr: 8, wavesPerGroup: 4, lds: 42 * 1024 + 1 }).groups.lds, 2)
})

test('按整组住：一组 8 个 wave、每条 SIMD 放得下的个数是单数时，比编译器写的少（正文「按整组住」）', () => {
  const fix = hipRow(64, [256])
  const o = occupancyOf({ vgpr: fix.vgpr, wavesPerGroup: HIP_WAVES_PER_GROUP, lds: 0 })
  assert.deepEqual([fix.vgpr, fix.scratch, fix.compiler], [256, 0, 5])
  assert.deepEqual([o.alloc, o.vgprWaves, o.groups.vgpr, o.waves], [allocOf(256), 5, 2, 4])
  // 一组的 wave 不多于 4 个时，两种算法一样
  for (let vgpr = 1; vgpr <= 256; vgpr += 1) {
    for (const wavesPerGroup of [1, 2, 4]) {
      assert.equal(occupancyOf({ vgpr, wavesPerGroup, lds: 0 }).limits.vgpr, Math.floor(VGPRS_PER_SIMD / allocOf(vgpr)))
    }
  }
  // HIP 样例里只有这三份差出来：C = 48、64、80 写上 __launch_bounds__(256)
  const differ = HIP_ROWS.filter((row) => occupancyOf({ vgpr: row.vgpr, wavesPerGroup: HIP_WAVES_PER_GROUP, lds: 0 }).waves !== row.compiler)
  assert.deepEqual(differ.map((row) => [row.C, row.bounds]), [[48, [256]], [64, [256]], [80, [256]]])
})

// ── 正文说的，样例里要成立 ──────────────────────────────────────────────────

test('正文说的 HIP 版：C = 48 起不写 launch bounds 就溢出；写上 (256) 的 C = 64 放得下；(256, 12) 住得多、scratch 也多', () => {
  const spills = HIP_ROWS.filter((row) => !row.bounds && row.scratch > 0).map((row) => row.C)
  assert.equal(Math.min(...spills), 48)
  assert.ok(hipRow(64, null).scratch > 0 && hipRow(64, [256]).scratch === 0)
  for (const c of [48, 64, 80]) {
    const tight = hipRow(c, [256, 12])
    assert.ok(tight.scratch > hipRow(c, null).scratch, `C = ${c}`)
    assert.ok(tight.waves > hipRow(c, null).waves, `C = ${c}`)
  }
  // 溢出了，在路上的读反而少：heavy 比放得下的 C = 32 少，(256, 12) 更少
  assert.ok(hipRow(64, null).inflight < hipRow(32, null).inflight)
  assert.ok(hipRow(64, [256, 12]).inflight < hipRow(64, null).inflight)
  assert.ok(SPILL_LINES.hip.length > 0 && SPILL_LINES.hip.every((line) => line.startsWith('scratch_')))
})

test('正文说的 Triton 版：num_warps = 1 时 BLOCK = 8192 才溢出；num_warps 改成 2、4 放得下；num_stages 越多 VGPR 越多', () => {
  const spills = TRITON_ROWS.filter((row) => row.warps === 1 && row.stages === 1 && row.scratch > 0).map((row) => row.BLOCK)
  assert.deepEqual(spills, [8192])
  assert.ok(tritonRow(8192, 1, 1).scratch > 0)
  assert.equal(tritonRow(8192, 2, 1).scratch, 0)
  assert.equal(tritonRow(8192, 4, 1).scratch, 0)
  const staged = [1, 2, 3, 4].map((s) => tritonRow(1024, 1, s))
  for (let i = 1; i < staged.length; i += 1) assert.ok(staged[i].vgpr > staged[i - 1].vgpr, `num_stages = ${i + 1}`)
  assert.deepEqual(staged.map((row) => row.scratch > 0), [false, false, false, true])
  // 每个 lane 在路上的读到 3 级才变多
  assert.equal(staged[1].inflight, staged[0].inflight)
  assert.ok(staged[2].inflight > staged[1].inflight && staged[3].inflight > staged[2].inflight)
  assert.ok(SPILL_LINES.triton.length > 0 && SPILL_LINES.triton.every((line) => line.startsWith('scratch_')))
})

// ── 实测：2-6 的参考记录 ──────────────────────────────────────────────────

test('探索三的耗时和带宽，和档案条目里 hg.sweep 打印的表逐个对得上（n = 2²⁶）', () => {
  for (const route of ['hip', 'triton']) {
    const { entry, series } = RESIDENCY[route]
    for (const s of series) {
      const lines = outputLines(entry, s.code)
      assert.ok(lines.filter((l) => l.startsWith('扫 ')).every((l) => l.includes(`n = ${2 ** 26}`)), `${entry} 不是 n = 2²⁶`)
      for (const p of s.points) {
        const hit = lines.find((l) => l.startsWith(`${p.config} `))
        assert.ok(hit, `${entry} 里找不到 ${p.config}`)
        const cells = hit.split(/\s+/)
        assert.ok(cells.includes(String(p.ms)) && cells.includes(p.gbps.toFixed(1)), `${p.config}：${hit}`)
      }
    }
  }
})

test('平均每条 SIMD 派几个 wave，按组数 × 每组 wave ÷ 参考机器的 SIMD 数算', () => {
  const number = (config, key) => Number(new RegExp(`${key}=(\\d+)`).exec(config)[1])
  for (const p of RESIDENCY.hip.series.flatMap((s) => s.points)) {
    assert.equal(p.waves, (number(p.config, 'groups') * number(p.config, 'block')) / LANES / REF_SIMDS, p.config)
  }
  for (const p of RESIDENCY.triton.series.flatMap((s) => s.points)) {
    assert.equal(p.waves, (number(p.config, 'programs') * number(p.config, 'num_warps')) / REF_SIMDS, p.config)
  }
})

test('wave 槽：参考记录里 rocminfo 报每个 CU 2 条 SIMD、最多 32 个 wave，合每条 16 个', () => {
  const line = outputLines(ROCMINFO.entry, 'rocminfo').find((l) => l.includes('Max Waves Per CU'))
  assert.ok(line.includes(`'SIMDs per CU': '${ROCMINFO.simdsPerCu}'`), line)
  assert.ok(line.includes(`'Max Waves Per CU': '${ROCMINFO.maxWavesPerCu}(`), line)
  assert.ok(line.includes(`'Compute Unit': '${REF_SIMDS / ROCMINFO.simdsPerCu}'`), line)
  assert.equal(WAVE_SLOTS, 16)
})

test('正文说的探索三：add_loop 派 4 个、add_pair 派 2 个才到九成，换成在路上的读都是 1 KB', () => {
  const [loop, pair] = RESIDENCY.hip.series
  assert.equal(enoughOf(loop).waves, 4, '先猜三的答案')
  assert.equal(enoughOf(pair).waves, 2)
  for (const s of [loop, pair, ...RESIDENCY.triton.series.slice(0, 2)]) {
    assert.equal(simdInflight(s, enoughOf(s)), 1024, s.name)
  }
  // Triton 每个 lane 一圈读 32 + 32 个的那条线，派得最少的一档就过了九成
  const wide = RESIDENCY.triton.series[2]
  assert.equal(enoughOf(wide), wide.points[0])
  // 每个 lane 在路上的读：一圈读 1 + 1 个是 8 字节
  assert.equal(loop.perLane, 8)
  assert.equal(RESIDENCY.triton.series[0].perLane, 8)
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

test('这一关参考记录的带宽和耗时，和档案条目里 hg.residency、hg.compare 打印的表逐个对得上（n = 2²⁴）', () => {
  /** 表里以 name 开头、后面跟着这些数的那一行。 */
  const hasRow = (lines, name, values, what) => {
    const hit = lines.find((l) => l.trimStart().startsWith(`${name} `) && values.every((v) => l.slice(l.indexOf(name) + name.length).split(/\s+/).includes(v)))
    assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
  }
  for (const route of ['hip', 'triton']) {
    const { entry, residency, slow, mine, fixes } = HERE[route]
    const curve = outputLines(entry, 'curve = hg.residency(')
    assert.ok(curve.some((l) => l.includes('平均每条 SIMD 派到这么多个 wave')), `${entry} 的 hg.residency`)
    residency.waves.forEach((waves, i) => {
      hasRow(curve, String(waves), Object.values(residency.series).map((s) => s[i].toFixed(1)), `${entry} 派 ${waves} 个`)
    })
    for (const [name, gbps] of Object.entries(residency.series)) {
      assert.ok(curve.includes(`${name}：每条 SIMD 派到 ${enoughWaves(residency.waves, gbps)} 个 wave，带宽就到了它最快那一档的九成`), name)
    }
    const heavyCode = route === 'hip' ? 'groups = 2 * simds' : 'slow = hg.compare('
    for (const [name, ms] of Object.entries(slow)) hasRow(outputLines(entry, heavyCode), name, [String(ms)], `${entry} 的 slow`)
    for (const [name, ms] of Object.entries(mine)) hasRow(outputLines(entry, 'mine_occupancy = hg.occupancy('), name, [String(ms)], `${entry} 的 result`)
    const table = outputLines(entry, 'fixes = {')
    for (const [name, ms] of Object.entries(fixes)) hasRow(table, name, [String(ms), `${speedText(fixes.add, ms)}×`], `${entry} 的附加单元`)
  }
})

test('这一关在大纲里是分路线的真卡关卡，已经上线，三条星级规则都在', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.equal(stage.gpu, true)
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  assert.equal(stage.lab.stars.length, 3)
})

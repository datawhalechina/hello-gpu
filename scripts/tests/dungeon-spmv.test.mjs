import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { evaluateStars } from '../../docs/course/lab.ts'
import { exerciseById } from '../../docs/course/outline.ts'
import {
  COLS, EXERCISE_ID, GROUPS, HERE, LANES, NOTEBOOK, ROWS, atLeast, bytesOf, csrOf, skewExpect, spanOf, speedText, stencilSize,
  summaryOf, wavesOf,
} from '../../docs/dungeon/spmv/csr.ts'

/**
 * 副本「稀疏矩阵向量乘」题目里的小矩阵（scenes/CsrLanes.vue 按 csr.ts 画）：CSR 的 row_ptr、col，一行派 g 个 lane 时
 * 每个 wave 走几步、每一步读 val 的第几个。算错了，小场景的格子、步数和句子会跟着错，页面上 Notebook 两个矩阵的数也会错。
 * 这道题参考记录里的数（HERE）逐个核对档案原文，正文按这些数写的说法也查一遍（星级规则在 outline.json 的 lab.stars）。
 */

const PAGE = readFileSync(new URL('../../docs/dungeon/spmv/index.md', import.meta.url), 'utf8')

/** 照 CSR 的定义算 y：第 i 行是 val、col 的第 rowPtr[i] 到 rowPtr[i + 1] − 1 个。 */
function spmv({ rowPtr, col }, val, x) {
  return rowPtr.slice(0, -1).map((start, i) => {
    let sum = 0
    for (let k = start; k < rowPtr[i + 1]; k++) sum += val[k] * x[col[k]]
    return sum
  })
}

test('CSR：row_ptr 从 0 走到 24，空行前后两个数一样；col 按行接起来，和稠密的矩阵乘出同一个 y', () => {
  const csr = csrOf()
  assert.deepEqual(csr.rowPtr, [0, 2, 3, 3, 15, 18, 19, 21, 24])
  assert.equal(csr.col.length, 24)
  assert.equal(csr.rowPtr[3] - csr.rowPtr[2], 0, '第 2 行是空的')
  assert.equal(csr.col.every((c) => c >= 0 && c < COLS), true)
  const val = csr.col.map((_, k) => (k % 5) - 2)
  const x = Array.from({ length: COLS }, (_, c) => c + 1)
  const dense = ROWS.map((cols) => Array.from({ length: COLS }, (_, c) => cols.indexOf(c)))
  const want = dense.map((row, i) => row.reduce((sum, at, c) => sum + (at < 0 ? 0 : val[csr.rowPtr[i] + at] * x[c]), 0))
  assert.deepEqual(spmv(csr, val, x), want)
})

test('每个不是 0 的数正好被一个 lane 读一次；第 t 步组里第 j 个 lane 读这一行的第 j + t · g 个', () => {
  const { rowPtr } = csrOf()
  for (const g of GROUPS) {
    const reads = wavesOf(g).flatMap((wave) => wave.cells.flat()).filter((k) => k !== null)
    assert.deepEqual([...reads].sort((a, b) => a - b), Array.from({ length: 24 }, (_, k) => k), `g = ${g}`)
    for (const wave of wavesOf(g)) {
      wave.cells.forEach((step, t) => step.forEach((k, lane) => {
        if (k === null) return
        const row = wave.rows[Math.floor(lane / g)]
        assert.equal(k, rowPtr[row] + (lane % g) + t * g)
        assert.equal(k < rowPtr[row + 1], true)
      }))
    }
  }
  assert.throws(() => wavesOf(3), /分不进 8 个 lane/)
})

test('一个 lane 一行：一个 wave 走 12 步，等第 3 行；96 格里只有 24 格有事干，第 0 步读的 val 散在 22 格里', () => {
  assert.deepEqual(summaryOf(1), { waves: 1, slowest: 12, slots: 96, busy: 24, share: 0.25 })
  const [wave] = wavesOf(1)
  assert.deepEqual(wave.cells[0], [0, 2, null, 3, 15, 18, 19, 21])
  assert.deepEqual(spanOf(wave.cells[0]), { first: 0, last: 21, width: 22, reads: 7 })
})

test('一行几个 lane：步数随 g 变少，占比 4 个 lane 一行时最高（50%）；8 个 lane 一行时短行又用不满', () => {
  const summaries = GROUPS.map((g) => summaryOf(g))
  assert.deepEqual(summaries.map((s) => s.slowest), [12, 6, 3, 2])
  assert.deepEqual(summaries.map((s) => s.share), [0.25, 0.375, 0.5, 0.375])
  assert.deepEqual(wavesOf(8).map((w) => w.steps), [1, 1, 0, 2, 1, 1, 1, 1], '空行的 wave 一步也不用走')
  // 8 个 lane 一行时，第 3 行的第 0 步读 val 的第 3～10 个，8 个挨在一起
  assert.deepEqual(spanOf(wavesOf(8)[3].cells[0]), { first: 3, last: 10, width: 8, reads: 8 })
  assert.equal(spanOf([null, null]), null)
  assert.equal(LANES, 8)
})

test('Notebook 的数：五点差分 2048 × 2048 是 419 万行、5n² − 4n 个数，最少搬约 218 MB；幂律的矩阵平均每行约 23 个', () => {
  assert.deepEqual(stencilSize(), { rows: 4194304, nnz: 20963328 })
  assert.deepEqual(stencilSize(3), { rows: 9, nnz: 33 }, '3 × 3：4 个角各 3 个，4 条边中点各 4 个，中心 5 个')
  assert.equal(bytesOf(4194304, 20963328), 218038276)
  // 长度不小于 t 的占 (8 / t)^1.5：不到 8 个的没有，超过 65536 个的也没有
  assert.equal(atLeast(8), 1)
  assert.equal(atLeast(32), 0.125)
  assert.equal(atLeast(NOTEBOOK.longest + 1), 0)
  const skew = skewExpect()
  assert.equal(Math.round(skew.meanLength), 23)
  assert.equal(Math.round(skew.longRows / 100) * 100, 2000)
  assert.equal(Math.round(bytesOf(NOTEBOOK.skewRows, skew.nnz) / 1e6), 208)
})

// ── 实测：这道题的参考记录 ────────────────────────────────────────────────

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 一个单元打印的几张 hg.compare 表，按表头（中位数 ms ……）切开：每张表是它的各行。 */
function compareTables(lines) {
  const tables = []
  for (const line of lines) {
    if (line.trim().startsWith('中位数 ms')) tables.push([])
    else if (tables.length && /^\S/.test(line)) tables.at(-1).push(line)
  }
  return tables
}

/** 表里以 name 开头、后面跟着这些数的那一行（hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).includes(v)))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

/** hg.trace 打印的「label：启动了 ……」下一行的从开始到算完、GPU 忙的比例，和下面那张 kernel 表（列之间至少两个空格）。 */
function traceOf(lines, label) {
  const start = lines.findIndex((l) => l.startsWith(`${label}：启动了`))
  assert.ok(start >= 0, `找不到 ${label} 的 trace`)
  const [, span, busy] = lines[start + 1].match(/从开始到算完 ([\d.]+ \S+)，GPU 忙的时间占 ([\d.]+%)/)
  const rows = []
  for (const line of lines.slice(start + 1)) {
    if (!line.trim()) break
    const cols = line.trim().split(/\s{2,}/)
    if (cols.length === 6 && /^\d+$/.test(cols[0])) rows.push({ op: cols[1], kernel: cols[2], us: cols[4], share: cols[5] })
  }
  return { span, busy, rows }
}

test('这道题参考记录里的耗时和 torch 的 kernel 表，和档案条目里 hg.compare、hg.trace 打印的逐个对得上', () => {
  for (const route of ['hip', 'triton']) {
    const { entry, regular, skew, trace } = HERE[route]
    // 交成绩的两张表：规整的在前，行长悬殊的在后；「相对 copy」那一列也对得上
    const tables = compareTables(outputLines(entry, 'regular_board = board(*regular, mine(*regular))'))
    assert.equal(tables.length, 2, entry)
    for (const [table, lines] of [[regular, tables[0]], [skew, tables[1]]]) {
      for (const [name, ms] of Object.entries(table)) hasRow(lines, name, [String(ms), `${speedText(table.copy, ms)}×`], entry)
    }
    // 凭证里的测量项（全精度）取 4 位有效数字，同表里打印的
    const { metrics } = archive(entry).credential
    const names = ['copy_ms', 'torch_ms', 'median_ms', 'skew_copy_ms', 'skew_torch_ms', 'skew_median_ms']
    assert.deepEqual(names.map((k) => Number(metrics[k].toPrecision(4))), [regular.copy, regular.torch, regular.mine, skew.copy, skew.torch, skew.mine])
    assert.deepEqual(traceOf(outputLines(entry, 'if "torch" in skew_board.timings'), 'torch'), trace, `${entry} 的 trace`)
  }
})

test('正文按参考记录写的说法：参考解两条路线都三颗星，Triton 版在规整的矩阵上和拷贝一样快；torch 算的是 csrmvn_adaptive_kernel，GPU 多半空着', () => {
  const { stars } = exerciseById(EXERCISE_ID).lab
  const [, star2, star3] = stars.map((star) => star.rule.gte)
  const ratio = (table, name) => table.copy / table[name]
  for (const { entry, regular, skew, trace } of [HERE.hip, HERE.triton]) {
    assert.deepEqual(evaluateStars(stars, archive(entry).credential), [true, true, true], entry)
    assert.ok(ratio(regular, 'mine') >= star2 && ratio(skew, 'mine') >= star3, entry)
    assert.ok(regular.torch > regular.mine && skew.torch > skew.mine, `${entry}：torch 比参考解慢`)
    // 页面取 kernel 表的最后一行：前面依次是拷回 CPU、拷进 GPU、填充、拷进 GPU
    assert.deepEqual(trace.rows.map((r) => r.kernel), [
      'Memcpy DtoH', 'Memcpy HtoD', '__amd_rocclr_fillBufferUnAligned.kd', 'Memcpy HtoD', 'csrmvn_adaptive_kernel',
    ])
    assert.ok(parseFloat(trace.busy) < 50, `${entry}：GPU 忙的时间只占 ${trace.busy}`)
  }
  // Triton 版在规整的矩阵上和拷贝差不到 1%；写的只有 y，不到最少要搬的一成
  assert.ok(Math.abs(HERE.triton.regular.mine / HERE.triton.regular.copy - 1) < 0.01)
  const { rows, nnz } = stencilSize()
  assert.ok((4 * rows) / bytesOf(rows, nnz) < 0.1)
  // DeepDive 里 6.4 源码推的 csrmvn_general_kernel 保留出处，参考机器上看到的 csrmvn_adaptive_kernel 也写上了
  assert.ok(PAGE.includes('按 rocSPARSE 6.4 的源码') && PAGE.includes('`hg.trace` 印出的是 `csrmvn_adaptive_kernel`'))
})

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { stageById } from '../../docs/course/outline.ts'
import {
  BANK_MODELS, HERE, HIP_WIDTHS, LANES, LAYOUTS, PITCHES, SOURCES, STAGE_ID, STORE, TILE, TRITON_WIDTHS, TableError, WIDE_RUN,
  WIDTH_CASES, bankStep, heatLevel, ldsBytesOf, modelRows, parseBanksTable, referenceRows, speedText, strideWords, tileRounds,
  tileStep, widthCell,
} from '../../docs/trial/memory-advanced/memory.ts'

/**
 * 3-5 访存进阶：bank 冲突的模型、tile 的三种排布、贴进来的 hg.banks 表、编译样例和实测数据的取法（06 第 7 节；星级规则在
 * outline.json 的 lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。模型的数逐个核对 Notebook 的 hg.banks
 * （notebooks/common/tests/test_memory.py 核对的同一组）。样例由 scripts/course/memory-samples.py 在参考机器上生成：
 * 「正文说的……」几条查的是页面上写死的说法在样例里还成立，样例换了、说法不成立时，改正文。这一关参考记录里的数（HERE）
 * 逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

const NOTEBOOK = readFileSync(new URL('../../notebooks/src/trial/memory-advanced.md', import.meta.url), 'utf8')

/** Notebook 源文件里 lang、这条路线、含有 marker 的代码块（同 memory-samples.py 的取法）。 */
function notebookCell(lang, route, marker) {
  for (const m of NOTEBOOK.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[1] === lang && m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的 ${lang} 代码块`)
}

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** hello_gpu 的 hg.banks 原样打印的三张表（耗时是编的，只为格式；用 notebooks/common/src 里的代码生成）。 */
const PRINTED = {
  pitches: '一个 wave 的 32 个 lane 同一步各要几个 4 字节的字；一步要几轮（模型：同一个字只算一次，一轮里每个 bank 送一个字）：\n  #  访问方式  一步几个字  32 个 bank  64 个 bank  实测 ms  比最快的慢\n  1  隔 32 个          32  32 轮       16 轮           1.6      16.00×\n  2  隔 33 个          32  1 轮        1 轮            0.1       1.00×\n  3  隔 34 个          32  2 轮        1 轮           0.13       1.30×\n  4  隔 36 个          32  4 轮        2 轮           0.21       2.10×\n  5  隔 40 个          32  8 轮        4 轮            0.4       4.00×\n  6  隔 48 个          32  16 轮       8 轮           0.81       8.10×\n  7  隔 64 个          32  32 轮       32 轮          1.62      16.20×\n',
  layouts: '一个 wave 的 32 个 lane 同一步各要几个 4 字节的字；平均每步要几轮（模型：同一个字只算一次，一轮里每个 bank 送一个字）：\n  #  访问方式               一步几个字  32 个 bank  64 个 bank  用到的 LDS（字节）  实测 ms  比最快的慢\n  1  不留空 · 按行写                32  1 轮        1 轮                      4096        –           –\n  2  不留空 · 按列读                32  32 轮       16 轮                     4096      0.5       4.17×\n  3  每行多留一个 · 按行写          32  1 轮        1 轮                      4220        –           –\n  4  每行多留一个 · 按列读          32  1 轮        1 轮                      4220     0.12       1.00×\n  5  swizzle · 按行写               32  1 轮        1 轮                      4096        –           –\n  6  swizzle · 按列读               32  1 轮        1 轮                      4096    0.125       1.04×\n',
  model: '一个 wave 的 32 个 lane 同一步各要几个 4 字节的字；平均每步要几轮（模型：同一个字只算一次，一轮里每个 bank 送一个字）：\n  #  访问方式               一步几个字  32 个 bank  64 个 bank  用到的 LDS（字节）\n  1  不留空 · 按行写                32  1 轮        1 轮                      4096\n  2  不留空 · 按列读                32  32 轮       16 轮                     4096\n  3  每行多留一个 · 按行写          32  1 轮        1 轮                      4220\n  4  每行多留一个 · 按列读          32  1 轮        1 轮                      4220\n  5  swizzle · 按行写               32  1 轮        1 轮                      4096\n  6  swizzle · 按列读               32  1 轮        1 轮                      4096\n',
}

// ── bank 冲突的模型 ─────────────────────────────────────────────────────────

test('步长的轮数和 hg.banks 一样：32 个 bank 和 64 个 bank 各算一遍（探索二、先猜、检查点里的数）', () => {
  assert.deepEqual(BANK_MODELS, [32, 64])
  const expected = { 0: [1, 1], 1: [1, 1], 2: [2, 1], 32: [32, 16], 33: [1, 1], 34: [2, 1], 36: [4, 2], 40: [8, 4], 48: [16, 8], 64: [32, 32], 65: [1, 1] }
  for (const [p, rounds] of Object.entries(expected)) {
    const got = BANK_MODELS.map((banks) => bankStep(strideWords(Number(p)), banks))
    assert.deepEqual(got.map((s) => s.rounds), rounds, `隔 ${p} 个`)
    assert.ok(got.every((s) => s.ideal === 1), `隔 ${p} 个：32 个 lane 一个字一个，理想都是 1 轮`)
    for (const s of got) {
      assert.equal(s.perBank.length, s.banks)
      assert.equal(Math.max(...s.perBank), s.rounds, '轮数就是挤得最多的那个 bank 要送几个字')
      assert.equal(s.perBank.reduce((a, b) => a + b, 0), s.words)
    }
  }
  // 隔 0 个：32 个 lane 要同一个字，只算一次
  assert.equal(bankStep(strideWords(0), 32).words, 1)
})

test('一个 lane 两个字（检查点一：挨着的 32 个 double）：每个 bank 2 个，排 2 轮，理想也是 2 轮', () => {
  const words = Array.from({ length: LANES }, (_, lane) => [2 * lane, 2 * lane + 1]).flat()
  const step = bankStep(words, 32)
  assert.deepEqual([step.words, step.rounds, step.ideal], [64, 2, 2])
  assert.ok(step.perBank.every((n) => n === 2))
})

test('三种排布：不留空按列读 32 轮（64 个 bank 16 轮），每行多留一个和 swizzle 两个方向都是一轮；用到的 LDS 4096、4220、4096 字节', () => {
  const expected = {
    plain: { write: [1, 1], read: [32, 16], bytes: 4096 },
    padded: { write: [1, 1], read: [1, 1], bytes: 4220 },
    swizzled: { write: [1, 1], read: [1, 1], bytes: 4096 },
  }
  for (const layout of LAYOUTS) {
    const want = expected[layout.id]
    for (const direction of ['write', 'read']) {
      assert.deepEqual(BANK_MODELS.map((banks) => tileRounds(layout, direction, banks).rounds), want[direction], `${layout.name} ${direction}`)
    }
    assert.equal(ldsBytesOf(layout), want.bytes, layout.name)
  }
  // 名字同 Notebook 动手第三段的 layouts，表达式也一样
  for (const layout of LAYOUTS) assert.ok(NOTEBOOK.includes(`"${layout.name}": lambda r, c: ${layout.code}`), layout.name)
})

test('swizzle 每一步都把 32 个格子放进 32 个不同的 bank，而且一格一个字、一个字都不多用（先猜三）', () => {
  const swizzle = LAYOUTS.find((l) => l.id === 'swizzled')
  for (let k = 0; k < TILE; k++) {
    for (const direction of ['write', 'read']) {
      const banks = new Set(tileStep(swizzle, direction, k).map((w) => w % 32))
      assert.equal(banks.size, TILE, `${direction} 第 ${k} 步`)
    }
  }
  const words = new Set()
  for (let r = 0; r < TILE; r++) for (let c = 0; c < TILE; c++) words.add(swizzle.word(r, c))
  assert.equal(words.size, TILE * TILE)
  assert.equal(Math.max(...words), TILE * TILE - 1)
})

test('模型并排的两组：名字同 Notebook 里 hg.banks 打印的表，轮数也一样', () => {
  const printed = [...parseBanksTable(PRINTED.pitches), ...parseBanksTable(PRINTED.layouts)]
  const fromPython = Object.fromEntries(printed.map((row) => [row.name, row]))
  for (const row of [...modelRows('pitches'), ...modelRows('layouts')]) {
    const other = fromPython[row.name]
    assert.ok(other, `hg.banks 的表里没有 ${row.name}`)
    assert.deepEqual([row.rounds32, row.ideal32, row.rounds64, row.ideal64], [other.rounds32, other.ideal32, other.rounds64, other.ideal64], row.name)
  }
  // 动手第二段实测的几种宽度，同 Notebook
  assert.ok(NOTEBOOK.includes(`for p in (${PITCHES.join(', ')})`))
})

test('热力的档位同 hg.banks 的颜色分界：0、1、2、3–4、5–8、9–16、17–32、33 以上', () => {
  const levels = [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64].map(heatLevel)
  assert.deepEqual(levels, [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
})

// ── 贴进来的 hg.banks 表 ───────────────────────────────────────────────────

test('读得懂 hg.banks 打印的两张表：模型、实测和比最快的慢几倍，没有实测的行是 null', () => {
  const pitches = parseBanksTable(PRINTED.pitches)
  assert.deepEqual(pitches.map((r) => r.name), PITCHES.map((p) => `隔 ${p} 个`))
  assert.deepEqual(pitches[0], { name: '隔 32 个', rounds32: 32, ideal32: 1, rounds64: 16, ideal64: 1, ms: 1.6, slowdown: 16 })
  assert.equal(pitches[2].slowdown, 1.3)

  const layouts = parseBanksTable(PRINTED.layouts)
  assert.equal(layouts.length, 6)
  assert.deepEqual(layouts[0], { name: '不留空 · 按行写', rounds32: 1, ideal32: 1, rounds64: 1, ideal64: 1, ms: null, slowdown: null })
  assert.deepEqual(layouts[5], { name: 'swizzle · 按列读', rounds32: 1, ideal32: 1, rounds64: 1, ideal64: 1, ms: 0.125, slowdown: 1.04 })

  // 从 Jupyter 里复制时前后多出来的东西不碍事：说明行、空行、行首的空格、Windows 的换行
  const noisy = `sweep = hg.banks(pitches, measured=reads)\r\n\r\n${PRINTED.pitches.replace(/\n/g, '\r\n')}\r\nBanks(7 种访问)\r\n`
  assert.deepEqual(parseBanksTable(noisy), pitches)
  // 理想不是 1 轮的格子（一个 lane 两个字）
  const two = PRINTED.pitches.replace('32  2 轮        1 轮', '64  4 轮（理想 2）  2 轮（理想 2）')
  assert.deepEqual(parseBanksTable(two)[2], { name: '隔 34 个', rounds32: 4, ideal32: 2, rounds64: 2, ideal64: 2, ms: 0.13, slowdown: 1.3 })
})

test('读不了时说现象、原因和怎么改：没有表头、没传 measured=、格子被改坏', () => {
  const fails = (text, message) => {
    assert.throws(() => parseBanksTable(text), (error) => error instanceof TableError && error.message === message && Boolean(error.reason && error.fix))
  }
  fails('随便一段话', '找不到表头。')
  fails(PRINTED.model, '这张表没有实测。')
  fails(PRINTED.pitches.replace('32 轮       16 轮', '32 轮       十六轮'), '「1」这一行的「64 个 bank」那一格读不懂。')
  fails(PRINTED.pitches.replace('1.6      16.00×', '1.6      很慢'), '「1」这一行的实测读不懂。')
  fails(PRINTED.pitches.split('\n').slice(0, 2).join('\n'), '表里没有数据。')
  fails(PRINTED.layouts.replace(/(\d\.\d+)\s+(\d\.\d+×)/g, '–           –'), '这张表没有实测的数。')
})

// ── 编译样例（参考机器上编的） ──────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差：Notebook 改了这几个 kernel，就要重新生成 samples.json', () => {
  for (const [entry, lines] of Object.entries(SOURCES.hip)) {
    assert.deepEqual(lines, notebookCell('hip', 'hip', `__global__ void ${entry}(`).split('\n'), entry)
  }
  for (const [name, lines] of Object.entries(SOURCES.triton)) {
    assert.deepEqual(lines, notebookCell('python', 'triton', `def ${name}(`).split('\n'), name)
  }
})

test('每一格都和 hg.widths 打印的一样（widthCell 是 _cell 的同一个写法）', () => {
  for (const row of [...Object.values(HIP_WIDTHS), ...Object.values(TRITON_WIDTHS)]) {
    for (const [label, space, direction] of [['读显存', '显存', '读'], ['写显存', '显存', '写'], ['读 LDS', 'LDS', '读'], ['写 LDS', 'LDS', '写']]) {
      assert.equal(widthCell(row, space, direction), row.cells[label])
    }
  }
})

test('正文说的探索一：add_loop 4 字节一条，add4 的循环里 16 字节一条、在路上的读是 4 倍；Triton 对齐时 16 字节一条，错开、长度不齐退回 4 字节、条数 4 倍', () => {
  assert.equal(HIP_WIDTHS.add_loop.cells['读显存'], '4 字节 ×2')
  assert.ok(HIP_WIDTHS.add4.instructions.some((i) => i.op === 'global_load_b128'))
  assert.equal(HIP_WIDTHS.add4.inflight, 4 * HIP_WIDTHS.add_loop.inflight)
  const { aligned, shifted, ragged } = TRITON_WIDTHS
  assert.deepEqual([aligned.cells['读显存'], aligned.cells['写显存']], ['16 字节 ×2', '16 字节 ×1'])
  assert.ok(aligned.instructions.some((i) => i.op === 'buffer_load_b128'))
  for (const row of [shifted, ragged]) {
    assert.deepEqual([row.cells['读显存'], row.cells['写显存']], ['4 字节 ×8', '4 字节 ×4'])
    assert.equal(row.inflight, aligned.inflight)
  }
  // 交互里每种情况几条指令、每条几个字节，要和样例对得上
  for (const cases of Object.values(WIDTH_CASES)) {
    for (const c of cases) {
      const bytes = (c.perLane * 4) / c.pieces
      assert.ok(c.row.instructions.some((i) => i.space === '显存' && i.direction === '读' && i.bytes === bytes), c.id)
    }
  }
})

test('先猜二的两种配置：每条 SIMD 同时在路上的读都是 512 字节；带宽和档案条目里 hg.sweep 打印的一样', () => {
  const { narrow, wide, entry } = WIDE_RUN
  assert.equal(narrow.waves * LANES * TRITON_WIDTHS.four_warps.inflight, 512)
  assert.equal(wide.waves * LANES * TRITON_WIDTHS.aligned.inflight, 512)
  assert.equal(TRITON_WIDTHS.four_warps.cells['读显存'], '4 字节 ×2')
  const lines = archive(entry).cells.filter((c) => c.code.includes('once = hg.sweep('))
    .flatMap((c) => c.outputs.flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : [])))
  for (const p of [narrow, wide]) {
    const hit = lines.find((l) => l.startsWith(`${p.config} `))
    assert.ok(hit && hit.split(/\s+/).includes(p.gbps.toFixed(1)) && hit.split(/\s+/).includes(String(p.ms)), p.config)
  }
})

test('2-6 参考运行的 Triton add_loop 和这一关的是同一份源码（只差注释），样例的读写宽度才说得上那两行实测', () => {
  const strip = (code) => code.split('\n').map((l) => l.replace(/\s*#.*$/, '').trimEnd()).join('\n')
  const kernel = (code) => strip(code.slice(code.indexOf('@triton.jit'), code.indexOf('\ndef add_loop(')))
  const cell = archive(WIDE_RUN.entry).cells.find((c) => c.code.includes('def add_loop_kernel(')).code
  assert.equal(kernel(cell), kernel(notebookCell('python', 'triton', 'def add_loop_kernel(')))
})

test('正文说的探索二、三和挑战：columns 读 LDS 4 字节一条；转置 32 × 32 经过 LDS、读写显存 16 字节一条，tl.store 那一行有异或和等整组', () => {
  assert.equal(HIP_WIDTHS.columns.cells['读 LDS'], '4 字节 ×32')
  assert.equal(HIP_WIDTHS.columns.ldsBytes, 4 * 32 * 64 * 4)
  assert.equal(HIP_WIDTHS.naive.ldsBytes, 0)
  assert.equal(TRITON_WIDTHS.aligned.ldsBytes, 0)
  const { tile32, tile64, naive } = TRITON_WIDTHS
  assert.equal(tile32.ldsBytes, TILE * TILE * 4)
  assert.deepEqual([tile32.cells['读显存'], tile32.cells['写显存']], ['16 字节 ×2', '16 字节 ×2'])
  assert.ok(tile64.cells['写显存'].startsWith('16 字节') && tile64.ldsBytes === 64 * 64 * 4)
  assert.ok(naive.cells['写显存'].startsWith('4 字节'))
  const has = (prefix) => STORE.ops.some((op) => op.startsWith(prefix))
  for (const prefix of ['ds_store_b32', 's_barrier_signal', 's_barrier_wait', 'ds_load_b32', 'buffer_store_b128', 'v_xor_b32']) {
    assert.ok(has(prefix), prefix)
  }
  assert.ok(STORE.line.startsWith('tl.store('))
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).includes(v)))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

test('这一关参考记录里的耗时，和档案条目里 hg.compare、hg.banks 打印的表逐个对得上', () => {
  const { hip, triton } = HERE
  // 动手第一段：每一行的中位数；正文只用两个倍数（add4 对 add_loop、地址错开对对齐），这两个要和「相对」那一列一样
  for (const [{ entry, reads }, code, base, used] of [[hip, 'few = {', 'add_loop', 'add4'], [triton, 'full = triton.cdiv(', '对齐', '地址错开 4 字节']]) {
    const lines = outputLines(entry, code)
    for (const [name, ms] of Object.entries(reads)) hasRow(lines, name, [String(ms)], entry)
    hasRow(lines, used, [`${speedText(reads[base], reads[used])}×`], `${entry} 的倍数`)
  }
  for (const [measured, code] of [[hip.pitches, 'pitches = '], [hip.layouts, 'xor = hg.variant(']]) {
    const rows = parseBanksTable(outputLines(hip.entry, code).join('\n')).filter((r) => r.ms !== null)
    assert.deepEqual(Object.fromEntries(rows.map((r) => [r.name, { ms: r.ms, slowdown: r.slowdown }])), measured, code)
  }
  for (const [{ entry, big, small }, extraCode, extra] of [[hip, 'ways = {', hip.ways], [triton, 'blocks = {', triton.shapes]]) {
    const evidence = outputLines(entry, 'big = hg.compare(')
    for (const table of [big, small]) {
      for (const [name, ms] of Object.entries(table)) hasRow(evidence, name, [String(ms), `${speedText(table.copy, ms)}×`], entry)
    }
    for (const table of [extra.big, extra.small]) {
      for (const [name, ms] of Object.entries(table)) hasRow(outputLines(entry, extraCode), name, [String(ms), `${speedText(table.copy, ms)}×`], `${entry} 的附加单元`)
    }
  }
})

test('「模型和实测并排」默认画参考记录：每一行的模型同 modelRows，实测同 HERE', () => {
  for (const group of ['pitches', 'layouts']) {
    const measured = group === 'pitches' ? HERE.hip.pitches : HERE.hip.layouts
    const rows = referenceRows(group)
    assert.deepEqual(rows.map(({ ms, slowdown, ...model }) => model), modelRows(group).map(({ ms, slowdown, ...model }) => model))
    for (const row of rows) assert.deepEqual({ ms: row.ms, slowdown: row.slowdown }, measured[row.name], row.name)
  }
})

test('正文按参考记录写的说法：隔 34 个慢一截、隔 32 个和隔 64 个差不多；块的顺序管大矩阵，每行多留一个管小矩阵', () => {
  const p = HERE.hip.pitches
  assert.ok(p['隔 34 个'].slowdown > 1.1, '隔 34 个慢一截：对得上 32 个 bank')
  assert.ok(Math.abs(p['隔 32 个'].slowdown / p['隔 64 个'].slowdown - 1) < 0.1, '隔 32 个和隔 64 个差不多慢')
  const vs = (table, name) => table.copy / table[name]
  const { big, small } = HERE.hip.ways
  for (const layout of ['不留空', '每行多留一个']) {
    assert.ok(vs(big, `${layout} · 一行一行`) < 0.8 && vs(big, `${layout} · 对角`) >= 0.8, layout)
  }
  for (const order of ['一行一行', '对角']) {
    assert.ok(vs(small, `不留空 · ${order}`) < 0.7 && vs(small, `每行多留一个 · ${order}`) >= 0.7, order)
  }
  for (const { big: b, small: s } of [HERE.hip, HERE.triton]) assert.ok(vs(b, 'mine') >= 0.8 && vs(s, 'mine') >= 0.7)
  const shapes = HERE.triton.shapes
  for (const name of ['32 × 32，4 个 wave', '64 × 64，8 个 wave', '128 × 128，8 个 wave']) {
    assert.ok(vs(shapes.big, name) < 0.5 && vs(shapes.small, name) >= 0.7, name)
  }
  assert.ok(vs(shapes.big, '32 × 512，8 个 wave') >= 0.8)
})

// ── 大纲和术语 ────────────────────────────────────────────────────────────

test('这一关在大纲里是分路线的真卡关卡，已经上线，三条星级规则都在', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.equal(stage.gpu, true)
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  assert.equal(stage.lab.stars.length, 3)
})

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { evaluateStars } from '../../docs/course/lab.ts'
import { exerciseById } from '../../docs/course/outline.ts'
import {
  EXERCISE_ID, H, HERE, IMAGE, NOTEBOOK, TAPS, W, bytesOf, copiesOf, flopsOf, gemmShape, im2col, im2colCounts, pixelOf, speedText,
  windowOf,
} from '../../docs/dungeon/implicit-gemm-conv/im2col.ts'

/**
 * 副本「卷积（implicit GEMM）」题目里的小图（scenes/Im2colWindow.vue 按 im2col.ts 画）：3 × 3 窗口怎样展开成 A 的一行、
 * 现算地址时读 x 的哪里。窗口或地址算错了，小图、矩阵和句子会跟着错，Notebook 里的 A 也就对不上 F.conv2d。
 * 这道题参考记录里的数（HERE）逐个核对档案原文，正文按这些数写的说法也查一遍（星级规则在 outline.json 的 lab.stars）。
 */

const PAGE = readFileSync(new URL('../../docs/dungeon/implicit-gemm-conv/index.md', import.meta.url), 'utf8')

/** 直接照卷积的定义算：y[p][q] = Σ_{r,s} x[p + r − 1][q + s − 1] · w[r][s]，出了图像的 x 当 0。 */
function directConv(image, kernel, h = H, w = W) {
  return Array.from({ length: h * w }, (_, m) => {
    const p = Math.floor(m / w)
    const q = m % w
    let sum = 0
    for (let r = 0; r < 3; r++) {
      for (let s = 0; s < 3; s++) {
        const row = p + r - 1
        const col = q + s - 1
        if (row >= 0 && row < h && col >= 0 && col < w) sum += image[row * w + col] * kernel[r * 3 + s]
      }
    }
    return sum
  })
}

test('角上的输出像素：窗口 9 格里 5 格出了图像补 0，读到的是 1、2、5、6；中间的像素 9 格都在图里', () => {
  assert.deepEqual(windowOf(0).map((tap) => tap.value), [0, 0, 0, 0, 1, 2, 0, 5, 6])
  assert.deepEqual(windowOf(0).filter((tap) => !tap.inside).map((tap) => [tap.row, tap.col]),
    [[-1, -1], [-1, 0], [-1, 1], [0, -1], [1, -1]])
  assert.deepEqual(windowOf(5).map((tap) => tap.value), [1, 2, 3, 5, 6, 7, 9, 10, 11])
  // 地址同 kernel 里的 ((n · H + ih) · W + iw) · C + c，这里 n = c = 0、C = 1
  assert.deepEqual(windowOf(5).map((tap) => tap.address), [0, 1, 2, 4, 5, 6, 8, 9, 10])
  assert.deepEqual(pixelOf(14), { p: 3, q: 2 })
  assert.throws(() => pixelOf(16), /没有第 16 个/)
})

test('A 乘一个 3 × 3 的卷积核，就是照定义算的卷积：每个输出像素的 9 格对上卷积核的 9 个数', () => {
  const kernel = [2, -1, 0, 3, 5, -2, 1, 0, -3]
  const a = im2col()
  const product = a.map((row) => row.reduce((sum, v, k) => sum + v * kernel[k], 0))
  assert.deepEqual(product, directConv(IMAGE, kernel))
  // 只取中间那一格（k = 4）就是 1 × 1 卷积：A 的这一列正好是 x 本身（TODO 原样的 kernel 算的就是它）
  assert.deepEqual(a.map((row) => row[4]), [...IMAGE])
})

test('1 × 1 的图：周围 8 格全是补的 0，只读中间那一格就是对的（TODO 原样的两种 1 × 1 形状碰巧通过）', () => {
  const taps = windowOf(0, [7], 1, 1)
  assert.deepEqual(taps.filter((tap) => tap.inside).map((tap) => tap.k), [4])
  const kernel = [1, 2, 3, 4, 5, 6, 7, 8, 9]
  assert.deepEqual(directConv([7], kernel, 1, 1), [7 * kernel[4]])
  // 只有一行的图（Notebook 的 1 × 300）就不行了：左右两格还在图里
  assert.deepEqual(windowOf(1, [1, 2, 3], 1, 3).filter((tap) => tap.inside).map((tap) => tap.k), [3, 4, 5])
})

test('展开以后 A 有 16 × 9 = 144 个数，44 个是补的 0；中间的像素被抄 9 遍，角上的 4 遍，合起来正好 100 遍', () => {
  assert.deepEqual(im2colCounts(), { cells: H * W * TAPS, zeros: 44, pixels: H * W })
  assert.equal(copiesOf(5), 9)
  assert.equal(copiesOf(0), 4)
  assert.equal(copiesOf(1), 6)
  const total = IMAGE.reduce((sum, _, pixel) => sum + copiesOf(pixel), 0)
  assert.equal(total, im2colCounts().cells - im2colCounts().zeros)
})

test('Notebook 的数：M = 64 × 56 × 56 = 200704、K = 9 × 64 = 576，约 148 亿次浮点运算；A 是 x 的 9 倍，220.5 MiB', () => {
  assert.deepEqual(gemmShape(), { M: 200704, N: NOTEBOOK.K, K: 576 })
  assert.equal(flopsOf(), 2 * 200704 * 64 * 576)
  assert.equal(Math.round(flopsOf() / 1e8), 148)
  const bytes = bytesOf()
  const MiB = 2 ** 20
  assert.equal(bytes.a, 9 * bytes.x)
  assert.equal(bytes.x / MiB, 24.5)
  assert.equal(bytes.a / MiB, 220.5)
  assert.equal(bytes.y, bytes.x)  // 64 个通道进、64 个通道出
})

// ── 实测：这道题的参考记录 ────────────────────────────────────────────────

const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** 档案条目里第 nth 个以 code 开头的单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth].outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).includes(v)))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

/** hg.trace 打印的「label：启动了 ……，GPU 忙了 ……」和下面那张 kernel 表（列之间至少两个空格）：{ busy, rows }。 */
function traceOf(lines, label) {
  const start = lines.findIndex((l) => l.startsWith(`${label}：启动了`))
  assert.ok(start >= 0, `找不到 ${label} 的 trace`)
  const rows = []
  for (const line of lines.slice(start + 1)) {
    if (!line.trim()) break
    const cols = line.trim().split(/\s{2,}/)
    if (cols.length === 6 && /^\d+$/.test(cols[0])) rows.push({ op: cols[1], kernel: cols[2], us: cols[4], share: cols[5] })
  }
  return { busy: lines[start].split('GPU 忙了 ')[1], rows }
}

test('这道题参考记录里的耗时和 kernel 表，和档案条目里 hg.trace、hg.compare 打印的逐个对得上', () => {
  for (const route of ['hip', 'triton']) {
    const { entry, trace, compare, board } = HERE[route]
    // 动手「展开要多搬多少」：F.conv2d、先展开再乘两行的 trace，同一个单元里 hg.compare 的中位数
    const handsOn = outputLines(entry, 'im2col_mm = lambda')
    for (const label of ['torch', 'im2col']) assert.deepEqual(traceOf(handsOn, label), trace[label], `${entry} 的 ${label}`)
    for (const [name, ms] of Object.entries(compare)) hasRow(handsOn, name, [String(ms), `${speedText(compare.torch, ms)}×`], `${entry} 的动手`)
    // 交成绩那张表，「相对 torch」那一列也对得上；凭证里的测量项（全精度）取 4 位有效数字，同表里打印的
    const lines = outputLines(entry, 'out = torch.empty(64, 56, 56, 64')
    for (const [name, ms] of Object.entries(board)) hasRow(lines, name, [String(ms), `${speedText(board.torch, ms)}×`], entry)
    const { metrics } = archive(entry).credential
    assert.deepEqual(['torch_ms', 'im2col_ms', 'median_ms'].map((k) => Number(metrics[k].toPrecision(4))), [board.torch, board.im2col, board.mine])
  }
})

test('正文按参考记录写的说法：参考解两条路线都是三颗星；抄出 A 的那个 kernel 最慢；MIOpen 的卷积前面有两个 elementwise', () => {
  const { stars } = exerciseById(EXERCISE_ID).lab
  const [, star2, star3] = stars.map((star) => star.rule.gte)
  const ratio = (table, name, base = 'torch') => table[base] / table[name]
  for (const { entry, trace, compare, board } of [HERE.hip, HERE.triton]) {
    assert.deepEqual(evaluateStars(stars, archive(entry).credential), [true, true, true], entry)
    assert.ok(ratio(board, 'mine', 'im2col') >= star2 && ratio(board, 'mine') >= star3, entry)
    // 页面按这个顺序取：F.conv2d 先两个 elementwise、再 MIOpen；先展开再乘是补 0 两个、抄出 A、矩阵乘
    assert.deepEqual(trace.torch.rows.map((r) => r.kernel), [
      'elementwise_kernel_manual_unroll', 'elementwise_kernel_manual_unroll', 'miopenSp3AsmConvFury_v4_6_0_gfx12_1536v…',
    ])
    assert.deepEqual(trace.im2col.rows.map((r) => r.op), ['aten::pad', 'aten::pad', 'aten::reshape', 'aten::matmul'])
    const times = trace.im2col.rows.map((r) => Number(r.us))
    assert.equal(Math.max(...times), times[2], `${entry}：抄出 A 的那个最慢，比矩阵乘还慢`)
    // trace 记下的那一遍，F.conv2d 的 GPU 时间比同一个单元里 hg.compare 的中位数长
    assert.ok(trace.torch.busy.endsWith(' µs') && parseFloat(trace.torch.busy) / 1000 > compare.torch, entry)
  }
  assert.ok(ratio(HERE.hip.board, 'mine') < 1, 'HIP 版的参考解比 F.conv2d 慢一点')
  assert.ok(ratio(HERE.triton.board, 'mine') > 2, 'Triton 版的参考解比 F.conv2d 快一倍多')
  for (const kernel of new Set(HERE.hip.trace.torch.rows.map((r) => r.kernel))) assert.ok(PAGE.includes(`\`${kernel}\``), kernel)
})

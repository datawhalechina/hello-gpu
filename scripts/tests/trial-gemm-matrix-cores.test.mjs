import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { evaluateStars } from '../../docs/course/lab.ts'
import { stageById } from '../../docs/course/outline.ts'
import {
  BOOST_MHZ, CUS, FORMATS, HERE, HIP_LINES, HIP_ROWS, HIP_WMMA, KERNELS, LANES, LIBRARIES, LONG, MM16, PER_CLOCK, PER_LANE,
  CARD_FP16_MATRIX, ROOF, SIZE, SOURCES, STAGE_ID, STORE_CHOICES, TOOLS, TORCH_STORES, TRITON_FORMATS, TRITON_LAYOUT,
  TRITON_LINES, TRITON_ONE, TRITON_ROWS, TRITON_WMMA, TableError, abSlot, accountOf, cSlot, dSlot, errorText, formatById,
  gpuopenSlot, groupsOf, intensityOf, isaSlot, kRangeText, laneHolds, maxOf, minSubnormalOf, opCount, opsStarting,
  parseCompareTable, peakOf, roundTo, spacingAtOne, speedText, storedText, vgprCount, wmmaOperands,
} from '../../docs/trial/gemm-matrix-cores/matrix.ts'
import { textOf } from './textOf.mjs'

/**
 * 3-8 GEMM 二：WMMA 的数据布局（ISA 7.12.2 节）、格式的舍入和范围（ISA 7.5 节，核对 PyTorch 的 .to()）、峰值（GPUOpen 的
 * 每时钟吞吐和产品页）、Notebook 里每种写法的账、读者贴进来的 hg.compare 表，编译样例和实测数据的取法（06 第 7 节；
 * 星级规则在 outline.json 的 lab.stars，求值器的样例在 docs/course/lab-rules.fixtures.json）。样例由
 * scripts/course/matrix-samples.py 在参考机器上生成：「正文说的……」几条查的是页面上写的说法在样例里还成立，样例换了、
 * 说法不成立时，改正文。这一关参考记录里的数（HERE）逐个核对档案原文，正文按这些数写的说法也查一遍。
 */

const NOTEBOOK = readFileSync(new URL('../../notebooks/src/trial/gemm-matrix-cores.md', import.meta.url), 'utf8')
const PAGE = readFileSync(new URL('../../docs/trial/gemm-matrix-cores/index.md', import.meta.url), 'utf8')
const GLOSSARY = JSON.parse(readFileSync(new URL('../../docs/course/glossary.json', import.meta.url), 'utf8'))
const archive = (entry) => JSON.parse(readFileSync(new URL(`../../docs/lab/data/${entry}.json`, import.meta.url), 'utf8'))

/** Notebook 源文件里 lang、这条路线、含有 marker 的代码块（同 matrix-samples.py 的取法）。 */
function notebookCell(lang, route, marker) {
  for (const m of NOTEBOOK.matchAll(/^```(\w+)([^\n]*)\n([\s\S]*?)^```\s*$/gm)) {
    if (m[1] === lang && m[2].includes(`route=${route}`) && m[3].includes(marker)) return m[3].replace(/\n$/, '')
  }
  throw new Error(`Notebook 里没有 ${route} 路线含有「${marker}」的 ${lang} 代码块`)
}

const range = (n) => Array.from({ length: n }, (_, i) => i)
const key16 = (s) => `${s.lane}/${s.vgpr}/${s.half}`

/**
 * 照硬件的规矩算一条 WMMA（ISA 7.12.2 节）：A、B 按 aOrder、bOrder 放进寄存器（[lane][vgpr][half]），硬件再按 isaSlot 认
 * 每个位置是第几个 K，按 K 相乘相加。用来核对页面上「K 的编号为什么可以不一样」那一段。
 */
function wmmaAsHardware(a, b, aOrder, bOrder = aOrder) {
  const load = (order, value) => {
    const regs = range(LANES).map(() => range(4).map(() => [Number.NaN, Number.NaN]))
    for (const x of range(SIZE)) {
      for (const k of range(SIZE)) {
        const s = abSlot(order, x, k)
        regs[s.lane][s.vgpr][s.half] = value(x, k)
      }
    }
    return regs
  }
  const ra = load(aOrder, (i, k) => a[i][k])
  const rb = load(bOrder, (j, k) => b[k][j])
  return range(SIZE).map((i) => range(SIZE).map((j) => range(SIZE).reduce((sum, k) => {
    const sa = isaSlot(i, k)
    const sb = isaSlot(j, k)
    return sum + ra[sa.lane][sa.vgpr][sa.half] * rb[sb.lane][sb.vgpr][sb.half]
  }, 0)))
}

// ── 数据布局 ─────────────────────────────────────────────────────────────

test('D 的排法同 ISA 7.12.2 节和 hg.fragments 的 isa_place：每个 lane 的每个 VGPR 正好拿一个数', () => {
  const seen = new Set()
  for (const r of range(SIZE)) {
    for (const c of range(SIZE)) {
      const s = dSlot(r, c)
      // hello_gpu/matrix.py：isa_place(row, col) = ((row // 8) * 16 + col, row % 8)
      assert.deepEqual(s, { lane: Math.floor(r / 8) * 16 + c, vgpr: r % 8 })
      seen.add(`${s.lane}/${s.vgpr}`)
    }
  }
  assert.equal(seen.size, LANES * PER_LANE)
  // 先猜的答案：D[10][3] 在 lane 19 的第 2 个 VGPR
  assert.deepEqual(dSlot(10, 3), { lane: 19, vgpr: 2 })
})

test('A、B 的两种 K 编号都把 256 个数一对一放进 32 个 lane × 4 个 VGPR × 两半；lane i 和 i + 16 拿第 i 行', () => {
  for (const order of ['gpuopen', 'isa']) {
    const seen = new Set()
    for (const i of range(SIZE)) {
      for (const k of range(SIZE)) {
        const s = abSlot(order, i, k)
        assert.equal(s.lane % 16, i, `${order} A[${i}][${k}]`)
        assert.ok(s.vgpr >= 0 && s.vgpr < 4)
        seen.add(key16(s))
      }
    }
    assert.equal(seen.size, LANES * 4 * 2, order)
  }
  // GPUOpen 的写法：lane 0–15 拿前 8 个 K；ISA 的表：lane 0–15 拿第 0–3、8–11 个
  const ks = (order, lane) => laneHolds(lane, order).a.map((h) => h.col)
  assert.equal(kRangeText(ks('gpuopen', 3)), '第 0–7 个')
  assert.equal(kRangeText(ks('gpuopen', 19)), '第 8–15 个')
  assert.equal(kRangeText(ks('isa', 3)), '第 0–3、8–11 个')
  assert.equal(kRangeText(ks('isa', 19)), '第 4–7、12–15 个')
  // ISA 7.12.2 节的表：16 位 A 的 lane {col[2], row[3:0]}、vgpr {col[3], col[1]}、startPosn col[0]
  assert.deepEqual(isaSlot(5, 13), { lane: 16 + 5, vgpr: 2 + 0, half: 1 })
  // Notebook 的 one_wmma 照 GPUOpen 的写法读：half8 的第 e 个是 A[i][8h + e]，在第 e ÷ 2 个 VGPR 的第 e % 2 半
  assert.match(notebookCell('hip', 'hip', '__global__ void one_wmma('), /af\[e\] = a\[i \* K \+ 8 \* h \+ e\];/)
  assert.deepEqual(gpuopenSlot(3, 8 + 5), { lane: 19, vgpr: 2, half: 1 })
})

test('照硬件的规矩算一条 WMMA：A、B 按同一种顺序放，D = A·B；一边换了顺序就错', () => {
  let seed = 7
  const rand = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) % 9 - 4
  const a = range(SIZE).map(() => range(SIZE).map(rand))
  const b = range(SIZE).map(() => range(SIZE).map(rand))
  const exact = range(SIZE).map((i) => range(SIZE).map((j) => range(SIZE).reduce((sum, k) => sum + a[i][k] * b[k][j], 0)))
  assert.deepEqual(wmmaAsHardware(a, b, 'isa'), exact)
  assert.deepEqual(wmmaAsHardware(a, b, 'gpuopen'), exact)
  assert.notDeepEqual(wmmaAsHardware(a, b, 'gpuopen', 'isa'), exact)
})

test('A、B 对调（Triton 的 isTranspose）：每个 lane 拿的 A、B 不变，C 换成一行上连着的 8 个数', () => {
  for (const lane of range(LANES)) {
    const plain = laneHolds(lane, 'gpuopen')
    const swapped = laneHolds(lane, 'gpuopen', true)
    assert.deepEqual(swapped.a, plain.a)
    assert.deepEqual(swapped.b, plain.b)
    const h = Math.floor(lane / 16)
    assert.deepEqual(swapped.c.map((x) => [x.row, x.col, x.vgpr]), range(8).map((e) => [lane % 16, 8 * h + e, e]))
    // 照写时是一列上的 8 个数
    assert.deepEqual(plain.c.map((x) => [x.row, x.col, x.vgpr]), range(8).map((e) => [8 * h + e, lane % 16, e]))
  }
  assert.deepEqual(cSlot(true, 3, 10), { lane: 16 + 3, vgpr: 2 })
})

test('检查点第一题：GPUOpen 的写法下，D 的第 j 列和 B 的第 j 列在同一个 lane 的同一个位置', () => {
  for (const r of range(SIZE)) {
    for (const j of range(SIZE)) {
      const d = dSlot(r, j)
      const b = gpuopenSlot(j, r) // B[k = r][j]：half8 的第 k % 8 个
      assert.equal(d.lane, b.lane)
      assert.equal(d.vgpr, 2 * b.vgpr + b.half)
    }
  }
})

// ── 格式 ─────────────────────────────────────────────────────────────────

test('存数和 PyTorch 的 .to() 一样（E4M3 超出范围时 PyTorch 饱和到 448，页面写存不下）', () => {
  const values = TORCH_STORES.values
  for (const id of ['FP16', 'BF16', 'FP8', 'BF8']) {
    const f = formatById(id)
    values.forEach((v, i) => {
      const torch = TORCH_STORES[id][i]
      const mine = roundTo(f, v)
      if (typeof torch === 'string') {
        assert.equal(mine.value, torch === 'inf' ? Infinity : -Infinity, `${id} ${v}`)
        assert.ok(mine.overflow)
      } else if (mine.value === null) {
        assert.equal(id, 'FP8', `${id} ${v}`)
        assert.ok(Math.abs(v) > maxOf(f) && Math.abs(torch) === maxOf(f), `${id} ${v}：PyTorch 是 ${torch}`)
      } else {
        assert.equal(mine.value, torch, `${id} ${v}`)
      }
    })
  }
  // 正文和先猜用到的几个：70000 存成 FP16 是 inf、BF16 是 70144；1.001 存成 FP16 是 1.0009766、BF16 是 1
  assert.equal(roundTo(formatById('FP16'), 70000).value, Infinity)
  assert.equal(roundTo(formatById('BF16'), 70000).value, 70144)
  assert.equal(storedText(roundTo(formatById('FP16'), 1.001).value), '1.0009766')
  assert.equal(roundTo(formatById('BF16'), 1.001).value, 1)
  assert.equal(roundTo(formatById('FP8'), 1000.3).value, null)
  for (const v of STORE_CHOICES) assert.ok(TORCH_STORES.values.includes(v), `「存哪个数」的 ${v} 要在 PyTorch 核对过的数里`)
  assert.throws(() => roundTo(formatById('INT8'), 1))
})

test('范围和 ISA 7.5 节的表对得上：最大的数、最小的次正规数；1 附近的间隔是 2 的负尾数位数次方', () => {
  const f = (id) => formatById(id)
  assert.equal(maxOf(f('FP16')), 65504)
  assert.equal(maxOf(f('FP8')), 448)
  assert.equal(maxOf(f('BF8')), 57344)
  assert.equal(maxOf(f('BF16')), (2 - 2 ** -7) * 2 ** 127)
  assert.equal(maxOf(f('FP32')), (2 - 2 ** -23) * 2 ** 127)
  assert.equal(Number(minSubnormalOf(f('FP16')).toPrecision(6)), 5.96046e-8)
  assert.equal(minSubnormalOf(f('FP8')), 0.001953125)
  assert.equal(Number(minSubnormalOf(f('BF8')).toPrecision(6)), 1.52588e-5)
  assert.deepEqual(['FP16', 'BF16', 'FP8', 'BF8'].map((id) => spacingAtOne(f(id))), [2 ** -10, 2 ** -7, 2 ** -3, 2 ** -2])
  assert.deepEqual(FORMATS.map((x) => x.wmma), [false, true, true, true, true, true])
})

test('峰值：GPUOpen 的每时钟吞吐 × 64 个 CU × 加速频率 和产品页对得上；每短一半，峰值翻一倍', () => {
  const rdna4 = PER_CLOCK.at(-1)
  assert.equal(CUS, 64)
  assert.equal(BOOST_MHZ, 2970)
  const rx = formatById('FP16').peak.value
  assert.ok(Math.abs(peakOf(rdna4.fp16) - rx) / rx < 0.01, String(peakOf(rdna4.fp16)))
  assert.ok(Math.abs(peakOf(rdna4.int8) - formatById('INT8').peak.value) < 1)
  // 产品页：FP8 的峰值是 FP16 的两倍（四舍五入到整数的 TFLOPS），E5M2、E4M3 写的是同一个数
  assert.equal(Math.round(formatById('FP8').peak.value / rx), 2)
  assert.equal(formatById('BF8').peak, formatById('FP8').peak)
  assert.equal(rdna4.bf16, rdna4.fp16)
  assert.deepEqual(PER_CLOCK.map((g) => g.fp16), [256, 512, 1024])
})

test('2-4 参考记录的两次 torch.mm 和档案原文对得上：FP16 1.091 ms、126 TFLOPS，是 FP32 的 8.2 倍', () => {
  const entry = archive(MM16.entry)
  const cell = entry.cells.find((c) => c.code.includes('mm16'))
  const text = cell.outputs.map((o) => o.text ?? '').join('\n')
  assert.match(text, new RegExp(`^mm16\\s+1365\\s+${MM16.ms}\\s+${MM16.tflops}\\s.*${(MM16.ofRoof * 100).toFixed(1)}%`, 'm'))
  assert.ok(cell.code.includes(`${MM16.n}, ${MM16.n}`) && cell.code.includes('torch.half'))
  assert.equal((ROOF.mm.ms / MM16.ms).toFixed(1), '8.2')
  assert.equal(CARD_FP16_MATRIX.value, 195)
  assert.equal(Math.round((MM16.tflops / CARD_FP16_MATRIX.value) * 100), 65)
})

// ── 编译样例 ─────────────────────────────────────────────────────────────

test('样例的源码和 Notebook 一字不差', () => {
  for (const entry of ['one_wmma', 'wmma_naive', 'wmma_lds', 'mine']) {
    assert.equal(SOURCES.hip[entry].join('\n'), notebookCell('hip', 'hip', `__global__ void ${entry}(`), entry)
  }
  assert.equal(SOURCES.triton.join('\n'), notebookCell('python', 'triton', 'def matmul_kernel('))
})

test('页面上的写法和 Notebook 对得上：一组几个线程、Triton 的三种块、hg.compare 里的名字', () => {
  assert.deepEqual(Object.fromEntries(Object.entries(HIP_ROWS).map(([k, v]) => [k, v.block])),
    { one_wmma: 32, wmma_naive: 32, wmma_lds: 128, mine: 32 })
  assert.match(NOTEBOOK, /"wmma_naive": wmma_naive\.prepare\(a, b, out=fresh\(\), block=32\)/)
  assert.match(NOTEBOOK, /"wmma_lds": wmma_lds\.prepare\(a, b, out=fresh\(\), block=128\)/)
  const configs = notebookCell('python', 'triton', 'configs = {')
  const found = [...configs.matchAll(/"([^"]+)": dict\(BM=(\d+), BN=(\d+), BK=(\d+), num_warps=(\d+)(?:, num_stages=(\d+))?\)/g)]
  assert.deepEqual(found.map((m) => m[1]), KERNELS.triton.map((k) => k.name))
  for (const [, name, bm, bn, bk, warps, stages] of found) {
    const row = TRITON_ROWS[name]
    assert.deepEqual([row.BM, row.BN, row.BK, row.warps, row.stages], [bm, bn, bk, warps, stages ?? '1'].map(Number), name)
  }
  assert.match(NOTEBOOK, /hg\.compare\(\{"rocBLAS": rocblas, "hipBLASLt": hipblaslt, \*\*rounds\.timings\}, flops=2 \* n\*\*3\)/)
})

test('正文说的探索一（HIP）：A 一条 global_load_b128，B 8 条 2 字节的读，一条 WMMA；D 8 个 VGPR，A、B 各 4 个，C 是常数 0', () => {
  const one = HIP_LINES.one_wmma
  assert.equal(opCount(one.loadA, 'global_load_b128'), 1)
  assert.equal(opsStarting(one.loadB, 'global_load'), 8)
  assert.equal(opCount(one.loadB, 'global_load_d16_b16') + opCount(one.loadB, 'global_load_d16_hi_b16'), 8)
  assert.equal(opsStarting(one.wmma, 'v_wmma'), 1)
  const ops = wmmaOperands(HIP_WMMA.one_wmma)
  assert.equal(ops.op, 'v_wmma_f32_16x16x16_f16')
  assert.deepEqual([vgprCount(ops.d), vgprCount(ops.a), vgprCount(ops.b), ops.c], [8, 4, 4, '0'])
  // wmma_naive 写回 D 的一列：8 条 2 字节的写，写 VGPR 的低 16 位或高 16 位
  const store = HIP_LINES.wmma_naive.store
  assert.equal(opsStarting(store, 'global_store'), 8)
  assert.equal(opCount(store, 'global_store_b16') + opCount(store, 'global_store_d16_hi_b16'), 8)
})

test('正文说的探索一（Triton）：RDNA4 的 WMMA 布局、A、B 对调、每个 lane 拿 K 方向 8 个数；A 经 ds_bpermute，B 经 LDS；写回一条 16 字节', () => {
  assert.equal(TRITON_LAYOUT.version, 2)
  assert.equal(TRITON_LAYOUT.isTranspose, true)
  assert.deepEqual(TRITON_LAYOUT.kWidth, [8])
  assert.match(TRITON_LAYOUT.text, /^#ttg\.amd_wmma<\{version = 2, isTranspose = true/)
  assert.equal(wmmaOperands(TRITON_WMMA).op, 'v_wmma_f32_16x16x16_f16')
  const one = TRITON_LINES[TRITON_ONE]
  assert.equal(opCount(one.loadA, 'buffer_load_b128'), 1)
  assert.ok(opCount(one.loadA, 'ds_bpermute_b32') > 0)
  assert.equal(opCount(one.loadB, 'ds_store_b128'), 1)
  assert.equal(opsStarting(one.loadB, 'ds_load_u16'), 8)
  assert.equal(opsStarting(one.dot, 'v_wmma'), 1)
  assert.equal(opCount(one.store, 'buffer_store_b128'), 1)
})

test('正文说的探索二：Triton 的 BF16、FP8、BF8 各是一条 WMMA；BF16 最大的数', () => {
  assert.deepEqual(TRITON_FORMATS.BF16.wmma, ['v_wmma_f32_16x16x16_bf16'])
  assert.deepEqual(TRITON_FORMATS.FP8.wmma, ['v_wmma_f32_16x16x16_fp8_fp8'])
  assert.deepEqual(TRITON_FORMATS.BF8.wmma, ['v_wmma_f32_16x16x16_bf8_bf8'])
  assert.equal(textOf(storedText(maxOf(formatById('BF16')))), '3.3895314 × 10³⁸')
})

test('正文说的探索三：账同 hg.tiles(dtype=torch.float16)，wmma_lds 每个 wave 读 2 + 2 份、做 4 条，Triton 的 wave 怎么排', () => {
  assert.equal(intensityOf(16, 16), 8)
  assert.equal(intensityOf(64, 64), 32)
  const [naive, lds] = KERNELS.hip.map((k) => accountOf(k))
  assert.deepEqual([naive.aFrags, naive.bFrags, naive.wmmas, naive.aUses], [1, 1, 1, 1])
  assert.deepEqual([lds.aFrags, lds.bFrags, lds.wmmas, lds.aUses, lds.bUses, lds.accVgprs], [2, 2, 4, 2, 2, 32])
  // 汇编里：wmma_lds 每圈 4 条 ds_load_b128、4 条 WMMA，B 凑齐 8 个数一条 ds_store_b128；LDS 4 KB；都没有溢出
  const L = HIP_LINES.wmma_lds
  assert.equal(opCount(L.compute, 'ds_load_b128'), lds.aFrags + lds.bFrags)
  assert.equal(opsStarting(L.compute, 'v_wmma'), lds.wmmas)
  assert.equal(opCount(L.storeB, 'ds_store_b128'), 1)
  assert.equal(opsStarting(L.storeB, 'global_load'), 8)
  assert.equal(HIP_ROWS.wmma_lds.lds, 4096)
  for (const row of [...Object.values(HIP_ROWS), ...Object.values(TRITON_ROWS)]) assert.equal(row.scratch, 0)
  // Triton：64 × 64 的 4 个 wave 排成 2 × 2，K 走 32 时一个 wave 8 条 WMMA，都在 tl.dot 那一行
  const t64 = accountOf(KERNELS.triton[1])
  assert.deepEqual([t64.aFrags, t64.bFrags, t64.wmmas], [2, 2, 4])
  assert.equal(opsStarting(TRITON_LINES['64×64 · 4 个 wave'].dot, 'v_wmma'), t64.wmmas * (TRITON_ROWS['64×64 · 4 个 wave'].BK / 16))
  const t128 = accountOf(KERNELS.triton[2])
  assert.deepEqual([TRITON_ROWS['128×128 · 8 个 wave'].waveGrid.m, TRITON_ROWS['128×128 · 8 个 wave'].waveGrid.n], [2, 4])
  assert.deepEqual([t128.aFrags, t128.bFrags, t128.wmmas], [4, 2, 8])
  // 挑战的长矩阵：输出 1024 × 1024，64 × 64 的块 256 组，128 × 128 的 64 组
  assert.equal(groupsOf(64, 64, LONG.M, LONG.N), 256)
  assert.equal(groupsOf(128, 128, LONG.M, LONG.N), 64)
})

test('编译样例和这一关的参考运行用的是同一个编译器、同一版 PyTorch', () => {
  for (const route of ['hip', 'triton']) {
    const { software } = archive(HERE[route].entry).environment
    assert.ok(TOOLS.hip.includes(`HIP ${software.hip}`), route)
    assert.equal(TOOLS.triton, `Triton ${software.triton.split('+')[0]}`, route)
    assert.equal(TOOLS.torch, `PyTorch ${software.torch}`, route)
  }
})

// ── 实测：这一关的参考记录 ────────────────────────────────────────────────

/** 档案条目里第 nth 个以 code 开头的单元。 */
const cellOf = (entry, code, nth = 0) => archive(entry).cells.filter((c) => c.code.startsWith(code))[nth]

/** 这个单元打印的各行。 */
const outputLines = (entry, code, nth = 0) => cellOf(entry, code, nth).outputs
  .flatMap((o) => (typeof o.text === 'string' ? o.text.split('\n') : []))

/** 表里以 name 开头、后面跟着这些数的那一行（hg.compare 打印的表：名字在前，几列数在后）。 */
const hasRow = (lines, name, values, what) => {
  // 倍数是用表里 4 位有效数字的耗时算的，和全精度算的最后一位可以差 1
  const same = (cell, v) => cell === v || (v.endsWith('×') && cell.endsWith('×') && Math.abs(parseFloat(cell) - parseFloat(v)) < 0.0101)
  const hit = lines.find((l) => l.startsWith(`${name} `) && values.every((v) => l.slice(name.length).split(/\s+/).some((cell) => same(cell, v))))
  assert.ok(hit, `${what}：找不到「${name}」那一行有 ${values.join('、')}`)
}

const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

test('这一关参考记录里的数，和档案条目里 hg.formats、hg.blas、hg.compare 打印的逐个对得上', () => {
  // 探索二：hg.formats（HIP 版这一次；Triton 版跑的是同一段代码）。六种都乘得了：没有「不支持」，表下面没有报错
  const { formats } = HERE.hip
  const start = `n = ${formats.n}\n`
  assert.equal(cellOf(HERE.triton.entry, start).code, cellOf(HERE.hip.entry, start).code)
  assert.match(cellOf(HERE.hip.entry, start).code, /hg\.formats\(x, y\)/)
  const printed = outputLines(HERE.hip.entry, start)
  assert.ok(printed[0].includes(`A 是 ${formats.n} × ${formats.n}，B 是 ${formats.n} × ${formats.n}`))
  assert.ok(printed.every((l) => !l.includes('不支持') && !l.includes('乘不了')), '六种都乘得了')
  assert.deepEqual(Object.keys(formats.rows), FORMATS.map((f) => f.id))
  for (const [id, { error, ms }] of Object.entries(formats.rows)) {
    const cells = printed.map((l) => l.trim()).find((l) => l.startsWith(`${id} `)).split(/\s+/)
    const at = cells.indexOf(String(ms))
    assert.ok(at > 0 && Number(cells[at - 1]) === error, `${id}：相对误差 ${error}、中位数 ${ms} ms`)
    assert.equal(cells.at(-1), `${speedText(formats.rows.FP32.ms, ms)}×`, `${id} 比 FP32 快几倍`)
  }
  const extras = { hip: 'ways = {"wmma_naive"', triton: 'configs = {"16×16×16' }
  for (const route of ['hip', 'triton']) {
    const { entry, libraries, blas, big, long, ways } = HERE[route]
    // 动手第三段：hg.blas 进去时打印的库和版本；hg.compare 那张表（名字同 BlasBench 的行），相对 rocBLAS 那一列也对得上
    const board = outputLines(entry, 'c = torch.empty(n, n')
    for (const [name, version] of Object.entries(libraries)) {
      assert.ok(board.some((l) => l.startsWith(`torch.mm 用 ${name} ${version}（`)), `${entry}：hg.blas 打印的 ${name}`)
    }
    assert.deepEqual(Object.keys(blas), [...LIBRARIES, ...KERNELS[route].map((k) => k.name)])
    for (const [name, { ms, tflops }] of Object.entries(blas)) {
      hasRow(board, name, [String(ms), tflops.toFixed(2), `${speedText(blas.rocBLAS.ms, ms)}×`], `${entry} 的动手第三段`)
    }
    // 拿证据：第二个以 big = hg.compare 开头的单元（第一个是「直接算」）；相对 torch 那一列也对得上
    const evidence = outputLines(entry, 'big = hg.compare(', 1)
    for (const table of [big, long]) {
      for (const [name, ms] of Object.entries(table)) hasRow(evidence, name, [String(ms), `${speedText(table.torch, ms)}×`], `${entry} 的拿证据`)
    }
    const extra = outputLines(entry, extras[route])
    for (const table of [ways.big, ways.long]) {
      for (const [name, ms] of Object.entries(table)) hasRow(extra, name, [String(ms), `${speedText(table.torch, ms)}×`], `${entry} 的附加单元`)
    }
  }
})

test('正文里拆开比的两张表：每一行写的块、wave 数和档案里的代码对得上；参考解就是挑战里的 mine', () => {
  // Triton：| 128 × 128 × 64（参考解） | 8 | 2 | {{ vs(T.ways.big, '…') }} | {{ vs(T.ways.long, '…') }} |
  const configs = cellOf(HERE.triton.entry, 'configs = {"16×16×16').code
  const mine = cellOf(HERE.triton.entry, 'def mine(').code
  const tritonRows = [...PAGE.matchAll(/^\| (\d+) × (\d+) × (\d+)(（参考解）)? \| (\d+) \| (\d+) \| \{\{ vs\(T\.ways\.big, '([^']+)'\) \}\} \| \{\{ vs\(T\.ways\.long, '([^']+)'\) \}\} \|$/gm)]
  assert.deepEqual(tritonRows.map((m) => m[7]), Object.keys(HERE.triton.ways.big).filter((name) => name !== 'torch'))
  for (const [, bm, bn, bk, isRef, warps, stages, name, same] of tritonRows) {
    assert.equal(same, name)
    const m = new RegExp(`"${escape(name)}": dict\\(BM=(\\d+), BN=(\\d+), BK=(\\d+), num_warps=(\\d+)(?:, num_stages=(\\d+))?\\)`).exec(configs)
    assert.deepEqual([bm, bn, bk, warps, stages], [m[1], m[2], m[3], m[4], m[5] ?? '1'], name)
    if (isRef) assert.ok(mine.includes(`BM=${bm}, BN=${bn}, BK=${bk}, num_warps=${warps}, num_stages=${stages}`), name)
  }
  // HIP：| 64 × 64，A 一次读 16 字节 | 4 | {{ vs(H.ways.big, '…') }} | {{ vs(H.ways.long, '…') }} |；一个 wave 32 个线程
  const ways = cellOf(HERE.hip.entry, 'ways = {"wmma_naive"').code
  const mineBlock = Number(/^mine_block = (\d+)/.exec(cellOf(HERE.hip.entry, 'mine_block = ').code)[1])
  const hipRows = [...PAGE.matchAll(/^\| [^|]+ \| (\d+) \| \{\{ vs\(H\.ways\.big, '([^']+)'\) \}\} \| \{\{ vs\(H\.ways\.long, '([^']+)'\) \}\} \|$/gm)]
  assert.deepEqual(hipRows.map((m) => m[2]), Object.keys(HERE.hip.ways.big).filter((name) => name !== 'torch'))
  for (const [, waves, name, same] of hipRows) {
    assert.equal(same, name)
    const block = new RegExp(`"${escape(name)}": \\((\\w+), (\\w+)\\)`).exec(ways)[2]
    assert.equal(Number(waves) * LANES, block === 'mine_block' ? mineBlock : Number(block), name)
  }
  // HIP 参考解：一组 8 个 wave 算 128 × 128，K 一圈走 16，每个线程每圈逐个读 B 一列上的 8 个数
  const hipMine = cellOf(HERE.hip.entry, '%%hip mine ').code
  assert.equal(mineBlock, 8 * LANES)
  assert.ok(hipMine.includes('constexpr int BM = 128; constexpr int BN = 128;') && hipMine.includes('k0 += 16'))
  assert.match(hipMine, /for \(int e = 0; e < 8; \+\+e\) vb\[e\] = .*b\[\(kb \+ e\) \* N \+ n\]/)
  assert.match(hipMine, /if \(vec\) \{ if \(r < M && ka < K\) va = \*\(const half8\*\)/)
})

test('正文按参考记录写的说法：六种格式差多少；两个库差不多、写法到库的几成；参考解三颗星，几种写法各过哪条线', () => {
  const stars = stageById(STAGE_ID).lab.stars
  const [STAR2, STAR3] = [stars[1].rule.gte, stars[2].rule.gte]
  const vs = (table, name) => table.torch / table[name]
  // 探索二：尾数每少一位，误差大约翻一倍；FP8、BF8 比 FP16 快七八成，INT8 比 FP8 慢一些
  const F = HERE.hip.formats.rows
  const order = ['FP16', 'BF16', 'FP8', 'BF8'].map(formatById)
  for (let i = 1; i < order.length; i++) {
    const [a, b] = [order[i - 1], order[i]]
    const perBit = (F[b.id].error / F[a.id].error) ** (1 / (a.bits.man - b.bits.man))
    assert.ok(perBit > 1.5 && perBit < 2.5, `${a.id} → ${b.id}：每少一位，误差 × ${perBit}`)
  }
  assert.equal(textOf(errorText(F.FP16.error)), '3.6 × 10⁻⁴')
  for (const id of ['FP8', 'BF8']) assert.ok(F.FP16.ms / F[id].ms > 1.65 && F.FP16.ms / F[id].ms < 1.85, id)
  assert.ok(F.INT8.ms > F.FP8.ms && F.INT8.ms < F.FP16.ms)
  // 动手第三段（rocBLAS 的耗时 ÷ 这一行的）：HIP 两个库差不多，wmma_lds 比 wmma_naive 快、不到库的四成；Triton 两个库差不多，块越大越快
  const { hip, triton } = HERE
  const ofLib = (run, name) => run.blas.rocBLAS.ms / run.blas[name].ms
  assert.ok(Math.abs(ofLib(hip, 'hipBLASLt') - 1) < 0.05)
  assert.ok(hip.blas.wmma_naive.ms / hip.blas.wmma_lds.ms > 2 && ofLib(hip, 'wmma_lds') < 0.4)
  assert.ok(Math.abs(ofLib(triton, 'hipBLASLt') - 1) < 0.05)
  const [t16, t64, t128] = KERNELS.triton.map((k) => k.name)
  assert.equal(t16, TRITON_ONE)
  assert.ok(ofLib(triton, t128) > ofLib(triton, t64) && ofLib(triton, t64) > ofLib(triton, t16))
  // 挑战：两条路线的参考解都是三颗星（按大纲的规则判档案里的凭证）；HIP 的长矩阵三成多，Triton 的比 torch.mm 还快
  for (const route of ['hip', 'triton']) {
    const { big, long, entry } = HERE[route]
    assert.deepEqual(evaluateStars(stars, archive(entry).credential), [true, true, true], route)
    assert.ok(vs(big, 'mine') >= STAR2 && vs(long, 'mine') >= STAR3, route)
  }
  assert.ok(vs(hip.long, 'mine') >= 0.3 && vs(hip.long, 'mine') < 0.4)
  assert.ok(vs(triton.long, 'mine') > 1)
  // HIP 拆开比：A 一次读 16 字节，两张表都快了一倍多；换成 128 × 128，大矩阵过了 ★2 的线，长矩阵只多了一点
  const w = hip.ways
  const [slow, a16, ref] = ['64×64 · 逐个读', '64×64 · A 一次 16 字节', '128×128 · A 一次 16 字节（参考解）']
  for (const table of [w.big, w.long]) assert.ok(table[slow] / table[a16] > 2)
  assert.ok(vs(w.big, a16) < STAR2 && vs(w.big, ref) >= STAR2)
  assert.ok(vs(w.long, a16) >= STAR3 && vs(w.long, ref) / vs(w.long, a16) < 1.1)
  assert.ok(vs(w.long, ref) >= 0.3 && vs(w.long, ref) < 0.4)
  // Triton 几种配置：64 × 64 × 32 两条线都过、大矩阵只高一点；128 × 256 大矩阵最快，长矩阵比两种 128 × 128 都慢，组数比 CU 少
  const t = triton.ways
  const configs = Object.keys(t.big).filter((name) => name !== 'torch')
  const small = '64×64×32 · 4 个 wave'
  assert.ok(vs(t.big, small) >= STAR2 && vs(t.big, small) < STAR2 + 0.05 && vs(t.long, small) >= STAR3)
  const wide = '128×256×32 · 8 个 wave · 2 级'
  assert.equal(configs.reduce((a, b) => (vs(t.big, b) > vs(t.big, a) ? b : a)), wide)
  for (const name of ['128×128×32 · 8 个 wave · 2 级', '128×128×64 · 8 个 wave · 2 级']) assert.ok(vs(t.long, wide) < vs(t.long, name), name)
  assert.ok(groupsOf(128, 256, LONG.M, LONG.N) < CUS)
})

// ── 读者贴进来的 hg.compare 表 ───────────────────────────────────────────

/** 照 hg.compare 的打印方式拼一张表（pandas 的 to_string：名字左对齐，几列数右对齐）。 */
function compareTable(rows, { peak = true, note = false } = {}) {
  const head = ['中位数 ms', 'p10 ms', 'p90 ms', '算力 TFLOPS', ...(peak ? ['占峰值算力'] : []), '相对 rocBLAS']
  const lines = [`${' '.repeat(24)}${head.join('  ')}`]
  for (const [name, ms, tflops] of rows) {
    const cells = [ms, ms * 0.99, ms * 1.01].map((x) => x.toPrecision(4))
    cells.push(tflops.toFixed(2))
    if (peak) cells.push(`${((tflops / 195) * 100).toFixed(1)}%`)
    cells.push(`${(rows[0][1] / ms).toFixed(2)}×`)
    lines.push(`${name.padEnd(24)}${cells.join('  ')}`)
  }
  if (note) lines.push('（还没有这张卡的实测峰值，所以没有占峰值的比例：2-4 关运行 hg.peak() 之后就有了）')
  return lines.join('\n')
}

test('hg.compare 的表读得出名字（可以有空格）、中位数和算力', () => {
  const rows = [['rocBLAS', 0.2049, 83.85], ['hipBLASLt', 0.1612, 106.6], ['16×16 · 1 个 wave', 2.1, 8.18], ['64×64 · 4 个 wave', 0.61, 28.2]]
  for (const options of [{}, { peak: false, note: true }]) {
    const parsed = parseCompareTable(compareTable(rows, options))
    assert.deepEqual(parsed.map((r) => r.name), rows.map((r) => r[0]))
    assert.deepEqual(parsed.map((r) => r.ms), rows.map((r) => Number(r[1].toPrecision(4))))
    assert.deepEqual(parsed.map((r) => r.tflops), rows.map((r) => r[2]))
  }
})

test('hg.compare 的表读不了时说清现象、原因和怎么改', () => {
  const problem = (text) => {
    try {
      parseCompareTable(text)
    } catch (error) {
      assert.ok(error instanceof TableError)
      assert.ok(error.reason && error.fix)
      return error.message
    }
    assert.fail('应该读不了')
  }
  assert.match(problem('rocBLAS 0.2 0.2 0.2'), /没找到表头/)
  assert.match(problem(compareTable([]).split('\n')[0]), /表头下面没有数/)
  assert.match(problem(compareTable([['rocBLAS', 0.2, 80]]).replace(/ 80\.00/, '')), /读不懂/)
  assert.match(problem(compareTable([['rocBLAS', 0.2, 80], ['rocBLAS', 0.3, 50]])), /出现了两次/)
  assert.match(problem(compareTable([['rocBLAS', 0.2, 80]]).replace('0.2000', '-0.2')), /中位数读不懂/)
})

// ── 关卡 ─────────────────────────────────────────────────────────────────

test('这一关是分路线的真卡关卡，已经上线；任务卡的星级从 lab.stars 读，三个新术语首次出现在这一关、页面上都有概念卡', () => {
  const stage = stageById(STAGE_ID)
  assert.equal(stage.routes, 'split')
  assert.ok(stage.status === 'draft' || stage.status === 'ready')
  const stars = stage.lab.stars
  assert.equal(stars.length, 3)
  assert.deepEqual(stars[1].rule.ratio, ['torch_ms', 'median_ms'])
  assert.deepEqual(stars[2].rule.ratio, ['long_torch_ms', 'long_median_ms'])
  assert.match(PAGE, /^newTerms: \[wmma, matrix-fragment, mixed-precision\]$/m)
  for (const term of ['wmma', 'matrix-fragment', 'mixed-precision']) {
    assert.equal(GLOSSARY[term].links[0], STAGE_ID, term)
    assert.ok(PAGE.includes(`<ConceptCard term="${term}"`), term)
  }
  // 页面上链到的已有术语，都把这一关登记进了 links
  for (const term of ['vgpr', 'lds', 'cross-lane', 'intermediate-representation', 'tiling', 'register-tiling', 'arithmetic-intensity']) {
    assert.ok(PAGE.includes(`(/handbook/#${term})`), term)
    assert.ok(GLOSSARY[term].links.includes(STAGE_ID), term)
  }
  // 两条路线的交互：数据布局和账、实测并排各放一份
  for (const scene of ['WmmaLayout', 'BlasBench']) {
    assert.ok(PAGE.includes(`<${scene} route="hip" />`) && PAGE.includes(`<${scene} route="triton" />`), scene)
  }
})

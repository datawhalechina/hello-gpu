import assert from 'node:assert/strict'
import test from 'node:test'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES, HARDWARE_SOURCES, PENDING } from '../../docs/course/hardware.ts'
import { stageById } from '../../docs/course/outline.ts'
import {
  BOOK, KINDS, LEVELS, N, PARTS, factsOf, numbersOf, partsAt, stepPart,
} from '../../docs/trial/rdna4-microarch/microarch.ts'
import {
  INSTRS, LATENCY, NAIVE_ORDER, busyPercent, hazardsOf, passesOf, programOf, simulate, sleepCycles,
} from '../../docs/trial/rdna4-microarch/issue.ts'
import {
  ANSWER_CODE, BEST_CYCLES, BEST_ORDER, MERGED_ORDER, START_ORDER, STAR_LABELS, TARGET_CYCLES,
  explainHazard, fullProgram, judge, loadsSplit, moveLine, normalizeOrder, runOrder,
} from '../../docs/trial/rdna4-microarch/challenge.ts'

/** 3-1 RDNA4 微架构深入：剖面图的参数和出处、发射模型的规则、挑战的星级判定（06 第 7 节）。 */

const RX = HARDWARE_DEVICES[DEFAULT_DEVICE_ID].params
const { km: LS, load: LV } = LATENCY

function* permutations(items) {
  if (items.length <= 1) {
    yield [...items]
    return
  }
  for (let i = 0; i < items.length; i++) {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)]
    for (const p of permutations(rest)) yield [items[i], ...p]
  }
}

// ── 剖面图的参数 ──────────────────────────────────────────────────────────

test('几份官方资料互相对得上：lane 数、按两排算的 FP32 峰值、寄存器文件、L0 总量', () => {
  // 产品页（CU 数、流处理器、峰值、频率）、ISA（WGP、CU、SIMD32 的结构）、HC2025（每条 SIMD 的部件）、
  // 规格表（VGPR File、SGPR File）是四份独立的出处，乘出来对上，说明参数没有抄错。
  assert.equal(N.cus * N.simdsPerCu * N.lanes, RX.streamProcessors.value)
  assert.ok(Math.abs(N.peakTflops - RX.peakFp32.value) < 0.05, `${N.peakTflops} 和产品页的 ${RX.peakFp32.value} 对不上`)
  assert.equal(N.vgprPerWgp, RX.vgprFile.value)
  assert.equal(N.sgprPerWgp, RX.sgprFile.value)
  assert.equal(N.l0Sum, RX.l0Total.value * 1024)
  // 192 KB 的 VGPR 排成 1536 行：ISA 3.3.2.1 节提到的「每条 SIMD 有 1536 个 VGPR 的设备」。
  assert.equal(N.vgprRows, 1536)
  assert.deepEqual(
    { wgps: N.wgps, simdsPerWgp: N.simdsPerWgp, wgpsPerEngine: N.wgpsPerEngine, fmaPerSimd: N.fmaPerSimd },
    { wgps: 32, simdsPerWgp: 4, wgpsPerEngine: 8, fmaPerSimd: 64 },
  )
})

test('同一架构的 R9700：按两排算的峰值也和它的产品页对得上', () => {
  const r9700 = HARDWARE_DEVICES['ai-pro-r9700'].params
  const peak = (r9700.cuCount.value * N.simdsPerCu * N.fmaPerSimd * 2 * r9700.boostClock.value) / 1e6
  assert.ok(Math.abs(peak - r9700.peakFp32.value) < 0.05, `${peak} 和 ${r9700.peakFp32.value} 对不上`)
})

test('缺了结构参数就报错，不画一张错的图', () => {
  const broken = { ...BOOK, params: { ...BOOK.params, vgprPerSimd: { ...BOOK.params.vgprPerSimd, value: PENDING } } }
  assert.throws(() => numbersOf(broken), /vgprPerSimd/)
})

test('每个部件：编号不重复，参数都在 hardware.json 里、都有出处，文字里没有 undefined、NaN', () => {
  assert.equal(new Set(PARTS.map((p) => p.id)).size, PARTS.length)
  const kinds = new Set(KINDS.map((k) => k.value))
  for (const part of PARTS) {
    assert.ok(kinds.has(part.kind), `${part.id} 的大类 ${part.kind} 不在图例里`)
    assert.doesNotMatch(JSON.stringify(part), /undefined|NaN/, part.id)
    for (const fact of factsOf(part)) {
      assert.notEqual(fact.text, PENDING, `${part.id} 的 ${fact.key} 还是待实测`)
      assert.ok(fact.from && fact.url?.startsWith('https://') && fact.where, `${part.id} 的 ${fact.key} 缺出处`)
      assert.ok(Object.values(HARDWARE_SOURCES).some((s) => s.url === fact.url))
    }
    if (part.zoom) assert.ok(LEVELS.some((l) => l.value === part.zoom), `${part.id} 剖开到的层不存在`)
    if (part.more) assert.ok(stageById(part.more), `${part.id} 的 more 指向的关卡不在大纲里`)
  }
  assert.throws(() => factsOf({ ...PARTS[0], params: ['noSuchParam'] }), /noSuchParam/)
})

test('三层都有部件；芯片能剖开到 WGP，WGP 能剖开到 SIMD', () => {
  for (const level of LEVELS) assert.ok(partsAt(level.value).length >= 5, level.value)
  assert.equal(partsAt('chip').find((p) => p.zoom)?.zoom, 'wgp')
  assert.equal(partsAt('wgp').find((p) => p.zoom)?.zoom, 'simd')
  // 硬件落点（outline.json）都在图上：标量与向量单元、寄存器文件、LDS、各级缓存（含 Infinity Cache）。
  const ids = PARTS.map((p) => p.id)
  for (const id of ['salu', 'valu', 'vgpr', 'sgpr', 'lds', 'l0', 'scache', 'icache', 'l2', 'infinity']) assert.ok(ids.includes(id), id)
})

test('方向键在一层里换部件：到头回到另一头，Home / End 跳到两端，别的键不动', () => {
  const ids = partsAt('simd').map((p) => p.id)
  assert.equal(stepPart('simd', ids[0], 'ArrowRight'), ids[1])
  assert.equal(stepPart('simd', ids[0], 'ArrowDown'), ids[1])
  assert.equal(stepPart('simd', ids[0], 'ArrowLeft'), ids[ids.length - 1])
  assert.equal(stepPart('simd', ids[ids.length - 1], 'ArrowRight'), ids[0])
  assert.equal(stepPart('simd', ids[3], 'Home'), ids[0])
  assert.equal(stepPart('simd', ids[3], 'End'), ids[ids.length - 1])
  assert.equal(stepPart('simd', ids[3], 'Enter'), ids[3])
  // 不在这一层的编号：从第一个算起
  assert.equal(stepPart('simd', 'l2', 'ArrowRight'), ids[1])
})

// ── 发射模型 ─────────────────────────────────────────────────────────────

test('一个 wave：周期数照规则算得出来（读参数等一趟，读显存等几趟）', () => {
  // 起点：两条 s_load 在第 1、2 个周期发出，第 2 + LS 个周期参数到齐；之后算地址、读 x，等它回来再读 y、再等。
  assert.equal(simulate(programOf(NAIVE_ORDER), { waveSize: 32, waves: 1 }).cycles, 5 + LS + 2 * LV)
  // 两次读连着发，只等一趟显存；地址再挪到等参数前面，又省一个周期。
  assert.equal(runOrder(MERGED_ORDER).cycles, 6 + LS + LV)
  assert.equal(runOrder(BEST_ORDER).cycles, 5 + LS + LV)
})

test('一个 wave 按程序顺序发；访存发出去不等结果，等待指令才让它睡着', () => {
  const program = programOf(NAIVE_ORDER)
  const run = simulate(program, { waveSize: 32, waves: 1 })
  const [wave] = run.waves
  for (let i = 1; i < program.length; i++) assert.ok(wave.issuedAt[i] >= wave.issuedAt[i - 1], `第 ${i + 1} 条比前一条先发`)
  // global_load 发出的下一个周期，紧跟着的等待就让它睡着，睡到这次读回来
  const lx = NAIVE_ORDER.indexOf('lx')
  const asleep = wave.cells.slice(wave.issuedAt[lx], wave.issuedAt[lx] + LV - 1)
  assert.deepEqual(new Set(asleep.map((c) => JSON.stringify(c))), new Set([JSON.stringify({ kind: 'sleep', counter: 'load' })]))
  assert.equal(wave.issuedAt[NAIVE_ORDER.indexOf('w1')], wave.issuedAt[lx] + LV)
  // 一个 wave 独占 SIMD：不是在发，就是在睡
  assert.equal(sleepCycles(wave), run.cycles - run.busy)
  assert.equal(wave.finish, run.cycles)
})

test('wave64：向量运算和向量访存发两遍，标量指令、s_endpgm 一遍，等待不占周期（ISA 2.1 节）', () => {
  const program = programOf(NAIVE_ORDER)
  const r32 = simulate(program, { waveSize: 32, waves: 1 })
  const r64 = simulate(program, { waveSize: 64, waves: 1 })
  const two = program.filter((i) => i.unit === 'valu' || i.unit === 'vmem').length
  const one = program.filter((i) => i.unit === 'smem' || i.unit === 'flow').length
  assert.equal(r32.busy, two + one)
  assert.equal(r64.busy, 2 * two + one)
  assert.deepEqual(r64.slots, { salu: 0, smem: r32.slots.smem, valu: 2 * r32.slots.valu, vmem: 2 * r32.slots.vmem, flow: r32.slots.flow })
  for (const instr of program) {
    const vector = instr.unit === 'valu' || instr.unit === 'vmem'
    assert.equal(passesOf(instr, 32), instr.unit === 'wait' ? 0 : 1, instr.id)
    assert.equal(passesOf(instr, 64), instr.unit === 'wait' ? 0 : vector ? 2 : 1, instr.id)
  }
  // 两遍连着发；访存在第二遍发完才开始计时，计数器只记一条（计的是指令条数，不是线程数）。
  const [wave] = r64.waves
  const lx = NAIVE_ORDER.indexOf('lx')
  const t = wave.issuedAt[lx]
  assert.deepEqual([wave.cells[t - 1], wave.cells[t]], [
    { kind: 'issue', at: lx, pass: 1, passes: 2 },
    { kind: 'issue', at: lx, pass: 2, passes: 2 },
  ])
  assert.equal(wave.issuedAt[NAIVE_ORDER.indexOf('w1')], t + 1 + LV)
})

test('几个 wave 抢一条 SIMD：每个周期最多发一条，同时准备好时先住进来的先发', () => {
  const program = programOf(NAIVE_ORDER)
  const run = simulate(program, { waveSize: 32, waves: 4 })
  assert.equal(run.simd.length, run.cycles)
  // 第 1 个周期大家都准备好了：W0 发，其余三个记「没轮到」
  assert.equal(run.simd[0], 0)
  assert.deepEqual(run.waves.slice(1).map((w) => w.cells[0].kind), ['ready', 'ready', 'ready'])
  // 每个周期至多一个 wave 在发，发的那个就是 simd 里记的那个
  for (let c = 0; c < run.cycles; c++) {
    const issuing = run.waves.flatMap((w, i) => (w.cells[c].kind === 'issue' ? [i] : []))
    assert.deepEqual(issuing, run.simd[c] < 0 ? [] : [run.simd[c]], `第 ${c + 1} 个周期`)
  }
  // 每个 wave 的活一样多，四个 wave 的总活是一个 wave 的四倍
  const single = simulate(program, { waveSize: 32, waves: 1 })
  assert.equal(run.busy, 4 * single.busy)
  assert.ok(run.cycles < 2 * single.cycles, '等待叠在一起：四个 wave 远不到四倍时间')
  assert.equal(busyPercent(run), Math.round((run.busy / run.cycles) * 100))
})

test('住的 wave 越多，总周期不减少、SIMD 发指令的比例不降低（同一段程序）', () => {
  const program = programOf(NAIVE_ORDER)
  for (const waveSize of [32, 64]) {
    let last = null
    for (const waves of [1, 2, 4, 8]) {
      const run = simulate(program, { waveSize, waves })
      if (last) {
        assert.ok(run.cycles >= last.cycles, `wave${waveSize}、${waves} 个 wave 的总周期变少了`)
        assert.ok(run.busy / run.cycles >= last.busy / last.cycles, `wave${waveSize}、${waves} 个 wave 的占比降低了`)
      }
      last = run
    }
  }
})

test('程序不以 s_endpgm 结束就报错；wave 数不规整时按整数算，至少 1 个', () => {
  assert.throws(() => simulate(programOf(['p0', 'wk']), { waveSize: 32, waves: 1 }), /s_endpgm/)
  const program = programOf(NAIVE_ORDER)
  assert.equal(simulate(program, { waveSize: 32, waves: 2.7 }).waves.length, 2)
  assert.equal(simulate(program, { waveSize: 32, waves: 0 }).waves.length, 1)
  assert.equal(simulate(program, { waveSize: 32, waves: Number.NaN }).waves.length, 1)
})

test('读错检查：没写就读、访存没等回来就读都查得出来；向量读按顺序回来，等到 1 就够第一条（ISA 5.7 节的例子）', () => {
  assert.deepEqual(hazardsOf(programOf(NAIVE_ORDER)), [])
  // v_lshlrev_b32 挪到读 x 后面：读 x 时 v1 还没写
  const late = hazardsOf(fullProgram(['wk', 'lx', 'a0', 'ly', 'w1', 'w2', 'ad', 'st']))
  assert.deepEqual(late[0], { at: 3, reg: 'v1', kind: 'late', writer: 4 })
  // 读 x 挪到等参数前面：地址可能还没到（x[i] 本身后面等到了，不算错）
  const early = hazardsOf(fullProgram(['a0', 'lx', 'wk', 'ly', 'w1', 'w2', 'ad', 'st']))
  assert.deepEqual(early.map((h) => [h.reg, h.kind]), [['s4', 'unwaited'], ['s5', 'unwaited']])
  // 加法挪到两条等待前面
  const unwaited = hazardsOf(fullProgram(['wk', 'a0', 'lx', 'ly', 'ad', 'w1', 'w2', 'st']))
  assert.deepEqual(unwaited.map((h) => h.reg), ['v2', 'v3'])

  const waitOne = { ...INSTRS.w1, id: 'w1x', wait: { counter: 'load', count: 1 } }
  const useX = { ...INSTRS.ad, id: 'useX', reads: ['v2'] }
  const useY = { ...INSTRS.ad, id: 'useY', reads: ['v3'] }
  const base = programOf(['p0', 'p1', 'wk', 'a0', 'lx', 'ly'])
  assert.deepEqual(hazardsOf([...base, waitOne, useX, INSTRS.end]), [], '两条读之后等到 1：第一条回来了')
  assert.equal(hazardsOf([...base, waitOne, useY, INSTRS.end]).length, 1, '等到 1 时，第二条可能还在路上')
  // 标量读乱序回来：等到 1 不算数
  const kmOne = { ...INSTRS.wk, id: 'wk1', wait: { counter: 'km', count: 1 } }
  assert.equal(hazardsOf([INSTRS.p0, INSTRS.p1, kmOne, ...programOf(['a0', 'lx', 'w1', 'end'])]).length, 2)
})

// ── 挑战 ─────────────────────────────────────────────────────────────────

test('穷举中间八行的全部顺序：结果对的周期只有四档，★2、★3 就是两档的分界', () => {
  const byCycles = new Map()
  let correct = 0
  for (const order of permutations(START_ORDER)) {
    if (hazardsOf(fullProgram(order)).length) {
      assert.deepEqual(judge(order).earned, [false, false, false])
      continue
    }
    correct += 1
    const { cycles } = runOrder(order)
    byCycles.set(cycles, (byCycles.get(cycles) ?? 0) + 1)
    // ★2 等价于「两次读之间没有夹着等待」，★3 再加上「地址算在等参数前面」
    assert.equal(cycles <= TARGET_CYCLES, !loadsSplit(order), order.join(' '))
    if (cycles <= TARGET_CYCLES) assert.equal(cycles === BEST_CYCLES, order.indexOf('a0') < order.indexOf('wk'), order.join(' '))
  }
  assert.equal(correct, 56)
  assert.deepEqual([...byCycles.keys()].sort((a, b) => a - b), [BEST_CYCLES, TARGET_CYCLES, BEST_CYCLES + LV - 1, TARGET_CYCLES + LV - 1])
  assert.equal(Math.min(...byCycles.keys()), BEST_CYCLES)
  assert.equal(byCycles.get(BEST_CYCLES), 24)
})

test('起点、两次读一起等、周期最少：各拿几颗星，下一步写清还差什么', () => {
  const start = judge(START_ORDER)
  assert.deepEqual(start.earned, [true, false, false])
  assert.match(start.next, /两趟显存/)
  assert.equal(start.cycles, runOrder(START_ORDER).cycles)

  const merged = judge(MERGED_ORDER)
  assert.deepEqual(merged.earned, [true, true, false])
  assert.match(merged.next, /还能少 1 个/)
  assert.match(merged.next, /v_lshlrev_b32/)

  const best = judge(BEST_ORDER)
  assert.deepEqual(best.earned, [true, true, true])
  assert.equal(best.error, undefined)

  assert.match(STAR_LABELS[1], new RegExp(`${TARGET_CYCLES} 个周期`))
  assert.match(STAR_LABELS[2], new RegExp(`${BEST_CYCLES} 个周期`))
})

test('结果不对时一颗星都不给，错误说明写成「现象 + 原因 + 怎么改」，改法只用挪', () => {
  for (const order of [
    ['wk', 'lx', 'a0', 'ly', 'w1', 'w2', 'ad', 'st'],
    ['a0', 'lx', 'wk', 'ly', 'w1', 'w2', 'ad', 'st'],
    ['wk', 'a0', 'lx', 'ly', 'ad', 'w1', 'w2', 'st'],
    ['wk', 'a0', 'lx', 'ly', 'w1', 'w2', 'st', 'ad'],
  ]) {
    const verdict = judge(order)
    assert.deepEqual(verdict.earned, [false, false, false], order.join(' '))
    const { symptom, cause, fix } = verdict.error
    assert.ok(symptom && cause && fix, order.join(' '))
    assert.match(fix, /挪/)
    assert.equal(verdict.next, fix)
  }
  // 每一种读错都说得出来：行号从 1 数，和页面上的程序一致
  const program = fullProgram(['wk', 'a0', 'lx', 'ly', 'ad', 'w1', 'w2', 'st'])
  const problem = explainHazard(program, hazardsOf(program)[0])
  assert.match(problem.symptom, /第 7 行的 v_add_f32 读 v2/)
  assert.match(problem.fix, /第 5 行和第 7 行之间/)
})

test('草稿坏了回到起点；挪一行到头时不动；看答案给的是周期最少的完整程序', () => {
  assert.deepEqual(normalizeOrder(null), START_ORDER)
  assert.deepEqual(normalizeOrder(['wk']), START_ORDER)
  assert.deepEqual(normalizeOrder([...START_ORDER.slice(1), 'wk']), [...START_ORDER.slice(1), 'wk'])
  assert.deepEqual(normalizeOrder([...START_ORDER.slice(0, 7), 'wk']), START_ORDER, '有重复')
  assert.deepEqual(normalizeOrder([...START_ORDER.slice(0, 7), 'p0']), START_ORDER, '混进了固定的行')

  assert.deepEqual(moveLine(START_ORDER, 0, -1), START_ORDER)
  assert.deepEqual(moveLine(START_ORDER, START_ORDER.length - 1, 1), START_ORDER)
  assert.deepEqual(moveLine(['a', 'b', 'c'], 1, -1), ['b', 'a', 'c'])
  assert.deepEqual(moveLine(['a', 'b', 'c'], 1, 1), ['a', 'c', 'b'])

  const lines = ANSWER_CODE.split('\n')
  assert.equal(lines.length, fullProgram(BEST_ORDER).length)
  assert.equal(lines[0], 's_load_b128 s[4:7], s[0:1], 0x0')
  assert.equal(lines.at(-1), 's_endpgm')
  assert.deepEqual(judge(BEST_ORDER).earned, [true, true, true])
})

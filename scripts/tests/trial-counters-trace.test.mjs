import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { KINDS as ISA_KINDS, sampleOf } from '../../docs/trial/read-isa/isa.ts'
import {
  ASM_NAMES, COUNTERS, HERE, HIP_FILE, KINDS, RUN, StatsError, TRACE, asmOf, countKind, cyclesText, kindOf, loopSpan, median,
  parseStats, referenceOf, runsAt, sourceLabel, sourceLine, summarize, verdictOf,
} from '../../docs/trial/counters-trace/trace.ts'
import { textOf } from './textOf.mjs'

/**
 * 3-3 硬件计数器与指令追踪：三个交互用的数据和规则（06 第 7 节；星级规则在 outline.json 的 lab.stars，求值器的样例在
 * docs/course/lab-rules.fixtures.json）。samples.json 由 scripts/course/trace-samples.py 从实验档案馆里这一关的参考
 * 运行生成：「和档案条目对得上」几条查的是样例和条目来自同一次运行；「正文说的……」几条查的是页面上写死的说法在数据里
 * 还成立，数据换了、说法不成立时，改正文。
 */

const ROOT = new URL('../../', import.meta.url)
const read = (url) => readFileSync(url, 'utf8')
const HEADER = 'Codeobj,Vaddr,Instruction,Hitcount,Latency,Stall,Idle,Source'
const close = (actual, expected, what) => assert.ok(Math.abs(actual - expected) < 1e-9, `${what}：${actual} ≠ ${expected}`)
const ENTRY = JSON.parse(read(new URL(`docs/lab/data/${RUN.entry}.json`, ROOT)))
/** 档案条目里代码以 prefix 开头的那个单元打印的文字。 */
const printed = (prefix) => {
  const cell = ENTRY.cells.find((c) => c.code?.startsWith(prefix))
  assert.ok(cell, `档案条目 ${RUN.entry} 里没有以「${prefix}」开头的单元`)
  return cell.outputs.filter((o) => o.kind === 'text').map((o) => o.text).join('\n')
}

// ── 样例和档案条目对得上 ────────────────────────────────────────────────────

test('汇编样例的源码和 Notebook 一字不差：Notebook 改了 kernel，就要重新生成 samples.json', () => {
  const notebook = read(new URL('notebooks/src/trial/counters-trace.md', ROOT))
  const cells = [...notebook.matchAll(/^```hip\n([\s\S]*?)^```\s*$/gm)].map((m) => m[1].replace(/\n$/, ''))
  for (const name of ASM_NAMES) {
    const cell = cells.find((body) => body.includes(`__global__ void ${name}(`))
    assert.ok(cell, `Notebook 里没有 ${name}`)
    assert.deepEqual(asmOf(name).source, cell.split('\n'), name)
  }
})

test('指令追踪的样例和档案条目里 hg.thread_trace 打印的对得上：追踪到几个 wave、每个 wave 的周期、按类别', () => {
  const text = printed('add_trace = hg.thread_trace(vector_add')
  const s = summarize(TRACE.rows)
  assert.ok(text.includes(`追踪到 ${s.waves} 个 wave`), `档案里没有「追踪到 ${s.waves} 个 wave」`)
  assert.ok(text.includes(`每个 wave 平均 ${cyclesText(s.cycles)} 个周期`), `档案里没有「每个 wave 平均 ${cyclesText(s.cycles)} 个周期」`)
  const kinds = [...s.byKind].sort((a, b) => b[1] - a[1]).filter(([, cycles]) => cycles / s.cycles >= 0.001)
  const line = kinds.map(([kind, cycles]) => `${kind} ${((cycles / s.cycles) * 100).toFixed(1)}%`).join(' · ')
  assert.ok(text.includes(`按类别：${line}`), `档案里没有「按类别：${line}」`)
})

test('指令追踪的行号照 hg.isa 的汇编对齐：对上的都指向 Notebook 里 vector add 的一行', () => {
  const lines = TRACE.rows.map((row) => sourceLabel(row.source)).filter(Boolean)
  assert.ok(lines.length > TRACE.rows.length / 2, '大部分指令对上了行号')
  for (const label of lines) {
    const [file, line] = label.split(':')
    assert.equal(file, HIP_FILE)
    assert.ok(sourceLine(Number(line)).trim(), `${label} 不是源码里的一行`)
  }
  const wait = TRACE.rows.find((row) => row.op === 's_wait_loadcnt')
  assert.match(sourceLine(Number(sourceLabel(wait.source).split(':')[1])), /out\[i\] = a\[i\] \+ b\[i\]/, '等读回来的那条在 if 那一行')
})

test('计数器的样例和档案条目里 hg.counters 打印的读数对得上：每个计数器 3 次读数的中位数', () => {
  const text = printed('add = hg.counters(vector_add')
  assert.deepEqual(COUNTERS.map((c) => c.counter), ['SQ_WAVES_sum', 'SQ_INSTS_VALU', 'TCP_REQ', 'FETCH_SIZE'], '同 hg.counters 默认读的')
  for (const c of COUNTERS) {
    assert.equal(c.values.length, RUN.calls.repeat, `${c.counter}：热身那次不算`)
    assert.match(text, new RegExp(`^\\s*${c.counter}\\s+${median(c.values)}\\s`, 'm'), c.counter)
  }
})

test('页面算的周期和 hg.thread_trace（hello_gpu.rocprof）读同一个文件算出的一样：贴自己的数据，看到的和 Notebook 一样', () => {
  const ours = summarize(TRACE.rows)
  const hello = TRACE.hello
  assert.equal(ours.waves, hello.waves)
  close(ours.cycles, hello.cycles, '每个 wave 的周期')
  close(ours.memory, hello.memory, '访存周期')
  assert.deepEqual(ours.byKind.map(([kind]) => kind), Object.keys(hello.byKind), '按类别的顺序')
  for (const [kind, cycles] of ours.byKind) close(cycles, hello.byKind[kind], kind)
  close(ours.rows.reduce((sum, r) => sum + r.share, 0), 1, '各条的占比加起来')
})

test('指令的类别和 hello_gpu.assembly 认的一样（3-2、3-3 样例里的类别都是 Python 那边算的）', () => {
  assert.deepEqual(KINDS, ISA_KINDS)
  const rows = [
    ...['hip', 'triton'].flatMap((route) => ['add', 'loop'].flatMap((which) => sampleOf(route, which).rows)),
    ...ASM_NAMES.flatMap((name) => asmOf(name).rows),
    ...TRACE.rows,
  ]
  for (const row of rows) assert.equal(kindOf(row.op), row.kind, row.text)
  // 样例里没有的几种也认对
  assert.equal(kindOf('ds_load_b32'), 'LDS')
  assert.equal(kindOf('s_wait_storecnt'), '等访存')
  assert.equal(kindOf('s_barrier'), '程序控制')
  assert.equal(kindOf('buffer_load_b128'), '向量访存')
  assert.equal(kindOf('s_nop'), '调度')
})

// ── 读 stats CSV ───────────────────────────────────────────────────────────

test('读 stats CSV：引号里的逗号、注释行、标签、Windows 换行；按 code object 和地址排成程序顺序', () => {
  const text = [
    'CodeObj,Vaddr,Instruction,Hitcount,Latency,Stall,Idle,Source',
    '1,16,"; _Z6kernelPf",0,0,0,0,""',
    '1,24,"global_load_b32 v1, v[2:3], off",64,128,0,40,"k.hip:3"',
    '1,20,"s_load_b64 s[0:1], s[0:1], 0x0",64,90,10,0,"a.h:9 -> /home/me/k.hip:2"',
    '1,28,".LBB0_1:",0,0,0,0,""',
    '0,99,"s_endpgm",64,640,0,0,""',
  ].join('\r\n')
  const rows = parseStats(text)
  assert.deepEqual(rows.map((r) => r.text), ['s_endpgm', 's_load_b64 s[0:1], s[0:1], 0x0', 'global_load_b32 v1, v[2:3], off'])
  assert.deepEqual(rows.map((r) => r.kind), ['程序控制', '标量访存', '向量访存'])
  assert.equal(sourceLabel(rows[1].source), 'k.hip:2', '内联进来的取最后一段，只留文件名和行号')
  const s = summarize(rows)
  assert.equal(s.waves, 64, '入口那条（程序顺序的第一条执行过的）的 Hitcount')
  close(s.cycles, (640 + 90 + 128 + 40) / 64, '周期是 Latency + Idle')
  close(s.memory, s.cycles, 's_endpgm 也算访存')
  assert.equal(s.rows[2].run, 2, '在做 = (Latency − Stall) ÷ wave 数')
})

test('读不了的 stats CSV 说清现象、原因、怎么改：贴成了计数器的表、空的、没有一条执行过', () => {
  const counters = 'Correlation_Id,Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n8,8,"k",SQ_WAVES_sum,64'
  assert.throws(() => parseStats(counters), (error) => error instanceof StatsError
    && /vaddr、instruction、hitcount、latency、stall、idle/.test(error.reason) && /counter_collection/.test(error.fix))
  assert.throws(() => parseStats('  \n'), StatsError)
  const idle = parseStats(`${HEADER}\n1,4,"v_add_f32 v0, v1, v2",0,0,0,0,""`)
  assert.throws(() => summarize(idle), (error) => error instanceof StatsError && /SIMD/.test(error.reason))
})

test('列名不分大小写，Codeobj、Source 可以没有；读不出来的数当 0（同 hello_gpu.rocprof._int）', () => {
  const rows = parseStats('vaddr,INSTRUCTION,Hitcount,latency,STALL,idle\n8,s_endpgm,2,10.0,x,4')
  assert.deepEqual(rows[0], {
    codeobj: 0, vaddr: 8, text: 's_endpgm', op: 's_endpgm', kind: '程序控制', hitcount: 2, latency: 10, stall: 0, idle: 4, source: '',
  })
})

test('周期的写法同 hg.thread_trace：100 以上取整，小的留一位小数，整数不带小数点', () => {
  assert.deepEqual([2694.4, 359.2, 38.67, 1.0, 0, 99.96].map(cyclesText), ['2694', '359', '38.7', '1', '0', '100'])
})

// ── 计数器：先核对，再相信 ──────────────────────────────────────────────────

test('核对规则同 hg.counters：wave 数对启动配置，不可能是 0 的读到 0 是没测到，L2 命中和没命中都是 0 也是', () => {
  const launch = { n: 1 << 20, block: 256, wave: 32 }
  assert.equal(verdictOf('SQ_WAVES_sum', 32768, launch), 'ok')
  assert.equal(verdictOf('SQ_WAVES_sum', 16384, launch), 'off', '按 wave64 编的 kernel：对照要按实际的 wave 大小算')
  assert.equal(verdictOf('FETCH_SIZE', 0, launch), 'zero')
  assert.equal(verdictOf('TCP_REQ', 0, launch), 'zero')
  assert.equal(verdictOf('FETCH_SIZE', 8192, launch), 'none', '不是 0 时没有能直接核对的数')
  assert.equal(verdictOf('GL2C_HIT_sum', 0, launch, { GL2C_HIT_sum: 0, GL2C_MISS_sum: 0 }), 'zero')
  assert.equal(verdictOf('GL2C_HIT_sum', 0, launch, { GL2C_HIT_sum: 0, GL2C_MISS_sum: 500 }), 'none', '全没命中是可能的')
  assert.equal(verdictOf('GRBM_GUI_ACTIVE', 529299, launch), 'none')
  assert.match(referenceOf('FetchSize', launch), /^a、b 各读一遍：8192 KB（8 MiB）/)
  assert.equal(textOf(referenceOf('SQ_INSTS_VALU', launch, 11)), '汇编里每个 wave 11 条向量运算：11 × 32768 个 wave = 360448 条')
  assert.equal(referenceOf('SQ_INSTS_VALU', launch), '', '不知道汇编里几条时没有对照')
})

test('正文说的：参考运行只有 SQ_WAVES_sum 对得上，SQ_INSTS_VALU、TCP_REQ、FETCH_SIZE 读到 0（auto 功耗模式）', () => {
  const medians = Object.fromEntries(COUNTERS.map((c) => [c.counter, median(c.values)]))
  const verdicts = Object.fromEntries(COUNTERS.map((c) => [c.counter, verdictOf(c.counter, medians[c.counter], RUN.launch, medians)]))
  assert.deepEqual(verdicts, { SQ_WAVES_sum: 'ok', SQ_INSTS_VALU: 'zero', TCP_REQ: 'zero', FETCH_SIZE: 'zero' })
  assert.equal(medians.SQ_WAVES_sum, RUN.launch.n / RUN.launch.wave)
  assert.equal(RUN.perfLevel, 'auto')
})

// ── 指令追踪：正文和先猜写死的说法 ──────────────────────────────────────────

test('正文说的：周期最多的是 s_wait_loadcnt、第二是 s_endpgm，访存占了大部分；s_delay_alu 执行 0 次', () => {
  const s = summarize(TRACE.rows)
  const ranked = [...s.rows].sort((a, b) => b.cycles - a.cycles)
  assert.equal(ranked[0].op, 's_wait_loadcnt')
  assert.ok(ranked[1].op.startsWith('s_endpgm'))
  assert.ok(ranked[0].share > 0.5, '一条就占一大半')
  assert.ok(s.memory / s.cycles > 0.9)
  assert.ok(s.rows.filter((r) => r.op === 's_delay_alu').every((r) => r.runs === 0 && r.cycles === 0))
  assert.ok(s.rows.filter((r) => r.op !== 's_delay_alu' && r.op !== 's_wait_alu').every((r) => r.runs === 1), 'vector add 没有循环')
  assert.ok(s.waves < RUN.launch.n / RUN.launch.wave / 100, '追踪到的只是一小部分')
})

test('正文引用的实测（trace.ts 的 HERE），和档案条目里打印的逐个对得上', () => {
  const poly = printed('poly_counts = hg.counters(poly')
  assert.ok(poly.includes(`poly：追踪到 ${HERE.poly.waves} 个 wave`), 'poly 追踪到几个 wave')
  assert.ok(poly.includes(`每个 wave 平均 ${HERE.poly.cycles} 个周期`), 'poly 每个 wave 的周期')
  assert.ok(poly.includes(`按类别：向量运算 ${HERE.poly.valu} · 等访存 ${HERE.poly.wait}`), 'poly 按类别的头两项')
  const top = poly.split('\n').find((l) => l.includes(HERE.poly.top.op))
  assert.ok(top && top.includes(` ${HERE.poly.top.cycles} `) && top.endsWith(HERE.poly.top.share), `周期最多的那一条：${top}`)
  const rows = (code) => printed(code).split('\n')
  const ms = (lines, name, value) => assert.ok(lines.some((l) => l.startsWith(`${name} `) && l.split(/\s+/)[1] === String(value)), `${name} ${value}`)
  ms(rows('heavy = hg.compare('), 'vector_add', HERE.heavy.vector_add)
  ms(rows('heavy = hg.compare('), 'poly', HERE.heavy.poly)
  for (const name of ['add', 'chunks', 'mine']) ms(rows('result = hg.compare('), name, HERE.challenge[name])
  const memory = rows('evidence = hg.thread_trace(').find((l) => l.trimStart().startsWith('访存'))
  assert.deepEqual(memory.trim().split(/\s+/).slice(-2).map(Number), [HERE.challenge.chunksMem, HERE.challenge.mineMem], memory)
  assert.ok(printed('import textwrap').includes(`列出 ${HERE.avail} 个计数器`), 'rocprofv3-avail 列出几个')
})

// ── 写了几条，执行了几条 ────────────────────────────────────────────────────

test('循环转几圈：poly 一圈若干条乘加、一共 1024 次；chunks 一圈算一个、一共 32 圈；vector add 没有循环', () => {
  const fmas = asmOf('poly').rows.reduce((sum, r) => sum + (r.op.startsWith('v_fma') ? r.runs : 0), 0)
  assert.equal(fmas, 1024)
  const adds = asmOf('chunks').rows.reduce((sum, r) => sum + (r.op.startsWith('v_add_f32') ? r.runs : 0), 0)
  assert.equal(adds, 32)
  assert.equal(loopSpan(asmOf('vector_add').rows), null)
  assert.equal(asmOf('vector_add').trips, 1)
})

test('转了 r 圈：循环前的各 1 次，循环里的各 r 次，循环后的转满了才执行；没有循环的每条 1 次', () => {
  const rows = asmOf('poly').rows
  const { first, last } = loopSpan(rows)
  const trips = asmOf('poly').trips
  for (const round of [0, 5, trips]) {
    const runs = runsAt(rows, round)
    assert.ok(runs.slice(0, first).every((n) => n === 1), `第 ${round} 圈：循环前`)
    assert.ok(runs.slice(first, last + 1).every((n) => n === round), `第 ${round} 圈：循环里`)
    assert.ok(runs.slice(last + 1).every((n) => n === (round === trips ? 1 : 0)), `第 ${round} 圈：循环后`)
  }
  assert.deepEqual(runsAt(rows, trips), rows.map((r) => r.runs), '转满了就是样例里的 runs')
  assert.deepEqual(runsAt(rows, 99), runsAt(rows, trips), '超出圈数按转满算')
  const add = asmOf('vector_add').rows
  assert.ok(runsAt(add, 3).every((n) => n === 1))
})

test('先猜和正文说的：poly 写了几十条 v_、每个 wave 执行一千出头；vector add 写了多少就执行多少', () => {
  const poly = asmOf('poly')
  const valu = countKind(poly.rows, runsAt(poly.rows, poly.trips), '向量运算')
  assert.ok(valu.written >= 20 && valu.written < 100, `写了 ${valu.written} 条`)
  assert.ok(valu.executed > 1000 && valu.executed < 1100, `执行了 ${valu.executed} 条`)
  assert.ok(valu.executed * 32 >= 30000 && valu.executed * 32 < 40000, '「三万多」那个选项')
  const add = asmOf('vector_add')
  const addValu = countKind(add.rows, runsAt(add.rows, 1), '向量运算')
  assert.equal(addValu.executed, addValu.written)
  const { first, last } = loopSpan(poly.rows)
  assert.ok(poly.rows.slice(first, last + 1).filter((r) => r.kind === '向量运算').every((r) => r.op === 'v_fma_f32'),
    '正文说循环里全是单发的 v_fma_f32，没有 v_dual_')
})

import assert from 'node:assert/strict'
import test from 'node:test'
import {
  BAD_ARGUMENTS, CHECK_SHAPES, DONE, FAULT_KEYS, FAULT_OBSERVATIONS, FAULTS, GROUP, START, START_WRONG, TIMING_ELEMENTS,
  TOOL_NAMES, TRACES, callTool, faultLines,
} from '../../docs/forge/agent-tools/toolbox.ts'
import { changedLines, observationText, trajectoryProblems } from '../../docs/course/agent/trajectory.ts'

/** 2-12 Agent 的工具箱：源码和示意轨迹对得上、守门（后面的工具先跑前面的步骤）、失败的观察指得到出错的地方。 */

const ROUTES = ['hip', 'triton']
const elements = (shape) => shape.split('×').reduce((n, size) => n * Number(size), 1)

// ── 源码 ────────────────────────────────────────────────────────────────

test('起点、最后一版和示意轨迹对得上：轨迹第 3 步交的就是「没有边界检查」那一份', () => {
  for (const route of ROUTES) {
    const trace = TRACES[route]
    assert.deepEqual(trajectoryProblems(trace), [], route)
    assert.equal(trace.start, START[route], route)
    // 示意轨迹照这一关的源码写；换成大模型录的真实轨迹以后，它交的不一定是这一版
    if (trace.illustrative) {
      assert.equal(trace.final.source, DONE[route], route)
      assert.equal(trace.steps[2].source, FAULTS[route].guard, route)
    }
  }
})

test('三份有毛病的源码各改了一处；编译不过那一份，观察的 line 和 code 指到的正是改的那一行', () => {
  const want = { hip: { compile: [5], guard: [3, 4], bias: [4] }, triton: { compile: [10], guard: [13], bias: [10] } }
  for (const route of ROUTES) {
    for (const fault of FAULT_KEYS) {
      assert.notEqual(FAULTS[route][fault], DONE[route], `${route} ${fault}：替换没生效`)
      assert.deepEqual(faultLines(route, fault), want[route][fault], `${route} ${fault}`)
    }
    const seen = FAULT_OBSERVATIONS[route].compile
    const lines = FAULTS[route].compile.split('\n')
    assert.equal(seen.line, faultLines(route, 'compile')[0])
    assert.equal(seen.code, lines[seen.line - 1].trim())
    assert.equal(lines[seen.line - 1][seen.column - 1], route === 'hip' ? 'e' : '(')
  }
  // HIP 的边界检查整段去掉：if 和花括号没了，两行算式往外挪了一格
  assert.ok(changedLines(DONE.hip, FAULTS.hip.guard).some((d) => d.sign === '-' && d.text.includes('if (i < n) {')))
})

// ── 观察 ────────────────────────────────────────────────────────────────

test('观察里的 message 是工具箱照字段写的：去掉 message，由字段拼出来的说明句一字不差', () => {
  const all = [START_WRONG, BAD_ARGUMENTS, ...ROUTES.flatMap((route) => FAULT_KEYS.map((fault) => FAULT_OBSERVATIONS[route][fault]))]
  for (const seen of all.filter((o) => o.reason !== 'bad_arguments')) {
    const { message, ...fields } = seen
    assert.equal(observationText(fields), `停在${seen.stage === 'check' ? '校验' : '编译'}：${message}。`)
  }
})

test('越界写的位置按组大小算得出来：两条路线派出的位置都是整组，3×1000 多出 72 个；1×4096 正好整组，所以过了一种', () => {
  const guard = FAULT_OBSERVATIONS.hip.guard
  for (const route of ROUTES) {
    const extra = CHECK_SHAPES.map((shape) => Math.ceil(elements(shape) / GROUP[route]) * GROUP[route] - elements(shape))
    const first = extra.findIndex((n) => n > 0)
    assert.equal(CHECK_SHAPES[first], guard.shape, route)
    assert.equal(first, guard.passed, route)
    assert.equal(extra[first], guard.after, route)
  }
  assert.deepEqual([guard.first, guard.last], [elements(guard.shape), elements(guard.shape) + guard.after - 1])
  assert.equal(FAULT_OBSERVATIONS.triton.guard, guard)
  // 计时的 16384×4096 是两种组大小的整数倍：没有边界检查的那一版在计时的数据上照样算得对（热身那道题）
  for (const route of ROUTES) assert.equal(TIMING_ELEMENTS % GROUP[route], 0)
})

test('偏置没取模：第 0 行用的下标正好对，第一个错的是第 1 行第 0 列，后两行全错', () => {
  const bias = FAULT_OBSERVATIONS.hip.bias
  const cols = Number(bias.shape.split('×')[1])
  assert.deepEqual([bias.index, bias.row, bias.col], [cols, 1, 0])
  assert.equal(bias.bad, elements(bias.shape) - cols)
  assert.equal(FAULT_OBSERVATIONS.triton.bias, bias)
  // 第一种形状只有一行，这个错查不出来：所以 passed 是 1
  assert.equal(elements(CHECK_SHAPES[0]), Number(CHECK_SHAPES[0].split('×')[1]))
  assert.equal(bias.passed, 1)
})

// ── 调用一次工具：守门 ─────────────────────────────────────────────────────

test('守门：起点编译得过、过不了校验；bench、analyze 先跑校验，没过就停，交回校验的失败，不给耗时', () => {
  const compiled = callTool('compile', 'start')
  assert.equal(compiled.observation.ok, true)
  assert.equal(compiled.stoppedAt, null)
  for (const tool of ['check', 'bench', 'analyze']) {
    const run = callTool(tool, 'start')
    assert.equal(run.stoppedAt, 'check', tool)
    assert.deepEqual(run.observation, { tool, ...START_WRONG }, tool)
    assert.deepEqual(run.measured, [], tool)
    assert.deepEqual(run.steps.map((s) => s.status), ['pass', 'fail', ...run.steps.slice(2).map(() => 'skip')], tool)
    assert.ok(!('median_ms' in run.observation), tool)
  }
})

test('过了校验才计时、测量：最后一版每一步都过，耗时这类数在卡上量（不写数）；多传一个参数，哪个工具都一步不跑', () => {
  for (const tool of TOOL_NAMES) {
    const done = callTool(tool, 'done')
    assert.equal(done.stoppedAt, null, tool)
    assert.ok(done.steps.every((s) => s.status === 'pass'), tool)
    assert.equal(done.observation.tool, tool)
    const extra = callTool(tool, 'extra')
    assert.equal(extra.stoppedAt, 'call', tool)
    assert.ok(extra.steps.every((s) => s.status === 'skip'), tool)
    assert.equal(extra.observation.reason, 'bad_arguments', tool)
  }
  assert.deepEqual(callTool('bench', 'done').measured, ['median_ms', 'p10_ms', 'p90_ms', 'gbps'])
  assert.deepEqual(callTool('analyze', 'done').steps.map((s) => s.name), ['compile', 'check', 'measure', 'analyze'])
  assert.ok(callTool('analyze', 'done').measured.includes('vs_copy'))
})

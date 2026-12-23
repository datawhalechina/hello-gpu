import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync, readdirSync } from 'node:fs'
import {
  STAGE_NAMES, actionView, changedLines, observationText, stageName, trajectoryProblems,
} from '../../docs/course/agent/trajectory.ts'

/** 录好的 Agent 轨迹（hello_gpu.agentlab 的 version 1 格式）：格式检查、观察的说明句、每一步改了哪几行。 */

const DIR = new URL('../../docs/course/agent/trajectories/', import.meta.url)
const TRACES = readdirSync(DIR).filter((name) => name.endsWith('.json'))
  .map((name) => ({ name, data: JSON.parse(readFileSync(new URL(name, DIR), 'utf8')) }))
const tools = TRACES.find((t) => t.name === 'forge-agent-tools-hip.json').data

test('仓库里的每一份轨迹格式都对（2-12、2-13 两条路线）', () => {
  assert.ok(TRACES.length >= 2)
  for (const { name, data } of TRACES) assert.deepEqual(trajectoryProblems(data), [], name)
})

test('格式检查逐项说出哪里不对，同 agentlab.load_trajectory 的通用部分', () => {
  assert.deepEqual(trajectoryProblems(null), ['不是 version 1 的轨迹'])
  assert.deepEqual(trajectoryProblems([]), ['不是 version 1 的轨迹'])
  assert.deepEqual(trajectoryProblems({ ...tools, version: 2 }), ['不是 version 1 的轨迹'])
  const broken = {
    ...tools,
    route: 'cuda',
    illustrative: 'yes',
    steps: [{ ...tools.steps[0], observation: { stage: 'check' } }, null, { ...tools.steps[1], note: 3 }],
    final: { source: tools.final.source },
  }
  assert.deepEqual(trajectoryProblems(broken), [
    'route 要是 "hip" 或 "triton"',
    'illustrative 要写 true 或 false',
    '第 1 步要有 thought、tool、source（字符串）和带 ok 的 observation',
    '第 2 步要有 thought、tool、source（字符串）和带 ok 的 observation',
    '第 3 步的 note 要是字符串',
    'final 要写 source（源码或 null）和 report',
  ])
  // 在线运行时参数不合规的那一步 source 是空串，照样算合格；final.source 可以是 null
  assert.deepEqual(trajectoryProblems({ ...tools, steps: [{ ...tools.steps[0], source: '' }], final: { source: null, report: '' } }), [])
  assert.deepEqual(trajectoryProblems({ ...tools, steps: [] }), ['steps 至少要有一步'])
})

test('示意轨迹没有 message：说明句由字段拼出来，写法同 agentlab，缺的字段（expected、got）不写', () => {
  const said = tools.steps.map((step) => observationText(step.observation))
  assert.deepEqual(said, [
    '停在校验：1×4096 上第 0 个元素（第 0 行第 0 列）开始不对；4096 个里有 4094 个不对。',
    '停在编译：第 3 行编译出错。',
    '停在校验：3×1000 上写到了输出外面：out 后面 72 个位置被改写（out[3000] 到 out[3071]，out 一共 3000 个元素）。',
    '7/7 种形状都对。',
    '7/7 种形状都对，在 16384×4096 上计了时。',
  ])
})

test('有 message 就照用；成功的观察说过了什么，量出了数就写上', () => {
  assert.equal(observationText({ ok: false, stage: 'call', reason: 'unknown_tool', message: '没有叫 profile 的工具' }), '停在调用：没有叫 profile 的工具。')
  assert.equal(observationText({ ok: true, stage: 'compile', compile_s: 3.1 }), '编译通过。')
  assert.equal(observationText({ ok: true, stage: 'bench', passed: 7, total: 7, shape: '16384×4096', median_ms: 0.9 }),
    '7/7 种形状都对，在 16384×4096 上计了时，耗时中位数 0.9 ms。')
  assert.equal(observationText({ ok: true, tool: 'analyze', vs_torch: 2.1, vs_copy: 0.97, near_roof: true }),
    '分析：vs_torch 是 2.1，vs_copy 是 0.97，贴近屋顶。')
  assert.equal(observationText({ ok: false, stage: 'check', reason: 'crashed', exit_code: -6 }), '停在校验：进程退出了（退出码 -6），没有交回结果。')
  assert.equal(observationText({ ok: false, stage: 'compile', reason: 'timeout', limit_s: 600 }), '停在编译：超过 600 秒没有结束，进程被结束了。')
  assert.equal(observationText({ ok: false, stage: 'check', reason: 'unwritten', shape: '5×1', missing: 5, index: 0 }),
    '停在校验：5×1 上有 5 个元素没写到（第一个是第 0 个）。')
  assert.equal(stageName('pair'), STAGE_NAMES.pair)
  assert.equal(stageName(undefined), '某一步')
})

test('每一步改了哪几行：先删后加，行号分别是上一版、这一版的；和上一步一样、没交源码也写清楚', () => {
  const [first, second, third] = tools.steps
  assert.deepEqual(actionView(first, tools.start, true), { call: 'check(source)', summary: '源码就是起点', lines: [] })
  const fix = actionView(third, second.source, false)
  assert.equal(fix.summary, '源码相对上一步改了这几行')
  assert.deepEqual(fix.lines.map((d) => `${d.sign}${d.line}`), ['-3', '+3', '+4'])
  assert.ok(fix.lines[0].text.includes('gelu(x[i] + bias[i % cols])'))
  assert.deepEqual(actionView(tools.steps[4], tools.steps[3].source, false).summary, '源码和上一步一样')
  assert.deepEqual(actionView({ tool: 'check', source: '' }, tools.start, false), { call: 'check(…)', summary: '参数不合规，没有交源码', lines: [] })
  // 两处分开的改动各成一段；结尾有没有换行不算改动
  assert.deepEqual(changedLines('a\nb\nc\nd\n', 'a\nB\nc\nD').map((d) => `${d.sign}${d.text}`), ['-b', '+B', '-d', '+D'])
  assert.deepEqual(changedLines('a\nb\n', 'a\nb'), [])
})

import assert from 'node:assert/strict'
import test from 'node:test'
import { run } from '../../docs/sim/lockstep.ts'
import { buildRequest, stepGroups } from '../../docs/components/kit/sandbox/run.ts'
import { fillTemplate, parseTemplate } from '../../docs/components/kit/sandbox/template.ts'
import { parallelSteps } from '../../docs/components/kit/sandbox/parallel.ts'
import { buildBlockTimeline } from '../../docs/components/kit/wave-view/swimlane.ts'
import { gridAt, gridAtParallel, prepareGrid } from '../../docs/components/kit/robot-grid/model.ts'
import {
  BEST_STOP, LAB_ARGS, LAB_LAUNCH, MERGES, SUM_ARGS, SUM_CODE, SUM_LAUNCH, SYNC_CALL, VARIANT_LAUNCH, treeCode,
} from '../../docs/novice/reduction/challenge.ts'
import { buildStepJumpAnchors, inspectReductionState } from '../../docs/novice/reduction/stepDetail.ts'
import { GLOBAL_INDEX, addArgs, kernelSource } from '../../docs/novice/thread-groups/challenge.ts'

test('parallelSteps：多 block 无同步 kernel 合并成跨组并行拍，最终网格状态与完整运行完全一致', () => {
  const launch = { grid: 4, block: 4 }
  const code = kernelSource('hip', GLOBAL_INDEX, true)
  const result = run(buildRequest(code, 'hip', launch, addArgs(13)))
  assert.equal(result.ok, true)

  const beats = parallelSteps(result, launch)
  // 4 组每组 3 步（算下标 → 判断边界 → 写数组），并行齐步只有 3 拍（不再是串行的 12 步）
  assert.equal(beats.length, 3)
  for (const beat of beats) {
    assert.equal(beat.groups.length, 4)
  }

  const gridSrc = prepareGrid(result, launch, 'c')
  // 第 1 拍时，4 个 block 的全部 16 个机器人都同时处于 active
  const s0 = gridAtParallel(gridSrc, beats[0].doneEvents, beats[0].nowEvents)
  assert.equal(s0.bots.filter((b) => b.active).length, 16)

  // 最后一拍结束后，除了 active 标记外，每个机器人和格子的状态与整段 gridAt 完全一致
  const sLast = gridAtParallel(gridSrc, beats[beats.length - 1].doneEvents, new Uint8Array(result.events.length))
  const full = gridAt(gridSrc)
  assert.deepEqual(sLast.cells, full.cells)
  assert.deepEqual(sLast.bots.map((b) => b.state), full.bots.map((b) => b.state))
})

test('buildBlockTimeline：1-10 有同步时切成 8 个并排同步段，删掉同步时保留抢跑并检出先取后写', () => {
  const syncSrc = treeCode('sync', 'hip')
  const syncRes = run(buildRequest(syncSrc, 'hip', LAB_LAUNCH, LAB_ARGS))
  const syncTl = buildBlockTimeline(syncRes, LAB_LAUNCH, 0, { source: syncSrc, mode: 'reduction' })
  assert.equal(syncTl.length, 8)
  assert.equal(syncTl.every((ep) => ep.kind === 'parallel'), true)
  // 第 6 轮（下标 6，s=32）含跨 wave 合拢连线，且无竞争报错
  assert.equal(syncTl[6].stride, 32)
  assert.equal(syncTl[6].cells[0].pairs.some((p) => p.crossWave && !p.early), true)
  assert.equal(syncTl[6].raceNote, null)

  const noSyncSrc = treeCode('none', 'hip')
  const noSyncRes = run(buildRequest(noSyncSrc, 'hip', LAB_LAUNCH, LAB_ARGS))
  const noSyncTl = buildBlockTimeline(noSyncRes, LAB_LAUNCH, 0, { source: noSyncSrc, mode: 'reduction' })
  assert.equal(noSyncTl.some((ep) => ep.missingSyncBefore), true)
  assert.equal(noSyncTl.some((ep) => Boolean(ep.raceNote)), true)
})

test('inspectReductionState：1-10 单步显微镜精确还原每拍阶段、if 预告弧、跨区算式与逐小队 1/2 闸门等待', () => {
  const tmpl = parseTemplate(SUM_CODE.hip)
  const { source } = fillTemplate(tmpl, {
    stop: BEST_STOP,
    wait: SYNC_CALL.hip,
    merge: MERGES.oneAtomic.hip,
  })
  const res = run(buildRequest(source, 'hip', SUM_LAUNCH, SUM_ARGS))
  assert.equal(res.ok, true)

  const pBeats = parallelSteps(res, SUM_LAUNCH)
  const anchors = buildStepJumpAnchors(res, source, pBeats.map((p) => ({ groups: p.groups, group: p.primary })))
  assert.deepEqual(
    anchors.map((a) => a.label),
    ['放货架', 's=1', 's=2', 's=4', 's=8', 's=16', 's=32', '汇总 out'],
  )

  const toSlotStep = (p) => ({
    index: p.index,
    count: p.count,
    group: p.primary,
    groups: p.groups,
    doneEvents: p.doneEvents,
    nowEvents: p.nowEvents,
    lines: p.lines,
    summary: p.summary,
    result: res,
  })

  // 找到 s=32 的 if 筛选拍和紧随其后的跨区相加拍
  const s32Anchor = anchors.find((a) => a.label === 's=32')
  assert.ok(s32Anchor)

  let foundIfPreview = false
  let foundCrossAdd = false
  for (let i = s32Anchor.beatIndex; i <= s32Anchor.endBeatIndex; i++) {
    const insp = inspectReductionState({
      result: res,
      launch: SUM_LAUNCH,
      args: SUM_ARGS,
      source,
      step: toSlotStep(pBeats[i]),
    })
    const b0 = insp.blocks[0]
    const b1 = insp.blocks[1]
    // 并行齐步下两个车间同时处于同一阶段
    assert.equal(b0.phaseKind, b1.phaseKind)
    if (b0.phaseKind === 'if-filter') {
      foundIfPreview = true
      assert.equal(b0.ifFilter.passed, 1)
      assert.equal(b0.pairs.length, 1)
      assert.equal(b0.pairs[0].preview, true)
      assert.equal(b0.pairs[0].readIdx, 32)
      assert.equal(b0.pairs[0].writeIdx, 0)
    }
    if (b0.phaseKind === 'pair-add') {
      foundCrossAdd = true
      assert.equal(b0.pairs.length, 1)
      assert.equal(b0.pairs[0].preview, false)
      assert.equal(b0.pairs[0].lhsBefore, 528)
      assert.equal(b0.pairs[0].rhsVal, 1552)
      assert.equal(b0.pairs[0].sumAfter, 2080)
      assert.equal(b1.pairs[0].sumAfter, 6176)
      assert.ok(b0.formulas[0].includes('528') && b0.formulas[0].includes('1552') && b0.formulas[0].includes('2080'))
    }
  }
  assert.equal(foundIfPreview, true)
  assert.equal(foundCrossAdd, true)

  // 验证逐小队（serial）模式下：小队 0 先到第 5 行同步闸门时，显示 1/2 拦截等待，直到小队 1 赶到才变 2/2 放行
  const sGroups = stepGroups(res.events)
  const serialAnchors = buildStepJumpAnchors(res, source, sGroups.map((g) => ({ group: g })))
  assert.deepEqual(
    serialAnchors.map((a) => a.label),
    ['放货架', 's=1', 's=2', 's=4', 's=8', 's=16', 's=32', '汇总 out', 'block 1'],
  )
  const firstBarIdx = sGroups.findIndex((g) => res.events.slice(g.from, g.to).some((e) => e.op === 'barrier'))
  assert.ok(firstBarIdx >= 0)
  const waitInsp = inspectReductionState({
    result: res,
    launch: SUM_LAUNCH,
    args: SUM_ARGS,
    source,
    step: { index: firstBarIdx, count: sGroups.length, group: sGroups[firstBarIdx], result: res },
  })
  assert.equal(waitInsp.blocks[0].gate.state, 'waiting')
  assert.equal(waitInsp.blocks[0].gate.arrived, 1)
  assert.equal(waitInsp.blocks[0].gate.total, 2)

  // 小队 1 正在放货架时，小队 0 依然保持 waiting-gate 状态停在闸门前
  const w1LoadIdx = firstBarIdx + 2
  const whileW1Load = inspectReductionState({
    result: res,
    launch: SUM_LAUNCH,
    args: SUM_ARGS,
    source,
    step: { index: w1LoadIdx, count: sGroups.length, group: sGroups[w1LoadIdx], result: res },
  })
  assert.equal(whileW1Load.blocks[0].squads[0].status, 'waiting-gate')
  assert.equal(whileW1Load.blocks[0].squads[1].status, 'working')

  // 小队 1 也到达第 5 行同步闸门时，变 released (2/2)
  const secondBarIdx = sGroups.findIndex((g, idx) => idx > firstBarIdx && g.block === 0 && res.events.slice(g.from, g.to).some((e) => e.op === 'barrier'))
  const relInsp = inspectReductionState({
    result: res,
    launch: SUM_LAUNCH,
    args: SUM_ARGS,
    source,
    step: { index: secondBarIdx, count: sGroups.length, group: sGroups[secondBarIdx], result: res },
  })
  assert.equal(relInsp.blocks[0].gate.state, 'released')
  assert.equal(relInsp.blocks[0].gate.arrived, 2)

  // 验证 4 组 × 32 线程下写死 stop=64 时的空读（unput）检测
  const wrongStop = fillTemplate(tmpl, { stop: '64', wait: SYNC_CALL.hip, merge: MERGES.oneAtomic.hip }).source
  const varRes = run(buildRequest(wrongStop, 'hip', VARIANT_LAUNCH, SUM_ARGS))
  const varBeats = parallelSteps(varRes, VARIANT_LAUNCH)
  const unputBeat = varBeats.find((b) =>
    inspectReductionState({
      result: varRes,
      launch: VARIANT_LAUNCH,
      args: SUM_ARGS,
      source: wrongStop,
      step: { ...b, group: b.primary, result: varRes },
    }).blocks[0].pairs.some((p) => !p.preview && p.unput),
  )
  assert.ok(unputBeat)

  // 验证 outTicks：三星写法最后汇总拍有 2 笔排队原子加（0 -> 2080 -> 8256）；初始写法有 128 笔逐个累加
  const lastBeat = pBeats[pBeats.length - 1]
  const outInsp = inspectReductionState({
    result: res,
    launch: SUM_LAUNCH,
    args: SUM_ARGS,
    source,
    step: toSlotStep(lastBeat),
  })
  assert.equal(outInsp.outTicks.length, 2)
  assert.equal(outInsp.outTicks[0].op, 'atomic')
  assert.equal(outInsp.outTicks[0].before, 0)
  assert.equal(outInsp.outTicks[0].addVal, 2080)
  assert.equal(outInsp.outTicks[0].after, 2080)
  assert.equal(outInsp.outTicks[1].before, 2080)
  assert.equal(outInsp.outTicks[1].addVal, 6176)
  assert.equal(outInsp.outTicks[1].after, 8256)

  const initSrc = fillTemplate(tmpl, {}).source
  const initRes = run(buildRequest(initSrc, 'hip', SUM_LAUNCH, SUM_ARGS))
  const initBeats = parallelSteps(initRes, SUM_LAUNCH)
  const initLast = initBeats[initBeats.length - 1]
  const initOutInsp = inspectReductionState({
    result: initRes,
    launch: SUM_LAUNCH,
    args: SUM_ARGS,
    source: initSrc,
    step: {
      index: initLast.index,
      count: initLast.count,
      group: initLast.primary,
      groups: initLast.groups,
      doneEvents: initLast.doneEvents,
      nowEvents: initLast.nowEvents,
      lines: initLast.lines,
      summary: initLast.summary,
      result: initRes,
    },
  })
  assert.equal(initOutInsp.outTicks.length, 128)
  assert.equal(initOutInsp.outTicks[0].after, 1)
  assert.equal(initOutInsp.outTicks[1].after, 3)
  assert.equal(initOutInsp.outTicks[127].after, 8256)
})

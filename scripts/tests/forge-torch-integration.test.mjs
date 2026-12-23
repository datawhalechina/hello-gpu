import assert from 'node:assert/strict'
import test from 'node:test'
import {
  CALL_MODES, CHECK_TOL, DATA, EARLY_SHAPE, EXTRA_US, HIP_FAKES, KERNEL_EPS, MODEL, NORMS, NO_FAKE, OP_SCHEMA, RMS_OPTIONS,
  STEP_OPS, TABLE_ROWS, TRITON_FAKES, WALK_INPUT, X_SHAPE, breakEvenExtraUs, callInfo, caughtBelow, contiguousStride,
  epsGap, fakeWalk, forwardBill, passesCheck, speedup,
} from '../../docs/forge/torch-integration/integration.ts'
import { SPEC_PEAK } from '../../docs/forge/roofline/roofline.ts'

/** 2-11 把算子接回 PyTorch：profiler 和计数器看见什么、ε 对不上查不查得出来、假 Tensor 走到哪一步、一次前向的账。 */

// ── PyTorch 看见了什么 ────────────────────────────────────────────────────

test('kernel 表的「算子」一列：F.rms_norm 是 aten::rms_norm，直接调用是「—」，注册以后是 hello::rms_norm；后两种是同一个 kernel', () => {
  const [torch, direct, op] = CALL_MODES.map((mode) => callInfo(mode))
  assert.deepEqual([torch.owner, direct.owner, op.owner], ['aten::rms_norm', null, 'hello::rms_norm'])
  // 直接调用时 CPU 上只记下分配 out 的 empty_like，kernel 不在它里面
  assert.deepEqual(direct.topOps, ['aten::empty_like'])
  assert.deepEqual(direct.kernel, op.kernel)
  assert.deepEqual(op.kernel, { hip: 'rms_one', triton: 'rms_one_kernel' })
  assert.equal(OP_SCHEMA, 'hello::rms_norm(Tensor x, Tensor w) -> Tensor')
})

test('计数器：直接调用看不见；注册的算子读 x、w，写结果，正好是最少要搬的（同 FG-LAB-11 在 CPU 上数的 1.00 倍）；F.rms_norm 多写每行一个 rstd', () => {
  const x = X_SHAPE.rows * X_SHAPE.cols * 4
  assert.equal(callInfo('direct').traffic, null)
  const op = callInfo('op').traffic
  assert.equal(op.total, 2 * x + X_SHAPE.cols * 4)
  assert.equal(op.total, op.least)
  const torch = callInfo('torch').traffic
  assert.equal(torch.total - torch.least, X_SHAPE.rows * 4)
  assert.equal(torch.least, op.least)
})

// ── ε 要对上 ─────────────────────────────────────────────────────────────

test('ε 对上了只差舍入；kernel 写死 10⁻⁵、模型是 10⁻⁶ 时，randn 那样均方根为 1 的行只差 4.5 × 10⁻⁶，校验照样过', () => {
  for (const rms of RMS_OPTIONS) assert.equal(epsGap(rms, KERNEL_EPS), 0)
  const gap = epsGap(1, 1e-6)
  assert.ok(Math.abs(gap - 4.5e-6) < 1e-8, String(gap))
  assert.equal(passesCheck(gap), true)
  // 激活越小 ε 越要紧：均方根 0.1 时已经超出 rtol = atol = 10⁻⁴，0.001 时差一半多
  assert.equal(passesCheck(epsGap(0.1, 1e-6)), false)
  assert.ok(epsGap(0.001, 1e-6) > 0.5)
})

test('ε 对不上时，均方根小于 0.15 的行才查得出来；分界上正好等于门槛 atol + rtol，两边一过一不过', () => {
  const edge = caughtBelow(1e-6)
  assert.equal(edge.toFixed(2), '0.15')
  assert.ok(Math.abs(epsGap(edge, 1e-6) - (CHECK_TOL.atol + CHECK_TOL.rtol)) < 1e-12)
  assert.equal(passesCheck(epsGap(edge * 1.01, 1e-6)), true)
  assert.equal(passesCheck(epsGap(edge * 0.99, 1e-6)), false)
  // 模型的 ε 比 kernel 大也一样能算；一样时哪一行都不会差
  assert.ok(Math.abs(epsGap(caughtBelow(1e-4), 1e-4) - (CHECK_TOL.atol + CHECK_TOL.rtol)) < 1e-12)
  assert.equal(caughtBelow(KERNEL_EPS), 0)
})

// ── 假 Tensor 走一遍 ──────────────────────────────────────────────────────

// 同一组结果在 CPU 上用 torch 2.15.0 跑过：opcheck(raise_exception=False) 加 FakeTensorMode 下过一遍同样大小的模型。
test('HIP 的五种 fake：没注册、TODO 原样停在 Norm；返回 x 走得完但别名不对；少一维走到加回残差才报错；empty_like 全过', () => {
  const walk = Object.fromEntries(HIP_FAKES.map((c) => [c.key, fakeWalk(c.norm)]))
  assert.equal(walk.none.stoppedAt, 'norm')
  assert.equal(walk.none.rows[0].error, NO_FAKE)
  assert.equal(walk.ellipsis.stoppedAt, 'norm')
  assert.deepEqual([walk.alias.stoppedAt, walk.alias.alias], [null, true])
  assert.equal(walk['drop-dim'].stoppedAt, 'add')
  assert.deepEqual(walk['drop-dim'].rows.map((r) => r.shape), [[16, 1024], [16, 2048], [16, 2048], [16, 1024], null])
  assert.equal(walk['drop-dim'].rows[4].error, 'RuntimeError: Attempting to broadcast a dimension of length 16 at -2! Mismatching '
    + 'argument at index 1 had torch.Size([16, 1024]); but expected shape should be broadcastable to [16, 1024, 1024]')
  assert.deepEqual(walk['empty-like'].out, WALK_INPUT)
  assert.deepEqual(contiguousStride(WALK_INPUT), [1048576, 1024, 1])
  // hg.check_op 只报第一项没过的：都是 test_faketensor；少一维时原文里的形状是探索二那一项的 64 × 1024
  const failed = Object.fromEntries(HIP_FAKES.map((c) => [c.key, c.failed]))
  assert.equal(failed['empty-like'], null)
  for (const key of ['none', 'ellipsis', 'alias', 'drop-dim']) assert.equal(failed[key].test, 'test_faketensor', key)
  assert.ok(failed.alias.message.includes('outputs_alias_inputs'))
  assert.ok(failed['drop-dim'].message.endsWith(`Shapes torch.Size([${EARLY_SHAPE.join(', ')}]) and torch.Size([64]) are not equal!`))
})

test('数据小时少一维的 fake 在 up 就报错（[1, 16] 乘不了 1024 × 2048，同 torch 2.15 的原文）：报错的地方随输入变', () => {
  const small = [DATA.small.batch, DATA.small.seq, MODEL.dim]
  const walk = fakeWalk({ shape: small.slice(0, -1), alias: false }, small)
  assert.equal(walk.stoppedAt, 'up')
  assert.equal(walk.rows[1].error, 'RuntimeError: a and b must have same reduction dim, but got [1, 16] X [1024, 2048].')
})

test('Triton：custom_op 没写 fake 同 HIP；triton_op 不套 wrap_triton 停在 Norm（真卡上的原文：取不出假 Tensor 的数据地址）；套上以后走完', () => {
  const walk = Object.fromEntries(TRITON_FAKES.map((c) => [c.key, fakeWalk(c.norm)]))
  assert.equal(walk.custom.rows[0].error, NO_FAKE)
  assert.equal(walk.raw.stoppedAt, 'norm')
  assert.ok(walk.raw.rows[0].error.startsWith('RuntimeError: Cannot access data pointer of Tensor'), walk.raw.rows[0].error)
  assert.deepEqual(walk.wrapped.out, WALK_INPUT)
  assert.deepEqual(TRITON_FAKES.map((c) => c.failed === null), [false, false, true])
})

// ── 一次前向的账 ──────────────────────────────────────────────────────────

test('Norm 的 kernel：原来每次前向 5 × 6 = 30 个，换上以后 5 个，拿掉是 0 个', () => {
  assert.equal(NORMS, 5)
  assert.equal(STEP_OPS, 6)
  const kernels = TABLE_ROWS.big.map((norm) => forwardBill('big', norm, SPEC_PEAK).parts.norm.kernels)
  assert.deepEqual(kernels, [30, 5, 0])
})

test('数据大时 GPU 一直在算：mine 比 torch 快，可快不过 Norm 全拿掉的 none；多走的 Python 藏在 GPU 的时间里', () => {
  const bills = TABLE_ROWS.big.map((norm) => forwardBill('big', norm, SPEC_PEAK))
  assert.ok(bills.every((b) => b.bound === 'gpu'))
  const [mine, none] = [speedup('big', 'mine', SPEC_PEAK), speedup('big', 'none', SPEC_PEAK)]
  assert.ok(mine > 1 && mine < none, `${mine} ${none}`)
  assert.equal(speedup('big', 'mine', SPEC_PEAK, EXTRA_US.max), mine)
  // 按标称峰值，矩阵乘占大头：Norm 换得再快，省下的也只是它那一块
  assert.ok(bills[0].parts.matmul.gpuUs > bills[0].parts.norm.gpuUs)
})

test('数据小时 GPU 在等 CPU：多走的 Python 不超过分界（示意开销下 55 µs）就比原模型快，正好在分界上一样快', () => {
  assert.ok(TABLE_ROWS.small.every((norm) => forwardBill('small', norm, SPEC_PEAK).bound === 'cpu'))
  const edge = breakEvenExtraUs(SPEC_PEAK)
  assert.equal(edge, 55)
  assert.ok(Math.abs(speedup('small', 'mine', SPEC_PEAK, edge) - 1) < 1e-12)
  assert.ok(speedup('small', 'mine', SPEC_PEAK, edge - EXTRA_US.step) > 1)
  assert.ok(speedup('small', 'mine', SPEC_PEAK, edge + EXTRA_US.step) < 1)
})

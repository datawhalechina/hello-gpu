import assert from 'node:assert/strict'
import test from 'node:test'
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '../../docs/course/hardware.ts'
import { SIM_PARAMS } from '../../docs/sim/params.ts'
import { BOOK_WAVE } from '../../docs/forge/first-real-kernel/kernel.ts'
import {
  BOOK_DEVICE, CHALLENGE_MULTIPLES, FIXED_GROUP_ELEMENTS, FIXED_MULTIPLES, HIP_BLOCKS, LAUNCH_CASES, LAUNCH_STEPS, N,
  SIMDS_PER_CU, SLOTS_PER_CU, SLOTS_PER_SIMD, TRITON_BLOCKS, TRITON_WARPS, TUNE_WARPS, caseMarks, coverage, fillOf,
  fitsModel, launchDevice, launchShape, shareText,
} from '../../docs/forge/route-advanced/launch.ts'

/** 2-6 路线进阶：三段探索和挑战里的数（启动配置、每组多大、组数定死以后）。 */

const RX = HARDWARE_DEVICES[DEFAULT_DEVICE_ID].params

// ── 一张卡：一个 CU 最多住几个 wave ─────────────────────────────────────────

test('住几个 wave 和新手村模拟器同一套数：每条 SIMD 16 个，一个 CU 2 条，模拟器的一个 WGP 正好是两个 CU', () => {
  assert.equal(SLOTS_PER_SIMD, SIM_PARAMS.waveSlots)
  assert.equal(SIMDS_PER_CU, RX.simdsPerCu.value)
  assert.equal(SLOTS_PER_CU, 32)
  // 场景把按 WGP 算出的组数平均分给两个 CU：模拟器的 WGP 要和 hardware.json 的 CU、SIMD 数对得上
  assert.equal(SIM_PARAMS.simds, RX.simdsPerCu.value * RX.cusPerWgp.value)
})

test('这套规则只管 RDNA 2 起的卡（gfx10.3、gfx11、gfx12）；更早的 RDNA、CDNA 和写法不对的都不算', () => {
  for (const gfx of ['gfx1201', 'gfx1200', 'gfx1151', 'gfx1100', 'gfx1036', 'gfx1030']) assert.equal(fitsModel(gfx), true, gfx)
  for (const gfx of ['gfx1012', 'gfx1010', 'gfx942', 'gfx950', 'gfx90a', 'gfx908']) assert.equal(fitsModel(gfx), false, gfx)
  for (const gfx of ['gfx12-generic', 'GFX1201', 'gfx1201:xnack-', 'gfx', '']) assert.equal(fitsModel(gfx), false, gfx)
})

test('本书的卡和 hardware.json 对得上：64 个 CU、wave 32，一共住得下 2048 个 wave', () => {
  assert.equal(BOOK_DEVICE.gfx, RX.gfx.value)
  assert.ok(fitsModel(BOOK_DEVICE.gfx))
  assert.equal(BOOK_DEVICE.cus, RX.cuCount.value)
  assert.ok(RX.waveSizes.value.includes(BOOK_DEVICE.wave))
  assert.equal(BOOK_DEVICE.wave, BOOK_WAVE)
  assert.equal(BOOK_DEVICE.mine, false)
  assert.equal(BOOK_DEVICE.cus * SLOTS_PER_CU, 2048)
})

test('导入了 RDNA 2 起的卡就按它的 CU 数算；卡片上没有 wave 大小时按 gfx 代号推，别的卡按本书的卡算', () => {
  assert.deepEqual(launchDevice({ name: 'RX 7900 XTX', gfx: 'gfx1100', cus: 96, wave: 32 }),
    { name: 'RX 7900 XTX', gfx: 'gfx1100', cus: 96, wave: 32, mine: true })
  assert.equal(launchDevice({ name: 'RX 7900 XTX', gfx: 'gfx1100', cus: 96, wave: null }).cus, 96)
  const others = [
    null, undefined,
    { name: 'MI300X', gfx: 'gfx942', cus: 304, wave: 64 }, // CDNA：名额和 SIMD 数都不一样
    { name: 'RX 5700 XT', gfx: 'gfx1010', cus: 40, wave: 32 }, // 第一代 RDNA：每条 SIMD 20 个
    { name: '?', gfx: 'gfx1100', cus: 96, wave: 64 }, // 按 wave 64 跑的不画
    { name: '?', gfx: 'gfx12-generic', cus: 64, wave: 32 },
    { name: '?', gfx: 'gfx1100', cus: 0, wave: 32 },
  ]
  for (const card of others) assert.equal(launchDevice(card), BOOK_DEVICE, JSON.stringify(card))
})

// ── 一个配置派出去的样子（同 hg.sweep） ──────────────────────────────────

test('组数、每组线程、每组 wave、每个 CU 分到的 wave、每个线程算几个，和 hello_gpu 的 hg.sweep 数得一样', () => {
  // 同 notebooks/common/tests/test_lab.py 的 test_sweep_counts_groups_waves_and_work_per_thread_for_both_routes：
  // N = 10000（不是 256、1024 的整数倍），这张卡 10 个 CU。
  const n = 10_000
  const configs = [
    { block: 256 },
    { block: 256, groups: 4 },
    { block: 1024, groups: 99 }, // 比派满还多：同 %%hip 的 grid_limit，按派满算
    { BLOCK: 1024, num_warps: 8 },
    { BLOCK: 4096 }, // num_warps 不写是 4
    { BLOCK: 1024, num_warps: 4, programs: 3 },
  ]
  const expected = {
    32: [[40, 256, 8, 32, n / (40 * 256)], [4, 256, 8, 3.2, n / (4 * 256)], [10, 1024, 32, 32, n / 10240],
      [10, 256, 8, 8, n / 2560], [3, 128, 4, 1.2, n / 384], [3, 128, 4, 1.2, n / 384]],
    64: [[40, 256, 4, 16, n / (40 * 256)], [4, 256, 4, 1.6, n / (4 * 256)], [10, 1024, 16, 16, n / 10240],
      [10, 512, 8, 8, n / 5120], [3, 256, 4, 1.2, n / 768], [3, 256, 4, 1.2, n / 768]],
  }
  for (const wave of [32, 64]) {
    configs.forEach((config, i) => {
      const s = launchShape(config, n, 10, wave)
      const [groups, threads, waves, perCu, perThread] = expected[wave][i]
      assert.deepEqual([s.groups, s.threads, s.waves], [groups, threads, waves], `${JSON.stringify(config)} wave ${wave}`)
      assert.ok(Math.abs(s.perCu - perCu) < 1e-12 && Math.abs(s.perThread - perThread) < 1e-12, JSON.stringify(config))
      assert.equal(s.total, groups * waves)
    })
  }
})

test('派满组时，Notebook 扫的每个配置派出的 wave 都比本书的卡住得下的多，一个 CU 住满整组', () => {
  const { cus, wave } = BOOK_DEVICE
  const configs = [...HIP_BLOCKS.map((block) => ({ block })),
    ...TRITON_BLOCKS.flatMap((BLOCK) => TRITON_WARPS.map((num_warps) => ({ BLOCK, num_warps })))]
  for (const config of configs) {
    const f = fillOf(launchShape(config, N, cus, wave), cus)
    assert.ok(f.times >= 1, JSON.stringify(config))
    assert.equal(f.ratio, 1, JSON.stringify(config))
    assert.ok(Number.isInteger(f.groupsAtOnce), `${JSON.stringify(config)}：一个 CU 住整数组`)
  }
  // 一组 2 个 wave：名额够住 32 组，一个 WGP 最多 32 组也正好，平均每个 CU 16 组
  assert.equal(fillOf(launchShape({ block: 64 }, N, cus, wave), cus).groupsAtOnce, 16)
  // HIP 一个线程算一个元素：组大小怎么换，一共派出的 wave 都一样多，是住得下的 1024 倍
  for (const block of HIP_BLOCKS) {
    const s = launchShape({ block }, N, cus, wave)
    assert.equal(s.total, N / wave)
    assert.equal(s.perThread, 1)
  }
  // Triton：BLOCK = 256、num_warps = 16 时线程比元素多，每个线程分 0.5 个
  assert.equal(launchShape({ BLOCK: 256, num_warps: 16 }, N, cus, wave).perThread, 0.5)
  assert.equal(launchShape({ BLOCK: 4096, num_warps: 1 }, N, cus, wave).perThread, 128)
})

test('组数定死：每个 CU 4 组、每组 256 个线程正好住满；每个 CU 1 组时，256 个线程只住四分之一，1024 个才住满', () => {
  const { cus, wave } = BOOK_DEVICE
  const fill = (config) => fillOf(launchShape(config, N, cus, wave), cus)
  assert.deepEqual(fill({ block: 256, groups: 4 * cus }), { groupsAtOnce: 4, resident: 32, ratio: 1, times: 1 })
  assert.equal(fill({ block: 256, groups: cus }).ratio, 1 / 4)
  assert.equal(fill({ block: 1024, groups: cus }).ratio, 1)
  // 派的组比住得下的多：住满，剩下的排队（times > 1）
  assert.deepEqual(fill({ block: 1024, groups: 4 * cus }), { groupsAtOnce: 1, resident: 32, ratio: 1, times: 4 })
  // Triton 默认 num_warps = 4：每个 CU 4 个 program 住一半，1 个 program 住八分之一
  assert.equal(fill({ BLOCK: 1024, num_warps: 4, programs: 4 * cus }).ratio, 1 / 2)
  assert.equal(fill({ BLOCK: 1024, num_warps: 4, programs: cus }).ratio, 1 / 8)
  // 挑战的旋钮：每个 CU 1 组或 4 组，num_warps 都是 2 的幂
  assert.deepEqual([...CHALLENGE_MULTIPLES], [1, 4])
  for (const w of TUNE_WARPS) assert.equal(w & (w - 1), 0, `${w}`)
})

test('配置写错时直接报错，不画出半截的图；一组超过 1024 个线程也报错', () => {
  assert.throws(() => launchShape({ block: 0 }, N, 64, 32), /正整数/)
  assert.throws(() => launchShape({ BLOCK: 1024, num_warps: 1.5 }, N, 64, 32), /正整数/)
  assert.throws(() => launchShape({ block: 256 }, N, 64, 48), /32 和 64/)
  assert.throws(() => fillOf(launchShape({ block: 2048 }, N, 64, 32), 64), RangeError)
})

// ── 组数定死以后：写到了几个，循环要几轮 ─────────────────────────────────

test('组数定死、一个线程只算一个：没写到的正好是 n − 组数 × 每组管的元素；补上循环全部写到', () => {
  const { cus } = BOOK_DEVICE
  for (const route of ['hip', 'triton']) {
    const per = FIXED_GROUP_ELEMENTS[route]
    for (const m of FIXED_MULTIPLES) {
      const groups = m * cus
      const once = coverage(N, groups, per, false)
      assert.equal(once.missing, N - groups * per, `${route} × ${m}`)
      assert.equal(once.rounds, 1)
      const looped = coverage(N, groups, per, true)
      assert.equal(looped.missing, 0)
      assert.equal(looped.rounds, Math.ceil(N / (groups * per)))
    }
    // 派满时一轮就盖住 n，不补循环也写全
    assert.equal(coverage(N, Math.ceil(N / per), per, false).missing, 0)
  }
  // 热身那一行：本书的卡 4 倍 CU 数、每组 256 个线程，只写到开头 65536 个，是 n 的 1/1024
  const warm = coverage(N, 4 * cus, 256, false)
  assert.equal(warm.written, 65_536)
  assert.equal(shareText(warm.written, N), '1/1,024')
  // 循环的最后一轮可以只盖住一部分：n 不是一轮的整数倍时，轮数向上取整
  assert.equal(coverage(1000, 2, 128, true).rounds, 4)
})

test('占比整除时写成 1/k，否则写百分数', () => {
  assert.equal(shareText(8, 32), '1/4')
  assert.equal(shareText(32, 32), '全部')
  assert.equal(shareText(0, 32), '0')
  assert.equal(shareText(3, 32), '9.38%')
})

// ── 启动配置：写错了，在哪一步报出来 ──────────────────────────────────────

test('每种情况的五步：报错以后的步骤都没走到，出错在前、报错在后；用缓存只出现在 Triton 的编译这一步', () => {
  for (const route of ['hip', 'triton']) {
    const steps = LAUNCH_STEPS[route]
    const cases = LAUNCH_CASES[route]
    assert.equal(new Set(cases.map((c) => c.id)).size, cases.length, `${route} 的 id 不能重复`)
    // 默认的第一种是配置对的：五步都过
    assert.deepEqual([...cases[0].steps], steps.map(() => 'ok'), route)
    for (const c of cases) {
      assert.equal(c.steps.length, steps.length, `${route}/${c.id}`)
      const { reported, fault } = caseMarks(c)
      assert.ok(c.steps.filter((s) => s === 'error').length <= 1, `${route}/${c.id}`)
      if (reported >= 0) {
        assert.ok(c.steps.slice(reported + 1).every((s) => s === 'skip'), `${route}/${c.id}：报错以后的步骤没走到`)
        assert.ok(c.steps.slice(0, reported).every((s) => s !== 'skip'), `${route}/${c.id}：报错之前的步骤都走过`)
        assert.ok(c.fix, `${route}/${c.id}：报了错就要写怎么改`)
      } else {
        assert.ok(!c.steps.includes('skip'), `${route}/${c.id}：没报错就五步都走`)
      }
      if (fault >= 0 && reported >= 0) assert.ok(fault < reported, `${route}/${c.id}：出错在前，报错在后`)
      c.steps.forEach((s, i) => {
        if (s === 'cached') assert.ok(route === 'triton' && steps[i].label === '编译', `${route}/${c.id}`)
      })
    }
  }
})

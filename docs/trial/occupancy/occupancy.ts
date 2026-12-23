/**
 * 3-4 占用率与寄存器压力：关卡页三个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-occupancy.test.mjs）。
 *
 * - 占用率：一条 SIMD 最多同时住几个 wave。一个 wave 先要分到 VGPR、一个 wave 槽，它那一组还要分到 LDS，才住得进来
 *   （ISA 3.3.2.1、3.3.5、2.3 节）；一组（work-group）的资源一起分、一起还（GPUOpen《Occupancy explained》），所以按整组算。
 *   算法用新手村模拟器的 occupancy()（docs/sim/timing.ts，规则的形式同真机），参数换成本书那张卡的：hardware.json 里
 *   RX 9070 XT 的 VGPR、LDS 和线程块的几项，wave 槽见 WAVE_SLOTS。
 * - 编译样例：samples.json。scripts/course/occupancy-samples.py 在参考机器上把 Notebook 里的 add_batch 换几组配置编成
 *   gfx1201 的汇编（编译器同这一关参考运行里的 hg.occupancy），用 hello_gpu.registers（hg.occupancy 的同一份代码）读出
 *   VGPR、scratch、编译器写的占用率、每个 lane 在路上的读；还有 2-6 参考运行用的 add_loop、add_pair 每个 lane 在路上的读。
 * - 实测：2-6 关的参考记录（实验档案馆）里，组数定死时每条 SIMD 平均派几个 wave 的耗时和带宽（RESIDENCY）；这一关的
 *   参考记录里 hg.residency 的带宽和挑战的耗时（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */
import data from './samples.json' with { type: 'json' }
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '../../course/hardware.ts'
import { occupancy } from '../../sim/timing.ts'
import { BYTES_PER_REGISTER, N } from '../rdna4-microarch/microarch.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-occupancy'

export type Route = 'hip' | 'triton'

// ── 本书那张卡的资源（hardware.json） ─────────────────────────────────────────

/** 本书那张卡（RX 9070 XT）：计算器和正文都按它的参数算。 */
export const BOOK = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]

function param(key: string): number {
  const value = BOOK.params[key]?.value
  if (typeof value !== 'number') throw new Error(`hardware.json 里 ${BOOK.name} 缺少 ${key}，算不了占用率`)
  return value
}

/** 这一关的 kernel 都按 wave32 编：一个 wave 32 个 lane。 */
export const LANES = N.lanes
/** 一个 WGP 4 条 SIMD（两个 CU，每个 2 条）。 */
export const SIMDS_PER_WGP = N.simdsPerWgp
/** 一条 SIMD 的 VGPR，按 wave32 数（每个 lane 一份 32 位）：192 KB ÷ (32 × 4 字节) = 1536 个。 */
export const VGPRS_PER_SIMD = N.vgprRows
/** VGPR 按块分给 wave：1536 个的芯片 wave32 下 24 个一块（ISA 3.3.2.1 节）。 */
export const VGPR_GRANULE = param('vgprGranule')
/** 一个 wave 最多 256 个 VGPR（ISA 3.3.2.1 节）。 */
export const MAX_VGPRS = param('vgprsPerThread')
/** 一个 WGP 的 LDS、一组最多要多少、按多大一块分（字节；ISA 1.2.2.1、2.3、3.3.5 节）。 */
export const LDS_PER_WGP = param('ldsPerWgp') * 1024
export const LDS_PER_GROUP = param('ldsPerBlock') * 1024
export const LDS_GRANULE = param('ldsGranule')
/** 一个 WGP 最多住 32 组（只有一个 wave 的组不算），一组最多 1024 个线程（ISA 2.3 节）。 */
export const GROUPS_PER_WGP = param('groupsPerWgp')
export const THREADS_PER_GROUP = param('threadsPerGroup')
/** SGPR 不算进占用率：每个 wave 固定分 106 个（ISA 3.3.1.1 节），总是够。 */
export const SGPRS_PER_WAVE = param('sgprsPerWave')

/**
 * wave 槽：参考机器上 rocminfo 报每个 CU 2 条 SIMD、最多 32 个 wave（2-6 参考记录里「附：rocminfo 报的 wave 名额」那个单元，
 * 单测核对档案原文），合每条 SIMD 16 个。LLVM 的 AMDGPU 后端从 gfx10.3 起也按 16 算
 * （getMaxWavesPerEU）；RDNA4 的指令集手册没写这个数，hardware.json 只收官方资料，所以不放在那里。
 */
export const ROCMINFO = { entry: 'forge-route-advanced/hip-rx-9070-xt-2026-12-23', simdsPerCu: 2, maxWavesPerCu: 32 } as const
export const WAVE_SLOTS = ROCMINFO.maxWavesPerCu / ROCMINFO.simdsPerCu
/** 一个 wave 最多同时有几条向量读在路上：LOADcnt 是 6 位的计数器（ISA 5.7.1 节），再发一条就要等。 */
export const LOADCNT_MAX = 2 ** 6 - 1

// ── 占用率：一条 SIMD 最多住几个 wave ──────────────────────────────────────────

export type Limiter = 'vgpr' | 'lds' | 'slots'

export const LIMITER_NAMES: Record<Limiter, string> = { vgpr: 'VGPR', lds: 'LDS', slots: 'wave 槽' }

export interface OccupancyCase {
  /** 每个 lane 用几个 VGPR（1–256，汇编元数据的 vgpr_count）。 */
  vgpr: number
  /** 每组几个 wave（HIP：block ÷ 32；Triton：num_warps）。 */
  wavesPerGroup: number
  /** 每组要多少字节 LDS（0–64 KB）。 */
  lds: number
}

export interface OccupancyResult {
  /** 按块分到几个 VGPR。 */
  alloc: number
  /** 只看 VGPR、不管整组：一条 SIMD 放得下几个 wave（1536 ÷ 分到的）。 */
  vgprWaves: number
  /** 每组的 LDS 分到几块（1 KB 一块）；不占 LDS 是 0。 */
  ldsBlocks: number
  /** 三样各让一个 WGP 住几组；不占 LDS 时 lds 是 null。 */
  groups: Record<Limiter, number | null>
  /** 三样各让一条 SIMD 平均住几个 wave（按整组住；可能不是整数）；不占 LDS 时 lds 是 null。 */
  limits: Record<Limiter, number | null>
  /** 一个 WGP 住几组。 */
  resident: number
  /** 占用率：一条 SIMD 平均最多住几个 wave。 */
  waves: number
  /** 卡在哪样：几样一样少时都列，按 VGPR、LDS、wave 槽的顺序。 */
  limiter: Limiter[]
}

/** 一个 wave 用 vgpr 个 VGPR 时按块分到几个。 */
export function allocOf(vgpr: number): number {
  return Math.ceil(Math.max(1, vgpr) / VGPR_GRANULE) * VGPR_GRANULE
}

/** 一条 SIMD 最多住几个 wave（占用率），按整组算；参数超出范围时抛 RangeError（同模拟器）。 */
export function occupancyOf({ vgpr, wavesPerGroup, lds }: OccupancyCase): OccupancyResult {
  const o = occupancy({
    vgprs: vgpr, block: wavesPerGroup * LANES, lds, wave: LANES as 32,
    waveSlots: WAVE_SLOTS, vgprsPerSimd: VGPRS_PER_SIMD, vgprGranule: VGPR_GRANULE, maxVgprs: MAX_VGPRS,
    simds: SIMDS_PER_WGP, ldsBytes: LDS_PER_WGP, ldsGranule: LDS_GRANULE, maxLdsPerBlock: LDS_PER_GROUP,
    maxBlocks: GROUPS_PER_WGP, maxBlockThreads: THREADS_PER_GROUP,
  })
  const perSimd = (groups: number) => (groups * wavesPerGroup) / SIMDS_PER_WGP
  const alloc = allocOf(vgpr)
  const ldsBlocks = Math.ceil(lds / LDS_GRANULE)
  const groups: Record<Limiter, number | null> = {
    vgpr: Math.floor((SIMDS_PER_WGP * Math.floor(VGPRS_PER_SIMD / alloc)) / wavesPerGroup),
    lds: ldsBlocks ? Math.floor(LDS_PER_WGP / (ldsBlocks * LDS_GRANULE)) : null,
    slots: Math.floor((SIMDS_PER_WGP * WAVE_SLOTS) / wavesPerGroup),
  }
  const limits: Record<Limiter, number | null> = {
    vgpr: perSimd(groups.vgpr as number),
    lds: groups.lds === null ? null : perSimd(groups.lds),
    slots: perSimd(groups.slots as number),
  }
  const limiter = (['vgpr', 'lds', 'slots'] as const).filter((k) => limits[k] === o.wavesPerSimd)
  return {
    alloc, vgprWaves: Math.floor(VGPRS_PER_SIMD / alloc), ldsBlocks, groups, limits,
    resident: o.blocks, waves: o.wavesPerSimd, limiter,
  }
}

// ── 预算：编译器最多给一个 wave 几个 VGPR ──────────────────────────────────────

/**
 * launch bounds：null 是不写；[每组最多几个线程] 或 [每组最多几个线程, 每条 SIMD 至少住几个 wave]
 * （HIP 文档 __launch_bounds__ 一节）。
 */
export type Bounds = readonly number[] | null

/**
 * 编译器给每个 wave 的 VGPR 预算：一组最多的线程要一起住进同一个 WGP，4 条 SIMD 每条要住得下 ⌈一组的 wave ÷ 4⌉ 个；
 * launch bounds 的第二个数再要求每条 SIMD 至少住几个。预算 = 1536 ÷ 要住的个数，往下取到 24 的倍数，最多 256 个
 * （LLVM AMDGPU 后端的 getMaxNumVGPRs）。
 */
export function vgprBudget(maxThreads: number, minWaves = 1): number {
  const perSimd = Math.max(Math.ceil(Math.ceil(maxThreads / LANES) / SIMDS_PER_WGP), minWaves)
  return Math.min(MAX_VGPRS, Math.floor(VGPRS_PER_SIMD / perSimd / VGPR_GRANULE) * VGPR_GRANULE)
}

/** HIP：不写 launch bounds 时按一组最多 1024 个线程算。 */
export function hipBudget(bounds: Bounds): number {
  return bounds ? vgprBudget(bounds[0], bounds[1] ?? 1) : vgprBudget(THREADS_PER_GROUP)
}

/** Triton：一个 program 一组，num_warps 个 wave（AMD 后端照它写 max_flat_workgroup_size）。 */
export function tritonBudget(warps: number): number {
  return vgprBudget(warps * LANES)
}

export function boundsText(bounds: Bounds): string {
  return bounds ? `__launch_bounds__(${bounds.join(', ')})` : '不写 launch bounds'
}

// ── 编译样例（samples.json，参考机器上编的） ──────────────────────────────────

export interface SampleRow {
  /** 每个 lane 用几个 VGPR（vgpr_count），按块分到几个。 */
  vgpr: number
  alloc: number
  /** 每个 lane 的 scratch 字节（private_segment_fixed_size），元数据写的溢出个数，汇编里 scratch_ 开头的指令几条。 */
  scratch: number
  spilled: number
  scratchOps: number
  /** 一组的 LDS 字节。 */
  lds: number
  /** hg.occupancy 的三项（不按整组），编译器写的占用率（; Occupancy），hg.occupancy 取的占用率和卡在哪样。 */
  limits: Record<string, number | null>
  compiler: number | null
  waves: number
  limiter: string
  /** kernel 允许的最大一组线程数（max_flat_workgroup_size）。 */
  maxBlock: number | null
  /** 每个 lane 同时在路上的读：最多多少字节，那时有几条读（同 hg.isa 的数法，按写下的顺序数，不管 LOADcnt 的上限）。 */
  inflight: number
  inflightLoads: number
}

export interface HipRow extends SampleRow {
  C: number
  bounds: number[] | null
}

export interface TritonRow extends SampleRow {
  BLOCK: number
  warps: number
  stages: number
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 每一份 add_batch 都是 WGP 模式（元数据 workgroup_processor_mode: 1），汇编里都没有动态 VGPR 的 s_alloc_vgpr（ISA 3.3.3 节）。 */
export const ALL_WGP = data.allWgp as boolean
export const DYNAMIC_VGPR = data.dynamicVgpr as boolean
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as Record<Route, string[]>
export const HIP_ROWS = data.hip as HipRow[]
export const TRITON_ROWS = data.triton as TritonRow[]
/** heavy 的汇编里头几条 scratch 指令：HIP 是 C = 64 不写 launch bounds，Triton 是 BLOCK = 8192、num_warps = 1。 */
export const SPILL_LINES = data.spill as Record<Route, string[]>
/** HIP 版按每组 256 个线程算（%%hip kernel 的默认 block）：一组 8 个 wave。 */
export const HIP_BLOCK = data.hipBlock
export const HIP_WAVES_PER_GROUP = HIP_BLOCK / LANES

const unique = <T>(values: T[]): T[] => values.filter((v, i) => values.findIndex((w) => JSON.stringify(w) === JSON.stringify(v)) === i)

export const HIP_CS = unique(HIP_ROWS.map((r) => r.C))
export const HIP_BOUNDS: Bounds[] = unique(HIP_ROWS.map((r) => r.bounds))
export const TRITON_BLOCKS = unique(TRITON_ROWS.map((r) => r.BLOCK))
export const TRITON_WARPS = unique(TRITON_ROWS.map((r) => r.warps))
export const TRITON_STAGES = unique(TRITON_ROWS.map((r) => r.stages))

export function hipRow(c: number, bounds: Bounds): HipRow {
  const key = JSON.stringify(bounds)
  const row = HIP_ROWS.find((r) => r.C === c && JSON.stringify(r.bounds) === key)
  if (!row) throw new Error(`samples.json 里没有 C = ${c}、${boundsText(bounds)} 这一份`)
  return row
}

export function tritonRow(block: number, warps: number, stages: number): TritonRow {
  const row = TRITON_ROWS.find((r) => r.BLOCK === block && r.warps === warps && r.stages === stages)
  if (!row) throw new Error(`samples.json 里没有 BLOCK = ${block}、num_warps = ${warps}、num_stages = ${stages} 这一份`)
  return row
}

/** 要的 VGPR：寄存器里的，加上存进 scratch 的（4 字节算一个；同 hg.occupancy 的 vgpr_needed）。 */
export function neededOf(row: SampleRow): number {
  return row.vgpr + Math.ceil(row.scratch / BYTES_PER_REGISTER)
}

/** 2-6 参考运行用的 kernel 每个 lane 同时在路上的读（同 hg.isa 的数法）。 */
export const LOOP_INFLIGHT = data.loops as {
  hip: Record<'add_loop' | 'add_pair', { vgpr: number; inflight: number; inflightLoads: number }>
  triton: Record<string, { vgpr: number; inflight: number; inflightLoads: number }>
}

// ── 实测：2-6 的参考记录，派几个 wave 才够 ────────────────────────────────────

export interface ResidencyPoint {
  /** hg.sweep 表里这一行的名字。 */
  config: string
  /** 平均每条 SIMD 派几个 wave：组数 × 每组 wave ÷ SIMD 数（参考机器 64 个 CU、128 条 SIMD）。 */
  waves: number
  ms: number
  gbps: number
}

export interface ResidencySeries {
  id: string
  /** 图例上的名字和一句说明。 */
  name: string
  note: string
  /** 档案里这张表所在单元的代码含有的一段文字（单测按它找单元）。 */
  code: string
  /** 每个 lane 同时在路上的读（字节：这份源码在参考机器上编出的汇编数的）。 */
  perLane: number
  points: ResidencyPoint[]
}

export interface ResidencyRoute {
  entry: string
  /** 这几张表是怎么派的。 */
  launch: string
  series: ResidencySeries[]
}

/** 参考机器的 SIMD 数：64 个 CU，每个 2 条（档案里 hg.sweep 表头写的 CU 数，rocminfo 的 SIMDs per CU）。 */
export const REF_SIMDS = 64 * ROCMINFO.simdsPerCu

/**
 * 2-6 参考运行（AMD Radeon RX 9070 XT；FP32，n = 2²⁶，每次读写 12 × 2²⁶ 字节）里组数定死的几张表。
 * HIP：组数 64，每组 64 到 1024 个线程，一圈读 1 + 1 个的 add_loop（挑战）和 2 + 2 个的 add_pair（练习 3）。
 * Triton：练习 1，program 数是 CU 数的 1、2、8 倍；挑了三种 BLOCK、num_warps，每个 lane 一圈读 1 + 1、4 + 4、32 + 32 个。
 */
export const RESIDENCY: Record<Route, ResidencyRoute> = {
  hip: {
    entry: 'forge-route-advanced/hip-rx-9070-xt-2026-12-23',
    launch: '组数 64（等于 CU 数），每组 64 到 1024 个线程',
    series: [
      {
        id: 'add_loop', name: 'add_loop', note: '每个线程一圈读 1 + 1 个', code: 'one = hg.sweep(',
        perLane: LOOP_INFLIGHT.hip.add_loop.inflight,
        points: [
          { config: 'block=64, groups=64', waves: 1, ms: 4.303, gbps: 187.2 },
          { config: 'block=128, groups=64', waves: 2, ms: 2.142, gbps: 375.9 },
          { config: 'block=256, groups=64', waves: 4, ms: 1.414, gbps: 569.7 },
          { config: 'block=512, groups=64', waves: 8, ms: 1.342, gbps: 600.1 },
          { config: 'block=1024, groups=64', waves: 16, ms: 1.324, gbps: 608.1 },
        ],
      },
      {
        id: 'add_pair', name: 'add_pair', note: '每个线程一圈读 2 + 2 个', code: 'add_pair(x, y',
        perLane: LOOP_INFLIGHT.hip.add_pair.inflight,
        points: [
          { config: 'block=64, groups=64', waves: 1, ms: 2.428, gbps: 331.6 },
          { config: 'block=128, groups=64', waves: 2, ms: 1.468, gbps: 548.5 },
          { config: 'block=256, groups=64', waves: 4, ms: 1.321, gbps: 609.8 },
          { config: 'block=512, groups=64', waves: 8, ms: 1.335, gbps: 603.2 },
          { config: 'block=1024, groups=64', waves: 16, ms: 1.347, gbps: 597.8 },
        ],
      },
    ],
  },
  triton: {
    entry: 'forge-route-advanced/triton-rx-9070-xt-2026-12-23',
    launch: 'program 数是 CU 数的 1、2、8 倍（64、128、512）',
    series: [
      {
        id: '128/4', name: 'BLOCK=128, num_warps=4', note: '每个 lane 一圈读 1 + 1 个', code: 'once = hg.sweep(',
        perLane: LOOP_INFLIGHT.triton['128/4'].inflight,
        points: [
          { config: 'BLOCK=128, num_warps=4, programs=64', waves: 2, ms: 2.238, gbps: 359.9 },
          { config: 'BLOCK=128, num_warps=4, programs=128', waves: 4, ms: 1.452, gbps: 554.8 },
          { config: 'BLOCK=128, num_warps=4, programs=512', waves: 16, ms: 1.322, gbps: 609.4 },
        ],
      },
      {
        id: '128/1', name: 'BLOCK=128, num_warps=1', note: '每个 lane 一圈读 4 + 4 个', code: 'once = hg.sweep(',
        perLane: LOOP_INFLIGHT.triton['128/1'].inflight,
        points: [
          { config: 'BLOCK=128, num_warps=1, programs=64', waves: 0.5, ms: 2.259, gbps: 356.4 },
          { config: 'BLOCK=128, num_warps=1, programs=128', waves: 1, ms: 1.458, gbps: 552.2 },
          { config: 'BLOCK=128, num_warps=1, programs=512', waves: 4, ms: 1.322, gbps: 609.1 },
        ],
      },
      {
        id: '1024/1', name: 'BLOCK=1024, num_warps=1', note: '每个 lane 一圈读 32 + 32 个', code: 'once = hg.sweep(',
        perLane: LOOP_INFLIGHT.triton['1024/1'].inflight,
        points: [
          { config: 'BLOCK=1024, num_warps=1, programs=64', waves: 0.5, ms: 1.337, gbps: 602.4 },
          { config: 'BLOCK=1024, num_warps=1, programs=128', waves: 1, ms: 1.346, gbps: 598.4 },
          { config: 'BLOCK=1024, num_warps=1, programs=512', waves: 4, ms: 1.376, gbps: 585.1 },
        ],
      },
    ],
  },
}

/** 带宽（或速度）到这个 kernel 最快那一档的几成，算派够了（同 hg.residency）。 */
export const ENOUGH = 0.9

/** 一条 SIMD 同时在路上的读（字节）：派的 wave × 32 个 lane × 每个 lane 在路上的读。 */
export function simdInflight(series: ResidencySeries, point: ResidencyPoint): number {
  return point.waves * LANES * series.perLane
}

/** 带宽到这条线最快那一档九成的、派得最少的那一点。占几成按显示的精度（整数百分比）判：写出来是 90% 就算到了。 */
export function enoughOf(series: ResidencySeries): ResidencyPoint {
  const best = Math.max(...series.points.map((p) => p.gbps))
  const enough = series.points.filter((p) => Math.round((p.gbps / best) * 100) >= ENOUGH * 100)
  return enough.reduce((a, b) => (b.waves < a.waves ? b : a))
}

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆；FP32，n = 2²⁴，每次读写 12 × 2²⁴ 字节）。数从条目的单元输出（hg.residency、
 * hg.compare 打印的表）里照抄，单测逐个核对档案原文。
 * - residency：动手第三段 hg.residency 比的两个 add_batch，每条 SIMD 平均派 1、2、4、8、16 个 wave 时的带宽（GB/s）。
 * - slow：挑战「heavy 放不下」那一段 heavy 和 add 的耗时；mine 是参考解（HIP：C 改成 16；Triton：num_warps 改成 4），在
 *   「拿证据」那一段计时。
 * - fixes：参考运行末尾附加的一个单元，几种松绑的写法和 add、heavy 在同一张表里计时（同挑战的启动配置）。
 */
export const HERE = {
  hip: {
    entry: 'trial-occupancy/hip-rx-9070-xt-2026-12-23',
    residency: { waves: [1, 2, 4, 8, 16], series: { 'C=1': [185.6, 378.6, 565.8, 600.9, 598.2], 'C=16': [544.3, 593.5, 405.4, 456.6, 373.4] } },
    slow: { add: 0.3349, heavy: 0.5737 },
    mine: { add: 0.3345, mine: 0.3541 },
    fixes: { add: 0.3347, heavy: 0.5736, 'C=64, (256)': 0.3641, 'C=32': 0.3626, 'C=16': 0.3544, 'C=8': 0.3471 },
  },
  triton: {
    entry: 'trial-occupancy/triton-rx-9070-xt-2026-12-23',
    residency: { waves: [1, 2, 4, 8, 16], series: { 'BLOCK=32': [193.6, 384.5, 564.9, 598.2, 590.7], 'BLOCK=512': [600.2, 591.6, 586.0, 582.2, 578.6] } },
    slow: { add: 0.3405, heavy: 0.4085 },
    mine: { add: 0.3409, mine: 0.3575 },
    fixes: {
      add: 0.3405, heavy: 0.4079, 'BLOCK=8192, num_warps=2': 0.3557, 'BLOCK=8192, num_warps=4': 0.3581,
      'BLOCK=8192, num_warps=8': 0.3481, 'BLOCK=1024': 0.3507, 'BLOCK=512': 0.3469,
    },
  },
} as const

/** 速度是 add 的几成：add 的耗时 ÷ 这一个的耗时，两位小数（同 hg.compare 的「相对 add」）。 */
export function speedText(add: number, ms: number): string {
  return (add / ms).toFixed(2)
}

/** 带宽到这条线最快那一档九成的、派得最少的那一档（同 hg.residency 的 enough）。 */
export function enoughWaves(waves: readonly number[], gbps: readonly number[]): number {
  const best = Math.max(...gbps)
  return waves[gbps.findIndex((value) => value >= ENOUGH * best)]
}

// ── 写法 ───────────────────────────────────────────────────────────────────

/** 字节数：不到 1 KB 写字节，整 KB 写 KB，别的写一位小数（同 hg.occupancy 的 _kib）。 */
export function bytesText(bytes: number): string {
  if (bytes < 1024) return `${bytes} 字节`
  const kb = bytes / 1024
  return Number.isInteger(kb) ? `${kb} KB` : `${kb.toFixed(1)} KB`
}

/** wave 数：整数照写，别的最多两位小数（平均每条 SIMD 1.5 个）。 */
export function wavesText(waves: number): string {
  return Number.isInteger(waves) ? String(waves) : String(Number(waves.toFixed(2)))
}

export function percentText(fraction: number): string {
  return `${Math.round(fraction * 100)}%`
}

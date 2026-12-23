/**
 * 3-7 GEMM 一：分块与复用：关卡页三个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-gemm-tiling.test.mjs）。
 *
 * - 分块的账：同 Notebook 里的 hg.tiles（notebooks/common/src/hello_gpu/gemm.py 的模块说明）。C = A @ B，A 是 M × K，
 *   B 是 K × N，FP32、按行存。一组算 C 的一块 BM × BN，K 一圈走 BK：读进来的 A 的每个数用 BN 次、B 的每个数用 BM 次，
 *   算术强度 BM·BN ÷ (2·(BM + BN)) FLOP/字节；A 一共读 ceil(N / BN) 遍、B 读 ceil(M / BM) 遍；LDS 是 A、B 各一块乘份数。
 * - tile 选择游戏（探索二）：每种分块的寄存器、LDS 取编译样例（samples.json，参考机器上编的）；占用率按 3-4 的规则（整组算，
 *   occupancy.ts 的 occupancyOf）。三条规则见 RULES：LDS 放得下、寄存器放得下、一条 SIMD 平均住得够 WAVE_MIN 个 wave。
 *   WAVE_MIN 和「组平均分到每条 SIMD」都是示意的简化，页面写明了。
 * - 双缓冲的时间线（探索三）：pipeline() 的示意模型，时间按「格」算，一圈的乘加 8 格；简化写在 pipeline 的说明里。
 * - 编译样例：samples.json。scripts/course/gemm-samples.py 在参考机器上把 Notebook 里的 kernel 编成 gfx1201 的汇编（编译器
 *   同这一关参考运行里的 hg.occupancy、hg.isa），用 hello_gpu.registers（hg.occupancy 的同一份代码）读出 VGPR、scratch、LDS，
 *   用 hg.isa 的代码列出几行的指令。
 * - 实测：2-4 关的参考记录（实验档案馆）里的峰值带宽、FMA 峰值和 4096³ 的 torch.mm（ROOF），单测核对档案原文；这一关的
 *   参考记录里动手三段 hg.rounds 和挑战 hg.compare 的耗时（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */
import data from './samples.json' with { type: 'json' }
import { BOOK, N } from '../rdna4-microarch/microarch.ts'
import { LDS_PER_GROUP, MAX_VGPRS, WAVE_SLOTS, occupancyOf, type Limiter } from '../occupancy/occupancy.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-gemm-tiling'

export type Route = 'hip' | 'triton'

export { BOOK, LDS_PER_GROUP, MAX_VGPRS, WAVE_SLOTS }

/** 本书那张卡：CU、WGP、SIMD 的个数（hardware.json）。 */
export const CUS = N.cus
export const WGPS = N.wgps
export const SIMDS = N.cus * N.simdsPerCu
export const LANES = N.lanes
/** FP32 一个数 4 字节。 */
export const FLOAT_BYTES = 4

/** 矩阵的大小（M = N = K）：挑战的大矩阵、小矩阵，Notebook 动手用的 n，再加一个更小的。 */
export const BIG = 4096
export const SMALL = 1024
export const HANDS_ON = 2048
export const TINY = 512
export const SIZES = [BIG, HANDS_ON, SMALL, TINY] as const

// ── 分块的账（同 hg.tiles） ─────────────────────────────────────────────────────

export interface Plan {
  /** 一组算 C 的几行、几列。 */
  BM: number
  BN: number
  /** K 一圈走几个。 */
  BK: number
  /** 一组几个线程。 */
  threads: number
  /** LDS 里 A、B 各放几份（双缓冲是 2）。 */
  buffers: number
}

/** 算术强度：一圈读 4·BK·(BM + BN) 字节，做 2·BM·BN·BK 次浮点运算（FLOP/字节，和 BK 无关）。不分块是 1 × 1 的块：0.25。 */
export function intensityOf(bm: number, bn: number): number {
  return (bm * bn) / (2 * (bm + bn))
}

/** C 一共几块（一组一块）。 */
export function groupsOf(bm: number, bn: number, m: number, n: number): number {
  return Math.ceil(m / bm) * Math.ceil(n / bn)
}

/** 一共读多少字节：A 读 ceil(N / BN) 遍、B 读 ceil(M / BM) 遍（按读指令算，中间经过各级缓存）。 */
export function readBytesOf(bm: number, bn: number, m: number, n: number, k: number): number {
  return FLOAT_BYTES * k * (m * Math.ceil(n / bn) + n * Math.ceil(m / bm))
}

/** 最少读多少：A、B 各读一遍。 */
export function minReadBytesOf(m: number, n: number, k: number): number {
  return FLOAT_BYTES * (m * k + k * n)
}

/** LDS：A、B 各一块，乘份数（hg.tiles 的「LDS（A、B 各一块）」）。编出来的可能不一样，见样例。 */
export function ldsOf(plan: Plan): number {
  return FLOAT_BYTES * plan.BK * (plan.BM + plan.BN) * plan.buffers
}

/** 每个线程算几个数。 */
export function perThreadOf(plan: Plan): number {
  return (plan.BM * plan.BN) / plan.threads
}

/** 2·M·N·K 次浮点运算。 */
export function flopsOf(m: number, n: number, k: number): number {
  return 2 * m * n * k
}

// ── 实测：2-4 的参考记录 ─────────────────────────────────────────────────────

/**
 * 2-4 参考运行（AMD Radeon RX 9070 XT；ROCm 10.0.0）：hg.peak() 测的峰值带宽和 FMA 峰值
 * （条目的 environment.peak，四舍五入到 hg.peak 打印的位数），hg.roofline 那张表里 4096 × 4096 的 torch.mm（FP32）。
 */
export const ROOF = {
  entry: 'forge-roofline/shared-rx-9070-xt-2026-12-23',
  gbps: 566.1,
  tflops: 48.89,
  mm: { n: 4096, ms: 8.986, tflops: 15.3 },
} as const

/** 照 2-4 测的峰值带宽，把这么多字节全从显存读一遍要几毫秒（推算的下限：重复读的落在缓存里时会更快）。 */
export function readMsOf(bytes: number): number {
  return (bytes / (ROOF.gbps * 1e9)) * 1e3
}

/** 照 2-4 测的 FMA 峰值，做完这么多浮点运算要几毫秒（推算的下限）。 */
export function computeMsOf(flops: number): number {
  return (flops / (ROOF.tflops * 1e12)) * 1e3
}

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆）。数从条目的单元输出（hg.rounds、hg.compare 打印的表）里照抄，单测逐个核对
 * 档案原文；耗时都是中位数（ms）。
 * - rounds：动手三段在 2048³ 上的 hg.rounds，名字同 Notebook 里交给 hg.rounds 的名字。reuse 是第一段的两种写法，tiles 是
 *   第二段的几种分块，double（HIP）是第三段的 tiled 和 double_buf，stages（Triton）是第三段的 num_stages 1、2、3。
 * - direct：挑战「直接算」的两张表（4096³、1024³），naive 和 torch.mm。
 * - big、small：挑战「拿证据」的两张表；mine 是参考解（HIP：128 × 128 的块、每个线程算 8 × 8 个数、LDS 双缓冲、查越界；
 *   Triton：块 64 × 128、BK = 16、4 个 wave、num_stages = 2）。
 * - ways：参考运行末尾附加的一个单元，几种写法和 torch.mm 在同一张表里计时（HIP：同一个 mine 换 T；Triton：几种配置）。
 */
export const HERE = {
  hip: {
    entry: 'trial-gemm-tiling/hip-rx-9070-xt-2026-12-23',
    rounds: {
      reuse: { naive: 20.8, 'tiled T=1': 6.291 },
      tiles: { 'T=1': 6.385, 'T=2': 3.807, 'T=4': 1.637, 'T=8': 1.134 },
      double: { 'tiled T=4': 1.652, 'double_buf T=4': 1.591, 'tiled T=8': 1.133, 'double_buf T=8': 1.102 },
    },
    direct: { big: { torch: 8.988, naive: 170.4 }, small: { torch: 0.1341, naive: 1.743 } },
    big: { torch: 9.002, mine: 9.755 },
    small: { torch: 0.1335, mine: 0.1968 },
    ways: {
      big: { torch: 9.003, 'T=1': 48.48, 'T=2': 29.53, 'T=4': 14.02, 'T=8（参考解）': 9.789 },
      small: { torch: 0.1336, 'T=1': 0.7632, 'T=2': 0.4679, 'T=4': 0.2252, 'T=8（参考解）': 0.2013 },
    },
  },
  triton: {
    entry: 'trial-gemm-tiling/triton-rx-9070-xt-2026-12-23',
    rounds: {
      reuse: { '16 × 16': 2.145, '64 × 64': 1.121 },
      tiles: { '32×32 · 1 个 wave': 1.758, '64×64 · 4 个 wave': 1.126, '128×128 · 8 个 wave': 1.181, '128×128 · 4 个 wave': 5.256 },
      stages: { 'num_stages=1': 1.122, 'num_stages=2': 1.069, 'num_stages=3': 1.103 },
    },
    direct: { big: { torch: 9.083, naive: 38.07 }, small: { torch: 0.1341, naive: 0.2932 } },
    big: { torch: 9.047, mine: 8.048 },
    small: { torch: 0.1331, mine: 0.1327 },
    ways: {
      big: {
        torch: 9.072, '16×16×16 · 1 个 wave': 38.47, '32×32×16 · 1 个 wave': 15.09, '64×64×16 · 4 个 wave': 9.719,
        '128×128×16 · 8 个 wave': 20.23, '128×128×16 · 8 个 wave · 2 级': 8.406, '64×128×16 · 4 个 wave · 2 级': 8.07,
      },
      small: {
        torch: 0.1341, '16×16×16 · 1 个 wave': 0.292, '32×32×16 · 1 个 wave': 0.1666, '64×64×16 · 4 个 wave': 0.1563,
        '128×128×16 · 8 个 wave': 0.2655, '128×128×16 · 8 个 wave · 2 级': 0.1373, '64×128×16 · 4 个 wave · 2 级': 0.1334,
      },
    },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

// ── 编译样例（samples.json，参考机器上编的） ──────────────────────────────────

export interface Built {
  vgpr: number
  alloc: number | null
  scratch: number
  /** 编出来的 LDS（字节）。 */
  lds: number
  /** 编译器在汇编里写的占用率（; Occupancy）。 */
  compiler: number | null
  /** hg.occupancy 打印的占用率。 */
  waves: number
}

export interface SampleOps {
  line: number
  source: string
  ops: { op: string; count: number }[]
}

export interface OrderSegment {
  name: string
  line: number
  first: number
  last: number
  ops: Record<string, number>
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as { hip: Record<'naive' | 'tiled' | 'double_buf', string[]>; triton: string[] }
/** HIP 版每组几个线程（Notebook 里 block=256）、hg.isa 看的是哪个 T。 */
export const HIP_BLOCK = data.hip.block
export const HIP_LISTED_T = data.hip.listedT
export const HIP_ROWS = data.hip.rows as Record<'tiled' | 'double_buf', (Built & { T: number })[]>
export const HIP_LINES = data.hip.lines as Record<'naive' | 'tiledLoad' | 'tiledCompute' | 'doubleIssue' | 'doubleWait' | 'doubleCompute', SampleOps>
export const HIP_ORDER = data.hip.order as Record<'tiled' | 'double_buf', OrderSegment[]>
/** Triton 版游戏里的 BK（同 Notebook 动手第二段），num_stages = 1。 */
export const TRITON_BK = data.triton.bk
export const TRITON_ROWS = data.triton.rows as (Built & { BM: number; BN: number; BK: number; warps: number })[]
export const TRITON_LISTED = data.triton.listed as { BM: number; BN: number; BK: number; warps: number }
export const TRITON_LINES = data.triton.lines as Record<'load' | 'dot', SampleOps>
export const STAGES_PLAN = data.triton.stagesPlan as { BM: number; BN: number; BK: number; warps: number }
export const STAGES = data.triton.stages as (Built & { stages: number; shapes: string[] })[]

/** 一行源码编出的某种指令几条（没有就是 0）。 */
export function opCount(sample: SampleOps, op: string): number {
  return sample.ops.find((o) => o.op === op)?.count ?? 0
}

/** 一行源码编出的、名字以 prefix 开头的指令一共几条（例如 global_load、ds_store）。 */
export function opsStarting(sample: SampleOps, prefix: string): number {
  return sample.ops.filter((o) => o.op.startsWith(prefix)).reduce((sum, o) => sum + o.count, 0)
}

// ── tile 选择游戏 ─────────────────────────────────────────────────────────

/** 示意的门槛：一条 SIMD 平均至少住几个 wave，才算住得够（不是手册里的规定，页面写明了）。 */
export const WAVE_MIN = 4

export interface Choice {
  route: Route
  /** 在这条路线的选项里唯一，例如 tiled-8、128x128-8。 */
  id: string
  /** Notebook 里的写法，例如「tiled T=8」「128×128 · 8 个 wave」。 */
  label: string
  plan: Plan
  /** HIP 版的写法（tiled 或 double_buf）和 T；Triton 版的 num_warps。 */
  kernel?: 'tiled' | 'double_buf'
  T?: number
  warps?: number
  /** 编译样例；没有（一个线程要算的数比一个 wave 最多的 VGPR 还多，没编）是 null。 */
  built: Built | null
}

/** HIP 版：tiled、double_buf 各换 T = 1、2、4、8、16（每组 256 个线程，BK = 16）。 */
export const HIP_TS = HIP_ROWS.tiled.map((r) => r.T)

/** Triton 版的块（BM × BN）和 num_warps：样例里编过的，加上一个线程要算的数太多、没编的。 */
export const TRITON_BLOCKS: readonly (readonly [number, number])[] = [[16, 16], [32, 32], [64, 64], [128, 64], [128, 128], [256, 128]]
export const TRITON_WARPS = [1, 2, 4, 8] as const

function hipChoice(kernel: 'tiled' | 'double_buf', t: number): Choice {
  const row = HIP_ROWS[kernel].find((r) => r.T === t)
  if (!row) throw new Error(`样例里没有 ${kernel} T=${t}`)
  return {
    route: 'hip', id: `${kernel}-${t}`, label: `${kernel} T=${t}`, kernel, T: t,
    plan: { BM: 16 * t, BN: 16 * t, BK: 16, threads: HIP_BLOCK, buffers: kernel === 'double_buf' ? 2 : 1 },
    built: row,
  }
}

function tritonChoice(bm: number, bn: number, warps: number): Choice {
  const row = TRITON_ROWS.find((r) => r.BM === bm && r.BN === bn && r.warps === warps) ?? null
  return {
    route: 'triton', id: `${bm}x${bn}-${warps}`, label: `${bm}×${bn} · ${warps} 个 wave`, warps,
    plan: { BM: bm, BN: bn, BK: TRITON_BK, threads: warps * LANES, buffers: 1 },
    built: row,
  }
}

export const CHOICES: Record<Route, readonly Choice[]> = {
  hip: (['tiled', 'double_buf'] as const).flatMap((k) => HIP_TS.map((t) => hipChoice(k, t))),
  triton: TRITON_BLOCKS.flatMap(([bm, bn]) => TRITON_WARPS.map((w) => tritonChoice(bm, bn, w))),
}

export function hipChoiceOf(kernel: 'tiled' | 'double_buf', t: number): Choice {
  return CHOICES.hip.find((c) => c.kernel === kernel && c.T === t) as Choice
}

export function tritonChoiceOf(bm: number, bn: number, warps: number): Choice {
  return CHOICES.triton.find((c) => c.plan.BM === bm && c.plan.BN === bn && c.warps === warps) as Choice
}

export type Rule = 'lds' | 'regs' | 'waves'

export interface Verdict {
  choice: Choice
  /** 矩阵的大小（M = N = K）。 */
  n: number
  intensity: number
  /** 一共读、最少读（字节）。 */
  read: number
  minRead: number
  groups: number
  /** 账上的 LDS（A、B 各一块乘份数），编出来的 LDS（没有样例时同账上的）。 */
  ldsPlan: number
  lds: number
  perThread: number
  /** 编出来的 VGPR；没有样例是 null。 */
  vgpr: number | null
  scratch: number | null
  /** 一组几个 wave。 */
  wavesPerGroup: number
  /** 资源让一条 SIMD 平均住几个 wave（3-4 的规则，整组算）、卡在哪样；放不下 LDS 或没有样例时是 null。 */
  resident: number | null
  limiter: Limiter[]
  /** 活够分的：组数 × 每组几个 wave ÷ SIMD 数（假设组平均分到每条 SIMD）。 */
  work: number
  /** 实际平均住几个：两样取小的；没有 resident 时是 null。 */
  live: number | null
  pass: Record<Rule, boolean>
  ok: boolean
}

/** 一种分块放到 n × n × n 上，三条规则各过没过（RULES）。 */
export function judge(choice: Choice, n: number): Verdict {
  const { plan, built } = choice
  const ldsPlan = ldsOf(plan)
  const lds = built ? built.lds : ldsPlan
  const groups = groupsOf(plan.BM, plan.BN, n, n)
  const wavesPerGroup = plan.threads / LANES
  const fitsLds = lds <= LDS_PER_GROUP
  const occ = built && fitsLds ? occupancyOf({ vgpr: built.vgpr, wavesPerGroup, lds }) : null
  const work = (groups * wavesPerGroup) / SIMDS
  const live = occ ? Math.min(occ.waves, work) : null
  const pass: Record<Rule, boolean> = {
    lds: fitsLds,
    regs: built !== null && built.scratch === 0,
    waves: live !== null && live >= WAVE_MIN,
  }
  return {
    choice, n,
    intensity: intensityOf(plan.BM, plan.BN),
    read: readBytesOf(plan.BM, plan.BN, n, n, n),
    minRead: minReadBytesOf(n, n, n),
    groups, ldsPlan, lds,
    perThread: perThreadOf(plan),
    vgpr: built ? built.vgpr : null,
    scratch: built ? built.scratch : null,
    wavesPerGroup,
    resident: occ ? occ.waves : null,
    limiter: occ ? occ.limiter : [],
    work, live, pass,
    ok: pass.lds && pass.regs && pass.waves,
  }
}

/** 这条路线、这么大的矩阵：三条规则都过的分块里，算术强度最高的是多少、是哪几种。 */
export function bestOf(route: Route, n: number): { intensity: number; choices: Choice[] } {
  const passed = CHOICES[route].map((c) => judge(c, n)).filter((v) => v.ok)
  const intensity = Math.max(0, ...passed.map((v) => v.intensity))
  return { intensity, choices: passed.filter((v) => v.intensity === intensity).map((v) => v.choice) }
}

// ── 双缓冲的时间线（示意模型） ────────────────────────────────────────────

/** 一圈的乘加占几格；放进 LDS、同步占 1 格。读回来要几格由读者选（一圈乘加的几倍）。 */
export const COMPUTE_SLOTS = 8
export const STORE_SLOTS = 1
/** 画几圈。 */
export const ROUNDS = 6
/** 「读回来要多久」的几档：一圈乘加的 0.5、1、2、4 倍。 */
export const LATENCY_RATIOS = [0.5, 1, 2, 4] as const
/** 一条 SIMD 上同时住几组。 */
export const GROUP_OPTIONS = [1, 2, 4] as const

export type Mode = 'tiled' | 'double'
/** 一组在一格里在做什么：wait 等读回来，queue 该它用 SIMD 了、SIMD 却给了别的组，store 放进 LDS 并同步，compute 乘加，done 做完了。 */
export type Phase = 'wait' | 'queue' | 'store' | 'compute' | 'done'

export interface Lane {
  /** 每一格的状态。 */
  phases: Phase[]
  /** 读在路上的几段：[发出的那一格, 回来的那一格)。 */
  flights: [number, number][]
}

export interface Pipeline {
  mode: Mode
  latency: number
  groups: number
  lanes: Lane[]
  /** 每一格 SIMD 给了哪一组（没给是 null）。 */
  simd: (number | null)[]
  /** 一共几格：最后一组做完的时候。 */
  slots: number
  /** SIMD 做乘加的格数 ÷ 一共几格。 */
  share: number
}

interface GroupState {
  round: number
  step: 'issue' | 'wait' | 'store' | 'compute' | 'done'
  left: number
  /** 第 r 圈的数什么时候回来。 */
  arrive: number[]
  /** 这一圈的数回来、开始等 SIMD 的那一格。 */
  since: number
}

/**
 * 一条 SIMD 上住着 groups 组，每组做 ROUNDS 圈，按格推进（示意）：
 * - tiled：一圈开头发出读，等它回来（latency 格），放进 LDS、同步（1 格），乘加（8 格），再下一圈。
 * - double：先发出第 0 圈的读；第 r 圈等第 r 圈的数回来，放进 LDS、同步（1 格），马上发出第 r + 1 圈的读，再乘加（8 格）：
 *   下一圈的读在路上的时候，这一组在做乘加。
 * - 放进 LDS 和乘加要占 SIMD；同一格只给一组：数回来得最早的先用，同时回来的给编号小的（同新手村 1-12 的时间线：等得最久的
 *   先算）。一组拿到 SIMD 就把这一圈的放进 LDS 和乘加做完。发出读、等读回来不占 SIMD。
 * - 简化：一组当成一个整体（它的几个 wave 一起走，barrier 不单算）；读回来的时间固定，不管带宽和缓存；乘加的条数也固定。
 */
export function pipeline(mode: Mode, latency: number, groups: number, rounds = ROUNDS): Pipeline {
  if (!Number.isInteger(latency) || latency < 1) throw new RangeError(`读回来要几格得是正整数，收到的是 ${latency}`)
  if (!Number.isInteger(groups) || groups < 1) throw new RangeError(`几组得是正整数，收到的是 ${groups}`)
  const states: GroupState[] = Array.from({ length: groups }, () => ({ round: 0, step: 'issue', left: 0, arrive: [], since: 0 }))
  const lanes: Lane[] = Array.from({ length: groups }, () => ({ phases: [], flights: [] }))
  const simd: (number | null)[] = []
  const issue = (g: number, round: number, at: number) => {
    states[g].arrive[round] = at + latency
    lanes[g].flights.push([at, at + latency])
  }
  let t = 0
  const limit = rounds * groups * (latency + STORE_SLOTS + COMPUTE_SLOTS) + latency + 1
  while (states.some((s) => s.step !== 'done')) {
    if (t > limit) throw new Error('时间线没有走完：模型出错了')
    // 不占 SIMD 的几步：发出读、读回来了就去放进 LDS
    states.forEach((s, g) => {
      if (s.step === 'issue') {
        issue(g, s.round, t)
        s.step = 'wait'
      }
      if (s.step === 'wait' && t >= s.arrive[s.round]) {
        s.step = 'store'
        s.left = STORE_SLOTS
        s.since = t
      }
    })
    // 这一格的 SIMD：给要用它的组里数回来得最早的（正在做这一圈的那组回来得最早，接着做完）
    let ready = -1
    states.forEach((s, g) => {
      if ((s.step === 'store' || s.step === 'compute') && (ready < 0 || s.since < states[ready].since)) ready = g
    })
    simd.push(ready < 0 ? null : ready)
    states.forEach((s, g) => {
      const lane = lanes[g].phases
      if (s.step === 'done') lane.push('done')
      else if (s.step === 'wait') lane.push('wait')
      else if (g !== ready) lane.push('queue')
      else lane.push(s.step)
    })
    if (ready >= 0) {
      const s = states[ready]
      s.left--
      if (s.left === 0 && s.step === 'store') {
        // double：放好这一圈，马上发出下一圈的读
        if (mode === 'double' && s.round + 1 < rounds) issue(ready, s.round + 1, t + 1)
        s.step = 'compute'
        s.left = COMPUTE_SLOTS
      } else if (s.left === 0 && s.step === 'compute') {
        s.round++
        s.step = s.round === rounds ? 'done' : mode === 'tiled' ? 'issue' : 'wait'
      }
    }
    t++
  }
  const compute = groups * rounds * COMPUTE_SLOTS
  return { mode, latency, groups, lanes, simd, slots: t, share: compute / t }
}

// ── 写法 ───────────────────────────────────────────────────────────────────

/** 三四位有效数字、不用科学记数法：同 hello_gpu 的 _plain（549.76 → 550，4.295 → 4.29）。 */
export function plainText(value: number): string {
  const decimals = value > 0 ? Math.max(0, 2 - Math.floor(Math.log10(value))) : 0
  return value.toFixed(decimals)
}

/** 读多少字节：按 1000 进位写 GB、MB、KB，同 hg.tiles 的「一共读」（hello_gpu 的 _bytes）。 */
export function bytesText(amount: number): string {
  for (const [unit, size] of [['GB', 1e9], ['MB', 1e6], ['KB', 1e3]] as const) {
    if (amount >= size) return `${plainText(amount / size)} ${unit}`
  }
  return `${amount.toFixed(0)} 字节`
}

/** LDS 多大：按 1024 进位写 KB，同 hg.occupancy、hg.tiles 的 LDS 那一列（3-4 的 bytesText）。 */
export { bytesText as kibText } from '../occupancy/occupancy.ts'

/** 毫秒：不到 1 写三位有效数字，1 到 1000 写到 0.1 或整数，再大的换成秒。 */
export function msText(ms: number): string {
  if (ms >= 1000) return `${Number((ms / 1000).toPrecision(3))} s`
  if (ms >= 100) return `${Math.round(ms)} ms`
  return `${Number(ms.toPrecision(3))} ms`
}

/** 数：整数照写，别的最多三位有效数字（16、21.3、0.25）。 */
export function numText(value: number): string {
  return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(3)))
}

export function percentText(fraction: number): string {
  return `${Math.round(fraction * 100)}%`
}

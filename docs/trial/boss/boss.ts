/**
 * 试炼场 Boss：毕业考的数据和规则（纯函数，单测在 scripts/tests/trial-boss.test.mjs）。解读的句子写在各个场景里，这里只放数、算数。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：前向的时间花在哪（HotspotProfile）、计数器作证（CounterWitness）、
 * 先换一版进模型（ForwardAB）；挑战对应「写你的版本」「和团队一起往屋顶推」「交一份可复现的报告」。
 * - 模型同 hello_gpu.trialboss 的 CONFIG：照 Llama 2 参考实现缩小，4 层，每个 token 1024 维，8 个头，SwiGLU 中间层 2816；
 *   一批 16 条序列 × 1024 个 token，FP32。前向里的五处、每一处最少要搬的字节和要算的次数同 trialboss._bill（单测照抄了
 *   Python 的算法核对）。
 * - profile：这一关参考记录（reference.ts）里 boss.profile 的读数，每一处的 kernel 数和 GPU 毫秒数是实测的；最少要搬的字节、
 *   要算的次数按 trialboss._bill，屋顶按同一次运行测的峰值算，到屋顶、最多省、前向最多快同 trialboss._profile_rows，挑哪一处
 *   同 _pick（profileFrom）。
 * - 计数器作证：模型里的 RMSNorm 同 2-10 的 rms_steps（6 个算子），字节按 hg.traffic 的算法数（norm.ts 的 countNormTraffic）；
 *   起点读两遍 x（agentlab 的 rms_norm 起点，两条路线一样）。哪些计数器读得出，照 3-3 和这一关的参考记录（COUNTER_FACTS）。
 * - 先换一版进模型：前向的改进按阿姆达尔定律算；2-11 参考记录的三次前向（原模型、换上只读一遍的版本、Norm 全拿掉）拿来对照。
 *   轮流计时、噪声带和结论同 trialboss._paired_stats（2-13 的 pairGains、spread；改进、噪声带只留 3 位有效数字）。
 *   30 轮的耗时是模拟的：每次前向乘上 1 + 抖动 × z（z 近似标准正态，mulberry32 + 四个均匀数之和，同 2-3、2-13）。
 * - 团队：两条路线录好的输出（docs/course/agent/teams/trial-boss-rms_norm-<路线>.json，Notebook 的 task.recorded() 读同一份）。
 */
import hipTeam from '../../course/agent/teams/trial-boss-rms_norm-hip.json' with { type: 'json' }
import tritonTeam from '../../course/agent/teams/trial-boss-rms_norm-triton.json' with { type: 'json' }
import { NORM_LINES, countNormTraffic, type NormShape } from '../../forge/norm/norm.ts'
import { median, pairGains, pct, spread } from '../../forge/reliable-loop/loop.ts'

export { pct }

export const STAGE_ID = 'trial-boss'

// ── 模型和任务（同 hello_gpu.trialboss）───────────────────────────────────

/** trialboss.CONFIG：dim 是每个 token 的维数，heads 个注意力头，hidden 是 SwiGLU 的中间层，layers 层；一批 batch × seq 个 token。 */
export const MODEL = { dim: 1024, heads: 8, hidden: 2816, layers: 4, batch: 16, seq: 1024 } as const
export type ModelConfig = { readonly [K in keyof typeof MODEL]: number }

export const ELEMENT_BYTES = 4
/** 一批有多少个 token：模型里一层的激活是 TOKENS × dim。 */
export const TOKENS = MODEL.batch * MODEL.seq
/** 一次前向调用几次 RMSNorm：每层 2 次，最后 1 次。 */
export const NORM_CALLS = 2 * MODEL.layers + 1
/** 挑战计时用的形状：模型里一层的激活（同 task 的 timing）。 */
export const X_SHAPE: NormShape = { rows: TOKENS, cols: MODEL.dim }
/** 报告和前向 A/B 测几轮（trialboss.PAIRS）。 */
export const PAIRS = 30
/** 换进模型以后，前向的输出和按 FP64 算的原模型比：rtol、atol 都是这个（trialboss.MODEL_TOLERANCE）。 */
export const MODEL_TOLERANCE = 1e-4
/** 核对前向用的三种输入：(条数, 每条几个 token)（trialboss.MODEL_SHAPES）。 */
export const MODEL_SHAPES: readonly (readonly [number, number])[] = [[1, 1], [2, 77], [1, 512]]
/** task.evidence() 默认读的三个计数器（trialboss.EVIDENCE_COUNTERS）。 */
export const EVIDENCE_COUNTERS = ['SQ_WAVES_sum', 'FETCH_SIZE', 'WRITE_SIZE'] as const
export type Counter = (typeof EVIDENCE_COUNTERS)[number]
/** 读计数器：热身 1 次，再调用这么多次（trialboss._COUNTER_CALLS）。 */
export const COUNTER_CALLS = 3
/** 噪声带最小按 0.01% 算（boss.NOISE_FLOOR）。 */
export const NOISE_FLOOR = 1e-4
/** 3-11 团队的参数（multiagent.Team 的默认值）：预算 6 个方向，每轮最多 2 个，连续 2 轮没换上就停，每次验证配对 30 对。 */
export const TEAM = { budget: 6, width: 2, patience: 2, pairs: 30 } as const

/** 参数个数（trialboss._parameters）：每层 4 个 dim × dim、3 个 dim × hidden 的矩阵和 2 个 RMSNorm 的权重，最后再 1 个。 */
export function parameterCount(config: ModelConfig = MODEL): number {
  const { dim: d, hidden, layers } = config
  return layers * (4 * d * d + 3 * d * hidden + 2 * d) + d
}

// ── 前向里的五处（同 trialboss.SITES、_bill）────────────────────────────────

export type Site = 'matmul' | 'attention' | 'rms_norm' | 'silu_mul' | 'residual'
export const SITES: readonly Site[] = ['matmul', 'attention', 'rms_norm', 'silu_mul', 'residual']

/** library：rocBLAS / hipBLASLt、SDPA 选的后端；formula：照公式写，一步一个 PyTorch 算子。 */
export type SiteKind = 'library' | 'formula'

export interface SiteInfo {
  /** 同 trialboss.SITES 的名字（profile 表的「位置」一列）。 */
  label: string
  /** 短名，用在旋钮和句子里。 */
  short: string
  kind: SiteKind
  /** 每次调用启动几个 kernel：照公式写的按算子数；库的以 profile 为准（null）。 */
  kernelsPerCall: number | null
}

export const SITE_INFO: Readonly<Record<Site, SiteInfo>> = {
  matmul: { label: '矩阵乘（每层 7 个 nn.Linear）', short: '矩阵乘', kind: 'library', kernelsPerCall: null },
  attention: { label: '注意力（SDPA 和换布局）', short: '注意力', kind: 'library', kernelsPerCall: null },
  rms_norm: { label: 'RMSNorm（照公式的 6 个算子）', short: 'RMSNorm', kind: 'formula', kernelsPerCall: NORM_LINES.rms_steps.ops.length },
  silu_mul: { label: 'SwiGLU 门控（silu、相乘）', short: 'SwiGLU 门控', kind: 'formula', kernelsPerCall: 2 },
  residual: { label: '残差相加', short: '残差相加', kind: 'formula', kernelsPerCall: 1 },
}

export const KIND_TEXT: Readonly<Record<SiteKind, string>> = { library: '库', formula: '照公式' }

export interface SiteWork {
  /** 一次前向调用几次。 */
  calls: number
  /** 一次前向一共要算的浮点运算次数。 */
  flops: number
  /** 一次前向最少要搬的字节：每个输入读一遍、结果写一遍。 */
  bytes: number
}

/**
 * 一次前向里每一处按算法最少要搬的字节和要算的次数（同 trialboss._bill）：矩阵乘一次乘加算 2 次；因果注意力只算一半的
 * q·k（不写出分数矩阵）；RMSNorm 读一遍 x 和 w、写一遍结果；SwiGLU 门控读两个、写一个；残差相加读两个、写一个。
 */
export function siteBill(config: ModelConfig = MODEL): Record<Site, SiteWork> {
  const { dim: d, hidden, layers } = config
  const t = config.batch * config.seq
  const linear = (k: number, n: number) => ({ flops: 2 * t * k * n, bytes: ELEMENT_BYTES * (t * k + k * n + t * n) })
  const q = linear(d, d)
  const up = linear(d, hidden)
  const down = linear(hidden, d)
  return {
    matmul: { calls: 7 * layers, flops: layers * (4 * q.flops + 2 * up.flops + down.flops), bytes: layers * (4 * q.bytes + 2 * up.bytes + down.bytes) },
    attention: { calls: layers, flops: layers * 2 * config.batch * config.seq * config.seq * d, bytes: layers * 4 * ELEMENT_BYTES * t * d },
    rms_norm: { calls: 2 * layers + 1, flops: (2 * layers + 1) * 4 * t * d, bytes: (2 * layers + 1) * ELEMENT_BYTES * (2 * t * d + d) },
    silu_mul: { calls: layers, flops: layers * 4 * t * hidden, bytes: layers * ELEMENT_BYTES * 3 * t * hidden },
    residual: { calls: 2 * layers, flops: 2 * layers * t * d, bytes: 2 * layers * ELEMENT_BYTES * 3 * t * d },
  }
}

/**
 * 照公式写的一处，一次前向按算法一共读写多少字节（每个算子读的各读一遍、写的各写一遍）：RMSNorm 6 个算子；SwiGLU 门控
 * silu 读 a、写 s，相乘读 s 和 b、写结果；残差相加一个算子，已经是最少。库的几处是 null：kernel 里面怎么搬看不见。
 */
export function eagerBytes(site: Site, config: ModelConfig = MODEL): number | null {
  const t = config.batch * config.seq
  if (site === 'rms_norm') return (2 * config.layers + 1) * countNormTraffic(NORM_LINES.rms_steps, { rows: t, cols: config.dim }).total
  if (site === 'silu_mul') return config.layers * ELEMENT_BYTES * 5 * t * config.hidden
  if (site === 'residual') return 2 * config.layers * ELEMENT_BYTES * 3 * t * config.dim
  return null
}

// ── 实验档案馆里拿来对照的三条记录（别的关卡的）─────────────────────────────

/** 2-4 的参考记录：hg.peak() 测的峰值。 */
export const ROOF_ENTRY = 'forge-roofline/shared-rx-9070-xt-2026-12-23'
/** 2-11 的参考记录（HIP）：同样 16 × 1024 个 token 的 FP32 小模型，原模型、换上只读一遍的 RMSNorm、Norm 全拿掉各测一次前向。 */
export const INTEGRATION_ENTRY = 'forge-torch-integration/hip-rx-9070-xt-2026-12-23'
/** 2-11 那个小模型一次前向几个 RMSNorm：4 块，最后再 Norm 一次（integration.ts 的 NORMS）。 */
export const INTEGRATION_NORMS = 5
/**
 * 2-11 参考记录练习 3 那张表（hg.compare 的中位数，毫秒）：原模型、torch.compile 编译过的原模型、换上只读一遍的 Norm。
 * 编译以后，trace 里 Norm 和前面的加法合成了一个 Triton kernel（triton_per_fused_add_addmm_mean_mul_pow…）。
 */
export const COMPILE_COMPARE = { torch: 41.4, compiled: 38.54, mine: 39 } as const
/** 3-3 的参考记录：rocprofv3 在 RX 9070 XT 上读计数器，功耗模式是 auto。 */
export const COUNTERS_ENTRY = 'trial-counters-trace/shared-rx-9070-xt-2026-12-23'

export interface Anchors {
  /** 2-4：hg.peak() 测的峰值带宽（GB/s）和算力（TFLOPS）。 */
  peak: { gbps: number; tflops: number }
  /** 2-11：一次前向的耗时中位数（毫秒）：原模型（照公式的 Norm）、换上只读一遍的 Norm、Norm 全拿掉（结果不对，只看上限）。 */
  forward: { torch: number; mine: number; none: number }
}

/** 档案馆里一条记录的摘要，只用到 id 和凭证里的测量项（labArchive.ts 的 ArchiveSummary）。 */
export interface EntryMetrics {
  id: string
  metrics: Readonly<Record<string, number>>
}

/** 从档案的摘要里取对照要用的数；缺了哪一条、哪一项就报错（页面构建会停下，单测也会报出来）。 */
export function anchorsFrom(entries: readonly EntryMetrics[]): Anchors {
  const metricsOf = (id: string) => {
    const entry = entries.find((e) => e.id === id)
    if (!entry) throw new Error(`试炼场 Boss 要用实验档案馆里的 ${id}，档案里没有这一条`)
    return (key: string) => {
      const value = entry.metrics[key]
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) throw new Error(`档案条目 ${id} 的凭证里没有 ${key}`)
      return value
    }
  }
  const roof = metricsOf(ROOF_ENTRY)
  const model = metricsOf(INTEGRATION_ENTRY)
  return {
    peak: { gbps: roof('peak_gbps'), tflops: roof('peak_tflops') },
    forward: { torch: model('torch_ms'), mine: model('median_ms'), none: model('none_ms') },
  }
}

/**
 * 2-11 的三次前向换成比例：Norm 占前向多少（拿掉以后快的比例）、换上只读一遍的版本快的比例、反推 Norm 那部分快了几倍，
 * 以及照公式写的 Norm 平均每次调用多少毫秒（原模型和 Norm 全拿掉的差，平摊到每个 Norm）。
 */
export function integrationShares(anchors: Anchors) {
  const { torch, mine, none } = anchors.forward
  const share = (torch - none) / torch
  const gain = (torch - mine) / torch
  return { share, gain, speedup: share / (share - gain), callMs: (torch - none) / INTEGRATION_NORMS }
}

// ── 探索一：前向的时间花在哪（参考记录里的 profile）──────────────────────────

export interface ProfileRow {
  site: Site
  /** 一次前向调用几次。 */
  calls: number
  /** 一次前向启动几个 kernel（实测）。 */
  kernels: number
  /** GPU 上一共多少毫秒（实测）。 */
  ms: number
  /** 占前向的比例。 */
  share: number
  /** 最少要搬的字节、要算的次数。 */
  bytes: number
  flops: number
  /** 照公式写的一处按算法实际读写的字节；库的是 null。 */
  eager: number | null
  /** 屋顶：最少要搬 ÷ 峰值带宽、要算 ÷ 峰值算力，取大的（毫秒）。 */
  roofMs: number
  /** 到屋顶：屋顶 ÷ 这一处的耗时。 */
  ofRoof: number
  /** 只把这一处做到屋顶，最多省多少毫秒。 */
  savedMs: number
  /** 只把这一处做到屋顶，整个前向最多快几倍。 */
  bound: number
  /** 归谁管：屋顶是搬数据（bandwidth）还是算（compute）定的。 */
  limit: 'bandwidth' | 'compute'
}

export interface Profile {
  rows: ProfileRow[]
  /** 一次前向 GPU 上一共多少毫秒：五处加起来。 */
  totalMs: number
  /** 照公式写的几处里，最多能省的那一处（同 trialboss._pick）。 */
  pick: Site
  peak: Anchors['peak']
}

/** reference.ts 读出的一处：实测的 kernel 数和 GPU 毫秒数。 */
export interface SiteMeasure {
  site: Site
  kernels: number
  ms: number
}

/**
 * 参考记录里的 profile 换成场景要的行（同 trialboss._profile_rows）：每一处的实测，最少要搬、要算，按同一次运行测的峰值算的
 * 屋顶、到屋顶、最多省、前向最多快；挑哪一处同 _pick。按毫秒从多到少排，同 trialboss.Profile 的表。
 */
export function profileFrom(sites: readonly SiteMeasure[], peak: Anchors['peak'], config: ModelConfig = MODEL): Profile {
  const bill = siteBill(config)
  const { gbps, tflops } = peak
  const totalMs = sites.reduce((sum, row) => sum + row.ms, 0)
  const rows: ProfileRow[] = sites.map(({ site, kernels, ms }) => {
    const work = bill[site]
    const byBytes = work.bytes / (gbps * 1e6)
    const byFlops = work.flops / (tflops * 1e9)
    const roofMs = Math.max(byBytes, byFlops)
    const savedMs = Math.max(ms - roofMs, 0)
    return {
      site, calls: work.calls, kernels, ms, share: ms / totalMs, bytes: work.bytes, flops: work.flops, eager: eagerBytes(site, config),
      roofMs, ofRoof: roofMs / ms, savedMs, bound: totalMs / (totalMs - savedMs), limit: byBytes >= byFlops ? 'bandwidth' : 'compute',
    }
  }).sort((a, b) => b.ms - a.ms)
  const formula = rows.filter((row) => SITE_INFO[row.site].kind === 'formula')
  const pick = formula.reduce((best, row) => (row.savedMs > best.savedMs ? row : best)).site
  return { rows, totalMs, pick, peak: { gbps, tflops } }
}

export function rowOf(profile: Profile, site: Site): ProfileRow {
  const row = profile.rows.find((r) => r.site === site)
  if (!row) throw new Error(`profile 里没有 ${site}`)
  return row
}

// ── 探索二：计数器作证 ──────────────────────────────────────────────────────

export type Impl = 'model' | 'start' | 'torch'
export const IMPLS: readonly Impl[] = ['model', 'start', 'torch']

export interface ImplKernel {
  /** 这一步算的是什么（照公式写的按 Python 求值的先后拆开）。 */
  code: string
  /** PyTorch 算子名，或者自己写的 kernel。 */
  op: string
  /** 按算法读、写的字节。 */
  read: number
  write: number
  /** 从显存读的里面，有多少可能落在缓存里（起点的第二遍读 x）。 */
  maybeCached: number
}

export interface ImplTraffic {
  impl: Impl
  kernels: ImplKernel[]
  /** 每次调用按算法一共读写的字节；起点的第二遍读 x 算在里面。 */
  total: number
  /** 最少要搬：读一遍 x 和 w，写一遍结果。 */
  least: number
}

/** 一次调用每个 kernel 读写多少：模型的写法 6 个算子（同 hg.traffic）；起点读两遍 x；torch 的融合版多写每行一个 rstd。 */
export function implTraffic(impl: Impl, shape: NormShape = X_SHAPE): ImplTraffic {
  const steps = countNormTraffic(NORM_LINES.rms_steps, shape)
  const x = ELEMENT_BYTES * shape.rows * shape.cols
  const w = ELEMENT_BYTES * shape.cols
  if (impl === 'model') {
    const kernels = steps.ops.map((row) => ({
      code: row.op.code, op: row.op.op, read: row.read_input + row.read_temp, write: row.write_temp + row.write_output, maybeCached: 0,
    }))
    return { impl, kernels, total: steps.total, least: steps.least }
  }
  if (impl === 'start') {
    return { impl, kernels: [{ code: 'rms_norm(x, w, out)', op: '起点：`x` 读两遍', read: 2 * x + w, write: x, maybeCached: x }], total: 3 * x + w, least: steps.least }
  }
  const rstd = ELEMENT_BYTES * shape.rows
  return { impl, kernels: [{ code: 'F.rms_norm(x, (1024,), w, eps)', op: 'aten::_fused_rms_norm', read: x + w, write: x + rstd, maybeCached: 0 }], total: 2 * x + w + rstd, least: steps.least }
}

export type PowerMode = 'auto' | 'profile_standard'
export const POWER_MODES: readonly PowerMode[] = ['auto', 'profile_standard']

/** 一个计数器在一种功耗模式下读不读得出（read：读得出；zero：读出来是 0，没测到；missing：这张卡上列不出这个计数器；pending：[待实测]）。 */
export type CounterStatus = 'read' | 'zero' | 'missing' | 'pending'

/**
 * 3-3 参考记录（COUNTERS_ENTRY）和这一关的参考记录里看到的：功耗模式 auto 时，SQ_WAVES_sum 和按启动配置算的一样，FETCH_SIZE
 * 读出 0；rocprofv3-avail 在 gfx1201 上列出 145 个计数器，没有 WRITE_SIZE（这一关 task.evidence() 打印「没读出来」）。auto 下
 * 读得出的，profile_standard 下照样读得出（那时开着的计数器只多不少，3-3）；FETCH_SIZE 在 profile_standard 下的读数没有：参考
 * 切换要管理员权限，参考机器上没有，没改功耗模式（[待实测]）。
 */
export const COUNTER_FACTS: Readonly<Record<Counter, Readonly<Record<PowerMode, CounterStatus>>>> = {
  SQ_WAVES_sum: { auto: 'read', profile_standard: 'read' },
  FETCH_SIZE: { auto: 'zero', profile_standard: 'pending' },
  WRITE_SIZE: { auto: 'missing', profile_standard: 'missing' },
}
/** 3-3 参考记录里 rocprofv3-avail 在 gfx1201 上列出的计数器个数。 */
export const COUNTERS_LISTED = 145

// ── 探索三：先换一版进模型 ──────────────────────────────────────────────────

/** 阿姆达尔定律：占前向 share 的一处快了 speedup 倍，前向的改进（(原 − 换上) ÷ 原）；speedup 是 Infinity 时这一处整个拿掉。 */
export function forwardGain(share: number, speedup: number): number {
  return Number.isFinite(speedup) ? share * (1 - 1 / speedup) : share
}

/** 同一件事写成倍数：1 ÷ (1 − share + share ÷ speedup)。 */
export function amdahl(share: number, speedup: number): number {
  return 1 / (1 - forwardGain(share, speedup))
}

/** 按字节估，一版比模型的写法快几倍（两边都贴着屋顶）：模型的写法每次调用读写的 ÷ 这一版的。 */
export function bytesSpeedup(impl: 'start' | 'one', shape: NormShape = X_SHAPE): number {
  const model = implTraffic('model', shape).total
  return impl === 'start' ? model / implTraffic('start', shape).total : model / implTraffic('model', shape).least
}

/** mulberry32：32 位整数运算的伪随机数，[0, 1)（同 2-3、2-13）。 */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const SQRT3 = 1.7320508075688772

/** 四个均匀随机数之和近似标准正态。 */
function normal(rand: () => number): number {
  return (rand() + rand() + rand() + rand() - 2) * SQRT3
}

export interface ABRun {
  /** 每一轮：原模型跑两次（model、again，量噪声）、换上的模型跑一次（swapped），耗时按原模型的中位数记成 1。 */
  model: number[]
  again: number[]
  swapped: number[]
}

/**
 * 模拟一次前向 A/B（同 trialboss.ab 的轮流计时）：每一轮三次前向，换上的模型比原模型快 gain，每次再乘上 1 + jitter × z。
 * 随机数按 model、again、swapped 的次序取，换旋钮不换随机数：点子只跟着 gain、jitter 移动。
 */
export function abRounds(gain: number, jitter: number, seed = 1, pairs = PAIRS): ABRun {
  const rand = mulberry32(seed)
  const run: ABRun = { model: [], again: [], swapped: [] }
  for (let round = 0; round < pairs; round++) {
    run.model.push(1 + jitter * normal(rand))
    run.again.push(1 + jitter * normal(rand))
    run.swapped.push((1 - gain) * (1 + jitter * normal(rand)))
  }
  return run
}

export type Verdict = 'faster' | 'same' | 'slower'
export const VERDICT_TEXT: Readonly<Record<Verdict, string>> = { faster: '比原模型快', same: '在噪声带里', slower: '比原模型慢' }

export interface ABStats {
  /** 原模型自己和自己比的每一轮「改进」，和换上的模型比原模型的每一轮改进。 */
  noiseGains: number[]
  gains: number[]
  /** 噪声带：noiseGains 的 p10、p90 哪个离 0 远取哪个，最小 NOISE_FLOOR。 */
  noise: number
  /** 配对改进的中位数。 */
  gain: number
  verdict: Verdict
}

/** 同 trialboss._paired_stats：配对改进的中位数不小于噪声带才算快，不大于负的噪声带算慢；两个数都只留 3 位有效数字（agentlab._round(x, 3)）。 */
export function abStats(run: ABRun): ABStats {
  const noiseGains = pairGains(run.model.map((m, i) => [m, run.again[i]] as const))
  const gains = pairGains(run.model.map((m, i) => [m, run.swapped[i]] as const))
  const noise = Number(Math.max(spread(noiseGains).band, NOISE_FLOOR).toPrecision(3))
  const gain = Number(median(gains).toPrecision(3))
  return { noiseGains, gains, noise, gain, verdict: gain >= noise ? 'faster' : gain <= -noise ? 'slower' : 'same' }
}

// ── 挑战：团队录好的输出 ────────────────────────────────────────────────────

export type Route = 'hip' | 'triton'
export const ROUTES: readonly Route[] = ['hip', 'triton']

export interface TeamDirection {
  key: string
  title: string
  /** 技术负责人写的预期（比例；示意轨迹里是教程作者写的）。 */
  expected: number
  prompt: string
  /** 写记忆时留下的教训。 */
  lesson: string
}

export interface TeamPlan {
  route: Route
  directions: TeamDirection[]
  /** 第 1 轮写上黑板的那一条。 */
  insight: string
  /** 第 2 轮技术负责人说停的理由。 */
  stop: string
}

interface RecordedCall {
  role: string
  round: number
  output: Record<string, unknown>
}

function planOf(route: Route, data: { route: string; calls: RecordedCall[] }): TeamPlan {
  if (data.route !== route) throw new Error(`录好的团队输出是 ${data.route} 路线的，不是 ${route}`)
  const first = data.calls.find((c) => c.role === 'plan' && c.round === 1)?.output as { directions: Omit<TeamDirection, 'lesson'>[] } | undefined
  const memory = data.calls.find((c) => c.role === 'remember' && c.round === 1)?.output as { lessons: Record<string, string>; insights: { text: string }[] } | undefined
  const stop = data.calls.find((c) => c.role === 'plan' && c.round === 2)?.output as { stop: boolean; reasoning: string } | undefined
  if (!first || !memory || !stop?.stop) throw new Error(`录好的团队输出（${route}）不是「第 1 轮派两个方向、写记忆，第 2 轮说停」`)
  return {
    route,
    directions: first.directions.map((d) => ({ key: d.key, title: d.title, expected: d.expected, prompt: d.prompt, lesson: memory.lessons[d.key] ?? '' })),
    insight: memory.insights[0]?.text ?? '',
    stop: stop.reasoning,
  }
}

export const TEAM_PLANS: Readonly<Record<Route, TeamPlan>> = {
  hip: planOf('hip', hipTeam as { route: string; calls: RecordedCall[] }),
  triton: planOf('triton', tritonTeam as { route: string; calls: RecordedCall[] }),
}

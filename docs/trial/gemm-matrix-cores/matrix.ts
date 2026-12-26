/**
 * 3-8 GEMM 二：矩阵核心：关卡页三个交互和正文用的数（纯数据和纯函数，单测在 scripts/tests/trial-gemm-matrix-cores.test.mjs）。
 *
 * - 数据布局（探索一）：一条 v_wmma_f32_16x16x16_f16 的 A、B（FP16）、C、D（FP32）各放在哪个 lane 的哪个 VGPR。按 RDNA4 ISA
 *   7.12.2 节的表（isaSlot、dSlot，同 hello_gpu 的 isa_place）和 GPUOpen 的写法（gpuopenSlot：Notebook 里 one_wmma、
 *   wmma_naive、wmma_lds 用的）。两种写法只是给 K 编号的顺序不同，A、B 用同一种顺序时 D 一样（单测照硬件的编号算一遍
 *   核对）。A、B 对调（Triton 编出来的 isTranspose = true）时算的是 Dᵀ，C 的排法见 cSlot。
 * - 格式（探索二）：FP32、FP16、BF16、FP8（E4M3）、BF8（E5M2）、INT8 的位数、范围（ISA 7.5 节的表），一个数存进去变成几
 *   （roundTo：先存成 FP32，再按就近舍入、一样近取偶数，同 PyTorch 的 .to()，单测核对 samples.json 里 PyTorch 的结果），
 *   每个 CU 每个时钟几次运算（GPUOpen）和产品页的峰值（hardware.json）。矩阵乘的误差和耗时出自这一关的参考记录（HERE）。
 * - 从一块到整个矩阵（探索三）：Notebook 里每种写法的账（同 hg.tiles(dtype=torch.float16)）、一个 wave 每走 16 个 K 读几份
 *   A、B、做几条 WMMA；读者贴进来的 hg.compare 表（parseCompareTable）。
 * - 编译样例：samples.json。scripts/course/matrix-samples.py 在参考机器上把 Notebook 里的 kernel 编成 gfx1201 的汇编
 *   （编译器同这一关参考运行里的 hg.isa、hg.occupancy），用 hg.isa、hg.occupancy 的同一份代码读出来。
 * - 实测：2-4 关的参考记录（实验档案馆）里 4096³ 的 torch.mm，FP32 和 FP16 各一次；这一关的参考记录里 hg.formats、动手
 *   第三段和挑战 hg.compare 的耗时（HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */
import data from './samples.json' with { type: 'json' }
import { HARDWARE_DEVICES, type HardwareParam } from '../../course/hardware.ts'
import { BOOK, N } from '../rdna4-microarch/microarch.ts'
import { ROOF } from '../gemm-tiling/gemm.ts'

/** 这一关在大纲里的 id。 */
export const STAGE_ID = 'trial-gemm-matrix-cores'

export type Route = 'hip' | 'triton'

export { BOOK, ROOF }

/** 本书那张卡：CU 个数、加速频率（hardware.json）。 */
export const CUS = N.cus
const RX = HARDWARE_DEVICES['rx-9070-xt'].params
export const BOOST_MHZ = RX.boostClock.value as number

// ── 一条 WMMA 的数据布局（ISA 7.12.2 节） ─────────────────────────────────────

/** wave32：一条 WMMA 由 32 个 lane 一起做；A、B、C、D 都是 16 × 16；一个 lane 拿每个矩阵的 8 个数。 */
export const LANES = 32
export const SIZE = 16
export const PER_LANE = 8

/** A、B 的 K 怎样编号：GPUOpen 的写法（Notebook 用的），或 ISA 7.12.2 节的表。 */
export type KOrder = 'gpuopen' | 'isa'

/** 一个 16 位的数放在哪：第几个 lane、第几个 VGPR、VGPR 的低 16 位（0）还是高 16 位（1）。 */
export interface Slot {
  lane: number
  vgpr: number
  half: 0 | 1
}

/** 一个 32 位的数放在哪：第几个 lane、第几个 VGPR。 */
export interface Slot32 {
  lane: number
  vgpr: number
}

const bit = (x: number, b: number) => (x >> b) & 1

/**
 * ISA 7.12.2 节，16 位、wave32 的 A（M × K）：A[i][k] 在 lane {k[2], i[3:0]}，VGPR {k[3], k[1]}，startPosn k[0]。
 * B（K × N）同一种排法，把行号 i 换成列号 j：B[k][j] 在 isaSlot(j, k)。lane 0–15 拿第 0–3、8–11 个 K。
 */
export function isaSlot(i: number, k: number): Slot {
  return { lane: bit(k, 2) * 16 + i, vgpr: bit(k, 3) * 2 + bit(k, 1), half: bit(k, 0) as 0 | 1 }
}

/**
 * GPUOpen「Using the Matrix Cores of AMD RDNA 4 architecture GPUs」的写法（Notebook 的 one_wmma：af[e] = a[i * K + 8 * h + e]）：
 * lane i 拿第 i 行的前 8 个 K，lane i + 16 拿后 8 个；第 e 个数是 half8 的第 e 个，在第 e ÷ 2 个 VGPR 的第 e % 2 半。
 */
export function gpuopenSlot(i: number, k: number): Slot {
  const e = k % 8
  return { lane: Math.floor(k / 8) * 16 + i, vgpr: Math.floor(e / 2), half: (e % 2) as 0 | 1 }
}

/** A[i][k]（或 B[k][j]，i 换成 j）按 order 放在哪。 */
export function abSlot(order: KOrder, i: number, k: number): Slot {
  return order === 'isa' ? isaSlot(i, k) : gpuopenSlot(i, k)
}

/** ISA 7.12.2 节，32 位、wave32 的 C、D：D[r][c] 在 lane {r[3], c[3:0]} 的第 r[2:0] 个 VGPR（同 hello_gpu 的 isa_place）。 */
export function dSlot(r: number, c: number): Slot32 {
  return { lane: bit(r, 3) * 16 + c, vgpr: r % 8 }
}

/**
 * C = A·B 的第 m 行第 n 列放在哪。照写（A 当 A）时就是 D[m][n]。A、B 对调（Triton 的 isTranspose = true，GPUOpen
 * 「WMMA guide for AMD RDNA 4 architecture GPUs - part 1」的 transpose by swapping）时，指令算的是 Dᵀ = Bᵀ·Aᵀ：
 * C[m][n] 是 Dᵀ 的第 n 行第 m 列，在 lane {n[3], m[3:0]} 的第 n[2:0] 个 VGPR，一个 lane 拿 C 一行上连着的 8 个数。
 */
export function cSlot(transposed: boolean, m: number, n: number): Slot32 {
  return transposed ? dSlot(n, m) : dSlot(m, n)
}

export interface HeldAB {
  row: number
  col: number
  slot: Slot
}

export interface HeldC {
  row: number
  col: number
  vgpr: number
}

export interface Held {
  /** A 的哪几个数（行、列），各在这个 lane 的第几个 VGPR、哪一半；按 VGPR、半排好。 */
  a: HeldAB[]
  b: HeldAB[]
  /** C（D）的哪几个数，各在第几个 VGPR；按 VGPR 排好。 */
  c: HeldC[]
}

/**
 * 这个 lane 手里拿着 A、B、C 的哪几个数。A、B 对调时，指令的「A」是 Bᵀ、「B」是 Aᵀ：每个 lane 拿的还是 A 的第 i 行、
 * B 的第 i 列那几个数（位置的规则一样，只是换了个名字），变的只有 C 的排法（cSlot）。
 */
export function laneHolds(lane: number, order: KOrder, transposed = false): Held {
  const a: HeldAB[] = []
  const b: HeldAB[] = []
  const c: HeldC[] = []
  for (let x = 0; x < SIZE; x++) {
    for (let k = 0; k < SIZE; k++) {
      const s = abSlot(order, x, k)
      if (s.lane === lane) {
        a.push({ row: x, col: k, slot: s })
        b.push({ row: k, col: x, slot: s })
      }
    }
  }
  for (let m = 0; m < SIZE; m++) {
    for (let n = 0; n < SIZE; n++) {
      const s = cSlot(transposed, m, n)
      if (s.lane === lane) c.push({ row: m, col: n, vgpr: s.vgpr })
    }
  }
  const byPlace = (p: HeldAB, q: HeldAB) => p.slot.vgpr - q.slot.vgpr || p.slot.half - q.slot.half
  return { a: a.sort(byPlace), b: b.sort(byPlace), c: c.sort((p, q) => p.vgpr - q.vgpr) }
}

/** 一个 lane 拿的 8 个 K 写成一句话：「第 0–7 个」「第 0–3、8–11 个」。 */
export function kRangeText(ks: number[]): string {
  const sorted = [...new Set(ks)].sort((p, q) => p - q)
  const runs: string[] = []
  let start = sorted[0]
  for (let x = 1; x <= sorted.length; x++) {
    if (x === sorted.length || sorted[x] !== sorted[x - 1] + 1) {
      const end = sorted[x - 1]
      runs.push(start === end ? `${start}` : `${start}–${end}`)
      start = sorted[x]
    }
  }
  return `第 ${runs.join('、')} 个`
}

// ── 格式（探索二） ───────────────────────────────────────────────────────────

export type FormatId = 'FP32' | 'FP16' | 'BF16' | 'FP8' | 'BF8' | 'INT8'

export interface Format {
  id: FormatId
  /** 页面上的名字。 */
  name: string
  /** 浮点：符号、指数、尾数各几位；INT8 是 null。 */
  bits: { sign: number; exp: number; man: number } | null
  /** 浮点的指数偏置。 */
  bias: number
  /** 有没有 inf（FP8 的 E4M3 没有：ISA 7.5 节的表）。 */
  hasInf: boolean
  /** WMMA 收不收它当 A、B（ISA 7.12 节表 41）。 */
  wmma: boolean
  /** RX 9070 XT 产品页的峰值（FP32 是向量运算；BF16 产品页没写，见 peakNote）。 */
  peak: HardwareParam | null
  peakNote: string
}

const fmt = (id: FormatId, name: string, exp: number, man: number, bias: number, hasInf: boolean, wmma: boolean,
  peak: HardwareParam | null, peakNote: string): Format =>
  ({ id, name, bits: { sign: 1, exp, man }, bias, hasInf, wmma, peak, peakNote })

/** 按位数从长到短排（同 hg.formats 打印的顺序）。 */
export const FORMATS: readonly Format[] = [
  fmt('FP32', 'FP32', 8, 23, 127, true, false, RX.peakFp32, '向量运算；WMMA 不支持 FP32'),
  fmt('FP16', 'FP16', 5, 10, 15, true, true, RX.peakFp16Matrix, '矩阵'),
  fmt('BF16', 'BF16', 8, 7, 127, true, true, null, '产品页没写；GPUOpen 的表里每个时钟和 FP16 一样多'),
  fmt('FP8', 'FP8（E4M3）', 4, 3, 7, false, true, RX.peakFp8Matrix, '矩阵，产品页写 E5M2、E4M3 一样'),
  fmt('BF8', 'BF8（E5M2）', 5, 2, 15, true, true, RX.peakFp8Matrix, '矩阵，产品页写 E5M2、E4M3 一样'),
  { id: 'INT8', name: 'INT8', bits: null, bias: 0, hasInf: false, wmma: true, peak: RX.peakInt8Matrix, peakNote: '矩阵，单位是每秒万亿次整数运算' },
]

export function formatById(id: FormatId): Format {
  return FORMATS.find((f) => f.id === id) as Format
}

/** 最大的有限数。有 inf 的格式最高一档指数留给 inf；E4M3 没有 inf，最高一档的尾数全 1 留给 NaN（ISA 7.5 节：448）。 */
export function maxOf(f: Format): number {
  if (!f.bits) return 127
  const { exp, man } = f.bits
  if (f.hasInf) return (2 - 2 ** -man) * 2 ** (2 ** exp - 2 - f.bias)
  return (2 - 2 ** (1 - man)) * 2 ** (2 ** exp - 1 - f.bias)
}

/** 最小的次正规数（ISA 7.5 节表里的 Min (denorm)）：比它的一半还小的数存成 0。 */
export function minSubnormalOf(f: Format): number {
  return f.bits ? 2 ** (1 - f.bias - f.bits.man) : 1
}

/** 1 和比 1 大的下一个数差多少：尾数越短，越粗。 */
export function spacingAtOne(f: Format): number {
  return f.bits ? 2 ** -f.bits.man : 1
}

export interface Stored {
  /** 存进去再读出来是几；存不下（E4M3 超出范围）是 null。 */
  value: number | null
  /** 超出最大的数：有 inf 的格式变成 inf，E4M3 存不下。 */
  overflow: boolean
  /** 不是 0 的数存成了 0。 */
  underflow: boolean
}

/**
 * 一个数存进这种格式再读出来是几：先存成 FP32（同 PyTorch 从 Python 的数建 FP32 Tensor），再按就近舍入、一样近取尾数是
 * 偶数的那个（IEEE 754 的默认规则，ISA 7.6 节：转换都是 RNE），比最小的正规数小的按次正规数的间隔舍入。INT8 不在这里
 * （要先缩放，见 hg.formats），传进来会报错。
 */
export function roundTo(f: Format, x: number): Stored {
  if (!f.bits) throw new Error('INT8 要先缩放再取整，不按浮点舍入')
  const single = Math.fround(x)
  if (f.id === 'FP32') return { value: single, overflow: !Number.isFinite(single), underflow: single === 0 && x !== 0 }
  const sign = single < 0 ? -1 : 1
  const a = Math.abs(single)
  if (a === 0) return { value: 0, overflow: false, underflow: false }
  if (!Number.isFinite(a)) return { value: f.hasInf ? sign * Infinity : null, overflow: true, underflow: false }
  let e = Math.floor(Math.log2(a))
  if (2 ** e > a) e -= 1
  if (2 ** (e + 1) <= a) e += 1
  e = Math.max(e, 1 - f.bias)
  const ulp = 2 ** (e - f.bits.man)
  const q = a / ulp
  const floor = Math.floor(q)
  const frac = q - floor
  const r = frac > 0.5 || (frac === 0.5 && floor % 2 === 1) ? floor + 1 : floor
  const value = r * ulp
  if (value > maxOf(f)) return { value: f.hasInf ? sign * Infinity : null, overflow: true, underflow: false }
  return { value: sign * value, overflow: false, underflow: value === 0 }
}

/** 「存哪个数」的几档：精度（0.1、1.001）、范围（1000.3、70000、300 万）、很小的数（0.00001）。 */
export const STORE_CHOICES = [0.1, 1.001, 1000.3, 70000, 3_000_000, 0.00001] as const

/** GPUOpen「Using the Matrix Cores of AMD RDNA 4 architecture GPUs」的表：每个 CU 每个时钟几次运算（FLOPS/clock/CU）。 */
export const PER_CLOCK = [
  { gpu: 'RX 6950 XT', arch: 'RDNA 2', fp16: 256, bf16: null, int8: 512 },
  { gpu: 'RX 7900 XTX', arch: 'RDNA 3', fp16: 512, bf16: 512, int8: 512 },
  { gpu: 'RX 9070 XT', arch: 'RDNA 4', fp16: 1024, bf16: 1024, int8: 2048 },
] as const

/** 每个 CU 每个时钟几次 × CU 数 × 加速频率，换成每秒万亿次（TFLOPS 或 TOPS）。 */
export function peakOf(perClock: number, cus = CUS, mhz = BOOST_MHZ): number {
  return (perClock * cus * mhz * 1e6) / 1e12
}

/** PyTorch 的 .to() 存数再读回来的样子（单测拿它核对 roundTo）：inf 写成字符串。 */
export const TORCH_STORES = data.stores as { values: number[] } & Record<'FP16' | 'BF16' | 'FP8' | 'BF8', (number | string)[]>

// ── 实测：2-4 的参考记录 ─────────────────────────────────────────────────────

/**
 * 2-4 参考运行（AMD Radeon RX 9070 XT；ROCm 10.0.0）练习 3：4096 × 4096 的 FP16 torch.mm，
 * hg.roofline 打印的中位数、算力和占 FMA 屋顶的比例。FP32 的那一次是同一条记录里的 ROOF.mm（3-7 用过）。
 */
export const MM16 = { entry: ROOF.entry, n: 4096, ms: 1.091, tflops: 126, ofRoof: 2.576 } as const
/** 同一张卡（RX 9070 XT）产品页的 FP16 矩阵峰值。 */
export const CARD_FP16_MATRIX = RX.peakFp16Matrix

// ── 从一块到整个矩阵（探索三） ───────────────────────────────────────────────

/** 矩阵的大小：Notebook 动手第三段的 n，挑战的大矩阵、K 长的矩阵。 */
export const HANDS_ON = 2048
export const BIG = 4096
export const LONG = { M: 1024, N: 1024, K: 8192 } as const

/** FP16 分块的算术强度：一圈读 2·BK·(BM + BN) 字节，做 2·BM·BN·BK 次浮点运算（同 hg.tiles(dtype=torch.float16)）。 */
export function intensityOf(bm: number, bn: number): number {
  return (bm * bn) / (bm + bn)
}

/** C 一共几块（一组一块）。 */
export function groupsOf(bm: number, bn: number, m: number, n: number): number {
  return Math.ceil(m / bm) * Math.ceil(n / bn)
}

export interface Built {
  vgpr: number
  scratch: number
  lds: number
  /** hg.occupancy 打印的：一条 SIMD 住几个 wave。 */
  waves: number
}

export interface SampleOps {
  line: number
  source: string
  ops: { op: string; count: number }[]
}

/** 一种写法：Notebook 里的名字、块、一组几个 wave，一个 wave 算 C 的几行几列块 16 × 16（wm × wn）。 */
export interface Kernel {
  route: Route
  name: string
  BM: number
  BN: number
  BK: number
  waves: number
  wm: number
  wn: number
  built: Built
  /** HIP 版的读法：直接读显存（false），还是先搬进 LDS（true）；Triton 版由编译器排，是 null。 */
  viaLds: boolean | null
}

export const SAMPLE_DATE = data.date
export const ARCH = data.arch
export const TOOLS = data.tools
/** 编样例用的源码（取自 Notebook 源文件，单测核对两边一字不差）。 */
export const SOURCES = data.sources as { hip: Record<'one_wmma' | 'wmma_naive' | 'wmma_lds' | 'mine', string[]>; triton: string[] }
export const HIP_ROWS = data.hip.rows as Record<'one_wmma' | 'wmma_naive' | 'wmma_lds' | 'mine', Built & { block: number }>
export const HIP_LINES = data.hip.lines as {
  one_wmma: Record<'loadA' | 'loadB' | 'wmma' | 'store', SampleOps>
  wmma_naive: Record<'loadA' | 'loadB' | 'wmma' | 'store', SampleOps>
  wmma_lds: Record<'loadA' | 'storeB' | 'compute', SampleOps>
}
/** 每个 kernel 汇编里第一条 v_wmma 的原文：D、A、B、C 各是哪几个 VGPR。 */
export const HIP_WMMA = data.hip.wmma as Record<'one_wmma' | 'wmma_naive' | 'wmma_lds', string>
export type TritonName = '16×16 · 1 个 wave' | '64×64 · 4 个 wave' | '128×128 · 8 个 wave'
export const TRITON_ONE = data.triton.one as TritonName
export const TRITON_LAYOUT = data.triton.layout as { text: string; version: number; isTranspose: boolean; kWidth: number[]; warps: { m: number; n: number } }
export const TRITON_WMMA = data.triton.wmma as string
export const TRITON_ROWS = data.triton.rows as Record<TritonName, Built & { BM: number; BN: number; BK: number; warps: number; stages: number; waveGrid: { m: number; n: number } }>
export const TRITON_LINES = data.triton.lines as Record<TritonName, Record<'loadA' | 'loadB' | 'dot' | 'store', SampleOps>>
/** 动手第二段：同一个 matmul_kernel 换输入的类型，tl.dot 编成哪条 WMMA。 */
export const TRITON_FORMATS = data.triton.formats as Record<'BF16' | 'FP8' | 'BF8', { triton: string; wmma: string[] }>

/** 一行源码编出的某种指令几条（没有就是 0）。 */
export function opCount(sample: SampleOps, op: string): number {
  return sample.ops.find((o) => o.op === op)?.count ?? 0
}

/** 一行源码编出的、名字以 prefix 开头的指令一共几条（例如 global_load、v_wmma）。 */
export function opsStarting(sample: SampleOps, prefix: string): number {
  return sample.ops.filter((o) => o.op.startsWith(prefix)).reduce((sum, o) => sum + o.count, 0)
}

/** 一条 v_wmma 的原文拆成 D、A、B、C 四个操作数（ISA 7.12.2 节表 42：VDST、SRC0、SRC1、SRC2）。 */
export function wmmaOperands(text: string): { op: string; d: string; a: string; b: string; c: string } {
  const [op, rest] = [text.slice(0, text.indexOf(' ')), text.slice(text.indexOf(' ') + 1)]
  const [d, a, b, c] = rest.split(',').map((s) => s.trim())
  return { op, d, a, b, c }
}

/** 「v[1:8]」有几个 VGPR。 */
export function vgprCount(range: string): number {
  const m = /^v\[(\d+):(\d+)\]$/.exec(range)
  return m ? Number(m[2]) - Number(m[1]) + 1 : /^v\d+$/.test(range) ? 1 : 0
}

const hipKernel = (name: 'wmma_naive' | 'wmma_lds', BM: number, waves: number, wm: number, wn: number, viaLds: boolean): Kernel => ({
  route: 'hip', name, BM, BN: BM, BK: 16, waves, wm, wn, built: HIP_ROWS[name], viaLds,
})

const tritonKernel = (name: TritonName): Kernel => {
  const row = TRITON_ROWS[name]
  return {
    route: 'triton', name, BM: row.BM, BN: row.BN, BK: row.BK, waves: row.warps,
    wm: row.BM / SIZE / row.waveGrid.m, wn: row.BN / SIZE / row.waveGrid.n, built: row, viaLds: null,
  }
}

/** Notebook 动手第三段的写法（hg.rounds 的名字），按 Notebook 里的顺序。 */
export const KERNELS: Record<Route, readonly Kernel[]> = {
  hip: [hipKernel('wmma_naive', 16, 1, 1, 1, false), hipKernel('wmma_lds', 64, 4, 2, 2, true)],
  triton: (Object.keys(TRITON_ROWS) as TritonName[]).map(tritonKernel),
}

export interface Account {
  kernel: Kernel
  intensity: number
  groups: number
  /** 一个 wave 每走 16 个 K：读几份 A、几份 B（一份是一块 16 × 16 里这个 wave 的那 8 个数），做几条 WMMA。 */
  aFrags: number
  bFrags: number
  wmmas: number
  /** 读进来的一份 A 用几次（进几条 WMMA）、一份 B 用几次。 */
  aUses: number
  bUses: number
  /** 光累加就占几个 VGPR（每块 8 个 FP32）。 */
  accVgprs: number
}

/** 一种写法放到 n × n × n 上的账。 */
export function accountOf(kernel: Kernel, n = HANDS_ON): Account {
  return {
    kernel,
    intensity: intensityOf(kernel.BM, kernel.BN),
    groups: groupsOf(kernel.BM, kernel.BN, n, n),
    aFrags: kernel.wm,
    bFrags: kernel.wn,
    wmmas: kernel.wm * kernel.wn,
    aUses: kernel.wn,
    bUses: kernel.wm,
    accVgprs: kernel.wm * kernel.wn * PER_LANE,
  }
}

/** PyTorch 的两个库（hg.blas 换的）：名字同 Notebook 里 hg.compare 的那两行。 */
export const LIBRARIES = ['rocBLAS', 'hipBLASLt'] as const

// ── 实测：这一关的参考记录 ──────────────────────────────────────────────────

/**
 * 这一关在参考机器上的参考记录（实验档案馆）。数从条目的单元输出（hg.formats、hg.blas、hg.compare 打印的）里照抄，单测逐个
 * 核对档案原文；耗时都是中位数（ms），算力是 hg.compare 那一列（TFLOPS）。
 * - formats：探索二 hg.formats 那张表，两个 n × n 的标准正态矩阵，每种格式的相对误差和耗时（FormatLab 画它）。两条路线
 *   这一段跑的是同一段代码，只取 HIP 版这一次。参考机器上六种都乘得了。
 * - libraries、blas：动手第三段 hg.blas 进去时打印的库和版本，hg.compare 那张表（2048³，两个库和 hg.rounds 里的几种写法，
 *   名字同 Notebook；BlasBench 默认画它）。
 * - big、long：挑战「拿证据」的两张表（4096³、1024 × 8192 × 1024）；mine 是参考解（HIP：一组 8 个 wave 算 128 × 128，每个
 *   wave 2 × 4 块 WMMA，K 是 8 的倍数时 A 一次读 16 字节，B 逐个读；Triton：128 × 128、BK = 64、8 个 wave、num_stages = 2）。
 * - ways：参考运行末尾附加的一个单元，几种写法和 torch.mm 在同一张表里计时。
 */
export const HERE = {
  hip: {
    entry: 'trial-gemm-matrix-cores/hip-rx-9070-xt-2026-12-23',
    formats: {
      n: 4096,
      rows: {
        FP32: { error: 1.1e-6, ms: 9.022 }, FP16: { error: 0.00036, ms: 1.092 }, BF16: { error: 0.0029, ms: 1.078 },
        FP8: { error: 0.038, ms: 0.6303 }, BF8: { error: 0.075, ms: 0.606 }, INT8: { error: 0.017, ms: 0.6962 },
      },
    },
    libraries: { rocBLAS: '5.6.0.8d1ae90e', hipBLASLt: '1.4.1' },
    blas: {
      rocBLAS: { ms: 0.1248, tflops: 137.70 }, hipBLASLt: { ms: 0.127, tflops: 135.30 },
      wmma_naive: { ms: 1.031, tflops: 16.67 }, wmma_lds: { ms: 0.3763, tflops: 45.65 },
    },
    big: { torch: 1.1, mine: 2.363 },
    long: { torch: 0.2414, mine: 0.7487 },
    ways: {
      big: {
        torch: 1.097, wmma_naive: 8.763, '64×64 · 逐个读': 7.745, '64×64 · A 一次 16 字节': 3.251,
        '128×128 · A 一次 16 字节（参考解）': 2.402,
      },
      long: {
        torch: 0.2417, wmma_naive: 1.197, '64×64 · 逐个读': 1.696, '64×64 · A 一次 16 字节': 0.7883,
        '128×128 · A 一次 16 字节（参考解）': 0.7394,
      },
    },
  },
  triton: {
    entry: 'trial-gemm-matrix-cores/triton-rx-9070-xt-2026-12-23',
    libraries: { rocBLAS: '5.6.0.8d1ae90e', hipBLASLt: '1.4.1' },
    blas: {
      rocBLAS: { ms: 0.1253, tflops: 137.07 }, hipBLASLt: { ms: 0.1283, tflops: 133.88 },
      '16×16 · 1 个 wave': { ms: 1.546, tflops: 11.11 }, '64×64 · 4 个 wave': { ms: 0.1683, tflops: 102.10 },
      '128×128 · 8 个 wave': { ms: 0.1515, tflops: 113.43 },
    },
    big: { torch: 1.11, mine: 1.298 },
    long: { torch: 0.2414, mine: 0.184 },
    ways: {
      big: {
        torch: 1.114, '16×16×16 · 1 个 wave': 25.93, '64×64×32 · 4 个 wave': 2.587, '128×128×32 · 8 个 wave · 2 级': 1.407,
        '128×128×64 · 8 个 wave · 2 级': 1.301, '128×256×32 · 8 个 wave · 2 级': 1.279,
      },
      long: {
        torch: 0.2418, '16×16×16 · 1 个 wave': 1.671, '64×64×32 · 4 个 wave': 0.2421, '128×128×32 · 8 个 wave · 2 级': 0.1886,
        '128×128×64 · 8 个 wave · 2 级': 0.183, '128×256×32 · 8 个 wave · 2 级': 0.2204,
      },
    },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」、hg.formats 的「比 FP32 快」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

// ── 读者贴进来的 hg.compare 表 ───────────────────────────────────────────────

/** 读不了时的「现象 + 原因 + 怎么改」（03 第 4 节）。 */
export class TableError extends Error {
  reason: string
  fix: string
  constructor(message: string, reason: string, fix: string) {
    super(message)
    this.name = 'TableError'
    this.reason = reason
    this.fix = fix
  }
}

/** hg.compare 表头里可能有的几列（hello_gpu 的 _HEADERS），按打印的顺序；最后一列是「相对 <基线>」。 */
const COMPARE_HEADERS = ['中位数 ms', 'p10 ms', 'p90 ms', '带宽 GB/s', '占峰值带宽', '算力 TFLOPS', '占峰值算力'] as const

export interface PastedRow {
  name: string
  ms: number
  /** 没给 flops 时表里没有算力这一列：null。 */
  tflops: number | null
}

/**
 * 读 hg.compare 打印的表：表头一行写着「中位数 ms」等几列（最后一列是「相对 rocBLAS」这样的倍数），下面一个实现一行，
 * 名字在前（可以有空格），几列数在后。返回每一行的名字、中位数、算力；读不了时抛 TableError。
 */
export function parseCompareTable(text: string): PastedRow[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n')
  const head = lines.findIndex((line) => line.includes(COMPARE_HEADERS[0]))
  if (head < 0) {
    throw new TableError('没找到表头。', '要的是 hg.compare 打印的那张表，表头一行写着「中位数 ms」。',
      '从 Notebook 里 board = hg.compare(…) 那个单元的输出里，连表头一起复制整张表。')
  }
  const present = COMPARE_HEADERS.filter((h) => lines[head].includes(h))
  const columns = present.length + (lines[head].includes('相对 ') ? 1 : 0)
  const msAt = present.indexOf('中位数 ms')
  const tflopsAt = present.indexOf('算力 TFLOPS')
  const rows: PastedRow[] = []
  for (const raw of lines.slice(head + 1)) {
    const line = raw.trim()
    if (!line) continue
    // 表下面「（还没有这张卡的实测峰值……）」这一行是说明，不是表里的实现
    if (line.startsWith('（')) continue
    const tokens = line.split(/\s+/)
    if (tokens.length <= columns) {
      throw new TableError(`这一行读不懂：「${line}」。`, `表头有 ${columns} 列，这一行连名字在内只有 ${tokens.length} 段。`,
        '照原样复制，不要删掉中间的列。')
    }
    const name = tokens.slice(0, tokens.length - columns).join(' ')
    const cells = tokens.slice(tokens.length - columns)
    const ms = Number(cells[msAt])
    if (!Number.isFinite(ms) || ms <= 0) {
      throw new TableError(`${name} 的中位数读不懂：「${cells[msAt]}」。`, '中位数要是正数（毫秒）。',
        '照原样复制 hg.compare 打印的表，不要改里面的数。')
    }
    let tflops: number | null = null
    if (tflopsAt >= 0) {
      tflops = Number(cells[tflopsAt])
      if (!Number.isFinite(tflops) || tflops <= 0) {
        throw new TableError(`${name} 的算力读不懂：「${cells[tflopsAt]}」。`, '算力要是正数（TFLOPS）。',
          '照原样复制 hg.compare 打印的表，不要改里面的数。')
      }
    }
    if (rows.some((r) => r.name === name)) {
      throw new TableError(`${name} 出现了两次。`, 'hg.compare 的一张表里每个实现只有一行。', '只贴最后打印的那一张表。')
    }
    rows.push({ name, ms, tflops })
  }
  if (!rows.length) {
    throw new TableError('表头下面没有数。', '至少要有一行。', '从表头一直复制到最后一行。')
  }
  return rows
}

// ── 写法 ───────────────────────────────────────────────────────────────────

/** 数：整数照写，别的最多三位有效数字（16、21.3、0.24）。 */
export function numText(value: number): string {
  return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(3)))
}

const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹'

/** 几次方写成上标：power(-4) → 「10⁻⁴」，power(-10, 2) → 「2⁻¹⁰」。 */
export function power(exponent: number, base = 10): string {
  const digits = [...String(Math.abs(exponent))].map((d) => SUPERSCRIPT[Number(d)]).join('')
  return `${base}${exponent < 0 ? '⁻' : ''}${digits}`
}

/** 存进去以后的数：最多 8 位有效数字，很大、很小的用 × 10 的几次方写（3.3895314 × 10³⁸）。 */
export function storedText(value: number): string {
  if (value === 0) return '0'
  if (!Number.isFinite(value)) return value > 0 ? 'inf' : '−inf'
  const a = Math.abs(value)
  if (a >= 1e7 || a < 1e-4) {
    const [m, e] = value.toExponential(7).split('e')
    return `${String(Number(m)).replace(/^-/, '−')} × ${power(Number(e))}`
  }
  return String(Number(value.toPrecision(8))).replace(/^-/, '−')
}

/** 相对误差：两位有效数字的科学记数法（3.6 × 10⁻⁴）；0 写「0」。 */
export function errorText(value: number): string {
  if (value === 0) return '0'
  const [m, e] = value.toExponential(1).split('e')
  return `${m} × ${power(Number(e))}`
}

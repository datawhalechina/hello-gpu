/**
 * 副本「量化矩阵乘」：题目里那个小 x 怎么量化（每行一个 scale，或者整个一个），还原回来差多少，和一行 w 的点积怎样
 * 先做整数乘加、最后乘一次 scale（纯函数，单测在 scripts/tests/dungeon-quantized-matmul.test.mjs）。解读的句子写在
 * scenes/ScaleRows.vue 里，这里只算数。
 *
 * 量化：scale = 这一行绝对值最大的数 ÷ 127，q = round(x ÷ scale)，存成 −127～127 的 INT8；还原 q · scale。
 * 小 x 三行、每行 6 个数，第 2 行（第 2 个 token）整行大 20 倍，同 Notebook 动手第一段。w 的一行是一个输出的 6 个权重，
 * 也每行一个 scale。点积 Σ (sx · q)(sw · r) = sx · sw · Σ q · r：两个 scale 在这一项里是常数，提到求和外面。
 * 实验室 Notebook 的矩阵是 4096 × 4096 乘 4096 × 4096（NOTEBOOK）。
 * 实测：这道题在参考机器上的参考记录（实验档案馆，HERE、QUANT_ERRORS）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */

export const EXERCISE_ID = 'dungeon-quantized-matmul'

/** INT8 量化用的范围：−127～127（同 LLM.int8() 论文的 absmax 量化）。 */
export const QMAX = 127

/** 题目里的 x：3 个 token，每个 6 维；第 2 行是 [−0.48, 0.26, 3.16, 0.8, −0.7, 0.26] 大了 20 倍。 */
export const X: readonly (readonly number[])[] = [
  [2.38, -1.68, 1.15, -0.63, 0.29, -0.43],
  [0.63, 1.06, -0.95, 1.21, -0.86, 2.25],
  [-9.6, 5.2, 63.2, 16, -14, 5.2],
]
/** w 的一行：一个输出的 6 个权重。 */
export const W_ROW: readonly number[] = [0.8, -0.5, 1.2, 0.3, -1.1, 0.65]

/** scale 怎么取：每行一个，或者整个 x 一个。 */
export type Mode = 'row' | 'whole'
export const MODES: readonly { value: Mode; label: string }[] = [
  { value: 'row', label: '每行一个 scale' },
  { value: 'whole', label: '整个 $x$ 一个 scale' },
]

const absMax = (values: readonly number[]) => Math.max(...values.map(Math.abs))

/** 每一行用的 scale：每行一个时是这一行的最大绝对值 ÷ 127，整个一个时每行都是整个 x 的最大绝对值 ÷ 127。 */
export function scalesOf(x: readonly (readonly number[])[] = X, mode: Mode = 'row'): number[] {
  const whole = absMax(x.flat()) / QMAX
  return x.map((row) => (mode === 'row' ? absMax(row) / QMAX : whole))
}

/** 量化一行：四舍五入到最近的整数，裁到 −127～127。 */
export function quantize(row: readonly number[], scale: number): number[] {
  if (!(scale > 0)) throw new Error(`scale 必须是正数，现在是 ${scale}`)
  return row.map((v) => Math.max(-QMAX, Math.min(QMAX, Math.round(v / scale))))
}

export interface QuantRow {
  values: readonly number[]
  scale: number
  q: number[]
  /** 还原回来：q · scale。 */
  back: number[]
  /** 还原回来最多差多少，占这一行最大绝对值的比例。 */
  error: number
}

/** 量化 x 的每一行。 */
export function quantizeRows(x: readonly (readonly number[])[] = X, mode: Mode = 'row'): QuantRow[] {
  const scales = scalesOf(x, mode)
  return x.map((values, i) => {
    const scale = scales[i]
    const q = quantize(values, scale)
    const back = q.map((v) => v * scale)
    const error = Math.max(...back.map((b, k) => Math.abs(b - values[k]))) / absMax(values)
    return { values, scale, q, back, error }
  })
}

export interface Dot {
  /** x 这一行、w 这一行的整数。 */
  q: number[]
  r: number[]
  /** Σ q · r：整数乘、整数加，没有舍入。 */
  sum: number
  sx: number
  sw: number
  /** sum · sx · sw：最后乘一次 scale。 */
  scaled: number
  /** 不量化的点积。 */
  exact: number
}

/** x 的第 i 行和 w 的那一行的点积：先整数乘加，最后乘一次 sx · sw。 */
export function dotOf(i: number, mode: Mode = 'row', x: readonly (readonly number[])[] = X, wRow: readonly number[] = W_ROW): Dot {
  if (!Number.isInteger(i) || i < 0 || i >= x.length) throw new Error(`x 只有 ${x.length} 行，没有第 ${i} 行`)
  const rows = quantizeRows(x, mode)
  const sw = absMax(wRow) / QMAX
  const r = quantize(wRow, sw)
  const { q, scale: sx } = rows[i]
  const sum = q.reduce((acc, v, k) => acc + v * r[k], 0)
  const exact = x[i].reduce((acc, v, k) => acc + v * wRow[k], 0)
  return { q, r, sum, sx, sw, scaled: sum * sx * sw, exact }
}

/** 实验室 Notebook 的矩阵（同 notebooks/src/dungeon/quantized-matmul.md）：x 是 M × K，w 是 N × K。 */
export const NOTEBOOK = { M: 4096, N: 4096, K: 4096 } as const

/** INT32 装得下的最大的整数和：K 个 127 × 127。 */
export function largestSum(k: number = NOTEBOOK.K): number {
  return k * QMAX * QMAX
}

/** 各个矩阵多少字节：INT8 的 x、w，FP16 的 x、w（不量化），FP16 的 y。 */
export function bytesOf(nb = NOTEBOOK): { int8: number; fp16: number; y: number } {
  return { int8: (nb.M + nb.N) * nb.K, fp16: 2 * (nb.M + nb.N) * nb.K, y: 2 * nb.M * nb.N }
}

// ── 实测：这道题的参考记录 ──────────────────────────────────────────────────

/**
 * 这道题在参考机器上的参考记录（实验档案馆，两条路线各一条）。耗时都是中位数（ms），原样几位就几位。
 * - intMm：动手「torch._int_mm 和不量化的 torch.mm 比」那张表。torch 是不量化的 torch.mm（FP16），int_mm 是 torch._int_mm。
 * - board：挑战「和不量化的 torch.mm 比」那张表（交成绩用的）。mine 是参考解，题解的写法：HIP 一组 8 个 wave 算 128 × 128、
 *   K 一圈走 32、一次读 16 个 INT8（block 256）；Triton BM = BN = 128、BK = 64、8 个 wave、num_stages = 2。
 * - wmma：HIP 版 hg.isa 读 WMMA 那一行（__builtin_amdgcn_wmma），编出几条 v_wmma_i32_16x16x16_iu8：K 一圈的两步展开了，
 *   2 × 4 条一步。
 * 照第三级提示改对 TODO 的那一轮是 R-08 在参考机器上验证星级时跑的，没有存进档案馆（HIP 版 ★☆☆，Triton 版 ★★☆），
 * 正文只写星级。
 */
export const HERE = {
  hip: {
    entry: 'dungeon-quantized-matmul/hip-rx-9070-xt-2026-12-23',
    intMm: { torch: 1.047, int_mm: 0.6067 },
    board: { torch: 1.034, mine: 1.578 },
    wmma: 16,
  },
  triton: {
    entry: 'dungeon-quantized-matmul/triton-rx-9070-xt-2026-12-23',
    intMm: { torch: 1.043, int_mm: 0.6067 },
    board: { torch: 1.039, mine: 0.6733 },
  },
} as const

/**
 * 动手第一、二段打印的误差，两条路线的参考记录（HERE 的两条）打印的一样：同一个随机种子、同一段代码。
 * row、whole：每行一个 scale、整个一个 scale 时，第 0 行、第 7 行（整行大 20 倍的那一行）还原回来最多差这一行最大值的百分之几；
 * relative：4096 × 4096 乘出来，量化带来的相对误差。
 */
export const QUANT_ERRORS = { row: ['0.39%', '0.39%'], whole: ['8.97%', '0.39%'], relative: '1.22%' } as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

/**
 * 副本「LayerNorm 变体」：题目里那一行的分段统计，和「一段交给一队」时队里怎么合（纯函数，单测在
 * scripts/tests/dungeon-layernorm-variants.test.mjs）。解读的句子写在 scenes/SegmentNorm.vue 里，这里只算数。
 *
 * 一行 16 个数，切成 G 段（G = 1、2、4），每段各算均值 μ、方差 σ²，输出 (x − μ) / √(σ² + ε)；示意里 w 取 1、b 取 0。
 * G = 1 就是 LayerNorm。这一行前 8 个数在 2 上下，后 8 个在 10 上下：整行一起算，前一半全是负的、后一半全是正的；
 * 切成两段，两段各减各的均值，结果一模一样。
 * 一段交给一队：示意里一队 4 个 lane（真卡上 32 或 64 个），lane l 拿这一段的第 l、l + 4、……个数，先各加各的，
 * 再隔 2 个、隔 1 个两两交换相加（同 __shfl_xor 的 d = 2、1），每个 lane 都拿到整段的和。
 * 实验室 Notebook 的 x 是 16384 行、4096 列，每 128 列一段（NOTEBOOK_*）。
 */

export const EXERCISE_ID = 'dungeon-layernorm-variants'

/** 题目里那一行：前 8 个数在 2 上下，后 8 个在 10 上下。 */
export const ROW: readonly number[] = [1, 3, 2, 4, 0, 2, 3, 1, 9, 11, 10, 12, 8, 10, 11, 9]
/** 一队几个 lane（示意）。 */
export const LANES = 4
export const EPS = 1e-5

/** 切成几段：1 段就是 LayerNorm。 */
export const GROUPS: readonly { value: number; label: string }[] = [
  { value: 1, label: '1 段（LayerNorm）' },
  { value: 2, label: '2 段' },
  { value: 4, label: '4 段' },
]

/** 实验室 Notebook 的数据（同 notebooks/src/dungeon/layernorm-variants.md）：每 128 列一段。 */
export const NOTEBOOK_ROWS = 16384
export const NOTEBOOK_COLS = 4096
export const SEGMENT = 128
export const NOTEBOOK_GROUPS = NOTEBOOK_COLS / SEGMENT
export const ELEMENT_BYTES = 4

export interface Segment {
  /** 第几段，从 0 数。 */
  index: number
  /** 这一段的第一个数在这一行的第几列。 */
  start: number
  values: number[]
  mean: number
  variance: number
  /** (x − μ) / √(σ² + ε)，w = 1、b = 0。 */
  out: number[]
}

/** 把一行切成 groups 段，每段各算均值、方差和输出。groups 要整除这一行的长度。 */
export function segmentsOf(row: readonly number[] = ROW, groups = 1, eps = EPS): Segment[] {
  if (!Number.isInteger(groups) || groups < 1 || row.length % groups !== 0) {
    throw new Error(`一行 ${row.length} 个数切不成 ${groups} 段`)
  }
  const length = row.length / groups
  return Array.from({ length: groups }, (_, index) => {
    const start = index * length
    const values = row.slice(start, start + length)
    const mean = values.reduce((sum, v) => sum + v, 0) / length
    // 先减均值再平方（2-10 的挑战）：和这一行偏多远没有关系。
    const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / length
    const scale = 1 / Math.sqrt(variance + eps)
    return { index, start, values, mean, variance, out: values.map((v) => (v - mean) * scale) }
  })
}

/** 切成 groups 段以后，这一行的输出（按列排好）。 */
export function normalized(row: readonly number[] = ROW, groups = 1, eps = EPS): number[] {
  return segmentsOf(row, groups, eps).flatMap((s) => s.out)
}

/** 一段交给一队：lane l 拿这一段的第 l、l + lanes、……个数。 */
export function laneValues(segment: readonly number[], lanes = LANES): number[][] {
  return Array.from({ length: lanes }, (_, lane) => segment.filter((_, k) => k % lanes === lane))
}

/** 队里两两交换的一步：隔 d 个 lane 相加，values 是这一步之后每个 lane 手里的数。 */
export interface ShuffleStep {
  d: number
  values: number[]
}

/**
 * 队里合一段的和（同 HIP 版的 for (d = warpSize / 2; d > 0; d /= 2) sum += __shfl_xor(sum, d)）。
 * partial 是每个 lane 先各加各的；steps 是每一步之后每个 lane 手里的数，最后一步人人都是整段的和。lanes 要是 2 的幂。
 */
export function waveSum(segment: readonly number[], lanes = LANES): { partial: number[]; steps: ShuffleStep[] } {
  const partial = laneValues(segment, lanes).map((held) => held.reduce((sum, v) => sum + v, 0))
  const steps: ShuffleStep[] = []
  let current = partial
  for (let d = lanes / 2; d >= 1; d /= 2) {
    const before = current
    current = before.map((v, lane) => v + before[lane ^ d])
    steps.push({ d, values: current })
  }
  return { partial, steps }
}

/** Notebook 的数据上，最少要搬的字节：x、w、b 各读一遍，y 写一遍。 */
export function leastBytes(rows = NOTEBOOK_ROWS, cols = NOTEBOOK_COLS): number {
  return (2 * rows * cols + 2 * cols) * ELEMENT_BYTES
}

/**
 * torch 的 F.group_norm 在 GPU 上的两个 kernel 各读写多少字节（PyTorch 2.9.0 的 group_norm_kernel.cu，按算法数）：
 * 第一个读 x，每段写一个均值、一个 rstd；第二个读 x、均值、rstd、w、b，写 y。
 */
export function torchGroupNormBytes(rows = NOTEBOOK_ROWS, cols = NOTEBOOK_COLS, groups = NOTEBOOK_GROUPS) {
  const x = rows * cols * ELEMENT_BYTES
  const stats = 2 * rows * groups * ELEMENT_BYTES
  const moments = x + stats
  const forward = x + stats + 2 * cols * ELEMENT_BYTES + x
  return { moments, forward, total: moments + forward }
}

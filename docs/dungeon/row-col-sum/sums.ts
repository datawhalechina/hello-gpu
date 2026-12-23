/**
 * 副本「行求和与列求和」：题目里那张小表的读法和正文里的数（纯函数，单测在 scripts/tests/dungeon-row-col-sum.test.mjs）。
 * 解读的句子写在 scenes/WaveReads.vue 里，这里只算数。
 *
 * 小表 4 行 16 列，一行接一行存：第 r 行第 c 列是第 r × 16 + c 格。一队 4 个线程（示意：真卡上一队 32 或 64 个），
 * 四种排法：求行和还是列和 × 一组管一个和还是一个线程管一个和。
 * - 一组管一个和：第 0 组管第 0 个和，组里的线程分着读这个和要加的数，线程 t 第 s 步读第 t + s × 4 个；读完组里再合起来。
 * - 一个线程管一个和：线程 t 管第 t 个和，第 s 步读它要加的第 s 个数；读完就是答案，不用合。
 * waveReads 给出第一队线程第 s 步同时读的数：在表里的行、列，在一维数组里的下标。
 * 实验室 Notebook 的表是 1024 行、65536 列（NOTEBOOK_ROWS、NOTEBOOK_COLS），FP32 一个数 4 字节。
 */

export const EXERCISE_ID = 'dungeon-row-col-sum'

/** 小表：4 行 16 列；一队 4 个线程。 */
export const ROWS = 4
export const COLS = 16
export const LANES = 4

/** 实验室 Notebook 里那张表（同 notebooks/src/dungeon/row-col-sum.md）。 */
export const NOTEBOOK_ROWS = 1024
export const NOTEBOOK_COLS = 65536
export const ELEMENT_BYTES = 4

export type Direction = 'row' | 'col'
export type Owner = 'group' | 'thread'

export const DIRECTIONS: readonly { value: Direction; label: string }[] = [
  { value: 'row', label: '行求和' },
  { value: 'col', label: '列求和' },
]
export const OWNERS: readonly { value: Owner; label: string }[] = [
  { value: 'group', label: '一组管一个和' },
  { value: 'thread', label: '一个线程管一个和' },
]

/** 一个线程这一步读的数：第几个线程（lane）、在表里第几行第几列、在一维数组里第几格。 */
export interface Read {
  lane: number
  row: number
  col: number
  index: number
}

/** 一个和要加几个数：行和加一行的 16 个，列和加一列的 4 个。 */
export function lengthOf(direction: Direction): number {
  return direction === 'row' ? COLS : ROWS
}

/** 这种排法第一队线程要读几步：一组管一个和时每步读 4 个，一个线程管一个和时每个线程自己读完。 */
export function stepsOf(direction: Direction, owner: Owner): number {
  const length = lengthOf(direction)
  return owner === 'group' ? Math.ceil(length / LANES) : length
}

/** 第一队线程第 step 步（从 0 数）同时读的数，按线程排好。读到表外面的线程不读（这张小表上没有）。 */
export function waveReads(direction: Direction, owner: Owner, step: number): Read[] {
  const reads: Read[] = []
  for (let lane = 0; lane < LANES; lane++) {
    // 一组管一个和：第 0 个和的第 lane + step × 4 个数；一个线程管一个和：第 lane 个和的第 step 个数。
    const [sum, k] = owner === 'group' ? [0, lane + step * LANES] : [lane, step]
    const [row, col] = direction === 'row' ? [sum, k] : [k, sum]
    if (row < ROWS && col < COLS) reads.push({ lane, row, col, index: row * COLS + col })
  }
  return reads
}

/** 这一步读的数在一维数组里最远隔几格：下标排好以后相邻两个的差，取最大的；只有一个数时是 0，挨着是 1。 */
export function gapOf(reads: readonly Read[]): number {
  const sorted = reads.map((r) => r.index).sort((a, b) => a - b)
  let gap = 0
  for (let i = 1; i < sorted.length; i++) gap = Math.max(gap, sorted[i] - sorted[i - 1])
  return gap
}

/** 这种排法里第一队线程每一步读的数都挨着。 */
export function readsTogether(direction: Direction, owner: Owner): boolean {
  return Array.from({ length: stepsOf(direction, owner) }, (_, s) => waveReads(direction, owner, s))
    .every((reads) => gapOf(reads) <= 1)
}

/** 读完以后要不要在组里合：一组管一个和时，组里每个线程手里只有一部分。 */
export function needsCombine(owner: Owner): boolean {
  return owner === 'group'
}

/** 一队 lanes 个线程同时读一次，读的数在 rows × cols 的表里散在多少字节里（同 Notebook「表在显存里怎么排」那一格的算法）。 */
export function spanBytes(direction: Direction, lanes: number, cols = NOTEBOOK_COLS): number {
  const last = direction === 'row' ? lanes - 1 : (lanes - 1) * cols
  return (last + 1) * ELEMENT_BYTES
}

/** Notebook 那张表一行多少字节：顺着一列读时，相邻两个数隔这么远。 */
export const NOTEBOOK_ROW_BYTES = NOTEBOOK_COLS * ELEMENT_BYTES
/** Notebook 那张表一共多少字节。 */
export const NOTEBOOK_BYTES = NOTEBOOK_ROWS * NOTEBOOK_COLS * ELEMENT_BYTES

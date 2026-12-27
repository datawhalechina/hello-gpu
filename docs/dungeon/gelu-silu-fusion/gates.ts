/**
 * 副本「GELU / SiLU 融合」：题目里那张小 h 的读法和正文里的数（纯函数，单测在 scripts/tests/dungeon-gelu-silu-fusion.test.mjs）。
 * 解读的句子写在 scenes/GateHalves.vue 里，这里只算数。
 *
 * h 有 ROWS 行、2 × HALF 列，一行接一行存；每行前 HALF 列是门 g，后 HALF 列是 u（同 torch.chunk(h, 2, dim=-1)）。
 * 输出 y 有 ROWS 行、HALF 列：y 的第 i 个数在第 i / HALF 行、第 i % HALF 列，要的是同一行同一列的 g 和 u。
 * 第 r 行第 c 列的 g 在 h 的第 r × 2HALF + c 格，u 再往后 HALF 格。
 * 两种下标写法：按行算（对的写法）；只看 i（Notebook 里 TODO 原样的写法：g 读第 i 格、u 读第 i + HALF 格，只有第 0 行读对）。
 * 实验室 Notebook 的 h 是 16384 行、4096 列（NOTEBOOK_ROWS、NOTEBOOK_COLS），FP32 一个数 4 字节。
 */

export const EXERCISE_ID = 'dungeon-gelu-silu-fusion'

/** 小 h：3 行，每行前 4 列是 g、后 4 列是 u。 */
export const ROWS = 3
export const HALF = 4
export const COLS = 2 * HALF

/** 实验室 Notebook 里的 h（同 notebooks/src/dungeon/gelu-silu-fusion.md）：前 2048 列是 g，后 2048 列是 u。 */
export const NOTEBOOK_ROWS = 16384
export const NOTEBOOK_COLS = 4096
export const NOTEBOOK_HALF = NOTEBOOK_COLS / 2
export const ELEMENT_BYTES = 4

export type Indexing = 'row' | 'flat'

export const INDEXINGS: readonly { value: Indexing; label: string }[] = [
  { value: 'row', label: '按行算' },
  { value: 'flat', label: '只看 $i$' },
]

/** h 里的一格：一维数组里第几格、在第几行第几列，是 g 还是 u，在它那一半里是第几列。 */
export interface Cell {
  index: number
  row: number
  col: number
  part: 'g' | 'u'
  k: number
}

export function cellAt(index: number, half = HALF): Cell {
  const row = Math.floor(index / (2 * half))
  const col = index % (2 * half)
  return col < half ? { index, row, col, part: 'g', k: col } : { index, row, col, part: 'u', k: col - half }
}

/** y 的第 i 个数在第几行第几列。 */
export function outputAt(i: number, half = HALF): { row: number; col: number } {
  return { row: Math.floor(i / half), col: i % half }
}

/** 算 y 的第 i 个数时，g、u 各从 h 的第几格读。 */
export function readsOf(i: number, indexing: Indexing, half = HALF): { g: number; u: number } {
  if (indexing === 'flat') return { g: i, u: i + half }
  const { row, col } = outputAt(i, half)
  return { g: row * 2 * half + col, u: row * 2 * half + half + col }
}

/** 这种写法读到的两格，是不是 y 的第 i 个数要的那个 g 和那个 u（同一行、同一列）。 */
export function readsRight(i: number, indexing: Indexing, half = HALF): boolean {
  const { row, col } = outputAt(i, half)
  const { g, u } = readsOf(i, indexing, half)
  const a = cellAt(g, half)
  const b = cellAt(u, half)
  return a.part === 'g' && a.row === row && a.k === col && b.part === 'u' && b.row === row && b.k === col
}

/**
 * 一行代码里每个 kernel 读写哪几份数据，照 2-7 的算法数：读一个输入就是把它读一遍，写一个结果就是写一遍。
 * 一份是 y 那么大（g、u、中间结果 s = act(g) 和 y 都一样大）。
 * - steps：torch 分两步，act 读 g、写 s；乘法读 s、读 u、写 y。
 * - fused：一个 kernel，读 g、读 u、写 y，s 留在寄存器里。F.glu 也是一个 kernel，搬的一样多。
 */
export const LINES = {
  steps: [
    { op: 'act', reads: ['g'], writes: ['s'] },
    { op: 'mul', reads: ['s', 'u'], writes: ['y'] },
  ],
  fused: [{ op: 'fused', reads: ['g', 'u'], writes: ['y'] }],
} as const

export type Line = keyof typeof LINES

/** 这一行一共搬几份。 */
export function partsOf(line: Line): number {
  return LINES[line].reduce((sum, k) => sum + k.reads.length + k.writes.length, 0)
}

/** Notebook 的数据上，一份是多少字节：y 有 16384 × 2048 个 FP32 数。 */
export const NOTEBOOK_PART_BYTES = NOTEBOOK_ROWS * NOTEBOOK_HALF * ELEMENT_BYTES
/** Notebook 的 h 有多少字节：两份。 */
export const NOTEBOOK_H_BYTES = NOTEBOOK_ROWS * NOTEBOOK_COLS * ELEMENT_BYTES

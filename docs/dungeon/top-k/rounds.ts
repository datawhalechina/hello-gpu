/**
 * 副本「Top-K」：题目里那一行的 K 轮（纯函数，单测在 scripts/tests/dungeon-top-k.test.mjs）。
 * 解读的句子写在 scenes/KRounds.vue 里，这里只算数。
 *
 * 一行 12 个数，找最大的 3 个（示意：Notebook 里一行 4096 个数，K = 8）。一组 4 个线程，线程 t 手里是第 t、t + 4、t + 8 列，
 * 同 HIP 版：第 j 个数在第 threadIdx.x + j × blockDim.x 列，一开始读进来就留在手里，K 轮都不再读。每一轮：
 * 1. 每个线程在自己手里找最大的（数，列号）；敲掉的数是 -∞，不会被选中。
 * 2. 两两合，先和隔 2 个的线程合，再和隔 1 个的合（同 block_argmax 里 __shfl_xor 的 d = 2、1）：合完人人拿到同一对。
 * 3. 记下这一对，管那一列的线程把它敲掉。
 * 合的规矩（better）：数大的赢，一样大时列号小的赢。这一行有两个 9、两个 7，第一轮就用得上这条规矩。
 */

export const EXERCISE_ID = 'dungeon-top-k'

/** 题目里那一行：第 1、4 列都是 9，第 3、11 列都是 7。 */
export const ROW: readonly number[] = [3, 9, 1, 7, 9, 4, 2, 8, 5, 0, 6, 7]
export const K = 3
export const LANES = 4

/** 实验室 Notebook 的数据（同 notebooks/src/dungeon/top-k.md）。 */
export const NOTEBOOK_ROWS = 16384
export const NOTEBOOK_COLS = 4096
export const NOTEBOOK_K = 8
/** HIP 版一组的线程数和每个线程手里的数（Notebook 的 config 和 kernel 里的 v[16]）。 */
export const HIP_BLOCK = 256
export const HIP_PER_THREAD = 16

/** 一对（数，列号）。手里的数都敲掉了的线程交上来的是（-∞，列数），哪一对都比它大。 */
export interface Pair {
  value: number
  col: number
}

/** 合的规矩：数大的赢，一样大时列号小的赢。返回赢的那一对。 */
export function better(a: Pair, b: Pair): Pair {
  if (b.value > a.value || (b.value === a.value && b.col < a.col)) return b
  return a
}

/** 线程 lane 手里的列（第 lane、lane + LANES、……列）。 */
export function laneCols(lane: number, cols = ROW.length, lanes = LANES): number[] {
  const list: number[] = []
  for (let c = lane; c < cols; c += lanes) list.push(c)
  return list
}

export interface LaneState {
  lane: number
  /** 手里的列，和这一轮开始时每一列的数（敲掉了是 -∞）。 */
  cols: number[]
  values: number[]
  /** 这个线程自己手里最大的那一对。 */
  best: Pair
}

/** 两两合的一步：隔 d 个线程合，pairs 是每对线程，results 是合完以后每个线程手里的那一对。 */
export interface MergeStep {
  d: number
  pairs: [number, number][]
  results: Pair[]
}

export interface Round {
  /** 第几轮，从 0 数。 */
  t: number
  /** 这一轮开始前已经敲掉的列。 */
  knocked: number[]
  lanes: LaneState[]
  merges: MergeStep[]
  /** 这一轮找到的那一对：合完以后人人手里都是它。 */
  winner: Pair
}

/** 把 K 轮一轮一轮做出来（lanes 要是 2 的幂，同 wave 内两两交换）。 */
export function roundsOf(row: readonly number[] = ROW, k = K, lanes = LANES): Round[] {
  const knocked = new Set<number>()
  const rounds: Round[] = []
  for (let t = 0; t < k; t++) {
    const states: LaneState[] = Array.from({ length: lanes }, (_, lane) => {
      const cols = laneCols(lane, row.length, lanes)
      const values = cols.map((c) => (knocked.has(c) ? -Infinity : row[c]))
      // 只在更大时换：手里的列从小到大看，一样大时留下列号小的。
      const best = cols.reduce<Pair>((acc, c, i) => (values[i] > acc.value ? { value: values[i], col: c } : acc),
        { value: -Infinity, col: row.length })
      return { lane, cols, values, best }
    })
    let current = states.map((s) => s.best)
    const merges: MergeStep[] = []
    for (let d = lanes / 2; d >= 1; d /= 2) {
      const pairs: [number, number][] = []
      for (let lane = 0; lane < lanes; lane++) if (lane < (lane ^ d)) pairs.push([lane, lane ^ d])
      current = current.map((pair, lane) => better(pair, current[lane ^ d]))
      merges.push({ d, pairs, results: current })
    }
    const winner = current[0]
    rounds.push({ t, knocked: [...knocked].sort((a, b) => a - b), lanes: states, merges, winner })
    knocked.add(winner.col)
  }
  return rounds
}

/** 参考答案：按「数从大到小，一样大时列号从小到大」排好，取前 k 个（同 better 的规矩）。 */
export function topK(row: readonly number[] = ROW, k = K): Pair[] {
  return row.map((value, col) => ({ value, col }))
    .sort((a, b) => b.value - a.value || a.col - b.col)
    .slice(0, k)
}

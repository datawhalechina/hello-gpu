/**
 * 副本「稀疏矩阵向量乘」：题目里那个小矩阵按 CSR 存成什么样；一行派几个 lane 时，每个 wave 要走几步、每一步读 val 的
 * 第几个；实验室 Notebook 里两个大矩阵的数（行数、不是 0 的个数、最少要搬的字节、幂律行长的期望）。
 *
 * scenes/CsrLanes.vue 按这里画，scripts/tests/dungeon-spmv.test.mjs 核对。示意的 wave 只有 8 个 lane（真卡上是 32 个）：
 * 一行派 g 个 lane，一个 wave 算 8 / g 行，第 i 组 lane 算这个 wave 的第 i 行，同 Notebook 里 HIP 版的
 * g = blockDim.x / BM。一组 lane 隔着 g 个读这一行：第 t 步，组里第 j 个 lane 读这一行的第 j + t · g 个。
 * 实测：这道题在参考机器上的参考记录（实验档案馆，HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */

export const EXERCISE_ID = 'dungeon-spmv'

/** 题目里的小矩阵：8 行 16 列，每行写不是 0 的那几列（从小到大）。第 2 行是空的，第 3 行有 12 个。 */
export const ROWS: readonly (readonly number[])[] = [
  [1, 6],
  [3],
  [],
  [0, 1, 2, 4, 5, 7, 8, 9, 11, 12, 14, 15],
  [2, 9, 13],
  [10],
  [4, 11],
  [0, 7, 15],
]

/** 小矩阵的列数。 */
export const COLS = 16

/** 示意的 wave 只画 8 个 lane。 */
export const LANES = 8

/** 一行派几个 lane：旋钮的四档，都能整除 8。 */
export const GROUPS = [1, 2, 4, 8] as const

export interface Csr {
  /** rows + 1 个数：第 i 行是 col、val 的第 rowPtr[i] 到 rowPtr[i + 1] − 1 个。 */
  rowPtr: number[]
  /** 不是 0 的数各在第几列，一行接一行。 */
  col: number[]
}

/** 按行接起来：row_ptr 和 col（val 一一对应 col，小场景里不画）。 */
export function csrOf(rows: readonly (readonly number[])[] = ROWS): Csr {
  const rowPtr = [0]
  const col: number[] = []
  for (const row of rows) {
    col.push(...row)
    rowPtr.push(col.length)
  }
  return { rowPtr, col }
}

export interface Wave {
  /** 第几个 wave。 */
  index: number
  /** 这个 wave 算的几行：第 i 组 lane 算第 i 个。 */
  rows: number[]
  /** 要走几步：这几行里最长的那一行，g 个 lane 一起读，要 ⌈长度 / g⌉ 步。 */
  steps: number
  /** cells[t][lane]：第 t 步这个 lane 读 val 的第几个，没事干是 null。 */
  cells: (number | null)[][]
}

function checkGroup(g: number, lanes: number) {
  if (!Number.isInteger(g) || g < 1 || lanes % g !== 0) throw new Error(`一行 ${g} 个 lane 分不进 ${lanes} 个 lane 的 wave`)
}

/** 一行派 g 个 lane 时的每个 wave。 */
export function wavesOf(g: number, rows: readonly (readonly number[])[] = ROWS, lanes = LANES): Wave[] {
  checkGroup(g, lanes)
  const { rowPtr } = csrOf(rows)
  const perWave = lanes / g
  const waves: Wave[] = []
  for (let first = 0; first < rows.length; first += perWave) {
    const mine = rows.slice(first, first + perWave).map((_, i) => first + i)
    const steps = Math.max(...mine.map((r) => Math.ceil(rows[r].length / g)))
    const cells = Array.from({ length: steps }, (_, t) => Array.from({ length: lanes }, (_, lane) => {
      const r = first + Math.floor(lane / g)
      if (r >= rows.length) return null
      const k = rowPtr[r] + (lane % g) + t * g
      return k < rowPtr[r + 1] ? k : null
    }))
    waves.push({ index: waves.length, rows: mine, steps, cells })
  }
  return waves
}

export interface Summary {
  /** 派了几个 wave。 */
  waves: number
  /** 最慢的那个 wave 走几步：它不走完，管着的几行都写不出 y。 */
  slowest: number
  /** 全部 wave 的格子（步数 × lane 数）。 */
  slots: number
  /** 有事干的格子：每个不是 0 的数正好读一次。 */
  busy: number
  /** busy ÷ slots。 */
  share: number
}

export function summaryOf(g: number, rows: readonly (readonly number[])[] = ROWS, lanes = LANES): Summary {
  const waves = wavesOf(g, rows, lanes)
  const slots = waves.reduce((sum, wave) => sum + wave.steps * lanes, 0)
  const busy = csrOf(rows).col.length
  return { waves: waves.length, slowest: Math.max(...waves.map((wave) => wave.steps)), slots, busy, share: busy / slots }
}

/** 一步里读的 val 落在哪几格：最小、最大的位置，跨了几格，读了几个。全都没事干时是 null。 */
export function spanOf(step: readonly (number | null)[]): { first: number; last: number; width: number; reads: number } | null {
  const ks = step.filter((k): k is number => k !== null)
  if (ks.length === 0) return null
  const first = Math.min(...ks)
  const last = Math.max(...ks)
  return { first, last, width: last - first + 1, reads: ks.length }
}

/** 实验室 Notebook 的两个矩阵（同 notebooks/src/dungeon/spmv.md）。 */
export const NOTEBOOK = {
  /** 规整的：grid × grid 的网格上的五点差分。 */
  grid: 2048,
  /** 行长悬殊的：这么多行，方阵；行长按幂律抽，P(长度 ≥ t) = (xm / t)^alpha，最长 longest。 */
  skewRows: 2 ** 20,
  xm: 8,
  alpha: 1.5,
  longest: 2 ** 16,
  /** 超过这么多个算长行（参考解里整组一起算的门槛）。 */
  long: 512,
} as const

/** 五点差分：n × n 的网格上每个点连着上下左右，出了网格的不算。n² 行，不是 0 的有 5n² − 4n 个（四条边各少 n 个）。 */
export function stencilSize(n: number = NOTEBOOK.grid): { rows: number; nnz: number } {
  return { rows: n * n, nnz: 5 * n * n - 4 * n }
}

/** 最少要搬的字节：val、col 各读一遍，row_ptr 读一遍，x 读一遍，y 写一遍（方阵：x、y 都和行数一样长），都是 4 字节一个。 */
export function bytesOf(rows: number, nnz: number): number {
  return 8 * nnz + 4 * (rows + 1) + 8 * rows
}

/** 幂律的行长取整、封顶以后，长度不小于 m 的比例：m ≤ xm 时是 1，再往后是 (xm / m)^alpha，过了封顶是 0。 */
export function atLeast(m: number, nb = NOTEBOOK): number {
  if (m > nb.longest) return 0
  return Math.min(1, (nb.xm / m) ** nb.alpha)
}

/** 行长悬殊的矩阵按期望算：每行平均几个（Σ P(长度 ≥ m)）、一共约多少个、超过 long 个的约多少行。 */
export function skewExpect(nb = NOTEBOOK): { meanLength: number; nnz: number; longRows: number } {
  let meanLength = 0
  for (let m = 1; m <= nb.longest; m++) meanLength += atLeast(m, nb)
  return { meanLength, nnz: nb.skewRows * meanLength, longRows: nb.skewRows * atLeast(nb.long + 1, nb) }
}

// ── 实测：这道题的参考记录 ──────────────────────────────────────────────────

/**
 * 这道题在参考机器上的参考记录（实验档案馆，两条路线各一条）。耗时原样几位就几位。
 * - regular、skew：挑战「和拷贝比」的两张表（交成绩用的，中位数 ms），规整的矩阵和行长悬殊的矩阵。copy 拷贝同样多的字节，
 *   torch 是 PyTorch 的 CSR A @ x，mine 是参考解，题解的写法：HIP BM = 64、block 256（一行 4 个 lane）；Triton BM = 64、
 *   G = 8、4 个 wave，这一块里有长行才一行一行地找。
 * - trace：动手「torch 启动了哪个 kernel」的 hg.trace（行长悬殊的矩阵）。span 是这一行从开始到算完，busy 是 GPU 忙的时间
 *   占多少；rows 是 kernel 表，顺序同打印的，每行照原文：哪个算子启动的、kernel 或拷贝（hg.trace 去掉了模板参数）、
 *   耗时 µs、占 GPU 时间。
 * 照第三级提示改对 TODO 的那一轮是 R-08 在参考机器上验证星级时跑的，没有存进档案馆（HIP 版 ★☆☆，Triton 版 ★★☆），
 * 正文只写星级。
 */
export const HERE = {
  hip: {
    entry: 'dungeon-spmv/hip-rx-9070-xt-2026-12-23',
    regular: { copy: 0.3689, torch: 14.23, mine: 0.4212 },
    skew: { copy: 0.3607, torch: 4.936, mine: 0.644 },
    trace: {
      span: '15.902 ms',
      busy: '6%',
      rows: [
        { op: 'aten::matmul', kernel: 'Memcpy DtoH', us: '88.2', share: '9.8%' },
        { op: 'aten::matmul', kernel: 'Memcpy HtoD', us: '8.6', share: '0.9%' },
        { op: 'aten::matmul', kernel: '__amd_rocclr_fillBufferUnAligned.kd', us: '2.7', share: '0.3%' },
        { op: 'aten::matmul', kernel: 'Memcpy HtoD', us: '8.5', share: '0.9%' },
        { op: 'aten::matmul', kernel: 'csrmvn_adaptive_kernel', us: '796.2', share: '88.1%' },
      ],
    },
  },
  triton: {
    entry: 'dungeon-spmv/triton-rx-9070-xt-2026-12-23',
    regular: { copy: 0.3702, torch: 14.25, mine: 0.3712 },
    skew: { copy: 0.3618, torch: 5.023, mine: 0.7366 },
    trace: {
      span: '15.852 ms',
      busy: '6%',
      rows: [
        { op: 'aten::matmul', kernel: 'Memcpy DtoH', us: '89.5', share: '9.9%' },
        { op: 'aten::matmul', kernel: 'Memcpy HtoD', us: '9.0', share: '1.0%' },
        { op: 'aten::matmul', kernel: '__amd_rocclr_fillBufferUnAligned.kd', us: '2.7', share: '0.3%' },
        { op: 'aten::matmul', kernel: 'Memcpy HtoD', us: '8.4', share: '0.9%' },
        { op: 'aten::matmul', kernel: 'csrmvn_adaptive_kernel', us: '797.9', share: '87.9%' },
      ],
    },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

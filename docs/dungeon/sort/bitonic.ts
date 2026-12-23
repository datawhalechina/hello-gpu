/**
 * 副本「排序」：双调排序（bitonic sort）一步一步怎么比；一行数在一个 wave 里怎么放，哪几步要跨 lane 换数；
 * 实验室 Notebook 的数（一行 256 个、一个 wave 32 个 lane、每个 lane 8 个数）。
 *
 * scenes/BitonicSteps.vue 按这里画，scripts/tests/dungeon-sort.test.mjs 核对。
 * 一步 (k, j)：第 e 个数和第 e ^ j 个比；e & k 是 0 的那几段从小到大排，别的段从大到小；一对里下标小的留小的（从小到大时）。
 * 放法用「一个 lane 拿几个挨着的数」（chunk）说：第 e 个数在第 ⌊e / chunk⌋ % lanes 个 lane 上。
 * chunk = 1 是隔着放（第 r 个寄存器是第 lanes · r + lane 个），chunk = 每个 lane 的数个数是挨着放。
 * 这一对的两个数在不在同一个 lane：j < chunk 时只差 lane 里的位置；chunk ≤ j < chunk · lanes 时差在 lane 号上，要跨 lane；
 * 再大又回到同一个 lane（只差第几圈）。
 * 实测：这道题在参考机器上的参考记录（实验档案馆，HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */

export const EXERCISE_ID = 'dungeon-sort'

/** 题目里的 16 个数：1～16 打乱。 */
export const VALUES: readonly number[] = [9, 3, 14, 7, 1, 12, 5, 16, 8, 2, 11, 6, 15, 4, 13, 10]

/** 示意的 wave 只画 4 个 lane，每个 lane 4 个数。 */
export const LANES = 4
export const PER_LANE = 4

export type Layout = 'strided' | 'blocked'
export const LAYOUTS: readonly { value: Layout; label: string }[] = [
  { value: 'strided', label: '隔着放' },
  { value: 'blocked', label: '挨着放' },
]

/** 放法换成「一个 lane 拿几个挨着的数」。 */
export function chunkOf(layout: Layout, perLane: number = PER_LANE): number {
  return layout === 'strided' ? 1 : perLane
}

/** 第 e 个数在哪个 lane。 */
export function laneOf(e: number, chunk: number, lanes: number = LANES): number {
  return Math.floor(e / chunk) % lanes
}

/** n 个数（2 的幂）的每一步：k = 2、4……n，每个 k 里 j = k / 2、k / 4……1。一共 log₂n · (log₂n + 1) / 2 步。 */
export function stepsOf(n: number): { k: number; j: number }[] {
  if (!Number.isInteger(Math.log2(n)) || n < 2) throw new Error(`${n} 不是 2 的幂：双调排序要先补到 2 的幂`)
  const steps: { k: number; j: number }[] = []
  for (let k = 2; k <= n; k *= 2) for (let j = k / 2; j >= 1; j /= 2) steps.push({ k, j })
  return steps
}

/** 做一步：第 e 个和第 e ^ j 个比，留小的还是大的看 e & k、e & j。 */
export function applyStep(values: readonly number[], k: number, j: number): number[] {
  return values.map((v, e) => {
    const other = values[e ^ j]
    return ((e & k) === 0) === ((e & j) === 0) ? Math.min(v, other) : Math.max(v, other)
  })
}

/** 第 s 步做完以后的样子（s = 0 是原样）。 */
export function stateAfter(s: number, values: readonly number[] = VALUES): number[] {
  const steps = stepsOf(values.length)
  if (!Number.isInteger(s) || s < 0 || s > steps.length) throw new Error(`没有第 ${s} 步：一共 ${steps.length} 步`)
  return steps.slice(0, s).reduce((state, { k, j }) => applyStep(state, k, j), [...values])
}

/** 这一步的一对要不要跨 lane：两个数差在第 j 位，chunk ≤ j < chunk · lanes 时这一位落在 lane 号上。 */
export function crosses(j: number, chunk: number, lanes: number = LANES): boolean {
  return j >= chunk && j < chunk * lanes
}

/** n 个数排完，有几步要跨 lane 换数；每个 lane 拿 n / lanes 个数，每步每个数换一次，一个 lane 一共换几次。 */
export function crossCount(n: number, chunk: number, lanes: number = LANES): { steps: number; exchanges: number } {
  const steps = stepsOf(n).filter(({ j }) => crosses(j, chunk, lanes)).length
  return { steps, exchanges: steps * (n / lanes) }
}

/** 实验室 Notebook 的数据（同 notebooks/src/dungeon/sort.md）：一行 256 个，一个 wave 排一行。 */
export const NOTEBOOK = { rows: 131072, cols: 256, lanes: 32, perLane: 8 } as const

/**
 * 跨 lane 的那几步各用哪种指令（每个 lane 的条数）：两个数的 lane 号差 j / chunk。差 1、2、4、8 时两个 lane 在同一行
 * 16 个 lane 里，用 DPP 的 row_xmask；差 16 时在另一行的同一个位置，用 v_permlanex16_b32（同 3-6）。
 */
export function exchangeKinds(n: number, chunk: number, lanes: number = NOTEBOOK.lanes): { dpp: number; permlane: number } {
  const perLane = n / lanes
  let dpp = 0
  let permlane = 0
  for (const { j } of stepsOf(n)) {
    if (!crosses(j, chunk, lanes)) continue
    if (j / chunk < 16) dpp += perLane
    else permlane += perLane
  }
  return { dpp, permlane }
}

/** 读一遍 x、写一遍 out：一个数 8 字节。 */
export function bytesOf(nb = NOTEBOOK): number {
  return 8 * nb.rows * nb.cols
}

/**
 * torch.sort 一行不超过 4096 个时（PyTorch 2.9.0 的 Sort.cpp）：先把 x 拷进 values（读 4、写 4 字节），给 indices 填上
 * 0、1、2……（写 8 字节的 int64），再连 values 带 indices 原地排（读 12、写 12 字节）。一个数至少搬 40 字节。
 */
export const TORCH_BYTES_PER_VALUE = 4 + 4 + 8 + 12 + 12

// ── 实测：这道题的参考记录 ──────────────────────────────────────────────────

/**
 * 这道题在参考机器上的参考记录（实验档案馆，两条路线各一条）。耗时原样几位就几位。
 * - board：挑战「和 torch.sort、copy_ 比」那张表（交成绩用的，中位数 ms）。torch 是 torch.sort，copy 是 copy_，mine 是参考解：
 *   HIP 一个 lane 拿 8 个挨着的数、跨 lane 用 DPP 和 permlanex16；Triton tl.sort，num_warps = 1。
 * - radix：动手里 torch.sort 的 hg.trace：启动了几个 kernel，最后的基数排序 radixSortKVInPlace 耗时 µs、占 GPU 时间。
 * - exchanges：同一个单元里 hg.exchanges 在参考解的汇编里数出的跨 lane 指令（DPP、permlane 两列；ds_bpermute、读写 LDS 都是 –）。
 * 照第三级提示改对 TODO 的那一轮是 R-08 在参考机器上验证星级时跑的，没有存进档案馆（两条路线都是 ★★☆），正文只写星级。
 */
export const HERE = {
  hip: {
    entry: 'dungeon-sort/hip-rx-9070-xt-2026-12-23',
    board: { torch: 6.053, copy: 0.4517, mine: 0.4538 },
    radix: { kernels: 5, us: '5788.5', share: '81.8%' },
    exchanges: { dpp: 112, permlane: 8 },
  },
  triton: {
    entry: 'dungeon-sort/triton-rx-9070-xt-2026-12-23',
    board: { torch: 6.055, copy: 0.4516, mine: 0.4674 },
    radix: { kernels: 5, us: '5777.4', share: '81.8%' },
    exchanges: { dpp: 144, permlane: 16 },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

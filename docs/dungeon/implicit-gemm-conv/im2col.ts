/**
 * 副本「卷积（implicit GEMM）」：题目里那张小图的 3 × 3 窗口、展开成的矩阵 A，和不展开时现算的地址（纯函数，单测在
 * scripts/tests/dungeon-implicit-gemm-conv.test.mjs）。解读的句子写在 scenes/Im2colWindow.vue 里，这里只算数。
 *
 * 3 × 3 卷积，stride 1，四周补一圈 0（padding 1）：输出和输入一样大。按矩阵乘看，输出像素 m = (n, p, q) 是 A 的行，
 * 求和的下标 k = (r · 3 + s) · C + c 是 A 的列，A[m][k] = x[n][p + r − 1][q + s − 1][c]，出了图像的是 0。
 * 小图只有一张、一个通道（N = C = 1），4 × 4，像素的值就是它的编号 1～16：A 里看到几，就知道抄的是哪个像素。
 * 实验室 Notebook 的数据是 64 × 56 × 56 × 64（NHWC），64 个 3 × 3 × 64 的卷积核（NOTEBOOK）。
 * 实测：这道题在参考机器上的参考记录（实验档案馆，HERE）。数从条目的单元输出里照抄，单测逐个核对档案原文。
 */

export const EXERCISE_ID = 'dungeon-implicit-gemm-conv'

/** 小图的高和宽：4 × 4，一个通道。 */
export const H = 4
export const W = 4
/** 小图：第 i 个像素（按行数，从 0 起）的值是 i + 1。 */
export const IMAGE: readonly number[] = Array.from({ length: H * W }, (_, i) => i + 1)
/** 3 × 3 窗口的 9 格。 */
export const TAPS = 9

/** A 的这一行怎么来：先展开（im2col，整个 A 写进显存），或者用到时现算地址（implicit GEMM）。 */
export type Mode = 'im2col' | 'implicit'
export const MODES: readonly { value: Mode; label: string }[] = [
  { value: 'im2col', label: '先展开（im2col）' },
  { value: 'implicit', label: '现算地址（implicit）' },
]

export interface Tap {
  /** 窗口里的第几格：k = r · 3 + s。 */
  k: number
  r: number
  s: number
  /** 这一格在输入里的行、列（可能出界：−1 或 H、W）。 */
  row: number
  col: number
  /** 在图里：读 x；出了图像：补 0。 */
  inside: boolean
  /** 在一维的 x 里是第几个；出界的是 null。 */
  address: number | null
  /** A[m][k]：读到的像素值，补的是 0。 */
  value: number
}

/** 第 m 个输出像素（按行数，从 0 起）在输出图里的行 p、列 q。 */
export function pixelOf(m: number, h = H, w = W): { p: number; q: number } {
  if (!Number.isInteger(m) || m < 0 || m >= h * w) throw new Error(`输出像素只有 0～${h * w - 1}，没有第 ${m} 个`)
  return { p: Math.floor(m / w), q: m % w }
}

/** 第 m 个输出像素的 3 × 3 窗口：9 格各在输入的哪里（同 kernel 里的 ih = p + r − 1、iw = q + s − 1）。 */
export function windowOf(m: number, image: readonly number[] = IMAGE, h = H, w = W): Tap[] {
  const { p, q } = pixelOf(m, h, w)
  return Array.from({ length: TAPS }, (_, k) => {
    const r = Math.floor(k / 3)
    const s = k % 3
    const row = p + r - 1
    const col = q + s - 1
    const inside = row >= 0 && row < h && col >= 0 && col < w
    const address = inside ? row * w + col : null
    return { k, r, s, row, col, inside, address, value: address === null ? 0 : image[address] }
  })
}

/** 展开的矩阵 A：H · W 行、9 列，第 m 行就是第 m 个输出像素的窗口。 */
export function im2col(image: readonly number[] = IMAGE, h = H, w = W): number[][] {
  return Array.from({ length: h * w }, (_, m) => windowOf(m, image, h, w).map((tap) => tap.value))
}

/** 第 i 个像素在 A 里被抄了几次：它落在几个输出像素的窗口里。 */
export function copiesOf(pixel: number, h = H, w = W): number {
  let copies = 0
  for (let m = 0; m < h * w; m++) {
    copies += windowOf(m, IMAGE, h, w).filter((tap) => tap.address === pixel).length
  }
  return copies
}

/** 整个 A：一共几个数，其中补的 0 有几个。 */
export function im2colCounts(h = H, w = W): { cells: number; zeros: number; pixels: number } {
  const taps = Array.from({ length: h * w }, (_, m) => windowOf(m, IMAGE, h, w)).flat()
  return { cells: taps.length, zeros: taps.filter((tap) => !tap.inside).length, pixels: h * w }
}

/** 实验室 Notebook 的数据（同 notebooks/src/dungeon/implicit-gemm-conv.md）：NHWC，FP16。 */
export const NOTEBOOK = { N: 64, H: 56, W: 56, C: 64, K: 64 } as const
export const ELEMENT_BYTES = 2

/** 按矩阵乘看：M = N · H · W 个输出像素，N = K 个输出通道，求和 9C 个数。 */
export function gemmShape(nb = NOTEBOOK): { M: number; N: number; K: number } {
  return { M: nb.N * nb.H * nb.W, N: nb.K, K: 9 * nb.C }
}

/** 浮点运算次数：M × N × K 次乘加，每次 2 个（同 Notebook 的 flops）。 */
export function flopsOf(nb = NOTEBOOK): number {
  const { M, N, K } = gemmShape(nb)
  return 2 * M * N * K
}

/** 各个张量多少字节：x、w、y，和展开出来的 A（M × 9C）。 */
export function bytesOf(nb = NOTEBOOK): { x: number; w: number; y: number; a: number } {
  const { M, N, K } = gemmShape(nb)
  return { x: M * nb.C * ELEMENT_BYTES, w: N * K * ELEMENT_BYTES, y: M * N * ELEMENT_BYTES, a: M * K * ELEMENT_BYTES }
}

// ── 实测：这道题的参考记录 ──────────────────────────────────────────────────

/**
 * 这道题在参考机器上的参考记录（实验档案馆，两条路线各一条）。耗时原样几位就几位。
 * - trace：动手「展开要多搬多少」的 hg.trace。torch 是 F.conv2d（xc、wc 是 permute 出来的 channels_last），im2col 是先展开
 *   再乘；busy 是记下的这一遍 GPU 忙了多久。rows 是 kernel 表，顺序同打印的，每行照原文：哪个算子启动的、kernel（hg.trace
 *   去掉了模板参数，太长的截断成「…」）、耗时 µs、占这一行 GPU 时间。kernel 表只是记下的其中一遍（从开始到算完排在
 *   中间的那一遍），F.conv2d 那一遍比同一个单元里 hg.compare 的中位数（compare）长，正文只拿它看每个 kernel 占多少。
 * - board：挑战「和 F.conv2d、先展开再乘比」那张表（交成绩用的，中位数 ms）。mine 是参考解，题解的写法：HIP 一组 4 个 wave
 *   算 64 × 64（block 128）；Triton BM = 128、BN = 64、BK = 32、4 个 wave、num_stages = 2。
 * 照第三级提示改对 TODO 的那一轮是 R-08 在参考机器上验证星级时跑的，没有存进档案馆（HIP 版 ★☆☆，Triton 版 ★★★），
 * 正文只写星级。
 */
export const HERE = {
  hip: {
    entry: 'dungeon-implicit-gemm-conv/hip-rx-9070-xt-2026-12-23',
    trace: {
      torch: {
        busy: '367.0 µs',
        rows: [
          { op: 'aten::conv2d', kernel: 'elementwise_kernel_manual_unroll', us: '219.9', share: '59.9%' },
          { op: 'aten::conv2d', kernel: 'elementwise_kernel_manual_unroll', us: '4.1', share: '1.1%' },
          { op: 'aten::conv2d', kernel: 'miopenSp3AsmConvFury_v4_6_0_gfx12_1536v…', us: '143.0', share: '39.0%' },
        ],
      },
      im2col: {
        busy: '1.719 ms',
        rows: [
          { op: 'aten::pad', kernel: 'vectorized_elementwise_kernel', us: '14.1', share: '0.8%' },
          { op: 'aten::pad', kernel: 'elementwise_kernel_manual_unroll', us: '87.8', share: '5.1%' },
          { op: 'aten::reshape', kernel: 'elementwise_kernel_manual_unroll', us: '1165.6', share: '67.8%' },
          { op: 'aten::matmul', kernel: 'Cijk_Alik_Bljk_HHS_BH_Bias_SHB_HA_S_SAB…', us: '451.3', share: '26.3%' },
        ],
      },
    },
    compare: { torch: 0.3196, im2col: 1.517 },
    board: { torch: 0.316, im2col: 1.513, mine: 0.3488 },
  },
  triton: {
    entry: 'dungeon-implicit-gemm-conv/triton-rx-9070-xt-2026-12-23',
    trace: {
      torch: {
        busy: '689.0 µs',
        rows: [
          { op: 'aten::conv2d', kernel: 'elementwise_kernel_manual_unroll', us: '544.9', share: '79.1%' },
          { op: 'aten::conv2d', kernel: 'elementwise_kernel_manual_unroll', us: '4.0', share: '0.6%' },
          { op: 'aten::conv2d', kernel: 'miopenSp3AsmConvFury_v4_6_0_gfx12_1536v…', us: '140.1', share: '20.3%' },
        ],
      },
      im2col: {
        busy: '1.717 ms',
        rows: [
          { op: 'aten::pad', kernel: 'vectorized_elementwise_kernel', us: '14.1', share: '0.8%' },
          { op: 'aten::pad', kernel: 'elementwise_kernel_manual_unroll', us: '88.6', share: '5.2%' },
          { op: 'aten::reshape', kernel: 'elementwise_kernel_manual_unroll', us: '1165.7', share: '67.9%' },
          { op: 'aten::matmul', kernel: 'Cijk_Alik_Bljk_HHS_BH_Bias_SHB_HA_S_SAB…', us: '449.1', share: '26.1%' },
        ],
      },
    },
    compare: { torch: 0.3188, im2col: 1.514 },
    board: { torch: 0.3157, im2col: 1.506, mine: 0.1418 },
  },
} as const

/** 速度是基线的几倍：基线的耗时 ÷ 这一行的耗时，两位小数（同 hg.compare 的「相对 …」那一列）。 */
export function speedText(base: number, ms: number): string {
  return (base / ms).toFixed(2)
}

/**
 * 3-7 探索一的立体图（scenes/TileCube.vue）：一组一圈要做的乘加画成一个方块，它落在 A、B 上的影子是这一圈要读的数，落在 C 上的
 * 影子是正在算的那一块。这里算每一样画在哪、有几个数，都是纯函数，单测在 scripts/tests/trial-gemm-cube.test.mjs。
 *
 * 画面是从屋子里往墙角看：A（行 × K）是左墙，C（行 × 列）是右墙，B（K × 列）是地面。i 往下，j 从墙角往右前，k 从左前往墙角。
 * 等轴测投影，三个方向的比例一样，所以方块和影子的大小可以直接比；只画 M、N、K 各 WINDOW 个数的一小块。
 */

/** 每个方向画几个数。 */
export const WINDOW = 192
/** K 一圈走几个：同 Notebook 动手第一段的两条路线。图上的细格也是这么大。 */
export const BK = 16
/** 画出来的 K 要走几圈。 */
export const ROUNDS = WINDOW / BK

/** 方块占 C 的第 i0 到 i1 行、第 j0 到 j1 列，K 的第 k0 到 k1 个（不含 i1、j1、k1）。 */
export interface Box {
  i0: number
  i1: number
  j0: number
  j1: number
  k0: number
  k1: number
}

type Point = readonly [i: number, j: number, k: number]

const COS30 = Math.sqrt(3) / 2
/** 四周留给描边的空。 */
const PAD = 1
export const VIEW = { width: 2 * (WINDOW * COS30 + PAD), height: 2 * (WINDOW + PAD) }

/** 投影到画面：墙角（i = WINDOW、j = 0、k = WINDOW）在正中间。 */
export function project([i, j, k]: Point): [x: number, y: number] {
  const front = WINDOW - k
  return [VIEW.width / 2 + (j - front) * COS30, VIEW.height / 2 + i - WINDOW + (j + front) / 2]
}

const at = (p: Point) => project(p).map((v) => Number(v.toFixed(2))).join(' ')
const shape = (...points: Point[]) => `M${points.map(at).join('L')}Z`
const line = (from: Point, to: Point) => `M${at(from)}L${at(to)}`

/** from 和 to 之间（不含两头）BK 的倍数：把每一面切成 16 个数一格。 */
function cutsBetween(from: number, to: number): number[] {
  const list: number[] = []
  for (let v = (Math.floor(from / BK) + 1) * BK; v < to; v += BK) list.push(v)
  return list
}

/** 三个方向的长方形，和它里面的格线：A 面（行 × K）、B 面（K × 列）、C 面（行 × 列），最后一个参数是这一面离墙多远。 */
const faceA = (i0: number, i1: number, k0: number, k1: number, j = 0) => shape([i0, j, k0], [i0, j, k1], [i1, j, k1], [i1, j, k0])
const faceB = (k0: number, k1: number, j0: number, j1: number, i = WINDOW) => shape([i, j0, k0], [i, j0, k1], [i, j1, k1], [i, j1, k0])
const faceC = (i0: number, i1: number, j0: number, j1: number, k = WINDOW) => shape([i0, j0, k], [i0, j1, k], [i1, j1, k], [i1, j0, k])
const gridA = (i0: number, i1: number, k0: number, k1: number, j = 0) => [
  ...cutsBetween(i0, i1).map((i) => line([i, j, k0], [i, j, k1])), ...cutsBetween(k0, k1).map((k) => line([i0, j, k], [i1, j, k])),
].join('')
const gridB = (k0: number, k1: number, j0: number, j1: number, i = WINDOW) => [
  ...cutsBetween(k0, k1).map((k) => line([i, j0, k], [i, j1, k])), ...cutsBetween(j0, j1).map((j) => line([i, j, k0], [i, j, k1])),
].join('')
const gridC = (i0: number, i1: number, j0: number, j1: number, k = WINDOW) => [
  ...cutsBetween(i0, i1).map((i) => line([i, j0, k], [i, j1, k])), ...cutsBetween(j0, j1).map((j) => line([i0, j, k], [i1, j, k])),
].join('')

/** 屋子：两面墙、地面和上面的细格，不随旋钮变；k 是地面右前那条边外面的箭头，指着 K 的方向。 */
export const ROOM = {
  a: faceA(0, WINDOW, 0, WINDOW),
  b: faceB(0, WINDOW, 0, WINDOW),
  c: faceC(0, WINDOW, 0, WINDOW),
  grid: gridA(0, WINDOW, 0, WINDOW) + gridB(0, WINDOW, 0, WINDOW) + gridC(0, WINDOW, 0, WINDOW),
  k: line([WINDOW, WINDOW + 10, 20], [WINDOW, WINDOW + 10, 52]) + line([WINDOW, WINDOW + 10, 52], [WINDOW, WINDOW + 10 - 5, 47])
    + line([WINDOW, WINDOW + 10, 52], [WINDOW, WINDOW + 10 + 5, 47]),
}

/**
 * 画 C 的哪一块：上边从第 0 或第 64 行起，左边从第 64 列起（画的这一小块不是从矩阵的第 0 列开始的，所以 128 × 128 的块也对得齐）。
 * 离左墙、离地面至少 64 个数，影子不会被方块挡住。
 */
const ROW = 64
const COL = 64
/** 1 × 1 的块按比例不到 1 个像素，画粗一点才看得见。 */
export const THIN = 4

/** 块是 b × b 时，第 round 圈的方块。 */
export function boxOf(b: number, round: number): Box {
  const i0 = Math.floor(ROW / b) * b
  const size = Math.max(b, THIN)
  return { i0, i1: i0 + size, j0: COL, j1: COL + size, k0: round * BK, k1: (round + 1) * BK }
}

/** 从 from 走到 to 的中间状态（t 从 0 到 1）。 */
export function mixBox(from: Box, to: Box, t: number): Box {
  const mix = (key: keyof Box) => from[key] + (to[key] - from[key]) * t
  return { i0: mix('i0'), i1: mix('i1'), j0: mix('j0'), j1: mix('j1'), k0: mix('k0'), k1: mix('k1') }
}

/** 方块、影子和连线的路径。 */
export function drawBox({ i0, i1, j0, j1, k0, k1 }: Box) {
  return {
    // 走完整个 K 一共要读的 A 的几行、B 的几列，和已经读过的那一段
    bandA: faceA(i0, i1, 0, WINDOW),
    bandB: faceB(0, WINDOW, j0, j1),
    doneA: faceA(i0, i1, 0, k0),
    doneB: faceB(0, k0, j0, j1),
    // 影子
    a: faceA(i0, i1, k0, k1),
    b: faceB(k0, k1, j0, j1),
    c: faceC(i0, i1, j0, j1),
    shadeGrid: gridA(i0, i1, k0, k1) + gridB(k0, k1, j0, j1) + gridC(i0, i1, j0, j1),
    // 方块看得见的三面：朝上的和 B 平行，朝左前的和 C 平行，朝右前的和 A 平行
    top: faceB(k0, k1, j0, j1, i0),
    front: faceC(i0, i1, j0, j1, k0),
    side: faceA(i0, i1, k0, k1, j1),
    boxGrid: gridB(k0, k1, j0, j1, i0) + gridC(i0, i1, j0, j1, k0) + gridA(i0, i1, k0, k1, j1),
    // 方块到影子的连线：每个影子画最外面的两条
    rays: [
      line([i0, j0, k1], [i0, 0, k1]), line([i1, j0, k0], [i1, 0, k0]),
      line([i1, j0, k0], [WINDOW, j0, k0]), line([i1, j1, k1], [WINDOW, j1, k1]),
      line([i0, j0, k1], [i0, j0, WINDOW]), line([i1, j1, k1], [i1, j1, WINDOW]),
    ].join(''),
  }
}

/** 一圈：读 A 的 BM × BK 个数、B 的 BK × BN 个数，做 BM × BN × BK 次乘加，加到 C 的 BM × BN 个数上（BM = BN = b）。 */
export function roundOf(b: number) {
  return { a: b * BK, b: BK * b, c: b * b, macs: b * b * BK }
}

/**
 * 首页「GPU 图谱」：滚到哪里，镜头就走到哪里。这里只有计算，画图在 atlas.ts。
 *
 * 一共六层。位置 x 是整数时停在那一层，小数是在两层之间的路上：
 * 0 整卡 → 1 拆开 → 2 电路板（这两段是逐帧渲染的）→ 3 封装 → 4 芯片 → 5 一个 WGP（这三段是对着芯片一直推近）。
 */
export const LAYERS = 6

/** 每一层停多久、两层之间走多久，单位是一屏的高度。 */
const HOLD = [0.05, 0.14, 0.14, 0.12, 0.22, 0.16]
const MOVE = [0.48, 0.48, 0.48, 0.32, 0.48]

/** 从第一层滚到最后一层一共几屏；这一节的高度是它再加一屏。 */
export const LENGTH = [...HOLD, ...MOVE].reduce((a, b) => a + b, 0)

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v))
export const smooth = (a: number, b: number, v: number) => {
  const t = clamp((v - a) / (b - a))
  return t * t * (3 - 2 * t)
}

/** 滚了 d 屏时走到哪里。 */
export function layerAt(d: number): number {
  for (let i = 0; i < LAYERS - 1; i++) {
    if (d <= HOLD[i]) return i
    d -= HOLD[i]
    if (d < MOVE[i]) return i + d / MOVE[i]
    d -= MOVE[i]
  }
  return LAYERS - 1
}

/** 第 i 层停住的那一段的正中，是滚了几屏；点导航时滚到这里。第一层和最后一层取靠外的一头。 */
export function stopAt(i: number): number {
  let d = 0
  for (let k = 0; k < i; k++) d += HOLD[k] + MOVE[k]
  return i === 0 ? 0 : i === LAYERS - 1 ? LENGTH : d + HOLD[i] / 2
}

export type Point = readonly [number, number]

/** 看像平面里的哪一块：中心和宽度都以整幅画面的宽为 1，y 朝上。 */
export interface View {
  size: number
  at: Point
}

/** 从电路板推到一个 WGP 时，三层各看多宽一块。和 scripts/gpu-card/card.py 的 SIZES 一致。 */
export const SIZE = { board: 1, chip: 0.19, die: 0.115, unit: 0.0225 }

/** 看 size 宽的一块时，画面中心在哪里（同 card.py 的 center）。先移到芯片正中，再从芯片正中移到那个 WGP。 */
export function centerAt(size: number, chip: Point, unit: Point): Point {
  if (size >= SIZE.chip) {
    const k = (1 - size) / (1 - SIZE.chip)
    return [chip[0] * k, chip[1] * k]
  }
  if (size >= SIZE.die) return chip
  const k = (size - SIZE.unit) / (SIZE.die - SIZE.unit)
  return [unit[0] + (chip[0] - unit[0]) * k, unit[1] + (chip[1] - unit[1]) * k]
}

/** 位置 x 时看哪一块。放大倍数按比例变，推近的速度看起来才均匀。 */
export function viewAt(x: number, chip: Point, unit: Point): View {
  const stops = [SIZE.board, SIZE.chip, SIZE.die, SIZE.unit]
  const t = clamp(x - 2, 0, 3)
  const i = Math.min(2, Math.floor(t))
  const size = stops[i] * (stops[i + 1] / stops[i]) ** smooth(0, 1, t - i)
  return { size, at: centerAt(size, chip, unit) }
}

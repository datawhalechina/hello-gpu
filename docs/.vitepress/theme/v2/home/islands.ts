/**
 * 三个区域的 3D 浮岛，和首屏的「线程之海」同一套方块、同一只小核。首页的区域一栏和世界地图的区域标题用。
 *
 * - 新手村：青色的草坡，一条亮着的石阶从岛边走到小核脚下；
 * - 铸造城：熔炉和烟囱，铁水从炉口流到岛边，小核戴着安全帽；
 * - 试炼场：一层层往上的台阶，光绕着台阶往上爬，小核戴着护目镜站在最高处。
 *
 * 一页可能有好几座岛，浏览器能开的 WebGL 画面有限，所以全站共用一个看不见的 WebGL 画布，画完再拷到各自的 <canvas> 里。
 * 只画看得见的岛；减弱动效时每座岛只画一张静止的图。
 */
import { cellCenter, createEngine, EMPTY, hex, mixLook, normalize, type Camera, type Engine, type Field, type Look, type Prop, type Rgb, type Robot, type Spot, type TileSet, type Vec3 } from './engine.ts'

export type ZoneId = 'novice' | 'forge' | 'trial'

const N = 12
const FIELD: Field = { cols: N, rows: N, group: [N, N], gap: 0, origin: [-N / 2, -N / 2] }
const SUN = normalize([-0.86, 0.8, 0.02])

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const ease = (t: number) => t * t * (3 - 2 * t)
const mix = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
/** 每格一个固定的随机数，岛的样子每次都一样。 */
const dice = (c: number, r: number, k = 0) => {
  const v = Math.sin(c * 127.1 + r * 311.7 + k * 74.7) * 43758.5453
  return v - Math.floor(v)
}
/** 岛的轮廓：圆角方形，边上缺几块。 */
const outside = (c: number, r: number) => {
  const x = Math.abs(c - (N - 1) / 2)
  const z = Math.abs(r - (N - 1) / 2)
  const d = Math.max(x, z) + Math.min(x, z) * 0.42
  return d > 7.1 || (d > 6.5 && dice(c, r, 9) > 0.62)
}

interface Cell {
  high: number
  color: Rgb
  /** 亮着的格子：在这条光路上排第几（0–1）；不亮是 -1。 */
  order: number
}

interface Plan {
  cell(c: number, r: number): Cell
  /** 小核站在哪一格、朝哪边、戴什么。 */
  stand: [number, number]
  outfit: Robot['outfit']
  scale: number
  /** 光的颜色，和一圈要几秒。 */
  light: [Rgb, Rgb]
  period: number
  spots(t: number, look: Look): Spot[]
  /** 岛上的小道具；h 是某一格这会儿多高。 */
  props(t: number, h: (c: number, r: number) => Vec3): Prop[]
}

const c3 = (list: string[]) => list.map(hex)
const MEADOW = c3(['#D6F7EF', '#B9F1E4', '#99EBDA', '#7FE3D0'])
const TREE = c3(['#5EDCC8', '#22B8A4', '#0F9C8A'])
const IRON = c3(['#F6E9DC', '#EFDCCB', '#E8D0BB'])
const BRICK = c3(['#D98E5F', '#C97A4B', '#B96A3E'])
const STONE = c3(['#ECE7FD', '#DDD4FB', '#C9BBF7', '#B3A0F2', '#9C85EC'])

const PLANS: Record<ZoneId, Plan> = {
  novice: {
    cell(c, r) {
      // 草坡往远处慢慢抬高；石阶从近处的边上弯到小核脚下。
      const path: [number, number][] = [[2, 0], [2, 1], [3, 1], [3, 2], [3, 3], [4, 3], [4, 4], [5, 4], [5, 5]]
      const order = path.findIndex(([a, b]) => a === c && b === r)
      const rise = Math.max(0, (c + r - 9) * 0.13)
      const level = Math.round((rise + dice(c, r) * 0.16) * 6) / 6
      if (order >= 0) return { high: 0.12 + order * 0.05, color: hex('#F2FFFC'), order: order / path.length }
      return { high: level, color: MEADOW[Math.min(3, Math.floor(dice(c, r, 2) * 2 + rise * 1.6))], order: -1 }
    },
    stand: [6, 6],
    outfit: 'default',
    scale: 1.5,
    light: [hex('#2DD4BF'), hex('#5EEAD4')],
    period: 3.6,
    spots: () => [],
    props: (t, h) => [[8, 3, 1], [9, 5, 0.72], [1, 6, 0.86], [2, 8, 1.2], [6, 10, 1.05], [10, 8, 1.15], [4, 9, 0.7], [9, 1, 0.6]].flatMap(([c, r, k], i) => {
      // 树：细树干顶着一大一小两块圆角方块，风一吹轻轻晃。
      const [x, y, z] = h(c, r)
      const sway = Math.sin(t * 1.3 + i * 1.9) * 0.05 * k
      return [
        { at: [x, y + 0.5 * k, z], half: [0.13 * k, 0.6 * k, 0.13 * k], round: 0.1 * k, color: hex('#9A7B62') },
        { at: [x + sway, y + 1.5 * k, z], half: [0.82 * k, 0.72 * k, 0.82 * k], round: 0.36 * k, color: TREE[0], low: TREE[1], yaw: 0.2 * i },
        { at: [x + sway * 2, y + 2.45 * k, z], half: [0.52 * k, 0.46 * k, 0.52 * k], round: 0.26 * k, color: TREE[0], low: TREE[2], yaw: 0.5 + 0.2 * i },
      ] as Prop[]
    }),
  },
  forge: {
    cell(c, r) {
      // 炉子占右后方，铁水从炉口出来，拐个弯流到左前方的岛边。
      const flow: [number, number][] = [[7, 6], [7, 5], [7, 4], [6, 4], [5, 4], [4, 4], [4, 3], [4, 2], [4, 1], [4, 0]]
      const order = flow.findIndex(([a, b]) => a === c && b === r)
      if (order >= 0) return { high: order === 0 ? 0.9 : 0.05, color: BRICK[2], order: order / flow.length }
      const inOven = c >= 6 && c <= 9 && r >= 6 && r <= 9
      if (inOven) {
        const chimney = c >= 8 && r >= 8
        return { high: chimney ? 4.9 : 2.7 - (c === 6 ? 0.5 : 0), color: BRICK[Math.floor(dice(c, r) * 3)], order: -1 }
      }
      const bank = flow.some(([a, b]) => Math.abs(a - c) + Math.abs(b - r) === 1)
      return { high: bank ? 0.42 : 0.14 + (dice(c, r) > 0.8 ? 0.14 : 0), color: bank ? hex('#9AA4B6') : IRON[Math.floor(dice(c, r, 2) * 3)], order: -1 }
    },
    stand: [1, 4],
    outfit: 'helmet',
    scale: 1.4,
    light: [hex('#F97316'), hex('#FDBA74')],
    period: 3,
    spots(t, look) {
      // 炉口的火光和烟囱冒的热气。
      const [x, z] = cellCenter(FIELD, 8, 8)
      const list: Spot[] = [{ at: [1.5, 1.5, -0.2], size: [2.8, 2.4], color: hex('#FB923C'), power: (0.34 + 0.05 * Math.sin(t * 5)) * (0.7 + 0.5 * look.dark) }]
      for (let i = 0; i < 4; i++) {
        const k = (t * 0.28 + i / 4) % 1
        list.push({ at: [x + 0.5 + Math.sin(t * 0.7 + i * 2) * 0.3 * k, 5.5 + k * 2.1, z + 0.5], size: [0.8 + k * 0.7, 0.7 + k * 0.5], color: mix(hex('#FB923C'), look.dark > 0.5 ? hex('#64748B') : hex('#CBD5E1'), k), power: Math.sin(k * Math.PI) * 0.34 })
      }
      return list
    },
    props(t, h) {
      const [mx, , mz] = h(7, 6)
      const list: Prop[] = [
        // 炉口。
        { at: [mx, 1.35, mz + 0.42], half: [0.8, 0.95, 0.2], round: 0.18, color: hex('#FED7AA'), low: hex('#F97316'), glow: true },
        // 烟囱口的一圈铁箍。
        { at: [h(8, 8)[0] + 0.5, h(8, 8)[1] - 0.1, h(8, 8)[2] + 0.5], half: [1.16, 0.24, 1.16], round: 0.14, color: hex('#8A94A8'), low: hex('#66718A'), gloss: 0.8 },
        { at: [h(8, 8)[0] + 0.5, h(8, 8)[1] + 0.12, h(8, 8)[2] + 0.5], half: [0.72, 0.06, 0.72], round: 0.05, color: hex('#FDBA74'), low: hex('#F97316'), glow: true },
      ]
      // 码好的铁锭：最上面一层刚出炉，还亮着。
      const [ix, iy, iz] = h(9, 2)
      for (const [dx, dy, dz] of [[0, 0, -0.55], [0, 0, 0.55], [0, 0.62, 0]]) {
        list.push({ at: [ix + dx, iy + 0.32 + dy, iz + dz], half: [1.05, 0.3, 0.46], round: 0.12, color: hex(dy ? '#FDBA74' : '#B8C1D1'), low: hex(dy ? '#F97316' : '#8A94A8'), glow: dy > 0, gloss: 0.9 })
      }
      // 铁砧。
      const [ax, ay, az] = h(2, 8)
      list.push({ at: [ax, ay + 0.3, az], half: [0.5, 0.36, 0.42], round: 0.1, color: hex('#7C879C'), low: hex('#59647A'), gloss: 0.8 })
      list.push({ at: [ax, ay + 0.86, az], half: [1, 0.28, 0.5], round: 0.14, color: hex('#A7B1C3'), low: hex('#7C879C'), gloss: 0.9 })
      return list
    },
  },
  trial: {
    cell(c, r) {
      // 一圈比一圈高的台阶，正面一条亮着的石阶直通塔顶。
      const ring = Math.max(Math.abs(c - 6), Math.abs(r - 6))
      const level = clamp(5 - ring, 0, 4)
      const high = [0.1, 0.75, 1.7, 2.85, 4.1][level]
      if ((c === 5 || c === 6) && r <= 4) return { high: high - 0.3 * Math.min(1, level), color: hex('#E4F9FD'), order: r / 5 }
      const crystal = [[1, 8], [10, 3], [2, 10], [10, 10]].findIndex(([a, b]) => a === c && b === r)
      if (crystal >= 0) return { high: 1.3 + dice(c, r) * 1.4, color: hex('#22D3EE'), order: 0.25 * crystal }
      return { high: high + (level === 0 ? dice(c, r) * 0.16 : 0), color: STONE[level], order: -1 }
    },
    stand: [6, 6],
    outfit: 'visor',
    scale: 1.36,
    light: [hex('#22D3EE'), hex('#A78BFA')],
    period: 4.4,
    spots: (t, look) => [
      { at: [0.5, 6.4, 0.5], size: [2.6, 3.8], color: mix(hex('#A78BFA'), hex('#22D3EE'), 0.5 + 0.5 * Math.sin(t * 0.8)), power: 0.16 + 0.18 * look.dark },
    ],
    // 绕着塔慢慢转的方块。
    props: (t) => [0, 1, 2, 3, 4].map((i) => {
      const a = t * 0.32 + (i * Math.PI * 2) / 5
      const size = [0.42, 0.3, 0.5, 0.26, 0.36][i]
      return { at: [Math.cos(a) * 6.3, 4.4 + Math.sin(t * 0.9 + i * 1.7) * 0.5 + (i % 2) * 0.9, Math.sin(a) * 6.3], half: [size, size, size], round: size * 0.3, color: hex(i % 2 ? '#C4B5FD' : '#67E8F9'), low: hex(i % 2 ? '#8B5CF6' : '#22D3EE'), glow: true, yaw: t * 0.8 + i, tilt: 0.6 } as Prop
    }),
  },
}

interface Island {
  zone: ZoneId
  canvas: HTMLCanvasElement
  context: CanvasRenderingContext2D
  look: Look
  before: Look
  after: Look
  fade: number
  set: TileSet
  cells: (Cell | null)[]
  high: Float32Array
  speed: Float32Array
  visible: boolean
  /** 鼠标在岛上：转过去看它，光走得快一点。 */
  hover: number
  want: { x: number; y: number } | null
  aim: { x: number; y: number }
  /** 从 0 走到 1：方块从下面升上来。 */
  born: number
  clock: number
  phase: number
  hop: number
  still: boolean
  dirty: boolean
}

export interface IslandHandle {
  setLook(look: Look): void
  /** 鼠标在岛上的位置，-1 到 1；离开时传 null。 */
  point(at: { x: number; y: number } | null): void
  setVisible(on: boolean): void
  setStill(on: boolean): void
  destroy(): void
}

let engine: Engine | null = null
let screen: HTMLCanvasElement | null = null
let frame = 0
let last = 0
let closing = 0
const islands = new Set<Island>()

function open(): Engine | null {
  clearTimeout(closing)
  if (!engine) {
    screen = document.createElement('canvas')
    // 浏览器中途收回显卡资源：不再画，各座岛停在最后一张图上；以后新来的岛重新开一个。
    engine = createEngine(screen, true, () => {
      islands.clear()
      engine = null
      screen = null
    })
  }
  return engine
}

/** 把一座岛接进来；开不了 WebGL 时返回 null，页面换成插画。 */
export function addIsland(canvas: HTMLCanvasElement, zone: ZoneId, look: Look): IslandHandle | null {
  const gl = open()
  const context = canvas.getContext('2d')
  if (!gl || !context) return null
  const plan = PLANS[zone]
  const cells = Array.from({ length: N * N }, (_, k) => {
    const c = k % N
    const r = Math.floor(k / N)
    return outside(c, r) ? null : plan.cell(c, r)
  })
  const set = gl.tiles(FIELD, N, (c, r) => {
    const cell = cells[r * N + c]
    if (!cell) return null
    // 岛的底：中间深、边上浅，长短不一。
    const x = Math.abs(c - (N - 1) / 2)
    const z = Math.abs(r - (N - 1) / 2)
    return { color: cell.color, depth: 0.8 + Math.max(0, 6.4 - Math.hypot(x, z)) * 1.12 + dice(c, r, 7) * 1.1 }
  })
  const island: Island = {
    zone, canvas, context, look, before: look, after: look, fade: 1, set, cells,
    high: new Float32Array(N * N).fill(-1.2), speed: new Float32Array(N * N),
    visible: false, hover: 0, want: null, aim: { x: 0, y: 0 }, born: 0, clock: 0, phase: 0, hop: -10, still: false, dirty: true,
  }
  islands.add(island)
  return {
    setLook(next) {
      island.before = island.look
      island.after = next
      island.fade = island.still || !island.visible ? 1 : 0
      if (island.fade === 1) island.look = next
      island.dirty = true
      wake()
    },
    point(at) {
      if (at && !island.want) island.hop = island.clock + 0.1
      island.want = at
    },
    setVisible(on) {
      island.visible = on
      wake()
    },
    setStill(on) {
      island.still = on
      island.dirty = true
      wake()
    },
    destroy() {
      if (!islands.delete(island)) return
      engine?.free(island.set)
      if (islands.size) return
      cancelAnimationFrame(frame)
      frame = 0
      // 换页时马上又会有新的岛，等一会儿再关。
      closing = window.setTimeout(() => {
        if (islands.size) return
        engine?.destroy()
        engine = null
        screen = null
      }, 1500)
    },
  }
}

function wake() {
  if (frame || ![...islands].some(active)) return
  last = performance.now()
  frame = requestAnimationFrame(tick)
}
const active = (i: Island) => i.visible && (!i.still || i.dirty)

function step(island: Island, dt: number) {
  const plan = PLANS[island.zone]
  const { state } = island.set
  island.clock += dt
  if (island.fade < 1) {
    island.fade = Math.min(1, island.fade + dt / 0.35)
    island.look = mixLook(island.before, island.after, ease(island.fade))
  }
  island.born = Math.min(1, island.born + dt / 1.5)
  island.hover += ((island.want ? 1 : 0) - island.hover) * Math.min(1, dt * 5)
  island.phase += (dt * (1 + island.hover * 0.9)) / plan.period
  const goal = island.want ?? { x: 0, y: 0 }
  island.aim.x += (goal.x - island.aim.x) * Math.min(1, dt * 4)
  island.aim.y += (goal.y - island.aim.y) * Math.min(1, dt * 4)
  island.cells.forEach((cell, k) => {
    if (!cell) {
      state[k * 4 + 3] = EMPTY
      return
    }
    const c = k % N
    const r = Math.floor(k / N)
    // 出场：从中间往外一圈圈升上来。
    const delay = (Math.hypot(c - 5.5, r - 5.5) / 9) * 0.55
    const up = ease(clamp((island.born - delay) / 0.4, 0, 1))
    let light = 0
    if (cell.order >= 0) {
      const p = (((island.phase - cell.order) % 1) + 1) % 1
      light = (0.62 + 0.38 * Math.exp(-p * 4.2)) * clamp(up * 2 - 1, 0, 1)
    }
    const want = -1.2 + (cell.high + 1.2) * up + light * 0.1
    island.speed[k] += ((want - island.high[k]) * 170 - island.speed[k] * 20) * dt
    island.high[k] += island.speed[k] * dt
    const tone = mix(plan.light[0], plan.light[1], light * light)
    state[k * 4] = tone[0] * light
    state[k * 4 + 1] = tone[1] * light
    state[k * 4 + 2] = tone[2] * light
    state[k * 4 + 3] = island.high[k]
  })
}

function paint(island: Island) {
  const { canvas, context, look, clock } = island
  const plan = PLANS[island.zone]
  const ratio = Math.min(2, window.devicePixelRatio || 1)
  const w = Math.round(canvas.clientWidth * ratio)
  const h = Math.round(canvas.clientHeight * ratio)
  if (!w || !h || !engine?.begin(w, h) || !screen) return
  const yaw = Math.PI / 4 + island.aim.x * 0.22 + Math.sin(clock * 0.45) * 0.035
  const pitch = 0.5 - island.aim.y * 0.07
  const far = 46
  const float = Math.sin(clock * 0.9) * 0.14 + island.hover * 0.5
  const target: Vec3 = [0, 0.7 - float, 0]
  const camera: Camera = {
    eye: [target[0] + Math.sin(yaw) * Math.cos(pitch) * far * -1, target[1] + Math.sin(pitch) * far, target[2] - Math.cos(yaw) * Math.cos(pitch) * far],
    target,
    // 岛要整个放得下：窄画布按宽度算。
    fov: 2 * Math.atan(Math.max(7.6, (8.7 * h) / w) / far),
  }
  const [sx, sz] = cellCenter(FIELD, ...plan.stand)
  const k = plan.stand[1] * N + plan.stand[0]
  const t = clock - island.hop
  const air = t > 0 && t < 0.6 ? Math.sin((t / 0.6) * Math.PI) : 0
  const land = t >= 0.6 && t < 0.9 ? Math.sin(((t - 0.6) / 0.3) * Math.PI) : 0
  const blink = (clock + plan.period) % 4.9
  const show = ease(clamp((island.born - 0.55) / 0.35, 0, 1))
  const robot: Robot = {
    at: [sx, island.high[k] + air * 0.9 + (1 - show) * 1.6, sz],
    scale: plan.scale * Math.max(0.001, show),
    yaw: yaw - island.aim.x * 0.4 + 0.14,
    lean: 0,
    look: [clamp(island.aim.x, -1, 1), clamp(-island.aim.y, -1, 1)],
    open: blink < 0.16 ? Math.abs(Math.cos((blink / 0.16) * Math.PI)) : 1,
    smile: 0.2 + island.hover * 0.6,
    squash: land * 0.12 - air * 0.05 + Math.sin(clock * 1.7 + plan.period) * 0.008,
    outfit: plan.outfit,
  }
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  const height = (c: number, r: number): Vec3 => {
    const [x, z] = cellCenter(FIELD, c, r)
    return [x, island.high[r * N + c], z]
  }
  // 道具和小核一起出场：从地面下长出来。
  const props = show > 0.001 ? plan.props(clock, height).map((o) => ({ ...o, at: [o.at[0], o.at[1] - (1 - show) * 2, o.at[2]] as Vec3, half: o.half.map((v) => v * show) as Vec3, round: o.round * show })) : []
  engine.draw({
    camera, view: [0, 0, w, h], tiles: island.set, look, time: clock, horizon: null, fog: [900, 1000], sun: SUN, shadowSteps: 16,
    box: [0.47, 0.075, 0.6],
    blob: [sx, sz, 1.5 * plan.scale, 0.75 * show * (1 - air * 0.4)],
    robots: [robot],
    props,
    under: [{ at: [0, -8.6 + float * 0.5, 0], size: [6.6, 6.6], flat: true, color: mix([0.42, 0.48, 0.6], [0, 0, 0.02], look.dark), power: (0.3 + 0.3 * look.dark) * (1 - island.hover * 0.25) * show }],
    over: plan.spots(clock, look).map((s) => ({ ...s, power: s.power * show })),
  })
  context.clearRect(0, 0, w, h)
  context.drawImage(screen, 0, 0, w, h, 0, 0, w, h)
}

function tick(time: number) {
  frame = 0
  const dt = clamp((time - last) / 1000, 0.001, 0.034)
  last = time
  for (const island of islands) {
    if (!active(island)) continue
    if (island.still) {
      island.born = 1
      island.phase = 0.5
      for (let i = 0; i < 60; i++) step(island, 0.02)
      island.phase = 0.5
      island.clock = 0.4
      step(island, 0.001)
      island.dirty = false
    } else step(island, dt)
    paint(island)
  }
  if ([...islands].some(active)) frame = requestAnimationFrame(tick)
}

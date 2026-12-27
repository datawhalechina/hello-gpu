/**
 * 首屏的「线程之海」：一个方块是一个线程，8 × 4 = 32 个一组，正好是 RDNA 的一个 wave（wave32）。
 * 小核站在正中间派活：领到活的组一排排抬起来、亮起来，光从它脚下往天边推。
 *
 * 画面是可以停住的：still() 只画一张静止的图（减弱动效）；play() / pause() 由组件按「看不看得见」调。
 */
import { cellCenter, createEngine, mixLook, normalize, type Camera, type Engine, type Field, type Look, type Rgb, type Robot, type Spot, type TileSet, type Vec3, viewProjection } from './engine.ts'
import { createQuality } from './quality.ts'

/** 一组几列、几排。 */
export const WAVE_COLS = 8
export const WAVE_ROWS = 4

const GAP = 0.62
const DEEP = 10
const REST = 0.5
const STAGE_H = 1.25
/** 小核站在第几排的组上（从近往远数）。 */
const HOME_ROW = 2
const ROW_DELAY = 0.06
const SUN = normalize([-0.52, 0.74, 0.34])

export interface Sea {
  setLook(look: Look): void
  /**
   * room：留给画面的地方从哪到哪（占画布高度的比例，0 是最上面）——上面是标题和按钮，下面是图例。
   * 方块从 room[0] 下面开始，小核站在 room[1] 上面；地方不够高时镜头拉远一点。
   */
  resize(width: number, height: number, ratio: number, room: [number, number]): void
  /** 鼠标在画布上的位置（CSS 像素）；离开时传 null。 */
  point(at: { x: number; y: number } | null): void
  /** 页面往下滚了多少（占画布高度的比例）：镜头跟着抬高。 */
  scroll(at: number): void
  /** 从鼠标的位置或小核脚下派一批活。 */
  dispatch(at?: { x: number; y: number }): void
  play(): void
  pause(): void
  still(): void
  destroy(): void
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const ease = (t: number) => t * t * (3 - 2 * t)

/** lost：画到一半浏览器把显卡资源收回去了，之后这片海不能再用。 */
export function createSea(canvas: HTMLCanvasElement, look0: Look, lost: () => void): Sea | null {
  const engine: Engine | null = createEngine(canvas, false, () => {
    cancelAnimationFrame(frame)
    lost()
  })
  if (!engine) return null

  let look = look0
  let before = look0
  let after = look0
  let fade = 1
  let width = 0
  let height = 0
  let ratio = 1
  let shift = 0
  let zoom = 1
  let foot = 0.9
  let feet = 0.83
  let frame = 0
  let last = 0
  let clock = 0
  let down = 0
  const quality = createQuality()

  let field!: Field
  let set: TileSet | undefined
  let wide = 0
  /** 每格：中心 x、z，属于第几组，组里第几排。 */
  let cx!: Float32Array
  let cz!: Float32Array
  let groupOf!: Uint16Array
  let rowOf!: Uint8Array
  let high!: Float32Array
  let speed!: Float32Array
  let shine!: Float32Array
  /** 每组：几点开始干活、什么颜色、干多久；组的中心。 */
  let start!: Float32Array
  let hue!: Float32Array
  let gx!: Float32Array
  let gz!: Float32Array
  let homeGroup = 0
  let home: Vec3 = [0, 0, 0]

  function build(groups: number) {
    wide = groups
    const cols = groups * WAVE_COLS
    const rows = DEEP * WAVE_ROWS
    const w = groups * (WAVE_COLS + GAP) - GAP
    field = { cols, rows, group: [WAVE_COLS, WAVE_ROWS], gap: GAP, origin: [-w / 2, 0] }
    if (set) engine!.free(set)
    set = engine!.tiles(field, 5 * WAVE_ROWS)
    const n = cols * rows
    cx = new Float32Array(n)
    cz = new Float32Array(n)
    groupOf = new Uint16Array(n)
    rowOf = new Uint8Array(n)
    high = new Float32Array(n)
    speed = new Float32Array(n)
    shine = new Float32Array(n)
    const g = groups * DEEP
    start = new Float32Array(g).fill(-1e6)
    hue = new Float32Array(g * 3)
    gx = new Float32Array(g)
    gz = new Float32Array(g)
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const k = r * cols + c
        const [x, z] = cellCenter(field, c, r)
        cx[k] = x
        cz[k] = z
        groupOf[k] = Math.floor(r / WAVE_ROWS) * groups + Math.floor(c / WAVE_COLS)
        rowOf[k] = r % WAVE_ROWS
        gx[groupOf[k]] += x / (WAVE_COLS * WAVE_ROWS)
        gz[groupOf[k]] += z / (WAVE_COLS * WAVE_ROWS)
      }
    }
    homeGroup = HOME_ROW * groups + (groups - 1) / 2
    home = [gx[homeGroup], STAGE_H, gz[homeGroup]]
  }

  // ── 镜头 ──────────────────────────────────────────────────────────────

  const sway = { x: 0, y: 0 }
  const aim = { x: 0, y: 0 }
  const BACK = 34
  function camera(): Camera {
    const [H, look_, fov] = width < 720 ? [21, 5.5, 0.7] : [17.5, 3.5, 0.6]
    return {
      eye: [sway.x * 2.6, H - sway.y * 1.1 + down * 9, home[2] - BACK],
      target: [sway.x * 0.8, look_ - down * 5, home[2] + 20],
      fov: 2 * Math.atan(Math.tan(fov / 2) / zoom),
      shift,
    }
  }

  /** 正前方高 y、深 z 的一点落在画布的什么高度（0 最上面，1 最下面）。 */
  function level(y: number, z: number): number {
    const m = viewProjection(camera(), width / height)
    return 0.5 - (m[5] * y + m[9] * z + m[13]) / (m[7] * y + m[11] * z + m[15]) / 2
  }

  /** 按 room 定镜头拉多远、画面往下挪多少；能不动就不动。 */
  function frameTo(room: [number, number]) {
    const at = { x: sway.x, y: sway.y, down }
    sway.x = sway.y = down = shift = 0
    zoom = 1
    const far = level(REST, gz[gz.length - 1] + WAVE_ROWS / 2)
    const near = level(STAGE_H, home[2] - 1.5)
    const from = room[0] + 0.03
    const to = room[1] - 0.03
    zoom = clamp((to - from) / (near - far), 0.72, 1)
    const placed = (v: number) => 0.5 + (v - 0.5) * zoom
    const least = from - placed(far)
    const move = Math.max(least, Math.min(0, to - placed(near)))
    shift = -2 * move
    feet = placed(near) + move
    foot = room[1]
    sway.x = at.x
    sway.y = at.y
    down = at.down
  }

  /** 屏幕上一点对着地面的哪里。 */
  function ground(at: { x: number; y: number }): { x: number; z: number } | null {
    const cam = camera()
    const f = normalize([cam.target[0] - cam.eye[0], cam.target[1] - cam.eye[1], cam.target[2] - cam.eye[2]])
    const r = normalize([f[2], 0, -f[0]])
    const up: Vec3 = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]
    const t = Math.tan(cam.fov / 2)
    const nx = ((at.x / width) * 2 - 1) * t * (width / height)
    const ny = (1 - (at.y / height) * 2 - shift) * t
    const d: Vec3 = [f[0] + r[0] * nx + up[0] * ny, f[1] + r[1] * nx + up[1] * ny, f[2] + r[2] * nx + up[2] * ny]
    if (d[1] >= -0.02) return null
    const s = (REST + 0.2 - cam.eye[1]) / d[1]
    return { x: cam.eye[0] + d[0] * s, z: cam.eye[2] + d[2] * s }
  }

  // ── 派活 ──────────────────────────────────────────────────────────────

  let turn = 0
  let nextJob = 0
  let nextWave = 0
  let hop = -10

  function wave(x: number, z: number, from: number) {
    for (let g = 0; g < start.length; g++) {
      start[g] = from + Math.hypot(gx[g] - x, (gz[g] - z) * 1.1) * 0.062
      hue.set(ramp(gx[g] / 34 + 0.5), g * 3)
    }
    nextWave = from + 11
    nextJob = from + 2.6
  }

  /** 左边到右边的颜色，t 从 0 到 1。 */
  function ramp(t: number): Rgb {
    const at = clamp(t, 0, 0.9999) * (look.ramp.length - 1)
    const i = Math.floor(at)
    const [a, b] = [look.ramp[i], look.ramp[i + 1]]
    return [0, 1, 2].map((c) => a[c] + (b[c] - a[c]) * (at - i)) as unknown as Rgb
  }

  /** 一排线程这会儿有多亮：很快亮起来，停一会儿，慢慢暗下去。 */
  function active(t: number): number {
    if (t <= 0 || t >= 1.05) return 0
    if (t < 0.16) return ease(t / 0.16)
    if (t < 0.3) return 1
    return 1 - ease((t - 0.3) / 0.75)
  }

  const pointer = { on: 0, x: 0, z: 0, want: null as { x: number; z: number } | null }

  function step(dt: number) {
    const now = clock
    if (now > nextWave) {
      wave(home[0], home[2], now)
      hop = now - 0.18
    }
    if (now > nextJob) {
      nextJob = now + 0.3 + Math.random() * 0.35
      const g = Math.floor(Math.random() * start.length)
      if (g !== homeGroup && now - start[g] > 2) {
        start[g] = now
        hue.set(look.lit[turn++ % look.lit.length], g * 3)
      }
    }
    pointer.on += ((pointer.want ? 1 : 0) - pointer.on) * Math.min(1, dt * 6)
    if (pointer.want) {
      const k = pointer.on < 0.05 ? 1 : Math.min(1, dt * 12)
      pointer.x += (pointer.want.x - pointer.x) * k
      pointer.z += (pointer.want.z - pointer.z) * k
    }
    sway.x += (aim.x - sway.x) * Math.min(1, dt * 2.4)
    sway.y += (aim.y - sway.y) * Math.min(1, dt * 2.4)

    const { state } = set!
    for (let k = 0; k < high.length; k++) {
      const g = groupOf[k]
      const x = cx[k]
      const z = cz[k]
      let want = REST + 0.13 * Math.sin(x * 0.31 + now * 0.62) * Math.sin(z * 0.37 - now * 0.48) + 0.05 * Math.sin(x * 0.9 - z * 0.7 + now * 0.9)
      let light = 0
      if (g === homeGroup) want = STAGE_H
      else {
        const a = active(now - start[g] - rowOf[k] * ROW_DELAY)
        want += a * 0.95
        light = a
      }
      if (pointer.on > 0.01 && g !== homeGroup) {
        const d = (x - pointer.x) ** 2 + (z - pointer.z) ** 2
        want += pointer.on * 0.75 * Math.exp(-d / 3.2)
      }
      // 弹簧：抬起来时冲过头一点点再落稳。
      speed[k] += ((want - high[k]) * 150 - speed[k] * 17) * dt
      high[k] += speed[k] * dt
      shine[k] += (light - shine[k]) * Math.min(1, dt * (light > shine[k] ? 18 : 7))
      // 刚亮起来的那一下偏白，像波峰；随后落回这一组的颜色。
      const c = hue.subarray(g * 3, g * 3 + 3)
      const s = shine[k]
      const flash = (0.42 - 0.2 * look.dark) * s * clamp(1 - (now - start[g] - rowOf[k] * ROW_DELAY) / 0.34, 0, 1)
      state[k * 4] = (c[0] + (1 - c[0]) * flash) * s
      state[k * 4 + 1] = (c[1] + (1 - c[1]) * flash) * s
      state[k * 4 + 2] = (c[2] + (1 - c[2]) * flash) * s
      state[k * 4 + 3] = high[k]
    }
  }

  // ── 小核 ──────────────────────────────────────────────────────────────

  const gaze = { x: 0, y: 0 }
  function robot(dt: number): Robot {
    gaze.x += (aim.x - gaze.x) * Math.min(1, dt * 5)
    gaze.y += (aim.y - gaze.y) * Math.min(1, dt * 5)
    const t = clock - hop
    const air = t > 0 && t < 0.62 ? Math.sin((t / 0.62) * Math.PI) : 0
    const land = t >= 0.62 && t < 0.95 ? Math.sin(((t - 0.62) / 0.33) * Math.PI) : 0
    const crouch = t > -0.14 && t <= 0 ? ease((t + 0.14) / 0.14) : 0
    const blink = clock % 4.6
    const breathe = Math.sin(clock * 1.7)
    return {
      at: [home[0], high.length ? homeHeight() + air * 1.1 : STAGE_H, home[2]],
      scale: 1.62,
      yaw: -gaze.x * 0.42,
      lean: gaze.y * 0.1,
      look: [clamp(gaze.x, -1, 1), clamp(-gaze.y, -1, 1)],
      open: blink < 0.16 ? Math.abs(Math.cos((blink / 0.16) * Math.PI)) : 1,
      smile: air > 0 || land > 0 ? 1 : 0.15,
      squash: land * 0.13 + crouch * 0.14 - air * 0.06 + breathe * 0.008,
      outfit: 'default',
    }
  }
  const homeHeight = () => high[(HOME_ROW * WAVE_ROWS + 1) * field.cols + ((wide - 1) / 2) * WAVE_COLS + 4]

  // ── 画 ────────────────────────────────────────────────────────────────

  function paint(dt: number) {
    if (!width || !height) return
    const scale = quality.scale(ratio)
    const w = Math.round(width * scale)
    const h = Math.round(height * scale)
    if (!engine!.begin(w, h)) return
    const bot = robot(dt)
    const over: Spot[] = []
    // 亮着的一组上方有一层光雾；亮色下很淡。
    for (let g = 0; g < start.length; g++) {
      const a = active(clock - start[g] - 0.12)
      if (a < 0.02 || g === homeGroup) continue
      over.push({ at: [gx[g], 1.5, gz[g]], size: [6.4, 2.7], color: [hue[g * 3], hue[g * 3 + 1], hue[g * 3 + 2]], power: a * (0.1 + 0.2 * look.dark) * clamp(1.5 - (gz[g] - home[2]) / 30, 0, 1) })
    }
    over.push({ at: [bot.at[0], bot.at[1] + 4.45, bot.at[2]], size: [1.4, 1.4], color: [0.96, 0.62, 0.04], power: 0.26 + 0.24 * look.dark })
    const lift = bot.at[1] - homeHeight()
    engine!.draw({
      camera: camera(),
      view: [0, 0, w, h],
      tiles: set!,
      look,
      time: clock,
      horizon: [0.5 - 0.06 * zoom + shift / 2, width < 720 ? 0.26 : 0.3, (width < 720 ? 0.66 : 0.72) - 0.1 * look.dark],
      melt: [1 - foot - 0.01, 1 - feet + 0.06],
      fog: width < 720 ? [40, 74] : [46, 78],
      floor: -0.35,
      sun: SUN,
      shadowSteps: 12,
      box: [0.445, 0.085, 0.8],
      blob: [home[0], home[2], 2.2 - lift * 0.2, 0.8 - lift * 0.3],
      robots: [bot],
      over,
    })
  }

  function tick(time: number) {
    quality.frame((time - last) / 1000, ratio)
    const dt = clamp((time - last) / 1000, 0.001, 0.034)
    last = time
    clock += dt
    if (fade < 1) {
      fade = Math.min(1, fade + dt / 0.35)
      look = mixLook(before, after, ease(fade))
    }
    step(dt)
    paint(dt)
    frame = requestAnimationFrame(tick)
  }

  function settle(at: number) {
    clock = at
    for (let i = 0; i < 40; i++) step(0.016)
  }

  build(9)
  high.fill(0.02)
  // 开场：灯从小核脚下往外亮一遍。
  wave(home[0], home[2], 0.55)
  hop = 0.4

  return {
    setLook(next) {
      before = look
      after = next
      fade = frame ? 0 : 1
      if (!frame) look = next
    },
    resize(w, h, r, room) {
      width = w
      height = h
      ratio = r
      frameTo(room)
      const need = clamp(Math.ceil((w / Math.max(h, 1)) * 5.2 / zoom) | 1, 5, 17)
      if (need !== wide) {
        const old = clock
        build(need)
        high.fill(old > 1 ? REST : 0.02)
        if (old <= 1) wave(home[0], home[2], old + 0.55)
      }
    },
    point(at) {
      if (!at) {
        pointer.want = null
        aim.x = 0
        aim.y = 0
        return
      }
      pointer.want = ground(at)
      aim.x = clamp((at.x / width) * 2 - 1, -1, 1)
      aim.y = clamp((at.y / height) * 2 - 1, -1, 1)
    },
    scroll(at) {
      down = clamp(at, 0, 1)
    },
    dispatch(at) {
      const g = at ? ground(at) : null
      if (g && g.z < home[2] + 34) wave(g.x, g.z, clock)
      else {
        hop = clock + 0.14
        wave(home[0], home[2], clock + 0.72)
      }
    },
    play() {
      if (frame) return
      last = performance.now()
      frame = requestAnimationFrame(tick)
    },
    pause() {
      cancelAnimationFrame(frame)
      frame = 0
    },
    still() {
      cancelAnimationFrame(frame)
      frame = 0
      // 停在波浪推到一半的样子。
      hop = -10
      start.fill(-1e6)
      turn = 0
      wave(home[0], home[2], 100)
      nextWave = 1e9
      nextJob = 1e9
      settle(100.75)
      paint(0.016)
    },
    destroy() {
      cancelAnimationFrame(frame)
      engine!.destroy()
    },
  }
}

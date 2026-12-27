/**
 * 首页「真卡上跑出来的数字」的画面：三条 3D 跑道从天边铺到跟前，一条是一种写法。
 *
 * 三条同时开跑，光从天边跑到跟前用的时间和真卡上测的耗时成比例，只是放慢了很多倍；快的跑完一遍马上跑下一遍。最慢的
 * 那条跑完一遍时一起停住，这时快的跑了几遍，就是快了几倍。停一会儿，再一起重来。
 *
 * 天边的大数字、每条跑道跟前的名字和耗时由页面写（HomeProof.vue）。镜头是照着页面摆的：天边在数字下面，三条跑道
 * 最近的一头正好和下面三栏字对齐。
 */
import { cellCenter, createEngine, mixLook, normalize, type Camera, type Look, type Spot, type TileSet } from './engine.ts'
import { createQuality } from './quality.ts'

/** 跑完停住多久、一起暗下去多久、重新开跑前等多久（秒）。 */
const HOLD = 2.6
const FADE = 0.7
const WAIT = 0.4

/** 跑道多长（格），镜头离最近的一头多远。 */
const LONG = 64
const BACK = 24
const REST = 0.34
/** 跑道有多厚。 */
const THICK = 0.9
/** 光走过去以后多久暗下来（秒）；没有光的时候也留一点自己的颜色。 */
const DECAY = 0.75
const IDLE = 0.07
/** 太阳在读者这边，跑道朝着读者的一头才亮。 */
const SUN = normalize([-0.36, 0.66, -0.66])

export interface Options {
  look: Look
  /** 每种写法的耗时，从左到右。 */
  times: readonly number[]
  /** 各用 look.lit 里的第几个颜色。 */
  hues: readonly number[]
  /** 最慢的一条跑完一遍用几秒。 */
  run: number
  /** 每画一张调一次：每条跑了几遍，和刚跑到跟前的那一下有多亮（0 到 1）。 */
  onFrame(laps: number[], bangs: number[]): void
  /** 浏览器中途收回了显卡资源，之后不能再用。 */
  lost(): void
}

/** 画布上要对齐的地方，CSS 像素。 */
export interface Fit {
  /** 三条跑道最近的一头一共多宽，两条之间空多宽。 */
  inner: number
  gap: number
  /** 天边、跑道最近的一头各在多高。 */
  horizon: number
  near: number
}

export interface Lanes {
  setLook(look: Look): void
  resize(width: number, height: number, ratio: number, fit: Fit): void
  /** 鼠标在哪（−1 到 1）；离开时传 0, 0。 */
  point(x: number, y: number): void
  play(): void
  pause(): void
  still(): void
  destroy(): void
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const ease = (t: number) => t * t * (3 - 2 * t)

/** 开不了 WebGL2 时返回 null。 */
export function createLanes(canvas: HTMLCanvasElement, { look: look0, times, hues, run, onFrame, lost }: Options): Lanes | null {
  const engine = createEngine(canvas, false, () => {
    cancelAnimationFrame(frame)
    lost()
  })
  if (!engine) return null

  const slowest = Math.max(...times)
  /** 每条跑完一遍用几秒。 */
  const pass = times.map((ms) => (ms / slowest) * run)

  let look = look0
  let before = look0
  let after = look0
  let fade = 1
  let width = 0
  let height = 0
  let ratio = 1
  let frame = 0
  let last = 0
  let clock = 0
  let time = -WAIT
  const quality = createQuality()

  /** 一条跑道几格宽，两条之间空多宽（格）。 */
  let wide = 0
  let apart = 0
  let set: TileSet | undefined
  let up = 8
  let fov = 0.5
  let shift = 0
  const sway = { x: 0, y: 0 }
  const aim = { x: 0, y: 0 }

  function build(cells: number, gap: number) {
    wide = cells
    apart = gap
    const total = times.length * wide + (times.length - 1) * apart
    if (set) engine!.free(set)
    set = engine!.tiles({ cols: times.length * wide, rows: LONG, group: [wide, LONG], gap: apart, origin: [-total / 2, 0] }, 14)
  }

  /**
   * 镜头平视，天边靠平移画面放到该在的高度。鼠标动时镜头跟着挪一点，再把画面平移回来：跑道最近的一头不动，
   * 一直和下面的字对齐，只有远处在偏。
   */
  function camera(): Camera {
    const x = sway.x * 2.4
    const y = up * (1 - sway.y * 0.07)
    const one = 1 / Math.tan(fov / 2) / BACK
    return { eye: [x, y, -BACK], target: [x, y, 0], fov, shift: shift + (y - up) * one, slide: (x * one * height) / width }
  }

  /** 这会儿第 i 条跑了几遍，光在第几遍的什么位置（0 到 1）。最后一刻正好跑完时算停在终点，不算回到起点。 */
  function lap(i: number) {
    const laps = clamp(time, 0, run) / pass[i]
    const whole = Math.min(Math.floor(laps), Math.ceil(run / pass[i] - 1e-6) - 1)
    return { laps, whole, at: laps - whole }
  }

  /** 光刚跑到跟前的那一下。 */
  function bang(i: number) {
    const { whole, at } = lap(i)
    if (at < 1 && !whole) return 0
    // 停住以后继续淡下去。
    const since = (at < 1 ? at * pass[i] : 0) + Math.max(0, time - run)
    return Math.exp(-since / 0.28)
  }

  function step(dim: number) {
    const { state, field } = set!
    for (let i = 0; i < times.length; i++) {
      const { whole, at } = lap(i)
      const hue = look.lit[hues[i]]
      const head = (1 - at) * (LONG + 3) - 3
      for (let c = i * wide; c < (i + 1) * wide; c++) {
        // 中间领先一点，光的前沿是个弧。
        const lag = ((c - i * wide - (wide - 1) / 2) / wide) ** 2 * 9
        for (let row = 0; row < LONG; row++) {
          const [x, z] = cellCenter(field, c, row)
          let gone = z - head - lag
          const crest = Math.exp(-((gone / (gone < 0 ? 1.7 : 3)) ** 2))
          let trail = gone < 0 ? 0 : Math.exp(-((gone / LONG) * pass[i]) / DECAY)
          if (gone < 0 && whole > 0) {
            gone += LONG + 3
            trail = Math.exp(-((gone / LONG) * pass[i]) / DECAY)
          }
          const light = Math.max(IDLE, Math.min(1, trail * 0.85 + crest) * dim)
          const flash = crest * dim * (0.42 - 0.15 * look.dark)
          const k = (row * field.cols + c) * 4
          state[k] = (hue[0] + (1 - hue[0]) * flash) * light
          state[k + 1] = (hue[1] + (1 - hue[1]) * flash) * light
          state[k + 2] = (hue[2] + (1 - hue[2]) * flash) * light
          state[k + 3] = REST + 0.06 * Math.sin(x * 0.5 + clock * 1.1) * Math.sin(z * 0.6 - clock * 0.7) + (crest * 1.35 + trail * 0.2) * dim
        }
      }
    }
  }

  function paint() {
    if (!width || !height || !set) return
    const scale = quality.scale(ratio)
    const w = Math.round(width * scale)
    const h = Math.round(height * scale)
    if (!engine!.begin(w, h)) return
    const dim = time < 0 ? 0 : 1 - ease(clamp((time - run - HOLD) / FADE, 0, 1))
    step(dim)
    const bangs = times.map((_, i) => bang(i) * dim)
    const under: Spot[] = []
    const over: Spot[] = []
    times.forEach((_, i) => {
      const x = (i - (times.length - 1) / 2) * (wide + apart)
      const hue = look.lit[hues[i]]
      const head = (1 - lap(i).at) * LONG
      // 跑道底下的影子；光跑到跟前时，地上映出这条跑道的颜色。
      under.push({ at: [x, -THICK - 0.3, 5], size: [wide * 0.86, 9], flat: true, color: look.dark > 0.5 ? [0, 0, 0] : [0.2, 0.27, 0.4], power: 0.2 })
      under.push({ at: [x, -THICK - 0.3, 0], size: [wide * 1.1, 6], flat: true, color: hue, power: bangs[i] * 0.55 })
      over.push({ at: [x, 1.2, head], size: [wide * 0.95, 2.6], color: hue, power: dim * (0.12 + 0.28 * look.dark) })
    })
    const shot = camera()
    engine!.draw({
      camera: shot,
      view: [0, 0, w, h],
      tiles: set,
      look,
      time: clock,
      horizon: [0.5 + shot.shift! / 2, 0.34, 0.62 - 0.08 * look.dark],
      top: 0.3,
      melt: [0, 0.07],
      fog: [BACK + LONG * 0.3, BACK + LONG * 1.05],
      sun: SUN,
      shadowSteps: 12,
      clear: 1,
      box: [0.44, 0.1, THICK],
      under,
      over,
    })
    onFrame(times.map((_, i) => lap(i).laps), bangs)
  }

  function tick(now: number) {
    quality.frame((now - last) / 1000, ratio)
    const dt = clamp((now - last) / 1000, 0.001, 0.05)
    last = now
    clock += dt
    time += dt
    if (time > run + HOLD + FADE) time = -WAIT
    if (fade < 1) {
      fade = Math.min(1, fade + dt / 0.35)
      look = mixLook(before, after, ease(fade))
    }
    sway.x += (aim.x - sway.x) * Math.min(1, dt * 2.4)
    sway.y += (aim.y - sway.y) * Math.min(1, dt * 2.4)
    paint()
    frame = requestAnimationFrame(tick)
  }

  return {
    setLook(next) {
      before = look
      after = next
      fade = frame ? 0 : 1
      if (!frame) {
        look = next
        paint()
      }
    },
    resize(w, h, r, { inner, gap, horizon, near }) {
      width = w
      height = h
      ratio = r
      // 一条跑道几格宽：方块在宽屏上大约 38 像素，手机上小一点。
      const lane = (inner - gap * (times.length - 1)) / times.length
      const cells = clamp(Math.round(lane / (inner < 600 ? 21 : 38)), 4, 10)
      const px = lane / cells
      if (cells !== wide || Math.abs(gap / px - apart) > 0.01) build(cells, gap / px)
      fov = 2 * Math.atan(h / 2 / (px * BACK))
      up = REST + (near - horizon) / px
      shift = 1 - (2 * horizon) / h
      if (!frame) paint()
    },
    point(x, y) {
      aim.x = x
      aim.y = y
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
      // 停在最快的一条刚好跑完一遍的时候。
      time = Math.min(...pass) * 0.97
      sway.x = sway.y = 0
      paint()
    },
    destroy() {
      cancelAnimationFrame(frame)
      engine!.destroy()
    },
  }
}

/**
 * 首页「GPU 图谱」的画面。模型是 scripts/gpu-card/ 里用 Blender 搭的，离线渲染成一叠透明底的图，这里按位置画到一张
 * 2D 画布上：不开 WebGL，亮暗两种主题共用一套图。
 *
 * - 整卡 → 拆开 → 电路板：两段逐帧的图，滚到哪一帧画哪一帧；还没下载到的帧用最近的一帧顶上。
 * - 电路板 → 封装 → 芯片 → WGP：同一个机位越看越近，每一级一张图，按比例缩放叠在一起，看起来是一次连续的推近。
 * - 停在整卡时扇叶在转；看到芯片内部时，每条 SIMD 的 32 个小方块一起亮、一起灭。这两样可以暂停。
 */
import { centerAt, smooth, viewAt, type Point, type View } from './atlasPath.ts'
import shots from './atlas-shots.json' with { type: 'json' }

/** 整幅画面（4:3）放在画布的哪里，单位是 CSS 像素。 */
export interface Box {
  x: number
  y: number
  w: number
}

export interface Atlas {
  /** box 是前三层用的框，near 是推近以后用的框。 */
  resize(w: number, h: number, ratio: number, box: Box, near: Box): void
  /** 往位置 x 走；jump 为真时直接到。 */
  go(x: number, jump?: boolean): void
  play(): void
  pause(): void
  destroy(): void
}

export interface AtlasOptions {
  /** 图片放在哪个目录下，以 / 结尾。 */
  base: string
  /** 画面走到了 x；第一张图画出来之前不会调用。 */
  onMove(x: number): void
  /** 图片下载不了或者浏览器不认识：这一节退回一格一格的图文。 */
  lost(): void
}

interface Shot {
  image: ImageBitmap
  /** 裁掉透明边以后剩下的部分在整幅画面的哪里：左、上、宽、高，以整幅的宽为 1。 */
  part: [number, number, number, number]
}

const RATIO = 3 / 4
const FULL: View = { size: 1, at: [0, 0] }
const chip = shots.chip as unknown as Point
const unit = shots.unit as unknown as Point
const boxes = shots.boxes as unknown as Record<string, [number, number, number, number, number]>
const sizes = shots.sizes as Record<string, number>
const [OPENING, LEAVING] = shots.frames
/** 推近用的几级图，从外到里。 */
const LEVELS = ['board', 'z1', 'z2', 'z3', 'z4', 'z5'].map((name) => {
  const size = sizes[name] ?? 1
  return { name, view: { size, at: centerAt(size, chip, unit) } }
})
/** 一条 SIMD 的灯盖住多大一块：四个角离它中心多远，1 是一个小方块。下边多盖一点，连最下面一排露出来的正面一起亮；上下两条隔 4.35，互不相压。 */
export const LAMP = [[-4.12, -2.38], [4.12, -2.38], [4.12, 1.96], [-4.12, 1.96]] as const
const MARKS = shots.marks as unknown as Record<string, Record<string, Point>>
const MARKED = ['', 'open', 'board', 'z2', 'z3', 'z5']

/** 停在第 layer 层时，标注 name 指的那一点落在画布的哪里。 */
export function markAt(layer: number, name: string, box: Box): Point {
  const [x, y] = MARKS[MARKED[layer]][name]
  const { size, at } = viewAt(layer, chip, unit)
  return [box.x + box.w * (0.5 + (x - at[0]) / size), box.y + box.w * (RATIO / 2 - (y - at[1]) / size)]
}

/** 下载的先后：先是六层停住时的图，再是中间的帧，从稀到密，这样没下完时动作也是完整的。手机上（thin）隔一帧下一张。 */
function queue(thin: boolean) {
  const frames = (['a', 'b'] as const).flatMap((part, p) =>
    Array.from({ length: shots.frames[p] - 1 }, (_, i) => ({ i: i + 1, name: part + String(i + 1).padStart(2, '0') })))
  const every = (step: number, not = 0) => frames.filter((f) => f.i % step === 0 && (!not || f.i % not)).map((f) => f.name)
  const fans = Array.from({ length: shots.fans - 1 }, (_, i) => `f${i + 1}`)
  return [
    'open', 'board', ...every(8), ...fans, 'z2', 'z3', 'z5', ...every(4, 8), 'z1', 'z4', 'z3on', 'z5on', 'z4on',
    ...every(2, 4), ...(thin ? [] : every(1, 2)),
  ]
}

export function createAtlas(canvas: HTMLCanvasElement, { base, onMove, lost }: AtlasOptions): Atlas | null {
  const ctx = canvas.getContext('2d')
  // 停住以后只有灯在变：没亮灯的画面和全亮的画面各存一份，不用每次把几级图重新叠一遍。
  const plain = document.createElement('canvas')
  const lit = document.createElement('canvas')
  const plainCtx = plain.getContext('2d')
  const litCtx = lit.getContext('2d')
  if (!ctx || !plainCtx || !litCtx || typeof createImageBitmap !== 'function') return null

  let width = 0
  let height = 0
  let ratio = 1
  let wide: Box = { x: 0, y: 0, w: 0 }
  let near: Box = wide
  let box: Box = wide
  let x = 0
  let goal = 0
  let playing = false
  let clock = 0
  let last = 0
  let raf = 0
  let drawn = ''
  /** plain 和 lit 里存的是哪个位置的画面；NaN 是要重新画。 */
  let kept = NaN
  let lamp: CanvasPattern | null = null

  // ── 图片：解码好再用，画的时候不会卡一下 ─────────────────────────────────

  const images = new Map<string, Shot>()
  const abort = new AbortController()
  /** 图片是按这么宽的画面解码的；窗口变大很多时重新来一遍。 */
  let sharp = 0

  async function load(name: string) {
    const [left, top, w, h, full] = boxes[name]
    const res = await fetch(`${base}${name}.avif`, { signal: abort.signal })
    if (!res.ok) throw new Error(`${res.status} ${name}`)
    const blob = await res.blob()
    // 小屏幕用不到原图那么大，解码时就缩小，省内存。推近的几级会被放大着看，多留一些。
    const k = (sharp * (name[0] === 'z' || name === 'board' ? 1.4 : 1)) / full
    const image = await (k < 0.8
      ? createImageBitmap(blob, { resizeWidth: Math.round(w * k), resizeHeight: Math.round(h * k), resizeQuality: 'medium' })
      : createImageBitmap(blob))
    if (abort.signal.aborted) return image.close()
    images.get(name)?.image.close()
    images.set(name, { image, part: [left / full, top / full, w / full, h / full] })
    redo()
    wake()
  }

  async function loadAll() {
    try {
      await load('card')
    } catch {
      if (!abort.signal.aborted) lost()
      return
    }
    const names = queue(width < 600)
    const lane = async () => {
      for (let name = names.shift(); name && !abort.signal.aborted; name = names.shift()) await load(name).catch(() => {})
    }
    for (let i = 0; i < 5; i++) void lane()
  }

  // ── 画 ─────────────────────────────────────────────────────────────

  function redo() {
    drawn = ''
    kept = NaN
  }

  /** 把一张图画到画面里：图自己看的是 from 这一块，现在看的是 to 这一块。 */
  function paint(target: CanvasRenderingContext2D, shot: Shot | undefined, from: View = FULL, to: View = FULL, alpha = 1) {
    if (!shot || alpha <= 0) return
    const s = (box.w * from.size) / to.size
    const left = box.x + box.w * (0.5 + (from.at[0] - to.at[0]) / to.size) - s / 2
    const top = box.y + box.w * (RATIO / 2 - (from.at[1] - to.at[1]) / to.size) - (s * RATIO) / 2
    const [px, py, pw, ph] = shot.part
    target.globalAlpha = alpha
    target.drawImage(shot.image, left + px * s, top + py * s, pw * s, ph * s)
    target.globalAlpha = 1
  }

  /** 一段里最接近 t（0–1）的、已经下载好的一帧；两头是两层停住时的图。 */
  function frame(part: string, count: number, t: number, first: string, end: string) {
    const at = Math.round(t * count)
    for (let d = 0; d <= count; d++) {
      for (const i of [at - d, at + d]) {
        const shot = i < 0 || i > count ? undefined : images.get(i === 0 ? first : i === count ? end : part + String(i).padStart(2, '0'))
        if (shot) return shot
      }
    }
    return images.get('card')
  }

  /** 推近时的几级图从外到里叠起来。suffix 为 on 时画的是全亮的那一套。 */
  function levels(target: CanvasRenderingContext2D, view: View, suffix = '') {
    for (const { name, view: from } of LEVELS) {
      const shot = images.get(name + suffix)
      // 封装的盖子在走向芯片的路上化开；别的几级和外面一级内容一样，大到能看清时接上就行。
      const alpha = name === 'board' ? 1 : name === 'z3' && !suffix ? smooth(3.1, 3.66, x) : smooth(from.size * 3, from.size * 1.9, view.size)
      paint(target, shot, from, view, alpha)
    }
  }

  /** 四边化进页面里：推近以后画面比框大，不能露出一条直边。amount 从 0 到 1。 */
  function melt(amount: number) {
    if (amount <= 0) return
    ctx!.save()
    ctx!.globalCompositeOperation = 'destination-in'
    ctx!.translate(box.x + box.w / 2, box.y + (box.w * RATIO) / 2)
    ctx!.scale(box.w / 2, (box.w * RATIO) / 2)
    // 看整颗芯片时四个角要留着；再往里推就从更靠中间的地方开始化，看不出一圈边。
    const g = ctx!.createRadialGradient(0, 0, 0.6 - 0.26 * smooth(4, 4.7, x), 0, 0, 1)
    for (const [at, a] of [[0, 1], [0.25, 0.92], [0.5, 0.64], [0.75, 0.24], [1, 0]]) g.addColorStop(at, `rgba(0,0,0,${1 - amount * (1 - a)})`)
    ctx!.fillStyle = g
    ctx!.fillRect(-20, -20, 40, 40)
    ctx!.restore()
  }

  /** 飞走的外壳和散热器从画面上边出去；上边不挨着屏幕顶时，在那里化开。 */
  function fog() {
    if (box.y < 12) return
    ctx!.save()
    ctx!.globalCompositeOperation = 'destination-in'
    const g = ctx!.createLinearGradient(0, box.y, 0, box.y + box.w * 0.14)
    g.addColorStop(0, 'rgba(0,0,0,0)')
    g.addColorStop(1, '#000')
    ctx!.fillStyle = g
    ctx!.fillRect(0, 0, width, height)
    ctx!.restore()
  }

  /** 第 i 条 SIMD 此刻亮多少：每条有自己的节奏，它的 32 个小方块共用这一个亮度。 */
  function beat(i: number) {
    const period = 3.4 + ((i * 37) % 23) / 9
    const t = (clock / period + ((i * 61) % 97) / 97) % 1
    return smooth(0, 0.08, t) * (1 - smooth(0.58, 0.72, t))
  }

  /** 封装、芯片和 WGP。灯以外的部分停住以后只画一次。 */
  function zoom() {
    const view = viewAt(x, chip, unit)
    const amount = images.has('z3on') ? smooth(3.55, 3.98, x) : 0
    if (kept === x) {
      ctx!.setTransform(1, 0, 0, 1, 0, 0)
      ctx!.globalCompositeOperation = 'copy'
      ctx!.drawImage(plain, 0, 0)
      ctx!.globalCompositeOperation = 'source-over'
    } else {
      clear(ctx!)
      if (images.has('board')) levels(ctx!, view)
      else paint(ctx!, images.get('card'))
      melt(smooth(2, 2.5, x))
      if (amount > 0) {
        clear(litCtx!)
        levels(litCtx!, view, 'on')
        lamp = ctx!.createPattern(lit, 'no-repeat')
        if (x === goal) {
          plainCtx!.globalCompositeOperation = 'copy'
          plainCtx!.drawImage(canvas, 0, 0)
          kept = x
        }
      }
    }
    if (amount > 0 && lamp) lights(view, amount, lamp)
  }

  /** 芯片里亮着的部分：每条 SIMD 是一块四边形，用全亮的画面按它此刻的亮度盖上去。 */
  function lights(view: View, amount: number, fill: CanvasPattern) {
    const [p0, p1, p2, p3, p4, p5, p6, p7] = shots.plane
    const k = (box.w / view.size) * ratio
    const cx = (box.x + box.w / 2) * ratio
    const cy = (box.y + (box.w * RATIO) / 2) * ratio
    ctx!.setTransform(1, 0, 0, 1, 0, 0)
    // 只盖在已经有画面的地方，化开的四边照样是化开的。
    ctx!.globalCompositeOperation = 'source-atop'
    ctx!.fillStyle = fill
    shots.simds.forEach(([u, v], i) => {
      const a = beat(i) * amount
      if (a < 0.01) return
      ctx!.globalAlpha = a
      ctx!.beginPath()
      for (const [du, dv] of LAMP) {
        const d = 1 + p6 * (u + du) + p7 * (v + dv)
        ctx!.lineTo(
          cx + ((p0 + p1 * (u + du) + p2 * (v + dv)) / d - view.at[0]) * k,
          cy - ((p3 + p4 * (u + du) + p5 * (v + dv)) / d - view.at[1]) * k,
        )
      }
      ctx!.fill()
    })
    ctx!.globalAlpha = 1
    ctx!.globalCompositeOperation = 'source-over'
  }

  /** 擦干净，坐标换回 CSS 像素。 */
  function clear(target: CanvasRenderingContext2D) {
    target.setTransform(1, 0, 0, 1, 0, 0)
    target.clearRect(0, 0, canvas.width, canvas.height)
    target.setTransform(ratio, 0, 0, ratio, 0, 0)
  }

  /** 扇叶转到第几格。没转的那一格就是整卡那张图。 */
  function blade() {
    if (x > 0.002) return 0
    const i = Math.floor(clock * 26) % shots.fans
    return images.has(`f${shots.fans - 1}`) && images.has(`f${i}`) ? i : 0
  }

  function draw() {
    if (!width || !images.has('card')) return
    const fan = blade()
    // 灯一秒换 30 次就够了；和上一次画的一样就不重画。
    const key = `${x.toFixed(4)} ${fan} ${x > 3.55 ? Math.floor(clock * 30) : ''}`
    if (key === drawn) return
    drawn = key
    const n = smooth(2, 3, x)
    box = { x: wide.x + (near.x - wide.x) * n, y: wide.y + (near.y - wide.y) * n, w: wide.w + (near.w - wide.w) * n }
    if (x >= 2) zoom()
    else {
      clear(ctx!)
      if (x <= 1) {
        paint(ctx!, frame('a', OPENING, x, 'card', 'open'))
        if (fan) paint(ctx!, images.get(`f${fan}`))
      } else {
        paint(ctx!, frame('b', LEAVING, x - 1, 'open', 'board'))
        fog()
      }
    }
    onMove(x)
  }

  // ── 时钟：有东西在动才一帧一帧往下走 ─────────────────────────────────────

  function wake() {
    if (raf || abort.signal.aborted) return
    last = 0
    raf = requestAnimationFrame(tick)
  }

  function tick(now: number) {
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60
    last = now
    const moving = Math.abs(goal - x) > 0.0004
    x = moving ? x + (goal - x) * (1 - Math.exp(-dt / 0.1)) : goal
    const alive = playing && (x < 0.002 || x > 3.55)
    if (alive) clock += dt
    draw()
    raf = moving || alive ? requestAnimationFrame(tick) : 0
  }

  return {
    resize(w, h, r, wideBox, nearBox) {
      width = w
      height = h
      ratio = r
      wide = wideBox
      near = nearBox
      for (const c of [canvas, plain, lit]) {
        c.width = Math.round(w * r)
        c.height = Math.round(h * r)
      }
      for (const c of [ctx, litCtx]) c.imageSmoothingQuality = 'high'
      redo()
      draw()
      const need = Math.max(wide.w, near.w) * r
      if (need > sharp * 1.25) {
        sharp = need
        void loadAll()
      }
    },
    go(to, jump) {
      goal = to
      if (jump) x = to
      wake()
    },
    play() {
      playing = true
      wake()
    },
    pause() {
      playing = false
    },
    destroy() {
      abort.abort()
      cancelAnimationFrame(raf)
      images.forEach((s) => s.image.close())
      images.clear()
    },
  }
}

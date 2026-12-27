#!/usr/bin/env node
/**
 * 首页「GPU 图谱」显卡模型的两张贴图：电路板和芯片下面的基板。用浏览器的画布画，写到 build/，再由 card.py 贴上去。
 * 三个通道各管一层：R 是阻焊下面的铜，G 是露出来的金，B 是白色丝印。单位是厘米，y 朝上，和模型一致。
 *
 *     node scripts/gpu-card/textures.mjs
 *
 * 先装 Playwright 和浏览器：npm install --no-save playwright@1.65.0，npx playwright install chromium
 */
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const BUILD = new URL('./build/', import.meta.url)
const FONT = new URL('../../node_modules/@fontsource/space-grotesk/files/space-grotesk-latin-700-normal.woff', import.meta.url)

async function paint(font) {
  const face = new FontFace('Space Grotesk', `url(data:font/woff;base64,${font})`)
  await face.load()
  document.fonts.add(face)

  // 固定的随机数：每次画出来都一样。
  let seed = 11
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const COPPER = 0
  const GOLD = 1
  const SILK = 2

  /** 一张三层的图：左下角 (x0, y0)，右上角 (x1, y1)，一厘米画 scale 个像素。 */
  function sheet(x0, y0, x1, y1, scale) {
    const w = Math.round((x1 - x0) * scale)
    const h = Math.round((y1 - y0) * scale)
    const layers = [COPPER, GOLD, SILK].map(() => {
      const c = new OffscreenCanvas(w, h).getContext('2d')
      c.fillRect(0, 0, w, h)
      c.lineJoin = c.lineCap = 'round'
      return c
    })
    const at = ([x, y]) => [(x - x0) * scale, (y1 - y) * scale]
    const white = (a) => `rgba(255,255,255,${a})`
    const trace = (c, points) => {
      c.beginPath()
      points.map(at).forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p)))
    }

    const line = (layer, points, width, a = 1) => {
      const c = layers[layer]
      c.strokeStyle = white(a)
      c.lineWidth = width * scale
      trace(c, points)
      c.stroke()
    }
    const poly = (layer, points, a = 1) => {
      const c = layers[layer]
      c.fillStyle = white(a)
      trace(c, points)
      c.closePath()
      c.fill()
    }
    const dot = (layer, x, y, r, fill = white(1)) => {
      const c = layers[layer]
      c.fillStyle = fill
      c.beginPath()
      c.arc(...at([x, y]), r * scale, 0, 7)
      c.fill()
    }
    const text = (layer, words, x, y, size) => {
      const c = layers[layer]
      c.fillStyle = white(1)
      c.font = `700 ${size * scale}px "Space Grotesk"`
      c.textBaseline = 'middle'
      c.fillText(words, ...at([x, y]))
    }
    const box = (layer, x, y, bw, bh, width, a = 1) => {
      const [l, r, b, t] = [x - bw / 2, x + bw / 2, y - bh / 2, y + bh / 2]
      line(layer, [[l, b], [r, b], [r, t], [l, t], [l, b]], width, a)
    }
    /** 整条折线往旁边平移 d，拐角处也保持等距。 */
    const shift = (points, d) => points.map((p, i) => {
      const normal = (a, b) => {
        const [x, y] = [b[0] - a[0], b[1] - a[1]]
        const l = Math.hypot(x, y) || 1
        return [-y / l, x / l]
      }
      const u = i ? normal(points[i - 1], p) : normal(p, points[i + 1])
      const v = i < points.length - 1 ? normal(p, points[i + 1]) : u
      const m = [u[0] + v[0], u[1] + v[1]]
      const k = (2 * d) / (m[0] ** 2 + m[1] ** 2 || 1)
      return [p[0] + m[0] * k, p[1] + m[1] * k]
    })
    /** n 条平行的线。 */
    const bundle = (points, n, pitch, width) => {
      for (let i = 0; i < n; i++) line(COPPER, shift(points, (i - (n - 1) / 2) * pitch), width)
    }
    /** 过孔：一圈金，中间是孔。 */
    const via = (x, y, r = 0.05) => {
      dot(GOLD, x, y, r, white(0.95))
      dot(GOLD, x, y, r * 0.45, '#000')
    }
    async function png() {
      const data = layers.map((c) => c.getImageData(0, 0, w, h).data)
      const c = new OffscreenCanvas(w, h)
      const g = c.getContext('2d')
      const all = g.createImageData(w, h)
      for (let i = 0; i < w * h * 4; i += 4) {
        for (let k = 0; k < 3; k++) all.data[i + k] = data[k][i]
        all.data[i + 3] = 255
      }
      g.putImageData(all, 0, 0)
      const reader = new FileReader()
      reader.readAsDataURL(await c.convertToBlob())
      await new Promise((done) => (reader.onload = done))
      return reader.result.split(',')[1]
    }
    return { line, poly, dot, text, box, bundle, via, png }
  }

  function board() {
    const s = sheet(-14.8, -6.7, 13.6, 5.7, 150)
    const [cx, cy] = [-1.4, 0.35] // 芯片在板子上的位置
    // 供电和接地的大块铜，芯片左右两块上面有一片过孔。
    s.poly(COPPER, [[-10.9, 5.2], [-7.4, 5.2], [-6.4, 4.2], [-6.4, -4], [-7.2, -4.8], [-10.9, -4.8]], 0.34)
    s.poly(COPPER, [[-6.15, 2.4], [-4, 2.4], [-4, -0.9], [-6.15, -0.9]], 0.5)
    s.poly(COPPER, [[4.6, 5.2], [8.9, 5.2], [8.9, -4.6], [5.4, -4.6], [4.6, -3.8]], 0.34)
    s.poly(COPPER, [[1.2, 2.5], [4.3, 2.5], [4.3, -1.6], [1.2, -1.6]], 0.5)
    s.poly(COPPER, [[9.3, 3.6], [13, 3.6], [13, 0.2], [11.8, 0.2], [11, 0.9], [9.3, 0.9]], 0.26)
    for (const [x, y, w, h] of [[-6.05, -0.8, 1.9, 3.1], [1.5, -1.5, 2.7, 3.9]]) {
      for (let i = 0; i < w / 0.27; i++) for (let j = 0; j < h / 0.27; j++) s.via(x + i * 0.27 + (j % 2) * 0.13, y + j * 0.27, 0.045)
    }

    // PCIe 的 16 对差分线：前 8 对从金手指拐进芯片左边，后 8 对就近打孔下到别的层。
    for (let i = 0; i < 16; i++) {
      const x = -9.4 + i * 0.43
      if (i < 8) {
        const y = 0.9 - i * 0.33
        const turn = Math.max(-5.3, y - (-4.6 - (7 - i) * 0.12 - x))
        s.bundle([[x, -5.5], [x, turn], [x + (y - turn), y], [-3.75, y]], 2, 0.075, 0.034)
      } else {
        const h = 0.55 + (i % 2) * 0.28
        s.via(x + h - 0.02, -5.02 + h)
        s.via(x + h + 0.1, -5.1 + h)
        s.bundle([[x, -5.5], [x, -5.1], [x + h, -5.1 + h]], 2, 0.075, 0.034)
      }
    }
    // 显存到芯片：每颗一束 15 根，中间错开一下。
    for (const x of [-3.3, 0, 3.3]) {
      for (const side of [1, -1]) {
        const [y0, y1] = [cy + side * 2.4, side > 0 ? 3.76 : -3.42]
        for (let i = 0; i < 15; i++) {
          const u = cx + x * 0.62 + (i - 7) * 0.085
          const v = cx + x + (i - 7) * 0.085
          const [m, d] = [(y0 + y1) / 2, Math.abs(v - u) / 2]
          s.line(COPPER, [[u, y0], [u, m - side * d], [v, m + side * d], [v, y1]], 0.03)
        }
      }
    }
    for (const side of [1, -1]) {
      for (let i = 0; i < 15; i++) {
        const y = cy + (i - 7) * 0.085
        s.line(COPPER, [[cx + side * 2.4, y], [cx + side * 3.72, y]], 0.03)
      }
    }
    // 视频接口出来的线。
    for (const y of [-4.1, -1.7, 0.7, 3.1]) {
      for (let i = 0; i < 4; i++) {
        const from = y - 0.45 + i * 0.3
        s.bundle([[-13.2, from], [-12.4, from], [-11.7, from + 0.35], [-11.1, from + 0.35]], 2, 0.07, 0.03)
      }
    }
    // 小芯片：每边 8 根引脚，各引出一小段。
    const small = [[10.2, -1.2, 1, 1], [10.1, -3.2, 0.7, 0.7], [11.7, -2.4, 0.6, 0.9], [10.6, 1.3, 0.8, 0.5], [-12.2, 3.4, 0.9, 0.9], [-12.3, 1.7, 0.6, 0.6]]
    for (const [x, y, w, h] of small) {
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        for (let i = 0; i < 8; i++) {
          const t = (i - 3.5) * 0.1 * (dx ? h : w)
          const near = 0.35 + random() * 0.5
          const far = 0.2 + random() * 0.7
          const turn = random() < 0.5 ? 1 : -1
          const a = [x + (dx * w) / 2 + (dx ? 0 : t), y + (dy * h) / 2 + (dy ? 0 : t)]
          const b = [a[0] + dx * near, a[1] + dy * near]
          const c = [b[0] + dx * far + (dx ? 0 : turn * far), b[1] + dy * far + (dy ? 0 : turn * far)]
          s.line(COPPER, [a, b, c], 0.028)
          if (random() < 0.8) s.via(...c, 0.045)
          s.dot(GOLD, a[0] - dx * 0.03, a[1] - dy * 0.03, 0.028)
        }
      }
      s.box(SILK, x, y, w + 0.22, h + 0.22, 0.022, 0.9)
      s.dot(SILK, x - w / 2 - 0.2, y + h / 2 + 0.2, 0.04)
    }
    // 散开的过孔，上下两边各一排。
    for (let i = 0; i < 620; i++) {
      const [x, y] = [-14.2 + random() * 27.2, -5.2 + random() * 10.4]
      if (Math.abs(x - cx) < 3.1 && Math.abs(y - cy) < 3.1) continue
      s.via(x, y, 0.034 + random() * 0.014)
    }
    for (let x = -14.2; x < 13.1; x += 0.42) {
      s.via(x, 5.3)
      if (x > -2.2) s.via(x, -5.3)
    }

    // 丝印：芯片、显存、电感的框，位号和字。
    s.box(SILK, cx, cy, 5.05, 5.05, 0.03)
    s.line(SILK, [[cx - 2.52, cy + 2.2], [cx - 2.2, cy + 2.52]], 0.05)
    for (const [x, y, upright] of [[-3.3, 4.35], [0, 4.35], [3.3, 4.35], [-3.3, -4], [0, -4], [3.3, -4], [-4.35, cy, true], [4.35, cy, true]]) {
      s.box(SILK, cx + x, y, (upright ? 1.22 : 1.42) + 0.16, (upright ? 1.42 : 1.22) + 0.16, 0.022, 0.85)
    }
    for (const x of [-9, 6.6]) for (let i = 0; i < 7; i++) s.box(SILK, x, 4.3 - i * 1.2, 1.16, 1.1, 0.022, 0.8)
    small.forEach(([x, y, w, h], i) => s.text(SILK, `U${i + 1}`, x + w / 2 + 0.22, y - h / 2 - 0.05, 0.2))
    s.text(SILK, 'HELLO GPU', 7, -4.98, 0.42)
    s.text(SILK, 'REV 1.0', 10.35, -4.98, 0.24)
    s.text(SILK, 'DATAWHALE', -13.9, -4.95, 0.3)
    for (let i = 0; i < 46; i++) {
      const [x, y] = [9.1 + (i % 12) * 0.32, 2.95 - Math.floor(i / 12) * 0.3]
      s.dot(GOLD, x, y, 0.06)
      s.dot(GOLD, x + 0.14, y, 0.06)
    }
    return s.png()
  }

  function substrate() {
    const half = 2.35
    const s = sheet(-half, -half, half, half, 420)
    const [dw, dh] = [1.43, 1.29] // 硅片的半宽、半高
    // 从硅片四边扇形散开的线，外端每三根点一颗金点。
    for (let i = 0; i < 150; i++) {
      for (const [sideways, k] of [[false, 1], [false, -1], [true, 1], [true, -1]]) {
        const t = (i / 149) * 2 - 1
        const u = t * (sideways ? dh : dw) * 0.96
        const v = t * (half - 0.22)
        const c = (sideways ? dw : dh) * k
        const d = (half - 0.16) * k
        const lean = Math.abs(v - u)
        const e = k * Math.max(0, Math.abs(d - c) - lean) * 0.5
        const m = c + e + k * Math.min(lean, Math.abs(d - c))
        const points = [[u, c], [u, c + e], [v, m], [v, d]].map(([a, b]) => (sideways ? [b, a] : [a, b]))
        if (i % 5 !== 4) s.line(COPPER, points, 0.0075, 0.9)
        if (i % 3 === 0) s.dot(GOLD, ...points[3], 0.011)
      }
    }
    for (const [x, y] of [[-1, 1], [1, 1], [1, -1]]) s.dot(GOLD, x * 2.14, y * 2.14, 0.075)
    s.poly(GOLD, [[-2.14, 1.88], [-1.88, 2.14], [-2.14, 2.14]])
    s.box(GOLD, 0, 0, dw * 2 + 0.1, dh * 2 + 0.1, 0.012, 0.9)
    s.text(SILK, 'HELLO GPU', -1.42, -1.93, 0.17)
    s.text(SILK, '4096 LANES', 0.42, -1.93, 0.12)
    // 角上的小方码，只是图案。
    for (let i = 0; i < 14; i++) {
      for (let j = 0; j < 14; j++) {
        if (i && j !== 13 && random() >= 0.5) continue
        const [l, b] = [1.55 + i * 0.024, -2.08 + j * 0.024]
        s.poly(SILK, [[l, b], [l + 0.022, b], [l + 0.022, b + 0.022], [l, b + 0.022]])
      }
    }
    return s.png()
  }

  return { 'pcb.png': await board(), 'substrate.png': await substrate() }
}

mkdirSync(BUILD, { recursive: true })
copyFileSync(FONT, new URL('font.woff', BUILD))
const browser = await chromium.launch()
try {
  const page = await browser.newPage()
  for (const [name, data] of Object.entries(await page.evaluate(paint, readFileSync(FONT).toString('base64')))) {
    writeFileSync(new URL(name, BUILD), Buffer.from(data, 'base64'))
    console.log(fileURLToPath(new URL(name, BUILD)))
  }
} finally {
  await browser.close()
}

import assert from 'node:assert/strict'
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import test from 'node:test'
import { LAMP } from '../../docs/.vitepress/theme/v2/home/atlas.ts'
import { centerAt, LAYERS, layerAt, LENGTH, SIZE, stopAt, viewAt } from '../../docs/.vitepress/theme/v2/home/atlasPath.ts'
import { cellCenter, hex, mixLook, viewProjection } from '../../docs/.vitepress/theme/v2/home/engine.ts'
import { createQuality } from '../../docs/.vitepress/theme/v2/home/quality.ts'
import { atlasFacts } from '../../docs/course/homeAtlas.ts'
import { latestTimings } from '../../docs/course/labArchive.ts'
import { checkArchive, loadArchive } from '../course/lab-data-check.mjs'

/** 新版首页（P-06）：真卡耗时从档案里挑哪一条，3D 画面的颜色和镜头，图谱滚到哪里画到哪里。 */

test('首页的真卡耗时：取最近一次三种写法都测了的真机记录', () => {
  const record = (date, metrics, extra = {}) => ({
    id: `${extra.stage ?? 'a'}/triton-x-${date}`,
    entry: { date, example: extra.example, credential: { route: extra.route ?? 'triton', metrics, device: { name: 'GPU' }, env: { rocm: '1.0' } } },
  })
  const all = { naive_ms: 8, torch_ms: 4, median_ms: 2 }
  const old = record('2026-01-01', all)
  assert.equal(latestTimings([], 'a', 'triton'), null)
  assert.deepEqual(latestTimings([old], 'a', 'triton'), { id: old.id, stage: 'a', device: 'GPU', rocm: '1.0', date: '2026-01-01', naive: 8, torch: 4, mine: 2 })
  assert.equal(latestTimings([old, record('2026-03-01', all)], 'a', 'triton').date, '2026-03-01')
  // 缺数的、示例、别的关卡、别的路线都不用
  const others = [record('2026-04-01', { median_ms: 2 }), record('2026-04-02', all, { example: true }), record('2026-04-03', all, { stage: 'b' }), record('2026-04-04', all, { route: 'hip' })]
  assert.equal(latestTimings([old, ...others], 'a', 'triton').date, '2026-01-01')
})

test('首页现在写的数和档案里的凭证一致', () => {
  const { entries } = checkArchive(loadArchive())
  const shown = latestTimings(entries, 'trial-attention', 'triton')
  const { metrics } = entries.find(({ id }) => id === shown.id).entry.credential
  assert.deepEqual([shown.naive, shown.torch, shown.mine], [metrics.naive_ms, metrics.torch_ms, metrics.median_ms])
  assert.ok(shown.naive > shown.mine, '首页写的是「和照公式直接算的相比」快几倍')
})

test('3D 画面用到的颜色 token 都写成十六进制，画面才读得懂', () => {
  const css = readFileSync(new URL('../../docs/.vitepress/theme/v2/tokens.css', import.meta.url), 'utf8')
  const used = [...css.matchAll(/(--hg-(?:scene-[\w-]+|bg)):\s*([^;]+);/g)]
  assert.ok(used.length > 10)
  for (const [, name, value] of used) assert.match(value, /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i, name)
})

test('颜色：构建时压缩成三位的写法也认', () => {
  assert.deepEqual(hex('#FFF'), hex('#FFFFFF'))
  assert.deepEqual(hex(' #0af '), hex('#00AAFF'))
  const look = (v) => ({ dark: v, bg: [v, v, v], glow: [[v, v, v], [v, v, v], [v, v, v]], lit: [[v, v, v]], ramp: [[v, v, v]] })
  assert.deepEqual(mixLook(look(0), look(1), 0.5), look(0.5))
  assert.deepEqual(mixLook(look(0), look(1), 1), look(1))
})

test('方块的位置：每组之间空出一条缝', () => {
  const field = { cols: 16, rows: 8, group: [8, 4], gap: 0.62, origin: [0, 0] }
  assert.deepEqual(cellCenter(field, 0, 0), [0.5, 0.5])
  assert.deepEqual(cellCenter(field, 7, 3), [7.5, 3.5])
  assert.deepEqual(cellCenter(field, 8, 4), [9.12, 5.12])
})

test('镜头平移：整个画面一起挪，另一个方向不变', () => {
  const at = (shift, slide = 0) => {
    const m = viewProjection({ eye: [0, 17, -34], target: [0, 3, 20], fov: 0.6, shift, slide }, 1.6)
    return (x, y, z) => {
      const [cx, cy, , cw] = [0, 1, 2, 3].map((i) => m[i] * x + m[i + 4] * y + m[i + 8] * z + m[i + 12])
      return [cx / cw, cy / cw]
    }
  }
  for (const p of [[0, 0, 0], [6, 1, 12], [-9, 0.5, 40]]) {
    const [x0, y0] = at(0)(...p)
    const [x1, y1] = at(-0.2)(...p)
    assert.ok(Math.abs(x1 - x0) < 1e-5 && Math.abs(y1 - y0 + 0.2) < 1e-5)
    const [x2, y2] = at(0, 0.3)(...p)
    assert.ok(Math.abs(x2 - x0 - 0.3) < 1e-5 && Math.abs(y2 - y0) < 1e-5)
  }
})

/** 假装跑 n 帧：cost 按画布的倍数算出一帧要多久（秒）。返回最后的倍数。 */
function drive(cost, n, ratio = 2) {
  const quality = createQuality()
  for (let i = 0; i < n; i++) quality.frame(cost(quality.scale(ratio), i), ratio)
  return quality.scale(ratio)
}

test('跑得动就一直是最清楚的；开头和偶尔卡一下不算', () => {
  assert.equal(drive(() => 1 / 60, 600), 2)
  assert.equal(drive(() => 1 / 60, 600, 1), 1)
  assert.equal(drive((_, i) => (i < 15 || i % 15 === 7 ? 0.2 : 1 / 60), 600), 2)
})

test('画不动就按比例降，一秒多就降到跑得动', () => {
  // 两倍时一帧 50 毫秒，画的像素少一半就快一倍
  const cost = (scale) => Math.max(1 / 60, 0.05 * (scale / 2) ** 2)
  const after = drive(cost, 60)
  assert.ok(after < 1.45 && after >= 0.75, String(after))
  assert.ok(cost(after) < 0.022)
  assert.equal(drive(cost, 2000), after)
  // 显卡排队：每五帧里四帧很快、一帧卡很久
  assert.ok(drive((scale, i) => (i % 5 ? 1 / 60 : 1 / 60 + 0.12 * (scale / 2) ** 2), 60) < 1.6)
  // 再慢也不低于每个 CSS 像素画 0.75 个；屏幕本来就更低的除外
  assert.equal(drive((scale) => 0.5 * scale ** 2, 2000), 0.75)
  assert.equal(drive((scale) => 0.5 * scale ** 2, 2000, 0.6), 0.6)
})

test('降了也没变快就还原：省电模式锁在每秒 30 帧时不白白变糊', () => {
  assert.equal(drive(() => 1 / 30, 2000), 2)
  // 降的时候外面忽然变忙，看着像没变快；还原以后更慢，要降回去
  assert.equal(drive((scale, i) => (i < 30 ? 0.03 : 0.028 + 0.02 * scale ** 2), 2000), 0.75)
})

// ── GPU 图谱 ─────────────────────────────────────────────────────────

const shots = JSON.parse(readFileSync(new URL('../../docs/.vitepress/theme/v2/home/atlas-shots.json', import.meta.url), 'utf8'))
const near = (a, b, tolerance = 1e-9) => assert.ok(Math.abs(a - b) <= tolerance, `${a} 应该是 ${b}`)

test('图谱：往下滚一层一层走，不倒退也不跳；点导航就停在那一层', () => {
  assert.equal(layerAt(-1), 0)
  assert.equal(layerAt(LENGTH + 1), LAYERS - 1)
  let last = 0
  for (let d = 0; d <= LENGTH; d += LENGTH / 2000) {
    const x = layerAt(d)
    assert.ok(x >= last && x - last < 0.01, `滚了 ${d} 屏时从 ${last} 到 ${x}`)
    last = x
  }
  for (let i = 0; i < LAYERS; i++) near(layerAt(stopAt(i)), i)
})

test('图谱：推近的几级图和镜头对得上，走到哪一层正好停在那一级图上', () => {
  const { sizes, chip, unit } = shots
  assert.deepEqual([SIZE.chip, SIZE.die, SIZE.unit], [sizes.z2, sizes.z3, sizes.z5])
  centerAt(1, chip, unit).forEach((v) => near(v, 0))
  for (const [layer, size, at] of [[2, 1, [0, 0]], [3, sizes.z2, chip], [4, sizes.z3, chip], [5, sizes.z5, unit]]) {
    const view = viewAt(layer, chip, unit)
    near(view.size, size)
    near(view.at[0], at[0])
    near(view.at[1], at[1])
  }
  // 路上一直在推近，画面中心不会突然挪走一截。
  for (let x = 2; x < 5; x += 0.01) {
    const [a, b] = [viewAt(x, chip, unit), viewAt(x + 0.01, chip, unit)]
    assert.ok(b.size <= a.size)
    assert.ok(Math.hypot(b.at[0] - a.at[0], b.at[1] - a.at[1]) < a.size * 0.08, `x = ${x.toFixed(2)}`)
  }
})

test('图谱：用到的图都在，没有多余的，一共不超过 3.5 MB', () => {
  const dir = new URL('../../docs/public/home/atlas/', import.meta.url)
  const frames = ['a', 'b'].flatMap((part, p) => Array.from({ length: shots.frames[p] - 1 }, (_, i) => part + String(i + 1).padStart(2, '0')))
  const fans = Array.from({ length: shots.fans - 1 }, (_, i) => `f${i + 1}`)
  const names = ['card', 'open', 'board', ...Object.keys(shots.sizes), 'z3on', 'z4on', 'z5on', ...frames, ...fans]
  assert.deepEqual(Object.keys(shots.boxes).sort(), [...names].sort())
  const files = [...names.map((n) => `${n}.avif`), ...['card', 'open', 'board', 'chip', 'die', 'unit'].map((n) => `${n}.webp`)]
  assert.deepEqual(readdirSync(dir).filter((f) => !f.startsWith('.')).sort(), files.sort())
  const size = files.reduce((sum, f) => sum + readFileSync(new URL(f, dir)).length, 0)
  assert.ok(size < 3.5 * 1024 * 1024, `${(size / 1024 / 1024).toFixed(2)} MB`)
})

test('图谱：每条 SIMD 的灯都落在芯片里面，互不相压，个数对得上参数表', () => {
  const f = atlasFacts()
  assert.equal(shots.simds.length, f.wgps * f.simds)
  assert.equal(`${shots.simds.length * parseInt(f.lanesPerSimd)} 个`, f.streamProcessors)
  const [p0, p1, p2, p3, p4, p5, p6, p7] = shots.plane
  for (const [u, v] of shots.simds) {
    const d = 1 + p6 * u + p7 * v
    const [x, y] = [(p0 + p1 * u + p2 * v) / d - shots.chip[0], (p3 + p4 * u + p5 * v) / d - shots.chip[1]]
    assert.ok(Math.abs(x) < SIZE.die / 2 && Math.abs(y) < (SIZE.die * 3) / 8, `(${u}, ${v})`)
  }
  const [wide, tall] = [LAMP[2][0] - LAMP[0][0], LAMP[2][1] - LAMP[0][1]]
  shots.simds.forEach(([u, v], i) => {
    for (const [u2, v2] of shots.simds.slice(i + 1)) assert.ok(Math.abs(u2 - u) >= wide || Math.abs(v2 - v) >= tall, `(${u}, ${v}) 和 (${u2}, ${v2})`)
  })
})

test('图谱：文字里的参数都来自参数表', () => {
  const f = atlasFacts()
  assert.equal(f.device, 'RX 9070 XT')
  for (const [name, value] of Object.entries(f)) assert.ok(value && !/undefined|NaN|待实测/.test(String(value)), `${name}: ${value}`)
  const vue = readFileSync(new URL('../../docs/.vitepress/theme/v2/home/HomeAtlas.vue', import.meta.url), 'utf8')
  const layers = vue.slice(vue.indexOf('const layers'), vue.indexOf('const links'))
  // 带单位的数字一律从参数表来，不手写在句子里。
  assert.doesNotMatch(layers.replace(/\$\{[^}]*\}/g, ''), /\d+\s*(?:GB|MB|KB|MiB|GB\/s|个|条)/)
  for (const [layer, marks] of Object.entries(shots.marks)) assert.ok(Object.keys(marks).length, layer)
  const pages = [...layers.matchAll(/stage: '([\w-]+)'/g)].map((m) => m[1])
  assert.ok(pages.length >= 3 && pages.every((id) => existsSync(new URL(`../../docs/${id.replace('-', '/')}/index.md`, import.meta.url))), pages.join(' '))
})

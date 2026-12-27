/**
 * 首页 3D 画面的渲染引擎（WebGL2，不依赖任何库）。首屏的「线程之海」（sea.ts）和三个区域的浮岛（islands.ts）共用。
 *
 * 世界是一张高度图：每一格是一根有圆角的方柱，高度和发的光每帧由 CPU 算好，放进一张小纹理（rgb = 光，a = 高度）。
 * 着色器从这张纹理里读邻居，算出缝隙里的暗、方柱投下的影子、旁边亮着的方块映过来的光，所以不用真的做光线追踪。
 * 小核也是同一种圆角方块拼的，脸画在屏幕那一块上。
 *
 * 坐标：x 向右，y 向上，z 向远处；一格边长 1。光照在线性空间里算，最后转回 sRGB；天空直接用 sRGB，和页面底色对得上。
 */

export type Rgb = readonly [number, number, number]
export type Vec3 = [number, number, number]

export interface Look {
  /** 0 = 亮色，1 = 暗色；切换主题时从一头走到另一头。 */
  dark: number
  /** 页面底色，天空和它无缝接上。 */
  bg: Rgb
  /** 天边的三团光：左、中、右。 */
  glow: readonly [Rgb, Rgb, Rgb]
  /** 亮起来的方块用的颜色。 */
  lit: readonly Rgb[]
  /** 一整片光推出去时，从左到右的颜色；和天边的三团光对得上。 */
  ramp: readonly Rgb[]
}

export interface Camera {
  eye: Vec3
  target: Vec3
  /** 竖直视角，单位是弧度。 */
  fov: number
  /** 整个画面往上（正）或往下（负）平移多少，1 是半个画布高；透视不变。 */
  shift?: number
  /** 同上，往右（正）或往左（负），1 是半个画布宽。 */
  slide?: number
}

/** 高度图的排法：每 group 格空出 gap 的缝；origin 是第 (0, 0) 格的左下角。 */
export interface Field {
  cols: number
  rows: number
  group: [number, number]
  gap: number
  origin: [number, number]
}

export const hex = (value: string): Rgb => {
  const raw = value.trim().replace('#', '')
  // 构建时 #FFFFFF 会压缩成 #FFF，两种写法都要认。
  const n = parseInt(raw.length === 3 ? raw.replace(/./g, '$&$&') : raw.slice(0, 6), 16)
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]
}

/** 从页面的 token 读一套颜色（tokens.css 的 --hg-scene-*）；el 决定跟哪个区域、哪种亮暗。 */
export function readLook(el: Element): Look {
  const style = getComputedStyle(el)
  const token = (name: string) => hex(style.getPropertyValue(name))
  const lit = [token('--hg-scene-lit-1'), token('--hg-scene-lit-2'), token('--hg-scene-lit-3')]
  return {
    dark: document.documentElement.classList.contains('dark') ? 1 : 0,
    bg: token('--hg-bg'),
    glow: [token('--hg-scene-glow-1'), token('--hg-scene-glow-2'), token('--hg-scene-glow-3')],
    lit,
    ramp: [lit[0], token('--hg-scene-sweep'), lit[2]],
  }
}

const mixRgb = (a: Rgb, b: Rgb, t: number): Rgb => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]

/** 两套颜色之间的过渡。 */
export function mixLook(a: Look, b: Look, t: number): Look {
  if (t >= 1) return b
  return {
    dark: a.dark + (b.dark - a.dark) * t,
    bg: mixRgb(a.bg, b.bg, t),
    glow: [0, 1, 2].map((i) => mixRgb(a.glow[i], b.glow[i], t)) as unknown as Look['glow'],
    lit: b.lit.map((c, i) => mixRgb(a.lit[i], c, t)),
    ramp: b.ramp.map((c, i) => mixRgb(a.ramp[i], c, t)),
  }
}

// ── 矩阵（列优先）─────────────────────────────────────────────────────────

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export function normalize(a: Vec3): Vec3 {
  const l = Math.hypot(...a) || 1
  return [a[0] / l, a[1] / l, a[2] / l]
}

export function viewProjection(cam: Camera, aspect: number): Float32Array {
  const f = normalize(sub(cam.target, cam.eye))
  // x 向右、z 向远处是左手系，右方向取 up × forward。
  const r = normalize(cross([0, 1, 0], f))
  const u = cross(f, r)
  const t = 1 / Math.tan(cam.fov / 2)
  const near = 0.5
  const far = 400
  const a = (far + near) / (far - near)
  const b = (-2 * far * near) / (far - near)
  const tx = -dot(r, cam.eye)
  const ty = -dot(u, cam.eye)
  const tz = -dot(f, cam.eye)
  const sx = t / aspect
  const s = cam.shift ?? 0
  const k = cam.slide ?? 0
  return new Float32Array([
    r[0] * sx + f[0] * k, u[0] * t + f[0] * s, f[0] * a, f[0],
    r[1] * sx + f[1] * k, u[1] * t + f[1] * s, f[1] * a, f[1],
    r[2] * sx + f[2] * k, u[2] * t + f[2] * s, f[2] * a, f[2],
    tx * sx + tz * k, ty * t + tz * s, tz * a + b, tz,
  ])
}

// ── 几何：圆角方块 ────────────────────────────────────────────────────────

/**
 * 圆角方块的顶点只存「靠哪个角」（s，±1）和法线（n）：位置 = 中心 + s ×（半边长 − 圆角半径）+ n × 圆角半径。
 * 同一份几何，换半边长和半径就是方柱、小核的身体、屏幕和脚。steps 是一条圆边分几段。
 */
function roundedBox(steps: number, bottom: boolean) {
  const line: [number, number][] = []
  for (let i = steps; i >= 0; i--) line.push([-1, -i / steps])
  for (let i = 0; i <= steps; i++) line.push([1, i / steps])
  const s: number[] = []
  const n: number[] = []
  const index: number[] = []
  // 三角形的正面朝不朝外（左手系，屏幕上顺着看是逆时针）。
  const at = (i: number): Vec3 => [0, 1, 2].map((k) => s[i * 3 + k] * 0.8 + n[i * 3 + k] * 0.2) as Vec3
  const faces3 = (p: number, q: number, r: number) => dot(cross(sub(at(q), at(p)), sub(at(r), at(p))), [n[p * 3], n[p * 3 + 1], n[p * 3 + 2]]) < 0
  const faces: [number, number][] = [[0, 1], [0, -1], [1, 1], [2, 1], [2, -1]]
  if (bottom) faces.push([1, -1])
  for (const [axis, dir] of faces) {
    const [ua, va] = axis === 0 ? [1, 2] : axis === 1 ? [0, 2] : [0, 1]
    const base = s.length / 3
    for (const [us, ut] of line) {
      for (const [vs, vt] of line) {
        const corner = [0, 0, 0]
        corner[axis] = dir
        corner[ua] = us
        corner[va] = vs
        const normal: Vec3 = [0, 0, 0]
        normal[axis] = dir
        normal[ua] = Math.tan((ut * Math.PI) / 4)
        normal[va] = Math.tan((vt * Math.PI) / 4)
        // 没有底面的方柱，侧面往下不收圆角。
        if (!bottom && normal[1] < 0) normal[1] = 0
        s.push(...corner)
        n.push(...normalize(normal))
      }
    }
    const w = line.length
    for (let i = 0; i < w - 1; i++) {
      for (let j = 0; j < w - 1; j++) {
        const a = base + i * w + j
        for (const [p, q, r] of [[a, a + 1, a + w], [a + 1, a + w + 1, a + w]]) index.push(p, ...(faces3(p, q, r) ? [q, r] : [r, q]))
      }
    }
  }
  return { s: new Float32Array(s), n: new Float32Array(n), index: new Uint16Array(index) }
}

// ── 着色器 ──────────────────────────────────────────────────────────────

const SKY = /* glsl */ `
uniform vec2 uRes; uniform vec2 uOff; uniform float uTime; uniform float uDark; uniform vec3 uBg;
uniform vec3 uGlow[3]; uniform vec3 uHorizon; // x：天边的高度，y：光有多高，z：多亮
uniform vec2 uMelt; // 画面底边：地面从 y 这个高度开始化进底色，到 x 完全化开
uniform float uTop; // 画面上边：天光在这么高的一段里散掉
vec3 melt(vec3 c, vec2 fc){ return mix(uBg, c, smoothstep(uMelt.x, uMelt.y, (fc.y - uOff.y) / uRes.y)); }
float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
vec3 sky(vec2 fc){
  vec2 uv = (fc - uOff) / uRes;
  vec3 c = uBg;
  if (uHorizon.z <= 0.) return c;
  // 三团光按画布宽度摆，宽屏和手机上都是左、中、右。
  float x = (uv.x - .5) * 1.6, dy = uv.y - uHorizon.x, t = uTime * .05;
  // 光幕：几条慢慢飘的竖向明暗，把三团光拉成极光的样子。
  float veil = .55 + .6 * noise(vec2(x * 1.7 + sin(uv.y * 2.4 + t * 2.) * .5 + t * 1.4, t * 1.7)) + .35 * noise(vec2(x * 5.2 - t * 2.3, uv.y * .8 + t)) * smoothstep(-.03, .22, dy);
  float up = dy > 0. ? .62 * exp(-dy / (uHorizon.y * .42)) + .38 * exp(-dy * dy / (uHorizon.y * uHorizon.y)) : exp(-dy * dy / .03);
  float w0 = exp(-pow((x + .66 + .10 * sin(t * 1.9)) / .46, 2.));
  float w1 = exp(-pow((x - .04 - .12 * sin(t * 1.3 + 1.)) / .44, 2.));
  float w2 = exp(-pow((x - .74 + .10 * sin(t * 1.6 + 2.)) / .46, 2.));
  float k = up * veil * uHorizon.z * (uTop > 0. ? smoothstep(0., uTop, 1. - uv.y) : 1.);
  vec3 lightC = c;
  lightC = mix(lightC, uGlow[0], clamp(w0 * k, 0., 1.));
  lightC = mix(lightC, uGlow[1], clamp(w1 * k * .8, 0., 1.));
  lightC = mix(lightC, uGlow[2], clamp(w2 * k, 0., 1.));
  vec3 darkC = c + (uGlow[0] * w0 + uGlow[1] * w1 * .55 + uGlow[2] * w2) * k;
  return mix(lightC, darkC, uDark);
}`

const SHADE = /* glsl */ `
uniform vec3 uEye; uniform vec3 uSun; uniform vec2 uFog;
vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }
vec3 srgb(vec3 c){ return pow(max(c, 0.), vec3(1. / 2.2)); }
// 环境：上面是天光，下面是地面反回来的暗一点的光；接近水平的方向能看到天边那三团光。
vec3 env(vec3 r){
  vec3 up = mix(vec3(.86, .92, 1.), vec3(.05, .07, .13), uDark);
  vec3 lo = mix(vec3(.60, .66, .76), vec3(.012, .016, .03), uDark);
  vec3 c = mix(lo, up, smoothstep(-.3, .7, r.y));
  float side = clamp(r.x * .5 + .5, 0., 1.);
  vec3 g = side < .5 ? mix(uGlow[0], uGlow[1], side * 2.) : mix(uGlow[1], uGlow[2], side * 2. - 1.);
  float band = exp(-pow((r.y - .12) / .32, 2.)) * smoothstep(-.4, .5, r.z);
  return mix(c, lin(g) * mix(1.15, .85, uDark), band * mix(.5, .8, uDark));
}`

/** 查高度图：某一格、某一点的高度，和往太阳方向看过去有没有被挡住。 */
const FIELD = /* glsl */ `
uniform sampler2D uState; uniform ivec2 uSize; uniform vec4 uGrid; // 每组几列、几行，缝多宽，影子走几步
uniform vec2 uOrigin; uniform vec3 uBox; uniform vec4 uBlob; // 小核脚下的影子：x、z、半径、多深
vec4 at(ivec2 c){ if (c.x < 0 || c.y < 0 || c.x >= uSize.x || c.y >= uSize.y) return vec4(0., 0., 0., -9.); return texelFetch(uState, c, 0); }
vec4 cellAt(vec2 xz){
  vec2 q = xz - uOrigin, per = uGrid.xy + uGrid.z, g = floor(q / per), r = q - g * per;
  if (r.x >= uGrid.x || r.y >= uGrid.y) return vec4(0., 0., 0., -9.);
  return at(ivec2(g * uGrid.xy + floor(r)));
}
float heightAt(vec2 xz){ return cellAt(xz).a; }
float shadow(vec3 p){
  float s = 1., n = uGrid.w; float len = .13;
  float j = ign(gl_FragCoord.xy);
  for (float i = 0.; i < n; i++){ float t = (i + .35 + j * .6) * len * (1. + i * .06); vec3 q = p + uSun * t;
    float d = heightAt(q.xz) - q.y; if (d > 0.) s = min(s, 1. - clamp(d / (.06 + t * .34), 0., 1.)); }
  return s;
}`

const TILE_VS = /* glsl */ `#version 300 es
precision highp float; precision highp sampler2D;
layout(location=0) in vec3 aS; layout(location=1) in vec3 aN;
layout(location=2) in vec4 aAt;   // 中心 x、z，格子的列、行
layout(location=3) in vec4 aTint; // 自己的颜色（全 0 = 默认的陶瓷白），往下伸多深（0 = 按 uBox.z）
uniform mat4 uVP; uniform sampler2D uState; uniform vec3 uBox; // 半边长、圆角、往下伸多深
out vec3 vP; out vec3 vN; flat out ivec2 vCell; flat out vec4 vSt; flat out vec2 vC; flat out vec4 vTint;
void main(){
  vCell = ivec2(aAt.zw); vSt = texelFetch(uState, vCell, 0); vC = aAt.xy; vTint = aTint;
  float top = vSt.a, bot = min(-(aTint.a > 0. ? aTint.a : uBox.z), top - .4);
  vec3 hs = vec3(uBox.x, (top - bot) * .5, uBox.x);
  vP = vec3(aAt.x, (top + bot) * .5, aAt.y) + aS * (hs - uBox.y) + aN * uBox.y;
  vN = aN; gl_Position = uVP * vec4(vP, 1.);
}`

const TILE_FS = /* glsl */ `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
${SKY}
${SHADE}
in vec3 vP; in vec3 vN; flat in ivec2 vCell; flat in vec4 vSt; flat in vec2 vC; flat in vec4 vTint;
uniform float uClear; // 亮着的方块侧面有多透亮
${FIELD}
out vec4 o;
void main(){
  vec3 N = normalize(vN), V = normalize(uEye - vP); float dist = length(uEye - vP);
  vec2 loc = vP.xz - vC; float side = 1. - smoothstep(.35, .8, N.y);
  // 邻居：右、左、远、近
  vec4 nb[4]; nb[0] = at(vCell + ivec2(1, 0)); nb[1] = at(vCell - ivec2(1, 0)); nb[2] = at(vCell + ivec2(0, 1)); nb[3] = at(vCell - ivec2(0, 1));
  vec4 edge = uBox.x - vec4(loc.x, -loc.x, loc.y, -loc.y);
  vec4 face = max(vec4(N.x, -N.x, N.z, -N.z), 0.);
  vec2 gi = mod(vec2(vCell), uGrid.xy);
  vec4 gapped = uGrid.z > 0. ? vec4(gi.x > uGrid.x - 1.5, gi.x < .5, gi.y > uGrid.y - 1.5, gi.y < .5) : vec4(0.);
  float ao = 1.; vec3 spill = vec3(0.); float wash = 0.;
  for (int i = 0; i < 4; i++){
    float rise = nb[i].a - vP.y, e = max(edge[i], 0.);
    float open = gapped[i] > .5 ? .45 : 1.;
    // 侧面：低于邻居顶面的地方在缝里，越深越暗；顶面：旁边有更高的方块时靠边的地方暗一点。
    ao *= 1. - side * face[i] * smoothstep(-.12, .55, rise) * .78 * open;
    ao *= 1. - (1. - side) * clamp(rise, 0., 1.) * exp(-e * 3.2) * .5 * open;
    float g = max(nb[i].r, max(nb[i].g, nb[i].b));
    float w = mix(exp(-e * 3.4) * (.35 + .65 * clamp(rise * 2., 0., 1.)), face[i] * smoothstep(-.9, .3, rise + .5), side) * open;
    spill += nb[i].rgb * w; wash = max(wash, g * w);
  }
  float glow = max(vSt.r, max(vSt.g, vSt.b));
  vec3 lit = glow > .001 ? vSt.rgb / glow : vec3(0.);
  float grain = hash(vec2(vCell) * 1.7 + 3.) - .5;
  vec3 body = mix(vec3(.935, .95, .98) + grain * .035, vec3(.095, .122, .195) * (1. + grain * .5), uDark);
  float own = step(.001, vTint.r + vTint.g + vTint.b);
  vec3 tint = vTint.rgb * (1. + grain * .07);
  vec3 albedo = lin(mix(body, mix(tint, (tint - .52 * min(tint.r, min(tint.g, tint.b))) * .9 + vec3(.05, .06, .10), uDark), own));
  // 岛的底部越往下越沉进暗处。
  float under = own * smoothstep(-.5, -5., vP.y);
  albedo *= 1. - under * .5;
  ao = mix(ao, .8, own * smoothstep(-.4, -1.6, vP.y));
  float shallow = 1. - own * smoothstep(-.2, -2.6, vP.y);
  glow *= shallow; spill *= shallow; wash *= shallow;
  float ndl = max(dot(N, uSun), 0.), sh = ndl > 0. ? shadow(vP + N * .1) : 0.;
  vec3 sunC = mix(vec3(1., .965, .91) * .74, vec3(.55, .66, 1.) * .5, uDark);
  vec3 amb = env(N) * mix(.66, 1.5, uDark);
  float blob = N.y > .5 ? uBlob.w * exp(-dot(vP.xz - uBlob.xy, vP.xz - uBlob.xy) / (uBlob.z * uBlob.z)) : 0.;
  vec3 c = albedo * (amb * ao * (1. - blob * .6) + sunC * ndl * sh * (1. - blob));
  // 亮着的方块像透光的亚克力：从里面发光，顶面最亮，往下变深。
  vec3 L = lin(lit);
  float core = mix(1., mix(mix(.42, .8, uClear), mix(.9, 1.1, uClear), smoothstep(vSt.a - 1.1, vSt.a, vP.y)), side);
  vec3 acrylic = mix(L * (.50 + .46 * ndl * sh + .16 * N.y) * core * mix(1., mix(.82, 1.1, uClear), side), L * core * mix(.86, .62, side), uDark);
  c = mix(c, acrylic, glow * mix(.94, .92, uDark));
  // 旁边亮着的方块映过来的光：亮色下是染色，暗色下是加光。
  vec3 sp = lin(spill);
  c = mix(c * mix(vec3(1.), lin(spill / max(wash, .001)), min(wash, 1.) * .62 * (1. - glow)), c + sp * .55 * (1. - glow * .6), uDark);
  vec3 H = normalize(uSun + V), R = reflect(-V, N);
  float ndv = max(dot(N, V), 0.), fres = .035 + .965 * pow(1. - ndv, 5.);
  c = mix(c, env(R), fres * mix(.42, .8, uDark) * ao);
  c += vec3(1.) * pow(max(dot(N, H), 0.), 70.) * mix(.20, .34, uDark) * sh * ao;
  float f = smoothstep(uFog.x, uFog.y, dist);
  vec3 s = mix(srgb(c), sky(gl_FragCoord.xy), f);
  o = vec4(melt(s, gl_FragCoord.xy) + (ign(gl_FragCoord.xy + 7.) - .5) / 255., 1.);
}`

/** 方块之间露出来的地面：缝越深越暗，组和组之间的宽缝能看见影子。 */
const FLOOR_VS = /* glsl */ `#version 300 es
precision highp float; uniform mat4 uVP; uniform vec4 uArea; uniform float uFloorY; out vec3 vP;
void main(){ vec2 q = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)); vP = vec3(mix(uArea.xy, uArea.zw, q), uFloorY).xzy; gl_Position = uVP * vec4(vP, 1.); }`
const FLOOR_FS = /* glsl */ `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
${SKY}
${SHADE}
in vec3 vP;
${FIELD}
out vec4 o;
void main(){
  vec2 q = vP.xz - uOrigin, per = uGrid.xy + uGrid.z, g = floor(q / per), r = q - g * per, e = r - uGrid.xy;
  ivec2 c0 = ivec2(g * uGrid.xy + min(floor(r), uGrid.xy - 1.));
  float ao = .06; vec3 spill = at(c0).rgb * .5;
  if (max(e.x, e.y) > 0.){
    float dark = 0.; spill = vec3(0.);
    for (int i = 0; i < 2; i++){
      float d = i == 0 ? e.x : e.y, o2 = i == 0 ? e.y : e.x; if (d <= 0.) continue;
      vec4 A = at(c0), B = at(c0 + (i == 0 ? ivec2(1, 0) : ivec2(0, 1)));
      vec2 h = max(vec2(A.a, B.a) - vP.y, 0.), w = vec2(d, uGrid.z - d);
      float k = 1. - .5 * smoothstep(0., uGrid.z * .5, min(max(o2, 0.), uGrid.z - max(o2, 0.)));
      dark += dot(h / sqrt(h * h + w * w + .001), vec2(.5)) * k;
      spill += (A.rgb * w.y + B.rgb * w.x) / uGrid.z * k;
    }
    float both = step(0., e.x) * step(0., e.y); spill /= 1. + both; ao = 1. - min(dark / (1. + both * .5), 1.) * .86;
  }
  vec3 albedo = lin(mix(vec3(.80, .84, .90), vec3(.05, .065, .11), uDark));
  vec3 c = albedo * (env(vec3(0., 1., 0.)) * mix(.95, 1.3, uDark) + mix(.35, .1, uDark)) * ao;
  vec3 sp = lin(spill); float wash = max(sp.r, max(sp.g, sp.b));
  c = mix(mix(c, c * sp / max(wash, .001), min(wash * 1.5, 1.) * .75), c + sp * .42, uDark);
  float f = smoothstep(uFog.x, uFog.y, length(uEye - vP));
  o = vec4(melt(mix(srgb(c), sky(gl_FragCoord.xy), f), gl_FragCoord.xy) + (ign(gl_FragCoord.xy + 7.) - .5) / 255., 1.);
}`

const FULL_VS = /* glsl */ `#version 300 es
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2. - 1., .9999, 1.); }`

const SKY_FS = /* glsl */ `#version 300 es
precision highp float;
${SKY}
out vec4 o;
void main(){ o = vec4(sky(gl_FragCoord.xy) + (ign(gl_FragCoord.xy) - .5) / 255., 1.); }`

/** 软光斑：亮着的一组上方的光雾、天线灯的光晕、浮岛底下的影子，都是它。 */
const SPOT_VS = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec4 aAt;    // x、y、z，亮度
layout(location=1) in vec4 aSize;  // 宽、高（世界单位），0 = 立着朝镜头，1 = 平躺在地上
layout(location=2) in vec3 aColor;
uniform mat4 uVP; uniform vec3 uRight; uniform vec3 uUp;
out vec2 vQ; out vec4 vC;
void main(){
  vec2 q = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2. - 1.; vQ = q; vC = vec4(aColor, aAt.w);
  vec3 p = aAt.xyz + (aSize.z > .5 ? vec3(q.x * aSize.x, 0., q.y * aSize.y) : uRight * q.x * aSize.x + uUp * q.y * aSize.y);
  gl_Position = uVP * vec4(p, 1.);
}`
const SPOT_FS = /* glsl */ `#version 300 es
precision highp float;
in vec2 vQ; in vec4 vC; uniform float uAdd; uniform vec2 uEdge; out vec4 o; // uEdge：同 uMelt，单位是像素
void main(){ float d = dot(vQ, vQ); float a = d < 1. ? (exp(-d * 3.2) - .0408) * 1.0425 * vC.a * smoothstep(uEdge.x, uEdge.y, gl_FragCoord.y) : 0.; o = vec4(vC.rgb * a, a * (1. - uAdd)); }`

const PART_VS = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec3 aS; layout(location=1) in vec3 aN;
uniform mat4 uVP; uniform vec3 uAt; uniform vec3 uHalf; uniform vec3 uRound; uniform mat3 uTurn; uniform vec3 uRoot; uniform vec3 uScale;
out vec3 vP; out vec3 vN; out vec3 vL; out vec3 vRaw;
void main(){
  vec3 l = aS * (uHalf - uRound) + aN * uRound; vL = l / uHalf; vRaw = aN;
  vec3 m = (uAt + l) * uScale; vP = uRoot + uTurn * m;
  vN = uTurn * normalize(aN / uRound); gl_Position = uVP * vec4(vP, 1.);
}`

const PART_FS = /* glsl */ `#version 300 es
precision highp float;
${SKY}
${SHADE}
in vec3 vP; in vec3 vN; in vec3 vL; in vec3 vRaw;
uniform vec3 uA; uniform vec3 uB; uniform float uKind; uniform vec4 uFace; uniform vec3 uLed; uniform float uGloss; uniform float uFloor;
out vec4 o;
float cap(vec2 p, vec2 h){ float r = min(h.x, h.y); vec2 q = abs(p) - h + r; return length(max(q, 0.)) + min(max(q.x, q.y), 0.) - r; }
float seg(vec2 p, vec2 a, vec2 b){ vec2 pa = p - a, ba = b - a; return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0., 1.)); }
void main(){
  vec3 N = normalize(vN), V = normalize(uEye - vP);
  vec3 albedo = lin(mix(uB, uA, smoothstep(-1., .9, vL.y)));
  float ndl = max(dot(N, uSun), 0.), wrap = max((dot(N, uSun) + .35) / 1.35, 0.);
  float ground = smoothstep(uFloor - .1, uFloor + 1.1, vP.y);
  vec3 amb = mix(env(N) * .72, env(N) * 1.4 + vec3(.22, .27, .31), uDark) * mix(.55, 1., ground);
  vec3 c = albedo * (amb + mix(vec3(1., .965, .91) * .62, vec3(.8, .9, 1.) * .6, uDark) * mix(ndl, wrap, .6));
  vec3 e = vec3(0.);
  if (uKind > .5 && uKind < 1.5 && vRaw.z > .2) { // 屏幕脸：两只眼睛和一张嘴；uFace = 看向哪（x、y）、睁多大、笑多开
    vec2 p = vL.xy * vec2(27., 19.); vec2 look = uFace.xy * vec2(3.4, 2.2);
    vec2 q = p - look - vec2(0., 2.4);
    float open = max(uFace.z, .09);
    float eye = min(cap(q - vec2(-11., 0.), vec2(4., 6.5 * open)), cap(q - vec2(11., 0.), vec2(4., 6.5 * open)));
    vec2 m = p - look * .6 - vec2(0., -9.);
    float w = 6.; float curve = m.x * m.x / (w * w); float smile = max(abs(m.y + (1. - curve) * (2.3 + 2.4 * uFace.w)) - 1.15, abs(m.x) - w);
    float blush = min(length(p - vec2(-20., -9.5)), length(p - vec2(20., -9.5))) - 2.5;
    float aa = fwidth(p.x) * 1.1 + .15;
    vec3 led = lin(uLed);
    c = mix(c, lin(vec3(.99, .64, .69)) * .8, (1. - smoothstep(-aa, aa, blush)) * .85);
    float on = max(1. - smoothstep(-aa, aa, eye), 1. - smoothstep(-aa, aa, smile));
    c = mix(c, led * 1.05, on); e += led * exp(-max(min(eye, smile), 0.) * .5) * .16;
  }
  if (uKind > 1.5 && uKind < 2.5 && vRaw.z > .2) { // 胸口的心跳
    vec2 p = vL.xy * vec2(11., 7.);
    float d = min(min(min(seg(p, vec2(-8., -.6), vec2(-5., -.6)), seg(p, vec2(-5., -.6), vec2(-3., 4.2))), min(seg(p, vec2(-3., 4.2), vec2(0., -4.4)), seg(p, vec2(0., -4.4), vec2(3., 2.4)))), min(seg(p, vec2(3., 2.4), vec2(5., -.6)), seg(p, vec2(5., -.6), vec2(8., -.6))));
    c = mix(c, lin(vec3(.05, .58, .53)), 1. - smoothstep(.7, 1.3, d));
  }
  if (uKind > 2.5) e += albedo * (uKind > 3.5 ? mix(.12, .4, uDark) : mix(.35, 1.3, uDark));
  vec3 R = reflect(-V, N), H = normalize(uSun + V);
  float fres = .04 + .96 * pow(1. - max(dot(N, V), 0.), 5.);
  c = mix(c, env(R) * (uKind > .5 && uKind < 1.5 ? .55 : 1.), fres * uGloss);
  c += uDark * lin(N.x < 0. ? uGlow[0] : uGlow[2]) * pow(1. - max(dot(N, V), 0.), 3.) * .9;
  c += vec3(1.) * pow(max(dot(N, H), 0.), mix(28., 130., uGloss)) * mix(.12, .6, uGloss);
  vec3 col = srgb(c + e); float alpha = 1.;
  if (uKind > 3.5) { // 护目镜：外面一圈实心的镜框，中间是透明的镜片，看得见后面的眼睛；镜片上斜着两道反光
    vec2 h = vec2(31., 10.5), p = vL.xy * h; float d = cap(p, h), aa = fwidth(d) + .2;
    float lens = (1. - smoothstep(-2.6 - aa, -2.6 + aa, d)) * smoothstep(.3, .6, vRaw.z);
    float slant = p.x + p.y * .55;
    float glare = smoothstep(-22., -19., slant) * smoothstep(-10., -13., slant) + .7 * smoothstep(-8., -7., slant) * smoothstep(-3.6, -4.6, slant);
    glare = glare * mix(.2, .13, uDark) + fres * .5;
    col = mix(col, mix(uA, vec3(1.), glare / (.22 + glare)), lens);
    alpha = mix(1., .22 + glare, lens);
  }
  o = vec4((col + (ign(gl_FragCoord.xy) - .5) / 255.) * alpha, alpha);
}`

// ── 引擎 ────────────────────────────────────────────────────────────────

type Uniforms = Record<string, WebGLUniformLocation | null>
interface Program { id: WebGLProgram; at: Uniforms }

export interface Spot {
  at: Vec3
  /** 半宽、半高。 */
  size: [number, number]
  flat?: boolean
  color: Rgb
  power: number
}

/** 小核：站在哪、多大、朝哪边、看哪、睁多大眼、跳多高、压扁多少、戴什么。 */
export interface Robot {
  at: Vec3
  scale: number
  yaw: number
  lean: number
  look: [number, number]
  open: number
  smile: number
  squash: number
  outfit: 'default' | 'helmet' | 'visor'
}

/** state 里写这个高度，表示这一格是空的。 */
export const EMPTY = -9

export interface Tile {
  color: Rgb
  depth: number
}

/** 场景里的小道具：一个圆角方块。glow 是自己发光。 */
export interface Prop {
  at: Vec3
  half: Vec3
  round: number
  color: Rgb
  low?: Rgb
  /** 绕竖轴转多少，再往前倒多少。 */
  yaw?: number
  tilt?: number
  glow?: boolean
  gloss?: number
}

export interface TileSet {
  field: Field
  /** 近的一段和远的一段：几何、从第几块开始、多少块。 */
  parts: { vao: WebGLVertexArrayObject; size: number; count: number }[]
  texture: WebGLTexture
  buffers: WebGLBuffer[]
  /** 每格四个数：光的 rgb、高度。改完由 draw 传给显卡。 */
  state: Float32Array
}

export interface Shot {
  camera: Camera
  /** 画到画布的哪一块（像素，左下角起）。 */
  view: [number, number, number, number]
  tiles: TileSet
  look: Look
  time: number
  /** 天边的高度、光有多高、多亮；不画天空时传 null。 */
  horizon: [number, number, number] | null
  /** 地面和光在画面底边化进底色：到哪完全化开、从哪开始化（从下往上数，占画面高度的比例）。小道具和小核不受影响。 */
  melt?: [number, number]
  /** 天光在画面上边多高的一段里散掉（占画面高度的比例）；不写就一直亮到顶。 */
  top?: number
  fog: [number, number]
  sun: Vec3
  shadowSteps: number
  /** 亮着的方块侧面有多透亮，0（默认）到 1：方块正面朝着读者时调高，不发灰。 */
  clear?: number
  box: [number, number, number]
  /** 地面在多高；不画地面就不写。 */
  floor?: number
  blob?: [number, number, number, number]
  robots?: Robot[]
  props?: Prop[]
  /** 垫在方块下面的影子。 */
  under?: Spot[]
  /** 盖在方块上面的光。 */
  over?: Spot[]
}

export interface Engine {
  /**
   * fine：从近往远数，前几排用圆角更细的几何。
   * tile：每一格自己的颜色和往下伸多深；返回 null 就是没有这一格（state 里的高度要写成 EMPTY）。
   */
  tiles(field: Field, fine: number, tile?: (col: number, row: number) => Tile | null): TileSet
  /** 不再用的一套方块，把显存还回去。 */
  free(set: TileSet): void
  /** 开始画一张。显卡资源已经被收回、只是通知（lost）还没到时返回 false，这一张就别画了。 */
  begin(width: number, height: number): boolean
  draw(shot: Shot): void
  destroy(): void
}

/** 第几格的中心在哪。 */
export function cellCenter(field: Field, col: number, row: number): [number, number] {
  return [
    field.origin[0] + col + Math.floor(col / field.group[0]) * field.gap + 0.5,
    field.origin[1] + row + Math.floor(row / field.group[1]) * field.gap + 0.5,
  ]
}

/** 开不了 WebGL2 时返回 null；lost 在浏览器中途收回显卡资源时调（手机切到后台久了会这样），之后这个引擎就不能再用。 */
export function createEngine(canvas: HTMLCanvasElement, alpha: boolean, lost: () => void): Engine | null {
  const gl = canvas.getContext('webgl2', { alpha, antialias: true, premultipliedAlpha: true, powerPreference: 'high-performance' })
  if (!gl) return null
  let closed = false
  canvas.addEventListener('webglcontextlost', () => {
    if (closed) return
    closed = true
    lost()
  })

  function program(vs: string, fs: string): Program {
    const id = gl!.createProgram()!
    for (const [type, source] of [[gl!.VERTEX_SHADER, vs], [gl!.FRAGMENT_SHADER, fs]] as const) {
      const shader = gl!.createShader(type)!
      gl!.shaderSource(shader, source)
      gl!.compileShader(shader)
      if (!gl!.getShaderParameter(shader, gl!.COMPILE_STATUS)) throw new Error(gl!.getShaderInfoLog(shader) || 'shader')
      gl!.attachShader(id, shader)
    }
    gl!.linkProgram(id)
    if (!gl!.getProgramParameter(id, gl!.LINK_STATUS)) throw new Error(gl!.getProgramInfoLog(id) || 'program')
    const at: Uniforms = {}
    const total = gl!.getProgramParameter(id, gl!.ACTIVE_UNIFORMS) as number
    for (let i = 0; i < total; i++) {
      const name = gl!.getActiveUniform(id, i)!.name.replace('[0]', '')
      at[name] = gl!.getUniformLocation(id, name)
    }
    return { id, at }
  }

  function buffer(data: BufferSource, target: number = gl!.ARRAY_BUFFER, usage: number = gl!.STATIC_DRAW) {
    const b = gl!.createBuffer()
    gl!.bindBuffer(target, b)
    gl!.bufferData(target, data, usage)
    return b
  }
  function attribute(slot: number, size: number, stride: number, offset: number, perInstance: boolean) {
    gl!.enableVertexAttribArray(slot)
    gl!.vertexAttribPointer(slot, size, gl!.FLOAT, false, stride, offset)
    gl!.vertexAttribDivisor(slot, perInstance ? 1 : 0)
  }

  let skyP: Program
  let floorP: Program
  let tileP: Program
  let spotP: Program
  let partP: Program
  try {
    skyP = program(FULL_VS, SKY_FS)
    floorP = program(FLOOR_VS, FLOOR_FS)
    tileP = program(TILE_VS, TILE_FS)
    spotP = program(SPOT_VS, SPOT_FS)
    partP = program(PART_VS, PART_FS)
  } catch (error) {
    if (import.meta.env?.DEV) console.error(error)
    return null
  }

  /** 方柱有两种：近的圆角细一些，远的省一些。 */
  const columns = [roundedBox(2, false), roundedBox(1, false)].map((box) => ({
    size: box.index.length, s: buffer(box.s), n: buffer(box.n), index: buffer(box.index, gl.ELEMENT_ARRAY_BUFFER),
  }))
  const part = roundedBox(6, true)
  const partVao = gl.createVertexArray()!
  gl.bindVertexArray(partVao)
  buffer(part.s)
  attribute(0, 3, 0, 0, false)
  buffer(part.n)
  attribute(1, 3, 0, 0, false)
  buffer(part.index, gl.ELEMENT_ARRAY_BUFFER)
  const emptyVao = gl.createVertexArray()!

  const SPOT_FLOATS = 11
  const spotVao = gl.createVertexArray()!
  gl.bindVertexArray(spotVao)
  const spotBuffer = buffer(new Float32Array(SPOT_FLOATS), gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW)
  attribute(0, 4, SPOT_FLOATS * 4, 0, true)
  attribute(1, 4, SPOT_FLOATS * 4, 16, true)
  attribute(2, 3, SPOT_FLOATS * 4, 32, true)
  gl.bindVertexArray(null)

  function tiles(field: Field, fine: number, tile?: (col: number, row: number) => Tile | null): TileSet {
    const size = field.cols * field.rows
    const at = new Float32Array(size * 4)
    const colors = new Float32Array(size * 4)
    let near = 0
    // 由近到远排：近的先画，远处被挡住的像素就不用再算光照。
    let k = 0
    for (let row = 0; row < field.rows; row++) {
      for (let col = 0; col < field.cols; col++) {
        const own = tile ? tile(col, row) : undefined
        if (own === null) continue
        const [x, z] = cellCenter(field, col, row)
        at.set([x, z, col, row], k * 4)
        if (own) colors.set([...own.color, own.depth], k * 4)
        k += 1
        if (row < fine) near = k
      }
    }
    const atBuffer = buffer(at)
    const tintBuffer = buffer(colors)
    const parts = [{ from: 0, count: near }, { from: near, count: k - near }].map(({ from, count: n }, i) => {
      const vao = gl!.createVertexArray()!
      gl!.bindVertexArray(vao)
      gl!.bindBuffer(gl!.ARRAY_BUFFER, columns[i].s)
      attribute(0, 3, 0, 0, false)
      gl!.bindBuffer(gl!.ARRAY_BUFFER, columns[i].n)
      attribute(1, 3, 0, 0, false)
      gl!.bindBuffer(gl!.ARRAY_BUFFER, atBuffer)
      attribute(2, 4, 0, from * 16, true)
      gl!.bindBuffer(gl!.ARRAY_BUFFER, tintBuffer)
      attribute(3, 4, 0, from * 16, true)
      gl!.bindBuffer(gl!.ELEMENT_ARRAY_BUFFER, columns[i].index)
      gl!.bindVertexArray(null)
      return { vao, size: columns[i].size, count: n }
    }).filter((p) => p.count > 0)
    const texture = gl!.createTexture()!
    gl!.bindTexture(gl!.TEXTURE_2D, texture)
    for (const [key, value] of [
      [gl!.TEXTURE_MIN_FILTER, gl!.NEAREST], [gl!.TEXTURE_MAG_FILTER, gl!.NEAREST],
      [gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE], [gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE],
    ]) gl!.texParameteri(gl!.TEXTURE_2D, key, value)
    gl!.texImage2D(gl!.TEXTURE_2D, 0, gl!.RGBA32F, field.cols, field.rows, 0, gl!.RGBA, gl!.FLOAT, null)
    return { field, parts, texture, buffers: [atBuffer, tintBuffer], state: new Float32Array(size * 4) }
  }

  const NO_MELT: [number, number] = [-2, -1]

  function skyUniforms(p: Program, shot: Shot) {
    const [x, y, w, h] = shot.view
    gl!.uniform2f(p.at.uRes, w, h)
    gl!.uniform2f(p.at.uOff, x, y)
    gl!.uniform1f(p.at.uTime, shot.time)
    gl!.uniform1f(p.at.uDark, shot.look.dark)
    gl!.uniform3fv(p.at.uBg, shot.look.bg)
    gl!.uniform3fv(p.at.uGlow, shot.look.glow.flat())
    gl!.uniform3fv(p.at.uHorizon, shot.horizon ?? [0, 1, 0])
    gl!.uniform2fv(p.at.uMelt, shot.melt ?? NO_MELT)
    gl!.uniform1f(p.at.uTop, shot.top ?? 0)
  }

  function spots(list: Spot[], shot: Shot, vp: Float32Array, right: Vec3, up: Vec3, add: boolean) {
    if (!list.length) return
    const data = new Float32Array(list.length * SPOT_FLOATS)
    list.forEach((s, i) => data.set([...s.at, s.power, s.size[0], s.size[1], s.flat ? 1 : 0, 0, ...s.color], i * SPOT_FLOATS))
    gl!.useProgram(spotP.id)
    gl!.uniformMatrix4fv(spotP.at.uVP, false, vp)
    gl!.uniform3fv(spotP.at.uRight, right)
    gl!.uniform3fv(spotP.at.uUp, up)
    gl!.uniform1f(spotP.at.uAdd, add ? 1 : 0)
    const [, y, , h] = shot.view
    gl!.uniform2fv(spotP.at.uEdge, (shot.melt ?? NO_MELT).map((v) => y + v * h))
    gl!.bindVertexArray(spotVao)
    gl!.bindBuffer(gl!.ARRAY_BUFFER, spotBuffer)
    gl!.bufferData(gl!.ARRAY_BUFFER, data, gl!.DYNAMIC_DRAW)
    gl!.enable(gl!.BLEND)
    gl!.blendFunc(gl!.ONE, gl!.ONE_MINUS_SRC_ALPHA)
    gl!.depthMask(false)
    gl!.drawArraysInstanced(gl!.TRIANGLE_STRIP, 0, 4, list.length)
    gl!.depthMask(true)
    gl!.disable(gl!.BLEND)
  }

  // 小核的零件，尺寸照着 kit/Mascot.vue 的 120 × 120 画布量，36 个单位 = 世界里的 1。
  const u = (v: number) => v / 36
  const COLOR = {
    metal: hex('#CBD5E1'), metalLow: hex('#94A3B8'), screen: hex('#0B1220'), screenTop: hex('#1E293B'), white: hex('#FFFFFF'),
    helmet: hex('#FBBF24'), brim: hex('#F59E0B'), visor: hex('#22D3EE'),
  }
  /** 三种装扮：身体上下两头的颜色、眼睛、天线灯，和 kit/Mascot.vue 一致。 */
  const OUTFIT: Record<Robot['outfit'], { top: Rgb; low: Rgb; led: Rgb; lamp: Rgb }> = {
    default: { top: hex('#F0FDFA'), low: hex('#99F6E4'), led: hex('#5EEAD4'), lamp: hex('#F59E0B') },
    helmet: { top: hex('#FFF4E5'), low: hex('#FED7AA'), led: hex('#FDBA74'), lamp: hex('#F97316') },
    visor: { top: hex('#DDD6FE'), low: hex('#B8A6FC'), led: hex('#67E8F9'), lamp: hex('#22D3EE') },
  }

  /** 小核和道具的正面是本地的 +z，要朝着镜头（世界的 −z），所以先转半圈，再左右转、前后倾。 */
  function turn(yaw: number, lean: number) {
    const cy = Math.cos(yaw)
    const sy = Math.sin(yaw)
    const cl = Math.cos(lean)
    const sl = Math.sin(lean)
    gl!.uniformMatrix3fv(partP.at.uTurn, false, [-cy, 0, sy, -sy * sl, cl, -cy * sl, -sy * cl, -sl, -cy * cl])
  }

  function piece(at: Vec3, half: Vec3, round: Vec3 | number, a: Rgb, b: Rgb = a, kind = 0, gloss = 0.35) {
    const p = partP
    gl!.uniform3fv(p.at.uAt, at)
    gl!.uniform3fv(p.at.uHalf, half)
    gl!.uniform3fv(p.at.uRound, typeof round === 'number' ? [round, round, round] : round)
    gl!.uniform3fv(p.at.uA, a)
    gl!.uniform3fv(p.at.uB, b)
    gl!.uniform1f(p.at.uKind, kind)
    gl!.uniform1f(p.at.uGloss, gloss)
    gl!.drawElements(gl!.TRIANGLES, part.index.length, gl!.UNSIGNED_SHORT, 0)
  }

  function prop(o: Prop) {
    turn(o.yaw ?? 0, o.tilt ?? 0)
    gl!.uniform3fv(partP.at.uRoot, o.at)
    gl!.uniform3f(partP.at.uScale, 1, 1, 1)
    gl!.uniform1f(partP.at.uFloor, -99)
    piece([0, 0, 0], o.half, o.round, o.color, o.low, o.glow ? 3 : 0, o.gloss)
  }

  function robot(r: Robot) {
    const p = partP
    turn(r.yaw, r.lean)
    gl!.uniform3fv(p.at.uRoot, r.at)
    gl!.uniform3f(p.at.uScale, r.scale * (1 + r.squash * 0.5), r.scale * (1 - r.squash), r.scale * (1 + r.squash * 0.5))
    gl!.uniform1f(p.at.uFloor, r.at[1])
    gl!.uniform4f(p.at.uFace, r.look[0], r.look[1], r.open, r.smile)
    const c = COLOR
    const { top, low, led, lamp } = OUTFIT[r.outfit]
    gl!.uniform3fv(p.at.uLed, led)
    for (const side of [-1, 1]) {
      piece([side * u(13), u(6), 0], [u(7.5), u(7), u(11)], u(5), c.metal, c.metalLow)
      for (const y of [57.5, 45.5, 33.5]) piece([side * u(40), u(y), 0], [u(7), u(3), u(4)], u(2.8), c.metal, c.metalLow, 0, 0.6)
    }
    piece([0, u(47), 0], [u(36), u(39), u(27)], [u(20), u(20), u(17)], top, low, 0, 0.5)
    piece([0, u(54), u(26.6)], [u(27.5), u(19.5), u(3.6)], [u(11), u(11), u(2.6)], c.screenTop, c.screen, 1, 1)
    piece([0, u(23), u(26)], [u(11), u(7), u(2)], [u(3.5), u(3.5), u(1.8)], c.white, c.white, 2, 0.4)
    if (r.outfit === 'helmet') {
      piece([0, u(84), 0], [u(36), u(15), u(28)], [u(30), u(14.5), u(24)], c.helmet, c.brim, 0, 0.7)
      piece([0, u(77), u(3)], [u(41), u(3.4), u(33)], [u(22), u(3.2), u(20)], c.helmet, c.brim, 0, 0.7)
    }
    // 天线从头顶伸出来；戴安全帽时从帽顶伸出来。
    const mast = r.outfit === 'helmet' ? 8 : 0
    piece([0, u(90 + mast), 0], [u(1.4), u(7), u(1.4)], u(1.3), c.metal, c.metalLow)
    piece([0, u(99 + mast), 0], [u(5), u(5), u(5)], u(4.95), lamp, undefined, 3)
    if (r.outfit === 'visor') {
      // 镜片是半透明的，放在最后画，叠在脸上。
      gl!.enable(gl!.BLEND)
      gl!.blendFunc(gl!.ONE, gl!.ONE_MINUS_SRC_ALPHA)
      gl!.enable(gl!.CULL_FACE)
      piece([0, u(58), u(29)], [u(31), u(10.5), u(3.4)], [u(10), u(10), u(3)], c.visor, c.visor, 4, 1)
      gl!.disable(gl!.CULL_FACE)
      gl!.disable(gl!.BLEND)
    }
  }

  return {
    tiles,
    free(set) {
      for (const p of set.parts) gl.deleteVertexArray(p.vao)
      for (const b of set.buffers) gl.deleteBuffer(b)
      gl.deleteTexture(set.texture)
    },
    begin(width, height) {
      if (gl.isContextLost()) return false
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
      }
      gl.disable(gl.SCISSOR_TEST)
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      return true
    },
    draw(shot) {
      const [x, y, w, h] = shot.view
      gl.viewport(x, y, w, h)
      const vp = viewProjection(shot.camera, w / h)
      const f = normalize(sub(shot.camera.target, shot.camera.eye))
      const right = normalize(cross([0, 1, 0], f))
      const up = cross(f, right)

      if (shot.horizon) {
        gl.useProgram(skyP.id)
        skyUniforms(skyP, shot)
        gl.disable(gl.DEPTH_TEST)
        gl.bindVertexArray(emptyVao)
        gl.drawArrays(gl.TRIANGLES, 0, 3)
      }
      gl.enable(gl.DEPTH_TEST)
      if (shot.under) spots(shot.under, shot, vp, right, up, false)

      const { field } = shot.tiles
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, shot.tiles.texture)
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, field.cols, field.rows, gl.RGBA, gl.FLOAT, shot.tiles.state)
      for (const p of shot.floor === undefined ? [tileP] : [tileP, floorP]) {
        gl.useProgram(p.id)
        skyUniforms(p, shot)
        gl.uniformMatrix4fv(p.at.uVP, false, vp)
        gl.uniform3fv(p.at.uEye, shot.camera.eye)
        gl.uniform3fv(p.at.uSun, shot.sun)
        gl.uniform2fv(p.at.uFog, shot.fog)
        gl.uniform3fv(p.at.uBox, shot.box)
        gl.uniform2i(p.at.uSize, field.cols, field.rows)
        gl.uniform4f(p.at.uGrid, field.group[0], field.group[1], field.gap, shot.shadowSteps)
        gl.uniform2fv(p.at.uOrigin, field.origin)
        gl.uniform4fv(p.at.uBlob, shot.blob ?? [0, 0, 1, 0])
        gl.uniform1i(p.at.uState, 0)
        gl.uniform1f(p.at.uClear, shot.clear ?? 0)
        if (p === tileP) {
          gl.enable(gl.CULL_FACE)
          for (const t of shot.tiles.parts) {
            gl.bindVertexArray(t.vao)
            gl.drawElementsInstanced(gl.TRIANGLES, t.size, gl.UNSIGNED_SHORT, 0, t.count)
          }
          gl.disable(gl.CULL_FACE)
        } else {
          const [x0, z0] = field.origin
          gl.uniform4f(p.at.uArea, x0 - 1, z0 - 1, 1 - x0, z0 + field.rows + Math.floor(field.rows / field.group[1]) * field.gap + 1)
          gl.uniform1f(p.at.uFloorY, shot.floor!)
          gl.bindVertexArray(emptyVao)
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
        }
      }
      if (shot.robots?.length || shot.props?.length) {
        gl.useProgram(partP.id)
        skyUniforms(partP, shot)
        gl.uniformMatrix4fv(partP.at.uVP, false, vp)
        gl.uniform3fv(partP.at.uEye, shot.camera.eye)
        gl.uniform3fv(partP.at.uSun, shot.sun)
        gl.bindVertexArray(partVao)
        for (const o of shot.props ?? []) prop(o)
        for (const r of shot.robots ?? []) robot(r)
      }
      if (shot.over) spots(shot.over, shot, vp, right, up, shot.look.dark > 0.5)
      gl.bindVertexArray(null)
    },
    destroy() {
      closed = true
      gl.getExtension('WEBGL_lose_context')?.loseContext()
    },
  }
}

<script setup lang="ts">
/**
 * 3-8 探索一「一条 WMMA：谁拿着哪个数」（关卡自己的 scenes，不用登记组件）。
 *
 * 一条 v_wmma_f32_16x16x16_f16 的 A（M × K）、B（K × N）、C / D（M × N）画成三张 16 × 16 的格子，摆成矩阵乘的样子：A 在左下，
 * B 在右上，D 在右下。选一个 lane（步进器，或者在格子上点一下），它拿着的数涂上颜色，格子里写在第几个 VGPR；
 * 另一半在 lane ± 16 的，涂浅色。D 的格子可以用方向键走：走到哪一格，lane 就换成拿着这一格的那个。
 * HIP 版多一个旋钮：K 按 GPUOpen 的写法（Notebook 用的）编号，还是按 ISA 7.12.2 节的表；D 不跟着变。
 * Triton 版的旋钮是照写（A 当 A），还是编译器的写法：A、B 对调（isTranspose = true），C 的排法换成一个 lane 拿一行。
 * 图只是画面（aria-hidden），每一样都有文字写同样的事（寄存器清单和下面的一句话）。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { LANES, SIZE, abSlot, cSlot, kRangeText, laneHolds, type KOrder, type Route } from '../matrix.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`
const readoutId = `${uid}-readout`

const lane = ref(19)
const order = ref<KOrder>('gpuopen')
const arrange = ref<'plain' | 'transposed'>('plain')
const cursor = ref({ r: 10, c: 3 })

const ORDER_OPTIONS = [
  { value: 'gpuopen', label: 'GPUOpen 的写法' },
  { value: 'isa', label: 'ISA 7.12.2 节的表' },
]
const ARRANGE_OPTIONS = [
  { value: 'plain', label: '照写：$A B$' },
  { value: 'transposed', label: '对调：$B^{\\top} A^{\\top}$' },
]

/** Triton 编出来的每个 lane 拿 K 方向连着的 8 个数（kWidth = 8），同 GPUOpen 的写法。 */
const kOrder = computed<KOrder>(() => (props.route === 'hip' ? order.value : 'gpuopen'))
const transposed = computed(() => props.route === 'triton' && arrange.value === 'transposed')
const partner = computed(() => (lane.value + 16) % LANES)
const mine = computed(() => laneHolds(lane.value, kOrder.value, transposed.value))
const theirs = computed(() => laneHolds(partner.value, kOrder.value, transposed.value))

// ── 画面：A 在左下、B 在右上、D 在右下；左上角空着写算式 ──
const CELL = 12
const G = SIZE * CELL
const GAP = 26
const M = 16
const ORIGIN = { a: { x: M, y: M + G + GAP }, b: { x: M + G + GAP, y: M }, c: { x: M + G + GAP, y: M + G + GAP } }
const VIEW = `0 0 ${M + 2 * G + GAP + 2} ${M + 2 * G + GAP + 18}`
const IDX = Array.from({ length: SIZE }, (_, x) => x)
const KEYS = ['a', 'b', 'c'] as const
const TICKS = [0, 4, 8, 12, 15]

type Mark = { vgpr: number | null; kind: 'mine' | 'theirs' | '' }
const grid = (cells: { row: number; col: number; vgpr: number }[], other: { row: number; col: number }[]) => {
  const marks: Mark[][] = IDX.map(() => IDX.map(() => ({ vgpr: null, kind: '' })))
  for (const o of other) marks[o.row][o.col] = { vgpr: null, kind: 'theirs' }
  for (const m of cells) marks[m.row][m.col] = { vgpr: m.vgpr, kind: 'mine' }
  return marks
}
const marks = computed(() => ({
  a: grid(mine.value.a.map((h) => ({ row: h.row, col: h.col, vgpr: h.slot.vgpr })), theirs.value.a),
  b: grid(mine.value.b.map((h) => ({ row: h.row, col: h.col, vgpr: h.slot.vgpr })), theirs.value.b),
  c: grid(mine.value.c, theirs.value.c),
}))

// ── 文字：寄存器清单、这一 lane 的一句话、光标那一格 ──
const cName = computed(() => (props.route === 'triton' ? 'C' : 'D'))
const half = (h: 0 | 1) => (h === 0 ? '低' : '高')

const registers = computed(() => {
  const vgprs = (held: typeof mine.value.a, name: 'A' | 'B') => {
    const rows: string[] = []
    for (let v = 0; v < 4; v++) {
      const two = held.filter((h) => h.slot.vgpr === v)
      rows.push(`v${v} = ${two.map((h) => `${name}[${h.row}][${h.col}]（${half(h.slot.half)} 16 位）`).join('、')}`)
    }
    return rows
  }
  return [
    { name: 'A', what: '4 个 VGPR，每个装 2 个 FP16', items: vgprs(mine.value.a, 'A') },
    { name: 'B', what: '4 个 VGPR，每个装 2 个 FP16', items: vgprs(mine.value.b, 'B') },
    { name: cName.value, what: '8 个 VGPR，每个装 1 个 FP32', items: mine.value.c.map((h) => `v${h.vgpr} = ${cName.value}[${h.row}][${h.col}]`) },
  ]
})

const laneText = computed(() => {
  const { a, b, c } = mine.value
  const i = a[0].row
  const ks = kRangeText(a.map((h) => h.col))
  const rows = c.map((h) => h.row)
  const cols = c.map((h) => h.col)
  const cPart = transposed.value
    ? `$C$ 的第 ${rows[0]} 行、第 ${Math.min(...cols)}–${Math.max(...cols)} 列：这一行上连着的 8 个数，第 $e$ 个 VGPR 是第 $${Math.min(...cols)} + e$ 列`
    : `$${cName.value}$ 的第 ${cols[0]} 列、第 ${Math.min(...rows)}–${Math.max(...rows)} 行，第 $e$ 个 VGPR 是第 $${Math.min(...rows)} + e$ 行`
  return `lane ${lane.value} 拿 $A$ 的第 ${i} 行、$K$ 的${ks}，$B$ 的第 ${b[0].col} 列、$K$ 的${ks}；${cPart}。同一行（列）的另一半在 lane ${partner.value}。`
})

const orderText = computed(() => {
  if (props.route === 'hip') {
    return order.value === 'isa'
      ? 'ISA 的表给 $K$ 的编号是交错的：lane 0–15 拿第 0–3、8–11 个。$A$、$B$ 都按它放，算出来的 $D$ 和 GPUOpen 的写法一模一样：$K$ 是求和的下标，乘的两边对上就行。$D$ 的格子一个也没变。'
      : 'GPUOpen 的写法：lane $i$ 拿前 8 个 $K$，lane $i + 16$ 拿后 8 个；Notebook 的 `one_wmma` 就这样读。换成 ISA 的表看看哪些格子变了。'
  }
  return transposed.value
    ? '$A$、$B$ 对调以后，指令的第一个源操作数是 $B$（$B^{\\top}$），第二个是 $A$，算出来的是 $C^{\\top}$。每个 lane 手里的 $A$、$B$ 还是那几个数；变的是 $C$：一个 lane 拿一行上连着的 8 个数，转成 FP16 是 16 字节，写回去一条就够。'
    : '照写时 $C$ 按列分：一个 lane 拿一列上的 8 个数，在显存里相邻两个相隔 $N$ 个，写回去要 8 次。换成「对调」看看 Triton 编出来的排法。'
})

const cursorText = computed(() => {
  const { r, c } = cursor.value
  const s = cSlot(transposed.value, r, c)
  return `格子 \`${cName.value}[${r}][${c}]\` 在 lane ${s.lane} 的 \`v${s.vgpr}\`。`
})

// ── 操作：步进器、点格子、在 D 上用方向键走 ──

// 换「谁当 A」时 lane 不动、A、B 不变，光标跟着这个 lane 的同一个 VGPR 走：照写时的 C[r][c] 对调后变成 C[c][r]。
watch(transposed, (now, before) => {
  const old = cSlot(before, cursor.value.r, cursor.value.c)
  const vgpr = old.lane === lane.value ? old.vgpr : 0
  const cell = laneHolds(lane.value, kOrder.value, now).c.find((h) => h.vgpr === vgpr)
  if (cell) cursor.value = { r: cell.row, c: cell.col }
})

function pickC(r: number, c: number) {
  cursor.value = { r, c }
  lane.value = cSlot(transposed.value, r, c).lane
}

function pickA(i: number, k: number) {
  lane.value = abSlot(kOrder.value, i, k).lane
}

function pickB(k: number, j: number) {
  lane.value = abSlot(kOrder.value, j, k).lane
}

const STEP: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }

function onKey(event: KeyboardEvent) {
  const step = STEP[event.key]
  let { r, c } = cursor.value
  if (step) {
    r = (r + step[0] + SIZE) % SIZE
    c = (c + step[1] + SIZE) % SIZE
  } else if (event.key === 'Home') {
    c = 0
  } else if (event.key === 'End') {
    c = SIZE - 1
  } else {
    return
  }
  event.preventDefault()
  pickC(r, c)
}
</script>

<template>
  <section class="wl" :aria-labelledby="titleId">
    <header class="wl__head">
      <span class="wl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="wl__title">一条 WMMA：谁拿着哪个数</strong>
      <span class="wl__tag">排法照 ISA 7.12.2 节 · {{ route === 'hip' ? 'HIP 写法' : 'Triton 编出来的' }}</span>
    </header>
    <p class="wl__rules">
      v_wmma_f32_16x16x16_f16：<RichText text="$A$、" /><RichText text="$B$" /> 是 16 × 16 的 FP16，<RichText text="$C$、" /><RichText text="$D$" /> 是 FP32，一个 wave 的 32 个 lane 一起算 <RichText text="$D = A B + C$。" />选一个 lane，看它手里拿着哪几个数；格子里的数字是它放在这个 lane 的第几个 VGPR。
    </p>

    <div class="wl__knobs">
      <Knob label="看哪个 lane" code="threadIdx.x" :min="0" :max="31" v-model="lane" />
      <Knob v-if="route === 'hip'" label="$K$ 怎样编号" :options="ORDER_OPTIONS" v-model="order" />
      <Knob v-else label="谁当 $A$" code="isTranspose" :options="ARRANGE_OPTIONS" v-model="arrange" />
    </div>

    <div
      class="wl__fig"
      tabindex="0"
      role="group"
      :aria-label="`${cName} 的 16 × 16 个格子：方向键换一格，Home、End 跳到这一行两头；自动切到拿着这一格的 lane`"
      :aria-describedby="readoutId"
      @keydown="onKey"
    >
      <svg :viewBox="VIEW" class="wl__svg" aria-hidden="true">
        <text :x="M + G / 2" :y="M + G / 2 - 8" class="wl__formula hg-tex-main"><tspan class="hg-tex-letter">D</tspan> = <tspan class="hg-tex-letter">AB</tspan> + <tspan class="hg-tex-letter">C</tspan></text>
        <text v-if="transposed" :x="M + G / 2" :y="M + G / 2 + 12" class="wl__hint">指令算的是 <tspan class="wl__transposed"><tspan v-for="(letter, i) in ['C', 'B', 'A']" :key="letter"><tspan class="hg-tex-letter" :dy="i ? 4 : 0">{{ letter }}</tspan><tspan class="hg-tex-sup" dy="-4">⊤</tspan><tspan v-if="i === 0" class="hg-tex-main" dy="4"> = </tspan></tspan></tspan></text>
        <text v-else :x="M + G / 2" :y="M + G / 2 + 10" class="wl__hint">16 × 16 × 16，4096 次乘加</text>

        <g v-for="key in KEYS" :key="key" :class="`wl__grid is-${key}`">
          <template v-for="r in IDX" :key="r">
            <g v-for="c in IDX" :key="c" class="wl__cell" :class="marks[key][r][c].kind && `is-${marks[key][r][c].kind}`"
              @click="key === 'a' ? pickA(r, c) : key === 'b' ? pickB(r, c) : pickC(r, c)">
              <rect :x="ORIGIN[key].x + c * CELL" :y="ORIGIN[key].y + r * CELL" :width="CELL" :height="CELL" />
              <text v-if="marks[key][r][c].vgpr !== null" :x="ORIGIN[key].x + c * CELL + CELL / 2" :y="ORIGIN[key].y + r * CELL + CELL / 2 + 3"
                class="wl__num">{{ marks[key][r][c].vgpr }}</text>
            </g>
          </template>
        </g>
        <rect class="wl__cursor" :x="ORIGIN.c.x + cursor.c * CELL" :y="ORIGIN.c.y + cursor.r * CELL" :width="CELL" :height="CELL" />

        <text :x="ORIGIN.a.x" :y="ORIGIN.a.y + G + 13" class="wl__label is-start"><tspan class="hg-tex-letter">A</tspan>（行 × <tspan class="hg-tex-letter">K</tspan>）</text>
        <text :x="ORIGIN.b.x - 16" :y="ORIGIN.b.y + 30" class="wl__label is-end"><tspan class="hg-tex-letter">B</tspan>（<tspan class="hg-tex-letter">K</tspan> × 列）</text>
        <text :x="ORIGIN.c.x" :y="ORIGIN.c.y + G + 13" class="wl__label is-start"><tspan class="hg-tex-letter">{{ cName }}</tspan>（行 × 列）</text>
        <text v-for="t in TICKS" :key="`ar${t}`" :x="M - 3" :y="ORIGIN.a.y + t * CELL + 9" class="wl__tick is-end">{{ t }}</text>
        <text v-for="t in TICKS" :key="`bc${t}`" :x="ORIGIN.b.x + t * CELL + CELL / 2" :y="M - 4" class="wl__tick">{{ t }}</text>
        <text v-for="t in TICKS" :key="`bk${t}`" :x="ORIGIN.b.x - 3" :y="ORIGIN.b.y + t * CELL + 9" class="wl__tick is-end">{{ t }}</text>
        <text v-for="t in TICKS" :key="`ak${t}`" :x="ORIGIN.a.x + t * CELL + CELL / 2" :y="ORIGIN.a.y - 3" class="wl__tick">{{ t }}</text>
      </svg>
      <p class="wl__legend">
        <span><i class="wl__swatch is-mine" aria-hidden="true" />lane {{ lane }} 拿的（数字是第几个 VGPR）</span>
        <span><i class="wl__swatch is-theirs" aria-hidden="true" />lane {{ partner }} 拿的另一半</span>
        <span><i class="wl__swatch is-cursor" aria-hidden="true" /><RichText :text="`$${cName}$`" /> 上选中的格子</span>
      </p>
    </div>

    <ul class="wl__regs" :aria-label="`lane ${lane} 的寄存器`">
      <li v-for="reg in registers" :key="reg.name" class="wl__reg">
        <strong><RichText :text="`$${reg.name}$`" /></strong><small>{{ reg.what }}</small>
        <span class="wl__chips"><code v-for="item in reg.items" :key="item">{{ item }}</code></span>
      </li>
    </ul>

    <p :id="readoutId" class="wl__readout" aria-live="polite"><RichText :text="cursorText + laneText" /></p>
    <p class="wl__note"><RichText :text="orderText" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4 到 3-7 的场景。 */
.wl {
  display: flex;
  flex-direction: column;
  gap: 14px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.wl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.wl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.wl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.wl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.wl__rules,
.wl__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.wl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.wl__fig {
  display: flex;
  flex-direction: column;
  gap: 8px;
  align-items: center;
  border-radius: var(--hg-radius-control);
}

.wl__fig:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 4px;
}

.wl__svg {
  width: 100%;
  max-width: 440px;
  height: auto;
}

.wl__cell {
  cursor: pointer;
}

.wl__cell rect {
  fill: var(--hg-surface-2);
  stroke: var(--hg-border);
  stroke-width: 0.6;
}

.wl__grid.is-a .wl__cell.is-mine rect {
  fill: var(--hg-group-1);
}

.wl__grid.is-b .wl__cell.is-mine rect {
  fill: var(--hg-group-2);
}

.wl__grid.is-c .wl__cell.is-mine rect {
  fill: var(--hg-group-3);
}

.wl__grid.is-a .wl__cell.is-theirs rect {
  fill: var(--hg-group-1-soft);
}

.wl__grid.is-b .wl__cell.is-theirs rect {
  fill: var(--hg-group-2-soft);
}

.wl__grid.is-c .wl__cell.is-theirs rect {
  fill: var(--hg-group-3-soft);
}

.wl__num {
  fill: #fff;
  font-family: var(--hg-font-mono);
  font-size: 7.5px;
  font-weight: 700;
  text-anchor: middle;
  pointer-events: none;
}

.wl__cursor {
  fill: none;
  stroke: var(--hg-ink);
  stroke-width: 2;
  pointer-events: none;
}

.wl__formula {
  fill: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
  text-anchor: middle;
}

.wl__hint {
  fill: var(--hg-ink-2);
  font-size: 9px;
  text-anchor: middle;
}

.wl__label {
  fill: var(--hg-ink-2);
  font-size: 10px;
  font-weight: 700;
}

.wl__label.is-start {
  text-anchor: start;
}

.wl__label.is-end {
  text-anchor: end;
}

.wl__tick {
  fill: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 7px;
  text-anchor: middle;
}

.wl__tick.is-end {
  text-anchor: end;
}

.wl__legend {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 4px 16px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
}

.wl__legend span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.wl__swatch {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 2px;
}

.wl__swatch.is-mine {
  background: linear-gradient(90deg, var(--hg-group-1) 33%, var(--hg-group-2) 33% 66%, var(--hg-group-3) 66%);
}

.wl__swatch.is-theirs {
  background: linear-gradient(90deg, var(--hg-group-1-soft) 33%, var(--hg-group-2-soft) 33% 66%, var(--hg-group-3-soft) 66%);
}

.wl__swatch.is-cursor {
  border: 2px solid var(--hg-ink);
}

.wl__regs {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.wl__reg {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 8px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 13px;
}

.wl__reg small {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.wl__chips {
  display: flex;
  flex-basis: 100%;
  flex-wrap: wrap;
  gap: 4px 6px;
}

.wl__chips code {
  font-size: 12px;
  overflow-wrap: anywhere;
}

.wl__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

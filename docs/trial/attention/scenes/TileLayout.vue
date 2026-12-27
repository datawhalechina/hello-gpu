<script setup lang="ts">
/**
 * 3-9 探索三「分块：一组 query 一起读 K、V」里的「S 的一块放在哪」（关卡自己的 scenes，不用登记组件）。
 *
 * 一条 WMMA 算 S 的一块：16 个 query（行）× 16 个 key（列）。两条路线算的都是 Sᵀ = K·Qᵀ（HIP 照这样写，Triton 的 TTGIR 写
 * isTranspose = true），所以第 i 个 query 的 16 个分数在 lane i（前 8 个 key）和 lane i + 16（后 8 个）手里（attention.ts 的
 * scoreSlot，ISA 7.12.2 节）。旋钮一选看哪一步：算分数、合一行的最大值（和 lane ± 16 换一次）、换成 FP16 当乘 V 那条 WMMA 的
 * 输入（weightSlot：还在同一个 lane，第几个数也不变）；旋钮二选看哪个 query，也可以在格子上用方向键走。每一步下面写编译样例
 * （参考机器上编的）里那一行编出的指令。图只是画面（aria-hidden），同样的事在下面的文字里都有。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  HIP_LINES, TILE, TRITON_LAYOUT, TRITON_LINES, exchanges, opCount, opsStarting, scoreSlot, weightSlot, type Route,
} from '../attention.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`
const readoutId = `${uid}-readout`

type Stage = 'scores' | 'max' | 'feed'
const STAGES: { value: Stage; label: string }[] = [
  { value: 'scores', label: '① 算分数' },
  { value: 'max', label: '② 求一行的最大值' },
  { value: 'feed', label: '③ 当乘 $V$ 的输入' },
]
const stage = ref<Stage>('scores')
const cursor = ref({ q: 3, k: 10 })
const query = computed({
  get: () => cursor.value.q,
  set: (q: number) => { cursor.value = { q, k: cursor.value.k } },
})

const IDX = Array.from({ length: TILE }, (_, x) => x)
const CELL = 17
const M = { left: 52, top: 22 }
const G = TILE * CELL
const VIEW = `0 0 ${M.left + G + 8} ${M.top + G + 26}`

const lanes = computed(() => [query.value, query.value + 16])
const slot = computed(() => scoreSlot(cursor.value.q, cursor.value.k))
const fp16 = computed(() => weightSlot(cursor.value.q, cursor.value.k))

const TR16 = '16×16 · 1 个 wave' as const
const hip = HIP_LINES.tile16
const tri = TRITON_LINES[TR16]

/** 每一步：这条路线写的那一行、样例里编出的指令。 */
const step = computed(() => {
  if (props.route === 'hip') {
    return {
      scores: {
        code: 's = wmma(*(const half8*)(k + (j + i) * D + 16 * c + 8 * h), qf[c], s)',
        text: `$A$ 是 $K$ 的 16 行（16 个 key × 16 维），$B$ 是 $Q^\\top$（16 维 × 16 个 query），算的是 $S^\\top = KQ^\\top$。$d = 64$ 分 4 份，样例里这一行是 ${opCount(hip.scores, 'global_load_b128')} 条 \`global_load_b128\` 和 ${opsStarting(hip.scores, 'v_wmma')} 条 \`v_wmma_f32_16x16x16_f16\`。`,
      },
      max: {
        code: 'mx = fmaxf(mx, __shfl_xor(mx, 16))',
        text: `每个 lane 先在自己的 8 个分数里取最大，再用 \`__shfl_xor(x, 16)\` 和对面的 lane 换一次：样例里这一行 ${exchanges(hip.max)} 条 \`ds_bpermute_b32\`。指数和也一样，在权重那一行。`,
      },
      feed: {
        code: 'p[e] = expf(s[e] - mx) … acc[c] = wmma(vt, p, acc[c] * alpha)',
        text: `8 个 FP32 的权重换成 8 个 FP16（样例：${opCount(hip.weights, 'v_cvt_f16_f32_e32')} 条 \`v_cvt_f16_f32\`），装进 4 个 VGPR，就是 $O^\\top = V^\\top P^\\top$ 那条 WMMA 的 $B$：$B$ 的第 $i$ 列也在 lane $i$ 和 $i + 16$。权重一个也不用换 lane。`,
      },
    }[stage.value]
  }
  const convert = TRITON_LAYOUT.convert
  return {
    scores: {
      code: 'tl.dot(q, tl.trans(k))',
      text: `TTGIR 写着 \`isTranspose = ${TRITON_LAYOUT.isTranspose}\`：编译器把 $A$、$B$ 对调，算的也是 $S^\\top = KQ^\\top$。16 × 16、1 个 wave 的样例里这一行是 ${opsStarting(tri.scores, 'v_wmma')} 条 \`v_wmma_f32_16x16x16_f16\`，$K$ 先放进 LDS（\`ds_store_b128\`、\`ds_load_b128\` 各 ${opCount(tri.scores, 'ds_load_b128')} 条）。`,
    },
    max: {
      code: 'mx = tl.maximum(m, tl.max(s, 1))',
      text: `每个 lane 先合自己的 8 个，再在两半个 wave 之间换一次：样例里这一行 ${opCount(tri.max, 'v_permlanex16_b32')} 条 \`v_permlanex16_b32\`（3-6）。\`tl.sum(p, 1)\` 也是一条。`,
    },
    feed: {
      code: 'tl.dot(p.to(v.dtype), v)',
      text: `TTGIR 里一条 \`ttg.convert_layout\` 把 $P$ 从累加的布局换成第一个操作数的布局（\`opIdx = ${convert?.opIdx}\`、\`kWidth = ${convert?.kWidth}\`）。样例里这一行有 ${opCount(tri.values, 'v_cvt_f16_f32_e32')} 条 \`v_cvt_f16_f32\`，在 lane 之间换数的只有 \`tl.sum(p, 1)\` 那 ${exchanges(tri.values)} 条：权重留在原来的 lane 上。`,
    },
  }[stage.value]
})

/** 每一格：属于哪一半（lane 0–15 还是 16–31）、是不是选中的 query、格子里写的数（第几个 VGPR / 第几个 FP16）。 */
const cells = computed(() => IDX.map((q) => IDX.map((k) => {
  const own = q === query.value
  const s = scoreSlot(q, k)
  return { q, k, half: s.lane < 16 ? 'lo' : 'hi', own, num: own ? String(stage.value === 'feed' ? k % 8 : s.vgpr) : '' }
})))

const cellText = computed(() => {
  const { q, k } = cursor.value
  const base = `\`S[${q}][${k}]\`（第 ${q} 个 query 对第 ${k} 个 key）在 lane ${slot.value.lane} 的 v${slot.value.vgpr}（FP32）。`
  if (stage.value !== 'feed') return base
  return `${base}换成权重以后，是 lane ${fp16.value.lane} 的第 ${k % 8} 个 FP16（v${fp16.value.vgpr} 的${fp16.value.half ? '高' : '低'} 16 位）：lane 没变。`
})

const queryText = computed(() => {
  const [a, b] = lanes.value
  return `第 ${query.value} 个 query 的 16 个分数在 lane ${a}（key 0–7）和 lane ${b}（key 8–15）：$m$、$l$ 也只在这两个 lane 上，两边各算一份、一样的数。`
})

const STEP_KEY: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }

function onKey(event: KeyboardEvent) {
  const move = STEP_KEY[event.key]
  let { q, k } = cursor.value
  if (move) {
    q = (q + move[0] + TILE) % TILE
    k = (k + move[1] + TILE) % TILE
  } else if (event.key === 'Home') {
    k = 0
  } else if (event.key === 'End') {
    k = TILE - 1
  } else {
    return
  }
  event.preventDefault()
  cursor.value = { q, k }
}
</script>

<template>
  <section class="tl" :aria-labelledby="titleId">
    <header class="tl__head">
      <span class="tl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tl__title"><RichText text="$S$ 的一块放在哪" /></strong>
      <span class="tl__tag">排法照 ISA 7.12.2 节 · <RichText :text="route === 'hip' ? 'HIP：自己写 $KQ^\\top$' : 'Triton：`isTranspose = true`'" /></span>
    </header>
    <p class="tl__rules">
      一条 WMMA 算 <RichText text="$S$" /> 的一块：16 个 query × 16 个 key，一个 wave 的 32 个 lane 一起算，每个 lane 拿 8 个分数。选中的那一行，格子里写的是这一格在那个 lane 的第几个寄存器。
    </p>

    <div class="tl__knobs">
      <Knob label="看哪一步" :options="STAGES" v-model="stage" />
      <Knob label="看哪个 query" :min="0" :max="TILE - 1" v-model="query" />
    </div>

    <div
      class="tl__fig"
      tabindex="0"
      role="group"
      :aria-label="`S 的一块，16 × 16 个格子：方向键换一格，Home、End 跳到这一行两头`"
      :aria-describedby="readoutId"
      @keydown="onKey"
    >
      <svg :viewBox="VIEW" class="tl__svg" aria-hidden="true">
        <text :x="M.left + G / 4" :y="M.top - 8" class="tl__label">key 0–7</text>
        <text :x="M.left + (3 * G) / 4" :y="M.top - 8" class="tl__label">key 8–15</text>
        <template v-for="row in cells" :key="row[0].q">
          <text :x="M.left - 4" :y="M.top + row[0].q * CELL + CELL / 2 + 3" class="tl__tick" :class="{ 'is-own': row[0].own }">q{{ row[0].q }}</text>
          <g v-for="c in row" :key="c.k" class="tl__cell" :class="[`is-${c.half}`, { 'is-own': c.own }]" @click="cursor = { q: c.q, k: c.k }">
            <rect :x="M.left + c.k * CELL" :y="M.top + c.q * CELL" :width="CELL" :height="CELL" />
            <text v-if="c.num" :x="M.left + c.k * CELL + CELL / 2" :y="M.top + c.q * CELL + CELL / 2 + 3" class="tl__num">{{ c.num }}</text>
          </g>
        </template>
        <path
          v-if="stage === 'max'"
          class="tl__swap"
          :d="`M ${M.left + 4 * CELL} ${M.top + query * CELL + 2} Q ${M.left + 8 * CELL} ${M.top + query * CELL - 14} ${M.left + 12 * CELL} ${M.top + query * CELL + 2}`"
        />
        <rect class="tl__cursor" :x="M.left + cursor.k * CELL" :y="M.top + cursor.q * CELL" :width="CELL" :height="CELL" />
        <text :x="M.left" :y="M.top + G + 16" class="tl__label is-start">左半在 lane 0–15，右半在 lane 16–31</text>
      </svg>
      <p class="tl__legend">
        <span><i class="tl__swatch is-lo" aria-hidden="true" />lane {{ lanes[0] }} 拿的</span>
        <span><i class="tl__swatch is-hi" aria-hidden="true" />lane {{ lanes[1] }} 拿的</span>
        <span><i class="tl__swatch is-cursor" aria-hidden="true" />选中的格子</span>
      </p>
    </div>

    <p class="tl__code" translate="no"><code>{{ step.code }}</code></p>
    <p class="tl__step"><RichText :text="step.text" /></p>
    <p :id="readoutId" class="tl__readout" aria-live="polite"><RichText :text="cellText + queryText" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-8 的 WmmaLayout。 */
.tl {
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

.tl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tl__rules,
.tl__step {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tl__fig {
  display: flex;
  flex-direction: column;
  gap: 8px;
  align-items: center;
  border-radius: var(--hg-radius-control);
}

.tl__fig:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 4px;
}

.tl__svg {
  width: 100%;
  max-width: 380px;
  height: auto;
}

.tl__cell {
  cursor: pointer;
}

.tl__cell rect {
  fill: var(--hg-surface-2);
  stroke: var(--hg-border);
  stroke-width: 0.6;
}

.tl__cell.is-lo rect {
  fill: var(--hg-group-1-soft);
}

.tl__cell.is-hi rect {
  fill: var(--hg-group-2-soft);
}

.tl__cell.is-own.is-lo rect {
  fill: var(--hg-group-1);
}

.tl__cell.is-own.is-hi rect {
  fill: var(--hg-group-2);
}

.tl__num {
  fill: #fff;
  font-family: var(--hg-font-mono);
  font-size: 9px;
  font-weight: 700;
  text-anchor: middle;
  pointer-events: none;
}

.tl__tick {
  fill: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 8px;
  text-anchor: end;
}

.tl__tick.is-own {
  fill: var(--hg-ink);
  font-weight: 700;
}

.tl__label {
  fill: var(--hg-ink-2);
  font-size: 10px;
  font-weight: 700;
  text-anchor: middle;
}

.tl__label.is-start {
  text-anchor: start;
}

.tl__swap {
  fill: none;
  stroke: var(--hg-accent);
  stroke-width: 2;
  stroke-dasharray: 4 3;
}

.tl__cursor {
  fill: none;
  stroke: var(--hg-ink);
  stroke-width: 2;
  pointer-events: none;
}

.tl__legend {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 4px 16px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tl__legend span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.tl__swatch {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 2px;
}

.tl__swatch.is-lo {
  background: var(--hg-group-1);
}

.tl__swatch.is-hi {
  background: var(--hg-group-2);
}

.tl__swatch.is-cursor {
  border: 2px solid var(--hg-ink);
}

.tl__code {
  margin: 0;
  font-size: 13px;
  overflow-wrap: anywhere;
}

.tl__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 640px) {
  .tl {
    padding: 16px;
  }
}
</style>

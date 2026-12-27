<script setup lang="ts">
/**
 * 3-6 探索一「谁拿到谁的数」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：换法（HIP 版是 Notebook 里 exchange 的七种，Triton 版是 exchange_kernel 的四种 tl.gather）和 k（往前第几个、
 * 异或几、取哪个 lane；默认是 Notebook 里写的数，没有 k 的换法不显示）。32 个 lane 排成两行，一行 16 个（DPP 只在一行里取）：
 * 格子里写这个 lane 拿到的是哪个 lane 的数，颜色同 Notebook 里 hg.lanes 的图（同一行、另一行、自己的、没拿到）。规则在
 * waves.ts 的 EXCHANGES。下面写 Notebook 里这一行源码在编译样例（参考机器上编的）里编成了哪条指令。画面 aria-hidden，读数写同样的事。
 */
import { computed, ref, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  EXCHANGES, HIP_SAMPLES, LANES, ROW, TRITON_SAMPLES, exchangeSources, lineOps, opText, sourceCounts, sourceKind,
  type Route,
} from '../waves.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`

const list = computed(() => EXCHANGES[props.route])
const options = computed(() => list.value.map((e) => ({ value: e.id, label: e.label })))
const id = ref(list.value[0].id)
const exchange = computed(() => list.value.find((e) => e.id === id.value) ?? list.value[0])
const k = ref(exchange.value.k?.notebook ?? 0)
// 换一种换法，k 回到 Notebook 里写的数
watch(id, () => { k.value = exchange.value.k?.notebook ?? 0 })

const sources = computed(() => exchangeSources(exchange.value, k.value))
const counts = computed(() => sourceCounts(sources.value))
const rows = computed(() => [0, 1].map((row) => ({
  row,
  cells: sources.value.slice(row * ROW, (row + 1) * ROW).map((source, i) => {
    const lane = row * ROW + i
    return { lane, source, kind: sourceKind(lane, source) }
  }),
})))

const sample = computed(() => (props.route === 'hip' ? HIP_SAMPLES.exchange : TRITON_SAMPLES.exchange))
const ops = computed(() => lineOps(sample.value, exchange.value.marker))

/** 编成的那类指令是什么样的（ISA 的节号见正文）。 */
const WHAT: Record<string, string> = {
  crossbar: '借 LDS 的硬件按下标换：哪两个 lane 都行，不往 LDS 里存，可结果要用 s_wait_dscnt 等回来。',
  dpp: 'DPP：运算指令上的修饰，第一个源操作数从同一行的别的 lane 取，不用等。',
  permlane: '一条向量指令，到另一行去取，不用等。',
  readlane: '把一个 lane 的数读进 SGPR（标量寄存器），整个 wave 共用这一份。',
}
const what = computed(() => (ops.value.length ? WHAT[ops.value[0].class] ?? '' : ''))

const lanesText = (lanes: number[]) => (lanes.length > 6
  ? `${lanes.slice(0, 5).map((l) => `lane ${l}`).join('、')} 等 ${lanes.length} 个`
  : lanes.map((l) => `lane ${l}`).join('、'))
/** 前 k 个 lane：「lane 0」「lane 0–2」。 */
const firstText = (k: number) => (k === 1 ? 'lane 0' : `lane 0–${k - 1}`)
/** Notebook 里写的 k（没有 k 的换法是 null）。 */
const notebookK = computed(() => exchange.value.k?.notebook ?? null)

const readout = computed(() => {
  const { row, other, self, none } = counts.value
  const code = exchange.value.code(k.value)
  const parts = [`${row} 个 lane 从同一行拿`, `${other} 个从另一行拿`]
  if (self) parts.push(`${self} 个拿到自己的`)
  if (none) parts.push(`${none} 个没拿到`)
  let why = ''
  const missing = sources.value.flatMap((s, lane) => (s < 0 ? [lane] : []))
  if (missing.length) {
    why = `${lanesText(missing)} 往前第 ${k.value} 个不在自己这一行：DPP 不跨行，这几个 lane 不写，留着 old（-1）。`
  } else if (exchange.value.id === 'shfl_up' && self) {
    why = `${firstText(k.value)} 往前没有，\`__shfl_up\` 让它们拿自己的（ROCm 的写法），所以 Notebook 里要 \`if (lane >= d)\` 才加。`
  } else if (exchange.value.id === 'gather_prev' && k.value > 1) {
    why = `${firstText(k.value)} 的下标被 \`tl.maximum\` 截成 0，都拿 lane 0 的。`
  }
  const noted = notebookK.value !== null && k.value !== notebookK.value
    ? `Notebook 里写的是 ${notebookK.value}；换了 $k$，编出的还是同一种指令，只是取数的位置变了。`
    : ''
  return `\`${code}\`：${parts.join('，')}。${why}${noted}`
})

const KIND_NAMES = { row: '同一行', other: '另一行', self: '自己的', none: '没拿到' } as const
const cellLabel = (c: { lane: number; source: number; kind: keyof typeof KIND_NAMES }) =>
  `lane ${c.lane}：${c.source < 0 ? '没拿到' : `拿到 lane ${c.source} 的（${KIND_NAMES[c.kind]}）`}`
</script>

<template>
  <section class="lx" :aria-labelledby="titleId">
    <header class="lx__head">
      <span class="lx__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="lx__title">谁拿到谁的数</strong>
      <span class="lx__tag">规则照 ISA · 指令是参考机器上编的</span>
    </header>
    <p class="lx__rules">换数之前，每个 lane 拿出自己的编号（0 到 {{ LANES - 1 }}）；换完拿到几，就是从哪个 lane 来的。{{ ROW }} 个 lane 是一行：上面是 lane 0–{{ ROW - 1 }}，下面是 lane {{ ROW }}–{{ LANES - 1 }}。</p>

    <div class="lx__knobs">
      <Knob label="换法" :options="options" v-model="id" />
      <Knob v-if="exchange.k" :label="exchange.k.name" :min="exchange.k.min" :max="exchange.k.max" v-model="k" />
    </div>

    <p class="lx__code"><code>{{ exchange.code(k) }}</code></p>

    <figure class="lx__figure">
      <div class="lx__rows" aria-hidden="true">
        <div v-for="r in rows" :key="r.row" class="lx__row">
          <span class="lx__row-name">第 {{ r.row + 1 }} 行</span>
          <ol class="lx__cells">
            <li
              v-for="c in r.cells"
              :key="c.lane"
              class="lx__cell"
              :class="`is-${c.kind}`"
              :title="cellLabel(c)"
            >
              <span class="lx__lane">{{ c.lane }}</span>
              <span class="lx__got">{{ c.source < 0 ? '–' : c.source }}</span>
            </li>
          </ol>
        </div>
      </div>
      <figcaption class="lx__legend">
        <span class="lx__key is-row">同一行别的 lane 的</span>
        <span class="lx__key is-other">另一行的</span>
        <span class="lx__key is-self">自己的</span>
        <span class="lx__key is-none">没拿到</span>
        <span class="lx__key-note">小字是 lane 编号，大字是拿到了谁的数。</span>
      </figcaption>
    </figure>

    <p class="lx__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p v-if="ops.length" class="lx__asm">
      Notebook 里这一行<template v-if="notebookK !== null"><RichText :text="`（$k = ${notebookK}$）`" /></template>在参考机器上编成：<code v-for="o in ops" :key="o.op + o.control">{{ opText(o) }}</code>。{{ what }}
    </p>
    <p class="lx__note">两行之间，只有 ds_bpermute、permlanex16 和 readlane 递得过去；DPP 只在一行里取。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-5 的场景。 */
.lx {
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

.lx__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.lx__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.lx__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.lx__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.lx__rules,
.lx__note,
.lx__asm {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.lx__asm code {
  margin-right: 6px;
  overflow-wrap: anywhere;
}

.lx__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.lx__code {
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

.lx__figure {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
}

.lx__rows {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.lx__row {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  align-items: center;
  gap: 8px;
}

.lx__row-name {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.lx__cells {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 3px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.lx__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  margin: 0;
  padding: 2px 0 3px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 6px;
  font-family: var(--hg-font-mono);
  line-height: 1.2;
}

.lx__lane {
  color: var(--hg-ink-3);
  font-size: 10px;
}

.lx__got {
  font-size: 14px;
  font-weight: 700;
}

/* 一行 16 个 lane 在窄屏上折成两排，每排 8 个。 */
@media (max-width: 560px) {
  .lx__row {
    grid-template-columns: minmax(0, 1fr);
    gap: 4px;
  }

  .lx__cells {
    grid-template-columns: repeat(8, minmax(0, 1fr));
  }
}

/* 来源：颜色同 hg.lanes 的图（同一行蓝、另一行橙、自己的灰、没拿到白），走主题的色板。 */
.is-row {
  border-color: var(--hg-group-0);
  background: var(--hg-group-0-soft);
}

.is-other {
  border-color: var(--hg-group-3);
  background: var(--hg-group-3-soft);
}

.is-self {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.is-none {
  border-style: dashed;
  border-color: var(--hg-border-strong);
  background: var(--hg-surface);
  color: var(--hg-ink-3);
}

.lx__legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 12px;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.lx__key {
  padding: 0 8px;
  border: var(--hg-border-width) solid;
  border-radius: 6px;
}

.lx__key-note {
  flex-basis: 100%;
}

.lx__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

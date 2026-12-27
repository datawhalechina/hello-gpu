<script setup lang="ts">
/**
 * 3-5 探索一「一次读几个数」（关卡自己的 scenes，不用登记组件）。
 *
 * 换一种情况，看一圈里每个 lane 从 a 读的那几个 float 落在显存的哪些字节上、用几条读指令读进来：HIP 路线比 add_loop、
 * add4 和地址错开 4 字节时的 add（退回 add_loop），Triton 路线比 add_loop 在对齐、地址错开 4 字节、长度不是 16 的倍数三种
 * 实参下编出的样子。条上一格是一个字节，竖线每 16 字节一条；一个色块是一条读指令给一个 lane 的字节，颜色是这一圈的第几条。
 * 下面的数是 samples.json：Notebook 里的源码在参考机器上为 gfx1201 编出的汇编，用 hg.widths 数出来的。条只是画面
 * （aria-hidden），读数一句话写同样的事。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { ARCH, LANES, WIDTH_CASES, type Route } from '../memory.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`

/** 画出来的显存：从 0 到 144 字节，9 块 16 字节（错开 4 字节时最后一个 lane 伸进第 9 块）；竖线每 16 字节一条，数每 32 字节写一个。 */
const SPAN = 144
const GRID = Array.from({ length: SPAN / 16 + 1 }, (_, i) => i * 16)
const TICKS = GRID.filter((t) => t % 32 === 0)

const cases = computed(() => WIDTH_CASES[props.route])
const options = computed(() => cases.value.map((c) => ({ value: c.id, label: c.label })))
const caseId = ref(WIDTH_CASES[props.route][0].id)
const current = computed(() => cases.value.find((c) => c.id === caseId.value) ?? cases.value[0])

/** 一个 lane 一圈从 a 读几个字节；一条读指令给它几个字节。 */
const laneBytes = computed(() => current.value.perLane * 4)
const pieceBytes = computed(() => laneBytes.value / current.value.pieces)

const pct = (bytes: number) => `${(bytes / SPAN) * 100}%`

/** 画几个 lane：一圈一共 128 字节，一个 lane 4 字节时 32 个，16 字节时 8 个。 */
const lanes = computed(() => {
  const { offset, pieces } = current.value
  const count = 128 / laneBytes.value
  return Array.from({ length: count }, (_, lane) => {
    const start = offset + lane * laneBytes.value
    return {
      lane,
      start,
      // 这个 lane 的几个数跨没跨 16 字节的边界：16 字节一组、起点不是 16 的倍数时跨
      cross: laneBytes.value === 16 && start % 16 !== 0,
      pieces: Array.from({ length: pieces }, (_, j) => j),
      label: count <= 8 || lane % 8 === 0,
    }
  })
})

const loads = computed(() => current.value.row.instructions.filter((i) => i.space === '显存' && i.direction === '读'))

const readout = computed(() => {
  const { row } = current.value
  return `一条读指令一共读 ${LANES} × ${pieceBytes.value} = ${LANES * pieceBytes.value} 字节。每个 lane 同时在路上的读是 ${row.inflight} 字节，一条 SIMD 上只有一个 wave 时一共 ${LANES * row.inflight} 字节。`
})
</script>

<template>
  <section class="lw" :aria-labelledby="titleId">
    <header class="lw__head">
      <span class="lw__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="lw__title">一次读几个数：{{ route === 'hip' ? 'add_loop 和 add4' : 'add_loop 的三种实参' }}</strong>
      <span class="lw__tag">参考机器上编的</span>
    </header>
    <p v-if="route === 'hip'" class="lw__rules">vector add 的一圈：add_loop 每个线程读 <code>a</code>、<code>b</code> 各一个 float，add4 各读一个 float4。下面画的是读 <code>a</code> 的那几条指令；数据来自这份源码在参考机器上为 {{ ARCH }} 编出的汇编。</p>
    <p v-else class="lw__rules">add_loop 取 <code>BLOCK = 128</code>、<code>num_warps = 1</code>：一个 wave 一圈算 128 个数，每个 lane 4 个挨着的。下面画的是读 <code>a</code> 的那几条指令；数据来自同一份源码按三种实参在参考机器上为 {{ ARCH }} 编出的汇编。</p>

    <div class="lw__knobs">
      <Knob label="哪一种" :options="options" v-model="caseId" />
    </div>

    <figure class="lw__figure">
      <div class="lw__strip" aria-hidden="true">
        <span v-for="t in GRID" :key="`g${t}`" class="lw__grid" :style="{ left: pct(t) }" />
        <span v-if="current.offset" class="lw__gap" :style="{ left: '0%', width: pct(current.offset) }" />
        <template v-for="l in lanes" :key="l.lane">
          <span v-if="l.label" class="lw__lane" :style="{ left: pct(l.start) }">{{ l.lane }}</span>
          <span class="lw__group" :class="{ 'is-cross': l.cross }" :style="{ left: pct(l.start), width: pct(laneBytes) }">
            <span
              v-for="j in l.pieces"
              :key="j"
              class="lw__piece"
              :class="`is-i${j}`"
              :style="{ left: `${(j / current.pieces) * 100}%`, width: `${100 / current.pieces}%` }"
            />
          </span>
        </template>
      </div>
      <div class="lw__ticks" aria-hidden="true">
        <span v-for="t in TICKS" :key="`t${t}`" class="lw__tick" :style="{ left: pct(t) }">{{ t }}</span>
      </div>
      <figcaption class="lw__caption">横轴：显存里的字节（竖线每 16 字节一条）；色块上方的数是 lane 号，不同颜色表示这一圈的第几条读指令<template v-if="lanes.some((l) => l.cross)">；虚线框是跨过 16 字节边界的一个 lane</template>。</figcaption>
    </figure>

    <dl class="lw__facts">
      <div>
        <dt>读显存</dt>
        <dd><code>{{ current.row.cells['读显存'] }}</code></dd>
      </div>
      <div>
        <dt>写显存</dt>
        <dd><code>{{ current.row.cells['写显存'] }}</code></dd>
      </div>
      <div>
        <dt>读显存的指令</dt>
        <dd><code v-for="i in loads" :key="i.op">{{ i.op }} ×{{ i.count }}</code></dd>
      </div>
      <div>
        <dt>每个 lane 在路上的读</dt>
        <dd>{{ current.row.inflight }} 字节</dd>
      </div>
    </dl>

    <p class="lw__readout" aria-live="polite"><RichText :text="current.note + readout" /></p>
    <p class="lw__note">表里数的是汇编里写了几条（同 hg.widths），不是执行了几次。在你的卡上，以 Notebook 里 hg.widths 打印的为准。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2 到 3-4 的场景。 */
.lw {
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

.lw__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.lw__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.lw__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.lw__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.lw__rules,
.lw__note,
.lw__caption {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.lw__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.lw__figure {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
}

/* 显存条：上面留一行写 lane 号。 */
.lw__strip {
  position: relative;
  height: 52px;
  border-bottom: var(--hg-border-width) solid var(--hg-border-strong);
}

.lw__grid {
  position: absolute;
  top: 16px;
  bottom: 0;
  width: 1px;
  background: var(--hg-border-strong);
}

.lw__gap {
  position: absolute;
  top: 22px;
  bottom: 4px;
  background: repeating-linear-gradient(135deg, var(--hg-border) 0 2px, transparent 2px 5px);
}

.lw__lane {
  position: absolute;
  top: 0;
  padding-left: 2px;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  line-height: 14px;
}

.lw__group {
  position: absolute;
  top: 22px;
  bottom: 4px;
}

.lw__group.is-cross {
  outline: 2px dashed var(--hg-error);
  outline-offset: 1px;
}

.lw__piece {
  position: absolute;
  top: 0;
  bottom: 0;
  border: 1px solid var(--hg-surface);
  border-radius: 3px;
}

.lw__piece.is-i0 {
  background: var(--hg-group-0);
}

.lw__piece.is-i1 {
  background: var(--hg-group-1);
}

.lw__piece.is-i2 {
  background: var(--hg-group-2);
}

.lw__piece.is-i3 {
  background: var(--hg-group-3);
}

.lw__ticks {
  position: relative;
  height: 16px;
}

.lw__tick {
  position: absolute;
  transform: translateX(-50%);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.lw__tick:first-child {
  transform: none;
}

.lw__facts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(10em, 1fr));
  gap: 8px 16px;
  margin: 0;
}

.lw__facts div {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.lw__facts dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.lw__facts dd {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 8px;
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

.lw__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

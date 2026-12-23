<script setup lang="ts">
/**
 * 3-4 探索一「一条 SIMD 住得下几个 wave」（关卡自己的 scenes，不用登记组件）。
 *
 * 三个旋钮：每个 lane 用几个 VGPR（滑块，1–256）、每组要多少 LDS、每组几个 wave。VGPR、LDS、wave 槽三样各算一遍
 * 一条 SIMD 平均住得下几个 wave，最少的那样就是占用率（occupancy.ts 的 occupancyOf：资源按整组分，参数是本书那张卡的）。
 * 每样资源画一条格子：VGPR 是一条 SIMD 的 1536 个按 24 个一块排成 64 格，LDS 是一个 WGP 的 128 KB 按 1 KB 一块排成
 * 128 格，wave 槽 16 格；颜色是住进来的 wave（或组），灰色是分不出去的零头。格子只是画面（aria-hidden），每一行都有
 * 一句话写同样的数。默认每个 lane 100 个 VGPR，正好是先猜里问的那个数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import {
  BOOK, LDS_GRANULE, LDS_PER_WGP, LIMITER_NAMES, MAX_VGPRS, SGPRS_PER_WAVE, SIMDS_PER_WGP, VGPRS_PER_SIMD, VGPR_GRANULE,
  WAVE_SLOTS, occupancyOf, percentText, wavesText, type Limiter,
} from '../occupancy.ts'

const uid = useId()
const titleId = `${uid}-title`
const vgprId = `${uid}-vgpr`

const LDS_OPTIONS = [0, 8, 16, 32, 48, 64].map((kb) => ({ value: kb, label: kb ? `${kb} KB` : '不要' }))
const WAVE_OPTIONS = [1, 2, 4, 8, 16, 32].map((w) => ({ value: w, label: `${w}（${w * 32} 线程）` }))

const vgpr = ref(100)
const ldsKb = ref(0)
const waves = ref(8)

const r = computed(() => occupancyOf({ vgpr: vgpr.value, wavesPerGroup: waves.value, lds: ldsKb.value * 1024 }))

/** VGPR：一条 SIMD 的格子（每格一块 24 个）。住进来的 wave 轮流两种颜色，按整组放不下的打斜线，零头是灰的。 */
const VGPR_CELLS = VGPRS_PER_SIMD / VGPR_GRANULE
const vgprCells = computed(() => {
  const per = r.value.alloc / VGPR_GRANULE
  const used = r.value.limits.vgpr as number
  return Array.from({ length: VGPR_CELLS }, (_, i) => {
    const wave = Math.floor(i / per)
    if (wave >= r.value.vgprWaves) return 'is-spare'
    return wave >= used ? 'is-lost' : wave % 2 ? 'is-b' : 'is-a'
  })
})

/** LDS：一个 WGP 的格子（每格 1 KB）。每组占连续的几格，轮流两种颜色。 */
const LDS_CELLS = LDS_PER_WGP / LDS_GRANULE
const ldsCells = computed(() => {
  const blocks = r.value.ldsBlocks
  const groups = r.value.groups.lds ?? 0
  return Array.from({ length: LDS_CELLS }, (_, i) => {
    if (!blocks) return 'is-free'
    const group = Math.floor(i / blocks)
    return group >= groups ? 'is-spare' : group % 2 ? 'is-b' : 'is-a'
  })
})

/** wave 槽：一条 SIMD 的 16 格，住进来的 wave 填满几格；平均数不是整数时，最后一格填一半。 */
const slotCells = computed(() => Array.from({ length: WAVE_SLOTS }, (_, i) => {
  const left = r.value.waves - i
  return left >= 1 ? 'is-a' : left > 0 ? 'is-half' : 'is-free'
}))

const isLimiter = (key: Limiter) => r.value.limiter.includes(key)

const vgprText = computed(() => {
  const { alloc, vgprWaves, groups, limits } = r.value
  const head = `每个 lane ${vgpr.value} 个，按 ${VGPR_GRANULE} 个一块分到 ${alloc} 个。一条 SIMD ${VGPRS_PER_SIMD} 个，放得下 ${vgprWaves} 个 wave`
  if (limits.vgpr === vgprWaves) return `${head}。`
  return `${head}；可一组 ${waves.value} 个 wave 要一起住进同一个 WGP：${SIMDS_PER_WGP} 条 SIMD 一共 ${SIMDS_PER_WGP * vgprWaves} 个位置，`
    + `只放得下 ${groups.vgpr} 组，平均每条 ${wavesText(limits.vgpr as number)} 个（斜线是整组放不下的）。`
})

const ldsText = computed(() => {
  const { ldsBlocks, groups, limits } = r.value
  if (!ldsBlocks) return '每组不要 LDS：这一样不卡。'
  return `每组 ${ldsKb.value} KB，按 1 KB 一块分。一个 WGP ${LDS_PER_WGP / 1024} KB，放得下 ${groups.lds} 组，`
    + `每组 ${waves.value} 个 wave，分到 ${SIMDS_PER_WGP} 条 SIMD 上：平均每条 ${wavesText(limits.lds as number)} 个。`
})

const slotsText = `一条 SIMD 最多 ${WAVE_SLOTS} 个，住进来的 wave 各占一个。`

const ADVICE: Record<Limiter, string> = {
  vgpr: `想多住，就让每个 wave 少用 VGPR：省过一个 ${VGPR_GRANULE} 个的块，才多住得下。`,
  lds: '想多住，就让每组少要 LDS，或者一组多放几个 wave：同样的 LDS，住进来的 wave 多。',
  slots: `已经住满 ${WAVE_SLOTS} 个：再省 VGPR、LDS 也不会多住。`,
}

const readout = computed(() => {
  const { waves: w, limiter } = r.value
  const names = limiter.map((k) => LIMITER_NAMES[k]).join('、')
  // 几样一样少时，住满了就说住满了；没住满，按 VGPR、LDS 的顺序给第一条建议
  const advice = ADVICE[limiter.includes('slots') ? 'slots' : limiter[0]]
  return `占用率：一条 SIMD 平均最多住 ${wavesText(w)} 个 wave（${wavesText(w)}/${WAVE_SLOTS} = ${percentText(w / WAVE_SLOTS)}），卡在 ${names}。${advice}`
})
</script>

<template>
  <section class="oc" :aria-labelledby="titleId">
    <header class="oc__head">
      <span class="oc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="oc__title">一条 SIMD 住得下几个 wave</strong>
      <span class="oc__tag">按手册算</span>
    </header>
    <p class="oc__rules">按本书那张卡（{{ BOOK.name }}，{{ BOOK.params.gfx.value }}）的资源算，wave32，WGP 模式。一组的 wave 要一起住进同一个 WGP 的 {{ SIMDS_PER_WGP }} 条 SIMD，资源也按整组分。</p>

    <div class="oc__knobs">
      <div class="oc__slider">
        <label :for="vgprId" class="oc__slider-label">每个 lane 用几个 VGPR <code>vgpr_count</code></label>
        <div class="oc__slider-row">
          <input
            :id="vgprId"
            v-model.number="vgpr"
            class="oc__range"
            type="range"
            min="1"
            :max="MAX_VGPRS"
            step="1"
            :aria-valuetext="`${vgpr} 个，按块分到 ${r.alloc} 个`"
          >
          <output class="oc__value" :for="vgprId">{{ vgpr }} 个</output>
        </div>
        <p class="oc__caption">范围 1–{{ MAX_VGPRS }} 个；方向键每次 ±1，PageUp / PageDown 跳一大段</p>
      </div>
      <Knob label="每组要多少 LDS" :options="LDS_OPTIONS" v-model="ldsKb" />
      <Knob label="每组几个 wave" :options="WAVE_OPTIONS" v-model="waves" />
    </div>

    <ol class="oc__rows">
      <li class="oc__row" :class="{ 'is-limit': isLimiter('vgpr') }">
        <div class="oc__row-head">
          <strong>VGPR</strong>
          <span v-if="isLimiter('vgpr')" class="oc__flag">卡在这里</span>
          <span class="oc__num">{{ wavesText(r.limits.vgpr as number) }} 个</span>
        </div>
        <p class="oc__why">{{ vgprText }}</p>
        <div class="oc__cells is-vgpr" aria-hidden="true">
          <span v-for="(c, i) in vgprCells" :key="i" class="oc__cell" :class="c" />
        </div>
      </li>
      <li class="oc__row" :class="{ 'is-limit': isLimiter('lds') }">
        <div class="oc__row-head">
          <strong>LDS</strong>
          <span v-if="isLimiter('lds')" class="oc__flag">卡在这里</span>
          <span class="oc__num">{{ r.limits.lds === null ? '不卡' : `${wavesText(r.limits.lds)} 个` }}</span>
        </div>
        <p class="oc__why">{{ ldsText }}</p>
        <div class="oc__cells is-lds" aria-hidden="true">
          <span v-for="(c, i) in ldsCells" :key="i" class="oc__cell" :class="c" />
        </div>
      </li>
      <li class="oc__row" :class="{ 'is-limit': isLimiter('slots') }">
        <div class="oc__row-head">
          <strong>wave 槽</strong>
          <span v-if="isLimiter('slots')" class="oc__flag">卡在这里</span>
          <span class="oc__num">{{ WAVE_SLOTS }} 个</span>
        </div>
        <p class="oc__why">{{ slotsText }}下面的格子是住进来的 wave。</p>
        <div class="oc__cells is-slots" aria-hidden="true">
          <span v-for="(c, i) in slotCells" :key="i" class="oc__cell" :class="c" />
        </div>
      </li>
    </ol>

    <p class="oc__readout" aria-live="polite">{{ readout }}</p>
    <p class="oc__note">格子：VGPR 一格是一块 {{ VGPR_GRANULE }} 个（一条 SIMD），LDS 一格是 1 KB（一个 WGP），颜色是住进来的 wave 或组，灰色是分不出去的零头。SGPR 不算：每个 wave 固定分 {{ SGPRS_PER_WAVE }} 个，总是够。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-2、3-3 的场景。 */
.oc {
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

.oc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.oc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.oc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.oc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.oc__rules,
.oc__why,
.oc__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.oc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.oc__slider {
  display: flex;
  flex: 1 1 16em;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.oc__slider-label {
  font-size: 14px;
  font-weight: 600;
}

.oc__slider-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

.oc__range {
  flex: 1 1 auto;
  min-width: 0;
  accent-color: var(--hg-accent);
}

.oc__range:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.oc__value {
  min-width: 4.5em;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
  text-align: right;
}

.oc__caption {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 12px;
}

.oc__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.oc__row {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.oc__row.is-limit {
  border-color: var(--hg-accent);
  box-shadow: inset 3px 0 0 var(--hg-accent);
}

.oc__row-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.oc__flag {
  padding: 0 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-size: 12px;
  font-weight: 600;
}

.oc__num {
  margin-left: auto;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

.oc__cells {
  display: grid;
  gap: 2px;
}

.oc__cells.is-vgpr,
.oc__cells.is-lds {
  grid-template-columns: repeat(32, minmax(0, 1fr));
}

.oc__cells.is-slots {
  grid-template-columns: repeat(16, minmax(0, 1fr));
}

.oc__cell {
  height: 10px;
  border-radius: 2px;
  background: var(--hg-border);
}

.oc__cells.is-slots .oc__cell {
  height: 18px;
}

.oc__cell.is-a {
  background: var(--hg-group-3);
}

.oc__cell.is-b {
  background: var(--hg-group-1);
}

.oc__cell.is-lost {
  background: repeating-linear-gradient(135deg, var(--hg-group-3) 0 2px, transparent 2px 5px);
  box-shadow: inset 0 0 0 1px var(--hg-group-3);
}

.oc__cell.is-spare {
  background: var(--hg-idle);
}

.oc__cell.is-free {
  background: transparent;
  box-shadow: inset 0 0 0 1px var(--hg-border-strong);
}

.oc__cell.is-half {
  background: linear-gradient(90deg, var(--hg-group-3) 50%, transparent 50%);
  box-shadow: inset 0 0 0 1px var(--hg-group-3);
}

.oc__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>

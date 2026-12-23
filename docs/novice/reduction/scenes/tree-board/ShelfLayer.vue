<script setup lang="ts">
/**
 * 第 3 层：这一组的 64 格货架（LDS），左右半区对着上面两支小队；格子标出还要用、已合入、本拍写、本拍读、取早了、空读。
 * 配对弧线由 TreeBoard 画在 data-tb-svg="single" 上；下面是本拍的具体算式。
 */
import { computed, ref } from 'vue'
import { SHELF, spanText, type ShelfView } from '../../challenge.ts'
import type { BlockStepDetail } from '../../stepDetail.ts'

const props = defineProps<{
  shelf: ShelfView
  detail: BlockStepDetail
  /** 标题前缀：多组时是「block N 的」，单组是空串 */
  scope: string
  /** 这一组有几支小队 */
  waves: number
  /** 换拍时加一，让本拍写过的格子重新弹一下 */
  pulseKey: number
  /** 鼠标停在哪一格 */
  hovered: number | null
  /** 运行完后看全貌（不在单步、也没选同步段） */
  overview: boolean
  stepping: boolean
  /** 货架上的数和模拟器对得上（对不上时只标状态，不写数） */
  exact: boolean
}>()

const emit = defineEmits<{ hover: [index: number | null] }>()

/** 窄屏上图例默认收起（下面那句统计已经用文字说了各格的状态），点「图例」再展开；桌面一直展开 */
const legendOpen = ref(false)

const halves = computed(() => {
  const slots = props.shelf.slots
  if (!slots.length) return []
  return [
    {
      squad: 0,
      title: '左半区 box[0..31]（小队 0 管辖）',
      note: '总和落点 box[0]',
      slots: slots.slice(0, 32),
    },
    {
      squad: 1,
      title: props.waves > 1 ? '右半区 box[32..63]（小队 1 管辖）' : '右半区 box[32..63]（本组仅 32 线程，未用）',
      note: props.waves > 1 ? '子树落点 box[32]' : '空置区',
      slots: slots.slice(32, 64),
    },
  ]
})

const hoveredInfo = computed(() => {
  const idx = props.hovered
  const s = props.shelf
  const det = props.detail
  if (idx === null) return ''
  const slot = s.slots[idx]
  if (!slot) return ''
  const ownerWave = Math.floor(idx / 32)
  const base = `box[${idx}]（小队 ${ownerWave} · t=${idx} 管辖）：${slot.value !== null ? `当前值 ${slot.value}` : '尚未放数'}`
  const delta = det.slotDeltas.get(idx)
  if (delta) {
    if (delta.fromA !== null) return `${base} · 本拍从显存 a[${delta.fromA}](${delta.rhs}) 搬入`
    if (delta.fromBox !== null) return `${base} · 本拍执行 ${delta.before ?? 0} + box[${delta.fromBox}](${delta.rhs ?? 0}) ⇒ ${delta.after ?? '?'}`
  }
  const asPartner = det.pairs.find((p) => p.readIdx === idx)
  if (asPartner) {
    return asPartner.preview
      ? `${base} · 下一拍将被 t=${asPartner.thread} 读取并加进 box[${asPartner.writeIdx}]`
      : `${base} · 本拍被 t=${asPartner.thread} 读取并合入 box[${asPartner.writeIdx}]`
  }
  if (slot.state === 'spent') return `${base} · 已在先前轮次合入左侧格子`
  return base
})

const shelfStat = computed(() => {
  const s = props.shelf
  if (!s.started) return '这一组还没开始走。'
  const pick = (test: (slot: (typeof s.slots)[number]) => boolean) => s.slots.filter(test).map((slot) => slot.index)
  const live = pick((slot) => slot.state === 'live')
  const out = [live.length ? `还要用的 ${live.length} 格：第 ${spanText(live)} 格` : '还一格都没放']
  const wrote = pick((slot) => slot.wrote)
  const read = pick((slot) => slot.read)
  if (wrote.length) out.push(`本拍写了第 ${spanText(wrote)} 格`)
  if (read.length) out.push(`读了第 ${spanText(read)} 格`)
  const early = pick((slot) => slot.early)
  if (early.length) out.push(`第 ${spanText(early)} 格还没加好就被提前取走`)
  const unput = pick((slot) => slot.unput)
  if (unput.length) out.push(`第 ${spanText(unput)} 格没人放过就被取了`)
  return `${out.join('；')}。`
})

function slotDeltaTag(bDetail: BlockStepDetail | null, idx: number): string {
  if (!bDetail) return ''
  const d = bDetail.slotDeltas.get(idx)
  if (!d) return ''
  if (d.fromA !== null) return '←a'
  if (d.rhs !== null) return d.rhs >= 0 ? `+${d.rhs}` : String(d.rhs)
  return ''
}
</script>

<template>
  <section class="tb__part" :aria-label="`${scope}货架（LDS）`">
    <div class="tb__part-head">
      <p class="tb__title">{{ scope }}车间货架（LDS）：{{ SHELF }} 格（左右半区与上方小队对齐）</p>
      <button type="button" class="tb__legend-toggle" :aria-expanded="legendOpen" @click="legendOpen = !legendOpen">{{ legendOpen ? '收起图例' : '图例' }}</button>
      <ul class="tb__legend" :class="{ 'is-open': legendOpen }" aria-label="货架图例">
        <li><span class="tb__sw is-live" aria-hidden="true" />还要用的和</li>
        <li><span class="tb__sw is-spent" aria-hidden="true" />已合入左边</li>
        <li><span class="tb__sw is-wrote" aria-hidden="true" />本拍写入</li>
        <li><span class="tb__sw is-read" aria-hidden="true" />本拍被读</li>
        <li><span class="tb__sw is-early" aria-hidden="true">!</span>取早了</li>
        <li><span class="tb__sw is-unput" aria-hidden="true">?</span>空读</li>
      </ul>
    </div>
    <p class="tb__stat">
      <span>{{ shelfStat }}</span>
      <span v-if="overview && !stepping" class="tb__stat-tip">（点上方「并行单步」可逐拍细看每行动画，或点下方轮次查看配对连线）</span>
    </p>

    <div class="tb__half-hdrs">
      <p v-for="h in halves" :key="h.squad" class="tb__half-lbl">
        <span>{{ h.title }}</span>
        <span>{{ h.note }}</span>
      </p>
    </div>

    <div class="tb__stage" data-tb-stage="single">
      <svg class="tb__arcs" data-tb-svg="single" aria-hidden="true" />
      <div class="tb__halves" aria-hidden="true">
        <div v-for="h in halves" :key="h.squad" class="tb__cells">
          <span
            v-for="s in h.slots"
            :key="`${s.index}-${s.wrote ? pulseKey : 0}`"
            class="tb__cell"
            :class="[
              `is-${s.state}`,
              {
                'is-wide': (s.value ?? 0) >= 100,
                'is-wrote': s.wrote,
                'is-read': s.read && !s.wrote,
                'is-early': s.early,
                'is-unput': s.unput,
              },
            ]"
            :data-slot="s.index"
            @mouseenter="emit('hover', s.index)"
            @mouseleave="emit('hover', null)"
          >
            <small class="tb__idx">{{ s.index }}</small>
            <small v-if="s.wrote && slotDeltaTag(detail, s.index)" class="tb__delta">{{ slotDeltaTag(detail, s.index) }}</small>
            <span>{{ s.value ?? '' }}</span>
          </span>
        </div>
      </div>
    </div>

    <p v-if="hoveredInfo" class="tb__hover-bar">{{ hoveredInfo }}</p>

    <div v-if="detail.formulas.length" class="tb__formulas" aria-label="本拍具体算式">
      <span class="tb__formulas-lbl">本拍算式：</span>
      <code v-for="(eq, k) in detail.formulas" :key="k" class="tb__eq">{{ eq }}</code>
    </div>

    <p v-if="!exact" class="tb__note">这份代码里写进货架的数不只是加起来（比如乘了一个数），货架板只标格子的状态，不写数。</p>
  </section>
</template>

<style scoped src="./part.css"></style>

<style scoped src="./shelf-cells.css"></style>

<style scoped>
.tb__stat-tip {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tb__idx {
  position: absolute;
  top: 1px;
  left: 3px;
  color: var(--hg-ink-3);
  font-size: 8px;
  font-weight: 500;
  line-height: 1;
  opacity: 0.65;
}

.tb__delta {
  position: absolute;
  top: 1px;
  right: 2px;
  color: var(--hg-accent-ink);
  font-size: 7.5px;
  font-weight: 700;
  line-height: 1;
}

.tb__hover-bar {
  margin: 0;
  padding: 5px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.tb__formulas {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px 7px;
  padding: 7px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 8px;
  background: var(--hg-surface-2);
}

.tb__formulas-lbl {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.tb__eq {
  padding: 2px 7px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 600;
}

.tb__note {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tb__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-3);
  font-size: 11.5px;
  list-style: none;
}

.tb__legend li {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin: 0;
}

.tb__sw {
  display: inline-grid;
  place-items: center;
  width: 13px;
  height: 13px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 3px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 9px;
  font-weight: 700;
  line-height: 1;
}

.tb__sw.is-live {
  border-color: var(--blk); background: var(--blk-soft);
}

.tb__sw.is-spent {
  color: var(--hg-ink-3); background: var(--hg-surface-2);
}

.tb__sw.is-wrote {
  outline: 2px solid var(--hg-ink); outline-offset: -1px;
}

.tb__sw.is-read {
  outline: 2px dashed var(--hg-accent-ink); outline-offset: -1px;
}

.tb__sw.is-early,
.tb__sw.is-unput {
  border-color: var(--hg-error); background: var(--hg-error-soft); color: var(--hg-error-ink);
}

.tb__legend-toggle {
  display: none;
}

@media (max-width: 680px) {
  .tb__legend-toggle {
    display: inline-flex;
    align-items: center;
    min-height: 30px;
    padding: 0 12px;
    border: var(--hg-border-width) solid var(--hg-border-strong);
    border-radius: var(--hg-radius-pill);
    background: var(--hg-surface-2);
    color: var(--hg-ink-2);
    font: inherit;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }

  .tb__legend:not(.is-open) {
    display: none;
  }
}
</style>

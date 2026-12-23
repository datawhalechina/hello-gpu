<script setup lang="ts">
/**
 * 双组同屏并行：两个 block 的车间并排，各有自己的 64 格货架和组内同步闸门；中间虚线处组间不同步，最后只在显存 out[0] 汇合。
 * 单步时两个车间跟着同一拍走；运行完后可以各自前后翻同步段，或者演示「一快一慢」异步推进。
 * 货架上的配对弧线由 TreeBoard 画在 data-tb-svg="dual-<block>" 上。
 */
import type { OutView } from '../../challenge.ts'
import { groupVars, type DualBlock } from './views.ts'

defineProps<{
  blocks: readonly DualBlock[]
  /** 正在单步 */
  stepping: boolean
  /** 正在演示两组异步推进 */
  playing: boolean
  out: OutView | null
  outStat: string
}>()

const emit = defineEmits<{
  'toggle-play': []
  'step-block': [block: number, dir: -1 | 1]
}>()
</script>

<template>
  <div class="tb__dual">
    <div class="tb__dual-bar">
      <button v-if="!stepping" type="button" class="tb__action-btn" @click="emit('toggle-play')">
        {{ playing ? '暂停演示' : '演示两组一快一慢异步并行' }}
      </button>
      <p class="tb__dual-note">
        <template v-if="stepping">
          正在双车间同屏单步：每个 block 有自己独立的 64 格货架和组内同步闸门；中间虚线处<strong>组间无同步</strong>，最后只在显存 <code>out[0]</code> 汇合。
        </template>
        <template v-else>
          两个车间各有独立的 64 格货架；<code>__syncthreads()</code> 在中间虚线处断开，绝不跨组互等！最后只在下方显存 <code>out[0]</code> 汇合。
        </template>
      </p>
    </div>

    <div class="tb__dual-grid">
      <template v-for="(d, k) in blocks" :key="d.block">
        <div v-if="k > 0" class="tb__dual-divider" aria-hidden="true">
          <span class="tb__dual-line" />
          <span class="tb__dual-pill">组间边界 · 同步闸门断开</span>
          <span class="tb__dual-line" />
        </div>

        <section class="tb__workshop" :style="groupVars(d.block)" :aria-label="`block ${d.block} 独立车间`">
          <header class="tb__ws-head">
            <strong class="tb__ws-title"><span class="tb__dot" />block {{ d.block }} 独立车间</strong>
            <div v-if="!d.stepping" class="tb__ws-step">
              <button type="button" class="tb__mini-btn" :disabled="d.idx <= 0" @click="emit('step-block', d.block, -1)">←</button>
              <span>段 {{ d.idx + 1 }}/{{ d.tl.length }}</span>
              <button type="button" class="tb__mini-btn" :disabled="d.idx >= d.tl.length - 1" @click="emit('step-block', d.block, 1)">→</button>
            </div>
            <span v-else class="tb__ws-badge">{{ d.subtitle }}</span>
          </header>
          <p v-if="!d.stepping" class="tb__ws-sub">{{ d.subtitle }}</p>

          <!-- 双车间紧凑双小队掩码 -->
          <div v-if="d.squads.length" class="tb__ws-squads" aria-hidden="true">
            <div v-for="sq in d.squads" :key="sq.wave" class="tb__ws-sq">
              <div class="tb__ws-sq-top">
                <span>小队{{ sq.wave }}</span>
                <span>{{ sq.threads ? `${sq.activeCount}/${sq.threads}` : '无' }}</span>
              </div>
              <div class="tb__ws-lanes">
                <span
                  v-for="(lnState, li) in sq.lanes"
                  :key="li"
                  class="tb__ws-lane"
                  :class="`is-${lnState}`"
                />
              </div>
            </div>
          </div>

          <!-- 本车间内部同步闸门 -->
          <div v-if="d.gate" class="tb__ws-gate" :class="`is-${d.gate.state}`">
            {{ d.gate.text }}
          </div>

          <div class="tb__half-hdrs">
            <span v-for="h in d.halves" :key="h.squad" class="tb__half-lbl">{{ h.title }}</span>
          </div>
          <div class="tb__stage is-compact" :data-tb-stage="`dual-${d.block}`">
            <svg class="tb__arcs" :data-tb-svg="`dual-${d.block}`" aria-hidden="true" />
            <div class="tb__halves">
              <div v-for="h in d.halves" :key="h.squad" class="tb__cells">
                <span
                  v-for="sl in h.slots"
                  :key="sl.index"
                  class="tb__cell is-mini"
                  :class="[`is-${sl.state}`, { 'is-wide': (sl.value ?? 0) >= 100, 'is-xxxx': (sl.value ?? 0) >= 1000, 'is-wrote': sl.wrote, 'is-read': sl.read && !sl.wrote, 'is-early': sl.early, 'is-unput': sl.unput }]"
                  :data-slot="sl.index"
                >{{ sl.value ?? '' }}</span>
              </div>
            </div>
          </div>

          <p v-if="d.formulas.length" class="tb__ws-formula">{{ d.formulas[0] }}</p>
        </section>
      </template>
    </div>

    <section v-if="out" class="tb__part" aria-label="共享显存 out[0]">
      <p class="tb__title">所有车间最终汇合处：显存 out[0]</p>
      <div class="tb__out">
        <span class="tb__out-box" :class="[`is-${out.state}`, { 'is-wrote': out.now }]">{{ out.state === 'blank' ? '0' : out.value }}</span>
        <p class="tb__stat">{{ outStat }}</p>
      </div>
    </section>
  </div>
</template>

<style scoped src="./common.css"></style>

<style scoped src="./part.css"></style>

<style scoped src="./shelf-cells.css"></style>

<style scoped>
.tb__dual {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.tb__dual-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.tb__action-btn {
  min-height: 34px;
  padding: 0 14px;
  border: var(--hg-border-width) solid var(--hg-ink);
  border-radius: var(--hg-radius-control);
  background: var(--hg-ink);
  color: var(--hg-surface);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.tb__dual-note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  flex: 1;
}

.tb__dual-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 36px minmax(0, 1fr);
  gap: 8px;
  align-items: stretch;
}

.tb__dual-divider {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
}

.tb__dual-line {
  flex: 1;
  border-left: 2px dashed var(--hg-border-strong);
}

.tb__dual-pill {
  writing-mode: vertical-rl;
  padding: 8px 4px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 700;
}

.tb__workshop {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px;
  border: 1.5px solid var(--blk);
  border-radius: 12px;
  background: var(--hg-surface);
}

.tb__ws-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.tb__ws-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 13.5px;
}

.tb__ws-badge {
  padding: 2px 8px;
  border-radius: var(--hg-radius-pill);
  background: var(--blk-soft);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 700;
}

.tb__ws-step {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.tb__mini-btn {
  padding: 2px 7px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  cursor: pointer;
}

.tb__mini-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.tb__ws-sub {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
  font-weight: 600;
}

.tb__ws-squads {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.tb__ws-sq {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 5px 7px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 6px;
  background: var(--hg-surface-2);
}

.tb__ws-sq-top {
  display: flex;
  justify-content: space-between;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 10px;
  font-weight: 700;
}

.tb__ws-lanes {
  display: grid;
  grid-template-columns: repeat(32, minmax(0, 1fr));
  gap: 1px;
  height: 7px;
}

.tb__ws-lane {
  border-radius: 1px;
  background: var(--hg-border);
}

.tb__ws-lane.is-active { background: var(--blk); }

.tb__ws-lane.is-selected { background: var(--hg-accent); }

.tb__ws-lane.is-waiting { background: var(--hg-amber); }

.tb__ws-lane.is-masked,
.tb__ws-lane.is-empty {
  opacity: 0.35;
}

.tb__ws-gate {
  padding: 4px 8px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 600;
  text-align: center;
}

.tb__ws-gate.is-released {
  border-style: solid;
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__ws-gate.is-waiting {
  border-style: solid;
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.tb__ws-gate.is-broken-race {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.tb__ws-formula {
  margin: 0;
  padding: 4px 8px;
  border-radius: 6px;
  background: var(--hg-surface-2);
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
}

@media (max-width: 820px) {
  .tb__dual-grid { grid-template-columns: 1fr; }

  .tb__dual-line { display: none; }

  .tb__dual-pill {
    writing-mode: horizontal-tb;
    padding: 3px 10px;
  }
}
</style>

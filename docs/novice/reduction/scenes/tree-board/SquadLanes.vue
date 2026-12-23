<script setup lang="ts">
/** 第 2 层：64 个线程排成两支小队的工位（谁在干活、谁被 if 筛掉、快慢进度）和横跨整组的 __syncthreads() 双扇闸门。 */
import type { GateView, SquadView } from './views.ts'

defineProps<{
  squads: readonly SquadView[]
  gate: GateView | null
  /** 读屏标签前缀：多组时是「block N 的」，单组是空串 */
  scope: string
}>()

const emit = defineEmits<{ 'replay-sync': [] }>()
</script>

<template>
  <section
    class="tb__squad-wrap"
    :aria-label="`${scope}线程小队与同步闸门`"
  >
    <div class="tb__squads">
      <div
        v-for="sq in squads"
        :key="sq.wave"
        class="tb__squad"
        :class="`is-${sq.status}`"
      >
        <div class="tb__squad-head">
          <span class="tb__squad-name">
            <span class="tb__dot" />
            <strong>小队 {{ sq.wave }}</strong>
            <small>t = {{ sq.firstThread }}..{{ sq.lastThread }}</small>
          </span>
          <span class="tb__squad-count" :class="{ 'is-zero': sq.activeCount === 0 && sq.status !== 'waiting-gate' }">
            {{ sq.threads ? (sq.status === 'waiting-gate' ? `${sq.threads}/${sq.threads} 等闸门` : `${sq.activeCount}/${sq.threads} 活跃`) : '未派线程' }}
          </span>
        </div>

        <div class="tb__thread-grid" aria-hidden="true">
          <span
            v-for="(st, li) in sq.lanes"
            :key="li"
            class="tb__thread"
            :class="`is-${st}`"
            :title="`线程 t = ${sq.firstThread + li}`"
          >{{ sq.firstThread + li }}</span>
        </div>

        <div v-if="sq.paceLabel" class="tb__pace" aria-hidden="true">
          <div class="tb__pace-track">
            <div
              class="tb__pace-fill"
              :class="{
                'is-wait': sq.status === 'waiting-gate',
                'is-chase': sq.isChasing,
                'is-done': !sq.isChasing && sq.status !== 'waiting-gate',
              }"
              :style="{ width: `${sq.pacePct}%` }"
            />
          </div>
          <span class="tb__pace-txt">{{ sq.paceLabel }}</span>
        </div>

        <p class="tb__squad-cap">{{ sq.caption }}</p>
      </div>
    </div>

    <!-- 双扇机械/电子开合同步闸门：先到的线程在关闭门扇前干等，慢线程赶上后门扇向两侧滑开 -->
    <div v-if="gate" class="tb__gate" :class="`is-${gate.visualState}`" role="status">
      <div class="tb__doors" aria-hidden="true">
        <div class="tb__door is-left" :style="{ transform: `scaleX(${gate.doorScale})` }" />
        <span class="tb__door-latch">{{ gate.badge }}</span>
        <div class="tb__door is-right" :style="{ transform: `scaleX(${gate.doorScale})` }" />
      </div>
      <div class="tb__gate-rail">
        <span class="tb__gate-msg">{{ gate.text }}</span>
        <button
          v-if="gate.canReplay"
          type="button"
          class="tb__replay-btn"
          @click="emit('replay-sync')"
        >↻ 重播「快等慢」同步</button>
      </div>
    </div>
  </section>
</template>

<style scoped src="./common.css"></style>

<style scoped>
.tb__squad-wrap {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.tb__squads {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.tb__squad {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 9px 11px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 10px;
  background: var(--hg-surface);
}

.tb__squad.is-working,
.tb__squad.is-checking {
  border-color: var(--blk);
}

.tb__squad.is-waiting-gate {
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 8%, var(--hg-surface));
}

.tb__squad.is-released-gate {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
}

.tb__squad.is-lagging {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.tb__squad-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.tb__squad-name {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  font-size: 12.5px;
}

.tb__squad-name small {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
}

.tb__squad-count {
  padding: 1px 7px;
  border-radius: var(--hg-radius-pill);
  background: var(--blk-soft);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 700;
}

.tb__squad-count.is-zero {
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
}

.tb__thread-grid {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 2px;
}

.tb__thread {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 17px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 3px;
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 8.5px;
  font-weight: 600;
  line-height: 1;
}

.tb__thread.is-active {
  border-color: var(--blk);
  background: var(--blk-soft);
  color: var(--hg-ink);
  font-weight: 700;
}

.tb__thread.is-selected {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-weight: 700;
}

.tb__thread.is-waiting {
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 18%, var(--hg-surface));
  color: var(--hg-amber-ink);
  font-weight: 700;
}

.tb__thread.is-masked {
  border-style: dashed;
  opacity: 0.48;
}

.tb__thread.is-empty {
  border-style: dashed;
  opacity: 0.22;
}

.tb__pace {
  display: flex;
  align-items: center;
  gap: 8px;
}

.tb__pace-track {
  flex: 1;
  height: 5px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  overflow: hidden;
}

.tb__pace-fill {
  height: 100%;
  border-radius: var(--hg-radius-pill);
  background: var(--blk);
  transition: width 70ms linear;
}

.tb__pace-fill.is-wait { background: var(--hg-amber); }

.tb__pace-fill.is-done { background: var(--hg-accent); }

.tb__pace-txt {
  flex-shrink: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 10px;
  font-weight: 600;
}

.tb__squad-cap {
  margin: 0;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

/* ── 双扇物理开合同步闸门 ── */
.tb__gate {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 7px 10px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: 10px;
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.tb__gate.is-waiting {
  border-style: solid;
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.tb__gate.is-released {
  border-style: solid;
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__gate.is-broken-race {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.tb__doors {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 16px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  overflow: hidden;
}

.tb__door {
  width: 50%;
  height: 100%;
  background: var(--hg-border-strong);
  transition: background-color 150ms ease-out;
}

.tb__door.is-left {
  transform-origin: left center;
  border-right: 2px solid var(--hg-ink-3);
}

.tb__door.is-right {
  transform-origin: right center;
  border-left: 2px solid var(--hg-ink-3);
}

.tb__gate.is-waiting .tb__door {
  background: color-mix(in srgb, var(--hg-amber) 62%, var(--hg-surface));
  border-color: var(--hg-amber-ink);
}

.tb__gate.is-released .tb__door {
  background: var(--hg-accent);
  border-color: var(--hg-accent-ink);
}

.tb__gate.is-broken-race .tb__door { background: var(--hg-error); }

.tb__door-latch {
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  z-index: 2;
  padding: 0 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 9.5px;
  font-weight: 700;
  line-height: 14px;
  white-space: nowrap;
}

.tb__gate.is-waiting .tb__door-latch {
  border-color: var(--hg-amber);
  color: var(--hg-amber-ink);
}

.tb__gate.is-released .tb__door-latch {
  border-color: var(--hg-accent);
  color: var(--hg-accent-ink);
}

.tb__gate.is-broken-race .tb__door-latch {
  border-color: var(--hg-error);
  color: var(--hg-error-ink);
}

.tb__gate-rail {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 10px;
}

.tb__gate-msg { font-weight: 600; }

@media (max-width: 680px) {
  .tb__squads {
    grid-template-columns: 1fr;
    gap: 10px;
  }
}
</style>

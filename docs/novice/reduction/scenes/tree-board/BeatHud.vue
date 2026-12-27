<script setup lang="ts">
/** 第 0 层：本拍状态（阶段、配对跨度 s、while 判断、if 筛了几个人、第几轮）和一句讲解。 */
import RichText from '@kit/RichText.vue'
import type { BlockStepDetail } from '../../stepDetail.ts'
import type { GateView } from './views.ts'

defineProps<{
  detail: BlockStepDetail
  /** 同步闸门（闸门开合动画进行中时，阶段标签和讲解换成闸门的） */
  gate: GateView | null
}>()
</script>

<template>
  <section class="tb__hud" aria-label="当前拍状态显微镜">
    <div class="tb__hud-chips">
      <span
        class="tb__phase-pill"
        :class="detail.phaseKind === 'barrier-release' && gate?.visualState === 'waiting'
          ? 'is-barrier-wait'
          : `is-${detail.phaseKind}`"
      >{{ detail.phaseKind === 'barrier-release' && gate ? gate.badge : detail.phaseLabel }}</span>

      <span class="tb__reg-chip" :class="{ 'is-pop': detail.prevStride !== null }">
        <span class="tb__reg-k">配对跨度 s</span>
        <strong v-if="detail.prevStride !== null" class="tb__reg-v">{{ detail.prevStride }} × 2 → {{ detail.stride }}</strong>
        <strong v-else class="tb__reg-v">{{ detail.stride !== null ? `${detail.stride}（隔 ${detail.stride} 格）` : '未设' }}</strong>
      </span>

      <span
        v-if="detail.loopCheck"
        class="tb__reg-chip"
        :class="detail.loopCheck.passed ? 'is-pass' : 'is-stop'"
      >
        <span class="tb__reg-k">while ({{ detail.loopCheck.expr }})</span>
        <strong class="tb__reg-v">s={{ detail.loopCheck.sVal }} → {{ detail.loopCheck.passed ? '真 ✓ 进本轮' : '假 ✗ 出循环' }}</strong>
      </span>

      <span v-if="detail.ifFilter" class="tb__reg-chip is-filter">
        <span class="tb__reg-k">if ({{ detail.ifFilter.expr }})</span>
        <strong class="tb__reg-v">选中 {{ detail.ifFilter.passed }}/{{ detail.ifFilter.checked }} 人</strong>
      </span>

      <div v-if="detail.totalRounds > 0" class="tb__round-dots" aria-label="搭树轮次进度">
        <span class="tb__reg-k">轮次</span>
        <span
          v-for="r in detail.totalRounds"
          :key="r"
          class="tb__round-dot"
          :class="{
            'is-active': detail.round === r,
            'is-done': detail.round !== null ? r < detail.round : detail.phaseKind === 'merge-if' || detail.phaseKind === 'merge-out' || detail.phaseKind === 'done',
          }"
        >{{ r }}</span>
      </div>
    </div>

    <p class="tb__hud-narration"><RichText :text="detail.phaseKind === 'barrier-release' && gate ? gate.text : detail.narration" /></p>
  </section>
</template>

<style scoped>
.tb__hud {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 10px 14px;
  border: var(--hg-border-width) solid var(--blk);
  border-radius: 12px;
  background: var(--hg-surface);
}

.tb__hud-chips {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
}

.tb__phase-pill {
  padding: 2px 9px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-ink);
  color: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.tb__phase-pill.is-barrier-release {
  border: var(--hg-border-width) solid var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__phase-pill.is-barrier-wait {
  border: var(--hg-border-width) solid var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 18%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.tb__reg-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.tb__reg-chip.is-pop {
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  animation: tb-pop 280ms ease-out;
}

.tb__reg-chip.is-pass {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__reg-chip.is-stop {
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 14%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.tb__reg-chip.is-filter {
  border-color: var(--blk);
  background: var(--blk-soft);
}

.tb__reg-k {
  color: var(--hg-ink-3);
  font-size: 10.5px;
}

.tb__reg-v {
  color: var(--hg-ink);
  font-weight: 700;
}

.tb__round-dots {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: auto;
  font-family: var(--hg-font-mono);
}

.tb__round-dot {
  display: inline-grid;
  place-items: center;
  width: 18px;
  height: 18px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink-3);
  font-size: 10px;
  font-weight: 700;
}

.tb__round-dot.is-done {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__round-dot.is-active {
  border-color: var(--blk);
  background: var(--blk);
  color: #fff;
}

.tb__hud-narration {
  margin: 0;
  color: var(--hg-ink);
  font-size: 13px;
  font-weight: 500;
  line-height: 1.5;
}

@keyframes tb-pop {
  0% { transform: scale(0.95); }
  60% { transform: scale(1.03); }
  100% { transform: scale(1); }
}

@media (prefers-reduced-motion: reduce) {
  .tb__reg-chip.is-pop { animation: none; }
}

@media (max-width: 680px) {
  .tb__round-dots { margin-left: 0; }
}
</style>

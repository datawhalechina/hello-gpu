<script setup lang="ts">
/** 第 4 层：显存 out[0]。写回那一拍放大成「一个一个排队进闸加」（原子加）或「不排队同时冲撞」（普通加）的特写，可以回放、单步。 */
import type { OutView } from '../../challenge.ts'
import type { TurnstileView } from './views.ts'

defineProps<{
  out: OutView
  turnstile: TurnstileView
  /** 正在回放排队 */
  playing: boolean
  /** 换拍时加一，让 out[0] 重新弹一下 */
  pulseKey: number
  /** 这一拍写之前 out[0] 是多少（没有检查结果时是 null） */
  outBefore: number | null
  outStat: string
}>()

const emit = defineEmits<{
  replay: []
  toggle: []
  'step-once': []
  finish: []
}>()
</script>

<template>
  <section class="tb__part" :class="{ 'is-active-out': out.now }" aria-label="out[0]">
    <div class="tb__part-head">
      <p class="tb__title">显存汇总格 out[0]</p>
      <div v-if="turnstile.active && turnstile.isAtomic && turnstile.total > 1" class="tb__out-ctrls" role="group" aria-label="原子加排队回放控制">
        <button type="button" class="tb__replay-btn" @click="emit('replay')">↻ 重播一个一个加</button>
        <button v-if="turnstile.cursor < turnstile.total || playing" type="button" class="tb__replay-btn" @click="emit('toggle')">
          {{ playing ? '暂停' : '继续排' }}
        </button>
        <button type="button" class="tb__replay-btn" @click="emit('step-once')">+1 人单步加</button>
        <button v-if="turnstile.cursor < turnstile.total" type="button" class="tb__replay-btn" @click="emit('finish')">跳到排完</button>
      </div>
    </div>

    <!-- 原子旋转门 / 冲撞队列特写 -->
    <div v-if="turnstile.active" class="tb__turnstile" :class="turnstile.isAtomic ? 'is-atomic' : 'is-race'">
      <div class="tb__ts-queue" aria-hidden="true">
        <span
          v-for="ch in turnstile.chips"
          :key="ch.item.order"
          class="tb__ts-chip"
          :class="`is-${ch.state}`"
        >
          <small>#{{ ch.item.order }}</small>
          <span>b{{ ch.item.block }}·t{{ ch.item.thread }} (+{{ ch.item.addVal }})</span>
          <strong v-if="ch.state === 'done'">✓</strong>
          <strong v-else-if="ch.state === 'now'">{{ turnstile.isAtomic ? '▶进闸' : '留下' }}</strong>
          <strong v-else-if="ch.state === 'wait'">等…</strong>
          <strong v-else>✗盖掉</strong>
        </span>
        <span v-if="turnstile.moreWaiting > 0" class="tb__ts-more">
          {{ turnstile.isAtomic ? `… 门外还有 ${turnstile.moreWaiting} 人排队干等` : `… 另有 ${turnstile.moreWaiting} 人同时撞车被盖掉` }}
        </span>
      </div>

      <div v-if="turnstile.isAtomic && turnstile.current" class="tb__ts-live">
        <span class="tb__ts-gate-lbl">原子独占闸口（第 {{ turnstile.cursor }} / {{ turnstile.total }} 人）：</span>
        <code class="tb__ts-op">
          b{{ turnstile.current.block }}·t{{ turnstile.current.thread }} 读出 {{ turnstile.current.before }} + {{ turnstile.current.addVal }} ⇒ 写回 {{ turnstile.current.after }}
        </code>
        <div v-if="turnstile.total > 1" class="tb__ts-bar" aria-hidden="true">
          <div class="tb__ts-bar-fill" :style="{ width: `${Math.round((turnstile.cursor / turnstile.total) * 100)}%` }" />
        </div>
      </div>
      <p v-else class="tb__ts-race-msg">
        ! 未用原子加：{{ turnstile.total }} 个线程不排队同时读旧值写回，互相覆盖丢数！
      </p>
    </div>

    <div class="tb__out">
      <div v-if="out.now && outBefore !== null && !turnstile.active" class="tb__out-flow" aria-hidden="true">
        <span class="tb__out-prev">旧值 {{ outBefore }}</span>
        <span class="tb__out-arrow">──[写入]──▶</span>
      </div>
      <span
        :key="`out-${turnstile.cursor}-${pulseKey}`"
        class="tb__out-box"
        :class="[`is-${out.state}`, { 'is-wrote': out.now }]"
        aria-hidden="true"
      >{{ out.state === 'blank' ? '0' : (turnstile.active ? turnstile.liveValue : out.value) }}</span>
      <span v-if="turnstile.active && turnstile.isAtomic && turnstile.current" class="tb__out-delta">
        +{{ turnstile.current.addVal }}（#{{ turnstile.cursor }}/{{ turnstile.total }}）
      </span>
      <p class="tb__stat">{{ outStat }}</p>
    </div>
  </section>
</template>

<style scoped src="./common.css"></style>

<style scoped src="./part.css"></style>

<style scoped>
.tb__out-ctrls {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.tb__turnstile {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 9px 11px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: 10px;
  background: var(--hg-surface-2);
}

.tb__turnstile.is-atomic { border-color: var(--hg-accent); }

.tb__turnstile.is-race {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.tb__ts-queue {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}

.tb__ts-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.tb__ts-chip small {
  color: var(--hg-ink-3);
  font-size: 10px;
}

.tb__ts-chip.is-done {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.tb__ts-chip.is-now {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
  transform: scale(1.03);
}

.tb__ts-chip.is-now small {
  color: var(--hg-surface);
  opacity: 0.75;
}

.tb__ts-chip.is-wait {
  border-style: dashed;
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 12%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.tb__ts-chip.is-lost {
  border-style: dashed;
  border-color: var(--hg-error);
  color: var(--hg-error-ink);
  text-decoration: line-through;
  opacity: 0.72;
}

.tb__ts-more {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 600;
}

.tb__ts-live {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.tb__ts-gate-lbl {
  color: var(--hg-accent-ink);
  font-weight: 700;
}

.tb__ts-op {
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-accent);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.tb__ts-bar {
  flex: 1 1 120px;
  height: 5px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.tb__ts-bar-fill {
  height: 100%;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-accent);
  transition: width 45ms linear;
}

.tb__ts-race-msg {
  margin: 0;
  color: var(--hg-error-ink);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.tb__out-delta {
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-accent);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
}

.tb__out-flow {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
}

.tb__out-prev {
  padding: 2px 7px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  color: var(--hg-ink-3);
}

.tb__out-arrow {
  color: var(--hg-accent-ink);
  font-weight: 700;
}
</style>

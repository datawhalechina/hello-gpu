<script setup lang="ts">
/**
 * 2-12 的路线开关（关卡自己的 scenes，不用登记组件）。这一关两条路线共用一份（outline 的 routes: shared），顶栏不显示
 * 路线切换（StageLayout），可 Agent 改的是读者那条路线的源码：场景里显示源码的地方放一个。
 *
 * 两种文案都在服务端渲染出来，显示哪一种由 <html data-hg-route> 上的 CSS 决定（同 RouteBlock），水合前后一致、首屏不跳。
 * 点了改的是全站的路线偏好（useShell 同步写 <html>），页面上别的源码一起换；焦点挪到换出来的那个按钮上，键盘读者不丢位置。
 */
import { ref } from 'vue'
import type { Route } from '@course/progress.ts'
import { useProgress } from '@course/useProgress.ts'

const progress = useProgress()
const root = ref<HTMLElement | null>(null)

const ITEMS: readonly { route: Route; name: string; other: Route; otherName: string }[] = [
  { route: 'hip', name: 'HIP', other: 'triton', otherName: 'Triton' },
  { route: 'triton', name: 'Triton', other: 'hip', otherName: 'HIP' },
]

function pick(target: Route) {
  progress.setPref('route', target)
  root.value?.querySelector<HTMLButtonElement>(`.rs__item[data-route='${target}'] button`)?.focus()
}
</script>

<template>
  <div ref="root" class="rs">
    <p v-for="item in ITEMS" :key="item.route" class="rs__item" :data-route="item.route">
      <span>源码按 <strong>{{ item.name }} 路线</strong>显示</span>
      <button type="button" class="rs__switch" @click="pick(item.other)">换成 {{ item.otherName }} 路线</button>
    </p>
  </div>
</template>

<style scoped>
/* 默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 那一句；属性是 triton 时反过来（同 RouteBlock）。 */
.rs__item {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 12px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.rs__item[data-route='triton'],
html[data-hg-route='triton'] .rs__item[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .rs__item[data-route='triton'] {
  display: flex;
}

.rs__switch {
  min-height: 32px;
  padding: 0 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.rs__switch:hover {
  border-color: var(--hg-ink-3);
}

.rs__switch:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}
</style>

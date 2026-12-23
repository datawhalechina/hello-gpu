<script setup lang="ts">
/**
 * 2-12 探索三「让 Agent 来改」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第三段的 agentlab.replay(tools)。
 *
 * 用 AgentConsole 的回放模式放示意轨迹：Agent 改的是读者那条路线的源码，两条路线各放一个控制台，显示哪一个由
 * <html data-hg-route> 上的 CSS 决定（同 RouteBlock），首屏不跳；藏起来的那个离开视口，自己就停着。
 * 关卡共用一份（shared），顶栏没有路线开关，这里放一个（RouteSwitch）。轨迹在 toolbox.ts 的 TRACES。
 */
import RouteSwitch from './RouteSwitch.vue'
import { TRACES } from '../toolbox.ts'
</script>

<template>
  <div class="ar">
    <RouteSwitch />
    <div class="ar__route" data-route="hip">
      <AgentConsole :trajectory="TRACES.hip" />
    </div>
    <div class="ar__route" data-route="triton">
      <AgentConsole :trajectory="TRACES.triton" />
    </div>
  </div>
</template>

<style scoped>
.ar {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 20px 0;
}

/* 默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 的控制台；属性是 triton 时反过来（同 RouteBlock）。 */
.ar__route[data-route='triton'],
html[data-hg-route='triton'] .ar__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .ar__route[data-route='triton'] {
  display: block;
}
</style>

<script setup lang="ts">
/**
 * 铸造城 Boss 挑战「让 Agent 复现」（关卡自己的 scenes，不用登记组件），对应 Notebook 的 loop.run(task.recorded())。
 *
 * 放在每条路线的 RouteBlock 里：用 AgentConsole 的回放模式放这条路线、这个算子录好的候选（boss.ts 的 TRACES：softmax、
 * rms_norm 是本关的示意轨迹，bias_gelu 和 2-13 同一个任务，放 2-13 的）。旋钮同探索里的算子（v-model，整页共用），
 * 换算子时控制台回到开头。收不收由闭环在读者的卡上配对决定，轨迹里没有录，页面正文写明。
 */
import { computed } from 'vue'
import Knob from '@kit/Knob.vue'
import type { TraceRoute } from '@course/agent/trajectory.ts'
import { OP_OPTIONS, TRACES, type OpName } from '../boss.ts'

const props = defineProps<{ modelValue: OpName; route: TraceRoute }>()
const emit = defineEmits<{ 'update:modelValue': [value: OpName] }>()
const op = computed({ get: () => props.modelValue, set: (value: OpName) => emit('update:modelValue', value) })

const trace = computed(() => TRACES[op.value][props.route])
const count = computed(() => trace.value.steps.filter((step) => step.tool === 'propose').length)
</script>

<template>
  <div class="boss-agent">
    <div class="boss-agent__bar">
      <Knob label="算子" code="OP" :options="OP_OPTIONS" v-model="op" />
      <p class="boss-agent__what">录好的 {{ count }} 个候选，起点是动手第三段那一版</p>
    </div>
    <AgentConsole :trajectory="trace" />
  </div>
</template>

<style scoped>
.boss-agent {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 16px 0;
}

.boss-agent__bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 8px 20px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.boss-agent__what {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}
</style>

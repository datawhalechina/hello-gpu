<script setup lang="ts">
/**
 * 铸造城 Boss 挑战「写你的版本」的起手代码（关卡自己的 scenes，不用登记组件）：放在每条路线的 RouteBlock 里，
 * 三个算子的代码各写在一个具名插槽（bias_gelu、softmax、rms_norm）里，只显示读者选的那一个。旋钮同探索里的算子
 * （v-model，整页共用），Notebook 里三个起手单元都有，改的是 OP 选的那一个。
 */
import { computed } from 'vue'
import Knob from '@kit/Knob.vue'
import { OP_INFO, OP_OPTIONS, type OpName } from '../boss.ts'

const props = defineProps<{ modelValue: OpName }>()
const emit = defineEmits<{ 'update:modelValue': [value: OpName] }>()
const op = computed({ get: () => props.modelValue, set: (value: OpName) => emit('update:modelValue', value) })

defineSlots<Record<OpName, () => unknown>>()
</script>

<template>
  <div class="op-pick">
    <div class="op-pick__bar">
      <Knob label="算子" code="OP" :options="OP_OPTIONS" v-model="op" />
      <p class="op-pick__what">{{ OP_INFO[op].title }}：打败 <code translate="no">{{ OP_INFO[op].torch }}</code></p>
    </div>
    <div class="op-pick__body">
      <slot :name="op" />
    </div>
  </div>
</template>

<style scoped>
.op-pick {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 16px 0;
}

.op-pick__bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 8px 20px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.op-pick__what {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.op-pick__what code {
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}
</style>

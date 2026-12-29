<script setup lang="ts">
/** 出了问题：现象、原因、怎么改，厂商的原话收在下面；按钮由用它的地方给。 */
import type { Problem } from '@course/companion/client.ts'

defineProps<{ problem: Problem }>()
</script>

<template>
  <div class="hg-cp__problem" role="alert">
    <p><strong>{{ problem.symptom }}</strong>{{ problem.cause }}{{ problem.fix }}</p>
    <details v-if="problem.raw">
      <summary>原话</summary>
      <code>{{ problem.raw }}</code>
    </details>
    <p v-if="$slots.default" class="hg-cp__acts"><slot /></p>
  </div>
</template>

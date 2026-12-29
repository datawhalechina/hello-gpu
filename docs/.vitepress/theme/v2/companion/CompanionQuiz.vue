<script setup lang="ts">
/** 小核出的一道选择题：点一个选项就算答了，对的标绿，选错的标红，两条都写为什么。 */
import RichText from '@kit/RichText.vue'
import { pick, type TurnBlock } from './store.ts'

defineProps<{ block: Extract<TurnBlock, { kind: 'quiz' }> }>()
</script>

<template>
  <section class="hg-cp__quiz" :class="{ 'is-done': !block.open }" aria-label="小核出的题">
    <p class="hg-cp__ask"><RichText :text="block.spec.question" /></p>
    <ul>
      <li v-for="(option, i) in block.spec.options" :key="i">
        <button
          type="button"
          class="hg-cp__option"
          :class="{
            'is-right': block.picked !== null && i === block.spec.answer,
            'is-wrong': block.picked === i && i !== block.spec.answer,
          }"
          :aria-disabled="!block.open"
          :aria-pressed="block.picked === i"
          @click="pick(block, i)"
        >
          <span class="hg-cp__letter" aria-hidden="true">{{ block.picked !== null && i === block.spec.answer ? '✓' : block.picked === i ? '✗' : 'ABCD'[i] }}</span>
          <span>
            <RichText :text="option.text" />
            <small v-if="block.picked !== null && option.why && (i === block.spec.answer || i === block.picked)"><RichText :text="option.why" /></small>
          </span>
        </button>
      </li>
    </ul>
    <p v-if="!block.open && block.picked === null" class="hg-cp__skipped">这道题没有选。</p>
  </section>
</template>

<script setup lang="ts">
/** 聊过的一段，占一行：第一个问题当名字，右边写什么时候聊的。能删时，点一下叉再点「删掉」才真的删。 */
import { ref } from 'vue'
import { whenText, type ChatMeta } from '@course/companion/chats.ts'
import CpIcon from './CpIcon.vue'

defineProps<{ chat: ChatMeta; on?: boolean; href?: string; icon?: 'chat' | 'back'; drop?: boolean }>()
const emit = defineEmits<{ open: []; drop: [] }>()
const sure = ref(false)
</script>

<template>
  <div class="hg-cp__chat" :class="{ 'is-on': on, 'is-sure': sure }" @mouseleave="sure = false">
    <component :is="href ? 'a' : 'button'" :href="href" :type="href ? undefined : 'button'" :aria-current="on || undefined" :title="chat.name" @click="emit('open')">
      <CpIcon v-if="icon" :name="icon" :size="15" />
      <strong>{{ chat.name }}</strong>
      <time :datetime="new Date(chat.seen).toISOString()">{{ whenText(chat.seen) }}</time>
    </component>
    <button v-if="drop && sure" type="button" class="hg-cp__sure" @click="emit('drop')">删掉</button>
    <button v-else-if="drop" type="button" class="hg-cp__icon" :aria-label="`删掉「${chat.name}」`" title="删掉" @click="sure = true"><CpIcon name="close" :size="14" /></button>
  </div>
</template>

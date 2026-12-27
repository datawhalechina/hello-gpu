<script setup lang="ts">
/**
 * 一句带公式、代码的话：`$…$` 画成公式，反引号里的是代码，别的照原样。写法见 docs/course/richText.ts。
 * 组件的 props、数据文件里的文字要显示公式时，把 {{ text }} 换成 <RichText :text="text" />；它自己不加外层元素。
 */
import { computed, getCurrentInstance, onMounted } from 'vue'
import { richParts, withMarks } from '@course/richText.ts'
import { loadTex, texHtml } from './tex.ts'

const props = defineProps<{ text: string }>()

const parts = computed(() => withMarks(richParts(props.text)))
const math = computed(() => parts.value.some((p) => p.kind === 'math'))

// 接管服务端渲染好的页面时，公式已经在那里了，等浏览器空下来再下载；换页、点开以后才出现的，马上就要用。
const ready = !!getCurrentInstance()?.vnode.el
onMounted(() => {
  if (!math.value) return
  if (ready && 'requestIdleCallback' in window) requestIdleCallback(() => void loadTex())
  else void loadTex()
})
</script>

<template>
  <template v-for="(part, i) in parts" :key="i">
    <span v-if="part.kind === 'math'" v-html="texHtml(part.text, part.display, part.before, part.after)" />
    <code v-else-if="part.kind === 'code'">{{ part.text }}</code>
    <template v-else>{{ part.text }}</template>
  </template>
</template>

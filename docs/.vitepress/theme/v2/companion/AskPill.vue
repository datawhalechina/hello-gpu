<script setup lang="ts">
/** 在正文里选中一段字、公式或代码，旁边冒出「问小核」，点了带着这段去问。 */
import { onBeforeUnmount, onMounted, ref } from 'vue'
import Mascot from '@kit/Mascot.vue'
import { pageReader, quote } from './store.ts'

defineProps<{ plain: boolean }>()
const emit = defineEmits<{ open: [] }>()

const at = ref<{ x: number; y: number } | null>(null)
let picked: Range | null = null
let timer: ReturnType<typeof setTimeout> | undefined

const elementOf = (node: Node) => (node.nodeType === 1 ? node as Element : node.parentElement)

function check() {
  const selection = getSelection()
  const main = document.getElementById('hg-main')
  at.value = null
  picked = null
  if (!main || !selection?.rangeCount || selection.isCollapsed) return
  const range = selection.getRangeAt(0)
  if (!main.contains(range.commonAncestorContainer) || elementOf(range.commonAncestorContainer)?.closest('input, textarea, .cm-editor')) return
  const text = selection.toString().trim()
  if (text.length < 2 || text.length > 1200) return
  const rects = [...range.getClientRects()].filter((r) => r.width > 1)
  const end = rects.at(-1)
  if (!end) return
  picked = range.cloneRange()
  at.value = {
    x: Math.min(Math.max(end.right + scrollX, 64), document.documentElement.clientWidth - 70),
    y: end.bottom + scrollY + 8,
  }
}

const later = () => {
  clearTimeout(timer)
  timer = setTimeout(check, 180)
}

/** 选中的内容 → 能给大模型看的文字：公式选了一半就取整个，代码保留反引号。 */
function textOf(range: Range): string {
  const r = range.cloneRange()
  const start = elementOf(r.startContainer)?.closest('.katex')
  const end = elementOf(r.endContainer)?.closest('.katex')
  if (start) r.setStartBefore(start)
  if (end) r.setEndAfter(end)
  const box = document.createElement('div')
  box.append(r.cloneContents())
  const text = pageReader().textOf(box)
  const inside = elementOf(r.commonAncestorContainer)
  return (inside?.closest('code') && !inside.closest('pre') ? `\`${text}\`` : text).slice(0, 1000)
}

function ask() {
  if (!picked) return
  const reader = pageReader()
  const section = reader.sectionAt(picked.getBoundingClientRect().top + 1)
  quote.value = { text: textOf(picked), section: section?.title ?? '开头' }
  at.value = null
  getSelection()?.removeAllRanges()
  emit('open')
}

onMounted(() => document.addEventListener('selectionchange', later))
onBeforeUnmount(() => {
  clearTimeout(timer)
  document.removeEventListener('selectionchange', later)
})
</script>

<template>
  <!-- pointerdown 时不抢焦点，不然点下去选区就没了 -->
  <button v-if="at" type="button" class="hg-cp__pill" :style="{ left: `${at.x}px`, top: `${at.y}px` }" @pointerdown.prevent @click="ask">
    <Mascot v-if="!plain" :size="22" />问小核
  </button>
</template>

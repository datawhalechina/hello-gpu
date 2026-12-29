/** 小核说的话：段落、列表、代码、公式（docs/course/companion/markdown.ts），提到别的关可以点过去。 */
import { computed, defineComponent, h, type VNode } from 'vue'
import { withBase } from 'vitepress'
import RichText from '@kit/RichText.vue'
import { blocks, steady, type Inline } from '@course/companion/markdown.ts'
import { stageOf } from '@course/companion/tools.ts'
import { isPublished, stageHref } from '@course/outline.ts'

function part(p: Inline, key: number): VNode {
  if (p.kind === 'strong') return h('strong', { key }, h(RichText, { text: p.text }))
  if (p.kind === 'stage') {
    const stage = stageOf(p.code)
    return stage && isPublished(stage) ? h('a', { key, href: withBase(stageHref(stage)), title: stage.title }, p.text) : h('span', { key }, p.text)
  }
  return h(RichText, { key, text: p.text })
}

export default defineComponent({
  props: { text: { type: String, required: true }, live: Boolean },
  setup(props) {
    const list = computed(() => blocks(props.live ? steady(props.text) : props.text))
    return () => list.value.map((b, i) => {
      if (b.kind === 'code') return h('pre', { key: i, translate: 'no' }, h('code', b.text))
      if (b.kind === 'list') return h(b.ordered ? 'ol' : 'ul', { key: i }, b.items.map((item, k) => h('li', { key: k }, item.map(part))))
      return h('p', { key: i }, b.parts.map(part))
    })
  },
})

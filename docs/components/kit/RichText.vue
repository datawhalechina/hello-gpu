<script lang="ts">
/**
 * 一句带公式、代码的话：`$…$` 画成公式，反引号里的是代码，别的照原样。写法见 docs/course/richText.ts。
 * 组件的 props、数据文件里的文字要显示公式时，把 {{ text }} 换成 <RichText :text="text" />；它自己不加外层元素。
 */
import { defineComponent } from 'vue'
import { useRichText } from './tex.ts'

export default defineComponent({
  props: { text: { type: String, required: true } },
  setup: useRichText,
})
</script>

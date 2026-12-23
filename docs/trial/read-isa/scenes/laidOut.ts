import { onBeforeUnmount, onMounted, type Ref } from 'vue'

/**
 * 元素第一次排好版（有了高度）时调一次 fn。挂载时它可能还量不出位置：另一条路线的 RouteBlock 藏着，
 * 或者页面还没排完版。两个交互用它把列表一开始就滚到选中的那一条。
 */
export function onLaidOut(target: Ref<HTMLElement | null>, fn: () => void): void {
  let observer: ResizeObserver | null = null
  onMounted(() => {
    const el = target.value
    if (!el) return
    observer = new ResizeObserver(() => {
      if (!el.clientHeight) return
      observer?.disconnect()
      observer = null
      fn()
    })
    observer.observe(el)
  })
  onBeforeUnmount(() => observer?.disconnect())
}
